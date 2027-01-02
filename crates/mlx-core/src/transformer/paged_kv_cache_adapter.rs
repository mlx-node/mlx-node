//! PagedKVCacheAdapter — session-friendly wrapper over `mlx_paged_attn::BlockAllocator`
//!
//! Replaces per-model `Vec<KVCache>` storage with block-paged KV. Multiple
//! conversations sharing a system prompt can reference the same physical SYS
//! blocks (refcount > 1) without evicting each other — the vLLM block-paged
//! design (see `vllm/v1/core/block_pool.py` and `kv_cache_utils.py`).
//!
//! Covers the block lifecycle, prefix lookup, registration, and GPU writes
//! via `update_keys_values`, backed by a shared `LayerKVPool` of per-layer
//! Metal `Buffer` pairs. `gather_kv_for_decode` is out of scope.
//!
//! ## Storage design
//!
//! The adapter holds `(Arc<Mutex<BlockAllocator>>, Arc<LayerKVPool>)`. The
//! allocator owns the *logical* lifecycle (refcounts / recency / hashing); the
//! pool owns the *physical* storage (per-layer K/V Metal buffers). They are
//! consciously kept separate so the existing legacy `CacheEngineManager`
//! path (which bundles its own allocator) is left untouched. Option A
//! (adapter holds `Arc<CacheEngineManager>`) was considered but rejected
//! because `CacheEngineManager` already owns a `BlockAllocator`, conflicting
//! with the externally-shared allocator the adapter design needs.
//!
//! ## Scope
//!
//! The adapter is for **FULL ATTENTION layers only**. Sliding-window /
//! rotating-cache layers and hybrid recurrent (e.g. Lfm2 GDN) layers continue
//! to use their existing dedicated cache types and are outside the
//! responsibility of this adapter.
//!
//! ## Lifecycle contract
//!
//! One adapter owns all paged requests for a model. `begin_request` creates a
//! row and `activate_request` selects it for the established single-row
//! helpers; selecting another row parks the complete current state without
//! releasing blocks. Within one selected request the caller flow is:
//!
//! 1. `begin_request(seq_id)` (or a scheduler-aware `prepare_turn`) — creates
//!    the request without disturbing peer rows. `reset_for_new_request` is the
//!    destructive N=1 migration entry point.
//! 2. `find_cached_prefix(prompt_tokens, extra_keys, cache_salt)` —
//!    populates block_table with reused prefix blocks (refcounts already
//!    incremented). `cache_salt` is mixed into the FIRST block's hash
//!    only when non-zero (vLLM `cache_salt` semantics — see
//!    `vllm/v1/core/kv_cache_utils.py:521-531`); pass `0` when no salt
//!    is needed.
//! 3. `allocate_suffix_blocks(prompt_tokens.len())` — allocates fresh
//!    blocks to cover the prompt suffix that prefill will write. Decode
//!    blocks are NOT pre-reserved here; `record_tokens` grows the block
//!    table on-demand as decode crosses block boundaries (vLLM's lazy
//!    pattern; pre-reserving `max_new_tokens` here would blow out the
//!    pool when callers send `max_tokens=128000` for ~10K-token
//!    generations).
//! 4. `record_tokens(...)` — every token consumed (prefill batch + each
//!    decoded token), in order. Lazily extends `block_table` when needed.
//! 5. End-of-turn options:
//!    - **Within-session continuation (recommended for chat sessions)**:
//!      at the end of each successful turn except the last, call
//!      `finalize_turn_keep_live(extra_keys, cache_salt)` to publish full
//!      blocks for cross-request prefix reuse WITHOUT releasing the
//!      request. This keeps the partial trailing block's K/V live across
//!      turns. The next turn calls `continue_turn(prompt, budget)` (in
//!      lieu of step 1+2) to resume directly on top of the live state,
//!      then continues at step 4.
//!    - **Single-turn or session end**: optionally call
//!      `register_full_blocks_for_reuse(extra_keys, cache_salt)` to
//!      publish full blocks for cross-request prefix reuse.
//! 6. `release_request_for(seq_id)` — decrefs every block in that row. Blocks
//!    still referenced by the prefix cache (registered above) survive at
//!    refcount greater than zero; otherwise return to the free pool.
//!    Always call exactly once when the session ends or on any error or
//!    image-change.
//!
//! The "continuation" pair (`finalize_turn_keep_live` → `continue_turn`)
//! exists because the prefix cache only registers FULL blocks. Without
//! it, every cross-turn dispatch would silently drop the trailing partial
//! block's K/V; the next turn's `find_cached_prefix` would then re-prefill
//! that span via parallel SDPA, and BF16 reduction-order differences from
//! sequential decode flip the argmax → token streams diverge from the
//! flat path. See `finalize_turn_keep_live` for full discussion.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlx_paged_attn::PagedAttentionConfig;
use mlx_paged_attn::{
    BlockAllocator, CacheRecency, LayerKVPool, PhysicalBlock, PrefixKeys, SequenceBlockTable,
};

use super::paged_metadata_cache::{
    MetadataClear, PagedMetadataCache, RaggedPagedInputsCache, RaggedRowIdentity,
    RequestMetadataCaches,
};

// The SSD cold-tier machinery (walk, capture outcome/budget, restore ticket,
// aux-prefix latch helpers) lives in the sibling `cold_tier` module. These
// re-exports keep `paged_kv_cache_adapter::ColdTierContext` & friends
// resolving for the model families — zero API change.
use super::cold_tier::{self, ColdTierWalk};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use super::cold_tier::{
    ChainPrefetch, ChainPrefetchPoll, ChainPrefetchStart, PagedRestoreTicket,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use super::cold_tier::{
    ChainPrefetch, ChainPrefetchPoll, ChainPrefetchStart, PagedRestoreTicket,
};
pub use super::cold_tier::{
    ColdCaptureBudget, ColdCaptureOutcome, ColdCaptureStop, ColdContextBacking, ColdTierContext,
};
pub use mlx_paged_attn::RestoreUploadBudget;

use crate::array::{DType, MxArray};
use crate::inference_trace::elapsed_ms;
use crate::inference_trace::{enabled as inference_trace_enabled, write as write_inference_trace};
use crate::profiling::PoolGrowStats;

unsafe extern "C" {
    fn mlx_muse_qkv_prep_d128(
        qkv_gate: *mut mlx_sys::mlx_array,
        offsets: *mut mlx_sys::mlx_array,
        slot_mapping: *mut mlx_sys::mlx_array,
        k_pool: *mut mlx_sys::mlx_array,
        v_pool: *mut mlx_sys::mlx_array,
        k_scale: *mut mlx_sys::mlx_array,
        v_scale: *mut mlx_sys::mlx_array,
        num_q_heads: i32,
        num_kv_heads: i32,
        block_size: i32,
        q_scale: f32,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        traditional_rope: bool,
        kv_dtype: u8,
        out_q_staged: *mut *mut mlx_sys::mlx_array,
        out_k_pool: *mut *mut mlx_sys::mlx_array,
        out_v_pool: *mut *mut mlx_sys::mlx_array,
        out_k_scale: *mut *mut mlx_sys::mlx_array,
        out_v_scale: *mut *mut mlx_sys::mlx_array,
    ) -> bool;

    fn mlx_paged_prefill_attention_forward_tree(
        q: *mut mlx_sys::mlx_array,
        k_pool: *mut mlx_sys::mlx_array,
        v_pool: *mut mlx_sys::mlx_array,
        k_scale: *mut mlx_sys::mlx_array,
        v_scale: *mut mlx_sys::mlx_array,
        block_table: *mut mlx_sys::mlx_array,
        workspace: *mut mlx_sys::mlx_array,
        tree_rows: *mut mlx_sys::mlx_array,
        committed_tokens: i32,
        splits: i32,
        max_splits: i32,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        kv_dtype: u8,
        int8_queries: bool,
        scale: f32,
        out_attention: *mut *mut mlx_sys::mlx_array,
        out_workspace: *mut *mut mlx_sys::mlx_array,
    ) -> bool;

    fn mlx_paged_prefill_attention_multi_lane(
        q_staged: *mut mlx_sys::mlx_array,
        k_pool: *mut mlx_sys::mlx_array,
        v_pool: *mut mlx_sys::mlx_array,
        k_scale: *mut mlx_sys::mlx_array,
        v_scale: *mut mlx_sys::mlx_array,
        workspace: *mut mlx_sys::mlx_array,
        gate: *mut mlx_sys::mlx_array,
        num_lanes: i32,
        block_tables: *const *mut mlx_sys::mlx_array,
        tree_rows: *const *mut mlx_sys::mlx_array,
        committed_tokens: *const i32,
        rows: *const i32,
        q_row_offsets: *const i32,
        splits: *const i32,
        int8_queries: *const u8,
        block_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        sliding_window: i32,
        kv_dtype: u8,
        scale: f32,
        out_attention: *mut *mut mlx_sys::mlx_array,
        out_workspace: *mut *mut mlx_sys::mlx_array,
    ) -> bool;
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mlx_muse_verify_batch_supported() -> bool;
}

thread_local! {
    static BASE_GPU_STREAM: std::cell::Cell<Option<crate::stream::Stream>> =
        const { std::cell::Cell::new(None) };
}

pub(crate) fn record_base_gpu_stream_if_default() {
    if !crate::accelerator::supports_secondary_gpu_streams() {
        return;
    }
    let current = crate::stream::Stream::default(crate::stream::DeviceType::Gpu);
    let generation = crate::stream::Stream::generation();
    if current.inner.index != generation.inner.index {
        BASE_GPU_STREAM.with(|slot| slot.set(Some(current)));
    }
}

/// Fallibly synchronize `stream` without swallowing C++ / Metal stream errors.
///
/// `Stream::synchronize()` calls `mlx_stream_synchronize`, which catches C++
/// exceptions and clears Metal's stream error state. Instead, bind `stream` as
/// the thread's active default stream for its device via `StreamContext` and
/// call `crate::array::memory::synchronize_checked`, which invokes
/// `mlx::core::synchronize()` on `default_stream(default_device())` and returns
/// any native exception as `Err`.
pub(crate) fn synchronize_stream_checked(
    stream: crate::stream::Stream,
    context: &str,
) -> napi::Result<()> {
    // `mlx::core::synchronize()` synchronizes `default_stream(default_device())`.
    // When `default_device()` matches `stream.device()` (true for all GPU runs
    // and CPU-only hosts), `StreamContext` directs `synchronize_checked` to
    // `stream`. On a mixed-device host whose default device was temporarily
    // flipped to CPU while passing a GPU stream, synchronize that stream
    // directly so it is never skipped.
    if unsafe { mlx_sys::mlx_default_device() } != (stream.device() as i32) {
        stream.synchronize();
        return Ok(());
    }
    let _ctx = crate::stream::StreamContext::new(stream);
    crate::array::memory::synchronize_checked(context)
}

/// Fallibly drain `Stream::generation()`, the base/default GPU stream (plus
/// any recorded `BASE_GPU_STREAM` when nested inside `StreamContext`), and the
/// thread's active default stream without swallowing C++ / Metal stream errors.
pub(crate) fn synchronize_gpu_streams_checked(context: &str) -> napi::Result<()> {
    let default_dev = crate::accelerator::default_stream_device();
    let generation = crate::stream::Stream::generation();
    synchronize_stream_checked(generation, context)?;
    let current_default = crate::stream::Stream::default(default_dev);
    let synced_active_default = unsafe { mlx_sys::mlx_default_device() } == (default_dev as i32);
    if current_default.inner.index != generation.inner.index {
        BASE_GPU_STREAM.with(|slot| slot.set(Some(current_default)));
        synchronize_stream_checked(current_default, context)?;
    } else if let Some(base) = BASE_GPU_STREAM.with(std::cell::Cell::get)
        && base.inner.index != generation.inner.index
    {
        synchronize_stream_checked(base, context)?;
    }
    if !synced_active_default {
        crate::array::memory::synchronize_checked(context)?;
    }
    Ok(())
}

/// Fallibly synchronize ONLY the thread's currently active default GPU stream
/// without touching or lazily creating the secondary `Stream::generation()`
/// stream (`s=2`).
///
/// Use this on hot single-stream Metal paths (such as scheduled solo and
/// multi-lane verify trees running exclusively on `Stream::default(Gpu)`) so
/// fail-closed Metal error checking via `synchronize_checked` runs with ONE
/// stream sync instead of emitting an extra empty `Stream::generation()` CB.
/// Keep [`synchronize_gpu_streams_checked`] for cross-stream boundaries (turn
/// finalize, peer release, pool resize, recovery, abort).
pub(crate) fn synchronize_active_gpu_stream_checked(context: &str) -> napi::Result<()> {
    let default_dev = crate::accelerator::default_stream_device();
    if unsafe { mlx_sys::mlx_default_device() } == (default_dev as i32) {
        crate::array::memory::synchronize_checked(context)
    } else {
        let current_default = crate::stream::Stream::default(default_dev);
        current_default.synchronize();
        crate::array::memory::synchronize_checked(context)
    }
}

/// Drain every relevant GPU stream (`Stream::generation()`, the base/default
/// GPU stream, any recorded `BASE_GPU_STREAM`, and the active default stream)
/// without short-circuiting on the first error, so recovery paths reach a
/// completion boundary across all streams before attributing subsequent work.
pub(crate) fn drain_gpu_streams_best_effort(context: &str) {
    let default_dev = crate::accelerator::default_stream_device();
    let generation = crate::stream::Stream::generation();
    let _ = synchronize_stream_checked(generation, context);
    let current_default = crate::stream::Stream::default(default_dev);
    let synced_active_default = unsafe { mlx_sys::mlx_default_device() } == (default_dev as i32);
    if current_default.inner.index != generation.inner.index {
        BASE_GPU_STREAM.with(|slot| slot.set(Some(current_default)));
        let _ = synchronize_stream_checked(current_default, context);
    } else if let Some(base) = BASE_GPU_STREAM.with(std::cell::Cell::get)
        && base.inner.index != generation.inner.index
    {
        let _ = synchronize_stream_checked(base, context);
    }
    if !synced_active_default {
        let _ = crate::array::memory::synchronize_checked(context);
    }
}

/// What a turn's prepare books past the prefix it reuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SuffixBooking {
    /// The whole prompt.
    Prompt,
    /// Nothing: the prefill's `record_tokens` books each chunk's end.
    HitOnly,
}

impl SuffixBooking {
    fn total(self, prompt: u32, hit: u32) -> u32 {
        match self {
            Self::Prompt => prompt,
            Self::HitOnly => hit,
        }
    }
}

const PAGED_ATTENTION_V2_PARTITION_SIZE: u64 = 512;
const PAGED_ATTENTION_V2_AUX_ELEM_LIMIT: u128 = i32::MAX as u128;
/// Row-partitions the varlen dispatch tiles an int8 prefill's partials to
/// (`kVarlenWorkspaceRows` in `mlx_paged_dispatch.cpp`).
const PAGED_ATTENTION_VARLEN_WORKSPACE_ROWS: u64 = 2048;
/// Independent per-lane prefill/verify attention workspace slots so concurrent
/// verify lanes (`lane_idx % PREFILL_WORKSPACE_SLOTS`) do not serialize on a
/// single shared MLX/Metal workspace buffer.
const PREFILL_WORKSPACE_SLOTS: usize = 8;

/// Required float32 elements for an in-place paged prefill / verify workspace
/// slot. `Pass::Prefill` keeps the full chunk bound unchanged; `Pass::Verify`
/// and `Pass::VerifyTree` size each slot to the actual needed floats using
/// `splits.next_power_of_two().min(pass.max_splits())` so concurrent SWA lanes
/// stay small (~1 MiB/lane) and only grow at power-of-two split or tile steps.
fn prefill_workspace_needed_floats(
    pass: mlx_paged_attn::prefill_plan::Pass,
    rows: u32,
    splits: u32,
    query_heads: u32,
    kv_heads: u32,
    head_size: u32,
    needs_q8_tail: bool,
) -> u64 {
    use mlx_paged_attn::prefill_plan;
    match pass {
        prefill_plan::Pass::Prefill => {
            let base = prefill_plan::workspace_bound_floats(pass, query_heads, head_size);
            if needs_q8_tail
                && head_size == 128
                && kv_heads > 0
                && query_heads == kv_heads.saturating_mul(16)
            {
                base.saturating_add(prefill_plan::muse_chunk_q8_tail_floats(
                    prefill_plan::PREFILL_MAX_ROWS,
                    query_heads,
                    kv_heads,
                    head_size,
                ))
            } else {
                base
            }
        }
        prefill_plan::Pass::Verify | prefill_plan::Pass::VerifyTree => {
            let max_splits = pass.max_splits().max(1);
            let ws_splits = splits
                .clamp(1, max_splits)
                .next_power_of_two()
                .min(max_splits);
            prefill_plan::workspace_floats(rows, ws_splits, query_heads, head_size)
        }
    }
}

/// The `[start, end)` row pieces a bf16 portable prefill of `rows` rows at
/// `committed` launches: each holds at most
/// `PAGED_ATTENTION_VARLEN_WORKSPACE_ROWS` row-partitions. A piece is never
/// 2 rows unless `rows` is: a 2-row varlen launch takes the grouped kernel,
/// whose partitions differ from one launch of the chunk.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn portable_prefill_pieces(committed: u32, rows: u32) -> Vec<(u32, u32)> {
    portable_prefill_pieces_impl(committed, rows)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn portable_prefill_pieces(committed: u32, rows: u32) -> Vec<(u32, u32)> {
    portable_prefill_pieces_impl(committed, rows)
}

fn portable_prefill_pieces_impl(committed: u32, rows: u32) -> Vec<(u32, u32)> {
    let partitions =
        (u64::from(committed) + u64::from(rows)).div_ceil(PAGED_ATTENTION_V2_PARTITION_SIZE);
    let chunk = (PAGED_ATTENTION_VARLEN_WORKSPACE_ROWS / partitions.max(1))
        .clamp(1, u64::from(rows.max(1))) as u32;
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < rows {
        let mut end = rows.min(start + chunk);
        if end - start == 2 && rows != 2 {
            end = start + 1;
        }
        pieces.push((start, end));
        start = end;
    }
    pieces
}

mod paged_v2_types {
    /// The two paged-attention V2 entry points assign query rows differently.
    /// The fixed-row path treats each row as a sequence, while varlen keeps one
    /// sequence and assigns multiple query rows through `cu_seqlens_q`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PagedAttentionV2Layout {
        SingleRowBatch,
        Varlen,
    }

    /// Compute-route request for graph-native single-token PagedAttention.
    ///
    /// Every variant reads the same authoritative `LayerKVPool`; the hint changes
    /// only which validated compute primitive consumes it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PagedDecodeRouteHint {
        Auto = 0,
        // Legacy ABI name: forces the canonical grouped D512 production route,
        // which now uses direct K/V reads.
        ForceD512Staged = 1,
        ForceGeneric = 2,
        ForceD128 = 3,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_v2_types::{PagedAttentionV2Layout, PagedDecodeRouteHint};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_v2_types::{PagedAttentionV2Layout, PagedDecodeRouteHint};

pub(crate) fn paged_attention_v2_aux_fits(
    layout: PagedAttentionV2Layout,
    num_new_tokens: u32,
    num_query_heads: u32,
    num_kv_heads: u32,
    max_context_len: u32,
    head_size: u32,
) -> bool {
    if num_new_tokens == 0 || num_query_heads == 0 || max_context_len == 0 || head_size == 0 {
        return false;
    }
    let signed_limit = i32::MAX as u32;
    if num_new_tokens > signed_limit
        || num_query_heads > signed_limit
        || num_kv_heads > signed_limit
        || max_context_len > signed_limit
        || head_size > signed_limit
    {
        return false;
    }
    if max_context_len as u64 <= PAGED_ATTENTION_V2_PARTITION_SIZE {
        return true;
    }

    let max_num_partitions = paged_attention_v2_partition_upper_bound(
        layout,
        num_new_tokens,
        num_query_heads,
        num_kv_heads,
        max_context_len,
        head_size,
    );
    let exp_sums_size = (num_new_tokens as u128)
        .saturating_mul(num_query_heads as u128)
        .saturating_mul(max_num_partitions as u128);
    let tmp_out_size = exp_sums_size.saturating_mul(head_size as u128);

    exp_sums_size <= PAGED_ATTENTION_V2_AUX_ELEM_LIMIT
        && tmp_out_size <= PAGED_ATTENTION_V2_AUX_ELEM_LIMIT
}

/// Conservative partition upper bound across the generic and optional
/// grouped Qwen3.5 and Gemma 4 dispatches. Grouped-kernel enablement, dtype,
/// block size, and pipeline availability are runtime concerns; taking the
/// larger possible count keeps this preflight safe regardless of which C++
/// path wins.
pub(crate) fn paged_attention_v2_partition_upper_bound(
    layout: PagedAttentionV2Layout,
    num_new_tokens: u32,
    num_query_heads: u32,
    num_kv_heads: u32,
    max_context_len: u32,
    head_size: u32,
) -> u64 {
    let generic = (max_context_len as u64).div_ceil(PAGED_ATTENTION_V2_PARTITION_SIZE);
    let grouped_qwen35_min_context = match (num_query_heads, num_kv_heads, layout, num_new_tokens) {
        (24, 4, PagedAttentionV2Layout::SingleRowBatch, 1) => Some(16_384),
        (24, 4, PagedAttentionV2Layout::Varlen, 2) => Some(8_192),
        (16, 2, PagedAttentionV2Layout::SingleRowBatch, 1) => Some(32_768),
        (16, 2, PagedAttentionV2Layout::Varlen, 2) => Some(16_384),
        _ => None,
    };
    let grouped_qwen35_candidate = head_size == 256
        && grouped_qwen35_min_context.is_some_and(|minimum| max_context_len >= minimum);
    let grouped_gemma4_candidate = head_size == 512
        && layout == PagedAttentionV2Layout::SingleRowBatch
        && num_new_tokens == 1
        && matches!(
            (num_query_heads, num_kv_heads),
            (8, 1) | (16, 1) | (16, 2) | (32, 4)
        )
        && max_context_len > PAGED_ATTENTION_V2_PARTITION_SIZE as u32;
    let grouped = if grouped_qwen35_candidate {
        Some(match max_context_len {
            0..=4_096 => 32,
            4_097..=8_192 => 64,
            8_193..=16_383 => 128,
            16_384..=32_768 => 256,
            32_769..=65_536 => 512,
            _ => 1_024,
        })
    } else if grouped_gemma4_candidate {
        // The diagnostic stripe override accepts up to 256. This helper runs
        // before environment-dependent dispatch, so reserve that maximum even
        // when the automatic policy would choose only 32/64/128.
        Some(256)
    } else {
        None
    };
    grouped.map_or(generic, |grouped| generic.max(grouped))
}

mod kv_validation_types {
    use crate::array::{DType, MxArray};

    /// Outcome of `validate_kv_input`: the validated `num_tokens` the caller
    /// needs after a successful validation. Splitting validation off
    /// `update_keys_values_native` lets us assert all shape/dtype rejection paths
    /// in pure-CPU unit tests (no `LayerKVPool`, no `MetalState::get()`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct KvInputInfo {
        pub num_tokens: u32,
    }

    /// Pure-data view of an `MxArray`'s metadata. `validate_kv_input` only
    /// inspects ndim/shape/dtype — accepting raw primitives instead of an
    /// `&MxArray` lets the rejection-path tests run in CPU-only sandboxes that
    /// cannot link against the MLX C++ runtime (constructing an `MxArray` via
    /// `MxArray::zeros` calls into MLX, which aborts inside sandboxes that
    /// disallow foreign exceptions before any assertion can run).
    #[derive(Debug, Clone)]
    pub struct KvTensorMeta {
        pub ndim: u32,
        pub shape: Vec<i64>,
        pub dtype: DType,
    }

    impl KvTensorMeta {
        /// Extract metadata from a live `MxArray`. Only called from the
        /// production `update_keys_values` path; tests construct `KvTensorMeta`
        /// directly so they don't need the MLX runtime.
        pub(crate) fn from_array(array: &MxArray, label: &str) -> Result<Self, String> {
            let shape = array
                .shape()
                .map_err(|e| format!("{label}.shape() failed: {e}"))?
                .to_vec();
            let dtype = array
                .dtype()
                .map_err(|e| format!("{label}.dtype() failed: {e}"))?;
            Ok(Self {
                ndim: shape.len() as u32,
                shape,
                dtype,
            })
        }
    }

    /// Outcome of `validate_query_input`. Mirrors `validate_kv_input` in
    /// shape: returns the primitives the caller needs after a successful
    /// validation. `num_query_heads` is `queries.shape[1]` extracted once so
    /// `gather_kv_for_decode` doesn't redo the lookup.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct QueryInputInfo {
        pub num_query_heads: u32,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use kv_validation_types::{KvInputInfo, KvTensorMeta, QueryInputInfo};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use kv_validation_types::{KvInputInfo, KvTensorMeta, QueryInputInfo};

/// The MLX dtype of the rows a `cache_dtype` pool is written and read with.
fn metal_io_dtype(cache_dtype: mlx_paged_attn::metal::MetalDtype) -> Result<DType, String> {
    match cache_dtype.io_dtype() {
        mlx_paged_attn::metal::MetalDtype::Float16 => Ok(DType::Float16),
        mlx_paged_attn::metal::MetalDtype::BFloat16 => Ok(DType::BFloat16),
        mlx_paged_attn::metal::MetalDtype::Float32 => Ok(DType::Float32),
        _ => Err(format!("{cache_dtype:?} cache has no fixed io dtype")),
    }
}

/// Validate that `keys`/`values` metadata is compatible with `config` for a
/// paged `reshape_and_cache` write. Pure CPU — no pool / Metal access, no
/// MLX runtime — so it can be unit-tested on any platform, including
/// sandboxes that abort on MLX C++ initialization.
///
/// Checks:
/// 1. Both arrays are 3-D `[num_tokens, num_kv_heads, head_size]`.
/// 2. They agree on `num_tokens` (and `num_tokens` is non-negative).
/// 3. Inner dims (`num_kv_heads`, `head_size`) match `config`. The kernel
///    re-derives strides from `num_kv_heads * head_size`; a mismatch here
///    would walk past the end of the input buffer on the GPU.
/// 4. K/V dtypes are equal (the kernel templates on a single `KV_T`).
/// 5. The input is 2-byte (Float16 / BFloat16). `Float32` is rejected:
///    routing F32 K/V through `write_kv` would dispatch
///    `reshape_and_cache_kv_float_cache_float` against a half-sized buffer
///    and corrupt the cache (or write out-of-bounds on the GPU).
/// 6. The cache takes rows of its io dtype only (an int8 cache takes bf16
///    rows, Splash io is always bf16).
///
/// Returns `KvInputInfo { num_tokens }` on success.
pub(crate) fn validate_kv_input(
    keys: &KvTensorMeta,
    values: &KvTensorMeta,
    config: &PagedAttentionConfig,
    cache_dtype: mlx_paged_attn::metal::MetalDtype,
) -> Result<KvInputInfo, String> {
    // Shape sanity. The kernel re-derives its strides from
    // `config.num_kv_heads * config.head_size`; passing e.g.
    // `[num_tokens, 1, 1]` keys would still cause the kernel to read
    // `num_kv_heads * head_size` worth of bytes per token, walking off the
    // end of the input buffer. Reject that case loudly *before* kernel
    // dispatch — catching safe-Rust → out-of-bounds-GPU-read scenarios at
    // the API boundary.
    if keys.ndim != 3 || values.ndim != 3 {
        return Err(format!(
            "update_keys_values: expected keys/values to be 3-D \
             [num_tokens, num_kv_heads, head_size]; got ndim {}/{}",
            keys.ndim, values.ndim
        ));
    }
    // ndim == 3 above guarantees at least 3 entries in each shape. Defend
    // anyway so a malformed `KvTensorMeta` (only test code can build one
    // with mismatched ndim/shape.len()) yields a clear error rather than
    // panicking on the index access.
    if keys.shape.len() < 3 || values.shape.len() < 3 {
        return Err(format!(
            "update_keys_values: KvTensorMeta shape length disagrees with ndim \
             (keys: shape.len()={}, ndim={}; values: shape.len()={}, ndim={})",
            keys.shape.len(),
            keys.ndim,
            values.shape.len(),
            values.ndim,
        ));
    }
    let expected_kv_heads = config.num_kv_heads as i64;
    let expected_head_size = config.head_size as i64;

    let key_n = keys.shape[0];
    let key_h = keys.shape[1];
    let key_d = keys.shape[2];
    let value_n = values.shape[0];
    let value_h = values.shape[1];
    let value_d = values.shape[2];
    if key_n != value_n {
        return Err(format!(
            "update_keys_values: keys/values disagree on num_tokens ({key_n} vs \
             {value_n})"
        ));
    }
    if key_n < 0 {
        return Err(format!(
            "update_keys_values: keys.shape_at(0) returned negative ({key_n})"
        ));
    }
    if key_h != expected_kv_heads {
        return Err(format!(
            "update_keys_values: keys.shape_at(1) = {key_h} but pool config has \
             num_kv_heads = {expected_kv_heads}; mismatched inner dims would cause \
             the kernel to read past the end of the input buffer"
        ));
    }
    if value_h != expected_kv_heads {
        return Err(format!(
            "update_keys_values: values.shape_at(1) = {value_h} but pool config has \
             num_kv_heads = {expected_kv_heads}; mismatched inner dims would cause \
             the kernel to read past the end of the input buffer"
        ));
    }
    if key_d != expected_head_size {
        return Err(format!(
            "update_keys_values: keys.shape_at(2) = {key_d} but pool config has \
             head_size = {expected_head_size}; mismatched inner dims would cause \
             the kernel to read past the end of the input buffer"
        ));
    }
    if value_d != expected_head_size {
        return Err(format!(
            "update_keys_values: values.shape_at(2) = {value_d} but pool config has \
             head_size = {expected_head_size}; mismatched inner dims would cause \
             the kernel to read past the end of the input buffer"
        ));
    }
    let num_tokens = key_n as u32;

    // Dtype parity + supported-dtype gate. Distinct K/V dtypes would route
    // through a kernel templated on a single `KV_T`, silently reinterpreting
    // one of the buffers. Then we restrict to dtypes whose element width
    // matches `LayerKVPool`'s 2-byte rows: Float16 and BFloat16.
    if keys.dtype != values.dtype {
        return Err(format!(
            "update_keys_values: keys/values dtype mismatch ({:?} vs \
             {:?}); the kernel templates on a single KV element type and \
             reinterprets buffers blindly",
            keys.dtype, values.dtype
        ));
    }
    match keys.dtype {
        DType::Float16 | DType::BFloat16 => {}
        other => {
            return Err(format!(
                "update_keys_values: input dtype {other:?} not supported by \
                 LayerKVPool (which uses 2-byte cache elements). Supported: \
                 Float16, BFloat16."
            ));
        }
    }
    let io_dtype = metal_io_dtype(cache_dtype)?;
    if keys.dtype != io_dtype {
        return Err(format!(
            "update_keys_values: input dtype {:?} is not the {io_dtype:?} rows a \
             {cache_dtype:?} cache stores",
            keys.dtype
        ));
    }

    Ok(KvInputInfo { num_tokens })
}

/// Validate that `queries` metadata is compatible with `config` for a
/// paged attention decode dispatch. Pure CPU — no pool / Metal access, no
/// MLX runtime — so it can be unit-tested on any platform (mirrors the
/// `validate_kv_input` design).
///
/// Checks:
/// 1. `queries` is 3-D `[1, num_query_heads, head_size]`.
/// 2. `shape_at(0) == 1` (single-request adapter; multi-sequence batching is
///    out of scope).
/// 3. `shape_at(1) > 0` (at least one query head).
/// 4. `shape_at(2) == config.head_size` — kernel re-derives strides from
///    `num_query_heads * head_size`; an inner-dim mismatch would walk past
///    the end of the buffer on the GPU.
/// 5. dtype is `Float16` or `BFloat16` (kernel io_type is half-precision).
/// 6. `layer_idx < num_layers`.
///
/// Returns `QueryInputInfo { num_query_heads }` on success.
pub(crate) fn validate_query_input(
    queries: &KvTensorMeta,
    config: &PagedAttentionConfig,
    num_layers: usize,
    layer_idx: u32,
) -> Result<QueryInputInfo, String> {
    if (layer_idx as usize) >= num_layers {
        return Err(format!(
            "gather_kv_for_decode: layer_idx {layer_idx} out of range \
             (num_layers = {num_layers})"
        ));
    }
    if queries.ndim != 3 {
        return Err(format!(
            "gather_kv_for_decode: queries shape mismatch: expected 3-D \
             [1, num_query_heads, head_size]; got ndim {}",
            queries.ndim
        ));
    }
    if queries.shape.len() < 3 {
        return Err(format!(
            "gather_kv_for_decode: queries KvTensorMeta shape length \
             disagrees with ndim (shape.len()={}, ndim={})",
            queries.shape.len(),
            queries.ndim
        ));
    }
    let q_n = queries.shape[0];
    let q_h = queries.shape[1];
    let q_d = queries.shape[2];
    if q_n != 1 {
        return Err(format!(
            "gather_kv_for_decode: queries shape mismatch: shape_at(0) = {q_n}, \
             expected 1 (single-request adapter; multi-sequence batching is out of scope for P1C-3)"
        ));
    }
    if q_h <= 0 {
        return Err(format!(
            "gather_kv_for_decode: queries shape mismatch: shape_at(1) = {q_h}, \
             expected > 0 (at least one query head)"
        ));
    }
    let expected_head_size = config.head_size as i64;
    if q_d != expected_head_size {
        return Err(format!(
            "gather_kv_for_decode: queries shape mismatch: shape_at(2) = {q_d}, \
             expected head_size = {expected_head_size}; kernel re-derives strides \
             from num_query_heads * head_size"
        ));
    }
    match queries.dtype {
        DType::Float16 | DType::BFloat16 => {}
        other => {
            return Err(format!(
                "gather_kv_for_decode: queries dtype not supported: {other:?}. \
                 Supported: Float16, BFloat16 (kernel io_type is half-precision)."
            ));
        }
    }
    // q_h is bounded by typical model head counts (Qwen 3.5 ≤ 64). Cast to
    // u32 is safe.
    Ok(QueryInputInfo {
        num_query_heads: q_h as u32,
    })
}

/// A refused block reservation (Splash `TokenAdmission`): the blocks it
/// lacked and the blocks the allocator could hand out then.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockRefusal {
    pub additional: u32,
    pub available: u32,
}

mod pool_admission_trait {
    /// The memory governor's side of a pool: admits a growth's bytes for the
    /// current claim and names the blocks waiting claims hold.
    pub trait PoolAdmission: Send + Sync {
        /// Runs `grow` once `bytes` are admitted, holding them until it
        /// returns; false when refused or when `grow` fails (a refusal of the
        /// same bytes, Splash `DriverRejected`).
        fn admit_grow(&self, bytes: u64, grow: &mut dyn FnMut() -> Result<bool, String>) -> bool;
        fn held_blocks(&self) -> u32;
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use pool_admission_trait::PoolAdmission;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use pool_admission_trait::PoolAdmission;

/// Bytes a pool grow holds beside the new pool: the peak of
/// `LayerKVPool::grow_to`'s swaps, which allocate each layer's new buffers
/// while its old ones are alive and skip a layer already at the new size,
/// walked over the real `layer_bytes`. Layers differ after a grow or a cut
/// that failed part way; equal layers give one old layer.
pub(crate) fn pool_grow_reserved_bytes(layer_bytes: &[u64], new_layer_bytes: u64) -> u64 {
    let mut live = layer_bytes
        .iter()
        .fold(0u64, |total, &bytes| total.saturating_add(bytes));
    let mut peak = live;
    for &old in layer_bytes {
        if old == new_layer_bytes {
            continue;
        }
        peak = peak.max(live.saturating_add(new_layer_bytes));
        live = live.saturating_add(new_layer_bytes).saturating_sub(old);
    }
    peak.saturating_sub(new_layer_bytes.saturating_mul(layer_bytes.len() as u64))
}

/// Whole pool extents of `extent_bytes` that give back at least
/// `want_bytes`, at least one.
pub(crate) fn pool_extents_for_bytes(want_bytes: u64, extent_bytes: u64) -> u32 {
    u32::try_from(want_bytes.div_ceil(extent_bytes.max(1)))
        .unwrap_or(u32::MAX)
        .max(1)
}

/// Step down a geometric extent-growth target by halves (aligned to whole
/// `extent` multiples above `current`) down to `linear_target`. Returns `None`
/// once `cur_target <= linear_target`.
fn step_down_extent_target(
    current: u32,
    cur_target: u32,
    extent: u32,
    linear_target: u32,
) -> Option<u32> {
    if cur_target <= linear_target {
        return None;
    }
    let extent = extent.max(1);
    let cur_add = cur_target.saturating_sub(current);
    let half_extents = (cur_add / 2) / extent;
    let next_add = half_extents.saturating_mul(extent);
    let next_target = current.saturating_add(next_add).max(linear_target);
    if next_target >= cur_target {
        Some(linear_target)
    } else {
        Some(next_target)
    }
}

/// Verify that a GPU paged-KV backend (Metal or CUDA) is active before
/// crossing into paged GPU FFI kernels.
#[inline]
fn require_paged_gpu_backend(op: &str) -> Result<(), String> {
    if crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available() {
        Ok(())
    } else {
        Err(format!("{op} requires a Metal or CUDA GPU backend"))
    }
}

/// GPU core count of the active Metal device (`0` when Metal is unavailable).
fn device_gpu_cores() -> u32 {
    static CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            u32::try_from(unsafe { mlx_sys::mlx_gpu_core_count() }).unwrap_or(0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    })
}

/// Streaming-multiprocessor count of the active NVIDIA CUDA GPU
/// (falls back to `48` SMs when unreported).
fn device_cuda_sm_count() -> u32 {
    crate::accelerator::caps()
        .gpu_core_count
        .filter(|&c| c > 0)
        .unwrap_or(48)
}

/// Active 32-token KV tiles visible to a CUDA `D=128, G=16` paged attention pass.
#[inline]
fn cuda_d128_active_kv_tiles(effective_history: u32, rows: u32) -> u32 {
    let visible = u64::from(effective_history).saturating_add(u64::from(rows.max(1)));
    visible
        .div_ceil(u64::from(mlx_paged_attn::prefill_plan::PAGE_TOKENS))
        .min(u64::from(u32::MAX)) as u32
}

/// CUDA Split-K heuristic for `Pass::Prefill` on `D=128, G=16` (`BR_FUSED = 128`).
///
/// Forces `splits = 1` whenever `base_ctas >= num_sms * 2` (eliminating FP32
/// workspace writeback and Stage-2 reduce on normal prefill chunks). For smaller
/// `query_len` (e.g. `17..=32` Chain-32 or small incremental prefills), targets
/// exact 1–2 SM waves capped by active KV tiles.
fn cuda_d128_g16_prefill_splits(
    effective_history: u32,
    rows: u32,
    num_kv_heads: u32,
    group: u32,
    num_sms: u32,
) -> u32 {
    let base_ctas = rows
        .saturating_mul(group)
        .div_ceil(128)
        .saturating_mul(num_kv_heads)
        .max(1);
    let sms = num_sms.max(1);
    let target_ctas = sms.saturating_mul(2);
    if base_ctas >= target_ctas {
        return 1;
    }
    let active_tiles = cuda_d128_active_kv_tiles(effective_history, rows);
    if active_tiles <= 16 {
        return 1;
    }
    let wave_splits = (target_ctas / base_ctas).max(1);
    let tile_cap = if active_tiles <= 65 {
        let one_wave = (sms / base_ctas).max(1);
        let by_tiles = (active_tiles / 8).max(1);
        if by_tiles >= wave_splits {
            wave_splits
        } else if by_tiles >= one_wave {
            one_wave
        } else {
            by_tiles
        }
    } else {
        (active_tiles / 16).max(1)
    };
    let max_splits =
        mlx_paged_attn::prefill_plan::most_splits(mlx_paged_attn::prefill_plan::tiles(rows.max(1)));
    let raw = wave_splits.min(tile_cap).clamp(1, max_splits);
    let per_split = active_tiles.div_ceil(raw).max(1);
    active_tiles.div_ceil(per_split).max(1)
}

/// CUDA Split-K heuristic for `Pass::Verify` / `Pass::VerifyTree` on `D=128, G=16`
/// (`BR_FUSED = 128`), snapping `splits` to clean 1–2 SM wave multiples for
/// `base_ctas = ceil(rows * group / 128) * num_kv_heads` (`rows=8 -> base=2`,
/// `rows=16 -> base=4`).
fn cuda_d128_g16_verify_splits(
    effective_history: u32,
    rows: u32,
    num_kv_heads: u32,
    group: u32,
    num_sms: u32,
    max_splits: u32,
) -> u32 {
    let active_tiles = cuda_d128_active_kv_tiles(effective_history, rows);
    if active_tiles <= 16 {
        return 1;
    }
    let base_ctas = rows
        .saturating_mul(group)
        .div_ceil(128)
        .saturating_mul(num_kv_heads)
        .max(1);
    let sms = num_sms.max(1);
    let one_wave = (sms / base_ctas).max(1);
    let two_waves = (sms.saturating_mul(2) / base_ctas).max(one_wave);
    let target = if active_tiles <= 65 {
        let by_tiles = (active_tiles / 5).max(1);
        if by_tiles >= one_wave {
            one_wave
        } else {
            active_tiles.div_ceil(8).clamp(2, one_wave)
        }
    } else if active_tiles / 16 >= two_waves {
        two_waves
    } else if active_tiles / 8 >= one_wave {
        one_wave
    } else {
        active_tiles.div_ceil(8).clamp(2, one_wave)
    };
    let raw = target.clamp(1, max_splits.max(1));
    let per_split = active_tiles.div_ceil(raw).max(1);
    active_tiles.div_ceil(per_split).max(1)
}

/// Joint per-lane CUDA Split-K heuristic for single-dispatch batched multi-lane
/// VerifyTree (`D=128, G=16, BR_FUSED = 128`). Sizes per-lane `splits_l` so
/// `sum_l(num_q_tiles_l * num_kv_heads * splits_l)` fills ~1–2 SM waves while
/// keeping `splits_l = 1` on tiny active KV (SWA or short contexts).
fn cuda_d128_g16_multi_lane_splits(
    lanes: &[(u32, u32)],
    sliding_window: u32,
    num_kv_heads: u32,
    num_sms: u32,
) -> Vec<u32> {
    if lanes.is_empty() {
        return Vec::new();
    }
    let sms = num_sms.max(1);
    let mut active_tiles = Vec::with_capacity(lanes.len());
    let mut total_base_ctas = 0u32;
    let mut long_base_ctas = 0u32;
    for &(committed, rows) in lanes {
        let clamped_rows = rows.clamp(1, mlx_paged_attn::prefill_plan::VERIFY_TREE_ROWS);
        let tiles = mlx_paged_attn::prefill_plan::verify_tree_active_pages(
            committed,
            clamped_rows,
            sliding_window,
        );
        let num_q_tiles = clamped_rows.saturating_mul(16).div_ceil(128).max(1);
        let lane_base = num_q_tiles.saturating_mul(num_kv_heads).max(1);
        total_base_ctas = total_base_ctas.saturating_add(lane_base);
        if tiles > 65 {
            long_base_ctas = long_base_ctas.saturating_add(lane_base);
        }
        active_tiles.push(tiles);
    }
    active_tiles
        .into_iter()
        .map(|tiles| {
            if tiles <= 32 || (tiles <= 65 && total_base_ctas >= 8) {
                return 1;
            }
            let eff_base = if tiles > 65 && long_base_ctas > 0 {
                long_base_ctas
            } else {
                total_base_ctas
            }
            .max(1);
            let one_wave = (sms / eff_base).max(1);
            let two_waves = (sms.saturating_mul(2) / eff_base).max(one_wave);
            let target = if tiles <= 65 {
                one_wave.min((tiles / 16).max(1))
            } else if tiles / 16 >= two_waves {
                two_waves
            } else if tiles / 8 >= one_wave {
                one_wave
            } else {
                tiles.div_ceil(16).clamp(1, one_wave)
            };
            let raw = target.clamp(1, mlx_paged_attn::prefill_plan::VERIFY_MAX_SPLITS);
            let per_split = tiles.div_ceil(raw).max(1);
            tiles.div_ceil(per_split).max(1)
        })
        .collect()
}

/// Pages per split of this device's prefill launches (Splash
/// `KernelCalibration::of` over the planned GPU cores on Metal; CUDA
/// FlashAttention-2 TC prefill heuristic on NVIDIA GPUs).
fn device_pages_per_split() -> u32 {
    static PAGES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
            let cores =
                u32::try_from(unsafe { mlx_sys::mlx_gpu_reported_core_count() }).unwrap_or(0);
            mlx_paged_attn::prefill_plan::pages_per_split(gpu_gen, cores)
        }
        #[cfg(not(target_os = "macos"))]
        {
            if crate::accelerator::cuda_ops_available() {
                // On CUDA, `mlx_paged_prefill_tc_d256_cuda` tiles Br=64 rows/CTA
                // (2 CTAs/SM), saturating the GPU at splits=1 for rows >= 256 up
                // to 16K context. 512 pages/split (16K tokens) keeps splits=1 at
                // 2K-16K (avoiding FP32 workspace writeback + reduce launches)
                // while ramping splits across 32K-128K contexts.
                512
            } else {
                mlx_paged_attn::prefill_plan::pages_per_split(0, 0)
            }
        }
    })
}

/// The position from which a query row of this device scores INT8 codes
/// over INT8 pages (`prefill_plan::int8_query_from`); `None` where it never
/// does.
fn device_int8_query_from() -> Option<u32> {
    static FROM: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: nullary FFI query.
            let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
            mlx_paged_attn::prefill_plan::int8_query_from(gpu_gen)
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    })
}

/// Whether this GPU builds the in-place prefill attention pipelines, asked
/// once per process.
pub(crate) fn device_prefill_mpp_builds() -> bool {
    static BUILDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BUILDS.get_or_init(|| {
        if !(crate::accelerator::host_has_metal() || crate::accelerator::host_has_cuda()) {
            return false;
        }
        // SAFETY: nullary probe that catches internally.
        let builds = unsafe { mlx_sys::mlx_paged_prefill_mpp_builds() };
        if !builds {
            tracing::warn!(
                target: "mlx_core::inference",
                event = "paged_prefill_portable",
                "this GPU cannot build the tensor-op paged prefill pipelines; prefill and \
                 verify attend through the varlen kernel"
            );
        }
        builds
    })
}

/// Whether this GPU + loaded `paged_attn.metallib` supports the Apple10
/// `MatmulLaneQuads` `M = 32` single-dispatch batched VerifyTree ABI.
fn device_muse_verify_batch_supported() -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            if !crate::accelerator::host_has_metal() {
                return false;
            }
            // SAFETY: nullary probe that catches internally.
            unsafe { mlx_muse_verify_batch_supported() }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    })
}

/// The pages a decode query at context length `context` reads: the first
/// retained logical block and the token count visible from it. Sliding
/// groups omit whole blocks before their live window (the kernel masks the
/// partial page by `sliding_window`); full-attention groups start at block 0.
///
/// The graph-native and raw decode routes both take their block table and
/// context length from here. The paged kernels partition by that context
/// length, so a route that saw the full table plus a mask would reduce the
/// same keys over different partitions and round to different bf16 bits.
pub(crate) fn decode_read_span(context: u32, sliding_window: u32, block_size: u32) -> (u32, u32) {
    let first_block = if sliding_window == 0 {
        0
    } else {
        context.saturating_sub(sliding_window) / block_size
    };
    (first_block, context - first_block * block_size)
}

/// Build the `block_ids` array for a paged-attention decode dispatch from
/// a `SequenceBlockTable`, starting at the first retained logical block
/// (see [`decode_read_span`]). Block IDs are `u32` ≥ 0 and bounded by
/// allocator capacity (far below `i32::MAX`), so the cast is safe. Pure
/// CPU — keeps the marshalling test cheap and runtime-independent.
pub fn build_decode_block_ids(table: &SequenceBlockTable, first_block: u32) -> Vec<i32> {
    table
        .blocks()
        .iter()
        .skip(first_block as usize)
        .map(|b| b.block_id as i32)
        .collect()
}

/// Build the `block_ids` array for a paged-attention prefill dispatch that
/// only needs the first `required_tokens` logical tokens from a request's block
/// table. Normal suffix prefill records exactly through the current chunk; a
/// cached-prefix replay can have `block_table.num_tokens()` already advanced to
/// the full cached prefix while each replay chunk attends over a subrange.
pub(crate) fn build_prefill_block_ids_for_total(
    table: &SequenceBlockTable,
    required_tokens: u32,
    block_size: u32,
) -> Result<Vec<i32>, String> {
    if block_size == 0 {
        return Err("block_size must be > 0".to_string());
    }
    if required_tokens == 0 {
        return Ok(Vec::new());
    }

    let required_blocks = required_tokens.div_ceil(block_size) as usize;
    if table.blocks().len() < required_blocks {
        return Err(format!(
            "block table has {} blocks, but {required_tokens} tokens at block_size \
             {block_size} require {required_blocks} blocks",
            table.blocks().len()
        ));
    }

    Ok(table
        .blocks()
        .iter()
        .take(required_blocks)
        .map(|b| b.block_id as i32)
        .collect())
}

/// Result of a prefix-cache lookup.
#[derive(Debug)]
pub struct CachedPrefix {
    /// Physical blocks reused from the prefix cache (refcount already incremented).
    pub blocks: Vec<Arc<PhysicalBlock>>,
    /// Number of tokens covered by `blocks` (always a multiple of `block_size`).
    pub cached_token_count: u32,
}

struct AttachedCachedPrefix {
    blocks: Vec<Arc<PhysicalBlock>>,
    cached_blocks: usize,
    cached_token_count: u32,
    cold_restored_blocks: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedTurnPlanReason {
    ContinuedLivePrefix,
    ContinueFailedReset,
    FreshReset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedTurnPlan {
    pub cached_prefix_len: u32,
    pub continued_live_prefix: bool,
    pub allocated_blocks: u32,
    pub cached_blocks: usize,
    pub cold_restored_blocks: u32,
    pub total_budget: u32,
    pub suffix_len: u32,
    pub reason: PagedTurnPlanReason,
}

impl PagedTurnPlan {
    /// Where the reused prompt prefix came from: `"warm_live"`, `"cold_cache"`,
    /// `"ram_state"`, or `"none"`.
    pub fn prefix_match_source(&self) -> &'static str {
        if self.cached_prefix_len == 0 {
            "none"
        } else if self.continued_live_prefix {
            "warm_live"
        } else if self.cold_restored_blocks > 0 {
            "cold_cache"
        } else {
            "ram_state"
        }
    }
}

mod turn_admission_types {
    use std::time::Duration;

    use super::{PagedRestoreTicket, PagedTurnPlan};

    /// Two-phase result of scheduler-aware turn preparation.
    ///
    /// Dense Qwen cold restores return `Waiting` after hot-prefix lookup and
    /// destination reservation. The scheduler can then run peer rows until
    /// [`super::PagedKVCacheAdapter::poll_restore`] completes the model-thread commit.
    pub enum PagedTurnAdmission {
        Ready(PagedTurnPlan),
        Waiting {
            provisional: PagedTurnPlan,
            restore: Box<PagedRestoreTicket>,
        },
    }

    pub enum PagedRestorePoll {
        Pending,
        Ready {
            plan: PagedTurnPlan,
            bytes_restored: u64,
            wait: Duration,
        },
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use turn_admission_types::{PagedRestorePoll, PagedTurnAdmission};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use turn_admission_types::{PagedRestorePoll, PagedTurnAdmission};

/// What a landed [`ChainPrefetch`] tells the next armed lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LandedStateChain {
    depth: usize,
    restored_blocks: usize,
}

/// Process-local Metal/MLX memory counters captured once for a prefill chunk.
///
/// `metal_current_allocated_bytes` includes buffers allocated outside MLX's
/// allocator, notably [`LayerKVPool`]'s private Metal K/V buffers. The MLX
/// counters remain useful for identifying reclaimable cache and the allocator
/// limit. Consumers combine both bounds rather than treating either one as a
/// complete process-memory measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagedPrefillMemorySnapshot {
    pub allocator_active_bytes: Option<u64>,
    pub allocator_cached_bytes: Option<u64>,
    pub allocator_limit_bytes: Option<u64>,
    pub metal_recommended_working_set_bytes: Option<u64>,
    pub metal_current_allocated_bytes: Option<u64>,
    pub paged_pool_allocated_bytes: Option<u64>,
}

/// The sliding window a **dense** (gathered-K/V) attention route must apply,
/// handed out only by the adapter that owns the K/V.
///
/// This is the crate's default-deny gate for the defect class where a route
/// that has no kernel-side window silently attends the whole context. The
/// dense readers ([`PagedKVCacheAdapter::gather_kv_for_dense_cache_hit_prefill`]
/// and [`PagedKVCacheAdapter::read_kv_range_for_dense_attention`]) return one
/// of these **alongside** the K/V, so a caller cannot obtain
/// placeholder-laden dense K/V for a windowed group without also holding the
/// window it has to mask with. The window-blind spellings
/// ([`PagedKVCacheAdapter::gather_kv_for_prefill_sdpa`],
/// [`PagedKVCacheAdapter::read_kv_range`]) refuse a windowed group instead of
/// serving it, which is vLLM's `AttentionBackend::supports_sliding_window()`
/// defaulting to `False` expressed in Rust: a route that cannot express a
/// window is not selectable, model-independently
/// (`vllm/v1/attention/backend.py:260-262`, refusal assembled at `:385-386`).
///
/// There is deliberately no public constructor, no `Default` and no public
/// field, so a literal `0` cannot be substituted for a live adapter read at
/// any dense call site -- `dense_attention(.., 0, ..)` does not type-check.
/// The `#[cfg(test)]` constructor exists for table-driven policy tests and is
/// unavailable to production code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseAttentionWindow(u32);

impl DenseAttentionWindow {
    /// Window in tokens. `0` means the group is global (full causal).
    pub fn tokens(self) -> u32 {
        self.0
    }

    /// Whether this group has a window at all.
    pub fn is_windowed(self) -> bool {
        self.0 != 0
    }

    /// Policy-test constructor. Not available to production code, so the only
    /// production source of a window remains the adapter that owns the K/V.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn for_test(tokens: u32) -> Self {
        Self(tokens)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PagedBlockTelemetry {
    pub total_blocks: u32,
    pub max_total_blocks: u32,
    pub free_blocks: u32,
    /// Every cache-only block, marked chains included.
    pub reclaimable_blocks: u32,
    /// The cache-only blocks `allocate` may take.
    pub evictable_blocks: u32,
    pub allocated_blocks: u32,
}

pub type SeqId = u32;

mod paged_ragged_row {
    use super::SeqId;

    /// One request-local slice inside a packed ragged scheduler step.
    ///
    /// Query rows for each entry are contiguous in scheduler order. The adapter
    /// uses `first_logical_position` both for K/V slot writes and to verify that
    /// the request cursor was advanced by exactly `query_len` before execution.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct PagedRaggedRow {
        pub seq_id: SeqId,
        pub first_logical_position: u32,
        pub query_len: u32,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_ragged_row::PagedRaggedRow;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_ragged_row::PagedRaggedRow;

mod paged_verify_multi_lane_spec {
    use super::SeqId;
    use crate::array::MxArray;

    /// One request lane inside a single-dispatch Apple10 `M = 32` batched
    /// verify / verify-tree attention launch (`1..=8` lanes).
    #[derive(Clone, Copy)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub struct PagedVerifyMultiLaneSpec<'a> {
        pub seq_id: SeqId,
        pub committed: u32,
        pub rows: u32,
        pub q_row_offset: u32,
        pub tree_rows: Option<&'a MxArray>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_verify_multi_lane_spec::PagedVerifyMultiLaneSpec;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_verify_multi_lane_spec::PagedVerifyMultiLaneSpec;

/// All state whose meaning is scoped to one logical sequence.
///
/// `PagedKVCacheAdapter` keeps the selected sequence in a hot workspace so
/// the established single-row code does not pay a hash lookup at every layer.
/// Switching sequences moves that whole workspace into/out of `requests`.
/// Nothing in this struct is model-global: the allocator, physical K/V pool,
/// cold-tier manager, and native pool dependency chain remain
/// on the adapter itself.
pub struct PagedRequestState {
    block_table: SequenceBlockTable,
    /// Lowest logical block index that may still hold a live physical block
    /// (every index `< first_unpruned_swa_block` has already been replaced by
    /// `null_block`). Keeps `prune_sliding_window_at_basis` O(1) per step.
    first_unpruned_swa_block: usize,
    cached_token_count: u32,
    request_tokens: Vec<u32>,
    already_registered: bool,
    prefix_lookup_done: bool,
    cache_salt: Option<u64>,
    restored_sidecar: Option<mlx_paged_attn::ColdSidecar>,
    aux_prefix_unbacked: bool,
    cold_capture: ColdCaptureOutcome,
    /// The attention-metadata caches parked with this request's workspace.
    /// Swapped wholesale into `PagedMetadataCache::request` on
    /// re-activation, so a parked request resumes with exactly the
    /// metadata wave it left.
    meta: RequestMetadataCaches,
}

impl PagedRequestState {
    fn new(seq_id: SeqId, block_size: u32) -> Self {
        Self {
            block_table: SequenceBlockTable::new(seq_id, block_size),
            first_unpruned_swa_block: 0,
            cached_token_count: 0,
            request_tokens: Vec::new(),
            already_registered: false,
            prefix_lookup_done: false,
            cache_salt: None,
            restored_sidecar: None,
            aux_prefix_unbacked: false,
            cold_capture: ColdCaptureOutcome::default(),
            meta: RequestMetadataCaches::default(),
        }
    }
}

/// Per-model session-friendly KV cache adapter.
///
/// Holds one model-global `BlockAllocator` / `LayerKVPool` and a request-keyed
/// logical state table. The selected row occupies a hot workspace for the
/// single-row helpers; all other live rows remain parked in `requests`.
pub struct PagedKVCacheAdapter {
    allocator: Arc<Mutex<BlockAllocator>>,
    layer_kv_pool: Arc<LayerKVPool>,
    block_size: u32,
    /// Positive for a scheduler-owned sliding-window group. Such a group
    /// keeps the logical block table dense (old positions map to one reserved
    /// null block) while releasing physical blocks that are wholly left of
    /// the live window. `0` retains the ordinary full-attention semantics.
    sliding_window: u32,
    /// Logical context limit. Full-attention adapters derive this from their
    /// pool's MAXIMUM physical capacity (`max_num_blocks`, which the live
    /// pool grows toward); sliding adapters decouple it from the bounded
    /// live pool.
    logical_max_tokens: u32,
    /// Permanently reserved placeholder used by sparse sliding block tables.
    /// It is never written or freed through a request lifecycle; the paged
    /// attention mask guarantees placeholder positions are outside the live
    /// window before their original physical block is reclaimed.
    null_block: Option<Arc<PhysicalBlock>>,

    /// Parked logical requests keyed exactly like vLLM's `req_to_blocks`.
    /// The selected request lives in the hot fields below and is identified by
    /// `active_seq`; `request_count` accounts for both locations.
    requests: HashMap<SeqId, PagedRequestState>,
    active_seq: Option<SeqId>,

    /// Block table for the active request. None between requests.
    block_table: Option<SequenceBlockTable>,

    /// Lowest logical block index for the active request that may still hold
    /// a non-null physical block (`prune_sliding_window_at_basis` O(1) cursor).
    first_unpruned_swa_block: usize,

    /// Tokens reused from the prefix cache (NOT prefilled by this request).
    cached_token_count: u32,

    /// Full token sequence for the active request, in order. Used by
    /// `register_full_blocks_for_reuse` on completion.
    request_tokens: Vec<u32>,

    /// Whether `register_full_blocks_for_reuse` has already been called for
    /// the active request. Reset to `false` by `reset_for_new_request` and
    /// `release_request`. Used to make the registration call idempotent
    /// within a single request — repeated calls would otherwise leak
    /// references via repeated `incref` of the freshly-allocated blocks.
    already_registered: bool,

    /// Whether `find_cached_prefix` has already been called for the active
    /// request (regardless of hit or miss). Reset to `false` by
    /// `reset_for_new_request` and `release_request`. A second call would
    /// re-enter the allocator and could either duplicate prefix blocks (on
    /// a hit-then-hit) or graft a newly-arrived prefix into a request whose
    /// miss path already started (race with concurrent `register_prefix` on
    /// the shared allocator). Both violate the documented at-most-once
    /// lifecycle.
    prefix_lookup_done: bool,

    /// Prefix-cache security domain bound to the active logical request.
    /// A live continuation is valid only in the same domain; changing the salt
    /// forces the normal release + fresh lookup path even when tokens match.
    request_cache_salt: Option<u64>,

    /// Optional SSD cold tier for persisting full blocks across process
    /// restarts. `None` (the default) keeps persistence fully off. Lives
    /// for the adapter's whole lifetime — cross-request prefix reuse spans
    /// requests, so per-request resets must not clear it.
    cold_tier: Option<ColdTierContext>,

    /// One-shot cold-restore suppressor armed by an EXPLICIT command reset
    /// (`release_request_and_purge_prefix_cache`). The command reset's
    /// contract is a fully cold state, but purging only the hot prefix cache
    /// leaves the just-cleared prefix restorable from the SSD cold tier, so
    /// the immediate reset-then-rerun would take the suffix-prefill path
    /// (different bf16 reduction order) instead of a cold full prefill. When
    /// set, the NEXT `find_cached_prefix_inner` skips the cold-restore branch
    /// and clears this flag; later same-prompt turns restore normally. Not
    /// armed by the per-turn `release_request` path.
    suppress_cold_restore_once: bool,
    /// The depth of the disk state the next prefix lookup resumes at: on a
    /// state-backed tier the only cold walk, restoring the state's chain
    /// below it whole or not at all. Taken by that lookup; the turn's
    /// prepare drops one no lookup took.
    state_restore: Option<usize>,
    /// The last prepare's prefix ends in KV blocks a disk state's restore
    /// brought back: only that state's GDN cell backs it.
    state_restored: bool,
    /// A [`ChainPrefetch`] already brought the armed state's chain back:
    /// the next lookup armed at that depth runs hot only and reports these
    /// blocks as restored. Taken by that lookup, as `state_restore` is.
    landed_state_chain: Option<LandedStateChain>,

    /// Auxiliary state the last prefix lookup restored, for the caller to
    /// install before it resumes from the cached prefix. Always `None` unless
    /// the cold tier carries a [`ColdSidecarPolicy`], and — when `Some` — it is
    /// the validated state for EXACTLY `cached_token_count` tokens, because the
    /// restore walk reconciles the two together. Cleared at the start of every
    /// request so a stale turn's state can never be installed on a later one.
    restored_sidecar: Option<mlx_paged_attn::ColdSidecar>,

    /// Latch: the last prefix lookup handed this request a cached K/V prefix
    /// whose AUXILIARY (out-of-pool) half the adapter cannot vouch for.
    ///
    /// ## Why a latch and not a walk-side gate
    ///
    /// [`ColdTierWalk::restore_extend`] reconciles the SSD tier down to a
    /// sidecar-backed boundary, but it runs only on what the HOT prefix cache
    /// did NOT already cover — `find_longest_cache_hit*` is consulted first and
    /// its result is the walk's floor. So a pure hot hit takes the walk's
    /// `idx >= full_blocks` exit and no sidecar is ever produced. And the hot
    /// cache is guaranteed to contain such blocks: `restore_block` publishes
    /// every restored block through `BlockAllocator::publish_restored_prefix`
    /// (leaving it at refcount 2), phase 4's `free` on the reconciled-away tail
    /// only decrefs it to 1 so the cache-only entry SURVIVES, and ordinary
    /// end-of-turn `finalize_turn_keep_live*` /
    /// `register_full_blocks_for_reuse*` republishes the same blocks anyway.
    /// The very boundary the reconcile-down gate refused is therefore servable
    /// as a hot hit on the next lookup, with no state attached.
    ///
    /// Making a hot hit impossible would mean disabling the in-process prefix
    /// cache for every hybrid family — a large, permanent perf loss for a
    /// hazard the family can handle itself (GDN / sliding replay from token
    /// ids). So the gate is instead an explicit per-turn obligation: when the
    /// adapter cannot vouch for the auxiliary half, the family MUST call
    /// [`PagedKVCacheAdapter::confirm_aux_prefix_primed`] before it records a
    /// single token against that prefix. This field is that obligation, made
    /// machine-checked instead of conventional.
    ///
    /// SET by `find_cached_prefix{,_per_block}_inner`, and only when the cold
    /// tier carries a [`ColdSidecarPolicy`]. With `ColdContextBacking::KvOnly` (dense
    /// `qwen3`, and every adapter with no cold tier at all) it is never set, so
    /// those families are bit-for-bit unaffected: every enforcement point below
    /// short-circuits on `false`.
    ///
    /// CLEARED by `reset_for_new_request`, `release_request`, `continue_turn`
    /// (a live continuation never dropped the auxiliary half in the first
    /// place) and by a successful `confirm_aux_prefix_primed`.
    ///
    /// ENFORCED (`Err` while latched) by `record_tokens`,
    /// `finalize_turn_keep_live{,_per_block}` and
    /// `register_full_blocks_for_reuse{,_per_block}` — i.e. before any new K/V
    /// is written on top of the prefix, and before the resulting blocks are
    /// published for anyone else to reuse.
    aux_prefix_unbacked: bool,

    /// How many leading K/V blocks of the CURRENT request the cold tier's
    /// persisted chain covers after this turn's capture — the return of
    /// [`ColdTierWalk::capture_chain`], or 0 while no capture has run.
    ///
    /// A hybrid family captures its auxiliary sidecar right after finalize,
    /// and the sidecar is only ever selectable at a boundary the KV chain also
    /// reaches ([`ColdTierWalk::kv_chain_upper_bound`] is the descent's
    /// ceiling). Publishing this lets the family cap its sidecar boundary at
    /// the chain's real reach instead of writing a payload that can never be
    /// chosen. Cleared by `reset_for_new_request` / `release_request`.
    cold_capture: ColdCaptureOutcome,

    /// Per-turn budget handed to [`ColdTierWalk::capture_chain`]. Process-wide
    /// by default ([`ColdCaptureBudget::default`] reads the environment once);
    /// per-adapter so a test can drive a specific depth without a global.
    cold_capture_budget: ColdCaptureBudget,

    /// Shared `[1]` fp32 `1.0` scale array returned by
    /// [`Self::k_scale_array`] / [`Self::v_scale_array`] for a pool without
    /// scale planes. The decode write path requests a K and a V scale per
    /// layer per token, so allocating a fresh constant array at each call
    /// produced ~2×num_layers node creations per step.
    unit_kv_scale_array: MxArray,

    /// The attention-metadata cache cluster: every array/snapshot/probe
    /// whose payload is pure dispatch metadata (block tables, seq lens,
    /// slot mappings, memory snapshots, capability/stripe probes).
    /// Mutation points invalidate through the single
    /// [`PagedMetadataCache::invalidate`] funnel; request-scoped entries
    /// ride `meta.request` through the park/install cycle while the
    /// packed ragged wave, the D128 stripe plan, and the D512 capability
    /// stay model-global.
    ///
    /// Deliberately NOT inside: `native_pool_arrays` below carries lazy
    /// graph outputs tied to native-write ordering (a write dependency
    /// chain, not pure metadata), and `unit_kv_scale_array` is an eager
    /// constant.
    meta: PagedMetadataCache,

    /// Per-layer MLX views of the K/V pool (and an int8 pool's scale
    /// planes) that carry native `paged_kv_write` dependencies. When a
    /// native write returns `(k_pool', v_pool', k_scale', v_scale')`, later
    /// MLX paged-attention calls must consume those arrays instead of fresh
    /// raw pool views, otherwise MLX has no write-before-read graph edge.
    native_pool_arrays: Vec<Option<NativePoolArrays>>,

    /// Per-lane f32 workspaces written by in-place prefill / verify attention
    /// launches, chained through each launch's second output so layers within
    /// a lane reuse one slot without serializing concurrent lanes (Splash
    /// `RuntimeArenas` `AttentionPartials` / `AttentionStatistics`).
    prefill_workspaces: [Option<MxArray>; PREFILL_WORKSPACE_SLOTS],

    /// The load's int8 activations (Splash `--activations`): with `Auto`,
    /// a query row over INT8 pages at or past `int8_queries_from` scores
    /// INT8 codes. Constructed `Bf16`; a model's load sets its own.
    /// Not part of [`Self::cache_identity`].
    activations: crate::transformer::Activations,
    /// The planes id of a load whose planes change the projections' bits
    /// (the spread walk); `None` keeps the identity of a load without planes.
    planes_route: Option<String>,

    /// In-place prefill / verify launches of this adapter by query format:
    /// bf16 queries, INT8 queries (`q8q`).
    tile_query_launches: [u64; 2],

    /// Decode-family query rows of this adapter by query format: bf16
    /// queries, INT8 codes.
    decode_query_rows: [u64; 2],

    /// Test-only: the position rule's threshold in place of the device's.
    #[cfg(any(test, feature = "test-hooks"))]
    int8_query_threshold: Option<u32>,

    /// Optional hook invoked once per pool grow or shrink with the pool's
    /// new total K/V bytes (all layers, both sides). The cache-limit pool
    /// re-registration lands through this (see `set_pool_growth_notifier`);
    /// `None` (the default) is a no-op. Follows the `set_cold_tier`
    /// ownership pattern: the adapter shares the `Arc` with its caller.
    pool_growth_notifier: Option<Arc<dyn Fn(u64) + Send + Sync>>,

    /// Blocks one pool growth adds per shortage (a Splash KV extent), set on
    /// a pool that starts at a runway. Such a pool also grows before it
    /// evicts cached-only prefix blocks: a cached block is not free. `None`
    /// doubles and counts cached blocks as available.
    extent_growth_blocks: Option<u32>,

    /// When true on an extent-growth pool, [`Self::try_grow_pool`] jumps by
    /// extent-aligned geometric multiples (doubling `current` up to
    /// `extent_growth_max_step_blocks`) and steps down toward the linear
    /// extent when memory headroom or the governor declines the larger jump.
    extent_growth_geometric: bool,

    /// Maximum additional blocks added in a single geometric extent grow step
    /// (aligned to whole `extent_growth_blocks` multiples).
    extent_growth_max_step_blocks: Option<u32>,

    /// Block count of an extent-growth pool when its growth was set: the
    /// floor [`Self::try_release_pool_extents`] cuts down to.
    extent_runway_blocks: u32,

    /// The allocator's clock, read once at construction.
    recency: Arc<CacheRecency>,

    /// Stamp taken when a kept table's turn ended, per request. A release
    /// frees the table's blocks at this stamp.
    turn_end_stamps: HashMap<SeqId, u64>,

    /// Each sequence's last refused reservation (Splash
    /// `MemoryLedger::refused`). A `Mutex` so `check_wave_fits` stays
    /// `&self`; it is locked after the allocator, never before.
    refusals: Mutex<BTreeMap<SeqId, BlockRefusal>>,

    /// While set the pool keeps its size: no grow, no extent release.
    growth_hold: bool,

    /// Latched when a GPU stream synchronization or pool-write flush fails so
    /// a cleared one-shot MLX stream error cannot let a subsequent retry copy
    /// or publish incomplete KV pages before a full cache purge/reset (or a
    /// checked quarantine recovery drain when only quarantine pins latched it).
    gpu_sync_faulted: bool,
    /// Latched when a non-quarantine GPU sync / flush fault occurs (e.g. pool
    /// grow/shrink or disk prefix flush) so recovering quarantined rollback
    /// blocks via [`Self::try_recover_quarantined_blocks`] never prematurely
    /// clears an unrelated sticky fault before a full cache purge/reset.
    non_quarantine_sync_faulted: bool,
    /// Cumulative successful pool-grow timings, recorded exactly where
    /// [`Self::grow_pool_to`] emits the `[MLX_TRACE] paged pool_grow` line.
    /// Failed/partial grow attempts have no trace line stats and stay out.
    pool_grow_totals: PoolGrowStats,
    /// Monotonic counter incremented every time `record_gpu_sync_fault()` is
    /// called (never reset), so per-wave completion checks distinguish a NEW
    /// fault raised during an open wave from an older sticky `gpu_sync_faulted`
    /// left by a prior unrelated pool resize.
    gpu_sync_fault_epoch: u64,

    /// Physical blocks pinned out of `BlockAllocator` recycling when a rollback
    /// GPU stream fence fails and in-flight writes could not be proven drained.
    /// Each entry owns exactly one logical `PhysicalBlock::ref_count` (either
    /// transferred from a detached tail block or taken via `incref()` for a
    /// retained anchor / pre-reserved lookahead block), keeping its allocator
    /// `ref_count > 0` across `release_request` / `prune_sliding_window` until
    /// a full cache purge confirms the GPU streams are idle (or the adapter is
    /// dropped).
    quarantined_blocks: Vec<Arc<PhysicalBlock>>,
    /// Set of physical `block_id`s currently pinned in `quarantined_blocks`,
    /// used to deduplicate quarantine pins without double-counting `ref_count`.
    quarantined_block_ids: HashSet<u32>,

    /// The memory plan's ceiling a pool growth is probed against; `None`
    /// probes the automatic hard budget.
    memory_ceiling: Option<u64>,

    /// The memory governor's admission: set, a pool growth is a claim's
    /// allocation instead of a probe, and blocks held for waiting claims
    /// stay free.
    admission: Option<Arc<dyn PoolAdmission>>,

    /// Test-only override for the pre-grow headroom probe: receives the
    /// grow-target block count and returns the probe's `selected_blocks`.
    #[cfg(any(test, feature = "test-hooks"))]
    grow_headroom_probe_override: Option<Arc<dyn Fn(u32) -> Result<u32, String> + Send + Sync>>,

    /// Test-only override for `LayerKVPool::grow_to`: simulates Metal
    /// allocation rejections (untouched or partial) for specific targets.
    #[cfg(any(test, feature = "test-hooks"))]
    grow_to_override: Option<
        Arc<dyn Fn(&mlx_paged_attn::LayerKVPool, u32) -> Result<bool, String> + Send + Sync>,
    >,

    /// Test-only: prefill and verify take the varlen route on a GPU that
    /// builds the tensor-op pipelines.
    #[cfg(any(test, feature = "test-hooks"))]
    portable_prefill_forced: bool,
    /// Test-only: (rows, context) of every bf16 portable prefill launch.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[doc(hidden)]
    pub portable_prefill_launches: Vec<(u32, u32)>,
}

/// One layer's pool arrays as a native write consumes and returns them.
/// The scales are the int8 pool's `[num_blocks, num_kv_heads, block_size]`
/// f32 planes (Splash `splash_q8_scale_index`), else the unit `[1]` array.
struct PoolLayerArrays {
    key: MxArray,
    value: MxArray,
    k_scale: MxArray,
    v_scale: MxArray,
}

#[derive(Clone)]
struct NativePoolArrays {
    key: MxArray,
    value: MxArray,
    k_scale: MxArray,
    v_scale: MxArray,
    /// The index plane of a pool that has one, as the last index store
    /// returned it.
    index: Option<MxArray>,
    /// The UE8M0 index scale plane of an `Fp8E4M3Ue8m0` index pool, as the
    /// last index store returned it.
    index_scale: Option<MxArray>,
    dirty: bool,
    /// [`LayerKVPool::generation`] the views were built against. A grow
    /// swaps the pool's GPU buffers, so any consumer must rebuild when
    /// this no longer matches the live pool.
    generation: u64,
}

/// Snapshot of `PagedKVCacheAdapter::native_pool_arrays` used to protect
/// earlier committed lanes' lazy KV writes if a later peer lane aborts.
pub(crate) struct PendingPoolWritesSnapshot(Vec<Option<NativePoolArrays>>);

impl PagedKVCacheAdapter {
    /// Drop every cached per-layer pool view plus the whole request-scoped
    /// metadata wave. Pool growth swaps the underlying GPU buffers, so
    /// both halves must rebuild before the next dispatch.
    #[cfg(not(feature = "test-hooks"))]
    fn clear_native_graph_state(&mut self) {
        self.clear_native_graph_state_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn clear_native_graph_state(&mut self) {
        self.clear_native_graph_state_inner();
    }

    fn clear_native_graph_state_inner(&mut self) {
        self.native_pool_arrays
            .iter_mut()
            .for_each(|slot| *slot = None);
        self.clear_prefill_workspace();
        self.meta.invalidate(MetadataClear::ActiveRequest);
    }

    /// Construct a new adapter sharing the given allocator and layer
    /// KV-buffer pool.
    ///
    /// Validates:
    /// - `block_size == allocator.block_size()`
    /// - `block_size == layer_kv_pool.block_size()`
    /// - `allocator.num_blocks() == layer_kv_pool.num_blocks()`
    ///
    /// Any mismatch returns a descriptive `Err` — silently letting the
    /// adapter operate against mismatched logical/physical capacity would
    /// mask block-id-out-of-range write corruption.
    pub fn new(
        allocator: Arc<Mutex<BlockAllocator>>,
        layer_kv_pool: Arc<LayerKVPool>,
        block_size: u32,
    ) -> Result<Self, String> {
        Self::new_with_attention_kind(allocator, layer_kv_pool, block_size, 0, None)
    }

    /// Construct a bounded physical manager for one sliding-window KV group.
    ///
    /// Logical positions remain absolute up to `logical_max_tokens`; old
    /// physical blocks are replaced by a reserved null block after evaluation
    /// once every token in that block is older than `sliding_window`.
    ///
    /// `sliding_window` must fit an `i32`: the six paged dispatch sites carry
    /// it to the kernel's signed `sliding_window` slot, and the native
    /// validator rejects a negative one. See
    /// [`Self::new_with_attention_kind`] for why the check lives at
    /// construction rather than at each cast.
    pub fn new_sliding(
        allocator: Arc<Mutex<BlockAllocator>>,
        layer_kv_pool: Arc<LayerKVPool>,
        block_size: u32,
        sliding_window: u32,
        logical_max_tokens: u32,
    ) -> Result<Self, String> {
        if sliding_window == 0 {
            return Err("sliding_window must be positive".to_string());
        }
        if logical_max_tokens == 0 {
            return Err("logical_max_tokens must be positive".to_string());
        }
        Self::new_with_attention_kind(
            allocator,
            layer_kv_pool,
            block_size,
            sliding_window,
            Some(logical_max_tokens),
        )
    }

    /// The one choke point every constructor funnels through, so it is where
    /// the window's representability is settled.
    ///
    /// `sliding_window` is stored as `u32` because logical positions and token
    /// counts are unsigned, but every consumer downstream is signed: the six
    /// paged dispatch sites pass `self.sliding_window as i32` into the kernel's
    /// `sliding_window` slot, whose C++ validator rejects a negative value
    /// ("must be >= 0 (use 0 to disable the sliding mask)"), and
    /// `create_causal_mask`'s window width is `i32` too, where a negative width
    /// masks EVERY key — a silent, finite, plausible-looking wrong answer
    /// rather than an error. A window in `[2^31, 2^32-1]` is the only band that
    /// wraps, and refusing it here is what makes those casts provably
    /// non-negative. Checking once at construction keeps the six dispatch sites
    /// uniform (`self.sliding_window`, never a literal) instead of scattering
    /// six guards.
    fn new_with_attention_kind(
        allocator: Arc<Mutex<BlockAllocator>>,
        layer_kv_pool: Arc<LayerKVPool>,
        block_size: u32,
        sliding_window: u32,
        logical_max_tokens: Option<u32>,
    ) -> Result<Self, String> {
        if i32::try_from(sliding_window).is_err() {
            return Err(format!(
                "sliding_window {sliding_window} does not fit in an i32. The paged kernel's \
                 sliding_window slot and create_causal_mask's window width are both signed, \
                 so this window would arrive negative: the kernel rejects that, and a \
                 negative mask width masks every key instead of erroring."
            ));
        }
        let (allocator_block_size, allocator_num_blocks, allocator_max_num_blocks, recency) = {
            let guard = allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            (
                guard.block_size(),
                guard.num_blocks(),
                guard.max_num_blocks(),
                guard.recency(),
            )
        };
        if block_size != allocator_block_size {
            return Err(format!(
                "block_size mismatch: adapter requested {block_size}, allocator has \
                 {allocator_block_size}"
            ));
        }
        if block_size != layer_kv_pool.block_size() {
            return Err(format!(
                "block_size mismatch: adapter requested {block_size}, layer_kv_pool has \
                 {}",
                layer_kv_pool.block_size()
            ));
        }
        if allocator_num_blocks != layer_kv_pool.num_blocks() {
            return Err(format!(
                "num_blocks mismatch: allocator has {allocator_num_blocks}, layer_kv_pool has \
                 {}. The pool's GPU storage must cover every block the allocator can hand out.",
                layer_kv_pool.num_blocks()
            ));
        }
        if allocator_max_num_blocks != layer_kv_pool.max_num_blocks() {
            return Err(format!(
                "max_num_blocks mismatch: allocator has {allocator_max_num_blocks}, \
                 layer_kv_pool has {}. Pool growth must extend the allocator to every block \
                 the pool's storage can reach, or logical capacity desyncs from physical.",
                layer_kv_pool.max_num_blocks()
            ));
        }
        // Capacity surfaces derive from the MAXIMUM block count: the live
        // pool starts smaller and grows toward it, so deriving from the
        // current count would make logical capacity shrink and grow with
        // each realloc.
        let physical_capacity_tokens = layer_kv_pool.max_num_blocks().saturating_mul(block_size);
        let logical_max_tokens = logical_max_tokens.unwrap_or(physical_capacity_tokens);
        let null_block = if sliding_window == 0 {
            None
        } else {
            let mut guard = allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            Some(guard.allocate().ok_or_else(|| {
                "sliding-window adapter requires one reserved null block".to_string()
            })?)
        };
        let num_layers = layer_kv_pool.num_layers();
        let unit_kv_scale_array = MxArray::from_float32(&[1.0], &[1])
            .map_err(|e| format!("unit K/V scale array: {e}"))?;
        record_base_gpu_stream_if_default();
        Ok(Self {
            allocator,
            layer_kv_pool,
            block_size,
            sliding_window,
            logical_max_tokens,
            null_block,
            requests: HashMap::new(),
            active_seq: None,
            block_table: None,
            first_unpruned_swa_block: 0,
            cached_token_count: 0,
            request_tokens: Vec::new(),
            already_registered: false,
            prefix_lookup_done: false,
            request_cache_salt: None,
            cold_tier: None,
            suppress_cold_restore_once: false,
            state_restore: None,
            state_restored: false,
            landed_state_chain: None,
            restored_sidecar: None,
            aux_prefix_unbacked: false,
            cold_capture: ColdCaptureOutcome::default(),
            cold_capture_budget: ColdCaptureBudget::default(),
            unit_kv_scale_array,
            meta: PagedMetadataCache::default(),
            native_pool_arrays: (0..num_layers).map(|_| None).collect(),
            prefill_workspaces: [const { None }; PREFILL_WORKSPACE_SLOTS],
            activations: crate::transformer::Activations::Bf16,
            planes_route: None,
            tile_query_launches: [0; 2],
            decode_query_rows: [0; 2],
            #[cfg(any(test, feature = "test-hooks"))]
            int8_query_threshold: None,
            pool_growth_notifier: None,
            extent_growth_blocks: None,
            extent_growth_geometric: false,
            extent_growth_max_step_blocks: None,
            extent_runway_blocks: 0,
            recency,
            turn_end_stamps: HashMap::new(),
            refusals: Mutex::new(BTreeMap::new()),
            growth_hold: false,
            gpu_sync_faulted: false,
            non_quarantine_sync_faulted: false,
            pool_grow_totals: PoolGrowStats::default(),
            gpu_sync_fault_epoch: 0,
            quarantined_blocks: Vec::new(),
            quarantined_block_ids: HashSet::new(),
            memory_ceiling: None,
            admission: None,
            #[cfg(any(test, feature = "test-hooks"))]
            grow_headroom_probe_override: None,
            #[cfg(any(test, feature = "test-hooks"))]
            grow_to_override: None,
            #[cfg(any(test, feature = "test-hooks"))]
            portable_prefill_forced: false,
            #[cfg(any(test, feature = "test-hooks"))]
            portable_prefill_launches: Vec::new(),
        })
    }

    /// Grow this pool by whole extents of `blocks` per shortage, from free
    /// blocks only (Splash `KvPool::takeFreePages`: free pages, then a new
    /// extent; reclaim only after the extent is refused).
    pub fn set_extent_growth(&mut self, blocks: u32) {
        self.extent_growth_blocks = Some(blocks.max(1));
        self.extent_growth_geometric = false;
        self.extent_growth_max_step_blocks = None;
        self.extent_runway_blocks = self
            .allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .num_blocks();
    }

    /// Like [`Self::set_extent_growth`], but grows by extent-aligned geometric
    /// multiples of `min_extent` (doubling `current` capped at
    /// `max_step_blocks` per grow), stepping down by halves toward the linear
    /// extent if memory headroom or the governor declines the larger jump.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_extent_growth_geometric(&mut self, min_extent: u32, max_step_blocks: u32) {
        self.set_extent_growth_geometric_inner(min_extent, max_step_blocks);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_extent_growth_geometric(&mut self, min_extent: u32, max_step_blocks: u32) {
        self.set_extent_growth_geometric_inner(min_extent, max_step_blocks);
    }

    fn set_extent_growth_geometric_inner(&mut self, min_extent: u32, max_step_blocks: u32) {
        let extent = min_extent.max(1);
        self.set_extent_growth(extent);
        self.extent_growth_geometric = true;
        self.extent_growth_max_step_blocks = Some(max_step_blocks.max(extent));
    }

    /// Lower the extent-release shrink floor (`extent_runway_blocks`) to the
    /// memory plan's minimum runway when the pool was pre-allocated above its
    /// minimum runway (`plan.initial_blocks > plan.runway_blocks`), so memory
    /// pressure can still shrink free extents down to `runway_blocks`.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn set_extent_runway_blocks(&mut self, runway_blocks: u32) {
        self.set_extent_runway_blocks_inner(runway_blocks);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_extent_runway_blocks(&mut self, runway_blocks: u32) {
        self.set_extent_runway_blocks_inner(runway_blocks);
    }

    fn set_extent_runway_blocks_inner(&mut self, runway_blocks: u32) {
        let current = self
            .allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .num_blocks();
        self.extent_runway_blocks = runway_blocks.max(1).min(current);
    }

    /// Probe every later growth against the memory plan's ceiling.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_memory_ceiling(&mut self, ceiling_bytes: u64) {
        self.memory_ceiling = Some(ceiling_bytes);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_memory_ceiling(&mut self, ceiling_bytes: u64) {
        self.memory_ceiling = Some(ceiling_bytes);
    }

    /// The load's int8 activations (Splash `--activations`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_activations(&mut self, activations: crate::transformer::Activations) {
        self.activations = activations;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_activations(&mut self, activations: crate::transformer::Activations) {
        self.activations = activations;
    }

    /// The load's configured activation mode (Splash `--activations`).
    pub(crate) fn activations(&self) -> crate::transformer::Activations {
        self.activations
    }

    /// The position from which this adapter's query rows score INT8 codes,
    /// the same in every pass and launch (`prefill_plan::int8_query_from`):
    /// activations `Auto` over an INT8 pool of a head dimension the tile
    /// compiles, on a device that scores them. `None` keeps every query
    /// bf16.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn int8_queries_from(&self) -> Option<u32> {
        self.int8_queries_from_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn int8_queries_from(&self) -> Option<u32> {
        self.int8_queries_from_inner()
    }

    fn int8_queries_from_inner(&self) -> Option<u32> {
        if self.activations != crate::transformer::Activations::Auto
            || self.layer_kv_pool.cache_dtype() != mlx_paged_attn::metal::MetalDtype::Int8
            || !matches!(self.layer_kv_pool.config().head_size, 128 | 256)
        {
            return None;
        }
        let device_from = device_int8_query_from();
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(threshold) = self.int8_query_threshold
            && (device_from.is_some() || crate::accelerator::cuda_ops_available())
        {
            return Some(threshold);
        }
        device_from
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn int8_queries_active(&self) -> bool {
        self.int8_queries_from().is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn int8_queries_active(&self) -> bool {
        self.int8_queries_from().is_some()
    }

    /// The planes id the load's attached planes add to the identity.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_planes_route(&mut self, route: Option<String>) {
        self.planes_route = route;
    }

    /// The planes id the load's attached planes add to the identity.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_planes_route(&mut self, route: Option<String>) {
        self.planes_route = route;
    }

    /// The pool's dtype as a persistent cache identity names it (`Int8`),
    /// then ` ktm` on a page with token-major keys (its blocks have the
    /// bytes of a 32-token vLLM page in another order), then
    /// ` planes-route:<id>` when attached planes change the
    /// projections' bits. A state written under one never restores under
    /// another. The query mode is not part of it: queries are never stored,
    /// and both modes write the same page layout, but rows past the int8
    /// query start hold other values (Splash's namespace names no mode,
    /// `RuntimeResources`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn cache_identity(&self) -> String {
        self.cache_identity_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn cache_identity(&self) -> String {
        self.cache_identity_inner()
    }

    fn cache_identity_inner(&self) -> String {
        let mut identity = format!("{:?}", self.layer_kv_pool.cache_dtype());
        let ktm = self.layer_kv_pool.layout().keys_token_major;
        if ktm {
            identity.push_str(" ktm");
        }
        if let Some(route) = self.planes_route.as_deref() {
            identity = format!("{identity} {route}");
        }
        identity
    }

    /// Test-only: the position rule's threshold, where the rule is on.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_int8_query_threshold(&mut self, from: u32) {
        self.int8_query_threshold = Some(from);
    }

    /// In-place prefill / verify launches so far: `[bf16 queries, INT8
    /// queries]`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn tile_query_launches(&self) -> [u64; 2] {
        self.tile_query_launches
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn tile_query_launches(&self) -> [u64; 2] {
        self.tile_query_launches
    }

    /// Decode-family query rows so far: `[bf16 queries, INT8 codes]`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn decode_query_rows(&self) -> [u64; 2] {
        self.decode_query_rows
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn decode_query_rows(&self) -> [u64; 2] {
        self.decode_query_rows
    }

    /// The INT8 queries of a decode-family read by the position rule: the
    /// rows of `queries` `[R, Hq, D]` at KV indices `positions` at or past
    /// `int8_queries_from` score the tile's codes and score scale, the
    /// others keep their queries and `scale`. Returns the queries to read
    /// and the rows' score scales, `None` when no row reaches the
    /// threshold (no code kernel; the read is the bf16-query one).
    fn decode_queries(
        &mut self,
        queries: &MxArray,
        positions: &[u32],
        scale: f32,
    ) -> Result<(MxArray, Option<MxArray>), String> {
        let rows = positions.len() as u64;
        let Some(from) = self.int8_queries_from() else {
            self.decode_query_rows[0] += rows;
            return Ok((queries.clone(), None));
        };
        let coded = positions.iter().filter(|&&p| p >= from).count() as u64;
        self.decode_query_rows[0] += rows - coded;
        self.decode_query_rows[1] += coded;
        if coded == 0 {
            return Ok((queries.clone(), None));
        }
        require_paged_gpu_backend("decode_queries")?;
        let positions = positions
            .iter()
            .map(|&p| i32::try_from(p).map_err(|_| format!("query position {p} exceeds i32")))
            .collect::<Result<Vec<i32>, String>>()?;
        let positions = MxArray::from_int32(&positions, &[positions.len() as i64])
            .map_err(|e| format!("query codes: positions: {e}"))?;
        let mut codes = std::ptr::null_mut();
        let mut score_scales = std::ptr::null_mut();
        // SAFETY: both inputs are live arrays; the out pointers are written
        // only on success.
        let ok = unsafe {
            mlx_sys::mlx_paged_query_codes_forward(
                queries.as_raw_ptr(),
                positions.as_raw_ptr(),
                from,
                scale,
                &mut codes,
                &mut score_scales,
            )
        };
        if !ok || codes.is_null() || score_scales.is_null() {
            return Err(format!(
                "query codes: the op refused {} rows (from {from})",
                positions.size().unwrap_or(0)
            ));
        }
        let codes = MxArray::from_handle(codes, "paged_query_codes")
            .map_err(|e| format!("query codes: {e}"))?;
        let score_scales = MxArray::from_handle(score_scales, "paged_query_score_scales")
            .map_err(|e| format!("query codes: {e}"))?;
        Ok((codes, Some(score_scales)))
    }

    /// Admit every later growth through the memory governor (Splash
    /// `MemoryGovernor::allocationAdmission`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_admission(&mut self, admission: Arc<dyn PoolAdmission>) {
        self.admission = Some(admission);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_admission(&mut self, admission: Arc<dyn PoolAdmission>) {
        self.admission = Some(admission);
    }

    /// Blocks held for waiting claims ranked above the current claim; 0
    /// without the governor's admission.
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
        self.admission
            .as_ref()
            .map_or(0, |admission| admission.held_blocks())
    }

    /// The memory plan's ceiling, once the load set it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn memory_ceiling(&self) -> Option<u64> {
        self.memory_ceiling
    }

    /// The budget a growth probe sizes against.
    #[cfg(not(feature = "test-hooks"))]
    fn grow_probe_budget(&self) -> Result<u64, String> {
        self.grow_probe_budget_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn grow_probe_budget(&self) -> Result<u64, String> {
        self.grow_probe_budget_inner()
    }

    fn grow_probe_budget_inner(&self) -> Result<u64, String> {
        match self.memory_ceiling {
            Some(ceiling) => Ok(ceiling),
            None => crate::engine::memory_plan::automatic_hard_budget(),
        }
    }

    /// Blocks of one extent growth, if this pool grows by extents.
    pub fn extent_growth_blocks(&self) -> Option<u32> {
        self.extent_growth_blocks
    }

    /// Maximum shortfall (in blocks) allowed to grow the pool before evicting
    /// warm cached-only prefix blocks or idle peers.
    ///
    /// Linear-extent pools keep the single-extent cap (`extent_growth_blocks`);
    /// geometric-extent pools allow up to one authorized geometric step
    /// (`extent_growth_max_step_blocks`, falling back to `extent_growth_blocks`),
    /// while `try_grow_pool` still enforces `max_num_blocks`, headroom probes,
    /// and governor admission.
    pub fn pre_evict_growth_limit_blocks(&self) -> Option<u32> {
        if self.extent_growth_geometric {
            self.extent_growth_max_step_blocks
                .or(self.extent_growth_blocks)
        } else {
            self.extent_growth_blocks
        }
    }

    /// Blocks a reservation of `needed` must grow the pool by before
    /// `allocate` may evict a cached-only prefix block.
    ///
    /// Growth within [`Self::pre_evict_growth_limit_blocks`] (`needed - free <= limit`)
    /// preserves warm cache-only leaves so prefix reuse stays hot; larger jumps
    /// (`needed - free > limit`) subtract evictable dead leaves first so the
    /// pool never overshoots while unused cache blocks sit idle.
    #[cfg(not(feature = "test-hooks"))]
    fn grow_shortfall(&self, allocator: &BlockAllocator, needed: u32) -> u32 {
        self.grow_shortfall_inner(allocator, needed)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn grow_shortfall(&self, allocator: &BlockAllocator, needed: u32) -> u32 {
        self.grow_shortfall_inner(allocator, needed)
    }

    fn grow_shortfall_inner(&self, allocator: &BlockAllocator, needed: u32) -> u32 {
        let free_shortfall = needed.saturating_sub(allocator.num_free_blocks());
        if let Some(limit) = self.pre_evict_growth_limit_blocks()
            && allocator.num_blocks() < allocator.max_num_blocks()
            && free_shortfall <= limit
        {
            return free_shortfall;
        }
        needed.saturating_sub(allocator.free_or_evictable_blocks())
    }

    /// Wire the SSD cold tier into this adapter. Capture/restore paths key
    /// every persisted block off `ctx.fingerprint`.
    pub fn set_cold_tier(&mut self, ctx: ColdTierContext) {
        self.cold_tier = Some(ctx);
    }

    pub(crate) fn take_cold_tier(&mut self) -> Option<ColdTierContext> {
        self.cold_tier.take()
    }

    /// Install (or clear) the callback that fires once per pool grow or
    /// shrink with the pool's new total K/V bytes. The cache-limit pool
    /// re-registration wires this hook; `None` (the default) is a no-op.
    pub fn set_pool_growth_notifier(&mut self, notifier: Option<Arc<dyn Fn(u64) + Send + Sync>>) {
        self.pool_growth_notifier = notifier;
    }

    /// Test-only override for the pre-grow headroom probe; `None` restores
    /// the live Metal probe.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_grow_headroom_probe_override(
        &mut self,
        probe: Option<Arc<dyn Fn(u32) -> Result<u32, String> + Send + Sync>>,
    ) {
        self.grow_headroom_probe_override = probe;
    }

    /// Test-only override for `LayerKVPool::grow_to`; `None` restores the live
    /// Metal pool grow path.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_grow_to_override(
        &mut self,
        grow: Option<
            Arc<dyn Fn(&mlx_paged_attn::LayerKVPool, u32) -> Result<bool, String> + Send + Sync>,
        >,
    ) {
        self.grow_to_override = grow;
    }

    /// The cold-tier context this adapter persists through, if any. Exposed so
    /// a hybrid family can write its own auxiliary sidecar under the SAME
    /// manager and fingerprint the K/V chain uses — a sidecar keyed off a
    /// different identity could never be selected.
    pub fn cold_tier(&self) -> Option<&ColdTierContext> {
        self.cold_tier.as_ref()
    }

    /// Take the auxiliary state the last prefix lookup restored, if any.
    ///
    /// `Some` only for a family whose [`ColdTierContext::sidecar_policy`] is
    /// set, and then it is the validated state for exactly the prefix
    /// `find_cached_prefix*` reported — the restore walk reduces the KV prefix
    /// and the state together, so the caller can install this without
    /// re-checking the boundary. Taking it leaves `None` behind, so a caller
    /// that installs state once cannot accidentally install it twice.
    /// The next prefix lookup resumes at the disk state `depth` deep (Splash
    /// restores a disk state's chain with the state).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn arm_state_restore(&mut self, depth: u32) {
        self.state_restore = Some(depth as usize);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn arm_state_restore(&mut self, depth: u32) {
        self.state_restore = Some(depth as usize);
    }

    /// The last prepare's prefix came back with an armed disk state's chain.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn state_restored(&self) -> bool {
        self.state_restored
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn state_restored(&self) -> bool {
        self.state_restored
    }

    pub fn take_restored_sidecar(&mut self) -> Option<mlx_paged_attn::ColdSidecar> {
        self.restored_sidecar.take()
    }

    /// How many leading K/V blocks of this request the persisted cold chain
    /// covers after the last capture. See the `cold_capture` field doc; `0`
    /// when nothing was captured (no tier, no finalize yet, or the chain broke
    /// on its very first block).
    pub fn cold_captured_blocks(&self) -> u32 {
        self.cold_capture.blocks.try_into().unwrap_or(u32::MAX)
    }

    /// Full outcome of the last capture walk: reach, how much of it this turn
    /// wrote, how long it took, and why it stopped.
    pub fn cold_capture(&self) -> ColdCaptureOutcome {
        self.cold_capture
    }

    /// The per-turn capture budget this adapter walks under.
    pub fn cold_capture_budget(&self) -> ColdCaptureBudget {
        self.cold_capture_budget
    }

    /// Override the per-turn capture budget. Tests drive a specific depth
    /// through this rather than through the process-wide environment read.
    pub fn set_cold_capture_budget(&mut self, budget: ColdCaptureBudget) {
        self.cold_capture_budget = budget;
    }

    /// Whether the prefix this request is resuming from has an auxiliary
    /// (out-of-pool) half the adapter cannot vouch for. See
    /// [`Self::confirm_aux_prefix_primed`] and the `aux_prefix_unbacked` field
    /// doc. Always `false` for a family with no [`ColdSidecarPolicy`].
    pub fn aux_prefix_unbacked(&self) -> bool {
        self.aux_prefix_unbacked
    }

    /// Decide whether the prefix just handed back leaves an unmet auxiliary
    /// obligation.
    ///
    /// `false` — the only possible answer without a [`ColdSidecarPolicy`] —
    /// means either the family keeps ALL of its cross-token state inside the
    /// paged pool, or the restore walk handed back state that backs exactly the
    /// prefix it returned.
    ///
    /// Thin wrapper: the decision logic lives in
    /// [`cold_tier::aux_prefix_state_missing`]; the fields it consults stay
    /// adapter-owned because the latch's enforcement points (below, and the
    /// `record_tokens` / `register_*` / `finalize_*` callers of
    /// [`Self::ensure_aux_prefix_primed`]) are adapter methods.
    fn aux_prefix_state_missing(&self, cold_restored_blocks: usize) -> bool {
        cold_tier::aux_prefix_state_missing(
            self.cold_tier.as_ref(),
            self.cached_token_count,
            cold_restored_blocks,
            self.restored_sidecar.as_ref(),
        )
    }

    /// The family acknowledges that it has established the auxiliary
    /// (out-of-pool) state for exactly `primed_tokens` of cached prefix — GDN
    /// recurrent state for `qwen3_5*`, sliding-window `RotatingKVCache` state
    /// for `gemma4` — and clears the obligation the prefix lookup latched.
    ///
    /// Call this at the ONE point per family where the auxiliary half is
    /// provably in hand: immediately after the "already primed, or replay the
    /// prefix now" decision, and BEFORE the first `record_tokens` of the turn.
    ///
    /// No-op unless the obligation is actually outstanding, so a family with no
    /// [`ColdSidecarPolicy`] (dense `qwen3` today) is unaffected, and so is a
    /// live continuation — `continue_turn` never dropped the auxiliary half and
    /// leaves `cached_token_count` describing the PREVIOUS lookup, which the
    /// caller's live prefix length is not required to match.
    ///
    /// When the obligation IS outstanding, `primed_tokens` must equal the
    /// prefix the adapter reported (`cached_token_count`). A mismatch means the
    /// family primed a different boundary than the one it is about to resume
    /// from, which is exactly the corruption this gate exists to prevent, so it
    /// returns `Err` and leaves the latch set.
    pub fn confirm_aux_prefix_primed(&mut self, primed_tokens: u32) -> Result<(), String> {
        cold_tier::confirm_aux_prefix_primed(
            &mut self.aux_prefix_unbacked,
            self.cached_token_count,
            primed_tokens,
        )
    }

    /// Fail closed on any operation that would build on — or publish — a
    /// cached prefix whose auxiliary half nobody has established.
    fn ensure_aux_prefix_primed(&self, op: &str) -> Result<(), String> {
        cold_tier::ensure_aux_prefix_primed(self.aux_prefix_unbacked, self.cached_token_count, op)
    }

    fn bind_request_cache_salt(&mut self, cache_salt: u64, op: &str) -> Result<(), String> {
        match self.request_cache_salt {
            Some(bound) if bound != cache_salt => Err(format!(
                "{op}: cache_salt changed within one live request (bound={bound}, requested={cache_salt}); release the request and start a fresh cache-domain lookup"
            )),
            Some(_) => Ok(()),
            None => {
                self.request_cache_salt = Some(cache_salt);
                Ok(())
            }
        }
    }

    /// Shared per-layer K/V pool. Exposed so callers can fold the pool's
    /// cache layout (block size, layers, heads, head size, dtype) into the
    /// cold-tier fingerprint.
    pub fn layer_kv_pool(&self) -> &Arc<LayerKVPool> {
        &self.layer_kv_pool
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn allocator(&self) -> &Arc<Mutex<BlockAllocator>> {
        &self.allocator
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn allocator(&self) -> &Arc<Mutex<BlockAllocator>> {
        &self.allocator
    }

    fn take_active_request_state(&mut self) -> Result<PagedRequestState, String> {
        let seq_id = self
            .active_seq
            .ok_or_else(|| "no active paged request to park".to_string())?;
        let block_table = self.block_table.take().ok_or_else(|| {
            format!(
                "active paged request {seq_id} has no block table; request table is inconsistent"
            )
        })?;
        if block_table.seq_id != seq_id {
            let table_seq_id = block_table.seq_id;
            self.block_table = Some(block_table);
            return Err(format!(
                "active paged request id {seq_id} does not match block table id {table_seq_id}"
            ));
        }
        Ok(PagedRequestState {
            block_table,
            first_unpruned_swa_block: std::mem::take(&mut self.first_unpruned_swa_block),
            cached_token_count: std::mem::take(&mut self.cached_token_count),
            request_tokens: std::mem::take(&mut self.request_tokens),
            already_registered: std::mem::take(&mut self.already_registered),
            prefix_lookup_done: std::mem::take(&mut self.prefix_lookup_done),
            cache_salt: self.request_cache_salt.take(),
            restored_sidecar: self.restored_sidecar.take(),
            aux_prefix_unbacked: std::mem::take(&mut self.aux_prefix_unbacked),
            cold_capture: std::mem::take(&mut self.cold_capture),
            meta: self.meta.take_request(),
        })
    }

    fn install_active_request_state(&mut self, state: PagedRequestState) {
        let seq_id = state.block_table.seq_id;
        self.block_table = Some(state.block_table);
        self.first_unpruned_swa_block = state.first_unpruned_swa_block;
        self.cached_token_count = state.cached_token_count;
        self.request_tokens = state.request_tokens;
        self.already_registered = state.already_registered;
        self.prefix_lookup_done = state.prefix_lookup_done;
        self.request_cache_salt = state.cache_salt;
        self.restored_sidecar = state.restored_sidecar;
        self.aux_prefix_unbacked = state.aux_prefix_unbacked;
        self.cold_capture = state.cold_capture;
        self.meta.install_request(state.meta);
        self.active_seq = Some(seq_id);
    }

    fn park_active_request(&mut self) -> Result<(), String> {
        let Some(seq_id) = self.active_seq else {
            return Ok(());
        };
        if self.requests.contains_key(&seq_id) {
            return Err(format!(
                "paged request table already contains active sequence {seq_id}"
            ));
        }
        let state = self.take_active_request_state()?;
        let replaced = self.requests.insert(seq_id, state);
        debug_assert!(replaced.is_none(), "duplicate checked before state move");
        self.active_seq = None;
        Ok(())
    }

    /// Select an existing request without releasing the previously selected
    /// one. A missing id creates a fresh request slot.
    pub fn activate_request(&mut self, seq_id: SeqId) -> Result<(), String> {
        if self.active_seq == Some(seq_id) {
            return Ok(());
        }
        self.park_active_request()?;
        let state = self
            .requests
            .remove(&seq_id)
            .unwrap_or_else(|| PagedRequestState::new(seq_id, self.block_size));
        self.install_active_request_state(state);
        Ok(())
    }

    /// Begin a brand-new request while preserving every other live request.
    pub fn begin_request(&mut self, seq_id: SeqId) -> Result<(), String> {
        if self.active_seq == Some(seq_id) || self.requests.contains_key(&seq_id) {
            return Err(format!("paged request {seq_id} already exists"));
        }
        self.park_active_request()?;
        self.install_active_request_state(PagedRequestState::new(seq_id, self.block_size));
        Ok(())
    }

    pub fn active_seq_id(&self) -> Option<SeqId> {
        self.active_seq
    }

    pub fn request_count(&self) -> usize {
        self.requests.len() + usize::from(self.active_seq.is_some())
    }

    /// Active request plus parked keep-live tables, including exclusive seq 0
    /// which is never entered in `owner_sequences`.
    pub fn live_seq_ids(&self) -> Vec<SeqId> {
        let mut ids = Vec::with_capacity(self.requests.len().saturating_add(1));
        if let Some(seq_id) = self.active_seq {
            ids.push(seq_id);
        }
        ids.extend(self.requests.keys().copied());
        ids
    }

    pub fn current_token_count_for(&self, seq_id: SeqId) -> Option<u32> {
        if self.active_seq == Some(seq_id) {
            return Some(self.request_tokens.len() as u32);
        }
        self.requests
            .get(&seq_id)
            .map(|state| state.request_tokens.len() as u32)
    }

    pub fn request_tokens_for(&self, seq_id: SeqId) -> Option<&[u32]> {
        if self.active_seq == Some(seq_id) {
            return Some(&self.request_tokens);
        }
        self.requests
            .get(&seq_id)
            .map(|state| state.request_tokens.as_slice())
    }

    /// The salt `seq_id`'s request was bound to.
    pub(crate) fn request_cache_salt_for(&self, seq_id: SeqId) -> Option<u64> {
        if self.active_seq == Some(seq_id) {
            return self.request_cache_salt;
        }
        self.requests
            .get(&seq_id)
            .and_then(|state| state.cache_salt)
    }

    pub fn is_live_for_continue_for(&self, seq_id: SeqId) -> bool {
        if self.active_seq == Some(seq_id) {
            return self.is_live_for_continue();
        }
        self.requests
            .get(&seq_id)
            .is_some_and(|state| state.block_table.num_tokens() > 0 && state.already_registered)
    }

    pub fn block_table_for(&self, seq_id: SeqId) -> Option<&SequenceBlockTable> {
        if self.active_seq == Some(seq_id) {
            return self.block_table.as_ref();
        }
        self.requests.get(&seq_id).map(|state| &state.block_table)
    }

    /// Begin a new request. Releases any prior request's blocks first.
    /// `seq_id` is a logical request identifier (caller's choice; not
    /// interpreted by the adapter beyond passing it to `SequenceBlockTable`).
    pub fn reset_for_new_request(&mut self, seq_id: u32) -> Result<(), String> {
        // This is the single-request migration shim. It deliberately retains
        // its historical destructive semantics; the scheduler uses
        // `begin_request` / `activate_request` to preserve other rows.
        self.clear_refusal(seq_id);
        if self.active_seq.is_some() {
            self.release_request()?;
        }
        if self.requests.contains_key(&seq_id) {
            self.activate_request(seq_id)?;
            self.release_request()?;
        }
        self.begin_request(seq_id)
    }

    /// Prepare an active turn using the adapter lifecycle shared by paged
    /// model integrations.
    ///
    /// This chooses between a live continuation (the previous turn called
    /// `finalize_turn_keep_live`, preserving the partial trailing block) and
    /// a fresh prefix-cache lookup. It does not record suffix tokens; callers
    /// still feed those through `record_tokens` in their prefill loop.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn prepare_turn(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            PrefixKeys::Uniform(extra_keys),
            cache_salt,
            skip_lookup,
            None,
            SuffixBooking::Prompt,
        )
    }

    /// Variant of [`Self::prepare_turn`] that caps the cache-hit prefix length.
    ///
    /// This mirrors vLLM's exact-prefix handling: when all prompt tokens are
    /// cached, the model still needs to recompute at least the final prompt
    /// token to produce logits. Callers can pass `prompt_len - 1`; because the
    /// block cache is block-granular, the actual hit length is rounded down by
    /// the allocator to full blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_turn_with_max_cache_hit_tokens(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            PrefixKeys::Uniform(extra_keys),
            cache_salt,
            skip_lookup,
            Some(max_cache_hit_tokens),
            SuffixBooking::Prompt,
        )
    }

    /// Scheduler-aware dense-family preparation with asynchronous SSD restore.
    ///
    /// Live continuations and families with auxiliary sidecars retain the
    /// established synchronous path. A fresh dense request performs only the
    /// hot lookup on the model thread, reserves every destination for the
    /// consecutive cold chain, and returns a ticket while filesystem work runs
    /// in the background.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_turn_with_async_restore(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<PagedTurnAdmission, String> {
        self.prepare_turn_with_async_restore_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            extra_keys,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_turn_with_async_restore(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<PagedTurnAdmission, String> {
        self.prepare_turn_with_async_restore_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            extra_keys,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_turn_with_async_restore_inner(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<PagedTurnAdmission, String> {
        let async_dense = self
            .cold_tier
            .as_ref()
            .is_some_and(ColdTierContext::kv_only);
        if !async_dense {
            return self
                .prepare_turn_with_max_cache_hit_tokens(
                    seq_id,
                    prompt_tokens,
                    total_budget,
                    reuse_cache,
                    extra_keys,
                    cache_salt,
                    skip_lookup,
                    max_cache_hit_tokens,
                )
                .map(PagedTurnAdmission::Ready);
        }

        self.activate_request(seq_id)?;
        let max_live_continue_tokens = usize::try_from(max_cache_hit_tokens).unwrap_or(usize::MAX);
        let can_continue = reuse_cache
            && self.is_live_for_continue()
            && self.request_cache_salt == Some(cache_salt)
            && prompt_tokens.starts_with(self.request_tokens())
            && self.request_tokens().len() <= max_live_continue_tokens;
        if can_continue {
            let result = self.prepare_turn_inner_mutating(
                seq_id,
                prompt_tokens,
                total_budget,
                reuse_cache,
                PrefixKeys::Uniform(extra_keys),
                cache_salt,
                skip_lookup,
                Some(max_cache_hit_tokens),
                SuffixBooking::Prompt,
                None,
            );
            if result.is_err() {
                let _ = self.release_request();
            }
            return result.map(PagedTurnAdmission::Ready);
        }

        let result = (|| {
            if self.block_table().is_some() {
                let _ = self.release_request();
            }
            self.reset_for_new_request(seq_id)?;
            let cold_suppressed = self.suppress_cold_restore_once;
            let prefix = self.find_cached_prefix_with_keys_inner(
                prompt_tokens,
                PrefixKeys::Uniform(extra_keys),
                cache_salt,
                skip_lookup,
                Some(max_cache_hit_tokens),
                false,
                None,
                false,
            )?;
            let cached_prefix_len = prefix.cached_token_count;
            let cached_blocks = prefix.cached_blocks;
            let lookup_len = usize::try_from(max_cache_hit_tokens)
                .unwrap_or(usize::MAX)
                .min(prompt_tokens.len());
            let lookup_tokens = &prompt_tokens[..lookup_len];
            let pending = if cold_suppressed || skip_lookup {
                None
            } else {
                if self.admission.is_some() {
                    let restorable = self.cold_tier.as_ref().map_or(0, |cold| {
                        let walk = ColdTierWalk {
                            cold,
                            pool: &self.layer_kv_pool,
                            allocator: &self.allocator,
                            block_size: self.block_size,
                            held: self.held_blocks(),
                        };
                        walk.probe_extend_blocks(
                            lookup_tokens,
                            cached_prefix_len as usize,
                            cache_salt,
                            |_| Some(extra_keys),
                        )
                    });
                    let restorable = u32::try_from(restorable).unwrap_or(u32::MAX);
                    if restorable > 0 {
                        let held = self.held_blocks();
                        let shortfall = self.grow_shortfall(
                            &self.allocator_guard(),
                            restorable.saturating_add(held),
                        );
                        if shortfall > 0 {
                            self.try_grow_pool(shortfall);
                        }
                    }
                }
                self.cold_tier.as_ref().and_then(|cold| {
                    let walk = ColdTierWalk {
                        cold,
                        pool: &self.layer_kv_pool,
                        allocator: &self.allocator,
                        block_size: self.block_size,
                        held: self.held_blocks(),
                    };
                    walk.begin_restore_extend(
                        lookup_tokens,
                        cached_prefix_len as usize,
                        cache_salt,
                        cold_tier::ColdBacking::Sidecar(None),
                        |_| Some(extra_keys),
                        |full_blocks| {
                            mlx_paged_attn::chain_hashes(
                                &lookup_tokens[..full_blocks * self.block_size as usize],
                                self.block_size,
                                extra_keys,
                                cache_salt,
                            )
                        },
                    )
                })
            };
            let suffix_len = total_budget.checked_sub(cached_prefix_len).ok_or_else(|| {
                format!(
                    "prepare_turn: cached_prefix_len {cached_prefix_len} exceeds total_budget {total_budget}"
                )
            })?;
            let reason = PagedTurnPlanReason::FreshReset;
            let Some(pending) = pending else {
                let allocated_blocks = self.allocate_suffix_blocks(total_budget)?;
                return Ok(PagedTurnAdmission::Ready(PagedTurnPlan {
                    cached_prefix_len,
                    continued_live_prefix: false,
                    allocated_blocks,
                    cached_blocks,
                    cold_restored_blocks: 0,
                    total_budget,
                    suffix_len,
                    reason,
                }));
            };
            let provisional = PagedTurnPlan {
                cached_prefix_len,
                continued_live_prefix: false,
                allocated_blocks: pending.reserved.len() as u32,
                cached_blocks,
                cold_restored_blocks: 0,
                total_budget,
                suffix_len,
                reason,
            };
            Ok(PagedTurnAdmission::Waiting {
                provisional,
                restore: Box::new(PagedRestoreTicket {
                    seq_id,
                    total_budget,
                    prompt_tokens: prompt_tokens.to_vec(),
                    hot_cached_prefix_len: cached_prefix_len,
                    hot_cached_blocks: cached_blocks,
                    reason,
                    job: pending.job,
                    reserved: Some(pending.reserved),
                    identities: pending.identities,
                    allocator: Arc::clone(&self.allocator),
                }),
            })
        })();
        if result.is_err() {
            let _ = self.release_request();
        }
        result
    }

    /// Poll and, once ready, commit one scheduler-owned restore ticket. Its
    /// uploads take chunks from `budget`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn poll_restore(
        &mut self,
        restore: &mut PagedRestoreTicket,
        budget: &mut RestoreUploadBudget,
    ) -> Result<PagedRestorePoll, String> {
        self.poll_restore_inner(restore, budget)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn poll_restore(
        &mut self,
        restore: &mut PagedRestoreTicket,
        budget: &mut RestoreUploadBudget,
    ) -> Result<PagedRestorePoll, String> {
        self.poll_restore_inner(restore, budget)
    }

    fn poll_restore_inner(
        &mut self,
        restore: &mut PagedRestoreTicket,
        budget: &mut RestoreUploadBudget,
    ) -> Result<PagedRestorePoll, String> {
        let Some(batch) = restore.job.poll_upload(
            &self.layer_kv_pool,
            restore.reserved.as_deref().unwrap_or_default(),
            &restore.identities,
            budget,
        ) else {
            return Ok(PagedRestorePoll::Pending);
        };
        let wait = restore.job.elapsed();
        self.activate_request(restore.seq_id)?;
        let manager = Arc::clone(
            &self
                .cold_tier
                .as_ref()
                .ok_or_else(|| "cold tier disappeared during restore".to_string())?
                .manager,
        );
        let reserved = restore.reserved.take().unwrap_or_default();
        let limit = restore.hot_cached_blocks + reserved.len();
        let committed = manager.commit_restore_batch(
            &self.layer_kv_pool,
            &self.allocator,
            batch,
            reserved,
            &restore.identities,
            wait,
        );
        cold_tier::trace_cold_restore_batch(
            committed.as_ref().map_or(0, |commit| commit.blocks.len()),
            restore.hot_cached_blocks,
            limit,
            committed.as_ref().map_or(0, |commit| commit.adopted),
            restore.job.stats(),
            wait,
            committed.is_some(),
            false,
        );
        let (blocks, bytes_restored) = committed
            .map(|commit| (commit.blocks, commit.bytes_restored))
            .unwrap_or_default();
        let restored_block_count = blocks.len();
        let restored_tokens = (blocks.len() as u32).saturating_mul(self.block_size);
        let cached_prefix_len = restore
            .hot_cached_prefix_len
            .saturating_add(restored_tokens);
        if cached_prefix_len > restore.total_budget
            || cached_prefix_len as usize > restore.prompt_tokens.len()
        {
            let mut allocator = self
                .allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for block in blocks {
                allocator.free(block);
            }
            return Err("asynchronous cold restore exceeded the prepared prompt".to_string());
        }
        if !blocks.is_empty() {
            if self.block_table.is_none() {
                let mut allocator = self
                    .allocator
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for block in blocks {
                    allocator.free(block);
                }
                return Err("restore commit has no active block table".to_string());
            }
            {
                let block_table = self.block_table.as_mut().ok_or_else(|| {
                    "presence checked before consuming restored blocks".to_string()
                })?;
                for block in blocks {
                    block_table.add_block(block);
                }
                block_table.set_num_tokens(cached_prefix_len);
            }
            self.first_unpruned_swa_block = 0;
            self.cached_token_count = cached_prefix_len;
            self.request_tokens.extend_from_slice(
                &restore.prompt_tokens
                    [restore.hot_cached_prefix_len as usize..cached_prefix_len as usize],
            );
        }
        let allocated_blocks = self.allocate_suffix_blocks(restore.total_budget)?;
        let suffix_len = restore.total_budget.saturating_sub(cached_prefix_len);
        Ok(PagedRestorePoll::Ready {
            plan: PagedTurnPlan {
                cached_prefix_len,
                continued_live_prefix: false,
                allocated_blocks,
                cached_blocks: restore.hot_cached_blocks + restored_block_count,
                cold_restored_blocks: u32::try_from(restored_block_count).unwrap_or(u32::MAX),
                total_budget: restore.total_budget,
                suffix_len,
                reason: restore.reason,
            },
            bytes_restored,
            wait,
        })
    }

    /// Start bringing a disk state's KV chain back beside other turns, with
    /// no file read on the model thread: pin the hot leading blocks of
    /// `prompt_tokens[..max_cache_hit_tokens]`, grow the pool for the rest
    /// (under the caller's claim, as the synchronous prepare grows it), hold
    /// the chain's files and `state_key` on the tier, reserve every
    /// destination and start the reader. The chain is the blocks below
    /// `depth`, every one on the tier. Touches no request state.
    ///
    /// Anything but `Started` leaves nothing behind.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_chain_prefetch(
        &mut self,
        prompt_tokens: &[u32],
        max_cache_hit_tokens: u32,
        depth: usize,
        keys: PrefixKeys<'_>,
        cache_salt: u64,
        state_key: Option<mlx_paged_attn::ColdCacheKey>,
    ) -> ChainPrefetchStart {
        self.begin_chain_prefetch_inner(
            prompt_tokens,
            max_cache_hit_tokens,
            depth,
            keys,
            cache_salt,
            state_key,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn begin_chain_prefetch(
        &mut self,
        prompt_tokens: &[u32],
        max_cache_hit_tokens: u32,
        depth: usize,
        keys: PrefixKeys<'_>,
        cache_salt: u64,
        state_key: Option<mlx_paged_attn::ColdCacheKey>,
    ) -> ChainPrefetchStart {
        self.begin_chain_prefetch_inner(
            prompt_tokens,
            max_cache_hit_tokens,
            depth,
            keys,
            cache_salt,
            state_key,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_chain_prefetch_inner(
        &mut self,
        prompt_tokens: &[u32],
        max_cache_hit_tokens: u32,
        depth: usize,
        keys: PrefixKeys<'_>,
        cache_salt: u64,
        state_key: Option<mlx_paged_attn::ColdCacheKey>,
    ) -> ChainPrefetchStart {
        let Some(cold) = self.cold_tier.as_ref().filter(|cold| cold.state_only()) else {
            return ChainPrefetchStart::Unavailable;
        };
        let manager = Arc::clone(&cold.manager);
        let block_size = self.block_size;
        let bs = block_size as usize;
        if bs == 0 || self.suppress_cold_restore_once {
            return ChainPrefetchStart::Unavailable;
        }
        let lookup_len = usize::try_from(max_cache_hit_tokens)
            .unwrap_or(usize::MAX)
            .min(prompt_tokens.len());
        if depth > lookup_len {
            return ChainPrefetchStart::Unavailable;
        }
        let lookup_tokens = &prompt_tokens[..lookup_len];
        let state_hold = state_key.map(|key| manager.hold_keys(vec![key]));
        // The landing's lookup reads a part page's fragment after the chain:
        // it stays on the tier until then.
        let part_hold = self
            .cold_tier
            .as_ref()
            .filter(|_| self.layer_kv_pool.layout().keys_token_major)
            .and_then(|cold| {
                ColdTierWalk {
                    cold,
                    pool: &self.layer_kv_pool,
                    allocator: &self.allocator,
                    block_size,
                    held: 0,
                }
                .part_page_key(lookup_tokens, depth, cache_salt, |index| keys.get(index))
            })
            .map(|key| manager.hold_keys(vec![key]));
        let (hot, hot_tokens) = self.allocator_guard().find_longest_cache_hit_with_keys(
            lookup_tokens,
            block_size,
            keys,
            cache_salt,
        );
        let pins = Arc::clone(&self.allocator);
        let release = move |blocks: Vec<Arc<PhysicalBlock>>| {
            let mut allocator = pins.lock().unwrap_or_else(|e| e.into_inner());
            for block in blocks {
                allocator.free(block);
            }
        };
        let restorable = (depth / bs).saturating_sub(hot.len());
        if restorable == 0 {
            release(hot);
            return ChainPrefetchStart::Hot;
        }
        if self.admission.is_some() {
            let restorable = u32::try_from(restorable).unwrap_or(u32::MAX);
            let held = self.held_blocks();
            let shortfall =
                self.grow_shortfall(&self.allocator_guard(), restorable.saturating_add(held));
            if shortfall > 0 {
                self.try_grow_pool(shortfall);
            }
        }
        let pending = self.cold_tier.as_ref().and_then(|cold| {
            ColdTierWalk {
                cold,
                pool: &self.layer_kv_pool,
                allocator: &self.allocator,
                block_size,
                held: self.held_blocks(),
            }
            .begin_restore_extend(
                lookup_tokens,
                hot_tokens,
                cache_salt,
                cold_tier::ColdBacking::State { depth },
                |index| keys.get(index),
                |full_blocks| {
                    keys.chain_hashes(&lookup_tokens[..full_blocks * bs], block_size, cache_salt)
                },
            )
        });
        let Some(pending) = pending else {
            let blocks = u32::try_from(restorable).unwrap_or(u32::MAX);
            let room = self
                .allocator_guard()
                .can_allocate(blocks.saturating_add(self.held_blocks()));
            release(hot);
            return if room {
                ChainPrefetchStart::Unavailable
            } else {
                ChainPrefetchStart::Refused { blocks }
            };
        };
        ChainPrefetchStart::Started(Box::new(ChainPrefetch {
            depth,
            hot,
            job: pending.job,
            reserved: Some(pending.reserved),
            identities: pending.identities,
            committed: None,
            bytes_restored: 0,
            failed: false,
            base: pending.base,
            limit: pending.limit,
            retried: false,
            allocator: Arc::clone(&self.allocator),
            _holds: pending
                .hold
                .into_iter()
                .chain(state_hold)
                .chain(part_hold)
                .collect(),
        }))
    }

    /// Records `blocks` a disk restore's destinations lacked for `seq_id`,
    /// as a refused reservation the ledger frees for.
    pub(crate) fn refuse_restore(&self, seq_id: SeqId, blocks: u32) {
        self.refuse(seq_id, blocks);
    }

    /// Upload what the prefetch's reader has ready, within `budget`, and
    /// once the read is whole publish the chain all at once. A landed
    /// prefetch keeps the chain pinned until it drops; drop it only after
    /// the landing's lookup took the chain.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn poll_chain_prefetch(
        &self,
        prefetch: &mut ChainPrefetch,
        budget: &mut RestoreUploadBudget,
    ) -> ChainPrefetchPoll {
        self.poll_chain_prefetch_inner(prefetch, budget)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn poll_chain_prefetch(
        &self,
        prefetch: &mut ChainPrefetch,
        budget: &mut RestoreUploadBudget,
    ) -> ChainPrefetchPoll {
        self.poll_chain_prefetch_inner(prefetch, budget)
    }

    fn poll_chain_prefetch_inner(
        &self,
        prefetch: &mut ChainPrefetch,
        budget: &mut RestoreUploadBudget,
    ) -> ChainPrefetchPoll {
        if let Some(committed) = prefetch.committed.as_ref() {
            return ChainPrefetchPoll::Landed {
                blocks: committed.len(),
                bytes_restored: prefetch.bytes_restored,
            };
        }
        if prefetch.failed {
            return ChainPrefetchPoll::Failed;
        }
        let Some(batch) = prefetch.job.poll_upload(
            &self.layer_kv_pool,
            prefetch.reserved.as_deref().unwrap_or_default(),
            &prefetch.identities,
            budget,
        ) else {
            return ChainPrefetchPoll::Pending;
        };
        let wait = prefetch.job.elapsed();
        let reserved = prefetch.reserved.take().unwrap_or_default();
        let committed = self.cold_tier.as_ref().and_then(|cold| {
            cold.manager.commit_restore_batch(
                &self.layer_kv_pool,
                &self.allocator,
                batch,
                reserved,
                &prefetch.identities,
                wait,
            )
        });
        cold_tier::trace_cold_restore_batch(
            committed.as_ref().map_or(0, |commit| commit.blocks.len()),
            prefetch.base,
            prefetch.limit,
            committed.as_ref().map_or(0, |commit| commit.adopted),
            prefetch.job.stats(),
            wait,
            committed.is_some(),
            prefetch.retried,
        );
        match committed {
            Some(commit) => {
                let blocks = commit.blocks.len();
                prefetch.bytes_restored = commit.bytes_restored;
                prefetch.committed = Some(commit.blocks);
                ChainPrefetchPoll::Landed {
                    blocks,
                    bytes_restored: commit.bytes_restored,
                }
            }
            None => {
                prefetch.failed = true;
                ChainPrefetchPoll::Failed
            }
        }
    }

    /// The next lookup armed at `prefetch`'s depth takes its landed chain
    /// hot (no grow, no synchronous walk) and reports it as a disk state's
    /// restore. Arm it right before that turn's prepare, with the turn's
    /// request active; a prefetch that has not landed arms nothing.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn arm_landed_chain(&mut self, prefetch: &ChainPrefetch) {
        self.arm_landed_chain_inner(prefetch);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn arm_landed_chain(&mut self, prefetch: &ChainPrefetch) {
        self.arm_landed_chain_inner(prefetch);
    }

    fn arm_landed_chain_inner(&mut self, prefetch: &ChainPrefetch) {
        self.landed_state_chain = prefetch
            .committed
            .as_ref()
            .map(|committed| LandedStateChain {
                depth: prefetch.depth,
                restored_blocks: committed.len(),
            });
    }

    /// Drops an armed landed chain no lookup took.
    pub(crate) fn disarm_landed_chain(&mut self) {
        self.landed_state_chain = None;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn landed_chain_armed(&self) -> bool {
        self.landed_state_chain.is_some()
    }

    /// Per-block-extra-keys variant of
    /// [`Self::prepare_turn_with_max_cache_hit_tokens`].
    ///
    /// This preserves the exact active-turn lifecycle of the uniform-key API:
    /// a compatible live request continues in place; otherwise the old request
    /// is released, a fresh request is installed, a capped prefix lookup runs,
    /// and enough blocks are allocated for `total_budget`. The only difference
    /// is that a cold lookup uses
    /// [`Self::find_cached_prefix_per_block_with_max_tokens`], so image-bearing
    /// prompts can isolate blocks by image content.
    ///
    /// Callers must use the same per-block key construction when publishing the
    /// completed request via [`Self::finalize_turn_keep_live_per_block`]. The
    /// vector must cover every full block the lookup may scan; a missing entry
    /// is treated as a cache-chain miss by the allocator. Finalization has the
    /// stricter convention that its key vector must cover every full block in
    /// the completed request.
    ///
    /// Live continuation does not perform a prefix-cache read and therefore
    /// does not compare `extra_keys_per_block`. The caller remains responsible
    /// for authorizing live continuation only when non-token inputs (for
    /// example, the ordered image-byte identity) still match the live request;
    /// pass `reuse_cache = false` after a media change.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_turn_per_block_with_max_cache_hit_tokens(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_per_block_with_max_cache_hit_tokens_and_chain(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            extra_keys_per_block,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            None,
        )
    }

    /// [`Self::prepare_turn_per_block_with_max_cache_hit_tokens`] with an
    /// optional caller-precomputed block hash chain (`precomputed_chain`) to
    /// skip re-hashing the prompt prefix during hot lookup and cold restore.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_turn_per_block_with_max_cache_hit_tokens_and_chain(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
        precomputed_chain: Option<&[u64]>,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_inner_with_chain(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            skip_lookup,
            Some(max_cache_hit_tokens),
            SuffixBooking::Prompt,
            precomputed_chain,
        )
    }

    /// [`Self::prepare_turn_per_block_with_max_cache_hit_tokens`] that books
    /// nothing past the prefix it reuses: each prefill chunk's
    /// `record_tokens` then books that chunk's end (Splash `Engine::workEndOf`
    /// for a prefill command).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_turn_per_block_booking_hit_only(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            /* reuse_cache */ true,
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            skip_lookup,
            Some(max_cache_hit_tokens),
            SuffixBooking::HitOnly,
        )
    }

    /// Discard a prepared cache-hit/live-continuation candidate and restart the
    /// same per-block-keyed request as a clean cold prefill.
    ///
    /// Hybrid VLMs use this after the paged K/V lookup succeeds but the
    /// corresponding recurrent-state sidecar does not. Reusing only the K/V
    /// half would produce a model state that never existed, so this helper
    /// releases every candidate block reference, skips the shared prefix cache,
    /// and allocates the full prompt from position zero.
    #[allow(clippy::too_many_arguments)]
    pub fn restart_prepared_turn_cold_per_block(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            /* reuse_cache */ false,
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            /* skip_lookup */ true,
            /* max_cache_hit_tokens */ Some(0),
            SuffixBooking::Prompt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_turn_inner(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        prefix_keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        booking: SuffixBooking,
    ) -> Result<PagedTurnPlan, String> {
        self.prepare_turn_inner_with_chain(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            prefix_keys,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            booking,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_turn_inner_with_chain(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        prefix_keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        booking: SuffixBooking,
        precomputed_chain: Option<&[u64]>,
    ) -> Result<PagedTurnPlan, String> {
        // Select only this request. Other live rows are parked in the request
        // table and must survive a prefix miss, failed continuation, or suffix
        // allocation failure on this row.
        self.state_restored = false;
        if let Err(error) = self.activate_request(seq_id) {
            self.state_restore = None;
            self.landed_state_chain = None;
            return Err(error);
        }
        let result = self.prepare_turn_inner_mutating(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            prefix_keys,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            booking,
            precomputed_chain,
        );
        self.state_restore = None;
        self.landed_state_chain = None;
        if result.is_err() {
            // Prefix lookup attaches cache-owned block references before suffix
            // allocation. A later allocation failure must not leave those
            // references (or an empty live request) pinned until another turn
            // happens to clean them up.
            let refused = self.refusal_of(seq_id);
            let held: HashSet<u32> = self
                .block_table()
                .map(|table| table.blocks().iter().map(|block| block.block_id).collect())
                .unwrap_or_default();
            let _ = self.release_request();
            // The release clears the refusal; the retry needs it. The hit
            // blocks it hands back are evictable now, but the retry hits them
            // again before it allocates its suffix, so they join the need.
            if let Some(blocks) = refused {
                let back = self
                    .allocator
                    .lock()
                    .map_or(0, |allocator| allocator.cache_only_among(&held).0);
                self.refuse(seq_id, blocks.saturating_add(back));
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_turn_inner_mutating(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
        reuse_cache: bool,
        prefix_keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        booking: SuffixBooking,
        precomputed_chain: Option<&[u64]>,
    ) -> Result<PagedTurnPlan, String> {
        let max_live_continue_tokens = max_cache_hit_tokens
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
            .unwrap_or(usize::MAX);
        let can_continue = reuse_cache
            && self.is_live_for_continue()
            && self.request_cache_salt == Some(cache_salt)
            && prompt_tokens.starts_with(self.request_tokens())
            && self.request_tokens().len() <= max_live_continue_tokens;

        let (
            cached_prefix_len,
            continued_live_prefix,
            allocated_blocks,
            cached_blocks,
            cold_restored_blocks,
            reason,
        ) = if can_continue {
            let booked = match booking {
                SuffixBooking::Prompt => total_budget,
                SuffixBooking::HitOnly => self.request_tokens().len() as u32,
            };
            match self.continue_turn(prompt_tokens, booked) {
                Ok((prior_token_count, newly_allocated)) => (
                    prior_token_count,
                    true,
                    newly_allocated,
                    self.num_allocated_blocks(),
                    0,
                    PagedTurnPlanReason::ContinuedLivePrefix,
                ),
                Err(_) => {
                    let _ = self.release_request();
                    self.reset_for_new_request(seq_id)?;
                    let prefix = self.find_cached_prefix_for_prepare(
                        prompt_tokens,
                        prefix_keys,
                        cache_salt,
                        skip_lookup,
                        max_cache_hit_tokens,
                        precomputed_chain,
                    )?;
                    let allocated = self.allocate_suffix_blocks(
                        booking.total(total_budget, prefix.cached_token_count),
                    )?;
                    (
                        prefix.cached_token_count,
                        false,
                        allocated,
                        prefix.cached_blocks,
                        prefix.cold_restored_blocks,
                        PagedTurnPlanReason::ContinueFailedReset,
                    )
                }
            }
        } else {
            if self.block_table().is_some() {
                let _ = self.release_request();
            }
            self.reset_for_new_request(seq_id)?;
            let prefix = self.find_cached_prefix_for_prepare(
                prompt_tokens,
                prefix_keys,
                cache_salt,
                skip_lookup,
                max_cache_hit_tokens,
                precomputed_chain,
            )?;
            let allocated = self
                .allocate_suffix_blocks(booking.total(total_budget, prefix.cached_token_count))?;
            (
                prefix.cached_token_count,
                false,
                allocated,
                prefix.cached_blocks,
                prefix.cold_restored_blocks,
                PagedTurnPlanReason::FreshReset,
            )
        };

        let suffix_len = total_budget.checked_sub(cached_prefix_len).ok_or_else(|| {
            format!(
                "prepare_turn: cached_prefix_len {cached_prefix_len} exceeds total_budget \
                 {total_budget}"
            )
        })?;

        Ok(PagedTurnPlan {
            cached_prefix_len,
            continued_live_prefix,
            allocated_blocks,
            cached_blocks,
            cold_restored_blocks,
            total_budget,
            suffix_len,
            reason,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn find_cached_prefix_for_prepare(
        &mut self,
        prompt_tokens: &[u32],
        prefix_keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        precomputed_chain: Option<&[u64]>,
    ) -> Result<AttachedCachedPrefix, String> {
        self.find_cached_prefix_with_keys_inner(
            prompt_tokens,
            prefix_keys,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            true,
            precomputed_chain,
            false,
        )
    }

    /// Look up the longest cached prefix matching `prompt_tokens` and
    /// populate the request's block_table with those blocks. Returns the
    /// cached prefix length so the caller knows where prefill must start.
    ///
    /// Calls `BlockAllocator::find_longest_cache_hit_with_keys` which increments
    /// refcount on matched blocks. The adapter takes ownership (`Arc` clones)
    /// so subsequent `release_request()` correctly decrements.
    ///
    /// ## Single-call lifecycle
    ///
    /// MUST be called at most once per request. A second call on the same
    /// request would re-append matched blocks to `block_table` (producing
    /// a duplicated prefix `[cached..., cached...]`), then any subsequent
    /// `allocate_suffix_blocks` would append the suffix AFTER the duplicate
    /// prefix; the slot math in `update_keys_values`
    /// (`logical_pos / block_size`) would map suffix-token writes into the
    /// duplicate prefix block instead of the freshly allocated suffix
    /// block, silently overwriting cached prefix KV. The lookup also
    /// double-increments the refcount on each matched block. The function
    /// rejects the second call with a descriptive `Err` rather than
    /// silently corrupting state — call `reset_for_new_request` first
    /// when starting a new request.
    ///
    /// ## Token-recording contract
    ///
    /// On a cache hit, the adapter automatically seeds its internal
    /// `request_tokens` buffer with the cached prefix tokens (the slice
    /// `prompt_tokens[..cached_token_count]`). Subsequent `record_tokens`
    /// calls APPEND to that buffer as usual — the caller does NOT need to
    /// know that the prefix tokens were skipped during prefill, nor does
    /// the caller need to replay them. The invariant
    /// `request_tokens.len() == block_table.num_tokens()` is maintained
    /// by the seed-on-hit + record_tokens flow, and
    /// `register_full_blocks_for_reuse` asserts it as belt-and-suspenders.
    ///
    /// ## `cache_salt`
    ///
    /// `cache_salt` is mixed into the FIRST block's hash only when it is
    /// non-zero. Pass `0` for "no salt". The first-block-only semantics align
    /// with vLLM (`vllm/v1/core/kv_cache_utils.py:521-531`); see
    /// [`mlx_paged_attn::BlockAllocator::find_longest_cache_hit`] for the
    /// full discussion. Callers that registered cached blocks with
    /// `cache_salt = A` must look those blocks back up with the same salt
    /// — a different salt isolates the first block, so the lookup misses
    /// at block 0 and the rest of the chain doesn't get walked (since the
    /// chain breaks on the first miss).
    ///
    /// ## `skip_lookup`
    ///
    /// When `true`, the adapter short-circuits the prefix-cache lookup
    /// before touching the allocator and returns the equivalent of a
    /// 0-block cache miss: empty `blocks`, `cached_token_count = 0`,
    /// empty `request_tokens`, `block_table.num_tokens = 0`, and
    /// `prefix_lookup_done = true`. This mirrors vLLM's
    /// `Request.skip_reading_prefix_cache` / the `get_computed_blocks`
    /// skip path (see `vllm/v1/request.py:169` and
    /// `vllm/v1/core/kv_cache_manager.py:199`): suppression is
    /// **read-side only** — `register_full_blocks_for_reuse*` are NOT
    /// gated and will still register the request's blocks for future
    /// hits. vLLM's use case is prompt-logprobs requests that need the
    /// model to recompute logprobs over the entire prompt, so reusing
    /// cached KV would skip that work; pooling-model defaults set the
    /// flag too (`vllm/v1/sampling_params.py:435`,
    /// `vllm/v1/pooling_params.py:93`). MLX-Node doesn't currently expose
    /// prompt-logprobs through the API; the parameter is plumbed for
    /// vLLM parity. Pass `false` for normal "may use cached prefix"
    /// behavior — every existing caller does.
    pub fn find_cached_prefix(
        &mut self,
        prompt_tokens: &[u32],
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
    ) -> Result<CachedPrefix, String> {
        self.find_cached_prefix_inner(
            prompt_tokens,
            extra_keys,
            cache_salt,
            skip_lookup,
            None,
            true,
        )
    }

    /// Variant of [`Self::find_cached_prefix`] that caps the lookup length
    /// before touching the allocator. This prevents over-incrementing block
    /// refcounts for cached blocks the caller plans to recompute.
    ///
    /// Production callers pass `max_cache_hit_tokens = prompt_tokens.len() - 1`
    /// to guarantee at least one suffix token survives for the prefill chunk
    /// — vLLM's exact-prefix corner-case fix. With the cap in place the model
    /// never sees `suffix_len == 0` on the paged path even when an earlier
    /// turn left a full superset of the new prompt in the live cache (e.g.
    /// client retries after a timeout).
    pub fn find_cached_prefix_with_max_tokens(
        &mut self,
        prompt_tokens: &[u32],
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<CachedPrefix, String> {
        self.find_cached_prefix_inner(
            prompt_tokens,
            extra_keys,
            cache_salt,
            skip_lookup,
            Some(max_cache_hit_tokens),
            true,
        )
    }

    fn find_cached_prefix_inner(
        &mut self,
        prompt_tokens: &[u32],
        extra_keys: &[u64],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        restore_cold: bool,
    ) -> Result<CachedPrefix, String> {
        let attached = self.find_cached_prefix_with_keys_inner(
            prompt_tokens,
            PrefixKeys::Uniform(extra_keys),
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            restore_cold,
            None,
            true,
        )?;
        Ok(CachedPrefix {
            blocks: attached.blocks,
            cached_token_count: attached.cached_token_count,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn find_cached_prefix_with_keys_inner(
        &mut self,
        prompt_tokens: &[u32],
        keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        restore_cold: bool,
        precomputed_chain: Option<&[u64]>,
        return_blocks: bool,
    ) -> Result<AttachedCachedPrefix, String> {
        let op = match keys {
            PrefixKeys::Uniform(_) => "find_cached_prefix",
            PrefixKeys::PerBlock(_) => "find_cached_prefix_per_block",
        };
        // Reject re-entrant calls BEFORE touching the allocator. The flag
        // tracks lookup-already-ran regardless of hit/miss outcome, so a
        // miss-then-call sequence is rejected too — block_table.num_blocks()
        // alone wouldn't catch that case (a miss leaves the table empty,
        // and a concurrent `register_prefix` on the shared allocator could
        // turn the second lookup into a hit that grafts cached blocks into
        // a request whose miss path already started).
        if self.prefix_lookup_done {
            return Err(format!(
                "{op} already called on this request. Call reset_for_new_request() to start a new request."
            ));
        }
        self.bind_request_cache_salt(cache_salt, op)?;
        // Consume the command-reset one-shot on every processed lookup
        // (including the forced-miss `skip_lookup` path below), so exactly the
        // immediately-following request is suppressed.
        let suppress_cold_restore = std::mem::take(&mut self.suppress_cold_restore_once);
        let state_restore = self.state_restore.take();
        let landed_state_chain = self.landed_state_chain.take();
        self.state_restored = false;
        if self.block_table.is_none() {
            return Err(format!("{op} called before reset_for_new_request"));
        }

        // vLLM `skip_reading_prefix_cache` short-circuit. Behaves as a
        // forced 0-block cache miss: same post-conditions as a real
        // lookup that found nothing. We still mark `prefix_lookup_done`
        // so re-entrant calls fail loudly as for a miss-then-retry, and
        // we still seed `request_tokens` (empty, since 0 tokens are
        // cached) + `block_table.num_tokens = 0` so the caller's
        // post-call invariants match the miss path bit-for-bit.
        if skip_lookup {
            self.first_unpruned_swa_block = 0;
            self.cached_token_count = 0;
            self.request_tokens.clear();
            if let Some(block_table) = self.block_table.as_mut() {
                block_table.set_num_tokens(0);
            }
            self.prefix_lookup_done = true;
            return Ok(AttachedCachedPrefix {
                blocks: Vec::new(),
                cached_blocks: 0,
                cached_token_count: 0,
                cold_restored_blocks: 0,
            });
        }

        let lookup_len = max_cache_hit_tokens
            .map(|max_tokens| {
                usize::try_from(max_tokens)
                    .unwrap_or(usize::MAX)
                    .min(prompt_tokens.len())
            })
            .unwrap_or(prompt_tokens.len());
        let lookup_tokens = &prompt_tokens[..lookup_len];

        let (mut blocks, mut cached_tokens) = {
            let mut guard = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            guard.find_longest_cache_hit_with_keys_and_hashes(
                lookup_tokens,
                self.block_size,
                keys,
                cache_salt,
                precomputed_chain,
            )
        };

        // Extend the hot hit with SSD-persisted blocks (see
        // [`ColdTierWalk::restore_extend`]). A short per-block key list caps
        // both walks at the first block without a cache identity.
        //
        // Skipped for one lookup after a command reset (`suppress_cold_restore`)
        // so the just-purged prefix is re-prefilled cold rather than restored.
        // A restore allocates from the pool and cannot grow it: under the
        // governor the pool grows first for the blocks the lookup may
        // restore, an allocation of the turn's claim (Splash allocates a
        // restored chain's pages before its restore starts).
        // A state-backed context restores no KV without its state.
        let state_only = self
            .cold_tier
            .as_ref()
            .is_some_and(ColdTierContext::state_only);
        let restore_cold = restore_cold && (!state_only || state_restore.is_some());
        let mut cold_restored_blocks = 0;
        let landed_state_chain = landed_state_chain
            .filter(|chain| restore_cold && state_only && state_restore == Some(chain.depth));
        if let Some(chain) = landed_state_chain {
            // Beside other turns the chain came back before this lookup:
            // no pool grow and no synchronous walk here. A hot chain short
            // of the state's depth resumes nowhere near it.
            if blocks.len() >= chain.depth / self.block_size.max(1) as usize {
                cold_restored_blocks = chain.restored_blocks;
                self.state_restored = cold_restored_blocks > 0;
            }
        } else if restore_cold
            && !suppress_cold_restore
            && self.cold_tier.is_some()
            && self.admission.is_some()
        {
            let bs = self.block_size.max(1) as usize;
            let state_depth = state_restore.filter(|_| state_only);
            let restored_len = match state_depth {
                Some(depth) => depth.min(lookup_len),
                None => lookup_len,
            };
            let restorable = (restored_len / bs).saturating_sub(blocks.len());
            let restorable = u32::try_from(restorable).unwrap_or(u32::MAX);
            if restorable > 0 {
                let held = self.held_blocks();
                let shortfall =
                    self.grow_shortfall(&self.allocator_guard(), restorable.saturating_add(held));
                if shortfall > 0 {
                    self.try_grow_pool(shortfall);
                }
                if let Some(depth) = state_depth
                    && depth / bs <= lookup_len / bs
                {
                    let (can_alloc, total_blocks, max_blocks) = {
                        let guard = self.allocator_guard();
                        (
                            guard.can_allocate(restorable.saturating_add(held)),
                            guard.num_blocks(),
                            guard.max_num_blocks(),
                        )
                    };
                    let state_blocks = u32::try_from(depth / bs).unwrap_or(u32::MAX);
                    if !can_alloc && state_blocks <= max_blocks {
                        let back = if blocks.is_empty() {
                            0
                        } else {
                            let released_ids: HashSet<u32> =
                                blocks.iter().map(|block| block.block_id).collect();
                            let mut guard = self.allocator_guard();
                            for block in blocks.drain(..) {
                                guard.free(block);
                            }
                            guard.cache_only_among(&released_ids).0
                        };
                        if let Some(seq_id) = self.active_seq {
                            self.refuse_restore(seq_id, restorable.saturating_add(back));
                        }
                        return Err(format!(
                            "paged cache could not reserve {restorable} block(s) for state \
                             restore (pool capacity {total_blocks} blocks, max {max_blocks} \
                             blocks)"
                        ));
                    }
                }
            }
        }
        // A state on a part page (a 16-token store's chat moved into a
        // keys-token-major pool) ends half a page past its chain.
        let part_page_depth = state_restore.filter(|&depth| {
            restore_cold
                && !suppress_cold_restore
                && state_only
                && depth <= lookup_len
                && self.layer_kv_pool.layout().keys_token_major
                && depth % self.block_size.max(1) as usize == self.block_size as usize / 2
        });
        if restore_cold
            && !suppress_cold_restore
            && landed_state_chain.is_none()
            && let Some(cold) = self.cold_tier.as_ref()
        {
            let state_depth = state_restore.filter(|_| state_only);
            let backing = match state_depth {
                Some(depth) => cold_tier::ColdBacking::State { depth },
                None => cold_tier::ColdBacking::Sidecar(cold.sidecar_policy()),
            };
            let block_size = self.block_size;
            let walk = ColdTierWalk {
                cold,
                pool: &self.layer_kv_pool,
                allocator: &self.allocator,
                block_size,
                held: self.held_blocks(),
            };
            let restored = walk.restore_extend(
                lookup_tokens,
                cached_tokens,
                cache_salt,
                backing,
                |i| keys.get(i),
                |full_blocks| {
                    let cap = match keys {
                        PrefixKeys::Uniform(_) => full_blocks,
                        PrefixKeys::PerBlock(per_block) => full_blocks.min(per_block.len()),
                    };
                    if let Some(pre) = precomputed_chain
                        && pre.len() >= cap
                    {
                        debug_assert_eq!(
                            &pre[..cap],
                            keys.chain_hashes(
                                &lookup_tokens[..full_blocks * block_size as usize],
                                block_size,
                                cache_salt,
                            )
                            .as_slice()
                        );
                        pre[..cap].to_vec()
                    } else {
                        keys.chain_hashes(
                            &lookup_tokens[..full_blocks * block_size as usize],
                            block_size,
                            cache_salt,
                        )
                    }
                },
            );
            cold_restored_blocks = restored.blocks.len();
            self.state_restored = state_depth.is_some() && cold_restored_blocks > 0;
            cached_tokens += restored.blocks.len() * block_size as usize;
            blocks.extend(restored.blocks);
            // Backs exactly `cached_tokens` — the walk reduced the prefix and
            // the state together.
            self.restored_sidecar = restored.sidecar;
        }

        let cached_blocks = blocks.len();
        let block_table = self
            .block_table
            .as_mut()
            .ok_or_else(|| format!("{op} called before reset_for_new_request"))?;
        let returned_blocks = if return_blocks {
            block_table.extend_blocks_cloned(&blocks);
            blocks
        } else {
            block_table.append_blocks(blocks);
            Vec::new()
        };

        let cached_token_count = cached_tokens.min(lookup_len) as u32;
        self.first_unpruned_swa_block = 0;
        self.cached_token_count = cached_token_count;

        // Seed `request_tokens` with the cached prefix so subsequent
        // `record_tokens` calls just append the suffix tokens. This keeps
        // `request_tokens.len() == block_table.num_tokens()` an
        // invariant maintained by the adapter rather than a contract the
        // caller has to remember. `block_table.num_tokens` is also bumped
        // in lockstep so the two stay aligned.
        self.request_tokens.clear();
        let cached_token_count_us = cached_tokens.min(prompt_tokens.len());
        self.request_tokens
            .extend_from_slice(&prompt_tokens[..cached_token_count_us]);
        block_table.set_num_tokens(self.request_tokens.len() as u32);

        self.prefix_lookup_done = true;
        if let Some(depth) = part_page_depth
            && cached_blocks == depth / self.block_size.max(1) as usize
            && cached_tokens == cached_blocks * self.block_size as usize
            && self.restore_part_page(lookup_tokens, depth, keys, cache_salt)?
        {
            cold_restored_blocks += 1;
            self.state_restored = true;
        }
        // The prefix above may include blocks the HOT cache served, which the
        // cold walk's reconcile-down never sees. Latch the outstanding
        // auxiliary-state obligation; see the `aux_prefix_unbacked` field doc.
        self.aux_prefix_unbacked = self.aux_prefix_state_missing(cold_restored_blocks);
        Ok(AttachedCachedPrefix {
            blocks: returned_blocks,
            cached_blocks,
            cached_token_count: self.cached_token_count,
            cold_restored_blocks: u32::try_from(cold_restored_blocks).unwrap_or(u32::MAX),
        })
    }

    /// The active request holds exactly the whole pages below `depth`, and
    /// `depth` ends half a page past them: ONE block more takes the rows up
    /// to `depth` from the state's fragment on the tier (the other half
    /// zero), and the request stands at `depth`. That block is the
    /// request's alone. Nothing publishes it while it holds less than a
    /// page: two requests that restore the same state each take their own,
    /// and each writes its own rows past `depth` into it. Once the request
    /// fills it, it is a block like any other (registered with the
    /// request's full blocks, copied to the tier under a later state).
    ///
    /// `Ok(false)`: the fragment did not come back; the request stays at
    /// its whole pages. `Err`: the pool has no block for it.
    fn restore_part_page(
        &mut self,
        lookup_tokens: &[u32],
        depth: usize,
        keys: PrefixKeys<'_>,
        cache_salt: u64,
    ) -> Result<bool, String> {
        let bs = self.block_size as usize;
        let pages = depth.checked_div(bs).unwrap_or(0);
        let Some(tokens) = lookup_tokens.get(pages * bs..depth) else {
            return Ok(false);
        };
        let Some(layers) = self.cold_tier.as_ref().and_then(|cold| {
            let walk = ColdTierWalk {
                cold,
                pool: &self.layer_kv_pool,
                allocator: &self.allocator,
                block_size: self.block_size,
                held: self.held_blocks(),
            };
            let key = walk.part_page_key(lookup_tokens, depth, cache_salt, |i| keys.get(i))?;
            walk.load_part_page(key, tokens)
        }) else {
            return Ok(false);
        };
        let depth_tokens =
            u32::try_from(depth).map_err(|_| "a part page past u32 tokens".to_string())?;
        self.ensure_blocks_for_total_tokens(depth_tokens)?;
        let block = self
            .block_table
            .as_ref()
            .and_then(|table| table.blocks().get(pages))
            .cloned()
            .ok_or_else(|| "a part page without its block".to_string())?;
        if block.get_ref_count() != 1 {
            return Err(format!(
                "a part page's block {} is not the request's alone",
                block.block_id
            ));
        }
        let layer_bytes: Vec<(&[u8], &[u8])> = layers
            .iter()
            .map(|(keys, values)| (keys.as_slice(), values.as_slice()))
            .collect();
        if self
            .layer_kv_pool
            .write_block_all_layers(block.block_id, &layer_bytes)
            .is_err()
        {
            return Ok(false);
        }
        if let Some(table) = self.block_table.as_mut() {
            table.set_num_tokens(depth_tokens);
        }
        self.request_tokens.extend_from_slice(tokens);
        self.cached_token_count = depth_tokens;
        Ok(true)
    }

    /// Per-block-extra_keys variant of [`Self::find_cached_prefix`].
    ///
    /// Walks the prompt's prefix-cache hash chain using
    /// `extra_keys_per_block[n]` for each block n. This is the load-bearing
    /// primitive for multimodal cache isolation: a request whose
    /// prompt contains image tokens passes per-block image hashes (built
    /// via [`compute_per_block_image_extra_keys`]) so identical text with
    /// different images produces distinct block hashes.
    ///
    /// `extra_keys_per_block.len()` must be at least
    /// `prompt_tokens.len() / block_size` to cover every full block in the
    /// prompt. Pass an all-empty vec (e.g. produced by
    /// `compute_per_block_image_extra_keys(&[], num_blocks, block_size)`)
    /// for text-only requests — the result is bit-equal to
    /// `find_cached_prefix(prompt_tokens, &[], cache_salt)` (when called
    /// with the same `cache_salt`).
    ///
    /// Otherwise behaves identically to [`Self::find_cached_prefix`]
    /// (single-call lifecycle, token-recording contract, refcount
    /// semantics). See that method's doc for the full contract.
    ///
    /// ## `cache_salt`
    ///
    /// `cache_salt` is mixed into the FIRST block's hash only when it is
    /// non-zero. Pass `0` for "no salt" (the sentinel). The first-block-only
    /// semantics align with vLLM
    /// (`vllm/v1/core/kv_cache_utils.py:521-531`); a different salt
    /// isolates block 0 and the chain breaks at the first miss, so a
    /// tenant under salt `B` cannot reuse blocks registered under salt
    /// `A`.
    ///
    /// ## `skip_lookup`
    ///
    /// Same semantics as [`Self::find_cached_prefix`]'s `skip_lookup`:
    /// when `true`, short-circuit the prefix-cache lookup and return a
    /// 0-block cache miss (`cached_token_count = 0`, empty blocks,
    /// `request_tokens` cleared, `block_table.num_tokens = 0`,
    /// `prefix_lookup_done = true`). Mirrors vLLM's
    /// `Request.skip_reading_prefix_cache` / the `get_computed_blocks`
    /// skip path (`vllm/v1/request.py:169`,
    /// `vllm/v1/core/kv_cache_manager.py:199`). Read-side only —
    /// `register_full_blocks_for_reuse_per_block` is NOT gated and will
    /// still register the request's blocks for future hits. Pass `false`
    /// for normal cache-eligible behavior.
    pub fn find_cached_prefix_per_block(
        &mut self,
        prompt_tokens: &[u32],
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        skip_lookup: bool,
    ) -> Result<CachedPrefix, String> {
        self.find_cached_prefix_per_block_inner(
            prompt_tokens,
            extra_keys_per_block,
            cache_salt,
            skip_lookup,
            None,
        )
    }

    /// Variant of [`Self::find_cached_prefix_per_block`] that caps the lookup
    /// length before touching the allocator. Production callers pass
    /// `max_cache_hit_tokens = prompt_tokens.len() - 1` to guarantee at least
    /// one suffix token survives for the prefill chunk — vLLM's exact-prefix
    /// corner-case fix (mirrors the non-per-block
    /// [`Self::find_cached_prefix_with_max_tokens`]).
    pub fn find_cached_prefix_per_block_with_max_tokens(
        &mut self,
        prompt_tokens: &[u32],
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: u32,
    ) -> Result<CachedPrefix, String> {
        self.find_cached_prefix_per_block_inner(
            prompt_tokens,
            extra_keys_per_block,
            cache_salt,
            skip_lookup,
            Some(max_cache_hit_tokens),
        )
    }

    fn find_cached_prefix_per_block_inner(
        &mut self,
        prompt_tokens: &[u32],
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
    ) -> Result<CachedPrefix, String> {
        let attached = self.find_cached_prefix_with_keys_inner(
            prompt_tokens,
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            true,
            None,
            true,
        )?;
        Ok(CachedPrefix {
            blocks: attached.blocks,
            cached_token_count: attached.cached_token_count,
        })
    }

    /// Allocate enough new blocks to hold `total_tokens` tokens beyond
    /// the cached prefix. Appends them to the block_table. Returns the
    /// number of NEW blocks allocated.
    ///
    /// Errors if the allocator can't fulfil the request (no free blocks).
    /// When the reservation exceeds free + evictable blocks the adapter
    /// first grows the pool (`try_grow_pool`) BEFORE `allocate` can take
    /// cache-only blocks, and retries after a `None` from `allocate`
    /// as a fallback; only if the reservation is still unfulfillable does
    /// the error surface. On partial failure (some allocations succeeded
    /// before the pool ran out), the already-allocated blocks are rolled
    /// back into the pool to avoid leaks.
    ///
    /// ## Lazy decode allocation
    ///
    /// Callers should pass `total_tokens` = `prompt_tokens.len()` (the full
    /// prompt length, INCLUDING the cached prefix), NOT
    /// `prompt_len + max_new_tokens`. The decode loop's per-token
    /// `record_tokens` calls lazily allocate further blocks on-demand
    /// as the position cursor crosses block boundaries — see `record_tokens`.
    /// Pre-reserving the speculative `max_new_tokens` budget here would
    /// blow out the global `BlockAllocator` pool when callers (e.g. Claude
    /// Code) routinely send `max_tokens=128000` even though actual
    /// generation rarely exceeds ~10K. vLLM uses the same lazy pattern:
    /// the prompt's blocks are reserved at prefill, decode allocates one
    /// block every `block_size` tokens.
    pub fn allocate_suffix_blocks(&mut self, total_tokens: u32) -> Result<u32, String> {
        if let Some(seq_id) = self.active_seq {
            self.clear_refusal(seq_id);
        }
        let capacity = self.max_capacity_tokens();
        if total_tokens > capacity {
            return Err(format!(
                "context_length_exceeded: requested {total_tokens} tokens, paged cache capacity is {capacity} tokens"
            ));
        }
        let have = self
            .block_table
            .as_ref()
            .ok_or_else(|| {
                "allocate_suffix_blocks called before reset_for_new_request".to_string()
            })?
            .num_blocks() as u32;

        let cached = self.cached_token_count;
        if total_tokens <= cached {
            return Ok(0);
        }
        // The cached rows end inside the table's last block (a part-page
        // restore): that block's free rows take the first suffix rows.
        let ends_inside =
            !cached.is_multiple_of(self.block_size) && have == cached.div_ceil(self.block_size);
        let needed_blocks = if ends_inside {
            total_tokens.div_ceil(self.block_size).saturating_sub(have)
        } else {
            (total_tokens - cached).div_ceil(self.block_size)
        };
        if needed_blocks == 0 {
            return Ok(0);
        }

        let mut grow_attempted = false;
        let held = self.held_blocks();
        // Growth BEFORE eviction: if the reservation exceeds everything
        // the allocator could hand out (free + evictable cache-only prefix
        // entries), grow the pool first so `allocate` never evicts a cached
        // block the pool could instead cover. Eviction remains the fallback:
        // when at max, or when the grow fails, the loop below still lets
        // `allocate` evict, and the retry-after-None path stays as a second
        // safety net (e.g. blocks drained between this check and the loop).
        // The grow is sized by the SHORTFALL over what the allocator can
        // already hand out, not the total reservation — see `try_grow_pool`.
        let shortfall = {
            let guard = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            self.grow_shortfall(&guard, needed_blocks.saturating_add(held))
        };
        if shortfall > 0 {
            grow_attempted = true;
            self.try_grow_pool(shortfall);
        }

        let newly_allocated = loop {
            let reserved = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?
                .reserve(needed_blocks, held);
            let i = match reserved {
                Ok(blocks) => break blocks,
                Err(taken) => taken,
            };
            // Exhaustion: grow the pool once and retry the whole
            // reservation; still exhausted -> existing error path. The
            // rolled-back partials restored the free count, so the
            // shortfall is recomputed under a fresh lock.
            let retry_shortfall = {
                let guard = self
                    .allocator
                    .lock()
                    .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
                self.grow_shortfall(&guard, needed_blocks.saturating_add(held))
            };
            if grow_attempted || !self.try_grow_pool(retry_shortfall) {
                if let Some(seq_id) = self.active_seq {
                    self.refuse(seq_id, needed_blocks);
                }
                return Err(format!(
                    "context_length_exceeded: paged cache could not reserve {needed_blocks} \
                     block(s) for {total_tokens} tokens (reserved {i} before rollback, \
                     capacity {} tokens)",
                    capacity
                ));
            }
            grow_attempted = true;
        };

        let block_table = self
            .block_table
            .as_mut()
            .ok_or_else(|| "block_table checked above".to_string())?;
        for block in newly_allocated {
            block_table.add_block(block);
        }
        Ok(needed_blocks)
    }

    pub fn allocate_suffix_blocks_for(
        &mut self,
        seq_id: SeqId,
        total_tokens: u32,
    ) -> Result<u32, String> {
        self.activate_request(seq_id)?;
        self.allocate_suffix_blocks(total_tokens)
    }

    /// Lazily extend `block_table` to cover `new_total_tokens` logical
    /// positions. Called from `record_tokens` so decode steps don't have
    /// to pre-reserve blocks for the full speculative `max_new_tokens`
    /// budget — instead, blocks are allocated as the position cursor
    /// crosses block boundaries (vLLM's decode pattern; see
    /// `vllm/v1/core/kv_cache_manager.py::allocate_slots`).
    ///
    /// When the reservation exceeds free + evictable blocks the adapter
    /// first grows the pool (`try_grow_pool`) BEFORE `allocate` can take
    /// cache-only blocks, and retries after a `None` from `allocate`
    /// as a fallback; if it is still exhausted, the already-allocated
    /// blocks within this call are rolled back so the request's
    /// block_table is unchanged (caller-visible state stays consistent
    /// with the pre-call state and the next decode step can choose to
    /// abort gracefully).
    fn ensure_blocks_for_total_tokens(&mut self, new_total_tokens: u32) -> Result<u32, String> {
        if let Some(seq_id) = self.active_seq {
            self.clear_refusal(seq_id);
        }
        let capacity = self.max_capacity_tokens();
        if new_total_tokens > capacity {
            return Err(format!(
                "context_length_exceeded: requested {new_total_tokens} tokens during decode, \
                 paged cache capacity is {capacity} tokens"
            ));
        }
        let current_blocks = {
            let block_table = self.block_table.as_ref().ok_or_else(|| {
                "ensure_blocks_for_total_tokens called before reset_for_new_request".to_string()
            })?;
            block_table.num_blocks() as u32
        };
        if self.block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let needed_total_blocks = new_total_tokens.div_ceil(self.block_size);
        if needed_total_blocks <= current_blocks {
            return Ok(0);
        }
        let to_allocate = needed_total_blocks - current_blocks;

        let mut grow_attempted = false;
        let held = self.held_blocks();
        // Growth BEFORE eviction: see `allocate_suffix_blocks`. Eviction
        // remains the fallback, and the retry-after-None path stays as a
        // second safety net. The grow is sized by the shortfall over what
        // the allocator can already hand out, not the total reservation.
        let shortfall = {
            let guard = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            self.grow_shortfall(&guard, to_allocate.saturating_add(held))
        };
        if shortfall > 0 {
            grow_attempted = true;
            self.try_grow_pool(shortfall);
        }

        let newly_allocated = loop {
            let reserved = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?
                .reserve(to_allocate, held);
            let i = match reserved {
                Ok(blocks) => break blocks,
                Err(taken) => taken,
            };
            // Exhaustion: grow the pool once and retry the whole
            // reservation; still exhausted -> existing error path. The
            // rolled-back partials restored the free count, so the
            // shortfall is recomputed under a fresh lock.
            let retry_shortfall = {
                let guard = self
                    .allocator
                    .lock()
                    .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
                self.grow_shortfall(&guard, to_allocate.saturating_add(held))
            };
            if grow_attempted || !self.try_grow_pool(retry_shortfall) {
                if let Some(seq_id) = self.active_seq {
                    self.refuse(seq_id, to_allocate);
                }
                return Err(format!(
                    "context_length_exceeded: paged decode could not reserve {to_allocate} \
                     more block(s) (request had {current_blocks}, needs {needed_total_blocks} \
                     for {new_total_tokens} tokens, reserved {i} before rollback, capacity \
                     {} tokens)",
                    capacity
                ));
            }
            grow_attempted = true;
        };

        let block_table = self
            .block_table
            .as_mut()
            .ok_or_else(|| "block_table checked above".to_string())?;
        for block in newly_allocated {
            block_table.add_block(block);
        }
        Ok(to_allocate)
    }

    /// Grow the shared pool (and allocator) once. Called pre-emptively when
    /// a reservation exceeds the blocks `allocate` could hand out
    /// (free + evictable — growth before eviction), and as the retry
    /// when `allocate` still returns `None`.
    ///
    /// `needed_additional_blocks` is the SHORTFALL — how many additional
    /// blocks the reservation needs beyond what free + evictable can
    /// already hand out — not the total reservation. It feeds both the
    /// doubling floor (`current + needed`) and the partial-headroom
    /// decline check, so passing the total would demand headroom for
    /// blocks the allocator could already serve and decline grows that a
    /// shortfall-sized probe would fund.
    ///
    /// Order matters:
    /// 0. Take the process-wide growth lock (see
    ///    [`crate::cache_limit::pool_growth_lock`]) and hold it across the
    ///    whole body, so a concurrent grow on another model's thread — or a
    ///    concurrent model load's pool reservation — cannot probe stale
    ///    `registered_pool_bytes` totals while this grow's transient
    ///    is unregistered.
    /// 1. Flush this adapter's pending native pool writes and synchronize
    ///    MLX — the grow blit copies the whole buffer, so no lazy GPU write
    ///    may still be in flight against it.
    /// 2. Take the allocator mutex, then `pool.grow_to` (which takes the
    ///    pool's write lock internally) — allocator first, pool second, and
    ///    the pool read lock is never held across the call.
    /// 3. Target `min(pool.max_num_blocks, max(2 × current, current +
    ///    needed))`, or with extent growth `current` plus `needed` rounded up
    ///    to whole extents; `grow_to` is a no-op `Ok(false)` when the target
    ///    does not exceed the live count.
    /// 4. Probe the live Metal headroom for the target BEFORE `grow_to`:
    ///    the grow swaps one layer at a time, so the peak (new pool + one old
    ///    layer + sibling registered pools) must fit the safe budget. When
    ///    the probe selects fewer blocks, the grow targets that count only
    ///    if it covers `current + needed` and a second probe at that count,
    ///    with its own transient, selects all of it; otherwise the grow is
    ///    declined (step 5 is skipped).
    /// 5. Drop this adapter's per-layer pool views (they retain the pre-grow
    ///    buffers) before `grow_to`. On success, extend the allocator to
    ///    match, run the growth notifier with the new total bytes, and log
    ///    one line. A grow that fails part way still notifies its new bytes.
    ///
    /// Any failure (flush error, poisoned mutex, headroom probe error or
    /// decline, `Err` from `grow_to`, or a no-op grow) logs at warn and
    /// returns `false` — the caller proceeds to its existing
    /// eviction/error path. A Metal allocation failure inside `grow_to`
    /// also surfaces as `false`: the pool allocates its new generation via
    /// the fallible `Device::try_new_buffer` and converts a nil buffer
    /// into `Err`, so an OOM degrades to a declined grow instead of
    /// panicking the model thread while the pool write lock is held.
    ///
    /// `pub(crate)` so the engine's hybrid scheduler can grow from
    /// admission's no-live-turns Reject edge
    /// (`HybridSchedulerState::try_grow_reservation_pool`); admission runs
    /// on the model thread, so the same thread/contract holds there.
    pub fn try_grow_pool(&mut self, needed_additional_blocks: u32) -> bool {
        if self.growth_hold || self.gpu_sync_faulted {
            return false;
        }
        let started = Instant::now();
        // Serialize the whole probe → grow → notify sequence process-wide
        // (see crate::cache_limit::pool_growth_lock). Scope-drop releases
        // the guard on every exit path, including the decline/failure
        // returns below.
        let _growth_guard = crate::cache_limit::pool_growth_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Drain any in-flight GPU work on `Stream::generation()` and the
        // default GPU stream before flushing pending pool writes and
        // reallocating the underlying GPU buffers. Abort without calling
        // `grow_to` if a prior GPU write failed.
        if let Err(e) = synchronize_gpu_streams_checked("paged_kv_pool_grow") {
            self.record_gpu_sync_fault();
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool grow aborted: GPU stream synchronize failed: {e}"
            );
            return false;
        }
        let had_pending_writes = !self.pending_pool_write_arrays_for_eval().is_empty();
        if let Err(e) = self.eval_pending_pool_writes() {
            self.record_gpu_sync_fault();
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool grow aborted: could not flush pending pool writes: {e}"
            );
            return false;
        }
        // Wait for any GPU work submitted by `eval_pending_pool_writes` before
        // the pool's blit reallocates the underlying GPU buffers. When no
        // pending lazy writes existed, `eval_pending_pool_writes` submitted
        // zero GPU work and the pre-flush synchronize above already drained
        // both streams.
        if had_pending_writes
            && let Err(e) = synchronize_gpu_streams_checked("paged_kv_pool_grow_post_flush")
        {
            self.record_gpu_sync_fault();
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool grow aborted: post-flush GPU stream synchronize failed: {e}"
            );
            return false;
        }

        let allocator = Arc::clone(&self.allocator);
        let mut guard = match allocator.lock() {
            Ok(guard) => guard,
            Err(e) => {
                tracing::warn!(
                    target: "mlx_core::paged_kv",
                    "paged KV pool grow aborted: BlockAllocator mutex poisoned: {e}"
                );
                return false;
            }
        };
        let current = guard.num_blocks();
        let max_num_blocks = self.layer_kv_pool.max_num_blocks();
        let (target, linear_floor) = match self.extent_growth_blocks {
            Some(extent) => {
                let linear_add = needed_additional_blocks
                    .max(1)
                    .div_ceil(extent)
                    .saturating_mul(extent);
                let linear_target = max_num_blocks.min(current.saturating_add(linear_add));
                if self.extent_growth_geometric {
                    let max_step = self
                        .extent_growth_max_step_blocks
                        .unwrap_or(extent)
                        .max(extent);
                    let geom_add = current
                        .min(max_step)
                        .max(1)
                        .div_ceil(extent)
                        .saturating_mul(extent)
                        .max(linear_add);
                    let geom_target = max_num_blocks.min(current.saturating_add(geom_add));
                    (geom_target, Some((extent, linear_target)))
                } else {
                    (linear_target, None)
                }
            }
            None => (
                max_num_blocks.min(
                    current
                        .saturating_mul(2)
                        .max(current.saturating_add(needed_additional_blocks)),
                ),
                None,
            ),
        };
        let mut new_num_blocks = target;
        if let Some(admission) = self.admission.clone() {
            if new_num_blocks <= current {
                return false;
            }
            loop {
                let bytes = match self.grow_admission_bytes(new_num_blocks) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        tracing::warn!(
                            target: "mlx_core::paged_kv",
                            "paged KV pool grow declined: its bytes are unknown: {e}"
                        );
                        return false;
                    }
                };
                let before_layers = self.layer_kv_pool.layer_bytes();
                let mut grow_result: Option<Result<bool, String>> = None;
                let admitted = admission.admit_grow(bytes, &mut || {
                    let res = self.grow_pool_to(&mut guard, current, new_num_blocks, started);
                    grow_result = Some(res.clone());
                    res
                });
                if admitted && matches!(grow_result, Some(Ok(true))) {
                    return true;
                }
                match grow_result {
                    None => {
                        // Governor declined before attempting GPU grow: step down.
                    }
                    Some(Ok(_)) => {
                        // Nothing allocatable (`Ok(false)`) or wrapper declined after `Ok(true)`.
                        return false;
                    }
                    Some(Err(_)) => {
                        let untouched = self.layer_kv_pool.layer_bytes() == before_layers
                            && self.layer_kv_pool.num_blocks() == current;
                        if !untouched {
                            // Partial grow swapped some layers before failing: reconcile
                            // oversized layers back to `current` before deciding whether
                            // a smaller target can safely retry.
                            self.finish_pending_shrink();
                            if self.layer_kv_pool.shrink_pending()
                                || self.layer_kv_pool.num_blocks() != current
                            {
                                return false;
                            }
                        }
                    }
                }
                let Some((extent, linear_target)) = linear_floor else {
                    return false;
                };
                let Some(next) =
                    step_down_extent_target(current, new_num_blocks, extent, linear_target)
                else {
                    return false;
                };
                new_num_blocks = next;
            }
        }
        loop {
            match self.grow_headroom_probe(new_num_blocks) {
                Ok(selected) if selected < new_num_blocks => {
                    if let Some((extent, linear_target)) = linear_floor
                        && let Some(next) =
                            step_down_extent_target(current, new_num_blocks, extent, linear_target)
                    {
                        new_num_blocks = next;
                        continue;
                    }
                    // Partial headroom: grow to the selected count when it covers
                    // the shortfall. The transient depends on the exact target
                    // (after a part-way cut a smaller target swaps more layers),
                    // so the reduced count must pass its own probe.
                    let shortfall_target = current.saturating_add(needed_additional_blocks);
                    let reduced_fits = selected >= shortfall_target
                        && selected > current
                        && matches!(self.grow_headroom_probe(selected), Ok(fits) if fits >= selected);
                    if reduced_fits {
                        tracing::info!(
                            target: "mlx_core::paged_kv",
                            "paged KV pool grow targeting partial headroom: {selected} blocks \
                             (< {new_num_blocks} doubling target, covers shortfall {shortfall_target})"
                        );
                        new_num_blocks = selected;
                    } else {
                        tracing::warn!(
                            target: "mlx_core::paged_kv",
                            "paged KV pool grow declined: headroom probe caps the pool at {selected} \
                             blocks ({new_num_blocks} requested, shortfall {shortfall_target}), or \
                             {selected} blocks do not fit their own grow peak"
                        );
                        return false;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(
                        target: "mlx_core::paged_kv",
                        "paged KV pool grow declined: headroom probe failed: {e}"
                    );
                    return false;
                }
            }
            let before_layers = self.layer_kv_pool.layer_bytes();
            match self.grow_pool_to(&mut guard, current, new_num_blocks, started) {
                Ok(grew) => return grew,
                Err(e) => {
                    tracing::warn!(target: "mlx_core::paged_kv", "{e}");
                    let untouched = self.layer_kv_pool.layer_bytes() == before_layers
                        && self.layer_kv_pool.num_blocks() == current;
                    if !untouched {
                        self.finish_pending_shrink();
                        if self.layer_kv_pool.shrink_pending()
                            || self.layer_kv_pool.num_blocks() != current
                        {
                            return false;
                        }
                    }
                    let Some((extent, linear_target)) = linear_floor else {
                        return false;
                    };
                    let Some(next) =
                        step_down_extent_target(current, new_num_blocks, extent, linear_target)
                    else {
                        return false;
                    };
                    new_num_blocks = next;
                }
            }
        }
    }

    /// Cumulative successful paged-KV pool-grow timings since load. A cheap
    /// copy of plain counters, no lock and no GPU work.
    pub fn pool_grow_totals(&self) -> PoolGrowStats {
        self.pool_grow_totals
    }

    /// This adapter's pool-grow counters minus an earlier snapshot. Saturating,
    /// so a stale baseline yields zero; useful for a per-turn delta.
    pub fn pool_grow_delta_since(&self, baseline: PoolGrowStats) -> PoolGrowStats {
        self.pool_grow_totals.delta_since(&baseline)
    }

    /// Bytes a grow to `new_num_blocks` asks the governor for: the pool's
    /// new bytes beyond its own, and the grow's transient beside them.
    #[cfg(not(feature = "test-hooks"))]
    fn grow_admission_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        self.grow_admission_bytes_inner(new_num_blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn grow_admission_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        self.grow_admission_bytes_inner(new_num_blocks)
    }

    fn grow_admission_bytes_inner(&self, new_num_blocks: u32) -> Result<u64, String> {
        let delta = if self.layer_kv_pool.has_vmm_planes() {
            self.layer_kv_pool
                .projected_grow_delta_bytes(new_num_blocks)?
        } else {
            let layers = self.layer_kv_pool.layer_bytes();
            let new_layer = self.layer_kv_pool.layer_bytes_for(new_num_blocks)?;
            let new_total = new_layer.saturating_mul(layers.len() as u64);
            new_total.saturating_sub(self.layer_kv_pool.total_bytes())
        };
        let transient = self.grow_transient_bytes_inner(new_num_blocks)?;
        Ok(delta.saturating_add(transient))
    }

    /// Grows the pool and its allocator (`guard`) from `current` to
    /// `new_num_blocks`, then notifies the new total. `Ok(false)` when
    /// nothing allocatable appeared; `Err` when the grow failed, a layer's
    /// new buffers refused (layers grown before stay larger). `started` is
    /// when the grow's flush and GPU drain began, for the trace.
    fn grow_pool_to(
        &mut self,
        guard: &mut std::sync::MutexGuard<'_, BlockAllocator>,
        current: u32,
        new_num_blocks: u32,
        started: Instant,
    ) -> Result<bool, String> {
        let grow_started = Instant::now();
        let old_total_bytes = self.layer_kv_pool.total_bytes();
        let old_resident_bytes = self.layer_kv_pool.resident_bytes();
        // This adapter's cached per-layer views retain the pre-grow buffers;
        // dropped after the grow, each old layer would outlive its swap and
        // the peak would be the whole old pool plus the new one. Other
        // adapters sharing the pool rebuild lazily via the generation guard.
        self.clear_native_graph_state();
        #[cfg(any(test, feature = "test-hooks"))]
        let grow_outcome = if let Some(override_fn) = self.grow_to_override.as_ref() {
            override_fn(&self.layer_kv_pool, new_num_blocks)
        } else {
            self.layer_kv_pool.grow_to(new_num_blocks)
        };
        #[cfg(not(any(test, feature = "test-hooks")))]
        let grow_outcome = self.layer_kv_pool.grow_to(new_num_blocks);
        match grow_outcome {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e) => {
                let resident_bytes = self.layer_kv_pool.resident_bytes();
                if resident_bytes != old_resident_bytes
                    && let Some(notifier) = self.pool_growth_notifier.as_ref()
                {
                    notifier(resident_bytes);
                }
                return Err(format!(
                    "paged KV pool grow to {new_num_blocks} blocks failed: {e}"
                ));
            }
        }
        let added = guard.grow_by(new_num_blocks - current);
        let new_num_blocks = guard.num_blocks();
        let pool_added = self.layer_kv_pool.num_blocks().saturating_sub(current);
        if added != pool_added {
            // Defensive: the constructor validates equal maxima, so the
            // allocator's grow cap can never diverge from the pool's.
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool grow diverged from the allocator: allocator added {added} \
                 block(s) ({current} -> {new_num_blocks}) while the pool grew {pool_added}"
            );
        }
        let new_total_bytes = self.layer_kv_pool.total_bytes();
        let new_resident_bytes = self.layer_kv_pool.resident_bytes();
        if let Some(notifier) = self.pool_growth_notifier.as_ref() {
            notifier(new_resident_bytes);
        }
        tracing::info!(
            target: "mlx_core::paged_kv",
            "paged KV pool grew {current} -> {new_num_blocks} blocks \
             ({:.2} -> {:.2} MiB)",
            old_total_bytes as f64 / (1024.0 * 1024.0),
            new_total_bytes as f64 / (1024.0 * 1024.0),
        );
        // Record cumulative telemetry at the same successful-grow point that
        // emits the existing `[MLX_TRACE] paged pool_grow` line, whether or
        // not tracing is enabled. Failed/partial grow attempts log warnings
        // without grow stats and are deliberately not counted.
        let (batches, alloc_ms, copy_ms, sync_ms, oom_retries) =
            self.layer_kv_pool.last_grow_stats();
        let drain_ms = grow_started.duration_since(started).as_secs_f64() * 1000.0;
        let grow_ms = grow_started.elapsed().as_secs_f64() * 1000.0;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.pool_grow_totals.add_grow(
            drain_ms,
            grow_ms,
            total_ms,
            batches,
            alloc_ms,
            copy_ms,
            sync_ms,
            oom_retries,
        );
        if inference_trace_enabled() {
            if batches > 0 {
                write_inference_trace(format_args!(
                    "[MLX_TRACE] paged pool_grow blocks_before={} blocks_after={} old_mib={:.2} new_mib={:.2} drain_ms={:.3} grow_ms={:.3} ms={:.3} batches={} alloc_ms={:.3} copy_ms={:.3} sync_ms={:.3} oom_retries={}",
                    current,
                    new_num_blocks,
                    old_total_bytes as f64 / (1024.0 * 1024.0),
                    new_total_bytes as f64 / (1024.0 * 1024.0),
                    drain_ms,
                    grow_ms,
                    total_ms,
                    batches,
                    alloc_ms,
                    copy_ms,
                    sync_ms,
                    oom_retries,
                ));
            } else {
                write_inference_trace(format_args!(
                    "[MLX_TRACE] paged pool_grow blocks_before={} blocks_after={} old_mib={:.2} new_mib={:.2} drain_ms={:.3} grow_ms={:.3} ms={:.3}",
                    current,
                    new_num_blocks,
                    old_total_bytes as f64 / (1024.0 * 1024.0),
                    new_total_bytes as f64 / (1024.0 * 1024.0),
                    drain_ms,
                    grow_ms,
                    total_ms,
                ));
            }
        }
        Ok(true)
    }

    /// Give an extent-growth pool's memory back to the host: cut its tail by
    /// whole extents, as many as `want_bytes` takes, down to the runway it
    /// started at, as Splash releases an empty extent (else compacts one)
    /// before it evicts anything (Splash `Cache::releaseExtent`,
    /// `Cache::compactExtent`). Cache-only
    /// blocks above the cut move into free slots below it first; a block a
    /// request holds floors the cut. With `evict_cached` the oldest
    /// cache-only leaf blocks are evicted one at a time until the cut is
    /// reached or none is left (Splash's victims, `Cache::evictOne`).
    ///
    /// Same thread contract as [`Self::try_grow_pool`], under the same
    /// growth lock. The notifier sees the measured new total. Returns the
    /// bytes the pool's buffers shrank by; 0 when nothing was cut.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_release_pool_extents(&mut self, want_bytes: u64, evict_cached: bool) -> u64 {
        self.try_release_pool_extents_inner(want_bytes, evict_cached)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_release_pool_extents(&mut self, want_bytes: u64, evict_cached: bool) -> u64 {
        self.try_release_pool_extents_inner(want_bytes, evict_cached)
    }

    fn try_release_pool_extents_inner(&mut self, want_bytes: u64, evict_cached: bool) -> u64 {
        let keep = HashSet::new();
        self.release_pool_extents_above(want_bytes, evict_cached.then_some(&keep), false)
    }

    /// The bytes an extent cut gives back beyond [`Self::free_extent_bytes`]
    /// once the cache-only blocks outside the chains of `kept` prompts go
    /// (Splash `Cache::takeReclaim`'s victims); it over-counts the blocks a
    /// state still marks.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn cached_extent_bytes(&self, keep_one: bool, kept: &[&[u32]]) -> u64 {
        self.cached_extent_bytes_inner(keep_one, kept)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn cached_extent_bytes(&self, keep_one: bool, kept: &[&[u32]]) -> u64 {
        self.cached_extent_bytes_inner(keep_one, kept)
    }

    fn cached_extent_bytes_inner(&self, keep_one: bool, kept: &[&[u32]]) -> u64 {
        let Some(extent) = self.extent_growth_blocks else {
            return 0;
        };
        let Ok(bytes_per_block) = self.bytes_per_block() else {
            return 0;
        };
        let floor = self.extent_floor(extent, keep_one);
        let cut = {
            let guard = self.allocator_guard();
            let keep = guard.cached_on_prompts(kept);
            let extents = guard.num_blocks().saturating_sub(floor).div_ceil(extent);
            let target = guard.shrink_target_keeping(floor, extent, extents, &keep);
            u64::from(guard.num_blocks().saturating_sub(target)).saturating_mul(bytes_per_block)
        };
        cut.saturating_sub(self.free_extent_bytes(keep_one))
    }

    /// Splash `Cache::takeReclaim` past the empty extents: the oldest dead
    /// leaves outside the chains of `kept` prompts go one at a time until
    /// one more extent is cut, keeping one empty extent more with
    /// `keep_one`. Returns the bytes the pool shrank by.
    pub(crate) fn release_cached_extent(&mut self, keep_one: bool, kept: &[&[u32]]) -> u64 {
        let keep = self.allocator_guard().cached_on_prompts(kept);
        self.release_pool_extents_above(1, Some(&keep), keep_one)
    }

    /// The bytes cutting this pool's empty extents gives back without
    /// evicting a block, above the runway or, with `keep_one`, above one
    /// empty extent more (Splash `Cache::walkFor` `keepRunway`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn free_extent_bytes(&self, keep_one: bool) -> u64 {
        self.free_extent_bytes_inner(keep_one)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn free_extent_bytes(&self, keep_one: bool) -> u64 {
        self.free_extent_bytes_inner(keep_one)
    }

    fn free_extent_bytes_inner(&self, keep_one: bool) -> u64 {
        let Some(extent) = self.extent_growth_blocks else {
            return 0;
        };
        let Ok(bytes_per_block) = self.bytes_per_block() else {
            return 0;
        };
        let floor = self.extent_floor(extent, keep_one);
        let guard = self.allocator_guard();
        let extents = guard.num_blocks().saturating_sub(floor).div_ceil(extent);
        guard.shrink_plan(floor, extent, extents).map_or(0, |plan| {
            u64::from(guard.num_blocks().saturating_sub(plan.num_blocks))
                .saturating_mul(bytes_per_block)
        })
    }

    /// [`Self::try_release_pool_extents`] of empty extents only, keeping
    /// one more empty extent with `keep_one`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn release_free_extents(&mut self, want_bytes: u64, keep_one: bool) -> u64 {
        self.release_free_extents_inner(want_bytes, keep_one)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn release_free_extents(&mut self, want_bytes: u64, keep_one: bool) -> u64 {
        self.release_free_extents_inner(want_bytes, keep_one)
    }

    fn release_free_extents_inner(&mut self, want_bytes: u64, keep_one: bool) -> u64 {
        self.release_pool_extents_above(want_bytes, None, keep_one)
    }

    fn extent_floor(&self, extent: u32, keep_one: bool) -> u32 {
        if keep_one {
            self.extent_runway_blocks.saturating_add(extent)
        } else {
            self.extent_runway_blocks
        }
    }

    /// `evict` keeps its blocks while the oldest other dead leaves go.
    fn release_pool_extents_above(
        &mut self,
        want_bytes: u64,
        evict: Option<&HashSet<u64>>,
        keep_one: bool,
    ) -> u64 {
        let Some(extent) = self.extent_growth_blocks else {
            return 0;
        };
        if want_bytes == 0 || self.growth_hold || self.gpu_sync_faulted {
            return 0;
        }
        let Ok(bytes_per_block) = self.bytes_per_block() else {
            return 0;
        };
        let mut extents = pool_extents_for_bytes(
            want_bytes,
            u64::from(extent).saturating_mul(bytes_per_block),
        );
        let floor = self.extent_floor(extent, keep_one);
        let pending = self.layer_kv_pool.shrink_pending();
        {
            let guard = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            let cuttable = if let Some(keep) = evict {
                guard.shrink_target_keeping(floor, extent, extents, keep) < guard.num_blocks()
            } else {
                guard.shrink_plan(floor, extent, extents).is_some()
            };
            if !cuttable && !pending {
                return 0;
            }
        }
        let _growth_guard = crate::cache_limit::pool_growth_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Err(e) = synchronize_gpu_streams_checked("paged_kv_pool_shrink") {
            self.record_gpu_sync_fault();
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink aborted: GPU stream synchronize failed: {e}"
            );
            return 0;
        }
        let had_pending_writes = !self.pending_pool_write_arrays_for_eval().is_empty();
        if let Err(e) = self.eval_pending_pool_writes() {
            self.record_gpu_sync_fault();
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink aborted: could not flush pending pool writes: {e}"
            );
            return 0;
        }
        if had_pending_writes
            && let Err(e) = synchronize_gpu_streams_checked("paged_kv_pool_shrink_post_flush")
        {
            self.record_gpu_sync_fault();
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink aborted: post-flush GPU stream synchronize failed: {e}"
            );
            return 0;
        }

        let allocator = Arc::clone(&self.allocator);
        let mut guard = allocator.lock().unwrap_or_else(|e| e.into_inner());
        let current = guard.num_blocks();
        if self.layer_kv_pool.has_vmm_planes() {
            let max_extents = current.saturating_sub(floor).div_ceil(extent.max(1));
            let (desired_target, min_legal) = if let Some(keep) = evict {
                (
                    guard.shrink_target_keeping(floor, extent, extents, keep),
                    guard.shrink_target_keeping(floor, extent, max_extents, keep),
                )
            } else {
                (
                    guard
                        .shrink_plan(floor, extent, extents)
                        .map_or(current, |plan| plan.num_blocks),
                    guard
                        .shrink_plan(floor, extent, max_extents)
                        .map_or(current, |plan| plan.num_blocks),
                )
            };
            if desired_target < current && min_legal < desired_target {
                let vmm_target = self
                    .layer_kv_pool
                    .vmm_reclaim_target_blocks(desired_target, min_legal);
                if vmm_target < desired_target {
                    let needed_extents = current.saturating_sub(vmm_target).div_ceil(extent.max(1));
                    extents = extents.max(needed_extents);
                }
            }
        }
        let mut evicted = 0u32;
        if let Some(keep) = evict {
            let target = guard.shrink_target_keeping(floor, extent, extents, keep);
            while guard
                .shrink_plan(floor, extent, extents)
                .map_or(current, |plan| plan.num_blocks)
                > target
                && guard.evict_oldest_dead_leaf_outside(keep).is_some()
            {
                evicted += 1;
            }
        }
        let Some(plan) = guard.shrink_plan(floor, extent, extents) else {
            drop(guard);
            return self.finish_pending_shrink();
        };
        let old_total_bytes = self.layer_kv_pool.total_bytes();
        let old_resident_bytes = self.layer_kv_pool.resident_bytes();
        self.clear_native_graph_state();
        if let Err(e) = self.layer_kv_pool.move_blocks(&plan.moves) {
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink to {} blocks declined: block moves failed: {e}",
                plan.num_blocks
            );
            return 0;
        }
        if let Err(e) = guard.apply_shrink(&plan) {
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink to {} blocks declined: {e}",
                plan.num_blocks
            );
            return 0;
        }
        let shrunk = self.layer_kv_pool.shrink_to(plan.num_blocks);
        drop(guard);
        let new_total_bytes = self.layer_kv_pool.total_bytes();
        let new_resident_bytes = self.layer_kv_pool.resident_bytes();
        if new_resident_bytes != old_resident_bytes
            && let Some(notifier) = self.pool_growth_notifier.as_ref()
        {
            notifier(new_resident_bytes);
        }
        if let Err(e) = shrunk {
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink to {} blocks failed part way: {e}",
                plan.num_blocks
            );
        }
        tracing::info!(
            target: "mlx_core::paged_kv",
            "paged KV pool shrank {current} -> {} blocks ({:.2} -> {:.2} MiB logical, \
             {:.2} -> {:.2} MiB resident, {} block(s) moved, {evicted} cached block(s) evicted)",
            plan.num_blocks,
            old_total_bytes as f64 / (1024.0 * 1024.0),
            new_total_bytes as f64 / (1024.0 * 1024.0),
            old_resident_bytes as f64 / (1024.0 * 1024.0),
            new_resident_bytes as f64 / (1024.0 * 1024.0),
            plan.moves.len(),
        );
        old_resident_bytes.saturating_sub(new_resident_bytes)
    }

    /// Give back the layer bytes above the pool's block count that a cut
    /// which failed part way left behind, as Splash releases an empty extent
    /// before any cut or eviction, below the runway floor's reach
    /// (Splash `Cache::releaseExtent`). Caller holds the growth lock with pool
    /// writes flushed. Returns the physical resident bytes freed; 0 when
    /// nothing was pending or mappings remained live.
    fn finish_pending_shrink(&mut self) -> u64 {
        if !self.layer_kv_pool.shrink_pending() {
            return 0;
        }
        self.clear_native_graph_state();
        let old_total_bytes = self.layer_kv_pool.total_bytes();
        let old_resident_bytes = self.layer_kv_pool.resident_bytes();
        let num_blocks = self.layer_kv_pool.num_blocks();
        let shrunk = self.layer_kv_pool.shrink_to(num_blocks);
        let new_total_bytes = self.layer_kv_pool.total_bytes();
        let new_resident_bytes = self.layer_kv_pool.resident_bytes();
        if new_resident_bytes != old_resident_bytes
            && let Some(notifier) = self.pool_growth_notifier.as_ref()
        {
            notifier(new_resident_bytes);
        }
        if let Err(e) = shrunk {
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool retry of an unfinished shrink to {num_blocks} blocks failed: {e}"
            );
        }
        tracing::info!(
            target: "mlx_core::paged_kv",
            "paged KV pool finished an unfinished shrink to {num_blocks} blocks \
             ({:.2} -> {:.2} MiB logical, {:.2} -> {:.2} MiB resident)",
            old_total_bytes as f64 / (1024.0 * 1024.0),
            new_total_bytes as f64 / (1024.0 * 1024.0),
            old_resident_bytes as f64 / (1024.0 * 1024.0),
            new_resident_bytes as f64 / (1024.0 * 1024.0),
        );
        old_resident_bytes.saturating_sub(new_resident_bytes)
    }

    /// Extra bytes reserved beside the new logical pool size during
    /// [`Self::grow_headroom_probe`]: transient overlap, VMM `gran_min`
    /// rounding overhead, and all sibling pool reservations registered with
    /// the cache-limit coordinator.
    #[cfg(not(feature = "test-hooks"))]
    fn grow_headroom_extra_reserved_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        self.grow_headroom_extra_reserved_bytes_inner(new_num_blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn grow_headroom_extra_reserved_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        self.grow_headroom_extra_reserved_bytes_inner(new_num_blocks)
    }

    fn grow_headroom_extra_reserved_bytes_inner(&self, new_num_blocks: u32) -> Result<u64, String> {
        let own_bytes = self.layer_kv_pool.resident_bytes();
        let vmm_overhead = if self.layer_kv_pool.has_vmm_planes() {
            let new_logical = self
                .layer_kv_pool
                .layer_bytes_for(new_num_blocks)?
                .saturating_mul(self.layer_kv_pool.num_layers() as u64);
            own_bytes
                .saturating_add(
                    self.layer_kv_pool
                        .projected_grow_delta_bytes(new_num_blocks)?,
                )
                .saturating_sub(new_logical)
        } else {
            0
        };
        Ok(self
            .grow_transient_bytes(new_num_blocks)?
            .saturating_add(vmm_overhead)
            .saturating_add(
                crate::cache_limit::coordinator()
                    .registered_pool_bytes()
                    // The sizer reserves this pool's staging pair itself. Growth
                    // keeps that same pair; only the old KV allocation overlaps
                    // the new one. Sibling reservations retain their staging.
                    .saturating_sub(
                        own_bytes.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES),
                    ),
            ))
    }

    /// Pre-grow headroom probe: ask the load-time sizer how many blocks of
    /// the grow-target size the memory budget can back, reserving the
    /// grow's transient ([`Self::grow_transient_bytes`]), and every sibling
    /// pool registered with the coordinator counts against the same budget.
    /// Read-only (no allocations); `Err` must fail the grow closed.
    fn grow_headroom_probe(&self, new_num_blocks: u32) -> Result<u32, String> {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(probe) = self.grow_headroom_probe_override.as_ref() {
            return probe(new_num_blocks);
        }
        let config = self.layer_kv_pool.config();
        let extra_reserved_bytes = self.grow_headroom_extra_reserved_bytes(new_num_blocks)?;
        mlx_paged_attn::profile::load_time_pool_sizing(
            new_num_blocks,
            self.layer_kv_pool.num_layers() as u32,
            config.num_kv_heads,
            config.head_size,
            config.block_size,
            self.layer_kv_pool.cache_dtype(),
            self.grow_probe_budget()?,
            extra_reserved_bytes,
        )
        .map(|sizing| sizing.selected_blocks)
        .map_err(|error| error.to_string())
    }

    /// Bytes a grow to `new_num_blocks` holds beside the new pool: the peak
    /// of its layer swaps over the real layer sizes
    /// ([`pool_grow_reserved_bytes`]).
    #[cfg(not(feature = "test-hooks"))]
    fn grow_transient_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        self.grow_transient_bytes_inner(new_num_blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn grow_transient_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        self.grow_transient_bytes_inner(new_num_blocks)
    }

    fn grow_transient_bytes_inner(&self, new_num_blocks: u32) -> Result<u64, String> {
        if self.layer_kv_pool.is_zero_copy_resizable() {
            return Ok(0);
        }
        Ok(pool_grow_reserved_bytes(
            &self.layer_kv_pool.layer_bytes(),
            self.layer_kv_pool.layer_bytes_for(new_num_blocks)?,
        ))
    }

    /// Reserve block capacity for `extra` rows past the current cursor
    /// WITHOUT advancing `request_tokens` or `block_table.num_tokens` —
    /// vLLM's speculative lookahead region (`num_lookahead_tokens` in
    /// `vllm/v1/core/kv_cache_manager.py::allocate_slots`). A speculative
    /// verify pass can then write its anchor + draft rows knowing the
    /// per-token `record_tokens` calls will land in already-reserved
    /// blocks (the `needed_total_blocks <= current_blocks` no-op branch)
    /// instead of hitting the allocator mid-cycle.
    ///
    /// Returns the number of NEW blocks allocated. On allocator
    /// exhaustion the partial allocation is rolled back and the request's
    /// block table is unchanged (see `ensure_blocks_for_total_tokens`),
    /// so the caller can fall back to plain autoregressive decode.
    pub fn reserve_rows(&mut self, extra: u32) -> Result<u32, String> {
        let current = self.request_tokens.len() as u32;
        let new_total = current.checked_add(extra).ok_or_else(|| {
            format!("reserve_rows: token cursor overflow (current={current}, extra={extra})")
        })?;
        self.ensure_blocks_for_total_tokens(new_total)
    }

    /// Reserve lookahead rows for exactly one sequence. See
    /// [`Self::reserve_rows`].
    pub fn reserve_rows_for(&mut self, seq_id: SeqId, extra: u32) -> Result<u32, String> {
        self.activate_request(seq_id)?;
        self.reserve_rows(extra)
    }

    /// Detach unrecorded tail lookahead blocks past `target_blocks` for `seq_id`
    /// from its block table, returning the non-null removed physical blocks.
    ///
    /// Refuses to shrink below `ceil(recorded_tokens / block_size)` so recorded
    /// KV tokens can never lose their backing physical blocks.
    fn detach_unrecorded_tail_blocks_for(
        &mut self,
        seq_id: SeqId,
        target_blocks: usize,
        op_name: &str,
    ) -> Result<Vec<Arc<PhysicalBlock>>, String> {
        if self.block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let recorded_tokens = self
            .request_tokens_for(seq_id)
            .ok_or_else(|| format!("{op_name}: unknown sequence {seq_id}"))?
            .len() as u32;
        let min_blocks = recorded_tokens.div_ceil(self.block_size) as usize;
        if target_blocks < min_blocks {
            return Err(format!(
                "{op_name}: target_blocks {target_blocks} is below \
                 recorded-token floor {min_blocks} (recorded_tokens={recorded_tokens}, \
                 block_size={})",
                self.block_size
            ));
        }
        let current_blocks = self
            .block_table_for(seq_id)
            .ok_or_else(|| format!("{op_name}: missing block table for {seq_id}"))?
            .num_blocks();
        if current_blocks <= target_blocks {
            return Ok(Vec::new());
        }
        let removed = if self.active_seq == Some(seq_id) {
            let table = self
                .block_table
                .as_mut()
                .ok_or_else(|| format!("{op_name} called before begin_request"))?;
            self.first_unpruned_swa_block = self.first_unpruned_swa_block.min(target_blocks);
            table.truncate_blocks(target_blocks)
        } else {
            let state = self
                .requests
                .get_mut(&seq_id)
                .ok_or_else(|| format!("{op_name}: unknown parked sequence {seq_id}"))?;
            state.first_unpruned_swa_block = state.first_unpruned_swa_block.min(target_blocks);
            state.block_table.truncate_blocks(target_blocks)
        };
        let null_id = self.null_block.as_ref().map(|block| block.block_id);
        Ok(removed
            .into_iter()
            .filter(|block| Some(block.block_id) != null_id)
            .collect())
    }

    /// Release unrecorded tail lookahead blocks past `target_blocks` for `seq_id`
    /// back to the block allocator (e.g. rolling back an earlier KV group when a
    /// later group refuses an optional cross-group lookahead reservation).
    ///
    /// Refuses to shrink below `ceil(recorded_tokens / block_size)` so recorded
    /// KV tokens can never lose their backing physical blocks.
    pub(crate) fn release_unrecorded_tail_blocks_for(
        &mut self,
        seq_id: SeqId,
        target_blocks: usize,
    ) -> Result<u32, String> {
        let removed = self.detach_unrecorded_tail_blocks_for(
            seq_id,
            target_blocks,
            "release_unrecorded_tail_blocks_for",
        )?;
        if removed.is_empty() {
            return Ok(0);
        }
        let mut released_count = 0u32;
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        for block in removed {
            guard.free(block);
            released_count = released_count.saturating_add(1);
        }
        drop(guard);
        self.meta.invalidate(MetadataClear::AttentionInputs);
        Ok(released_count)
    }

    /// Quarantine every physical block of `seq_id` from logical position
    /// `first_touched_pos` onward (covering any partially filled anchor block,
    /// any pre-reserved lookahead blocks, and any newly allocated tail blocks
    /// past `target_blocks`), detaching unrecorded tail blocks past
    /// `target_blocks` from the sequence's block table.
    ///
    /// Retained blocks (`first_block..detach_from`) take one extra logical
    /// `PhysicalBlock::ref_count` (`incref`) owned by `self.quarantined_blocks`
    /// so subsequent `release_request` / `prune_sliding_window` calls cannot
    /// drop their `ref_count` to 0 and return their `block_id`s to
    /// `BlockAllocator`'s free list while unfenced GPU work could still write
    /// to them. Detached tail blocks (`detach_from..`) transfer their table
    /// reference directly into `self.quarantined_blocks` (or release the
    /// duplicate table reference if that `block_id` is already quarantined).
    ///
    /// Returns the number of newly quarantined physical blocks.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn quarantine_blocks_from_token_for(
        &mut self,
        seq_id: SeqId,
        first_touched_pos: u32,
        target_blocks: usize,
    ) -> Result<usize, String> {
        self.quarantine_blocks_from_token_for_inner(seq_id, first_touched_pos, target_blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn quarantine_blocks_from_token_for(
        &mut self,
        seq_id: SeqId,
        first_touched_pos: u32,
        target_blocks: usize,
    ) -> Result<usize, String> {
        self.quarantine_blocks_from_token_for_inner(seq_id, first_touched_pos, target_blocks)
    }

    fn quarantine_blocks_from_token_for_inner(
        &mut self,
        seq_id: SeqId,
        first_touched_pos: u32,
        target_blocks: usize,
    ) -> Result<usize, String> {
        const OP: &str = "quarantine_blocks_from_token_for";
        if self.block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let recorded_tokens = self
            .request_tokens_for(seq_id)
            .ok_or_else(|| format!("{OP}: unknown sequence {seq_id}"))?
            .len() as u32;
        let min_blocks = recorded_tokens.div_ceil(self.block_size) as usize;
        let detach_from = target_blocks.max(min_blocks);
        let first_block = (first_touched_pos / self.block_size) as usize;
        let null_id = self.null_block.as_ref().map(|block| block.block_id);

        // 1. Collect retained blocks `[first_block..keep_end)` that remain in
        //    `seq_id`'s block table (partially filled anchor block + any
        //    pre-reserved lookahead blocks).
        let retained_to_pin: Vec<Arc<PhysicalBlock>> = {
            let table = self
                .block_table_for(seq_id)
                .ok_or_else(|| format!("{OP}: missing block table for {seq_id}"))?;
            let keep_end = detach_from.min(table.num_blocks());
            if first_block < keep_end {
                table.blocks()[first_block..keep_end]
                    .iter()
                    .filter(|block| Some(block.block_id) != null_id)
                    .cloned()
                    .collect()
            } else {
                Vec::new()
            }
        };

        // 2. Detach unrecorded tail blocks `[detach_from..)` from `seq_id`'s
        //    block table.
        let had_retained = !retained_to_pin.is_empty();
        let detached = self.detach_unrecorded_tail_blocks_for(seq_id, detach_from, OP)?;
        let had_detached = !detached.is_empty();

        let mut newly_quarantined = 0usize;
        for block in retained_to_pin {
            if self.quarantined_block_ids.insert(block.block_id) {
                block.incref();
                self.quarantined_blocks.push(block);
                newly_quarantined += 1;
            }
        }

        let mut dup_detached = Vec::new();
        for block in detached {
            if self.quarantined_block_ids.insert(block.block_id) {
                self.quarantined_blocks.push(block);
                newly_quarantined += 1;
            } else {
                dup_detached.push(block);
            }
        }
        if !dup_detached.is_empty() {
            let mut guard = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            for block in dup_detached {
                guard.free(block);
            }
        }

        if newly_quarantined > 0 || had_detached {
            self.record_quarantine_sync_fault();
            self.meta.invalidate(MetadataClear::AttentionInputs);
        } else if had_retained {
            self.record_quarantine_sync_fault();
        }
        Ok(newly_quarantined)
    }

    /// Release physical blocks that are wholly older than this adapter's
    /// sliding window while preserving an absolute-position block table.
    ///
    /// Old entries are replaced with the one reserved null block. The Metal
    /// kernel receives the original context length and absolute logical block
    /// indices, but masks every placeholder position before dereferencing its
    /// K/V. Pending native writes are evaluated before any block id can be
    /// returned to the allocator and reused by another sequence.
    pub fn prune_sliding_window_for(&mut self, seq_id: SeqId) -> Result<u32, String> {
        self.prune_sliding_window_at_basis(seq_id, None)
    }

    /// [`Self::prune_sliding_window_for`] with the window anchored at the
    /// COMMITTED frontier instead of the write cursor.
    ///
    /// Between a speculative verify write and its commit/rollback the write
    /// cursor (`block_table.num_tokens`) sits ahead of the committed frontier
    /// by up to the whole lookahead. A cursor-basis prune in that gap can
    /// retire a block that is still inside the committed window, so after
    /// `rollback_last_tokens_for` rewinds the rejected rows those in-window
    /// positions would sit on the never-written null block. Anchoring the
    /// cutoff at `committed_len` prunes only what is out of window at the
    /// frontier the rollback can return to.
    ///
    /// `committed_len` may never exceed the recorded cursor — the committed
    /// frontier trails the optimistic one by definition.
    pub fn prune_sliding_window_for_committed(
        &mut self,
        seq_id: SeqId,
        committed_len: u32,
    ) -> Result<u32, String> {
        self.prune_sliding_window_at_basis(seq_id, Some(committed_len))
    }

    fn prune_sliding_window_at_basis(
        &mut self,
        seq_id: SeqId,
        committed_len: Option<u32>,
    ) -> Result<u32, String> {
        if self.sliding_window == 0 {
            return Ok(0);
        }
        self.activate_request(seq_id)?;
        self.eval_pending_pool_writes()?;

        let null_block = self
            .null_block
            .as_ref()
            .ok_or_else(|| "sliding adapter is missing its reserved null block".to_string())?
            .clone();
        let null_id = null_block.block_id;
        let table = self
            .block_table
            .as_mut()
            .ok_or_else(|| "prune_sliding_window_for called before begin_request".to_string())?;
        let recorded = table.num_tokens();
        let basis = match committed_len {
            Some(committed) => {
                if committed > recorded {
                    return Err(format!(
                        "prune_sliding_window_for_committed: committed_len {committed} exceeds \
                         recorded token count {recorded}"
                    ));
                }
                committed
            }
            None => recorded,
        };
        let cutoff = basis.saturating_sub(self.sliding_window);
        let first_live_block = cutoff / self.block_size;
        let replace_count = usize::try_from(first_live_block)
            .unwrap_or(usize::MAX)
            .min(table.num_blocks());
        let start_index = self.first_unpruned_swa_block.min(replace_count);
        let mut released = Vec::new();
        for index in start_index..replace_count {
            let Some(block) = table.blocks().get(index) else {
                break;
            };
            if block.block_id == null_id {
                continue;
            }
            released.push(Arc::clone(block));
            let replaced = table.replace_block(index, Arc::clone(&null_block));
            debug_assert!(replaced);
        }
        if replace_count > self.first_unpruned_swa_block {
            self.first_unpruned_swa_block = replace_count;
        }
        if released.is_empty() {
            return Ok(0);
        }
        let released_count = released.len() as u32;
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        for block in released {
            guard.free(block);
        }
        drop(guard);
        self.meta.invalidate(MetadataClear::AttentionInputs);
        Ok(released_count)
    }

    /// Restore one sliding-window cache group at an exact hybrid-prefix
    /// boundary without materializing the retired logical prefix.
    ///
    /// `layer_kv` is layer-major and uses the read-side shape
    /// `[1, kv_heads, live_tokens, head_size]`. The logical block table keeps
    /// absolute positions: blocks wholly before the live window point at the
    /// reserved null sentinel, while only blocks intersecting the live suffix
    /// consume physical capacity. This is the local equivalent of vLLM's
    /// hybrid KV-group restore: the caller must install every group at the same
    /// boundary or discard all of them.
    pub fn restore_sliding_prefix_for(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        boundary: u32,
        layer_kv: &[(MxArray, MxArray)],
    ) -> Result<(), String> {
        if self.sliding_window == 0 {
            return Err("restore_sliding_prefix_for requires a sliding adapter".to_string());
        }
        if boundary == 0 || boundary as usize > prompt_tokens.len() {
            return Err(format!(
                "restore_sliding_prefix_for boundary {boundary} is outside prompt length {}",
                prompt_tokens.len()
            ));
        }
        if layer_kv.len() != self.layer_kv_pool.num_layers() {
            return Err(format!(
                "restore_sliding_prefix_for received {} layers, expected {}",
                layer_kv.len(),
                self.layer_kv_pool.num_layers()
            ));
        }

        let live_tokens = boundary.min(self.sliding_window);
        let first_live_position = boundary - live_tokens;
        let first_live_block = first_live_position / self.block_size;
        let total_blocks = boundary.div_ceil(self.block_size);
        let live_blocks = total_blocks.saturating_sub(first_live_block);
        let null_block = self
            .null_block
            .as_ref()
            .ok_or_else(|| "sliding adapter is missing its reserved null block".to_string())?
            .clone();

        self.release_request_for(seq_id)?;
        self.begin_request(seq_id)?;
        let held = self.held_blocks();
        let reserved = self
            .allocator
            .lock()
            .map_err(|error| format!("BlockAllocator mutex poisoned: {error}"))?
            .reserve(live_blocks, held);
        let allocated = match reserved {
            Ok(blocks) => blocks,
            Err(allocated_count) => {
                let _ = self.release_request_for(seq_id);
                return Err(format!(
                    "restore_sliding_prefix_for could allocate only {allocated_count} of \
                     {live_blocks} live blocks"
                ));
            }
        };

        let Some(table) = self.block_table.as_mut() else {
            let mut guard = self
                .allocator
                .lock()
                .map_err(|error| format!("BlockAllocator mutex poisoned: {error}"))?;
            for block in allocated {
                guard.free(block);
            }
            drop(guard);
            let _ = self.release_request_for(seq_id);
            return Err(
                "restore_sliding_prefix_for: begin_request did not install a block table"
                    .to_string(),
            );
        };
        for _ in 0..first_live_block {
            table.add_block(Arc::clone(&null_block));
        }
        for block in allocated {
            table.add_block(block);
        }
        table.set_num_tokens(boundary);
        self.first_unpruned_swa_block = first_live_block as usize;
        self.request_tokens
            .extend_from_slice(&prompt_tokens[..boundary as usize]);
        self.cached_token_count = boundary;
        self.prefix_lookup_done = true;
        self.already_registered = false;
        self.restored_sidecar = None;
        self.aux_prefix_unbacked = false;

        let num_kv_heads = self.layer_kv_pool.config().num_kv_heads as i64;
        let head_size = self.layer_kv_pool.config().head_size as i64;
        for (layer, (keys, values)) in layer_kv.iter().enumerate() {
            // Match the normal attention write path exactly:
            // [B, H, T, D] -> [B, T, H, D] -> [B*T, H, D]. The final
            // `deep_copy` is load-bearing, not cosmetic. A transpose leaves a
            // strided view whose backing Metal buffer is still laid out as
            // [H, T, D], and with B == 1 the reshape is only a squeeze that
            // MLX serves as another view (upstream `collapse_contiguous_dims`
            // skips unit dims since ml-explore/mlx#4366; before that the
            // reshape happened to copy). `reshape_and_cache` consumes a
            // contiguous [T, H, D] buffer and has no stride metadata, so a
            // view here silently transposes tokens and heads for multi-head
            // sliding groups. `deep_copy` runs `copy_gpu(General)` into a
            // fresh row-contiguous buffer regardless of how the view is laid
            // out.
            let keys = keys
                .transpose(Some(&[0, 2, 1, 3]))
                .map_err(|error| format!("restore sliding keys transpose: {error}"))?
                .reshape(&[live_tokens as i64, num_kv_heads, head_size])
                .map_err(|error| format!("restore sliding keys reshape: {error}"))?
                .deep_copy()
                .map_err(|error| format!("restore sliding keys copy: {error}"))?;
            let values = values
                .transpose(Some(&[0, 2, 1, 3]))
                .map_err(|error| format!("restore sliding values transpose: {error}"))?
                .reshape(&[live_tokens as i64, num_kv_heads, head_size])
                .map_err(|error| format!("restore sliding values reshape: {error}"))?
                .deep_copy()
                .map_err(|error| format!("restore sliding values copy: {error}"))?;
            if let Err(error) =
                self.update_keys_values_native(layer as u32, &keys, &values, first_live_position)
            {
                let _ = self.release_request_for(seq_id);
                return Err(format!(
                    "restore_sliding_prefix_for failed to upload layer {layer}: {error}"
                ));
            }
        }
        if let Err(error) = self.eval_pending_pool_writes() {
            let _ = self.release_request_for(seq_id);
            return Err(format!(
                "restore_sliding_prefix_for failed to evaluate uploaded layers: {error}"
            ));
        }
        Ok(())
    }

    fn validate_read_sliding_raw_args(
        &self,
        context: &str,
        seq_id: SeqId,
        boundary: u32,
    ) -> Result<(&SequenceBlockTable, u32, u32, u32), String> {
        if self.sliding_window == 0 {
            return Err(format!("{context} requires a sliding adapter"));
        }
        if boundary == 0 || !boundary.is_multiple_of(self.block_size) {
            return Err(format!(
                "{context} requires a positive multiple of block_size={}, got {boundary}",
                self.block_size
            ));
        }
        let table = self
            .block_table_for(seq_id)
            .ok_or_else(|| format!("{context}: missing seq {seq_id}"))?;
        if table.num_tokens() < boundary {
            return Err(format!(
                "{context}: boundary {boundary} exceeds seq {seq_id} tokens {}",
                table.num_tokens()
            ));
        }
        let null_id = self
            .null_block
            .as_ref()
            .map(|b| b.block_id)
            .ok_or_else(|| "sliding adapter is missing its reserved null block".to_string())?;
        let first_live_block = boundary.saturating_sub(self.sliding_window) / self.block_size;
        let total_blocks = boundary / self.block_size;
        Ok((table, first_live_block, total_blocks, null_id))
    }

    /// Read the raw physical blocks (all layers, exact INT8 KTM + scales or BF16 bytes)
    /// covering the live sliding window ending at block-aligned `boundary` for `seq_id`.
    ///
    /// Returns `live_blocks` entries in logical block order `[first_live_block .. boundary/bs)`,
    /// each entry containing `num_layers` pairs of `(key_blob, value_blob)`.
    pub fn read_sliding_raw_blocks_for(
        &self,
        seq_id: SeqId,
        boundary: u32,
    ) -> Result<Vec<Vec<(Vec<u8>, Vec<u8>)>>, String> {
        let (table, first_live_block, total_blocks, null_id) =
            self.validate_read_sliding_raw_args("read_sliding_raw_blocks_for", seq_id, boundary)?;
        let live_blocks = total_blocks.saturating_sub(first_live_block) as usize;
        let mut out = Vec::with_capacity(live_blocks);
        for b_idx in first_live_block as usize..total_blocks as usize {
            let block = table.blocks().get(b_idx).ok_or_else(|| {
                format!("read_sliding_raw_blocks_for: missing block {b_idx} for seq {seq_id}")
            })?;
            if block.block_id == null_id {
                return Err(format!(
                    "read_sliding_raw_blocks_for: live block {b_idx} was already pruned to null"
                ));
            }
            let layers = self.layer_kv_pool.read_block_all_layers(block.block_id)?;
            out.push(layers);
        }
        Ok(out)
    }

    /// Read the raw physical blocks (all layers, exact INT8 KTM + scales or BF16 bytes)
    /// covering the live sliding window ending at block-aligned `boundary` for `seq_id`
    /// into ONE contiguous buffer of length `live_blocks * num_layers * (key_blob + value_blob)`.
    ///
    /// Layout: logical live block `i` in `[0..live_blocks)` occupies
    /// `[i * block_stride .. (i + 1) * block_stride)`, layer `l` in `[0..num_layers)` occupies
    /// `[l * (k + v) .. (l + 1) * (k + v))`, with keys at `[0..k)` and values at `[k..k + v)`.
    pub fn read_sliding_raw_blocks_flat_for(
        &self,
        seq_id: SeqId,
        boundary: u32,
    ) -> Result<Vec<u8>, String> {
        let (table, first_live_block, total_blocks, null_id) = self
            .validate_read_sliding_raw_args("read_sliding_raw_blocks_flat_for", seq_id, boundary)?;
        let live_blocks = total_blocks.saturating_sub(first_live_block) as usize;
        let (key_blob, value_blob) = self.layer_kv_pool.block_blob_bytes()?;
        let num_layers = self.layer_kv_pool.num_layers();
        let per_layer_u64 = key_blob.checked_add(value_blob).ok_or_else(|| {
            "read_sliding_raw_blocks_flat_for: per-layer size overflows u64".to_string()
        })?;
        let block_stride_u64 = per_layer_u64
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                "read_sliding_raw_blocks_flat_for: block stride overflows u64".to_string()
            })?;
        let total_bytes_u64 = block_stride_u64
            .checked_mul(live_blocks as u64)
            .ok_or_else(|| {
                "read_sliding_raw_blocks_flat_for: total size overflows u64".to_string()
            })?;
        let _ = usize::try_from(block_stride_u64).map_err(|_| {
            "read_sliding_raw_blocks_flat_for: block stride overflows usize".to_string()
        })?;
        let total_bytes = usize::try_from(total_bytes_u64).map_err(|_| {
            "read_sliding_raw_blocks_flat_for: total size overflows usize".to_string()
        })?;

        // Validate every live block slot before allocating the flat buffer.
        let mut block_ids = Vec::with_capacity(live_blocks);
        for b_idx in first_live_block as usize..total_blocks as usize {
            let block = table.blocks().get(b_idx).ok_or_else(|| {
                format!("read_sliding_raw_blocks_flat_for: missing block {b_idx} for seq {seq_id}")
            })?;
            if block.block_id == null_id {
                return Err(format!(
                    "read_sliding_raw_blocks_flat_for: live block {b_idx} was already pruned to null"
                ));
            }
            block_ids.push(block.block_id);
        }

        let mut out = Vec::<u8>::with_capacity(total_bytes);
        self.layer_kv_pool.read_blocks_all_layers_into_uninit(
            &block_ids,
            &mut out.spare_capacity_mut()[..total_bytes],
        )?;
        // SAFETY: `read_blocks_all_layers_into_uninit` returned `Ok(())`, which
        // guarantees every byte in `[0..total_bytes)` has been initialized.
        unsafe {
            out.set_len(total_bytes);
        }
        Ok(out)
    }

    fn validate_restore_sliding_raw_args(
        &self,
        context: &str,
        prompt_tokens: &[u32],
        boundary: u32,
    ) -> Result<(u32, u32), String> {
        if self.sliding_window == 0 {
            return Err(format!("{context} requires a sliding adapter"));
        }
        if boundary == 0
            || !boundary.is_multiple_of(self.block_size)
            || boundary as usize > prompt_tokens.len()
        {
            return Err(format!(
                "{context}: invalid boundary {boundary} for block_size={} prompt_len={}",
                self.block_size,
                prompt_tokens.len()
            ));
        }
        let first_live_block = boundary.saturating_sub(self.sliding_window) / self.block_size;
        let total_blocks = boundary / self.block_size;
        let live_blocks = total_blocks.saturating_sub(first_live_block);
        Ok((first_live_block, live_blocks))
    }

    fn restore_sliding_raw_blocks_inner<'a, F>(
        &mut self,
        context: &str,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        boundary: u32,
        first_live_block: u32,
        live_blocks: u32,
        build_uploads: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&[u32]) -> Vec<(u32, Vec<(&'a [u8], &'a [u8])>)>,
    {
        let null_block = self
            .null_block
            .as_ref()
            .ok_or_else(|| "sliding adapter is missing its reserved null block".to_string())?
            .clone();

        self.release_request_for(seq_id)?;
        self.begin_request(seq_id)?;
        let held = self.held_blocks();
        let reserved = {
            let mut guard = self
                .allocator
                .lock()
                .map_err(|error| format!("BlockAllocator mutex poisoned: {error}"))?;
            guard.reserve(live_blocks, held)
        };
        let allocated = match reserved {
            Ok(blocks) => blocks,
            Err(shortfall_held) => {
                // Attempt pool growth if this sliding pool is extent-grown.
                let needed = live_blocks.saturating_sub(shortfall_held).max(1);
                if self.try_grow_pool(needed) {
                    let held2 = self.held_blocks();
                    let retry = self
                        .allocator
                        .lock()
                        .map_err(|error| format!("BlockAllocator mutex poisoned: {error}"))?
                        .reserve(live_blocks, held2);
                    match retry {
                        Ok(blocks) => blocks,
                        Err(allocated_count) => {
                            let _ = self.release_request_for(seq_id);
                            return Err(format!(
                                "{context} could allocate only {allocated_count} of \
                                 {live_blocks} live blocks after pool growth"
                            ));
                        }
                    }
                } else {
                    let _ = self.release_request_for(seq_id);
                    return Err(format!(
                        "{context} could allocate only {shortfall_held} of \
                         {live_blocks} live blocks"
                    ));
                }
            }
        };

        let block_ids: Vec<u32> = allocated.iter().map(|b| b.block_id).collect();
        let uploads = build_uploads(&block_ids);
        if let Err(error) = self.layer_kv_pool.write_blocks_all_layers(&uploads) {
            if let Ok(mut guard) = self.allocator.lock() {
                for block in allocated {
                    guard.free(block);
                }
            }
            let _ = self.release_request_for(seq_id);
            return Err(format!("{context} failed to upload blocks: {error}"));
        }

        let Some(table) = self.block_table.as_mut() else {
            if let Ok(mut guard) = self.allocator.lock() {
                for block in allocated {
                    guard.free(block);
                }
            }
            let _ = self.release_request_for(seq_id);
            return Err(format!(
                "{context}: begin_request did not install a block table"
            ));
        };
        for _ in 0..first_live_block {
            table.add_block(Arc::clone(&null_block));
        }
        for block in allocated {
            table.add_block(block);
        }
        table.set_num_tokens(boundary);
        self.first_unpruned_swa_block = first_live_block as usize;
        self.request_tokens
            .extend_from_slice(&prompt_tokens[..boundary as usize]);
        self.cached_token_count = boundary;
        self.prefix_lookup_done = true;
        self.already_registered = false;
        self.restored_sidecar = None;
        self.aux_prefix_unbacked = false;
        self.meta.invalidate(MetadataClear::AttentionInputs);
        Ok(())
    }

    /// Restore a sliding-window cache group at block-aligned `boundary` directly from raw
    /// physical block payloads (`live_blocks` × `num_layers` × `(key_blob, value_blob)`).
    ///
    /// Preserves bit-exact INT8 KTM codes + scale planes or BF16 blocks without dequantization,
    /// placing the reserved null sentinel in logical blocks `[0 .. first_live_block)`.
    pub fn restore_sliding_raw_blocks_for(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        boundary: u32,
        raw_blocks: &[Vec<(Vec<u8>, Vec<u8>)>],
    ) -> Result<(), String> {
        let (first_live_block, live_blocks) = self.validate_restore_sliding_raw_args(
            "restore_sliding_raw_blocks_for",
            prompt_tokens,
            boundary,
        )?;
        if raw_blocks.len() != live_blocks as usize {
            return Err(format!(
                "restore_sliding_raw_blocks_for: expected {live_blocks} live blocks, got {}",
                raw_blocks.len()
            ));
        }
        self.restore_sliding_raw_blocks_inner(
            "restore_sliding_raw_blocks_for",
            seq_id,
            prompt_tokens,
            boundary,
            first_live_block,
            live_blocks,
            |block_ids| {
                block_ids
                    .iter()
                    .zip(raw_blocks.iter())
                    .map(|(&block_id, layer_blobs)| {
                        let refs = layer_blobs
                            .iter()
                            .map(|(k, v)| (k.as_slice(), v.as_slice()))
                            .collect::<Vec<_>>();
                        (block_id, refs)
                    })
                    .collect()
            },
        )
    }

    /// Restore a sliding-window cache group at block-aligned `boundary` directly from one
    /// contiguous flat buffer (`live_blocks * num_layers * (key_blob + value_blob)`).
    ///
    /// Preserves bit-exact INT8 KTM codes + scale planes or BF16 blocks without dequantization
    /// and without copying block payloads on the heap, placing the reserved null sentinel in
    /// logical blocks `[0 .. first_live_block)`.
    pub fn restore_sliding_raw_blocks_flat_for(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: &[u32],
        boundary: u32,
        flat_bytes: &[u8],
    ) -> Result<(), String> {
        let (first_live_block, live_blocks) = self.validate_restore_sliding_raw_args(
            "restore_sliding_raw_blocks_flat_for",
            prompt_tokens,
            boundary,
        )?;
        let (key_blob, value_blob) = self.layer_kv_pool.block_blob_bytes()?;
        let num_layers = self.layer_kv_pool.num_layers();
        let per_layer_u64 = key_blob.checked_add(value_blob).ok_or_else(|| {
            "restore_sliding_raw_blocks_flat_for: per-layer size overflows u64".to_string()
        })?;
        let block_stride_u64 = per_layer_u64
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                "restore_sliding_raw_blocks_flat_for: block stride overflows u64".to_string()
            })?;
        let expected_bytes_u64 = block_stride_u64
            .checked_mul(u64::from(live_blocks))
            .ok_or_else(|| {
                "restore_sliding_raw_blocks_flat_for: total size overflows u64".to_string()
            })?;
        let key_len = usize::try_from(key_blob).map_err(|_| {
            "restore_sliding_raw_blocks_flat_for: key blob size overflows usize".to_string()
        })?;
        let value_len = usize::try_from(value_blob).map_err(|_| {
            "restore_sliding_raw_blocks_flat_for: value blob size overflows usize".to_string()
        })?;
        let layer_stride = usize::try_from(per_layer_u64).map_err(|_| {
            "restore_sliding_raw_blocks_flat_for: per-layer size overflows usize".to_string()
        })?;
        let block_stride = usize::try_from(block_stride_u64).map_err(|_| {
            "restore_sliding_raw_blocks_flat_for: block stride overflows usize".to_string()
        })?;
        let expected_bytes = usize::try_from(expected_bytes_u64).map_err(|_| {
            "restore_sliding_raw_blocks_flat_for: total size overflows usize".to_string()
        })?;
        if flat_bytes.len() != expected_bytes {
            return Err(format!(
                "restore_sliding_raw_blocks_flat_for: expected {expected_bytes} bytes \
                 ({live_blocks} live blocks x {num_layers} layers x ({key_blob} + {value_blob}) bytes), \
                 got {}",
                flat_bytes.len()
            ));
        }

        self.restore_sliding_raw_blocks_inner(
            "restore_sliding_raw_blocks_flat_for",
            seq_id,
            prompt_tokens,
            boundary,
            first_live_block,
            live_blocks,
            |block_ids| {
                block_ids
                    .iter()
                    .enumerate()
                    .map(|(b_idx, &block_id)| {
                        let block_base = b_idx * block_stride;
                        let mut refs = Vec::with_capacity(num_layers);
                        for layer in 0..num_layers {
                            let layer_base = block_base + layer * layer_stride;
                            let k = &flat_bytes[layer_base..layer_base + key_len];
                            let v =
                                &flat_bytes[layer_base + key_len..layer_base + key_len + value_len];
                            refs.push((k, v));
                        }
                        (block_id, refs)
                    })
                    .collect()
            },
        )
    }

    /// Record tokens emitted/consumed in this request. Updates
    /// `request_tokens` and `block_table.num_tokens`. Caller passes
    /// EVERY token (prompt prefill + decoded output) in order.
    ///
    /// `tokens.len()` may be 1 (decode step) or N (full prefill batch).
    ///
    /// ## Lazy block allocation
    ///
    /// If the new tokens push the request past the currently-allocated
    /// block-table capacity (`num_blocks * block_size`), this call lazily
    /// allocates additional blocks from the shared `BlockAllocator` to
    /// cover the deficit. This matches vLLM's decode pattern and avoids
    /// pre-reserving the speculative `max_new_tokens` budget (which would
    /// blow out the pool when clients send `max_tokens=128000`).
    ///
    /// On allocator exhaustion the call returns `Err` WITHOUT extending
    /// `request_tokens` or `block_table.num_tokens`, so the caller can
    /// stop generation gracefully without writing to a non-existent block.
    pub fn record_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if self.block_table.is_none() {
            return Err("record_tokens called before reset_for_new_request".to_string());
        }
        // Nothing may be written on top of a cached prefix whose out-of-pool
        // half is unaccounted for.
        self.ensure_aux_prefix_primed("record_tokens")?;
        // Compute the new total BEFORE mutating state so we can grow the
        // block table first and leave caller-visible state unchanged on
        // allocator exhaustion.
        let prior_len = self.request_tokens.len() as u32;
        let added = tokens.len() as u32;
        let new_total = prior_len.checked_add(added).ok_or_else(|| {
            format!("record_tokens: token cursor overflow (prior={prior_len}, adding={added})")
        })?;

        // Lazily grow block_table if the new tokens cross a block boundary.
        // On exhaustion, the helper rolls back any partial allocations so
        // request state stays consistent with the pre-call state.
        self.ensure_blocks_for_total_tokens(new_total)?;

        // Allocation succeeded — now safe to extend bookkeeping.
        let block_table = self
            .block_table
            .as_mut()
            .ok_or_else(|| "record_tokens: block_table disappeared mid-call".to_string())?;
        self.request_tokens.extend_from_slice(tokens);
        block_table.set_num_tokens(new_total);
        self.meta.invalidate(MetadataClear::PrefillInputs);
        Ok(())
    }

    /// Record one scheduler-produced token against exactly one sequence.
    /// Allocation exhaustion is returned for this row only; callers can park
    /// it without rolling back or releasing any peer in the batch.
    pub fn record_token_for(&mut self, seq_id: SeqId, token: u32) -> Result<(), String> {
        self.activate_request(seq_id)?;
        self.record_tokens(&[token])
    }

    /// Record one scheduler-owned slice against exactly one sequence.
    /// Allocation is atomic for the slice: exhaustion leaves the request
    /// cursor unchanged, allowing the executor to roll back earlier peers and
    /// hand the squeeze to scheduler preemption policy.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_tokens_for(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<(), String> {
        self.activate_request(seq_id)?;
        self.record_tokens(tokens)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_tokens_for(&mut self, seq_id: SeqId, tokens: &[u32]) -> Result<(), String> {
        self.activate_request(seq_id)?;
        self.record_tokens(tokens)
    }

    /// Record a not-yet-drained decode token as a placeholder so the
    /// submit-ahead decode arm can build this step's forward BEFORE the
    /// sampled id reaches the host. Routes through
    /// [`Self::record_tokens`] so lazy block growth, the aux-prefix prime
    /// check, and block-table accounting all run identically — only the
    /// stored id differs. `u32::MAX` is the sentinel: it can never be a
    /// valid token id, and the record-first contract means the KV write
    /// slot derives from the recorded token COUNT, never the id value.
    ///
    /// The placeholder must be resolved before any reader consumes
    /// `request_tokens` VALUES: [`Self::patch_last_recorded_token`] writes
    /// the real id once the drain lands, [`Self::rollback_last_tokens`]
    /// drops the record on a terminal step. Mid-decode readers (write-slot
    /// derivation, `seq_lens`) consult `len()` only.
    pub fn record_placeholder_token(&mut self) -> Result<(), String> {
        self.record_tokens(&[u32::MAX])
    }

    /// Non-growing, zero-sync, zero-evict counterpart to
    /// [`Self::record_placeholder_token`] for speculative submit-ahead decode.
    ///
    /// Mirrors [`Self::record_tokens`] (`&[u32::MAX]`), EXCEPT when crossing a
    /// block boundary it acquires `self.allocator` once and checks
    /// `guard.num_free_blocks() >= to_allocate + held` BEFORE mutating any
    /// state:
    /// - If `new_total > self.max_capacity_tokens()`, or if fewer than
    ///   `to_allocate + held` blocks are already on the allocator's free list,
    ///   returns `Ok(false)` with **zero** pool growth, **zero** GPU sync,
    ///   **zero** cached-leaf/pinned-interior eviction, and **zero** adapter
    ///   mutation.
    /// - Otherwise pops strictly from `free_blocks` via
    ///   `BlockAllocator::reserve(to_allocate, held)` (zero eviction because
    ///   `num_free_blocks() >= to_allocate + held`), records `u32::MAX`,
    ///   updates `num_tokens`, invalidates `MetadataClear::PrefillInputs`, and
    ///   returns `Ok(true)`.
    pub fn try_record_placeholder_token_if_free(&mut self) -> Result<bool, String> {
        if self.block_table.is_none() {
            return Err(
                "try_record_placeholder_token_if_free called before reset_for_new_request"
                    .to_string(),
            );
        }
        self.ensure_aux_prefix_primed("try_record_placeholder_token_if_free")?;
        if self.block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let Ok(prior_len) = u32::try_from(self.request_tokens.len()) else {
            return Ok(false);
        };
        let Some(new_total) = prior_len.checked_add(1) else {
            return Ok(false);
        };
        if new_total > self.max_capacity_tokens() {
            return Ok(false);
        }
        let current_blocks = self
            .block_table
            .as_ref()
            .ok_or_else(|| "block_table checked above".to_string())?
            .num_blocks() as u32;
        let needed_total_blocks = new_total.div_ceil(self.block_size);
        if needed_total_blocks > current_blocks {
            let to_allocate = needed_total_blocks - current_blocks;
            let held = self.held_blocks();
            let Some(need) = to_allocate.checked_add(held) else {
                return Ok(false);
            };
            let newly_allocated = {
                let mut guard = self
                    .allocator
                    .lock()
                    .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
                if guard.num_free_blocks() < need {
                    return Ok(false);
                }
                guard.reserve(to_allocate, held).map_err(|taken| {
                    format!(
                        "try_record_placeholder_token_if_free: allocator failed to reserve \
                         {to_allocate} free block(s) after verifying {need} free \
                         (reserved {taken} before rollback)"
                    )
                })?
            };
            let block_table = self
                .block_table
                .as_mut()
                .ok_or_else(|| "block_table checked above".to_string())?;
            for block in newly_allocated {
                block_table.add_block(block);
            }
        }
        if let Some(seq_id) = self.active_seq {
            self.clear_refusal(seq_id);
        }
        let block_table = self.block_table.as_mut().ok_or_else(|| {
            "try_record_placeholder_token_if_free: block_table disappeared mid-call".to_string()
        })?;
        self.request_tokens.push(u32::MAX);
        block_table.set_num_tokens(new_total);
        self.meta.invalidate(MetadataClear::PrefillInputs);
        Ok(true)
    }

    /// Patch the most recently recorded token in place. Pair for
    /// [`Self::record_placeholder_token`]: the submit-ahead decode arm
    /// records `u32::MAX` before the sampled id is drained, then writes
    /// the real id here once the host read lands. Callers MUST patch (or
    /// roll back) before any prefix-hash / finalize path reads
    /// `request_tokens` values — mid-decode readers use `len()` only.
    ///
    /// Errors if the active request has no recorded tokens, or if the
    /// tail record is NOT the placeholder sentinel — a mispaired call
    /// (double-commit, patch after a real `record_tokens`) must fail
    /// loud rather than clobber a real id that feeds `continue_turn`'s
    /// `starts_with` and prefix hashing.
    pub fn patch_last_recorded_token(&mut self, token: u32) -> Result<(), String> {
        let last = self
            .request_tokens
            .last_mut()
            .ok_or_else(|| "patch_last_recorded_token: no recorded tokens to patch".to_string())?;
        if *last != u32::MAX {
            return Err("patch_last_recorded_token: tail is not a placeholder record".to_string());
        }
        *last = token;
        Ok(())
    }

    /// [`Self::record_placeholder_token`] for `rows` rows at once: the
    /// DFlash2 verify books its rows before its device ids reach the host.
    pub(crate) fn record_placeholder_tokens(&mut self, rows: usize) -> Result<(), String> {
        self.record_tokens(&vec![u32::MAX; rows])
    }

    /// [`Self::patch_last_recorded_token`] for the last `tokens.len()`
    /// records, which must all be placeholders.
    pub(crate) fn patch_last_recorded_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        let len = self.request_tokens.len();
        if tokens.is_empty() || tokens.len() > len {
            return Err(format!(
                "patch_last_recorded_tokens: {} ids for {len} recorded tokens",
                tokens.len()
            ));
        }
        let tail = &mut self.request_tokens[len - tokens.len()..];
        if tail.iter().any(|&id| id != u32::MAX) {
            return Err("patch_last_recorded_tokens: tail is not a placeholder record".to_string());
        }
        tail.copy_from_slice(tokens);
        Ok(())
    }

    /// Reorder the trailing `tree_len` recorded token IDs along a strictly-increasing
    /// `accepted_rows` path (`request_tokens[anchor + d] = request_tokens[anchor + accepted_rows[d]]`)
    /// WITHOUT truncating `request_tokens` (so the subsequent `commit_cycle` rollback of
    /// `tree_len - accepted_rows.len()` drops only the unaccepted tail).
    pub fn compact_recorded_tree_tokens_for(
        &mut self,
        seq_id: SeqId,
        tree_len: usize,
        accepted_rows: &[usize],
    ) -> Result<(), String> {
        self.activate_request(seq_id)?;
        let len = self.request_tokens.len();
        if tree_len > len {
            return Err(format!(
                "compact_recorded_tree_tokens_for: tree_len={tree_len} exceeds recorded tokens={len}"
            ));
        }
        if accepted_rows.len() > tree_len {
            return Err(format!(
                "compact_recorded_tree_tokens_for: accepted_rows.len()={} exceeds tree_len={tree_len}",
                accepted_rows.len()
            ));
        }
        for (d, &row) in accepted_rows.iter().enumerate() {
            if row >= tree_len {
                return Err(format!(
                    "compact_recorded_tree_tokens_for: accepted_rows[{d}]={row} >= tree_len={tree_len}"
                ));
            }
            if d > 0 && row <= accepted_rows[d - 1] {
                return Err(format!(
                    "compact_recorded_tree_tokens_for: accepted_rows must be strictly increasing (got {} then {row})",
                    accepted_rows[d - 1]
                ));
            }
        }
        if accepted_rows.iter().enumerate().all(|(d, &row)| row == d) {
            return Ok(());
        }
        let anchor = len - tree_len;
        for (d, &row) in accepted_rows.iter().enumerate() {
            if row != d {
                self.request_tokens[anchor + d] = self.request_tokens[anchor + row];
            }
        }
        Ok(())
    }

    /// Roll back the most recent `n` tokens from `request_tokens` and
    /// `block_table.num_tokens`. Used by the C++ compiled-paged dispatcher
    /// when a forward step fails after `record_tokens` has already advanced
    /// the cursor: the caller wants to retry the same token through the
    /// pure-Rust paged path, which calls `record_tokens(&[token_id])` again
    /// inside `run_paged_decode_step`. Rolling back here keeps the cursor
    /// in sync with the actual KV-pool contents (no garbage slot was
    /// written because the C++ forward returned null before reaching
    /// `paged_kv_write`).
    ///
    /// Note: this DOES NOT free any block that may have been lazily
    /// allocated by the failing `record_tokens` call. Keeping that block
    /// alive is harmless — the immediate retry through the pure-Rust path
    /// will append into it via `ensure_blocks_for_total_tokens`'s no-op
    /// branch (`needed_total_blocks <= current_blocks`). The block will be
    /// freed normally on `release_request` at end of turn.
    ///
    /// Errors if `n > request_tokens.len()` (caller asked to roll back
    /// past the start of the request) or if the adapter has no live
    /// block_table.
    pub fn rollback_last_tokens(&mut self, n: u32) -> Result<(), String> {
        let prior_len = {
            if self.block_table.is_none() {
                return Err("rollback_last_tokens called before reset_for_new_request".to_string());
            }
            self.request_tokens.len() as u32
        };
        if n > prior_len {
            return Err(format!(
                "rollback_last_tokens: cannot roll back {n} tokens; only {prior_len} recorded"
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let new_len = prior_len - n;
        let block_size = self.block_size;
        let (partial_detach, detach_empty_from) = if block_size > 0 {
            let block_table = self
                .block_table
                .as_ref()
                .ok_or_else(|| "block_table checked above".to_string())?;
            let guard = self
                .allocator
                .lock()
                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
            let is_shared_or_cached = |block: &Arc<PhysicalBlock>| {
                self.null_block
                    .as_ref()
                    .is_none_or(|nb| nb.block_id != block.block_id)
                    && (block.get_ref_count() > 1 || guard.is_block_cached(block.block_id))
            };
            let partial_detach = if !new_len.is_multiple_of(block_size) {
                let partial_idx = (new_len / block_size) as usize;
                block_table
                    .blocks()
                    .get(partial_idx)
                    .filter(|block| is_shared_or_cached(block))
                    .map(|block| (partial_idx, Arc::clone(block)))
            } else {
                None
            };
            let first_empty_idx = new_len.div_ceil(block_size) as usize;
            let has_shared_empty = block_table
                .blocks()
                .get(first_empty_idx..)
                .is_some_and(|tail| tail.iter().any(is_shared_or_cached));
            (partial_detach, has_shared_empty.then_some(first_empty_idx))
        } else {
            (None, None)
        };

        if partial_detach.is_none() && detach_empty_from.is_none() {
            let block_table = self
                .block_table
                .as_mut()
                .ok_or_else(|| "block_table checked above".to_string())?;
            self.request_tokens.truncate(new_len as usize);
            block_table.set_num_tokens(new_len);
            self.cached_token_count = self.cached_token_count.min(new_len);
            self.meta.invalidate(MetadataClear::PrefillInputs);
            return Ok(());
        }

        // Rewinding into or past an already-published/shared KV page: drain
        // all pending pool writes FIRST before copying or freeing ANY physical
        // block (including private tail blocks popped on an aligned rewind),
        // so a stale native write can never land on a recycled block. If the
        // drain fails, both `block_table` and `request_tokens` stay untouched.
        self.eval_pending_pool_writes()?;
        let cow_replacement = if let Some((partial_idx, old_partial)) = partial_detach {
            let layer_bytes = self
                .layer_kv_pool
                .read_block_all_layers(old_partial.block_id)?;
            let mut grow_attempted = false;
            let held = self.held_blocks();
            let shortfall = {
                let guard = self
                    .allocator
                    .lock()
                    .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
                self.grow_shortfall(&guard, 1u32.saturating_add(held))
            };
            if shortfall > 0 {
                grow_attempted = true;
                self.try_grow_pool(shortfall);
            }
            let new_block = loop {
                let reserved = self
                    .allocator
                    .lock()
                    .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?
                    .reserve(1, held);
                match reserved {
                    Ok(mut blocks) => {
                        break blocks.pop().ok_or_else(|| {
                            "BlockAllocator::reserve(1) returned empty".to_string()
                        })?;
                    }
                    Err(_) => {
                        let retry_shortfall = {
                            let guard = self
                                .allocator
                                .lock()
                                .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
                            self.grow_shortfall(&guard, 1u32.saturating_add(held))
                        };
                        if grow_attempted || !self.try_grow_pool(retry_shortfall) {
                            return Err(format!(
                                "rollback_last_tokens: could not allocate private COW block \
                                 for published page at logical index {partial_idx}"
                            ));
                        }
                        grow_attempted = true;
                    }
                }
            };
            let layer_refs: Vec<(&[u8], &[u8])> = layer_bytes
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            if let Err(err) = self
                .layer_kv_pool
                .write_block_all_layers(new_block.block_id, &layer_refs)
            {
                if let Ok(mut guard) = self.allocator.lock() {
                    guard.free(new_block);
                }
                return Err(err);
            }
            Some((partial_idx, old_partial, new_block))
        } else {
            None
        };

        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        let block_table = self
            .block_table
            .as_mut()
            .ok_or_else(|| "block_table checked above".to_string())?;
        let mut cow_replaced_idx = None;
        if let Some((partial_idx, old_partial, new_block)) = cow_replacement {
            let replaced = block_table.replace_block(partial_idx, new_block);
            debug_assert!(replaced, "partial_idx checked in bounds above");
            guard.free(old_partial);
            cow_replaced_idx = Some(partial_idx);
        }
        if let Some(from_idx) = detach_empty_from {
            while block_table.num_blocks() > from_idx {
                if let Some(popped) = block_table.pop_block()
                    && self
                        .null_block
                        .as_ref()
                        .is_none_or(|nb| nb.block_id != popped.block_id)
                {
                    guard.free(popped);
                }
            }
        }
        drop(guard);

        self.request_tokens.truncate(new_len as usize);
        if let Some(block_table) = self.block_table.as_mut() {
            block_table.set_num_tokens(new_len);
            self.first_unpruned_swa_block =
                self.first_unpruned_swa_block.min(block_table.num_blocks());
            if let Some(partial_idx) = cow_replaced_idx {
                self.first_unpruned_swa_block = self.first_unpruned_swa_block.min(partial_idx);
            }
        } else {
            self.first_unpruned_swa_block = 0;
        }
        self.cached_token_count = self.cached_token_count.min(new_len);
        self.already_registered = false;
        self.meta.invalidate(MetadataClear::AttentionInputs);
        Ok(())
    }

    /// Roll back the most recent `n` tokens of exactly one sequence.
    /// Bookkeeping-only, like [`Self::rollback_last_tokens`]: no block is
    /// freed, and the next `record_tokens_for` on this sequence overwrites
    /// the vacated slots in place (vLLM's rejected-draft subtraction,
    /// `vllm/v1/core/sched/scheduler.py::update_from_output`).
    pub fn rollback_last_tokens_for(&mut self, seq_id: SeqId, n: u32) -> Result<(), String> {
        self.activate_request(seq_id)?;
        self.rollback_last_tokens(n)
    }

    /// Atomically record one decode token for each scheduled row.
    ///
    /// Snapshots each row's logical position BEFORE recording (the value
    /// families use as `planned_rows`), then records every row's token.
    /// On any failure, rolls back the already-recorded rows in reverse
    /// order and returns the original error — callers see all-or-nothing.
    /// Rejects duplicate seq_ids: each row must be a distinct sequence.
    pub fn record_tokens_batched(
        &mut self,
        rows: &[(SeqId, u32)],
    ) -> Result<Vec<(SeqId, u32)>, String> {
        // Record every row's token BEFORE the forward (record-first
        // contract); roll back recorded rows on failure so a partial
        // record set never skews the pool. Rollback failures compose with
        // the original error: the scheduler's allocation-blocked probe
        // reads the original "could not reserve" text, which a bare
        // rollback error would drop.
        crate::transformer::paged_policy::record_decode_wave(self, rows, "record_tokens_batched")
    }

    /// Whether a wave that records `tokens` more tokens for each `(seq,
    /// tokens)` row fits. Below the max pool it always passes: rows reserve
    /// one at a time and the pool may grow. At the max the wave reserves all
    /// or nothing, so free plus evictable blocks must cover the sum of the
    /// rows' new blocks before any row records.
    pub(crate) fn check_wave_fits(&self, rows: &[(SeqId, u32)]) -> Result<(), String> {
        if self.block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        for &(seq_id, _) in rows {
            self.clear_refusal(seq_id);
        }
        let guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        if guard.num_blocks() < guard.max_num_blocks() {
            return Ok(());
        }
        let capacity = self.max_capacity_tokens();
        let mut need = 0u64;
        let mut row_needs = Vec::with_capacity(rows.len());
        for &(seq_id, tokens) in rows {
            let (Some(current), Some(table)) = (
                self.current_token_count_for(seq_id),
                self.block_table_for(seq_id),
            ) else {
                continue;
            };
            let new_total = current.saturating_add(tokens);
            if new_total > capacity {
                return Err(format!(
                    "context_length_exceeded: requested {new_total} tokens during decode, \
                     paged cache capacity is {capacity} tokens"
                ));
            }
            let needed_total = new_total.div_ceil(self.block_size);
            let row_need = needed_total.saturating_sub(table.num_blocks() as u32);
            need += u64::from(row_need);
            if row_need > 0 {
                row_needs.push((seq_id, row_need));
            }
        }
        let need = u32::try_from(need).unwrap_or(u32::MAX);
        if need > 0 && !guard.can_allocate(need) {
            let available = guard.free_or_evictable_blocks();
            for (seq_id, row_need) in row_needs {
                self.refuse_with(seq_id, row_need, available);
            }
            return Err(format!(
                "context_length_exceeded: paged decode could not reserve {need} more block(s) \
                 for a {}-row wave at the max pool",
                rows.len()
            ));
        }
        Ok(())
    }

    /// Build the slot mapping for a contiguous chunk of tokens starting
    /// at `first_logical_position` in this request. Each entry is the
    /// kernel-encoded slot index `block_id * block_size + position_in_block`
    /// (vLLM convention; verified against `reshape_and_cache.metal`).
    ///
    /// Returns an error if any position falls outside the request's
    /// allocated block table (i.e. caller forgot to allocate enough
    /// suffix blocks before writing).
    #[cfg(not(feature = "test-hooks"))]
    fn build_slot_mapping(
        &self,
        first_logical_position: u32,
        num_tokens: u32,
    ) -> Result<Vec<i64>, String> {
        self.build_slot_mapping_inner(first_logical_position, num_tokens)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn build_slot_mapping(
        &self,
        first_logical_position: u32,
        num_tokens: u32,
    ) -> Result<Vec<i64>, String> {
        self.build_slot_mapping_inner(first_logical_position, num_tokens)
    }

    fn build_slot_mapping_inner(
        &self,
        first_logical_position: u32,
        num_tokens: u32,
    ) -> Result<Vec<i64>, String> {
        let block_table = self
            .block_table
            .as_ref()
            .ok_or_else(|| "build_slot_mapping called before reset_for_new_request".to_string())?;

        let mut slot_mapping: Vec<i64> = Vec::with_capacity(num_tokens as usize);
        for i in 0..num_tokens {
            let logical_pos = first_logical_position
                .checked_add(i)
                .ok_or_else(|| "logical position overflow in build_slot_mapping".to_string())?;
            let slot = block_table
                .absolute_slot_index(logical_pos)
                .ok_or_else(|| {
                    format!(
                        "logical position {logical_pos} has no allocated block (request \
                         has {} blocks × block_size {} = {} slots; allocate more suffix blocks)",
                        block_table.num_blocks(),
                        self.block_size,
                        block_table.num_blocks() as u32 * self.block_size
                    )
                })?;
            slot_mapping.push(slot);
        }
        Ok(slot_mapping)
    }

    fn raw_key_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        let raw = self.layer_kv_pool.key_cache_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "key_pool_array").map_err(|e| format!("key_pool_array: {e}"))
    }

    fn raw_value_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        let raw = self.layer_kv_pool.value_cache_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "value_pool_array").map_err(|e| format!("value_pool_array: {e}"))
    }

    /// The K and V scale planes of `layer_idx` as fresh f32 views, or the
    /// unit `[1]` array for a pool without scale planes.
    fn raw_scale_arrays(&self, layer_idx: u32) -> Result<(MxArray, MxArray), String> {
        if !self.layer_kv_pool.cache_dtype().has_scales() {
            return Ok((
                self.unit_kv_scale_array.clone(),
                self.unit_kv_scale_array.clone(),
            ));
        }
        let key = self.layer_kv_pool.key_scale_array_raw(layer_idx)?;
        let key = MxArray::from_handle(key, "key_scale_array")
            .map_err(|e| format!("key_scale_array: {e}"))?;
        let value = self.layer_kv_pool.value_scale_array_raw(layer_idx)?;
        let value = MxArray::from_handle(value, "value_scale_array")
            .map_err(|e| format!("value_scale_array: {e}"))?;
        Ok((key, value))
    }

    /// The index plane of `layer_idx` as a fresh view in the pool's index
    /// dtype, `None` for a pool without one.
    fn raw_index_array(&self, layer_idx: u32) -> Result<Option<MxArray>, String> {
        if self.layer_kv_pool.layout().index_rows == 0 {
            return Ok(None);
        }
        let raw = self.layer_kv_pool.index_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "index_pool_array")
            .map(Some)
            .map_err(|e| format!("index_pool_array: {e}"))
    }

    /// The index scale plane of `layer_idx` as a fresh `uint8` view, `None` for
    /// a pool without an index scale plane.
    fn raw_index_scale_array(&self, layer_idx: u32) -> Result<Option<MxArray>, String> {
        if self.layer_kv_pool.layout().index_rows == 0
            || self.layer_kv_pool.index_dtype() != mlx_paged_attn::metal::MetalDtype::Fp8E4M3Ue8m0
        {
            return Ok(None);
        }
        let raw = self.layer_kv_pool.index_scale_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "index_scale_pool_array")
            .map(Some)
            .map_err(|e| format!("index_scale_pool_array: {e}"))
    }

    fn native_pool_arrays_for_layer(&mut self, layer_idx: u32) -> Result<PoolLayerArrays, String> {
        let idx = layer_idx as usize;
        if idx >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "native_pool_arrays_for_layer: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        let pool_generation = self.layer_kv_pool.generation();
        if self.native_pool_arrays[idx]
            .as_ref()
            .is_none_or(|state| state.generation != pool_generation)
        {
            // First use, or the pool grew (possibly driven by another
            // adapter sharing it) and the cached views wrap dead buffers.
            let key = self.raw_key_pool_array(layer_idx)?;
            let value = self.raw_value_pool_array(layer_idx)?;
            let (k_scale, v_scale) = self.raw_scale_arrays(layer_idx)?;
            let index = self.raw_index_array(layer_idx)?;
            let index_scale = self.raw_index_scale_array(layer_idx)?;
            self.native_pool_arrays[idx] = Some(NativePoolArrays {
                key,
                value,
                k_scale,
                v_scale,
                index,
                index_scale,
                dirty: false,
                generation: pool_generation,
            });
        }
        let state = self
            .native_pool_arrays
            .get(idx)
            .and_then(|arrays| arrays.as_ref())
            .ok_or_else(|| "native pool arrays initialized above".to_string())?;
        Ok(PoolLayerArrays {
            key: state.key.clone(),
            value: state.value.clone(),
            k_scale: state.k_scale.clone(),
            v_scale: state.v_scale.clone(),
        })
    }

    fn replace_native_pool_arrays(
        &mut self,
        layer_idx: u32,
        arrays: PoolLayerArrays,
    ) -> Result<(), String> {
        let idx = layer_idx as usize;
        if idx >= self.native_pool_arrays.len() {
            return Err(format!(
                "replace_native_pool_arrays: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                self.native_pool_arrays.len()
            ));
        }
        let generation = self.layer_kv_pool.generation();
        let (index, index_scale) = match self.native_pool_arrays[idx].take() {
            Some(state) if state.generation == generation => (state.index, state.index_scale),
            _ => (
                self.raw_index_array(layer_idx)?,
                self.raw_index_scale_array(layer_idx)?,
            ),
        };
        self.native_pool_arrays[idx] = Some(NativePoolArrays {
            key: arrays.key,
            value: arrays.value,
            k_scale: arrays.k_scale,
            v_scale: arrays.v_scale,
            index,
            index_scale,
            dirty: true,
            generation,
        });
        Ok(())
    }

    /// Adopt the four outputs of `mlx_paged_kv_write_forward` as the
    /// layer's pool arrays. `Ok(false)` (outputs freed) when the call
    /// failed. A pool without scale planes keeps the unit scale array: its
    /// scale outputs alias that `[1]` input.
    fn adopt_native_write(
        &mut self,
        layer_idx: u32,
        ok: bool,
        outputs: [*mut mlx_sys::mlx_array; 4],
    ) -> Result<bool, String> {
        if !ok || outputs.iter().any(|output| output.is_null()) {
            for output in outputs {
                if !output.is_null() {
                    // SAFETY: a non-null output is an owned handle the FFI
                    // call returned and nothing else holds.
                    unsafe { mlx_sys::mlx_array_delete(output) };
                }
            }
            return Ok(false);
        }
        let [key, value, k_scale, v_scale] = outputs;
        let key = MxArray::from_handle(key, "paged_kv_write_forward k_pool");
        let value = MxArray::from_handle(value, "paged_kv_write_forward v_pool");
        let k_scale = MxArray::from_handle(k_scale, "paged_kv_write_forward k_scale");
        let v_scale = MxArray::from_handle(v_scale, "paged_kv_write_forward v_scale");
        let key = key.map_err(|e| format!("paged_kv_write k_pool output: {e}"))?;
        let value = value.map_err(|e| format!("paged_kv_write v_pool output: {e}"))?;
        let k_scale = k_scale.map_err(|e| format!("paged_kv_write k_scale output: {e}"))?;
        let v_scale = v_scale.map_err(|e| format!("paged_kv_write v_scale output: {e}"))?;
        let (k_scale, v_scale) = if !self.layer_kv_pool.cache_dtype().has_scales() {
            (
                self.unit_kv_scale_array.clone(),
                self.unit_kv_scale_array.clone(),
            )
        } else {
            (k_scale, v_scale)
        };
        self.replace_native_pool_arrays(
            layer_idx,
            PoolLayerArrays {
                key,
                value,
                k_scale,
                v_scale,
            },
        )?;
        Ok(true)
    }

    fn write_slot_mapping_array(
        &mut self,
        first_logical_position: u32,
        num_tokens: u32,
    ) -> Result<(MxArray, i64, i64), String> {
        let token_count = self.request_tokens.len() as u32;
        // Revision is O(1) and tracks every physical mutation of the
        // block table; a raw block-count scan was O(blocks) per call and
        // could alias across same-size relayouts.
        let physical_revision = self
            .block_table
            .as_ref()
            .map(|table| table.physical_revision())
            .unwrap_or(0);
        if let Some(hit) = self.meta.write_slot_mapping(
            token_count,
            first_logical_position,
            num_tokens,
            physical_revision,
        ) {
            return Ok(hit);
        }

        let slot_mapping = self.build_slot_mapping(first_logical_position, num_tokens)?;
        self.meta.store_write_slot_mapping(
            token_count,
            first_logical_position,
            num_tokens,
            physical_revision,
            slot_mapping,
        )
    }

    fn collect_pending_pool_write_arrays(&mut self) -> (Vec<usize>, Vec<MxArray>) {
        let mut dirty_layers = Vec::new();
        let mut arrays: Vec<MxArray> = Vec::new();
        let pool_generation = self.layer_kv_pool.generation();
        for (layer_idx, slot) in self.native_pool_arrays.iter_mut().enumerate() {
            let Some(state) = slot.as_ref() else {
                continue;
            };
            if state.generation != pool_generation {
                // The pool grew since these views were built (another
                // adapter sharing the pool may have driven it). Evaling
                // them would write into the pre-grow buffers; drop them so
                // the next consumer rebuilds against the live pool.
                if state.dirty {
                    // The write was never evaluated: its tokens are NOT in
                    // any buffer. This is data loss for whoever issued the
                    // write, so say so loudly instead of dropping silently.
                    tracing::warn!(
                        target: "mlx_core::paged_kv",
                        "paged KV pool grow discarded an unevaluated native write for layer \
                         {layer_idx}: the pool was grown while the write was still lazy, so \
                         its tokens were never copied into the new buffers"
                    );
                }
                *slot = None;
                continue;
            }
            if state.dirty {
                dirty_layers.push(layer_idx);
                let mut push_pending = |arr: &MxArray| {
                    if !arr.is_available() {
                        arrays.push(arr.clone());
                    }
                };
                push_pending(&state.key);
                push_pending(&state.value);
                push_pending(&state.k_scale);
                push_pending(&state.v_scale);
                if let Some(idx_arr) = &state.index {
                    push_pending(idx_arr);
                }
                if let Some(idx_scale_arr) = &state.index_scale {
                    push_pending(idx_scale_arr);
                }
            }
        }
        (dirty_layers, arrays)
    }

    pub fn eval_pending_pool_writes(&mut self) -> Result<(), String> {
        let (dirty_layers, arrays) = self.collect_pending_pool_write_arrays();
        if dirty_layers.is_empty() {
            return Ok(());
        }
        if arrays.is_empty() {
            for state in self.native_pool_arrays.iter_mut().flatten() {
                state.dirty = false;
            }
            return Ok(());
        }
        let trace_enabled = inference_trace_enabled();
        let trace_start = trace_enabled.then(Instant::now);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv eval_pending_pool_writes_start layers={:?} arrays={}",
                dirty_layers,
                arrays.len()
            ));
        }
        let refs: Vec<&MxArray> = arrays.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "eval_pending_pool_writes")
            .map_err(|e| format!("eval_pending_pool_writes: {e}"))?;
        for state in self.native_pool_arrays.iter_mut().flatten() {
            state.dirty = false;
        }
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv eval_pending_pool_writes_done layers={:?} arrays={} elapsed_ms={:.1}",
                dirty_layers,
                arrays.len(),
                trace_start.map(elapsed_ms).unwrap_or(0.0)
            ));
        }
        Ok(())
    }

    pub fn async_eval_pending_pool_writes(&mut self) -> Result<(), String> {
        let (dirty_layers, arrays) = self.collect_pending_pool_write_arrays();
        if dirty_layers.is_empty() {
            return Ok(());
        }
        if arrays.is_empty() {
            for state in self.native_pool_arrays.iter_mut().flatten() {
                state.dirty = false;
            }
            return Ok(());
        }
        let trace_enabled = inference_trace_enabled();
        let trace_start = trace_enabled.then(Instant::now);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv async_eval_pending_pool_writes_start layers={:?} arrays={}",
                dirty_layers,
                arrays.len()
            ));
        }
        let refs: Vec<&MxArray> = arrays.iter().collect();
        MxArray::flush_single_stream_gpu_barrier_with_context(&refs, "paged_kv_async_pool_writes")
            .map_err(|e| e.reason)?;
        for state in self.native_pool_arrays.iter_mut().flatten() {
            state.dirty = false;
        }
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv async_eval_pending_pool_writes_done layers={:?} arrays={} elapsed_ms={:.1}",
                dirty_layers,
                arrays.len(),
                trace_start.map(elapsed_ms).unwrap_or(0.0)
            ));
        }
        Ok(())
    }

    /// Collect all dirty native pool-write arrays WITHOUT clearing their `dirty`
    /// marks so a caller can submit them in a single `eval` / `async_eval` batch
    /// alongside recurrent states and sampled tokens, and only clear `dirty` via
    /// [`Self::mark_pending_pool_writes_submitted`] once submission succeeds.
    pub fn pending_pool_write_arrays_for_eval(&self) -> Vec<MxArray> {
        let mut arrays: Vec<MxArray> = Vec::new();
        let pool_generation = self.layer_kv_pool.generation();
        for (layer_idx, slot) in self.native_pool_arrays.iter().enumerate() {
            let Some(state) = slot.as_ref() else {
                continue;
            };
            if state.generation != pool_generation {
                if state.dirty {
                    tracing::warn!(
                        target: "mlx_core::paged_kv",
                        "paged KV pool grow invalidated an unevaluated native write for layer \
                         {layer_idx}: the pool was grown while the write was still lazy, so its \
                         tokens were never copied into the new buffers"
                    );
                }
                continue;
            }
            if state.dirty {
                for arr in [&state.key, &state.value, &state.k_scale, &state.v_scale]
                    .into_iter()
                    .chain(state.index.iter())
                    .chain(state.index_scale.iter())
                {
                    if !arr.is_available() {
                        arrays.push(arr.clone());
                    }
                }
            }
        }
        arrays
    }

    /// Collect all live-generation `dirty` native pool-write arrays regardless
    /// of `MxArray::is_available()` so deterministic barrier tests can force a
    /// sub-slice pause evaluation even if a tiny async GPU write already
    /// completed before the pause point.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn dirty_pending_pool_write_arrays_for_test(&self) -> Vec<MxArray> {
        let mut arrays: Vec<MxArray> = Vec::new();
        let pool_generation = self.layer_kv_pool.generation();
        for slot in &self.native_pool_arrays {
            let Some(state) = slot.as_ref() else {
                continue;
            };
            if state.generation == pool_generation && state.dirty {
                for arr in [&state.key, &state.value, &state.k_scale, &state.v_scale]
                    .into_iter()
                    .chain(state.index.iter())
                    .chain(state.index_scale.iter())
                {
                    arrays.push(arr.clone());
                }
            }
        }
        arrays
    }

    /// Clear `dirty` marks on all live-generation native pool-write entries
    /// AFTER their `eval` / `async_eval` submission has returned `Ok(())`
    /// (and drop any stale pre-grow entries).
    pub(crate) fn mark_pending_pool_writes_submitted(&mut self) {
        let pool_generation = self.layer_kv_pool.generation();
        for slot in &mut self.native_pool_arrays {
            match slot.as_mut() {
                Some(state) if state.generation != pool_generation => {
                    *slot = None;
                }
                Some(state) => {
                    state.dirty = false;
                }
                None => {}
            }
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn discard_pending_pool_writes(&mut self) {
        self.discard_pending_pool_writes_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn discard_pending_pool_writes(&mut self) {
        self.discard_pending_pool_writes_inner();
    }

    fn discard_pending_pool_writes_inner(&mut self) {
        for slot in &mut self.native_pool_arrays {
            if slot.as_ref().is_some_and(|s| s.dirty) {
                *slot = None;
            }
        }
    }

    /// Snapshot the current lazy native pool-write dependency chain so a
    /// multi-lane commit loop can roll back a later failed lane's partial
    /// writes without discarding an earlier committed lane's pending KV writes.
    pub(crate) fn snapshot_pending_pool_writes(&self) -> PendingPoolWritesSnapshot {
        PendingPoolWritesSnapshot(self.native_pool_arrays.clone())
    }

    /// Restore a previously captured [`PendingPoolWritesSnapshot`] after a
    /// peer lane's abort/rollback cleared `native_pool_arrays`. Any restored
    /// entry whose arrays have already completed evaluation has its `dirty`
    /// flag cleared so it will not be re-submitted or spuriously discarded.
    pub(crate) fn restore_pending_pool_writes(&mut self, mut snapshot: PendingPoolWritesSnapshot) {
        let pool_generation = self.layer_kv_pool.generation();
        for slot in &mut snapshot.0 {
            match slot.as_mut() {
                Some(state) if state.generation != pool_generation => {
                    *slot = None;
                }
                Some(state)
                    if state.dirty
                        && [&state.key, &state.value, &state.k_scale, &state.v_scale]
                            .into_iter()
                            .chain(state.index.iter())
                            .chain(state.index_scale.iter())
                            .all(MxArray::is_available) =>
                {
                    state.dirty = false;
                }
                _ => {}
            }
        }
        self.native_pool_arrays = snapshot.0;
    }

    #[cfg(not(feature = "test-hooks"))]
    fn eval_pending_pool_write_for_layer(&mut self, layer_idx: u32) -> Result<(), String> {
        self.eval_pending_pool_write_for_layer_inner(layer_idx)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn eval_pending_pool_write_for_layer(&mut self, layer_idx: u32) -> Result<(), String> {
        self.eval_pending_pool_write_for_layer_inner(layer_idx)
    }

    fn eval_pending_pool_write_for_layer_inner(&mut self, layer_idx: u32) -> Result<(), String> {
        let idx = layer_idx as usize;
        let Some(Some(state)) = self.native_pool_arrays.get(idx) else {
            return Ok(());
        };
        if state.generation != self.layer_kv_pool.generation() {
            // Stale views (pool grew elsewhere): nothing useful to eval,
            // and evaling would write into the pre-grow buffers.
            if state.dirty {
                // The write was never evaluated: its tokens are NOT in any
                // buffer. Log the loss instead of dropping silently.
                tracing::warn!(
                    target: "mlx_core::paged_kv",
                    "paged KV pool grow discarded an unevaluated native write for layer \
                     {layer_idx}: the pool was grown while the write was still lazy, so its \
                     tokens were never copied into the new buffers"
                );
            }
            self.native_pool_arrays[idx] = None;
            return Ok(());
        }
        if !state.dirty {
            return Ok(());
        }
        let mut pending: Vec<MxArray> = Vec::with_capacity(
            4 + usize::from(state.index.is_some()) + usize::from(state.index_scale.is_some()),
        );
        for arr in [&state.key, &state.value, &state.k_scale, &state.v_scale]
            .into_iter()
            .chain(state.index.iter())
            .chain(state.index_scale.iter())
        {
            if !arr.is_available() {
                pending.push(arr.clone());
            }
        }
        if pending.is_empty() {
            if let Some(Some(state)) = self.native_pool_arrays.get_mut(idx) {
                state.dirty = false;
            }
            return Ok(());
        }
        let trace_enabled = inference_trace_enabled();
        let trace_start = trace_enabled.then(Instant::now);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv eval_pending_pool_write_for_layer_start layer={}",
                layer_idx
            ));
        }
        let refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays(&refs)
            .map_err(|e| format!("eval_pending_pool_write_for_layer: {e}"))?;
        if let Some(Some(state)) = self.native_pool_arrays.get_mut(idx) {
            state.dirty = false;
        }
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv eval_pending_pool_write_for_layer_done layer={} elapsed_ms={:.1}",
                layer_idx,
                trace_start.map(elapsed_ms).unwrap_or(0.0)
            ));
        }
        Ok(())
    }

    fn kv_dtype_raw(&self) -> Result<u8, String> {
        match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Float16 => Ok(0),
            mlx_paged_attn::metal::MetalDtype::BFloat16 => Ok(1),
            mlx_paged_attn::metal::MetalDtype::Int8 => Ok(3),
            mlx_paged_attn::metal::MetalDtype::Nvfp4 => Ok(4),
            other => Err(format!("{other:?} KV cache is unsupported")),
        }
    }

    /// The lazy pool arrays of `layer_idx`'s unevaluated native writes on the
    /// live pool, as eval roots; empty when it has none.
    pub fn pending_pool_write_arrays(&self, layer_idx: u32) -> Vec<MxArray> {
        let generation = self.layer_kv_pool.generation();
        match self.native_pool_arrays.get(layer_idx as usize) {
            Some(Some(state)) if state.dirty && state.generation == generation => {
                let mut arrays = vec![
                    state.key.clone(),
                    state.value.clone(),
                    state.k_scale.clone(),
                    state.v_scale.clone(),
                ];
                arrays.extend(state.index.clone());
                arrays.extend(state.index_scale.clone());
                arrays
            }
            _ => Vec::new(),
        }
    }

    /// Whether every pool array `layer_idx` holds is evaluated.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn pool_writes_evaluated(&self, layer_idx: u32) -> bool {
        let ready =
            |array: &MxArray| unsafe { mlx_sys::mlx_array_is_available(array.as_raw_ptr()) };
        match self.native_pool_arrays.get(layer_idx as usize) {
            Some(Some(state)) => {
                ready(&state.key)
                    && ready(&state.value)
                    && ready(&state.k_scale)
                    && ready(&state.v_scale)
                    && state.index.as_ref().is_none_or(ready)
                    && state.index_scale.as_ref().is_none_or(ready)
            }
            _ => true,
        }
    }

    /// Write a chunk of K/V tokens into the layer's paged GPU buffers by
    /// emitting the C++ `paged_kv_write` custom primitive and storing the
    /// returned pool arrays so later MLX paged-attention reads depend on the
    /// write in the same graph.
    ///
    /// `keys` / `values` must have shape `[num_tokens, num_kv_heads,
    /// head_size]` matching the pool's config. `first_logical_position`
    /// is the logical-token index in the active request where this chunk
    /// starts; it must equal `current_token_count - num_tokens`.
    pub fn update_keys_values_native(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        first_logical_position: u32,
    ) -> Result<(), String> {
        let Some(num_tokens) = self.native_write_tokens(layer_idx, keys, values)? else {
            return Ok(());
        };
        let current = self.request_tokens.len() as u32;
        let expected_first = current.checked_sub(num_tokens).ok_or_else(|| {
            format!(
                "update_keys_values_native: chunk has {num_tokens} tokens but only {current} \
                 have been recorded (call record_tokens first)"
            )
        })?;
        if first_logical_position != expected_first {
            return Err(format!(
                "update_keys_values_native: first_logical_position {first_logical_position} \
                 does not align with the recorded suffix (expected {expected_first} based on \
                 current_token_count {current} and chunk size {num_tokens}). The chunk must \
                 cover the most recently recorded tokens."
            ));
        }
        self.native_write(layer_idx, keys, values, first_logical_position, num_tokens)
    }

    /// [`Self::update_keys_values_native`] for a chunk anywhere inside the
    /// tokens recorded at or after `floor`: a layer-major prefill records
    /// every window of a prompt before any layer runs and writes window `w`
    /// of layer `L` at its own base. `floor` is the token count recorded
    /// before that prompt, so no write can reach the committed prefix.
    pub fn update_keys_values_native_recorded(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        first_logical_position: u32,
        floor: u32,
    ) -> Result<(), String> {
        let Some(num_tokens) = self.native_write_tokens(layer_idx, keys, values)? else {
            return Ok(());
        };
        let current = self.request_tokens.len() as u32;
        let end = first_logical_position.checked_add(num_tokens);
        if first_logical_position < floor || end.is_none_or(|end| end > current) {
            return Err(format!(
                "update_keys_values_native_recorded: chunk {first_logical_position}..+{num_tokens} \
                 lies outside the recorded range {floor}..{current}"
            ));
        }
        self.native_write(layer_idx, keys, values, first_logical_position, num_tokens)
    }

    /// The token count of a native K/V write, `None` for an empty chunk.
    fn native_write_tokens(
        &self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
    ) -> Result<Option<u32>, String> {
        if self.block_table.is_none() {
            return Err(
                "update_keys_values_native called before reset_for_new_request \
                 (no active request)"
                    .to_string(),
            );
        }

        let num_layers = self.layer_kv_pool.num_layers();
        if (layer_idx as usize) >= num_layers {
            return Err(format!(
                "update_keys_values_native: layer_idx {layer_idx} out of range \
                 (num_layers = {num_layers})"
            ));
        }

        let keys_meta = KvTensorMeta::from_array(keys, "keys")?;
        let values_meta = KvTensorMeta::from_array(values, "values")?;
        let info = validate_kv_input(
            &keys_meta,
            &values_meta,
            self.layer_kv_pool.config(),
            self.layer_kv_pool.cache_dtype(),
        )?;
        Ok((info.num_tokens > 0).then_some(info.num_tokens))
    }

    fn native_write(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        first_logical_position: u32,
        num_tokens: u32,
    ) -> Result<(), String> {
        require_paged_gpu_backend("update_keys_values_native")?;
        let trace_enabled = inference_trace_enabled();
        let inference_debug_enabled =
            tracing::enabled!(target: "mlx_core::inference", tracing::Level::DEBUG);
        let detail_enabled = trace_enabled || inference_debug_enabled;
        let write_trace_start = detail_enabled.then(Instant::now);
        let metadata_trace_start = detail_enabled.then(Instant::now);
        let (slot_mapping, first_slot, last_slot) =
            self.write_slot_mapping_array(first_logical_position, num_tokens)?;
        let metadata_ms = metadata_trace_start.map(elapsed_ms).unwrap_or(0.0);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv update_keys_values_native_start layer={} first_position={} num_tokens={} current_tokens={} blocks={} first_slot={} last_slot={} metadata_ms={:.1}",
                layer_idx,
                first_logical_position,
                num_tokens,
                self.request_tokens.len(),
                self.num_allocated_blocks(),
                first_slot,
                last_slot,
                metadata_ms
            ));
        }

        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let kv_dtype_raw = self.kv_dtype_raw()?;

        let ffi_trace_start = detail_enabled.then(Instant::now);
        let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        // The factory evaluates `max(slot_mapping)` when the mapping is not on
        // the host (mlx_paged_ops.cpp `paged_kv_write`).
        #[cfg(any(test, feature = "test-hooks"))]
        crate::array::host_waits::end(crate::array::host_waits::begin(
            "paged_kv_write slot-range eval",
            &[slot_mapping.as_raw_ptr()],
        ));
        let ok = unsafe {
            mlx_sys::mlx_paged_kv_write_forward(
                pool.key.as_raw_ptr(),
                pool.value.as_raw_ptr(),
                keys.as_raw_ptr(),
                values.as_raw_ptr(),
                slot_mapping.as_raw_ptr(),
                pool.k_scale.as_raw_ptr(),
                pool.v_scale.as_raw_ptr(),
                self.block_size as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                kv_dtype_raw,
                self.layer_kv_pool.layout().values_token_major,
                &mut out_k_pool,
                &mut out_v_pool,
                &mut out_k_scale,
                &mut out_v_scale,
            )
        };
        let outputs = [out_k_pool, out_v_pool, out_k_scale, out_v_scale];
        if !self.adopt_native_write(layer_idx, ok, outputs)? {
            if trace_enabled {
                write_inference_trace(format_args!(
                    "[MLX_TRACE] paged_kv update_keys_values_native_fallback layer={} first_position={} num_tokens={} ffi_ms={:.1}",
                    layer_idx,
                    first_logical_position,
                    num_tokens,
                    ffi_trace_start.map(elapsed_ms).unwrap_or(0.0)
                ));
            }
            return Err(format!(
                "update_keys_values_native: mlx_paged_kv_write_forward returned null \
                 (layer={layer_idx}, num_tokens={num_tokens})"
            ));
        }

        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv update_keys_values_native_done layer={} first_position={} num_tokens={} metadata_ms={:.1} ffi_ms={:.1} elapsed_ms={:.1}",
                layer_idx,
                first_logical_position,
                num_tokens,
                metadata_ms,
                ffi_trace_start.map(elapsed_ms).unwrap_or(0.0),
                write_trace_start.map(elapsed_ms).unwrap_or(0.0)
            ));
        }
        if inference_debug_enabled {
            tracing::debug!(
                target: "mlx_core::inference",
                event = "paged_kv_native_write_done",
                layer = layer_idx,
                first_position = first_logical_position,
                sequence_tokens = num_tokens,
                metadata_ms,
                ffi_ms = ffi_trace_start.map(elapsed_ms).unwrap_or(0.0),
                elapsed_ms = write_trace_start.map(elapsed_ms).unwrap_or(0.0),
                "paged KV native layer write completed"
            );
        }
        Ok(())
    }

    /// One graph-native K/V write for a uniform one-token decode batch.
    /// `rows[i]` owns `keys[i]` / `values[i]` and supplies that request's
    /// logical write position.
    pub fn update_keys_values_native_batched(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        rows: &[(SeqId, u32)],
    ) -> Result<(), String> {
        let rows = rows
            .iter()
            .map(|&(seq_id, first_logical_position)| PagedRaggedRow {
                seq_id,
                first_logical_position,
                query_len: 1,
            })
            .collect::<Vec<_>>();
        self.update_keys_values_native_ragged(layer_idx, keys, values, &rows)
    }

    /// One graph-native K/V write for packed ragged prefill/decode slices.
    /// Query tokens are laid out as the concatenation of `rows`, in order.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn update_keys_values_native_ragged(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        rows: &[PagedRaggedRow],
    ) -> Result<(), String> {
        self.update_keys_values_native_ragged_inner(layer_idx, keys, values, rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn update_keys_values_native_ragged(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        rows: &[PagedRaggedRow],
    ) -> Result<(), String> {
        self.update_keys_values_native_ragged_inner(layer_idx, keys, values, rows)
    }

    fn update_keys_values_native_ragged_inner(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        rows: &[PagedRaggedRow],
    ) -> Result<(), String> {
        if rows.is_empty() {
            return Err("update_keys_values_native_ragged requires at least one row".to_string());
        }
        if layer_idx as usize >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "update_keys_values_native_ragged: layer_idx {layer_idx} out of range (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        let total_queries = rows.iter().try_fold(0u32, |total, row| {
            if row.query_len == 0 {
                return Err(format!(
                    "update_keys_values_native_ragged: sequence {} has an empty query slice",
                    row.seq_id
                ));
            }
            total
                .checked_add(row.query_len)
                .ok_or_else(|| "update_keys_values_native_ragged query count overflow".to_string())
        })?;
        let keys_meta = KvTensorMeta::from_array(keys, "keys")?;
        let values_meta = KvTensorMeta::from_array(values, "values")?;
        let info = validate_kv_input(
            &keys_meta,
            &values_meta,
            self.layer_kv_pool.config(),
            self.layer_kv_pool.cache_dtype(),
        )?;
        if info.num_tokens != total_queries {
            return Err(format!(
                "update_keys_values_native_ragged: keys/values contain {} query rows but metadata names {total_queries}",
                info.num_tokens
            ));
        }

        // Reusing metadata wins for ordinary one-token batches. Multi-token
        // Muse verification regressed in paired runs, so keep its established
        // preparation and command-buffer resource pattern until traced.
        let slot_mapping = if rows.iter().all(|row| row.query_len == 1) {
            self.ensure_ragged_inputs(rows)?;
            let cache = self
                .meta
                .ragged_inputs_cache
                .as_ref()
                .ok_or_else(|| "ragged_inputs_cache was just populated".to_string())?;
            if let Some(slot) = cache.aliased_slot {
                return Err(format!(
                    "ragged KV write aliases physical slot {slot} across query rows"
                ));
            }
            cache.slot_mapping.clone()
        } else {
            let mut seen = HashSet::with_capacity(rows.len());
            let mut slots = Vec::with_capacity(total_queries as usize);
            for row in rows {
                if !seen.insert(row.seq_id) {
                    return Err(format!(
                        "update_keys_values_native_ragged received duplicate sequence {}",
                        row.seq_id
                    ));
                }
                if self.active_seq != Some(row.seq_id) && !self.requests.contains_key(&row.seq_id) {
                    return Err(format!(
                        "update_keys_values_native_ragged: unknown sequence {}",
                        row.seq_id
                    ));
                }
                self.activate_request(row.seq_id)?;
                let current = self.request_tokens.len() as u32;
                let expected_first = current.checked_sub(row.query_len).ok_or_else(|| {
                    format!(
                        "update_keys_values_native_ragged: sequence {} recorded {current} tokens for query length {}",
                        row.seq_id, row.query_len
                    )
                })?;
                if row.first_logical_position != expected_first {
                    return Err(format!(
                        "update_keys_values_native_ragged: sequence {} position {} does not align with its recorded suffix (expected {expected_first}, current_token_count {current}, query_len {})",
                        row.seq_id, row.first_logical_position, row.query_len
                    ));
                }
                slots.extend(self.build_slot_mapping(row.first_logical_position, row.query_len)?);
            }
            let slot_mapping =
                MxArray::from_int64(&slots, &[i64::from(total_queries)]).map_err(|error| {
                    format!("update_keys_values_native_ragged slot_mapping: {error}")
                })?;
            MxArray::eval_arrays(&[&slot_mapping]).map_err(|error| {
                format!("update_keys_values_native_ragged slot_mapping eval: {error}")
            })?;

            slot_mapping
        };

        require_paged_gpu_backend("update_keys_values_native_ragged")?;
        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_paged_kv_write_forward(
                pool.key.as_raw_ptr(),
                pool.value.as_raw_ptr(),
                keys.as_raw_ptr(),
                values.as_raw_ptr(),
                slot_mapping.as_raw_ptr(),
                pool.k_scale.as_raw_ptr(),
                pool.v_scale.as_raw_ptr(),
                self.block_size as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                self.kv_dtype_raw()?,
                self.layer_kv_pool.layout().values_token_major,
                &mut out_k_pool,
                &mut out_v_pool,
                &mut out_k_scale,
                &mut out_v_scale,
            )
        };
        let outputs = [out_k_pool, out_v_pool, out_k_scale, out_v_scale];
        if !self.adopt_native_write(layer_idx, ok, outputs)? {
            return Err(format!(
                "update_keys_values_native_ragged: mlx_paged_kv_write_forward returned null (layer={layer_idx}, queries={total_queries})"
            ));
        }
        Ok(())
    }

    /// Prebuild and materialize the `int64` slot mapping for a multi-row ragged verify wave
    /// ONCE per KV cache group (before entering the layer loop) so every layer in the group
    /// writes via [`Self::update_keys_values_native_with_slot_mapping`] with zero mid-wave
    /// `eval_arrays` command-buffer stalls.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn build_ragged_slot_mapping(
        &mut self,
        rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, u32), String> {
        self.build_ragged_slot_mapping_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn build_ragged_slot_mapping(
        &mut self,
        rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, u32), String> {
        self.build_ragged_slot_mapping_inner(rows)
    }

    fn build_ragged_slot_mapping_inner(
        &mut self,
        rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, u32), String> {
        if rows.is_empty() {
            return Err("build_ragged_slot_mapping requires at least one row".to_string());
        }
        let total_queries = rows.iter().try_fold(0u32, |total, row| {
            if row.query_len == 0 {
                return Err(format!(
                    "build_ragged_slot_mapping: sequence {} has an empty query slice",
                    row.seq_id
                ));
            }
            total
                .checked_add(row.query_len)
                .ok_or_else(|| "build_ragged_slot_mapping query count overflow".to_string())
        })?;
        let mut seen = HashSet::with_capacity(rows.len());
        let mut slots = Vec::with_capacity(total_queries as usize);
        for row in rows {
            if !seen.insert(row.seq_id) {
                return Err(format!(
                    "build_ragged_slot_mapping received duplicate sequence {}",
                    row.seq_id
                ));
            }
            if self.active_seq != Some(row.seq_id) && !self.requests.contains_key(&row.seq_id) {
                return Err(format!(
                    "build_ragged_slot_mapping: unknown sequence {}",
                    row.seq_id
                ));
            }
            self.activate_request(row.seq_id)?;
            let current = self.request_tokens.len() as u32;
            let expected_first = current.checked_sub(row.query_len).ok_or_else(|| {
                format!(
                    "build_ragged_slot_mapping: sequence {} recorded {current} tokens for query length {}",
                    row.seq_id, row.query_len
                )
            })?;
            if row.first_logical_position != expected_first {
                return Err(format!(
                    "build_ragged_slot_mapping: sequence {} position {} does not align with its recorded suffix (expected {expected_first}, current_token_count {current}, query_len {})",
                    row.seq_id, row.first_logical_position, row.query_len
                ));
            }
            slots.extend(self.build_slot_mapping(row.first_logical_position, row.query_len)?);
        }
        // `MxArray::from_int64` copies host data directly into an already-available
        // MLX array (`is_available() == true`), so no command-buffer sync is needed.
        let slot_mapping = MxArray::from_int64(&slots, &[i64::from(total_queries)])
            .map_err(|error| format!("build_ragged_slot_mapping array: {error}"))?;
        Ok((slot_mapping, total_queries))
    }

    /// Graph-native K/V write using a prebuilt `slot_mapping` from
    /// [`Self::build_ragged_slot_mapping`] (zero per-layer `eval_arrays` syncs).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn update_keys_values_native_with_slot_mapping(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        slot_mapping: &MxArray,
        total_queries: u32,
    ) -> Result<(), String> {
        self.update_keys_values_native_with_slot_mapping_inner(
            layer_idx,
            keys,
            values,
            slot_mapping,
            total_queries,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn update_keys_values_native_with_slot_mapping(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        slot_mapping: &MxArray,
        total_queries: u32,
    ) -> Result<(), String> {
        self.update_keys_values_native_with_slot_mapping_inner(
            layer_idx,
            keys,
            values,
            slot_mapping,
            total_queries,
        )
    }

    fn update_keys_values_native_with_slot_mapping_inner(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        slot_mapping: &MxArray,
        total_queries: u32,
    ) -> Result<(), String> {
        if layer_idx as usize >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "update_keys_values_native_with_slot_mapping: layer_idx {layer_idx} out of range (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        let keys_meta = KvTensorMeta::from_array(keys, "keys")?;
        let values_meta = KvTensorMeta::from_array(values, "values")?;
        let info = validate_kv_input(
            &keys_meta,
            &values_meta,
            self.layer_kv_pool.config(),
            self.layer_kv_pool.cache_dtype(),
        )?;
        if info.num_tokens != total_queries {
            return Err(format!(
                "update_keys_values_native_with_slot_mapping: keys/values contain {} query rows but slot_mapping names {total_queries}",
                info.num_tokens
            ));
        }
        require_paged_gpu_backend("update_keys_values_native_with_slot_mapping")?;
        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_paged_kv_write_forward(
                pool.key.as_raw_ptr(),
                pool.value.as_raw_ptr(),
                keys.as_raw_ptr(),
                values.as_raw_ptr(),
                slot_mapping.as_raw_ptr(),
                pool.k_scale.as_raw_ptr(),
                pool.v_scale.as_raw_ptr(),
                self.block_size as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                self.kv_dtype_raw()?,
                self.layer_kv_pool.layout().values_token_major,
                &mut out_k_pool,
                &mut out_v_pool,
                &mut out_k_scale,
                &mut out_v_scale,
            )
        };
        let outputs = [out_k_pool, out_v_pool, out_k_scale, out_v_scale];
        if !self.adopt_native_write(layer_idx, ok, outputs)? {
            return Err(format!(
                "update_keys_values_native_with_slot_mapping: mlx_paged_kv_write_forward returned null (layer={layer_idx}, queries={total_queries})"
            ));
        }
        Ok(())
    }

    /// Prebuild and validate the `int64` write slot mapping for a single-sequence wave
    /// (`first_pos..first_pos + num_tokens` within `floor..current`) ONCE per KV group.
    pub(crate) fn build_single_write_slot_mapping(
        &mut self,
        seq_id: SeqId,
        first_logical_position: u32,
        num_tokens: u32,
        floor: u32,
    ) -> Result<(MxArray, u32), String> {
        self.activate_request(seq_id)?;
        if self.block_table.is_none() {
            return Err(
                "build_single_write_slot_mapping called without an active request".to_string(),
            );
        }
        let current = self.request_tokens.len() as u32;
        let end = first_logical_position.checked_add(num_tokens);
        if first_logical_position < floor || end.is_none_or(|e| e > current) {
            return Err(format!(
                "build_single_write_slot_mapping: chunk {first_logical_position}..+{num_tokens} \
                 lies outside recorded range {floor}..{current}"
            ));
        }
        let (slot_mapping, _, _) =
            self.write_slot_mapping_array(first_logical_position, num_tokens)?;
        Ok((slot_mapping, num_tokens))
    }

    /// Prebuild and validate the `int64` write slot mapping for a uniform 1-token batched decode
    /// wave ONCE per KV group (reuses `ragged_inputs_cache`).
    pub(crate) fn build_batched_decode_slot_mapping(
        &mut self,
        planned_rows: &[(SeqId, u32)],
    ) -> Result<(MxArray, u32), String> {
        if planned_rows.is_empty() {
            return Err("build_batched_decode_slot_mapping requires at least one row".to_string());
        }
        let rows: Vec<PagedRaggedRow> = planned_rows
            .iter()
            .map(|&(seq_id, first_logical_position)| PagedRaggedRow {
                seq_id,
                first_logical_position,
                query_len: 1,
            })
            .collect();
        self.ensure_ragged_inputs(&rows)?;
        let cache = self
            .meta
            .ragged_inputs_cache
            .as_ref()
            .ok_or_else(|| "ragged_inputs_cache was just populated".to_string())?;
        if let Some(slot) = cache.aliased_slot {
            return Err(format!(
                "batched decode KV write aliases physical slot {slot} across query rows"
            ));
        }
        Ok((cache.slot_mapping.clone(), rows.len() as u32))
    }

    /// Return the current dependency-carrying pool arrays and layout mode for a fused native KV
    /// write on `layer_idx`: `(k_pool, v_pool, k_scale, v_scale, kv_mode)` where
    /// `kv_mode`: `0` = INT8-KTM, `1` = BF16 vLLM (x=8), `2` = BF16 values_token_major,
    /// `3` = INT8 vLLM (x=16), `5` = NVFP4 values_token_major.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn native_fused_write_pool_arrays(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        self.native_fused_write_pool_arrays_inner(layer_idx)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn native_fused_write_pool_arrays(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        self.native_fused_write_pool_arrays_inner(layer_idx)
    }

    fn native_fused_write_pool_arrays_inner(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let kv_mode = match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Int8 => {
                let layout = self.layer_kv_pool.layout();
                if layout.values_token_major {
                    return Err(
                        "native_fused_write_pool_arrays: INT8 VT layout is not supported"
                            .to_string(),
                    );
                } else if layout.keys_token_major {
                    0u32
                } else {
                    3u32
                }
            }
            mlx_paged_attn::metal::MetalDtype::BFloat16 => {
                if self.layer_kv_pool.layout().values_token_major {
                    2u32
                } else {
                    1u32
                }
            }
            mlx_paged_attn::metal::MetalDtype::Nvfp4 => {
                if !self.layer_kv_pool.layout().values_token_major {
                    return Err(
                        "native_fused_write_pool_arrays: NVFP4 pool requires VT layout".to_string(),
                    );
                }
                5u32
            }
            other => {
                return Err(format!(
                    "native_fused_write_pool_arrays: unsupported cache dtype {other:?}"
                ));
            }
        };
        Ok((pool.key, pool.value, pool.k_scale, pool.v_scale, kv_mode))
    }

    /// Return the current dependency-carrying pool arrays and CUDA fused write layout mode for
    /// `layer_idx`: `(k_pool, v_pool, k_scale, v_scale, kv_mode)` where:
    /// - `0`: INT8 KTM (`K [nb, Hkv, bs, D]`, `V [nb, Hkv, D, bs]`)
    /// - `1`: BF16 vLLM (`K [nb, Hkv, D/8, bs, 8]`, `V [nb, Hkv, D, bs]`)
    /// - `2`: BF16 VT (`K/V [nb, Hkv, bs, D]`)
    /// - `3`: INT8 vLLM (`K [nb, Hkv, D/16, bs, 16]`, `V [nb, Hkv, D, bs]`)
    /// - `4`: INT8 VT (`K/V [nb, Hkv, bs, D]`)
    /// - `5`: NVFP4 VT (`K/V [nb, Hkv, bs, D/2] u8`, `K/V scales [nb, Hkv, bs, D/16] u8`)
    #[cfg(not(target_os = "macos"))]
    pub(crate) fn native_cuda_fused_write_pool_arrays(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let layout = self.layer_kv_pool.layout();
        let kv_mode = match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Int8 => {
                if layout.values_token_major {
                    4u32
                } else if layout.keys_token_major {
                    0u32
                } else {
                    3u32
                }
            }
            mlx_paged_attn::metal::MetalDtype::BFloat16 => {
                if layout.values_token_major {
                    2u32
                } else {
                    1u32
                }
            }
            mlx_paged_attn::metal::MetalDtype::Nvfp4 => {
                if !layout.values_token_major {
                    return Err(
                        "native_cuda_fused_write_pool_arrays: NVFP4 pool requires VT layout"
                            .to_string(),
                    );
                }
                5u32
            }
            other => {
                return Err(format!(
                    "native_cuda_fused_write_pool_arrays: unsupported cache dtype {other:?}"
                ));
            }
        };
        Ok((pool.key, pool.value, pool.k_scale, pool.v_scale, kv_mode))
    }

    /// Return the current dependency-carrying pool arrays and layout mode for
    /// speculative tree path compaction (`compact_kv_path_for`) on `layer_idx`:
    /// `(k_pool, v_pool, k_scale, v_scale, kv_mode)` where:
    /// - `0`: INT8 KTM (`K [nb, Hkv, bs, D]`, `V [nb, Hkv, D, bs]`)
    /// - `1`: BF16 vLLM (`K [nb, Hkv, D/8, bs, 8]`, `V [nb, Hkv, D, bs]`)
    /// - `2`: BF16 VT (`K/V [nb, Hkv, bs, D]`)
    /// - `3`: INT8 vLLM (`K [nb, Hkv, D/16, bs, 16]`, `V [nb, Hkv, D, bs]`)
    /// - `4`: INT8 VT (`K/V [nb, Hkv, bs, D]`, `qwen4_exp` INT8 layout)
    /// - `5`: NVFP4 VT (`K/V [nb, Hkv, bs, D/2] u8`, `K/V scales [nb, Hkv, bs, D/16] u8`)
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn native_path_commit_pool_arrays(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        self.native_path_commit_pool_arrays_inner(layer_idx)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn native_path_commit_pool_arrays(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        self.native_path_commit_pool_arrays_inner(layer_idx)
    }

    fn native_path_commit_pool_arrays_inner(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let layout = self.layer_kv_pool.layout();
        let kv_mode = match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Int8 => {
                if layout.values_token_major {
                    4u32
                } else if layout.keys_token_major {
                    0u32
                } else {
                    3u32
                }
            }
            mlx_paged_attn::metal::MetalDtype::BFloat16 => {
                if layout.values_token_major {
                    2u32
                } else {
                    1u32
                }
            }
            mlx_paged_attn::metal::MetalDtype::Nvfp4 => {
                if !layout.values_token_major {
                    return Err(
                        "native_path_commit_pool_arrays: NVFP4 pool requires VT layout".to_string(),
                    );
                }
                5u32
            }
            other => {
                return Err(format!(
                    "native_path_commit_pool_arrays: unsupported cache dtype {other:?}"
                ));
            }
        };
        Ok((pool.key, pool.value, pool.k_scale, pool.v_scale, kv_mode))
    }

    /// Adopt the four dependency-carrying pool arrays produced by a fused native KV write kernel.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_native_fused_write(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
        k_scale: MxArray,
        v_scale: MxArray,
    ) -> Result<(), String> {
        self.commit_native_fused_write_inner(layer_idx, k_pool, v_pool, k_scale, v_scale)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_native_fused_write(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
        k_scale: MxArray,
        v_scale: MxArray,
    ) -> Result<(), String> {
        self.commit_native_fused_write_inner(layer_idx, k_pool, v_pool, k_scale, v_scale)
    }

    fn commit_native_fused_write_inner(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
        k_scale: MxArray,
        v_scale: MxArray,
    ) -> Result<(), String> {
        let (k_scale, v_scale) = if !self.layer_kv_pool.cache_dtype().has_scales() {
            (
                self.unit_kv_scale_array.clone(),
                self.unit_kv_scale_array.clone(),
            )
        } else {
            (k_scale, v_scale)
        };
        self.replace_native_pool_arrays(
            layer_idx,
            PoolLayerArrays {
                key: k_pool,
                value: v_pool,
                k_scale,
                v_scale,
            },
        )
    }

    /// Adopt dependency-carrying K/V plane arrays for unscaled (FP16/BF16) pools
    /// updated in-place by a fused native KV write kernel.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_native_fused_kv_planes(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
    ) -> Result<(), String> {
        self.commit_native_fused_kv_planes_inner(layer_idx, k_pool, v_pool)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_native_fused_kv_planes(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
    ) -> Result<(), String> {
        self.commit_native_fused_kv_planes_inner(layer_idx, k_pool, v_pool)
    }

    fn commit_native_fused_kv_planes_inner(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
    ) -> Result<(), String> {
        if self.layer_kv_pool.cache_dtype().has_scales() {
            return Err("commit_native_fused_kv_planes requires an unscaled KV pool".to_string());
        }
        let unit = self.unit_kv_scale_array.clone();
        self.commit_native_fused_write(layer_idx, k_pool, v_pool, unit.clone(), unit)
    }

    /// Adopt the dependency-carrying index-plane array produced by a fused native
    /// index write kernel (such as `block_indexer_k_pool_store`) so subsequent
    /// readers observe the MLX dataflow edge and [`Self::eval_pending_pool_writes`]
    /// (including [`Self::try_grow_pool`]) drains it before reallocating pool buffers.
    pub fn commit_native_index_write(
        &mut self,
        layer_idx: u32,
        written_index: MxArray,
    ) -> Result<(), String> {
        self.commit_native_index_write_with_scale(layer_idx, written_index, None)
    }

    /// Adopt the dependency-carrying index-plane array (and required UE8M0
    /// index scale plane array for `Fp8E4M3Ue8m0` index pools) produced by a
    /// fused native index write kernel.
    pub fn commit_native_index_write_with_scale(
        &mut self,
        layer_idx: u32,
        written_index: MxArray,
        written_index_scale: Option<MxArray>,
    ) -> Result<(), String> {
        let layout = self.layer_kv_pool.layout();
        if layout.index_rows == 0 {
            return Err("the pool has no index plane".to_string());
        }
        let has_index_scale =
            self.layer_kv_pool.index_dtype() == mlx_paged_attn::metal::MetalDtype::Fp8E4M3Ue8m0;
        if written_index_scale.is_some() && !has_index_scale {
            return Err("the pool has no index scale plane".to_string());
        }
        if has_index_scale {
            let scale = written_index_scale.as_ref().ok_or_else(|| {
                "commit_native_index_write_with_scale requires an index scale array for Fp8E4M3Ue8m0 index pools"
                    .to_string()
            })?;
            let dtype = scale.dtype().map_err(|e| e.to_string())?;
            if dtype != DType::Uint8 {
                return Err(format!(
                    "commit_native_index_write_with_scale: expected Uint8 index scale array, got {dtype:?}"
                ));
            }
            let expected_shape = [
                self.layer_kv_pool.num_blocks() as i64,
                i64::from(layout.index_rows),
                i64::from(layout.index_dimension / 128),
            ];
            let got_shape = scale.shape().map_err(|e| e.to_string())?;
            if got_shape.as_ref() != expected_shape.as_slice() {
                return Err(format!(
                    "commit_native_index_write_with_scale: index scale shape {:?} does not match pool {:?}",
                    got_shape.as_ref(),
                    expected_shape
                ));
            }
        }
        self.native_pool_arrays_for_layer(layer_idx)?;
        let idx = layer_idx as usize;
        let state = self.native_pool_arrays[idx]
            .as_mut()
            .ok_or_else(|| "native pool arrays initialized above".to_string())?;
        state.index = Some(written_index);
        if let Some(scale) = written_index_scale {
            state.index_scale = Some(scale);
        }
        state.dirty = true;
        Ok(())
    }

    /// Compact accepted speculative tree KV slots in-place across all layers of this KV group:
    /// copies `[anchor + accepted_rows[d]] -> [anchor + d]` in ascending `d` order (skipping
    /// positions where `accepted_rows[d] == d`, so contiguous prefixes perform zero GPU work).
    ///
    /// Must be called BEFORE `commit_cycle` / `rollback_last_tokens` shrinks the sequence cursor.
    pub fn compact_kv_path_for(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        accepted_rows: &[usize],
    ) -> Result<(), String> {
        for (d, &row) in accepted_rows.iter().enumerate() {
            if d > 0 && row <= accepted_rows[d - 1] {
                return Err(format!(
                    "compact_kv_path_for: accepted_rows must be strictly increasing (got {} then {row})",
                    accepted_rows[d - 1]
                ));
            }
        }
        if accepted_rows.iter().enumerate().all(|(d, &row)| row == d) {
            return Ok(());
        }
        self.activate_request(seq_id)?;
        let table = self
            .block_table
            .as_ref()
            .ok_or_else(|| format!("compact_kv_path_for: missing block table for seq {seq_id}"))?;
        let recorded = table.num_tokens();
        let mut src_slots: Vec<i64> = Vec::new();
        let mut dst_slots: Vec<i64> = Vec::new();
        for (d, &row) in accepted_rows.iter().enumerate() {
            if row == d {
                continue;
            }
            let row_u32 = u32::try_from(row)
                .map_err(|_| format!("compact_kv_path_for: row {row} exceeds u32"))?;
            let d_u32 = u32::try_from(d)
                .map_err(|_| format!("compact_kv_path_for: depth {d} exceeds u32"))?;
            let src_pos = anchor
                .checked_add(row_u32)
                .ok_or_else(|| "compact_kv_path_for: src_pos overflow".to_string())?;
            let dst_pos = anchor
                .checked_add(d_u32)
                .ok_or_else(|| "compact_kv_path_for: dst_pos overflow".to_string())?;
            if src_pos >= recorded || dst_pos >= recorded {
                return Err(format!(
                    "compact_kv_path_for: positions ({src_pos} -> {dst_pos}) exceed recorded tokens {recorded}"
                ));
            }
            let src_slot = table.absolute_slot_index(src_pos).ok_or_else(|| {
                format!("compact_kv_path_for: missing physical slot for src_pos {src_pos}")
            })?;
            let dst_slot = table.absolute_slot_index(dst_pos).ok_or_else(|| {
                format!("compact_kv_path_for: missing physical slot for dst_pos {dst_pos}")
            })?;
            src_slots.push(src_slot);
            dst_slots.push(dst_slot);
        }
        if src_slots.is_empty() {
            return Ok(());
        }
        require_paged_gpu_backend("compact_kv_path_for")?;
        let n_copies = src_slots.len() as i64;
        let src_arr = MxArray::from_int64(&src_slots, &[n_copies])
            .map_err(|e| format!("compact_kv_path_for src_slots: {e}"))?;
        let dst_arr = MxArray::from_int64(&dst_slots, &[n_copies])
            .map_err(|e| format!("compact_kv_path_for dst_slots: {e}"))?;
        let num_layers = self.layer_kv_pool.num_layers();
        let num_kv_heads = self.layer_kv_pool.config().num_kv_heads;
        let head_size = self.layer_kv_pool.config().head_size;
        let block_size = self.block_size;
        let batched_kv_mode_ok = matches!(
            self.layer_kv_pool.cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::BFloat16 | mlx_paged_attn::metal::MetalDtype::Int8
        );
        if num_layers > 1
            && batched_kv_mode_ok
            && (crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
        {
            return self.compact_kv_path_batched(
                &src_arr,
                &dst_arr,
                num_layers,
                num_kv_heads,
                head_size,
                block_size,
            );
        }
        self.compact_kv_path_single_layer(
            &src_arr,
            &dst_arr,
            num_layers,
            num_kv_heads,
            head_size,
            block_size,
        )
    }

    /// Compact accepted speculative tree KV slots in-place across multiple
    /// sequences in a single batched dispatch per pool (`lanes` holds
    /// `(seq_id, anchor, accepted_rows)`).
    ///
    /// Validates ALL lanes up front (strictly increasing `accepted_rows`, no
    /// duplicate `seq_id`, valid block/slot bounds) before mutating anything.
    /// Physical blocks are disjoint per `seq_id` and intra-lane ascending `d`
    /// copy order is preserved identically, so concatenating all `(src, dst)`
    /// pairs across lanes into ONE `compact_kv_path_batched` call is
    /// bit-identical to per-lane `compact_kv_path_for` calls while cutting
    /// launch count from `L` to `1` per pool.
    pub fn compact_kv_paths_batch(
        &mut self,
        lanes: &[(SeqId, u32, &[usize])],
    ) -> Result<(), String> {
        if lanes.is_empty() {
            return Ok(());
        }
        let mut seen_seqs: std::collections::HashSet<SeqId> =
            std::collections::HashSet::with_capacity(lanes.len());
        let mut src_slots: Vec<i64> = Vec::new();
        let mut dst_slots: Vec<i64> = Vec::new();
        for &(seq_id, anchor, accepted_rows) in lanes {
            if !seen_seqs.insert(seq_id) {
                return Err(format!("compact_kv_paths_batch: duplicate seq_id {seq_id}"));
            }
            for (d, &row) in accepted_rows.iter().enumerate() {
                if d > 0 && row <= accepted_rows[d - 1] {
                    return Err(format!(
                        "compact_kv_paths_batch: accepted_rows for seq {seq_id} must be \
                         strictly increasing (got {} then {row})",
                        accepted_rows[d - 1]
                    ));
                }
            }
            if accepted_rows.iter().enumerate().all(|(d, &row)| row == d) {
                continue;
            }
            let table = self.block_table_for(seq_id).ok_or_else(|| {
                format!("compact_kv_paths_batch: missing block table for seq {seq_id}")
            })?;
            let recorded = table.num_tokens();
            for (d, &row) in accepted_rows.iter().enumerate() {
                if row == d {
                    continue;
                }
                let row_u32 = u32::try_from(row).map_err(|_| {
                    format!("compact_kv_paths_batch: row {row} exceeds u32 for seq {seq_id}")
                })?;
                let d_u32 = u32::try_from(d).map_err(|_| {
                    format!("compact_kv_paths_batch: depth {d} exceeds u32 for seq {seq_id}")
                })?;
                let src_pos = anchor.checked_add(row_u32).ok_or_else(|| {
                    format!("compact_kv_paths_batch: src_pos overflow for seq {seq_id}")
                })?;
                let dst_pos = anchor.checked_add(d_u32).ok_or_else(|| {
                    format!("compact_kv_paths_batch: dst_pos overflow for seq {seq_id}")
                })?;
                if src_pos >= recorded || dst_pos >= recorded {
                    return Err(format!(
                        "compact_kv_paths_batch: seq {seq_id} positions ({src_pos} -> {dst_pos}) \
                         exceed recorded tokens {recorded}"
                    ));
                }
                let src_slot = table.absolute_slot_index(src_pos).ok_or_else(|| {
                    format!(
                        "compact_kv_paths_batch: seq {seq_id} missing physical slot for \
                         src_pos {src_pos}"
                    )
                })?;
                let dst_slot = table.absolute_slot_index(dst_pos).ok_or_else(|| {
                    format!(
                        "compact_kv_paths_batch: seq {seq_id} missing physical slot for \
                         dst_pos {dst_pos}"
                    )
                })?;
                src_slots.push(src_slot);
                dst_slots.push(dst_slot);
            }
        }
        if src_slots.is_empty() {
            return Ok(());
        }
        if !crate::accelerator::cuda_ops_available() || lanes.len() == 1 {
            for &(seq_id, anchor, accepted_rows) in lanes {
                self.compact_kv_path_for(seq_id, anchor, accepted_rows)?;
            }
            return Ok(());
        }
        require_paged_gpu_backend("compact_kv_paths_batch")?;
        let n_copies = src_slots.len() as i64;
        let src_arr = MxArray::from_int64(&src_slots, &[n_copies])
            .map_err(|e| format!("compact_kv_paths_batch src_slots: {e}"))?;
        let dst_arr = MxArray::from_int64(&dst_slots, &[n_copies])
            .map_err(|e| format!("compact_kv_paths_batch dst_slots: {e}"))?;
        let num_layers = self.layer_kv_pool.num_layers();
        let num_kv_heads = self.layer_kv_pool.config().num_kv_heads;
        let head_size = self.layer_kv_pool.config().head_size;
        let block_size = self.block_size;
        let batched_kv_mode_ok = matches!(
            self.layer_kv_pool.cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::BFloat16 | mlx_paged_attn::metal::MetalDtype::Int8
        );
        if num_layers > 1 && batched_kv_mode_ok {
            return self.compact_kv_path_batched(
                &src_arr,
                &dst_arr,
                num_layers,
                num_kv_heads,
                head_size,
                block_size,
            );
        }
        self.compact_kv_path_single_layer(
            &src_arr,
            &dst_arr,
            num_layers,
            num_kv_heads,
            head_size,
            block_size,
        )
    }

    fn compact_kv_path_batched(
        &mut self,
        src_arr: &MxArray,
        dst_arr: &MxArray,
        num_layers: usize,
        num_kv_heads: u32,
        head_size: u32,
        block_size: u32,
    ) -> Result<(), String> {
        const MAX_BATCH_LAYERS: usize = 512;
        let mut l0 = 0usize;
        while l0 < num_layers {
            let chunk = (num_layers - l0).min(MAX_BATCH_LAYERS);
            let mut k_pools = Vec::with_capacity(chunk);
            let mut v_pools = Vec::with_capacity(chunk);
            let mut k_scales = Vec::with_capacity(chunk);
            let mut v_scales = Vec::with_capacity(chunk);
            let mut kv_mode = 0u32;
            for offset in 0..chunk {
                let layer_idx = (l0 + offset) as u32;
                let (kp, vp, ks, vs, mode) = self.native_path_commit_pool_arrays(layer_idx)?;
                if offset == 0 {
                    kv_mode = mode;
                } else if mode != kv_mode {
                    return Err(format!(
                        "compact_kv_path_for: mismatched kv_mode {mode} != {kv_mode} at layer {layer_idx}"
                    ));
                }
                k_pools.push(kp);
                v_pools.push(vp);
                k_scales.push(ks);
                v_scales.push(vs);
            }
            let has_scales = matches!(kv_mode, 0 | 3 | 4);
            let k_in: Vec<*mut mlx_sys::mlx_array> =
                k_pools.iter().map(MxArray::as_raw_ptr).collect();
            let v_in: Vec<*mut mlx_sys::mlx_array> =
                v_pools.iter().map(MxArray::as_raw_ptr).collect();
            let ks_in: Vec<*mut mlx_sys::mlx_array> = if has_scales {
                k_scales.iter().map(MxArray::as_raw_ptr).collect()
            } else {
                Vec::new()
            };
            let vs_in: Vec<*mut mlx_sys::mlx_array> = if has_scales {
                v_scales.iter().map(MxArray::as_raw_ptr).collect()
            } else {
                Vec::new()
            };
            let mut k_out = vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk];
            let mut v_out = vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk];
            let mut ks_out = if has_scales {
                vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk]
            } else {
                Vec::new()
            };
            let mut vs_out = if has_scales {
                vec![std::ptr::null_mut::<mlx_sys::mlx_array>(); chunk]
            } else {
                Vec::new()
            };
            // SAFETY: all input MxArray vectors and output pointer buffers remain
            // live for the full duration of the FFI call.
            let ok = unsafe {
                mlx_sys::mlx_inkling2_paged_kv_path_commit_batch(
                    k_in.as_ptr(),
                    v_in.as_ptr(),
                    if has_scales {
                        ks_in.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if has_scales {
                        vs_in.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    chunk,
                    src_arr.as_raw_ptr(),
                    dst_arr.as_raw_ptr(),
                    num_kv_heads,
                    head_size,
                    block_size,
                    kv_mode,
                    k_out.as_mut_ptr(),
                    v_out.as_mut_ptr(),
                    if has_scales {
                        ks_out.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                    if has_scales {
                        vs_out.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                )
            };
            // Wrap EVERY non-null returned handle unconditionally first so an
            // early error cannot leak any remaining raw `mlx_array*` handles.
            let mut wrapped_k: Vec<Result<MxArray, String>> = Vec::with_capacity(chunk);
            let mut wrapped_v: Vec<Result<MxArray, String>> = Vec::with_capacity(chunk);
            let mut wrapped_ks: Vec<Result<MxArray, String>> =
                Vec::with_capacity(if has_scales { chunk } else { 0 });
            let mut wrapped_vs: Vec<Result<MxArray, String>> =
                Vec::with_capacity(if has_scales { chunk } else { 0 });
            for i in 0..chunk {
                wrapped_k.push(
                    MxArray::from_handle(k_out[i], "compact_kv_path_batch.k_pool")
                        .map_err(|e| format!("compact_kv_path_for k_pool: {e}")),
                );
                wrapped_v.push(
                    MxArray::from_handle(v_out[i], "compact_kv_path_batch.v_pool")
                        .map_err(|e| format!("compact_kv_path_for v_pool: {e}")),
                );
                if has_scales {
                    wrapped_ks.push(
                        MxArray::from_handle(ks_out[i], "compact_kv_path_batch.k_scale")
                            .map_err(|e| format!("compact_kv_path_for k_scale: {e}")),
                    );
                    wrapped_vs.push(
                        MxArray::from_handle(vs_out[i], "compact_kv_path_batch.v_scale")
                            .map_err(|e| format!("compact_kv_path_for v_scale: {e}")),
                    );
                }
            }
            if !ok {
                return Err(format!(
                    "compact_kv_path_for: mlx_inkling2_paged_kv_path_commit_batch failed \
                     (layers={l0}..{}, kv_mode={kv_mode})",
                    l0 + chunk
                ));
            }
            if has_scales {
                for (((offset, kp_res), vp_res), (ks_res, vs_res)) in wrapped_k
                    .into_iter()
                    .enumerate()
                    .zip(wrapped_v)
                    .zip(wrapped_ks.into_iter().zip(wrapped_vs))
                {
                    let layer_idx = (l0 + offset) as u32;
                    self.commit_native_fused_write(layer_idx, kp_res?, vp_res?, ks_res?, vs_res?)?;
                }
            } else {
                for (offset, (kp_res, vp_res)) in wrapped_k.into_iter().zip(wrapped_v).enumerate() {
                    let layer_idx = (l0 + offset) as u32;
                    self.commit_native_fused_kv_planes(layer_idx, kp_res?, vp_res?)?;
                }
            }
            l0 += chunk;
        }
        Ok(())
    }

    fn compact_kv_path_single_layer(
        &mut self,
        src_arr: &MxArray,
        dst_arr: &MxArray,
        num_layers: usize,
        num_kv_heads: u32,
        head_size: u32,
        block_size: u32,
    ) -> Result<(), String> {
        for layer_idx in 0..num_layers as u32 {
            let (k_pool, v_pool, k_scale, v_scale, kv_mode) =
                self.native_path_commit_pool_arrays(layer_idx)?;
            let mut out_kp: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_vp: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_ks: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_vs: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            // SAFETY: all handles remain live for the duration of the FFI call.
            let ok = unsafe {
                mlx_sys::mlx_inkling2_paged_kv_path_commit(
                    k_pool.as_raw_ptr(),
                    v_pool.as_raw_ptr(),
                    k_scale.as_raw_ptr(),
                    v_scale.as_raw_ptr(),
                    src_arr.as_raw_ptr(),
                    dst_arr.as_raw_ptr(),
                    num_kv_heads,
                    head_size,
                    block_size,
                    kv_mode,
                    &mut out_kp,
                    &mut out_vp,
                    &mut out_ks,
                    &mut out_vs,
                )
            };
            if !ok {
                return Err(format!(
                    "compact_kv_path_for: mlx_inkling2_paged_kv_path_commit failed (layer={layer_idx})"
                ));
            }
            let kp = MxArray::from_handle(out_kp, "compact_kv_path.k_pool")
                .map_err(|e| format!("compact_kv_path_for k_pool: {e}"))?;
            let vp = MxArray::from_handle(out_vp, "compact_kv_path.v_pool")
                .map_err(|e| format!("compact_kv_path_for v_pool: {e}"))?;
            let ks = MxArray::from_handle(out_ks, "compact_kv_path.k_scale")
                .map_err(|e| format!("compact_kv_path_for k_scale: {e}"))?;
            let vs = MxArray::from_handle(out_vs, "compact_kv_path.v_scale")
                .map_err(|e| format!("compact_kv_path_for v_scale: {e}"))?;
            self.commit_native_fused_write(layer_idx, kp, vp, ks, vs)?;
        }
        Ok(())
    }

    /// Build and cache the small metadata arrays used by graph-native decode
    /// paged attention for the active request.
    /// Always emits `num_seqs = 1`: this helper operates on the selected
    /// request, so the block table contains exactly that sequence and
    /// `seq_lens[0]` is the recorded count relative to the first retained block.
    /// Sliding groups omit whole blocks before their live window.
    ///
    /// The cache and its compute live in [`PagedMetadataCache`]; this
    /// wrapper only gathers the adapter-side inputs.
    #[cfg(not(feature = "test-hooks"))]
    fn decode_attention_inputs(&mut self) -> Result<(MxArray, MxArray, u32), String> {
        self.decode_attention_inputs_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn decode_attention_inputs(&mut self) -> Result<(MxArray, MxArray, u32), String> {
        self.decode_attention_inputs_inner()
    }

    fn decode_attention_inputs_inner(&mut self) -> Result<(MxArray, MxArray, u32), String> {
        self.meta.decode_attention_inputs(
            self.block_table.as_ref(),
            self.sliding_window,
            self.block_size,
            self.layer_kv_pool.num_blocks(),
        )
    }

    /// Materialize decode metadata for multiple logical requests.
    ///
    /// Each row is sourced from that request's own `(physical_revision,
    /// token_count)` cache. Rows are zero-padded to the longest block table;
    /// `seq_lens` is authoritative, so kernels never read the padding.
    pub fn decode_attention_inputs_batched(
        &mut self,
        seq_ids: &[SeqId],
    ) -> Result<(MxArray, MxArray, u32), String> {
        let rows = seq_ids
            .iter()
            .map(|&seq_id| {
                let first_logical_position = self
                    .block_table_for(seq_id)
                    .and_then(|table| table.num_tokens().checked_sub(1))
                    .ok_or_else(|| {
                        format!("decode metadata: sequence {seq_id} has no recorded token")
                    })?;
                Ok(PagedRaggedRow {
                    seq_id,
                    first_logical_position,
                    query_len: 1,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.ensure_ragged_inputs(&rows)?;
        let cache = self
            .meta
            .ragged_inputs_cache
            .as_ref()
            .ok_or_else(|| "ragged_inputs_cache was just populated".to_string())?;
        Ok((
            cache.block_tables.clone(),
            cache.seq_lens.clone(),
            cache.max_context_len,
        ))
    }

    fn build_batched_attention_inputs(
        &mut self,
        query_rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, MxArray, u32), String> {
        if query_rows.is_empty() {
            return Err(
                "decode_attention_inputs_batched requires at least one sequence".to_string(),
            );
        }
        let mut seen = HashSet::with_capacity(query_rows.len());
        let mut rows = Vec::with_capacity(query_rows.len());
        let mut seq_lens = Vec::with_capacity(query_rows.len());
        let mut max_blocks = 0usize;
        let mut max_context_len = 0u32;

        for row in query_rows {
            let seq_id = row.seq_id;
            if !seen.insert(seq_id) {
                return Err(format!(
                    "decode_attention_inputs_batched received duplicate sequence {seq_id}"
                ));
            }
            if self.active_seq != Some(seq_id) && !self.requests.contains_key(&seq_id) {
                return Err(format!(
                    "decode_attention_inputs_batched: unknown sequence {seq_id}"
                ));
            }
            self.activate_request(seq_id)?;
            let table = self
                .block_table
                .as_ref()
                .ok_or("batched attention metadata: missing block table")?;
            let recorded = table.num_tokens();
            if row.query_len == 0
                || recorded.checked_sub(row.query_len) != Some(row.first_logical_position)
            {
                return Err(format!(
                    "batched attention metadata: sequence {seq_id} query span does not match its recorded suffix"
                ));
            }
            // Keep the union of keys visible to every query in this row. In
            // particular, a verifier's first query needs an older window than
            // its last query. Only read metadata is rebased; writes and RoPE
            // continue to use absolute logical positions.
            let (first_block, _) = decode_read_span(
                row.first_logical_position + 1,
                self.sliding_window,
                self.block_size,
            );
            let visible = recorded - first_block * self.block_size;
            if query_rows.len() == 1 && row.query_len == 1 {
                let (tables, lens, _) = self.decode_attention_inputs()?;
                return Ok((tables, lens, visible));
            }
            let required_blocks = recorded.div_ceil(self.block_size) as usize;
            let blocks = table
                .blocks()
                .get(first_block as usize..required_blocks)
                .ok_or("batched attention metadata: query span exceeds allocated blocks")?;
            let pool_blocks = self.layer_kv_pool.num_blocks();
            let ids = blocks
                .iter()
                .map(|block| {
                    if block.block_id >= pool_blocks {
                        return Err("batched attention metadata: block id exceeds pool".to_string());
                    }
                    i32::try_from(block.block_id).map_err(|_| {
                        "batched attention metadata: block id exceeds i32::MAX".to_string()
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            max_blocks = max_blocks.max(ids.len());
            max_context_len = max_context_len.max(visible);
            seq_lens.push(i32::try_from(visible).map_err(|_| {
                format!(
                    "decode_attention_inputs_batched: sequence {seq_id} visible length {visible} exceeds i32::MAX"
                )
            })?);
            rows.push(ids);
        }

        let mut padded = vec![0i32; query_rows.len() * max_blocks];
        for (row_idx, ids) in rows.iter().enumerate() {
            let offset = row_idx * max_blocks;
            padded[offset..offset + ids.len()].copy_from_slice(ids);
        }
        let block_tables =
            MxArray::from_int32(&padded, &[query_rows.len() as i64, max_blocks as i64])
                .map_err(|e| format!("decode_attention_inputs_batched block_tables: {e}"))?;
        let seq_lens = MxArray::from_int32(&seq_lens, &[query_rows.len() as i64])
            .map_err(|e| format!("decode_attention_inputs_batched seq_lens: {e}"))?;
        MxArray::eval_arrays(&[&block_tables, &seq_lens])
            .map_err(|e| format!("decode_attention_inputs_batched metadata eval: {e}"))?;
        Ok((block_tables, seq_lens, max_context_len))
    }

    /// Materialize the real cumulative-query metadata for one packed ragged
    /// step. Block tables and context lengths remain request-local rows;
    /// `cu_seqlens_q` maps the packed query stream back to those rows.
    #[cfg(not(feature = "test-hooks"))]
    fn ragged_attention_inputs(
        &mut self,
        rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, MxArray, MxArray, u32, u32), String> {
        self.ragged_attention_inputs_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ragged_attention_inputs(
        &mut self,
        rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, MxArray, MxArray, u32, u32), String> {
        self.ragged_attention_inputs_inner(rows)
    }

    fn ragged_attention_inputs_inner(
        &mut self,
        rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, MxArray, MxArray, u32, u32), String> {
        if rows.iter().all(|row| row.query_len == 1) {
            self.ensure_ragged_inputs(rows)?;
            let cache = self
                .meta
                .ragged_inputs_cache
                .as_ref()
                .ok_or_else(|| "ragged_inputs_cache was just populated".to_string())?;
            return Ok((
                cache.block_tables.clone(),
                cache.seq_lens.clone(),
                cache.cu_seqlens_q.clone(),
                cache.max_context_len,
                cache.total_queries,
            ));
        }
        if rows.is_empty() {
            return Err("ragged_attention_inputs requires at least one row".to_string());
        }
        let (block_tables, seq_lens, max_context_len) =
            self.build_batched_attention_inputs(rows)?;
        let mut total_queries = 0u32;
        let mut cumulative = Vec::with_capacity(rows.len() + 1);
        cumulative.push(0i32);
        for row in rows {
            if row.query_len == 0 {
                return Err(format!(
                    "ragged_attention_inputs: sequence {} has an empty query slice",
                    row.seq_id
                ));
            }
            total_queries = total_queries
                .checked_add(row.query_len)
                .ok_or_else(|| "ragged_attention_inputs query count overflow".to_string())?;
            cumulative.push(
                i32::try_from(total_queries).map_err(|_| {
                    "ragged_attention_inputs query count exceeds i32::MAX".to_string()
                })?,
            );
        }
        let cu_seqlens_q = MxArray::from_int32(&cumulative, &[cumulative.len() as i64])
            .map_err(|error| format!("ragged_attention_inputs cu_seqlens_q: {error}"))?;
        MxArray::eval_arrays(&[&cu_seqlens_q])
            .map_err(|error| format!("ragged_attention_inputs metadata eval: {error}"))?;
        Ok((
            block_tables,
            seq_lens,
            cu_seqlens_q,
            max_context_len,
            total_queries,
        ))
    }

    fn ensure_ragged_inputs(&mut self, rows: &[PagedRaggedRow]) -> Result<(), String> {
        if rows.is_empty() {
            return Err("ragged metadata requires at least one row".into());
        }
        if let Some(cache) = self.meta.ragged_inputs_cache.as_ref()
            && cache.matches(rows, self.layer_kv_pool.generation(), |seq_id| {
                self.block_table_for(seq_id)
            })
        {
            return Ok(());
        }
        // Invalidate before rebuilding so a failed preparation cannot leave a
        // partially matching wave available to a later dispatch.
        self.meta.invalidate(MetadataClear::RaggedInputs);
        let mut seen = HashSet::with_capacity(rows.len());
        let mut identities = Vec::with_capacity(rows.len());
        let mut slots = Vec::new();
        let mut cumulative = Vec::with_capacity(rows.len() + 1);
        cumulative.push(0i32);
        let mut total_queries = 0u32;
        for row in rows {
            if row.query_len == 0 || !seen.insert(row.seq_id) {
                return Err("ragged metadata received an empty or duplicate row".into());
            }
            if self.active_seq != Some(row.seq_id) && !self.requests.contains_key(&row.seq_id) {
                return Err(format!("ragged metadata: unknown sequence {}", row.seq_id));
            }
            self.activate_request(row.seq_id)?;
            let table = self
                .block_table
                .as_ref()
                .ok_or("ragged metadata: missing table")?;
            let current = table.num_tokens();
            if current.checked_sub(row.query_len) != Some(row.first_logical_position) {
                return Err(format!(
                    "ragged metadata: sequence {} position {} does not match its recorded suffix (expected {}, current {current})",
                    row.seq_id,
                    row.first_logical_position,
                    current.saturating_sub(row.query_len)
                ));
            }
            identities.push(RaggedRowIdentity {
                row: *row,
                table_identity: table.metadata_identity(),
                physical_revision: table.physical_revision(),
                token_count: current,
            });
            slots.extend(self.build_slot_mapping(row.first_logical_position, row.query_len)?);
            total_queries = total_queries
                .checked_add(row.query_len)
                .ok_or("ragged metadata query count overflow")?;
            cumulative.push(
                i32::try_from(total_queries)
                    .map_err(|_| "ragged metadata query count exceeds i32::MAX")?,
            );
        }
        let (block_tables, seq_lens, max_context_len) =
            self.build_batched_attention_inputs(rows)?;
        let mut seen_slots = HashSet::with_capacity(slots.len());
        let aliased_slot = slots.iter().copied().find(|&slot| !seen_slots.insert(slot));
        let slot_mapping = MxArray::from_int64(&slots, &[i64::from(total_queries)])
            .map_err(|error| error.to_string())?;
        let cu_seqlens_q = MxArray::from_int32(&cumulative, &[cumulative.len() as i64])
            .map_err(|error| error.to_string())?;
        MxArray::eval_arrays(&[&slot_mapping, &cu_seqlens_q]).map_err(|error| error.to_string())?;
        self.meta.ragged_inputs_cache = Some(RaggedPagedInputsCache {
            rows: identities,
            pool_generation: self.layer_kv_pool.generation(),
            slot_mapping,
            aliased_slot,
            block_tables,
            seq_lens,
            cu_seqlens_q,
            max_context_len,
            total_queries,
        });
        Ok(())
    }

    /// Graph-native decode attention. Consumes the MLX K/V pool arrays tracked
    /// in `native_pool_arrays`, so a lazy native `paged_kv_write` can feed the
    /// attention read through normal graph dependencies without a per-layer
    /// synchronization point.
    pub fn gather_kv_for_decode_graph(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        scale: f32,
        softcap: f32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_decode_graph_with_plan(
            layer_idx,
            queries,
            scale,
            softcap,
            PagedDecodeRouteHint::Auto,
            0,
        )
    }

    /// Graph-native uniform decode attention for one query token per request.
    ///
    /// `queries` is `[N, num_query_heads, head_size]`; `seq_ids` defines the
    /// exact row order used to build `[N,max_blocks]` block tables and `[N]`
    /// context lengths. No serial fallback is hidden inside this method.
    pub fn gather_kv_for_decode_graph_batched(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        seq_ids: &[SeqId],
        scale: f32,
        softcap: f32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_decode_graph_batched_with_plan(
            layer_idx,
            queries,
            seq_ids,
            scale,
            softcap,
            PagedDecodeRouteHint::Auto,
            0,
        )
    }

    /// Resolve the grouped-D128 stripe plan for a `ForceD128` decode that
    /// carried no explicit count (K2-Horizon): the shared device rule of the
    /// context, the query heads and the GPU core count, under the live
    /// device/memory cap. 0 means "unavailable" — the C++ dispatch requires
    /// nonzero planned stripes for D128, so it keeps generic V2.
    fn resolve_grouped_d128_stripes(
        &self,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
        max_context_len: u32,
        num_query_heads: u32,
    ) -> u32 {
        if route_hint == PagedDecodeRouteHint::ForceD128 && grouped_stripes == 0 {
            self.meta.resolve_d128_stripe_plan(
                max_context_len,
                num_query_heads,
                self.layer_kv_pool.config().num_kv_heads,
                self.layer_kv_pool.num_layers() as u32,
            )
        } else {
            grouped_stripes
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_kv_for_decode_graph_batched_with_plan(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        seq_ids: &[SeqId],
        scale: f32,
        softcap: f32,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_decode_graph_batched_with_plan_inner(
            layer_idx,
            queries,
            seq_ids,
            scale,
            softcap,
            route_hint,
            grouped_stripes,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn gather_kv_for_decode_graph_batched_with_plan(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        seq_ids: &[SeqId],
        scale: f32,
        softcap: f32,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_decode_graph_batched_with_plan_inner(
            layer_idx,
            queries,
            seq_ids,
            scale,
            softcap,
            route_hint,
            grouped_stripes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_kv_for_decode_graph_batched_with_plan_inner(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        seq_ids: &[SeqId],
        scale: f32,
        softcap: f32,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        if seq_ids.is_empty() {
            return Err(
                "gather_kv_for_decode_graph_batched requires at least one sequence".to_string(),
            );
        }
        if layer_idx as usize >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "gather_kv_for_decode_graph_batched: layer_idx {layer_idx} out of range (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        let q_meta = KvTensorMeta::from_array(queries, "queries")?;
        if q_meta.ndim != 3 || q_meta.shape.len() != 3 {
            return Err(format!(
                "gather_kv_for_decode_graph_batched: queries must be 3-D [N, num_query_heads, head_size], got ndim {} shape {:?}",
                q_meta.ndim, q_meta.shape
            ));
        }
        if q_meta.shape[0] != seq_ids.len() as i64 {
            return Err(format!(
                "gather_kv_for_decode_graph_batched: query rows {} do not match {} sequence ids",
                q_meta.shape[0],
                seq_ids.len()
            ));
        }
        if q_meta.shape[1] <= 0 {
            return Err(
                "gather_kv_for_decode_graph_batched requires at least one query head".to_string(),
            );
        }
        if q_meta.shape[2] != self.layer_kv_pool.config().head_size as i64 {
            return Err(format!(
                "gather_kv_for_decode_graph_batched: query head size {} does not match pool head size {}",
                q_meta.shape[2],
                self.layer_kv_pool.config().head_size
            ));
        }
        let query_dtype = match q_meta.dtype {
            DType::Float16 => mlx_paged_attn::metal::MetalDtype::Float16,
            DType::BFloat16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
            other => {
                return Err(format!(
                    "gather_kv_for_decode_graph_batched: unsupported query dtype {other:?} (expected Float16 or BFloat16)"
                ));
            }
        };
        let cache_dtype = self.layer_kv_pool.cache_dtype();
        if query_dtype != cache_dtype.io_dtype() {
            return Err(format!(
                "gather_kv_for_decode_graph_batched: query_dtype ({query_dtype:?}) must equal the io dtype of \
                 cache_dtype ({cache_dtype:?})"
            ));
        }

        require_paged_gpu_backend("gather_kv_for_decode_graph_batched")?;
        let (block_tables, seq_lens, max_context_len) =
            self.decode_attention_inputs_batched(seq_ids)?;
        let grouped_stripes = self.resolve_grouped_d128_stripes(
            route_hint,
            grouped_stripes,
            max_context_len,
            q_meta.shape[1] as u32,
        );
        let positions = seq_ids
            .iter()
            .map(|&seq_id| {
                self.block_table_for(seq_id)
                    .and_then(|table| table.num_tokens().checked_sub(1))
                    .ok_or_else(|| {
                        format!(
                            "gather_kv_for_decode_graph_batched: sequence {seq_id} has no recorded token"
                        )
                    })
            })
            .collect::<Result<Vec<u32>, String>>()?;
        let (queries, score_scales) = self.decode_queries(queries, &positions, scale)?;
        let k_pool = self.key_pool_array(layer_idx)?;
        let v_pool = self.value_pool_array(layer_idx)?;
        let k_scale = self.k_scale_array(layer_idx)?;
        let v_scale = self.v_scale_array(layer_idx)?;
        let graph_softcap = if softcap == 1.0 { 0.0 } else { softcap };
        let raw = unsafe {
            mlx_sys::mlx_paged_attention_forward_with_plan(
                queries.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                block_tables.as_raw_ptr(),
                seq_lens.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                scale,
                graph_softcap,
                self.sliding_window as i32,
                self.block_size as i32,
                q_meta.shape[1] as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                self.kv_dtype_raw()?,
                route_hint as u8,
                grouped_stripes,
                score_scales
                    .as_ref()
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            )
        };
        if raw.is_null() {
            return Err(format!(
                "gather_kv_for_decode_graph_batched: mlx_paged_attention_forward returned null (layer={layer_idx}, rows={}, max_context_len={max_context_len})",
                seq_ids.len()
            ));
        }
        MxArray::from_handle(raw, "gather_kv_for_decode_graph_batched").map_err(|error| {
            format!("gather_kv_for_decode_graph_batched: failed to wrap output array: {error}")
        })
    }

    /// Graph-native varlen attention for mixed prefill/decode slices.
    ///
    /// `queries` is `[sum(query_len), num_query_heads, head_size]` and follows
    /// the exact row order in `rows`. The kernel derives each query's causal
    /// logical position from the request's final `seq_len` and the real
    /// `cu_seqlens_q` boundaries.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn gather_kv_for_ragged_graph(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        rows: &[PagedRaggedRow],
        scale: f32,
        softcap: f32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_ragged_graph_inner(layer_idx, queries, rows, scale, softcap)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn gather_kv_for_ragged_graph(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        rows: &[PagedRaggedRow],
        scale: f32,
        softcap: f32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_ragged_graph_inner(layer_idx, queries, rows, scale, softcap)
    }

    fn gather_kv_for_ragged_graph_inner(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        rows: &[PagedRaggedRow],
        scale: f32,
        softcap: f32,
    ) -> Result<MxArray, String> {
        if layer_idx as usize >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "gather_kv_for_ragged_graph: layer_idx {layer_idx} out of range (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        let q_meta = KvTensorMeta::from_array(queries, "ragged_queries")?;
        if q_meta.ndim != 3 || q_meta.shape.len() != 3 {
            return Err(format!(
                "gather_kv_for_ragged_graph: queries must be [total_queries, num_query_heads, head_size], got ndim {} shape {:?}",
                q_meta.ndim, q_meta.shape
            ));
        }
        if q_meta.shape[1] <= 0 {
            return Err("gather_kv_for_ragged_graph requires at least one query head".to_string());
        }
        if q_meta.shape[2] != self.layer_kv_pool.config().head_size as i64 {
            return Err(format!(
                "gather_kv_for_ragged_graph: query head size {} does not match pool head size {}",
                q_meta.shape[2],
                self.layer_kv_pool.config().head_size
            ));
        }
        let query_dtype = match q_meta.dtype {
            DType::Float16 => mlx_paged_attn::metal::MetalDtype::Float16,
            DType::BFloat16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
            other => {
                return Err(format!(
                    "gather_kv_for_ragged_graph: unsupported query dtype {other:?} (expected Float16 or BFloat16)"
                ));
            }
        };
        let cache_dtype = self.layer_kv_pool.cache_dtype();
        if query_dtype != cache_dtype.io_dtype() {
            return Err(format!(
                "gather_kv_for_ragged_graph: query_dtype ({query_dtype:?}) must equal the io dtype of \
                 cache_dtype ({cache_dtype:?})"
            ));
        }
        let (block_tables, seq_lens, cu_seqlens_q, max_context_len, total_queries) =
            self.ragged_attention_inputs(rows)?;
        if q_meta.shape[0] != i64::from(total_queries) {
            return Err(format!(
                "gather_kv_for_ragged_graph: query rows {} do not match metadata total {total_queries}",
                q_meta.shape[0]
            ));
        }
        let num_query_heads = u32::try_from(q_meta.shape[1])
            .map_err(|_| "gather_kv_for_ragged_graph query head count overflow".to_string())?;
        if !paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            total_queries,
            num_query_heads,
            self.layer_kv_pool.config().num_kv_heads,
            max_context_len,
            self.layer_kv_pool.config().head_size,
        ) {
            return Err(format!(
                "gather_kv_for_ragged_graph: paged-attention V2 metadata or auxiliary buffer would exceed INT_MAX (total_queries={total_queries}, num_query_heads={num_query_heads}, max_context_len={max_context_len})"
            ));
        }

        require_paged_gpu_backend("gather_kv_for_ragged_graph")?;
        let positions: Vec<u32> = rows
            .iter()
            .flat_map(|row| {
                (0..row.query_len).map(move |offset| row.first_logical_position + offset)
            })
            .collect();
        let (queries, score_scales) = self.decode_queries(queries, &positions, scale)?;
        let PoolLayerArrays {
            key: k_pool,
            value: v_pool,
            k_scale,
            v_scale,
        } = self.native_pool_arrays_for_layer(layer_idx)?;
        let graph_softcap = if softcap == 1.0 { 0.0 } else { softcap };
        let raw = unsafe {
            mlx_sys::mlx_paged_attention_varlen_forward(
                queries.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                block_tables.as_raw_ptr(),
                seq_lens.as_raw_ptr(),
                cu_seqlens_q.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                scale,
                graph_softcap,
                self.sliding_window as i32,
                self.block_size as i32,
                num_query_heads as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                self.kv_dtype_raw()?,
                score_scales
                    .as_ref()
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            )
        };
        if raw.is_null() {
            return Err(format!(
                "gather_kv_for_ragged_graph: mlx_paged_attention_varlen_forward returned null (layer={layer_idx}, sequences={}, total_queries={total_queries}, max_context_len={max_context_len})",
                rows.len()
            ));
        }
        MxArray::from_handle(raw, "gather_kv_for_ragged_graph").map_err(|error| {
            format!("gather_kv_for_ragged_graph: failed to wrap output array: {error}")
        })
    }

    /// Route-hinted graph-native decode attention with a grouped partition
    /// plan (`grouped_stripes`, 0 = unplanned). The hint and plan are
    /// captured in the lazy MLX primitive; they never change pool ownership,
    /// block tables, or sequence length.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn gather_kv_for_decode_graph_with_plan(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        scale: f32,
        softcap: f32,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_decode_graph_with_plan_inner(
            layer_idx,
            queries,
            scale,
            softcap,
            route_hint,
            grouped_stripes,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn gather_kv_for_decode_graph_with_plan(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        scale: f32,
        softcap: f32,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        self.gather_kv_for_decode_graph_with_plan_inner(
            layer_idx,
            queries,
            scale,
            softcap,
            route_hint,
            grouped_stripes,
        )
    }

    fn gather_kv_for_decode_graph_with_plan_inner(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        scale: f32,
        softcap: f32,
        route_hint: PagedDecodeRouteHint,
        grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        if self.block_table.is_none() {
            return Err(
                "gather_kv_for_decode_graph called before reset_for_new_request".to_string(),
            );
        }

        let q_meta = KvTensorMeta::from_array(queries, "queries")?;
        let info = validate_query_input(
            &q_meta,
            self.layer_kv_pool.config(),
            self.layer_kv_pool.num_layers(),
            layer_idx,
        )?;
        let num_query_heads = info.num_query_heads;
        let query_dtype = match q_meta.dtype {
            DType::Float16 => mlx_paged_attn::metal::MetalDtype::Float16,
            DType::BFloat16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
            other => {
                return Err(format!(
                    "gather_kv_for_decode_graph: unsupported query dtype {other:?} \
                     (validate_query_input should have rejected this)"
                ));
            }
        };
        let cache_dtype = self.layer_kv_pool.cache_dtype();
        if query_dtype != cache_dtype.io_dtype() {
            return Err(format!(
                "gather_kv_for_decode_graph: query_dtype ({query_dtype:?}) must equal the io dtype of \
                 cache_dtype ({cache_dtype:?})"
            ));
        }

        require_paged_gpu_backend("gather_kv_for_decode_graph")?;
        let (block_table, seq_lens, block_count) = self.decode_attention_inputs()?;
        let grouped_stripes = self.resolve_grouped_d128_stripes(
            route_hint,
            grouped_stripes,
            self.current_token_count(),
            num_query_heads,
        );
        let position = self
            .block_table
            .as_ref()
            .and_then(|table| table.num_tokens().checked_sub(1))
            .ok_or_else(|| "gather_kv_for_decode_graph: no recorded token".to_string())?;
        let (queries, score_scales) = self.decode_queries(queries, &[position], scale)?;
        let k_pool = self.key_pool_array(layer_idx)?;
        let v_pool = self.value_pool_array(layer_idx)?;
        let k_scale = self.k_scale_array(layer_idx)?;
        let v_scale = self.v_scale_array(layer_idx)?;
        let kv_dtype_raw = self.kv_dtype_raw()?;
        let graph_softcap = if softcap == 1.0 { 0.0 } else { softcap };

        let raw = unsafe {
            mlx_sys::mlx_paged_attention_forward_with_plan(
                queries.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                block_table.as_raw_ptr(),
                seq_lens.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                scale,
                graph_softcap,
                self.sliding_window as i32,
                self.block_size as i32,
                num_query_heads as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                kv_dtype_raw,
                route_hint as u8,
                grouped_stripes,
                score_scales
                    .as_ref()
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            )
        };
        if raw.is_null() {
            return Err(format!(
                "gather_kv_for_decode_graph: mlx_paged_attention_forward returned null \
                 (layer={layer_idx}, token_count={}, block_count={block_count})",
                self.current_token_count()
            ));
        }

        MxArray::from_handle(raw, "gather_kv_for_decode_graph")
            .map_err(|e| format!("gather_kv_for_decode_graph: failed to wrap output array: {e}"))
    }

    /// Build and cache a compact one-dimensional physical block-ID array for
    /// `required_tokens` logical positions of the active request, starting at
    /// `first_block`; SDPA gathering uses it as the `take(axis=0)` index
    /// vector. It evaluates, so varlen attention builds its block-table row
    /// on the host instead of from this array (an eval here would wait for a
    /// verify's queued draft).
    ///
    /// The cache and its compute live in [`PagedMetadataCache`]; this
    /// wrapper only gathers the adapter-side inputs.
    fn compact_prefill_block_ids_from(
        &mut self,
        required_tokens: u32,
        first_block: u32,
    ) -> Result<(MxArray, u32), String> {
        self.meta.compact_prefill_block_ids(
            self.block_table.as_ref(),
            required_tokens,
            first_block,
            self.block_size,
            self.layer_kv_pool.num_blocks(),
        )
    }

    /// Build the compact metadata for a single continuing prefill sequence.
    /// The block table has shape `[1, block_count]`, `seq_lens` contains the
    /// complete context length after the chunk, and `cu_seqlens_q=[0,q_len]`
    /// assigns every query row to that one sequence.
    ///
    /// The cache and its compute live in [`PagedMetadataCache`]; this
    /// wrapper only gathers the adapter-side inputs.
    fn varlen_prefill_attention_inputs(
        &mut self,
        cached_prefix_len: u32,
        query_len: u32,
    ) -> Result<(MxArray, MxArray, MxArray, u32, u32), String> {
        self.meta.varlen_prefill_attention_inputs(
            self.block_table.as_ref(),
            cached_prefix_len,
            query_len,
            self.block_size,
            self.layer_kv_pool.num_blocks(),
        )
    }

    fn varlen_prefill_block_table(
        &mut self,
        cached_prefix_len: u32,
        query_len: u32,
    ) -> Result<(MxArray, u32, u32), String> {
        self.meta.varlen_prefill_block_table(
            self.block_table.as_ref(),
            cached_prefix_len,
            query_len,
            self.block_size,
            self.layer_kv_pool.num_blocks(),
        )
    }

    /// Graph-native compact paged attention for a multi-token prefill suffix.
    ///
    /// This keeps the active paged K/V pool authoritative but represents the
    /// suffix as one continuing sequence. It therefore uploads one physical
    /// block-table row instead of duplicating that row for every query token.
    pub fn gather_kv_for_prefill_chunk_varlen(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        cached_prefix_len: u32,
        scale: f32,
    ) -> Result<MxArray, String> {
        let q_meta = KvTensorMeta::from_array(queries, "prefill_queries")?;
        if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "gather_kv_for_prefill_chunk_varlen: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        if q_meta.ndim != 3 || q_meta.shape.len() < 3 {
            return Err(format!(
                "gather_kv_for_prefill_chunk_varlen: queries must be rank 3 \
                 [num_new_tokens, num_query_heads, head_size]; got ndim={} shape_len={}",
                q_meta.ndim,
                q_meta.shape.len()
            ));
        }
        let query_len = u32::try_from(q_meta.shape[0]).map_err(|_| {
            format!(
                "gather_kv_for_prefill_chunk_varlen: invalid query length {}",
                q_meta.shape[0]
            )
        })?;
        if query_len == 0 {
            return Err("gather_kv_for_prefill_chunk_varlen: query length must be > 0".to_string());
        }
        let num_query_heads = u32::try_from(q_meta.shape[1]).map_err(|_| {
            format!(
                "gather_kv_for_prefill_chunk_varlen: invalid num_query_heads {}",
                q_meta.shape[1]
            )
        })?;
        if num_query_heads == 0 {
            return Err(
                "gather_kv_for_prefill_chunk_varlen: num_query_heads must be > 0".to_string(),
            );
        }
        let expected_head_size = self.layer_kv_pool.config().head_size;
        if q_meta.shape[2] != expected_head_size as i64 {
            return Err(format!(
                "gather_kv_for_prefill_chunk_varlen: query head_size {} != expected {}",
                q_meta.shape[2], expected_head_size
            ));
        }
        let total_context = cached_prefix_len.checked_add(query_len).ok_or_else(|| {
            "gather_kv_for_prefill_chunk_varlen: total context overflow".to_string()
        })?;
        // An int8 pool runs the rows in tiles of the dispatch's bounded
        // workspace; one row is the smallest tile.
        let tile_rows =
            if self.layer_kv_pool.cache_dtype() == mlx_paged_attn::metal::MetalDtype::Int8 {
                1
            } else {
                query_len
            };
        if !paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            tile_rows,
            num_query_heads,
            self.layer_kv_pool.config().num_kv_heads,
            total_context,
            expected_head_size,
        ) {
            return Err(format!(
                "gather_kv_for_prefill_chunk_varlen: paged-attention V2 metadata or auxiliary \
                 buffer would exceed INT_MAX (query_len={query_len}, \
                 num_query_heads={num_query_heads}, total_context={total_context}, \
                 head_size={expected_head_size}); reduce MLX_PAGED_PREFILL_CHUNK_SIZE"
            ));
        }

        let query_dtype = match q_meta.dtype {
            DType::Float16 => mlx_paged_attn::metal::MetalDtype::Float16,
            DType::BFloat16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
            other => {
                return Err(format!(
                    "gather_kv_for_prefill_chunk_varlen: query dtype {other:?} is not supported"
                ));
            }
        };
        let cache_dtype = self.layer_kv_pool.cache_dtype();
        if query_dtype != cache_dtype.io_dtype() {
            return Err(format!(
                "gather_kv_for_prefill_chunk_varlen: query_dtype ({query_dtype:?}) must equal the io dtype of \
                 cache_dtype ({cache_dtype:?})"
            ));
        }
        let kv_dtype_raw = self.kv_dtype_raw()?;
        require_paged_gpu_backend("gather_kv_for_prefill_chunk_varlen")?;

        let (block_table, seq_lens, cu_seqlens_q, block_count, _) =
            self.varlen_prefill_attention_inputs(cached_prefix_len, query_len)?;
        let positions: Vec<u32> = (cached_prefix_len..total_context).collect();
        let (queries, score_scales) = self.decode_queries(queries, &positions, scale)?;
        let PoolLayerArrays {
            key: k_pool,
            value: v_pool,
            k_scale,
            v_scale,
        } = self.native_pool_arrays_for_layer(layer_idx)?;

        let raw = unsafe {
            mlx_sys::mlx_paged_attention_varlen_forward(
                queries.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                block_table.as_raw_ptr(),
                seq_lens.as_raw_ptr(),
                cu_seqlens_q.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                scale,
                /* softcap */ 0.0,
                // The window travels with every dispatch. It is read from the
                // adapter that owns it rather than taken as a parameter, so
                // this slot has no literal for a caller to get wrong -- the
                // shape every other paged dispatch in this file uses. A `0`
                // here is not "inert": the GPU kernel treats 0 as the
                // no-mask sentinel and attends the full causal range,
                // including positions `prune_sliding_window_for` has retired
                // onto the never-written null block.
                self.sliding_window as i32,
                self.block_size as i32,
                num_query_heads as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                expected_head_size as i32,
                kv_dtype_raw,
                score_scales
                    .as_ref()
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            )
        };
        if raw.is_null() {
            return Err(format!(
                "gather_kv_for_prefill_chunk_varlen: \
                 mlx_paged_attention_varlen_forward returned null \
                 (layer={layer_idx}, query_len={query_len}, \
                 total_context={total_context}, block_count={block_count})"
            ));
        }

        MxArray::from_handle(raw, "gather_kv_for_prefill_chunk_varlen").map_err(|e| {
            format!("gather_kv_for_prefill_chunk_varlen: failed to wrap output array: {e}")
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[doc(hidden)]
    pub fn force_portable_prefill(&mut self) {
        self.portable_prefill_forced = true;
    }

    /// Whether this adapter's in-place GPU paged-prefill path is supported on
    /// the active device/metallib (`sliding_window == 0` requires only the base
    /// full-attention pipelines; `sliding_window > 0` also requires the SWA
    /// prefill ABI).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_prefill_attention_supported(&self) -> bool {
        self.paged_prefill_attention_supported_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_prefill_attention_supported(&self) -> bool {
        self.paged_prefill_attention_supported_inner()
    }

    fn paged_prefill_attention_supported_inner(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.portable_prefill_forced {
            return false;
        }
        device_prefill_mpp_builds()
            && (self.sliding_window == 0 || unsafe { mlx_sys::mlx_paged_prefill_swa_supported() })
    }

    fn portable_prefill(&self) -> bool {
        !self.paged_prefill_attention_supported_inner()
    }

    /// The varlen dispatch tiles only an int8 pool's rows; a bf16 pool's rows
    /// run in pieces of the same bound, or their partials outgrow the
    /// workspace the memory plan prices.
    fn portable_prefill_attention(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        scale: f32,
    ) -> Result<MxArray, String> {
        let rows = queries
            .shape_at(0)
            .map_err(|e| format!("paged_prefill_attention: {e}"))?;
        let rows = u32::try_from(rows)
            .map_err(|_| format!("paged_prefill_attention: invalid rows {rows}"))?;
        if rows == 0 || self.layer_kv_pool.cache_dtype() == mlx_paged_attn::metal::MetalDtype::Int8
        {
            return self.gather_kv_for_prefill_chunk_varlen(layer_idx, queries, committed, scale);
        }
        let pieces = portable_prefill_pieces(committed, rows);
        let last = pieces.len() - 1;
        let mut outputs = Vec::new();
        for (index, (start, end)) in pieces.into_iter().enumerate() {
            let part = queries
                .slice_axis(0, i64::from(start), i64::from(end))
                .map_err(|e| format!("paged_prefill_attention: query rows: {e}"))?;
            #[cfg(any(test, feature = "test-hooks"))]
            self.portable_prefill_launches
                .push((end - start, committed + end));
            let output = self.gather_kv_for_prefill_chunk_varlen(
                layer_idx,
                &part,
                committed + start,
                scale,
            )?;
            // Each launch allocates its own partials and frees them when its
            // command buffer completes; evaluating a piece before the next is
            // built keeps one piece's partials live, the priced workspace.
            if index < last {
                MxArray::eval_arrays(&[&output])
                    .map_err(|e| format!("paged_prefill_attention: piece: {e}"))?;
            }
            outputs.push(output);
        }
        if outputs.len() == 1 {
            return Ok(outputs.remove(0));
        }
        MxArray::concatenate_many(outputs.iter().collect(), Some(0))
            .map_err(|e| format!("paged_prefill_attention: concatenate: {e}"))
    }

    /// In-place attention of the active sequence's chunk over this layer's
    /// pool pages, its rows already stored (Splash `PagedAttention::addPrefill`
    /// and `addVerify`): `queries` `[rows, Hq, D]` at positions
    /// `[committed, committed + rows)`; returns `[rows, Hq, D]` bf16. Every
    /// launch writes the adapter's workspace slot (`0` by default; concurrent
    /// verify lanes use `paged_prefill_attention_with_slot` with `lane_idx % 8`).
    /// Rows at or past `int8_queries_from` score INT8 codes: a chunk that
    /// holds rows on both sides runs as two launches, one per side.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_prefill_attention(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_inner(layer_idx, queries, committed, pass, scale, 0)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_prefill_attention(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_inner(layer_idx, queries, committed, pass, scale, 0)
    }

    /// Variant of [`Self::paged_prefill_attention`] selecting an explicit
    /// `workspace_slot` (indexed modulo 8) so concurrent verify lanes do not
    /// serialize on a shared workspace buffer.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paged_prefill_attention_with_slot(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
        workspace_slot: usize,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_inner(
            layer_idx,
            queries,
            committed,
            pass,
            scale,
            workspace_slot,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn paged_prefill_attention_with_slot(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
        workspace_slot: usize,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_inner(
            layer_idx,
            queries,
            committed,
            pass,
            scale,
            workspace_slot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_attention_inner(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
        workspace_slot: usize,
    ) -> Result<MxArray, String> {
        if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "paged_prefill_attention: layer_idx {layer_idx} out of range (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        // Splash has no fallback: its prefill reads pages only through the
        // tensor-op tile (kernels/prefill/paged_attention.metal,
        // paged_attention_tile.h). A GPU that cannot build these pipelines
        // (a hosted VM GPU) attends through the varlen kernel.
        if self.portable_prefill() {
            return self.portable_prefill_attention(layer_idx, queries, committed, scale);
        }
        let rows = queries
            .shape_at(0)
            .map_err(|e| format!("paged_prefill_attention: {e}"))?;
        let rows = u32::try_from(rows)
            .map_err(|_| format!("paged_prefill_attention: invalid rows {rows}"))?;
        let pieces =
            mlx_paged_attn::prefill_plan::tile_pieces(committed, rows, self.int8_queries_from());
        if let [(_, _, int8_queries)] = pieces[..] {
            return self.paged_prefill_launch(
                layer_idx,
                queries,
                committed,
                pass,
                scale,
                int8_queries,
                workspace_slot,
            );
        }
        let mut outputs = Vec::with_capacity(pieces.len());
        for (first, piece_rows, int8_queries) in pieces {
            let start = i64::from(first - committed);
            let part = queries
                .slice_axis(0, start, start + i64::from(piece_rows))
                .map_err(|e| format!("paged_prefill_attention: query rows: {e}"))?;
            outputs.push(self.paged_prefill_launch(
                layer_idx,
                &part,
                first,
                pass,
                scale,
                int8_queries,
                workspace_slot,
            )?);
        }
        MxArray::concatenate_many(outputs.iter().collect(), Some(0))
            .map_err(|e| format!("paged_prefill_attention: concatenate: {e}"))
    }

    /// One tile launch of rows on one side of the position rule.
    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_launch(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
        int8_queries: bool,
        workspace_slot: usize,
    ) -> Result<MxArray, String> {
        use mlx_paged_attn::prefill_plan;
        let q_meta = KvTensorMeta::from_array(queries, "prefill_queries")?;
        if q_meta.ndim != 3 || q_meta.shape.len() < 3 {
            return Err(format!(
                "paged_prefill_attention: queries must be [rows, query heads, head size]; \
                 got rank {}",
                q_meta.ndim
            ));
        }
        let config = self.layer_kv_pool.config();
        let (num_kv_heads, head_size) = (config.num_kv_heads, config.head_size);
        let rows = u32::try_from(q_meta.shape[0])
            .map_err(|_| format!("paged_prefill_attention: invalid rows {}", q_meta.shape[0]))?;
        let query_heads = u32::try_from(q_meta.shape[1]).map_err(|_| {
            format!(
                "paged_prefill_attention: invalid query heads {}",
                q_meta.shape[1]
            )
        })?;
        if q_meta.shape[2] != i64::from(head_size) {
            return Err(format!(
                "paged_prefill_attention: query head size {} != pool head size {head_size}",
                q_meta.shape[2]
            ));
        }
        let kv_dtype_raw = match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::BFloat16 => 1,
            mlx_paged_attn::metal::MetalDtype::Int8 => 3,
            other => {
                return Err(format!(
                    "paged_prefill_attention: the kernel reads bf16 or int8 pages; this pool \
                     holds {other:?}"
                ));
            }
        };
        require_paged_gpu_backend("paged_prefill_attention")?;
        let (block_table, _, _) = self.varlen_prefill_block_table(committed, rows)?;
        let PoolLayerArrays {
            key: k_pool,
            value: v_pool,
            k_scale,
            v_scale,
        } = self.native_pool_arrays_for_layer(layer_idx)?;
        let effective_history = if self.sliding_window > 0 {
            committed.min(self.sliding_window)
        } else {
            committed
        };
        let is_cuda_d128_g16 = crate::accelerator::cuda_ops_available()
            && head_size == 128
            && num_kv_heads > 0
            && query_heads == num_kv_heads.saturating_mul(16);
        let splits = if is_cuda_d128_g16 && pass == prefill_plan::Pass::Prefill {
            cuda_d128_g16_prefill_splits(
                effective_history,
                rows,
                num_kv_heads,
                16,
                device_cuda_sm_count(),
            )
        } else if crate::accelerator::cuda_ops_available()
            && matches!(
                pass,
                prefill_plan::Pass::Verify | prefill_plan::Pass::VerifyTree
            )
        {
            if is_cuda_d128_g16 {
                cuda_d128_g16_verify_splits(
                    effective_history,
                    rows,
                    num_kv_heads,
                    16,
                    device_cuda_sm_count(),
                    pass.max_splits(),
                )
            } else {
                prefill_plan::cuda_verify_splits(effective_history, rows)
            }
        } else if pass == prefill_plan::Pass::VerifyTree {
            if self.supports_muse_verify_multi_lane_inner(query_heads) {
                let active_pages =
                    prefill_plan::verify_tree_active_pages(committed, rows, self.sliding_window);
                let base_tgs = num_kv_heads.saturating_mul(rows.div_ceil(2)).max(1);
                prefill_plan::verify_tree_m32_wave_splits(
                    active_pages,
                    base_tgs,
                    device_gpu_cores(),
                )
            } else {
                let group = query_heads.checked_div(num_kv_heads).unwrap_or(0);
                prefill_plan::verify_tree_splits_for_device(
                    effective_history,
                    rows,
                    num_kv_heads,
                    group,
                    device_gpu_cores(),
                )
            }
        } else {
            prefill_plan::splits(pass, rows, effective_history, device_pages_per_split())
        };
        let slot = workspace_slot % self.prefill_workspaces.len();
        let needs_q8_tail = self.sliding_window == 0
            && self.layer_kv_pool.cache_dtype() == mlx_paged_attn::metal::MetalDtype::Int8
            && self.int8_queries_from().is_some();
        let needed = prefill_workspace_needed_floats(
            pass,
            rows,
            splits,
            query_heads,
            num_kv_heads,
            head_size,
            needs_q8_tail,
        );
        let workspace = match self.prefill_workspaces[slot].take() {
            Some(held) if held.size().map_err(|e| e.to_string())? >= needed => held,
            _ => MxArray::zeros(&[needed as i64], Some(DType::Float32))
                .map_err(|e| format!("paged_prefill_attention: workspace: {e}"))?,
        };
        let mut attention = std::ptr::null_mut();
        let mut workspace_out = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_paged_prefill_attention_forward_with_window(
                queries.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                block_table.as_raw_ptr(),
                workspace.as_raw_ptr(),
                committed as i32,
                splits as i32,
                pass.max_splits() as i32,
                self.block_size as i32,
                query_heads as i32,
                num_kv_heads as i32,
                head_size as i32,
                self.sliding_window as i32,
                kv_dtype_raw,
                int8_queries,
                scale,
                &mut attention,
                &mut workspace_out,
            )
        };
        if !ok || attention.is_null() || workspace_out.is_null() {
            return Err(format!(
                "paged_prefill_attention: the op refused layer {layer_idx} (rows {rows}, \
                 committed {committed}, splits {splits}, pass {pass:?}, int8 queries \
                 {int8_queries})"
            ));
        }
        self.tile_query_launches[usize::from(int8_queries)] += 1;
        let attention = MxArray::from_handle(attention, "paged_prefill_attention")
            .map_err(|e| format!("paged_prefill_attention: {e}"))?;
        let workspace = MxArray::from_handle(workspace_out, "paged_prefill_workspace")
            .map_err(|e| format!("paged_prefill_attention: {e}"))?;
        self.prefill_workspaces[slot] = Some(workspace);
        Ok(attention)
    }

    /// Muse-Glimmer 1.5 single-dispatch fused Q-norm*`q_scale` + K-norm +
    /// optional RoPE + KV-head-major `q_staged` write + in-place vLLM paged KV
    /// write (`D = 128`, BF16 vLLM or INT8 vLLM).
    ///
    /// - `qkv_gate`: `[T, row_stride]` or `[1, T, row_stride]` BF16 with
    ///   `q` at `0..H_q*128`, `k` at `H_q*128..+H_kv*128`, `v` at `..+H_kv*128`.
    /// - `offsets`: optional `[T]` Int32 per-row RoPE positions (required when
    ///   `rope_dims > 0`; may be `None` for NoPE layers with `rope_dims == 0`).
    /// - `slot_mapping`: `[T]` Int64 paged KV slots (`slot < 0` skips KV write).
    /// - Returns `q_staged` (Metal: `[H_kv, chunk_stride, H_q / H_kv, 128]` BF16
    ///   zero-padded in `[T, chunk_stride)` where `chunk_stride = align32(T + 7)` for
    ///   `1 < T <= 32` and `align32(T)` otherwise; CUDA: contiguous row-major
    ///   `[T, H_q, 128]` BF16) and commits the updated pool arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_qkv_prep_d128(
        &mut self,
        layer_idx: u32,
        qkv_gate: &MxArray,
        offsets: Option<&MxArray>,
        slot_mapping: &MxArray,
        num_q_heads: u32,
        q_scale: f32,
        eps: f32,
        rope_dims: u32,
        rope_base: f32,
        rope_scale: f32,
        traditional_rope: bool,
    ) -> Result<MxArray, String> {
        {
            if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
                return Err(format!(
                    "muse_qkv_prep_d128: layer_idx {layer_idx} out of range (num_layers = {})",
                    self.layer_kv_pool.num_layers()
                ));
            }
            let config = self.layer_kv_pool.config();
            if config.head_size != 128 {
                return Err(format!(
                    "muse_qkv_prep_d128: requires head_size == 128, got {}",
                    config.head_size
                ));
            }
            let layout = self.layer_kv_pool.layout();
            if layout.values_token_major || layout.keys_token_major {
                return Err(
                    "muse_qkv_prep_d128: requires vLLM rank-5 K / rank-4 V pool layout".to_string(),
                );
            }
            let kv_dtype_raw = match self.layer_kv_pool.cache_dtype() {
                mlx_paged_attn::metal::MetalDtype::BFloat16 => 1u8,
                mlx_paged_attn::metal::MetalDtype::Int8 => 3u8,
                other => {
                    return Err(format!(
                        "muse_qkv_prep_d128: requires bf16 or int8 pool, got {other:?}"
                    ));
                }
            };
            let num_kv_heads = config.num_kv_heads;
            require_paged_gpu_backend("muse_qkv_prep_d128")?;
            let PoolLayerArrays {
                key: k_pool,
                value: v_pool,
                k_scale,
                v_scale,
            } = self.native_pool_arrays_for_layer(layer_idx)?;
            let mut out_q_staged: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let offsets_ptr = offsets.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
            // SAFETY: all array handles remain live for the duration of the FFI call.
            let ok = unsafe {
                mlx_muse_qkv_prep_d128(
                    qkv_gate.as_raw_ptr(),
                    offsets_ptr,
                    slot_mapping.as_raw_ptr(),
                    k_pool.as_raw_ptr(),
                    v_pool.as_raw_ptr(),
                    k_scale.as_raw_ptr(),
                    v_scale.as_raw_ptr(),
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    self.block_size as i32,
                    q_scale,
                    eps,
                    rope_dims as i32,
                    rope_base,
                    rope_scale,
                    traditional_rope,
                    kv_dtype_raw,
                    &mut out_q_staged,
                    &mut out_k_pool,
                    &mut out_v_pool,
                    &mut out_k_scale,
                    &mut out_v_scale,
                )
            };
            if !ok
                || out_q_staged.is_null()
                || out_k_pool.is_null()
                || out_v_pool.is_null()
                || out_k_scale.is_null()
                || out_v_scale.is_null()
            {
                return Err(format!(
                    "muse_qkv_prep_d128: native op refused layer {layer_idx}"
                ));
            }
            let q_staged = MxArray::from_handle(out_q_staged, "muse_qkv_prep_d128.q_staged")
                .map_err(|e| format!("muse_qkv_prep_d128: q_staged: {e}"))?;
            let kp = MxArray::from_handle(out_k_pool, "muse_qkv_prep_d128.k_pool")
                .map_err(|e| format!("muse_qkv_prep_d128: k_pool: {e}"))?;
            let vp = MxArray::from_handle(out_v_pool, "muse_qkv_prep_d128.v_pool")
                .map_err(|e| format!("muse_qkv_prep_d128: v_pool: {e}"))?;
            let ks = MxArray::from_handle(out_k_scale, "muse_qkv_prep_d128.k_scale")
                .map_err(|e| format!("muse_qkv_prep_d128: k_scale: {e}"))?;
            let vs = MxArray::from_handle(out_v_scale, "muse_qkv_prep_d128.v_scale")
                .map_err(|e| format!("muse_qkv_prep_d128: v_scale: {e}"))?;
            self.commit_native_fused_write(layer_idx, kp, vp, ks, vs)?;
            Ok(q_staged)
        }
    }

    /// Tree-masked in-place paged verify attention for the active sequence over
    /// `layer_idx`'s pool pages (`1 <= rows <= prefill_plan::VERIFY_TREE_ROWS` = 16).
    ///
    /// - `queries`: `[rows, Hq, D]` BF16 (or lazy view when pre-staged `q_staged`
    ///   is armed via `mlx_paged_prefill_scope_arm`)
    /// - `committed`: sequence anchor position; committed KV occupies
    ///   `[0, committed)` and tree rows occupy `[committed, committed + rows)`
    /// - `tree_rows`: `[rows, 2]` `UInt32` where `tree_rows[r, 0] = ancestors_mask[r]`
    ///   and `tree_rows[r, 1] = depth[r]` (node `r`'s logical SWA position is
    ///   `committed + depth[r]`).
    /// - Never splits the tree across `tile_pieces` so Tile 0 (`0..7`) and Tile 1
    ///   (`8..15`) share the exact tree anchor `committed`.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_prefill_attention_tree(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        tree_rows: &MxArray,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_tree_with_slot(
            layer_idx, queries, committed, tree_rows, pass, scale, 0,
        )
    }

    /// Variant of [`Self::paged_prefill_attention_tree`] selecting an explicit
    /// `workspace_slot` (indexed modulo 8) so concurrent verify-tree lanes do
    /// not serialize on a shared workspace buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_prefill_attention_tree_with_slot(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        tree_rows: &MxArray,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
        workspace_slot: usize,
    ) -> Result<MxArray, String> {
        {
            use mlx_paged_attn::prefill_plan;
            if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
                return Err(format!(
                    "paged_prefill_attention_tree: layer_idx {layer_idx} out of range \
                     (num_layers = {})",
                    self.layer_kv_pool.num_layers()
                ));
            }
            if self.portable_prefill() {
                return Err(
                    "paged_prefill_attention_tree: in-place Metal paged prefill is unavailable"
                        .to_string(),
                );
            }
            let q_meta = KvTensorMeta::from_array(queries, "tree_verify_queries")?;
            if q_meta.ndim != 3 || q_meta.shape.len() < 3 {
                return Err(format!(
                    "paged_prefill_attention_tree: queries must be [rows, query heads, head size]; \
                     got rank {}",
                    q_meta.ndim
                ));
            }
            let config = self.layer_kv_pool.config();
            let (num_kv_heads, head_size) = (config.num_kv_heads, config.head_size);
            let rows = u32::try_from(q_meta.shape[0]).map_err(|_| {
                format!(
                    "paged_prefill_attention_tree: invalid rows {}",
                    q_meta.shape[0]
                )
            })?;
            if rows == 0 || rows > prefill_plan::VERIFY_TREE_ROWS {
                return Err(format!(
                    "paged_prefill_attention_tree: rows {rows} outside 1..={}",
                    prefill_plan::VERIFY_TREE_ROWS
                ));
            }
            let query_heads = u32::try_from(q_meta.shape[1]).map_err(|_| {
                format!(
                    "paged_prefill_attention_tree: invalid query heads {}",
                    q_meta.shape[1]
                )
            })?;
            if q_meta.shape[2] != i64::from(head_size) {
                return Err(format!(
                    "paged_prefill_attention_tree: query head size {} != pool head size {head_size}",
                    q_meta.shape[2]
                ));
            }
            let tree_dtype = tree_rows
                .dtype()
                .map_err(|e| format!("paged_prefill_attention_tree: tree_rows dtype: {e}"))?;
            let tree_shape = tree_rows
                .shape()
                .map_err(|e| format!("paged_prefill_attention_tree: tree_rows shape: {e}"))?;
            if tree_dtype != DType::Uint32 || tree_shape.as_ref() != [i64::from(rows), 2] {
                return Err(format!(
                    "paged_prefill_attention_tree: tree_rows must be UInt32 [{rows}, 2], got \
                     {tree_dtype:?} {:?}",
                    tree_shape.as_ref()
                ));
            }
            let kv_dtype_raw = match self.layer_kv_pool.cache_dtype() {
                mlx_paged_attn::metal::MetalDtype::BFloat16 => 1u8,
                mlx_paged_attn::metal::MetalDtype::Int8 => 3u8,
                other => {
                    return Err(format!(
                        "paged_prefill_attention_tree: the kernel reads bf16 or int8 pages; \
                         this pool holds {other:?}"
                    ));
                }
            };
            require_paged_gpu_backend("paged_prefill_attention_tree")?;
            let (block_table, _, _) = self.varlen_prefill_block_table(committed, rows)?;
            let PoolLayerArrays {
                key: k_pool,
                value: v_pool,
                k_scale,
                v_scale,
            } = self.native_pool_arrays_for_layer(layer_idx)?;
            let effective_history = if self.sliding_window > 0 {
                committed.min(self.sliding_window)
            } else {
                committed
            };
            let is_cuda_d128_g16 = crate::accelerator::cuda_ops_available()
                && head_size == 128
                && num_kv_heads > 0
                && query_heads == num_kv_heads.saturating_mul(16);
            let splits = if crate::accelerator::cuda_ops_available()
                && matches!(
                    pass,
                    prefill_plan::Pass::Verify | prefill_plan::Pass::VerifyTree
                ) {
                if is_cuda_d128_g16 {
                    cuda_d128_g16_verify_splits(
                        effective_history,
                        rows,
                        num_kv_heads,
                        16,
                        device_cuda_sm_count(),
                        pass.max_splits(),
                    )
                } else {
                    prefill_plan::cuda_verify_splits(effective_history, rows)
                }
            } else if pass == prefill_plan::Pass::VerifyTree {
                if self.supports_muse_verify_multi_lane_inner(query_heads) {
                    let active_pages = prefill_plan::verify_tree_active_pages(
                        committed,
                        rows,
                        self.sliding_window,
                    );
                    let base_tgs = num_kv_heads.saturating_mul(rows.div_ceil(2)).max(1);
                    prefill_plan::verify_tree_m32_wave_splits(
                        active_pages,
                        base_tgs,
                        device_gpu_cores(),
                    )
                } else {
                    let group = query_heads.checked_div(num_kv_heads).unwrap_or(0);
                    prefill_plan::verify_tree_splits_for_device(
                        effective_history,
                        rows,
                        num_kv_heads,
                        group,
                        device_gpu_cores(),
                    )
                }
            } else {
                prefill_plan::splits(pass, rows, effective_history, device_pages_per_split())
            };
            let slot = workspace_slot % self.prefill_workspaces.len();
            let needs_q8_tail = self.sliding_window == 0
                && self.layer_kv_pool.cache_dtype() == mlx_paged_attn::metal::MetalDtype::Int8
                && self.int8_queries_from().is_some();
            let needed = prefill_workspace_needed_floats(
                pass,
                rows,
                splits,
                query_heads,
                num_kv_heads,
                head_size,
                needs_q8_tail,
            );
            let workspace = match self.prefill_workspaces[slot].take() {
                Some(held) if held.size().map_err(|e| e.to_string())? >= needed => held,
                _ => MxArray::zeros(&[needed as i64], Some(DType::Float32))
                    .map_err(|e| format!("paged_prefill_attention_tree: workspace: {e}"))?,
            };
            // Keep the entire verify tree in one launch so Tile 0 and Tile 1 share
            // the same `committed` tree anchor.
            let int8_queries = self
                .int8_queries_from()
                .is_some_and(|from| committed >= from);
            let mut attention = std::ptr::null_mut();
            let mut workspace_out = std::ptr::null_mut();
            // SAFETY: all input array handles remain live for the duration of the FFI call.
            let ok = unsafe {
                mlx_paged_prefill_attention_forward_tree(
                    queries.as_raw_ptr(),
                    k_pool.as_raw_ptr(),
                    v_pool.as_raw_ptr(),
                    k_scale.as_raw_ptr(),
                    v_scale.as_raw_ptr(),
                    block_table.as_raw_ptr(),
                    workspace.as_raw_ptr(),
                    tree_rows.as_raw_ptr(),
                    committed as i32,
                    splits as i32,
                    pass.max_splits() as i32,
                    self.block_size as i32,
                    query_heads as i32,
                    num_kv_heads as i32,
                    head_size as i32,
                    self.sliding_window as i32,
                    kv_dtype_raw,
                    int8_queries,
                    scale,
                    &mut attention,
                    &mut workspace_out,
                )
            };
            if !ok || attention.is_null() || workspace_out.is_null() {
                return Err(format!(
                    "paged_prefill_attention_tree: the op refused layer {layer_idx} (rows {rows}, \
                     committed {committed}, splits {splits}, pass {pass:?}, int8 queries \
                     {int8_queries})"
                ));
            }
            self.tile_query_launches[usize::from(int8_queries)] += 1;
            let attention = MxArray::from_handle(attention, "paged_prefill_attention_tree")
                .map_err(|e| format!("paged_prefill_attention_tree: {e}"))?;
            let workspace = MxArray::from_handle(workspace_out, "paged_prefill_workspace")
                .map_err(|e| format!("paged_prefill_attention_tree: {e}"))?;
            self.prefill_workspaces[slot] = Some(workspace);
            Ok(attention)
        }
    }

    /// Whether this adapter + active Metal device supports the single-dispatch
    /// Apple10 `MatmulLaneQuads` `M = 32` batched VerifyTree kernel
    /// (`G = 16, D = 128, block_size = 16`, vLLM BF16 or INT8 pool).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn supports_muse_verify_multi_lane(&self, num_q_heads: u32) -> bool {
        self.supports_muse_verify_multi_lane_inner(num_q_heads)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_muse_verify_multi_lane(&self, num_q_heads: u32) -> bool {
        self.supports_muse_verify_multi_lane_inner(num_q_heads)
    }

    fn supports_muse_verify_multi_lane_inner(&self, num_q_heads: u32) -> bool {
        if !self.paged_prefill_attention_supported_inner() {
            return false;
        }
        let is_cuda = crate::accelerator::cuda_ops_available();
        let backend_ok = if is_cuda {
            crate::accelerator::caps()
                .cuda_sm
                .is_some_and(|(major, _)| major >= 8)
        } else {
            device_muse_verify_batch_supported()
        };
        if !backend_ok {
            return false;
        }
        let config = self.layer_kv_pool.config();
        let layout = self.layer_kv_pool.layout();
        let block_size_ok = if is_cuda {
            matches!(self.block_size, 16 | 32)
        } else {
            self.block_size == 16
        };
        block_size_ok
            && config.head_size == 128
            && config.num_kv_heads > 0
            && num_q_heads == config.num_kv_heads.saturating_mul(16)
            && !layout.values_token_major
            && !layout.keys_token_major
            && matches!(
                self.layer_kv_pool.cache_dtype(),
                mlx_paged_attn::metal::MetalDtype::BFloat16
                    | mlx_paged_attn::metal::MetalDtype::Int8
            )
    }

    /// Single-dispatch batched multi-lane Apple10 `M = 32` VerifyTree attention
    /// (`1..=8` lanes, `G = 16, D = 128, block_size = 16`).
    ///
    /// Consumes the pre-staged `q_staged` (`[H_kv, chunk_stride, 16, 128]` BF16)
    /// from `muse_qkv_prep_d128` plus an optional BF16 `gate` (`[total_rows, H_q*D]`
    /// or `[total_rows, H_q, D]`), computes joint wave-aligned splits across all
    /// lanes, launches ONE split dispatch + ONE shared barrier + ONE batched
    /// reduce dispatch, and writes directly into `[total_rows, H_q, 128]` BF16
    /// without per-lane `concatenate_many` copies.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paged_prefill_attention_multi_lane_m32(
        &mut self,
        layer_idx: u32,
        q_staged: &MxArray,
        gate: Option<&MxArray>,
        lanes: &[PagedVerifyMultiLaneSpec<'_>],
        num_q_heads: u32,
        scale: f32,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_multi_lane_m32_inner(
            layer_idx,
            q_staged,
            gate,
            lanes,
            num_q_heads,
            scale,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn paged_prefill_attention_multi_lane_m32(
        &mut self,
        layer_idx: u32,
        q_staged: &MxArray,
        gate: Option<&MxArray>,
        lanes: &[PagedVerifyMultiLaneSpec<'_>],
        num_q_heads: u32,
        scale: f32,
    ) -> Result<MxArray, String> {
        self.paged_prefill_attention_multi_lane_m32_inner(
            layer_idx,
            q_staged,
            gate,
            lanes,
            num_q_heads,
            scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_attention_multi_lane_m32_inner(
        &mut self,
        layer_idx: u32,
        q_staged: &MxArray,
        gate: Option<&MxArray>,
        lanes: &[PagedVerifyMultiLaneSpec<'_>],
        num_q_heads: u32,
        scale: f32,
    ) -> Result<MxArray, String> {
        use mlx_paged_attn::prefill_plan;
        let is_cuda = crate::accelerator::cuda_ops_available();
        if !is_cuda && !cfg!(target_os = "macos") {
            return Err(
                "paged_prefill_attention_multi_lane_m32 requires macOS Metal or SM80+ CUDA"
                    .to_string(),
            );
        }
        require_paged_gpu_backend("paged_prefill_attention_multi_lane_m32")?;
        if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "paged_prefill_attention_multi_lane_m32: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        if lanes.is_empty() || lanes.len() > 8 {
            return Err(format!(
                "paged_prefill_attention_multi_lane_m32: num_lanes {} outside 1..=8",
                lanes.len()
            ));
        }
        if !self.supports_muse_verify_multi_lane_inner(num_q_heads) {
            return Err(
                "paged_prefill_attention_multi_lane_m32: unsupported device or pool geometry"
                    .to_string(),
            );
        }
        let config = self.layer_kv_pool.config();
        let (num_kv_heads, head_size) = (config.num_kv_heads, config.head_size);
        let q_total_rows_3d = if is_cuda {
            let q_meta = KvTensorMeta::from_array(q_staged, "multi_lane_queries")?;
            if q_meta.ndim != 3
                || q_meta.shape.len() < 3
                || q_meta.shape[1] != i64::from(num_q_heads)
                || q_meta.shape[2] != i64::from(head_size)
            {
                return Err(format!(
                    "paged_prefill_attention_multi_lane_m32: CUDA queries must be \
                     [total_rows, {num_q_heads}, {head_size}], got {:?}",
                    q_meta.shape
                ));
            }
            Some(q_meta.shape[0])
        } else {
            None
        };
        let kv_dtype_raw = match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::BFloat16 => 1u8,
            mlx_paged_attn::metal::MetalDtype::Int8 => 3u8,
            other => {
                return Err(format!(
                    "paged_prefill_attention_multi_lane_m32: requires bf16 or int8 pool, \
                     got {other:?}"
                ));
            }
        };
        let int8_from = self.int8_queries_from();
        let mut block_tables: Vec<MxArray> = Vec::with_capacity(lanes.len());
        let mut wave_specs: Vec<(u32, u32)> = Vec::with_capacity(lanes.len());
        let mut lane_committed: Vec<i32> = Vec::with_capacity(lanes.len());
        let mut lane_rows: Vec<i32> = Vec::with_capacity(lanes.len());
        let mut lane_q_offsets: Vec<i32> = Vec::with_capacity(lanes.len());
        let mut lane_int8_q: Vec<u8> = Vec::with_capacity(lanes.len());
        let mut tree_ptrs: Vec<*mut mlx_sys::mlx_array> = Vec::with_capacity(lanes.len());

        let mut expected_q_offset: u32 = 0;
        for lane in lanes {
            if lane.rows == 0 || lane.rows > prefill_plan::VERIFY_TREE_ROWS {
                return Err(format!(
                    "paged_prefill_attention_multi_lane_m32: lane rows {} outside 1..={}",
                    lane.rows,
                    prefill_plan::VERIFY_TREE_ROWS
                ));
            }
            if let Some(total_rows) = q_total_rows_3d {
                if lane.q_row_offset != expected_q_offset {
                    return Err(format!(
                        "paged_prefill_attention_multi_lane_m32: CUDA lane q_row_offset {} \
                         must match contiguous packed offset {expected_q_offset}",
                        lane.q_row_offset
                    ));
                }
                if i64::from(lane.q_row_offset) + i64::from(lane.rows) > total_rows {
                    return Err(format!(
                        "paged_prefill_attention_multi_lane_m32: lane q range {}..{} exceeds \
                         total_rows {total_rows}",
                        lane.q_row_offset,
                        lane.q_row_offset.saturating_add(lane.rows)
                    ));
                }
                expected_q_offset = expected_q_offset.saturating_add(lane.rows);
            }
            if let Some(tr) = lane.tree_rows {
                let tr_dtype = tr.dtype().map_err(|e| {
                    format!("paged_prefill_attention_multi_lane_m32: tree_rows dtype: {e}")
                })?;
                let tr_shape = tr.shape().map_err(|e| {
                    format!("paged_prefill_attention_multi_lane_m32: tree_rows shape: {e}")
                })?;
                if tr_dtype != DType::Uint32 || tr_shape.as_ref() != [i64::from(lane.rows), 2] {
                    return Err(format!(
                        "paged_prefill_attention_multi_lane_m32: tree_rows must be UInt32 \
                         [{}, 2], got {tr_dtype:?} {:?}",
                        lane.rows,
                        tr_shape.as_ref()
                    ));
                }
                tree_ptrs.push(tr.as_raw_ptr());
            } else {
                tree_ptrs.push(std::ptr::null_mut());
            }
            self.activate_request(lane.seq_id)?;
            let (bt, _, _) = self.varlen_prefill_block_table(lane.committed, lane.rows)?;
            block_tables.push(bt);
            wave_specs.push((lane.committed, lane.rows));
            lane_committed.push(lane.committed as i32);
            lane_rows.push(lane.rows as i32);
            lane_q_offsets.push(lane.q_row_offset as i32);
            let use_i8q = !is_cuda && int8_from.is_some_and(|from| lane.committed >= from);
            lane_int8_q.push(u8::from(use_i8q));
        }

        let lane_splits_u32 = if is_cuda {
            cuda_d128_g16_multi_lane_splits(
                &wave_specs,
                self.sliding_window,
                num_kv_heads,
                device_cuda_sm_count(),
            )
        } else {
            prefill_plan::verify_tree_wave_splits_for_device(
                &wave_specs,
                self.sliding_window,
                num_kv_heads,
                device_gpu_cores(),
            )
        };
        let lane_splits: Vec<i32> = lane_splits_u32.iter().map(|&s| s as i32).collect();

        let mut ws_needed = 0u64;
        if is_cuda {
            for (&rows_l, &split_l) in lane_rows.iter().zip(lane_splits.iter()) {
                let eff_splits = (split_l as u32).clamp(1, prefill_plan::VERIFY_MAX_SPLITS);
                ws_needed += u64::from(rows_l as u32)
                    * u64::from(num_q_heads)
                    * u64::from(eff_splits)
                    * (u64::from(head_size) + 2);
            }
        } else {
            for (&rows_l, (&split_l, &i8q_l)) in lane_rows
                .iter()
                .zip(lane_splits.iter().zip(lane_int8_q.iter()))
            {
                let eff_splits = (split_l as u32).clamp(1, prefill_plan::VERIFY_MAX_SPLITS);
                if eff_splits > 1 || i8q_l != 0 {
                    let parts = u64::from((rows_l as u32).div_ceil(2));
                    let slots = u64::from(num_kv_heads) * parts * u64::from(eff_splits);
                    ws_needed += slots * 32 * (u64::from(head_size) + 2);
                }
            }
        }
        let alloc_floats = ws_needed.max(1);
        let workspace = match self.prefill_workspaces[0].take() {
            Some(held) if held.size().map_err(|e| e.to_string())? >= alloc_floats => held,
            _ => MxArray::zeros(&[alloc_floats as i64], Some(DType::Float32))
                .map_err(|e| format!("paged_prefill_attention_multi_lane_m32: workspace: {e}"))?,
        };

        let PoolLayerArrays {
            key: k_pool,
            value: v_pool,
            k_scale,
            v_scale,
        } = self.native_pool_arrays_for_layer(layer_idx)?;

        let bt_ptrs: Vec<*mut mlx_sys::mlx_array> =
            block_tables.iter().map(MxArray::as_raw_ptr).collect();
        let gate_ptr = gate.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let mut attention = std::ptr::null_mut();
        let mut workspace_out = std::ptr::null_mut();
        // SAFETY: all input arrays and slices stay alive for the duration of the FFI call.
        let ok = unsafe {
            mlx_paged_prefill_attention_multi_lane(
                q_staged.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                workspace.as_raw_ptr(),
                gate_ptr,
                lanes.len() as i32,
                bt_ptrs.as_ptr(),
                tree_ptrs.as_ptr(),
                lane_committed.as_ptr(),
                lane_rows.as_ptr(),
                lane_q_offsets.as_ptr(),
                lane_splits.as_ptr(),
                lane_int8_q.as_ptr(),
                self.block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_size as i32,
                self.sliding_window as i32,
                kv_dtype_raw,
                scale,
                &mut attention,
                &mut workspace_out,
            )
        };
        if !ok || attention.is_null() || workspace_out.is_null() {
            return Err(format!(
                "paged_prefill_attention_multi_lane_m32: native op refused layer {layer_idx} \
                 ({} lanes)",
                lanes.len()
            ));
        }
        for &i8q in &lane_int8_q {
            self.tile_query_launches[usize::from(i8q != 0)] += 1;
        }
        let attention = MxArray::from_handle(attention, "paged_prefill_attention_multi_lane")
            .map_err(|e| format!("paged_prefill_attention_multi_lane_m32: {e}"))?;
        let workspace = MxArray::from_handle(workspace_out, "paged_prefill_workspace")
            .map_err(|e| format!("paged_prefill_attention_multi_lane_m32: {e}"))?;
        self.prefill_workspaces[0] = Some(workspace);
        Ok(attention)
    }

    /// Gather the first `total_context` paged K/V positions into flat,
    /// SDPA-ready arrays without leaving the MLX graph.
    ///
    /// The native pool arrays are used directly, retaining any lazy
    /// `paged_kv_write` dependency.
    ///
    /// **Refuses a windowed group.** A dense gather materializes the retired
    /// null placeholders `prune_sliding_window_for` installed, and this
    /// signature has nowhere to return the window a caller would have to mask
    /// them out with. Windowed callers use
    /// [`Self::gather_kv_for_dense_cache_hit_prefill`], which hands back the
    /// window with the K/V. Refusing here is the model-independent half of the
    /// fix: `transformer/block.rs`, `qwen3_5` and `lfm2` all consume this
    /// gather window-blind, so a future sliding group in any of them fails
    /// closed instead of silently over-attending.
    pub fn gather_kv_for_prefill_sdpa(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray), String> {
        if self.sliding_window != 0 {
            return Err(format!(
                "gather_kv_for_prefill_sdpa: refusing a sliding group (sliding_window = {}). \
                 A dense gather materializes the positions prune_sliding_window_for retired \
                 onto the never-written null block, and this signature cannot return the \
                 window needed to mask them. Call \
                 gather_kv_for_dense_cache_hit_prefill, which returns \
                 (keys, values, DenseAttentionWindow), and apply the window as an explicit \
                 keep-mask.",
                self.sliding_window
            ));
        }
        self.gather_kv_dense_unchecked(layer_idx, total_context)
    }

    /// Dense K/V gather for a cache-hit prefill chunk, **with** the window the
    /// caller must apply.
    ///
    /// The only way to obtain dense K/V for a windowed group. The returned
    /// [`DenseAttentionWindow`] is derived from this adapter's own group, so
    /// the window travels with the data rather than through a per-route
    /// argument list -- which is exactly where vLLM's design note says a
    /// window gets lost.
    pub fn gather_kv_for_dense_cache_hit_prefill(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow), String> {
        let window = DenseAttentionWindow(self.sliding_window);
        let (keys, values) = self.gather_kv_dense_unchecked(layer_idx, total_context)?;
        Ok((keys, values, window))
    }

    /// Gather a window-plus-chunk span, retaining one masked boundary key so
    /// the usual 1024-token window plus 512-token chunk stays tile-aligned.
    /// The existing mask excludes that extra key. Subtract the returned origin
    /// from the causal-mask offset, never from RoPE or the cache cursor.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn gather_kv_for_windowed_prefill(
        &mut self,
        layer_idx: u32,
        total_context: u32,
        query_len: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow, u32), String> {
        self.gather_kv_for_windowed_prefill_inner(layer_idx, total_context, query_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn gather_kv_for_windowed_prefill(
        &mut self,
        layer_idx: u32,
        total_context: u32,
        query_len: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow, u32), String> {
        self.gather_kv_for_windowed_prefill_inner(layer_idx, total_context, query_len)
    }

    fn gather_kv_for_windowed_prefill_inner(
        &mut self,
        layer_idx: u32,
        total_context: u32,
        query_len: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow, u32), String> {
        if query_len == 0 || query_len > total_context {
            return Err("windowed prefill requires 0 < query_len <= context".to_string());
        }
        let first_token = if self.sliding_window == 0 {
            0
        } else {
            (total_context - query_len).saturating_sub(self.sliding_window)
        };
        let (keys, values) = self.gather_kv_dense_range(layer_idx, first_token, total_context)?;
        Ok((
            keys,
            values,
            DenseAttentionWindow(self.sliding_window),
            first_token,
        ))
    }

    fn gather_kv_dense_unchecked(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray), String> {
        self.gather_kv_dense_range(layer_idx, 0, total_context)
    }

    /// Gather a bounded logical range while retaining graph-native pool writes.
    fn gather_kv_dense_range(
        &mut self,
        layer_idx: u32,
        first_token: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray), String> {
        if first_token >= total_context {
            return Err("dense K/V range must contain at least one token".to_string());
        }
        let vllm_page = self.layer_kv_pool.layout().is_vllm();
        if !vllm_page {
            return Err(format!(
                "gather_kv_for_prefill_sdpa: a {:?} page is read by its model's own page \
                 gathers",
                self.layer_kv_pool.layout()
            ));
        }
        if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "gather_kv_for_prefill_sdpa: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        let cache_dtype = self.layer_kv_pool.cache_dtype();
        let dtype_size = cache_dtype.size();
        if dtype_size != 2 || cache_dtype == mlx_paged_attn::metal::MetalDtype::Int8 {
            return Err(format!(
                "gather_kv_for_prefill_sdpa: unsupported cache dtype \
                 {cache_dtype:?} with element size {dtype_size}"
            ));
        }
        let x_pack = 16usize / dtype_size;
        let head_size = self.layer_kv_pool.config().head_size as usize;
        let num_kv_heads = self.layer_kv_pool.config().num_kv_heads as usize;
        if !head_size.is_multiple_of(x_pack) {
            return Err(format!(
                "gather_kv_for_prefill_sdpa: head_size {head_size} is not divisible by \
                 x_pack {x_pack}"
            ));
        }

        let first_block = first_token / self.block_size;
        let local_start = (first_token % self.block_size) as i64;
        let local_end = (total_context - first_block * self.block_size) as i64;
        let (block_ids, block_count) =
            self.compact_prefill_block_ids_from(total_context, first_block)?;
        let padded_tokens = block_count
            .checked_mul(self.block_size)
            .ok_or_else(|| "gather_kv_for_prefill_sdpa: padded token count overflow".to_string())?;
        let PoolLayerArrays {
            key: k_pool,
            value: v_pool,
            ..
        } = self.native_pool_arrays_for_layer(layer_idx)?;

        // K pool: [B,H,D/x,T,x] -> [H,B,T,D/x,x] -> [1,H,B*T,D].
        let k = k_pool
            .take(&block_ids, 0)
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: K block take failed: {e}"))?
            .transpose(Some(&[1, 0, 3, 2, 4]))
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: K transpose failed: {e}"))?
            .reshape(&[
                1,
                num_kv_heads as i64,
                padded_tokens as i64,
                head_size as i64,
            ])
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: K reshape failed: {e}"))?
            .slice(
                &[0, 0, local_start, 0],
                &[1, num_kv_heads as i64, local_end, head_size as i64],
            )
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: K slice failed: {e}"))?
            .copy()
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: K contiguous copy failed: {e}"))?;

        // V pool: [B,H,D,T] -> [H,B,T,D] -> [1,H,B*T,D].
        let v = v_pool
            .take(&block_ids, 0)
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: V block take failed: {e}"))?
            .transpose(Some(&[1, 0, 3, 2]))
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: V transpose failed: {e}"))?
            .reshape(&[
                1,
                num_kv_heads as i64,
                padded_tokens as i64,
                head_size as i64,
            ])
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: V reshape failed: {e}"))?
            .slice(
                &[0, 0, local_start, 0],
                &[1, num_kv_heads as i64, local_end, head_size as i64],
            )
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: V slice failed: {e}"))?
            .copy()
            .map_err(|e| format!("gather_kv_for_prefill_sdpa: V contiguous copy failed: {e}"))?;

        Ok((k, v))
    }

    /// Run MLX-graph paged attention for a multi-token prefill suffix chunk.
    ///
    /// `queries` must be `[num_new_tokens, num_query_heads, head_size]`.
    /// Normal suffix prefill must have recorded the whole chunk already, so
    /// the active block table covers `cached_prefix_len + num_new_tokens`.
    /// Cached-prefix restore may replay an earlier subrange while the active
    /// request has already been seeded to the full cached prefix length.
    ///
    /// This represents each suffix token as one paged-attention "sequence"
    /// with a different `seq_len`, which gives token `i` access to
    /// `[0, cached_prefix_len + i]` and preserves causal prefill semantics
    /// without reading full K/V back through host memory.
    pub fn gather_kv_for_prefill_chunk(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        cached_prefix_len: u32,
        scale: f32,
    ) -> Result<MxArray, String> {
        let q_meta = KvTensorMeta::from_array(queries, "prefill_queries")?;
        if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "gather_kv_for_prefill_chunk: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        if q_meta.ndim != 3 || q_meta.shape.len() < 3 {
            return Err(format!(
                "gather_kv_for_prefill_chunk: queries must be rank 3 \
                 [num_new_tokens, num_query_heads, head_size]; got ndim={} shape_len={}",
                q_meta.ndim,
                q_meta.shape.len()
            ));
        }

        let num_new_tokens = u32::try_from(q_meta.shape[0]).map_err(|_| {
            format!(
                "gather_kv_for_prefill_chunk: num_new_tokens shape is negative/too large: {}",
                q_meta.shape[0]
            )
        })?;
        if num_new_tokens == 0 {
            return Err("gather_kv_for_prefill_chunk: num_new_tokens must be > 0".to_string());
        }
        let num_query_heads = u32::try_from(q_meta.shape[1]).map_err(|_| {
            format!(
                "gather_kv_for_prefill_chunk: num_query_heads shape is negative/too large: {}",
                q_meta.shape[1]
            )
        })?;
        if num_query_heads == 0 {
            return Err("gather_kv_for_prefill_chunk: num_query_heads must be > 0".to_string());
        }

        let expected_head_size = self.layer_kv_pool.config().head_size;
        if q_meta.shape[2] != expected_head_size as i64 {
            return Err(format!(
                "gather_kv_for_prefill_chunk: query head_size {} != expected {}",
                q_meta.shape[2], expected_head_size
            ));
        }
        let max_context_len = cached_prefix_len
            .checked_add(num_new_tokens)
            .ok_or_else(|| {
                "gather_kv_for_prefill_chunk: max context length overflow".to_string()
            })?;
        if !paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::SingleRowBatch,
            num_new_tokens,
            num_query_heads,
            self.layer_kv_pool.config().num_kv_heads,
            max_context_len,
            expected_head_size,
        ) {
            return Err(format!(
                "gather_kv_for_prefill_chunk: paged-attention V2 metadata or auxiliary buffer \
                 would exceed INT_MAX (num_new_tokens={num_new_tokens}, num_query_heads={num_query_heads}, \
                 max_context_len={max_context_len}, head_size={expected_head_size}); \
                 reduce MLX_PAGED_PREFILL_CHUNK_SIZE or let Gemma4 dynamic chunking split the request"
            ));
        }

        let query_dtype = match q_meta.dtype {
            DType::Float16 => mlx_paged_attn::metal::MetalDtype::Float16,
            DType::BFloat16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
            other => {
                return Err(format!(
                    "gather_kv_for_prefill_chunk: query dtype {other:?} is not supported"
                ));
            }
        };
        let cache_dtype = self.layer_kv_pool.cache_dtype();
        if query_dtype != cache_dtype.io_dtype() {
            return Err(format!(
                "gather_kv_for_prefill_chunk: query_dtype ({query_dtype:?}) must equal the io dtype of \
                 cache_dtype ({cache_dtype:?})"
            ));
        }
        let kv_dtype_raw = self.kv_dtype_raw()?;
        require_paged_gpu_backend("gather_kv_for_prefill_chunk")?;

        let (block_table, seq_lens, block_count) =
            self.prefill_attention_inputs(cached_prefix_len, num_new_tokens)?;
        let k_pool = self.key_pool_array(layer_idx)?;
        let v_pool = self.value_pool_array(layer_idx)?;
        let k_scale = self.k_scale_array(layer_idx)?;
        let v_scale = self.v_scale_array(layer_idx)?;

        let raw = unsafe {
            mlx_sys::mlx_paged_attention_forward(
                queries.as_raw_ptr(),
                k_pool.as_raw_ptr(),
                v_pool.as_raw_ptr(),
                block_table.as_raw_ptr(),
                seq_lens.as_raw_ptr(),
                k_scale.as_raw_ptr(),
                v_scale.as_raw_ptr(),
                scale,
                0.0, // softcap disabled in the MLX C++ paged_attention factory.
                self.sliding_window as i32,
                self.block_size as i32,
                num_query_heads as i32,
                self.layer_kv_pool.config().num_kv_heads as i32,
                self.layer_kv_pool.config().head_size as i32,
                kv_dtype_raw,
            )
        };
        if raw.is_null() {
            return Err(format!(
                "gather_kv_for_prefill_chunk: mlx_paged_attention_forward returned null \
                 (layer={layer_idx}, num_new_tokens={num_new_tokens}, block_count={block_count})"
            ));
        }

        MxArray::from_handle(raw, "gather_kv_for_prefill_chunk")
            .map_err(|e| format!("gather_kv_for_prefill_chunk: failed to wrap output array: {e}"))
    }

    /// The cache and its compute live in [`PagedMetadataCache`]; this
    /// wrapper only gathers the adapter-side inputs.
    fn prefill_attention_inputs(
        &mut self,
        cached_prefix_len: u32,
        num_new_tokens: u32,
    ) -> Result<(MxArray, MxArray, u32), String> {
        self.meta.prefill_attention_inputs(
            self.block_table.as_ref(),
            cached_prefix_len,
            num_new_tokens,
            self.block_size,
            self.layer_kv_pool.num_blocks(),
        )
    }

    /// Read K/V back from the pool for a contiguous range of logical
    /// positions. Used during prefill when a cached prefix exists — the
    /// caller's Q for the current prefill chunk needs to attend over the
    /// FULL context (cached prefix + suffix), so the cached K/V must be
    /// materialized as MxArrays for use with scaled_dot_product_attention.
    ///
    /// Returns `(K, V)` MxArrays of shape
    /// `[1, num_kv_heads, num_tokens, head_size]` (transposed to the
    /// SDPA-friendly layout). dtype matches `layer_kv_pool.cache_dtype()`
    /// (Float16 or BFloat16; an int8 pool reads back dequantized bf16).
    ///
    /// Errors if `start_pos + num_tokens` exceeds
    /// `block_table.num_tokens()`, or if no active request, or if the
    /// layer index is out of range.
    ///
    /// ## Implementation note (host-side gather)
    ///
    /// This is a HOST-side gather: blits the requested blocks back over the
    /// PCIe-equivalent path, then constructs the K/V arrays element-wise
    /// from raw bytes. That's slow but correct; production zero-copy gather is
    /// a follow-up. For correctness, we
    /// just read each slot, copy the appropriate bytes into the output
    /// buffer, and call `MxArray::from_float16` / `from_bfloat16` to build
    /// half-precision MLX arrays. For typical chat workloads
    /// (system-prompt prefix cache reuse) the cost is amortized across the
    /// reused tokens, so the host-side cost is bounded by the prefix
    /// length × `num_kv_heads * head_size` (typically a few MB per layer).
    /// ## Windowed groups
    ///
    /// For a windowed group this refuses any range that is not inside the LIVE
    /// window, on two independent counts:
    ///
    /// - **Too wide** — `num_tokens > sliding_window` can never fit the window
    ///   wherever it starts.
    /// - **Too old** — `start_pos` below
    ///   `block_table.num_tokens() - sliding_window`. Width alone does not
    ///   imply liveness: a range exactly as long as the window is still
    ///   entirely retired if it starts far enough back, and the width check is
    ///   offset-blind.
    ///
    /// Positions below that floor are either stale (out of window) or, once
    /// `prune_sliding_window_for` has fired, physically on the reserved null
    /// block, which `LayerKVPool` allocates `StorageModePrivate` and never
    /// zeroes — so their bytes are formally undefined, and "they happen to read
    /// back as zeros" is a property of the driver, not a contract. This
    /// signature has nowhere to return the window a caller would have to mask
    /// them out with, so it refuses instead. Callers that legitimately need the
    /// whole context for a dense attention route use
    /// [`Self::read_kv_range_for_dense_attention`], which returns the window
    /// with the K/V.
    ///
    /// The floor is the same quantity `prune_sliding_window_for` derives its
    /// cutoff from, but token-granular where the prune is block-granular. So
    /// this is deliberately stricter than "touches the null block": it also
    /// refuses out-of-window positions that happen to still be resident,
    /// because attending them is the defect, not merely dereferencing them.
    ///
    /// ## Reading for attention vs reading for persistence
    ///
    /// The refusal is blanket because no caller has the second intent. Reading
    /// a retired range in order to PERSIST it would be legitimate, but the one
    /// candidate — gemma4 cold-tier sliding capture — never asks for one: it
    /// reads `min(boundary, sliding_window)` tokens from
    /// `boundary - live_tokens`, and declines outright when
    /// `recorded - start > sliding_window`, which is algebraically this same
    /// live-tail rule. If a persistence caller ever does appear, the honest
    /// shape is a separate reader that checks each covered block id against the
    /// reserved null id and errs when a block is gone — never one that hands
    /// undefined bytes back as data.
    pub fn read_kv_range(
        &mut self,
        layer_idx: u32,
        start_pos: u32,
        num_tokens: u32,
    ) -> Result<(MxArray, MxArray), String> {
        if self.sliding_window != 0 {
            if num_tokens > self.sliding_window {
                return Err(format!(
                    "read_kv_range: refusing to read {num_tokens} tokens from a sliding group \
                     (sliding_window = {}). Positions older than the window are out of window, \
                     and once prune_sliding_window_for has run they sit on the never-written \
                     null block. Call read_kv_range_for_dense_attention, which returns \
                     (keys, values, DenseAttentionWindow), and apply the window as an explicit \
                     keep-mask.",
                    self.sliding_window
                ));
            }
            // `block_table.num_tokens()`, NOT `current_token_count()`: this is
            // a guard about physical liveness, and the block table's count is
            // the exact quantity `prune_sliding_window_for` derives its cutoff
            // from, so the floor here tracks the prune's floor by construction.
            // It is also the bound `read_kv_range_unchecked` range-checks
            // against. The two counters are advanced together at every site, so
            // swapping them passes the whole suite today -- which is precisely
            // why the choice is spelled out rather than left to look arbitrary.
            // With no table there is nothing recorded, so the floor is 0 and the
            // unchecked read produces the "before reset_for_new_request" error.
            let recorded = self
                .block_table
                .as_ref()
                .map_or(0, |table| table.num_tokens());
            let live_floor = recorded.saturating_sub(self.sliding_window);
            if start_pos < live_floor {
                return Err(format!(
                    "read_kv_range: refusing range [{start_pos}, {}) on a sliding group \
                     (sliding_window = {}, recorded = {recorded}): positions below \
                     {live_floor} are out of window, and once prune_sliding_window_for has \
                     run they sit on the never-written null block whose contents are \
                     undefined. Call read_kv_range_for_dense_attention, which returns \
                     (keys, values, DenseAttentionWindow), and apply the window as an \
                     explicit keep-mask.",
                    start_pos.saturating_add(num_tokens),
                    self.sliding_window
                ));
            }
        }
        self.read_kv_range_unchecked(layer_idx, start_pos, num_tokens)
    }

    /// Host-read the full `[0, total_context)` K/V for a **dense** attention
    /// route, with the window the caller must apply.
    ///
    /// The only way to host-read past a windowed group's live window. Same
    /// contract as [`Self::gather_kv_for_dense_cache_hit_prefill`]: the window
    /// travels with the data.
    pub fn read_kv_range_for_dense_attention(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow), String> {
        let window = DenseAttentionWindow(self.sliding_window);
        let (keys, values) = self.read_kv_range_unchecked(layer_idx, 0, total_context)?;
        Ok((keys, values, window))
    }

    fn read_kv_range_unchecked(
        &mut self,
        layer_idx: u32,
        start_pos: u32,
        num_tokens: u32,
    ) -> Result<(MxArray, MxArray), String> {
        // 1. Active request?
        if self.block_table.is_none() {
            return Err("read_kv_range called before reset_for_new_request".to_string());
        }

        // This host read bypasses MLX graph scheduling, so materialize any
        // pending native write for the layer first.
        self.eval_pending_pool_write_for_layer(layer_idx)?;

        let block_table = self
            .block_table
            .as_ref()
            .ok_or_else(|| "read_kv_range called before reset_for_new_request".to_string())?;

        // 2. Layer in range?
        let num_layers = self.layer_kv_pool.num_layers();
        if (layer_idx as usize) >= num_layers {
            return Err(format!(
                "read_kv_range: layer_idx {layer_idx} out of range (num_layers = {num_layers})"
            ));
        }

        if num_tokens == 0 {
            return Err("read_kv_range: num_tokens must be > 0".to_string());
        }

        // 3. Range within block_table.num_tokens()?
        let end = start_pos
            .checked_add(num_tokens)
            .ok_or_else(|| "read_kv_range: start_pos + num_tokens overflow".to_string())?;
        let recorded = block_table.num_tokens();
        if end > recorded {
            return Err(format!(
                "read_kv_range: requested range [{start_pos}, {end}) exceeds recorded \
                 token count {recorded}. Call record_tokens for the full prefix first."
            ));
        }

        let block_size = self.block_size;
        let cfg = self.layer_kv_pool.config();
        let num_kv_heads = cfg.num_kv_heads;
        let head_size = cfg.head_size;
        let cache_dtype = self.layer_kv_pool.cache_dtype();

        match cache_dtype {
            mlx_paged_attn::metal::MetalDtype::Float16
            | mlx_paged_attn::metal::MetalDtype::BFloat16
            | mlx_paged_attn::metal::MetalDtype::Int8 => {}
            other => {
                return Err(format!(
                    "read_kv_range: cache_dtype {other:?} is not supported (only Float16, \
                     BFloat16 and Int8)"
                ));
            }
        }

        // 4. Compute the unique block_ids covering [start_pos, end), in
        //    order of the block_table indices we need. Each token's block
        //    index in the request is `pos / block_size`; we collect those.
        //    `block_ids_to_read` is keyed by block_table index (NOT physical
        //    block_id) so the call to `read_blocks_to_host` returns staged
        //    bytes in the same order, which we later index by table_idx.
        let first_table_idx = (start_pos / block_size) as usize;
        let last_table_idx = ((end - 1) / block_size) as usize;
        if last_table_idx >= block_table.num_blocks() {
            return Err(format!(
                "read_kv_range: token at logical position {} maps to table index {} but \
                 block_table only has {} blocks",
                end - 1,
                last_table_idx,
                block_table.num_blocks(),
            ));
        }
        let block_ids: Vec<u32> = block_table.blocks()[first_table_idx..=last_table_idx]
            .iter()
            .map(|b| b.block_id)
            .collect();

        // 5. Read blocks. Returns concat'd bytes per block in the order
        //    requested.
        let trace_enabled = inference_trace_enabled();
        let trace_start = trace_enabled.then(Instant::now);
        let read_blocks_start = trace_enabled.then(Instant::now);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv read_kv_range_start layer={} start_pos={} num_tokens={} block_count={} block_size={} cache_dtype={:?}",
                layer_idx,
                start_pos,
                num_tokens,
                block_ids.len(),
                block_size,
                cache_dtype
            ));
        }
        require_paged_gpu_backend("read_kv_range")?;
        let (key_bytes, value_bytes) = self
            .layer_kv_pool
            .read_blocks_to_host(layer_idx, &block_ids)?;
        let read_blocks_ms = read_blocks_start.map(elapsed_ms);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv read_kv_range_blocks_done layer={} block_count={} key_bytes={} value_bytes={} elapsed_ms={:.1}",
                layer_idx,
                block_ids.len(),
                key_bytes.len(),
                value_bytes.len(),
                read_blocks_ms.unwrap_or(0.0)
            ));
        }

        // 6. Layout constants. Each block's bytes are a blob of data then,
        //    for an int8 pool, the f32 `[num_kv_heads, block_size]` scale
        //    slot (`PlaneBytes::blob`).
        let int8 = cache_dtype == mlx_paged_attn::metal::MetalDtype::Int8;
        let (element_size, x): (usize, usize) = if int8 { (1, 16) } else { (2, 8) };
        let block_size_us = block_size as usize;
        let num_kv_heads_us = num_kv_heads as usize;
        let head_size_us = head_size as usize;
        let (key_blob, value_blob) = self.layer_kv_pool.block_blob_bytes()?;
        let (key_blob, value_blob) = (key_blob as usize, value_blob as usize);
        let data_bytes = num_kv_heads_us * head_size_us * block_size_us * element_size;

        // 7. Output buffers in [num_kv_heads, num_tokens, head_size] layout
        //    (the leading batch=1 axis is added at the MxArray step): FP16 /
        //    BF16 bits, or int8 rows plus their [num_kv_heads, num_tokens]
        //    scales.
        let num_tokens_us = num_tokens as usize;
        let out_elems = num_kv_heads_us * num_tokens_us * head_size_us;
        let (wide_elems, narrow_elems, scale_elems) = if int8 {
            (0, out_elems, num_kv_heads_us * num_tokens_us)
        } else {
            (out_elems, 0, 0)
        };
        let mut k_out: Vec<u16> = vec![0u16; wide_elems];
        let mut v_out: Vec<u16> = vec![0u16; wide_elems];
        let mut k_q: Vec<i8> = vec![0i8; narrow_elems];
        let mut v_q: Vec<i8> = vec![0i8; narrow_elems];
        let mut k_s: Vec<f32> = vec![0f32; scale_elems];
        let mut v_s: Vec<f32> = vec![0f32; scale_elems];

        let mut copy_element = |bytes: &[u8], at: usize, out_idx: usize, key: bool| {
            if int8 {
                let q = if key { &mut k_q } else { &mut v_q };
                q[out_idx] = bytes[at] as i8;
            } else {
                let out = if key { &mut k_out } else { &mut v_out };
                out[out_idx] = u16::from_ne_bytes([bytes[at], bytes[at + 1]]);
            }
        };

        // 8. Per-token gather. For token at logical position `pos`:
        //    block_table_idx = pos / block_size, offset_in_block = pos % block_size,
        //    block_id_local_idx (within `block_ids`) = block_table_idx - first_table_idx.
        let unpack_start = trace_enabled.then(Instant::now);
        for t in 0..num_tokens_us {
            let pos = start_pos as usize + t;
            let table_idx = pos / block_size_us;
            let offset_in_block = pos % block_size_us;
            let local = table_idx - first_table_idx;
            let key_block_base = local * key_blob;
            let value_block_base = local * value_blob;

            // K layout per block: [num_kv_heads, head_size/x, block_size, x]
            // K elem at (h, d) = key[h, d/x, offset_in_block, d%x]
            for h in 0..num_kv_heads_us {
                let h_stride = (head_size_us / x) * block_size_us * x;
                let dx_stride = block_size_us * x;
                for d in 0..head_size_us {
                    let elem_idx = h * h_stride + (d / x) * dx_stride + offset_in_block * x + d % x;
                    let out_idx = h * num_tokens_us * head_size_us + t * head_size_us + d;
                    copy_element(
                        &key_bytes,
                        key_block_base + elem_idx * element_size,
                        out_idx,
                        true,
                    );
                }
            }

            // V layout per block: [num_kv_heads, head_size, block_size]
            // V elem at (h, d) = value[h, d, offset_in_block]
            for h in 0..num_kv_heads_us {
                for d in 0..head_size_us {
                    let elem_idx = (h * head_size_us + d) * block_size_us + offset_in_block;
                    let out_idx = h * num_tokens_us * head_size_us + t * head_size_us + d;
                    copy_element(
                        &value_bytes,
                        value_block_base + elem_idx * element_size,
                        out_idx,
                        false,
                    );
                }
            }

            // Scale slot per block: [num_kv_heads, block_size] f32 after the data.
            if int8 {
                for h in 0..num_kv_heads_us {
                    let slot = data_bytes + (h * block_size_us + offset_in_block) * 4;
                    let read = |bytes: &[u8], base: usize| {
                        f32::from_ne_bytes([
                            bytes[base + slot],
                            bytes[base + slot + 1],
                            bytes[base + slot + 2],
                            bytes[base + slot + 3],
                        ])
                    };
                    k_s[h * num_tokens_us + t] = read(&key_bytes, key_block_base);
                    v_s[h * num_tokens_us + t] = read(&value_bytes, value_block_base);
                }
            }
        }
        let unpack_ms = unpack_start.map(elapsed_ms);

        // 9. Construct MxArrays in [1, num_kv_heads, num_tokens, head_size]
        //    layout. Use the dtype-matching constructor so the bits are
        //    interpreted correctly (`from_float16` for FP16 cache, etc); int8
        //    rows dequantize to BF16 through the flat int8 cache's op.
        let array_build_start = trace_enabled.then(Instant::now);
        let shape: [i64; 4] = [1, num_kv_heads as i64, num_tokens as i64, head_size as i64];
        let (k_arr, v_arr) = match cache_dtype {
            mlx_paged_attn::metal::MetalDtype::Float16 => (
                MxArray::from_float16(&k_out, &shape).map_err(|e| {
                    format!("read_kv_range: failed to build K MxArray (Float16): {e}")
                })?,
                MxArray::from_float16(&v_out, &shape).map_err(|e| {
                    format!("read_kv_range: failed to build V MxArray (Float16): {e}")
                })?,
            ),
            mlx_paged_attn::metal::MetalDtype::BFloat16 => (
                MxArray::from_bfloat16(&k_out, &shape).map_err(|e| {
                    format!("read_kv_range: failed to build K MxArray (BFloat16): {e}")
                })?,
                MxArray::from_bfloat16(&v_out, &shape).map_err(|e| {
                    format!("read_kv_range: failed to build V MxArray (BFloat16): {e}")
                })?,
            ),
            mlx_paged_attn::metal::MetalDtype::Int8 => {
                let scale_shape = [1, num_kv_heads as i64, num_tokens as i64];
                let dequantize = |q: &[i8], scales: &[f32], side: &str| {
                    MxArray::from_int8(q, &shape)
                        .and_then(|rows| {
                            let scales = MxArray::from_float32(scales, &scale_shape)?;
                            crate::array::kv_int8::dequantize_kv_rows(&rows, &scales)
                        })
                        .map_err(|e| format!("read_kv_range: {side} int8 dequantize failed: {e}"))
                };
                (dequantize(&k_q, &k_s, "K")?, dequantize(&v_q, &v_s, "V")?)
            }
            // unreachable due to the early dtype guard above
            other => {
                return Err(format!(
                    "read_kv_range: unreachable cache dtype {other:?} after early guard"
                ));
            }
        };
        let array_build_ms = array_build_start.map(elapsed_ms);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged_kv read_kv_range layer={} start_pos={} num_tokens={} \
                 block_count={} block_size={} read_blocks_ms={:.1} unpack_ms={:.1} \
                 array_build_ms={:.1} elapsed_ms={:.1}",
                layer_idx,
                start_pos,
                num_tokens,
                block_ids.len(),
                block_size,
                read_blocks_ms.unwrap_or(0.0),
                unpack_ms.unwrap_or(0.0),
                array_build_ms.unwrap_or(0.0),
                trace_start.map(elapsed_ms).unwrap_or(0.0)
            ));
        }
        Ok((k_arr, v_arr))
    }

    /// Register the request's FULL blocks in the prefix cache so future
    /// requests with the same prompt prefix can reuse them. Call once
    /// per request, after generation finishes (success path only — do
    /// NOT call on error/abort).
    ///
    /// Only fully-formed blocks are registered (partial trailing block is
    /// not eligible). `extra_keys` is the same value the caller passed to
    /// `find_cached_prefix`; it MUST match for future cross-request
    /// reuse to work.
    ///
    /// ## `cache_salt`
    ///
    /// `cache_salt` is mixed into the FIRST block's hash only when it is
    /// non-zero. Pass `0` for "no salt" (the sentinel). The first-block-only
    /// semantics align with vLLM
    /// (`vllm/v1/core/kv_cache_utils.py:521-531`). The salt the caller
    /// uses here MUST match the salt a future `find_cached_prefix` passes
    /// for the lookup to hit at block 0 (and therefore at all) —
    /// different salts isolate the prefix cache by tenant.
    ///
    /// Returns the number of blocks actually registered. Normally equals
    /// the number of full blocks covered by `request_tokens`; may be
    /// smaller if a hash collision in the middle of the chain caused
    /// `BlockAllocator::cache_full_blocks` to abort partway through.
    /// Callers can treat any value as success — the adapter has done what
    /// it can; subsequent lookups simply miss past the abort point and
    /// trigger fresh prefill, which is correct.
    ///
    /// ## Refcount semantics
    ///
    /// `BlockAllocator::register_prefix` now manages the prefix-cache's
    /// logical reference internally — it `incref`s on a genuine insertion
    /// and `decref`s on every removal path (a take by `allocate`, Case 1
    /// stale-alias displacement). The adapter does NOT need to manually
    /// `incref` the request's blocks before registration: registering
    /// takes the cache's reference, and `release_request()` releases
    /// only the request's own reference, leaving the cache's reference
    /// behind. After release each registered block lands at `ref_count
    /// >= 1`, surviving until a take by `allocate` drives it back to 0.
    /// Ownership of the cache's reference lives in the allocator itself, so
    /// the eviction path is the sole releaser — the adapter never holds a
    /// manual incref that could orphan a block at `ref_count=1`.
    ///
    /// ## Idempotency
    ///
    /// Idempotent within a single request: subsequent calls after the
    /// first one return `Ok(0)` without side effects, regardless of
    /// whether the first call registered every block or aborted partway.
    /// The flag is reset by `reset_for_new_request` and `release_request`.
    /// Partial registration is not retryable from the adapter's side
    /// (the chain breakage isn't recoverable without freeing some blocks
    /// first), so we set `already_registered = true` even when the
    /// allocator returned a partial count — the call ran, the adapter
    /// has done what it can.
    pub fn register_full_blocks_for_reuse(
        &mut self,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<u32, String> {
        self.register_full_blocks_for_reuse_inner(extra_keys, cache_salt, true)
    }

    fn register_full_blocks_for_reuse_inner(
        &mut self,
        extra_keys: &[u64],
        cache_salt: u64,
        capture_cold: bool,
    ) -> Result<u32, String> {
        self.register_full_blocks_for_reuse_with_keys_inner(
            PrefixKeys::Uniform(extra_keys),
            cache_salt,
            capture_cold,
        )
    }

    /// Count the leading prefix of `blocks` containing no quarantined physical
    /// block IDs so no unfenced/quarantined block can ever be published into
    /// `BlockAllocator`'s prefix cache (or SSD cold tier) from any caller.
    fn clean_prefix_block_count(&self, blocks: &[Arc<PhysicalBlock>]) -> usize {
        if self.quarantined_block_ids.is_empty() {
            blocks.len()
        } else {
            blocks
                .iter()
                .position(|block| self.quarantined_block_ids.contains(&block.block_id))
                .unwrap_or(blocks.len())
        }
    }

    fn register_full_blocks_for_reuse_with_keys_inner(
        &mut self,
        keys: PrefixKeys<'_>,
        cache_salt: u64,
        capture_cold: bool,
    ) -> Result<u32, String> {
        let (op, cache_op, trace_label, invariant_suffix) = match keys {
            PrefixKeys::Uniform(_) => (
                "register_full_blocks_for_reuse",
                "cache_full_blocks",
                "uniform",
                " See find_cached_prefix doc.",
            ),
            PrefixKeys::PerBlock(_) => (
                "register_full_blocks_for_reuse_per_block",
                "cache_full_blocks_per_block",
                "per_block",
                "",
            ),
        };
        self.bind_request_cache_salt(cache_salt, op)?;
        // Never publish blocks computed on top of a prefix whose out-of-pool
        // half nobody established — that would hand the same unsound resume
        // point to every later request.
        self.ensure_aux_prefix_primed(op)?;
        // Idempotent: subsequent calls within the same request are no-ops.
        if self.already_registered {
            return Ok(0);
        }

        self.eval_pending_pool_writes()?;

        let block_table = self
            .block_table
            .as_ref()
            .ok_or_else(|| format!("{op} called before reset_for_new_request"))?;

        // Belt-and-suspenders invariant check: `request_tokens` must hold
        // EVERY token in the request (cached prefix + suffix), not just
        // the suffix. `find_cached_prefix` seeds the prefix automatically
        // and `record_tokens` appends — so under correct API usage these
        // are always in lockstep with `block_table.num_tokens()`. A
        // mismatch indicates a model integration bug (e.g. bypassing
        // `record_tokens` and writing to `block_table` directly), and
        // proceeding would publish a subtly wrong cache entry hashed
        // against the wrong tokens. Catch it with a clear error.
        let expected_tokens = block_table.num_tokens() as usize;
        if self.request_tokens.len() != expected_tokens {
            return Err(format!(
                "{op} invariant violation: request_tokens.len() == {} but block_table.num_tokens() == {}. \
                 The caller must record_tokens() all tokens (cached prefix + new suffix) before registering.{invariant_suffix}",
                self.request_tokens.len(),
                expected_tokens,
            ));
        }

        // Only count blocks fully covered by the recorded tokens; the
        // BlockAllocator caches per-block, so the trailing partial block
        // (if any) cannot be registered until it's filled.
        let block_size_us = self.block_size as usize;
        if block_size_us == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let num_full_blocks = self.request_tokens.len() / block_size_us;
        if num_full_blocks == 0 {
            return Ok(0);
        }

        // Take only the first `num_full_blocks` from the table — there may
        // be a trailing under-filled block beyond this — and stop strictly
        // before the first quarantined physical block so unfenced KV can never
        // be published into the hot prefix cache or SSD cold tier.
        let full_blocks = &block_table.blocks()[..num_full_blocks.min(block_table.num_blocks())];
        let clean_blocks = self.clean_prefix_block_count(full_blocks);
        let blocks_slice = &full_blocks[..clean_blocks];
        let actual_blocks_to_register = blocks_slice.len();
        if actual_blocks_to_register == 0 {
            return Ok(0);
        }

        if let PrefixKeys::PerBlock(extra_keys_per_block) = keys
            && extra_keys_per_block.len() < actual_blocks_to_register
        {
            return Err(format!(
                "register_full_blocks_for_reuse_per_block: extra_keys_per_block has {} \
                 entries but {} blocks need registration. The caller must size the per-\
                 block vec to the registered-block count (typically the result of \
                 compute_per_block_image_extra_keys with num_blocks=block_table.num_blocks()).",
                extra_keys_per_block.len(),
                actual_blocks_to_register,
            ));
        }

        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;

        let registered = guard
            .cache_full_blocks_with_keys(
                &self.request_tokens[..actual_blocks_to_register * block_size_us],
                blocks_slice,
                self.block_size,
                keys,
                cache_salt,
            )
            .map_err(|e| format!("{cache_op} failed: {e}"))?;

        // Release the shared allocator before the cold-tier capture below:
        // `capture_and_enqueue` blits every layer's block bytes off Metal,
        // and holding the lock across that would serialize other requests.
        // The blocks stay pinned by this request's own references until
        // `release_request`, so dropping the lock cannot race an eviction.
        drop(guard);

        // Persist the same chain to the SSD cold tier (see
        // [`ColdTierWalk::capture_chain`]).
        if capture_cold
            && let Some(cold) = self.cold_tier.as_ref()
            && !cold.state_only()
        {
            let outcome = ColdTierWalk {
                cold,
                pool: &self.layer_kv_pool,
                allocator: &self.allocator,
                block_size: self.block_size,
                held: self.held_blocks(),
            }
            .capture_chain(
                &self.request_tokens,
                blocks_slice,
                cache_salt,
                self.cold_capture_budget,
                |i| keys.get(i),
            );
            cold_tier::trace_cold_capture_walk(trace_label, outcome, self.cold_capture_budget);
            self.cold_capture = outcome;
        }

        // Mark registered ONLY on the success path so an Err leaves
        // already_registered == false (callers may retry / move on, and a
        // future correct call should still be able to do the work). A
        // partial-count success still flips the flag — the chain breakage
        // is not recoverable without releasing blocks first, and a retry
        // would just re-run the same partial registration.
        self.already_registered = true;
        // Cast usize → u32: registered is bounded by blocks_slice.len()
        // (≤ num_full_blocks), which is bounded by allocator capacity —
        // far below u32::MAX in any realistic deployment.
        Ok(registered as u32)
    }

    /// Activate and publish one logical request, selecting whether its full
    /// hot-prefix chain is also offered to the SSD writer.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn register_full_blocks_for_reuse_for(
        &mut self,
        seq_id: SeqId,
        extra_keys: &[u64],
        cache_salt: u64,
        capture_cold: bool,
    ) -> Result<u32, String> {
        self.register_full_blocks_for_reuse_for_inner(seq_id, extra_keys, cache_salt, capture_cold)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn register_full_blocks_for_reuse_for(
        &mut self,
        seq_id: SeqId,
        extra_keys: &[u64],
        cache_salt: u64,
        capture_cold: bool,
    ) -> Result<u32, String> {
        self.register_full_blocks_for_reuse_for_inner(seq_id, extra_keys, cache_salt, capture_cold)
    }

    fn register_full_blocks_for_reuse_for_inner(
        &mut self,
        seq_id: SeqId,
        extra_keys: &[u64],
        cache_salt: u64,
        capture_cold: bool,
    ) -> Result<u32, String> {
        self.activate_request(seq_id)?;
        self.register_full_blocks_for_reuse_inner(extra_keys, cache_salt, capture_cold)
    }

    /// Per-block-extra_keys variant of
    /// [`Self::register_full_blocks_for_reuse`].
    ///
    /// Each block in the request's block_table is registered with its own
    /// `extra_keys` vector (`extra_keys_per_block[n]`). The contract is
    /// otherwise identical to the uniform variant (idempotency, partial-
    /// success semantics, refcount handling).
    ///
    /// `extra_keys_per_block.len()` must be at least the number of full
    /// blocks the request covers (`request_tokens.len() / block_size`).
    /// Pass an all-empty per-block vec for text-only requests — the result
    /// is bit-equal to `register_full_blocks_for_reuse(&[], cache_salt)`
    /// (when called with the same `cache_salt`).
    ///
    /// Multimodal cache isolation: callers building per-block
    /// image hashes via [`compute_per_block_image_extra_keys`] thread the
    /// result here so the registered cache entries are isolated by image
    /// content.
    ///
    /// ## `cache_salt`
    ///
    /// `cache_salt` is mixed into the FIRST block's hash only when it is
    /// non-zero. Pass `0` for "no salt" (the sentinel). The first-block-only
    /// semantics align with vLLM
    /// (`vllm/v1/core/kv_cache_utils.py:521-531`). The salt used here
    /// must match the salt a future `find_cached_prefix_per_block` passes
    /// for the lookup to hit — different salts isolate the prefix cache
    /// by tenant.
    pub fn register_full_blocks_for_reuse_per_block(
        &mut self,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<u32, String> {
        self.register_full_blocks_for_reuse_with_keys_inner(
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            true,
        )
    }

    /// Registers the active request's full blocks below row `upto` in the
    /// prefix cache while the request runs on (Splash
    /// `Cache::publishCommittedBlocks` after each prefill command), so a
    /// state published on them outlives an abort. A block registered before
    /// is a no-op for the cache, and the turn's finalize registers every
    /// block again: the request's registration latch is left alone, and no
    /// cold capture runs. Returns nothing: the count re-walks from block 0.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn register_committed_blocks(
        &mut self,
        upto: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<(), String> {
        self.register_committed_blocks_inner(upto, extra_keys_per_block, cache_salt)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn register_committed_blocks(
        &mut self,
        upto: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<(), String> {
        self.register_committed_blocks_inner(upto, extra_keys_per_block, cache_salt)
    }

    fn register_committed_blocks_inner(
        &mut self,
        upto: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<(), String> {
        const OP: &str = "register_committed_blocks";
        self.bind_request_cache_salt(cache_salt, OP)?;
        self.ensure_aux_prefix_primed(OP)?;
        self.eval_pending_pool_writes()?;
        let block_table = self
            .block_table
            .as_ref()
            .ok_or_else(|| format!("{OP} called before reset_for_new_request"))?;
        if self.request_tokens.len() != block_table.num_tokens() as usize {
            return Err(format!(
                "{OP} invariant violation: request_tokens.len() == {} but block_table.num_tokens() == {}",
                self.request_tokens.len(),
                block_table.num_tokens(),
            ));
        }
        let block_size = self.block_size as usize;
        if block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let blocks = upto.min(self.request_tokens.len()) / block_size;
        let blocks = blocks.min(block_table.num_blocks());
        let blocks = self.clean_prefix_block_count(&block_table.blocks()[..blocks]);
        if blocks == 0 {
            return Ok(());
        }
        if extra_keys_per_block.len() < blocks {
            return Err(format!(
                "{OP}: extra_keys_per_block has {} entries for {blocks} blocks",
                extra_keys_per_block.len()
            ));
        }
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        guard
            .cache_full_blocks_with_keys(
                &self.request_tokens[..blocks * block_size],
                &block_table.blocks()[..blocks],
                self.block_size,
                PrefixKeys::PerBlock(extra_keys_per_block),
                cache_salt,
            )
            .map_err(|e| format!("{OP} failed: {e}"))?;
        drop(guard);
        Ok(())
    }

    /// Incrementally register committed full blocks up to `upto_tokens` against
    /// `expected_hashes` under a single `BlockAllocator` lock, verifying every
    /// ancestor block's cached identity before registering any uncached suffix.
    ///
    /// When `extra_keys_per_block` is empty, registers using
    /// `PrefixKeys::Uniform(&[])` with zero per-block heap allocation.
    pub fn register_committed_blocks_with_chain(
        &mut self,
        upto_tokens: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        expected_hashes: &[u64],
    ) -> Result<mlx_paged_attn::ChainRegistration, String> {
        const OP: &str = "register_committed_blocks_with_chain";
        self.bind_request_cache_salt(cache_salt, OP)?;
        self.ensure_aux_prefix_primed(OP)?;
        self.eval_pending_pool_writes()?;
        let block_table = self
            .block_table
            .as_ref()
            .ok_or_else(|| format!("{OP} called before reset_for_new_request"))?;
        if self.request_tokens.len() != block_table.num_tokens() as usize {
            return Err(format!(
                "{OP} invariant violation: request_tokens.len() == {} but block_table.num_tokens() == {}",
                self.request_tokens.len(),
                block_table.num_tokens(),
            ));
        }
        let block_size = self.block_size as usize;
        if block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let blocks = upto_tokens / block_size;
        if blocks == 0 {
            return Ok(mlx_paged_attn::ChainRegistration::Registered { all_owned: true });
        }
        let required_tokens = blocks
            .checked_mul(block_size)
            .ok_or_else(|| format!("{OP}: block token count overflow"))?;
        if required_tokens > self.request_tokens.len() {
            return Err(format!(
                "{OP}: upto_tokens ({upto_tokens}) requires {required_tokens} tokens, but request_tokens has {}",
                self.request_tokens.len()
            ));
        }
        if blocks > block_table.num_blocks() {
            return Err(format!(
                "{OP}: upto_tokens ({upto_tokens}) requires {blocks} blocks, but block_table has {}",
                block_table.num_blocks()
            ));
        }
        if self.clean_prefix_block_count(&block_table.blocks()[..blocks]) < blocks {
            return Err(format!(
                "{OP}: refusing to publish quarantined physical block(s) into the prefix cache"
            ));
        }
        if expected_hashes.len() < blocks {
            return Err(format!(
                "{OP}: expected_hashes has {} entries for {blocks} blocks",
                expected_hashes.len()
            ));
        }
        let keys = if extra_keys_per_block.is_empty() {
            PrefixKeys::Uniform(&[])
        } else {
            if extra_keys_per_block.len() < blocks {
                return Err(format!(
                    "{OP}: extra_keys_per_block has {} entries for {blocks} blocks",
                    extra_keys_per_block.len()
                ));
            }
            PrefixKeys::PerBlock(extra_keys_per_block)
        };
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        guard
            .cache_full_blocks_with_chain(
                &self.request_tokens[..required_tokens],
                &block_table.blocks()[..blocks],
                self.block_size,
                keys,
                cache_salt,
                &expected_hashes[..blocks],
            )
            .map_err(|e| format!("{OP} failed: {e}"))
    }

    /// Incrementally register committed full blocks below row `upto` for
    /// `seq_id` (active or parked), continuing from `out_chain` in O(1) per
    /// newly completed block without disturbing which sequence is currently
    /// active on the adapter and without releasing or clobbering other
    /// sequences.
    ///
    /// When `extra_keys_per_block` is empty, registers using
    /// `PrefixKeys::Uniform(&[])` with zero per-block heap allocation.
    pub(crate) fn register_committed_blocks_from_for(
        &mut self,
        seq_id: SeqId,
        upto: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        out_chain: &mut Vec<u64>,
        cursor_removal_epoch: &mut u64,
    ) -> Result<(), String> {
        const OP: &str = "register_committed_blocks_from_for";
        if self.active_seq == Some(seq_id) {
            return self.register_committed_blocks_from(
                upto,
                extra_keys_per_block,
                cache_salt,
                out_chain,
                cursor_removal_epoch,
            );
        }
        if !self.requests.contains_key(&seq_id) {
            return Err(format!("{OP}: unknown paged request {seq_id}"));
        }
        let prev = self.active_seq;
        self.activate_request(seq_id)?;
        let res = self.register_committed_blocks_from(
            upto,
            extra_keys_per_block,
            cache_salt,
            out_chain,
            cursor_removal_epoch,
        );
        match prev {
            Some(prev_seq) => {
                let _ = self.activate_request(prev_seq);
            }
            None => {
                let _ = self.park_active_request();
            }
        }
        res
    }

    fn register_committed_blocks_from(
        &mut self,
        upto: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        out_chain: &mut Vec<u64>,
        cursor_removal_epoch: &mut u64,
    ) -> Result<(), String> {
        const OP: &str = "register_committed_blocks_from";
        self.bind_request_cache_salt(cache_salt, OP)?;
        self.ensure_aux_prefix_primed(OP)?;
        self.eval_pending_pool_writes()?;
        let block_table = self
            .block_table
            .as_ref()
            .ok_or_else(|| format!("{OP} called before reset_for_new_request"))?;
        if self.request_tokens.len() != block_table.num_tokens() as usize {
            return Err(format!(
                "{OP} invariant violation: request_tokens.len() == {} but block_table.num_tokens() == {}",
                self.request_tokens.len(),
                block_table.num_tokens(),
            ));
        }
        let block_size = self.block_size as usize;
        if block_size == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let blocks =
            (upto.min(self.request_tokens.len()) / block_size).min(block_table.num_blocks());
        let blocks = self.clean_prefix_block_count(&block_table.blocks()[..blocks]);
        if blocks == 0 {
            out_chain.clear();
            *cursor_removal_epoch = 0;
            return Ok(());
        }
        let keys = if extra_keys_per_block.is_empty() {
            PrefixKeys::Uniform(&[])
        } else {
            if extra_keys_per_block.len() < blocks {
                return Err(format!(
                    "{OP}: extra_keys_per_block has {} entries for {blocks} blocks",
                    extra_keys_per_block.len()
                ));
            }
            PrefixKeys::PerBlock(extra_keys_per_block)
        };
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        guard
            .cache_full_blocks_from(
                &self.request_tokens[..blocks * block_size],
                &block_table.blocks()[..blocks],
                self.block_size,
                keys,
                cache_salt,
                out_chain,
                cursor_removal_epoch,
            )
            .map_err(|e| format!("{OP} failed: {e}"))?;
        drop(guard);
        Ok(())
    }

    /// Release this request's block references. Decrefs every block in
    /// the block_table. Blocks with refcount > 0 (still referenced by
    /// the prefix cache or another in-flight request) survive; blocks
    /// at refcount 0 return to the free pool.
    ///
    /// Call exactly once per request, in the cleanup path (success or
    /// failure). Subsequent operations on this adapter require
    /// `reset_for_new_request` first. Calling twice in a row is a no-op
    /// (second call sees `block_table == None`).
    ///
    /// Returns the number of block Arc references that were freed (i.e.
    /// the number of blocks in the table at release time).
    /// Drop all lazy `prefill_workspaces` handles so an aborted prefill/verify
    /// graph cannot be replayed by a subsequent peer reusing freed blocks.
    pub(crate) fn clear_prefill_workspace(&mut self) {
        for slot in &mut self.prefill_workspaces {
            *slot = None;
        }
    }

    pub fn release_request(&mut self) -> Result<u32, String> {
        // A failed turn leaves workspaces lazy on its abandoned attention
        // graph and pool writes; the next launch would evaluate that graph.
        // Splash `AttentionPartials` is plain scratch with no graph.
        self.clear_prefill_workspace();
        if let Some(seq_id) = self.active_seq {
            self.clear_refusal(seq_id);
        }
        if self.block_table.is_none() {
            // Idempotent release is also the last-resort cleanup path after a
            // partially failed lifecycle transition. Never let graph arrays or
            // request-shaped metadata outlive the request table they describe.
            self.first_unpruned_swa_block = 0;
            self.meta.invalidate(MetadataClear::ActiveRequest);
            return Ok(0);
        }

        let null_id = self.null_block.as_ref().map(|block| block.block_id);

        // Acquire the allocator before taking `block_table`. If locking fails,
        // the live request remains intact and a caller can still inspect or
        // retry its cleanup; only graph-native views are cleared because they
        // must not survive a failed release boundary.
        let allocator = Arc::clone(&self.allocator);
        let mut guard = match allocator.lock() {
            Ok(guard) => guard,
            Err(error) => {
                self.meta.invalidate(MetadataClear::ActiveRequest);
                return Err(format!("BlockAllocator mutex poisoned: {error}"));
            }
        };
        let released_table = self.block_table.take().ok_or_else(|| {
            "release_request table remained present while allocator was locked".to_string()
        })?;
        let turn_end = self
            .active_seq
            .and_then(|seq_id| self.turn_end_stamps.remove(&seq_id));
        let count = if let Some(null_id) = null_id {
            guard.free_batch_at(
                released_table
                    .blocks()
                    .iter()
                    .filter(|block| block.block_id != null_id)
                    .map(AsRef::as_ref),
                turn_end,
            )
        } else {
            guard.free_batch_at(released_table.blocks().iter().map(AsRef::as_ref), turn_end)
        };
        drop(guard);
        drop(released_table);
        self.active_seq = None;

        self.first_unpruned_swa_block = 0;
        self.cached_token_count = 0;
        self.request_tokens.clear();
        self.restored_sidecar = None;
        // The request that carried the obligation is gone.
        self.aux_prefix_unbacked = false;
        self.cold_capture = ColdCaptureOutcome::default();
        self.meta.request.prefill_attention_inputs_cache = None;
        self.meta.invalidate(MetadataClear::ActiveRequest);
        // Defense-in-depth: clear the registration flag so a subsequent
        // reset_for_new_request → register flow on this adapter works
        // even if the caller skips the explicit reset.
        self.already_registered = false;
        self.prefix_lookup_done = false;
        Ok(count)
    }

    /// Release exactly one logical request, leaving every other row live.
    pub fn release_request_for(&mut self, seq_id: SeqId) -> Result<u32, String> {
        self.clear_refusal(seq_id);
        if self.active_seq != Some(seq_id) && !self.requests.contains_key(&seq_id) {
            return Ok(0);
        }
        self.activate_request(seq_id)?;
        self.release_request()
    }

    /// Release every logical request owned by this adapter.
    pub fn release_all_requests(&mut self) -> Result<u32, String> {
        self.clear_prefill_workspace();
        self.meta.invalidate(MetadataClear::RaggedInputs);
        let mut released = 0u32;
        if self.active_seq.is_some() {
            released = released
                .checked_add(self.release_request()?)
                .ok_or_else(|| "release_all_requests block count overflow".to_string())?;
        }
        while let Some(&seq_id) = self.requests.keys().next() {
            self.activate_request(seq_id)?;
            released = released
                .checked_add(self.release_request()?)
                .ok_or_else(|| "release_all_requests block count overflow".to_string())?;
        }
        Ok(released)
    }

    /// Hard reset for an EXPLICIT session reset
    /// (`engine::backend::ResetScope::Command`).
    ///
    /// [`Self::release_request`] alone is NOT a cold reset: full blocks the
    /// request registered stay content-addressed in the shared
    /// [`BlockAllocator`]'s prefix cache, so the next same-prompt turn
    /// takes the prefix-hit suffix-prefill path instead of a cold
    /// full-prompt prefill. The two paths reduce bf16 in different orders,
    /// which can flip a greedy near-tie — making reset-then-rerun diverge
    /// from a fresh session even though the reset's contract promises a
    /// fully cold state (observed flip: "says," vs "said" at token ~6 on the
    /// lfm2.5-1.2b checkpoint).
    ///
    /// Releases every live request owned by this adapter AND purges every
    /// prefix-cache entry from the allocator via
    /// [`BlockAllocator::purge_prefix_cache`]. Returns the total number of
    /// request block references released.
    ///
    /// NOTE: the allocator may be shared by multiple adapters; purged
    /// entries vanish for every tenant (blocks still referenced by another
    /// live request stay allocated but lose their cache registration).
    /// Every current integration constructs a dedicated allocator per
    /// model instance, so this is theoretical today. Turn-internal resets
    /// (`ResetScope::PrefixMiss`) must keep calling `release_request` only
    /// — cross-request block reuse after a history miss is the paged
    /// design's entire point.
    pub fn release_request_and_purge_prefix_cache(&mut self) -> Result<u32, String> {
        let released = self.release_all_requests()?;
        let quarantine_sync = if self.quarantined_blocks.is_empty() {
            Ok(())
        } else {
            synchronize_gpu_streams_checked("paged_kv_quarantine_release")
        };
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        if quarantine_sync.is_ok() && !self.quarantined_blocks.is_empty() {
            self.quarantined_block_ids.clear();
            for block in std::mem::take(&mut self.quarantined_blocks) {
                guard.free(block);
            }
        }
        guard.purge_prefix_cache();
        drop(guard);
        // Purging the hot prefix cache does not touch the SSD cold tier, so
        // arm a one-shot suppressor: the next lookup must NOT restore the
        // just-cleared prefix from disk (see `suppress_cold_restore_once`).
        self.suppress_cold_restore_once = true;
        self.clear_native_graph_state();
        match quarantine_sync {
            Ok(()) => {
                self.gpu_sync_faulted = false;
                self.non_quarantine_sync_faulted = false;
                Ok(released)
            }
            Err(err) => {
                self.gpu_sync_faulted = true;
                Err(format!(
                    "paged KV cache purge could not release {} quarantined block(s): {}",
                    self.quarantined_blocks.len(),
                    err.reason
                ))
            }
        }
    }

    /// True when one or more physical blocks are pinned in quarantine awaiting
    /// a successful checked GPU stream drain.
    pub fn has_quarantined_blocks(&self) -> bool {
        !self.quarantined_blocks.is_empty()
    }

    /// Attempt to drain all GPU streams and release any quarantined physical
    /// blocks back to the [`BlockAllocator`].
    ///
    /// Fast-paths immediately with `Ok(0)` (zero GPU sync, zero lock) when no
    /// blocks are quarantined. On a successful checked drain of all GPU
    /// streams, frees every quarantined block, clears `quarantined_block_ids`,
    /// and restores `gpu_sync_faulted` to `non_quarantine_sync_faulted`. On
    /// drain failure, keeps all pins intact and keeps `gpu_sync_faulted = true`.
    pub fn try_recover_quarantined_blocks(&mut self) -> Result<usize, String> {
        if self.quarantined_blocks.is_empty() {
            return Ok(0);
        }
        if let Err(err) = synchronize_gpu_streams_checked("paged_kv_quarantine_recovery") {
            self.gpu_sync_faulted = true;
            return Err(format!(
                "paged KV quarantine recovery GPU sync failed ({} block(s) still pinned): {}",
                self.quarantined_blocks.len(),
                err.reason
            ));
        }
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        self.quarantined_block_ids.clear();
        let blocks = std::mem::take(&mut self.quarantined_blocks);
        let freed = blocks.len();
        for block in blocks {
            guard.free(block);
        }
        drop(guard);
        self.gpu_sync_faulted = self.non_quarantine_sync_faulted;
        Ok(freed)
    }

    /// Clear the one-shot cold-restore suppressor armed by
    /// [`Self::release_request_and_purge_prefix_cache`]. Used when restoring a
    /// held state tier after load-time warmup (`reset=1`) so the scratch warmup
    /// reset never suppresses the first real post-load SSD restore.
    pub(crate) fn clear_suppress_cold_restore_once(&mut self) {
        self.suppress_cold_restore_once = false;
    }

    fn record_gpu_sync_fault(&mut self) {
        self.gpu_sync_faulted = true;
        self.non_quarantine_sync_faulted = true;
        self.gpu_sync_fault_epoch = self.gpu_sync_fault_epoch.wrapping_add(1);
    }

    fn record_quarantine_sync_fault(&mut self) {
        self.gpu_sync_faulted = true;
        self.gpu_sync_fault_epoch = self.gpu_sync_fault_epoch.wrapping_add(1);
    }

    pub(crate) fn mark_quarantine_sync_faulted(&mut self) {
        self.record_quarantine_sync_fault();
    }

    pub(crate) fn is_gpu_sync_faulted(&self) -> bool {
        self.gpu_sync_faulted
    }

    pub(crate) fn gpu_sync_fault_epoch(&self) -> u64 {
        self.gpu_sync_fault_epoch
    }

    pub fn mark_gpu_sync_faulted(&mut self) {
        self.record_gpu_sync_fault();
    }

    /// Finish the current turn but keep the request's live state in the
    /// adapter so the next turn can build directly on top of it (without
    /// going through the prefix-cache lookup, which only registers FULL
    /// blocks and so would silently drop the trailing partial block's K/V).
    ///
    /// ## `cache_salt`
    ///
    /// `cache_salt` is mixed into the FIRST block's hash only when it is
    /// non-zero. Pass `0` for "no salt" (the sentinel). The first-block-only
    /// semantics align with vLLM
    /// (`vllm/v1/core/kv_cache_utils.py:521-531`). The salt used here
    /// must match the salt a future `find_cached_prefix` (in another
    /// session) passes for cross-request prefix reuse to hit; different
    /// salts isolate the cache by tenant.
    ///
    /// Behaves like [`Self::register_full_blocks_for_reuse`] — i.e. it
    /// publishes any full blocks the request has accumulated to the
    /// cross-request prefix cache so a *different* session that shares the
    /// same prefix can still hit them — but does NOT call
    /// [`Self::release_request`]. The block_table, the recorded
    /// `request_tokens`, and (crucially) the partial trailing block's K/V
    /// stay live in the pool. The flag `already_registered` is set so a
    /// later [`Self::continue_turn`] call clears it before the next
    /// turn's registration runs.
    ///
    /// ## Session-level lifecycle
    ///
    /// The two-method (`finalize_turn_keep_live`, [`Self::continue_turn`])
    /// pair extends the original per-request lifecycle into a per-session
    /// lifecycle:
    ///
    /// 1. Session start: [`Self::reset_for_new_request`] → typical turn 1
    ///    (find_cached_prefix → allocate_suffix_blocks → record_tokens →
    ///    forward).
    /// 2. End of every successful turn except the last:
    ///    `finalize_turn_keep_live(extra_keys, cache_salt)`. The
    ///    block_table / token list / partial-block K/V stay live.
    /// 3. Continuation turn: [`Self::continue_turn`] (instead of
    ///    `reset_for_new_request` + `find_cached_prefix`). Allocates any
    ///    new suffix blocks; ready for `record_tokens` + forward.
    /// 4. Session end (or any error / image-change / explicit reset):
    ///    `release_request` to drop all per-session state.
    ///
    /// ## Why this fixes the cross-turn divergence bug
    ///
    /// Turn 1's last full block + a trailing partial block hold the live
    /// sequential-decode K/V. The flat path keeps both in `cached_kv_keys`
    /// and continues from token N+1 with sequential decode on turn 2. The
    /// paged path's `register_full_blocks_for_reuse` only publishes the
    /// FULL blocks; the partial block is dropped on `release_request`. On
    /// turn 2 the paged path's `find_cached_prefix` recovers the
    /// registered full blocks but has to re-prefill the partial-block
    /// span via parallel SDPA. BF16 reduction order in parallel prefill
    /// differs from sequential decode → argmax flips → token streams
    /// diverge. Keeping the partial block live across turns eliminates the
    /// re-prefill: turn 2 picks up exactly where turn 1 left off.
    pub fn finalize_turn_keep_live(
        &mut self,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<u32, String> {
        self.ensure_aux_prefix_primed("finalize_turn_keep_live")?;
        // Idempotent like `register_full_blocks_for_reuse`: subsequent
        // calls within the same turn return Ok(0) without side effects.
        // This intentionally mirrors the registration-half's idempotency
        // contract so callers can safely retry the finalize on a partial
        // failure (the caller flow becomes: forward → finalize_turn_keep_live;
        // a duplicate finalize after an error path doesn't double-register).
        if self.already_registered {
            self.meta.invalidate(MetadataClear::AttentionInputs);
            return Ok(0);
        }
        // Reuse `register_full_blocks_for_reuse`'s implementation for the
        // registration half; the only difference is that we do NOT call
        // `release_request` after it.
        let result = self.register_full_blocks_for_reuse(extra_keys, cache_salt);
        self.meta.invalidate(MetadataClear::AttentionInputs);
        if result.is_ok() {
            self.stamp_turn_end();
        }
        result
    }

    /// Per-block-extra_keys variant of [`Self::finalize_turn_keep_live`].
    ///
    /// Same session-continuation semantics — registers full blocks for
    /// cross-request prefix reuse without calling `release_request`, so
    /// the partial trailing block's K/V stays live across the turn
    /// boundary. The difference vs. the uniform variant: each block is
    /// hashed with its own `extra_keys_per_block[n]`, isolating the cache
    /// by per-block content (multimodal).
    ///
    /// Pass an all-empty per-block vec to get behavior bit-equal to
    /// `finalize_turn_keep_live(&[], cache_salt)` (when called with the
    /// same `cache_salt`).
    ///
    /// ## `cache_salt`
    ///
    /// `cache_salt` is mixed into the FIRST block's hash only when it is
    /// non-zero. Pass `0` for "no salt" (the sentinel). The first-block-only
    /// semantics align with vLLM
    /// (`vllm/v1/core/kv_cache_utils.py:521-531`). The salt used here
    /// must match the salt a future `find_cached_prefix_per_block` (in
    /// another session) passes for cross-request prefix reuse to hit;
    /// different salts isolate the cache by tenant.
    pub fn finalize_turn_keep_live_per_block(
        &mut self,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<u32, String> {
        self.ensure_aux_prefix_primed("finalize_turn_keep_live_per_block")?;
        if self.already_registered {
            self.meta.invalidate(MetadataClear::AttentionInputs);
            return Ok(0);
        }
        let result =
            self.register_full_blocks_for_reuse_per_block(extra_keys_per_block, cache_salt);
        self.meta.invalidate(MetadataClear::AttentionInputs);
        if result.is_ok() {
            self.stamp_turn_end();
        }
        result
    }

    /// Continue the current session with a new turn whose full prompt
    /// strictly extends the recorded `request_tokens`. Allocates blocks
    /// for any growth beyond what the live block_table currently covers
    /// and clears the `already_registered` / `prefix_lookup_done` flags
    /// so the next turn's `record_tokens` / `register_full_blocks_for_reuse`
    /// run cleanly.
    ///
    /// ## Pre-conditions
    ///
    /// - The adapter must be in "live but registered" state — i.e. the
    ///   prior turn ended via [`Self::finalize_turn_keep_live`] (NOT
    ///   `release_request`). Otherwise the partial-block K/V the caller
    ///   wants to reuse simply isn't there. Returns Err on violation.
    /// - `prompt_tokens` MUST start with `self.request_tokens`. If it
    ///   doesn't, the live cache state is incompatible with the new turn
    ///   and the caller should `release_request` + `reset_for_new_request`
    ///   instead. Returns Err on violation rather than silently grafting
    ///   a divergent prefix into the live block table (which would
    ///   produce wrong logits).
    /// - `total_budget` is the same budget passed to
    ///   `allocate_suffix_blocks` on a fresh request: the total number of
    ///   logical tokens that prefill needs covered up front. With lazy
    ///   decode allocation (`record_tokens` grows the block table on
    ///   demand) callers should pass `prompt_tokens.len()` — i.e. the
    ///   total prompt length — and decode allocates further blocks
    ///   on-demand. Pre-reserving `prompt_len + max_new_tokens` is no
    ///   longer required.
    ///
    /// ## Returns
    ///
    /// `(prior_token_count, newly_allocated_blocks)`:
    /// - `prior_token_count`: the number of tokens already in
    ///   `request_tokens` BEFORE this call. Equivalent to the
    ///   `cached_prefix_len` the model's prefill loop expects (the position
    ///   at which fresh `record_tokens` begins).
    /// - `newly_allocated_blocks`: number of fresh blocks added by this
    ///   call (analogue to `allocate_suffix_blocks`'s return).
    ///
    /// ## Token-recording contract
    ///
    /// On return, `request_tokens` is unchanged — the caller still feeds
    /// new tokens (suffix beyond the prior turn) through `record_tokens`
    /// and the forward path, exactly like the post-`find_cached_prefix`
    /// flow. We do NOT seed the new prompt's tokens here because the
    /// adapter already holds the prior turn's recorded tokens; the
    /// prompt extension is purely additive.
    pub fn continue_turn(
        &mut self,
        prompt_tokens: &[u32],
        total_budget: u32,
    ) -> Result<(u32, u32), String> {
        // Adapter must be live AND registered — otherwise the partial
        // block K/V that this method exists to preserve isn't there.
        if self.block_table.is_none() {
            return Err("continue_turn called on a released adapter; call \
                 reset_for_new_request first"
                .to_string());
        }
        if !self.already_registered {
            return Err("continue_turn called before finalize_turn_keep_live; \
                 the prior turn must publish its full blocks first"
                .to_string());
        }
        // The new prompt MUST extend the recorded tokens. Anything else
        // is a session-state mismatch: the caller should release_request
        // and start over.
        if prompt_tokens.len() < self.request_tokens.len()
            || !prompt_tokens.starts_with(&self.request_tokens)
        {
            return Err(format!(
                "continue_turn: new prompt does not extend the live \
                 request_tokens (live_len={}, prompt_len={}). Call \
                 release_request + reset_for_new_request to start a fresh \
                 session.",
                self.request_tokens.len(),
                prompt_tokens.len(),
            ));
        }
        let prior_token_count = self.request_tokens.len() as u32;

        if self.sliding_window != 0 {
            if total_budget > self.logical_max_tokens {
                return Err(format!(
                    "context_length_exceeded: requested {total_budget} tokens, sliding cache \
                     logical capacity is {}",
                    self.logical_max_tokens
                ));
            }
            self.already_registered = false;
            self.prefix_lookup_done = true;
            self.aux_prefix_unbacked = false;
            self.restored_sidecar = None;
            self.clear_turn_end();
            self.meta.invalidate(MetadataClear::ActiveRequest);
            return Ok((prior_token_count, 0));
        }

        // Allocate any new blocks needed to cover the budget. The adapter's
        // existing block_table already covers `request_tokens.len()` tokens
        // (with possibly a partial trailing block). `allocate_suffix_blocks`
        // computes need = budget - cached_token_count, but `cached_token_count`
        // here reflects the prior find_cached_prefix decision (cross-request
        // hits) and would under-count what's already live. To make
        // allocate_suffix_blocks compute the right delta, momentarily
        // sync `cached_token_count` to the live block-table coverage —
        // i.e. all currently-allocated capacity counts as "already there".
        // Doing this via the existing helper keeps the partial-rollback
        // semantics on pool exhaustion intact.
        let block_size_us = self.block_size as u64;
        if block_size_us == 0 {
            return Err("block_size must be > 0".to_string());
        }
        let live_blocks = self
            .block_table
            .as_ref()
            .map(|t| t.num_blocks())
            .unwrap_or(0) as u32;
        let live_capacity = live_blocks
            .checked_mul(self.block_size)
            .ok_or_else(|| "live capacity overflow".to_string())?;

        // Save prior `cached_token_count` so we can restore it after.
        // (allocate_suffix_blocks uses it to compute the suffix delta.)
        let prior_cached = self.cached_token_count;
        // Treat the entire live block table as "cached" for the purposes
        // of `allocate_suffix_blocks` so it only allocates the gap
        // beyond the existing capacity.
        self.cached_token_count = live_capacity;
        let alloc_result = self.allocate_suffix_blocks(total_budget);
        // Restore the prior cached_token_count regardless of outcome.
        self.cached_token_count = prior_cached;
        let newly_allocated = alloc_result?;
        self.clear_turn_end();

        // Clear the "already registered" + "prefix lookup done" flags
        // so the upcoming turn's record_tokens / find_cached_prefix
        // (NOT called on this path; we own the prefix discovery
        // ourselves) / register_full_blocks_for_reuse run as expected.
        // `already_registered` MUST be cleared so the next finalize /
        // register call actually runs (it's idempotent against itself);
        // `prefix_lookup_done` is cleared as belt-and-suspenders so a
        // future caller that mixes patterns isn't tripped by stale state.
        self.already_registered = false;
        self.prefix_lookup_done = true; // already implicitly "done" — no fresh lookup is allowed
        // A live continuation never dropped the auxiliary (out-of-pool) half:
        // the model's own caches carried it across the turn boundary, exactly
        // as the partial trailing block carried the K/V. Nothing to prime.
        self.aux_prefix_unbacked = false;
        // By the same argument the restore walk's sidecar is spent: a live
        // continuation needs no install, so anything still here belongs to the
        // turn that just ended. A family whose install runs AFTER its in-memory
        // sources (gemma4 checks live / last_history / checkpoint first) can
        // leave one untaken, and gemma4's install accepts a strictly shallower
        // `boundary <= cached_prefix_len` — so without this clear, a stale
        // boundary from the previous turn is installable on the next one. That
        // is currently harmless only because `starts_with` above makes the old
        // boundary a genuine token prefix and the caller replays the delta;
        // honour the field's own "cleared at the start of every request"
        // contract rather than leaning on two unrelated invariants.
        self.restored_sidecar = None;
        self.meta.invalidate(MetadataClear::AttentionInputs);
        self.meta.invalidate(MetadataClear::DecodePlanning);

        Ok((prior_token_count, newly_allocated))
    }

    /// Returns true when the adapter holds a finalized but still-live
    /// turn — i.e. the prior turn ended via
    /// [`Self::finalize_turn_keep_live`] and is ready for
    /// [`Self::continue_turn`] (rather than
    /// [`Self::reset_for_new_request`] + [`Self::find_cached_prefix`]).
    ///
    /// Models use this to decide between the cold-start prefix-lookup
    /// flow and the warm-continue flow at the top of each turn.
    pub fn is_live_for_continue(&self) -> bool {
        self.block_table.is_some() && self.already_registered
    }

    /// Retain a completed request without publishing content-addressed blocks.
    /// Sliding groups use this because their logical blocks contain holes.
    /// Hybrid families also use it when their auxiliary state is live-only:
    /// those K/V pages must not advertise a restorable standalone prefix.
    pub fn finalize_turn_keep_live_no_prefix(&mut self) -> Result<(), String> {
        if self.block_table.is_none() {
            return Err(
                "finalize_turn_keep_live_no_prefix called before begin_request".to_string(),
            );
        }
        self.eval_pending_pool_writes()?;
        self.already_registered = true;
        self.prefix_lookup_done = true;
        self.stamp_turn_end();
        self.meta.invalidate(MetadataClear::ActiveRequest);
        Ok(())
    }

    /// The active table outlives its turn: record when the turn ended, so a
    /// later release stamps its tip as if the request had ended then.
    fn stamp_turn_end(&mut self) {
        if let Some(seq_id) = self.active_seq {
            self.turn_end_stamps.insert(seq_id, self.recency.next());
        }
    }

    fn clear_turn_end(&mut self) {
        if let Some(seq_id) = self.active_seq {
            self.turn_end_stamps.remove(&seq_id);
        }
    }

    /// When `seq_id`'s kept table ended its last turn, if it is kept.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn turn_end_stamp(&self, seq_id: SeqId) -> Option<u64> {
        self.turn_end_stamp_inner(seq_id)
    }

    /// When `seq_id`'s kept table ended its last turn, if it is kept.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn turn_end_stamp(&self, seq_id: SeqId) -> Option<u64> {
        self.turn_end_stamp_inner(seq_id)
    }

    fn turn_end_stamp_inner(&self, seq_id: SeqId) -> Option<u64> {
        self.turn_end_stamps.get(&seq_id).copied()
    }

    /// The clock the allocator and this adapter stamp with.
    pub(crate) fn recency(&self) -> Arc<CacheRecency> {
        Arc::clone(&self.recency)
    }

    fn refusals(&self) -> std::sync::MutexGuard<'_, BTreeMap<SeqId, BlockRefusal>> {
        self.refusals.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records `blocks` refused beside what the allocator could hand out.
    /// The allocator must not be locked.
    fn refuse(&self, seq_id: SeqId, blocks: u32) {
        let available = self.allocator_guard().free_or_evictable_blocks();
        self.refuse_with(seq_id, blocks, available);
    }

    fn refuse_with(&self, seq_id: SeqId, blocks: u32, available: u32) {
        self.refusals().insert(
            seq_id,
            BlockRefusal {
                additional: blocks,
                available,
            },
        );
    }

    fn clear_refusal(&self, seq_id: SeqId) {
        self.refusals().remove(&seq_id);
    }

    #[cfg(not(feature = "test-hooks"))]
    fn refusal_of(&self, seq_id: SeqId) -> Option<u32> {
        self.refusal_of_inner(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn refusal_of(&self, seq_id: SeqId) -> Option<u32> {
        self.refusal_of_inner(seq_id)
    }

    fn refusal_of_inner(&self, seq_id: SeqId) -> Option<u32> {
        self.refusals()
            .get(&seq_id)
            .map(|refusal| refusal.additional)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn block_refusal_for(&self, seq_id: SeqId) -> Option<BlockRefusal> {
        self.refusals().get(&seq_id).copied()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn block_refusal_for(&self, seq_id: SeqId) -> Option<BlockRefusal> {
        self.refusals().get(&seq_id).copied()
    }

    pub(crate) fn restore_block_refusal_for(&self, seq_id: SeqId, prior: Option<BlockRefusal>) {
        let mut refusals = self.refusals();
        match prior {
            Some(refusal) => {
                refusals.insert(seq_id, refusal);
            }
            None => {
                refusals.remove(&seq_id);
            }
        }
    }

    pub(crate) fn clear_refusals(&self) {
        self.refusals().clear();
    }

    pub(crate) fn growth_hold(&self) -> bool {
        self.growth_hold
    }

    /// Holds the pool at its size (no grow, no extent release) until
    /// called with `false`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_growth_hold(&mut self, hold: bool) {
        self.growth_hold = hold;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_growth_hold(&mut self, hold: bool) {
        self.growth_hold = hold;
    }

    /// Entries of the per-sequence tables: parked and active requests,
    /// kept tables' turn-end stamps and refused reservations.
    pub(crate) fn per_sequence_entries(&self) -> usize {
        self.requests.len()
            + usize::from(self.active_seq.is_some())
            + self.turn_end_stamps.len()
            + self.refusals().len()
    }

    /// Blocks every refused reservation lacked, summed over sequences; the
    /// record clears. `None` when nothing was refused.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn take_refusal(&self) -> Option<u32> {
        let mut refusals = self.refusals();
        if refusals.is_empty() {
            return None;
        }
        let blocks = refusals
            .values()
            .fold(0u32, |sum, refusal| sum.saturating_add(refusal.additional));
        refusals.clear();
        Some(blocks)
    }

    /// What every refused reservation lacked, summed over sequences, beside
    /// the blocks the allocator could hand out at the last refusal; the
    /// record clears.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn take_block_refusal(&self) -> Option<BlockRefusal> {
        self.take_block_refusal_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn take_block_refusal(&self) -> Option<BlockRefusal> {
        self.take_block_refusal_inner()
    }

    fn take_block_refusal_inner(&self) -> Option<BlockRefusal> {
        let mut refusals = std::mem::take(&mut *self.refusals());
        let available = refusals.values().map(|refusal| refusal.available).min()?;
        let additional = refusals
            .values_mut()
            .fold(0u32, |sum, refusal| sum.saturating_add(refusal.additional));
        Some(BlockRefusal {
            additional,
            available,
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn refuse_for_test(&self, seq_id: SeqId, blocks: u32) {
        self.refuse(seq_id, blocks);
    }

    #[cfg(not(feature = "test-hooks"))]
    fn allocator_guard(&self) -> std::sync::MutexGuard<'_, BlockAllocator> {
        self.allocator.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn allocator_guard(&self) -> std::sync::MutexGuard<'_, BlockAllocator> {
        self.allocator.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Free blocks plus the cached blocks `allocate` may take.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn takeable_blocks(&self) -> u32 {
        self.allocator_guard().free_or_evictable_blocks()
    }

    /// Free blocks plus the cached blocks `allocate` may take.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn takeable_blocks(&self) -> u32 {
        self.allocator_guard().free_or_evictable_blocks()
    }

    /// Cache-only blocks inside a marked chain.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn marked_blocks(&self) -> u32 {
        self.marked_blocks_inner()
    }

    /// Cache-only blocks inside a marked chain.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn marked_blocks(&self) -> u32 {
        self.marked_blocks_inner()
    }

    fn marked_blocks_inner(&self) -> u32 {
        let guard = self.allocator_guard();
        let (reusable, evictable) = guard.reusable_and_evictable_blocks();
        reusable.saturating_sub(evictable)
    }

    /// Whether the prefix cache holds a block under `hash`.
    pub fn prefix_cached(&self, hash: u64) -> bool {
        self.allocator_guard().is_cached(hash)
    }

    /// Whether every hash in `hashes` is currently held in the prefix cache,
    /// checked under a single allocator lock acquisition.
    pub fn all_prefix_cached(&self, hashes: &[u64]) -> bool {
        self.allocator_guard().all_cached(hashes)
    }

    /// Whether every hash in each chain of `chains` is currently held in the
    /// prefix cache, checked under a single allocator lock acquisition.
    pub fn all_prefix_cached_batch(&self, chains: &[&[u64]]) -> Vec<bool> {
        if chains.is_empty() {
            return Vec::new();
        }
        let alloc = self.allocator_guard();
        chains
            .iter()
            .map(|&chain| alloc.all_cached(chain))
            .collect()
    }

    /// Number of leading contiguous hashes in `hashes` currently held in the
    /// prefix cache, checked under a single allocator lock acquisition.
    pub fn prefix_cached_len(&self, hashes: &[u64]) -> usize {
        self.allocator_guard().cached_prefix_len(hashes)
    }

    /// Monotonic epoch bumped whenever any prefix-cache entry or its identity is
    /// removed, replaced, or moved (normal insertions do not bump it).
    pub fn prefix_cache_removal_epoch(&self) -> u64 {
        self.allocator_guard().prefix_cache_removal_epoch()
    }

    /// Prefix-cache blocks allocated away or explicitly evicted since load.
    /// This is the pressure loss of the prefix cache, separate from
    /// administrative removals (owner release, purge, shrink moves).
    pub fn prefix_cache_evictions(&self) -> u64 {
        self.allocator_guard().cached_evictions()
    }

    /// Drop the cache's logical reference on every cache-only prefix block
    /// outside `keep` (the chains of states that remain RAM-resident and of
    /// media entries). Blocks held by a request or marked as a live state
    /// chain stay. This is an administrative, restorable-by-design eviction
    /// of inactive prefix data, not a pressure eviction: it does not bump
    /// `prefix_cache_evictions`. Returns the number of blocks freed.
    pub(crate) fn evict_cached_prefix_blocks_outside(
        &mut self,
        keep: &std::collections::HashSet<u64>,
    ) -> u32 {
        self.allocator_guard().evict_cached_outside(keep)
    }

    /// Stable pointer identity of the underlying `BlockAllocator` for cache keys.
    pub(crate) fn allocator_identity(&self) -> usize {
        Arc::as_ptr(&self.allocator) as usize
    }

    /// Execute a read-only probe against the underlying `BlockAllocator` under a
    /// single lock acquisition.
    pub(crate) fn with_prefix_cache_probe<R>(
        &self,
        f: impl FnOnce(&mlx_paged_attn::BlockAllocator) -> R,
    ) -> R {
        let guard = self.allocator_guard();
        f(&guard)
    }

    /// The block the prefix cache holds under `hash`.
    pub(crate) fn cached_block(&self, hash: u64) -> Option<Arc<PhysicalBlock>> {
        self.allocator_guard().cached_block(hash)
    }

    /// Grows the pool by what `blocks` more blocks lack beyond the free (or
    /// evictable) ones, for a restore that cannot grow it itself.
    pub(crate) fn grow_for(&mut self, blocks: u32) {
        let shortfall = self.grow_shortfall(&self.allocator_guard(), blocks);
        if shortfall > 0 {
            self.try_grow_pool(shortfall);
        }
    }

    /// [`BlockAllocator::freed_by_marks`].
    pub(crate) fn freed_by_marks(&self, marks: &[u64]) -> Vec<u32> {
        self.allocator_guard().freed_by_marks(marks)
    }

    /// Blocks releasing every table of `seq_ids` together would leave free
    /// or cache-only: a block two of them share counts, as Splash
    /// `MemoryLedger::free` bounds what the whole take could free.
    pub(crate) fn releasable_blocks_of(&self, seq_ids: &[SeqId]) -> HashSet<u32> {
        let null_id = self.null_block.as_ref().map(|block| block.block_id);
        let mut refs = HashMap::new();
        for &seq_id in seq_ids {
            let Some(table) = self.block_table_for(seq_id) else {
                continue;
            };
            for block in table.blocks() {
                if Some(block.block_id) != null_id {
                    *refs.entry(block.block_id).or_insert(0) += 1;
                }
            }
        }
        if refs.is_empty() {
            return HashSet::new();
        }
        self.allocator_guard().released_blocks(&refs)
    }

    /// Counts `(newly_free, newly_cache_only)` blocks that releasing every
    /// table of `seq_ids` together would return to `free_blocks` vs
    /// `reclaimable_blocks`, without mutating the allocator or request tables.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn releasable_block_counts_of(&self, seq_ids: &[SeqId]) -> (u32, u32) {
        self.releasable_block_counts_of_inner(seq_ids)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn releasable_block_counts_of(&self, seq_ids: &[SeqId]) -> (u32, u32) {
        self.releasable_block_counts_of_inner(seq_ids)
    }

    fn releasable_block_counts_of_inner(&self, seq_ids: &[SeqId]) -> (u32, u32) {
        let null_id = self.null_block.as_ref().map(|block| block.block_id);
        let mut refs = HashMap::new();
        for &seq_id in seq_ids {
            let Some(table) = self.block_table_for(seq_id) else {
                continue;
            };
            for block in table.blocks() {
                if Some(block.block_id) != null_id {
                    *refs.entry(block.block_id).or_insert(0) += 1;
                }
            }
        }
        if refs.is_empty() {
            return (0, 0);
        }
        let guard = self.allocator_guard();
        let released = guard.released_blocks(&refs);
        let mut newly_free = 0u32;
        let mut newly_cache_only = 0u32;
        for block_id in released {
            if guard.is_block_cached(block_id) {
                newly_cache_only = newly_cache_only.saturating_add(1);
            } else {
                newly_free = newly_free.saturating_add(1);
            }
        }
        (newly_free, newly_cache_only)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_state_marks(&self, hashes: impl IntoIterator<Item = u64>) {
        self.set_state_marks_inner(hashes);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_state_marks(&self, hashes: impl IntoIterator<Item = u64>) {
        self.set_state_marks_inner(hashes);
    }

    fn set_state_marks_inner(&self, hashes: impl IntoIterator<Item = u64>) {
        self.allocator_guard().set_state_marks(hashes);
    }

    // ------------------------ Getters ------------------------

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// Hard token capacity of this adapter's physical KV pool.
    pub fn max_capacity_tokens(&self) -> u32 {
        self.logical_max_tokens
    }

    /// Positive when this adapter owns a bounded sliding-window group.
    pub fn sliding_window(&self) -> u32 {
        self.sliding_window
    }

    /// This group's window as the type a dense attention route must carry.
    ///
    /// Use this rather than [`Self::sliding_window`] anywhere the value ends up
    /// in an attention dispatch: [`DenseAttentionWindow`] has no public
    /// constructor, so a literal cannot be written where one is expected.
    pub fn dense_attention_window(&self) -> DenseAttentionWindow {
        DenseAttentionWindow(self.sliding_window)
    }

    /// Number of physical blocks shared by the allocator and layer pool.
    pub fn block_capacity(&self) -> u32 {
        self.layer_kv_pool.num_blocks()
    }

    pub fn block_telemetry(&self) -> Result<PagedBlockTelemetry, String> {
        let allocator = self
            .allocator
            .lock()
            .map_err(|error| format!("BlockAllocator mutex poisoned: {error}"))?;
        let (reclaimable_blocks, evictable_blocks) = allocator.reusable_and_evictable_blocks();
        Ok(PagedBlockTelemetry {
            total_blocks: allocator.num_blocks(),
            max_total_blocks: allocator.max_num_blocks(),
            free_blocks: allocator.num_free_blocks(),
            reclaimable_blocks,
            evictable_blocks,
            allocated_blocks: allocator.num_allocated_blocks(),
        })
    }

    pub fn pool_allocated_bytes(&self) -> Result<u64, String> {
        let _ = self.bytes_per_block()?;
        Ok(self.layer_kv_pool.total_bytes())
    }

    pub(crate) fn prefault_metal_planes(&self) -> Result<(), String> {
        self.layer_kv_pool.prefault_metal_planes()
    }

    /// Actual physically resident bytes currently mapped across the pool's
    /// planes (equals `pool_allocated_bytes()` for non-VMM pools; reflects
    /// live `gran_min`-rounded VMM physical mappings for CUDA VMM pools).
    pub fn pool_resident_bytes(&self) -> u64 {
        self.layer_kv_pool.resident_bytes()
    }

    /// Bytes of one physical block over every layer and plane.
    pub fn bytes_per_block(&self) -> Result<u64, String> {
        self.layer_kv_pool.bytes_per_block()
    }

    /// Number of physical full-attention K/V layers in the authoritative pool.
    ///
    /// Logical KV-sharing consumers are deliberately not represented here:
    /// they alias one of these slots. Family routing code that estimates
    /// compute scratch must count those logical consumers separately.
    pub fn physical_layer_count(&self) -> usize {
        self.layer_kv_pool.num_layers()
    }

    /// Probe immutable direct-read D512 Metal capability for a Q/KV-head geometry.
    ///
    /// Dtype, head size, block size, query length, and sequence count remain
    /// caller-side route inputs; this probe covers pipeline availability and
    /// device threadgroup limits.
    pub fn grouped_d512_decode_capability(
        &mut self,
        query_dtype: DType,
        num_query_heads: i32,
    ) -> Result<bool, String> {
        if query_dtype != DType::BFloat16
            || self.prefill_sdpa_cache_dtype() != Some(DType::BFloat16)
            || self.block_size != 16
            || self.layer_kv_pool.config().head_size != 512
        {
            return Ok(false);
        }

        self.meta.grouped_d512_capability(
            num_query_heads,
            self.layer_kv_pool.config().num_kv_heads as i32,
        )
    }

    /// Capture the process-local memory bounds used by cache-hit prefill.
    ///
    /// The snapshot is cached until the adapter's token cursor changes, so a
    /// Qwen3.6 chunk probes once and all 16 full-attention layers use the same
    /// numbers. Metal's `currentAllocatedSize` is process-wide for the device
    /// and therefore includes the private buffers backing `LayerKVPool`, which
    /// MLX's active/cache counters intentionally do not own or report.
    pub fn prefill_memory_snapshot(&mut self) -> PagedPrefillMemorySnapshot {
        self.prefill_memory_snapshot_with(Self::probe_prefill_memory_snapshot)
    }

    /// Capture one process-memory sample for a coarse decode context bucket.
    ///
    /// The caller supplies the inclusive upper bound of the bucket it used for
    /// scratch estimation. All layers and tokens in that bucket observe the
    /// same sample, so lazy graph allocations cannot produce a mixed route.
    pub fn decode_memory_snapshot(
        &mut self,
        context_bucket_end: u32,
    ) -> PagedPrefillMemorySnapshot {
        if let Some(snapshot) = self.meta.decode_planning_snapshot(context_bucket_end) {
            return snapshot;
        }
        let snapshot = Self::probe_prefill_memory_snapshot(self);
        self.meta.init_decode_planning(context_bucket_end, snapshot);
        snapshot
    }

    /// Whether graph-native SDPA already failed in this context bucket.
    pub fn decode_sdpa_failed(&self, context_bucket_end: u32) -> bool {
        self.meta.decode_sdpa_failed(context_bucket_end)
    }

    /// Latch an SDPA construction/gather failure for the rest of this bucket.
    pub fn mark_decode_sdpa_failed(&mut self, context_bucket_end: u32) {
        self.meta.mark_decode_sdpa_failed(context_bucket_end);
    }

    /// Return true once for each distinct route signature in a decode bucket.
    pub fn should_report_decode_route(&mut self, context_bucket_end: u32, signature: u64) -> bool {
        self.meta
            .should_report_decode_route(context_bucket_end, signature)
    }

    /// Return true once when SDPA falls back in a decode bucket.
    pub fn should_report_decode_fallback(&mut self, context_bucket_end: u32) -> bool {
        self.meta.should_report_decode_fallback(context_bucket_end)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn prefill_memory_snapshot_with(
        &mut self,
        probe: impl FnOnce(&Self) -> PagedPrefillMemorySnapshot,
    ) -> PagedPrefillMemorySnapshot {
        self.prefill_memory_snapshot_with_inner(probe)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prefill_memory_snapshot_with(
        &mut self,
        probe: impl FnOnce(&Self) -> PagedPrefillMemorySnapshot,
    ) -> PagedPrefillMemorySnapshot {
        self.prefill_memory_snapshot_with_inner(probe)
    }

    fn prefill_memory_snapshot_with_inner(
        &mut self,
        probe: impl FnOnce(&Self) -> PagedPrefillMemorySnapshot,
    ) -> PagedPrefillMemorySnapshot {
        let token_count = self.current_token_count();
        if let Some(snapshot) = self.meta.prefill_memory_snapshot(token_count) {
            return snapshot;
        }

        let snapshot = probe(self);
        self.meta
            .store_prefill_memory_snapshot(token_count, snapshot);
        snapshot
    }

    fn probe_prefill_memory_snapshot(&self) -> PagedPrefillMemorySnapshot {
        super::paged_metadata_cache::probe_prefill_memory_snapshot(&self.layer_kv_pool)
    }

    pub fn cached_token_count(&self) -> u32 {
        self.cached_token_count
    }

    /// Element dtype exposed by a graph-native paged K/V gather. `None`
    /// means a caller must not feed a plain-SDPA route from this cache
    /// without supplying its own mask.
    ///
    /// The `sliding_window != 0` arm is a **decode routing guard**, not a
    /// statement about storage. On decode it is load-bearing:
    /// `select_paged_decode_plan` turns this `None` into
    /// `PagedDecodePath::PagedAttention`, keeping a windowed group on the
    /// paged kernel, and `grouped_d512_decode_capability` uses it to keep a
    /// windowed group off the direct-read D512 pipeline. Both of those
    /// routes have no mask argument, so the window can only be applied
    /// kernel-side.
    ///
    /// On **prefill** it is only a byte estimate, and it never was the barrier
    /// its first doc claimed. What keeps a sliding group off a window-blind
    /// dense prefill route is now a refusal in the gather itself:
    /// `gather_kv_for_prefill_sdpa` and `read_kv_range` **Err** for a windowed
    /// group, and the only dense readers that serve one --
    /// `gather_kv_for_dense_cache_hit_prefill` / `read_kv_range_for_dense_attention`
    /// -- hand back a [`DenseAttentionWindow`] with the K/V so the caller
    /// cannot hold the placeholders without holding the window. Do not
    /// re-document *this accessor* as that barrier: routing on a byte estimate
    /// is not a correctness gate, and reading it as one is how the dropped
    /// mask survived. Gemma4's cache-hit prefill takes the windowed readers and
    /// builds a windowed `create_causal_mask` for both dense routes.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prefill_sdpa_cache_dtype(&self) -> Option<DType> {
        self.prefill_sdpa_cache_dtype_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prefill_sdpa_cache_dtype(&self) -> Option<DType> {
        self.prefill_sdpa_cache_dtype_inner()
    }

    fn prefill_sdpa_cache_dtype_inner(&self) -> Option<DType> {
        if self.sliding_window != 0 {
            return None;
        }
        match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Float16 => Some(DType::Float16),
            mlx_paged_attn::metal::MetalDtype::BFloat16 => Some(DType::BFloat16),
            mlx_paged_attn::metal::MetalDtype::Float32 => Some(DType::Float32),
            mlx_paged_attn::metal::MetalDtype::Int8
            | mlx_paged_attn::metal::MetalDtype::Nvfp4
            | mlx_paged_attn::metal::MetalDtype::Fp8E4M3
            | mlx_paged_attn::metal::MetalDtype::Fp8E4M3Ue8m0 => None,
        }
    }

    /// The dtype a prism/Hadamard f32 operand is cast to before the paged
    /// write and read: the pool's io dtype (bf16 for an int8 pool, Splash io
    /// is always bf16).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_operand_dtype(&self) -> Option<DType> {
        metal_io_dtype(self.layer_kv_pool.cache_dtype()).ok()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_operand_dtype(&self) -> Option<DType> {
        metal_io_dtype(self.layer_kv_pool.cache_dtype()).ok()
    }

    #[cfg(not(any(test, feature = "test-hooks")))]
    pub(crate) fn cache_dtype(&self) -> mlx_paged_attn::metal::MetalDtype {
        self.layer_kv_pool.cache_dtype()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn cache_dtype(&self) -> mlx_paged_attn::metal::MetalDtype {
        self.layer_kv_pool.cache_dtype()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn page_layout(&self) -> mlx_paged_attn::PageLayout {
        self.layer_kv_pool.layout()
    }

    pub fn current_token_count(&self) -> u32 {
        self.request_tokens.len() as u32
    }

    /// Read-only view of the recorded request tokens. Used by callers
    /// that need to verify a new prompt strictly extends the live
    /// session state before invoking [`Self::continue_turn`] — the
    /// internal validation in `continue_turn` is authoritative, but
    /// exposing the slice lets the dispatcher decide between
    /// `continue_turn` and `reset_for_new_request` without paying the
    /// cost of a failed `continue_turn` round-trip.
    pub fn request_tokens(&self) -> &[u32] {
        &self.request_tokens
    }

    pub fn num_allocated_blocks(&self) -> usize {
        self.block_table
            .as_ref()
            .map(|table| {
                let null_id = self.null_block.as_ref().map(|block| block.block_id);
                table
                    .blocks()
                    .iter()
                    .filter(|block| Some(block.block_id) != null_id)
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn block_table(&self) -> Option<&SequenceBlockTable> {
        self.block_table.as_ref()
    }

    /// Materialize the standardized `PagedAttentionInputs` for a
    /// compiled-forward dispatch.
    ///
    /// Layout (matches `mlx::core::fast::paged::PagedAttentionInputs` in
    /// `mlx_common.h`):
    ///
    /// - `offset_arr` — `[1]` int32: global token position of the first
    ///   new token. Equal to `current_token_count - num_new_tokens`
    ///   (i.e. where the chunk being written starts in the flat token
    ///   sequence).
    /// - `block_table` — `[1, max_blocks_per_seq]` int32, sentinel-padded
    ///   with `-1`. Active prefix is `block_table[0, ..num_valid_blocks]`.
    /// - `slot_mapping` — `[chunk_size_max]` int64, sentinel-padded with
    ///   `-1`. Active prefix is `slot_mapping[..num_valid_tokens]` and
    ///   maps `slot_mapping[i]` to `block_id * block_size +
    ///   slot_within_block` for token `i` of the new chunk.
    /// - `num_valid_tokens` — `[1]` int32: equals `num_new_tokens` for
    ///   non-zero chunks (= valid prefix of `slot_mapping`).
    /// - `num_valid_blocks` — `[1]` int32: equals
    ///   `block_table.num_blocks()` for the active request (= valid prefix
    ///   of `block_table`).
    /// - `seq_lens` — `[1]` int32: total context length so far
    ///   (= `current_token_count` AFTER the chunk; the gather kernel
    ///   reads `seq_lens[seq_idx=0]` to know how many tokens of the
    ///   block table are populated).
    ///
    /// Sentinel padding to FIXED `(max_blocks_per_seq, chunk_size_max)`
    /// shapes is what keeps the compile cache hitting across calls — only
    /// contents change per request. Callers (each model's compiled
    /// forward) pick `max_blocks_per_seq` to bound the longest sequence
    /// they support and `chunk_size_max` to bound the largest single-call
    /// chunk (e.g. `max_position_embeddings` for prefill, `1` for decode).
    ///
    /// ## Semantics relative to existing helpers
    ///
    /// - `slot_mapping[..num_valid_tokens]` is the same data
    ///   `build_slot_mapping(first_logical_position, num_new_tokens)`
    ///   produces, just sentinel-padded.
    /// - `block_table[0, ..num_valid_blocks]` is the same data
    ///   `build_decode_block_ids(self.block_table(), 0)` produces, just
    ///   sentinel-padded and broadcast to a 2-D `[1, max_blocks_per_seq]`
    ///   layout (one batch entry, this adapter is per-request).
    /// - `seq_lens[0]` reads the recorded token count from
    ///   `block_table.num_tokens()` AFTER the new chunk has been
    ///   accounted for via `record_tokens`.
    ///
    /// ## Errors
    ///
    /// - No active request (caller didn't call `reset_for_new_request`).
    /// - `num_new_tokens > chunk_size_max` (caller's compile-cached graph
    ///   was sized for a smaller chunk than the runtime request needs).
    /// - `block_table.num_blocks() > max_blocks_per_seq` (caller's graph
    ///   was sized for a shorter sequence than this request grew to).
    /// - `num_new_tokens > current_token_count` (chunk doesn't fit in
    ///   recorded tokens — caller missed `record_tokens`).
    /// - Slot-mapping construction fails (logical position past allocated
    ///   blocks; `build_slot_mapping` already enforces this).
    pub fn build_paged_attention_inputs(
        &self,
        num_new_tokens: u32,
        chunk_size_max: u32,
        max_blocks_per_seq: u32,
    ) -> Result<crate::transformer::paged_attention_inputs::PagedAttentionInputs, String> {
        // Guard active-request invariant.
        let block_table = self.block_table.as_ref().ok_or_else(|| {
            "build_paged_attention_inputs called before reset_for_new_request".to_string()
        })?;
        if chunk_size_max == 0 {
            return Err("build_paged_attention_inputs: chunk_size_max must be > 0".to_string());
        }
        if max_blocks_per_seq == 0 {
            return Err("build_paged_attention_inputs: max_blocks_per_seq must be > 0".to_string());
        }
        if num_new_tokens > chunk_size_max {
            return Err(format!(
                "build_paged_attention_inputs: num_new_tokens {num_new_tokens} exceeds \
                 compile-time chunk_size_max {chunk_size_max} (recompile the forward graph \
                 for the larger chunk, or split the dispatch)"
            ));
        }
        let n_blocks = block_table.num_blocks() as u32;
        if n_blocks > max_blocks_per_seq {
            return Err(format!(
                "build_paged_attention_inputs: request has {n_blocks} blocks, exceeds \
                 compile-time max_blocks_per_seq {max_blocks_per_seq}. Recompile the forward \
                 graph for a longer max_seq_len."
            ));
        }
        let recorded = block_table.num_tokens();
        if num_new_tokens > recorded {
            return Err(format!(
                "build_paged_attention_inputs: num_new_tokens {num_new_tokens} exceeds \
                 recorded token count {recorded}. Call record_tokens for the chunk first."
            ));
        }

        // 1. offset_arr: global position of the first new token.
        let first_logical_position = recorded - num_new_tokens;
        let offset_arr = MxArray::from_int32(&[first_logical_position as i32], &[1])
            .map_err(|e| format!("build_paged_attention_inputs offset_arr: {e}"))?;

        // 2. block_table: sentinel-pad to [1, max_blocks_per_seq]. The kernel
        //    reads -1 entries as "skip" — guarded factory-side.
        let mut block_table_data: Vec<i32> = vec![-1; max_blocks_per_seq as usize];
        for (i, block) in block_table.blocks().iter().enumerate() {
            block_table_data[i] = block.block_id as i32;
        }
        let block_table_arr =
            MxArray::from_int32(&block_table_data, &[1, max_blocks_per_seq as i64])
                .map_err(|e| format!("build_paged_attention_inputs block_table: {e}"))?;

        // 3. slot_mapping: build for the new chunk and sentinel-pad to
        //    [chunk_size_max]. Empty-chunk callers (num_new_tokens == 0)
        //    get an all-sentinel array — kernels skip via `num_valid_tokens`.
        let mut slot_mapping_data: Vec<i64> = vec![-1; chunk_size_max as usize];
        if num_new_tokens > 0 {
            let live = self.build_slot_mapping(first_logical_position, num_new_tokens)?;
            for (i, slot) in live.iter().enumerate() {
                slot_mapping_data[i] = *slot;
            }
        }
        let slot_mapping_arr = MxArray::from_int64(&slot_mapping_data, &[chunk_size_max as i64])
            .map_err(|e| format!("build_paged_attention_inputs slot_mapping: {e}"))?;

        // 4. num_valid_tokens / num_valid_blocks / seq_lens.
        let num_valid_tokens = MxArray::from_int32(&[num_new_tokens as i32], &[1])
            .map_err(|e| format!("build_paged_attention_inputs num_valid_tokens: {e}"))?;
        let num_valid_blocks = MxArray::from_int32(&[n_blocks as i32], &[1])
            .map_err(|e| format!("build_paged_attention_inputs num_valid_blocks: {e}"))?;
        let seq_lens = MxArray::from_int32(&[recorded as i32], &[1])
            .map_err(|e| format!("build_paged_attention_inputs seq_lens: {e}"))?;

        Ok(
            crate::transformer::paged_attention_inputs::PagedAttentionInputs {
                offset_arr,
                block_table: block_table_arr,
                slot_mapping: slot_mapping_arr,
                num_valid_tokens,
                num_valid_blocks,
                seq_lens,
            },
        )
    }

    /// Wrap the K cache buffer for `layer_idx` as a zero-copy MxArray view
    /// over the per-layer Metal storage.
    ///
    /// Pass-through to [`LayerKVPool::key_cache_array_raw`] — converts the
    /// raw `*mut mlx_array` pointer into a managed `MxArray`. The
    /// underlying Metal buffer is reference-counted (the FFI helper calls
    /// `MTL::Buffer::retain()` for the view and the array's deleter calls
    /// `MTL::Buffer::release()` on Drop), so the MxArray view holds an
    /// independent reference and remains valid even if the pool is
    /// dropped first. The adapter still holds `Arc<LayerKVPool>`
    /// internally so cross-request adapter reuse stays sound, but
    /// the lifetime guarantee no longer depends on that Arc — it's
    /// the buffer refcount that keeps the GPU memory alive.
    pub fn key_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        if let Some(Some(state)) = self.native_pool_arrays.get(layer_idx as usize)
            && state.generation == self.layer_kv_pool.generation()
        {
            return Ok(state.key.clone());
        }
        self.raw_key_pool_array(layer_idx)
    }

    /// Wrap the V cache buffer for `layer_idx` as a zero-copy MxArray view.
    /// See [`Self::key_pool_array`] for ownership semantics.
    pub fn value_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        if let Some(Some(state)) = self.native_pool_arrays.get(layer_idx as usize)
            && state.generation == self.layer_kv_pool.generation()
        {
            return Ok(state.value.clone());
        }
        self.raw_value_pool_array(layer_idx)
    }

    /// Wrap the index plane buffer for `layer_idx` (`[num_blocks, index_rows,
    /// index_dim]`) as a zero-copy MxArray view, returning the last native
    /// write's output while the pool generation matches.
    pub fn index_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        if let Some(Some(state)) = self.native_pool_arrays.get(layer_idx as usize)
            && state.generation == self.layer_kv_pool.generation()
            && let Some(index) = state.index.as_ref()
        {
            return Ok(index.clone());
        }
        self.raw_index_array(layer_idx)?
            .ok_or_else(|| "the pool has no index plane".to_string())
    }

    /// Wrap the index scale plane buffer for `layer_idx` (`[num_blocks,
    /// index_rows, index_dim / 128]` `uint8`) as a zero-copy `MxArray` view,
    /// returning the last native write's output while the pool generation
    /// matches. Returns `Ok(None)` when the pool has no index scale plane.
    pub fn index_scale_pool_array(&self, layer_idx: u32) -> Result<Option<MxArray>, String> {
        if self.layer_kv_pool.layout().index_rows == 0
            || self.layer_kv_pool.index_dtype() != mlx_paged_attn::metal::MetalDtype::Fp8E4M3Ue8m0
        {
            return Ok(None);
        }
        if let Some(Some(state)) = self.native_pool_arrays.get(layer_idx as usize)
            && state.generation == self.layer_kv_pool.generation()
            && let Some(index_scale) = state.index_scale.as_ref()
        {
            return Ok(Some(index_scale.clone()));
        }
        self.raw_index_scale_array(layer_idx)
    }

    /// The K and V scale planes of `layer_idx` for a `&self` reader, like
    /// [`Self::key_pool_array`]: the last native write's outputs while the
    /// pool generation matches, else fresh views; the unit `[1]` array for a
    /// pool without scale planes.
    pub fn scale_pool_arrays(&self, layer_idx: u32) -> Result<(MxArray, MxArray), String> {
        if self.layer_kv_pool.cache_dtype().has_scales()
            && let Some(Some(state)) = self.native_pool_arrays.get(layer_idx as usize)
            && state.generation == self.layer_kv_pool.generation()
        {
            return Ok((state.k_scale.clone(), state.v_scale.clone()));
        }
        self.raw_scale_arrays(layer_idx)
    }

    /// The index-plane row of complete index block `block` of the active
    /// request (Splash `indexer_index_keys`: the block's page, then its
    /// place in the page).
    fn index_plane_row(&self, block: u32) -> Result<i32, String> {
        let rows = self.layer_kv_pool.layout().index_rows;
        if rows == 0 {
            return Err("the pool has no index plane".to_string());
        }
        let table = self
            .block_table
            .as_ref()
            .ok_or_else(|| "index plane access with no active request".to_string())?;
        let token = block
            .checked_mul(self.block_size / rows)
            .ok_or_else(|| "index block position overflows u32".to_string())?;
        let slot = table
            .absolute_slot_index(token)
            .ok_or_else(|| format!("index block {block} has no page"))?;
        let page = slot / i64::from(self.block_size);
        i32::try_from(page * i64::from(rows) + i64::from(block % rows))
            .map_err(|_| "index plane row overflows i32".to_string())
    }

    /// Store `rows` (`[n, index_dimension]`), the pooled keys of complete
    /// index blocks `first_block..first_block + n` of the active request,
    /// into `layer_idx`'s index plane (Splash `block_indexer_pool`). Returns
    /// the plane as written, lazily; readers of this adapter see the write.
    pub fn store_index_rows(
        &mut self,
        layer_idx: u32,
        rows: &MxArray,
        first_block: u32,
    ) -> Result<MxArray, String> {
        let index_rows_per_block = self.layer_kv_pool.layout().index_rows;
        if index_rows_per_block == 0 {
            return Err("the pool has no index plane".to_string());
        }
        let physical_revision = self
            .block_table
            .as_ref()
            .ok_or_else(|| "index plane access with no active request".to_string())?
            .physical_revision();
        let count = rows.shape_at(0).map_err(|e| e.to_string())? as u32;
        require_paged_gpu_backend("store_index_rows")?;
        let slots = match self.meta.index_write_slots(
            physical_revision,
            first_block,
            count,
            index_rows_per_block,
        ) {
            Some(cached) => cached,
            None => {
                let slot_ids = (first_block..first_block + count)
                    .map(|block| self.index_plane_row(block))
                    .collect::<Result<Vec<_>, _>>()?;
                self.meta.store_index_write_slots(
                    physical_revision,
                    first_block,
                    count,
                    index_rows_per_block,
                    slot_ids,
                )?
            }
        };
        let target_dt = metal_io_dtype(self.layer_kv_pool.index_dtype())?;
        let rows = if rows.dtype().map_err(|e| e.to_string())? == target_dt {
            rows.clone()
        } else {
            rows.astype(target_dt).map_err(|e| e.to_string())?
        };
        self.native_pool_arrays_for_layer(layer_idx)?;
        let idx = layer_idx as usize;
        let plane = self.native_pool_arrays[idx]
            .as_ref()
            .and_then(|state| state.index.clone())
            .ok_or_else(|| "the pool has no index plane".to_string())?;
        let mut out = std::ptr::null_mut();
        // SAFETY: every input is a live MLX array handle; `out` is written
        // only on success and is then owned here.
        let ok = unsafe {
            mlx_sys::mlx_paged_index_store(
                plane.as_raw_ptr(),
                rows.as_raw_ptr(),
                slots.as_raw_ptr(),
                &mut out,
            )
        };
        if !ok || out.is_null() {
            return Err(format!("index plane store failed (layer {layer_idx})"));
        }
        let written = MxArray::from_handle(out, "paged_index_store").map_err(|e| e.to_string())?;
        if let Some(state) = self.native_pool_arrays[idx].as_mut() {
            state.index = Some(written.clone());
            state.dirty = true;
        }
        Ok(written)
    }

    /// The pooled keys of the active request's first `blocks` complete index
    /// blocks of `layer_idx`, `[blocks, index_dimension]` in the pool's index
    /// dtype, from the index plane as last written.
    pub fn index_rows(&self, layer_idx: u32, blocks: u32) -> Result<MxArray, String> {
        let layout = self.layer_kv_pool.layout();
        let plane = match self.native_pool_arrays.get(layer_idx as usize) {
            Some(Some(state)) if state.generation == self.layer_kv_pool.generation() => {
                state.index.clone()
            }
            _ => self.raw_index_array(layer_idx)?,
        }
        .ok_or_else(|| "the pool has no index plane".to_string())?;
        let pages = blocks.div_ceil(layout.index_rows);
        let ids = (0..pages)
            .map(|page| {
                self.index_plane_row(page * layout.index_rows)
                    .map(|row| row / layout.index_rows as i32)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ids = MxArray::from_int32(&ids, &[i64::from(pages)]).map_err(|e| e.to_string())?;
        let gathered = plane
            .take(&ids, 0)
            .and_then(|rows| {
                rows.reshape(&[
                    i64::from(pages * layout.index_rows),
                    i64::from(layout.index_dimension),
                ])
            })
            .and_then(|rows| rows.slice_axis(0, 0, i64::from(blocks)))
            .map_err(|e| e.to_string())?;
        if self.layer_kv_pool.index_dtype() == mlx_paged_attn::metal::MetalDtype::Fp8E4M3 {
            if !crate::accelerator::cuda_ops_available() {
                if blocks == 0 {
                    return MxArray::zeros(
                        &[0, i64::from(layout.index_dimension)],
                        Some(DType::BFloat16),
                    )
                    .map_err(|e| e.to_string());
                }
                return gathered
                    .from_fp8(DType::BFloat16)
                    .map_err(|e| e.to_string());
            }
            // SAFETY: `gathered` is a valid owning `MxArray` of dtype `uint8`;
            // returns null on non-CUDA builds or error.
            let raw = unsafe { mlx_sys::mlx_paged_index_dequant_fp8_cuda(gathered.as_raw_ptr()) };
            if raw.is_null() {
                return Err(format!(
                    "index_rows: FP8 E4M3 dequantization failed (layer {layer_idx})"
                ));
            }
            return MxArray::from_handle(raw, "paged_index_dequant_fp8_cuda")
                .map_err(|e| e.to_string());
        }
        Ok(gathered)
    }

    #[cfg(all(any(test, feature = "test-hooks"), target_os = "macos"))]
    #[doc(hidden)]
    pub fn meta_index_write_slots_for_test(
        &self,
        physical_revision: u64,
        start_group: u32,
        num_groups: u32,
        index_rows_per_block: u32,
    ) -> Option<MxArray> {
        self.meta.index_write_slots(
            physical_revision,
            start_group,
            num_groups,
            index_rows_per_block,
        )
    }

    /// The K scale array of `layer_idx` that the paged write and reads take.
    ///
    /// An int8 pool: the `[num_blocks, num_kv_heads, block_size]` f32 plane,
    /// as the last native write returned it while the pool generation
    /// matches (the write-before-read graph edge, like
    /// [`Self::key_pool_array`]), else a view built for this generation.
    /// Any other pool: the shared `[1]` fp32 `1.0`, a no-op for the kernel
    /// templates.
    pub fn k_scale_array(&mut self, layer_idx: u32) -> Result<MxArray, String> {
        if !self.layer_kv_pool.cache_dtype().has_scales() {
            return Ok(self.unit_kv_scale_array.clone());
        }
        Ok(self.native_pool_arrays_for_layer(layer_idx)?.k_scale)
    }

    /// The V twin of [`Self::k_scale_array`].
    pub fn v_scale_array(&mut self, layer_idx: u32) -> Result<MxArray, String> {
        if !self.layer_kv_pool.cache_dtype().has_scales() {
            return Ok(self.unit_kv_scale_array.clone());
        }
        Ok(self.native_pool_arrays_for_layer(layer_idx)?.v_scale)
    }
}

/// Compute per-block `extra_keys` for image-aware prefix hashing.
///
/// Multimodal threading, mirroring vLLM commit 269bf46d. When
/// a request contains image tokens (e.g. Qwen3.5 VLM, PaddleOCR-VL),
/// identical text token sequences with different images MUST produce
/// distinct block hashes — otherwise a paged-prefix-cache hit on a stale
/// image's KV state would silently corrupt the new request's
/// generation. This helper builds the per-block side-channel keys that
/// `BlockAllocator::cache_full_blocks` and `find_longest_cache_hit`
/// thread into the `hash_tokens(..., extra_keys)` call.
///
/// # Algorithm
///
/// For each entry `(token_pos, image_identity_word)` in
/// `token_image_positions`:
/// 1. Compute `block_idx = token_pos / block_size`.
/// 2. Compute `pos_within_block = token_pos % block_size`.
/// 3. Append `[image_identity_word, pos_within_block as u64]` to
///    `out[block_idx]`.
///
/// Production VLM callers flatten every 256-bit image digest into four ordered
/// words at each placeholder position before calling this low-level helper.
/// Keeping the carrier word-sized preserves the generic paged API while the
/// resulting block hash still receives the full digest.
///
/// Blocks with no image tokens get an empty `Vec<u64>` — equivalent to
/// passing `&[]` to `hash_tokens`, which is what text-only callers do
/// today. Callers that have ANY image positions in the request should
/// build the full `Vec<Vec<u64>>` once and pass `&out[block_idx]` per
/// block; the resulting cache entries are isolated per-image-set so a
/// future text-only request with the same prefix is still a clean miss
/// for the image request's blocks (extra_keys mismatch).
///
/// # Per-model construction
///
/// `token_image_positions` is constructed per-model because each VLM has
/// its own image-tokenization scheme (Qwen3.5 VLM expands one image
/// into N image-token IDs at known positions; PaddleOCR-VL routes
/// images through a different pre-processor). The recommended pattern
/// for an image-aware model is:
///
/// 1. After tokenizing the chat template, walk the token stream and
///    record `(absolute_position, image_content_hash)` for every image-
///    span token. For multi-image prompts, each image's tokens carry
///    that image's hash.
/// 2. Pass the resulting `Vec<(u32, u64)>` to this helper to get the
///    per-block extra_keys.
/// 3. Pass `&per_block[block_idx]` as the `extra_keys` argument to each
///    block-level `register_prefix` / `lookup_prefix` walk. (Today's
///    flat callers pass the same value to `find_cached_prefix` /
///    `register_full_blocks_for_reuse`, which apply it uniformly across
///    every block. Per-block dispatch will land alongside the first
///    image-aware model integration.)
///
/// # Determinism
///
/// Stable order: the output preserves the order in which image positions
/// fall within each block. Two callers passing the same logical image
/// set in different order will produce the same `extra_keys` vectors
/// only if the input `token_image_positions` is also in the same order.
/// Production callers should sort by `token_pos` before invoking to
/// guarantee determinism across reorderings of the input.
///
/// # Examples
///
/// ```ignore
/// // 32 tokens total, block_size = 16 → 2 blocks.
/// // Image at positions 5..10 (hash 0xABCD) — entirely within block 0.
/// // Block 0 carries 5 image-position entries; block 1 has none.
/// let positions: Vec<(u32, u64)> = (5..10).map(|p| (p, 0xABCD)).collect();
/// let per_block = compute_per_block_image_extra_keys(&positions, 2, 16);
/// assert_eq!(per_block[0].len(), 10); // 5 entries × (hash, pos) pairs
/// assert_eq!(per_block[1].len(), 0);
/// ```
///
/// # Parameters
///
/// * `token_image_positions` — `(absolute_token_position, image_identity_word)`
///   pairs. A production image placeholder contributes four consecutive pairs,
///   one per digest word. Positions outside `[0, num_blocks * block_size)` are
///   silently skipped (defensive: a paged request's block_table covers
///   exactly that range, so out-of-range positions cannot affect any
///   block hash). Callers should validate upstream and not rely on this
///   silent skip.
/// * `num_blocks` — number of blocks in the output. Must match the
///   request's `block_table.num_blocks()`.
/// * `block_size` — tokens per block. Must equal the adapter's
///   `block_size`. Zero is rejected (returns an empty vector).
///
/// # Returns
///
/// A `Vec<Vec<u64>>` of length `num_blocks`. Each inner vec is the
/// `extra_keys` payload for that block — pairs of
/// `[image_hash, position_within_block]`. Length is always even per
/// block (every entry contributes a hash + position pair).
pub fn compute_per_block_image_extra_keys(
    token_image_positions: &[(u32, u64)],
    num_blocks: usize,
    block_size: u32,
) -> Vec<Vec<u64>> {
    if block_size == 0 {
        return Vec::new();
    }
    let mut out: Vec<Vec<u64>> = (0..num_blocks).map(|_| Vec::new()).collect();
    let block_size_u32 = block_size;
    for &(token_pos, image_hash) in token_image_positions {
        let block_idx = (token_pos / block_size_u32) as usize;
        if block_idx >= num_blocks {
            // Silently skip out-of-range positions — see param doc.
            continue;
        }
        let pos_within_block = (token_pos % block_size_u32) as u64;
        out[block_idx].push(image_hash);
        out[block_idx].push(pos_within_block);
    }
    out
}

#[cfg(feature = "test-hooks")]
impl PagedKVCacheAdapter {
    #[doc(hidden)]
    pub fn null_block_for_test(&self) -> Option<&Arc<PhysicalBlock>> {
        self.null_block.as_ref()
    }

    #[doc(hidden)]
    pub fn suppress_cold_restore_once_for_test(&self) -> bool {
        self.suppress_cold_restore_once
    }

    #[doc(hidden)]
    pub fn block_table_mut_for_test(&mut self) -> Option<&mut SequenceBlockTable> {
        self.first_unpruned_swa_block = 0;
        self.block_table.as_mut()
    }

    #[doc(hidden)]
    pub fn meta_for_test(&self) -> &PagedMetadataCache {
        &self.meta
    }

    #[doc(hidden)]
    pub fn meta_mut_for_test(&mut self) -> &mut PagedMetadataCache {
        &mut self.meta
    }

    #[doc(hidden)]
    pub fn has_prefill_workspace_for_test(&self) -> bool {
        self.prefill_workspaces.iter().any(Option::is_some)
    }

    #[doc(hidden)]
    pub fn quarantined_block_count_for_test(&self) -> usize {
        self.quarantined_blocks.len()
    }

    #[doc(hidden)]
    pub fn quarantined_block_ids_for_test(&self) -> HashSet<u32> {
        self.quarantined_block_ids.clone()
    }

    #[doc(hidden)]
    pub fn is_gpu_sync_faulted_for_test(&self) -> bool {
        self.gpu_sync_faulted
    }

    #[doc(hidden)]
    pub fn push_native_pool_entry_for_test(
        &mut self,
        key: MxArray,
        value: MxArray,
        k_scale: MxArray,
        v_scale: MxArray,
        dirty: bool,
        generation: u64,
    ) {
        self.native_pool_arrays.push(Some(NativePoolArrays {
            key,
            value,
            k_scale,
            v_scale,
            index: None,
            index_scale: None,
            dirty,
            generation,
        }));
    }

    #[doc(hidden)]
    pub fn native_pool_entry_is_none_for_test(&self, layer: usize) -> bool {
        self.native_pool_arrays[layer].is_none()
    }

    #[doc(hidden)]
    pub fn native_pool_entry_for_test(&self, layer: usize) -> Option<(bool, &MxArray, &MxArray)> {
        self.native_pool_arrays[layer]
            .as_ref()
            .map(|entry| (entry.dirty, &entry.key, &entry.value))
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::sync::Mutex;

    use mlx_paged_attn::{PagedAttentionConfig, SequenceBlockTable};

    use super::{DType, KvInputInfo, KvTensorMeta, PagedAttentionV2Layout, QueryInputInfo};

    pub fn paged_attention_v2_aux_fits(
        layout: PagedAttentionV2Layout,
        num_new_tokens: u32,
        num_query_heads: u32,
        num_kv_heads: u32,
        max_context_len: u32,
        head_size: u32,
    ) -> bool {
        super::paged_attention_v2_aux_fits(
            layout,
            num_new_tokens,
            num_query_heads,
            num_kv_heads,
            max_context_len,
            head_size,
        )
    }

    pub fn paged_attention_v2_partition_upper_bound(
        layout: PagedAttentionV2Layout,
        num_new_tokens: u32,
        num_query_heads: u32,
        num_kv_heads: u32,
        max_context_len: u32,
        head_size: u32,
    ) -> u64 {
        super::paged_attention_v2_partition_upper_bound(
            layout,
            num_new_tokens,
            num_query_heads,
            num_kv_heads,
            max_context_len,
            head_size,
        )
    }

    pub fn metal_io_dtype(cache_dtype: mlx_paged_attn::metal::MetalDtype) -> Result<DType, String> {
        super::metal_io_dtype(cache_dtype)
    }

    pub fn validate_kv_input(
        keys: &KvTensorMeta,
        values: &KvTensorMeta,
        config: &PagedAttentionConfig,
        cache_dtype: mlx_paged_attn::metal::MetalDtype,
    ) -> Result<KvInputInfo, String> {
        super::validate_kv_input(keys, values, config, cache_dtype)
    }

    pub fn validate_query_input(
        queries: &KvTensorMeta,
        config: &PagedAttentionConfig,
        num_layers: usize,
        layer_idx: u32,
    ) -> Result<QueryInputInfo, String> {
        super::validate_query_input(queries, config, num_layers, layer_idx)
    }

    pub fn pool_grow_reserved_bytes(layer_bytes: &[u64], new_layer_bytes: u64) -> u64 {
        super::pool_grow_reserved_bytes(layer_bytes, new_layer_bytes)
    }

    pub fn device_int8_query_from() -> Option<u32> {
        super::device_int8_query_from()
    }

    pub fn device_prefill_mpp_builds() -> bool {
        super::device_prefill_mpp_builds()
    }

    pub fn decode_read_span(context: u32, sliding_window: u32, block_size: u32) -> (u32, u32) {
        super::decode_read_span(context, sliding_window, block_size)
    }

    pub fn build_prefill_block_ids_for_total(
        table: &SequenceBlockTable,
        required_tokens: u32,
        block_size: u32,
    ) -> Result<Vec<i32>, String> {
        super::build_prefill_block_ids_for_total(table, required_tokens, block_size)
    }

    pub fn pool_growth_lock() -> &'static Mutex<()> {
        crate::cache_limit::pool_growth_lock()
    }
}

#[cfg(test)]
mod compact_kv_path_batch_tests {
    use std::sync::{Arc, Mutex};

    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PagedAttentionConfig};

    use super::PagedKVCacheAdapter;
    use crate::array::{DType, MxArray};

    fn make_adapter_pair(
        num_layers: usize,
        cache_dtype: MetalDtype,
        sliding_window: Option<u32>,
    ) -> Option<(PagedKVCacheAdapter, PagedKVCacheAdapter)> {
        if !(crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available()) {
            return None;
        }
        let cfg = PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: 128,
            num_kv_heads: 2,
            num_layers: num_layers as u32,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let num_blocks = 8u32;
        let pool_batch = match LayerKVPool::new(cfg.clone(), num_blocks, num_blocks, cache_dtype) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => return None,
            Err(e) => panic!("LayerKVPool::new (batch) failed: {e}"),
        };
        let pool_ref = Arc::new(
            LayerKVPool::new(cfg, num_blocks, num_blocks, cache_dtype)
                .expect("LayerKVPool::new (ref) failed"),
        );
        let alloc_batch = Arc::new(Mutex::new(BlockAllocator::new(num_blocks, num_blocks, 16)));
        let alloc_ref = Arc::new(Mutex::new(BlockAllocator::new(num_blocks, num_blocks, 16)));
        let (a_batch, a_ref) = match sliding_window {
            Some(sw) => (
                PagedKVCacheAdapter::new_sliding(alloc_batch, pool_batch, 16, sw, 128)
                    .expect("new_sliding (batch)"),
                PagedKVCacheAdapter::new_sliding(alloc_ref, pool_ref, 16, sw, 128)
                    .expect("new_sliding (ref)"),
            ),
            None => (
                PagedKVCacheAdapter::new(alloc_batch, pool_batch, 16).expect("new (batch)"),
                PagedKVCacheAdapter::new(alloc_ref, pool_ref, 16).expect("new (ref)"),
            ),
        };
        Some((a_batch, a_ref))
    }

    fn seed_identical_kv(
        a_batch: &mut PagedKVCacheAdapter,
        a_ref: &mut PagedKVCacheAdapter,
        num_layers: usize,
        num_tokens: usize,
    ) {
        let tokens: Vec<u32> = (1..=num_tokens as u32).collect();
        a_batch.reset_for_new_request(1).unwrap();
        a_ref.reset_for_new_request(1).unwrap();
        a_batch.record_tokens(&tokens).unwrap();
        a_ref.record_tokens(&tokens).unwrap();

        let num_kv_heads = 2usize;
        let head_size = 128usize;
        let total = num_tokens * num_kv_heads * head_size;
        for layer_idx in 0..num_layers {
            let mut k_vals = Vec::with_capacity(total);
            let mut v_vals = Vec::with_capacity(total);
            let layer_scale = 0.25 + (layer_idx as f32) * 0.037;
            for t in 0..num_tokens {
                let tok_scale = 0.5 + ((t * 7 + layer_idx * 3) % 19) as f32 * 0.13;
                for h in 0..num_kv_heads {
                    for d in 0..head_size {
                        let base = (((layer_idx * 131 + t * 53 + h * 29 + d * 11) % 257) as f32
                            - 128.0)
                            / 64.0;
                        k_vals.push(base * layer_scale * tok_scale);
                        let base_v = (((layer_idx * 97 + t * 41 + h * 17 + d * 7) % 251) as f32
                            - 125.0)
                            / 64.0;
                        v_vals.push(base_v * layer_scale * (tok_scale + 0.17));
                    }
                }
            }
            let shape = [num_tokens as i64, num_kv_heads as i64, head_size as i64];
            let k_bf16 = MxArray::from_float32(&k_vals, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v_bf16 = MxArray::from_float32(&v_vals, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a_batch
                .update_keys_values_native(layer_idx as u32, &k_bf16, &v_bf16, 0)
                .unwrap();
            a_ref
                .update_keys_values_native(layer_idx as u32, &k_bf16, &v_bf16, 0)
                .unwrap();
        }
        a_batch.eval_pending_pool_writes().unwrap();
        a_ref.eval_pending_pool_writes().unwrap();
    }

    fn run_single_layer_compact(
        adapter: &mut PagedKVCacheAdapter,
        seq_id: u32,
        anchor: u32,
        accepted_rows: &[usize],
    ) {
        adapter.activate_request(seq_id).unwrap();
        let table = adapter.block_table.as_ref().unwrap();
        let mut src_slots = Vec::new();
        let mut dst_slots = Vec::new();
        for (d, &row) in accepted_rows.iter().enumerate() {
            if row == d {
                continue;
            }
            src_slots.push(table.absolute_slot_index(anchor + row as u32).unwrap());
            dst_slots.push(table.absolute_slot_index(anchor + d as u32).unwrap());
        }
        let n = src_slots.len() as i64;
        let src_arr = MxArray::from_int64(&src_slots, &[n]).unwrap();
        let dst_arr = MxArray::from_int64(&dst_slots, &[n]).unwrap();
        let num_layers = adapter.layer_kv_pool.num_layers();
        let num_kv_heads = adapter.layer_kv_pool.config().num_kv_heads;
        let head_size = adapter.layer_kv_pool.config().head_size;
        let block_size = adapter.block_size;
        adapter
            .compact_kv_path_single_layer(
                &src_arr,
                &dst_arr,
                num_layers,
                num_kv_heads,
                head_size,
                block_size,
            )
            .unwrap();
    }

    #[test]
    fn compact_kv_path_batch_matches_single_layer_bit_identical_bf16_swa() {
        // 39 SWA layers (exact Muse-Glimmer SWA geometry -> spans 3 direct-bound chunks: 14+14+11).
        let num_layers = 39usize;
        let Some((mut a_batch, mut a_ref)) =
            make_adapter_pair(num_layers, MetalDtype::BFloat16, Some(64))
        else {
            return;
        };
        // 28 tokens = anchor 12 + 16 tree rows, crossing block boundary 15 -> 16.
        seed_identical_kv(&mut a_batch, &mut a_ref, num_layers, 28);

        // Verify kv_mode == 1 (BF16 vLLM x=8).
        assert_eq!(a_batch.native_path_commit_pool_arrays(0).unwrap().4, 1);

        // Pass 1: cross-block non-contiguous tree compaction (`17->14, 21->15, 26->16`).
        let path1 = [0usize, 1, 5, 9, 14];
        a_batch.compact_kv_path_for(1, 12, &path1).unwrap();
        run_single_layer_compact(&mut a_ref, 1, 12, &path1);

        // Pass 2: overlapping sequential compaction (`14->13, 15->14, 17->15, 18->16`)
        // chained directly on top of Pass 1's lazy batched outputs (verifying MLX
        // intra-CB RAW/WAR/WAW barriers across consecutive batched compactions!).
        let path2 = [0usize, 2, 3, 5, 6];
        a_batch.compact_kv_path_for(1, 12, &path2).unwrap();
        run_single_layer_compact(&mut a_ref, 1, 12, &path2);

        a_batch.eval_pending_pool_writes().unwrap();
        a_ref.eval_pending_pool_writes().unwrap();

        for layer_idx in 0..num_layers as u32 {
            let (kb, vb, _, _, _) = a_batch.native_path_commit_pool_arrays(layer_idx).unwrap();
            let (kr, vr, _, _, _) = a_ref.native_path_commit_pool_arrays(layer_idx).unwrap();
            let kb_bits = kb.to_uint16_native().unwrap();
            let kr_bits = kr.to_uint16_native().unwrap();
            assert_eq!(
                kb_bits, kr_bits,
                "kv_mode=1 BF16 SWA layer {layer_idx} K pool must be 0-ULP bit-identical"
            );
            let vb_bits = vb.to_uint16_native().unwrap();
            let vr_bits = vr.to_uint16_native().unwrap();
            assert_eq!(
                vb_bits, vr_bits,
                "kv_mode=1 BF16 SWA layer {layer_idx} V pool must be 0-ULP bit-identical"
            );
        }
    }

    #[test]
    fn compact_kv_path_batch_matches_single_layer_bit_identical_int8_full() {
        // 13 Full layers (exact Muse-Glimmer Full geometry -> spans 2 direct-bound chunks: 7+6).
        let num_layers = 13usize;
        let Some((mut a_batch, mut a_ref)) = make_adapter_pair(num_layers, MetalDtype::Int8, None)
        else {
            return;
        };
        // 28 tokens = anchor 12 + 16 tree rows, crossing block boundary 15 -> 16.
        seed_identical_kv(&mut a_batch, &mut a_ref, num_layers, 28);

        // Verify kv_mode == 3 (INT8 vLLM x=16 + FP32 scale planes).
        assert_eq!(a_batch.native_path_commit_pool_arrays(0).unwrap().4, 3);

        // Pass 1: cross-block non-contiguous tree compaction (`17->14, 21->15, 26->16`).
        let path1 = [0usize, 1, 5, 9, 14];
        a_batch.compact_kv_path_for(1, 12, &path1).unwrap();
        run_single_layer_compact(&mut a_ref, 1, 12, &path1);

        // Pass 2: overlapping sequential compaction (`14->13, 15->14, 17->15, 18->16`)
        // chained directly on top of Pass 1's lazy batched outputs.
        let path2 = [0usize, 2, 3, 5, 6];
        a_batch.compact_kv_path_for(1, 12, &path2).unwrap();
        run_single_layer_compact(&mut a_ref, 1, 12, &path2);

        a_batch.eval_pending_pool_writes().unwrap();
        a_ref.eval_pending_pool_writes().unwrap();

        for layer_idx in 0..num_layers as u32 {
            let (kb, vb, ksb, vsb, _) = a_batch.native_path_commit_pool_arrays(layer_idx).unwrap();
            let (kr, vr, ksr, vsr, _) = a_ref.native_path_commit_pool_arrays(layer_idx).unwrap();
            assert_eq!(
                kb.to_int8().unwrap(),
                kr.to_int8().unwrap(),
                "kv_mode=3 INT8 Full layer {layer_idx} K pool must be 0-ULP bit-identical"
            );
            assert_eq!(
                vb.to_int8().unwrap(),
                vr.to_int8().unwrap(),
                "kv_mode=3 INT8 Full layer {layer_idx} V pool must be 0-ULP bit-identical"
            );
            let ksb_bits: Vec<u32> = ksb
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let ksr_bits: Vec<u32> = ksr
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                ksb_bits, ksr_bits,
                "kv_mode=3 INT8 Full layer {layer_idx} K scale must be 0-ULP bit-identical"
            );
            let vsb_bits: Vec<u32> = vsb
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let vsr_bits: Vec<u32> = vsr
                .to_float32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                vsb_bits, vsr_bits,
                "kv_mode=3 INT8 Full layer {layer_idx} V scale must be 0-ULP bit-identical"
            );
        }
    }

    #[test]
    fn muse_qkv_prep_d128_accepts_lazy_transposed_bf16_view() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let num_q_heads = 4u32;
        let num_kv_heads = 1u32;
        let head_size = 128u32;
        let block_size = 16u32;
        let num_blocks = 4u32;
        let cols = (num_q_heads + 2 * num_kv_heads) * head_size; // 768
        let rows = 5u32;

        let make_adapter = || {
            let pool_cfg = PagedAttentionConfig {
                block_size,
                num_kv_heads,
                head_size,
                num_layers: 1,
                ..PagedAttentionConfig::default()
            };
            let pool = Arc::new(
                LayerKVPool::new_for_test(pool_cfg, num_blocks, 1, MetalDtype::BFloat16).unwrap(),
            );
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(
                num_blocks, num_blocks, block_size,
            )));
            let mut adapter = PagedKVCacheAdapter::new(alloc, pool, block_size).unwrap();
            adapter.reset_for_new_request(1).unwrap();
            adapter.reserve_rows(rows).unwrap();
            adapter
        };

        let mut a_contig = make_adapter();
        let mut a_transposed = make_adapter();

        let data: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let contig = MxArray::from_float32(&data, &[rows as i64, cols as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        contig.eval();

        // Build a lazy non-contiguous transposed view [rows, cols] whose column
        // stride != 1 (transpose of contiguous [cols, rows]).
        let mut t_data = vec![0.0f32; (rows * cols) as usize];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                t_data[c * rows as usize + r] = data[r * cols as usize + c];
            }
        }
        let col_major = MxArray::from_float32(&t_data, &[cols as i64, rows as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        col_major.eval();
        let lazy_transposed = col_major.transpose(Some(&[1, 0])).unwrap();

        let slot_mapping = MxArray::from_int64(&[0, 1, 2, 3, 4], &[rows as i64]).unwrap();
        let offsets = MxArray::from_int32(&[0, 1, 2, 3, 4], &[rows as i64]).unwrap();

        let q_c = a_contig
            .muse_qkv_prep_d128(
                0,
                &contig,
                Some(&offsets),
                &slot_mapping,
                num_q_heads,
                1.0 / (head_size as f32).sqrt(),
                1e-6,
                128,
                500_000.0,
                1.0,
                false,
            )
            .unwrap();
        let q_t = a_transposed
            .muse_qkv_prep_d128(
                0,
                &lazy_transposed,
                Some(&offsets),
                &slot_mapping,
                num_q_heads,
                1.0 / (head_size as f32).sqrt(),
                1e-6,
                128,
                500_000.0,
                1.0,
                false,
            )
            .unwrap();

        a_contig.eval_pending_pool_writes().unwrap();
        a_transposed.eval_pending_pool_writes().unwrap();
        assert_eq!(
            q_c.astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
            q_t.astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
            "lazy transposed BF16 qkv_gate must match contiguous query output bit-for-bit"
        );
        let (kc, vc, _, _, _) = a_contig.native_path_commit_pool_arrays(0).unwrap();
        let (kt, vt, _, _, _) = a_transposed.native_path_commit_pool_arrays(0).unwrap();
        assert_eq!(
            kc.astype(DType::Float32).unwrap().to_float32_vec().unwrap(),
            kt.astype(DType::Float32).unwrap().to_float32_vec().unwrap(),
            "lazy transposed BF16 qkv_gate must match contiguous K pool writes bit-for-bit"
        );
        assert_eq!(
            vc.astype(DType::Float32).unwrap().to_float32_vec().unwrap(),
            vt.astype(DType::Float32).unwrap().to_float32_vec().unwrap(),
            "lazy transposed BF16 qkv_gate must match contiguous V pool writes bit-for-bit"
        );
    }
}

#[cfg(test)]
mod muse_verify_m32_tests {
    use std::sync::{Arc, Mutex};

    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::prefill_plan::Pass;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PagedAttentionConfig};

    use super::{PagedKVCacheAdapter, PagedVerifyMultiLaneSpec};
    use crate::array::{DType, MxArray};

    fn make_muse_adapter(
        num_layers: usize,
        num_blocks: u32,
        cache_dtype: MetalDtype,
        sliding_window: Option<u32>,
        activations: crate::transformer::Activations,
    ) -> Option<PagedKVCacheAdapter> {
        if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
            return None;
        }
        let cfg = PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 512,
            head_size: 128,
            num_kv_heads: 2,
            num_layers: num_layers as u32,
            max_seq_len: Some(num_blocks * 16),
            max_batch_size: Some(8),
        };
        let pool = match LayerKVPool::new(cfg, num_blocks, num_blocks, cache_dtype) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => return None,
            Err(e) => panic!("LayerKVPool::new failed: {e}"),
        };
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(num_blocks, num_blocks, 16)));
        let mut adapter = match sliding_window {
            Some(sw) => {
                PagedKVCacheAdapter::new_sliding(alloc, pool, 16, sw, num_blocks * 16 + 4096)
                    .expect("new_sliding")
            }
            None => PagedKVCacheAdapter::new(alloc, pool, 16).expect("new"),
        };
        adapter.set_activations(activations);
        Some(adapter)
    }

    fn bf16_round(x: f32) -> f32 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
        f32::from_bits(rounded)
    }

    fn synth_val(seed: usize) -> f32 {
        let mut x = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        let u = ((x >> 40) & 0xffff) as f32 / 65535.0;
        bf16_round((u - 0.5) * 0.6)
    }

    /// Build a deterministic non-causal branching tree of `rows` nodes (`1..=16`):
    /// root `0` (depth 0), up to 4 branches whose siblings cannot attend each other.
    fn build_branching_tree(rows: u32) -> Vec<[u32; 2]> {
        let parents: [Option<usize>; 16] = [
            None,     // 0: root (d=0)
            Some(0),  // 1: branch A (d=1)
            Some(1),  // 2: branch A (d=2)
            Some(2),  // 3: branch A (d=3)
            Some(0),  // 4: branch B (d=1)
            Some(4),  // 5: branch B (d=2)
            Some(0),  // 6: branch C (d=1)
            Some(6),  // 7: branch C (d=2)
            Some(7),  // 8: branch C (d=3)
            Some(8),  // 9: branch C (d=4)
            Some(4),  // 10: sub-branch B2 (d=2)
            Some(10), // 11: sub-branch B2 (d=3)
            Some(1),  // 12: sub-branch A2 (d=2)
            Some(12), // 13: sub-branch A2 (d=3)
            Some(6),  // 14: sub-branch C2 (d=2)
            Some(14), // 15: sub-branch C2 (d=3)
        ];
        let mut out = Vec::with_capacity(rows as usize);
        for node in 0..rows as usize {
            let mut mask = 1u32 << node;
            let mut depth = 0u32;
            let mut cur = parents[node];
            while let Some(p) = cur {
                mask |= 1u32 << p;
                depth += 1;
                cur = parents[p];
            }
            out.push([mask, depth]);
        }
        out
    }

    fn tree_rows_array(tree: &[[u32; 2]]) -> MxArray {
        let mut flat = Vec::with_capacity(tree.len() * 2);
        for &[m, d] in tree {
            flat.push(m);
            flat.push(d);
        }
        MxArray::from_uint32(&flat, &[tree.len() as i64, 2]).unwrap()
    }

    /// Quantize/dequantize a `[T, 2, 128]` tensor the same way the INT8 vLLM
    /// store does (per-token-head absmax / 127) so CPU reference isolates
    /// attention math accuracy from KV store quantization.
    fn sim_stored_kv(vals: &[f32], num_tokens: usize, int8_pool: bool) -> Vec<f32> {
        if !int8_pool {
            return vals.to_vec();
        }
        let mut out = vec![0.0f32; vals.len()];
        for t in 0..num_tokens {
            for h in 0..2usize {
                let base = (t * 2 + h) * 128;
                let mut amax = 0.0f32;
                for d in 0..128 {
                    amax = amax.max(vals[base + d].abs());
                }
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                for d in 0..128 {
                    let q = (vals[base + d] * inv).round().clamp(-127.0, 127.0);
                    out[base + d] = q * scale;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_reference_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        committed: usize,
        rows: usize,
        sliding_window: usize,
        tree: Option<&[[u32; 2]]>,
        gate: Option<&[f32]>,
    ) -> Vec<f32> {
        let num_q_heads = 32usize;
        let num_kv_heads = 2usize;
        let group = 16usize;
        let d = 128usize;
        let scale = 1.0f64 / (d as f64).sqrt();
        let visible = committed + rows;
        let mut out = vec![0.0f32; rows * num_q_heads * d];
        for r in 0..rows {
            let (mask, depth) = tree.map_or((0u32, r as u32), |t| (t[r][0], t[r][1]));
            let q_end = committed + depth as usize + 1;
            let lower = if sliding_window > 0 && q_end > sliding_window {
                q_end - sliding_window
            } else {
                0
            };
            let upper = if tree.is_some() {
                visible
            } else {
                q_end.min(visible)
            };
            for qh in 0..num_q_heads {
                let kvh = qh / group;
                let q_off = (r * num_q_heads + qh) * d;
                let mut scores = Vec::with_capacity(upper.saturating_sub(lower));
                let mut max_s = f64::NEG_INFINITY;
                for kp in lower..upper {
                    let ok = if let Some(tr) = tree {
                        if kp < committed {
                            true
                        } else {
                            let kn = kp - committed;
                            let mut vis = kn < 32 && ((mask >> kn) & 1) != 0;
                            if vis && sliding_window > 0 && depth as usize >= sliding_window {
                                vis = (committed + tr[kn][1] as usize) >= lower;
                            }
                            vis
                        }
                    } else {
                        true
                    };
                    if !ok {
                        continue;
                    }
                    let k_off = (kp * num_kv_heads + kvh) * d;
                    let mut dot = 0.0f64;
                    for i in 0..d {
                        dot += f64::from(q[q_off + i]) * f64::from(k[k_off + i]);
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((kp, s));
                }
                let mut denom = 0.0f64;
                let mut acc = [0.0f64; 128];
                for &(kp, s) in &scores {
                    let w = (s - max_s).exp();
                    denom += w;
                    let v_off = (kp * num_kv_heads + kvh) * d;
                    for i in 0..d {
                        acc[i] += w * f64::from(v[v_off + i]);
                    }
                }
                let o_off = (r * num_q_heads + qh) * d;
                for i in 0..d {
                    let mut val = if denom > 0.0 {
                        (acc[i] / denom) as f32
                    } else {
                        0.0f32
                    };
                    if let Some(g) = gate {
                        let gx = bf16_round(g[o_off + i]);
                        let sig = bf16_round(1.0 / (1.0 + (-gx).exp()));
                        val = bf16_round(bf16_round(val) * sig);
                    }
                    out[o_off + i] = val;
                }
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite value at index {i}: actual={x}, expected={y}"
            );
            let d = (x - y).abs();
            if d > worst {
                worst = d;
            }
        }
        worst
    }

    fn stage_q_4d(q_3d: &MxArray, total_rows: usize) -> MxArray {
        let chunk_stride = if total_rows > 1 && total_rows <= 32 {
            (total_rows + 7).div_ceil(32) * 32
        } else {
            total_rows.div_ceil(32) * 32
        }
        .max(32);
        let q_f32 = q_3d
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let mut staged = vec![0.0f32; 2 * chunk_stride * 16 * 128];
        for r in 0..total_rows {
            for kvh in 0..2usize {
                for g in 0..16usize {
                    let src = (r * 32 + kvh * 16 + g) * 128;
                    let dst = ((kvh * chunk_stride + r) * 16 + g) * 128;
                    staged[dst..dst + 128].copy_from_slice(&q_f32[src..src + 128]);
                }
            }
        }
        let arr = MxArray::from_float32(&staged, &[2, chunk_stride as i64, 16, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        arr.eval();
        arr
    }

    #[test]
    fn verify_tree_m32_solo_accuracy_bf16_swa_and_int8_full() {
        let Some(probe) = make_muse_adapter(
            1,
            16,
            MetalDtype::BFloat16,
            None,
            crate::transformer::Activations::Bf16,
        ) else {
            return;
        };
        if !probe.supports_muse_verify_multi_lane(32) {
            return;
        }
        drop(probe);

        let scale = 1.0f32 / 128.0f32.sqrt();
        // Cover rows = 1, 4, 8, 12, 16; has_tree = 0/1; L = 16, 256, 1024, 4096;
        // SWA window = 2048 (BF16) and Full INT8 window = 0 (both q8 and q8q).
        let cases: &[(
            MetalDtype,
            Option<u32>,
            crate::transformer::Activations,
            u32,
            u32,
            bool,
        )] = &[
            (
                MetalDtype::BFloat16,
                Some(2048),
                crate::transformer::Activations::Bf16,
                16,
                1,
                false,
            ),
            (
                MetalDtype::BFloat16,
                Some(2048),
                crate::transformer::Activations::Bf16,
                256,
                4,
                true,
            ),
            (
                MetalDtype::BFloat16,
                Some(2048),
                crate::transformer::Activations::Bf16,
                1024,
                8,
                false,
            ),
            (
                MetalDtype::BFloat16,
                Some(2048),
                crate::transformer::Activations::Bf16,
                2400,
                12,
                true,
            ),
            (
                MetalDtype::BFloat16,
                Some(2048),
                crate::transformer::Activations::Bf16,
                4096,
                16,
                true,
            ),
            (
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Auto,
                16,
                1,
                true,
            ),
            (
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Auto,
                256,
                4,
                false,
            ),
            (
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Auto,
                1024,
                8,
                true,
            ),
            (
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Auto,
                4096,
                12,
                true,
            ),
            (
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Auto,
                4096,
                16,
                false,
            ),
            (
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Bf16,
                1024,
                16,
                true,
            ),
        ];

        for &(dtype, sw, act, committed, rows, has_tree) in cases {
            let total = (committed + rows) as usize;
            let num_blocks = ((total as u32).div_ceil(16) + 4).max(16);
            let mut adapter = make_muse_adapter(1, num_blocks, dtype, sw, act).unwrap();
            let toks: Vec<u32> = (1..=total as u32).collect();
            adapter.reset_for_new_request(1).unwrap();
            adapter.record_tokens(&toks).unwrap();

            let k_raw: Vec<f32> = (0..total * 2 * 128)
                .map(|i| synth_val(i + 17 + committed as usize))
                .collect();
            let v_raw: Vec<f32> = (0..total * 2 * 128)
                .map(|i| synth_val(i + 91_003 + rows as usize))
                .collect();
            let q_raw: Vec<f32> = (0..rows as usize * 32 * 128)
                .map(|i| synth_val(i + 500_007 + total))
                .collect();

            let k_arr = MxArray::from_float32(&k_raw, &[total as i64, 2, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v_arr = MxArray::from_float32(&v_raw, &[total as i64, 2, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let q_arr = MxArray::from_float32(&q_raw, &[rows as i64, 32, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            adapter
                .update_keys_values_native(0, &k_arr, &v_arr, 0)
                .unwrap();
            adapter.eval_pending_pool_writes().unwrap();

            let tree_vec = has_tree.then(|| build_branching_tree(rows));
            let out_gpu = if let Some(ref tv) = tree_vec {
                let tr = tree_rows_array(tv);
                adapter
                    .paged_prefill_attention_tree_with_slot(
                        0,
                        &q_arr,
                        committed,
                        &tr,
                        Pass::VerifyTree,
                        scale,
                        0,
                    )
                    .unwrap()
            } else {
                adapter
                    .paged_prefill_attention_with_slot(
                        0,
                        &q_arr,
                        committed,
                        Pass::VerifyTree,
                        scale,
                        0,
                    )
                    .unwrap()
            };
            let got = out_gpu
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let k_ref = sim_stored_kv(&k_raw, total, dtype == MetalDtype::Int8);
            let v_ref = sim_stored_kv(&v_raw, total, dtype == MetalDtype::Int8);
            let expected = cpu_reference_attention(
                &q_raw,
                &k_ref,
                &v_ref,
                committed as usize,
                rows as usize,
                sw.unwrap_or(0) as usize,
                tree_vec.as_deref(),
                None,
            );
            let diff = max_abs_diff(&got, &expected);
            let tol = if dtype == MetalDtype::Int8 {
                0.02
            } else {
                0.01
            };
            assert!(
                diff <= tol,
                "solo M=32 mismatch (dtype={dtype:?}, sw={sw:?}, act={act:?}, L={committed}, \
                 rows={rows}, has_tree={has_tree}): max_abs_diff={diff} > {tol}"
            );
        }
    }

    #[test]
    fn verify_tree_m32_batched_multi_lane_parity_2_3_4_lanes() {
        let Some(probe) = make_muse_adapter(
            1,
            16,
            MetalDtype::BFloat16,
            None,
            crate::transformer::Activations::Bf16,
        ) else {
            return;
        };
        if !probe.supports_muse_verify_multi_lane(32) {
            return;
        }
        drop(probe);

        let scale = 1.0f32 / 128.0f32.sqrt();

        // Test 2-lane, 3-lane, and 4-lane configurations across:
        //  - INT8 Full (`Auto` -> mixed q8 + q8q straddling 256, plus all-q8q)
        //  - BF16 SWA (`window = 2048`, crossing window boundary)
        //  - Non-causal branching trees + causal lanes mixed in one wave
        //  - Fused strided 2D gate (`combined[:, v_end..]`) AND ungated (`None`)
        let waves: &[(&str, MetalDtype, Option<u32>, bool, &[(u32, u32, bool)])] = &[
            (
                "2-lane INT8 mixed tree+causal + strided gate",
                MetalDtype::Int8,
                None,
                true,
                &[(1024, 8, true), (2048, 12, false)],
            ),
            (
                "3-lane SWA BF16 crossing window 2048 + gate",
                MetalDtype::BFloat16,
                Some(2048),
                true,
                &[(64, 4, false), (2100, 16, true), (3200, 9, true)],
            ),
            (
                "4-lane INT8 mixed q8/q8q straddling 256 + odd rows + strided gate",
                MetalDtype::Int8,
                None,
                true,
                &[
                    (64, 1, false),
                    (512, 8, true),
                    (1536, 12, true),
                    (4096, 15, false),
                ],
            ),
            (
                "4-lane uniform r=16 INT8 Full ungated",
                MetalDtype::Int8,
                None,
                false,
                &[
                    (1024, 16, true),
                    (1024, 16, true),
                    (2048, 16, true),
                    (4096, 16, true),
                ],
            ),
        ];

        for &(label, dtype, sw, use_strided_gate, lane_cfgs) in waves {
            let total_blocks: u32 = lane_cfgs
                .iter()
                .map(|&(c, r, _)| (c + r).div_ceil(16) + 2)
                .sum::<u32>()
                + 16;
            let mut adapter = make_muse_adapter(
                1,
                total_blocks,
                dtype,
                sw,
                crate::transformer::Activations::Auto,
            )
            .unwrap();

            let total_rows: usize = lane_cfgs.iter().map(|&(_, r, _)| r as usize).sum();
            let mut q_all_raw = Vec::with_capacity(total_rows * 32 * 128);
            let mut tree_arrays: Vec<Option<MxArray>> = Vec::with_capacity(lane_cfgs.len());
            let mut solo_refs: Vec<Vec<f32>> = Vec::with_capacity(lane_cfgs.len());

            // Seed each lane's KV independently.
            for (idx, &(committed, rows, has_tree)) in lane_cfgs.iter().enumerate() {
                let seq_id = (idx + 1) as u32;
                let total = (committed + rows) as usize;
                let toks: Vec<u32> = (0..total as u32)
                    .map(|t| seq_id * 100_000 + t + 1)
                    .collect();
                adapter.activate_request(seq_id).unwrap();
                adapter.record_tokens(&toks).unwrap();

                let k_raw: Vec<f32> = (0..total * 2 * 128)
                    .map(|i| synth_val(i + seq_id as usize * 1_000_003))
                    .collect();
                let v_raw: Vec<f32> = (0..total * 2 * 128)
                    .map(|i| synth_val(i + seq_id as usize * 2_000_003))
                    .collect();
                let k_arr = MxArray::from_float32(&k_raw, &[total as i64, 2, 128])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let v_arr = MxArray::from_float32(&v_raw, &[total as i64, 2, 128])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                adapter
                    .update_keys_values_native(0, &k_arr, &v_arr, 0)
                    .unwrap();

                let q_lane_raw: Vec<f32> = (0..rows as usize * 32 * 128)
                    .map(|i| synth_val(i + seq_id as usize * 3_000_007))
                    .collect();
                q_all_raw.extend_from_slice(&q_lane_raw);

                tree_arrays.push(has_tree.then(|| tree_rows_array(&build_branching_tree(rows))));
            }
            adapter.eval_pending_pool_writes().unwrap();

            // Build optional strided 2D gate (mimicking `combined[:, v_end..v_end+q_dim]`).
            let q_dim = 32usize * 128;
            let prefix_cols = 256usize;
            let stride_cols = prefix_cols + q_dim;
            let gate_raw: Vec<f32> = (0..total_rows * q_dim)
                .map(|i| synth_val(i + 777_777) * 3.0)
                .collect();
            let gate_view = if use_strided_gate {
                let mut combined = vec![0.0f32; total_rows * stride_cols];
                for r in 0..total_rows {
                    combined[r * stride_cols + prefix_cols..r * stride_cols + stride_cols]
                        .copy_from_slice(&gate_raw[r * q_dim..(r + 1) * q_dim]);
                }
                let full =
                    MxArray::from_float32(&combined, &[total_rows as i64, stride_cols as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                full.eval();
                Some(
                    full.slice(
                        &[0, prefix_cols as i64],
                        &[total_rows as i64, stride_cols as i64],
                    )
                    .unwrap(),
                )
            } else {
                None
            };

            // Compute per-lane solo references (+ explicit sigmoid gate if gated).
            let mut row_off = 0usize;
            for (idx, &(committed, rows, _)) in lane_cfgs.iter().enumerate() {
                let seq_id = (idx + 1) as u32;
                let r_us = rows as usize;
                let q_slice = &q_all_raw[row_off * q_dim..(row_off + r_us) * q_dim];
                let q_arr = MxArray::from_float32(q_slice, &[rows as i64, 32, 128])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                adapter.activate_request(seq_id).unwrap();
                let solo = if let Some(ref tr) = tree_arrays[idx] {
                    adapter
                        .paged_prefill_attention_tree_with_slot(
                            0,
                            &q_arr,
                            committed,
                            tr,
                            Pass::VerifyTree,
                            scale,
                            idx,
                        )
                        .unwrap()
                } else {
                    adapter
                        .paged_prefill_attention_with_slot(
                            0,
                            &q_arr,
                            committed,
                            Pass::VerifyTree,
                            scale,
                            idx,
                        )
                        .unwrap()
                };
                let mut solo_f32 = solo
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                if use_strided_gate {
                    let g_slice = &gate_raw[row_off * q_dim..(row_off + r_us) * q_dim];
                    for (o, &g) in solo_f32.iter_mut().zip(g_slice.iter()) {
                        let gx = bf16_round(g);
                        let sig = bf16_round(1.0 / (1.0 + (-gx).exp()));
                        *o = bf16_round(bf16_round(*o) * sig);
                    }
                }
                solo_refs.push(solo_f32);
                row_off += r_us;
            }

            // Run ONE single-dispatch batched multi-lane call!
            let q_all_3d =
                MxArray::from_float32(&q_all_raw, &[total_rows as i64, 32, 128]).unwrap();
            let q_staged = if crate::accelerator::cuda_ops_available() {
                q_all_3d.astype(DType::BFloat16).unwrap()
            } else {
                stage_q_4d(&q_all_3d, total_rows)
            };
            let mut specs = Vec::with_capacity(lane_cfgs.len());
            let mut q_off = 0u32;
            for (idx, &(committed, rows, _)) in lane_cfgs.iter().enumerate() {
                specs.push(PagedVerifyMultiLaneSpec {
                    seq_id: (idx + 1) as u32,
                    committed,
                    rows,
                    q_row_offset: q_off,
                    tree_rows: tree_arrays[idx].as_ref(),
                });
                q_off += rows;
            }
            let batched = adapter
                .paged_prefill_attention_multi_lane_m32(
                    0,
                    &q_staged,
                    gate_view.as_ref(),
                    &specs,
                    32,
                    scale,
                )
                .unwrap();
            let batched_f32 = batched
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();

            let mut off = 0usize;
            for (idx, &(_, rows, _)) in lane_cfgs.iter().enumerate() {
                let len = rows as usize * q_dim;
                let diff = max_abs_diff(&batched_f32[off..off + len], &solo_refs[idx]);
                assert!(
                    diff <= 0.01,
                    "{label}: lane {idx} batched vs solo max_abs_diff={diff} > 0.01"
                );
                off += len;
            }
        }
    }

    #[test]
    fn verify_tree_m32_deep_65k_block_table_cache_and_chunk_1024() {
        let Some(probe) = make_muse_adapter(
            1,
            16,
            MetalDtype::Int8,
            None,
            crate::transformer::Activations::Auto,
        ) else {
            return;
        };
        if !probe.supports_muse_verify_multi_lane(32) {
            return;
        }
        drop(probe);

        let scale = 1.0f32 / 128.0f32.sqrt();

        // 1. Deep 65,536-token context across 2 layers (exercises `block_table`
        //    validation cache hit on layer 1 + Apple10 M=32 VerifyTree at 64K).
        let committed = 65_536u32;
        let rows = 16u32;
        let total = (committed + rows) as usize;
        let num_blocks = (total as u32).div_ceil(16) + 2;
        let mut adapter = make_muse_adapter(
            2,
            num_blocks,
            MetalDtype::Int8,
            None,
            crate::transformer::Activations::Auto,
        )
        .unwrap();
        let toks: Vec<u32> = (1..=total as u32).collect();
        adapter.reset_for_new_request(1).unwrap();
        adapter.record_tokens(&toks).unwrap();

        // Fill KV with a deterministic periodic pattern (tile 256 tokens -> fast setup,
        // non-trivial distinct keys/values across the full 64K context).
        let period = 256usize;
        let k_period: Vec<f32> = (0..period * 2 * 128).map(|i| synth_val(i + 41)).collect();
        let v_period: Vec<f32> = (0..period * 2 * 128)
            .map(|i| synth_val(i + 123_457))
            .collect();
        let k_p_arr = MxArray::from_float32(&k_period, &[period as i64, 2, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v_p_arr = MxArray::from_float32(&v_period, &[period as i64, 2, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let full_reps = total / period;
        let rem = total % period;
        let k_tile = k_p_arr.tile(&[full_reps as i32, 1, 1]).unwrap();
        let v_tile = v_p_arr.tile(&[full_reps as i32, 1, 1]).unwrap();
        let k_rem = k_p_arr.slice_axis(0, 0, rem as i64).unwrap();
        let v_rem = v_p_arr.slice_axis(0, 0, rem as i64).unwrap();
        let k_64k = MxArray::concatenate(&k_tile, &k_rem, 0).unwrap();
        let v_64k = MxArray::concatenate(&v_tile, &v_rem, 0).unwrap();
        for layer in 0..2u32 {
            adapter
                .update_keys_values_native(layer, &k_64k, &v_64k, 0)
                .unwrap();
        }
        adapter.eval_pending_pool_writes().unwrap();

        let q_raw: Vec<f32> = (0..rows as usize * 32 * 128)
            .map(|i| synth_val(i + 9_999_991))
            .collect();
        let q_arr = MxArray::from_float32(&q_raw, &[rows as i64, 32, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let tree = build_branching_tree(rows);
        let tr = tree_rows_array(&tree);

        let out_l0 = adapter
            .paged_prefill_attention_tree_with_slot(
                0,
                &q_arr,
                committed,
                &tr,
                Pass::VerifyTree,
                scale,
                0,
            )
            .unwrap();
        // Layer 1 hits the thread-local `block_table` validation cache and
        // produces identical outputs since both layers hold identical KV.
        let out_l1 = adapter
            .paged_prefill_attention_tree_with_slot(
                1,
                &q_arr,
                committed,
                &tr,
                Pass::VerifyTree,
                scale,
                0,
            )
            .unwrap();
        let f0 = out_l0
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let f1 = out_l1
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(
            f0, f1,
            "64K layer 0 vs cached layer 1 must be bit-identical"
        );
        assert!(
            f0.iter().all(|v| v.is_finite()),
            "64K outputs must be finite"
        );

        // Also check single-dispatch multi-lane (2 lanes pointing at seq 1) matches solo!
        let q_2x = MxArray::concatenate(&q_arr, &q_arr, 0).unwrap();
        let q_staged = if crate::accelerator::cuda_ops_available() {
            q_2x.astype(DType::BFloat16).unwrap()
        } else {
            stage_q_4d(&q_2x, (rows * 2) as usize)
        };
        let specs = [
            PagedVerifyMultiLaneSpec {
                seq_id: 1,
                committed,
                rows,
                q_row_offset: 0,
                tree_rows: Some(&tr),
            },
            PagedVerifyMultiLaneSpec {
                seq_id: 1,
                committed,
                rows,
                q_row_offset: rows,
                tree_rows: Some(&tr),
            },
        ];
        let out_batch = adapter
            .paged_prefill_attention_multi_lane_m32(0, &q_staged, None, &specs, 32, scale)
            .unwrap();
        let fb = out_batch
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let half = f0.len();
        let d0 = max_abs_diff(&fb[..half], &f0);
        let d1 = max_abs_diff(&fb[half..], &f0);
        assert!(
            d0 <= 0.005 && d1 <= 0.005,
            "64K 2-lane batched vs solo diff: lane0={d0}, lane1={d1}"
        );

        // 2. SLC multi-pass `rows = 1024` prefill parity (`dispatch_muse_chunk_attention`
        //    with `chunk_splits = 1` multi-pass fix). `32,768 + 1,024 = 33,792` tokens
        //    = `1,056` 32-token pages >= `2 * 512` (4 MiB INT8 pass budget), genuinely
        //    exercising 2 SLC passes + cross-pass barrier + FP32 state resume!
        let pref_committed = 32_768u32;
        let pref_rows = 1024u32;
        let pref_total = (pref_committed + pref_rows) as usize;
        let pref_blocks = (pref_total as u32).div_ceil(16) + 2;
        let mut pref_adapter = make_muse_adapter(
            1,
            pref_blocks,
            MetalDtype::Int8,
            None,
            crate::transformer::Activations::Auto,
        )
        .unwrap();
        let pref_toks: Vec<u32> = (1..=pref_total as u32).collect();
        pref_adapter.reset_for_new_request(1).unwrap();
        pref_adapter.record_tokens(&pref_toks).unwrap();
        let kp_raw: Vec<f32> = (0..pref_total * 2 * 128)
            .map(|i| synth_val(i + 303))
            .collect();
        let vp_raw: Vec<f32> = (0..pref_total * 2 * 128)
            .map(|i| synth_val(i + 707_707))
            .collect();
        let qp_raw: Vec<f32> = (0..pref_rows as usize * 32 * 128)
            .map(|i| synth_val(i + 1_234_567))
            .collect();
        let kp_arr = MxArray::from_float32(&kp_raw, &[pref_total as i64, 2, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let vp_arr = MxArray::from_float32(&vp_raw, &[pref_total as i64, 2, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let qp_arr = MxArray::from_float32(&qp_raw, &[pref_rows as i64, 32, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        pref_adapter
            .update_keys_values_native(0, &kp_arr, &vp_arr, 0)
            .unwrap();
        pref_adapter.eval_pending_pool_writes().unwrap();

        let out_1024 = pref_adapter
            .paged_prefill_attention_with_slot(0, &qp_arr, pref_committed, Pass::Prefill, scale, 0)
            .unwrap();
        let got_1024 = out_1024
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        // Verify sampled rows (first, middle, last) against exact CPU reference.
        let kp_ref = sim_stored_kv(&kp_raw, pref_total, true);
        let vp_ref = sim_stored_kv(&vp_raw, pref_total, true);
        for &sample_row in &[0usize, 511, 1023] {
            let q_dim = 32 * 128;
            let expected_row = cpu_reference_attention(
                &qp_raw[sample_row * q_dim..(sample_row + 1) * q_dim],
                &kp_ref,
                &vp_ref,
                pref_committed as usize + sample_row,
                1,
                0,
                None,
                None,
            );
            let diff = max_abs_diff(
                &got_1024[sample_row * q_dim..(sample_row + 1) * q_dim],
                &expected_row,
            );
            assert!(
                diff <= 0.02,
                "1024-row 2-pass SLC chunk_attention row {sample_row} diff={diff} > 0.02"
            );
        }
    }

    #[test]
    #[ignore = "M5 Max silicon microbenchmark; run with --ignored --nocapture"]
    fn bench_muse_chunk_attention_q8q_m2048_silicon() {
        unsafe extern "C" {
            fn mlx_paged_prefill_scope_arm(
                gate: *mut mlx_sys::mlx_array,
                q_staged: *mut mlx_sys::mlx_array,
                base_committed: i32,
                total_rows: i32,
                num_q_heads: i32,
                num_kv_heads: i32,
                head_size: i32,
            ) -> bool;
            fn mlx_paged_prefill_scope_disarm() -> i32;
        }

        let max_ctx: u32 = 131_072;
        let num_blocks = max_ctx.div_ceil(16) + 8;
        let Some(mut adapter) = make_muse_adapter(
            1,
            num_blocks,
            MetalDtype::Int8,
            None,
            crate::transformer::Activations::Auto,
        ) else {
            eprintln!("no Metal device");
            return;
        };

        let toks: Vec<u32> = (1..=max_ctx).collect();
        adapter.reset_for_new_request(1).unwrap();
        adapter.record_tokens(&toks).unwrap();

        let period = 256usize;
        let k_period: Vec<f32> = (0..period * 2 * 128).map(|i| synth_val(i + 41)).collect();
        let v_period: Vec<f32> = (0..period * 2 * 128)
            .map(|i| synth_val(i + 123_457))
            .collect();
        let k_p_arr = MxArray::from_float32(&k_period, &[period as i64, 2, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v_p_arr = MxArray::from_float32(&v_period, &[period as i64, 2, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let reps = (max_ctx as usize) / period;
        let k_all = k_p_arr.tile(&[reps as i32, 1, 1]).unwrap();
        let v_all = v_p_arr.tile(&[reps as i32, 1, 1]).unwrap();
        adapter
            .update_keys_values_native(0, &k_all, &v_all, 0)
            .unwrap();
        adapter.eval_pending_pool_writes().unwrap();

        let rows: u32 = 2048;
        let q_raw: Vec<f32> = (0..rows as usize * 32 * 128)
            .map(|i| synth_val(i + 9_999_991))
            .collect();
        let q_arr = MxArray::from_float32(&q_raw, &[rows as i64, 32, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        q_arr.eval();
        let q_staged = stage_q_4d(&q_arr, rows as usize);
        let gate_arr = MxArray::from_float32(&q_raw, &[rows as i64, 32, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        gate_arr.eval();

        let scale = 1.0f32 / 128.0f32.sqrt();
        let contexts: &[u32] = &[
            4_096, 16_384, 28_672, 32_768, 45_056, 61_440, 65_536, 131_072,
        ];

        eprintln!(
            "\n=== muse_chunk_attention_q8q_g16_d128 (M={rows}, H_q=32, H_kv=2, D=128, gated) ==="
        );
        eprintln!(
            "{:<10} {:<10} {:<10} {:<10} {:<10}",
            "ctx_len", "committed", "med_ms", "min_ms", "TFLOPS"
        );
        for &ctx_len in contexts {
            let committed = ctx_len - rows;
            let iters = if ctx_len <= 32_768 { 7usize } else { 5usize };
            let warmup = 2usize;
            for _ in 0..warmup {
                unsafe {
                    assert!(mlx_paged_prefill_scope_arm(
                        gate_arr.as_raw_ptr(),
                        q_staged.as_raw_ptr(),
                        committed as i32,
                        rows as i32,
                        32,
                        2,
                        128,
                    ));
                }
                let out = adapter
                    .paged_prefill_attention_with_slot(
                        0,
                        &q_arr,
                        committed,
                        Pass::Prefill,
                        scale,
                        0,
                    )
                    .unwrap();
                unsafe {
                    mlx_paged_prefill_scope_disarm();
                }
                out.eval();
            }
            let mut times_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                unsafe {
                    assert!(mlx_paged_prefill_scope_arm(
                        gate_arr.as_raw_ptr(),
                        q_staged.as_raw_ptr(),
                        committed as i32,
                        rows as i32,
                        32,
                        2,
                        128,
                    ));
                }
                let out = adapter
                    .paged_prefill_attention_with_slot(
                        0,
                        &q_arr,
                        committed,
                        Pass::Prefill,
                        scale,
                        0,
                    )
                    .unwrap();
                unsafe {
                    mlx_paged_prefill_scope_disarm();
                }
                out.eval();
                times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let med_ms = times_ms[times_ms.len() / 2];
            let min_ms = times_ms[0];
            let pairs = f64::from(rows) * f64::from(committed)
                + f64::from(rows) * f64::from(rows + 1) * 0.5;
            let flops = 4.0 * 32.0 * 128.0 * pairs;
            let tflops = flops / (med_ms * 1e9);
            eprintln!(
                "{:<10} {:<10} {:<10.3} {:<10.3} {:<10.2}",
                ctx_len, committed, med_ms, min_ms, tflops
            );
        }

        // Also benchmark SWA BF16 (window=2048) at 32K for reference.
        let swa_blocks = 32_768u32.div_ceil(16) + 8;
        let mut swa_adapter = make_muse_adapter(
            1,
            swa_blocks,
            MetalDtype::BFloat16,
            Some(2048),
            crate::transformer::Activations::Bf16,
        )
        .unwrap();
        let swa_toks: Vec<u32> = (1..=32_768u32).collect();
        swa_adapter.reset_for_new_request(1).unwrap();
        swa_adapter.record_tokens(&swa_toks).unwrap();
        let swa_k = k_p_arr.tile(&[128, 1, 1]).unwrap();
        let swa_v = v_p_arr.tile(&[128, 1, 1]).unwrap();
        swa_adapter
            .update_keys_values_native(0, &swa_k, &swa_v, 0)
            .unwrap();
        swa_adapter.eval_pending_pool_writes().unwrap();
        for _ in 0..2 {
            unsafe {
                assert!(mlx_paged_prefill_scope_arm(
                    gate_arr.as_raw_ptr(),
                    q_staged.as_raw_ptr(),
                    30_720,
                    rows as i32,
                    32,
                    2,
                    128,
                ));
            }
            let out = swa_adapter
                .paged_prefill_attention_with_slot(0, &q_arr, 30_720, Pass::Prefill, scale, 0)
                .unwrap();
            unsafe {
                mlx_paged_prefill_scope_disarm();
            }
            out.eval();
        }
        let mut swa_times = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            unsafe {
                assert!(mlx_paged_prefill_scope_arm(
                    gate_arr.as_raw_ptr(),
                    q_staged.as_raw_ptr(),
                    30_720,
                    rows as i32,
                    32,
                    2,
                    128,
                ));
            }
            let out = swa_adapter
                .paged_prefill_attention_with_slot(0, &q_arr, 30_720, Pass::Prefill, scale, 0)
                .unwrap();
            unsafe {
                mlx_paged_prefill_scope_disarm();
            }
            out.eval();
            swa_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        swa_times.sort_by(|a, b| a.total_cmp(b));
        let swa_med = swa_times[swa_times.len() / 2];
        let swa_flops = 4.0 * 32.0 * 128.0 * (f64::from(rows) * 2048.0);
        eprintln!(
            "\n=== SWA BF16 (M={rows}, window=2048, ctx=32768) ===\nmed_ms={:.3} min_ms={:.3} TFLOPS={:.2}\n",
            swa_med,
            swa_times[0],
            swa_flops / (swa_med * 1e9)
        );
    }

    fn rel_l2(actual: &[f32], expected: &[f32]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite value at index {i}: actual={a}, expected={b}"
            );
            let d = f64::from(a) - f64::from(b);
            diff_sq += d * d;
            ref_sq += f64::from(b) * f64::from(b);
        }
        if ref_sq == 0.0 {
            diff_sq.sqrt()
        } else {
            (diff_sq / ref_sq).sqrt()
        }
    }

    #[test]
    fn muse_chunk_q8q_int8_pv_numerical_parity_suite() {
        let Some(probe) = make_muse_adapter(
            1,
            16,
            MetalDtype::Int8,
            None,
            crate::transformer::Activations::Auto,
        ) else {
            return;
        };
        if !probe.supports_muse_verify_multi_lane(32) {
            return;
        }
        drop(probe);

        let scale = 1.0f32 / 128.0f32.sqrt();
        let q_dim = 32usize * 128;

        #[derive(Clone, Copy)]
        enum Pattern {
            Uniformish,
            Spiky,
            SinkVScale100x,
            SinkVScaleAndLogit,
            SinkLogitOnly,
            ExtremeNegAndZeroV,
        }

        let cases: &[(&str, u32, u32, Pattern, f32, f64)] = &[
            (
                "uniform_prefill_c512_r128",
                512,
                128,
                Pattern::Uniformish,
                0.02,
                0.02,
            ),
            ("spiky_c512_r128", 512, 128, Pattern::Spiky, 0.04, 0.025),
            (
                "sink_vscale_100x_c512_r64",
                512,
                64,
                Pattern::SinkVScale100x,
                0.5,
                0.03,
            ),
            (
                "sink_vscale_and_logit_c512_r64",
                512,
                64,
                Pattern::SinkVScaleAndLogit,
                0.5,
                0.03,
            ),
            (
                "sink_logit_only_c512_r64",
                512,
                64,
                Pattern::SinkLogitOnly,
                0.03,
                0.02,
            ),
            (
                "extreme_neg_and_zero_v_c512_r64",
                512,
                64,
                Pattern::ExtremeNegAndZeroV,
                0.02,
                0.02,
            ),
            (
                "odd_rows_c384_r65",
                384,
                65,
                Pattern::Uniformish,
                0.02,
                0.02,
            ),
            (
                "straddle_256_c0_r384",
                0,
                384,
                Pattern::Uniformish,
                0.02,
                0.02,
            ),
        ];

        eprintln!("\n=== INT8 PV (q8q) vs FP16 PV (q8) Numerical Parity vs CPU FP32 ===");
        eprintln!(
            "{:<34} {:<12} {:<12} {:<12} {:<12}",
            "case", "q8q_max_abs", "q8q_relL2", "q8_max_abs", "q8_relL2"
        );

        for &(label, committed, rows, pat, max_abs_tol, rel_l2_tol) in cases {
            let total = (committed + rows) as usize;
            let num_blocks = (total as u32).div_ceil(16) + 4;

            let mut k_raw: Vec<f32> = (0..total * 2 * 128)
                .map(|i| synth_val(i + 101 + committed as usize))
                .collect();
            let mut v_raw: Vec<f32> = (0..total * 2 * 128)
                .map(|i| synth_val(i + 55_109 + rows as usize))
                .collect();
            let mut q_raw: Vec<f32> = (0..rows as usize * q_dim)
                .map(|i| synth_val(i + 777_103 + total))
                .collect();

            match pat {
                Pattern::Uniformish => {}
                Pattern::Spiky => {
                    for x in &mut q_raw {
                        *x = bf16_round(*x * 6.0);
                    }
                    for x in &mut k_raw {
                        *x = bf16_round(*x * 4.0);
                    }
                }
                Pattern::SinkVScale100x => {
                    // Token 0 has 100x larger V magnitude while other tokens have 0.05x ->
                    // stress-tests dynamic quantization range inside step 0!
                    for h in 0..2usize {
                        for d in 0..128usize {
                            v_raw[h * 128 + d] = bf16_round(v_raw[h * 128 + d] * 50.0);
                        }
                    }
                    for t in 1..total {
                        for h in 0..2usize {
                            for d in 0..128usize {
                                v_raw[(t * 2 + h) * 128 + d] =
                                    bf16_round(v_raw[(t * 2 + h) * 128 + d] * 0.5);
                            }
                        }
                    }
                }
                Pattern::SinkVScaleAndLogit => {
                    // Token 0 is an attention sink: aligned K (strong positive logit) AND 100x V scale!
                    for h in 0..2usize {
                        for d in 0..128usize {
                            k_raw[h * 128 + d] = bf16_round(1.5);
                            v_raw[h * 128 + d] = bf16_round(v_raw[h * 128 + d] * 50.0);
                        }
                    }
                    for r in 0..rows as usize {
                        for qh in 0..32usize {
                            for d in 0..128usize {
                                q_raw[(r * 32 + qh) * 128 + d] =
                                    bf16_round(q_raw[(r * 32 + qh) * 128 + d] + 0.5);
                            }
                        }
                    }
                    for t in 1..total {
                        for h in 0..2usize {
                            for d in 0..128usize {
                                v_raw[(t * 2 + h) * 128 + d] =
                                    bf16_round(v_raw[(t * 2 + h) * 128 + d] * 0.5);
                            }
                        }
                    }
                }
                Pattern::SinkLogitOnly => {
                    // Token 0 has +8 logit boost while tokens 1..total have moderate logits.
                    for h in 0..2usize {
                        for d in 0..128usize {
                            k_raw[h * 128 + d] = bf16_round(2.0);
                        }
                    }
                    for r in 0..rows as usize {
                        for qh in 0..32usize {
                            for d in 0..128usize {
                                q_raw[(r * 32 + qh) * 128 + d] =
                                    bf16_round(q_raw[(r * 32 + qh) * 128 + d] + 0.4);
                            }
                        }
                    }
                }
                Pattern::ExtremeNegAndZeroV => {
                    // Strongly negative Q*K logits + zero-V tokens (v_scale == 0.0) in blocks 1 & 3.
                    for x in &mut q_raw {
                        *x = bf16_round(x.abs() + 1.5);
                    }
                    for x in &mut k_raw {
                        *x = bf16_round(-(x.abs() + 1.5));
                    }
                    for t in (16..32).chain(48..64) {
                        for h in 0..2usize {
                            for d in 0..128usize {
                                v_raw[(t * 2 + h) * 128 + d] = 0.0;
                            }
                        }
                    }
                }
            }

            let k_arr = MxArray::from_float32(&k_raw, &[total as i64, 2, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v_arr = MxArray::from_float32(&v_raw, &[total as i64, 2, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let q_arr = MxArray::from_float32(&q_raw, &[rows as i64, 32, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let run_mode = |act: crate::transformer::Activations| -> Vec<f32> {
                let mut adapter =
                    make_muse_adapter(1, num_blocks, MetalDtype::Int8, None, act).unwrap();
                let toks: Vec<u32> = (1..=total as u32).collect();
                adapter.reset_for_new_request(1).unwrap();
                adapter.record_tokens(&toks).unwrap();
                adapter
                    .update_keys_values_native(0, &k_arr, &v_arr, 0)
                    .unwrap();
                adapter.eval_pending_pool_writes().unwrap();
                let out = adapter
                    .paged_prefill_attention_with_slot(
                        0,
                        &q_arr,
                        committed,
                        Pass::Prefill,
                        scale,
                        0,
                    )
                    .unwrap();
                out.astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap()
            };

            let got_q8q = run_mode(crate::transformer::Activations::Auto);
            let got_q8 = run_mode(crate::transformer::Activations::Bf16);
            let k_ref = sim_stored_kv(&k_raw, total, true);
            let v_ref = sim_stored_kv(&v_raw, total, true);
            let expected = cpu_reference_attention(
                &q_raw,
                &k_ref,
                &v_ref,
                committed as usize,
                rows as usize,
                0,
                None,
                None,
            );

            let q8q_max = max_abs_diff(&got_q8q, &expected);
            let q8q_l2 = rel_l2(&got_q8q, &expected);
            let q8_max = max_abs_diff(&got_q8, &expected);
            let q8_l2 = rel_l2(&got_q8, &expected);
            eprintln!(
                "{:<34} {:<12.6} {:<12.6} {:<12.6} {:<12.6}",
                label, q8q_max, q8q_l2, q8_max, q8_l2
            );
            assert!(
                q8q_max <= max_abs_tol && q8q_l2 <= rel_l2_tol,
                "{label}: q8q_max={q8q_max} (tol {max_abs_tol}), q8q_relL2={q8q_l2} (tol {rel_l2_tol})"
            );
        }

        // Long-context multi-pass (32K and 64K) parity check on sampled rows (first, mid, last),
        // exercising balanced multi-pass splitting + dedicated non-aliasing q_i8 tail reuse!
        for &(ctx_len, rows) in &[(32_768u32, 1024u32), (65_536u32, 512u32)] {
            let committed = ctx_len - rows;
            let total = ctx_len as usize;
            let num_blocks = ctx_len.div_ceil(16) + 4;
            let mut adapter = make_muse_adapter(
                1,
                num_blocks,
                MetalDtype::Int8,
                None,
                crate::transformer::Activations::Auto,
            )
            .unwrap();
            let toks: Vec<u32> = (1..=ctx_len).collect();
            adapter.reset_for_new_request(1).unwrap();
            adapter.record_tokens(&toks).unwrap();
            let k_raw: Vec<f32> = (0..total * 2 * 128).map(|i| synth_val(i + 409)).collect();
            let v_raw: Vec<f32> = (0..total * 2 * 128)
                .map(|i| synth_val(i + 808_808))
                .collect();
            let q_raw: Vec<f32> = (0..rows as usize * q_dim)
                .map(|i| synth_val(i + 2_345_678))
                .collect();
            let k_arr = MxArray::from_float32(&k_raw, &[total as i64, 2, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v_arr = MxArray::from_float32(&v_raw, &[total as i64, 2, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let q_arr = MxArray::from_float32(&q_raw, &[rows as i64, 32, 128])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            adapter
                .update_keys_values_native(0, &k_arr, &v_arr, 0)
                .unwrap();
            adapter.eval_pending_pool_writes().unwrap();
            let out = adapter
                .paged_prefill_attention_with_slot(0, &q_arr, committed, Pass::Prefill, scale, 0)
                .unwrap();
            let got = out
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let k_ref = sim_stored_kv(&k_raw, total, true);
            let v_ref = sim_stored_kv(&v_raw, total, true);
            let mut worst_max = 0.0f32;
            let mut worst_l2 = 0.0f64;
            for &sr in &[0usize, (rows as usize) / 2, rows as usize - 1] {
                let expected = cpu_reference_attention(
                    &q_raw[sr * q_dim..(sr + 1) * q_dim],
                    &k_ref,
                    &v_ref,
                    committed as usize + sr,
                    1,
                    0,
                    None,
                    None,
                );
                let got_row = &got[sr * q_dim..(sr + 1) * q_dim];
                worst_max = worst_max.max(max_abs_diff(got_row, &expected));
                worst_l2 = worst_l2.max(rel_l2(got_row, &expected));
            }
            eprintln!(
                "long_ctx_{:<25} {:<12.6} {:<12.6}",
                format!("{ctx_len}_r{rows}"),
                worst_max,
                worst_l2
            );
            assert!(
                worst_max <= 0.02 && worst_l2 <= 0.02,
                "long ctx {ctx_len}: worst_max={worst_max}, worst_l2={worst_l2}"
            );
        }
    }
}

#[cfg(test)]
mod cuda_d128_g16_splits_tests {
    use super::cuda_d128_g16_prefill_splits;
    use mlx_paged_attn::prefill_plan;

    #[test]
    fn cuda_d128_g16_prefill_splits_respects_workspace_bound() {
        let rows = 528u32;
        let committed = 4096u32;
        let num_kv_heads = 1u32;
        let group = 16u32;
        let num_sms = 132u32;
        let splits = cuda_d128_g16_prefill_splits(committed, rows, num_kv_heads, group, num_sms);
        let max_allowed = prefill_plan::most_splits(rows.div_ceil(8));
        assert!(
            splits <= max_allowed,
            "splits={splits} exceeded most_splits(tiles({rows}))={max_allowed}"
        );
        assert!(
            prefill_plan::workspace_floats(rows, splits, num_kv_heads * group, 128)
                <= prefill_plan::workspace_bound_floats(
                    prefill_plan::Pass::Prefill,
                    num_kv_heads * group,
                    128,
                ),
            "workspace_floats exceeded Pass::Prefill workspace_bound_floats for rows={rows}, splits={splits}"
        );

        let max_slots = prefill_plan::prefill_workspace_slots(prefill_plan::PREFILL_MAX_ROWS);
        for &sms in &[48u32, 80, 132, 168] {
            for &kv_heads in &[1u32, 2, 4] {
                for &r in &[1u32, 16, 32, 128, 512, 528, 1024, 2048, 4096] {
                    let s = cuda_d128_g16_prefill_splits(16_384, r, kv_heads, group, sms);
                    let bound = prefill_plan::most_splits(prefill_plan::tiles(r));
                    assert!(
                        s >= 1 && s <= bound,
                        "sms={sms}, kv_heads={kv_heads}, rows={r}: splits={s} outside 1..={bound}"
                    );
                    if r <= prefill_plan::PREFILL_MAX_ROWS {
                        assert!(
                            prefill_plan::tiles(r) * s <= max_slots,
                            "sms={sms}, kv_heads={kv_heads}, rows={r}: tiles*splits={} > {max_slots}",
                            prefill_plan::tiles(r) * s
                        );
                    } else {
                        assert_eq!(s, 1, "rows={r} > PREFILL_MAX_ROWS must force splits=1");
                    }
                }
            }
        }
    }
}
