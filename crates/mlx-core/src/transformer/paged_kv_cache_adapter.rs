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
use std::time::{Duration, Instant};

#[cfg(any(target_os = "macos", test))]
use mlx_paged_attn::PagedAttentionConfig;
use mlx_paged_attn::{
    BlockAllocator, CacheRecency, LayerKVPool, PhysicalBlock, PrefixKeys, SequenceBlockTable,
};

#[cfg(target_os = "macos")]
use super::paged_metadata_cache::{
    MetadataClear, PagedMetadataCache, RaggedPagedInputsCache, RaggedRowIdentity,
    RequestMetadataCaches,
};

// The SSD cold-tier machinery (walk, capture outcome/budget, restore ticket,
// aux-prefix latch helpers) lives in the sibling `cold_tier` module. These
// re-exports keep `paged_kv_cache_adapter::ColdTierContext` & friends
// resolving for the model families — zero API change.
use super::cold_tier::{self, ColdTierWalk};
pub(crate) use super::cold_tier::{
    ChainPrefetch, ChainPrefetchPoll, ChainPrefetchStart, PagedRestoreTicket,
};
pub use super::cold_tier::{
    ColdCaptureBudget, ColdCaptureOutcome, ColdCaptureStop, ColdContextBacking, ColdTierContext,
};
pub use mlx_paged_attn::RestoreUploadBudget;

use crate::array::{DType, MxArray};
#[cfg(target_os = "macos")]
use crate::inference_trace::elapsed_ms;
use crate::inference_trace::{enabled as inference_trace_enabled, write as write_inference_trace};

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
#[cfg(target_os = "macos")]
const PAGED_ATTENTION_VARLEN_WORKSPACE_ROWS: u64 = 2048;

/// The `[start, end)` row pieces a bf16 portable prefill of `rows` rows at
/// `committed` launches: each holds at most
/// `PAGED_ATTENTION_VARLEN_WORKSPACE_ROWS` row-partitions. A piece is never
/// 2 rows unless `rows` is: a 2-row varlen launch takes the grouped kernel,
/// whose partitions differ from one launch of the chunk.
#[cfg(target_os = "macos")]
pub(crate) fn portable_prefill_pieces(committed: u32, rows: u32) -> Vec<(u32, u32)> {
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

/// The two paged-attention V2 entry points assign query rows differently.
/// The fixed-row path treats each row as a sequence, while varlen keeps one
/// sequence and assigns multiple query rows through `cu_seqlens_q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PagedAttentionV2Layout {
    SingleRowBatch,
    Varlen,
}

/// Compute-route request for graph-native single-token PagedAttention.
///
/// Every variant reads the same authoritative `LayerKVPool`; the hint changes
/// only which validated compute primitive consumes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PagedDecodeRouteHint {
    Auto = 0,
    // Legacy ABI name: forces the canonical grouped D512 production route,
    // which now uses direct K/V reads.
    ForceD512Staged = 1,
    ForceGeneric = 2,
    ForceD128 = 3,
}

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

/// Outcome of `validate_kv_input`: the validated `num_tokens` the caller
/// needs after a successful validation. Splitting validation off
/// `update_keys_values_native` lets us assert all shape/dtype rejection paths
/// in pure-CPU unit tests (no `LayerKVPool`, no `MetalState::get()`).
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvInputInfo {
    pub num_tokens: u32,
}

/// Pure-data view of an `MxArray`'s metadata. `validate_kv_input` only
/// inspects ndim/shape/dtype — accepting raw primitives instead of an
/// `&MxArray` lets the rejection-path tests run in CPU-only sandboxes that
/// cannot link against the MLX C++ runtime (constructing an `MxArray` via
/// `MxArray::zeros` calls into MLX, which aborts inside sandboxes that
/// disallow foreign exceptions before any assertion can run).
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone)]
pub(crate) struct KvTensorMeta {
    pub ndim: u32,
    pub shape: Vec<i64>,
    pub dtype: DType,
}

#[cfg(any(target_os = "macos", test))]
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
#[cfg(any(target_os = "macos", test))]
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

/// Outcome of `validate_query_input`. Mirrors `validate_kv_input` in
/// shape: returns the primitives the caller needs after a successful
/// validation. `num_query_heads` is `queries.shape[1]` extracted once so
/// `gather_kv_for_decode` doesn't redo the lookup.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QueryInputInfo {
    pub num_query_heads: u32,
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
#[cfg(any(target_os = "macos", test))]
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
pub(crate) struct BlockRefusal {
    pub additional: u32,
    pub available: u32,
}

/// The memory governor's side of a pool: admits a growth's bytes for the
/// current claim and names the blocks waiting claims hold.
pub(crate) trait PoolAdmission: Send + Sync {
    /// Runs `grow` once `bytes` are admitted, holding them until it
    /// returns; false when refused or when `grow` fails (a refusal of the
    /// same bytes, Splash `DriverRejected`).
    fn admit_grow(&self, bytes: u64, grow: &mut dyn FnMut() -> Result<bool, String>) -> bool;
    fn held_blocks(&self) -> u32;
}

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

/// Pages per split of this device's prefill launches (Splash
/// `KernelCalibration::of` over the planned GPU cores).
#[cfg(target_os = "macos")]
fn device_pages_per_split() -> u32 {
    static PAGES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
        let cores = u32::try_from(unsafe { mlx_sys::mlx_gpu_reported_core_count() }).unwrap_or(0);
        mlx_paged_attn::prefill_plan::pages_per_split(gpu_gen, cores)
    })
}

/// The position from which a query row of this device scores INT8 codes
/// over INT8 pages (`prefill_plan::int8_query_from`); `None` where it never
/// does.
#[cfg(target_os = "macos")]
fn device_int8_query_from() -> Option<u32> {
    static FROM: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        // SAFETY: nullary FFI query.
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
        mlx_paged_attn::prefill_plan::int8_query_from(gpu_gen)
    })
}

/// Whether this GPU builds the in-place prefill attention pipelines, asked
/// once per process.
#[cfg(target_os = "macos")]
pub(crate) fn device_prefill_mpp_builds() -> bool {
    static BUILDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BUILDS.get_or_init(|| {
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

/// The pages a decode query at context length `context` reads: the first
/// retained logical block and the token count visible from it. Sliding
/// groups omit whole blocks before their live window (the kernel masks the
/// partial page by `sliding_window`); full-attention groups start at block 0.
///
/// The graph-native and raw decode routes both take their block table and
/// context length from here. The paged kernels partition by that context
/// length, so a route that saw the full table plus a mask would reduce the
/// same keys over different partitions and round to different bf16 bits.
#[cfg(any(target_os = "macos", test))]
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
pub(crate) fn build_decode_block_ids(table: &SequenceBlockTable, first_block: u32) -> Vec<i32> {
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
#[cfg(any(target_os = "macos", test))]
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

/// Pure-data compact metadata for one continuing prefill sequence.
///
/// Unlike the legacy prefill bridge, this representation keeps exactly one
/// block-table row. `cu_seqlens_q = [0, query_len]` tells the varlen kernel
/// that all query tokens belong to that sequence; the kernel derives each
/// query token's causal cutoff from its position within the query span.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct CompactPrefillMetadata {
    block_ids: Vec<i32>,
    seq_lens: [i32; 1],
    cu_seqlens_q: [i32; 2],
    total_context: u32,
}

#[cfg(test)]
fn build_compact_prefill_metadata(
    table: &SequenceBlockTable,
    cached_prefix_len: u32,
    query_len: u32,
    block_size: u32,
) -> Result<CompactPrefillMetadata, String> {
    if query_len == 0 {
        return Err("compact prefill metadata requires query_len > 0".to_string());
    }
    let total_context = cached_prefix_len
        .checked_add(query_len)
        .ok_or_else(|| "compact prefill metadata total context overflow".to_string())?;
    if total_context > i32::MAX as u32 {
        return Err(format!(
            "compact prefill metadata total context {total_context} exceeds i32::MAX"
        ));
    }
    if query_len > i32::MAX as u32 {
        return Err(format!(
            "compact prefill metadata query length {query_len} exceeds i32::MAX"
        ));
    }
    let recorded = table.num_tokens();
    if recorded < total_context {
        return Err(format!(
            "compact prefill metadata: recorded token count {recorded} is less than \
             cached_prefix_len + query_len ({cached_prefix_len} + {query_len} = \
             {total_context}); call record_tokens for the whole chunk first"
        ));
    }

    let block_ids = build_prefill_block_ids_for_total(table, total_context, block_size)?;
    if block_ids.is_empty() {
        return Err("compact prefill metadata: active request has no allocated blocks".to_string());
    }

    Ok(CompactPrefillMetadata {
        block_ids,
        seq_lens: [total_context as i32],
        cu_seqlens_q: [0, query_len as i32],
        total_context,
    })
}

/// Result of a prefix-cache lookup.
#[derive(Debug)]
pub struct CachedPrefix {
    /// Physical blocks reused from the prefix cache (refcount already incremented).
    pub blocks: Vec<Arc<PhysicalBlock>>,
    /// Number of tokens covered by `blocks` (always a multiple of `block_size`).
    pub cached_token_count: u32,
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
    pub total_budget: u32,
    pub suffix_len: u32,
    pub reason: PagedTurnPlanReason,
}

/// Two-phase result of scheduler-aware turn preparation.
///
/// Dense Qwen cold restores return `Waiting` after hot-prefix lookup and
/// destination reservation. The scheduler can then run peer rows until
/// [`PagedKVCacheAdapter::poll_restore`] completes the model-thread commit.
pub(crate) enum PagedTurnAdmission {
    Ready(PagedTurnPlan),
    Waiting {
        provisional: PagedTurnPlan,
        restore: Box<PagedRestoreTicket>,
    },
}

pub(crate) enum PagedRestorePoll {
    Pending,
    Ready {
        plan: PagedTurnPlan,
        bytes_restored: u64,
        wait: Duration,
    },
}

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
    #[cfg(test)]
    pub(crate) fn for_test(tokens: u32) -> Self {
        Self(tokens)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PagedBlockTelemetry {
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

/// One request-local slice inside a packed ragged scheduler step.
///
/// Query rows for each entry are contiguous in scheduler order. The adapter
/// uses `first_logical_position` both for K/V slot writes and to verify that
/// the request cursor was advanced by exactly `query_len` before execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PagedRaggedRow {
    pub seq_id: SeqId,
    pub first_logical_position: u32,
    pub query_len: u32,
}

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
    #[cfg(target_os = "macos")]
    meta: RequestMetadataCaches,
}

impl PagedRequestState {
    fn new(seq_id: SeqId, block_size: u32) -> Self {
        Self {
            block_table: SequenceBlockTable::new(seq_id, block_size),
            cached_token_count: 0,
            request_tokens: Vec::new(),
            already_registered: false,
            prefix_lookup_done: false,
            cache_salt: None,
            restored_sidecar: None,
            aux_prefix_unbacked: false,
            cold_capture: ColdCaptureOutcome::default(),
            #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
    meta: PagedMetadataCache,

    /// Per-layer MLX views of the K/V pool (and an int8 pool's scale
    /// planes) that carry native `paged_kv_write` dependencies. When a
    /// native write returns `(k_pool', v_pool', k_scale', v_scale')`, later
    /// MLX paged-attention calls must consume those arrays instead of fresh
    /// raw pool views, otherwise MLX has no write-before-read graph edge.
    #[cfg(target_os = "macos")]
    native_pool_arrays: Vec<Option<NativePoolArrays>>,

    /// The one f32 workspace every in-place prefill / verify attention
    /// launch of this adapter writes, chained through each launch's second
    /// output so the full-attention layers take it in turn (Splash
    /// `RuntimeArenas` `AttentionPartials` / `AttentionStatistics`).
    #[cfg(target_os = "macos")]
    prefill_workspace: Option<MxArray>,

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
    #[cfg(test)]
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

    /// The memory plan's ceiling a pool growth is probed against; `None`
    /// probes the automatic hard budget.
    memory_ceiling: Option<u64>,

    /// The memory governor's admission: set, a pool growth is a claim's
    /// allocation instead of a probe, and blocks held for waiting claims
    /// stay free.
    admission: Option<Arc<dyn PoolAdmission>>,

    /// Test-only override for the pre-grow headroom probe: receives the
    /// grow-target block count and returns the probe's `selected_blocks`.
    #[cfg(test)]
    grow_headroom_probe_override: Option<Arc<dyn Fn(u32) -> Result<u32, String> + Send + Sync>>,

    /// Test-only override for `LayerKVPool::grow_to`: simulates Metal
    /// allocation rejections (untouched or partial) for specific targets.
    #[cfg(test)]
    grow_to_override: Option<
        Arc<dyn Fn(&mlx_paged_attn::LayerKVPool, u32) -> Result<bool, String> + Send + Sync>,
    >,

    /// Test-only: prefill and verify take the varlen route on a GPU that
    /// builds the tensor-op pipelines.
    #[cfg(all(test, target_os = "macos"))]
    portable_prefill_forced: bool,
    /// Test-only: (rows, context) of every bf16 portable prefill launch.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) portable_prefill_launches: Vec<(u32, u32)>,
}

/// One layer's pool arrays as a native write consumes and returns them.
/// The scales are the int8 pool's `[num_blocks, num_kv_heads, block_size]`
/// f32 planes (Splash `splash_q8_scale_index`), else the unit `[1]` array.
#[cfg(target_os = "macos")]
struct PoolLayerArrays {
    key: MxArray,
    value: MxArray,
    k_scale: MxArray,
    v_scale: MxArray,
}

#[cfg(target_os = "macos")]
struct NativePoolArrays {
    key: MxArray,
    value: MxArray,
    k_scale: MxArray,
    v_scale: MxArray,
    /// The index plane of a pool that has one, as the last index store
    /// returned it.
    index: Option<MxArray>,
    dirty: bool,
    /// [`LayerKVPool::generation`] the views were built against. A grow
    /// swaps the pool's Metal buffers, so any consumer must rebuild when
    /// this no longer matches the live pool.
    generation: u64,
}

impl PagedKVCacheAdapter {
    /// Drop every cached per-layer pool view plus the whole request-scoped
    /// metadata wave. Pool growth swaps the underlying Metal buffers, so
    /// both halves must rebuild before the next dispatch.
    #[cfg(target_os = "macos")]
    fn clear_native_graph_state(&mut self) {
        self.native_pool_arrays
            .iter_mut()
            .for_each(|slot| *slot = None);
        self.prefill_workspace = None;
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
        #[cfg(target_os = "macos")]
        let num_layers = layer_kv_pool.num_layers();
        #[cfg(target_os = "macos")]
        let unit_kv_scale_array = MxArray::from_float32(&[1.0], &[1])
            .map_err(|e| format!("unit K/V scale array: {e}"))?;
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
            #[cfg(target_os = "macos")]
            unit_kv_scale_array,
            #[cfg(target_os = "macos")]
            meta: PagedMetadataCache::default(),
            #[cfg(target_os = "macos")]
            native_pool_arrays: (0..num_layers).map(|_| None).collect(),
            #[cfg(target_os = "macos")]
            prefill_workspace: None,
            activations: crate::transformer::Activations::Bf16,
            planes_route: None,
            tile_query_launches: [0; 2],
            decode_query_rows: [0; 2],
            #[cfg(test)]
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
            memory_ceiling: None,
            admission: None,
            #[cfg(test)]
            grow_headroom_probe_override: None,
            #[cfg(test)]
            grow_to_override: None,
            #[cfg(all(test, target_os = "macos"))]
            portable_prefill_forced: false,
            #[cfg(all(test, target_os = "macos"))]
            portable_prefill_launches: Vec::new(),
        })
    }

    /// Grow this pool by whole extents of `blocks` per shortage, from free
    /// blocks only (Splash `KvPool::takeFreePages`: free pages, then a new
    /// extent; reclaim only after the extent is refused).
    pub(crate) fn set_extent_growth(&mut self, blocks: u32) {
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
    pub(crate) fn set_extent_growth_geometric(&mut self, min_extent: u32, max_step_blocks: u32) {
        let extent = min_extent.max(1);
        self.set_extent_growth(extent);
        self.extent_growth_geometric = true;
        self.extent_growth_max_step_blocks = Some(max_step_blocks.max(extent));
    }

    /// Probe every later growth against the memory plan's ceiling.
    pub(crate) fn set_memory_ceiling(&mut self, ceiling_bytes: u64) {
        self.memory_ceiling = Some(ceiling_bytes);
    }

    /// The load's int8 activations (Splash `--activations`).
    pub(crate) fn set_activations(&mut self, activations: crate::transformer::Activations) {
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
    #[cfg(target_os = "macos")]
    pub(crate) fn int8_queries_from(&self) -> Option<u32> {
        if self.activations != crate::transformer::Activations::Auto
            || self.layer_kv_pool.cache_dtype() != mlx_paged_attn::metal::MetalDtype::Int8
            || !matches!(self.layer_kv_pool.config().head_size, 128 | 256)
        {
            return None;
        }
        let from = device_int8_query_from()?;
        #[cfg(test)]
        if let Some(threshold) = self.int8_query_threshold {
            return Some(threshold);
        }
        Some(from)
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn int8_queries_from(&self) -> Option<u32> {
        None
    }

    pub(crate) fn int8_queries_active(&self) -> bool {
        self.int8_queries_from().is_some()
    }

    /// The planes id the load's attached planes add to the identity.
    pub(crate) fn set_planes_route(&mut self, route: Option<String>) {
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
    pub(crate) fn cache_identity(&self) -> String {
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
    #[cfg(test)]
    pub(crate) fn set_int8_query_threshold(&mut self, from: u32) {
        self.int8_query_threshold = Some(from);
    }

    /// In-place prefill / verify launches so far: `[bf16 queries, INT8
    /// queries]`.
    pub(crate) fn tile_query_launches(&self) -> [u64; 2] {
        self.tile_query_launches
    }

    /// Decode-family query rows so far: `[bf16 queries, INT8 codes]`.
    pub(crate) fn decode_query_rows(&self) -> [u64; 2] {
        self.decode_query_rows
    }

    /// The INT8 queries of a decode-family read by the position rule: the
    /// rows of `queries` `[R, Hq, D]` at KV indices `positions` at or past
    /// `int8_queries_from` score the tile's codes and score scale, the
    /// others keep their queries and `scale`. Returns the queries to read
    /// and the rows' score scales, `None` when no row reaches the
    /// threshold (no code kernel; the read is the bf16-query one).
    #[cfg(target_os = "macos")]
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
    pub(crate) fn set_admission(&mut self, admission: Arc<dyn PoolAdmission>) {
        self.admission = Some(admission);
    }

    /// Blocks held for waiting claims ranked above the current claim; 0
    /// without the governor's admission.
    pub(crate) fn held_blocks(&self) -> u32 {
        self.admission
            .as_ref()
            .map_or(0, |admission| admission.held_blocks())
    }

    /// The memory plan's ceiling, once the load set it.
    #[cfg(test)]
    pub(crate) fn memory_ceiling(&self) -> Option<u64> {
        self.memory_ceiling
    }

    /// The budget a growth probe sizes against.
    #[cfg(target_os = "macos")]
    fn grow_probe_budget(&self) -> Result<u64, String> {
        match self.memory_ceiling {
            Some(ceiling) => Ok(ceiling),
            None => crate::engine::memory_plan::automatic_hard_budget(),
        }
    }

    /// Blocks of one extent growth, if this pool grows by extents.
    #[cfg(test)]
    pub(crate) fn extent_growth_blocks(&self) -> Option<u32> {
        self.extent_growth_blocks
    }

    /// Blocks a reservation of `needed` must grow the pool by before
    /// `allocate` may evict a cached-only prefix block.
    fn grow_shortfall(&self, allocator: &BlockAllocator, needed: u32) -> u32 {
        let available = if self.extent_growth_blocks.is_some()
            && allocator.num_blocks() < allocator.max_num_blocks()
        {
            allocator.num_free_blocks()
        } else {
            allocator.free_or_evictable_blocks()
        };
        needed.saturating_sub(available)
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
    #[cfg(test)]
    pub(crate) fn set_grow_headroom_probe_override(
        &mut self,
        probe: Option<Arc<dyn Fn(u32) -> Result<u32, String> + Send + Sync>>,
    ) {
        self.grow_headroom_probe_override = probe;
    }

    /// Test-only override for `LayerKVPool::grow_to`; `None` restores the live
    /// Metal pool grow path.
    #[cfg(test)]
    pub(crate) fn set_grow_to_override(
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
    pub(crate) fn arm_state_restore(&mut self, depth: u32) {
        self.state_restore = Some(depth as usize);
    }

    /// The last prepare's prefix came back with an armed disk state's chain.
    pub(crate) fn state_restored(&self) -> bool {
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

    pub(crate) fn allocator(&self) -> &Arc<Mutex<BlockAllocator>> {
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
            cached_token_count: std::mem::take(&mut self.cached_token_count),
            request_tokens: std::mem::take(&mut self.request_tokens),
            already_registered: std::mem::take(&mut self.already_registered),
            prefix_lookup_done: std::mem::take(&mut self.prefix_lookup_done),
            cache_salt: self.request_cache_salt.take(),
            restored_sidecar: self.restored_sidecar.take(),
            aux_prefix_unbacked: std::mem::take(&mut self.aux_prefix_unbacked),
            cold_capture: std::mem::take(&mut self.cold_capture),
            #[cfg(target_os = "macos")]
            meta: self.meta.take_request(),
        })
    }

    fn install_active_request_state(&mut self, state: PagedRequestState) {
        let seq_id = state.block_table.seq_id;
        self.block_table = Some(state.block_table);
        self.cached_token_count = state.cached_token_count;
        self.request_tokens = state.request_tokens;
        self.already_registered = state.already_registered;
        self.prefix_lookup_done = state.prefix_lookup_done;
        self.request_cache_salt = state.cache_salt;
        self.restored_sidecar = state.restored_sidecar;
        self.aux_prefix_unbacked = state.aux_prefix_unbacked;
        self.cold_capture = state.cold_capture;
        #[cfg(target_os = "macos")]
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
    pub(crate) fn activate_request(&mut self, seq_id: SeqId) -> Result<(), String> {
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
    #[cfg(test)]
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
            let prefix = self.find_cached_prefix_inner(
                prompt_tokens,
                extra_keys,
                cache_salt,
                skip_lookup,
                Some(max_cache_hit_tokens),
                false,
            )?;
            let cached_prefix_len = prefix.cached_token_count;
            let cached_blocks = prefix.blocks.len();
            let lookup_len = usize::try_from(max_cache_hit_tokens)
                .unwrap_or(usize::MAX)
                .min(prompt_tokens.len());
            let lookup_tokens = &prompt_tokens[..lookup_len];
            let pending = if cold_suppressed || skip_lookup {
                None
            } else {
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
    pub(crate) fn poll_restore(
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
    pub(crate) fn poll_chain_prefetch(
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
    pub(crate) fn arm_landed_chain(&mut self, prefetch: &ChainPrefetch) {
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

    #[cfg(test)]
    pub(crate) fn landed_chain_armed(&self) -> bool {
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
        self.prepare_turn_inner(
            seq_id,
            prompt_tokens,
            total_budget,
            reuse_cache,
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            skip_lookup,
            Some(max_cache_hit_tokens),
            SuffixBooking::Prompt,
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
    ) -> Result<PagedTurnPlan, String> {
        let max_live_continue_tokens = max_cache_hit_tokens
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
            .unwrap_or(usize::MAX);
        let can_continue = reuse_cache
            && self.is_live_for_continue()
            && self.request_cache_salt == Some(cache_salt)
            && prompt_tokens.starts_with(self.request_tokens())
            && self.request_tokens().len() <= max_live_continue_tokens;

        let (cached_prefix_len, continued_live_prefix, allocated_blocks, cached_blocks, reason) =
            if can_continue {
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
                        )?;
                        let allocated = self.allocate_suffix_blocks(
                            booking.total(total_budget, prefix.cached_token_count),
                        )?;
                        (
                            prefix.cached_token_count,
                            false,
                            allocated,
                            prefix.blocks.len(),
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
                )?;
                let allocated = self.allocate_suffix_blocks(
                    booking.total(total_budget, prefix.cached_token_count),
                )?;
                (
                    prefix.cached_token_count,
                    false,
                    allocated,
                    prefix.blocks.len(),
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
            total_budget,
            suffix_len,
            reason,
        })
    }

    fn find_cached_prefix_for_prepare(
        &mut self,
        prompt_tokens: &[u32],
        prefix_keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
    ) -> Result<CachedPrefix, String> {
        self.find_cached_prefix_with_keys_inner(
            prompt_tokens,
            prefix_keys,
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            true,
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
        self.find_cached_prefix_with_keys_inner(
            prompt_tokens,
            PrefixKeys::Uniform(extra_keys),
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            restore_cold,
        )
    }

    fn find_cached_prefix_with_keys_inner(
        &mut self,
        prompt_tokens: &[u32],
        keys: PrefixKeys<'_>,
        cache_salt: u64,
        skip_lookup: bool,
        max_cache_hit_tokens: Option<u32>,
        restore_cold: bool,
    ) -> Result<CachedPrefix, String> {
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
            self.cached_token_count = 0;
            self.request_tokens.clear();
            if let Some(block_table) = self.block_table.as_mut() {
                block_table.set_num_tokens(0);
            }
            self.prefix_lookup_done = true;
            return Ok(CachedPrefix {
                blocks: Vec::new(),
                cached_token_count: 0,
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
            guard.find_longest_cache_hit_with_keys(lookup_tokens, self.block_size, keys, cache_salt)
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
            let restored_len = match state_restore.filter(|_| state_only) {
                Some(depth) => depth.min(lookup_len),
                None => lookup_len,
            };
            let restorable =
                (restored_len / self.block_size.max(1) as usize).saturating_sub(blocks.len());
            let restorable = u32::try_from(restorable).unwrap_or(u32::MAX);
            let held = self.held_blocks();
            let shortfall =
                self.grow_shortfall(&self.allocator_guard(), restorable.saturating_add(held));
            if shortfall > 0 {
                self.try_grow_pool(shortfall);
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
                    keys.chain_hashes(
                        &lookup_tokens[..full_blocks * block_size as usize],
                        block_size,
                        cache_salt,
                    )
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

        let block_table = self
            .block_table
            .as_mut()
            .ok_or_else(|| format!("{op} called before reset_for_new_request"))?;
        for block in &blocks {
            block_table.add_block(Arc::clone(block));
        }

        let cached_token_count = cached_tokens.min(lookup_len) as u32;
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
            && blocks.len() == depth / self.block_size.max(1) as usize
            && cached_tokens == blocks.len() * self.block_size as usize
            && self.restore_part_page(lookup_tokens, depth, keys, cache_salt)?
        {
            cold_restored_blocks += 1;
            self.state_restored = true;
        }
        // The prefix above may include blocks the HOT cache served, which the
        // cold walk's reconcile-down never sees. Latch the outstanding
        // auxiliary-state obligation; see the `aux_prefix_unbacked` field doc.
        self.aux_prefix_unbacked = self.aux_prefix_state_missing(cold_restored_blocks);
        Ok(CachedPrefix {
            blocks,
            cached_token_count: self.cached_token_count,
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
        self.find_cached_prefix_with_keys_inner(
            prompt_tokens,
            PrefixKeys::PerBlock(extra_keys_per_block),
            cache_salt,
            skip_lookup,
            max_cache_hit_tokens,
            true,
        )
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
    pub(crate) fn try_grow_pool(&mut self, needed_additional_blocks: u32) -> bool {
        if self.growth_hold {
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
        #[cfg(target_os = "macos")]
        if let Err(e) = self.eval_pending_pool_writes() {
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool grow aborted: could not flush pending pool writes: {e}"
            );
            return false;
        }
        // Wait for all queued GPU work before the pool's blit reallocates
        // the underlying Metal buffers.
        crate::array::memory::synchronize();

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
        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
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
                        // Governor declined before attempting Metal grow: step down.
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
        #[cfg(target_os = "macos")]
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
        #[cfg(not(target_os = "macos"))]
        match self.grow_pool_to(&mut guard, current, new_num_blocks, started) {
            Ok(grew) => grew,
            Err(e) => {
                tracing::warn!(target: "mlx_core::paged_kv", "{e}");
                false
            }
        }
    }

    /// Bytes a grow to `new_num_blocks` asks the governor for: the pool's
    /// new bytes beyond its own, and the grow's transient beside them.
    fn grow_admission_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        let layers = self.layer_kv_pool.layer_bytes();
        let new_layer = self.layer_kv_pool.layer_bytes_for(new_num_blocks)?;
        let new_total = new_layer.saturating_mul(layers.len() as u64);
        Ok(new_total
            .saturating_sub(self.layer_kv_pool.total_bytes())
            .saturating_add(pool_grow_reserved_bytes(&layers, new_layer)))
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
        // This adapter's cached per-layer views retain the pre-grow buffers;
        // dropped after the grow, each old layer would outlive its swap and
        // the peak would be the whole old pool plus the new one. Other
        // adapters sharing the pool rebuild lazily via the generation guard.
        #[cfg(target_os = "macos")]
        self.clear_native_graph_state();
        #[cfg(test)]
        let grow_outcome = if let Some(override_fn) = self.grow_to_override.as_ref() {
            override_fn(&self.layer_kv_pool, new_num_blocks)
        } else {
            self.layer_kv_pool.grow_to(new_num_blocks)
        };
        #[cfg(not(test))]
        let grow_outcome = self.layer_kv_pool.grow_to(new_num_blocks);
        match grow_outcome {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e) => {
                let total_bytes = self.layer_kv_pool.total_bytes();
                if total_bytes != old_total_bytes
                    && let Some(notifier) = self.pool_growth_notifier.as_ref()
                {
                    notifier(total_bytes);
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
        if let Some(notifier) = self.pool_growth_notifier.as_ref() {
            notifier(new_total_bytes);
        }
        tracing::info!(
            target: "mlx_core::paged_kv",
            "paged KV pool grew {current} -> {new_num_blocks} blocks \
             ({:.2} -> {:.2} MiB)",
            old_total_bytes as f64 / (1024.0 * 1024.0),
            new_total_bytes as f64 / (1024.0 * 1024.0),
        );
        if inference_trace_enabled() {
            write_inference_trace(format_args!(
                "[MLX_TRACE] paged pool_grow blocks_before={} blocks_after={} old_mib={:.2} new_mib={:.2} drain_ms={:.3} grow_ms={:.3} ms={:.3}",
                current,
                new_num_blocks,
                old_total_bytes as f64 / (1024.0 * 1024.0),
                new_total_bytes as f64 / (1024.0 * 1024.0),
                grow_started.duration_since(started).as_secs_f64() * 1000.0,
                grow_started.elapsed().as_secs_f64() * 1000.0,
                started.elapsed().as_secs_f64() * 1000.0,
            ));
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
    pub(crate) fn try_release_pool_extents(&mut self, want_bytes: u64, evict_cached: bool) -> u64 {
        let keep = HashSet::new();
        self.release_pool_extents_above(want_bytes, evict_cached.then_some(&keep), false)
    }

    /// The bytes an extent cut gives back beyond [`Self::free_extent_bytes`]
    /// once the cache-only blocks outside the chains of `kept` prompts go
    /// (Splash `Cache::takeReclaim`'s victims); it over-counts the blocks a
    /// state still marks.
    pub(crate) fn cached_extent_bytes(&self, keep_one: bool, kept: &[&[u32]]) -> u64 {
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
    pub(crate) fn free_extent_bytes(&self, keep_one: bool) -> u64 {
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
    pub(crate) fn release_free_extents(&mut self, want_bytes: u64, keep_one: bool) -> u64 {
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
        if want_bytes == 0 || self.growth_hold {
            return 0;
        }
        let Ok(bytes_per_block) = self.bytes_per_block() else {
            return 0;
        };
        let extents = pool_extents_for_bytes(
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
        #[cfg(target_os = "macos")]
        if let Err(e) = self.eval_pending_pool_writes() {
            tracing::warn!(
                target: "mlx_core::paged_kv",
                "paged KV pool shrink aborted: could not flush pending pool writes: {e}"
            );
            return 0;
        }
        crate::array::memory::synchronize();

        let allocator = Arc::clone(&self.allocator);
        let mut guard = allocator.lock().unwrap_or_else(|e| e.into_inner());
        let current = guard.num_blocks();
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
        #[cfg(target_os = "macos")]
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
        if new_total_bytes != old_total_bytes
            && let Some(notifier) = self.pool_growth_notifier.as_ref()
        {
            notifier(new_total_bytes);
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
            "paged KV pool shrank {current} -> {} blocks ({:.2} -> {:.2} MiB, {} block(s) \
             moved, {evicted} cached block(s) evicted)",
            plan.num_blocks,
            old_total_bytes as f64 / (1024.0 * 1024.0),
            new_total_bytes as f64 / (1024.0 * 1024.0),
            plan.moves.len(),
        );
        old_total_bytes.saturating_sub(new_total_bytes)
    }

    /// Give back the layer bytes above the pool's block count that a cut
    /// which failed part way left behind, as Splash releases an empty extent
    /// before any cut or eviction, below the runway floor's reach
    /// (Splash `Cache::releaseExtent`). Caller holds the growth lock with pool
    /// writes flushed. Returns the bytes freed; 0 when nothing was pending.
    fn finish_pending_shrink(&mut self) -> u64 {
        if !self.layer_kv_pool.shrink_pending() {
            return 0;
        }
        #[cfg(target_os = "macos")]
        self.clear_native_graph_state();
        let old_total_bytes = self.layer_kv_pool.total_bytes();
        let num_blocks = self.layer_kv_pool.num_blocks();
        let shrunk = self.layer_kv_pool.shrink_to(num_blocks);
        let new_total_bytes = self.layer_kv_pool.total_bytes();
        if new_total_bytes != old_total_bytes
            && let Some(notifier) = self.pool_growth_notifier.as_ref()
        {
            notifier(new_total_bytes);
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
             ({:.2} -> {:.2} MiB)",
            old_total_bytes as f64 / (1024.0 * 1024.0),
            new_total_bytes as f64 / (1024.0 * 1024.0),
        );
        old_total_bytes.saturating_sub(new_total_bytes)
    }

    /// Pre-grow headroom probe: ask the load-time sizer how many blocks of
    /// the grow-target size the memory budget can back, reserving the
    /// grow's transient ([`Self::grow_transient_bytes`]), and every sibling
    /// pool registered with the coordinator counts against the same budget.
    /// Read-only (no allocations); `Err` must fail the grow closed.
    #[cfg(target_os = "macos")]
    fn grow_headroom_probe(&self, new_num_blocks: u32) -> Result<u32, String> {
        #[cfg(test)]
        if let Some(probe) = self.grow_headroom_probe_override.as_ref() {
            return probe(new_num_blocks);
        }
        let config = self.layer_kv_pool.config();
        let own_bytes = self.layer_kv_pool.total_bytes();
        let extra_reserved_bytes = self.grow_transient_bytes(new_num_blocks)?.saturating_add(
            crate::cache_limit::coordinator()
                .registered_pool_bytes()
                // The sizer reserves this pool's staging pair itself. Growth
                // keeps that same pair; only the old KV allocation overlaps
                // the new one. Sibling reservations retain their staging.
                .saturating_sub(own_bytes.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)),
        );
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
    #[cfg(target_os = "macos")]
    fn grow_transient_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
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
        #[cfg(target_os = "macos")]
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
        let mut released = Vec::new();
        for index in 0..replace_count {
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
        #[cfg(target_os = "macos")]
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
        let block_stride = usize::try_from(block_stride_u64).map_err(|_| {
            "read_sliding_raw_blocks_flat_for: block stride overflows usize".to_string()
        })?;
        let total_bytes = usize::try_from(total_bytes_u64).map_err(|_| {
            "read_sliding_raw_blocks_flat_for: total size overflows usize".to_string()
        })?;

        // Validate every live block slot before allocating the flat buffer.
        for b_idx in first_live_block as usize..total_blocks as usize {
            let block = table.blocks().get(b_idx).ok_or_else(|| {
                format!("read_sliding_raw_blocks_flat_for: missing block {b_idx} for seq {seq_id}")
            })?;
            if block.block_id == null_id {
                return Err(format!(
                    "read_sliding_raw_blocks_flat_for: live block {b_idx} was already pruned to null"
                ));
            }
        }

        let mut out = vec![0u8; total_bytes];
        for (slot_idx, b_idx) in (first_live_block as usize..total_blocks as usize).enumerate() {
            let block_id = table.blocks()[b_idx].block_id;
            let start = slot_idx * block_stride;
            self.layer_kv_pool
                .read_block_all_layers_into(block_id, &mut out[start..start + block_stride])?;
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
        self.request_tokens
            .extend_from_slice(&prompt_tokens[..boundary as usize]);
        self.cached_token_count = boundary;
        self.prefix_lookup_done = true;
        self.already_registered = false;
        self.restored_sidecar = None;
        self.aux_prefix_unbacked = false;
        #[cfg(target_os = "macos")]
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
        #[cfg(target_os = "macos")]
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
    pub(crate) fn record_tokens_for(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<(), String> {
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
        let block_table = self.block_table.as_mut().ok_or_else(|| {
            "rollback_last_tokens called before reset_for_new_request".to_string()
        })?;
        let prior_len = self.request_tokens.len() as u32;
        if n > prior_len {
            return Err(format!(
                "rollback_last_tokens: cannot roll back {n} tokens; only {prior_len} recorded"
            ));
        }
        let new_len = prior_len - n;
        self.request_tokens.truncate(new_len as usize);
        block_table.set_num_tokens(new_len);
        #[cfg(target_os = "macos")]
        self.meta.invalidate(MetadataClear::PrefillInputs);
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
    fn build_slot_mapping(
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

    #[cfg(target_os = "macos")]
    fn raw_key_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        let raw = self.layer_kv_pool.key_cache_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "key_pool_array").map_err(|e| format!("key_pool_array: {e}"))
    }

    #[cfg(target_os = "macos")]
    fn raw_value_pool_array(&self, layer_idx: u32) -> Result<MxArray, String> {
        let raw = self.layer_kv_pool.value_cache_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "value_pool_array").map_err(|e| format!("value_pool_array: {e}"))
    }

    /// The K and V scale planes of `layer_idx` as fresh f32 views, or the
    /// unit `[1]` array for a pool without scale planes.
    #[cfg(target_os = "macos")]
    fn raw_scale_arrays(&self, layer_idx: u32) -> Result<(MxArray, MxArray), String> {
        if self.layer_kv_pool.cache_dtype().scale_bytes() == 0 {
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
    #[cfg(target_os = "macos")]
    fn raw_index_array(&self, layer_idx: u32) -> Result<Option<MxArray>, String> {
        if self.layer_kv_pool.layout().index_rows == 0 {
            return Ok(None);
        }
        let raw = self.layer_kv_pool.index_array_raw(layer_idx)?;
        MxArray::from_handle(raw, "index_pool_array")
            .map(Some)
            .map_err(|e| format!("index_pool_array: {e}"))
    }

    #[cfg(target_os = "macos")]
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
            self.native_pool_arrays[idx] = Some(NativePoolArrays {
                key,
                value,
                k_scale,
                v_scale,
                index,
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

    #[cfg(target_os = "macos")]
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
        let index = match self.native_pool_arrays[idx].take() {
            Some(state) if state.generation == generation => state.index,
            _ => self.raw_index_array(layer_idx)?,
        };
        self.native_pool_arrays[idx] = Some(NativePoolArrays {
            key: arrays.key,
            value: arrays.value,
            k_scale: arrays.k_scale,
            v_scale: arrays.v_scale,
            index,
            dirty: true,
            generation,
        });
        Ok(())
    }

    /// Adopt the four outputs of `mlx_paged_kv_write_forward` as the
    /// layer's pool arrays. `Ok(false)` (outputs freed) when the call
    /// failed. A pool without scale planes keeps the unit scale array: its
    /// scale outputs alias that `[1]` input.
    #[cfg(target_os = "macos")]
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
        let (k_scale, v_scale) = if self.layer_kv_pool.cache_dtype().scale_bytes() == 0 {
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

    #[cfg(target_os = "macos")]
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

    #[cfg(target_os = "macos")]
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
            }
        }
        (dirty_layers, arrays)
    }

    #[cfg(target_os = "macos")]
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
        MxArray::eval_arrays(&refs).map_err(|e| format!("eval_pending_pool_writes: {e}"))?;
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

    #[cfg(target_os = "macos")]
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
        MxArray::flush_graph_barrier_with_context(&refs, "paged_kv_async_pool_writes")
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

    #[cfg(target_os = "macos")]
    pub(crate) fn discard_pending_pool_writes(&mut self) {
        for slot in &mut self.native_pool_arrays {
            if slot.as_ref().is_some_and(|s| s.dirty) {
                *slot = None;
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn eval_pending_pool_write_for_layer(&mut self, layer_idx: u32) -> Result<(), String> {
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
        let mut pending: Vec<MxArray> = Vec::with_capacity(4 + usize::from(state.index.is_some()));
        for arr in [&state.key, &state.value, &state.k_scale, &state.v_scale]
            .into_iter()
            .chain(state.index.iter())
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

    #[cfg(target_os = "macos")]
    fn kv_dtype_raw(&self) -> Result<u8, String> {
        match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Float16 => Ok(0),
            mlx_paged_attn::metal::MetalDtype::BFloat16 => Ok(1),
            mlx_paged_attn::metal::MetalDtype::Int8 => Ok(3),
            mlx_paged_attn::metal::MetalDtype::Float32 => {
                Err("Float32 KV cache is unsupported".to_string())
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn eval_pending_pool_writes(&mut self) -> Result<(), String> {
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn async_eval_pending_pool_writes(&mut self) -> Result<(), String> {
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn discard_pending_pool_writes(&mut self) {}

    /// The lazy pool arrays of `layer_idx`'s unevaluated native writes on the
    /// live pool, as eval roots; empty when it has none.
    #[cfg(target_os = "macos")]
    pub(crate) fn pending_pool_write_arrays(&self, layer_idx: u32) -> Vec<MxArray> {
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
                arrays
            }
            _ => Vec::new(),
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn pending_pool_write_arrays(&self, _layer_idx: u32) -> Vec<MxArray> {
        Vec::new()
    }

    /// Whether every pool array `layer_idx` holds is evaluated.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn pool_writes_evaluated(&self, layer_idx: u32) -> bool {
        let ready =
            |array: &MxArray| unsafe { mlx_sys::mlx_array_is_available(array.as_raw_ptr()) };
        match self.native_pool_arrays.get(layer_idx as usize) {
            Some(Some(state)) => {
                ready(&state.key)
                    && ready(&state.value)
                    && ready(&state.k_scale)
                    && ready(&state.v_scale)
            }
            _ => true,
        }
    }

    /// Write a chunk of K/V tokens into the layer's paged Metal buffers by
    /// emitting the C++ `paged_kv_write` custom primitive and storing the
    /// returned pool arrays so later MLX paged-attention reads depend on the
    /// write in the same graph.
    ///
    /// `keys` / `values` must have shape `[num_tokens, num_kv_heads,
    /// head_size]` matching the pool's config. `first_logical_position`
    /// is the logical-token index in the active request where this chunk
    /// starts; it must equal `current_token_count - num_tokens`.
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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

    #[cfg(target_os = "macos")]
    fn native_write(
        &mut self,
        layer_idx: u32,
        keys: &MxArray,
        values: &MxArray,
        first_logical_position: u32,
        num_tokens: u32,
    ) -> Result<(), String> {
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
        #[cfg(test)]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
    pub(crate) fn update_keys_values_native_ragged(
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
    #[cfg(target_os = "macos")]
    pub(crate) fn build_ragged_slot_mapping(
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
    #[cfg(target_os = "macos")]
    pub(crate) fn update_keys_values_native_with_slot_mapping(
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    /// `kv_mode`: `0` = INT8-KTM, `1` = BF16 vLLM (x=8), `2` = BF16 values_token_major.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_fused_write_pool_arrays(
        &mut self,
        layer_idx: u32,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, u32), String> {
        let pool = self.native_pool_arrays_for_layer(layer_idx)?;
        let kv_mode = match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Int8 => {
                if !self.layer_kv_pool.layout().keys_token_major
                    || self.layer_kv_pool.layout().values_token_major
                {
                    return Err(
                        "native_fused_write_pool_arrays: INT8 pool requires KTM layout".to_string(),
                    );
                }
                0u32
            }
            mlx_paged_attn::metal::MetalDtype::BFloat16 => {
                if self.layer_kv_pool.layout().values_token_major {
                    2u32
                } else {
                    1u32
                }
            }
            other => {
                return Err(format!(
                    "native_fused_write_pool_arrays: unsupported cache dtype {other:?}"
                ));
            }
        };
        Ok((pool.key, pool.value, pool.k_scale, pool.v_scale, kv_mode))
    }

    /// Adopt the four dependency-carrying pool arrays produced by a fused native KV write kernel.
    #[cfg(target_os = "macos")]
    pub(crate) fn commit_native_fused_write(
        &mut self,
        layer_idx: u32,
        k_pool: MxArray,
        v_pool: MxArray,
        k_scale: MxArray,
        v_scale: MxArray,
    ) -> Result<(), String> {
        let (k_scale, v_scale) = if self.layer_kv_pool.cache_dtype().scale_bytes() == 0 {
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
        #[cfg(target_os = "macos")]
        {
            let n_copies = src_slots.len() as i64;
            let src_arr = MxArray::from_int64(&src_slots, &[n_copies])
                .map_err(|e| format!("compact_kv_path_for src_slots: {e}"))?;
            let dst_arr = MxArray::from_int64(&dst_slots, &[n_copies])
                .map_err(|e| format!("compact_kv_path_for dst_slots: {e}"))?;
            let num_layers = self.layer_kv_pool.num_layers();
            let num_kv_heads = self.layer_kv_pool.config().num_kv_heads;
            let head_size = self.layer_kv_pool.config().head_size;
            let block_size = self.block_size;
            for layer_idx in 0..num_layers as u32 {
                let (k_pool, v_pool, k_scale, v_scale, kv_mode) =
                    self.native_fused_write_pool_arrays(layer_idx)?;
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
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (src_slots, dst_slots);
            Err("compact_kv_path_for is only supported on macOS (Metal backend)".to_string())
        }
    }

    /// Non-macOS stub: the underlying Metal kernel is macOS-only. Calling
    /// this on another platform is a programming error rather than a
    /// runtime fallback.
    #[cfg(not(target_os = "macos"))]
    pub fn update_keys_values_native(
        &mut self,
        _layer_idx: u32,
        _keys: &MxArray,
        _values: &MxArray,
        _first_logical_position: u32,
    ) -> Result<(), String> {
        Err("update_keys_values_native is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn update_keys_values_native_recorded(
        &mut self,
        _layer_idx: u32,
        _keys: &MxArray,
        _values: &MxArray,
        _first_logical_position: u32,
        _floor: u32,
    ) -> Result<(), String> {
        Err(
            "update_keys_values_native_recorded is only supported on macOS (Metal backend)"
                .to_string(),
        )
    }

    #[cfg(not(target_os = "macos"))]
    pub fn update_keys_values_native_batched(
        &mut self,
        _layer_idx: u32,
        _keys: &MxArray,
        _values: &MxArray,
        _rows: &[(SeqId, u32)],
    ) -> Result<(), String> {
        Err(
            "update_keys_values_native_batched is only supported on macOS (Metal backend)"
                .to_string(),
        )
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn update_keys_values_native_ragged(
        &mut self,
        _layer_idx: u32,
        _keys: &MxArray,
        _values: &MxArray,
        _rows: &[PagedRaggedRow],
    ) -> Result<(), String> {
        Err(
            "update_keys_values_native_ragged is only supported on macOS (Metal backend)"
                .to_string(),
        )
    }

    #[cfg(not(target_os = "macos"))]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn build_ragged_slot_mapping(
        &mut self,
        _rows: &[PagedRaggedRow],
    ) -> Result<(MxArray, u32), String> {
        Err("build_ragged_slot_mapping is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn update_keys_values_native_with_slot_mapping(
        &mut self,
        _layer_idx: u32,
        _keys: &MxArray,
        _values: &MxArray,
        _slot_mapping: &MxArray,
        _total_queries: u32,
    ) -> Result<(), String> {
        Err(
            "update_keys_values_native_with_slot_mapping is only supported on macOS (Metal backend)"
                .to_string(),
        )
    }

    #[cfg(not(target_os = "macos"))]
    pub fn decode_attention_inputs_batched(
        &mut self,
        _seq_ids: &[SeqId],
    ) -> Result<(MxArray, MxArray, u32), String> {
        Err(
            "decode_attention_inputs_batched is only supported on macOS (Metal backend)"
                .to_string(),
        )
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
    #[cfg(target_os = "macos")]
    fn decode_attention_inputs(&mut self) -> Result<(MxArray, MxArray, u32), String> {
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
    #[cfg(target_os = "macos")]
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

    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
    fn ragged_attention_inputs(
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

    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
                self.layer_kv_pool.num_layers() as u32,
            )
        } else {
            grouped_stripes
        }
    }

    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
    pub(crate) fn gather_kv_for_ragged_graph(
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

    #[cfg(not(target_os = "macos"))]
    pub fn gather_kv_for_decode_graph_batched(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _seq_ids: &[SeqId],
        _scale: f32,
        _softcap: f32,
    ) -> Result<MxArray, String> {
        Err(
            "gather_kv_for_decode_graph_batched is only supported on macOS (Metal backend)"
                .to_string(),
        )
    }

    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_kv_for_decode_graph_batched_with_plan(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _seq_ids: &[SeqId],
        _scale: f32,
        _softcap: f32,
        _route_hint: PagedDecodeRouteHint,
        _grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        Err("graph-native paged attention requires Metal".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn gather_kv_for_ragged_graph(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _rows: &[PagedRaggedRow],
        _scale: f32,
        _softcap: f32,
    ) -> Result<MxArray, String> {
        Err("gather_kv_for_ragged_graph is only supported on macOS (Metal backend)".to_string())
    }

    /// Route-hinted graph-native decode attention with a grouped partition
    /// plan (`grouped_stripes`, 0 = unplanned). The hint and plan are
    /// captured in the lazy MLX primitive; they never change pool ownership,
    /// block tables, or sequence length.
    #[cfg(target_os = "macos")]
    pub(crate) fn gather_kv_for_decode_graph_with_plan(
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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

    /// Graph-native compact paged attention for a multi-token prefill suffix.
    ///
    /// This keeps the active paged K/V pool authoritative but represents the
    /// suffix as one continuing sequence. It therefore uploads one physical
    /// block-table row instead of duplicating that row for every query token.
    #[cfg(target_os = "macos")]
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
                // here is not "inert": the Metal kernel treats 0 as the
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

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn force_portable_prefill(&mut self) {
        self.portable_prefill_forced = true;
    }

    #[cfg(target_os = "macos")]
    fn portable_prefill(&self) -> bool {
        #[cfg(test)]
        if self.portable_prefill_forced {
            return true;
        }
        !device_prefill_mpp_builds()
    }

    /// The varlen dispatch tiles only an int8 pool's rows; a bf16 pool's rows
    /// run in pieces of the same bound, or their partials outgrow the
    /// workspace the memory plan prices.
    #[cfg(target_os = "macos")]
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
            #[cfg(test)]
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
    /// launch writes the adapter's one workspace, sized by the pass's bound.
    /// Rows at or past `int8_queries_from` score INT8 codes: a chunk that
    /// holds rows on both sides runs as two launches, one per side.
    #[cfg(target_os = "macos")]
    pub(crate) fn paged_prefill_attention(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
    ) -> Result<MxArray, String> {
        if self.sliding_window != 0 {
            return Err(format!(
                "paged_prefill_attention: refusing a sliding group (sliding_window = {}); \
                 the kernel attends every visible page",
                self.sliding_window
            ));
        }
        if (layer_idx as usize) >= self.layer_kv_pool.num_layers() {
            return Err(format!(
                "paged_prefill_attention: layer_idx {layer_idx} out of range (num_layers = {})",
                self.layer_kv_pool.num_layers()
            ));
        }
        // Splash has no fallback: its prefill reads pages only through the
        // tensor-op tile (kernels/prefill/paged_attention.metal,
        // paged_attention_tile.h). A GPU that cannot build these pipelines
        // (a hosted VM GPU) attends through the plain-Metal varlen kernel.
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
            )?);
        }
        MxArray::concatenate_many(outputs.iter().collect(), Some(0))
            .map_err(|e| format!("paged_prefill_attention: concatenate: {e}"))
    }

    /// One tile launch of rows on one side of the position rule.
    #[cfg(target_os = "macos")]
    fn paged_prefill_launch(
        &mut self,
        layer_idx: u32,
        queries: &MxArray,
        committed: u32,
        pass: mlx_paged_attn::prefill_plan::Pass,
        scale: f32,
        int8_queries: bool,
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
        let (block_table, _, _, _, _) = self.varlen_prefill_attention_inputs(committed, rows)?;
        let PoolLayerArrays {
            key: k_pool,
            value: v_pool,
            k_scale,
            v_scale,
        } = self.native_pool_arrays_for_layer(layer_idx)?;
        let splits = prefill_plan::splits(pass, rows, committed, device_pages_per_split());
        let bound = prefill_plan::workspace_bound_floats(pass, query_heads, head_size);
        let workspace = match self.prefill_workspace.take() {
            Some(held) if held.size().map_err(|e| e.to_string())? >= bound => held,
            _ => MxArray::zeros(&[bound as i64], Some(DType::Float32))
                .map_err(|e| format!("paged_prefill_attention: workspace: {e}"))?,
        };
        let mut attention = std::ptr::null_mut();
        let mut workspace_out = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_paged_prefill_attention_forward(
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
        self.prefill_workspace = Some(workspace);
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
    pub fn gather_kv_for_dense_cache_hit_prefill(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow), String> {
        let window = DenseAttentionWindow(self.sliding_window);
        let (keys, values) = self.gather_kv_dense_unchecked(layer_idx, total_context)?;
        Ok((keys, values, window))
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn gather_kv_for_windowed_prefill(
        &mut self,
        _layer_idx: u32,
        _total_context: u32,
        _query_len: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow, u32), String> {
        Err("windowed paged prefill requires Metal".to_string())
    }

    /// Gather a window-plus-chunk span, retaining one masked boundary key so
    /// the usual 1024-token window plus 512-token chunk stays tile-aligned.
    /// The existing mask excludes that extra key. Subtract the returned origin
    /// from the causal-mask offset, never from RoPE or the cache cursor.
    #[cfg(target_os = "macos")]
    pub(crate) fn gather_kv_for_windowed_prefill(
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

    #[cfg(target_os = "macos")]
    fn gather_kv_dense_unchecked(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray), String> {
        self.gather_kv_dense_range(layer_idx, 0, total_context)
    }

    /// Gather a bounded logical range while retaining graph-native pool writes.
    #[cfg(target_os = "macos")]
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

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn paged_prefill_attention(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _committed: u32,
        _pass: mlx_paged_attn::prefill_plan::Pass,
        _scale: f32,
    ) -> Result<MxArray, String> {
        Err("paged_prefill_attention is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn gather_kv_for_prefill_chunk_varlen(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _cached_prefix_len: u32,
        _scale: f32,
    ) -> Result<MxArray, String> {
        Err(
            "gather_kv_for_prefill_chunk_varlen is only supported on macOS (Metal backend)"
                .to_string(),
        )
    }

    #[cfg(not(target_os = "macos"))]
    pub fn gather_kv_for_prefill_sdpa(
        &mut self,
        _layer_idx: u32,
        _total_context: u32,
    ) -> Result<(MxArray, MxArray), String> {
        Err("gather_kv_for_prefill_sdpa is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn gather_kv_for_dense_cache_hit_prefill(
        &mut self,
        _layer_idx: u32,
        _total_context: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow), String> {
        Err(
            "gather_kv_for_dense_cache_hit_prefill is only supported on macOS (Metal backend)"
                .to_string(),
        )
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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

    /// Non-macOS stub.
    #[cfg(not(target_os = "macos"))]
    pub fn gather_kv_for_decode_graph(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _scale: f32,
        _softcap: f32,
    ) -> Result<MxArray, String> {
        Err("gather_kv_for_decode_graph is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn gather_kv_for_decode_graph_with_plan(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _scale: f32,
        _softcap: f32,
        _route_hint: PagedDecodeRouteHint,
        _grouped_stripes: u32,
    ) -> Result<MxArray, String> {
        Err("gather_kv_for_decode_graph is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn gather_kv_for_prefill_chunk(
        &mut self,
        _layer_idx: u32,
        _queries: &MxArray,
        _cached_prefix_len: u32,
        _scale: f32,
    ) -> Result<MxArray, String> {
        Err("gather_kv_for_prefill_chunk is only supported on macOS (Metal backend)".to_string())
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
    pub fn read_kv_range_for_dense_attention(
        &mut self,
        layer_idx: u32,
        total_context: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow), String> {
        let window = DenseAttentionWindow(self.sliding_window);
        let (keys, values) = self.read_kv_range_unchecked(layer_idx, 0, total_context)?;
        Ok((keys, values, window))
    }

    #[cfg(target_os = "macos")]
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

    /// Non-macOS stub.
    #[cfg(not(target_os = "macos"))]
    pub fn read_kv_range(
        &mut self,
        _layer_idx: u32,
        _start_pos: u32,
        _num_tokens: u32,
    ) -> Result<(MxArray, MxArray), String> {
        Err("read_kv_range is only supported on macOS (Metal backend)".to_string())
    }

    /// Non-macOS stub.
    #[cfg(not(target_os = "macos"))]
    pub fn read_kv_range_for_dense_attention(
        &mut self,
        _layer_idx: u32,
        _total_context: u32,
    ) -> Result<(MxArray, MxArray, DenseAttentionWindow), String> {
        Err(
            "read_kv_range_for_dense_attention is only supported on macOS (Metal backend)"
                .to_string(),
        )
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

        #[cfg(target_os = "macos")]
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
        // be a trailing under-filled block beyond this.
        let blocks_slice = &block_table.blocks()[..num_full_blocks.min(block_table.num_blocks())];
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
    pub(crate) fn register_full_blocks_for_reuse_for(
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
    pub(crate) fn register_committed_blocks(
        &mut self,
        upto: usize,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Result<(), String> {
        const OP: &str = "register_committed_blocks";
        self.bind_request_cache_salt(cache_salt, OP)?;
        self.ensure_aux_prefix_primed(OP)?;
        #[cfg(target_os = "macos")]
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
    pub fn release_request(&mut self) -> Result<u32, String> {
        // A failed turn leaves the workspace lazy on its abandoned attention
        // graph and pool writes; the next launch would evaluate that graph.
        // Splash `AttentionPartials` is plain scratch with no graph.
        #[cfg(target_os = "macos")]
        {
            self.prefill_workspace = None;
        }
        if let Some(seq_id) = self.active_seq {
            self.clear_refusal(seq_id);
        }
        let Some(table) = self.block_table.as_ref() else {
            // Idempotent release is also the last-resort cleanup path after a
            // partially failed lifecycle transition. Never let graph arrays or
            // request-shaped metadata outlive the request table they describe.
            #[cfg(target_os = "macos")]
            self.meta.invalidate(MetadataClear::ActiveRequest);
            return Ok(0);
        };

        let null_id = self.null_block.as_ref().map(|block| block.block_id);
        let blocks = table
            .blocks()
            .iter()
            .filter(|block| Some(block.block_id) != null_id)
            .cloned()
            .collect::<Vec<_>>();
        let count = blocks.len() as u32;

        // Acquire the allocator before taking `block_table`. If locking fails,
        // the live request remains intact and a caller can still inspect or
        // retry its cleanup; only graph-native views are cleared because they
        // must not survive a failed release boundary.
        let allocator = Arc::clone(&self.allocator);
        let mut guard = match allocator.lock() {
            Ok(guard) => guard,
            Err(error) => {
                #[cfg(target_os = "macos")]
                self.meta.invalidate(MetadataClear::ActiveRequest);
                return Err(format!("BlockAllocator mutex poisoned: {error}"));
            }
        };
        let turn_end = self
            .active_seq
            .and_then(|seq_id| self.turn_end_stamps.remove(&seq_id));
        for block in blocks {
            guard.free_at(block, turn_end);
        }
        drop(guard);
        let _released_table = self.block_table.take().ok_or_else(|| {
            "release_request table remained present while allocator was locked".to_string()
        })?;
        self.active_seq = None;

        self.cached_token_count = 0;
        self.request_tokens.clear();
        self.restored_sidecar = None;
        // The request that carried the obligation is gone.
        self.aux_prefix_unbacked = false;
        self.cold_capture = ColdCaptureOutcome::default();
        #[cfg(target_os = "macos")]
        {
            self.meta.request.prefill_attention_inputs_cache = None;
            self.meta.invalidate(MetadataClear::ActiveRequest);
        }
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
        #[cfg(target_os = "macos")]
        {
            self.meta.invalidate(MetadataClear::RaggedInputs);
        }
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
        let mut guard = self
            .allocator
            .lock()
            .map_err(|e| format!("BlockAllocator mutex poisoned: {e}"))?;
        guard.purge_prefix_cache();
        drop(guard);
        // Purging the hot prefix cache does not touch the SSD cold tier, so
        // arm a one-shot suppressor: the next lookup must NOT restore the
        // just-cleared prefix from disk (see `suppress_cold_restore_once`).
        self.suppress_cold_restore_once = true;
        #[cfg(target_os = "macos")]
        self.clear_native_graph_state();
        Ok(released)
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
            #[cfg(target_os = "macos")]
            self.meta.invalidate(MetadataClear::AttentionInputs);
            return Ok(0);
        }
        // Reuse `register_full_blocks_for_reuse`'s implementation for the
        // registration half; the only difference is that we do NOT call
        // `release_request` after it.
        let result = self.register_full_blocks_for_reuse(extra_keys, cache_salt);
        #[cfg(target_os = "macos")]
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
            #[cfg(target_os = "macos")]
            self.meta.invalidate(MetadataClear::AttentionInputs);
            return Ok(0);
        }
        let result =
            self.register_full_blocks_for_reuse_per_block(extra_keys_per_block, cache_salt);
        #[cfg(target_os = "macos")]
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
            #[cfg(target_os = "macos")]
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
        #[cfg(target_os = "macos")]
        {
            self.meta.invalidate(MetadataClear::AttentionInputs);
            self.meta.invalidate(MetadataClear::DecodePlanning);
        }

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
        #[cfg(target_os = "macos")]
        self.eval_pending_pool_writes()?;
        self.already_registered = true;
        self.prefix_lookup_done = true;
        self.stamp_turn_end();
        #[cfg(target_os = "macos")]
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
    pub(crate) fn turn_end_stamp(&self, seq_id: SeqId) -> Option<u64> {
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

    fn refusal_of(&self, seq_id: SeqId) -> Option<u32> {
        self.refusals()
            .get(&seq_id)
            .map(|refusal| refusal.additional)
    }

    pub(crate) fn clear_refusals(&self) {
        self.refusals().clear();
    }

    /// Holds the pool at its size (no grow, no extent release) until
    /// called with `false`.
    pub(crate) fn set_growth_hold(&mut self, hold: bool) {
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
    #[cfg(test)]
    pub(crate) fn take_refusal(&self) -> Option<u32> {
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
    pub(crate) fn take_block_refusal(&self) -> Option<BlockRefusal> {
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

    #[cfg(test)]
    pub(crate) fn refuse_for_test(&self, seq_id: SeqId, blocks: u32) {
        self.refuse(seq_id, blocks);
    }

    fn allocator_guard(&self) -> std::sync::MutexGuard<'_, BlockAllocator> {
        self.allocator.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Free blocks plus the cached blocks `allocate` may take.
    pub(crate) fn takeable_blocks(&self) -> u32 {
        self.allocator_guard().free_or_evictable_blocks()
    }

    /// Cache-only blocks inside a marked chain.
    pub(crate) fn marked_blocks(&self) -> u32 {
        let guard = self.allocator_guard();
        let (reusable, evictable) = guard.reusable_and_evictable_blocks();
        reusable.saturating_sub(evictable)
    }

    /// Whether the prefix cache holds a block under `hash`.
    pub(crate) fn prefix_cached(&self, hash: u64) -> bool {
        self.allocator_guard().is_cached(hash)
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

    pub(crate) fn set_state_marks(&self, hashes: impl IntoIterator<Item = u64>) {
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

    pub(crate) fn block_telemetry(&self) -> Result<PagedBlockTelemetry, String> {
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

    pub(crate) fn pool_allocated_bytes(&self) -> Result<u64, String> {
        let config = self.layer_kv_pool.config();
        mlx_paged_attn::profile::bytes_per_block(
            self.layer_kv_pool.num_layers() as u32,
            config.num_kv_heads,
            config.head_size,
            config.block_size,
            self.layer_kv_pool.cache_dtype(),
        )
        .map(|bytes| bytes.saturating_mul(self.layer_kv_pool.num_blocks() as u64))
        .map_err(|error| error.to_string())
    }

    /// Bytes of one physical block over every layer and plane.
    pub(crate) fn bytes_per_block(&self) -> Result<u64, String> {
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

        #[cfg(target_os = "macos")]
        {
            self.meta.grouped_d512_capability(
                num_query_heads,
                self.layer_kv_pool.config().num_kv_heads as i32,
            )
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = num_query_heads;
            Ok(false)
        }
    }

    /// Capture the process-local memory bounds used by cache-hit prefill.
    ///
    /// The snapshot is cached until the adapter's token cursor changes, so a
    /// Qwen3.6 chunk probes once and all 16 full-attention layers use the same
    /// numbers. Metal's `currentAllocatedSize` is process-wide for the device
    /// and therefore includes the private buffers backing `LayerKVPool`, which
    /// MLX's active/cache counters intentionally do not own or report.
    pub fn prefill_memory_snapshot(&mut self) -> PagedPrefillMemorySnapshot {
        #[cfg(target_os = "macos")]
        {
            self.prefill_memory_snapshot_with(Self::probe_prefill_memory_snapshot)
        }

        #[cfg(not(target_os = "macos"))]
        {
            PagedPrefillMemorySnapshot::default()
        }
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
        #[cfg(target_os = "macos")]
        {
            if let Some(snapshot) = self.meta.decode_planning_snapshot(context_bucket_end) {
                return snapshot;
            }
            let snapshot = Self::probe_prefill_memory_snapshot(self);
            self.meta.init_decode_planning(context_bucket_end, snapshot);
            snapshot
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = context_bucket_end;
            PagedPrefillMemorySnapshot::default()
        }
    }

    /// Whether graph-native SDPA already failed in this context bucket.
    pub fn decode_sdpa_failed(&self, context_bucket_end: u32) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.meta.decode_sdpa_failed(context_bucket_end)
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = context_bucket_end;
            false
        }
    }

    /// Latch an SDPA construction/gather failure for the rest of this bucket.
    pub fn mark_decode_sdpa_failed(&mut self, context_bucket_end: u32) {
        #[cfg(target_os = "macos")]
        self.meta.mark_decode_sdpa_failed(context_bucket_end);

        #[cfg(not(target_os = "macos"))]
        let _ = context_bucket_end;
    }

    /// Return true once for each distinct route signature in a decode bucket.
    pub fn should_report_decode_route(&mut self, context_bucket_end: u32, signature: u64) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.meta
                .should_report_decode_route(context_bucket_end, signature)
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = (context_bucket_end, signature);
            true
        }
    }

    /// Return true once when SDPA falls back in a decode bucket.
    pub fn should_report_decode_fallback(&mut self, context_bucket_end: u32) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.meta.should_report_decode_fallback(context_bucket_end)
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = context_bucket_end;
            true
        }
    }

    #[cfg(target_os = "macos")]
    fn prefill_memory_snapshot_with(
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

    #[cfg(target_os = "macos")]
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
    pub(crate) fn prefill_sdpa_cache_dtype(&self) -> Option<DType> {
        if self.sliding_window != 0 {
            return None;
        }
        match self.layer_kv_pool.cache_dtype() {
            mlx_paged_attn::metal::MetalDtype::Float16 => Some(DType::Float16),
            mlx_paged_attn::metal::MetalDtype::BFloat16 => Some(DType::BFloat16),
            mlx_paged_attn::metal::MetalDtype::Float32 => Some(DType::Float32),
            mlx_paged_attn::metal::MetalDtype::Int8 => None,
        }
    }

    /// The dtype a prism/Hadamard f32 operand is cast to before the paged
    /// write and read: the pool's io dtype (bf16 for an int8 pool, Splash io
    /// is always bf16).
    pub(crate) fn paged_operand_dtype(&self) -> Option<DType> {
        metal_io_dtype(self.layer_kv_pool.cache_dtype()).ok()
    }

    #[cfg(test)]
    pub(crate) fn cache_dtype(&self) -> mlx_paged_attn::metal::MetalDtype {
        self.layer_kv_pool.cache_dtype()
    }

    #[cfg(test)]
    pub(crate) fn page_layout(&self) -> mlx_paged_attn::PageLayout {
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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

    /// The K and V scale planes of `layer_idx` for a `&self` reader, like
    /// [`Self::key_pool_array`]: the last native write's outputs while the
    /// pool generation matches, else fresh views; the unit `[1]` array for a
    /// pool without scale planes.
    #[cfg(target_os = "macos")]
    pub fn scale_pool_arrays(&self, layer_idx: u32) -> Result<(MxArray, MxArray), String> {
        if self.layer_kv_pool.cache_dtype().scale_bytes() != 0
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
    #[cfg(target_os = "macos")]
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
        plane
            .take(&ids, 0)
            .and_then(|rows| {
                rows.reshape(&[
                    i64::from(pages * layout.index_rows),
                    i64::from(layout.index_dimension),
                ])
            })
            .and_then(|rows| rows.slice_axis(0, 0, i64::from(blocks)))
            .map_err(|e| e.to_string())
    }

    /// Non-macOS stub for `store_index_rows`.
    #[cfg(not(target_os = "macos"))]
    pub fn store_index_rows(
        &mut self,
        _layer_idx: u32,
        _rows: &MxArray,
        _first_block: u32,
    ) -> Result<MxArray, String> {
        Err("store_index_rows is only supported on macOS (Metal backend)".to_string())
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn meta_index_write_slots_for_test(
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

    /// Non-macOS stub for `index_rows`.
    #[cfg(not(target_os = "macos"))]
    pub fn index_rows(&self, _layer_idx: u32, _blocks: u32) -> Result<MxArray, String> {
        Err("index_rows is only supported on macOS (Metal backend)".to_string())
    }

    /// Non-macOS stub for `scale_pool_arrays`.
    #[cfg(not(target_os = "macos"))]
    pub fn scale_pool_arrays(&self, _layer_idx: u32) -> Result<(MxArray, MxArray), String> {
        Err("scale_pool_arrays is only supported on macOS (Metal backend)".to_string())
    }

    /// Non-macOS stub for `key_pool_array`.
    #[cfg(not(target_os = "macos"))]
    pub fn key_pool_array(&self, _layer_idx: u32) -> Result<MxArray, String> {
        Err("key_pool_array is only supported on macOS (Metal backend)".to_string())
    }

    /// Non-macOS stub for `index_pool_array`.
    #[cfg(not(target_os = "macos"))]
    pub fn index_pool_array(&self, _layer_idx: u32) -> Result<MxArray, String> {
        Err("index_pool_array is only supported on macOS (Metal backend)".to_string())
    }

    /// Non-macOS stub for `value_pool_array`.
    #[cfg(not(target_os = "macos"))]
    pub fn value_pool_array(&self, _layer_idx: u32) -> Result<MxArray, String> {
        Err("value_pool_array is only supported on macOS (Metal backend)".to_string())
    }

    /// The K scale array of `layer_idx` that the paged write and reads take.
    ///
    /// An int8 pool: the `[num_blocks, num_kv_heads, block_size]` f32 plane,
    /// as the last native write returned it while the pool generation
    /// matches (the write-before-read graph edge, like
    /// [`Self::key_pool_array`]), else a view built for this generation.
    /// Any other pool: the shared `[1]` fp32 `1.0`, a no-op for the kernel
    /// templates.
    #[cfg(target_os = "macos")]
    pub fn k_scale_array(&mut self, layer_idx: u32) -> Result<MxArray, String> {
        if self.layer_kv_pool.cache_dtype().scale_bytes() == 0 {
            return Ok(self.unit_kv_scale_array.clone());
        }
        Ok(self.native_pool_arrays_for_layer(layer_idx)?.k_scale)
    }

    /// The V twin of [`Self::k_scale_array`].
    #[cfg(target_os = "macos")]
    pub fn v_scale_array(&mut self, layer_idx: u32) -> Result<MxArray, String> {
        if self.layer_kv_pool.cache_dtype().scale_bytes() == 0 {
            return Ok(self.unit_kv_scale_array.clone());
        }
        Ok(self.native_pool_arrays_for_layer(layer_idx)?.v_scale)
    }

    /// Non-macOS `k_scale_array`: the callers live behind
    /// `#[cfg(target_os = "macos")]`; this keeps the non-macOS surface
    /// compiling for tooling cross-checks.
    #[cfg(not(target_os = "macos"))]
    pub fn k_scale_array(&mut self, _layer_idx: u32) -> Result<MxArray, String> {
        MxArray::from_float32(&[1.0], &[1])
            .map_err(|e| format!("scale_array: failed to build scale array: {e}"))
    }

    /// Non-macOS `v_scale_array`. See the non-macOS `k_scale_array`.
    #[cfg(not(target_os = "macos"))]
    pub fn v_scale_array(&mut self, _layer_idx: u32) -> Result<MxArray, String> {
        MxArray::from_float32(&[1.0], &[1])
            .map_err(|e| format!("scale_array: failed to build scale array: {e}"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn test_paged_attention_v2_aux_limit_matches_gemma4_overflow_shape() {
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            8192,
            16,
            8,
            8208,
            512
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            8192,
            16,
            8,
            16400,
            512
        ));
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            8176,
            16,
            8,
            16384,
            512
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::SingleRowBatch,
            1,
            24,
            4,
            i32::MAX as u32 + 1,
            256,
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::SingleRowBatch,
            i32::MAX as u32 + 1,
            24,
            4,
            i32::MAX as u32 + 1,
            256,
        ));
    }

    #[test]
    fn qwen35_dense_and_moe_aux_upper_bound_tracks_dispatch_layout() {
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                24,
                4,
                16_384,
                256,
            ),
            256
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                2,
                24,
                4,
                114_688,
                256,
            ),
            224,
            "two fixed rows are two sequences and cannot use grouped Qwen paging"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                1,
                24,
                4,
                114_688,
                256,
            ),
            224,
            "one varlen query cannot use the two-row grouped verifier"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                8_192,
                256,
            ),
            64
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                16_384,
                256,
            ),
            256
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                65_537,
                256,
            ),
            1_024
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                2,
                65_537,
                256,
            ),
            1_024,
            "Qwen3.5 MoE decode must reserve the grouped-stripe upper bound"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                2,
                32_767,
                256,
            ),
            64,
            "Qwen3.5 MoE decode must retain the generic bound below its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                2,
                32_768,
                256,
            ),
            256,
            "Qwen3.5 MoE decode must switch bounds at its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                16,
                2,
                16_383,
                256,
            ),
            32,
            "Qwen3.5 MoE verifier must retain the generic bound below its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                16,
                2,
                16_384,
                256,
            ),
            256,
            "Qwen3.5 MoE verifier must switch bounds at its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                16,
                2,
                65_537,
                256,
            ),
            1_024,
            "Qwen3.5 MoE verifier must reserve the grouped-stripe upper bound"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                4,
                65_537,
                256,
            ),
            129,
            "nearby unsupported head shapes must retain the generic bound"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                524_289,
                256,
            ),
            1_025,
            "generic fallback must win once it exceeds the fixed stripe count"
        );
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2,
            24,
            4,
            114_688,
            256
        ));
    }

    #[test]
    fn gemma4_grouped_aux_upper_bound_tracks_diagnostic_stripes() {
        let bound = |layout, rows, q_heads, kv_heads, context, head_size| {
            paged_attention_v2_partition_upper_bound(
                layout, rows, q_heads, kv_heads, context, head_size,
            )
        };
        assert_eq!(
            bound(PagedAttentionV2Layout::SingleRowBatch, 1, 16, 1, 512, 512),
            1,
            "V1 contexts cannot select the grouped V2 kernel"
        );
        for (context, expected) in [
            (513, 256),
            (4_096, 256),
            (4_097, 256),
            (8_192, 256),
            (8_193, 256),
            (16_384, 256),
            (65_537, 256),
            (131_073, 257),
        ] {
            assert_eq!(
                bound(
                    PagedAttentionV2Layout::SingleRowBatch,
                    1,
                    16,
                    1,
                    context,
                    512
                ),
                expected,
                "wrong Gemma grouped/generic upper bound at context {context}"
            );
        }
        assert_eq!(
            bound(PagedAttentionV2Layout::Varlen, 1, 16, 1, 3_458, 512),
            7,
            "Gemma grouped decode is single-row only"
        );
        assert_eq!(
            bound(PagedAttentionV2Layout::SingleRowBatch, 1, 8, 2, 3_458, 512),
            7,
            "nearby head shapes retain the generic bound"
        );
    }

    #[test]
    fn qwen27b_varlen_aux_limit_matches_dispatch_boundaries() {
        // With q=2,048, 24 heads and D=256, context 87,040 is the last
        // generic 512-token partition count whose partial output fits i32.
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2_048,
            24,
            4,
            87_040,
            256
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2_048,
            24,
            4,
            87_041,
            256
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2_048,
            24,
            4,
            114_688,
            256
        ));

        // At context 114,688 (224 partitions), q=1,560 is the exact
        // maximum; one more query row crosses the same element limit.
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            1_560,
            24,
            4,
            114_688,
            256
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            1_561,
            24,
            4,
            114_688,
            256
        ));
    }

    fn new_allocator(num_blocks: u32, block_size: u32) -> Arc<Mutex<BlockAllocator>> {
        Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )))
    }

    fn open_test_cold_cache(
        root: std::path::PathBuf,
    ) -> Result<mlx_paged_attn::ColdCacheManager, String> {
        // Persistence fixtures must not depend on the host disk's free-space reserve.
        mlx_paged_attn::ColdCacheManager::open_at(root, 16 * 1024 * 1024, 0, 8)
    }

    /// Build a placeholder `LayerKVPool` matching the allocator's capacity.
    /// Uses `LayerKVPool::new_for_test` so the lifecycle-only tests below
    /// don't pay GPU-allocation costs and aren't constrained to the
    /// production-validated `block_size` set (8/16/32).
    ///
    /// On macOS sandboxes / CI VMs without a Metal device, `new_for_test`
    /// returns `Err("No Metal device found")`. We surface that as `None`
    /// so each lifecycle test can `let Some(pool) = ... else { return; }`
    /// and skip cleanly. Any other error (zero blocks/layers, etc.) is a
    /// real bug and panics. Spec: "Graceful degrade when GPU absent is
    /// OK" — apply that uniformly to all adapter tests that need a pool,
    /// not just the Metal-write happy-path.
    fn maybe_test_pool(
        num_blocks: u32,
        block_size: u32,
    ) -> Option<Arc<mlx_paged_attn::LayerKVPool>> {
        // Default to Float16 cache — lifecycle tests don't dispatch kernels
        // so the dtype only affects the `cache_dtype` field. The BF16
        // numerical-correctness test below builds its own pool with
        // `MetalDtype::BFloat16` directly.
        maybe_test_pool_with_dtype(
            num_blocks,
            block_size,
            mlx_paged_attn::metal::MetalDtype::Float16,
        )
    }

    fn maybe_test_pool_with_dtype(
        num_blocks: u32,
        block_size: u32,
        cache_dtype: mlx_paged_attn::metal::MetalDtype,
    ) -> Option<Arc<mlx_paged_attn::LayerKVPool>> {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            num_kv_heads: 1,
            head_size: 32,
            num_layers: 2,
            // gpu_memory_mb is unused by new_for_test (it skips validate).
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        match mlx_paged_attn::LayerKVPool::new_for_test(cfg, num_blocks, 2, cache_dtype) {
            Ok(p) => Some(Arc::new(p)),
            Err(e) if e.contains("No Metal device found") => None,
            Err(e) => panic!("unexpected new_for_test failure: {e}"),
        }
    }

    /// Test shim mimicking the legacy two-arg `PagedKVCacheAdapter::new`
    /// signature. Internally pairs the supplied allocator with a
    /// placeholder `LayerKVPool` of matching capacity. Returns `None` if
    /// Metal is unavailable so the caller can bail-with-skip; returns
    /// `Some(Err(...))` when the adapter constructor itself rejects (used
    /// by the validation tests that probe pool/adapter mismatch errors).
    fn maybe_make_adapter(
        allocator: Arc<Mutex<BlockAllocator>>,
        block_size: u32,
    ) -> Option<Result<PagedKVCacheAdapter, String>> {
        let num_blocks = allocator.lock().unwrap().num_blocks();
        let pool = maybe_test_pool(num_blocks, block_size)?;
        Some(PagedKVCacheAdapter::new(allocator, pool, block_size))
    }

    /// Convenience for tests that just want a constructed adapter and
    /// expect success. Returns `None` if Metal is unavailable (skip);
    /// panics if `PagedKVCacheAdapter::new` itself returns `Err` (real
    /// bug). The validation tests that need to inspect the adapter
    /// constructor's `Err` go through `maybe_make_adapter` instead.
    fn maybe_adapter(
        allocator: Arc<Mutex<BlockAllocator>>,
        block_size: u32,
    ) -> Option<PagedKVCacheAdapter> {
        Some(maybe_make_adapter(allocator, block_size)?.expect("adapter ctor must succeed"))
    }

    fn maybe_sliding_adapter(
        num_blocks: u32,
        block_size: u32,
        sliding_window: u32,
        logical_max_tokens: u32,
    ) -> Option<PagedKVCacheAdapter> {
        let allocator = new_allocator(num_blocks, block_size);
        let pool = maybe_test_pool(num_blocks, block_size)?;
        Some(
            PagedKVCacheAdapter::new_sliding(
                allocator,
                pool,
                block_size,
                sliding_window,
                logical_max_tokens,
            )
            .expect("sliding adapter ctor must succeed"),
        )
    }

    /// Submit-ahead decode primitives: `record_placeholder_token` grows
    /// the cursor/block table exactly like a real record (the write slot
    /// is count-derived, the sentinel value is never consulted),
    /// `patch_last_recorded_token` commits the real id in place, and a
    /// terminal `rollback_last_tokens(1)` removes the placeholder
    /// wholesale — net zero logical state.
    #[test]
    fn placeholder_token_record_patch_and_rollback() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 8), 8) else {
            return;
        };
        adapter.reset_for_new_request(1).unwrap();
        adapter.record_tokens(&[10, 11, 12]).unwrap();
        let block_ids_before = adapter.block_table().unwrap().block_ids();

        // Placeholder advances the cursor + table like a real record.
        adapter.record_placeholder_token().unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.request_tokens(), &[10, 11, 12, u32::MAX]);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);

        // Commit patches the sentinel in place; the cursor does not move.
        adapter.patch_last_recorded_token(42).unwrap();
        assert_eq!(adapter.request_tokens(), &[10, 11, 12, 42]);
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);

        // A terminal-step rollback drops a fresh placeholder wholesale —
        // the loop's ordering is commit-then-rollback: net zero.
        adapter.record_placeholder_token().unwrap();
        assert_eq!(adapter.current_token_count(), 5);
        adapter.patch_last_recorded_token(99).unwrap();
        adapter.rollback_last_tokens(1).unwrap();
        assert_eq!(adapter.request_tokens(), &[10, 11, 12, 42]);
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
        assert_eq!(adapter.block_table().unwrap().block_ids(), block_ids_before);

        // Patching with nothing recorded is an error, not a panic.
        adapter.reset_for_new_request(2).unwrap();
        assert!(adapter.patch_last_recorded_token(7).is_err());

        // A mispaired commit — patching on top of a REAL record — must
        // also error rather than clobber an id that feeds
        // `continue_turn`'s `starts_with` and prefix hashing.
        adapter.record_tokens(&[5, 6]).unwrap();
        assert!(adapter.patch_last_recorded_token(7).is_err());
        assert_eq!(adapter.request_tokens(), &[5, 6]);
    }

    #[test]
    fn sliding_adapter_reclaims_expired_blocks_but_keeps_absolute_positions() {
        let Some(mut adapter) = maybe_sliding_adapter(6, 4, 8, 64) else {
            return;
        };
        adapter.reset_for_new_request(7).unwrap();
        for chunk in 0..6u32 {
            let tokens = (chunk * 4..chunk * 4 + 4).collect::<Vec<_>>();
            adapter.record_tokens(&tokens).unwrap();
            adapter.prune_sliding_window_for(7).unwrap();
            assert!(
                adapter.num_allocated_blocks() <= 3,
                "two live window blocks plus at most one boundary block"
            );
        }
        let table = adapter.block_table_for(7).expect("request table");
        assert_eq!(table.num_tokens(), 24);
        assert_eq!(table.num_blocks(), 6, "logical block indices stay absolute");
        let null_id = adapter.null_block.as_ref().unwrap().block_id;
        assert!(
            table.blocks()[..4]
                .iter()
                .all(|block| block.block_id == null_id),
            "every block wholly left of the live window is a null placeholder"
        );
        assert!(
            table.blocks()[4..]
                .iter()
                .all(|block| block.block_id != null_id),
            "the live window must remain physically backed"
        );
    }

    #[test]
    fn sliding_adapter_isolates_rows_and_continues_one_live_owner() {
        let Some(mut adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        for seq_id in [11, 12] {
            adapter.reset_for_new_request(seq_id).unwrap();
            adapter
                .record_tokens_for(seq_id, &(0..12).collect::<Vec<_>>())
                .unwrap();
            adapter.prune_sliding_window_for(seq_id).unwrap();
            adapter.activate_request(seq_id).unwrap();
            adapter.finalize_turn_keep_live_no_prefix().unwrap();
        }
        adapter.release_request_for(11).unwrap();
        assert!(adapter.block_table_for(11).is_none());
        assert!(adapter.is_live_for_continue_for(12));
        let prompt = (0..14).collect::<Vec<_>>();
        adapter.activate_request(12).unwrap();
        let (boundary, allocated) = adapter.continue_turn(&prompt, 14).unwrap();
        assert_eq!(boundary, 12);
        assert_eq!(allocated, 0, "sliding continuation allocates lazily");
        adapter.record_tokens(&prompt[12..]).unwrap();
        adapter.prune_sliding_window_for(12).unwrap();
        assert_eq!(adapter.request_tokens(), prompt);
        assert!(adapter.num_allocated_blocks() <= 3);
    }

    /// A prune anchored at the committed frontier must never retire a block
    /// the pending speculative rows' rollback can return the window into.
    ///
    /// Geometry: window 8, block size 4, committed frontier 16. The verify
    /// pass records anchor + 4 drafts (cursor 21), the prune runs at
    /// committed 16 (cutoff 8 → blocks 0-1 retired), then 4 rejected drafts
    /// roll back (cursor 17). The live window [9, 17) covers table blocks
    /// 2-4; block 2 is the one a cursor-basis cutoff (21 − 8 = 13 → block 3
    /// floor) would have nulled while the rows were still uncommitted.
    ///
    /// `read_kv_range`'s liveness floor is cursor-derived and cannot see a
    /// null placeholder behind an in-window position, so the Ok alone does
    /// not prove physical backing — the block-id assertions do.
    #[cfg(target_os = "macos")]
    #[test]
    fn prune_committed_cutoff_never_nulls_rollback_range() {
        let Some(mut adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        adapter.reset_for_new_request(7).unwrap();
        adapter.record_tokens(&(0..16).collect::<Vec<_>>()).unwrap();

        adapter.reserve_rows_for(7, 5).unwrap();
        adapter
            .record_tokens_for(7, &(16..21).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(adapter.block_table_for(7).unwrap().num_tokens(), 21);

        let released = adapter.prune_sliding_window_for_committed(7, 16).unwrap();
        assert_eq!(
            released, 2,
            "blocks wholly out of the committed window must still be retired"
        );

        adapter.rollback_last_tokens_for(7, 4).unwrap();
        assert_eq!(adapter.block_table_for(7).unwrap().num_tokens(), 17);

        adapter
            .read_kv_range(0, 9, 8)
            .expect("post-rollback live window must be readable");

        let null_id = adapter
            .null_block
            .as_ref()
            .expect("sliding adapter reserves a null block")
            .block_id;
        let table = adapter.block_table_for(7).expect("request table");
        assert!(
            table.blocks()[..2].iter().all(|b| b.block_id == null_id),
            "positions wholly out of the committed window must be retired"
        );
        assert!(
            table.blocks()[2..5].iter().all(|b| b.block_id != null_id),
            "the post-rollback live window must remain physically backed"
        );
    }

    /// With `committed_len` equal to the write cursor the committed-basis
    /// prune must be indistinguishable from the cursor-basis prune — the
    /// autoregressive shape, where every recorded token is committed. Chunks
    /// of 3 keep the cutoff off block-alignment so any ±1 drift in the
    /// committed basis moves the retirement boundary.
    #[test]
    fn prune_committed_equals_cursor_prune_when_equal() {
        let Some(mut cursor_adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        let Some(mut committed_adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        cursor_adapter.reset_for_new_request(7).unwrap();
        committed_adapter.reset_for_new_request(7).unwrap();

        let null_pattern = |adapter: &PagedKVCacheAdapter| -> Vec<bool> {
            let null_id = adapter.null_block.as_ref().unwrap().block_id;
            adapter
                .block_table_for(7)
                .expect("request table")
                .blocks()
                .iter()
                .map(|b| b.block_id == null_id)
                .collect()
        };

        for chunk in 0..8u32 {
            let tokens = (chunk * 3..chunk * 3 + 3).collect::<Vec<_>>();
            cursor_adapter.record_tokens(&tokens).unwrap();
            committed_adapter.record_tokens(&tokens).unwrap();
            let cursor = committed_adapter.block_table_for(7).unwrap().num_tokens();

            let released_cursor = cursor_adapter.prune_sliding_window_for(7).unwrap();
            let released_committed = committed_adapter
                .prune_sliding_window_for_committed(7, cursor)
                .unwrap();

            assert_eq!(
                released_cursor, released_committed,
                "released counts diverged at cursor {cursor}"
            );
            assert_eq!(
                null_pattern(&cursor_adapter),
                null_pattern(&committed_adapter),
                "nulled-block sets diverged at cursor {cursor}"
            );
            assert_eq!(
                cursor_adapter.num_allocated_blocks(),
                committed_adapter.num_allocated_blocks(),
                "allocated block counts diverged at cursor {cursor}"
            );
        }

        let cursor = committed_adapter.block_table_for(7).unwrap().num_tokens();
        let err = committed_adapter
            .prune_sliding_window_for_committed(7, cursor + 1)
            .unwrap_err();
        assert!(
            err.contains("exceeds recorded token count"),
            "a committed frontier past the cursor must be rejected, got: {err}"
        );
    }

    #[test]
    fn cold_tier_defaults_none_and_holds_context_across_resets() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };
        assert!(
            adapter.cold_tier().is_none(),
            "cold tier must be off unless explicitly wired"
        );

        let root =
            std::env::temp_dir().join(format!("mlx-adapter-cold-tier-{}", std::process::id()));
        let manager = open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open");
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-test".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::new(manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let ctx = adapter.cold_tier().expect("context must be stored");
        assert_eq!(ctx.fingerprint, fingerprint);

        // Cross-request prefix reuse spans requests, so the context must
        // survive the per-request reset.
        adapter.reset_for_new_request(1).unwrap();
        assert!(adapter.cold_tier().is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A command reset (`release_request_and_purge_prefix_cache`) must arm a
    /// ONE-SHOT cold-restore suppressor so the immediate reset-then-rerun
    /// re-prefills the whole prompt cold instead of restoring the just-purged
    /// prefix from the SSD tier. The per-turn `release_request` must NOT arm
    /// it, and exactly the next lookup consumes it.
    #[test]
    fn cold_tier_command_reset_suppresses_next_restore_once() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };

        let root =
            std::env::temp_dir().join(format!("mlx-adapter-cold-suppress-{}", std::process::id()));
        let manager = open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open");
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-suppress".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::new(manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        // Per-turn release must NOT arm the suppressor.
        adapter.reset_for_new_request(1).unwrap();
        adapter.release_request().unwrap();
        assert!(
            !adapter.suppress_cold_restore_once,
            "per-turn release must not arm cold-restore suppression"
        );

        // A command reset arms it.
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(
            adapter.suppress_cold_restore_once,
            "command reset must arm the one-shot cold-restore suppressor"
        );

        // Starting the next request must NOT consume the arming — it has to
        // survive into that request's prefix lookup.
        adapter.reset_for_new_request(2).unwrap();
        assert!(
            adapter.suppress_cold_restore_once,
            "reset_for_new_request must preserve the armed suppressor until the lookup"
        );

        // The lookup consumes the flag and skips the cold-restore branch.
        adapter
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once,
            "the immediately-following lookup must consume the one-shot suppressor"
        );

        // A subsequent same-prompt turn restores normally: the flag stays clear.
        adapter.reset_for_new_request(3).unwrap();
        adapter
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once,
            "later turns must not re-arm suppression"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Publishing full blocks for cross-request reuse must also capture
    /// them into the SSD cold tier when one is wired, under the chained
    /// key contract shared with the hot cache (parent-linked, salt mixed
    /// into block 0 only). Re-registering the same chain must dedup via
    /// the manager's index probe instead of re-enqueueing identical bytes.
    #[test]
    fn register_full_blocks_captures_to_cold_tier_once() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping register_full_blocks_captures_to_cold_tier_once: Metal unavailable"
            );
            return;
        };

        let root =
            std::env::temp_dir().join(format!("mlx-adapter-cold-capture-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-test".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let tokens: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..4],
            &[],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[4..],
            &[],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];

        // The manager's writer thread persists asynchronously; poll for
        // both committed files instead of asserting immediately.
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "cold-tier files not committed within 2s: {paths:?}; stats: {:?}",
                manager.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key0), "index must publish block 0");
        assert!(manager.contains(&key1), "index must publish block 1");
        assert_eq!(manager.stats().enqueued, 2);

        // A follow-up request re-registering the identical chain must not
        // re-capture: the pre-enqueue `contains` probe sees both keys.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            manager.stats().enqueued,
            2,
            "identical chain must dedup via contains, not re-enqueue"
        );
        let persisted = std::fs::read_dir(&root)
            .expect("cold root must be listable")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .count();
        assert_eq!(persisted, 2, "exactly one file per full block");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The PER-BLOCK registration entry point must capture to the SSD cold
    /// tier exactly like the uniform one — the multimodal families
    /// (qwen3_5 / qwen3_5_moe / gemma4) only ever call this variant, so a
    /// missing hook here silently disables persistence for them.
    ///
    /// Also pins the BIT-EQUALITY contract: per-block capture with all-empty
    /// per-block keys produces byte-identical cold keys to uniform capture with
    /// an empty slice. The dedup assertion is the strong form of that — a
    /// re-register through the OTHER entry point, against the SAME manager,
    /// must find both keys already present and enqueue nothing.
    #[test]
    fn register_full_blocks_per_block_captures_to_cold_tier_once() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping register_full_blocks_per_block_captures_to_cold_tier_once: Metal unavailable"
            );
            return;
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-capture-per-block-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-per-block".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let tokens: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let per_block: Vec<Vec<u64>> = vec![Vec::new(), Vec::new()];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let registered = adapter
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        // Keys computed with the UNIFORM empty-slice contract: the per-block
        // path must land on exactly these.
        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..4],
            &[],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[4..],
            &[],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "per-block cold-tier files not committed within 2s: {paths:?}; stats: {:?}",
                manager.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key0), "index must publish block 0");
        assert!(manager.contains(&key1), "index must publish block 1");
        assert_eq!(manager.stats().enqueued, 2);

        // Re-register the identical chain through the per-block path: dedup.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap();
        assert_eq!(
            manager.stats().enqueued,
            2,
            "identical per-block chain must dedup via contains, not re-enqueue"
        );

        // Cross-path bit-equality: the UNIFORM entry point, same manager, same
        // tokens, empty uniform keys. If the two key derivations diverged at
        // all this would enqueue two more objects.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(2).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            manager.stats().enqueued,
            2,
            "uniform capture with an empty slice must produce byte-identical keys \
             to per-block capture with all-empty per-block keys"
        );
        let persisted = std::fs::read_dir(&root)
            .expect("cold root must be listable")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .count();
        assert_eq!(
            persisted, 2,
            "exactly one file per full block across both entry points"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Wire a fresh adapter to a cold tier whose writer queue is DELIBERATELY
    /// far shallower than the capture budget under test, so the only way to
    /// spend the budget is to wait for slots.
    ///
    /// Returns `None` when Metal is unavailable (the caller skips).
    fn cold_capture_fixture(
        tag: &str,
        blocks: u32,
        block_size: u32,
        queue_depth: usize,
    ) -> Option<(
        PagedKVCacheAdapter,
        Arc<mlx_paged_attn::ColdCacheManager>,
        std::path::PathBuf,
    )> {
        let allocator = new_allocator(blocks, block_size);
        let mut adapter = maybe_adapter(Arc::clone(&allocator), block_size)?;
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let manager = Arc::new(
            mlx_paged_attn::ColdCacheManager::open_at(root.clone(), 8 << 30, 0, queue_depth)
                .expect("temp-dir cold cache must open"),
        );
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                tag.as_bytes(),
                b"capture-budget".as_slice(),
            ]),
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        Some((adapter, manager, root))
    }

    #[test]
    fn recompute_preemption_publishes_hot_prefix_without_ssd_capture() {
        let Some((mut adapter, manager, root)) = cold_capture_fixture("preempt-hot-only", 8, 4, 4)
        else {
            eprintln!(
                "skipping recompute_preemption_publishes_hot_prefix_without_ssd_capture: Metal unavailable"
            );
            return;
        };
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        adapter.reset_for_new_request(17).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(
            adapter
                .register_full_blocks_for_reuse_for(17, &[], 0, false)
                .unwrap(),
            2
        );
        let capture = adapter.cold_capture();
        assert_eq!(capture.blocks, 0);
        assert_eq!(capture.enqueued, 0);
        assert_eq!(
            manager.stats().enqueued,
            0,
            "recompute must not enqueue SSD writes"
        );

        adapter.release_request_for(17).unwrap();
        adapter.reset_for_new_request(18).unwrap();
        let hit = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(hit.cached_token_count, tokens.len() as u32);
        assert_eq!(
            hit.blocks.len(),
            2,
            "released victim leaves a verified hot prefix"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    /// Fill the writer queue and PROVE it is full, by offering ballast blocks
    /// until one is refused.
    ///
    /// The ballast is deliberately huge (`mib` megabytes per object) so the
    /// commit the writer is parked in outlasts, by orders of magnitude, the one
    /// host blit between this function returning and the capture walk's first
    /// admission attempt. Without that margin the writer frees a slot in the
    /// gap and a non-waiting walk sails through, which is exactly how the first
    /// version of this fixture passed under the mutation it exists to catch.
    ///
    /// Returns how long the last, refused offer took — a non-blocking `enqueue`
    /// must not have waited, and the caller asserts that as a second check that
    /// the saturation is real rather than a fast writer being missed.
    fn saturate_cold_queue(
        manager: &mlx_paged_attn::ColdCacheManager,
        fingerprint: mlx_paged_attn::ColdCacheFingerprint,
        mib: usize,
    ) -> std::time::Duration {
        let bytes = mib * 1024 * 1024;
        for i in 0..64u32 {
            let tokens = vec![i; 4];
            let ballast = mlx_paged_attn::ColdCacheBlock {
                key: mlx_paged_attn::ColdCacheKey::chain(
                    mlx_paged_attn::ColdGroup::Kv,
                    fingerprint,
                    None,
                    &tokens,
                    &[],
                    u64::from(i) + 1,
                    0,
                ),
                fingerprint,
                tokens,
                layout: mlx_paged_attn::ColdCacheLayout {
                    block_size: 4,
                    num_layers: 1,
                    num_kv_heads: 1,
                    head_size: 1,
                    cache_dtype: "BFloat16".to_string(),
                    key_bytes_per_layer: bytes,
                    value_bytes_per_layer: bytes,
                },
                layers: vec![mlx_paged_attn::ColdLayerBlock {
                    keys: vec![0u8; bytes],
                    values: vec![0u8; bytes],
                }],
            };
            let started = Instant::now();
            if !manager.enqueue(ballast).expect("writer must be alive") {
                return started.elapsed();
            }
        }
        panic!("the bounded writer queue never refused a ballast block");
    }

    /// The per-turn capture depth must be the BUDGET, not the writer queue's
    /// depth.
    ///
    /// This is the whole bug. The walk used to stop at the first block the
    /// bounded queue refused, so a turn persisted `(Q + 1) / (1 - Tc/Tw)`
    /// blocks — an emergent number, ~12 in the field — and an 8 K-token prompt
    /// needed ~40 turns before a restore covered anything. Waiting a bounded
    /// time for a slot decouples the two.
    ///
    /// Vacuity is the real hazard here and the ballast is the answer to it. A
    /// shallow queue alone does NOT saturate: on this machine the tiny test
    /// blocks commit faster than they blit, so the queue stays empty, both
    /// admission policies behave identically, and the test passes under its own
    /// mutation. The walk therefore starts against a queue that has been
    /// PROVEN full, so its very first block can only land by waiting.
    #[test]
    fn capture_walk_persists_the_whole_budget_not_just_the_queue_depth() {
        const BLOCKS: u32 = 64;
        const BS: u32 = 4;
        let Some((mut adapter, manager, root)) =
            cold_capture_fixture("cold-budget-depth", BLOCKS, BS, 1)
        else {
            eprintln!(
                "skipping capture_walk_persists_the_whole_budget_not_just_the_queue_depth: Metal unavailable"
            );
            return;
        };
        adapter.set_cold_capture_budget(ColdCaptureBudget {
            max_blocks: BLOCKS as usize,
            max_walk: std::time::Duration::from_secs(60),
        });
        let fingerprint = adapter
            .cold_tier()
            .expect("fixture wires a cold tier")
            .fingerprint;
        let refusal = saturate_cold_queue(&manager, fingerprint, 96);
        assert!(
            refusal < std::time::Duration::from_millis(50),
            "the refused ballast proves saturation only if `enqueue` did not wait for it \
             ({refusal:?})"
        );
        let drops_before = manager.stats().queue_drops;

        let tokens: Vec<u32> = (0..BLOCKS * BS).collect();
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();

        let outcome = adapter.cold_capture();
        assert_eq!(
            outcome.blocks, BLOCKS as usize,
            "the chain must reach the whole budget, not the queue depth ({outcome:?})"
        );
        assert_eq!(
            outcome.enqueued, BLOCKS as usize,
            "every block of the budget must have been handed to the writer ({outcome:?})"
        );
        assert_eq!(
            outcome.stop,
            ColdCaptureStop::End,
            "the walk ran out of prompt before it ran out of budget ({outcome:?})"
        );
        assert_eq!(
            manager.stats().queue_drops - drops_before,
            0,
            "waiting for a slot must replace dropping, not supplement it"
        );

        assert!(
            manager.drain(std::time::Duration::from_secs(60)),
            "every accepted block must commit"
        );
        let persisted = std::fs::read_dir(&root)
            .expect("cold root must be listable")
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".safetensors")
            })
            .count();
        assert!(
            persisted >= BLOCKS as usize,
            "one committed object per budgeted block, plus the ballast (got {persisted})"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The budget must also STOP the walk, and must count only blocks this
    /// turn actually wrote — so a turn resumes the ratchet where the last one
    /// left off instead of re-spending its depth on the chain already on disk.
    ///
    /// Turn 1 covers exactly the budget; turn 2 walks the same 16 blocks for
    /// free through the `contains` probe and then spends its own 16 on the
    /// next stretch, reaching 32.
    #[test]
    fn capture_walk_stops_at_the_block_budget_and_resumes_next_turn() {
        const BLOCKS: u32 = 64;
        const BS: u32 = 4;
        const BUDGET: usize = 16;
        let Some((mut adapter, manager, root)) =
            cold_capture_fixture("cold-budget-stop", BLOCKS, BS, 1)
        else {
            eprintln!(
                "skipping capture_walk_stops_at_the_block_budget_and_resumes_next_turn: Metal unavailable"
            );
            return;
        };
        adapter.set_cold_capture_budget(ColdCaptureBudget {
            max_blocks: BUDGET,
            max_walk: std::time::Duration::from_secs(60),
        });

        let tokens: Vec<u32> = (0..BLOCKS * BS).collect();
        let turn = |adapter: &mut PagedKVCacheAdapter, id: u32| -> ColdCaptureOutcome {
            adapter.reset_for_new_request(id).unwrap();
            adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
            adapter.record_tokens(&tokens).unwrap();
            adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
            let outcome = adapter.cold_capture();
            adapter.release_request().unwrap();
            outcome
        };

        let first = turn(&mut adapter, 0);
        assert_eq!(
            (first.blocks, first.enqueued, first.stop),
            (BUDGET, BUDGET, ColdCaptureStop::Budget),
            "turn 1 must spend exactly its budget and stop there ({first:?})"
        );

        // The writer must have committed turn 1's chain, or turn 2's `contains`
        // probes miss and it re-captures the same blocks instead of advancing.
        assert!(
            manager.drain(std::time::Duration::from_secs(30)),
            "turn 1's chain must commit before turn 2 probes for it"
        );

        let second = turn(&mut adapter, 1);
        assert_eq!(
            (second.blocks, second.enqueued, second.stop),
            (BUDGET * 2, BUDGET, ColdCaptureStop::Budget),
            "turn 2 must skip turn 1's chain for free and spend its own budget on \
             the next stretch ({second:?})"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A per-block lookup must consume the one-shot cold-restore suppressor
    /// armed by `release_request_and_purge_prefix_cache`, exactly as the
    /// uniform lookup does. Without this, a suppression armed by a command
    /// reset survives the per-block lookup it was meant for and later lands on
    /// an unrelated uniform lookup, silently disabling that lookup's restore.
    #[test]
    fn cold_tier_per_block_lookup_consumes_suppression_once() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-suppress-per-block-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let manager = open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open");
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::new(manager),
            fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                b"qwen3-suppress-per-block".as_slice(),
            ]),
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let per_block: Vec<Vec<u64>> = vec![Vec::new(), Vec::new()];

        adapter.reset_for_new_request(1).unwrap();
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(
            adapter.suppress_cold_restore_once,
            "command reset must arm the one-shot cold-restore suppressor"
        );

        adapter.reset_for_new_request(2).unwrap();
        assert!(
            adapter.suppress_cold_restore_once,
            "reset_for_new_request must preserve the armed suppressor until the lookup"
        );
        adapter
            .find_cached_prefix_per_block(&[1, 2, 3, 4, 5, 6, 7, 8], &per_block, 0, false)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once,
            "the per-block lookup must consume the one-shot suppressor instead of \
             leaking it onto a later uniform lookup"
        );

        // The forced-miss `skip_lookup` path consumes it too — same contract
        // as the uniform entry point.
        adapter.release_request().unwrap();
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(adapter.suppress_cold_restore_once);
        adapter.reset_for_new_request(3).unwrap();
        adapter
            .find_cached_prefix_per_block(&[1, 2, 3, 4, 5, 6, 7, 8], &per_block, 0, true)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once,
            "skip_lookup must still consume the one-shot suppressor"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Full restart round-trip through the public adapter API: an adapter
    /// captures a two-block prefix to the SSD cold tier, then a FRESH
    /// allocator + pool + adapter (a new process, same fingerprint) resolves
    /// the identical prompt through `find_cached_prefix` alone. The restore
    /// hook must rebuild the whole prefix — `cached_token_count` covers every
    /// full block — and each restored physical block must be byte-identical
    /// to what the first adapter captured, on every layer. This exercises the
    /// A3 capture hook and the A4 restore loop end-to-end with real KV bytes.
    #[cfg(target_os = "macos")]
    #[test]
    fn find_cached_prefix_restores_persisted_prefix_on_fresh_adapter() {
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        // Real pools (not `new_for_test`) so KV bytes actually round-trip.
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping find_cached_prefix_restores_persisted_prefix_on_fresh_adapter: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let num_layers = pool_src.num_layers();
        let bytes_per_side = 64 * 8 * 2usize;
        // Distinct per (layer, block position, side) so a mixed-up block or
        // layer cannot pass by coincidence.
        let pattern = |layer: usize, pos: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + layer * 31 + pos * 97) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 2 + layer * 17 + pos * 53) % 251) as u8)
                .collect();
            (keys, values)
        };

        let tokens: [u32; 16] = [
            11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28,
        ];
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-restore".as_slice()]);
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-restore-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        // --- Capture side: adapter1 persists the prefix. ---
        let alloc_src = new_allocator(8, 8);
        let mut adapter_src = PagedKVCacheAdapter::new(alloc_src, Arc::clone(&pool_src), 8)
            .expect("capture adapter ctor");
        let manager_src =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter_src.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager_src),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        adapter_src.reset_for_new_request(0).unwrap();
        adapter_src.allocate_suffix_blocks(16).unwrap();
        adapter_src.record_tokens(&tokens).unwrap();
        let source_ids: Vec<u32> = adapter_src
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(source_ids.len(), 2, "two full blocks of size 8 = 16 tokens");
        for (pos, &block_id) in source_ids.iter().enumerate() {
            for layer in 0..num_layers {
                let (keys, values) = pattern(layer, pos);
                pool_src
                    .write_blocks_from_host(layer as u32, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let registered = adapter_src.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);

        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..8],
            &[],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[8..],
            &[],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "cold-tier files not committed within 5s: {paths:?}; stats: {:?}",
                manager_src.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // --- Restart: fresh allocator + pool + adapter, same fingerprint. ---
        drop(adapter_src);
        drop(manager_src);
        let pool_dst =
            Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
        let alloc_dst = new_allocator(8, 8);
        let mut adapter_dst = PagedKVCacheAdapter::new(alloc_dst, Arc::clone(&pool_dst), 8)
            .expect("restore adapter ctor");
        let manager_dst = Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache"));
        adapter_dst.set_cold_tier(ColdTierContext {
            manager: manager_dst,
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        adapter_dst.reset_for_new_request(0).unwrap();
        let prefix = adapter_dst
            .find_cached_prefix(&tokens, &[], 0, false)
            .unwrap();
        assert_eq!(
            prefix.cached_token_count, 16,
            "the whole two-block prefix must be restored from the cold tier"
        );
        assert_eq!(prefix.blocks.len(), 2);

        for (pos, block) in prefix.blocks.iter().enumerate() {
            for layer in 0..num_layers {
                let (rk, rv) = pool_dst
                    .read_blocks_to_host(layer as u32, &[block.block_id])
                    .unwrap();
                let (ek, ev) = pattern(layer, pos);
                assert_eq!(
                    rk, ek,
                    "restored keys mismatch (block {pos}, layer {layer})"
                );
                assert_eq!(
                    rv, ev,
                    "restored values mismatch (block {pos}, layer {layer})"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The PER-BLOCK restart round-trip. Same shape as
    /// `find_cached_prefix_restores_persisted_prefix_on_fresh_adapter` but
    /// driven entirely through the per-block entry points — the only ones
    /// qwen3_5 / qwen3_5_moe / gemma4 ever call — and with NON-EMPTY per-block
    /// keys so the test actually proves the keys are threaded into the cold
    /// chain rather than silently dropped.
    ///
    /// Three fresh "restarts" against the same on-disk chain assert:
    ///   1. matching per-block keys → the whole prefix restores, byte-identical;
    ///   2. different per-block keys → total miss (no cross-image reuse);
    ///   3. a per-block vec shorter than the full-block count → the walk caps
    ///      at the covered blocks, exactly like the hot allocator.
    #[cfg(target_os = "macos")]
    #[test]
    fn find_cached_prefix_per_block_restores_persisted_prefix_on_fresh_adapter() {
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping find_cached_prefix_per_block_restores_persisted_prefix_on_fresh_adapter: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let num_layers = pool_src.num_layers();
        let bytes_per_side = 64 * 8 * 2usize;
        let pattern = |layer: usize, pos: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + layer * 41 + pos * 89) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 3 + layer * 23 + pos * 61) % 251) as u8)
                .collect();
            (keys, values)
        };

        let tokens: [u32; 16] = [
            31, 32, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48,
        ];
        // Distinct per-block keys: this is the multimodal case the per-block
        // API exists for.
        let per_block: Vec<Vec<u64>> = vec![vec![0xA1A1_A1A1], vec![0xB2B2_B2B2]];
        let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"qwen3-restore-per-block".as_slice(),
        ]);
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-restore-per-block-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        // --- Capture side. ---
        let alloc_src = new_allocator(8, 8);
        let mut adapter_src = PagedKVCacheAdapter::new(alloc_src, Arc::clone(&pool_src), 8)
            .expect("capture adapter ctor");
        let manager_src =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter_src.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager_src),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        adapter_src.reset_for_new_request(0).unwrap();
        adapter_src.allocate_suffix_blocks(16).unwrap();
        adapter_src.record_tokens(&tokens).unwrap();
        let source_ids: Vec<u32> = adapter_src
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(source_ids.len(), 2, "two full blocks of size 8 = 16 tokens");
        for (pos, &block_id) in source_ids.iter().enumerate() {
            for layer in 0..num_layers {
                let (keys, values) = pattern(layer, pos);
                pool_src
                    .write_blocks_from_host(layer as u32, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let registered = adapter_src
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap();
        assert_eq!(registered, 2);

        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..8],
            &per_block[0],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[8..],
            &per_block[1],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "per-block cold-tier files not committed within 5s: {paths:?}; stats: {:?}",
                manager_src.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(adapter_src);
        drop(manager_src);

        // Builds a fresh allocator + pool + adapter over the same cold root —
        // one simulated process restart.
        let fresh = |keys: &[Vec<u64>]| -> (Arc<LayerKVPool>, CachedPrefix) {
            let pool =
                Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool), 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache")),
                fingerprint,
                backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
            });
            adapter.reset_for_new_request(0).unwrap();
            let prefix = adapter
                .find_cached_prefix_per_block(&tokens, keys, 0, false)
                .unwrap();
            (pool, prefix)
        };

        // 1. Matching keys → full restore, byte-identical on every layer.
        let (pool_dst, prefix) = fresh(&per_block);
        assert_eq!(
            prefix.cached_token_count, 16,
            "the whole two-block prefix must be restored through the per-block path"
        );
        assert_eq!(prefix.blocks.len(), 2);
        for (pos, block) in prefix.blocks.iter().enumerate() {
            for layer in 0..num_layers {
                let (rk, rv) = pool_dst
                    .read_blocks_to_host(layer as u32, &[block.block_id])
                    .unwrap();
                let (ek, ev) = pattern(layer, pos);
                assert_eq!(
                    rk, ek,
                    "restored keys mismatch (block {pos}, layer {layer})"
                );
                assert_eq!(
                    rv, ev,
                    "restored values mismatch (block {pos}, layer {layer})"
                );
            }
        }

        // 2. Different per-block keys must NOT reuse the persisted chain.
        let other: Vec<Vec<u64>> = vec![vec![0xDEAD_DEAD], vec![0xBEEF_BEEF]];
        let (_pool, miss) = fresh(&other);
        assert_eq!(
            miss.cached_token_count, 0,
            "per-block keys must be part of the cold key: different keys must miss"
        );

        // 3. A short per-block vec caps the walk at the covered blocks —
        //    the same break-at-first-missing-keys rule the hot allocator uses.
        let short: Vec<Vec<u64>> = vec![per_block[0].clone()];
        let (_pool, capped) = fresh(&short);
        assert_eq!(
            capped.cached_token_count, 8,
            "a per-block vec shorter than the full-block count must cap the restore \
             at the blocks it covers, never guess an identity for the rest"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Splash `QwenPrefixCache`: a qwen3_5 prefix the SSD tier backs needs its
    /// state object, so a KV chain on disk alone restores nothing — neither
    /// through the synchronous walk nor the async dense restore — and a
    /// cold-restored block with no state install leaves the prefix unprimed.
    /// The `KvOnly` control over the same chain restores all of it.
    /// Mutation SO1: `StateOnly` treated as `KvOnly` → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn qwen35_cold_walk_needs_a_state() {
        use crate::transformer::paged_kv_cache_adapter::ColdContextBacking;
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping qwen35_cold_walk_needs_a_state: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let tokens: Vec<u32> = (0..64u32).map(|i| 900 + i * 7).collect();
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components(
                [b"qwen35-state-only".as_slice()],
            );
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-state-only-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        let mut capture = PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool_src), 8)
            .expect("capture adapter ctor");
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        capture.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: ColdContextBacking::KvOnly,
        });
        capture.reset_for_new_request(0).unwrap();
        capture.allocate_suffix_blocks(64).unwrap();
        capture.record_tokens(&tokens).unwrap();
        assert_eq!(capture.register_full_blocks_for_reuse(&[], 0).unwrap(), 8);
        assert!(manager.drain(std::time::Duration::from_secs(10)));
        drop(capture);
        drop(manager);

        let fresh = |backing: ColdContextBacking| {
            let pool =
                Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
            let manager = Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache"));
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), pool, 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager,
                fingerprint,
                backing,
            });
            adapter
        };

        let mut control = fresh(ColdContextBacking::KvOnly);
        control.reset_for_new_request(0).unwrap();
        let prefix = control.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            prefix.cached_token_count, 64,
            "the KV-only control restores the chain"
        );
        drop(control);

        let mut state_only = fresh(ColdContextBacking::StateOnly);
        state_only.reset_for_new_request(0).unwrap();
        let prefix = state_only
            .find_cached_prefix(&tokens, &[], 0, false)
            .unwrap();
        assert_eq!(
            prefix.cached_token_count, 0,
            "a KV chain alone backs no qwen3_5 prefix"
        );
        assert!(prefix.blocks.is_empty());
        drop(state_only);

        let mut state_only = fresh(ColdContextBacking::StateOnly);
        match state_only
            .prepare_turn_with_async_restore(0, &tokens, 64, true, &[], 0, false, 63)
            .unwrap()
        {
            PagedTurnAdmission::Ready(plan) => assert_eq!(plan.cached_prefix_len, 0),
            PagedTurnAdmission::Waiting { .. } => {
                panic!("a state-backed tier starts no async dense restore")
            }
        }
        let context = state_only.cold_tier().expect("cold tier");
        assert!(
            crate::transformer::cold_tier::aux_prefix_state_missing(Some(context), 8, 1, None),
            "a cold-restored block with no state install leaves the prefix unprimed"
        );
        assert!(!crate::transformer::cold_tier::aux_prefix_state_missing(
            Some(context),
            0,
            0,
            None
        ));
        drop(state_only);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Eight 8-token blocks of a 64-token prompt on a cold tier, written by
    /// a `KvOnly` capture, and a builder of fresh `StateOnly` adapters over
    /// it (one process restart each).
    #[cfg(target_os = "macos")]
    struct StateChainFixture {
        root: std::path::PathBuf,
        tokens: Vec<u32>,
        fingerprint: mlx_paged_attn::ColdCacheFingerprint,
    }

    #[cfg(target_os = "macos")]
    impl StateChainFixture {
        fn make_config() -> PagedAttentionConfig {
            PagedAttentionConfig {
                block_size: 8,
                gpu_memory_mb: 256,
                head_size: 64,
                num_kv_heads: 1,
                num_layers: 2,
                max_seq_len: Some(64),
                max_batch_size: Some(1),
            }
        }

        fn new(name: &str) -> Option<Self> {
            use mlx_paged_attn::metal::MetalDtype;

            let pool = match LayerKVPool::new(Self::make_config(), 8, 8, MetalDtype::BFloat16) {
                Ok(pool) => Arc::new(pool),
                Err(e) if e.contains("No Metal device found") => return None,
                Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
            };
            let tokens: Vec<u32> = (0..64u32).map(|i| 300 + i * 11).collect();
            let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
                b"qwen35-chain-prefetch".as_slice(),
            ]);
            let root = std::env::temp_dir().join(format!(
                "mlx-adapter-{name}-{}-{}",
                std::process::id(),
                Instant::now().elapsed().as_nanos()
            ));
            let _ = std::fs::remove_dir_all(&root);
            let mut capture = PagedKVCacheAdapter::new(new_allocator(8, 8), pool, 8)
                .expect("capture adapter ctor");
            let manager =
                Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache opens"));
            capture.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint,
                backing: ColdContextBacking::KvOnly,
            });
            capture.reset_for_new_request(0).unwrap();
            capture.allocate_suffix_blocks(64).unwrap();
            capture.record_tokens(&tokens).unwrap();
            assert_eq!(capture.register_full_blocks_for_reuse(&[], 0).unwrap(), 8);
            assert!(manager.drain(std::time::Duration::from_secs(10)));
            Some(Self {
                root,
                tokens,
                fingerprint,
            })
        }

        fn key(&self, index: usize) -> mlx_paged_attn::ColdCacheKey {
            let mut parent = None;
            let mut key = None;
            for block in 0..=index {
                let next = mlx_paged_attn::ColdCacheKey::chain(
                    mlx_paged_attn::ColdGroup::Kv,
                    self.fingerprint,
                    parent,
                    &self.tokens[block * 8..(block + 1) * 8],
                    &[],
                    0,
                    block,
                );
                parent = Some(next);
                key = Some(next);
            }
            key.expect("index 0 or more")
        }

        /// A `StateOnly` adapter on a fresh pool whose first `hot_blocks`
        /// blocks are hot (cache-only), as a warm-up would leave them.
        fn adapter(&self) -> (PagedKVCacheAdapter, Arc<mlx_paged_attn::ColdCacheManager>) {
            use mlx_paged_attn::metal::MetalDtype;

            let pool = Arc::new(
                LayerKVPool::new(Self::make_config(), 8, 8, MetalDtype::BFloat16).unwrap(),
            );
            let manager =
                Arc::new(open_test_cold_cache(self.root.clone()).expect("reopen cold cache"));
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), pool, 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint: self.fingerprint,
                backing: ColdContextBacking::StateOnly,
            });
            adapter.reset_for_new_request(9).unwrap();
            adapter.allocate_suffix_blocks(16).unwrap();
            adapter.record_tokens(&self.tokens[..16]).unwrap();
            assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 2);
            adapter.release_request().unwrap();
            (adapter, manager)
        }

        fn hot_tokens(&self, adapter: &PagedKVCacheAdapter) -> usize {
            let mut allocator = adapter.allocator_guard();
            let (blocks, cached) = allocator.find_longest_cache_hit(&self.tokens[..63], 8, &[], 0);
            for block in blocks {
                allocator.free(block);
            }
            cached
        }
    }

    #[cfg(target_os = "macos")]
    impl Drop for StateChainFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// A state chain read beside other turns publishes nothing while it
    /// is open: a lookup of the same tokens hits only the hot base, however
    /// many chunks are uploaded. After the commit the whole chain is hot, and
    /// the landing's armed lookup takes it with no walk and reports it as a
    /// disk state's restore.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_prefetch_publishes_nothing_until_it_lands() {
        let Some(fixture) = StateChainFixture::new("prefetch-publish") else {
            return;
        };
        let (mut adapter, manager) = fixture.adapter();
        assert_eq!(
            fixture.hot_tokens(&adapter),
            16,
            "the hot base is two blocks"
        );
        mlx_paged_attn::set_restore_chunk_bytes_for_test(Some(1));
        let prefetch = adapter.begin_chain_prefetch(
            &fixture.tokens,
            63,
            56,
            PrefixKeys::Uniform(&[]),
            0,
            None,
        );
        mlx_paged_attn::set_restore_chunk_bytes_for_test(None);
        let mut prefetch = prefetch
            .started()
            .expect("the state's chain is on the tier");
        assert_eq!(prefetch.reserved_blocks(), 5, "blocks 2..7 are reserved");
        assert_eq!(adapter.allocator_guard().num_free_blocks(), 1);
        let hits_before = manager.stats().hits;
        let mut pending_polls = 0;
        let landed = loop {
            match adapter.poll_chain_prefetch(&mut prefetch, &mut RestoreUploadBudget::chunks(1)) {
                ChainPrefetchPoll::Pending => {
                    if prefetch.stats().uploaded_blocks > 0 {
                        pending_polls += 1;
                    }
                    assert_eq!(
                        fixture.hot_tokens(&adapter),
                        16,
                        "an open prefetch publishes no block ({} uploaded)",
                        prefetch.stats().uploaded_blocks
                    );
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                other => break other,
            }
        };
        assert!(
            pending_polls >= 4,
            "a cap of one chunk landed five chunks in steps"
        );
        assert!(
            matches!(landed, ChainPrefetchPoll::Landed { blocks: 5, .. }),
            "{landed:?}"
        );
        assert_eq!(manager.stats().hits - hits_before, 5);
        assert_eq!(prefetch.restored_blocks(), 5);
        assert_eq!(
            fixture.hot_tokens(&adapter),
            56,
            "the commit publishes the chain"
        );

        adapter.reset_for_new_request(0).unwrap();
        adapter.arm_state_restore(56);
        adapter.arm_landed_chain(&prefetch);
        let hits_landed = manager.stats().hits;
        let prefix = adapter
            .find_cached_prefix(&fixture.tokens, &[], 0, false)
            .unwrap();
        assert_eq!(prefix.cached_token_count, 56);
        assert!(
            adapter.state_restored(),
            "the landed chain is a disk state's restore"
        );
        assert!(
            adapter.aux_prefix_unbacked,
            "its GDN half is owed, as after the walk"
        );
        assert_eq!(
            manager.stats().hits,
            hits_landed,
            "the landing walks nothing"
        );
        drop(prefetch);
        adapter.release_request().unwrap();
        assert_eq!(fixture.hot_tokens(&adapter), 56);
    }

    /// A prefetch holds its state's object on the tier while it lives and
    /// lets go of it when it drops.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_prefetch_holds_its_state_object() {
        let Some(fixture) = StateChainFixture::new("prefetch-state-hold") else {
            return;
        };
        let (mut adapter, manager) = fixture.adapter();
        let state = fixture.key(7);
        let prefetch = adapter
            .begin_chain_prefetch(
                &fixture.tokens,
                63,
                56,
                PrefixKeys::Uniform(&[]),
                0,
                Some(state),
            )
            .started()
            .expect("the chain is on the tier");
        assert!(
            manager.is_held_for_test(&state),
            "the state's object is held while the prefetch lives"
        );
        drop(prefetch);
        assert!(!manager.is_held_for_test(&state), "and let go with it");
    }

    /// A state shallower than the tier's chain brings back only the blocks
    /// below it: blocks 5 and 6 stay on the tier, unreserved and
    /// unpublished.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_prefetch_stops_at_the_state_depth() {
        let Some(fixture) = StateChainFixture::new("prefetch-depth") else {
            return;
        };
        let (mut adapter, _manager) = fixture.adapter();
        let mut prefetch = adapter
            .begin_chain_prefetch(&fixture.tokens, 63, 40, PrefixKeys::Uniform(&[]), 0, None)
            .started()
            .expect("the chain is on the tier");
        assert_eq!(prefetch.reserved_blocks(), 3, "blocks 2..4 are reserved");
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while !matches!(
            adapter.poll_chain_prefetch(&mut prefetch, &mut RestoreUploadBudget::per_pass()),
            ChainPrefetchPoll::Landed { .. }
        ) {
            assert!(Instant::now() < deadline, "the prefetch lands");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(prefetch.restored_blocks(), 3);
        assert_eq!(
            fixture.hot_tokens(&adapter),
            40,
            "nothing past the state is published"
        );
        drop(prefetch);
    }

    /// A state whose chain misses one block on the tier starts no
    /// prefetch and leaves the pool as it was.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_with_a_missing_block_starts_no_prefetch() {
        let Some(fixture) = StateChainFixture::new("prefetch-missing") else {
            return;
        };
        let missing = fixture.key(4);
        let (mut adapter, manager) = fixture.adapter();
        assert!(manager.remove(&missing), "block 4 leaves the tier");
        let free_before = adapter.allocator_guard().num_free_blocks();
        let prefetch = adapter.begin_chain_prefetch(
            &fixture.tokens,
            63,
            56,
            PrefixKeys::Uniform(&[]),
            0,
            None,
        );
        assert!(
            matches!(prefetch, ChainPrefetchStart::Unavailable),
            "a chain with a hole starts no read"
        );
        assert_eq!(adapter.allocator_guard().num_free_blocks(), free_before);
        assert_eq!(fixture.hot_tokens(&adapter), 16);
        let mut allocator = adapter.allocator_guard();
        let (hot, _) = allocator.find_longest_cache_hit(&fixture.tokens[..63], 8, &[], 0);
        assert!(
            hot.iter().all(|block| block.get_ref_count() == 2),
            "no pin is left: only the cache and this lookup hold the hot base"
        );
        for block in hot {
            allocator.free(block);
        }
    }

    /// Dropping a prefetch gives back every reserved block and every pin,
    /// before it lands and after.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_dropped_prefetch_frees_its_blocks_and_pins() {
        let Some(fixture) = StateChainFixture::new("prefetch-drop") else {
            return;
        };
        for land in [false, true] {
            let (mut adapter, _manager) = fixture.adapter();
            let free_before = adapter.allocator_guard().num_free_blocks();
            let takeable_before = adapter.allocator_guard().free_or_evictable_blocks();
            let mut prefetch = adapter
                .begin_chain_prefetch(&fixture.tokens, 63, 56, PrefixKeys::Uniform(&[]), 0, None)
                .started()
                .expect("the chain is on the tier");
            let pins: Vec<Arc<PhysicalBlock>> = prefetch.hot.iter().map(Arc::clone).collect();
            assert!(pins.iter().all(|block| block.get_ref_count() == 2));
            if land {
                let deadline = Instant::now() + std::time::Duration::from_secs(10);
                while !matches!(
                    adapter
                        .poll_chain_prefetch(&mut prefetch, &mut RestoreUploadBudget::per_pass()),
                    ChainPrefetchPoll::Landed { .. }
                ) {
                    assert!(Instant::now() < deadline, "the prefetch lands");
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
            drop(prefetch);
            assert!(
                pins.iter().all(|block| block.get_ref_count() == 1),
                "land={land}: the hot base is cache-only again"
            );
            let allocator = adapter.allocator_guard();
            if land {
                assert_eq!(
                    allocator.free_or_evictable_blocks(),
                    takeable_before,
                    "the landed chain stays cached, held by nobody"
                );
            } else {
                assert_eq!(
                    allocator.num_free_blocks(),
                    free_before,
                    "reserved blocks are free"
                );
            }
        }
    }

    /// Geometry of the auxiliary state the reconcile-down test persists.
    /// Deliberately tiny — what is under test is the boundary arithmetic and
    /// the gate, not the payload.
    #[cfg(target_os = "macos")]
    fn reconcile_sidecar_layout(boundary_tokens: u32) -> mlx_paged_attn::ColdSidecarLayout {
        mlx_paged_attn::ColdSidecarLayout {
            group: mlx_paged_attn::ColdGroup::ConvState,
            boundary_tokens,
            num_layers: 2,
            tensors_per_layer: 2,
            dtype: "BFloat16".to_string(),
            dims: vec![4, 8],
            bytes_per_tensor: 6,
        }
    }

    /// THE fail-closed gate. A family whose per-token state is not entirely
    /// inside the paged pool may only resume from a boundary whose auxiliary
    /// state is on disk AND validates; vLLM's rule is that each cache group may
    /// only REDUCE the candidate length
    /// (`vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/kv_cache_coordinator.py`):
    /// "No external tokens back the deeper local hit, so its resume boundary
    /// would have no valid Mamba state. Reconcile to the boundary every group
    /// agrees on."
    ///
    /// Eight full blocks are persisted once, then read back three ways:
    ///
    ///   1. CONTROL — `ColdContextBacking::KvOnly` (dense `qwen3` today) restores all
    ///      eight, byte-identical, under golden cold keys. This path must not
    ///      move at all.
    ///   2. A policy whose state is NOWHERE on disk restores ZERO blocks even
    ///      though all eight KV blocks are present and indexed — and does so
    ///      before a single block is blitted or published (`hits == 0`).
    ///   3. A policy whose state backs only the 32-token boundary truncates the
    ///      eight-block chain to exactly four blocks and hands that state back.
    ///
    /// Both restore entry points are exercised for 2 and 3: the uniform one and
    /// the per-block one that `qwen3_5` / `qwen3_5_moe` / `gemma4` use
    /// exclusively.
    #[cfg(target_os = "macos")]
    #[test]
    fn cold_restore_reconciles_down_to_a_sidecar_backed_boundary() {
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping cold_restore_reconciles_down_to_a_sidecar_backed_boundary: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let num_layers = pool_src.num_layers();
        let bytes_per_side = 64 * 8 * 2usize;
        let pattern = |layer: usize, pos: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + layer * 13 + pos * 71) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 5 + layer * 29 + pos * 43) % 251) as u8)
                .collect();
            (keys, values)
        };

        // Eight full blocks of eight tokens.
        let tokens: Vec<u32> = (0..64u32).map(|i| 700 + i * 3).collect();
        let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"qwen3-reconcile-down".as_slice(),
        ]);
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-reconcile-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        // The chain the walk recomputes, in any group.
        let chain_keys = |group: mlx_paged_attn::ColdGroup| -> Vec<mlx_paged_attn::ColdCacheKey> {
            let mut parent = None;
            (0..8)
                .map(|i| {
                    let key = mlx_paged_attn::ColdCacheKey::chain(
                        group,
                        fingerprint,
                        parent,
                        &tokens[i * 8..(i + 1) * 8],
                        &[],
                        0,
                        i,
                    );
                    parent = Some(key);
                    key
                })
                .collect()
        };

        // --- Capture side: persist all eight blocks. ---
        let mut adapter_src =
            PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool_src), 8)
                .expect("capture adapter ctor");
        let manager_src =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter_src.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager_src),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        adapter_src.reset_for_new_request(0).unwrap();
        adapter_src.allocate_suffix_blocks(64).unwrap();
        adapter_src.record_tokens(&tokens).unwrap();
        let source_ids: Vec<u32> = adapter_src
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            source_ids.len(),
            8,
            "eight full blocks of size 8 = 64 tokens"
        );
        for (pos, &block_id) in source_ids.iter().enumerate() {
            for layer in 0..num_layers {
                let (keys, values) = pattern(layer, pos);
                pool_src
                    .write_blocks_from_host(layer as u32, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        assert_eq!(
            adapter_src.register_full_blocks_for_reuse(&[], 0).unwrap(),
            8
        );
        assert!(
            manager_src.drain(std::time::Duration::from_secs(10)),
            "every captured block must be durable before the restore side opens"
        );

        let kv_keys = chain_keys(mlx_paged_attn::ColdGroup::Kv);
        for (i, key) in kv_keys.iter().enumerate() {
            assert!(manager_src.contains(key), "block {i} must be indexed");
        }
        // Golden: the KV chain derivation is frozen. A change here means every
        // cache on disk anywhere silently stopped matching.
        assert_eq!(
            kv_keys[0].to_hex(),
            "9c0f9450e1009988c9d57755602a22748e3dac5db7e699ace16d771485ef31e2",
            "golden cold key for block 0"
        );
        assert_eq!(
            kv_keys[7].to_hex(),
            "328dd15556c4bfb1769c44531356803bfdad94bf2b0d121ce8ebf9aabc809802",
            "golden cold key for block 7"
        );
        drop(adapter_src);
        drop(manager_src);

        // One simulated process restart: fresh pool, allocator, adapter and
        // manager over the same cold root.
        let fresh = |policy: Option<mlx_paged_attn::ColdSidecarPolicy>, per_block: bool| {
            let pool =
                Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
            let manager = Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache"));
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool), 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint,
                backing: policy.map_or(
                    crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
                    crate::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar,
                ),
            });
            adapter.reset_for_new_request(0).unwrap();
            let prefix = if per_block {
                let per_block_keys: Vec<Vec<u64>> = vec![Vec::new(); 8];
                adapter
                    .find_cached_prefix_per_block(&tokens, &per_block_keys, 0, false)
                    .unwrap()
            } else {
                adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap()
            };
            (pool, manager, adapter, prefix)
        };

        // 1. CONTROL: no policy, so the walk is the pre-sidecar walk verbatim.
        {
            let (pool_dst, manager, mut adapter, prefix) = fresh(None, false);
            assert_eq!(
                prefix.cached_token_count, 64,
                "a family with no auxiliary state must restore the whole chain"
            );
            assert_eq!(prefix.blocks.len(), 8);
            for (pos, block) in prefix.blocks.iter().enumerate() {
                for layer in 0..num_layers {
                    let (rk, rv) = pool_dst
                        .read_blocks_to_host(layer as u32, &[block.block_id])
                        .unwrap();
                    let (ek, ev) = pattern(layer, pos);
                    assert_eq!(
                        rk, ek,
                        "restored keys mismatch (block {pos}, layer {layer})"
                    );
                    assert_eq!(
                        rv, ev,
                        "restored values mismatch (block {pos}, layer {layer})"
                    );
                }
            }
            let stats = manager.stats();
            assert_eq!(stats.hits, 8);
            // The control must not move the new counter either. A decline
            // recorded on a walk that served every block would be non-zero on
            // every healthy dense turn, which is how a diagnostic counter
            // becomes noise nobody reads.
            assert_eq!(
                stats.restore_declines, 0,
                "a walk that restored the whole chain declined nothing"
            );
            assert!(
                adapter.take_restored_sidecar().is_none(),
                "a family with no policy must never be handed auxiliary state"
            );
        }

        // The policy is a geometry TEMPLATE: the boundary passed here is
        // dropped, and each candidate boundary is stamped in during the walk.
        let policy = mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
            .expect("policy geometry must validate");

        // 2. A required state that is nowhere on disk restores NOTHING, through
        //    either entry point, without touching a single KV block.
        for per_block in [true, false] {
            let (_pool, manager, mut adapter, prefix) = fresh(Some(policy.clone()), per_block);
            assert_eq!(
                prefix.cached_token_count, 0,
                "eight KV blocks are on disk, but no boundary is backed \
                 (per_block={per_block}): the prefix must be recomputed, not guessed"
            );
            assert!(prefix.blocks.is_empty());
            assert!(adapter.take_restored_sidecar().is_none());
            let stats = manager.stats();
            assert_eq!(
                stats.hits, 0,
                "the gate must fire BEFORE any block is blitted or published \
                 (per_block={per_block})"
            );
            // THE silent zero. `hits` and `misses` are both 0 here — the walk
            // reached its verdict from index probes that are side-effect free
            // by contract — so without `restore_declines` this refusal is
            // reported as an empty row, identical to a turn that never
            // consulted the tier. Asserted together, because the pair is the
            // observation: a refusal that costs no lookup and still shows up.
            assert_eq!(
                stats.misses, 0,
                "no block was looked up, so nothing may be counted as a miss \
                 (per_block={per_block})"
            );
            assert_eq!(
                stats.restore_declines, 1,
                "a restore refused over an on-disk chain must be counted, or \
                 `0 hits / 0 misses` reads as 'nothing ran' (per_block={per_block})"
            );
        }

        // Persist auxiliary state for the 32-token boundary only — block index
        // 3 of the chain, keyed in the sidecar's own group.
        let sidecar_keys = chain_keys(mlx_paged_attn::ColdGroup::ConvState);
        let layout = reconcile_sidecar_layout(32);
        let tensor_count = layout.tensor_count().unwrap();
        let state = mlx_paged_attn::ColdSidecar {
            key: sidecar_keys[3],
            fingerprint,
            layout,
            tensors: (0..tensor_count)
                .map(|i| (0..6u8).map(|b| i as u8 * 16 + b).collect())
                .collect(),
        };
        {
            let writer =
                open_test_cold_cache(root.clone()).expect("reopen cold cache to write state");
            assert!(writer.enqueue_sidecar(state.clone()).unwrap());
            assert!(writer.drain(std::time::Duration::from_secs(10)));
        }

        // 3. Reconcile DOWN: the KV chain reaches 64 tokens, the state reaches
        //    32, so the reused prefix is 32.
        for per_block in [true, false] {
            let (pool_dst, manager, mut adapter, prefix) = fresh(Some(policy.clone()), per_block);
            assert_eq!(
                prefix.cached_token_count, 32,
                "the prefix must reconcile down to the deepest backed boundary \
                 (per_block={per_block})"
            );
            assert_eq!(
                prefix.blocks.len(),
                4,
                "the returned block list must match the reconciled boundary"
            );
            for (pos, block) in prefix.blocks.iter().enumerate() {
                for layer in 0..num_layers {
                    let (rk, rv) = pool_dst
                        .read_blocks_to_host(layer as u32, &[block.block_id])
                        .unwrap();
                    let (ek, ev) = pattern(layer, pos);
                    assert_eq!(
                        rk, ek,
                        "restored keys mismatch (block {pos}, layer {layer})"
                    );
                    assert_eq!(
                        rv, ev,
                        "restored values mismatch (block {pos}, layer {layer})"
                    );
                }
            }
            let restored = adapter
                .take_restored_sidecar()
                .expect("the state backing the reconciled boundary must be handed back");
            assert_eq!(restored, state, "the exact persisted state, byte for byte");
            assert_eq!(
                restored.layout.boundary_tokens, prefix.cached_token_count,
                "the state's boundary must equal the reused prefix exactly"
            );
            let stats = manager.stats();
            assert_eq!(
                stats.hits, 4,
                "only the backed blocks may be blitted and published \
                 (per_block={per_block})"
            );
            // The negative control the decline counter needs: reconciling DOWN
            // to a shorter backed boundary is reuse working as designed, not a
            // refusal. A counter that also fired here would be non-zero on
            // every healthy hybrid turn and worth nothing.
            assert_eq!(
                stats.restore_declines, 0,
                "a restore that served a reconciled prefix is not a decline \
                 (per_block={per_block})"
            );
            assert!(
                adapter.take_restored_sidecar().is_none(),
                "taking the state must leave none behind"
            );
        }

        // 4. A restore that comes up SHORT of the backed boundary must not keep
        //    the part it got: corrupt block 2 so the chain stops at 16 tokens
        //    while the only state on disk is for 32. Nothing shorter is backed,
        //    so the whole extension is released rather than returned with state
        //    that describes a prefix we do not have.
        std::fs::write(
            root.join(format!("{}.safetensors", kv_keys[2].to_hex())),
            b"not a safetensors object",
        )
        .expect("corrupting a persisted block must succeed");
        {
            let (_pool, manager, mut adapter, prefix) = fresh(Some(policy.clone()), true);
            assert_eq!(
                prefix.cached_token_count, 0,
                "a restore that cannot reach the backed boundary must reuse nothing"
            );
            assert!(prefix.blocks.is_empty());
            assert!(
                adapter.take_restored_sidecar().is_none(),
                "state for a boundary the restore never reached must be dropped"
            );
            let stats = manager.stats();
            assert_eq!(
                stats.corruptions, 1,
                "the malformed block must be counted, not panicked on"
            );
            assert_eq!(
                stats.hits, 2,
                "the two blocks before the corrupt one were published, then released"
            );
            // The most misleading shape of all, and the reason the counter is
            // recorded in phase 4 too: this turn has `hits 2` and non-zero
            // `bytes_restored`, so the tier looks like it reused a prefix —
            // while `cached_token_count` is 0 and every restored block was
            // handed straight back to the allocator.
            assert_eq!(
                stats.restore_declines, 1,
                "a restore whose whole extension was released reused nothing \
                 and must be counted as a decline"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Salt remains legal with a sidecar policy: hybrid families derive their
    /// auxiliary key from the same turn salt as the K/V capture. The adapter
    /// must not reject the K/V half after a successful model turn.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_nonzero_salt_is_accepted_while_a_sidecar_policy_is_installed() {
        let tokens: Vec<u32> = (0..32u32).map(|i| 7_100 + i).collect();
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-salt-guard-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"salt-guard".as_slice()]);
        let allocator = new_allocator(16, 8);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 8) else {
            return;
        };
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let per_block: Vec<Vec<u64>> = vec![Vec::new(); 4];

        // No policy: a salt is none of the cold tier's business.
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert!(
            adapter
                .register_full_blocks_for_reuse_per_block(&per_block, 42)
                .is_ok(),
            "a family with no auxiliary chain may salt however it likes"
        );
        adapter.release_request().unwrap();

        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar(
                mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
                    .expect("policy geometry must validate"),
            ),
        });
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert!(
            adapter
                .register_full_blocks_for_reuse_per_block(&per_block, 42)
                .is_ok(),
            "hybrid K/V publication must accept the salt its sidecar capture also uses"
        );
        adapter.release_request().unwrap();
        drop(adapter);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// THE hot-hit half of the fail-closed gate, and the prerequisite for
    /// allowlisting any hybrid family.
    ///
    /// `ColdTierWalk::restore_extend` reconciles the SSD tier down to a
    /// sidecar-backed boundary, but it only ever runs on what the in-process
    /// prefix cache did NOT already serve — `find_longest_cache_hit*` runs
    /// first and its result is the walk's floor. Blocks whose auxiliary state
    /// was never persisted therefore stay servable as a pure HOT hit: an
    /// ordinary end-of-turn `register_full_blocks_for_reuse` publishes them,
    /// and phase 4's `free` on a reconciled-away tail only decrefs a restored
    /// block to a surviving cache-only entry. So the boundary the reconcile
    /// refused comes straight back through the hot path with no state attached.
    ///
    /// This pins both halves of the fix:
    ///   * a hot hit for a family WITH a `ColdSidecarPolicy` is refused — for
    ///     recording, for registering and for finalizing — until the family
    ///     confirms it holds the out-of-pool state for exactly that prefix, and
    ///     a confirmation for a DIFFERENT boundary is refused too;
    ///   * the `ColdContextBacking::KvOnly` control (dense `qwen3`) is untouched: it
    ///     is never latched and the confirmation is inert at any value.
    #[cfg(target_os = "macos")]
    #[test]
    fn hot_prefix_hit_is_refused_until_the_family_confirms_its_auxiliary_state() {
        let tokens: Vec<u32> = (0..32u32).map(|i| 4_000 + i).collect();
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-hot-hit-gate-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"hot-hit-gate".as_slice()]);

        // One shared allocator holds the hot prefix cache, so the later
        // requests see the first request's registered blocks.
        let allocator = new_allocator(16, 8);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 8) else {
            return;
        };

        // Turn 1 publishes four full blocks into the HOT prefix cache with no
        // cold tier attached, so nothing about the auxiliary half exists
        // anywhere — exactly what a never-captured (or reconciled-away)
        // boundary leaves behind.
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 4);
        adapter.release_request().unwrap();

        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let policy = mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
            .expect("policy geometry must validate");

        // --- CONTROL: `ColdContextBacking::KvOnly`. Must not move at all. ---
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        adapter.reset_for_new_request(1).unwrap();
        let control = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(control.cached_token_count, 32, "the hot hit must stand");
        assert!(
            !adapter.aux_prefix_unbacked(),
            "a family whose every piece of state is inside the paged pool must never be latched"
        );
        adapter.allocate_suffix_blocks(33).unwrap();
        adapter
            .record_tokens(&[9_001])
            .expect("policy-None families build on a hot hit exactly as before");
        // The acknowledgement is inert for them, at any value.
        adapter.confirm_aux_prefix_primed(7).unwrap();
        adapter.release_request().unwrap();

        // --- GATED: same allocator, same hot hit, but the family's state
        //     lives outside the pool. ---
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar(
                policy,
            ),
        });
        adapter.reset_for_new_request(2).unwrap();
        let gated = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            gated.cached_token_count, 32,
            "the K/V half is genuinely cached; the gate is about the other half"
        );
        assert!(
            adapter.aux_prefix_unbacked(),
            "a hot hit with no state behind it must latch the obligation"
        );
        assert_eq!(
            manager.stats().hits,
            0,
            "a full hot hit never reaches the SSD tier, which is precisely why \
             the reconcile-down gate cannot see it"
        );
        adapter.allocate_suffix_blocks(33).unwrap();

        // Every way of building on — or republishing — the prefix is refused.
        for err in [
            adapter.record_tokens(&[9_002]).unwrap_err(),
            adapter.register_full_blocks_for_reuse(&[], 0).unwrap_err(),
            adapter.finalize_turn_keep_live(&[], 0).unwrap_err(),
        ] {
            assert!(
                err.contains("confirm_aux_prefix_primed"),
                "the refusal must name the obligation, got: {err}"
            );
        }
        assert_eq!(
            adapter.current_token_count(),
            32,
            "a refused record_tokens must not advance the cursor"
        );

        // A confirmation for the WRONG boundary is refused and leaves the latch
        // set — priming 16 tokens of state under a 32-token resume point is the
        // corruption this gate exists to stop.
        let mismatch = adapter.confirm_aux_prefix_primed(16).unwrap_err();
        assert!(
            mismatch.contains("16") && mismatch.contains("32"),
            "the mismatch must report both boundaries, got: {mismatch}"
        );
        assert!(adapter.aux_prefix_unbacked());
        assert!(adapter.record_tokens(&[9_003]).is_err());

        // The family primes the out-of-pool half for exactly the reused prefix;
        // the turn proceeds normally from there.
        adapter.confirm_aux_prefix_primed(32).unwrap();
        assert!(!adapter.aux_prefix_unbacked());
        adapter.record_tokens(&[9_004]).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();
        adapter.release_request().unwrap();

        // A turn that reuses NO prefix has nothing to prime, policy or not.
        let other: Vec<u32> = (0..32u32).map(|i| 8_800 + i).collect();
        adapter.reset_for_new_request(3).unwrap();
        let fresh = adapter.find_cached_prefix(&other, &[], 0, false).unwrap();
        assert_eq!(fresh.cached_token_count, 0);
        assert!(
            !adapter.aux_prefix_unbacked(),
            "no reused prefix means no obligation"
        );
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&other).unwrap();
        adapter.release_request().unwrap();

        drop(adapter);
        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The per-block entry point — the one `qwen3_5` / `qwen3_5_moe` /
    /// `gemma4` use exclusively — must latch the same obligation, and
    /// `release_request` / `reset_for_new_request` must clear it so a refused
    /// turn does not poison the adapter.
    #[cfg(target_os = "macos")]
    #[test]
    fn per_block_hot_prefix_hit_latches_and_the_latch_is_request_scoped() {
        let tokens: Vec<u32> = (0..32u32).map(|i| 5_500 + i).collect();
        let per_block: Vec<Vec<u64>> = vec![Vec::new(); 4];
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-hot-hit-gate-pb-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"hot-hit-gate-pb".as_slice()]);

        let Some(mut adapter) = maybe_adapter(new_allocator(16, 8), 8) else {
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(
            adapter
                .register_full_blocks_for_reuse_per_block(&per_block, 0)
                .unwrap(),
            4
        );
        adapter.release_request().unwrap();

        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: crate::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar(
                mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
                    .expect("policy geometry must validate"),
            ),
        });

        adapter.reset_for_new_request(1).unwrap();
        let gated = adapter
            .find_cached_prefix_per_block(&tokens, &per_block, 0, false)
            .unwrap();
        assert_eq!(gated.cached_token_count, 32);
        assert!(
            adapter.aux_prefix_unbacked(),
            "the per-block lookup must latch exactly like the uniform one"
        );
        let err = adapter
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap_err();
        assert!(err.contains("confirm_aux_prefix_primed"), "got: {err}");
        let err = adapter
            .finalize_turn_keep_live_per_block(&per_block, 0)
            .unwrap_err();
        assert!(err.contains("confirm_aux_prefix_primed"), "got: {err}");

        // Abandoning the turn drops the obligation with the request.
        adapter.release_request().unwrap();
        assert!(!adapter.aux_prefix_unbacked());
        adapter.reset_for_new_request(2).unwrap();
        assert!(!adapter.aux_prefix_unbacked());

        drop(adapter);
        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn prefill_memory_snapshot_is_probed_once_per_chunk() {
        use std::cell::Cell;

        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };
        let probes = Cell::new(0u32);
        let expected = PagedPrefillMemorySnapshot {
            allocator_active_bytes: Some(1),
            allocator_cached_bytes: Some(2),
            allocator_limit_bytes: Some(3),
            metal_recommended_working_set_bytes: Some(4),
            metal_current_allocated_bytes: Some(5),
            paged_pool_allocated_bytes: Some(6),
        };

        let first = adapter.prefill_memory_snapshot_with(|_| {
            probes.set(probes.get() + 1);
            expected
        });
        let second = adapter.prefill_memory_snapshot_with(|_| {
            probes.set(probes.get() + 1);
            PagedPrefillMemorySnapshot::default()
        });

        assert_eq!(first, expected);
        assert_eq!(second, expected);
        assert_eq!(probes.get(), 1);

        adapter.reset_for_new_request(1).unwrap();
        adapter.record_tokens(&[7]).unwrap();
        let third = adapter.prefill_memory_snapshot_with(|_| {
            probes.set(probes.get() + 1);
            PagedPrefillMemorySnapshot {
                allocator_active_bytes: Some(7),
                ..PagedPrefillMemorySnapshot::default()
            }
        });
        assert_eq!(third.allocator_active_bytes, Some(7));
        assert_eq!(probes.get(), 2);
    }

    /// Convenience: simulates a previous completed request that registered
    /// its blocks for cross-request reuse. Mirrors the combined effect of
    /// `register_full_blocks_for_reuse` followed by `release_request`:
    /// register each block (BlockAllocator increfs internally as part of
    /// the cache's logical reference), then `free()` the request's own
    /// handle. After return, each block is at ref_count = 1 — the
    /// prefix-cache's long-lived logical reference.
    fn seed_prefix_cache(
        allocator: &Arc<Mutex<BlockAllocator>>,
        tokens: &[u32],
        block_size: u32,
        extra_keys: &[u64],
    ) {
        let mut guard = allocator.lock().unwrap();
        let block_size_us = block_size as usize;
        let num_full = tokens.len() / block_size_us;
        let mut blocks = Vec::with_capacity(num_full);
        for _ in 0..num_full {
            blocks.push(guard.allocate().expect("seed_prefix_cache: free block"));
        }
        guard
            .cache_full_blocks(tokens, &blocks, block_size, extra_keys, 0)
            .expect("seed_prefix_cache: cache_full_blocks");
        // Free the request handle; cache's logical ref keeps each block
        // alive at ref_count = 1.
        for b in blocks {
            guard.free(b);
        }
    }

    fn seed_prefix_cache_per_block(
        allocator: &Arc<Mutex<BlockAllocator>>,
        tokens: &[u32],
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
    ) {
        let mut guard = allocator.lock().unwrap();
        let block_size_us = block_size as usize;
        let num_full = tokens.len() / block_size_us;
        let mut blocks = Vec::with_capacity(num_full);
        for _ in 0..num_full {
            blocks.push(
                guard
                    .allocate()
                    .expect("seed_prefix_cache_per_block: free block"),
            );
        }
        guard
            .cache_full_blocks_per_block(tokens, &blocks, block_size, extra_keys_per_block, 0)
            .expect("seed_prefix_cache_per_block: cache_full_blocks_per_block");
        for block in blocks {
            guard.free(block);
        }
    }

    #[test]
    fn test_new_validates_block_size() {
        let allocator = new_allocator(8, 4);
        // Build a pool whose block_size matches the allocator (4) so we
        // isolate the adapter-vs-allocator mismatch.
        let Some(pool_4) = maybe_test_pool(8, 4) else {
            eprintln!("skipping test_new_validates_block_size: Metal device unavailable");
            return;
        };
        let bad = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool_4), 8);
        assert!(bad.is_err(), "expected mismatch error, got Ok");
        let ok = PagedKVCacheAdapter::new(allocator, pool_4, 4);
        assert!(ok.is_ok(), "expected Ok, got {:?}", ok.err());
    }

    /// `PagedKVCacheAdapter::new` must reject a `LayerKVPool` whose
    /// `block_size` disagrees with the adapter, even when the allocator
    /// agrees. Otherwise downstream `update_keys_values` calls would
    /// compute slot indices against the wrong divisor.
    #[test]
    fn test_new_rejects_pool_block_size_mismatch() {
        let allocator = new_allocator(8, 4);
        // Pool intentionally built with block_size=8.
        let Some(mismatched_pool) = maybe_test_pool(8, 8) else {
            eprintln!(
                "skipping test_new_rejects_pool_block_size_mismatch: Metal device unavailable"
            );
            return;
        };
        let res = PagedKVCacheAdapter::new(allocator, mismatched_pool, 4);
        assert!(res.is_err(), "expected pool block_size mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_kv_pool"),
            "error must reference layer_kv_pool, got: {msg}"
        );
    }

    /// `PagedKVCacheAdapter::new` must reject an allocator/pool pair
    /// whose `num_blocks` disagree.
    #[test]
    fn test_new_rejects_pool_num_blocks_mismatch() {
        let allocator = new_allocator(8, 4); // 8 blocks
        let Some(smaller_pool) = maybe_test_pool(4, 4) else {
            // 4 blocks
            eprintln!(
                "skipping test_new_rejects_pool_num_blocks_mismatch: Metal device unavailable"
            );
            return;
        };
        let res = PagedKVCacheAdapter::new(allocator, smaller_pool, 4);
        assert!(res.is_err(), "expected num_blocks mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("num_blocks"),
            "error must reference num_blocks, got: {msg}"
        );
    }

    /// `PagedKVCacheAdapter::new` must reject an allocator/pool pair whose
    /// MAXIMUM block counts disagree. `try_grow_pool` sizes the grow from
    /// the pool's max while `BlockAllocator::grow_by` silently caps at the
    /// allocator's lower max, so mismatched maxima would leave logical
    /// capacity short of the physical pool after a grow.
    #[test]
    fn test_new_rejects_pool_max_num_blocks_mismatch() {
        let allocator = new_allocator(8, 8); // num 8, max 8
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        // Pool with the matching live count (8) but a LARGER max (16).
        let larger_max_pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            8,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!("skipping test_new_rejects_pool_max_num_blocks_mismatch: {e}");
                return;
            }
        };
        let res = PagedKVCacheAdapter::new(allocator, larger_max_pool, 8);
        assert!(res.is_err(), "expected max_num_blocks mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("max_num_blocks"),
            "error must reference max_num_blocks, got: {msg}"
        );
    }

    #[test]
    fn test_reset_for_new_request_initializes_state() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_reset_for_new_request_initializes_state: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(7).unwrap();
        let table = adapter.block_table().expect("block_table populated");
        assert_eq!(table.seq_id, 7);
        assert_eq!(table.num_blocks(), 0);
        assert_eq!(table.num_tokens(), 0);
        assert_eq!(adapter.cached_token_count(), 0);
        assert_eq!(adapter.current_token_count(), 0);
    }

    #[test]
    fn test_find_cached_prefix_miss() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_find_cached_prefix_miss: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        let res = adapter
            .find_cached_prefix(&[1, 2, 3, 4, 5], &[], 0, false)
            .unwrap();
        assert!(res.blocks.is_empty());
        assert_eq!(res.cached_token_count, 0);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 0);
        assert_eq!(adapter.cached_token_count(), 0);
    }

    #[test]
    fn test_find_cached_prefix_hit_after_register() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_find_cached_prefix_hit_after_register: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(1).unwrap();
        // Look up with same 8 tokens — should hit both blocks.
        let res = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(res.blocks.len(), 2);
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 2);
        // Each lookup increments refcount; seed left blocks at 1 (prefix-cache
        // reference). After lookup_prefix we expect ref_count == 2.
        for b in &res.blocks {
            assert_eq!(b.get_ref_count(), 2, "lookup must incref");
        }
    }

    #[test]
    fn test_find_cached_prefix_with_max_tokens_caps_before_lookup() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_with_max_tokens_caps_before_lookup: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(1).unwrap();

        // Exact 8-token prompt with max hit length 7 should reuse only the
        // first 4-token block. The final block must be recomputed.
        let res = adapter
            .find_cached_prefix_with_max_tokens(&tokens, &[], 0, false, 7)
            .unwrap();
        assert_eq!(res.blocks.len(), 1);
        assert_eq!(res.cached_token_count, 4);
        assert_eq!(adapter.cached_token_count(), 4);
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 1);
    }

    /// The vLLM-style `max_cache_hit_tokens = prompt.len() - 1` cap is what
    /// production callers use to avoid the zero-delta corner case. With the cap
    /// applied, even when the entire prompt is already cached, the lookup must
    /// leave at least the trailing block out of the reuse set so the model has
    /// a non-empty prefill suffix to forward. Without this cap the paged
    /// forward errors with `chat_*_core_paged: zero-delta prompt (every token
    /// cached) is not yet supported` for client retries of an earlier identical
    /// turn.
    #[test]
    fn test_find_cached_prefix_with_max_tokens_zero_delta_regression() {
        let allocator = new_allocator(8, 4);
        // Cache a full 8-token (2-block) prompt — same shape a previous
        // turn would have registered.
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_with_max_tokens_zero_delta_regression: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(1).unwrap();

        // Production call shape: `max_cache_hit_tokens = prompt.len() - 1`
        // (= 7 here). The cache holds the full 8 tokens but the cap rounds
        // the lookup down to the first full block (4 tokens), so the model
        // sees 4 cached tokens + 4 suffix tokens → safe to prefill.
        let max_cap = (tokens.len() - 1) as u32;
        let res = adapter
            .find_cached_prefix_with_max_tokens(&tokens, &[], 0, false, max_cap)
            .unwrap();
        // Strictly less than prompt length — the cap MUST leave room for
        // the prefill.
        assert!(
            (res.cached_token_count as usize) < tokens.len(),
            "max_cache_hit_tokens cap must guarantee suffix_len > 0; got \
             cached_token_count={}, prompt_len={}",
            res.cached_token_count,
            tokens.len()
        );
    }

    #[test]
    fn test_find_cached_prefix_per_block_with_max_tokens_zero_delta_regression() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        // 2 full blocks of size 4 → 2 per-block extra-key vecs. Empty
        // per-block keys produce hashes bit-equal to the flat variant
        // with `extra_keys = &[]` — exactly the text-only paged dispatch
        // path Qwen3.5 dense / MoE use today.
        let per_block: Vec<Vec<u64>> = vec![Vec::new(), Vec::new()];
        {
            let mut guard = allocator.lock().unwrap();
            let num_full = tokens.len() / 4;
            let mut blocks = Vec::with_capacity(num_full);
            for _ in 0..num_full {
                blocks.push(guard.allocate().expect("free block"));
            }
            guard
                .cache_full_blocks_per_block(&tokens, &blocks, 4, &per_block, 0)
                .expect("cache_full_blocks_per_block");
            // Free the seed handles; the cache's logical ref keeps each
            // block alive at refcount = 1 so a subsequent lookup hits.
            for b in blocks {
                guard.free(b);
            }
        }

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_per_block_with_max_tokens_zero_delta_regression: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(1).unwrap();

        let max_cap = (tokens.len() - 1) as u32;
        let res = adapter
            .find_cached_prefix_per_block_with_max_tokens(&tokens, &per_block, 0, false, max_cap)
            .unwrap();
        assert!(
            (res.cached_token_count as usize) < tokens.len(),
            "per-block max_cache_hit_tokens cap must guarantee suffix_len > 0; got \
             cached_token_count={}, prompt_len={}",
            res.cached_token_count,
            tokens.len()
        );
    }

    #[test]
    fn test_allocate_suffix_blocks_no_prefix() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_allocate_suffix_blocks_no_prefix: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // 10 tokens, block_size=4 -> ceil(10/4) = 3 new blocks.
        let n = adapter.allocate_suffix_blocks(10).unwrap();
        assert_eq!(n, 3);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 3);
        // record_tokens not called yet, so num_tokens stays 0.
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 0);
    }

    #[test]
    fn test_allocate_suffix_blocks_after_prefix() {
        let allocator = new_allocator(8, 4);
        let prefix_tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &prefix_tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_allocate_suffix_blocks_after_prefix: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(2).unwrap();
        let res = adapter
            .find_cached_prefix(&prefix_tokens, &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(res.blocks.len(), 2);

        // Want 13 total tokens; 8 already cached → 5 more → ceil(5/4) = 2 blocks.
        let n = adapter.allocate_suffix_blocks(13).unwrap();
        assert_eq!(n, 2);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 4);
    }

    #[test]
    fn test_record_tokens_appends_to_request_tokens_and_updates_num_tokens() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_record_tokens_appends_to_request_tokens_and_updates_num_tokens: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();

        adapter.record_tokens(&[10, 20, 30]).unwrap();
        assert_eq!(adapter.current_token_count(), 3);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 3);

        adapter.record_tokens(&[40]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
    }

    #[test]
    fn test_rollback_last_tokens_reverts_record() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_rollback_last_tokens_reverts_record: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[10, 20, 30, 40]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);

        // Rolling back 1 token must restore the cursor and num_tokens
        // exactly as if record_tokens had never been called for that
        // last token.
        adapter.rollback_last_tokens(1).unwrap();
        assert_eq!(adapter.current_token_count(), 3);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 3);
        assert_eq!(adapter.request_tokens(), &[10, 20, 30]);

        // Subsequent record_tokens advances the cursor again, simulating
        // the dispatcher's "C++ failed, retry through pure-Rust" path
        // where run_paged_decode_step calls record_tokens(&[token_id]).
        adapter.record_tokens(&[40]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
        assert_eq!(adapter.request_tokens(), &[10, 20, 30, 40]);

        // Asking to roll back more than recorded must error without
        // mutating state.
        let prior = adapter.current_token_count();
        let err = adapter.rollback_last_tokens(prior + 1).unwrap_err();
        assert!(err.contains("cannot roll back"), "{err}");
        assert_eq!(adapter.current_token_count(), prior);
    }

    /// Regression: when `record_tokens` lazily allocated a new block to
    /// hold the new token (block_size=4, going from 4 to 5 tokens), and
    /// then we roll back, the freshly-allocated block stays attached to
    /// the request — which is fine: the immediate retry through
    /// `record_tokens` reuses it without re-allocating, and
    /// `release_request` frees it normally at end-of-turn. This
    /// reproduces the exact state machinery the dispatcher fallback
    /// hits when the C++ forward fails on a block-boundary decode step.
    #[test]
    fn test_rollback_after_block_boundary_record_keeps_block() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_rollback_after_block_boundary_record_keeps_block: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Pre-allocate one block (block_size=4 → 4 slots).
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let blocks_before_boundary = adapter.num_allocated_blocks();
        assert_eq!(blocks_before_boundary, 1);

        // Crossing the block boundary (5th token) lazily allocates a
        // second block.
        adapter.record_tokens(&[5]).unwrap();
        let blocks_after_boundary = adapter.num_allocated_blocks();
        assert_eq!(blocks_after_boundary, 2);

        // Rollback. The freshly-allocated 2nd block stays attached
        // (rollback only touches the cursor, not the block table) so
        // the next record_tokens call reuses it without re-allocating.
        adapter.rollback_last_tokens(1).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.num_allocated_blocks(), 2);

        // Retry: record_tokens(&[5]) writes into the still-attached
        // 2nd block — `ensure_blocks_for_total_tokens` no-ops because
        // `current_blocks (2) >= needed_total_blocks (2)`.
        adapter.record_tokens(&[5]).unwrap();
        assert_eq!(adapter.current_token_count(), 5);
        assert_eq!(adapter.num_allocated_blocks(), 2);
        assert_eq!(adapter.request_tokens(), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_register_full_blocks_for_reuse_idempotent() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_register_full_blocks_for_reuse_idempotent: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        // Second adapter on the same allocator should now see the cached prefix.
        let mut adapter2 = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(1).unwrap();
        let res = adapter2
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(res.blocks.len(), 2);
    }

    /// Adapter-level proof of vLLM's first-block-only
    /// `cache_salt` semantics: registering blocks via the adapter under
    /// `cache_salt = A` does NOT publish them to a tenant looking up
    /// under `cache_salt = B`. This is the user-facing version of the
    /// allocator-level `cache_salt_only_affects_first_block_hash` test;
    /// it exercises the full adapter API surface
    /// (`find_cached_prefix` + `register_full_blocks_for_reuse`) with
    /// matching salts on both sides of the registration / lookup, then
    /// flips one and asserts the cross-tenant miss.
    #[test]
    fn cache_salt_isolates_prefix_lookup_first_block() {
        let allocator = new_allocator(8, 4);
        // Project is macOS+Metal-only (CLAUDE.md "Known Limitations"), so this
        // test must never be silently bypassable: it is the spec-required proof
        // of adapter-level salt isolation. The allocator-level proofs in
        // `block_allocator.rs` (`cache_salt_only_affects_first_block_hash`,
        // `cache_salt_not_mixed_into_block_n_for_n_gt_0`) run without Metal and
        // remain the canonical hash-mixing proofs; this test additionally
        // verifies the property survives through the adapter's
        // `find_cached_prefix` path on a real `LayerKVPool`. If a hypothetical
        // future Metal-less CI host hits this, fail loudly instead of greening.
        //
        // Construct via `maybe_test_pool` directly (instead of `maybe_adapter`)
        // so a pool-construction failure surfaces the underlying error string
        // — `maybe_adapter`'s sibling `maybe_test_pool` swallows
        // "No Metal device found" into `None` (used by every other adapter
        // test to skip), but here we want the real error in the panic message.
        let pool = mlx_paged_attn::LayerKVPool::new_for_test(
            mlx_paged_attn::PagedAttentionConfig {
                block_size: 4,
                num_kv_heads: 1,
                head_size: 32,
                num_layers: 2,
                ..mlx_paged_attn::PagedAttentionConfig::default()
            },
            8,
            2,
            mlx_paged_attn::metal::MetalDtype::Float16,
        )
        .unwrap_or_else(|e| {
            panic!(
                "cache_salt_isolates_prefix_lookup_first_block: this test \
                 intentionally panics instead of skipping because it is the \
                 spec-required adapter-level proof of vLLM first-block-only \
                 cache_salt isolation, and the project is macOS+Metal-only \
                 (CLAUDE.md \"Known Limitations\"). LayerKVPool construction \
                 failed: {e}"
            )
        });
        let pool = Arc::new(pool);
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed once the pool exists");
        adapter_a.reset_for_new_request(0).unwrap();

        // Tenant A registers a fully-formed 2-block (8-token) prefix
        // under cache_salt=A.
        adapter_a.allocate_suffix_blocks(8).unwrap();
        adapter_a.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let salt_a: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        let salt_b: u64 = 0xBBBB_BBBB_BBBB_BBBB;
        let registered = adapter_a
            .register_full_blocks_for_reuse(&[], salt_a)
            .unwrap();
        assert_eq!(registered, 2);

        // Tenant B (different cache_salt) tries to look up the same
        // tokens. The first-block hash differs because the salt is mixed
        // into block 0 only — so block 0 misses, the chain breaks, and
        // tenant A's cached blocks are NOT reused. This is the load-
        // bearing isolation property: cache_salt = "namespace" of the
        // first block of the prefix cache.
        let mut adapter_b = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed for tenant B");
        adapter_b.reset_for_new_request(1).unwrap();
        let res_miss = adapter_b
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], salt_b, false)
            .unwrap();
        assert_eq!(
            res_miss.cached_token_count, 0,
            "different cache_salt must isolate block 0; cross-tenant prefix reuse forbidden"
        );
        assert!(res_miss.blocks.is_empty());

        // Sanity: same salt on the lookup side hits — proves the miss
        // above wasn't due to anything else (different tokens, missing
        // registration, eviction, etc.).
        let mut adapter_c = PagedKVCacheAdapter::new(allocator, pool, 4)
            .expect("PagedKVCacheAdapter::new must succeed for tenant C");
        adapter_c.reset_for_new_request(2).unwrap();
        let res_hit = adapter_c
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], salt_a, false)
            .unwrap();
        assert_eq!(
            res_hit.cached_token_count, 8,
            "matching cache_salt must hit the registered prefix"
        );
        assert_eq!(res_hit.blocks.len(), 2);
    }

    /// Adapter-level proof of vLLM's `skip_reading_prefix_cache`
    /// semantics (`vllm/v1/request.py:169`,
    /// `vllm/v1/core/kv_cache_manager.py:199`): when `skip_lookup = true`,
    /// `find_cached_prefix` short-circuits the lookup and returns 0
    /// cached tokens, even when the data is registered and would
    /// otherwise hit. Suppression is read-only — the registered blocks
    /// stay reachable for any future request that doesn't pass the flag.
    /// This is the spec-required proof of the read-side gate, so it
    /// constructs the pool directly via `LayerKVPool::new_for_test` and
    /// `.expect`s success rather than skipping silently
    /// (mirrors `cache_salt_isolates_prefix_lookup_first_block`).
    #[test]
    fn skip_lookup_short_circuits_prefix_cache_read() {
        let allocator = new_allocator(8, 4);
        // Project is macOS+Metal-only (CLAUDE.md "Known Limitations"); fail
        // loudly if a hypothetical Metal-less host hits this — the
        // suppression contract must not silently green on missing GPU.
        let pool = mlx_paged_attn::LayerKVPool::new_for_test(
            mlx_paged_attn::PagedAttentionConfig {
                block_size: 4,
                num_kv_heads: 1,
                head_size: 32,
                num_layers: 2,
                ..mlx_paged_attn::PagedAttentionConfig::default()
            },
            8,
            2,
            mlx_paged_attn::metal::MetalDtype::Float16,
        )
        .unwrap_or_else(|e| {
            panic!(
                "skip_lookup_short_circuits_prefix_cache_read: this test \
                 intentionally panics instead of skipping because it is the \
                 spec-required adapter-level proof of vLLM \
                 skip_reading_prefix_cache read-side suppression, and the \
                 project is macOS+Metal-only. LayerKVPool construction \
                 failed: {e}"
            )
        });
        let pool = Arc::new(pool);
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed once the pool exists");

        // Request A registers a fully-formed 2-block (8-token) prefix for
        // future cross-request reuse. After this point a fresh adapter
        // looking up the same tokens with skip_lookup=false MUST hit.
        adapter_a.reset_for_new_request(0).unwrap();
        adapter_a.allocate_suffix_blocks(8).unwrap();
        adapter_a.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter_a.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);
        adapter_a.release_request().unwrap();

        // Assertion 1: same tokens, skip_lookup=false → cache HIT.
        // Confirms the data is reachable (so assertion 2's miss is
        // attributable to the gate, not to a missing registration).
        let mut adapter_b = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed for adapter_b");
        adapter_b.reset_for_new_request(1).unwrap();
        let res_hit = adapter_b
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .expect("find_cached_prefix with skip_lookup=false must succeed");
        assert!(
            res_hit.cached_token_count > 0,
            "skip_lookup=false: registered 8-token prefix must be reachable \
             (got cached_token_count = {})",
            res_hit.cached_token_count
        );
        assert!(!res_hit.blocks.is_empty());
        adapter_b.release_request().unwrap();

        // Assertion 2: same tokens, skip_lookup=true → cache MISS even
        // though the registration is still live. Mirrors vLLM
        // `kv_cache_manager.py:199` `skip_reading_prefix_cache` short-
        // circuit.
        let mut adapter_c = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed for adapter_c");
        adapter_c.reset_for_new_request(2).unwrap();
        let res_skip = adapter_c
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, true)
            .expect("find_cached_prefix with skip_lookup=true must succeed");
        assert_eq!(
            res_skip.cached_token_count, 0,
            "skip_lookup=true must short-circuit the prefix-cache read; \
             expected 0 cached tokens, got {}",
            res_skip.cached_token_count
        );
        assert!(
            res_skip.blocks.is_empty(),
            "skip_lookup=true must return an empty block list"
        );
        adapter_c.release_request().unwrap();

        // Assertion 3: the suppressed lookup MUST NOT have evicted
        // anything. vLLM's `skip_reading_prefix_cache` is read-side only;
        // a third request that does not set the flag must still hit.
        let mut adapter_d = PagedKVCacheAdapter::new(allocator, pool, 4)
            .expect("PagedKVCacheAdapter::new must succeed for adapter_d");
        adapter_d.reset_for_new_request(3).unwrap();
        let res_after = adapter_d
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .expect("find_cached_prefix after suppressed lookup must succeed");
        assert!(
            res_after.cached_token_count > 0,
            "skip_lookup=true must NOT have evicted the registered prefix; \
             post-suppression find_cached_prefix(skip_lookup=false) must \
             still hit (got cached_token_count = {})",
            res_after.cached_token_count
        );
    }

    #[test]
    fn test_release_request_decrefs_blocks() {
        let allocator = new_allocator(8, 4);
        let initial_free = allocator.lock().unwrap().num_free_blocks();
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_release_request_decrefs_blocks: Metal unavailable");
            return;
        };

        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap(); // 2 blocks
        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            initial_free - 2
        );

        let freed = adapter.release_request().unwrap();
        assert_eq!(freed, 2);
        assert!(adapter.block_table().is_none());
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), initial_free);

        // Calling twice is a no-op.
        let again = adapter.release_request().unwrap();
        assert_eq!(again, 0);
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), initial_free);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn release_request_none_path_clears_stale_decode_metadata() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping release_request_none_path_clears_stale_decode_metadata: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter
            .decode_attention_inputs()
            .expect("populate decode metadata");
        let stale = adapter
            .meta
            .request
            .decode_attention_inputs_cache
            .take()
            .expect("decode cache populated");

        assert_eq!(adapter.release_request().unwrap(), 1);
        // Recreate the historical bad state: no request table, but a stale
        // graph metadata cache survived a prior failed cleanup.
        adapter.meta.request.decode_attention_inputs_cache = Some(stale);
        assert_eq!(adapter.release_request().unwrap(), 0);
        assert!(
            adapter.meta.request.decode_attention_inputs_cache.is_none(),
            "idempotent release must repair stale request-shaped metadata"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn release_request_is_transactional_when_allocator_lock_is_poisoned() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping release_request_is_transactional_when_allocator_lock_is_poisoned: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter
            .decode_attention_inputs()
            .expect("populate decode metadata");

        let poison_allocator = Arc::clone(&allocator);
        let poisoned = std::thread::spawn(move || {
            let _guard = poison_allocator.lock().expect("lock before poison");
            panic!("poison allocator for release regression");
        })
        .join();
        assert!(poisoned.is_err());

        let error = adapter
            .release_request()
            .expect_err("poisoned allocator must reject release");
        assert!(error.contains("poisoned"), "unexpected error: {error}");
        assert!(
            adapter.block_table().is_some(),
            "failed release must retain the live table transactionally"
        );
        assert_eq!(adapter.request_tokens(), &[1, 2, 3, 4]);
        assert!(
            adapter.meta.request.decode_attention_inputs_cache.is_none(),
            "failed release must still clear graph-native metadata"
        );
    }

    #[test]
    fn test_register_then_release_keeps_blocks_alive_in_prefix_cache() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_register_then_release_keeps_blocks_alive_in_prefix_cache: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        adapter.allocate_suffix_blocks(8).unwrap();
        let tokens: Vec<u32> = (10..18).collect();
        adapter.record_tokens(&tokens).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);

        // Release this request. Because register_prefix doesn't bump the
        // refcount but DOES hold an Arc clone in prefix_cache, freeing the
        // request's reference brings refcount to 1 (held by the cache map +
        // the `allocated` map). The block survives prefix lookup.
        let freed = adapter.release_request().unwrap();
        assert_eq!(freed, 2);

        // A fresh adapter on the same allocator can resurrect the prefix.
        let mut adapter2 = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(1).unwrap();
        let res = adapter2.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            res.cached_token_count, 8,
            "prefix cache must survive release_request"
        );
        assert_eq!(res.blocks.len(), 2);
    }

    #[test]
    fn test_two_adapters_share_prefix() {
        // Adapter A finishes a request whose first 8 tokens are SYS_8 and
        // next 4 are USER_A_4 → 3 full blocks. Register A's blocks, release.
        // Adapter B starts a new request with SYS_8 + USER_B_4. The first 2
        // blocks (SYS_8) are shared via the prefix cache; USER_B_4 differs
        // so block 3 is a miss.
        let allocator = new_allocator(16, 4);
        let sys_tokens: Vec<u32> = (1..=8).collect();
        let user_a_tokens: Vec<u32> = vec![100, 101, 102, 103];
        let user_b_tokens: Vec<u32> = vec![200, 201, 202, 203];

        let mut full_a = sys_tokens.clone();
        full_a.extend_from_slice(&user_a_tokens);
        let mut full_b = sys_tokens.clone();
        full_b.extend_from_slice(&user_b_tokens);

        // Adapter A.
        let Some(mut adapter_a) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_two_adapters_share_prefix: Metal unavailable");
            return;
        };
        adapter_a.reset_for_new_request(0).unwrap();
        adapter_a
            .allocate_suffix_blocks(full_a.len() as u32)
            .unwrap();
        adapter_a.record_tokens(&full_a).unwrap();
        let reg_a = adapter_a.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(reg_a, 3);
        adapter_a.release_request().unwrap();

        // Adapter B.
        let mut adapter_b = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter_b.reset_for_new_request(1).unwrap();
        let res = adapter_b
            .find_cached_prefix(&full_b, &[], 0, false)
            .unwrap();
        // SYS prefix shared (8 tokens / 2 blocks); USER_B differs → miss.
        assert_eq!(
            res.cached_token_count, 8,
            "shared SYS prefix must hit even when USER suffix differs"
        );
        assert_eq!(res.blocks.len(), 2);
    }

    /// De-risk the request-table port independently of its bookkeeping:
    /// two simultaneously-live adapters may share the same allocator AND the
    /// same physical K/V pool, and a prefix published by A is attached to B's
    /// own block table without copying or renumbering its physical blocks.
    ///
    /// This is the Rust-side equivalent of vLLM's global `BlockPool` plus
    /// request-keyed `req_to_blocks`: physical storage is model-global while
    /// the logical block-table cursor remains request-owned.
    #[test]
    fn two_live_adapters_share_prefix_blocks_in_one_pool() {
        let allocator = new_allocator(16, 4);
        let Some(pool) = maybe_test_pool(16, 4) else {
            eprintln!(
                "skipping two_live_adapters_share_prefix_blocks_in_one_pool: Metal unavailable"
            );
            return;
        };
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("adapter A must share the model pool");
        let mut adapter_b = PagedKVCacheAdapter::new(allocator, Arc::clone(&pool), 4)
            .expect("adapter B must share the model pool");
        assert!(Arc::ptr_eq(
            adapter_a.layer_kv_pool(),
            adapter_b.layer_kv_pool()
        ));

        let tokens: Vec<u32> = (1..=8).collect();
        adapter_a.reset_for_new_request(10).unwrap();
        adapter_a
            .allocate_suffix_blocks(tokens.len() as u32)
            .unwrap();
        adapter_a.record_tokens(&tokens).unwrap();
        adapter_a.register_full_blocks_for_reuse(&[], 0).unwrap();
        let a_ids = adapter_a.block_table().unwrap().block_ids();

        // A remains live here: B must acquire its own references to exactly
        // the same physical blocks, not rely on A releasing first.
        adapter_b.reset_for_new_request(20).unwrap();
        let hit = adapter_b
            .find_cached_prefix(&tokens, &[], 0, false)
            .expect("B must attach A's published prefix");
        assert_eq!(hit.cached_token_count, tokens.len() as u32);
        assert_eq!(adapter_b.block_table().unwrap().block_ids(), a_ids);
        assert_eq!(
            adapter_b.block_table().unwrap().physical_revision(),
            a_ids.len() as u64,
            "B's request-owned table must record each shared block attachment"
        );
    }

    #[test]
    fn request_table_alternates_rows_without_releasing_either() {
        let allocator = new_allocator(16, 4);
        let Some(pool) = maybe_test_pool(16, 4) else {
            eprintln!(
                "skipping request_table_alternates_rows_without_releasing_either: Metal unavailable"
            );
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 4).unwrap();

        adapter.begin_request(101).unwrap();
        adapter.allocate_suffix_blocks_for(101, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        adapter.begin_request(202).unwrap();
        adapter.allocate_suffix_blocks_for(202, 8).unwrap();
        adapter
            .record_tokens(&[20, 21, 22, 23, 24, 25, 26, 27])
            .unwrap();
        assert_eq!(adapter.request_count(), 2);

        adapter.record_token_for(101, 5).unwrap();
        adapter.record_token_for(202, 28).unwrap();
        assert_eq!(adapter.current_token_count_for(101), Some(5));
        assert_eq!(adapter.current_token_count_for(202), Some(9));
        assert_eq!(adapter.block_table_for(101).unwrap().num_tokens(), 5);
        assert_eq!(adapter.block_table_for(202).unwrap().num_tokens(), 9);
        assert_ne!(
            adapter.block_table_for(101).unwrap().block_ids(),
            adapter.block_table_for(202).unwrap().block_ids(),
            "independent rows must not alias a whole logical block table"
        );

        assert!(adapter.release_request_for(101).unwrap() > 0);
        assert_eq!(adapter.request_count(), 1);
        assert_eq!(adapter.current_token_count_for(202), Some(9));
    }

    #[test]
    fn request_table_allocation_failure_rolls_back_only_that_row() {
        let allocator = new_allocator(3, 4);
        let Some(pool) = maybe_test_pool(3, 4) else {
            eprintln!(
                "skipping request_table_allocation_failure_rolls_back_only_that_row: Metal unavailable"
            );
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 4).unwrap();
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let a_ids = adapter.block_table().unwrap().block_ids();

        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 4).unwrap();
        adapter.record_tokens(&[20, 21, 22, 23]).unwrap();
        let b_ids = adapter.block_table().unwrap().block_ids();

        let error = adapter
            .activate_request(1)
            .and_then(|()| adapter.record_tokens(&[5, 6, 7, 8, 9, 10, 11, 12]))
            .expect_err("A needs two more blocks but only one is free");
        assert!(
            error.contains("could not reserve 2 more block"),
            "got: {error}"
        );
        assert_eq!(adapter.current_token_count_for(1), Some(4));
        assert_eq!(adapter.block_table_for(1).unwrap().block_ids(), a_ids);
        assert_eq!(adapter.current_token_count_for(2), Some(4));
        assert_eq!(adapter.block_table_for(2).unwrap().block_ids(), b_ids);
    }

    /// `record_tokens_batched` snapshots every row's pre-record cursor, then
    /// advances each request exactly one token — the batched-decode
    /// `planned_rows` contract the model families consume.
    #[test]
    fn record_tokens_batched_returns_prerecord_positions_and_advances() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping record_tokens_batched_returns_prerecord_positions_and_advances: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter.record_tokens(&[5, 6, 7, 8, 9, 10, 11, 12]).unwrap();

        let planned = adapter
            .record_tokens_batched(&[(1, 100), (2, 200)])
            .unwrap();
        assert_eq!(planned, vec![(1, 4), (2, 8)]);
        assert_eq!(adapter.current_token_count_for(1), Some(5));
        assert_eq!(adapter.current_token_count_for(2), Some(9));
        assert_eq!(adapter.request_tokens_for(1).unwrap().last(), Some(&100));
        assert_eq!(adapter.request_tokens_for(2).unwrap().last(), Some(&200));
    }

    /// A duplicated seq_id is rejected during the snapshot pass, before ANY
    /// row's token is recorded.
    #[test]
    fn record_tokens_batched_rejects_duplicate_sequence() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping record_tokens_batched_rejects_duplicate_sequence: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let error = adapter
            .record_tokens_batched(&[(1, 100), (1, 200)])
            .expect_err("a duplicated seq_id must be rejected");
        assert!(error.contains("duplicate sequence 1"), "got: {error}");
        assert_eq!(adapter.current_token_count_for(1), Some(4));
        assert_eq!(adapter.request_tokens_for(1).unwrap(), &[1, 2, 3, 4]);
    }

    /// A mid-batch record failure unwinds the already-recorded rows
    /// newest-first, leaving every request exactly where the wave started.
    /// A 5-of-6 pool (below the max, so the wave gate passes) with the grow
    /// probe declining: three 1-block rows leave two free blocks, so rows 1
    /// and 2 cross a block boundary and row 3 exhausts the allocator —
    /// exercising the reverse-order rollback of both rows.
    #[cfg(target_os = "macos")]
    #[test]
    fn record_tokens_batched_rolls_back_prior_rows_on_failure() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            5,
            6,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!(
                    "skipping record_tokens_batched_rolls_back_prior_rows_on_failure: {error}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(5, 6, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|_: u32| -> Result<u32, String> {
            Ok(0)
        })));
        let prompt: Vec<u32> = (1..=8).collect();
        for seq_id in [1, 2, 3] {
            adapter.begin_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks_for(seq_id, 8).unwrap();
            adapter.record_tokens(&prompt).unwrap();
        }

        let error = adapter
            .record_tokens_batched(&[(1, 100), (2, 200), (3, 300)])
            .expect_err("row 3's record must fail on allocator exhaustion");
        assert!(
            error.contains("failed to record sequence 3"),
            "got: {error}"
        );
        for seq_id in [1, 2, 3] {
            assert_eq!(adapter.current_token_count_for(seq_id), Some(8));
            assert_eq!(adapter.request_tokens_for(seq_id).unwrap(), &prompt[..]);
            assert_eq!(adapter.block_table_for(seq_id).unwrap().num_tokens(), 8);
        }
    }

    fn cache_dead_chain(allocator: &Arc<Mutex<BlockAllocator>>, tokens: &[u32]) {
        let mut guard = allocator.lock().unwrap();
        let block_size = guard.block_size();
        let blocks: Vec<_> = (0..tokens.len() as u32 / block_size)
            .map(|_| guard.allocate().expect("a block for the dead chain"))
            .collect();
        guard
            .cache_full_blocks(tokens, &blocks, block_size, &[], 0)
            .expect("cache the dead chain");
        for block in blocks {
            guard.free(block);
        }
    }

    fn chain_hit_blocks(allocator: &Arc<Mutex<BlockAllocator>>, tokens: &[u32]) -> usize {
        let mut guard = allocator.lock().unwrap();
        let block_size = guard.block_size();
        let (hit, _) = guard.find_longest_cache_hit(tokens, block_size, &[], 0);
        let n = hit.len();
        for block in hit {
            guard.free(block);
        }
        n
    }

    /// At the max pool a wave records all of its rows or none: two rows at
    /// a full block each need 2 more blocks against 0 free and 1 evictable.
    /// Mutation: drop the `check_wave_fits` call in `record_decode_wave` →
    /// red (row 1 takes the dead leaf, hit 0, the error names sequence 2).
    #[test]
    fn max_pool_wave_records_nothing_it_cannot_cover() {
        let allocator = new_allocator(3, 4);
        let Some(pool) = maybe_test_pool(3, 4) else {
            eprintln!("skipping max_pool_wave_records_nothing_it_cannot_cover: Metal unavailable");
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 4).unwrap();
        for (seq_id, base) in [(1, 1), (2, 20)] {
            adapter.begin_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks_for(seq_id, 4).unwrap();
            adapter
                .record_tokens(&[base, base + 1, base + 2, base + 3])
                .unwrap();
        }
        let dead = [50, 51, 52, 53];
        cache_dead_chain(&allocator, &dead);
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 0);

        let error = adapter
            .record_tokens_batched(&[(1, 9), (2, 9)])
            .expect_err("the wave needs 2 blocks with 1 evictable");
        assert!(
            error.contains("could not reserve 2 more block"),
            "got: {error}"
        );
        assert!(!error.contains("sequence 2"), "got: {error}");
        assert_eq!(adapter.current_token_count_for(1), Some(4));
        assert_eq!(adapter.current_token_count_for(2), Some(4));
        assert_eq!(chain_hit_blocks(&allocator, &dead), 1);
    }

    /// At the max pool a sliding restore takes nothing it cannot cover.
    /// Mutation: the bare `allocate()` loop in `restore_sliding_prefix_for`
    /// → red (the dead chain is evicted and the error says 1 of 2).
    #[test]
    fn sliding_restore_at_the_max_evicts_nothing_it_cannot_cover() {
        let allocator = new_allocator(3, 4);
        let Some(pool) = maybe_test_pool(3, 4) else {
            eprintln!(
                "skipping sliding_restore_at_the_max_evicts_nothing_it_cannot_cover: Metal unavailable"
            );
            return;
        };
        let num_layers = pool.num_layers();
        let mut adapter =
            PagedKVCacheAdapter::new_sliding(Arc::clone(&allocator), pool, 4, 8, 64).unwrap();
        let dead = [50, 51, 52, 53];
        cache_dead_chain(&allocator, &dead);
        let held = allocator
            .lock()
            .unwrap()
            .allocate()
            .expect("the last free block");
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 0);

        let layer_kv = (0..num_layers)
            .map(|_| {
                Ok((
                    MxArray::from_float32(&[0.0], &[1])?,
                    MxArray::from_float32(&[0.0], &[1])?,
                ))
            })
            .collect::<napi::Result<Vec<_>>>()
            .expect("placeholder layer arrays");
        let prompt: Vec<u32> = (0..8).collect();
        let error = adapter
            .restore_sliding_prefix_for(7, &prompt, 8, &layer_kv)
            .expect_err("2 live blocks with 1 evictable");
        assert!(error.contains("could allocate only 0 of 2"), "got: {error}");
        assert_eq!(chain_hit_blocks(&allocator, &dead), 1);
        allocator.lock().unwrap().free(held);
    }

    /// Below the max (3/6) with the grow declined, 2 free blocks and one
    /// cached dead leaf: a 4-block prompt fails and takes nothing, so the
    /// leaf still hits; a 3-block prompt is covered and takes the leaf, as
    /// before. Mutations: put `self.num_blocks >= self.max_num_blocks &&`
    /// back in front of the `reserve` gate -> red (the error says reserved
    /// 3, hit 0); count only free blocks in the gate -> red (the 3-block
    /// prompt fails).
    #[cfg(target_os = "macos")]
    #[test]
    fn below_max_refused_reserve_takes_nothing_after_the_grow() {
        let dead: Vec<u32> = (50..58).collect();
        for (blocks, fits) in [(4u32, false), (3, true)] {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 8,
                num_kv_heads: 1,
                head_size: 64,
                num_layers: 2,
                gpu_memory_mb: 256,
                max_seq_len: Some(128),
                max_batch_size: Some(2),
            };
            let pool = match mlx_paged_attn::LayerKVPool::new(
                cfg,
                3,
                6,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(pool) => Arc::new(pool),
                Err(error) => {
                    eprintln!(
                        "skipping below_max_refused_reserve_takes_nothing_after_the_grow: {error}"
                    );
                    return;
                }
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(3, 6, 8)));
            let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 8).unwrap();
            adapter.set_grow_headroom_probe_override(Some(Arc::new(
                |_: u32| -> Result<u32, String> { Ok(0) },
            )));
            cache_dead_chain(&allocator, &dead);
            assert_eq!(allocator.lock().unwrap().num_free_blocks(), 2);

            adapter.begin_request(1).unwrap();
            let result = adapter.allocate_suffix_blocks_for(1, blocks * 8);
            if fits {
                assert_eq!(result, Ok(3));
                assert_eq!(chain_hit_blocks(&allocator, &dead), 0);
            } else {
                let error = result.expect_err("4 blocks against 2 free and 1 evictable");
                assert!(error.contains("reserved 0 before rollback"), "got: {error}");
                assert_eq!(chain_hit_blocks(&allocator, &dead), 1);
                assert_eq!(allocator.lock().unwrap().num_free_blocks(), 2);
            }
        }
    }

    /// A table kept past its turn is freed at its turn-end stamp, so it is
    /// older than a request that ended after it. Mutation: `release_request`
    /// frees with plain `free` → red (seq 2's block is taken).
    #[test]
    fn kept_table_release_keeps_its_turn_end_stamp() {
        let allocator = new_allocator(2, 4);
        let Some(pool) = maybe_test_pool(2, 4) else {
            eprintln!("skipping kept_table_release_keeps_its_turn_end_stamp: Metal unavailable");
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 4).unwrap();
        let first = [1, 2, 3, 4];
        adapter
            .prepare_turn(1, &first, first.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&first).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert!(adapter.turn_end_stamp(1).is_some());
        let first_id = adapter.block_table_for(1).unwrap().block_ids()[0];

        let second = [20, 21, 22, 23];
        adapter
            .prepare_turn(2, &second, second.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&second).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();

        adapter.release_request_for(1).unwrap();
        assert_eq!(adapter.turn_end_stamp(1), None);

        adapter.begin_request(3).unwrap();
        adapter.allocate_suffix_blocks_for(3, 4).unwrap();
        assert_eq!(adapter.block_table_for(3).unwrap().block_ids()[0], first_id);
        assert_eq!(chain_hit_blocks(&allocator, &second), 1);
    }

    /// Telemetry reports a marked chain as reclaimable but not evictable.
    /// Mutation: `reclaimable_blocks: num_evictable_blocks()` in
    /// `block_telemetry` → red (0).
    #[test]
    fn telemetry_counts_marked_chains_as_reclaimable_only() {
        let allocator = new_allocator(3, 4);
        let Some(adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping telemetry_counts_marked_chains_as_reclaimable_only: Metal unavailable"
            );
            return;
        };
        let tokens: Vec<u32> = (0..8).collect();
        cache_dead_chain(&allocator, &tokens);
        let hashes = mlx_paged_attn::chain_hashes(&tokens, 4, &[], 0);
        allocator.lock().unwrap().set_state_marks([hashes[1]]);

        let telemetry = adapter.block_telemetry().unwrap();
        assert_eq!(telemetry.reclaimable_blocks, 2);
        assert_eq!(telemetry.evictable_blocks, 0);
        assert_eq!(telemetry.free_blocks, 1);
    }

    /// A 4-block adapter at its max whose sequence 9 holds `held` blocks.
    fn adapter_with_held_blocks(held: u32) -> Option<PagedKVCacheAdapter> {
        let mut adapter = maybe_adapter(new_allocator(4, 4), 4)?;
        adapter.begin_request(9).unwrap();
        adapter.allocate_suffix_blocks_for(9, held * 4).unwrap();
        Some(adapter)
    }

    /// A passing reservation clears only its own sequence's refusal.
    /// Mutation: clear every refusal at the top of `allocate_suffix_blocks`
    /// and `ensure_blocks_for_total_tokens` → red (`None`).
    #[test]
    fn a_retried_reservation_clears_only_its_own_refusal() {
        let Some(mut adapter) = adapter_with_held_blocks(3) else {
            eprintln!(
                "skipping a_retried_reservation_clears_only_its_own_refusal: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        assert!(adapter.allocate_suffix_blocks_for(1, 8).is_err());
        assert_eq!(adapter.refusal_of(1), Some(2));
        adapter.begin_request(2).unwrap();
        assert!(adapter.reserve_rows_for(2, 8).is_err());
        adapter.reserve_rows_for(2, 4).unwrap();
        assert_eq!(adapter.take_refusal(), Some(2));
        assert_eq!(adapter.take_refusal(), None);
    }

    /// A released sequence leaves no refusal, a failed prepare's sequence
    /// (no table left) included.
    /// Mutation: drop `clear_refusal` from `release_request` → red (seq 3);
    /// move it after the early return in `release_request_for` → red (seq 4).
    #[test]
    fn a_released_sequence_leaves_no_refusal() {
        let Some(mut adapter) = adapter_with_held_blocks(3) else {
            eprintln!("skipping a_released_sequence_leaves_no_refusal: Metal unavailable");
            return;
        };
        adapter.begin_request(3).unwrap();
        assert!(adapter.allocate_suffix_blocks(8).is_err());
        assert_eq!(adapter.refusal_of(3), Some(2));
        adapter.release_request().unwrap();
        assert_eq!(adapter.take_refusal(), None);

        let prompt: Vec<u32> = (100..108).collect();
        assert!(
            adapter
                .prepare_turn(4, &prompt, prompt.len() as u32, true, &[], 0, false)
                .is_err()
        );
        assert!(adapter.block_table_for(4).is_none());
        assert_eq!(adapter.refusal_of(4), Some(2));
        adapter.release_request_for(4).unwrap();
        assert_eq!(adapter.take_refusal(), None);
    }

    /// A failed prepare keeps its refusal across its own release, plus the
    /// hit blocks that release hands back (the retry hits them again).
    /// Mutations: drop the record after the release in `prepare_turn_inner`
    /// → red (`None`); drop `back` → red (`Some(3)`).
    #[test]
    fn a_failed_prepare_keeps_its_refusal() {
        let allocator = new_allocator(6, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping a_failed_prepare_keeps_its_refusal: Metal unavailable");
            return;
        };
        let chain: Vec<u32> = (0..8).collect();
        cache_dead_chain(&allocator, &chain);
        adapter.begin_request(9).unwrap();
        adapter.allocate_suffix_blocks_for(9, 16).unwrap();
        let block_telemetry = adapter.block_telemetry().unwrap();
        assert_eq!(
            (
                block_telemetry.free_blocks,
                block_telemetry.evictable_blocks
            ),
            (0, 2)
        );
        let prompt: Vec<u32> = chain.iter().copied().chain(50..62).collect();
        assert!(
            adapter
                .prepare_turn(1, &prompt, prompt.len() as u32, true, &[], 0, false)
                .is_err()
        );
        assert_eq!(adapter.take_refusal(), Some(5));
    }

    /// A growth probes the memory plan's ceiling once the load sets it, and
    /// the automatic hard budget before.
    /// Mutation: return the automatic budget whatever `memory_ceiling` holds
    /// in `grow_probe_budget` → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_probe_uses_the_plan_ceiling() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping grow_probe_uses_the_plan_ceiling: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        assert_eq!(
            adapter.grow_probe_budget(),
            crate::engine::memory_plan::automatic_hard_budget()
        );
        adapter.set_memory_ceiling(12_345_678);
        assert_eq!(adapter.grow_probe_budget(), Ok(12_345_678));
    }

    #[test]
    fn prepare_failure_and_divergence_release_only_the_selected_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping prepare_failure_and_divergence_release_only_the_selected_request: Metal unavailable"
            );
            return;
        };
        let a = [1, 2, 3, 4, 5];
        adapter
            .prepare_turn(1, &a, a.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&a).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let b = [20, 21, 22, 23];
        adapter
            .prepare_turn(2, &b, b.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&b).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();
        let b_ids = adapter.block_table().unwrap().block_ids();

        let diverged = [100, 101, 102, 103];
        adapter
            .prepare_turn(1, &diverged, diverged.len() as u32, true, &[], 0, false)
            .unwrap();
        assert_eq!(adapter.request_count(), 2);
        assert_eq!(adapter.current_token_count_for(2), Some(b.len() as u32));
        assert_eq!(adapter.block_table_for(2).unwrap().block_ids(), b_ids);
        assert_eq!(adapter.current_token_count_for(1), Some(0));
    }

    #[test]
    fn release_all_requests_returns_every_uncached_block() {
        let allocator = new_allocator(8, 4);
        let initial_free = allocator.lock().unwrap().num_free_blocks();
        let Some(pool) = maybe_test_pool(8, 4) else {
            eprintln!(
                "skipping release_all_requests_returns_every_uncached_block: Metal unavailable"
            );
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 4).unwrap();
        for seq_id in [1, 2] {
            adapter.begin_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks_for(seq_id, 4).unwrap();
            adapter.record_token_for(seq_id, seq_id).unwrap();
        }
        assert_eq!(adapter.release_all_requests().unwrap(), 2);
        assert_eq!(adapter.request_count(), 0);
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), initial_free);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn batched_native_write_checks_each_request_cursor() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping batched_native_write_checks_each_request_cursor: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter
            .record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();

        let keys = MxArray::zeros(&[2, 1, 32], Some(DType::Float16)).unwrap();
        let values = MxArray::zeros(&[2, 1, 32], Some(DType::Float16)).unwrap();
        let error = adapter
            .update_keys_values_native_batched(0, &keys, &values, &[(1, 3), (2, 6)])
            .expect_err("B's expected suffix starts at 7, not 6");
        assert!(
            error.contains("sequence 2 position 6") && error.contains("expected 7"),
            "got: {error}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "release metadata microbenchmark; run without other workloads"]
    fn benchmark_packed_metadata_reuse() {
        use std::hint::black_box;
        let Some(mut adapter) = maybe_adapter(new_allocator(1100, 16), 16) else {
            return;
        };
        let mut rows = Vec::new();
        for seq in 1..=4 {
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks_for(seq, 4096).unwrap();
            adapter.record_tokens(&vec![1; 4096]).unwrap();
            rows.push(PagedRaggedRow {
                seq_id: seq,
                first_logical_position: 4095,
                query_len: 1,
            });
        }
        adapter.ragged_attention_inputs(&rows).unwrap();
        for rebuild in [true, false, false, true] {
            let started = Instant::now();
            for _ in 0..1000 {
                if rebuild {
                    adapter.meta.ragged_inputs_cache = None;
                }
                black_box(adapter.ragged_attention_inputs(&rows).unwrap());
            }
            println!(
                "packed_metadata rows=4 context=4096 queries=1 rebuild={rebuild} us_per_call={:.3}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn uniform_metadata_reuses_the_write_wave_and_keeps_shared_read_slots_safe() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            return;
        };
        for seq in [1, 2] {
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks_for(seq, 4).unwrap();
            adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        }
        let (tables, lens, _) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        let values = MxArray::zeros(&[2, 1, 32], Some(DType::Float16)).unwrap();
        adapter
            .update_keys_values_native_batched(0, &values, &values, &[(1, 3), (2, 3)])
            .unwrap();
        let slots = adapter
            .meta
            .ragged_inputs_cache
            .as_ref()
            .unwrap()
            .slot_mapping
            .clone();
        adapter.activate_request(1).unwrap();
        let (again, lens_again, _) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        assert_eq!(tables.as_raw_ptr(), again.as_raw_ptr());
        assert_eq!(lens.as_raw_ptr(), lens_again.as_raw_ptr());
        assert_eq!(
            slots.as_raw_ptr(),
            adapter
                .meta
                .ragged_inputs_cache
                .as_ref()
                .unwrap()
                .slot_mapping
                .as_raw_ptr()
        );
        adapter.eval_pending_pool_writes().unwrap();

        // Prefix reads may share a physical slot, but a write wave must not.
        let shared = adapter.block_table_for(1).unwrap().blocks()[0].clone();
        shared.incref();
        adapter.activate_request(2).unwrap();
        let old = adapter.block_table.as_ref().unwrap().blocks()[0].clone();
        adapter
            .block_table
            .as_mut()
            .unwrap()
            .replace_block(0, shared);
        allocator.lock().unwrap().free(old);
        let (shared_tables, _, _) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        assert_eq!(
            shared_tables.item_at_int32(0).unwrap(),
            shared_tables.item_at_int32(1).unwrap()
        );
        let error = adapter
            .update_keys_values_native_batched(0, &values, &values, &[(1, 3), (2, 3)])
            .unwrap_err();
        assert!(error.contains("aliases physical slot"), "{error}");
        assert!(adapter.decode_attention_inputs_batched(&[1, 1]).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ragged_metadata_reuses_arrays_and_rejects_stale_owner_layouts() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            return;
        };
        for seq in [1, 2] {
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks_for(seq, 8).unwrap();
            adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        }
        let mut rows = [
            PagedRaggedRow {
                seq_id: 1,
                first_logical_position: 7,
                query_len: 1,
            },
            PagedRaggedRow {
                seq_id: 2,
                first_logical_position: 7,
                query_len: 1,
            },
        ];
        let (tables, lens, cumulative, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        let slots = adapter
            .meta
            .ragged_inputs_cache
            .as_ref()
            .unwrap()
            .slot_mapping
            .clone();
        adapter.activate_request(1).unwrap();
        let (again, lens_again, cumulative_again, _, _) =
            adapter.ragged_attention_inputs(&rows).unwrap();
        assert_eq!(tables.as_raw_ptr(), again.as_raw_ptr());
        assert_eq!(lens.as_raw_ptr(), lens_again.as_raw_ptr());
        assert_eq!(cumulative.as_raw_ptr(), cumulative_again.as_raw_ptr());
        assert_eq!(
            slots.as_raw_ptr(),
            adapter
                .meta
                .ragged_inputs_cache
                .as_ref()
                .unwrap()
                .slot_mapping
                .as_raw_ptr()
        );

        // A changed physical table at the same frontier must rebuild addresses.
        let replacement = allocator.lock().unwrap().allocate().unwrap();
        let replacement_id = replacement.block_id;
        let old = adapter.block_table.as_ref().unwrap().blocks()[1].clone();
        adapter
            .block_table
            .as_mut()
            .unwrap()
            .replace_block(1, replacement);
        allocator.lock().unwrap().free(old);
        let (replaced, _, _, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        assert_ne!(tables.as_raw_ptr(), replaced.as_raw_ptr());
        assert_eq!(replaced.item_at_int32(1).unwrap(), replacement_id as i32);
        assert_eq!(
            adapter
                .meta
                .ragged_inputs_cache
                .as_ref()
                .unwrap()
                .slot_mapping
                .item_at_int32(0)
                .unwrap(),
            (replacement_id * 4 + 3) as i32
        );

        // Cursor rollback is also a new immutable wave; old graph metadata
        // retains its original lengths while a rejected suffix is retracted.
        adapter.activate_request(2).unwrap();
        adapter.rollback_last_tokens(1).unwrap();
        assert!(adapter.ragged_attention_inputs(&rows).is_err());
        rows[1].first_logical_position = 6;
        let (_, rolled, _, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        assert_eq!(rolled.to_int32().unwrap().as_ref(), &[8, 7]);
        assert_eq!(lens.to_int32().unwrap().as_ref(), &[8, 8]);

        // A recycled sequence can repeat both the old revision and frontier.
        let previous_identity = adapter.block_table_for(2).unwrap().metadata_identity();
        adapter.release_request_for(2).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter.record_tokens(&[9, 9, 9, 9, 9, 9, 9]).unwrap();
        assert_ne!(
            previous_identity,
            adapter.block_table_for(2).unwrap().metadata_identity()
        );
        let (_, recycled, _, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        assert_ne!(rolled.as_raw_ptr(), recycled.as_raw_ptr());
        let mut reverse = rows;
        reverse.reverse();
        let (_, reverse_lens, reverse_cu, _, _) =
            adapter.ragged_attention_inputs(&reverse).unwrap();
        assert_eq!(reverse_lens.to_int32().unwrap().as_ref(), &[7, 8]);
        assert_eq!(reverse_cu.to_int32().unwrap().as_ref(), &[0, 1, 2]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ragged_metadata_and_native_write_preserve_real_query_boundaries() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping ragged_metadata_and_native_write_preserve_real_query_boundaries: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter
            .record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();
        let rows = [
            PagedRaggedRow {
                seq_id: 1,
                first_logical_position: 2,
                query_len: 2,
            },
            PagedRaggedRow {
                seq_id: 2,
                first_logical_position: 5,
                query_len: 3,
            },
        ];
        let (_, lens, cu_seqlens_q, max_context, total_queries) =
            adapter.ragged_attention_inputs(&rows).unwrap();
        assert_eq!(lens.to_int32().unwrap().as_ref(), &[4, 8]);
        assert_eq!(cu_seqlens_q.to_int32().unwrap().as_ref(), &[0, 2, 5]);
        assert_eq!(max_context, 8);
        assert_eq!(total_queries, 5);

        let keys = MxArray::zeros(&[5, 1, 32], Some(DType::Float16)).unwrap();
        let values = MxArray::zeros(&[5, 1, 32], Some(DType::Float16)).unwrap();
        let mut wrong = rows;
        wrong[1].first_logical_position = 4;
        let error = adapter
            .update_keys_values_native_ragged(0, &keys, &values, &wrong)
            .expect_err("B's three-token suffix begins at 5");
        assert!(
            error.contains("sequence 2 position 4") && error.contains("expected 5"),
            "got: {error}"
        );
        adapter
            .update_keys_values_native_ragged(0, &keys, &values, &rows)
            .expect("real ragged slot mapping must write once");
    }

    #[test]
    fn prefix_lookup_once_latch_is_scoped_per_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!("skipping prefix_lookup_once_latch_is_scoped_per_request: Metal unavailable");
            return;
        };
        let prompt = [1, 2, 3, 4];

        adapter.begin_request(11).unwrap();
        adapter.find_cached_prefix(&prompt, &[], 0, false).unwrap();
        adapter.begin_request(22).unwrap();
        adapter.find_cached_prefix(&prompt, &[], 0, false).unwrap();

        adapter.activate_request(11).unwrap();
        assert!(
            adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .unwrap_err()
                .contains("already called"),
            "A's at-most-once latch must survive a switch through B"
        );
        adapter.activate_request(22).unwrap();
        assert!(
            adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .unwrap_err()
                .contains("already called"),
            "B must own an independent at-most-once latch"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_cache_is_scoped_by_request_and_physical_revision() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_cache_is_scoped_by_request_and_physical_revision: Metal unavailable"
            );
            return;
        };

        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.decode_attention_inputs().unwrap();
        let a_ids = adapter.block_table().unwrap().block_ids();
        let a_revision = adapter.block_table().unwrap().physical_revision();
        assert_eq!(
            adapter
                .meta
                .request
                .decode_attention_inputs_cache
                .as_ref()
                .unwrap()
                .token_count,
            4
        );

        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter
            .record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();
        adapter.decode_attention_inputs().unwrap();
        let b_ids = adapter.block_table().unwrap().block_ids();
        assert_ne!(a_ids, b_ids);
        adapter.record_token_for(2, 18).unwrap();
        adapter.decode_attention_inputs().unwrap();
        assert_eq!(
            adapter
                .meta
                .request
                .decode_attention_inputs_cache
                .as_ref()
                .unwrap()
                .token_count,
            9
        );
        let b_ids_after_append = adapter.block_table().unwrap().block_ids();
        let (tables, lens, max_context) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        assert_eq!(tables.shape().unwrap().as_ref(), &[2, 3]);
        assert_eq!(lens.to_int32().unwrap().as_ref(), &[4, 9]);
        assert_eq!(max_context, 9);
        let table_values = tables.to_int32().unwrap();
        assert_eq!(
            table_values.as_ref(),
            &[
                a_ids[0] as i32,
                0,
                0,
                b_ids_after_append[0] as i32,
                b_ids_after_append[1] as i32,
                b_ids_after_append[2] as i32,
            ],
            "A's shorter table must be padded, never replaced by B's physical ids"
        );

        // Query A after B appended across another physical block boundary.
        // A must recover its own row and its own cached metadata, not reuse B's
        // newer token cursor or materialized block table.
        adapter.activate_request(1).unwrap();
        let (_, _, a_block_count) = adapter.decode_attention_inputs().unwrap();
        let a_cache = adapter
            .meta
            .request
            .decode_attention_inputs_cache
            .as_ref()
            .unwrap();
        assert_eq!(a_cache.token_count, 4);
        assert_eq!(a_cache.physical_revision, a_revision);
        assert_eq!(a_cache.block_count, a_block_count);
        assert_eq!(adapter.block_table().unwrap().block_ids(), a_ids);
    }

    /// Calling `register_full_blocks_for_reuse` twice on the same request
    /// must NOT double-incref. With the BlockAllocator-owned cache
    /// reference, even a duplicate call wouldn't permanently elevate
    /// ref_count (same-(block, hash) re-register is a refresh that
    /// stamps nothing and does not incref), but the adapter's idempotency
    /// guard still prevents the re-locking work.
    #[test]
    fn test_register_full_blocks_for_reuse_idempotent_repeat() {
        let allocator = new_allocator(8, 4);
        let initial_free = allocator.lock().unwrap().num_free_blocks();
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_register_full_blocks_for_reuse_idempotent_repeat: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        // After the first registration each freshly-allocated block has
        // ref_count == 2: alloc(1) + cache's logical ref taken by
        // BlockAllocator::register_prefix(1).
        let block_table = adapter.block_table().unwrap();
        let first_blocks: Vec<_> = block_table.blocks().to_vec();
        for b in &first_blocks {
            assert_eq!(
                b.get_ref_count(),
                2,
                "first register: 1 (alloc) + 1 (cache's ref)"
            );
        }

        // Second call must be a no-op: returns 0 and does NOT incref again.
        let registered_again = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered_again, 0, "second register must be a no-op");
        for b in &first_blocks {
            assert_eq!(
                b.get_ref_count(),
                2,
                "second register must NOT bump ref_count"
            );
        }

        // Release the request. Each block decrefs from 2 → 1; they remain
        // pinned in the prefix cache (NOT returned to the free pool) so a
        // future `find_cached_prefix` can hit them.
        let freed = adapter.release_request().unwrap();
        assert_eq!(freed, 2);
        for b in &first_blocks {
            assert_eq!(
                b.get_ref_count(),
                1,
                "after release: ref_count must be exactly 1 (prefix-cache \
                 reference). >1 indicates a leaked reference."
            );
        }
        // The prefix-cache holds 2 blocks → free pool is short by 2.
        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            initial_free - 2,
            "2 blocks pinned in prefix cache; the rest must be free"
        );

        // A fresh adapter on the same allocator must still be able to
        // recover the prefix via `find_cached_prefix`.
        let mut adapter2 = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(1).unwrap();
        let res = adapter2
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(res.blocks.len(), 2);
    }

    /// A prefill's committed blocks register while the request runs (Splash
    /// `Cache::publishCommittedBlocks`): once each, a second pass adds no
    /// cache reference, and the finalize then registers the whole request
    /// as it would alone.
    /// Mutation RB1 (the op sets the registration latch) → red (the
    /// finalize registers nothing new).
    #[test]
    fn committed_blocks_register_once() {
        const BS: u32 = 16;
        let tokens: Vec<u32> = (0..80u32).map(|i| i * 3 + 1).collect();
        let keys = vec![Vec::new(); 5];
        let run = |committed: bool| -> Option<Vec<u32>> {
            let allocator = new_allocator(8, BS);
            let mut adapter = maybe_adapter(Arc::clone(&allocator), BS)?;
            adapter.reset_for_new_request(0).unwrap();
            adapter.allocate_suffix_blocks(80).unwrap();
            adapter.record_tokens(&tokens).unwrap();
            let refs = |adapter: &PagedKVCacheAdapter| -> Vec<u32> {
                adapter
                    .block_table()
                    .unwrap()
                    .blocks()
                    .iter()
                    .map(|block| block.get_ref_count())
                    .collect()
            };
            if committed {
                adapter.register_committed_blocks(48, &keys, 0).unwrap();
                assert_eq!(refs(&adapter), vec![2, 2, 2, 1, 1], "three insertions");
                adapter.register_committed_blocks(52, &keys, 0).unwrap();
                assert_eq!(refs(&adapter), vec![2, 2, 2, 1, 1], "none again");
            }
            adapter
                .register_full_blocks_for_reuse_per_block(&keys, 0)
                .unwrap();
            Some(refs(&adapter))
        };
        let Some(alone) = run(false) else {
            eprintln!("skipping committed_blocks_register_once: Metal unavailable");
            return;
        };
        assert_eq!(alone, vec![2; 5]);
        assert_eq!(run(true).unwrap(), alone);
    }

    /// `release_request` must reset the `already_registered` flag so a
    /// later reset → register cycle on the same adapter actually does the
    /// work (rather than seeing a stale `true` and short-circuiting).
    #[test]
    fn test_release_request_resets_already_registered() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_release_request_resets_already_registered: Metal unavailable");
            return;
        };

        // First request: register, then explicit release.
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);
        adapter.release_request().unwrap();

        // Second request: register must do work again (different tokens
        // so the prefix-cache hit doesn't skew `cached_token_count`).
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter
            .record_tokens(&[100, 101, 102, 103, 104, 105, 106, 107])
            .unwrap();
        let registered_again = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            registered_again, 2,
            "release_request must reset already_registered so the next \
             register actually runs"
        );
        adapter.release_request().unwrap();
    }

    /// `reset_for_new_request` must reset the `already_registered` flag.
    /// This test exercises the auto-release path inside
    /// `reset_for_new_request` (no explicit release between requests).
    #[test]
    fn test_reset_for_new_request_resets_already_registered() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_reset_for_new_request_resets_already_registered: Metal unavailable"
            );
            return;
        };

        // First request: register, then jump straight to a new reset
        // (auto-release path).
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);

        // Reset without explicit release — the prior request is auto-released
        // by reset_for_new_request, and the flag must come back to false.
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter
            .record_tokens(&[200, 201, 202, 203, 204, 205, 206, 207])
            .unwrap();
        let registered_again = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            registered_again, 2,
            "reset_for_new_request must reset already_registered so the \
             next register actually runs"
        );
    }

    /// Regression test for the allocation-pressure / cache-eviction gap:
    /// the adapter must keep making progress when the pool fills up
    /// purely with cache-pinned blocks. With a tiny allocator (2 blocks)
    /// and a large prefix cache, two register-and-release cycles leave
    /// every block pinned by the cache. The next request must succeed
    /// by taking the oldest dead leaf.
    #[test]
    fn test_adapter_can_progress_when_pool_exhausted_by_cache() {
        let allocator = new_allocator(2, 4);
        // Default cache cap is large; both prior cycles' blocks survive.
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_adapter_can_progress_when_pool_exhausted_by_cache: \
                 Metal unavailable"
            );
            return;
        };

        // Cycle 1: register + release for prompt P1. First block held by
        // cache.
        let p1: [u32; 4] = [1, 2, 3, 4];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(p1.len() as u32).unwrap();
        let p1_block_id = adapter.block_table().unwrap().blocks()[0].block_id;
        adapter.record_tokens(&p1).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();

        // Cycle 2: register + release for prompt P2. Second block held
        // by cache. Pool now empty.
        let p2: [u32; 4] = [10, 20, 30, 40];
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(p2.len() as u32).unwrap();
        let p2_block_id = adapter.block_table().unwrap().blocks()[0].block_id;
        adapter.record_tokens(&p2).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();

        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            0,
            "after two cycles both blocks are cache-pinned"
        );
        assert_ne!(p1_block_id, p2_block_id);

        // Cycle 3: a third unique prompt P3. find_cached_prefix misses
        // (P3 hash is not in the cache). allocate_suffix_blocks must
        // succeed by taking the oldest dead leaf (P1's).
        let p3: [u32; 4] = [100, 200, 300, 400];
        adapter.reset_for_new_request(2).unwrap();
        let cached = adapter.find_cached_prefix(&p3, &[], 0, false).unwrap();
        assert_eq!(cached.cached_token_count, 0, "P3 must miss");

        let n_alloc = adapter
            .allocate_suffix_blocks(p3.len() as u32)
            .expect("allocate must succeed by taking the oldest dead leaf");
        assert_eq!(n_alloc, 1, "single 4-token prompt = 1 block");

        // The newly-issued block should be P1's recycled id (P1's leaf
        // carries the oldest stamp).
        let new_block_id = adapter.block_table().unwrap().blocks()[0].block_id;
        assert_eq!(
            new_block_id, p1_block_id,
            "taken block must be P1's (oldest dead leaf)"
        );

        // P2's prefix entry must still resolve — eviction targeted P1
        // alone.
        adapter.record_tokens(&p3).unwrap();
        adapter.release_request().unwrap();

        // Confirm: a fresh adapter looking up P2 still hits.
        let mut adapter2 =
            maybe_adapter(Arc::clone(&allocator), 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(99).unwrap();
        let p2_lookup = adapter2.find_cached_prefix(&p2, &[], 0, false).unwrap();
        assert_eq!(
            p2_lookup.cached_token_count, 4,
            "P2's cache entry must survive eviction of P1"
        );

        // And P1's hash is gone.
        adapter2.release_request().unwrap();
        let mut adapter3 = maybe_adapter(allocator, 4).expect("first pool succeeded; third must");
        adapter3.reset_for_new_request(100).unwrap();
        let p1_lookup = adapter3.find_cached_prefix(&p1, &[], 0, false).unwrap();
        assert_eq!(
            p1_lookup.cached_token_count, 0,
            "P1 was evicted to satisfy allocation; lookup must miss"
        );
    }

    /// `find_cached_prefix` must seed `request_tokens` with the cached
    /// prefix tokens automatically. After a hit, the caller can call
    /// `record_tokens` for ONLY the suffix tokens — the adapter's
    /// internal book-keeping replays the prefix, so
    /// `request_tokens.len() == block_table.num_tokens()` stays an
    /// invariant the adapter maintains rather than a contract the caller
    /// has to remember. Prevents `register_full_blocks_for_reuse` from
    /// publishing a cache entry whose hashed token slice doesn't match
    /// the actual KV contents.
    #[test]
    fn test_find_cached_prefix_seeds_request_tokens() {
        let allocator = new_allocator(16, 4);
        // Pre-populate cache with 2 blocks (8 tokens).
        let prefix_tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &prefix_tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_find_cached_prefix_seeds_request_tokens: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        // 12-token prompt: 8-token cached prefix + 4-token new suffix.
        let mut full_prompt = prefix_tokens.clone();
        full_prompt.extend_from_slice(&[100, 101, 102, 103]);

        let res = adapter
            .find_cached_prefix(&full_prompt, &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8, "two-block prefix hit");
        assert_eq!(res.blocks.len(), 2);

        // Adapter must have seeded `request_tokens` with the 8 cached
        // tokens, and `block_table.num_tokens` must agree.
        assert_eq!(
            adapter.current_token_count(),
            8,
            "find_cached_prefix must seed request_tokens with the cached prefix"
        );
        assert_eq!(
            adapter.block_table().unwrap().num_tokens(),
            8,
            "block_table.num_tokens must agree with seeded request_tokens"
        );

        // Allocate the suffix block and record ONLY the suffix tokens —
        // the caller does NOT need to know to replay the prefix.
        adapter.allocate_suffix_blocks(12).unwrap();
        adapter.record_tokens(&[100, 101, 102, 103]).unwrap();
        assert_eq!(adapter.current_token_count(), 12);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 12);

        // Register succeeds: invariant `request_tokens.len() ==
        // block_table.num_tokens()` holds (12 == 12). Three full blocks
        // (12 tokens / block_size 4) are eligible.
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            registered, 3,
            "12 tokens / block_size 4 = 3 full blocks eligible for registration"
        );
    }

    /// `find_cached_prefix` must reject a second call on the same request.
    /// The first call appends matched prefix blocks to `block_table`; a
    /// second call would re-append the same blocks (producing
    /// `[cached..., cached...]`) and double-incref each block via
    /// `BlockAllocator::lookup_prefix`. The duplicated entries break the
    /// slot-mapping math in `update_keys_values` (`logical_pos /
    /// block_size`), silently routing later suffix writes into the
    /// duplicate prefix block. The guard must fire BEFORE the allocator
    /// lookup so a rejected call leaves no side-effects.
    #[test]
    fn test_find_cached_prefix_rejects_double_call() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_find_cached_prefix_rejects_double_call: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        // First call: cache hit, populates block_table with 2 blocks.
        let first = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(first.cached_token_count, 8);
        assert_eq!(first.blocks.len(), 2);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 2);
        // Each block: 1 (prefix-cache ref) + 1 (this request's lookup) = 2.
        for b in &first.blocks {
            assert_eq!(b.get_ref_count(), 2, "first lookup must incref to 2");
        }

        // Second call: must reject without touching state.
        let res = adapter.find_cached_prefix(&tokens, &[], 0, false);
        assert!(res.is_err(), "second call must error");
        let msg = res.unwrap_err();
        assert!(
            msg.contains("already called"),
            "error must explain double-call: {msg}"
        );

        // Side-effects: rejection must NOT have appended duplicate blocks
        // or double-increfed the existing ones.
        assert_eq!(
            adapter.block_table().unwrap().num_blocks(),
            2,
            "rejected call must not append duplicate blocks"
        );
        for b in &first.blocks {
            assert_eq!(b.get_ref_count(), 2, "rejected call must not double-incref");
        }

        // After release + reset, a fresh lookup is allowed again.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(1).unwrap();
        let again = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            again.cached_token_count, 8,
            "lookup must succeed after reset_for_new_request"
        );
    }

    /// Same re-entrancy guard must fire after a MISS too. A miss leaves the
    /// block_table empty (num_blocks == 0), so a guard keyed solely to
    /// num_blocks would accept a second lookup and could graft cached
    /// blocks (registered by another request between the two calls) into a
    /// request whose miss path already started.
    #[test]
    fn test_find_cached_prefix_rejects_double_call_after_miss() {
        let allocator = new_allocator(8, 4);
        // No seed → first call misses.

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_rejects_double_call_after_miss: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        let first = adapter
            .find_cached_prefix(&[1, 2, 3, 4], &[], 0, false)
            .unwrap();
        assert_eq!(first.cached_token_count, 0, "must miss");
        assert!(first.blocks.is_empty());
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 0);

        // Second call must reject even though block_table is still empty.
        let res = adapter.find_cached_prefix(&[1, 2, 3, 4], &[], 0, false);
        assert!(res.is_err(), "second call after miss must error");
        let msg = res.unwrap_err();
        assert!(
            msg.contains("already called"),
            "error must explain double-call after miss: {msg}"
        );
    }

    // ------------------------ update_keys_values ------------------------

    /// Build a 3-D zero-filled `MxArray` of bf16 with the requested
    /// num_tokens dimension. Helper for the error-path tests below.
    fn dummy_kv(num_tokens: i64, num_kv_heads: i64, head_size: i64) -> MxArray {
        dummy_kv_with_dtype(
            num_tokens,
            num_kv_heads,
            head_size,
            crate::array::DType::BFloat16,
        )
    }

    fn dummy_kv_with_dtype(
        num_tokens: i64,
        num_kv_heads: i64,
        head_size: i64,
        dtype: crate::array::DType,
    ) -> MxArray {
        MxArray::zeros(&[num_tokens, num_kv_heads, head_size], Some(dtype)).expect("zeros")
    }

    /// `update_keys_values` must reject calls before any request is
    /// active. Otherwise we would compute slot indices against a
    /// missing block_table and panic.
    #[test]
    fn test_update_keys_values_no_active_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_no_active_request: Metal unavailable");
            return;
        };
        let k = dummy_kv(1, 1, 32);
        let v = dummy_kv(1, 1, 32);
        let res = adapter.update_keys_values_native(0, &k, &v, 0);
        assert!(res.is_err(), "expected error before reset_for_new_request");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("reset_for_new_request") || msg.contains("no active request"),
            "error must mention missing request, got: {msg}"
        );
    }

    /// Out-of-range `layer_idx` must return a descriptive error rather
    /// than triggering UB inside the kernel.
    #[test]
    fn test_update_keys_values_layer_out_of_bounds() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_layer_out_of_bounds: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let k = dummy_kv(4, 1, 32);
        let v = dummy_kv(4, 1, 32);
        // Pool was constructed with num_layers = 2; 99 is far out of range.
        let res = adapter.update_keys_values_native(99, &k, &v, 0);
        assert!(res.is_err(), "expected layer_idx OOB error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_idx") || msg.contains("out of range"),
            "error must mention layer_idx, got: {msg}"
        );
    }

    /// Mismatched leading dim between `keys` and `values` must error.
    #[test]
    fn test_update_keys_values_shape_mismatch() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_shape_mismatch: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let k = dummy_kv(4, 1, 32);
        let v = dummy_kv(3, 1, 32); // wrong num_tokens
        let res = adapter.update_keys_values_native(0, &k, &v, 0);
        assert!(res.is_err(), "expected shape mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("disagree on num_tokens") || msg.contains("num_tokens"),
            "error must mention num_tokens mismatch, got: {msg}"
        );
    }

    /// `first_logical_position` must align with the recorded suffix.
    /// Otherwise the chunk would be written to the wrong slots.
    #[test]
    fn test_update_keys_values_misaligned_first_position() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping test_update_keys_values_misaligned_first_position: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[10, 11, 12, 13]).unwrap();
        let k = dummy_kv_with_dtype(4, 1, 32, crate::array::DType::Float16);
        let v = dummy_kv_with_dtype(4, 1, 32, crate::array::DType::Float16);
        // Correct value is current(4) - num_tokens(4) = 0. Pass 7 to force misalignment.
        let res = adapter.update_keys_values_native(0, &k, &v, 7);
        assert!(res.is_err(), "expected alignment error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("first_logical_position") || msg.contains("align"),
            "error must mention alignment, got: {msg}"
        );
    }

    /// Pure CPU correctness check on the slot-mapping encoding. The
    /// kernel reads `block_idx = slot / block_size` and
    /// `offset = slot % block_size`, so the entry at logical position
    /// `p` must equal `block_id_at(p / B) * B + (p % B)` where the
    /// `block_id_at` lookup goes through the request's block_table.
    /// Verifying this against an explicit table lets us catch any future
    /// drift in either the kernel or the encoding.
    #[test]
    fn test_update_keys_values_slot_mapping_encoding() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_slot_mapping_encoding: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Allocate 3 blocks (12 slots) and record 12 tokens.
        adapter.allocate_suffix_blocks(12).unwrap();
        adapter
            .record_tokens(&(0u32..12).collect::<Vec<_>>())
            .unwrap();

        // Snapshot the actual block ids the allocator handed out.
        let block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(block_ids.len(), 3);

        let slots = adapter.build_slot_mapping(0, 12).expect("slot mapping");
        assert_eq!(slots.len(), 12);
        for p in 0..12u32 {
            let expected = block_ids[(p / 4) as usize] as i64 * 4 + (p % 4) as i64;
            assert_eq!(
                slots[p as usize],
                expected,
                "slot at position {p} must encode (block_id={}, offset={}) as block_id*B+offset",
                block_ids[(p / 4) as usize],
                p % 4
            );
        }
    }

    /// `build_slot_mapping` must reject positions beyond the allocated
    /// block table — the caller forgot to allocate enough suffix blocks.
    /// Catches the silently-overflow-into-junk-slot bug at the boundary.
    #[test]
    fn test_update_keys_values_slot_mapping_out_of_range() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping test_update_keys_values_slot_mapping_out_of_range: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Allocate ONE block (4 slots) and try to map 5 positions.
        adapter.allocate_suffix_blocks(4).unwrap();
        let res = adapter.build_slot_mapping(0, 5);
        assert!(res.is_err(), "expected out-of-range error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("no allocated block") || msg.contains("allocate more"),
            "error must hint at missing allocation, got: {msg}"
        );
    }

    /// CPU-only `PagedAttentionConfig` matching `maybe_test_pool` shape:
    /// `num_kv_heads = 1`, `head_size = 32`. No allocation, no Metal —
    /// safe to use in any environment. Used by the `validate_kv_input`
    /// rejection tests so they can run without `MetalState::get()`.
    fn validation_test_config() -> mlx_paged_attn::PagedAttentionConfig {
        mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 32,
            num_layers: 2,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        }
    }

    /// Build a `KvTensorMeta` literal — the CPU-only descriptor consumed
    /// by `validate_kv_input`. No `MxArray` construction, no MLX runtime,
    /// safe to call inside sandboxes that abort on foreign exceptions.
    fn meta(num_tokens: i64, num_kv_heads: i64, head_size: i64, dtype: DType) -> KvTensorMeta {
        KvTensorMeta {
            ndim: 3,
            shape: vec![num_tokens, num_kv_heads, head_size],
            dtype,
        }
    }

    /// `validate_kv_input` must reject keys whose dim 1 does not match the
    /// pool config's `num_kv_heads`. The kernel re-derives strides from
    /// `num_kv_heads * head_size`; an inner-dim mismatch would walk past
    /// the end of the input buffer and read garbage on the GPU.
    ///
    /// CPU-only (no `MxArray`, no `LayerKVPool`, no Metal, no MLX C++
    /// runtime) so the rejection path is covered on every platform —
    /// `update_keys_values` extracts the same metadata and routes through
    /// `validate_kv_input` for exactly this check.
    #[test]
    fn test_update_keys_values_rejects_wrong_num_kv_heads() {
        let cfg = validation_test_config();
        // Pass 4 KV heads instead of 1.
        let k = meta(4, 4, 32, DType::BFloat16);
        let v = meta(4, 4, 32, DType::BFloat16);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected num_kv_heads mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("num_kv_heads"),
            "error must mention num_kv_heads, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject keys whose dim 2 does not match the
    /// pool config's `head_size`. Same OOB-read hazard as the
    /// num_kv_heads case. CPU-only.
    #[test]
    fn test_update_keys_values_rejects_wrong_head_size() {
        let cfg = validation_test_config();
        // Pass head_size = 16 instead of 32.
        let k = meta(4, 1, 16, DType::BFloat16);
        let v = meta(4, 1, 16, DType::BFloat16);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected head_size mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("head_size"),
            "error must mention head_size, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject keys/values whose dtypes disagree.
    /// The kernel templates on a single `KV_T`, so passing distinct
    /// dtypes would silently reinterpret one of the buffers (e.g. read
    /// F32 bytes as F16, garbage cache). CPU-only.
    #[test]
    fn test_update_keys_values_rejects_keys_values_dtype_mismatch() {
        let cfg = validation_test_config();
        let k = meta(4, 1, 32, DType::Float16);
        let v = meta(4, 1, 32, DType::BFloat16);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected dtype mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("dtype"),
            "error must mention dtype mismatch, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject Float32 K/V input. `LayerKVPool`
    /// allocates 2-byte bf16/f16 buffers (mirroring
    /// `CacheEngine::initialize`); routing F32 K/V through `write_kv`
    /// would dispatch `reshape_and_cache_kv_float_cache_float` against a
    /// half-sized buffer, silently corrupting the cache or writing
    /// out-of-bounds on the GPU. CPU-only.
    #[test]
    fn test_update_keys_values_rejects_float32_input() {
        let cfg = validation_test_config();
        let k = meta(4, 1, 32, DType::Float32);
        let v = meta(4, 1, 32, DType::Float32);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected Float32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("Float32") && msg.contains("not supported"),
            "error must mention Float32 unsupported, got: {msg}"
        );
        assert!(
            msg.contains("Float16") && msg.contains("BFloat16"),
            "error must list supported dtypes, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject other unsupported (non-2-byte)
    /// dtypes too — e.g. integer types, Float64. We pick `Int32` which
    /// shares the 4-byte element width of Float32 and would similarly
    /// overflow the 2-byte pool buffers. CPU-only.
    #[test]
    fn test_update_keys_values_rejects_int32_input() {
        let cfg = validation_test_config();
        let k = meta(4, 1, 32, DType::Int32);
        let v = meta(4, 1, 32, DType::Int32);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected Int32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("not supported"),
            "error must mention unsupported dtype, got: {msg}"
        );
    }

    /// Happy-path Metal dispatch on a tiny pool. The block id for the
    /// freshly allocated request is recorded, then we write 2 tokens at
    /// logical positions 0 and 1 of layer 0. We can't read back the K/V
    /// payload (paged_attention gather is out of scope) but the kernel
    /// dispatch must succeed without error.
    ///
    /// Uses a real `LayerKVPool` (production constructor) to exercise
    /// the whole path including buffer allocation, dtype routing, and
    /// kernel name lookup. Skipped on non-macOS (Metal only).
    #[cfg(target_os = "macos")]
    #[test]
    fn test_update_keys_values_writes_succeed_on_metal() {
        // Production path: validated config (block_size 8, head_size 64).
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                // Headless CI / VMs without Metal: skip rather than fail.
                eprintln!("Skipping test_update_keys_values_writes_succeed_on_metal: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(42).unwrap();
        adapter.allocate_suffix_blocks(2).unwrap();
        adapter.record_tokens(&[7, 9]).unwrap();

        // Float16 input + Float16 cache: instantiated by the metal source as
        // `reshape_and_cache_kv_half_cache_half`.
        let k = dummy_kv_with_dtype(2, 1, 64, crate::array::DType::Float16);
        let v = dummy_kv_with_dtype(2, 1, 64, crate::array::DType::Float16);
        // Force materialization so the Metal buffer is real before we
        // dispatch the cache write.
        k.eval();
        v.eval();

        let res = adapter
            .update_keys_values_native(0, &k, &v, 0)
            .and_then(|()| adapter.eval_pending_pool_writes());
        match res {
            Ok(()) => {}
            Err(e) => {
                // Some macOS sandboxed CI environments lack Metal — accept
                // the explicit "Metal GPU not available" error as a skip.
                assert!(
                    e.contains("Metal GPU not available"),
                    "unexpected error from update_keys_values_native: {e}"
                );
            }
        }
    }

    /// BF16 happy-path Metal dispatch. Qwen3.5 — the largest model in this
    /// codebase — runs in BF16 in production, so the BF16 input route MUST
    /// route to the `reshape_and_cache_kv_bfloat16_t_cache_bfloat16_t`
    /// kernel rather than failing kernel-name lookup. Graceful skip if
    /// Metal isn't available (CI / sandboxed VMs).
    #[cfg(target_os = "macos")]
    #[test]
    fn test_update_keys_values_writes_succeed_on_metal_bf16() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        // BF16 cache to match the BF16 K/V input below (post-cache_dtype-fix
        // routing: the pool's recorded cache dtype determines the kernel-name
        // template, NOT a re-derivation from the input dtype).
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("Skipping test_update_keys_values_writes_succeed_on_metal_bf16: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(43).unwrap();
        adapter.allocate_suffix_blocks(2).unwrap();
        adapter.record_tokens(&[1, 2]).unwrap();

        let k = dummy_kv_with_dtype(2, 1, 64, crate::array::DType::BFloat16);
        let v = dummy_kv_with_dtype(2, 1, 64, crate::array::DType::BFloat16);
        k.eval();
        v.eval();

        let res = adapter
            .update_keys_values_native(0, &k, &v, 0)
            .and_then(|()| adapter.eval_pending_pool_writes());
        match res {
            Ok(()) => {}
            Err(e) => {
                assert!(
                    e.contains("Metal GPU not available"),
                    "unexpected error from update_keys_values_native (BF16): {e}"
                );
            }
        }
    }

    // ------------------------ gather_kv_for_decode ------------------------
    //
    // Validation tests use the CPU-only `validate_query_input` helper so the
    // rejection paths run on any platform (no Metal, no MLX runtime, no
    // `MxArray::zeros`). The single happy-path Metal dispatch test gracefully
    // skips when no Metal device is present (CI VMs / sandboxes).

    /// Build a `KvTensorMeta` for a queries tensor of the given shape +
    /// dtype. Mirrors the `meta` helper used by `validate_kv_input` tests.
    fn q_meta(num_seqs: i64, num_query_heads: i64, head_size: i64, dtype: DType) -> KvTensorMeta {
        KvTensorMeta {
            ndim: 3,
            shape: vec![num_seqs, num_query_heads, head_size],
            dtype,
        }
    }

    /// `validate_query_input` must reject queries with the wrong rank. The
    /// kernel re-derives strides assuming a 3-D layout; a 2-D query would
    /// silently underflow stride math.
    #[test]
    fn test_gather_kv_rejects_wrong_rank() {
        let cfg = validation_test_config();
        let bad = KvTensorMeta {
            ndim: 2,
            shape: vec![1, 32],
            dtype: DType::Float16,
        };
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected rank rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("ndim") || msg.contains("3-D"),
            "error must mention rank, got: {msg}"
        );
    }

    /// `validate_query_input` must reject queries whose leading dim != 1.
    /// The adapter is per-request (single sequence); multi-seq batching is
    /// out of scope.
    #[test]
    fn test_gather_kv_rejects_wrong_leading_dim() {
        let cfg = validation_test_config();
        let bad = q_meta(2, 4, 32, DType::Float16);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected leading-dim rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("shape_at(0)") || msg.contains("expected 1"),
            "error must mention leading dim mismatch, got: {msg}"
        );
    }

    /// `validate_query_input` must reject queries whose innermost dim does
    /// not match the pool's head_size. Same OOB-read hazard as the K/V
    /// validation case.
    #[test]
    fn test_gather_kv_rejects_wrong_head_size() {
        let cfg = validation_test_config();
        // Pool head_size = 32 (from `validation_test_config`); pass 16.
        let bad = q_meta(1, 4, 16, DType::Float16);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected head_size rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("head_size"),
            "error must mention head_size, got: {msg}"
        );
    }

    /// `validate_query_input` must reject zero query heads — kernel dispatch
    /// would then have num_heads=0 and skip all work.
    #[test]
    fn test_gather_kv_rejects_zero_query_heads() {
        let cfg = validation_test_config();
        let bad = q_meta(1, 0, 32, DType::Float16);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected zero-heads rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("shape_at(1)") || msg.contains("at least one"),
            "error must mention zero heads, got: {msg}"
        );
    }

    /// `validate_query_input` must reject Float32 / Int32 query inputs.
    /// The kernel io_type template is fixed at half-precision; routing
    /// 4-byte elements would silently corrupt the read.
    #[test]
    fn test_gather_kv_rejects_unsupported_dtype_float32() {
        let cfg = validation_test_config();
        let bad = q_meta(1, 4, 32, DType::Float32);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected Float32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("not supported") && msg.contains("Float32"),
            "error must mention Float32 unsupported, got: {msg}"
        );
    }

    #[test]
    fn test_gather_kv_rejects_unsupported_dtype_int32() {
        let cfg = validation_test_config();
        let bad = q_meta(1, 4, 32, DType::Int32);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected Int32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("not supported"),
            "error must mention unsupported, got: {msg}"
        );
    }

    /// `validate_query_input` must reject layer_idx beyond `num_layers`.
    /// Triggers the same descriptive error as the runtime layer-OOB check.
    #[test]
    fn test_gather_kv_rejects_layer_idx_out_of_range() {
        let cfg = validation_test_config();
        let q = q_meta(1, 4, 32, DType::Float16);
        // Pool created with num_layers = 2; layer_idx = 5 is out of range.
        let res = validate_query_input(&q, &cfg, 2, 5);
        assert!(res.is_err(), "expected layer_idx OOB rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_idx"),
            "error must mention layer_idx, got: {msg}"
        );
    }

    /// `validate_query_input` must accept Float16 and BFloat16 (the kernel
    /// io_type is half-precision in the existing routing). Belt-and-suspenders
    /// check that we don't accidentally over-restrict the dtype gate.
    #[test]
    fn test_gather_kv_accepts_half_precision() {
        let cfg = validation_test_config();
        let f16 = q_meta(1, 4, 32, DType::Float16);
        assert!(
            validate_query_input(&f16, &cfg, 2, 0).is_ok(),
            "Float16 must pass"
        );
        let bf16 = q_meta(1, 4, 32, DType::BFloat16);
        assert!(
            validate_query_input(&bf16, &cfg, 2, 0).is_ok(),
            "BFloat16 must pass"
        );
    }

    /// `gather_kv_for_decode` must reject calls before any request is active.
    /// The early return fires before any layer / metal access — uses the
    /// validation-test pool (graceful skip on no-Metal hosts).
    #[test]
    fn test_gather_kv_no_active_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_gather_kv_no_active_request: Metal unavailable");
            return;
        };
        // Float16 zeros so this never reaches the kernel anyway, but the
        // active-request guard fires first.
        let q = MxArray::zeros(&[1, 1, 32], Some(DType::Float16)).expect("zeros");
        let res = adapter.gather_kv_for_decode_graph(0, &q, 0.5, 1.0);
        assert!(res.is_err(), "expected error before reset_for_new_request");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("reset_for_new_request"),
            "error must mention missing request, got: {msg}"
        );
    }

    /// `gather_kv_for_decode` must reject calls before any tokens have been
    /// recorded (`block_table.num_tokens() == 0`). Attending to nothing
    /// would dispatch a zero-context kernel and produce garbage.
    #[test]
    fn test_gather_kv_zero_tokens() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_gather_kv_zero_tokens: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        // Note: NO record_tokens here.
        let q = MxArray::zeros(&[1, 1, 32], Some(DType::Float16)).expect("zeros");
        let res = adapter.gather_kv_for_decode_graph(0, &q, 0.5, 1.0);
        assert!(res.is_err(), "expected error when num_tokens == 0");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("any tokens recorded") || msg.contains("tokens"),
            "error must mention zero-tokens, got: {msg}"
        );
    }

    /// Pure-CPU correctness check on the block-id marshalling. Build a
    /// `SequenceBlockTable` with three blocks whose `block_id`s are
    /// `[42, 3, 17]` and assert the produced `Vec<i32>` is `[42, 3, 17]`
    /// in the same order. Catches signed-cast / endianness / order bugs
    /// without needing Metal — `BlockAllocator` allocates on a CPU-only
    /// path so `new_allocator` works in any sandbox.
    #[test]
    fn test_gather_kv_block_table_marshalling() {
        // BlockAllocator hands out blocks with monotonically-increasing
        // `block_id`s starting from 0. To get a non-monotonic order
        // [42, 3, 17] we'd have to instantiate `PhysicalBlock` directly,
        // but only `BlockAllocator` can. Instead allocate enough blocks
        // and pick a non-monotonic subset — that still exercises the
        // ordering: marshalled vec must match the table's iteration
        // order verbatim.
        let allocator = new_allocator(64, 4);
        let mut table = SequenceBlockTable::new(0, 4);

        // Allocate 64 blocks, free all but the ones we want.
        let mut all = Vec::with_capacity(64);
        {
            let mut g = allocator.lock().unwrap();
            for _ in 0..64 {
                all.push(g.allocate().expect("alloc"));
            }
        }
        // Pick blocks 42, 3, 17 in that order and add to the table.
        // Each `Arc<PhysicalBlock>` here has block_id == its index in
        // the allocator's free list because allocate() returns IDs in
        // numerical order from a fresh allocator.
        let want = [42u32, 3, 17];
        for &idx in &want {
            let block = Arc::clone(&all[idx as usize]);
            assert_eq!(
                block.block_id, idx,
                "fresh allocator hands out IDs 0..N in order"
            );
            table.add_block(block);
        }

        let marshalled = build_decode_block_ids(&table, 0);
        assert_eq!(
            marshalled,
            vec![42i32, 3, 17],
            "marshalling must preserve table iteration order, with u32 → i32 cast"
        );
        assert_eq!(
            build_decode_block_ids(&table, 1),
            vec![3i32, 17],
            "a sliding read starts at its first retained block"
        );
    }

    /// Both decode routes (graph-native and raw) take their table start and
    /// context length from `decode_read_span`: whole blocks before a sliding
    /// window are dropped, the partial page stays for the kernel's mask, and
    /// full-attention groups always start at block 0.
    #[test]
    fn decode_read_span_drops_whole_blocks_before_the_window() {
        // (context, window, block size) -> (first block, visible tokens)
        for (context, window, block_size, expected) in [
            (4_015, 0, 16, (0, 4_015)),
            (4_015, 512, 16, (218, 527)),
            (4_016, 512, 16, (219, 512)),
            (512, 512, 16, (0, 512)),
            (100, 512, 16, (0, 100)),
            (48, 16, 8, (4, 16)),
            (49, 16, 8, (4, 17)),
        ] {
            assert_eq!(
                decode_read_span(context, window, block_size),
                expected,
                "context={context} window={window} block_size={block_size}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_reuses_same_token_and_splits_cursor_lifetime() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_reuses_same_token_and_splits_cursor_lifetime: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1]).unwrap();

        let (block_1, seq_1, count_1) = adapter.decode_attention_inputs().unwrap();
        let revision = adapter.block_table().unwrap().physical_revision();
        let (block_1_again, seq_1_again, count_1_again) =
            adapter.decode_attention_inputs().unwrap();
        assert_eq!(block_1.as_raw_ptr(), block_1_again.as_raw_ptr());
        assert_eq!(seq_1.as_raw_ptr(), seq_1_again.as_raw_ptr());
        assert_eq!(count_1, count_1_again);

        adapter.record_tokens(&[2]).unwrap();
        let (block_2, seq_2, count_2) = adapter.decode_attention_inputs().unwrap();
        assert_eq!(adapter.block_table().unwrap().physical_revision(), revision);
        assert_eq!(block_1.as_raw_ptr(), block_2.as_raw_ptr());
        assert_ne!(
            seq_1.as_raw_ptr(),
            seq_2.as_raw_ptr(),
            "cursor advancement must replace, never mutate, seq_lens storage"
        );
        assert_eq!(seq_1.item_at_int32(0).unwrap(), 1);
        assert_eq!(seq_2.item_at_int32(0).unwrap(), 2);
        assert_eq!(count_1, count_2);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_rebuilds_at_lazy_block_boundary() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_rebuilds_at_lazy_block_boundary: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let (one_block, old_seq, old_count) = adapter.decode_attention_inputs().unwrap();
        let old_revision = adapter.block_table().unwrap().physical_revision();

        adapter.record_tokens(&[5]).unwrap();
        let (two_blocks, new_seq, new_count) = adapter.decode_attention_inputs().unwrap();
        assert_eq!(old_count, 1);
        assert_eq!(new_count, 2);
        assert_ne!(
            adapter.block_table().unwrap().physical_revision(),
            old_revision
        );
        assert_ne!(one_block.as_raw_ptr(), two_blocks.as_raw_ptr());
        assert_ne!(old_seq.as_raw_ptr(), new_seq.as_raw_ptr());
        assert_eq!(new_seq.item_at_int32(0).unwrap(), 5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_rollback_retry_keeps_physical_table() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_rollback_retry_keeps_physical_table: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.record_tokens(&[5]).unwrap();
        let (grown_table, seq_5, grown_count) = adapter.decode_attention_inputs().unwrap();
        let grown_revision = adapter.block_table().unwrap().physical_revision();

        adapter.rollback_last_tokens(1).unwrap();
        let (rolled_back_table, seq_4, rolled_back_count) =
            adapter.decode_attention_inputs().unwrap();
        assert_eq!(
            adapter.block_table().unwrap().physical_revision(),
            grown_revision
        );
        assert_eq!(grown_count, 2, "lazy growth retains the second block");
        assert_eq!(rolled_back_count, grown_count);
        assert_eq!(grown_table.as_raw_ptr(), rolled_back_table.as_raw_ptr());
        assert_ne!(seq_5.as_raw_ptr(), seq_4.as_raw_ptr());
        assert_eq!(seq_4.item_at_int32(0).unwrap(), 4);

        adapter.record_tokens(&[5]).unwrap();
        let (retry_table, retry_seq, retry_count) = adapter.decode_attention_inputs().unwrap();
        assert_eq!(
            adapter.block_table().unwrap().physical_revision(),
            grown_revision
        );
        assert_eq!(retry_count, grown_count);
        assert_eq!(grown_table.as_raw_ptr(), retry_table.as_raw_ptr());
        assert_ne!(seq_4.as_raw_ptr(), retry_seq.as_raw_ptr());
        assert_eq!(retry_seq.item_at_int32(0).unwrap(), 5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_physical_replacement_invalidates_block_array() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping decode_metadata_physical_replacement_invalidates_block_array: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let (old_table_array, _, _) = adapter.decode_attention_inputs().unwrap();
        let old_id = old_table_array.item_at_int32(0).unwrap();
        let old_revision = adapter.block_table().unwrap().physical_revision();

        let replacement = allocator.lock().unwrap().allocate().unwrap();
        let replacement_id = replacement.block_id as i32;
        let old_block = adapter.block_table().unwrap().blocks()[0].clone();
        assert!(
            adapter
                .block_table
                .as_mut()
                .unwrap()
                .replace_block(0, replacement)
        );
        allocator.lock().unwrap().free(old_block);

        let (new_table_array, _, _) = adapter.decode_attention_inputs().unwrap();
        assert_ne!(
            adapter.block_table().unwrap().physical_revision(),
            old_revision
        );
        assert_ne!(old_table_array.as_raw_ptr(), new_table_array.as_raw_ptr());
        assert_ne!(old_id, replacement_id);
        assert_eq!(new_table_array.item_at_int32(0).unwrap(), replacement_id);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_reset_release_and_prefix_restore_never_reuse_stale_arrays() {
        let allocator = new_allocator(8, 4);
        let Some(pool) = maybe_test_pool(8, 4) else {
            eprintln!(
                "skipping decode_metadata_reset_release_and_prefix_restore_never_reuse_stale_arrays: \
                 Metal unavailable"
            );
            return;
        };
        let mut adapter =
            PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4).unwrap();
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let (first_request_table, _, _) = adapter.decode_attention_inputs().unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();
        assert!(adapter.meta.request.decode_attention_inputs_cache.is_none());

        adapter.reset_for_new_request(1).unwrap();
        let prefix = adapter
            .find_cached_prefix(&tokens, &[], 0, false)
            .expect("restore registered prefix");
        assert_eq!(prefix.cached_token_count, tokens.len() as u32);
        let (restored_table, restored_seq, restored_count) =
            adapter.decode_attention_inputs().unwrap();
        assert_eq!(restored_count, 2);
        assert_eq!(restored_seq.item_at_int32(0).unwrap(), tokens.len() as i32);
        assert_ne!(
            first_request_table.as_raw_ptr(),
            restored_table.as_raw_ptr(),
            "a new SequenceBlockTable must rematerialize even when IDs/revision match"
        );
    }

    /// Focused decode-metadata benchmark for the long-context, five-global-layer
    /// Gemma4 hot path. The first measurement calls the metadata builder five
    /// times at one token position (one call per global layer). The second
    /// advances the sequence one token at a time while the physical block table
    /// remains unchanged, then repeats the same five-layer fanout.
    ///
    /// Run with:
    /// `cargo test --release -p mlx-core --lib transformer::paged_kv_cache_adapter::tests::benchmark_decode_attention_metadata_cache -- --ignored --exact --nocapture`
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "long-context metadata microbenchmark"]
    fn benchmark_decode_attention_metadata_cache() {
        use std::hint::black_box;
        use std::time::Instant;

        const BLOCK_SIZE: u32 = 16;
        const NUM_BLOCKS: u32 = 5_738;
        const GLOBAL_LAYERS: usize = 5;
        const SAME_TOKEN_ROUNDS: usize = 1_000;
        const ADVANCE_TOKENS: usize = 128;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(NUM_BLOCKS * BLOCK_SIZE),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping benchmark_decode_attention_metadata_cache: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            NUM_BLOCKS, NUM_BLOCKS, BLOCK_SIZE,
        )));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE).expect("adapter");
        adapter.reset_for_new_request(0).expect("reset");
        adapter
            .allocate_suffix_blocks(NUM_BLOCKS * BLOCK_SIZE)
            .expect("allocate long-context table");
        let initial_tokens = NUM_BLOCKS * BLOCK_SIZE - ADVANCE_TOKENS as u32;
        adapter
            .record_tokens(&vec![1; initial_tokens as usize])
            .expect("record initial context");
        black_box(
            adapter
                .decode_attention_inputs()
                .expect("warm metadata cache"),
        );

        let same_token_started = Instant::now();
        for _ in 0..SAME_TOKEN_ROUNDS {
            for _ in 0..GLOBAL_LAYERS {
                black_box(
                    adapter
                        .decode_attention_inputs()
                        .expect("same-token metadata"),
                );
            }
        }
        let same_token_elapsed = same_token_started.elapsed();

        let advancing_started = Instant::now();
        for token in 0..ADVANCE_TOKENS {
            adapter
                .record_tokens(&[token as u32])
                .expect("advance decode cursor");
            for _ in 0..GLOBAL_LAYERS {
                black_box(
                    adapter
                        .decode_attention_inputs()
                        .expect("advancing metadata"),
                );
            }
        }
        let advancing_elapsed = advancing_started.elapsed();

        eprintln!(
            "decode_attention_metadata_bench blocks={NUM_BLOCKS} same_token_calls={} \
             same_token_total_ms={:.3} same_token_us_per_call={:.3} \
             advancing_tokens={ADVANCE_TOKENS} advancing_total_ms={:.3} \
             advancing_us_per_token={:.3}",
            SAME_TOKEN_ROUNDS * GLOBAL_LAYERS,
            same_token_elapsed.as_secs_f64() * 1_000.0,
            same_token_elapsed.as_secs_f64() * 1_000_000.0
                / (SAME_TOKEN_ROUNDS * GLOBAL_LAYERS) as f64,
            advancing_elapsed.as_secs_f64() * 1_000.0,
            advancing_elapsed.as_secs_f64() * 1_000_000.0 / ADVANCE_TOKENS as f64,
        );
    }

    /// Release-only microbenchmark for the Gemma4 decode write fanout: one
    /// token is written into each of five full-attention layer pools, then the
    /// resulting graph is drained before the next token. This keeps the
    /// factory/scheduling cost separate from the Metal drain while also
    /// reporting the end-to-end total that decides whether a candidate is
    /// worth keeping.
    ///
    /// Run with:
    /// `cargo test --release -p mlx-core --lib transformer::paged_kv_cache_adapter::tests::benchmark_single_token_paged_kv_write_factory -- --ignored --exact --nocapture`
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "single-token paged KV write microbenchmark"]
    fn benchmark_single_token_paged_kv_write_factory() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        const BLOCK_SIZE: u32 = 16;
        const NUM_BLOCKS: u32 = 16;
        const GLOBAL_LAYERS: u32 = 5;
        const NUM_KV_HEADS: usize = 2;
        const HEAD_SIZE: usize = 512;
        const WARM_TOKENS: u32 = 16;
        const MEASURED_TOKENS: u32 = 128;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_size: HEAD_SIZE as u32,
            num_layers: GLOBAL_LAYERS,
            gpu_memory_mb: 256,
            max_seq_len: Some(NUM_BLOCKS * BLOCK_SIZE),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping benchmark_single_token_paged_kv_write_factory: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            NUM_BLOCKS, NUM_BLOCKS, BLOCK_SIZE,
        )));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE).expect("adapter");
        let element_count = NUM_KV_HEADS * HEAD_SIZE;
        let keys = MxArray::from_bfloat16(
            &vec![0u16; element_count],
            &[1, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
        )
        .expect("keys");
        let values = MxArray::from_bfloat16(
            &vec![0u16; element_count],
            &[1, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
        )
        .expect("values");

        // Pay one-time graph, Metal pipeline, and pool-view initialization
        // outside the measurement. Drain every token, matching autoregressive
        // decode rather than building an artificial many-token write chain.
        adapter.reset_for_new_request(0).expect("warm reset");
        for token_position in 0..WARM_TOKENS {
            adapter
                .record_tokens(&[token_position])
                .expect("warm record token");
            for layer_idx in 0..GLOBAL_LAYERS {
                adapter
                    .update_keys_values_native(black_box(layer_idx), &keys, &values, token_position)
                    .expect("warm paged KV write");
            }
            adapter
                .eval_pending_pool_writes()
                .expect("warm paged KV drain");
        }
        adapter.release_request().expect("release warm request");

        adapter.reset_for_new_request(1).expect("measured reset");
        let total_started = Instant::now();
        let mut factory_schedule_elapsed = Duration::ZERO;
        let mut drain_elapsed = Duration::ZERO;
        for token_position in 0..MEASURED_TOKENS {
            adapter
                .record_tokens(&[token_position])
                .expect("measured record token");

            let factory_schedule_started = Instant::now();
            for layer_idx in 0..GLOBAL_LAYERS {
                adapter
                    .update_keys_values_native(black_box(layer_idx), &keys, &values, token_position)
                    .expect("measured paged KV write");
            }
            factory_schedule_elapsed += factory_schedule_started.elapsed();

            let drain_started = Instant::now();
            adapter
                .eval_pending_pool_writes()
                .expect("measured paged KV drain");
            drain_elapsed += drain_started.elapsed();
        }
        let total_elapsed = total_started.elapsed();
        adapter.release_request().expect("release measured request");

        eprintln!(
            "single_token_paged_kv_write_bench tokens={MEASURED_TOKENS} \
             global_layers={GLOBAL_LAYERS} factory_schedule_total_ms={:.3} \
             factory_schedule_us_per_token={:.3} drain_total_ms={:.3} \
             drain_us_per_token={:.3} total_ms={:.3} total_us_per_token={:.3}",
            factory_schedule_elapsed.as_secs_f64() * 1_000.0,
            factory_schedule_elapsed.as_secs_f64() * 1_000_000.0 / MEASURED_TOKENS as f64,
            drain_elapsed.as_secs_f64() * 1_000.0,
            drain_elapsed.as_secs_f64() * 1_000_000.0 / MEASURED_TOKENS as f64,
            total_elapsed.as_secs_f64() * 1_000.0,
            total_elapsed.as_secs_f64() * 1_000_000.0 / MEASURED_TOKENS as f64,
        );
    }

    #[test]
    fn test_prefill_block_table_marshalling_truncates_to_required_prefix() {
        let allocator = new_allocator(64, 4);
        let mut table = SequenceBlockTable::new(0, 4);

        let mut all = Vec::with_capacity(64);
        {
            let mut g = allocator.lock().unwrap();
            for _ in 0..64 {
                all.push(g.allocate().expect("alloc"));
            }
        }
        let want = [42u32, 3, 17, 5];
        for &idx in &want {
            let block = Arc::clone(&all[idx as usize]);
            table.add_block(block);
        }
        table.set_num_tokens(16);

        let marshalled = build_prefill_block_ids_for_total(&table, 9, 4)
            .expect("9 tokens at block_size 4 require the first 3 blocks");
        assert_eq!(
            marshalled,
            vec![42i32, 3, 17],
            "prefix replay metadata must not include blocks beyond required_tokens"
        );
    }

    #[test]
    fn test_prefill_block_table_marshalling_rejects_missing_blocks() {
        let allocator = new_allocator(2, 4);
        let mut table = SequenceBlockTable::new(0, 4);
        {
            let mut g = allocator.lock().unwrap();
            table.add_block(g.allocate().expect("alloc"));
        }

        let err = build_prefill_block_ids_for_total(&table, 5, 4)
            .expect_err("5 tokens at block_size 4 require 2 blocks");
        assert!(
            err.contains("require 2 blocks"),
            "error should state the required block count, got: {err}"
        );
    }

    #[test]
    fn compact_prefill_metadata_uses_one_block_row_for_all_queries() {
        let allocator = new_allocator(64, 4);
        let mut table = SequenceBlockTable::new(0, 4);
        let mut all = Vec::with_capacity(64);
        {
            let mut guard = allocator.lock().unwrap();
            for _ in 0..64 {
                all.push(guard.allocate().expect("alloc"));
            }
        }
        for &block_id in &[42u32, 3, 17, 5] {
            table.add_block(Arc::clone(&all[block_id as usize]));
        }
        // The request may already be recorded beyond this replay subrange.
        // Compact metadata must still expose only the blocks required by
        // cached_prefix_len + query_len.
        table.set_num_tokens(16);

        let metadata = build_compact_prefill_metadata(&table, 6, 3, 4)
            .expect("6 cached + 3 query tokens require three blocks");
        assert_eq!(metadata.total_context, 9);
        assert_eq!(metadata.block_ids, vec![42, 3, 17]);
        assert_eq!(metadata.seq_lens, [9]);
        assert_eq!(metadata.cu_seqlens_q, [0, 3]);
        assert_eq!(
            metadata.block_ids.len(),
            3,
            "the compact representation must not duplicate one row per query token"
        );
    }

    #[test]
    fn compact_prefill_metadata_rejects_unrecorded_or_empty_query() {
        let allocator = new_allocator(4, 4);
        let mut table = SequenceBlockTable::new(0, 4);
        {
            let mut guard = allocator.lock().unwrap();
            table.add_block(guard.allocate().expect("block 0"));
            table.add_block(guard.allocate().expect("block 1"));
            table.add_block(guard.allocate().expect("block 2"));
        }
        table.set_num_tokens(8);

        let err = build_compact_prefill_metadata(&table, 6, 3, 4)
            .expect_err("total context 9 exceeds the recorded cursor 8");
        assert!(err.contains("recorded token count 8"), "got: {err}");

        let err = build_compact_prefill_metadata(&table, 8, 0, 4)
            .expect_err("an empty query chunk is invalid");
        assert!(err.contains("query_len > 0"), "got: {err}");
    }

    /// Happy-path Metal dispatch on a tiny pool. Allocate 4 tokens worth
    /// (block_size 8 → 1 block fits), record them, write zero-K/V, and
    /// dispatch `gather_kv_for_decode`. Validates the kernel name lookup,
    /// param construction, buffer marshalling, and output shape. We don't
    /// assert numerical contents — V is uninitialized GPU memory so the
    /// output is whatever the kernel reads from those slots — only that
    /// the path returns Ok with the right shape and Float32 dtype (the
    /// `to_mlx_array` GPU → CPU → MLX path materializes Float32).
    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_decode_writes_succeed_on_metal() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_gather_kv_for_decode_writes_succeed_on_metal: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        // Write four tokens of zeros so the cache slots have a defined
        // value (not strictly required to call gather, but matches the
        // production update-then-gather pattern).
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let v = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("v zeros");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        // Two query heads, head_size matches the pool, dtype Float16.
        let q = MxArray::zeros(&[1, 2, 64], Some(DType::Float16)).expect("q zeros");
        q.eval();

        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_decode_graph(0, &q, scale, 1.0) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_decode_graph: {e}"),
        };
        out.eval();

        // Output shape: [1, num_query_heads, head_size]. The kernel writes
        // Float16 and the adapter wraps that Metal buffer as an MLX view.
        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 1);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(out.dtype().unwrap(), DType::Float16);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        // Leave the native write lazy. The graph decode path must consume the
        // dependency-carrying pool arrays and still observe V=1.0 without an
        // explicit eval_pending_pool_write_for_layer sync.
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let v = MxArray::ones(&[4, 1, 64], Some(DType::Float16)).expect("v ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        // With Q=0 and K=0, attention is uniform over the four context tokens;
        // V is all ones, so every output element should be one.
        let q = MxArray::zeros(&[1, 2, 64], Some(DType::Float16)).expect("q zeros");
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_decode_graph(0, &q, scale, 1.0) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_decode_graph: {e}"),
        };

        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 1);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(out.dtype().unwrap(), DType::Float16);

        let values = out.to_float32().expect("decode graph output to_float32");
        for (i, actual) in values.iter().copied().enumerate() {
            assert!(
                (actual - 1.0).abs() < 0.05,
                "output[{i}] = {actual}, expected 1.0 from lazy native write"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_prefill_chunk_writes_succeed_on_metal() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let v = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("v zeros");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        let q = MxArray::zeros(&[2, 2, 64], Some(DType::Float16)).expect("q zeros");
        q.eval();
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_prefill_chunk(0, &q, 2, scale) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_prefill_chunk: {e}"),
        };

        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 2);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(
            out.dtype().unwrap(),
            DType::Float16,
            "MLX paged_attention bridge should keep output on-device in the IO dtype"
        );

        let compact_out = match adapter.gather_kv_for_prefill_chunk_varlen(0, &q, 2, scale) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping compact half of test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from compact varlen prefill: {e}"),
        };
        assert_eq!(compact_out.ndim().unwrap(), 3);
        assert_eq!(compact_out.shape_at(0).unwrap(), 2);
        assert_eq!(compact_out.shape_at(1).unwrap(), 2);
        assert_eq!(compact_out.shape_at(2).unwrap(), 64);
        assert_eq!(compact_out.dtype().unwrap(), DType::Float16);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        // Q/K = 0 makes attention scores uniform. V[token] = token + 1, so
        // the first suffix token at prefix len 2 should average [1,2,3] = 2,
        // and the second should average [1,2,3,4] = 2.5.
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let mut v_bits = Vec::with_capacity(4 * 64);
        for token_idx in 0..4 {
            let bits = f16::from_f32((token_idx + 1) as f32).to_bits();
            v_bits.extend(std::iter::repeat_n(bits, 64));
        }
        let v = MxArray::from_float16(&v_bits, &[4, 1, 64]).expect("v values");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        let q = MxArray::zeros(&[2, 2, 64], Some(DType::Float16)).expect("q zeros");
        q.eval();
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_prefill_chunk(0, &q, 2, scale) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_prefill_chunk: {e}"),
        };

        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 2);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);

        let values = out.to_float32().expect("prefill output to_float32");
        let expected_by_token = [2.0_f32, 2.5_f32];
        for (token_idx, expected) in expected_by_token.iter().copied().enumerate() {
            for head_idx in 0..2 {
                let base = (token_idx * 2 + head_idx) * 64;
                let actual = values[base];
                assert!(
                    (actual - expected).abs() < 0.05,
                    "token {token_idx} head {head_idx}: got {actual}, expected {expected}"
                );
            }
        }

        let compact_out = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &q, 2, scale)
            .expect("compact varlen prefill");
        let compact_values = compact_out
            .to_float32()
            .expect("compact prefill output to_float32");
        for (token_idx, expected) in expected_by_token.iter().copied().enumerate() {
            for head_idx in 0..2 {
                let base = (token_idx * 2 + head_idx) * 64;
                let actual = compact_values[base];
                assert!(
                    (actual - expected).abs() < 0.05,
                    "compact token {token_idx} head {head_idx}: got {actual}, expected {expected}"
                );
            }
        }
    }

    /// A multi-token cache-hit prefill on a sliding-window group must not
    /// attend to positions the window has retired, whichever paged-attention
    /// entry point serves it.
    ///
    /// Geometry: `block_size = 8`, `sliding_window = 16`, 48 recorded tokens,
    /// `cached_prefix_len = 32`, so the chunk is 16 query tokens sitting on a
    /// 32-token cached prefix — the exact shape Gemma4's
    /// `run_paged_prefill_chunk` produces for every body chunk after the
    /// first. `prune_sliding_window_for` has already retired logical blocks
    /// 0-1 (positions 0..15) onto the reserved null block, so those positions
    /// are both out-of-window *and* physically unwritten.
    ///
    /// `V[pos] = pos + 1` with `Q = K = 0`: every unmasked score is identical,
    /// so each output element is the arithmetic mean of the `V` values the
    /// kernel actually summed. That makes the attended position set directly
    /// readable off the output.
    ///
    /// Both routes must agree with the reference window mask
    /// `max(0, ctx_len - window) <= p < ctx_len`.
    #[cfg(target_os = "macos")]
    #[test]
    fn sliding_window_masks_retired_positions_on_every_prefill_route() {
        const BLOCK_SIZE: u32 = 8;
        const WINDOW: u32 = 16;
        const HEAD_SIZE: i64 = 64;
        const NUM_Q_HEADS: i64 = 2;
        const PREFIX_LEN: u32 = 32;
        const CHUNK_LEN: u32 = 16;
        const TOTAL: u32 = PREFIX_LEN + CHUNK_LEN;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: HEAD_SIZE as u32,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            16,
            16,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping sliding_window_masks_retired_positions: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(16, 16, BLOCK_SIZE)));
        let mut adapter =
            PagedKVCacheAdapter::new_sliding(allocator, pool, BLOCK_SIZE, WINDOW, 128)
                .expect("sliding adapter");
        adapter.reset_for_new_request(7).unwrap();

        // `V[pos] = pos + 1`, broadcast across every head component so any
        // component of the output reads as the mean of the attended positions.
        let write_span =
            |adapter: &mut PagedKVCacheAdapter, first_pos: u32, len: u32| -> Result<(), String> {
                let n = len as i64;
                let k = MxArray::zeros(&[n, 1, HEAD_SIZE], Some(DType::Float16))
                    .map_err(|e| format!("k zeros: {e}"))?;
                let mut v_bits = Vec::with_capacity((n * HEAD_SIZE) as usize);
                for offset in 0..len {
                    let bits = f16::from_f32((first_pos + offset + 1) as f32).to_bits();
                    v_bits.extend(std::iter::repeat_n(bits, HEAD_SIZE as usize));
                }
                let v = MxArray::from_float16(&v_bits, &[n, 1, HEAD_SIZE])
                    .map_err(|e| format!("v values: {e}"))?;
                k.eval();
                v.eval();
                adapter
                    .update_keys_values_native(0, &k, &v, first_pos)
                    .and_then(|()| adapter.eval_pending_pool_writes())
            };

        // Chunk boundary that production reaches before the chunk under test:
        // record and write the 32-token prefix, then prune. cutoff =
        // 32 - 16 = 16 -> logical blocks 0-1 become the null placeholder.
        adapter
            .record_tokens(&(0..PREFIX_LEN).collect::<Vec<_>>())
            .unwrap();
        match write_span(&mut adapter, 0, PREFIX_LEN) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping sliding_window_masks_retired_positions: {e}");
                return;
            }
            Err(e) => panic!("unexpected prefix write failure: {e}"),
        }
        let released = adapter.prune_sliding_window_for(7).unwrap();
        assert_eq!(
            released, 2,
            "prune must retire the two blocks wholly left of the live window"
        );
        let null_id = adapter
            .null_block
            .as_ref()
            .expect("sliding adapter reserves a null block")
            .block_id;
        {
            let table = adapter.block_table_for(7).expect("request table");
            assert!(
                table.blocks()[..2].iter().all(|b| b.block_id == null_id),
                "positions 0..15 must point at the never-written null block"
            );
        }

        // The chunk under test: 16 new tokens on top of the 32 cached ones.
        adapter
            .record_tokens(&(PREFIX_LEN..TOTAL).collect::<Vec<_>>())
            .unwrap();
        write_span(&mut adapter, PREFIX_LEN, CHUNK_LEN).expect("chunk write");

        // Direct read of what the retired positions actually hold. The pool is
        // `StorageModePrivate` and explicitly not zeroed (layer_kv_pool.rs),
        // so this is driver behaviour and formally undefined -- reported to
        // characterise the symptom, never asserted on. The gather handing them
        // back at all is the finding, which is why the windowed reader is the
        // only spelling that serves a sliding group.
        let (null_k_max, null_v_max) = {
            let (keys, values, _window) = adapter
                .gather_kv_for_dense_cache_hit_prefill(0, TOTAL)
                .expect("dense gather of a sliding group's full context");
            let k_vals = keys.to_float32().expect("K to_float32");
            let v_vals = values.to_float32().expect("V to_float32");
            // The two blocks `prune` retired above cover positions 0..15.
            let span = (2 * BLOCK_SIZE * HEAD_SIZE as u32) as usize;
            let max_abs = |slice: &[f32]| slice.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
            (max_abs(&k_vals[..span]), max_abs(&v_vals[..span]))
        };
        eprintln!(
            "never-written null block, positions 0..{}: max|K| = {null_k_max}, max|V| = {null_v_max}",
            2 * BLOCK_SIZE - 1
        );

        let q = MxArray::zeros(
            &[CHUNK_LEN as i64, NUM_Q_HEADS, HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q.eval();
        let scale = 1.0_f32 / (HEAD_SIZE as f32).sqrt();

        // Reference: the window mask the Metal kernel applies when it is told
        // the window. Mean of `V[p] = p + 1` over
        // `max(0, ctx_len - WINDOW) <= p < ctx_len`.
        let reference: Vec<f32> = (0..CHUNK_LEN)
            .map(|i| {
                let ctx_len = PREFIX_LEN + i + 1;
                let lower = ctx_len.saturating_sub(WINDOW);
                let count = ctx_len - lower;
                let sum: u32 = (lower..ctx_len).map(|p| p + 1).sum();
                sum as f32 / count as f32
            })
            .collect();

        let read_head0 = |out: &MxArray| -> Vec<f32> {
            let values = out.to_float32().expect("output to_float32");
            (0..CHUNK_LEN as usize)
                .map(|t| values[t * NUM_Q_HEADS as usize * HEAD_SIZE as usize])
                .collect()
        };

        let legacy = match adapter.gather_kv_for_prefill_chunk(0, &q, PREFIX_LEN, scale) {
            Ok(out) => read_head0(&out),
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping sliding_window_masks_retired_positions: {e}");
                return;
            }
            Err(e) => panic!("unexpected legacy prefill failure: {e}"),
        };
        let varlen = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &q, PREFIX_LEN, scale)
            .map(|out| read_head0(&out))
            .expect("varlen prefill");

        eprintln!("token abs_pos  reference   legacy     varlen");
        for i in 0..CHUNK_LEN as usize {
            eprintln!(
                "{i:>5} {:>7}  {:>9.4} {:>9.4} {:>9.4}",
                PREFIX_LEN as usize + i,
                reference[i],
                legacy[i],
                varlen[i]
            );
        }
        // Total V mass the never-written null block contributed to the first
        // query token, backed out of an unwindowed mean over 0..=32:
        //   mean * 33 - sum(V[16..=32]).  Zero iff the null block reads back
        //   as zeros. Undefined either way -- reported, never relied on.
        let unwindowed_count = (PREFIX_LEN + 1) as f32;
        let live_sum: u32 = (WINDOW..=PREFIX_LEN).map(|p| p + 1).sum();
        eprintln!(
            "null-block V mass leaked into token 0 (0 => reads as zeros): {:.4}",
            varlen[0] * unwindowed_count - live_sum as f32
        );

        for i in 0..CHUNK_LEN as usize {
            assert!(
                legacy[i].is_finite() && varlen[i].is_finite(),
                "token {i}: non-finite output (legacy={}, varlen={})",
                legacy[i],
                varlen[i]
            );
        }
        // Tolerance: f16 V values reach 48, and the mean is accumulated in
        // f32, so 0.05 is far tighter than the smallest disagreement a
        // dropped window can produce here (>= 4.0).
        for i in 0..CHUNK_LEN as usize {
            assert!(
                (legacy[i] - reference[i]).abs() < 0.05,
                "legacy token {i} (abs pos {}): got {}, window-masked reference {}",
                PREFIX_LEN as usize + i,
                legacy[i],
                reference[i]
            );
        }
        for i in 0..CHUNK_LEN as usize {
            assert!(
                (varlen[i] - reference[i]).abs() < 0.05,
                "varlen token {i} (abs pos {}): got {}, window-masked reference {}. \
                 The varlen prefill-chunk wrapper dropped the sliding window, so the \
                 kernel attended retired positions (including the unwritten null block).",
                PREFIX_LEN as usize + i,
                varlen[i],
                reference[i]
            );
        }
    }

    /// Geometry shared by the sliding cache-hit prefill numerics tests.
    ///
    /// Scaled 2x from the obvious `block_size = 4` illustration because the
    /// Metal kernel only instantiates block sizes 8, 16 and 32 -- a
    /// block-size-4 dispatch finds no kernel, and the C++ validator only
    /// checks `block_size > 0`, so it would fail at pipeline lookup rather
    /// than validation.
    #[cfg(target_os = "macos")]
    struct SlidingPrefillFixture {
        adapter: PagedKVCacheAdapter,
        null_block_id: u32,
    }

    #[cfg(target_os = "macos")]
    const FIX_BLOCK_SIZE: u32 = 8;
    #[cfg(target_os = "macos")]
    const FIX_HEAD_SIZE: i64 = 64;
    #[cfg(target_os = "macos")]
    const FIX_NUM_Q_HEADS: i64 = 2;
    #[cfg(target_os = "macos")]
    const FIX_PREFIX_LEN: u32 = 32;
    #[cfg(target_os = "macos")]
    const FIX_CHUNK_LEN: u32 = 16;
    #[cfg(target_os = "macos")]
    const FIX_TOTAL: u32 = FIX_PREFIX_LEN + FIX_CHUNK_LEN;

    /// Build an adapter that has already reached the state production hits at
    /// every body chunk after the first: a written+pruned prefix, then the
    /// chunk under test written on top.
    ///
    /// `window == 0` builds a full-attention adapter, which is the control:
    /// nothing here may change for a non-windowed group.
    ///
    /// `V[pos] = pos + 1` broadcast across every head component, `K = 0`, so
    /// with `Q = 0` every unmasked score is identical and each output element
    /// is the arithmetic mean of the `V` values actually summed. The attended
    /// position set is therefore directly readable off the output.
    #[cfg(target_os = "macos")]
    fn build_sliding_prefill_fixture(window: u32) -> Result<Option<SlidingPrefillFixture>, String> {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: FIX_BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: FIX_HEAD_SIZE as u32,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            16,
            16,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => return Err(e.to_string()),
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(16, 16, FIX_BLOCK_SIZE)));
        let mut adapter = if window == 0 {
            PagedKVCacheAdapter::new(allocator, pool, FIX_BLOCK_SIZE)?
        } else {
            PagedKVCacheAdapter::new_sliding(allocator, pool, FIX_BLOCK_SIZE, window, 128)?
        };
        adapter.reset_for_new_request(7)?;

        let write_span =
            |adapter: &mut PagedKVCacheAdapter, first_pos: u32, len: u32| -> Result<(), String> {
                let n = len as i64;
                let k = MxArray::zeros(&[n, 1, FIX_HEAD_SIZE], Some(DType::Float16))
                    .map_err(|e| format!("k zeros: {e}"))?;
                let mut v_bits = Vec::with_capacity((n * FIX_HEAD_SIZE) as usize);
                for offset in 0..len {
                    let bits = f16::from_f32((first_pos + offset + 1) as f32).to_bits();
                    v_bits.extend(std::iter::repeat_n(bits, FIX_HEAD_SIZE as usize));
                }
                let v = MxArray::from_float16(&v_bits, &[n, 1, FIX_HEAD_SIZE])
                    .map_err(|e| format!("v values: {e}"))?;
                k.eval();
                v.eval();
                adapter
                    .update_keys_values_native(0, &k, &v, first_pos)
                    .and_then(|()| adapter.eval_pending_pool_writes())
            };

        adapter.record_tokens(&(0..FIX_PREFIX_LEN).collect::<Vec<_>>())?;
        match write_span(&mut adapter, 0, FIX_PREFIX_LEN) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => return Ok(None),
            Err(e) => return Err(e),
        }
        // Production ordering: prune runs AFTER the chunk that was just
        // written, never before the chunk about to be computed. Reversing it
        // would turn the now-correct window into UNDER-attention.
        adapter.prune_sliding_window_for(7)?;
        let null_block_id = adapter
            .null_block
            .as_ref()
            .map(|b| b.block_id)
            .unwrap_or(u32::MAX);

        adapter.record_tokens(&(FIX_PREFIX_LEN..FIX_TOTAL).collect::<Vec<_>>())?;
        write_span(&mut adapter, FIX_PREFIX_LEN, FIX_CHUNK_LEN)?;

        Ok(Some(SlidingPrefillFixture {
            adapter,
            null_block_id,
        }))
    }

    /// Mean of `V[p] = p + 1` over the positions a correct kernel attends:
    /// `max(0, ctx_len - window) <= p < ctx_len`, with `window == 0` meaning
    /// full causal.
    #[cfg(target_os = "macos")]
    fn windowed_reference(window: u32) -> Vec<f32> {
        (0..FIX_CHUNK_LEN)
            .map(|i| {
                let ctx_len = FIX_PREFIX_LEN + i + 1;
                let lower = if window == 0 {
                    0
                } else {
                    ctx_len.saturating_sub(window)
                };
                let count = ctx_len - lower;
                let sum: u32 = (lower..ctx_len).map(|p| p + 1).sum();
                sum as f32 / count as f32
            })
            .collect()
    }

    /// Head-0 output value per query token, for a `[1, H, T, D]` result.
    #[cfg(target_os = "macos")]
    fn read_bhtd_head0(out: &MxArray) -> Vec<f32> {
        let values = out.to_float32().expect("output to_float32");
        (0..FIX_CHUNK_LEN as usize)
            .map(|t| values[t * FIX_HEAD_SIZE as usize])
            .collect()
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn per_call_grouped_stripes_preserve_attention_and_cache() {
        assert_eq!(
            unsafe { mlx_sys::mlx_paged_attention_plan_identity_test() },
            1
        );
        use mlx_paged_attn::metal::MetalDtype;
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        for (q_heads, kv_heads) in [(8, 1), (16, 1), (16, 2), (32, 4)] {
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: kv_heads,
                head_size: 512,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(1024),
                max_batch_size: Some(1),
            };
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new(config, 64, 64, MetalDtype::BFloat16).unwrap(),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(64, 64, 16)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
            if !adapter
                .grouped_d512_decode_capability(DType::BFloat16, q_heads)
                .unwrap()
            {
                continue;
            }
            adapter.reset_for_new_request(7).unwrap();
            // Partial final page and nonuniform scores/values exercise stripe
            // reduction, masking, and per-KV-head addressing independently.
            let n = 529;
            adapter.record_tokens(&(0..n).collect::<Vec<_>>()).unwrap();
            let len = (n * kv_heads * 512) as usize;
            let k = MxArray::from_float32(
                &(0..len)
                    .map(|i| (i as f32 * 0.017).sin())
                    .collect::<Vec<_>>(),
                &[n as i64, kv_heads as i64, 512],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v = MxArray::from_float32(
                &(0..len)
                    .map(|i| (i as f32 * 0.013).cos())
                    .collect::<Vec<_>>(),
                &[n as i64, kv_heads as i64, 512],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            k.eval();
            v.eval();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();
            let q = MxArray::from_float32(
                &(0..q_heads * 512)
                    .map(|i| (i as f32 * 0.021).cos())
                    .collect::<Vec<_>>(),
                &[1, q_heads as i64, 512],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let reference = adapter
                .gather_kv_for_decode_graph_with_plan(
                    0,
                    &q,
                    0.04,
                    0.0,
                    PagedDecodeRouteHint::ForceGeneric,
                    0,
                )
                .unwrap()
                .to_float32()
                .unwrap();
            for stripes in [4, 8, 16, 32, 64, 128, 256] {
                let result = adapter
                    .gather_kv_for_decode_graph_with_plan(
                        0,
                        &q,
                        0.04,
                        0.0,
                        PagedDecodeRouteHint::ForceD512Staged,
                        stripes,
                    )
                    .unwrap()
                    .to_float32()
                    .unwrap();
                for (&got, &expected) in result.iter().zip(reference.iter()) {
                    assert!(
                        got.is_finite() && (got - expected).abs() < 0.002,
                        "Hq={q_heads} Hkv={kv_heads} stripes={stripes}: {got} != {expected}"
                    );
                }
                assert_eq!(adapter.current_token_count(), n);
            }
            assert!(
                adapter
                    .gather_kv_for_decode_graph_with_plan(
                        0,
                        &q,
                        0.04,
                        0.0,
                        PagedDecodeRouteHint::ForceD512Staged,
                        3
                    )
                    .is_err()
            );
            assert!(
                adapter
                    .gather_kv_for_decode_graph_with_plan(
                        0,
                        &q,
                        0.04,
                        0.0,
                        PagedDecodeRouteHint::ForceGeneric,
                        32
                    )
                    .is_err()
            );
        }
    }

    /// Exercise compact GPU reads at aligned, partial-page, one-token and
    /// nonbinding windows. Absolute cache positions must survive rebasing.
    #[cfg(target_os = "macos")]
    #[test]
    fn sliding_window_compact_reads_preserve_prefill_and_decode_positions() {
        for window in [0, 1, 16, 17, 64] {
            let Some(fixture) = build_sliding_prefill_fixture(window).expect("fixture") else {
                return;
            };
            let mut adapter = fixture.adapter;
            let (keys, values, dense_window, origin) = adapter
                .gather_kv_for_windowed_prefill(0, FIX_TOTAL, FIX_CHUNK_LEN)
                .expect("compact gather");
            let expected_origin = if window == 0 {
                0
            } else {
                FIX_PREFIX_LEN.saturating_sub(window)
            };
            assert_eq!(origin, expected_origin);
            assert_eq!(keys.shape_at(2).unwrap(), (FIX_TOTAL - origin) as i64);
            let q = MxArray::zeros(
                &[1, FIX_NUM_Q_HEADS, FIX_CHUNK_LEN as i64, FIX_HEAD_SIZE],
                Some(DType::Float16),
            )
            .unwrap();
            let mask = crate::array::mask::create_causal_mask(
                FIX_CHUNK_LEN as i32,
                Some((FIX_PREFIX_LEN - origin) as i32),
                dense_window.is_windowed().then_some(window as i32),
            )
            .unwrap();
            let out = crate::array::attention::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                1.0,
                Some(&mask),
            )
            .unwrap();
            for (got, expected) in read_bhtd_head0(&out).iter().zip(windowed_reference(window)) {
                assert!(
                    (got - expected).abs() < 0.05,
                    "window {window}: {got} != {expected}"
                );
            }

            adapter.prune_sliding_window_for(7).unwrap();
            let (table, lens, count) = adapter.decode_attention_inputs().unwrap();
            let first_block = if window == 0 {
                0
            } else {
                FIX_TOTAL.saturating_sub(window) / FIX_BLOCK_SIZE
            };
            let visible = FIX_TOTAL - first_block * FIX_BLOCK_SIZE;
            assert_eq!(lens.to_int32().unwrap().to_vec(), vec![visible as i32]);
            assert_eq!(count, visible.div_ceil(FIX_BLOCK_SIZE));
            assert_eq!(table.shape_at(1).unwrap(), count as i64);
            let (_, cached_lens, cached_count) = adapter.decode_attention_inputs().unwrap();
            assert_eq!(
                cached_lens.to_int32().unwrap().to_vec(),
                vec![visible as i32]
            );
            assert_eq!(cached_count, count);
            assert_eq!(adapter.current_token_count(), FIX_TOTAL);

            let q =
                MxArray::zeros(&[1, FIX_NUM_Q_HEADS, FIX_HEAD_SIZE], Some(DType::Float16)).unwrap();
            let decoded = adapter.gather_kv_for_decode_graph(0, &q, 1.0, 0.0).unwrap();
            let (batch_table, batch_lens, max_context) =
                adapter.decode_attention_inputs_batched(&[7]).unwrap();
            assert_eq!(batch_table.shape_at(1).unwrap(), count as i64);
            assert_eq!(batch_lens.to_int32().unwrap().as_ref(), &[visible as i32]);
            assert_eq!(max_context, visible);
            let batched = adapter
                .gather_kv_for_decode_graph_batched(0, &q, &[7], 1.0, 0.0)
                .unwrap();
            assert_eq!(adapter.current_token_count(), FIX_TOTAL);
            let lower = if window == 0 {
                0
            } else {
                FIX_TOTAL.saturating_sub(window)
            };
            let expected = (lower + 1 + FIX_TOTAL) as f32 / 2.0;
            for &value in decoded.to_float32().unwrap().iter() {
                assert!(
                    (value - expected).abs() < 0.05,
                    "window {window}: {value} != {expected}"
                );
            }
            for &value in batched.to_float32().unwrap().iter() {
                assert!(
                    (value - expected).abs() < 0.05,
                    "batched window {window}: {value} != {expected}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a bounded capture from the pinned real Muse fixture"]
    fn replay_captured_muse_attention() {
        let path = std::env::var("MLX_CAPTURE_MUSE_ATTENTION").unwrap();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{path}.json")).unwrap()).unwrap();
        let tensors = crate::utils::safetensors::load_safetensors_lazy(&path).unwrap();
        for t in tensors.values() {
            t.eval();
        }
        let stripes: u32 = std::env::var("MLX_MUSE_GROUPED_STRIPES")
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            unsafe {
                mlx_sys::mlx_paged_grouped_d128_max_stripes(
                    meta["context"].as_u64().unwrap() as u32,
                    1,
                )
            } >= stripes
        );
        let run = |route| {
            let ptr = unsafe {
                mlx_sys::mlx_paged_attention_forward_with_plan(
                    tensors["q"].as_raw_ptr(),
                    tensors["k"].as_raw_ptr(),
                    tensors["v"].as_raw_ptr(),
                    tensors["table"].as_raw_ptr(),
                    tensors["lens"].as_raw_ptr(),
                    tensors["ks"].as_raw_ptr(),
                    tensors["vs"].as_raw_ptr(),
                    meta["scale"].as_f64().unwrap() as f32,
                    meta["softcap"].as_f64().unwrap() as f32,
                    meta["window"].as_i64().unwrap() as i32,
                    16,
                    32,
                    2,
                    128,
                    meta["kv_dtype"].as_u64().unwrap() as u8,
                    route,
                    if route == 3 { stripes } else { 0 },
                    std::ptr::null_mut(),
                )
            };
            MxArray::from_handle(ptr, "capture_replay").unwrap()
        };
        let reference = run(2).to_float32().unwrap().to_vec();
        let candidate = run(3).to_float32().unwrap().to_vec();
        let max_error = reference
            .iter()
            .zip(&candidate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rms = (reference
            .iter()
            .zip(&candidate)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / reference.len() as f64)
            .sqrt();
        for route in [2, 3, 3, 2] {
            for _ in 0..8 {
                run(route).eval();
            }
            let start = std::time::Instant::now();
            for _ in 0..64 {
                run(route).eval();
            }
            println!(
                "MUSE_REPLAY {}",
                serde_json::json!({"route":route,"stripes":stripes, "context":meta["context"],"us":start.elapsed().as_secs_f64()*1e6/64.0,"max_error":max_error,"rms_error":rms})
            );
        }
        let q = tensors["q"].to_float32().unwrap().to_vec();
        let k = tensors["k"].to_float32().unwrap().to_vec();
        let v = tensors["v"].to_float32().unwrap().to_vec();
        let table = tensors["table"].to_uint32().unwrap().to_vec();
        let context = meta["context"].as_u64().unwrap() as usize;
        let scale = meta["scale"].as_f64().unwrap();
        let mut dense_errors = [0.0f64; 2];
        for head in [0usize, 15, 16, 31] {
            let kv = head / 16;
            let mut scores = Vec::with_capacity(context);
            for pos in 0..context {
                let block = table[pos / 16] as usize;
                let mut dot = 0.0;
                for d in 0..128 {
                    let ki = (((block * 2 + kv) * 16 + d / 8) * 16 + pos % 16) * 8 + d % 8;
                    dot += f64::from(q[head * 128 + d]) * f64::from(k[ki]);
                }
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = scores
                .iter_mut()
                .map(|value| {
                    *value = (*value - max).exp();
                    *value
                })
                .sum();
            for d in 0..128 {
                let expected: f64 = scores
                    .iter()
                    .enumerate()
                    .map(|(pos, weight)| {
                        let block = table[pos / 16] as usize;
                        weight * f64::from(v[((block * 2 + kv) * 128 + d) * 16 + pos % 16])
                    })
                    .sum::<f64>()
                    / sum;
                for (index, values) in [&reference, &candidate].into_iter().enumerate() {
                    let error = (f64::from(values[head * 128 + d]) - expected).abs();
                    dense_errors[index] = dense_errors[index].max(error);
                    assert!(
                        error <= 0.008 * expected.abs().max(1.0),
                        "head={head}, dim={d}, variant={index}, got={}, expected={expected}",
                        values[head * 128 + d]
                    );
                }
            }
        }
        println!(
            "MUSE_DENSE_REFERENCE {}",
            serde_json::json!({"stripes":stripes,"generic_max_abs_error":dense_errors[0],"grouped_max_abs_error":dense_errors[1]})
        );
        assert!(max_error < 0.03, "captured attention error: {max_error}");
    }

    /// Rebasing changes partition boundaries and therefore BF16 rounding.
    /// Check nonuniform Q/K/V against an independent FP64 softmax reference,
    /// across the generic kernel's 512-token partition and 16-token pages.
    #[cfg(target_os = "macos")]
    #[test]
    fn compact_bf16_attention_matches_dense_window_reference() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        const N: u32 = 2579;
        const HQ: usize = 32;
        const HKV: usize = 2;
        const D: usize = 128;
        let data = |len: usize, stride: usize, period: usize| {
            (0..len)
                .map(|i| ((i * stride % period) as f32 - (period / 2) as f32) / 64.0)
                .collect::<Vec<_>>()
        };
        // These binary fractions are exactly representable in BF16.
        let k_data = data(N as usize * HKV * D, 13, 113);
        let v_data = data(N as usize * HKV * D, 17, 127);
        let k = MxArray::from_float32(&k_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v = MxArray::from_float32(&v_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        for window in [0, 513, 2048] {
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: HKV as u32,
                head_size: D as u32,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(8192),
                max_batch_size: Some(1),
            };
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new(
                    config,
                    512,
                    512,
                    mlx_paged_attn::metal::MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(512, 512, 16)));
            let mut adapter = if window == 0 {
                PagedKVCacheAdapter::new(allocator, pool, 16).unwrap()
            } else {
                PagedKVCacheAdapter::new_sliding(allocator, pool, 16, window, 8192).unwrap()
            };
            adapter.reset_for_new_request(7).unwrap();
            adapter.record_tokens(&(0..N).collect::<Vec<_>>()).unwrap();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();
            for query_len in [1u32, 17] {
                let q_data = data(query_len as usize * HQ * D, 19, 109);
                let q = MxArray::from_float32(&q_data, &[query_len as i64, HQ as i64, D as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let rows = [PagedRaggedRow {
                    seq_id: 7,
                    first_logical_position: N - query_len,
                    query_len,
                }];
                let output = if query_len == 1 {
                    adapter.gather_kv_for_decode_graph_batched(0, &q, &[7], scale, 0.0)
                } else {
                    adapter.gather_kv_for_ragged_graph(0, &q, &rows, scale, 0.0)
                }
                .unwrap();
                assert_eq!(output.dtype().unwrap(), DType::BFloat16);
                let output = output.to_float32().unwrap().to_vec();
                let mut outputs = vec![(0u32, output)];
                if query_len == 1
                    && unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(N, 1) } > 0
                {
                    // Include empty trailing stripes and a partially filled
                    // boundary page, then compare each route with FP64.
                    for stripes in [4, 16, 128, 256, 512, 1024] {
                        let grouped = adapter
                            .gather_kv_for_decode_graph_batched_with_plan(
                                0,
                                &q,
                                &[7],
                                scale,
                                0.0,
                                PagedDecodeRouteHint::ForceD128,
                                stripes,
                            )
                            .unwrap();
                        assert_eq!(grouped.dtype().unwrap(), DType::BFloat16);
                        outputs.push((stripes, grouped.to_float32().unwrap().to_vec()));
                    }
                }
                for row in 0..query_len as usize {
                    let end = (N - query_len) as usize + row + 1;
                    let start = if window == 0 {
                        0
                    } else {
                        end.saturating_sub(window as usize)
                    };
                    for head in 0..HQ {
                        let kv_head = head / (HQ / HKV);
                        let q_base = (row * HQ + head) * D;
                        let scores: Vec<f64> = (start..end)
                            .map(|pos| {
                                let k_base = (pos * HKV + kv_head) * D;
                                (0..D)
                                    .map(|d| {
                                        f64::from(q_data[q_base + d])
                                            * f64::from(k_data[k_base + d])
                                    })
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let probs: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                        let total: f64 = probs.iter().sum();
                        for d in 0..D {
                            let expected = probs
                                .iter()
                                .enumerate()
                                .map(|(i, p)| {
                                    p * f64::from(v_data[((start + i) * HKV + kv_head) * D + d])
                                })
                                .sum::<f64>()
                                / total;
                            for (stripes, output) in &outputs {
                                let got = f64::from(output[q_base + d]);
                                assert!(
                                    got.is_finite() && (got - expected).abs() < 0.003,
                                    "stripes={stripes} window={window} queries={query_len} row={row} head={head} d={d}: {got} != {expected}"
                                );
                            }
                        }
                    }
                }
                assert_eq!(adapter.current_token_count(), N);
            }
        }
    }

    /// K2-Horizon geometry (32q/8kv, head_size 128, GQA 4) opts into the
    /// grouped striped kernel via `ForceD128`. Both the generic V2 route and
    /// the grouped route (adapter-resolved stripes) must match an
    /// independent FP64 softmax reference; the grouped output must also
    /// differ bitwise from generic, proving the dispatch actually left the
    /// generic path (stripe partitioning changes accumulation order).
    #[cfg(target_os = "macos")]
    #[test]
    fn k2_geometry_grouped_d128_matches_dense_reference() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        const N: u32 = 2579;
        const HQ: usize = 32;
        const HKV: usize = 8;
        const D: usize = 128;
        let data = |len: usize, stride: usize, period: usize| {
            (0..len)
                .map(|i| ((i * stride % period) as f32 - (period / 2) as f32) / 64.0)
                .collect::<Vec<_>>()
        };
        // These binary fractions are exactly representable in BF16.
        let k_data = data(N as usize * HKV * D, 13, 113);
        let v_data = data(N as usize * HKV * D, 17, 127);
        let k = MxArray::from_float32(&k_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v = MxArray::from_float32(&v_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            num_kv_heads: HKV as u32,
            head_size: D as u32,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(8192),
            max_batch_size: Some(1),
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new(
                config,
                512,
                512,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .unwrap(),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(512, 512, 16)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
        adapter.reset_for_new_request(7).unwrap();
        adapter.record_tokens(&(0..N).collect::<Vec<_>>()).unwrap();
        adapter.update_keys_values_native(0, &k, &v, 0).unwrap();

        let q_data = data(HQ * D, 19, 109);
        let q = MxArray::from_float32(&q_data, &[1, HQ as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Generic route (Auto cannot select grouped for K2's shape) and the
        // opt-in grouped route with adapter-resolved stripes.
        let generic = adapter
            .gather_kv_for_decode_graph_batched(0, &q, &[7], scale, 0.0)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let grouped = adapter
            .gather_kv_for_decode_graph_batched_with_plan(
                0,
                &q,
                &[7],
                scale,
                0.0,
                PagedDecodeRouteHint::ForceD128,
                0,
            )
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();

        // FP64 softmax reference over the full [0, N) window.
        for head in 0..HQ {
            let kv_head = head / (HQ / HKV);
            let q_base = head * D;
            let scores: Vec<f64> = (0..N as usize)
                .map(|pos| {
                    let k_base = (pos * HKV + kv_head) * D;
                    (0..D)
                        .map(|d| f64::from(q_data[q_base + d]) * f64::from(k_data[k_base + d]))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probs: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
            let total: f64 = probs.iter().sum();
            for d in 0..D {
                let expected = probs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p * f64::from(v_data[(i * HKV + kv_head) * D + d]))
                    .sum::<f64>()
                    / total;
                for (route, output) in [("generic", &generic), ("grouped", &grouped)] {
                    let got = f64::from(output[q_base + d]);
                    assert!(
                        got.is_finite() && (got - expected).abs() < 0.003,
                        "route={route} head={head} d={d}: {got} != {expected}"
                    );
                }
            }
        }

        // Route evidence: grouped stripe partitioning rounds differently.
        let identical = generic.iter().zip(&grouped).all(|(a, b)| a == b);
        assert!(
            !identical,
            "ForceD128 output is bit-identical to generic V2; the grouped \
             kernel did not run"
        );
        assert_eq!(adapter.current_token_count(), N);
    }

    /// The first verifier query must retain its whole window, even when a
    /// later query or another owner starts on a different physical page.
    #[cfg(target_os = "macos")]
    #[test]
    fn compact_ragged_reads_preserve_each_owners_first_query_window() {
        for window in [0, 1, 16, 17, 64] {
            let Some(fixture) = build_sliding_prefill_fixture(window).unwrap() else {
                return;
            };
            let mut adapter = fixture.adapter;
            adapter.begin_request(8).unwrap();
            adapter.record_tokens(&(0..19).collect::<Vec<_>>()).unwrap();
            let k = MxArray::zeros(&[19, 1, FIX_HEAD_SIZE], Some(DType::Float16)).unwrap();
            let bits = (0..19)
                .flat_map(|p| {
                    std::iter::repeat_n(
                        f16::from_f32(101.0 + p as f32).to_bits(),
                        FIX_HEAD_SIZE as usize,
                    )
                })
                .collect::<Vec<_>>();
            let v = MxArray::from_float16(&bits, &[19, 1, FIX_HEAD_SIZE]).unwrap();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();
            let rows = [
                PagedRaggedRow {
                    seq_id: 7,
                    first_logical_position: FIX_PREFIX_LEN,
                    query_len: FIX_CHUNK_LEN,
                },
                PagedRaggedRow {
                    seq_id: 8,
                    first_logical_position: 16,
                    query_len: 3,
                },
            ];
            let (_, lens, cu, max_context, queries) =
                adapter.ragged_attention_inputs(&rows).unwrap();
            let visible = rows.map(|row| {
                let first = if window == 0 {
                    0
                } else {
                    (row.first_logical_position + 1).saturating_sub(window) / FIX_BLOCK_SIZE
                        * FIX_BLOCK_SIZE
                };
                (row.first_logical_position + row.query_len - first) as i32
            });
            assert_eq!(lens.to_int32().unwrap().as_ref(), &visible);
            assert_eq!(cu.to_int32().unwrap().as_ref(), &[0, 16, 19]);
            assert_eq!(max_context, *visible.iter().max().unwrap() as u32);
            assert_eq!(queries, 19);
            let q = MxArray::zeros(&[19, FIX_NUM_Q_HEADS, FIX_HEAD_SIZE], Some(DType::Float16))
                .unwrap();
            let out = adapter
                .gather_kv_for_ragged_graph(0, &q, &rows, 1.0, 0.0)
                .unwrap();
            let mut expected = windowed_reference(window);
            expected.extend((17u32..=19).map(|end| {
                let start = if window == 0 {
                    0
                } else {
                    end.saturating_sub(window)
                };
                100.0 + (start + 1 + end) as f32 / 2.0
            }));
            let values = out.to_float32().unwrap();
            for (row, expected) in expected.into_iter().enumerate() {
                for &value in &values[row * 128..(row + 1) * 128] {
                    assert!(
                        (value - expected).abs() < 0.1,
                        "window {window}, query {row}: {value} != {expected}"
                    );
                }
            }
            assert_eq!(adapter.block_table_for(7).unwrap().num_tokens(), FIX_TOTAL);
            assert_eq!(adapter.block_table_for(8).unwrap().num_tokens(), 19);
            let mut stale = rows;
            stale[1].first_logical_position -= 1;
            assert!(adapter.ragged_attention_inputs(&stale).is_err());
        }
    }

    /// The two DENSE cache-hit prefill routes must respect the window.
    ///
    /// This is the cell no test occupied, and it is the one that mattered
    /// most: the paged-pool SDPA route is what production Auto actually
    /// selects on an ample-memory machine, and the host-read route runs
    /// whenever no earlier route produced an output. Neither has a
    /// kernel-side window, so both dense-gather the pool -- materializing the
    /// placeholders `prune_sliding_all` installed -- and then rely entirely
    /// on the explicit keep-mask that `forward_paged_cache_hit_prefill` now
    /// builds. This reproduces that composition exactly: the same gather, the
    /// same `create_causal_mask(seq_len, Some(cached_prefix_len),
    /// Some(window))`, the same masked SDPA.
    ///
    /// Reverting the mask to `None` (the pre-fix host-read call, and the
    /// pre-fix SDPA route's unmasked `_causal`) makes this fail on every
    /// query token.
    #[cfg(target_os = "macos")]
    #[test]
    fn sliding_window_masks_retired_positions_on_dense_prefill_routes() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping dense-route sliding test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;

        // The dense gather hands back the retired placeholders -- that is
        // precisely why the mask is mandatory on this route.
        let (keys, values, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, FIX_TOTAL)
            .expect("dense gather of a sliding group's context");
        assert_eq!(
            window.tokens(),
            WINDOW,
            "the windowed dense reader must report the group's own window"
        );

        let q = MxArray::zeros(
            &[1, FIX_NUM_Q_HEADS, FIX_CHUNK_LEN as i64, FIX_HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q.eval();

        let reference = windowed_reference(WINDOW);

        // Exactly the mask the fixed dense arms build, from the window the
        // gather handed back rather than from the local constant.
        let mask = crate::array::mask::create_causal_mask(
            FIX_CHUNK_LEN as i32,
            Some(FIX_PREFIX_LEN as i32),
            Some(window.tokens() as i32),
        )
        .expect("windowed keep-mask");
        let masked = crate::array::attention::scaled_dot_product_attention(
            &q,
            &keys,
            &values,
            1.0,
            Some(&mask),
        )
        .expect("masked dense SDPA");
        let masked = read_bhtd_head0(&masked);

        // Control within the same test: the pre-fix behaviour of both dense
        // routes. Kept so the test states what it is protecting against, and
        // so a mask that silently degenerates to "keep everything" cannot
        // pass by matching the reference.
        let unmasked =
            crate::array::attention::scaled_dot_product_attention_causal(&q, &keys, &values, 1.0)
                .expect("unmasked dense SDPA");
        let unmasked = read_bhtd_head0(&unmasked);

        eprintln!("token abs_pos  reference    masked   unmasked");
        for i in 0..FIX_CHUNK_LEN as usize {
            eprintln!(
                "{i:>5} {:>7}  {:>9.4} {:>9.4} {:>9.4}",
                FIX_PREFIX_LEN as usize + i,
                reference[i],
                masked[i],
                unmasked[i]
            );
        }

        for i in 0..FIX_CHUNK_LEN as usize {
            assert!(
                masked[i].is_finite(),
                "dense token {i}: non-finite output {}",
                masked[i]
            );
            assert!(
                (masked[i] - reference[i]).abs() < 0.05,
                "dense token {i} (abs pos {}): got {}, window-masked reference {}. \
                 The dense cache-hit prefill route attended positions the window \
                 retired (including the never-written null block).",
                FIX_PREFIX_LEN as usize + i,
                masked[i],
                reference[i]
            );
            // The window must actually bite here, or the assertion above
            // would be satisfied by a no-op mask and prove nothing.
            assert!(
                (unmasked[i] - reference[i]).abs() > 4.0,
                "dense token {i}: unmasked and windowed references are too close \
                 ({} vs {}) for this test to discriminate -- fix the geometry",
                unmasked[i],
                reference[i]
            );
        }
    }

    /// DEFAULT-DENY: the window-blind dense readers refuse a sliding group.
    ///
    /// This is the model-independent half of the fix, and the reason it is
    /// here rather than in gemma4: `transformer/block.rs:423`,
    /// `qwen3_5/attention.rs:1129`/`:1323` and `lfm2/attention.rs:391` all
    /// consume these two readers window-blind. None is reachable today because
    /// `new_sliding` has exactly one production caller, so nothing but this
    /// refusal stops the next family that wires a sliding adapter from
    /// re-deriving the same defect in a shared file. It mirrors vLLM's
    /// `AttentionBackend.supports_sliding_window()` defaulting to `False`
    /// (`vllm/v1/attention/backend.py:260-262`): a route that cannot express a
    /// window is not selectable.
    ///
    /// Mutations caught: deleting either `sliding_window != 0` refusal (the
    /// windowed group would be served window-blind again); returning
    /// `DenseAttentionWindow(0)` from either windowed reader (the reported
    /// window would stop tracking the group).
    #[cfg(target_os = "macos")]
    #[test]
    fn window_blind_dense_readers_refuse_a_sliding_group() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping dense-reader refusal test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;

        let refused = match adapter.gather_kv_for_prefill_sdpa(0, FIX_TOTAL) {
            Ok(_) => panic!("the window-blind dense gather must refuse a sliding group"),
            Err(e) => e,
        };
        assert!(
            refused.contains("gather_kv_for_dense_cache_hit_prefill"),
            "the refusal must name the windowed reader, got: {refused}"
        );

        // Wider than the window: the host read would hand back out-of-window
        // and null-block positions with no way to report the window.
        let refused = match adapter.read_kv_range(0, 0, FIX_TOTAL) {
            Ok(_) => panic!("a sliding read wider than the window must be refused"),
            Err(e) => e,
        };
        assert!(
            refused.contains("read_kv_range_for_dense_attention"),
            "the refusal must name the windowed reader, got: {refused}"
        );

        // Within the window it is still legal -- this is the shape cold-tier
        // sliding capture uses (`min(boundary, sliding_window)` tokens), and
        // refusing it would break a working path.
        adapter
            .read_kv_range(0, FIX_TOTAL - WINDOW, WINDOW)
            .expect("a sliding read inside the live window stays legal");

        // Both windowed readers serve the group AND report its window.
        let (_k, _v, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, FIX_TOTAL)
            .expect("the windowed dense gather serves a sliding group");
        assert_eq!(window.tokens(), WINDOW);
        assert!(window.is_windowed());
        let (_k, _v, window) = adapter
            .read_kv_range_for_dense_attention(0, FIX_TOTAL)
            .expect("the windowed host read serves a sliding group");
        assert_eq!(window.tokens(), WINDOW);
    }

    /// CONTROL: a full-attention group is served by every reader, window 0.
    ///
    /// The refusal above must not become over-strictness. A global group has
    /// no window to lose, and both window-blind readers are its historical
    /// path -- refusing it would break every non-sliding paged model.
    #[cfg(target_os = "macos")]
    #[test]
    fn dense_readers_serve_a_full_attention_group_and_report_window_zero() {
        let Some(fixture) = build_sliding_prefill_fixture(0).expect("full fixture") else {
            eprintln!("skipping full-attention dense-reader test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;

        adapter
            .gather_kv_for_prefill_sdpa(0, FIX_TOTAL)
            .expect("a full group keeps the window-blind dense gather");
        adapter
            .read_kv_range(0, 0, FIX_TOTAL)
            .expect("a full group keeps the window-blind host read");

        let (_k, _v, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, FIX_TOTAL)
            .expect("windowed gather on a full group");
        assert_eq!(window.tokens(), 0, "a full group has no window");
        assert!(!window.is_windowed());
        let (_k, _v, window) = adapter
            .read_kv_range_for_dense_attention(0, FIX_TOTAL)
            .expect("windowed host read on a full group");
        assert_eq!(window.tokens(), 0);
    }

    /// A sliding read must be refused for being OLD, not merely for being WIDE.
    ///
    /// The width refusal (`num_tokens > sliding_window`) is offset-blind, so a
    /// range whose length exactly equals the window slips through no matter
    /// how far below the live floor it starts. Measured on this fixture before
    /// the offset arm existed: the block table after prune is
    /// `[null, null, null, null, 5, 6]`, and `read_kv_range(0, 0, 16)`
    /// returned `Ok` with K/V reading back as all zeros where 1001..1016 /
    /// 1..16 were demonstrably written -- i.e. the reserved null block, which
    /// `LayerKVPool` allocates `StorageModePrivate` and never zeroes, so those
    /// bytes are formally UNDEFINED. The same read returns the written values
    /// before the prune, and the live tail still does after it, which is how
    /// we know the zeros are the null block and not the data.
    ///
    /// The floor is `block_table.num_tokens() - sliding_window`, the exact
    /// quantity `prune_sliding_window_for` derives its cutoff from. It is
    /// token-granular while the prune is block-granular, so this is strictly
    /// stricter than "touches the null block": it also refuses out-of-window
    /// positions still physically resident. That is deliberate -- those are
    /// the positions whose over-attention measured max|delta| 0.1245 against
    /// a windowed reference whose own RMS is 0.0356.
    ///
    /// Mutation caught: deleting the `start_pos < live_floor` arm makes this
    /// `Ok` and hands back null-block bytes.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_retired_sliding_range_is_refused_even_when_its_width_fits_the_window() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping retired-range refusal test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;
        assert_eq!(
            adapter.current_token_count(),
            FIX_TOTAL,
            "the fixture must have recorded the whole prefix plus chunk"
        );

        let refused = match adapter.read_kv_range(0, 0, WINDOW) {
            Ok(_) => panic!(
                "a retired sliding range must be refused: [0, {WINDOW}) is entirely below the \
                 live floor {} and sits on the never-written null block",
                FIX_TOTAL - WINDOW
            ),
            Err(e) => e,
        };
        assert!(
            refused.contains("read_kv_range_for_dense_attention"),
            "the refusal must name the windowed reader, got: {refused}"
        );
        assert!(
            refused.contains("out of window"),
            "the refusal must say the positions are out of window, got: {refused}"
        );

        // NON-REGRESSION, in the same test so the guard cannot silently become
        // over-strictness. The live tail starts exactly AT the floor, so the
        // comparison must be `<` and not `<=`.
        let (_k, values) = adapter
            .read_kv_range(0, FIX_TOTAL - WINDOW, WINDOW)
            .expect("a read starting exactly at the live floor stays legal");
        let first = values.to_float32().expect("live tail to_float32")[0];
        assert!(
            (first - (FIX_TOTAL - WINDOW + 1) as f32).abs() < 1e-3,
            "the live tail must return the written V[{}] = {}, got {first}",
            FIX_TOTAL - WINDOW,
            FIX_TOTAL - WINDOW + 1
        );
    }

    /// CONTROL for the live-tail guard: the two shapes it must never refuse.
    ///
    /// (1) A full-attention group. `sliding_window == 0` has no floor at all
    /// and the outer `if` must short-circuit, or every non-sliding paged model
    /// loses its host read.
    ///
    /// (2) gemma4 cold-tier sliding capture, which reads for PERSISTENCE and
    /// legitimately starts at position 0: `read_sliding_groups_at` computes
    /// `live_tokens = min(boundary, sliding_window)` then
    /// `start = boundary - live_tokens`, so `start == 0` whenever
    /// `boundary <= sliding_window`. It is not refused because it never asks
    /// for a retired range -- its own decline,
    /// `recorded.saturating_sub(start) > sliding_window -> Ok(None)`, is
    /// algebraically the same rule as `start < recorded - sliding_window`.
    /// Replaying its arithmetic over 729 (window, recorded, boundary) triples
    /// accepted 79 ranges and 0 of them violate the live-tail rule. Reading a
    /// retired range to persist it would be a legitimate intent, but no caller
    /// has it: the only candidate declines instead. So the refusal is blanket,
    /// and a persistence reader -- which must check block ids against the
    /// reserved null id rather than hand back undefined bytes -- stays unbuilt
    /// until something needs it.
    ///
    /// Window `FIX_TOTAL` reproduces (2): prune's cutoff saturates to 0 so
    /// nothing is retired, and the floor is 0, so the position-0 read lands on
    /// real data.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_live_tail_guard_spares_full_groups_and_the_cold_capture_shape() {
        const WINDOW: u32 = 16;

        let Some(fixture) = build_sliding_prefill_fixture(0).expect("full fixture") else {
            eprintln!("skipping live-tail control test: Metal GPU not available");
            return;
        };
        let mut full = fixture.adapter;
        full.read_kv_range(0, 0, WINDOW)
            .expect("a full group has no live floor: a position-0 read stays legal");
        full.read_kv_range(0, 0, FIX_TOTAL)
            .expect("a full group keeps the whole-context host read");

        // Cold-capture shape: recorded <= window, so nothing was retired and
        // `start = 0` is inside the live window by construction.
        let Some(fixture) = build_sliding_prefill_fixture(FIX_TOTAL).expect("wide-window fixture")
        else {
            eprintln!("skipping live-tail control test: Metal GPU not available");
            return;
        };
        let mut unpruned = fixture.adapter;
        assert_eq!(
            unpruned.current_token_count().saturating_sub(FIX_TOTAL),
            0,
            "with window == recorded the live floor must be 0"
        );
        let (_k, values) = unpruned
            .read_kv_range(0, 0, FIX_TOTAL)
            .expect("the cold-capture shape reads from position 0 by design");
        let first = values.to_float32().expect("cold capture to_float32")[0];
        assert!(
            (first - 1.0).abs() < 1e-3,
            "position 0 must return the written V[0] = 1, not null-block bytes, got {first}"
        );
    }

    /// `new_sliding` must refuse a window it cannot carry to the kernel.
    ///
    /// Six paged dispatch sites pass `self.sliding_window as i32`, and
    /// `mlx_paged_ops.cpp` rejects a negative window
    /// ("must be >= 0 (use 0 to disable the sliding mask)"). A window in
    /// `[2^31, 2^32-1]` survives every u32-shaped guard upstream and wraps to
    /// a negative i32 at the FFI boundary; on the kernel route that is a clean
    /// native error, but on a `create_causal_mask` route a negative width
    /// masks EVERY key (measured against real MLX: 0 of 96 cells kept vs 68
    /// causal) and the fused SDPA then returns the finite, plausible-looking
    /// uniform mean of all V rows -- no NaN, no error. Refusing at
    /// construction makes the six casts provably non-negative instead.
    ///
    /// Mutation caught: deleting the `i32::try_from` arm accepts 2^31 and
    /// 2^32-1.
    #[test]
    fn new_sliding_refuses_a_window_that_cannot_reach_the_kernels_i32_slot() {
        const BLOCK: u32 = 16;
        const NUM_BLOCKS: u32 = 16;
        // Same pool geometry as `build_sliding_prefill_fixture`, which is known
        // to construct on this machine -- a config that failed to build a pool
        // would make this test skip and pass for the wrong reason.
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            // Skip only for an absent GPU, the same specific string the rest of
            // this module matches on. The comment above says a pool failure
            // would make this test "pass for the wrong reason" -- a blanket skip
            // is exactly how that happens, so match the reason rather than
            // trusting the geometry.
            Err(e) if e.to_string().contains("Metal GPU not available") => {
                eprintln!("skipping new_sliding i32-window test: {e}");
                return;
            }
            Err(e) => panic!("pool construction failed for a non-GPU reason: {e}"),
        };
        let new_sliding = |window: u32| {
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(
                NUM_BLOCKS, NUM_BLOCKS, BLOCK,
            )));
            PagedKVCacheAdapter::new_sliding(allocator, Arc::clone(&pool), BLOCK, window, 128)
        };

        for window in [1u32 << 31, u32::MAX] {
            let refused = match new_sliding(window) {
                Ok(_) => {
                    panic!("sliding_window {window} wraps to a negative i32 and must be refused")
                }
                Err(e) => e,
            };
            assert!(
                refused.contains("i32") && refused.contains(&window.to_string()),
                "the refusal must name i32 and the offending value, got: {refused}"
            );
        }

        // CONTROL: every window a real checkpoint can carry stays accepted,
        // including the exact i32 boundary. Tightening this to a
        // context-derived bound would be wrong -- a window larger than the
        // context is legal and must stay representable.
        for window in [1u32, 512, 1024, 2048, i32::MAX as u32] {
            new_sliding(window)
                .unwrap_or_else(|e| panic!("sliding_window {window} must stay accepted, got: {e}"));
        }
        // And the pre-existing zero refusal keeps its own wording.
        let refused = match new_sliding(0) {
            Ok(_) => panic!("a zero window is not a sliding group"),
            Err(e) => e,
        };
        assert!(
            refused.contains("must be positive"),
            "the zero refusal must keep its wording, got: {refused}"
        );
    }

    /// After pruning, no route may read a position backed by the null block.
    ///
    /// `prune_sliding_window_for` documents that it relies on the attention
    /// mask to "mask every placeholder position before dereferencing its
    /// K/V", and `null_block` documents that "the paged attention mask
    /// guarantees placeholder positions are outside the live window". Window
    /// 0 broke that stated invariant. This pins it as a property of the mask
    /// rather than of the driver: every position whose block is the null
    /// block must be masked out for every query row.
    ///
    /// The pool is `StorageModePrivate` and explicitly not zeroed, so a
    /// dereference there is formally undefined. This test deliberately does
    /// NOT assert on the bytes -- they happen to read back as zeros on this
    /// machine, which would make a value-based test pass for the wrong
    /// reason. It asserts the placeholders are never reached at all.
    #[cfg(target_os = "macos")]
    #[test]
    fn pruned_null_block_positions_are_masked_out_for_every_query_row() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping null-block masking test: Metal GPU not available");
            return;
        };
        let adapter = fixture.adapter;
        let null_id = fixture.null_block_id;
        assert_ne!(null_id, u32::MAX, "a sliding adapter reserves a null block");

        // Which logical positions are backed by the null placeholder.
        let table = adapter.block_table_for(7).expect("request table");
        let mut placeholder_positions = Vec::new();
        for (logical_block, entry) in table.blocks().iter().enumerate() {
            if entry.block_id == null_id {
                let base = logical_block as u32 * FIX_BLOCK_SIZE;
                for off in 0..FIX_BLOCK_SIZE {
                    let pos = base + off;
                    if pos < FIX_TOTAL {
                        placeholder_positions.push(pos);
                    }
                }
            }
        }
        assert!(
            !placeholder_positions.is_empty(),
            "prune must have retired at least one block onto the null placeholder, \
             or this test proves nothing"
        );

        // The keep-mask the fixed dense routes build, read back as bools.
        let mask = crate::array::mask::create_causal_mask(
            FIX_CHUNK_LEN as i32,
            Some(FIX_PREFIX_LEN as i32),
            Some(WINDOW as i32),
        )
        .expect("windowed keep-mask");
        let keep = mask.to_float32().expect("mask to_float32");
        let total = FIX_TOTAL as usize;

        for row in 0..FIX_CHUNK_LEN as usize {
            for &pos in &placeholder_positions {
                let kept = keep[row * total + pos as usize] != 0.0;
                assert!(
                    !kept,
                    "query row {row} (abs pos {}) keeps position {pos}, which is backed \
                     by the never-written null block {null_id}. Reading it is undefined: \
                     the pool is StorageModePrivate and not zeroed.",
                    FIX_PREFIX_LEN as usize + row
                );
            }
        }
    }

    /// CONTROL: a FULL (non-windowed) adapter must be untouched.
    ///
    /// Regressing full attention to fix sliding would be a far worse trade
    /// than the bug. A global group's window is 0, which must mean "full
    /// causal" everywhere: the kernel routes pass 0 to the Metal kernel as
    /// the no-mask sentinel, and the dense routes must keep the fused causal
    /// kernel with NO explicit mask -- MLX dispatches a different kernel when
    /// a mask is present, with a different BF16 reduction order, and
    /// paged-vs-flat parity depends on that kernel not moving.
    #[cfg(target_os = "macos")]
    #[test]
    fn full_attention_prefill_routes_are_unaffected_by_the_window_plumbing() {
        let Some(fixture) = build_sliding_prefill_fixture(0).expect("full fixture") else {
            eprintln!("skipping full-attention control: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;
        assert_eq!(
            adapter.sliding_window(),
            0,
            "the control fixture must be a full-attention adapter"
        );

        let reference = windowed_reference(0);
        let scale = 1.0_f32 / (FIX_HEAD_SIZE as f32).sqrt();

        let q3 = MxArray::zeros(
            &[FIX_CHUNK_LEN as i64, FIX_NUM_Q_HEADS, FIX_HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q3.eval();
        let read_thd_head0 = |out: &MxArray| -> Vec<f32> {
            let values = out.to_float32().expect("output to_float32");
            (0..FIX_CHUNK_LEN as usize)
                .map(|t| values[t * FIX_NUM_Q_HEADS as usize * FIX_HEAD_SIZE as usize])
                .collect()
        };

        let varlen = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &q3, FIX_PREFIX_LEN, scale)
            .map(|o| read_thd_head0(&o))
            .expect("full-attention varlen prefill");
        let legacy = adapter
            .gather_kv_for_prefill_chunk(0, &q3, FIX_PREFIX_LEN, scale)
            .map(|o| read_thd_head0(&o))
            .expect("full-attention legacy prefill");

        // Dense route: window 0 => no explicit mask, fused causal kernel.
        let (keys, values) = adapter
            .gather_kv_for_prefill_sdpa(0, FIX_TOTAL)
            .expect("dense gather");
        let q4 = MxArray::zeros(
            &[1, FIX_NUM_Q_HEADS, FIX_CHUNK_LEN as i64, FIX_HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q4.eval();
        let dense =
            crate::array::attention::scaled_dot_product_attention_causal(&q4, &keys, &values, 1.0)
                .map(|o| read_bhtd_head0(&o))
                .expect("full-attention dense SDPA");

        for i in 0..FIX_CHUNK_LEN as usize {
            for (label, got) in [
                ("varlen", varlen[i]),
                ("legacy", legacy[i]),
                ("dense", dense[i]),
            ] {
                assert!(
                    (got - reference[i]).abs() < 0.05,
                    "full-attention {label} token {i} (abs pos {}): got {got}, \
                     full-causal reference {}. A non-windowed group must attend its \
                     entire causal context.",
                    FIX_PREFIX_LEN as usize + i,
                    reference[i]
                );
            }
        }
    }

    /// A turn that fails after `paged_prefill_attention` built its graph
    /// leaves the held workspace lazy on that graph; every reset must drop it
    /// so the next launch does not evaluate the abandoned turn. Mutation WS1:
    /// `release_request` keeps the workspace -> red.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_reset_drops_the_held_prefill_workspace() {
        if crate::test_support::paged_prefill_unsupported(
            "a_reset_drops_the_held_prefill_workspace",
        ) {
            return;
        }
        const ROWS: usize = 16;
        const KV_HEADS: usize = 2;
        const QUERY_HEADS: usize = 8;
        const DIM: usize = 128;
        let new_adapter = || {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: KV_HEADS as u32,
                head_size: DIM as u32,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(64),
                max_batch_size: Some(1),
            };
            match mlx_paged_attn::LayerKVPool::new(
                cfg,
                4,
                4,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(pool) => {
                    let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 16)));
                    Some(PagedKVCacheAdapter::new(allocator, Arc::new(pool), 16).unwrap())
                }
                Err(error) => {
                    eprintln!("skipping prefill workspace reset: {error}");
                    None
                }
            }
        };
        let bf16 = |salt: usize, heads: usize| {
            let data = (0..ROWS * heads * DIM)
                .map(|i| ((i * 7 + salt * 31) % 23) as f32 / 16.0 - 0.7)
                .collect::<Vec<_>>();
            MxArray::from_float32(&data, &[ROWS as i64, heads as i64, DIM as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let launch = |adapter: &mut PagedKVCacheAdapter, seq_id: u32, salt: usize| {
            adapter.reset_for_new_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks(ROWS as u32).unwrap();
            adapter
                .record_tokens(&(0..ROWS as u32).collect::<Vec<_>>())
                .unwrap();
            adapter
                .update_keys_values_native(0, &bf16(salt, KV_HEADS), &bf16(salt + 1, KV_HEADS), 0)
                .unwrap();
            let attention = adapter
                .paged_prefill_attention(
                    0,
                    &bf16(salt + 2, QUERY_HEADS),
                    0,
                    mlx_paged_attn::prefill_plan::Pass::Prefill,
                    1.0 / (DIM as f32).sqrt(),
                )
                .unwrap();
            assert!(adapter.prefill_workspace.is_some());
            attention
        };
        let Some(mut fresh) = new_adapter() else {
            return;
        };
        let reference = launch(&mut fresh, 1, 5).to_float32().unwrap().to_vec();
        let Some(mut adapter) = new_adapter() else {
            return;
        };

        drop(launch(&mut adapter, 1, 40));
        adapter.release_request().unwrap();
        assert!(
            adapter.prefill_workspace.is_none(),
            "release_request kept the workspace of the abandoned launch"
        );

        drop(launch(&mut adapter, 2, 40));
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(
            adapter.prefill_workspace.is_none(),
            "release_request_and_purge_prefix_cache kept the workspace"
        );

        drop(launch(&mut adapter, 3, 40));
        adapter.clear_native_graph_state();
        assert!(
            adapter.prefill_workspace.is_none(),
            "clear_native_graph_state kept the workspace"
        );

        let reused = launch(&mut adapter, 4, 5).to_float32().unwrap().to_vec();
        assert_eq!(reused, reference, "a launch on reused blocks drifted");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_k2_bf16_prefill_gather_matches_host_with_lazy_suffix() {
        const TOKENS: usize = 33;
        const HEADS: usize = 8;
        const DIM: usize = 128;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            num_kv_heads: HEADS as u32,
            head_size: DIM as u32,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping K2 BF16 prefill gather: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 16)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
        adapter.reset_for_new_request(11).unwrap();
        adapter.allocate_suffix_blocks(TOKENS as u32).unwrap();
        let token_ids: Vec<u32> = (0..TOKENS as u32).collect();
        let key_at = |token: usize, head: usize, dim: usize| {
            ((token * 17 + head * 3 + dim % 7) % 64) as f32 / 8.0
        };
        let value_at = |token: usize, head: usize, dim: usize| {
            ((token * 7 + head * 13 + dim) % 61) as f32 / 8.0
        };
        for (start, end) in [(0usize, 17usize), (17, TOKENS)] {
            adapter.record_tokens(&token_ids[start..end]).unwrap();
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for token in start..end {
                for head in 0..HEADS {
                    for dim in 0..DIM {
                        keys.push(key_at(token, head, dim));
                        values.push(value_at(token, head, dim));
                    }
                }
            }
            let shape = [(end - start) as i64, HEADS as i64, DIM as i64];
            let keys = MxArray::from_float32(&keys, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let values = MxArray::from_float32(&values, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            adapter
                .update_keys_values_native(0, &keys, &values, start as u32)
                .unwrap();
        }
        let (graph_k, graph_v) = adapter
            .gather_kv_for_prefill_sdpa(0, TOKENS as u32)
            .unwrap();
        for array in [&graph_k, &graph_v] {
            assert_eq!(
                array.shape().unwrap().as_ref(),
                &[1, HEADS as i64, TOKENS as i64, DIM as i64]
            );
            assert_eq!(array.dtype().unwrap(), DType::BFloat16);
        }
        let graph_k = graph_k.to_float32().unwrap();
        let graph_v = graph_v.to_float32().unwrap();
        let (host_k, host_v) = adapter.read_kv_range(0, 0, TOKENS as u32).unwrap();
        let host_k = host_k.to_float32().unwrap();
        let host_v = host_v.to_float32().unwrap();
        assert_eq!(graph_k.as_ref(), host_k.as_ref());
        assert_eq!(graph_v.as_ref(), host_v.as_ref());
        for head in 0..HEADS {
            for token in 0..TOKENS {
                for dim in 0..DIM {
                    let index = (head * TOKENS + token) * DIM + dim;
                    assert_eq!(graph_k[index], key_at(token, head, dim));
                    assert_eq!(graph_v[index], value_at(token, head, dim));
                }
            }
        }
        assert_eq!(adapter.current_token_count(), TOKENS as u32);
    }

    /// The strict entry takes only the most recently recorded suffix; the
    /// recorded entry takes any chunk inside `floor..recorded`, never below
    /// the floor or past the recorded tokens (a layer-major prefill records
    /// every window first and writes each at its own base).
    #[cfg(target_os = "macos")]
    #[test]
    fn recorded_write_entry_takes_inner_chunks_above_the_floor() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!("skipping recorded_write_entry_takes_inner_chunks_above_the_floor: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(11).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let rows = |seed: f32| {
            let bits: Vec<u16> = (0..4 * 64)
                .map(|i| f16::from_f32(seed + (i / 64) as f32).to_bits())
                .collect();
            MxArray::from_float16(&bits, &[4, 1, 64]).expect("rows")
        };
        let (k, v) = (rows(1.), rows(11.));
        match adapter.update_keys_values_native_recorded(0, &k, &v, 0, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping recorded_write_entry_takes_inner_chunks_above_the_floor: {e}");
                return;
            }
            Err(e) => panic!("the first window of a recorded prompt: {e}"),
        }
        let strict = adapter.update_keys_values_native(0, &k, &v, 0).unwrap_err();
        assert!(
            strict.contains("most recently recorded"),
            "the strict entry refuses a chunk below the suffix: {strict}"
        );
        adapter.update_keys_values_native(0, &k, &v, 4).unwrap();
        adapter
            .update_keys_values_native_recorded(1, &k, &v, 4, 0)
            .unwrap();
        let below = adapter
            .update_keys_values_native_recorded(1, &k, &v, 2, 4)
            .unwrap_err();
        assert!(
            below.contains("outside the recorded range 4..8"),
            "a chunk below the floor reaches the committed prefix: {below}"
        );
        let past = adapter
            .update_keys_values_native_recorded(1, &k, &v, 6, 0)
            .unwrap_err();
        assert!(
            past.contains("outside the recorded range 0..8"),
            "a chunk past the recorded tokens: {past}"
        );
        adapter.eval_pending_pool_writes().unwrap();
        adapter
            .update_keys_values_native_recorded(1, &k, &v, 0, 0)
            .unwrap();
        adapter.eval_pending_pool_writes().unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_prefill_sdpa_preserves_layout_and_native_dependency() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_sdpa_preserves_layout_and_native_dependency: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(11).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let mut k_bits = Vec::with_capacity(4 * 64);
        let mut v_bits = Vec::with_capacity(4 * 64);
        for token_idx in 0..4 {
            k_bits.extend(std::iter::repeat_n(
                f16::from_f32((token_idx + 1) as f32).to_bits(),
                64,
            ));
            v_bits.extend(std::iter::repeat_n(
                f16::from_f32((token_idx + 11) as f32).to_bits(),
                64,
            ));
        }
        let k = MxArray::from_float16(&k_bits, &[4, 1, 64]).expect("K input");
        let v = MxArray::from_float16(&v_bits, &[4, 1, 64]).expect("V input");
        // Keep the write lazy. The gather must consume the dependency-carrying
        // native pool arrays rather than wrapping raw physical buffers.
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_sdpa_preserves_layout_and_native_dependency: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected native write failure: {e}"),
        }

        let (gathered_k, gathered_v) = adapter
            .gather_kv_for_prefill_sdpa(0, 4)
            .expect("graph-native SDPA gather");
        for array in [&gathered_k, &gathered_v] {
            assert_eq!(array.ndim().unwrap(), 4);
            assert_eq!(array.shape_at(0).unwrap(), 1);
            assert_eq!(array.shape_at(1).unwrap(), 1);
            assert_eq!(array.shape_at(2).unwrap(), 4);
            assert_eq!(array.shape_at(3).unwrap(), 64);
            assert_eq!(array.dtype().unwrap(), DType::Float16);
        }

        let gathered_k = gathered_k.to_float32().expect("gathered K values");
        let gathered_v = gathered_v.to_float32().expect("gathered V values");
        for token_idx in 0..4 {
            let base = token_idx * 64;
            assert!((gathered_k[base] - (token_idx + 1) as f32).abs() < 0.01);
            assert!((gathered_v[base] - (token_idx + 11) as f32).abs() < 0.01);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_compute_routes_preserve_cached_prefix_authority_and_failed_gather_is_neutral() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!(
                    "skipping test_compute_routes_preserve_cached_prefix_authority_and_failed_gather_is_neutral: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter =
            PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 8).expect("adapter");

        // Publish one fully initialized block, then attach it as an actual
        // cross-request cache hit. The second request adds one token in a
        // fresh suffix block so both cached and request-owned authority are
        // represented in the snapshot below.
        let cached_tokens: Vec<u32> = (1..=8).collect();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&cached_tokens).unwrap();
        let k = MxArray::zeros(&[8, 1, 64], Some(DType::Float16)).expect("K zeros");
        let v = MxArray::ones(&[8, 1, 64], Some(DType::Float16)).expect("V ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_compute_routes_preserve_cached_prefix_authority_and_failed_gather_is_neutral: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected initial native write failure: {e}"),
        }
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 1);
        adapter.release_request().unwrap();

        let prompt_tokens: Vec<u32> = (1..=9).collect();
        adapter.reset_for_new_request(2).unwrap();
        let hit = adapter
            .find_cached_prefix(&prompt_tokens, &[], 0, false)
            .expect("cached prefix lookup");
        assert_eq!(hit.cached_token_count, 8);
        assert_eq!(hit.blocks.len(), 1);
        assert!(Arc::ptr_eq(
            &hit.blocks[0],
            &adapter.block_table().unwrap().blocks()[0]
        ));
        adapter
            .allocate_suffix_blocks(prompt_tokens.len() as u32)
            .unwrap();
        adapter.record_tokens(&prompt_tokens[8..]).unwrap();
        let tail_k = MxArray::zeros(&[1, 1, 64], Some(DType::Float16)).expect("tail K zeros");
        let tail_v = MxArray::ones(&[1, 1, 64], Some(DType::Float16)).expect("tail V ones");
        adapter
            .update_keys_values_native(0, &tail_k, &tail_v, 8)
            .expect("tail native write");
        drop(hit);

        let authority_snapshot = |adapter: &PagedKVCacheAdapter| {
            let table = adapter.block_table().expect("active block table");
            (
                adapter.cached_token_count(),
                adapter.current_token_count(),
                adapter.request_tokens().to_vec(),
                table
                    .blocks()
                    .iter()
                    .map(|block| {
                        (
                            block.block_id,
                            Arc::as_ptr(block) as usize,
                            block.get_ref_count(),
                        )
                    })
                    .collect::<Vec<_>>(),
                allocator.lock().unwrap().num_free_blocks(),
            )
        };
        let authority_before = authority_snapshot(&adapter);
        assert_eq!(authority_before.0, 8, "cached boundary must be one block");
        assert_eq!(authority_before.1, 9);

        // This is the deterministic pre-graph failure seam: the route asks
        // for one more context token than the adapter has recorded. A router
        // may recover by selecting paged attention, so the failed gather must
        // not change logical cache ownership, block identity, or boundaries.
        let gather_error = adapter
            .gather_kv_for_prefill_sdpa(0, 10)
            .err()
            .expect("over-recorded gather must fail");
        assert!(
            gather_error.contains("recorded token count 9"),
            "{gather_error}"
        );
        assert_eq!(authority_snapshot(&adapter), authority_before);

        let (gathered_k, gathered_v) = adapter
            .gather_kv_for_prefill_sdpa(0, 9)
            .expect("graph-native SDPA gather after rejected attempt");
        let gathered_k = gathered_k.to_float32().expect("gathered K values");
        let gathered_v = gathered_v.to_float32().expect("gathered V values");
        assert!(gathered_k.iter().all(|value| value.abs() < 0.01));
        assert!(gathered_v.iter().all(|value| (*value - 1.0).abs() < 0.01));
        assert_eq!(authority_snapshot(&adapter), authority_before);

        let q = MxArray::zeros(&[1, 2, 64], Some(DType::Float16)).expect("Q zeros");
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let paged = adapter
            .gather_kv_for_decode_graph(0, &q, scale, 1.0)
            .expect("paged graph fallback after rejected gather");
        let paged = paged.to_float32().expect("paged output values");
        assert!(paged.iter().all(|value| (*value - 1.0).abs() < 0.05));
        assert_eq!(authority_snapshot(&adapter), authority_before);

        adapter.release_request().unwrap();
    }

    /// **BF16 numerical correctness on Metal.** Production Qwen3.5 runs in
    /// BF16, so the gather path must route through the
    /// `paged_attention_bfloat16_t_cache_bfloat16_t_*` kernel rather than
    /// silently reinterpreting BF16 cache bytes through `(half, half)`.
    ///
    /// Setup: Q = zeros (BF16), K = zeros (BF16), V = ones (BF16). With
    /// scores = Q·K = 0 and softcap = 1 (no-op), softmax over a uniform
    /// score vector gives weights `1/N` for each of the `N = num_tokens`
    /// context positions. The attention output reduces to
    /// `sum_i (1/N) * V[i] = 1.0` — exact for any N within numeric BF16
    /// precision. The misrouted path (BF16 cache bytes read through `half`
    /// instantiation) would instead read BF16 1.0 (`0x3F80`) as half ≈
    /// `1.875`, so the test distinguishes correct routing from misroute by
    /// a wide margin.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_decode_bf16_numerical_correctness() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_gather_kv_for_decode_bf16_numerical_correctness: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(99).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[10, 20, 30, 40]).unwrap();

        // K = zeros, V = ones — both BF16. The gather kernel attends over
        // 4 context positions; with Q · K = 0 and softcap = 1, the softmax
        // is uniform and the output is the mean of V along the context
        // dimension == 1.0.
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::BFloat16)).expect("k zeros");
        let v = MxArray::ones(&[4, 1, 64], Some(DType::BFloat16)).expect("v ones");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_bf16_numerical_correctness: {e}");
                return;
            }
            Err(e) => {
                panic!("unexpected error from update_keys_values_native (BF16): {e}");
            }
        }

        // BF16 query of zeros — io_dtype must equal cache_dtype (BF16).
        let q = MxArray::zeros(&[1, 1, 64], Some(DType::BFloat16)).expect("q zeros");
        q.eval();

        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_decode_graph(0, &q, scale, 1.0) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_bf16_numerical_correctness: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_decode_graph (BF16): {e}"),
        };

        // The zero-copy output view preserves the BF16 io dtype.
        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 1);
        assert_eq!(out.shape_at(1).unwrap(), 1);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(out.dtype().unwrap(), DType::BFloat16);

        // The misrouted path (BF16 cache → half kernel) would produce
        // ~1.875 per element (half(0x3F80) = 1.875). Correct routing
        // produces 1.0 exactly. Any value below 1.5 is unambiguously the
        // correct route.
        let mut max_diff = 0.0_f32;
        let out_f32 = out.astype(DType::Float32).expect("astype f32");
        out_f32.eval();
        for i in 0..64 {
            let v = out_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            // 1.0 with BF16 round-trip + accumulator noise is ≤ 0.05 off.
            let diff = (v - 1.0_f32).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            // Hard upper bound that still rejects the misroute (1.875).
            assert!(
                v < 1.5,
                "output[{i}] = {v} suggests misrouted (half, half) kernel — \
                 BF16 cache bytes were reinterpreted as half. Expected ~1.0."
            );
        }
        assert!(
            max_diff < 0.05,
            "max diff vs 1.0 = {max_diff} exceeds BF16 rounding tolerance — \
             possible kernel misroute"
        );
    }

    /// `record_tokens` lazily allocates additional blocks when the new
    /// tokens cross a block boundary, so a small pool exhausting mid-decode
    /// must surface a clean `Err` (not a silent overshoot of the
    /// allocated capacity that would later read past the end of the
    /// uploaded `block_tables` buffer in `gather_kv_for_decode`). Replaces
    /// the older "record then gather sees overflow" scenario which is
    /// unreachable now that `record_tokens` performs lazy allocation.
    /// CPU-only — graceful skip when no Metal device is present.
    #[test]
    fn test_record_tokens_lazy_alloc_errs_on_pool_exhaustion() {
        // 2-block pool with block_size = 4 → 8-slot capacity total.
        let Some(mut adapter) = maybe_adapter(new_allocator(2, 4), 4) else {
            eprintln!(
                "skipping test_record_tokens_lazy_alloc_errs_on_pool_exhaustion: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Reserve 1 block for the prompt suffix. Decode-time record_tokens
        // calls grow the table on demand. Each block holds 4 tokens; the
        // pool only has 2 blocks total → record_tokens MUST fail trying to
        // fit a 9th token.
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.num_allocated_blocks(), 1);
        // Decode tokens 5..=8 — block boundary at 5 grows to 2 blocks.
        adapter.record_tokens(&[5]).unwrap();
        assert_eq!(adapter.num_allocated_blocks(), 2);
        adapter.record_tokens(&[6, 7, 8]).unwrap();
        assert_eq!(adapter.num_allocated_blocks(), 2);
        assert_eq!(adapter.current_token_count(), 8);
        // 9th token requires a 3rd block; the 2-block pool is exhausted.
        let res = adapter.record_tokens(&[9]);
        assert!(
            res.is_err(),
            "expected pool-exhaustion error from lazy alloc"
        );
        let msg = res.err().unwrap();
        assert!(
            msg.starts_with("context_length_exceeded:"),
            "error must expose the recoverable context-capacity marker, got: {msg}"
        );
        // Caller-visible state must be unchanged on failure (token cursor
        // and block table not advanced past the prior successful state).
        assert_eq!(adapter.current_token_count(), 8);
        assert_eq!(adapter.num_allocated_blocks(), 2);
    }

    // ------------------------ read_kv_range ------------------------
    //
    // CPU-only error-path tests use `maybe_adapter` which gracefully skips on
    // no-Metal hosts. The Metal happy-path test below allocates a real
    // `LayerKVPool` and skips when Metal is unavailable.

    /// `read_kv_range` must reject calls before any request is active.
    #[test]
    fn test_read_kv_range_no_active_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_no_active_request: Metal unavailable");
            return;
        };
        let res = adapter.read_kv_range(0, 0, 1);
        assert!(res.is_err(), "expected error before reset_for_new_request");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("reset_for_new_request"),
            "error must mention missing request, got: {msg}"
        );
    }

    /// Out-of-range layer index must error.
    #[test]
    fn test_read_kv_range_layer_out_of_bounds() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_layer_out_of_bounds: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        // Pool has num_layers = 2 (validation_test_config); 99 is far out of range.
        let res = adapter.read_kv_range(99, 0, 1);
        assert!(res.is_err(), "expected layer_idx OOB error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_idx") || msg.contains("out of range"),
            "error must mention layer_idx, got: {msg}"
        );
    }

    /// Range exceeding recorded token count must error rather than reading
    /// uninitialized cache slots.
    #[test]
    fn test_read_kv_range_exceeds_recorded() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_exceeds_recorded: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3]).unwrap();
        // Try to read 4 tokens [0, 4); only 3 recorded.
        let res = adapter.read_kv_range(0, 0, 4);
        assert!(res.is_err(), "expected out-of-range error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("exceeds") || msg.contains("recorded"),
            "error must mention recorded token count, got: {msg}"
        );
    }

    /// `read_kv_range` with `num_tokens == 0` must reject — calling the
    /// kernel-free path with an empty range is still a programming bug.
    #[test]
    fn test_read_kv_range_zero_tokens() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_zero_tokens: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2]).unwrap();
        let res = adapter.read_kv_range(0, 0, 0);
        assert!(res.is_err(), "expected num_tokens == 0 rejection");
    }

    /// **Metal happy path**: write 8 tokens via `update_keys_values`, then
    /// read positions [0, 4) via `read_kv_range`. Asserts shape and (since
    /// V was filled with ones) that the readback also returns ones for the
    /// V tensor — round-trip correctness check on the host-side gather
    /// math. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_read_kv_range_round_trip_bf16() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_read_kv_range_round_trip_bf16: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        // Write 8 tokens: K = zeros, V = ones (BFloat16). The cache layout
        // is identical for K and V at the byte level for V (no x split), so
        // round-tripping `1.0` through V is a tight regression on the host
        // gather math. K = zeros also round-trips trivially; the goal is
        // shape + finite-value sanity for K and value-correctness for V.
        let k = MxArray::zeros(&[8, 1, 64], Some(DType::BFloat16)).expect("k zeros");
        let v = MxArray::ones(&[8, 1, 64], Some(DType::BFloat16)).expect("v ones");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_read_kv_range_round_trip_bf16: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        let (k_out, v_out) = match adapter.read_kv_range(0, 0, 4) {
            Ok(t) => t,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_read_kv_range_round_trip_bf16: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from read_kv_range: {e}"),
        };

        // Shape: [1, num_kv_heads=1, num_tokens=4, head_size=64].
        assert_eq!(k_out.ndim().unwrap(), 4);
        assert_eq!(k_out.shape_at(0).unwrap(), 1);
        assert_eq!(k_out.shape_at(1).unwrap(), 1);
        assert_eq!(k_out.shape_at(2).unwrap(), 4);
        assert_eq!(k_out.shape_at(3).unwrap(), 64);
        assert_eq!(k_out.dtype().unwrap(), DType::BFloat16);
        assert_eq!(v_out.ndim().unwrap(), 4);
        assert_eq!(v_out.shape_at(2).unwrap(), 4);
        assert_eq!(v_out.shape_at(3).unwrap(), 64);
        assert_eq!(v_out.dtype().unwrap(), DType::BFloat16);

        // V correctness: every element must be 1.0 (BF16 round-trip exact).
        // Materialize via astype(Float32) for elementwise inspection.
        let v_f32 = v_out
            .astype(DType::Float32)
            .expect("astype f32 on V")
            .reshape(&[4 * 64])
            .expect("flatten V");
        v_f32.eval();
        for i in 0..(4 * 64) {
            let elem = v_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                (elem - 1.0_f32).abs() < 0.01,
                "V[{i}] = {elem}, expected 1.0 (BF16 round-trip; failure indicates host \
                 gather math bug)"
            );
        }

        // K correctness: every element must be 0.0.
        let k_f32 = k_out
            .astype(DType::Float32)
            .expect("astype f32 on K")
            .reshape(&[4 * 64])
            .expect("flatten K");
        k_f32.eval();
        for i in 0..(4 * 64) {
            let elem = k_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                elem.abs() < 0.01,
                "K[{i}] = {elem}, expected 0.0 (initial K was zeros)"
            );
        }
    }

    /// **Growth happy path**: an adapter over a 4-block pool with a 16-block
    /// max grows on allocation exhaustion. Asserts the target arithmetic
    /// (`min(max, max(2*current, current+needed))`), that growth precedes
    /// eviction (a cache-only prefix block survives both grows), that
    /// post-grow writes land in the new buffers (round-trip via
    /// `read_kv_range`), and that the growth notifier fires once per grow
    /// with the new total bytes. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        let notifications: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let notifications = Arc::clone(&notifications);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notifications.lock().unwrap().push(bytes);
            })));
        }

        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 0);

        // Request A writes 8 tokens (1 block), registers the full block in
        // the prefix cache, and releases — leaving exactly one evictable
        // cache-only block (refcount 1) plus 3 free blocks.
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let k = MxArray::from_bfloat16(&vec![0u16; 8 * 64], &[8, 1, 64]).expect("k zeros");
        let v = MxArray::from_bfloat16(&vec![0x3f80u16; 8 * 64], &[8, 1, 64]).expect("v ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 1);
        adapter.release_request().unwrap();
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(allocator.num_free_blocks(), 3);
            assert_eq!(allocator.num_evictable_blocks(), 1);
        }

        // Request B needs 5 blocks with 3 free + 1 evictable = 4 available:
        // growth must engage BEFORE any eviction, so request A's cached
        // block survives. The grow is sized by the shortfall (5 - 4 = 1), so
        // the doubling floor dominates: min(16, max(2*4, 4+1)) = 8 blocks.
        adapter.reset_for_new_request(8).unwrap();
        let allocated = adapter.allocate_suffix_blocks(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(pool.num_blocks(), 8, "pool must grow to 8 blocks");
        assert_eq!(pool.generation(), 1);
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(
                allocator.num_blocks(),
                8,
                "allocator must track the grown pool"
            );
            assert_eq!(
                allocator.num_evictable_blocks(),
                1,
                "grow must precede eviction: request A's cached block must survive"
            );
        }
        let notified = notifications.lock().unwrap().clone();
        assert_eq!(notified.len(), 1, "notifier must fire once per grow");
        assert_eq!(
            notified[0],
            pool.total_bytes(),
            "notifier receives the pool's new total bytes"
        );

        // Write all 40 tokens: V = 2.0. Round-trip: every element must read
        // back 2.0, proving the writes landed in the grown buffers.
        adapter
            .record_tokens(&(11..=50).collect::<Vec<u32>>())
            .unwrap();
        let k2 = MxArray::from_bfloat16(&vec![0u16; 40 * 64], &[40, 1, 64]).expect("k2 zeros");
        let v2 = MxArray::from_bfloat16(&vec![0x4000u16; 40 * 64], &[40, 1, 64]).expect("v2 twos");
        match adapter.update_keys_values_native(0, &k2, &v2, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from second update_keys_values_native: {e}"),
        }

        let (_k_out, v_out) = match adapter.read_kv_range(0, 0, 40) {
            Ok(t) => t,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from read_kv_range: {e}"),
        };
        let v_f32 = v_out
            .astype(DType::Float32)
            .expect("astype f32 on V")
            .reshape(&[40 * 64])
            .expect("flatten V");
        v_f32.eval();
        for i in 0..(40 * 64) {
            let elem = v_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                (elem - 2.0).abs() < 0.01,
                "V[{i}] = {elem}, expected 2.0 (post-grow write must land in the new buffers)"
            );
        }

        // Second exhaustion: current=8, needed=8, free+evictable=3 ->
        // shortfall 5, min(16, max(2*8, 8+5)) = 16, capped at the pool max.
        // The evictable cached block still survives.
        let allocated = adapter.allocate_suffix_blocks(64).unwrap();
        assert_eq!(allocated, 8);
        assert_eq!(pool.num_blocks(), 16, "second grow reaches the pool max");
        assert_eq!(pool.generation(), 2);
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(
                allocator.num_evictable_blocks(),
                1,
                "grow must still precede eviction after the second grow"
            );
        }
        let notified = notifications.lock().unwrap().clone();
        assert_eq!(notified.len(), 2, "notifier must fire once per grow");
        assert_eq!(notified[1], pool.total_bytes());
    }

    /// A runway pool with extent growth grows by whole extents of the
    /// shortfall over its FREE blocks, before `allocate` may evict a cached
    /// block, at prompt allocation and at decode: 4 blocks + one 3-block
    /// extent = 7, then 10. Mutations: count evictable blocks as available
    /// in `grow_shortfall` → red (pool 4, the cached block evicted); ignore
    /// `extent_growth_blocks` in `try_grow_pool` → red (pool 8, doubled).
    #[cfg(target_os = "macos")]
    #[test]
    fn extent_pool_grows_one_extent_before_evicting_cached_blocks() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping extent_pool_grows_one_extent_before_evicting_cached_blocks: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));

        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let k = MxArray::from_bfloat16(&vec![0u16; 8 * 64], &[8, 1, 64]).expect("k zeros");
        let v = MxArray::from_bfloat16(&vec![0x3f80u16; 8 * 64], &[8, 1, 64]).expect("v ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping extent_pool_grows_one_extent_before_evicting_cached_blocks: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 1);
        adapter.release_request().unwrap();
        let evictable = || allocator.lock().unwrap().num_evictable_blocks();
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 3);
        assert_eq!(evictable(), 1);

        adapter.reset_for_new_request(8).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(32).unwrap(), 4);
        assert_eq!(pool.num_blocks(), 7, "one extent past the free blocks");
        assert_eq!(evictable(), 1, "the cached block survives the grow");

        adapter
            .record_tokens(&(11..43).collect::<Vec<u32>>())
            .unwrap();
        assert_eq!(adapter.reserve_rows(24).unwrap(), 3);
        assert_eq!(pool.num_blocks(), 10, "decode grows one more extent");
        assert_eq!(evictable(), 1, "the cached block survives the decode grow");
    }

    /// Geometric extent growth doubles in extent-aligned jumps (`4 -> 8 -> 16 -> 24`
    /// with `min_extent = 4, max_step_blocks = 8`), preserves `extent`-aligned shrink
    /// granularity, and steps down by halves to the linear extent when either the
    /// headroom probe or a `PoolAdmission` governor declines the larger geometric jump.
    #[cfg(target_os = "macos")]
    #[test]
    fn geometric_extent_growth_doubles_aligned_and_steps_down_on_decline() {
        let make_adapter = |initial: u32,
                            max_blocks: u32|
         -> Option<(
            Arc<Mutex<BlockAllocator>>,
            Arc<mlx_paged_attn::LayerKVPool>,
            PagedKVCacheAdapter,
        )> {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 8,
                num_kv_heads: 1,
                head_size: 64,
                num_layers: 2,
                gpu_memory_mb: 256,
                max_seq_len: Some(max_blocks * 8),
                max_batch_size: Some(2),
            };
            let pool = match mlx_paged_attn::LayerKVPool::new(
                cfg,
                initial,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(p) => Arc::new(p),
                Err(e) => {
                    eprintln!(
                        "skipping geometric_extent_growth_doubles_aligned_and_steps_down_on_decline: {e}"
                    );
                    return None;
                }
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(initial, max_blocks, 8)));
            let adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
                .expect("adapter");
            Some((allocator, pool, adapter))
        };

        // 1. Unconstrained geometric progression with `min_extent = 4, max_step = 8`:
        //    4 -> +4 = 8 -> +8 = 16 -> +8 (capped by max_step) = 24.
        let Some((_alloc, pool, mut adapter)) = make_adapter(4, 32) else {
            return;
        };
        adapter.set_extent_growth_geometric(4, 8);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), 8, "4 + 4 = 8");
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), 16, "8 + 8 = 16");
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), 24, "16 + min(16, max_step=8) = 24");

        // 2. macOS headroom probe declines the geometric jump (16 -> 32) and the half-step
        //    (16 -> 24), admitting only the linear extent (16 -> 20).
        let Some((_alloc2, pool2, mut adapter2)) = make_adapter(16, 48) else {
            return;
        };
        adapter2.set_extent_growth_geometric(4, 16);
        let probed = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let probed = Arc::clone(&probed);
            adapter2.set_grow_headroom_probe_override(Some(Arc::new(move |target| {
                probed.lock().unwrap().push(target);
                Ok(target.min(20))
            })));
        }
        assert!(adapter2.try_grow_pool(1));
        assert_eq!(
            pool2.num_blocks(),
            20,
            "stepped down to linear extent 16 + 4"
        );
        assert_eq!(*probed.lock().unwrap(), vec![32, 24, 20]);

        // 3. Governor `PoolAdmission` declines the geometric jump (16 -> 32) and admits the
        //    half-step (16 -> 24), then on the next grow admits only the linear extent (24 -> 28).
        struct CapAdmission {
            max_bytes: Arc<Mutex<u64>>,
            asked: Arc<Mutex<Vec<u64>>>,
        }
        impl PoolAdmission for CapAdmission {
            fn admit_grow(
                &self,
                bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.asked.lock().unwrap().push(bytes);
                if bytes > *self.max_bytes.lock().unwrap() {
                    return false;
                }
                grow().unwrap_or(false)
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }
        let Some((_alloc3, pool3, mut adapter3)) = make_adapter(16, 64) else {
            return;
        };
        adapter3.set_extent_growth_geometric(4, 16);
        let asked = Arc::new(Mutex::new(Vec::<u64>::new()));
        let allow_24 = adapter3.grow_admission_bytes(24).expect("bytes for 24");
        let max_bytes = Arc::new(Mutex::new(allow_24));
        adapter3.set_admission(Arc::new(CapAdmission {
            max_bytes: Arc::clone(&max_bytes),
            asked: Arc::clone(&asked),
        }));
        assert!(adapter3.try_grow_pool(1));
        assert_eq!(pool3.num_blocks(), 24, "governor stepped down 32 -> 24");
        assert_eq!(asked.lock().unwrap().len(), 2, "probed 32 then admitted 24");

        // Next grow from 24: geometric wants 24+16=40, half=32, linear=28; allow only 28!
        asked.lock().unwrap().clear();
        *max_bytes.lock().unwrap() = adapter3.grow_admission_bytes(28).expect("bytes for 28");
        assert!(adapter3.try_grow_pool(1));
        assert_eq!(
            pool3.num_blocks(),
            28,
            "governor stepped down 40 -> 32 -> 28"
        );
        assert_eq!(
            asked.lock().unwrap().len(),
            3,
            "probed 40, 32, then admitted 28"
        );
    }

    /// Finding 2 regression: when Metal rejects the larger geometric extent
    /// AFTER governor admission (or headroom probe approval), `try_grow_pool`
    /// must distinguish an untouched failure from a partial grow, step down
    /// through halves to the smaller linear extent on untouched failure, and
    /// reconcile partial-grow layers cleanly via `finish_pending_shrink`.
    #[cfg(target_os = "macos")]
    #[test]
    fn geometric_extent_growth_falls_back_to_linear_after_driver_rejection() {
        let make_adapter = |initial: u32,
                            max_blocks: u32,
                            num_layers: usize|
         -> Option<(
            Arc<Mutex<BlockAllocator>>,
            Arc<mlx_paged_attn::LayerKVPool>,
            PagedKVCacheAdapter,
        )> {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 8,
                num_kv_heads: 1,
                head_size: 64,
                num_layers: num_layers as u32,
                gpu_memory_mb: 256,
                max_seq_len: Some(max_blocks * 8),
                max_batch_size: Some(2),
            };
            let pool = match mlx_paged_attn::LayerKVPool::new(
                cfg,
                initial,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(p) => Arc::new(p),
                Err(e) => {
                    eprintln!(
                        "skipping geometric_extent_growth_falls_back_to_linear_after_driver_rejection: {e}"
                    );
                    return None;
                }
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(initial, max_blocks, 8)));
            let adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
                .expect("adapter");
            Some((allocator, pool, adapter))
        };

        struct AdmitAll {
            asked: Arc<Mutex<Vec<u64>>>,
            driver_rejects: Arc<Mutex<Vec<u64>>>,
        }
        impl PoolAdmission for AdmitAll {
            fn admit_grow(
                &self,
                bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.asked.lock().unwrap().push(bytes);
                match grow() {
                    Ok(grew) => grew,
                    Err(_) => {
                        self.driver_rejects.lock().unwrap().push(bytes);
                        false
                    }
                }
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        // 1. Governor admits geometric 16 -> 32; Metal rejects > 20 untouched ->
        //    steps down 32 -> 24 -> 20 (linear fallback) and succeeds.
        let Some((alloc1, pool1, mut adapter1)) = make_adapter(16, 64, 2) else {
            return;
        };
        adapter1.set_extent_growth_geometric(4, 16);
        let asked1 = Arc::new(Mutex::new(Vec::<u64>::new()));
        let rejects1 = Arc::new(Mutex::new(Vec::<u64>::new()));
        adapter1.set_admission(Arc::new(AdmitAll {
            asked: Arc::clone(&asked1),
            driver_rejects: Arc::clone(&rejects1),
        }));
        let attempted1 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted1 = Arc::clone(&attempted1);
            adapter1.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted1.lock().unwrap().push(target);
                if target > 20 {
                    return Err(format!("Metal driver rejected {target}-block buffer"));
                }
                pool.grow_to(target)
            })));
        }
        let notified1 = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified1 = Arc::clone(&notified1);
            adapter1.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified1.lock().unwrap().push(bytes);
            })));
        }
        let block_bytes1 = adapter1.bytes_per_block().expect("bytes per block");
        assert!(
            adapter1.try_grow_pool(1),
            "untouched driver rejection on geometric target must fall back to linear extent"
        );
        assert_eq!(*attempted1.lock().unwrap(), vec![32, 24, 20]);
        assert_eq!(asked1.lock().unwrap().len(), 3);
        assert_eq!(rejects1.lock().unwrap().len(), 2);
        assert_eq!(pool1.num_blocks(), 20);
        assert_eq!(alloc1.lock().unwrap().num_blocks(), 20);
        assert_eq!(*notified1.lock().unwrap(), vec![20 * block_bytes1]);

        // 2. Non-admission macOS headroom probe approves 32; Metal rejects > 20 untouched ->
        //    steps down 32 -> 24 -> 20 and succeeds.
        let Some((alloc2, pool2, mut adapter2)) = make_adapter(16, 64, 2) else {
            return;
        };
        adapter2.set_extent_growth_geometric(4, 16);
        adapter2.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let attempted2 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted2 = Arc::clone(&attempted2);
            adapter2.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted2.lock().unwrap().push(target);
                if target > 20 {
                    return Err(format!("Metal driver rejected {target}-block buffer"));
                }
                pool.grow_to(target)
            })));
        }
        assert!(
            adapter2.try_grow_pool(1),
            "headroom-probe path must also fall back to linear extent after untouched failure"
        );
        assert_eq!(*attempted2.lock().unwrap(), vec![32, 24, 20]);
        assert_eq!(pool2.num_blocks(), 20);
        assert_eq!(alloc2.lock().unwrap().num_blocks(), 20);

        // 3. Partial grow failure: layers 2..4 already grew to 32 before failing ->
        //    reconciles oversized layers back to 16 via `finish_pending_shrink`, then
        //    succeeds on linear fallback 20 with uniform layer sizes (`!shrink_pending`).
        let Some((alloc3, pool3, mut adapter3)) = make_adapter(16, 64, 4) else {
            return;
        };
        adapter3.set_extent_growth_geometric(4, 16);
        adapter3.set_admission(Arc::new(AdmitAll {
            asked: Arc::new(Mutex::new(Vec::new())),
            driver_rejects: Arc::new(Mutex::new(Vec::new())),
        }));
        let attempted3 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted3 = Arc::clone(&attempted3);
            adapter3.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted3.lock().unwrap().push(target);
                if target > 20 {
                    // Simulate a partial grow leaving layers 2..4 at `target` while
                    // `num_blocks()` remains 16 (`shrink_pending() == true`).
                    pool.grow_to(target)?;
                    mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
                    let _ = pool.shrink_to(16);
                    mlx_paged_attn::set_shrink_fail_at_layer(None);
                    return Err(format!("Metal partial grow failure at {target} blocks"));
                }
                pool.grow_to(target)
            })));
        }
        let block_bytes3 = adapter3.bytes_per_block().expect("bytes per block");
        assert!(
            adapter3.try_grow_pool(1),
            "reconciled partial grow should safely step down and succeed on linear extent"
        );
        assert_eq!(*attempted3.lock().unwrap(), vec![32, 24, 20]);
        assert_eq!(pool3.num_blocks(), 20);
        assert_eq!(alloc3.lock().unwrap().num_blocks(), 20);
        assert!(!pool3.shrink_pending());
        assert_eq!(pool3.total_bytes(), 20 * block_bytes3);

        // 4. Unreconcilable partial grow: when `finish_pending_shrink` cannot restore
        //    uniform layer sizes, `try_grow_pool` must abort immediately without retrying
        //    smaller targets and must notify the exact actual layer bytes.
        let Some((alloc4, pool4, mut adapter4)) = make_adapter(16, 64, 4) else {
            return;
        };
        adapter4.set_extent_growth_geometric(4, 16);
        adapter4.set_admission(Arc::new(AdmitAll {
            asked: Arc::new(Mutex::new(Vec::new())),
            driver_rejects: Arc::new(Mutex::new(Vec::new())),
        }));
        let notified4 = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified4 = Arc::clone(&notified4);
            adapter4.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified4.lock().unwrap().push(bytes);
            })));
        }
        let attempted4 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted4 = Arc::clone(&attempted4);
            adapter4.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted4.lock().unwrap().push(target);
                pool.grow_to(target)?;
                mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
                let _ = pool.shrink_to(16);
                // Keep SHRINK_FAIL_AT_LAYER armed so `finish_pending_shrink` also stops at layer 2.
                Err(format!("Metal partial grow failure at {target} blocks"))
            })));
        }
        let grew4 = adapter4.try_grow_pool(1);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert!(
            !grew4,
            "unreconcilable partial grow must abort instead of retrying smaller targets"
        );
        assert_eq!(*attempted4.lock().unwrap(), vec![32]);
        assert_eq!(pool4.num_blocks(), 16);
        assert_eq!(alloc4.lock().unwrap().num_blocks(), 16);
        assert!(pool4.shrink_pending());
        assert_eq!(
            notified4.lock().unwrap().last().copied(),
            Some(pool4.total_bytes()),
            "notifier must hold exact actual pool bytes after partial grow"
        );
    }

    /// A runway pool of 4 blocks grown by two 3-block extents to 10, then
    /// released with 7 blocks cached: a cut that evicts nothing frees only
    /// the free tail extent (10 -> 7); a cut that may evict takes the
    /// chain's tail blocks and stops at the runway (4), the chain head still
    /// hits, the notifier sees every total, and the pool grows again.
    /// Mutations: record a 1-block floor in `set_extent_growth` → red (pool
    /// 1 ≠ 4); drop the notifier call in `try_release_pool_extents` → red
    /// (stale bytes).
    #[cfg(target_os = "macos")]
    #[test]
    fn runway_pool_releases_free_extents_down_to_the_runway() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping runway_pool_releases_free_extents_down_to_the_runway: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let notifications: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let notifications = Arc::clone(&notifications);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notifications.lock().unwrap().push(bytes);
            })));
        }
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let extent_bytes = 3 * block_bytes;
        let tokens: Vec<u32> = (1..=56).collect();

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        assert_eq!(pool.num_blocks(), 10);
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 7);
        adapter.release_request().unwrap();
        assert_eq!(allocator.lock().unwrap().num_evictable_blocks(), 7);

        assert_eq!(
            adapter.try_release_pool_extents(2 * extent_bytes, false),
            3 * block_bytes
        );
        assert_eq!(pool.num_blocks(), 7);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 7);
        assert_eq!(allocator.lock().unwrap().num_evictable_blocks(), 7);
        assert_eq!(adapter.try_release_pool_extents(extent_bytes, false), 0);

        assert_eq!(
            adapter.try_release_pool_extents(3 * extent_bytes, true),
            3 * block_bytes
        );
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);
        assert_eq!(adapter.try_release_pool_extents(extent_bytes, true), 0);
        {
            let mut allocator = allocator.lock().unwrap();
            let (hit, cached) = allocator.find_longest_cache_hit(&tokens, 8, &[], 0);
            assert_eq!(cached, 32, "the chain head survives");
            for block in hit {
                allocator.free(block);
            }
        }
        let totals: Vec<u64> = [10u64, 7, 4]
            .iter()
            .map(|blocks| blocks * block_bytes)
            .collect();
        assert_eq!(*notifications.lock().unwrap(), totals);
        assert_eq!(pool.total_bytes(), 4 * block_bytes);

        adapter.reset_for_new_request(8).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        assert_eq!(
            pool.num_blocks(),
            16,
            "the pool grows again from the runway"
        );
    }

    /// A 4-layer runway pool grown to 10 whose 10 -> 4 cut fails at layer 2:
    /// the allocator and pool report 4 blocks while layers 2 and 3 still hold
    /// 10. The next reclaim, with no new cut left at the runway, gives them
    /// back and notifies the measured total; the cached chain head still hits, a third reclaim frees
    /// nothing, and the pool grows again.
    /// Mutations: drop `&& !pending` from the guard in
    /// `try_release_pool_extents` → red (retry returns 0); drop the notifier
    /// call in `finish_pending_shrink` → red (stale last notification).
    #[cfg(target_os = "macos")]
    #[test]
    fn failed_pool_cut_is_finished_by_the_next_reclaim_at_the_runway() {
        const NAME: &str = "failed_pool_cut_is_finished_by_the_next_reclaim_at_the_runway";
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping {NAME}: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let notifications: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let notifications = Arc::clone(&notifications);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notifications.lock().unwrap().push(bytes);
            })));
        }
        let last_notified = || {
            *notifications
                .lock()
                .unwrap()
                .last()
                .expect("a notification")
        };
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let layer_block_bytes = block_bytes / 4;
        let extent_bytes = 3 * block_bytes;
        let tokens: Vec<u32> = (1..=32).collect();

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        assert_eq!(pool.num_blocks(), 10);
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 4);
        adapter.release_request().unwrap();

        mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
        let released = adapter.try_release_pool_extents(2 * extent_bytes, false);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert_eq!(released, 2 * 6 * layer_block_bytes, "layers 0 and 1 shrank");
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);
        assert_eq!(pool.num_blocks(), 4);
        assert!(pool.shrink_pending(), "layers 2 and 3 still hold 10 blocks");
        assert_eq!(
            pool.total_bytes(),
            (2 * 4 + 2 * 10) * layer_block_bytes,
            "layers 2 and 3 keep 10 blocks"
        );
        assert_eq!(last_notified(), pool.total_bytes());

        assert_eq!(
            adapter.try_release_pool_extents(extent_bytes, false),
            2 * 6 * layer_block_bytes,
            "the next reclaim finishes layers 2 and 3"
        );
        assert!(!pool.shrink_pending());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.total_bytes(), 4 * block_bytes);
        assert_eq!(last_notified(), 4 * block_bytes);
        {
            let mut allocator = allocator.lock().unwrap();
            assert_eq!(allocator.num_blocks(), 4);
            let (hit, cached) = allocator.find_longest_cache_hit(&tokens, 8, &[], 0);
            assert_eq!(cached, 32, "the cached chain survives");
            for block in hit {
                allocator.free(block);
            }
        }

        assert_eq!(adapter.try_release_pool_extents(extent_bytes, false), 0);
        assert_eq!(adapter.try_release_pool_extents(extent_bytes, true), 0);

        adapter.reset_for_new_request(8).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(24).unwrap(), 3);
        assert_eq!(pool.num_blocks(), 7, "the pool grows again from the runway");
        assert!(!pool.shrink_pending());
        assert_eq!(pool.total_bytes(), 7 * block_bytes);
    }

    /// A 4-layer pool whose 10 -> 4 cut fails at layer 2 holds layers
    /// [4,4,10,10] under a 4-block count. A grow to 7 with no reclaim in
    /// between peaks at 41 layer-blocks (layer 2 allocates its 7 while its
    /// 10 is alive), so it reserves 13 beside the new 28, not one average
    /// layer, and still lands every layer at 7.
    /// Mutation: average the old layers in `pool_grow_reserved_bytes`
    /// (`total.div_ceil(layers)`) → red (7 ≠ 13 layer-blocks).
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_after_a_failed_cut_reserves_its_real_layer_peak() {
        const NAME: &str = "grow_after_a_failed_cut_reserves_its_real_layer_peak";
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping {NAME}: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let layer_block_bytes = block_bytes / 4;
        let extent_bytes = 3 * block_bytes;

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        adapter.release_request().unwrap();
        mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
        adapter.try_release_pool_extents(2 * extent_bytes, false);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(
            pool.layer_bytes(),
            [4, 4, 10, 10].map(|blocks| blocks * layer_block_bytes)
        );

        assert_eq!(
            adapter.grow_transient_bytes(7).unwrap(),
            13 * layer_block_bytes
        );
        assert!(adapter.try_grow_pool(3));
        assert_eq!(pool.num_blocks(), 7);
        assert!(!pool.shrink_pending());
        assert_eq!(pool.total_bytes(), 7 * block_bytes);
    }

    /// After a 7 -> 4 cut fails at layer 2 the layers are [4,4,7,7]. With a
    /// 30 layer-block ceiling, the probe of the extent target 7 (reserve 4)
    /// selects 6, which covers the shortfall 6; but a grow to 6 swaps every
    /// layer and peaks at 24 + 8 = 32 > 30, so its own probe selects 5 and
    /// the grow is declined with the pool untouched.
    /// Mutation: drop the `self.grow_headroom_probe(selected)` term from
    /// `reduced_fits` in `try_grow_pool` → red (grows to 6, peak 32 > 30).
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_after_a_failed_cut_reprobes_a_reduced_target() {
        const NAME: &str = "grow_after_a_failed_cut_reprobes_a_reduced_target";
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping {NAME}: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let layer_block_bytes = block_bytes / 4;
        let extent_bytes = 3 * block_bytes;

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(56).unwrap(), 7);
        assert_eq!(pool.num_blocks(), 7);
        adapter.release_request().unwrap();
        mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
        adapter.try_release_pool_extents(extent_bytes, false);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert_eq!(pool.num_blocks(), 4);
        let cut_layers = [4, 4, 7, 7].map(|blocks| blocks * layer_block_bytes);
        assert_eq!(pool.layer_bytes(), cut_layers);

        let ceiling = 30 * layer_block_bytes;
        let probe = {
            let pool = Arc::clone(&pool);
            move |target: u32| -> Result<u32, String> {
                let reserved =
                    pool_grow_reserved_bytes(&pool.layer_bytes(), pool.layer_bytes_for(target)?);
                let fits = ceiling.saturating_sub(reserved) / block_bytes;
                Ok(target.min(u32::try_from(fits).unwrap_or(u32::MAX)))
            }
        };
        assert_eq!(probe(7), Ok(6));
        assert_eq!(probe(6), Ok(5));
        assert_eq!(
            6 * block_bytes + adapter.grow_transient_bytes(6).unwrap(),
            32 * layer_block_bytes,
            "a grow to 6 peaks past the 30 layer-block ceiling"
        );
        adapter.set_grow_headroom_probe_override(Some(Arc::new(probe)));
        let notified = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified = Arc::clone(&notified);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified.lock().unwrap().push(bytes);
            })));
        }

        assert!(
            !adapter.try_grow_pool(2),
            "a reduced target that does not fit its own peak must decline"
        );
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.layer_bytes(), cut_layers);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);
        assert!(notified.lock().unwrap().is_empty());
    }

    /// The reserve a pool grow holds beside the new pool is the peak of
    /// `grow_to`'s layer swaps over the real layer sizes, in layer-blocks.
    /// Mutations: average the old layers (`total.div_ceil(layers)`) → red
    /// on [4,4,10,10] (7 ≠ 13) and [10,10,10,4] (9 ≠ 13); drop the skip
    /// of a layer already at the new size → red on [4,4,7,7] (7 ≠ 4).
    #[test]
    fn grow_reserve_prices_the_real_per_layer_peak() {
        for (layers, reserved) in [
            ([4u64, 4, 10, 10], 13u64),
            ([10, 10, 10, 4], 13),
            ([4, 4, 4, 4], 4),
            ([4, 4, 7, 7], 4),
        ] {
            assert_eq!(
                pool_grow_reserved_bytes(&layers, 7),
                reserved,
                "layers {layers:?}"
            );
        }
    }

    /// **Grow decline**: a headroom probe that selects fewer blocks than the
    /// grow target must decline the grow BEFORE `grow_to` allocates; the
    /// pool, allocator, and generation all stay
    /// put and the caller's eviction/error fallback proceeds unchanged.
    /// Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_grow_declined_when_headroom_probe_selects_fewer_blocks() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_grow_declined_when_headroom_probe_selects_fewer_blocks: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // Probe caps the 4 -> 8 grow at 7 blocks: try_grow_pool must decline
        // without calling grow_to.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|requested| {
            Ok(requested.saturating_sub(1))
        })));
        assert_eq!(pool.num_blocks(), 4);
        assert!(
            !adapter.try_grow_pool(4),
            "probe selecting 7 < 8 must decline the grow"
        );
        assert_eq!(
            pool.num_blocks(),
            4,
            "a declined grow must leave the pool at its current size"
        );
        assert_eq!(
            pool.generation(),
            0,
            "a declined grow must not bump the generation"
        );
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);

        // A probe that allows the target lets the grow proceed as before.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        assert!(
            adapter.try_grow_pool(4),
            "probe selecting the full target must allow the grow"
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(pool.generation(), 1);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Partial headroom**: a probe selecting fewer blocks than the
    /// doubling target but at least `current + needed` must grow to the
    /// selected count — a reservation that fits the shortfall must not be
    /// rejected just because headroom cannot cover the full 2x target.
    /// Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_grow_partial_headroom_targets_selected_blocks() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_grow_partial_headroom_targets_selected_blocks: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // A 7-block ceiling caps the 4 -> 8 doubling target at 7: above the
        // shortfall (4 + needed 2 = 6), below the target. The re-probe of 7
        // fits, so the grow must land at 7, not decline.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|requested| Ok(requested.min(7)))));
        assert!(
            adapter.try_grow_pool(2),
            "probe selecting 7 >= shortfall 6 must grow to the selected count"
        );
        assert_eq!(pool.num_blocks(), 7);
        assert_eq!(pool.generation(), 1);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 7);
    }

    /// **Shortfall-sized grow (suffix allocation)**: with free + evictable
    /// partially covering the reservation, `allocate_suffix_blocks` must pass
    /// the DELTA (needed − handout-able) to `try_grow_pool`, not the total —
    /// the probe must see `min(max, max(2*current, current+delta))` and the
    /// grow must land there. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_allocate_suffix_grow_requests_shortfall_not_total() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_allocate_suffix_grow_requests_shortfall_not_total: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // Request A leaves one evictable cache-only block plus 3 free, so
        // the allocator can hand out 4 blocks without growth.
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 1);
        adapter.release_request().unwrap();
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(allocator.free_or_evictable_blocks(), 4);
        }

        let probe_requests: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let probe_requests = Arc::clone(&probe_requests);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |requested| {
                probe_requests.lock().unwrap().push(requested);
                Ok(requested)
            })));
        }

        // Needed 5, handout-able 4 → shortfall 1. The probe must see the
        // delta-derived target min(16, max(2*4, 4+1)) = 8, not the
        // total-derived 4+5 = 9.
        adapter.reset_for_new_request(8).unwrap();
        let allocated = adapter.allocate_suffix_blocks(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(
            probe_requests.lock().unwrap().as_slice(),
            &[8],
            "try_grow_pool must be sized by the shortfall, not the total reservation"
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Shortfall-sized grow (decode/`ensure_blocks_for_total_tokens`)**:
    /// same delta contract as the suffix path, exercised through
    /// `reserve_rows` on a request with no evictable blocks. Skipped on
    /// no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_ensure_blocks_grow_requests_shortfall_not_total() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_ensure_blocks_grow_requests_shortfall_not_total: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // One live block, 3 free, nothing evictable.
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(allocator.free_or_evictable_blocks(), 3);
        }

        let probe_requests: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let probe_requests = Arc::clone(&probe_requests);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |requested| {
                probe_requests.lock().unwrap().push(requested);
                Ok(requested)
            })));
        }

        // 8 live tokens + 40 reserved rows = 48 tokens → 6 blocks, 1 held →
        // to_allocate 5 > 3 free → shortfall 2. The probe must see
        // min(16, max(2*4, 4+2)) = 8, not the total-derived 4+5 = 9.
        let allocated = adapter.reserve_rows(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(
            probe_requests.lock().unwrap().as_slice(),
            &[8],
            "try_grow_pool must be sized by the shortfall, not the total reservation"
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Growth serialization**: while the process-wide growth lock is held,
    /// a concurrent `try_grow_pool` must block BEFORE its headroom probe
    /// runs — the probe's sibling accounting
    /// (`registered_pool_bytes() − own_live`) is only sound when no other
    /// grow is in flight, so parking on the lock before the probe is the
    /// property under test. The held-lock window uses a fixed sleep: the
    /// assertion can only fail if the probe runs while the lock is held,
    /// which scheduling latency alone cannot cause. Skipped on no-Metal
    /// hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_try_grow_pool_blocks_on_process_wide_growth_lock() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_try_grow_pool_blocks_on_process_wide_growth_lock: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        let probe_ran = Arc::new(AtomicBool::new(false));
        {
            let probe_ran = Arc::clone(&probe_ran);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |requested| {
                probe_ran.store(true, Ordering::SeqCst);
                Ok(requested)
            })));
        }

        let guard = crate::cache_limit::pool_growth_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let grower = std::thread::spawn(move || adapter.try_grow_pool(1));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !probe_ran.load(Ordering::SeqCst),
            "probe must not run while the growth lock is held"
        );
        assert_eq!(
            pool.num_blocks(),
            4,
            "no grow may complete while the growth lock is held"
        );
        drop(guard);

        assert!(
            grower.join().expect("grow thread panicked"),
            "grow must succeed once the growth lock is released"
        );
        assert!(
            probe_ran.load(Ordering::SeqCst),
            "probe must run after the growth lock is released"
        );
        assert_eq!(pool.num_blocks(), 8, "grow 4 -> 8 must land post-lock");
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Generation guard**: adapter B caches per-layer pool views at
    /// generation 0; adapter A (sharing the pool) exhausts and grows it.
    /// B's next native write must rebuild its views against the grown
    /// buffers — otherwise the write lands in the dead pre-grow buffers and
    /// the readback shows garbage. Also proves the blit preserved B's
    /// earlier KV. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_shared_pool_generation_guard_rebuilds_views() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter a");
        let mut adapter_b = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter b");

        // B writes 8 tokens (V = 1.0) through the graph-native path so its
        // per-layer views are cached at generation 0, then flushes.
        adapter_b.reset_for_new_request(1).unwrap();
        adapter_b.allocate_suffix_blocks(8).unwrap();
        adapter_b.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let k = MxArray::from_bfloat16(&vec![0u16; 8 * 64], &[8, 1, 64]).expect("k zeros");
        let v = MxArray::from_bfloat16(&vec![0x3f80u16; 8 * 64], &[8, 1, 64]).expect("v ones");
        match adapter_b.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }
        adapter_b
            .eval_pending_pool_writes()
            .expect("flush B writes");
        assert_eq!(pool.generation(), 0);

        // A's 5-block reservation exceeds the 3 free blocks -> pre-allocate
        // growth (before any eviction) grows the shared pool. Shortfall
        // 5 - 3 = 2: min(16, max(2*4, 4+2)) = 8 blocks.
        adapter_a.reset_for_new_request(2).unwrap();
        let allocated = adapter_a.allocate_suffix_blocks(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(pool.num_blocks(), 8, "pool must grow to 8 blocks");
        assert_eq!(pool.generation(), 1);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);

        // B writes 2 more tokens (V = 2.0). Its cached views are generation
        // 0; the guard must rebuild them against the grown buffers.
        adapter_b.record_tokens(&[11, 12]).unwrap();
        let k2 = MxArray::from_bfloat16(&vec![0u16; 2 * 64], &[2, 1, 64]).expect("k2 zeros");
        let v2 = MxArray::from_bfloat16(&vec![0x4000u16; 2 * 64], &[2, 1, 64]).expect("v2 twos");
        match adapter_b.update_keys_values_native(0, &k2, &v2, 8) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from second update_keys_values_native: {e}"),
        }
        adapter_b
            .eval_pending_pool_writes()
            .expect("flush B writes");

        let (_k_out, v_out) = match adapter_b.read_kv_range(0, 0, 10) {
            Ok(t) => t,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from read_kv_range: {e}"),
        };
        let v_f32 = v_out
            .astype(DType::Float32)
            .expect("astype f32 on V")
            .reshape(&[10 * 64])
            .expect("flatten V");
        v_f32.eval();
        for i in 0..(10 * 64) {
            let token = i / 64;
            let expected = if token < 8 { 1.0 } else { 2.0 };
            let elem = v_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                (elem - expected).abs() < 0.01,
                "V[{i}] = {elem}, expected {expected} at token {token} (stale pre-grow \
                 views would leave post-grow tokens unwritten)"
            );
        }
    }

    /// **CPU-only** (no Metal device required): dropping a stale native-pool
    /// view entry is silent for clean entries but must take the warn path
    /// when the entry is still dirty — its unevaluated write can never
    /// land, so the discard is data loss. Uses the validation-only pool and
    /// hand-pushed entries with a mismatched generation, exactly the state
    /// a shared-pool grow leaves behind in another adapter's view cache.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_stale_native_pool_entries_are_dropped_not_evaluated() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new_for_validation_only(
                cfg,
                4,
                1,
                mlx_paged_attn::metal::MetalDtype::Float16,
            )
            .expect("validation-only pool"),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");

        // The validation-only pool reports num_layers() == 0, so push the
        // entries by hand with a generation that no longer matches the pool.
        let stale_generation = adapter.layer_kv_pool.generation() + 1;
        let push_entry = |adapter: &mut PagedKVCacheAdapter, dirty: bool| {
            let key = MxArray::from_int64(&[1], &[1]).expect("dummy key");
            let value = MxArray::from_int64(&[1], &[1]).expect("dummy value");
            adapter.native_pool_arrays.push(Some(NativePoolArrays {
                k_scale: key.clone(),
                v_scale: value.clone(),
                key,
                value,
                index: None,
                dirty,
                generation: stale_generation,
            }));
        };

        // Dirty stale entries must be dropped (never evaluated) by both
        // flush paths — the warn fires on this path.
        push_entry(&mut adapter, true);
        adapter.eval_pending_pool_writes().expect("pool flush");
        assert!(
            adapter.native_pool_arrays[0].is_none(),
            "stale dirty entry must be dropped by the pool flush"
        );

        push_entry(&mut adapter, true);
        adapter
            .eval_pending_pool_write_for_layer(0)
            .expect("per-layer flush");
        assert!(
            adapter.native_pool_arrays[0].is_none(),
            "stale dirty entry must be dropped by the per-layer flush"
        );

        // Clean stale entries are also dropped, silently.
        push_entry(&mut adapter, false);
        adapter.eval_pending_pool_writes().expect("pool flush");
        assert!(
            adapter.native_pool_arrays[0].is_none(),
            "stale clean entry must be dropped"
        );
    }

    /// Failing `async_eval_pending_pool_writes` must return `Err` AND leave
    /// `state.dirty == true` so pending writes are never silently marked clean;
    /// once unarmed, the retry succeeds and clears `dirty`.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_async_eval_pending_pool_writes_preserves_dirty_on_error() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new_for_validation_only(
                cfg,
                4,
                1,
                mlx_paged_attn::metal::MetalDtype::Float16,
            )
            .expect("validation-only pool"),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");

        let base = MxArray::from_int32(&[3], &[1]).expect("base");
        let lazy_key = base.add(&base).expect("lazy key");
        let lazy_val = base.mul(&base).expect("lazy val");
        assert!(!lazy_key.is_available());
        let live_generation = adapter.layer_kv_pool.generation();
        adapter.native_pool_arrays.push(Some(NativePoolArrays {
            k_scale: base.clone(),
            v_scale: base,
            key: lazy_key,
            value: lazy_val,
            index: None,
            dirty: true,
            generation: live_generation,
        }));

        {
            let _armed = crate::array::fail_native_call_at(
                "paged_kv_async_pool_writes",
                "synthetic metal oom",
            );
            let err = adapter
                .async_eval_pending_pool_writes()
                .expect_err("async pool flush must propagate native failure");
            assert!(err.contains("synthetic metal oom"), "{err}");
            assert!(
                adapter.native_pool_arrays[0]
                    .as_ref()
                    .expect("entry retained")
                    .dirty,
                "dirty must stay true when async_eval fails"
            );
        }

        adapter
            .async_eval_pending_pool_writes()
            .expect("unarmed async pool flush succeeds");
        let state = adapter.native_pool_arrays[0]
            .as_ref()
            .expect("entry retained");
        assert!(!state.dirty, "dirty must clear after successful async_eval");
        assert_eq!(state.key.item_at_int32(0).expect("materialized key"), 6);
        assert_eq!(state.value.item_at_int32(0).expect("materialized val"), 9);
    }

    /// A grouped sliding sidecar is decoded as `[B, H, T, D]`, while the
    /// Metal cache writer consumes contiguous `[T, H, D]`. Exercise more than
    /// one head with non-uniform BF16 bits so dropping the final materializing
    /// reshape (and passing a strided transpose view to the raw writer) swaps
    /// token/head rows and fails byte-for-byte.
    #[cfg(target_os = "macos")]
    #[test]
    fn restore_sliding_prefix_materializes_multi_head_layout() {
        let block_size = 8;
        let boundary = 16;
        let num_kv_heads = 8;
        let head_size = 64;
        let num_layers = 2;
        let num_blocks = 8;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            num_kv_heads,
            head_size,
            num_layers,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new_for_test(
            cfg,
            num_blocks,
            num_layers,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) if error.contains("No Metal device found") => {
                eprintln!(
                    "skipping restore_sliding_prefix_materializes_multi_head_layout: {error}"
                );
                return;
            }
            Err(error) => panic!("create multi-head test pool: {error}"),
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let mut adapter = PagedKVCacheAdapter::new_sliding(allocator, pool, block_size, 32, 64)
            .expect("create sliding adapter");
        let elements = num_kv_heads as usize * boundary as usize * head_size as usize;
        let shape = [1, num_kv_heads as i64, boundary as i64, head_size as i64];
        let mut expected = Vec::with_capacity(num_layers as usize);
        for layer in 0..num_layers {
            let keys = (0..elements)
                .map(|index| 0x3f00u16 + ((index + layer as usize * 17) % 0x7f) as u16)
                .collect::<Vec<_>>();
            let values = (0..elements)
                .map(|index| 0x4000u16 + ((index * 3 + layer as usize * 29) % 0x7f) as u16)
                .collect::<Vec<_>>();
            expected.push((keys, values));
        }
        let layer_kv = expected
            .iter()
            .map(|(keys, values)| {
                Ok((
                    MxArray::from_bfloat16(keys, &shape)?,
                    MxArray::from_bfloat16(values, &shape)?,
                ))
            })
            .collect::<napi::Result<Vec<_>>>()
            .expect("build sliding sidecar arrays");
        let prompt_tokens = (0..boundary).collect::<Vec<_>>();

        adapter
            .restore_sliding_prefix_for(7, &prompt_tokens, boundary, &layer_kv)
            .expect("restore multi-head sliding prefix");
        for (layer, (expected_k, expected_v)) in expected.iter().enumerate() {
            let (actual_k, actual_v) = adapter
                .read_kv_range(layer as u32, 0, boundary)
                .expect("read restored sliding layer");
            assert_eq!(
                actual_k.to_uint16_native().expect("read K bits"),
                *expected_k,
                "restored K differs at layer {layer}"
            );
            assert_eq!(
                actual_v.to_uint16_native().expect("read V bits"),
                *expected_v,
                "restored V differs at layer {layer}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_read_and_restore_sliding_raw_blocks_flat_roundtrip() {
        let block_size = 32u32;
        let sliding_window = 64u32; // 2 live blocks
        let boundary = 96u32; // 3 total blocks -> logical block 0 pruned to null, [1..3) live
        let num_layers = 3u32;
        let num_blocks = 8u32;
        let config = PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 2,
            num_layers,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let layout = mlx_paged_attn::PageLayout {
            keys_token_major: true,
            ..mlx_paged_attn::PageLayout::default()
        };
        let pool = match LayerKVPool::new_with_layout(
            config,
            num_blocks,
            num_blocks,
            mlx_paged_attn::metal::MetalDtype::Int8,
            layout,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) if error.contains("No Metal device found") => {
                eprintln!(
                    "skipping test_read_and_restore_sliding_raw_blocks_flat_roundtrip: {error}"
                );
                return;
            }
            Err(error) => panic!("create int8 sliding test pool: {error}"),
        };
        let (key_blob, value_blob) = pool.block_blob_bytes().expect("block_blob_bytes");
        let k_len = key_blob as usize;
        let v_len = value_blob as usize;
        let live_blocks = 2usize;
        let expected_flat_len = live_blocks * num_layers as usize * (k_len + v_len);

        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let mut adapter = PagedKVCacheAdapter::new_sliding(
            allocator,
            Arc::clone(&pool),
            block_size,
            sliding_window,
            128,
        )
        .expect("create sliding adapter");

        let mut flat_payload = Vec::with_capacity(expected_flat_len);
        for b in 0..live_blocks {
            for l in 0..num_layers as usize {
                for i in 0..k_len {
                    flat_payload.push(((i * 5 + l * 31 + b * 73 + 11) % 251) as u8);
                }
                for i in 0..v_len {
                    flat_payload.push(((i * 9 + l * 43 + b * 89 + 19) % 251) as u8);
                }
            }
        }
        let prompt_tokens: Vec<u32> = (0..boundary).collect();

        // Wrong byte length is rejected before mutating any sequence.
        assert!(
            adapter
                .restore_sliding_raw_blocks_flat_for(
                    1,
                    &prompt_tokens,
                    boundary,
                    &flat_payload[..expected_flat_len - 1]
                )
                .is_err()
        );
        assert!(adapter.block_table_for(1).is_none());

        // Restore via flat path into seq 1.
        adapter
            .restore_sliding_raw_blocks_flat_for(1, &prompt_tokens, boundary, &flat_payload)
            .expect("restore_sliding_raw_blocks_flat_for");

        let table = adapter.block_table_for(1).expect("seq 1 table");
        assert_eq!(table.num_tokens(), boundary);
        assert_eq!(table.blocks().len(), 3);
        let null_id = adapter.null_block.as_ref().expect("null block").block_id;
        assert_eq!(table.blocks()[0].block_id, null_id);
        assert_ne!(table.blocks()[1].block_id, null_id);
        assert_ne!(table.blocks()[2].block_id, null_id);

        // Read back via both flat and nested paths and verify byte-for-byte equality.
        let read_flat = adapter
            .read_sliding_raw_blocks_flat_for(1, boundary)
            .expect("read_sliding_raw_blocks_flat_for");
        assert_eq!(read_flat, flat_payload);

        let read_nested = adapter
            .read_sliding_raw_blocks_for(1, boundary)
            .expect("read_sliding_raw_blocks_for");
        let mut flattened_nested = Vec::with_capacity(expected_flat_len);
        for block in &read_nested {
            for (k, v) in block {
                flattened_nested.extend_from_slice(k);
                flattened_nested.extend_from_slice(v);
            }
        }
        assert_eq!(flattened_nested, flat_payload);

        // Cross-check: nested restore followed by flat readback matches bit-for-bit.
        adapter
            .restore_sliding_raw_blocks_for(2, &prompt_tokens, boundary, &read_nested)
            .expect("restore_sliding_raw_blocks_for");
        let read_flat_seq2 = adapter
            .read_sliding_raw_blocks_flat_for(2, boundary)
            .expect("read_sliding_raw_blocks_flat_for seq 2");
        assert_eq!(read_flat_seq2, flat_payload);
    }

    /// `finalize_turn_keep_live` registers full blocks but does NOT
    /// release — the block_table, recorded tokens, and partial trailing
    /// block stay live so the next turn can build directly on top.
    /// Mirrors `register_full_blocks_for_reuse` semantics for the
    /// publication half but skips the release.
    #[test]
    fn test_finalize_turn_keep_live_preserves_block_table() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_finalize_turn_keep_live_preserves_block_table: Metal unavailable"
            );
            return;
        };

        // Turn 1: 5 tokens (1 full block + 1 partial-block token).
        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();

        // Snapshot the block table BEFORE finalize.
        let blocks_before: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            blocks_before.len(),
            2,
            "5 tokens at block_size=4 must occupy 2 blocks (1 full + 1 partial)"
        );

        // Finalize but keep live.
        let registered = adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert_eq!(
            registered, 1,
            "exactly 1 full block (4 tokens) is eligible for cross-request registration; \
             the trailing partial block stays unregistered"
        );

        // The block_table must STILL be populated AND identical to the
        // snapshot — no release happened.
        assert!(
            adapter.block_table().is_some(),
            "block_table must remain populated after finalize_turn_keep_live"
        );
        let blocks_after: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            blocks_before, blocks_after,
            "block_table contents must be byte-identical before and after \
             finalize_turn_keep_live"
        );

        // Recorded tokens stay intact.
        assert_eq!(adapter.request_tokens(), &tokens_t1);
        // is_live_for_continue must report true (block_table is Some AND
        // already_registered is true).
        assert!(adapter.is_live_for_continue());

        // Cleanup.
        adapter.release_request().unwrap();
    }

    #[test]
    fn test_released_partial_tail_is_not_cross_request_reusable() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_released_partial_tail_is_not_cross_request_reusable: Metal unavailable"
            );
            return;
        };

        let tokens: Vec<u32> = (1..=7).collect();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|block| block.block_id)
            .collect();
        assert_eq!(block_ids.len(), 2, "seven tokens require full + partial");
        let full_block_id = block_ids[0];
        let partial_block_id = block_ids[1];

        assert_eq!(
            adapter.register_full_blocks_for_reuse(&[], 0).unwrap(),
            1,
            "only the four-token full block may be published"
        );
        adapter.release_request().unwrap();

        adapter.reset_for_new_request(2).unwrap();
        let hit = adapter
            .find_cached_prefix(&tokens, &[], 0, false)
            .expect("cross-request lookup");
        assert_eq!(hit.cached_token_count, 4);
        assert_eq!(adapter.cached_token_count(), 4);
        assert_eq!(hit.blocks.len(), 1);
        assert_eq!(hit.blocks[0].block_id, full_block_id);
        assert_ne!(
            hit.blocks[0].block_id, partial_block_id,
            "the released partial tail must never be authoritative for a cache hit"
        );
        assert_eq!(adapter.request_tokens(), &tokens[..4]);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 1);
        adapter.release_request().unwrap();
    }

    /// Idempotency: calling `finalize_turn_keep_live` twice in a row is
    /// a no-op the second time. Same contract as the underlying
    /// `register_full_blocks_for_reuse`.
    #[test]
    fn test_finalize_turn_keep_live_idempotent() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_finalize_turn_keep_live_idempotent: Metal unavailable");
            return;
        };

        let tokens: [u32; 4] = [1, 2, 3, 4];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();

        let first = adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert_eq!(first, 1);
        let second = adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert_eq!(second, 0, "second call must be a no-op");

        adapter.release_request().unwrap();
    }

    /// `continue_turn` validates the new prompt strictly extends the
    /// recorded tokens, allocates only the gap blocks beyond live
    /// capacity, and resets the registration flag.
    #[test]
    fn test_continue_turn_extends_live_state() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_continue_turn_extends_live_state: Metal unavailable");
            return;
        };

        // Turn 1: 5 tokens, 2 blocks (1 full + 1 partial holding 1 token).
        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let block_ids_t1: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(block_ids_t1.len(), 2);

        // Turn 2: prompt extends turn 1 by 5 tokens (10 total).
        // Block budget: 10 prompt + 0 decode = 10 / 4 = ceil(2.5) = 3 blocks.
        // Live capacity is already 2 blocks (8 tokens), so continue_turn
        // must allocate exactly 1 more block.
        let tokens_t2: [u32; 10] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let (prior_count, newly_allocated) = adapter
            .continue_turn(&tokens_t2, tokens_t2.len() as u32)
            .unwrap();

        assert_eq!(
            prior_count, 5,
            "prior_count must equal turn 1's recorded length"
        );
        assert_eq!(
            newly_allocated, 1,
            "live capacity = 2 blocks (8 tokens); 10-token budget needs 3; allocate 1 more"
        );

        // The first 2 block IDs must be unchanged (same blocks); a 3rd
        // block ID must have been appended.
        let block_ids_t2: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(block_ids_t2.len(), 3);
        assert_eq!(
            &block_ids_t2[..2],
            &block_ids_t1[..],
            "the first 2 blocks must be the same physical blocks (partial K/V preserved)"
        );

        // Now the model would `record_tokens` for the suffix (5 new
        // tokens) and forward — but we don't simulate that here. We can
        // assert that the `already_registered` flag was cleared so a
        // future `finalize_turn_keep_live` will run.
        assert!(
            !adapter.is_live_for_continue(),
            "continue_turn must clear already_registered so the next \
             finalize_turn_keep_live runs"
        );

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_uses_live_continuation_then_fresh_reset_on_divergence() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_uses_live_continuation_then_fresh_reset_on_divergence: Metal unavailable"
            );
            return;
        };

        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let tokens_t2: [u32; 6] = [10, 20, 30, 40, 50, 60];
        let plan = adapter
            .prepare_turn(0, &tokens_t2, tokens_t2.len() as u32, true, &[], 0, false)
            .unwrap();
        assert_eq!(plan.reason, PagedTurnPlanReason::ContinuedLivePrefix);
        assert!(plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 5);
        assert_eq!(plan.suffix_len, 1);

        adapter.record_tokens(&tokens_t2[5..]).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let diverged: [u32; 6] = [10, 20, 30, 41, 50, 60];
        let plan = adapter
            .prepare_turn(0, &diverged, diverged.len() as u32, true, &[], 0, false)
            .unwrap();
        assert_eq!(plan.reason, PagedTurnPlanReason::FreshReset);
        assert!(!plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 0);
        assert_eq!(plan.suffix_len, diverged.len() as u32);

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_never_continues_live_state_across_cache_salts() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_never_continues_live_state_across_cache_salts: Metal unavailable"
            );
            return;
        };

        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        adapter.find_cached_prefix(&[], &[], 11, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 11).unwrap();

        let tokens_t2: [u32; 6] = [10, 20, 30, 40, 50, 60];
        let plan = adapter
            .prepare_turn(0, &tokens_t2, tokens_t2.len() as u32, true, &[], 22, false)
            .unwrap();
        assert_eq!(plan.reason, PagedTurnPlanReason::FreshReset);
        assert!(!plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 0);
        assert_eq!(plan.suffix_len, tokens_t2.len() as u32);

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_with_max_cache_hit_tokens_recomputes_exact_live_suffix() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_with_max_cache_hit_tokens_recomputes_exact_live_suffix: Metal unavailable"
            );
            return;
        };

        let tokens: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let plan = adapter
            .prepare_turn_with_max_cache_hit_tokens(
                0,
                &tokens,
                tokens.len() as u32,
                true,
                &[],
                0,
                false,
                tokens.len() as u32 - 1,
            )
            .unwrap();

        assert_eq!(plan.reason, PagedTurnPlanReason::FreshReset);
        assert!(!plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 4);
        assert_eq!(plan.suffix_len, 1);
        assert_eq!(adapter.current_token_count(), 4);

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_restart_prepared_turn_cold_per_block_discards_candidate_hit() {
        let allocator = new_allocator(6, 4);
        let tokens: Vec<u32> = (1..=8).collect();
        let per_block = vec![vec![0xA11C_E001], Vec::new()];
        seed_prefix_cache_per_block(&allocator, &tokens, 4, &per_block);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_restart_prepared_turn_cold_per_block_discards_candidate_hit: Metal unavailable"
            );
            return;
        };

        let candidate = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                7,
                &tokens,
                tokens.len() as u32,
                true,
                &per_block,
                0,
                false,
                tokens.len() as u32 - 1,
            )
            .expect("prepare image-keyed cache candidate");
        assert_eq!(candidate.cached_prefix_len, 4);
        assert_eq!(adapter.request_tokens(), &tokens[..4]);

        let cold = adapter
            .restart_prepared_turn_cold_per_block(7, &tokens, tokens.len() as u32, &per_block, 0)
            .expect("downgrade candidate to cold prefill");
        assert_eq!(cold.cached_prefix_len, 0);
        assert_eq!(cold.cached_blocks, 0);
        assert_eq!(cold.allocated_blocks, 2);
        assert_eq!(cold.suffix_len, tokens.len() as u32);
        assert!(adapter.request_tokens().is_empty());
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 2);
        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_allocation_error_releases_attached_prefix_blocks() {
        // The candidate occupies one cached block while an unrelated cached
        // chain occupies the remaining two physical blocks. The candidate hit
        // therefore attaches successfully, but its one-block suffix cannot be
        // allocated. Preparation must detach the candidate request reference
        // before returning the error.
        let allocator = new_allocator(3, 4);
        let cached_tokens: Vec<u32> = (1..=4).collect();
        let prompt_tokens: Vec<u32> = (1..=8).collect();
        let cached_keys = vec![vec![0xA11C_E001]];
        let prompt_keys = vec![vec![0xA11C_E001], Vec::new()];
        seed_prefix_cache_per_block(&allocator, &cached_tokens, 4, &cached_keys);
        let unrelated_tokens: Vec<u32> = (101..=108).collect();
        let unrelated_keys = vec![vec![0xDEAD_BEEF], Vec::new()];
        seed_prefix_cache_per_block(&allocator, &unrelated_tokens, 4, &unrelated_keys);
        let held_unrelated = {
            let mut guard = allocator.lock().unwrap();
            let (blocks, cached) =
                guard.find_longest_cache_hit_per_block(&unrelated_tokens, 4, &unrelated_keys, 0);
            assert_eq!(cached, unrelated_tokens.len());
            blocks
        };
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_allocation_error_releases_attached_prefix_blocks: Metal unavailable"
            );
            return;
        };

        let error = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                9,
                &prompt_tokens,
                prompt_tokens.len() as u32,
                true,
                &prompt_keys,
                0,
                false,
                prompt_tokens.len() as u32 - 1,
            )
            .expect_err("one-block suffix must exhaust the fully cached pool");
        assert!(error.contains("could not reserve 1 block(s)"), "{error}");
        assert!(adapter.block_table().is_none());
        assert!(adapter.request_tokens().is_empty());
        assert_eq!(adapter.cached_token_count(), 0);
        assert_eq!(adapter.release_request().unwrap(), 0);

        // The prefix-cache's logical reference remains valid; only the failed
        // request reference was removed.
        let retry = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                10,
                &cached_tokens,
                cached_tokens.len() as u32,
                true,
                &cached_keys,
                0,
                false,
                cached_tokens.len() as u32,
            )
            .expect("cached prefix remains reusable after failed request cleanup");
        assert_eq!(retry.cached_prefix_len, cached_tokens.len() as u32);
        adapter.release_request().unwrap();
        let mut guard = allocator.lock().unwrap();
        for block in held_unrelated {
            guard.free(block);
        }
    }

    /// `continue_turn` rejects a prompt that does NOT strictly extend
    /// the recorded tokens. The caller must `release_request` and start
    /// over (the flat path's "verify_cache_prefix == 0" miss case).
    #[test]
    fn test_continue_turn_rejects_diverged_prompt() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_continue_turn_rejects_diverged_prompt: Metal unavailable");
            return;
        };

        let tokens_t1: [u32; 4] = [10, 20, 30, 40];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        // Diverged prompt — token at index 2 differs.
        let diverged: [u32; 5] = [10, 20, 99, 40, 50];
        let err = adapter.continue_turn(&diverged, diverged.len() as u32);
        assert!(
            err.is_err(),
            "continue_turn must reject a prompt that does not extend request_tokens"
        );

        // Shorter prompt that's a prefix is also rejected (no extension).
        let shorter: [u32; 3] = [10, 20, 30];
        let err = adapter.continue_turn(&shorter, shorter.len() as u32);
        assert!(err.is_err(), "shorter-than-live prompt must be rejected");

        adapter.release_request().unwrap();
    }

    /// `continue_turn` rejects calls before `finalize_turn_keep_live` —
    /// the partial block K/V we want to preserve isn't "live for continue"
    /// until the prior turn has been finalized.
    #[test]
    fn test_continue_turn_requires_prior_finalize() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_continue_turn_requires_prior_finalize: Metal unavailable");
            return;
        };

        let tokens_t1: [u32; 4] = [1, 2, 3, 4];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        // NOTE: no finalize_turn_keep_live.

        let extended: [u32; 5] = [1, 2, 3, 4, 5];
        let err = adapter.continue_turn(&extended, extended.len() as u32);
        assert!(
            err.is_err(),
            "continue_turn before finalize_turn_keep_live must error"
        );

        adapter.release_request().unwrap();
    }

    /// Multi-turn scenario: live blocks across turns must remain stable
    /// (same physical block IDs for the full and partial blocks of the
    /// prior turn). This is the regression test that captures the bug
    /// the new finalize/continue pair fixes.
    #[test]
    fn test_finalize_continue_keeps_partial_block_alive_across_turns() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_finalize_continue_keeps_partial_block_alive_across_turns: \
                 Metal unavailable"
            );
            return;
        };

        // Turn 1: 7 tokens → 1 full block (4) + 1 partial block (3 tokens).
        let t1: [u32; 7] = [1, 2, 3, 4, 5, 6, 7];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(t1.len() as u32).unwrap();
        adapter.record_tokens(&t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let t1_block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(t1_block_ids.len(), 2);
        let partial_block_id_t1 = t1_block_ids[1];

        // Turn 2: extend prompt by 5 more → 12 tokens, 3 blocks.
        let t2: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let (prior, newly) = adapter.continue_turn(&t2, t2.len() as u32).unwrap();
        assert_eq!(prior, 7);
        assert!(
            newly >= 1,
            "must allocate at least 1 more block for the extension"
        );

        let t2_block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert!(t2_block_ids.len() >= 3);

        // CRITICAL: the partial block from turn 1 must still be in the
        // table at the same index with the same physical block_id.
        // Without `finalize_turn_keep_live`, the prior implementation
        // would `release_request` here, dropping that block (its K/V
        // would be re-prefilled via parallel SDPA on turn 2 → BF16
        // reduction-order mismatch with sequential decode → token
        // divergence vs. the flat path).
        assert_eq!(
            t2_block_ids[1], partial_block_id_t1,
            "turn 1's partial block must be preserved across turns; got block_id {} \
             expected {}",
            t2_block_ids[1], partial_block_id_t1,
        );
        assert_eq!(
            t2_block_ids[0], t1_block_ids[0],
            "turn 1's full block must also be preserved across turns"
        );

        adapter.release_request().unwrap();
    }

    /// `build_paged_attention_inputs` returns the 6 MxArrays with FIXED
    /// compile-time shapes. Verifies the sentinel-padding contract for
    /// `block_table` (-1) and `slot_mapping` (-1). Skipped on no-Metal
    /// hosts (the underlying `LayerKVPool::new_for_test` needs Metal,
    /// per `maybe_test_pool`).
    #[test]
    fn test_build_paged_attention_inputs_basic() {
        let block_size = 8u32;
        let num_blocks = 8u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(mut adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!("skipping test_build_paged_attention_inputs_basic: Metal unavailable");
            return;
        };

        adapter.reset_for_new_request(0).unwrap();
        let prompt: Vec<u32> = (0..18).collect();
        adapter
            .find_cached_prefix(&prompt, &[], 0, false)
            .expect("prefix lookup");
        adapter.allocate_suffix_blocks(prompt.len() as u32).unwrap();
        adapter.record_tokens(&prompt).unwrap();

        // Shape parameters that the model wrapper picks for the compiled
        // forward graph: 64 max_blocks_per_seq, 32 chunk_size_max.
        let inputs = adapter
            .build_paged_attention_inputs(
                /*num_new_tokens=*/ 18, /*chunk_size_max=*/ 32,
                /*max_blocks_per_seq=*/ 64,
            )
            .expect("build inputs");

        // 1. offset_arr: [1] int32, value = 0 (this is the only chunk, so
        //    first new token starts at position 0).
        assert_eq!(inputs.offset_arr.ndim().unwrap(), 1);
        assert_eq!(inputs.offset_arr.shape_at(0).unwrap(), 1);
        assert_eq!(
            inputs.offset_arr.dtype().unwrap(),
            crate::array::DType::Int32
        );

        // 2. block_table: [1, 64] int32. n_blocks = ceil(18/8) = 3.
        assert_eq!(inputs.block_table.ndim().unwrap(), 2);
        assert_eq!(inputs.block_table.shape_at(0).unwrap(), 1);
        assert_eq!(inputs.block_table.shape_at(1).unwrap(), 64);
        assert_eq!(
            inputs.block_table.dtype().unwrap(),
            crate::array::DType::Int32
        );

        // 3. slot_mapping: [32] int64. (DType enum exposes only the
        //    inference-relevant codes; int64 is intentionally absent so we
        //    don't read it back here. The kernel-side input contract is
        //    `paged_kv_write(slot_mapping, ..., dtype=int64)` enforced in
        //    the factory validation.)
        assert_eq!(inputs.slot_mapping.ndim().unwrap(), 1);
        assert_eq!(inputs.slot_mapping.shape_at(0).unwrap(), 32);

        // 4. num_valid_tokens / num_valid_blocks / seq_lens — all [1] int32.
        for arr in [
            &inputs.num_valid_tokens,
            &inputs.num_valid_blocks,
            &inputs.seq_lens,
        ] {
            assert_eq!(arr.ndim().unwrap(), 1);
            assert_eq!(arr.shape_at(0).unwrap(), 1);
            assert_eq!(arr.dtype().unwrap(), crate::array::DType::Int32);
        }

        adapter.release_request().unwrap();
    }

    /// Rejects compile-time bound violations: `num_new_tokens` exceeding
    /// `chunk_size_max` (model needs to recompile for a larger chunk),
    /// `block_table.num_blocks()` exceeding `max_blocks_per_seq` (model
    /// needs to recompile for a longer max_seq_len), and
    /// `num_new_tokens` exceeding the recorded count (caller missed
    /// record_tokens). All three are caller bugs that must surface as
    /// errors rather than corrupt the compiled graph's input shape.
    #[test]
    fn test_build_paged_attention_inputs_rejects_bound_violations() {
        let block_size = 8u32;
        let num_blocks = 8u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(mut adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!(
                "skipping test_build_paged_attention_inputs_rejects_bound_violations: Metal \
                 unavailable"
            );
            return;
        };

        adapter.reset_for_new_request(0).unwrap();
        let prompt: Vec<u32> = (0..16).collect();
        adapter.find_cached_prefix(&prompt, &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(prompt.len() as u32).unwrap();
        adapter.record_tokens(&prompt).unwrap();

        // chunk_size_max smaller than the requested chunk → reject.
        let err = match adapter.build_paged_attention_inputs(16, 8, 64) {
            Err(e) => e,
            Ok(_) => panic!("must reject chunk overflow"),
        };
        assert!(
            err.contains("chunk_size_max"),
            "expected chunk error, got: {err}"
        );

        // num_new_tokens > recorded → reject.
        let err = match adapter.build_paged_attention_inputs(20, 32, 64) {
            Err(e) => e,
            Ok(_) => panic!("must reject token overflow"),
        };
        assert!(
            err.contains("recorded token count"),
            "expected recorded-count error, got: {err}"
        );

        // max_blocks_per_seq too small for current request (n_blocks=2,
        // we ask for 1) → reject.
        let err = match adapter.build_paged_attention_inputs(16, 32, 1) {
            Err(e) => e,
            Ok(_) => panic!("must reject max_blocks_per_seq overflow"),
        };
        assert!(
            err.contains("max_blocks_per_seq"),
            "expected blocks-per-seq error, got: {err}"
        );

        adapter.release_request().unwrap();
    }

    /// No active request → reject. Callers must `reset_for_new_request`
    /// before building inputs (the bundle has no meaning without an
    /// active block_table).
    #[test]
    fn test_build_paged_attention_inputs_no_active_request() {
        let block_size = 8u32;
        let num_blocks = 4u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!(
                "skipping test_build_paged_attention_inputs_no_active_request: Metal unavailable"
            );
            return;
        };

        let err = match adapter.build_paged_attention_inputs(1, 32, 64) {
            Err(e) => e,
            Ok(_) => panic!("must reject without active request"),
        };
        assert!(
            err.contains("reset_for_new_request"),
            "expected lifecycle error, got: {err}"
        );
    }

    /// Zero-token chunk produces a fully-sentinel slot_mapping. This is
    /// the entry-point shape every model can use to bootstrap an empty
    /// dispatch (e.g. the trivial first call before any prefill data
    /// arrives).
    #[test]
    fn test_build_paged_attention_inputs_zero_chunk() {
        let block_size = 8u32;
        let num_blocks = 4u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(mut adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!("skipping test_build_paged_attention_inputs_zero_chunk: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        // No prefix, no suffix, no recorded tokens → zero chunk should
        // succeed (every model's first-step path).
        let inputs = adapter
            .build_paged_attention_inputs(0, 16, 32)
            .expect("zero-chunk inputs");
        // num_valid_tokens = 0
        assert_eq!(inputs.num_valid_tokens.ndim().unwrap(), 1);
        assert_eq!(
            inputs.num_valid_tokens.shape_at(0).unwrap(),
            1,
            "num_valid_tokens shape is [1]"
        );
        // slot_mapping shape stays at chunk_size_max regardless of chunk.
        assert_eq!(inputs.slot_mapping.shape_at(0).unwrap(), 16);

        adapter.release_request().unwrap();
    }

    /// `k_scale_array` / `v_scale_array` return a `[1]` fp32 array
    /// containing `1.0`.
    /// The unit test pins:
    /// - shape `[1]` and dtype `Float32` (the strict factory contract;
    ///   wrong shape/dtype throws at the C++ paged-ops validator),
    /// - **scalar value `1.0`** (the no-op contract; a regression returning
    ///   `[2.0]` would silently scale every paged write by 2x without
    ///   any other test catching it),
    /// - **cross-layer consistency** (layer 0 must equal layer 1; every
    ///   layer must hand out the same `1.0` scalar).
    ///
    /// The accessor body builds a CPU-side fp32 array via `from_float32`,
    /// which routes through `allocator::malloc` and on macOS goes through
    /// `metal::allocator()`. On a no-Metal host that constructor throws —
    /// so we can't exercise the accessor at all without Metal. We keep
    /// the early-return pattern but ALSO emit an explicit skip message
    /// so a regression on a no-Metal CI runner is not silently masked.
    #[test]
    fn k_v_scale_arrays_default_to_one_when_no_manager() {
        let allocator = new_allocator(8, 16);
        let Some(mut adapter) = maybe_adapter(allocator, 16) else {
            // No-Metal host: the accessor body itself would fail at
            // `MxArray::from_float32` because allocator::malloc routes
            // through metal::allocator(). Skip cleanly.
            eprintln!(
                "skipping k_v_scale_arrays_default_to_one_when_no_manager: Metal unavailable"
            );
            return;
        };

        // Collect both layers' scales so we can also assert layer-pair
        // consistency at the end.
        let k0 = adapter
            .k_scale_array(0)
            .expect("k_scale_array(0) must succeed");
        let k1 = adapter
            .k_scale_array(1)
            .expect("k_scale_array(1) must succeed");
        let v0 = adapter
            .v_scale_array(0)
            .expect("v_scale_array(0) must succeed");
        let v1 = adapter
            .v_scale_array(1)
            .expect("v_scale_array(1) must succeed");

        for (label, arr) in [("k0", &k0), ("k1", &k1), ("v0", &v0), ("v1", &v1)] {
            let ndim = arr.ndim().unwrap_or_else(|e| panic!("{label} ndim: {e:?}"));
            assert_eq!(ndim, 1, "{label} must be rank 1");
            let dim0 = arr
                .shape_at(0)
                .unwrap_or_else(|e| panic!("{label} shape_at(0): {e:?}"));
            assert_eq!(dim0, 1, "{label} must have shape [1]");
            let dtype = arr
                .dtype()
                .unwrap_or_else(|e| panic!("{label} dtype: {e:?}"));
            assert_eq!(dtype, DType::Float32, "{label} must be float32");
            // Scalar VALUE check. The factory contract says these are
            // no-op placeholders = 1.0.
            // A regression returning [2.0f32] would still pass shape+dtype
            // but break paged kernels by silently scaling K/V writes.
            // `item_at_float32(0)` reads the CPU buffer directly (no GPU
            // eval needed because `from_float32` initializes the data
            // inline).
            let val = arr
                .item_at_float32(0)
                .unwrap_or_else(|e| panic!("{label} item_at_float32(0): {e:?}"));
            assert_eq!(val, 1.0_f32, "{label} must be exactly 1.0 (got {val})");
        }

        // Cross-layer consistency: every layer must hand out `1.0`, so
        // layer 0 must equal layer 1.
        let k0_val = k0.item_at_float32(0).unwrap();
        let k1_val = k1.item_at_float32(0).unwrap();
        let v0_val = v0.item_at_float32(0).unwrap();
        let v1_val = v1.item_at_float32(0).unwrap();
        assert_eq!(
            k0_val, k1_val,
            "k_scale must be identical across layers (both 1.0)"
        );
        assert_eq!(
            v0_val, v1_val,
            "v_scale must be identical across layers (both 1.0)"
        );
    }

    /// Under the governor a pool growth is an allocation of the scope's
    /// claim: refused, the pool stays and the claim's refusal holds the
    /// extent's bytes and the grow's transient; outside any scope it is
    /// refused too.
    /// Mutation G1: bypass the governor (the probe decides) → red (grows).
    #[cfg(target_os = "macos")]
    #[test]
    fn pool_grow_asks_the_governor() {
        use crate::engine::governor::governor::tests::{FakeIo, G, host, stats};
        use crate::engine::governor::governor::{Failure, Governor, Scope, whole_turn_spec};
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping pool_grow_asks_the_governor: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let io = FakeIo::new(
            stats(G),
            host(32 * G, crate::engine::governor::host::Pressure::Normal),
        );
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        let _model = governor
            .register_model(crate::engine::governor::governor::tests::model(G + 1, 0))
            .expect("register");
        adapter.set_admission(Arc::new(governor));
        let layers = pool.layer_bytes();
        let new_layer = pool.layer_bytes_for(7).expect("layer bytes");
        let want = (new_layer * layers.len() as u64 - pool.total_bytes())
            + pool_grow_reserved_bytes(&layers, new_layer);

        let claim = governor.open(whole_turn_spec(1), 7);
        {
            let _scope = Scope::enter(claim.claim());
            assert!(!adapter.try_grow_pool(3));
        }
        assert_eq!(pool.num_blocks(), 4);
        let refusal = governor
            .ledger(|ledger| ledger.claim(claim.id()).map(|state| state.refusal))
            .expect("claim");
        assert_eq!(refusal.bytes, want);
        assert_eq!(governor.failure(claim.id()), Some(Failure::EngineBudget));

        assert!(!adapter.try_grow_pool(3), "no scope");
        assert_eq!(pool.num_blocks(), 4);
    }
}

#[cfg(test)]
mod compute_per_block_image_extra_keys_tests {
    //! Coverage for the multimodal extra_keys helper.
    //!
    //! Pure-CPU: no Metal, no MLX runtime, no allocator. These tests
    //! pin the algorithm so an image-aware model integration (Qwen3.5
    //! VLM, PaddleOCR-VL) can rely on a stable per-block construction
    //! contract. The integration tests for end-to-end
    //! `find_cached_prefix(extra_keys=non_empty)` round-trips live
    //! alongside the model wiring; this module validates the helper
    //! itself.

    use super::compute_per_block_image_extra_keys;
    use mlx_paged_attn::hash_tokens;

    /// Empty image positions → every block gets an empty extra_keys vec.
    /// This is the text-only baseline — passing the result of this helper
    /// for a text-only request must produce identical hashes to passing
    /// `&[]` directly.
    #[test]
    fn empty_image_positions_produce_empty_extra_keys() {
        let per_block = compute_per_block_image_extra_keys(&[], 4, 16);
        assert_eq!(per_block.len(), 4);
        for block in &per_block {
            assert!(block.is_empty(), "expected empty extra_keys for text-only");
        }
    }

    /// Zero blocks requested → empty output regardless of input.
    #[test]
    fn zero_blocks_produces_empty_output() {
        let per_block = compute_per_block_image_extra_keys(&[(0, 0xABCD)], 0, 16);
        assert!(per_block.is_empty());
    }

    /// Zero block_size is rejected with an empty output (defensive).
    #[test]
    fn zero_block_size_returns_empty() {
        let per_block = compute_per_block_image_extra_keys(&[(0, 0xABCD)], 4, 0);
        assert!(per_block.is_empty());
    }

    /// One image entirely within a single block — the output for that
    /// block has 2*N entries (N = number of image-token positions),
    /// every other block is empty.
    #[test]
    fn single_image_within_one_block() {
        // 32 tokens, block_size = 16 → 2 blocks.
        // Image at positions 5..10 (5 tokens), all within block 0.
        let positions: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xABCD)).collect();
        let per_block = compute_per_block_image_extra_keys(&positions, 2, 16);
        assert_eq!(per_block.len(), 2);
        // Block 0: 5 image tokens × 2 entries each = 10 u64s.
        assert_eq!(per_block[0].len(), 10);
        // Block 1: no image tokens → empty.
        assert!(per_block[1].is_empty());
        // Verify pair structure: alternating (hash, pos_within_block).
        for (i, pair) in per_block[0].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xABCD, "image hash at pair {i}");
            assert_eq!(pair[1], (5 + i) as u64, "pos_within_block at pair {i}");
        }
    }

    /// One image spanning multiple blocks — entries distribute correctly,
    /// each block gets only the entries whose absolute position falls
    /// within it. `pos_within_block` resets per block (modulo block_size).
    #[test]
    fn single_image_spanning_multiple_blocks() {
        // 48 tokens, block_size = 16 → 3 blocks.
        // Image spans positions 10..40 (30 tokens).
        // Block 0 (pos 0..16): tokens 10..16 (6 entries → 12 u64s).
        // Block 1 (pos 16..32): tokens 16..32 (16 entries → 32 u64s).
        // Block 2 (pos 32..48): tokens 32..40 (8 entries → 16 u64s).
        let positions: Vec<(u32, u64)> = (10u32..40).map(|p| (p, 0xCAFE)).collect();
        let per_block = compute_per_block_image_extra_keys(&positions, 3, 16);
        assert_eq!(per_block.len(), 3);
        assert_eq!(per_block[0].len(), 6 * 2);
        assert_eq!(per_block[1].len(), 16 * 2);
        assert_eq!(per_block[2].len(), 8 * 2);
        // Block 0: pos_within_block runs 10..16.
        for (i, pair) in per_block[0].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xCAFE);
            assert_eq!(pair[1], (10 + i) as u64);
        }
        // Block 1: pos_within_block runs 0..16 (modulo block_size).
        for (i, pair) in per_block[1].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xCAFE);
            assert_eq!(pair[1], i as u64);
        }
        // Block 2: pos_within_block runs 0..8 (token 32 → pos 0; token 39 → pos 7).
        for (i, pair) in per_block[2].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xCAFE);
            assert_eq!(pair[1], i as u64);
        }
    }

    /// Multiple images in the same block produce concatenated entries —
    /// preserving input order. Reordering the input image positions can
    /// produce different outputs (extra_keys is order-sensitive — see
    /// the `hash_tokens` doc), so production callers should sort by
    /// `token_pos` upstream.
    #[test]
    fn multiple_images_within_one_block_concat_in_input_order() {
        // 16 tokens, block_size = 16 → 1 block.
        // Image A at positions 1, 3 (hash 0xAA).
        // Image B at positions 5, 7 (hash 0xBB).
        let positions: Vec<(u32, u64)> = vec![(1, 0xAA), (3, 0xAA), (5, 0xBB), (7, 0xBB)];
        let per_block = compute_per_block_image_extra_keys(&positions, 1, 16);
        assert_eq!(per_block.len(), 1);
        assert_eq!(per_block[0], vec![0xAA, 1, 0xAA, 3, 0xBB, 5, 0xBB, 7]);
    }

    /// Out-of-range positions (>= num_blocks * block_size) are silently
    /// skipped. Defensive guard — production callers should validate
    /// upstream.
    #[test]
    fn out_of_range_positions_are_skipped() {
        // 2 blocks × block_size 16 = 32 valid positions [0, 32).
        let positions: Vec<(u32, u64)> = vec![
            (0, 0xAA),  // block 0 — kept
            (31, 0xBB), // block 1 — kept
            (32, 0xCC), // out of range — dropped
            (1000, 0xDD),
        ];
        let per_block = compute_per_block_image_extra_keys(&positions, 2, 16);
        assert_eq!(per_block.len(), 2);
        assert_eq!(per_block[0], vec![0xAA, 0]);
        assert_eq!(per_block[1], vec![0xBB, 15]);
    }

    /// Identical text + identical images → identical per-block extra_keys.
    /// Cache-reuse property: two requests with the same prefix and same
    /// image set must hit the same block hashes.
    #[test]
    fn identical_text_and_images_produce_identical_extra_keys() {
        let positions_a: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xABCD)).collect();
        let positions_b: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xABCD)).collect();
        let a = compute_per_block_image_extra_keys(&positions_a, 2, 16);
        let b = compute_per_block_image_extra_keys(&positions_b, 2, 16);
        assert_eq!(a, b);
    }

    /// Identical text + DIFFERENT images → different per-block extra_keys
    /// for blocks containing image positions. The cache-isolation property:
    /// a stale image's KV state must not be reused for a request with a
    /// different image at the same positions.
    #[test]
    fn identical_text_with_different_images_produces_different_extra_keys() {
        let positions_image_a: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xAAAA)).collect();
        let positions_image_b: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xBBBB)).collect();
        let a = compute_per_block_image_extra_keys(&positions_image_a, 2, 16);
        let b = compute_per_block_image_extra_keys(&positions_image_b, 2, 16);

        // Block 0 contains the images — must differ.
        assert_ne!(
            a[0], b[0],
            "block 0 carries image positions; different image hashes must produce different keys"
        );
        // Block 1 contains no image positions — both empty (equal).
        assert_eq!(a[1], b[1]);
        assert!(a[1].is_empty());
    }

    /// End-to-end with `hash_tokens`: per-block extra_keys must produce
    /// distinct block hashes when only the image hash differs. This is
    /// the load-bearing property the helper exists for — pinning it
    /// alongside the helper itself catches API drift in either direction.
    #[test]
    fn extra_keys_change_block_hash_under_image_swap() {
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

        // Both requests have the same text but different image hashes
        // pointing at the same token positions inside this block.
        let pos_image_a: Vec<(u32, u64)> = vec![(2, 0xAAAA), (3, 0xAAAA)];
        let pos_image_b: Vec<(u32, u64)> = vec![(2, 0xBBBB), (3, 0xBBBB)];

        let extra_a = compute_per_block_image_extra_keys(&pos_image_a, 1, 16);
        let extra_b = compute_per_block_image_extra_keys(&pos_image_b, 1, 16);

        // The block hash must differ even though the tokens match exactly.
        let hash_a = hash_tokens(&tokens, 0, &extra_a[0]);
        let hash_b = hash_tokens(&tokens, 0, &extra_b[0]);
        assert_ne!(
            hash_a, hash_b,
            "block hash MUST differ when image hash differs at the same positions; \
             otherwise paged-prefix-cache would reuse stale image KV state"
        );

        // And same-image requests MUST produce the same hash (the cache-
        // reuse half of the contract).
        let pos_image_a_again: Vec<(u32, u64)> = vec![(2, 0xAAAA), (3, 0xAAAA)];
        let extra_a_again = compute_per_block_image_extra_keys(&pos_image_a_again, 1, 16);
        let hash_a_again = hash_tokens(&tokens, 0, &extra_a_again[0]);
        assert_eq!(
            hash_a, hash_a_again,
            "block hash must be stable for identical text + identical images"
        );
    }

    /// Text-only baseline: an empty extra_keys helper output must produce
    /// the same `hash_tokens` result as passing `&[]` directly. Guards
    /// against API drift that would silently change text-only hashes
    /// (which would invalidate every existing prefix-cache entry).
    #[test]
    fn text_only_helper_matches_empty_extra_keys() {
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let per_block = compute_per_block_image_extra_keys(&[], 1, 16);
        let hash_via_helper = hash_tokens(&tokens, 0, &per_block[0]);
        let hash_via_empty = hash_tokens(&tokens, 0, &[]);
        assert_eq!(
            hash_via_helper, hash_via_empty,
            "text-only path must hash identically whether extra_keys came from this \
             helper or was passed as &[] directly"
        );
    }
}
