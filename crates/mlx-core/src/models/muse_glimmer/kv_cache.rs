//! Muse-Glimmer KV-cache specs: pure config in, model-independent specs out.
//!
//! This is the batching seam. It declares what each of the 52 decoder layers
//! needs from a paged KV cache and nothing else — no weights, no MLX arrays, no
//! device. The generic side (`crate::transformer::kv_cache_spec`) groups the
//! specs, sizes admission, and owns block tables.
//!
//! Two facts about this decoder shape the file:
//!
//!   * The attention pattern is `[Sliding, Sliding, Sliding, Full]` x 13, so 39
//!     sliding layers and 13 full ones.
//!   * Head geometry is UNIFORM. One `head_dim` (128) and one
//!     `num_key_value_heads` (2) serve every layer; the checkpoint has no
//!     `global_head_dim` / `global_num_key_value_heads` / `attention_k_eq_v`
//!     overrides. So unlike gemma4 there is no per-kind geometry to resolve, the
//!     physical layout is loop-invariant, and grouping yields exactly TWO groups.
//!
//! What is deliberately NOT here:
//!
//!   * NoPE. The 13 full layers are NoPE (`layer_rope_theta[i] == 0`), and that
//!     is invisible to caching and scheduling. Confirmed in vLLM: nothing under
//!     `vllm/v1/core/` branches on positional encoding, and block hashes are
//!     CHAINED over the prefix, so a cached block is bound to the offset it was
//!     computed at whatever the layer kind. "NoPE" also does not mean
//!     "position-independent" — Llama 4 applies `attn_temperature_tuning` only on
//!     its NoPE layers, as a function of positions. Do not try to exploit
//!     position-independence here or anywhere downstream.
//!   * KV sharing. This checkpoint has no `num_kv_shared_layers` or any
//!     aliasing key, so `shared_kv_anchor` stays `None` on every layer and each
//!     logical layer owns its own physical storage.

use std::sync::{Arc, Mutex};

use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{BlockAllocator, CacheRecency, LayerKVPool, PageLayout, PagedAttentionConfig};
use napi::bindgen_prelude::{Error, Result};

use crate::cache_limit::PoolCacheLimitGuard;
use crate::engine::governor::governor::{Governor, ModelGuard, ModelRegistration};
use crate::models::muse_glimmer::config::{LayerKind, MuseGlimmerConfig};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use crate::transformer::{
    Activations, AttentionKind, HybridKVCacheCoordinator, KVCacheDType, KVCacheGroup,
    KVCachePhysicalLayout, KvFormat, LayerKVCacheSpec, group_layer_kv_cache_specs,
    validate_layer_kv_cache_specs,
};

use super::memory::{MuseGlimmerPoolPlan, global_metal_dtype, global_spec_dtype};

const BYTES_PER_MIB: u64 = 1024 * 1024;
const MIN_POOL_MEMORY_MB: u64 = mlx_paged_attn::MIN_GPU_MEMORY_MB as u64;

/// Build Muse-Glimmer's model-independent per-layer KV-cache specs.
///
/// Pure function of the validated config plus the two physical knobs the caller
/// owns (`block_size`, `cache_dtype`). Sliding layers carry the window; full
/// layers carry none. Fails closed on every input that cannot produce a valid
/// physical layout rather than emitting a spec the seam would have to interpret.
pub fn compute_layer_kv_cache_specs(
    config: &MuseGlimmerConfig,
    block_size: u32,
    cache_dtype: KVCacheDType,
) -> std::result::Result<Vec<LayerKVCacheSpec>, String> {
    compute_layer_kv_cache_specs_hybrid(config, block_size, cache_dtype, cache_dtype)
}

/// Build Muse-Glimmer's model-independent per-layer KV-cache specs with
/// independent cache dtypes for full-attention layers (`full_dtype`, e.g.
/// `KVCacheDType::Int8`) and sliding-window layers (`sliding_dtype`, e.g.
/// `KVCacheDType::BFloat16`).
pub fn compute_layer_kv_cache_specs_hybrid(
    config: &MuseGlimmerConfig,
    block_size: u32,
    full_dtype: KVCacheDType,
    sliding_dtype: KVCacheDType,
) -> std::result::Result<Vec<LayerKVCacheSpec>, String> {
    let text = &config.text_config;

    if block_size == 0 {
        return Err("muse_glimmer KV cache specs require block_size > 0".to_string());
    }

    // Config load refuses both of these already; repeated here because this
    // function is `pub` and must not trust that its caller came through
    // `MuseGlimmerConfig::from_json_str`.
    //
    // The window is bounded at `i32::MAX`, not at `u32::MAX`, even though
    // `AttentionKind` stores it as a `u32`. The reason is downstream: every
    // consumer of the window takes an `i32` — the kernel's `sliding_window` FFI
    // argument and `create_causal_mask`'s `window_size` — so a value in
    // `[2^31, 2^32-1]` fits the spec type and still arrives at a dispatch
    // negative (3_000_000_000 -> -1_294_967_296), where the mask route silently
    // masks every key. `paged_window_for_kind` refuses it a third time; see its
    // docs for the measurement.
    let sliding_window = i32::try_from(text.sliding_window)
        .map(|window| {
            // `text.sliding_window` is a `usize`, so the checked value cannot be
            // negative and this is the identity. Spelled `unsigned_abs` rather
            // than `as u32` so no cast survives in this file to be copied into a
            // context where the sign is not already known.
            window.unsigned_abs()
        })
        .map_err(|_| {
            format!(
                "muse_glimmer KV cache specs: sliding_window {} exceeds i32::MAX ({}); \
                 the window's consumers are an i32 kernel argument and an i32 mask \
                 width, and a value past i32::MAX reaches them negative",
                text.sliding_window,
                i32::MAX
            )
        })?;
    if sliding_window == 0 {
        return Err(
            "muse_glimmer KV cache specs require sliding_window > 0; a 0 window would \
             reach the seam as SlidingWindow { sliding_window: 0 } and widen 39 layers \
             to full attention"
                .to_string(),
        );
    }

    // Head geometry is uniform across all 52 layers; only the cache dtype may
    // differ between full-attention (Group 0) and sliding-window (Group 1) layers.
    let head_size = u32::try_from(text.head_dim).map_err(|_| {
        format!(
            "muse_glimmer KV cache specs: head_dim {} does not fit in a u32",
            text.head_dim
        )
    })?;
    let num_kv_heads = u32::try_from(text.num_key_value_heads).map_err(|_| {
        format!(
            "muse_glimmer KV cache specs: num_key_value_heads {} does not fit in a u32",
            text.num_key_value_heads
        )
    })?;
    let full_layout = KVCachePhysicalLayout::new(block_size, num_kv_heads, head_size, full_dtype);
    let sliding_layout =
        KVCachePhysicalLayout::new(block_size, num_kv_heads, head_size, sliding_dtype);
    if !full_layout.is_valid() || !sliding_layout.is_valid() {
        return Err(format!(
            "muse_glimmer KV cache specs: invalid physical layout \
             block_size={block_size}, num_kv_heads={num_kv_heads}, head_size={head_size}"
        ));
    }

    // A 0-layer config is the one shape the arity check below AGREES with: empty
    // tables give `0 == 0`, the loop iterates nothing, and this function returns
    // `Ok(vec![])`. The refusal then lands two layers away, in
    // `compute_layer_kv_cache_groups`' both-kinds guard, whose message reads
    // "0 layers produced 0 full-attention group(s)" and blames grouping for a
    // config field. Config load refuses it (`config.rs`), but this is `pub` and
    // must not trust that its caller came through `from_json_str`.
    //
    // `num_attention_heads` is deliberately NOT re-checked here: this seam never
    // reads it. The physical layout comes from `num_key_value_heads` and
    // `head_dim`, which is exactly why a 0 query-head count is invisible to the
    // cache and has to be caught at config load instead.
    if text.num_hidden_layers == 0 {
        return Err(
            "muse_glimmer KV cache specs require num_hidden_layers > 0; a 0 agrees with \
             empty layer tables and would derive an empty spec set, deferring the refusal \
             to grouping where it reads as a grouping failure"
                .to_string(),
        );
    }

    // `from_json_str` guarantees this, but the loop below indexes `layer_kinds`
    // for every layer, so the arity is checked rather than assumed: a `pub` entry
    // point must fail closed on a config assembled elsewhere, never panic.
    if text.layer_kinds.len() != text.num_hidden_layers {
        return Err(format!(
            "muse_glimmer KV cache specs: layer_kinds has {} entries but \
             num_hidden_layers is {}",
            text.layer_kinds.len(),
            text.num_hidden_layers
        ));
    }

    let mut specs = Vec::with_capacity(text.num_hidden_layers);
    for layer_index in 0..text.num_hidden_layers {
        let Some(kind) = text.layer_kinds.get(layer_index) else {
            return Err(format!(
                "muse_glimmer KV cache specs: layer_kinds has no entry for layer \
                 {layer_index}"
            ));
        };
        // No `shared_with_anchor` branch: this decoder has no KV-shared layers.
        specs.push(match kind {
            LayerKind::Full => LayerKVCacheSpec::full(layer_index, full_layout),
            LayerKind::Sliding => {
                LayerKVCacheSpec::sliding_window(layer_index, sliding_window, sliding_layout)
            }
        });
    }

    validate_layer_kv_cache_specs(&specs)
        .map_err(|e| format!("muse_glimmer KV cache specs failed validation: {e}"))?;
    Ok(specs)
}

/// Group Muse-Glimmer's layers into compatible KV cache pools.
///
/// `max_chunk` is the largest number of tokens that can be in flight against the
/// cache at once, and it is what sizes the sliding pool:
/// `min(window - 1 + max_chunk, max_model_len)` rounded up to blocks, plus one
/// for the block the live window straddles. It is NOT `window x max_num_seqs`.
/// Raising the prefill chunk raises this requirement linearly, so the caller must
/// pass the SAME value its prefill loop actually uses — vLLM keeps the pool sizer
/// and the runtime admission gate on one source of truth
/// (`single_type_kv_cache_manager.py:178-186`, whose comment names both failure
/// modes: "re-introduce the deadlock from issue #39734 or, worse, mid-prefill
/// OOM"; the lookup that wires that single source is `:1860-1875`) precisely
/// because drift between them is either a deadlock or a mid-prefill OOM.
pub fn compute_layer_kv_cache_groups(
    config: &MuseGlimmerConfig,
    block_size: u32,
    cache_dtype: KVCacheDType,
    max_chunk: u32,
) -> std::result::Result<Vec<KVCacheGroup>, String> {
    compute_layer_kv_cache_groups_hybrid(config, block_size, cache_dtype, cache_dtype, max_chunk)
}

/// Group Muse-Glimmer's layers into two hybrid-precision KV cache pools:
/// - Group 0: 13 `AttentionKind::Full` layers in `full_dtype` (e.g. `Int8`)
/// - Group 1: 39 `AttentionKind::SlidingWindow` layers in `sliding_dtype` (e.g. `BFloat16`)
pub fn compute_layer_kv_cache_groups_hybrid(
    config: &MuseGlimmerConfig,
    block_size: u32,
    full_dtype: KVCacheDType,
    sliding_dtype: KVCacheDType,
    max_chunk: u32,
) -> std::result::Result<Vec<KVCacheGroup>, String> {
    // 0 is not "no tokens in flight". In this repo it is the chunk-size sentinel
    // for "do not chunk; run legacy single-shot prefill"
    // (`crate::array::paged_prefill_chunk_size`), so the effective chunk is the
    // WHOLE prompt. Sizing the sliding pool from a literal 0 would provision the
    // window alone and under-provision by the entire prompt length, which is the
    // failure mode this argument exists to prevent. Make the caller resolve the
    // sentinel instead of guessing which meaning it had.
    if max_chunk == 0 {
        return Err(
            "muse_glimmer KV cache groups require max_chunk > 0; 0 is this repo's \
             \"do not chunk, single-shot prefill\" sentinel, where the in-flight token \
             budget is the whole prompt — pass that budget (max_position_embeddings for \
             an unchunked prefill), not the sentinel"
                .to_string(),
        );
    }

    let specs = compute_layer_kv_cache_specs_hybrid(config, block_size, full_dtype, sliding_dtype)?;

    // Both halves of the `max_position_embeddings` contract, re-checked here for
    // the same reason as the geometry above: this is `pub` and must not trust a
    // config that skipped `from_json_str`. The zero half is the one that fails
    // OPEN — `u32::try_from(0)` succeeds, and a 0 `max_model_len` makes the
    // full-attention bound `div_ceil(0, block_size) == 0`. That is an `Ok`
    // describing a pool that can hold nothing, and it stays silent all the way
    // through a gemma4-shaped sizer: `group_reserved_blocks(Full, 0, width)` is 0
    // at every width, so the 13 full layers contribute no bytes and no memory
    // check ever trips.
    if config.text_config.max_position_embeddings == 0 {
        return Err(format!(
            "muse_glimmer KV cache groups: max_position_embeddings must be non-zero, got {}; \
             it is the seam's max_model_len and a 0 admits no blocks at all",
            config.text_config.max_position_embeddings
        ));
    }
    let max_model_len =
        u32::try_from(config.text_config.max_position_embeddings).map_err(|_| {
            format!(
                "muse_glimmer KV cache groups: max_position_embeddings {} does not fit in a u32",
                config.text_config.max_position_embeddings
            )
        })?;
    group_specs_enforcing_hybrid(&specs, max_model_len, max_chunk)
}

fn group_specs_enforcing_hybrid(
    specs: &[LayerKVCacheSpec],
    max_model_len: u32,
    max_chunk: u32,
) -> std::result::Result<Vec<KVCacheGroup>, String> {
    let groups = group_layer_kv_cache_specs(specs, max_model_len, max_chunk)
        .map_err(|e| format!("muse_glimmer KV cache grouping failed: {e}"))?;

    // The two-group contract, enforced where it is produced.
    //
    // Downstream is told to HARD-CODE `group_id` 0 as the full group rather than
    // discover it, and group 0's adapter is the one returned from
    // `paged_adapter()` and the one that publishes into the content-addressed
    // prefix cache. A single-kind `layer_types` table parses cleanly — the
    // config's NoPE<->Full biconditional only fires on a disagreement BETWEEN
    // the two tables, and a uniform table agrees with itself — and would collapse
    // grouping to one group. All-sliding is the silent direction: group 0 becomes
    // the SLIDING group, and a sliding block's contents depend on where the
    // window was when it was written, so a later turn resumes from a prefix hit
    // describing a different window offset. All-full is the loud one: anything
    // indexing `groups[1]` panics.
    //
    // Deliberately "both kinds present" and NOT the `[S,S,S,F]` x 13 pattern —
    // a variant with a different ratio is still a hybrid, and this guard refuses
    // no legal Muse-Glimmer checkpoint. gemma4 carries the same half of this at
    // `gemma4/model.rs:2108-2113`. Note ">1 full group" is unreachable here: one
    // uniform physical layout cannot key two distinct full groups.
    let full_groups = groups
        .iter()
        .filter(|group| matches!(group.attention_kind, AttentionKind::Full))
        .count();
    let sliding_groups = groups
        .iter()
        .filter(|group| matches!(group.attention_kind, AttentionKind::SlidingWindow { .. }))
        .count();
    if full_groups == 0 || sliding_groups == 0 {
        return Err(format!(
            "muse_glimmer KV cache groups: this decoder is hybrid by construction, so \
             grouping must yield both attention kinds, but {} layers produced {} \
             full-attention group(s) and {} sliding-window group(s). Downstream hard-codes \
             group_id 0 as the full group — its adapter is the one published into the \
             content-addressed prefix cache — so a single-kind layer_types table would \
             hand that role to the wrong group instead of failing",
            specs.len(),
            full_groups,
            sliding_groups
        ));
    }

    Ok(groups)
}

/// Physical blocks to reserve for one KV group in a SHARED pool, given how many
/// sequences the scheduler may keep live at once.
///
/// A sliding group WIDENS: `max(max_admission_blocks, scheduler_width) + 1`.
///
///   * `max(…, scheduler_width)` — every live row needs at least one starter
///     block, so a window smaller than the scheduler width must not be the
///     binding constraint.
///   * `+ 1` — the group's NULL BLOCK, the sentinel `remove_skipped_blocks` /
///     `replace_block` write into retired slots. This is gemma4's
///     `null_block_bytes` term, one block per sliding group
///     (`gemma4/model.rs:2148-2157`), and it is what makes
///     `required_bytes_for_width(1)` equal `minimum_pool_bytes` exactly
///     (`gemma4/model.rs:2182-2196`). Drop it and the pool deadlocks at full
///     occupancy with no block to retire slots into.
///
///     It is NOT the straddled-window block. That one is a different block and is
///     already inside `max_admission_blocks`:
///     `AttentionKind::sliding_window_max_admission_blocks`
///     (`transformer/kv_cache_spec.rs:64-79`) ends in its own `+ 1` for the
///     unaligned window head, and vLLM spends it the same way —
///     `SlidingWindowSpec.max_memory_usage_bytes` is `max_blocks *
///     page_size_bytes` with nothing added on top, and
///     `ChunkedLocalAttentionSpec` omits that `+1` because chunk boundaries ARE
///     block-aligned. Two `+1`s, two blocks; reading them as one invites deleting
///     either, and both deletions are load-bearing.
///     `the_reservations_plus_one_is_the_null_block_not_the_straddled_window_block`
///     pins the distinction.
///
/// A full group is returned unchanged: it is already bounded by `max_model_len`,
/// and gemma4's `null_block_bytes` term excludes full groups.
///
/// This number is a POOL RESERVATION and never a block-table row width. Rows are
/// append-only while blocks are recycled — a recycled slot is overwritten with the
/// null block at its existing index, nothing shifts down — so the row width stays
/// `div_ceil(max_model_len, block_size)` for sliding layers too. vLLM's
/// `SlidingWindowSpec` deliberately does not override `max_num_blocks_per_req`
/// for this reason. Keep the two numbers in separate code paths so they cannot be
/// confused.
pub fn group_reserved_blocks(
    attention_kind: AttentionKind,
    max_admission_blocks: u32,
    scheduler_width: u32,
) -> u32 {
    match attention_kind {
        AttentionKind::Full => max_admission_blocks,
        AttentionKind::SlidingWindow { .. } => {
            max_admission_blocks.max(scheduler_width).saturating_add(1)
        }
    }
}

// ─── The window-carrying contract ────────────────────────────────────────────
//
// Hoisted to `crate::transformer::kv_cache_spec` and re-exported here so
// Muse-Glimmer's callers, persistence setup, and contract tests share a single
// source of truth.
pub use crate::transformer::kv_cache_spec::{
    PagedWindowSlot, WindowCarrier, admit_paged_dispatch_plan, paged_window_for_group,
    paged_window_for_kind,
};

// ─── Governor-managed hybrid dynamic KV pools ────────────────────────────────

mod governor_pools_vis {
    use super::*;

    /// Governor-registered hybrid dynamic KV pools for Muse-Glimmer:
    /// - Group 0: 13 Global (full-attention, NoPE) layers (`Bf16` default or `Int8` opt-in,
    ///   geometric extent-grown, shared [`CacheRecency`] clock).
    /// - Group 1: 39 Sliding-Window (`2048`) layers (`Bf16`, linearly extent-grown up
    ///   to `plan.swa_max_blocks`).
    ///
    /// Field drop order is deliberate: `coordinator` and `pool_guards` drop BEFORE
    /// `guard: ModelGuard<'static>` unregisters from the [`Governor`].
    pub struct MuseGovernorPagedPools {
        pub coordinator: HybridKVCacheCoordinator,
        pub prefill_windows: Vec<PagedWindowSlot>,
        pub decode_windows: Vec<PagedWindowSlot>,
        pub pool_guards: Vec<PoolCacheLimitGuard>,
        pub recency: Arc<CacheRecency>,
        pub guard: ModelGuard<'static>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use governor_pools_vis::MuseGovernorPagedPools;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use governor_pools_vis::MuseGovernorPagedPools;

/// Build Muse-Glimmer's governor-managed hybrid dynamic KV pools from a resolved
/// [`MuseGlimmerPoolPlan`].
///
/// - Group 0 (Full, `plan.kv_format` -> `MetalDtype::BFloat16` default or `MetalDtype::Int8`
///   opt-in, vLLM `PageLayout::default()`): `BlockAllocator::with_recency`, governor admission,
///   geometric extent growth (`extent ..= extent * 8`), memory ceiling, and activations.
/// - Group 1 (SWA, `MetalDtype::BFloat16`, vLLM `PageLayout::default()`):
///   `BlockAllocator::new`, governor admission, linear extent growth, memory ceiling,
///   and activations.
/// - Wrapped in `governor.load_pool(...)`, held resident via `hold_resident_all()`,
///   and registered with `cache_limit::coordinator()` via `register_dynamic_pool` for
///   both groups.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn build_governor_paged_pools(
    model_id: u64,
    config: &MuseGlimmerConfig,
    plan: &MuseGlimmerPoolPlan,
    governor: &'static Governor,
    activations: Activations,
) -> Result<MuseGovernorPagedPools> {
    build_governor_paged_pools_inner(model_id, config, plan, governor, activations)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_governor_paged_pools(
    model_id: u64,
    config: &MuseGlimmerConfig,
    plan: &MuseGlimmerPoolPlan,
    governor: &'static Governor,
    activations: Activations,
) -> Result<MuseGovernorPagedPools> {
    build_governor_paged_pools_inner(model_id, config, plan, governor, activations)
}

/// Size upfront `initial_blocks` and shrink-floor `runway_blocks` for growable
/// zero-copy CUDA VMM KV pools, leaving `max_blocks` untouched.
///
/// When `!zero_copy_cuda_vmm` (Metal, CPU, or legacy non-VMM CUDA) or the pool
/// is fixed-capacity (`runway_blocks >= max_blocks`, e.g. 1-lane SWA where
/// `swa_runway_blocks == swa_max_blocks`), returns `(initial_blocks, runway_blocks)`
/// unchanged.
///
/// For growable zero-copy CUDA VMM pools:
/// - `runway_blocks` stays clamped to the lean 2 MiB VMM floor (`256` BF16 /
///   `512` INT8 for Full, `256` for SWA).
/// - `initial_blocks` scales with `available_headroom_bytes`
///   (`plan.memory_plan.dynamic_budget_bytes`) so hosts with generous VRAM
///   avoid mid-run Windows WDDM `D3DKMTMakeResident` VMM grow stalls:
///   - **Group 0 (Full)**: `>= 16 GiB -> 4 GiB`, `>= 8 GiB -> 2 GiB`,
///     `>= 4 GiB -> 1 GiB`, `< 4 GiB -> runway`, capped at `headroom / 4` and
///     `max_blocks`, aligned down to 256-block (512 for INT8) multiples
///     (`>= clamped_runway`).
///   - **Group 1 (SWA)**: when `headroom >= 16 GiB` and
///     `max_blocks * bytes_per_block <= headroom / 8`, start at `max_blocks`;
///     otherwise cap by `headroom / 8` and align down to 256-block multiples
///     (`>= clamped_runway`).
pub fn clamp_cuda_vmm_pool_blocks(
    attention_kind: AttentionKind,
    kv_format: KvFormat,
    initial_blocks: u32,
    runway_blocks: u32,
    max_blocks: u32,
    bytes_per_block: u64,
    available_headroom_bytes: u64,
    zero_copy_cuda_vmm: bool,
) -> (u32, u32) {
    if !zero_copy_cuda_vmm || runway_blocks >= max_blocks {
        return (initial_blocks, runway_blocks);
    }
    const GIB: u64 = 1u64 << 30;
    let align = match attention_kind {
        AttentionKind::Full => match kv_format {
            KvFormat::Int8 => 512u32,
            KvFormat::Bf16 | KvFormat::Nvfp4 | KvFormat::Fp8 => 256u32,
        },
        AttentionKind::SlidingWindow { .. } => 256u32,
    };
    let clamped_runway = runway_blocks.min(align).min(max_blocks).max(1);
    let bpb = bytes_per_block.max(1);
    let clamped_initial = match attention_kind {
        AttentionKind::Full => {
            let target_bytes = if available_headroom_bytes >= 16 * GIB {
                4 * GIB
            } else if available_headroom_bytes >= 8 * GIB {
                2 * GIB
            } else if available_headroom_bytes >= 4 * GIB {
                GIB
            } else {
                0
            };
            let capped_bytes = target_bytes.min(available_headroom_bytes / 4);
            let raw_blocks = (capped_bytes / bpb).min(u64::from(u32::MAX)) as u32;
            let aligned_blocks = (raw_blocks / align) * align;
            aligned_blocks.max(clamped_runway).min(max_blocks).max(1)
        }
        AttentionKind::SlidingWindow { .. } => {
            if available_headroom_bytes >= 16 * GIB
                && u64::from(max_blocks).saturating_mul(bpb) <= available_headroom_bytes / 8
            {
                max_blocks.max(clamped_runway).max(1)
            } else {
                let headroom_cap_blocks =
                    ((available_headroom_bytes / 8) / bpb).min(u64::from(u32::MAX)) as u32;
                let aligned_blocks =
                    (initial_blocks.min(headroom_cap_blocks).min(max_blocks) / align) * align;
                aligned_blocks.max(clamped_runway).min(max_blocks).max(1)
            }
        }
    };
    (clamped_initial, clamped_runway)
}

/// Compute aligned CUDA VMM extent growth step and geometric `max_step` in blocks.
///
/// On CUDA VMM (`zero_copy_cuda_vmm == true`):
/// - Aligns `extent` to `256` blocks (`512` for INT8 Full) so each VMM grow
///   matches exact 2 MiB physical granularity boundaries.
/// - On Windows (`is_windows == true`), caps geometric `max_step` to at most
///   `512 MiB` worth of blocks (aligned to `256`/`512`, floored at `extent`)
///   to avoid multi-second WDDM `D3DKMTMakeResident` stalls during rare grows.
pub fn effective_cuda_vmm_growth_blocks(
    attention_kind: AttentionKind,
    kv_format: KvFormat,
    extent_blocks: u32,
    max_blocks: u32,
    bytes_per_block: u64,
    zero_copy_cuda_vmm: bool,
    is_windows: bool,
) -> (u32, u32) {
    let max_b = max_blocks.max(1);
    if !zero_copy_cuda_vmm {
        let extent = extent_blocks.max(1).min(max_b);
        let max_step = extent.saturating_mul(16).min(max_b).max(extent);
        return (extent, max_step);
    }
    let align = match attention_kind {
        AttentionKind::Full if matches!(kv_format, KvFormat::Int8) => 512u32,
        _ => 256u32,
    };
    let extent = ((extent_blocks.max(align) / align) * align)
        .min(max_b)
        .max(1);
    let mut max_step = extent.saturating_mul(16).min(max_b).max(extent);
    if is_windows {
        const WINDOWS_MAX_GROW_BYTES: u64 = 512u64 << 20;
        let bpb = bytes_per_block.max(1);
        let cap_raw = (WINDOWS_MAX_GROW_BYTES / bpb).min(u64::from(u32::MAX)) as u32;
        let cap_aligned = ((cap_raw / align) * align).max(extent);
        max_step = max_step.min(cap_aligned).max(extent);
    }
    (extent, max_step.min(max_b).max(extent))
}

fn build_governor_paged_pools_inner(
    model_id: u64,
    config: &MuseGlimmerConfig,
    plan: &MuseGlimmerPoolPlan,
    governor: &'static Governor,
    activations: Activations,
) -> Result<MuseGovernorPagedPools> {
    if matches!(plan.kv_format, KvFormat::Nvfp4 | KvFormat::Fp8) {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer paged KV pools do not support {}; use 'int8' or 'bf16'",
            plan.kv_format.as_str()
        )));
    }
    let block_size = plan.block_size;
    let max_model_len = plan.effective_window_tokens.max(block_size);
    let max_chunk = plan.max_chunk.max(1);
    let lanes = u32::try_from(plan.lanes.max(1)).unwrap_or(u32::MAX);
    let full_spec_dtype = global_spec_dtype(plan.kv_format);
    let sliding_spec_dtype = KVCacheDType::BFloat16;
    let full_metal_dtype = global_metal_dtype(plan.kv_format);
    let sliding_metal_dtype = MetalDtype::BFloat16;
    // Muse-Glimmer hs128 always uses vLLM PageLayout::default() (never KTM).
    let page_layout = PageLayout::default();

    let specs = compute_layer_kv_cache_specs_hybrid(
        config,
        block_size,
        full_spec_dtype,
        sliding_spec_dtype,
    )
    .map_err(Error::from_reason)?;
    let groups = group_specs_enforcing_hybrid(&specs, max_model_len, max_chunk)
        .map_err(Error::from_reason)?;

    let prefill_carrier = if unsafe { mlx_sys::mlx_paged_prefill_swa_supported() } {
        WindowCarrier::KernelArgument
    } else {
        WindowCarrier::ExplicitMask
    };
    let prefill_windows: Vec<PagedWindowSlot> =
        admit_paged_dispatch_plan(&groups, &vec![prefill_carrier; groups.len()])
            .map_err(Error::from_reason)?;
    let decode_windows: Vec<PagedWindowSlot> =
        admit_paged_dispatch_plan(&groups, &vec![WindowCarrier::KernelArgument; groups.len()])
            .map_err(Error::from_reason)?;

    let registration = ModelRegistration {
        model_id,
        hard_budget: plan.memory_plan.hard_budget_bytes,
        untracked: plan.memory_plan.untracked_reserve_bytes(),
        page_bytes: plan.global_bytes_per_block,
    };
    let ceiling_bytes = plan.memory_plan.ceiling_bytes();
    let recency = Arc::new(CacheRecency::new());
    let zero_copy_cuda_vmm = !crate::accelerator::host_has_metal()
        && crate::accelerator::cuda_ops_available()
        && unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() };

    let headroom_bytes = plan.memory_plan.dynamic_budget_bytes;
    let raw_global_initial = plan
        .global_initial_blocks
        .max(plan.global_runway_blocks)
        .min(plan.global_max_blocks);
    let raw_global_runway = plan.global_runway_blocks.min(plan.global_max_blocks);
    let (target_global_initial, global_runway_blocks) = clamp_cuda_vmm_pool_blocks(
        AttentionKind::Full,
        plan.kv_format,
        raw_global_initial,
        raw_global_runway,
        plan.global_max_blocks,
        plan.global_bytes_per_block,
        headroom_bytes,
        zero_copy_cuda_vmm,
    );
    let min_global_initial = global_runway_blocks.min(plan.global_max_blocks);

    let raw_swa_initial = plan
        .swa_initial_blocks
        .max(plan.swa_runway_blocks)
        .min(plan.swa_max_blocks);
    let raw_swa_runway = plan.swa_runway_blocks.min(plan.swa_max_blocks);
    let (target_swa_initial, swa_runway_blocks) = clamp_cuda_vmm_pool_blocks(
        AttentionKind::SlidingWindow {
            sliding_window: u32::try_from(config.text_config.sliding_window).unwrap_or(u32::MAX),
        },
        KvFormat::Bf16,
        raw_swa_initial,
        raw_swa_runway,
        plan.swa_max_blocks,
        plan.swa_bytes_per_block,
        headroom_bytes,
        zero_copy_cuda_vmm,
    );
    let min_swa_initial = swa_runway_blocks.min(plan.swa_max_blocks);

    let build_for_initial = |global_initial_blocks: u32,
                             swa_initial_blocks: u32|
     -> std::result::Result<
        (ModelGuard<'static>, HybridKVCacheCoordinator),
        String,
    > {
        let mut group_configs = Vec::with_capacity(groups.len());
        let mut runway_bytes = 0u64;
        for group in &groups {
            let num_layers = u32::try_from(group.physical_layer_indices.len())
                .map_err(|_| "Muse-Glimmer KV group layer count overflows u32".to_string())?;
            let (initial_blocks, runway_blocks, max_blocks, bpb, extent_blocks, metal_dtype) =
                match group.attention_kind {
                    AttentionKind::Full => (
                        global_initial_blocks
                            .max(global_runway_blocks)
                            .min(plan.global_max_blocks),
                        global_runway_blocks.min(plan.global_max_blocks),
                        plan.global_max_blocks,
                        plan.global_bytes_per_block,
                        plan.global_extent_blocks,
                        full_metal_dtype,
                    ),
                    AttentionKind::SlidingWindow { .. } => (
                        swa_initial_blocks
                            .max(swa_runway_blocks)
                            .min(plan.swa_max_blocks),
                        swa_runway_blocks.min(plan.swa_max_blocks),
                        plan.swa_max_blocks,
                        plan.swa_bytes_per_block,
                        plan.swa_extent_blocks,
                        sliding_metal_dtype,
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
                max_batch_size: Some(lanes),
            };
            let group_runway_bytes = LayerKVPool::projected_initial_resident_bytes_with_layout(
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
                extent_blocks,
                metal_dtype,
            ));
        }
        let recency_clone = Arc::clone(&recency);
        governor.load_pool(registration, runway_bytes, || {
            let mut adapters = Vec::with_capacity(groups.len());
            for (
                group,
                (pa_config, initial_blocks, runway_blocks, max_blocks, extent_blocks, metal_dtype),
            ) in groups.iter().zip(group_configs)
            {
                let allocator = match group.attention_kind {
                    AttentionKind::Full => Arc::new(Mutex::new(BlockAllocator::with_recency(
                        initial_blocks,
                        max_blocks,
                        block_size,
                        Arc::clone(&recency_clone),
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
                .map_err(|e| {
                    format!(
                        "Failed to construct Muse-Glimmer KV group {} pool: {e}",
                        group.group_id
                    )
                })?;
                // Every Muse-Glimmer CUDA paged reader (`mlx_paged_attention_grouped_gqa16_d128_cuda`
                // and `mlx_paged_prefill_tc_d128_gqa16_cuda`) strictly predicates accesses on
                // written token/block bounds, and `BlockAllocator` recycles freed blocks without
                // zeroing; skip CUDA VMM tail `cudaMemsetAsync` to avoid WDDM alloc-stream stalls.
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
                        "Failed to construct Muse-Glimmer KV group {} adapter: {e}",
                        group.group_id
                    )
                })?;
                adapter.set_admission(Arc::new(governor));
                let pool_vmm =
                    zero_copy_cuda_vmm || adapter.layer_kv_pool().is_zero_copy_resizable();
                match group.attention_kind {
                    AttentionKind::Full if runway_blocks < max_blocks => {
                        let actual_bpb = adapter
                            .bytes_per_block()
                            .unwrap_or(plan.global_bytes_per_block)
                            .max(1);
                        let (extent, max_step) = effective_cuda_vmm_growth_blocks(
                            group.attention_kind,
                            plan.kv_format,
                            extent_blocks,
                            max_blocks,
                            actual_bpb,
                            pool_vmm,
                            cfg!(target_os = "windows"),
                        );
                        adapter.set_extent_growth_geometric(extent, max_step);
                        adapter.set_extent_runway_blocks(runway_blocks.min(initial_blocks));
                    }
                    AttentionKind::SlidingWindow { .. } if runway_blocks < max_blocks => {
                        let actual_bpb = adapter
                            .bytes_per_block()
                            .unwrap_or(plan.swa_bytes_per_block)
                            .max(1);
                        let (extent, _) = effective_cuda_vmm_growth_blocks(
                            group.attention_kind,
                            KvFormat::Bf16,
                            extent_blocks,
                            max_blocks,
                            actual_bpb,
                            pool_vmm,
                            cfg!(target_os = "windows"),
                        );
                        adapter.set_extent_growth(extent);
                        adapter.set_extent_runway_blocks(runway_blocks.min(initial_blocks));
                    }
                    _ => {}
                }
                adapter.set_memory_ceiling(ceiling_bytes);
                adapter.set_activations(activations);
                adapters.push(adapter);
            }

            HybridKVCacheCoordinator::new(&specs, groups.clone(), adapters, lanes)
        })
    };

    let (guard, mut coordinator) =
        match build_for_initial(target_global_initial, target_swa_initial) {
            Ok(loaded) => loaded,
            Err(first_err)
                if target_global_initial > min_global_initial
                    || target_swa_initial > min_swa_initial =>
            {
                tracing::warn!(
                    target_global_initial,
                    min_global_initial,
                    target_swa_initial,
                    min_swa_initial,
                    error = %first_err,
                    "Muse-Glimmer upfront KV pool allocation fell back to compact runways"
                );
                build_for_initial(min_global_initial, min_swa_initial)
                    .map_err(Error::from_reason)?
            }
            Err(err) => return Err(Error::from_reason(err)),
        };

    coordinator
        .hold_resident_all()
        .map_err(Error::from_reason)?;

    let mut pool_guards = Vec::with_capacity(coordinator.groups().len());
    for gid in 0..coordinator.groups().len() {
        let initial_bytes = coordinator
            .adapter(gid)
            .map(|a| a.pool_resident_bytes())
            .unwrap_or(0);
        let pool_guard = if let Ok(adapter) = coordinator.adapter_mut(gid) {
            crate::engine::persistence::register_dynamic_pool(adapter, initial_bytes)
        } else {
            crate::cache_limit::coordinator().register_pool(initial_bytes)
        };
        pool_guards.push(pool_guard);
    }

    Ok(MuseGovernorPagedPools {
        coordinator,
        prefill_windows,
        decode_windows,
        pool_guards,
        recency,
        guard,
    })
}

/// Ensure Group 1 (SWA) has free/evictable (or extent-grown) block headroom for
/// `needed_blocks` newly allocated physical SWA blocks.
///
/// Intended to be called inside each row's governor `Scope` (e.g. `claim_step_rows`,
/// prefill chunk loops, or state-anchor restore) so extent growth on Group 1 is
/// admitted under that row's claim before any reclaim/deferral decision.
pub fn ensure_swa_headroom_for_blocks(
    coordinator: &mut HybridKVCacheCoordinator,
    needed_blocks: u32,
) -> Result<()> {
    if needed_blocks == 0 {
        return Ok(());
    }
    let Some(swa) = coordinator.sliding_adapter_mut() else {
        return Ok(());
    };
    let tel = swa.block_telemetry().map_err(Error::from_reason)?;
    let available = tel.free_blocks.saturating_add(tel.evictable_blocks);
    if needed_blocks <= available {
        return Ok(());
    }
    if tel.total_blocks < tel.max_total_blocks {
        let shortfall = needed_blocks.saturating_sub(available);
        let _ = swa.try_grow_pool(shortfall);
    }
    Ok(())
}

/// Ensure Group 1 (SWA) has free/evictable (or extent-grown) block headroom for
/// `seq_id` to reach `target_total` logical tokens.
///
/// Intended to be called inside each row's governor `Scope` (e.g. `claim_step_rows`
/// or prefill chunk loops) so extent growth on Group 1 is admitted under that row's
/// claim before any reclaim/deferral decision.
pub fn ensure_swa_headroom_for_total(
    coordinator: &mut HybridKVCacheCoordinator,
    seq_id: SeqId,
    target_total: u32,
) -> Result<()> {
    let needed_blocks = {
        let Some(swa) = coordinator.sliding_adapter() else {
            return Ok(());
        };
        let bs = swa.block_size();
        if bs == 0 {
            return Ok(());
        }
        let current_blocks = swa
            .block_table_for(seq_id)
            .map_or(0, |table| table.num_blocks() as u32);
        target_total.div_ceil(bs).saturating_sub(current_blocks)
    };
    ensure_swa_headroom_for_blocks(coordinator, needed_blocks)
}
