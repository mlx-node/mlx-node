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

use crate::models::muse_glimmer::config::{LayerKind, MuseGlimmerConfig};
use crate::transformer::{
    AttentionKind, KVCacheDType, KVCacheGroup, KVCachePhysicalLayout, LayerKVCacheSpec,
    group_layer_kv_cache_specs, validate_layer_kv_cache_specs,
};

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

    // ONE layout for all 52 layers. This is loop-invariant precisely because the
    // geometry is uniform — see the module docs. Do not move it inside the loop
    // "for symmetry with gemma4": that would invite a per-kind override this
    // checkpoint does not have.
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
    let layout = KVCachePhysicalLayout::new(block_size, num_kv_heads, head_size, cache_dtype);
    if !layout.is_valid() {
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
            LayerKind::Full => LayerKVCacheSpec::full(layer_index, layout),
            LayerKind::Sliding => {
                LayerKVCacheSpec::sliding_window(layer_index, sliding_window, layout)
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

    let specs = compute_layer_kv_cache_specs(config, block_size, cache_dtype)?;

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
    let groups = group_layer_kv_cache_specs(&specs, max_model_len, max_chunk)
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
