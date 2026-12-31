//! Metal scheduled solo verify tree (`T <= 16`, +SAM prompt lookup, greedy AND
//! 4-child sampled Plackett-Luce tree) for `qwen4_exp`.
//!
//! Zero recurrent-state copies during verify:
//! - Layer-1 PLE: `ple_hash_ids_tree` + `ple_conv_stateless_tree`, rebuilt along
//!   `keep_nodes` on commit.
//! - 36× GDN: `qwen4::metal::gdn_verify_tree_deferred` folds prior accepted
//!   `prev_path_mask: u32` in registers and emits a lightweight tape; commit
//!   arms `MetalPendingGdn { path_mask }` with ZERO GPU work.
//! - 12× Paged QSA: depth-indexed RoPE + `qwen4::metal::paged_qsa_attention_tree_batch`
//!   with exact AR sparse top-k parity across newly completed tree blocks (GPU-lazy
//!   top-k merge + `HAS_PRE_TAIL_MASK` upper bits in `tree_ancestors`); commit compacts
//!   paged KV via `compact_kv_path_for` (`kv_mode = 2` BF16 / `kv_mode = 4` INT8) and
//!   rebuilds `index_blocks` / `index_tail` along `keep_nodes`.
//! - Final head: pure-greedy unmasked turns call `lm_head_greedy` directly
//!   without materializing `[T, 248320]` logits; 4-child sampled turns call
//!   `submit_sampled_tree_rows` (`mlx_dflash2_sampled_tree_rows`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use napi::{Error, Result};
use rand::SeedableRng;

use super::super::super::Inner;
use super::super::super::paged;
use super::super::*;
use super::tree_cuda::{env_flag_default, env_qwen4_tree_fixed_max_nodes};
use super::{
    DFlash2ContextCache, DFlash2Model, DRAFT_VERIFY_ROWS, DraftStepper, Verified,
    flush_draft_context, follow_history_lazy, push_bounded_taps, ring_rows,
};
use crate::array::{DType, MxArray};
use crate::engine::backend::DsparkTreeGreedyResult;
use crate::engine::dspark_turn::{ActiveTreeVerifyContext, active_tree_verify_context};
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
};
use crate::engine::penalties::mask_suppressed_token;
use crate::models::inkling2::sampled_tree::{
    SampledChainRates, SampledVerifyTree, build_sampled_verify_tree_with_budget_and_rates,
    finalize_sampled_tree_walk, finalize_sampled_tree_walk_deferred,
    plan_sampled_verify_tree_size_with_rates, precompute_sampled_chain_rates,
    sampled_tree_params_supported, submit_sampled_tree_rows,
};
use crate::models::qwen3_5::verify_tree::cuda::{
    TreeLookupQuery, TreeLookupSource, finalize_tree_greedy_walk, prepare_tree_lookup,
};
use crate::models::qwen3_5::verify_tree::{
    DraftLattice, MAX_TREE_NODES, TreeCostModel, TreeDeviceViews, VerifyTree, build_verify_tree,
    build_verify_tree_cost_aware,
};
use crate::sampling::{SamplingConfig, is_greedy_temperature};
use crate::transformer::paged_kv_cache_adapter::SeqId;

/// Push `arr` into `out` only if its underlying MLX handle has not been queued
/// yet (`seen`) AND it still has pending lazy work (`!arr.is_available()`).
#[inline]
fn push_unique_unevaluated<'a>(
    arr: &'a MxArray,
    out: &mut Vec<&'a MxArray>,
    seen: &mut std::collections::HashSet<usize>,
) {
    let ptr = arr.as_raw_ptr() as usize;
    if seen.insert(ptr) && !arr.is_available() {
        out.push(arr);
    }
}

/// Pure helper deciding whether direct-Metal `verify_tree_metal_pass` should
/// emit a mid-pass async flush after `layer_idx`.
///
/// - When PLE is disk-backed (`!ple_pinned`), returns `true` at Layer 0 to
///   overlap Layer 0 GPU compute with Layer 1 disk PLE `pread`.
/// - When PLE is host-pinned (`ple_pinned`), skips Layer 0 (zero disk PLE I/O).
/// - For mid-pass overlap with `L4..L{num_layers-1}` CPU Metal encoding:
///   - `num_layers >= 32`: flushes at full-attention QSA boundaries `3 | 15 | 27`
///     (splitting 40-layer Qwen4 into 4 overlapped GPU/CPU waves: `L0..3`,
///     `L4..15`, `L16..27`, `L28..39 + lm_head + sample`).
///   - `9..32`: flushes at `3` and `num_layers / 2`.
///   - `<= 8`: flushes at `3`.
#[inline]
pub const fn verify_tree_direct_metal_should_submit(
    layer_idx: usize,
    num_layers: usize,
    ple_pinned: bool,
) -> bool {
    if !ple_pinned && layer_idx == 0 {
        return true;
    }
    if num_layers >= 32 {
        matches!(layer_idx, 3 | 15 | 27)
    } else if num_layers > 8 {
        layer_idx == 3 || layer_idx == num_layers / 2
    } else {
        layer_idx == 3
    }
}

/// Direct-Metal solo verify-tree flush schedule: ALWAYS submits at Layer 0
/// (even when PLE is host-pinned or already warm in cache) so Metal starts
/// Layer 0 GPU compute in ~0.15 ms while CPU builds & encodes Layers 1..3,
/// eliminating the +0.75 ms pre-L0 GPU idle gap while preserving
/// [`verify_tree_direct_metal_should_submit`]'s exact mid-pass QSA waves.
#[inline]
const fn verify_tree_solo_metal_should_submit(layer_idx: usize, num_layers: usize) -> bool {
    verify_tree_direct_metal_should_submit(layer_idx, num_layers, false)
}

/// Zero-clone speculative tree ticket held across `try_verify_scheduled_solo_tree`
/// -> `commit_scheduled_solo_verify_tree` (or `abort_scheduled_solo_verify_tree`).
pub struct MetalTreeVerifyTicket {
    pub(super) base_history_len: usize,
    pub(super) tree_tokens: Vec<u32>,
    pub(super) hidden_x: MxArray,
    pub(super) ple_tapes: Vec<Option<PleVerifyTape>>,
    pub(super) gdn_tapes: Vec<Option<GdnVerifyTape>>,
    pub(super) qsa_tapes: Vec<Option<QsaVerifyTape>>,
    pub taps: Option<TappedRows>,
    pub(super) logits: MxArray,
    /// `true` iff this verify pass folded prior `metal_pending_gdn` into
    /// `caches[i].{recurrent,conv}` in-place (clearing the replay tape before
    /// GPU completion), so any post-verify eval/readback/sync/commit error
    /// must clear active GDN caches and quarantine the sequence.
    pub(super) gdn_in_place_mutated: bool,
    /// `true` once `ensure_mutated_tree_gpu_completed` has already verified
    /// GPU stream completion for this ticket (e.g. during
    /// `verify_metal_tree_*_exec` readback), so `commit_tree_metal_with_flush`
    /// does not submit a second redundant blocking Metal `synchronize()`.
    pub(super) gdn_gpu_completed: bool,
    /// `PagedKVCacheAdapter::gpu_sync_fault_epoch()` snapshot captured at the
    /// start of `verify_tree_metal_inner`, so an older sticky `gpu_sync_faulted`
    /// from an earlier unrelated pool resize does not quarantine this wave.
    pub(super) start_fault_epoch: u64,
    /// Wall time of the solo verify forward call: graph build through the final
    /// eval. Readback outside this pass is `verify_elapsed - verify_forward`.
    pub(super) verify_forward: Duration,
    /// Wall time inside the final eval call of the solo verify forward.
    /// `verify_forward - verify_eval` is graph build and other pre-eval host
    /// work. Zero on a no-consumer verify that only flushed the graph.
    pub(super) verify_eval: Duration,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_MUTATED_TREE_GPU_SYNC_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Test-only: return and reset the count of checked GPU stream synchronizations
/// executed by `ensure_mutated_tree_gpu_completed` on this thread.
#[cfg(any(test, feature = "test-hooks"))]
pub fn take_mutated_tree_gpu_sync_count() -> usize {
    TEST_MUTATED_TREE_GPU_SYNC_COUNT.with(|c| c.replace(0))
}

#[inline]
pub(super) fn bump_mutated_tree_gpu_sync_count() {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_MUTATED_TREE_GPU_SYNC_COUNT.with(|c| c.set(c.get() + 1));
}

impl MetalTreeVerifyTicket {
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn gdn_in_place_mutated(&self) -> bool {
        self.gdn_in_place_mutated
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn new_for_test(
        hidden_x: MxArray,
        logits: MxArray,
        ple_tapes: Vec<Option<PleVerifyTape>>,
        gdn_tapes: Vec<Option<GdnVerifyTape>>,
        qsa_tapes: Vec<Option<(Vec<MxArray>, MxArray)>>,
        taps: Option<TappedRows>,
    ) -> Self {
        Self {
            base_history_len: 0,
            tree_tokens: Vec::new(),
            hidden_x,
            ple_tapes,
            gdn_tapes,
            qsa_tapes: qsa_tapes
                .into_iter()
                .map(|opt| {
                    opt.map(|(pre_index_tail, ik_rows)| QsaVerifyTape {
                        pre_index_blocks: 0,
                        pre_index_tail,
                        ik_rows,
                        flat_fallback: None,
                    })
                })
                .collect(),
            taps,
            logits,
            gdn_in_place_mutated: false,
            gdn_gpu_completed: false,
            start_fault_epoch: 0,
            verify_forward: Duration::ZERO,
            verify_eval: Duration::ZERO,
        }
    }

    /// Append this ticket's unevaluated arrays into `out`, deduplicating by raw
    /// MLX handle pointer (`seen`) and skipping already-materialized handles.
    fn push_eval_arrays<'a>(
        &'a self,
        out: &mut Vec<&'a MxArray>,
        seen: &mut std::collections::HashSet<usize>,
    ) {
        push_unique_unevaluated(&self.hidden_x, out, seen);
        for tape in self.ple_tapes.iter().flatten() {
            if let Some(pre) = &tape.pre_conv {
                push_unique_unevaluated(pre, out, seen);
            }
            push_unique_unevaluated(&tape.conv_in, out, seen);
        }
        for tape in self.gdn_tapes.iter().flatten() {
            for arr in tape.arrays() {
                push_unique_unevaluated(arr, out, seen);
            }
        }
        for tape in self.qsa_tapes.iter().flatten() {
            for arr in &tape.pre_index_tail {
                push_unique_unevaluated(arr, out, seen);
            }
            push_unique_unevaluated(&tape.ik_rows, out, seen);
        }
        if let Some(taps) = &self.taps {
            for arr in &taps.hidden {
                push_unique_unevaluated(arr, out, seen);
            }
        }
    }
}

/// Build the deduplicated direct-Metal flush list for `verify_tree_metal_pass`,
/// skipping already-materialized cache/tape/plane handles while guaranteeing
/// `&out_arr` is placed unconditionally LAST for MLX LIFO co-scheduling.
fn collect_verify_tree_direct_flush_list<'a>(
    x: &'a MxArray,
    pool_writes: &'a [MxArray],
    caches: &'a [LayerCache],
    ticket: &'a MetalTreeVerifyTicket,
    planes: &'a [MxArray],
    out_arr: &'a MxArray,
) -> Vec<&'a MxArray> {
    let cap = 2 + pool_writes.len() + caches.len() * 8 + planes.len();
    let mut flush_list: Vec<&'a MxArray> = Vec::with_capacity(cap);
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::with_capacity(cap);
    // Reserve `&out_arr` up front so it cannot appear earlier and is always
    // appended unconditionally LAST.
    seen.insert(out_arr.as_raw_ptr() as usize);
    if seen.insert(x.as_raw_ptr() as usize) {
        flush_list.push(x);
    }
    for a in pool_writes {
        if seen.insert(a.as_raw_ptr() as usize) {
            flush_list.push(a);
        }
    }
    for a in caches.iter().flat_map(LayerCache::arrays) {
        push_unique_unevaluated(a, &mut flush_list, &mut seen);
    }
    ticket.push_eval_arrays(&mut flush_list, &mut seen);
    for p in planes {
        push_unique_unevaluated(p, &mut flush_list, &mut seen);
    }
    // Co-schedule `&out_arr` unconditionally LAST so `output_hc + lm_head`
    // (plus any fused consumer such as `submit_sampled_tree_rows` or
    // greedy argmax) execute in the same CB as layers + tapes + pool writes.
    flush_list.push(out_arr);
    flush_list
}

/// Build the deduplicated fallback eval list for `verify_tree_metal_pass`,
/// placing `&out_arr` and `&x` first and skipping already-materialized
/// cache/tape/plane handles.
fn collect_verify_tree_fallback_completed_list<'a>(
    out_arr: &'a MxArray,
    x: &'a MxArray,
    caches: &'a [LayerCache],
    ticket: &'a MetalTreeVerifyTicket,
    planes: &'a [MxArray],
) -> Vec<&'a MxArray> {
    let cap = 2 + caches.len() * 8 + planes.len();
    let mut completed: Vec<&'a MxArray> = Vec::with_capacity(cap);
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::with_capacity(cap);
    seen.insert(out_arr.as_raw_ptr() as usize);
    completed.push(out_arr);
    if seen.insert(x.as_raw_ptr() as usize) {
        completed.push(x);
    }
    for a in caches.iter().flat_map(LayerCache::arrays) {
        push_unique_unevaluated(a, &mut completed, &mut seen);
    }
    ticket.push_eval_arrays(&mut completed, &mut seen);
    for p in planes {
        push_unique_unevaluated(p, &mut completed, &mut seen);
    }
    completed
}

/// Build the deduplicated eval list for `propose_solo_tree_metal_fused`,
/// collapsing duplicate deferred-commit/pool-write handles without skipping
/// them via `is_available()` (preserving checked eval coverage), skipping
/// already-materialized draft context handles, and placing `[&cands, &scores]`
/// unconditionally LAST for MLX LIFO execution order.
fn collect_propose_fused_eval_list<'a>(
    pending_commit: &'a [MxArray],
    pool_writes: &'a [MxArray],
    ctx_arrays: &[&'a MxArray],
    cands: &'a MxArray,
    scores: &'a MxArray,
) -> Vec<&'a MxArray> {
    let cap = 2 + pending_commit.len() + pool_writes.len() + ctx_arrays.len();
    let mut eval_list: Vec<&'a MxArray> = Vec::with_capacity(cap);
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::with_capacity(cap);
    let cands_ptr = cands.as_raw_ptr() as usize;
    let scores_ptr = scores.as_raw_ptr() as usize;
    seen.insert(cands_ptr);
    seen.insert(scores_ptr);
    for a in pending_commit {
        if seen.insert(a.as_raw_ptr() as usize) {
            eval_list.push(a);
        }
    }
    for a in pool_writes {
        if seen.insert(a.as_raw_ptr() as usize) {
            eval_list.push(a);
        }
    }
    for &a in ctx_arrays {
        push_unique_unevaluated(a, &mut eval_list, &mut seen);
    }
    eval_list.push(cands);
    if scores_ptr != cands_ptr {
        eval_list.push(scores);
    }
    eval_list
}

/// Build the deduplicated fallback eval list for solo `MetalDecodeAhead`
/// commit when next-cycle `propose_tree_lattice_arrays_embedded` fails before
/// submission: deferred target commit writes + dirty paged KV pool writes
/// (preserved without `is_available()` skipping for fail-closed eval coverage)
/// followed by unevaluated draft context ring buffers.
fn collect_solo_commit_fallback_eval_list<'a>(
    pending_commit: &'a [MxArray],
    pool_writes: &'a [MxArray],
    ctx_arrays: &[&'a MxArray],
) -> Vec<&'a MxArray> {
    let cap = pending_commit.len() + pool_writes.len() + ctx_arrays.len();
    let mut eval_list: Vec<&'a MxArray> = Vec::with_capacity(cap);
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::with_capacity(cap);
    for a in pending_commit {
        if seen.insert(a.as_raw_ptr() as usize) {
            eval_list.push(a);
        }
    }
    for a in pool_writes {
        if seen.insert(a.as_raw_ptr() as usize) {
            eval_list.push(a);
        }
    }
    for &a in ctx_arrays {
        push_unique_unevaluated(a, &mut eval_list, &mut seen);
    }
    eval_list
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn collect_verify_tree_direct_flush_list_for_test<'a>(
    x: &'a MxArray,
    pool_writes: &'a [MxArray],
    caches: &'a [LayerCache],
    ticket: &'a MetalTreeVerifyTicket,
    planes: &'a [MxArray],
    out_arr: &'a MxArray,
) -> Vec<&'a MxArray> {
    collect_verify_tree_direct_flush_list(x, pool_writes, caches, ticket, planes, out_arr)
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn collect_verify_tree_fallback_completed_list_for_test<'a>(
    out_arr: &'a MxArray,
    x: &'a MxArray,
    caches: &'a [LayerCache],
    ticket: &'a MetalTreeVerifyTicket,
    planes: &'a [MxArray],
) -> Vec<&'a MxArray> {
    collect_verify_tree_fallback_completed_list(out_arr, x, caches, ticket, planes)
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn collect_propose_fused_eval_list_for_test<'a>(
    pending_commit: &'a [MxArray],
    pool_writes: &'a [MxArray],
    ctx_arrays: &[&'a MxArray],
    cands: &'a MxArray,
    scores: &'a MxArray,
) -> Vec<&'a MxArray> {
    collect_propose_fused_eval_list(pending_commit, pool_writes, ctx_arrays, cands, scores)
}

/// Open uncommitted scheduled solo verify-tree cycle stored on `DraftLane`.
pub struct OpenMetalSoloTree {
    pub(super) anchor_pos: usize,
    pub(super) tree_len: usize,
    pub(super) ticket: MetalTreeVerifyTicket,
    /// `true` when the preceding cycle's DecodeAhead proved
    /// `lane.context.token_history() == history[..anchor_pos]`.
    pub(super) context_history_verified: bool,
}

/// Speculative next-cycle 5-layer DFlash2 transition lattice + deferred target
/// tree commit kicked asynchronously in ONE merged Metal CB at the end of
/// `commit_scheduled_solo_verify_tree_metal_with_continue` so GPU execution
/// overlaps CPU detokenization, streaming emit, and scheduler planning.
pub struct MetalDecodeAhead {
    pub(super) anchor: u32,
    pub(super) committed: usize,
    pub(super) draft_slots: usize,
    pub(super) cands: MxArray,
    pub(super) scores: MxArray,
    /// `true` when `pending_tree_commit_flush` + dirty `pool_writes` were
    /// submitted asynchronously alongside `[cands, scores]` in the single
    /// merged CB and remain armed for checked GPU stream confirmation.
    pub(super) fused_pending_commit: bool,
    /// Cache-salt domain bound to `lookup_index` when this entry was committed.
    pub(super) cache_salt: u64,
    /// Exact `lookup_index.total_len()` immediately after commit appended
    /// `emitted_tokens` (`None` when lookup was disabled or empty).
    pub(super) lookup_synced_len: Option<usize>,
    /// Number of newly appended tokens to verify in O(1) at the tail of
    /// `req.token_history` before skipping full-history SAM `memcmp`.
    pub(super) lookup_tail_len: usize,
    /// `true` when commit inductively preserved `adapter.request_tokens() == history`.
    pub(super) frontier_verified: bool,
    /// `true` when eager append inductively preserved
    /// `lane.context.token_history() == history[..committed]`.
    pub(super) context_history_verified: bool,
    /// Host build + async-submit time of `propose_tree_lattice` paid inside
    /// `commit_scheduled_solo_verify_tree_metal_with_continue`, added to
    /// post-emit wait in `consume_solo_tree_metal_decode_ahead` so
    /// `WaveCostModel::observe_propose` observes the true effective propose
    /// overhead without distortion. Refunded back to `live.record_solo_tree_commit`
    /// on `Drop` if this entry is ever discarded unused.
    pub(super) build_elapsed: Duration,
    pub(super) live: Arc<super::super::super::live::Live>,
    pub(super) from_multi_lane: bool,
    pub(super) consumed: bool,
}

impl MetalDecodeAhead {
    pub(super) fn bytes_held(&self) -> u64 {
        (self.cands.nbytes() as u64).saturating_add(self.scores.nbytes() as u64)
    }
}

impl Drop for MetalDecodeAhead {
    fn drop(&mut self) {
        if !self.consumed && !self.build_elapsed.is_zero() {
            if self.from_multi_lane {
                self.live
                    .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            } else {
                self.live
                    .record_solo_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            }
        }
    }
}

/// Keeps `build_elapsed` conserved between `consume_solo_tree_metal_decode_ahead`
/// and `live.record_solo_tree` without holding GPU tensor handles alive; if the
/// cycle exits early before `record_solo_tree`, refunds `build_elapsed` back to
/// the originating commit counter (`record_solo_tree_commit` or
/// `record_multi_tree_commit`).
struct SoloDecodeAheadMetricsGuard {
    live: Arc<super::super::super::live::Live>,
    build_elapsed: Duration,
    from_multi_lane: bool,
    recorded: bool,
}

impl SoloDecodeAheadMetricsGuard {
    fn disarm(&mut self) {
        self.recorded = true;
    }
}

impl Drop for SoloDecodeAheadMetricsGuard {
    fn drop(&mut self) {
        if !self.recorded && !self.build_elapsed.is_zero() {
            if self.from_multi_lane {
                self.live
                    .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            } else {
                self.live
                    .record_solo_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            }
        }
    }
}

#[inline]
fn metal_tree_env_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        env_flag_default("MLX_QWEN4_TREE", true)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| env_flag_default("MLX_QWEN4_TREE", true))
    }
}

#[inline]
pub(super) fn metal_tree_lookup_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        env_flag_default("MLX_QWEN4_TREE_LOOKUP", true)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| env_flag_default("MLX_QWEN4_TREE_LOOKUP", true))
    }
}

#[inline]
pub(super) fn metal_tree_fixed_max_nodes() -> Option<usize> {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        env_qwen4_tree_fixed_max_nodes()
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *CACHED.get_or_init(env_qwen4_tree_fixed_max_nodes)
    }
}

/// Thread-local cache of constant small `Int32` tensors (`row_to_lane`,
/// all-dense/all-sparse `dense_mode`, dummy `selected_blocks`, placeholder
/// `depths_i32`) eliminating per-cycle CPU->GPU uploads on Metal.
struct MetalTreeConstCache {
    zeros_1d: [Option<MxArray>; MAX_TREE_NODES + 1],
    ones_1d: [Option<MxArray>; MAX_TREE_NODES + 1],
    zeros_col: [Option<MxArray>; MAX_TREE_NODES + 1],
    dummy_depths_i32: Option<MxArray>,
}

impl MetalTreeConstCache {
    const fn new() -> Self {
        Self {
            zeros_1d: [const { None }; MAX_TREE_NODES + 1],
            ones_1d: [const { None }; MAX_TREE_NODES + 1],
            zeros_col: [const { None }; MAX_TREE_NODES + 1],
            dummy_depths_i32: None,
        }
    }
}

thread_local! {
    static METAL_TREE_CONST_CACHE: std::cell::RefCell<MetalTreeConstCache> =
        const { std::cell::RefCell::new(MetalTreeConstCache::new()) };
}

fn cached_zeros_1d(t: usize) -> Result<MxArray> {
    METAL_TREE_CONST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(arr) = &cache.zeros_1d[t] {
            return Ok(arr.clone());
        }
        let zeros = [0i32; MAX_TREE_NODES];
        let arr = MxArray::from_int32(&zeros[..t], &[t as i64])?;
        cache.zeros_1d[t] = Some(arr.clone());
        Ok(arr)
    })
}

fn cached_ones_1d(t: usize) -> Result<MxArray> {
    METAL_TREE_CONST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(arr) = &cache.ones_1d[t] {
            return Ok(arr.clone());
        }
        let ones = [1i32; MAX_TREE_NODES];
        let arr = MxArray::from_int32(&ones[..t], &[t as i64])?;
        cache.ones_1d[t] = Some(arr.clone());
        Ok(arr)
    })
}

fn cached_zeros_col(t: usize) -> Result<MxArray> {
    METAL_TREE_CONST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(arr) = &cache.zeros_col[t] {
            return Ok(arr.clone());
        }
        let zeros = [0i32; MAX_TREE_NODES];
        let arr = MxArray::from_int32(&zeros[..t], &[t as i64, 1])?;
        cache.zeros_col[t] = Some(arr.clone());
        Ok(arr)
    })
}

fn cached_dummy_depths() -> Result<MxArray> {
    METAL_TREE_CONST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(arr) = &cache.dummy_depths_i32 {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_int32(&[0i32], &[1])?;
        cache.dummy_depths_i32 = Some(arr.clone());
        Ok(arr)
    })
}

/// Build [`TreeDeviceViews`] for Metal skipping the unused `depths_i32` upload
/// (Metal uses `tree_positions_i32` directly and never reads `views.depths_i32`).
fn metal_tree_device_views(tree: &VerifyTree) -> Result<TreeDeviceViews> {
    let t = tree.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(Error::from_reason(format!(
            "VerifyTree length {t} outside 1..={MAX_TREE_NODES}"
        )));
    }
    let t_i64 = t as i64;
    let depths_i32 = cached_dummy_depths()?;
    let mask_u32 = MxArray::from_uint32(&tree.ancestors_mask, &[t_i64])?;
    let parent_i32 = MxArray::from_int32(&tree.parent, &[t_i64])?;
    let mut flat_taps = [0i32; MAX_TREE_NODES * 4];
    for (i, taps) in tree.conv_taps.iter().enumerate() {
        flat_taps[i * 4..(i + 1) * 4].copy_from_slice(taps);
    }
    let conv_taps_i32 = MxArray::from_int32(&flat_taps[..t * 4], &[t_i64, 4])?;
    Ok(TreeDeviceViews {
        depths_i32,
        mask_u32,
        parent_i32,
        conv_taps_i32,
        tree_len: t,
    })
}

/// Layer-invariant GDN device arrays hoisted once per verify-tree wave outside
/// the 40-layer loop (eliminating 30× `prev_mask_arr` uploads and up to 150×
/// zero-buffer allocations on the first wave after prefill).
struct HoistedGdnTreeState {
    shared_prev_mask: Option<(u32, MxArray)>,
    zero_mask_arr: Option<MxArray>,
    zero_prev_buffers: Option<(MxArray, MxArray, MxArray, MxArray, MxArray)>,
    zero_state: Option<MxArray>,
    zero_conv: Option<MxArray>,
}

impl HoistedGdnTreeState {
    fn new(metal_pending_gdn: &[Option<MetalPendingGdn>]) -> Result<Self> {
        let shared_prev_mask = if let Some(mask) = metal_pending_gdn
            .iter()
            .flatten()
            .map(|p| p.path_mask)
            .find(|&m| m != 0)
        {
            Some((mask, MxArray::from_uint32(&[mask], &[1])?))
        } else {
            None
        };
        Ok(Self {
            shared_prev_mask,
            zero_mask_arr: None,
            zero_prev_buffers: None,
            zero_state: None,
            zero_conv: None,
        })
    }

    fn zero_mask(&mut self) -> Result<MxArray> {
        if let Some(arr) = &self.zero_mask_arr {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_uint32(&[0u32], &[1])?;
        self.zero_mask_arr = Some(arr.clone());
        Ok(arr)
    }

    fn zero_prev(
        &mut self,
        width: i64,
        kh: i64,
        kd: i64,
        nh: i64,
        vd: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
        if let Some((qkv, k, v, g, beta)) = &self.zero_prev_buffers {
            return Ok((qkv.clone(), k.clone(), v.clone(), g.clone(), beta.clone()));
        }
        let bufs = (
            MxArray::zeros(&[1, width], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, kh, kd], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, nh, vd], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, nh], Some(DType::Float32))?,
            MxArray::zeros(&[1, nh], Some(DType::Float32))?,
        );
        self.zero_prev_buffers = Some((
            bufs.0.clone(),
            bufs.1.clone(),
            bufs.2.clone(),
            bufs.3.clone(),
            bufs.4.clone(),
        ));
        Ok(bufs)
    }

    fn zero_state(&mut self, nh: i64, vd: i64, kd: i64) -> Result<MxArray> {
        if let Some(arr) = &self.zero_state {
            return Ok(arr.clone());
        }
        let arr = MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?;
        self.zero_state = Some(arr.clone());
        Ok(arr)
    }

    fn zero_conv(&mut self, hist_len: i64, width: i64) -> Result<MxArray> {
        if let Some(arr) = &self.zero_conv {
            return Ok(arr.clone());
        }
        let arr = MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?;
        self.zero_conv = Some(arr.clone());
        Ok(arr)
    }
}

/// Lazily populated Regime 3 fallback arrays (never allocated on the fused Metal hot path).
struct HoistedRegime3FallbackArrays {
    valid_new_bool: MxArray,
    neg_one_f32: MxArray,
    bmasks_per_e: Vec<MxArray>,
    sel_old_small: Option<MxArray>,
    pad_neg_one_small: Option<MxArray>,
    ids_small: Option<MxArray>,
}

/// Layer-invariant Regime 3 metadata hoisted once per verify-tree wave across all QSA layers.
struct HoistedRegime3Meta {
    k_new: usize,
    block_positions: Vec<[i64; 3]>,
    block_start_pos_i32: Option<MxArray>,
    block_base_pos: i32,
    gather_idx_arr: MxArray,
    row_new_uid_arr: MxArray,
    row_new_valid_i32_arr: MxArray,
    init_anc_arr: MxArray,
    bmasks_flat_arr: MxArray,
    bmasks_per_e_vals: Vec<Vec<u32>>,
    fallback_cache: Option<HoistedRegime3FallbackArrays>,
}

impl HoistedRegime3Meta {
    fn fallback_arrays(
        &mut self,
        t: usize,
        topk: usize,
        pre_index_blocks: usize,
    ) -> Result<&HoistedRegime3FallbackArrays> {
        if self.fallback_cache.is_none() {
            let zero_i32 = MxArray::from_int32(&[0], &[1])?;
            let valid_new_bool = self.row_new_valid_i32_arr.not_equal(&zero_i32)?;
            let neg_one_f32 = MxArray::from_float32(&[-1.0], &[1])?;
            let bmasks_per_e: Vec<MxArray> = self
                .bmasks_per_e_vals
                .iter()
                .map(|m| MxArray::from_uint32(m, &[t as i64]))
                .collect::<Result<Vec<_>>>()?;
            let (sel_old_small, pad_neg_one_small, ids_small) = if pre_index_blocks <= topk {
                let mut sel_row = Vec::with_capacity(topk);
                for b in 0..pre_index_blocks {
                    sel_row.push(b as i32);
                }
                sel_row.resize(topk, -1i32);
                let sel_old = MxArray::tile(
                    &MxArray::from_int32(&sel_row, &[1, topk as i64])?,
                    &[t as i32, 1],
                )?;
                let pad = if pre_index_blocks < topk {
                    Some(MxArray::full(
                        &[t as i64, (topk - pre_index_blocks) as i64],
                        napi::Either::A(-1.0),
                        Some(DType::Float32),
                    )?)
                } else {
                    None
                };
                let ids = if pre_index_blocks > 0 {
                    let v: Vec<i32> = (0..pre_index_blocks as i32).collect();
                    Some(MxArray::from_int32(&v, &[1, pre_index_blocks as i64])?)
                } else {
                    None
                };
                (Some(sel_old), pad, ids)
            } else {
                (None, None, None)
            };
            self.fallback_cache = Some(HoistedRegime3FallbackArrays {
                valid_new_bool,
                neg_one_f32,
                bmasks_per_e,
                sel_old_small,
                pad_neg_one_small,
                ids_small,
            });
        }
        self.fallback_cache.as_ref().ok_or_else(|| {
            Error::from_reason("Qwen4 tree QSA failed to populate Regime 3 fallback cache")
        })
    }
}

/// Layer-invariant QSA tree indexer metadata hoisted once per verify-tree wave
/// outside the 40-layer loop.
struct HoistedQsaTreeState {
    ratio: usize,
    topk: usize,
    any_sparse: bool,
    dense_mode_arr: MxArray,
    dummy_selected_blocks: Option<MxArray>,
    pre_nb_arr: Option<MxArray>,
    regime3: Option<HoistedRegime3Meta>,
}

impl HoistedQsaTreeState {
    fn build(c: &Config, base: usize, rope_delta: i64, tree: &VerifyTree) -> Result<Self> {
        let ratio = c.indexer_compress_ratio;
        if ratio == 0 || ratio > 16 || c.indexer_budget < ratio {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal tree QSA unsupported indexer config: ratio={ratio} budget={}",
                c.indexer_budget
            )));
        }
        let topk = c.indexer_budget / ratio;
        let t = tree.len();
        let pre_index_blocks = base / ratio;
        let tail_len = base % ratio;

        let mut nb_per_row = Vec::with_capacity(t);
        let mut dense_mode_vals = Vec::with_capacity(t);
        let mut any_sparse = false;
        let mut all_sparse = true;
        let mut max_extra_sparse = 0usize;
        for &depth_i32 in &tree.depth {
            let depth = usize::try_from(depth_i32).map_err(|_| {
                Error::from_reason(format!("Qwen4 Metal tree invalid depth {depth_i32}"))
            })?;
            let nb = (base + depth + 1) / ratio;
            nb_per_row.push(nb);
            if nb > topk {
                any_sparse = true;
                dense_mode_vals.push(0i32);
                max_extra_sparse = max_extra_sparse.max(nb - pre_index_blocks);
            } else {
                all_sparse = false;
                dense_mode_vals.push(1i32);
            }
        }

        if !any_sparse {
            return Ok(Self {
                ratio,
                topk,
                any_sparse: false,
                dense_mode_arr: cached_ones_1d(t)?,
                dummy_selected_blocks: Some(cached_zeros_col(t)?),
                pre_nb_arr: None,
                regime3: None,
            });
        }
        let dense_mode_arr = if all_sparse {
            cached_zeros_1d(t)?
        } else {
            MxArray::from_int32(&dense_mode_vals, &[t as i64])?
        };

        let pre_nb_arr = MxArray::from_int32(&vec![pre_index_blocks as i32; t], &[t as i64])?;
        let regime3 = if max_extra_sparse == 0 {
            None
        } else {
            struct NewTreeBlock {
                sources: Vec<i32>,
                start_pos: usize,
            }
            let max_extra = max_extra_sparse;
            let mut unique_blocks: Vec<NewTreeBlock> = Vec::new();
            let mut row_new_uid = vec![0i32; t * max_extra];
            let mut row_new_valid = vec![0i32; t * max_extra];
            let mut bmasks_per_e_vals: Vec<Vec<u32>> = vec![vec![0u32; t]; max_extra];
            let mut bmasks_row_major = vec![0u32; t * max_extra];
            let pre_tail_bits: u32 = if tail_len == 0 {
                0
            } else {
                ((1u32 << tail_len) - 1) << 16
            };
            let mut init_anc_vals = Vec::with_capacity(t);

            for j in 0..t {
                if nb_per_row[j] <= topk {
                    init_anc_vals.push(tree.ancestors_mask[j]);
                    continue;
                }
                init_anc_vals.push(0x8000_0000u32 | pre_tail_bits | tree.ancestors_mask[j]);
                let extra_j = nb_per_row[j] - pre_index_blocks;
                if extra_j == 0 {
                    continue;
                }
                let depth_j = tree.depth[j] as usize;
                let mut path_j = Vec::with_capacity(depth_j + 1);
                let mut cur = j as i32;
                while cur >= 0 {
                    path_j.push(cur as usize);
                    cur = tree.parent[cur as usize];
                }
                path_j.reverse();
                if path_j.len() != depth_j + 1 {
                    return Err(Error::from_reason(format!(
                        "Qwen4 Metal tree path len {} != depth+1 {}",
                        path_j.len(),
                        depth_j + 1
                    )));
                }
                for e in 0..extra_j {
                    let mut sources = Vec::with_capacity(ratio);
                    let mut bmask = 0u32;
                    for u in (e * ratio)..((e + 1) * ratio) {
                        if u < tail_len {
                            sources.push(u as i32);
                            bmask |= 1u32 << (16 + u);
                        } else {
                            let node = path_j[u - tail_len];
                            sources.push((tail_len + node) as i32);
                            bmask |= 1u32 << node;
                        }
                    }
                    let start_pos = (pre_index_blocks + e) * ratio;
                    let uid = if let Some(pos) = unique_blocks
                        .iter()
                        .position(|b| b.start_pos == start_pos && b.sources == sources)
                    {
                        pos
                    } else {
                        let id_new = unique_blocks.len();
                        unique_blocks.push(NewTreeBlock { sources, start_pos });
                        id_new
                    };
                    row_new_uid[j * max_extra + e] = uid as i32;
                    row_new_valid[j * max_extra + e] = 1i32;
                    bmasks_per_e_vals[e][j] = bmask;
                    bmasks_row_major[j * max_extra + e] = bmask;
                }
            }

            let k_new = unique_blocks.len();
            let mut gather_idx = Vec::with_capacity(k_new * ratio);
            let mut block_positions = Vec::with_capacity(k_new);
            let mut pos_1d = Vec::with_capacity(k_new);
            for blk in &unique_blocks {
                gather_idx.extend_from_slice(&blk.sources);
                let rope_pos = i64::try_from(blk.start_pos)
                    .ok()
                    .and_then(|p| p.checked_add(rope_delta))
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 Metal tree Regime 3 block rope_pos overflow: start_pos={} rope_delta={rope_delta}",
                            blk.start_pos
                        ))
                    })?;
                block_positions.push([rope_pos; 3]);
                pos_1d.push(i32::try_from(rope_pos).map_err(|_| {
                    Error::from_reason(format!(
                        "Qwen4 Metal tree Regime 3 block start_pos overflow: start_pos={} rope_delta={rope_delta}",
                        blk.start_pos
                    ))
                })?);
            }
            let (block_start_pos_i32, block_base_pos) = if c.rope_dims() > 0 && k_new > 0 {
                let p0 = pos_1d[0];
                let stride = i32::try_from(ratio).ok();
                let contiguous = stride.is_some_and(|st| {
                    pos_1d.iter().enumerate().all(|(b, &p)| {
                        i32::try_from(b)
                            .ok()
                            .and_then(|bi| bi.checked_mul(st))
                            .and_then(|off| p0.checked_add(off))
                            == Some(p)
                    })
                });
                if contiguous {
                    (None, p0)
                } else {
                    (Some(MxArray::from_int32(&pos_1d, &[k_new as i64])?), 0)
                }
            } else {
                (None, 0)
            };

            Some(HoistedRegime3Meta {
                k_new,
                block_positions,
                block_start_pos_i32,
                block_base_pos,
                gather_idx_arr: MxArray::from_int32(&gather_idx, &[(k_new * ratio) as i64])?,
                row_new_uid_arr: MxArray::from_int32(&row_new_uid, &[t as i64, max_extra as i64])?,
                row_new_valid_i32_arr: MxArray::from_int32(
                    &row_new_valid,
                    &[t as i64, max_extra as i64],
                )?,
                init_anc_arr: MxArray::from_uint32(&init_anc_vals, &[t as i64])?,
                bmasks_flat_arr: MxArray::from_uint32(
                    &bmasks_row_major,
                    &[t as i64, max_extra as i64],
                )?,
                bmasks_per_e_vals,
                fallback_cache: None,
            })
        };

        Ok(Self {
            ratio,
            topk,
            any_sparse: true,
            dense_mode_arr,
            dummy_selected_blocks: None,
            pre_nb_arr: Some(pre_nb_arr),
            regime3,
        })
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_FAIL_SOLO_TREE_PROPOSE: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct SoloTreeProposeFailGuard(Option<&'static str>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for SoloTreeProposeFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_SOLO_TREE_PROPOSE.with(|cell| cell.set(self.0));
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_solo_tree_propose_once(reason: &'static str) -> SoloTreeProposeFailGuard {
    let prev = TEST_FAIL_SOLO_TREE_PROPOSE.with(|cell| cell.replace(Some(reason)));
    SoloTreeProposeFailGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn check_fail_solo_tree_propose() -> Result<()> {
    if let Some(reason) = TEST_FAIL_SOLO_TREE_PROPOSE.with(|cell| cell.take()) {
        return Err(Error::from_reason(reason));
    }
    Ok(())
}

impl Decoder {
    /// Whether this decoder can run the AOT Metal paged verify-tree kernels.
    pub fn metal_tree_capable(&mut self) -> bool {
        self.weights.poll_direct_fills();
        let c = &self.config;
        let ple_ok = c.ple_layer_ids.is_empty()
            || (c.ple_conv_kernel_size == 4 && c.ngram_size == 3 && c.hc_count == 4);
        let static_ok = self.paged.is_some()
            && crate::accelerator::host_has_metal()
            && crate::engine::persistence::compiled_forward_backend_available()
            && self.weights.plan.direct
            && !self.weights.direct_fill_pending()
            && self.yarn.is_none()
            && c.activation_bf16
            && self.weights.embedding_is_bf16()
            && c.gdn_metal_heads_supported()
            && c.linear_conv_kernel_dim == 4
            && matches!(c.head_dim, 128 | 256)
            && c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
            && c.indexer_compress_ratio > 0
            && c.indexer_compress_ratio <= 16
            && c.indexer_budget >= c.indexer_compress_ratio
            && c.output_gate_type == "sigmoid"
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && ple_ok
            && metal_tree_env_enabled();
        if !static_ok {
            return false;
        }
        // `gdn_verify_tree_deferred` requires BF16 conv history and F32
        // recurrent state. Check live cached GDN state dtypes before returning
        // the cached immutable weight-dtype result because `self.caches` is
        // mutable per turn.
        for (i, cache) in self.caches.iter().enumerate() {
            if !self.config.linear(i) {
                continue;
            }
            let conv_ok = cache
                .conv
                .as_ref()
                .is_none_or(|a| a.dtype().is_ok_and(|dt| dt == DType::BFloat16));
            let recurrent_ok = cache
                .recurrent
                .as_ref()
                .is_none_or(|a| a.dtype().is_ok_and(|dt| dt == DType::Float32));
            if !conv_ok || !recurrent_ok {
                return false;
            }
        }
        // `gdn_verify_tree_deferred` requires F32 GDN norm & conv1d weights
        // (matching `qsa_batch.rs::gdn_verify_lanes_layer`). Reject up front so
        // non-F32 checkpoints route cleanly to linear verification instead of
        // declining mid-tree. Cache this immutable weight-dtype check once.
        if let Some(all_f32) = self.metal_gdn_weights_f32 {
            return all_f32;
        }
        let layers = self.config.num_hidden_layers;
        let mut all_f32 = true;
        for i in 0..layers {
            if !self.config.linear(i) {
                continue;
            }
            let norm_f32 = self
                .gdn_norm_weight(i)
                .and_then(|w| w.dtype())
                .is_ok_and(|dt| dt == DType::Float32);
            let conv_f32 = self
                .gdn_conv1d_weight(i)
                .and_then(|w| w.dtype())
                .is_ok_and(|dt| dt == DType::Float32);
            if !norm_f32 || !conv_f32 {
                all_f32 = false;
                break;
            }
        }
        self.metal_gdn_weights_f32 = Some(all_f32);
        all_f32
    }

    #[inline]
    fn metal_pending_gdn_count(&self) -> usize {
        self.metal_pending_gdn
            .iter()
            .filter(|s| s.is_some())
            .count()
    }

    /// Execute one single-sequence Metal verify-tree forward pass (`T in 1..=16`)
    /// without mutating `caches[i]`, `metal_pending_gdn[i]`, `history`, or
    /// `last_chunk_hidden`. Only `adapter.record_tokens` + KV pool writes occur;
    /// on any error, `record_tokens` is rolled back cleanly.
    pub fn verify_tree_metal(
        &mut self,
        seq: SeqId,
        tree: &VerifyTree,
        views: &TreeDeviceViews,
        greedy_argmax: bool,
        capture_taps: bool,
    ) -> Result<(MxArray, MetalTreeVerifyTicket)> {
        self.verify_tree_metal_inner(
            seq,
            tree,
            views,
            greedy_argmax,
            capture_taps,
            None::<(fn(&MxArray) -> Result<MxArray>, &'static str)>,
        )
    }

    /// Internal Metal verify-tree entry with optional lazy logits `consumer`
    /// (`(build, eval_ctx)`). When `consumer` is `Some`, `build(&logits)` runs
    /// before flushing, `logits` is dropped so MLX frees `[T, 248320]` BF16
    /// inside CB #4, and `out_arr` is co-scheduled LAST in ONE synchronous
    /// `eval_arrays_with_context(..., eval_ctx)` (eliminating CB #5).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_tree_metal_inner<F>(
        &mut self,
        seq: SeqId,
        tree: &VerifyTree,
        views: &TreeDeviceViews,
        greedy_argmax: bool,
        capture_taps: bool,
        consumer: Option<(F, &'static str)>,
    ) -> Result<(MxArray, MetalTreeVerifyTicket)>
    where
        F: FnOnce(&MxArray) -> Result<MxArray>,
    {
        self.verify_tree_metal_inner_with_ple(
            seq,
            tree,
            views,
            greedy_argmax,
            capture_taps,
            consumer,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_tree_metal_inner_with_ple<F>(
        &mut self,
        seq: SeqId,
        tree: &VerifyTree,
        views: &TreeDeviceViews,
        greedy_argmax: bool,
        capture_taps: bool,
        consumer: Option<(F, &'static str)>,
        prestarted_ple: Option<ple::PendingPleBatch>,
        frontier_verified: bool,
    ) -> Result<(MxArray, MetalTreeVerifyTicket)>
    where
        F: FnOnce(&MxArray) -> Result<MxArray>,
    {
        let t = tree.len();
        if t == 0 || t > MAX_TREE_NODES {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal verify tree width {t} outside 1..={MAX_TREE_NODES}"
            )));
        }
        if !self.positions.is_empty() || self.yarn.is_some() {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree does not support active 3D MRoPE positions or YaRN",
            ));
        }
        let base = self.history.len();
        if base + t > self.context_window {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree tokens exceed context window",
            ));
        }
        if tree
            .tokens
            .iter()
            .any(|&tok| tok as usize >= self.config.vocab_size)
        {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree tokens exceed vocabulary",
            ));
        }
        self.check_tree_commit_failed(seq)?;
        self.eval_and_quarantine_pending_tree_commit(seq, "qwen4::decoder::verify_tree_entry")?;
        self.settle_cuda_pending_gdn()?;
        self.rotary_tables.get_mut().clear();
        let started = Instant::now();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let prev_pass = std::mem::replace(&mut self.decode_pass, true);
        let mut recorded = false;
        let init_pending_cnt = self.metal_pending_gdn_count();
        let start_fault_epoch = self.paged.as_ref().map_or(
            0,
            crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::gpu_sync_fault_epoch,
        );
        let forward_started = Instant::now();
        let result = (|| -> Result<(MxArray, MetalTreeVerifyTicket)> {
            // Start offloaded async PLE BEFORE headroom checks, KV record_tokens,
            // and embedding lookup so `PlePool` workers get maximum head start.
            let pending_ple = match prestarted_ple {
                Some(pending) => Some(pending),
                None => self.begin_async_ple_tree(&tree.tokens, &tree.parent)?,
            };
            self.check_verify_forward_headroom()?;
            self.paged_chunk_start = base;
            {
                let adapter = self.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 Metal verify tree has no paged cache")
                })?;
                adapter.activate_request(seq).map_err(Error::from_reason)?;
                let req_tokens = adapter.request_tokens();
                let frontier_ok = if frontier_verified {
                    let n = self.history.len();
                    let tail = n.min(8);
                    req_tokens.len() == n && req_tokens[n - tail..] == self.history[n - tail..]
                } else {
                    req_tokens == self.history.as_slice()
                };
                if !frontier_ok {
                    return Err(Error::from_reason(
                        "Qwen4 Metal verify tree frontier mismatch",
                    ));
                }
                adapter
                    .record_tokens(&tree.tokens)
                    .map_err(Error::from_reason)?;
                recorded = true;
            }
            self.verify_tree_metal_pass(
                seq,
                base,
                tree,
                views,
                greedy_argmax,
                capture_taps,
                consumer,
                pending_ple,
            )
        })();
        self.decode_pass = prev_pass;
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.index_planes = None;
        self.rotary_tables.get_mut().clear();
        match result {
            Ok((out_arr, mut ticket)) => {
                ticket.verify_forward = forward_started.elapsed();
                ticket.gdn_in_place_mutated = self.metal_pending_gdn_count() < init_pending_cnt;
                ticket.start_fault_epoch = start_fault_epoch;
                self.observe_pass(t, started.elapsed());
                Ok((out_arr, ticket))
            }
            Err(err) => {
                if self.metal_pending_gdn_count() < init_pending_cnt {
                    // This failed tree verify wave mutated GDN state in-place
                    // (clearing its replay tape before the wave completed). Drop
                    // all GDN cache handles and quarantine `seq` BEFORE
                    // synchronizing and rolling back paged KV writes so `seq`
                    // cannot retry against partially mutated state.
                    self.clear_active_gdn_caches();
                    self.mark_tree_commit_failed(
                        seq,
                        format!(
                            "verify_tree_metal failed after in-place GDN mutation: {}",
                            err.reason
                        ),
                    );
                }
                crate::array::synchronize();
                if let Some(adapter) = &mut self.paged {
                    adapter.discard_pending_pool_writes();
                    if recorded && adapter.activate_request(seq).is_ok() {
                        let _ = adapter.rollback_last_tokens(t as u32);
                    }
                }
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_tree_metal_pass<F>(
        &mut self,
        seq: SeqId,
        base: usize,
        tree: &VerifyTree,
        views: &TreeDeviceViews,
        greedy_argmax: bool,
        capture_taps: bool,
        consumer: Option<(F, &'static str)>,
        mut pending_ple: Option<ple::PendingPleBatch>,
    ) -> Result<(MxArray, MetalTreeVerifyTicket)>
    where
        F: FnOnce(&MxArray) -> Result<MxArray>,
    {
        let layers = self.config.num_hidden_layers;
        let hidden_size = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let t = tree.len();

        // Prefetch token embeddings only; offloaded async PLE was already
        // started before `record_tokens` (and pinned PLE defers to Layer 1 so
        // Layer 0 submits to GPU immediately).
        let emb_key = self.embed_key();
        let rows: Vec<usize> = tree.tokens.iter().map(|&tok| tok as usize).collect();
        if !self.weights.skips_row_prefetch(&emb_key) {
            self.weights.prefetch_table_rows(&emb_key, &rows)?;
        }
        if pending_ple.is_none() {
            self.prefetch_tree_ple_rows(&tree.tokens, &tree.parent)?;
        }

        let emb = self.weights.lookup_rows(&emb_key, &rows)?.reshape(&[
            1,
            t as i64,
            hidden_size as i64,
        ])?;
        let mut x = MxArray::tile(&emb, &[1, 1, hc_count as i32])?;
        let dtype = x.dtype()?;

        let (tap_layers, tap_mode): (Vec<usize>, hidden_taps::TapMode) = if capture_taps {
            (
                self.hidden_tap_layers()
                    .map(<[usize]>::to_vec)
                    .unwrap_or_default(),
                self.hidden_tap_mode()
                    .unwrap_or(hidden_taps::TapMode::StreamMean),
            )
        } else {
            (Vec::new(), hidden_taps::TapMode::StreamMean)
        };
        let mut tap_buffers: Vec<Option<MxArray>> = vec![None; tap_layers.len()];

        // Defer ALL tree-invariant QSA metadata (page tables, slot mapping,
        // RoPE positions, query_ends, anchors, and `HoistedQsaTreeState`) until
        // the FIRST `!self.config.linear(i)` layer (Layer 3 on Qwen4-35B-A3B),
        // AFTER Layer 0 has already submitted to GPU!
        struct DeferredSoloQsaMeta {
            page_size: usize,
            block_tables: MxArray,
            tree_slot_mapping: MxArray,
            tree_positions: [[i64; 3]; MAX_TREE_NODES],
            tree_positions_i32: MxArray,
            row_to_lane: MxArray,
            query_ends: MxArray,
            tree_anchors: MxArray,
            max_active_tokens: usize,
            hoisted: HoistedQsaTreeState,
        }

        let mut gdn_hoisted = HoistedGdnTreeState::new(&self.metal_pending_gdn)?;
        let mut deferred_qsa: Option<DeferredSoloQsaMeta> = None;

        let mut ple_tapes: Vec<Option<PleVerifyTape>> = (0..layers).map(|_| None).collect();
        let mut gdn_tapes: Vec<Option<GdnVerifyTape>> = (0..layers).map(|_| None).collect();
        let mut qsa_tapes: Vec<Option<QsaVerifyTape>> = (0..layers).map(|_| None).collect();

        let direct_metal = self.weights.direct_identity_ready(layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let mut next_normed: Option<MxArray> = None;

        for i in 0..layers {
            let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
            let layer_x = if has_ple {
                let width = x.shape_at(2)?;
                let ple_emb = {
                    let ple_started = Instant::now();
                    let ple_emb = match self.finish_async_ple(&mut pending_ple, i, dtype)? {
                        Some(emb) => emb,
                        None => self.ple_embeddings_tree(&tree.tokens, &tree.parent, i, dtype)?,
                    };
                    self.weights.live.record_tree_ple(ple_started.elapsed());
                    ple_emb
                };
                let (key, value) = self.ple_projections(&ple_emb, i)?;
                let pre_conv = self.caches[i].ple_conv.clone();
                let (out, conv_in_2d) = if let Some((fused_out, fused_conv_in)) = self
                    .ple_mix_tree_metal(&x, &key, &value, i, pre_conv.as_ref(), &views.parent_i32)?
                {
                    (fused_out, fused_conv_in)
                } else {
                    let (gated_value, conv_in) = self.ple_pre_conv(&x, &key, &value, i)?;
                    let convolved =
                        self.ple_conv_stateless_tree(&conv_in, pre_conv.as_ref(), &tree.parent, i)?;
                    let out = x.add(&gated_value.add(&convolved)?)?;
                    (out, conv_in.reshape(&[t as i64, width])?)
                };
                ple_tapes[i] = Some(PleVerifyTape {
                    pre_conv,
                    conv_in: conv_in_2d,
                });
                out
            } else {
                x.clone()
            };

            let (mixed, gate) = self.hyper_rows_attn(
                &layer_x,
                i,
                if has_ple { None } else { next_normed.as_ref() },
            )?;
            if !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::NextAttnMix
                && i > 0
                && let Some(slot) = tap_layers.iter().position(|&l| l + 1 == i)
            {
                tap_buffers[slot] = Some(hidden_taps::to_bf16(&mixed)?);
            }

            let branch = if self.config.linear(i) {
                let projections = self.gdn_projections_for_layer(&mixed, i)?;
                let (out, tape) =
                    self.gdn_verify_tree_metal_layer(&projections, views, &mut gdn_hoisted, i)?;
                gdn_tapes[i] = Some(tape);
                self.gdn_out_proj_rows(&out, i)?
            } else {
                let qsa_meta = match deferred_qsa.as_mut() {
                    Some(meta) => meta,
                    None => {
                        let (page_size, block_tables, tree_slot_mapping) = {
                            let adapter = self.paged.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 Metal verify tree has no paged cache")
                            })?;
                            let page_size = adapter.block_size() as usize;
                            let table = adapter.block_table_for(seq).ok_or_else(|| {
                                Error::from_reason("Qwen4 Metal verify tree missing block table")
                            })?;
                            let bt = self.gather_block_cache.borrow_mut().get_or_build_row(
                                table,
                                page_size,
                                base + t,
                            )?;
                            let mut slots = [0i64; MAX_TREE_NODES];
                            for (j, slot_out) in slots[..t].iter_mut().enumerate() {
                                *slot_out = table
                                    .absolute_slot_index((base + j) as u32)
                                    .ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "Qwen4 Metal verify tree missing slot for token {}",
                                            base + j
                                        ))
                                    })?;
                            }
                            let slot_mapping = MxArray::from_int64(&slots[..t], &[t as i64])?;
                            (page_size, bt, slot_mapping)
                        };
                        let mut tree_positions = [[0i64; 3]; MAX_TREE_NODES];
                        let mut tree_positions_i32_vals = [0i32; MAX_TREE_NODES];
                        let mut query_ends_vals = [0i32; MAX_TREE_NODES];
                        let mut tree_anchors_vals = [0i32; MAX_TREE_NODES];
                        let base_i32 = i32::try_from(base).map_err(|_| {
                            Error::from_reason(format!(
                                "Qwen4 Metal verify tree anchor overflow at base={base}"
                            ))
                        })?;
                        let base_i64 = i64::try_from(base).map_err(|_| {
                            Error::from_reason(format!(
                                "Qwen4 Metal verify tree base overflow at base={base}"
                            ))
                        })?;
                        for (j, &d) in tree.depth.iter().enumerate() {
                            let pos = base_i64
                                .checked_add(i64::from(d))
                                .and_then(|v| v.checked_add(self.rope_delta))
                                .ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "Qwen4 Metal verify tree position overflow at base={base} depth={d} rope_delta={}",
                                        self.rope_delta
                                    ))
                                })?;
                            tree_positions[j] = [pos; 3];
                            tree_positions_i32_vals[j] = i32::try_from(pos).map_err(|_| {
                                Error::from_reason(format!(
                                    "Qwen4 Metal verify tree position overflow at base={base} depth={d} rope_delta={}",
                                    self.rope_delta
                                ))
                            })?;
                            query_ends_vals[j] = (base + j + 1) as i32;
                            tree_anchors_vals[j] = base_i32;
                        }
                        let tree_positions_i32 =
                            MxArray::from_int32(&tree_positions_i32_vals[..t], &[t as i64])?;
                        let row_to_lane = cached_zeros_1d(t)?;
                        let query_ends = MxArray::from_int32(&query_ends_vals[..t], &[t as i64])?;
                        let tree_anchors =
                            MxArray::from_int32(&tree_anchors_vals[..t], &[t as i64])?;
                        let hoisted =
                            HoistedQsaTreeState::build(&self.config, base, self.rope_delta, tree)?;
                        deferred_qsa.insert(DeferredSoloQsaMeta {
                            page_size,
                            block_tables,
                            tree_slot_mapping,
                            tree_positions,
                            tree_positions_i32,
                            row_to_lane,
                            query_ends,
                            tree_anchors,
                            max_active_tokens: base + t,
                            hoisted,
                        })
                    }
                };
                let need_indexer_q = qsa_meta.hoisted.any_sparse;
                let projections =
                    self.attention_projections_with_indexer_q(&mixed, i, need_indexer_q)?;
                let (out, tape) = self.qsa_verify_tree_metal_layer(
                    seq,
                    base,
                    dtype,
                    &projections,
                    &qsa_meta.tree_positions[..t],
                    &qsa_meta.tree_positions_i32,
                    &qsa_meta.tree_slot_mapping,
                    &qsa_meta.block_tables,
                    &qsa_meta.row_to_lane,
                    &qsa_meta.query_ends,
                    &views.mask_u32,
                    &qsa_meta.tree_anchors,
                    qsa_meta.page_size,
                    qsa_meta.max_active_tokens,
                    &mut qsa_meta.hoisted,
                    i,
                )?;
                qsa_tapes[i] = Some(tape);
                self.qsa_out_proj_rows(&out, i)?
            };

            let gate = gate
                .ok_or_else(|| Error::from_reason("Qwen4 tree attention missing injection gate"))?;
            let (after_attn, mlp_normed) =
                self.inject_for_mlp(&layer_x, &branch, &gate, i, true)?;
            let (mixed_mlp, mlp_gate) = self.hyper_rows_mlp(&after_attn, i, mlp_normed.as_ref())?;
            let mlp_branch = self.moe_rows(&mixed_mlp, i)?;
            let mlp_gate = mlp_gate
                .ok_or_else(|| Error::from_reason("Qwen4 tree MLP missing injection gate"))?;
            let (next, carried_normed) =
                self.inject_for_next_layer_or_output(&after_attn, &mlp_branch, &mlp_gate, i)?;

            if !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::StreamMean
                && let Some(slot) = tap_layers.iter().position(|&l| l == i)
            {
                let mean = hidden_taps::stream_mean(&next, hc_count, hidden_size)?;
                tap_buffers[slot] = Some(mean);
            }
            // On direct Metal: ALWAYS early-submit Layer 0 so GPU starts Layer 0
            // compute in ~0.15 ms while CPU builds & encodes Layers 1..3, then
            // flush at mid-pass QSA wave boundaries (`3 | 15 | 27` for 40L).
            if !direct_metal || verify_tree_solo_metal_should_submit(i, layers) {
                if let Some(ref normed) = carried_normed {
                    self.submit(&[&next, normed], "qwen4::decoder::verify_tree_layer")?;
                } else {
                    self.submit(&[&next], "qwen4::decoder::verify_tree_layer")?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }

        let (mixed, _) = self.hyper_rows_output(&x, next_normed.as_ref())?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.lm_head_linear_rows(&mixed)?
                    .reshape(&[t as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.lm_head_linear_rows(&mixed)?.reshape(&[t as i64, -1])?
        };

        let taps = if !tap_layers.is_empty() {
            let hidden = tap_buffers
                .into_iter()
                .zip(&tap_layers)
                .map(|(buf, &layer)| {
                    buf.ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 verify_tree tap at layer {layer} was not taken"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Some(TappedRows {
                first: base,
                hidden,
            })
        } else {
            None
        };

        let (out_arr, sync_eval_ctx): (MxArray, Option<&'static str>) = match consumer {
            Some((build, eval_ctx)) => {
                let out_arr = build(&logits)?;
                drop(logits);
                (out_arr, Some(eval_ctx))
            }
            None => (logits, None),
        };

        let mut ticket = MetalTreeVerifyTicket {
            base_history_len: base,
            tree_tokens: tree.tokens.clone(),
            hidden_x: x.clone(),
            ple_tapes,
            gdn_tapes,
            qsa_tapes,
            taps,
            logits: out_arr.clone(),
            gdn_in_place_mutated: false,
            gdn_gpu_completed: false,
            start_fault_epoch: 0,
            verify_forward: Duration::ZERO,
            verify_eval: Duration::ZERO,
        };

        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_tree has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let flush_list = collect_verify_tree_direct_flush_list(
                &x,
                &pool_writes,
                &self.caches,
                &ticket,
                &planes,
                &out_arr,
            );
            if let Some(eval_ctx) = sync_eval_ctx {
                let eval_started = Instant::now();
                MxArray::eval_arrays_with_context(&flush_list, eval_ctx)?;
                ticket.verify_eval = eval_started.elapsed();
            } else {
                MxArray::flush_graph_barrier_with_context(
                    &flush_list,
                    "qwen4::decoder::verify_tree",
                )?;
            }
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else {
            let completed = collect_verify_tree_fallback_completed_list(
                &out_arr,
                &x,
                &self.caches,
                &ticket,
                &planes,
            );
            let eval_ctx = sync_eval_ctx.unwrap_or("qwen4::decoder::verify_tree");
            let eval_started = Instant::now();
            MxArray::eval_arrays_with_context(&completed, eval_ctx)?;
            ticket.verify_eval = eval_started.elapsed();
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_tree has no paged cache"))?
                .eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
        }
        Ok((out_arr, ticket))
    }

    fn gdn_verify_tree_metal_layer(
        &mut self,
        projections: &GdnProjections,
        views: &TreeDeviceViews,
        hoisted: &mut HoistedGdnTreeState,
        i: usize,
    ) -> Result<(MxArray, GdnVerifyTape)> {
        let nh = self.config.linear_num_value_heads as i64;
        let kh = self.config.linear_num_key_heads as i64;
        let kd = self.config.linear_key_head_dim as i64;
        let vd = self.config.linear_value_head_dim as i64;
        let hist_len = (self.config.linear_conv_kernel_dim - 1) as i64;
        let rms_norm_eps = self.config.rms_norm_eps;
        let sigmoid_gate = self.config.output_gate_type == "sigmoid";
        let width = 2 * kh * kd + nh * vd;
        let conv_w = self.gdn_conv1d_weight(i)?;
        let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
        let norm_w = self.gdn_norm_weight(i)?;

        // Perform all fallible prep BEFORE taking `self.caches[i].recurrent`
        // so an active pending fold (`pend.path_mask != 0`) with unique
        // `Arc::strong_count == 1` can donate `S_pre -> S_settled` in-place
        // while inactive (`path_mask == 0`) or shared states stay untouched.
        let conv_in = match &self.caches[i].conv {
            Some(h) => h.reshape(&[1, hist_len, width])?,
            None => hoisted.zero_conv(hist_len, width)?,
        };
        let t = views.tree_len as i64;
        let qkv_2d = projections.qkv.reshape(&[t, width])?;
        let fallback_zero = if self.caches[i].recurrent.is_none() {
            Some(hoisted.zero_state(nh, vd, kd)?)
        } else {
            None
        };

        let (has_active_prev, prev_qkv, prev_k, prev_v, prev_g, prev_beta, prev_mask_arr) =
            if let Some(pend) = self.metal_pending_gdn.get(i).and_then(Option::as_ref)
                && pend.path_mask != 0
            {
                let mask_arr = match &hoisted.shared_prev_mask {
                    Some((m, arr)) if *m == pend.path_mask => arr.clone(),
                    _ => MxArray::from_uint32(&[pend.path_mask], &[1])?,
                };
                let (pqkv, pk, pv, pg, pb) = pend.lane_slices()?;
                (true, pqkv, pk, pv, pg, pb, mask_arr)
            } else {
                let (zq, zk, zv, zg, zb) = hoisted.zero_prev(width, kh, kd, nh, vd)?;
                let zm = hoisted.zero_mask()?;
                (false, zq, zk, zv, zg, zb, zm)
            };

        let can_donate = has_active_prev
            && self.caches[i]
                .recurrent
                .as_ref()
                .is_some_and(crate::kernels::qwen4::metal::can_donate_gdn_state);
        let (state_in, took_donated) = if can_donate {
            match self.caches[i].recurrent.take() {
                Some(s) => (s, true),
                None => (
                    fallback_zero.ok_or_else(|| {
                        Error::from_reason("Qwen4 tree GDN missing preallocated zero state")
                    })?,
                    false,
                ),
            }
        } else {
            let s = match &self.caches[i].recurrent {
                Some(s) => s.clone(),
                None => fallback_zero.ok_or_else(|| {
                    Error::from_reason("Qwen4 tree GDN missing preallocated zero state")
                })?,
            };
            (s, false)
        };

        let res = match crate::kernels::qwen4::metal::gdn_verify_tree_deferred_owned(
            &projections.qkv,
            &projections.z,
            &projections.a,
            &projections.b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            state_in,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &prev_mask_arr,
            &views.mask_u32,
            &views.conv_taps_i32,
            rms_norm_eps,
            self.gguf(),
            sigmoid_gate,
            took_donated,
        )? {
            crate::kernels::qwen4::GdnDeferredTreeOutcome::Ready(r) => r,
            crate::kernels::qwen4::GdnDeferredTreeOutcome::Unsupported(s) => {
                if took_donated {
                    self.caches[i].recurrent = Some(s);
                }
                return Err(Error::from_reason(
                    "Qwen4 Metal gdn_verify_tree_deferred declined",
                ));
            }
        };

        if took_donated {
            // Immediately install settled `recurrent` and clear
            // `metal_pending_gdn[i]` ONLY when this layer actually donated
            // in-place, so a donated state can never double-fold on retry/abort
            // and `verify_tree_metal_inner` detects mutation on failure while
            // shared (e.g. prefix-snapshot) or unevaluated states keep their
            // pre-wave caches and replay tape intact.
            self.caches[i].recurrent = Some(res.state_out.clone());
            if let Some(slot) = self.metal_pending_gdn.get_mut(i) {
                *slot = None;
            }
        }
        let settled_conv = res.conv_out.reshape(&[hist_len, width])?;
        if took_donated {
            self.caches[i].conv = Some(settled_conv.clone());
            self.caches[i].conv_origin = None;
        }
        let tape = GdnVerifyTape::Deferred {
            settled_state: res.state_out,
            settled_conv,
            settled_conv_origin: None,
            qkv: qkv_2d,
            k: res.k_tape,
            v: res.v_tape,
            g: res.g_tape,
            beta: res.beta_tape,
            shared_batch: None,
        };
        Ok((res.out, tape))
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_verify_tree_metal_layer(
        &mut self,
        seq: SeqId,
        base: usize,
        dtype: DType,
        projections: &AttentionProjections,
        tree_positions: &[[i64; 3]],
        tree_positions_i32: &MxArray,
        tree_slot_mapping: &MxArray,
        block_tables: &MxArray,
        row_to_lane: &MxArray,
        query_ends: &MxArray,
        tree_ancestors: &MxArray,
        tree_anchors: &MxArray,
        page_size: usize,
        max_active_tokens: usize,
        hoisted: &mut HoistedQsaTreeState,
        i: usize,
    ) -> Result<(MxArray, QsaVerifyTape)> {
        let head_dim = self.config.head_dim;
        let hd = head_dim as i64;
        let nh = self.config.num_attention_heads as i64;
        let kh = self.config.num_key_value_heads as i64;
        let indexer_n_heads = self.config.indexer_n_heads;
        let indexer_head_dim = self.config.indexer_head_dim;
        let ih = indexer_n_heads as i64;
        let id = indexer_head_dim as i64;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.rope_theta() as f32;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let ratio = hoisted.ratio;
        let topk = hoisted.topk;
        let t = tree_positions.len();

        let ik_rows = projections.ik.reshape(&[t as i64, id])?;
        let layer = self.pool_layer(i);
        let q_all = if let Some(q_fused) = self.metal_qsa_qkv_prep_store_indexed(
            i,
            layer,
            &projections.qg,
            &projections.k,
            &projections.v,
            tree_slot_mapping,
            tree_positions,
            false,
            Some(tree_positions_i32),
        )? {
            q_fused
        } else {
            let qg_all = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
            let q_pre = qg_all
                .slice_axis(3, 0, hd)?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_pre = projections
                .k
                .reshape(&[1, t as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let v_all = projections
                .v
                .reshape(&[1, t as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;

            let q_normed = self.qsa_norm_q(&q_pre, i)?;
            let k_normed = self.qsa_norm_k(&k_pre, i)?;
            let q_all = self.apply_rotary_explicit(&q_normed, tree_positions.to_vec(), false)?;
            let k_all = self.apply_rotary_explicit(&k_normed, tree_positions.to_vec(), false)?;

            let k_write = k_all
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[t as i64, kh, hd])?;
            let v_write = v_all
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[t as i64, kh, hd])?;

            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?;
            adapter.activate_request(seq).map_err(Error::from_reason)?;
            paged::write_rows(adapter, layer, &k_write, &v_write, base as u32, base as u32)?;
            q_all
        };

        // Exact AR sparse QSA mask parity without mutating `index_blocks` or
        // `index_tail` during tree verify:
        // - Node `j` has `nb[j] = (base + depth[j] + 1) / ratio` complete blocks.
        // - Regime 1 (`!any_sparse`): all rows dense, zero indexer work.
        // - Regime 2 (`any_sparse` && no sparse row completes a new block):
        //   `pre_index_blocks` is already the exact complete block set for every
        //   row; run `paged_indexer_select` directly.
        // - Regime 3 (`any_sparse` && >= 1 sparse row completes `extra >= 1` new
        //   blocks): fused `paged_indexer_select_with_scores` + 1-TG Metal
        //   `merge_sparse_tree_topk_qk` (2 dispatches/layer, zero `gather_plane_blocks`,
        //   zero F32 key cast, zero redundant `iq_rot @ old_keys_t` matmul).
        let pre_index_blocks = self.caches[i].index_blocks;
        let pre_index_tail = self.caches[i].index_tail.clone();
        let tail_len = pre_index_tail.len();
        if tail_len >= ratio || pre_index_blocks * ratio + tail_len != base {
            return Err(Error::from_reason(format!(
                "Qwen4 tree QSA indexer state mismatch: pre_blocks={pre_index_blocks} ratio={ratio} tail={tail_len} base={base}"
            )));
        }

        let (selected_blocks, eff_tree_ancestors) = if !hoisted.any_sparse {
            (
                hoisted
                    .dummy_selected_blocks
                    .as_ref()
                    .ok_or_else(|| {
                        Error::from_reason("Qwen4 tree QSA missing hoisted dummy_selected_blocks")
                    })?
                    .clone(),
                tree_ancestors.clone(),
            )
        } else {
            let iq_rot_bf16 = if let Some(iq_fused) = self.metal_block_indexer_q_prep_explicit(
                i,
                &projections.iq,
                tree_positions,
                false,
                Some(tree_positions_i32),
                None,
            )? {
                iq_fused
            } else {
                let iq_4d = projections
                    .iq
                    .reshape(&[1, t as i64, ih, id])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
                self.apply_rotary_explicit(&iq_norm, tree_positions.to_vec(), false)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[t as i64, ih, id])?
            };
            let idx_scale = (1.0f32 / (indexer_head_dim as f32).sqrt()) as f64;
            let plane_opt = self
                .paged
                .as_ref()
                .and_then(|a| a.index_pool_array(layer).ok());
            let pre_nb_arr = hoisted
                .pre_nb_arr
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 tree QSA missing hoisted pre_nb_arr"))?;

            if let Some(r3) = hoisted.regime3.as_mut() {
                // Regime 3: fused Metal select-with-scores + 1-TG Metal merge (2 dispatches/layer).
                let metal_fast_ok = !super::super::super::cuda_qwen4_fast_enabled()
                    && crate::engine::persistence::compiled_forward_backend_available();
                let native_indexer_eligible = dtype == DType::BFloat16
                    && indexer_n_heads == 4
                    && indexer_head_dim == 128
                    && metal_fast_ok
                    && plane_opt.as_ref().is_some_and(|plane| {
                        matches!(plane.dtype().ok(), Some(DType::BFloat16 | DType::Uint8))
                            && plane.shape_at(2).ok() == Some(128)
                    });

                let mut iq_rot_f32_cache: Option<MxArray> = None;
                let (sel_old, scores_old, used_native_indexer) = if native_indexer_eligible
                    && let Some(plane) = plane_opt.as_ref()
                    && let Some((sel, scores)) =
                        crate::kernels::qwen4::metal::paged_indexer_select_with_scores(
                            &iq_rot_bf16,
                            plane,
                            block_tables,
                            row_to_lane,
                            pre_nb_arr,
                            topk,
                            pre_index_blocks,
                        )? {
                    (sel, scores, true)
                } else if native_indexer_eligible
                    && let Some(plane) = plane_opt.as_ref()
                    && pre_index_blocks > topk
                    && let Some((sel, scores, iq_rot_f32)) =
                        legacy_paged_indexer_select_and_score_old(
                            &iq_rot_bf16,
                            plane,
                            block_tables,
                            row_to_lane,
                            pre_nb_arr,
                            topk,
                            pre_index_blocks,
                            idx_scale,
                        )?
                {
                    iq_rot_f32_cache = Some(iq_rot_f32);
                    (sel, scores, true)
                } else {
                    let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                    let result = if pre_index_blocks > topk {
                        let index_keys = self
                            .paged
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?
                            .index_rows(layer, pre_index_blocks as u32)
                            .map_err(Error::from_reason)?;
                        let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                        let all_scores = iq_rot_f32
                            .matmul(&blocks_t)?
                            .clip(Some(0.0), None)?
                            .sum(Some(&[1]), Some(false))?
                            .mul_scalar(idx_scale)?;
                        let sel = all_scores
                            .argpartition(-(topk as i32), Some(-1))?
                            .slice_axis(
                                1,
                                (pre_index_blocks - topk) as i64,
                                pre_index_blocks as i64,
                            )?
                            .astype(DType::Int32)?
                            .sort(Some(1))?;
                        let scores = all_scores.take_along_axis(&sel, 1)?;
                        (sel, scores, false)
                    } else {
                        // Boundary fallback (`pre_index_blocks <= topk` when
                        // `paged_indexer_select_with_scores` is unavailable).
                        // Match whichever tie-breaking ordinary AR decode uses
                        // once `nb > topk`: earliest-wins if the legacy Metal
                        // radix selector is available, else latest-wins.
                        let used_legacy_native =
                            if native_indexer_eligible && let Some(plane) = plane_opt.as_ref() {
                                crate::kernels::qwen4::metal::paged_indexer_select(
                                    &iq_rot_bf16,
                                    plane,
                                    block_tables,
                                    row_to_lane,
                                    pre_nb_arr,
                                    topk,
                                    pre_index_blocks,
                                )?
                                .is_some()
                            } else {
                                false
                            };
                        r3.fallback_arrays(t, topk, pre_index_blocks)?;
                        let fb = r3.fallback_cache.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 tree QSA missing Regime 3 fallback cache")
                        })?;
                        let sel_old = fb
                            .sel_old_small
                            .as_ref()
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "Qwen4 tree QSA missing sel_old_small for pre_index_blocks <= topk",
                                )
                            })?
                            .clone();
                        let scores_old = if pre_index_blocks == 0 {
                            fb.pad_neg_one_small
                                .as_ref()
                                .ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 tree QSA missing pad_neg_one_small for pre_index_blocks == 0",
                                    )
                                })?
                                .clone()
                        } else {
                            let old_keys = if let Some(plane) = plane_opt.as_ref() {
                                let id_arr = fb.ids_small.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 tree QSA missing ids_small for pre_index_blocks > 0",
                                    )
                                })?;
                                gather_plane_blocks(plane, block_tables, id_arr)?
                                    .reshape(&[pre_index_blocks as i64, id])?
                            } else {
                                self.paged
                                    .as_ref()
                                    .ok_or_else(|| {
                                        Error::from_reason("Qwen4 tree QSA lost paged cache")
                                    })?
                                    .index_rows(layer, pre_index_blocks as u32)
                                    .map_err(Error::from_reason)?
                            };
                            let old_keys_t = old_keys.astype(DType::Float32)?.transpose(None)?;
                            let valid_scores = iq_rot_f32
                                .matmul(&old_keys_t)?
                                .clip(Some(0.0), None)?
                                .sum(Some(&[1]), Some(false))?
                                .mul_scalar(idx_scale)?;
                            if let Some(pad) = fb.pad_neg_one_small.as_ref() {
                                MxArray::concatenate(&valid_scores, pad, 1)?
                            } else {
                                valid_scores
                            }
                        };
                        (sel_old, scores_old, used_legacy_native)
                    };
                    iq_rot_f32_cache = Some(iq_rot_f32);
                    result
                };

                // Batch-compute `new_block_keys [K_new, id]` with exact AR formula:
                // mean(F32) -> cast(dtype) -> indexer.k_layernorm -> RoPE(b_start_pos).
                let k_new = r3.k_new;
                let mut ik_pool_opt: Option<MxArray> = None;
                let fused_keys =
                    if metal_fast_ok && k_new > 0 && ik_rows.dtype()? == DType::BFloat16 {
                        let k_norm_w = if let Some(key) =
                            self.qsa_keys_for(i).map(|k| Arc::clone(&k.ik_norm))
                        {
                            self.dense_by_key(&key)?
                        } else {
                            self.dense(
                                &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
                                &format!("blk.{i}.indexer.k_norm.weight"),
                            )?
                        };
                        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
                        let direct = if tail_len == 0 {
                            crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                &ik_rows,
                                Some(&r3.gather_idx_arr),
                                &k_norm_w,
                                r3.block_start_pos_i32.as_ref(),
                                None,
                                None,
                                None,
                                None,
                                k_new,
                                ratio,
                                r3.block_base_pos,
                                rope_dims,
                                rope_theta,
                                rms_norm_eps,
                                weight_offset,
                                true,
                            )?
                        } else if tail_len <= 3 {
                            let tail_refs_buf: [&MxArray; 3] = [
                                &pre_index_tail[0],
                                pre_index_tail.get(1).unwrap_or(&pre_index_tail[0]),
                                pre_index_tail.get(2).unwrap_or(&pre_index_tail[0]),
                            ];
                            crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                                &ik_rows,
                                &tail_refs_buf[..tail_len],
                                Some(&r3.gather_idx_arr),
                                &k_norm_w,
                                r3.block_start_pos_i32.as_ref(),
                                None,
                                None,
                                None,
                                None,
                                k_new,
                                ratio,
                                r3.block_base_pos,
                                rope_dims,
                                rope_theta,
                                rms_norm_eps,
                                weight_offset,
                                true,
                            )?
                        } else {
                            None
                        };
                        if let Some((Some(fused_keys), _)) = direct {
                            Some(fused_keys)
                        } else if tail_len > 0 {
                            // Fallback when `qwen4_block_indexer_k_pool_store_tail` is
                            // unavailable (stale metallib) or `tail_len > 3`.
                            let mut parts: Vec<&MxArray> = Vec::with_capacity(tail_len + 1);
                            parts.extend(pre_index_tail.iter());
                            parts.push(&ik_rows);
                            let ik_pool = MxArray::concatenate_many(parts, Some(0))?;
                            let fallback = if ik_pool.dtype()? == DType::BFloat16 {
                                crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                    &ik_pool,
                                    Some(&r3.gather_idx_arr),
                                    &k_norm_w,
                                    r3.block_start_pos_i32.as_ref(),
                                    None,
                                    None,
                                    None,
                                    None,
                                    k_new,
                                    ratio,
                                    r3.block_base_pos,
                                    rope_dims,
                                    rope_theta,
                                    rms_norm_eps,
                                    weight_offset,
                                    true,
                                )?
                            } else {
                                None
                            };
                            ik_pool_opt = Some(ik_pool);
                            fallback.and_then(|(keys, _)| keys)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                let new_block_keys = if let Some(fused_keys) = fused_keys {
                    fused_keys
                } else {
                    let ik_pool = match ik_pool_opt {
                        Some(pool) => pool,
                        None if tail_len == 0 => ik_rows.clone(),
                        None => {
                            let mut parts: Vec<&MxArray> = Vec::with_capacity(tail_len + 1);
                            parts.extend(pre_index_tail.iter());
                            parts.push(&ik_rows);
                            MxArray::concatenate_many(parts, Some(0))?
                        }
                    };
                    let pooled = ik_pool
                        .take(&r3.gather_idx_arr, 0)?
                        .reshape(&[k_new as i64, ratio as i64, id])?
                        .astype(DType::Float32)?
                        .mean(Some(&[1]), Some(false))?
                        .astype(dtype)?;
                    let normed = self.qsa_norm_ik(&pooled, i)?;
                    self.apply_rotary_explicit(
                        &normed.reshape(&[1, 1, k_new as i64, id])?,
                        r3.block_positions.clone(),
                        false,
                    )?
                    .reshape(&[k_new as i64, id])?
                };

                let plane_is_fp8 = plane_opt
                    .as_ref()
                    .is_some_and(|plane| plane.dtype().ok() == Some(DType::Uint8));
                let new_block_keys = if plane_is_fp8 {
                    round_trip_fp8_e4m3fn_like_pool(&new_block_keys)?
                } else {
                    new_block_keys
                };

                // Fused 1-TG Metal new-block scoring + top-k merge + ancestor mask update.
                let fused_merge = if used_native_indexer
                    && metal_fast_ok
                    && iq_rot_bf16.dtype()? == DType::BFloat16
                    && new_block_keys.dtype()? == DType::BFloat16
                {
                    crate::kernels::qwen4::metal::merge_sparse_tree_topk_qk(
                        &sel_old,
                        &scores_old,
                        &iq_rot_bf16,
                        &new_block_keys,
                        &r3.row_new_uid_arr,
                        &r3.row_new_valid_i32_arr,
                        &r3.init_anc_arr,
                        &r3.bmasks_flat_arr,
                        idx_scale as f32,
                        false,
                    )?
                } else {
                    None
                };

                if let Some((final_selected, eff_anc)) = fused_merge {
                    (final_selected, eff_anc)
                } else {
                    let iq_rot_f32 = match iq_rot_f32_cache {
                        Some(arr) => arr,
                        None => iq_rot_bf16.astype(DType::Float32)?,
                    };
                    let new_keys_t = new_block_keys.astype(DType::Float32)?.transpose(None)?;
                    let all_new_scores = iq_rot_f32
                        .matmul(&new_keys_t)?
                        .clip(Some(0.0), None)?
                        .sum(Some(&[1]), Some(false))?
                        .mul_scalar(idx_scale)?;
                    r3.fallback_arrays(t, topk, pre_index_blocks)?;
                    let fb = r3.fallback_cache.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 tree QSA missing Regime 3 fallback cache")
                    })?;
                    let scores_new = fb.valid_new_bool.where_(
                        &all_new_scores.take_along_axis(&r3.row_new_uid_arr, 1)?,
                        &fb.neg_one_f32,
                    )?;
                    if metal_fast_ok
                        && let Some((final_selected, eff_anc)) =
                            crate::kernels::qwen4::metal::merge_sparse_tree_topk(
                                &sel_old,
                                &scores_old,
                                &scores_new,
                                &fb.valid_new_bool,
                                &r3.init_anc_arr,
                                &r3.bmasks_flat_arr,
                                !used_native_indexer,
                            )?
                    {
                        (final_selected, eff_anc)
                    } else {
                        merge_sparse_tree_topk(
                            &sel_old,
                            &scores_old,
                            &scores_new,
                            &fb.valid_new_bool,
                            &r3.init_anc_arr,
                            &fb.bmasks_per_e,
                            t,
                            topk,
                            !used_native_indexer,
                        )?
                    }
                }
            } else {
                // Regime 2: every sparse node sees `nb == pre_index_blocks > topk`.
                let mut selected_opt: Option<MxArray> = None;
                if dtype == DType::BFloat16
                    && indexer_n_heads == 4
                    && indexer_head_dim == 128
                    && !super::super::super::cuda_qwen4_fast_enabled()
                    && crate::engine::persistence::compiled_forward_backend_available()
                    && let Some(plane) = plane_opt.as_ref()
                {
                    selected_opt = crate::kernels::qwen4::metal::paged_indexer_select(
                        &iq_rot_bf16,
                        plane,
                        block_tables,
                        row_to_lane,
                        pre_nb_arr,
                        topk,
                        pre_index_blocks,
                    )?;
                }
                let selected = if let Some(sel) = selected_opt {
                    sel
                } else {
                    let index_keys = self
                        .paged
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?
                        .index_rows(layer, pre_index_blocks as u32)
                        .map_err(Error::from_reason)?;
                    let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                    let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                    let scores = iq_rot_f32
                        .matmul(&blocks_t)?
                        .clip(Some(0.0), None)?
                        .sum(Some(&[1]), Some(false))?
                        .mul_scalar(idx_scale)?;
                    scores
                        .argpartition(-(topk as i32), Some(-1))?
                        .slice_axis(1, (pre_index_blocks - topk) as i64, pre_index_blocks as i64)?
                        .astype(DType::Int32)?
                        .sort(Some(1))?
                };
                (selected, tree_ancestors.clone())
            }
        };

        let dense_arr = &hoisted.dense_mode_arr;
        let adapter = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 tree QSA lost paged cache"))?;
        let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
        let vp = adapter
            .value_pool_array(layer)
            .map_err(Error::from_reason)?;
        let (ks, vs) = adapter
            .scale_pool_arrays(layer)
            .map_err(Error::from_reason)?;
        let scale = (head_dim as f32).powf(-0.5);
        let out = if let Some(gated_out) =
            crate::kernels::qwen4::metal::paged_qsa_attention_tree_gated_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                block_tables,
                row_to_lane,
                query_ends,
                &selected_blocks,
                dense_arr,
                &eff_tree_ancestors,
                tree_anchors,
                scale,
                page_size,
                ratio,
                max_active_tokens,
                &projections.qg,
                crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
            )? {
            gated_out
        } else {
            let attn_all = crate::kernels::qwen4::metal::paged_qsa_attention_tree_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                block_tables,
                row_to_lane,
                query_ends,
                &selected_blocks,
                dense_arr,
                &eff_tree_ancestors,
                tree_anchors,
                scale,
                page_size,
                ratio,
                max_active_tokens,
            )?
            .ok_or_else(|| {
                Error::from_reason("Qwen4 Metal paged_qsa_attention_tree_batch declined")
            })?;
            let qg_all = projections.qg.reshape(&[1, t as i64, nh, 2 * hd])?;
            math::attention_output(&attn_all, &qg_all)?
        };
        let tape = QsaVerifyTape {
            pre_index_blocks,
            pre_index_tail,
            ik_rows,
            flat_fallback: None,
        };
        Ok((out, tape))
    }

    /// Commit `keep_nodes` from an open [`MetalTreeVerifyTicket`]:
    /// 1. Compact paged KV & recorded tokens when `!is_contiguous_prefix`, then
    ///    roll back `T - keep` trailing slots.
    /// 2. Rebuild Layer-1 PLE conv history along `keep_nodes`.
    /// 3. Install settled GDN pre-tree state and arm `metal_pending_gdn` with
    ///    `path_mask = mask_from_nodes(keep_nodes)` (ZERO GPU work for GDN!).
    /// 4. Rebuild 12L QSA `index_blocks` + `index_tail` along `keep_nodes` and
    ///    store any completed compressed blocks into the paged index pool.
    /// 5. Advance `self.history` and `self.last_chunk_hidden`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn commit_tree_metal(
        &mut self,
        seq: SeqId,
        ticket: MetalTreeVerifyTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<Option<TappedRows>> {
        self.commit_tree_metal_with_flush(seq, ticket, keep_nodes, is_contiguous_prefix, false)
    }

    pub fn commit_tree_metal_with_flush(
        &mut self,
        seq: SeqId,
        mut ticket: MetalTreeVerifyTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        defer_flush: bool,
    ) -> Result<Option<TappedRows>> {
        let total = ticket.tree_tokens.len();
        let keep = keep_nodes.len();
        if keep == 0
            || keep > total
            || keep_nodes[0] != 0
            || keep_nodes.iter().any(|&n| n >= total)
            || keep_nodes.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal tree commit invalid keep_nodes={keep_nodes:?} for T={total}"
            )));
        }
        let contiguous = is_contiguous_prefix
            && keep_nodes
                .iter()
                .enumerate()
                .all(|(idx, &node)| idx == node);
        let base = ticket.base_history_len;
        if self.history.len() != base {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal tree commit frontier mismatch: history={} base={base}",
                self.history.len()
            )));
        }

        // Wait for verify output if still async before mutating KV pool pages.
        if !unsafe { mlx_sys::mlx_array_is_available(ticket.logits.as_raw_ptr()) }
            && let Err(err) =
                MxArray::eval_arrays_with_context(&[&ticket.logits], "qwen4::tree_commit_wait")
        {
            if ticket.gdn_in_place_mutated {
                let sync_res =
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::tree_commit_wait::sync",
                    );
                if sync_res.is_err() {
                    crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                        "qwen4::tree_commit_wait::drain",
                    );
                }
                self.clear_active_gdn_caches();
                let reason = match sync_res {
                    Err(sync_err) => format!(
                        "commit_tree_metal failed GPU verify completion after in-place GDN mutation: {} (GPU sync: {})",
                        err.reason, sync_err.reason
                    ),
                    Ok(()) => format!(
                        "commit_tree_metal failed GPU verify completion after in-place GDN mutation: {}",
                        err.reason
                    ),
                };
                self.mark_tree_commit_failed(seq, reason);
            }
            return Err(err);
        }

        self.ensure_mutated_tree_gpu_completed(seq, &mut ticket, "qwen4::tree_commit_wait::sync")?;

        // 1. Paged KV compaction (when branched) + rollback of rejected slots.
        {
            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 Metal tree commit has no paged cache"))?;
            adapter.activate_request(seq).map_err(Error::from_reason)?;
            if !contiguous {
                adapter
                    .compact_kv_path_for(seq, base as u32, keep_nodes)
                    .map_err(Error::from_reason)?;
                adapter
                    .compact_recorded_tree_tokens_for(seq, total, keep_nodes)
                    .map_err(Error::from_reason)?;
            }
            if total > keep {
                adapter
                    .rollback_last_tokens((total - keep) as u32)
                    .map_err(Error::from_reason)?;
            }
        }

        let layers = self.config.num_hidden_layers;
        let ratio = self.config.indexer_compress_ratio;
        let ple_keep = self.config.ple_conv_kernel_size.saturating_sub(1) * self.config.ngram_size;
        let indexer_head_dim = self.config.indexer_head_dim;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.rope_theta() as f32;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let weight_offset = if self.gguf() { 0.0f32 } else { 1.0f32 };
        let path_mask = MetalPendingGdn::mask_from_nodes(keep_nodes);
        let mut accepted_i32: Option<MxArray> = None;

        // Precompute direct in-place `Qwen4BlockIndexerKPoolStore` metadata ONCE
        // across all QSA layers (`has_row_indices`, `write_plane = true`,
        // `write_out_keys = false`) so completed blocks write straight into each
        // layer's `index_plane` without `qsa.ik_rows.take`, intermediate keys,
        // or `store_index_rows`.
        let expected_pre_blocks = base.checked_div(ratio).unwrap_or(0);
        let expected_pre_tail = base.checked_rem(ratio).unwrap_or(0);
        let expected_new_blocks = (expected_pre_tail + keep).checked_div(ratio).unwrap_or(0);
        let direct_k_pool_meta: Option<(i32, MxArray, Option<MxArray>)> =
            (|| -> Result<Option<_>> {
                if ratio == 0
                    || expected_new_blocks == 0
                    || super::super::super::cuda_qwen4_fast_enabled()
                    || !crate::engine::persistence::compiled_forward_backend_available()
                    || self.yarn.is_some()
                {
                    return Ok(None);
                }
                let Some(first_block_rope_pos) =
                    i64::try_from(base.saturating_sub(expected_pre_tail))
                        .ok()
                        .and_then(|p| p.checked_add(self.rope_delta))
                else {
                    return Ok(None);
                };
                let Ok(first_block_pos_i32) = i32::try_from(first_block_rope_pos) else {
                    return Ok(None);
                };
                let Some(last_block_offset) = i64::try_from((expected_new_blocks - 1) * ratio).ok()
                else {
                    return Ok(None);
                };
                if first_block_rope_pos
                    .checked_add(last_block_offset)
                    .and_then(|p| i32::try_from(p).ok())
                    .is_none()
                {
                    return Ok(None);
                }
                let Some(sample_layer) = (0..layers)
                    .find(|&i| ticket.qsa_tapes[i].is_some())
                    .map(|i| self.pool_layer(i))
                else {
                    return Ok(None);
                };
                let Some(adapter) = self.paged.as_ref() else {
                    return Ok(None);
                };
                let Ok(sample_plane) = adapter.index_pool_array(sample_layer) else {
                    return Ok(None);
                };
                if sample_plane.ndim().ok() != Some(3)
                    || !matches!(
                        sample_plane.dtype().ok(),
                        Some(DType::BFloat16 | DType::Uint8)
                    )
                    || sample_plane.shape_at(2).ok() != Some(indexer_head_dim as i64)
                {
                    return Ok(None);
                }
                let Ok(index_rows) = sample_plane.shape_at(1).and_then(|r| {
                    u32::try_from(r).map_err(|_| Error::from_reason("index_rows overflow"))
                }) else {
                    return Ok(None);
                };
                let page_size = adapter.block_size();
                if index_rows == 0
                    || !page_size.is_multiple_of(index_rows)
                    || (page_size / index_rows) as usize != ratio
                {
                    return Ok(None);
                }
                let Some(table) = adapter.block_table_for(seq) else {
                    return Ok(None);
                };
                let mut slot_vals = Vec::with_capacity(expected_new_blocks);
                for b in 0..expected_new_blocks {
                    let Some(block) = u32::try_from(expected_pre_blocks + b).ok() else {
                        return Ok(None);
                    };
                    let Some(token) = block.checked_mul(page_size / index_rows) else {
                        return Ok(None);
                    };
                    let Some(slot) = table.absolute_slot_index(token) else {
                        return Ok(None);
                    };
                    let page = slot / i64::from(page_size);
                    let Some(plane_row) =
                        i32::try_from(page * i64::from(index_rows) + i64::from(block % index_rows))
                            .ok()
                    else {
                        return Ok(None);
                    };
                    slot_vals.push(plane_row);
                }
                let block_slots = MxArray::from_int32(&slot_vals, &[expected_new_blocks as i64])?;
                let row_indices = if contiguous {
                    None
                } else {
                    let used = expected_new_blocks * ratio;
                    let mut ridx = Vec::with_capacity(used);
                    for j in 0..expected_pre_tail {
                        ridx.push(j as i32);
                    }
                    for &node in &keep_nodes[..used - expected_pre_tail] {
                        ridx.push((expected_pre_tail + node) as i32);
                    }
                    Some(MxArray::from_int32(&ridx, &[used as i64])?)
                };
                Ok(Some((first_block_pos_i32, block_slots, row_indices)))
            })()?;
        let mut flush_arrays: Vec<MxArray> = Vec::new();
        if self.metal_pending_gdn.len() != layers {
            self.metal_pending_gdn.resize(layers, None);
        }

        // 2-4. Per-layer PLE, GDN (deferred mask), and QSA indexer updates.
        for i in 0..layers {
            if let Some(ple) = &ticket.ple_tapes[i] {
                let width = ple.conv_in.shape_at(1)?;
                let next_ple = if keep >= ple_keep {
                    if contiguous {
                        ple.conv_in
                            .slice_axis(0, (keep - ple_keep) as i64, keep as i64)?
                            .deep_copy()?
                    } else {
                        let tail_vals: Vec<i32> = keep_nodes[keep - ple_keep..]
                            .iter()
                            .map(|&n| n as i32)
                            .collect();
                        let tail_idx = MxArray::from_int32(&tail_vals, &[ple_keep as i64])?;
                        // `Gather` allocates a fresh owned contiguous buffer.
                        ple.conv_in.take(&tail_idx, 0)?
                    }
                } else {
                    let old = match &ple.pre_conv {
                        Some(s) => s.clone(),
                        None => {
                            MxArray::zeros(&[ple_keep as i64, width], Some(ple.conv_in.dtype()?))?
                        }
                    };
                    let kept_rows = if contiguous {
                        ple.conv_in.slice_axis(0, 0, keep as i64)?
                    } else {
                        let idx = match &accepted_i32 {
                            Some(arr) => arr,
                            None => {
                                let vals: Vec<i32> = keep_nodes.iter().map(|&n| n as i32).collect();
                                accepted_i32.insert(MxArray::from_int32(&vals, &[keep as i64])?)
                            }
                        };
                        ple.conv_in.take(idx, 0)?
                    };
                    let old_tail = old.slice_axis(0, keep as i64, ple_keep as i64)?;
                    // `Concatenate` allocates a fresh owned contiguous buffer.
                    MxArray::concatenate(&old_tail, &kept_rows, 0)?
                };
                flush_arrays.push(next_ple.clone());
                self.caches[i].ple_conv = Some(next_ple);
            }

            if let Some(gdn) = &ticket.gdn_tapes[i]
                && let GdnVerifyTape::Deferred {
                    settled_state,
                    settled_conv,
                    qkv,
                    k,
                    v,
                    g,
                    beta,
                    ..
                } = gdn
            {
                self.caches[i].recurrent = Some(settled_state.clone());
                self.caches[i].conv = Some(settled_conv.clone());
                self.caches[i].conv_origin = None;
                self.metal_pending_gdn[i] = Some(MetalPendingGdn {
                    qkv: qkv.clone(),
                    k: k.clone(),
                    v: v.clone(),
                    g: g.clone(),
                    beta: beta.clone(),
                    path_mask,
                    shared_batch: None,
                });
            }

            if let Some(qsa) = &ticket.qsa_tapes[i] {
                let pre_tail_len = qsa.pre_index_tail.len();
                let total_ik = pre_tail_len + keep;
                let new_blocks = total_ik / ratio;
                let rem = total_ik % ratio;
                if new_blocks == 0 {
                    // `qsa.ik_rows` was already evaluated during verify; slicing
                    // accepted rows directly avoids `qsa.ik_rows.take` and all
                    // QSA flush ops on non-block-completing commits.
                    let mut next_tail = qsa.pre_index_tail.clone();
                    next_tail.reserve(keep);
                    for &node in keep_nodes {
                        next_tail.push(qsa.ik_rows.slice_axis(0, node as i64, node as i64 + 1)?);
                    }
                    self.caches[i].index_blocks = qsa.pre_index_blocks;
                    self.caches[i].index_tail = next_tail;
                } else {
                    let dtype = qsa.ik_rows.dtype()?;
                    let used = new_blocks * ratio;
                    let mut stored_direct = false;
                    if dtype == DType::BFloat16
                        && qsa.pre_index_blocks == expected_pre_blocks
                        && pre_tail_len == expected_pre_tail
                        && let Some((first_block_pos_i32, block_slots, row_indices)) =
                            direct_k_pool_meta.as_ref()
                    {
                        let layer = self.pool_layer(i);
                        let plane_opt = self
                            .paged
                            .as_ref()
                            .and_then(|a| a.index_pool_array(layer).ok());
                        if let Some(plane) = plane_opt {
                            let k_norm_w = if let Some(key) =
                                self.qsa_keys_for(i).map(|k| Arc::clone(&k.ik_norm))
                            {
                                self.dense_by_key(&key)?
                            } else {
                                self.dense(
                                    &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
                                    &format!("blk.{i}.indexer.k_norm.weight"),
                                )?
                            };
                            let direct_res = if pre_tail_len == 0 {
                                crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                    &qsa.ik_rows,
                                    row_indices.as_ref(),
                                    &k_norm_w,
                                    None,
                                    None,
                                    None,
                                    Some(block_slots),
                                    Some(&plane),
                                    new_blocks,
                                    ratio,
                                    *first_block_pos_i32,
                                    rope_dims,
                                    rope_theta,
                                    rms_norm_eps,
                                    weight_offset,
                                    false,
                                )?
                            } else if pre_tail_len <= 3 {
                                let tail_refs_buf: [&MxArray; 3] = [
                                    &qsa.pre_index_tail[0],
                                    qsa.pre_index_tail.get(1).unwrap_or(&qsa.pre_index_tail[0]),
                                    qsa.pre_index_tail.get(2).unwrap_or(&qsa.pre_index_tail[0]),
                                ];
                                crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                                    &qsa.ik_rows,
                                    &tail_refs_buf[..pre_tail_len],
                                    row_indices.as_ref(),
                                    &k_norm_w,
                                    None,
                                    None,
                                    None,
                                    Some(block_slots),
                                    Some(&plane),
                                    new_blocks,
                                    ratio,
                                    *first_block_pos_i32,
                                    rope_dims,
                                    rope_theta,
                                    rms_norm_eps,
                                    weight_offset,
                                    false,
                                )?
                            } else {
                                None
                            };
                            let written_plane_opt = match direct_res {
                                Some((_, Some(written_plane))) => Some(written_plane),
                                _ if pre_tail_len > 0 => {
                                    // Fallback when `qwen4_block_indexer_k_pool_store_tail` is
                                    // unavailable (stale metallib) or `pre_tail_len > 3`.
                                    let mut parts: Vec<&MxArray> =
                                        Vec::with_capacity(pre_tail_len + 1);
                                    parts.extend(qsa.pre_index_tail.iter());
                                    parts.push(&qsa.ik_rows);
                                    let k_rows = MxArray::concatenate_many(parts, Some(0))?;
                                    crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                                        &k_rows,
                                        row_indices.as_ref(),
                                        &k_norm_w,
                                        None,
                                        None,
                                        None,
                                        Some(block_slots),
                                        Some(&plane),
                                        new_blocks,
                                        ratio,
                                        *first_block_pos_i32,
                                        rope_dims,
                                        rope_theta,
                                        rms_norm_eps,
                                        weight_offset,
                                        false,
                                    )?
                                    .and_then(|(_, written_plane)| written_plane)
                                }
                                _ => None,
                            };
                            if let Some(written_plane) = written_plane_opt {
                                if let Some(adapter) = self.paged.as_mut() {
                                    adapter
                                        .commit_native_index_write(layer, written_plane.clone())
                                        .map_err(Error::from_reason)?;
                                }
                                flush_arrays.push(written_plane);
                                stored_direct = true;
                            }
                        }
                    }
                    if !stored_direct {
                        let kept_ik = if contiguous {
                            qsa.ik_rows.slice_axis(0, 0, keep as i64)?
                        } else {
                            let idx = match &accepted_i32 {
                                Some(arr) => arr,
                                None => {
                                    let vals: Vec<i32> =
                                        keep_nodes.iter().map(|&n| n as i32).collect();
                                    accepted_i32.insert(MxArray::from_int32(&vals, &[keep as i64])?)
                                }
                            };
                            qsa.ik_rows.take(idx, 0)?
                        };
                        let raw = if pre_tail_len == 0 {
                            kept_ik
                        } else {
                            let mut parts: Vec<&MxArray> = qsa.pre_index_tail.iter().collect();
                            parts.push(&kept_ik);
                            MxArray::concatenate_many(parts, Some(0))?
                        };
                        let first_block_pos = base.saturating_sub(pre_tail_len);
                        let block_positions: Vec<[i64; 3]> = (0..new_blocks)
                            .map(|b| {
                                let logical = first_block_pos + b * ratio;
                                let rope_pos = i64::try_from(logical)
                                    .ok()
                                    .and_then(|p| p.checked_add(self.rope_delta))
                                    .ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "Qwen4 Metal tree commit block rope_pos overflow: pos={logical} rope_delta={}",
                                            self.rope_delta
                                        ))
                                    })?;
                                Ok([rope_pos; 3])
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let rotated_all = if let Some(fused_keys) = self
                            .metal_block_indexer_k_pool_explicit(
                                i,
                                &raw,
                                None,
                                new_blocks,
                                ratio,
                                &block_positions,
                                false,
                            )? {
                            fused_keys
                        } else {
                            let pooled = raw
                                .slice_axis(0, 0, used as i64)?
                                .reshape(&[
                                    new_blocks as i64,
                                    ratio as i64,
                                    indexer_head_dim as i64,
                                ])?
                                .astype(DType::Float32)?
                                .mean(Some(&[1]), Some(false))?
                                .astype(dtype)?;
                            let normed = self.qsa_norm_ik(&pooled, i)?;
                            let mut rot_blocks = Vec::with_capacity(new_blocks);
                            for b in 0..new_blocks {
                                let row = normed.slice_axis(0, b as i64, b as i64 + 1)?;
                                // `self.rope` already applies `self.rope_delta` internally when
                                // `self.has_media_rope()` is true; pass logical position unshifted.
                                let rotated = self.rope(&row, first_block_pos + b * ratio)?;
                                rot_blocks.push(rotated);
                            }
                            if rot_blocks.len() == 1 {
                                rot_blocks.remove(0)
                            } else {
                                MxArray::concatenate_many(rot_blocks.iter().collect(), Some(0))?
                            }
                        };
                        let layer = self.pool_layer(i);
                        let plane = self
                            .paged
                            .as_mut()
                            .ok_or_else(|| {
                                Error::from_reason("Qwen4 Metal tree commit lost paged cache")
                            })?
                            .store_index_rows(layer, &rotated_all, qsa.pre_index_blocks as u32)
                            .map_err(Error::from_reason)?;
                        flush_arrays.push(plane);
                    }

                    // Since `new_blocks >= 1` and `pre_tail_len < ratio`, `used >= ratio >
                    // pre_tail_len`, so remaining tail rows slice directly from already-evaluated
                    // `qsa.ik_rows` without adding extra flush targets.
                    let mut next_tail = Vec::with_capacity(rem);
                    for j in used..total_ik {
                        let tail_row = if j < pre_tail_len {
                            qsa.pre_index_tail[j].clone()
                        } else {
                            let node = keep_nodes[j - pre_tail_len];
                            qsa.ik_rows.slice_axis(0, node as i64, node as i64 + 1)?
                        };
                        next_tail.push(tail_row);
                    }
                    self.caches[i].index_blocks = qsa.pre_index_blocks + new_blocks;
                    self.caches[i].index_tail = next_tail;
                }
            }
        }

        // On scheduled solo Metal direct mode with `defer_flush == true`, defer
        // PLE conv, QSA index pool writes, and KV compaction pool writes so the
        // next wave's `propose_tree_lattice` evaluates them in ONE fused CB
        // (and every non-tree boundary drains via `flush_pending_tree_commit`).
        if defer_flush
            && self
                .weights
                .direct_identity_ready(self.config.num_hidden_layers)
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            self.pending_tree_commit_flush.extend(flush_arrays);
            self.has_deferred_tree_commit_pool_writes = true;
            self.record_pending_tree_commit_pool_fault_epoch();
            self.record_pending_tree_commit_seqs(&[seq]);
        } else {
            // Flush PLE conv updates, index pool writes, and any KV compaction writes
            // in ONE barrier (no extra CPU sync or redundant pool-write barrier on Metal!).
            let pool_writes = self
                .paged
                .as_ref()
                .map(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                )
                .unwrap_or_default();
            let had_pool_writes =
                self.has_deferred_tree_commit_pool_writes || !pool_writes.is_empty();
            let cap = self.pending_tree_commit_flush.len() + flush_arrays.len() + pool_writes.len();
            let mut all_refs: Vec<&MxArray> = Vec::with_capacity(cap);
            let mut seen: std::collections::HashSet<usize> =
                std::collections::HashSet::with_capacity(cap);
            for a in self
                .pending_tree_commit_flush
                .iter()
                .chain(flush_arrays.iter())
                .chain(pool_writes.iter())
            {
                if seen.insert(a.as_raw_ptr() as usize) {
                    all_refs.push(a);
                }
            }
            let submitted_any = !all_refs.is_empty();
            if submitted_any {
                MxArray::flush_graph_barrier_with_context(
                    &all_refs,
                    "qwen4::decoder::tree_commit",
                )?;
            }
            self.pending_tree_commit_flush.clear();
            self.has_deferred_tree_commit_pool_writes = false;
            if had_pool_writes {
                self.has_submitted_tree_commit_pool_writes = true;
                self.record_pending_tree_commit_pool_fault_epoch();
            }
            if submitted_any || had_pool_writes {
                self.record_pending_tree_commit_seqs(&[seq]);
            }
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        }

        // 5. Advance history & last_chunk_hidden along the accepted path.
        let last_node = keep_nodes[keep - 1];
        let last_hidden = ticket
            .hidden_x
            .slice_axis(1, last_node as i64, last_node as i64 + 1)?;
        for &node in keep_nodes {
            self.history.push(ticket.tree_tokens[node]);
        }
        self.last_chunk_hidden = vec![last_hidden];

        // 6. Gather accepted hidden taps along `keep_nodes`.
        let accepted_taps = match ticket.taps {
            Some(pass) => {
                let rows =
                    tapped_tree_rows(std::slice::from_ref(&pass), base, keep_nodes, contiguous)?;
                Some(TappedRows {
                    first: base,
                    hidden: rows,
                })
            }
            None => None,
        };
        Ok(accepted_taps)
    }

    /// Deferred Metal solo verify-tree commit with full rollback on error
    /// (shared by scheduled `Inner::commit_scheduled_solo_verify_tree_metal`
    /// and exclusive `DraftStepper::commit_tree_metal_impl`).
    pub(super) fn commit_tree_metal_deferred(
        &mut self,
        seq: SeqId,
        anchor_pos: usize,
        tree_len: usize,
        ticket: MetalTreeVerifyTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<Option<TappedRows>> {
        let gdn_in_place_mutated = ticket.gdn_in_place_mutated;
        let was_quarantined = self.failed_tree_commit_seqs.contains_key(&seq);
        match self.commit_tree_metal_with_flush(seq, ticket, keep_nodes, is_contiguous_prefix, true)
        {
            Ok(taps) => Ok(taps),
            Err(err) => {
                // If `commit_tree_metal_with_flush` already checked/drained GPU
                // streams, cleared active GDN caches, and quarantined `seq`
                // (via `tree_commit_wait` or `ensure_mutated_tree_gpu_completed`),
                // avoid double-synchronizing or overwriting the quarantine reason.
                let newly_quarantined = gdn_in_place_mutated
                    && !was_quarantined
                    && self.failed_tree_commit_seqs.contains_key(&seq);
                let sync_res = if newly_quarantined {
                    Ok(())
                } else {
                    let res =
                        crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                            "qwen4::decoder::commit_tree_metal_rollback",
                        );
                    if res.is_err() {
                        crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                            "qwen4::decoder::commit_tree_metal_rollback_drain",
                        );
                    }
                    res
                };
                self.discard_pending_tree_commit();
                if let Some(adapter) = self.paged.as_mut() {
                    adapter.discard_pending_pool_writes();
                    if adapter.activate_request(seq).is_ok()
                        && adapter.request_tokens().len() == anchor_pos + tree_len
                    {
                        let _ = adapter.rollback_last_tokens(tree_len as u32);
                    }
                }
                if gdn_in_place_mutated && !newly_quarantined {
                    self.clear_active_gdn_caches();
                    let reason = match sync_res {
                        Err(sync_err) => format!(
                            "commit_tree_metal_deferred failed after in-place GDN mutation: {} (GPU sync: {})",
                            err.reason, sync_err.reason
                        ),
                        Ok(()) => format!(
                            "commit_tree_metal_deferred failed after in-place GDN mutation: {}",
                            err.reason
                        ),
                    };
                    self.mark_tree_commit_failed(seq, reason);
                }
                Err(err)
            }
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn commit_tree_metal_deferred_for_test(
        &mut self,
        seq: SeqId,
        anchor_pos: usize,
        tree_len: usize,
        ticket: MetalTreeVerifyTicket,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<Option<TappedRows>> {
        self.commit_tree_metal_deferred(
            seq,
            anchor_pos,
            tree_len,
            ticket,
            keep_nodes,
            is_contiguous_prefix,
        )
    }

    /// Verify checked GPU stream completion after a verify-tree wave that
    /// mutated GDN state in-place (`ticket.gdn_in_place_mutated == true`).
    ///
    /// MLX's `array::wait()` skips `error_.check()` when Metal's completion
    /// handler already signaled the output event, so an earlier command buffer
    /// (carrying the in-place GDN fold) can fault without `eval` or readback
    /// surfacing an error. Tracks completion on `ticket.gdn_gpu_completed` so
    /// steady-state solo tree verify + commit runs checked completion ONCE
    /// (during readback in `verify_metal_tree_*_exec`) instead of submitting a
    /// redundant blocking Metal `synchronize()` during `commit_tree_metal_with_flush`,
    /// while direct `verify_tree_metal` -> `commit_tree_metal` callers whose
    /// ticket has not yet been checked still fail closed.
    pub(super) fn ensure_mutated_tree_gpu_completed(
        &mut self,
        seq: SeqId,
        ticket: &mut MetalTreeVerifyTicket,
        context: &str,
    ) -> Result<()> {
        if !ticket.gdn_in_place_mutated || ticket.gdn_gpu_completed {
            return Ok(());
        }
        #[cfg(any(test, feature = "test-hooks"))]
        TEST_MUTATED_TREE_GPU_SYNC_COUNT.with(|c| c.set(c.get() + 1));
        let sync_res =
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                context,
            );
        let faulted = self
            .paged
            .as_ref()
            .is_some_and(|adapter| adapter.gpu_sync_fault_epoch() != ticket.start_fault_epoch);
        if sync_res.is_err() || faulted {
            if sync_res.is_err() {
                crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                    "qwen4::tree_mutated_gpu_drain",
                );
            }
            self.clear_active_gdn_caches();
            let reason = match sync_res {
                Err(sync_err) => format!(
                    "{context}: GPU completion failed after in-place GDN mutation: {}",
                    sync_err.reason
                ),
                Ok(()) => format!(
                    "{context}: paged KV adapter hit a GPU sync fault after in-place GDN mutation"
                ),
            };
            self.mark_tree_commit_failed(seq, reason.clone());
            return Err(Error::from_reason(reason));
        }
        ticket.gdn_gpu_completed = true;
        Ok(())
    }

    /// Abort an uncommitted Metal solo verify-tree pass for `seq`, verifying
    /// GPU stream completion, discarding any owned pending tree commit and
    /// dirty pool writes, and rolling back `tree_len` recorded tokens.
    ///
    /// When `gdn_in_place_mutated` is `true` and either `verify_error` is
    /// `Some(_)` (post-verify eval/readback/walk error) or checked GPU stream
    /// synchronization fails (or the paged adapter latched a GPU sync fault),
    /// clears all active GDN caches / pending replay tapes and quarantines
    /// `seq` via `mark_tree_commit_failed`.
    ///
    /// When `verify_error` is `None` and GPU completion succeeds (clean abort
    /// after a healthy in-place fold), preserves the valid settled GDN state
    /// with zero double-fold.
    pub(super) fn abort_tree_metal_checked(
        &mut self,
        seq: SeqId,
        tree_len: usize,
        gdn_in_place_mutated: bool,
        start_fault_epoch: Option<u64>,
        verify_error: Option<&str>,
    ) {
        let sync_res = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
            "qwen4::decoder::abort_tree_metal",
        );
        if sync_res.is_err() {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::decoder::abort_tree_metal_drain",
            );
        }
        let gpu_sync_faulted = self
            .paged
            .as_ref()
            .is_some_and(|adapter| match start_fault_epoch {
                Some(epoch) => adapter.gpu_sync_fault_epoch() != epoch,
                None => adapter.is_gpu_sync_faulted(),
            });
        if gdn_in_place_mutated && (verify_error.is_some() || sync_res.is_err() || gpu_sync_faulted)
        {
            self.clear_active_gdn_caches();
            let reason = format_abort_gdn_failure_reason(verify_error, &sync_res, gpu_sync_faulted);
            self.mark_tree_commit_failed(seq, reason);
        }
        if self.pending_tree_commit_only_owner(seq) {
            self.discard_pending_tree_commit();
        }
        if let Some(adapter) = self.paged.as_mut() {
            adapter.discard_pending_pool_writes();
            if adapter.activate_request(seq).is_ok() {
                let _ = adapter.rollback_last_tokens(tree_len as u32);
            }
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn abort_tree_metal_for_test(
        &mut self,
        seq: SeqId,
        tree_len: usize,
        gdn_in_place_mutated: bool,
        verify_error: Option<&str>,
    ) {
        self.abort_tree_metal_checked(seq, tree_len, gdn_in_place_mutated, None, verify_error);
    }
}

pub(super) fn format_abort_gdn_failure_reason(
    verify_error: Option<&str>,
    sync_res: &Result<()>,
    gpu_sync_faulted: bool,
) -> String {
    match (verify_error, sync_res) {
        (Some(verr), Err(sync_err)) => format!(
            "abort_tree_metal after in-place GDN mutation: {verr} (GPU sync: {})",
            sync_err.reason
        ),
        (Some(verr), Ok(())) => {
            format!("abort_tree_metal after failed verify with in-place GDN mutation: {verr}")
        }
        (None, Err(sync_err)) => format!(
            "abort_tree_metal GPU sync failed after in-place GDN mutation: {}",
            sync_err.reason
        ),
        (None, Ok(())) if gpu_sync_faulted => {
            "abort_tree_metal observed paged KV GPU sync fault after in-place GDN mutation"
                .to_string()
        }
        (None, Ok(())) => "abort_tree_metal failed after in-place GDN mutation".to_string(),
    }
}

/// Fused CB #1 for Metal solo verify trees: prefetches anchor + SAM lookup
/// embeddings/PLE rows, runs `propose_tree_lattice_arrays_embedded`, and
/// evaluates deferred `pending_tree_commit_flush` + dirty `pool_writes` +
/// `follow_history_lazy` context + `[&cands, &scores]` in ONE
/// `eval_arrays_with_context("qwen4::solo_tree_propose_fused")`.
#[allow(clippy::too_many_arguments)]
fn propose_solo_tree_metal_fused(
    decoder: &mut Decoder,
    seq: SeqId,
    draft: &DFlash2Model,
    context: &mut DFlash2ContextCache,
    anchor: u32,
    draft_slots: usize,
    lookup: &TreeLookupQuery,
    follow_dirty: bool,
) -> Result<(DraftLattice, Duration)> {
    // Overlap anchor + SAM proposal token embedding & PLE row prefetch with
    // the 5-layer DFlash2 lattice proposal forward.
    let mut prefetch_tokens = Vec::with_capacity(1 + lookup.proposals.len());
    if (anchor as usize) < decoder.config.vocab_size {
        prefetch_tokens.push(anchor);
    }
    for &tok in &lookup.proposals {
        if (tok as usize) < decoder.config.vocab_size {
            prefetch_tokens.push(tok);
        }
    }
    if !prefetch_tokens.is_empty() {
        let _ = decoder.prefetch_window_rows(&prefetch_tokens, &[], true);
    }

    let t_propose = Instant::now();
    context.save_pre_propose_handles();
    #[cfg(any(test, feature = "test-hooks"))]
    let injected_err = check_fail_solo_tree_propose().err();
    #[cfg(not(any(test, feature = "test-hooks")))]
    let injected_err: Option<Error> = None;
    let propose_res = match injected_err {
        Some(err) => Err(err),
        None => draft.propose_tree_lattice_arrays_embedded(
            &mut decoder.draft_view_with_limit(None),
            context,
            anchor,
            draft_slots,
        ),
    };
    let (cands, scores) = match propose_res {
        Ok(pair) => pair,
        Err(err) => {
            context.restore_pre_propose_handles();
            if follow_dirty {
                let _ = flush_draft_context(context, "qwen4::draft::follow_rollback");
            }
            let _ = decoder.eval_and_quarantine_pending_tree_commit(
                seq,
                "qwen4::decoder::tree_commit_rollback",
            );
            return Err(err);
        }
    };
    let eval_res = {
        let pool_writes = if decoder.has_deferred_tree_commit_pool_writes {
            decoder
                .paged
                .as_ref()
                .map(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                )
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut ctx_arrays: Vec<&MxArray> = Vec::new();
        if follow_dirty {
            ctx_arrays.reserve(16);
            context.collect_arrays(&mut ctx_arrays);
        }
        // Put deduplicated deferred tree-commit & KV compaction pool writes
        // FIRST and `[&cands, &scores]` LAST so MLX's LIFO `eval_impl` executes
        // `follow_history + propose` (`KQuantMatmul`) in the first CB
        // instead of stalling behind small commit ops.
        let eval_list = collect_propose_fused_eval_list(
            &decoder.pending_tree_commit_flush,
            &pool_writes,
            &ctx_arrays,
            &cands,
            &scores,
        );
        MxArray::eval_arrays_with_context(&eval_list, "qwen4::solo_tree_propose_fused")
    };
    if let Err(err) = eval_res {
        context.restore_pre_propose_handles();
        if follow_dirty {
            let _ = flush_draft_context(context, "qwen4::draft::follow_rollback");
        }
        let _ = decoder
            .eval_and_quarantine_pending_tree_commit(seq, "qwen4::decoder::tree_commit_rollback");
        return Err(err);
    }
    // Follow `eval_arrays_with_context` with checked GPU stream sync whenever
    // deferred tree-commit writes were fused into CB #1: MLX's `array::wait()`
    // skips `error_.check()` if Metal's completion handler already signaled
    // the event, so a failed deferred KV/index/PLE command buffer could
    // otherwise escape detection and leave `finalize_paged_turn` with no
    // pending commit to check. Also fail closed if the paged KV adapter
    // already latched a GPU sync fault while this deferred commit had dirty
    // pool writes.
    let post_eval_err = if decoder.has_pending_tree_commit() {
        if let Err(err) =
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                "qwen4::solo_tree_propose_fused::sync",
            )
        {
            Some(err)
        } else if decoder.has_new_tree_commit_pool_fault() {
            Some(Error::from_reason(
                "paged KV adapter hit a GPU sync fault before solo tree propose commit",
            ))
        } else {
            None
        }
    } else {
        None
    };
    if let Some(err) = post_eval_err {
        let owners = decoder.pending_tree_commit_owners().to_vec();
        context.restore_pre_propose_handles();
        crate::array::synchronize();
        if let Some(adapter) = decoder.paged.as_mut() {
            adapter.discard_pending_pool_writes();
        }
        decoder.discard_pending_tree_commit();
        if owners.is_empty() {
            decoder.mark_tree_commit_failed(seq, err.reason.clone());
        } else {
            for owner in owners {
                decoder.mark_tree_commit_failed(owner, err.reason.clone());
            }
        }
        return Err(err);
    }
    // Clear pending tree-commit state and mark pool writes submitted ONLY
    // after both the fused eval AND checked GPU stream sync returned `Ok(())`.
    decoder.clear_pending_tree_commit_confirmed();
    let lattice = match draft.lattice_from_arrays(&cands, &scores, draft_slots) {
        Ok(lattice) => {
            context.clear_pre_propose_handles();
            lattice
        }
        Err(err) => {
            context.restore_pre_propose_handles();
            return Err(err);
        }
    };
    Ok((lattice, t_propose.elapsed()))
}

/// Consume a `MetalDecodeAhead` speculative DFlash2 lattice (and its fused
/// deferred target commit) kicked asynchronously during the previous cycle's
/// `commit_scheduled_solo_verify_tree_metal`, preserving fail-closed GPU
/// completion checking on the active stream.
fn consume_solo_tree_metal_decode_ahead(
    decoder: &mut Decoder,
    seq: SeqId,
    draft: &DFlash2Model,
    lookup: &TreeLookupQuery,
    mut ahead: MetalDecodeAhead,
) -> Result<(DraftLattice, Duration, SoloDecodeAheadMetricsGuard)> {
    if !lookup.proposals.is_empty() {
        let mut prefetch_tokens = Vec::with_capacity(lookup.proposals.len());
        for &tok in &lookup.proposals {
            if (tok as usize) < decoder.config.vocab_size {
                prefetch_tokens.push(tok);
            }
        }
        if !prefetch_tokens.is_empty() {
            let _ = decoder.prefetch_window_rows(&prefetch_tokens, &[], true);
        }
    }

    let t_wait = Instant::now();
    #[cfg(any(test, feature = "test-hooks"))]
    if let Err(err) = check_fail_solo_tree_propose() {
        let _ = decoder
            .eval_and_quarantine_pending_tree_commit(seq, "qwen4::decoder::tree_commit_rollback");
        return Err(err);
    }

    if let Err(err) = MxArray::eval_arrays_with_context(
        &[&ahead.cands, &ahead.scores],
        "qwen4::solo_tree_propose_fused",
    ) {
        if ahead.fused_pending_commit || decoder.has_pending_tree_commit() {
            let owners = decoder.pending_tree_commit_owners().to_vec();
            crate::array::synchronize();
            if let Some(adapter) = decoder.paged.as_mut() {
                adapter.discard_pending_pool_writes();
            }
            decoder.discard_pending_tree_commit();
            if owners.is_empty() {
                decoder.mark_tree_commit_failed(seq, err.reason.clone());
            } else {
                for owner in owners {
                    decoder.mark_tree_commit_failed(owner, err.reason.clone());
                }
            }
        }
        return Err(err);
    }

    let post_eval_err = if decoder.has_pending_tree_commit() {
        if let Err(err) =
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                "qwen4::solo_tree_propose_fused::sync",
            )
        {
            Some(err)
        } else if decoder.has_new_tree_commit_pool_fault() {
            Some(Error::from_reason(
                "paged KV adapter hit a GPU sync fault before solo tree propose commit",
            ))
        } else {
            None
        }
    } else {
        None
    };
    if let Some(err) = post_eval_err {
        let owners = decoder.pending_tree_commit_owners().to_vec();
        crate::array::synchronize();
        if let Some(adapter) = decoder.paged.as_mut() {
            adapter.discard_pending_pool_writes();
        }
        decoder.discard_pending_tree_commit();
        if owners.is_empty() {
            decoder.mark_tree_commit_failed(seq, err.reason.clone());
        } else {
            for owner in owners {
                decoder.mark_tree_commit_failed(owner, err.reason.clone());
            }
        }
        return Err(err);
    }
    decoder.clear_pending_tree_commit_confirmed();
    let lattice = draft.lattice_from_arrays(&ahead.cands, &ahead.scores, ahead.draft_slots)?;
    let build_elapsed = ahead.build_elapsed;
    let from_multi_lane = ahead.from_multi_lane;
    let live = Arc::clone(&ahead.live);
    ahead.consumed = true;
    let guard = SoloDecodeAheadMetricsGuard {
        live,
        build_elapsed,
        from_multi_lane,
        recorded: false,
    };
    Ok((lattice, build_elapsed + t_wait.elapsed(), guard))
}

/// Observe CB #1 propose wall time and compute `(fallback_cost_model,
/// primary_cost_model, primary_cap)` with lightweight early-width probing.
fn plan_metal_tree_cost(
    wave_cost_model: &mut super::cost_model::WaveCostModel,
    propose_ms: f64,
    anchor_pos: usize,
    effective_cap: usize,
    fixed_max_nodes: Option<usize>,
) -> (TreeCostModel, TreeCostModel, usize) {
    wave_cost_model.observe_propose(1, propose_ms);
    let tree_cost_model = wave_cost_model.tree_cost_model_for_ctx(anchor_pos);
    let explore_hint = if fixed_max_nodes.is_none()
        && !super::cost_model::WaveCostModel::tree_cost_model_has_env_override()
    {
        wave_cost_model.tree_explore_hint_for_ctx(effective_cap, anchor_pos)
    } else {
        super::cost_model::TreeExploreHint::None
    };
    let mut primary_cost_model = tree_cost_model;
    let primary_cap = match explore_hint {
        super::cost_model::TreeExploreHint::None => effective_cap,
        super::cost_model::TreeExploreHint::AtLeast(target) => {
            primary_cost_model.min_nodes =
                primary_cost_model.min_nodes.max(target.min(effective_cap));
            effective_cap
        }
        super::cost_model::TreeExploreHint::AtMost(target) => {
            effective_cap.min(target.max(primary_cost_model.min_nodes))
        }
    };
    (tree_cost_model, primary_cost_model, primary_cap)
}

/// Run Metal greedy verify tree with co-scheduled CB #4 (either fused
/// `lm_head_greedy` or `mask_suppressed_token` + `argmax(-1)` + `astype(Int32)`).
fn verify_metal_tree_greedy_exec(
    decoder: &mut Decoder,
    seq: SeqId,
    tree: &VerifyTree,
    suppressed_open_token: Option<u32>,
    capture_taps: bool,
    frontier_verified: bool,
) -> Result<(Vec<u32>, MetalTreeVerifyTicket, Duration)> {
    // Start offloaded async PLE BEFORE `metal_tree_device_views` uploads
    // device views and before `verify_tree_metal_inner_with_ple` runs KV setup.
    let prestarted_ple = decoder.begin_async_ple_tree(&tree.tokens, &tree.parent)?;
    let views = metal_tree_device_views(tree)?;
    let tree_len = tree.len();
    let use_fused_greedy = suppressed_open_token.is_none() && decoder.supports_lm_head_greedy();
    let t_verify = Instant::now();
    let (argmax_arr, mut ticket) = if use_fused_greedy {
        decoder.verify_tree_metal_inner_with_ple(
            seq,
            tree,
            &views,
            true,
            capture_taps,
            Some((
                |ids: &MxArray| {
                    if ids.dtype()? == DType::Int32 {
                        Ok(ids.clone())
                    } else {
                        ids.astype(DType::Int32)
                    }
                },
                "qwen4::solo_tree_greedy",
            )),
            prestarted_ple,
            frontier_verified,
        )?
    } else {
        decoder.verify_tree_metal_inner_with_ple(
            seq,
            tree,
            &views,
            false,
            capture_taps,
            Some((
                |logits: &MxArray| {
                    let masked = if let Some(open_id) = suppressed_open_token {
                        mask_suppressed_token(logits, open_id)?
                    } else {
                        logits.clone()
                    };
                    masked.argmax(-1, Some(false))?.astype(DType::Int32)
                },
                "qwen4::solo_tree_greedy",
            )),
            prestarted_ple,
            frontier_verified,
        )?
    };
    let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
        let raw = argmax_arr.to_int32()?;
        if raw.len() != tree_len {
            return Err(Error::from_reason(format!(
                "Qwen4 solo tree greedy argmax len {} != tree_len {tree_len}",
                raw.len()
            )));
        }
        Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
    })() {
        Ok(ids) => ids,
        Err(err) => {
            decoder.abort_tree_metal_checked(
                seq,
                tree_len,
                ticket.gdn_in_place_mutated,
                Some(ticket.start_fault_epoch),
                Some(&err.reason),
            );
            return Err(err);
        }
    };
    if let Err(err) = decoder.ensure_mutated_tree_gpu_completed(
        seq,
        &mut ticket,
        "qwen4::tree_verify_readback::sync",
    ) {
        decoder.abort_tree_metal_checked(
            seq,
            tree_len,
            true,
            Some(ticket.start_fault_epoch),
            Some(&err.reason),
        );
        return Err(err);
    }
    Ok((target_argmax, ticket, t_verify.elapsed()))
}

/// Run Metal 4-child Plackett-Luce sampled verify tree with `mask_suppressed_token`
/// and `submit_sampled_tree_rows` co-scheduled into CB #4 (eliminating CB #5 and
/// freeing `[T, 248320]` BF16 logits inside CB #4).
#[allow(clippy::too_many_arguments)]
fn verify_metal_tree_sampled_exec(
    decoder: &mut Decoder,
    seq: SeqId,
    sampled_tree: &SampledVerifyTree,
    sampling_cfg: SamplingConfig,
    suppressed_open_token: Option<u32>,
    capture_taps: bool,
    rng: &mut dyn rand::Rng,
    frontier_verified: bool,
) -> Result<(Vec<i32>, MetalTreeVerifyTicket, Duration)> {
    let prestarted_ple =
        decoder.begin_async_ple_tree(&sampled_tree.tree.tokens, &sampled_tree.tree.parent)?;
    let views = metal_tree_device_views(&sampled_tree.tree)?;
    let tree_len = sampled_tree.tree.len();
    let t_verify = Instant::now();
    let (drawn_arr, mut ticket) = decoder.verify_tree_metal_inner_with_ple(
        seq,
        &sampled_tree.tree,
        &views,
        false,
        capture_taps,
        Some((
            |logits: &MxArray| {
                let masked_logits = if let Some(open_id) = suppressed_open_token {
                    mask_suppressed_token(logits, open_id)?
                } else {
                    logits.clone()
                };
                submit_sampled_tree_rows(&masked_logits, sampled_tree, sampling_cfg, rng)
            },
            "qwen4::solo_sampled_tree_accept",
        )),
        prestarted_ple,
        frontier_verified,
    )?;
    let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
        let raw = drawn_arr.to_int32()?;
        if raw.len() != tree_len {
            return Err(Error::from_reason(format!(
                "Qwen4 solo sampled verify tree drawn len {} != tree_len {tree_len}",
                raw.len()
            )));
        }
        Ok(raw.as_ref().to_vec())
    })() {
        Ok(ids) => ids,
        Err(err) => {
            decoder.abort_tree_metal_checked(
                seq,
                tree_len,
                ticket.gdn_in_place_mutated,
                Some(ticket.start_fault_epoch),
                Some(&err.reason),
            );
            return Err(err);
        }
    };
    if let Err(err) = decoder.ensure_mutated_tree_gpu_completed(
        seq,
        &mut ticket,
        "qwen4::tree_verify_readback::sync",
    ) {
        decoder.abort_tree_metal_checked(
            seq,
            tree_len,
            true,
            Some(ticket.start_fault_epoch),
            Some(&err.reason),
        );
        return Err(err);
    }
    Ok((drawn_tokens, ticket, t_verify.elapsed()))
}

impl DraftStepper<'_> {
    /// Non-destructive optional KV reservation for Metal solo verify trees:
    /// checks whether `want` rows fit in the active `LayerKVPool` without
    /// evicting idle peers or triggering SSD KV migration.
    fn reserve_metal_tree_rows(&mut self, want: usize) -> bool {
        let Some(adapter) = self.decoder.paged.as_mut() else {
            return false;
        };
        if adapter.activate_request(self.seq).is_err() {
            return false;
        }
        adapter.reserve_rows(want as u32).is_ok()
    }

    /// 1-row linear greedy anchor verify fallback used when the final 1-row
    /// `BarrierKvReclaimer::ensure_kv_headroom` migrated this lane from
    /// `LayerKVPool` to `SsdKvPool` mid-cycle.
    fn verify_anchor_linear_ssd_greedy(
        &mut self,
        anchor: u32,
        position: usize,
        suppressed_open: Option<u32>,
        propose_us: u64,
    ) -> Result<DsparkTreeGreedyResult> {
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
            && position.saturating_add(1) > ssd_kv.max_tokens() as usize
        {
            return Err(Error::from_reason(
                "Qwen4 Metal draft greedy tree: SSD KV capacity exhausted",
            ));
        }
        let pre_state = self.decoder.snapshot();
        let t_verify = Instant::now();
        let use_fused_greedy = suppressed_open.is_none() && self.decoder.supports_lm_head_greedy();
        let (out_arr, states, next_tok) = if use_fused_greedy {
            let (argmax_arr, states) = self.decoder.verify_chunk_greedy(&[anchor])?;
            let tok_res = (|| -> Result<u32> {
                let raw = if argmax_arr.dtype()? == DType::Int32 {
                    argmax_arr.to_int32()?
                } else {
                    argmax_arr.astype(DType::Int32)?.to_int32()?
                };
                if raw.len() != 1 {
                    return Err(Error::from_reason(format!(
                        "Qwen4 SSD fallback greedy argmax len {} != 1",
                        raw.len()
                    )));
                }
                Ok(raw[0] as u32)
            })();
            match tok_res {
                Ok(tok) => (argmax_arr, states, tok),
                Err(err) => {
                    self.decoder.clear_ssd_kv_prefetch_history();
                    crate::array::synchronize();
                    let _ = self.decoder.take_hidden_taps();
                    if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                        let _ = ssd_kv.rollback_to_len(position);
                    }
                    self.decoder.restore_state(pre_state);
                    return Err(err);
                }
            }
        } else {
            let (logits, states) = self.decoder.verify_chunk(&[anchor])?;
            let tok_res = (|| -> Result<(MxArray, u32)> {
                let masked = if let Some(open_id) = suppressed_open {
                    mask_suppressed_token(&logits, open_id)?
                } else {
                    logits.clone()
                };
                let argmax_arr = masked.argmax(-1, Some(false))?.astype(DType::Int32)?;
                let raw = argmax_arr.to_int32()?;
                if raw.len() != 1 {
                    return Err(Error::from_reason(format!(
                        "Qwen4 SSD fallback greedy argmax len {} != 1",
                        raw.len()
                    )));
                }
                Ok((argmax_arr, raw[0] as u32))
            })();
            match tok_res {
                Ok((argmax_arr, tok)) => (argmax_arr, states, tok),
                Err(err) => {
                    self.decoder.clear_ssd_kv_prefetch_history();
                    crate::array::synchronize();
                    let _ = self.decoder.take_hidden_taps();
                    if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                        let _ = ssd_kv.rollback_to_len(position);
                    }
                    self.decoder.restore_state(pre_state);
                    return Err(err);
                }
            }
        };
        let verify_us = t_verify.elapsed().as_micros() as u64;
        self.tree_cycles += 1;
        self.tree_nodes_sum += 1;
        self.tree_accepted_sum += 1;
        self.tree_propose_us += propose_us;
        self.tree_verify_us += verify_us;
        self.verified = Some(Verified::States {
            position,
            tokens: vec![anchor],
            states,
            logits: out_arr,
            pre_state: Some(Box::new(pre_state)),
        });
        Ok(DsparkTreeGreedyResult {
            accepted_nodes: vec![0],
            emitted_tokens: vec![next_tok],
            is_contiguous_prefix: true,
            draft_count: 0,
            tree_nodes: 1,
            accepted_draft_count: 0,
        })
    }

    /// 1-row linear sampled anchor verify fallback used when the final 1-row
    /// `BarrierKvReclaimer::ensure_kv_headroom` migrated this lane from
    /// `LayerKVPool` to `SsdKvPool` mid-cycle.
    #[allow(clippy::too_many_arguments)]
    fn verify_anchor_linear_ssd_sampled(
        &mut self,
        anchor: u32,
        position: usize,
        ctx: &ActiveTreeVerifyContext,
        lattice: &DraftLattice,
        lookup: &TreeLookupQuery,
        temp_f32: f32,
        sampled_chain_rates: &SampledChainRates,
        propose_us: u64,
    ) -> Result<DsparkTreeGreedyResult> {
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
            && position.saturating_add(1) > ssd_kv.max_tokens() as usize
        {
            return Err(Error::from_reason(
                "Qwen4 Metal draft sampled tree: SSD KV capacity exhausted",
            ));
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(ctx.cycle_seed);
        let sampled_tree = build_sampled_verify_tree_with_budget_and_rates(
            anchor,
            lattice,
            lookup,
            1,
            temp_f32,
            &self.verify_budget,
            &self.lookup_acceptance,
            sampled_chain_rates,
            &mut rng,
        );
        let pre_state = self.decoder.snapshot();
        let t_verify = Instant::now();
        let (logits, states) = self.decoder.verify_chunk(&[anchor])?;
        let sampled_res = (|| -> Result<(MxArray, Vec<i32>)> {
            let masked_logits = if let Some(open_id) = ctx.suppressed_open_token {
                mask_suppressed_token(&logits, open_id)?
            } else {
                logits.clone()
            };
            let drawn_arr =
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, ctx.sampling, &mut rng)?;
            let raw = drawn_arr.to_int32()?;
            if raw.len() != 1 {
                return Err(Error::from_reason(format!(
                    "Qwen4 SSD fallback sampled drawn len {} != 1",
                    raw.len()
                )));
            }
            Ok((drawn_arr, raw.as_ref().to_vec()))
        })();
        let (drawn_arr, drawn_tokens) = match sampled_res {
            Ok(pair) => pair,
            Err(err) => {
                self.decoder.clear_ssd_kv_prefetch_history();
                crate::array::synchronize();
                let _ = self.decoder.take_hidden_taps();
                if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                    let _ = ssd_kv.rollback_to_len(position);
                }
                self.decoder.restore_state(pre_state);
                return Err(err);
            }
        };
        drop(logits);
        let verify_us = t_verify.elapsed().as_micros() as u64;
        let (walk, lookup_accepted) = match finalize_sampled_tree_walk(
            &sampled_tree.tree,
            &drawn_tokens,
            &ctx.stop_tokens,
            lookup,
            lattice,
            &mut self.verify_budget,
            &mut self.lookup_acceptance,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                self.decoder.clear_ssd_kv_prefetch_history();
                crate::array::synchronize();
                let _ = self.decoder.take_hidden_taps();
                if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                    let _ = ssd_kv.rollback_to_len(position);
                }
                self.decoder.restore_state(pre_state);
                return Err(err);
            }
        };
        self.tree_lookup_accepted += lookup_accepted;
        self.tree_cycles += 1;
        self.tree_nodes_sum += 1;
        self.tree_accepted_sum += walk.emitted_tokens.len();
        self.tree_propose_us += propose_us;
        self.tree_verify_us += verify_us;
        self.verified = Some(Verified::States {
            position,
            tokens: vec![anchor],
            states,
            logits: drawn_arr,
            pre_state: Some(Box::new(pre_state)),
        });
        Ok(DsparkTreeGreedyResult {
            accepted_nodes: walk.accepted_nodes,
            emitted_tokens: walk.emitted_tokens,
            is_contiguous_prefix: walk.is_contiguous_prefix,
            draft_count: 0,
            tree_nodes: 1,
            accepted_draft_count: 0,
        })
    }

    pub(super) fn verify_tree_metal_impl(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DsparkTreeGreedyResult> {
        if self.verified.is_some() {
            return Err(Error::from_reason(
                "Qwen4 draft: the last verify was not committed",
            ));
        }
        if self.tree_verify_blocked_by_ssd_kv() || !self.decoder.positions.is_empty() {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree is not active on this stepper",
            ));
        }
        self.decoder.check_tree_commit_failed(self.seq)?;
        let position = self.decoder.history.len();
        let avail_window = self
            .decoder
            .context_window
            .min(self.effective_context)
            .saturating_sub(position);
        if avail_window == 0 {
            return Err(Error::from_reason(
                "Qwen4 Metal verify tree: context window exhausted",
            ));
        }

        // 1. Lazily follow deferred Metal taps into `self.context`.
        let mut follow_dirty = false;
        let passes = std::mem::take(&mut self.pending_metal_taps);
        if !passes.is_empty() || usize::try_from(self.context.logical_len()).ok() != Some(position)
        {
            if let Err(err) =
                follow_history_lazy(self.draft, self.context, &passes, &self.decoder.history)
            {
                let _ = flush_draft_context(self.context, "qwen4::draft::follow_rollback");
                let _ = self.decoder.eval_and_quarantine_pending_tree_commit(
                    self.seq,
                    "qwen4::decoder::tree_commit_rollback",
                );
                return Err(err);
            }
            follow_dirty = true;
        }
        if usize::try_from(self.context.logical_len()).ok() != Some(position) {
            let flush_res = if follow_dirty {
                flush_draft_context(self.context, "qwen4::draft::follow_rollback")
            } else {
                Ok(())
            };
            self.decoder.eval_and_quarantine_pending_tree_commit(
                self.seq,
                "qwen4::decoder::tree_commit_rollback",
            )?;
            flush_res?;
            return Err(Error::from_reason(format!(
                "Qwen4 Metal draft tree: context ends at {}, target at {position}",
                self.context.logical_len()
            )));
        }

        // 2. Sync SAM lookup index from `self.decoder.history` + `anchor` if
        //    empty or behind (handles `<4`-token post-image transition where
        //    `observe_emitted_tokens` was skipped while `positions` was active).
        let lookup_enabled = self.lookup_enabled && metal_tree_lookup_enabled();
        if lookup_enabled {
            self.lookup_index
                .sync_history_with_anchor(&self.decoder.history, anchor);
        }
        let lookup = prepare_tree_lookup(&self.lookup_index, lookup_enabled, max_depth);

        let cap = max_nodes
            .min(max_depth.saturating_add(1))
            .min(avail_window)
            .clamp(1, MAX_TREE_NODES);
        let fixed_max_nodes = self.tree_fixed_max_nodes;
        let effective_cap = match fixed_max_nodes {
            Some(fixed) => cap.min(fixed).max(1),
            None => cap,
        };

        // 3. Fused CB #1 (`solo_tree_propose_fused`).
        self.metal_tree_used = true;
        let draft_slots = self.draft.config.block_size.max(1);
        let (lattice, propose_elapsed) = propose_solo_tree_metal_fused(
            self.decoder,
            self.seq,
            self.draft,
            self.context,
            anchor,
            draft_slots,
            &lookup,
            follow_dirty,
        )?;
        let propose_ms = propose_elapsed.as_secs_f64() * 1e3;
        let propose_us = propose_elapsed.as_micros() as u64;

        // 4. Live-calibrated context-bucketed cost model + early width probe.
        let (tree_cost_model, primary_cost_model, primary_cap) = plan_metal_tree_cost(
            &mut self.wave_cost_model,
            propose_ms,
            position,
            effective_cap,
            fixed_max_nodes,
        );
        self.tree_cost_model = tree_cost_model;
        let primary_cost_opt = fixed_max_nodes.is_none().then_some(&primary_cost_model);
        let cost_opt = fixed_max_nodes.is_none().then_some(&tree_cost_model);

        let active_ctx = active_tree_verify_context();
        let is_sampled = active_ctx.as_ref().is_some_and(|ctx| ctx.is_sampled);
        let suppressed_open = active_ctx
            .as_ref()
            .and_then(|ctx| ctx.suppressed_open_token);

        if !is_sampled {
            // Greedy Metal solo verify tree.
            let mut tree = if let Some(cost) = primary_cost_opt {
                build_verify_tree_cost_aware(
                    anchor,
                    &lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    primary_cap,
                    Some(lookup.eff_max_depth),
                    false,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                    cost,
                )
            } else {
                build_verify_tree(
                    anchor,
                    &lattice,
                    &lookup.proposals,
                    lookup.match_len,
                    primary_cap,
                    Some(lookup.eff_max_depth),
                    false,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                )
            };
            let mut reserved = self.reserve_metal_tree_rows(tree.len());
            if !reserved && tree.len() > 1 {
                for fallback_cap in [8usize, 4, 1] {
                    if fallback_cap >= tree.len() {
                        continue;
                    }
                    let c_cap = effective_cap.min(fallback_cap);
                    let rebuilt = if let Some(cost) = cost_opt {
                        build_verify_tree_cost_aware(
                            anchor,
                            &lattice,
                            &lookup.proposals,
                            lookup.match_len,
                            c_cap,
                            Some(lookup.eff_max_depth),
                            false,
                            &self.verify_budget,
                            &self.lookup_acceptance,
                            cost,
                        )
                    } else {
                        build_verify_tree(
                            anchor,
                            &lattice,
                            &lookup.proposals,
                            lookup.match_len,
                            c_cap,
                            Some(lookup.eff_max_depth),
                            false,
                            &self.verify_budget,
                            &self.lookup_acceptance,
                        )
                    };
                    if rebuilt.len() >= tree.len() {
                        continue;
                    }
                    tree = rebuilt;
                    reserved = self.reserve_metal_tree_rows(tree.len());
                    if reserved {
                        break;
                    }
                }
            }
            if !reserved {
                if let Some(barrier) = self.barrier.as_mut() {
                    barrier.ensure_kv_headroom(self.decoder, position.saturating_add(1))?;
                }
                if self.decoder.paged.is_some() {
                    if self.reserve_metal_tree_rows(1) {
                        tree = VerifyTree::from_chain(&[anchor])?;
                        reserved = true;
                    }
                } else if self.decoder.ssd_kv.is_some() {
                    return self.verify_anchor_linear_ssd_greedy(
                        anchor,
                        position,
                        suppressed_open,
                        propose_us,
                    );
                }
            }
            if !reserved {
                return Err(Error::from_reason(
                    "Qwen4 Metal draft greedy tree: paged KV pool has no headroom",
                ));
            }

            let tree_len = tree.len();
            let (target_argmax, ticket, verify_elapsed) = verify_metal_tree_greedy_exec(
                self.decoder,
                self.seq,
                &tree,
                suppressed_open,
                true,
                false,
            )?;
            let verify_ms = verify_elapsed.as_secs_f64() * 1e3;
            let verify_us = verify_elapsed.as_micros() as u64;
            if tree_len <= super::cost_model::MAX_WAVE_ROWS {
                self.wave_cost_model
                    .observe_verify_ctx(1, tree_len, verify_ms, position);
            }

            let (walk, lookup_accepted) = finalize_tree_greedy_walk(
                &tree,
                &target_argmax,
                &lookup,
                TreeLookupSource::Lattice(&lattice),
                &mut self.verify_budget,
                &mut self.lookup_acceptance,
            );
            self.tree_lookup_accepted += lookup_accepted;
            let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
            self.tree_cycles += 1;
            self.tree_nodes_sum += tree_len;
            self.tree_accepted_sum += walk.emitted_tokens.len();
            self.tree_propose_us += propose_us;
            self.tree_verify_us += verify_us;
            self.verified = Some(Verified::TreeMetal {
                position,
                tree_len,
                ticket,
            });
            return Ok(DsparkTreeGreedyResult {
                accepted_nodes: walk.accepted_nodes,
                emitted_tokens: walk.emitted_tokens,
                is_contiguous_prefix: walk.is_contiguous_prefix,
                draft_count,
                tree_nodes: tree_len,
                accepted_draft_count,
            });
        }

        // Exact 4-child Plackett-Luce sampled Metal solo verify tree.
        let ctx = active_ctx.ok_or_else(|| {
            Error::from_reason("Qwen4 Metal sampled verify tree missing active context")
        })?;
        let temp_f32 = ctx.sampling.temperature.unwrap_or(1.0) as f32;
        let sampled_chain_rates = precompute_sampled_chain_rates(
            &lattice,
            &lookup,
            primary_cap.max(effective_cap),
            &self.lookup_acceptance,
        );
        let mut planned_nodes = plan_sampled_verify_tree_size_with_rates(
            anchor,
            &lattice,
            &lookup,
            primary_cap,
            temp_f32,
            &self.verify_budget,
            &self.lookup_acceptance,
            primary_cost_opt,
            &sampled_chain_rates,
        );
        let mut reserved = self.reserve_metal_tree_rows(planned_nodes);
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = plan_sampled_verify_tree_size_with_rates(
                    anchor,
                    &lattice,
                    &lookup,
                    effective_cap.min(fallback_cap),
                    temp_f32,
                    &self.verify_budget,
                    &self.lookup_acceptance,
                    cost_opt,
                    &sampled_chain_rates,
                );
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                reserved = self.reserve_metal_tree_rows(planned_nodes);
                if reserved {
                    break;
                }
            }
        }
        if !reserved {
            if let Some(barrier) = self.barrier.as_mut() {
                barrier.ensure_kv_headroom(self.decoder, position.saturating_add(1))?;
            }
            if self.decoder.paged.is_some() {
                if self.reserve_metal_tree_rows(1) {
                    planned_nodes = 1;
                    reserved = true;
                }
            } else if self.decoder.ssd_kv.is_some() {
                return self.verify_anchor_linear_ssd_sampled(
                    anchor,
                    position,
                    &ctx,
                    &lattice,
                    &lookup,
                    temp_f32,
                    &sampled_chain_rates,
                    propose_us,
                );
            }
        }
        if !reserved {
            return Err(Error::from_reason(
                "Qwen4 Metal draft sampled tree: paged KV pool has no headroom",
            ));
        }

        // Seed RNG AFTER deterministic size planning & KV reservation.
        let mut rng = rand::rngs::StdRng::seed_from_u64(ctx.cycle_seed);
        let sampled_tree = build_sampled_verify_tree_with_budget_and_rates(
            anchor,
            &lattice,
            &lookup,
            planned_nodes,
            temp_f32,
            &self.verify_budget,
            &self.lookup_acceptance,
            &sampled_chain_rates,
            &mut rng,
        );
        if sampled_tree.tree.len() > planned_nodes {
            return Err(Error::from_reason(format!(
                "Qwen4 Metal sampled verify tree exceeded reserved budget: {} > {planned_nodes}",
                sampled_tree.tree.len()
            )));
        }

        let tree_len = sampled_tree.tree.len();
        let (drawn_tokens, ticket, verify_elapsed) = verify_metal_tree_sampled_exec(
            self.decoder,
            self.seq,
            &sampled_tree,
            ctx.sampling,
            ctx.suppressed_open_token,
            true,
            &mut rng,
            false,
        )?;
        let verify_ms = verify_elapsed.as_secs_f64() * 1e3;
        let verify_us = verify_elapsed.as_micros() as u64;
        if tree_len <= super::cost_model::MAX_WAVE_ROWS {
            self.wave_cost_model
                .observe_verify_ctx(1, tree_len, verify_ms, position);
        }

        let (walk, lookup_accepted) = match finalize_sampled_tree_walk(
            &sampled_tree.tree,
            &drawn_tokens,
            &ctx.stop_tokens,
            &lookup,
            &lattice,
            &mut self.verify_budget,
            &mut self.lookup_acceptance,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                self.decoder.abort_tree_metal_checked(
                    self.seq,
                    tree_len,
                    ticket.gdn_in_place_mutated,
                    Some(ticket.start_fault_epoch),
                    Some(&err.reason),
                );
                return Err(err);
            }
        };
        self.tree_lookup_accepted += lookup_accepted;
        let draft_count = sampled_tree
            .tree
            .depth
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        self.tree_cycles += 1;
        self.tree_nodes_sum += tree_len;
        self.tree_accepted_sum += walk.emitted_tokens.len();
        self.tree_propose_us += propose_us;
        self.tree_verify_us += verify_us;
        self.verified = Some(Verified::TreeMetal {
            position,
            tree_len,
            ticket,
        });
        Ok(DsparkTreeGreedyResult {
            accepted_nodes: walk.accepted_nodes,
            emitted_tokens: walk.emitted_tokens,
            is_contiguous_prefix: walk.is_contiguous_prefix,
            draft_count,
            tree_nodes: tree_len,
            accepted_draft_count,
        })
    }

    pub(super) fn commit_tree_metal_impl(
        &mut self,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<()> {
        let verified = self
            .verified
            .take()
            .ok_or_else(|| Error::from_reason("Qwen4 draft tree commit has no verify"))?;
        let Verified::TreeMetal {
            position,
            tree_len,
            ticket,
        } = verified
        else {
            return Err(Error::from_reason(
                "Qwen4 draft Metal tree commit called on a non-Metal verify",
            ));
        };
        if accepted_nodes.is_empty() {
            self.decoder.abort_tree_metal_checked(
                self.seq,
                tree_len,
                ticket.gdn_in_place_mutated,
                Some(ticket.start_fault_epoch),
                None,
            );
            return Ok(());
        }
        if !is_contiguous_prefix {
            self.tree_noncontig_commits += 1;
        }
        let accepted_taps = self.decoder.commit_tree_metal_deferred(
            self.seq,
            position,
            tree_len,
            ticket,
            accepted_nodes,
            is_contiguous_prefix,
        )?;
        self.context.clear_pre_propose_handles();
        if let Some(taps) = accepted_taps {
            push_bounded_taps(
                &mut self.pending_metal_taps,
                vec![taps],
                ring_rows(self.draft),
            );
        }
        Ok(())
    }
}

impl Inner {
    fn seq_has_active_media_positions(&self, seq: SeqId) -> bool {
        if self.active_seq == Some(seq) {
            !self.decoder.positions.is_empty()
        } else if let Some(state) = self.rows.get(&seq) {
            !state.positions.is_empty()
        } else {
            true
        }
    }

    /// Attempt one scheduled solo Metal verify-tree cycle (`T <= 16`, +SAM
    /// prompt lookup, greedy OR unbiased 4-child Plackett-Luce sampled tree).
    ///
    /// Returns `Ok(None)` BEFORE touching `req.rng` or KV state whenever any
    /// precondition misses, falling straight through to the 1D M=8 wave.
    pub fn try_verify_scheduled_solo_tree_metal(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        // 1. Check all preconditions BEFORE mutating RNG or KV state.
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0);
        let penalties_no_op = req.params.repetition_penalty == 1.0
            && req.params.presence_penalty == 0.0
            && req.params.frequency_penalty == 0.0;
        let is_greedy = is_greedy_temperature(temperature) && penalties_no_op;
        let is_sampled =
            !is_greedy_temperature(temperature) && sampled_tree_params_supported(req.params);

        let precondition = (|| -> Option<(Arc<DFlash2Model>, usize)> {
            if self.mtp.has_any_pending() || self.exclusive_turn {
                return None;
            }
            if req.max_nodes < 2 || req.max_depth < 1 || (!is_greedy && !is_sampled) {
                return None;
            }
            if !self.decoder.metal_tree_capable() || self.seq_has_active_media_positions(req.seq_id)
            {
                return None;
            }
            let slot = self.draft.as_ref()?;
            #[cfg(any(test, feature = "test-hooks"))]
            if slot.forced.is_some()
                || slot.drawn.is_some()
                || slot.drawn_once.is_some()
                || slot.capture_context
                || slot.fail_at.is_some()
                || slot.confidence.is_some()
            {
                return None;
            }
            let draft_slots = slot.model.config.block_size.max(1);
            let min_tree_depth = draft_slots.min(DRAFT_VERIFY_ROWS - 1);
            if req.params.mtp_depth < min_tree_depth || !slot.is_drafting(req.seq_id) {
                return None;
            }
            if slot.pending_multi_lane_tree_metal.is_some()
                || slot
                    .lanes
                    .get(&req.seq_id)
                    .is_some_and(|l| l.open_tree.is_some())
            {
                return None;
            }
            let history_len = self.seq_history(req.seq_id).map(<[u32]>::len);
            if history_len != Some(req.first_position as usize) {
                return None;
            }
            Some((Arc::clone(&slot.model), draft_slots))
        })();
        let Some((model, draft_slots)) = precondition else {
            if let Some(slot) = self.draft.as_mut() {
                slot.clear_multi_lane_decode_ahead_for(req.seq_id);
                if let Some(lane) = slot.lanes.get_mut(&req.seq_id) {
                    lane.metal_decode_ahead = None;
                }
            }
            if self.decoder.has_pending_tree_commit()
                && !self.decoder.pending_tree_commit_only_owner(req.seq_id)
            {
                self.confirm_pending_tree_commit_for_peer(
                    Some(req.seq_id),
                    "qwen4::decoder::solo_tree_fallback",
                )?;
            } else {
                self.decoder
                    .flush_pending_tree_commit("qwen4::decoder::solo_tree_fallback")?;
            }
            return Ok(None);
        };

        if let Err(err) = self.decoder.check_tree_commit_failed(req.seq_id) {
            if let Some(slot) = self.draft.as_mut() {
                slot.clear_multi_lane_decode_ahead_for(req.seq_id);
            }
            return Err(err);
        }
        // Confirm any peer-owned pending Metal tree commit (e.g. paused prior
        // multi-lane owners) on the active GPU stream BEFORE constructing this
        // solo proposal so a prior peer's GPU fault quarantines its owners
        // without failing an innocent healthy solo turn; preserve the zero-sync
        // fused CB #1 path whenever `req.seq_id` is the sole owner!
        let mut peer_commit_confirmed_ok = true;
        if self.decoder.has_pending_tree_commit()
            && !self.decoder.pending_tree_commit_only_owner(req.seq_id)
        {
            let wait_started = Instant::now();
            match self.confirm_pending_tree_commit_for_peer_active_stream(
                Some(req.seq_id),
                "qwen4::decoder::solo_tree_entry",
            ) {
                Ok(confirmed) => {
                    self.decoder
                        .weights
                        .live
                        .record_tree_commit_wait(wait_started.elapsed());
                    peer_commit_confirmed_ok = confirmed;
                }
                Err(err) => {
                    self.decoder
                        .weights
                        .live
                        .record_tree_commit_wait(wait_started.elapsed());
                    if let Some(slot) = self.draft.as_mut() {
                        slot.metal_multi_lane_decode_ahead = None;
                    }
                    return Err(err);
                }
            }
        }
        // Multi -> Solo DecodeAhead handoff: if the prior multi-lane wave
        // already prefetched `(cands, scores)` for `req.seq_id` and its GPU
        // commit confirmed cleanly (or `req.seq_id` is still the sole owner),
        // promote that entry into `lane.metal_decode_ahead` instead of throwing
        // it away and re-running synchronous DFlash2 propose.
        if let Some(slot) = self.draft.as_mut() {
            if !peer_commit_confirmed_ok {
                slot.metal_multi_lane_decode_ahead = None;
            } else if slot.lanes.contains_key(&req.seq_id) {
                let promoted = slot
                    .metal_multi_lane_decode_ahead
                    .as_mut()
                    .and_then(|ahead| {
                        let remaining_before = ahead.entries.len() as u32;
                        let entry = ahead.entries.remove(&req.seq_id)?;
                        let empty_after = ahead.entries.is_empty();
                        let share = if empty_after || remaining_before <= 1 {
                            std::mem::take(&mut ahead.build_elapsed)
                        } else {
                            let s = ahead.build_elapsed / remaining_before;
                            ahead.build_elapsed = ahead.build_elapsed.saturating_sub(s);
                            s
                        };
                        if empty_after {
                            ahead.consumed = true;
                        }
                        let promoted = MetalDecodeAhead {
                            anchor: entry.anchor,
                            committed: entry.committed,
                            draft_slots: ahead.draft_slots,
                            cands: entry.cands,
                            scores: entry.scores,
                            fused_pending_commit: self.decoder.has_pending_tree_commit(),
                            cache_salt: entry.cache_salt,
                            lookup_synced_len: entry.lookup_synced_len,
                            lookup_tail_len: entry.lookup_tail_len,
                            frontier_verified: entry.frontier_verified,
                            context_history_verified: entry.context_history_verified,
                            build_elapsed: share,
                            live: Arc::clone(&ahead.live),
                            from_multi_lane: true,
                            consumed: false,
                        };
                        Some((promoted, empty_after))
                    });
                if let Some((promoted, empty_after)) = promoted {
                    if empty_after {
                        slot.metal_multi_lane_decode_ahead = None;
                    }
                    if let Some(lane) = slot.lanes.get_mut(&req.seq_id) {
                        lane.metal_decode_ahead = Some(promoted);
                    }
                }
            }
        }
        let fixed_max_nodes = metal_tree_fixed_max_nodes();
        let lookup_enabled = metal_tree_lookup_enabled();

        // 2. Activate sequence, sync pending taps lazily into DFlash2 context, and sync SAM.
        if self.active_seq == Some(req.seq_id) {
            self.drain_active_taps_to_lane(req.seq_id);
        }
        self.activate_paged_seq(req.seq_id)?;
        let anchor_pos = self.decoder.history.len();
        if anchor_pos != req.first_position as usize {
            if let Some(slot) = self.draft.as_mut()
                && let Some(lane) = slot.lanes.get_mut(&req.seq_id)
            {
                lane.metal_decode_ahead = None;
            }
            self.decoder
                .flush_pending_tree_commit("qwen4::decoder::solo_tree_fallback")?;
            return Ok(None);
        }

        let seq_salt = self.resolved_seq_cache_salt(req.seq_id, Some(req.params.cache_salt));
        let mut follow_dirty = false;
        let lookup = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            lane.pre_propose_rollback = None;
            let passes = std::mem::take(&mut lane.pending_taps);
            if !passes.is_empty()
                || usize::try_from(lane.context.logical_len()).ok() != Some(anchor_pos)
            {
                lane.metal_decode_ahead = None;
                if let Err(err) =
                    follow_history_lazy(&model, &mut lane.context, &passes, &self.decoder.history)
                {
                    let _ = flush_draft_context(&lane.context, "qwen4::draft::follow_rollback");
                    let _ = self
                        .decoder
                        .flush_pending_tree_commit("qwen4::decoder::tree_commit_rollback");
                    return Err(err);
                }
                follow_dirty = true;
            }
            if usize::try_from(lane.context.logical_len()).ok() != Some(anchor_pos) {
                lane.metal_decode_ahead = None;
                if follow_dirty {
                    flush_draft_context(&lane.context, "qwen4::draft::follow_rollback")?;
                }
                self.decoder
                    .flush_pending_tree_commit("qwen4::decoder::tree_commit_rollback")?;
                return Ok(None);
            }
            let lookup_already_synced = lookup_enabled
                && !follow_dirty
                && lane.lookup_cache_salt == seq_salt
                && lane.lookup_index.total_len() == req.token_history.len()
                && lane.metal_decode_ahead.as_ref().is_some_and(|ahead| {
                    ahead.anchor == req.anchor
                        && ahead.committed == anchor_pos
                        && ahead.cache_salt == seq_salt
                        && ahead.lookup_synced_len == Some(req.token_history.len())
                        && {
                            let lt = lane.lookup_index.tokens();
                            let ht = req.token_history;
                            let tail = ahead.lookup_tail_len.min(lt.len()).min(ht.len());
                            tail > 0 && lt[lt.len() - tail..] == ht[ht.len() - tail..]
                        }
                });
            if lookup_enabled && !lookup_already_synced {
                slot.adopt_matching_idle_lookup(req.seq_id, req.token_history, seq_salt);
            }
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            if lookup_enabled && !lookup_already_synced {
                lane.lookup_index.sync_history(req.token_history);
            }
            prepare_tree_lookup(&lane.lookup_index, lookup_enabled, req.max_depth)
        };

        let cap = req
            .max_nodes
            .min(req.max_depth.saturating_add(1))
            .clamp(1, MAX_TREE_NODES);
        let effective_cap = match fixed_max_nodes {
            Some(fixed) => cap.min(fixed).max(1),
            None => cap,
        };

        // 3. Consume `MetalDecodeAhead` prefetched during the previous cycle's
        //    commit when `(anchor, anchor_pos, draft_slots)` match, or fall
        //    back to fused CB #1 (`propose_solo_tree_metal_fused`).
        let (
            lattice,
            propose_elapsed,
            mut ahead_metrics_guard,
            frontier_verified,
            context_history_verified,
        ) = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            let matched_ahead = lane.metal_decode_ahead.take().filter(|ahead| {
                !follow_dirty
                    && ahead.anchor == req.anchor
                    && ahead.committed == anchor_pos
                    && ahead.draft_slots == draft_slots
            });
            if let Some(ahead) = matched_ahead {
                let fv = ahead.frontier_verified;
                let chv = ahead.context_history_verified;
                let (lattice, elapsed, guard) = consume_solo_tree_metal_decode_ahead(
                    &mut self.decoder,
                    req.seq_id,
                    &model,
                    &lookup,
                    ahead,
                )?;
                (lattice, elapsed, Some(guard), fv, chv)
            } else {
                let (lattice, elapsed) = propose_solo_tree_metal_fused(
                    &mut self.decoder,
                    req.seq_id,
                    &model,
                    &mut lane.context,
                    req.anchor,
                    draft_slots,
                    &lookup,
                    follow_dirty,
                )?;
                (lattice, elapsed, None, false, false)
            }
        };
        let propose_ms = propose_elapsed.as_secs_f64() * 1e3;
        // 4. Deterministic tree sizing + KV lookahead reservation BEFORE RNG draws.
        // Apply lightweight early-width probe hint (if any) on the primary sizing
        // attempt while keeping the un-nudged `tree_cost_model` for KV-pressure
        // fallback retries so memory pressure can always shrink cleanly.
        let (tree_cost_model, primary_cost_model, primary_cap) = {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            plan_metal_tree_cost(
                &mut slot.cost_model,
                propose_ms,
                anchor_pos,
                effective_cap,
                fixed_max_nodes,
            )
        };
        let primary_cost_opt = fixed_max_nodes.is_none().then_some(&primary_cost_model);
        let cost_opt = fixed_max_nodes.is_none().then_some(&tree_cost_model);

        if is_greedy {
            let mut tree = {
                let slot = self
                    .draft
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
                let lane = slot
                    .lanes
                    .get(&req.seq_id)
                    .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
                if let Some(cost) = primary_cost_opt {
                    build_verify_tree_cost_aware(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        primary_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &slot.verify_budget,
                        &lane.lookup_acceptance,
                        cost,
                    )
                } else {
                    build_verify_tree(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        primary_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &slot.verify_budget,
                        &lane.lookup_acceptance,
                    )
                }
            };
            let mut reserved = self.reserve_scheduled_speculation(req.seq_id, tree.len())?;
            if !reserved && tree.len() > 1 {
                for fallback_cap in [8usize, 4, 1] {
                    if fallback_cap >= tree.len() {
                        continue;
                    }
                    let rebuilt =
                        {
                            let slot = self.draft.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 solo tree lost draft slot")
                            })?;
                            let lane = slot.lanes.get(&req.seq_id).ok_or_else(|| {
                                Error::from_reason("Qwen4 solo tree lost draft lane")
                            })?;
                            let c_cap = effective_cap.min(fallback_cap);
                            if let Some(cost) = cost_opt {
                                build_verify_tree_cost_aware(
                                    req.anchor,
                                    &lattice,
                                    &lookup.proposals,
                                    lookup.match_len,
                                    c_cap,
                                    Some(lookup.eff_max_depth),
                                    false,
                                    &slot.verify_budget,
                                    &lane.lookup_acceptance,
                                    cost,
                                )
                            } else {
                                build_verify_tree(
                                    req.anchor,
                                    &lattice,
                                    &lookup.proposals,
                                    lookup.match_len,
                                    c_cap,
                                    Some(lookup.eff_max_depth),
                                    false,
                                    &slot.verify_budget,
                                    &lane.lookup_acceptance,
                                )
                            }
                        };
                    if rebuilt.len() >= tree.len() {
                        continue;
                    }
                    tree = rebuilt;
                    reserved = self.reserve_scheduled_speculation(req.seq_id, tree.len())?;
                    if reserved {
                        break;
                    }
                }
            }
            if !reserved {
                return Ok(None);
            }

            let tree_len = tree.len();
            let capture_taps = self.decoder.hidden_tap_layers().is_some();
            let (target_argmax, ticket, verify_elapsed) = verify_metal_tree_greedy_exec(
                &mut self.decoder,
                req.seq_id,
                &tree,
                req.suppressed_open_token,
                capture_taps,
                frontier_verified,
            )?;
            let verify_ms = verify_elapsed.as_secs_f64() * 1e3;
            let verify_forward_ms = ticket.verify_forward.as_secs_f64() * 1e3;
            let verify_eval_ms = ticket.verify_eval.as_secs_f64() * 1e3;

            let Some(slot) = self.draft.as_mut() else {
                self.decoder.abort_tree_metal_checked(
                    req.seq_id,
                    tree_len,
                    ticket.gdn_in_place_mutated,
                    Some(ticket.start_fault_epoch),
                    Some("Qwen4 solo tree lost draft slot"),
                );
                return Err(Error::from_reason("Qwen4 solo tree lost draft slot"));
            };
            if tree_len <= super::cost_model::MAX_WAVE_ROWS {
                slot.cost_model
                    .observe_verify_ctx(1, tree_len, verify_ms, anchor_pos);
            }
            let Some(lane) = slot.lanes.get_mut(&req.seq_id) else {
                self.decoder.abort_tree_metal_checked(
                    req.seq_id,
                    tree_len,
                    ticket.gdn_in_place_mutated,
                    Some(ticket.start_fault_epoch),
                    Some("Qwen4 solo tree lost draft lane"),
                );
                return Err(Error::from_reason("Qwen4 solo tree lost draft lane"));
            };
            let (walk, _lookup_accepted) = finalize_tree_greedy_walk(
                &tree,
                &target_argmax,
                &lookup,
                TreeLookupSource::Lattice(&lattice),
                &mut slot.verify_budget,
                &mut lane.lookup_acceptance,
            );
            let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
            lane.open_tree = Some(OpenMetalSoloTree {
                anchor_pos,
                tree_len,
                ticket,
                context_history_verified,
            });
            self.decoder.weights.live.record_solo_tree(
                tree_len,
                propose_ms,
                verify_ms,
                verify_forward_ms,
                verify_eval_ms,
            );
            if let Some(ref mut guard) = ahead_metrics_guard {
                guard.disarm();
            }
            return Ok(Some(ScheduledSoloTreeVerifyResult {
                tree: DsparkTreeGreedyResult {
                    emitted_tokens: walk.emitted_tokens,
                    accepted_nodes: walk.accepted_nodes,
                    is_contiguous_prefix: walk.is_contiguous_prefix,
                    draft_count,
                    tree_nodes: tree_len,
                    accepted_draft_count,
                },
                trailing_empty_row_error: None,
            }));
        }

        // Exact 4-child sampled Plackett-Luce tree path.
        let temp_f32 = temperature as f32;
        let sampled_chain_rates = {
            let slot = self
                .draft
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            precompute_sampled_chain_rates(
                &lattice,
                &lookup,
                primary_cap.max(effective_cap),
                &lane.lookup_acceptance,
            )
        };
        let mut planned_nodes = {
            let slot = self
                .draft
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            plan_sampled_verify_tree_size_with_rates(
                req.anchor,
                &lattice,
                &lookup,
                primary_cap,
                temp_f32,
                &slot.verify_budget,
                &lane.lookup_acceptance,
                primary_cost_opt,
                &sampled_chain_rates,
            )
        };
        let mut reserved = self.reserve_scheduled_speculation(req.seq_id, planned_nodes)?;
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = {
                    let slot = self
                        .draft
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
                    let lane = slot
                        .lanes
                        .get(&req.seq_id)
                        .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
                    plan_sampled_verify_tree_size_with_rates(
                        req.anchor,
                        &lattice,
                        &lookup,
                        effective_cap.min(fallback_cap),
                        temp_f32,
                        &slot.verify_budget,
                        &lane.lookup_acceptance,
                        cost_opt,
                        &sampled_chain_rates,
                    )
                };
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                reserved = self.reserve_scheduled_speculation(req.seq_id, planned_nodes)?;
                if reserved {
                    break;
                }
            }
        }
        if !reserved {
            return Ok(None);
        }

        // Build unbiased 4-child sampled verify tree with `req.rng` AFTER reservation.
        let sampled_tree = {
            let slot = self
                .draft
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            let lane = slot
                .lanes
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            build_sampled_verify_tree_with_budget_and_rates(
                req.anchor,
                &lattice,
                &lookup,
                planned_nodes,
                temp_f32,
                &slot.verify_budget,
                &lane.lookup_acceptance,
                &sampled_chain_rates,
                req.rng,
            )
        };
        if sampled_tree.tree.len() > planned_nodes {
            return Err(Error::from_reason(format!(
                "Qwen4 solo sampled verify tree exceeded reserved budget: {} > {planned_nodes}",
                sampled_tree.tree.len()
            )));
        }

        let tree_len = sampled_tree.tree.len();
        let capture_taps = self.decoder.hidden_tap_layers().is_some();
        let (drawn_tokens, ticket, verify_elapsed) = verify_metal_tree_sampled_exec(
            &mut self.decoder,
            req.seq_id,
            &sampled_tree,
            sampling_cfg,
            req.suppressed_open_token,
            capture_taps,
            req.rng,
            frontier_verified,
        )?;
        let verify_ms = verify_elapsed.as_secs_f64() * 1e3;
        let verify_forward_ms = ticket.verify_forward.as_secs_f64() * 1e3;
        let verify_eval_ms = ticket.verify_eval.as_secs_f64() * 1e3;

        let walk_res = (|| -> Result<_> {
            let slot = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft slot"))?;
            if tree_len <= super::cost_model::MAX_WAVE_ROWS {
                slot.cost_model
                    .observe_verify_ctx(1, tree_len, verify_ms, anchor_pos);
            }
            let lane = slot
                .lanes
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("Qwen4 solo tree lost draft lane"))?;
            finalize_sampled_tree_walk_deferred(
                &sampled_tree.tree,
                &drawn_tokens,
                req.stop_tokens,
                &lookup,
                &lattice,
                &mut slot.verify_budget,
                &mut lane.lookup_acceptance,
            )
        })();
        let (walked, _lookup_accepted) = match walk_res {
            Ok(pair) => pair,
            Err(err) => {
                self.decoder.abort_tree_metal_checked(
                    req.seq_id,
                    tree_len,
                    ticket.gdn_in_place_mutated,
                    Some(ticket.start_fault_epoch),
                    Some(&err.reason),
                );
                return Err(err);
            }
        };
        let walk = walked.walk;
        let draft_count = sampled_tree
            .tree
            .depth
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        if let Some(slot) = self.draft.as_mut()
            && let Some(lane) = slot.lanes.get_mut(&req.seq_id)
        {
            lane.open_tree = Some(OpenMetalSoloTree {
                anchor_pos,
                tree_len,
                ticket,
                context_history_verified,
            });
        } else {
            self.decoder.abort_tree_metal_checked(
                req.seq_id,
                tree_len,
                ticket.gdn_in_place_mutated,
                Some(ticket.start_fault_epoch),
                Some("Qwen4 solo tree lost draft lane"),
            );
            return Err(Error::from_reason("Qwen4 solo tree lost draft lane"));
        }

        self.decoder.weights.live.record_solo_tree(
            tree_len,
            propose_ms,
            verify_ms,
            verify_forward_ms,
            verify_eval_ms,
        );
        if let Some(ref mut guard) = ahead_metrics_guard {
            guard.disarm();
        }
        Ok(Some(ScheduledSoloTreeVerifyResult {
            tree: DsparkTreeGreedyResult {
                emitted_tokens: walk.emitted_tokens,
                accepted_nodes: walk.accepted_nodes,
                is_contiguous_prefix: walk.is_contiguous_prefix,
                draft_count,
                tree_nodes: tree_len,
                accepted_draft_count,
            },
            trailing_empty_row_error: walked.trailing_empty_row_error,
        }))
    }

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_metal`].
    pub(in super::super::super) fn commit_scheduled_solo_verify_tree_metal(
        &mut self,
        seq: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_metal_with_continue(
            seq,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
            true,
        )
    }

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_metal`],
    /// skipping speculative next-cycle `MetalDecodeAhead` whenever `will_continue`
    /// is `false` (terminal EOS / stop / cancel / token-budget waves or final
    /// 1-token AR steps).
    pub(in super::super::super) fn commit_scheduled_solo_verify_tree_metal_with_continue(
        &mut self,
        seq: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        will_continue: bool,
    ) -> Result<()> {
        let mut open = self
            .draft
            .as_mut()
            .and_then(|slot| slot.lanes.get_mut(&seq))
            .and_then(|lane| lane.open_tree.take())
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen4 scheduled solo tree commit without open verify tree for seq {seq}"
                ))
            })?;
        let commit_started = Instant::now();
        if let Err(err) = self.activate_paged_seq(seq) {
            self.abort_open_metal_solo_tree(seq, open, Some(&err.reason));
            return Err(err);
        }
        let mut boundary_capture: Option<(usize, super::super::super::prefix_state::Cell)> = None;
        if self.decode_checkpoint_enabled() {
            let base_len = open.ticket.base_history_len;
            let end_len = base_len.saturating_add(keep_nodes.len());
            let stride = Self::bf16_decode_checkpoint_stride();
            if base_len / stride < end_len / stride && !end_len.is_multiple_of(stride) {
                let boundary = (end_len / stride) * stride;
                let keep_b = boundary.saturating_sub(base_len);
                if keep_b > 0
                    && keep_b <= keep_nodes.len()
                    && self.preflight_bf16_decode_checkpoint_inner(seq, boundary, true)
                {
                    if let Err(err) = self.decoder.ensure_mutated_tree_gpu_completed(
                        seq,
                        &mut open.ticket,
                        "qwen4::tree_commit_wait::sync",
                    ) {
                        self.abort_open_metal_solo_tree(seq, open, Some(&err.reason));
                        return Err(err);
                    }
                    let grid = self.decoder.prefill_slice_size();
                    match self.decoder.cell_from_metal_tree_prefix(
                        base_len,
                        &open.ticket.ple_tapes,
                        &open.ticket.gdn_tapes,
                        &keep_nodes[..keep_b],
                        grid,
                    ) {
                        Ok(Some(cell)) => boundary_capture = Some((boundary, cell)),
                        Ok(None) => {}
                        Err(err) => {
                            self.abort_open_metal_solo_tree(seq, open, Some(&err.reason));
                            return Err(err);
                        }
                    }
                }
            }
        }
        let open_context_history_verified = open.context_history_verified;
        let accepted_taps = self.decoder.commit_tree_metal_deferred(
            seq,
            open.anchor_pos,
            open.tree_len,
            open.ticket,
            keep_nodes,
            is_contiguous_prefix,
        )?;
        let stride = Self::bf16_decode_checkpoint_stride();
        let history_len = self.decoder.history.len();
        let exact_boundary_capture = boundary_capture.is_none()
            && self.decode_checkpoint_enabled()
            && self.active_seq == Some(seq)
            && history_len > 0
            && history_len.is_multiple_of(stride)
            && self.prefix_states.decode_tracks.get(&seq).is_some_and(|t| {
                t.reuse && !t.is_media && t.checkpoint.is_none_or(|(_, _, prev)| history_len > prev)
            });
        let needs_checkpoint = boundary_capture.is_some() || exact_boundary_capture;
        let next_anchor = emitted_tokens
            .last()
            .copied()
            .filter(|&tok| (tok as usize) < self.decoder.config.vocab_size);
        let direct_metal = self
            .decoder
            .weights
            .direct_identity_ready(self.decoder.config.num_hidden_layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let solo_decode_ahead_candidate = will_continue
            && !needs_checkpoint
            && direct_metal
            && self.open_turns.len() <= 1
            && self.active_seq == Some(seq)
            && history_len < self.decoder.context_window
            && self.decoder.check_tree_commit_failed(seq).is_ok()
            && (self.decoder.pending_tree_commit_only_owner(seq)
                || !self.decoder.has_pending_tree_commit());
        let mut ahead_build_elapsed = Duration::ZERO;
        if let Some(slot) = self.draft.as_mut() {
            slot.clear_multi_lane_decode_ahead_for(seq);
            let keep_window = ring_rows(&slot.model);
            let model = Arc::clone(&slot.model);
            let expected_taps = model.config.target_layers.len();
            let draft_slots = model.config.block_size.max(1);
            #[cfg(any(test, feature = "test-hooks"))]
            let hooks_clear = slot.forced.is_none()
                && slot.drawn.is_none()
                && slot.drawn_once.is_none()
                && !slot.capture_context
                && slot.fail_at.is_none()
                && slot.confidence.is_none();
            #[cfg(not(any(test, feature = "test-hooks")))]
            let hooks_clear = true;
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.pre_propose_rollback = None;
                lane.context.clear_pre_propose_handles();
                lane.metal_decode_ahead = None;
                if let Some(taps) = accepted_taps {
                    lane.push_taps(vec![taps], keep_window);
                }
                if !emitted_tokens.is_empty() && metal_tree_lookup_enabled() {
                    lane.lookup_index.append(emitted_tokens);
                }
                // Eager compiled DFlash2 context append + single-CB merged
                // `MetalDecodeAhead`:
                // - Builds compiled context append (`append_taps_batched_store`)
                //   AND next-cycle 5L DFlash2
                //   `propose_tree_lattice_arrays_embedded_graph_only`
                //   lazily, then submits ALL of `[pending_tree_commit_flush,
                //   pool_writes, draft_ctx_arrays, cands, scores]` in ONE SINGLE
                //   `MxArray::async_eval_arrays_with_context(...)` call (avoiding
                //   the split-CB finalize/handoff gap and guaranteeing a prior
                //   commit GPU error can never be consumed & swallowed by a
                //   separate propose CB).
                // - If `propose` graph build fails BEFORE calling `async_eval`:
                //   `pending_tree_commit_flush` has not been submitted yet;
                //   restore pre-propose handles and flush `[target_commit,
                //   pool_writes, draft_ctx]` cleanly in one fallback CB.
                // - If `with_fail_next_eager_draft_async_eval` injects a
                //   synthetic failure BEFORE MLX runs: restore pre-propose +
                //   append rollback and leave deferred target commit intact.
                // - If a REAL `async_eval` fails after target commit was
                //   included in the eval list: NEVER swallow it — synchronize,
                //   discard pending commit/pool writes, quarantine EVERY owner
                //   in `pending_tree_commit_owners`, and fail closed (`Err`).
                let lookup_synced_len = (!emitted_tokens.is_empty() && metal_tree_lookup_enabled())
                    .then_some(lane.lookup_index.total_len());
                let ctx_len = usize::try_from(lane.context.logical_len()).ok();
                let eager_eligible = lane.active_turn
                    && lane.pending_taps.len() == 1
                    && ctx_len.is_some_and(|base| {
                        let history_prefix_ok = if open_context_history_verified {
                            let tok_hist = lane.context.token_history();
                            tok_hist.len() == base
                                && (base == 0
                                    || tok_hist.last() == self.decoder.history.get(base - 1))
                        } else {
                            lane.context.token_history() == &self.decoder.history[..base]
                        };
                        base < history_len
                            && history_prefix_ok
                            && lane.pending_taps[0].first == base
                            && lane.pending_taps[0].rows().ok() == Some(history_len - base)
                            && lane.pending_taps[0].hidden.len() == expected_taps
                            && expected_taps > 0
                            && model
                                .validate_context_for_append(&lane.context, history_len - base)
                                .is_ok()
                    });
                if eager_eligible && let Some(base) = ctx_len {
                    let append_rows = history_len - base;
                    if let Ok(rb) = lane.context.snapshot_for_append_lazy(append_rows)
                        && DFlash2ContextCache::materialize_append_rollbacks(
                            &[&rb],
                            "dflash2::snapshot_for_solo_commit_eager_append_metal",
                        )
                        .is_ok()
                    {
                        let follow_res = if append_rows <= keep_window {
                            model.append_taps_batched_store(
                                &mut lane.context,
                                &lane.pending_taps[0].hidden,
                                base as i32,
                                &self.decoder.history[base..history_len],
                            )
                        } else {
                            follow_history_lazy(
                                &model,
                                &mut lane.context,
                                &lane.pending_taps,
                                self.decoder.history.as_slice(),
                            )
                        };
                        match follow_res {
                            Ok(()) => {
                                if solo_decode_ahead_candidate
                                    && hooks_clear
                                    && model.config.block_size > 0
                                    && let Some(next_anchor) = next_anchor
                                {
                                    let ahead_started = Instant::now();
                                    let _ = self.decoder.prefetch_window_rows(
                                        &[next_anchor],
                                        &[],
                                        true,
                                    );
                                    lane.context.save_pre_propose_handles();
                                    let propose_res = model
                                        .propose_tree_lattice_arrays_embedded_graph_only(
                                            &mut self.decoder.draft_view_with_limit(None),
                                            &mut lane.context,
                                            next_anchor,
                                            draft_slots,
                                        );
                                    match propose_res {
                                        Ok((cands, scores)) => {
                                            if let Err(err) =
                                                super::tree_cuda::submit_eager_draft_flush_metal(&[])
                                            {
                                                tracing::warn!(
                                                    "Qwen4Exp draft: solo Metal DecodeAhead synthetic flush failure for seq {seq} ({err}); restoring rollback and keeping pending_taps + deferred commit"
                                                );
                                                lane.context.restore_pre_propose_handles();
                                                if lane.context.restore_append_rollback(rb).is_err()
                                                {
                                                    lane.context.reset();
                                                }
                                                lane.metal_decode_ahead = None;
                                            } else {
                                                let pool_writes = if self
                                                    .decoder
                                                    .has_deferred_tree_commit_pool_writes
                                                {
                                                    self.decoder
                                                        .paged
                                                        .as_ref()
                                                        .map(
                                                            crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                                                        )
                                                        .unwrap_or_default()
                                                } else {
                                                    Vec::new()
                                                };
                                                let has_target_writes = !self
                                                    .decoder
                                                    .pending_tree_commit_flush
                                                    .is_empty()
                                                    || !pool_writes.is_empty()
                                                    || self.decoder.has_pending_tree_commit();
                                                let submit_res = if self
                                                    .decoder
                                                    .has_new_tree_commit_pool_fault()
                                                {
                                                    Err(Error::from_reason(
                                                        "paged KV adapter already hit a GPU sync fault before solo tree DecodeAhead commit",
                                                    ))
                                                } else {
                                                    let mut ctx_arrays: Vec<&MxArray> =
                                                        Vec::with_capacity(16);
                                                    lane.context.collect_arrays(&mut ctx_arrays);
                                                    let eval_list = collect_propose_fused_eval_list(
                                                        &self.decoder.pending_tree_commit_flush,
                                                        &pool_writes,
                                                        &ctx_arrays,
                                                        &cands,
                                                        &scores,
                                                    );
                                                    MxArray::async_eval_arrays_with_context(
                                                        &eval_list,
                                                        "qwen4::solo_tree_decode_ahead",
                                                    )
                                                };
                                                drop(pool_writes);
                                                match submit_res {
                                                    Ok(()) => {
                                                        let build_elapsed = ahead_started.elapsed();
                                                        lane.pending_taps.clear();
                                                        lane.pre_propose_rollback = None;
                                                        lane.context.clear_pre_propose_handles();
                                                        drop(rb);
                                                        let fused_pending_commit =
                                                            self.decoder.has_pending_tree_commit();
                                                        self.decoder
                                                            .pending_tree_commit_flush
                                                            .clear();
                                                        if self
                                                            .decoder
                                                            .has_deferred_tree_commit_pool_writes
                                                        {
                                                            self.decoder
                                                                .has_deferred_tree_commit_pool_writes =
                                                                false;
                                                            self.decoder
                                                                .has_submitted_tree_commit_pool_writes =
                                                                true;
                                                            self.decoder
                                                                .record_pending_tree_commit_pool_fault_epoch();
                                                            if let Some(adapter) =
                                                                self.decoder.paged.as_mut()
                                                            {
                                                                adapter
                                                                    .mark_pending_pool_writes_submitted();
                                                            }
                                                        }
                                                        lane.metal_decode_ahead =
                                                            Some(MetalDecodeAhead {
                                                                anchor: next_anchor,
                                                                committed: history_len,
                                                                draft_slots,
                                                                cands,
                                                                scores,
                                                                fused_pending_commit,
                                                                cache_salt: lane.lookup_cache_salt,
                                                                lookup_synced_len,
                                                                lookup_tail_len: emitted_tokens
                                                                    .len()
                                                                    .max(1),
                                                                frontier_verified: true,
                                                                context_history_verified: true,
                                                                build_elapsed,
                                                                live: Arc::clone(
                                                                    &self.decoder.weights.live,
                                                                ),
                                                                from_multi_lane: false,
                                                                consumed: false,
                                                            });
                                                        ahead_build_elapsed = build_elapsed;
                                                    }
                                                    Err(err) => {
                                                        lane.context.restore_pre_propose_handles();
                                                        if lane
                                                            .context
                                                            .restore_append_rollback(rb)
                                                            .is_err()
                                                        {
                                                            lane.context.reset();
                                                        }
                                                        lane.metal_decode_ahead = None;
                                                        if has_target_writes {
                                                            tracing::warn!(
                                                                "Qwen4Exp draft: solo Metal DecodeAhead merged async_eval failed for seq {seq} ({err}); quarantining pending target commit owners"
                                                            );
                                                            let owners = self
                                                                .decoder
                                                                .pending_tree_commit_owners()
                                                                .to_vec();
                                                            crate::array::synchronize();
                                                            if let Some(adapter) =
                                                                self.decoder.paged.as_mut()
                                                            {
                                                                adapter
                                                                    .discard_pending_pool_writes();
                                                            }
                                                            self.decoder
                                                                .discard_pending_tree_commit();
                                                            if owners.is_empty() {
                                                                self.decoder
                                                                    .mark_tree_commit_failed(
                                                                        seq,
                                                                        err.reason.clone(),
                                                                    );
                                                            } else {
                                                                for owner in owners {
                                                                    self.decoder
                                                                        .mark_tree_commit_failed(
                                                                            owner,
                                                                            err.reason.clone(),
                                                                        );
                                                                }
                                                            }
                                                            return Err(err);
                                                        }
                                                        if let Err(sync_err) = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                                            "qwen4::solo_tree_decode_ahead_err::sync",
                                                        ) {
                                                            crate::array::synchronize();
                                                            self.decoder.mark_tree_commit_failed(
                                                                seq,
                                                                sync_err.reason.clone(),
                                                            );
                                                            return Err(sync_err);
                                                        }
                                                        tracing::warn!(
                                                            "Qwen4Exp draft: solo Metal DecodeAhead draft-only async_eval failed for seq {seq} ({err}); restored draft rollback"
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            // Propose graph build failed BEFORE `async_eval`:
                                            // `pending_tree_commit_flush` has not been submitted
                                            // yet; restore pre-propose handles and flush
                                            // `[target_commit, pool_writes, draft_ctx]` cleanly.
                                            tracing::warn!(
                                                "Qwen4Exp draft: solo Metal DecodeAhead propose build failed for seq {seq} ({err}); restoring pre-propose handles and flushing commit + draft context"
                                            );
                                            lane.context.restore_pre_propose_handles();
                                            lane.metal_decode_ahead = None;
                                            if let Err(inj_err) =
                                                super::tree_cuda::submit_eager_draft_flush_metal(&[])
                                            {
                                                tracing::warn!(
                                                    "Qwen4Exp draft: solo Metal fallback synthetic flush failure for seq {seq} ({inj_err}); restoring rollback and keeping pending_taps + deferred commit"
                                                );
                                                if lane.context.restore_append_rollback(rb).is_err()
                                                {
                                                    lane.context.reset();
                                                }
                                            } else {
                                                let pool_writes = if self
                                                    .decoder
                                                    .has_deferred_tree_commit_pool_writes
                                                {
                                                    self.decoder
                                                        .paged
                                                        .as_ref()
                                                        .map(
                                                            crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                                                        )
                                                        .unwrap_or_default()
                                                } else {
                                                    Vec::new()
                                                };
                                                let has_target_writes = !self
                                                    .decoder
                                                    .pending_tree_commit_flush
                                                    .is_empty()
                                                    || !pool_writes.is_empty()
                                                    || self.decoder.has_pending_tree_commit();
                                                let fallback_res = if self
                                                    .decoder
                                                    .has_new_tree_commit_pool_fault()
                                                {
                                                    Err(Error::from_reason(
                                                        "paged KV adapter already hit a GPU sync fault before solo tree fallback commit",
                                                    ))
                                                } else {
                                                    let mut ctx_arrays: Vec<&MxArray> =
                                                        Vec::with_capacity(16);
                                                    lane.context.collect_arrays(&mut ctx_arrays);
                                                    let fallback_list =
                                                        collect_solo_commit_fallback_eval_list(
                                                            &self.decoder.pending_tree_commit_flush,
                                                            &pool_writes,
                                                            &ctx_arrays,
                                                        );
                                                    if !fallback_list.is_empty() {
                                                        MxArray::async_eval_arrays_with_context(
                                                            &fallback_list,
                                                            "qwen4::draft::eager_append_batched_metal",
                                                        )
                                                    } else {
                                                        Ok(())
                                                    }
                                                };
                                                drop(pool_writes);
                                                match fallback_res {
                                                    Ok(()) => {
                                                        lane.pending_taps.clear();
                                                        lane.pre_propose_rollback = None;
                                                        lane.context.clear_pre_propose_handles();
                                                        drop(rb);
                                                        self.decoder
                                                            .pending_tree_commit_flush
                                                            .clear();
                                                        if self
                                                            .decoder
                                                            .has_deferred_tree_commit_pool_writes
                                                        {
                                                            self.decoder
                                                                .has_deferred_tree_commit_pool_writes =
                                                                false;
                                                            self.decoder
                                                                .has_submitted_tree_commit_pool_writes =
                                                                true;
                                                            self.decoder
                                                                .record_pending_tree_commit_pool_fault_epoch();
                                                            if let Some(adapter) =
                                                                self.decoder.paged.as_mut()
                                                            {
                                                                adapter
                                                                    .mark_pending_pool_writes_submitted();
                                                            }
                                                        }
                                                    }
                                                    Err(flush_err) => {
                                                        if lane
                                                            .context
                                                            .restore_append_rollback(rb)
                                                            .is_err()
                                                        {
                                                            lane.context.reset();
                                                        }
                                                        if has_target_writes {
                                                            tracing::warn!(
                                                                "Qwen4Exp draft: solo Metal fallback commit async_eval failed for seq {seq} ({flush_err}); quarantining pending target commit owners"
                                                            );
                                                            let owners = self
                                                                .decoder
                                                                .pending_tree_commit_owners()
                                                                .to_vec();
                                                            crate::array::synchronize();
                                                            if let Some(adapter) =
                                                                self.decoder.paged.as_mut()
                                                            {
                                                                adapter
                                                                    .discard_pending_pool_writes();
                                                            }
                                                            self.decoder
                                                                .discard_pending_tree_commit();
                                                            if owners.is_empty() {
                                                                self.decoder
                                                                    .mark_tree_commit_failed(
                                                                        seq,
                                                                        flush_err.reason.clone(),
                                                                    );
                                                            } else {
                                                                for owner in owners {
                                                                    self.decoder
                                                                        .mark_tree_commit_failed(
                                                                            owner,
                                                                            flush_err
                                                                                .reason
                                                                                .clone(),
                                                                        );
                                                                }
                                                            }
                                                            return Err(flush_err);
                                                        }
                                                        if let Err(sync_err) = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                                            "qwen4::solo_tree_fallback_err::sync",
                                                        ) {
                                                            crate::array::synchronize();
                                                            self.decoder.mark_tree_commit_failed(
                                                                seq,
                                                                sync_err.reason.clone(),
                                                            );
                                                            return Err(sync_err);
                                                        }
                                                        tracing::warn!(
                                                            "Qwen4Exp draft: solo Metal fallback draft-only flush failed for seq {seq} ({flush_err}); restored rollback and keeping pending_taps"
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    let flush_res = {
                                        let mut draft_flush: Vec<&MxArray> = Vec::with_capacity(16);
                                        lane.context.collect_arrays(&mut draft_flush);
                                        super::tree_cuda::submit_eager_draft_flush_metal(
                                            &draft_flush,
                                        )
                                    };
                                    match flush_res {
                                        Ok(()) => {
                                            lane.pending_taps.clear();
                                            lane.pre_propose_rollback = None;
                                            lane.context.clear_pre_propose_handles();
                                        }
                                        Err(err) => {
                                            tracing::warn!(
                                                "Qwen4Exp draft: solo Metal eager commit flush failed for seq {seq} ({err}); restoring rollback and keeping pending_taps"
                                            );
                                            if lane.context.restore_append_rollback(rb).is_err() {
                                                lane.context.reset();
                                            }
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    "Qwen4Exp draft: solo Metal eager commit append failed for seq {seq} ({err}); restoring rollback and keeping pending_taps"
                                );
                                if lane.context.restore_append_rollback(rb).is_err() {
                                    lane.context.reset();
                                }
                            }
                        }
                    }
                }
            }
        }
        let _ = open.anchor_pos;
        self.decoder.weights.live.record_solo_tree_commit(
            commit_started
                .elapsed()
                .saturating_sub(ahead_build_elapsed)
                .as_secs_f64()
                * 1e3,
        );
        if needs_checkpoint {
            if self.decoder.has_pending_tree_commit() {
                self.decoder
                    .eval_and_quarantine_pending_tree_commit_active_stream(
                        seq,
                        "qwen4::prefix::solo_tree_checkpoint",
                    )?;
            }
            self.decoder.check_tree_commit_failed(seq)?;
            let ckpt_res = if let Some((boundary, cell)) = boundary_capture {
                self.store_bf16_decode_checkpoint_checked_inner(seq, boundary, cell, true)
            } else {
                self.maybe_capture_bf16_decode_checkpoint_checked(seq)
            };
            if let Err(err) = ckpt_res {
                crate::array::synchronize();
                self.decoder
                    .mark_tree_commit_failed(seq, err.reason.clone());
                return Err(err);
            }
        }
        Ok(())
    }

    fn abort_open_metal_solo_tree(
        &mut self,
        seq: SeqId,
        open: OpenMetalSoloTree,
        verify_error: Option<&str>,
    ) {
        if self.active_seq == Some(seq) {
            self.decoder.abort_tree_metal_checked(
                seq,
                open.tree_len,
                open.ticket.gdn_in_place_mutated,
                Some(open.ticket.start_fault_epoch),
                verify_error,
            );
            return;
        }
        // `seq` is parked in `self.rows` (or already evicted): verify GPU
        // completion and quarantine `seq`'s own parked GDN state without
        // touching another active peer's caches on `self.decoder`.
        let sync_res = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
            "qwen4::decoder::abort_tree_metal",
        );
        if sync_res.is_err() {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::decoder::abort_tree_metal_drain",
            );
        }
        let gpu_sync_faulted =
            self.decoder.paged.as_ref().is_some_and(|adapter| {
                adapter.gpu_sync_fault_epoch() != open.ticket.start_fault_epoch
            });
        if open.ticket.gdn_in_place_mutated
            && (verify_error.is_some() || sync_res.is_err() || gpu_sync_faulted)
        {
            if let Some(state) = self.rows.get_mut(&seq) {
                for cache in &mut state.caches {
                    cache.recurrent = None;
                    cache.conv = None;
                    cache.conv_origin = None;
                }
                state.metal_pending_gdn.fill(None);
                state.cuda_pending_gdn.fill(None);
            }
            let reason = format_abort_gdn_failure_reason(verify_error, &sync_res, gpu_sync_faulted);
            self.decoder.mark_tree_commit_failed(seq, reason);
        }
        if self.decoder.pending_tree_commit_only_owner(seq) {
            self.decoder.discard_pending_tree_commit();
        }
        if let Some(adapter) = self.decoder.paged.as_mut() {
            let prev_active = adapter.active_seq_id();
            if self.active_seq.is_none() && prev_active == Some(seq) {
                adapter.discard_pending_pool_writes();
            }
            if adapter.activate_request(seq).is_ok() {
                let _ = adapter.rollback_last_tokens(open.tree_len as u32);
            }
            if let Some(prev) = prev_active
                && prev != seq
            {
                let _ = adapter.activate_request(prev);
            }
        }
    }

    /// Test-only access to the currently open solo verify-tree node tokens.
    /// The committed path can be a prefix of this tree even when the greedy
    /// acceptance walk stopped earlier, so decode-prefix tests can exercise a
    /// partial boundary inside a tree wave deterministically.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn open_solo_tree_tokens_for_test(&self, seq: SeqId) -> Option<Vec<u32>> {
        self.draft
            .as_ref()?
            .lanes
            .get(&seq)?
            .open_tree
            .as_ref()
            .map(|open| open.ticket.tree_tokens.clone())
    }

    /// Abort and retract an **uncommitted** Metal solo verify-tree cycle for
    /// `seq`. Committed deferred tree-commit writes are NOT touched here —
    /// normal turn completion flushes/invalidates them in `finalize_paged_turn`,
    /// and sequence release/preemption handles only its own `pending_tree_commit_owner`.
    pub(in super::super::super) fn abort_scheduled_solo_verify_tree_metal(&mut self, seq: SeqId) {
        let open = if let Some(slot) = self.draft.as_mut()
            && let Some(lane) = slot.lanes.get_mut(&seq)
        {
            lane.metal_decode_ahead = None;
            lane.open_tree.take()
        } else {
            None
        };
        let Some(open) = open else {
            return;
        };
        self.abort_open_metal_solo_tree(seq, open, None);
    }
}

/// Quantize and dequantize speculative index keys with the exact OCP E4M3FN
/// semantics of the Metal RAM index writer (`qwen4_fp8_e4m3_encode` +
/// 5-ALU FP8 decode: NaN -> `0.0`, finite overflow saturates to `±448.0`,
/// ties-to-even). Ensures Regime 3 speculative scoring ranks newly completed
/// blocks identically to blocks stored in an FP8 `LayerKVPool`.
pub fn round_trip_fp8_e4m3fn_like_pool(keys: &MxArray) -> Result<MxArray> {
    if keys.shape_at(0)? == 0 {
        return Ok(keys.clone());
    }
    let dt = keys.dtype()?;
    let is_nan = keys.isnan()?;
    let zero = MxArray::scalar_float(0.0)?.astype(dt)?;
    let sanitized = is_nan.where_(&zero, keys)?;
    sanitized.to_fp8()?.from_fp8(dt)
}

/// Gather indexer block keys from the paged index plane `[num_pages, rows_per_page, id]`
/// for `[rows, k]` block IDs (`0 <= id < pre_index_blocks`) via `block_tables [1, max_pages]`,
/// touching ONLY the `rows * k` requested blocks (zero full-context scan).
///
/// When `plane` stores FP8 E4M3FN keys (`DType::Uint8`), dequantizes the gathered
/// slice to `DType::BFloat16` via `from_fp8` so downstream callers calling
/// `.astype(DType::Float32)` never cast raw FP8 bytes as integer `0..255`.
fn gather_plane_blocks(
    plane: &MxArray,
    block_tables: &MxArray,
    block_ids: &MxArray,
) -> Result<MxArray> {
    let num_pages = plane.shape_at(0)?;
    let rows_per_page = plane.shape_at(1)?;
    let id = plane.shape_at(2)?;
    let rows = block_ids.shape_at(0)?;
    let k = block_ids.shape_at(1)?;
    let is_fp8 = plane.dtype()? == DType::Uint8;
    if is_fp8 && (rows == 0 || k == 0) {
        return MxArray::zeros(&[rows, k, id], Some(DType::BFloat16));
    }
    let rpp = MxArray::from_int32(&[rows_per_page as i32], &[1])?;
    let bt_1d = block_tables.reshape(&[-1])?;
    let flat_ids = block_ids.reshape(&[-1])?;
    let page_idx = flat_ids.floor_divide(&rpp)?.astype(DType::Int32)?;
    let slot = flat_ids.sub(&page_idx.mul(&rpp)?)?;
    let phys_page = bt_1d.take(&page_idx, 0)?;
    let flat_plane_idx = phys_page.mul(&rpp)?.add(&slot)?;
    let plane_2d = plane.reshape(&[num_pages * rows_per_page, id])?;
    let gathered = plane_2d.take(&flat_plane_idx, 0)?.reshape(&[rows, k, id])?;
    if is_fp8 {
        gathered.from_fp8(DType::BFloat16)
    } else {
        Ok(gathered)
    }
}

/// Legacy Regime 3 old-block selection + score recomputation for older
/// `MLX_PAGED_ATTN_METALLIB` builds that expose `qwen4_paged_indexer_select_radix11`
/// (earliest-wins) without `qwen4_paged_indexer_select_radix11_scores`.
///
/// For solo verify trees (`block_tables [1, max_pages]`, `pre_index_blocks > topk`),
/// selects `[T, topk]` old block IDs via `paged_indexer_select`, gathers ONLY those
/// `T * topk` block keys from `plane`, and computes their exact F32 ReLU-clipped
/// dot scores with `iq_rot_f32` (returning `iq_rot_f32` so Regime 3's new-block
/// scoring can reuse the F32 cast).
#[allow(clippy::too_many_arguments)]
pub fn legacy_paged_indexer_select_and_score_old(
    iq_rot_bf16: &MxArray,
    plane: &MxArray,
    block_tables: &MxArray,
    row_to_lane: &MxArray,
    pre_nb_arr: &MxArray,
    topk: usize,
    pre_index_blocks: usize,
    idx_scale: f64,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    if pre_index_blocks <= topk || block_tables.shape_at(0)? != 1 {
        return Ok(None);
    }
    let Some(sel) = crate::kernels::qwen4::metal::paged_indexer_select(
        iq_rot_bf16,
        plane,
        block_tables,
        row_to_lane,
        pre_nb_arr,
        topk,
        pre_index_blocks,
    )?
    else {
        return Ok(None);
    };
    let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
    let old_keys_t = gather_plane_blocks(plane, block_tables, &sel)?
        .astype(DType::Float32)?
        .transpose(Some(&[0, 2, 1]))?;
    let scores = iq_rot_f32
        .matmul(&old_keys_t)?
        .clip(Some(0.0), None)?
        .sum(Some(&[1]), Some(false))?
        .mul_scalar(idx_scale)?;
    Ok(Some((sel, scores, iq_rot_f32)))
}

/// Exact GPU-lazy top-`topk` merge of `sel_old [t, topk]` (`scores_old [t, topk]`)
/// with `max_extra` per-row newly completed blocks (`scores_new [t, max_extra]`,
/// `valid_new [t, max_extra]` Bool, `bmasks_new[e]` `[t]` UInt32).
///
/// Tie-breaking matches the active indexer selector bit-for-bit:
/// - `prefer_latest_on_tie == false` (native Metal `qwen4_paged_indexer_select_radix11`):
///   earliest block IDs win ties (strict `cand > min`, evicting max rank on ties).
/// - `prefer_latest_on_tie == true` (MLX stable ascending `argpartition` fallback):
///   latest block IDs win ties (`cand >= min`, evicting min rank on ties).
///
/// Returns `(final_selected [t, topk] Int32, eff_ancestors [t] UInt32)` with zero
/// CPU synchronization.
#[allow(clippy::too_many_arguments)]
pub fn merge_sparse_tree_topk(
    sel_old: &MxArray,
    scores_old: &MxArray,
    scores_new: &MxArray,
    valid_new: &MxArray,
    init_ancestors: &MxArray,
    bmasks_new: &[MxArray],
    t: usize,
    topk: usize,
    prefer_latest_on_tie: bool,
) -> Result<(MxArray, MxArray)> {
    let max_extra = bmasks_new.len();
    let neg_one_i32 = MxArray::from_int32(&[-1], &[1, 1])?;
    let high_rank_sentinel = MxArray::from_int32(&[(topk + max_extra + 1) as i32], &[1, 1])?;
    let zero_i32_1d = MxArray::from_int32(&[0], &[1])?;
    let zero_u32_1d = MxArray::from_uint32(&[0], &[1])?;

    let mut cur_scores = scores_old.clone();
    let mut cur_origin = MxArray::full(
        &[t as i64, topk as i64],
        napi::Either::A(-1.0),
        Some(DType::Int32),
    )?;
    let rank_row: Vec<i32> = (0..topk as i32).collect();
    let mut cur_rank = MxArray::tile(
        &MxArray::from_int32(&rank_row, &[1, topk as i64])?,
        &[t as i32, 1],
    )?;

    for e in 0..max_extra {
        let min_s = cur_scores.min(Some(&[1]), Some(true))?;
        let is_min = cur_scores.equal(&min_s)?;
        let worst_idx = if prefer_latest_on_tie {
            let tied_rank = is_min.where_(&cur_rank, &high_rank_sentinel)?;
            tied_rank.argmin(1, Some(true))?.astype(DType::Int32)?
        } else {
            let tied_rank = is_min.where_(&cur_rank, &neg_one_i32)?;
            tied_rank.argmax(1, Some(true))?.astype(DType::Int32)?
        };

        let cand_s = scores_new.slice_axis(1, e as i64, e as i64 + 1)?;
        let cand_valid = valid_new.slice_axis(1, e as i64, e as i64 + 1)?;
        let beats_min = if prefer_latest_on_tie {
            cand_s.greater_equal(&min_s)?
        } else {
            cand_s.greater(&min_s)?
        };
        let wins = cand_valid.logical_and(&beats_min)?;

        let old_origin = cur_origin.take_along_axis(&worst_idx, 1)?;
        let old_rank = cur_rank.take_along_axis(&worst_idx, 1)?;
        let e_const = MxArray::from_int32(&[e as i32], &[1, 1])?;
        let rank_e_const = MxArray::from_int32(&[(topk + e) as i32], &[1, 1])?;

        let next_s = wins.where_(&cand_s, &min_s)?;
        let next_origin = wins.where_(&e_const, &old_origin)?;
        let next_rank = wins.where_(&rank_e_const, &old_rank)?;

        cur_scores = cur_scores.put_along_axis(&worst_idx, &next_s, 1)?;
        cur_origin = cur_origin.put_along_axis(&worst_idx, &next_origin, 1)?;
        cur_rank = cur_rank.put_along_axis(&worst_idx, &next_rank, 1)?;
    }

    let kept_old = cur_origin.equal(&neg_one_i32)?;
    let final_selected = kept_old.where_(sel_old, &neg_one_i32)?;

    let mut eff_anc = init_ancestors.clone();
    for (e, bmask_e) in bmasks_new.iter().enumerate() {
        let e_const = MxArray::from_int32(&[e as i32], &[1, 1])?;
        let survived = cur_origin
            .equal(&e_const)?
            .astype(DType::Int32)?
            .sum(Some(&[1]), Some(false))?
            .greater(&zero_i32_1d)?;
        let clear_mask = survived.where_(&zero_u32_1d, bmask_e)?;
        eff_anc = eff_anc.sub(&clear_mask)?;
    }

    Ok((final_selected, eff_anc))
}
