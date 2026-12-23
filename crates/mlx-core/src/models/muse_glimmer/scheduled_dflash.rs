//! Paged, owner-isolated DFlash2 (1.5) and legacy DFlash (1.0) context and target verification.
use super::{MuseGlimmerInner, MusePagedSettle};
use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::{DType, MxArray};
use crate::engine::backend::{DsparkProposal, DsparkTreeGreedyResult, SpecFrontier};
use crate::engine::hybrid_scheduler::{
    ScheduledProposalRequest, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
    ScheduledVerifyCommit, ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use crate::engine::penalties::mask_suppressed_token;
use crate::engine::scheduled_verify::{ScheduledDraftVerify, ScheduledVerifyBatch};
use crate::engine::spec_paged::SpecPagedCache;
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::muse_glimmer::decoder_layer::MuseGlimmerDecoderLayer;
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::models::muse_glimmer::dflash2::{
    BatchedMuseDflash2Lane, MuseDflash2Context, MuseGlimmerTargetView, empty_proposal,
};
use crate::models::muse_glimmer::kv_cache::PagedWindowSlot;
use crate::models::qwen3_5::dflash2::{DFlash2AppendRollback, DFlash2ContextCache};
use crate::models::qwen3_5::verify_tree::{
    MAX_TREE_NODES, TreeCostModel, VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
    cuda::{MAX_GPU_STOP_TOKENS, TreeLookupSource, finalize_tree_greedy_walk, select_tree_gpu_v2},
    sampled::{
        build_sampled_verify_tree_with_budget_and_rates, finalize_sampled_tree_walk_deferred,
        plan_sampled_verify_tree_size_with_rates, precompute_sampled_chain_rates,
        sampled_tree_params_supported, submit_sampled_tree_rows,
    },
};
use crate::nn::rms_norm_unscaled;
use crate::sampling::is_greedy_temperature;
use crate::transformer::paged_kv_cache_adapter::{PagedRaggedRow, SeqId};
use napi::bindgen_prelude::{Error, Result};

/// Maximum speculative lanes stacked into one DFlash2 batched proposal/append wave.
pub const MUSE_WAVE_LANES: usize = 4;

/// Dense 30B Metal solo verify-tree cost curve parameters (`Cost(T) = base + slope * T`):
/// with static `M=16` NAX tiles, target verify for `M = 3..=16` shares the same
/// `16×32×16` weight-read tile (`~26.3 ms` + draft/selector overhead ≈ `31 ms`),
/// while marginal attention + `qkv_prep` adds only `~0.06 ms/node`. This lets
/// `tree-auto` naturally fill the full 16-node static tile whenever viable
/// candidates exist (`E[node] > ~0.8%`), while letting zero-mass tails stop early.
const MUSE_TREE_COST_BASE_MS: f64 = 31.0;
const MUSE_TREE_COST_SLOPE_MS: f64 = 0.06;
const MUSE_TREE_COST_CTX_MS_PER_1K: f64 = 0.08;
const MUSE_TREE_COST_MIN_NODES: usize = 12;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static MUSE_DECODE_AHEAD_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static MUSE_DECODE_AHEAD_INVALIDATIONS: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_SOLO_TREE_COMMIT_ASYNC_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_SOLO_TREE_COMMIT_SWA_ONLY_SYNC_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_SOLO_TREE_COMMIT_FULL_SYNC_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static MUSE_GPU_TREE_SELECT_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_gpu_tree_select_count() -> u64 {
    MUSE_GPU_TREE_SELECT_COUNT.with(|c| c.replace(0))
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_decode_ahead_counts() -> (u64, u64) {
    (
        MUSE_DECODE_AHEAD_HITS.with(|c| c.replace(0)),
        MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.replace(0)),
    )
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn take_muse_solo_tree_commit_settle_counts() -> (u64, u64, u64) {
    (
        MUSE_SOLO_TREE_COMMIT_ASYNC_COUNT.with(|c| c.replace(0)),
        MUSE_SOLO_TREE_COMMIT_SWA_ONLY_SYNC_COUNT.with(|c| c.replace(0)),
        MUSE_SOLO_TREE_COMMIT_FULL_SYNC_COUNT.with(|c| c.replace(0)),
    )
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_MUSE_VERIFY_TREE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_MUSE_VERIFY_TREE_FIXED_ROWS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static TEST_MUSE_GPU_TREE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_FAIL_NEXT_SOLO_TREE_APPEND_TAPS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn fail_next_solo_tree_append_taps_for_test(enabled: bool) {
    TEST_FAIL_NEXT_SOLO_TREE_APPEND_TAPS.with(|c| c.set(enabled));
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_gpu_tree_override<T>(enabled: Option<bool>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MUSE_GPU_TREE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_MUSE_GPU_TREE_OVERRIDE.with(|c| c.replace(enabled));
    let _guard = Guard(prev);
    f()
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_verify_tree_override<T>(enabled: Option<bool>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MUSE_VERIFY_TREE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_MUSE_VERIFY_TREE_OVERRIDE.with(|c| c.replace(enabled));
    let _guard = Guard(prev);
    f()
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_muse_verify_tree_fixed_rows<T>(rows: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MUSE_VERIFY_TREE_FIXED_ROWS.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_MUSE_VERIFY_TREE_FIXED_ROWS.with(|c| c.replace(rows));
    let _guard = Guard(prev);
    f()
}

fn muse_verify_tree_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_MUSE_VERIFY_TREE_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_VERIFY_TREE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| {
            !matches!(
                std::env::var("MLX_MUSE_VERIFY_TREE")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

fn muse_tree_lookup_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_TREE_LOOKUP")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| {
            !matches!(
                std::env::var("MLX_MUSE_TREE_LOOKUP")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

fn muse_gpu_tree_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_MUSE_GPU_TREE_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        !matches!(
            std::env::var("MLX_MUSE_GPU_TREE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| {
            !matches!(
                std::env::var("MLX_MUSE_GPU_TREE")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF")
            )
        })
    }
}

fn muse_tree_fixed_rows() -> Option<usize> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_MUSE_VERIFY_TREE_FIXED_ROWS.with(std::cell::Cell::get) {
        return Some(v.clamp(1, MAX_TREE_NODES));
    }
    let raw = std::env::var("MLX_MUSE_VERIFY_ROWS").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    trimmed
        .parse::<usize>()
        .ok()
        .map(|n| n.clamp(1, MAX_TREE_NODES))
}

fn muse_tree_cost_model(anchor_pos: u32, max_nodes: usize) -> TreeCostModel {
    let ctx_k = f64::from(anchor_pos) / 1000.0;
    TreeCostModel {
        base_ms: MUSE_TREE_COST_BASE_MS + MUSE_TREE_COST_CTX_MS_PER_1K * ctx_k,
        slope_ms: MUSE_TREE_COST_SLOPE_MS,
        min_nodes: MUSE_TREE_COST_MIN_NODES.clamp(1, max_nodes.max(1)),
        bucketed: false,
    }
}

/// True iff `tree` is a strict linear chain `[0 -> 1 -> ... -> T-1]`.
pub(crate) fn is_strict_linear_chain(tree: &VerifyTree) -> bool {
    !tree.is_empty()
        && tree.parent[0] == -1
        && tree.depth[0] == 0
        && (1..tree.len()).all(|i| tree.parent[i] == (i as i32) - 1 && tree.depth[i] == i as i32)
}

/// Validate a DFS-preorder [`VerifyTree`] (`1..=16` nodes) and pack `[T, 2]`
/// `UInt32` rows `[ancestors_mask[i], depth[i] as u32]` for Metal
/// `paged_prefill_attention_tree` together with per-node `depths` (`Vec<i32>`).
pub(crate) fn verify_tree_to_muse_rows(tree: &VerifyTree) -> Result<(MxArray, Vec<i32>)> {
    let t = tree.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer verify tree length {t} outside 1..={MAX_TREE_NODES}"
        )));
    }
    let mut flat = Vec::with_capacity(t * 2);
    let mut depths = Vec::with_capacity(t);
    for i in 0..t {
        let parent_i32 = tree.parent[i];
        let depth_i32 = tree.depth[i];
        let mask = tree.ancestors_mask[i];
        if i == 0 {
            if parent_i32 != -1 || depth_i32 != 0 || mask != 1 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree root invariant violated: parent={parent_i32} depth={depth_i32} mask={mask:#x}"
                )));
            }
        } else {
            if parent_i32 < 0 || (parent_i32 as usize) >= i {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree non-topological parent[{i}]={parent_i32}"
                )));
            }
            let parent_idx = parent_i32 as usize;
            let expected_depth = tree.depth[parent_idx] + 1;
            if depth_i32 != expected_depth || depth_i32 > MAX_TREE_NODES as i32 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree invalid depth[{i}]={depth_i32} (expected {expected_depth})"
                )));
            }
            let parent_mask = tree.ancestors_mask[parent_idx];
            if (mask & (1u32 << i)) == 0 || (mask & parent_mask) != parent_mask {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer verify tree ancestors[{i}]={mask:#x} inconsistent with self/parent {parent_mask:#x}"
                )));
            }
        }
        flat.push(mask);
        flat.push(depth_i32 as u32);
        depths.push(depth_i32);
    }
    let encoded = MxArray::from_uint32(&flat, &[t as i64, 2])?;
    Ok((encoded, depths))
}

pub(crate) enum ScheduledDraftContext {
    Dflash2(Box<MuseDflash2Context>),
    Legacy(DFlashContextCache),
}

impl ScheduledDraftContext {
    pub(crate) fn logical_len(&self) -> i32 {
        match self {
            Self::Dflash2(ctx) => ctx.committed_len(),
            Self::Legacy(ctx) => ctx.logical_len(),
        }
    }

    pub(crate) fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Self::Dflash2(ctx) = self {
            ctx.collect_arrays(out);
        }
    }

    pub(crate) fn buffer_bytes(&self) -> u64 {
        match self {
            Self::Dflash2(ctx) => ctx.buffer_bytes(),
            Self::Legacy(_) => 0,
        }
    }
}

pub(crate) struct MuseOpenSoloTree {
    pub(crate) anchor_pos: u32,
    pub(crate) tree_len: usize,
    pub(crate) tree_tokens: Vec<u32>,
    pub(crate) target_taps: Vec<MxArray>,
}

/// `DecodeAhead` speculative next-cycle DFlash2 transition lattice prefetched
/// asynchronously during `commit_scheduled_solo_verify_tree_dflash2` for
/// `(anchor, committed, block_size)`.
pub(crate) struct PrefetchedTreeLattice {
    pub(crate) anchor: u32,
    pub(crate) committed: u32,
    pub(crate) block_size: usize,
    pub(crate) candidates: MxArray,
    pub(crate) scores: MxArray,
}

pub(crate) struct ScheduledDFlashState {
    pub(crate) context: ScheduledDraftContext,
    pub(crate) open_verify_tokens: Option<Vec<u32>>,
    pub(crate) open_solo_tree: Option<MuseOpenSoloTree>,
    pub(crate) prefetched_tree_lattice: Option<PrefetchedTreeLattice>,
}

impl ScheduledDFlashState {
    pub(crate) fn logical_len(&self) -> i32 {
        self.context.logical_len()
    }

    pub(crate) fn has_open_verify(&self) -> bool {
        self.open_verify_tokens.is_some() || self.open_solo_tree.is_some()
    }

    pub(crate) fn clear_prefetched_tree_lattice(&mut self) {
        if self.prefetched_tree_lattice.take().is_some() {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
        }
    }
}

pub struct MuseSpecPagedCache<'a>(&'a mut MuseGlimmerInner);

impl<'a> MuseSpecPagedCache<'a> {
    pub(crate) fn new(inner: &'a mut MuseGlimmerInner) -> Self {
        Self(inner)
    }
}

impl SpecPagedCache for MuseSpecPagedCache<'_> {
    fn reserve_lookahead(&mut self, seq: u32, rows: usize) -> std::result::Result<bool, String> {
        let paged = self.0.paged.as_mut().ok_or("Muse paged runtime missing")?;
        match paged.coordinator.reserve_rows_all(
            seq,
            u32::try_from(rows).map_err(|_| "verify width overflow")?,
        ) {
            Ok(_) => Ok(true),
            Err(error) if error.starts_with("context_length_exceeded:") => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn record_rows(&mut self, seq: u32, tokens: &[u32]) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .record_tokens_all(seq, tokens)
    }

    fn patch_recorded_tokens(
        &mut self,
        seq: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .patch_last_recorded_tokens_all(seq, tokens)
    }

    fn rollback_rows(&mut self, seq: u32, rows: usize) -> std::result::Result<(), String> {
        self.0
            .paged
            .as_mut()
            .ok_or("Muse paged runtime missing")?
            .coordinator
            .rollback_last_tokens_all(
                seq,
                u32::try_from(rows).map_err(|_| "rollback width overflow")?,
            )
    }

    fn settle_committed(&mut self, seq: u32, tokens: u64) -> std::result::Result<(), String> {
        let tokens = u32::try_from(tokens).map_err(|_| "committed frontier overflow")?;
        self.0
            .settle_paged_kv_step(seq, MusePagedSettle::Committed(tokens))
            .map_err(|error| error.reason)
    }

    fn settle_captures_durable_state(&self) -> bool {
        true
    }

    fn frontier(&self, seq: u32) -> Option<SpecFrontier> {
        self.0.paged.as_ref()?.coordinator.spec_frontier(seq)
    }
}

#[inline]
fn scheduled_async_overlap_available() -> bool {
    crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
}

/// Target of a commit-time draft-state evaluation (used for per-lane fault isolation
/// and test-hook failure injection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitDraftEvalTarget {
    Batch,
    DraftWindow(SeqId),
    DraftContext(SeqId),
}

/// Phase of a commit-time draft-state evaluation hook invocation.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitDraftEvalPhase {
    /// Before submitting / executing the MLX eval call.
    PreEval,
    /// After the MLX eval call completed (simulates GPU completion-time failure).
    PostEval,
}

#[cfg(any(test, feature = "test-hooks"))]
type CommitDraftEvalHook =
    Box<dyn FnMut(CommitDraftEvalTarget, bool, CommitDraftEvalPhase) -> Result<()>>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_COMMIT_DRAFT_EVAL_HOOK: std::cell::RefCell<Option<CommitDraftEvalHook>> =
        std::cell::RefCell::new(None);
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn set_commit_draft_eval_hook_for_test(
    hook: Option<Box<dyn FnMut(CommitDraftEvalTarget, bool, CommitDraftEvalPhase) -> Result<()>>>,
) {
    TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
        *slot.borrow_mut() = hook;
    });
}

fn flush_commit_draft_arrays(
    arrays: &[&MxArray],
    async_overlap: bool,
    target: CommitDraftEvalTarget,
) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        let injected = TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map(|hook| hook(target, async_overlap, CommitDraftEvalPhase::PreEval))
        });
        if let Some(res) = injected {
            res?;
        }
    }

    if arrays.is_empty() {
        return Ok(());
    }
    let context = match target {
        CommitDraftEvalTarget::Batch => "muse_scheduled_commit_batch",
        CommitDraftEvalTarget::DraftWindow(_) => "muse_scheduled_commit_dw",
        CommitDraftEvalTarget::DraftContext(_) => "muse_scheduled_commit_ctx",
    };
    if async_overlap {
        MxArray::async_eval_arrays_with_context(arrays, context)?;
    } else {
        MxArray::eval_arrays_with_context(arrays, context)?;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    {
        let injected = TEST_COMMIT_DRAFT_EVAL_HOOK.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map(|hook| hook(target, async_overlap, CommitDraftEvalPhase::PostEval))
        });
        if let Some(res) = injected {
            res?;
        }
    }

    Ok(())
}

fn collect_proposal_overlap_arrays<'a>(
    proposal: &'a DsparkProposal,
    draft_window: Option<&'a crate::models::qwen3_5::draft_context::DraftContextWindow>,
    out: &mut Vec<&'a MxArray>,
) {
    if let Some(ref ids) = proposal.device_draft_ids
        && !ids.is_available()
    {
        out.push(ids);
    }
    if let Some(ref sparse) = proposal.device_draft_sparse {
        if !sparse.ids.is_available() {
            out.push(&sparse.ids);
        }
        if !sparse.probs.is_available() {
            out.push(&sparse.probs);
        }
    }
    for dist in &proposal.draft_dists {
        if !dist.is_available() {
            out.push(dist);
        }
    }
    if let Some(dw) = draft_window {
        let before = out.len();
        dw.collect_arrays(out);
        let mut idx = before;
        while idx < out.len() {
            if out[idx].is_available() {
                out.swap_remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

fn build_wave_device_ids(
    rows: &[(PagedRaggedRow, Vec<u32>)],
    device_draft_ids: &[Option<&MxArray>],
) -> Result<MxArray> {
    let mut parts: Vec<MxArray> = Vec::with_capacity(rows.len() * 2);
    for ((_, ids), dev_opt) in rows.iter().zip(device_draft_ids) {
        if let Some(dev_ids) = dev_opt {
            parts.push(MxArray::from_int32(&[ids[0] as i32], &[1])?);
            let dev_len = dev_ids.shape_at(0)?;
            if dev_len > 0 {
                let dev_i32 = if dev_ids.dtype()? == DType::Int32 {
                    (*dev_ids).clone()
                } else {
                    dev_ids.astype(DType::Int32)?
                };
                parts.push(dev_i32);
            }
        } else {
            let host_i32: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
            parts.push(MxArray::from_int32(&host_i32, &[host_i32.len() as i64])?);
        }
    }
    if parts.len() == 1 {
        parts
            .pop()
            .ok_or_else(|| Error::from_reason("build_wave_device_ids: empty device ids"))
    } else {
        let refs: Vec<&MxArray> = parts.iter().collect();
        MxArray::concatenate_many(refs, Some(0))
    }
}

impl MuseGlimmerInner {
    pub(crate) fn clear_scheduled_dflash(&mut self) -> Result<()> {
        let open_tree_seqs: Vec<SeqId> = self
            .scheduled_dflash_states
            .iter()
            .filter_map(|(&seq_id, state)| state.open_solo_tree.is_some().then_some(seq_id))
            .collect();
        for seq_id in open_tree_seqs {
            self.abort_scheduled_solo_verify_tree_dflash2(seq_id);
        }
        if let Some(batch) = self.scheduled_dflash_verify.take() {
            self.retract_verify_batch(batch)?;
        }
        self.scheduled_dflash_states.clear();
        Ok(())
    }

    /// Park a completed scheduled DFlash2 lane's context in `dflash2_turn_contexts`
    /// so Turn 2+ live continuations keep speculating with zero re-projection.
    pub(crate) fn park_scheduled_dflash(&mut self, seq: SeqId) {
        if self
            .scheduled_dflash_states
            .get(&seq)
            .is_some_and(|s| s.open_solo_tree.is_some())
        {
            self.abort_scheduled_solo_verify_tree_dflash2(seq);
            self.scheduled_dflash_states.remove(&seq);
            self.dflash2_turn_contexts.remove(&seq);
            return;
        }
        if let Some(mut state) = self.scheduled_dflash_states.remove(&seq)
            && !state.has_open_verify()
            && let ScheduledDraftContext::Dflash2(mut ctx) = state.context
        {
            state.prefetched_tree_lattice = None;
            ctx.cache.clear_pre_propose_handles();
            // Release SAM lookup heap before parking so idle contexts never hoard RAM.
            ctx.reset_lookup_for_turn();
            let mut arrays: Vec<&MxArray> = Vec::new();
            ctx.collect_arrays(&mut arrays);
            if let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&seq)
            {
                dw.collect_arrays(&mut arrays);
            }
            arrays.retain(|arr| !arr.is_available());
            let flush_ok = if arrays.is_empty() {
                true
            } else if scheduled_async_overlap_available() {
                MxArray::async_eval_arrays_with_context(&arrays, "muse_scheduled_park").is_ok()
            } else {
                MxArray::eval_arrays_with_context(&arrays, "muse_scheduled_park").is_ok()
            };
            if flush_ok {
                self.dflash2_turn_contexts.insert(seq, ctx);
            } else {
                self.dflash2_turn_contexts.remove(&seq);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq);
                }
            }
        }
    }

    pub(crate) fn release_scheduled_dflash_for(&mut self, seq: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2(seq);
        self.scheduled_dflash_states.remove(&seq);
        self.dflash2_turn_contexts.remove(&seq);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin_scheduled_dflash(&mut self, seq: u32, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash_inner(seq, position)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin_scheduled_dflash(&mut self, seq: u32, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash_inner(seq, position)
    }

    fn begin_scheduled_dflash_inner(&mut self, seq: u32, position: u32) -> Result<bool> {
        if self.scheduled_dflash_verify.is_some() {
            return Err(Error::from_reason("cannot seed DFlash during verification"));
        }

        // 1. Muse-Glimmer 1.5 DFlash2 path (supports position == 0 AND position > 0!).
        if let Some(ref draft) = self.dflash2 {
            if position == 0 {
                self.dflash2_turn_contexts.remove(&seq);
                self.scheduled_dflash_states.insert(
                    seq,
                    ScheduledDFlashState {
                        context: ScheduledDraftContext::Dflash2(Box::new(MuseDflash2Context::new(
                            &draft.config,
                        ))),
                        open_verify_tokens: None,
                        open_solo_tree: None,
                        prefetched_tree_lattice: None,
                    },
                );
                return Ok(true);
            }

            // Already live at exact position (e.g. reused owner lane).
            if let Some(state) = self.scheduled_dflash_states.get_mut(&seq)
                && !state.has_open_verify()
                && state.logical_len() as u32 == position
            {
                state.clear_prefetched_tree_lattice();
                return Ok(true);
            }

            // Parked live context from previous turn at exact position (zero re-projection!).
            if let Some(ctx) = self.dflash2_turn_contexts.remove(&seq)
                && ctx.committed_len() as u32 == position
            {
                self.scheduled_dflash_states.insert(
                    seq,
                    ScheduledDFlashState {
                        context: ScheduledDraftContext::Dflash2(ctx),
                        open_verify_tokens: None,
                        open_solo_tree: None,
                        prefetched_tree_lattice: None,
                    },
                );
                return Ok(true);
            }

            // Restored from StateStore (RAM or SSD) or live 4-bit DraftContextWindow:
            // re-project the sliding draft KV ring (or `record_only` if the suffix alone
            // fills the entire DFlash2 sliding window) so Turn 2+ and prefix hits keep speculating!
            let restored = self
                .paged
                .as_mut()
                .and_then(|rt| rt.restored_draft_windows.remove(&seq))
                .filter(|r| r.depth == position);
            let lineage: Option<Vec<u32>> = self.paged.as_ref().and_then(|rt| {
                let tokens = rt.coordinator.full_adapter().request_tokens_for(seq)?;
                tokens.get(..position as usize).map(|s| s.to_vec())
            });
            if let Some(lineage) = lineage {
                if let Some(ref r) = restored
                    && r.suffix_len >= draft.config.sliding_window
                {
                    let mut ctx = MuseDflash2Context::new(&draft.config);
                    if ctx.record_only(&lineage).is_ok() {
                        self.scheduled_dflash_states.insert(
                            seq,
                            ScheduledDFlashState {
                                context: ScheduledDraftContext::Dflash2(Box::new(ctx)),
                                open_verify_tokens: None,
                                open_solo_tree: None,
                                prefetched_tree_lattice: None,
                            },
                        );
                        return Ok(true);
                    }
                }
                let restore_res: Result<Option<MuseDflash2Context>> = (|| {
                    let live_win = self.paged.as_ref().and_then(|rt| {
                        rt.draft_windows
                            .get(&seq)
                            .filter(|w| self.draft_window_covers_position(w, position))
                    });
                    let maybe_owned_win;
                    let win_ref = if let Some(live) = live_win {
                        Some(live)
                    } else if let Some(packed) = restored.as_ref().and_then(|r| r.window.as_ref()) {
                        maybe_owned_win = Some(packed.to_window()?);
                        maybe_owned_win.as_ref()
                    } else {
                        None
                    };
                    let Some(win) = win_ref else {
                        return Ok(None);
                    };
                    MuseDflash2Context::restore_from_window(
                        &draft.config,
                        draft,
                        win,
                        &lineage,
                        false,
                    )
                    .map(Some)
                })();
                match restore_res {
                    Ok(Some(ctx)) => {
                        self.scheduled_dflash_states.insert(
                            seq,
                            ScheduledDFlashState {
                                context: ScheduledDraftContext::Dflash2(Box::new(ctx)),
                                open_verify_tokens: None,
                                open_solo_tree: None,
                                prefetched_tree_lattice: None,
                            },
                        );
                        return Ok(true);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(
                            seq,
                            position,
                            error = %err,
                            "Muse-Glimmer scheduled DFlash2 restore failed; continuing with scheduled AR"
                        );
                        if let Some(rt) = self.paged.as_mut() {
                            rt.invalidate_draft_window(seq);
                        }
                    }
                }
            }

            self.scheduled_dflash_states.remove(&seq);
            return Ok(false);
        }

        // 2. Legacy 1.0 DFlash path.
        if position != 0 {
            self.scheduled_dflash_states.remove(&seq);
            return Ok(false);
        }
        let draft = self
            .dflash
            .as_ref()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
        self.scheduled_dflash_states.insert(
            seq,
            ScheduledDFlashState {
                context: ScheduledDraftContext::Legacy(DFlashContextCache::new_at(
                    &draft.config,
                    0,
                )),
                open_verify_tokens: None,
                open_solo_tree: None,
                prefetched_tree_lattice: None,
            },
        );
        Ok(true)
    }

    pub(crate) fn restore_scheduled_dflash_handles(&mut self, seq: SeqId) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq)
            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
        {
            ctx.cache.restore_pre_propose_handles();
        }
    }

    pub(crate) fn propose_scheduled_dflash(
        &mut self,
        seq: u32,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        let (is_dflash2, res) = {
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            state.clear_prefetched_tree_lattice();
            match &mut state.context {
                ScheduledDraftContext::Dflash2(ctx) => {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    let mut view = MuseGlimmerTargetView {
                        embed_tokens: &self.embed_tokens,
                        lm_head: self.lm_head.as_ref(),
                    };
                    (
                        true,
                        ctx.propose_block(
                            draft, &mut view, anchor, max_drafts, params, rng, confidence,
                        ),
                    )
                }
                ScheduledDraftContext::Legacy(ctx) => {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let prop = draft
                        .propose(
                            &self.embed_tokens,
                            self.lm_head.as_ref(),
                            &self.config.text_config,
                            ctx,
                            anchor,
                            max_drafts,
                            &params.sampling_config.unwrap_or_default(),
                            rng,
                        )
                        .map(|(draft_ids, draft_dists)| DsparkProposal {
                            draft_ids,
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists,
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities: None,
                        });
                    (false, prop)
                }
            }
        };
        let res = match res {
            Ok(prop) => {
                let flush_res = if is_dflash2 && scheduled_async_overlap_available() {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
                    let dw = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.draft_windows.get(&seq));
                    collect_proposal_overlap_arrays(&prop, dw, &mut submit_refs);
                    if submit_refs.is_empty() {
                        Ok(())
                    } else {
                        MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "muse_scheduled_propose",
                        )
                    }
                } else {
                    Ok(())
                };
                flush_res.map(|()| prop)
            }
            Err(err) => Err(err),
        };
        if is_dflash2 && res.is_err() {
            self.restore_scheduled_dflash_handles(seq);
            self.scheduled_dflash_states.remove(&seq);
            self.dflash2_turn_contexts.remove(&seq);
        }
        res
    }

    pub(crate) fn propose_scheduled_dflash_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        if requests.len() <= 1 || self.dflash2.is_none() {
            return requests
                .iter_mut()
                .map(|req| {
                    self.propose_scheduled_dflash(
                        req.seq_id,
                        req.anchor,
                        req.max_drafts,
                        req.params,
                        req.rng,
                        req.confidence,
                    )
                })
                .collect();
        }

        let mut results: Vec<Option<Result<DsparkProposal>>> =
            (0..requests.len()).map(|_| None).collect();
        let mut extracted: Vec<(usize, SeqId, ScheduledDFlashState)> =
            Vec::with_capacity(requests.len());

        for (i, req) in requests.iter().enumerate() {
            match self.scheduled_dflash_states.remove(&req.seq_id) {
                None => {
                    results[i] = Some(Err(Error::from_reason("DFlash owner context missing")));
                }
                Some(state) if !matches!(state.context, ScheduledDraftContext::Dflash2(_)) => {
                    self.scheduled_dflash_states.insert(req.seq_id, state);
                    results[i] = Some(Err(Error::from_reason(
                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                    )));
                }
                Some(state) if req.max_drafts == 0 => {
                    self.scheduled_dflash_states.insert(req.seq_id, state);
                    results[i] = Some(Ok(empty_proposal()));
                }
                Some(mut state) => {
                    state.clear_prefetched_tree_lattice();
                    extracted.push((i, req.seq_id, state));
                }
            }
        }

        if !extracted.is_empty() {
            let mut req_slots: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                requests.iter_mut().map(Some).collect();
            if let Some(ref draft) = self.dflash2 {
                let mut view = MuseGlimmerTargetView {
                    embed_tokens: &self.embed_tokens,
                    lm_head: self.lm_head.as_ref(),
                };
                for chunk in extracted.chunks_mut(MUSE_WAVE_LANES) {
                    if chunk.len() == 1 {
                        let (orig_idx, seq_id, state) = &mut chunk[0];
                        if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                            (&mut state.context, req_slots[*orig_idx].take())
                        {
                            let prop_res = ctx
                                .propose_block(
                                    draft,
                                    &mut view,
                                    req.anchor,
                                    req.max_drafts,
                                    req.params,
                                    req.rng,
                                    req.confidence,
                                )
                                .and_then(|prop| {
                                    if scheduled_async_overlap_available() {
                                        let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(4);
                                        let dw = self
                                            .paged
                                            .as_ref()
                                            .and_then(|rt| rt.draft_windows.get(seq_id));
                                        collect_proposal_overlap_arrays(
                                            &prop,
                                            dw,
                                            &mut submit_refs,
                                        );
                                        if !submit_refs.is_empty() {
                                            MxArray::async_eval_arrays_with_context(
                                                &submit_refs,
                                                "muse_scheduled_propose_batch",
                                            )?;
                                        }
                                    }
                                    Ok(prop)
                                });
                            if prop_res.is_err() {
                                ctx.cache.restore_pre_propose_handles();
                            }
                            results[*orig_idx] = Some(prop_res);
                        }
                        continue;
                    }

                    let mut chunk_reqs: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                        Vec::with_capacity(chunk.len());
                    for &(orig_idx, _, _) in chunk.iter() {
                        chunk_reqs.push(req_slots[orig_idx].take());
                    }
                    {
                        let mut wave_indices = Vec::with_capacity(chunk.len());
                        let mut wave_lanes = Vec::with_capacity(chunk.len());
                        let mut wave_rngs: Vec<&mut dyn rand::Rng> =
                            Vec::with_capacity(chunk.len());
                        for ((orig_idx, _, state), req_opt) in
                            chunk.iter_mut().zip(chunk_reqs.iter_mut())
                        {
                            if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                                (&mut state.context, req_opt.as_deref_mut())
                            {
                                wave_indices.push(*orig_idx);
                                wave_lanes.push(BatchedMuseDflash2Lane {
                                    ctx,
                                    anchor_id: req.anchor,
                                    max_drafts: req.max_drafts,
                                    params: req.params,
                                    confidence: req.confidence,
                                });
                                wave_rngs.push(&mut *req.rng);
                            }
                        }
                        let prop_results = MuseDflash2Context::propose_blocks_batched(
                            draft,
                            &mut view,
                            &mut wave_lanes,
                            &mut wave_rngs,
                        );
                        for (idx, res) in wave_indices.into_iter().zip(prop_results) {
                            results[idx] = Some(res);
                        }
                    }

                    if scheduled_async_overlap_available() {
                        let mut submitted_slots = Vec::with_capacity(chunk.len());
                        let flush_res = {
                            let mut submit_refs: Vec<&MxArray> =
                                Vec::with_capacity(chunk.len() * 4);
                            for (slot_idx, &(orig_idx, seq_id, _)) in chunk.iter().enumerate() {
                                if let Some(Ok(ref prop)) = results[orig_idx] {
                                    let before = submit_refs.len();
                                    let dw = self
                                        .paged
                                        .as_ref()
                                        .and_then(|rt| rt.draft_windows.get(&seq_id));
                                    collect_proposal_overlap_arrays(prop, dw, &mut submit_refs);
                                    if submit_refs.len() > before {
                                        submitted_slots.push(slot_idx);
                                    }
                                }
                            }
                            if submit_refs.is_empty() {
                                Ok(())
                            } else {
                                MxArray::async_eval_arrays_with_context(
                                    &submit_refs,
                                    "muse_scheduled_propose_batch",
                                )
                            }
                        };
                        if let Err(err) = flush_res {
                            for &slot_idx in &submitted_slots {
                                let (orig_idx, seq_id, state) = &mut chunk[slot_idx];
                                results[*orig_idx] =
                                    Some(Err(Error::from_reason(err.reason.clone())));
                                if let ScheduledDraftContext::Dflash2(ctx) = &mut state.context {
                                    ctx.cache.restore_pre_propose_handles();
                                }
                                if let Some(rt) = self.paged.as_mut() {
                                    rt.invalidate_draft_window(*seq_id);
                                }
                            }
                            for &slot_idx in &submitted_slots {
                                let (orig_idx, _, state) = &mut chunk[slot_idx];
                                if let (ScheduledDraftContext::Dflash2(ctx), Some(req)) =
                                    (&mut state.context, chunk_reqs[slot_idx].as_deref_mut())
                                {
                                    let solo = ctx.propose_block(
                                        draft,
                                        &mut view,
                                        req.anchor,
                                        req.max_drafts,
                                        req.params,
                                        &mut *req.rng,
                                        req.confidence,
                                    );
                                    if solo.is_err() {
                                        ctx.cache.restore_pre_propose_handles();
                                    }
                                    results[*orig_idx] = Some(solo);
                                }
                            }
                        }
                    }
                }
            } else {
                for &(orig_idx, _, _) in &extracted {
                    results[orig_idx] = Some(Err(Error::from_reason("DFlash2 is not loaded")));
                }
            }

            for (orig_idx, seq_id, state) in extracted {
                if results[orig_idx].as_ref().is_some_and(Result::is_ok) {
                    self.scheduled_dflash_states.insert(seq_id, state);
                } else {
                    self.dflash2_turn_contexts.remove(&seq_id);
                }
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled DFlash2 propose missing slot",
                    ))
                })
            })
            .collect()
    }

    #[allow(dead_code)]
    pub(crate) fn prefill_scheduled_dflash(
        &mut self,
        seq: u32,
        tokens: &[u32],
        position: u32,
        is_final: bool,
    ) -> Result<Option<MxArray>> {
        let ids = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?
            .to_vec();
        let mut tap = DsparkTap::new(&ids);
        let logits =
            self.run_paged_prefill_slice_opt(tokens, position, is_final, Some(&mut tap))?;
        let fused_opt = {
            let state = self
                .scheduled_dflash_states
                .get_mut(&seq)
                .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
            match &mut state.context {
                ScheduledDraftContext::Dflash2(ctx) => {
                    let draft = self
                        .dflash2
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                    ctx.append_taps(draft, &tap.captured, tokens)?
                }
                ScheduledDraftContext::Legacy(ctx) => {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let fused = draft.fuse_context(&tap.captured)?;
                    let pos = ctx.logical_len();
                    ctx.append(draft, &fused, pos)?;
                    None
                }
            }
        };
        if let Some(fused) = fused_opt
            && self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.seq_reuse_cache(seq))
        {
            self.record_fused_to_draft_window_best_effort(seq, position, &fused);
        }
        Ok(logits)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn verify_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyRow],
    ) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn verify_scheduled_dflash(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_rows(rows)
    }

    pub(crate) fn verify_scheduled_dflash_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.verify_scheduled_rows_device(rows, device_draft_ids, greedy_argmax)
    }

    pub(crate) fn patch_scheduled_dflash_verify_tokens(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<()> {
        self.patch_scheduled_verify_tokens(seq_id, tokens)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_dflash(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash_inner(rows)
    }

    fn commit_scheduled_dflash_inner(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_flushed_dflash_seqs.clear();
        let results = self.commit_scheduled_rows(rows)?;
        let flushed_ctx = std::mem::take(&mut self.commit_flushed_dflash_seqs);
        if self.dflash2.is_some() {
            let async_overlap = scheduled_async_overlap_available();
            let active_spec = rows
                .iter()
                .zip(&results)
                .filter(|(r, res)| {
                    res.is_ok()
                        && r.keep > 0
                        && self.scheduled_dflash_states.contains_key(&r.seq_id)
                })
                .count();
            let any_err = rows
                .iter()
                .zip(&results)
                .any(|(r, res)| res.is_err() && r.keep > 0);
            let defer_solo = async_overlap && active_spec == 1 && !any_err;

            struct EvalLane {
                seq_id: SeqId,
                has_pending_dw: bool,
                has_pending_ctx: bool,
            }

            let mut candidate_lanes: Vec<EvalLane> = Vec::new();
            let mut arrays: Vec<&MxArray> = Vec::new();
            for (row, res) in rows.iter().zip(&results) {
                if res.is_err() || row.keep == 0 {
                    continue;
                }
                let state = self.scheduled_dflash_states.get(&row.seq_id);
                if defer_solo && state.is_some() {
                    continue;
                }
                let dw_start = arrays.len();
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&row.seq_id)
                {
                    dw.collect_arrays(&mut arrays);
                }
                let has_pending_dw = arrays[dw_start..].iter().any(|arr| !arr.is_available());
                let ctx_start = arrays.len();
                if !flushed_ctx.contains(&row.seq_id)
                    && let Some(state) = state
                {
                    state.context.collect_arrays(&mut arrays);
                }
                let has_pending_ctx = arrays[ctx_start..].iter().any(|arr| !arr.is_available());
                if has_pending_dw || has_pending_ctx {
                    candidate_lanes.push(EvalLane {
                        seq_id: row.seq_id,
                        has_pending_dw,
                        has_pending_ctx,
                    });
                }
            }
            arrays.retain(|arr| !arr.is_available());
            let batch_async =
                async_overlap && candidate_lanes.iter().all(|lane| !lane.has_pending_ctx);
            if !arrays.is_empty()
                && let Err(batch_err) =
                    flush_commit_draft_arrays(&arrays, batch_async, CommitDraftEvalTarget::Batch)
            {
                // Target KV commits ALREADY succeeded before draft state eval! Keep the
                // single fast batched eval on the happy path; on failure, isolate per lane
                // synchronously and invalidate ONLY failing draft state while preserving
                // every lane's already-committed target KV `Ok(())` result.
                tracing::warn!(
                    error = %batch_err,
                    lanes = candidate_lanes.len(),
                    "Muse-Glimmer batched draft-state commit eval failed; isolating per lane"
                );
                for lane in candidate_lanes {
                    if lane.has_pending_dw {
                        let dw_err = self
                            .paged
                            .as_ref()
                            .and_then(|rt| rt.draft_windows.get(&lane.seq_id))
                            .and_then(|dw| {
                                let mut lane_arrays: Vec<&MxArray> = Vec::new();
                                dw.collect_arrays(&mut lane_arrays);
                                flush_commit_draft_arrays(
                                    &lane_arrays,
                                    false,
                                    CommitDraftEvalTarget::DraftWindow(lane.seq_id),
                                )
                                .err()
                            });
                        if let Some(err) = dw_err {
                            tracing::warn!(
                                seq_id = lane.seq_id,
                                error = %err,
                                "Muse-Glimmer optional draft-window commit eval failed; \
                                 invalidating window while keeping lane alive"
                            );
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                    if lane.has_pending_ctx {
                        let ctx_err =
                            self.scheduled_dflash_states
                                .get(&lane.seq_id)
                                .and_then(|state| {
                                    let mut lane_arrays: Vec<&MxArray> = Vec::new();
                                    state.context.collect_arrays(&mut lane_arrays);
                                    flush_commit_draft_arrays(
                                        &lane_arrays,
                                        false,
                                        CommitDraftEvalTarget::DraftContext(lane.seq_id),
                                    )
                                    .err()
                                });
                        if let Some(err) = ctx_err {
                            tracing::warn!(
                                seq_id = lane.seq_id,
                                error = %err,
                                "Muse-Glimmer draft-context commit eval failed after target KV \
                                 commit; invalidating only failing lane's draft state while \
                                 preserving target commit"
                            );
                            self.scheduled_dflash_states.remove(&lane.seq_id);
                            self.dflash2_turn_contexts.remove(&lane.seq_id);
                            if let Some(rt) = self.paged.as_mut() {
                                rt.invalidate_draft_window(lane.seq_id);
                            }
                        }
                    }
                }
            }
        }
        Ok(results)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_dflash_context_len(&self, seq: u32) -> Option<i32> {
        self.scheduled_dflash_states
            .get(&seq)
            .map(ScheduledDFlashState::logical_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prefetched_tree_lattice_key(&self, seq: u32) -> Option<(u32, u32)> {
        self.scheduled_dflash_states
            .get(&seq)
            .and_then(|s| s.prefetched_tree_lattice.as_ref())
            .map(|p| (p.anchor, p.committed))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_dflash_frontier(&mut self, seq: u32) -> Option<SpecFrontier> {
        self.verify_cache().frontier(seq)
    }

    /// Execute ragged `[sum(query_len), 1, H]` verification with cross-layer fused
    /// sandwich norms (`0..50` and into `self.final_norm` on layer `51`), supporting
    /// device-resident draft IDs and fused zero-DRAM greedy argmax.
    fn run_packed_target_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let tap_layers = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?
            .to_vec();
        let has_device = device_draft_ids.iter().any(Option::is_some);
        let total_rows_usize: usize = rows.iter().map(|(row, _)| row.query_len as usize).sum();
        let mut tokens = if has_device {
            Vec::new()
        } else {
            Vec::with_capacity(total_rows_usize)
        };
        let mut positions = Vec::with_capacity(total_rows_usize);
        let mut metadata = Vec::with_capacity(rows.len());
        for (row, ids) in rows {
            if ids.is_empty() || ids.len() != row.query_len as usize {
                return Err(Error::from_reason("invalid Muse verifier width"));
            }
            metadata.push(*row);
            if !has_device {
                tokens.extend_from_slice(ids);
            }
            for offset in 0..row.query_len {
                positions.push(
                    row.first_logical_position
                        .checked_add(offset)
                        .and_then(|p| i32::try_from(p).ok())
                        .ok_or_else(|| Error::from_reason("Muse verifier position overflow"))?,
                );
            }
        }
        for (row, ids) in rows {
            if let Some(state) = self.scheduled_dflash_states.get_mut(&row.seq_id) {
                state.open_verify_tokens = Some(ids.clone());
            }
        }

        let total_rows = total_rows_usize as i64;
        let input = if has_device {
            build_wave_device_ids(rows, device_draft_ids)?.reshape(&[total_rows, 1])?
        } else {
            MxArray::from_uint32(&tokens, &[total_rows, 1])?
        };
        let offsets = MxArray::from_int32(&positions, &[total_rows])?;
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(&input)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();

        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            // Hoist per-KV-group ragged write slot mappings ONCE per wave (2 groups
            // instead of 52 layers × N requests + 52 `eval_arrays` stalls).
            let group_slot_mappings = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let num_groups = paged.decode_windows.len();
                let mut mappings: Vec<Option<(MxArray, u32)>> = vec![None; num_groups];
                for route in paged.routes.iter().take(n_layers) {
                    let gid = route.group_id;
                    if gid >= num_groups {
                        return Err(Error::from_reason(format!(
                            "Muse layer route group_id {gid} out of bounds ({num_groups})"
                        )));
                    }
                    if mappings[gid].is_none() {
                        let adapter = paged
                            .coordinator
                            .adapter_mut(gid)
                            .map_err(Error::from_reason)?;
                        mappings[gid] = Some(
                            adapter
                                .build_ragged_slot_mapping(&metadata)
                                .map_err(Error::from_reason)?,
                        );
                    }
                }
                mappings
            };

            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .first()
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_ragged_pre_normed_pending_with_slot_mapping(
                    &hidden,
                    &normed0,
                    adapter,
                    paged_idx,
                    &metadata,
                    &offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                )?
            };

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if tap_layers.binary_search(&(index - 1)).is_ok() {
                    taps.push(prev_out.clone());
                }
                // Early-submit CB #0 after layers `0..8` on Metal so the GPU starts executing
                // target verify layers while the CPU encodes the remaining layers. Skip on
                // CUDA where splitting the 1D wave graph at Layer 8 adds CPU dispatch overhead
                // inside `mtp_verify_dispatch` without hiding GPU time.
                if index == 8
                    && n_layers > 16
                    && crate::accelerator::supports_async_overlap()
                    && !crate::accelerator::cuda_ops_available()
                {
                    MxArray::async_eval_arrays_with_context(
                        &[&prev_out, &next_normed],
                        "muse_packed_target_early_submit",
                    )?;
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .get(index)
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer.forward_paged_ragged_pre_normed_pending_with_slot_mapping(
                    &prev_out,
                    &next_normed,
                    adapter,
                    paged_idx,
                    &metadata,
                    &offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                )?
            }

            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let (last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if tap_layers.binary_search(&last_idx).is_ok() {
                taps.push(last_h);
            }
            normed
        };

        if taps.len() != tap_layers.len() {
            return Err(Error::from_reason("Muse verifier missed DFlash taps"));
        }

        let output = if greedy_argmax {
            self.project_logits_greedy_argmax(&normed_final)?
        } else if self.row_exact_decode_projections {
            crate::models::muse_glimmer::row_exact::forward_owner_spans(
                &normed_final,
                &metadata,
                |span| self.project_logits_from_normed(span),
            )?
        } else {
            self.project_logits_from_normed(&normed_final)?
        };
        Ok((output, taps))
    }

    /// True when this `MuseGlimmerInner` can execute 16-row GPU (Metal or CUDA)
    /// solo verify trees (`paged_prefill_attention_tree` + in-place
    /// `compact_kv_path_all` over vLLM BF16 SWA and INT8/BF16 Full KV pools).
    pub(crate) fn supports_metal_solo_verify_tree(&self) -> bool {
        let gpu_ok = (cfg!(target_os = "macos") && crate::accelerator::host_has_metal())
            || crate::accelerator::cuda_ops_available();
        if !gpu_ok || self.dflash2.is_none() {
            return false;
        }
        let text = &self.config.text_config;
        if text.num_key_value_heads == 0
            || !text
                .num_attention_heads
                .is_multiple_of(text.num_key_value_heads)
            || !matches!(
                text.num_attention_heads / text.num_key_value_heads,
                4 | 6 | 8 | 16
            )
            || !matches!(text.head_dim, 128 | 256)
        {
            return false;
        }
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        if rt.routes.len() < self.layers.len() {
            return false;
        }
        for gid in 0..rt.coordinator.groups().len() {
            let Ok(adapter) = rt.coordinator.adapter(gid) else {
                return false;
            };
            if !adapter.paged_prefill_attention_supported() {
                return false;
            }
            if !matches!(adapter.block_size(), 16 | 32) {
                return false;
            }
            let layout = adapter.layer_kv_pool().layout();
            if layout.keys_token_major || layout.values_token_major {
                return false;
            }
            if !matches!(
                adapter.layer_kv_pool().cache_dtype(),
                mlx_paged_attn::metal::MetalDtype::BFloat16
                    | mlx_paged_attn::metal::MetalDtype::Int8
            ) {
                return false;
            }
        }
        true
    }

    /// Reserve `rows` speculative lookahead slots atomically across all KV
    /// groups without growing outside the governor.
    fn try_reserve_solo_tree_lookahead(&mut self, seq_id: SeqId, rows: usize) -> Result<bool> {
        MuseSpecPagedCache::new(self)
            .reserve_lookahead(seq_id, rows)
            .map_err(Error::from_reason)
    }

    /// Execute a single-sequence `1..=16`-row target verify-tree forward pass
    /// directly from device-resident GPU arrays (`input_tokens_2d: [T, 1] UInt32`,
    /// `offsets: [T] Int32`, optional `[T, 2]` UInt32 `tree_rows`) with zero CPU
    /// sync, cross-layer fused sandwich norms, wave-hoisted per-group
    /// `slot_mapping`, and tap capture (returned as 2D `[T, H]` tensors).
    ///
    /// - When `greedy_argmax == true`: returns `[T]` Int32 argmax IDs.
    /// - When `greedy_argmax == false`: returns `[T, V]` softcapped logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_scheduled_verify_tree_forward_device(
        &mut self,
        seq_id: SeqId,
        anchor_pos: u32,
        input_tokens_2d: &MxArray,
        offsets: &MxArray,
        tree_rows: Option<&MxArray>,
        tree_len: usize,
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        if tree_len == 0 || tree_len > MAX_TREE_NODES {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree invalid tree_len={tree_len} (expected 1..={MAX_TREE_NODES})"
            )));
        }
        let total_rows = tree_len as i64;
        if input_tokens_2d.ndim()? != 2
            || input_tokens_2d.shape_at(0)? != total_rows
            || input_tokens_2d.shape_at(1)? != 1
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree input_tokens_2d must be [{total_rows}, 1], got {:?}",
                input_tokens_2d.shape()?.as_ref()
            )));
        }
        if offsets.ndim()? != 1
            || offsets.shape_at(0)? != total_rows
            || offsets.dtype()? != DType::Int32
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree offsets must be Int32 [{total_rows}], got {:?} {:?}",
                offsets.dtype()?,
                offsets.shape()?.as_ref()
            )));
        }
        let tap_layers = self
            .active_draft_tap_layers()
            .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?
            .to_vec();
        let metadata = [PagedRaggedRow {
            seq_id,
            first_logical_position: anchor_pos,
            query_len: tree_len as u32,
        }];
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(input_tokens_2d)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let hidden_dim = hidden.shape_at(2)?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();

        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            let group_slot_mappings = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let num_groups = paged.decode_windows.len();
                let mut mappings: Vec<Option<(MxArray, u32)>> = vec![None; num_groups];
                for route in paged.routes.iter().take(n_layers) {
                    let gid = route.group_id;
                    if gid >= num_groups {
                        return Err(Error::from_reason(format!(
                            "Muse layer route group_id {gid} out of bounds ({num_groups})"
                        )));
                    }
                    if mappings[gid].is_none() {
                        let adapter = paged
                            .coordinator
                            .adapter_mut(gid)
                            .map_err(Error::from_reason)?;
                        mappings[gid] = Some(
                            adapter
                                .build_ragged_slot_mapping(&metadata)
                                .map_err(Error::from_reason)?,
                        );
                    }
                }
                mappings
            };

            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .first()
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_ragged_pre_normed_pending_with_slot_mapping_tree(
                    &hidden,
                    &normed0,
                    adapter,
                    paged_idx,
                    &metadata,
                    offsets,
                    window,
                    self.row_exact_decode_projections,
                    slot_mapping,
                    tree_rows,
                )?
            };

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if tap_layers.binary_search(&(index - 1)).is_ok() {
                    taps.push(prev_out.reshape(&[total_rows, hidden_dim])?);
                }
                // Early-submit CB #0 after layers `0..8` so the GPU starts executing
                // target verify layers while the CPU encodes the remaining layers
                // (`prev_out` carries transitive dataflow edges through every layer
                // `0..8`'s KV pool write, prefill workspace, and optional `select_tree`).
                if index == 8 && n_layers > 16 && scheduled_async_overlap_available() {
                    MxArray::async_eval_arrays_with_context(
                        &[&prev_out, &next_normed],
                        "muse_verify_tree_early_submit",
                    )?;
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?;
                let (group_id, paged_idx) = {
                    let route = paged
                        .routes
                        .get(index)
                        .ok_or_else(|| Error::from_reason("Muse layer route missing"))?;
                    (route.group_id, route.physical_layer_ordinal as u32)
                };
                let window: PagedWindowSlot = paged.decode_windows[group_id];
                let slot_mapping = group_slot_mappings[group_id]
                    .as_ref()
                    .map(|(arr, total)| (arr, *total));
                let adapter = paged
                    .coordinator
                    .adapter_mut(group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer
                    .forward_paged_ragged_pre_normed_pending_with_slot_mapping_tree(
                        &prev_out,
                        &next_normed,
                        adapter,
                        paged_idx,
                        &metadata,
                        offsets,
                        window,
                        self.row_exact_decode_projections,
                        slot_mapping,
                        tree_rows,
                    )?;
            }

            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            let (last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if tap_layers.binary_search(&last_idx).is_ok() {
                taps.push(last_h.reshape(&[total_rows, hidden_dim])?);
            }
            normed
        };

        if taps.len() != tap_layers.len() {
            return Err(Error::from_reason(
                "Muse-Glimmer solo verify tree missed DFlash2 taps",
            ));
        }
        let normed_2d = normed_final.reshape(&[total_rows, hidden_dim])?;
        let output = self.project_logits_from_normed_2d(&normed_2d, greedy_argmax)?;
        Ok((output, taps))
    }

    /// Execute a single-sequence `1..=16`-row target verify-tree forward pass
    /// from host `tree_tokens` and `depths` by uploading to device arrays and
    /// delegating to [`Self::run_scheduled_verify_tree_forward_device`].
    pub(crate) fn run_scheduled_verify_tree_forward(
        &mut self,
        seq_id: SeqId,
        anchor_pos: u32,
        tree_tokens: &[u32],
        depths: &[i32],
        tree_rows: Option<&MxArray>,
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let tree_len = tree_tokens.len();
        if tree_len == 0 || tree_len > MAX_TREE_NODES || depths.len() != tree_len {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo verify tree invalid dimensions: tokens={tree_len}, depths={}",
                depths.len()
            )));
        }
        let mut positions = Vec::with_capacity(tree_len);
        for &d in depths {
            let d_u32 = u32::try_from(d).map_err(|_| {
                Error::from_reason(format!("Muse-Glimmer verify tree negative depth {d}"))
            })?;
            let pos = anchor_pos
                .checked_add(d_u32)
                .and_then(|p| i32::try_from(p).ok())
                .ok_or_else(|| Error::from_reason("Muse-Glimmer verify tree position overflow"))?;
            positions.push(pos);
        }
        let total_rows = tree_len as i64;
        let input = MxArray::from_uint32(tree_tokens, &[total_rows, 1])?;
        let offsets = MxArray::from_int32(&positions, &[total_rows])?;
        self.run_scheduled_verify_tree_forward_device(
            seq_id,
            anchor_pos,
            &input,
            &offsets,
            tree_rows,
            tree_len,
            greedy_argmax,
        )
    }

    /// Attempt one scheduled 16-row solo Metal verify-tree cycle (+ SAM prompt
    /// lookup) for BOTH greedy (`temperature <= 0`) and sampled (`temperature > 0`)
    /// turns. Returns `Ok(None)` BEFORE mutating RNG or KV state whenever any
    /// precondition misses, falling straight through to the 1D speculative wave.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn try_verify_scheduled_solo_tree_dflash2(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        self.try_verify_scheduled_solo_tree_dflash2_inner(req)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_verify_scheduled_solo_tree_dflash2(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        self.try_verify_scheduled_solo_tree_dflash2_inner(req)
    }

    fn clear_prefetched_tree_lattice(&mut self, seq_id: SeqId) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.clear_prefetched_tree_lattice();
        }
    }

    /// Kick any unevaluated optional `draft_window` async so consecutive solo
    /// tree cycles never accumulate unbounded lazy graph depth.
    fn flush_solo_tree_draft_window_async(&mut self, seq_id: SeqId) {
        if !scheduled_async_overlap_available() {
            return;
        }
        let mut dw_refs: Vec<&MxArray> = Vec::with_capacity(2);
        if let Some(ref rt) = self.paged
            && let Some(dw) = rt.draft_windows.get(&seq_id)
        {
            dw.collect_arrays(&mut dw_refs);
        }
        dw_refs.retain(|arr| !arr.is_available());
        if !dw_refs.is_empty()
            && let Err(err) = MxArray::async_eval_arrays_with_context(
                &dw_refs,
                "muse_scheduled_solo_tree_draft_window",
            )
        {
            tracing::warn!(
                seq_id,
                error = %err,
                "Muse-Glimmer solo tree: flushing optional draft window failed; invalidating"
            );
            if let Some(rt) = self.paged.as_mut() {
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    fn try_verify_scheduled_solo_tree_dflash2_inner(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        // 1. Check all preconditions BEFORE mutating RNG or KV state.
        if !muse_verify_tree_enabled() {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        let Some(draft_block_size) = self.dflash2.as_ref().map(|d| d.config.block_size) else {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        };
        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0);
        let penalties_no_op = req.params.repetition_penalty == 1.0
            && req.params.presence_penalty == 0.0
            && req.params.frequency_penalty == 0.0;
        let is_greedy = is_greedy_temperature(temperature) && penalties_no_op;
        let is_sampled =
            !is_greedy_temperature(temperature) && sampled_tree_params_supported(req.params);
        if (!is_greedy && !is_sampled) || req.max_nodes < 2 || req.max_depth < 1 {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        if req.params.mtp_depth < draft_block_size.max(1) {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        if self.scheduled_dflash_verify.is_some() || !self.supports_metal_solo_verify_tree() {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }
        {
            let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) else {
                return Ok(None);
            };
            if state.has_open_verify()
                || !matches!(state.context, ScheduledDraftContext::Dflash2(_))
                || state.logical_len() as u32 != req.first_position
            {
                self.clear_prefetched_tree_lattice(req.seq_id);
                return Ok(None);
            }
        }
        let anchor_pos = {
            let Some(rt) = self.paged.as_ref() else {
                self.clear_prefetched_tree_lattice(req.seq_id);
                return Ok(None);
            };
            let frontier_ok = rt
                .coordinator
                .spec_frontier(req.seq_id)
                .is_some_and(|f| f.attn_tokens == u64::from(req.first_position));
            if !frontier_ok {
                self.clear_prefetched_tree_lattice(req.seq_id);
                return Ok(None);
            }
            rt.coordinator
                .request_token_count_all(req.seq_id)
                .map_err(Error::from_reason)?
        };
        if anchor_pos != req.first_position {
            self.clear_prefetched_tree_lattice(req.seq_id);
            return Ok(None);
        }

        // 2. O(1) incremental SAM sync from `req.token_history`.
        let lookup_enabled = muse_tree_lookup_enabled();
        if lookup_enabled
            && let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id)
            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
        {
            ctx.sync_lookup_history(req.token_history);
        }

        // 3. Consume `DecodeAhead` prefetched transition lattice when `(anchor,
        //    first_position, block_size)` match; otherwise invalidate and propose fresh
        //    WITHOUT evaluating `(candidates, scores)` on host so greedy Metal zero-sync
        //    can chain `select_tree_gpu_metal` + target verify in one single eval.
        let prefetched = self
            .scheduled_dflash_states
            .get_mut(&req.seq_id)
            .and_then(|state| state.prefetched_tree_lattice.take());
        let matched_prefetch = match prefetched {
            Some(pre)
                if pre.anchor == req.anchor
                    && pre.committed == req.first_position
                    && pre.block_size == draft_block_size =>
            {
                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_DECODE_AHEAD_HITS.with(|c| c.set(c.get().saturating_add(1)));
                Some(pre)
            }
            Some(_stale) => {
                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_DECODE_AHEAD_INVALIDATIONS.with(|c| c.set(c.get().saturating_add(1)));
                None
            }
            None => None,
        };
        let used_prefetched = matched_prefetch.is_some();
        let arrays_res = if let Some(pre) = matched_prefetch {
            Ok((pre.candidates, pre.scores))
        } else {
            let state = self
                .scheduled_dflash_states
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                return Ok(None);
            };
            let draft = self
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
            let view = MuseGlimmerTargetView {
                embed_tokens: &self.embed_tokens,
                lm_head: self.lm_head.as_ref(),
            };
            ctx.cache.save_pre_propose_handles();
            ctx.propose_tree_lattice(draft, &view, req.anchor, draft_block_size)
        };
        let (candidates, scores) = match arrays_res {
            Ok(pair) => pair,
            Err(err) => {
                self.restore_scheduled_dflash_handles(req.seq_id);
                self.scheduled_dflash_states.remove(&req.seq_id);
                self.dflash2_turn_contexts.remove(&req.seq_id);
                return Err(err);
            }
        };

        // 4. Deterministic tree sizing + lookup snapshot BEFORE touching `req.rng`.
        let cap = req
            .max_nodes
            .min(req.max_depth.saturating_add(1))
            .clamp(1, MAX_TREE_NODES);
        let fixed_rows = muse_tree_fixed_rows();
        let cost_model = muse_tree_cost_model(anchor_pos, cap);
        let (effective_cap, cost_opt) = match fixed_rows {
            Some(fixed) => (cap.min(fixed).max(1), None),
            None => (cap, Some(&cost_model)),
        };
        let lookup = {
            let state = self
                .scheduled_dflash_states
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Ok(None);
            };
            ctx.prepare_lookup(lookup_enabled, req.max_depth)
        };

        // 4b. Zero-CPU-sync greedy GPU (Metal & CUDA) tree selection + target verify
        //     (1 single `eval_arrays` per cycle: on `DecodeAhead` hits
        //      (`used_prefetched == true`), `select_tree_gpu_v2` stays lazy and
        //      fuses directly into the start of the target verify CB with ZERO
        //      extra CB split / `select_fence`; on cold Cycle 0 (`!used_prefetched`),
        //      `async_eval` starts Draft + `select_tree` while CPU builds the 52L
        //      target graph).
        let gpu_tree_eligible = is_greedy
            && muse_gpu_tree_enabled()
            && matches!(
                active_backend(),
                ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
            )
            && candidates.ndim().ok() == Some(3)
            && candidates.shape_at(0).ok() == Some(1)
            && candidates.shape_at(2).ok() == Some(16);
        if gpu_tree_eligible {
            let reserve_res = (|| -> Result<Option<usize>> {
                let mut budget = effective_cap;
                if self.try_reserve_solo_tree_lookahead(req.seq_id, budget)? {
                    return Ok(Some(budget));
                }
                for fallback_cap in [12usize, 8, 4, 1] {
                    if fallback_cap >= budget {
                        continue;
                    }
                    budget = fallback_cap;
                    if self.try_reserve_solo_tree_lookahead(req.seq_id, budget)? {
                        return Ok(Some(budget));
                    }
                }
                Ok(None)
            })();
            let Some(node_budget) = (match reserve_res {
                Ok(opt) => opt,
                Err(err) => {
                    if !used_prefetched {
                        self.restore_scheduled_dflash_handles(req.seq_id);
                    }
                    return Err(err);
                }
            }) else {
                if !used_prefetched {
                    self.restore_scheduled_dflash_handles(req.seq_id);
                }
                return Ok(None);
            };

            // Stop-token pruning inside `select_tree_gpu_v2` is an efficiency
            // optimization (`clamp_dspark_cycle` enforces all stop tokens on host),
            // so clamping to `MAX_GPU_STOP_TOKENS` is always safe and keeps zero-sync.
            // Pass `cost_model: None` because `select_tree_gpu_v2` runs fixed
            // shape `T = node_budget` on the static `M=16` tile, so filling all
            // slots with real candidates costs zero extra target GPU time.
            let stop_slice = &req.stop_tokens[..req.stop_tokens.len().min(MAX_GPU_STOP_TOKENS)];
            let select_res = {
                let state = self
                    .scheduled_dflash_states
                    .get(&req.seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                    return Ok(None);
                };
                select_tree_gpu_v2(
                    &candidates,
                    &scores,
                    &lookup,
                    &ctx.lookup_acc,
                    &ctx.verify_budget,
                    req.anchor,
                    anchor_pos,
                    node_budget,
                    None,
                    stop_slice,
                )
            };
            let gpu_sel = match select_res {
                Ok(sel) => sel,
                Err(err) => {
                    if !used_prefetched {
                        self.restore_scheduled_dflash_handles(req.seq_id);
                    }
                    return Err(err);
                }
            };

            if let Some(sel) = gpu_sel {
                // On cold Cycle 0 / DecodeAhead miss (`!used_prefetched`), submit
                // Draft + `dflash2_select_tree` asynchronously so the GPU runs them
                // while the CPU builds the 52-layer target verify graph. When
                // `used_prefetched == true`, `DecodeAhead` ALREADY submitted the
                // draft + ring + draft window async — leave `sel` lazy so the
                // 1-TG `dflash2_select_tree` kernel fuses directly into the start
                // of the target verify CommandBuffer with ZERO extra CB split and
                // ZERO `select_fence` across the 52 target layers.
                if !used_prefetched {
                    let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(16);
                    submit_refs.push(&sel.tree_tokens);
                    submit_refs.push(&sel.tree_rows);
                    submit_refs.push(&sel.offsets);
                    submit_refs.push(&sel.parent);
                    submit_refs.push(&sel.node_meta);
                    if let Some(state) = self.scheduled_dflash_states.get(&req.seq_id) {
                        state.context.collect_arrays(&mut submit_refs);
                    }
                    submit_refs.retain(|arr| !arr.is_available());
                    if !submit_refs.is_empty()
                        && let Err(err) = MxArray::async_eval_arrays_with_context(
                            &submit_refs,
                            "muse_solo_tree_gpu_select",
                        )
                    {
                        self.restore_scheduled_dflash_handles(req.seq_id);
                        self.scheduled_dflash_states.remove(&req.seq_id);
                        self.dflash2_turn_contexts.remove(&req.seq_id);
                        return Err(err);
                    }
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id)
                        && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                    {
                        ctx.cache.clear_pre_propose_handles();
                    }
                    self.flush_solo_tree_draft_window_async(req.seq_id);
                }

                // Book `node_budget` placeholder (`u32::MAX`) KV slots across every
                // KV group, then build the 52-layer target verify graph from GPU
                // tensors; real `raw_tokens` patch those placeholders in-place
                // immediately after the single verify readback below.
                let placeholders = [u32::MAX; MAX_TREE_NODES];
                self.paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?
                    .coordinator
                    .record_tokens_all(req.seq_id, &placeholders[..node_budget])
                    .map_err(Error::from_reason)?;

                let use_fused_argmax = req.suppressed_open_token.is_none();
                let (out_arr, target_taps) = match (|| -> Result<(MxArray, Vec<MxArray>)> {
                    let input_2d = sel.tree_tokens.reshape(&[node_budget as i64, 1])?;
                    self.run_scheduled_verify_tree_forward_device(
                        req.seq_id,
                        anchor_pos,
                        &input_2d,
                        &sel.offsets,
                        Some(&sel.tree_rows),
                        node_budget,
                        use_fused_argmax,
                    )
                })() {
                    Ok(out) => out,
                    Err(err) => {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt
                                .coordinator
                                .rollback_last_tokens_all(req.seq_id, node_budget as u32);
                        }
                        return Err(err);
                    }
                };

                // ONE SINGLE SYNC across `[argmax_arr, sel.tree_tokens, sel.parent,
                // sel.node_meta]`, read back, reconstruct `VerifyTree` + `agreements`.
                let (target_argmax_all, raw_tokens, tree, agreements) = match (|| -> Result<_> {
                    let argmax_arr = if use_fused_argmax {
                        out_arr
                    } else {
                        let masked = match req.suppressed_open_token {
                            Some(open_id) => mask_suppressed_token(&out_arr, open_id)?,
                            None => out_arr,
                        };
                        masked.argmax(-1, Some(false))?.astype(DType::Int32)?
                    };
                    MxArray::eval_arrays_with_context(
                        &[&argmax_arr, &sel.tree_tokens, &sel.parent, &sel.node_meta],
                        "muse_solo_tree_gpu_verify",
                    )?;
                    let raw_argmax = argmax_arr.to_int32()?;
                    if raw_argmax.len() != node_budget {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer solo GPU tree argmax len {} != node_budget {node_budget}",
                            raw_argmax.len()
                        )));
                    }
                    let target_argmax_all: Vec<u32> =
                        raw_argmax.as_ref().iter().map(|&v| v as u32).collect();
                    let raw_tokens: Vec<u32> = sel.tree_tokens.to_uint32()?.to_vec();
                    if raw_tokens.len() != node_budget {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer solo GPU tree tokens len {} != node_budget {node_budget}",
                            raw_tokens.len()
                        )));
                    }
                    let raw_parent: Vec<i32> = sel.parent.to_int32()?.to_vec();
                    let raw_meta: Vec<f32> = sel.node_meta.to_float32()?.to_vec();
                    let (tree, agreements, _is_chain) =
                        VerifyTree::from_gpu_readback(&raw_tokens, &raw_parent, &raw_meta)?;
                    Ok((target_argmax_all, raw_tokens, tree, agreements))
                })() {
                    Ok(tuple) => tuple,
                    Err(err) => {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt
                                .coordinator
                                .rollback_last_tokens_all(req.seq_id, node_budget as u32);
                        }
                        return Err(err);
                    }
                };

                // Patch the `node_budget` placeholder (`u32::MAX`) entries in-place
                // across EVERY KV group (Full + SWA) with the real `raw_tokens`
                // without freeing/reallocating physical blocks or losing KV writes.
                if let Err(err) = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "Muse paged runtime missing".to_string())
                    .and_then(|rt| {
                        rt.coordinator
                            .patch_last_recorded_tokens_all(req.seq_id, &raw_tokens)
                    })
                {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt
                            .coordinator
                            .rollback_last_tokens_all(req.seq_id, node_budget as u32);
                    }
                    return Err(Error::from_reason(err));
                }

                let (walk, _lookup_accepted) = {
                    let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) else {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt
                                .coordinator
                                .rollback_last_tokens_all(req.seq_id, node_budget as u32);
                        }
                        return Err(Error::from_reason("DFlash2 owner context missing"));
                    };
                    let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                        crate::array::synchronize();
                        if let Some(rt) = self.paged.as_mut() {
                            let _ = rt
                                .coordinator
                                .rollback_last_tokens_all(req.seq_id, node_budget as u32);
                        }
                        return Err(Error::from_reason("Muse solo tree lost DFlash2 context"));
                    };
                    let pair = finalize_tree_greedy_walk(
                        &tree,
                        &target_argmax_all[..tree.len()],
                        &lookup,
                        TreeLookupSource::Agreements(&agreements),
                        &mut ctx.verify_budget,
                        &mut ctx.lookup_acc,
                    );
                    // `open.tree_len` MUST equal `node_budget` (the KV slots booked
                    // above), NOT `tree.len()`, so commit compaction and rollback
                    // account for any padded tail slots `tree.len()..node_budget`.
                    state.open_solo_tree = Some(MuseOpenSoloTree {
                        anchor_pos,
                        tree_len: node_budget,
                        tree_tokens: raw_tokens,
                        target_taps,
                    });
                    pair
                };

                #[cfg(any(test, feature = "test-hooks"))]
                MUSE_GPU_TREE_SELECT_COUNT.with(|c| c.set(c.get().saturating_add(1)));

                let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
                let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
                return Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: DsparkTreeGreedyResult {
                        emitted_tokens: walk.emitted_tokens,
                        accepted_nodes: walk.accepted_nodes,
                        is_contiguous_prefix: walk.is_contiguous_prefix,
                        draft_count,
                        tree_nodes: tree.len(),
                        accepted_draft_count,
                    },
                    trailing_empty_row_error: None,
                }));
            }
        }

        // Materialize host `DraftLattice` for the sampled solo tree path or when
        // Metal GPU tree selection is unavailable/declined.
        let lattice_res = {
            let draft = self
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
            draft.lattice_from_arrays(&candidates, &scores, draft_block_size)
        };
        let lattice = match lattice_res {
            Ok(lattice) => {
                if !used_prefetched
                    && let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id)
                    && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                {
                    ctx.cache.clear_pre_propose_handles();
                }
                lattice
            }
            Err(err) => {
                self.restore_scheduled_dflash_handles(req.seq_id);
                self.scheduled_dflash_states.remove(&req.seq_id);
                self.dflash2_turn_contexts.remove(&req.seq_id);
                return Err(err);
            }
        };
        if !used_prefetched {
            self.flush_solo_tree_draft_window_async(req.seq_id);
        }

        if is_greedy {
            let mut tree = {
                let state = self
                    .scheduled_dflash_states
                    .get(&req.seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                    return Ok(None);
                };
                if let Some(cost) = cost_opt {
                    build_verify_tree_cost_aware(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        effective_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &ctx.verify_budget,
                        &ctx.lookup_acc,
                        cost,
                    )
                } else {
                    build_verify_tree(
                        req.anchor,
                        &lattice,
                        &lookup.proposals,
                        lookup.match_len,
                        effective_cap,
                        Some(lookup.eff_max_depth),
                        false,
                        &ctx.verify_budget,
                        &ctx.lookup_acc,
                    )
                }
            };
            let mut reserved = self.try_reserve_solo_tree_lookahead(req.seq_id, tree.len())?;
            if !reserved && tree.len() > 1 {
                for fallback_cap in [8usize, 4, 1] {
                    if fallback_cap >= tree.len() {
                        continue;
                    }
                    let rebuilt = {
                        let state = self
                            .scheduled_dflash_states
                            .get(&req.seq_id)
                            .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                        let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                            return Ok(None);
                        };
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
                                &ctx.verify_budget,
                                &ctx.lookup_acc,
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
                                &ctx.verify_budget,
                                &ctx.lookup_acc,
                            )
                        }
                    };
                    if rebuilt.len() >= tree.len() {
                        continue;
                    }
                    tree = rebuilt;
                    reserved = self.try_reserve_solo_tree_lookahead(req.seq_id, tree.len())?;
                    if reserved {
                        break;
                    }
                }
            }
            if !reserved {
                return Ok(None);
            }

            let tree_len = tree.len();
            let is_chain = is_strict_linear_chain(&tree);
            let (tree_rows_arr, depths) = if is_chain {
                (None, tree.depth.clone())
            } else {
                let (encoded, depths) = verify_tree_to_muse_rows(&tree)?;
                (Some(encoded), depths)
            };

            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?
                .coordinator
                .record_tokens_all(req.seq_id, &tree.tokens)
                .map_err(Error::from_reason)?;

            let use_fused_argmax = req.suppressed_open_token.is_none();
            let (out_arr, target_taps) = match self.run_scheduled_verify_tree_forward(
                req.seq_id,
                anchor_pos,
                &tree.tokens,
                &depths,
                tree_rows_arr.as_ref(),
                use_fused_argmax,
            ) {
                Ok(out) => out,
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt
                            .coordinator
                            .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                    }
                    return Err(err);
                }
            };

            let target_argmax: Vec<u32> = match (|| -> Result<Vec<u32>> {
                let argmax_arr = if use_fused_argmax {
                    out_arr
                } else {
                    let masked = match req.suppressed_open_token {
                        Some(open_id) => mask_suppressed_token(&out_arr, open_id)?,
                        None => out_arr,
                    };
                    masked.argmax(-1, Some(false))?.astype(DType::Int32)?
                };
                MxArray::eval_arrays_with_context(
                    &[&argmax_arr],
                    "muse_scheduled_solo_tree_greedy",
                )?;
                let raw = argmax_arr.to_int32()?;
                if raw.len() != tree_len {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer solo tree greedy argmax len {} != tree_len {tree_len}",
                        raw.len()
                    )));
                }
                Ok(raw.as_ref().iter().map(|&v| v as u32).collect())
            })() {
                Ok(ids) => ids,
                Err(err) => {
                    crate::array::synchronize();
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt
                            .coordinator
                            .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                    }
                    return Err(err);
                }
            };

            let (walk, _lookup_accepted) = {
                let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) else {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt
                            .coordinator
                            .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                    }
                    return Err(Error::from_reason("DFlash2 owner context missing"));
                };
                let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                    if let Some(rt) = self.paged.as_mut() {
                        let _ = rt
                            .coordinator
                            .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                    }
                    return Err(Error::from_reason("Muse solo tree lost DFlash2 context"));
                };
                let pair = finalize_tree_greedy_walk(
                    &tree,
                    &target_argmax,
                    &lookup,
                    TreeLookupSource::Lattice(&lattice),
                    &mut ctx.verify_budget,
                    &mut ctx.lookup_acc,
                );
                state.open_solo_tree = Some(MuseOpenSoloTree {
                    anchor_pos,
                    tree_len,
                    tree_tokens: tree.tokens.clone(),
                    target_taps,
                });
                pair
            };

            let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
            let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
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

        // Exact 4-child Plackett-Luce sampled solo verify tree path.
        let temp_f32 = temperature as f32;
        let (sampled_chain_rates, mut planned_nodes) = {
            let state = self
                .scheduled_dflash_states
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Ok(None);
            };
            let rates =
                precompute_sampled_chain_rates(&lattice, &lookup, effective_cap, &ctx.lookup_acc);
            let planned = plan_sampled_verify_tree_size_with_rates(
                req.anchor,
                &lattice,
                &lookup,
                effective_cap,
                temp_f32,
                &ctx.verify_budget,
                &ctx.lookup_acc,
                cost_opt,
                &rates,
            );
            (rates, planned)
        };
        let mut reserved = self.try_reserve_solo_tree_lookahead(req.seq_id, planned_nodes)?;
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = {
                    let state = self
                        .scheduled_dflash_states
                        .get(&req.seq_id)
                        .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                    let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                        return Ok(None);
                    };
                    plan_sampled_verify_tree_size_with_rates(
                        req.anchor,
                        &lattice,
                        &lookup,
                        effective_cap.min(fallback_cap),
                        temp_f32,
                        &ctx.verify_budget,
                        &ctx.lookup_acc,
                        cost_opt,
                        &sampled_chain_rates,
                    )
                };
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                reserved = self.try_reserve_solo_tree_lookahead(req.seq_id, planned_nodes)?;
                if reserved {
                    break;
                }
            }
        }
        if !reserved {
            return Ok(None);
        }

        // Build unbiased multi-child sampled verify tree with `req.rng` AFTER reservation.
        let sampled_tree = {
            let state = self
                .scheduled_dflash_states
                .get(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &state.context else {
                return Err(Error::from_reason(
                    "Muse-Glimmer solo sampled tree lost DFlash2 context",
                ));
            };
            build_sampled_verify_tree_with_budget_and_rates(
                req.anchor,
                &lattice,
                &lookup,
                planned_nodes,
                temp_f32,
                &ctx.verify_budget,
                &ctx.lookup_acc,
                &sampled_chain_rates,
                req.rng,
            )
        };
        if sampled_tree.tree.len() > planned_nodes {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer solo sampled verify tree exceeded reserved budget: {} > {planned_nodes}",
                sampled_tree.tree.len()
            )));
        }

        let tree_len = sampled_tree.tree.len();
        let is_chain = is_strict_linear_chain(&sampled_tree.tree);
        let (tree_rows_arr, depths) = if is_chain {
            (None, sampled_tree.tree.depth.clone())
        } else {
            let (encoded, depths) = verify_tree_to_muse_rows(&sampled_tree.tree)?;
            (Some(encoded), depths)
        };

        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse paged runtime missing"))?
            .coordinator
            .record_tokens_all(req.seq_id, &sampled_tree.tree.tokens)
            .map_err(Error::from_reason)?;

        let (logits, target_taps) = match self.run_scheduled_verify_tree_forward(
            req.seq_id,
            anchor_pos,
            &sampled_tree.tree.tokens,
            &depths,
            tree_rows_arr.as_ref(),
            false,
        ) {
            Ok(out) => out,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                }
                return Err(err);
            }
        };

        let drawn_tokens: Vec<i32> = match (|| -> Result<Vec<i32>> {
            let masked_logits = if let Some(open_id) = req.suppressed_open_token {
                mask_suppressed_token(&logits, open_id)?
            } else {
                logits
            };
            let drawn_arr =
                submit_sampled_tree_rows(&masked_logits, &sampled_tree, sampling_cfg, req.rng)?;
            MxArray::eval_arrays_with_context(
                &[&drawn_arr],
                "muse_scheduled_solo_sampled_tree_accept",
            )?;
            let raw = drawn_arr.to_int32()?;
            if raw.len() != tree_len {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer solo sampled verify tree drawn len {} != tree_len {tree_len}",
                    raw.len()
                )));
            }
            Ok(raw.as_ref().to_vec())
        })() {
            Ok(ids) => ids,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                }
                return Err(err);
            }
        };

        let walk_res = (|| -> Result<_> {
            let state = self
                .scheduled_dflash_states
                .get_mut(&req.seq_id)
                .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
            let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                return Err(Error::from_reason(
                    "Muse-Glimmer solo sampled tree lost DFlash2 context",
                ));
            };
            finalize_sampled_tree_walk_deferred(
                &sampled_tree.tree,
                &drawn_tokens,
                req.stop_tokens,
                &lookup,
                &lattice,
                &mut ctx.verify_budget,
                &mut ctx.lookup_acc,
            )
        })();
        let (walked, _lookup_accepted) = match walk_res {
            Ok(pair) => pair,
            Err(err) => {
                crate::array::synchronize();
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(req.seq_id, tree_len as u32);
                }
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
        if let Some(state) = self.scheduled_dflash_states.get_mut(&req.seq_id) {
            state.open_solo_tree = Some(MuseOpenSoloTree {
                anchor_pos,
                tree_len,
                tree_tokens: sampled_tree.tree.tokens,
                target_taps,
            });
        } else {
            crate::array::synchronize();
            if let Some(rt) = self.paged.as_mut() {
                let _ = rt
                    .coordinator
                    .rollback_last_tokens_all(req.seq_id, tree_len as u32);
            }
            return Err(Error::from_reason("DFlash2 owner context missing"));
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

    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree_dflash2`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn commit_scheduled_solo_verify_tree_dflash2(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_inner(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn commit_scheduled_solo_verify_tree_dflash2(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_dflash2_inner(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
        )
    }

    fn commit_scheduled_solo_verify_tree_dflash2_inner(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        let open = self
            .scheduled_dflash_states
            .get_mut(&seq_id)
            .and_then(|state| {
                state.prefetched_tree_lattice = None;
                state.open_solo_tree.take()
            })
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Muse-Glimmer scheduled solo tree commit without open verify tree for seq {seq_id}"
                ))
            })?;
        let keep = keep_nodes.len();
        let valid_path = keep >= 1
            && keep <= open.tree_len
            && keep_nodes[0] == 0
            && keep_nodes.iter().all(|&row| row < open.tree_len)
            && keep_nodes.windows(2).all(|w| w[0] < w[1]);
        if !valid_path {
            crate::array::synchronize();
            if let Some(rt) = self.paged.as_mut() {
                let _ = rt
                    .coordinator
                    .rollback_last_tokens_all(seq_id, open.tree_len as u32);
            }
            return Err(Error::from_reason(format!(
                "Muse-Glimmer scheduled solo invalid tree commit keep_nodes={keep_nodes:?}, tree_len={}",
                open.tree_len
            )));
        }
        let contiguous =
            is_contiguous_prefix && keep_nodes.iter().enumerate().all(|(idx, &row)| row == idx);

        // 1. Compact non-contiguous KV paths (SWA BF16 kv_mode=1 + Full INT8 kv_mode=3)
        //    and recorded token provenance, then roll back rejected suffix slots.
        let committed = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Muse-Glimmer scheduled solo tree commit: paged runtime missing")
            })?;
            if !contiguous {
                if let Err(err) =
                    rt.coordinator
                        .compact_kv_path_all(seq_id, open.anchor_pos, keep_nodes)
                {
                    crate::array::synchronize();
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(seq_id, open.tree_len as u32);
                    return Err(Error::from_reason(err));
                }
                if let Err(err) = rt.coordinator.compact_recorded_tree_tokens_all(
                    seq_id,
                    open.tree_len,
                    keep_nodes,
                ) {
                    crate::array::synchronize();
                    let _ = rt
                        .coordinator
                        .rollback_last_tokens_all(seq_id, open.tree_len as u32);
                    return Err(Error::from_reason(err));
                }
            }
            let rejected = open.tree_len - keep;
            if rejected > 0 {
                rt.coordinator
                    .rollback_last_tokens_all(seq_id, rejected as u32)
                    .map_err(Error::from_reason)?;
            }
            rt.coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)?
        };

        // 2. Gather and fuse ONLY the accepted tree path's target taps into DFlash2,
        //    mirror into `DraftContextWindow`, and feed `emitted_tokens` to SAM `lookup`.
        let kept_tokens: Vec<u32> = if contiguous {
            open.tree_tokens[..keep].to_vec()
        } else {
            keep_nodes
                .iter()
                .map(|&row| open.tree_tokens[row])
                .collect()
        };
        let append_res: Result<Option<MxArray>> = match self.scheduled_dflash_states.remove(&seq_id)
        {
            Some(mut state) => {
                let res = match &mut state.context {
                    ScheduledDraftContext::Dflash2(ctx) => match self.dflash2.as_ref() {
                        Some(draft) => {
                            #[cfg(any(test, feature = "test-hooks"))]
                            let inject_append_fail =
                                TEST_FAIL_NEXT_SOLO_TREE_APPEND_TAPS.with(|c| c.replace(false));
                            #[cfg(not(any(test, feature = "test-hooks")))]
                            let inject_append_fail = false;
                            if inject_append_fail {
                                Err(Error::from_reason(
                                    "simulated solo verify tree append_taps_path failure",
                                ))
                            } else {
                                ctx.append_taps_path(
                                    draft,
                                    &open.target_taps,
                                    keep_nodes,
                                    &kept_tokens,
                                    contiguous,
                                )
                                .inspect(|_| {
                                    debug_assert_eq!(ctx.committed_len() as u32, committed);
                                })
                            }
                        }
                        None => Err(Error::from_reason("DFlash2 is not loaded")),
                    },
                    ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                        "Muse-Glimmer solo tree commit encountered legacy DFlash lane",
                    )),
                };
                match res {
                    Ok(fused_opt) => {
                        state.prefetched_tree_lattice = None;
                        if muse_tree_lookup_enabled()
                            && !emitted_tokens.is_empty()
                            && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                        {
                            ctx.observe_tokens(emitted_tokens);
                        }
                        self.scheduled_dflash_states.insert(seq_id, state);
                        Ok(fused_opt)
                    }
                    Err(err) => Err(err),
                }
            }
            None => Err(Error::from_reason("DFlash2 owner context missing")),
        };
        let append_succeeded = match append_res {
            Ok(fused_opt) => {
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq_id))
                {
                    self.record_fused_to_draft_window_decode_best_effort(
                        seq_id,
                        open.anchor_pos,
                        &fused_kept,
                    );
                }
                // Capture rolling StateDisk checkpoint BEFORE SWA pruning.
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, open.anchor_pos);
                true
            }
            Err(err) => {
                tracing::warn!(
                    seq_id,
                    error = %err,
                    "Muse-Glimmer solo tree draft-context append failed after target KV \
                     commit; invalidating draft state while preserving target commit"
                );
                self.dflash2_turn_contexts.remove(&seq_id);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                }
                false
            }
        };

        // 3. Settle KV compaction writes & prune expired SWA blocks at `committed`.
        //    - Non-overlap hosts: batch all KV groups in ONE sync eval, prune SWA,
        //      and flush draft state synchronously.
        //    - Metal / CUDA async overlap:
        //      * Group 0 (Full INT8) NEVER prunes SWA blocks and NEVER blocks here.
        //      * Group 1 (SWA BF16) only runs a blocking settle+prune when legacy
        //        cold sidecar rungs are active OR SWA has unpruned expired blocks
        //        without sufficient free headroom (or multi-seq contention).
        //      * Otherwise BOTH Group 0 & Group 1 stay async and submit in ONE
        //        combined `async_eval` together with `DecodeAhead` next-cycle draft!
        if !scheduled_async_overlap_available() {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_SOLO_TREE_COMMIT_FULL_SYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            self.settle_paged_kv_step(seq_id, MusePagedSettle::Committed(committed))?;
            let draft_eval_res = {
                let mut arrays: Vec<&MxArray> = Vec::new();
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&seq_id)
                {
                    dw.collect_arrays(&mut arrays);
                }
                if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                    state.context.collect_arrays(&mut arrays);
                }
                arrays.retain(|arr| !arr.is_available());
                if arrays.is_empty() {
                    Ok(())
                } else {
                    MxArray::eval_arrays_with_context(&arrays, "muse_scheduled_solo_tree_commit")
                }
            };
            if let Err(err) = draft_eval_res {
                tracing::warn!(
                    seq_id,
                    error = %err,
                    "Muse-Glimmer solo tree sync draft eval failed after target KV settle; \
                     invalidating draft state while preserving target commit"
                );
                self.scheduled_dflash_states.remove(&seq_id);
                self.dflash2_turn_contexts.remove(&seq_id);
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                }
            }
            return Ok(());
        }

        let (uses_state_disk, bs, active_seqs) =
            self.paged.as_ref().map_or((false, 16u32, 0usize), |rt| {
                (
                    rt.uses_state_disk(),
                    rt.coordinator.full_adapter().block_size().max(1),
                    rt.active_scheduled_seqs.len(),
                )
            });
        let headroom_blocks = (MAX_TREE_NODES as u32)
            .div_ceil(bs.max(1))
            .saturating_add(2);
        let needs_legacy_cold = !uses_state_disk && !self.cold_anchor_rungs().is_empty();
        let needs_swa_prune = needs_legacy_cold
            || (self.has_prunable_sliding_blocks(seq_id, committed)
                && !(active_seqs <= 1 && self.swa_has_free_headroom(headroom_blocks)));

        if needs_swa_prune {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_SOLO_TREE_COMMIT_SWA_ONLY_SYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            // Only Group 1 (SWA) settles before pruning Group 1's expired blocks;
            // Group 0 (Full INT8) NEVER prunes SWA blocks and stays async below.
            self.settle_sliding_kv_only(seq_id, MusePagedSettle::Committed(committed))?;
        } else {
            #[cfg(any(test, feature = "test-hooks"))]
            MUSE_SOLO_TREE_COMMIT_ASYNC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }

        // 4. `DecodeAhead` speculative next-cycle draft prefetch:
        //    First early-kick `[pending_pool_writes..., draft_context..., draft_window...]`
        //    asynchronously BEFORE building `propose_tree_lattice`, so the GPU starts
        //    executing the batched KV path commits + `append_taps_path` (`fc` + `ctx_kv`)
        //    immediately while the CPU builds the 5-layer `DecodeAhead` graph!
        //    Then submit `[candidates, scores, post-propose draft_ring...]` in a second
        //    `async_eval_arrays_with_context` call (chained behind the early-kick via
        //    MLX's GPU fence with zero CPU wait).
        let turn_cancelled = self
            .turn_cancel
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed));
        let decode_ahead_target = if append_succeeded
            && !turn_cancelled
            && muse_verify_tree_enabled()
            && self.supports_metal_solo_verify_tree()
            && let Some(&next_anchor) = emitted_tokens.last()
            && let Some(draft_block_size) = self
                .dflash2
                .as_ref()
                .map(|d| d.config.block_size)
                .filter(|&b| b > 0)
        {
            Some((next_anchor, draft_block_size))
        } else {
            None
        };

        let mut early_kicked = false;
        if decode_ahead_target.is_some() {
            let pending_pool_writes = self.collect_pending_pool_write_arrays();
            let early_kick_res = {
                let mut kick_refs: Vec<&MxArray> =
                    Vec::with_capacity(pending_pool_writes.len() + 16);
                for arr in &pending_pool_writes {
                    if !arr.is_available() {
                        kick_refs.push(arr);
                    }
                }
                if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                    state.context.collect_arrays(&mut kick_refs);
                }
                if let Some(ref rt) = self.paged
                    && let Some(dw) = rt.draft_windows.get(&seq_id)
                {
                    dw.collect_arrays(&mut kick_refs);
                }
                kick_refs.retain(|arr| !arr.is_available());
                if kick_refs.is_empty() {
                    Ok(())
                } else {
                    MxArray::async_eval_arrays_with_context(
                        &kick_refs,
                        "muse_scheduled_solo_tree_commit_kick",
                    )
                }
            };
            match early_kick_res {
                Ok(()) => {
                    early_kicked = true;
                }
                Err(err) => {
                    tracing::warn!(
                        seq_id,
                        error = %err,
                        "Muse-Glimmer solo tree early-kick async commit failed; \
                         invalidating draft state and submitting KV pool writes directly"
                    );
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                    self.submit_pending_pool_writes_async("muse_scheduled_solo_tree_kv_fallback")?;
                    return Ok(());
                }
            }
        }

        let mut built_decode_ahead = false;
        if let Some((next_anchor, draft_block_size)) = decode_ahead_target {
            let prefetch_res: Result<(MxArray, MxArray)> = (|| {
                let state = self
                    .scheduled_dflash_states
                    .get_mut(&seq_id)
                    .ok_or_else(|| Error::from_reason("DFlash2 owner context missing"))?;
                let ScheduledDraftContext::Dflash2(ctx) = &mut state.context else {
                    return Err(Error::from_reason(
                        "Muse-Glimmer solo tree lost DFlash2 context",
                    ));
                };
                let draft = self
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("DFlash2 is not loaded"))?;
                let view = MuseGlimmerTargetView {
                    embed_tokens: &self.embed_tokens,
                    lm_head: self.lm_head.as_ref(),
                };
                ctx.cache.save_pre_propose_handles();
                ctx.propose_tree_lattice(draft, &view, next_anchor, draft_block_size)
            })();
            match prefetch_res {
                Ok((candidates, scores)) => {
                    if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                        state.prefetched_tree_lattice = Some(PrefetchedTreeLattice {
                            anchor: next_anchor,
                            committed,
                            block_size: draft_block_size,
                            candidates,
                            scores,
                        });
                    }
                    built_decode_ahead = true;
                }
                Err(err) => {
                    tracing::warn!(
                        seq_id,
                        error = %err,
                        "Muse-Glimmer solo tree DecodeAhead prefetch build failed; \
                         restoring pre-propose handles while preserving target commit"
                    );
                    self.restore_scheduled_dflash_handles(seq_id);
                }
            }
        }

        // If `early_kicked` already submitted `[pending_pool_writes, append_taps_path,
        // draft_window]` and `DecodeAhead` failed to build (restoring those exact
        // already-submitted handles), nothing new remains to submit.
        if early_kicked && !built_decode_ahead {
            return Ok(());
        }

        let pending_pool_writes = if early_kicked {
            Vec::new()
        } else {
            self.collect_pending_pool_write_arrays()
        };
        let async_submit_res = {
            let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(pending_pool_writes.len() + 16);
            for arr in &pending_pool_writes {
                if !arr.is_available() {
                    submit_refs.push(arr);
                }
            }
            if let Some(state) = self.scheduled_dflash_states.get(&seq_id) {
                if let Some(ref pre) = state.prefetched_tree_lattice {
                    if !pre.candidates.is_available() {
                        submit_refs.push(&pre.candidates);
                    }
                    if !pre.scores.is_available() {
                        submit_refs.push(&pre.scores);
                    }
                }
                state.context.collect_arrays(&mut submit_refs);
            }
            if !early_kicked
                && let Some(ref rt) = self.paged
                && let Some(dw) = rt.draft_windows.get(&seq_id)
            {
                dw.collect_arrays(&mut submit_refs);
            }
            submit_refs.retain(|arr| !arr.is_available());
            if submit_refs.is_empty() {
                Ok(())
            } else {
                MxArray::async_eval_arrays_with_context(
                    &submit_refs,
                    "muse_scheduled_solo_tree_commit_async",
                )
            }
        };

        match async_submit_res {
            Ok(()) => {
                // Once `async_eval` has submitted the post-prefetch ring handles, clear
                // `pre_propose_handles` so subsequent graph operations ALWAYS observe the
                // in-flight `store_window_tail` dataflow edge.
                if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id)
                    && let ScheduledDraftContext::Dflash2(ctx) = &mut state.context
                {
                    ctx.cache.clear_pre_propose_handles();
                }
            }
            Err(err) => {
                tracing::warn!(
                    seq_id,
                    error = %err,
                    "Muse-Glimmer solo tree combined async commit/prefetch failed; \
                     dropping prefetched draft and submitting KV pool writes directly"
                );
                if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
                    state.clear_prefetched_tree_lattice();
                }
                self.restore_scheduled_dflash_handles(seq_id);
                if !early_kicked {
                    self.scheduled_dflash_states.remove(&seq_id);
                    self.dflash2_turn_contexts.remove(&seq_id);
                    if let Some(rt) = self.paged.as_mut() {
                        rt.invalidate_draft_window(seq_id);
                    }
                    self.submit_pending_pool_writes_async("muse_scheduled_solo_tree_kv_fallback")?;
                }
            }
        }
        Ok(())
    }

    /// Abort and retract an uncommitted solo verify-tree cycle for `seq_id`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn abort_scheduled_solo_verify_tree_dflash2(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2_inner(seq_id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn abort_scheduled_solo_verify_tree_dflash2(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_dflash2_inner(seq_id);
    }

    fn abort_scheduled_solo_verify_tree_dflash2_inner(&mut self, seq_id: SeqId) {
        let open = if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.clear_prefetched_tree_lattice();
            state.open_solo_tree.take()
        } else {
            None
        };
        if let Some(open) = open {
            crate::array::synchronize();
            if let Some(rt) = self.paged.as_mut() {
                let _ = rt
                    .coordinator
                    .rollback_last_tokens_all(seq_id, open.tree_len as u32);
            }
        }
    }
}

impl ScheduledDraftVerify for MuseGlimmerInner {
    type Cache<'a> = MuseSpecPagedCache<'a>;

    fn verify_cache(&mut self) -> Self::Cache<'_> {
        MuseSpecPagedCache(self)
    }

    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
        self.scheduled_dflash_verify.take()
    }

    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
        self.scheduled_dflash_verify = Some(batch);
    }

    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()> {
        let state = self.scheduled_dflash_states.get(&row.seq_id);
        if row.speculative != state.is_some()
            || state.is_some_and(|state| state.logical_len() != row.first_position as i32)
        {
            return Err(Error::from_reason(
                "DFlash owner or context frontier mismatch",
            ));
        }
        Ok(())
    }

    fn discard_draft_owner(&mut self, seq: u32) {
        self.scheduled_dflash_states.remove(&seq);
        self.dflash2_turn_contexts.remove(&seq);
    }

    fn abort_target_state(&mut self, seq: u32) {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq) {
            state.open_verify_tokens = None;
            state.clear_prefetched_tree_lattice();
        }
    }

    fn on_patch_verify_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        if let Some(state) = self.scheduled_dflash_states.get_mut(&seq_id) {
            state.open_verify_tokens = Some(tokens.to_vec());
            state.clear_prefetched_tree_lattice();
        }
        Ok(())
    }

    fn supports_batched_append_taps(&self) -> bool {
        self.dflash2.is_some()
    }

    fn append_committed_taps_batch(
        &mut self,
        items: &[(u32, &[MxArray], usize)],
    ) -> Vec<Result<()>> {
        if items.len() <= 1 || self.dflash2.is_none() {
            return items
                .iter()
                .map(|&(seq, taps, keep)| self.append_committed_taps(seq, taps, keep))
                .collect();
        }

        struct ExtractedDflash2<'a> {
            orig_idx: usize,
            seq: u32,
            state: ScheduledDFlashState,
            taps: &'a [MxArray],
            verify_tokens: Vec<u32>,
            keep: usize,
            prev_pos: u32,
        }

        let mut results: Vec<Option<Result<()>>> = (0..items.len()).map(|_| None).collect();
        let mut extracted: Vec<ExtractedDflash2<'_>> = Vec::with_capacity(items.len());
        let mut discarded_pre: Vec<SeqId> = Vec::new();

        for (i, &(seq, taps, keep)) in items.iter().enumerate() {
            match self.scheduled_dflash_states.remove(&seq) {
                None => results[i] = Some(Err(Error::from_reason("DFlash owner context missing"))),
                Some(mut state) => {
                    let verify_tokens = state.open_verify_tokens.take().unwrap_or_default();
                    state.clear_prefetched_tree_lattice();
                    if !matches!(state.context, ScheduledDraftContext::Dflash2(_)) {
                        self.scheduled_dflash_states.insert(seq, state);
                        results[i] = Some(Err(Error::from_reason(
                            "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                        )));
                        continue;
                    }
                    if keep == 0 {
                        self.scheduled_dflash_states.insert(seq, state);
                        results[i] = Some(Ok(()));
                        continue;
                    }
                    if verify_tokens.len() < keep {
                        self.dflash2_turn_contexts.remove(&seq);
                        discarded_pre.push(seq);
                        results[i] = Some(Err(Error::from_reason(format!(
                            "Muse-Glimmer DFlash2 commit token provenance len {} < keep {keep}",
                            verify_tokens.len()
                        ))));
                        continue;
                    }
                    let prev_pos = state.logical_len().max(0) as u32;
                    extracted.push(ExtractedDflash2 {
                        orig_idx: i,
                        seq,
                        state,
                        taps,
                        verify_tokens,
                        keep,
                        prev_pos,
                    });
                }
            }
        }
        if !discarded_pre.is_empty()
            && let Some(rt) = self.paged.as_mut()
        {
            for seq in discarded_pre {
                rt.invalidate_draft_window(seq);
            }
        }

        if !extracted.is_empty() {
            let mut captured_lanes: Vec<(SeqId, u32, Option<MxArray>)> =
                Vec::with_capacity(extracted.len());
            let mut discarded_seqs: Vec<SeqId> = Vec::new();

            if let Some(ref draft) = self.dflash2 {
                let mut remaining = extracted;
                while !remaining.is_empty() {
                    let take = remaining.len().min(MUSE_WAVE_LANES);
                    let tail = remaining.split_off(take);
                    let chunk = std::mem::replace(&mut remaining, tail);

                    let mut batch_chunk: Vec<ExtractedDflash2<'_>> =
                        Vec::with_capacity(chunk.len());
                    let mut rollbacks: Vec<DFlash2AppendRollback> = Vec::with_capacity(chunk.len());
                    let mut solo_chunk: Vec<ExtractedDflash2<'_>> = Vec::new();

                    if chunk.len() == 1 {
                        solo_chunk = chunk;
                    } else {
                        for e in chunk {
                            let snap = match &e.state.context {
                                ScheduledDraftContext::Dflash2(ctx) => {
                                    ctx.snapshot_for_append_lazy(e.keep)
                                }
                                ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                                    "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                )),
                            };
                            match snap {
                                Ok(rb) => {
                                    batch_chunk.push(e);
                                    rollbacks.push(rb);
                                }
                                Err(_) => solo_chunk.push(e),
                            }
                        }
                        if batch_chunk.len() == 1 {
                            rollbacks.clear();
                            solo_chunk.append(&mut batch_chunk);
                        } else if batch_chunk.len() >= 2 {
                            let rb_refs: Vec<&DFlash2AppendRollback> = rollbacks.iter().collect();
                            if DFlash2ContextCache::materialize_append_rollbacks(
                                &rb_refs,
                                "dflash2::snapshot_for_append_batch",
                            )
                            .is_err()
                            {
                                rollbacks.clear();
                                solo_chunk.append(&mut batch_chunk);
                            }
                        }
                    }

                    let run_solo_append =
                        |e: &mut ExtractedDflash2<'_>| -> Result<Option<MxArray>> {
                            let fused_opt = match &mut e.state.context {
                                ScheduledDraftContext::Dflash2(ctx) => {
                                    let fused =
                                        ctx.append_taps(draft, e.taps, &e.verify_tokens[..e.keep])?;
                                    if e.keep > 1
                                        && !ctx.lookup.is_empty()
                                        && ctx.lookup.tokens().last().copied()
                                            == Some(e.verify_tokens[0])
                                    {
                                        ctx.observe_tokens(&e.verify_tokens[1..e.keep]);
                                    }
                                    fused
                                }
                                ScheduledDraftContext::Legacy(_) => {
                                    return Err(Error::from_reason(
                                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                    ));
                                }
                            };
                            let mut solo_arrays: Vec<&MxArray> = Vec::new();
                            e.state.context.collect_arrays(&mut solo_arrays);
                            solo_arrays.retain(|arr| !arr.is_available());
                            if !solo_arrays.is_empty() {
                                flush_commit_draft_arrays(
                                    &solo_arrays,
                                    false,
                                    CommitDraftEvalTarget::DraftContext(e.seq),
                                )?;
                            }
                            Ok(fused_opt)
                        };

                    for mut e in solo_chunk {
                        match run_solo_append(&mut e) {
                            Ok(fused_opt) => {
                                self.scheduled_dflash_states.insert(e.seq, e.state);
                                self.commit_flushed_dflash_seqs.insert(e.seq);
                                results[e.orig_idx] = Some(Ok(()));
                                captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                            }
                            Err(err) => {
                                tracing::warn!(
                                    seq_id = e.seq,
                                    error = %err,
                                    "Muse-Glimmer solo draft-context append/eval failed after \
                                     target KV commit; invalidating draft state while preserving \
                                     target commit"
                                );
                                self.dflash2_turn_contexts.remove(&e.seq);
                                discarded_seqs.push(e.seq);
                                results[e.orig_idx] = Some(Ok(()));
                            }
                        }
                    }

                    if batch_chunk.is_empty() {
                        continue;
                    }

                    let per_res = {
                        let mut call_args: Vec<(&mut MuseDflash2Context, &[MxArray], &[u32])> =
                            Vec::with_capacity(batch_chunk.len());
                        for e in batch_chunk.iter_mut() {
                            if let ScheduledDraftContext::Dflash2(ctx) = &mut e.state.context {
                                call_args.push((ctx, e.taps, &e.verify_tokens[..e.keep]));
                            }
                        }
                        MuseDflash2Context::append_taps_batched(draft, &mut call_args)
                    };

                    let all_built_ok =
                        per_res.len() == batch_chunk.len() && per_res.iter().all(Result::is_ok);
                    let batch_flush_res = if all_built_ok {
                        let mut batch_arrays: Vec<&MxArray> = Vec::new();
                        for e in &batch_chunk {
                            e.state.context.collect_arrays(&mut batch_arrays);
                        }
                        batch_arrays.retain(|arr| !arr.is_available());
                        if batch_arrays.is_empty() {
                            Ok(())
                        } else {
                            flush_commit_draft_arrays(
                                &batch_arrays,
                                false,
                                CommitDraftEvalTarget::Batch,
                            )
                        }
                    } else {
                        Err(Error::from_reason(
                            "Muse-Glimmer batched DFlash2 append had per-lane build failure",
                        ))
                    };

                    match batch_flush_res {
                        Ok(()) => {
                            drop(rollbacks);
                            for (mut e, res) in batch_chunk.into_iter().zip(per_res) {
                                if let Ok(fused_opt) = res {
                                    if e.keep > 1
                                        && let ScheduledDraftContext::Dflash2(ctx) =
                                            &mut e.state.context
                                        && !ctx.lookup.is_empty()
                                        && ctx.lookup.tokens().last().copied()
                                            == Some(e.verify_tokens[0])
                                    {
                                        ctx.observe_tokens(&e.verify_tokens[1..e.keep]);
                                    }
                                    self.scheduled_dflash_states.insert(e.seq, e.state);
                                    self.commit_flushed_dflash_seqs.insert(e.seq);
                                    results[e.orig_idx] = Some(Ok(()));
                                    captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                                }
                            }
                        }
                        Err(batch_err) => {
                            // Never re-evaluate ring arrays produced by the failed shared
                            // batched `fuse_context` / `project_context_batched` graph:
                            // roll every lane back to its pre-append handles/slots and
                            // rebuild each lane with a completely independent solo graph.
                            tracing::warn!(
                                error = %batch_err,
                                lanes = batch_chunk.len(),
                                "Muse-Glimmer batched draft append/eval failed; rolling back \
                                 shared graph and rebuilding per lane independently"
                            );
                            drop(per_res);
                            for (mut e, rollback) in batch_chunk.into_iter().zip(rollbacks) {
                                let rb_res = match &mut e.state.context {
                                    ScheduledDraftContext::Dflash2(ctx) => {
                                        ctx.restore_append_rollback(rollback)
                                    }
                                    ScheduledDraftContext::Legacy(_) => Err(Error::from_reason(
                                        "Muse-Glimmer DFlash2 batch encountered legacy DFlash lane",
                                    )),
                                };
                                let lane_res = rb_res.and_then(|()| run_solo_append(&mut e));
                                match lane_res {
                                    Ok(fused_opt) => {
                                        self.scheduled_dflash_states.insert(e.seq, e.state);
                                        self.commit_flushed_dflash_seqs.insert(e.seq);
                                        results[e.orig_idx] = Some(Ok(()));
                                        captured_lanes.push((e.seq, e.prev_pos, fused_opt));
                                    }
                                    Err(err) => {
                                        tracing::warn!(
                                            seq_id = e.seq,
                                            error = %err,
                                            "Muse-Glimmer draft rollback/solo rebuild failed after \
                                             target KV commit; invalidating draft state while \
                                             preserving target commit"
                                        );
                                        self.dflash2_turn_contexts.remove(&e.seq);
                                        discarded_seqs.push(e.seq);
                                        results[e.orig_idx] = Some(Ok(()));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for e in extracted {
                    self.dflash2_turn_contexts.remove(&e.seq);
                    discarded_seqs.push(e.seq);
                    results[e.orig_idx] = Some(Err(Error::from_reason("DFlash2 is not loaded")));
                }
            }

            if !discarded_seqs.is_empty()
                && let Some(rt) = self.paged.as_mut()
            {
                for seq in discarded_seqs {
                    rt.invalidate_draft_window(seq);
                }
            }
            for (seq, prev_pos, fused_opt) in captured_lanes {
                if let Some(fused_kept) = fused_opt
                    && self
                        .paged
                        .as_ref()
                        .is_some_and(|rt| rt.seq_reuse_cache(seq))
                {
                    self.record_fused_to_draft_window_decode_best_effort(
                        seq,
                        prev_pos,
                        &fused_kept,
                    );
                }
                self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
            }
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "Muse-Glimmer scheduled DFlash2 append missing slot",
                    ))
                })
            })
            .collect()
    }

    fn append_committed_taps(&mut self, seq: u32, taps: &[MxArray], keep: usize) -> Result<()> {
        let mut state = self
            .scheduled_dflash_states
            .remove(&seq)
            .ok_or_else(|| Error::from_reason("DFlash owner context missing"))?;
        let verify_tokens = state.open_verify_tokens.take().unwrap_or_default();
        state.clear_prefetched_tree_lattice();
        let prev_pos = state.logical_len().max(0) as u32;

        match &mut state.context {
            ScheduledDraftContext::Dflash2(ctx) => {
                let Some(draft) = self.dflash2.as_ref() else {
                    self.dflash2_turn_contexts.remove(&seq);
                    if keep > 0
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.invalidate_draft_window(seq);
                    }
                    return Err(Error::from_reason("DFlash2 is not loaded"));
                };
                if verify_tokens.len() < keep {
                    self.dflash2_turn_contexts.remove(&seq);
                    if keep > 0
                        && let Some(rt) = self.paged.as_mut()
                    {
                        rt.invalidate_draft_window(seq);
                    }
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer DFlash2 commit token provenance len {} < keep {keep}",
                        verify_tokens.len()
                    )));
                }
                match ctx.append_taps(draft, taps, &verify_tokens[..keep]) {
                    Ok(fused_opt) => {
                        if keep > 1
                            && !ctx.lookup.is_empty()
                            && ctx.lookup.tokens().last().copied() == Some(verify_tokens[0])
                        {
                            ctx.observe_tokens(&verify_tokens[1..keep]);
                        }
                        self.scheduled_dflash_states.insert(seq, state);
                        if let Some(fused_kept) = fused_opt
                            && self
                                .paged
                                .as_ref()
                                .is_some_and(|rt| rt.seq_reuse_cache(seq))
                        {
                            self.record_fused_to_draft_window_decode_best_effort(
                                seq,
                                prev_pos,
                                &fused_kept,
                            );
                        }
                        if keep > 0 {
                            self.maybe_capture_decode_rolling_checkpoint_best_effort(seq, prev_pos);
                        }
                        Ok(())
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id = seq,
                            error = %err,
                            "Muse-Glimmer solo draft-context append failed after target KV \
                             commit; invalidating draft state while preserving target commit"
                        );
                        self.dflash2_turn_contexts.remove(&seq);
                        if keep > 0
                            && let Some(rt) = self.paged.as_mut()
                        {
                            rt.invalidate_draft_window(seq);
                        }
                        Ok(())
                    }
                }
            }
            ScheduledDraftContext::Legacy(ctx) => {
                let append_res: Result<()> = (|| {
                    let draft = self
                        .dflash
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("DFlash is not loaded"))?;
                    let kept = taps
                        .iter()
                        .map(|tap| tap.slice_axis(1, 0, keep as i64))
                        .collect::<Result<Vec<_>>>()?;
                    let fused = draft.fuse_context(&kept)?;
                    let position = ctx.logical_len();
                    ctx.append(draft, &fused, position)?;
                    Ok(())
                })();
                match append_res {
                    Ok(()) => {
                        self.scheduled_dflash_states.insert(seq, state);
                        Ok(())
                    }
                    Err(err) => {
                        self.dflash2_turn_contexts.remove(&seq);
                        Err(err)
                    }
                }
            }
        }
    }

    fn run_packed_target(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let all_none = vec![None; rows.len()];
        self.run_packed_target_inner(rows, &all_none, false)
    }

    fn run_packed_target_device(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        if !greedy_argmax && device_draft_ids.iter().all(Option::is_none) {
            return self.run_packed_target(rows);
        }
        self.run_packed_target_inner(rows, device_draft_ids, greedy_argmax)
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod tests {
    use super::*;
    use crate::models::gemma4::quantized_linear::LinearProj;
    use crate::models::muse_glimmer::{
        attention::MuseGlimmerAttention,
        config::MuseGlimmerDFlashConfig,
        decoder_layer::MuseGlimmerDecoderLayer,
        dflash::{DFlashAttention, DFlashLayer, DFlashModel},
        kv_cache::{WindowCarrier, paged_window_for_kind},
        mlp::MuseGlimmerMlp,
    };
    use crate::nn::{Linear, RMSNorm};
    use crate::transformer::AttentionKind;

    fn linear(input: u32, output: u32) -> LinearProj {
        let weight = Linear::new(input, output, Some(false))
            .unwrap()
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        LinearProj::Standard(Linear::from_weights(&weight, None).unwrap())
    }
    fn norm(width: u32) -> RMSNorm {
        let weight = MxArray::from_float32(&vec![1.0; width as usize], &[i64::from(width)])
            .unwrap()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        RMSNorm::from_weight(&weight, Some(1e-5)).unwrap()
    }
    fn mlp() -> MuseGlimmerMlp {
        MuseGlimmerMlp::new(linear(8, 16), linear(8, 16), linear(16, 8))
    }

    pub fn seeded_inner(seed: u64) -> Option<MuseGlimmerInner> {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner = super::super::spec_paged_settle_tests::maybe_tiny_inner()?;
        let embedding = inner
            .embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        inner.embed_tokens.set_weight(&embedding).unwrap();
        inner.final_norm = norm(8);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &inner.config.text_config,
                index,
                false,
                linear(8, 64),
                linear(8, 32),
                linear(8, 32),
                linear(64, 8),
                linear(8, 64),
            )
            .unwrap();
            inner.layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp(),
                norm(8),
                norm(8),
                norm(8),
                norm(8),
            ));
        }
        let draft = MuseGlimmerDFlashConfig {
            num_hidden_layers: 1,
            block_size: 3,
            hidden_size: 8,
            intermediate_size: 16,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            sliding_window: 16,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 500000.0,
            target_layers: vec![0, 2],
            mask_token_id: 63,
            causal: false,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            rope_layout: None,
        };
        let attention = DFlashAttention::new(
            &draft,
            linear(8, 64),
            linear(8, 32),
            linear(8, 32),
            linear(64, 8),
            norm(32),
            norm(32),
        );
        inner.dflash = Some(DFlashModel::from_loaded(
            draft,
            linear(16, 8),
            norm(8),
            vec![DFlashLayer::new(attention, mlp(), norm(8), norm(8))],
            norm(8),
        ));
        let paged = inner.paged.as_mut().unwrap();
        let kinds = [
            AttentionKind::Full,
            AttentionKind::SlidingWindow { sliding_window: 16 },
        ];
        paged.prefill_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap())
            .collect();
        paged.decode_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        Some(inner)
    }

    pub fn seeded_dflash2_inner(seed: u64) -> Option<MuseGlimmerInner> {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner =
            super::super::spec_paged_settle_tests::maybe_tiny_inner_with_shape(64, 256, 256)?;
        let embedding = inner
            .embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        inner.embed_tokens.set_weight(&embedding).unwrap();
        inner.final_norm = norm(256);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &inner.config.text_config,
                index,
                false,
                linear(256, 64),
                linear(256, 32),
                linear(256, 32),
                linear(64, 256),
                linear(256, 64),
            )
            .unwrap();
            let mlp256 = MuseGlimmerMlp::new(linear(256, 256), linear(256, 256), linear(256, 256));
            inner.layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp256,
                norm(256),
                norm(256),
                norm(256),
                norm(256),
            ));
        }
        let paged = inner.paged.as_mut().unwrap();
        let kinds = [
            AttentionKind::Full,
            AttentionKind::SlidingWindow { sliding_window: 16 },
        ];
        paged.prefill_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap())
            .collect();
        paged.decode_windows = kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        Some(inner)
    }

    /// Build a realistic `D = 128`, `G = 16` (`16` Q heads / `1` KV head),
    /// `block_size = 16`, 4-layer `[Sliding, Sliding, Sliding, Full]` Muse-Glimmer
    /// runtime with BF16 SWA (`sliding_window = 32`) and optional INT8 Full KV
    /// (`kv_mode = 3`) + 4-way row-merged `qkv_gate_proj` so tests directly
    /// exercise `muse_qkv_prep_d128`, pre-staged `q_staged`, `paged_prefill_attention_tree`,
    /// Tile-1 (`row >= 8`) KV path compaction, and greedy + sampled solo verify trees.
    pub fn seeded_d128_tree_inner(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
    ) -> Option<MuseGlimmerInner> {
        use crate::models::muse_glimmer::{
            config::MuseGlimmerConfig,
            kv_cache::{compute_layer_kv_cache_groups_hybrid, compute_layer_kv_cache_specs_hybrid},
            output_parser::{ResponseTemplate, SPEC_JSON},
        };
        use crate::nn::Embedding;
        use crate::transformer::{
            Activations, HybridKVCacheCoordinator, KVCacheDType, KvFormat,
            paged_kv_cache_adapter::PagedKVCacheAdapter,
        };
        use mlx_paged_attn::{BlockAllocator, CacheRecency, LayerKVPool, PagedAttentionConfig};
        use std::collections::{HashMap, HashSet};
        use std::sync::Arc;

        if !crate::engine::persistence::paged_kv_backend_available()
            || !(crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
            || !crate::transformer::paged_kv_cache_adapter::device_prefill_mpp_builds()
            || !unsafe { mlx_sys::mlx_paged_prefill_swa_supported() }
        {
            return None;
        }
        unsafe { mlx_sys::mlx_seed(seed) };

        let hidden_size = 256usize;
        let intermediate_size = 256usize;
        let num_heads = 16usize;
        let num_kv_heads = 1usize;
        let head_dim = 128usize;
        let vocab_size = 64usize;
        let sliding_window = 32usize;
        let block_size = 16u32;
        let q_dim = (num_heads * head_dim) as u32;
        let kv_dim = (num_kv_heads * head_dim) as u32;

        let json = format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":60,
                "video_token_id":61,"out_hidden_size":{hidden_size},
                "projector_hidden_size":{hidden_size},"projector_hidden_act":"gelu",
                "text_config":{{
                  "model_type":"muse_glimmer_text",
                  "hidden_size":{hidden_size},"intermediate_size":{intermediate_size},
                  "num_hidden_layers":4,
                  "num_attention_heads":{num_heads},"num_key_value_heads":{num_kv_heads},
                  "head_dim":{head_dim},
                  "vocab_size":{vocab_size},"sliding_window":{sliding_window},
                  "max_position_embeddings":512,
                  "rms_norm_eps":1e-5,"post_norm_eps":1e-8,
                  "qk_scale_factor":3.87,"output_multiplier":1.0,
                  "final_logit_softcapping":20.0,
                  "tie_word_embeddings":true,
                  "layer_types":["sliding_attention","sliding_attention",
                                 "sliding_attention","full_attention"],
                  "layer_rope_theta":[500000.0,500000.0,500000.0,0]}},
                "vision_config":{{"model_type":"muse_glimmer_vision",
                  "hidden_size":1536,"num_hidden_layers":50,
                  "intermediate_size":8960,"num_attention_heads":16,
                  "patch_size":14,"merge_size":2,"patch_temporal":2,
                  "pos_emb_height":32,"pos_emb_width":32,
                  "layer_norm_eps":1e-5}}}}"#
        );
        let config = MuseGlimmerConfig::from_json_str(&json).unwrap();
        let full_spec_dtype = if full_int8 {
            KVCacheDType::Int8
        } else {
            KVCacheDType::BFloat16
        };
        let specs = compute_layer_kv_cache_specs_hybrid(
            &config,
            block_size,
            full_spec_dtype,
            KVCacheDType::BFloat16,
        )
        .unwrap();
        let groups = compute_layer_kv_cache_groups_hybrid(
            &config,
            block_size,
            full_spec_dtype,
            KVCacheDType::BFloat16,
            512,
        )
        .unwrap();

        let mut adapters = Vec::with_capacity(groups.len());
        let mut group_kinds = Vec::with_capacity(groups.len());
        for group in &groups {
            let num_blocks = 64u32;
            let num_layers = group.layer_indices.len() as u32;
            let metal_dtype = match group.attention_kind {
                AttentionKind::Full if full_int8 => mlx_paged_attn::metal::MetalDtype::Int8,
                _ => mlx_paged_attn::metal::MetalDtype::BFloat16,
            };
            let pool_cfg = PagedAttentionConfig {
                block_size,
                num_kv_heads: num_kv_heads as u32,
                head_size: head_dim as u32,
                num_layers,
                ..PagedAttentionConfig::default()
            };
            let pool =
                match LayerKVPool::new_for_test(pool_cfg, num_blocks, num_layers, metal_dtype) {
                    Ok(p) => Arc::new(p),
                    Err(err) if err.contains("No Metal device found") => return None,
                    Err(err) => panic!("unexpected LayerKVPool::new_for_test failure: {err}"),
                };
            let allocator = Arc::new(std::sync::Mutex::new(BlockAllocator::new(
                num_blocks, num_blocks, block_size,
            )));
            let adapter = match group.attention_kind {
                AttentionKind::Full => PagedKVCacheAdapter::new(allocator, pool, block_size),
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(
                        allocator,
                        pool,
                        block_size,
                        sliding_window,
                        512,
                    )
                }
            }
            .unwrap();
            adapters.push(adapter);
            group_kinds.push(group.attention_kind);
        }
        let coordinator = HybridKVCacheCoordinator::new(&specs, groups, adapters, 4).unwrap();
        let mut paged = super::super::MusePagedRuntime::from_coordinator(
            coordinator,
            Vec::new(),
            Vec::new(),
            512,
            Arc::new(CacheRecency::new()),
        );
        paged.prefill_windows = group_kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();
        paged.decode_windows = group_kinds
            .iter()
            .map(|&kind| paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap())
            .collect();

        let mut embed_tokens = Embedding::new(vocab_size as u32, hidden_size as u32).unwrap();
        let emb_w = embed_tokens
            .get_weight()
            .astype(crate::array::DType::BFloat16)
            .unwrap();
        embed_tokens.set_weight(&emb_w).unwrap();
        let final_norm = norm(hidden_size as u32);
        let mut layers = Vec::with_capacity(4);
        for index in 0..4 {
            let attention = MuseGlimmerAttention::from_projections(
                &config.text_config,
                index,
                rope_traditional,
                linear(hidden_size as u32, q_dim),
                linear(hidden_size as u32, kv_dim),
                linear(hidden_size as u32, kv_dim),
                linear(q_dim, hidden_size as u32),
                linear(hidden_size as u32, q_dim),
            )
            .unwrap();
            let mlp256 = MuseGlimmerMlp::new(
                linear(hidden_size as u32, intermediate_size as u32),
                linear(hidden_size as u32, intermediate_size as u32),
                linear(intermediate_size as u32, hidden_size as u32),
            );
            layers.push(MuseGlimmerDecoderLayer::new(
                attention,
                mlp256,
                norm(hidden_size as u32),
                norm(hidden_size as u32),
                norm(hidden_size as u32),
                norm(hidden_size as u32),
            ));
        }

        Some(MuseGlimmerInner {
            model_id: super::super::next_muse_model_id(),
            embed_tokens,
            layers,
            final_norm,
            lm_head: None,
            caches: Vec::new(),
            tokenizer: None,
            response_template: Arc::new(
                ResponseTemplate::from_tokenizer_config_str(SPEC_JSON).unwrap(),
            ),
            cached_token_history: Vec::new(),
            turn_cancel: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            dflash: None,
            dflash_turn_state: None,
            dflash_context: None,
            dflash2: None,
            dflash2_identity: None,
            dflash2_turn_contexts: HashMap::new(),
            scheduled_dflash_states: HashMap::new(),
            scheduled_dflash_verify: None,
            cache_recency: Arc::new(CacheRecency::new()),
            paged: Some(paged),
            pool_guards: Vec::new(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            decode_share: super::super::DEFAULT_DECODE_SHARE,
            max_context: None,
            activations: Activations::Auto,
            kv_format: if full_int8 {
                KvFormat::Int8
            } else {
                KvFormat::Bf16
            },
            disk_options: crate::disk_tier::DiskTierOptions::default(),
            weight_bytes_cached: 0,
            row_exact_decode_projections: false,
            output_multiplier_folded: false,
            decode_tuning: crate::engine::decode_tuning::DecodeTuning::default(),
            decode_timing: None,
            active_paged_seq: 0,
            active_flat_session: false,
            sliding_cold_checkpoints: HashMap::new(),
            commit_flushed_dflash_seqs: HashSet::new(),
            prefill_runs: HashMap::new(),
            config,
        })
    }

    /// Open a custom solo verify tree (without committing yet) for unit tests
    /// exercising commit-time failure recovery after non-contiguous KV compaction.
    pub fn open_custom_solo_tree_for_test(
        inner: &mut MuseGlimmerInner,
        seq_id: SeqId,
        tree: &VerifyTree,
        suppressed_open_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        let anchor_pos = inner
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("paged runtime missing"))?
            .coordinator
            .request_token_count_all(seq_id)
            .map_err(Error::from_reason)?;
        assert!(inner.try_reserve_solo_tree_lookahead(seq_id, tree.len())?);
        let (tree_rows_arr, depths) = if is_strict_linear_chain(tree) {
            (None, tree.depth.clone())
        } else {
            let (enc, d) = verify_tree_to_muse_rows(tree)?;
            (Some(enc), d)
        };
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .record_tokens_all(seq_id, &tree.tokens)
            .map_err(Error::from_reason)?;
        let use_fused = suppressed_open_token.is_none();
        let (out_arr, target_taps) = inner.run_scheduled_verify_tree_forward(
            seq_id,
            anchor_pos,
            &tree.tokens,
            &depths,
            tree_rows_arr.as_ref(),
            use_fused,
        )?;
        let argmax_arr = if use_fused {
            out_arr
        } else {
            mask_suppressed_token(&out_arr, suppressed_open_token.unwrap())?
                .argmax(-1, Some(false))?
                .astype(DType::Int32)?
        };
        MxArray::eval_arrays_with_context(&[&argmax_arr], "muse_test_custom_tree")?;
        let argmax: Vec<u32> = argmax_arr
            .to_int32()?
            .as_ref()
            .iter()
            .map(|&v| v as u32)
            .collect();
        if let Some(state) = inner.scheduled_dflash_states.get_mut(&seq_id) {
            state.open_solo_tree = Some(MuseOpenSoloTree {
                anchor_pos,
                tree_len: tree.len(),
                tree_tokens: tree.tokens.clone(),
                target_taps,
            });
        }
        Ok(argmax)
    }

    /// Clear `target_taps` on an open solo verify tree so `append_taps_path`
    /// returns `Err(...)` during commit after target KV compaction has committed.
    pub fn clear_open_solo_tree_taps_for_test(inner: &mut MuseGlimmerInner, seq_id: SeqId) {
        if let Some(state) = inner.scheduled_dflash_states.get_mut(&seq_id)
            && let Some(open) = state.open_solo_tree.as_mut()
        {
            open.target_taps.clear();
        }
    }

    /// Expose direct verify-tree forward + non-contiguous commit for unit tests
    /// verifying Tile-1 (`row >= 8`) SWA BF16 + Full INT8 KV path compaction.
    pub fn verify_and_compact_custom_tree_for_test(
        inner: &mut MuseGlimmerInner,
        seq_id: SeqId,
        tree: &VerifyTree,
        keep_nodes: &[usize],
        emitted_tokens: &[u32],
        suppressed_open_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        let argmax = open_custom_solo_tree_for_test(inner, seq_id, tree, suppressed_open_token)?;
        let is_contig = keep_nodes.iter().enumerate().all(|(i, &r)| i == r);
        inner.commit_scheduled_solo_verify_tree_dflash2(
            seq_id,
            keep_nodes,
            is_contig,
            emitted_tokens,
        )?;
        Ok(argmax)
    }
}
