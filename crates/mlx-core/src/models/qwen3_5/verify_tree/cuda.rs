//! Shared GPU (CUDA & Metal) speculative tree-verification helpers used by
//! dense Qwen3.8 (`qwen3_5::dflash2_decode`), MoE Qwen4 (`qwen4_exp::decoder`),
//! Inkling2 (`inkling2::cuda_spec`), and Muse-Glimmer 1.5 (`muse_glimmer`).
//!
//! Deliberately leaves all GPU evaluation timing to callers (`qwen3_5` and
//! Metal zero-sync Muse-Glimmer keep tree outputs lazy until after target
//! verify; `qwen4_exp` evaluates before verify) and leaves cost-aware vs.
//! fixed-width tree selection to each caller.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::MxArray;
use crate::kernels::dflash2::SelectTreeOutputs;

use super::{
    DRAFT_SLOTS, DraftLattice, LookupAcceptance, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN,
    MAX_TREE_NODES, TreeCostModel, TreeWalkResult, VerifyBudget, VerifyTree,
};

/// Maximum number of greedy stop tokens supported by Metal `dflash2_select_tree`.
pub const MAX_GPU_STOP_TOKENS: usize = 8;

/// Outputs of Metal GPU-resident `dflash2_select_tree` (`T = node_budget`,
/// `1 <= T <= MAX_TREE_NODES`) ready for zero-CPU-sync target verification.
///
/// All 8 tensors remain lazy so callers retain full control over Metal
/// command-buffer submission and host readback timing:
/// - `tree_tokens`: `[1, T]` `UInt32` — DFS-preorder token IDs (`tree_tokens[0, 0] == anchor`;
///   reshape to `[T, 1]` as a zero-copy view for `embed_tokens.forward`).
/// - `parent`: `[T]` `Int32` — DFS-preorder parent index (`parent[0] == -1`).
/// - `depths`: `[T]` `Int32` — node depth (`depths[0] == 0`, padded tail = `1`).
/// - `ancestors_mask`: `[T]` `UInt32` — ancestor bitmask (`ancestors_mask[0] == 1`).
/// - `conv_taps`: `[T, 4]` `Int32` — GDN conv1d tap indices (`tap3 == i`).
/// - `node_meta`: `[T, 4]` `Float32` — `[draft_prob, estimate, cap, flags]` consumable by
///   [`VerifyTree::from_gpu_readback`] ONLY AFTER target verify completes.
/// - `tree_rows`: `[T, 2]` `UInt32` — `[ancestors_mask[i], depths[i] as u32]` directly
///   feedable to `paged_prefill_attention_tree` with zero host round-trip.
/// - `offsets`: `[T]` `Int32` — `anchor_pos + depths[i]` directly feedable to
///   `muse_qkv_prep_d128` with zero host round-trip.
pub struct GpuTreeSelection {
    pub tree_tokens: MxArray,
    pub parent: MxArray,
    pub depths: MxArray,
    pub ancestors_mask: MxArray,
    pub conv_taps: MxArray,
    pub node_meta: MxArray,
    pub tree_rows: MxArray,
    pub offsets: MxArray,
    pub node_budget: usize,
}

impl GpuTreeSelection {
    /// Convert into the backend-neutral 6-tensor [`SelectTreeOutputs`] bundle.
    #[inline]
    pub fn into_select_tree_outputs(self) -> SelectTreeOutputs {
        SelectTreeOutputs {
            tree_tokens: self.tree_tokens,
            parent: self.parent,
            depths: self.depths,
            ancestors_mask: self.ancestors_mask,
            conv_taps: self.conv_taps,
            node_meta: self.node_meta,
        }
    }
}

/// Snapshot of suffix-automaton lookup candidates and depth cap for one
/// speculative verification tree cycle.
pub struct TreeLookupQuery {
    pub eff_max_depth: usize,
    pub match_len: usize,
    pub proposals: Vec<u32>,
    pub lookup_len: usize,
}

/// Query `lookup_index` and compute the effective depth cap and usable lookup
/// prefix length for one speculative verification tree cycle.
pub fn prepare_tree_lookup(
    lookup_index: &LookupIndex,
    lookup_enabled: bool,
    max_depth: usize,
) -> TreeLookupQuery {
    let lookup_info = lookup_index.match_info();
    let eff_max_depth = max_depth.min(MAX_LOOKUP_CHAIN);
    let lookup_cap = MAX_LOOKUP_CHAIN.min(eff_max_depth);
    let proposals = if lookup_enabled && lookup_cap > 0 {
        lookup_index.proposals(lookup_cap)
    } else {
        Vec::new()
    };
    let lookup_len = if lookup_info.match_len >= LookupIndex::MIN_MATCH {
        proposals.len().min(MAX_LOOKUP_CHAIN)
    } else {
        0
    };
    TreeLookupQuery {
        eff_max_depth,
        match_len: lookup_info.match_len,
        proposals,
        lookup_len,
    }
}

fn pack_tree_host_inputs(
    lookup: &TreeLookupQuery,
    lookup_acceptance: &LookupAcceptance,
    verify_budget: &VerifyBudget,
) -> Result<(MxArray, MxArray, MxArray, f32, i32)> {
    let clamped_lookup = lookup
        .lookup_len
        .min(lookup.proposals.len())
        .min(MAX_LOOKUP_CHAIN);
    let mut lt = [0i32; MAX_TREE_NODES];
    for (dst, &tok) in lt
        .iter_mut()
        .zip(lookup.proposals.iter().take(clamped_lookup))
    {
        *dst = tok as i32;
    }
    let mut lr = [0.0f32; MAX_TREE_NODES * 4];
    if clamped_lookup > 0 {
        let agreements = [
            LookupAgreement::Top,
            LookupAgreement::Candidate,
            LookupAgreement::Absent,
            LookupAgreement::Unknown,
        ];
        for d in 0..clamped_lookup {
            for &ag in &agreements {
                lr[d * 4 + ag as usize] = lookup_acceptance.rate(false, lookup.match_len, d, ag);
            }
        }
    }
    let budget_acc = verify_budget.acceptance(false);
    let mut bi = [0.0f32; 8];
    bi[..DRAFT_SLOTS].copy_from_slice(&budget_acc.intercepts);

    let lookup_tokens_arr = MxArray::from_int32(&lt, &[MAX_TREE_NODES as i64])?;
    let lookup_rates_arr = MxArray::from_float32(&lr, &[MAX_TREE_NODES as i64, 4])?;
    let budget_intercepts_arr = MxArray::from_float32(&bi, &[8])?;
    Ok((
        lookup_tokens_arr,
        lookup_rates_arr,
        budget_intercepts_arr,
        budget_acc.slope,
        clamped_lookup as i32,
    ))
}

/// Low-level GPU (`mlx_dflash2_select_tree_metal` on Metal,
/// `mlx_dflash2_select_tree_v2_cuda` on CUDA) wrapper accepting pre-packed
/// device tensors (`lookup_tokens [16]`, `lookup_rates [16, 4]` or `[16]`,
/// `budget_intercepts [8]` or `[7]`).
///
/// Returns `Ok(None)` when neither Metal nor CUDA GPU is active,
/// `stop_tokens.len() > 8`, or any input contract is not met.
#[allow(clippy::too_many_arguments)]
pub fn select_tree_v2_raw(
    candidates: &MxArray,
    scores: &MxArray,
    lookup_tokens: &MxArray,
    lookup_rates: &MxArray,
    budget_intercepts: &MxArray,
    anchor: u32,
    anchor_pos: u32,
    lookup_len: i32,
    max_nodes: i32,
    max_depth: i32,
    budget_slope: f32,
    cost_model: Option<&TreeCostModel>,
    stop_tokens: &[u32],
) -> Result<Option<GpuTreeSelection>> {
    let backend = active_backend();
    if !matches!(backend, ActiveBackend::MetalGpu | ActiveBackend::CudaGpu)
        || stop_tokens.len() > MAX_GPU_STOP_TOKENS
        || !(1..=MAX_TREE_NODES as i32).contains(&max_nodes)
    {
        return Ok(None);
    }
    let (cost_enabled, cost_base_ms, cost_slope_ms, cost_min_nodes, cost_bucketed) =
        match cost_model {
            Some(c) => (
                true,
                c.base_ms as f32,
                c.slope_ms as f32,
                c.min_nodes.clamp(1, MAX_TREE_NODES) as i32,
                c.bucketed,
            ),
            None => (false, 0.0f32, 0.0f32, 1i32, false),
        };
    let stop_ptr = if stop_tokens.is_empty() {
        std::ptr::null()
    } else {
        stop_tokens.as_ptr()
    };
    let mut outputs = [std::ptr::null_mut(); 8];
    let (ok, label) = unsafe {
        match backend {
            ActiveBackend::MetalGpu => (
                sys::mlx_dflash2_select_tree_metal(
                    candidates.as_raw_ptr(),
                    scores.as_raw_ptr(),
                    lookup_tokens.as_raw_ptr(),
                    lookup_rates.as_raw_ptr(),
                    budget_intercepts.as_raw_ptr(),
                    anchor,
                    anchor_pos,
                    lookup_len,
                    max_nodes,
                    max_depth,
                    budget_slope,
                    cost_enabled,
                    cost_base_ms,
                    cost_slope_ms,
                    cost_min_nodes,
                    cost_bucketed,
                    stop_ptr,
                    stop_tokens.len() as i32,
                    outputs.as_mut_ptr(),
                ),
                "dflash2_select_tree_metal",
            ),
            ActiveBackend::CudaGpu => (
                sys::mlx_dflash2_select_tree_v2_cuda(
                    candidates.as_raw_ptr(),
                    scores.as_raw_ptr(),
                    lookup_tokens.as_raw_ptr(),
                    lookup_rates.as_raw_ptr(),
                    budget_intercepts.as_raw_ptr(),
                    anchor,
                    anchor_pos,
                    lookup_len,
                    max_nodes,
                    max_depth,
                    budget_slope,
                    cost_enabled,
                    cost_base_ms,
                    cost_slope_ms,
                    cost_min_nodes,
                    cost_bucketed,
                    stop_ptr,
                    stop_tokens.len() as i32,
                    outputs.as_mut_ptr(),
                ),
                "dflash2_select_tree_v2_cuda",
            ),
            ActiveBackend::Cpu => (false, "dflash2_select_tree_cpu"),
        }
    };
    if !ok {
        return Ok(None);
    }
    if outputs.iter().any(|p| p.is_null()) {
        for ptr in outputs {
            if !ptr.is_null() {
                unsafe { sys::mlx_array_delete(ptr) };
            }
        }
        return Err(Error::from_reason(format!(
            "mlx_{label} returned null output handle"
        )));
    }
    Ok(Some(GpuTreeSelection {
        tree_tokens: MxArray::from_handle(outputs[0], &format!("{label}:tree_tokens"))?,
        parent: MxArray::from_handle(outputs[1], &format!("{label}:parent"))?,
        depths: MxArray::from_handle(outputs[2], &format!("{label}:depths"))?,
        ancestors_mask: MxArray::from_handle(outputs[3], &format!("{label}:ancestors_mask"))?,
        conv_taps: MxArray::from_handle(outputs[4], &format!("{label}:conv_taps"))?,
        node_meta: MxArray::from_handle(outputs[5], &format!("{label}:node_meta"))?,
        tree_rows: MxArray::from_handle(outputs[6], &format!("{label}:tree_rows"))?,
        offsets: MxArray::from_handle(outputs[7], &format!("{label}:offsets"))?,
        node_budget: max_nodes as usize,
    }))
}

/// Low-level Metal `mlx_dflash2_select_tree_metal` wrapper accepting pre-packed
/// device tensors (`lookup_tokens [16]`, `lookup_rates [16, 4]` or `[16]`,
/// `budget_intercepts [8]` or `[7]`).
///
/// Returns `Ok(None)` when Metal GPU is inactive, `stop_tokens.len() > 8`, or
/// any input contract is not met.
#[allow(clippy::too_many_arguments)]
pub fn select_tree_metal_raw(
    candidates: &MxArray,
    scores: &MxArray,
    lookup_tokens: &MxArray,
    lookup_rates: &MxArray,
    budget_intercepts: &MxArray,
    anchor: u32,
    anchor_pos: u32,
    lookup_len: i32,
    max_nodes: i32,
    max_depth: i32,
    budget_slope: f32,
    cost_model: Option<&TreeCostModel>,
    stop_tokens: &[u32],
) -> Result<Option<GpuTreeSelection>> {
    if active_backend() != ActiveBackend::MetalGpu {
        return Ok(None);
    }
    select_tree_v2_raw(
        candidates,
        scores,
        lookup_tokens,
        lookup_rates,
        budget_intercepts,
        anchor,
        anchor_pos,
        lookup_len,
        max_nodes,
        max_depth,
        budget_slope,
        cost_model,
        stop_tokens,
    )
}

/// Pack host lookup tables and budget calibration into device tensors and
/// invoke GPU `dflash2_select_tree` v2 (`mlx_dflash2_select_tree_metal` on
/// Metal, `mlx_dflash2_select_tree_v2_cuda` on CUDA), producing all 8 lazy
/// outputs (`tree_tokens`, `parent`, `depths`, `ancestors_mask`, `conv_taps`,
/// `node_meta`, plus Muse-Glimmer `tree_rows [T, 2] UInt32` and
/// `offsets [T] Int32`) in a single GPU dispatch with ZERO CPU sync.
///
/// - Pass `cost_model: None` for fixed-width `T = node_budget` parity with
///   [`super::build_verify_tree`].
/// - Pass `cost_model: Some(&cost)` for exact cost-aware truncation parity with
///   [`super::build_verify_tree_cost_aware`] (actual active node count is packed
///   in `node_meta[0, 3]` bits `4..8`; trailing slots `actual_len..node_budget`
///   are padded as harmless root-0 leaf children with `is_valid = 0`).
/// - Pass `stop_tokens: &[]` for exact parity with `build_verify_tree[_cost_aware]`,
///   or up to 8 EOS/stop IDs for Splash-style greedy stop-token pruning.
#[allow(clippy::too_many_arguments)]
pub fn select_tree_gpu_v2(
    candidates: &MxArray,
    scores: &MxArray,
    lookup: &TreeLookupQuery,
    lookup_acceptance: &LookupAcceptance,
    verify_budget: &VerifyBudget,
    anchor: u32,
    anchor_pos: u32,
    node_budget: usize,
    cost_model: Option<&TreeCostModel>,
    stop_tokens: &[u32],
) -> Result<Option<GpuTreeSelection>> {
    if !matches!(
        active_backend(),
        ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
    ) || stop_tokens.len() > MAX_GPU_STOP_TOKENS
        || !(1..=MAX_TREE_NODES).contains(&node_budget)
    {
        return Ok(None);
    }
    let (lookup_tokens_arr, lookup_rates_arr, budget_intercepts_arr, budget_slope, lookup_len) =
        pack_tree_host_inputs(lookup, lookup_acceptance, verify_budget)?;
    select_tree_v2_raw(
        candidates,
        scores,
        &lookup_tokens_arr,
        &lookup_rates_arr,
        &budget_intercepts_arr,
        anchor,
        anchor_pos,
        lookup_len,
        node_budget as i32,
        lookup.eff_max_depth.min(MAX_LOOKUP_CHAIN) as i32,
        budget_slope,
        cost_model,
        stop_tokens,
    )
}

/// Metal-only alias for [`select_tree_gpu_v2`].
#[allow(clippy::too_many_arguments)]
pub fn select_tree_gpu_metal(
    candidates: &MxArray,
    scores: &MxArray,
    lookup: &TreeLookupQuery,
    lookup_acceptance: &LookupAcceptance,
    verify_budget: &VerifyBudget,
    anchor: u32,
    anchor_pos: u32,
    node_budget: usize,
    cost_model: Option<&TreeCostModel>,
    stop_tokens: &[u32],
) -> Result<Option<GpuTreeSelection>> {
    if active_backend() != ActiveBackend::MetalGpu {
        return Ok(None);
    }
    select_tree_gpu_v2(
        candidates,
        scores,
        lookup,
        lookup_acceptance,
        verify_budget,
        anchor,
        anchor_pos,
        node_budget,
        cost_model,
        stop_tokens,
    )
}

/// Pack host lookup tables and budget calibration into device tensors and
/// invoke GPU `dflash2_select_tree` on either CUDA or Metal.
///
/// Leaves all returned [`SelectTreeOutputs`] tensors lazy so callers retain
/// full control over GPU eval timing.
#[allow(clippy::too_many_arguments)]
pub fn select_tree_gpu(
    candidates: &MxArray,
    scores: &MxArray,
    lookup: &TreeLookupQuery,
    lookup_acceptance: &LookupAcceptance,
    verify_budget: &VerifyBudget,
    anchor: u32,
    node_budget: usize,
) -> Result<Option<SelectTreeOutputs>> {
    match active_backend() {
        ActiveBackend::CudaGpu => {
            let (
                lookup_tokens_arr,
                lookup_rates_arr,
                budget_intercepts_arr,
                budget_slope,
                lookup_len,
            ) = pack_tree_host_inputs(lookup, lookup_acceptance, verify_budget)?;
            crate::kernels::dflash2::select_tree_cuda(
                candidates,
                scores,
                &lookup_tokens_arr,
                &lookup_rates_arr,
                &budget_intercepts_arr,
                anchor,
                lookup_len,
                node_budget as i32,
                lookup.eff_max_depth.min(MAX_LOOKUP_CHAIN) as i32,
                budget_slope,
            )
        }
        ActiveBackend::MetalGpu => Ok(select_tree_gpu_metal(
            candidates,
            scores,
            lookup,
            lookup_acceptance,
            verify_budget,
            anchor,
            0,
            node_budget,
            None,
            &[],
        )?
        .map(GpuTreeSelection::into_select_tree_outputs)),
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Source of per-node [`LookupAgreement`] classifications for
/// [`finalize_tree_greedy_walk`].
pub enum TreeLookupSource<'a> {
    /// Host-built tree: compute agreements from the draft lattice.
    Lattice(&'a DraftLattice),
    /// GPU-selected tree: reuse agreements unpacked from `node_meta`.
    Agreements(&'a [LookupAgreement]),
}

/// Run [`VerifyTree::greedy_walk`] on `target_argmax` (length `tree.len()`),
/// update `verify_budget` and `lookup_acceptance` online estimators, and return
/// `(walk, lookup_accepted)`.
pub fn finalize_tree_greedy_walk(
    tree: &VerifyTree,
    target_argmax: &[u32],
    lookup: &TreeLookupQuery,
    source: TreeLookupSource<'_>,
    verify_budget: &mut VerifyBudget,
    lookup_acceptance: &mut LookupAcceptance,
) -> (TreeWalkResult, usize) {
    let walk = tree.greedy_walk(target_argmax);

    let labels = tree.budget_labels(&walk.emitted_tokens);
    verify_budget.observe(false, &labels);

    let mut lookup_accepted = 0usize;
    if lookup.lookup_len > 0 {
        let proposals = &lookup.proposals[..lookup.lookup_len];
        let outcome = match source {
            TreeLookupSource::Lattice(lattice) => {
                tree.lookup_outcome(proposals, &walk.emitted_tokens, lattice)
            }
            TreeLookupSource::Agreements(agreements) => {
                tree.lookup_outcome_with_agreements(proposals, &walk.emitted_tokens, agreements)
            }
        };
        lookup_acceptance.observe(false, lookup.match_len, &outcome.verified, outcome.accepted);
        lookup_accepted = outcome.accepted;
    }

    (walk, lookup_accepted)
}
