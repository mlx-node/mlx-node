//! Inkling-2-Mini DFlash2 target adapter, context wrapper, and companion discovery.
//!
//! Bridges Inkling-2-Mini's `embed_tokens + embed_norm`, shared `lm_head`
//! (`Sym-Q8_0` / `BF16`, unpadded `200058` columns, raw un-softcapped logits),
//! and 48-visit pre-layer/final-norm taps (`[5, 23, 41, 48]`) into the shared
//! [`DFlash2Model`] drafter.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};
use crate::engine::backend::DsparkProposal;
use crate::engine::params::ChatParams;
use crate::models::quantized_linear::LinearProj;
use crate::models::qwen3_5::dflash2::{
    DFlash2BatchProposalLane, DFlash2Config, DFlash2ContextCache, DFlash2Model, DFlash2TargetShape,
    DFlash2TargetView, DRAFT_RING_GUARD_SLOTS, SelectorPath, read_dflash2_config,
};
use crate::models::qwen3_5::verify_tree::{
    DRAFT_SLOTS, DraftLattice, LookupAcceptance, LookupIndex, MAX_LOOKUP_CHAIN, MAX_TREE_NODES,
    TreeCostModel, VerifyBudget, VerifyTree, build_verify_tree, build_verify_tree_cost_aware,
    cuda::{TreeLookupQuery, prepare_tree_lookup},
};
use crate::nn::Embedding;
use crate::sampling::is_greedy_temperature;
use crate::tokenizer::Qwen3Tokenizer;
use crate::tools::inkling::{
    CONTENT_INVOKE_TOOL_JSON_ID, CONTENT_MODEL_END_SAMPLING_ID, CONTENT_TEXT_ID, END_MESSAGE_ID,
    MESSAGE_MODEL_ID, MESSAGE_TOOL_ID, MESSAGE_USER_ID,
};
use crate::transformer::paged_kv_cache_adapter::SeqId;

use super::attn_res::apply_sublayer_rms_norm;
use super::dspark::Inkling2DsparkContext;
use super::kernels::{Inkling2TreeRow, encode_inkling2_tree_rows};
use super::model::Inkling2Inner;

/// Calibrated Inkling-2-Mini MoE verify-tree step-cost curve for M5 Max:
/// `min_nodes = 8` matches Splash's `max(passed, kBlockRows)` floor (never verify
/// fewer than the full 8-row DFlash2 block unless `remaining_tokens < 8` or the KV
/// pool is tight), with `Cost(T) = 14.0 + 1.2 * T` for `8..=16` (`Cost(8) = 23.6 ms`,
/// `Cost(16) = 33.2 ms`, unbucketed since Metal kernels support every `T in 1..=16`).
pub const INKLING2_TREE_COST_DEFAULT: TreeCostModel = TreeCostModel {
    base_ms: 14.0,
    slope_ms: 1.2,
    min_nodes: 8,
    bucketed: false,
};

/// Default minimum SAM suffix match length required to trigger `M = 8..16` Verify Tree
/// in [`Inkling2VerifyTreeMode::Auto`] (`MLX_INKLING2_TREE_SAM_MIN_LEN`).
pub const INKLING2_TREE_SAM_MIN_LEN_DEFAULT: usize = 4;

/// Inkling-2-Mini DFlash2 logistic acceptance prior (higher multi-slot acceptance
/// than Qwen3.8's `VerifyBudget::PRIOR`, with faster 16-cycle MAP refit).
pub const INKLING2_BUDGET_SLOPE: f64 = 0.7;
pub const INKLING2_BUDGET_INTERCEPTS: [f64; DRAFT_SLOTS] =
    [0.0, -0.15, -0.35, -0.45, -0.50, -0.55, -0.30];
pub const INKLING2_BUDGET_REFIT_CYCLES: usize = 16;

/// Verify-tree routing mode controlled by `MLX_INKLING2_VERIFY_TREE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inkling2VerifyTreeMode {
    /// Adaptive zero-sync hybrid default: run zero-sync overlapped 1D DFlash2 chain
    /// (`M=8`, `p ~ 0.5 ms`) unless SAM prompt lookup finds a suffix match of length
    /// `>= sam_trigger_len` (default 4) with continuation tokens and `remaining >= 4`.
    Auto,
    /// Always run Verify Tree + SAM (`M = 8..16`) on every greedy cycle.
    Always,
    /// Always run 1D DFlash2 chain (`M = 8`).
    Off,
}

impl Inkling2VerifyTreeMode {
    /// Parse `MLX_INKLING2_VERIFY_TREE` value (`auto|1|true|on|hybrid`, `always|force|all`,
    /// `0|false|off`; unset defaults to [`Self::Auto`]).
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Auto;
        };
        if trimmed.eq_ignore_ascii_case("0")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("off")
        {
            Self::Off
        } else if trimmed.eq_ignore_ascii_case("always")
            || trimmed.eq_ignore_ascii_case("force")
            || trimmed.eq_ignore_ascii_case("all")
        {
            Self::Always
        } else {
            Self::Auto
        }
    }
}

/// Runtime controls for Inkling-2-Mini DFlash2 verify-tree + prompt-lookup decoding.
#[derive(Clone, Copy, Debug)]
pub struct Inkling2VerifyTreePolicy {
    /// Routing mode (`MLX_INKLING2_VERIFY_TREE=auto|always|off`, default `Auto`).
    pub mode: Inkling2VerifyTreeMode,
    /// Suffix-automaton prompt lookup switch (`MLX_INKLING2_LOOKUP=0|1`, default `true`).
    pub lookup_enabled: bool,
    /// Minimum SAM suffix match length that triggers Verify Tree in [`Inkling2VerifyTreeMode::Auto`]
    /// (`MLX_INKLING2_TREE_SAM_MIN_LEN`, default `4`, clamped `3..=64`).
    pub sam_trigger_len: usize,
    /// Upper bound on tree rows (`MLX_INKLING2_MAX_TREE_ROWS`, default `16`, clamped `1..=16`).
    pub max_tree_rows: usize,
    /// `None` (`MLX_INKLING2_VERIFY_ROWS=auto`, default) uses cost-aware sizing via
    /// [`Self::cost_model`]; `Some(n)` (`all` or `<N>`) builds a fixed `min(n, max_tree_rows)` tree.
    pub fixed_rows: Option<usize>,
    /// Linear MoE step-cost curve (`MLX_INKLING2_TREE_COST_BASE` / `MLX_INKLING2_TREE_COST_SLOPE`).
    pub cost_model: TreeCostModel,
    /// Emit per-cycle tree diagnostics when `MLX_INKLING2_TREE_STATS=1`.
    pub log_stats: bool,
}

impl Default for Inkling2VerifyTreePolicy {
    fn default() -> Self {
        Self {
            mode: Inkling2VerifyTreeMode::Auto,
            lookup_enabled: true,
            sam_trigger_len: INKLING2_TREE_SAM_MIN_LEN_DEFAULT,
            max_tree_rows: MAX_TREE_NODES,
            fixed_rows: None,
            cost_model: INKLING2_TREE_COST_DEFAULT,
            log_stats: false,
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only thread-local override for `Inkling2VerifyTreePolicy::from_env().mode`
    /// so parallel unit tests can exercise `Auto`, `Always`, and `Off` deterministically
    /// without racing on process-global `MLX_INKLING2_VERIFY_TREE`.
    pub static TEST_VERIFY_TREE_MODE_OVERRIDE: std::cell::Cell<Option<Inkling2VerifyTreeMode>> =
        const { std::cell::Cell::new(None) };
}

impl Inkling2VerifyTreePolicy {
    /// Parse Inkling-2-Mini verify-tree policy from environment variables.
    pub fn from_env() -> Self {
        #[cfg(any(test, feature = "test-hooks"))]
        let mode = TEST_VERIFY_TREE_MODE_OVERRIDE
            .with(std::cell::Cell::get)
            .unwrap_or_else(|| {
                let mode_raw = std::env::var("MLX_INKLING2_VERIFY_TREE").ok();
                Inkling2VerifyTreeMode::parse(mode_raw.as_deref())
            });
        #[cfg(not(any(test, feature = "test-hooks")))]
        let mode = {
            let mode_raw = std::env::var("MLX_INKLING2_VERIFY_TREE").ok();
            Inkling2VerifyTreeMode::parse(mode_raw.as_deref())
        };
        let lookup_enabled = !matches!(
            std::env::var("MLX_INKLING2_LOOKUP")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        );
        let sam_trigger_len = std::env::var("MLX_INKLING2_TREE_SAM_MIN_LEN")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(INKLING2_TREE_SAM_MIN_LEN_DEFAULT, |n| {
                n.clamp(LookupIndex::MIN_MATCH, LookupIndex::MAX_MATCH)
            });
        let max_tree_rows = std::env::var("MLX_INKLING2_MAX_TREE_ROWS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(MAX_TREE_NODES, |n| n.clamp(1, MAX_TREE_NODES));

        let fixed_rows = std::env::var("MLX_INKLING2_VERIFY_ROWS")
            .ok()
            .and_then(|raw| {
                let s = raw.trim();
                if s.is_empty() || s.eq_ignore_ascii_case("auto") {
                    None
                } else if s.eq_ignore_ascii_case("all") {
                    Some(max_tree_rows)
                } else {
                    s.parse::<usize>().ok().map(|n| n.clamp(1, max_tree_rows))
                }
            });

        let mut cost_model = INKLING2_TREE_COST_DEFAULT;
        cost_model.min_nodes = cost_model.min_nodes.min(max_tree_rows);
        if let Some(min_nodes) = std::env::var("MLX_INKLING2_TREE_MIN_NODES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            cost_model.min_nodes = min_nodes.clamp(1, max_tree_rows);
        }
        if let Some(base) = std::env::var("MLX_INKLING2_TREE_COST_BASE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            cost_model.base_ms = base;
        }
        if let Some(slope) = std::env::var("MLX_INKLING2_TREE_COST_SLOPE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            cost_model.slope_ms = slope;
        }
        let log_stats = matches!(
            std::env::var("MLX_INKLING2_TREE_STATS")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "on" | "ON")
        );

        Self {
            mode,
            lookup_enabled,
            sam_trigger_len,
            max_tree_rows,
            fixed_rows,
            cost_model,
            log_stats,
        }
    }

    /// True when the stepper should advertise tree-verify support (so `run_dspark_turn`
    /// feeds prompt & emitted tokens into SAM lookup on every cycle).
    #[inline]
    pub fn tree_path_active(&self) -> bool {
        self.mode != Inkling2VerifyTreeMode::Off
    }

    /// O(1) per-cycle routing decision (`< 1 µs`, pure CPU, non-mutating):
    /// returns `true` when this cycle should run Verify Tree + SAM (`M = 8..16`),
    /// or `false` when it should stay on the zero-sync overlapped 1D chain (`M = 8`).
    #[inline]
    pub fn should_use_tree_cycle(&self, lookup_match_len: usize, max_depth: usize) -> bool {
        match self.mode {
            Inkling2VerifyTreeMode::Off => false,
            Inkling2VerifyTreeMode::Always => true,
            Inkling2VerifyTreeMode::Auto => {
                // `max_depth >= 3` corresponds to `remaining >= 4` tokens.
                self.lookup_enabled && max_depth >= 3 && lookup_match_len >= self.sam_trigger_len
            }
        }
    }

    /// Build a DFS-preorder [`VerifyTree`] for one greedy Inkling-2-Mini DFlash2 cycle,
    /// combining the Markov `lattice`, suffix-automaton `lookup`, calibrated `verify_budget`,
    /// and either cost-aware MoE sizing (`fixed_rows == None`) or a fixed node cap.
    pub fn build_tree(
        &self,
        anchor: u32,
        lattice: &DraftLattice,
        lookup: &TreeLookupQuery,
        max_nodes: usize,
        verify_budget: &VerifyBudget,
        lookup_acc: &LookupAcceptance,
    ) -> VerifyTree {
        let cap = max_nodes.min(self.max_tree_rows).clamp(1, MAX_TREE_NODES);
        match self.fixed_rows {
            Some(fixed) => build_verify_tree(
                anchor,
                lattice,
                &lookup.proposals,
                lookup.match_len,
                cap.min(fixed).max(1),
                Some(lookup.eff_max_depth),
                false,
                verify_budget,
                lookup_acc,
            ),
            None => build_verify_tree_cost_aware(
                anchor,
                lattice,
                &lookup.proposals,
                lookup.match_len,
                cap,
                Some(lookup.eff_max_depth),
                false,
                verify_budget,
                lookup_acc,
                &self.cost_model,
            ),
        }
    }
}

/// Returns `true` iff `tree` is a strict linear chain `[0 -> 1 -> ... -> M-1]`
/// where `parent[0] == -1`, `depth[0] == 0`, and every child `i > 0` has
/// `parent[i] == i - 1` and `depth[i] == i`. Any branching tree returns `false`.
pub fn is_strict_linear_chain(tree: &VerifyTree) -> bool {
    !tree.is_empty()
        && tree.parent[0] == -1
        && tree.depth[0] == 0
        && (1..tree.len()).all(|i| tree.parent[i] == (i as i32) - 1 && tree.depth[i] == i as i32)
}

/// Convert a DFS-preorder [`VerifyTree`] into Track 2's packed `[T, 2]` `UInt32`
/// tree descriptor plus per-node `depths` (`Vec<u16>`).
///
/// Validates all topological and ancestor-mask invariants required by
/// `inkling2_paged_attention` and the 4 tree ShortConv kernels:
/// - `1 <= T <= MAX_TREE_NODES` (`16`)
/// - Root `0`: `parent == u16::MAX`, `depth == 0`, `ancestors == 1`
/// - Every child `i > 0`: `0 <= parent[i] < i`, `depth[i] == depth[parent[i]] + 1`,
///   and `ancestors[i]` contains both self bit `1 << i` and `ancestors[parent[i]]`
pub fn verify_tree_to_inkling2_rows(tree: &VerifyTree) -> Result<(MxArray, Vec<u16>)> {
    let t = tree.len();
    if t == 0 || t > MAX_TREE_NODES {
        return Err(Error::from_reason(format!(
            "Inkling2 verify tree length {t} outside 1..={MAX_TREE_NODES}"
        )));
    }
    let mut rows = Vec::with_capacity(t);
    let mut depths = Vec::with_capacity(t);
    for i in 0..t {
        let parent_i32 = tree.parent[i];
        let depth_i32 = tree.depth[i];
        let mask = tree.ancestors_mask[i];
        let parent = if i == 0 {
            if parent_i32 != -1 || depth_i32 != 0 || mask != 1 {
                return Err(Error::from_reason(format!(
                    "Inkling2 verify tree root invariant violated: parent={parent_i32} depth={depth_i32} mask={mask:#x}"
                )));
            }
            u16::MAX
        } else {
            if parent_i32 < 0 || (parent_i32 as usize) >= i {
                return Err(Error::from_reason(format!(
                    "Inkling2 verify tree non-topological parent[{i}]={parent_i32}"
                )));
            }
            let parent_idx = parent_i32 as usize;
            let expected_depth = tree.depth[parent_idx] + 1;
            if depth_i32 != expected_depth || depth_i32 > MAX_TREE_NODES as i32 {
                return Err(Error::from_reason(format!(
                    "Inkling2 verify tree invalid depth[{i}]={depth_i32} (expected {expected_depth})"
                )));
            }
            let parent_mask = tree.ancestors_mask[parent_idx];
            if (mask & (1u32 << i)) == 0 || (mask & parent_mask) != parent_mask {
                return Err(Error::from_reason(format!(
                    "Inkling2 verify tree ancestors[{i}]={mask:#x} inconsistent with self/parent {parent_mask:#x}"
                )));
            }
            parent_i32 as u16
        };
        let depth = depth_i32 as u16;
        rows.push(Inkling2TreeRow {
            ancestors: mask,
            parent,
            depth,
        });
        depths.push(depth);
    }
    let encoded = encode_inkling2_tree_rows(&rows)?;
    Ok((encoded, depths))
}

/// Pack `1..=4` lane-local [`VerifyTree`]s (or `None` for 1-row AR peers) into
/// ONE `[sum(T_i), 2]` `UInt32` MLX array + concatenated per-row `depths`
/// (`sum(T_i) <= 32`, per-lane `1 <= T_i <= 16`) for multi-lane CUDA VerifyTree.
pub fn verify_trees_to_inkling2_rows(trees: &[Option<&VerifyTree>]) -> Result<(MxArray, Vec<u16>)> {
    if trees.is_empty() {
        return Err(Error::from_reason(
            "Inkling2 multi-lane verify_trees_to_inkling2_rows: empty lanes",
        ));
    }
    let mut total_rows = 0usize;
    for lane_tree in trees {
        let len = lane_tree.map_or(1, VerifyTree::len);
        if len == 0 || len > MAX_TREE_NODES {
            return Err(Error::from_reason(format!(
                "Inkling2 multi-lane verify tree length {len} outside 1..={MAX_TREE_NODES}"
            )));
        }
        total_rows = total_rows.saturating_add(len);
    }
    if total_rows == 0 || total_rows > 32 {
        return Err(Error::from_reason(format!(
            "Inkling2 multi-lane verify tree total_rows {total_rows} outside 1..=32"
        )));
    }
    let mut packed = Vec::with_capacity(total_rows * 2);
    let mut depths = Vec::with_capacity(total_rows);
    for lane_tree in trees {
        match lane_tree {
            None => {
                // 1-row AR peer identity tree: root 0 with ancestors=1, parent=u16::MAX, depth=0.
                packed.push(1u32);
                packed.push(u32::from(u16::MAX));
                depths.push(0u16);
            }
            Some(tree) => {
                let t = tree.len();
                for i in 0..t {
                    let parent_i32 = tree.parent[i];
                    let depth_i32 = tree.depth[i];
                    let mask = tree.ancestors_mask[i];
                    let parent = if i == 0 {
                        if parent_i32 != -1 || depth_i32 != 0 || mask != 1 {
                            return Err(Error::from_reason(format!(
                                "Inkling2 multi-lane verify tree root invariant violated: parent={parent_i32} depth={depth_i32} mask={mask:#x}"
                            )));
                        }
                        u16::MAX
                    } else {
                        if parent_i32 < 0 || (parent_i32 as usize) >= i {
                            return Err(Error::from_reason(format!(
                                "Inkling2 multi-lane verify tree non-topological parent[{i}]={parent_i32}"
                            )));
                        }
                        let parent_idx = parent_i32 as usize;
                        let expected_depth = tree.depth[parent_idx] + 1;
                        if depth_i32 != expected_depth || depth_i32 > MAX_TREE_NODES as i32 {
                            return Err(Error::from_reason(format!(
                                "Inkling2 multi-lane verify tree invalid depth[{i}]={depth_i32} (expected {expected_depth})"
                            )));
                        }
                        let parent_mask = tree.ancestors_mask[parent_idx];
                        if (mask & (1u32 << i)) == 0 || (mask & parent_mask) != parent_mask {
                            return Err(Error::from_reason(format!(
                                "Inkling2 multi-lane verify tree ancestors[{i}]={mask:#x} inconsistent with self/parent {parent_mask:#x}"
                            )));
                        }
                        parent_i32 as u16
                    };
                    let depth = depth_i32 as u16;
                    packed.push(mask);
                    packed.push((u32::from(depth) << 16) | u32::from(parent));
                    depths.push(depth);
                }
            }
        }
    }
    let encoded = MxArray::from_uint32(&packed, &[total_rows as i64, 2])?;
    Ok((encoded, depths))
}

/// Inkling-2-Mini target view for [`DFlash2Model`]:
/// - [`Self::embed`] runs `embed_tokens` followed by `embed_norm` in BF16 (matching
///   Splash `Inkling2LoopTarget::addDraftEmbedding`).
/// - [`Self::logits`] projects ONLY the `L` proposal rows (`project_proposals_only() == true`)
///   through the target's shared `Sym-Q8_0` or `BF16` `lm_head` across the active
///   unpadded vocabulary `[0..200058)` with **no** softcap (`softcap = 0.0`, since
///   Inkling-2-Mini DFlash2 applies `final_logit_softcapping = 30.0` in the selector
///   after edge correction).
pub struct Inkling2TargetView<'a> {
    pub embed_tokens: &'a Embedding,
    pub embed_norm: &'a MxArray,
    pub lm_head: &'a LinearProj,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub lm_head_bf16_unpadded: Option<&'a MxArray>,
    pub rms_norm_eps: f32,
    pub unpadded_vocab_size: usize,
}

impl DFlash2TargetView for Inkling2TargetView<'_> {
    fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> Result<MxArray> {
        let raw = self.embed_tokens.forward(block)?;
        let batch = raw.shape_at(0)?;
        let rows = raw.shape_at(1)?;
        let hidden = raw.shape_at(2)?;
        let total_rows = batch * rows;
        let flat = raw.reshape(&[total_rows, hidden])?;
        let normed =
            apply_sublayer_rms_norm(&flat, self.embed_norm, self.rms_norm_eps, DType::BFloat16)?;
        normed.reshape(&[batch, rows, hidden])
    }

    fn logits(&mut self, hidden: &MxArray) -> Result<MxArray> {
        let batch = hidden.shape_at(0)?;
        let rows = hidden.shape_at(1)?;
        let dim = hidden.shape_at(2)?;
        let total_rows = batch * rows;
        let x2d_raw = hidden.reshape(&[total_rows, dim])?;
        let x2d = if x2d_raw.dtype()? == DType::BFloat16 {
            x2d_raw
        } else {
            x2d_raw.astype(DType::BFloat16)?
        };

        #[cfg(target_os = "macos")]
        if let LinearProj::Quantized(ql) = self.lm_head
            && ql.is_symmetric_q8()
            && unsafe { mlx_sys::mlx_metal_is_available() }
            && (1..=32).contains(&total_rows)
            && dim > 0
            && dim % 32 == 0
        {
            let w = ql.get_weight();
            let sc = ql.get_scales();
            let vocab_cols = w.shape_at(0)? as usize;
            let out_cols = self.unpadded_vocab_size.min(vocab_cols);
            let logits_2d = super::kernels::inkling2_lm_head_q8_bf16(
                &x2d,
                w,
                sc,
                out_cols,
                0.0,
                DType::Float32,
            )?;
            return logits_2d.reshape(&[batch, rows, out_cols as i64]);
        }

        #[cfg(target_os = "macos")]
        if let LinearProj::Standard(lin) = self.lm_head
            && lin.get_bias().is_none()
            && unsafe { mlx_sys::mlx_metal_is_available() }
            && (1..=32).contains(&total_rows)
            && dim > 0
            && dim % 4 == 0
        {
            let w = lin.get_weight();
            if w.dtype()? == DType::BFloat16 {
                let vocab_cols = w.shape_at(0)? as usize;
                let out_cols = self.unpadded_vocab_size.min(vocab_cols);
                let w_unpadded_owned;
                let w_unpadded = if let Some(cached) = self.lm_head_bf16_unpadded
                    && cached.shape_at(0)? as usize == out_cols
                {
                    cached
                } else if out_cols < vocab_cols {
                    w_unpadded_owned = w.slice_axis(0, 0, out_cols as i64)?;
                    &w_unpadded_owned
                } else {
                    &w
                };
                let logits_2d = super::kernels::inkling2_bf16_linear(&x2d, w_unpadded)?;
                return logits_2d.reshape(&[batch, rows, out_cols as i64]);
            }
        }

        if crate::kernels::inkling2::sm80_available() && (1..=32).contains(&total_rows) {
            let fast = match self.lm_head {
                LinearProj::Quantized(ql)
                    if ql.grouped_moe_plain_projection()
                        && ql.mode() == crate::models::quantized_linear::DEFAULT_QUANT_MODE
                        && ql.bits() == 8
                        && ql.group_size() == 32 =>
                {
                    let vocab_cols = ql.get_weight().shape_at(0)? as usize;
                    let out_cols = self.unpadded_vocab_size.min(vocab_cols);
                    let biases = if ql.is_symmetric_q8() {
                        Some(None)
                    } else {
                        ql.get_biases().map(Some)
                    };
                    if let (Some(biases), Ok(unpadded_i32)) = (biases, i32::try_from(out_cols)) {
                        crate::kernels::inkling2::lm_head_softcap_cuda(
                            &x2d,
                            ql.get_weight(),
                            Some(ql.get_scales()),
                            biases,
                            unpadded_i32,
                            0.0,
                            crate::kernels::inkling2::LmHeadOutMode::LogitsF32,
                        )?
                        .map(|logits_2d| (logits_2d, out_cols))
                    } else {
                        None
                    }
                }
                LinearProj::Standard(lin)
                    if lin.get_bias().is_none() && lin.get_weight().dtype()? == DType::BFloat16 =>
                {
                    let w = lin.get_weight();
                    let vocab_cols = w.shape_at(0)? as usize;
                    let out_cols = self.unpadded_vocab_size.min(vocab_cols);
                    if let Ok(unpadded_i32) = i32::try_from(out_cols) {
                        crate::kernels::inkling2::lm_head_softcap_cuda(
                            &x2d,
                            &w,
                            None,
                            None,
                            unpadded_i32,
                            0.0,
                            crate::kernels::inkling2::LmHeadOutMode::LogitsF32,
                        )?
                        .map(|logits_2d| (logits_2d, out_cols))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((logits_2d, out_cols)) = fast {
                return logits_2d.reshape(&[batch, rows, out_cols as i64]);
            }
        }

        let raw_2d = super::attention::forward_linear_proj_fast(self.lm_head, &x2d)?;
        let vocab_cols = raw_2d.shape_at(1)? as usize;
        let out_cols = self.unpadded_vocab_size.min(vocab_cols);
        let sliced = if out_cols < vocab_cols {
            raw_2d.slice_axis(1, 0, out_cols as i64)?
        } else {
            raw_2d
        };
        sliced.reshape(&[batch, rows, out_cols as i64])
    }

    fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
        None
    }

    fn target_lm_head_proj(&self) -> Option<&LinearProj> {
        Some(self.lm_head)
    }

    fn project_proposals_only(&self) -> bool {
        true
    }
}

/// Maximum tokens retained inside the secondary JSON-escaped / line-number-stripped
/// tool-call suffix automaton (`tool_sam`) after compaction.
pub const TOOL_SAM_MAX_TOKENS: usize = 32_768;

/// Compaction threshold for `tool_sam` (`1.5x` hysteresis, matching
/// [`LookupIndex`]'s amortized rebuild window): `tool_sam` grows up to `49_152`
/// tokens without rebuilding, then compacts back down to the trailing
/// [`TOOL_SAM_MAX_TOKENS`] (`32_768`) once every `16_384` appended tokens.
pub const TOOL_SAM_COMPACT_THRESHOLD: usize = TOOL_SAM_MAX_TOKENS + TOOL_SAM_MAX_TOKENS / 2;

/// Sentinel token separating distinct ingested tool payloads inside `tool_sam` so
/// lookup continuations never bleed across unrelated tool outputs.
pub const TOOL_SAM_SENTINEL: u32 = u32::MAX - 1;

/// Match leading line-number prefix `^\s*\d{1,7}(?:\t|: |\| |→)` on a single line
/// and return the byte offset immediately after the delimiter when matched.
fn match_line_number_prefix(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    let digit_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let digit_count = i - digit_start;
    if !(1..=7).contains(&digit_count) {
        return None;
    }
    let rest = &line[i..];
    if rest.starts_with('\t') {
        Some(i + 1)
    } else if rest.starts_with(": ") || rest.starts_with("| ") {
        Some(i + 2)
    } else if rest.starts_with('→') {
        Some(i + '→'.len_utf8())
    } else {
        None
    }
}

/// Strip line-number prefixes (`^\s*\d{1,7}(?:\t|: |\| |→)`) from `text` when
/// at least 3 lines match. Returns `(stripped_text, true)` when stripped, or
/// `(text.to_string(), false)` otherwise.
pub fn strip_line_number_prefixes(text: &str) -> (String, bool) {
    let mut matched_lines = 0usize;
    for line in text.split('\n') {
        if match_line_number_prefix(line).is_some() {
            matched_lines += 1;
            if matched_lines >= 3 {
                break;
            }
        }
    }
    if matched_lines < 3 {
        return (text.to_string(), false);
    }
    let mut out = String::with_capacity(text.len());
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if let Some(after) = match_line_number_prefix(line) {
            out.push_str(&line[after..]);
        } else {
            out.push_str(line);
        }
    }
    (out, true)
}

/// JSON-escape `text` as a JSON string literal without its outer double quotes.
pub fn json_escape_inner(text: &str) -> Option<String> {
    let quoted = serde_json::to_string(text).ok()?;
    if quoted.len() >= 2 && quoted.starts_with('"') && quoted.ends_with('"') {
        Some(quoted[1..quoted.len() - 1].to_string())
    } else {
        None
    }
}

/// Append `tokens` into `tool_sam` with `1.5x` hysteresis: appends directly
/// while `tool_sam.len() + tokens.len() <= TOOL_SAM_COMPACT_THRESHOLD` (`49_152`),
/// and only rebuilds back down to the trailing [`TOOL_SAM_MAX_TOKENS`] (`32_768`)
/// tokens once the threshold is exceeded.
fn append_capped_tool_sam(tool_sam: &mut LookupIndex, tokens: &[u32]) {
    if tokens.is_empty() {
        return;
    }
    if tool_sam.len().saturating_add(tokens.len()) <= TOOL_SAM_COMPACT_THRESHOLD {
        tool_sam.append(tokens);
        return;
    }
    let keep_new = tokens.len().min(TOOL_SAM_MAX_TOKENS);
    let new_tail = &tokens[tokens.len() - keep_new..];
    let keep_old = TOOL_SAM_MAX_TOKENS.saturating_sub(keep_new);
    let mut combined = Vec::with_capacity(keep_old + keep_new);
    if keep_old > 0 {
        let old = tool_sam.tokens();
        let old_start = old.len().saturating_sub(keep_old);
        combined.extend_from_slice(&old[old_start..]);
    }
    combined.extend_from_slice(new_tail);
    tool_sam.reset();
    tool_sam.append(&combined);
}

#[inline]
fn update_in_tool_json_flag(in_tool_json: &mut bool, token: u32) {
    if token == CONTENT_INVOKE_TOOL_JSON_ID {
        *in_tool_json = true;
    } else if matches!(
        token,
        END_MESSAGE_ID
            | CONTENT_MODEL_END_SAMPLING_ID
            | CONTENT_TEXT_ID
            | MESSAGE_TOOL_ID
            | MESSAGE_MODEL_ID
            | MESSAGE_USER_ID
    ) {
        *in_tool_json = false;
    }
}

/// Per-sequence DFlash2 context wrapper for Inkling-2-Mini, holding the sliding
/// draft KV cache plus per-sequence suffix-automaton prompt lookup, secondary
/// JSON-escaped / line-number-stripped tool-output lookup (`tool_sam`), and
/// online verify-tree calibration state.
pub struct Inkling2Dflash2Context {
    pub cache: DFlash2ContextCache,
    pub lookup: LookupIndex,
    pub tool_sam: LookupIndex,
    pub last_scanned_tool_end: usize,
    pub tool_sam_synced_history_len: usize,
    pub in_tool_json: bool,
    pub lookup_acc: LookupAcceptance,
    pub verify_budget: VerifyBudget,
}

/// One lane participating in [`Inkling2Dflash2Context::propose_blocks_batched`].
pub struct BatchedDflash2Lane<'a> {
    pub ctx: &'a mut Inkling2Dflash2Context,
    pub anchor_id: u32,
    pub max_drafts: usize,
    pub params: &'a ChatParams,
    pub confidence: bool,
}

impl Inkling2Dflash2Context {
    pub fn new(config: &DFlash2Config) -> Self {
        Self {
            cache: DFlash2ContextCache::new_with_guard_slots(config, DRAFT_RING_GUARD_SLOTS),
            lookup: LookupIndex::new(),
            tool_sam: LookupIndex::new(),
            last_scanned_tool_end: 0,
            tool_sam_synced_history_len: 0,
            in_tool_json: false,
            lookup_acc: LookupAcceptance::new(),
            verify_budget: VerifyBudget::with_prior(
                INKLING2_BUDGET_SLOPE,
                INKLING2_BUDGET_INTERCEPTS,
                INKLING2_BUDGET_REFIT_CYCLES,
            ),
        }
    }

    /// Clear `tool_sam` and tool-span scan cursors (e.g. on reset, park, or history truncation).
    pub fn clear_tool_sam(&mut self) {
        self.tool_sam = LookupIndex::new();
        self.last_scanned_tool_end = 0;
        self.tool_sam_synced_history_len = 0;
        self.in_tool_json = false;
    }

    /// Reset the suffix-automaton index (and secondary `tool_sam`) at the start
    /// of a whole-turn decode (before `run_dspark_turn` feeds the full
    /// conversation prompt history), while preserving calibrated `lookup_acc`
    /// and `verify_budget` across turns.
    pub fn reset_lookup_for_turn(&mut self) {
        self.lookup = LookupIndex::new();
        self.clear_tool_sam();
    }

    /// Reset both the draft KV cache and SAM lookup indices cleanly.
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.cache.reset();
        self.reset_lookup_for_turn();
    }

    /// Feed prompt or newly emitted tokens into the suffix-automaton lookup index
    /// (and into `tool_sam` whenever `tool_sam` is non-empty or `in_tool_json`).
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let mut saw_tool_start = false;
        for &tok in tokens {
            update_in_tool_json_flag(&mut self.in_tool_json, tok);
            if tok == MESSAGE_TOOL_ID {
                saw_tool_start = true;
            }
        }
        self.lookup.append(tokens);
        if !self.tool_sam.is_empty() {
            append_capped_tool_sam(&mut self.tool_sam, tokens);
            if self.tool_sam_synced_history_len > 0 {
                self.tool_sam_synced_history_len = self
                    .tool_sam_synced_history_len
                    .saturating_add(tokens.len());
            }
        }
        if !saw_tool_start
            && self.last_scanned_tool_end > 0
            && self.last_scanned_tool_end.saturating_add(tokens.len()) == self.lookup.total_len()
        {
            self.last_scanned_tool_end = self.lookup.total_len();
        }
    }

    /// Incrementally scan ONLY newly added `<|message_tool|>...<|end_message|>`
    /// spans in `token_history` (never running tokenizer decode/encode on hot
    /// decode steps!), populating `tool_sam` with JSON-escaped and (when line
    /// numbers were stripped) raw stripped payload tokens separated by
    /// [`TOOL_SAM_SENTINEL`], and keeping `tool_sam`'s active suffix aligned
    /// with `token_history`.
    pub fn sync_tool_sam(&mut self, token_history: &[u32], tokenizer: Option<&Qwen3Tokenizer>) {
        if token_history.len() < self.last_scanned_tool_end
            || token_history.len() < self.tool_sam_synced_history_len
        {
            self.clear_tool_sam();
        }
        let scan_start = self.last_scanned_tool_end;
        if scan_start < token_history.len() {
            let mut i = scan_start;
            let mut last_ingested_end: Option<usize> = None;
            let mut unclosed_tool_start: Option<usize> = None;
            while i < token_history.len() {
                let tok = token_history[i];
                update_in_tool_json_flag(&mut self.in_tool_json, tok);
                if tok == MESSAGE_TOOL_ID {
                    if let Some(rel_end) = token_history[i + 1..]
                        .iter()
                        .position(|&t| t == END_MESSAGE_ID)
                    {
                        let end_idx = i + 1 + rel_end;
                        let body = &token_history[i + 1..end_idx];
                        let payload = match body.iter().position(|&t| t == CONTENT_TEXT_ID) {
                            Some(pos) => &body[pos + 1..],
                            None => body,
                        };
                        if !payload.is_empty()
                            && let Some(tok_ref) = tokenizer
                            && let Ok(decoded) = tok_ref.decode_sync(payload, true)
                            && !decoded.is_empty()
                        {
                            let (stripped, was_stripped) = strip_line_number_prefixes(&decoded);
                            let mut ingested = false;
                            if let Some(escaped) = json_escape_inner(&stripped)
                                && !escaped.is_empty()
                                && let Ok(mut esc_ids) = tok_ref.encode_ordinary_sync(&escaped)
                                && !esc_ids.is_empty()
                            {
                                esc_ids.push(TOOL_SAM_SENTINEL);
                                append_capped_tool_sam(&mut self.tool_sam, &esc_ids);
                                ingested = true;
                            }
                            if was_stripped
                                && !stripped.is_empty()
                                && let Ok(mut raw_ids) = tok_ref.encode_ordinary_sync(&stripped)
                                && !raw_ids.is_empty()
                            {
                                raw_ids.push(TOOL_SAM_SENTINEL);
                                append_capped_tool_sam(&mut self.tool_sam, &raw_ids);
                                ingested = true;
                            }
                            if ingested {
                                last_ingested_end = Some(end_idx + 1);
                            }
                        }
                        self.in_tool_json = false;
                        i = end_idx + 1;
                        continue;
                    } else {
                        unclosed_tool_start = Some(i);
                        break;
                    }
                }
                i += 1;
            }
            self.last_scanned_tool_end = unclosed_tool_start.unwrap_or(token_history.len());
            if let Some(after_span) = last_ingested_end {
                let tail = &token_history[after_span..];
                if !tail.is_empty() {
                    let tail_start = tail.len().saturating_sub(LookupIndex::MAX_MATCH);
                    append_capped_tool_sam(&mut self.tool_sam, &tail[tail_start..]);
                }
                self.tool_sam_synced_history_len = token_history.len();
                return;
            }
        }
        if !self.tool_sam.is_empty() && self.tool_sam_synced_history_len < token_history.len() {
            let unseen = &token_history[self.tool_sam_synced_history_len..];
            let start = unseen.len().saturating_sub(LookupIndex::MAX_MATCH);
            append_capped_tool_sam(&mut self.tool_sam, &unseen[start..]);
            self.tool_sam_synced_history_len = token_history.len();
        }
    }

    /// Non-mutating O(1) check returning the current suffix-automaton match length
    /// across `(lookup, tool_sam)` (`0` when no usable continuation tokens follow
    /// the earlier occurrence).
    #[inline]
    pub fn peek_lookup_match_len(&self) -> usize {
        let primary_info = self.lookup.match_info();
        let primary_len = if primary_info.match_len >= LookupIndex::MIN_MATCH
            && !self.lookup.proposal_slice(15).is_empty()
        {
            primary_info.match_len
        } else {
            0
        };
        let tool_len = if !self.tool_sam.is_empty() {
            let tool_info = self.tool_sam.match_info();
            if tool_info.match_len >= LookupIndex::MIN_MATCH {
                let slice = self.tool_sam.proposal_slice(15);
                if slice.first().is_some_and(|&t| t != TOOL_SAM_SENTINEL) {
                    tool_info.match_len
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };
        primary_len.max(tool_len)
    }

    /// Query `(primary_lookup, tool_sam)` for Chain-32 continuations up to
    /// `max_chain_tokens`, picking the strictly longer `match_len` between them
    /// (truncating `tool_sam` proposals at [`TOOL_SAM_SENTINEL`]).
    pub fn propose_best_chain(&self, max_chain_tokens: usize) -> (usize, Vec<u32>) {
        let (p_match, p_props) = self.lookup.propose_chain(max_chain_tokens);
        if self.tool_sam.is_empty() {
            return (p_match, p_props);
        }
        let (t_match, mut t_props) = self.tool_sam.propose_chain(max_chain_tokens);
        if let Some(pos) = t_props.iter().position(|&t| t == TOOL_SAM_SENTINEL) {
            t_props.truncate(pos);
        }
        if !t_props.is_empty() && t_match > p_match {
            (t_match, t_props)
        } else {
            (p_match, p_props)
        }
    }

    /// Snapshot suffix-automaton prompt-lookup proposals for one verify-tree cycle,
    /// picking the strictly longer `match_len` between `(primary_lookup, tool_sam)`
    /// (truncating `tool_sam` continuations at [`TOOL_SAM_SENTINEL`]).
    pub fn prepare_lookup(&self, lookup_enabled: bool, max_depth: usize) -> TreeLookupQuery {
        let primary = prepare_tree_lookup(&self.lookup, lookup_enabled, max_depth);
        if !lookup_enabled || self.tool_sam.is_empty() {
            return primary;
        }
        let mut tool = prepare_tree_lookup(&self.tool_sam, true, max_depth);
        if let Some(pos) = tool.proposals.iter().position(|&t| t == TOOL_SAM_SENTINEL) {
            tool.proposals.truncate(pos);
        }
        tool.lookup_len = if tool.match_len >= LookupIndex::MIN_MATCH {
            tool.proposals.len().min(MAX_LOOKUP_CHAIN)
        } else {
            0
        };
        if tool.lookup_len > 0 && tool.match_len > primary.match_len {
            tool
        } else {
            primary
        }
    }

    pub fn committed_len(&self) -> i32 {
        self.cache.logical_len()
    }

    /// Total resident device + host bytes held by this DFlash2 context:
    /// sliding draft KV ring buffers + host `token_history` capacity + SAM `LookupIndex` heap.
    pub fn resident_bytes(&self) -> u64 {
        self.cache
            .buffer_bytes()
            .saturating_add(self.cache.host_bytes())
            .saturating_add(self.lookup.heap_bytes())
            .saturating_add(self.tool_sam.heap_bytes())
    }

    pub fn buffer_bytes(&self) -> u64 {
        self.resident_bytes()
    }

    /// MLX GPU buffer bytes held by the sliding draft KV ring (freed from MLX active memory on drop).
    pub fn mlx_buffer_bytes(&self) -> u64 {
        self.cache.buffer_bytes()
    }

    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.cache.collect_arrays(out);
    }

    pub fn eval_state(&self) -> Result<()> {
        self.cache.eval()
    }

    /// Convert Inkling-2-Mini's 2D `[T, hidden]` target taps into `[1, keep, hidden]` BF16,
    /// fuse via `draft.fuse_context`, and append to the sliding DFlash2 KV ring.
    ///
    /// Returns the `[1, keep, D]` fused context tensor for live 4-bit [`DraftContextWindow`]
    /// capture without running a second `fc` + `hidden_norm` pass.
    pub fn append_taps(
        &mut self,
        draft: &DFlash2Model,
        taps: &[MxArray],
        token_ids: &[u32],
    ) -> Result<Option<MxArray>> {
        let keep = token_ids.len();
        if keep == 0 {
            return Ok(None);
        }
        let expected = draft.config.target_layers.len();
        if taps.len() != expected {
            return Err(Error::from_reason(format!(
                "Inkling2 DFlash2 append_taps expected {expected} taps, got {}",
                taps.len()
            )));
        }
        let total_rows = taps[0].shape_at(0)? as usize;
        if keep > total_rows {
            return Err(Error::from_reason(format!(
                "Inkling2 DFlash2 append_taps keep={keep} exceeds tap rows {total_rows}"
            )));
        }
        let base = self.cache.logical_len();

        // Keep FC and merged K/V on the M=8 Metal NAX route whenever the verify
        // block has 8 rows (same optimization as Qwen3.8 DFlash2).
        if total_rows == 8 && draft.config.block_size == 7 && keep <= 8 {
            let mut taps_3d = Vec::with_capacity(taps.len());
            for tap in taps {
                let bf16 = if tap.dtype()? == DType::BFloat16 {
                    tap.clone()
                } else {
                    tap.astype(DType::BFloat16)?
                };
                taps_3d.push(bf16.expand_dims(0)?);
            }
            let fused = draft.fuse_context(&taps_3d)?;
            self.cache
                .append_full_width_prefix(draft, &fused, base, token_ids)?;
            let fused_kept = if keep < 8 {
                fused.slice_axis(1, 0, keep as i64)?
            } else {
                fused
            };
            return Ok(Some(fused_kept));
        }

        let mut taps_3d = Vec::with_capacity(taps.len());
        for tap in taps {
            let sliced = if keep < total_rows {
                tap.slice_axis(0, 0, keep as i64)?
            } else {
                tap.clone()
            };
            let bf16 = if sliced.dtype()? == DType::BFloat16 {
                sliced
            } else {
                sliced.astype(DType::BFloat16)?
            };
            taps_3d.push(bf16.expand_dims(0)?);
        }
        let fused = draft.fuse_context(&taps_3d)?;
        self.cache.append(draft, &fused, base, token_ids)?;
        Ok(Some(fused))
    }

    /// Batched counterpart to [`Self::append_taps`] across `N` lanes: stacks all
    /// healthy `keep > 0` lanes' kept tap rows along axis 0 (`[1, sum(keep_i), H]`),
    /// runs ONE `draft.fuse_context` and ONE batched K/V projection via
    /// [`DFlash2ContextCache::append_batched`], and returns one `Result<Option<MxArray>>`
    /// per lane (`Ok(None)` when `keep_i == 0`, `Ok(Some(fused_i))` for PR #408 live
    /// `DraftContextWindow` capture) so a fault on one lane NEVER aborts healthy peers.
    pub fn append_taps_batched(
        draft: &DFlash2Model,
        items: &mut [(&mut Inkling2Dflash2Context, &[MxArray], &[u32])],
    ) -> Vec<Result<Option<MxArray>>> {
        let mut results: Vec<Option<Result<Option<MxArray>>>> =
            (0..items.len()).map(|_| None).collect();
        let expected = draft.config.target_layers.len();
        let hidden_size = draft.config.hidden_size;

        // 1. Pre-validate every lane independently so a malformed lane gets its own `Err`
        //    without aborting healthy peers in the wave.
        let mut valid_indices = Vec::with_capacity(items.len());
        for (idx, (ctx, taps, token_ids)) in items.iter().enumerate() {
            if token_ids.is_empty() {
                results[idx] = Some(Ok(None));
                continue;
            }
            let keep = token_ids.len();
            let check = (|| -> Result<()> {
                if expected == 0 {
                    return Err(Error::from_reason(
                        "Inkling2 DFlash2 append_taps_batched: empty target_layers",
                    ));
                }
                if taps.len() != expected {
                    return Err(Error::from_reason(format!(
                        "Inkling2 DFlash2 append_taps_batched expected {expected} taps, got {}",
                        taps.len()
                    )));
                }
                for tap in *taps {
                    if tap.ndim()? != 2 {
                        return Err(Error::from_reason(format!(
                            "Inkling2 DFlash2 append_taps_batched expected 2D tap, got {}D",
                            tap.ndim()?
                        )));
                    }
                    let total_rows = tap.shape_at(0)? as usize;
                    if keep > total_rows {
                        return Err(Error::from_reason(format!(
                            "Inkling2 DFlash2 append_taps_batched keep={keep} exceeds tap rows {total_rows}"
                        )));
                    }
                    let cols = tap.shape_at(1)? as usize;
                    if cols != hidden_size {
                        return Err(Error::from_reason(format!(
                            "Inkling2 DFlash2 append_taps_batched tap hidden {cols} != {hidden_size}"
                        )));
                    }
                }
                draft.validate_context_for_append(&ctx.cache, keep)?;
                Ok(())
            })();
            match check {
                Ok(()) => valid_indices.push(idx),
                Err(err) => results[idx] = Some(Err(err)),
            }
        }

        let finish = |results: Vec<Option<Result<Option<MxArray>>>>| {
            results
                .into_iter()
                .map(|slot| {
                    slot.unwrap_or_else(|| {
                        Err(Error::from_reason(
                            "Inkling2 DFlash2 append_taps_batched missing slot",
                        ))
                    })
                })
                .collect::<Vec<_>>()
        };

        if valid_indices.is_empty() {
            return finish(results);
        }
        if valid_indices.len() == 1 {
            let idx = valid_indices[0];
            let (ctx, taps, token_ids) = &mut items[idx];
            results[idx] = Some(ctx.append_taps(draft, taps, token_ids));
            return finish(results);
        }

        // 2. Slice and BF16-cast each healthy lane's taps individually (isolating any per-lane
        //    slice/cast error before concatenating).
        let mut prepared_lanes: Vec<(usize, Vec<MxArray>)> =
            Vec::with_capacity(valid_indices.len());
        for &idx in &valid_indices {
            let (_, taps, token_ids) = &items[idx];
            let keep = token_ids.len() as i64;
            let lane_slices = (|| -> Result<Vec<MxArray>> {
                let mut slices = Vec::with_capacity(expected);
                for tap in *taps {
                    let rows = tap.shape_at(0)?;
                    let sliced = if keep < rows {
                        tap.slice_axis(0, 0, keep)?
                    } else {
                        tap.clone()
                    };
                    let bf16 = if sliced.dtype()? == DType::BFloat16 {
                        sliced
                    } else {
                        sliced.astype(DType::BFloat16)?
                    };
                    slices.push(bf16);
                }
                Ok(slices)
            })();
            match lane_slices {
                Ok(slices) => prepared_lanes.push((idx, slices)),
                Err(err) => results[idx] = Some(Err(err)),
            }
        }

        if prepared_lanes.is_empty() {
            return finish(results);
        }
        if prepared_lanes.len() == 1 {
            let idx = prepared_lanes[0].0;
            let (ctx, taps, token_ids) = &mut items[idx];
            results[idx] = Some(ctx.append_taps(draft, taps, token_ids));
            return finish(results);
        }

        // 3. Stack & run ONE `draft.fuse_context`; on shared error, fall back per-lane so
        //    healthy peers still commit their draft caches.
        let fused_all_res = (|| -> Result<MxArray> {
            let mut stacked_taps = Vec::with_capacity(expected);
            for tap_idx in 0..expected {
                let refs = prepared_lanes
                    .iter()
                    .map(|(_, slices)| &slices[tap_idx])
                    .collect::<Vec<_>>();
                stacked_taps.push(MxArray::concatenate_many(refs, Some(0))?.expand_dims(0)?);
            }
            draft.fuse_context(&stacked_taps)
        })();
        let fused_all = match fused_all_res {
            Ok(fused) => fused,
            Err(_) => {
                for (idx, _) in prepared_lanes {
                    let (ctx, taps, token_ids) = &mut items[idx];
                    results[idx] = Some(ctx.append_taps(draft, taps, token_ids));
                }
                return finish(results);
            }
        };

        // 4. Run ONE batched KV projection + ring append. Snapshot every lane's `logical_len`
        //    and per-layer ring `end` cursors beforehand so if `append_batched` fails:
        //    - earlier lanes that already advanced `logical_len` stay `Ok(Some(fused_i))`,
        //    - any partially mutated lane (ring `end` moved without advancing `logical_len`) or
        //      the first unadvanced lane after a succeeded lane gets `Err(batch_err)` and is NEVER
        //      retried (caller discards its draft owner),
        //    - untouched lanes (either after the failing lane, or when `project_context_batched`
        //      failed before any ring write) commit independently via `cache.append`.
        let mut active_mask = vec![false; items.len()];
        let mut before_lens = Vec::with_capacity(prepared_lanes.len());
        let mut before_ends = Vec::with_capacity(prepared_lanes.len());
        let mut active_keeps = Vec::with_capacity(prepared_lanes.len());
        for &(idx, _) in &prepared_lanes {
            active_mask[idx] = true;
            before_lens.push(items[idx].0.cache.logical_len());
            before_ends.push(DFlash2Model::context_window_ends(&items[idx].0.cache));
            active_keeps.push(items[idx].2.len());
        }

        let batch_res = {
            let mut cache_lanes: Vec<(&mut DFlash2ContextCache, &[u32])> = items
                .iter_mut()
                .enumerate()
                .filter(|(idx, _)| active_mask[*idx])
                .map(|(_, (ctx, _, token_ids))| (&mut ctx.cache, *token_ids))
                .collect();
            DFlash2ContextCache::append_batched(draft, &fused_all, &mut cache_lanes)
        };

        match batch_res {
            Ok(()) => {
                let mut off = 0i64;
                for (&(idx, _), &keep) in prepared_lanes.iter().zip(&active_keeps) {
                    let keep_i64 = keep as i64;
                    results[idx] = Some(fused_all.slice_axis(1, off, off + keep_i64).map(Some));
                    off += keep_i64;
                }
            }
            Err(batch_err) => {
                let mut off = 0i64;
                let mut any_advanced = false;
                let mut seen_failed = false;
                for (((&(idx, _), &before_len), before_end), &keep) in prepared_lanes
                    .iter()
                    .zip(&before_lens)
                    .zip(&before_ends)
                    .zip(&active_keeps)
                {
                    let keep_i64 = keep as i64;
                    let (ctx, _, token_ids) = &mut items[idx];
                    if ctx.cache.logical_len() == before_len + keep as i32 {
                        any_advanced = true;
                        results[idx] = Some(fused_all.slice_axis(1, off, off + keep_i64).map(Some));
                    } else if DFlash2Model::context_window_ends(&ctx.cache) != *before_end
                        || (any_advanced && !seen_failed)
                    {
                        seen_failed = true;
                        results[idx] = Some(Err(Error::from_reason(batch_err.reason.clone())));
                    } else {
                        let lane_res = (|| -> Result<Option<MxArray>> {
                            let fused_i = fused_all.slice_axis(1, off, off + keep_i64)?;
                            ctx.cache.append(draft, &fused_i, before_len, token_ids)?;
                            Ok(Some(fused_i))
                        })();
                        if lane_res.is_err() {
                            seen_failed = true;
                        }
                        results[idx] = Some(lane_res);
                    }
                    off += keep_i64;
                }
            }
        }

        finish(results)
    }

    /// Tree-verify counterpart to [`Self::append_taps`]: reuses contiguous prefix slicing
    /// when `accepted_rows == 0..keep`, otherwise gathers `accepted_rows` via `take(axis=0)`
    /// before fusing and appending to the draft KV ring.
    pub fn append_taps_path(
        &mut self,
        draft: &DFlash2Model,
        taps: &[MxArray],
        accepted_rows: &[usize],
        accepted_tokens: &[u32],
    ) -> Result<Option<MxArray>> {
        if accepted_rows.len() != accepted_tokens.len() {
            return Err(Error::from_reason(format!(
                "Inkling2 DFlash2 append_taps_path row count {} != token count {}",
                accepted_rows.len(),
                accepted_tokens.len()
            )));
        }
        if accepted_rows.is_empty() {
            return Ok(None);
        }
        let is_contiguous_prefix = accepted_rows
            .iter()
            .enumerate()
            .all(|(index, &row)| row == index);
        if is_contiguous_prefix {
            return self.append_taps(draft, taps, accepted_tokens);
        }
        let expected = draft.config.target_layers.len();
        if taps.len() != expected {
            return Err(Error::from_reason(format!(
                "Inkling2 DFlash2 append_taps_path expected {expected} taps, got {}",
                taps.len()
            )));
        }
        let total_rows = taps[0].shape_at(0)? as usize;
        let indices: Vec<i32> = accepted_rows
            .iter()
            .map(|&row| {
                if row < total_rows {
                    Ok(row as i32)
                } else {
                    Err(Error::from_reason(format!(
                        "Inkling2 DFlash2 append_taps_path node {row} >= tap rows {total_rows}"
                    )))
                }
            })
            .collect::<Result<_>>()?;
        let idx = MxArray::from_int32(&indices, &[indices.len() as i64])?;
        let mut taps_3d = Vec::with_capacity(taps.len());
        for tap in taps {
            let gathered = tap.take(&idx, 0)?;
            let bf16 = if gathered.dtype()? == DType::BFloat16 {
                gathered
            } else {
                gathered.astype(DType::BFloat16)?
            };
            taps_3d.push(bf16.expand_dims(0)?);
        }
        let base = self.cache.logical_len();
        let fused = draft.fuse_context(&taps_3d)?;
        self.cache.append(draft, &fused, base, accepted_tokens)?;
        Ok(Some(fused))
    }

    /// Batched multi-lane tree-path counterpart to [`Self::append_taps_batched`]:
    /// gathers each healthy lane's accepted path rows (fast slice when contiguous,
    /// else `take(axis=0)`), stacks along axis 0, and runs ONE `draft.fuse_context`
    /// and ONE [`DFlash2ContextCache::append_batched`] across all healthy lanes with
    /// full per-lane fault isolation.
    #[allow(clippy::type_complexity)]
    pub fn append_taps_paths_batched(
        draft: &DFlash2Model,
        items: &mut [(&mut Inkling2Dflash2Context, &[MxArray], &[usize], &[u32])],
    ) -> Vec<Result<Option<MxArray>>> {
        let mut results: Vec<Option<Result<Option<MxArray>>>> =
            (0..items.len()).map(|_| None).collect();
        let expected = draft.config.target_layers.len();
        let hidden_size = draft.config.hidden_size;

        let mut valid_indices = Vec::with_capacity(items.len());
        for (idx, (ctx, taps, accepted_rows, token_ids)) in items.iter().enumerate() {
            if accepted_rows.is_empty() && token_ids.is_empty() {
                results[idx] = Some(Ok(None));
                continue;
            }
            let check = (|| -> Result<()> {
                if accepted_rows.len() != token_ids.len() {
                    return Err(Error::from_reason(format!(
                        "Inkling2 DFlash2 append_taps_paths_batched rows {} != tokens {}",
                        accepted_rows.len(),
                        token_ids.len()
                    )));
                }
                if expected == 0 || taps.len() != expected {
                    return Err(Error::from_reason(format!(
                        "Inkling2 DFlash2 append_taps_paths_batched expected {expected} taps, got {}",
                        taps.len()
                    )));
                }
                for tap in *taps {
                    if tap.ndim()? != 2 {
                        return Err(Error::from_reason(format!(
                            "Inkling2 DFlash2 append_taps_paths_batched expected 2D tap, got {}D",
                            tap.ndim()?
                        )));
                    }
                    let total_rows = tap.shape_at(0)? as usize;
                    for &row in *accepted_rows {
                        if row >= total_rows {
                            return Err(Error::from_reason(format!(
                                "Inkling2 DFlash2 append_taps_paths_batched row {row} >= {total_rows}"
                            )));
                        }
                    }
                    let cols = tap.shape_at(1)? as usize;
                    if cols != hidden_size {
                        return Err(Error::from_reason(format!(
                            "Inkling2 DFlash2 append_taps_paths_batched tap hidden {cols} != {hidden_size}"
                        )));
                    }
                }
                draft.validate_context_for_append(&ctx.cache, token_ids.len())?;
                Ok(())
            })();
            match check {
                Ok(()) => valid_indices.push(idx),
                Err(err) => results[idx] = Some(Err(err)),
            }
        }

        let finish = |results: Vec<Option<Result<Option<MxArray>>>>| {
            results
                .into_iter()
                .map(|slot| {
                    slot.unwrap_or_else(|| {
                        Err(Error::from_reason(
                            "Inkling2 DFlash2 append_taps_paths_batched missing slot",
                        ))
                    })
                })
                .collect::<Vec<_>>()
        };

        if valid_indices.is_empty() {
            return finish(results);
        }
        if valid_indices.len() == 1 {
            let idx = valid_indices[0];
            let (ctx, taps, accepted_rows, token_ids) = &mut items[idx];
            results[idx] = Some(ctx.append_taps_path(draft, taps, accepted_rows, token_ids));
            return finish(results);
        }

        let mut prepared_lanes: Vec<(usize, Vec<MxArray>)> =
            Vec::with_capacity(valid_indices.len());
        for &idx in &valid_indices {
            let (_, taps, accepted_rows, _) = &items[idx];
            let is_contig = accepted_rows
                .iter()
                .enumerate()
                .all(|(pos, &row)| row == pos);
            let lane_slices = (|| -> Result<Vec<MxArray>> {
                let mut slices = Vec::with_capacity(expected);
                if is_contig {
                    let keep = accepted_rows.len() as i64;
                    for tap in *taps {
                        let rows = tap.shape_at(0)?;
                        let sliced = if keep < rows {
                            tap.slice_axis(0, 0, keep)?
                        } else {
                            tap.clone()
                        };
                        let bf16 = if sliced.dtype()? == DType::BFloat16 {
                            sliced
                        } else {
                            sliced.astype(DType::BFloat16)?
                        };
                        slices.push(bf16);
                    }
                } else {
                    let indices: Vec<i32> = accepted_rows.iter().map(|&r| r as i32).collect();
                    let idx_arr = MxArray::from_int32(&indices, &[indices.len() as i64])?;
                    for tap in *taps {
                        let gathered = tap.take(&idx_arr, 0)?;
                        let bf16 = if gathered.dtype()? == DType::BFloat16 {
                            gathered
                        } else {
                            gathered.astype(DType::BFloat16)?
                        };
                        slices.push(bf16);
                    }
                }
                Ok(slices)
            })();
            match lane_slices {
                Ok(slices) => prepared_lanes.push((idx, slices)),
                Err(err) => results[idx] = Some(Err(err)),
            }
        }

        if prepared_lanes.is_empty() {
            return finish(results);
        }
        if prepared_lanes.len() == 1 {
            let idx = prepared_lanes[0].0;
            let (ctx, taps, accepted_rows, token_ids) = &mut items[idx];
            results[idx] = Some(ctx.append_taps_path(draft, taps, accepted_rows, token_ids));
            return finish(results);
        }

        let fused_all_res = (|| -> Result<MxArray> {
            let mut stacked_taps = Vec::with_capacity(expected);
            for tap_idx in 0..expected {
                let refs = prepared_lanes
                    .iter()
                    .map(|(_, slices)| &slices[tap_idx])
                    .collect::<Vec<_>>();
                stacked_taps.push(MxArray::concatenate_many(refs, Some(0))?.expand_dims(0)?);
            }
            draft.fuse_context(&stacked_taps)
        })();
        let fused_all = match fused_all_res {
            Ok(fused) => fused,
            Err(_) => {
                for (idx, _) in prepared_lanes {
                    let (ctx, taps, accepted_rows, token_ids) = &mut items[idx];
                    results[idx] =
                        Some(ctx.append_taps_path(draft, taps, accepted_rows, token_ids));
                }
                return finish(results);
            }
        };

        let mut active_mask = vec![false; items.len()];
        let mut before_lens = Vec::with_capacity(prepared_lanes.len());
        let mut before_ends = Vec::with_capacity(prepared_lanes.len());
        let mut active_keeps = Vec::with_capacity(prepared_lanes.len());
        for &(idx, _) in &prepared_lanes {
            active_mask[idx] = true;
            before_lens.push(items[idx].0.cache.logical_len());
            before_ends.push(DFlash2Model::context_window_ends(&items[idx].0.cache));
            active_keeps.push(items[idx].3.len());
        }

        let batch_res = {
            let mut cache_lanes: Vec<(&mut DFlash2ContextCache, &[u32])> = items
                .iter_mut()
                .enumerate()
                .filter(|(idx, _)| active_mask[*idx])
                .map(|(_, (ctx, _, _, token_ids))| (&mut ctx.cache, *token_ids))
                .collect();
            DFlash2ContextCache::append_batched(draft, &fused_all, &mut cache_lanes)
        };

        match batch_res {
            Ok(()) => {
                let mut off = 0i64;
                for (&(idx, _), &keep) in prepared_lanes.iter().zip(&active_keeps) {
                    let keep_i64 = keep as i64;
                    results[idx] = Some(fused_all.slice_axis(1, off, off + keep_i64).map(Some));
                    off += keep_i64;
                }
            }
            Err(batch_err) => {
                let mut off = 0i64;
                let mut any_advanced = false;
                let mut seen_failed = false;
                for (((&(idx, _), &before_len), before_end), &keep) in prepared_lanes
                    .iter()
                    .zip(&before_lens)
                    .zip(&before_ends)
                    .zip(&active_keeps)
                {
                    let keep_i64 = keep as i64;
                    let (ctx, _, _, token_ids) = &mut items[idx];
                    if ctx.cache.logical_len() == before_len + keep as i32 {
                        any_advanced = true;
                        results[idx] = Some(fused_all.slice_axis(1, off, off + keep_i64).map(Some));
                    } else if DFlash2Model::context_window_ends(&ctx.cache) != *before_end
                        || (any_advanced && !seen_failed)
                    {
                        seen_failed = true;
                        results[idx] = Some(Err(Error::from_reason(batch_err.reason.clone())));
                    } else {
                        let lane_res = (|| -> Result<Option<MxArray>> {
                            let fused_i = fused_all.slice_axis(1, off, off + keep_i64)?;
                            ctx.cache.append(draft, &fused_i, before_len, token_ids)?;
                            Ok(Some(fused_i))
                        })();
                        if lane_res.is_err() {
                            seen_failed = true;
                        }
                        results[idx] = Some(lane_res);
                    }
                    off += keep_i64;
                }
            }
        }

        finish(results)
    }

    /// Draft a greedy chain of up to `max_len` tokens, keeping the draft block at full
    /// `draft.config.block_size` (`7`, 8 total rows) so the compiled Metal draft body
    /// never retraces, then truncating if `max_len < block_size`.
    pub fn propose_greedy_chain(
        &mut self,
        draft: &DFlash2Model,
        view: &mut Inkling2TargetView<'_>,
        anchor: u32,
        max_len: usize,
        device_path: bool,
        with_confidence: bool,
    ) -> Result<DsparkProposal> {
        if max_len == 0 {
            return Ok(empty_proposal());
        }
        let full_len = draft.config.block_size;
        let cap = max_len.min(full_len);
        let mut conf_arr: Option<MxArray> = None;
        let mut dummy_rng = rand::rng();
        let (path, _) = draft.propose_with(
            view,
            &mut self.cache,
            anchor,
            full_len,
            0.0,
            device_path,
            with_confidence.then_some(&mut conf_arr),
            &mut dummy_rng,
        )?;
        let keep_probabilities = match conf_arr {
            Some(arr) => {
                let mut probs = arr.to_float32()?.to_vec();
                probs.truncate(cap);
                Some(probs)
            }
            None => None,
        };
        let mut proposal = match path {
            SelectorPath::Device(ids) => DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: Some(ids),
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities,
            },
            SelectorPath::Host(ids) => DsparkProposal {
                draft_ids: ids,
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities,
            },
            SelectorPath::Sampled { .. } => {
                return Err(Error::from_reason(
                    "Inkling2 DFlash2 greedy proposal unexpectedly returned a sampled path",
                ));
            }
        };
        truncate_proposal(&mut proposal, cap)?;
        Ok(proposal)
    }

    /// Draft a temperature-sampled chain of up to `max_len` tokens with sparse
    /// top-16 proposal distributions (`vocab_size == unpadded_vocab_size == 200058`).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_sampled_chain(
        &mut self,
        draft: &DFlash2Model,
        view: &mut Inkling2TargetView<'_>,
        anchor: u32,
        max_len: usize,
        temperature: f64,
        device_path: bool,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        if max_len == 0 {
            return Ok(empty_proposal());
        }
        let full_len = draft.config.block_size;
        let cap = max_len.min(full_len);
        let (path, draft_sparse_dists) = draft.propose_with(
            view,
            &mut self.cache,
            anchor,
            full_len,
            temperature,
            device_path,
            None,
            rng,
        )?;
        let mut proposal = match path {
            SelectorPath::Sampled { ids, rows } => DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: Some(ids),
                device_draft_sparse: Some(rows),
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            },
            SelectorPath::Host(ids) => DsparkProposal {
                draft_ids: ids,
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists,
                keep_probabilities: None,
            },
            SelectorPath::Device(_) => {
                return Err(Error::from_reason(
                    "Inkling2 DFlash2 sampled proposal unexpectedly returned a greedy device path",
                ));
            }
        };
        truncate_proposal(&mut proposal, cap)?;
        Ok(proposal)
    }

    /// Unified greedy/sampled proposal entry point honoring `ChatParams` penalties
    /// and sampling temperature.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block(
        &mut self,
        draft: &DFlash2Model,
        view: &mut Inkling2TargetView<'_>,
        anchor: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        with_confidence: bool,
    ) -> Result<DsparkProposal> {
        if max_len == 0 {
            return Ok(empty_proposal());
        }
        let temperature = params
            .sampling_config
            .unwrap_or_default()
            .temperature
            .unwrap_or(1.0);
        // Offer the device path only when acceptance consumes it without a
        // mid-cycle host read (penalized turns need host ids for their history).
        let device_path = params.repetition_penalty == 1.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        if is_greedy_temperature(temperature) {
            self.propose_greedy_chain(draft, view, anchor, max_len, device_path, with_confidence)
        } else {
            self.propose_sampled_chain(draft, view, anchor, max_len, temperature, device_path, rng)
        }
    }

    /// Batched multi-lane DFlash2 proposal over `2..=4` active lanes: runs ONE
    /// `[N, block_size + 1]` embed, ONE batched 5-layer draft pass, ONE
    /// `[N, block_size, valid_vocab]` `lm_head` matmul, and per-lane candidate
    /// selection + truncation to each lane's `max_drafts.min(block_size)`,
    /// returning one `Result<DsparkProposal>` per lane so a single-lane selector
    /// or conversion failure never aborts healthy peers.
    ///
    /// Keeps `<= 1` active lane on [`Self::propose_block`] so single-lane turns
    /// stay on their compiled solo Metal graph.
    pub fn propose_blocks_batched(
        draft: &DFlash2Model,
        view: &mut Inkling2TargetView<'_>,
        lanes: &mut [BatchedDflash2Lane<'_>],
        rngs: &mut [&mut dyn rand::Rng],
    ) -> Vec<Result<DsparkProposal>> {
        if lanes.len() != rngs.len() {
            let reason = format!(
                "Inkling2Dflash2Context::propose_blocks_batched: lanes ({}) != rngs ({})",
                lanes.len(),
                rngs.len()
            );
            return (0..lanes.len())
                .map(|_| Err(Error::from_reason(reason.clone())))
                .collect();
        }
        let active_count = lanes.iter().filter(|lane| lane.max_drafts > 0).count();
        if active_count == 0 {
            return (0..lanes.len()).map(|_| Ok(empty_proposal())).collect();
        }
        if active_count == 1 {
            let mut out = Vec::with_capacity(lanes.len());
            for (lane, rng) in lanes.iter_mut().zip(rngs.iter_mut()) {
                if lane.max_drafts == 0 {
                    out.push(Ok(empty_proposal()));
                } else {
                    out.push(lane.ctx.propose_block(
                        draft,
                        view,
                        lane.anchor_id,
                        lane.max_drafts,
                        lane.params,
                        *rng,
                        lane.confidence,
                    ));
                }
            }
            return out;
        }

        let full_len = draft.config.block_size;
        let mut active_indices = Vec::with_capacity(active_count);
        let mut active_caps = Vec::with_capacity(active_count);
        let mut active_greedy = Vec::with_capacity(active_count);
        let mut dflash_lanes = Vec::with_capacity(active_count);
        let mut active_rngs: Vec<&mut dyn rand::Rng> = Vec::with_capacity(active_count);
        for (idx, (lane, rng)) in lanes.iter_mut().zip(rngs.iter_mut()).enumerate() {
            if lane.max_drafts == 0 {
                continue;
            }
            let temperature = lane
                .params
                .sampling_config
                .unwrap_or_default()
                .temperature
                .unwrap_or(1.0);
            let greedy = is_greedy_temperature(temperature);
            let device_path = lane.params.repetition_penalty == 1.0
                && lane.params.presence_penalty == 0.0
                && lane.params.frequency_penalty == 0.0;
            active_indices.push(idx);
            active_caps.push(lane.max_drafts.min(full_len));
            active_greedy.push(greedy);
            dflash_lanes.push(DFlash2BatchProposalLane {
                context: &mut lane.ctx.cache,
                anchor: lane.anchor_id,
                temperature,
                device_path,
                want_confidence: greedy && lane.confidence,
            });
            active_rngs.push(&mut **rng);
        }

        let raw_outputs =
            draft.propose_with_batched(view, &mut dflash_lanes, &mut active_rngs, full_len);

        // Best-effort single-sync eval for all healthy confidence tensors; if the batch eval
        // fails on one broken lane, each lane's individual `to_float32()` below isolates it.
        let conf_refs: Vec<&MxArray> = raw_outputs
            .iter()
            .filter_map(|res| res.as_ref().ok().and_then(|(_, _, conf)| conf.as_ref()))
            .collect();
        if !conf_refs.is_empty() {
            let _ = MxArray::eval_arrays(&conf_refs);
        }

        let mut out: Vec<Result<DsparkProposal>> =
            (0..lanes.len()).map(|_| Ok(empty_proposal())).collect();
        for (((orig_idx, cap), greedy), raw_res) in active_indices
            .into_iter()
            .zip(active_caps)
            .zip(active_greedy)
            .zip(raw_outputs)
        {
            out[orig_idx] = raw_res.and_then(|(path, draft_sparse_dists, conf_arr)| {
                let keep_probabilities = match conf_arr {
                    Some(arr) => {
                        let mut probs = arr.to_float32()?.to_vec();
                        probs.truncate(cap);
                        Some(probs)
                    }
                    None => None,
                };
                let mut proposal = if greedy {
                    match path {
                        SelectorPath::Device(ids) => DsparkProposal {
                            draft_ids: Vec::new(),
                            device_draft_ids: Some(ids),
                            device_draft_sparse: None,
                            draft_dists: Vec::new(),
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities,
                        },
                        SelectorPath::Host(ids) => DsparkProposal {
                            draft_ids: ids,
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists: Vec::new(),
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities,
                        },
                        SelectorPath::Sampled { .. } => {
                            return Err(Error::from_reason(
                                "Inkling2 DFlash2 greedy proposal unexpectedly returned a sampled path",
                            ));
                        }
                    }
                } else {
                    match path {
                        SelectorPath::Sampled { ids, rows } => DsparkProposal {
                            draft_ids: Vec::new(),
                            device_draft_ids: Some(ids),
                            device_draft_sparse: Some(rows),
                            draft_dists: Vec::new(),
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities: None,
                        },
                        SelectorPath::Host(ids) => DsparkProposal {
                            draft_ids: ids,
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists: Vec::new(),
                            draft_sparse_dists,
                            keep_probabilities: None,
                        },
                        SelectorPath::Device(_) => {
                            return Err(Error::from_reason(
                                "Inkling2 DFlash2 sampled proposal unexpectedly returned a greedy device path",
                            ));
                        }
                    }
                };
                truncate_proposal(&mut proposal, cap)?;
                Ok(proposal)
            });
        }
        out
    }

    /// Draft unevaluated `(candidates [1, L, K] Int32, scores [L, K, K] Float32)`
    /// transition lattice arrays for verify-tree construction.
    pub fn propose_tree_lattice(
        &mut self,
        draft: &DFlash2Model,
        view: &mut Inkling2TargetView<'_>,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        draft.propose_tree_lattice_arrays_embedded(view, &mut self.cache, anchor, max_len)
    }
}

/// Unified per-sequence draft context owned by whole-turn & scheduled Inkling-2-Mini turns.
pub enum Inkling2DraftContext {
    Dspark(Inkling2DsparkContext),
    Dflash2(Box<Inkling2Dflash2Context>),
}

impl Inkling2DraftContext {
    pub fn committed_len(&self) -> i32 {
        match self {
            Self::Dspark(ctx) => ctx.committed_len,
            Self::Dflash2(ctx) => ctx.committed_len(),
        }
    }

    pub fn buffer_bytes(&self) -> u64 {
        match self {
            Self::Dspark(ctx) => ctx.buffer_bytes(),
            Self::Dflash2(ctx) => ctx.buffer_bytes(),
        }
    }

    pub fn mlx_buffer_bytes(&self) -> u64 {
        match self {
            Self::Dspark(ctx) => ctx.buffer_bytes(),
            Self::Dflash2(ctx) => ctx.mlx_buffer_bytes(),
        }
    }

    pub fn eval_state(&self) -> Result<()> {
        match self {
            Self::Dspark(ctx) => ctx.eval_state(),
            Self::Dflash2(ctx) => ctx.eval_state(),
        }
    }

    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match self {
            Self::Dspark(ctx) => ctx.collect_arrays(out),
            Self::Dflash2(ctx) => ctx.collect_arrays(out),
        }
    }
}

pub fn empty_proposal() -> DsparkProposal {
    DsparkProposal {
        draft_ids: Vec::new(),
        device_draft_ids: None,
        device_draft_sparse: None,
        draft_dists: Vec::new(),
        draft_sparse_dists: Vec::new(),
        keep_probabilities: None,
    }
}

fn truncate_proposal(proposal: &mut DsparkProposal, cap: usize) -> Result<()> {
    if let Some(ref ids) = proposal.device_draft_ids {
        let len = ids.shape_at(0)? as usize;
        if cap < len {
            proposal.device_draft_ids = Some(ids.slice_axis(0, 0, cap as i64)?);
        }
    }
    if let Some(ref mut sparse) = proposal.device_draft_sparse {
        let len = sparse.ids.shape_at(0)? as usize;
        if cap < len {
            sparse.ids = sparse.ids.slice_axis(0, 0, cap as i64)?;
            sparse.probs = sparse.probs.slice_axis(0, 0, cap as i64)?;
        }
    }
    if proposal.draft_ids.len() > cap {
        proposal.draft_ids.truncate(cap);
    }
    if proposal.draft_sparse_dists.len() > cap {
        proposal.draft_sparse_dists.truncate(cap);
    }
    if let Some(ref mut probs) = proposal.keep_probabilities
        && probs.len() > cap
    {
        probs.truncate(cap);
    }
    Ok(())
}

/// True when `path` is a DFlash2 companion directory holding a valid `config.json`
/// declaring `"DFlash2DraftModel"` in `architectures` plus `model.safetensors`.
pub fn is_dflash2_dir(path: &Path) -> bool {
    if !path.is_dir() || !path.join("model.safetensors").is_file() {
        return false;
    }
    let config_path = path.join("config.json");
    let Ok(raw) = fs::read_to_string(&config_path) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    parsed
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|archs| {
            archs
                .iter()
                .any(|entry| entry.as_str() == Some("DFlash2DraftModel"))
        })
}

/// Auto-discover compatible Inkling-2-Mini DFlash2 companion directories in priority order:
/// 1. Colocated `<modelDir>/draft/`
/// 2. Sibling `<parent(modelDir)>/inkling-2-mini-dflash2/` (case-insensitive)
/// 3. Any other sibling DFlash2 directory whose config matches `target_shape`
pub fn discover_inkling2_dflash2_candidates(
    source_dir: &Path,
    asset_dir: &Path,
    target_shape: DFlash2TargetShape,
) -> Vec<PathBuf> {
    let mut base_dirs = Vec::new();
    let mut seen_base = HashSet::new();
    for dir in [source_dir, asset_dir] {
        let owned = dir.to_path_buf();
        if seen_base.insert(owned.clone()) {
            base_dirs.push(owned);
        }
        if let Ok(canon) = fs::canonicalize(dir)
            && seen_base.insert(canon.clone())
        {
            base_dirs.push(canon);
        }
    }

    let mut out = Vec::new();
    let mut seen_out = HashSet::new();
    let mut push_if_valid = |cand: PathBuf| {
        if !is_dflash2_dir(&cand) {
            return;
        }
        let Ok(cfg) = read_dflash2_config(&cand) else {
            return;
        };
        if cfg.validate_target(target_shape).is_err() {
            return;
        }
        let key = fs::canonicalize(&cand).unwrap_or_else(|_| cand.clone());
        if seen_out.insert(key) {
            out.push(cand);
        }
    };

    // 1. Explicit colocated `<modelDir>/draft/`
    for dir in &base_dirs {
        push_if_valid(dir.join("draft"));
    }

    // 2. Named companion `inkling-2-mini-dflash2` inside `base_dirs` (standalone GGUF
    // residing directly in a shared models store) and `parent(base_dirs)` (repo subdir),
    // followed by any other shape-matching sibling DFlash2 directory.
    let mut search_roots = Vec::new();
    let mut seen_roots = HashSet::new();
    for dir in &base_dirs {
        if seen_roots.insert(dir.clone()) {
            search_roots.push(dir.clone());
        }
        if let Some(parent) = dir.parent() {
            let owned = parent.to_path_buf();
            if seen_roots.insert(owned.clone()) {
                search_roots.push(owned);
            }
        }
    }
    for root in &search_roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        let mut named = Vec::new();
        let mut others = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if lower == "inkling-2-mini-dflash2" {
                named.push(path);
            } else if lower != "draft" {
                others.push(path);
            }
        }
        named.sort();
        others.sort();
        for cand in named.into_iter().chain(others) {
            push_if_valid(cand);
        }
    }

    out
}

impl Inkling2Inner {
    /// Construct an [`Inkling2TargetView`] borrowing this backbone's embedding,
    /// `embed_norm`, and shared `lm_head`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn target_view(&self) -> Inkling2TargetView<'_> {
        self.target_view_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn target_view(&self) -> Inkling2TargetView<'_> {
        self.target_view_inner()
    }

    fn target_view_inner(&self) -> Inkling2TargetView<'_> {
        Inkling2TargetView {
            embed_tokens: &self.embed_tokens,
            embed_norm: &self.embed_norm,
            lm_head: &self.lm_head,
            lm_head_bf16_unpadded: self.lm_head_bf16_unpadded.as_ref(),
            rms_norm_eps: self.config.rms_norm_eps as f32,
            unpadded_vocab_size: self.config.effective_unpadded_vocab_size(),
        }
    }

    /// Chunked whole-turn paged prefill that seeds a DFlash2 context cache with
    /// target hidden taps (`[5, 23, 41, 48]`), splits at rolling checkpoints,
    /// extra capture boundaries, and prompt junction via
    /// `prefill_sub_boundaries_with_extra`, captures live 4-bit
    /// [`DraftContextWindow`] snapshots at every block boundary, and publishes
    /// rolling/junction checkpoints into [`Inkling2StateStore`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_prefill_dflash2_with_taps(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        prefix: &super::paged_forward::Inkling2PrefixState,
        ctx: &mut Inkling2Dflash2Context,
    ) -> Result<MxArray> {
        self.paged_prefill_dflash2_with_taps_inner(seq_id, tokens, image_embeddings, prefix, ctx)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_prefill_dflash2_with_taps(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        prefix: &super::paged_forward::Inkling2PrefixState,
        ctx: &mut Inkling2Dflash2Context,
    ) -> Result<MxArray> {
        self.paged_prefill_dflash2_with_taps_inner(seq_id, tokens, image_embeddings, prefix, ctx)
    }

    fn paged_prefill_dflash2_with_taps_inner(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        prefix: &super::paged_forward::Inkling2PrefixState,
        ctx: &mut Inkling2Dflash2Context,
    ) -> Result<MxArray> {
        if tokens.is_empty() {
            return Err(Error::from_reason("Inkling2 DFlash2 prefill: empty tokens"));
        }
        let mut img_cursor = 0usize;
        if let Some(img_emb) = image_embeddings {
            let total_pads = tokens
                .iter()
                .filter(|&&tok| tok == crate::tools::inkling::IMAGE_PAD_ID)
                .count();
            let img_rows = img_emb.shape()?[0] as usize;
            if total_pads != img_rows {
                return Err(Error::from_reason(format!(
                    "Inkling2 DFlash2 prefill: prompt has {total_pads} IMAGE_PAD tokens \
                     but image_embeddings has {img_rows} rows"
                )));
            }
        }
        let (chunk_limit, bs) = {
            let rt = self.paged.as_ref().ok_or_else(|| {
                Error::from_reason("Inkling2 DFlash2 prefill: paged runtime missing")
            })?;
            let existing = rt.coordinator.request_token_count_all(seq_id).unwrap_or(0);
            let added = u32::try_from(tokens.len())
                .map_err(|_| Error::from_reason("Inkling2 DFlash2 prompt length overflows u32"))?;
            let final_total = existing.checked_add(added).ok_or_else(|| {
                Error::from_reason("Inkling2 DFlash2 prompt total length overflows u32")
            })?;
            if !rt.coordinator.can_fit_logical_tokens(final_total) {
                let capacity = rt.coordinator.max_capacity_tokens();
                return Err(Error::from_reason(format!(
                    "context_length_exceeded: requested {final_total} tokens, \
                     paged cache capacity is {capacity} tokens"
                )));
            }
            (rt.prefill_chunk_size, rt.coordinator.block_size().max(1))
        };
        let (tap_visits, sliding_window) = {
            let draft = self.dflash2.as_ref().ok_or_else(|| {
                Error::from_reason("Inkling2 DFlash2 prefill: DFlash2 draft model missing")
            })?;
            (
                draft.config.target_layers.clone(),
                draft.config.sliding_window,
            )
        };

        let abs_base = prefix.effective_cached_prefix_len;
        let full_tokens = &prefix.full_tokens;
        let full_prompt_len = full_tokens.len();
        let cache_salt = prefix.cache_salt;
        let reuse_cache = prefix.reuse_cache;

        // Collect all capture/end targets where a complete `sliding_window`-long
        // draft window or live draft KV ring is required: planned 4096 rolling
        // checkpoints, installed extra capture boundaries, and prompt junction
        // (only when `reuse_cache` permits shared StateStore publication) plus
        // the final prompt end.
        let extra_boundaries = if reuse_cache {
            self.paged
                .as_ref()
                .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id))
                .cloned()
        } else {
            None
        };
        let mut targets: Vec<usize> = Vec::new();
        if reuse_cache
            && let (Ok(prompt_u32), Ok(base_u32)) =
                (u32::try_from(full_prompt_len), u32::try_from(abs_base))
        {
            for cp in super::state_disk::planned_rolling_checkpoints(prompt_u32, base_u32, bs) {
                let cp_us = cp as usize;
                if cp_us > abs_base && cp_us < full_prompt_len {
                    targets.push(cp_us);
                }
            }
            let junction = ((prompt_u32.saturating_sub(1) / bs) * bs) as usize;
            if junction > abs_base && junction < full_prompt_len {
                targets.push(junction);
            }
            if let Some(ref extra) = extra_boundaries {
                for &b in extra {
                    let b_us = b as usize;
                    if b_us > abs_base && b_us < full_prompt_len {
                        targets.push(b_us);
                    }
                }
            }
        }
        targets.push(full_prompt_len);
        targets.sort_unstable();
        targets.dedup();

        let total_len = tokens.len();
        let mut offset = 0usize;
        let mut final_logits = None;

        while offset < total_len {
            let chunk_end = (offset + chunk_limit).min(total_len);
            let abs_chunk_start = abs_base + offset;
            let abs_chunk_end = abs_base + chunk_end;
            let subs = if reuse_cache {
                super::paged_forward::prefill_sub_boundaries_with_extra(
                    abs_chunk_start,
                    abs_chunk_end,
                    full_prompt_len,
                    bs,
                    extra_boundaries.as_ref(),
                )
            } else {
                vec![abs_chunk_end]
            };
            let mut abs_sub_start = abs_chunk_start;

            for abs_sub_end in subs {
                if self
                    .turn_cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
                {
                    return Err(Error::from_reason("prefill cancelled"));
                }
                let sub_start = abs_sub_start - abs_base;
                let sub_end = abs_sub_end - abs_base;
                let sub_chunk = &tokens[sub_start..sub_end];
                let is_final_chunk = sub_end == total_len;
                // Tap whenever `[abs_sub_start..abs_sub_end)` overlaps the
                // `[target - sliding_window .. target)` window of ANY planned rolling
                // checkpoint, prompt junction, or final prompt end.
                let needs_taps = targets.iter().any(|&target| {
                    abs_sub_end > target.saturating_sub(sliding_window) && abs_sub_start < target
                });

                let first_pos = {
                    let rt = self.paged.as_mut().ok_or_else(|| {
                        Error::from_reason("Inkling2 DFlash2 prefill: paged runtime missing")
                    })?;
                    rt.ensure_conv_state(seq_id, &self.config)?;
                    rt.coordinator
                        .request_token_count_all(seq_id)
                        .map_err(Error::from_reason)?
                };
                self.record_tokens_all_exclusive(seq_id, sub_chunk)
                    .map_err(Error::from_reason)?;

                let chunk_img = if let Some(img_emb) = image_embeddings {
                    let pad_count = sub_chunk
                        .iter()
                        .filter(|&&tok| tok == crate::tools::inkling::IMAGE_PAD_ID)
                        .count();
                    if pad_count > 0 {
                        let d = img_emb.shape()?[1];
                        let slice = img_emb.slice(
                            &[img_cursor as i64, 0],
                            &[(img_cursor + pad_count) as i64, d],
                        )?;
                        img_cursor += pad_count;
                        Some(slice)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let tap_arg: &[usize] = if needs_taps { &tap_visits } else { &[] };
                let (logits_opt, taps) = self.forward_paged_single_chunk_with_taps(
                    seq_id,
                    sub_chunk,
                    chunk_img.as_ref(),
                    first_pos,
                    is_final_chunk,
                    tap_arg,
                )?;

                let _ = self.settle_paged_step(seq_id)?;
                if needs_taps {
                    let fused = {
                        let draft = self.dflash2.as_ref().ok_or_else(|| {
                            Error::from_reason(
                                "Inkling2 DFlash2 prefill: DFlash2 draft model disappeared",
                            )
                        })?;
                        ctx.append_taps(draft, &taps, sub_chunk)?
                    };
                    if reuse_cache && let Some(fused) = fused {
                        self.record_fused_to_draft_window_best_effort(seq_id, first_pos, &fused);
                    }
                } else {
                    ctx.cache.record_only(sub_chunk)?;
                }
                if let Ok(pos_after) = u32::try_from(first_pos as usize + sub_chunk.len()) {
                    if let Some(rt) = self.paged.as_mut() {
                        rt.record_block_boundary_conv(seq_id, pos_after);
                    }
                    if reuse_cache && pos_after as usize <= full_tokens.len() {
                        self.maybe_capture_rolling_checkpoint_best_effort(
                            seq_id,
                            full_tokens,
                            pos_after as usize,
                            cache_salt,
                            "DFlash2 prefill",
                        );
                    }
                }

                if is_final_chunk {
                    final_logits = logits_opt;
                } else if abs_sub_end == abs_chunk_end {
                    let mut ctx_arrays = Vec::new();
                    ctx.collect_arrays(&mut ctx_arrays);
                    ctx_arrays.retain(|arr| !arr.is_available());
                    if !ctx_arrays.is_empty() {
                        MxArray::flush_graph_barrier_with_context(
                            &ctx_arrays,
                            "inkling2_dflash2_prefill_chunk",
                        )?;
                    }
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                }
                abs_sub_start = abs_sub_end;
            }
            offset = chunk_end;
        }

        final_logits
            .ok_or_else(|| Error::from_reason("Inkling2 DFlash2 prefill produced no final logits"))
    }
}
