//! Muse-Glimmer 1.5 DFlash2 target adapter, context wrapper, and companion loaders.
//!
//! Verified against `sglang/srt/models/{muse_glimmer,dflash}.py` and
//! `llama.cpp/src/models/{muse-glimmer,dflash}.cpp`:
//! - **Target layer taps**: post-layer residuals (e.g. `[1, 13, 25, 37, 49]`,
//!   `reads_layer_inputs = false`).
//! - **Query token embeddings**: raw `target.embed_tokens(ids)` (NO `rms_norm_unscaled`).
//! - **Draft LM head logits**: raw `lm_head(draft_norm(h))` (`output_multiplier = 1.0`,
//!   `final_logit_softcapping = None` unless the draft checkpoint explicitly sets it).

#![cfg_attr(not(feature = "test-hooks"), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};
use crate::engine::backend::DsparkProposal;
use crate::engine::params::ChatParams;
use crate::models::quant_dispatch::PerLayerQuant;
use crate::models::quantized_linear::LinearProj;
use crate::models::qwen3_5::dflash2::{
    DFlash2AppendRollback, DFlash2BatchProposalLane, DFlash2Config, DFlash2ContextCache,
    DFlash2Model, DFlash2TargetShape, DFlash2TargetView, DRAFT_RING_GUARD_SLOTS, SelectorPath,
    load_dflash2, load_dflash2_from_gguf_params, read_dflash2_config,
};
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::models::qwen3_5::verify_tree::{
    LookupAcceptance, LookupIndex, MAX_LOOKUP_CHAIN, VerifyBudget,
    cuda::{TreeLookupQuery, prepare_tree_lookup},
};
use crate::nn::Embedding;
use crate::sampling::is_greedy_temperature;
use crate::tokenizer::Qwen3Tokenizer;
use crate::utils::safetensors::checkpoint_safetensors_files;

/// Maximum tokens retained in the line-number-stripped secondary SAM (`stripped_lookup`).
pub const STRIPPED_LOOKUP_MAX_TOKENS: usize = 65_536;
/// Sentinel token separating distinct stripped tool blocks and decode segments
/// inside `stripped_lookup` (guaranteed invalid vocab ID, never proposed).
pub const STRIPPED_LOOKUP_SENTINEL: u32 = u32::MAX - 1;
/// Minimum history jump (tokens) required to trigger UTF-8 decode + line-number
/// prefix scanning for `stripped_lookup` (skips normal 1..16-token decode steps).
pub const STRIPPED_LOOKUP_MIN_DELTA: usize = 64;
/// Maximum UTF-8 bytes of stripped tool text encoded in a single turn jump.
const STRIPPED_LOOKUP_MAX_TEXT_BYTES: usize = 262_144;

/// Match a single `read_file` / `grep` line-number prefix (`^\s*\d{1,7}(?:: |\t|\| )`)
/// and return the remainder of `line` with all code indentation after the single
/// separator preserved verbatim. Also strips empty numbered lines (`^\s*\d{1,7}[:|]\r?\n?$`)
/// so blank lines inside a numbered block keep contiguous runs intact.
fn strip_line_number_prefix(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    let digit_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let num_digits = i - digit_start;
    if !(1..=7).contains(&num_digits) || i >= bytes.len() {
        return None;
    }
    match bytes[i] {
        b'\t' => Some(&line[i + 1..]),
        b':' | b'|' => {
            if i + 1 < bytes.len() && bytes[i + 1] == b' ' {
                Some(&line[i + 2..])
            } else if i + 1 == bytes.len()
                || bytes[i + 1] == b'\n'
                || (bytes[i + 1] == b'\r' && i + 2 < bytes.len() && bytes[i + 2] == b'\n')
            {
                Some(&line[i + 1..])
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Scan `text` for numbered `read_file`/`grep` tool blocks (`^\s*\d{1,7}(?:: |\t|\| )`).
///
/// Returns `Some(stripped)` ONLY when at least 3 lines match AND either
/// `>= 40%` of non-empty lines match OR there is a contiguous run of `>= 3`
/// numbered lines. When `< 40%` of lines match overall (e.g. a full prompt
/// containing an embedded tool output), extracts only the contiguous numbered
/// runs so unnumbered prose already indexed in the primary SAM is not duplicated.
pub(crate) fn strip_numbered_tool_lines(text: &str) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let mut parsed: Vec<(bool, &str)> = Vec::new();
    let mut non_empty_lines = 0usize;
    let mut matched_lines = 0usize;
    let mut cur_run_start: Option<usize> = None;
    let mut cur_run_matched = 0usize;
    let mut max_contiguous_run = 0usize;
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();

    for line in text.split_inclusive('\n') {
        let idx = parsed.len();
        let trimmed_empty = line.trim().is_empty();
        if !trimmed_empty {
            non_empty_lines += 1;
        }
        if let Some(stripped) = strip_line_number_prefix(line) {
            matched_lines += 1;
            parsed.push((true, stripped));
            if cur_run_start.is_none() {
                cur_run_start = Some(idx);
            }
            cur_run_matched += 1;
            max_contiguous_run = max_contiguous_run.max(cur_run_matched);
        } else {
            parsed.push((false, line));
            if !trimmed_empty {
                if let Some(start) = cur_run_start.take() {
                    if cur_run_matched >= 3 {
                        runs.push((start, idx, cur_run_matched));
                    }
                    cur_run_matched = 0;
                }
            }
        }
    }
    if let Some(start) = cur_run_start
        && cur_run_matched >= 3
    {
        runs.push((start, parsed.len(), cur_run_matched));
    }

    let dense_match = non_empty_lines > 0 && matched_lines * 5 >= non_empty_lines * 2;
    if matched_lines < 3 || (!dense_match && max_contiguous_run < 3) {
        return None;
    }

    let mut out = String::new();
    if dense_match {
        out.reserve(text.len());
        for (_, piece) in &parsed {
            out.push_str(piece);
        }
    } else {
        for (run_idx, &(start, end, _)) in runs.iter().enumerate() {
            if run_idx > 0 && !out.ends_with('\n') {
                out.push('\n');
            }
            // Trim trailing unnumbered blank lines from the run slice.
            let mut trimmed_end = end;
            while trimmed_end > start && !parsed[trimmed_end - 1].0 {
                trimmed_end -= 1;
            }
            for &(_, piece) in &parsed[start..trimmed_end] {
                out.push_str(piece);
            }
        }
    }

    if out.is_empty() {
        return None;
    }
    if out.len() > STRIPPED_LOOKUP_MAX_TEXT_BYTES {
        let mut cut = out.len() - STRIPPED_LOOKUP_MAX_TEXT_BYTES;
        while cut < out.len() && !out.is_char_boundary(cut) {
            cut += 1;
        }
        out.drain(..cut);
    }
    Some(out)
}

use super::config::MuseGlimmerConfig;

/// Muse-Glimmer 1.5 target view for [`DFlash2Model`]:
/// - [`Self::embed`] runs raw `embed_tokens.forward(block)` (no `rms_norm_unscaled`).
/// - [`Self::logits`] projects raw `lm_head(hidden)` (or tied `embed_tokens.as_linear(hidden)`)
///   with `output_multiplier = 1.0` and no target softcap.
/// - [`Self::traced`] returns `Some((self.embed_tokens, self.lm_head))` to unlock full
///   `CompiledDraft` graph capture on Metal & CUDA.
/// - [`Self::target_lm_head_proj`] returns `self.lm_head` to unlock the CUDA embedded-head
///   fast path.
pub struct MuseGlimmerTargetView<'a> {
    pub embed_tokens: &'a Embedding,
    pub lm_head: Option<&'a LinearProj>,
}

impl DFlash2TargetView for MuseGlimmerTargetView<'_> {
    fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> Result<MxArray> {
        self.embed_tokens.forward(block)
    }

    fn logits(&mut self, hidden: &MxArray) -> Result<MxArray> {
        if let Some(LinearProj::Quantized(ql)) = self.lm_head {
            if crate::accelerator::cuda_ops_available()
                && ql.is_q4k_uniform()
                && let Some(logits) = ql.try_q4k_head_f32(hidden)?
            {
                return Ok(logits);
            }
            if let Some(logits) = ql.try_cuda_nvfp4_lm_head_f32(hidden)? {
                return Ok(logits);
            }
        }
        crate::models::forward::project_logits(hidden, self.lm_head, self.embed_tokens)
    }

    fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
        Some((self.embed_tokens, self.lm_head))
    }

    fn target_lm_head_proj(&self) -> Option<&LinearProj> {
        self.lm_head
    }

    /// Project only the `block_size` (`7`) proposal rows (skipping unused
    /// anchor row 0): Metal tiled Q4_K/Q6_K (`qmm_m8_nax`) and dense/non-tiled
    /// heads natively serve `M = 4..8` without padding penalty, saving 12.5% of
    /// draft `lm_head` compute and a `[1, 202048]` DRAM write/slice every wave.
    fn project_proposals_only(&self) -> bool {
        true
    }
}

/// Target shape contract for Muse-Glimmer 1.5 DFlash2 validation.
///
/// Leaves `final_logit_softcapping: None` so `CandidateSelector` does NOT apply
/// the target's `20.0` softcap unless the draft checkpoint explicitly specifies
/// one, and `reads_layer_inputs: false` because Muse-Glimmer taps post-layer
/// residuals (`[1, 13, 25, 37, 49]`).
pub fn muse_dflash2_target_shape(config: &MuseGlimmerConfig) -> DFlash2TargetShape {
    let text = &config.text_config;
    DFlash2TargetShape {
        hidden_size: text.hidden_size,
        vocab_size: text.vocab_size,
        valid_vocab_size: text.vocab_size,
        num_layers: text.num_hidden_layers,
        final_logit_softcapping: None,
        reads_layer_inputs: false,
    }
}

/// Resolve the target shape used to validate a loaded draft config: preserves
/// `final_logit_softcapping = None` unless the draft checkpoint itself declares
/// a positive softcap.
fn effective_target_shape(
    base: DFlash2TargetShape,
    draft_cfg: &DFlash2Config,
) -> DFlash2TargetShape {
    let mut target = base;
    if let Some(cap) = draft_cfg
        .final_logit_softcapping
        .filter(|c| c.is_finite() && *c > 0.0)
    {
        target.final_logit_softcapping = Some(cap);
    }
    target
}

/// True when `dir` is a directory whose `config.json` declares
/// `"DFlash2DraftModel"` in `architectures`.
pub fn is_dflash2_checkpoint_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let config_path = dir.join("config.json");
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

fn dir_has_dflash2_weights(dir: &Path) -> bool {
    if dir.join("model.safetensors").is_file() {
        return true;
    }
    checkpoint_safetensors_files(dir).is_ok_and(|files| {
        files.iter().any(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n != "mask_embedding.safetensors")
        })
    })
}

/// Auto-discover compatible Muse-Glimmer DFlash2 companion directories in
/// priority order:
/// 1. Colocated `<modelDir>/draft/`
/// 2. Sibling / child `muse-glimmer*dflash2*` directories
/// 3. Any other sibling DFlash2 directory whose config matches `target_shape`
pub fn discover_muse_dflash2_candidates(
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
        if !is_dflash2_checkpoint_dir(&cand) || !dir_has_dflash2_weights(&cand) {
            return;
        }
        let Ok(cfg) = read_dflash2_config(&cand) else {
            return;
        };
        let target = effective_target_shape(target_shape, &cfg);
        if cfg.validate_target(target).is_err() {
            return;
        }
        let key = fs::canonicalize(&cand).unwrap_or_else(|_| cand.clone());
        if seen_out.insert(key) {
            out.push(cand);
        }
    };

    for dir in &base_dirs {
        push_if_valid(dir.join("draft"));
    }

    const QUANT_TAGS: &[&str] = &["nvfp4", "mxfp8", "int4", "fp8", "q8", "q6", "q4"];
    let target_names: Vec<String> = base_dirs
        .iter()
        .filter_map(|d| d.file_name())
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .collect();
    let target_quant_tags: Vec<&'static str> = QUANT_TAGS
        .iter()
        .copied()
        .filter(|tag| target_names.iter().any(|name| name.contains(tag)))
        .collect();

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
        let mut ranked: Vec<(u8, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if lower == "draft" {
                continue;
            }
            let exact_stem = target_names.iter().any(|t| {
                lower == format!("{t}-assistant")
                    || lower == format!("{t}_assistant")
                    || lower == format!("{t}-dflash2")
                    || lower == format!("{t}_dflash2")
            });
            let is_draft_named = lower.contains("dflash2") || lower.contains("assistant");
            let is_muse_draft = lower.contains("muse") && is_draft_named;
            let matches_target_quant = !target_quant_tags.is_empty()
                && target_quant_tags.iter().any(|tag| lower.contains(tag));
            let has_other_quant = QUANT_TAGS
                .iter()
                .any(|tag| lower.contains(tag) && !target_quant_tags.contains(tag));
            let tier = if exact_stem {
                0
            } else if is_muse_draft && matches_target_quant {
                1
            } else if is_muse_draft && !has_other_quant {
                2
            } else if is_muse_draft {
                3
            } else {
                4
            };
            ranked.push((tier, path));
        }
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, cand) in ranked {
            push_if_valid(cand);
        }
    }

    out
}

/// Load a Muse-Glimmer 1.5 DFlash2 drafter from a SafeTensors directory
/// (supports BF16, `fractional_q4`, and ModelOpt NVFP4 via `load_dflash2`),
/// validate it against `config`, and enable dense CUDA/Metal execution defaults.
pub fn load_muse_dflash2_from_dir(
    dir: &Path,
    config: &MuseGlimmerConfig,
) -> Result<(DFlash2Model, u64)> {
    let (mut model, weight_bytes) = load_dflash2(dir)?;
    let target = effective_target_shape(muse_dflash2_target_shape(config), &model.config);
    model.validate_target(target)?;
    model.configure_dense_execution();
    model.set_project_proposals_only(true);
    Ok((model, weight_bytes))
}

/// Load a Muse-Glimmer 1.5 DFlash2 drafter from preloaded GGUF parameters and
/// its synthesized `dflash_config` JSON block.
pub fn load_muse_dflash2_from_gguf(
    dflash_json: &serde_json::Value,
    params: HashMap<String, MxArray>,
    config: &MuseGlimmerConfig,
    default_plq: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
) -> Result<(DFlash2Model, u64)> {
    let text = &config.text_config;
    let (draft_config, traditional_rope) = DFlash2Config::from_muse_gguf_config(
        dflash_json,
        text.vocab_size,
        Some(text.num_hidden_layers),
    )?;
    let target = effective_target_shape(muse_dflash2_target_shape(config), &draft_config);
    let (mut model, weight_bytes) = load_dflash2_from_gguf_params(
        draft_config,
        params,
        &target,
        default_plq,
        overrides,
        traditional_rope,
    )?;
    model.configure_dense_execution();
    model.set_project_proposals_only(true);
    Ok((model, weight_bytes))
}

/// Normalize a single tap tensor (`[1, T, H]` or `[T, H]`) into `[keep, H]` BF16
/// (or full `[total_rows, H]` when `keep == total_rows`).
fn slice_tap_2d_bf16(tap: &MxArray, keep: usize, expected_hidden: usize) -> Result<MxArray> {
    let ndim = tap.ndim()?;
    let (total_rows, cols, sliced_2d) = match ndim {
        2 => {
            let rows = tap.shape_at(0)? as usize;
            let cols = tap.shape_at(1)? as usize;
            if keep > rows {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 tap keep={keep} exceeds 2D tap rows {rows}"
                )));
            }
            let s = if keep < rows {
                tap.slice_axis(0, 0, keep as i64)?
            } else {
                tap.clone()
            };
            (rows, cols, s)
        }
        3 => {
            let batch = tap.shape_at(0)?;
            if batch != 1 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 expects [1, T, H] tap, got batch={batch}"
                )));
            }
            let rows = tap.shape_at(1)? as usize;
            let cols = tap.shape_at(2)? as usize;
            if keep > rows {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 tap keep={keep} exceeds 3D tap rows {rows}"
                )));
            }
            let s = if keep < rows {
                tap.slice_axis(1, 0, keep as i64)?
            } else {
                tap.clone()
            };
            (rows, cols, s.reshape(&[keep as i64, cols as i64])?)
        }
        other => {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash2 tap must be 2D [T, H] or 3D [1, T, H], got {other}D"
            )));
        }
    };
    let _ = total_rows;
    if cols != expected_hidden {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer DFlash2 tap hidden {cols} != expected {expected_hidden}"
        )));
    }
    if sliced_2d.dtype()? == DType::BFloat16 {
        Ok(sliced_2d)
    } else {
        sliced_2d.astype(DType::BFloat16)
    }
}

fn tap_row_count(tap: &MxArray) -> Result<usize> {
    match tap.ndim()? {
        2 => Ok(tap.shape_at(0)? as usize),
        3 => {
            if tap.shape_at(0)? != 1 {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 expects [1, T, H] tap, got batch={}",
                    tap.shape_at(0)?
                )));
            }
            Ok(tap.shape_at(1)? as usize)
        }
        other => Err(Error::from_reason(format!(
            "Muse-Glimmer DFlash2 tap must be 2D or 3D, got {other}D"
        ))),
    }
}

/// Slice `taps` (`[T, H]` or `[1, T, H]`) to `[1, keep, expected_hidden]` BF16
/// per tap layer for batched DFlash2 context fusion (`append_taps_batched_store_multi_with_fused`).
pub(crate) fn slice_taps_3d_bf16(
    taps: &[MxArray],
    keep: usize,
    expected_taps: usize,
    expected_hidden: usize,
) -> Result<Vec<MxArray>> {
    if expected_taps == 0 || taps.len() != expected_taps {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer DFlash2 slice_taps_3d_bf16 expected {expected_taps} taps, got {}",
            taps.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_taps);
    for tap in taps {
        out.push(slice_tap_2d_bf16(tap, keep, expected_hidden)?.expand_dims(0)?);
    }
    Ok(out)
}

/// Normalize a tap tensor (`[T, H]`, `[1, T, H]`, or `[T, 1, H]`) to 2D `[T, H]`.
fn tap_as_2d(tap: &MxArray, expected_hidden: usize) -> Result<(MxArray, usize)> {
    let ndim = tap.ndim()?;
    let (rows, cols, out_2d) = match ndim {
        2 => {
            let rows = tap.shape_at(0)? as usize;
            let cols = tap.shape_at(1)? as usize;
            (rows, cols, tap.clone())
        }
        3 => {
            let d0 = tap.shape_at(0)?;
            let d1 = tap.shape_at(1)?;
            let cols = tap.shape_at(2)? as usize;
            if d0 == 1 {
                (d1 as usize, cols, tap.reshape(&[d1, cols as i64])?)
            } else if d1 == 1 {
                (d0 as usize, cols, tap.reshape(&[d0, cols as i64])?)
            } else {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 expects [1, T, H] or [T, 1, H] tap, got [{d0}, {d1}, {cols}]"
                )));
            }
        }
        other => {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash2 tap must be 2D or 3D, got {other}D"
            )));
        }
    };
    if cols != expected_hidden {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer DFlash2 tap hidden {cols} != expected {expected_hidden}"
        )));
    }
    Ok((out_2d, rows))
}

/// Per-sequence DFlash2 context wrapper for Muse-Glimmer 1.5, holding the
/// sliding draft KV cache (with token lineage provenance), an optional live
/// 4-bit [`DraftContextWindow`] for prefix checkpointing / SSD restore, and
/// per-sequence suffix-automaton prompt lookup + online verify-tree calibration.
pub struct MuseDflash2Context {
    pub cache: DFlash2ContextCache,
    pub window: Option<DraftContextWindow>,
    pub lookup: LookupIndex,
    /// Secondary SAM indexing line-number-stripped `read_file`/`grep` tool outputs
    /// (capped at [`STRIPPED_LOOKUP_MAX_TOKENS`] = 65,536 tokens).
    pub stripped_lookup: LookupIndex,
    /// Prefix length of `req.token_history` already scanned for `stripped_lookup`.
    pub stripped_synced_history_len: usize,
    /// Cache salt associated with the currently synchronized `lookup` / `stripped_lookup`.
    pub lookup_cache_salt: Option<u64>,
    /// Exact post-commit `lookup.total_len()` eligible for O(1) SAM sync skip.
    pub lookup_synced_len: Option<usize>,
    /// Trailing token count to spot-check on O(1) SAM sync skip.
    pub lookup_tail_len: usize,
    pub lookup_acc: LookupAcceptance,
    pub verify_budget: VerifyBudget,
}

/// One lane participating in [`MuseDflash2Context::propose_blocks_batched`].
pub struct BatchedMuseDflash2Lane<'a> {
    pub ctx: &'a mut MuseDflash2Context,
    pub anchor_id: u32,
    pub max_drafts: usize,
    pub params: &'a ChatParams,
    pub confidence: bool,
}

impl MuseDflash2Context {
    pub fn new(config: &DFlash2Config) -> Self {
        Self {
            cache: DFlash2ContextCache::new_with_guard_slots(config, DRAFT_RING_GUARD_SLOTS),
            window: None,
            lookup: LookupIndex::new(),
            stripped_lookup: LookupIndex::new(),
            stripped_synced_history_len: 0,
            lookup_cache_salt: None,
            lookup_synced_len: None,
            lookup_tail_len: 0,
            lookup_acc: LookupAcceptance::new(),
            verify_budget: VerifyBudget::new(),
        }
    }

    /// Construct a context with an eagerly allocated 4-bit [`DraftContextWindow`]
    /// sized to `config.hidden_size` x `config.sliding_window`.
    pub fn with_context_window(config: &DFlash2Config) -> Result<Self> {
        Ok(Self {
            cache: DFlash2ContextCache::new_with_guard_slots(config, DRAFT_RING_GUARD_SLOTS),
            window: Some(config.context_window()?),
            lookup: LookupIndex::new(),
            stripped_lookup: LookupIndex::new(),
            stripped_synced_history_len: 0,
            lookup_cache_salt: None,
            lookup_synced_len: None,
            lookup_tail_len: 0,
            lookup_acc: LookupAcceptance::new(),
            verify_budget: VerifyBudget::new(),
        })
    }

    /// Restore a live [`MuseDflash2Context`] at `lineage.len()` by re-projecting
    /// the sliding draft KV ring from a saved 4-bit [`DraftContextWindow`].
    ///
    /// Supports both exact-end windows (`saved_window.end() == lineage.len()`)
    /// and retained rollback windows (`saved_window.begin() <= first &&
    /// saved_window.end() > lineage.len()`) so live rollbacks never drop DFlash2
    /// back to autoregressive decoding.
    pub fn restore_from_window(
        config: &DFlash2Config,
        draft: &DFlash2Model,
        saved_window: &DraftContextWindow,
        lineage: &[u32],
        retain_window: bool,
    ) -> Result<Self> {
        Self::restore_from_window_inner(config, draft, saved_window, lineage, retain_window, false)
    }

    /// Async counterpart to [`Self::restore_from_window`]: submits the restored
    /// DFlash2 KV ring via [`DFlash2ContextCache::restore_async`] so prefix-hit
    /// restore overlaps with subsequent suffix prefill/decode without stalling.
    ///
    /// Callers restoring from a live mutable [`DraftContextWindow`] MUST first
    /// freeze a read-only snapshot via `DraftContextWindow::detach_snapshot()`.
    pub(crate) fn restore_from_window_async(
        config: &DFlash2Config,
        draft: &DFlash2Model,
        saved_window: &DraftContextWindow,
        lineage: &[u32],
        retain_window: bool,
    ) -> Result<Self> {
        Self::restore_from_window_inner(config, draft, saved_window, lineage, retain_window, true)
    }

    fn restore_from_window_inner(
        config: &DFlash2Config,
        draft: &DFlash2Model,
        saved_window: &DraftContextWindow,
        lineage: &[u32],
        retain_window: bool,
        async_eval: bool,
    ) -> Result<Self> {
        let depth = u32::try_from(lineage.len())
            .map_err(|_| Error::from_reason("Muse-Glimmer DFlash2 lineage exceeds u32"))?;
        let ring = DFlash2ContextCache::new_with_guard_slots(config, DRAFT_RING_GUARD_SLOTS);
        let cache = if async_eval {
            DFlash2ContextCache::restore_async(ring, draft, saved_window, lineage)?
        } else {
            DFlash2ContextCache::restore(ring, draft, saved_window, lineage)?
        };
        let window = if retain_window {
            let mut live = config.context_window()?;
            if saved_window.end() == depth && saved_window.slots() == live.slots() {
                live.copy_from(saved_window)?;
            } else {
                let target_slots = live.slots();
                let new_begin = saved_window.begin().max(depth.saturating_sub(target_slots));
                let raw = saved_window.repack_range_bytes(new_begin, depth, target_slots)?;
                if !live.read_bytes(&raw, new_begin, depth)? {
                    return Err(Error::from_reason(
                        "Muse-Glimmer DFlash2 failed to retain repacked draft context window",
                    ));
                }
            }
            Some(live)
        } else {
            None
        };
        Ok(Self {
            cache,
            window,
            lookup: LookupIndex::new(),
            stripped_lookup: LookupIndex::new(),
            stripped_synced_history_len: 0,
            lookup_cache_salt: None,
            lookup_synced_len: None,
            lookup_tail_len: 0,
            lookup_acc: LookupAcceptance::new(),
            verify_budget: VerifyBudget::new(),
        })
    }

    /// Reset all rows, provenance, and SAM lookup heap while retaining allocated
    /// ring buffers.
    pub fn reset(&mut self) {
        self.cache.reset();
        if let Some(ref mut window) = self.window {
            window.restart(0);
        }
        self.lookup = LookupIndex::new();
        self.stripped_lookup = LookupIndex::new();
        self.stripped_synced_history_len = 0;
        self.lookup_cache_salt = None;
        self.lookup_synced_len = None;
        self.lookup_tail_len = 0;
    }

    /// Drop the suffix-automaton indexes when parking a turn context so parked
    /// sessions never hoard SAM heap, while preserving calibrated `lookup_acc`
    /// and `verify_budget` across turns.
    pub fn reset_lookup_for_turn(&mut self) {
        self.lookup = LookupIndex::new();
        self.stripped_lookup = LookupIndex::new();
        self.stripped_synced_history_len = 0;
        self.lookup_cache_salt = None;
        self.lookup_synced_len = None;
        self.lookup_tail_len = 0;
    }

    /// Invalidate O(1) SAM sync skip metadata (e.g. on 1D fallback, error, or reset).
    pub fn invalidate_lookup_sync(&mut self) {
        self.lookup_synced_len = None;
        self.lookup_tail_len = 0;
    }

    /// Append tokens to `stripped_lookup`, keeping retained tokens bounded by
    /// [`STRIPPED_LOOKUP_MAX_TOKENS`] (65,536).
    pub(crate) fn append_stripped_capped(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() >= STRIPPED_LOOKUP_MAX_TOKENS {
            self.stripped_lookup = LookupIndex::new();
            self.stripped_lookup
                .append(&tokens[tokens.len() - STRIPPED_LOOKUP_MAX_TOKENS..]);
            return;
        }
        let headroom = if tokens.len() >= STRIPPED_LOOKUP_MIN_DELTA {
            0
        } else {
            4096
        };
        if self.stripped_lookup.len().saturating_add(tokens.len())
            > STRIPPED_LOOKUP_MAX_TOKENS.saturating_add(headroom)
        {
            let keep_old = STRIPPED_LOOKUP_MAX_TOKENS.saturating_sub(tokens.len());
            let old_tokens = self.stripped_lookup.tokens();
            let old_start = old_tokens.len().saturating_sub(keep_old);
            let mut tail = Vec::with_capacity((old_tokens.len() - old_start) + tokens.len());
            tail.extend_from_slice(&old_tokens[old_start..]);
            tail.extend_from_slice(tokens);
            self.stripped_lookup = LookupIndex::new();
            self.stripped_lookup.append(&tail);
        } else {
            self.stripped_lookup.append(tokens);
        }
    }

    /// Incrementally maintain the line-number-stripped secondary SAM over
    /// prompt/tool-result jumps (`delta >= 64` tokens). O(1) no-op on normal
    /// decode cycles once `stripped_synced_history_len == history.len()`.
    pub fn sync_stripped_lookup(&mut self, history: &[u32], tokenizer: Option<&Qwen3Tokenizer>) {
        if history.len() < self.stripped_synced_history_len {
            self.stripped_lookup = LookupIndex::new();
            self.stripped_synced_history_len = 0;
        }
        if history.len() == self.stripped_synced_history_len {
            return;
        }
        let start = self.stripped_synced_history_len;
        let delta = history.len() - start;
        self.stripped_synced_history_len = history.len();

        if delta >= STRIPPED_LOOKUP_MIN_DELTA {
            let new_slice = &history[start..];
            let decode_slice = if new_slice.len() > STRIPPED_LOOKUP_MAX_TOKENS {
                &new_slice[new_slice.len() - STRIPPED_LOOKUP_MAX_TOKENS..]
            } else {
                new_slice
            };
            if let Some(tok) = tokenizer
                && let Ok(text) = tok.decode_sync(decode_slice, true)
                && let Some(stripped) = strip_numbered_tool_lines(&text)
                && let Ok(encoded) = tok.encode_ordinary_sync(&stripped)
                && !encoded.is_empty()
            {
                if !self.stripped_lookup.is_empty() {
                    self.append_stripped_capped(&[STRIPPED_LOOKUP_SENTINEL]);
                }
                self.append_stripped_capped(&encoded);
            }
            if !self.stripped_lookup.is_empty()
                && let Some(&anchor) = history.last()
            {
                self.append_stripped_capped(&[STRIPPED_LOOKUP_SENTINEL, anchor]);
            }
        } else if !self.stripped_lookup.is_empty() {
            self.append_stripped_capped(&history[start..]);
        }
    }

    /// Synchronize the suffix-automaton index with full request token history.
    pub fn sync_lookup_history(&mut self, history: &[u32]) {
        let diverged = self.lookup.total_len() > 0 && !self.lookup.matches_prefix(history);
        if diverged {
            self.stripped_lookup = LookupIndex::new();
            self.stripped_synced_history_len = 0;
        }
        self.lookup.sync_history(history);
    }

    /// Synchronize both primary `lookup` and secondary `stripped_lookup` for
    /// `(history, seq_salt)` and record clean sync metadata.
    pub fn sync_lookup_history_with_stripped(
        &mut self,
        history: &[u32],
        seq_salt: u64,
        tokenizer: Option<&Qwen3Tokenizer>,
    ) {
        let salt_changed = self.lookup_cache_salt.is_some_and(|s| s != seq_salt);
        let diverged =
            salt_changed || (self.lookup.total_len() > 0 && !self.lookup.matches_prefix(history));
        if diverged {
            self.stripped_lookup = LookupIndex::new();
            self.stripped_synced_history_len = 0;
            if salt_changed {
                self.lookup = LookupIndex::new();
            }
        }
        self.lookup.sync_history(history);
        self.lookup_cache_salt = Some(seq_salt);
        self.lookup_synced_len = Some(self.lookup.total_len());
        self.lookup_tail_len = 1;
        self.sync_stripped_lookup(history, tokenizer);
    }

    /// Feed newly committed tokens into the suffix-automaton lookup index
    /// (and secondary `stripped_lookup` when active).
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if !tokens.is_empty() {
            self.lookup.append(tokens);
            if !self.stripped_lookup.is_empty() {
                self.append_stripped_capped(tokens);
            }
            if self.stripped_synced_history_len > 0 {
                self.stripped_synced_history_len = self
                    .stripped_synced_history_len
                    .saturating_add(tokens.len());
            }
        }
    }

    /// Snapshot suffix-automaton prompt-lookup proposals for one verify-tree cycle,
    /// querying both `lookup` and `stripped_lookup` (when non-empty) and picking
    /// the strictly higher `match_len` (tie-breaking to primary `lookup`).
    pub fn prepare_lookup(&self, lookup_enabled: bool, max_depth: usize) -> TreeLookupQuery {
        let primary = prepare_tree_lookup(&self.lookup, lookup_enabled, max_depth);
        if lookup_enabled && !self.stripped_lookup.is_empty() {
            let mut secondary = prepare_tree_lookup(&self.stripped_lookup, true, max_depth);
            if let Some(pos) = secondary
                .proposals
                .iter()
                .position(|&t| t == STRIPPED_LOOKUP_SENTINEL)
            {
                secondary.proposals.truncate(pos);
                secondary.lookup_len = if secondary.match_len >= LookupIndex::MIN_MATCH {
                    secondary.proposals.len().min(MAX_LOOKUP_CHAIN)
                } else {
                    0
                };
            }
            if secondary.match_len > primary.match_len && secondary.lookup_len > 0 {
                return secondary;
            }
        }
        primary
    }

    /// Propose a 1D SAM continuation chain of up to `max_len` tokens across
    /// `lookup` and `stripped_lookup`, picking the strictly higher `match_len`
    /// (tie-breaking to primary `lookup` and truncating at sentinel boundaries).
    pub fn propose_best_lookup_chain(&self, max_len: usize) -> (usize, Vec<u32>) {
        let primary = self.lookup.propose_chain(max_len);
        if !self.stripped_lookup.is_empty() {
            let (sec_ml, mut sec_props) = self.stripped_lookup.propose_chain(max_len);
            if let Some(pos) = sec_props
                .iter()
                .position(|&t| t == STRIPPED_LOOKUP_SENTINEL)
            {
                sec_props.truncate(pos);
            }
            if sec_ml > primary.0 && !sec_props.is_empty() {
                return (sec_ml, sec_props);
            }
        }
        primary
    }

    pub fn committed_len(&self) -> i32 {
        self.cache.logical_len()
    }

    /// Token provenance history matching `[0..committed_len())`.
    pub fn lineage(&self) -> &[u32] {
        self.cache.token_history()
    }

    /// Advance logical length and token lineage without projecting K/V (used
    /// for prefill rows older than the sliding draft window).
    pub fn record_only(&mut self, token_ids: &[u32]) -> Result<()> {
        self.cache.record_only(token_ids)?;
        if let Some(ref mut window) = self.window {
            let next_pos = u32::try_from(self.cache.logical_len())
                .map_err(|_| Error::from_reason("Muse-Glimmer DFlash2 logical_len exceeds u32"))?;
            window.restart(next_pos);
        }
        Ok(())
    }

    /// Lazily initialize the live 4-bit [`DraftContextWindow`] at the current
    /// committed position if not already present.
    pub fn ensure_window(&mut self, config: &DFlash2Config) -> Result<&mut DraftContextWindow> {
        if self.window.is_none() {
            let mut win = config.context_window()?;
            let pos = u32::try_from(self.cache.logical_len())
                .map_err(|_| Error::from_reason("Muse-Glimmer DFlash2 logical_len exceeds u32"))?;
            win.restart(pos);
            self.window = Some(win);
        }
        self.window
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer DFlash2 context window missing"))
    }

    /// Store `[1, n, hidden]` or `[n, hidden]` fused context rows into the
    /// optional live [`DraftContextWindow`], restarting at `first_row` if the
    /// window lagged behind skipped prefill rows.
    pub fn record_window_rows(
        &mut self,
        config: &DFlash2Config,
        first_row: u32,
        fused: &MxArray,
    ) -> Result<()> {
        let win = self.ensure_window(config)?;
        if win.end() != first_row {
            win.restart(first_row);
        }
        win.store_rows(fused, first_row)
    }

    /// Detach a zero-sync device-side snapshot of the live [`DraftContextWindow`].
    pub fn detach_window_snapshot(&mut self) -> Result<Option<DraftContextWindow>> {
        self.window
            .as_mut()
            .map(DraftContextWindow::detach_snapshot)
            .transpose()
    }

    /// Capture an evaluated deep-copy snapshot of the live [`DraftContextWindow`].
    pub fn snapshot_window(&self) -> Result<Option<DraftContextWindow>> {
        self.window
            .as_ref()
            .map(DraftContextWindow::snapshot)
            .transpose()
    }

    /// Total resident device + host bytes held by this context (sliding draft
    /// KV ring + host token lineage + optional 4-bit context window + SAM heap).
    pub fn resident_bytes(&self) -> u64 {
        self.cache
            .buffer_bytes()
            .saturating_add(self.cache.host_bytes())
            .saturating_add(self.window.as_ref().map_or(0, DraftContextWindow::nbytes))
            .saturating_add(self.lookup.heap_bytes())
            .saturating_add(self.stripped_lookup.heap_bytes())
    }

    pub fn buffer_bytes(&self) -> u64 {
        self.resident_bytes()
    }

    /// MLX GPU buffer bytes held by the sliding draft KV ring and optional window.
    pub fn mlx_buffer_bytes(&self) -> u64 {
        self.cache
            .buffer_bytes()
            .saturating_add(self.window.as_ref().map_or(0, DraftContextWindow::nbytes))
    }

    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.cache.collect_arrays(out);
        if let Some(ref window) = self.window {
            window.collect_arrays(out);
        }
    }

    pub fn eval_state(&self) -> Result<()> {
        let mut arrays = Vec::new();
        self.collect_arrays(&mut arrays);
        if arrays.is_empty() {
            Ok(())
        } else {
            MxArray::eval_arrays(&arrays)
        }
    }

    pub fn snapshot_for_append_lazy(&self, append_rows: usize) -> Result<DFlash2AppendRollback> {
        self.cache.snapshot_for_append_lazy(append_rows)
    }

    pub fn restore_append_rollback(&mut self, rollback: DFlash2AppendRollback) -> Result<()> {
        self.cache.restore_append_rollback(rollback)
    }

    /// Convert Muse-Glimmer target taps (`[1, T, H]` or `[T, H]`) into `[1, keep, H]`
    /// BF16, fuse via `draft.fuse_context`, append to the sliding DFlash2 KV ring,
    /// and mirror into the optional live [`DraftContextWindow`].
    ///
    /// Returns the `[1, keep, H]` fused context tensor for external checkpointing
    /// without running a second `fc` + `hidden_norm` pass.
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
                "Muse-Glimmer DFlash2 append_taps expected {expected} taps, got {}",
                taps.len()
            )));
        }
        let total_rows = tap_row_count(&taps[0])?;
        if keep > total_rows {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash2 append_taps keep={keep} exceeds tap rows {total_rows}"
            )));
        }
        let base = self.cache.logical_len();
        let hidden = draft.config.hidden_size;

        // Slice target taps to the `keep` accepted rows BEFORE `fc` + 5-layer draft
        // K/V projection (`k_norm`, RoPE, and ring store) so compact verify waves
        // and trees (`tree-8`, `keep < 8`) never over-project rejected suffix rows.
        let mut taps_3d = Vec::with_capacity(taps.len());
        for tap in taps {
            taps_3d.push(slice_tap_2d_bf16(tap, keep, hidden)?.expand_dims(0)?);
        }
        let fused_kept = draft.fuse_context(&taps_3d)?;
        draft.append_context_batched_store(&mut self.cache, &fused_kept, base, token_ids)?;

        if let Some(ref mut win) = self.window {
            let first_row = u32::try_from(base)
                .map_err(|_| Error::from_reason("Muse-Glimmer DFlash2 negative base position"))?;
            if win.end() != first_row {
                win.restart(first_row);
            }
            win.store_rows(&fused_kept, first_row)?;
        }

        Ok(Some(fused_kept))
    }

    /// Batched counterpart to [`Self::append_taps`] across `N` lanes: stacks all
    /// healthy `keep > 0` lanes' kept tap rows into `[1, sum(keep_i), H]`, runs
    /// ONE `draft.fuse_context` and ONE batched K/V projection via
    /// [`DFlash2ContextCache::append_batched`], and isolates per-lane errors so
    /// one malformed lane never aborts healthy peers.
    pub fn append_taps_batched(
        draft: &DFlash2Model,
        items: &mut [(&mut MuseDflash2Context, &[MxArray], &[u32])],
    ) -> Vec<Result<Option<MxArray>>> {
        let mut results: Vec<Option<Result<Option<MxArray>>>> =
            (0..items.len()).map(|_| None).collect();
        let expected = draft.config.target_layers.len();
        let hidden_size = draft.config.hidden_size;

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
                        "Muse-Glimmer DFlash2 append_taps_batched: empty target_layers",
                    ));
                }
                if taps.len() != expected {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer DFlash2 append_taps_batched expected {expected} taps, got {}",
                        taps.len()
                    )));
                }
                for tap in *taps {
                    let rows = tap_row_count(tap)?;
                    if keep > rows {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer DFlash2 append_taps_batched keep={keep} exceeds tap rows {rows}"
                        )));
                    }
                    let cols = tap.shape_at(tap.ndim()? - 1)? as usize;
                    if cols != hidden_size {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer DFlash2 append_taps_batched tap hidden {cols} != {hidden_size}"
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
                            "Muse-Glimmer DFlash2 append_taps_batched missing slot",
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

        let mut prepared_lanes: Vec<(usize, Vec<MxArray>)> =
            Vec::with_capacity(valid_indices.len());
        for &idx in &valid_indices {
            let (_, taps, token_ids) = &items[idx];
            let keep = token_ids.len();
            let lane_slices = (|| -> Result<Vec<MxArray>> {
                let mut slices = Vec::with_capacity(expected);
                for tap in *taps {
                    slices.push(slice_tap_2d_bf16(tap, keep, hidden_size)?);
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

        let store_window_for_lane =
            |ctx: &mut MuseDflash2Context, base: i32, fused_i: &MxArray| -> Result<()> {
                if let Some(ref mut win) = ctx.window {
                    let first_row = u32::try_from(base).map_err(|_| {
                        Error::from_reason("Muse-Glimmer DFlash2 negative base position")
                    })?;
                    if win.end() != first_row {
                        win.restart(first_row);
                    }
                    win.store_rows(fused_i, first_row)?;
                }
                Ok(())
            };

        match batch_res {
            Ok(()) => {
                let mut off = 0i64;
                for ((&(idx, _), &before_len), &keep) in
                    prepared_lanes.iter().zip(&before_lens).zip(&active_keeps)
                {
                    let keep_i64 = keep as i64;
                    let lane_res = (|| -> Result<Option<MxArray>> {
                        let fused_i = fused_all.slice_axis(1, off, off + keep_i64)?;
                        store_window_for_lane(items[idx].0, before_len, &fused_i)?;
                        Ok(Some(fused_i))
                    })();
                    results[idx] = Some(lane_res);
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
                        let lane_res = (|| -> Result<Option<MxArray>> {
                            let fused_i = fused_all.slice_axis(1, off, off + keep_i64)?;
                            store_window_for_lane(ctx, before_len, &fused_i)?;
                            Ok(Some(fused_i))
                        })();
                        results[idx] = Some(lane_res);
                    } else if DFlash2Model::context_window_ends(&ctx.cache) != *before_end
                        || (any_advanced && !seen_failed)
                    {
                        seen_failed = true;
                        results[idx] = Some(Err(Error::from_reason(batch_err.reason.clone())));
                    } else {
                        let lane_res = (|| -> Result<Option<MxArray>> {
                            let fused_i = fused_all.slice_axis(1, off, off + keep_i64)?;
                            draft.append_context_batched_store(
                                &mut ctx.cache,
                                &fused_i,
                                before_len,
                                token_ids,
                            )?;
                            store_window_for_lane(ctx, before_len, &fused_i)?;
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

    /// Tree-verify counterpart to [`Self::append_taps`]: reuses contiguous
    /// prefix slicing when `is_contiguous_prefix` (and `accepted_rows == 0..keep`),
    /// otherwise gathers `accepted_rows` via `take(axis=0)` before fusing via
    /// `draft.fuse_context`, appending to the sliding draft KV ring, and
    /// mirroring into `self.window` when live.
    pub fn append_taps_path(
        &mut self,
        draft: &DFlash2Model,
        taps: &[MxArray],
        accepted_rows: &[usize],
        accepted_tokens: &[u32],
        is_contiguous_prefix: bool,
    ) -> Result<Option<MxArray>> {
        if accepted_rows.len() != accepted_tokens.len() {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash2 append_taps_path row count {} != token count {}",
                accepted_rows.len(),
                accepted_tokens.len()
            )));
        }
        if accepted_rows.is_empty() {
            return Ok(None);
        }
        let contiguous = is_contiguous_prefix
            && accepted_rows
                .iter()
                .enumerate()
                .all(|(idx, &row)| row == idx);
        let hidden = draft.config.hidden_size;
        if contiguous {
            let needs_norm = taps
                .first()
                .and_then(|t| t.ndim().ok().zip(t.shape_at(0).ok()))
                .is_some_and(|(ndim, d0)| ndim == 3 && d0 != 1);
            if !needs_norm {
                return self.append_taps(draft, taps, accepted_tokens);
            }
            let norm_taps: Vec<MxArray> = taps
                .iter()
                .map(|t| tap_as_2d(t, hidden).map(|(a, _)| a))
                .collect::<Result<_>>()?;
            return self.append_taps(draft, &norm_taps, accepted_tokens);
        }
        let expected = draft.config.target_layers.len();
        if taps.len() != expected {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash2 append_taps_path expected {expected} taps, got {}",
                taps.len()
            )));
        }
        let mut taps_2d = Vec::with_capacity(taps.len());
        let mut total_rows = None;
        for tap in taps {
            let (t2d, rows) = tap_as_2d(tap, hidden)?;
            if let Some(prev) = total_rows
                && prev != rows
            {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer DFlash2 append_taps_path mismatched tap rows {rows} != {prev}"
                )));
            }
            total_rows = Some(rows);
            taps_2d.push(t2d);
        }
        let total_rows = total_rows.unwrap_or(0);
        let indices: Vec<i32> = accepted_rows
            .iter()
            .map(|&row| {
                if row < total_rows {
                    Ok(row as i32)
                } else {
                    Err(Error::from_reason(format!(
                        "Muse-Glimmer DFlash2 append_taps_path node {row} >= tap rows {total_rows}"
                    )))
                }
            })
            .collect::<Result<_>>()?;
        let idx = MxArray::from_int32(&indices, &[indices.len() as i64])?;
        let mut taps_3d = Vec::with_capacity(taps_2d.len());
        for t2d in &taps_2d {
            let gathered = t2d.take(&idx, 0)?;
            let bf16 = if gathered.dtype()? == DType::BFloat16 {
                gathered
            } else {
                gathered.astype(DType::BFloat16)?
            };
            taps_3d.push(bf16.expand_dims(0)?);
        }
        let base = self.cache.logical_len();
        let fused = draft.fuse_context(&taps_3d)?;
        draft.append_context_batched_store(&mut self.cache, &fused, base, accepted_tokens)?;
        if let Some(ref mut win) = self.window {
            let first_row = u32::try_from(base)
                .map_err(|_| Error::from_reason("Muse-Glimmer DFlash2 negative base position"))?;
            if win.end() != first_row {
                win.restart(first_row);
            }
            win.store_rows(&fused, first_row)?;
        }
        Ok(Some(fused))
    }

    /// Draft unevaluated `(candidates [1, L, K] Int32, scores [L, K, K] Float32)`
    /// transition lattice arrays for verify-tree construction, unlocking Metal
    /// `CompiledDraft` lattice graph capture (`propose_tree_lattice_compiled`).
    pub fn propose_tree_lattice(
        &mut self,
        draft: &DFlash2Model,
        view: &MuseGlimmerTargetView<'_>,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        draft.propose_tree_lattice_arrays(
            view.embed_tokens,
            view.lm_head,
            &mut self.cache,
            anchor,
            max_len,
        )
    }

    /// Graph-only counterpart to [`Self::propose_tree_lattice`] for single-CB
    /// merged `DecodeAhead`: never runs hidden synchronous warmup evals during
    /// graph construction, keeping `pre_propose_handles` rollback sound until
    /// the caller's single merged `async_eval`.
    pub fn propose_tree_lattice_graph(
        &mut self,
        draft: &DFlash2Model,
        view: &MuseGlimmerTargetView<'_>,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        draft.propose_tree_lattice_arrays_graph_only(
            view.embed_tokens,
            view.lm_head,
            &mut self.cache,
            anchor,
            max_len,
        )
    }

    /// Draft a greedy chain of up to `max_len` tokens, keeping the draft block
    /// at full `draft.config.block_size` (`7`, 8 total rows) so `CompiledDraft`
    /// never retraces, then truncating if `max_len < block_size`.
    pub fn propose_greedy_chain(
        &mut self,
        draft: &DFlash2Model,
        view: &mut MuseGlimmerTargetView<'_>,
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
                    "Muse-Glimmer DFlash2 greedy proposal unexpectedly returned a sampled path",
                ));
            }
        };
        truncate_proposal(&mut proposal, cap)?;
        Ok(proposal)
    }

    /// Draft a temperature-sampled chain of up to `max_len` tokens with sparse
    /// top-16 proposal distributions.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_sampled_chain(
        &mut self,
        draft: &DFlash2Model,
        view: &mut MuseGlimmerTargetView<'_>,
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
                    "Muse-Glimmer DFlash2 sampled proposal unexpectedly returned a greedy device path",
                ));
            }
        };
        truncate_proposal(&mut proposal, cap)?;
        Ok(proposal)
    }

    /// Unified greedy/sampled proposal entry point honoring `ChatParams`
    /// penalties and sampling temperature.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block(
        &mut self,
        draft: &DFlash2Model,
        view: &mut MuseGlimmerTargetView<'_>,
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
        let device_path = params.repetition_penalty == 1.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        if is_greedy_temperature(temperature) {
            self.propose_greedy_chain(draft, view, anchor, max_len, device_path, with_confidence)
        } else {
            self.propose_sampled_chain(draft, view, anchor, max_len, temperature, device_path, rng)
        }
    }

    /// Batched multi-lane DFlash2 proposal over `2..=4` active lanes, keeping
    /// `<= 1` active lane on [`Self::propose_block`] so single-lane turns stay
    /// on their compiled solo graph.
    pub fn propose_blocks_batched(
        draft: &DFlash2Model,
        view: &mut MuseGlimmerTargetView<'_>,
        lanes: &mut [BatchedMuseDflash2Lane<'_>],
        rngs: &mut [&mut dyn rand::Rng],
    ) -> Vec<Result<DsparkProposal>> {
        if lanes.len() != rngs.len() {
            let reason = format!(
                "MuseDflash2Context::propose_blocks_batched: lanes ({}) != rngs ({})",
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
                                "Muse-Glimmer DFlash2 greedy proposal unexpectedly returned a sampled path",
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
                                "Muse-Glimmer DFlash2 sampled proposal unexpectedly returned a greedy device path",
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

#[cfg(test)]
mod discover_candidate_ranking_tests {
    use super::*;

    fn write_stub_dflash2_dir(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 64,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 16,
                "selector_top_k": 4,
                "target_layer_ids": [0]
            },
            "hidden_size": 128,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 4096,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_target_layers": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": 64
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    }

    #[test]
    fn discover_ranks_matching_quant_assistant_first() {
        let root =
            std::env::temp_dir().join(format!("muse_dflash2_rank_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let target = root.join("Muse-Glimmer-1.5-30B-NVFP4");
        let int4_asst = root.join("Muse-Glimmer-1.5-30B-INT4-assistant");
        let plain_asst = root.join("Muse-Glimmer-1.5-30B-assistant");
        let nvfp4_asst = root.join("Muse-Glimmer-1.5-30B-NVFP4-assistant");
        fs::create_dir_all(&target).unwrap();
        write_stub_dflash2_dir(&int4_asst);
        write_stub_dflash2_dir(&plain_asst);
        write_stub_dflash2_dir(&nvfp4_asst);

        let shape = DFlash2TargetShape {
            hidden_size: 128,
            vocab_size: 1024,
            valid_vocab_size: 1024,
            num_layers: 2,
            final_logit_softcapping: None,
            reads_layer_inputs: false,
        };
        let found = discover_muse_dflash2_candidates(&target, &target, shape);
        assert_eq!(
            found.len(),
            3,
            "expected 3 valid sibling drafts, got {found:?}"
        );
        assert_eq!(
            found[0], nvfp4_asst,
            "exact NVFP4 assistant must rank first"
        );
        assert_eq!(
            found[1], plain_asst,
            "generic assistant must rank ahead of mismatched INT4"
        );
        assert_eq!(
            found[2], int4_asst,
            "mismatched INT4 assistant must rank last"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn strip_numbered_tool_lines_handles_separators_indentation_and_thresholds() {
        // Fewer than 3 numbered lines must not trigger.
        assert_eq!(
            strip_numbered_tool_lines("1: fn a() {}\n2: fn b() {}\n"),
            None
        );

        // `: ` separator preserves code indentation after the single space.
        let colon_block = "10: fn foo() {\n11:     let x = 1;\n12:     let y = 2;\n13: }\n";
        assert_eq!(
            strip_numbered_tool_lines(colon_block).as_deref(),
            Some("fn foo() {\n    let x = 1;\n    let y = 2;\n}\n")
        );

        // `\t` and `| ` separators with leading padding spaces.
        let tab_block = "  1\t    alpha()\n  2\t        beta()\n  3\t    gamma()\n";
        assert_eq!(
            strip_numbered_tool_lines(tab_block).as_deref(),
            Some("    alpha()\n        beta()\n    gamma()\n")
        );
        let pipe_block = "  100|   if ok {\n  101|     run();\n  102|   }\n";
        assert_eq!(
            strip_numbered_tool_lines(pipe_block).as_deref(),
            Some("  if ok {\n    run();\n  }\n")
        );

        // Mixed prompt (< 40% numbered) extracts ONLY contiguous runs >= 3.
        let mut mixed = String::new();
        for i in 0..10 {
            mixed.push_str(&format!("prose line {i}\n"));
        }
        mixed.push_str("1:     a();\n2:     b();\n3:     c();\n");
        mixed.push_str("trailing prose\n");
        assert_eq!(
            strip_numbered_tool_lines(&mixed).as_deref(),
            Some("    a();\n    b();\n    c();\n")
        );
    }

    #[test]
    fn stripped_lookup_beats_primary_only_on_strictly_longer_match_and_stops_at_sentinel() {
        let root = std::env::temp_dir().join(format!(
            "muse_dflash2_stripped_lookup_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        write_stub_dflash2_dir(&root);
        let cfg = read_dflash2_config(&root).unwrap();
        let mut ctx = MuseDflash2Context::new(&cfg);
        let _ = fs::remove_dir_all(&root);

        // Primary matches length 3 ([10, 11, 12] -> [99]).
        ctx.lookup.append(&[10, 11, 12, 99, 1, 2, 10, 11, 12]);
        // Secondary matches length 5 ([8, 9, 10, 11, 12] -> [20, 21, SENTINEL, 22]).
        ctx.append_stripped_capped(&[
            8,
            9,
            10,
            11,
            12,
            20,
            21,
            STRIPPED_LOOKUP_SENTINEL,
            22,
            STRIPPED_LOOKUP_SENTINEL,
            8,
            9,
            10,
            11,
            12,
        ]);
        let q = ctx.prepare_lookup(true, 15);
        assert_eq!(q.match_len, 5);
        assert_eq!(q.proposals, vec![20, 21]);
        assert_eq!(q.lookup_len, 2);

        let (ml, chain) = ctx.propose_best_lookup_chain(15);
        assert_eq!(ml, 5);
        assert_eq!(chain, vec![20, 21]);

        // Tie-break goes to primary lookup.
        ctx.lookup.reset();
        ctx.lookup
            .append(&[8, 9, 10, 11, 12, 77, 78, 1, 2, 8, 9, 10, 11, 12]);
        let q_tie = ctx.prepare_lookup(true, 15);
        assert_eq!(q_tie.match_len, 5);
        assert_eq!(q_tie.proposals[..2], [77, 78]);
    }
}
