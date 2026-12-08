//! Hy4-flash DFly2-B6 (`AngelSlim/Hy4-flash-DFly2-B6`, `HY4DFlyDraftModel` /
//! `hy4_angelspec_draft`) speculative draft model:
//!
//! - `config`: `config.json` parsing & target compatibility validation
//! - `weights`: streaming mixed-quant loader (Affine-4 g64 experts, SymQ8 g32
//!   safe projections, BF16 sensitive projections, F32 norms/router/sinks/biases)
//!   and header-only resident byte estimation
//! - `forward`: exact multi-lane batched draft proposal (`mtp_fusion` slot0,
//!   3-layer Gated MLA + LatentMoE backbone sharing target indexed KV,
//!   `model.norm`, and sequential `hidden_correction` + `AttentiveCorrection`)
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub mod config;
pub mod forward;
pub mod weights;

pub use config::Dfly2Config;
pub use forward::{
    Dfly2DraftModel, Dfly2LaneInput, Dfly2LaneProposal, Dfly2LaneSampling, TargetLayerKv,
};
pub use weights::{Dfly2Snapshot, Dfly2Weights, estimate_resident_bytes};

/// Canonical sibling directory name for the released Hy4-flash DFly2-B6 companion.
pub const DFLY2_SIBLING_SLUG: &str = "hy4-flash-dfly2-b6";

mod draft_request_vis {
    use std::path::PathBuf;

    /// Resolved load-time DFly2 request from `HyV4FlashLoadOptions`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum DraftRequest {
        /// DFly2 disabled (`draftModelPath` is `"none"` / `"off"` / `""`, or `autoLoadDraft == false`).
        /// Does not disable native `MLX_HY4_MTP`.
        Disabled,
        /// Explicit DFly2 checkpoint directory: fails hard on any load, validation, or memory-fit error.
        Explicit(PathBuf),
        /// Auto-discover colocated/external/sibling DFly2 with soft step-down to NativeMtp or AR.
        Auto {
            auto_draft_model_path: Option<String>,
        },
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use draft_request_vis::DraftRequest;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use draft_request_vis::DraftRequest;

impl DraftRequest {
    pub fn from_options(
        draft_model_path: Option<&str>,
        auto_draft_model_path: Option<String>,
        auto_load_draft: Option<bool>,
    ) -> Self {
        if let Some(raw) = draft_model_path {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return Self::Disabled;
            }
            return Self::Explicit(PathBuf::from(trimmed));
        }
        if auto_load_draft == Some(false) {
            return Self::Disabled;
        }
        Self::Auto {
            auto_draft_model_path,
        }
    }
}

/// Cheap structural check: `dir` contains `config.json` + `model.safetensors`
/// and parses as a valid [`Dfly2Config`].
pub fn is_hy4_dfly2_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("model.safetensors").is_file()
        && Dfly2Config::load(dir).is_ok()
}

fn normalize_candidate_key(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.components().collect())
}

fn model_dir_of(model_path: &Path) -> PathBuf {
    let is_gguf = model_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    if model_path.is_file() || is_gguf {
        model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        model_path.to_path_buf()
    }
}

/// Ordered, deduplicated auto-discovery candidates for a Hy4-flash DFly2-B6 companion:
/// 1. Colocated `<model_dir>/draft/` and `<canonical_model_dir>/draft/`
/// 2. External host-supplied `auto_draft_model_path` (if present on disk)
/// 3. Case-insensitive sibling `<parent>/hy4-flash-dfly2-b6/` and
///    `<canonical_parent>/hy4-flash-dfly2-b6/` (handles symlinked GGUF dirs such as
///    `~/.mlx-node/models/hy4-flash-gguf -> /Users/brooklyn/models/hy4-flash-gguf`
///    beside `/Users/brooklyn/models/hy4-flash-dfly2-b6`).
pub fn discover_hy4_dfly2_candidates(
    model_path: &Path,
    auto_draft_model_path: Option<&str>,
) -> Vec<PathBuf> {
    let model_dir = model_dir_of(model_path);
    let canonical_model_dir = std::fs::canonicalize(model_path)
        .ok()
        .map(|p| model_dir_of(&p));

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_unique = |cand: PathBuf| {
        if seen.insert(normalize_candidate_key(&cand)) {
            out.push(cand);
        }
    };

    // 1. Colocated `<model_dir>/draft/` and `<canonical_model_dir>/draft/`.
    let colocated = model_dir.join("draft");
    if is_hy4_dfly2_dir(&colocated) {
        push_unique(colocated);
    }
    if let Some(canon_dir) = &canonical_model_dir {
        let canon_colocated = canon_dir.join("draft");
        if is_hy4_dfly2_dir(&canon_colocated) {
            push_unique(canon_colocated);
        }
    }

    // 2. Host-supplied external companion candidate (`auto_draft_model_path`).
    if let Some(raw) = auto_draft_model_path {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let cand: PathBuf = Path::new(trimmed).components().collect();
            if cand.exists() || cand.symlink_metadata().is_ok() {
                push_unique(cand);
            }
        }
    }

    // 3. Case-insensitive sibling `hy4-flash-dfly2-b6/` under `<parent>` and
    //    `<canonical_parent>` (plus `model_dir` / `canonical_model_dir` when
    //    `model_path` is a standalone GGUF directly inside a shared models root).
    let mut sibling_roots = Vec::new();
    if let Some(parent) = model_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        sibling_roots.push(parent.to_path_buf());
    }
    if let Some(canon_parent) = canonical_model_dir
        .as_ref()
        .and_then(|d| d.parent())
        .filter(|p| !p.as_os_str().is_empty())
    {
        sibling_roots.push(canon_parent.to_path_buf());
    }
    let is_gguf_file = model_path.is_file()
        || model_path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    if is_gguf_file {
        sibling_roots.push(model_dir.clone());
        if let Some(canon_dir) = &canonical_model_dir {
            sibling_roots.push(canon_dir.clone());
        }
    }

    let mut visited_roots = HashSet::new();
    for root in sibling_roots {
        if !visited_roots.insert(normalize_candidate_key(&root)) {
            continue;
        }
        let Ok(rd) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut matches: Vec<(String, PathBuf)> = rd
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.eq_ignore_ascii_case(DFLY2_SIBLING_SLUG) {
                    let p = entry.path();
                    if is_hy4_dfly2_dir(&p) {
                        return Some((name, p));
                    }
                }
                None
            })
            .collect();
        matches.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, p) in matches {
            push_unique(p);
        }
    }

    out
}
