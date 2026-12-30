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

/// Classifies a single path component for Hy4 flash version identity, matching
/// `packages/lm/src/draft-companion.ts`:
/// - `Some(false)` when it explicitly names a non-4.0 Hy4 flash version
///   (e.g. `Hy4.1-flash-...`, `hy4_1_flash`),
/// - `Some(true)` when it explicitly names a Hy4.0 flash target
///   (e.g. `hy4-flash`, `hy4.0-flash`, `hy4_0-flash`, `hy_v4_flash`,
///   `hyv4-flash`, `hy4flash`),
/// - `None` when it does not name any Hy4 flash version (e.g. `model.gguf`).
fn classify_hy4_flash_target_name(name: &str) -> Option<bool> {
    let bytes = name.as_bytes();
    let is_sep = |b: u8| matches!(b, b'-' | b'_' | b'.');
    let mut matched_40 = false;
    for i in 0..bytes.len() {
        if i > 0 && !is_sep(bytes[i - 1]) {
            continue;
        }
        let Some(hy) = bytes.get(i..i + 2) else {
            break;
        };
        if !hy.eq_ignore_ascii_case(b"hy") {
            continue;
        }
        let mut p = i + 2;
        if bytes.get(p) == Some(&b'_')
            && bytes
                .get(p + 1)
                .is_some_and(|b| b.eq_ignore_ascii_case(&b'v'))
        {
            p += 2;
        } else if bytes.get(p).is_some_and(|b| b.eq_ignore_ascii_case(&b'v')) {
            p += 1;
        }
        if bytes.get(p) != Some(&b'4') {
            continue;
        }
        p += 1;
        let mut has_nonzero_minor = false;
        if matches!(bytes.get(p), Some(b'.' | b'_'))
            && bytes.get(p + 1).is_some_and(u8::is_ascii_digit)
        {
            let minor_start = p + 1;
            p += 2;
            while bytes.get(p).is_some_and(u8::is_ascii_digit) {
                p += 1;
            }
            has_nonzero_minor = bytes[minor_start..p].iter().any(|&b| b != b'0');
        }
        if bytes.get(p).is_some_and(|&b| is_sep(b)) {
            p += 1;
        }
        let Some(flash) = bytes.get(p..p + 5) else {
            continue;
        };
        if !flash.eq_ignore_ascii_case(b"flash") {
            continue;
        }
        p += 5;
        if p == bytes.len() || is_sep(bytes[p]) {
            if has_nonzero_minor {
                return Some(false);
            }
            matched_40 = true;
        }
    }
    matched_40.then_some(true)
}

/// Matches `/(?:^|[-_.])hy(?:_?v)?4(?:[._]0+)?[-_.]?flash(?:[-_.]|$)/i` (Hy4.0
/// targets such as `hy4-flash`, `hy4.0-flash`, `hy4_0-flash`, `hy_v4_flash`,
/// `hyv4-flash`, excluding `hy4.1-flash`), matching
/// `packages/lm/src/draft-companion.ts`.
#[cfg(test)]
fn matches_hy40_target_name(name: &str) -> bool {
    classify_hy4_flash_target_name(name) == Some(true)
}

/// Whether `model_path` (or its containing/canonical model directory) names a
/// Hy4.0 target eligible for automatic sibling `hy4-flash-dfly2-b6/` discovery.
///
/// When `model_path` is a checkpoint file whose own filename explicitly names a
/// Hy4 flash version (e.g. `Hy4.1-flash-SPARK-4Bit-Fast.gguf` inside a legacy
/// `hy4-flash-gguf/` directory), the filename verdict takes precedence and does
/// not fall back to the parent directory name.
fn is_hy40_sibling_target(
    model_path: &Path,
    canonical_model_path: Option<&Path>,
    model_dir: &Path,
    canonical_model_dir: Option<&Path>,
) -> bool {
    let classify_path = |p: &Path| {
        p.file_name()
            .and_then(|s| s.to_str())
            .and_then(classify_hy4_flash_target_name)
    };
    let resolve = |paths: &[Option<&Path>]| -> Option<bool> {
        let mut saw_true = false;
        for p in paths.iter().flatten() {
            match classify_path(p) {
                Some(false) => return Some(false),
                Some(true) => saw_true = true,
                None => {}
            }
        }
        saw_true.then_some(true)
    };

    if model_path != model_dir
        && let Some(verdict) = resolve(&[Some(model_path), canonical_model_path])
    {
        return verdict;
    }
    resolve(&[Some(model_dir), canonical_model_dir]) == Some(true)
}

/// Ordered, deduplicated auto-discovery candidates for a Hy4-flash DFly2-B6 companion:
/// 1. Colocated `<model_dir>/draft/` and `<canonical_model_dir>/draft/`
/// 2. External host-supplied `auto_draft_model_path` (if present on disk)
/// 3. Case-insensitive sibling `<parent>/hy4-flash-dfly2-b6/` and
///    `<canonical_parent>/hy4-flash-dfly2-b6/` (handles symlinked GGUF dirs such as
///    `~/.mlx-node/models/hy4-flash-gguf -> /Users/brooklyn/models/hy4-flash-gguf`
///    beside `/Users/brooklyn/models/hy4-flash-dfly2-b6`), only when `model_path`
///    matches a Hy4.0 target (not Hy4.1).
pub fn discover_hy4_dfly2_candidates(
    model_path: &Path,
    auto_draft_model_path: Option<&str>,
) -> Vec<PathBuf> {
    let model_dir = model_dir_of(model_path);
    let canonical_model_path = std::fs::canonicalize(model_path).ok();
    let canonical_model_dir = canonical_model_path.as_deref().map(model_dir_of);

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
    //    `model_path` is a standalone GGUF directly inside a shared models root),
    //    guarded to Hy4.0 targets so Hy4.1 targets never pick up the legacy
    //    Hy4.0 sibling companion automatically.
    if !is_hy40_sibling_target(
        model_path,
        canonical_model_path.as_deref(),
        &model_dir,
        canonical_model_dir.as_deref(),
    ) {
        return out;
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_root(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mlx-hy4-dfly2-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fake_dfly2_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg_json = r#"{
            "architectures": ["HY4DFlyDraftModel"],
            "model_type": "hy4_angelspec_draft",
            "block_size": 6,
            "sample_from_anchor": false,
            "mask_token_id": 95,
            "vocab_size": 96,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "q_lora_rank": 32,
            "kv_lora_rank": 96,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32,
            "v_head_dim": 32,
            "gated_mla": true,
            "gating_type": "elementwise",
            "learnable_sink": true,
            "attn_post_proj_norm": true,
            "rope_theta": 1e7,
            "draft_mlp_type": "moe",
            "num_experts": 8,
            "num_experts_per_tok": 3,
            "moe_intermediate_size": 64,
            "routed_expert_hidden_size": 64,
            "num_shared_experts": 1,
            "route_norm": true,
            "router_scaling_factor": 3.998,
            "swiglu_limit": 10.0,
            "sandwich_norm": true,
            "target_kv_layers": [1, 3, 5],
            "target_index_layer": [1, 3, 5],
            "target_index_topk": 16,
            "mtp_fusion": "slot0",
            "enable_hidden_correction": true,
            "hidden_correction_intermediate_size": 32,
            "attentive_correction": true,
            "attentive_correction_source_layer": -1,
            "attentive_correction_block_keys": true,
            "attentive_correction_block_mode": "gated",
            "attentive_correction_block_kv_in": "hidden_embed",
            "causal_block": false
        }"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"{}").unwrap();
    }

    #[test]
    fn matches_hy40_target_name_excludes_hy41() {
        for ok in [
            "hy4-flash-gguf",
            "Hy4-flash-Q4_K_M-00001-of-00002.gguf",
            "Hy4.0-flash-Q4_K_M.gguf",
            "hy4_0-flash-gguf",
            "hy4_0_flash",
            "hy_v4.0-flash",
            "hy4.00-flash",
            "hy_v4_flash",
            "hyv4-flash",
            "hy4flash",
            "foo-hy4.flash.gguf",
            "HY_V4_FLASH-Q8_0.gguf",
        ] {
            assert!(matches_hy40_target_name(ok), "expected Hy4.0 match: {ok}");
        }
        for bad in [
            "hy4.1-flash-gguf-spark-4bit-fast",
            "Hy4.1-flash-SPARK-4Bit-Fast.gguf",
            "hy4_1_flash",
            "hy4.01-flash",
            "hy4.2-flash",
            "hy41-flash",
            "hy4-flash2",
            "myhy4-flash",
            "qwen4-flash",
        ] {
            assert!(
                !matches_hy40_target_name(bad),
                "expected Hy4.0 rejection: {bad}"
            );
        }
    }

    #[test]
    fn sibling_dfly2_discovery_skips_hy41_but_keeps_hy40_and_colocated_draft() {
        let root = temp_root("hy41-sibling-guard");
        let sibling = root.join(DFLY2_SIBLING_SLUG);
        write_fake_dfly2_dir(&sibling);
        assert!(is_hy4_dfly2_dir(&sibling));

        // 1. Hy4.1 GGUF beside legacy `hy4-flash-dfly2-b6/` returns NO sibling candidate.
        let hy41_dir = root.join("hy4.1-flash-gguf-spark-4bit-fast");
        std::fs::create_dir_all(&hy41_dir).unwrap();
        let hy41_gguf = hy41_dir.join("Hy4.1-flash-SPARK-4Bit-Fast.gguf");
        std::fs::write(&hy41_gguf, b"GGUF").unwrap();
        let hy41_cands = discover_hy4_dfly2_candidates(&hy41_gguf, None);
        assert!(
            hy41_cands.is_empty(),
            "Hy4.1 must not auto-discover legacy Hy4.0 sibling: {hy41_cands:?}"
        );

        // 2. Hy4.0 GGUF beside `hy4-flash-dfly2-b6/` DOES discover the sibling.
        let hy40_dir = root.join("hy4-flash-gguf");
        std::fs::create_dir_all(&hy40_dir).unwrap();
        let hy40_gguf = hy40_dir.join("Hy4-flash-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&hy40_gguf, b"GGUF").unwrap();
        let hy40_cands = discover_hy4_dfly2_candidates(&hy40_gguf, None);
        assert_eq!(hy40_cands.len(), 1);
        assert_eq!(
            std::fs::canonicalize(&hy40_cands[0]).unwrap(),
            std::fs::canonicalize(&sibling).unwrap()
        );

        // 2b. Explicit Hy4.0 / hy4_0 spellings ALSO pair with legacy `hy4-flash-dfly2-b6/`.
        let hy40_explicit_dir = root.join("hy4_0-flash-gguf");
        std::fs::create_dir_all(&hy40_explicit_dir).unwrap();
        let hy40_explicit_gguf = hy40_explicit_dir.join("Hy4.0-flash-Q4_K_M.gguf");
        std::fs::write(&hy40_explicit_gguf, b"GGUF").unwrap();
        for target in [hy40_explicit_dir.as_path(), hy40_explicit_gguf.as_path()] {
            let cands = discover_hy4_dfly2_candidates(target, None);
            assert_eq!(
                cands.len(),
                1,
                "expected Hy4.0 sibling for {}",
                target.display()
            );
            assert_eq!(
                std::fs::canonicalize(&cands[0]).unwrap(),
                std::fs::canonicalize(&sibling).unwrap()
            );
        }
        let hy40_standalone = root.join("Hy4.0-flash-Q4_K_M.gguf");
        std::fs::write(&hy40_standalone, b"GGUF").unwrap();
        let hy40_standalone_cands = discover_hy4_dfly2_candidates(&hy40_standalone, None);
        assert_eq!(hy40_standalone_cands.len(), 1);
        assert_eq!(
            std::fs::canonicalize(&hy40_standalone_cands[0]).unwrap(),
            std::fs::canonicalize(&sibling).unwrap()
        );

        // 3. Hy4.1 checkpoint placed inside a legacy `hy4-flash-gguf/` directory
        //    must honor the checkpoint filename and NOT pair with legacy `hy4-flash-dfly2-b6/`,
        //    while an unversioned `model.gguf` inside `hy4-flash-gguf/` still falls back to dir.
        let hy41_in_legacy_dir = hy40_dir.join("Hy4.1-flash-SPARK-4Bit-Fast.gguf");
        std::fs::write(&hy41_in_legacy_dir, b"GGUF").unwrap();
        let hy41_in_legacy_cands = discover_hy4_dfly2_candidates(&hy41_in_legacy_dir, None);
        assert!(
            hy41_in_legacy_cands.is_empty(),
            "Hy4.1 filename inside legacy hy4-flash-gguf/ must not pair with legacy sibling: {hy41_in_legacy_cands:?}"
        );

        let generic_in_legacy_dir = hy40_dir.join("model.gguf");
        std::fs::write(&generic_in_legacy_dir, b"GGUF").unwrap();
        let generic_cands = discover_hy4_dfly2_candidates(&generic_in_legacy_dir, None);
        assert_eq!(generic_cands.len(), 1);
        assert_eq!(
            std::fs::canonicalize(&generic_cands[0]).unwrap(),
            std::fs::canonicalize(&sibling).unwrap()
        );

        // 4. Colocated `<hy4.1-dir>/draft/` DOES still discover for Hy4.1.
        let hy41_colocated = hy41_dir.join("draft");
        write_fake_dfly2_dir(&hy41_colocated);
        let hy41_with_colocated = discover_hy4_dfly2_candidates(&hy41_gguf, None);
        assert_eq!(hy41_with_colocated.len(), 1);
        assert_eq!(
            std::fs::canonicalize(&hy41_with_colocated[0]).unwrap(),
            std::fs::canonicalize(&hy41_colocated).unwrap()
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
