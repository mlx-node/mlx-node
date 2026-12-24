use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::*;

use crate::array::memory::{WeightsResident, materialize_weights, synchronize_and_clear_cache};
use crate::array::{DType, MxArray};
use crate::cache_limit;
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard};
use crate::disk_tier::{DiskTierOptions, TierHandle};
use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::governor::governor as memory_governor;
use crate::engine::governor::governor::start_under_growth_lock;
use crate::engine::memory_plan::live_memory;
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, KeyRule, RenameSpec, apply_rename_spec,
    load_checkpoint, params_weight_bytes, parse_generation_defaults, register_thread_memory_waker,
    spawn_loaded_model_thread,
};
use crate::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QlBuildSpec, QlTiling, build_fractional_q4_linear_tiled64,
    build_modelopt_nvfp4_linear, build_ql, ensure_dense_weight_floating,
    ensure_kquant_storage_resolves_kquant, ensure_row_major_kquant_layout, has_kquant_mode,
    is_fractional_q4_config, is_modelopt_nvfp4_config, load_fractional_q4_embedding,
    load_modelopt_nvfp4_embedding, load_quant_settings_from_disk, mode_to_str,
    normalize_per_layer_key,
};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::stream::WiredResidency;
use crate::tokenizer::Qwen3Tokenizer;
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf_import::{GgufPreload, PreloadInput};
use crate::utils::safetensors::{
    SafeTensorsFile, checkpoint_safetensors_files, load_safetensors_lazy,
};

use super::attention::MuseGlimmerAttention;
use super::config::MuseGlimmerConfig;
use super::decoder_layer::MuseGlimmerDecoderLayer;
use super::dflash::{DFlashAttention, DFlashLayer, DFlashModel};
use super::dflash2::{
    discover_muse_dflash2_candidates, is_dflash2_checkpoint_dir, load_muse_dflash2_from_dir,
    load_muse_dflash2_from_gguf, muse_dflash2_target_shape,
};
use super::kv_cache::build_governor_paged_pools;
use super::memory::{
    evaluate_muse_plan, muse_lane_ceiling, resolve_activations, resolve_decode_share,
    resolve_kv_format, resolve_max_context, resolve_max_memory, state_blob_bytes_with_draft,
};
use super::mlp::MuseGlimmerMlp;
use super::model::{
    MuseGlimmerContextLimits, MuseGlimmerInner, MuseGlimmerLoadOptions, MuseGlimmerModel,
    MusePagedRuntime, MuseSchedulerState,
};
use super::output_parser::ResponseTemplate;
use super::state_disk::{
    MUSE_DEFAULT_RAM_CAP_BYTES, MuseStateGeometry, compute_persistent_identity,
    open_muse_state_disk_with_lazy_identity,
};

/// Minimal warmup prefill slice rows for non-Metal (CUDA) loads.
const MUSE_CUDA_WARMUP_SLICE_ROWS: u32 = 64;

fn required<'a>(params: &'a HashMap<String, MxArray>, key: &str) -> Result<&'a MxArray> {
    params
        .get(key)
        .ok_or_else(|| Error::from_reason(format!("Muse-Glimmer checkpoint is missing '{key}'")))
}

pub(crate) fn quant_lookup_prefix(prefix: &str) -> String {
    normalize_per_layer_key(&crate::utils::normalize_override_key(prefix))
}

pub(crate) fn muse_projection_quant(
    prefix: &str,
    overrides: &HashMap<String, PerLayerQuant>,
    default: PerLayerQuant,
) -> PerLayerQuant {
    let scoped = quant_lookup_prefix(prefix);
    let bare = normalize_per_layer_key(prefix);
    overrides
        .get(&scoped)
        .or_else(|| overrides.get(&bare))
        .copied()
        .unwrap_or(default)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::collections::HashMap;
    use std::path::Path;

    use napi::bindgen_prelude::Result;

    use crate::array::MxArray;
    use crate::models::muse_glimmer::config::MuseGlimmerConfig;
    use crate::models::quant_dispatch::{PerLayerMode, PerLayerQuant};
    use crate::models::quantized_linear::LinearProj;
    use crate::utils::gguf_import::GgufPreload;

    pub fn quant_lookup_prefix(prefix: &str) -> String {
        super::quant_lookup_prefix(prefix)
    }

    pub fn muse_projection_quant(
        prefix: &str,
        overrides: &HashMap<String, PerLayerQuant>,
        default: PerLayerQuant,
    ) -> PerLayerQuant {
        super::muse_projection_quant(prefix, overrides, default)
    }

    pub fn canonicalize_target_weights(
        params: HashMap<String, MxArray>,
        norms_are_direct: bool,
    ) -> Result<HashMap<String, MxArray>> {
        super::canonicalize_target_weights(params, norms_are_direct)
    }

    pub fn load_lm_head(
        params: &HashMap<String, MxArray>,
        tie_word_embeddings: bool,
        default: PerLayerQuant,
        overrides: &HashMap<String, PerLayerQuant>,
    ) -> Result<Option<LinearProj>> {
        super::load_lm_head(
            params,
            tie_word_embeddings,
            default,
            overrides,
            false,
            false,
        )
    }

    pub fn load_target_weights(
        path: &Path,
        tie_word_embeddings: bool,
        preload: Option<&mut GgufPreload>,
    ) -> Result<HashMap<String, MxArray>> {
        super::load_target_weights(path, tie_word_embeddings, preload)
    }

    pub fn primary_safetensor_is_mlx(path: &Path) -> Result<bool> {
        super::primary_safetensor_is_mlx(path)
    }

    pub fn requires_row_exact_decode_projections(
        top_mode: Option<PerLayerMode>,
        overrides: &HashMap<String, PerLayerQuant>,
    ) -> bool {
        super::requires_row_exact_decode_projections(top_mode, overrides)
    }

    pub fn row_exact_decode_projections_from_env(raw: Option<&str>) -> bool {
        super::parse_row_exact_env(raw)
    }

    pub fn draft_params(
        path: &Path,
        preloaded: Option<HashMap<String, MxArray>>,
    ) -> Result<Option<HashMap<String, MxArray>>> {
        super::draft_params(path, preloaded)
    }

    pub async fn resolve_muse_checkpoint_source_in(
        path: &Path,
        cache_root: Option<&Path>,
        options: &crate::models::muse_glimmer::MuseGlimmerLoadOptions,
    ) -> Result<crate::engine::checkpoint_source::CheckpointSource> {
        super::resolve_muse_checkpoint_source_in(path, cache_root, options).await
    }

    pub fn load_dflash_is_some(
        config: &MuseGlimmerConfig,
        params: Option<HashMap<String, MxArray>>,
        default: PerLayerQuant,
        overrides: &HashMap<String, PerLayerQuant>,
    ) -> Result<bool> {
        super::load_dflash(config, params, default, overrides).map(|model| model.is_some())
    }
}

#[allow(dead_code)]
pub(super) fn build_projection(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
) -> Result<LinearProj> {
    build_projection_tiled(params, prefix, default, overrides, &mut Vec::new())
}

pub(super) fn build_projection_tiled(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    tiled: &mut Vec<String>,
) -> Result<LinearProj> {
    let plq = muse_projection_quant(prefix, overrides, default);
    let scales_key = format!("{prefix}.scales");
    if params.contains_key(&scales_key) {
        let quantized = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                tiling: QlTiling::TileCollect(tiled),
                ..QlBuildSpec::standard("muse_glimmer")
            },
        )?
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Muse-Glimmer projection '{prefix}' has quant sidecars but no complete quant group"
            ))
        })?;
        return Ok(LinearProj::Quantized(quantized));
    }

    let weight_key = format!("{prefix}.weight");
    let weight = required(params, &weight_key)?;
    ensure_dense_weight_floating(&weight_key, weight)?;
    let bias = params.get(&format!("{prefix}.bias"));
    Ok(LinearProj::Standard(Linear::from_weights(weight, bias)?))
}

/// Multi-format 1.5 + 1.0 projection loader:
/// - `fractional_q4` -> lossless gs=256->64 Tiled64 NAX (`build_fractional_q4_linear_tiled64`)
/// - `modelopt` NVFP4 -> direct `weight_scale` + `weight_scale_2` (`build_modelopt_nvfp4_linear`)
/// - MLX quant / GGUF K-quant / BF16 -> `build_projection_tiled`
///
/// Plus symmetric Q8 compaction / F32 sidecar promotion for fast LM head & GEMV paths.
#[allow(clippy::too_many_arguments)]
fn build_projection_for_format(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    tiled: &mut Vec<String>,
    is_fractional_q4: bool,
    is_modelopt_nvfp4: bool,
) -> Result<LinearProj> {
    let mut proj =
        if is_fractional_q4 && let Some(ql) = build_fractional_q4_linear_tiled64(params, prefix)? {
            LinearProj::Quantized(ql)
        } else if is_modelopt_nvfp4 && let Some(ql) = build_modelopt_nvfp4_linear(params, prefix)? {
            LinearProj::Quantized(ql)
        } else {
            build_projection_tiled(params, prefix, default, overrides, tiled)?
        };
    proj.try_compact_symmetric_q8_or_promote_f32(DType::BFloat16)?;
    Ok(proj)
}

#[allow(clippy::too_many_arguments)]
fn load_embedding(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    vocab: usize,
    hidden: usize,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    is_fractional_q4: bool,
    is_modelopt_nvfp4: bool,
) -> Result<Embedding> {
    let mut embedding = Embedding::new_uninitialized(vocab as u32, hidden as u32)?;
    if is_fractional_q4
        && load_fractional_q4_embedding(&mut embedding, params, prefix, DType::BFloat16)?
    {
        return Ok(embedding);
    }
    if is_modelopt_nvfp4
        && load_modelopt_nvfp4_embedding(&mut embedding, params, prefix, DType::BFloat16)?
    {
        return Ok(embedding);
    }
    let weight = required(params, &format!("{prefix}.weight"))?;
    if let Some(scales) = params.get(&format!("{prefix}.scales")) {
        let plq = muse_projection_quant(prefix, overrides, default);
        if matches!(plq.mode, PerLayerMode::Sym8 | PerLayerMode::Fp8E4m3) {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer embedding '{prefix}' does not support {:?}",
                plq.mode
            )));
        }
        ensure_kquant_storage_resolves_kquant(params, prefix, plq.mode, "muse_glimmer")?;
        ensure_row_major_kquant_layout(plq, prefix, "muse_glimmer")?;
        embedding.load_quantized_packed(
            weight,
            scales,
            params.get(&format!("{prefix}.biases")),
            plq.group_size,
            plq.bits,
            mode_to_str(plq.mode),
        )?;
    } else {
        ensure_dense_weight_floating(&format!("{prefix}.weight"), weight)?;
        embedding.load_weight(weight)?;
    }
    Ok(embedding)
}

fn load_lm_head(
    params: &HashMap<String, MxArray>,
    tie_word_embeddings: bool,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    is_fractional_q4: bool,
    is_modelopt_nvfp4: bool,
) -> Result<Option<LinearProj>> {
    if tie_word_embeddings {
        Ok(None)
    } else {
        let mut tiled = Vec::new();
        build_projection_for_format(
            params,
            "lm_head",
            default,
            overrides,
            &mut tiled,
            is_fractional_q4,
            is_modelopt_nvfp4,
        )
        .map(Some)
    }
}

pub(super) fn norm(params: &HashMap<String, MxArray>, key: &str, eps: f32) -> Result<RMSNorm> {
    RMSNorm::from_weight(required(params, key)?, Some(eps as f64))
}

/// The DFlash draft's raw weights: `preloaded` (the GGUF companion map,
/// empty without a companion) for a GGUF, else `draft.safetensors` in `path`.
fn draft_params(
    path: &Path,
    preloaded: Option<HashMap<String, MxArray>>,
) -> Result<Option<HashMap<String, MxArray>>> {
    match preloaded {
        Some(draft) => Ok((!draft.is_empty()).then_some(draft)),
        None => {
            let draft_path = path.join("draft.safetensors");
            if draft_path.is_file() {
                load_safetensors_lazy(&draft_path).map(Some)
            } else {
                Ok(None)
            }
        }
    }
}

fn load_dflash(
    config: &MuseGlimmerConfig,
    params: Option<HashMap<String, MxArray>>,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
) -> Result<Option<DFlashModel>> {
    use crate::models::quantized_linear::release_tiled_kquant_sources;

    let Some(mut params) = params else {
        return Ok(None);
    };
    let draft_config = config.dflash_config.clone().ok_or_else(|| {
        Error::from_reason(
            "Muse-Glimmer has a DFlash draft but config.json has no dflash_config; reconvert the companion GGUF with --draft",
        )
    })?;
    let eps = draft_config.rms_norm_eps;
    let mut tiled = Vec::<String>::new();
    let fc = build_projection_tiled(&params, "fc", default, overrides, &mut tiled)?;
    release_tiled_kquant_sources(&mut params, &mut tiled);
    let hidden_norm = norm(&params, "hidden_norm.weight", eps)?;
    let final_norm = norm(&params, "norm.weight", eps)?;
    let mut layers = Vec::with_capacity(draft_config.num_hidden_layers);
    for index in 0..draft_config.num_hidden_layers {
        let base = format!("layers.{index}");
        let attn = format!("{base}.self_attn");
        let mlp = format!("{base}.mlp");
        let mut proj = |prefix: String| -> Result<LinearProj> {
            build_projection_tiled(&params, &prefix, default, overrides, &mut tiled)
        };
        let attention = DFlashAttention::new(
            &draft_config,
            proj(format!("{attn}.q_proj"))?,
            proj(format!("{attn}.k_proj"))?,
            proj(format!("{attn}.v_proj"))?,
            proj(format!("{attn}.o_proj"))?,
            norm(&params, &format!("{attn}.q_norm.weight"), eps)?,
            norm(&params, &format!("{attn}.k_norm.weight"), eps)?,
        );
        let mlp = MuseGlimmerMlp::new(
            proj(format!("{mlp}.gate_proj"))?,
            proj(format!("{mlp}.up_proj"))?,
            proj(format!("{mlp}.down_proj"))?,
        );
        layers.push(DFlashLayer::new(
            attention,
            mlp,
            norm(&params, &format!("{base}.input_layernorm.weight"), eps)?,
            norm(
                &params,
                &format!("{base}.post_attention_layernorm.weight"),
                eps,
            )?,
        ));
        release_tiled_kquant_sources(&mut params, &mut tiled);
    }
    Ok(Some(DFlashModel::from_loaded(
        draft_config,
        fc,
        hidden_norm,
        layers,
        final_norm,
    )))
}

fn primary_safetensor_is_mlx(path: &Path) -> Result<bool> {
    let primary = checkpoint_safetensors_files(path)?
        .into_iter()
        .next()
        .ok_or_else(|| {
            Error::from_reason(format!(
                "No model SafeTensors file found in {}",
                path.display()
            ))
        })?;
    Ok(SafeTensorsFile::load(&primary)?
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("format"))
        .and_then(serde_json::Value::as_str)
        == Some("mlx"))
}

static MUSE_CANONICAL_SPEC: RenameSpec<'static> = RenameSpec {
    raw_rules: &[
        KeyRule::RenamePrefix {
            from: "language_model.model.lm_head.",
            to: "lm_head.",
        },
        KeyRule::RenamePrefix {
            from: "language_model.lm_head.",
            to: "lm_head.",
        },
        KeyRule::RenamePrefix {
            from: "language_model.model.",
            to: "model.language_model.",
        },
    ],
    strip_prefixes: &[],
    rules_require_strip: false,
    rules: &[],
    reject_duplicate_keys_as: Some("Muse-Glimmer"),
};

fn shift_centered_sandwich_norms(canonical: &mut HashMap<String, MxArray>) -> Result<()> {
    for (key, value) in canonical.iter_mut() {
        let is_centered_sandwich_norm = key
            .strip_prefix("model.language_model.layers.")
            .is_some_and(|rest| {
                [
                    ".input_layernorm.weight",
                    ".post_attention_layernorm.weight",
                    ".pre_feedforward_layernorm.weight",
                    ".post_feedforward_layernorm.weight",
                ]
                .iter()
                .any(|suffix| rest.ends_with(suffix))
            });
        if is_centered_sandwich_norm {
            *value = value.add_scalar(1.0)?;
        }
    }
    Ok(())
}

fn canonicalize_target_weights(
    params: HashMap<String, MxArray>,
    norms_are_direct: bool,
) -> Result<HashMap<String, MxArray>> {
    let mut canonical = apply_rename_spec(params, &MUSE_CANONICAL_SPEC)?;
    if !norms_are_direct {
        shift_centered_sandwich_norms(&mut canonical)?;
    }
    Ok(canonical)
}

fn load_target_weights(
    path: &Path,
    tie_word_embeddings: bool,
    preload: Option<&mut GgufPreload>,
) -> Result<HashMap<String, MxArray>> {
    let norms_are_direct = match preload {
        Some(_) => true,
        None => primary_safetensor_is_mlx(path)?,
    };
    let mut params =
        canonicalize_target_weights(load_checkpoint(path, false, preload)?, norms_are_direct)?;
    params.retain(|key, _| {
        key.starts_with("model.language_model.")
            || (!tie_word_embeddings && key.starts_with("lm_head."))
    });
    Ok(params)
}

/// Identifies quant modes eligible for optional row-exact singleton projection graphs.
/// Runtime defaults to `false` unless `MLX_MUSE_ROW_EXACT=1` is explicitly set.
#[allow(dead_code)]
fn requires_row_exact_decode_projections(
    top_mode: Option<PerLayerMode>,
    overrides: &HashMap<String, PerLayerQuant>,
) -> bool {
    has_kquant_mode(top_mode, overrides)
        || top_mode == Some(PerLayerMode::Affine)
        || overrides
            .values()
            .any(|quant| quant.mode == PerLayerMode::Affine)
}

fn parse_row_exact_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

fn row_exact_decode_projections_enabled() -> bool {
    let raw = std::env::var("MLX_MUSE_ROW_EXACT").ok();
    parse_row_exact_env(raw.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadedMuseDraftKind {
    None,
    Explicit,
    AutoDflash2,
    AutoLegacyDflash,
}

fn is_memory_or_fit_error(err: &Error) -> bool {
    let msg = err.reason.as_str();
    if msg.contains("allocated outside a claim's scope") {
        return false;
    }
    msg.contains("one lane's state and the KV runway need")
        || msg.contains("floors of the memory plan require")
        || (msg.contains("--max-context") && msg.contains("exceeds the"))
        || (msg.contains("paged_cache_memory_mb") && msg.contains("exceeds the"))
        || msg.contains("exceed memory governor limit")
        || msg.contains("macOS is short of memory")
        || msg.contains("the KV pool's runway")
        || msg.contains("engine memory budget exceeded")
        || msg.contains("host memory reserve protected")
        || msg.contains("Metal driver rejected allocation")
        || msg.contains("Metal returned a nil")
        || crate::engine::governor::is_gpu_out_of_memory(msg)
        || msg.to_ascii_lowercase().contains("out of memory")
}

fn normalize_candidate_key(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.components().collect())
}

fn build_auto_dflash2_candidates(
    source_dir: &Path,
    asset_dir: &Path,
    config: &MuseGlimmerConfig,
    auto_draft_path: Option<&str>,
) -> Vec<PathBuf> {
    let target_shape = muse_dflash2_target_shape(config);
    let discovered = discover_muse_dflash2_candidates(source_dir, asset_dir, target_shape);
    let mut colocated_keys = HashSet::new();
    for dir in [source_dir, asset_dir] {
        colocated_keys.insert(normalize_candidate_key(&dir.join("draft")));
        if let Ok(canon) = fs::canonicalize(dir) {
            colocated_keys.insert(normalize_candidate_key(&canon.join("draft")));
        }
    }
    let mut colocated = Vec::new();
    let mut siblings = Vec::new();
    for cand in discovered {
        if colocated_keys.contains(&normalize_candidate_key(&cand)) {
            colocated.push(cand);
        } else {
            siblings.push(cand);
        }
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_unique = |cand: PathBuf| {
        if seen.insert(normalize_candidate_key(&cand)) {
            out.push(cand);
        }
    };

    for cand in colocated {
        push_unique(cand);
    }
    if let Some(raw) = auto_draft_path {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let cand: PathBuf = Path::new(trimmed).components().collect();
            if cand.exists() || cand.symlink_metadata().is_ok() {
                push_unique(cand);
            }
        }
    }
    for cand in siblings {
        push_unique(cand);
    }
    out
}

fn dflash_json_is_dflash2(dflash_json: &serde_json::Value) -> bool {
    dflash_json.get("selector_rank").is_some()
        || dflash_json.get("selector_top_k").is_some()
        || dflash_json.get("conv_kernel_size").is_some()
        || dflash_json.get("conv_group_size").is_some()
}

/// Load & materialize an optional Muse-Glimmer DFlash2 or legacy DFlash drafter into `inner`.
#[allow(clippy::too_many_arguments)]
fn load_muse_draft_into(
    inner: &mut MuseGlimmerInner,
    source_dir: &Path,
    asset_dir: &Path,
    raw_config_json: &serde_json::Value,
    preloaded_draft: Option<HashMap<String, MxArray>>,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    explicit_draft_path: Option<&str>,
    auto_draft_path: Option<&str>,
    auto_load_draft: bool,
) -> Result<(LoadedMuseDraftKind, u64)> {
    // 1. Explicit `draft_model_path`: strict!
    if let Some(raw) = explicit_draft_path {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return Ok((LoadedMuseDraftKind::None, 0));
        }
        let explicit_path = Path::new(trimmed);
        if is_dflash2_checkpoint_dir(explicit_path) {
            let (draft, bytes) = match load_muse_dflash2_from_dir(explicit_path, &inner.config) {
                Ok(loaded) => loaded,
                Err(err) => {
                    synchronize_and_clear_cache();
                    return Err(err);
                }
            };
            synchronize_and_clear_cache();
            let verified_id = draft.context_fusion_fingerprint().ok();
            tracing::info!(
                "Muse-Glimmer DFlash2 loaded from {} (block_size={}, taps={:?}, weights={:.1} MiB)",
                explicit_path.display(),
                draft.config.block_size,
                draft.config.target_layers,
                draft.weight_bytes.max(bytes) as f64 / (1024.0 * 1024.0),
            );
            let total_bytes = draft.weight_bytes.max(bytes);
            inner.dflash2 = Some(draft);
            inner.dflash2_identity = verified_id;
            return Ok((LoadedMuseDraftKind::Explicit, total_bytes));
        }
        return Err(Error::from_reason(format!(
            "Muse-Glimmer load: draftModelPath '{}' is not a valid DFlash2 draft directory \
             (missing architectures=[\"DFlash2DraftModel\"] in config.json); pass 'none' or 'off' to disable drafts",
            explicit_path.display()
        )));
    }

    if !auto_load_draft {
        return Ok((LoadedMuseDraftKind::None, 0));
    }

    // 2. Auto: GGUF companion draft (check DFlash2 vs legacy 1.0 DFlash).
    if let Some(companion) = preloaded_draft
        && !companion.is_empty()
    {
        let companion_bytes = params_weight_bytes(&companion);
        if let Some(dflash_json) = raw_config_json.get("dflash_config")
            && (dflash_json_is_dflash2(dflash_json)
                || inner
                    .config
                    .dflash_config
                    .as_ref()
                    .is_some_and(|c| c.is_dflash2()))
        {
            match load_muse_dflash2_from_gguf(
                dflash_json,
                companion,
                &inner.config,
                default,
                overrides,
            ) {
                Ok((draft, bytes)) => {
                    synchronize_and_clear_cache();
                    let verified_id = draft.context_fusion_fingerprint().ok();
                    let total_bytes = draft.weight_bytes.max(bytes);
                    tracing::info!(
                        "Muse-Glimmer DFlash2 auto-loaded from GGUF companion (block_size={}, taps={:?}, weights={:.1} MiB)",
                        draft.config.block_size,
                        draft.config.target_layers,
                        total_bytes as f64 / (1024.0 * 1024.0),
                    );
                    inner.dflash2 = Some(draft);
                    inner.dflash2_identity = verified_id;
                    return Ok((LoadedMuseDraftKind::AutoDflash2, total_bytes));
                }
                Err(err) => {
                    synchronize_and_clear_cache();
                    tracing::warn!(
                        "Skipping Muse-Glimmer GGUF DFlash2 companion (falling back): {err}"
                    );
                }
            }
        } else {
            match load_dflash(&inner.config, Some(companion), default, overrides) {
                Ok(Some(draft)) => {
                    synchronize_and_clear_cache();
                    inner.dflash = Some(draft);
                    return Ok((LoadedMuseDraftKind::AutoLegacyDflash, companion_bytes));
                }
                Ok(None) => {}
                Err(err) => {
                    synchronize_and_clear_cache();
                    tracing::warn!("Skipping Muse-Glimmer GGUF legacy DFlash companion: {err}");
                }
            }
        }
    }

    // 3. Auto: SafeTensors DFlash2 directory candidates (`<modelDir>/draft` -> `auto_draft_path` -> siblings).
    for cand in build_auto_dflash2_candidates(source_dir, asset_dir, &inner.config, auto_draft_path)
    {
        match load_muse_dflash2_from_dir(&cand, &inner.config) {
            Ok((draft, bytes)) => {
                synchronize_and_clear_cache();
                let verified_id = draft.context_fusion_fingerprint().ok();
                let total_bytes = draft.weight_bytes.max(bytes);
                tracing::info!(
                    "Muse-Glimmer DFlash2 auto-loaded from {} (block_size={}, taps={:?}, weights={:.1} MiB)",
                    cand.display(),
                    draft.config.block_size,
                    draft.config.target_layers,
                    total_bytes as f64 / (1024.0 * 1024.0),
                );
                inner.dflash2 = Some(draft);
                inner.dflash2_identity = verified_id;
                return Ok((LoadedMuseDraftKind::AutoDflash2, total_bytes));
            }
            Err(err) => {
                synchronize_and_clear_cache();
                tracing::warn!(
                    "Skipping auto-discovered Muse-Glimmer DFlash2 draft '{}': {err}",
                    cand.display()
                );
            }
        }
    }

    // 4. Auto: legacy `<asset_dir>/draft.safetensors` (1.0 DFlash).
    let legacy_path = asset_dir.join("draft.safetensors");
    if legacy_path.is_file() {
        let draft_bytes = fs::metadata(&legacy_path).map(|m| m.len()).unwrap_or(0);
        let raw_draft = draft_params(asset_dir, None)?;
        if let Some(draft) = load_dflash(&inner.config, raw_draft, default, overrides)? {
            synchronize_and_clear_cache();
            inner.dflash = Some(draft);
            return Ok((LoadedMuseDraftKind::AutoLegacyDflash, draft_bytes));
        }
    }

    Ok((LoadedMuseDraftKind::None, 0))
}

fn planned_ram_cap_bytes(dynamic_budget_bytes: u64, state_bytes: u64) -> u64 {
    let floor = state_bytes
        .saturating_mul(2)
        .max(MUSE_DEFAULT_RAM_CAP_BYTES.min(512 << 20));
    let budget_share = dynamic_budget_bytes / 12;
    budget_share.clamp(floor, 4u64 << 30)
}

fn muse_scheduler_lanes() -> usize {
    if MuseSchedulerState::force_serial() {
        1
    } else {
        crate::engine::hybrid_scheduler::scheduler_max_num_seqs_for(muse_lane_ceiling(
            crate::utils::host::physical_memory(),
        ))
    }
}

/// Load Muse-Glimmer backbone weights, optional DFlash2/DFlash companion, Governor-managed
/// extent-grown hybrid KV pools, and Gen-2 StateDisk on the model thread.
#[cfg(test)]
static CUDA_PRECOMPILE_SPAWN_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn asset_dir_has_safetensors(asset_dir: &Path) -> bool {
    if asset_dir.join("model.safetensors").is_file()
        || asset_dir.join("model.safetensors.index.json").is_file()
    {
        return true;
    }
    fs::read_dir(asset_dir).ok().is_some_and(|entries| {
        entries
            .flatten()
            .any(|e| e.path().extension().is_some_and(|ext| ext == "safetensors"))
    })
}

fn spawn_cuda_precompile_with<F>(spawn: F) -> Option<std::thread::JoinHandle<()>>
where
    F: FnOnce() -> std::io::Result<std::thread::JoinHandle<()>>,
{
    match spawn() {
        Ok(handle) => Some(handle),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "muse_glimmer: failed to spawn optional CUDA precompile worker; falling back to on-demand compilation"
            );
            None
        }
    }
}

fn spawn_cuda_precompile_best_effort() -> Option<std::thread::JoinHandle<()>> {
    if crate::accelerator::active_backend() != crate::accelerator::ActiveBackend::CudaGpu {
        return None;
    }
    #[cfg(test)]
    CUDA_PRECOMPILE_SPAWN_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    spawn_cuda_precompile_with(|| {
        std::thread::Builder::new()
            .name("muse-cuda-precompile".to_string())
            .spawn(|| unsafe {
                mlx_sys::mlx_muse_glimmer_cuda_precompile();
            })
    })
}

#[allow(clippy::too_many_arguments)]
fn load_inner_with_options(
    asset_dir: &Path,
    source_dir: &Path,
    preload_input: Option<PreloadInput>,
    options: &MuseGlimmerLoadOptions,
    disk_options: &DiskTierOptions,
) -> Result<(MuseGlimmerInner, u64, TierHandle, u32)> {
    // Validate checkpoint config, quantization metadata, tokenizer, and response
    // template BEFORE spawning background CUDA kernel precompilation so invalid
    // or malformed model loads fail immediately without triggering cold NVRTC work.
    let config_path = asset_dir.join("config.json");
    let raw_config_bytes = fs::read(&config_path).map_err(|e| {
        Error::from_reason(format!(
            "muse_glimmer: failed to read {}: {e}",
            config_path.display()
        ))
    })?;
    let raw_config_str = std::str::from_utf8(&raw_config_bytes).map_err(|e| {
        Error::from_reason(format!("muse_glimmer: config.json is not valid UTF-8: {e}"))
    })?;
    let raw_config_json: serde_json::Value = serde_json::from_str(raw_config_str)
        .map_err(|e| Error::from_reason(format!("muse_glimmer: invalid config.json: {e}")))?;
    let config = MuseGlimmerConfig::from_json_str(raw_config_str)?;

    let is_fractional_q4 = is_fractional_q4_config(&raw_config_json);
    let is_modelopt_nvfp4 = is_modelopt_nvfp4_config(&raw_config_json);

    let (bits, group_size, top_mode, overrides) = load_quant_settings_from_disk(asset_dir, 4, 64)?;

    // Overlap parallel cold NVRTC module precompilation with SSD/GGUF weight
    // loading on CUDA SM >= 80 once required checkpoint config and weight
    // source presence are verified. Kept best-effort (no Drop join): error
    // returns exit immediately while the successful path joins before serving.
    let precompile_handle = if (preload_input.is_some() || asset_dir_has_safetensors(asset_dir))
        && asset_dir.join("tokenizer.json").is_file()
    {
        spawn_cuda_precompile_best_effort()
    } else {
        None
    };

    let gguf_identity = preload_input.as_ref().map(PreloadInput::identity);
    let checkpoint_files = CheckpointFiles::new(asset_dir, gguf_identity.as_ref());
    let mut checkpoint_load =
        CheckpointLoadGuard::before_read(checkpoint_files, disk_options.reads_identity());

    let mut gguf = GgufPreloadGuard::load(preload_input.as_ref())?;
    let mut params = load_target_weights(
        asset_dir,
        config.text_config.tie_word_embeddings,
        gguf.preload.as_mut(),
    )?;
    let preloaded_draft = gguf
        .preload
        .take()
        .map(|mut preload| std::mem::take(&mut preload.companion));
    checkpoint_load.record_read();

    let default = PerLayerQuant {
        bits,
        group_size,
        mode: top_mode.unwrap_or(PerLayerMode::Affine),
        input_amax: None,
        layout: Default::default(),
    };
    if params.keys().any(|key| key.ends_with(".scales")) && top_mode.is_none() {
        return Err(Error::from_reason(
            "Muse-Glimmer checkpoint has packed weights but config.json has no quantization mode",
        ));
    }

    let text = &config.text_config;
    let embed_tokens = load_embedding(
        &params,
        "model.language_model.embed_tokens",
        text.vocab_size,
        text.hidden_size,
        default,
        &overrides,
        is_fractional_q4,
        is_modelopt_nvfp4,
    )?;
    let lm_head = load_lm_head(
        &params,
        text.tie_word_embeddings,
        default,
        &overrides,
        is_fractional_q4,
        is_modelopt_nvfp4,
    )?;
    let final_norm = norm(
        &params,
        "model.language_model.norm.weight",
        text.rms_norm_eps,
    )?;

    // Byte total before layer loop releases tiled K-quant originals.
    let text_weight_bytes = params_weight_bytes(&params);
    let mut tiled = Vec::<String>::new();
    let mut pending_eval = Vec::<MxArray>::new();
    let mut layers = Vec::with_capacity(text.num_hidden_layers);
    for index in 0..text.num_hidden_layers {
        let base = format!("model.language_model.layers.{index}");
        let attn = format!("{base}.self_attn");
        let mut proj = |prefix: String| -> Result<LinearProj> {
            build_projection_for_format(
                &params,
                &prefix,
                default,
                &overrides,
                &mut tiled,
                is_fractional_q4,
                is_modelopt_nvfp4,
            )
        };
        let attention = MuseGlimmerAttention::from_projections_merged(
            text,
            index,
            config.rope_traditional,
            proj(format!("{attn}.q_proj"))?,
            proj(format!("{attn}.k_proj"))?,
            proj(format!("{attn}.v_proj"))?,
            proj(format!("{attn}.o_proj"))?,
            proj(format!("{attn}.gate_proj"))?,
            &mut pending_eval,
        )?;
        let mlp_base = format!("{base}.mlp");
        let mlp = MuseGlimmerMlp::from_projections(
            proj(format!("{mlp_base}.gate_proj"))?,
            proj(format!("{mlp_base}.up_proj"))?,
            proj(format!("{mlp_base}.down_proj"))?,
            &mut pending_eval,
        )?;
        crate::models::quantized_linear::release_tiled_kquant_sources(&mut params, &mut tiled);
        layers.push(MuseGlimmerDecoderLayer::new(
            attention,
            mlp,
            norm(
                &params,
                &format!("{base}.input_layernorm.weight"),
                text.rms_norm_eps,
            )?,
            norm(
                &params,
                &format!("{base}.post_attention_layernorm.weight"),
                text.post_norm_eps,
            )?,
            norm(
                &params,
                &format!("{base}.pre_feedforward_layernorm.weight"),
                text.rms_norm_eps,
            )?,
            norm(
                &params,
                &format!("{base}.post_feedforward_layernorm.weight"),
                text.post_norm_eps,
            )?,
        ));
    }
    // Drop raw parameter map now that layers own their merged/tiled copies.
    drop(params);
    if !pending_eval.is_empty() {
        let refs: Vec<&MxArray> = pending_eval.iter().collect();
        MxArray::eval_arrays(&refs)?;
        drop(pending_eval);
    }

    let tokenizer_path = asset_dir.join("tokenizer.json");
    let tokenizer = Arc::new(Qwen3Tokenizer::from_file(&tokenizer_path).map_err(|error| {
        Error::from_reason(format!("Failed to load Muse-Glimmer tokenizer: {error}"))
    })?);
    let response_template = ResponseTemplate::from_tokenizer_config(asset_dir)?;
    let gen_defaults = parse_generation_defaults(asset_dir);

    let mut inner = MuseGlimmerInner::from_loaded(
        config,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
        tokenizer,
        response_template,
        gen_defaults,
        None,
        None,
    );
    inner.weight_bytes_cached = text_weight_bytes;
    inner.row_exact_decode_projections = row_exact_decode_projections_enabled();
    let _ = inner.fold_output_multiplier_into_final_norm()?;

    // 1. Materialize & CUDA-promote target backbone weights BEFORE loading draft / calling `live_memory()`.
    let weights_resident: WeightsResident = {
        let weight_arrays = inner.resident_weight_arrays();
        let weight_refs: Vec<&MxArray> = weight_arrays.iter().collect();
        materialize_weights(&weight_refs)?
    };
    inner.ensure_cuda_device_weights()?;
    synchronize_and_clear_cache();

    // 2. Load & materialize optional DFlash2 / legacy DFlash drafter.
    let auto_load_draft = options.auto_load_draft.unwrap_or(true);
    let (mut draft_kind, mut draft_bytes) = load_muse_draft_into(
        &mut inner,
        source_dir,
        asset_dir,
        &raw_config_json,
        preloaded_draft,
        default,
        &overrides,
        options.draft_model_path.as_deref(),
        options.auto_draft_model_path.as_deref(),
        auto_load_draft,
    )?;

    // 3. Resolve load options & evaluate Governor-managed MemoryPlan + hybrid extent-grown KV pools.
    let gpu_paged = inner.config.use_block_paged_cache != Some(false)
        && crate::engine::persistence::paged_kv_backend_available();
    let kv_format = resolve_kv_format("Muse-Glimmer", options.kv_format.as_deref(), gpu_paged)?;
    let activations = resolve_activations("Muse-Glimmer", options.activations.as_deref())?;
    let max_memory_bytes = resolve_max_memory("Muse-Glimmer", options.max_memory_bytes)?;
    let decode_share = resolve_decode_share("Muse-Glimmer", options.decode_share)?;
    let trained_window = u32::try_from(inner.config.text_config.max_position_embeddings)
        .unwrap_or(u32::MAX)
        .max(1);
    let max_context =
        resolve_max_context("Muse-Glimmer", options.max_context_tokens, trained_window)?;

    inner.kv_format = kv_format;
    inner.activations = activations;
    inner.decode_share = decode_share;
    inner.max_context = max_context;
    inner.disk_options = disk_options.clone();

    let mut state_tier = TierHandle::default();
    let mut scheduled_lanes = 1u32;

    if gpu_paged {
        let max_lanes = muse_scheduler_lanes();
        let model_id = inner.model_id;
        let (pool_plan, pools) = loop {
            let cfg_ref = &inner.config;
            let dflash2_cfg = inner.dflash2.as_ref().map(|d| &d.config);
            let attempt = start_under_growth_lock(memory_governor(), || {
                let live = live_memory().ok_or_else(|| {
                    Error::from_reason("Muse-Glimmer memory plan: GPU working set unavailable")
                })?;
                let plan = evaluate_muse_plan(
                    "Muse-Glimmer",
                    cfg_ref,
                    kv_format,
                    live,
                    max_memory_bytes,
                    max_context,
                    max_lanes,
                    disk_options.cache_disk,
                    dflash2_cfg,
                )?;
                let pools = build_governor_paged_pools(
                    model_id,
                    cfg_ref,
                    &plan,
                    memory_governor(),
                    activations,
                )?;
                Ok((plan, pools))
            });
            match attempt {
                Ok(ok) => break ok,
                Err(err)
                    if is_memory_or_fit_error(&err)
                        && matches!(
                            draft_kind,
                            LoadedMuseDraftKind::AutoDflash2
                                | LoadedMuseDraftKind::AutoLegacyDflash
                        ) =>
                {
                    tracing::warn!(
                        "Auto-discovered Muse-Glimmer draft does not fit memory/KV budget ({err}); \
                         releasing draft and retrying as pure autoregressive"
                    );
                    inner.dflash2 = None;
                    inner.dflash2_identity = None;
                    inner.dflash = None;
                    draft_bytes = 0;
                    draft_kind = LoadedMuseDraftKind::None;
                    synchronize_and_clear_cache();
                }
                Err(err) => return Err(err),
            }
        };

        scheduled_lanes = u32::try_from(pool_plan.lanes.max(1)).unwrap_or(u32::MAX);
        let dynamic_budget_bytes = pool_plan.memory_plan.dynamic_budget_bytes;
        let state_bytes = state_blob_bytes_with_draft(
            &inner.config,
            pool_plan.block_size,
            inner.dflash2.as_ref().map(|d| &d.config),
        )
        .unwrap_or(0);
        let ram_cap_bytes = planned_ram_cap_bytes(dynamic_budget_bytes, state_bytes);

        inner.cache_recency = Arc::clone(&pools.recency);
        inner.memory_plan = Some(pool_plan.memory_plan);
        inner.pool_guards = pools.pool_guards;
        inner.memory_registration = Some(pools.guard);
        inner.wired = Some(WiredResidency::new(WiredResidency::working_set_minus_pools));

        let mut rt = MusePagedRuntime::from_coordinator(
            pools.coordinator,
            pools.prefill_windows,
            pools.decode_windows,
            pool_plan.max_chunk as usize,
            Arc::clone(&inner.cache_recency),
        );
        rt.state_store.attach_host_budget();
        rt.state_store.set_ram_cap(ram_cap_bytes);

        let dflash2_cfg = inner.dflash2.as_ref().map(|d| &d.config);
        if let Ok(geom) = MuseStateGeometry::from_coordinator_and_draft(
            &inner.config,
            &rt.coordinator,
            dflash2_cfg,
        ) {
            rt.state_store.set_geometry(geom.clone());
            let draft_id_ready = inner.dflash2.is_none() || inner.dflash2_identity.is_some();
            let persistent_id = if disk_options.reads_identity() && draft_id_ready {
                compute_persistent_identity(
                    &inner.config,
                    &raw_config_bytes,
                    &rt.coordinator,
                    &geom,
                    inner.activations,
                    checkpoint_files,
                    &weights_resident,
                    &checkpoint_load,
                    inner.dflash2_identity.as_deref(),
                )
            } else {
                None
            };
            match open_muse_state_disk_with_lazy_identity(
                disk_options,
                move || persistent_id,
                geom,
                model_id,
            ) {
                Ok(Some((cold_ctx, disk))) => {
                    rt.coordinator.full_adapter_mut().set_cold_tier(cold_ctx);
                    rt.state_store.attach_disk(disk);
                    let adopted = rt
                        .state_store
                        .adopt_all_with_tokenizer(inner.tokenizer.as_deref());
                    rt.state_store.sync_marks(&rt.coordinator);
                    state_tier = rt.state_store.tier_handle();
                    if adopted > 0 {
                        tracing::info!(
                            "Muse-Glimmer StateDisk adopted {adopted} persistent state(s) on startup"
                        );
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!("Muse-Glimmer StateDisk open skipped: {err}");
                }
            }
        }

        inner.paged = Some(rt);
    }

    let total_weight_bytes = text_weight_bytes.saturating_add(draft_bytes);
    inner.weight_bytes_cached = total_weight_bytes;
    // Ensure background CUDA NVRTC precompilation has finished before returning
    // the loaded model for warmup / serving.
    if let Some(handle) = precompile_handle {
        let _ = handle.join();
    }
    Ok((inner, total_weight_bytes, state_tier, scheduled_lanes))
}

#[allow(dead_code)]
pub(crate) async fn load_with_thread(model_path: &str) -> Result<MuseGlimmerModel> {
    let progress = crate::engine::load_progress::begin(model_path);
    load_with_thread_and_options(
        model_path,
        MuseGlimmerLoadOptions::default(),
        progress.cell(),
    )
    .await
}

async fn resolve_muse_checkpoint_source_in(
    path: &Path,
    cache_root: Option<&Path>,
    options: &MuseGlimmerLoadOptions,
) -> Result<CheckpointSource> {
    // Skip colocated GGUF companion discovery/validation whenever the caller
    // opted out (`autoLoadDraft: false`) or supplied an explicit `draftModelPath`
    // (including `"none"`/`"off"`/`""`), so a malformed sibling `dflash-*.gguf`
    // cannot block loading a valid target.
    let load_companion_draft =
        options.draft_model_path.is_none() && options.auto_load_draft != Some(false);
    match CheckpointSource::resolve_in_with_companion_draft(
        path,
        NativeGgufFamily::MuseGlimmer,
        cache_root,
        load_companion_draft,
    )
    .await
    {
        Ok(source) => Ok(source),
        Err(companion_err) if load_companion_draft => {
            // Soft auto-draft: if a colocated sibling `dflash-*.gguf` is malformed
            // or ambiguous, retry target-only resolution so `load_muse_draft_into`
            // can still try `autoDraftModelPath`, SafeTensors candidates, or clean
            // autoregressive fallback. If the main checkpoint itself is unreadable,
            // the target-only retry fails too and we propagate the error.
            match CheckpointSource::resolve_in_with_companion_draft(
                path,
                NativeGgufFamily::MuseGlimmer,
                cache_root,
                false,
            )
            .await
            {
                Ok(target_only) => {
                    tracing::warn!(
                        "Skipping unreadable Muse-Glimmer GGUF companion draft ({companion_err}); \
                         continuing with target-only load"
                    );
                    Ok(target_only)
                }
                Err(target_err) => Err(target_err),
            }
        }
        Err(err) => Err(err),
    }
}

pub(crate) async fn load_with_thread_and_options(
    model_path: &str,
    options: MuseGlimmerLoadOptions,
    progress: Arc<crate::engine::load_progress::LoadProgressCell>,
) -> Result<MuseGlimmerModel> {
    let path = Path::new(model_path);
    let lease = CheckpointLeaseGuard::from_source(
        resolve_muse_checkpoint_source_in(path, None, &options).await?,
    );
    let source_dir = if path.is_file() {
        path.parent()
            .unwrap_or_else(|| lease.source().asset_dir())
            .to_path_buf()
    } else {
        path.to_path_buf()
    };
    let loaded =
        load_with_source_and_options(lease.source(), &source_dir, options, progress).await?;
    lease.commit();
    Ok(loaded)
}

/// The caller releases `source`'s lease when this fails.
#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) async fn load_with_source(source: &CheckpointSource) -> Result<MuseGlimmerModel> {
    let progress = crate::engine::load_progress::begin(&source.asset_dir().to_string_lossy());
    load_with_source_and_options(
        source,
        source.asset_dir(),
        MuseGlimmerLoadOptions::default(),
        progress.cell(),
    )
    .await
}

/// The caller releases `source`'s lease when this fails.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn load_with_source(source: &CheckpointSource) -> Result<MuseGlimmerModel> {
    let progress = crate::engine::load_progress::begin(&source.asset_dir().to_string_lossy());
    load_with_source_and_options(
        source,
        source.asset_dir(),
        MuseGlimmerLoadOptions::default(),
        progress.cell(),
    )
    .await
}

async fn load_with_source_and_options(
    source: &CheckpointSource,
    source_dir: &Path,
    options: MuseGlimmerLoadOptions,
    progress: Arc<crate::engine::load_progress::LoadProgressCell>,
) -> Result<MuseGlimmerModel> {
    // Validate load options eagerly on the caller thread before spawning the model thread.
    let disk_options = options.disk_tier("Muse-Glimmer")?;
    let _ = resolve_kv_format("Muse-Glimmer", options.kv_format.as_deref(), true)?;
    let _ = resolve_activations("Muse-Glimmer", options.activations.as_deref())?;
    let _ = resolve_max_memory("Muse-Glimmer", options.max_memory_bytes)?;
    let _ = resolve_decode_share("Muse-Glimmer", options.decode_share)?;

    let asset_dir = source.asset_dir().to_path_buf();
    let model_assets_path = asset_dir.to_string_lossy().into_owned();
    let source_dir = source_dir.to_path_buf();
    let preload_input = match source {
        CheckpointSource::Dir(_) => None,
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            Some(checkpoint.preload_input(true))
        }
    };

    struct InitMeta {
        model_id: u64,
        has_dflash: bool,
        paged_active: bool,
        max_concurrent_sequences: u32,
        context_limits: MuseGlimmerContextLimits,
        state_tier: TierHandle,
        warmup: Option<crate::engine::warmup::WarmupReport>,
        weight_guard: cache_limit::CacheLimitGuard,
    }

    let (thread, meta) = spawn_loaded_model_thread(
        "Muse-Glimmer model thread exited during load",
        move || -> Result<(MuseSchedulerState, InitMeta)> {
            let (inner, weight_bytes, state_tier, scheduled_lanes) = load_inner_with_options(
                &asset_dir,
                &source_dir,
                preload_input,
                &options,
                &disk_options,
            )?;
            let model_id = inner.model_id;
            let has_dflash = inner.has_any_draft();
            let paged_active = inner.paged.is_some();
            let context_limits = MuseGlimmerContextLimits::from_inner(&inner);
            let weight_guard = cache_limit::coordinator().register(weight_bytes);

            let (scheduler_state, warmup) = if inner.paged.is_some() {
                if crate::accelerator::host_has_metal() {
                    crate::engine::warmup::serving_scheduler(inner, &progress, true)?
                } else {
                    crate::engine::warmup::serving_scheduler_minimal(
                        inner,
                        &progress,
                        true,
                        MUSE_CUDA_WARMUP_SLICE_ROWS,
                    )?
                }
            } else {
                (MuseSchedulerState::new(inner)?, None)
            };

            Ok((
                scheduler_state,
                InitMeta {
                    model_id,
                    has_dflash,
                    paged_active,
                    max_concurrent_sequences: scheduled_lanes,
                    context_limits,
                    state_tier,
                    warmup,
                    weight_guard,
                },
            ))
        },
        |state, receiver| state.drive(receiver),
    )
    .await?;

    register_thread_memory_waker(meta.model_id, &thread);

    Ok(MuseGlimmerModel {
        thread,
        model_assets_path,
        has_dflash: meta.has_dflash,
        paged_active: meta.paged_active,
        max_concurrent_sequences: meta.max_concurrent_sequences,
        context_limits: meta.context_limits,
        state_tier: meta.state_tier,
        warmup: meta.warmup,
        cache_limit_guards: Mutex::new(Some((meta.weight_guard, None))),
    })
}

#[cfg(test)]
mod precompile_validation_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn invalid_or_missing_config_fails_without_spawning_cuda_precompile() {
        let dir = std::env::temp_dir().join(format!(
            "muse_precompile_invalid_cfg_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let before = CUDA_PRECOMPILE_SPAWN_COUNT.load(Ordering::Relaxed);
        let opts = MuseGlimmerLoadOptions::default();
        let disk_opts = DiskTierOptions::default();

        // 1. Missing config.json
        assert!(load_inner_with_options(&dir, &dir, None, &opts, &disk_opts).is_err());
        assert_eq!(
            CUDA_PRECOMPILE_SPAWN_COUNT.load(Ordering::Relaxed),
            before,
            "missing config.json must not spawn CUDA precompile"
        );

        // 2. Malformed config.json
        fs::write(dir.join("config.json"), b"{not-valid-json").unwrap();
        assert!(load_inner_with_options(&dir, &dir, None, &opts, &disk_opts).is_err());
        assert_eq!(
            CUDA_PRECOMPILE_SPAWN_COUNT.load(Ordering::Relaxed),
            before,
            "malformed config.json must not spawn CUDA precompile"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_precompile_worker_spawn_degrades_gracefully() {
        let handle = spawn_cuda_precompile_with(|| {
            Err(std::io::Error::other("simulated thread creation failure"))
        });
        assert!(handle.is_none());
    }
}
