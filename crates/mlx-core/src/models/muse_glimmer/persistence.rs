use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard, resolve_persist_cold};
use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, KeyRule, RenameSpec, apply_rename_spec,
    load_checkpoint, params_weight_bytes, parse_generation_defaults,
    register_loaded_weights_and_pool, spawn_loaded_model_thread,
};
use crate::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QlBuildSpec, QlTiling, build_ql, ensure_dense_weight_floating,
    ensure_kquant_storage_resolves_kquant, ensure_row_major_kquant_layout, has_kquant_mode,
    load_quant_settings_from_disk, mode_to_str, normalize_per_layer_key,
};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::tokenizer::Qwen3Tokenizer;
use crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
use crate::transformer::{AttentionKind, KVCacheDType};
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf_import::{GgufPreload, PreloadInput};
use crate::utils::safetensors::{
    SafeTensorsFile, checkpoint_safetensors_files, load_safetensors_lazy,
};

use super::attention::MuseGlimmerAttention;
use super::config::MuseGlimmerConfig;
use super::decoder_layer::MuseGlimmerDecoderLayer;
use super::dflash::{DFlashAttention, DFlashLayer, DFlashModel};
use super::kv_cache::{
    PagedWindowSlot, WindowCarrier, admit_paged_dispatch_plan, compute_layer_kv_cache_groups,
    compute_layer_kv_cache_specs, group_reserved_blocks,
};
use super::mlp::MuseGlimmerMlp;
use super::model::{MuseGlimmerInner, MuseGlimmerModel, MusePagedRuntime, MuseSchedulerState};
use super::output_parser::ResponseTemplate;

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
        super::load_lm_head(params, tie_word_embeddings, default, overrides)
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

    pub fn draft_params(
        path: &Path,
        preloaded: Option<HashMap<String, MxArray>>,
    ) -> Result<Option<HashMap<String, MxArray>>> {
        super::draft_params(path, preloaded)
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

pub(super) fn build_projection(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
) -> Result<LinearProj> {
    build_projection_tiled(params, prefix, default, overrides, &mut Vec::new())
}

/// [`build_projection`] that also records, in `tiled`, the prefixes whose
/// K-quant or bf16-companion affine group was repacked into the Tiled64
/// layout here (a `t64` checkpoint tensor is built tiled as-is and not
/// recorded), so the caller can drop their row-major map entries with
/// `release_tiled_kquant_sources` once the owning layer is built. The plain `build_projection` discards the list:
/// its callers (the lm_head, tests) hold sources that stay in the map anyway.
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

fn load_embedding(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    vocab: usize,
    hidden: usize,
    default: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
) -> Result<Embedding> {
    let mut embedding = Embedding::new_uninitialized(vocab as u32, hidden as u32)?;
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
) -> Result<Option<LinearProj>> {
    if tie_word_embeddings {
        Ok(None)
    } else {
        build_projection(params, "lm_head", default, overrides).map(Some)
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

const BYTES_PER_MIB: u64 = 1024 * 1024;
const DEFAULT_PAGED_CACHE_MEMORY_MB: u32 = 2048;
const DEFAULT_PAGED_MAX_SEQUENCES: u32 = 8;

fn build_paged_runtime(config: &MuseGlimmerConfig) -> Result<Option<MusePagedRuntime>> {
    if config.use_block_paged_cache == Some(false)
        || !crate::engine::persistence::paged_kv_backend_available()
    {
        return Ok(None);
    }
    let block_size = config.paged_block_size.unwrap_or(16);
    let max_chunk = u32::try_from(super::model::PREFILL_STEP_SIZE)
        .map_err(|_| Error::from_reason("positive Muse-Glimmer prefill chunk"))?;
    let specs = compute_layer_kv_cache_specs(config, block_size, KVCacheDType::BFloat16)
        .map_err(Error::from_reason)?;
    let groups =
        compute_layer_kv_cache_groups(config, block_size, KVCacheDType::BFloat16, max_chunk)
            .map_err(Error::from_reason)?;
    let max_seq_len = u32::try_from(config.text_config.max_position_embeddings)
        .map_err(|_| Error::from_reason("Muse-Glimmer max_position_embeddings exceeds u32::MAX"))?;
    let bytes_per_block = groups
        .iter()
        .map(|group| {
            2u64.saturating_mul(u64::from(group.physical_layout.num_kv_heads))
                .saturating_mul(u64::from(group.physical_layout.head_size))
                .saturating_mul(u64::from(block_size))
                .saturating_mul(2)
                .saturating_mul(group.physical_layer_indices.len() as u64)
        })
        .collect::<Vec<_>>();
    let required_bytes_for_width = |width: u32| {
        groups
            .iter()
            .zip(&bytes_per_block)
            .fold(0u64, |sum, (group, bytes)| {
                sum.saturating_add(
                    u64::from(group_reserved_blocks(
                        group.attention_kind,
                        group.max_admission_blocks,
                        width,
                    ))
                    .saturating_mul(*bytes),
                )
            })
    };
    let minimum_bytes = required_bytes_for_width(1);
    let default_memory_mb = minimum_bytes
        .div_ceil(BYTES_PER_MIB)
        .max(u64::from(DEFAULT_PAGED_CACHE_MEMORY_MB));
    let memory_mb = config
        .paged_cache_memory_mb
        .unwrap_or_else(|| u32::try_from(default_memory_mb).unwrap_or(u32::MAX));
    let memory_bytes = u64::from(memory_mb).saturating_mul(BYTES_PER_MIB);
    if memory_bytes < minimum_bytes {
        return Err(Error::from_reason(format!(
            "Muse-Glimmer paged_cache_memory_mb={memory_mb} is below the {} MiB hybrid-cache minimum",
            minimum_bytes.div_ceil(BYTES_PER_MIB)
        )));
    }
    let mut max_sequences = DEFAULT_PAGED_MAX_SEQUENCES.min(32);
    while max_sequences > 1 && required_bytes_for_width(max_sequences) > memory_bytes {
        max_sequences -= 1;
    }
    if required_bytes_for_width(max_sequences) > memory_bytes {
        return Err(Error::from_reason(
            "Muse-Glimmer paged cache cannot admit one sequence",
        ));
    }
    let reserved_bytes = required_bytes_for_width(max_sequences);
    let mut unassigned_bytes = memory_bytes.saturating_sub(reserved_bytes);
    let mut adapters = Vec::with_capacity(groups.len());
    let mut total_blocks = 0u32;
    for (group, bytes) in groups.iter().zip(bytes_per_block.iter().copied()) {
        let mut blocks = group_reserved_blocks(
            group.attention_kind,
            group.max_admission_blocks,
            max_sequences,
        );
        if matches!(group.attention_kind, AttentionKind::Full) {
            let extra = u32::try_from(unassigned_bytes / bytes).unwrap_or(u32::MAX);
            blocks = blocks.saturating_add(extra);
            unassigned_bytes =
                unassigned_bytes.saturating_sub(u64::from(extra).saturating_mul(bytes));
        }
        let group_memory_mb = bytes
            .saturating_mul(u64::from(blocks))
            .div_ceil(BYTES_PER_MIB)
            .max(256);
        let pa_config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            gpu_memory_mb: u32::try_from(group_memory_mb).unwrap_or(u32::MAX),
            head_size: group.physical_layout.head_size,
            num_kv_heads: group.physical_layout.num_kv_heads,
            num_layers: u32::try_from(group.physical_layer_indices.len()).map_err(|_| {
                Error::from_reason("Muse-Glimmer paged physical layer count exceeds u32::MAX")
            })?,
            max_seq_len: Some(max_seq_len),
            max_batch_size: Some(max_sequences),
        };
        let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
            blocks, blocks, block_size,
        )));
        let pool = mlx_paged_attn::LayerKVPool::new(
            pa_config,
            blocks,
            blocks,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        )
        .map_err(|error| {
            Error::from_reason(format!(
                "Muse-Glimmer KV group {} pool construction failed: {error}",
                group.group_id
            ))
        })?;
        let adapter = match group.attention_kind {
            AttentionKind::Full => PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size),
            AttentionKind::SlidingWindow { sliding_window } => PagedKVCacheAdapter::new_sliding(
                allocator,
                Arc::new(pool),
                block_size,
                sliding_window,
                max_seq_len,
            ),
        }
        .map_err(Error::from_reason)?;
        total_blocks = total_blocks.saturating_add(blocks);
        adapters.push(adapter);
    }
    let prefill_windows: Vec<PagedWindowSlot> =
        admit_paged_dispatch_plan(&groups, &vec![WindowCarrier::ExplicitMask; groups.len()])
            .map_err(Error::from_reason)?;
    let decode_windows: Vec<PagedWindowSlot> =
        admit_paged_dispatch_plan(&groups, &vec![WindowCarrier::KernelArgument; groups.len()])
            .map_err(Error::from_reason)?;
    let coordinator = crate::models::gemma4::model::Gemma4KVCacheCoordinator::new(
        &specs,
        groups,
        adapters,
        max_sequences,
    )
    .map_err(Error::from_reason)?;
    let routes = coordinator.routes().to_vec();
    tracing::info!(
        "Muse-Glimmer hybrid paged cache enabled: total_blocks={total_blocks}, block_size={block_size}, memory_mb={memory_mb}, max_sequences={max_sequences}"
    );
    Ok(Some(MusePagedRuntime {
        coordinator,
        routes,
        prefill_windows,
        decode_windows,
    }))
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

/// Declarative half of `canonicalize_target_weights`: the first-match
/// raw-key rewrites that map the checkpoint's `language_model.*` namespaces
/// into the loader's `model.language_model.*` / `lm_head.*` canonical space,
/// plus the duplicate-canonical-key rejection.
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

/// Value hook: centered-sandwich norms in a raw (non-MLX) checkpoint are
/// stored in deviation-from-1 form; shift them +1.0 so the direct-convention
/// RMSNorm kernels see final values.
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

/// With `preload`, `path` is the GGUF's asset directory (no weight files);
/// the draft companion stays in the preload.
fn load_target_weights(
    path: &Path,
    tie_word_embeddings: bool,
    preload: Option<&mut GgufPreload>,
) -> Result<HashMap<String, MxArray>> {
    // Muse-Glimmer execution is text-only today. Keep the optional
    // vision.safetensors sidecar and any vision tensors embedded in the
    // primary shards out of residency accounting and cold-tier materialization
    // until a vision forward path consumes them. Tied checkpoints may also
    // carry a redundant lm_head quantization group; logits use the embedding
    // table, so exclude the whole unused group before the same accounting.
    // The GGUF import writes direct-convention norms (the converter tags that
    // output "format": "mlx"); shifting them again corrupts every layer.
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

/// With `preload_input`, `path` is the GGUF's asset directory (or a host
/// config overlay of it). Model thread only.
fn load_inner(path: &Path, preload_input: Option<PreloadInput>) -> Result<(MuseGlimmerInner, u64)> {
    let config = MuseGlimmerConfig::from_path(path)?;
    let persist_env = std::env::var("MLX_PERSIST_PAGED_CACHE").ok();
    let persist_cold = resolve_persist_cold(
        "muse_glimmer",
        persist_env.as_deref(),
        config.persist_paged_cache,
    );
    let gguf_identity = preload_input.as_ref().map(PreloadInput::identity);
    let checkpoint_files = CheckpointFiles::new(path, gguf_identity.as_ref());
    let mut checkpoint_load = CheckpointLoadGuard::before_read(checkpoint_files, persist_cold);
    let from_gguf = preload_input.is_some();
    let mut gguf = GgufPreloadGuard::load(preload_input.as_ref())?;
    let mut params = load_target_weights(
        path,
        config.text_config.tie_word_embeddings,
        gguf.preload.as_mut(),
    )?;
    let preloaded_draft = gguf
        .preload
        .take()
        .map(|mut preload| std::mem::take(&mut preload.companion));
    checkpoint_load.record_read();
    if persist_cold {
        crate::engine::persistence::prewarm_checkpoint_pages(path);
    }
    let (bits, group_size, top_mode, overrides) = load_quant_settings_from_disk(path, 4, 64)?;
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
    )?;
    let lm_head = load_lm_head(&params, text.tie_word_embeddings, default, &overrides)?;
    let final_norm = norm(
        &params,
        "model.language_model.norm.weight",
        text.rms_norm_eps,
    )?;

    // Checkpoint byte total BEFORE installation: the layer loop releases the
    // row-major sources of Tiled64 K-quant projections from `params` (the
    // model owns same-sized tiled copies), so the map afterwards under-counts.
    let text_weight_bytes = params_weight_bytes(&params);
    let mut tiled = Vec::<String>::new();
    let mut layers = Vec::with_capacity(text.num_hidden_layers);
    for index in 0..text.num_hidden_layers {
        let base = format!("model.language_model.layers.{index}");
        let attn = format!("{base}.self_attn");
        let mut proj = |prefix: String| -> Result<LinearProj> {
            build_projection_tiled(&params, &prefix, default, &overrides, &mut tiled)
        };
        let attention = MuseGlimmerAttention::from_projections(
            text,
            index,
            config.rope_traditional,
            proj(format!("{attn}.q_proj"))?,
            proj(format!("{attn}.k_proj"))?,
            proj(format!("{attn}.v_proj"))?,
            proj(format!("{attn}.o_proj"))?,
            proj(format!("{attn}.gate_proj"))?,
        )?;
        let mlp_base = format!("{base}.mlp");
        let mlp = MuseGlimmerMlp::new(
            proj(format!("{mlp_base}.gate_proj"))?,
            proj(format!("{mlp_base}.up_proj"))?,
            proj(format!("{mlp_base}.down_proj"))?,
        );
        // The layer owns its tiled projections now; drop the map's row-major
        // originals (mirrors the dense qwen3_5 loader).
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

    let tokenizer_path = path.join("tokenizer.json");
    let tokenizer = Arc::new(Qwen3Tokenizer::from_file(&tokenizer_path).map_err(|error| {
        Error::from_reason(format!("Failed to load Muse-Glimmer tokenizer: {error}"))
    })?);
    let response_template = ResponseTemplate::from_tokenizer_config(path)?;
    let gen_defaults = parse_generation_defaults(path);
    let draft = draft_params(path, preloaded_draft)?;
    let draft_bytes = match (&draft, from_gguf) {
        (Some(params), true) => params_weight_bytes(params),
        (Some(_), false) => std::fs::metadata(path.join("draft.safetensors"))
            .map(|meta| meta.len())
            .unwrap_or(0),
        (None, _) => 0,
    };
    let dflash = load_dflash(&config, draft, default, &overrides)?;
    let paged = build_paged_runtime(&config)?;
    let weight_bytes = text_weight_bytes.saturating_add(draft_bytes);
    let weights_resident = if persist_cold {
        let arrays = params.values().collect::<Vec<_>>();
        Some(crate::array::memory::materialize_weights(&arrays)?)
    } else {
        None
    };
    let mut inner = MuseGlimmerInner::from_loaded(
        config,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
        tokenizer,
        response_template,
        gen_defaults,
        dflash,
        paged,
    );
    inner.row_exact_decode_projections =
        requires_row_exact_decode_projections(top_mode, &overrides);
    if let Some(weights_resident) = weights_resident.as_ref()
        && let Some(context) = inner.build_cold_tier_context(
            &path.to_string_lossy(),
            checkpoint_files,
            weights_resident,
        )
    {
        if checkpoint_load.stable_after_fingerprint() {
            inner.attach_cold_tier(context, weights_resident);
        } else {
            tracing::warn!(
                "cold-tier persistence disabled for {}: model directory changed during load; KV persistence stays off",
                path.display()
            );
        }
    }
    Ok((inner, weight_bytes))
}

pub(crate) async fn load_with_thread(model_path: &str) -> Result<MuseGlimmerModel> {
    let lease =
        CheckpointLeaseGuard::resolve(Path::new(model_path), NativeGgufFamily::MuseGlimmer).await?;
    let loaded = load_with_source(lease.source()).await?;
    lease.commit();
    Ok(loaded)
}

/// The caller releases `source`'s lease when this fails.
#[cfg(not(feature = "test-hooks"))]
pub(crate) async fn load_with_source(source: &CheckpointSource) -> Result<MuseGlimmerModel> {
    load_with_source_inner(source).await
}

/// The caller releases `source`'s lease when this fails.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn load_with_source(source: &CheckpointSource) -> Result<MuseGlimmerModel> {
    load_with_source_inner(source).await
}

async fn load_with_source_inner(source: &CheckpointSource) -> Result<MuseGlimmerModel> {
    let model_path = source.asset_dir().to_string_lossy().into_owned();
    let preload_input = match source {
        CheckpointSource::Dir(_) => None,
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            Some(checkpoint.preload_input(true))
        }
    };
    let model_assets_path = model_path.clone();
    let (thread, (has_dflash, paged_active, max_concurrent_sequences, context_limits, guards)) =
        spawn_loaded_model_thread(
            "Muse-Glimmer model thread exited during load",
            move || {
                let (inner, weight_bytes) = load_inner(Path::new(&model_path), preload_input)?;
                let has_dflash = inner.dflash.is_some();
                let pool_bytes = inner
                    .paged
                    .as_ref()
                    .map(|paged| paged.coordinator.pool_allocated_bytes())
                    .transpose()
                    .map_err(Error::from_reason)?
                    .unwrap_or(0);
                let paged_active = inner.paged.is_some();
                let context_limits = super::model::MuseGlimmerContextLimits::from_inner(&inner);
                let max_concurrent_sequences =
                    crate::engine::hybrid_scheduler::scheduler_max_num_seqs_for(
                        inner.paged.as_ref().map_or(1, |paged| {
                            paged.coordinator.max_concurrent_sequences() as usize
                        }),
                    ) as u32;
                let guards = register_loaded_weights_and_pool(weight_bytes, pool_bytes, None);
                Ok((
                    MuseSchedulerState::new(inner)?,
                    (
                        has_dflash,
                        paged_active,
                        max_concurrent_sequences,
                        context_limits,
                        guards,
                    ),
                ))
            },
            |state, receiver| state.drive(receiver),
        )
        .await?;
    Ok(MuseGlimmerModel {
        thread,
        model_assets_path,
        has_dflash,
        paged_active,
        max_concurrent_sequences,
        context_limits,
        _cache_limit_guard: guards.cache_limit,
        _pool_cache_limit_guard: guards.pool_cache_limit,
    })
}
