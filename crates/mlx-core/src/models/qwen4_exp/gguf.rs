use super::{config::Config, weights::Store};
use crate::utils::gguf::{
    GgufFile, GgufMetaValue, acquire_leased_gguf_assets_sidecar,
    discover_qwen3vl_mmproj_in_dir_with, is_qwen3vl_mmproj_gguf, native_gguf_cache_root,
    write_embedded_gpt2_tokenizer,
};
use napi::{Error, Result};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Fill any unset sampling fields in `defaults` from GGUF `general.sampling.*`
/// metadata (`temp`, `top_k`, `top_p`, `min_p`, `penalty_repeat`).
///
/// Only fills fields that are still `None`, so an explicit
/// `generation_config.json` (when present) always takes precedence.
pub fn fill_generation_defaults(
    m: &HashMap<String, GgufMetaValue>,
    defaults: &mut crate::engine::params::ModelGenerationDefaults,
) {
    let finite_f64 = |key: &str| -> Option<f64> {
        let v = match m.get(key)? {
            GgufMetaValue::Float64(v) => *v,
            GgufMetaValue::Float32(v) => f64::from(*v),
            _ => return None,
        };
        v.is_finite().then_some(v)
    };
    let nonneg_i32 = |key: &str| -> Option<i32> {
        m.get(key)
            .and_then(GgufMetaValue::as_checked_u64)
            .and_then(|v| i32::try_from(v).ok())
    };
    if defaults.temperature.is_none() {
        defaults.temperature = finite_f64("general.sampling.temp").filter(|&v| v >= 0.0);
    }
    if defaults.top_k.is_none() {
        defaults.top_k = nonneg_i32("general.sampling.top_k");
    }
    if defaults.top_p.is_none() {
        defaults.top_p = finite_f64("general.sampling.top_p").filter(|&v| v >= 0.0);
    }
    if defaults.min_p.is_none() {
        defaults.min_p = finite_f64("general.sampling.min_p").filter(|&v| v >= 0.0);
    }
    if defaults.repetition_penalty.is_none() {
        defaults.repetition_penalty =
            finite_f64("general.sampling.penalty_repeat").filter(|&v| v > 0.0);
    }
}

pub fn integers(m: &HashMap<String, GgufMetaValue>, key: &str) -> Result<Vec<u64>> {
    let v = match m.get(key) {
        Some(GgufMetaValue::ArrayU64(v)) => v.clone(),
        Some(GgufMetaValue::ArrayI64(v)) if v.iter().all(|&n| n >= 0) => {
            v.iter().map(|&n| n as u64).collect()
        }
        Some(GgufMetaValue::ArrayU32(v)) => v.iter().map(|&n| n as u64).collect(),
        Some(GgufMetaValue::ArrayI32(v)) if v.iter().all(|&n| n >= 0) => {
            v.iter().map(|&n| n as u64).collect()
        }
        _ => {
            return Err(Error::from_reason(format!(
                "Missing/invalid GGUF integer array {key}"
            )));
        }
    };
    Ok(v)
}
pub fn config(store: &Store) -> Result<Config> {
    let m = &store.metadata;
    let integer = |key: &str| {
        m.get(key)
            .and_then(GgufMetaValue::as_u64)
            .ok_or_else(|| Error::from_reason(format!("Missing GGUF metadata {key}")))
    };
    let mut text = serde_json::Map::new();
    for (hf, gg) in [
        ("hidden_size", "embedding_length"),
        ("num_hidden_layers", "block_count"),
        ("num_attention_heads", "attention.head_count"),
        ("num_key_value_heads", "attention.head_count_kv"),
        ("head_dim", "attention.key_length"),
        ("num_experts", "expert_count"),
        ("num_experts_per_tok", "expert_used_count"),
        ("moe_intermediate_size", "expert_feed_forward_length"),
        (
            "shared_expert_intermediate_size",
            "expert_shared_feed_forward_length",
        ),
        ("linear_num_key_heads", "ssm.group_count"),
        ("linear_num_value_heads", "ssm.time_step_rank"),
        ("linear_key_head_dim", "ssm.state_size"),
        ("linear_conv_kernel_dim", "ssm.conv_kernel"),
        ("hc_count", "hyper_connection.count"),
        ("hc_lowrank", "hyper_connection.low_rank"),
        ("max_position_embeddings", "context_length"),
        ("full_attention_interval", "full_attention_interval"),
        ("indexer_n_heads", "attention.indexer.head_count"),
        ("indexer_head_dim", "attention.indexer.key_length"),
        ("indexer_budget", "attention.indexer.top_k"),
        ("ple_conv_kernel_size", "ple.conv_kernel"),
        ("ngram_size", "ple.ngram_size"),
        ("heads_per_ngram", "ple.heads_per_ngram"),
        ("eos_token_id", "ple.eos_token_id"),
    ] {
        let key = format!("qwen4exp.{gg}");
        let n = integer(&key)?;
        text.insert(hf.into(), json!(n));
    }
    let block_count = integer("qwen4exp.block_count")?;
    let nextn = m
        .get("qwen4exp.nextn_predict_layers")
        .and_then(GgufMetaValue::as_u64)
        .unwrap_or(0);
    if nextn > 1 {
        return Err(Error::from_reason(format!(
            "Unsupported qwen4exp.nextn_predict_layers {nextn}; only 0 or 1 is supported"
        )));
    }
    let trunk_layers = block_count
        .checked_sub(nextn)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::from_reason("Invalid qwen4exp.block_count for inline MTP"))?;
    text.insert("num_hidden_layers".into(), json!(trunk_layers));
    let ratios = integers(m, "qwen4exp.attention.compress_ratios")?;
    let ratio = ratios
        .iter()
        .find(|&&n| n > 0)
        .copied()
        .ok_or_else(|| Error::from_reason("Missing QSA compression ratio"))?;
    let expected_ratio_len = ratios.len() as u64 == block_count
        || (nextn > 0 && store.inline_mtp_block.is_none() && ratios.len() as u64 == trunk_layers);
    if !expected_ratio_len || ratios.iter().any(|&r| r != 0 && r != ratio) {
        return Err(Error::from_reason(
            "Unsupported per-layer QSA compression ratios",
        ));
    }
    if let Some(mtp_block) = store.inline_mtp_block
        && ratios.get(mtp_block).copied() != Some(ratio)
    {
        return Err(Error::from_reason(
            "Inline MTP block must use the model QSA compression ratio",
        ));
    }
    text.insert("indexer_compress_ratio".into(), json!(ratio));
    text.insert(
        "layer_types".into(),
        json!(
            ratios[..trunk_layers as usize]
                .iter()
                .map(|&r| if r == 0 {
                    "linear_attention"
                } else {
                    "full_attention"
                })
                .collect::<Vec<_>>()
        ),
    );
    let vheads = integer("qwen4exp.ssm.time_step_rank")?;
    let inner = m
        .get("qwen4exp.ssm.inner_size")
        .and_then(GgufMetaValue::as_u64)
        .ok_or_else(|| Error::from_reason("Missing SSM inner_size"))?;
    if vheads == 0 || !inner.is_multiple_of(vheads) {
        return Err(Error::from_reason("Invalid SSM inner_size"));
    }
    text.insert("linear_value_head_dim".into(), json!(inner / vheads));
    let eps = m
        .get("qwen4exp.attention.layer_norm_rms_epsilon")
        .and_then(GgufMetaValue::as_f32)
        .ok_or_else(|| Error::from_reason("Missing RMS epsilon"))?;
    text.insert("rms_norm_eps".into(), json!(eps));
    let dims = m
        .get("qwen4exp.rope.dimension_count")
        .and_then(GgufMetaValue::as_u64)
        .ok_or_else(|| Error::from_reason("Missing RoPE dimensions"))?;
    let theta = m
        .get("qwen4exp.rope.freq_base")
        .and_then(GgufMetaValue::as_f32)
        .ok_or_else(|| Error::from_reason("Missing RoPE base"))?;
    let head_dim = integer("qwen4exp.attention.key_length")?;
    if head_dim == 0 {
        return Err(Error::from_reason("Invalid GGUF attention head dimension"));
    }
    let mut rope = json!({"rope_theta":theta,"partial_rotary_factor":dims as f64/head_dim as f64});
    // Real Qwen3.8-Flash-Next GGUFs declare `qwen4exp.rope.dimension_sections`
    // (e.g. `[11, 11, 10, 0]`) for interleaved 3-axis M-RoPE on image tokens.
    if let Ok(sections) = integers(m, "qwen4exp.rope.dimension_sections")
        && sections.len() >= 3
        && sections[..3].iter().any(|&s| s > 0)
    {
        rope["mrope_section"] = json!(&sections[..3]);
        rope["mrope_interleaved"] = json!(true);
    }
    // Splash `GgufImage`: a set `rope.scaling.type` other than `none` is an
    // already scaled target, which `Config::validate` refuses.
    if let Some(scaling) = m
        .get("qwen4exp.rope.scaling.type")
        .and_then(GgufMetaValue::as_str)
        .filter(|scaling| *scaling != "none")
    {
        rope["rope_type"] = json!(scaling);
    }
    text.insert("rope_parameters".into(), rope);
    text.insert(
        "ple_layer_ids".into(),
        json!(
            integers(m, "qwen4exp.ple.layers")?
                .iter()
                .map(|n| n
                    .checked_add(1)
                    .ok_or_else(|| Error::from_reason("PLE layer index overflow")))
                .collect::<Result<Vec<_>>>()?
        ),
    );
    let sizes = integers(m, "qwen4exp.ple.head_vocab_sizes")?;
    text.insert(
        "ngram_vocab_size_base".into(),
        json!(sizes.first().copied().unwrap_or(0)),
    );
    text.insert("split_ngram_parts".into(), json!(1));
    text.insert(
        "ple_embed_dim".into(),
        json!(store.descriptor("per_layer_token_embd.weight")?.width()? * sizes.len()),
    );
    text.insert(
        "vocab_size".into(),
        json!(store.descriptor("token_embd.weight")?.rows()?),
    );
    Config::parse(&json!({"model_type":"qwen4_exp","text_config":Value::Object(text)}))
}

/// Synthesize `{"vision_config": {...}}` from a validated `mmproj-*.gguf` header.
fn build_mmproj_vision_json(
    mmproj_path: &Path,
    header: &GgufFile,
    has_patch_1: bool,
) -> Result<Value> {
    if let Some(deepstack) = header.metadata.get("clip.vision.is_deepstack_layers")
        && !deepstack
            .as_bool_array()
            .is_some_and(|flags| flags.iter().all(|&flag| !flag))
    {
        return Err(Error::from_reason(
            "Unsupported Qwen4 vision mmproj: DeepStack layers are not supported",
        ));
    }

    let get_u64 = |key: &str| header.metadata.get(key).and_then(GgufMetaValue::as_u64);
    let mut vc = serde_json::Map::new();
    for (hf_key, gguf_key) in [
        ("hidden_size", "clip.vision.embedding_length"),
        ("intermediate_size", "clip.vision.feed_forward_length"),
        ("num_heads", "clip.vision.attention.head_count"),
        ("depth", "clip.vision.block_count"),
        ("patch_size", "clip.vision.patch_size"),
        ("spatial_merge_size", "clip.vision.spatial_merge_size"),
        ("out_hidden_size", "clip.vision.projection_dim"),
    ] {
        let value = get_u64(gguf_key).ok_or_else(|| {
            Error::from_reason(format!(
                "Companion vision projector '{}' is missing '{gguf_key}'",
                mmproj_path.display()
            ))
        })?;
        vc.insert(hf_key.to_string(), json!(value));
    }
    if let Some(image_size) = get_u64("clip.vision.image_size") {
        vc.insert("image_size".to_string(), json!(image_size));
    }
    if let Some(temporal_patch_size) = get_u64("clip.vision.temporal_patch_size") {
        vc.insert(
            "temporal_patch_size".to_string(),
            json!(temporal_patch_size),
        );
    } else if has_patch_1 {
        vc.insert("temporal_patch_size".to_string(), json!(2));
    }
    vc.insert("deepstack_visual_indexes".to_string(), json!([]));
    Ok(json!({ "vision_config": Value::Object(vc) }))
}

/// Discover and attach a companion `mmproj-*.gguf` Qwen3-VL vision projector
/// from the model's sibling directory first (logical, then canonical), then
/// its parent directory (logical, then canonical) when the main GGUF shards
/// live in a quantization subfolder (e.g. `UD-Q4_K_XL/`), deduplicating by
/// canonicalized directory path so each physical directory is scanned at most
/// once.
///
/// Optional candidates are validated for payload bounds, vision tensor mapping,
/// patch shape, and `Vision::metadata` geometry BEFORE ranking dtype tiers; any
/// truncated or invalid optional candidate is skipped with a warning so valid
/// lower-tier fallbacks win or text-only loads succeed cleanly (`Ok(Value::Null)`).
pub fn attach_mmproj(weights: &mut Store, config: &Config, model_path: &Path) -> Result<Value> {
    let canonical_model = model_path
        .canonicalize()
        .map_err(|e| Error::from_reason(e.to_string()))?;
    let logical_model = if model_path.is_absolute() {
        model_path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(model_path))
            .unwrap_or_else(|_| model_path.to_path_buf())
    };
    let logical_sibling = logical_model.parent();
    let canonical_sibling = canonical_model.parent();
    let logical_parent = logical_sibling.and_then(Path::parent);
    let canonical_parent = canonical_sibling.and_then(Path::parent);

    // Search sibling directories before parent directories (logical before
    // canonical within each tier), deduplicating by canonical directory path.
    let mut search_dirs: Vec<PathBuf> = Vec::with_capacity(4);
    let mut seen_dirs: HashSet<PathBuf> = HashSet::with_capacity(4);
    for candidate_dir in [
        logical_sibling,
        canonical_sibling,
        logical_parent,
        canonical_parent,
    ]
    .into_iter()
    .flatten()
    {
        if candidate_dir.as_os_str().is_empty() {
            continue;
        }
        let Ok(canon_dir) = candidate_dir.canonicalize() else {
            continue;
        };
        if seen_dirs.insert(canon_dir.clone()) {
            search_dirs.push(canon_dir);
        }
    }

    let expected_dim = config.hidden_size as u64;
    let mut found: Option<(PathBuf, GgufFile)> = None;
    for dir in &search_dirs {
        if std::fs::read_dir(dir).is_err() {
            continue;
        }
        found = discover_qwen3vl_mmproj_in_dir_with(
            dir,
            Some(expected_dim),
            "Qwen4Exp",
            |path, header| {
                if !is_qwen3vl_mmproj_gguf(header, Some(expected_dim)) {
                    return Err(Error::from_reason(format!(
                        "Companion vision projector '{}' failed Qwen4Exp mmproj validation",
                        path.display()
                    )));
                }
                let prepared = weights.prepare_gguf_vision(path, header)?;
                let has_patch_1 = prepared
                    .iter()
                    .any(|(k, _)| k == "visual.patch_embed.proj.weight.1");
                let raw = build_mmproj_vision_json(path, header, has_patch_1)?;
                let visual_refs: Vec<(&str, &super::weights::Tensor)> =
                    prepared.iter().map(|(k, t)| (k.as_str(), t)).collect();
                super::media::Vision::validate_metadata_entries(&raw, &visual_refs, config)?;
                Ok(())
            },
        )?;
        if found.is_some() {
            break;
        }
    }
    let Some((mmproj_path, header)) = found else {
        return Ok(Value::Null);
    };

    let prepared = weights.prepare_gguf_vision(&mmproj_path, &header)?;
    let has_patch_1 = prepared
        .iter()
        .any(|(k, _)| k == "visual.patch_embed.proj.weight.1");
    let raw = build_mmproj_vision_json(&mmproj_path, &header, has_patch_1)?;
    let visual_refs: Vec<(&str, &super::weights::Tensor)> =
        prepared.iter().map(|(k, t)| (k.as_str(), t)).collect();
    super::media::Vision::validate_metadata_entries(&raw, &visual_refs, config)?;
    weights.insert_gguf_vision(prepared)?;

    tracing::info!(
        "Qwen4Exp: attached companion vision mmproj '{}'",
        mmproj_path.display()
    );
    Ok(raw)
}

/// Tokenizer-only assets in the application cache; the checkpoint stays read-only.
pub fn assets(first: &Path, store: &Store, c: &Config) -> Result<PathBuf> {
    assets_in(first, store, c, &native_gguf_cache_root()?)
}

pub fn assets_in(first: &Path, store: &Store, c: &Config, root: &Path) -> Result<PathBuf> {
    acquire_leased_gguf_assets_sidecar(first, root, |temp| {
        if !write_embedded_gpt2_tokenizer(&store.metadata, temp)? {
            return Err(Error::from_reason(
                "GGUF lacks a supported embedded tokenizer",
            ));
        }
        std::fs::write(
            temp.join("config.json"),
            serde_json::to_vec_pretty(&json!({"model_type":"qwen4_exp","text_config":c}))
                .map_err(|e| Error::from_reason(e.to_string()))?,
        )
        .map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(())
    })
}
