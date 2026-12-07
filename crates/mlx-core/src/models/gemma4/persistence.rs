use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use napi::bindgen_prelude::*;
use serde_json::Value;
use tracing::{info, warn};

use crate::array::{DType, MxArray};
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard, resolve_persist_cold};
use crate::engine::checkpoint_source::{CheckpointSource, GGUF_SOURCE_FILE};
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, KeyRule, RenameSpec, WRAPPER_STRIP_PREFIXES,
    apply_rename_spec, cast_f32_tensors_to_bf16, dequant_fp8_weights, get_config_bool,
    get_config_f64, get_config_i32, load_all_safetensors, load_checkpoint, load_gguf_preload,
    params_weight_bytes, parse_generation_defaults, prewarm_checkpoint_pages,
    register_loaded_weights_and_pool, spawn_loaded_model_thread,
};
use crate::models::paged_config::PagedCacheConfig;
use crate::models::quant_dispatch::{
    PlainFp8Residency, QlBuildSpec, QlTiling, QslBuildSpec, QslFp8Policy, QslSym8Policy, build_ql,
    build_qsl, default_per_layer_quant, defer_plain_fp8_materialization,
    ensure_affine_biases_present, ensure_dense_weight_floating, kquant_mode_params_for_scales,
    load_quant_settings_from_disk, merge_per_layer, resolve_default_mode,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE,
    PerLayerMode, PerLayerQuant, QuantizedLinear, QuantizedSwitchLinear, is_mxfp8_checkpoint,
    is_quantized_checkpoint, mixed_affine_qmv_enabled, release_tiled_kquant_sources,
};
use crate::tokenizer::Qwen3Tokenizer;
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf_import::{PreloadInput, plan_dense_row_shards};

use super::config::Gemma4Config;
use super::model::{Gemma4Draft, Gemma4Inner, Gemma4Model, warmup_forward};

/// Conventional in-checkpoint location for an external Gemma4 speculative
/// draft. Keeping the draft in a subdirectory avoids colliding with the
/// target's `config.json` / safetensors while making the combined checkpoint
/// self-contained and portable.
pub const EMBEDDED_DRAFT_DIR: &str = "draft";

/// Test-only re-export of `mixed_affine_qmv_enabled` for moved persistence tests.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn mixed_affine_qmv_enabled_for_test() -> bool {
    mixed_affine_qmv_enabled()
}

/// Resolve the draft checkpoint attached to `model_path`.
///
/// An explicit API option always wins. Otherwise `<model_path>/draft/` is
/// discovered automatically. A present non-directory is rejected loudly:
/// silently ignoring a malformed combined checkpoint would unexpectedly run
/// autoregressive decoding instead of the requested speculative path.
pub fn resolve_draft_model_path(
    model_path: &Path,
    explicit_draft_model_path: Option<&str>,
) -> Result<Option<PathBuf>> {
    if let Some(explicit) = explicit_draft_model_path {
        return Ok(Some(PathBuf::from(explicit)));
    }

    let embedded = model_path.join(EMBEDDED_DRAFT_DIR);
    match fs::metadata(&embedded) {
        Ok(metadata) if metadata.is_dir() => Ok(Some(embedded)),
        Ok(_) => Err(Error::from_reason(format!(
            "Embedded Gemma4 draft path {} exists but is not a directory",
            embedded.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::from_reason(format!(
            "Failed to inspect embedded Gemma4 draft path {}: {error}",
            embedded.display()
        ))),
    }
}

// Quantization-block parsing now lives in `crate::models::quant_dispatch`,
// shared with qwen3_5 / qwen3_5_moe. `load_quant_settings_from_disk` returns
// `(bits, group_size, top_level_mode, per_layer_overrides)` in one read.

/// Merge per-layer quant overrides written under split MoE expert prefixes
/// (`layers.N.experts.switch_glu.{gate_proj,up_proj,down_proj}`) into the
/// fused prefixes the load-time tensor fusion produces
/// (`layers.N.experts.{gate_up_proj,down_proj}`).
///
/// Conversion emits overrides under the split names (mlx-lm gemma4_text
/// sanitize convention), but the load path fuses `switch_glu.gate_proj` +
/// `switch_glu.up_proj` into `experts.gate_up_proj` and renames
/// `switch_glu.down_proj` to `experts.down_proj` before `try_build_qsl`
/// looks up the override. Without this synthesis the load-time lookups
/// miss for mixed-mode checkpoints and the experts fall back to the
/// top-level default builder.
pub fn merge_split_experts_into_fused(
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    num_layers: usize,
) {
    for i in 0..num_layers {
        let base = format!("layers.{i}.experts");
        let gate_key = format!("{base}.switch_glu.gate_proj");
        let up_key = format!("{base}.switch_glu.up_proj");
        let down_key = format!("{base}.switch_glu.down_proj");
        let fused_gate_up = format!("{base}.gate_up_proj");
        let fused_down = format!("{base}.down_proj");

        let gate = per_layer_quant.get(&gate_key).copied();
        let up = per_layer_quant.get(&up_key).copied();
        if let Some(merged) = merge_per_layer(
            gate.as_ref(),
            up.as_ref(),
            &fused_gate_up,
            "gate_proj",
            "up_proj",
        ) {
            per_layer_quant.insert(fused_gate_up, merged);
        }

        if let Some(down) = per_layer_quant.get(&down_key).copied() {
            per_layer_quant.insert(fused_down, down);
        }
    }
}

/// Parsed model config plus load-only metadata that must not leak into the
/// public/NAPI [`Gemma4Config`] surface.
pub struct ParsedGemma4Config {
    pub config: Gemma4Config,
    /// True only when the nested text config explicitly declares BF16. A
    /// top-level dtype is deliberately insufficient: unified checkpoints may
    /// give their text and media towers different activation dtypes.
    pub text_config_explicitly_bfloat16: bool,
    pub symmetric_zero_points: crate::models::quant_dispatch::SymmetricZeroPoints,
}

/// Parse config.json into Gemma4Config plus load-only metadata.
///
/// Handles the nested `text_config` structure used by HuggingFace Gemma4 models.
/// RoPE parameters are nested under `text_config.rope_parameters.{full_attention,sliding_attention}`.
/// Layer types are an explicit array `text_config.layer_types`.
pub fn parse_config_with_load_metadata(model_path: &Path) -> Result<ParsedGemma4Config> {
    let config_path = model_path.join("config.json");
    let raw_str = fs::read_to_string(&config_path)
        .map_err(|e| Error::from_reason(format!("Failed to read config.json: {}", e)))?;
    let raw: Value = serde_json::from_str(&raw_str)
        .map_err(|e| Error::from_reason(format!("Failed to parse config.json: {}", e)))?;
    let paged = PagedCacheConfig::from_raw_json(&raw);

    // Gemma4 HF configs wrap text params in a `text_config` sub-dict
    let text_cfg = raw.get("text_config");
    let text_config_explicitly_bfloat16 = text_cfg
        .and_then(|text| {
            // `dtype` is the current Transformers spelling; `torch_dtype` is
            // the legacy fallback. Do not let a stale legacy value override an
            // explicitly different current dtype.
            text.get("dtype")
                .or_else(|| text.get("torch_dtype"))
                .and_then(Value::as_str)
        })
        .is_some_and(|dtype| dtype.eq_ignore_ascii_case("bfloat16"));

    // Unified multimodal checkpoint: `model_type == "gemma4_unified"` or the
    // unified conditional-generation architecture. The text decoder is shared
    // with the dense `gemma4` family; this flag drives the load-time skip of
    // the vision/audio embedder weights the unified checkpoint carries.
    let is_unified = raw.get("model_type").and_then(|v| v.as_str()) == Some("gemma4_unified")
        || raw
            .get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            == Some("Gemma4UnifiedForConditionalGeneration");

    // Audio is enabled ONLY for a unified checkpoint whose `audio_config` is a
    // real (non-null) sub-dict. Keying on mere key-presence regresses every
    // non-unified gemma4: E2B ships a LEGACY mel `audio_config` dict (model_type
    // `gemma4`) and 26B/31B ship `audio_config: null` — both yield
    // `get("audio_config").is_some() == true`, which would wrongly keep+require
    // `embed_audio.*` and break their loads. Gate on `is_unified` + non-null.
    let has_audio = is_unified && raw.get("audio_config").is_some_and(|ac| !ac.is_null());

    // `text_config.use_bidirectional_attention` (unified: "vision"). Parsed for
    // a stable struct surface; the text-only decode path does not read it.
    let use_bidirectional_attention = text_cfg
        .and_then(|tc| tc.get("use_bidirectional_attention"))
        .and_then(|v| v.as_str())
        .map(String::from);

    // Helper to read EOS token IDs (can be int or array)
    let eos_token_ids = if let Some(tc) = text_cfg {
        parse_eos_token_ids(&tc["eos_token_id"])
    } else {
        parse_eos_token_ids(&raw["eos_token_id"])
    };

    // Parse layer_types array from text_config
    let layer_types = parse_layer_types(
        &raw,
        text_cfg,
        get_config_i32(&raw, text_cfg, &["num_hidden_layers"], 35),
    );

    // Parse RoPE parameters from nested `rope_parameters` structure.
    // Structure: text_config.rope_parameters.full_attention.{rope_theta, partial_rotary_factor}
    //            text_config.rope_parameters.sliding_attention.{rope_theta}
    let rope_params = text_cfg
        .and_then(|tc| tc.get("rope_parameters"))
        .or_else(|| raw.get("rope_parameters"));
    let (rope_theta, rope_local_base_freq, partial_rotary_factor) =
        parse_rope_parameters(rope_params);

    let head_dim = get_config_i32(&raw, text_cfg, &["head_dim"], 256);

    // Detect PLE: requires BOTH hidden_size_per_layer_input > 0 AND vocab_size_per_layer_input > 0.
    // The 26B model has vocab_size_per_layer_input=262144 but hidden_size_per_layer_input=0,
    // so PLE must NOT be enabled for it.
    let vocab_size_per_layer_input = {
        let v = get_config_i32(&raw, text_cfg, &["vocab_size_per_layer_input"], -1);
        if v > 0 { Some(v) } else { None }
    };
    let hidden_size_per_layer_input = {
        let v = get_config_i32(&raw, text_cfg, &["hidden_size_per_layer_input"], -1);
        if v > 0 { Some(v) } else { None }
    };
    let per_layer_input_embeds =
        hidden_size_per_layer_input.is_some() && vocab_size_per_layer_input.is_some();

    // num_global_key_value_heads: may be null in config (E2B), meaning global layers
    // use the same num_kv_heads as sliding but with global_head_dim
    let global_num_key_value_heads = {
        let v = get_config_i32(&raw, text_cfg, &["num_global_key_value_heads"], -1);
        if v > 0 { Some(v) } else { None }
    };

    let config = Gemma4Config {
        vocab_size: get_config_i32(&raw, text_cfg, &["vocab_size"], 262144),
        hidden_size: get_config_i32(&raw, text_cfg, &["hidden_size"], 2560),
        num_hidden_layers: get_config_i32(&raw, text_cfg, &["num_hidden_layers"], 42),
        num_attention_heads: get_config_i32(&raw, text_cfg, &["num_attention_heads"], 8),
        num_key_value_heads: get_config_i32(&raw, text_cfg, &["num_key_value_heads"], 2),
        head_dim,
        intermediate_size: get_config_i32(&raw, text_cfg, &["intermediate_size"], 10240),
        rms_norm_eps: get_config_f64(&raw, text_cfg, &["rms_norm_eps"], 1e-6),
        tie_word_embeddings: get_config_bool(&raw, text_cfg, &["tie_word_embeddings"], true),
        max_position_embeddings: get_config_i32(
            &raw,
            text_cfg,
            &["max_position_embeddings"],
            131072,
        ),
        sliding_window: get_config_i32(&raw, text_cfg, &["sliding_window"], 512),
        layer_types,
        rope_theta,
        rope_local_base_freq,
        partial_rotary_factor,
        global_num_key_value_heads,
        global_head_dim: {
            let v = get_config_i32(&raw, text_cfg, &["global_head_dim"], -1);
            if v > 0 { Some(v) } else { None }
        },
        // HF config uses `attention_k_eq_v` (not `k_is_v`)
        attention_k_eq_v: get_config_bool(&raw, text_cfg, &["attention_k_eq_v"], false),
        is_unified,
        use_bidirectional_attention,
        final_logit_softcapping: {
            let v = get_config_f64(&raw, text_cfg, &["final_logit_softcapping"], 0.0);
            if v > 0.0 { Some(v) } else { None }
        },
        per_layer_input_embeds,
        hidden_size_per_layer_input,
        vocab_size_per_layer_input,
        pad_token_id: get_config_i32(&raw, text_cfg, &["pad_token_id"], 0),
        eos_token_ids,
        bos_token_id: get_config_i32(&raw, text_cfg, &["bos_token_id"], 2),
        attention_bias: get_config_bool(&raw, text_cfg, &["attention_bias"], false),
        use_double_wide_mlp: get_config_bool(&raw, text_cfg, &["use_double_wide_mlp"], true),
        num_kv_shared_layers: {
            let v = get_config_i32(&raw, text_cfg, &["num_kv_shared_layers"], -1);
            if v > 0 { Some(v) } else { None }
        },
        // Sampling defaults (populated from generation_config.json in load_from_dir)
        default_temperature: None,
        default_top_k: None,
        default_top_p: None,

        // MoE fields
        enable_moe_block: get_config_bool(&raw, text_cfg, &["enable_moe_block"], false),
        num_experts: {
            let v = get_config_i32(&raw, text_cfg, &["num_experts"], -1);
            if v > 0 { Some(v) } else { None }
        },
        top_k_experts: {
            let v = get_config_i32(&raw, text_cfg, &["top_k_experts"], -1);
            if v > 0 { Some(v) } else { None }
        },
        moe_intermediate_size: {
            let v = get_config_i32(&raw, text_cfg, &["moe_intermediate_size"], -1);
            if v > 0 { Some(v) } else { None }
        },

        // Vision fields — only present when config.json contains a vision_config sub-dict.
        // The unified checkpoint's `vision_config` has a different (non-SigLIP) shape that
        // the dense `Gemma4VisionConfig` parser would mis-read and wrongly enable a vision
        // tower for, so we leave it unset and load the unified model as text-only.
        vision_config: if is_unified {
            None
        } else {
            raw.get("vision_config")
                .map(super::vision_config::Gemma4VisionConfig::from_json)
        },
        // The unified checkpoint's encoder-free vision path is parsed from the
        // same `vision_config` sub-dict, but into its own struct so the SigLIP
        // parser above stays untouched for the dense gemma4 family.
        unified_vision_config: if is_unified {
            raw.get("vision_config")
                .map(super::unified_vision_config::UnifiedVisionConfig::from_json)
        } else {
            None
        },
        image_token_id: raw
            .get("image_token_id")
            .and_then(|v| v.as_i64())
            .map(|v| v as i32),
        boi_token_id: raw
            .get("boi_token_id")
            .and_then(|v| v.as_i64())
            .map(|v| v as i32),
        eoi_token_id: raw
            .get("eoi_token_id")
            .and_then(|v| v.as_i64())
            .map(|v| v as i32),
        vision_soft_tokens_per_image: raw
            .get("vision_soft_tokens_per_image")
            .and_then(|v| v.as_i64())
            .map(|v| v as i32),

        // Audio fields — gated on `has_audio` (unified + non-null `audio_config`)
        // so every non-unified gemma4 stays inert (all None), even when it carries
        // a legacy or null `audio_config`.
        has_audio,
        audio_token_id: if has_audio {
            raw.get("audio_token_id")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
        } else {
            None
        },
        boa_token_id: if has_audio {
            raw.get("boa_token_id")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
        } else {
            None
        },
        // The end-of-audio token is stored under `eoa_token_index` but is a real
        // appended token id (parallel to `eoi_token_id`).
        eoa_token_id: if has_audio {
            raw.get("eoa_token_index")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
        } else {
            None
        },
        audio_samples_per_token: if has_audio {
            raw.get("audio_config")
                .and_then(|ac| ac.get("audio_samples_per_token"))
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
        } else {
            None
        },

        // Preserve absent options for the model's load-time defaults.
        paged_cache_memory_mb: paged.paged_cache_memory_mb,
        paged_block_size: paged.paged_block_size,
        use_block_paged_cache: paged.use_block_paged_cache,
        persist_paged_cache: paged.persist_paged_cache,
    };

    Ok(ParsedGemma4Config {
        config,
        text_config_explicitly_bfloat16,
        symmetric_zero_points: if raw_str.contains("symmetric_zero_point") {
            crate::models::quant_dispatch::parse_symmetric_zero_points(
                crate::models::quant_dispatch::select_quantization_block(&raw)?,
                32,
            )?
        } else {
            Default::default()
        },
    })
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_config(model_path: &Path) -> Result<Gemma4Config> {
    Ok(parse_config_with_load_metadata(model_path)?.config)
}

/// Whether the config's declared media makes the converted GGUF companion a
/// load-time REQUIREMENT. Only the unified encoder-free stacks do: their
/// weights live exclusively in `vision.safetensors`, so an absent companion
/// is a preflight error rather than a text-only degrade.
fn requires_unified_media(config: &Gemma4Config) -> bool {
    config.is_unified && (config.unified_vision_config.is_some() || config.has_audio)
}

/// Whether this checkpoint may read the converted GGUF media sidecar.
///
/// `vision.safetensors` contains the unified model's encoder-free vision and
/// audio projection tensors, or — for a plain `vision_config` paired with a
/// `gemma4v` mmproj — the SigLIP tower. Gate loading on the parsed media
/// capabilities, not merely `model_type`, so a text-only unified config and
/// every plain Gemma checkpoint retain the existing main-checkpoint-only
/// behavior; the append is a no-op when no sidecar was produced.
pub fn should_load_media_sidecar(config: &Gemma4Config) -> bool {
    requires_unified_media(config) || config.vision_config.is_some()
}

/// Use the runtime's parsed capabilities for GGUF companion preflight too.
/// Plain Gemma's legacy audio settings and SigLIP config do not require the
/// unified media sidecar; either unified family marker enables its media gate.
/// The gemma4v tower is deliberately NOT a requirement here — see
/// `native_gguf_declares_vision_tower`.
pub fn native_gguf_requires_media(model_path: &Path) -> Result<bool> {
    let parsed = parse_config_with_load_metadata(model_path)?;
    Ok(requires_unified_media(&parsed.config))
}

/// Whether the config declares the standard SigLIP vision tower — the shape a
/// `gemma4v` mmproj fills. Unlike `native_gguf_requires_media` this pairs
/// opportunistically in the native prepare: the companion converts when
/// present and the checkpoint degrades to text-only when absent, matching the
/// presence-gated contract on `validate_required_weights`.
pub fn native_gguf_declares_vision_tower(model_path: &Path) -> Result<bool> {
    let parsed = parse_config_with_load_metadata(model_path)?;
    Ok(parsed.config.vision_config.is_some())
}

/// Parse `layer_types` array from config.
/// Returns a Vec of "sliding_attention" or "full_attention" strings.
///
/// If `layer_types` is absent or empty, synthesizes the mlx-lm default pattern:
/// `(sliding_window_pattern - 1)` sliding layers followed by 1 full attention layer,
/// repeating to fill `num_hidden_layers`. Default `sliding_window_pattern` = 5,
/// giving 4 sliding + 1 full per cycle. Matches mlx-lm gemma4_text.py __post_init__.
fn parse_layer_types(raw: &Value, text_cfg: Option<&Value>, num_layers: i32) -> Vec<String> {
    let arr = text_cfg
        .and_then(|tc| tc.get("layer_types"))
        .or_else(|| raw.get("layer_types"));
    if let Some(Value::Array(items)) = arr {
        let types: Vec<String> = items
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        if types.len() >= num_layers as usize {
            return types;
        }
    }
    // Synthesize mlx-lm default: sliding_window_pattern controls the cycle length.
    // Pattern = (swp-1) sliding + 1 full, repeated to fill num_layers.
    // Matches mlx-lm gemma4_text.py ModelArgs.__post_init__
    let swp = get_config_i32(raw, text_cfg, &["sliding_window_pattern"], 5) as usize;
    let n = num_layers as usize;
    let mut pattern: Vec<String> = Vec::with_capacity(swp);
    for _ in 0..swp.saturating_sub(1) {
        pattern.push("sliding_attention".to_string());
    }
    pattern.push("full_attention".to_string());
    // Tile the pattern to cover all layers
    (0..n).map(|i| pattern[i % pattern.len()].clone()).collect()
}

/// Parse nested RoPE parameters from `rope_parameters` object.
///
/// Expected structure:
/// ```json
/// {
///   "full_attention": { "rope_theta": 1000000.0, "partial_rotary_factor": 0.25, ... },
///   "sliding_attention": { "rope_theta": 10000.0, ... }
/// }
/// ```
///
/// Returns (rope_theta_global, rope_theta_sliding, partial_rotary_factor).
fn parse_rope_parameters(rope_params: Option<&Value>) -> (f64, f64, f64) {
    let default_global_theta = 1_000_000.0;
    let default_sliding_theta = 10_000.0;
    let default_partial_rotary = 0.25;

    let Some(rp) = rope_params else {
        return (
            default_global_theta,
            default_sliding_theta,
            default_partial_rotary,
        );
    };

    let global_theta = rp
        .get("full_attention")
        .and_then(|fa| fa.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or(default_global_theta);

    let sliding_theta = rp
        .get("sliding_attention")
        .and_then(|sa| sa.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or(default_sliding_theta);

    let partial_rotary = rp
        .get("full_attention")
        .and_then(|fa| fa.get("partial_rotary_factor"))
        .and_then(|v| v.as_f64())
        .unwrap_or(default_partial_rotary);

    (global_theta, sliding_theta, partial_rotary)
}

fn parse_eos_token_ids(value: &Value) -> Vec<i32> {
    if let Some(arr) = value.as_array() {
        arr.iter()
            .filter_map(|v| v.as_i64().map(|i| i as i32))
            .collect()
    } else if let Some(id) = value.as_i64() {
        vec![id as i32]
    } else {
        vec![1]
    }
}

/// Validate that critical weights are present after sanitization.
///
/// Exhaustively checks embed_tokens, final norm, and per-layer attention + MLP weights,
/// including o_proj, up_proj, down_proj, all 4 norms, v_proj (when !k_eq_v),
/// PLE components (when enabled), and MoE weights (when enabled).
///
/// Quantized variants are NOT special-cased: every quant format this loader
/// understands (affine, mxfp4/mxfp8, nvfp4, sym8) stores its payload under
/// the SAME `.weight` key (packed Uint32 / fp8 / int8) with `.scales` as a
/// SIDECAR, so a well-formed quantized group always carries the `.weight`
/// key too. The old `has()` accepted a lone `.scales` as satisfying a
/// required `.weight`, which let a scales-only (stripped `.weight`) group
/// pass validation — every quant builder then returned `None`, the dense
/// branch found no `.weight` to load, and the model silently kept its
/// constructor-RANDOM weights.
/// Whether `key` belongs to one of the vision stacks a Gemma4 checkpoint can
/// carry: the SigLIP tower, the unified encoder-free embedder, and the
/// multimodal projection they share. The same prefixes `sanitize_weights`
/// drops for a text-only config.
fn is_gemma4_vision_weight_key(key: &str) -> bool {
    key.starts_with("vision_tower.")
        || key.starts_with("vision_encoder.")
        || key.starts_with("vision_embedder.")
        || key.starts_with("multi_modal_projector.")
        || key.starts_with("embed_vision.")
}

/// `ple_sharded`: the PLE table arrived as row shards beside `params`.
pub fn validate_required_weights(
    params: &HashMap<String, MxArray>,
    config: &Gemma4Config,
    ple_sharded: bool,
) -> Result<()> {
    let has = |key: &str| -> bool { params.contains_key(key) };

    // Model-level weights
    if !has("embed_tokens.weight") {
        return Err(Error::from_reason(
            "Missing required weight: embed_tokens.weight",
        ));
    }
    if !has("norm.weight") {
        return Err(Error::from_reason("Missing required weight: norm.weight"));
    }
    if config.per_layer_input_embeds {
        for key in [
            "embed_tokens_per_layer.weight",
            "per_layer_model_projection.weight",
            "per_layer_projection_norm.weight",
        ] {
            if !has(key) && !(ple_sharded && key == PLE_EMBED_KEY) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {key}"
                )));
            }
        }
    }

    // Per-layer required weights
    for i in 0..config.num_hidden_layers as usize {
        let prefix = format!("layers.{}", i);
        let attn = format!("{}.self_attn", prefix);
        let mlp = format!("{}.mlp", prefix);

        // Q/O projections are always required. KV-shared layers reuse both K
        // and V from an earlier anchor and legitimately omit their own
        // projections from the checkpoint.
        let attn_keys = [
            format!("{}.q_proj.weight", attn),
            format!("{}.o_proj.weight", attn),
        ];
        for key in &attn_keys {
            if !has(key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        let is_kv_shared = config.is_kv_shared_layer(i);
        if !is_kv_shared {
            let key = format!("{}.k_proj.weight", attn);
            if !has(&key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        // v_proj is required only when the layer owns its KV and does not use
        // K=V sharing within the attention projection itself.
        let layer_k_eq_v = config.attention_k_eq_v && config.is_global_layer(i);
        if !is_kv_shared && !layer_k_eq_v {
            let key = format!("{}.v_proj.weight", attn);
            if !has(&key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        // Q norm always required. K norm only for non-shared layers: KV-shared
        // layers reuse the anchor layer's K (and its k_norm), so the checkpoint
        // legitimately ships no k_norm.weight for them.
        let mut required_norms: Vec<&str> = vec!["q_norm.weight"];
        if !config.is_kv_shared_layer(i) {
            required_norms.push("k_norm.weight");
        }
        for norm in &required_norms {
            let key = format!("{}.{}", attn, norm);
            if !has(&key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        // layer_scalar (buffer — no .weight suffix)
        let scalar_key = format!("{}.layer_scalar", prefix);
        if !params.contains_key(&scalar_key) {
            return Err(Error::from_reason(format!(
                "Missing required weight: {}",
                scalar_key
            )));
        }

        // Dense MLP always required (even with MoE, runs in parallel)
        let mlp_keys = [
            format!("{}.gate_proj.weight", mlp),
            format!("{}.up_proj.weight", mlp),
            format!("{}.down_proj.weight", mlp),
        ];
        for key in &mlp_keys {
            if !has(key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        // All 4 layer norms
        let norm_keys = [
            format!("{}.input_layernorm.weight", prefix),
            format!("{}.post_attention_layernorm.weight", prefix),
            format!("{}.pre_feedforward_layernorm.weight", prefix),
            format!("{}.post_feedforward_layernorm.weight", prefix),
        ];
        for key in &norm_keys {
            if !has(key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        if config.per_layer_input_embeds {
            for suffix in [
                "per_layer_input_gate.weight",
                "per_layer_projection.weight",
                "post_per_layer_input_norm.weight",
            ] {
                let key = format!("{prefix}.{suffix}");
                if !has(&key) {
                    return Err(Error::from_reason(format!(
                        "Missing required weight: {key}"
                    )));
                }
            }
        }

        // MoE weights when enabled — accept both HF and mlx-lm key formats
        if config.enable_moe_block {
            // Router projection is always the same
            if !has(&format!("{}.router.proj.weight", prefix)) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}.router.proj.weight",
                    prefix
                )));
            }
            // Expert weights: HF fused OR mlx-lm split format
            // HF uses bare keys (experts.gate_up_proj), mlx-lm uses .weight suffix.
            // Quantized groups carry the (packed) `.weight` key too, so the
            // strict `has()` covers them.
            let has_fused_bare = params.contains_key(&format!("{}.experts.gate_up_proj", prefix))
                && params.contains_key(&format!("{}.experts.down_proj", prefix));
            let has_fused_weight = has(&format!("{}.experts.gate_up_proj.weight", prefix))
                && has(&format!("{}.experts.down_proj.weight", prefix));
            let has_fused = has_fused_bare || has_fused_weight;
            let has_split = has(&format!("{}.experts.switch_glu.gate_proj.weight", prefix))
                && has(&format!("{}.experts.switch_glu.up_proj.weight", prefix))
                && has(&format!("{}.experts.switch_glu.down_proj.weight", prefix));
            if !has_fused && !has_split {
                return Err(Error::from_reason(format!(
                    "Missing MoE expert weights for layer {} (expected fused gate_up_proj+down_proj or split switch_glu.{{gate,up,down}}_proj.weight)",
                    i
                )));
            }
            // router.scale (buffer — no .weight suffix)
            let router_scale_key = format!("{}.router.scale", prefix);
            if !params.contains_key(&router_scale_key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    router_scale_key
                )));
            }
        }
    }

    // Untied lm_head always ships with a .weight key (dense or quantized-packed).
    // A checkpoint that carries only .scales/.biases but no .weight would silently
    // keep constructor-random weights — catch it here.
    if !config.tie_word_embeddings && !has("lm_head.weight") {
        return Err(Error::from_reason(
            "Missing required weight: lm_head.weight",
        ));
    }

    // Standard SigLIP vision tower. `sanitize_weights` removes a leading
    // `model.` and normalizes the checkpoint's `*.linear.weight` names to
    // `*.weight`, so these are the exact keys consumed by
    // `apply_vision_weights`. That apply path installs every tensor only when
    // present; without a fail-closed check, a truncated vision shard leaves
    // constructor-initialized projections/norms (or unbounded clipping) while
    // the language model still loads successfully.
    //
    // Required only when the checkpoint actually ships a vision stack. A config
    // that DECLARES the SigLIP tower over a text-only file is the normal shape
    // of the Unsloth UD GGUF repos — their `config.json` keeps `vision_config`
    // (and `image_token_id`) while the GGUF carries text tensors only, and the
    // `gemma4v` mmproj that could fill the tower pairs opportunistically: it
    // converts when present beside the text GGUF and the load degrades to
    // text-only when it is absent. The dense Qwen3.5 loader resolves the same
    // situation by tensor presence: `has_vision` is
    // `raw_params.keys().any(strip_qwen35_vision_weight_prefix)` in
    // `qwen3_5/persistence.rs:2076`, and a checkpoint without vision tensors
    // simply loads text-only. Demanding the tower here would reject a load the
    // dense family accepts.
    //
    // The unified media paths stay unconditionally required: their companion is
    // resolved up front by `native_gguf_requires_media` + the native prepare
    // preflight, so an absent sidecar there is a real error, not a text-only
    // file.
    let vision_weights_present = params.keys().any(|key| is_gemma4_vision_weight_key(key));
    if let (Some(vc), true) = (config.vision_config.as_ref(), vision_weights_present) {
        for key in [
            "vision_tower.patch_embedder.input_proj.weight",
            "vision_tower.patch_embedder.position_embedding_table",
        ] {
            if !has(key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        for i in 0..vc.num_hidden_layers as usize {
            let prefix = format!("vision_tower.encoder.layers.{}", i);

            // All seven vision projections are dense ClippableLinear weights.
            // When clipping is enabled, all four scalar bounds are semantic
            // checkpoint state; a partial group is ignored by the apply path,
            // so require the complete group here.
            for projection in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let projection = format!("{}.{}", prefix, projection);
                let weight_key = format!("{}.weight", projection);
                if !has(&weight_key) {
                    return Err(Error::from_reason(format!(
                        "Missing required weight: {}",
                        weight_key
                    )));
                }

                if vc.use_clipped_linears {
                    for bound in ["input_min", "input_max", "output_min", "output_max"] {
                        let key = format!("{}.{}", projection, bound);
                        if !has(&key) {
                            return Err(Error::from_reason(format!(
                                "Missing required weight: {}",
                                key
                            )));
                        }
                    }
                }
            }

            // Q/K use learned VisionRMSNorm scales; V and the multimodal
            // pre-projection norm are parameter-free.
            for norm in [
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                let key = format!("{}.{}", prefix, norm);
                if !has(&key) {
                    return Err(Error::from_reason(format!(
                        "Missing required weight: {}",
                        key
                    )));
                }
            }
        }

        if vc.standardize {
            for key in ["vision_tower.std_bias", "vision_tower.std_scale"] {
                if !has(key) {
                    return Err(Error::from_reason(format!(
                        "Missing required weight: {}",
                        key
                    )));
                }
            }
        }

        // Dense and supported affine-quantized projections both carry the
        // payload under `.weight`. `.scales` selects the quantized apply path;
        // `.biases` is optional there, so neither sidecar is universally
        // required by this presence validator.
        if !has("embed_vision.embedding_projection.weight") {
            return Err(Error::from_reason(
                "Missing required weight: embed_vision.embedding_projection.weight",
            ));
        }
    }

    // Unified encoder-free vision embedder. When the checkpoint declares a
    // unified vision config, the loader (`apply_unified_vision_embedder_weights`
    // + `apply_embed_vision_projection`) installs each tensor only `if let
    // Some(...)`, so a missing key silently keeps the constructor default
    // (pos_embedding stays mx.zeros, LayerNorms/Linear stay constructor-init).
    // That loads "successfully" with random/zero vision weights → coherent-looking
    // but image-WRONG output. Fail closed here, on the same load path that already
    // validates the text weights, before any apply runs.
    //
    // The real `gemma-4-12b-it` checkpoint ships patch_dense and all three
    // LayerNorms (patch_ln1/patch_ln2/pos_norm) with BOTH `.weight` and `.bias`,
    // plus a single `vision_embedder.pos_embedding` tensor.
    if config.unified_vision_config.is_some() {
        let vision_keys = [
            "vision_embedder.patch_ln1.weight",
            "vision_embedder.patch_ln1.bias",
            "vision_embedder.patch_ln2.weight",
            "vision_embedder.patch_ln2.bias",
            "vision_embedder.pos_norm.weight",
            "vision_embedder.pos_norm.bias",
            "vision_embedder.patch_dense.weight",
            "vision_embedder.patch_dense.bias",
            "vision_embedder.pos_embedding",
        ];
        for key in &vision_keys {
            if !has(key) {
                return Err(Error::from_reason(format!(
                    "Missing required weight: {}",
                    key
                )));
            }
        }

        // embed_vision.embedding_projection: a dense group ships `.weight`; an
        // affine-quantized group ships `.weight` (packed) + `.scales`. Either
        // way the `.weight` key must be present — a scales-only group (stripped
        // `.weight`) would otherwise load as constructor-random weights, like
        // the lm_head check above.
        if !has("embed_vision.embedding_projection.weight") {
            return Err(Error::from_reason(
                "Missing required weight: embed_vision.embedding_projection.weight",
            ));
        }
    }

    // Encoder-free audio projection. Same fail-closed contract as the vision
    // embedder above: the loader installs `embed_audio.*` only `if let Some`, so
    // a missing key would silently keep the constructor-random Linear and emit
    // coherent-but-audio-WRONG output. Require the projection `.weight` whenever
    // the checkpoint declares an `audio_config`.
    if config.has_audio && !has("embed_audio.embedding_projection.weight") {
        return Err(Error::from_reason(
            "Missing required weight: embed_audio.embedding_projection.weight",
        ));
    }

    Ok(())
}

/// Strip `.linear.` from vision weight keys. ClippableLinear stores weights
/// as `*.linear.weight` in the checkpoint, but we want `*.weight` for lookup.
static GEMMA4_VISION_LINEAR_RENAMES: &[KeyRule] = &[
    KeyRule::ReplaceIfPrefixed {
        scope: "vision_tower.",
        from: ".linear.weight",
        to: ".weight",
    },
    KeyRule::ReplaceIfPrefixed {
        scope: "embed_vision.",
        from: ".linear.weight",
        to: ".weight",
    },
];

/// Audio ENCODER weights are dropped always — the unified audio path is
/// encoder-free, so a real `audio_tower.`/`audio_encoder.` would be a
/// non-unified mel encoder we do not implement.
static GEMMA4_AUDIO_ENCODER_DROPS: &[KeyRule] = &[
    KeyRule::DropPrefix("audio_tower."),
    KeyRule::DropPrefix("audio_encoder."),
];

/// Vision prefixes dropped when NEITHER vision path is active. The SigLIP
/// tower keys (`vision_tower.`/`vision_encoder.`/`multi_modal_projector.`)
/// belong to the dense gemma4 family; the unified checkpoint instead ships
/// `vision_embedder.` + `embed_vision.` (`embed_vision.` is shared by both
/// paths). When a text-only load has neither config, every vision prefix is
/// dropped so the load does not error on an unexpected weight.
static GEMMA4_VISION_DROPS: &[KeyRule] = &[
    KeyRule::DropPrefix("vision_tower."),
    KeyRule::DropPrefix("vision_encoder."),
    KeyRule::DropPrefix("vision_embedder."),
    KeyRule::DropPrefix("multi_modal_projector."),
    KeyRule::DropPrefix("embed_vision."),
];

/// PLE weights dropped when PLE is not enabled for this model.
static GEMMA4_PLE_DROPS: &[KeyRule] = &[
    KeyRule::DropPrefix("embed_tokens_per_layer."),
    KeyRule::DropPrefix("per_layer_model_projection."),
    KeyRule::DropPrefix("per_layer_projection_norm."),
    KeyRule::DropContains(".per_layer_input_gate."),
    KeyRule::DropContains(".per_layer_projection."),
    KeyRule::DropContains(".post_per_layer_input_norm."),
];

/// Clip params (`input_min/max`, `output_min/max`) are dropped for TEXT
/// weights but kept for `vision_tower.*` (ClippableLinear needs them). The
/// `KeepIfPrefix` short-circuits the clip drops for vision keys; it sits
/// AFTER the PLE drops because the original evaluated PLE drops on
/// `vision_tower.*` keys too — only the clip drops carried the
/// `!vision_tower.` guard.
static GEMMA4_CLIP_DROPS: &[KeyRule] = &[
    KeyRule::KeepIfPrefix("vision_tower."),
    KeyRule::DropContains("input_max"),
    KeyRule::DropContains("input_min"),
    KeyRule::DropContains("output_max"),
    KeyRule::DropContains("output_min"),
];

/// Sanitize HuggingFace weight keys to internal format.
///
/// Handles:
/// - Prefix stripping: `model.language_model.` -> bare keys (e.g. `layers.0.self_attn...`)
/// - Skipping vision/audio/multimodal encoder weights (text-only mode)
/// - Adding 1.0 to norm weights (Gemma convention)
/// - Adding 1.0 to PLE norm weights (per_layer_projection_norm, post_per_layer_input_norm)
pub fn sanitize_weights(
    params: &mut HashMap<String, MxArray>,
    config: &Gemma4Config,
) -> Result<HashMap<String, MxArray>> {
    // Declarative key rewrite — supports both HF format and mlx-lm converted
    // format: HF `model.language_model.model.layers.*` or `model.layers.*`,
    // mlx-lm converted `language_model.model.layers.*` (the shared
    // `WRAPPER_STRIP_PREFIXES` chain, longest-first).
    let mut rules: Vec<KeyRule> = Vec::with_capacity(18);
    rules.extend_from_slice(GEMMA4_VISION_LINEAR_RENAMES);
    rules.extend_from_slice(GEMMA4_AUDIO_ENCODER_DROPS);
    // The unified checkpoint ships `embed_audio.*` (the raw-window
    // projection). Keep it only when the checkpoint declares an
    // `audio_config`; otherwise drop it so non-unified loads stay
    // byte-identical and do not error on an unexpected weight.
    if !config.has_audio {
        rules.push(KeyRule::DropPrefix("embed_audio."));
    }
    if config.vision_config.is_none() && config.unified_vision_config.is_none() {
        rules.extend_from_slice(GEMMA4_VISION_DROPS);
    }
    // Rotary embeddings are computed at runtime.
    rules.push(KeyRule::DropContains("self_attn.rotary_emb"));
    if !config.per_layer_input_embeds {
        rules.extend_from_slice(GEMMA4_PLE_DROPS);
    }
    rules.extend_from_slice(GEMMA4_CLIP_DROPS);

    // mlx-lm nn.RMSNorm passes weight directly to mx.fast.rms_norm (no +1 offset).
    // The checkpoint stores full effective values (initialized to ones in mlx-lm).
    // Our Rust RMSNorm::forward also passes weight directly — no adjustment needed.
    let mut sanitized = apply_rename_spec(
        std::mem::take(params),
        &RenameSpec {
            strip_prefixes: WRAPPER_STRIP_PREFIXES,
            rules: &rules,
            ..Default::default()
        },
    )?;

    // Handle tie_word_embeddings
    if config.tie_word_embeddings {
        sanitized.remove("lm_head.weight");
    }

    // Cast all f32 floating-point tensors to bf16 — EXCEPT vision weights
    // which need f32 precision for clip bounds and position embeddings.
    // HF checkpoints store some buffers (layer_scalar, router.scale, per_expert_scale)
    // as f32 while the model operates in bf16. Without this cast, every arithmetic
    // operation between f32 buffers and bf16 activations creates an AsType node,
    // adding ~700 extra ops to the decode graph and preventing Metal kernel fusion.
    // Python's load_weights handles this implicitly via tree_map dtype conversion.
    //
    // sym8 exemption: a sym8 layer's `.scales` sidecar is MANDATORY f32 `[N]`
    // next to an int8 `.weight` — narrowing it to bf16 here would make
    // `try_build_sym8_quantized_linear` fail loud on every load. The check is
    // content-based (sibling `.weight` dtype == Int8) because quant settings
    // are read from config.json AFTER sanitize runs, so per-layer modes are
    // not available here. Affine `.scales` (sibling weight is packed Uint32)
    // keep today's bf16 cast.
    cast_f32_tensors_to_bf16(&mut sanitized, |k| {
        k.starts_with("vision_tower.") || k.starts_with("embed_vision.")
    });

    Ok(sanitized)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct AffineSidecarWidenStats {
    pub projections: usize,
    pub arrays: usize,
    pub source_bytes: usize,
    pub resident_bytes: usize,
    pub decode_bytes: usize,
}

/// Whether `prefix` names a text projection that `apply_weights` installs on
/// an affine QMM/GatherQMM path.
///
/// Keep this list intentionally narrower than "has a `.scales` suffix": packed
/// embeddings also carry affine sidecars, but their token-lookup path calls
/// `mlx_dequantize` directly. Widening those sidecars would change lookup output
/// from FP16 to FP32 rather than merely hoisting QMM's existing FP16->FP32 cast.
/// Vision/audio projections are similarly outside the BF16 text contract.
fn is_gemma4_text_qmm_prefix(prefix: &str) -> bool {
    if prefix == "lm_head" {
        return true;
    }

    let Some(layer_key) = prefix.strip_prefix("layers.") else {
        return false;
    };
    let Some((layer_index, projection)) = layer_key.split_once('.') else {
        return false;
    };
    if layer_index.parse::<usize>().is_err() {
        return false;
    }

    matches!(
        projection,
        "self_attn.q_proj"
            | "self_attn.k_proj"
            | "self_attn.v_proj"
            | "self_attn.o_proj"
            | "mlp.gate_proj"
            | "mlp.up_proj"
            | "mlp.down_proj"
            | "router.proj"
            | "experts.gate_up_proj"
            | "experts.down_proj"
    )
}

/// Retarget the packed embedding's affine sidecars to the declared text dtype.
///
/// `widen_bf16_affine_text_qmm_sidecars` deliberately skips `embed_tokens`: its
/// token lookup calls `mlx_dequantize` directly, so widening FP16 sidecars to
/// FP32 would change the lookup's output dtype instead of hoisting a QMM cast
/// that already happens. The opposite direction is a real defect for a BF16
/// checkpoint: the lookup returns FP16 while every dense tensor the import wrote
/// (norms, projections) is BF16, so `fast::rms_norm` promotes its output to
/// `result_type(x, weight)` = FP32, the residual stream follows, and the first
/// paged KV write aborts with "input dtype Float32 not supported by
/// LayerKVPool". Traced on `gemma-4-26B-A4B-it-UD-Q4_K_XL`: the embedding left
/// FP16 and the layer 0 output FP32. Integer sidecars mean a K/IQ group and are
/// left alone — those already decode to bf16.
pub fn align_bf16_affine_embedding_sidecars(params: &mut HashMap<String, MxArray>) -> Result<bool> {
    let Some(scales) = params.get("embed_tokens.scales").cloned() else {
        return Ok(false);
    };
    for suffix in ["scales", "biases"] {
        let key = format!("embed_tokens.{suffix}");
        if let Some(sidecar) = params.get(&key)
            && !matches!(sidecar.dtype()?, DType::Float16 | DType::Float32)
        {
            return Ok(false);
        }
    }
    if scales.dtype()? == DType::BFloat16 {
        return Ok(false);
    }

    for suffix in ["scales", "biases"] {
        let key = format!("embed_tokens.{suffix}");
        if let Some(sidecar) = params.get(&key).cloned() {
            params.insert(key, sidecar.astype(DType::BFloat16)?);
        }
    }
    Ok(true)
}

/// Hoist MLX affine QMM's lossless FP16->FP32 sidecar casts out of every
/// inference call and perform them once while loading a BF16 Gemma text model.
///
/// MLX promotes `BF16 activation + FP16 scales/biases` to FP32 before affine
/// QMM. Replacing only those runtime sidecar arrays with their exact FP32
/// widening preserves that promoted-FP32 arithmetic bit-for-bit; packed weights
/// and the serialized FP16 tensors remain unchanged. Selection follows the
/// resolved top-level/per-layer quantization mode and requires packed Uint32
/// weight storage, so MXFP4/MXFP8/NVFP4, sym8, dense, embedding, and media
/// tensors cannot enter this path.
///
/// The speed/memory tradeoff is deliberate: Gemma-4-12B Q4_0 has about 1.269
/// GiB of FP16 affine sidecars, which become about 2.538 GiB resident (+1.269
/// GiB steady state). Direct decode additionally retains the original FP16
/// scales (0.634 GiB for Q4_0), deriving its zero-point bias in registers.
/// Asymmetric affine groups retain both FP16 arrays. Chunked materialization
/// detaches the `astype` nodes; only explicitly retained decode arrays survive.
pub fn widen_bf16_affine_text_qmm_sidecars(
    params: &mut HashMap<String, MxArray>,
    text_config_explicitly_bfloat16: bool,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    zero_points: &crate::models::quant_dispatch::SymmetricZeroPoints,
) -> Result<AffineSidecarWidenStats> {
    if !text_config_explicitly_bfloat16 {
        return Ok(AffineSidecarWidenStats::default());
    }

    // Match apply_weights' fallback resolution exactly. In particular, the
    // old uint8-scales heuristic remains only a fallback when config.json has
    // no explicit top-level mode.
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8_checkpoint(params));
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);

    let mut prefixes: Vec<String> = params
        .keys()
        .filter_map(|key| key.strip_suffix(".scales"))
        .filter(|prefix| is_gemma4_text_qmm_prefix(prefix))
        .map(str::to_owned)
        .collect();
    prefixes.sort_unstable();

    let mut stats = AffineSidecarWidenStats::default();
    for prefix in prefixes {
        let weight_key = format!("{prefix}.weight");
        let Some(weight) = params.get(&weight_key) else {
            continue;
        };
        if weight.dtype()? != DType::Uint32 {
            continue;
        }

        let plq = per_layer_quant.get(&prefix).copied().unwrap_or(default_plq);
        if plq.mode != PerLayerMode::Affine {
            continue;
        }

        // Integer `.scales` means the storage is not affine-float whatever the
        // mode says. Widening such a group's float16 `.biases` would erase the
        // uint8-scales-beside-float16-biases signature
        // `ensure_kquant_storage_resolves_kquant` keys on, so drifted Q4_K/Q5_K
        // metadata would pass that guard. Float scales are unaffected.
        if let Some(scales) = params.get(&format!("{prefix}.scales"))
            && matches!(scales.dtype()?, DType::Int8 | DType::Uint8)
        {
            continue;
        }

        let packed_matrix = weight.ndim()? == 2;
        let symmetric_q4_0 = zero_points.for_key(&prefix) == Some(8);
        let mut widened_projection = false;
        for suffix in ["scales", "biases"] {
            let sidecar_key = format!("{prefix}.{suffix}");
            let Some(sidecar) = params.get(&sidecar_key) else {
                continue;
            };
            if sidecar.dtype()? != DType::Float16 {
                continue;
            }

            let source_bytes = sidecar.nbytes();
            let widened = sidecar.astype(DType::Float32)?;
            let decode_sidecar = (mixed_affine_qmv_enabled()
                && plq.bits == 4
                && plq.group_size == 32
                && packed_matrix)
                .then(|| sidecar.clone());
            if let Some(decode_sidecar) = decode_sidecar {
                if symmetric_q4_0 {
                    if suffix == "scales" {
                        stats.decode_bytes += source_bytes;
                        params.insert(format!("{prefix}.decode_q4_0_scales"), decode_sidecar);
                    }
                } else {
                    stats.decode_bytes += source_bytes;
                    params.insert(format!("{prefix}.decode_{suffix}"), decode_sidecar);
                }
            }
            let resident_bytes = widened.nbytes();
            params.insert(sidecar_key, widened);

            stats.arrays += 1;
            stats.source_bytes = stats.source_bytes.saturating_add(source_bytes);
            stats.resident_bytes = stats.resident_bytes.saturating_add(resident_bytes);
            widened_projection = true;
        }
        if widened_projection {
            stats.projections += 1;
        }
    }

    if stats.arrays > 0 {
        let gib = (1u64 << 30) as f64;
        let resident_bytes = stats.resident_bytes.saturating_add(stats.decode_bytes);
        let delta_bytes = resident_bytes.saturating_sub(stats.source_bytes);
        info!(
            target: "mlx_core::inference",
            event = "gemma4_affine_sidecar_widen",
            arrays = stats.arrays,
            projections = stats.projections,
            source_gib = stats.source_bytes as f64 / gib,
            resident_gib = resident_bytes as f64 / gib,
            retained_decode_gib = stats.decode_bytes as f64 / gib,
            steady_delta_gib = delta_bytes as f64 / gib,
            serialized_weights_unchanged = true,
            "Gemma4 affine FP16 QMM sidecars widened to FP32 once at load"
        );
    }

    Ok(stats)
}

/// Per-buffer byte budget for sharding the oversized PLE embedding. Defaults to
/// 1 GiB — comfortably under the smallest real Metal per-buffer cap (~3.5 GiB on
/// memory-constrained CI runners) — and is overridable via
/// `MLX_GEMMA4_PLE_SHARD_BYTES` (tests force a tiny budget to exercise the
/// sharded gather; a huge value disables sharding on roomy devices).
fn ple_shard_byte_budget() -> usize {
    const DEFAULT: usize = 1 << 30; // 1 GiB
    std::env::var("MLX_GEMMA4_PLE_SHARD_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT)
}

pub const PLE_EMBED_KEY: &str = "embed_tokens_per_layer.weight";

/// Whether a raw checkpoint key sanitizes to [`PLE_EMBED_KEY`] (the same
/// first-match wrapper strip `sanitize_weights` applies).
fn is_ple_embed_key(key: &str) -> bool {
    WRAPPER_STRIP_PREFIXES
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .unwrap_or(key)
        == PLE_EMBED_KEY
}

/// If `embed_tokens_per_layer.weight` is a dense bf16 tensor larger than the
/// shard budget, load it as sub-cap row shards (streamed from file) and install
/// them on the PLE embedding, then drop the key from `params` so neither the
/// dense apply path nor the whole-tensor materialize pass touches the oversized
/// array. Keyed on this one tensor only — `embed_tokens` (the tied lm_head) is
/// never sharded (it needs the dense table for `as_linear`). `preloaded` are
/// the shards a GGUF import already built under the same rule.
fn maybe_shard_ple_embedding(
    inner: &mut Gemma4Inner,
    params: &mut HashMap<String, MxArray>,
    model_dir: &Path,
    preloaded: Option<(Vec<MxArray>, usize)>,
) -> Result<()> {
    if let Some((shards, rows_per_shard)) = preloaded {
        let Some(ple) = inner.ple.as_mut() else {
            return Ok(());
        };
        let rows_per_shard = i64::try_from(rows_per_shard)
            .map_err(|_| Error::from_reason("PLE rows per shard overflow i64"))?;
        let n = shards.len();
        ple.embed_tokens_per_layer
            .set_sharded(shards, rows_per_shard)?;
        params.remove(PLE_EMBED_KEY);
        info!("PLE embed_tokens_per_layer installed from {n} GGUF row shards");
        return Ok(());
    }
    // Quantized PLE (scales present) uses a separate load path — leave it alone.
    if params.contains_key("embed_tokens_per_layer.scales") {
        return Ok(());
    }
    let budget = ple_shard_byte_budget();
    let needs_shard = match params.get(PLE_EMBED_KEY) {
        Some(w) => w.dtype()? == DType::BFloat16 && w.nbytes() > budget,
        None => false,
    };
    if !needs_shard {
        return Ok(());
    }
    let Some(ple) = inner.ple.as_mut() else {
        return Ok(());
    };
    let (shards, rows_per_shard) =
        crate::utils::safetensors::load_bf16_tensor_sharded(model_dir, PLE_EMBED_KEY, budget)?;
    let n = shards.len();
    ple.embed_tokens_per_layer
        .set_sharded(shards, rows_per_shard)?;
    params.remove(PLE_EMBED_KEY);
    info!("PLE embed_tokens_per_layer loaded (sharded into {n} sub-cap arrays)");
    Ok(())
}

/// The checkpoint's raw weights, plus the PLE row shards (absent from the
/// map) when a GGUF's dense bf16 PLE table exceeds `ple_budget`. With
/// `preload_input`, `path` is the GGUF's asset directory (no weight files)
/// and the media companion is read only when the config loads media.
/// Model thread only.
pub fn load_gemma_weights(
    path: &Path,
    config: &Gemma4Config,
    preload_input: Option<PreloadInput>,
    ple_budget: usize,
) -> Result<(HashMap<String, MxArray>, Option<(Vec<MxArray>, usize)>)> {
    let media = should_load_media_sidecar(config);
    let Some(mut input) = preload_input else {
        return Ok((load_all_safetensors(path, media)?, None));
    };
    input.load_companion = media;
    if config.per_layer_input_embeds {
        let ple_shard = plan_dense_row_shards(
            &input.main.header,
            &input.main.plan,
            &input.opts,
            &is_ple_embed_key,
            DType::BFloat16,
            ple_budget,
        )?;
        input.main.plan.ple_shard = ple_shard;
    }
    let mut preload = load_gguf_preload(&input)?;
    let ple_shards = preload.ple_shards.take();
    let params = load_checkpoint(path, media, Some(&mut preload))?;
    Ok((params, ple_shards))
}

/// Packing parameters for a quantized embedding/tied-lm_head load: the
/// `(group_size, bits, mode_str, biases)` tuple handed to
/// `Embedding::load_quantized_packed`.
pub struct PackedEmbedParams<'a> {
    pub group_size: i32,
    pub bits: i32,
    pub mode_str: &'static str,
    pub biases: Option<&'a MxArray>,
}

/// Resolve the packed-embedding parameters so `(mode, bits, group_size, biases)`
/// are mutually consistent before they reach `load_quantized_packed` →
/// `mlx_quantized_matmul`/`mlx_dequantize`.
///
/// The on-disk tensors are the ground truth: affine packing ships a per-group
/// `.biases` companion with floating `.scales`; MXFP8 ships uint8 (E8M0)
/// `.scales` and NO `.biases`. We discriminate off that unambiguous tensor
/// evidence and force the matching pack constants, so a config that disagrees
/// with the tensors can never silently mis-lay-out the table:
///   * mxfp8 → force `(MXFP8_GROUP_SIZE, MXFP8_BITS, "mxfp8")` (the affine 4/64
///     default that `default_plq` carries is wrong for an E8M0 table; MLX's
///     `quantized_matmul` honors the passed bits/group_size rather than
///     re-deriving them, so 4/64 would mis-unpack) and drop biases.
///   * affine → take `bits`/`group_size` from the resolved PLQ and pass the
///     `.biases` tensor through.
///
/// Any other mode at this key, or a mode that contradicts the tensor evidence
/// (mxfp8 mode with `.biases`/non-uint8 scales, or affine mode with uint8
/// scales), is rejected loud rather than producing garbage logits.
///
/// uint8 scales are NOT exclusive to mxfp8: mxfp4 (4-bit, group_size 32) and
/// nvfp4 (4-bit, group_size 16) also carry uint8 scales and no biases. A
/// mode-less / stale `config.json` makes `is_mxfp8_checkpoint` resolve ANY
/// uint8-scale table to mxfp8, so an mxfp4/nvfp4 embedding can reach this arm.
/// Forcing 8/32 onto such a table would mis-describe it; we additionally verify
/// the packed weight and scales shapes are self-consistent with 8-bit / gs32
/// before accepting (8-bit packs `32/8 = 4` values per `u32`, so a genuine
/// mxfp8 table satisfies `weight_last * 4 == scales_last * 32`, both equal to
/// the hidden width). A 4-bit mxfp4/nvfp4 table packs 8 values per `u32`, so
/// `weight_last` is half what mxfp8 expects and the equality fails — we reject
/// loud at load instead of forcing 8/32 onto it.
///
/// Mirrors lfm2's `plq_to_packed_params` and `try_build_mxfp8_quantized_linear`,
/// which likewise force the MX constants and null biases for mxfp8.
pub fn resolve_packed_embed_params<'a>(
    key: &str,
    plq: PerLayerQuant,
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&'a MxArray>,
) -> Result<PackedEmbedParams<'a>> {
    // An embedding table is row-gathered; the converter never tiles it.
    crate::models::quant_dispatch::ensure_row_major_kquant_layout(plq, key, "gemma4")?;
    let scales_uint8 = scales.dtype().ok() == Some(DType::Uint8);
    match plq.mode {
        PerLayerMode::Mxfp8 => {
            if biases.is_some() {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolves to mxfp8 but a '{key}.biases' tensor \
                     is present — mxfp8 has no biases (its E8M0 scales fully describe the \
                     dequant); config/tensor disagreement, refusing to load"
                )));
            }
            if !scales_uint8 {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolves to mxfp8 but '{key}.scales' is not \
                     uint8 (E8M0) — config/tensor disagreement, refusing to load"
                )));
            }
            // The mxfp8 resolution can come from a mode-less config that only saw
            // uint8 scales (shared by mxfp4/nvfp4). Confirm the packed weight and
            // scales last-dims are consistent with 8-bit packing at group_size 32
            // before forcing those constants: 8-bit packs `32/MXFP8_BITS` values
            // per u32, so a genuine mxfp8 table has
            // `weight_last * (32 / MXFP8_BITS) == scales_last * MXFP8_GROUP_SIZE`.
            // mxfp4/nvfp4 (4-bit) halve `weight_last`, so the equality fails and
            // we reject rather than mis-unpack.
            let weight_last = *weight.shape()?.to_vec().last().ok_or_else(|| {
                Error::from_reason(format!("gemma4 {key} load: weight is 0-rank"))
            })?;
            let scales_last = *scales.shape()?.to_vec().last().ok_or_else(|| {
                Error::from_reason(format!("gemma4 {key} load: scales is 0-rank"))
            })?;
            let weight_cols = weight_last * i64::from(32 / MXFP8_BITS);
            let scales_cols = scales_last * i64::from(MXFP8_GROUP_SIZE);
            if weight_cols != scales_cols {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolved to mxfp8 but the packed weight \
                     ({weight_last} u32 cols) and scales ({scales_last} groups) are not consistent \
                     with 8-bit / group_size-{MXFP8_GROUP_SIZE} packing ({weight_cols} != \
                     {scales_cols}); the table is most likely mxfp4/nvfp4 mis-resolved to mxfp8 \
                     from a mode-less config — refusing to load with forced mxfp8 constants"
                )));
            }
            Ok(PackedEmbedParams {
                group_size: MXFP8_GROUP_SIZE,
                bits: MXFP8_BITS,
                mode_str: MXFP8_MODE,
                biases: None,
            })
        }
        PerLayerMode::Affine => {
            if scales_uint8 {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolves to affine but '{key}.scales' is uint8 \
                     (an E8M0/MX-format dtype) — config/tensor disagreement, refusing to load"
                )));
            }
            Ok(PackedEmbedParams {
                group_size: plq.group_size,
                bits: plq.bits,
                mode_str: "affine",
                biases,
            })
        }
        PerLayerMode::Q6K
        | PerLayerMode::Q4K
        | PerLayerMode::Q5K
        | PerLayerMode::Q3K
        | PerLayerMode::Q2K
        | PerLayerMode::IQ4NL
        | PerLayerMode::IQ4XS
        | PerLayerMode::IQ3S
        | PerLayerMode::IQ2XXS
        | PerLayerMode::IQ2XS
        | PerLayerMode::IQ2S
        | PerLayerMode::IQ3XXS
        | PerLayerMode::IQ1S
        | PerLayerMode::IQ1M => {
            // Real gemma4 UD GGUFs ship `token_embd` as a K-quant (e.g. Q6_K).
            // A K-quant group is a uint32 `.weight`, integer sub-block `.scales`
            // (int8 for Q6_K, uint8 for Q4_K/Q5_K), and a MANDATORY float16
            // `.biases` holding ggml's `d` super-block SCALE (not an additive
            // bias). `plq.group_size`/`plq.bits` were resolved by the fail-closed
            // parse tables (q6k=16/6, q4k=32/4, q5k=32/5) — pass them through.
            // The packed backend hands all three arrays to the mode-aware K-quant
            // `mlx_dequantize`/`mlx_quantized_matmul`, so nothing is dequantized
            // to bf16 here and the tied lm_head stays a true K-quant matmul.
            // `kquant_mode_params` is the single mirror of the MLX FFI's
            // mode/dtype contract, so the mode string and expected `.scales`
            // dtype cannot drift from the kernel. It returns `None` for every
            // non-K-quant mode, which this arm has already excluded — the `else`
            // keeps that unreachable-today branch fail-closed instead of
            // defaulting a future K-quant family to the wrong bit width.
            let Some(kq) = scales
                .dtype()
                .ok()
                .and_then(|dt| kquant_mode_params_for_scales(plq.mode, dt))
            else {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode {:?} reached the K-quant embedding arm but has \
                     no K-quant FFI parameters — refusing to load",
                    plq.mode
                )));
            };
            let (mode_str, want_scales) = (kq.mode_str, kq.scales_dtype);
            // Fail closed on any storage that contradicts the resolved K-quant
            // mode, mirroring the affine/mxfp8 arms: the `.biases` super-block
            // scale is required and holds a raw ggml f16 `d` bit pattern, and
            // the sub-block `.scales` dtype must match.
            if biases.is_none() {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolves to {mode_str} but '{key}.biases' \
                     (the ggml `d` super-block scale) is missing — K-quants require it, \
                     refusing to load"
                )));
            }
            let biases_dtype = biases.and_then(|b| b.dtype().ok());
            if biases_dtype != Some(DType::Float16) {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolves to {mode_str} but '{key}.biases' is \
                     {biases_dtype:?}, expected Float16 (the ggml `d` super-block scale) — \
                     config/tensor disagreement, refusing to load"
                )));
            }
            let scales_dtype = scales.dtype().ok();
            if scales_dtype != Some(want_scales) {
                return Err(Error::from_reason(format!(
                    "gemma4 {key} load: quant mode resolves to {mode_str} but '{key}.scales' is \
                     {scales_dtype:?}, expected {want_scales:?} — config/tensor disagreement, \
                     refusing to load"
                )));
            }
            Ok(PackedEmbedParams {
                group_size: plq.group_size,
                bits: plq.bits,
                mode_str,
                biases,
            })
        }
        other => Err(Error::from_reason(format!(
            "gemma4 {key} load: quant mode {other:?} is not supported for the embedding/tied \
             lm_head; only affine, mxfp8, and K-quant (q6k/q4k/q5k) are supported"
        ))),
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_gemma_ql(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
) -> Result<Option<QuantizedLinear>> {
    build_gemma_ql_tiled(params, prefix, plq, &mut Vec::new())
}

/// [`build_gemma_ql`] recording, in `tiled`, the prefixes whose K-quant or
/// bf16-companion affine group was repacked into the Tiled64 layout here (a
/// `t64` checkpoint tensor is built tiled as-is and not recorded), so the
/// loader can drop their row-major map entries with
/// `release_tiled_kquant_sources` once the layer is built.
fn build_gemma_ql_tiled(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
    tiled: &mut Vec<String>,
) -> Result<Option<QuantizedLinear>> {
    build_ql(
        params,
        prefix,
        plq,
        QlBuildSpec {
            tiling: QlTiling::TileCollect(tiled),
            ..QlBuildSpec::standard("gemma4")
        },
    )
}

pub fn build_gemma_qsl(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
) -> Result<Option<QuantizedSwitchLinear>> {
    build_qsl(
        params,
        prefix,
        plq,
        QslBuildSpec {
            family: "gemma4",
            validate_storage: true,
            fp8: QslFp8Policy::RejectGemma4Experts,
            sym8: QslSym8Policy::RejectGemma4,
            nvfp4_only: false,
            affine_optional_outer_scale: false,
            nvfp4_outer_scale: None,
        },
    )
}

/// Apply sanitized weights to a Gemma4Inner (test entry: hands the production
/// loader a handle-level clone of the map, which it takes by `&mut`).
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_weights(
    inner: &mut Gemma4Inner,
    params: &HashMap<String, MxArray>,
    config: &Gemma4Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<PlainFp8Residency> {
    let mut params = params.clone();
    apply_weights_mut(
        inner,
        &mut params,
        config,
        quant_bits,
        quant_group_size,
        top_level_mode,
        per_layer_quant,
    )
}

/// Apply sanitized weights to a Gemma4Inner.
///
/// `params` is `&mut` for the same reason as the dense qwen3_5 loader's: a 2-D
/// K-quant projection repacked into the Tiled64 layout at load has its
/// row-major sources released from the map once its layer is installed
/// (`release_tiled_kquant_sources`); experts and embeddings stay row-major and
/// untouched. Count the checkpoint bytes BEFORE this call.
pub fn apply_weights_mut(
    inner: &mut Gemma4Inner,
    params: &mut HashMap<String, MxArray>,
    config: &Gemma4Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<PlainFp8Residency> {
    let is_quantized = is_quantized_checkpoint(params);
    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);

    info!(
        "Applying weights: {} tensors, quantized={}, mxfp8={}, bits={}, group_size={}, default_mode={:?}, per_layer_overrides={}",
        params.len(),
        is_quantized,
        is_mxfp8,
        quant_bits,
        quant_group_size,
        default_mode,
        per_layer_quant.len(),
    );

    // Helper closure for building quantized linears. Dispatches by per-layer
    // mode (mxfp4 / mxfp8 / nvfp4 / affine / sym8), falling back to
    // `default_plq` (which honors top-level `quantization.mode`) when no
    // per-layer override is present. `Ok(None)` = "prefix not quantized,
    // fall back to the dense-weight branch" (every builder returns `None`
    // when the expected `.scales` key is missing, so no extra `is_quantized`
    // guard is needed here); `Err` = fail-loud (only sym8 errs today — a
    // malformed sym8 layer must NEVER silently fall back to loading its
    // int8 bytes as a dense weight, see `try_build_sym8_quantized_linear`).
    //
    // Paged KV stays the gemma4 default under sym8 (`use_block_paged_cache`
    // defaults true in `model.rs`): gemma4's eager paged loop drives the
    // same `LinearProj::forward` sym8 route as flat, and gemma4 ships sym8
    // under paged decode. qwen3_5's force-flat sym8 pin is a conservative
    // validation-scope choice on its own path (sym8 there is validated on
    // the flat path only; paged is simply unvalidated) — a rationale that
    // does not transfer here.
    let plain_fp8_residency = std::cell::RefCell::new(PlainFp8Residency::default());
    // Prefixes whose Tiled64 repack made the map's row-major arrays redundant;
    // drained into `release_tiled_kquant_sources` once their owner is installed.
    let tiled_prefixes = std::cell::RefCell::new(Vec::<String>::new());
    let try_build_ql =
        |params: &HashMap<String, MxArray>, prefix: &str| -> Result<Option<QuantizedLinear>> {
            let plq = per_layer_quant.get(prefix).copied().unwrap_or(default_plq);
            let quantized =
                build_gemma_ql_tiled(params, prefix, plq, &mut tiled_prefixes.borrow_mut())?;
            if let Some(linear) = quantized.as_ref() {
                plain_fp8_residency
                    .borrow_mut()
                    .track(linear.reconstructed_fp8_weight());
            }
            Ok(quantized)
        };
    // Helper for expert-batched (switch) quantized linears used by MoE layers.
    let try_build_qsl = |params: &HashMap<String, MxArray>,
                         prefix: &str|
     -> Result<Option<QuantizedSwitchLinear>> {
        let plq = per_layer_quant.get(prefix).copied().unwrap_or(default_plq);
        build_gemma_qsl(params, prefix, plq)
    };

    // Embedding. Q8 / Q4 affine checkpoints carry `.scales` (+ `.biases`)
    // companions alongside `.weight` with a packed-last-dim shape, so the
    // dense `load_weight` path trips its shape guard. Route quantized
    // embeddings through `load_quantized_packed`, which keeps the table PACKED:
    // `forward()` dequantizes only the gathered rows, and the tied lm_head
    // projects through `as_linear` (`mlx_quantized_matmul`) without ever
    // materializing the dense bf16 table.
    //
    // Defense-in-depth: the packed backend feeds `mlx_dequantize`/
    // `mlx_quantized_matmul` with the mode string passed below, so the mode
    // must match the on-disk packing. Affine (Q4/Q8 with `.scales` + `.biases`)
    // and MXFP8 (E8M0 `.scales`, no `.biases`) are both supported here; any
    // other quant mode at this key is rejected so a regression or hand-edited
    // checkpoint fails loud instead of silently mis-dequantizing into garbage.
    let embed_quantized = params.contains_key("embed_tokens.scales");
    // Resolve the embedding's quant mode once, defaulting to the checkpoint
    // default when no per-layer override is present. Only consult this when the
    // embedding is actually quantized (has `.scales`) — a dense bf16 embedding
    // has no tensor-side mode, so top-level MXFP metadata is irrelevant.
    let embed_plq = per_layer_quant
        .get("embed_tokens")
        .copied()
        .unwrap_or(default_plq);
    if embed_quantized && let Some(w) = params.get("embed_tokens.weight") {
        let scales = params.get("embed_tokens.scales").ok_or_else(|| {
            Error::from_reason("Missing embed_tokens.scales for quantized embedding")
        })?;
        let biases = params.get("embed_tokens.biases");
        // Make `(mode, bits, group_size, biases)` mutually consistent before the
        // packed backend feeds `mlx_quantized_matmul`/`mlx_dequantize`. The
        // helper forces the MX pack constants for mxfp8 (the affine 4/64 carried
        // by `default_plq` would mis-unpack an E8M0 table, since MLX honors the
        // passed bits/group_size) and drops biases, takes bits/group_size from
        // the PLQ for affine, and fails loud on any mode/tensor contradiction.
        let packed = resolve_packed_embed_params("embed_tokens", embed_plq, w, scales, biases)?;
        // Tied (12B/27B) and untied embeddings both keep the table PACKED and
        // dequantize only the gathered rows in `forward()`; the tied lm_head
        // projects through `as_linear` (`mlx_quantized_matmul`) without ever
        // materializing the dense table (~2 GiB bf16 for the 262144x3840 12B
        // vocab). The hot-path logits sites in `model.rs` detect the packed
        // backend via `Embedding::is_packed_quantized()` and call `as_linear`,
        // so `embed_weight_t` stays None and those sites take the packed branch.
        // Mirrors LFM2's tied/quantized embedding load and the PLE packed load
        // below; the mode string is threaded through to the dequant/matmul.
        inner.embed_tokens.load_quantized_packed(
            w,
            scales,
            packed.biases,
            packed.group_size,
            packed.bits,
            packed.mode_str,
        )?;
    } else if let Some(w) = params.get("embed_tokens.weight") {
        // Dense embedding fallback (no `.scales`): a stripped quant group
        // must never reach the dense lookup / tied-lm_head matmul.
        ensure_dense_weight_floating("embed_tokens.weight", w)?;
        inner.embed_tokens.load_weight(w)?;
        // Pre-transpose for tied lm_head: [vocab, hidden] -> [hidden, vocab]
        if config.tie_word_embeddings {
            let w_t = w.transpose(Some(&[1, 0]))?;
            inner.embed_weight_t = Some(w_t);
        }
    }

    // Final norm
    if let Some(w) = params.get("norm.weight") {
        inner.final_norm.set_weight(w)?;
    }

    // LM head (when not tied): install quantized or dense weights.
    if !config.tie_word_embeddings
        && let Some(ref mut head) = inner.lm_head
    {
        if let Some(ql) = try_build_ql(params, "lm_head")? {
            head.set_quantized(ql);
        } else if let Some(w) = params.get("lm_head.weight") {
            ensure_dense_weight_floating("lm_head.weight", w)?;
            head.set_weight(w, "lm_head")?;
        } else {
            return Err(Error::from_reason(
                "Untied lm_head has neither a quantized group (lm_head.weight + lm_head.scales) \
                 nor a dense lm_head.weight — model would silently use constructor-random weights",
            ));
        }
    }

    // PLE model-level weights
    {
        if let Some(ref mut ple) = inner.ple {
            // Defense-in-depth: PLE embedding also routes through
            // `Embedding::load_quantized` (affine-only). MXFP metadata at
            // this key would silently mis-dequantize. Only enforce when
            // the embedding is actually quantized (has .scales).
            let ple_embed_quantized = params.contains_key("embed_tokens_per_layer.scales");
            if ple_embed_quantized {
                let ple_embed_plq = per_layer_quant
                    .get("embed_tokens_per_layer")
                    .copied()
                    .unwrap_or(default_plq);
                if ple_embed_plq.mode != PerLayerMode::Affine {
                    return Err(Error::from_reason(format!(
                        "gemma4 embed_tokens_per_layer load: Non-affine FP mode {:?} is not supported; affine only",
                        ple_embed_plq.mode
                    )));
                }
            }
            if ple_embed_quantized && let Some(w) = params.get("embed_tokens_per_layer.weight") {
                let ple_embed_plq = per_layer_quant
                    .get("embed_tokens_per_layer")
                    .copied()
                    .unwrap_or(default_plq);
                let scales = params.get("embed_tokens_per_layer.scales").ok_or_else(|| {
                    Error::from_reason(
                        "Missing embed_tokens_per_layer.scales for quantized PLE embedding",
                    )
                })?;
                ensure_affine_biases_present(
                    params,
                    "embed_tokens_per_layer",
                    ple_embed_plq.mode,
                    "gemma4",
                )?;
                let biases = params.get("embed_tokens_per_layer.biases");
                // Keep the PLE table PACKED (gather-then-dequant only the looked-up
                // rows in `forward`) instead of pre-dequantizing the whole table into
                // one ~3.75 GiB dense bf16 buffer. That dense buffer fits big-RAM
                // hosts but exceeds the Metal per-buffer cap on constrained devices
                // and OOMs small CI runners; it also bypasses the dense-PLE sharding
                // guard (which early-returns when `.scales` is present). The PLE is
                // never tied and never read via `get_weight()` — only `forward()` —
                // so the packed path is byte-identical here. Mode is guaranteed
                // affine by the guard above.
                ple.embed_tokens_per_layer.load_quantized_packed(
                    w,
                    scales,
                    biases,
                    ple_embed_plq.group_size,
                    ple_embed_plq.bits,
                    "affine",
                )?;
                info!("PLE embed_tokens_per_layer loaded (quantized, packed)");
            } else if let Some(w) = params.get("embed_tokens_per_layer.weight") {
                // Dense PLE-embedding fallback — same stripped-quant-group
                // dtype guard as embed_tokens.
                ensure_dense_weight_floating("embed_tokens_per_layer.weight", w)?;
                ple.embed_tokens_per_layer.load_weight(w)?;
                info!("PLE embed_tokens_per_layer loaded");
            }
            if let Some(ql) = try_build_ql(params, "per_layer_model_projection")? {
                ple.per_layer_model_projection.set_quantized(ql);
                info!("PLE per_layer_model_projection loaded (quantized)");
            } else if let Some(w) = params.get("per_layer_model_projection.weight") {
                ensure_dense_weight_floating("per_layer_model_projection.weight", w)?;
                ple.per_layer_model_projection
                    .set_weight(w, "per_layer_model_projection")?;
                info!("PLE per_layer_model_projection loaded");
            }
            if let Some(w) = params.get("per_layer_projection_norm.weight") {
                ple.per_layer_projection_norm.set_weight(w)?;
            }
        }
    }

    // Per-layer weights
    for (i, layer) in inner.layers.iter_mut().enumerate() {
        let prefix = format!("layers.{}", i);

        // Attention weights
        let attn_prefix = format!("{}.self_attn", prefix);

        // Each dense fallback below is dtype-guarded: a truncated sym8 group
        // (int8 `.weight` whose `.scales` was stripped) makes `try_build_ql`
        // return `Ok(None)`, and the int8 bytes must NEVER reach the dense
        // bf16 route.
        if let Some(ql) = try_build_ql(params, &format!("{}.q_proj", attn_prefix))? {
            layer.self_attn.set_quantized_q_proj(ql);
        } else if let Some(w) = params.get(&format!("{}.q_proj.weight", attn_prefix)) {
            ensure_dense_weight_floating(&format!("{}.q_proj.weight", attn_prefix), w)?;
            layer.self_attn.set_q_proj_weight(w)?;
        }

        if let Some(ql) = try_build_ql(params, &format!("{}.k_proj", attn_prefix))? {
            layer.self_attn.set_quantized_k_proj(ql);
        } else if let Some(w) = params.get(&format!("{}.k_proj.weight", attn_prefix)) {
            ensure_dense_weight_floating(&format!("{}.k_proj.weight", attn_prefix), w)?;
            layer.self_attn.set_k_proj_weight(w)?;
        }

        // v_proj: only load when not using k_eq_v for this layer.
        // k_eq_v only applies to global (full attention) layers when attention_k_eq_v is set.
        let layer_k_eq_v = config.attention_k_eq_v && config.is_global_layer(i);
        if !layer_k_eq_v {
            if let Some(ql) = try_build_ql(params, &format!("{}.v_proj", attn_prefix))? {
                layer.self_attn.set_quantized_v_proj(ql);
            } else if let Some(w) = params.get(&format!("{}.v_proj.weight", attn_prefix)) {
                ensure_dense_weight_floating(&format!("{}.v_proj.weight", attn_prefix), w)?;
                layer.self_attn.set_v_proj_weight(w)?;
            }
        }

        if let Some(ql) = try_build_ql(params, &format!("{}.o_proj", attn_prefix))? {
            layer.self_attn.set_quantized_o_proj(ql);
        } else if let Some(w) = params.get(&format!("{}.o_proj.weight", attn_prefix)) {
            ensure_dense_weight_floating(&format!("{}.o_proj.weight", attn_prefix), w)?;
            layer.self_attn.set_o_proj_weight(w)?;
        }

        // QK norm weights
        if let Some(w) = params.get(&format!("{}.q_norm.weight", attn_prefix)) {
            layer.self_attn.set_q_norm_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{}.k_norm.weight", attn_prefix)) {
            layer.self_attn.set_k_norm_weight(w)?;
        }

        // Attention biases (optional)
        if let Some(w) = params.get(&format!("{}.q_proj.bias", attn_prefix)) {
            layer.self_attn.set_q_proj_bias(Some(w))?;
        }
        if let Some(w) = params.get(&format!("{}.k_proj.bias", attn_prefix)) {
            layer.self_attn.set_k_proj_bias(Some(w))?;
        }
        if let Some(w) = params.get(&format!("{}.v_proj.bias", attn_prefix)) {
            layer.self_attn.set_v_proj_bias(Some(w))?;
        }
        if let Some(w) = params.get(&format!("{}.o_proj.bias", attn_prefix)) {
            layer.self_attn.set_o_proj_bias(Some(w))?;
        }

        // MLP weights. Build ALL THREE projections' quantized groups first,
        // then dispatch on the complete tuple: all-quantized installs the
        // quantized MLP, all-dense takes the dtype-guarded dense branch, and
        // ANY mixed combination is a truncated/malformed checkpoint — fail
        // loud naming the projections missing their quant group. The old
        // gate-keyed nesting silently left the randomly-initialized MLP live
        // when gate built but up/down did not, and dense-loaded up/down
        // sidecars unchecked when gate was dense.
        let mlp_prefix = format!("{}.mlp", prefix);

        let ql_gate = try_build_ql(params, &format!("{}.gate_proj", mlp_prefix))?;
        let ql_up = try_build_ql(params, &format!("{}.up_proj", mlp_prefix))?;
        let ql_down = try_build_ql(params, &format!("{}.down_proj", mlp_prefix))?;
        match (ql_gate, ql_up, ql_down) {
            (Some(ql_gate), Some(ql_up), Some(ql_down)) => {
                layer.set_quantized_dense_mlp(ql_gate, ql_up, ql_down);
            }
            (None, None, None) => {
                // All-sidecar/no-weight guard: a scales-only group (the
                // `.scales`/`.biases` sidecars survived but `.weight` was
                // stripped) makes EVERY builder return `None`, landing here —
                // and the dense loads below would find no `.weight` key, set
                // nothing, and return Ok with the constructor-RANDOM MLP
                // live. Fail loud naming the orphaned sidecars instead.
                let mut orphaned: Vec<String> = Vec::new();
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for sidecar in ["scales", "biases"] {
                        let key = format!("{mlp_prefix}.{proj}.{sidecar}");
                        if params.contains_key(&key) {
                            orphaned.push(key);
                        }
                    }
                }
                if !orphaned.is_empty() {
                    return Err(Error::from_reason(format!(
                        "gemma4: dense MLP '{}' has quant sidecars without a loadable quant \
                         group (the packed '.weight' is missing/stripped): {} — refusing to \
                         load; the dense branch would silently leave the randomly-initialized \
                         MLP live (truncated/malformed checkpoint)",
                        mlp_prefix,
                        orphaned.join(", ")
                    )));
                }
                if let Some(w) = params.get(&format!("{}.gate_proj.weight", mlp_prefix)) {
                    ensure_dense_weight_floating(&format!("{}.gate_proj.weight", mlp_prefix), w)?;
                    layer.mlp.set_gate_proj_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.up_proj.weight", mlp_prefix)) {
                    ensure_dense_weight_floating(&format!("{}.up_proj.weight", mlp_prefix), w)?;
                    layer.mlp.set_up_proj_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.down_proj.weight", mlp_prefix)) {
                    ensure_dense_weight_floating(&format!("{}.down_proj.weight", mlp_prefix), w)?;
                    layer.mlp.set_down_proj_weight(w)?;
                }
            }
            (gate, up, down) => {
                let mut missing: Vec<&str> = Vec::new();
                if gate.is_none() {
                    missing.push("gate_proj");
                }
                if up.is_none() {
                    missing.push("up_proj");
                }
                if down.is_none() {
                    missing.push("down_proj");
                }
                return Err(Error::from_reason(format!(
                    "gemma4: dense MLP '{}' has a PARTIAL quantized group — missing the quant \
                     group (weight+scales) for: {} — refusing to load a mixed quantized/dense \
                     MLP (truncated/malformed checkpoint)",
                    mlp_prefix,
                    missing.join(", ")
                )));
            }
        }

        // Layernorm weights (4 per layer)
        if let Some(w) = params.get(&format!("{}.input_layernorm.weight", prefix)) {
            layer.set_input_layernorm_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{}.post_attention_layernorm.weight", prefix)) {
            layer.set_post_attention_layernorm_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{}.pre_feedforward_layernorm.weight", prefix)) {
            layer.set_pre_feedforward_layernorm_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{}.post_feedforward_layernorm.weight", prefix)) {
            layer.set_post_feedforward_layernorm_weight(w)?;
        }

        // Layer scalar
        if let Some(w) = params.get(&format!("{}.layer_scalar", prefix)) {
            layer.set_layer_scalar(w)?;
        }

        // PLE per-layer weights. The projections may be quantized independently;
        // the norm below remains dense.
        if layer.has_ple() {
            let gate_prefix = format!("{}.per_layer_input_gate", prefix);
            if let Some(ql) = try_build_ql(params, &gate_prefix)? {
                layer.set_per_layer_input_gate_quantized(ql)?;
            } else if let Some(w) = params.get(&format!("{}.weight", gate_prefix)) {
                ensure_dense_weight_floating(&format!("{}.weight", gate_prefix), w)?;
                layer.set_per_layer_input_gate_weight(w)?;
            }
            let projection_prefix = format!("{}.per_layer_projection", prefix);
            if let Some(ql) = try_build_ql(params, &projection_prefix)? {
                layer.set_per_layer_projection_quantized(ql)?;
            } else if let Some(w) = params.get(&format!("{}.weight", projection_prefix)) {
                ensure_dense_weight_floating(&format!("{}.weight", projection_prefix), w)?;
                layer.set_per_layer_projection_weight(w)?;
            }
            if let Some(w) = params.get(&format!("{}.post_per_layer_input_norm.weight", prefix)) {
                layer.set_post_per_layer_input_norm_weight(w)?;
            }
        }

        // MoE weights
        if layer.has_moe() {
            // Router weights
            if let Some(w) = params.get(&format!("{}.router.scale", prefix)) {
                layer.set_router_scale(w)?;
            }
            let router_prefix = format!("{}.router.proj", prefix);
            // Defense-in-depth: `set_router_proj_quantized` calls
            // `mlx_dequantize(..., "affine")` unconditionally. MXFP metadata
            // at this key would silently mis-dequantize. The convert path
            // already forces `router.proj` to affine.
            let router_plq = per_layer_quant
                .get(&router_prefix)
                .copied()
                .unwrap_or(default_plq);
            if router_plq.mode != PerLayerMode::Affine
                && params.contains_key(&format!("{}.scales", router_prefix))
            {
                return Err(Error::from_reason(format!(
                    "gemma4 {} load: Non-affine FP mode {:?} is not supported; affine only",
                    router_prefix, router_plq.mode
                )));
            }
            if params.contains_key(&format!("{}.scales", router_prefix))
                && let Some(w) = params.get(&format!("{}.weight", router_prefix))
            {
                let scales = params
                    .get(&format!("{}.scales", router_prefix))
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Missing {}.scales for quantized router projection",
                            router_prefix
                        ))
                    })?;
                ensure_affine_biases_present(params, &router_prefix, router_plq.mode, "gemma4")?;
                let biases = params.get(&format!("{}.biases", router_prefix));
                layer.set_router_proj_quantized(
                    w,
                    scales,
                    biases,
                    router_plq.group_size,
                    router_plq.bits,
                )?;
            } else if let Some(w) = params.get(&format!("{}.weight", router_prefix)) {
                // Dense router fallback: a stripped quant group (packed/int8
                // `.weight`, `.scales` removed) lands here — never let
                // non-float storage into the dense router matmul.
                ensure_dense_weight_floating(&format!("{}.weight", router_prefix), w)?;
                layer.set_router_proj_weight(w)?;
            }
            if let Some(w) = params.get(&format!("{}.router.per_expert_scale", prefix)) {
                layer.set_moe_per_expert_scale(w)?;
            }

            // Expert weights: try quantized first, then fall back to dense.
            // After the fusion loop, mlx-lm keys are:
            //   experts.gate_up_proj.{weight,scales,biases}
            //   experts.down_proj.{weight,scales,biases}
            // HF pre-fused format uses bare keys without .weight suffix:
            //   experts.gate_up_proj, experts.down_proj
            {
                let gate_up_prefix = format!("{}.experts.gate_up_proj", prefix);
                // Both dense fallbacks below are dtype-guarded: `try_build_qsl`
                // returns `Ok(None)` when `.scales` is absent, so a stripped
                // expert quant group (packed/int8 `.weight`, sidecars removed)
                // lands here. The BARE HF key form is additionally invisible
                // to `ensure_int8_storage_resolves_sym8` (it probes only
                // `{base}.weight`), so the install-time guard is the only
                // dtype gate on that path.
                if let Some(qsl) = try_build_qsl(params, &gate_up_prefix)? {
                    layer.set_moe_gate_up_proj_quantized(qsl)?;
                } else if let Some(w) = params.get(&format!("{}.weight", gate_up_prefix)) {
                    // mlx-lm fused dense format
                    ensure_dense_weight_floating(&format!("{}.weight", gate_up_prefix), w)?;
                    layer.set_moe_gate_up_proj(w)?;
                } else if let Some(w) = params.get(&gate_up_prefix) {
                    // HF pre-fused bare key format
                    ensure_dense_weight_floating(&gate_up_prefix, w)?;
                    layer.set_moe_gate_up_proj(w)?;
                }
            }
            {
                let down_prefix = format!("{}.experts.down_proj", prefix);
                // Same dtype-guard rationale as gate_up_proj above.
                if let Some(qsl) = try_build_qsl(params, &down_prefix)? {
                    layer.set_moe_down_proj_quantized(qsl)?;
                } else if let Some(w) = params.get(&format!("{}.weight", down_prefix)) {
                    // mlx-lm fused dense format
                    ensure_dense_weight_floating(&format!("{}.weight", down_prefix), w)?;
                    layer.set_moe_down_proj(w)?;
                } else if let Some(w) = params.get(&down_prefix) {
                    // HF pre-fused bare key format
                    ensure_dense_weight_floating(&down_prefix, w)?;
                    layer.set_moe_down_proj(w)?;
                }
            }

            // MoE-specific norms
            if let Some(w) = params.get(&format!("{}.pre_feedforward_layernorm_2.weight", prefix)) {
                layer.set_pre_feedforward_layernorm_2_weight(w)?;
            }
            if let Some(w) = params.get(&format!("{}.post_feedforward_layernorm_1.weight", prefix))
            {
                layer.set_post_feedforward_layernorm_1_weight(w)?;
            }
            if let Some(w) = params.get(&format!("{}.post_feedforward_layernorm_2.weight", prefix))
            {
                layer.set_post_feedforward_layernorm_2_weight(w)?;
            }
        }
        // The layer owns its tiled projections now; drop the map's row-major
        // originals (mirrors the dense qwen3_5 loader's layer loop).
        release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());
    }
    // The lm_head / PLE projection built above the loop.
    release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());

    info!("All weights applied successfully");
    Ok(plain_fp8_residency.into_inner())
}

/// Apply vision weights to the inner model's vision tower and multimodal embedder.
pub fn apply_vision_weights(
    inner: &mut Gemma4Inner,
    params: &HashMap<String, MxArray>,
    config: &Gemma4Config,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);

    // --- Unified encoder-free vision embedder ---
    // The unified checkpoint ships `vision_embedder.*` (patch LayerNorms +
    // dense + 2D pos embedding + pos_norm) instead of a SigLIP tower. Load
    // those into the dedicated embedder; the shared `embed_vision.*`
    // projection is loaded by the block below.
    if let Some(ref mut ve) = inner.unified_vision_embedder {
        apply_unified_vision_embedder_weights(ve, params)?;
    }

    // The remaining SigLIP-tower logic only runs for the dense gemma4 family.
    // Skip it (but keep the `embed_vision.` projection handling below) when the
    // checkpoint has no SigLIP `vision_config`.
    let vc = match &config.vision_config {
        Some(c) => c,
        None => {
            apply_embed_vision_projection(inner, params, per_layer_quant, default_plq)?;
            info!("Vision weights applied successfully");
            return Ok(());
        }
    };

    // --- Vision Tower ---
    if let Some(ref mut vision_tower) = inner.vision_tower {
        // Patch embedder
        if let Some(w) = params.get("vision_tower.patch_embedder.input_proj.weight") {
            vision_tower.patch_embedder.input_proj.set_weight(w)?;
        }
        if let Some(w) = params.get("vision_tower.patch_embedder.position_embedding_table") {
            vision_tower.patch_embedder.position_embedding_table = w.clone();
        }

        // Encoder layers
        for (i, layer) in vision_tower.encoder_layers.iter_mut().enumerate() {
            let prefix = format!("vision_tower.encoder.layers.{}", i);

            // Attention projections (ClippableLinear)
            for proj in &["q_proj", "k_proj", "v_proj", "o_proj"] {
                let w_key = format!("{}.self_attn.{}.weight", prefix, proj);
                if let Some(w) = params.get(&w_key) {
                    let cl = match *proj {
                        "q_proj" => &mut layer.self_attn.q_proj,
                        "k_proj" => &mut layer.self_attn.k_proj,
                        "v_proj" => &mut layer.self_attn.v_proj,
                        "o_proj" => &mut layer.self_attn.o_proj,
                        _ => unreachable!(),
                    };
                    cl.linear.set_weight(w)?;
                }

                // Clip bounds (only when use_clipped_linears is true)
                if vc.use_clipped_linears {
                    let cl = match *proj {
                        "q_proj" => &mut layer.self_attn.q_proj,
                        "k_proj" => &mut layer.self_attn.k_proj,
                        "v_proj" => &mut layer.self_attn.v_proj,
                        "o_proj" => &mut layer.self_attn.o_proj,
                        _ => unreachable!(),
                    };
                    let base = format!("{}.self_attn.{}", prefix, proj);
                    if let (Some(imin), Some(imax), Some(omin), Some(omax)) = (
                        params.get(&format!("{}.input_min", base)),
                        params.get(&format!("{}.input_max", base)),
                        params.get(&format!("{}.output_min", base)),
                        params.get(&format!("{}.output_max", base)),
                    ) {
                        imin.eval();
                        imax.eval();
                        omin.eval();
                        omax.eval();
                        cl.set_clip_bounds(
                            imin.item_at_float32(0)? as f64,
                            imax.item_at_float32(0)? as f64,
                            omin.item_at_float32(0)? as f64,
                            omax.item_at_float32(0)? as f64,
                        );
                    }
                }
            }

            // Q/K norm weights (VisionRMSNorm — has learnable weight)
            if let Some(w) = params.get(&format!("{}.self_attn.q_norm.weight", prefix)) {
                layer.self_attn.q_norm.weight = w.clone();
            }
            if let Some(w) = params.get(&format!("{}.self_attn.k_norm.weight", prefix)) {
                layer.self_attn.k_norm.weight = w.clone();
            }
            // V norm: VisionRMSNormNoScale — no learnable params, nothing to load

            // MLP projections (ClippableLinear)
            for proj in &["gate_proj", "up_proj", "down_proj"] {
                let w_key = format!("{}.mlp.{}.weight", prefix, proj);
                if let Some(w) = params.get(&w_key) {
                    let cl = match *proj {
                        "gate_proj" => &mut layer.mlp.gate_proj,
                        "up_proj" => &mut layer.mlp.up_proj,
                        "down_proj" => &mut layer.mlp.down_proj,
                        _ => unreachable!(),
                    };
                    cl.linear.set_weight(w)?;
                }

                if vc.use_clipped_linears {
                    let cl = match *proj {
                        "gate_proj" => &mut layer.mlp.gate_proj,
                        "up_proj" => &mut layer.mlp.up_proj,
                        "down_proj" => &mut layer.mlp.down_proj,
                        _ => unreachable!(),
                    };
                    let base = format!("{}.mlp.{}", prefix, proj);
                    if let (Some(imin), Some(imax), Some(omin), Some(omax)) = (
                        params.get(&format!("{}.input_min", base)),
                        params.get(&format!("{}.input_max", base)),
                        params.get(&format!("{}.output_min", base)),
                        params.get(&format!("{}.output_max", base)),
                    ) {
                        imin.eval();
                        imax.eval();
                        omin.eval();
                        omax.eval();
                        cl.set_clip_bounds(
                            imin.item_at_float32(0)? as f64,
                            imax.item_at_float32(0)? as f64,
                            omin.item_at_float32(0)? as f64,
                            omax.item_at_float32(0)? as f64,
                        );
                    }
                }
            }

            // 4 block norms (standard RMSNorm — has weight)
            for (norm_name, norm_ref) in [
                ("input_layernorm", &mut layer.input_layernorm),
                (
                    "post_attention_layernorm",
                    &mut layer.post_attention_layernorm,
                ),
                (
                    "pre_feedforward_layernorm",
                    &mut layer.pre_feedforward_layernorm,
                ),
                (
                    "post_feedforward_layernorm",
                    &mut layer.post_feedforward_layernorm,
                ),
            ] {
                if let Some(w) = params.get(&format!("{}.{}.weight", prefix, norm_name)) {
                    norm_ref.set_weight(w)?;
                }
            }
        }

        // Standardization parameters (only present when standardize=true)
        if let Some(w) = params.get("vision_tower.std_bias") {
            vision_tower.std_bias = Some(w.clone());
        }
        if let Some(w) = params.get("vision_tower.std_scale") {
            vision_tower.std_scale = Some(w.clone());
        }
    }

    apply_embed_vision_projection(inner, params, per_layer_quant, default_plq)?;

    info!("Vision weights applied successfully");
    Ok(())
}

/// Load the shared `embed_vision.embedding_projection` weight. Used by both the
/// SigLIP tower path and the unified encoder-free path.
///
/// Affine-quantized checkpoints (e.g. Q8) ship this projection in packed form,
/// so route through `Linear::load_quantized` when `.scales` is present. The
/// dense `set_weight` path otherwise trips the shape guard.
pub fn apply_embed_vision_projection(
    inner: &mut Gemma4Inner,
    params: &HashMap<String, MxArray>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<()> {
    let Some(embedder) = inner.embed_vision.as_mut() else {
        return Ok(());
    };
    let proj_prefix = "embed_vision.embedding_projection";
    let vision_plq = per_layer_quant
        .get(proj_prefix)
        .copied()
        .unwrap_or(default_plq);
    if vision_plq.mode != PerLayerMode::Affine
        && params.contains_key(&format!("{}.scales", proj_prefix))
    {
        return Err(Error::from_reason(format!(
            "gemma4 {} load: Non-affine FP mode {:?} is not supported; affine only",
            proj_prefix, vision_plq.mode
        )));
    }
    ensure_affine_biases_present(params, proj_prefix, vision_plq.mode, "gemma4")?;
    if params.contains_key(&format!("{}.scales", proj_prefix))
        && let Some(w) = params.get(&format!("{}.weight", proj_prefix))
    {
        let scales = params
            .get(&format!("{}.scales", proj_prefix))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Missing {}.scales for quantized vision embedding projection",
                    proj_prefix
                ))
            })?;
        let biases = params.get(&format!("{}.biases", proj_prefix));
        embedder.embedding_projection.load_quantized(
            w,
            scales,
            biases,
            vision_plq.group_size,
            vision_plq.bits,
        )?;
    } else if let Some(w) = params.get(&format!("{}.weight", proj_prefix)) {
        // Dense fallback — dtype-guarded: a packed/int8 `.weight` whose
        // `.scales` sidecar was stripped lands here (the quantized branch
        // above keys on `.scales` presence), and an unguarded `set_weight`
        // would install non-float storage into the dense linear (the shape
        // can validate while the dtype is garbage).
        ensure_dense_weight_floating(&format!("{}.weight", proj_prefix), w)?;
        embedder.embedding_projection.set_weight(w)?;
    }
    Ok(())
}

/// Load the encoder-free unified `embed_audio.embedding_projection` weight.
///
/// Mirrors [`apply_embed_vision_projection`]: dense bf16 `.weight` in the real
/// `gemma-4-12b-it` checkpoint, routed through `load_quantized` if an affine
/// `.scales` sidecar is present. No-op when the model has no audio embedder.
pub fn apply_audio_weights(
    inner: &mut Gemma4Inner,
    params: &HashMap<String, MxArray>,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    let Some(embedder) = inner.embed_audio.as_mut() else {
        return Ok(());
    };
    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);

    let proj_prefix = "embed_audio.embedding_projection";
    let audio_plq = per_layer_quant
        .get(proj_prefix)
        .copied()
        .unwrap_or(default_plq);
    if audio_plq.mode != PerLayerMode::Affine
        && params.contains_key(&format!("{}.scales", proj_prefix))
    {
        return Err(Error::from_reason(format!(
            "gemma4 {} load: Non-affine FP mode {:?} is not supported; affine only",
            proj_prefix, audio_plq.mode
        )));
    }
    ensure_affine_biases_present(params, proj_prefix, audio_plq.mode, "gemma4")?;
    if params.contains_key(&format!("{}.scales", proj_prefix))
        && let Some(w) = params.get(&format!("{}.weight", proj_prefix))
    {
        let scales = params
            .get(&format!("{}.scales", proj_prefix))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Missing {}.scales for quantized audio embedding projection",
                    proj_prefix
                ))
            })?;
        let biases = params.get(&format!("{}.biases", proj_prefix));
        embedder.embedding_projection.load_quantized(
            w,
            scales,
            biases,
            audio_plq.group_size,
            audio_plq.bits,
        )?;
    } else if let Some(w) = params.get(&format!("{}.weight", proj_prefix)) {
        ensure_dense_weight_floating(&format!("{}.weight", proj_prefix), w)?;
        embedder.embedding_projection.set_weight(w)?;
    }
    info!("Audio weights applied successfully");
    Ok(())
}

/// Load the unified encoder-free vision embedder weights:
/// `vision_embedder.{patch_ln1,patch_ln2,pos_norm}.{weight,bias}`,
/// `vision_embedder.patch_dense.{weight,bias}`, and
/// `vision_embedder.pos_embedding`. All are dense bf16 in the checkpoint.
pub fn apply_unified_vision_embedder_weights(
    ve: &mut super::vision_embedder::Gemma4UnifiedVisionEmbedder,
    params: &HashMap<String, MxArray>,
) -> Result<()> {
    use crate::nn::LayerNorm;

    let eps = ve.eps();
    let load_layernorm = |name: &str| -> Result<Option<LayerNorm>> {
        let w = params.get(&format!("vision_embedder.{name}.weight"));
        let b = params.get(&format!("vision_embedder.{name}.bias"));
        match (w, b) {
            (Some(w), b) => Ok(Some(LayerNorm::from_weights(w, b, Some(eps))?)),
            _ => Ok(None),
        }
    };

    if let Some(ln) = load_layernorm("patch_ln1")? {
        ve.patch_ln1 = ln;
    }
    if let Some(ln) = load_layernorm("patch_ln2")? {
        ve.patch_ln2 = ln;
    }
    if let Some(ln) = load_layernorm("pos_norm")? {
        ve.pos_norm = ln;
    }

    if let Some(w) = params.get("vision_embedder.patch_dense.weight") {
        ve.patch_dense.set_weight(w)?;
    }
    if let Some(b) = params.get("vision_embedder.patch_dense.bias") {
        ve.patch_dense.set_bias(Some(b))?;
    }
    if let Some(w) = params.get("vision_embedder.pos_embedding") {
        ve.pos_embedding = w.clone();
    }
    Ok(())
}

/// Resolve the target's `use_block_paged_cache` against a resolved draft.
///
/// `explicit` is the value the checkpoint's `config.json` carried (`None`
/// when the key is absent, which is the shipping case — no gemma4 checkpoint
/// writes it). `draft_source` is `Some(label)` once a draft checkpoint has
/// been resolved, where `label` names how it was requested, and `None` when
/// there is no draft at all.
///
/// Draft turns still execute with their flat target caches, but the resident
/// target may keep its grouped paged pools for ordinary autoregressive turns.
/// The scheduler drains before a draft command, so the two storage modes never
/// mutate concurrently. This mirrors vLLM's request-level feature routing:
/// an optional proposer does not globally disable the target's batch-capable
/// KV manager.
pub fn resolve_gemma4_draft_paged_cache(
    explicit: Option<bool>,
    _draft_source: Option<&str>,
) -> Option<bool> {
    explicit
}

impl Gemma4Inner {
    /// Load a Gemma4Inner from a directory containing safetensors and config.json.
    ///
    /// All weight loading happens synchronously (designed to run on the model thread).
    ///
    /// Returns the constructed inner alongside a deterministic model-owned
    /// weight-byte total for the cache-limit coordinator: checkpoint-backed
    /// arrays plus any additional load-time weight reconstructions retained by
    /// the model. See `cache_limit.rs` module docs for why this deterministic
    /// measurement is preferred over a process-wide `get_active_memory()`
    /// delta.
    ///
    /// `draft_model_path` optionally points at a draft checkpoint directory
    /// (DSpark or assistant — probed from its config.json) loaded alongside
    /// the target for speculative decoding. When it is omitted, a draft in
    /// `<model_path>/draft/` is discovered automatically. Draft decoding uses
    /// a scheduler-owned flat target-cache lane while the same loaded target
    /// retains grouped paged pools for ordinary AR/media owners.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn load_from_dir(model_path: &str, draft_model_path: Option<&str>) -> Result<(Self, u64)> {
        Self::load_from_source(model_path, None, draft_model_path)
    }

    /// With `preload_input`, `model_path` is the GGUF's asset directory and
    /// the weights come from the in-memory import.
    pub(crate) fn load_from_source(
        model_path: &str,
        preload_input: Option<PreloadInput>,
        draft_model_path: Option<&str>,
    ) -> Result<(Self, u64)> {
        let path = Path::new(model_path);

        let resolved_draft_model_path = resolve_draft_model_path(path, draft_model_path)?;
        let draft_source = if draft_model_path.is_some() {
            "draft_model_path"
        } else {
            "embedded draft/ checkpoint"
        };
        if draft_model_path.is_none()
            && let Some(embedded) = resolved_draft_model_path.as_deref()
        {
            info!(
                "[gemma4] Embedded draft checkpoint discovered: {}",
                embedded.display()
            );
        }

        // Parse config plus the nested text dtype used to gate the lossless
        // affine-sidecar load optimization. A top-level dtype alone is not a
        // sufficient text activation contract for unified checkpoints.
        let parsed_config = parse_config_with_load_metadata(path)?;
        let text_config_explicitly_bfloat16 = parsed_config.text_config_explicitly_bfloat16;
        let mut config = parsed_config.config;

        // Preserve the target cache policy even when a draft resolves. The
        // scheduler selects the flat speculative lane per request instead of
        // suppressing the target's paged capability at load time.
        config.use_block_paged_cache = resolve_gemma4_draft_paged_cache(
            config.use_block_paged_cache,
            resolved_draft_model_path.is_some().then_some(draft_source),
        );

        // Merge stop tokens and sampling defaults from generation_config.json
        let gen_defaults = parse_generation_defaults(path);
        if !gen_defaults.eos_token_ids.is_empty() {
            let mut ids: std::collections::HashSet<i32> =
                config.eos_token_ids.iter().copied().collect();
            for id in gen_defaults.eos_token_ids {
                if let Ok(id) = i32::try_from(id) {
                    ids.insert(id);
                }
            }
            config.eos_token_ids = ids.into_iter().collect();
            config.eos_token_ids.sort();
        }
        if gen_defaults.temperature.is_some() {
            config.default_temperature = gen_defaults.temperature;
        }
        if gen_defaults.top_k.is_some() {
            config.default_top_k = gen_defaults.top_k;
        }
        if gen_defaults.top_p.is_some() {
            config.default_top_p = gen_defaults.top_p;
        }
        let num_global = config
            .layer_types
            .iter()
            .filter(|t| t.as_str() == "full_attention")
            .count();
        if config.enable_moe_block {
            info!(
                "Gemma4 MoE config: {}L ({}g+{}s), h={}, heads={}, kv_heads={}, head_dim={}/{}, sliding_window={}, experts={}, top_k={}, moe_inter={}, k_eq_v={}",
                config.num_hidden_layers,
                num_global,
                config.num_hidden_layers as usize - num_global,
                config.hidden_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                config.global_head_dim.unwrap_or(config.head_dim),
                config.sliding_window,
                config.num_experts.unwrap_or(0),
                config.top_k_experts.unwrap_or(0),
                config.moe_intermediate_size.unwrap_or(0),
                config.attention_k_eq_v,
            );
        } else {
            info!(
                "Gemma4 config: {}L ({}g+{}s), h={}, heads={}, kv_heads={}, head_dim={}/{}, sliding_window={}",
                config.num_hidden_layers,
                num_global,
                config.num_hidden_layers as usize - num_global,
                config.hidden_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                config.global_head_dim.unwrap_or(config.head_dim),
                config.sliding_window,
            );
        }

        // Converted unified checkpoints keep the encoder-free vision/audio
        // tensors from GGUF mmproj in `vision.safetensors`; a plain
        // `vision_config` reads the gemma4v tower from the same file when the
        // native prepare produced it. Text-only unified configs and plain
        // Gemma checkpoints without a `vision_config` continue loading only
        // the main checkpoint.
        // Cold-tier persistence intent, resolved BEFORE the mmap so the
        // shard-identity bracket can open on the pre-mmap snapshot.
        // Precedence: explicit config > `MLX_PERSIST_PAGED_CACHE` > off.
        let persist_env = std::env::var("MLX_PERSIST_PAGED_CACHE").ok();
        // Gemma4's full-attention chain and grouped sliding sidecar restore one
        // exact boundary atomically. The native allowlist remains the final
        // fail-closed gate before this loader attaches persistence.
        let persist_cold =
            resolve_persist_cold("gemma4", persist_env.as_deref(), config.persist_paged_cache);
        let gguf_identity = preload_input.as_ref().map(PreloadInput::identity);
        let checkpoint_files = CheckpointFiles::new(path, gguf_identity.as_ref());
        let mut checkpoint_load = CheckpointLoadGuard::before_read(checkpoint_files, persist_cold);

        let _free_released = GgufPreloadGuard::enter(preload_input.is_some());
        let (mut params, ple_shards) =
            load_gemma_weights(path, &config, preload_input, ple_shard_byte_budget())?;

        checkpoint_load.record_read();

        // WATCHDOG / cold-mmap pre-warm — must precede the FIRST GPU eval
        // of any mmap-backed weight (FP8 dequant in `dequant_fp8_weights`,
        // `sanitize_weights`, the MoE gate/up concatenate fusion below,
        // `apply_weights`, and the final `materialize_weights`). On a slow/cold
        // mmap source (e.g. a model served off a USB SSD) the first GPU op to
        // page-fault a cold region can exceed the macOS GPU command-buffer
        // watchdog (~5 s) and abort uncatchably. Reading the shards on the CPU
        // first makes every later eval hit resident pages. See
        // `prewarm_checkpoint_pages`.
        prewarm_checkpoint_pages(path);

        info!("Loaded {} tensors from safetensors", params.len());

        // FP8 dequantization (if applicable)
        dequant_fp8_weights(&mut params, DType::BFloat16)?;

        // Sanitize weights
        let mut params = sanitize_weights(&mut params, &config)?;
        info!("Sanitized to {} tensors", params.len());

        // Validate required weights are present
        validate_required_weights(&params, &config, ple_shards.is_some())?;

        // Fuse split MoE expert weights: replace separate gate_proj + up_proj
        // with a single gate_up_proj BEFORE apply_weights. This ensures the
        // model and `params` share the same fused MxArray (no duplication) and
        // saves ~30 GB that would otherwise be held by redundant split arrays.
        if config.enable_moe_block {
            for i in 0..config.num_hidden_layers as usize {
                let prefix = format!("layers.{}", i);

                // Fuse split gate+up .weight into a single gate_up_proj
                let gate_key = format!("{}.experts.switch_glu.gate_proj.weight", prefix);
                let up_key = format!("{}.experts.switch_glu.up_proj.weight", prefix);
                if let (Some(gate), Some(up)) = (params.remove(&gate_key), params.remove(&up_key)) {
                    let fused = MxArray::concatenate(&gate, &up, 1)?;
                    params.insert(format!("{}.experts.gate_up_proj.weight", prefix), fused);
                }

                // Fuse split gate+up .scales for quantized checkpoints
                let gate_scales = format!("{}.experts.switch_glu.gate_proj.scales", prefix);
                let up_scales = format!("{}.experts.switch_glu.up_proj.scales", prefix);
                if let (Some(gs), Some(us)) =
                    (params.remove(&gate_scales), params.remove(&up_scales))
                {
                    let fused = MxArray::concatenate(&gs, &us, 1)?;
                    params.insert(format!("{}.experts.gate_up_proj.scales", prefix), fused);
                }

                // Fuse split gate+up .biases for quantized checkpoints (affine mode)
                let gate_biases = format!("{}.experts.switch_glu.gate_proj.biases", prefix);
                let up_biases = format!("{}.experts.switch_glu.up_proj.biases", prefix);
                if let (Some(gb), Some(ub)) =
                    (params.remove(&gate_biases), params.remove(&up_biases))
                {
                    let fused = MxArray::concatenate(&gb, &ub, 1)?;
                    params.insert(format!("{}.experts.gate_up_proj.biases", prefix), fused);
                }

                // Remap split down_proj .weight so apply_weights and C++ path both find it
                let down_split = format!("{}.experts.switch_glu.down_proj.weight", prefix);
                let down_fused = format!("{}.experts.down_proj.weight", prefix);
                if !params.contains_key(&down_fused)
                    && let Some(w) = params.remove(&down_split)
                {
                    params.insert(down_fused, w);
                }

                // Remap split down_proj .scales
                let down_scales_split = format!("{}.experts.switch_glu.down_proj.scales", prefix);
                let down_scales_fused = format!("{}.experts.down_proj.scales", prefix);
                if !params.contains_key(&down_scales_fused)
                    && let Some(s) = params.remove(&down_scales_split)
                {
                    params.insert(down_scales_fused, s);
                }

                // Remap split down_proj .biases
                let down_biases_split = format!("{}.experts.switch_glu.down_proj.biases", prefix);
                let down_biases_fused = format!("{}.experts.down_proj.biases", prefix);
                if !params.contains_key(&down_biases_fused)
                    && let Some(b) = params.remove(&down_biases_split)
                {
                    params.insert(down_biases_fused, b);
                }
            }
        }

        // Create inner model
        let mut inner = Gemma4Inner::new(config.clone())?;

        // Resolve quantization parameters from config.json so the apply path
        // picks the right packing for this checkpoint. This is required for
        // any non-default (e.g. 8-bit) quantized build — the default 4-bit
        // constants produce wrong shapes for `embed_tokens` and wrong kernel
        // parameters for every QuantizedLinear. Also reads:
        //   * `quantization.mode` (top-level) — drives the fallback for
        //     layers without an explicit per-layer override (load-bearing
        //     for mixed MXFP4 + affine checkpoints; `is_mxfp8_checkpoint` is
        //     ambiguous when MXFP4 scales — also uint8 — are present).
        //   * Per-layer overrides — for mixed-recipe checkpoints
        //     (e.g. mxfp4 attention + mxfp8 MoE experts).
        let (quant_bits, quant_group_size, top_level_mode, mut per_layer_quant) =
            load_quant_settings_from_disk(path, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;

        // Conversion writes per-layer overrides under split MoE expert prefixes
        // (`layers.N.experts.switch_glu.{gate,up,down}_proj`), but the
        // load-time tensor fusion produces fused names
        // (`layers.N.experts.{gate_up_proj,down_proj}`). Synthesize the
        // fused entries so `try_build_qsl` finds the right per-layer mode for
        // mixed-recipe checkpoints (e.g. mxfp4 attention + mxfp8 experts).
        if config.enable_moe_block {
            merge_split_experts_into_fused(&mut per_layer_quant, config.num_hidden_layers as usize);
        }

        // BF16 text activations + exact GGUF Q4_0 FP16 affine sidecars promote
        // to FP32 inside MLX QMM on every call. Hoist that exact widening once
        // into the sanitized runtime map, after mode metadata and MoE fused
        // prefixes are final but before builders clone/materialize the arrays.
        widen_bf16_affine_text_qmm_sidecars(
            &mut params,
            text_config_explicitly_bfloat16,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
            &parsed_config.symmetric_zero_points,
        )?;

        // The embedding is the one quantized tensor whose VALUE becomes the
        // residual stream, so it is the one group the widening above leaves
        // alone and this retargets.
        if text_config_explicitly_bfloat16 && align_bf16_affine_embedding_sidecars(&mut params)? {
            info!(
                "Aligned the packed embedding's affine sidecars with the checkpoint's bf16 text dtype"
            );
        }

        // gemma-4-E2B's `embed_tokens_per_layer.weight` is a single ~4GB tensor
        // that can exceed the Metal per-buffer cap on memory-constrained
        // devices, where the whole-tensor materialize eval below would fail to
        // allocate one buffer. Shard it across sub-cap arrays (streamed from the
        // file) before apply_weights so the dense PLE-load branch is skipped and
        // the forward gathers across shards.
        maybe_shard_ple_embedding(&mut inner, &mut params, path, ple_shards)?;

        // Checkpoint byte total of the text map BEFORE installation:
        // `apply_weights_mut` releases the row-major sources of Tiled64
        // K-quant projections from `params` (the model owns same-sized tiled
        // copies), so the map afterwards under-counts the resident weights.
        let text_params_bytes: u64 = params_weight_bytes(&params);

        // Apply weights
        let plain_fp8_residency = apply_weights_mut(
            &mut inner,
            &mut params,
            &config,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
        )?;

        // Apply vision weights (if vision_config present)
        apply_vision_weights(
            &mut inner,
            &params,
            &config,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
        )?;

        // A config that declares the SigLIP tower over a checkpoint with no
        // vision tensors loads TEXT-ONLY (the Unsloth UD GGUF shape; see
        // `validate_required_weights`). The tower was constructed from the
        // config, so it must be dropped rather than left unloaded: otherwise
        // `image_path_loaded()` would report an image path whose projections are
        // constructor-random. Dropping it makes the NAPI `supportsImages()`
        // snapshot and the chat image guard reject image turns loudly, exactly
        // as the dense Qwen3.5 loader leaves `vision_encoder = None` when the
        // checkpoint carries no vision tensors.
        if !params.keys().any(|key| is_gemma4_vision_weight_key(key))
            && config.vision_config.is_some()
        {
            warn!(
                "Gemma4: config declares a vision tower but the checkpoint ships no vision \
                 tensors — loading text-only; image turns will be rejected. Supply the \
                 model's supported media projector to enable them."
            );
            inner.drop_vision_stack();
        }

        // Apply the encoder-free audio projection (unified checkpoints only).
        apply_audio_weights(
            &mut inner,
            &params,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
        )?;

        // Materialize weights in chunked evals to avoid Metal command buffer
        // timeouts on large models. Without this, weights remain as lazy mmap
        // references and every decode step re-reads ~48GB from disk.
        let weights_resident = {
            let mut weight_refs: Vec<&MxArray> = params.values().collect();
            // PLE shards live outside `params` (their oversized source key was
            // removed); materialize them too. Each shard is sub-cap, so the
            // chunked eval allocates fine.
            if let Some(ple) = inner.ple.as_ref() {
                weight_refs.extend(ple.embed_tokens_per_layer.shard_arrays());
            }
            if !defer_plain_fp8_materialization() {
                weight_refs.extend(plain_fp8_residency.arrays());
            }
            crate::array::memory::materialize_weights(&weight_refs)?
        };

        if persist_cold {
            // Fail-closed revalidation bracketing the WHOLE
            // load-to-materialize-to-fingerprint span, identical in shape to the
            // qwen3 loader's: compute the content fingerprint FIRST (it reads the
            // shards), then re-stat and require shard identity to be unchanged
            // across [before-mmap .. at-mmap .. after the fingerprint read]. Only
            // then attach. Any change at any checkpoint — or an unreadable shard —
            // means the fingerprint could describe a different revision than the
            // weights the mmap actually loaded, so leave persistence off.
            //
            // Both steps sit BELOW `materialize_weights` and take its
            // `WeightsResident` witness. MLX preads shard bytes lazily through a
            // held fd, so an identity read above that pass would leave a window in
            // which a same-inode in-place rewrite binds persisted KV to bytes this
            // process never ran — and nothing re-derives the identity at read time.
            //
            // The gemma4 context additionally carries a `ColdSidecarPolicy`, so
            // attaching it also arms the reconcile-down restore and the
            // auxiliary-state obligation the sliding prefill discharges.
            if let Some(ctx) = inner.build_cold_tier_context(checkpoint_files, &weights_resident) {
                if checkpoint_load.stable_after_fingerprint() {
                    inner.attach_cold_tier(ctx, &weights_resident);
                } else {
                    tracing::warn!(
                        "cold-tier persistence disabled for {model_path}: model directory \
                         changed during load (shard identity mismatch); KV persistence stays \
                         off for safety"
                    );
                }
            }
        }

        // Gemma4's forward runs entirely through primitive-op FFI that takes
        // weight arrays by POINTER (from this Rust `inner`/`params`), so there
        // is no process-global weight table to populate and nothing to register
        // here. `inner.model_id` (drawn from gemma4's private `MODEL_ID_COUNTER`
        // in `model.rs`) is a
        // purely local per-instance handle surfaced to NAPI; it is not a
        // routing key and never leaves this process state.

        // NOTE: the cache-limit coordinator registration happens in
        // `Gemma4Model::load_from_dir` after this function returns,
        // using the deterministic weight-byte total returned below
        // (no active-memory sampling). The 1.75x multiplier on top of
        // that baseline covers the warmup forward pass and any lazy
        // post-load scratch. See `cache_limit.rs` module docs.

        // Load tokenizer
        let tokenizer_path = path.join("tokenizer.json");
        if tokenizer_path.exists() {
            let tokenizer = Qwen3Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {}", e)))?;
            inner.set_tokenizer(Arc::new(tokenizer));
            info!("Tokenizer loaded");
        }

        // Warmup: run dummy tokens through the full model to trigger
        // Metal shader compilation at load time rather than on the first real
        // inference call. Without this, the first chat-session turn is ~100x
        // slower than subsequent turns due to JIT shader compilation.
        if std::env::var("GEMMA4_NO_WARMUP").is_err() {
            let warmup_start = std::time::Instant::now();
            warmup_forward(&inner)?;
            let active_after = crate::array::get_active_memory();
            info!(
                "[gemma4] Warmup forward pass: {:.1}ms ({:.2} GB active)",
                warmup_start.elapsed().as_secs_f64() * 1000.0,
                active_after / 1e9,
            );
        }

        // Draft model — loaded AFTER the target body so its geometry
        // validation runs against the fully-parsed target config. The kind
        // probe reads the draft config.json ONCE to pick the variant; each
        // variant's strict loader errors propagate verbatim (they carry the
        // guard-rail messages: geometry pins, bf16-only gates, tensor-set
        // completeness).
        if let Some(draft_path) = resolved_draft_model_path.as_deref() {
            // Same cold-mmap pre-warm as the target shards: the draft's
            // first forward must not page-fault a cold region on the GPU.
            prewarm_checkpoint_pages(draft_path);
            let draft = load_draft_variant(draft_path, &config)?;
            match &draft {
                Gemma4Draft::Dspark(d) => info!(
                    "[gemma4] DSpark draft model loaded: {} layers, block_size={}, target_layer_ids={:?}",
                    d.num_layers(),
                    d.config.block_size,
                    d.config.target_layer_ids,
                ),
                Gemma4Draft::Assistant(a) => info!(
                    "[gemma4] assistant draft model loaded: {} layers, draft hidden={}, backbone={}",
                    a.num_layers(),
                    a.config.text_config.hidden_size,
                    a.config.backbone_hidden_size,
                ),
            }
            // Materialize the draft's mmap-backed tensors NOW, with the same
            // chunked mechanism as the target's pass below: left lazy, the
            // FIRST speculative forward would page-fault the whole multi-GB
            // checkpoint from cold mmap mid-GPU-work (the qwen3.5 cold-mmap
            // load-watchdog failure class the target pass exists to prevent).
            // `collect_weight_arrays` enumerates every checkpoint tensor —
            // byte-coverage pinned per variant by the
            // `collect_weight_arrays_covers_every_checkpoint_tensor` tests.
            let draft_weights = draft.collect_weight_arrays();
            let draft_refs: Vec<&MxArray> = draft_weights.iter().collect();
            crate::array::memory::materialize_weights(&draft_refs)?;
            inner.draft = Some(draft);
        }

        // Deterministic weight-byte total for the cache-limit coordinator.
        // Start with the still-live checkpoint-backed `params` map before it
        // is dropped at end-of-function, then fold in model-owned arrays that
        // were created or moved outside that map. `saturating_add` guards
        // against overflow on a corrupted checkpoint.
        let mut weight_bytes: u64 = text_params_bytes;
        // Plain E4M3 linears retain their serialized Uint8 weight + scales
        // (already counted through `params`) and also own a reconstructed BF16
        // weight for the A16 matmul fallback. Count that additional resident
        // array exactly once for every successfully installed linear.
        weight_bytes = weight_bytes.saturating_add(plain_fp8_residency.nbytes());
        // The PLE shards were removed from `params` (their oversized source key
        // is gone) but are still model-owned resident weights. Count them too,
        // mirroring the materialize pass above; omitting their ~4GB would
        // under-report the footprint and inflate the cache cap on exactly the
        // constrained devices this sharding targets.
        if let Some(ple) = inner.ple.as_ref() {
            for shard in ple.embed_tokens_per_layer.shard_arrays() {
                weight_bytes = weight_bytes.saturating_add(shard.nbytes() as u64);
            }
        }
        // The draft's checkpoint tensors are model-owned resident weights
        // too (~GBs of bf16 for the 12B DSpark draft); fold them in so
        // the cache-limit coordinator sees the true footprint instead of
        // silently over-granting cache on draft-loaded sessions.
        if let Some(draft) = inner.draft.as_ref() {
            weight_bytes = weight_bytes.saturating_add(draft.weight_bytes());
        }

        Ok((inner, weight_bytes))
    }
}

/// Checkpoint identity fields of a draft config.json, read ONCE by
/// [`load_draft_variant`] to pick the [`Gemma4Draft`] variant before handing
/// the directory to that variant's strict loader (which re-parses the full
/// config under its own schema).
#[derive(serde::Deserialize)]
struct DraftKindProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
}

/// Probe the draft checkpoint's kind and run the matching loader:
/// `model_type` in [`super::assistant::ASSISTANT_MODEL_TYPES`] routes to the
/// assistant loader, an `architectures` entry of
/// [`super::dspark::DSPARK_ARCHITECTURE`] to the DSpark loader; anything
/// else is a hard error naming both accepted kinds.
pub fn load_draft_variant(draft_path: &Path, target: &Gemma4Config) -> Result<Gemma4Draft> {
    let config_path = draft_path.join("config.json");
    let raw = fs::read_to_string(&config_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read draft config {}: {e}",
            config_path.display()
        ))
    })?;
    let probe: DraftKindProbe = serde_json::from_str(&raw).map_err(|e| {
        Error::from_reason(format!(
            "Failed to parse draft config {}: {e}",
            config_path.display()
        ))
    })?;
    if probe
        .model_type
        .as_deref()
        .is_some_and(|t| super::assistant::ASSISTANT_MODEL_TYPES.contains(&t))
    {
        return Ok(Gemma4Draft::Assistant(super::assistant::load_draft_model(
            draft_path, target,
        )?));
    }
    if probe
        .architectures
        .iter()
        .any(|a| a == super::dspark::DSPARK_ARCHITECTURE)
    {
        return Ok(Gemma4Draft::Dspark(super::dspark::load_draft_model(
            draft_path,
            target.hidden_size as i64,
            target.vocab_size as i64,
            target.num_hidden_layers as usize,
        )?));
    }
    Err(Error::from_reason(format!(
        "Unrecognized gemma4 draft checkpoint {}: expected an assistant draft (model_type one of \
         {:?}) or a DSpark draft (architectures containing {:?}); got model_type {:?}, \
         architectures {:?}",
        config_path.display(),
        super::assistant::ASSISTANT_MODEL_TYPES,
        super::dspark::DSPARK_ARCHITECTURE,
        probe.model_type,
        probe.architectures,
    )))
}

impl Gemma4Model {
    /// Load a Gemma4 SafeTensors directory or GGUF file/directory with its
    /// config, tokenizer assets, and optional unified media companion.
    ///
    /// Spawns a dedicated model thread. The init_fn runs all weight loading on
    /// that thread, then the thread enters its command loop.
    pub async fn load_from_dir(
        model_path: &str,
        options: Option<super::model::Gemma4LoadOptions>,
    ) -> Result<Self> {
        let path = Path::new(model_path);
        let mut draft_model_path = options.and_then(|o| o.draft_model_path);
        let lease = CheckpointLeaseGuard::resolve(path, NativeGgufFamily::Gemma4).await?;
        // A GGUF keeps sibling draft discovery from the directory it was
        // given in; an explicit draft option still wins.
        if matches!(lease.source(), CheckpointSource::Gguf(_))
            && draft_model_path.is_none()
            && !path.join(GGUF_SOURCE_FILE).is_file()
        {
            let dir = if path.is_dir() {
                path
            } else {
                path.parent().unwrap_or(Path::new("."))
            };
            draft_model_path = resolve_draft_model_path(dir, None)?
                .map(|path| path.to_string_lossy().into_owned());
        }
        let loaded = Self::load_with_source(lease.source(), draft_model_path).await?;
        lease.commit();
        Ok(loaded)
    }

    /// The caller releases `source`'s lease when this fails.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) async fn load_with_source(
        source: &CheckpointSource,
        draft_model_path: Option<String>,
    ) -> Result<Self> {
        Self::load_with_source_inner(source, draft_model_path).await
    }

    /// The caller releases `source`'s lease when this fails.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub async fn load_with_source(
        source: &CheckpointSource,
        draft_model_path: Option<String>,
    ) -> Result<Self> {
        Self::load_with_source_inner(source, draft_model_path).await
    }

    async fn load_with_source_inner(
        source: &CheckpointSource,
        draft_model_path: Option<String>,
    ) -> Result<Self> {
        let model_path = source.asset_dir().to_string_lossy().into_owned();
        let preload_input = match source {
            CheckpointSource::Dir(_) => None,
            CheckpointSource::Gguf(checkpoint) => {
                checkpoint.check_asset_config()?;
                Some(checkpoint.preload_input(false))
            }
        };

        let (
            thread,
            (
                model_id,
                has_vision,
                has_audio,
                guards,
                paged_active,
                max_concurrent_sequences,
                draft_active,
            ),
        ) = spawn_loaded_model_thread(
            "Model thread exited during load",
            move || {
                let (inner, weight_bytes) = Gemma4Inner::load_from_source(
                    &model_path,
                    preload_input,
                    draft_model_path.as_deref(),
                )?;
                let pool_bytes = inner
                    .kv_cache_coordinator
                    .as_ref()
                    .map(super::model::Gemma4KVCacheCoordinator::pool_allocated_bytes)
                    .transpose()
                    .map_err(Error::from_reason)?
                    .unwrap_or(0);
                let guards = register_loaded_weights_and_pool(weight_bytes, pool_bytes, None);
                let model_id = inner.model_id;
                let has_vision = inner.image_path_loaded();
                let has_audio = inner.embed_audio.is_some();
                let paged_active = inner.kv_cache_coordinator.is_some();
                let max_concurrent_sequences =
                    crate::engine::hybrid_scheduler::scheduler_max_num_seqs_for(
                        inner
                            .kv_cache_coordinator
                            .as_ref()
                            .map_or(1, |coordinator| {
                                coordinator.max_concurrent_sequences() as usize
                            }),
                    ) as u32;
                let draft_active = inner.draft.is_some();
                Ok((
                    super::model::Gemma4SchedulerState::new(inner)?,
                    (
                        model_id,
                        has_vision,
                        has_audio,
                        guards,
                        paged_active,
                        max_concurrent_sequences,
                        draft_active,
                    ),
                ))
            },
            |state, receiver| state.drive(receiver),
        )
        .await?;

        let cache_limit_guard = guards.cache_limit;
        let pool_cache_limit_guard = guards.pool_cache_limit;

        Ok(Gemma4Model {
            thread: Some(thread),
            model_id,
            has_vision,
            has_audio,
            initialized: true,
            paged_active,
            max_concurrent_sequences,
            _cache_limit_guard: Some(cache_limit_guard),
            _pool_cache_limit_guard: pool_cache_limit_guard,
            draft_active,
        })
    }
}
