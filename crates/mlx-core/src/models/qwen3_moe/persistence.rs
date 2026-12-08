//! Qwen3-MoE checkpoint persistence: safetensors (HF per-expert BF16/FP8,
//! Transformers v5 fused 3-D, MLX quantized with per-layer overrides) and
//! direct `qwen3moe` GGUF loading (`NativeGgufFamily::Qwen3Moe`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use tracing::info;

use crate::array::{DType, MxArray};
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard, resolve_persist_cold};
use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, KeyRule, RenameSpec, apply_rename_spec,
    cast_f32_tensors_to_bf16, dequant_fp8_block_scale, dequant_fp8_weights, load_checkpoint,
    params_weight_bytes, parse_generation_defaults, prewarm_checkpoint_pages,
    register_loaded_weights_and_pool, spawn_loaded_model_thread,
};
use crate::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QlBuildSpec, QlFp8Policy, QlSym8Policy, QlTiling, QslBuildSpec,
    QslFp8Policy, QslSym8Policy, build_ql, build_qsl, compute_moe_gate_default,
    default_per_layer_quant, dense_mlp_is_quantized, dense_mlp_proj_bases, effective_plq_for,
    ensure_dense_weight_floating, load_embedding_quantized_or_bf16, load_quant_settings_from_disk,
    resolve_default_mode,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, LinearProj, MLPVariant, is_mxfp8_checkpoint,
    release_tiled_kquant_sources, resolve_optional_outer_scale_3d,
};
use crate::moe::{SwitchGLU, SwitchLinear, SwitchProj, normalize_standard_moe_weights};
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::tokenizer::Qwen3Tokenizer;
use crate::transformer::MLP;
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf_import::PreloadInput;

use super::attention::Qwen3MoeAttention;
use super::config::{MAX_NUM_LAYERS, Qwen3MoeConfig, Qwen3MoeYarnScaling};
use super::layer::{Qwen3MoeDecoderLayer, Qwen3MoeMlp};
use super::model::{Qwen3MoeContextLimits, Qwen3MoeInner, Qwen3MoeModel, Qwen3MoeSchedulerState};
use super::sparse_moe::Qwen3MoeSparseMoeBlock;

const FAMILY: &str = "qwen3_moe";

static QWEN3_MOE_RENAME_SPEC: RenameSpec<'static> = RenameSpec {
    raw_rules: &[],
    strip_prefixes: &["model."],
    rules_require_strip: false,
    rules: &[KeyRule::DropContains("rotary_emb")],
    reject_duplicate_keys_as: Some("qwen3_moe"),
};

fn is_outer_scale_key(key: &str) -> bool {
    key.ends_with(".scale")
        || key.ends_with(".global_scale")
        || key.ends_with(".weight_scale_2")
        || key.ends_with(".weight_global_scale")
}

fn parse_config(path: &Path) -> Result<Qwen3MoeConfig> {
    let config_path = path.join("config.json");
    let raw_str = fs::read_to_string(&config_path)
        .map_err(|e| Error::from_reason(format!("Failed to read config.json: {e}")))?;
    Qwen3MoeConfig::from_json_str(&raw_str)
}

/// Sanitize raw checkpoint weights into canonical `qwen3_moe` internal keys:
/// strip `model.`, drop `rotary_emb`, drop `lm_head.*` when tied, cast F32
/// weights (except sym8 `.scales` and NVFP4 outer scales) to BF16, and
/// normalize per-expert / fused 3-D MoE tensors into `switch_mlp.*`.
pub(crate) fn sanitize_weights(
    params: HashMap<String, MxArray>,
    config: &Qwen3MoeConfig,
) -> Result<HashMap<String, MxArray>> {
    let mut sanitized = apply_rename_spec(params, &QWEN3_MOE_RENAME_SPEC)?;
    if config.tie_word_embeddings {
        sanitized.retain(|k, _| !k.starts_with("lm_head."));
    }
    cast_f32_tensors_to_bf16(&mut sanitized, is_outer_scale_key);
    if config.has_moe_layers() {
        sanitized = normalize_standard_moe_weights(sanitized, config.num_experts as usize, FAMILY)?;
    }
    Ok(sanitized)
}

/// Validate that every mandatory tensor is present and no quantization group
/// is truncated or partially quantized across a projection trio.
fn validate_mandatory_weights(
    params: &HashMap<String, MxArray>,
    config: &Qwen3MoeConfig,
) -> Result<()> {
    if config.num_hidden_layers <= 0 || config.num_hidden_layers > MAX_NUM_LAYERS {
        return Err(Error::from_reason(format!(
            "{FAMILY}: invalid num_hidden_layers ({}); must be in 1..={MAX_NUM_LAYERS}",
            config.num_hidden_layers
        )));
    }
    let mut missing: Vec<String> = Vec::new();
    let check_req = |missing: &mut Vec<String>, key: String| {
        if !params.contains_key(&key) {
            missing.push(key);
        }
    };
    let check_pair = |missing: &mut Vec<String>, base: &str| {
        let scales = format!("{base}.scales");
        let weight = format!("{base}.weight");
        if params.contains_key(&scales) && !params.contains_key(&weight) {
            missing.push(format!("{weight} (paired with {scales})"));
        }
    };

    check_req(&mut missing, "embed_tokens.weight".to_string());
    check_pair(&mut missing, "embed_tokens");
    check_req(&mut missing, "norm.weight".to_string());
    if !config.tie_word_embeddings {
        check_req(&mut missing, "lm_head.weight".to_string());
        check_pair(&mut missing, "lm_head");
    }

    let num_layers = config.num_hidden_layers.max(0) as usize;
    for i in 0..num_layers {
        let prefix = format!("layers.{i}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ] {
            check_req(&mut missing, format!("{prefix}.{suffix}"));
        }
        for attn_proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let base = format!("{prefix}.self_attn.{attn_proj}");
            check_pair(&mut missing, &base);
            if config.attention_bias && attn_proj != "o_proj" {
                check_req(&mut missing, format!("{base}.bias"));
            }
        }

        if config.is_moe_layer(i) {
            let gate_base = format!("{prefix}.mlp.gate");
            check_req(&mut missing, format!("{gate_base}.weight"));
            check_pair(&mut missing, &gate_base);

            let bases = [
                format!("{prefix}.mlp.switch_mlp.gate_proj"),
                format!("{prefix}.mlp.switch_mlp.up_proj"),
                format!("{prefix}.mlp.switch_mlp.down_proj"),
            ];
            let scaled_count = bases
                .iter()
                .filter(|b| params.contains_key(&format!("{b}.scales")))
                .count();
            for base in &bases {
                check_req(&mut missing, format!("{base}.weight"));
                check_pair(&mut missing, base);
            }
            if scaled_count > 0 && scaled_count < bases.len() {
                return Err(Error::from_reason(format!(
                    "{FAMILY}: layer {i} MoE switch_mlp is partially quantized ({scaled_count}/3 \
                     projections carry '.scales'); all three of gate_proj/up_proj/down_proj must \
                     be quantized together or all dense"
                )));
            }
        } else {
            let mlp_prefix = format!("{prefix}.mlp");
            let bases = dense_mlp_proj_bases(&mlp_prefix);
            let scaled_count = bases
                .iter()
                .filter(|b| params.contains_key(&format!("{b}.scales")))
                .count();
            for base in &bases {
                check_req(&mut missing, format!("{base}.weight"));
                check_pair(&mut missing, base);
            }
            if scaled_count > 0 && scaled_count < bases.len() {
                return Err(Error::from_reason(format!(
                    "{FAMILY}: layer {i} dense MLP is partially quantized ({scaled_count}/3 \
                     projections carry '.scales'); all three of gate_proj/up_proj/down_proj must \
                     be quantized together or all dense"
                )));
            }
        }
    }

    if !missing.is_empty() {
        return Err(Error::from_reason(format!(
            "{FAMILY}: missing {} mandatory weight tensor(s): {}",
            missing.len(),
            missing.join(", ")
        )));
    }
    Ok(())
}

fn required<'a>(params: &'a HashMap<String, MxArray>, key: &str) -> Result<&'a MxArray> {
    params
        .get(key)
        .ok_or_else(|| Error::from_reason(format!("{FAMILY}: missing tensor '{key}'")))
}

fn load_norm(params: &HashMap<String, MxArray>, key: &str, eps: f64) -> Result<RMSNorm> {
    let w = required(params, key)?;
    let mut norm = RMSNorm::new(w.shape_at(0)? as u32, Some(eps))?;
    norm.set_weight(w)?;
    Ok(norm)
}

#[allow(clippy::too_many_arguments)]
fn build_linear_proj(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    gate_default: Option<PerLayerQuant>,
    role: &'static str,
    sym8_policy: QlSym8Policy,
    require_bias: bool,
    tiled: &mut Vec<String>,
) -> Result<LinearProj> {
    let bias_key = format!("{prefix}.bias");
    let bias = params.get(&bias_key);
    if require_bias && bias.is_none() {
        return Err(Error::from_reason(format!(
            "{FAMILY}: attention_bias is true but '{bias_key}' is missing"
        )));
    }
    if params.contains_key(&format!("{prefix}.scales")) {
        let plq = effective_plq_for(prefix, per_layer_quant, default_plq, gate_default);
        let mut ql = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                fp8: QlFp8Policy::Reject { role },
                sym8: sym8_policy,
                tiling: QlTiling::TileCollect(tiled),
                ..QlBuildSpec::standard(FAMILY)
            },
        )?
        .ok_or_else(|| {
            Error::from_reason(format!(
                "{FAMILY}: quantized {role} '{prefix}' has '.scales' but could not be built \
                 (missing or invalid packed group)"
            ))
        })?;
        if let Some(b) = bias {
            ql.set_bias(Some(b.clone()));
        }
        return Ok(LinearProj::Quantized(ql));
    }

    let weight_key = format!("{prefix}.weight");
    let weight = required(params, &weight_key)?;
    ensure_dense_weight_floating(&weight_key, weight)?;
    Ok(LinearProj::Standard(Linear::from_weights(weight, bias)?))
}

#[allow(clippy::too_many_arguments)]
fn build_moe_block(
    params: &HashMap<String, MxArray>,
    layer_idx: usize,
    config: &Qwen3MoeConfig,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    gate_default: PerLayerQuant,
    tiled: &mut Vec<String>,
) -> Result<Qwen3MoeSparseMoeBlock> {
    let prefix = format!("layers.{layer_idx}");
    let gate_prefix = format!("{prefix}.mlp.gate");
    let gate = build_linear_proj(
        params,
        &gate_prefix,
        per_layer_quant,
        default_plq,
        Some(gate_default),
        "router gate",
        QlSym8Policy::RejectRouterGate,
        false,
        tiled,
    )?;

    let gate_base = format!("{prefix}.mlp.switch_mlp.gate_proj");
    let up_base = format!("{prefix}.mlp.switch_mlp.up_proj");
    let down_base = format!("{prefix}.mlp.switch_mlp.down_proj");
    let any_quantized = [&gate_base, &up_base, &down_base]
        .iter()
        .any(|b| params.contains_key(&format!("{b}.scales")));

    let switch_mlp = if any_quantized {
        let build_expert = |base: &str| {
            let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
            build_qsl(
                params,
                base,
                plq,
                QslBuildSpec {
                    family: FAMILY,
                    validate_storage: true,
                    fp8: QslFp8Policy::RejectDgxOnly,
                    sym8: QslSym8Policy::RejectExplicitOrScaled(per_layer_quant),
                    nvfp4_only: false,
                    affine_optional_outer_scale: true,
                    nvfp4_outer_scale: None,
                },
            )?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{FAMILY}: quantized MoE projection '{base}' could not be built (missing \
                     weight/scales)"
                ))
            })
        };
        let gate_qsl = build_expert(&gate_base)?;
        let up_qsl = build_expert(&up_base)?;
        let down_qsl = build_expert(&down_base)?;
        SwitchGLU::new_quantized(gate_qsl, up_qsl, down_qsl)
    } else {
        let build_dense_expert = |base: &str| -> Result<SwitchProj> {
            let weight_key = format!("{base}.weight");
            let w = required(params, &weight_key)?;
            ensure_dense_weight_floating(&weight_key, w)?;
            if w.ndim()? != 3 {
                return Err(Error::from_reason(format!(
                    "{FAMILY}: dense MoE weight '{weight_key}' must be 3-D [E, out, in], got \
                     shape {:?}",
                    w.shape()?.as_ref()
                )));
            }
            let num_experts = w.shape_at(0)?;
            let mut sl = SwitchLinear::from_weight(w.clone());
            if let Some(outer) = resolve_optional_outer_scale_3d(params, base, num_experts)? {
                sl = sl.with_outer_scale(outer);
            }
            Ok(SwitchProj::Standard(sl))
        };
        SwitchGLU {
            gate_proj: build_dense_expert(&gate_base)?,
            up_proj: build_dense_expert(&up_base)?,
            down_proj: build_dense_expert(&down_base)?,
        }
    };

    let mut moe = Qwen3MoeSparseMoeBlock::from_loaded(
        gate,
        switch_mlp,
        config.num_experts,
        config.num_experts_per_tok,
        config.norm_topk_prob,
    )?;
    if moe.tile_grouped_routed_layout()? {
        tiled.push(gate_base);
        tiled.push(up_base);
        tiled.push(down_base);
    }
    Ok(moe)
}

#[allow(clippy::too_many_arguments)]
fn build_dense_mlp(
    params: &HashMap<String, MxArray>,
    layer_idx: usize,
    config: &Qwen3MoeConfig,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    tiled: &mut Vec<String>,
) -> Result<MLPVariant> {
    let mlp_prefix = format!("layers.{layer_idx}.mlp");
    let gate_base = format!("{mlp_prefix}.gate_proj");
    let up_base = format!("{mlp_prefix}.up_proj");
    let down_base = format!("{mlp_prefix}.down_proj");

    if dense_mlp_is_quantized(params, &mlp_prefix) {
        let mut build_proj = |base: &str| {
            let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
            build_ql(
                params,
                base,
                plq,
                QlBuildSpec {
                    fp8: QlFp8Policy::Reject { role: "projection" },
                    tiling: QlTiling::TileCollect(tiled),
                    ..QlBuildSpec::standard(FAMILY)
                },
            )?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{FAMILY}: quantized dense MLP projection '{base}' could not be built \
                     (missing weight/scales)"
                ))
            })
        };
        let gate_proj = build_proj(&gate_base)?;
        let up_proj = build_proj(&up_base)?;
        let down_proj = build_proj(&down_base)?;
        let mut mv = MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up: None,
        };
        mv.finalize_gate_up()?;
        Ok(mv)
    } else {
        let gate_w = required(params, &format!("{gate_base}.weight"))?;
        let up_w = required(params, &format!("{up_base}.weight"))?;
        let down_w = required(params, &format!("{down_base}.weight"))?;
        ensure_dense_weight_floating(&format!("{gate_base}.weight"), gate_w)?;
        ensure_dense_weight_floating(&format!("{up_base}.weight"), up_w)?;
        ensure_dense_weight_floating(&format!("{down_base}.weight"), down_w)?;
        let mut mlp = MLP::new(config.hidden_size as u32, config.intermediate_size as u32)?;
        mlp.set_gate_proj_weight(gate_w)?;
        mlp.set_up_proj_weight(up_w)?;
        mlp.set_down_proj_weight(down_w)?;
        mlp.finalize_gate_up()?;
        Ok(MLPVariant::Standard(mlp))
    }
}

/// Build the full `Qwen3MoeInner` from a validated, sanitized `params` map,
/// returning `(inner, pre_release_weight_bytes)`. Releases tiled K-quant
/// row-major source tensors from `params` per layer so peak load memory stays
/// bounded.
fn build_inner_from_params(
    config: Qwen3MoeConfig,
    params: &mut HashMap<String, MxArray>,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<(Qwen3MoeInner, u64)> {
    validate_mandatory_weights(params, &config)?;
    info!(
        "Applying Qwen3-MoE weights: {} tensors ({}L, experts={}x{})",
        params.len(),
        config.num_hidden_layers,
        config.num_experts,
        config.num_experts_per_tok,
    );

    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);
    let gate_default = compute_moe_gate_default(default_mode);

    // Measure total resident checkpoint bytes BEFORE tiling releases row-major
    // copies from `params` (the model retains same-sized tiled copies).
    let weight_bytes = params_weight_bytes(params);

    let mut embed_tokens =
        Embedding::new_uninitialized(config.vocab_size as u32, config.hidden_size as u32)?;
    load_embedding_quantized_or_bf16(
        &mut embed_tokens,
        params,
        "embed_tokens",
        per_layer_quant,
        default_plq,
        FAMILY,
    )?;

    let final_norm = load_norm(params, "norm.weight", config.rms_norm_eps)?;

    let mut tiled = Vec::<String>::new();
    let lm_head = if config.tie_word_embeddings {
        None
    } else {
        let head = build_linear_proj(
            params,
            "lm_head",
            per_layer_quant,
            default_plq,
            None,
            "lm_head",
            QlSym8Policy::Allow,
            false,
            &mut tiled,
        )?;
        release_tiled_kquant_sources(params, &mut tiled);
        Some(head)
    };

    let yarn: Option<Qwen3MoeYarnScaling> = config.parsed_yarn_scaling()?;
    let head_dim = config.head_dim();
    let rope_theta = config.effective_rope_theta();
    let num_layers = config.num_hidden_layers.max(0) as usize;
    let mut layers = Vec::with_capacity(num_layers);

    for i in 0..num_layers {
        let prefix = format!("layers.{i}");
        let attn_prefix = format!("{prefix}.self_attn");

        let input_layernorm = load_norm(
            params,
            &format!("{prefix}.input_layernorm.weight"),
            config.rms_norm_eps,
        )?;
        let post_attention_layernorm = load_norm(
            params,
            &format!("{prefix}.post_attention_layernorm.weight"),
            config.rms_norm_eps,
        )?;
        let q_norm = load_norm(
            params,
            &format!("{attn_prefix}.q_norm.weight"),
            config.rms_norm_eps,
        )?;
        let k_norm = load_norm(
            params,
            &format!("{attn_prefix}.k_norm.weight"),
            config.rms_norm_eps,
        )?;

        let q_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.q_proj"),
            per_layer_quant,
            default_plq,
            None,
            "projection",
            QlSym8Policy::Allow,
            config.attention_bias,
            &mut tiled,
        )?;
        let k_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.k_proj"),
            per_layer_quant,
            default_plq,
            None,
            "projection",
            QlSym8Policy::Allow,
            config.attention_bias,
            &mut tiled,
        )?;
        let v_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.v_proj"),
            per_layer_quant,
            default_plq,
            None,
            "projection",
            QlSym8Policy::Allow,
            config.attention_bias,
            &mut tiled,
        )?;
        let o_proj = build_linear_proj(
            params,
            &format!("{attn_prefix}.o_proj"),
            per_layer_quant,
            default_plq,
            None,
            "projection",
            QlSym8Policy::Allow,
            false,
            &mut tiled,
        )?;

        let mut attention = Qwen3MoeAttention::from_loaded(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            Some(q_norm),
            Some(k_norm),
            config.num_attention_heads,
            config.num_key_value_heads,
            head_dim,
            rope_theta,
            yarn,
        )?;
        attention.finalize_qkv_proj()?;

        let mlp = if config.is_moe_layer(i) {
            Qwen3MoeMlp::SparseMoe(Box::new(build_moe_block(
                params,
                i,
                &config,
                per_layer_quant,
                default_plq,
                gate_default,
                &mut tiled,
            )?))
        } else {
            Qwen3MoeMlp::Dense(Box::new(build_dense_mlp(
                params,
                i,
                &config,
                per_layer_quant,
                default_plq,
                &mut tiled,
            )?))
        };

        // Drop row-major sources for every tiled K-quant / affine projection
        // this layer now owns, keeping load peak one layer above resident.
        release_tiled_kquant_sources(params, &mut tiled);

        layers.push(Qwen3MoeDecoderLayer::from_loaded(
            attention,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        ));
    }

    let inner = Qwen3MoeInner::from_loaded(config, embed_tokens, layers, final_norm, lm_head)?;
    Ok((inner, weight_bytes))
}

/// Synchronously load a `Qwen3MoeInner` on the model thread.
///
/// With `preload_input`, `path` is the GGUF's native asset directory (with
/// reconstructed `config.json`, `tokenizer.json`, `generation_config.json`)
/// and tensors stream directly out of the `.gguf` file(s).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn load_inner(
    path: &Path,
    preload_input: Option<PreloadInput>,
) -> Result<(Qwen3MoeInner, Option<Arc<Qwen3Tokenizer>>, u64, u64)> {
    load_inner_impl(path, preload_input)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn load_inner(
    path: &Path,
    preload_input: Option<PreloadInput>,
) -> Result<(Qwen3MoeInner, Option<Arc<Qwen3Tokenizer>>, u64, u64)> {
    load_inner_impl(path, preload_input)
}

fn load_inner_impl(
    path: &Path,
    preload_input: Option<PreloadInput>,
) -> Result<(Qwen3MoeInner, Option<Arc<Qwen3Tokenizer>>, u64, u64)> {
    let mut config = parse_config(path)?;
    config.use_block_paged_cache =
        Qwen3MoeConfig::resolve_use_block_paged_default(config.use_block_paged_cache);

    info!(
        "Qwen3-MoE config: {}L, h={}, heads={}/{}, head_dim={}, moe_ff={}, experts={}x{}, \
         norm_topk_prob={}, tied={}, paged={:?}",
        config.num_hidden_layers,
        config.hidden_size,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim(),
        config.moe_intermediate_size,
        config.num_experts,
        config.num_experts_per_tok,
        config.norm_topk_prob,
        config.tie_word_embeddings,
        config.use_block_paged_cache,
    );

    let persist_env = std::env::var("MLX_PERSIST_PAGED_CACHE").ok();
    let persist_cold =
        resolve_persist_cold(FAMILY, persist_env.as_deref(), config.persist_paged_cache);
    let gguf_identity = preload_input.as_ref().map(PreloadInput::identity);
    let checkpoint_files = CheckpointFiles::new(path, gguf_identity.as_ref());
    let mut checkpoint_load = CheckpointLoadGuard::before_read(checkpoint_files, persist_cold);

    let from_gguf = preload_input.is_some();
    let mut gguf = GgufPreloadGuard::load(preload_input.as_ref())?;

    let (quant_bits, quant_group_size, top_level_mode, per_layer_quant) =
        load_quant_settings_from_disk(path, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;

    let mut raw_params = load_checkpoint(path, false, gguf.preload.as_mut())?;
    checkpoint_load.record_read();

    if !from_gguf {
        prewarm_checkpoint_pages(path);
    }
    info!("Loaded {} raw tensors", raw_params.len());

    dequant_fp8_weights(&mut raw_params, DType::BFloat16)?;
    dequant_fp8_block_scale(&mut raw_params, DType::BFloat16)?;

    let mut params = sanitize_weights(raw_params, &config)?;
    info!("Sanitized to {} tensors", params.len());

    let (mut inner, weight_bytes) = build_inner_from_params(
        config,
        &mut params,
        quant_bits,
        quant_group_size,
        top_level_mode,
        &per_layer_quant,
    )?;
    inner.set_gen_defaults(parse_generation_defaults(path));

    let weights_resident = {
        let weight_refs: Vec<&MxArray> = params.values().collect();
        crate::array::memory::materialize_weights(&weight_refs)?
    };
    inner.size_paged_pool_after_weight_load()?;

    let model_path_str = path.to_string_lossy();
    if persist_cold
        && let Some(context) =
            inner.build_cold_tier_context(&model_path_str, checkpoint_files, &weights_resident)
    {
        if checkpoint_load.stable_after_fingerprint() {
            inner.attach_cold_tier(context, &weights_resident);
        } else {
            tracing::warn!(
                "cold-tier persistence disabled for {}: model directory changed during load; \
                 KV persistence stays off for safety",
                path.display()
            );
        }
    }

    let tokenizer_path = path.join("tokenizer.json");
    let tokenizer = if tokenizer_path.exists() {
        let tok = Arc::new(
            Qwen3Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {e}")))?,
        );
        inner.set_tokenizer(Arc::clone(&tok));
        info!("Tokenizer loaded");
        Some(tok)
    } else {
        None
    };

    let pool_bytes = inner.paged_pool_allocated_bytes()?;
    Ok((inner, tokenizer, weight_bytes, pool_bytes))
}

/// Resolve `model_path` (either a safetensors directory or a direct `qwen3moe`
/// GGUF file/directory) and spawn the dedicated Qwen3-MoE model thread.
pub(crate) async fn load_with_thread(model_path: &str) -> Result<Qwen3MoeModel> {
    let lease =
        CheckpointLeaseGuard::resolve(Path::new(model_path), NativeGgufFamily::Qwen3Moe).await?;
    let loaded = load_with_source(lease.source()).await?;
    lease.commit();
    Ok(loaded)
}

/// Load a `Qwen3MoeModel` from an already-resolved [`CheckpointSource`].
/// The caller releases `source`'s lease if loading fails.
pub async fn load_with_source(source: &CheckpointSource) -> Result<Qwen3MoeModel> {
    let model_assets_path = source.asset_dir().to_string_lossy().into_owned();
    let model_path = model_assets_path.clone();
    let preload_input = match source {
        CheckpointSource::Dir(_) => None,
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            Some(checkpoint.preload_input(false))
        }
    };

    let (thread, (config, tokenizer, guards, paged_active, context_limits)) =
        spawn_loaded_model_thread(
            "Qwen3-MoE model thread exited during load",
            move || {
                let (mut inner, tokenizer, weight_bytes, pool_bytes) =
                    load_inner(Path::new(&model_path), preload_input)?;
                let guards = register_loaded_weights_and_pool(
                    weight_bytes,
                    pool_bytes,
                    inner.pool_cache_limit_guard.take(),
                );
                let config = inner.config.clone();
                let paged_active = inner.paged_adapter.is_some();
                let context_limits = Qwen3MoeContextLimits::from_inner(&inner);
                Ok((
                    Qwen3MoeSchedulerState::new(inner)?,
                    (config, tokenizer, guards, paged_active, context_limits),
                ))
            },
            |state, receiver| state.drive(receiver),
        )
        .await?;

    Ok(Qwen3MoeModel {
        thread,
        config,
        tokenizer,
        paged_active,
        context_limits,
        model_assets_path,
        cache_limit_guards: std::sync::Mutex::new(Some((
            guards.cache_limit,
            guards.pool_cache_limit,
        ))),
    })
}
