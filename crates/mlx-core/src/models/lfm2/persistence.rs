use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use serde_json::Value;
use tracing::info;

use crate::array::{DType, MxArray};
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard, resolve_persist_cold};
use crate::engine::persistence::{
    KeyRule, RenameSpec, apply_rename_spec, cast_f32_tensors_to_bf16, dequant_fp8_weights,
    load_all_safetensors, params_weight_bytes, parse_generation_defaults, prewarm_checkpoint_pages,
    register_loaded_weights_and_pool, spawn_loaded_model_thread,
};
use crate::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QlBuildSpec, QlFp8Policy, QlSym8Policy, QlTiling, QslBuildSpec,
    QslFp8Policy, QslSym8Policy, build_ql, build_qsl, default_per_layer_quant,
    dense_mlp_is_quantized, dense_mlp_proj_bases, effective_plq_for, ensure_dense_weight_floating,
    has_sym8_mode, load_dense_mlp_variant, load_embedding_affine_or_bf16,
    load_linear_proj_quantized_or_bf16, load_quant_settings_from_disk, resolve_default_mode,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, GATE_QUANT_BITS, GATE_QUANT_GROUP_SIZE,
    QuantizedLinear, QuantizedSwitchLinear, is_mxfp8_checkpoint,
};
use crate::moe::SwitchGLU;
use crate::tokenizer::Qwen3Tokenizer;

use crate::nn::Linear;

use super::config::Lfm2Config;
use super::model::{Lfm2Inner, Lfm2Model};

/// Build the quantized expert SwitchLinear for `prefix`, dispatching on the
/// per-layer quant mode. Mirrors qwen3_5_moe's `try_build_qsl`.
///
/// `Ok(None)` = "the `.weight`/`.scales` group is incomplete" (the caller
/// fails loud naming the projection); `Err` = a mode this builder must never
/// silently skip (sym8 — see below).
fn build_lfm2_qsl(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<Option<QuantizedSwitchLinear>> {
    // Experts are never gate-prefixed, so `gate_default = None` is fine here.
    let plq = effective_plq_for(prefix, per_layer_quant, default_plq, None);
    build_qsl(
        params,
        prefix,
        plq,
        QslBuildSpec {
            family: "lfm2_moe",
            validate_storage: true,
            fp8: QslFp8Policy::RejectDgxOnly,
            sym8: QslSym8Policy::RejectLfm2,
            nvfp4_only: false,
            affine_optional_outer_scale: false,
            nvfp4_outer_scale: None,
        },
    )
}

/// Build the quantized router-gate QuantizedLinear for `prefix`.
///
/// LFM2's router-gate prefix is `*.feed_forward.gate`, which is NOT matched by
/// `effective_plq_for`'s gate branch (that hardcodes `.mlp.gate` /
/// `.mlp.shared_expert_gate`). Resolve the PLQ via a direct lookup, falling
/// back to `default_gate_plq`.
fn build_lfm2_gate_ql(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_gate_plq: PerLayerQuant,
) -> Result<Option<QuantizedLinear>> {
    let plq = per_layer_quant
        .get(prefix)
        .copied()
        .unwrap_or(default_gate_plq);
    build_ql(
        params,
        prefix,
        plq,
        QlBuildSpec {
            fp8: QlFp8Policy::Reject {
                role: "router gate",
            },
            sym8: QlSym8Policy::RejectRouterGate,
            tiling: QlTiling::None,
            ..QlBuildSpec::standard("lfm2_moe")
        },
    )
}

/// LFM2 family tag for the shared non-MoE loader helpers in
/// [`crate::models::quant_dispatch`] — keeps error strings naming this
/// family after the verbatim helper copies were deduplicated. (The kept
/// lfm2_moe helpers — `build_lfm2_qsl`, `build_lfm2_gate_ql` — inline their
/// own `"lfm2_moe"` tag.)
const FAMILY: &str = "lfm2";

/// Load the separate (untied) `lm_head` `Linear` either affine-quantized or
/// plain bf16, keyed off `{base}.scales`.
///
/// The lm_head — like the embedding — shares the vocab dimension and is excluded
/// from quantization by the converter (`should_quantize` skips `lm_head`, and
/// `is_affine_only_key` lists it), so in practice it always loads plain bf16.
/// We keep the affine-only fail-loud path here for any hand-quantized untied
/// head: `nn::Linear::load_quantized` is affine-only, so a non-affine `.scales`
/// is rejected rather than silently mis-dequantized.
fn load_lm_head_affine_or_bf16(
    linear: &mut Linear,
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<()> {
    if let Some(scales) = params.get(&format!("{base}.scales")) {
        let weight = params.get(&format!("{base}.weight")).ok_or_else(|| {
            Error::from_reason(format!(
                "lfm2: quantized tensor '{base}' has '.scales' but is missing its packed '.weight'"
            ))
        })?;
        let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
        if !matches!(plq.mode, PerLayerMode::Affine) {
            return Err(Error::from_reason(format!(
                "lfm2: lm_head '{base}' is quantized with mode {:?}, but non-affine quantization \
                 (mxfp4/mxfp8/nvfp4) of the lfm2 lm_head is not yet supported; only affine (the \
                 `mlx_lm.convert --quantize` default) is.",
                plq.mode
            )));
        }
        let biases = params.get(&format!("{base}.biases"));
        linear.load_quantized(weight, scales, biases, plq.group_size, plq.bits)?;
    } else if let Some(w) = params.get(&format!("{base}.weight")) {
        // Dense fallback (no `.scales`): same stripped-quant-group dtype
        // guard as every other quantizable dense route.
        ensure_dense_weight_floating(&format!("{base}.weight"), w)?;
        linear.set_weight(w)?;
    }
    Ok(())
}

/// Compute the fallback `(default_plq, default_gate_plq)` PLQs. Mirrors
/// qwen3_5_moe's `compute_moe_defaults`.
fn compute_lfm2_moe_defaults(
    params: &HashMap<String, MxArray>,
    top_level_mode: Option<PerLayerMode>,
    quant_bits: i32,
    quant_group_size: i32,
) -> (PerLayerQuant, PerLayerQuant) {
    let is_mxfp8 = is_mxfp8_checkpoint(params);
    let default_mode = resolve_default_mode(top_level_mode, is_mxfp8);
    let default_plq = default_per_layer_quant(quant_bits, quant_group_size, default_mode);
    let default_gate_mode = if matches!(default_mode, PerLayerMode::Mxfp8) {
        PerLayerMode::Mxfp8
    } else {
        PerLayerMode::Affine
    };
    let default_gate_group_size = if matches!(default_gate_mode, PerLayerMode::Mxfp8) {
        32
    } else {
        GATE_QUANT_GROUP_SIZE
    };
    let default_gate_plq =
        default_per_layer_quant(GATE_QUANT_BITS, default_gate_group_size, default_gate_mode);
    (default_plq, default_gate_plq)
}

/// Parse config.json into Lfm2Config.
///
/// Handles `rope_parameters.rope_theta` override (lfm2.py:41-42).
fn parse_config(model_path: &Path) -> Result<Lfm2Config> {
    let config_path = model_path.join("config.json");
    let raw_str = fs::read_to_string(&config_path)
        .map_err(|e| Error::from_reason(format!("Failed to read config.json: {}", e)))?;
    let mut raw: Value = serde_json::from_str(&raw_str)
        .map_err(|e| Error::from_reason(format!("Failed to parse config.json: {}", e)))?;

    // Some LFM2 checkpoints (e.g. LiquidAI/LFM2-350M) only ship `full_attn_idxs`
    // without `layer_types`. Synthesize `layer_types` from `full_attn_idxs` so
    // the serde struct (which requires `layer_types`) can deserialize.
    if !raw.get("layer_types").is_some_and(|v| v.is_array())
        && let Some(num_layers) = raw.get("num_hidden_layers").and_then(|v| v.as_i64())
        && let Some(full_idxs) = raw.get("full_attn_idxs").and_then(|v| v.as_array())
    {
        let attn_set: std::collections::HashSet<i64> =
            full_idxs.iter().filter_map(|v| v.as_i64()).collect();
        let layer_types: Vec<Value> = (0..num_layers)
            .map(|i| {
                if attn_set.contains(&i) {
                    Value::String("full_attention".to_string())
                } else {
                    Value::String("conv".to_string())
                }
            })
            .collect();
        if let Some(obj) = raw.as_object_mut() {
            obj.insert("layer_types".to_string(), Value::Array(layer_types));
        }
    }

    let mut config: Lfm2Config = serde_json::from_value(raw.clone())
        .map_err(|e| Error::from_reason(format!("Failed to deserialize Lfm2Config: {}", e)))?;

    // Override rope_theta from rope_parameters.rope_theta if present (lfm2.py:41-42)
    if let Some(rope_params) = raw.get("rope_parameters")
        && let Some(theta) = rope_params.get("rope_theta").and_then(|v| v.as_f64())
    {
        config.rope_theta = theta;
    }

    // Fix 1: Accept canonical HF config keys — block_dim defaults to hidden_size,
    // block_ff_dim falls back to intermediate_size then hidden_size.
    // HF aliases `block_ff_dim` INTO `intermediate_size` at config load
    // (`configuration_lfm2.py`: `intermediate_size = kwargs.pop("block_ff_dim",
    // intermediate_size)`), so both names carry the SAME pre-shrink width and
    // `block_auto_adjust_ff_dim` still applies on top
    // (`modeling_lfm2.py`: `if block_auto_adjust_ff_dim: ff = 2*ff/3 ...`).
    // The fallback must therefore NOT disable auto-adjust — vLLM applies the
    // identical rule (`lfm2.py` Lfm2MLP).
    if config.block_dim == 0 {
        config.block_dim = config.hidden_size;
    }
    if config.block_ff_dim == 0 {
        if let Some(intermediate_size) = raw.get("intermediate_size").and_then(|v| v.as_i64()) {
            config.block_ff_dim = intermediate_size as i32;
        } else {
            config.block_ff_dim = config.hidden_size;
        }
    }

    // Fix 2: Respect tie_word_embeddings for HF Transformers checkpoints.
    // If tie_word_embeddings is explicitly present in the raw config, use it.
    if let Some(tie_val) = raw.get("tie_word_embeddings").and_then(|v| v.as_bool()) {
        config.tie_embedding = tie_val;
    }

    // LFM2.5 MoE (`model_type: "lfm2_moe"`) fields. All optional; absent on
    // dense checkpoints (serde already defaulted them).
    //
    // NOTE: the `block_ff_dim` fallback above sets `block_ff_dim =
    // intermediate_size` (auto-adjust stays enabled) for MoE checkpoints too.
    // That is harmless: dense-in-MoE layers read `intermediate_size` directly
    // (see `Lfm2DecoderLayer::new`) and MoE layers ignore `block_ff_dim`
    // entirely. We re-read `intermediate_size` here as a first-class field.
    config.intermediate_size = raw
        .get("intermediate_size")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    config.moe_intermediate_size = raw
        .get("moe_intermediate_size")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    config.num_experts = raw
        .get("num_experts")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    config.num_experts_per_tok = raw
        .get("num_experts_per_tok")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    config.num_dense_layers = raw
        .get("num_dense_layers")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    if let Some(b) = raw.get("norm_topk_prob").and_then(|v| v.as_bool()) {
        config.norm_topk_prob = Some(b);
    }
    if let Some(b) = raw.get("use_expert_bias").and_then(|v| v.as_bool()) {
        config.use_expert_bias = Some(b);
    }
    config.routed_scaling_factor = raw.get("routed_scaling_factor").and_then(|v| v.as_f64());

    // Parse eos_token_id from generation_config.json if available
    if let Some(&first_eos) = parse_generation_defaults(model_path).eos_token_ids.first() {
        config.eos_token_id = first_eos as i32;
    }

    // NOTE: the `use_block_paged_cache` default is NOT resolved here. Quant-ness
    // is determined authoritatively from the loaded tensors (`.scales` keys) in
    // `Lfm2Inner::load_from_dir` — the SAME signal that gates compiled
    // registration — not from config metadata, which can diverge (e.g. a
    // checkpoint with only per-layer quantization entries and no top-level
    // `bits`/`mode`). See the resolution block there, before `Lfm2Inner::new`.

    Ok(config)
}

/// MLP weight rename: w1 -> gate_proj, w3 -> up_proj, w2 -> down_proj.
/// Scoped to `feed_forward.*` keys so the rename ALSO catches MoE expert
/// keys (`feed_forward.experts.{e}.w1.weight` etc.) without touching any
/// unrelated `w1`/`w2`/`w3` tensors. Mirrors `lfm2_moe.py::sanitize`.
///
/// The rename covers ALL affine-quant group suffixes — `.weight`,
/// `.scales`, AND `.biases` — not just `.weight`. A quantized DENSE
/// `lfm2.py` checkpoint (whose MLP modules ARE `w1`/`w2`/`w3`, see
/// `mlx-lm/mlx_lm/models/lfm2.py:189-191`) ships the companions under the
/// same `w{1,2,3}` names. Renaming only `.weight` would orphan
/// `feed_forward.w1.{scales,biases}`, leaving the loader unable to find
/// `gate_proj.scales` and wrongly taking the bf16 path for a packed
/// weight. The full-suffix rename keeps the whole group together so
/// `load_dense_mlp_variant` resolves it as quantized.
///
/// N/A — per-layer quant OVERRIDE keys never arrive under `w{1,2,3}`:
/// dense `lfm2.py` has no `quant_predicate` (uniform top-level default),
/// and `lfm2_moe.py::quant_predicate` only specializes
/// `feed_forward.gate`. So `per_layer_quant` is keyed by
/// `feed_forward.gate` / standard proj / embedding names — never
/// `w{1,2,3}` — and needs no alias normalization.
static LFM2_FEED_FORWARD_RENAMES: &[KeyRule] = &[
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w1.weight",
        to: "gate_proj.weight",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w1.scales",
        to: "gate_proj.scales",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w1.biases",
        to: "gate_proj.biases",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w2.weight",
        to: "down_proj.weight",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w2.scales",
        to: "down_proj.scales",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w2.biases",
        to: "down_proj.biases",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w3.weight",
        to: "up_proj.weight",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w3.scales",
        to: "up_proj.scales",
    },
    KeyRule::ReplaceIfContains {
        scope: "feed_forward",
        from: "w3.biases",
        to: "up_proj.biases",
    },
];

/// Value hook: conv weight transpose — `*.conv.conv.weight` where
/// shape[-1] > shape[1] gets transposed [out, 1, kernel] -> [out, kernel, 1].
/// Runs on the post-rename map; the `conv.conv.weight` keys are untouched by
/// every rename rule, so this is order-equivalent to the original in-loop
/// transpose.
fn transpose_depthwise_conv_weights(params: &mut HashMap<String, MxArray>) {
    for (key, value) in params.iter_mut() {
        if !key.contains("conv.conv.weight") {
            continue;
        }
        if value.ndim().unwrap_or(0) != 3 {
            continue;
        }
        let dim1 = value.shape_at(1).unwrap_or(0);
        let dim2 = value.shape_at(2).unwrap_or(0);
        if dim2 > dim1 {
            *value = value
                .transpose(Some(&[0, 2, 1]))
                .unwrap_or_else(|_| value.clone());
        }
    }
}

/// Value hook: MoE expert stacking — per MoE layer, stack the per-expert
/// `feed_forward.experts.{e}.{proj}.weight` tensors into a single
/// `feed_forward.switch_mlp.{proj}.weight` of shape (num_experts, out, in).
/// Mirrors `lfm2_moe.py::sanitize` (mx.stack over axis 0). FP8 dequant has
/// already run before sanitize, so experts are bf16 2D tensors here — no
/// re-quantization. The `contains_key(experts.0)` guard makes this a no-op
/// for pre-stacked (quantized) checkpoints whose experts already ship as
/// `switch_mlp.{proj}.{weight,scales}`.
fn stack_moe_expert_weights(
    params: &mut HashMap<String, MxArray>,
    config: &Lfm2Config,
) -> Result<()> {
    if !config.is_moe() {
        return Ok(());
    }
    let num_experts = config.num_experts.unwrap_or(0) as usize;
    let num_dense = config.num_dense_layers_effective() as usize;
    for l in num_dense..(config.num_hidden_layers as usize) {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let key0 = format!("layers.{l}.feed_forward.experts.0.{proj}.weight");
            if params.contains_key(&key0) {
                let mut arrs = Vec::with_capacity(num_experts);
                for e in 0..num_experts {
                    let kk = format!("layers.{l}.feed_forward.experts.{e}.{proj}.weight");
                    let a = params.remove(&kk).ok_or_else(|| {
                        Error::from_reason(format!("lfm2_moe: missing expert weight {kk}"))
                    })?;
                    arrs.push(a);
                }
                let refs: Vec<&MxArray> = arrs.iter().collect();
                let stacked = MxArray::stack(refs, Some(0))?; // (num_experts, out, in)
                params.insert(
                    format!("layers.{l}.feed_forward.switch_mlp.{proj}.weight"),
                    stacked,
                );
            }
        }
    }
    Ok(())
}

/// Sanitize HuggingFace weight keys to internal format.
///
/// Handles (lfm2.py:298-306):
/// 1. Strip `model.` prefix from all weight names
/// 2. Conv weight transpose: `*.conv.conv.weight` where shape[-1] > shape[1] -> transpose(0, 2, 1)
/// 3. MLP weight rename: w1 -> gate_proj, w3 -> up_proj, w2 -> down_proj
/// 4. Skip `lm_head.weight` when `tie_embedding: true`
fn sanitize_weights(
    params: &mut HashMap<String, MxArray>,
    config: &Lfm2Config,
) -> Result<HashMap<String, MxArray>> {
    // Declarative key rewrite: strip `model.`, drop `lm_head.weight` only
    // when tie_embedding is true (weight shared with embed_tokens), drop
    // rotary embeddings (computed at runtime), then the w1/w2/w3 renames —
    // the original drop order (lm_head before rotary) is preserved.
    let mut rules: Vec<KeyRule> = Vec::with_capacity(2 + LFM2_FEED_FORWARD_RENAMES.len());
    if config.tie_embedding {
        rules.push(KeyRule::DropExact("lm_head.weight"));
    }
    rules.push(KeyRule::DropContains("rotary_emb"));
    rules.extend_from_slice(LFM2_FEED_FORWARD_RENAMES);
    let mut sanitized = apply_rename_spec(
        std::mem::take(params),
        &RenameSpec {
            strip_prefixes: &["model."],
            rules: &rules,
            ..Default::default()
        },
    )?;

    transpose_depthwise_conv_weights(&mut sanitized);
    stack_moe_expert_weights(&mut sanitized, config)?;

    // Cast f32 tensors to bf16 to avoid dtype promotion issues. EXCLUDE
    // `expert_bias` so it stays f32 (matches `lfm2_moe.py::cast_predicate`)
    // and sym8 `.scales` (mandatory f32 [N] — the sym8 builder fail-louds on
    // bf16 scales). sym8 siblings are identified content-based (Int8 sibling
    // `.weight`) because the quant config is read AFTER sanitize; affine/mxfp
    // `.scales` (packed Uint32 weights) keep today's bf16 cast.
    cast_f32_tensors_to_bf16(&mut sanitized, |k| k.ends_with(".expert_bias"));

    Ok(sanitized)
}

/// The router/expert projection bases of a MoE layer that may carry a
/// quantized `.scales` companion tensor: the router `gate` and the three
/// stacked expert projections. Centralized so the quant-detection helper and
/// the dense-branch stray-`.scales` rejection scan the identical key set.
fn moe_proj_bases(prefix: &str) -> [String; 4] {
    [
        format!("{prefix}.feed_forward.gate"),
        format!("{prefix}.feed_forward.switch_mlp.gate_proj"),
        format!("{prefix}.feed_forward.switch_mlp.up_proj"),
        format!("{prefix}.feed_forward.switch_mlp.down_proj"),
    ]
}

/// Decide whether the MoE layer at `prefix` is quantized.
///
/// A layer is quantized iff ANY of its router/expert projections ships a
/// `.scales` companion tensor — not just `switch_mlp.gate_proj.scales`. Keying
/// off a single sentinel let a truncated/mixed checkpoint that happened to be
/// missing exactly that one tensor (while still carrying packed uint32
/// `.weight`s plus other `.scales`) misclassify as DENSE and silently load
/// packed expert weights through the bf16 `SwitchLinear` setters, producing
/// corrupted output instead of failing loud.
///
/// SHARED between `apply_weights` (the load path) and
/// `validate_mandatory_weights` so the two can never diverge on the
/// dense-vs-quantized determination.
fn moe_layer_is_quantized(params: &HashMap<String, MxArray>, prefix: &str) -> bool {
    moe_proj_bases(prefix)
        .iter()
        .any(|base| params.contains_key(&format!("{base}.scales")))
}

/// Apply sanitized weights to an Lfm2Inner.
///
/// `quant_bits` / `quant_group_size` / `top_level_mode` / `per_layer_quant`
/// are the quantization settings parsed from `config.json` (via
/// `load_quant_settings_from_disk`). For pure-bf16 dense checkpoints they are
/// the affine defaults with empty overrides and the dense branch ignores
/// them; they only matter for quantized MoE expert / router-gate loads.
fn apply_weights(
    inner: &mut Lfm2Inner,
    params: &HashMap<String, MxArray>,
    quant_bits: i32,
    quant_group_size: i32,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    // Fail loudly on partial/renamed checkpoints before ever running inference
    // with randomly-initialized projections.
    validate_mandatory_weights(params, &inner.config, inner.layers.len())?;

    info!("Applying weights: {} tensors", params.len(),);

    let (default_plq, default_gate_plq) =
        compute_lfm2_moe_defaults(params, top_level_mode, quant_bits, quant_group_size);

    // Captured before the `inner.layers.iter_mut()` borrow below so the
    // per-layer loop can consult it without re-borrowing `inner`.
    let use_expert_bias = inner.config.use_expert_bias.unwrap_or(true);

    // Embedding (PACKED-quantized when `embed_tokens.scales` is present, ANY
    // mode; else plain bf16). A fully quantized checkpoint (incl. the embedding)
    // installs a packed backend via `load_quantized_packed`: the dense table is
    // never materialized (real memory savings), `forward` gather-then-
    // dequantizes only the looked-up rows, and the tied lm_head logits path
    // calls `Embedding::as_linear` (a `mlx_quantized_matmul` on the packed
    // tensors).
    load_embedding_affine_or_bf16(
        &mut inner.embed_tokens,
        params,
        "embed_tokens",
        per_layer_quant,
        default_plq,
        FAMILY,
    )?;

    // Output norm (embedding_norm) — never quantized.
    if let Some(w) = params.get("embedding_norm.weight") {
        inner.embedding_norm.set_weight(w)?;
    }

    // Separate lm_head when tie_embedding is false (affine-quantized or bf16).
    // Vocab-dim tensor, converter-excluded; stays on the affine-only path.
    if let Some(ref mut head) = inner.lm_head {
        load_lm_head_affine_or_bf16(head, params, "lm_head", per_layer_quant, default_plq)?;
    }

    // Per-layer weights
    for (i, layer) in inner.layers.iter_mut().enumerate() {
        let prefix = format!("layers.{}", i);

        // Operator norm + FFN norm
        if let Some(w) = params.get(&format!("{}.operator_norm.weight", prefix)) {
            layer.set_operator_norm_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{}.ffn_norm.weight", prefix)) {
            layer.set_ffn_norm_weight(w)?;
        }

        // Feed-forward weights: sparse MoE block (quantized or bf16) for MoE
        // layers, dense SwiGLU otherwise.
        if layer.is_moe_layer() {
            let moe = layer.moe_mut().ok_or_else(|| {
                Error::from_reason(format!("layer {i} reported MoE but moe_mut() was None"))
            })?;

            // A quantized expert checkpoint ships pre-stacked
            // `switch_mlp.{proj}.scales` alongside the packed `.weight`. Detect
            // via the SHARED `moe_layer_is_quantized` helper (ANY projection's
            // `.scales`, not just `gate_proj`) so a truncated/mixed checkpoint
            // missing one sentinel cannot smuggle packed weights through the
            // dense setters. `validate_mandatory_weights` uses the same helper.
            let is_quant = moe_layer_is_quantized(params, &prefix);

            // ----- router gate -----
            let gate_prefix = format!("{prefix}.feed_forward.gate");
            if is_quant {
                // Fail loud: a layer detected as quantized (presence of
                // `switch_mlp.gate_proj.scales`) MUST build every projection
                // and the router gate from its quantized group. If a builder
                // returns `None` (e.g. a truncated/mixed checkpoint missing
                // `.weight` for some `.scales`), do NOT silently fall back to a
                // lone plain `.weight` or leave random init — that would
                // corrupt generations. `validate_mandatory_weights` already
                // rejects lone-half groups, so this is the belt-and-braces
                // guard for any builder-level skew it cannot see.
                let ql =
                    build_lfm2_gate_ql(params, &gate_prefix, per_layer_quant, default_gate_plq)?
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "lfm2_moe: layer {i} is quantized but the router gate \
                         '{gate_prefix}' could not be built (missing weight/scales)"
                            ))
                        })?;
                moe.set_quantized_gate(ql);

                // ----- experts (quantized SwitchGLU) -----
                let gp = format!("{prefix}.feed_forward.switch_mlp.gate_proj");
                let up = format!("{prefix}.feed_forward.switch_mlp.up_proj");
                let dp = format!("{prefix}.feed_forward.switch_mlp.down_proj");
                let g = build_lfm2_qsl(params, &gp, per_layer_quant, default_plq)?.ok_or_else(
                    || {
                        Error::from_reason(format!(
                            "lfm2_moe: layer {i} is quantized but expert projection \
                             '{gp}' could not be built (missing weight/scales)"
                        ))
                    },
                )?;
                let u = build_lfm2_qsl(params, &up, per_layer_quant, default_plq)?.ok_or_else(
                    || {
                        Error::from_reason(format!(
                            "lfm2_moe: layer {i} is quantized but expert projection \
                             '{up}' could not be built (missing weight/scales)"
                        ))
                    },
                )?;
                let d = build_lfm2_qsl(params, &dp, per_layer_quant, default_plq)?.ok_or_else(
                    || {
                        Error::from_reason(format!(
                            "lfm2_moe: layer {i} is quantized but expert projection \
                             '{dp}' could not be built (missing weight/scales)"
                        ))
                    },
                )?;
                moe.set_switch_mlp(SwitchGLU::new_quantized(g, u, d));
            } else {
                // DENSE (bf16) MoE branch. `is_quant` is false, so NO projection
                // carries a `.scales`. Belt-and-braces: if a partial-quant
                // checkpoint nonetheless ships a stray `.scales` on any
                // router/expert projection, the bf16 setters would install the
                // packed uint32 `.weight` as if it were a dense tensor and
                // corrupt routing. `moe_layer_is_quantized` already guarantees
                // none is present, but re-scan and fail loud rather than rely on
                // that invariant holding across future edits.
                for base in moe_proj_bases(&prefix) {
                    if params.contains_key(&format!("{base}.scales")) {
                        return Err(Error::from_reason(format!(
                            "lfm2_moe: layer {i} classified bf16 (dense) but \
                             '{base}.scales' is present (partial quantized \
                             checkpoint) — refusing to load packed weights as bf16"
                        )));
                    }
                }
                // Every dense setter below is dtype-guarded: a STRIPPED quant
                // group (int8 sym8 / packed-uint32 affine `.weight` whose
                // `.scales` sidecars were ALL removed) makes `is_quant` false
                // and lands here — the `.scales` re-scan above cannot see it.
                // Non-float storage must never enter the dense router/expert
                // matmul routes.
                if let Some(w) = params.get(&format!("{gate_prefix}.weight")) {
                    ensure_dense_weight_floating(&format!("{gate_prefix}.weight"), w)?;
                    moe.set_gate_weight(w)?;
                }
                if let Some(w) = params.get(&format!(
                    "{prefix}.feed_forward.switch_mlp.gate_proj.weight"
                )) {
                    ensure_dense_weight_floating(
                        &format!("{prefix}.feed_forward.switch_mlp.gate_proj.weight"),
                        w,
                    )?;
                    moe.set_switch_mlp_gate_proj_weight(w);
                }
                if let Some(w) =
                    params.get(&format!("{prefix}.feed_forward.switch_mlp.up_proj.weight"))
                {
                    ensure_dense_weight_floating(
                        &format!("{prefix}.feed_forward.switch_mlp.up_proj.weight"),
                        w,
                    )?;
                    moe.set_switch_mlp_up_proj_weight(w);
                }
                if let Some(w) = params.get(&format!(
                    "{prefix}.feed_forward.switch_mlp.down_proj.weight"
                )) {
                    ensure_dense_weight_floating(
                        &format!("{prefix}.feed_forward.switch_mlp.down_proj.weight"),
                        w,
                    )?;
                    moe.set_switch_mlp_down_proj_weight(w);
                }
            }

            // ----- expert bias (optional, stays f32) -----
            // Only apply the checkpoint bias when the config enables expert
            // bias. A version-skewed checkpoint may still ship a stale
            // `expert_bias` tensor with `use_expert_bias=false`; applying it
            // would corrupt routing (the block leaves `expert_bias = None` in
            // that case and `forward` adds bias whenever it is `Some`).
            if use_expert_bias
                && let Some(b) = params.get(&format!("{prefix}.feed_forward.expert_bias"))
            {
                moe.set_expert_bias(b)?;
            }
        } else {
            let ff = layer.dense_mlp_mut().ok_or_else(|| {
                Error::from_reason(format!(
                    "layer {i} reported dense but dense_mlp_mut() was None"
                ))
            })?;
            // Dense-MLP projections: quantized (ANY mode) when their gate-proj
            // `.scales` is present, else plain bf16. A quantized dense MLP
            // swaps the `MLPVariant` to `Quantized` (three `QuantizedLinear`s +
            // swiglu, packed-only resident, NO dense `get_weight()` copy); the
            // bf16 path keeps the eager-dense `Standard(MLP)` arm.
            load_dense_mlp_variant(
                ff,
                params,
                &format!("{prefix}.feed_forward"),
                per_layer_quant,
                default_plq,
                FAMILY,
            )?;
        }

        // Operator-specific weights
        if layer.is_attention_layer() {
            // Attention layer
            if let Some(attn) = layer.attention_mut() {
                let attn_prefix = format!("{}.self_attn", prefix);
                // q/k/v/out_proj: quantized (ANY mode) when `.scales` present,
                // else bf16. q/k_layernorm are never quantized.
                load_linear_proj_quantized_or_bf16(
                    attn.q_proj_mut(),
                    params,
                    &format!("{attn_prefix}.q_proj"),
                    per_layer_quant,
                    default_plq,
                    FAMILY,
                )?;
                load_linear_proj_quantized_or_bf16(
                    attn.k_proj_mut(),
                    params,
                    &format!("{attn_prefix}.k_proj"),
                    per_layer_quant,
                    default_plq,
                    FAMILY,
                )?;
                load_linear_proj_quantized_or_bf16(
                    attn.v_proj_mut(),
                    params,
                    &format!("{attn_prefix}.v_proj"),
                    per_layer_quant,
                    default_plq,
                    FAMILY,
                )?;
                load_linear_proj_quantized_or_bf16(
                    attn.out_proj_mut(),
                    params,
                    &format!("{attn_prefix}.out_proj"),
                    per_layer_quant,
                    default_plq,
                    FAMILY,
                )?;
                if let Some(w) = params.get(&format!("{}.q_layernorm.weight", attn_prefix)) {
                    attn.set_q_layernorm_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.k_layernorm.weight", attn_prefix)) {
                    attn.set_k_layernorm_weight(w)?;
                }
            }
        } else {
            // Conv layer
            if let Some(conv) = layer.conv_mut() {
                let conv_prefix = format!("{}.conv", prefix);
                // The depthwise `conv.conv.weight` is NEVER quantized — keep
                // the dedicated bf16 setter.
                if let Some(w) = params.get(&format!("{}.conv.weight", conv_prefix)) {
                    conv.set_conv_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.conv.bias", conv_prefix)) {
                    conv.set_conv_bias(Some(w))?;
                }
                // in_proj / out_proj: quantized (ANY mode) when `.scales`
                // present, else bf16. Their LAYER bias (`.bias`, distinct from
                // the affine quant zero-point `.biases`) is applied separately
                // afterwards via `set_*_proj_bias`, which dispatches across both
                // `LinearProj` arms (a quantized projection threads the additive
                // bias through `QuantizedLinear::set_bias`).
                load_linear_proj_quantized_or_bf16(
                    conv.in_proj_mut(),
                    params,
                    &format!("{conv_prefix}.in_proj"),
                    per_layer_quant,
                    default_plq,
                    FAMILY,
                )?;
                if let Some(w) = params.get(&format!("{}.in_proj.bias", conv_prefix)) {
                    conv.set_in_proj_bias(Some(w))?;
                }
                load_linear_proj_quantized_or_bf16(
                    conv.out_proj_mut(),
                    params,
                    &format!("{conv_prefix}.out_proj"),
                    per_layer_quant,
                    default_plq,
                    FAMILY,
                )?;
                if let Some(w) = params.get(&format!("{}.out_proj.bias", conv_prefix)) {
                    conv.set_out_proj_bias(Some(w))?;
                }
            }
        }
    }

    info!("All weights applied successfully");
    Ok(())
}

/// Validate all mandatory LFM2 tensors are present in the sanitized param map.
///
/// Load-time failure on a missing key is much easier to diagnose than silent
/// garbage generations caused by leftover random initialization. Mirrors the
/// Qwen3.5 validator and matches mlx-lm's strict-load semantics.
fn validate_mandatory_weights(
    params: &HashMap<String, MxArray>,
    config: &Lfm2Config,
    num_layers: usize,
) -> Result<()> {
    let mut missing: Vec<String> = Vec::new();

    // Model-level weights
    if !params.contains_key("embed_tokens.weight") {
        missing.push("embed_tokens.weight".to_string());
    }
    if !params.contains_key("embedding_norm.weight") {
        missing.push("embedding_norm.weight".to_string());
    }
    if !config.tie_embedding && !params.contains_key("lm_head.weight") {
        missing.push("lm_head.weight".to_string());
    }

    // Post-sanitize, NO `feed_forward.w{1,2,3}.*` alias may survive — the
    // w1/w2/w3 → gate_proj/down_proj/up_proj rename in `sanitize_weights`
    // covers `.weight`, `.scales`, AND `.biases`. A surviving
    // `feed_forward.w{1,2,3}.scales` / `.biases` signals an unhandled alias
    // (e.g. a new quant suffix the rename missed), which would orphan the
    // companion and let the loader silently take the bf16 path for a packed
    // weight. Fail loud naming the stray key rather than load corrupted
    // weights. (`.weight` itself is left out of this scan: if the rename
    // failed to move it the per-layer mandatory checks below already report
    // the missing `gate_proj`/`down_proj`/`up_proj` weight.)
    let stray_alias: Vec<String> = params
        .keys()
        .filter(|k| {
            k.contains("feed_forward.w1.")
                || k.contains("feed_forward.w2.")
                || k.contains("feed_forward.w3.")
        })
        .filter(|k| k.ends_with(".scales") || k.ends_with(".biases"))
        .cloned()
        .collect();
    if !stray_alias.is_empty() {
        return Err(Error::from_reason(format!(
            "LFM2 checkpoint has {} unhandled feed_forward.w{{1,2,3}} quant alias(es) that \
             survived sanitize (companion of an un-renamed weight): {:?} — refusing to load with \
             orphaned quant companions",
            stray_alias.len(),
            &stray_alias[..stray_alias.len().min(20)]
        )));
    }

    // Reject orphaned PER-EXPERT quant metadata. `sanitize_weights` stacks only
    // the per-expert `feed_forward.experts.{e}.{proj}.weight` tensors into a
    // single `switch_mlp.{proj}.weight`; it has NO path that stacks the matching
    // `.scales`/`.biases` (per-expert pre-quantized expert inputs are
    // unsupported). If such a checkpoint is loaded, the `.weight`s would stack
    // (as packed uint32!) while the companions stay orphaned under
    // `experts.{e}.{proj}.scales`, the layer would misclassify as DENSE (its
    // `switch_mlp.{proj}.scales` is absent), and the bf16 setters would install
    // packed uint32 weights as if dense — silent corruption. Fail loud naming
    // the stray companions rather than load garbage. (The matching `.weight`
    // half, if it survived unstacked, is caught by the mandatory
    // `switch_mlp.{proj}.weight` check below.)
    let orphan_expert_quant: Vec<String> = params
        .keys()
        .filter(|k| k.contains("feed_forward.experts."))
        .filter(|k| k.ends_with(".scales") || k.ends_with(".biases"))
        .cloned()
        .collect();
    if !orphan_expert_quant.is_empty() {
        return Err(Error::from_reason(format!(
            "LFM2 MoE checkpoint has {} per-expert quant companion(s) \
             (feed_forward.experts.*.{{scales,biases}}) that cannot be stacked into the \
             switch_mlp expert tensors: {:?} — per-expert pre-quantized experts are \
             unsupported; convert to a stacked-then-quantized checkpoint (switch_mlp.*.scales)",
            orphan_expert_quant.len(),
            &orphan_expert_quant[..orphan_expert_quant.len().min(20)]
        )));
    }

    // Validate a MoE projection as a COMPLETE group, recording precise missing
    // keys into `missing`. The `quantized` flag is the layer-level
    // determination from the SHARED `moe_layer_is_quantized` helper (ANY
    // projection's `.scales`) — it MUST match the apply path's `is_quant`
    // branch so validation and load agree.
    //
    // Every quantized switch-linear / linear builder in qwen3_5_moe requires
    // BOTH `.weight` AND `.scales` (they early-return `None` otherwise); affine
    // `.biases` is optional in those builders, so it is NOT mandated here.
    // Acceptance rules:
    //   - plain layer (`quantized=false`): each proj needs a plain `.weight`;
    //     a stray `.scales` on ANY projection is REJECTED — it signals a
    //     partial-quant checkpoint the dense apply path now refuses to load.
    //   - quantized layer (`quantized=true`): each proj — including the router
    //     gate — needs the FULL group (`.weight` AND `.scales`). A lone
    //     `.scales` or a plain-only `.weight` is REJECTED, because the
    //     quantized builder cannot consume it and the apply path now fails loud
    //     rather than falling back to plain/random init.
    let push_missing_proj = |missing: &mut Vec<String>, base: &str, quantized: bool| {
        let has_weight = params.contains_key(&format!("{base}.weight"));
        let has_scales = params.contains_key(&format!("{base}.scales"));
        if !has_weight {
            missing.push(format!("{base}.weight"));
        }
        if quantized {
            if !has_scales {
                missing.push(format!("{base}.scales"));
            }
        } else if has_scales {
            // Dense layer carrying a stray `.scales`: partial-quant checkpoint.
            // Mirror the apply path's fail-loud rejection so a misclassified
            // layer can never load packed uint32 weights as bf16.
            missing.push(format!(
                "{base}.scales (unexpected: partial quantized checkpoint)"
            ));
        }
    };

    // The attention / conv-proj linears + the embedding are quantized
    // INDEPENDENTLY per tensor. A fully quantized `mlx_lm.convert --quantize`
    // checkpoint quantizes every attention / conv-proj linear; the loader
    // (`load_linear_proj_quantized_or_bf16` / `load_embedding_affine_or_bf16`)
    // resolves each tensor on its OWN `.scales` presence:
    //   - `.scales` present → load quantized (ANY mode for the non-MoE linears;
    //     affine-only for the embedding) from the `.weight`+`.scales` group (a
    //     lone `.scales` with no packed `.weight` is caught by the mandatory
    //     `.weight` checks below, which fail loud naming the missing packed
    //     weight).
    //   - `.scales` absent  → load plain bf16 from `.weight`.
    // There is no group-level coupling for these per-tensor non-MoE linears, so
    // a `.scales` companion alongside its `.weight` is simply accepted
    // (quantized) — no extra rejection rule is needed beyond the existing
    // per-key `.weight` requirements. The depthwise `conv.conv.weight` is never
    // quantized and is required as a plain `.weight`.
    //
    // The DENSE MLP is the exception: its three projections are co-quantized
    // all-or-none by `mlx_lm.convert`, so `load_dense_mlp_variant` builds the
    // whole group or none (keyed off the shared `dense_mlp_is_quantized` — ANY
    // projection's `.scales`). The dense-MLP branch below mirrors that group
    // determination via `push_missing_proj`, exactly like the MoE branch.

    // Per-layer weights
    for i in 0..num_layers {
        let prefix = format!("layers.{}", i);

        // Norms are required on every layer.
        for key in [
            format!("{}.operator_norm.weight", prefix),
            format!("{}.ffn_norm.weight", prefix),
        ] {
            if !params.contains_key(&key) {
                missing.push(key);
            }
        }

        // Feed-forward requirements differ for dense vs MoE layers.
        if config.is_moe_layer(i) {
            // Router gate + the three stacked expert projections. A layer is
            // quantized iff ANY projection ships a `.scales` — the SAME
            // `moe_layer_is_quantized` predicate the apply path uses for
            // `is_quant`. On a quantized layer every projection (gate included)
            // must be a full weight+scales group; on a plain layer each needs a
            // plain weight and NO stray `.scales`. `expert_bias` is optional
            // (the block zero-inits).
            let quantized = moe_layer_is_quantized(params, &prefix);
            for base in moe_proj_bases(&prefix) {
                push_missing_proj(&mut missing, &base, quantized);
            }
        } else {
            // Dense MLP: gate/up/down projections. A dense MLP is quantized iff
            // ANY projection ships a `.scales` — the SAME `dense_mlp_is_quantized`
            // predicate `load_dense_mlp_variant` uses on the apply path. On a
            // quantized MLP every projection must be a full weight+scales group;
            // on a plain MLP each needs a plain weight and NO stray `.scales`
            // (`push_missing_proj` rejects the partial-quant case so a
            // misclassified MLP can never load packed uint32 weights as bf16).
            let ff_prefix = format!("{}.feed_forward", prefix);
            let quantized = dense_mlp_is_quantized(params, &ff_prefix);
            for base in dense_mlp_proj_bases(&ff_prefix) {
                push_missing_proj(&mut missing, &base, quantized);
            }
        }

        if config.is_attention_layer(i) {
            let attn_prefix = format!("{}.self_attn", prefix);
            let required_attn = [
                format!("{}.q_proj.weight", attn_prefix),
                format!("{}.k_proj.weight", attn_prefix),
                format!("{}.v_proj.weight", attn_prefix),
                format!("{}.out_proj.weight", attn_prefix),
                format!("{}.q_layernorm.weight", attn_prefix),
                format!("{}.k_layernorm.weight", attn_prefix),
            ];
            for key in &required_attn {
                if !params.contains_key(key) {
                    missing.push(key.clone());
                }
            }
        } else {
            let conv_prefix = format!("{}.conv", prefix);
            let required_conv = [
                format!("{}.conv.weight", conv_prefix),
                format!("{}.in_proj.weight", conv_prefix),
                format!("{}.out_proj.weight", conv_prefix),
            ];
            for key in &required_conv {
                if !params.contains_key(key) {
                    missing.push(key.clone());
                }
            }
            if config.conv_bias {
                let required_bias = [
                    format!("{}.conv.bias", conv_prefix),
                    format!("{}.in_proj.bias", conv_prefix),
                    format!("{}.out_proj.bias", conv_prefix),
                ];
                for key in &required_bias {
                    if !params.contains_key(key) {
                        missing.push(key.clone());
                    }
                }
            }
        }
    }

    if !missing.is_empty() {
        // Cap the error string so huge missing-sets stay readable.
        let shown = &missing[..missing.len().min(20)];
        return Err(Error::from_reason(format!(
            "LFM2 checkpoint missing {} mandatory weight(s): {:?}{}",
            missing.len(),
            shown,
            if missing.len() > shown.len() {
                " ..."
            } else {
                ""
            }
        )));
    }

    Ok(())
}

/// Compute the deterministic resident-weight-byte total for the cache-limit
/// coordinator.
///
/// ## The packed sum IS the resident footprint (no dense deltas)
///
/// The baseline `sum(params.values().nbytes())` measures the PACKED checkpoint
/// tensors (`materialize_weights` evals exactly that set). EVERY quantized lfm2
/// tensor class stays PACKED-resident — none materializes a dense dequant copy:
///
/// - **Non-MoE linears** (attention q/k/v/out, conv in/out, dense-MLP gate/up/
///   down) are mode-aware `LinearProj`/`MLPVariant` backed by `QuantizedLinear`:
///   `forward` runs `mlx_quantized_matmul` on the packed weight, never reading
///   `get_weight()`.
/// - **MoE experts** are `QuantizedSwitchLinear` (`gather_qmm` on packed
///   tensors).
/// - **Embedding** installs a PACKED backend via
///   `nn::Embedding::load_quantized_packed`: the dense `vocab × hidden`
///   table is NEVER materialized — `forward` gather-then-dequantizes only the
///   looked-up rows, and the tied lm_head logits path runs
///   `Embedding::as_linear` (`mlx_quantized_matmul` on the packed tensors). The
///   packed embedding group is already in the baseline `params` sum, so its
///   resident footprint = packed (no `dense − packed` adder).
///
/// So for a fully-quantized lfm2 checkpoint (incl. the embedding) the resident
/// footprint is EXACTLY the packed sum — no dense residency to add. The helper
/// remains a function of `config` for forward compatibility but no longer needs
/// it.
fn compute_weight_bytes(params: &HashMap<String, MxArray>, _config: &Lfm2Config) -> u64 {
    // Resident footprint = packed bytes of every checkpoint tensor. All
    // quantized lfm2 tensor classes (non-MoE linears, MoE experts, embedding)
    // are packed-only resident, so there is no dense dequant copy to add.
    params_weight_bytes(params)
}

impl Lfm2Inner {
    /// Load an Lfm2Inner from a directory containing safetensors and config.json.
    ///
    /// All weight loading happens synchronously (designed to run on the model thread).
    ///
    /// Returns the constructed inner alongside a deterministic resident
    /// weight-byte total (via [`compute_weight_bytes`]) for the cache-limit
    /// coordinator. Every quantized lfm2 tensor class (non-MoE
    /// linears, MoE experts, embedding) is packed-only resident, so the total is
    /// exactly the packed-tensor sum — no dense dequant copies to add. See
    /// `cache_limit.rs` module docs for why this deterministic measurement is
    /// preferred over a process-wide `get_active_memory()` delta.
    pub fn load_from_dir(model_path: &str) -> Result<(Self, u64, u64)> {
        let path = Path::new(model_path);

        // Parse config
        let mut config = parse_config(path)?;

        let num_attn = config.full_attn_idxs().len();
        let num_conv = config.num_hidden_layers as usize - num_attn;
        info!(
            "LFM2 config: {}L ({}attn+{}conv), h={}, heads={}, kv_heads={}, head_dim={}, ff_dim={}, conv_L_cache={}",
            config.num_hidden_layers,
            num_attn,
            num_conv,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim(),
            config.computed_ff_dim(),
            config.conv_l_cache,
        );
        if config.is_moe() {
            info!(
                "LFM2 MoE: experts={:?}, top_k={:?}, num_dense_layers={:?}, moe_intermediate_size={:?}, use_expert_bias={}, norm_topk_prob={}",
                config.num_experts,
                config.num_experts_per_tok,
                config.num_dense_layers,
                config.moe_intermediate_size,
                config.use_expert_bias.unwrap_or(true),
                config.norm_topk_prob.unwrap_or(true),
            );
        }

        // Resolve durable paged-cache intent before opening the weight mmap so
        // the shard-identity guard brackets the complete load. LFM2 is a
        // hybrid cache: the paged full-attention blocks are committed only
        // together with the exact-boundary ShortConv sidecar installed by
        // `Lfm2Inner::build_cold_tier_context`.
        let family = if config.is_moe() { "lfm2_moe" } else { "lfm2" };
        let persist_env = std::env::var("MLX_PERSIST_PAGED_CACHE").ok();
        let persist_cold =
            resolve_persist_cold(family, persist_env.as_deref(), config.persist_paged_cache);
        let mut checkpoint_load =
            CheckpointLoadGuard::before_read(CheckpointFiles::Dir(path), persist_cold);

        // Quantization settings (read straight from config.json's
        // `quantization` block). For dense bf16 checkpoints these are the
        // affine defaults with empty overrides and `apply_weights`'s dense
        // branch ignores them.
        let (quant_bits, quant_group_size, top_level_mode, per_layer_quant) =
            load_quant_settings_from_disk(path, DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE)?;

        // Load safetensors
        let mut params = load_all_safetensors(path, false)?;
        checkpoint_load.record_read();

        // WATCHDOG / cold-mmap pre-warm — must precede the FIRST GPU eval of any
        // mmap-backed weight (FP8 dequant in `dequant_fp8_weights`, the tensor
        // rewiring in `sanitize_weights`, the per-layer finalize in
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
        let params = sanitize_weights(&mut params, &config)?;
        info!("Sanitized to {} tensors", params.len());

        // Authoritative quant signal: the presence of `.scales` tensors — the
        // SAME signal that gates compiled registration below. Resolve the
        // `use_block_paged_cache` default HERE (before `Lfm2Inner::new` consumes
        // `config` to build the paged adapter), keyed on tensors rather than
        // config metadata so it can never diverge from the registration gate for
        // a checkpoint whose `quantization` block lacks top-level `bits`/`mode`.
        // Block-paged attention is the default for every compatible LFM2
        // checkpoint. Explicit false remains available for diagnostics.
        let is_quantized = params.keys().any(|k| k.ends_with(".scales"));
        // sym8 scope: lfm2 consumes sym8 checkpoints FLAT only (compiled-FLAT
        // when registration succeeds, eager-FLAT when it aborts). The
        // an explicit or defaulted `use_block_paged_cache: true` must be forced flat —
        // eager-PAGED would be numerically fine (LinearProj dispatches sym8)
        // but slow, and compiled-PAGED is structurally barred anyway (the f32
        // [N] sym8 `.scales` fail the paged arm's `non_quant_floats_bf16`
        // invariant). Mirrors the qwen3.5 sym8 paged-pin override.
        let checkpoint_has_sym8 = has_sym8_mode(top_level_mode, &per_layer_quant);
        if checkpoint_has_sym8 && config.use_block_paged_cache == Some(true) {
            tracing::warn!(
                "LFM2: sym8 checkpoint pinned use_block_paged_cache:true; sym8 v1 is \
                 eager-FLAT only — forcing use_block_paged_cache=false."
            );
            config.use_block_paged_cache = Some(false);
        }
        {
            let resolved = Lfm2Config::resolve_use_block_paged_default(
                config.use_block_paged_cache,
                is_quantized,
            );
            config.use_block_paged_cache = resolved;
        }

        // Create inner model
        let mut inner = Lfm2Inner::new(config)?;
        inner.set_gen_defaults(crate::engine::persistence::parse_generation_defaults(path));

        // Apply weights
        apply_weights(
            &mut inner,
            &params,
            quant_bits,
            quant_group_size,
            top_level_mode,
            &per_layer_quant,
        )?;

        // Materialize weights in chunked evals to avoid Metal command buffer
        // timeouts. Without this, weights remain as lazy mmap references.
        let weights_resident = {
            let weight_refs: Vec<&MxArray> = params.values().collect();
            crate::array::memory::materialize_weights(&weight_refs)?
        };
        inner.size_paged_pool_after_weight_load()?;

        if persist_cold
            && let Some(context) = inner.build_cold_tier_context(model_path, &weights_resident)
        {
            if checkpoint_load.stable_after_fingerprint() {
                inner.attach_cold_tier(context, &weights_resident);
            } else {
                tracing::warn!(
                    "cold-tier persistence disabled for {model_path}: model directory changed \
                     during load (shard identity mismatch); KV and ShortConv persistence stay \
                     off for safety"
                );
            }
        }

        // NOTE: the cache-limit coordinator registration happens in
        // `Lfm2Model::load_from_dir` after this returns so the guard
        // can be carried out to the wrapper struct.

        // Load tokenizer
        let tokenizer_path = path.join("tokenizer.json");
        if tokenizer_path.exists() {
            let tokenizer = Qwen3Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {}", e)))?;
            inner.set_tokenizer(Arc::new(tokenizer));
            info!("Tokenizer loaded");
        }

        // Deterministic weight-byte total for the cache-limit coordinator,
        // computed from the still-live `params` map before it is dropped at
        // end-of-function. Every quantized lfm2 tensor class is
        // packed-only resident — the embedding installs a PACKED backend (its
        // dense `vocab × hidden` table is never materialized; `self.weight` is a
        // tiny placeholder), and the non-MoE/dense-MLP/MoE linears all run
        // `mlx_quantized_matmul`/`gather_qmm` on packed tensors. So the resident
        // footprint is EXACTLY the packed-tensor sum with NO dense dequant deltas
        // to add. See `compute_weight_bytes`'s doc comment for the rationale.
        let weight_bytes: u64 = compute_weight_bytes(&params, &inner.config);
        let pool_bytes = inner.paged_pool_allocated_bytes()?;

        Ok((inner, weight_bytes, pool_bytes))
    }
}

impl Lfm2Model {
    /// Load an LFM2 model from a directory containing safetensors and config.json.
    ///
    /// Spawns a dedicated model thread. The init_fn runs all weight loading on
    /// that thread, then the thread enters its command loop.
    pub async fn load_from_dir(model_path: &str) -> Result<Self> {
        let model_path = model_path.to_string();

        let (thread, (config, guards, paged_active)) = spawn_loaded_model_thread(
            "Model thread exited during load",
            move || {
                // `Lfm2Inner::load_from_dir` returns a deterministic
                // weight-byte total alongside the inner; register it
                // with the cache-limit coordinator here. No
                // active-memory sampling — the deterministic path is
                // race-free against concurrent inference. See
                // `cache_limit.rs` module docs.
                let (mut inner, weight_bytes, pool_bytes) = Lfm2Inner::load_from_dir(&model_path)?;
                let guards = register_loaded_weights_and_pool(
                    weight_bytes,
                    pool_bytes,
                    inner.pool_cache_limit_guard.take(),
                );
                let config = inner.config.clone();
                let paged_active = inner.paged_adapter.is_some();
                Ok((
                    super::model::Lfm2SchedulerState::new(inner)?,
                    (config, guards, paged_active),
                ))
            },
            |state, receiver| state.drive(receiver),
        )
        .await?;

        Ok(Lfm2Model {
            thread,
            config,
            paged_active,
            _cache_limit_guard: guards.cache_limit,
            _pool_cache_limit_guard: guards.pool_cache_limit,
        })
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::collections::HashMap;
    use std::path::Path;

    use napi::bindgen_prelude::Result;

    use crate::array::MxArray;
    use crate::models::quant_dispatch::{PerLayerMode, PerLayerQuant};
    use crate::models::quantized_linear::{QuantizedLinear, QuantizedSwitchLinear};
    use crate::nn::Embedding;

    use super::super::config::Lfm2Config;
    use super::super::model::Lfm2Inner;

    pub const FAMILY: &str = super::FAMILY;

    pub fn build_lfm2_qsl(
        params: &HashMap<String, MxArray>,
        prefix: &str,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        default_plq: PerLayerQuant,
    ) -> Result<Option<QuantizedSwitchLinear>> {
        super::build_lfm2_qsl(params, prefix, per_layer_quant, default_plq)
    }

    pub fn build_lfm2_gate_ql(
        params: &HashMap<String, MxArray>,
        prefix: &str,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        default_gate_plq: PerLayerQuant,
    ) -> Result<Option<QuantizedLinear>> {
        super::build_lfm2_gate_ql(params, prefix, per_layer_quant, default_gate_plq)
    }

    pub fn parse_config(model_path: &Path) -> Result<Lfm2Config> {
        super::parse_config(model_path)
    }

    pub fn sanitize_weights(
        params: &mut HashMap<String, MxArray>,
        config: &Lfm2Config,
    ) -> Result<HashMap<String, MxArray>> {
        super::sanitize_weights(params, config)
    }

    pub fn apply_weights(
        inner: &mut Lfm2Inner,
        params: &HashMap<String, MxArray>,
        quant_bits: i32,
        quant_group_size: i32,
        top_level_mode: Option<PerLayerMode>,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
    ) -> Result<()> {
        super::apply_weights(
            inner,
            params,
            quant_bits,
            quant_group_size,
            top_level_mode,
            per_layer_quant,
        )
    }

    pub fn validate_mandatory_weights(
        params: &HashMap<String, MxArray>,
        config: &Lfm2Config,
        num_layers: usize,
    ) -> Result<()> {
        super::validate_mandatory_weights(params, config, num_layers)
    }

    pub fn compute_weight_bytes(params: &HashMap<String, MxArray>, config: &Lfm2Config) -> u64 {
        super::compute_weight_bytes(params, config)
    }

    pub fn build_non_moe_ql(
        params: &HashMap<String, MxArray>,
        base: &str,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        default_plq: PerLayerQuant,
        family: &str,
    ) -> Result<Option<QuantizedLinear>> {
        crate::models::quant_dispatch::build_non_moe_ql(
            params,
            base,
            per_layer_quant,
            default_plq,
            family,
        )
    }

    pub fn plq_to_packed_params(
        plq: PerLayerQuant,
        ctx: &str,
        family: &str,
    ) -> Result<(i32, i32, &'static str)> {
        crate::models::quant_dispatch::plq_to_packed_params(plq, ctx, family)
    }

    pub fn load_embedding_affine_or_bf16(
        embedding: &mut Embedding,
        params: &HashMap<String, MxArray>,
        base: &str,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        default_plq: PerLayerQuant,
        family: &str,
    ) -> Result<()> {
        crate::models::quant_dispatch::load_embedding_affine_or_bf16(
            embedding,
            params,
            base,
            per_layer_quant,
            default_plq,
            family,
        )
    }
}
