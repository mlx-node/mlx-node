//! NemotronH checkpoint persistence: sanitize, quant dispatch, weight
//! application, and the load-with-thread entry point. Consumes the converter's
//! key space (HF names with `backbone.` stripped, per-expert projections
//! stacked under `mixer.experts.{up,down}_proj`).
//!
//! Three fail-closed quant rules, each rejecting a checkpoint that would
//! otherwise load and run wrong:
//!   * `weight_scale_2` is carried, NOT folded, so every NVFP4 prefix REQUIRES
//!     a Float32 `.global_scale`; defaulting it to 1.0 leaves the projection
//!     four orders of magnitude too large with no diagnostic.
//!   * Mamba `{in,out}_proj` are affine 8/32 carrying the layer's `input_amax`;
//!     one still declaring mxfp8 is pre-fix.
//!   * The MoE router pair stays at source F32; a BF16 bias collapses every
//!     expert onto one value.
//!
//! Everything else is dense bf16, including all `mtp.*`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use serde_json::Value;
use tracing::{info, warn};

use crate::array::{DType, MxArray};
use crate::engine::persistence::{
    KeyRule, RenameSpec, apply_rename_spec, load_all_safetensors, params_weight_bytes,
    parse_generation_defaults, prewarm_checkpoint_pages, register_loaded_weights_and_pool,
    spawn_loaded_model_thread,
};
use crate::models::quant_dispatch::{
    InputAmaxPolicy, PerLayerMode, PerLayerQuant, QlBuildSpec, QlFp8Policy, QlModeAllow,
    QlMxfp8Policy, QlSym8Policy, QlTiling, QslBuildSpec, QslFp8Policy, QslSym8Policy,
    admits_static_fp8_activation, build_ql, build_qsl, default_per_layer_quant, effective_plq_for,
    parse_quant_block, select_quantization_block,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, LinearProj, QuantizedLinear,
    QuantizedSwitchLinear, is_quantized_checkpoint,
};
use crate::tokenizer::Qwen3Tokenizer;

use super::config::{NemotronHConfig, parse_config};
use super::model::{NemotronHInner, NemotronHModel, reserve_configured_paged_pool};
use super::sparse_moe::ExpertProj;

/// Strip the HF backbone. model wrapper from a tensor or quant key.
fn strip_backbone(k: &str) -> &str {
    k.strip_prefix("backbone.").unwrap_or(k)
}

/// Declarative half of `sanitize_weights`: drop the safetensors
/// `__metadata__` sidecar (RAW — `backbone.__metadata__` still strips to
/// `__metadata__` and passes through, as before), strip `backbone.`, drop
/// the modelopt companion keys convert consumed, and apply the two exact
/// embedding/norm renames.
static NEMOTRON_RENAME_SPEC: RenameSpec<'static> = RenameSpec {
    raw_rules: &[KeyRule::DropExact("__metadata__")],
    strip_prefixes: &["backbone."],
    rules_require_strip: false,
    rules: &[
        // Modelopt companion tensors (raw HF checkpoint layout).
        KeyRule::DropSuffix(".weight_scale"),
        KeyRule::DropSuffix(".weight_scale_2"),
        KeyRule::DropSuffix(".input_scale"),
        KeyRule::RenameExact {
            from: "embeddings.weight",
            to: "embedding.weight",
        },
        KeyRule::RenameExact {
            from: "norm_f.weight",
            to: "final_norm.weight",
        },
    ],
    reject_duplicate_keys_as: None,
};

/// Sanitize the checkpoint tensors into the loader's canonical key space:
/// strip `backbone.`, rename, stack per-expert projections, drop the modelopt
/// companion keys convert consumed, and transpose conv1d into MLX orientation.
#[cfg(not(feature = "test-hooks"))]
fn sanitize_weights(
    params: HashMap<String, MxArray>,
    config: &NemotronHConfig,
) -> Result<HashMap<String, MxArray>> {
    sanitize_weights_inner(params, config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sanitize_weights(
    params: HashMap<String, MxArray>,
    config: &NemotronHConfig,
) -> Result<HashMap<String, MxArray>> {
    sanitize_weights_inner(params, config)
}

fn sanitize_weights_inner(
    params: HashMap<String, MxArray>,
    config: &NemotronHConfig,
) -> Result<HashMap<String, MxArray>> {
    let params = apply_rename_spec(params, &NEMOTRON_RENAME_SPEC)?;
    stack_experts_and_transpose_conv1d(params, config)
}

/// Value hook: collect `layers.{n}.mixer.experts.{e}.{proj}.weight` (and the
/// `mtp.layers.` twin) into per-projection buckets, stack them along a new
/// leading axis, and transpose `.mixer.conv1d.weight` from HF
/// [out, in/groups, kernel] into MLX [out, kernel, in/groups] orientation.
fn stack_experts_and_transpose_conv1d(
    params: HashMap<String, MxArray>,
    config: &NemotronHConfig,
) -> Result<HashMap<String, MxArray>> {
    let mut result: HashMap<String, MxArray> = HashMap::new();
    let mut expert_weights: HashMap<String, Vec<(usize, MxArray)>> = HashMap::new();

    for (name, array) in params {
        if let Some(rest) = name.strip_prefix("layers.")
            && let Some(rest) = rest.strip_suffix(".weight")
            && let Some((layer, exp)) = rest.split_once(".mixer.experts.")
        {
            let parts: Vec<&str> = exp.split('.').collect();
            if parts.len() == 2 {
                let expert_idx: usize = parts[0].parse().map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to parse expert index from weight '{}': {}",
                        name, e
                    ))
                })?;
                let proj = parts[1];
                let key = format!("layers.{}.mixer.experts.{}.weight", layer, proj);
                expert_weights
                    .entry(key)
                    .or_default()
                    .push((expert_idx, array));
                continue;
            }
        }
        if let Some(rest) = name.strip_prefix("mtp.layers.")
            && let Some(rest) = rest.strip_suffix(".weight")
            && let Some((mtp_layer, exp)) = rest.split_once(".mixer.experts.")
        {
            let parts: Vec<&str> = exp.split('.').collect();
            if parts.len() == 2 {
                let expert_idx: usize = parts[0].parse().map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to parse MTP expert index from weight '{}': {}",
                        name, e
                    ))
                })?;
                let proj = parts[1];
                let key = format!("mtp.layers.{}.mixer.experts.{}.weight", mtp_layer, proj);
                expert_weights
                    .entry(key)
                    .or_default()
                    .push((expert_idx, array));
                continue;
            }
        }

        // conv1d weight: HF [out, in/groups, kernel] -> MLX [out, kernel, in/groups].
        let array = if name.contains(".mixer.conv1d.weight") {
            let shape = array.shape()?;
            if shape.len() == 3 && shape[2] != 1 {
                array.transpose(Some(&[0, 2, 1]))?
            } else {
                array
            }
        } else {
            array
        };

        result.insert(name, array);
    }

    if !expert_weights.is_empty() {
        for (key, mut experts) in expert_weights {
            experts.sort_by_key(|(idx, _)| *idx);
            let expected = config.n_routed_experts as usize;
            if experts.len() != expected {
                return Err(Error::from_reason(format!(
                    "Expected {} experts for {}, got {}",
                    expected,
                    key,
                    experts.len()
                )));
            }
            let arrays: Vec<&MxArray> = experts.iter().map(|(_, a)| a).collect();
            let stacked = MxArray::stack(arrays, Some(0))?;
            result.insert(key, stacked);
        }
    }

    Ok(result)
}

/// Actionable tail on every fail-closed format rejection. Each one is only
/// reachable from a stale checkpoint, and re-converting is the only fix.
const REGENERATE_HINT: &str = "This checkpoint is stale — its on-disk quantization format is no longer supported. Re-run `mlx convert -m nemotron_h` against the NVIDIA source to regenerate it.";

/// Fetch the MANDATORY `[E]` Float32 NVFP4 global scale for a stacked expert
/// projection. Fail-closed: defaulting a missing key to 1.0 blows the
/// projection up by four orders of magnitude with no diagnostic.
fn require_expert_global_scale(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    n_routed_experts: i64,
) -> Result<MxArray> {
    let key = format!("{prefix}.global_scale");
    let gs = params.get(&key).ok_or_else(|| {
        Error::from_reason(format!(
            "NVFP4 expert projection '{prefix}' is missing the mandatory '{key}' tensor. \
             {REGENERATE_HINT}"
        ))
    })?;
    let dtype = gs.dtype()?;
    if dtype != DType::Float32 {
        return Err(Error::from_reason(format!(
            "'{key}' must be Float32, got {dtype:?} — bf16 would round weight_scale_2 (~8.6e-5) \
             with ~0.4% error and silently re-introduce the scale bug. {REGENERATE_HINT}"
        )));
    }
    let shape = gs.shape()?.to_vec();
    if shape != vec![n_routed_experts] {
        return Err(Error::from_reason(format!(
            "'{key}' must have shape [{n_routed_experts}] (one weight_scale_2 per expert — it \
             VARIES per expert), got {shape:?}. {REGENERATE_HINT}"
        )));
    }
    Ok(gs.clone())
}

/// Fetch the MANDATORY per-tensor NVFP4 global scale for a 2-D projection.
/// Same fail-closed contract as the stacked variant, and returns a 1-element
/// Float32 TENSOR rather than an `f64` — `mul_scalar` builds its scalar in the
/// ARRAY's dtype and would round this tiny scale away on a bf16 activation.
fn require_scalar_global_scale(params: &HashMap<String, MxArray>, prefix: &str) -> Result<MxArray> {
    let key = format!("{prefix}.global_scale");
    let gs = params.get(&key).ok_or_else(|| {
        Error::from_reason(format!(
            "NVFP4 projection '{prefix}' is missing the mandatory '{key}' tensor. \
             {REGENERATE_HINT}"
        ))
    })?;
    let dtype = gs.dtype()?;
    if dtype != DType::Float32 {
        return Err(Error::from_reason(format!(
            "'{key}' must be Float32, got {dtype:?} — bf16 would round weight_scale_2 (~8.6e-5) \
             with ~0.4% error and silently re-introduce the scale bug. {REGENERATE_HINT}"
        )));
    }
    if gs.size()? != 1 {
        return Err(Error::from_reason(format!(
            "'{key}' must be a single per-tensor scalar, got shape {:?}. {REGENERATE_HINT}",
            gs.shape()?.as_ref()
        )));
    }
    let v = gs.item_at_float32(0)? as f64;
    if !v.is_finite() || v <= 0.0 {
        return Err(Error::from_reason(format!(
            "'{key}' must be finite and positive, got {v}. {REGENERATE_HINT}"
        )));
    }
    gs.reshape(&[1])
}

/// Does the RUNTIME have somewhere to apply a 2-D NVFP4 projection's
/// per-tensor `.global_scale`? Only the shared experts; `QuantizedLinear` has
/// no such field, so any other prefix reaching the nvfp4 arm of `try_build_ql`
/// would build a valid-looking projection orders of magnitude too large —
/// `lm_head` enters that arm on every load.
fn nvfp4_global_scale_is_applied(prefix: &str) -> bool {
    prefix.ends_with(".mixer.shared_experts.up_proj")
        || prefix.ends_with(".mixer.shared_experts.down_proj")
}

/// Map a modelopt quant_algo string to a PerLayerMode (with fixed bits).
fn modelopt_mode(algo: &str, key: &str) -> Result<PerLayerQuant> {
    match algo {
        "W4A16_NVFP4" => Ok(PerLayerQuant {
            bits: 4,
            group_size: 16,
            mode: PerLayerMode::Nvfp4,
            input_amax: None,
            layout: Default::default(),
        }),
        // NVIDIA's per-tensor E4M3 weights are ingested as affine 8-bit
        // group-32, not MLX mxfp8 — see convert::recipe::fp8_to_affine8.
        "FP8" | "W8A8_FP8" => Ok(PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        }),
        "MIXED_PRECISION" => Err(Error::from_reason(format!(
            "quantization override '{key}': 'MIXED_PRECISION' is the top-level container, not a layer mode"
        ))),
        other => Err(Error::from_reason(format!(
            "quantization override '{key}': unsupported modelopt quant_algo '{other}'"
        ))),
    }
}

/// Parse the checkpoint's quantization block, supporting BOTH the mlx schema
/// convert produces and the raw NVIDIA modelopt schema of the HF checkpoint.
#[cfg(not(feature = "test-hooks"))]
fn parse_nemotron_quant_settings(
    quant_cfg: Option<&Value>,
) -> Result<(Option<PerLayerMode>, HashMap<String, PerLayerQuant>)> {
    parse_nemotron_quant_settings_inner(quant_cfg)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_nemotron_quant_settings(
    quant_cfg: Option<&Value>,
) -> Result<(Option<PerLayerMode>, HashMap<String, PerLayerQuant>)> {
    parse_nemotron_quant_settings_inner(quant_cfg)
}

fn parse_nemotron_quant_settings_inner(
    quant_cfg: Option<&Value>,
) -> Result<(Option<PerLayerMode>, HashMap<String, PerLayerQuant>)> {
    // mlx schema (mode/bits at top level) - delegate to the shared parser.
    if quant_cfg.is_some_and(|q| q.get("mode").is_some() || q.get("bits").is_some()) {
        let parsed = parse_quant_block(quant_cfg, DEFAULT_QUANT_GROUP_SIZE)?;
        return Ok(canonicalize_nemotron_per_layer(parsed));
    }
    if quant_cfg.is_none() || !quant_cfg.is_some_and(|q| q.get("quantized_layers").is_some()) {
        return Ok((None, HashMap::new()));
    }

    let obj = quant_cfg
        .and_then(Value::as_object)
        .ok_or_else(|| Error::from_reason("Invalid quantization metadata: expected an object"))?;
    let layers_obj = obj
        .get("quantized_layers")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            Error::from_reason("modelopt quantization block missing 'quantized_layers' object")
        })?;

    let mut per_layer: HashMap<String, PerLayerQuant> = HashMap::new();
    let mut stacked_aliases: Vec<(String, PerLayerQuant)> = Vec::new();
    for (key, value) in layers_obj {
        let algo = value
            .get("quant_algo")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "quantization override '{key}': missing or invalid quant_algo"
                ))
            })?;
        let mut plq = modelopt_mode(algo, key)?;
        if let Some(amax) = value.get("input_amax").and_then(Value::as_f64) {
            if !admits_static_fp8_activation(plq.mode, plq.bits, plq.group_size) {
                return Err(Error::from_reason(format!(
                    "quantization override '{key}': input_amax is only valid on static-FP8 layers (mxfp8 8/32 or affine 8/32)"
                )));
            }
            plq.input_amax = Some(amax as f32);
        }
        let normalized = strip_backbone(key).to_string();
        per_layer.insert(normalized.clone(), plq);
        // Register the stacked-expert alias from any single expert entry:
        // layers.{i}.mixer.experts.{j}.{proj} -> layers.{i}.mixer.experts.{proj}
        if let Some(rest) = normalized.strip_prefix("layers.")
            && let Some((layer, exp)) = rest.split_once(".mixer.experts.")
            && let Some((_, proj)) = exp.split_once('.')
        {
            let alias = format!("layers.{}.mixer.experts.{}", layer, proj);
            stacked_aliases.push((alias, plq));
        }
    }
    for (alias, plq) in stacked_aliases {
        per_layer.entry(alias).or_insert(plq);
    }
    Ok(canonicalize_nemotron_per_layer((None, per_layer)))
}

/// Canonicalize per-layer quantization override keys into the sanitized tensor
/// space the loader looks up. The shared parser strips HF wrapper prefixes but
/// not the Nemotron-specific `backbone.` segment [`sanitize_weights`] removes,
/// so without this every per-layer override silently misses and the mamba
/// projections fall back to the top-level nvfp4 default.
fn canonicalize_nemotron_per_layer(
    (top_level, per_layer): (Option<PerLayerMode>, HashMap<String, PerLayerQuant>),
) -> (Option<PerLayerMode>, HashMap<String, PerLayerQuant>) {
    (
        top_level,
        per_layer
            .into_iter()
            .map(|(key, plq)| (strip_backbone(&key).to_string(), plq))
            .collect(),
    )
}

/// A mamba projection declared `mxfp8` is a pre-affine checkpoint. It would
/// otherwise LOAD and RUN, quietly off across the sequence-mixing backbone; the
/// on-disk `.weight` bytes are identical under both modes, so the declared mode
/// is the only thing that can tell them apart.
#[cfg(not(feature = "test-hooks"))]
fn reject_legacy_mxfp8_mamba(per_layer: &HashMap<String, PerLayerQuant>) -> Result<()> {
    reject_legacy_mxfp8_mamba_inner(per_layer)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn reject_legacy_mxfp8_mamba(per_layer: &HashMap<String, PerLayerQuant>) -> Result<()> {
    reject_legacy_mxfp8_mamba_inner(per_layer)
}

fn reject_legacy_mxfp8_mamba_inner(per_layer: &HashMap<String, PerLayerQuant>) -> Result<()> {
    for (key, plq) in per_layer {
        if plq.mode == PerLayerMode::Mxfp8
            && (key.ends_with(".mixer.in_proj") || key.ends_with(".mixer.out_proj"))
        {
            return Err(Error::from_reason(format!(
                "Nemotron-H projection '{key}' is declared mxfp8. {REGENERATE_HINT}"
            )));
        }
    }
    Ok(())
}

/// Affine-8/32 mamba projections carry floating `.scales` AND a same-shaped
/// floating `.biases`; an mxfp8-era payload has neither, which the builder
/// accepts happily and MLX only rejects at FORWARD time.
#[cfg(not(feature = "test-hooks"))]
fn require_affine_sidecars(params: &HashMap<String, MxArray>, prefix: &str) -> Result<()> {
    require_affine_sidecars_inner(params, prefix)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn require_affine_sidecars(params: &HashMap<String, MxArray>, prefix: &str) -> Result<()> {
    require_affine_sidecars_inner(params, prefix)
}

fn require_affine_sidecars_inner(params: &HashMap<String, MxArray>, prefix: &str) -> Result<()> {
    let scales = params.get(&format!("{prefix}.scales")).ok_or_else(|| {
        Error::from_reason(format!(
            "affine projection '{prefix}' is missing '.scales'. {REGENERATE_HINT}"
        ))
    })?;
    let scales_dtype = scales.dtype()?;
    if !matches!(
        scales_dtype,
        DType::BFloat16 | DType::Float16 | DType::Float32
    ) {
        return Err(Error::from_reason(format!(
            "affine projection '{prefix}': '.scales' is {scales_dtype:?}, expected a floating \
             dtype — Uint8 scales are the superseded mxfp8 payload. {REGENERATE_HINT}"
        )));
    }
    let biases = params.get(&format!("{prefix}.biases")).ok_or_else(|| {
        Error::from_reason(format!(
            "affine projection '{prefix}' is missing the mandatory '.biases' sidecar. \
             {REGENERATE_HINT}"
        ))
    })?;
    let biases_dtype = biases.dtype()?;
    let biases_shape = biases.shape()?.to_vec();
    let scales_shape = scales.shape()?.to_vec();
    if !matches!(
        biases_dtype,
        DType::BFloat16 | DType::Float16 | DType::Float32
    ) || biases_shape != scales_shape
    {
        return Err(Error::from_reason(format!(
            "affine projection '{prefix}': '.biases' {biases_dtype:?}{biases_shape:?} must match \
             '.scales' {scales_dtype:?}{scales_shape:?}. {REGENERATE_HINT}"
        )));
    }
    Ok(())
}

/// Read the quantization block from config.json. Absent = dense checkpoint.
fn load_quant_settings(
    path: &Path,
) -> Result<(Option<PerLayerMode>, HashMap<String, PerLayerQuant>)> {
    let config_path = path.join("config.json");
    let Ok(raw_str) = fs::read_to_string(&config_path) else {
        return Ok((None, HashMap::new()));
    };
    let Ok(raw) = serde_json::from_str::<Value>(&raw_str) else {
        return Ok((None, HashMap::new()));
    };
    let quant_cfg = select_quantization_block(&raw)?;
    parse_nemotron_quant_settings(quant_cfg)
}

/// Apply the sanitized weights to a constructed inner. Every quantizable
/// projection resolves its `PerLayerQuant` and dispatches on the mode; dense
/// projections fall through to `set_weight` with a dtype guard so packed
/// storage can never enter dense math.
#[cfg(not(feature = "test-hooks"))]
fn apply_weights(
    inner: &mut NemotronHInner,
    params: &HashMap<String, MxArray>,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    apply_weights_inner(inner, params, top_level_mode, per_layer_quant)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_weights(
    inner: &mut NemotronHInner,
    params: &HashMap<String, MxArray>,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    apply_weights_inner(inner, params, top_level_mode, per_layer_quant)
}

fn apply_weights_inner(
    inner: &mut NemotronHInner,
    params: &HashMap<String, MxArray>,
    top_level_mode: Option<PerLayerMode>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
) -> Result<()> {
    let is_quantized = is_quantized_checkpoint(params);
    let default_plq = default_per_layer_quant(
        DEFAULT_QUANT_BITS,
        DEFAULT_QUANT_GROUP_SIZE,
        top_level_mode.unwrap_or(PerLayerMode::Affine),
    );
    let plq_for = |prefix: &str| -> PerLayerQuant {
        effective_plq_for(prefix, per_layer_quant, default_plq, None)
    };

    let validate_nvfp4 = |prefix: &str| -> Result<()> {
        // FAIL-CLOSED: the per-tensor `.global_scale` is applied by the CALLER,
        // and only the shared-expert caller has a slot for it, so building here
        // would drop `weight_scale_2` silently.
        if !nvfp4_global_scale_is_applied(prefix) {
            return Err(Error::from_reason(format!(
                "NVFP4 projection '{prefix}' is packed nvfp4 (.weight + .scales), but \
                 only the shared experts apply the per-tensor '.global_scale' at \
                 runtime — loading it here would drop weight_scale_2 and run the \
                 projection ~1/weight_scale_2 (~1.15e4x) too large. {REGENERATE_HINT}"
            )));
        }
        Ok(())
    };
    let try_build_ql =
        |params: &HashMap<String, MxArray>, prefix: &str| -> Result<Option<QuantizedLinear>> {
            let plq = plq_for(prefix);
            let mxfp8_err =
                format!("Nemotron-H projection '{prefix}' resolves to mxfp8. {REGENERATE_HINT}");
            build_ql(
                params,
                prefix,
                plq,
                QlBuildSpec {
                    validate_storage: false,
                    fp8: QlFp8Policy::ReturnNone,
                    sym8: QlSym8Policy::ReturnNone,
                    mxfp8: QlMxfp8Policy::Reject { reason: &mxfp8_err },
                    mxfp4: QlModeAllow::ReturnNone,
                    kquant: QlModeAllow::ReturnNone,
                    tiling: QlTiling::None,
                    input_amax: InputAmaxPolicy::Unconditional,
                    validate_nvfp4: Some(&validate_nvfp4),
                    validate_affine: Some(&require_affine_sidecars),
                    ..QlBuildSpec::standard("Nemotron-H")
                },
            )
        };
    // Stacked-expert builder (3-D [E,N,K]). An NVFP4 stack is unusable without
    // its [E] global scale, so a missing sidecar is an error, not a fallback.
    let n_routed_experts = inner.config.n_routed_experts as i64;
    let resolve_expert_scale = |params: &HashMap<String, MxArray>, prefix: &str| {
        require_expert_global_scale(params, prefix, n_routed_experts)
    };
    let try_build_qsl = |params: &HashMap<String, MxArray>,
                         prefix: &str|
     -> Result<Option<QuantizedSwitchLinear>> {
        let plq = plq_for(prefix);
        build_qsl(
            params,
            prefix,
            plq,
            QslBuildSpec {
                family: "Nemotron-H",
                validate_storage: false,
                fp8: QslFp8Policy::ReturnNone,
                sym8: QslSym8Policy::ReturnNone,
                nvfp4_only: true,
                affine_optional_outer_scale: false,
                nvfp4_outer_scale: Some(&resolve_expert_scale),
            },
        )
    };

    let emb = params.get("embedding.weight").ok_or_else(|| {
        Error::from_reason("Checkpoint missing required tensor 'embedding.weight'")
    })?;
    crate::models::quant_dispatch::ensure_dense_weight_floating("embedding.weight", emb)?;
    inner.embedding.set_weight(emb)?;

    let final_norm = params.get("final_norm.weight").ok_or_else(|| {
        Error::from_reason("Checkpoint missing required tensor 'final_norm.weight'")
    })?;
    inner.final_norm.set_weight(final_norm)?;

    // lm_head. Always present: this family is UNTIED.
    if is_quantized {
        if let Some(ql) = try_build_ql(params, "lm_head")? {
            inner.lm_head = Some(LinearProj::Quantized(ql));
        } else if let Some(w) = params.get("lm_head.weight") {
            crate::models::quant_dispatch::ensure_dense_weight_floating("lm_head.weight", w)?;
            let mut head = LinearProj::Standard(crate::nn::Linear::new(
                inner.config.hidden_size as u32,
                inner.config.vocab_size as u32,
                Some(false),
            )?);
            head.set_weight(w, "lm_head")?;
            inner.lm_head = Some(head);
        }
    } else if let Some(w) = params.get("lm_head.weight") {
        crate::models::quant_dispatch::ensure_dense_weight_floating("lm_head.weight", w)?;
        let mut head = LinearProj::Standard(crate::nn::Linear::new(
            inner.config.hidden_size as u32,
            inner.config.vocab_size as u32,
            Some(false),
        )?);
        head.set_weight(w, "lm_head")?;
        inner.lm_head = Some(head);
    }
    if inner.lm_head.is_none() {
        return Err(Error::from_reason(
            "Checkpoint missing lm_head.weight (NemotronH has an untied lm_head)",
        ));
    }

    for (i, layer) in inner.layers.iter_mut().enumerate() {
        let prefix = format!("layers.{}", i);

        if let Some(m) = layer.mamba_mut() {
            let in_key = format!("{prefix}.mixer.in_proj");
            if let Some(ql) = try_build_ql(params, &in_key)? {
                m.in_proj.set_quantized(ql);
            } else if let Some(w) = params.get(&format!("{in_key}.weight")) {
                crate::models::quant_dispatch::ensure_dense_weight_floating(
                    &format!("{in_key}.weight"),
                    w,
                )?;
                m.in_proj.set_weight(w, "in_proj")?;
            } else {
                return Err(Error::from_reason(format!(
                    "Mamba layer {i}: missing required projection '{in_key}' (quantized or dense)"
                )));
            }
            let out_key = format!("{prefix}.mixer.out_proj");
            if let Some(ql) = try_build_ql(params, &out_key)? {
                m.out_proj.set_quantized(ql);
            } else if let Some(w) = params.get(&format!("{out_key}.weight")) {
                crate::models::quant_dispatch::ensure_dense_weight_floating(
                    &format!("{out_key}.weight"),
                    w,
                )?;
                m.out_proj.set_weight(w, "out_proj")?;
            } else {
                return Err(Error::from_reason(format!(
                    "Mamba layer {i}: missing required projection '{out_key}' (quantized or dense)"
                )));
            }
            for name in [
                "conv1d.weight",
                "conv1d.bias",
                "dt_bias",
                "A_log",
                "D",
                "norm.weight",
            ] {
                let key = format!("{prefix}.mixer.{name}");
                let w = params.get(&key).ok_or_else(|| {
                    Error::from_reason(format!("Mamba layer {i}: missing required tensor '{key}'"))
                })?;
                match name {
                    "conv1d.weight" => m.conv1d.set_weight(w)?,
                    "conv1d.bias" => m.conv1d.set_bias(Some(w))?,
                    "dt_bias" => m.dt_bias = w.astype(DType::Float32)?,
                    "A_log" => m.a_log = w.astype(DType::Float32)?,
                    "D" => m.d = w.astype(DType::Float32)?,
                    _ => m.norm_weight = w.astype(DType::Float32)?,
                }
            }
        }

        if let Some(a) = layer.attention_mut() {
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                let key = format!("{prefix}.mixer.{proj}.weight");
                let w = params.get(&key).ok_or_else(|| {
                    Error::from_reason(format!(
                        "Attention layer {i}: missing required tensor '{key}'"
                    ))
                })?;
                crate::models::quant_dispatch::ensure_dense_weight_floating(&key, w)?;
                match proj {
                    "q_proj" => a.q_proj.set_weight(w, "q_proj")?,
                    "k_proj" => a.k_proj.set_weight(w, "k_proj")?,
                    "v_proj" => a.v_proj.set_weight(w, "v_proj")?,
                    _ => a.o_proj.set_weight(w, "o_proj")?,
                }
            }
        }

        if let Some(m) = layer.moe_mut() {
            let gate_key = format!("{prefix}.mixer.gate.weight");
            let gate_w = params.get(&gate_key).ok_or_else(|| {
                Error::from_reason(format!(
                    "MoE layer {i}: missing required tensor '{gate_key}'"
                ))
            })?;
            m.gate.set_weight(&gate_w.astype(DType::Float32)?, "gate")?;
            let bias_key = format!("{prefix}.mixer.gate.e_score_correction_bias");
            let bias_w = params.get(&bias_key).ok_or_else(|| {
                Error::from_reason(format!(
                    "MoE layer {i}: missing required tensor '{bias_key}'"
                ))
            })?;
            // BF16's ULP at the router bias magnitude exceeds the entire
            // inter-expert spread, so a BF16 copy collapses every entry onto
            // one value and DELETES the load-balancing correction.
            if bias_w.dtype()? == DType::BFloat16 {
                return Err(Error::from_reason(format!(
                    "MoE layer {i}: '{bias_key}' is BF16. {REGENERATE_HINT}"
                )));
            }
            m.e_score_correction_bias = bias_w.astype(DType::Float32)?;
            let up_key = format!("{prefix}.mixer.experts.up_proj");
            let down_key = format!("{prefix}.mixer.experts.down_proj");
            let up = build_expert_stack(params, &up_key, &try_build_qsl)?.ok_or_else(|| {
                Error::from_reason(format!("MoE layer {i}: missing experts.up_proj weight"))
            })?;
            let down = build_expert_stack(params, &down_key, &try_build_qsl)?.ok_or_else(|| {
                Error::from_reason(format!("MoE layer {i}: missing experts.down_proj weight"))
            })?;
            m.experts.set_experts(up, down)?;
            for proj in ["up_proj", "down_proj"] {
                let key = format!("{prefix}.mixer.shared_experts.{proj}");
                if let Some(ql) = try_build_ql(params, &key)? {
                    // Only NVFP4 carries a per-tensor global scale, and a
                    // missing one is fail-closed.
                    let global_scale = if plq_for(&key).mode == PerLayerMode::Nvfp4 {
                        Some(require_scalar_global_scale(params, &key)?)
                    } else {
                        None
                    };
                    match proj {
                        "up_proj" => {
                            m.shared_experts.up_proj.set_quantized(ql);
                            m.shared_experts.up_global_scale = global_scale;
                        }
                        _ => {
                            m.shared_experts.down_proj.set_quantized(ql);
                            m.shared_experts.down_global_scale = global_scale;
                        }
                    }
                } else if let Some(w) = params.get(&format!("{key}.weight")) {
                    crate::models::quant_dispatch::ensure_dense_weight_floating(
                        &format!("{key}.weight"),
                        w,
                    )?;
                    match proj {
                        "up_proj" => m.shared_experts.up_proj.set_weight(w, "shared_up")?,
                        _ => m.shared_experts.down_proj.set_weight(w, "shared_down")?,
                    }
                } else {
                    return Err(Error::from_reason(format!(
                        "MoE layer {i}: missing required projection '{key}' (quantized or dense)"
                    )));
                }
            }
        }

        let norm_key = format!("{prefix}.norm.weight");
        let norm_w = params.get(&norm_key).ok_or_else(|| {
            Error::from_reason(format!("Layer {i}: missing required tensor '{norm_key}'"))
        })?;
        layer.set_norm_weight(norm_w)?;
    }

    /// Build one stacked expert projection, or None on a non-expert layer.
    fn build_expert_stack<F>(
        params: &HashMap<String, MxArray>,
        key: &str,
        try_build_qsl: &F,
    ) -> Result<Option<super::sparse_moe::ExpertProj>>
    where
        F: Fn(&HashMap<String, MxArray>, &str) -> Result<Option<QuantizedSwitchLinear>>,
    {
        if let Some(qsl) = try_build_qsl(params, key)? {
            return Ok(Some(super::sparse_moe::ExpertProj::Quantized(qsl)));
        }
        if let Some(w) = params.get(&format!("{}.weight", key)) {
            crate::models::quant_dispatch::ensure_dense_weight_floating(
                &format!("{}.weight", key),
                w,
            )?;
            return Ok(Some(super::sparse_moe::ExpertProj::Dense(w.clone())));
        }
        Ok(None)
    }

    apply_mtp_weights(inner, params)?;

    Ok(())
}

/// Load the dense bf16 `mtp.*` weights. Fails closed on a PARTIAL set.
#[cfg(not(feature = "test-hooks"))]
fn apply_mtp_weights(inner: &mut NemotronHInner, params: &HashMap<String, MxArray>) -> Result<()> {
    apply_mtp_weights_inner(inner, params)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_mtp_weights(
    inner: &mut NemotronHInner,
    params: &HashMap<String, MxArray>,
) -> Result<()> {
    apply_mtp_weights_inner(inner, params)
}

fn apply_mtp_weights_inner(
    inner: &mut NemotronHInner,
    params: &HashMap<String, MxArray>,
) -> Result<()> {
    let Some(mtp) = inner.mtp.as_mut() else {
        return Ok(());
    };
    let required = [
        "mtp.layers.0.enorm.weight",
        "mtp.layers.0.hnorm.weight",
        "mtp.layers.0.eh_proj.weight",
        "mtp.layers.0.norm.weight",
        "mtp.layers.0.mixer.q_proj.weight",
        "mtp.layers.0.mixer.k_proj.weight",
        "mtp.layers.0.mixer.v_proj.weight",
        "mtp.layers.0.mixer.o_proj.weight",
        "mtp.layers.1.norm.weight",
        "mtp.layers.1.final_layernorm.weight",
        "mtp.layers.1.mixer.gate.weight",
        "mtp.layers.1.mixer.gate.e_score_correction_bias",
        "mtp.layers.1.mixer.experts.up_proj.weight",
        "mtp.layers.1.mixer.experts.down_proj.weight",
        "mtp.layers.1.mixer.shared_experts.up_proj.weight",
        "mtp.layers.1.mixer.shared_experts.down_proj.weight",
    ];
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|k| !params.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        inner.mtp_weights_loaded = false;
        warn!(
            "NemotronH config declares an MTP head (n_mtp_layers={}), but MTP weights are              incomplete; disabling speculative MTP. Missing first entries: {:?} ({} total)",
            inner.config.n_mtp_layers,
            &missing[..missing.len().min(8)],
            missing.len()
        );
        return Ok(());
    }

    // The `required` gate above guarantees presence; keep the lookups
    // fallible anyway so a future drift in that list can't panic across FFI.
    let get = |key: &str| -> Result<&MxArray> {
        params
            .get(key)
            .ok_or_else(|| Error::from_reason(format!("NemotronH MTP weight {key} missing")))
    };

    // The MTP head runs its OWN attention over its OWN KV cache, so k_proj /
    // v_proj are live weights. A mis-shaped one would only surface as a matmul
    // failure deep inside the first draft; fail closed here instead.
    let kv_dim = (inner.config.num_key_value_heads * inner.config.head_dim) as i64;
    let hidden = inner.config.hidden_size as i64;
    for key in [
        "mtp.layers.0.mixer.k_proj.weight",
        "mtp.layers.0.mixer.v_proj.weight",
    ] {
        let w = get(key)?;
        let shape = w.shape()?.to_vec();
        if shape.len() != 2 || shape[0] != kv_dim || shape[1] != hidden {
            inner.mtp_weights_loaded = false;
            warn!(
                "NemotronH MTP weight {} has shape {:?}, expected [{}, {}]                  (num_key_value_heads * head_dim, hidden_size); disabling speculative MTP",
                key, shape, kv_dim, hidden
            );
            return Ok(());
        }
    }

    // Installed VERBATIM as dense bf16 — there is no dequant path on the MTP
    // ingest, so a packed or mis-shaped tensor would surface as garbage logits
    // deep inside the first draft.
    let n_experts = inner.config.n_routed_experts as i64;
    let inter = inner.config.intermediate_size as i64;
    let shared_inter = inner.config.moe_shared_expert_intermediate_size as i64;
    for (key, want) in [
        (
            "mtp.layers.1.mixer.experts.up_proj.weight",
            vec![n_experts, inter, hidden],
        ),
        (
            "mtp.layers.1.mixer.experts.down_proj.weight",
            vec![n_experts, hidden, inter],
        ),
        (
            "mtp.layers.1.mixer.shared_experts.up_proj.weight",
            vec![shared_inter, hidden],
        ),
        (
            "mtp.layers.1.mixer.shared_experts.down_proj.weight",
            vec![hidden, shared_inter],
        ),
    ] {
        let w = get(key)?;
        let dtype = w.dtype()?;
        let shape = w.shape()?.to_vec();
        if !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16) || shape != want {
            inner.mtp_weights_loaded = false;
            warn!(
                "NemotronH MTP weight {} is {:?}{:?}, expected a floating {:?} (the MTP ingest \
                 has no dequant path); disabling speculative MTP",
                key, dtype, shape, want
            );
            return Ok(());
        }
    }

    mtp.enorm.set_weight(get("mtp.layers.0.enorm.weight")?)?;
    mtp.hnorm.set_weight(get("mtp.layers.0.hnorm.weight")?)?;
    mtp.eh_proj
        .set_weight(get("mtp.layers.0.eh_proj.weight")?, "mtp.eh_proj")?;
    mtp.final_layernorm
        .set_weight(get("mtp.layers.1.final_layernorm.weight")?)?;

    {
        let layer = &mut mtp.layers[0];
        layer.norm.set_weight(get("mtp.layers.0.norm.weight")?)?;
        let attn = match &mut layer.mixer {
            super::mtp::NemotronHMtpMixer::Attention(a) => a,
            _ => return Err(Error::from_reason("MTP layer 0 must be attention")),
        };
        attn.q_proj
            .set_weight(get("mtp.layers.0.mixer.q_proj.weight")?, "mtp.q_proj")?;
        attn.k_proj
            .set_weight(get("mtp.layers.0.mixer.k_proj.weight")?, "mtp.k_proj")?;
        attn.v_proj
            .set_weight(get("mtp.layers.0.mixer.v_proj.weight")?, "mtp.v_proj")?;
        attn.o_proj
            .set_weight(get("mtp.layers.0.mixer.o_proj.weight")?, "mtp.o_proj")?;
    }

    {
        let layer = &mut mtp.layers[1];
        layer.norm.set_weight(get("mtp.layers.1.norm.weight")?)?;
        let moe = match &mut layer.mixer {
            super::mtp::NemotronHMtpMixer::MoE(m) => m,
            _ => return Err(Error::from_reason("MTP layer 1 must be MoE")),
        };
        moe.gate.set_weight(
            &get("mtp.layers.1.mixer.gate.weight")?.astype(DType::Float32)?,
            "mtp.gate",
        )?;
        moe.e_score_correction_bias =
            get("mtp.layers.1.mixer.gate.e_score_correction_bias")?.astype(DType::Float32)?;
        moe.experts.set_experts(
            ExpertProj::Dense(get("mtp.layers.1.mixer.experts.up_proj.weight")?.clone()),
            ExpertProj::Dense(get("mtp.layers.1.mixer.experts.down_proj.weight")?.clone()),
        )?;
        moe.shared_experts.up_proj.set_weight(
            get("mtp.layers.1.mixer.shared_experts.up_proj.weight")?,
            "mtp.shared_up",
        )?;
        moe.shared_experts.down_proj.set_weight(
            get("mtp.layers.1.mixer.shared_experts.down_proj.weight")?,
            "mtp.shared_down",
        )?;
    }

    inner.mtp_weights_loaded = true;
    info!(
        "NemotronH MTP head loaded ({} layers, dense bf16)",
        mtp.layers.len()
    );
    Ok(())
}

/// Synchronous weight load. Returns the deterministic weight-byte total the
/// cache-limit coordinator needs.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn load_inner(model_path: &str) -> Result<(NemotronHInner, u64)> {
    load_inner_impl(model_path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn load_inner(model_path: &str) -> Result<(NemotronHInner, u64)> {
    load_inner_impl(model_path)
}

fn load_inner_impl(model_path: &str) -> Result<(NemotronHInner, u64)> {
    let path = Path::new(model_path);
    if !path.exists() {
        return Err(Error::from_reason(format!(
            "Model path does not exist: {}",
            model_path
        )));
    }

    let config_path = path.join("config.json");
    let config_data = fs::read_to_string(&config_path)
        .map_err(|e| Error::from_reason(format!("Failed to read config: {}", e)))?;
    let raw: Value = serde_json::from_str(&config_data)
        .map_err(|e| Error::from_reason(format!("Failed to parse config: {}", e)))?;
    let config = parse_config(&raw)?;

    info!(
        "NemotronH config: {} layers ({} mamba + {} moe + {} attention), hidden={}, experts={}x{}",
        config.num_hidden_layers,
        (0..config.num_hidden_layers as usize)
            .filter(|&i| config.is_mamba_layer(i))
            .count(),
        (0..config.num_hidden_layers as usize)
            .filter(|&i| config.is_moe_layer(i))
            .count(),
        (0..config.num_hidden_layers as usize)
            .filter(|&i| config.is_attention_layer(i))
            .count(),
        config.hidden_size,
        config.n_routed_experts,
        config.num_experts_per_tok,
    );

    let (top_level_mode, per_layer_quant) = load_quant_settings(path)?;
    reject_legacy_mxfp8_mamba(&per_layer_quant)?;
    if top_level_mode.is_some() || !per_layer_quant.is_empty() {
        info!(
            "NemotronH quantization: {} per-layer overrides",
            per_layer_quant.len()
        );
    }

    let mut raw_params = load_all_safetensors(path, false)?;
    prewarm_checkpoint_pages(path);

    let params = sanitize_weights(std::mem::take(&mut raw_params), &config)?;
    info!("NemotronH sanitized to {} tensors", params.len());

    // Configured pools allocate inside `new`. Reserve first so a concurrent
    // uncapped Nemotron load's adaptive sizer sees the bytes before Metal
    // alloc; the CAS path in `size_paged_pool_after_weight_load` does not
    // cover this branch.
    let configured_pool_guard = reserve_configured_paged_pool(&config)?;
    let mut inner = NemotronHInner::new(config.clone())?;
    inner.pool_cache_limit_guard = configured_pool_guard;
    inner.set_gen_defaults(parse_generation_defaults(path));
    // Quantized projections dispatch different matmul kernels for M=1 vs M>=2
    // rows, so the batched decode lane must run them per row to stay
    // bit-identical to the single-row decode — the mamba recurrence amplifies a
    // few ULP into token flips. Dense checkpoints keep the fused batched path.
    inner.row_exact_decode_projections = top_level_mode.is_some() || !per_layer_quant.is_empty();
    apply_weights(&mut inner, &params, top_level_mode, &per_layer_quant)?;

    let weight_refs: Vec<&MxArray> = params.values().collect();
    crate::array::memory::materialize_weights(&weight_refs)?;
    inner.size_paged_pool_after_weight_load()?;

    let tokenizer_path = path.join("tokenizer.json");
    if tokenizer_path.exists() {
        let tokenizer = Qwen3Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {}", e)))?;
        inner.set_tokenizer(Arc::new(tokenizer));
        info!("NemotronH tokenizer loaded");
    }

    let weight_bytes: u64 = params_weight_bytes(&params);

    Ok((inner, weight_bytes))
}

/// Load a pretrained NemotronH model onto a dedicated model thread running the
/// continuous-batching scheduler. Without the block-paged adapter the scheduler
/// routes every command to the barrier lane, i.e. a whole-turn loop.
pub async fn load_with_thread(model_path: &str) -> Result<NemotronHModel> {
    use super::model::NemotronHSchedulerState;
    let model_path = model_path.to_string();

    let (thread, (config, guards, mtp_active, paged_active, context_limits)) =
        spawn_loaded_model_thread(
            "Model thread exited during load",
            move || {
                let (mut inner, weight_bytes) = load_inner(&model_path)?;
                let pool_bytes = inner
                    .paged_adapter
                    .as_ref()
                    .map(
                        crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pool_allocated_bytes,
                    )
                    .transpose()
                    .map_err(Error::from_reason)?
                    .unwrap_or(0);
                let guards = register_loaded_weights_and_pool(
                    weight_bytes,
                    pool_bytes,
                    inner.pool_cache_limit_guard.take(),
                );
                let mtp_active = inner.has_mtp_weights();
                let paged_active = inner.paged_adapter.is_some();
                let context_limits =
                    super::model::NemotronHContextLimits::from_tuple(inner.paged_context_limits());
                let config = inner.config.clone();
                let scheduler = NemotronHSchedulerState::new(inner)?;
                Ok((
                    scheduler,
                    (config, guards, mtp_active, paged_active, context_limits),
                ))
            },
            |state, receiver| state.drive(receiver),
        )
        .await?;

    Ok(NemotronHModel {
        thread,
        config,
        mtp_active,
        paged_active,
        context_limits,
        _cache_limit_guard: guards.cache_limit,
        _pool_cache_limit_guard: guards.pool_cache_limit,
    })
}
