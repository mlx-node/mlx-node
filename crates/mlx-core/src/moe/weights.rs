//! Shared standard MoE checkpoint weight normalization.
//!
//! Normalizes the three standard HuggingFace / Transformers / mlx-lm MoE
//! expert storage layouts into the unified stacked `switch_mlp` convention
//! expected by [`crate::moe::SwitchGLU`] and `quant_dispatch::build_qsl`:
//!
//! - **(a) Individual per-expert tensors**:
//!   `layers.{l}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.{suffix}` ->
//!   validates exact `0..num_experts` coverage, stacks along axis `0` (evaluating
//!   each stacked tensor immediately so the lazy graph stays bounded across
//!   large checkpoints such as 48x128 experts), and emits
//!   `layers.{l}.mlp.switch_mlp.{proj}.{suffix}`.
//! - **(b) Transformers v5 fused 3-D tensors**:
//!   `layers.{l}.mlp.experts.gate_up_proj` /
//!   `layers.{l}.mlp.experts.gate_up_proj.{suffix}` (or
//!   `layers.{l}.mlp.switch_mlp.gate_up_proj` /
//!   `layers.{l}.mlp.switch_mlp.gate_up_proj.{suffix}`) -> splits along axis
//!   `ndim - 2` into `layers.{l}.mlp.switch_mlp.{gate_proj,up_proj}.{suffix}`
//!   (treating bare suffixless keys as dense `.weight` tensors and cloning
//!   outer scales to both halves), and renames
//!   `layers.{l}.mlp.experts.down_proj` /
//!   `layers.{l}.mlp.experts.down_proj.{suffix}` ->
//!   `layers.{l}.mlp.switch_mlp.down_proj.{suffix}`.
//! - **(c) Already-stacked tensors**:
//!   `layers.{l}.mlp.switch_mlp.{gate_proj,up_proj,down_proj}.{suffix}` ->
//!   passed through unchanged.
//!
//! Deliberately family-neutral: contains no Qwen3.5 `+1` norm shift, GDN
//! conv1d transpose, MTP, or vision logic.

use std::collections::{BTreeMap, HashMap, HashSet};

use napi::bindgen_prelude::*;

use crate::array::MxArray;

/// Known MoE expert tensor suffixes, ordered longest-first.
const MOE_EXPERT_SUFFIXES: &[&str] = &[
    ".weight_global_scale",
    ".weight_scale_2",
    ".global_scale",
    ".scales",
    ".biases",
    ".scale",
    ".weight",
];

/// Split a MoE expert tensor key into `(stem_without_dot, dotted_suffix)` for
/// known weight / quantization sidecar suffixes:
/// `.scales`, `.biases`, `.scale`, `.global_scale`, `.weight_scale_2`,
/// `.weight_global_scale`, and `.weight`.
///
/// Returns `None` if `key` does not end with one of these suffixes.
/// When `Some((stem, suffix))` is returned, `format!("{stem}{suffix}") == key`.
pub fn split_moe_expert_suffix(key: &str) -> Option<(&str, &str)> {
    for &suffix in MOE_EXPERT_SUFFIXES {
        if let Some(stem) = key.strip_suffix(suffix) {
            return Some((stem, &key[stem.len()..]));
        }
    }
    None
}

fn is_outer_scale_suffix(suffix: &str) -> bool {
    matches!(
        suffix,
        ".scale" | ".global_scale" | ".weight_scale_2" | ".weight_global_scale"
    )
}

fn insert_unique(
    result: &mut HashMap<String, MxArray>,
    key: String,
    array: MxArray,
    family: &str,
) -> Result<()> {
    if result.contains_key(&key) {
        return Err(Error::from_reason(format!(
            "{family}: conflicting MoE expert layout produced duplicate tensor '{key}'"
        )));
    }
    result.insert(key, array);
    Ok(())
}

fn split_gate_up_into(
    result: &mut HashMap<String, MxArray>,
    prefix: &str,
    suffix: &str,
    original_key: &str,
    array: MxArray,
    family: &str,
) -> Result<()> {
    let gate_key = format!("{prefix}.mlp.switch_mlp.gate_proj{suffix}");
    let up_key = format!("{prefix}.mlp.switch_mlp.up_proj{suffix}");

    if is_outer_scale_suffix(suffix) {
        insert_unique(result, gate_key, array.clone(), family)?;
        insert_unique(result, up_key, array, family)?;
        return Ok(());
    }

    let shape = array.shape()?;
    if shape.len() < 2 {
        return Err(Error::from_reason(format!(
            "{family}: fused gate_up_proj tensor '{original_key}' must have rank >= 2, got shape {:?}",
            shape.as_ref()
        )));
    }
    let split_axis = shape.len() - 2;
    let dim = shape[split_axis];
    if dim <= 0 || dim % 2 != 0 {
        return Err(Error::from_reason(format!(
            "{family}: fused gate_up_proj tensor '{original_key}' has non-even split axis {split_axis} size {dim} (shape {:?})",
            shape.as_ref()
        )));
    }
    let mid = dim / 2;
    let gate = array.slice_axis(split_axis, 0, mid)?;
    let up = array.slice_axis(split_axis, mid, dim)?;
    insert_unique(result, gate_key, gate, family)?;
    insert_unique(result, up_key, up, family)?;
    Ok(())
}

/// Normalize standard MoE checkpoint weights into unified `switch_mlp` layout.
///
/// Accepts individual per-expert (`experts.{e}.{gate,up,down}_proj`), fused
/// Transformers v5 (`experts.gate_up_proj` / `switch_mlp.gate_up_proj` +
/// `experts.down_proj`), and already-stacked (`switch_mlp.{gate,up,down}_proj`)
/// layouts. Rejects incomplete, out-of-range, duplicate, or mixed-layout expert
/// sets loudly.
pub fn normalize_standard_moe_weights(
    params: HashMap<String, MxArray>,
    num_experts: usize,
    family: &str,
) -> Result<HashMap<String, MxArray>> {
    let mut result: HashMap<String, MxArray> = HashMap::with_capacity(params.len());
    let mut expert_weights: BTreeMap<String, Vec<(usize, MxArray)>> = BTreeMap::new();
    let mut layers_with_individual: HashSet<String> = HashSet::new();
    let mut layers_with_stacked_or_fused: HashSet<String> = HashSet::new();

    for (key, array) in params {
        if let Some((prefix, rest)) = key.split_once(".mlp.experts.") {
            let layer_key = format!("{prefix}.mlp");
            let (rest_stem, suffix) = match rest {
                "gate_up_proj" | "down_proj" => (rest, ".weight"),
                _ => {
                    let Some((_, suffix)) = split_moe_expert_suffix(&key) else {
                        return Err(Error::from_reason(format!(
                            "{family}: unrecognized MoE expert tensor suffix in '{key}'"
                        )));
                    };
                    (rest.strip_suffix(suffix).unwrap_or(rest), suffix)
                }
            };

            if rest_stem == "gate_up_proj" {
                layers_with_stacked_or_fused.insert(layer_key);
                split_gate_up_into(&mut result, prefix, suffix, &key, array, family)?;
                continue;
            }
            if rest_stem == "down_proj" {
                layers_with_stacked_or_fused.insert(layer_key);
                let target = format!("{prefix}.mlp.switch_mlp.down_proj{suffix}");
                insert_unique(&mut result, target, array, family)?;
                continue;
            }

            let Some((idx_str, proj)) = rest_stem.split_once('.') else {
                return Err(Error::from_reason(format!(
                    "{family}: malformed MoE expert weight key '{key}'"
                )));
            };
            let expert_idx: usize = idx_str.parse().map_err(|e| {
                Error::from_reason(format!(
                    "{family}: failed to parse expert index from '{key}': {e}"
                ))
            })?;
            if !matches!(proj, "gate_proj" | "up_proj" | "down_proj") {
                return Err(Error::from_reason(format!(
                    "{family}: unsupported MoE expert projection '{proj}' in '{key}'"
                )));
            }
            if num_experts == 0 {
                return Err(Error::from_reason(format!(
                    "{family}: cannot stack individual MoE expert '{key}' with num_experts=0"
                )));
            }
            if expert_idx >= num_experts {
                return Err(Error::from_reason(format!(
                    "{family}: expert index {expert_idx} out of range 0..{num_experts} in '{key}'"
                )));
            }
            layers_with_individual.insert(layer_key);
            let target = format!("{prefix}.mlp.switch_mlp.{proj}{suffix}");
            expert_weights
                .entry(target)
                .or_default()
                .push((expert_idx, array));
            continue;
        }

        if let Some((prefix, rest)) = key.split_once(".mlp.switch_mlp.") {
            let layer_key = format!("{prefix}.mlp");
            layers_with_stacked_or_fused.insert(layer_key);
            if rest == "gate_up_proj" {
                split_gate_up_into(&mut result, prefix, ".weight", &key, array, family)?;
                continue;
            }
            if rest.starts_with("gate_up_proj.") {
                let Some((_, suffix)) = split_moe_expert_suffix(&key) else {
                    return Err(Error::from_reason(format!(
                        "{family}: unrecognized suffix on fused '{key}'"
                    )));
                };
                if rest.strip_suffix(suffix) == Some("gate_up_proj") {
                    split_gate_up_into(&mut result, prefix, suffix, &key, array, family)?;
                    continue;
                }
            }
            insert_unique(&mut result, key, array, family)?;
            continue;
        }

        insert_unique(&mut result, key, array, family)?;
    }

    if let Some(mixed_layer) = layers_with_individual
        .intersection(&layers_with_stacked_or_fused)
        .min()
    {
        return Err(Error::from_reason(format!(
            "{family}: mixed MoE expert layouts in '{mixed_layer}' (cannot combine individual \
             'experts.{{e}}.*' tensors with fused/stacked 'switch_mlp.*' or \
             'experts.{{gate_up,down}}_proj' tensors)"
        )));
    }

    for (target_key, mut experts) in expert_weights {
        experts.sort_by_key(|(idx, _)| *idx);
        if experts.len() != num_experts {
            return Err(Error::from_reason(format!(
                "{family}: expected {num_experts} experts for '{target_key}', got {}",
                experts.len()
            )));
        }
        for (expected, &(actual, _)) in experts.iter().enumerate() {
            if actual != expected {
                return Err(Error::from_reason(format!(
                    "{family}: non-contiguous or duplicate expert indices for '{target_key}' \
                     (expected expert {expected}, found {actual})"
                )));
            }
        }
        let refs: Vec<&MxArray> = experts.iter().map(|(_, a)| a).collect();
        let stacked = MxArray::stack(refs, Some(0))?;
        MxArray::eval_arrays_with_context(
            &[&stacked],
            &format!("{family}: stack MoE expert tensor '{target_key}'"),
        )?;
        insert_unique(&mut result, target_key, stacked, family)?;
    }

    Ok(result)
}
