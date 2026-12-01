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
pub(crate) fn split_moe_expert_suffix(key: &str) -> Option<(&str, &str)> {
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
pub(crate) fn normalize_standard_moe_weights(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::DType;

    #[test]
    fn split_moe_expert_suffix_recognizes_all_known_suffixes() {
        for suffix in [
            ".scales",
            ".biases",
            ".scale",
            ".global_scale",
            ".weight_scale_2",
            ".weight_global_scale",
            ".weight",
        ] {
            let key = format!("layers.0.mlp.experts.0.gate_proj{suffix}");
            assert_eq!(
                split_moe_expert_suffix(&key),
                Some(("layers.0.mlp.experts.0.gate_proj", suffix))
            );
        }
        assert_eq!(split_moe_expert_suffix("layers.0.mlp.gate.bias"), None);
        assert_eq!(
            split_moe_expert_suffix("layers.0.mlp.experts.0.weight_foo"),
            None
        );
    }

    #[test]
    fn normalize_stacks_individual_hf_experts_with_sidecars() {
        let mut params = HashMap::new();
        let num_experts = 4usize;
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let v = (e + 1) as f32;
                params.insert(
                    format!("layers.0.mlp.experts.{e}.{proj}.weight"),
                    MxArray::from_float32(&[v, v + 0.5, v + 1.0, v + 1.5], &[2, 2]).unwrap(),
                );
                params.insert(
                    format!("layers.0.mlp.experts.{e}.{proj}.scales"),
                    MxArray::from_float32(&[v * 0.1, v * 0.2], &[2, 1]).unwrap(),
                );
            }
        }
        // Non-expert tensor passes through untouched.
        params.insert(
            "layers.0.mlp.gate.weight".to_string(),
            MxArray::ones(&[4, 2], Some(DType::Float32)).unwrap(),
        );

        let out = normalize_standard_moe_weights(params, num_experts, "qwen3_moe").unwrap();
        assert!(out.contains_key("layers.0.mlp.gate.weight"));
        assert!(!out.contains_key("layers.0.mlp.experts.0.gate_proj.weight"));

        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let w = out
                .get(&format!("layers.0.mlp.switch_mlp.{proj}.weight"))
                .expect("stacked weight");
            assert_eq!(w.shape().unwrap().as_ref(), &[4, 2, 2]);
            let vals = w.to_float32().unwrap();
            // Expert 0 row 0 = [1.0, 1.5], Expert 3 row 1 = [5.0, 5.5]
            assert_eq!(vals[0], 1.0);
            assert_eq!(vals[vals.len() - 1], 5.5);

            let s = out
                .get(&format!("layers.0.mlp.switch_mlp.{proj}.scales"))
                .expect("stacked scales");
            assert_eq!(s.shape().unwrap().as_ref(), &[4, 2, 1]);
        }
    }

    #[test]
    fn normalize_splits_transformers_v5_fused_3d_experts_and_clones_outer_scales() {
        let mut params = HashMap::new();
        // Shape [E=2, 2*I=4, H=2]: first 2 rows per expert = gate, last 2 = up.
        let gate_up_vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        params.insert(
            "layers.1.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::from_float32(&gate_up_vals, &[2, 4, 2]).unwrap(),
        );
        params.insert(
            "layers.1.mlp.experts.gate_up_proj.scales".to_string(),
            MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4, 1]).unwrap(),
        );
        // Outer scales clone identically to both gate_proj and up_proj.
        for outer_suffix in [
            ".scale",
            ".global_scale",
            ".weight_scale_2",
            ".weight_global_scale",
        ] {
            params.insert(
                format!("layers.1.mlp.experts.gate_up_proj{outer_suffix}"),
                MxArray::from_float32(&[0.25, 0.75], &[2]).unwrap(),
            );
        }
        params.insert(
            "layers.1.mlp.experts.down_proj.weight".to_string(),
            MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap(),
        );

        // Also verify `switch_mlp.gate_up_proj` variant on layer 2.
        params.insert(
            "layers.2.mlp.switch_mlp.gate_up_proj.weight".to_string(),
            MxArray::from_float32(&gate_up_vals, &[2, 4, 2]).unwrap(),
        );
        params.insert(
            "layers.2.mlp.switch_mlp.down_proj.weight".to_string(),
            MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap(),
        );

        let out = normalize_standard_moe_weights(params, 2, "qwen3_moe").unwrap();
        let gate = out["layers.1.mlp.switch_mlp.gate_proj.weight"]
            .to_float32()
            .unwrap();
        let up = out["layers.1.mlp.switch_mlp.up_proj.weight"]
            .to_float32()
            .unwrap();
        assert_eq!(
            out["layers.1.mlp.switch_mlp.gate_proj.weight"]
                .shape()
                .unwrap()
                .as_ref(),
            &[2, 2, 2]
        );
        assert_eq!(gate.as_ref(), &[0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]);
        assert_eq!(up.as_ref(), &[4.0, 5.0, 6.0, 7.0, 12.0, 13.0, 14.0, 15.0]);

        for outer_suffix in [
            ".scale",
            ".global_scale",
            ".weight_scale_2",
            ".weight_global_scale",
        ] {
            let g_s = out[&format!("layers.1.mlp.switch_mlp.gate_proj{outer_suffix}")]
                .to_float32()
                .unwrap();
            let u_s = out[&format!("layers.1.mlp.switch_mlp.up_proj{outer_suffix}")]
                .to_float32()
                .unwrap();
            assert_eq!(g_s.as_ref(), &[0.25, 0.75]);
            assert_eq!(u_s.as_ref(), &[0.25, 0.75]);
        }

        assert!(out.contains_key("layers.1.mlp.switch_mlp.down_proj.weight"));
        assert!(!out.contains_key("layers.1.mlp.experts.down_proj.weight"));
        assert!(out.contains_key("layers.2.mlp.switch_mlp.gate_proj.weight"));
        assert!(out.contains_key("layers.2.mlp.switch_mlp.up_proj.weight"));
        assert!(out.contains_key("layers.2.mlp.switch_mlp.down_proj.weight"));
    }

    #[test]
    fn normalize_passes_already_stacked_switch_mlp_unchanged() {
        let mut params = HashMap::new();
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            params.insert(
                format!("layers.0.mlp.switch_mlp.{proj}.weight"),
                MxArray::ones(&[4, 2, 2], Some(DType::Float32)).unwrap(),
            );
            params.insert(
                format!("layers.0.mlp.switch_mlp.{proj}.scales"),
                MxArray::ones(&[4, 2, 1], Some(DType::Float32)).unwrap(),
            );
        }
        let out = normalize_standard_moe_weights(params, 4, "qwen3_moe").unwrap();
        assert_eq!(out.len(), 6);
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            assert_eq!(
                out[&format!("layers.0.mlp.switch_mlp.{proj}.weight")]
                    .shape()
                    .unwrap()
                    .as_ref(),
                &[4, 2, 2]
            );
        }
    }

    #[test]
    fn normalize_rejects_missing_out_of_range_and_mixed_experts() {
        // 1. Missing expert (only 0, 1, 3 for num_experts=4)
        let mut missing = HashMap::new();
        for e in [0usize, 1, 3] {
            missing.insert(
                format!("layers.0.mlp.experts.{e}.gate_proj.weight"),
                MxArray::ones(&[2, 2], Some(DType::Float32)).unwrap(),
            );
        }
        let err = normalize_standard_moe_weights(missing, 4, "qwen3_moe")
            .err()
            .expect("missing expert must fail");
        assert!(err.to_string().contains("expected 4 experts"));

        // 2. Out-of-range expert index (4 >= 4)
        let mut oob = HashMap::new();
        for e in 0..=4usize {
            oob.insert(
                format!("layers.0.mlp.experts.{e}.gate_proj.weight"),
                MxArray::ones(&[2, 2], Some(DType::Float32)).unwrap(),
            );
        }
        let err = normalize_standard_moe_weights(oob, 4, "qwen3_moe")
            .err()
            .expect("out-of-range expert index must fail");
        assert!(err.to_string().contains("out of range"));

        // 3. Mixed layout (individual gate_proj + stacked up_proj in same layer)
        let mut mixed = HashMap::new();
        for e in 0..2usize {
            mixed.insert(
                format!("layers.0.mlp.experts.{e}.gate_proj.weight"),
                MxArray::ones(&[2, 2], Some(DType::Float32)).unwrap(),
            );
        }
        mixed.insert(
            "layers.0.mlp.switch_mlp.up_proj.weight".to_string(),
            MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap(),
        );
        let err = normalize_standard_moe_weights(mixed, 2, "qwen3_moe")
            .err()
            .expect("mixed layout must fail");
        assert!(err.to_string().contains("mixed MoE expert layouts"));

        // 4. Duplicate target key (fused gate_up_proj + stacked gate_proj)
        let mut dup = HashMap::new();
        dup.insert(
            "layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
        );
        dup.insert(
            "layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
            MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap(),
        );
        let err = normalize_standard_moe_weights(dup, 2, "qwen3_moe")
            .err()
            .expect("duplicate target key must fail");
        assert!(err.to_string().contains("duplicate tensor"));
    }

    #[test]
    fn normalize_accepts_suffixless_transformers_v5_fused_3d_experts() {
        let mut params = HashMap::new();
        let gate_up_vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let down_vals: Vec<f32> = (100..108).map(|i| i as f32).collect();

        // Bare Transformers v5 `experts.{gate_up_proj,down_proj}` on layer 0.
        params.insert(
            "layers.0.mlp.experts.gate_up_proj".to_string(),
            MxArray::from_float32(&gate_up_vals, &[2, 4, 2]).unwrap(),
        );
        params.insert(
            "layers.0.mlp.experts.down_proj".to_string(),
            MxArray::from_float32(&down_vals, &[2, 2, 2]).unwrap(),
        );
        // Bare `switch_mlp.gate_up_proj` on layer 1.
        params.insert(
            "layers.1.mlp.switch_mlp.gate_up_proj".to_string(),
            MxArray::from_float32(&gate_up_vals, &[2, 4, 2]).unwrap(),
        );
        params.insert(
            "layers.1.mlp.switch_mlp.down_proj.weight".to_string(),
            MxArray::from_float32(&down_vals, &[2, 2, 2]).unwrap(),
        );

        let out = normalize_standard_moe_weights(params, 2, "qwen3_moe").unwrap();
        assert!(!out.contains_key("layers.0.mlp.experts.gate_up_proj"));
        assert!(!out.contains_key("layers.0.mlp.experts.down_proj"));
        assert!(!out.contains_key("layers.1.mlp.switch_mlp.gate_up_proj"));

        for layer in [0usize, 1] {
            let gate = out[&format!("layers.{layer}.mlp.switch_mlp.gate_proj.weight")]
                .to_float32()
                .unwrap();
            let up = out[&format!("layers.{layer}.mlp.switch_mlp.up_proj.weight")]
                .to_float32()
                .unwrap();
            let down = out[&format!("layers.{layer}.mlp.switch_mlp.down_proj.weight")]
                .to_float32()
                .unwrap();
            assert_eq!(gate.as_ref(), &[0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]);
            assert_eq!(up.as_ref(), &[4.0, 5.0, 6.0, 7.0, 12.0, 13.0, 14.0, 15.0]);
            assert_eq!(down.as_ref(), down_vals.as_slice());
        }
    }

    #[test]
    fn normalize_rejects_suffixless_collisions_mixed_layouts_and_unknown_suffixes() {
        // 1. Bare `experts.gate_up_proj` colliding with `experts.gate_up_proj.weight`.
        let mut dup_gu = HashMap::new();
        dup_gu.insert(
            "layers.0.mlp.experts.gate_up_proj".to_string(),
            MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
        );
        dup_gu.insert(
            "layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
        );
        let err = normalize_standard_moe_weights(dup_gu, 2, "qwen3_moe")
            .err()
            .expect("bare + .weight gate_up_proj collision must fail");
        assert!(err.to_string().contains("duplicate tensor"));

        // 2. Bare `experts.down_proj` colliding with `experts.down_proj.weight`.
        let mut dup_down = HashMap::new();
        dup_down.insert(
            "layers.0.mlp.experts.down_proj".to_string(),
            MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap(),
        );
        dup_down.insert(
            "layers.0.mlp.experts.down_proj.weight".to_string(),
            MxArray::ones(&[2, 2, 2], Some(DType::Float32)).unwrap(),
        );
        let err = normalize_standard_moe_weights(dup_down, 2, "qwen3_moe")
            .err()
            .expect("bare + .weight down_proj collision must fail");
        assert!(err.to_string().contains("duplicate tensor"));

        // 3. Bare `switch_mlp.gate_up_proj` colliding with `switch_mlp.gate_up_proj.weight`.
        let mut dup_sw = HashMap::new();
        dup_sw.insert(
            "layers.0.mlp.switch_mlp.gate_up_proj".to_string(),
            MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
        );
        dup_sw.insert(
            "layers.0.mlp.switch_mlp.gate_up_proj.weight".to_string(),
            MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
        );
        let err = normalize_standard_moe_weights(dup_sw, 2, "qwen3_moe")
            .err()
            .expect("bare + .weight switch_mlp.gate_up_proj collision must fail");
        assert!(err.to_string().contains("duplicate tensor"));

        // 4. Bare `experts.gate_up_proj` mixed with individual `experts.{e}.down_proj.weight`.
        let mut mixed = HashMap::new();
        mixed.insert(
            "layers.0.mlp.experts.gate_up_proj".to_string(),
            MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
        );
        for e in 0..2usize {
            mixed.insert(
                format!("layers.0.mlp.experts.{e}.down_proj.weight"),
                MxArray::ones(&[2, 2], Some(DType::Float32)).unwrap(),
            );
        }
        let err = normalize_standard_moe_weights(mixed, 2, "qwen3_moe")
            .err()
            .expect("bare fused + individual experts mixed layout must fail");
        assert!(err.to_string().contains("mixed MoE expert layouts"));

        // 5. Unrecognized suffix on fused and bare individual expert must still fail.
        for bad_key in [
            "layers.0.mlp.experts.gate_up_proj.foo",
            "layers.0.mlp.experts.down_proj.foo",
            "layers.0.mlp.switch_mlp.gate_up_proj.foo",
            "layers.0.mlp.experts.0.gate_proj",
        ] {
            let mut bad = HashMap::new();
            bad.insert(
                bad_key.to_string(),
                MxArray::ones(&[2, 4, 2], Some(DType::Float32)).unwrap(),
            );
            assert!(
                normalize_standard_moe_weights(bad, 2, "qwen3_moe").is_err(),
                "invalid key '{bad_key}' must be rejected"
            );
        }
    }
}
