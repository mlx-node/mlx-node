use std::collections::HashMap;

use mlx_core::array::{DType, MxArray};
use mlx_core::moe::weights::{normalize_standard_moe_weights, split_moe_expert_suffix};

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
