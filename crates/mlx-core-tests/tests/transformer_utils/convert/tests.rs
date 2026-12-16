use std::collections::{HashMap, HashSet};
use std::fs;
#[cfg(unix)]
use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::convert::recipe::{self, ConversionRecipe};
use mlx_core::convert::test_hooks::*;
use mlx_core::convert::{ConversionOptions, convert_model};
use mlx_core::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY;
use mlx_core::utils::gguf_kquant::KQuantFormat;
use mlx_core::utils::safetensors::load_safetensors_lazy;

#[test]
fn partial_download_invalidates_older_revision_hints() {
    let config = serde_json::json!({"_commit_hash": "old-hub", "reranker": {"sourceRevision": "old-source"}});
    let marker = serde_json::json!({"scope": "partial", "revision": "old-download"});
    assert_eq!(
        reranker_source_revision(&config, Some(&marker), Some("old-hub\netag\n")),
        None
    );
    assert_eq!(
        reranker_source_revision(&config, None, None),
        Some("old-source")
    );
}

#[test]
fn download_provenance_requires_a_complete_valid_marker() {
    let marker = serde_json::json!({
        "repo": "example/model", "revision": "pinned-revision",
        "files": ["config.json", "model.safetensors"], "completedAt": "2026-10-21T00:00:00Z"
    });
    assert_eq!(complete_download_revision(&marker), Some("pinned-revision"));
    let mut explicit = marker.clone();
    explicit["scope"] = serde_json::json!("full");
    assert_eq!(
        complete_download_revision(&explicit),
        Some("pinned-revision")
    );
    for invalid in [
        serde_json::json!({"scope": "partial"}),
        serde_json::json!({"scope": "unknown"}),
        serde_json::json!({"files": [1]}),
        serde_json::json!({"repo": null}),
        serde_json::json!({"assetsRevision": false}),
    ] {
        let mut changed = marker.clone();
        for (key, value) in invalid.as_object().unwrap() {
            changed[key] = value.clone();
        }
        assert_eq!(complete_download_revision(&changed), None);
    }
    assert_eq!(
        complete_download_revision(&serde_json::json!({"revision": "old"})),
        None
    );
}

#[cfg(unix)]
#[test]
fn component_replacement_materializes_hub_blob_links() {
    use std::os::unix::fs::symlink;
    let root = std::env::temp_dir().join(format!("mlx-component-{}", uuid::Uuid::new_v4()));
    let source = root.join("snapshot/speech_tokenizer");
    let destination = root.join("converted/speech_tokenizer");
    let blobs = root.join("blobs");
    fs::create_dir_all(&source).unwrap();
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(destination.parent().unwrap()).unwrap();
    for (name, bytes) in [("config.json", "{}"), ("model.safetensors", "codec bytes")] {
        fs::write(blobs.join(name), bytes).unwrap();
        symlink(Path::new("../../blobs").join(name), source.join(name)).unwrap();
    }
    validate_component_tree(&source).unwrap();
    replace_model_component(&source, &destination).unwrap();
    fs::remove_dir_all(root.join("snapshot")).unwrap();
    fs::remove_dir_all(blobs).unwrap();
    assert_eq!(
        fs::read_to_string(destination.join("config.json")).unwrap(),
        "{}"
    );
    assert_eq!(
        fs::read_to_string(destination.join("model.safetensors")).unwrap(),
        "codec bytes"
    );
    assert!(
        fs::symlink_metadata(destination.join("model.safetensors"))
            .unwrap()
            .is_file()
    );
    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn component_replacement_rejects_directory_links_without_changing_previous_tree() {
    use std::os::unix::fs::symlink;
    let root = std::env::temp_dir().join(format!("mlx-component-{}", uuid::Uuid::new_v4()));
    let source = root.join("source");
    let destination = root.join("destination");
    fs::create_dir_all(&source).unwrap();
    fs::create_dir_all(&destination).unwrap();
    fs::write(destination.join("model.safetensors"), "previous codec").unwrap();
    symlink(".", source.join("cycle")).unwrap();
    assert!(
        validate_model_component(&source)
            .unwrap_err()
            .reason
            .contains("not a regular")
    );
    assert!(replace_model_component(&source, &destination).is_err());
    assert_eq!(
        fs::read_to_string(destination.join("model.safetensors")).unwrap(),
        "previous codec"
    );
    assert_eq!(
        fs::read_dir(&root).unwrap().count(),
        2,
        "staging tree must be removed"
    );
    fs::remove_file(source.join("cycle")).unwrap();
    symlink("missing-blob", source.join("dangling")).unwrap();
    assert!(validate_component_tree(&source).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn component_replacement_removes_stale_layout_and_validates_shards() {
    let root = std::env::temp_dir().join(format!("mlx-component-{}", uuid::Uuid::new_v4()));
    let source = root.join("source");
    let destination = root.join("destination");
    fs::create_dir_all(&source).unwrap();
    fs::create_dir_all(&destination).unwrap();
    fs::write(source.join("config.json"), "{}").unwrap();
    fs::write(
        source.join("model.safetensors.index.json"),
        r#"{"weight_map":{"x":"part.safetensors"}}"#,
    )
    .unwrap();
    let error = validate_model_component(&source).expect_err("must reject missing shard");
    assert!(error.reason.contains("Missing or invalid component shard"));
    fs::write(source.join("part.safetensors"), "new shard").unwrap();
    fs::write(destination.join("model.safetensors"), "old single").unwrap();
    replace_model_component(&source, &destination).unwrap();
    assert!(!destination.join("model.safetensors").exists());
    assert_eq!(
        fs::read_to_string(destination.join("part.safetensors")).unwrap(),
        "new shard"
    );
    fs::remove_dir_all(root).unwrap();
}

/// Re-converting a symmetric GGUF import must not emit a config that still
/// claims the `.biases` are derived. The input boundary rebuilds them and
/// the writer stores them, so an output that kept the claim would describe
/// a checkpoint that does not exist and the loader would refuse it — a
/// plain `mlx convert` of an imported model producing an unloadable model.
#[test]
fn carried_over_config_drops_the_symmetric_zero_point() {
    let mut config = serde_json::json!({
        "model_type": "gemma4_unified",
        "quantization": {
            "bits": 4,
            "group_size": 32,
            "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
            "language_model.model.layers.0.mlp.down_proj": {
                "bits": 4, "group_size": 32, "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 8,
            },
            "language_model.model.embed_tokens": {
                "bits": 6, "group_size": 16, "mode": "q6k",
            },
        },
        "quantization_config": {
            "bits": 8, "group_size": 32, "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 128,
        },
    });
    strip_symmetric_zero_point(&mut config);

    assert_eq!(
        config["quantization"],
        serde_json::json!({
            "bits": 4,
            "group_size": 32,
            "mode": "affine",
            "language_model.model.layers.0.mlp.down_proj": {
                "bits": 4, "group_size": 32, "mode": "affine",
            },
            "language_model.model.embed_tokens": {
                "bits": 6, "group_size": 16, "mode": "q6k",
            },
        }),
        "the geometry must survive; only the derived-bias claim goes"
    );
    assert_eq!(
        config["quantization_config"],
        serde_json::json!({ "bits": 8, "group_size": 32, "mode": "affine" }),
        "the legacy alias is carried over too and must be stripped alike"
    );
    assert_eq!(config["model_type"], "gemma4_unified");

    // A config that never carried the field is returned untouched.
    let plain = serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
    });
    let mut untouched = plain.clone();
    strip_symmetric_zero_point(&mut untouched);
    assert_eq!(untouched, plain);
}

#[test]
fn imatrix_rejects_prequantized_body_before_mutating_packed_weight_or_norm() {
    let packed = MxArray::from_uint32(&[0x1234_5678, 0x9abc_def0], &[1, 2]).unwrap();
    let scales = MxArray::from_uint8(&[127], &[1, 1]).unwrap();
    let norm = MxArray::from_float32(&[1.25, 0.75], &[2])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let weights = HashMap::from([
        ("model.layers.0.mlp.gate_proj.weight".to_string(), packed),
        ("model.layers.0.mlp.gate_proj.scales".to_string(), scales),
        (
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            norm,
        ),
    ]);
    let packed_before = weights["model.layers.0.mlp.gate_proj.weight"]
        .to_uint32()
        .unwrap()
        .to_vec();
    let norm_before = weights["model.layers.0.post_attention_layernorm.weight"]
        .to_uint16_native()
        .unwrap();

    let err = reject_awq_for_prequantized_body(&weights)
        .expect_err("imatrix/AWQ must reject an already-packed body");
    let message = err.reason.to_string();
    assert!(message.contains("--imatrix-path"), "{message}");
    assert!(message.contains("before mutating"), "{message}");
    assert_eq!(
        weights["model.layers.0.mlp.gate_proj.weight"]
            .to_uint32()
            .unwrap()
            .to_vec(),
        packed_before,
        "packed bytes must remain bit-exact"
    );
    assert_eq!(
        weights["model.layers.0.post_attention_layernorm.weight"]
            .to_uint16_native()
            .unwrap(),
        norm_before,
        "AWQ-folded norm must remain bit-exact"
    );

    let dense_only = HashMap::from([(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        MxArray::from_float32(&[1.0, 2.0], &[1, 2]).unwrap(),
    )]);
    reject_awq_for_prequantized_body(&dense_only)
        .expect("fresh BF16/F32 + imatrix remains supported");
}

/// AWQ pre-scaling must fire on VLM-wrapped checkpoints whose sanitized
/// weights carry the `language_model.model.layers.*` prefix (e.g. the
/// qwen3_5_moe `qwen-agentworld` checkpoint), while the imatrix is always
/// keyed with the canonical `model.layers.*` names produced by
/// `gguf_name_to_hf`. A prefix mismatch silently turns AWQ into a no-op
/// (`modified == 0`).
#[test]
fn awq_prescaling_matches_vlm_prefixed_weights() {
    use mlx_core::utils::imatrix::ImatrixData;

    const K: i64 = 4; // input features (columns)
    const N: i64 = 2; // output features (rows)

    let ones = |shape: &[i64]| {
        let numel: usize = shape.iter().product::<i64>() as usize;
        MxArray::from_float32(&vec![1.0f32; numel], shape).expect("from_float32")
    };

    // Sanitized VLM-wrapped weights: GDN layer 0 + full-attention layer 1.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // Layer 0 — GatedDeltaNet (linear_attn) → exercises AWQ Group D.
    // in_proj_a/in_proj_b also read the shared input_layernorm output (see
    // gated_delta_net.rs forward), so Group D must compensate their columns
    // too — otherwise the norm-division distorts the GDN decay/beta gates.
    weights.insert(
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.0.linear_attn.in_proj_z.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.0.linear_attn.in_proj_a.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.0.linear_attn.in_proj_b.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.0.input_layernorm.weight".into(),
        ones(&[K]),
    );
    // Layer 1 — full attention → exercises AWQ Group C.
    weights.insert(
        "language_model.model.layers.1.self_attn.q_proj.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.1.self_attn.k_proj.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.1.self_attn.v_proj.weight".into(),
        ones(&[N, K]),
    );
    weights.insert(
        "language_model.model.layers.1.input_layernorm.weight".into(),
        ones(&[K]),
    );

    // imatrix keyed with canonical `model.layers.*` names (no
    // `language_model.`), exactly as gguf_name_to_hf emits them from a
    // `blk.N.*` imatrix GGUF.
    let importance: HashMap<String, Vec<f32>> = [
        (
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            vec![1.0, 2.0, 3.0, 4.0],
        ),
        (
            "model.layers.0.linear_attn.in_proj_z.weight",
            vec![4.0, 3.0, 2.0, 1.0],
        ),
        (
            "model.layers.1.self_attn.q_proj.weight",
            vec![1.0, 2.0, 3.0, 4.0],
        ),
        (
            "model.layers.1.self_attn.k_proj.weight",
            vec![2.0, 2.0, 2.0, 2.0],
        ),
        (
            "model.layers.1.self_attn.v_proj.weight",
            vec![4.0, 3.0, 2.0, 1.0],
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let imatrix = ImatrixData {
        importance,
        chunk_count: 1,
        chunk_size: 1,
    };

    let outcome = apply_awq_prescaling(&mut weights, &imatrix, 0.5, 2, None).expect("awq");

    // Group D (qkv + z + a + b + norm = 5) on layer 0, Group C (q + k + v +
    // norm = 4) on layer 1.
    assert_eq!(
        outcome.modified, 9,
        "AWQ must fire on VLM-prefixed weights and compensate in_proj_a/in_proj_b"
    );
}

/// Group A must fold the inverse MLP scale into the norm whose output the
/// MLP actually consumes. In gemma4's 4-norm sandwich layer that is
/// `pre_feedforward_layernorm`; `post_attention_layernorm` there normalizes
/// the attention output into the residual stream, so dividing it by the MLP
/// scales corrupts the attention branch while leaving gate/up columns
/// uncompensated. Two-norm families (qwen3_5, lfm2) have no
/// pre_feedforward_layernorm and must keep folding into
/// post_attention_layernorm.
#[test]
fn awq_group_a_targets_sandwich_ffn_norm() {
    use mlx_core::utils::imatrix::ImatrixData;

    const K: i64 = 4;
    const N: i64 = 2;

    let ones = |shape: &[i64]| {
        let numel: usize = shape.iter().product::<i64>() as usize;
        MxArray::from_float32(&vec![1.0f32; numel], shape).expect("from_float32")
    };
    let read = |w: &MxArray| w.to_float32().expect("to_float32");

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // Layer 0 — gemma4-style sandwich layer (has pre_feedforward_layernorm).
    for key in [
        "language_model.model.layers.0.mlp.gate_proj.weight",
        "language_model.model.layers.0.mlp.up_proj.weight",
    ] {
        weights.insert(key.into(), ones(&[N, K]));
    }
    weights.insert(
        "language_model.model.layers.0.post_attention_layernorm.weight".into(),
        ones(&[K]),
    );
    weights.insert(
        "language_model.model.layers.0.pre_feedforward_layernorm.weight".into(),
        ones(&[K]),
    );
    // Layer 1 — qwen-style two-norm layer (no pre_feedforward_layernorm).
    for key in [
        "language_model.model.layers.1.mlp.gate_proj.weight",
        "language_model.model.layers.1.mlp.up_proj.weight",
    ] {
        weights.insert(key.into(), ones(&[N, K]));
    }
    weights.insert(
        "language_model.model.layers.1.post_attention_layernorm.weight".into(),
        ones(&[K]),
    );

    // importance [1, 4, 9, 16] → scales = sqrt(imp)/sqrt(max*min) = [0.5, 1, 1.5, 2]
    let importance: HashMap<String, Vec<f32>> = [
        (
            "model.layers.0.mlp.gate_proj.weight",
            vec![1.0, 4.0, 9.0, 16.0],
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            vec![1.0, 4.0, 9.0, 16.0],
        ),
        (
            "model.layers.1.mlp.gate_proj.weight",
            vec![1.0, 4.0, 9.0, 16.0],
        ),
        (
            "model.layers.1.mlp.up_proj.weight",
            vec![1.0, 4.0, 9.0, 16.0],
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let imatrix = ImatrixData {
        importance,
        chunk_count: 1,
        chunk_size: 1,
    };

    let outcome = apply_awq_prescaling(&mut weights, &imatrix, 0.5, 2, None).expect("awq");
    assert_eq!(outcome.modified, 6, "gate + up + one norm per layer");

    let expected_scales = [0.5f32, 1.0, 1.5, 2.0];
    let expected_inv: Vec<f32> = expected_scales.iter().map(|s| 1.0 / s).collect();

    // Sandwich layer: inverse lands on pre_feedforward_layernorm; the
    // attention-output norm stays byte-identical.
    let pre_ffn = read(&weights["language_model.model.layers.0.pre_feedforward_layernorm.weight"]);
    let post_attn = read(&weights["language_model.model.layers.0.post_attention_layernorm.weight"]);
    for j in 0..K as usize {
        assert!(
            (pre_ffn[j] - expected_inv[j]).abs() < 1e-5,
            "layer 0 pre_feedforward_layernorm[{j}] = {} expected {}",
            pre_ffn[j],
            expected_inv[j]
        );
        assert!(
            (post_attn[j] - 1.0).abs() < 1e-6,
            "layer 0 post_attention_layernorm[{j}] must be untouched, got {}",
            post_attn[j]
        );
    }

    // Two-norm layer: unchanged behavior — inverse folds into
    // post_attention_layernorm.
    let qwen_norm = read(&weights["language_model.model.layers.1.post_attention_layernorm.weight"]);
    for j in 0..K as usize {
        assert!(
            (qwen_norm[j] - expected_inv[j]).abs() < 1e-5,
            "layer 1 post_attention_layernorm[{j}] = {} expected {}",
            qwen_norm[j],
            expected_inv[j]
        );
    }

    // Reparametrization invariant: gate columns × ffn-norm channels == 1.
    let gate = read(&weights["language_model.model.layers.0.mlp.gate_proj.weight"]);
    for j in 0..K as usize {
        let prod = gate[j] * pre_ffn[j];
        assert!(
            (prod - 1.0).abs() < 1e-5,
            "layer 0 gate[{j}] × pre_ffn_norm[{j}] = {prod}, fold must be balanced"
        );
    }
}

/// Deterministic LCG — both arms of an A/B run must see bit-identical
/// inputs, and pulling in a RNG crate for that is not worth it.
fn awq_lcg(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // 24 random bits → [-1.0, 1.0)
            ((s >> 40) as f32 / (1u32 << 23) as f32) - 1.0
        })
        .collect()
}

/// bf16 tensor of `shape` filled from `seed`. bf16 because the rounding it
/// applies is part of what must match between the two arms.
fn awq_bf16(seed: u64, shape: &[i64]) -> MxArray {
    let numel: usize = shape.iter().product::<i64>() as usize;
    MxArray::from_float32(&awq_lcg(seed, numel), shape)
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("astype bfloat16")
}

/// Strictly positive importance vector (AWQ clamps at 1e-8 and raises to
/// `ratio`, so a zero would flatten the group and hide ordering bugs).
fn awq_importance(seed: u64, n: usize) -> Vec<f32> {
    awq_lcg(seed, n)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect()
}

/// Exact byte image of a tensor, dtype-faithful.
///
/// Packed `Uint32` weights MUST go through `to_uint32`: routing them
/// through f32 loses every value above 2^24, which would let a real
/// divergence in the packed nibbles compare equal.
fn awq_tensor_bytes(array: &MxArray) -> Vec<u8> {
    array.eval();
    match array.dtype().expect("dtype") {
        DType::Uint32 => array
            .to_uint32()
            .expect("to_uint32")
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::Float16 | DType::BFloat16 => array
            .to_uint16_native()
            .expect("to_uint16_native")
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::Int32 => array
            .to_int32()
            .expect("to_int32")
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        // f32, u8 and i8 all round-trip through f32 without loss.
        _ => array
            .to_float32()
            .expect("to_float32")
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
    }
}

fn assert_weight_maps_bitwise_equal(
    left: &HashMap<String, MxArray>,
    right: &HashMap<String, MxArray>,
) {
    let mut left_keys: Vec<&String> = left.keys().collect();
    let mut right_keys: Vec<&String> = right.keys().collect();
    left_keys.sort();
    right_keys.sort();
    assert_eq!(left_keys, right_keys, "key sets must match");

    for key in left_keys {
        let (a, b) = (&left[key], &right[key]);
        assert_eq!(
            a.dtype().expect("dtype"),
            b.dtype().expect("dtype"),
            "dtype differs for {key}"
        );
        let a_shape = a.shape().expect("shape");
        let b_shape = b.shape().expect("shape");
        let a_dims: &[i64] = a_shape.as_ref();
        let b_dims: &[i64] = b_shape.as_ref();
        assert_eq!(a_dims, b_dims, "shape differs for {key}");
        assert_eq!(
            awq_tensor_bytes(a),
            awq_tensor_bytes(b),
            "bytes differ for {key}"
        );
    }
}

/// Two-layer synthetic checkpoint that exercises every AWQ group:
/// layer 0 is a GatedDeltaNet layer (Group D) and layer 1 is a
/// full-attention layer (Group C); both carry an MLP (Groups A and B).
/// Shapes are quantizable at group_size=64 and include tensors AWQ must
/// leave alone (`o_proj`, `embed_tokens`) so an over-broad change is
/// caught too.
fn awq_fixture() -> (
    HashMap<String, MxArray>,
    mlx_core::utils::imatrix::ImatrixData,
) {
    use mlx_core::utils::imatrix::ImatrixData;

    const K: i64 = 128; // input features
    const N: i64 = 64; // output features

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    let mut importance: HashMap<String, Vec<f32>> = HashMap::new();
    let mut seed = 1u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    // Layer 0 — GatedDeltaNet (Group D).
    for key in [
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
    ] {
        weights.insert(key.into(), awq_bf16(next_seed(), &[N, K]));
    }
    // Group D derives its scale from qkv + z only.
    for key in [
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
    ] {
        importance.insert(key.into(), awq_importance(next_seed(), K as usize));
    }
    weights.insert(
        "model.layers.0.linear_attn.out_proj.weight".into(),
        awq_bf16(next_seed(), &[K, N]),
    );

    // Layer 1 — full attention (Group C).
    for key in [
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.1.self_attn.v_proj.weight",
    ] {
        weights.insert(key.into(), awq_bf16(next_seed(), &[N, K]));
        importance.insert(key.into(), awq_importance(next_seed(), K as usize));
    }
    // o_proj reads attention output, not a norm — AWQ must not touch it,
    // and no importance entry is registered for it.
    weights.insert(
        "model.layers.1.self_attn.o_proj.weight".into(),
        awq_bf16(next_seed(), &[K, N]),
    );

    // Shared per-layer structure: MLP (Groups A + B) and both norms.
    for layer in 0..2 {
        weights.insert(
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            awq_bf16(next_seed(), &[N, K]),
        );
        weights.insert(
            format!("model.layers.{layer}.mlp.up_proj.weight"),
            awq_bf16(next_seed(), &[N, K]),
        );
        // down_proj is [out=K, in=N]; Group B's scale length is its INPUT
        // dim, which is also up_proj's output dim — that is the coupling
        // the two groups share through up_proj.
        weights.insert(
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            awq_bf16(next_seed(), &[K, N]),
        );
        importance.insert(
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            awq_importance(next_seed(), K as usize),
        );
        importance.insert(
            format!("model.layers.{layer}.mlp.up_proj.weight"),
            awq_importance(next_seed(), K as usize),
        );
        importance.insert(
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            awq_importance(next_seed(), N as usize),
        );
        weights.insert(
            format!("model.layers.{layer}.input_layernorm.weight"),
            awq_bf16(next_seed(), &[K]),
        );
        weights.insert(
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            awq_bf16(next_seed(), &[K]),
        );
    }

    // Never AWQ-scaled, never quantized at embed_quantizable=false.
    weights.insert(
        "model.embed_tokens.weight".into(),
        awq_bf16(next_seed(), &[256, K]),
    );

    (
        weights,
        ImatrixData {
            importance,
            chunk_count: 1,
            chunk_size: 1,
        },
    )
}

/// `apply_awq_prescaling` leaves its rewritten tensors lazy, so the
/// pre-scale multiply is executed inside `quantize_weights_inner` instead
/// of before it. Moving where MLX runs a graph must not move a bit: one arm
/// materializes the whole map first, the other
/// does not, and the packed weights, scales, biases and per-layer overrides
/// must agree exactly. This is a guard on MLX's evaluation order, not on
/// our own call sites — it holds today with or without the quantize loop's
/// `array.eval()`.
#[test]
fn awq_prescaling_survives_lazy_materialization() {
    let (mut eager, imatrix) = awq_fixture();
    let (mut lazy, _) = awq_fixture();
    let num_layers = infer_num_layers_from_weights(&eager);
    assert_eq!(num_layers, 2, "fixture must present two layers");

    // The affine class map both arms quantize under. It doubles as the
    // control for the class-map gate: affine tensors stay eligible, so the
    // counts below are the same ones this test asserted before the gate.
    let classes = affine_classes();
    let eager_outcome = apply_awq_prescaling(&mut eager, &imatrix, 0.5, num_layers, Some(&classes))
        .expect("eager AWQ");
    let lazy_outcome = apply_awq_prescaling(&mut lazy, &imatrix, 0.5, num_layers, Some(&classes))
        .expect("lazy AWQ");

    // Group A (gate+up+norm) ×2, Group B (down+up) ×2, Group C (q+k+v+norm),
    // Group D (qkv+z+a+b+norm) = 6 + 4 + 4 + 5 = 19.
    assert_eq!(
        eager_outcome.modified, 19,
        "fixture must exercise all four AWQ groups"
    );
    assert_eq!(
        eager_outcome.skipped_groups, 0,
        "an affine class map must not veto a group"
    );
    assert_eq!(
        lazy_outcome.modified, 19,
        "both arms rewrite the same tensors"
    );

    // The arm the quantizer must reproduce: everything resident up front.
    for w in eager.values() {
        w.eval();
    }

    let eager_overrides =
        quantize_weights_pub(&mut eager, 4, 64, "affine", false).expect("eager quantize");
    let lazy_overrides =
        quantize_weights_pub(&mut lazy, 4, 64, "affine", false).expect("lazy quantize");

    assert_eq!(
        eager_overrides, lazy_overrides,
        "per-layer quantization overrides must match"
    );
    assert!(
        eager
            .keys()
            .any(|k| k == "model.layers.1.self_attn.q_proj.scales"),
        "fixture must actually reach the quantizer"
    );
    assert!(
        eager
            .get("model.embed_tokens.weight")
            .map(|a| a.dtype().expect("dtype") == DType::BFloat16)
            .unwrap_or(false),
        "embed_tokens must stay dense bf16 at embed_quantizable=false"
    );
    assert_weight_maps_bitwise_equal(&eager, &lazy);
}
/// Ten dense FFN layers under the published Unsloth Qwen map: with
/// `final_eight_start == 2`, layers 0-1 land on NVFP4 and 2-9 on plain FP8,
/// which is the same low/high split the 27B ships at a size a unit test can
/// quantize. Weights sit at real FFN magnitude (±0.05) so every NVFP4 block
/// scale (`amax/6`) starts in the E4M3 subnormal band below 2^-6 — the band
/// an AWQ division collapses.
fn awq_nvfp4_fixture() -> (
    HashMap<String, MxArray>,
    mlx_core::utils::imatrix::ImatrixData,
) {
    use mlx_core::utils::imatrix::ImatrixData;

    const LAYERS: usize = 10;
    const K: i64 = 128; // FFN input features
    const N: i64 = 64; // FFN hidden features

    let ffn = |seed: u64, shape: &[i64]| {
        let numel: usize = shape.iter().product::<i64>() as usize;
        let data: Vec<f32> = awq_lcg(seed, numel).into_iter().map(|v| v * 0.05).collect();
        MxArray::from_float32(&data, shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bfloat16")
    };
    // Eight decades of column importance. AWQ raises it to `ratio` 0.5 and
    // normalizes by sqrt(max*min), so the least important columns come out
    // divided by ~100 — the same order a real imatrix produces.
    let importance = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|j| 10f32.powf(8.0 * j as f32 / (n - 1) as f32))
            .collect()
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    let mut scores: HashMap<String, Vec<f32>> = HashMap::new();
    let mut seed = 1u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    for layer in 0..LAYERS {
        for key in ["gate_proj", "up_proj"] {
            let key = format!("model.layers.{layer}.mlp.{key}.weight");
            weights.insert(key.clone(), ffn(next_seed(), &[N, K]));
            scores.insert(key, importance(K as usize));
        }
        let down = format!("model.layers.{layer}.mlp.down_proj.weight");
        weights.insert(down.clone(), ffn(next_seed(), &[K, N]));
        scores.insert(down, importance(N as usize));
        weights.insert(
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            awq_bf16(next_seed(), &[K]),
        );
    }

    (
        weights,
        ImatrixData {
            importance: scores,
            chunk_count: 1,
            chunk_size: 1,
        },
    )
}

/// Block scales that quantized to the E4M3 zero code. Every weight in such
/// a block dequantizes to zero. Only the FP4 modes store a `uint8` scale;
/// plain FP8's per-output-channel scale is BF16 and is not counted here.
fn fp4_zero_scale_count(weights: &HashMap<String, MxArray>) -> usize {
    weights
        .iter()
        .filter(|(key, array)| {
            key.ends_with(".scales") && array.dtype().expect("dtype") == DType::Uint8
        })
        .map(|(_, scales)| {
            scales.eval();
            scales
                .to_uint8()
                .expect("to_uint8")
                .iter()
                .filter(|byte| **byte == 0)
                .count()
        })
        .sum()
}

/// AWQ pre-scaling divides low-importance weight columns by up to two
/// orders of magnitude. NVFP4 keeps its per-16-element block scale in
/// E4M3, whose smallest normal value is 2^-6 and whose subnormal step is
/// 2^-9; real FFN block scales are already subnormal, so a division of that
/// size rounds them to the zero code and the whole block dequantizes to
/// zero. Nothing but the tensor-class map says a tensor is NVFP4-bound, so it
/// must be resolved BEFORE AWQ rewrites a weight.
#[test]
fn awq_leaves_nvfp4_block_scales_intact() {
    let (mut baseline, imatrix) = awq_nvfp4_fixture();
    let (mut scaled, _) = awq_nvfp4_fixture();
    let num_layers = infer_num_layers_from_weights(&baseline);

    let weight_keys: Vec<String> = baseline.keys().cloned().collect();
    let predicate =
        build_official_unsloth_recipe(&weight_keys, OfficialUnslothRecipeKind::QwenNvfp4);
    assert_eq!(
        predicate("model.layers.0.mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string()
        },
        "fixture must actually reach the NVFP4 class"
    );

    let classes = classes_from_predicate(predicate, 4, 16, "nvfp4");
    let outcome =
        apply_awq_prescaling(&mut scaled, &imatrix, 0.5, num_layers, Some(&classes)).expect("awq");
    assert_eq!(outcome.modified, 0, "no FFN tensor here may be AWQ-scaled");
    assert_eq!(
        outcome.skipped_groups,
        2 * num_layers,
        "Groups A and B are vetoed on every layer — NVFP4 below the final eight, plain FP8 \
         above it"
    );

    let predicate = classes.predicate.as_deref().expect("predicate");
    for map in [&mut baseline, &mut scaled] {
        quantize_weights_with_recipe_pub(map, 4, 16, "nvfp4", predicate, false).expect("quantize");
    }

    assert_eq!(
        fp4_zero_scale_count(&baseline),
        0,
        "data-free NVFP4 must not zero a single block scale — otherwise the fixture's \
         magnitudes prove nothing about the AWQ arm"
    );
    assert_eq!(
        fp4_zero_scale_count(&scaled),
        0,
        "AWQ pre-scaling annihilated NVFP4 blocks: their E4M3 scale fell under 2^-9 and \
         rounded to zero"
    );
}

/// Dense SwiGLU FFN at a magnitude that puts every NVFP4 block scale deep
/// in E4M3's subnormal band, where the smallest blocks round to the zero
/// code and are annihilated. `sandwich` gives the layer a gemma4-style
/// `pre_feedforward_layernorm` alongside its `post_attention_layernorm`.
fn nvfp4_lift_fixture(sandwich: bool) -> HashMap<String, MxArray> {
    const LAYERS: usize = 3;
    const HIDDEN: i64 = 128;
    const INTERMEDIATE: i64 = 64;

    let tensor = |seed: u64, shape: &[i64], scale: f32| {
        let numel: usize = shape.iter().product::<i64>() as usize;
        let data: Vec<f32> = awq_lcg(seed, numel)
            .into_iter()
            .map(|v| v * scale)
            .collect();
        MxArray::from_float32(&data, shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bfloat16")
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    let mut seed = 1u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };
    for layer in 0..LAYERS {
        for key in ["gate_proj", "up_proj"] {
            weights.insert(
                format!("model.layers.{layer}.mlp.{key}.weight"),
                tensor(next_seed(), &[INTERMEDIATE, HIDDEN], 0.002),
            );
        }
        weights.insert(
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            tensor(next_seed(), &[HIDDEN, INTERMEDIATE], 0.002),
        );
        weights.insert(
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            tensor(next_seed(), &[HIDDEN], 1.0),
        );
        if sandwich {
            weights.insert(
                format!("model.layers.{layer}.pre_feedforward_layernorm.weight"),
                tensor(next_seed(), &[HIDDEN], 1.0),
            );
        }
    }
    weights
}

/// A class map that sends every dense FFN projection to NVFP4 and leaves
/// everything else dense — the low-FFN half of the published Unsloth map,
/// without the layer-count arithmetic.
fn nvfp4_ffn_classes() -> ResolvedClasses {
    classes_from_predicate(
        Box::new(|key: &str| {
            // The official Unsloth map sends every FFN projection to NVFP4,
            // gemma4's `.experts.switch_glu.*` stack included.
            if (key.contains(".mlp.") || key.contains(".experts.")) && key.ends_with("_proj.weight")
            {
                QuantDecision::Custom {
                    bits: 4,
                    group_size: 16,
                    mode: "nvfp4".to_string(),
                }
            } else {
                QuantDecision::Skip
            }
        }),
        4,
        16,
        "nvfp4",
    )
}

/// One FFN block exactly as `qwen3_5`'s decoder layer runs it: the norm the
/// MLP reads, then `down(silu(gate(x)) * up(x))`.
fn ffn_forward(
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    norm_key: &str,
    x: &MxArray,
) -> MxArray {
    let mut norm = mlx_core::nn::RMSNorm::new(
        x.shape().unwrap().last().copied().unwrap() as u32,
        Some(1e-6),
    )
    .expect("rms norm");
    norm.set_weight(&weights[norm_key])
        .expect("set norm weight");
    let normed = norm.forward(x).expect("norm forward");
    let project = |key: &str, input: &MxArray| {
        input
            .matmul(&weights[key].transpose(Some(&[1, 0])).expect("transpose"))
            .expect("matmul")
    };
    let gate = project(&format!("{prefix}.mlp.gate_proj.weight"), &normed);
    let up = project(&format!("{prefix}.mlp.up_proj.weight"), &normed);
    let activated = mlx_core::nn::Activations::silu(&gate)
        .expect("silu")
        .mul(&up)
        .expect("mul");
    project(&format!("{prefix}.mlp.down_proj.weight"), &activated)
}

/// The gate for the whole lift: if the inverse lands on the wrong norm, or
/// down_proj's exponent is not exactly `gate - up`, the FFN's output moves.
/// Weight-space error cannot see any of that.
///
/// The assertion is bit-exactness, not a tolerance. A power of two only
/// shifts the exponent field, so every mantissa — and with it every
/// rounding decision in the norm, the matmuls and the silu — is untouched.
#[test]
fn nvfp4_lift_preserves_the_ffn_forward() {
    let before = nvfp4_lift_fixture(false);
    let mut after = nvfp4_lift_fixture(false);
    let classes = nvfp4_ffn_classes();
    let outcome = apply_nvfp4_pow2_lift(&mut after, &classes, 3).expect("lift");
    assert_eq!(outcome.lifted_layers, 3, "every layer must be lifted");
    assert_eq!(outcome.skipped_layers, 0);

    let x = MxArray::from_float32(&awq_lcg(9_001, 4 * 128), &[4, 128])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("astype");
    for layer in 0..3 {
        let prefix = format!("model.layers.{layer}");
        let norm_key = format!("{prefix}.post_attention_layernorm.weight");
        let expected = ffn_forward(&before, &prefix, &norm_key, &x);
        let actual = ffn_forward(&after, &prefix, &norm_key, &x);
        assert_bfloat16_bit_exact(&actual, &expected, &format!("layer {layer} FFN output"));
    }
}

/// A fold into the wrong norm is invisible to the forward test above unless
/// the layer actually has two norms to choose between. gemma4's sandwich
/// layer feeds the MLP from `pre_feedforward_layernorm`; its
/// `post_attention_layernorm` normalizes the attention output into the
/// residual and must come out untouched.
#[test]
fn nvfp4_lift_folds_into_the_norm_the_mlp_reads() {
    let before = nvfp4_lift_fixture(true);
    let mut after = nvfp4_lift_fixture(true);
    let classes = nvfp4_ffn_classes();
    apply_nvfp4_pow2_lift(&mut after, &classes, 3).expect("lift");

    let x = MxArray::from_float32(&awq_lcg(9_002, 4 * 128), &[4, 128])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("astype");
    for layer in 0..3 {
        let prefix = format!("model.layers.{layer}");
        let attention_norm = format!("{prefix}.post_attention_layernorm.weight");
        assert_eq!(
            awq_tensor_bytes(&after[&attention_norm]),
            awq_tensor_bytes(&before[&attention_norm]),
            "layer {layer}: the attention-side norm must be untouched"
        );
        let ffn_norm = format!("{prefix}.pre_feedforward_layernorm.weight");
        assert_ne!(
            awq_tensor_bytes(&after[&ffn_norm]),
            awq_tensor_bytes(&before[&ffn_norm]),
            "layer {layer}: the FFN norm must have absorbed the inverse"
        );
        let expected = ffn_forward(&before, &prefix, &ffn_norm, &x);
        let actual = ffn_forward(&after, &prefix, &ffn_norm, &x);
        assert_bfloat16_bit_exact(&actual, &expected, &format!("layer {layer} sandwich FFN"));
    }
}

/// Block scales that landed in E4M3's subnormal band — exponent field zero,
/// so the scale carries fewer than its three mantissa bits, and at the
/// bottom of the band rounds to the zero code and takes the block with it.
fn fp4_subnormal_scale_count(weights: &HashMap<String, MxArray>) -> usize {
    weights
        .iter()
        .filter(|(key, array)| {
            key.ends_with(".scales") && array.dtype().expect("dtype") == DType::Uint8
        })
        .map(|(_, scales)| {
            scales.eval();
            scales
                .to_uint8()
                .expect("to_uint8")
                .iter()
                .filter(|byte| **byte & 0x78 == 0)
                .count()
        })
        .sum()
}

/// Relative error of the dequantized NVFP4 tensors against their sources.
fn nvfp4_relative_error(
    sources: &HashMap<String, MxArray>,
    quantized: &HashMap<String, MxArray>,
) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (key, source) in sources.iter().filter(|(k, _)| k.contains(".mlp.")) {
        let prefix = key.strip_suffix(".weight").expect("weight key");
        let Some(scales) = quantized.get(&format!("{prefix}.scales")) else {
            continue;
        };
        let mode_c = std::ffi::CString::new("nvfp4").unwrap();
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                quantized[key].as_raw_ptr(),
                scales.as_raw_ptr(),
                std::ptr::null_mut(),
                16,
                4,
                0,
                mode_c.as_ptr(),
            )
        };
        assert!(!handle.is_null(), "mlx_dequantize failed for {key}");
        let restored = MxArray::from_handle(handle, "nvfp4_dequant").unwrap();
        let a: Vec<f32> = source
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let b: Vec<f32> = restored.to_float32().unwrap().to_vec();
        for (x, y) in a.iter().zip(b.iter()) {
            num += ((*y - *x) as f64).powi(2);
            den += (*x as f64).powi(2);
        }
    }
    (num / den).sqrt()
}

/// Why the lift exists. The reference is the SOURCE weights either side, so
/// the comparison is against the same tensors — the lift changes what is
/// stored, not what the layer computes.
#[test]
fn nvfp4_lift_clears_the_subnormal_block_scales() {
    let sources = nvfp4_lift_fixture(false);
    let mut baseline = nvfp4_lift_fixture(false);
    let mut lifted = nvfp4_lift_fixture(false);
    let classes = nvfp4_ffn_classes();
    apply_nvfp4_pow2_lift(&mut lifted, &classes, 3).expect("lift");

    // The lifted weights are the ones the layer now stores, so error has to
    // be measured against them, not against the unlifted sources.
    let lifted_sources: HashMap<String, MxArray> =
        lifted.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    for map in [&mut baseline, &mut lifted] {
        quantize_weights_with_recipe_pub(
            map,
            4,
            16,
            "nvfp4",
            classes.predicate.as_deref().expect("predicate"),
            false,
        )
        .expect("quantize");
    }

    assert!(
        fp4_zero_scale_count(&baseline) > 0,
        "fixture must start with annihilated blocks or it proves nothing"
    );
    assert_eq!(
        fp4_zero_scale_count(&lifted),
        0,
        "the lift must leave no block scale at the zero code"
    );
    assert!(
        fp4_subnormal_scale_count(&baseline) > 0,
        "fixture must start in the subnormal band"
    );
    assert_eq!(
        fp4_subnormal_scale_count(&lifted),
        0,
        "the lift must move every block scale into E4M3's normal band"
    );

    let before = nvfp4_relative_error(&sources, &baseline);
    let after = nvfp4_relative_error(&lifted_sources, &lifted);
    assert!(
        after < before,
        "the lift must lower the error, got {after:.6} against {before:.6}"
    );
}

/// Read back the power of two a tensor was multiplied by.
fn lift_exponent(before: &MxArray, after: &MxArray) -> i32 {
    let a: Vec<f32> = before
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let b: Vec<f32> = after
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let (x, y) = a
        .iter()
        .zip(b.iter())
        .find(|(x, _)| **x != 0.0)
        .expect("a non-zero element");
    let ratio = (y / x) as f64;
    let exponent = ratio.log2().round() as i32;
    assert!(
        (ratio - (exponent as f64).exp2()).abs() < 1e-9 * ratio,
        "the lift must be an exact power of two, got {ratio}"
    );
    exponent
}

/// silu is not homogeneous, so gate_proj's factor is pinned to the inverse
/// of the norm's; the elementwise product then passes an up-side factor
/// straight to down_proj's input. `gate == up + down` is therefore forced,
/// and a per-tensor greedy lift would violate it and change the output.
#[test]
fn nvfp4_lift_obeys_the_gate_equals_up_plus_down_constraint() {
    let before = nvfp4_lift_fixture(false);
    let mut after = nvfp4_lift_fixture(false);
    apply_nvfp4_pow2_lift(&mut after, &nvfp4_ffn_classes(), 3).expect("lift");

    for layer in 0..3 {
        let prefix = format!("model.layers.{layer}");
        let of = |name: &str| {
            let key = format!("{prefix}.{name}");
            lift_exponent(&before[&key], &after[&key])
        };
        let gate = of("mlp.gate_proj.weight");
        let up = of("mlp.up_proj.weight");
        let down = of("mlp.down_proj.weight");
        let norm = of("post_attention_layernorm.weight");
        assert_eq!(gate, up + down, "layer {layer}: gate must equal up + down");
        assert_eq!(
            norm, -gate,
            "layer {layer}: the norm absorbs gate's inverse"
        );
    }
}

/// The norm an expert FFN reads also drives the router's softmax and, on
/// `qwen3_5_moe`, the shared-expert gate's sigmoid. Neither is
/// scale-invariant, so the fold would rescale routing while weight-space
/// error improved. The pass skips those tensors — and COUNTS them, so the gap
/// is visible in the convert output instead of shipping invisibly. The dense
/// trio in the same fixture must still be lifted: a
/// gemma4 MoE layer carries both, and killing the whole convert over the
/// expert stack would take the dense lift with it.
/// The real `--q-mode nvfp4 --q-recipe qwen3_5` class map, not a hand-built
/// one: `build_qwen35_recipe` + `apply_nvfp4_upgrade` is what a user gets,
/// and it makes `down_proj` 5-bit affine while gate/up become NVFP4.
#[test]
fn nvfp4_lift_counts_a_partly_nvfp4_trio() {
    let predicate = apply_nvfp4_upgrade(build_qwen35_recipe(4, 16));
    let gate = predicate("model.layers.0.mlp.gate_proj.weight");
    let down = predicate("model.layers.0.mlp.down_proj.weight");
    assert!(
        matches!(&gate, QuantDecision::Custom { mode, .. } if mode == "nvfp4"),
        "gate_proj must resolve to nvfp4 under the real recipe, got {gate:?}"
    );
    assert!(
        matches!(&down, QuantDecision::Custom { bits: 5, mode, .. } if mode == "affine"),
        "down_proj must stay 5-bit affine — that is what makes the trio partial, got {down:?}"
    );

    let classes = classes_from_predicate(predicate, 4, 16, "nvfp4");
    let before = nvfp4_lift_fixture(false);
    let mut weights = nvfp4_lift_fixture(false);
    let outcome = apply_nvfp4_pow2_lift(&mut weights, &classes, 3).expect("lift must not fail");

    assert_eq!(
        outcome.partial_nvfp4_layers, 3,
        "every layer's trio is partly NVFP4 and must be counted, not passed over in silence"
    );
    assert_eq!(
        outcome.lifted_layers, 0,
        "a partial trio has no solution to apply"
    );
    assert_eq!(
        outcome.skipped_layers, 0,
        "skipped_layers counts layers the solver rejected, not ones it never reached"
    );
    for key in [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
    ] {
        assert_eq!(
            awq_tensor_bytes(&weights[key]),
            awq_tensor_bytes(&before[key]),
            "{key} must come out byte-identical"
        );
    }
}

/// Anti-vacuity for the counter above: an all-NVFP4 trio must still lift and
/// must NOT land in `partial_nvfp4_layers`.
#[test]
fn nvfp4_lift_does_not_count_a_whole_trio_as_partial() {
    let mut weights = nvfp4_lift_fixture(false);
    let outcome =
        apply_nvfp4_pow2_lift(&mut weights, &nvfp4_ffn_classes(), 3).expect("lift must not fail");
    assert_eq!(outcome.lifted_layers, 3);
    assert_eq!(
        outcome.partial_nvfp4_layers, 0,
        "a complete NVFP4 trio is not partial"
    );
}

#[test]
fn nvfp4_lift_skips_and_counts_moe_expert_ffns() {
    for expert_key in [
        "model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.0.experts.switch_glu.gate_proj.weight",
    ] {
        let before = nvfp4_lift_fixture(false);
        let mut weights = nvfp4_lift_fixture(false);
        let expert = MxArray::from_float32(&awq_lcg(77, 64 * 128), &[64, 128])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        weights.insert(expert_key.to_string(), expert.clone());
        let outcome = apply_nvfp4_pow2_lift(&mut weights, &nvfp4_ffn_classes(), 3)
            .expect("an NVFP4 expert FFN must be skipped, not refused");
        assert_eq!(
            outcome.skipped_expert_tensors, 1,
            "{expert_key} must be counted, not silently passed over"
        );
        assert_eq!(
            outcome.lifted_layers, 3,
            "{expert_key}: the dense FFN trios must still be lifted — a gemma4 MoE layer's \
             dense mlp reads a norm nothing else touches"
        );
        assert_eq!(
            awq_tensor_bytes(&weights[expert_key]),
            awq_tensor_bytes(&expert),
            "{expert_key} must come out byte-identical"
        );
        let dense = "model.layers.0.mlp.gate_proj.weight";
        assert_ne!(
            awq_tensor_bytes(&weights[dense]),
            awq_tensor_bytes(&before[dense]),
            "the dense FFN must not be collateral damage of the expert skip"
        );
    }
}

/// A lift refusal must be a counted skip, never a convert failure.
/// An already-packed body is the
/// one a recipe predicate still calls `nvfp4` — `resolve_quant_entry` reads
/// the class map, never the dtype — so re-feeding a shipped NVFP4 checkpoint
/// through `--quantize --q-mode nvfp4` lands here.
#[test]
fn nvfp4_lift_skips_an_already_packed_body() {
    let mut weights = nvfp4_lift_fixture(false);
    // What the quantizer leaves behind: a packed Uint32 body in the same key.
    for key in [
        "model.layers.1.mlp.gate_proj.weight",
        "model.layers.1.mlp.up_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ] {
        let packed = weights[key]
            .astype(DType::Float32)
            .unwrap()
            .astype(DType::Uint32)
            .unwrap();
        weights.insert(key.to_string(), packed);
    }
    let outcome = apply_nvfp4_pow2_lift(&mut weights, &nvfp4_ffn_classes(), 3)
        .expect("a packed body must be skipped, not refused");
    assert_eq!(outcome.lifted_layers, 2, "the two float layers must lift");
    assert_eq!(
        outcome.skipped_layers, 1,
        "the packed layer must be counted as skipped"
    );
    assert_eq!(
        weights["model.layers.1.mlp.gate_proj.weight"]
            .dtype()
            .unwrap(),
        DType::Uint32,
        "a skipped layer must not be touched — `mul_scalar` would promote it to F32"
    );
}

/// `--dtype float16 --q-mode nvfp4` is the lift refusal a user reaches without
/// asking for anything, so it must be a counted skip.
/// A folded norm below float16's smallest normal
/// loses mantissa bits, so the fold stops being exact and the layer's
/// output would move — that layer must come out untouched, counted, and
/// with the rest of the model still lifted.
///
/// The same norm VALUES in bfloat16 must lift, which is what makes this a
/// test of the dtype guard rather than of an arbitrary magnitude: 2^-12
/// only underflows once it is divided by the lift this fixture solves.
#[test]
fn nvfp4_lift_skips_a_float16_norm_that_would_fold_subnormal() {
    let tiny_norm = |dtype: DType| {
        let mut values = vec![1.0f32; 128];
        // Divided by the lift this fixture solves, 2^-12 lands below
        // float16's smallest normal (2^-14) and above bfloat16's.
        values[7] = (-12f32).exp2();
        MxArray::from_float32(&values, &[128])
            .unwrap()
            .astype(dtype)
            .unwrap()
    };
    let norm_key = "model.layers.1.post_attention_layernorm.weight";
    let ffn_key = "model.layers.1.mlp.gate_proj.weight";

    let mut float16 = nvfp4_lift_fixture(false);
    float16.insert(norm_key.to_string(), tiny_norm(DType::Float16));
    let before = awq_tensor_bytes(&float16[ffn_key]);
    let outcome = apply_nvfp4_pow2_lift(&mut float16, &nvfp4_ffn_classes(), 3)
        .expect("a float16 norm that would fold subnormal must be skipped, not refused");
    assert_eq!(
        outcome.lifted_layers, 2,
        "the other two layers must still be lifted"
    );
    assert_eq!(
        outcome.skipped_layers, 1,
        "the float16 layer must be counted as skipped"
    );
    assert_eq!(
        awq_tensor_bytes(&float16[ffn_key]),
        before,
        "a skipped layer's FFN must come out byte-identical"
    );
    assert_eq!(
        awq_tensor_bytes(&float16[norm_key]),
        awq_tensor_bytes(&tiny_norm(DType::Float16)),
        "a skipped layer's norm must not be divided by anything"
    );

    // Anti-vacuity: the guard is about float16's normal range, not about
    // this norm being unusual. bfloat16 has the same exponent range as f32.
    let mut bfloat16 = nvfp4_lift_fixture(false);
    bfloat16.insert(norm_key.to_string(), tiny_norm(DType::BFloat16));
    let outcome =
        apply_nvfp4_pow2_lift(&mut bfloat16, &nvfp4_ffn_classes(), 3).expect("bfloat16 lift");
    assert_eq!(
        outcome.lifted_layers, 3,
        "the same norm values in bfloat16 must lift — otherwise the float16 case above \
         proves nothing about the dtype"
    );
    assert_ne!(
        awq_tensor_bytes(&bfloat16[norm_key]),
        awq_tensor_bytes(&tiny_norm(DType::BFloat16)),
        "the bfloat16 norm must actually absorb the inverse"
    );
}

/// The lift's OWN seam, driven through `convert_model` end to end.
///
/// Every other lift test calls `apply_nvfp4_pow2_lift` directly, so the one
/// line in `convert_model_inner` that decides whether the pass runs at all
/// is not covered by any of them: re-gating that block, or deleting it,
/// would ship a converter that silently emits unlifted NVFP4 with the whole
/// suite green.
///
/// The norm is the witness. Norms are never quantized, so the only thing
/// that can touch one between input and output is the fold, and the fold is
/// an exact division by a power of two. A layer the fixed map sends to
/// NVFP4 must come out divided; a final-eight layer, which the same map
/// sends to plain E4M3 FP8, must come out at exactly 1.0 — which is what
/// separates "the lift ran" from "something rescaled the model".
#[tokio::test]
async fn convert_model_lifts_nvfp4_ffn_layers() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_lifts_nvfp4_ffn_layers",
    ) {
        return;
    }
    const LAYERS: usize = 12;
    const HIDDEN: i64 = 128;
    const INTERMEDIATE: i64 = 64;
    // `build_official_unsloth_recipe` keeps the last eight FFNs at the high
    // format, so only layers below this cut are NVFP4 and liftable.
    const FINAL_EIGHT_START: usize = LAYERS - 8;

    let base = std::env::temp_dir().join(format!(
        "nvfp4_lift_convert_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");

    // A verified Qwen3.5 hybrid is the checkpoint shape the fixed NVFP4
    // class map is gated on: config family, --model-type, and the
    // full-attention + GatedDeltaNet tensor inventory must all agree.
    let config = serde_json::json!({
        "model_type": "qwen3_5",
        "num_hidden_layers": LAYERS,
        "tie_word_embeddings": false,
    });
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .expect("write config.json");

    let mut seed = 1u64;
    let mut ffn = |shape: &[i64]| {
        seed += 1;
        let numel: usize = shape.iter().product::<i64>() as usize;
        // Real FFN magnitudes: this is what puts every block scale into
        // E4M3's subnormal band and makes the lift non-trivial.
        let data: Vec<f32> = awq_lcg(seed, numel)
            .into_iter()
            .map(|v| v * 0.002)
            .collect();
        MxArray::from_float32(&data, shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bfloat16")
    };
    let ones = || {
        MxArray::from_float32(&[1.0f32; HIDDEN as usize], &[HIDDEN])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bfloat16")
    };

    let mut src: HashMap<String, MxArray> = HashMap::new();
    for layer in 0..LAYERS {
        for proj in ["gate_proj", "up_proj"] {
            src.insert(
                format!("model.layers.{layer}.mlp.{proj}.weight"),
                ffn(&[INTERMEDIATE, HIDDEN]),
            );
        }
        src.insert(
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            ffn(&[HIDDEN, INTERMEDIATE]),
        );
        // Exactly 1.0 everywhere: the sanitizer's "already MLX format"
        // probe reads an input_layernorm and skips its +1.0 shift, so the
        // fold is the only thing left that can move a norm.
        src.insert(
            format!("model.layers.{layer}.input_layernorm.weight"),
            ones(),
        );
        src.insert(
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            ones(),
        );
    }
    // The hybrid witness: full attention plus the three GatedDeltaNet
    // projections `has_qwen35_hybrid_weight_shape` requires.
    for key in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.out_proj.weight",
    ] {
        src.insert(key.to_string(), ffn(&[HIDDEN, HIDDEN]));
    }
    mlx_core::utils::safetensors::save_safetensors(input.join("model.safetensors"), &mut src, None)
        .expect("write synthetic model.safetensors");

    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("qwen3_5".to_string()),
        quantize: Some(true),
        quant_bits: Some(4),
        quant_group_size: Some(16),
        quant_mode: Some("nvfp4".to_string()),
        quant_recipe: Some("unsloth".to_string()),
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("synthetic NVFP4 conversion must succeed");

    let out_norm = |layer: usize| -> Vec<f32> {
        let key = format!("language_model.model.layers.{layer}.post_attention_layernorm.weight");
        let index_path = output.join("model.safetensors.index.json");
        let shard = if index_path.exists() {
            let index: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&index_path).expect("index.json readable"),
            )
            .expect("index.json valid");
            let name = index["weight_map"][&key]
                .as_str()
                .unwrap_or_else(|| panic!("{key} must appear in the weight map"))
                .to_string();
            output.join(name)
        } else {
            output.join("model.safetensors")
        };
        let tensors = load_safetensors_lazy(&shard).expect("output shard must load");
        let array = tensors
            .get(&key)
            .unwrap_or_else(|| panic!("{key} must survive the conversion"));
        let f32_array = array.astype(DType::Float32).expect("astype f32");
        f32_array.eval();
        f32_array.to_float32().expect("to_float32").to_vec()
    };

    let lifted = out_norm(0);
    let folded = lifted[0];
    assert!(
        folded < 1.0 && folded > 0.0,
        "layer 0's norm must absorb the inverse of a positive lift, got {folded} — the lift \
         did not run on the production path"
    );
    assert_eq!(
        folded.log2(),
        folded.log2().round(),
        "the fold must be an exact power of two, got {folded}"
    );
    assert!(
        lifted.iter().all(|value| *value == folded),
        "a uniform norm must stay uniform: one scalar divides the whole vector"
    );

    // Anti-vacuity, both directions: the final-eight FFNs are plain E4M3
    // FP8 in this map, not NVFP4, so their norms must be untouched. A
    // blanket rescale — or a lift that ignored the class map — fails here.
    assert!(
        out_norm(LAYERS - 1).iter().all(|value| *value == 1.0),
        "a final-eight layer is FP8, not NVFP4: its norm must come out at exactly 1.0"
    );
    assert!(
        out_norm(FINAL_EIGHT_START - 1)
            .iter()
            .all(|value| *value == folded),
        "every NVFP4 layer in this fixture has the same weight distribution and must take \
         the same lift"
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// The lift is an equality on `nvfp4`, not a test for "some 4-bit float
/// format", because it can do nothing for MXFP4 and must not churn its
/// bytes. The second half proves the no-op is a property of E8M0 rather
/// than an assertion: E8M0 has no subnormal band, so rescaling a tensor by
/// a power of two shifts every stored exponent by exactly that much and
/// leaves every packed code alone.
#[test]
fn nvfp4_lift_leaves_mxfp4_alone() {
    let before = nvfp4_lift_fixture(false);
    let mut after = nvfp4_lift_fixture(false);
    let mxfp4_classes = classes_from_predicate(
        Box::new(|key: &str| {
            if key.contains(".mlp.") && key.ends_with("_proj.weight") {
                QuantDecision::Custom {
                    bits: 4,
                    group_size: 32,
                    mode: "mxfp4".to_string(),
                }
            } else {
                QuantDecision::Skip
            }
        }),
        4,
        32,
        "mxfp4",
    );
    let outcome = apply_nvfp4_pow2_lift(&mut after, &mxfp4_classes, 3).expect("lift");
    assert_eq!(outcome.lifted_layers, 0, "MXFP4 must not be lifted");
    for (key, tensor) in &before {
        assert_eq!(
            awq_tensor_bytes(&after[key]),
            awq_tensor_bytes(tensor),
            "{key} must be byte-identical"
        );
    }

    let w = before["model.layers.0.mlp.gate_proj.weight"].clone();
    let shifted = w.mul_scalar(128.0).unwrap();
    let (packed, scales, _) = quantize_reference(&w, 32, 4, "mxfp4");
    let (packed_shifted, scales_shifted, _) = quantize_reference(&shifted, 32, 4, "mxfp4");
    assert_uint32_bit_exact(&packed_shifted, &packed, "mxfp4 codes under a 2^7 rescale");
    let plain = scales.to_uint8().unwrap();
    let moved = scales_shifted.to_uint8().unwrap();
    for (i, (a, b)) in plain.iter().zip(moved.iter()).enumerate() {
        assert_eq!(
            *b as i32 - *a as i32,
            7,
            "scale byte {i} must move by exactly the 7 octaves of the rescale"
        );
    }
}

/// The window is the whole reason the lift needs no tuning: inside it every
/// block scale is normal and the E4M3 mantissa is fully used, so quality is
/// flat; outside it blocks are annihilated below and saturate above.
#[test]
fn lift_window_brackets_the_e4m3_normal_band() {
    // amax = 6 * 2^-20 puts the scale 14 octaves below the normal minimum.
    let window = LiftWindow::from_block_extremes(6.0 * (-20f64).exp2(), 6.0 * (-20f64).exp2())
        .expect("a single-valued tensor always has a window");
    assert_eq!(
        window.lo, 14,
        "2^-20 * 2^14 == 2^-6, E4M3's smallest normal"
    );
    assert_eq!(window.hi, 28, "2^-20 * 2^28 == 256, still under 448");
    assert!(window.contains(window.middle()));

    // A dynamic range wider than E4M3's normal band has no window at all.
    assert_eq!(
        LiftWindow::from_block_extremes(6.0 * (-40f64).exp2(), 6.0 * (-20f64).exp2()),
        None
    );
    assert_eq!(LiftWindow::from_block_extremes(0.0, 0.0), None);
}

/// Two degrees of freedom for three tensors: the solver has to place all
/// three inside their own windows while `gate == up + down` holds, and say
/// so when it cannot.
#[test]
fn solve_ffn_lift_places_every_tensor_inside_its_window() {
    let wide = LiftWindow { lo: 0, hi: 20 };
    let lift = solve_ffn_lift(wide, wide, wide).expect("wide windows are satisfiable");
    assert_eq!(lift.gate, lift.up + lift.down);
    for (window, k) in [(wide, lift.gate), (wide, lift.up), (wide, lift.down)] {
        assert!(window.contains(k), "{k} outside {window:?}");
    }

    // gate's window forces a small sum, so up and down cannot both sit at
    // their own centres.
    let narrow_gate = LiftWindow { lo: 4, hi: 5 };
    let lift = solve_ffn_lift(narrow_gate, wide, wide).expect("still satisfiable");
    assert!(narrow_gate.contains(lift.gate));
    assert_eq!(lift.gate, lift.up + lift.down);

    // up and down cannot reach gate's window between them.
    assert_eq!(
        solve_ffn_lift(
            LiftWindow { lo: 30, hi: 40 },
            LiftWindow { lo: 0, hi: 2 },
            LiftWindow { lo: 0, hi: 2 }
        ),
        None
    );
}

/// Class map for a plain affine quantize: no float-scaled format anywhere,
/// so every AWQ group stays eligible.
fn affine_classes() -> ResolvedClasses {
    ResolvedClasses {
        predicate: None,
        bits: 4,
        group_size: 64,
        mode: "affine".to_string(),
        embed_quantizable: false,
        uniform_default: false,
    }
}

fn classes_from_predicate(
    predicate: Box<dyn Fn(&str) -> QuantDecision + Send + Sync>,
    bits: i32,
    group_size: i32,
    mode: &str,
) -> ResolvedClasses {
    ResolvedClasses {
        predicate: Some(predicate),
        bits,
        group_size,
        mode: mode.to_string(),
        embed_quantizable: false,
        uniform_default: false,
    }
}

/// Each AWQ group folds one inverse scale into an absorber its members
/// share — Group A's FFN norm, Group B's up_proj rows. Scaling one member
/// and skipping a sibling would leave the sibling's inputs divided by `s`
/// with uncompensated weights, so the gate has to be per group. A
/// deliberately illegal mixed trio (affine gate_proj, NVFP4 up_proj) must
/// therefore leave the whole layer untouched, norm included.
#[test]
fn awq_group_gate_is_all_or_none() {
    let (before, imatrix) = awq_fixture();
    let (mut weights, _) = awq_fixture();
    let num_layers = infer_num_layers_from_weights(&weights);

    let classes = classes_from_predicate(
        Box::new(|key: &str| {
            if key.ends_with("up_proj.weight") {
                QuantDecision::Custom {
                    bits: 4,
                    group_size: 16,
                    mode: "nvfp4".to_string(),
                }
            } else if should_quantize(key, false) {
                QuantDecision::Custom {
                    bits: 4,
                    group_size: 64,
                    mode: "affine".to_string(),
                }
            } else {
                QuantDecision::Skip
            }
        }),
        4,
        64,
        "affine",
    );

    let outcome =
        apply_awq_prescaling(&mut weights, &imatrix, 0.5, num_layers, Some(&classes)).expect("awq");

    // Groups A and B both contain up_proj; C and D do not and still fire.
    assert_eq!(
        outcome.skipped_groups,
        2 * num_layers,
        "every group containing the NVFP4 up_proj must be skipped"
    );
    for layer in 0..num_layers {
        for suffix in [
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "post_attention_layernorm.weight",
        ] {
            let key = format!("model.layers.{layer}.{suffix}");
            assert_eq!(
                awq_tensor_bytes(&before[&key]),
                awq_tensor_bytes(&weights[&key]),
                "{key} must be byte-identical when its group is skipped"
            );
        }
    }
}

/// A class map that vetoed every group must fail the convert, not warn:
/// proceeding would ship a checkpoint the user believes was calibrated.
/// An imatrix that merely matched nothing is a different fault and stays a
/// warning.
#[test]
fn awq_refuses_only_when_the_class_map_vetoed_everything() {
    assert!(
        awq_no_op_refusal(&AwqPrescaleOutcome {
            modified: 0,
            skipped_groups: 0,
        })
        .is_none(),
        "an imatrix that matched nothing is a warning, not a refusal"
    );
    assert!(
        awq_no_op_refusal(&AwqPrescaleOutcome {
            modified: 12,
            skipped_groups: 4,
        })
        .is_none(),
        "a partially vetoed map still corrected tensors"
    );
    let reason = awq_no_op_refusal(&AwqPrescaleOutcome {
        modified: 0,
        skipped_groups: 20,
    })
    .expect("a fully vetoed map must refuse");
    assert!(reason.contains("20"), "message must name the group count");
    assert!(
        reason.contains("nvfp4") && reason.contains("--imatrix-path"),
        "message must name the format class and the offending flag: {reason}"
    );
}

/// The GGUF lane cannot consult the class map, so it refuses the whole
/// FP4/MX-plus-imatrix combination up front. Affine and sym8 keep AWQ.
#[test]
fn gguf_lane_refuses_an_imatrix_only_for_float_formats() {
    for (mode, mxfp) in [
        ("nvfp4", false),
        ("mxfp4", false),
        ("mxfp8", false),
        ("affine", true),
    ] {
        let err = reject_awq_for_float_quantization(true, mode, mxfp)
            .expect_err("float-scaled quantization must refuse an imatrix");
        assert!(
            err.reason.contains("--imatrix-path"),
            "message must name the offending flag: {}",
            err.reason
        );
    }
    assert!(reject_awq_for_float_quantization(true, "affine", false).is_ok());
    assert!(reject_awq_for_float_quantization(true, "sym8", false).is_ok());
    assert!(
        reject_awq_for_float_quantization(false, "nvfp4", true).is_ok(),
        "without --quantize no tensor reaches a float format"
    );
}

/// The gate is a veto on float-scaled formats, not a switch that turns AWQ
/// off. Under the affine map every group must still fire.
#[test]
fn awq_still_fires_under_an_affine_class_map() {
    let (mut weights, imatrix) = awq_fixture();
    let num_layers = infer_num_layers_from_weights(&weights);
    let classes = affine_classes();

    let outcome =
        apply_awq_prescaling(&mut weights, &imatrix, 0.5, num_layers, Some(&classes)).expect("awq");

    assert_eq!(outcome.modified, 19, "all four groups must still fire");
    assert_eq!(outcome.skipped_groups, 0, "affine is never vetoed");
}

/// `ResolvedClasses::mode_for` is what the gate reads; it has to agree with
/// the mode the quantizer actually applies, or a group is gated on a class
/// no tensor ever gets. Both go through `resolve_quant_entry`, and this
/// walks a realistic key list to pin that they cannot drift.
#[test]
fn resolved_class_mode_matches_the_emitted_scales() {
    let (mut weights, _) = awq_nvfp4_fixture();
    let weight_keys: Vec<String> = weights.keys().cloned().collect();
    let predicate =
        build_official_unsloth_recipe(&weight_keys, OfficialUnslothRecipeKind::QwenNvfp4);
    let classes = classes_from_predicate(predicate, 4, 16, "nvfp4");

    let expected: HashMap<String, Option<String>> = weight_keys
        .iter()
        .map(|key| {
            (
                key.clone(),
                classes.mode_for(key, &weights).expect("mode_for"),
            )
        })
        .collect();
    quantize_weights_with_recipe_pub(
        &mut weights,
        4,
        16,
        "nvfp4",
        classes.predicate.as_deref().expect("predicate"),
        false,
    )
    .expect("quantize");

    for (key, mode) in &expected {
        let base = key.strip_suffix(".weight").expect("weight key");
        let emitted = weights.get(&format!("{base}.scales"));
        match mode.as_deref() {
            // NVFP4 stores a uint8 E4M3 block scale; plain FP8 stores a
            // BF16 per-output-channel scale. The dtype is the mode's
            // fingerprint in the emitted checkpoint.
            Some("nvfp4") => assert_eq!(
                emitted.expect("nvfp4 emits scales").dtype().expect("dtype"),
                DType::Uint8,
                "{key} resolved nvfp4 but did not emit a uint8 block scale"
            ),
            Some("fp8_e4m3") => assert_eq!(
                emitted.expect("fp8 emits scales").dtype().expect("dtype"),
                DType::BFloat16,
                "{key} resolved fp8_e4m3 but did not emit a bf16 channel scale"
            ),
            Some(other) => panic!("unexpected mode {other} for {key}"),
            None => assert!(emitted.is_none(), "{key} resolved dense but was quantized"),
        }
    }
}

/// The quantized triplet must not keep its dense bf16 input alive.
///
/// `mlx_quantize` returns lazy arrays whose graph references the source
/// weight; if they are stored un-evaluated, every dense input stays
/// resident until the safetensors writer finally evaluates it — the whole
/// checkpoint at once. Measured
/// through MLX's own allocator rather than RSS so page-cache noise cannot
/// mask it.
#[test]
fn quantize_releases_dense_sources_instead_of_pinning_them() {
    use mlx_core::array::memory::{get_active_memory, synchronize_and_clear_cache};

    // 24 × [1024, 4096] bf16 = 8 MiB each, 192 MiB dense in total.
    // `get_active_memory` is process-wide, so this measurement depends on
    // `RUST_TEST_THREADS = "1"` in `.cargo/config.toml` — other tests in
    // this binary do allocate tens of MB.
    const TENSORS: usize = 24;
    const ROWS: i64 = 1024;
    const COLS: i64 = 4096;
    let total_dense = (ROWS * COLS) as f64 * 2.0 * TENSORS as f64;

    synchronize_and_clear_cache();
    let baseline = get_active_memory();

    // One filler buffer reused for every tensor: `from_float32` copies into
    // a fresh MLX allocation each time, so the tensors are still distinct
    // buffers — this only avoids regenerating 100M pseudo-random floats.
    let filler = vec![0.125f32; (ROWS * COLS) as usize];
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    for i in 0..TENSORS {
        let array = MxArray::from_float32(&filler, &[ROWS, COLS])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bfloat16");
        array.eval();
        weights.insert(format!("model.layers.{i}.self_attn.q_proj.weight"), array);
    }
    synchronize_and_clear_cache();
    let with_dense = get_active_memory();

    // Hosts whose MLX build reports no allocator statistics (the accessor
    // returns 0 on a caught exception) cannot support this assertion.
    // Skip rather than fail — the bitwise tests above still cover
    // correctness.
    if with_dense - baseline < total_dense * 0.5 {
        eprintln!(
            "skipping: MLX allocator stats unusable (baseline={baseline}, with_dense={with_dense})"
        );
        return;
    }

    quantize_weights_pub(&mut weights, 4, 64, "affine", false).expect("quantize");
    synchronize_and_clear_cache();
    let after = get_active_memory();

    // A quantize that emitted nothing would also free the sources, and
    // would pass the assertion below for the wrong reason.
    assert_eq!(
        weights.keys().filter(|k| k.ends_with(".scales")).count(),
        TENSORS,
        "every source must have been quantized"
    );

    // 4-bit affine output is ~25% of the bf16 input plus scales/biases,
    // ~28% all in. Above half the dense footprint means the sources are
    // still pinned; below a sixth means the outputs went missing too.
    assert!(
        after - baseline < total_dense * 0.5,
        "dense bf16 sources still resident after quantization: \
         baseline={baseline}, with_dense={with_dense}, after={after}, dense={total_dense}"
    );
    assert!(
        after - baseline > total_dense * 0.15,
        "quantized outputs are not resident either: \
         baseline={baseline}, with_dense={with_dense}, after={after}, dense={total_dense}"
    );
}

/// Registry-consistency gate: for the exhaustive set of supported
/// `model_type` strings (plus a non-convertible control), the four
/// recipe-sourced asymmetry flags must reproduce EXACTLY the
/// `matches!(model_type, ...)` classification of each family. `recipe_for`
/// is the sole authority in `convert_model_inner`; this test pins the
/// contract those flags must satisfy and exercises `model_types()` over
/// every entry in the flattened [`recipe::RECIPE_REGISTRY`] keys.
#[test]
fn recipe_registry_reproduces_inline_flags() {
    // Flattened registry keys, in declaration order. The exact sequence is
    // observable: the unknown-model-type dispatch error joins it verbatim.
    let known = recipe::convertible_model_types();
    assert_eq!(
        known,
        [
            "jina_reranker",
            "xlm_roberta_reranker",
            "qwen3_asr",
            "cohere_asr_v2",
            "qwen3_tts",
            "fish_qwen3_omni",
            "fish_atd",
            "fish_omni",
            "qwen3_5",
            "qwen3_5_moe",
            "lfm2",
            "lfm2_moe",
            "paddleocr-vl",
            "qianfan-ocr",
            "privacy-filter",
            "muse_glimmer",
            "gemma4",
            "gemma4_unified",
            "nemotron_h",
            "k2_horizon",
            "qwen3_moe",
            "qwen3",
        ],
        "registry key order feeds the unknown-model-type error text"
    );
    for mt in known {
        let r = recipe::recipe_for(mt)
            .unwrap_or_else(|| panic!("recipe_for({mt}) must resolve a recipe"));

        // model_types() must self-declare coverage of the string it resolved for.
        assert!(
            r.model_types().contains(&mt),
            "{mt}: recipe.model_types() {:?} must contain {mt}",
            r.model_types()
        );

        // owns_dtype_cast == old has_custom_sanitizer match.
        assert_eq!(
            r.owns_dtype_cast(),
            matches!(
                mt,
                "cohere_asr_v2"
                    | "fish_qwen3_omni"
                    | "fish_atd"
                    | "fish_omni"
                    | "qwen3"
                    | "qwen3_5_moe"
                    | "qwen3_5"
                    | "qwen3_moe"
                    | "lfm2_moe"
                    | "lfm2"
                    | "nemotron_h"
                    | "k2_horizon"
            ),
            "{mt}: owns_dtype_cast mismatch vs inline has_custom_sanitizer"
        );

        // embed_quantizable must match the packed-embedding allowlist.
        assert_eq!(
            r.embed_quantizable(),
            matches!(
                mt,
                "jina_reranker"
                    | "xlm_roberta_reranker"
                    | "qwen3"
                    | "qwen3_asr"
                    | "cohere_asr_v2"
                    | "lfm2"
                    | "lfm2_moe"
                    | "k2_horizon"
                    | "qwen3_moe"
            ),
            "{mt}: embed_quantizable mismatch vs inline match"
        );

        // qwen3_5_moe, fish_omni, and qwen3_moe dispatch sym8 on their non-expert
        // sublayers only: 3-D stacked experts stay convert-forced affine-8.
        assert_eq!(
            r.sym8_supported(),
            matches!(
                mt,
                "qwen3"
                    | "qwen3_5"
                    | "qwen3_5_moe"
                    | "fish_atd"
                    | "fish_omni"
                    | "qwen3_moe"
                    | "lfm2"
                    | "lfm2_moe"
                    | "gemma4"
                    | "gemma4_unified"
                    | "k2_horizon"
            ),
            "{mt}: sym8_supported mismatch vs inline sym8 allowlist"
        );

        // quant_managed_by_sanitizer == old is_privacy_filter match.
        assert_eq!(
            r.quant_managed_by_sanitizer(),
            matches!(mt, "privacy-filter"),
            "{mt}: quant_managed_by_sanitizer mismatch vs inline is_privacy_filter"
        );

        // Only PaddleOCR-VL and Qianfan-OCR are dense-only at runtime;
        // allowing the generic packer for either would emit weights their
        // loaders interpret as dense.
        assert_eq!(
            r.quantization_supported(),
            !matches!(mt, "paddleocr-vl" | "qianfan-ocr"),
            "{mt}: quantization_supported mismatch vs runtime capability"
        );

        // has_mtp drives the driver's MTP emission: Sidecar iff dense qwen3_5,
        // Inline iff qwen3_5_moe or fish_omni, None otherwise.
        assert_eq!(
            r.has_mtp() == recipe::MtpPolicy::Sidecar,
            mt == "qwen3_5",
            "{mt}: has_mtp Sidecar must hold iff dense qwen3_5"
        );
        assert_eq!(
            r.has_mtp() == recipe::MtpPolicy::Inline,
            matches!(mt, "qwen3_5_moe" | "fish_omni"),
            "{mt}: has_mtp Inline must hold iff qwen3_5_moe or fish_omni"
        );
        assert_eq!(
            r.has_mtp() == recipe::MtpPolicy::None,
            !matches!(mt, "qwen3_5" | "qwen3_5_moe" | "fish_omni"),
            "{mt}: has_mtp None must hold iff a non-MTP family"
        );
    }

    // Non-convertible / unknown type: no recipe, and the inline flags it
    // would have produced are all-false (the convert path treats an
    // unrecognized model_type's flags as false then errors at dispatch).
    assert!(recipe::recipe_for("not-a-real-model").is_none());

    // qwen3_5 and qwen3_5_moe share the recipe family and BOTH support
    // sym8: the MoE loader dispatches sym8 on its non-expert sublayers,
    // while per-expert switch_mlp tensors stay convert-forced affine-8.
    assert!(recipe::recipe_for("qwen3_5").unwrap().sym8_supported());
    assert!(recipe::recipe_for("qwen3_5_moe").unwrap().sym8_supported());
}

#[test]
fn qwen3_asr_recipe_canonicalizes_hf_keys_and_conv_layout() {
    use recipe::ConversionRecipe;

    let conv = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 1, 2, 2])
        .expect("conv");
    let embedding = MxArray::from_float32(&[9.0, 10.0, 11.0, 12.0], &[2, 2]).expect("embedding");
    let weights = HashMap::from([
        ("model.audio_tower.conv2d1.weight".to_string(), conv),
        (
            "model.language_model.embed_tokens.weight".to_string(),
            embedding,
        ),
    ]);

    let out = recipe::Qwen3AsrRecipe
        .sanitize(weights, &serde_json::json!({}), "bfloat16", true, false)
        .expect("sanitize");

    assert!(!out.keys().any(|key| key.starts_with("model.")));
    let conv = &out["audio_tower.conv2d1.weight"];
    assert_eq!(conv.shape().expect("shape").as_ref(), &[2, 2, 2, 1]);
    assert_eq!(
        conv.to_float32().expect("values").to_vec(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
    assert!(out.contains_key("language_model.embed_tokens.weight"));
}

#[test]
fn qwen3_asr_recipe_is_idempotent_for_canonical_mlx_layout() {
    use recipe::ConversionRecipe;

    let canonical = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2, 1])
        .expect("canonical conv");
    let source_handle = canonical.as_raw_ptr();
    let out = recipe::Qwen3AsrRecipe
        .sanitize(
            HashMap::from([("audio_tower.conv2d1.weight".to_string(), canonical)]),
            &serde_json::json!({}),
            "bfloat16",
            true,
            false,
        )
        .expect("sanitize");

    let result = &out["audio_tower.conv2d1.weight"];
    assert_eq!(result.shape().expect("shape").as_ref(), &[2, 2, 2, 1]);
    assert_eq!(result.as_raw_ptr(), source_handle);
    assert!(recipe::Qwen3AsrRecipe.embed_quantizable());
    assert!(should_quantize(
        "language_model.layers.0.mlp.gate_proj.weight",
        true
    ));
    assert!(should_quantize("language_model.embed_tokens.weight", true));
    assert!(!should_quantize("audio_tower.layers.0.fc1.weight", true));
    assert!(!should_quantize(
        "multi_modal_projector.linear_1.weight",
        true
    ));
}

/// Every quant mode accepted by the public convert API must fail at the
/// family capability gate for every explicit dense-only model type. The helper is
/// called before input validation and MLX setup, so this also proves the
/// generic packer cannot be reached for any dense-only runtime.
#[test]
fn dense_only_families_reject_every_supported_quant_mode_before_packing() {
    for model_type in ["paddleocr-vl", "qianfan-ocr", "harrier"] {
        for mode in VALID_QUANT_MODES {
            let err = reject_dense_only_family_quantization(
                Some(model_type),
                /* do_quantize */ true,
                mode,
            )
            .expect_err("dense-only runtime must reject quantization");
            let message = &err.reason;
            assert!(message.contains(model_type), "{message}");
            assert!(message.contains(mode), "{message}");
            assert!(message.contains("dense-only"), "{message}");
        }
    }

    // Dense conversion stays available, and quant-capable families (including
    // dense causal qwen3) are not accidentally narrowed by the capability flag.
    for mode in VALID_QUANT_MODES {
        assert!(
            reject_dense_only_family_quantization(Some("qwen3"), /* do_quantize */ true, mode,)
                .is_ok(),
            "qwen3 now supports quantized conversion in mode {mode}"
        );
    }
    assert!(
        reject_dense_only_family_quantization(
            Some("paddleocr-vl"),
            /* do_quantize */ false,
            "affine",
        )
        .is_ok()
    );
    assert!(
        reject_dense_only_family_quantization(
            Some("qianfan-ocr"),
            /* do_quantize */ false,
            "affine",
        )
        .is_ok()
    );
    assert!(
        reject_dense_only_family_quantization(
            Some("qwen3_5"),
            /* do_quantize */ true,
            "affine",
        )
        .is_ok()
    );
    assert!(
        reject_dense_only_family_quantization(
            Some("not-a-real-model"),
            /* do_quantize */ true,
            "affine",
        )
        .is_ok(),
        "unrecognized model types remain the later dispatch guard's responsibility"
    );
}

#[test]
fn qwen3_asr_rejects_mixed_or_unsupported_native_quantization() {
    for mode in ["affine", "mxfp4", "mxfp8"] {
        validate_qwen3_packed_quantization(Some("qwen3_asr"), true, mode, None)
            .expect("uniform ASR packed mode must remain supported");
    }

    for mode in ["nvfp4", "sym8"] {
        let error = validate_qwen3_packed_quantization(Some("qwen3_asr"), true, mode, None)
            .expect_err("unsupported ASR mode must fail before conversion I/O");
        assert!(error.reason.contains("uniform"), "{}", error.reason);
    }

    let error =
        validate_qwen3_packed_quantization(Some("qwen3_asr"), true, "affine", Some("mixed_4_6"))
            .expect_err("ASR mixed recipe must fail before conversion I/O");
    assert!(
        error.reason.contains("omit quant_recipe"),
        "{}",
        error.reason
    );

    let error = validate_qwen3_packed_quantization(Some("qwen3_tts"), true, "nvfp4", None)
        .expect_err("unsupported TTS mode must fail before conversion I/O");
    assert!(
        error.reason.contains("Qwen3-TTS"),
        "the rejection names the TTS family, not ASR: {}",
        error.reason
    );

    validate_qwen3_packed_quantization(Some("qwen3_asr"), false, "affine", Some("mixed_4_6"))
        .expect("the existing generic recipe-without-quantize validation owns this case");
    validate_qwen3_packed_quantization(Some("qwen3_5"), true, "affine", Some("mixed_4_6"))
        .expect("other model families keep their recipe support");
}

#[tokio::test]
async fn qwen3_asr_native_recipe_rejection_precedes_converter_io() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::qwen3_asr_native_recipe_rejection_precedes_converter_io",
    ) {
        return;
    }
    let base = std::env::temp_dir().join(format!(
        "mlx-asr-invalid-recipe-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let result = convert_model(ConversionOptions {
        input_dir: base.join("absent-input").to_string_lossy().to_string(),
        output_dir: base.join("output").to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("qwen3_asr".to_string()),
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("mixed_4_6".to_string()),
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await;
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("native ASR recipe must fail before reading input"),
    };
    assert!(
        error.reason.contains("omit quant_recipe"),
        "{}",
        error.reason
    );
    assert!(
        !base.exists(),
        "validation must not create converter output"
    );
}

/// A converted directory whose config marks a K-quant linear as stored in
/// the 64-row tiled layout (`layout: "t64"`) is refused from the config
/// alone, before any tensor file is opened or output created: this
/// converter copies packed groups through as opaque bytes and would
/// re-describe the tiled bytes as row-major.
#[tokio::test]
async fn tiled_kquant_artifact_is_refused_before_converter_io() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::tiled_kquant_artifact_is_refused_before_converter_io",
    ) {
        return;
    }
    let base = std::env::temp_dir().join(format!(
        "mlx-tiled-kquant-reconvert-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let input = base.join("input");
    fs::create_dir_all(&input).unwrap();
    // config.json only — no model.safetensors — so reaching the tensor
    // loader would fail differently.
    fs::write(
        input.join("config.json"),
        serde_json::json!({
            "model_type": "qwen3_5",
            "quantization": {
                "bits": 4, "group_size": 32, "mode": "q4k",
                "language_model.model.layers.0.mlp.down_proj": {
                    "bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64"
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    for quantize in [false, true] {
        let result = convert_model(ConversionOptions {
            input_dir: input.to_string_lossy().to_string(),
            output_dir: base.join("output").to_string_lossy().to_string(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: None,
            quantize: Some(quantize),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: Some("affine".to_string()),
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await;
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("a t64 artifact must be refused (quantize={quantize})"),
        };
        assert!(
            error.reason.contains("layout=t64")
                && error
                    .reason
                    .contains("language_model.model.layers.0.mlp.down_proj"),
            "{}",
            error.reason
        );
        assert!(
            !base.join("output").exists(),
            "the refusal must not create converter output"
        );
    }
    fs::remove_dir_all(&base).ok();
}

/// Exercise the public conversion entrypoint, not only its pure capability
/// helper. A dense-only family reject must win even when the input path is
/// absent, proving no input access, output creation, or MLX packing happens
/// first.
#[tokio::test]
async fn explicit_dense_only_rejection_precedes_converter_io() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::explicit_dense_only_rejection_precedes_converter_io",
    ) {
        return;
    }
    let base = std::env::temp_dir().join(format!(
        "mlx-dense-only-convert-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let input = base.join("absent-input");

    for model_type in ["paddleocr-vl", "qianfan-ocr", "harrier"] {
        for mode in VALID_QUANT_MODES {
            let output = base.join(format!("{model_type}-{mode}"));
            let result = convert_model(ConversionOptions {
                input_dir: input.to_string_lossy().to_string(),
                output_dir: output.to_string_lossy().to_string(),
                dtype: Some("bfloat16".to_string()),
                verbose: Some(false),
                model_type: Some(model_type.to_string()),
                quantize: Some(true),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: Some((*mode).to_string()),
                quant_recipe: None,
                imatrix_path: None,
                quant_mxfp: None,
                quant_mtp: None,
            })
            .await;
            let err = match result {
                Err(err) => err,
                Ok(_) => panic!("dense-only OCR conversion must fail before input access"),
            };
            assert!(err.reason.contains("dense-only"), "{}", err.reason);
            assert!(
                !output.exists(),
                "rejected conversion must not create {}",
                output.display()
            );
        }
    }
    assert!(!base.exists(), "pre-I/O rejection must create no artifacts");
}

#[test]
fn implicit_dense_only_source_classifier_matches_runtime_registry() {
    for (config, expected) in [
        (
            serde_json::json!({ "model_type": "paddleocr_vl" }),
            "PaddleOCR-VL",
        ),
        (
            serde_json::json!({ "model_type": "internvl_chat" }),
            "Qianfan-OCR",
        ),
        (
            serde_json::json!({ "model_type": "qianfan-ocr" }),
            "Qianfan-OCR",
        ),
        (serde_json::json!({ "model_type": "harrier" }), "Harrier"),
        (
            serde_json::json!({
                "model_type": "qwen3",
                "architectures": ["Qwen3Model"],
            }),
            "Harrier",
        ),
    ] {
        assert_eq!(dense_only_source_family(&config), Some(expected));
    }

    for config in [
        serde_json::json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }),
        serde_json::json!({ "model_type": "qwen3" }),
        serde_json::json!({ "model_type": "qwen3_5" }),
    ] {
        assert_eq!(dense_only_source_family(&config), None);
    }
}

/// With no explicit family, source config must still reject every public
/// quant mode before output creation/tensor loading. An explicit family is
/// left to the recipe/unknown-family validation path.
#[tokio::test]
async fn implicit_dense_only_sources_reject_quantization_before_tensor_io() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::implicit_dense_only_sources_reject_quantization_before_tensor_io",
    ) {
        return;
    }
    let base = std::env::temp_dir().join(format!(
        "mlx-dense-source-convert-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    for (name, config) in [
        (
            "paddle",
            serde_json::json!({ "model_type": "paddleocr_vl" }),
        ),
        (
            "qianfan",
            serde_json::json!({ "model_type": "internvl_chat" }),
        ),
        ("harrier", serde_json::json!({ "model_type": "harrier" })),
        (
            "harrier-qwen-base",
            serde_json::json!({
                "model_type": "qwen3",
                "architectures": ["Qwen3Model"],
            }),
        ),
    ] {
        let input = base.join(name);
        fs::create_dir_all(&input).expect("create source fixture");
        fs::write(
            input.join("config.json"),
            serde_json::to_vec(&config).expect("serialize source fixture"),
        )
        .expect("write source fixture");
        for mode in VALID_QUANT_MODES {
            let output = base.join(format!("out-{name}-{mode}"));
            let result = convert_model(ConversionOptions {
                input_dir: input.to_string_lossy().to_string(),
                output_dir: output.to_string_lossy().to_string(),
                dtype: Some("bfloat16".to_string()),
                verbose: Some(false),
                model_type: None,
                quantize: Some(true),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: Some((*mode).to_string()),
                quant_recipe: None,
                imatrix_path: None,
                quant_mxfp: None,
                quant_mtp: None,
            })
            .await;
            let err = match result {
                Err(err) => err,
                Ok(_) => panic!("implicit dense-only source must reject quantization"),
            };
            if *mode == "sym8" {
                // `sym8` has an even earlier family allowlist and rejects a
                // missing explicit model_type before config I/O. Either
                // fail-closed boundary is correct; all other modes reach
                // the source-config-aware dense-family guard below.
                assert!(
                    err.reason.contains("dense-only")
                        || err.reason.contains("sym8 is currently supported"),
                    "{}",
                    err.reason
                );
            } else {
                assert!(err.reason.contains("dense-only"), "{}", err.reason);
            }
            assert!(err.reason.contains(mode), "{}", err.reason);
            assert!(!output.exists(), "rejection must precede output creation");
        }
    }
    fs::remove_dir_all(&base).expect("remove source fixtures");
}

#[test]
fn gemma_dense_and_unused_namespaces_skip_every_quant_mode() {
    let skipped = [
        "language_model.model.per_layer_model_projection.weight",
        "language_model.model.layers.0.per_layer_input_gate.weight",
        "language_model.model.layers.0.per_layer_projection.weight",
        "audio_tower.layers.0.proj.weight",
        "audio_encoder.layers.0.proj.weight",
        "vision_encoder.layers.0.proj.weight",
        "multi_modal_projector.linear.weight",
    ];
    let no_weights = HashMap::new();
    for mode in VALID_QUANT_MODES {
        for key in skipped {
            assert!(
                is_gemma_dense_or_unused_quant_exclusion(key),
                "{key} must be in the universal Gemma exclusion set"
            );
            assert!(!should_quantize(key, false), "{key} under {mode}");
            assert!(
                resolve_legacy_entry(key, &no_weights, 4, 64, mode, false, false)
                    .expect("skip resolution")
                    .is_none(),
                "{key} must stay dense under {mode}"
            );
        }
    }

    // Supported PLE/multimodal paths must not be caught by this predicate.
    for key in [
        "embed_tokens_per_layer.weight",
        "embed_audio.embedding_projection.weight",
        "embed_vision.embedding_projection.weight",
    ] {
        assert!(
            !is_gemma_dense_or_unused_quant_exclusion(key),
            "supported path must not be excluded: {key}"
        );
    }
    assert!(should_quantize(
        "embed_audio.embedding_projection.weight",
        false
    ));
    assert!(should_quantize(
        "embed_vision.embedding_projection.weight",
        false
    ));
}

/// Byte-faithfulness gate for `Gemma4Recipe::sanitize`. Builds a tiny
/// synthetic gemma4 tensor map and asserts the key invariants the transform
/// must preserve: HF prefix strip + `language_model.model.` re-prefix, fused
/// `experts.gate_up_proj` split into `switch_glu.gate_proj`/`up_proj`,
/// `experts.down_proj` rename, tied `lm_head.weight` drop, and `rotary_emb`
/// skip. There is no cached gemma4 HF checkpoint locally, so this in-tree
/// synthetic check is the byte-equivalence proof for the transform.
#[test]
fn gemma4_recipe_sanitize_transforms() {
    let f32 = |numel: usize, shape: &[i64]| {
        MxArray::from_float32(&vec![1.0f32; numel], shape).expect("from_float32")
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // Plain text linear under the triple-wrapped HF prefix → strip + re-prefix.
    weights.insert(
        "model.language_model.model.layers.0.self_attn.q_proj.weight".into(),
        f32(4 * 4, &[4, 4]),
    );
    // rotary_emb → dropped.
    weights.insert(
        "model.language_model.model.layers.0.self_attn.rotary_emb.inv_freq".into(),
        f32(8, &[8]),
    );
    // Tied lm_head → dropped when tie_word_embeddings=true.
    weights.insert(
        "model.language_model.lm_head.weight".into(),
        f32(4 * 4, &[4, 4]),
    );
    // Fused MoE gate_up_proj [E=2, 2*I=8, H=4] → split along axis 1 into two [2,4,4].
    weights.insert(
        "model.language_model.model.layers.0.mlp.experts.gate_up_proj".into(),
        f32(2 * 8 * 4, &[2, 8, 4]),
    );
    // experts.down_proj → renamed to switch_glu.down_proj.weight.
    weights.insert(
        "model.language_model.model.layers.0.mlp.experts.down_proj".into(),
        f32(2 * 4 * 4, &[2, 4, 4]),
    );

    let out = recipe::Gemma4Recipe
        .sanitize(
            weights,
            /* config (unused by gemma4) */ &serde_json::json!({}),
            /* target_dtype_str (unused by gemma4) */ "bfloat16",
            /* tie_word_embeddings */ true,
            /* verbose */ false,
        )
        .expect("gemma4 sanitize");

    // Prefix strip + re-prefix.
    assert!(
        out.contains_key("language_model.model.layers.0.self_attn.q_proj.weight"),
        "q_proj must be re-prefixed under language_model.model.; got {:?}",
        out.keys().collect::<Vec<_>>()
    );
    // rotary_emb dropped.
    assert!(
        !out.keys().any(|k| k.contains("rotary_emb")),
        "rotary_emb must be skipped"
    );
    // Tied lm_head dropped.
    assert!(
        !out.keys().any(|k| k.ends_with("lm_head.weight")),
        "tied lm_head.weight must be dropped"
    );
    // gate_up split → two halves, each [E, I, H] = [2, 4, 4].
    let gate = out
        .get("language_model.model.layers.0.mlp.experts.switch_glu.gate_proj.weight")
        .expect("gate_proj split half");
    let up = out
        .get("language_model.model.layers.0.mlp.experts.switch_glu.up_proj.weight")
        .expect("up_proj split half");
    for (name, arr) in [("gate", gate), ("up", up)] {
        assert_eq!(
            arr.ndim().expect("ndim"),
            3,
            "{name} split half must stay 3D"
        );
        assert_eq!(arr.shape_at(0).expect("dim0"), 2, "{name} dim0 (experts)");
        assert_eq!(
            arr.shape_at(1).expect("dim1"),
            4,
            "{name} dim1 (inter half)"
        );
        assert_eq!(arr.shape_at(2).expect("dim2"), 4, "{name} dim2 (hidden)");
    }
    // The fused source key must NOT survive.
    assert!(
        !out.keys().any(|k| k.ends_with("experts.gate_up_proj")),
        "fused gate_up_proj must be consumed by the split"
    );
    // down_proj renamed.
    assert!(
        out.contains_key("language_model.model.layers.0.mlp.experts.switch_glu.down_proj.weight"),
        "down_proj must be renamed to switch_glu.down_proj.weight"
    );
}

/// The encoder-free `gemma4_unified` loader installs `vision_embedder.*` as
/// dense bf16 only (`apply_unified_vision_embedder_weights`, no `.scales`
/// branch), so `should_quantize` must refuse it under any wrapper depth or
/// the quantized checkpoint corrupts the unified vision path. The sibling
/// `embed_vision.embedding_projection` DOES have an affine loader branch and
/// must keep quantizing — this pins the exclusion to `vision_embedder` only.
#[test]
fn should_quantize_excludes_unified_vision_embedder() {
    // vision_embedder patch projection → never quantized (bf16-only loader).
    assert!(!should_quantize(
        "language_model.model.vision_embedder.patch_dense.weight",
        false
    ));
    assert!(!should_quantize(
        "vision_embedder.patch_dense.weight",
        false
    ));

    // Positive controls: ordinary text MLP weight quantizes, and the
    // affine-loadable embed_vision projection must NOT be caught by the
    // exclusion (guards against an over-broad `vision` substring match).
    assert!(should_quantize(
        "language_model.model.layers.0.mlp.gate_proj.weight",
        false
    ));
    assert!(should_quantize(
        "embed_vision.embedding_projection.weight",
        false
    ));
}

/// `gemma4_unified` must be a first-class convertible model_type: it resolves
/// to a recipe (the shared `Gemma4Recipe`) and appears in the registry's
/// single source of truth. Explicit guard alongside the registry-consistency
/// test in `recipe_registry_reproduces_inline_flags`.
#[test]
fn gemma4_unified_is_convertible() {
    assert!(recipe::recipe_for("gemma4_unified").is_some());
    assert!(recipe::convertible_model_types().contains(&"gemma4_unified"));
    // Routes to the same recipe family as gemma4, and self-declares coverage.
    assert!(
        recipe::recipe_for("gemma4_unified")
            .unwrap()
            .model_types()
            .contains(&"gemma4_unified")
    );
}

/// `vision_embedder.*` must be written at its BARE key (sibling of
/// `embed_vision.*`), not mis-prefixed under `language_model.model.`. The
/// loader installs it from the bare key; the multimodal-keep block in
/// `Gemma4Recipe::sanitize` must route it there instead of falling through to
/// the text re-prefix step.
#[test]
fn gemma4_recipe_sanitize_keeps_vision_embedder_bare() {
    let f32 = |numel: usize, shape: &[i64]| {
        MxArray::from_float32(&vec![1.0f32; numel], shape).expect("from_float32")
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "model.vision_embedder.patch_dense.weight".into(),
        f32(4 * 4, &[4, 4]),
    );
    weights.insert(
        "model.vision_embedder.pos_embedding".into(),
        f32(4 * 4, &[4, 4]),
    );

    let out = recipe::Gemma4Recipe
        .sanitize(
            weights,
            &serde_json::json!({}),
            "bfloat16",
            /* tie_word_embeddings */ true,
            /* verbose */ false,
        )
        .expect("gemma4 sanitize");

    assert!(
        out.contains_key("vision_embedder.patch_dense.weight"),
        "vision_embedder.patch_dense.weight must be kept bare; got {:?}",
        out.keys().collect::<Vec<_>>()
    );
    assert!(
        out.contains_key("vision_embedder.pos_embedding"),
        "vision_embedder.pos_embedding must be kept bare; got {:?}",
        out.keys().collect::<Vec<_>>()
    );
    assert!(
        !out.keys()
            .any(|k| k.contains("language_model.model.vision_embedder")),
        "vision_embedder must NOT be re-prefixed under language_model.model.; got {:?}",
        out.keys().collect::<Vec<_>>()
    );
}

/// The `--quantize` refuse-pre-quantized-MTP guard
/// (`is_pre_quantized_mtp_key`) must detect MTP `scales`/`biases` under ALL
/// wrapper depths, including the longest triple-wrap
/// `model.language_model.model.`. If a wrapper variant is missed, the guard
/// passes and conversion can emit a corrupt checkpoint (MTP scales retained
/// while the body quant config is rewritten). The triple-wrapped case below
/// is the one most easily missed by a naive strip chain.
#[test]
fn is_pre_quantized_mtp_key_detects_all_wrapper_depths() {
    // Pre-quantized MTP keys across every wrapper depth → TRUE.
    assert!(is_pre_quantized_mtp_key(
        "model.language_model.model.mtp.layers.0.self_attn.q_proj.scales"
    ));
    assert!(is_pre_quantized_mtp_key(
        "model.language_model.mtp.fc.scales"
    ));
    assert!(is_pre_quantized_mtp_key(
        "language_model.model.mtp.norm.biases"
    ));
    assert!(is_pre_quantized_mtp_key("mtp.embed.scales"));
    assert!(is_pre_quantized_mtp_key("model.mtp_proj.weight.scales"));

    // Non-MTP body key with quant suffix → FALSE.
    assert!(!is_pre_quantized_mtp_key(
        "model.language_model.model.layers.0.mlp.gate_proj.scales"
    ));
    // MTP key without a quant suffix (not pre-quantized) → FALSE.
    assert!(!is_pre_quantized_mtp_key(
        "model.language_model.model.mtp.fc.weight"
    ));
}

/// `remap_qwen35_body_key` must strip ALL wrapper depths via the
/// authoritative longest-first chain before re-prefixing to the canonical
/// mlx-vlm body layout. The triple-wrap case is the trap: a chain that
/// strips only the shorter `model.language_model.` leaves `model.layers.*`
/// and re-emits a DOUBLED `language_model.model.model.layers.*`.
#[test]
fn remap_qwen35_body_key_strips_all_wrapper_depths() {
    // Triple-wrap must NOT double `model.model.`.
    assert_eq!(
        remap_qwen35_body_key("model.language_model.model.layers.0.self_attn.q_proj.weight"),
        "language_model.model.layers.0.self_attn.q_proj.weight"
    );
    // Double-wrap.
    assert_eq!(
        remap_qwen35_body_key("model.language_model.layers.0.mlp.gate_proj.weight"),
        "language_model.model.layers.0.mlp.gate_proj.weight"
    );
    // `model.`-only.
    assert_eq!(
        remap_qwen35_body_key("model.layers.0.input_layernorm.weight"),
        "language_model.model.layers.0.input_layernorm.weight"
    );
    // Already-bare.
    assert_eq!(
        remap_qwen35_body_key("layers.0.post_attention_layernorm.weight"),
        "language_model.model.layers.0.post_attention_layernorm.weight"
    );
    // lm_head goes directly under `language_model.`, even triple-wrapped.
    assert_eq!(
        remap_qwen35_body_key("model.language_model.model.lm_head.weight"),
        "language_model.lm_head.weight"
    );
}

/// Convenience: classify a key under a given mode.
fn classify(predicate: &(dyn Fn(&str) -> QuantDecision + Send + Sync), key: &str) -> QuantDecision {
    predicate(key)
}

fn assert_skip(predicate: &(dyn Fn(&str) -> QuantDecision + Send + Sync), key: &str) {
    match classify(predicate, key) {
        QuantDecision::Skip => {}
        other => panic!("expected Skip for {key}, got {other:?}"),
    }
}

fn assert_custom(
    predicate: &(dyn Fn(&str) -> QuantDecision + Send + Sync),
    key: &str,
    expect_bits: i32,
    expect_group: i32,
    expect_mode: &str,
) {
    match classify(predicate, key) {
        QuantDecision::Custom {
            bits,
            group_size,
            mode,
        } => {
            assert_eq!(bits, expect_bits, "bits mismatch for {key}");
            assert_eq!(group_size, expect_group, "group_size mismatch for {key}");
            assert_eq!(mode, expect_mode, "mode mismatch for {key}");
        }
        other => panic!(
            "expected Custom({expect_bits},{expect_group},{expect_mode}) for {key}, got {other:?}"
        ),
    }
}

/// Tensor inventory mirroring the shipped privacy-filter checkpoint.
fn inventory_keys() -> Vec<&'static str> {
    vec![
        // Top-level
        "model.embed_tokens.weight",
        "model.norm.weight",
        "score.weight",
        "score.bias",
        // Per-layer (layer 0; predicate is layer-agnostic)
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.k_proj.bias",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.v_proj.bias",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.o_proj.bias",
        "model.layers.0.self_attn.sinks",
        "model.layers.0.mlp.router.weight",
        "model.layers.0.mlp.router.bias",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.gate_up_proj_bias",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.experts.down_proj_bias",
    ]
}

/// Keys we expect the predicate to **always** skip, regardless of mode.
fn always_skip_keys() -> Vec<&'static str> {
    vec![
        "model.embed_tokens.weight",
        "model.norm.weight",
        "score.weight",
        "score.bias",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.k_proj.bias",
        "model.layers.0.self_attn.v_proj.bias",
        "model.layers.0.self_attn.o_proj.bias",
        "model.layers.0.self_attn.sinks",
        "model.layers.0.mlp.router.bias",
        "model.layers.0.mlp.experts.gate_up_proj_bias",
        "model.layers.0.mlp.experts.down_proj_bias",
    ]
}

/// Keys we expect to be quantized at default (bits, group_size, mode) in any mode.
fn always_quantize_at_default_keys() -> Vec<&'static str> {
    vec![
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
    ]
}

#[test]
fn privacy_filter_predicate_affine_default_recipe() {
    let predicate = build_privacy_filter_predicate(4, 64, "affine");
    // Projections + experts at default
    for key in always_quantize_at_default_keys() {
        assert_custom(&*predicate, key, 4, 64, "affine");
    }
    // Router quantized at 8-bit affine in affine mode
    assert_custom(
        &*predicate,
        "model.layers.0.mlp.router.weight",
        8,
        64,
        "affine",
    );
    // Always-skip set
    for key in always_skip_keys() {
        assert_skip(&*predicate, key);
    }
    // Sanity: every inventory key got a decision (no panic)
    for key in inventory_keys() {
        let _ = classify(&*predicate, key);
    }
}

#[test]
fn privacy_filter_predicate_mxfp4_skips_router() {
    let predicate = build_privacy_filter_predicate(4, 32, "mxfp4");
    for key in always_quantize_at_default_keys() {
        assert_custom(&*predicate, key, 4, 32, "mxfp4");
    }
    // Router skipped under FP modes
    assert_skip(&*predicate, "model.layers.0.mlp.router.weight");
    for key in always_skip_keys() {
        assert_skip(&*predicate, key);
    }
}

#[test]
fn privacy_filter_predicate_mxfp8_skips_router() {
    let predicate = build_privacy_filter_predicate(8, 32, "mxfp8");
    for key in always_quantize_at_default_keys() {
        assert_custom(&*predicate, key, 8, 32, "mxfp8");
    }
    assert_skip(&*predicate, "model.layers.0.mlp.router.weight");
    for key in always_skip_keys() {
        assert_skip(&*predicate, key);
    }
}

#[test]
fn privacy_filter_predicate_nvfp4_skips_router() {
    let predicate = build_privacy_filter_predicate(4, 16, "nvfp4");
    for key in always_quantize_at_default_keys() {
        assert_custom(&*predicate, key, 4, 16, "nvfp4");
    }
    assert_skip(&*predicate, "model.layers.0.mlp.router.weight");
    for key in always_skip_keys() {
        assert_skip(&*predicate, key);
    }
}

/// Predicate applies to any layer index, not just layer 0.
#[test]
fn privacy_filter_predicate_layer_agnostic() {
    let predicate = build_privacy_filter_predicate(8, 32, "mxfp8");
    for layer in [0_usize, 3, 7] {
        assert_custom(
            &*predicate,
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
            8,
            32,
            "mxfp8",
        );
        assert_custom(
            &*predicate,
            &format!("model.layers.{layer}.mlp.experts.down_proj"),
            8,
            32,
            "mxfp8",
        );
        assert_skip(
            &*predicate,
            &format!("model.layers.{layer}.mlp.router.weight"),
        );
        assert_skip(
            &*predicate,
            &format!("model.layers.{layer}.input_layernorm.weight"),
        );
    }
}

/// Routers can have substring `router` appearing elsewhere — make sure we
/// only match `.mlp.router.weight` exactly.
#[test]
fn privacy_filter_predicate_router_match_is_exact() {
    let predicate = build_privacy_filter_predicate(4, 32, "mxfp4");
    // A hypothetical key containing "router" but not the right suffix.
    assert_skip(&*predicate, "model.layers.0.mlp.router.bias");
}

fn const_predicate(decision: QuantDecision) -> Box<dyn Fn(&str) -> QuantDecision + Send + Sync> {
    Box::new(move |_key: &str| decision.clone())
}

#[test]
fn apply_mxfp_upgrade_passes_through_skip() {
    let wrapped = apply_mxfp_upgrade(const_predicate(QuantDecision::Skip), 8);
    assert_eq!(wrapped("model.embed_tokens.weight"), QuantDecision::Skip);
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Skip
    );
    assert_eq!(wrapped(""), QuantDecision::Skip);
}

#[test]
fn apply_mxfp_upgrade_promotes_default_with_8_bits() {
    let wrapped = apply_mxfp_upgrade(const_predicate(QuantDecision::Default), 8);
    assert_eq!(
        wrapped("model.layers.0.mlp.up_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_promotes_default_with_4_bits() {
    let wrapped = apply_mxfp_upgrade(const_predicate(QuantDecision::Default), 4);
    assert_eq!(
        wrapped("model.layers.0.mlp.up_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_default_with_other_bits() {
    for default_bits in [3, 5, 6] {
        let wrapped = apply_mxfp_upgrade(const_predicate(QuantDecision::Default), default_bits);
        assert_eq!(
            wrapped("model.layers.0.mlp.up_proj.weight"),
            QuantDecision::Default,
            "default_bits = {default_bits} should leave Default unchanged",
        );
    }
}

#[test]
fn apply_mxfp_upgrade_upgrades_custom_8bit_to_mxfp8() {
    // default_bits=3 to prove the Custom arm doesn't read default_bits.
    let wrapped = apply_mxfp_upgrade(
        const_predicate(QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        }),
        3,
    );
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_upgrades_custom_4bit_to_mxfp4() {
    let wrapped = apply_mxfp_upgrade(
        const_predicate(QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        }),
        3,
    );
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_other_custom_bits() {
    for bits in [2, 3, 5, 6, 7] {
        let original = QuantDecision::Custom {
            bits,
            group_size: 64,
            mode: "affine".to_string(),
        };
        let wrapped = apply_mxfp_upgrade(const_predicate(original.clone()), 8);
        assert_eq!(
            wrapped("model.layers.0.mlp.down_proj.weight"),
            original,
            "Custom {{ bits: {bits}, .. }} should pass through unchanged",
        );
    }
}

#[test]
fn apply_mxfp_upgrade_threads_key_through_to_inner_predicate() {
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> = Box::new(|key: &str| {
        if key.contains("q_proj") {
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            }
        } else if key.contains("gate_proj") {
            QuantDecision::Custom {
                bits: 4,
                group_size: 64,
                mode: "affine".to_string(),
            }
        } else {
            QuantDecision::Default
        }
    });
    let wrapped = apply_mxfp_upgrade(inner, 8);

    assert_eq!(
        wrapped("layer.0.q_proj"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string(),
        }
    );
    assert_eq!(
        wrapped("layer.0.gate_proj"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        }
    );
    // Default → default_bits=8 → mxfp8
    assert_eq!(
        wrapped("layer.0.unknown"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_bitexact_affine_projections() {
    // The unsloth / qwen3_5 recipes pin o_proj / out_proj / in_proj_a /
    // in_proj_b to 8-bit affine so AR (M=1) and MTP-verify (M>=2) both route
    // through the M-invariant qmv kernel (T=0 MTP<->AR bit-exactness), and
    // 8-bit *affine* keeps the worst-KLD out_proj near bf16. `--q-mxfp` must
    // NOT degrade these to mxfp8. q_proj / gate_proj prove the guard is not
    // over-broad and still upgrade normally.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> = Box::new(|key: &str| {
        if key.contains("self_attn.o_proj")
            || key.contains("linear_attn.out_proj")
            || key.contains("linear_attn.in_proj_a.")
            || key.contains("linear_attn.in_proj_b.")
        {
            // MTP-layer o_proj is left bf16 by the recipe (Skip).
            if key.contains("mtp") {
                QuantDecision::Skip
            } else {
                QuantDecision::Custom {
                    bits: 8,
                    group_size: 64,
                    mode: "affine".to_string(),
                }
            }
        } else if key.contains("q_proj") {
            QuantDecision::Custom {
                bits: 6,
                group_size: 64,
                mode: "affine".to_string(),
            }
        } else {
            QuantDecision::Default
        }
    });
    let wrapped = apply_mxfp_upgrade(inner, 4);

    // The four recipe-pinned projections stay Custom{8, 64, affine}.
    for key in [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must stay 8-bit affine, not upgrade to mxfp8"
        );
    }

    // An MTP-layer o_proj the recipe Skips stays Skip (not force-quantized).
    assert_eq!(
        wrapped("model.mtp.layers.0.self_attn.o_proj.weight"),
        QuantDecision::Skip,
        "MTP o_proj Skip must be preserved"
    );

    // Control: the guard is not over-broad. q_proj (6-bit) passes through
    // unchanged and gate_proj (Default, default_bits=4) upgrades to mxfp4.
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 6,
            group_size: 64,
            mode: "affine".to_string(),
        },
        "q_proj must not be caught by the o_proj guard"
    );
    assert_eq!(
        wrapped("model.layers.0.mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_promotes_non_pinned_low_bit_projections() {
    // The bitexact guard must protect ONLY the recipe-PINNED 8-bit affine
    // decision (qwen3_5 / unsloth). Under a generic `mixed_*` recipe these
    // same keys get low-bit decisions (e.g. mixed_4_6 -> 4-bit affine
    // o_proj) which must still upgrade to mxfp4 — otherwise --q-mxfp is a
    // silent no-op for them on mixed recipes.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_mxfp_upgrade(inner, 4);
    for key in [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 4,
                group_size: 32,
                mode: "mxfp4".to_string(),
            },
            "{key}: non-pinned 4-bit affine (mixed_* recipe) must upgrade to mxfp4"
        );
    }
}

#[test]
fn apply_mxfp_upgrade_preserves_lm_head_8bit_decision() {
    // Dense Qwen3.5 lm_head loader is affine-only (Linear::load_quantized
    // hardcodes "affine"); the unsloth recipe emits an 8-bit affine
    // decision for lm_head and apply_mxfp_upgrade must NOT promote that to
    // mxfp8, otherwise the on-disk weights are silently mis-dequantized.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_mxfp_upgrade(inner, 8);
    assert_eq!(
        wrapped("lm_head.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        },
        "lm_head must not be upgraded to mxfp8"
    );
    // Also check the language_model-prefixed naming variant.
    assert_eq!(
        wrapped("language_model.lm_head.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_router_proj_decision() {
    // Gemma4 router.proj uses Linear::load_quantized (affine-only); the
    // upgrade must skip it for the same reason as lm_head.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_mxfp_upgrade(inner, 8);
    assert_eq!(
        wrapped("language_model.model.layers.0.router.proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        },
        "router.proj must not be upgraded to mxfp8"
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_embed_tokens_decision() {
    // Gemma4 (and others) load `embed_tokens` via
    // `Embedding::load_quantized`, which calls
    // `mlx_dequantize(..., "affine")` unconditionally. The upgrade must
    // NOT promote these keys to mxfp4/mxfp8.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_mxfp_upgrade(inner, 8);
    for key in [
        "embed_tokens.weight",
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        // PLE embedding (Gemma4 per-layer-embedding).
        "embed_tokens_per_layer.weight",
        "model.embed_tokens_per_layer.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must not be upgraded to mxfp8"
        );
    }
}

#[test]
fn apply_mxfp_upgrade_preserves_embed_tokens_under_4bit_promotion() {
    // Same check but for the 4-bit -> mxfp4 promotion path.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Default);
    let wrapped = apply_mxfp_upgrade(inner, 4);
    // A non-excluded key DOES get promoted.
    assert_eq!(
        wrapped("layers.0.mlp.up_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        }
    );
    // embed_tokens / embed_tokens_per_layer are passed through (Default
    // remains Default — the no-recipe legacy block downgrades these to
    // affine separately).
    assert_eq!(wrapped("embed_tokens.weight"), QuantDecision::Default);
    assert_eq!(
        wrapped("embed_tokens_per_layer.weight"),
        QuantDecision::Default
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_embedding_projection_decision() {
    // Gemma4's `embed_vision.embedding_projection` loads through
    // affine-only `Linear::load_quantized`, so MXFP weights here would
    // be silently mis-dequantized. The upgrade must NOT promote it.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_mxfp_upgrade(inner, 8);
    for key in [
        "embed_vision.embedding_projection.weight",
        "model.embed_vision.embedding_projection.weight",
        "language_model.model.embed_vision.embedding_projection.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must not be upgraded to mxfp8"
        );
    }
}

#[test]
fn apply_mxfp_upgrade_preserves_embedding_projection_under_4bit_promotion() {
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Default);
    let wrapped = apply_mxfp_upgrade(inner, 4);
    assert_eq!(
        wrapped("embed_vision.embedding_projection.weight"),
        QuantDecision::Default
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_router_gate_decision() {
    // Qwen3.5 MoE router gates (`mlp.gate`) and `shared_expert_gate`
    // must NOT be upgraded to MXFP8. MXFP8's E8M0 power-of-two scales
    // have ~10x the round-trip error of affine 8-bit on small-magnitude
    // gate weights — too much noise for top-K expert routing, which
    // produces gibberish output. Python mlx-lm's `quant_predicate` in
    // `qwen3_5.py` hardcodes these gates to 8-bit affine.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_mxfp_upgrade(inner, 8);
    for key in [
        "model.layers.0.mlp.gate.weight",
        "language_model.model.layers.7.mlp.gate.weight",
        "layers.0.mlp.gate.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "language_model.model.layers.5.mlp.shared_expert_gate.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must not be upgraded to mxfp8"
        );
    }
}

#[test]
fn apply_mxfp_upgrade_forces_router_gate_to_affine_under_default() {
    // When the inner predicate returns Default, router gates would
    // otherwise inherit the global default mode (mxfp8 for --q-mxfp
    // --q-bits 8) via `quantize_weights_inner`'s Default arm. The
    // upgrade wrapper MUST instead force Custom{8, 64, affine} so that
    // top-K routing precision is preserved.
    let wrapped = apply_mxfp_upgrade(const_predicate(QuantDecision::Default), 8);
    assert_eq!(
        wrapped("model.layers.0.mlp.gate.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        },
    );
    assert_eq!(
        wrapped("model.layers.0.mlp.shared_expert_gate.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        },
    );
}

#[test]
fn apply_mxfp_upgrade_preserves_router_gate_skip_decision() {
    // If a future recipe explicitly Skips router gate quantization,
    // the upgrade should preserve that (don't force-quantize a Skip).
    let wrapped = apply_mxfp_upgrade(const_predicate(QuantDecision::Skip), 8);
    assert_eq!(
        wrapped("model.layers.0.mlp.gate.weight"),
        QuantDecision::Skip,
    );
}

#[test]
fn apply_mtp_quant_policy_cyankiwi_quantizes_only_mtp_layer_linears() {
    let wrapped = apply_mtp_quant_policy(
        const_predicate(QuantDecision::Default),
        "cyankiwi".to_string(),
    );
    for key in [
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
    ] {
        assert_custom(&*wrapped, key, 4, 32, "affine");
    }

    assert_skip(&*wrapped, "mtp.fc.weight");
    assert_skip(&*wrapped, "mtp.norm.weight");
    assert_skip(&*wrapped, "mtp.layers.0.input_layernorm.weight");
    assert_skip(&*wrapped, "mtp.layers.0.self_attn.q_proj.bias");
}

#[test]
fn apply_mtp_quant_policy_all_also_quantizes_fc() {
    let wrapped = apply_mtp_quant_policy(const_predicate(QuantDecision::Skip), "all".to_string());
    assert_custom(&*wrapped, "mtp.fc.weight", 4, 32, "affine");
    assert_custom(
        &*wrapped,
        "mtp.layers.0.mlp.down_proj.weight",
        4,
        32,
        "affine",
    );
}

#[test]
fn apply_mtp_quant_policy_cyankiwi_quantizes_moe_mtp_linears() {
    // A MoE-flavored MTP layer's MLP linears — experts, router gate, shared
    // expert + its gate — must be quantized at the uniform 4-bit/gs32 affine
    // PLQ, same as the attention projections. A dense-only suffix set with
    // no `switch_mlp.*`/`mlp.gate`/`shared_expert.*` entries leaves them bf16.
    let wrapped = apply_mtp_quant_policy(
        const_predicate(QuantDecision::Default),
        "cyankiwi".to_string(),
    );
    for key in [
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.down_proj.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight",
    ] {
        assert_custom(&*wrapped, key, 4, 32, "affine");
    }
    // Attention projections still quantized (shared dense suffixes).
    assert_custom(
        &*wrapped,
        "mtp.layers.0.self_attn.o_proj.weight",
        4,
        32,
        "affine",
    );
    // A DENSE MTP layer's `mlp.gate_proj` is still matched (the dense suffix
    // set ORs in), so a dense checkpoint is unaffected.
    assert_custom(
        &*wrapped,
        "mtp.layers.0.mlp.gate_proj.weight",
        4,
        32,
        "affine",
    );
}

#[test]
fn mtp_quant_policy_disambiguates_mlp_gate_from_gate_proj() {
    // CRITICAL boundary: the MoE router gate suffix `mlp.gate` must NOT
    // spuriously match the dense `mlp.gate_proj` key (which is the dense
    // expert gate-projection, not a router). The `head.ends_with('.')`
    // boundary check guarantees this: stripping `mlp.gate` from
    // `...mlp.gate_proj` leaves `..._proj`, which does NOT end in `.`.
    //
    // `mlp.gate_proj` IS still quantized — but via the *dense* `mlp.gate_proj`
    // suffix arm, NOT the MoE `mlp.gate` arm. We verify the disambiguation at
    // the predicate level directly (independent of which arm fires), then
    // confirm that `mlp.gate` alone matches while `mlp.gate_proj` is not
    // matched *by the gate arm* by exercising the raw predicate.
    assert!(is_mtp_layer_quantizable_prefix("mtp.layers.0.mlp.gate"));
    assert!(is_mtp_layer_quantizable_prefix(
        "mtp.layers.0.mlp.gate_proj"
    ));
    // A hypothetical non-linear MoE key (e.g. a norm) under `mlp.` must NOT
    // match either arm — proves we are not over-matching on a `mlp.` prefix.
    assert!(!is_mtp_layer_quantizable_prefix(
        "mtp.layers.0.mlp.gate_norm"
    ));
    assert!(!is_mtp_layer_quantizable_prefix(
        "mtp.layers.0.mlp.shared_expert_gate_extra"
    ));
}

#[test]
fn apply_mtp_quant_policy_handles_prefixed_mtp_keys_and_delegates_non_mtp() {
    let wrapped = apply_mtp_quant_policy(
        const_predicate(QuantDecision::Default),
        "cyankiwi".to_string(),
    );
    assert_custom(
        &*wrapped,
        "language_model.model.mtp.layers.0.self_attn.q_proj.weight",
        4,
        32,
        "affine",
    );
    assert_custom(
        &*wrapped,
        "model.language_model.model.mtp.layers.0.mlp.up_proj.weight",
        4,
        32,
        "affine",
    );
    assert_eq!(
        wrapped("language_model.model.layers.0.mlp.up_proj.weight"),
        QuantDecision::Default,
    );
}

#[test]
fn mtp_sidecar_key_detection_keeps_only_mtp_module_keys() {
    assert!(is_mtp_sidecar_key("mtp.layers.0.mlp.up_proj.weight"));
    assert!(is_mtp_sidecar_key(
        "language_model.model.mtp.layers.0.self_attn.q_proj.scales"
    ));
    assert!(is_mtp_sidecar_key("model.language_model.mtp.norm.weight"));
    assert!(!is_mtp_sidecar_key("mtp_draft_lm_head.weight"));
    assert!(!is_mtp_sidecar_key(
        "language_model.model.layers.0.mlp.up_proj.weight"
    ));
}

// ── NVFP4 validator tests ────────────────────────────────────────────────
//
// These validators are called from `convert_model` (safetensors path) and
// `convert_gguf_to_safetensors` (GGUF path). They surface bad combos with
// a clear message rather than letting them bubble up as confusing FFI
// errors mid-conversion (or worse, silently writing an inconsistent
// checkpoint when a 3-bit recipe default is paired with NVFP4's
// unconditional 4-bit per-layer overrides).

#[test]
fn nvfp4_validator_rejects_bits_8() {
    let err = validate_nvfp4_invariants(8, 16).expect_err("bits=8 must be rejected");
    assert!(
        err.contains("requires bits=4"),
        "error must mention 'requires bits=4', got: {err}"
    );
}

#[test]
fn nvfp4_validator_rejects_group_size_32() {
    let err = validate_nvfp4_invariants(4, 32).expect_err("group_size=32 must be rejected");
    assert!(
        err.contains("group_size=16"),
        "error must mention 'group_size=16', got: {err}"
    );
}

#[test]
fn nvfp4_validator_accepts_bits_4_group_size_16() {
    validate_nvfp4_invariants(4, 16).expect("bits=4, group_size=16 must be accepted");
}

#[test]
fn nvfp4_recipe_rejects_mixed_4_6() {
    let err = validate_nvfp4_recipe("mixed_4_6")
        .expect_err("mixed_4_6 must be rejected under --q-mode nvfp4");
    assert!(
        err.contains("supported only for 'unsloth', 'nvfp4_mxfp8', and 'qwen3_5'"),
        "error must mention restriction to 'unsloth', 'nvfp4_mxfp8', and 'qwen3_5', got: {err}"
    );
}

#[test]
fn nvfp4_recipe_accepts_unsloth_and_qwen3_5() {
    validate_nvfp4_recipe("unsloth").expect("unsloth recipe must be accepted");
    validate_nvfp4_recipe("nvfp4_mxfp8").expect("nvfp4_mxfp8 recipe must be accepted");
    validate_nvfp4_recipe("qwen3_5").expect("qwen3_5 recipe must be accepted");
}

#[test]
fn nvidia_recipe_options_rejects_imatrix() {
    // Matching qwen3_5 config+requested so the model-shape gate passes and
    // the imatrix flag guard is what fires.
    let err = validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        Some("/path/to.imatrix"),
        false,
        None,
        None,
    )
    .expect_err("nvidia recipe must reject --imatrix-path");
    assert!(
        err.contains("does not accept --imatrix-path"),
        "error must mention imatrix rejection, got: {err}"
    );
}

#[test]
fn nvidia_recipe_options_rejects_mxfp() {
    let err = validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        None,
        true,
        None,
        None,
    )
    .expect_err("nvidia recipe must reject --q-mxfp");
    assert!(
        err.contains("--q-mxfp is redundant"),
        "error must mention --q-mxfp redundancy, got: {err}"
    );
}

#[test]
fn nvidia_recipe_options_rejects_non_default_bits() {
    let err = validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        None,
        false,
        Some(8),
        None,
    )
    .expect_err("nvidia recipe must reject --q-bits != 4");
    assert!(
        err.contains("bits=4"),
        "error must mention pinned bits=4, got: {err}"
    );
    assert!(
        err.contains("Got --q-bits 8"),
        "error must echo the offending value, got: {err}"
    );
}

#[test]
fn nvidia_recipe_options_rejects_non_default_group_size() {
    let err = validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        None,
        false,
        None,
        Some(64),
    )
    .expect_err("nvidia recipe must reject --q-group-size != 32");
    assert!(
        err.contains("group_size=32"),
        "error must mention pinned group_size=32, got: {err}"
    );
    assert!(
        err.contains("Got --q-group-size 64"),
        "error must echo the offending value, got: {err}"
    );
}

#[test]
fn nvidia_recipe_options_accepts_bare() {
    validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("bare --q-recipe nvidia (no explicit flags) must be accepted");
}

#[test]
fn nvidia_recipe_options_accepts_explicit_matching_defaults() {
    // Explicit-but-matching bits=4 / group_size=32 contradict nothing and
    // must pass: the guard only rejects values that would alter the map.
    validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        None,
        false,
        Some(4),
        Some(32),
    )
    .expect("explicit bits=4 group_size=32 must be accepted");
}

#[test]
fn nvidia_recipe_options_accepts_supported_families() {
    // The recipe is documented + validated for exactly these four families
    // (qwen3_5 / qwen3_5_moe + dense gemma4 / gemma4_unified, whose standard
    // attention + MLP keys fall out of the same data-free class-map). A bare
    // invocation (no aux flags), config family == requested family, must pass.
    validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("qwen3_5"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("qwen3_5 must be accepted");
    validate_nvidia_recipe_options(
        Some("qwen3_5_moe"),
        Some("qwen3_5_moe"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("qwen3_5_moe must be accepted");
    validate_nvidia_recipe_options(
        Some("gemma4"),
        Some("gemma4"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("gemma4 must be accepted");
    validate_nvidia_recipe_options(
        Some("gemma4_unified"),
        Some("gemma4_unified"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("gemma4_unified must be accepted");
    // gemma4 and gemma4_unified collapse to the same family, so a config of
    // one and a --model-type of the other AGREE (recipe_for is identical).
    validate_nvidia_recipe_options(
        Some("gemma4_unified"),
        Some("gemma4"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("gemma4_unified config + gemma4 --model-type must agree (same family)");
}

#[test]
fn nvidia_recipe_options_accepts_gemma4_text_alias() {
    // `gemma4_text` is the text-only dense alias of the gemma4 family: the
    // loader recognizes it as a plain dense gemma4 root model_type and the
    // CLI collapses a `gemma4_text` config to `--model-type gemma4` before
    // the sanitizer runs. The gate reads the config's OWN type
    // (gemma4_text) while the sanitizer dispatches on the collapsed
    // `gemma4`, so a gemma4_text config with a requested gemma4 (or
    // gemma4_unified) must be ACCEPTED, not rejected as unsupported.
    validate_nvidia_recipe_options(
        Some("gemma4_text"),
        Some("gemma4"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("gemma4_text config + gemma4 --model-type must be accepted (same family)");
    validate_nvidia_recipe_options(
        Some("gemma4_text"),
        Some("gemma4_unified"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("gemma4_text config + gemma4_unified --model-type must agree (same family)");

    // The dense-only guard still holds: a gemma4_text config with
    // enable_moe_block is MoE and must be rejected (its experts sanitize to
    // `experts.switch_glu.*` keys that fall through to bf16).
    let moe_err = validate_nvidia_recipe_options(
        Some("gemma4_text"),
        Some("gemma4"),
        true,
        None,
        false,
        None,
        None,
    )
    .expect_err("a gemma4_text MoE checkpoint must still be rejected");
    assert!(
        moe_err.contains("only dense gemma4"),
        "error must mention the dense-only gemma4 limit, got: {moe_err}"
    );

    // Family-agreement still holds: gemma4_text config + qwen3_5
    // --model-type names a different family and must be rejected.
    let mismatch_err = validate_nvidia_recipe_options(
        Some("gemma4_text"),
        Some("qwen3_5"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect_err("gemma4_text config + qwen3_5 --model-type must be rejected");
    assert!(
        mismatch_err.contains("different model family than the input config"),
        "error must mention the family mismatch, got: {mismatch_err}"
    );
}

#[test]
fn nvidia_recipe_options_rejects_unsupported_model_types() {
    // Other families' loaders were never designed for the nvidia recipe's
    // mxfp4/mxfp8 per-layer map — reject upfront. `qwen3` != `qwen3_5`, so it
    // stays unsupported. The model-type gate fires before the aux-flag
    // checks, so it holds even with otherwise-valid (bare) flags. Pass the
    // unsupported type as BOTH config and requested.
    for mt in ["lfm2", "lfm2_moe", "qwen3"] {
        let err =
            validate_nvidia_recipe_options(Some(mt), Some(mt), false, None, false, None, None)
                .expect_err("nvidia recipe must reject an unsupported model type");
        assert!(
            err.contains("only supported for model types"),
            "error must name the supported model types, got: {err}"
        );
        assert!(
            err.contains(&format!("'{mt}'")),
            "error must echo the offending model type {mt}, got: {err}"
        );
    }
}

#[test]
fn nvidia_recipe_options_rejects_omitted_model_type() {
    // `None` = no `--model-type` (safetensors auto-detect fell through) or
    // the GGUF entry point (which has no HF model_type in scope). Both must
    // fail upfront rather than run the generic-substring predicate.
    let err = validate_nvidia_recipe_options(None, None, false, None, false, None, None)
        .expect_err("nvidia recipe must reject an omitted model type");
    assert!(
        err.contains("only supported for model types"),
        "error must name the supported model types, got: {err}"
    );
    assert!(
        err.contains("got none"),
        "error must report the omitted model type as 'none', got: {err}"
    );
}

#[test]
fn nvidia_recipe_options_rejects_gemma4_moe() {
    // The nvidia class-map keys FFN via `.mlp.{gate,up,down}_proj`. A gemma4
    // MoE checkpoint (enable_moe_block=true, e.g. 26B-A4B) sanitizes its
    // experts to `experts.switch_glu.*` keys with no `.mlp.` infix, so they
    // fall through to bf16. Reject it as dense-only (config == requested so
    // the family gate passes and the dense-only guard is what fires).
    let err = validate_nvidia_recipe_options(
        Some("gemma4"),
        Some("gemma4"),
        true,
        None,
        false,
        None,
        None,
    )
    .expect_err("nvidia recipe must reject a gemma4 MoE checkpoint");
    assert!(
        err.contains("only dense gemma4"),
        "error must mention the dense-only gemma4 limit, got: {err}"
    );
}

#[test]
fn nvidia_recipe_options_rejects_family_mismatch() {
    // The recipe sanitizes with --model-type but the gate reads the config's
    // own type; if they name different families the wrong sanitizer runs and
    // emits a corrupt checkpoint. Reject both directions.
    let err = validate_nvidia_recipe_options(
        Some("gemma4"),
        Some("qwen3_5"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect_err("gemma4 config + qwen3_5 --model-type must be rejected");
    assert!(
        err.contains("different model family than the input config"),
        "error must mention the family mismatch, got: {err}"
    );
    let err = validate_nvidia_recipe_options(
        Some("qwen3_5"),
        Some("gemma4"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect_err("qwen3_5 config + gemma4 --model-type must be rejected");
    assert!(
        err.contains("different model family than the input config"),
        "error must mention the family mismatch, got: {err}"
    );
}

#[test]
fn nvfp4_recipe_rejects_all_mixed_variants() {
    // `nvidia` joins the mixed_* recipes as an nvfp4-incompatible recipe:
    // it is an MXFP4 format map with no NVFP4 tensor-class exclusions.
    for recipe in ["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6", "nvidia"] {
        assert!(
            validate_nvfp4_recipe(recipe).is_err(),
            "{recipe} must be rejected under --q-mode nvfp4"
        );
    }
}

#[test]
fn nvfp4_no_recipe_error_names_supported_recipes() {
    // Error must point users at the two valid recipes so the recovery
    // path is obvious. If a future recipe joins the allowlist, update
    // both the error and this assertion.
    assert!(
        NVFP4_NO_RECIPE_ERROR.contains("qwen3_5"),
        "error must mention 'qwen3_5' as the no-imatrix recipe, got: {NVFP4_NO_RECIPE_ERROR}"
    );
    assert!(
        NVFP4_NO_RECIPE_ERROR.contains("unsloth"),
        "error must mention 'unsloth' and its calibrated/fixed-map path, got: {NVFP4_NO_RECIPE_ERROR}"
    );
}

#[test]
fn nvfp4_no_recipe_error_names_sensitive_tensors() {
    // The error names the high-KLD tensors the legacy path would
    // corrupt so the user can correlate output garbage with the bug.
    for needle in [
        "linear_attn.out_proj",
        "self_attn.o_proj",
        "down_proj",
        "in_proj_qkv",
    ] {
        assert!(
            NVFP4_NO_RECIPE_ERROR.contains(needle),
            "error must name the sensitive tensor '{needle}', got: {NVFP4_NO_RECIPE_ERROR}"
        );
    }
}

#[test]
fn sym8_recipe_error_names_bypassed_guards_and_recovery() {
    // The error must name the guard classes the recipe path bypasses so
    // the failure is self-explaining, and both recovery paths (sym8
    // without a recipe, or a recipe with affine/nvfp4).
    for needle in [
        "eligibility",
        "forced-affine",
        "coherence",
        "without a recipe",
        "affine",
        "nvfp4",
    ] {
        assert!(
            SYM8_RECIPE_ERROR.contains(needle),
            "error must mention '{needle}', got: {SYM8_RECIPE_ERROR}"
        );
    }
}

/// sym8 is legacy-path-only: a recipe predicate bypasses the sym8
/// eligibility/forced-affine/exclusion/coherence guards, so the actual
/// call path (`quantize_weights_with_recipe_pub`, the seam every recipe
/// caller funnels through) must fail loud BEFORE any tensor work.
#[test]
fn sym8_with_recipe_predicate_fails_loud_before_tensor_work() {
    let n = 8i64;
    let k = 64i64;
    let key = "model.layers.0.self_attn.q_proj.weight";
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        key.into(),
        MxArray::random_normal(&[n, k], 0.0, 0.02, Some(DType::Float32)).unwrap(),
    );

    let predicate = const_predicate(QuantDecision::Default);
    let err = quantize_weights_with_recipe_pub(&mut weights, 8, 64, "sym8", &*predicate, false)
        .expect_err("sym8 + recipe predicate must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains(SYM8_RECIPE_ERROR),
        "error must carry SYM8_RECIPE_ERROR, got: {msg}"
    );

    // No tensor work happened: the float weight is untouched and no
    // quant sidecars were emitted.
    assert_eq!(weights.len(), 1, "weights map must be untouched");
    assert_eq!(
        weights[key].dtype().unwrap(),
        DType::Float32,
        "weight must stay unquantized float"
    );
}

// ── apply_nvfp4_upgrade tests ────────────────────────────────────────────
//
// NVFP4 only promotes 4-bit decisions and uses `group_size = 16`. The
// affine-only-key and router-gate exclusions must match `apply_mxfp_upgrade`
// exactly so future tensors stay consistent across modes.

#[test]
fn apply_nvfp4_upgrade_passes_through_skip() {
    let wrapped = apply_nvfp4_upgrade(const_predicate(QuantDecision::Skip));
    assert_eq!(wrapped("model.embed_tokens.weight"), QuantDecision::Skip);
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Skip
    );
    assert_eq!(wrapped(""), QuantDecision::Skip);
}

#[test]
fn apply_nvfp4_upgrade_promotes_default_with_4_bits() {
    // Under `--q-mode nvfp4` the global default_bits is validated to be 4
    // upstream, so the Default arm unconditionally promotes to NVFP4.
    let wrapped = apply_nvfp4_upgrade(const_predicate(QuantDecision::Default));
    assert_eq!(
        wrapped("model.layers.0.mlp.up_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string(),
        }
    );
}

#[test]
fn apply_nvfp4_upgrade_upgrades_custom_4bit_to_nvfp4() {
    let wrapped = apply_nvfp4_upgrade(const_predicate(QuantDecision::Custom {
        bits: 4,
        group_size: 32,
        mode: "affine".to_string(),
    }));
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string(),
        }
    );
}

#[test]
fn apply_nvfp4_upgrade_preserves_custom_8bit() {
    // NVFP4 has no 8-bit variant: 8-bit Custom decisions pass through
    // unchanged (e.g. unsloth recipe's lm_head/router-gate 8-bit affine).
    let original = QuantDecision::Custom {
        bits: 8,
        group_size: 64,
        mode: "affine".to_string(),
    };
    let wrapped = apply_nvfp4_upgrade(const_predicate(original.clone()));
    assert_eq!(
        wrapped("model.layers.0.mlp.down_proj.weight"),
        original,
        "Custom 8-bit must pass through under NVFP4 upgrade"
    );
}

#[test]
fn apply_nvfp4_upgrade_preserves_custom_3bit_5bit_6bit() {
    for bits in [2, 3, 5, 6, 7] {
        let original = QuantDecision::Custom {
            bits,
            group_size: 64,
            mode: "affine".to_string(),
        };
        let wrapped = apply_nvfp4_upgrade(const_predicate(original.clone()));
        assert_eq!(
            wrapped("model.layers.0.mlp.down_proj.weight"),
            original,
            "Custom {{ bits: {bits}, .. }} should pass through unchanged under NVFP4",
        );
    }
}

#[test]
fn apply_nvfp4_upgrade_preserves_lm_head_decision() {
    // Dense Qwen3.5 lm_head loader is affine-only — must not be upgraded
    // to NVFP4.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_nvfp4_upgrade(inner);
    for key in ["lm_head.weight", "language_model.lm_head.weight"] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 4,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must not be upgraded to nvfp4"
        );
    }
}

#[test]
fn apply_nvfp4_upgrade_preserves_embed_tokens_decision() {
    // Gemma4 / others load `embed_tokens` through `Embedding::load_quantized`
    // which is affine-only. Also covers PLE `embed_tokens_per_layer` via
    // substring match.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_nvfp4_upgrade(inner);
    for key in [
        "embed_tokens.weight",
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "embed_tokens_per_layer.weight",
        "model.embed_tokens_per_layer.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 4,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must not be upgraded to nvfp4"
        );
    }
}

#[test]
fn apply_nvfp4_upgrade_preserves_router_proj_decision() {
    // Gemma4 MoE router uses affine-only `Linear::load_quantized`.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_nvfp4_upgrade(inner);
    assert_eq!(
        wrapped("language_model.model.layers.0.router.proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        },
        "router.proj must not be upgraded to nvfp4"
    );
}

#[test]
fn apply_nvfp4_upgrade_forces_affine_on_router_proj_default() {
    // When the recipe defers (Default) for an affine-only key like
    // Gemma4's router.proj, apply_nvfp4_upgrade must emit an explicit
    // 8-bit affine override — preserving Default would let it fall
    // through to the top-level `mode=nvfp4`, which the affine-only
    // loader rejects at load time. Regression test for the Gemma4
    // NVFP4 failure: "router.proj load: Non-affine FP mode Nvfp4 is
    // not supported; affine only".
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Default);
    let wrapped = apply_nvfp4_upgrade(inner);
    for key in [
        "language_model.model.layers.0.router.proj.weight",
        "language_model.lm_head.weight",
        "language_model.model.embed_tokens.weight",
        "embed_vision.embedding_projection.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{} must get explicit 8-bit affine, not Default",
            key
        );
    }
}

#[test]
fn apply_nvfp4_upgrade_preserves_embedding_projection_decision() {
    // Gemma4's `embed_vision.embedding_projection` loads through affine-
    // only `Linear::load_quantized` — must not be promoted.
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_key: &str| QuantDecision::Custom {
            bits: 4,
            group_size: 64,
            mode: "affine".to_string(),
        });
    let wrapped = apply_nvfp4_upgrade(inner);
    for key in [
        "embed_vision.embedding_projection.weight",
        "model.embed_vision.embedding_projection.weight",
        "language_model.model.embed_vision.embedding_projection.weight",
    ] {
        assert_eq!(
            wrapped(key),
            QuantDecision::Custom {
                bits: 4,
                group_size: 64,
                mode: "affine".to_string(),
            },
            "{key} must not be upgraded to nvfp4"
        );
    }
}

#[test]
fn apply_nvfp4_upgrade_forces_router_gate_to_affine() {
    // Router gates and `shared_expert_gate` must ALWAYS land at 8-bit
    // affine gs=64, even when the inner predicate returns Default or a
    // 4-bit Custom decision. NVFP4's FP4 micro-block scales would destroy
    // top-K routing precision (same rationale as MXFP8). This mirrors
    // `apply_mxfp_upgrade`'s router-gate forcing.
    for inner_decision in [
        QuantDecision::Default,
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "affine".to_string(),
        },
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        },
    ] {
        let wrapped = apply_nvfp4_upgrade(const_predicate(inner_decision.clone()));
        for key in [
            "model.layers.0.mlp.gate.weight",
            "language_model.model.layers.7.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
        ] {
            assert_eq!(
                wrapped(key),
                QuantDecision::Custom {
                    bits: 8,
                    group_size: 64,
                    mode: "affine".to_string(),
                },
                "{key} (inner = {inner_decision:?}) must be forced to 8-bit affine"
            );
        }
    }
}

#[test]
fn apply_nvfp4_upgrade_preserves_router_gate_skip_decision() {
    // If a recipe explicitly Skips router-gate quantization, preserve it
    // (mirrors `apply_mxfp_upgrade`).
    let wrapped = apply_nvfp4_upgrade(const_predicate(QuantDecision::Skip));
    assert_eq!(
        wrapped("model.layers.0.mlp.gate.weight"),
        QuantDecision::Skip,
    );
    assert_eq!(
        wrapped("model.layers.0.mlp.shared_expert_gate.weight"),
        QuantDecision::Skip,
    );
}

#[test]
fn apply_nvfp4_upgrade_threads_key_through_to_inner_predicate() {
    let inner: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> = Box::new(|key: &str| {
        if key.contains("q_proj") {
            QuantDecision::Custom {
                bits: 4,
                group_size: 32,
                mode: "affine".to_string(),
            }
        } else if key.contains("o_proj") {
            QuantDecision::Skip
        } else if key.contains("down_proj") {
            QuantDecision::Custom {
                bits: 8,
                group_size: 64,
                mode: "affine".to_string(),
            }
        } else {
            QuantDecision::Default
        }
    });
    let wrapped = apply_nvfp4_upgrade(inner);

    // 4-bit Custom → NVFP4.
    assert_eq!(
        wrapped("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string(),
        }
    );
    // Skip preserved.
    assert_eq!(
        wrapped("model.layers.0.self_attn.o_proj.weight"),
        QuantDecision::Skip
    );
    // 8-bit Custom preserved (no NVFP8 variant).
    assert_eq!(
        wrapped("model.layers.0.mlp.down_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
    // Default → NVFP4.
    assert_eq!(
        wrapped("model.layers.0.mlp.up_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string(),
        }
    );
}

/// Direct single-call `mlx_quantize` baseline for the tiled-quantize bit-
/// exactness tests. Returns `(packed, scales, biases?)` where packed is
/// always uint32, scales/biases dtypes depend on `mode`.
fn quantize_reference(
    array: &MxArray,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> (MxArray, MxArray, Option<MxArray>) {
    use std::ffi::CString;
    let mode_c = CString::new(mode).unwrap();
    let mut out_quantized: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_scales: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_biases: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_quantize(
            array.as_raw_ptr(),
            group_size,
            bits,
            mode_c.as_ptr(),
            &mut out_quantized,
            &mut out_scales,
            &mut out_biases,
        )
    };
    assert!(ok, "mlx_quantize reference call failed for mode {}", mode);
    let q_weight = MxArray::from_handle(out_quantized, "ref_quantize_weight").unwrap();
    let q_scales = MxArray::from_handle(out_scales, "ref_quantize_scales").unwrap();
    let q_biases = if out_biases.is_null() {
        None
    } else {
        Some(MxArray::from_handle(out_biases, "ref_quantize_biases").unwrap())
    };
    (q_weight, q_scales, q_biases)
}

fn assert_shape_eq(a: &MxArray, b: &MxArray, label: &str) {
    let sa: Vec<i64> = a.shape().unwrap().to_vec();
    let sb: Vec<i64> = b.shape().unwrap().to_vec();
    assert_eq!(sa, sb, "{label}: shape mismatch");
}

fn assert_uint32_bit_exact(a: &MxArray, b: &MxArray, label: &str) {
    assert_shape_eq(a, b, label);
    let va: Vec<u32> = a.to_uint32().unwrap().to_vec();
    let vb: Vec<u32> = b.to_uint32().unwrap().to_vec();
    assert_eq!(va.len(), vb.len(), "{label}: length mismatch");
    for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
        assert_eq!(x, y, "{label}: bit mismatch at index {i}: {x:#x} vs {y:#x}");
    }
}

fn assert_uint8_bit_exact(a: &MxArray, b: &MxArray, label: &str) {
    assert_shape_eq(a, b, label);
    let va = a.to_uint8().unwrap();
    let vb = b.to_uint8().unwrap();
    assert_eq!(va.len(), vb.len(), "{label}: length mismatch");
    for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
        assert_eq!(x, y, "{label}: byte mismatch at index {i}: {x} vs {y}");
    }
}

fn assert_float32_bit_exact(a: &MxArray, b: &MxArray, label: &str) {
    assert_shape_eq(a, b, label);
    let va: Vec<f32> = a.to_float32().unwrap().to_vec();
    let vb: Vec<f32> = b.to_float32().unwrap().to_vec();
    assert_eq!(va.len(), vb.len(), "{label}: length mismatch");
    for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: f32 bit mismatch at index {i}: {x} vs {y}"
        );
    }
}

fn assert_bfloat16_bit_exact(a: &MxArray, b: &MxArray, label: &str) {
    assert_shape_eq(a, b, label);
    let va = a.to_uint16_native().unwrap();
    let vb = b.to_uint16_native().unwrap();
    assert_eq!(va, vb, "{label}: BF16 payload mismatch");
}

#[test]
fn quantize_with_optional_tiling_passthrough_for_2d() {
    use std::ffi::CString;
    // 2D input — must NOT tile, just delegate to mlx_quantize.
    let w = MxArray::random_normal(&[64, 128], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let mode_c = CString::new("affine").unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&w, 64, 4, mode_c.as_c_str(), "test.2d.weight").unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 64, 4, "affine");
    assert_uint32_bit_exact(&packed, &packed_ref, "affine-2d packed");
    assert_float32_bit_exact(&scales, &scales_ref, "affine-2d scales");
    assert!(biases.is_some() && biases_ref.is_some());
    assert_float32_bit_exact(
        biases.as_ref().unwrap(),
        biases_ref.as_ref().unwrap(),
        "affine-2d biases",
    );
}

#[test]
fn quantize_with_optional_tiling_passthrough_for_small_3d() {
    use std::ffi::CString;
    // 3D but leading dim below threshold — must NOT tile.
    let w = MxArray::random_normal(&[8, 32, 64], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let mode_c = CString::new("affine").unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&w, 64, 4, mode_c.as_c_str(), "test.small3d.weight").unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 64, 4, "affine");
    assert_uint32_bit_exact(&packed, &packed_ref, "affine-small3d packed");
    assert_float32_bit_exact(&scales, &scales_ref, "affine-small3d scales");
    assert_float32_bit_exact(
        biases.as_ref().unwrap(),
        biases_ref.as_ref().unwrap(),
        "affine-small3d biases",
    );
}

#[test]
fn quantize_with_optional_tiling_bit_exact_affine_4bit() {
    use std::ffi::CString;
    // [64, 32, 64] = 131072 elems, leading dim 64 >= threshold 32.
    // Tiles into 2 chunks of 32.
    let w = MxArray::random_normal(&[64, 32, 64], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let mode_c = CString::new("affine").unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&w, 64, 4, mode_c.as_c_str(), "test.tile.affine4.weight")
            .unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 64, 4, "affine");
    assert_uint32_bit_exact(&packed, &packed_ref, "tiled affine-4bit packed");
    assert_float32_bit_exact(&scales, &scales_ref, "tiled affine-4bit scales");
    assert!(biases.is_some() && biases_ref.is_some());
    assert_float32_bit_exact(
        biases.as_ref().unwrap(),
        biases_ref.as_ref().unwrap(),
        "tiled affine-4bit biases",
    );
}

#[test]
fn quantize_with_optional_tiling_bit_exact_mxfp8() {
    use std::ffi::CString;
    // mxfp8 requires bits=8 and group_size=32.
    let w = MxArray::random_normal(&[64, 32, 64], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let mode_c = CString::new("mxfp8").unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&w, 32, 8, mode_c.as_c_str(), "test.tile.mxfp8.weight")
            .unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 32, 8, "mxfp8");
    assert_uint32_bit_exact(&packed, &packed_ref, "tiled mxfp8 packed");
    assert_uint8_bit_exact(&scales, &scales_ref, "tiled mxfp8 scales");
    assert!(biases.is_none() && biases_ref.is_none());
}

#[test]
fn quantize_with_optional_tiling_bit_exact_mxfp4() {
    use std::ffi::CString;
    // mxfp4 requires bits=4 and group_size=32.
    let w = MxArray::random_normal(&[64, 32, 64], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let mode_c = CString::new("mxfp4").unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&w, 32, 4, mode_c.as_c_str(), "test.tile.mxfp4.weight")
            .unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 32, 4, "mxfp4");
    assert_uint32_bit_exact(&packed, &packed_ref, "tiled mxfp4 packed");
    assert_uint8_bit_exact(&scales, &scales_ref, "tiled mxfp4 scales");
    assert!(biases.is_none() && biases_ref.is_none());
}

/// Refuse a bit-identity fixture that straddles the f32 subnormal band.
///
/// These fixtures are compared against `mlx_quantize`, whose Metal kernel is
/// flush-to-zero, so a subnormal element makes the expected bytes a property
/// of the GPU rather than of the format — MLX's own CPU path gives a third
/// answer. Worse, `astype` runs on the default device, so a machine whose
/// Metal flushes destroys the evidence while BUILDING the fixture and the
/// gate passes for the wrong reason. That is exactly how an MXFP4 mismatch
/// reached CI while passing locally.
///
/// A subnormal is safe only where the whole block encodes to scale byte 0,
/// because both encoders then write 32 zero codes and cannot disagree.
/// `element_max` is the format's top magnitude — the divisor that turns a
/// block amax into its scale (6 for E2M1, 448 for E4M3).
fn assert_no_subnormal_under_a_normal_scale(rows: &[f32], element_max: f32, label: &str) {
    for (index, block) in rows.as_chunks::<32>().0.iter().enumerate() {
        let amax = block.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let subnormal_free = block
            .iter()
            .all(|v| *v == 0.0 || v.abs() >= f32::MIN_POSITIVE);
        assert!(
            subnormal_free || amax / element_max < f32::MIN_POSITIVE,
            "{label} boundary block {index} holds an f32 subnormal under a \
             nonzero scale byte: mlx_quantize's answer there is a GPU \
             flush-to-zero artifact, not a fixed target to be identical to"
        );
    }
}

/// A BF16 tensor built to sit on every boundary the MXFP4 encoder has to
/// agree with MLX about: an all-zero block, a block whose `amax / 6` is
/// exactly a power of two, the seven E2M1 midpoints (which `fp4.h` and
/// MLX's CPU fallback round in opposite directions), and a negative zero.
fn mxfp4_boundary_tensor() -> MxArray {
    // Every value here is exact in BF16: the ladder points have at most
    // three mantissa bits and the scales are powers of two.
    const TIES: [f32; 8] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0];
    let mut rows: Vec<f32> = Vec::new();

    rows.extend(std::iter::repeat_n(0.0f32, 32));

    // amax = 6 * 2^-3, so the block scale is exactly 2^-3 and the ladder
    // points land on the tie thresholds after the division.
    for scale_exp in [-3i32, 5, -20] {
        let scale = (scale_exp as f32).exp2();
        for value in TIES {
            rows.push(value * scale);
            rows.push(-value * scale);
        }
        rows.push(-0.0);
        rows.push(0.0);
        rows.extend(std::iter::repeat_n(0.125 * scale, 14));
    }

    // The E8M0 underflow boundary. `amax / 6` at 2^-126 is the smallest
    // normal f32 and gets byte 1; below that it is subnormal, Metal flushes
    // it, and the kernel's `scale == 0` branch writes 32 zero codes under
    // byte 0 instead of dividing by 2^-127 — signed ones since upstream
    // 02adf7b21.
    //
    // Every element here stays at or above its block scale, i.e. out of the
    // f32 subnormal range. An element BELOW the scale is a subnormal, and
    // there `mlx_quantize` is not a fixed target to be identical to: its
    // Metal kernel reads a flushed -0.0 and writes the zero code, its CPU
    // path writes a third answer, and which one a machine produces is a
    // property of the GPU rather than of MXFP4. The band is narrow —
    // `amax` within about 1.5 binades above 6*2^-126 — and the codes it
    // covers are asserted device-free in `mxfp4_weight`'s own tests.
    for target_exp in [-126i32, -127, -131] {
        let amax = 6.0f32 * (target_exp as f32).exp2();
        rows.push(amax);
        rows.push(-amax);
        for k in 0..30u32 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            rows.push(sign * amax * (1.0f32 / 6.0 + (k / 2) as f32 / 45.0));
        }
    }

    // Sweep the block maximum across a whole binade so `amax / 6` crosses
    // the sqrt(2) point where MLX's rounding flips the exponent. BF16
    // resolves 256 steps per binade; 64 of them is a dense enough walk.
    for step in 0..64u32 {
        let amax = 1.0f32 + step as f32 / 64.0;
        rows.push(amax);
        rows.push(-amax);
        for k in 0..30u32 {
            rows.push(amax * (k as f32 / 31.0 - 0.5));
        }
    }
    assert_no_subnormal_under_a_normal_scale(&rows, 6.0, "mxfp4");
    let rows_len = rows.len() as i64 / 32;
    MxArray::from_float32(&rows, &[rows_len, 32])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

/// The gate for the in-tree MXFP4 encoder: its `#[cfg(test)]` reference —
/// the shipping encoder with the search replaced by MLX's round-up rule
/// (upstream 02adf7b21) and nothing else — has to write what
/// `mlx_quantize` writes, byte for byte. That is what makes "the search is
/// the only difference from MLX" a measured claim.
#[test]
fn mxfp4_round_up_reference_is_bit_identical_to_mlx_quantize() {
    let w = mxfp4_boundary_tensor();
    w.eval();
    let (packed, scales) = mlx_core::quant::mxfp4_weight::quantize_mxfp4_mlx_round_up(
        &w,
        "test.mxfp4.boundary.weight",
    )
    .unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 32, 4, "mxfp4");
    assert!(biases_ref.is_none(), "mxfp4 must not emit biases");
    assert_uint8_bit_exact(&scales, &scales_ref, "mxfp4 boundary scales");
    assert_uint32_bit_exact(&packed, &packed_ref, "mxfp4 boundary packed");
}

/// Bit-identity has to survive a tensor with a real weight distribution,
/// not only the hand-picked boundaries — and the chunked path has to give
/// the same bytes as a single-shot encode.
#[test]
fn mxfp4_round_up_reference_is_bit_identical_on_a_random_tensor() {
    for shape in [vec![512i64, 256], vec![48, 32, 64]] {
        let w = MxArray::random_normal(&shape, 0.0, 0.02, Some(DType::Float32))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        w.eval();
        let (packed, scales) = mlx_core::quant::mxfp4_weight::quantize_mxfp4_mlx_round_up(
            &w,
            "test.mxfp4.random.weight",
        )
        .unwrap();
        let (packed_ref, scales_ref, _) = quantize_reference(&w, 32, 4, "mxfp4");
        assert_uint8_bit_exact(&scales, &scales_ref, "mxfp4 random scales");
        assert_uint32_bit_exact(&packed, &packed_ref, "mxfp4 random packed");
    }
}

/// Same weights, same bytes, whether the encoder read the tensor in one
/// host copy or several. Chunking is what keeps a 3-D expert stack off the
/// heap, so it must not change the output.
#[test]
fn mxfp4_chunking_does_not_change_the_emitted_bytes() {
    let w = MxArray::random_normal(&[2048, 4096], 0.0, 0.02, Some(DType::Float32))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    w.eval();
    // 2048 x 4096 f32 is 32 MiB, so the encoder's budget splits it.
    let (packed, scales) =
        mlx_core::quant::mxfp4_weight::quantize_mxfp4(&w, "test.mxfp4.chunked.weight").unwrap();
    let half = w.slice_axis(0, 0, 1024).unwrap();
    let rest = w.slice_axis(0, 1024, 2048).unwrap();
    let (packed_a, scales_a) =
        mlx_core::quant::mxfp4_weight::quantize_mxfp4(&half, "half").unwrap();
    let (packed_b, scales_b) =
        mlx_core::quant::mxfp4_weight::quantize_mxfp4(&rest, "rest").unwrap();
    let joined_packed = MxArray::concatenate_many(vec![&packed_a, &packed_b], Some(0)).unwrap();
    let joined_scales = MxArray::concatenate_many(vec![&scales_a, &scales_b], Some(0)).unwrap();
    assert_uint32_bit_exact(&packed, &joined_packed, "chunked mxfp4 packed");
    assert_uint8_bit_exact(&scales, &joined_scales, "chunked mxfp4 scales");
}

/// Dequantized relative error, so the search can be shown to beat MLX's
/// rounding rather than merely differ from it.
fn mxfp4_relative_error(source: &MxArray, packed: &MxArray, scales: &MxArray) -> f64 {
    let mode_c = std::ffi::CString::new("mxfp4").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            32,
            4,
            0, // out_dtype = float32
            mode_c.as_ptr(),
        )
    };
    assert!(!handle.is_null(), "mlx_dequantize for mxfp4 failed");
    let dequantized = MxArray::from_handle(handle, "mxfp4_dequant").unwrap();
    let a: Vec<f32> = source
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let b: Vec<f32> = dequantized.to_float32().unwrap().to_vec();
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        num += ((*y - *x) as f64).powi(2);
        den += (*x as f64).powi(2);
    }
    (num / den).sqrt()
}

/// The reason the encoder exists: picking the better of the two E8M0
/// exponents per block has to lower the error, and it has to do it by
/// letting some blocks clip rather than by never clipping.
#[test]
fn mxfp4_search_beats_mlx_rounding() {
    let w = MxArray::random_normal(&[1024, 512], 0.0, 0.02, Some(DType::Float32))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    w.eval();
    let (packed_off, scales_off) =
        mlx_core::quant::mxfp4_weight::quantize_mxfp4_mlx_rounded(&w, "off").unwrap();
    let (packed_on, scales_on) = mlx_core::quant::mxfp4_weight::quantize_mxfp4(&w, "on").unwrap();
    let off = mxfp4_relative_error(&w, &packed_off, &scales_off);
    let on = mxfp4_relative_error(&w, &packed_on, &scales_on);
    assert!(
        on < off,
        "search must lower the error, got {on:.6} against {off:.6}"
    );

    // The win comes from moving blocks, not from a wholesale shift: some
    // scale bytes must change and some must not.
    let a = scales_off.to_uint8().unwrap();
    let b = scales_on.to_uint8().unwrap();
    let moved = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
    assert!(
        moved > a.len() / 20 && moved < a.len() * 19 / 20,
        "expected a mixed split, {moved} of {} scale bytes moved",
        a.len()
    );
}

/// Bit-identity against a checkpoint MLX actually wrote, not a synthetic
/// distribution. Skipped unless `MLX_TEST_MODEL_CACHE_DIR` points at a
/// model cache holding `qwen3.5-0.8b`.
#[test]
#[ignore = "requires a local model cache; set MLX_TEST_MODEL_CACHE_DIR and run with --ignored"]
fn mxfp4_round_up_reference_is_bit_identical_on_a_real_ffn_tensor() {
    let cache = std::env::var("MLX_TEST_MODEL_CACHE_DIR")
        .expect("MLX_TEST_MODEL_CACHE_DIR must point at a model cache");
    let dir = std::path::Path::new(&cache).join("qwen3.5-0.8b");
    let shard = dir.join("model.safetensors-00001-of-00001.safetensors");
    assert!(
        shard.exists(),
        "{} is not present in the model cache",
        shard.display()
    );
    let tensors = mlx_core::utils::safetensors::load_safetensors_lazy(&shard).unwrap();
    let mut checked = 0;
    for suffix in ["gate_proj", "up_proj", "down_proj"] {
        for layer in [0usize, 7, 15] {
            let key = format!("model.language_model.layers.{layer}.mlp.{suffix}.weight");
            let Some(w) = tensors.get(&key) else {
                continue;
            };
            w.eval();
            let (packed, scales) =
                mlx_core::quant::mxfp4_weight::quantize_mxfp4_mlx_round_up(w, &key).unwrap();
            let (packed_ref, scales_ref, _) = quantize_reference(w, 32, 4, "mxfp4");
            assert_uint8_bit_exact(&scales, &scales_ref, &format!("{key} scales"));
            assert_uint32_bit_exact(&packed, &packed_ref, &format!("{key} packed"));
            let off = mxfp4_relative_error(w, &packed_ref, &scales_ref);
            let (packed_on, scales_on) =
                mlx_core::quant::mxfp4_weight::quantize_mxfp4(w, &key).unwrap();
            let on = mxfp4_relative_error(w, &packed_on, &scales_on);
            eprintln!(
                "{key}: bit-identical; rel.err {:.4}% -> {:.4}%",
                100.0 * off,
                100.0 * on
            );
            assert!(on < off, "{key}: search must lower the error");
            checked += 1;
            mlx_core::array::memory::synchronize_and_clear_cache();
        }
    }
    assert!(checked > 0, "no FFN tensor matched — key spelling changed");
}

/// A BF16 tensor built to sit on every boundary the MXFP8 encoder has to
/// agree with MLX about: an all-zero block, a block whose `amax / 448` is
/// exactly a power of two, E4M3's normal and subnormal round-half-to-even
/// midpoints, the top code where the cast saturates, and a negative zero.
fn mxfp8_boundary_tensor() -> MxArray {
    // Every value here is exact in BF16: E4M3's grid points carry three
    // mantissa bits, their midpoints four, and the scales are powers of two.
    const BOUNDARIES: [f32; 32] = [
        448.0,  // top code, and the value the cast saturates at
        432.0,  // midpoint 416 <-> 448, ties to the even 448
        416.0,  // exact
        400.0,  // midpoint 384 <-> 416, ties to the even 384
        256.0,  // binade floor
        248.0,  // midpoint 240 <-> 256, ties to the even 256
        1.0,    // E4M3 exponent 0
        1.0625, // midpoint 1.0 <-> 1.125, ties to the even 1.0
        1.1875, // midpoint 1.125 <-> 1.25, ties to the even 1.25
        // The subnormal band, written as multiples of E4M3's 2^-9 step.
        0.015625,    // 2^-6, the smallest normal
        8.5 / 512.0, // midpoint 2^-6 <-> 2^-6 * 1.125, ties to the even 2^-6
        7.0 / 512.0, // the largest subnormal
        7.5 / 512.0, // subnormal <-> normal midpoint, ties to the even 2^-6
        1.0 / 512.0, // one step
        0.5 / 512.0, // half a step, ties to zero
        1.5 / 512.0, // 1.5 steps, ties to the even 2
        2.5 / 512.0, // 2.5 steps, ties to the even 2
        3.5 / 512.0, // 3.5 steps, ties to the even 4
        -448.0,
        -432.0,
        -1.0625,
        -7.5 / 512.0,
        -0.5 / 512.0,
        -0.0,
        0.0,
        2.0,
        4.0,
        8.0,
        0.5,
        0.25,
        0.125,
        0.0625,
    ];

    let mut rows: Vec<f32> = Vec::new();
    rows.extend(std::iter::repeat_n(0.0f32, 32));

    // The E8M0 underflow boundary, which decides whether the block is
    // written at all. `amax / 448` at 2^-126 is the smallest normal f32 and
    // gets byte 1; one binade below it is subnormal, which Metal flushes,
    // so the kernel takes its `scale == 0` branch and writes 32 zero codes
    // under byte 0 — signed ones since upstream 02adf7b21. A real Qwen3.5
    // GDN `in_proj_qkv` has 448 such blocks.
    for target_exp in [-126i32, -127, -131] {
        let amax = 448.0f32 * (target_exp as f32).exp2();
        rows.push(amax);
        rows.push(-amax);
        for k in 0..30u32 {
            rows.push(amax * (k as f32 / 31.0 - 0.5));
        }
    }

    // amax = 448 * 2^k, so the block scale is exactly 2^k and every value
    // above lands on its intended grid point after the division.
    for scale_exp in [0i32, -8, 12, -30] {
        let scale = (scale_exp as f32).exp2();
        rows.extend(BOUNDARIES.iter().map(|value| value * scale));
    }

    // Sweep the block maximum across a whole binade so `amax / 448` crosses
    // the sqrt(2) point where MLX's rounding flips the exponent, and the
    // power-of-two point where the ceiling stops adding one. BF16 resolves
    // 256 steps per binade; 64 of them is a dense enough walk.
    for step in 0..64u32 {
        let amax = 448.0f32 * (1.0 + step as f32 / 64.0);
        rows.push(amax);
        rows.push(-amax);
        for k in 0..30u32 {
            rows.push(amax * (k as f32 / 31.0 - 0.5));
        }
    }
    assert_no_subnormal_under_a_normal_scale(&rows, 448.0, "mxfp8");
    let rows_len = rows.len() as i64 / 32;
    MxArray::from_float32(&rows, &[rows_len, 32])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn scale_bytes(weights: &HashMap<String, MxArray>, key: &str) -> Vec<u8> {
    let scales = weights.get(key).expect("scales tensor");
    scales.eval();
    scales.to_uint8().expect("to_uint8")
}

/// Every other test in this module calls the in-tree encoders directly, so
/// shipping the dispatch arm wired to `mlx_quantize` — or to the wrong mode
/// — would be invisible. This drives `quantize_weights_inner` itself and
/// pins BOTH halves of what it emits — the packed body and the `.scales`
/// sidecar — TO the tuned encoder and AWAY from MLX's rounded one. Both
/// halves: an arm that took the tuned block scales but MLX's nibbles would
/// satisfy a scales-only assertion and ship a checkpoint that dequantizes
/// to neither encoder's output.
#[test]
fn quantize_dispatch_uses_the_tuned_mx_encoders() {
    for (mode, bits, tensor) in [
        ("mxfp8", 8, mxfp8_boundary_tensor()),
        ("mxfp4", 4, mxfp4_boundary_tensor()),
    ] {
        let key = "model.layers.0.mlp.gate_proj.weight".to_string();
        let mode_owned = mode.to_string();
        let predicate = Box::new(move |_: &str| QuantDecision::Custom {
            bits,
            group_size: 32,
            mode: mode_owned.clone(),
        }) as Box<dyn Fn(&str) -> QuantDecision + Send + Sync>;
        let classes = classes_from_predicate(predicate, bits, 32, mode);

        let mut weights: HashMap<String, MxArray> = HashMap::new();
        weights.insert(key.clone(), tensor.clone());
        quantize_weights_with_recipe_pub(
            &mut weights,
            classes.bits,
            classes.group_size,
            mode,
            classes.predicate.as_deref().expect("predicate"),
            false,
        )
        .expect("quantize");
        let prefix = key.strip_suffix(".weight").expect("weight suffix");
        let emitted_scales = scale_bytes(&weights, &format!("{prefix}.scales"));
        let emitted_packed = weights.get(&key).expect("packed body").clone();

        tensor.eval();
        let (tuned, mlx_rounded) = if mode == "mxfp8" {
            (
                mlx_core::quant::mxfp8_weight::quantize_mxfp8(&tensor, "tuned").unwrap(),
                mlx_core::quant::mxfp8_weight::quantize_mxfp8_mlx_rounded(&tensor, "mlx").unwrap(),
            )
        } else {
            (
                mlx_core::quant::mxfp4_weight::quantize_mxfp4(&tensor, "tuned").unwrap(),
                mlx_core::quant::mxfp4_weight::quantize_mxfp4_mlx_rounded(&tensor, "mlx").unwrap(),
            )
        };
        let (tuned_packed, tuned_scales) = tuned;
        let (rounded_packed, rounded_scales) = mlx_rounded;
        for array in [
            &tuned_packed,
            &tuned_scales,
            &rounded_packed,
            &rounded_scales,
        ] {
            array.eval();
        }
        let tuned_scales_bytes = tuned_scales.to_uint8().expect("to_uint8");
        let rounded_scales_bytes = rounded_scales.to_uint8().expect("to_uint8");
        // Load-bearing: without it, a tuned encoder that had silently become
        // the rounded one would still satisfy the assertions below.
        assert_ne!(
            tuned_scales_bytes, rounded_scales_bytes,
            "the {mode} fixture must be one the two encoders disagree on, or the assertions \
             below prove nothing"
        );
        assert_eq!(
            emitted_scales, tuned_scales_bytes,
            "the {mode} dispatch arm must emit the tuned encoder's block scales"
        );
        assert_uint32_bit_exact(
            &emitted_packed,
            &tuned_packed,
            &format!("{mode} dispatch arm packed body"),
        );
    }
}

/// The gate for the in-tree MXFP8 encoder: since upstream 02adf7b21 MLX
/// rounds the E8M0 scale up, the same rule as the shipping ceiling, so its
/// `#[cfg(test)]` reference — the shipping encoder plus MLX's signed zero
/// codes in byte-0 blocks and nothing else — has to write what
/// `mlx_quantize` writes, byte for byte.
#[test]
fn mxfp8_round_up_reference_is_bit_identical_to_mlx_quantize() {
    let w = mxfp8_boundary_tensor();
    w.eval();
    let (packed, scales) = mlx_core::quant::mxfp8_weight::quantize_mxfp8_mlx_round_up(
        &w,
        "test.mxfp8.boundary.weight",
    )
    .unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 32, 8, "mxfp8");
    assert!(biases_ref.is_none(), "mxfp8 must not emit biases");
    assert_uint8_bit_exact(&scales, &scales_ref, "mxfp8 boundary scales");
    assert_uint32_bit_exact(&packed, &packed_ref, "mxfp8 boundary packed");
}

/// Bit-identity has to survive a real weight distribution, not only the
/// hand-picked boundaries — and the chunked path has to give the same bytes
/// as a single-shot encode.
#[test]
fn mxfp8_round_up_reference_is_bit_identical_on_a_random_tensor() {
    for shape in [vec![512i64, 256], vec![48, 32, 64]] {
        let w = MxArray::random_normal(&shape, 0.0, 0.02, Some(DType::Float32))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        w.eval();
        let (packed, scales) = mlx_core::quant::mxfp8_weight::quantize_mxfp8_mlx_round_up(
            &w,
            "test.mxfp8.random.weight",
        )
        .unwrap();
        let (packed_ref, scales_ref, _) = quantize_reference(&w, 32, 8, "mxfp8");
        assert_uint8_bit_exact(&scales, &scales_ref, "mxfp8 random scales");
        assert_uint32_bit_exact(&packed, &packed_ref, "mxfp8 random packed");
    }
}

/// Same weights, same bytes, whether the encoder read the tensor in one
/// host copy or several. Chunking is what keeps a 3-D expert stack off the
/// heap, so it must not change the output.
#[test]
fn mxfp8_chunking_does_not_change_the_emitted_bytes() {
    let w = MxArray::random_normal(&[2048, 4096], 0.0, 0.02, Some(DType::Float32))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    w.eval();
    // 2048 x 4096 f32 is 32 MiB, so the encoder's budget splits it.
    let (packed, scales) =
        mlx_core::quant::mxfp8_weight::quantize_mxfp8(&w, "test.mxfp8.chunked.weight").unwrap();
    let half = w.slice_axis(0, 0, 1024).unwrap();
    let rest = w.slice_axis(0, 1024, 2048).unwrap();
    let (packed_a, scales_a) =
        mlx_core::quant::mxfp8_weight::quantize_mxfp8(&half, "half").unwrap();
    let (packed_b, scales_b) =
        mlx_core::quant::mxfp8_weight::quantize_mxfp8(&rest, "rest").unwrap();
    let joined_packed = MxArray::concatenate_many(vec![&packed_a, &packed_b], Some(0)).unwrap();
    let joined_scales = MxArray::concatenate_many(vec![&scales_a, &scales_b], Some(0)).unwrap();
    assert_uint32_bit_exact(&packed, &joined_packed, "chunked mxfp8 packed");
    assert_uint8_bit_exact(&scales, &joined_scales, "chunked mxfp8 scales");
}

/// Dequantized relative error, so the ceiling can be shown to beat MLX's
/// rounding rather than merely differ from it.
fn mxfp8_relative_error(source: &MxArray, packed: &MxArray, scales: &MxArray) -> f64 {
    let mode_c = std::ffi::CString::new("mxfp8").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            32,
            8,
            0, // out_dtype = float32
            mode_c.as_ptr(),
        )
    };
    assert!(!handle.is_null(), "mlx_dequantize for mxfp8 failed");
    let dequantized = MxArray::from_handle(handle, "mxfp8_dequant").unwrap();
    let a: Vec<f32> = source
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let b: Vec<f32> = dequantized.to_float32().unwrap().to_vec();
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        num += ((*y - *x) as f64).powi(2);
        den += (*x as f64).powi(2);
    }
    (num / den).sqrt()
}

/// The reason the encoder exists: the ceiling has to cut the error by the
/// measured 2.5-3x, and it has to do it by moving roughly half the scale
/// bytes — the half MLX rounded down and saturated.
#[test]
fn mxfp8_ceiling_beats_mlx_rounding() {
    let w = MxArray::random_normal(&[1024, 512], 0.0, 0.02, Some(DType::Float32))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    w.eval();
    let (packed_off, scales_off) =
        mlx_core::quant::mxfp8_weight::quantize_mxfp8_mlx_rounded(&w, "off").unwrap();
    let (packed_on, scales_on) = mlx_core::quant::mxfp8_weight::quantize_mxfp8(&w, "on").unwrap();
    let off = mxfp8_relative_error(&w, &packed_off, &scales_off);
    let on = mxfp8_relative_error(&w, &packed_on, &scales_on);
    eprintln!(
        "mxfp8 synthetic: rel.err {:.4}% -> {:.4}% ({:.2}x)",
        100.0 * off,
        100.0 * on,
        off / on
    );
    // The win comes from the blocks MLX rounded down, so about half the
    // bytes move and about half do not.
    let a = scales_off.to_uint8().unwrap();
    let b = scales_on.to_uint8().unwrap();
    let moved = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
    eprintln!("mxfp8 synthetic: {moved} of {} scale bytes moved", a.len());
    assert!(
        on * 1.7 < off,
        "the ceiling must cut the error by well over a third, got {on:.6} against {off:.6}"
    );
    assert!(
        moved > a.len() * 3 / 10 && moved < a.len() * 7 / 10,
        "expected about half the scale bytes to move, {moved} of {} did",
        a.len()
    );
    // Every byte that moved went up by exactly one exponent, never down.
    for (x, y) in a.iter().zip(b.iter()) {
        assert!(y == x || *y == x.wrapping_add(1), "{x} -> {y}");
    }
}

/// Why the encoder takes the ceiling instead of running MXFP4's two-
/// candidate search: at eight bits the search finds nothing the ceiling did
/// not already have. Kept as a measurement so the claim cannot go stale.
#[test]
fn mxfp8_ceil_is_not_beaten_by_the_two_candidate_search() {
    let w = MxArray::random_normal(&[2048, 1024], 0.0, 0.02, Some(DType::Float32))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    w.eval();
    let (packed_ceil, scales_ceil) =
        mlx_core::quant::mxfp8_weight::quantize_mxfp8(&w, "ceil").unwrap();
    let (packed_search, scales_search) =
        mlx_core::quant::mxfp8_weight::quantize_mxfp8_best_of_two(&w, "search").unwrap();
    let ceil = mxfp8_relative_error(&w, &packed_ceil, &scales_ceil);
    let search = mxfp8_relative_error(&w, &packed_search, &scales_search);
    let a = scales_ceil.to_uint8().unwrap();
    let b = scales_search.to_uint8().unwrap();
    let differing = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
    eprintln!(
        "mxfp8 ceil {:.6}% vs best-of-two {:.6}%; the search preferred the other \
         candidate on {}/{} blocks",
        100.0 * ceil,
        100.0 * search,
        differing,
        a.len()
    );
    // The search is a per-block minimum over a set that contains the
    // ceiling, so it can never be worse; the point is that it is not
    // better by anything worth 2x the encode.
    assert!(search <= ceil * (1.0 + 1e-12));
    assert!(
        ceil < search * 1.0005,
        "the search beat the ceiling by more than 0.05%: {ceil:.8} against {search:.8}"
    );
}

/// Bit-identity against a checkpoint MLX actually wrote, on the tensor
/// classes the fixed MXFP map routes to MXFP8 — attention q/k/v/o and the
/// GDN projections. Skipped unless `MLX_TEST_MODEL_CACHE_DIR` points at a
/// model cache holding `qwen3.5-0.8b`.
#[test]
#[ignore = "requires a local model cache; set MLX_TEST_MODEL_CACHE_DIR and run with --ignored"]
fn mxfp8_round_up_reference_is_bit_identical_on_real_checkpoint_tensors() {
    let cache = std::env::var("MLX_TEST_MODEL_CACHE_DIR")
        .expect("MLX_TEST_MODEL_CACHE_DIR must point at a model cache");
    let dir = std::path::Path::new(&cache).join("qwen3.5-0.8b");
    let shard = dir.join("model.safetensors-00001-of-00001.safetensors");
    assert!(
        shard.exists(),
        "{} is not present in the model cache",
        shard.display()
    );
    let tensors = mlx_core::utils::safetensors::load_safetensors_lazy(&shard).unwrap();
    // Layers 3/7/11/... are attention; the rest carry the GDN projections.
    let keys: Vec<String> = [
        (0usize, "linear_attn.in_proj_qkv"),
        (0, "linear_attn.in_proj_z"),
        (0, "linear_attn.out_proj"),
        (5, "linear_attn.in_proj_qkv"),
        (13, "linear_attn.out_proj"),
        (3, "self_attn.q_proj"),
        (3, "self_attn.k_proj"),
        (3, "self_attn.v_proj"),
        (3, "self_attn.o_proj"),
        (11, "self_attn.q_proj"),
        (11, "self_attn.o_proj"),
    ]
    .iter()
    .map(|(layer, suffix)| format!("model.language_model.layers.{layer}.{suffix}.weight"))
    .collect();

    let mut checked = 0;
    for key in &keys {
        let Some(w) = tensors.get(key) else {
            continue;
        };
        w.eval();
        let (packed, scales) =
            mlx_core::quant::mxfp8_weight::quantize_mxfp8_mlx_round_up(w, key).unwrap();
        let (packed_ref, scales_ref, biases_ref) = quantize_reference(w, 32, 8, "mxfp8");
        assert!(biases_ref.is_none(), "mxfp8 must not emit biases");
        assert_uint8_bit_exact(&scales, &scales_ref, &format!("{key} scales"));
        assert_uint32_bit_exact(&packed, &packed_ref, &format!("{key} packed"));
        let (packed_on, scales_on) = mlx_core::quant::mxfp8_weight::quantize_mxfp8(w, key).unwrap();
        assert_uint8_bit_exact(&scales_on, &scales_ref, &format!("{key} shipping scales"));

        let (packed_off, scales_off) =
            mlx_core::quant::mxfp8_weight::quantize_mxfp8_mlx_rounded(w, key).unwrap();
        let off = mxfp8_relative_error(w, &packed_off, &scales_off);
        let on = mxfp8_relative_error(w, &packed_on, &scales_on);
        let (packed_search, scales_search) =
            mlx_core::quant::mxfp8_weight::quantize_mxfp8_best_of_two(w, key).unwrap();
        let searched = mxfp8_relative_error(w, &packed_search, &scales_search);
        let saturating = scales_off
            .to_uint8()
            .unwrap()
            .iter()
            .zip(scales_on.to_uint8().unwrap().iter())
            .filter(|(x, y)| x != y)
            .count();
        eprintln!(
            "{key}: bit-identical; rel.err {:.4}% -> {:.4}% (best-of-two {:.4}%), \
             {:.1}% of blocks saturated",
            100.0 * off,
            100.0 * on,
            100.0 * searched,
            100.0 * saturating as f64 / scales_on.to_uint8().unwrap().len() as f64
        );
        assert!(on * 2.0 < off, "{key}: the ceiling must halve the error");
        assert!(
            on < searched * 1.0005,
            "{key}: the search beat the ceiling by more than 0.05%"
        );
        checked += 1;
        mlx_core::array::memory::synchronize_and_clear_cache();
    }
    assert!(
        checked > 0,
        "no MXFP8-class tensor matched — key spelling changed"
    );
}

#[test]
fn quantize_with_optional_tiling_uneven_remainder() {
    use std::ffi::CString;
    // 80 experts → 32 + 32 + 16; remainder chunk must concat correctly.
    let w = MxArray::random_normal(&[80, 16, 64], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let mode_c = CString::new("affine").unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&w, 64, 8, mode_c.as_c_str(), "test.tile.uneven.weight")
            .unwrap();
    let (packed_ref, scales_ref, biases_ref) = quantize_reference(&w, 64, 8, "affine");
    assert_uint32_bit_exact(&packed, &packed_ref, "uneven affine packed");
    assert_float32_bit_exact(&scales, &scales_ref, "uneven affine scales");
    assert_float32_bit_exact(
        biases.as_ref().unwrap(),
        biases_ref.as_ref().unwrap(),
        "uneven affine biases",
    );
}

#[test]
fn plain_fp8_tiled_experts_match_whole_stack_and_keep_storage_shapes() {
    // 80 experts -> 32 + 32 + 16. Per-row scaling only reduces K, so
    // axis-0 tiles must be byte-identical to one whole-stack conversion.
    let w = MxArray::random_normal(&[80, 12, 64], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let (tiled_weight, tiled_scales) =
        quantize_plain_fp8_with_optional_tiling(&w, "test.fp8.experts.weight").unwrap();
    let (whole_weight, whole_scales) =
        mlx_core::quant::fp8_weight::quantize_per_output_channel(&w, "reference").unwrap();

    assert_eq!(tiled_weight.dtype().unwrap(), DType::Uint8);
    assert_eq!(tiled_weight.shape().unwrap().to_vec(), vec![80, 12, 64]);
    assert_eq!(tiled_scales.dtype().unwrap(), DType::BFloat16);
    assert_eq!(tiled_scales.shape().unwrap().to_vec(), vec![80, 12, 1]);
    assert_uint8_bit_exact(&tiled_weight, &whole_weight, "plain-fp8 expert bytes");
    assert_bfloat16_bit_exact(&tiled_scales, &whole_scales, "plain-fp8 expert scales");
}

#[test]
fn plain_fp8_recipe_emission_uses_u8_weight_bf16_row_scale_and_null_group() {
    let key = "language_model.model.layers.0.self_attn.q_proj.weight";
    let mut weights = HashMap::from([(
        key.to_string(),
        MxArray::random_normal(&[6, 16], 0.0, 0.02, Some(DType::BFloat16)).unwrap(),
    )]);
    let predicate: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        Box::new(|_| QuantDecision::Custom {
            bits: mlx_core::quant::fp8_weight::FP8_E4M3_BITS,
            group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: mlx_core::quant::fp8_weight::FP8_E4M3_MODE.to_string(),
        });
    let overrides =
        quantize_weights_with_recipe_pub(&mut weights, 4, 16, "nvfp4", &*predicate, false).unwrap();
    let prefix = key.strip_suffix(".weight").unwrap();
    assert_eq!(weights[key].dtype().unwrap(), DType::Uint8);
    assert_eq!(weights[key].shape().unwrap().to_vec(), vec![6, 16]);
    assert_eq!(
        weights[&format!("{prefix}.scales")].dtype().unwrap(),
        DType::BFloat16
    );
    assert_eq!(
        weights[&format!("{prefix}.scales")]
            .shape()
            .unwrap()
            .to_vec(),
        vec![6, 1]
    );
    assert!(!weights.contains_key(&format!("{prefix}.biases")));
    assert_eq!(
        overrides[prefix],
        serde_json::json!({
            "bits": 8,
            "group_size": null,
            "mode": "fp8_e4m3"
        })
    );
}

#[test]
fn reconverting_official_nvfp4_artifact_preserves_loadable_fp8_overrides_and_aliases() {
    let early = "layers.0.mlp.gate_proj";
    let high = "layers.1.mlp.gate_proj";
    let filler = "layers.8.input_layernorm";
    let mut weights = HashMap::from([
        (
            format!("{early}.weight"),
            MxArray::random_normal(&[4, 16], 0.0, 0.02, Some(DType::BFloat16)).unwrap(),
        ),
        (
            format!("{high}.weight"),
            MxArray::random_normal(&[4, 16], 0.0, 0.02, Some(DType::BFloat16)).unwrap(),
        ),
        (
            format!("{filler}.weight"),
            MxArray::ones(&[4], Some(DType::BFloat16)).unwrap(),
        ),
    ]);
    let weight_keys = weights.keys().cloned().collect::<Vec<_>>();
    let predicate =
        build_official_unsloth_recipe(&weight_keys, OfficialUnslothRecipeKind::QwenNvfp4);

    let first_overrides =
        quantize_weights_with_recipe_pub(&mut weights, 4, 16, "nvfp4", &*predicate, false)
            .expect("fresh fixed DGX conversion");
    assert!(!first_overrides.contains_key(early));
    assert_eq!(
        first_overrides[high],
        serde_json::json!({
            "bits": 8,
            "group_size": null,
            "mode": "fp8_e4m3"
        })
    );

    // Feed the already-quantized artifact through the same conversion a
    // second time. No tensor is re-quantized, but the active recipe must
    // reconstruct the identical mixed override map from the retained
    // storage or the high class would inherit top-level NVFP4 on reload.
    let second_overrides =
        quantize_weights_with_recipe_pub(&mut weights, 4, 16, "nvfp4", &*predicate, false)
            .expect("fixed DGX re-conversion");
    assert_eq!(second_overrides, first_overrides);

    let quant = build_quantization_object(4, Some(16), "nvfp4", &second_overrides, false, true);
    let (bits, group_size, top_level_mode, per_layer) =
        mlx_core::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
            .expect("re-converted config must parse");
    assert_eq!((bits, group_size), (4, 16));
    assert_eq!(
        top_level_mode,
        Some(mlx_core::models::quant_dispatch::PerLayerMode::Nvfp4)
    );
    assert_eq!(
        per_layer[high].mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Fp8E4m3
    );

    let default = mlx_core::models::quant_dispatch::default_per_layer_quant(
        bits,
        group_size,
        top_level_mode.unwrap(),
    );
    let early_plq =
        mlx_core::models::quant_dispatch::effective_plq_for(early, &per_layer, default, None);
    assert_eq!(
        early_plq.mode,
        mlx_core::models::quant_dispatch::PerLayerMode::Nvfp4
    );
    assert!(
        mlx_core::models::quantized_linear::try_build_nvfp4_quantized_linear(&weights, early,)
            .is_some()
    );
    mlx_core::models::quant_dispatch::ensure_plain_fp8_storage_resolves_fp8_e4m3(
        &weights,
        high,
        per_layer[high].mode,
        "reconversion-test",
    )
    .unwrap();
    assert!(
        mlx_core::models::quantized_linear::try_build_fp8_e4m3_quantized_linear(&weights, high,)
            .unwrap()
            .is_some()
    );
}

/// Build a valid already-quantized K-quant group into `weights`, matching
/// the array contract for `format` at `rows` rows of `k` values.
fn insert_valid_kquant_group(
    weights: &mut HashMap<String, MxArray>,
    prefix: &str,
    format: KQuantFormat,
    rows: usize,
    k: usize,
) {
    let (wc, sc, bc) = (
        format.weight_cols(k),
        format.scales_cols(k),
        format.biases_cols(k),
    );
    weights.insert(
        format!("{prefix}.weight"),
        MxArray::from_uint32(&vec![0u32; rows * wc], &[rows as i64, wc as i64]).unwrap(),
    );
    let scales = if format.scales_are_signed() {
        MxArray::from_int8(&vec![1i8; rows * sc], &[rows as i64, sc as i64]).unwrap()
    } else {
        MxArray::from_uint8(&vec![1u8; rows * sc], &[rows as i64, sc as i64]).unwrap()
    };
    weights.insert(format!("{prefix}.scales"), scales);
    weights.insert(
        format!("{prefix}.biases"),
        MxArray::from_float16(&vec![0u16; rows * bc], &[rows as i64, bc as i64]).unwrap(),
    );
}

/// Both directions: a K-quant `.biases` must skip the cast, an affine one
/// must not (freezing those would stop honouring `--dtype` everywhere).
///
/// Pins the classifier only. Replacing the cast loop's
/// `|| kquant_biases_keys.contains(&name)` with `|| false` stays green —
/// `convert_model_inner` has no test entry point, so the skip itself,
/// `expand_symmetric_affine_biases` and `strip_symmetric_zero_point` are
/// reachable only through the CLI.
#[test]
fn the_dtype_pass_preserves_kquant_biases_and_only_those() {
    for format in [KQuantFormat::Q4K, KQuantFormat::Q5K, KQuantFormat::Q6K] {
        let mut weights: HashMap<String, MxArray> = HashMap::new();
        insert_valid_kquant_group(&mut weights, "model.layers.0.mlp.gate_proj", format, 4, 512);

        // An affine group: float scales AND a float bias that must keep
        // following `--dtype`.
        weights.insert(
            "model.layers.1.mlp.gate_proj.weight".to_string(),
            MxArray::from_uint32(&[0u32; 256], &[4, 64]).unwrap(),
        );
        weights.insert(
            "model.layers.1.mlp.gate_proj.scales".to_string(),
            MxArray::from_float16(&[0u16; 64], &[4, 16]).unwrap(),
        );
        weights.insert(
            "model.layers.1.mlp.gate_proj.biases".to_string(),
            MxArray::from_float16(&[0u16; 64], &[4, 16]).unwrap(),
        );

        // mxfp-shaped: uint8 scales, no `.biases` at all.
        weights.insert(
            "model.layers.2.mlp.gate_proj.weight".to_string(),
            MxArray::from_uint32(&[0u32; 256], &[4, 64]).unwrap(),
        );
        weights.insert(
            "model.layers.2.mlp.gate_proj.scales".to_string(),
            MxArray::from_uint8(&[1u8; 64], &[4, 16]).unwrap(),
        );

        let preserved = kquant_biases_to_preserve(&weights).expect("classify");
        assert_eq!(
            preserved,
            HashSet::from(["model.layers.0.mlp.gate_proj.biases".to_string()]),
            "{}: only the K-quant .biases may skip the cast",
            format.mlx_mode()
        );
    }
}

fn kquant_entry(prefix: &str, format: KQuantFormat) -> QuantEntry {
    QuantEntry {
        key: format!("{prefix}.weight"),
        bits: format.bits() as i32,
        group_size: format.group_size() as i32,
        mode: format.mlx_mode().to_string(),
    }
}

#[test]
fn validate_existing_kquant_entry_accepts_every_width() {
    // K must come from `weight_cols * 32 / bits`, never `weight_cols * (32 /
    // bits)`: integer-dividing 32 by 5 or 6 loses the remainder and rejects
    // valid q5k/q6k groups. Covering 4-, 5- and 6-bit exercises every width.
    for format in [KQuantFormat::Q4K, KQuantFormat::Q5K, KQuantFormat::Q6K] {
        let prefix = "model.layers.0.mlp.gate_proj";
        let mut weights: HashMap<String, MxArray> = HashMap::new();
        insert_valid_kquant_group(&mut weights, prefix, format, 4, 512);
        let entry = kquant_entry(prefix, format);
        validate_existing_quantized_entry(&weights, prefix, &entry).unwrap_or_else(|e| {
            panic!(
                "{} valid group must validate: {}",
                format.mlx_mode(),
                e.reason
            )
        });
    }
}

#[test]
fn validate_existing_kquant_entry_rejects_wrong_scales_dtype() {
    // q6k sub-scales are SIGNED int8; the q4k/q5k uint8 dtype is a format
    // mismatch, not an alias.
    let prefix = "model.layers.0.mlp.gate_proj";
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    insert_valid_kquant_group(&mut weights, prefix, KQuantFormat::Q6K, 2, 256);
    let sc = KQuantFormat::Q6K.scales_cols(256);
    weights.insert(
        format!("{prefix}.scales"),
        MxArray::from_uint8(&vec![1u8; 2 * sc], &[2, sc as i64]).unwrap(),
    );
    let entry = kquant_entry(prefix, KQuantFormat::Q6K);
    let err = validate_existing_quantized_entry(&weights, prefix, &entry)
        .expect_err("q6k with uint8 scales must be rejected");
    assert!(err.reason.contains("expected Int8"), "got: {}", err.reason);
}

#[test]
fn validate_existing_kquant_entry_rejects_missing_scale_interleave() {
    // A q5k `.scales` that drops the `(sc, m)` interleave factor of 2 (K/32
    // instead of 2*K/32) is malformed and must be rejected; the format's own
    // `scales_cols` carries the factor so the check cannot forget it.
    let prefix = "model.layers.0.mlp.gate_proj";
    let format = KQuantFormat::Q5K;
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    insert_valid_kquant_group(&mut weights, prefix, format, 2, 256);
    let wrong = 256 / 32; // 8 — half of the required 16
    weights.insert(
        format!("{prefix}.scales"),
        MxArray::from_uint8(&vec![1u8; 2 * wrong], &[2, wrong as i64]).unwrap(),
    );
    let entry = kquant_entry(prefix, format);
    let err = validate_existing_quantized_entry(&weights, prefix, &entry)
        .expect_err("q5k missing the scale interleave must be rejected");
    assert!(
        err.reason.contains(".scales last dim"),
        "got: {}",
        err.reason
    );
}

#[test]
fn quantize_skips_already_quantized_group() {
    // Regression: feeding an ALREADY-quantized checkpoint back through
    // `--quantize` must NOT re-quantize the packed `.weight` (would crash in
    // `mlx_quantize` or double-quantize / corrupt). The shared quantizer
    // (`quantize_weights_inner`) must SKIP any `.weight` that already carries
    // a quant sidecar (`{base}.scales` / `{base}.weight_scale_inv`) or whose
    // dtype is non-float, carrying it through UNCHANGED.

    let h = 64i64; // group_size 64 → packed last dim must be divisible by it
    let mut weights: HashMap<String, MxArray> = HashMap::new();

    // (1) An already-quantized affine group: packed `Uint32` `.weight` of
    // shape [out, packed]. The sidecars describe the SAME 4-bit group-64
    // geometry the call below requests, so nothing here can be rejected as a
    // metadata mismatch — proving the SKIP fires in the new guard, not as an
    // unrelated shape rejection. Distinct values prove identity.
    let out = 8i64;
    let packed = h; // 64 uint32 words → K = 64 * (32/4) = 512 at 4 bits
    let groups = 512 / 64; // 8 groups of 64 per row
    let packed_key = "model.layers.1.feed_forward.switch_mlp.gate_proj.weight";
    let scales_key = "model.layers.1.feed_forward.switch_mlp.gate_proj.scales";
    let biases_key = "model.layers.1.feed_forward.switch_mlp.gate_proj.biases";
    let packed_data: Vec<u32> = (0..(out * packed) as u32).collect();
    weights.insert(
        packed_key.into(),
        MxArray::from_uint32(&packed_data, &[out, packed]).expect("from_uint32 packed"),
    );
    weights.insert(scales_key.into(), lfm2_bf16(&[out, groups], 0.5));
    weights.insert(biases_key.into(), lfm2_bf16(&[out, groups], -0.25));

    // Snapshot the packed input bytes for an identity assertion afterwards.
    let input_packed: Vec<u32> = weights
        .get(packed_key)
        .unwrap()
        .to_uint32()
        .unwrap()
        .to_vec();

    // (2) Positive control: a NORMAL float weight in the SAME map with NO
    // sidecar MUST still be quantized — proving the guard is targeted, not a
    // global disable. `should_quantize` accepts this key.
    let float_key = "model.layers.1.feed_forward.switch_mlp.up_proj.weight";
    weights.insert(float_key.into(), lfm2_bf16(&[out, h], 0.02));
    assert!(
        should_quantize(float_key, false),
        "positive-control weight must be quantize-eligible"
    );

    // Drive the actual quantize loop. Must SUCCEED (no crash/error).
    let overrides = quantize_weights(&mut weights, 4, 64, "affine", false)
        .expect("quantize must not crash on an already-quantized group");

    // The already-quantized packed weight is byte/dtype-identical (NOT
    // re-quantized) and its scales sidecar is preserved.
    let out_weight = weights
        .get(packed_key)
        .expect("packed weight must remain in output map");
    assert_eq!(
        out_weight.dtype().unwrap(),
        DType::Uint32,
        "skipped packed weight must stay Uint32 (not re-quantized)"
    );
    let out_packed: Vec<u32> = out_weight.to_uint32().unwrap().to_vec();
    assert_eq!(
        out_packed, input_packed,
        "skipped packed weight must be byte-identical to the input"
    );
    assert!(
        weights.contains_key(scales_key),
        "pre-existing scales sidecar must be preserved"
    );
    // The skip must have left the group's own `.biases` untouched rather
    // than overwriting it with a freshly computed one.
    let out_biases = weights
        .get(biases_key)
        .expect("pre-existing biases sidecar must be preserved");
    assert_eq!(
        out_biases.shape().unwrap().to_vec(),
        vec![out, groups],
        "skipped group must keep its own biases sidecar"
    );
    assert_eq!(
        out_biases.dtype().unwrap(),
        DType::BFloat16,
        "skipped group must keep its own biases dtype"
    );

    // Positive control: the float weight WAS quantized (now Uint32 packed,
    // with fresh `.scales` companion).
    let q_float = weights
        .get(float_key)
        .expect("float weight must remain in output map");
    assert_eq!(
        q_float.dtype().unwrap(),
        DType::Uint32,
        "float control weight must have been quantized to packed Uint32"
    );
    assert!(
        weights.contains_key("model.layers.1.feed_forward.switch_mlp.up_proj.scales"),
        "float control weight must gain a fresh scales sidecar"
    );

    // The default 4-bit affine control needs no per-layer override.
    let _ = overrides;
}

/// Re-quantizing an already-converted directory without a recipe must reject
/// a group whose stored geometry is not the requested one.
///
/// `mlx convert -i <converted-dir> -o out2 -q` skips every group that
/// already carries `.scales` and records no per-layer override, so the
/// config writer then stamps the requested top-level triple — bare `-q`
/// means 4-bit group-64 — over data packed at group 32. The result loads and
/// dies inside `mlx_quantized_matmul` as `null handle returned:
/// quantized_matmul`, naming neither the layer nor the shape.
///
/// Mutation this catches: delete the `validate_existing_quantized_entry`
/// call from the no-recipe `has_scales` arm and the call below returns
/// `Ok`, failing the `expect_err`.
#[test]
fn quantize_rejects_an_already_quantized_group_at_another_group_size() {
    let out = 8i64;
    let packed = 64i64; // K = 512 at 4 bits
    let prefix = "model.layers.1.feed_forward.switch_mlp.gate_proj";
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        format!("{prefix}.weight"),
        MxArray::from_uint32(&vec![0u32; (out * packed) as usize], &[out, packed]).unwrap(),
    );
    // Packed at group 32: 512 / 32 = 16 groups per row, not the 8 that the
    // requested group_size of 64 implies.
    weights.insert(format!("{prefix}.scales"), lfm2_bf16(&[out, 16], 0.5));
    weights.insert(format!("{prefix}.biases"), lfm2_bf16(&[out, 16], -0.25));

    let err = quantize_weights(&mut weights, 4, 64, "affine", false)
        .expect_err("group-32 data relabelled group-64 must be rejected at convert time");
    assert!(err.reason.contains(prefix), "{}", err.reason);
    assert!(err.reason.contains("group_size=64"), "{}", err.reason);
    assert!(err.reason.contains("[8, 16]"), "{}", err.reason);
}

/// The same re-conversion must ACCEPT a group whose stored geometry is the
/// one the no-recipe ladder resolves for it, and re-emit the per-layer
/// override that geometry needs. Router gates are the reachable case: the
/// first conversion pins them to 8-bit affine group-64 whatever the
/// top-level default is, so on the way back in they match neither the
/// requested bits nor (via the packing) the requested scale shape.
///
/// The group-size test above cannot cover this — `switch_mlp.gate_proj` is
/// an expert projection, not a router, so it resolves to the plain default.
///
/// Mutations this catches: (1) validate against the raw top-level defaults
/// instead of the resolved entry — 4 bits reads the [8, 128] packing as
/// K=1024 and demands [8, 16] scales, so the conversion fails outright;
/// (2) drop the `record_quant_override_if_non_default` call — the
/// conversion succeeds but the returned map is empty, and the config writer
/// then stamps 4/64 over 8-bit bytes.
#[test]
fn quantize_preserves_a_pre_quantized_router_gate_and_its_override() {
    // 8-bit affine of a [8, 512] gate: U32 [8, 128] + [8, 8] sidecars.
    let out = 8i64;
    let packed = 128i64;
    let groups = 8i64;
    for gate in [
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate",
        "model.layers.0.feed_forward.gate",
    ] {
        let mut weights: HashMap<String, MxArray> = HashMap::new();
        weights.insert(
            format!("{gate}.weight"),
            MxArray::from_uint32(&vec![0u32; (out * packed) as usize], &[out, packed]).unwrap(),
        );
        weights.insert(format!("{gate}.scales"), lfm2_bf16(&[out, groups], 0.5));
        weights.insert(format!("{gate}.biases"), lfm2_bf16(&[out, groups], -0.25));

        let overrides = quantize_weights(&mut weights, 4, 64, "affine", false)
            .unwrap_or_else(|e| panic!("re-converting a pinned router gate: {}", e.reason));
        assert_eq!(
            overrides.get(gate),
            Some(&serde_json::json!({
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            })),
            "{gate} must carry its 8/64 affine override into the new config"
        );
        assert_eq!(
            weights[&format!("{gate}.weight")].dtype().unwrap(),
            DType::Uint32,
            "{gate} packed bytes must be passed through untouched"
        );
    }
}

/// `sym8_eligible` reads the ARRAY (`ndim == 2 && K % 16 == 0`), which a
/// PACKED affine tensor satisfies just as well as a float one. Re-converting
/// an affine checkpoint under `--q-mode sym8` therefore must not ask it:
/// U32 [8, 128] would answer "eligible", resolve to sym8, and be rejected by
/// the sym8 storage check (int8 only) — a conversion that should succeed.
/// The stored dtype is the honest witness, and the affine override it
/// resolves is what lets the loader decode these bytes under a sym8 config.
///
/// Mutation this catches: pass `for_existing = false` from the skip arm (or
/// call `sym8_eligible` unconditionally) and the conversion fails with
/// "does not match resolved sym8 storage".
#[test]
fn quantize_under_a_sym8_default_keeps_a_pre_quantized_affine_tensor_affine() {
    let out = 8i64;
    let packed = 128i64;
    let groups = 8i64;
    let prefix = "model.layers.0.self_attn.q_proj";
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        format!("{prefix}.weight"),
        MxArray::from_uint32(&vec![0u32; (out * packed) as usize], &[out, packed]).unwrap(),
    );
    weights.insert(format!("{prefix}.scales"), lfm2_bf16(&[out, groups], 0.5));
    weights.insert(format!("{prefix}.biases"), lfm2_bf16(&[out, groups], -0.25));

    let overrides = quantize_weights(&mut weights, 8, 64, "sym8", false).unwrap_or_else(|e| {
        panic!(
            "re-converting affine bytes under a sym8 default: {}",
            e.reason
        )
    });
    assert_eq!(
        overrides.get(prefix),
        Some(&serde_json::json!({
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
        })),
        "the stored affine geometry must be recorded against the sym8 default"
    );
}

/// Converting a converted directory again with identical flags must be a
/// fixed point: same weights, same per-layer overrides. The second pass sees
/// every group already sidecarred, so it exercises the skip arm for every
/// key at once — including the router gate the first pass moved off the
/// top-level triple.
///
/// Mutation this catches: drop the override recording from the skip arm and
/// the second map comes back empty while the first still carries the gate.
#[test]
fn requantizing_an_already_converted_map_reproduces_the_same_overrides() {
    let float = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert("model.layers.0.mlp.gate.weight".into(), float(&[8, 512]));
    weights.insert(
        "model.layers.0.self_attn.q_proj.weight".into(),
        float(&[64, 512]),
    );

    let first = quantize_weights(&mut weights, 4, 64, "affine", false).expect("first pass");
    assert_eq!(
        first.get("model.layers.0.mlp.gate"),
        Some(&serde_json::json!({
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
        })),
        "the first pass must pin the router gate to 8/64 affine"
    );

    let second =
        quantize_weights(&mut weights, 4, 64, "affine", false).expect("second pass on output");
    assert_eq!(
        second, first,
        "re-converting with identical flags must reproduce the same quantization block"
    );
}

/// The same guard covers a `--gguf-kquant` import directory, whose config
/// carries the native packed `mode` plus a per-tensor entry for every K/IQ
/// group. Bare `-q` would replace all of it with affine/4/64 while leaving
/// ggml's packed blocks on disk untouched.
///
/// Mutation this catches: the same deleted call — the K-quant sidecars are
/// int8/uint8, which the affine arm's float-scale test rejects, so without
/// the call the group is silently skipped and relabelled.
#[test]
fn quantize_rejects_an_imported_kquant_group_without_a_recipe() {
    for format in [KQuantFormat::Q4K, KQuantFormat::Q5K, KQuantFormat::Q6K] {
        let prefix = "model.layers.0.mlp.gate_proj";
        let mut weights: HashMap<String, MxArray> = HashMap::new();
        insert_valid_kquant_group(&mut weights, prefix, format, 4, 512);
        let mode = format.mlx_mode();
        let err = quantize_weights(&mut weights, 4, 64, "affine", false)
            .err()
            .unwrap_or_else(|| panic!("{mode} bytes relabelled affine must be rejected"))
            .reason
            .clone();
        assert!(err.contains(prefix), "{mode}: {err}");
        assert!(err.contains("affine storage"), "{mode}: {err}");
    }
}

#[test]
fn sym8_quantize_emits_int8_weight_f32_scales_no_biases() {
    // sym8 contract: {prefix}.weight int8 [N,K] (storage orientation, no
    // packing) + {prefix}.scales f32 [N], NO .biases. Router gates and 3D
    // stacked-expert tensors are FORCED to 8-bit affine with a per-layer
    // override entry.
    let n = 8i64;
    let k = 64i64;

    let mut weights: HashMap<String, MxArray> = HashMap::new();

    // (1) Plain 2D linear → sym8.
    let sym8_key = "model.layers.0.self_attn.q_proj.weight";
    let w = MxArray::random_normal(&[n, k], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let original: Vec<f32> = w.to_float32().unwrap().to_vec();
    weights.insert(sym8_key.into(), w);

    // (2) Router gate → forced affine-8 (existing behavior) + override.
    let gate_key = "model.layers.0.mlp.gate.weight";
    weights.insert(
        gate_key.into(),
        MxArray::random_normal(&[n, k], 0.0, 0.02, Some(DType::Float32)).unwrap(),
    );

    // (3) 3D stacked-expert tensor → sym8-ineligible → forced affine-8 +
    // override (MoE experts are out of sym8 v1 scope).
    let expert_key = "model.layers.1.feed_forward.switch_mlp.gate_proj.weight";
    weights.insert(
        expert_key.into(),
        MxArray::random_normal(&[2, n, k], 0.0, 0.02, Some(DType::Float32)).unwrap(),
    );

    let overrides =
        quantize_weights(&mut weights, 8, 64, "sym8", false).expect("sym8 quantize must succeed");

    // (1) sym8 layer: int8 [N,K] weight + f32 [N] scales, no biases, and
    // NO override (sym8 is the checkpoint default mode).
    let q = weights.get(sym8_key).expect("sym8 weight present");
    assert_eq!(q.dtype().unwrap(), DType::Int8, "sym8 weight must be int8");
    assert_eq!(
        q.shape().unwrap().to_vec(),
        vec![n, k],
        "sym8 weight stays [N,K]"
    );
    let scales = weights
        .get("model.layers.0.self_attn.q_proj.scales")
        .expect("sym8 scales present");
    assert_eq!(
        scales.dtype().unwrap(),
        DType::Float32,
        "sym8 scales must be f32"
    );
    assert_eq!(
        scales.shape().unwrap().to_vec(),
        vec![n],
        "one scale per output channel"
    );
    assert!(
        !weights.contains_key("model.layers.0.self_attn.q_proj.biases"),
        "sym8 must not emit biases"
    );
    assert!(
        !overrides.contains_key("model.layers.0.self_attn.q_proj"),
        "default sym8 layer needs no per-layer override"
    );

    // Dequant round-trip: w[n,k] ≈ scales[n] * q[n,k], error bounded by
    // half a quantization step per row.
    let q_vals: Vec<i8> = q.to_int8().unwrap();
    let s_vals: Vec<f32> = scales.to_float32().unwrap().to_vec();
    for (row, &s) in s_vals.iter().enumerate() {
        assert!(s > 0.0, "scale must be positive");
        for col in 0..k as usize {
            let idx = row * k as usize + col;
            let deq = s * q_vals[idx] as f32;
            let err = (deq - original[idx]).abs();
            assert!(
                err <= 0.5 * s + 1e-6,
                "row {row} col {col}: |{deq} - {}| = {err} > half-step {}",
                original[idx],
                0.5 * s
            );
            assert!(q_vals[idx] >= -127, "sym8 never uses -128");
        }
    }

    // (2) Router gate: 8-bit affine (uint32 packed + scales + biases) with
    // a per-layer override recording the affine dispatch.
    let gate_w = weights.get(gate_key).expect("gate weight present");
    assert_eq!(
        gate_w.dtype().unwrap(),
        DType::Uint32,
        "gate stays affine-packed"
    );
    assert!(weights.contains_key("model.layers.0.mlp.gate.biases"));
    let gate_override = overrides
        .get("model.layers.0.mlp.gate")
        .expect("gate must carry a per-layer override under sym8 default");
    assert_eq!(gate_override["mode"], "affine");
    assert_eq!(gate_override["bits"], 8);
    assert_eq!(gate_override["group_size"], 64);

    // (3) 3D experts: forced affine-8 + override.
    let expert_w = weights.get(expert_key).expect("expert weight present");
    assert_eq!(
        expert_w.dtype().unwrap(),
        DType::Uint32,
        "3D stacked experts must be forced to affine under sym8"
    );
    let expert_override = overrides
        .get("model.layers.1.feed_forward.switch_mlp.gate_proj")
        .expect("expert tensor must carry a per-layer affine override");
    assert_eq!(expert_override["mode"], "affine");
    assert_eq!(expert_override["bits"], 8);
}

/// The dtype passes must end up with Float32 sym8 `.scales`: the sym8
/// load contract requires Float32 [N] scales next to an Int8 [N,K]
/// weight (`try_build_sym8_quantized_linear` hard-rejects anything else).
/// The decision is content-based on the Int8 sibling `.weight` and
/// three-way: Float32 [N] is preserved; Float16/BFloat16 [N] is
/// NORMALIZED up to Float32 (lossless); anything else next to an Int8
/// weight is malformed sym8-like storage and must fail loud. Affine
/// `.scales` (packed Uint32 sibling), orphaned `.scales`, and ordinary
/// float tensors all keep following the generic cast rule.
#[test]
fn sym8_scales_cast_action_classifies_sidecars() {
    let n = 8i64;
    let k = 64i64;
    let f32_scales = |tensors: &mut HashMap<String, MxArray>, key: &str| {
        tensors.insert(
            key.into(),
            MxArray::from_float32(&vec![0.5f32; n as usize], &[n]).expect("f32 scales"),
        );
    };
    let int8_weight = |tensors: &mut HashMap<String, MxArray>, key: &str| {
        tensors.insert(
            key.into(),
            MxArray::from_float32(&vec![1.0f32; (n * k) as usize], &[n, k])
                .expect("from_float32")
                .astype(DType::Int8)
                .expect("astype int8"),
        );
    };
    let mut tensors: HashMap<String, MxArray> = HashMap::new();

    // (1) f32 [N] .scales + Int8 sibling .weight (well-formed sym8 group).
    int8_weight(&mut tensors, "model.layers.0.self_attn.q_proj.weight");
    f32_scales(&mut tensors, "model.layers.0.self_attn.q_proj.scales");

    // (2) f32 .scales + packed Uint32 sibling .weight (affine group).
    tensors.insert(
        "model.layers.0.mlp.gate_proj.weight".into(),
        MxArray::from_uint32(&vec![0u32; (n * 4) as usize], &[n, 4]).expect("packed u32 weight"),
    );
    f32_scales(&mut tensors, "model.layers.0.mlp.gate_proj.scales");

    // (3) f32 .scales with NO sibling .weight (orphaned sidecar).
    f32_scales(&mut tensors, "model.layers.0.mlp.up_proj.scales");

    // (4) bf16 [N] .scales + Int8 sibling .weight (sym8 intent at half
    // precision).
    int8_weight(&mut tensors, "model.layers.0.self_attn.k_proj.weight");
    tensors.insert(
        "model.layers.0.self_attn.k_proj.scales".into(),
        MxArray::from_float32(&vec![0.5f32; n as usize], &[n])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bf16"),
    );

    // (5) Uint8 .scales + Int8 sibling .weight (malformed sym8-like).
    int8_weight(&mut tensors, "model.layers.0.self_attn.v_proj.weight");
    tensors.insert(
        "model.layers.0.self_attn.v_proj.scales".into(),
        MxArray::from_float32(&vec![0.0f32; n as usize], &[n])
            .expect("from_float32")
            .astype(DType::Uint8)
            .expect("astype uint8"),
    );

    // (6) f32 .scales of the WRONG length + Int8 sibling .weight.
    int8_weight(&mut tensors, "model.layers.0.self_attn.o_proj.weight");
    tensors.insert(
        "model.layers.0.self_attn.o_proj.scales".into(),
        MxArray::from_float32(&vec![0.5f32; (n + 1) as usize], &[n + 1])
            .expect("wrong-length f32 scales"),
    );

    // (1) well-formed sym8 scales → preserve Float32.
    assert_eq!(
        sym8_scales_cast_action("model.layers.0.self_attn.q_proj.scales", &tensors)
            .expect("cast action"),
        Sym8ScalesCastAction::PreserveF32,
        "f32 [N] .scales with an Int8 sibling .weight must be preserved"
    );
    // (2) affine scales → keep the generic cast rule.
    assert_eq!(
        sym8_scales_cast_action("model.layers.0.mlp.gate_proj.scales", &tensors)
            .expect("cast action"),
        Sym8ScalesCastAction::NotSym8Scales,
        "affine .scales (packed Uint32 sibling) must keep the generic cast rule"
    );
    // (3) orphaned scales → keep the generic cast rule.
    assert_eq!(
        sym8_scales_cast_action("model.layers.0.mlp.up_proj.scales", &tensors)
            .expect("cast action"),
        Sym8ScalesCastAction::NotSym8Scales,
        "orphaned .scales (no sibling .weight) must keep the generic cast rule"
    );
    // (4) non-.scales tensors → keep the generic rules, even the Int8
    // weight itself (the packed-dtype rule covers it; this classifier
    // must not).
    assert_eq!(
        sym8_scales_cast_action("model.layers.0.input_layernorm.weight", &tensors)
            .expect("cast action"),
        Sym8ScalesCastAction::NotSym8Scales,
        "non-.scales float tensors must keep the generic cast rule"
    );
    assert_eq!(
        sym8_scales_cast_action("model.layers.0.self_attn.q_proj.weight", &tensors)
            .expect("cast action"),
        Sym8ScalesCastAction::NotSym8Scales,
        "the Int8 weight itself is not a .scales sidecar"
    );
    // (5) bf16 [N] scales next to an Int8 weight → lossless normalize.
    assert_eq!(
        sym8_scales_cast_action("model.layers.0.self_attn.k_proj.scales", &tensors)
            .expect("cast action"),
        Sym8ScalesCastAction::NormalizeToF32,
        "bf16 [N] .scales with an Int8 sibling .weight must be normalized to Float32"
    );
    // (6) Uint8 scales next to an Int8 weight → fail loud, naming the
    // tensor and the recovery path.
    let err = sym8_scales_cast_action("model.layers.0.self_attn.v_proj.scales", &tensors)
        .expect_err("Uint8 .scales next to an Int8 .weight must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("model.layers.0.self_attn.v_proj.scales"),
        "error must name the malformed tensor: {msg}"
    );
    assert!(
        msg.contains("well-formed checkpoint"),
        "error must point at the recovery path: {msg}"
    );
    // (7) f32 scales of the wrong length next to an Int8 weight → fail
    // loud too (preserving it would emit an unloadable group).
    let err = sym8_scales_cast_action("model.layers.0.self_attn.o_proj.scales", &tensors)
        .expect_err("wrong-length f32 .scales next to an Int8 .weight must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("model.layers.0.self_attn.o_proj.scales"),
        "error must name the malformed tensor: {msg}"
    );
}

#[test]
fn sym8_ineligible_k_falls_back_to_affine_or_bf16() {
    // K % 16 != 0 → sym8-ineligible → forced affine-8. If K also fails the
    // affine group_size (64) divisibility, the tensor stays unquantized
    // (existing affine fallback behavior).
    let n = 8i64;

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // K=72: 72 % 16 = 8 (sym8-ineligible) and 72 % 64 = 8 (affine-ineligible)
    // → stays float, no sidecars, no override.
    let odd_key = "model.layers.0.self_attn.k_proj.weight";
    weights.insert(
        odd_key.into(),
        MxArray::random_normal(&[n, 72], 0.0, 0.02, Some(DType::Float32)).unwrap(),
    );
    // K=192: 192 % 16 = 0 → sym8.
    let ok_key = "model.layers.0.self_attn.v_proj.weight";
    weights.insert(
        ok_key.into(),
        MxArray::random_normal(&[n, 192], 0.0, 0.02, Some(DType::Float32)).unwrap(),
    );

    let overrides = quantize_weights(&mut weights, 8, 64, "sym8", false).expect("sym8 quantize");

    let odd = weights.get(odd_key).expect("odd-K weight present");
    assert_eq!(
        odd.dtype().unwrap(),
        DType::Float32,
        "K%16!=0 and K%64!=0 must stay unquantized float"
    );
    assert!(!weights.contains_key("model.layers.0.self_attn.k_proj.scales"));
    assert!(!overrides.contains_key("model.layers.0.self_attn.k_proj"));

    let ok = weights.get(ok_key).expect("v_proj present");
    assert_eq!(ok.dtype().unwrap(), DType::Int8, "K%16==0 goes sym8");
    assert!(weights.contains_key("model.layers.0.self_attn.v_proj.scales"));
}

#[test]
fn sym8_group_coherence_forces_whole_mlp_group_dense() {
    // Converter/loader invariant: under a sym8 default the
    // dense-MLP loaders are strict all-or-none (gemma4 rejects any mixed
    // quantized/dense `layers.N.mlp.*` tuple; dense qwen3_5's partial-
    // group fallback dtype-rejects the quantized members). A group where
    // one member silently stays dense (forced affine-8 by sym8
    // ineligibility, then alignment-skipped at emission) while siblings
    // quantize would make the converter's own output unloadable. The
    // coherence pass must force the WHOLE group dense instead — and ONLY
    // that group.
    let hidden = 64i64;
    // 24 % 16 != 0 (sym8-ineligible → forced affine-8) AND 24 % 64 != 0
    // (affine emission alignment skip) → this member would stay dense.
    let odd = 24i64;

    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // Incoherent group (layer 0): gate/up are sym8-eligible (K=64), down
    // has K=24 → would stay dense → whole group must go dense.
    weights.insert(
        "language_model.model.layers.0.mlp.gate_proj.weight".into(),
        w(&[odd, hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.up_proj.weight".into(),
        w(&[odd, hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        w(&[hidden, odd]),
    );
    // Control group (layer 1): fully aligned → all three quantize sym8.
    weights.insert(
        "language_model.model.layers.1.mlp.gate_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "language_model.model.layers.1.mlp.up_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "language_model.model.layers.1.mlp.down_proj.weight".into(),
        w(&[hidden, 32]),
    );
    // Non-group singleton in the SAME layer as the incoherent group —
    // must still quantize (the drop is group-scoped, not layer-scoped).
    weights.insert(
        "language_model.model.layers.0.self_attn.q_proj.weight".into(),
        w(&[16, hidden]),
    );

    let overrides = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect("sym8 quantize with coherence pass must succeed");

    // Incoherent group: every member dense float, no sidecars, no override.
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let base = format!("language_model.model.layers.0.mlp.{proj}");
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("incoherent-group member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Float32,
            "{base} must stay dense float (whole-group coherence)"
        );
        assert!(
            !weights.contains_key(&format!("{base}.scales")),
            "{base} must not gain a scales sidecar"
        );
        assert!(
            !overrides.contains_key(&base),
            "{base} must not carry a per-layer override"
        );
    }

    // Control group: all three sym8 (int8 weight + f32 scales).
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let base = format!("language_model.model.layers.1.mlp.{proj}");
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("control-group member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Int8,
            "{base} (fully aligned group) must quantize sym8"
        );
        assert!(weights.contains_key(&format!("{base}.scales")));
    }

    // Singleton: still sym8 — proves the drop did not leak past the group.
    let q = weights
        .get("language_model.model.layers.0.self_attn.q_proj.weight")
        .expect("q_proj present");
    assert_eq!(
        q.dtype().unwrap(),
        DType::Int8,
        "non-group tensor in the same layer must still quantize"
    );
}

/// The coherence pass must NOT treat any member with a `.scales` key as
/// "already quantized" WITHOUT requiring a packed `.weight`: an
/// orphaned/half-quantized input member would let siblings quantize into a
/// mixed group every strict loader rejects. The pass must fail loud at
/// CONVERT on such input; a genuinely packed member (non-float `.weight` +
/// `.scales`) still counts as quantized.
#[test]
fn sym8_group_coherence_rejects_orphaned_or_half_quantized_member() {
    let hidden = 64i64;
    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };
    let base_group = |weights: &mut HashMap<String, MxArray>| {
        weights.insert(
            "language_model.model.layers.0.mlp.gate_proj.weight".into(),
            w(&[32, hidden]),
        );
        weights.insert(
            "language_model.model.layers.0.mlp.up_proj.weight".into(),
            w(&[32, hidden]),
        );
    };

    // (a) half-quantized: down_proj keeps a FLOAT `.weight` next to a
    // stale `.scales` → hard convert error naming the member.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    base_group(&mut weights);
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        w(&[hidden, 32]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("float .weight with stale .scales must fail loud at convert");
    let msg = format!("{err}");
    assert!(
        msg.contains("down_proj") && msg.contains("half-quantized"),
        "error must name the member and the half-quantized diagnosis, got: {msg}"
    );

    // (b) orphaned sidecar: down_proj has `.scales` but NO `.weight`.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    base_group(&mut weights);
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("orphaned .scales must fail loud at convert");
    let msg = format!("{err}");
    assert!(
        msg.contains("down_proj") && msg.contains("orphaned"),
        "error must name the member and the orphaned diagnosis, got: {msg}"
    );

    // (c) foreign pack: U32 `.weight` + `.scales` (affine/mxfp) cannot
    // count as quantized under a sym8 default — the skipped member gets
    // no per-layer override, so the loaders would resolve the prefix as
    // sym8 and reject the U32 weight. Hard convert error.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    base_group(&mut weights);
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        MxArray::from_uint32(&vec![0u32; (hidden * 4) as usize], &[hidden, 4])
            .expect("packed u32 weight"),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("foreign-packed member under sym8 default must fail loud");
    let msg = format!("{err}");
    assert!(
        msg.contains("down_proj") && msg.contains("non-sym8"),
        "error must name the member and the foreign-pack diagnosis, got: {msg}"
    );

    // (d) control — genuine pre-quantized sym8 member (int8 [N,K] weight
    // + f32 [N] scales, no biases): counts as quantized; conversion
    // succeeds, siblings quantize sym8, the member is untouched.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    base_group(&mut weights);
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        MxArray::from_float32(&vec![1.0f32; (hidden * 32) as usize], &[hidden, 32])
            .expect("from_float32")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect("genuine pre-quantized sym8 member must count as quantized");
    for proj in ["gate_proj", "up_proj"] {
        let base = format!("language_model.model.layers.0.mlp.{proj}");
        assert_eq!(
            weights
                .get(&format!("{base}.weight"))
                .unwrap()
                .dtype()
                .unwrap(),
            DType::Int8,
            "{base} sibling must quantize sym8 alongside a sym8 member"
        );
    }
    assert_eq!(
        weights
            .get("language_model.model.layers.0.mlp.down_proj.weight")
            .unwrap()
            .dtype()
            .unwrap(),
        DType::Int8,
        "pre-quantized sym8 member must stay untouched"
    );
}

/// The coherence pass must seed from on-disk `.scales` sidecars, not only
/// from fresh `QuantEntry`s. The entry phase skips every `.weight` with a
/// `.scales` sibling, so a group whose members are ALL stale
/// (half-quantized or orphaned) produces no entry; seeding only from
/// entries would bypass the pass entirely and convert into output every
/// strict loader rejects.
#[test]
fn sym8_group_coherence_catches_all_stale_groups_without_entries() {
    let hidden = 64i64;
    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };

    // (a) ALL members half-quantized (float `.weight` + stale `.scales`):
    // no member yields a QuantEntry, only sidecar seeding reaches it.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    for (proj, shape) in [
        ("gate_proj", [32, hidden]),
        ("up_proj", [32, hidden]),
        ("down_proj", [hidden, 32]),
    ] {
        let base = format!("language_model.model.layers.0.mlp.{proj}");
        weights.insert(format!("{base}.weight"), w(&shape));
        weights.insert(format!("{base}.scales"), w(&[shape[0]]));
    }
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("an all-stale half-quantized group must fail loud at convert");
    assert!(
        format!("{err}").contains("half-quantized"),
        "error must carry the half-quantized diagnosis, got: {err}"
    );

    // (b) ALL members orphaned (`.scales` only, no `.weight` anywhere).
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        weights.insert(
            format!("language_model.model.layers.0.mlp.{proj}.scales"),
            w(&[hidden]),
        );
    }
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("an all-orphaned group must fail loud at convert");
    assert!(
        format!("{err}").contains("orphaned"),
        "error must carry the orphaned diagnosis, got: {err}"
    );

    // (c) ordering: an EARLIER alignment-ineligible member (would-be
    // force-dense blocker) must not short-circuit the walk before a
    // LATER member's corrupt `.scales` is validated — force-dense cannot
    // strip the stale sidecar, so the Err must win over the blocker.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // gate_proj K=24: sym8-ineligible (24 % 16 != 0 → forced affine-8)
    // AND affine-unaligned (24 % 64 != 0) → blocker member.
    weights.insert(
        "language_model.model.layers.0.mlp.gate_proj.weight".into(),
        w(&[32, 24]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.up_proj.weight".into(),
        w(&[32, hidden]),
    );
    // down_proj: half-quantized (float `.weight` + stale `.scales`),
    // iterated AFTER the blocker.
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        w(&[hidden, 32]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("a corrupt member behind an earlier blocker must still fail loud at convert");
    assert!(
        format!("{err}").contains("half-quantized"),
        "error must carry the half-quantized diagnosis, got: {err}"
    );
}

/// An int8+f32-scales member must also satisfy the LOAD-time sym8 contract
/// (2-D [N,K], K % 16 == 0, and a position that can be sym8 at all) —
/// otherwise convert succeeds while `try_build_sym8_quantized_linear` /
/// the lfm2 MoE builders reject the output at load.
#[test]
fn sym8_group_coherence_rejects_int8_members_violating_loader_contract() {
    let hidden = 64i64;
    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };
    let int8 = |shape: &[i64]| {
        let n: i64 = shape.iter().product();
        MxArray::from_float32(&vec![1.0f32; n as usize], shape)
            .expect("from_float32")
            .astype(DType::Int8)
            .expect("astype int8")
    };

    // (a) K % 16 != 0: int8 [hidden, 24] + f32 [hidden] scales would have
    // passed the dtype/len check but the sym8 kernel contract rejects it.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "language_model.model.layers.0.mlp.gate_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.up_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        int8(&[hidden, 24]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("int8 member with K % 16 != 0 must fail loud at convert");
    assert!(
        format!("{err}").contains("not loadable sym8 storage"),
        "error must carry the loader-contract diagnosis, got: {err}"
    );

    // (b) 3-D lfm2 MoE expert stack: int8 [E, N, K] + f32 [E] scales
    // (scales.len == shape[0] — the old check passed it) is never sym8.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "model.layers.2.feed_forward.gate.weight".into(),
        w(&[4, hidden]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.gate_proj.weight".into(),
        int8(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.gate_proj.scales".into(),
        w(&[2]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.up_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.down_proj.weight".into(),
        w(&[2, hidden, 16]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("int8 3-D expert stack with scales must fail loud at convert");
    assert!(
        format!("{err}").contains("switch_mlp"),
        "error must name the expert stack, got: {err}"
    );

    // (c) lfm2 MoE router gate: int8 2-D with K % 16 == 0 and valid f32
    // [N] scales — shape-valid, but the position can never be sym8
    // (convert forces router gates affine; loaders reject sym8 there).
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "model.layers.2.feed_forward.gate.weight".into(),
        int8(&[4, hidden]),
    );
    weights.insert("model.layers.2.feed_forward.gate.scales".into(), w(&[4]));
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.gate_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.up_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.down_proj.weight".into(),
        w(&[2, hidden, 16]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect_err("int8 router gate with scales must fail loud at convert");
    assert!(
        format!("{err}").contains("feed_forward.gate"),
        "error must name the router gate, got: {err}"
    );

    // (d) VALID pre-quantized sym8 member + a non-emitting sibling: the
    // force-dense escape hatch cannot strip the on-disk sidecar, so
    // dropping the siblings' entries would emit a mixed group (one
    // quantized member, dense siblings) the all-or-none loaders reject.
    // Must hard-Err naming both the blocker and the immutable member.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "language_model.model.layers.0.mlp.gate_proj.weight".into(),
        w(&[32, hidden]),
    );
    // up_proj K=24: sym8-ineligible (24 % 16 != 0 → forced affine-8) AND
    // affine-unaligned (24 % 64 != 0) → blocker.
    weights.insert(
        "language_model.model.layers.0.mlp.up_proj.weight".into(),
        w(&[32, 24]),
    );
    // down_proj: VALID pre-quantized sym8 (2-D int8, K % 16 == 0, f32
    // [N] scales) — immutable for the pass.
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        int8(&[hidden, 32]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false).expect_err(
        "a blocker next to a valid pre-quantized sym8 member must fail loud at convert",
    );
    let msg = format!("{err}");
    assert!(
        msg.contains("up_proj") && msg.contains("down_proj") && msg.contains("immutable"),
        "error must name both the blocker and the immutable member, got: {msg}"
    );

    // (e) otherwise-valid sym8 storage with a stale FP8 sidecar: at load
    // `dequant_fp8_weights` claims any `*.weight_scale_inv` pair FIRST,
    // replacing the int8 weight before sym8 dispatch sees it — so the
    // member cannot count as quantized; hard convert error.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "language_model.model.layers.0.mlp.gate_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.up_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight".into(),
        int8(&[hidden, 32]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.scales".into(),
        w(&[hidden]),
    );
    weights.insert(
        "language_model.model.layers.0.mlp.down_proj.weight_scale_inv".into(),
        w(&[hidden]),
    );
    let err = quantize_weights(&mut weights, 8, 64, "sym8", false).expect_err(
        "sym8-looking storage with a stale FP8 weight_scale_inv must fail loud at convert",
    );
    assert!(
        format!("{err}").contains("weight_scale_inv"),
        "error must name the stale FP8 sidecar, got: {err}"
    );
}

#[test]
fn sym8_group_coherence_covers_lfm2_ffn_and_moe_groups() {
    // lfm2's loader-side validator couples whole groups: the dense FFN
    // trio (`feed_forward.{gate,up,down}_proj`, post-sanitize names) via
    // `dense_mlp_is_quantized`, and the MoE quartet (router
    // `feed_forward.gate` + 3D stacked `feed_forward.switch_mlp.*`) via
    // `moe_layer_is_quantized`. One alignment-ineligible member must
    // force the whole group dense — for the MoE quartet that includes the
    // (otherwise eligible) router gate.
    let hidden = 64i64;
    let odd = 24i64; // % 16 != 0 and % 64 != 0 → can never emit quantized

    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // Dense FFN layer 0 (incoherent): gate/up eligible, down K=24.
    weights.insert(
        "model.layers.0.feed_forward.gate_proj.weight".into(),
        w(&[odd, hidden]),
    );
    weights.insert(
        "model.layers.0.feed_forward.up_proj.weight".into(),
        w(&[odd, hidden]),
    );
    weights.insert(
        "model.layers.0.feed_forward.down_proj.weight".into(),
        w(&[hidden, odd]),
    );
    // MoE layer 2 (incoherent): router gate is 2D-aligned (forced
    // affine-8 by `is_router_gate`, 64 % 64 == 0 → would emit), but the
    // 3D stacked experts have K=24 → forced affine then alignment-skipped
    // → the WHOLE quartet, router included, must stay dense.
    weights.insert(
        "model.layers.2.feed_forward.gate.weight".into(),
        w(&[4, hidden]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.gate_proj.weight".into(),
        w(&[2, 16, odd]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.up_proj.weight".into(),
        w(&[2, 16, odd]),
    );
    weights.insert(
        "model.layers.2.feed_forward.switch_mlp.down_proj.weight".into(),
        w(&[2, hidden, odd]),
    );
    // MoE layer 3 (control): everything 64-aligned → router + experts all
    // emit forced affine-8 with per-layer overrides (existing behavior).
    weights.insert(
        "model.layers.3.feed_forward.gate.weight".into(),
        w(&[4, hidden]),
    );
    weights.insert(
        "model.layers.3.feed_forward.switch_mlp.gate_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.3.feed_forward.switch_mlp.up_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.3.feed_forward.switch_mlp.down_proj.weight".into(),
        w(&[2, hidden, hidden]),
    );

    // embed_quantizable=true mirrors the lfm2/lfm2_moe convert call.
    let overrides = quantize_weights(&mut weights, 8, 64, "sym8", true)
        .expect("sym8 quantize with coherence pass must succeed");

    // FFN trio: all dense float, no sidecars, no overrides.
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let base = format!("model.layers.0.feed_forward.{proj}");
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("FFN member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Float32,
            "{base} must stay dense float (whole-group coherence)"
        );
        assert!(!weights.contains_key(&format!("{base}.scales")));
        assert!(!overrides.contains_key(&base));
    }

    // MoE quartet (incoherent): the router gate is pulled dense by its
    // expert siblings even though it is alignment-eligible itself.
    for base in [
        "model.layers.2.feed_forward.gate",
        "model.layers.2.feed_forward.switch_mlp.gate_proj",
        "model.layers.2.feed_forward.switch_mlp.up_proj",
        "model.layers.2.feed_forward.switch_mlp.down_proj",
    ] {
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("MoE member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Float32,
            "{base} must stay dense float (whole-quartet coherence)"
        );
        assert!(!weights.contains_key(&format!("{base}.scales")));
        assert!(!overrides.contains_key(base));
    }

    // MoE control quartet: all quantized (forced affine-8 under the sym8
    // default → packed Uint32 + per-layer affine override).
    for base in [
        "model.layers.3.feed_forward.gate",
        "model.layers.3.feed_forward.switch_mlp.gate_proj",
        "model.layers.3.feed_forward.switch_mlp.up_proj",
        "model.layers.3.feed_forward.switch_mlp.down_proj",
    ] {
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("control MoE member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Uint32,
            "{base} must emit forced affine-8 (coherent quartet)"
        );
        assert!(weights.contains_key(&format!("{base}.scales")));
        let ov = overrides
            .get(base)
            .expect("forced-affine member must carry a per-layer override");
        assert_eq!(ov["mode"], "affine");
        assert_eq!(ov["bits"], 8);
    }
}

#[test]
fn sym8_group_coherence_covers_qwen35_moe_switch_and_shared_expert_groups() {
    // qwen3_5_moe's loader builds the switch_mlp trio and the
    // shared_expert trio all-or-none (`if let (Some, Some, Some)` in
    // `qwen3_5_moe/persistence.rs`); a partial trio drops every member to
    // the dense setters. One alignment-ineligible member must therefore
    // force its whole trio dense. The router `.mlp.gate` and
    // `.mlp.shared_expert_gate` resolve per tensor and must NOT be pulled
    // dense by a sibling trio. Real MoE dims are 64-aligned, so only
    // synthetic odd geometry exercises this.
    let hidden = 64i64;
    let odd = 24i64; // % 16 != 0 and % 64 != 0 → can never emit quantized

    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // Layer 0 (incoherent switch trio): gate/up experts are 3-D with
    // K=64 (forced affine-8, would emit); down has K=24 → forced affine
    // then alignment-skipped → the whole trio must stay dense. The
    // router gate in the same layer is per-tensor and must still emit.
    weights.insert("model.layers.0.mlp.gate.weight".into(), w(&[4, hidden]));
    weights.insert(
        "model.layers.0.mlp.switch_mlp.gate_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.0.mlp.switch_mlp.up_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.0.mlp.switch_mlp.down_proj.weight".into(),
        w(&[2, hidden, odd]),
    );
    // Layer 1 (incoherent shared_expert trio): gate/up are sym8-eligible
    // (K=64), down has K=24 (sym8-ineligible → forced affine-8 →
    // alignment-skipped) → the whole trio must stay dense. The
    // shared-expert output gate is per-tensor and must still emit.
    weights.insert(
        "model.layers.1.mlp.shared_expert.gate_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "model.layers.1.mlp.shared_expert.up_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "model.layers.1.mlp.shared_expert.down_proj.weight".into(),
        w(&[hidden, odd]),
    );
    weights.insert(
        "model.layers.1.mlp.shared_expert_gate.weight".into(),
        w(&[1, hidden]),
    );
    // Layer 2 (control): both trios fully 64-aligned → switch experts
    // emit forced affine-8, shared_expert members emit sym8.
    weights.insert(
        "model.layers.2.mlp.switch_mlp.gate_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.2.mlp.switch_mlp.up_proj.weight".into(),
        w(&[2, 16, hidden]),
    );
    weights.insert(
        "model.layers.2.mlp.switch_mlp.down_proj.weight".into(),
        w(&[2, hidden, hidden]),
    );
    weights.insert(
        "model.layers.2.mlp.shared_expert.gate_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "model.layers.2.mlp.shared_expert.up_proj.weight".into(),
        w(&[32, hidden]),
    );
    weights.insert(
        "model.layers.2.mlp.shared_expert.down_proj.weight".into(),
        w(&[hidden, 32]),
    );

    let overrides = quantize_weights(&mut weights, 8, 64, "sym8", false)
        .expect("sym8 quantize with coherence pass must succeed");

    // Incoherent trios: every member dense float, no sidecars, no
    // overrides.
    for base in [
        "model.layers.0.mlp.switch_mlp.gate_proj",
        "model.layers.0.mlp.switch_mlp.up_proj",
        "model.layers.0.mlp.switch_mlp.down_proj",
        "model.layers.1.mlp.shared_expert.gate_proj",
        "model.layers.1.mlp.shared_expert.up_proj",
        "model.layers.1.mlp.shared_expert.down_proj",
    ] {
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("incoherent-trio member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Float32,
            "{base} must stay dense float (whole-trio coherence)"
        );
        assert!(
            !weights.contains_key(&format!("{base}.scales")),
            "{base} must not gain a scales sidecar"
        );
        assert!(
            !overrides.contains_key(base),
            "{base} must not carry a per-layer override"
        );
    }

    // Per-tensor gates next to the incoherent trios must still emit
    // (forced affine-8 via `is_router_gate`) — proves the drop is
    // trio-scoped and the gates are not table members.
    for base in [
        "model.layers.0.mlp.gate",
        "model.layers.1.mlp.shared_expert_gate",
    ] {
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("gate weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Uint32,
            "{base} resolves per tensor and must still quantize affine-8"
        );
        assert!(weights.contains_key(&format!("{base}.scales")));
        let ov = overrides
            .get(base)
            .expect("affine gate under a sym8 default must carry an override");
        assert_eq!(ov["mode"], "affine");
        assert_eq!(ov["bits"], 8);
    }

    // Control switch trio: forced affine-8 (packed Uint32 + override).
    for base in [
        "model.layers.2.mlp.switch_mlp.gate_proj",
        "model.layers.2.mlp.switch_mlp.up_proj",
        "model.layers.2.mlp.switch_mlp.down_proj",
    ] {
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("control switch member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Uint32,
            "{base} (aligned 3-D experts) must emit forced affine-8"
        );
        assert!(weights.contains_key(&format!("{base}.scales")));
        let ov = overrides
            .get(base)
            .expect("forced-affine expert must carry a per-layer override");
        assert_eq!(ov["mode"], "affine");
        assert_eq!(ov["bits"], 8);
    }

    // Control shared_expert trio: genuine sym8 (int8 weight + f32
    // scales, no override — sym8 IS the default here).
    for base in [
        "model.layers.2.mlp.shared_expert.gate_proj",
        "model.layers.2.mlp.shared_expert.up_proj",
        "model.layers.2.mlp.shared_expert.down_proj",
    ] {
        let wt = weights
            .get(&format!("{base}.weight"))
            .expect("control shared member weight present");
        assert_eq!(
            wt.dtype().unwrap(),
            DType::Int8,
            "{base} (aligned 2-D shared expert) must quantize sym8"
        );
        assert!(weights.contains_key(&format!("{base}.scales")));
        assert!(
            !overrides.contains_key(base),
            "sym8-at-default member must not carry an override"
        );
    }
}

#[test]
fn sym8_lfm2_embedding_stays_dense_bf16() {
    // Under a sym8 default with `embed_quantizable=true` (the lfm2 /
    // lfm2_moe convert call), the token embedding must emit NO quant
    // entry at all — dense bf16, no `.scales` sidecar, no per-layer
    // override. A packed (affine) embedding's `embed_tokens.scales` bars
    // the ENTIRE lfm2 compiled path (`quant_embed_supported`), so a
    // forced-affine-8 downgrade would silently demote every sym8 lfm2
    // checkpoint to eager decode.
    let hidden = 64i64;
    let w = |shape: &[i64]| {
        let a = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::Float32)).unwrap();
        a.eval();
        a
    };

    let embed_key = "model.embed_tokens.weight";
    let linear_key = "model.layers.0.self_attn.q_proj.weight";
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(embed_key.into(), w(&[32, hidden]));
    weights.insert(linear_key.into(), w(&[8, hidden]));

    let overrides = quantize_weights(&mut weights, 8, 64, "sym8", true)
        .expect("sym8 quantize with dense embedding must succeed");

    // Embedding: dense float, no sidecars, no override.
    let e = weights.get(embed_key).expect("embedding weight present");
    assert_eq!(
        e.dtype().unwrap(),
        DType::Float32,
        "lfm2 embedding must stay DENSE under a sym8 default (a packed \
         embedding's .scales would bar the whole compiled path)"
    );
    assert!(
        !weights.contains_key("model.embed_tokens.scales"),
        "no .scales sidecar for the embedding under sym8"
    );
    assert!(
        !overrides.contains_key("model.embed_tokens"),
        "no per-layer override for the dense embedding"
    );

    // Control: a plain attention linear in the same map still emits sym8.
    let q = weights.get(linear_key).expect("linear weight present");
    assert_eq!(
        q.dtype().unwrap(),
        DType::Int8,
        "control linear must still quantize sym8"
    );
    assert!(weights.contains_key("model.layers.0.self_attn.q_proj.scales"));

    // Under a NON-sym8 non-affine default
    // (mxfp8), the lfm2 embedding still KEEPS the packed default mode
    // (the `lfm2_embed_keeps_default` behavior — packed Uint32, no
    // forced-affine override).
    let mut weights2: HashMap<String, MxArray> = HashMap::new();
    weights2.insert(embed_key.into(), w(&[32, hidden]));
    let overrides2 =
        quantize_weights(&mut weights2, 8, 32, "mxfp8", true).expect("mxfp8 quantize must succeed");
    let e2 = weights2.get(embed_key).expect("embedding weight present");
    assert_eq!(
        e2.dtype().unwrap(),
        DType::Uint32,
        "lfm2 embedding keeps the packed mxfp8 default (not downgraded, not skipped)"
    );
    assert!(weights2.contains_key("model.embed_tokens.scales"));
    assert!(
        !overrides2.contains_key("model.embed_tokens"),
        "mxfp8 default needs no per-layer override for the embedding"
    );
}

#[test]
fn nvfp4_quantize_roundtrip_is_close_to_original() {
    // NVFP4 is lossy (4 bits, group_size 16) so use loose tolerance.
    // Round-trip: quantize -> dequantize -> compare to original.
    let w = MxArray::random_normal(&[64, 128], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let original: Vec<f32> = w.to_float32().unwrap().to_vec();

    let (packed, scales, biases) = quantize_reference(&w, 16, 4, "nvfp4");
    assert!(biases.is_none(), "NVFP4 must not emit biases");
    let packed_shape: Vec<i64> = packed.shape().unwrap().to_vec();
    assert_eq!(
        packed_shape,
        vec![64, 16],
        "NVFP4 packed shape: 128 / 8 per uint32 = 16 packs per row"
    );
    let scales_shape: Vec<i64> = scales.shape().unwrap().to_vec();
    assert_eq!(
        scales_shape,
        vec![64, 8],
        "NVFP4 scales shape: 128 / group_size 16 = 8 groups per row"
    );
    assert!(
        matches!(scales.dtype().unwrap(), DType::Uint8),
        "NVFP4 scales must be uint8 (E4M3 packed)"
    );

    let mode_c = std::ffi::CString::new("nvfp4").unwrap();
    let dequant_handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            0, // out_dtype = float32
            mode_c.as_ptr(),
        )
    };
    assert!(!dequant_handle.is_null(), "mlx_dequantize for nvfp4 failed");
    let dequant = MxArray::from_handle(dequant_handle, "nvfp4_dequant").unwrap();
    let restored: Vec<f32> = dequant.to_float32().unwrap().to_vec();
    assert_eq!(restored.len(), original.len());
    // Compute relative error tolerance for NVFP4 (4 bits, gs=16 — much
    // higher precision per block than MXFP4 thanks to the finer block).
    // Empirically restored values land within ~0.1 absolute on N(0,
    // 0.02) inputs; we use a generous 0.2 to keep the test stable.
    let max_abs = original
        .iter()
        .zip(&restored)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs < 0.2,
        "NVFP4 round-trip max abs error {} too large",
        max_abs
    );
}

/// Compute relative L2 reconstruction error for a quantize/dequantize
/// round-trip on a given mode. Returns ||W - Q^-1(Q(W))||_2 / ||W||_2.
fn quantize_roundtrip_rel_l2(w: &MxArray, group_size: i32, bits: i32, mode: &str) -> f32 {
    use std::ffi::CString;
    let (packed, scales, biases) = quantize_reference(w, group_size, bits, mode);
    let mode_c = CString::new(mode).unwrap();
    let biases_ptr = biases
        .as_ref()
        .map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
    let dequant_handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases_ptr,
            group_size,
            bits,
            0, // out_dtype = float32
            mode_c.as_ptr(),
        )
    };
    assert!(
        !dequant_handle.is_null(),
        "mlx_dequantize failed for {mode}"
    );
    let dequant = MxArray::from_handle(dequant_handle, "roundtrip_dequant").unwrap();
    let original: Vec<f32> = w.to_float32().unwrap().to_vec();
    let restored: Vec<f32> = dequant.to_float32().unwrap().to_vec();
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in original.iter().zip(restored.iter()) {
        let d = (*a - *b) as f64;
        num += d * d;
        den += (*a as f64) * (*a as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

/// Diagnostic: compare MXFP8 vs affine-8bit round-trip error on a tensor
/// shaped like a Qwen3.5 MoE router gate ([num_experts=256, hidden=2048]).
///
/// Router gate inputs are post-RMSNorm activations with small magnitudes;
/// gate weights are correspondingly small (initialized N(0, 0.02)). The
/// routing softmax + argpartition are extremely sensitive to per-row
/// noise. The Python mlx-lm `quant_predicate` in `qwen3_5.py` keeps gates
/// at 8-bit affine regardless of the global quantization mode for this
/// reason.
///
/// This test documents that MXFP8 (E8M0 per-group power-of-two scale,
/// group_size 32) has materially worse round-trip error than affine
/// 8-bit (per-group scale + bias, group_size 64) on the gate-shaped
/// tensor. Since upstream 02adf7b21 MLX rounds the E8M0 scale up, so no
/// group clips and the gap is E4M3's own grid: measured 4.9x. The check
/// requires at least 4x.
#[test]
fn router_gate_shape_mxfp8_vs_affine_error() {
    // Router gate shape from Qwen3.6-35B-A3B MoE: 256 experts, hidden 2048.
    let w = MxArray::random_normal(&[256, 2048], 0.0, 0.02, Some(DType::Float32)).unwrap();
    w.eval();
    let err_mxfp8 = quantize_roundtrip_rel_l2(&w, 32, 8, "mxfp8");
    let err_affine = quantize_roundtrip_rel_l2(&w, 64, 8, "affine");
    eprintln!(
        "router_gate_shape err: mxfp8={:.6}  affine8={:.6}  ratio={:.2}x",
        err_mxfp8,
        err_affine,
        err_mxfp8 / err_affine.max(1e-9)
    );
    assert!(
        err_mxfp8 > err_affine * 4.0,
        "expected MXFP8 error to be much larger than affine 8-bit on router-gate-shaped tensor; \
         got mxfp8={err_mxfp8}, affine8={err_affine}"
    );
}

// ── LFM2 convert sanitizer ──────────────────────────────────────────────

/// bf16 array filled with `fill`, shaped as given.
fn lfm2_bf16(shape: &[i64], fill: f32) -> MxArray {
    let n: i64 = shape.iter().product();
    let data: Vec<f32> = vec![fill; n.max(0) as usize];
    MxArray::from_float32(&data, shape)
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("astype bf16")
}

/// f32 array filled with `fill` (for `expert_bias`).
fn lfm2_f32(shape: &[i64], fill: f32) -> MxArray {
    let n: i64 = shape.iter().product();
    let data: Vec<f32> = vec![fill; n.max(0) as usize];
    MxArray::from_float32(&data, shape).expect("from_float32")
}

/// Tiny LFM2-MoE config: 3 layers, 1 dense + 2 MoE, 4 experts. Conv layer 0
/// (dense), MoE layers 1 and 2.
fn lfm2_moe_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "lfm2_moe",
        "num_hidden_layers": 3,
        "num_dense_layers": 1,
        "num_experts": 4,
        "tie_word_embeddings": true,
    })
}

/// Build a small HF-style LFM2-MoE param map (keys carry the `model.` prefix
/// exactly as on disk). Layer 0 dense, layers 1-2 MoE.
fn lfm2_moe_hf_params() -> HashMap<String, MxArray> {
    let h = 4i64;
    let inter = 8i64; // dense intermediate
    let moe_inter = 6i64; // expert intermediate
    let experts = 4i64;

    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));
    // Tied output head present on disk — must be dropped.
    p.insert("lm_head.weight".into(), lfm2_bf16(&[16, h], 0.01));

    // Layer 0: dense conv layer.
    p.insert(
        "model.layers.0.operator_norm.weight".into(),
        lfm2_bf16(&[h], 1.0),
    );
    p.insert(
        "model.layers.0.ffn_norm.weight".into(),
        lfm2_bf16(&[h], 1.0),
    );
    // HF conv weight: [channels, 1, kernel] -> must transpose to [channels, kernel, 1].
    p.insert(
        "model.layers.0.conv.conv.weight".into(),
        lfm2_bf16(&[h, 1, 3], 0.5),
    );
    p.insert(
        "model.layers.0.conv.in_proj.weight".into(),
        lfm2_bf16(&[3 * h, h], 0.1),
    );
    p.insert(
        "model.layers.0.conv.out_proj.weight".into(),
        lfm2_bf16(&[h, h], 0.1),
    );
    // Dense feed-forward w1/w2/w3 -> gate/down/up.
    p.insert(
        "model.layers.0.feed_forward.w1.weight".into(),
        lfm2_bf16(&[inter, h], 0.1),
    );
    p.insert(
        "model.layers.0.feed_forward.w2.weight".into(),
        lfm2_bf16(&[h, inter], 0.1),
    );
    p.insert(
        "model.layers.0.feed_forward.w3.weight".into(),
        lfm2_bf16(&[inter, h], 0.1),
    );

    // Layers 1 + 2: MoE (one conv-ish + one attention; operator type is
    // irrelevant to the sanitizer — only the feed_forward matters here).
    for l in 1..=2 {
        let pre = format!("model.layers.{l}");
        p.insert(format!("{pre}.operator_norm.weight"), lfm2_bf16(&[h], 1.0));
        p.insert(format!("{pre}.ffn_norm.weight"), lfm2_bf16(&[h], 1.0));
        // Router gate + expert bias (f32, must stay f32).
        p.insert(
            format!("{pre}.feed_forward.gate.weight"),
            lfm2_bf16(&[experts, h], 0.05),
        );
        p.insert(
            format!("{pre}.feed_forward.expert_bias"),
            lfm2_f32(&[experts], 0.0),
        );
        for e in 0..experts {
            p.insert(
                format!("{pre}.feed_forward.experts.{e}.w1.weight"),
                lfm2_bf16(&[moe_inter, h], 0.1),
            );
            p.insert(
                format!("{pre}.feed_forward.experts.{e}.w2.weight"),
                lfm2_bf16(&[h, moe_inter], 0.1),
            );
            p.insert(
                format!("{pre}.feed_forward.experts.{e}.w3.weight"),
                lfm2_bf16(&[moe_inter, h], 0.1),
            );
        }
    }
    p
}

#[test]
fn lfm2_sanitize_produces_loader_consistent_keys() {
    let cfg = lfm2_moe_config();
    let out = recipe::Lfm2Recipe
        .sanitize(lfm2_moe_hf_params(), &cfg, "bfloat16", true, false)
        .expect("sanitize_lfm2_moe");

    // `model.` prefix KEPT (loader strips it on read).
    assert!(out.contains_key("model.embed_tokens.weight"));
    assert!(out.contains_key("model.embedding_norm.weight"));
    // Must NOT re-prefix to `language_model.model.*`.
    assert!(
        !out.keys().any(|k| k.starts_with("language_model.")),
        "lfm2 keys must not be re-prefixed with language_model.*: {:?}",
        out.keys().collect::<Vec<_>>()
    );

    // lm_head dropped (tied).
    assert!(!out.contains_key("lm_head.weight"));

    // Dense layer 0: w1/w2/w3 renamed.
    assert!(out.contains_key("model.layers.0.feed_forward.gate_proj.weight"));
    assert!(out.contains_key("model.layers.0.feed_forward.down_proj.weight"));
    assert!(out.contains_key("model.layers.0.feed_forward.up_proj.weight"));
    assert!(!out.contains_key("model.layers.0.feed_forward.w1.weight"));
    assert!(!out.contains_key("model.layers.0.feed_forward.w2.weight"));
    assert!(!out.contains_key("model.layers.0.feed_forward.w3.weight"));

    // Conv weight transposed [4,1,3] -> [4,3,1].
    let conv = out
        .get("model.layers.0.conv.conv.weight")
        .expect("conv weight present");
    let shape = conv.shape().expect("shape");
    assert_eq!(
        shape.to_vec(),
        vec![4, 3, 1],
        "conv weight must be transposed"
    );

    // MoE layers 1 + 2: experts stacked into switch_mlp.{proj} [E, out, in].
    for l in 1..=2 {
        let pre = format!("model.layers.{l}");
        for (proj, out_dim, in_dim) in [
            ("gate_proj", 6i64, 4i64),
            ("up_proj", 6i64, 4i64),
            ("down_proj", 4i64, 6i64),
        ] {
            let key = format!("{pre}.feed_forward.switch_mlp.{proj}.weight");
            let stacked = out.get(&key).unwrap_or_else(|| panic!("missing {key}"));
            let shape = stacked.shape().expect("shape");
            assert_eq!(
                shape.to_vec(),
                vec![4, out_dim, in_dim],
                "{key} must be [num_experts, out, in]"
            );
        }
        // Individual expert keys consumed.
        assert!(
            !out.keys()
                .any(|k| k.contains(&format!("layers.{l}.feed_forward.experts."))),
            "individual expert keys for layer {l} must be consumed"
        );
        // Router gate preserved under `feed_forward.gate.weight`.
        assert!(out.contains_key(&format!("{pre}.feed_forward.gate.weight")));
        // expert_bias preserved AND still f32.
        let bias = out
            .get(&format!("{pre}.feed_forward.expert_bias"))
            .expect("expert_bias present");
        assert_eq!(
            bias.dtype().expect("dtype"),
            DType::Float32,
            "expert_bias must stay f32"
        );
    }
}

#[test]
fn lfm2_sanitize_dense_has_no_expert_stacking() {
    // Dense `lfm2` config: no `num_experts` -> no stacking, all feed_forward
    // is dense {gate,up,down}_proj after the rename.
    let cfg = serde_json::json!({
        "model_type": "lfm2",
        "num_hidden_layers": 1,
        "num_dense_layers": 0,
        "tie_word_embeddings": false,
    });
    let h = 4i64;
    let inter = 8i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));
    p.insert(
        "model.layers.0.feed_forward.w1.weight".into(),
        lfm2_bf16(&[inter, h], 0.1),
    );
    p.insert(
        "model.layers.0.feed_forward.w2.weight".into(),
        lfm2_bf16(&[h, inter], 0.1),
    );
    p.insert(
        "model.layers.0.feed_forward.w3.weight".into(),
        lfm2_bf16(&[inter, h], 0.1),
    );

    let out = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", false, false)
        .expect("sanitize dense lfm2");
    assert!(out.contains_key("model.layers.0.feed_forward.gate_proj.weight"));
    assert!(out.contains_key("model.layers.0.feed_forward.up_proj.weight"));
    assert!(out.contains_key("model.layers.0.feed_forward.down_proj.weight"));
    assert!(
        !out.keys().any(|k| k.contains("switch_mlp")),
        "dense lfm2 must not produce switch_mlp keys"
    );
}

#[test]
fn sanitize_lfm2_moe_rejects_per_expert_affine_quant_companions() {
    // A PRE-QUANTIZED per-expert AFFINE source ships `.scales`/`.biases`
    // companions next to a packed `Uint32` `.weight`. The converter only
    // stacks `.weight` into `switch_mlp.*.weight`; the companions would be
    // orphaned, so it MUST fail loud — never silently cast (which would
    // corrupt the packed weight) and never produce a non-loadable map.
    let cfg = lfm2_moe_config(); // 3 layers, 1 dense + 2 MoE, 4 experts.

    let h = 4i64;
    let moe_inter = 6i64;
    let experts = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();

    // Minimal non-expert tensors so the map is plausibly a real checkpoint.
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // MoE layer 1: per-expert AFFINE quant companions on `w1` (renamed to
    // `gate_proj`). Packed `.weight` is `Uint32`; `.scales`/`.biases` are
    // small float companions. The reject is key-name based and fires before
    // any cast, so the exact dtypes/shapes here are only for realism.
    let packed = (moe_inter * h / 8).max(1); // arbitrary small packed length
    for e in 0..experts {
        let pre = format!("model.layers.1.feed_forward.experts.{e}");
        let packed_data: Vec<u32> = vec![0u32; packed as usize];
        p.insert(
            format!("{pre}.w1.weight"),
            MxArray::from_uint32(&packed_data, &[packed]).expect("from_uint32 packed weight"),
        );
        p.insert(format!("{pre}.w1.scales"), lfm2_bf16(&[moe_inter, 1], 1.0));
        p.insert(format!("{pre}.w1.biases"), lfm2_bf16(&[moe_inter, 1], 0.0));
    }

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("per-expert affine quant companions must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("per-expert MoE source is unsupported"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn sanitize_lfm2_moe_rejects_per_expert_fp8_companions() {
    // A PRE-QUANTIZED per-expert FP8 source ships a `weight_scale_inv` scale
    // sidecar (the loader's FP8 dequant key) next to a raw FP8/U8 `.weight`.
    // The converter only stacks `.weight` into `switch_mlp.*.weight`; the
    // `weight_scale_inv` companions would be left orphaned under
    // `experts.{e}.*`, and Step 3's float-only guard would skip the non-float
    // weight — producing a raw quantized `switch_mlp.*.weight` with orphaned
    // per-expert scale sidecars (silent corrupted inference). It MUST fail
    // loud. NB Step-1's substring rename rewrites `w1.weight_scale_inv` →
    // `gate_proj.weight_scale_inv` (because `w1.weight` is a substring), so at
    // the reject point the sidecar is `...gate_proj.weight_scale_inv`.
    let cfg = lfm2_moe_config(); // 3 layers, 1 dense + 2 MoE, 4 experts.

    let h = 4i64;
    let moe_inter = 6i64;
    let experts = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();

    // Minimal non-expert tensors so the map is plausibly a real checkpoint.
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // MoE layer 1: per-expert FP8 companions on `w1` (renamed to
    // `gate_proj`). The reject is key-name based and fires before any cast,
    // so the exact dtypes/shapes here are only for realism: a tiny 1-D array
    // whose length matches its element count avoids `from_*` panics.
    let n = moe_inter * h; // weight element count
    for e in 0..experts {
        let pre = format!("model.layers.1.feed_forward.experts.{e}");
        let weight_data: Vec<f32> = vec![0.0f32; n as usize];
        p.insert(
            format!("{pre}.w1.weight"),
            MxArray::from_float32(&weight_data, &[n]).expect("from_float32 fp8 weight"),
        );
        // FP8 scale sidecar (`weight_scale_inv`). Tiny 1-D scale array.
        p.insert(
            format!("{pre}.w1.weight_scale_inv"),
            lfm2_bf16(&[moe_inter], 1.0),
        );
    }

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("per-expert fp8 quant companions must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("per-expert MoE source is unsupported"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn sanitize_lfm2_moe_rejects_per_expert_packed_weight_without_sidecar() {
    // The hardest variant: a PRE-QUANTIZED per-expert source whose `.weight`
    // is packed (`Uint32`/`Uint8`) but ships NO recognized sidecar
    // (`.scales`/`.biases`/`weight_scale_inv`). The name-based reject can't see
    // it, so the dtype guard inside the stacking loop must catch it — otherwise
    // the raw packed weight would be stacked into `switch_mlp.*.weight` with no
    // `.scales`, then loaded as a plain bf16 SwitchGLU weight → garbage.
    let cfg = lfm2_moe_config(); // 3 layers, 1 dense + 2 MoE, 4 experts.

    let h = 4i64;
    let moe_inter = 6i64;
    let experts = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();

    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // MoE layer 1: per-expert packed `w1`/`w2`/`w3` weights (`Uint32`), no
    // sidecars at all. A 1-D array whose length matches its element count
    // avoids `from_*` panics; the dtype guard fires on the first expert.
    let packed = (moe_inter * h / 8).max(1);
    for e in 0..experts {
        let pre = format!("model.layers.1.feed_forward.experts.{e}");
        for w in ["w1", "w2", "w3"] {
            let packed_data: Vec<u32> = vec![0u32; packed as usize];
            p.insert(
                format!("{pre}.{w}.weight"),
                MxArray::from_uint32(&packed_data, &[packed]).expect("from_uint32 packed weight"),
            );
        }
    }

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("per-expert packed weight without sidecar must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("per-expert MoE source is unsupported"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn qwen_vision_preflight_rejects_malformed_metadata_before_mutation() {
    let key = "model.visual.blocks.0.attn.qkv.weight";
    let weight = MxArray::ones(&[4, 4], Some(DType::BFloat16)).unwrap();
    let original_handle = weight.as_raw_ptr();
    let weights = HashMap::from([(key.to_string(), weight)]);

    for config in [
        serde_json::json!({"quantization": "affine"}),
        serde_json::json!({"quantization": {"mode": 7, "bits": 8, "group_size": 32}}),
        serde_json::json!({"quantization": {"mode": "typo", "bits": 8, "group_size": 32}}),
    ] {
        let err = recipe::qwen_vision_quantization_preflight(&weights, &config)
            .expect_err("malformed source quantization metadata must reject");
        let msg = err.to_string();
        assert!(
            msg.contains("quantization") || msg.contains("quantization mode"),
            "unexpected preflight error: {msg}"
        );
        assert_eq!(
            weights[key].as_raw_ptr(),
            original_handle,
            "preflight failure must not replace or mutate the source vision array"
        );
    }

    // The production sanitizer must run the same borrowed preflight before
    // consuming/remapping the tensor map.
    let err = recipe::Qwen35Recipe { is_moe: true }
        .sanitize(
            weights,
            &serde_json::json!({"quantization": {"mode": false}}),
            "bfloat16",
            true,
            false,
        )
        .err()
        .expect("sanitize must reject malformed metadata before transforms");
    assert!(err.to_string().contains("quantization mode"));

    let err = recipe::checked_qwen_vision_dequant_handle(
        std::ptr::null_mut(),
        "vision_tower.blocks.0.attn.qkv.weight",
    )
    .err()
    .expect("a null dequant handle must abort conversion");
    assert!(
        err.to_string().contains("dense-only loader"),
        "null dequant must fail closed, got: {err}"
    );
}

#[test]
fn qwen_vision_preflight_rejects_per_layer_override_before_dequantization() {
    let base = "model.visual.blocks.0.attn.qkv";
    let weight_key = format!("{base}.weight");
    let scales_key = format!("{base}.scales");
    let biases_key = format!("{base}.biases");
    let weights = HashMap::from([
        (
            weight_key.clone(),
            MxArray::from_uint32(&[0u32; 8], &[2, 4]).unwrap(),
        ),
        (
            scales_key.clone(),
            MxArray::ones(&[2, 2], Some(DType::BFloat16)).unwrap(),
        ),
        (
            biases_key.clone(),
            MxArray::zeros(&[2, 2], Some(DType::BFloat16)).unwrap(),
        ),
    ]);
    let handles = [&weight_key, &scales_key, &biases_key].map(|key| weights[key].as_raw_ptr());
    let config = serde_json::json!({
        "quantization": {
            "mode": "affine",
            "bits": 8,
            "group_size": 32,
            "model.visual.blocks.0.attn.qkv": {
                "mode": "mxfp8",
                "bits": 8,
                "group_size": 32
            }
        }
    });

    let err = recipe::qwen_vision_quantization_preflight(&weights, &config)
        .expect_err("mixed/per-layer vision quantization must reject");
    assert!(err.to_string().contains("per-layer quantization overrides"));
    for (key, expected) in [&weight_key, &scales_key, &biases_key]
        .into_iter()
        .zip(handles)
    {
        assert_eq!(
            weights[key].as_raw_ptr(),
            expected,
            "preflight must leave the complete vision quant group untouched"
        );
    }

    let err = recipe::qwen_vision_quantization_preflight(&weights, &serde_json::json!({}))
        .expect_err("packed vision storage without metadata must not guess affine 8/32");
    assert!(
        err.to_string()
            .contains("no explicit uniform mode/bits/group_size metadata"),
        "unexpected missing-metadata error: {err}"
    );
}

#[test]
fn qwen_vision_uniform_affine_dequant_and_bf16_passthrough_remain_supported() {
    let mode = std::ffi::CString::new("affine").unwrap();
    let source = MxArray::random_normal(&[4, 64], 0.0, 0.02, Some(DType::BFloat16)).unwrap();
    let (packed, scales, biases) =
        quantize_with_optional_tiling(&source, 32, 8, mode.as_c_str(), "model.visual.proj.weight")
            .unwrap();
    let mut weights = HashMap::from([
        ("model.visual.proj.weight".to_string(), packed),
        ("model.visual.proj.scales".to_string(), scales),
        (
            "model.visual.proj.biases".to_string(),
            biases.expect("affine quantization emits biases"),
        ),
        (
            "model.visual.norm.weight".to_string(),
            MxArray::ones(&[4], Some(DType::BFloat16)).unwrap(),
        ),
    ]);
    let config = serde_json::json!({
        "num_experts": 2,
        "num_hidden_layers": 0,
        "quantization": {"mode": "affine", "bits": 8, "group_size": 32}
    });

    let out = recipe::Qwen35Recipe { is_moe: true }
        .sanitize(
            std::mem::take(&mut weights),
            &config,
            "bfloat16",
            true,
            false,
        )
        .expect("uniform affine vision source must dequantize");
    assert_eq!(
        out["vision_tower.proj.weight"].dtype().unwrap(),
        DType::BFloat16
    );
    assert!(!out.contains_key("vision_tower.proj.scales"));
    assert!(!out.contains_key("vision_tower.proj.biases"));
    assert_eq!(
        out["vision_tower.norm.weight"].dtype().unwrap(),
        DType::BFloat16,
        "ordinary BF16 vision tensors must remain supported"
    );
}

fn qwen_bf16_individual_experts() -> HashMap<String, MxArray> {
    let mut weights = HashMap::new();
    for expert in 0..2 {
        for (proj, shape) in [
            ("gate_proj", [3, 4]),
            ("up_proj", [3, 4]),
            ("down_proj", [4, 3]),
        ] {
            weights.insert(
                format!("model.layers.0.mlp.experts.{expert}.{proj}.weight"),
                MxArray::ones(&shape, Some(DType::BFloat16)).unwrap(),
            );
        }
    }
    weights
}

#[test]
fn qwen_individual_expert_preflight_rejects_quantized_groups_before_stacking() {
    let key = "model.layers.0.mlp.experts.0.gate_proj.weight";
    let scale_key = "model.layers.0.mlp.experts.0.gate_proj.scales";
    let weight = MxArray::ones(&[3, 4], Some(DType::BFloat16)).unwrap();
    let original_handle = weight.as_raw_ptr();
    let weights = HashMap::from([
        (key.to_string(), weight),
        (
            scale_key.to_string(),
            MxArray::ones(&[3, 1], Some(DType::BFloat16)).unwrap(),
        ),
    ]);

    let err = recipe::reject_prequantized_qwen_individual_experts(&weights)
        .expect_err("individual expert sidecars must reject");
    assert!(err.to_string().contains("pre-quantized individual expert"));
    assert_eq!(
        weights[key].as_raw_ptr(),
        original_handle,
        "borrowed expert preflight must run before stacking/removal"
    );

    let packed_key = "model.layers.0.mlp.experts.0.up_proj.weight";
    let packed = HashMap::from([(
        packed_key.to_string(),
        MxArray::from_uint32(&[0u32; 4], &[2, 2]).unwrap(),
    )]);
    let err = recipe::reject_prequantized_qwen_individual_experts(&packed)
        .expect_err("sidecarless packed individual expert must reject");
    assert!(err.to_string().contains("non-float dtype"));

    let err = recipe::Qwen35Recipe { is_moe: true }
        .sanitize(
            weights,
            &serde_json::json!({"num_experts": 2, "num_hidden_layers": 1}),
            "bfloat16",
            true,
            false,
        )
        .err()
        .expect("production sanitizer must wire the expert preflight");
    assert!(err.to_string().contains("pre-quantized individual expert"));
}

#[test]
fn qwen_prestacked_quantized_expert_groups_split_all_companions() {
    let mut weights = HashMap::new();
    let gate_up_weight: Vec<u32> = (0..24).collect();
    let gate_up_scales: Vec<f32> = (0..12).map(|value| value as f32).collect();
    let gate_up_biases: Vec<u16> = (0..12)
        .map(|value| half::f16::from_f32(value as f32).to_bits())
        .collect();
    weights.insert(
        "model.layers.0.mlp.experts.gate_up_proj.weight".to_string(),
        MxArray::from_uint32(&gate_up_weight, &[2, 6, 2]).unwrap(),
    );
    weights.insert(
        "model.layers.0.mlp.experts.gate_up_proj.scales".to_string(),
        MxArray::from_float32(&gate_up_scales, &[2, 6, 1])
            .unwrap()
            .astype(DType::Int8)
            .unwrap(),
    );
    weights.insert(
        "model.layers.0.mlp.experts.gate_up_proj.biases".to_string(),
        MxArray::from_float16(&gate_up_biases, &[2, 6, 1]).unwrap(),
    );

    weights.insert(
        "model.layers.0.mlp.experts.down_proj.weight".to_string(),
        MxArray::from_uint32(&(100..116).collect::<Vec<_>>(), &[2, 4, 2]).unwrap(),
    );
    weights.insert(
        "model.layers.0.mlp.experts.down_proj.scales".to_string(),
        MxArray::from_float32(&[1.0; 8], &[2, 4, 1])
            .unwrap()
            .astype(DType::Int8)
            .unwrap(),
    );
    weights.insert(
        "model.layers.0.mlp.experts.down_proj.biases".to_string(),
        MxArray::from_float16(&[half::f16::ONE.to_bits(); 8], &[2, 4, 1]).unwrap(),
    );

    let out = recipe::Qwen35Recipe { is_moe: true }
        .sanitize(
            weights,
            &serde_json::json!({"num_experts": 2, "num_hidden_layers": 1}),
            "bfloat16",
            true,
            false,
        )
        .expect("pre-stacked quantized experts must normalize as complete groups");

    let prefix = "language_model.model.layers.0.mlp.switch_mlp";
    for projection in ["gate_proj", "up_proj"] {
        let weight = &out[&format!("{prefix}.{projection}.weight")];
        let scales = &out[&format!("{prefix}.{projection}.scales")];
        let biases = &out[&format!("{prefix}.{projection}.biases")];
        assert_eq!(weight.shape().unwrap().to_vec(), vec![2, 3, 2]);
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        assert_eq!(scales.shape().unwrap().to_vec(), vec![2, 3, 1]);
        assert_eq!(scales.dtype().unwrap(), DType::Int8);
        assert_eq!(biases.shape().unwrap().to_vec(), vec![2, 3, 1]);
        assert_eq!(biases.dtype().unwrap(), DType::Float16);
    }
    assert_eq!(
        out[&format!("{prefix}.gate_proj.weight")]
            .to_uint32()
            .unwrap()
            .to_vec(),
        vec![0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17],
        "gate codes must take the first half of each expert's fused output axis"
    );
    assert_eq!(
        out[&format!("{prefix}.up_proj.weight")]
            .to_uint32()
            .unwrap()
            .to_vec(),
        vec![6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23],
        "up codes must take the second half of each expert's fused output axis"
    );
    for suffix in ["weight", "scales", "biases"] {
        assert_eq!(
            out[&format!("{prefix}.down_proj.{suffix}")]
                .shape()
                .unwrap()
                .to_vec(),
            if suffix == "weight" {
                vec![2, 4, 2]
            } else {
                vec![2, 4, 1]
            },
        );
    }
    assert!(
        !out.keys()
            .any(|key| key.contains(".experts.gate_up_proj") || key.contains(".experts.down_proj")),
        "all pre-stacked source companions must be consumed"
    );
}

#[test]
fn qwen_bf16_individual_stacking_and_quantized_stacked_artifacts_remain_supported() {
    let config = serde_json::json!({"num_experts": 2, "num_hidden_layers": 1});
    let out = recipe::Qwen35Recipe { is_moe: true }
        .sanitize(
            qwen_bf16_individual_experts(),
            &config,
            "bfloat16",
            true,
            false,
        )
        .expect("BF16 individual experts must still stack");
    for (proj, expected) in [
        ("gate_proj", vec![2, 3, 4]),
        ("up_proj", vec![2, 3, 4]),
        ("down_proj", vec![2, 4, 3]),
    ] {
        let key = format!("language_model.model.layers.0.mlp.switch_mlp.{proj}.weight");
        assert_eq!(out[&key].shape().unwrap().to_vec(), expected);
    }
    assert!(!out.keys().any(|key| key.contains(".mlp.experts.")));

    // Converter-produced already-stacked affine storage is canonical and
    // must not be caught by the numeric `experts.{N}` guard.
    let mode = std::ffi::CString::new("affine").unwrap();
    let source = MxArray::random_normal(&[2, 4, 64], 0.0, 0.02, Some(DType::BFloat16)).unwrap();
    let (weight, scales, biases) = quantize_with_optional_tiling(
        &source,
        64,
        4,
        mode.as_c_str(),
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
    )
    .unwrap();
    let base = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let stacked = HashMap::from([
        (format!("{base}.weight"), weight),
        (format!("{base}.scales"), scales),
        (
            format!("{base}.biases"),
            biases.expect("affine quantization emits biases"),
        ),
    ]);
    let out = recipe::Qwen35Recipe { is_moe: true }
        .sanitize(
            stacked,
            &serde_json::json!({
                "num_experts": 2,
                "num_hidden_layers": 1,
                "quantization": {"mode": "affine", "bits": 4, "group_size": 64}
            }),
            "bfloat16",
            true,
            false,
        )
        .expect("already-stacked quantized artifact must remain supported");
    assert_eq!(
        out[&format!("{base}.weight")].dtype().unwrap(),
        DType::Uint32
    );
    assert!(out.contains_key(&format!("{base}.scales")));
    assert!(out.contains_key(&format!("{base}.biases")));
}

#[test]
fn sanitize_qwen35_moe_fp8_branch_preserves_sym8_scales() {
    // MIXED checkpoint: ONE FP8 pair anywhere flips the sanitizer into the
    // has_fp8 branch. Its post-dequant cast loop must NOT astype every
    // remaining float — a pre-quantized sym8 pair's mandatory Float32
    // `.scales` sidecar must stay Float32, because
    // `try_build_sym8_quantized_linear` hard-rejects non-Float32 scales and
    // the checkpoint would be unloadable. The FP8 branch must apply the
    // same `.scales`/`.biases`/quantized-base skips as the non-FP8 branch
    // while still casting ordinary floats and dequantizing FP8.
    let cfg = serde_json::json!({"num_experts": 2, "num_hidden_layers": 2});

    let mut weights: HashMap<String, MxArray> = HashMap::new();

    // FP8 pair: `from_fp8` requires Uint8 (FP8 E4M3 bytes); `dequant_fp8`
    // pads [8, 16] up to one 128x128 block, so scale_inv is the
    // [m_blocks, n_blocks] = [1, 1] grid.
    weights.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        MxArray::from_float32(&vec![0.0f32; 128], &[8, 16])
            .expect("from_float32 fp8 weight")
            .astype(DType::Uint8)
            .expect("astype uint8"),
    );
    weights.insert(
        "model.layers.0.mlp.down_proj.weight_scale_inv".into(),
        MxArray::from_float32(&[1.0f32], &[1, 1]).expect("from_float32 scale_inv"),
    );

    // Valid pre-quantized sym8 pair on a different prefix: Int8 [N, K]
    // weight + mandatory Float32 [N] scales.
    weights.insert(
        "model.layers.1.self_attn.q_proj.weight".into(),
        MxArray::from_float32(&vec![1.0f32; 128], &[8, 16])
            .expect("from_float32 sym8 weight")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    weights.insert(
        "model.layers.1.self_attn.q_proj.scales".into(),
        MxArray::from_float32(&[0.5f32; 8], &[8]).expect("from_float32 sym8 scales"),
    );

    // Ordinary float tensor: must still be cast to the target dtype.
    // All-zeros also keeps the Step-4 `already_sanitized` probe on the
    // raw-HF path (first element 0.0 < 0.5).
    weights.insert(
        "model.layers.1.input_layernorm.weight".into(),
        MxArray::from_float32(&[0.0f32; 8], &[8]).expect("from_float32 layernorm"),
    );

    let out = recipe::Qwen35Recipe { is_moe: false }
        .sanitize(weights, &cfg, "bfloat16", true, false)
        .expect("sanitize must succeed");

    // Step 1 re-prefixes `model.layers.*` → `language_model.model.layers.*`.
    // (a) sym8 scales survive as Float32 — the loader contract.
    let scales = out
        .get("language_model.model.layers.1.self_attn.q_proj.scales")
        .expect("sym8 scales must survive the FP8 branch");
    assert_eq!(
        scales.dtype().expect("scales dtype"),
        DType::Float32,
        "sym8 .scales must stay Float32 in the has_fp8 cast loop"
    );
    // (b) sym8 packed weight stays Int8 (float-only rule).
    let q_weight = out
        .get("language_model.model.layers.1.self_attn.q_proj.weight")
        .expect("sym8 weight must survive");
    assert_eq!(q_weight.dtype().expect("weight dtype"), DType::Int8);
    // (c) ordinary float tensors are still cast to the target dtype.
    let norm = out
        .get("language_model.model.layers.1.input_layernorm.weight")
        .expect("layernorm must survive");
    assert_eq!(norm.dtype().expect("norm dtype"), DType::BFloat16);
    // (d) the FP8 pair was dequantized: sidecar gone, weight at target dtype.
    assert!(
        !out.keys().any(|k| k.contains("weight_scale_inv")),
        "FP8 scale_inv sidecar must be consumed by dequant"
    );
    let dq = out
        .get("language_model.model.layers.0.mlp.down_proj.weight")
        .expect("dequantized FP8 weight must survive");
    assert_eq!(dq.dtype().expect("dequant dtype"), DType::BFloat16);
}

/// The FP8-branch `.scales` skip must NOT preserve sym8-shaped sidecars
/// unconditionally: an Int8 weight whose [N] scales arrive as
/// BFloat16/Float16 would pass through as-is, and the strict sym8 loader
/// (`try_build_sym8_quantized_linear`) would reject the output.
/// Half-precision [N] scales next to an Int8 [N,K] weight are unambiguous
/// sym8 intent, so they must be NORMALIZED to Float32 (a lossless upcast)
/// regardless of the target dtype.
#[test]
fn sanitize_qwen35_moe_fp8_branch_normalizes_half_precision_sym8_scales() {
    let cfg = serde_json::json!({"num_experts": 2, "num_hidden_layers": 2});

    // `sanitize_qwen35_moe` consumes its map, so rebuild per target.
    let build = || {
        let mut weights: HashMap<String, MxArray> = HashMap::new();

        // FP8 pair: flips the sanitizer into the has_fp8 branch.
        weights.insert(
            "model.layers.0.mlp.down_proj.weight".into(),
            MxArray::from_float32(&vec![0.0f32; 128], &[8, 16])
                .expect("from_float32 fp8 weight")
                .astype(DType::Uint8)
                .expect("astype uint8"),
        );
        weights.insert(
            "model.layers.0.mlp.down_proj.weight_scale_inv".into(),
            MxArray::from_float32(&[1.0f32], &[1, 1]).expect("from_float32 scale_inv"),
        );

        // sym8-shaped pair with HALF-PRECISION scales: Int8 [N, K] weight
        // + BFloat16 [N] scales (0.5 is exactly representable in bf16, so
        // the upcast must round-trip the value exactly).
        weights.insert(
            "model.layers.1.self_attn.q_proj.weight".into(),
            MxArray::from_float32(&vec![1.0f32; 128], &[8, 16])
                .expect("from_float32 sym8 weight")
                .astype(DType::Int8)
                .expect("astype int8"),
        );
        weights.insert(
            "model.layers.1.self_attn.q_proj.scales".into(),
            MxArray::from_float32(&[0.5f32; 8], &[8])
                .expect("from_float32 sym8 scales")
                .astype(DType::BFloat16)
                .expect("astype bf16"),
        );

        // All-zeros keeps the Step-4 `already_sanitized` probe on the
        // raw-HF path (first element 0.0 < 0.5).
        weights.insert(
            "model.layers.1.input_layernorm.weight".into(),
            MxArray::from_float32(&[0.0f32; 8], &[8]).expect("from_float32 layernorm"),
        );
        weights
    };

    for target in ["bfloat16", "float32"] {
        let out = recipe::Qwen35Recipe { is_moe: false }
            .sanitize(build(), &cfg, target, true, false)
            .expect("sanitize must succeed");

        // Step 1 re-prefixes `model.layers.*` → `language_model.model.layers.*`.
        let scales = out
            .get("language_model.model.layers.1.self_attn.q_proj.scales")
            .expect("sym8 scales must survive the FP8 branch");
        assert_eq!(
            scales.dtype().expect("scales dtype"),
            DType::Float32,
            "half-precision sym8 .scales must be normalized to Float32 (target {target})"
        );
        let vals: Vec<f32> = scales.to_float32().expect("scales values").to_vec();
        assert!(
            vals.iter().all(|&v| v == 0.5),
            "normalize must be a lossless upcast (target {target}): {vals:?}"
        );
        let q_weight = out
            .get("language_model.model.layers.1.self_attn.q_proj.weight")
            .expect("sym8 weight must survive");
        assert_eq!(
            q_weight.dtype().expect("weight dtype"),
            DType::Int8,
            "sym8 weight must stay Int8 (target {target})"
        );
    }
}

/// Malformed sym8-like storage (Int8 weight + Uint8 [N] scales) can be
/// neither preserved nor losslessly normalized — whatever the sanitizer
/// emits, the strict loaders reject it — so convert must fail loud
/// naming the tensor instead of writing unloadable output.
#[test]
fn sanitize_qwen35_moe_fp8_branch_rejects_malformed_sym8_scales() {
    let cfg = serde_json::json!({"num_experts": 2, "num_hidden_layers": 2});
    let mut weights: HashMap<String, MxArray> = HashMap::new();

    // FP8 pair: flips the sanitizer into the has_fp8 branch.
    weights.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        MxArray::from_float32(&vec![0.0f32; 128], &[8, 16])
            .expect("from_float32 fp8 weight")
            .astype(DType::Uint8)
            .expect("astype uint8"),
    );
    weights.insert(
        "model.layers.0.mlp.down_proj.weight_scale_inv".into(),
        MxArray::from_float32(&[1.0f32], &[1, 1]).expect("from_float32 scale_inv"),
    );

    // Int8 [N, K] weight + Uint8 [N] scales: sym8-like but unloadable.
    weights.insert(
        "model.layers.1.self_attn.q_proj.weight".into(),
        MxArray::from_float32(&vec![1.0f32; 128], &[8, 16])
            .expect("from_float32 sym8 weight")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    weights.insert(
        "model.layers.1.self_attn.q_proj.scales".into(),
        MxArray::from_float32(&[0.0f32; 8], &[8])
            .expect("from_float32 scales")
            .astype(DType::Uint8)
            .expect("astype uint8"),
    );

    let err = recipe::Qwen35Recipe { is_moe: false }
        .sanitize(weights, &cfg, "bfloat16", true, false)
        .err()
        .expect("Uint8 .scales next to an Int8 .weight must be rejected");
    let msg = err.to_string();
    // Step 1 re-prefixes the key before the cast loop sees it.
    assert!(
        msg.contains("language_model.model.layers.1.self_attn.q_proj.scales"),
        "error must name the malformed tensor: {msg}"
    );
    assert!(
        msg.contains("well-formed checkpoint"),
        "error must point at the recovery path: {msg}"
    );
}

/// On the NON-FP8 branch, a blanket `.scales` skip in the cast loop would
/// pass a pre-quantized sym8 pair whose [N] scales arrived as
/// BFloat16/Float16 through unnormalized — and the strict sym8 loader
/// (`try_build_sym8_quantized_linear`) would reject the output.
/// Half-precision [N] scales next to an Int8 [N,K] weight are unambiguous
/// sym8 intent and must be NORMALIZED to Float32 (a lossless upcast),
/// exactly like the has_fp8 branch.
#[test]
fn sanitize_qwen35_moe_nonfp8_branch_normalizes_half_precision_sym8_scales() {
    // NO `weight_scale_inv` key anywhere → has_fp8 = false → the else
    // branch under test.
    let cfg = serde_json::json!({"num_experts": 2, "num_hidden_layers": 2});
    let mut weights: HashMap<String, MxArray> = HashMap::new();

    // sym8-shaped pair with HALF-PRECISION scales: Int8 [N, K] weight
    // + BFloat16 [N] scales (0.5 is exactly representable in bf16, so
    // the upcast must round-trip the value exactly).
    weights.insert(
        "model.layers.1.self_attn.q_proj.weight".into(),
        MxArray::from_float32(&vec![1.0f32; 512], &[8, 64])
            .expect("from_float32 sym8 weight")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    weights.insert(
        "model.layers.1.self_attn.q_proj.scales".into(),
        MxArray::from_float32(&[0.5f32; 8], &[8])
            .expect("from_float32 sym8 scales")
            .astype(DType::BFloat16)
            .expect("astype bf16"),
    );

    // Ordinary float tensor: must still be cast to the target dtype.
    // All-zeros also keeps the Step-4 `already_sanitized` probe on the
    // raw-HF path (first element 0.0 < 0.5).
    weights.insert(
        "model.layers.1.input_layernorm.weight".into(),
        MxArray::from_float32(&[0.0f32; 8], &[8]).expect("from_float32 layernorm"),
    );

    let out = recipe::Qwen35Recipe { is_moe: false }
        .sanitize(weights, &cfg, "bfloat16", true, false)
        .expect("sanitize must succeed");

    // Step 1 re-prefixes `model.layers.*` → `language_model.model.layers.*`.
    let scales = out
        .get("language_model.model.layers.1.self_attn.q_proj.scales")
        .expect("sym8 scales must survive the non-FP8 branch");
    assert_eq!(
        scales.dtype().expect("scales dtype"),
        DType::Float32,
        "half-precision sym8 .scales must be normalized to Float32"
    );
    let vals: Vec<f32> = scales.to_float32().expect("scales values").to_vec();
    assert!(
        vals.iter().all(|&v| v == 0.5),
        "normalize must be a lossless upcast: {vals:?}"
    );
    let q_weight = out
        .get("language_model.model.layers.1.self_attn.q_proj.weight")
        .expect("sym8 weight must survive");
    assert_eq!(q_weight.dtype().expect("weight dtype"), DType::Int8);
    // Ordinary float tensors are still cast to the target dtype.
    let norm = out
        .get("language_model.model.layers.1.input_layernorm.weight")
        .expect("layernorm must survive");
    assert_eq!(norm.dtype().expect("norm dtype"), DType::BFloat16);
}

/// Malformed sym8-like storage (Int8 weight + Uint8 [N] scales) on the
/// NON-FP8 branch must make convert fail loud naming the tensor, rather
/// than passing the blanket `.scales` skip and emitting output every strict
/// loader rejects.
#[test]
fn sanitize_qwen35_moe_nonfp8_branch_rejects_malformed_sym8_scales() {
    // NO `weight_scale_inv` key anywhere → has_fp8 = false.
    let cfg = serde_json::json!({"num_experts": 2, "num_hidden_layers": 2});
    let mut weights: HashMap<String, MxArray> = HashMap::new();

    // Int8 [N, K] weight + Uint8 [N] scales: sym8-like but unloadable.
    weights.insert(
        "model.layers.1.self_attn.q_proj.weight".into(),
        MxArray::from_float32(&vec![1.0f32; 512], &[8, 64])
            .expect("from_float32 sym8 weight")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    weights.insert(
        "model.layers.1.self_attn.q_proj.scales".into(),
        MxArray::from_float32(&[0.0f32; 8], &[8])
            .expect("from_float32 scales")
            .astype(DType::Uint8)
            .expect("astype uint8"),
    );

    let err = recipe::Qwen35Recipe { is_moe: false }
        .sanitize(weights, &cfg, "bfloat16", true, false)
        .err()
        .expect("Uint8 .scales next to an Int8 .weight must be rejected");
    let msg = err.to_string();
    // Step 1 re-prefixes the key before the cast loop sees it.
    assert!(
        msg.contains("language_model.model.layers.1.self_attn.q_proj.scales"),
        "error must name the malformed tensor: {msg}"
    );
    assert!(
        msg.contains("well-formed checkpoint"),
        "error must point at the recovery path: {msg}"
    );
}

// ── --q-mtp split: drafter extraction + directory writer ──────────────

fn f32_vec(arr: &MxArray) -> Vec<f32> {
    // Lazy arrays (e.g. freshly reloaded from safetensors) must be eval'd
    // before per-element extraction.
    arr.eval();
    let n = arr.size().unwrap() as usize;
    (0..n).map(|i| arr.item_at_float32(i).unwrap()).collect()
}

/// Build a tiny synthetic post-sanitization weight map: a couple of body
/// tensors plus a dense MTP head with bare `mtp.*` keys, with the +1.0 norm
/// shift already baked (norm ≈ 1.0). Mirrors the on-disk layout convert
/// produces just before the split extraction runs.
fn synthetic_split_weights() -> HashMap<String, MxArray> {
    let mut w: HashMap<String, MxArray> = HashMap::new();
    // Body tensors (must survive, must not be touched).
    w.insert(
        "language_model.model.embed_tokens.weight".to_string(),
        MxArray::from_float32(&[0.1, 0.2, 0.3, 0.4], &[2, 2]).unwrap(),
    );
    w.insert(
        "language_model.model.layers.0.input_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.0, 1.0], &[2]).unwrap(),
    );
    // MTP head — bare `mtp.*`, shift already baked.
    w.insert(
        "mtp.fc.weight".to_string(),
        MxArray::from_float32(&[0.5, -0.5, 0.25, -0.25], &[2, 2]).unwrap(),
    );
    w.insert(
        "mtp.pre_fc_norm_embedding.weight".to_string(),
        MxArray::from_float32(&[1.01, 0.99], &[2]).unwrap(),
    );
    w.insert(
        "mtp.pre_fc_norm_hidden.weight".to_string(),
        MxArray::from_float32(&[1.02, 0.98], &[2]).unwrap(),
    );
    w.insert(
        "mtp.norm.weight".to_string(),
        MxArray::from_float32(&[1.03, 0.97], &[2]).unwrap(),
    );
    // Shifted (mean ≈ 1.0).
    w.insert(
        "mtp.layers.0.input_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.04, 1.06], &[2]).unwrap(),
    );
    w.insert(
        "mtp.layers.0.post_attention_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.0, 1.0], &[2]).unwrap(),
    );
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        w.insert(
            format!("mtp.layers.0.self_attn.{proj}.weight"),
            MxArray::from_float32(&[0.1, 0.2, 0.3, 0.4], &[2, 2]).unwrap(),
        );
    }
    w.insert(
        "mtp.layers.0.self_attn.q_norm.weight".to_string(),
        MxArray::from_float32(&[1.0, 1.0], &[2]).unwrap(),
    );
    w.insert(
        "mtp.layers.0.self_attn.k_norm.weight".to_string(),
        MxArray::from_float32(&[1.0, 1.0], &[2]).unwrap(),
    );
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        w.insert(
            format!("mtp.layers.0.mlp.{proj}.weight"),
            MxArray::from_float32(&[0.5, 0.6, 0.7, 0.8], &[2, 2]).unwrap(),
        );
    }
    for v in w.values() {
        v.eval();
    }
    w
}

#[test]
fn split_extract_yields_bare_keys_and_strips_body() {
    let mut weights = synthetic_split_weights();
    // Snapshot the inline mtp.fc.weight for the byte-equality check.
    let inline_fc = f32_vec(weights.get("mtp.fc.weight").unwrap());

    let drafter = extract_mtp_drafter_tensors(&mut weights).unwrap();

    // (b) body has ZERO mtp.* keys.
    assert!(
        !weights.keys().any(|k| is_mtp_key(k)),
        "body still contains mtp.* keys: {:?}",
        weights.keys().filter(|k| is_mtp_key(k)).collect::<Vec<_>>()
    );
    // Body tensors survive.
    assert!(weights.contains_key("language_model.model.embed_tokens.weight"));
    assert!(weights.contains_key("language_model.model.layers.0.input_layernorm.weight"));

    // (c)/(d) drafter has BARE keys (no `mtp.` prefix), exact set.
    let expected_bare: HashSet<&str> = [
        "fc.weight",
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "norm.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.self_attn.q_norm.weight",
        "layers.0.self_attn.k_norm.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.up_proj.weight",
        "layers.0.mlp.down_proj.weight",
    ]
    .into_iter()
    .collect();
    let actual_bare: HashSet<&str> = drafter.keys().map(|s| s.as_str()).collect();
    assert_eq!(actual_bare, expected_bare, "drafter bare-key set mismatch");
    assert!(
        !drafter.keys().any(|k| k.starts_with("mtp.")),
        "drafter keys must NOT carry the mtp. prefix"
    );

    // (d) drafter fc.weight is byte-identical to the inline mtp.fc.weight.
    let drafter_fc = f32_vec(drafter.get("fc.weight").unwrap());
    assert_eq!(
        drafter_fc, inline_fc,
        "drafter fc.weight diverged from inline mtp.fc.weight"
    );
}

#[test]
fn split_write_drafter_dir_dense() {
    let mut weights = synthetic_split_weights();
    let inline_fc = f32_vec(weights.get("mtp.fc.weight").unwrap());
    let drafter = extract_mtp_drafter_tensors(&mut weights).unwrap();

    // Dense source config WITH a text_config (VLM-wrapped form).
    let source_config = serde_json::json!({
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2,
            "mtp_num_hidden_layers": 1,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-6
        }
    });

    let base = std::env::temp_dir().join(format!("mlx_split_test_dense_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let source_dir = base.join("src");
    let out_dir = base.join("out");
    fs::create_dir_all(&source_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    // A fake tokenizer file in the source to confirm it's copied.
    fs::write(source_dir.join("tokenizer.json"), b"{}").unwrap();

    write_mtp_drafter_dir(&out_dir, &source_dir, &source_config, &drafter, false).unwrap();

    let drafter_dir = out_dir.join("mtp-drafter");
    assert!(drafter_dir.join("model.safetensors").exists());
    assert!(drafter_dir.join("config.json").exists());
    assert!(
        drafter_dir.join("tokenizer.json").exists(),
        "tokenizer.json should be copied from the source dir"
    );

    // (c) config.json contents.
    let cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(drafter_dir.join("config.json")).unwrap())
            .unwrap();
    assert_eq!(cfg["model_type"], "qwen3_5_mtp");
    assert_eq!(cfg["block_size"], 3); // mtp_num_hidden_layers(1) + 2
    assert_eq!(cfg["tie_word_embeddings"], false);
    assert_eq!(cfg["text_config"]["model_type"], "qwen3_5_text");
    // No .scales → no quantization block.
    assert!(cfg.get("quantization").is_none());

    // Reload the safetensors and confirm bare keys + format:mlx + byte parity.
    let reloaded =
        mlx_core::utils::safetensors::load_safetensors_lazy(drafter_dir.join("model.safetensors"))
            .unwrap();
    assert!(reloaded.contains_key("fc.weight"));
    assert!(!reloaded.keys().any(|k| k.starts_with("mtp.")));
    let reloaded_fc = f32_vec(reloaded.get("fc.weight").unwrap());
    assert_eq!(reloaded_fc, inline_fc, "round-tripped fc.weight diverged");

    let _ = fs::remove_dir_all(&base);
}

/// An explicit `mtp_num_hidden_layers: 0` in the source config is stale/invalid
/// (a drafter always has >= 1 layer) and must NOT win over the tensor-derived
/// count: it should fall through and emit `block_size = distinct_layers(1) + 2`,
/// not the degenerate `block_size: 2`.
#[test]
fn split_drafter_block_size_ignores_zero_config() {
    let mut weights = synthetic_split_weights();
    let drafter = extract_mtp_drafter_tensors(&mut weights).unwrap();

    // Source config explicitly says ZERO MTP layers (stale/wrong), in both
    // the wrapper and the nested text_config.
    let source_config = serde_json::json!({
        "model_type": "qwen3_5",
        "mtp_num_hidden_layers": 0,
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2,
            "mtp_num_hidden_layers": 0,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-6
        }
    });

    let base = std::env::temp_dir().join(format!("mlx_split_test_zero_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let out_dir = base.join("out");
    fs::create_dir_all(&out_dir).unwrap();

    write_mtp_drafter_dir(&out_dir, &base, &source_config, &drafter, false).unwrap();

    let cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("mtp-drafter/config.json")).unwrap())
            .unwrap();
    // distinct_drafter_layer_count(synthetic) == 1 → block_size = 1 + 2 = 3.
    assert_eq!(
        cfg["block_size"], 3,
        "explicit mtp_num_hidden_layers:0 must fall through to the tensor count, not emit block_size:2"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn split_synthesizes_text_config_from_flat_dense() {
    let mut weights = synthetic_split_weights();
    let drafter = extract_mtp_drafter_tensors(&mut weights).unwrap();

    // FLAT dense config — no text_config; must be synthesized.
    let source_config = serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 2,
        "mtp_num_hidden_layers": 1,
        "tie_word_embeddings": true,
        "architectures": ["Qwen3_5ForCausalLM"]
    });

    let base = std::env::temp_dir().join(format!("mlx_split_test_flat_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let out_dir = base.join("out");
    fs::create_dir_all(&out_dir).unwrap();

    write_mtp_drafter_dir(&out_dir, &base, &source_config, &drafter, false).unwrap();

    let cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("mtp-drafter/config.json")).unwrap())
            .unwrap();
    assert_eq!(cfg["model_type"], "qwen3_5_mtp");
    assert_eq!(cfg["text_config"]["model_type"], "qwen3_5");
    // Synthesized text_config drops the wrapper-only `architectures` key.
    assert!(cfg["text_config"].get("architectures").is_none());
    assert_eq!(cfg["block_size"], 3);
    assert_eq!(cfg["tie_word_embeddings"], true);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn split_tripwire_rejects_unshifted_mtp_norm() {
    let mut weights = synthetic_split_weights();
    assert!(assert_mtp_norm_shifted(&weights).is_ok());
    // The hidden-width MTP norms the loader's rule reads look raw (≈ 0).
    for key in [
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    ] {
        weights.insert(
            key.to_string(),
            MxArray::from_float32(&[0.01, -0.01], &[2]).unwrap(),
        );
    }
    let err = assert_mtp_norm_shifted(&weights);
    assert!(err.is_err(), "tripwire must reject unshifted MTP norms");
}

/// Bare `mtp.*` norms with the given per-tensor means, in the order
/// [input, post-attention, q, k, mtp.norm, pre-fc embedding, pre-fc
/// hidden], each a spread around its mean, beside a body norm at 0.
fn mtp_norm_weights(means: [f32; 7]) -> HashMap<String, MxArray> {
    let names = [
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    ];
    let mut weights = HashMap::new();
    for (name, mean) in names.into_iter().zip(means) {
        let values = [mean - 0.3, mean + 0.3, mean - 0.1, mean + 0.1];
        weights.insert(
            name.to_string(),
            MxArray::from_float32(&values, &[4]).unwrap(),
        );
    }
    weights.insert(
        "language_model.model.layers.0.input_layernorm.weight".to_string(),
        MxArray::from_float32(&[0.0; 4], &[4]).unwrap(),
    );
    weights
}

/// Convert decides the MTP-norm shift by the loader's rule: raw norms
/// are shifted once (+1.0 on all seven, the body untouched), shifted
/// ones are left alone, and the loader then reads every written
/// checkpoint as shifted, so it never shifts again; a second convert
/// of the output shifts nothing. The 0.8B checkpoint's input norm
/// mean is 0.5052, above the old single-tensor cut, but the rule's
/// mean (0.0388 on the real tensors) shifts it. Mutation: decide from
/// `mtp.layers.0.input_layernorm` alone (`< 0.5`) → the 0.8B case red.
#[test]
fn convert_shifts_raw_mtp_norms_once_by_the_loader_rule() {
    let cases: [(&str, [f32; 7], bool); 4] = [
        (
            "Qwen3.5-0.8B: raw, input norm just above 0.5",
            [0.5052, 0.4270, 0.8228, 0.7820, 3.4390, -0.4334, -0.3436],
            true,
        ),
        (
            "raw, every norm near 0",
            [0.0, 0.03, 0.02, 0.01, 0.05, -0.02, 0.01],
            true,
        ),
        (
            "Qwen3.6-35B-A3B converted: shifted, pre-fc norms below 0.5",
            [0.9049, 1.8685, 1.7670, 1.7418, 2.9253, 0.2734, 0.4937],
            false,
        ),
        (
            "shifted, every norm near 1",
            [1.0, 1.03, 1.02, 1.01, 1.05, 0.98, 1.01],
            false,
        ),
    ];
    let loader = mlx_core::models::qwen3_5::persistence::test_hooks::mtp_norms_need_shift;
    for (label, means, raw) in cases {
        let source = mtp_norm_weights(means);
        let mut converted = mtp_norm_weights(means);
        assert_eq!(
            loader(&source, "test").unwrap(),
            raw,
            "{label}: the loader's rule"
        );
        assert_eq!(shift_raw_mtp_norms(&mut converted).unwrap(), raw, "{label}");
        let offset = if raw { 1.0 } else { 0.0 };
        for (key, before) in &source {
            let shift = if key.starts_with("mtp.") { offset } else { 0.0 };
            let after = f32_vec(&converted[key]);
            for (got, want) in after.iter().zip(f32_vec(before)) {
                assert!((got - (want + shift)).abs() < 1e-6, "{label}: {key}");
            }
        }
        assert!(
            !loader(&converted, "test").unwrap(),
            "{label}: the loader shifts nothing"
        );
        assert!(
            !shift_raw_mtp_norms(&mut converted).unwrap(),
            "{label}: a second convert shifts nothing"
        );
    }
}

#[test]
fn split_moe_switch_mlp_keys_strip_to_bare() {
    // MoE drafter: stacked switch_mlp + router gate must survive and strip.
    let mut w: HashMap<String, MxArray> = HashMap::new();
    w.insert(
        "language_model.model.embed_tokens.weight".to_string(),
        MxArray::from_float32(&[0.1, 0.2], &[2]).unwrap(),
    );
    w.insert(
        "mtp.layers.0.mlp.gate.weight".to_string(),
        MxArray::from_float32(&[0.3, 0.4], &[2]).unwrap(),
    );
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        w.insert(
            format!("mtp.layers.0.mlp.switch_mlp.{proj}.weight"),
            // [E=2, out=1, in=1]
            MxArray::from_float32(&[0.5, 0.6], &[2, 1, 1]).unwrap(),
        );
    }
    w.insert(
        "mtp.layers.0.input_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.0, 1.0], &[2]).unwrap(),
    );
    for v in w.values() {
        v.eval();
    }
    let drafter = extract_mtp_drafter_tensors(&mut w).unwrap();
    assert!(drafter.contains_key("layers.0.mlp.gate.weight"));
    assert!(drafter.contains_key("layers.0.mlp.switch_mlp.gate_proj.weight"));
    assert!(drafter.contains_key("layers.0.mlp.switch_mlp.up_proj.weight"));
    assert!(drafter.contains_key("layers.0.mlp.switch_mlp.down_proj.weight"));
    assert!(!drafter.keys().any(|k| k.starts_with("mtp.")));
    assert!(!w.keys().any(|k| is_mtp_key(k)));
}

// ── `--q-mtp split` keeps the MTP head BF16 ─────

#[test]
fn qwen35_recipe_skips_mtp_keys_without_policy_wrapper() {
    // The body recipe predicate must Skip every MTP-head key on its own
    // (via `should_quantize`'s `is_mtp_key` exclusion). `--q-mtp split`
    // deliberately does NOT wrap it with `apply_mtp_quant_policy`, so this
    // is exactly what split + recipe quantization sees for the head — no
    // `.scales` may be emitted. The BODY keys still quantize.
    let predicate = build_qwen35_recipe(4, 64);
    for mtp_key in [
        "mtp.fc.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.mtp.layers.0.self_attn.k_proj.weight",
    ] {
        assert_eq!(
            predicate(mtp_key),
            QuantDecision::Skip,
            "MTP-head key {mtp_key} must stay BF16 under --q-mtp split"
        );
    }
    // Body keys still quantize (sanity: the recipe is not a global Skip).
    assert_ne!(
        predicate("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Skip,
        "body attention proj must still quantize"
    );
}

// ── official Unsloth MXFP/NVFP4 recipes ─────────────────────────

#[test]
fn official_unsloth_selector_is_exact() {
    assert_eq!(
        select_official_unsloth_recipe("unsloth", true, "affine", true),
        Some(OfficialUnslothRecipeKind::QwenMxfp)
    );
    assert_eq!(
        select_official_unsloth_recipe("unsloth", false, "nvfp4", true),
        Some(OfficialUnslothRecipeKind::QwenNvfp4)
    );
    assert_eq!(
        select_official_unsloth_recipe("unsloth", false, "affine", true),
        None
    );
    assert_eq!(
        select_official_unsloth_recipe("unsloth", true, "affine", false),
        None
    );
    assert_eq!(
        select_official_unsloth_recipe("unsloth", false, "nvfp4", false),
        None
    );
    assert_eq!(
        select_official_unsloth_recipe("qwen3_5", true, "affine", true),
        None
    );
    assert_eq!(
        select_official_unsloth_recipe("nvidia", true, "affine", true),
        None
    );

    assert_eq!(
        official_unsloth_uniform_default(Some(OfficialUnslothRecipeKind::MuseGlimmerMxfp)),
        Some((4, 32, "mxfp4"))
    );
    for mixed in [
        None,
        Some(OfficialUnslothRecipeKind::QwenMxfp),
        Some(OfficialUnslothRecipeKind::QwenNvfp4),
        Some(OfficialUnslothRecipeKind::Gemma4MoeMxfp),
        Some(OfficialUnslothRecipeKind::Gemma4MoeNvfp4),
    ] {
        assert_eq!(official_unsloth_uniform_default(mixed), None);
    }
}

#[test]
fn unsloth_no_imatrix_selector_keeps_plain_affine_fail_closed() {
    let err = validate_unsloth_imatrix_selector("unsloth", None, false, "affine")
        .expect_err("legacy affine Unsloth must still require AWQ calibration");
    assert!(err.contains("legacy affine"), "unexpected error: {err}");
    assert!(err.contains("--imatrix-path"), "unexpected error: {err}");

    validate_unsloth_imatrix_selector("unsloth", Some("imatrix.gguf"), false, "affine")
        .expect("legacy affine with an imatrix must remain accepted");
}

#[test]
fn unsloth_no_imatrix_fixed_selectors_defer_to_verified_map_gate() {
    validate_unsloth_imatrix_selector("unsloth", None, true, "affine")
        .expect("--q-mxfp may defer to fixed-map verification");
    validate_unsloth_imatrix_selector("unsloth", None, false, "nvfp4")
        .expect("--q-mode nvfp4 may defer to fixed-map verification");
}

#[test]
fn unsloth_no_imatrix_late_gate_requires_an_official_map() {
    let err = validate_unsloth_imatrix_after_selection("unsloth", None, None)
        .expect_err("an unverified no-imatrix request must not use the legacy fallback");
    assert!(
        err.contains("verified Qwen3.5/Qwen3.6"),
        "unexpected error: {err}"
    );
    assert!(
        err.contains("refusing to fall back"),
        "unexpected error: {err}"
    );

    for kind in [
        OfficialUnslothRecipeKind::QwenMxfp,
        OfficialUnslothRecipeKind::QwenNvfp4,
        OfficialUnslothRecipeKind::Gemma4MoeMxfp,
        OfficialUnslothRecipeKind::Gemma4MoeNvfp4,
        OfficialUnslothRecipeKind::MuseGlimmerMxfp,
    ] {
        validate_unsloth_imatrix_after_selection("unsloth", None, Some(kind))
            .expect("a verified fixed map may run without an imatrix");
    }
    validate_unsloth_imatrix_after_selection("unsloth", Some("imatrix.gguf"), None)
        .expect("an imatrix keeps the existing fallback behavior available");
}

#[test]
fn unsloth_no_imatrix_privacy_filter_is_rejected_before_dedicated_quantization() {
    let config = serde_json::json!({
        "model_type": "privacy-filter",
        "tie_word_embeddings": false,
    });
    let weight_keys = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.experts.gate_up_proj.weight",
        "model.layers.0.mlp.experts.down_proj.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();

    for (quant_mxfp, quant_mode) in [(true, "affine"), (false, "nvfp4")] {
        let err = select_and_validate_official_unsloth_recipe(
            "unsloth",
            None,
            quant_mxfp,
            quant_mode,
            &config,
            Some("privacy-filter"),
            &weight_keys,
        )
        .expect_err("privacy-filter must not bypass no-imatrix fixed-map validation");
        assert!(
            err.contains("verified Qwen3.5/Qwen3.6"),
            "unexpected error for mode={quant_mode}, q_mxfp={quant_mxfp}: {err}"
        );
    }

    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "unsloth",
            Some("imatrix.gguf"),
            true,
            "affine",
            &config,
            Some("privacy-filter"),
            &weight_keys,
        )
        .expect("calibrated privacy-filter behavior must remain available"),
        None,
    );
}

fn qwen35_hybrid_test_keys() -> Vec<String> {
    [
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.1.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.1.linear_attn.in_proj_z.weight",
        "language_model.model.layers.1.linear_attn.out_proj.weight",
        "language_model.model.layers.1.mlp.gate_proj.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

#[test]
fn unsloth_mxfp_family_gate_accepts_dense_moe_and_vlm_wrappers() {
    let keys = qwen35_hybrid_test_keys();
    for (config, requested) in [
        (serde_json::json!({ "model_type": "qwen3_5" }), "qwen3_5"),
        (
            serde_json::json!({
                "model_type": "qwen3_5_moe",
                "text_config": { "model_type": "qwen3_5_moe_text" }
            }),
            "qwen3_5_moe",
        ),
        (
            serde_json::json!({
                "model_type": "qwen3_5_vl",
                "text_config": { "model_type": "qwen3_5_text" }
            }),
            "qwen3_5",
        ),
    ] {
        assert!(
            is_qwen35_hybrid_checkpoint(&config, Some(requested), &keys),
            "config={config}, requested={requested} must select the fixed map"
        );
    }
}

#[test]
fn unsloth_mxfp_family_gate_fails_closed_on_non_qwen_mismatch_or_missing_shape() {
    let keys = qwen35_hybrid_test_keys();
    assert!(!is_qwen35_hybrid_checkpoint(
        &serde_json::json!({ "model_type": "gemma4" }),
        Some("gemma4"),
        &keys,
    ));
    assert!(!is_qwen35_hybrid_checkpoint(
        &serde_json::json!({ "model_type": "qwen3_5" }),
        Some("gemma4"),
        &keys,
    ));
    assert!(!is_qwen35_hybrid_checkpoint(
        &serde_json::json!({ "model_type": "qwen3_5" }),
        None,
        &keys,
    ));
    assert!(!is_qwen35_hybrid_checkpoint(
        &serde_json::json!({ "model_type": "qwen3_5" }),
        Some("qwen3_5"),
        &["model.layers.0.self_attn.q_proj.weight".to_string()],
    ));
}

fn muse_glimmer_test_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "vocab_size": 202048,
            "tie_word_embeddings": false
        }
    })
}

fn muse_glimmer_test_keys() -> Vec<String> {
    let mut keys = Vec::with_capacity(1_436);
    for layer in 0..52 {
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ] {
            keys.push(format!("language_model.model.layers.{layer}.{suffix}"));
        }
    }
    keys.extend(
        [
            "language_model.model.embed_tokens.weight",
            "language_model.model.norm.weight",
            "language_model.model.lm_head.weight",
            "vision_adapter.fc1.weight",
            "vision_adapter.fc2.weight",
            "vision_projection.weight",
            "vision_tower.ln_pre.weight",
            "vision_tower.ln_pre.bias",
            "vision_tower.ln_post.weight",
            "vision_tower.ln_post.bias",
            "vision_tower.patch_embedder.patch_embedding.weight",
            "vision_tower.patch_embedder.position_embedding_table.weight",
        ]
        .into_iter()
        .map(str::to_string),
    );
    for layer in 0..50 {
        for suffix in [
            "attn.q_proj.weight",
            "attn.q_proj.bias",
            "attn.k_proj.weight",
            "attn.k_proj.bias",
            "attn.v_proj.weight",
            "attn.v_proj.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
        ] {
            keys.push(format!("vision_tower.layers.{layer}.{suffix}"));
        }
    }
    assert_eq!(keys.len(), 1_436, "test fixture must mirror the release");
    keys
}

#[test]
fn muse_glimmer_recipe_canonicalizes_hf_names_and_is_idempotent() {
    use recipe::ConversionRecipe;

    let weight = || MxArray::zeros(&[1, 32], Some(DType::BFloat16)).expect("weight");
    let source = HashMap::from([
        (
            "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
            weight(),
        ),
        ("lm_head.weight".to_string(), weight()),
        ("model.vision_adapter.fc1.weight".to_string(), weight()),
        (
            "model.vision_tower.layers.0.attn.q_proj.weight".to_string(),
            weight(),
        ),
        (
            "model.language_model.layers.0.input_layernorm.weight".to_string(),
            MxArray::from_float32(&[0.25], &[1]).expect("centered norm"),
        ),
        (
            "model.language_model.norm.weight".to_string(),
            MxArray::from_float32(&[0.5], &[1]).expect("final norm"),
        ),
    ]);
    let recipe = recipe::MuseGlimmerRecipe;
    let once = recipe
        .sanitize(source, &serde_json::json!({}), "bfloat16", false, false)
        .expect("first sanitize");
    assert!(once.contains_key("language_model.model.layers.0.self_attn.q_proj.weight"));
    assert!(once.contains_key("language_model.model.lm_head.weight"));
    assert!(once.contains_key("vision_adapter.fc1.weight"));
    assert!(once.contains_key("vision_tower.layers.0.attn.q_proj.weight"));
    assert_eq!(
        once["language_model.model.layers.0.input_layernorm.weight"]
            .item_at_float32(0)
            .expect("shifted norm"),
        1.25
    );
    assert_eq!(
        once["language_model.model.norm.weight"]
            .item_at_float32(0)
            .expect("unchanged final norm"),
        0.5
    );

    let twice = recipe
        .sanitize(once, &serde_json::json!({}), "bfloat16", false, false)
        .expect("second sanitize");
    assert_eq!(
        twice.len(),
        6,
        "canonical keys must not grow another prefix"
    );
    assert!(twice.contains_key("language_model.model.layers.0.self_attn.q_proj.weight"));
    assert_eq!(
        twice["language_model.model.layers.0.input_layernorm.weight"]
            .item_at_float32(0)
            .expect("idempotent norm"),
        1.25
    );
}

#[test]
fn unsloth_muse_glimmer_selector_requires_the_exact_release_and_mxfp4() {
    let config = muse_glimmer_test_config();
    let keys = muse_glimmer_test_keys();
    assert!(has_muse_glimmer_weight_shape(&keys));
    assert!(is_muse_glimmer_checkpoint(
        &config,
        Some("muse_glimmer"),
        &keys
    ));
    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "unsloth",
            None,
            true,
            "affine",
            &config,
            Some("muse_glimmer"),
            &keys,
        )
        .expect("verified Muse MXFP selector"),
        Some(OfficialUnslothRecipeKind::MuseGlimmerMxfp),
    );

    let mut incomplete = keys.clone();
    incomplete.retain(|key| key != "language_model.model.layers.51.mlp.up_proj.weight");
    let mut renamed = keys.clone();
    *renamed
        .iter_mut()
        .find(|key| key.as_str() == "language_model.model.layers.51.mlp.up_proj.weight")
        .expect("published key") =
        "language_model.model.layers.51.renamed.mlp.up_proj.weight".to_string();
    for (bad_config, requested, bad_keys) in [
        (&config, Some("qwen3_5"), keys.as_slice()),
        (&config, None, keys.as_slice()),
        (&config, Some("muse_glimmer"), incomplete.as_slice()),
        (&config, Some("muse_glimmer"), renamed.as_slice()),
    ] {
        let err = select_and_validate_official_unsloth_recipe(
            "unsloth", None, true, "affine", bad_config, requested, bad_keys,
        )
        .expect_err("mismatched Muse identity or inventory must fail closed");
        assert!(
            err.contains("Muse-Glimmer fixed Unsloth map validation failed"),
            "unexpected error: {err}"
        );
    }

    let err = select_and_validate_official_unsloth_recipe(
        "unsloth",
        None,
        false,
        "nvfp4",
        &config,
        Some("muse_glimmer"),
        &keys,
    )
    .expect_err("Muse is MXFP4-only");
    assert!(err.contains("NVFP4"), "unexpected error: {err}");
}

#[test]
fn unsloth_muse_glimmer_map_emits_409_mxfp4_matrices_and_preserves_q5_class() {
    let keys = muse_glimmer_test_keys();
    let predicate =
        build_official_unsloth_recipe(&keys, OfficialUnslothRecipeKind::MuseGlimmerMxfp);
    let mut mxfp4 = 0usize;
    for key in &keys {
        match predicate(key) {
            QuantDecision::Custom {
                bits: 4,
                group_size: 32,
                ref mode,
            } if mode == "mxfp4" => mxfp4 += 1,
            QuantDecision::Skip => {}
            other => panic!("unexpected Muse decision for {key}: {other:?}"),
        }
    }
    assert_eq!(mxfp4, 409);

    for key in [
        "language_model.model.embed_tokens.weight",
        "language_model.model.lm_head.weight",
        "language_model.model.layers.45.self_attn.o_proj.weight",
        "language_model.model.layers.51.self_attn.o_proj.weight",
        "language_model.model.layers.51.input_layernorm.weight",
        "vision_adapter.fc1.weight",
        "vision_tower.layers.0.attn.q_proj.weight",
    ] {
        assert_eq!(
            predicate(key),
            QuantDecision::Skip,
            "published high-precision class must remain BF16: {key}"
        );
    }
    assert!(matches!(
        predicate("language_model.model.layers.44.self_attn.o_proj.weight"),
        QuantDecision::Custom { ref mode, .. } if mode == "mxfp4"
    ));
}

#[test]
fn unsloth_muse_glimmer_shape_preflight_checks_count_rank_and_alignment() {
    let keys = muse_glimmer_test_keys();
    let predicate =
        build_official_unsloth_recipe(&keys, OfficialUnslothRecipeKind::MuseGlimmerMxfp);
    let mut weights = keys
        .iter()
        .filter(|key| !matches!(predicate(key), QuantDecision::Skip))
        .map(|key| {
            (
                key.clone(),
                MxArray::zeros(&[2, 32], Some(DType::BFloat16)).expect("Muse recipe weight"),
            )
        })
        .collect::<HashMap<_, _>>();
    validate_official_unsloth_shapes(&weights, OfficialUnslothRecipeKind::MuseGlimmerMxfp)
        .expect("published Muse ranks and alignment");

    weights.insert(
        "language_model.model.layers.0.self_attn.q_proj.weight".into(),
        MxArray::zeros(&[2, 48], Some(DType::BFloat16)).unwrap(),
    );
    let err =
        validate_official_unsloth_shapes(&weights, OfficialUnslothRecipeKind::MuseGlimmerMxfp)
            .expect_err("K % 32 mismatch must reject");
    assert!(err.contains("K % 32"), "{err}");
}

fn gemma4_moe_test_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "enable_moe_block": true,
            "num_hidden_layers": 30,
            "num_experts": 128,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "attention_k_eq_v": true
        }
    })
}

fn gemma4_moe_test_keys() -> Vec<String> {
    let mut keys = Vec::new();
    for layer in 0..30 {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            keys.push(format!(
                "language_model.model.layers.{layer}.mlp.{proj}.weight"
            ));
            keys.push(format!(
                "language_model.model.layers.{layer}.experts.switch_glu.{proj}.weight"
            ));
        }
        for proj in ["q_proj", "k_proj", "o_proj"] {
            keys.push(format!(
                "language_model.model.layers.{layer}.self_attn.{proj}.weight"
            ));
        }
        if layer < 25 {
            keys.push(format!(
                "language_model.model.layers.{layer}.self_attn.v_proj.weight"
            ));
        }
        keys.push(format!(
            "language_model.model.layers.{layer}.router.proj.weight"
        ));
    }
    keys
}

#[test]
fn unsloth_gemma4_moe_selector_requires_config_requested_model_and_shape_agreement() {
    let config = gemma4_moe_test_config();
    let keys = gemma4_moe_test_keys();
    assert!(has_gemma4_moe_weight_shape(&keys));
    assert!(is_gemma4_moe_checkpoint(&config, Some("gemma4"), &keys));

    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "unsloth",
            None,
            true,
            "affine",
            &config,
            Some("gemma4"),
            &keys,
        )
        .expect("verified Gemma4 MoE MXFP selector"),
        Some(OfficialUnslothRecipeKind::Gemma4MoeMxfp),
    );
    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "unsloth",
            None,
            false,
            "nvfp4",
            &config,
            Some("gemma4"),
            &keys,
        )
        .expect("verified Gemma4 MoE DGX selector"),
        Some(OfficialUnslothRecipeKind::Gemma4MoeNvfp4),
    );

    let dense_config = serde_json::json!({
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "enable_moe_block": false,
            "num_hidden_layers": 30,
            "num_experts": 128,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "attention_k_eq_v": true
        }
    });
    let unified_config = serde_json::json!({
        "model_type": "gemma4_unified",
        "text_config": {
            "model_type": "gemma4_text",
            "enable_moe_block": true,
            "num_hidden_layers": 30,
            "num_experts": 128,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "moe_intermediate_size": 704,
            "attention_k_eq_v": true
        }
    });
    let mut incomplete = keys.clone();
    incomplete.retain(|key| !key.contains("experts.switch_glu.up_proj"));

    for (bad_config, requested, bad_keys) in [
        (&dense_config, Some("gemma4"), keys.as_slice()),
        (&config, Some("qwen3_5_moe"), keys.as_slice()),
        (&config, None, keys.as_slice()),
        (&config, Some("gemma4"), incomplete.as_slice()),
    ] {
        assert!(
            !is_gemma4_moe_checkpoint(bad_config, requested, bad_keys),
            "mismatched Gemma4 selector inputs must fail closed: \
             config={bad_config}, requested={requested:?}"
        );
        let err = select_and_validate_official_unsloth_recipe(
            "unsloth",
            Some("imatrix.gguf"),
            true,
            "affine",
            bad_config,
            requested,
            bad_keys,
        )
        .expect_err("an imatrix must not authorize Gemma's legacy Qwen fallback");
        assert!(
            err.contains("Gemma4 fixed Unsloth map validation failed"),
            "unexpected error: {err}"
        );
    }

    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "unsloth",
            Some("imatrix.gguf"),
            true,
            "affine",
            &unified_config,
            Some("gemma4_unified"),
            &keys,
        )
        .expect("calibrated Gemma4 unified must retain the legacy fallback"),
        None,
    );
    let err = select_and_validate_official_unsloth_recipe(
        "unsloth",
        None,
        true,
        "affine",
        &unified_config,
        Some("gemma4_unified"),
        &keys,
    )
    .expect_err("unverified Gemma4 unified must not bypass the no-imatrix gate");
    assert!(
        err.contains("family/requested-model/shape validation did not select a fixed map"),
        "unexpected error: {err}"
    );
}

#[test]
fn unsloth_gemma4_moe_fixed_maps_emit_exact_upstream_module_classes() {
    // The verified 30-layer 26B-A4B inventory has:
    // - 90 dense MLP + 90 sanitized expert projections = 180 low modules;
    // - q/k/o in all 30 layers + v in 25 (k_eq_v omits five) = 115 high.
    let mut weight_keys = Vec::new();
    for layer in 0..30 {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            weight_keys.push(format!(
                "language_model.model.layers.{layer}.mlp.{proj}.weight"
            ));
            weight_keys.push(format!(
                "language_model.model.layers.{layer}.experts.switch_glu.{proj}.weight"
            ));
        }
        for proj in ["q_proj", "k_proj", "o_proj"] {
            weight_keys.push(format!(
                "language_model.model.layers.{layer}.self_attn.{proj}.weight"
            ));
        }
        if layer < 25 {
            weight_keys.push(format!(
                "language_model.model.layers.{layer}.self_attn.v_proj.weight"
            ));
        }
        weight_keys.push(format!(
            "language_model.model.layers.{layer}.router.proj.weight"
        ));
        weight_keys.push(format!(
            "language_model.model.layers.{layer}.input_layernorm.weight"
        ));
    }
    weight_keys.extend(
        [
            "language_model.model.embed_tokens.weight",
            "language_model.lm_head.weight",
            "vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
            "embed_vision.embedding_projection.weight",
        ]
        .into_iter()
        .map(str::to_string),
    );

    for (kind, low_mode, high_mode) in [
        (OfficialUnslothRecipeKind::Gemma4MoeMxfp, "mxfp4", "mxfp8"),
        (
            OfficialUnslothRecipeKind::Gemma4MoeNvfp4,
            "nvfp4",
            mlx_core::quant::fp8_weight::FP8_E4M3_MODE,
        ),
    ] {
        let predicate = build_official_unsloth_recipe(&weight_keys, kind);
        let mut low = 0;
        let mut high = 0;
        let mut skipped = 0;
        for key in &weight_keys {
            match predicate(key) {
                QuantDecision::Custom { mode, .. } if mode == low_mode => low += 1,
                QuantDecision::Custom { mode, .. } if mode == high_mode => high += 1,
                QuantDecision::Skip => skipped += 1,
                other => panic!("{kind:?}: unexpected decision for {key}: {other:?}"),
            }
        }
        assert_eq!(low, 180, "{kind:?}: all dense/expert MLPs stay low");
        assert_eq!(high, 115, "{kind:?}: only q/k/v/o attention is high");
        assert_eq!(
            skipped, 64,
            "{kind:?}: routers/norms/side modules stay bf16"
        );

        // Unlike Qwen, Gemma has no final-eight promotion.
        assert!(
            matches!(
                predicate("language_model.model.layers.29.mlp.down_proj.weight"),
                QuantDecision::Custom { mode, .. } if mode == low_mode
            ),
            "{kind:?}: final Gemma FFN must remain in the low class"
        );
    }
}

fn gemma4_moe_shape_test_weights() -> HashMap<String, MxArray> {
    gemma4_moe_test_keys()
        .into_iter()
        .filter(|key| !key.ends_with(".router.proj.weight"))
        .map(|key| {
            let shape: &[i64] = if key.contains(".experts.switch_glu.") {
                &[2, 3, 32]
            } else {
                &[3, 32]
            };
            (
                key,
                MxArray::zeros(shape, Some(DType::BFloat16))
                    .expect("synthetic Gemma4 recipe weight"),
            )
        })
        .collect()
}

#[test]
fn unsloth_gemma4_moe_shape_preflight_rejects_rank_or_alignment_mismatch() {
    for kind in [
        OfficialUnslothRecipeKind::Gemma4MoeMxfp,
        OfficialUnslothRecipeKind::Gemma4MoeNvfp4,
    ] {
        let good = gemma4_moe_shape_test_weights();
        validate_official_unsloth_shapes(&good, kind)
            .expect("published Gemma4 module ranks and K alignment must pass");

        let mut bad_rank = gemma4_moe_shape_test_weights();
        bad_rank.insert(
            "language_model.model.layers.0.experts.switch_glu.gate_proj.weight".into(),
            MxArray::zeros(&[3, 32], Some(DType::BFloat16)).unwrap(),
        );
        let err = validate_official_unsloth_shapes(&bad_rank, kind)
            .expect_err("2-D expert storage must reject");
        assert!(err.contains("must be rank 3"), "{err}");

        let mut bad_alignment = gemma4_moe_shape_test_weights();
        bad_alignment.insert(
            "language_model.model.layers.0.self_attn.q_proj.weight".into(),
            MxArray::zeros(&[3, 48], Some(DType::BFloat16)).unwrap(),
        );
        let err = validate_official_unsloth_shapes(&bad_alignment, kind)
            .expect_err("K % 32 mismatch must reject");
        assert!(err.contains("K % 32"), "{err}");
    }
}

#[test]
fn non_qwen_unsloth_mxfp_preserves_legacy_affine_only_head() {
    let is_qwen35_hybrid = is_qwen35_hybrid_checkpoint(
        &serde_json::json!({ "model_type": "gemma4" }),
        Some("gemma4"),
        &qwen35_hybrid_test_keys(),
    );
    assert_eq!(
        select_official_unsloth_recipe("unsloth", true, "affine", is_qwen35_hybrid),
        None
    );

    // This is the fallback used by both conversion entry points. In
    // particular, Gemma4's affine-only lm_head must never become MXFP8.
    let predicate = apply_mxfp_upgrade(build_unsloth_recipe(4, 64), 4);
    assert_eq!(
        predicate("language_model.lm_head.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
}

#[test]
fn unsloth_mxfp_recipe_maps_40_layer_dense_and_vlm_keys() {
    let weight_keys = [
        "language_model.model.layers.0.mlp.gate_proj.weight",
        "language_model.model.layers.31.mlp.down_proj.weight",
        "language_model.model.layers.32.mlp.gate_proj.weight",
        "language_model.model.layers.39.mlp.down_proj.weight",
        // Side-module depth must not alter the 40-layer LM boundary.
        "language_model.model.mtp.layers.99.mlp.gate_proj.weight",
        "vision_tower.layers.99.self_attn.q_proj.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    let predicate =
        build_official_unsloth_recipe(&weight_keys, OfficialUnslothRecipeKind::QwenMxfp);

    let mxfp4 = || QuantDecision::Custom {
        bits: 4,
        group_size: 32,
        mode: "mxfp4".to_string(),
    };
    let mxfp8 = || QuantDecision::Custom {
        bits: 8,
        group_size: 32,
        mode: "mxfp8".to_string(),
    };

    for suffix in ["gate_proj", "up_proj", "down_proj"] {
        for layer in [0, 31] {
            let key = format!("language_model.model.layers.{layer}.mlp.{suffix}.weight");
            assert_eq!(predicate(&key), mxfp4(), "{key} must be mxfp4");
        }
        for layer in [32, 39] {
            let key = format!("language_model.model.layers.{layer}.mlp.{suffix}.weight");
            assert_eq!(predicate(&key), mxfp8(), "{key} must be mxfp8");
        }
    }

    for key in [
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.0.self_attn.k_proj.weight",
        "language_model.model.layers.0.self_attn.v_proj.weight",
        "language_model.model.layers.0.self_attn.o_proj.weight",
        "language_model.model.layers.1.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.1.linear_attn.in_proj_z.weight",
        "language_model.model.layers.1.linear_attn.out_proj.weight",
        "language_model.lm_head.weight",
    ] {
        assert_eq!(predicate(key), mxfp8(), "{key} must be mxfp8");
    }

    for key in [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.1.linear_attn.in_proj_a.weight",
        "language_model.model.layers.1.linear_attn.in_proj_b.weight",
        "language_model.model.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.input_layernorm.weight",
        "language_model.model.layers.1.linear_attn.A_log",
        "language_model.model.layers.1.linear_attn.dt_bias",
        "language_model.model.mtp.layers.99.self_attn.q_proj.weight",
        "vision_tower.layers.99.self_attn.q_proj.weight",
        "visual.blocks.0.mlp.gate_proj.weight",
    ] {
        assert_eq!(predicate(key), QuantDecision::Skip, "{key} must stay bf16");
    }
}

#[test]
fn unsloth_mxfp_recipe_maps_routed_and_shared_experts() {
    let weight_keys = [
        "language_model.model.layers.31.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.32.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.39.mlp.shared_expert.down_proj.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    let predicate =
        build_official_unsloth_recipe(&weight_keys, OfficialUnslothRecipeKind::QwenMxfp);

    for family in ["switch_mlp", "experts", "shared_expert"] {
        for suffix in ["gate_proj", "up_proj", "down_proj"] {
            let early = format!("language_model.model.layers.31.mlp.{family}.{suffix}.weight");
            assert_eq!(
                predicate(&early),
                QuantDecision::Custom {
                    bits: 4,
                    group_size: 32,
                    mode: "mxfp4".to_string(),
                },
                "{early} must be mxfp4"
            );
            let late = format!("language_model.model.layers.32.mlp.{family}.{suffix}.weight");
            assert_eq!(
                predicate(&late),
                QuantDecision::Custom {
                    bits: 8,
                    group_size: 32,
                    mode: "mxfp8".to_string(),
                },
                "{late} must be mxfp8"
            );
        }
    }

    for key in [
        "language_model.model.layers.32.mlp.gate.weight",
        "language_model.model.layers.32.mlp.shared_expert_gate.weight",
    ] {
        assert_eq!(predicate(key), QuantDecision::Skip, "{key} must stay bf16");
    }
}

#[test]
fn unsloth_nvfp4_recipe_uses_official_dgx_classes_and_invariants() {
    let weight_keys = [
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.1.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.1.linear_attn.in_proj_z.weight",
        "language_model.model.layers.1.linear_attn.out_proj.weight",
        "language_model.model.layers.31.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.32.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.39.mlp.shared_expert.down_proj.weight",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    let predicate =
        build_official_unsloth_recipe(&weight_keys, OfficialUnslothRecipeKind::QwenNvfp4);

    let nvfp4 = || QuantDecision::Custom {
        bits: 4,
        group_size: 16,
        mode: "nvfp4".to_string(),
    };
    let fp8_e4m3 = || QuantDecision::Custom {
        bits: mlx_core::quant::fp8_weight::FP8_E4M3_BITS,
        group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
        mode: mlx_core::quant::fp8_weight::FP8_E4M3_MODE.to_string(),
    };

    for family in ["switch_mlp", "experts", "shared_expert"] {
        for suffix in ["gate_proj", "up_proj", "down_proj"] {
            let early = format!("language_model.model.layers.31.mlp.{family}.{suffix}.weight");
            assert_eq!(predicate(&early), nvfp4(), "{early} must be nvfp4 4/16");
            let late = format!("language_model.model.layers.32.mlp.{family}.{suffix}.weight");
            assert_eq!(
                predicate(&late),
                fp8_e4m3(),
                "{late} must be plain per-output E4M3 FP8"
            );
        }
    }

    for key in [
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.0.self_attn.k_proj.weight",
        "language_model.model.layers.0.self_attn.v_proj.weight",
        "language_model.model.layers.0.self_attn.o_proj.weight",
        "language_model.model.layers.1.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.1.linear_attn.in_proj_z.weight",
        "language_model.model.layers.1.linear_attn.out_proj.weight",
        "language_model.lm_head.weight",
    ] {
        assert_eq!(
            predicate(key),
            fp8_e4m3(),
            "{key} must be plain per-output E4M3 FP8"
        );
    }

    for key in [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.1.linear_attn.in_proj_a.weight",
        "language_model.model.layers.1.linear_attn.in_proj_b.weight",
        "language_model.model.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.input_layernorm.weight",
        "language_model.model.layers.1.linear_attn.A_log",
        "language_model.model.mtp.layers.0.self_attn.q_proj.weight",
        "vision_tower.layers.0.self_attn.q_proj.weight",
    ] {
        assert_eq!(predicate(key), QuantDecision::Skip, "{key} must stay bf16");
    }
}

#[test]
fn unsloth_plain_affine_predicate_remains_legacy_dynamic_map() {
    let predicate = build_predicate_for_recipe("unsloth", &[], 4, 64)
        .expect("legacy unsloth predicate must dispatch");
    assert_eq!(
        predicate("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 6,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
    assert_eq!(
        predicate("model.layers.0.linear_attn.in_proj_a.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
}

#[test]
fn non_qwen_unsloth_nvfp4_fallback_remains_legacy_dynamic_map() {
    assert_eq!(
        select_official_unsloth_recipe("unsloth", false, "nvfp4", false),
        None
    );
    let legacy = build_predicate_for_recipe("unsloth", &[], 4, 64)
        .expect("legacy unsloth predicate must dispatch");
    let predicate = apply_nvfp4_upgrade(legacy);

    // Sensitive projections preserve the old 6/8-bit affine fallbacks.
    assert_eq!(
        predicate("model.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 6,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
    assert_eq!(
        predicate("model.layers.0.linear_attn.in_proj_a.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 64,
            mode: "affine".to_string(),
        }
    );
    // The legacy 4-bit FFN default still upgrades to NVFP4.
    assert_eq!(
        predicate("model.layers.0.mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 16,
            mode: "nvfp4".to_string(),
        }
    );
}

// ── nvidia recipe (data-free MXFP4 port of NVIDIA modelopt) ─────

#[test]
fn nvidia_recipe_emits_expected_formats() {
    // Keys are in the post-sanitize `language_model.model.layers.N.*` form
    // the predicate actually receives: MoE experts are already split/stacked
    // into `switch_mlp.*` before the predicate runs (convert.rs Step 3), and
    // dense lm_head lands at `language_model.lm_head.weight`.
    let predicate = build_nvidia_recipe();

    let mxfp4 = || QuantDecision::Custom {
        bits: 4,
        group_size: 32,
        mode: "mxfp4".to_string(),
    };
    let mxfp8 = || QuantDecision::Custom {
        bits: 8,
        group_size: 32,
        mode: "mxfp8".to_string(),
    };
    let affine8 = || QuantDecision::Custom {
        bits: 8,
        group_size: 64,
        mode: "affine".to_string(),
    };

    // FFN → mxfp4: dense `.mlp.*`, MoE stacked experts (`switch_mlp.*`),
    // and the shared expert (`shared_expert.*`).
    for key in [
        "language_model.model.layers.0.mlp.gate_proj.weight",
        "language_model.model.layers.0.mlp.up_proj.weight",
        "language_model.model.layers.0.mlp.down_proj.weight",
        "language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.3.mlp.switch_mlp.up_proj.weight",
        "language_model.model.layers.3.mlp.switch_mlp.down_proj.weight",
        "language_model.model.layers.3.mlp.shared_expert.gate_proj.weight",
        "language_model.model.layers.3.mlp.shared_expert.up_proj.weight",
        "language_model.model.layers.3.mlp.shared_expert.down_proj.weight",
    ] {
        assert_eq!(predicate(key), mxfp4(), "{key} must be mxfp4 4/32");
    }

    // lm_head → mxfp4 (handled before should_quantize, which excludes it).
    assert_eq!(
        predicate("language_model.lm_head.weight"),
        mxfp4(),
        "lm_head must be mxfp4 4/32"
    );

    // Attention (q/k/v/o) and the large GDN projections → mxfp8.
    for key in [
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.0.self_attn.k_proj.weight",
        "language_model.model.layers.0.self_attn.v_proj.weight",
        "language_model.model.layers.0.self_attn.o_proj.weight",
        "language_model.model.layers.1.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.1.linear_attn.in_proj_z.weight",
        "language_model.model.layers.1.linear_attn.out_proj.weight",
    ] {
        assert_eq!(predicate(key), mxfp8(), "{key} must be mxfp8 8/32");
    }

    // Split low-rank GDN projections → 8-bit affine (T=0 MTP↔AR
    // bit-exactness); must not be swept into the mxfp8 GDN group.
    for key in [
        "language_model.model.layers.1.linear_attn.in_proj_a.weight",
        "language_model.model.layers.1.linear_attn.in_proj_b.weight",
    ] {
        assert_eq!(predicate(key), affine8(), "{key} must be affine 8/64");
    }

    // All four router-gate spellings → 8-bit affine (mxfp8 destroys top-K
    // routing precision).
    for key in [
        "language_model.model.layers.2.mlp.gate.weight",
        "language_model.model.layers.2.mlp.shared_expert_gate.weight",
        "language_model.model.layers.2.mlp.router.proj.weight",
        "language_model.model.layers.2.feed_forward.gate.weight",
    ] {
        assert_eq!(
            predicate(key),
            affine8(),
            "router gate {key} must be affine 8/64"
        );
    }
}

#[test]
fn nvidia_recipe_skips_protected_keys() {
    // Every non-quantizable tensor class stays bf16 (explicit `Skip`).
    let predicate = build_nvidia_recipe();
    for key in [
        // MTP head (bf16) — bare and wrapped forms.
        "mtp.layers.0.self_attn.q_proj.weight",
        "language_model.model.mtp.layers.0.mlp.gate_proj.weight",
        // Token embedding.
        "language_model.model.embed_tokens.weight",
        // Vision encoder (`visual.*.mlp.*` must NOT reach the FFN branch).
        "visual.blocks.0.mlp.linear_fc1.weight",
        // GDN conv + scalar params.
        "language_model.model.layers.1.linear_attn.conv1d.weight",
        "language_model.model.layers.1.linear_attn.A_log",
        "language_model.model.layers.1.linear_attn.dt_bias",
        // Fused low-rank projection (loader concats a/b into this; not
        // directly quantized).
        "language_model.model.layers.1.linear_attn.in_proj_ba.weight",
        // Norm.
        "language_model.model.layers.0.input_layernorm.weight",
    ] {
        assert_eq!(
            predicate(key),
            QuantDecision::Skip,
            "{key} must stay bf16 (Skip)"
        );
    }
}

#[test]
fn build_predicate_for_recipe_accepts_nvidia() {
    // Dispatch must recognize "nvidia" and return a working predicate; the
    // fixed format map ignores the bits/group_size args passed here.
    let predicate =
        build_predicate_for_recipe("nvidia", &[], 4, 32).expect("nvidia recipe must dispatch");
    assert_eq!(
        predicate("language_model.model.layers.0.mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string(),
        },
    );
}

#[test]
fn sanitize_lfm2_moe_rejects_dense_packed_weight_without_sidecar() {
    // The DENSE (non-expert) analog of the per-expert no-sidecar case: a dense
    // layer ships a packed `Uint32` `.weight` with no `.scales`. It is not
    // touched by the per-expert guards (no `experts.`), so the final invariant
    // guard must reject it — otherwise it would be saved as a packed weight
    // with no sidecar and loaded as bf16 → garbage.
    let cfg = lfm2_moe_config(); // layer 0 is dense (num_dense_layers = 1).

    let h = 4i64;
    let inter = 8i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // Dense layer 0: packed `w1` (renamed to `gate_proj`), NO sidecar.
    let packed = (inter * h / 8).max(1);
    let packed_data: Vec<u32> = vec![0u32; packed as usize];
    p.insert(
        "model.layers.0.feed_forward.w1.weight".into(),
        MxArray::from_uint32(&packed_data, &[packed]).expect("from_uint32 packed weight"),
    );

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("dense packed weight without sidecar must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("has no quant sidecar"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn sanitize_lfm2_moe_rejects_quantized_depthwise_conv() {
    // The depthwise short conv is NEVER quantized — the loader always clones
    // `conv.conv.weight` into a dense `Conv1d`. A malformed source that ships a
    // non-float conv weight WITH a `.scales` sidecar would satisfy a naive
    // sidecar-presence check yet load as a dense conv → garbage. The final
    // invariant must reject it regardless of the sidecar (base-aware).
    let cfg = lfm2_moe_config();

    let h = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // Layer 0 depthwise conv: packed `Uint32` weight WITH a `.scales` sidecar.
    let packed = 4i64;
    let packed_data: Vec<u32> = vec![0u32; packed as usize];
    p.insert(
        "model.layers.0.conv.conv.weight".into(),
        MxArray::from_uint32(&packed_data, &[packed]).expect("from_uint32 packed weight"),
    );
    p.insert(
        "model.layers.0.conv.conv.scales".into(),
        lfm2_bf16(&[h, 1], 1.0),
    );

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("quantized depthwise conv must be rejected even with a sidecar");
    let msg = err.to_string();
    assert!(
        msg.contains("always-dense"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn sanitize_lfm2_moe_rejects_quantized_norm_weight() {
    // Norm weights (RMSNorm/LayerNorm) are ALWAYS loaded dense — the loader has
    // no quantized path for any `*norm.weight`. A malformed source that ships a
    // non-float norm weight WITH a `.scales` sidecar would satisfy a naive
    // sidecar check yet load as a dense norm → garbage. The base-aware
    // invariant must reject every `*norm.weight` non-float value, sidecar or
    // not. (`embedding_norm` here; per-layer operator_norm/ffn_norm/q_layernorm/
    // k_layernorm and the final `norm` share the `norm.weight` suffix.)
    let cfg = lfm2_moe_config();

    let h = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );

    // embedding_norm: packed `Uint32` weight WITH a `.scales` sidecar.
    let packed = 4i64;
    let packed_data: Vec<u32> = vec![0u32; packed as usize];
    p.insert(
        "model.embedding_norm.weight".into(),
        MxArray::from_uint32(&packed_data, &[packed]).expect("from_uint32 packed weight"),
    );
    p.insert(
        "model.embedding_norm.scales".into(),
        lfm2_bf16(&[h, 1], 1.0),
    );

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("quantized norm weight must be rejected even with a sidecar");
    let msg = err.to_string();
    assert!(
        msg.contains("always-dense"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn sanitize_lfm2_moe_keeps_already_stacked_quant_group() {
    // The final invariant guard must NOT over-reject a legitimately quantized
    // tensor: an already-STACKED affine quant group (`switch_mlp.*.weight`
    // packed `Uint32` + matching `switch_mlp.*.scales`) carries its sidecar, so
    // it passes through untouched (no `experts.` → no stacking; `.scales`
    // present → Step-3 skips the cast; sidecar present → final guard passes).
    let cfg = lfm2_moe_config();

    let h = 4i64;
    let moe_inter = 6i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // MoE layer 1: already-stacked affine quant group with sidecar.
    let packed = (moe_inter * h / 8).max(1);
    let packed_data: Vec<u32> = vec![0u32; packed as usize];
    let base = "model.layers.1.feed_forward.switch_mlp.gate_proj";
    p.insert(
        format!("{base}.weight"),
        MxArray::from_uint32(&packed_data, &[packed]).expect("from_uint32 packed weight"),
    );
    p.insert(format!("{base}.scales"), lfm2_bf16(&[moe_inter, 1], 1.0));

    let out = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .expect("already-stacked quant group must pass");
    assert!(out.contains_key(&format!("{base}.weight")));
    assert!(out.contains_key(&format!("{base}.scales")));
}

/// The lfm2 Step-3 cast loop must NOT blanket-skip every `.scales` key: a
/// pre-quantized sym8 pair whose [N] scales arrive as BFloat16/Float16 must
/// be normalized, or the strict sym8 loader
/// (`try_build_sym8_quantized_linear`) rejects the output. DENSE fixture
/// (no `num_experts`): the pair sits on a dense feed_forward projection,
/// so neither the per-expert sidecar reject (scoped to
/// `feed_forward.experts.*`) nor expert stacking touches it, and the final
/// backstop passes because the Int8 weight keeps its `.scales` sidecar.
#[test]
fn sanitize_lfm2_moe_normalizes_half_precision_sym8_scales() {
    let cfg = serde_json::json!({
        "model_type": "lfm2",
        "num_hidden_layers": 1,
        "tie_word_embeddings": true,
    });

    let h = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));
    // Ordinary f32 tensor: must still be cast to the target dtype.
    p.insert(
        "model.layers.0.operator_norm.weight".into(),
        lfm2_f32(&[h], 1.0),
    );

    // Dense sym8 pair on `feed_forward.w1` (Step-1 renames it to
    // `gate_proj`): Int8 [N, K] weight + BFloat16 [N] scales (0.5 is
    // exactly representable in bf16, so the upcast must round-trip the
    // value exactly).
    p.insert(
        "model.layers.0.feed_forward.w1.weight".into(),
        MxArray::from_float32(&vec![1.0f32; 128], &[8, 16])
            .expect("from_float32 sym8 weight")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    p.insert(
        "model.layers.0.feed_forward.w1.scales".into(),
        lfm2_bf16(&[8], 0.5),
    );

    let out = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .expect("sanitize must succeed");

    let scales = out
        .get("model.layers.0.feed_forward.gate_proj.scales")
        .expect("sym8 scales must survive (renamed w1 → gate_proj)");
    assert_eq!(
        scales.dtype().expect("scales dtype"),
        DType::Float32,
        "half-precision sym8 .scales must be normalized to Float32"
    );
    let vals: Vec<f32> = scales.to_float32().expect("scales values").to_vec();
    assert!(
        vals.iter().all(|&v| v == 0.5),
        "normalize must be a lossless upcast: {vals:?}"
    );
    let w = out
        .get("model.layers.0.feed_forward.gate_proj.weight")
        .expect("sym8 weight must survive");
    assert_eq!(w.dtype().expect("weight dtype"), DType::Int8);
    // Ordinary float tensors are still cast to the target dtype.
    let norm = out
        .get("model.layers.0.operator_norm.weight")
        .expect("operator_norm must survive");
    assert_eq!(norm.dtype().expect("norm dtype"), DType::BFloat16);
}

/// Malformed sym8-like storage (Int8 weight + Uint8 [N] scales) in the
/// lfm2 cast loop must fail loud naming the (renamed) tensor rather than
/// emitting output every strict loader rejects. Dense fixture, same as
/// above: no earlier guard sees the pair (no `experts.` → no per-expert
/// reject; no stacking), so the cast loop is the rejection point — the
/// final backstop never runs.
#[test]
fn sanitize_lfm2_moe_rejects_malformed_sym8_scales() {
    let cfg = serde_json::json!({
        "model_type": "lfm2",
        "num_hidden_layers": 1,
        "tie_word_embeddings": true,
    });

    let h = 4i64;
    let mut p: HashMap<String, MxArray> = HashMap::new();
    p.insert(
        "model.embed_tokens.weight".into(),
        lfm2_bf16(&[16, h], 0.01),
    );
    p.insert("model.embedding_norm.weight".into(), lfm2_bf16(&[h], 1.0));

    // Int8 [N, K] weight + Uint8 [N] scales: sym8-like but unloadable.
    p.insert(
        "model.layers.0.feed_forward.w1.weight".into(),
        MxArray::from_float32(&vec![1.0f32; 128], &[8, 16])
            .expect("from_float32 sym8 weight")
            .astype(DType::Int8)
            .expect("astype int8"),
    );
    p.insert(
        "model.layers.0.feed_forward.w1.scales".into(),
        MxArray::from_float32(&[0.0f32; 8], &[8])
            .expect("from_float32 scales")
            .astype(DType::Uint8)
            .expect("astype uint8"),
    );

    let err = recipe::Lfm2Recipe
        .sanitize(p, &cfg, "bfloat16", true, false)
        .err()
        .expect("Uint8 .scales next to an Int8 .weight must be rejected");
    let msg = err.to_string();
    // Step 1 renames `w1.scales` → `gate_proj.scales` before the cast loop.
    assert!(
        msg.contains("model.layers.0.feed_forward.gate_proj.scales"),
        "error must name the malformed tensor: {msg}"
    );
    assert!(
        msg.contains("well-formed checkpoint"),
        "error must point at the recovery path: {msg}"
    );
}

#[test]
fn lfm2_router_gate_is_router_gate() {
    // The lfm2 router (`feed_forward.gate`) MUST be treated as a router gate
    // so it routes to the 8-bit affine branch.
    assert!(is_router_gate(
        "language_model.model.layers.5.feed_forward.gate.weight"
    ));
    assert!(is_router_gate("model.layers.5.feed_forward.gate.weight"));
    // Sanity: qwen-style gates still match.
    assert!(is_router_gate("model.layers.0.mlp.gate.weight"));
}

#[test]
fn lfm2_depthwise_conv_not_quantized() {
    // The depthwise short conv must never be quantized.
    assert!(!should_quantize(
        "model.layers.0.conv.conv.weight",
        /* embed_quantizable */ false
    ));
    // But the conv in/out projections (standard matmuls) SHOULD be.
    assert!(should_quantize("model.layers.0.conv.in_proj.weight", false));
    assert!(should_quantize(
        "model.layers.0.conv.out_proj.weight",
        false
    ));
    // And stacked experts SHOULD be quantizable.
    assert!(should_quantize(
        "model.layers.1.feed_forward.switch_mlp.gate_proj.weight",
        false
    ));
}

#[test]
fn embed_tokens_quantized_only_when_embed_quantizable() {
    // Default (non-lfm2): the token embedding is SKIPPED (preserves
    // qwen3_5/gemma4 behavior).
    assert!(!should_quantize(
        "model.embed_tokens.weight",
        /* embed_quantizable */ false
    ));
    assert!(!should_quantize(
        "model.language_model.embedding.weight",
        false
    ));

    // lfm2/lfm2_moe opt-in: the PACKED embedding backend handles a
    // quantized table, so the embedding IS quantizable.
    assert!(should_quantize(
        "model.embed_tokens.weight",
        /* embed_quantizable */ true
    ));

    // A TIED lm_head is ALWAYS excluded, even when embeds are quantizable
    // (it is dropped at sanitize; we never quantize an output head here).
    assert!(!should_quantize("lm_head.weight", true));
    assert!(!should_quantize("lm_head.weight", false));
}

#[test]
fn split_policy_is_not_wrapped_by_mtp_quant_policy() {
    // Mirror the production gate in `convert_model`: the wrapper is applied
    // only for non-off, non-split policies. Verify split + a quantizing
    // recipe produces a Skip for an MTP layer linear (would be Custom if
    // the wrapper were applied).
    let quant_mtp = "split";
    let base = build_qwen35_recipe(4, 64);
    let predicate: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        if quant_mtp != "off" && quant_mtp != "split" {
            apply_mtp_quant_policy(base, quant_mtp.to_string())
        } else {
            base
        };
    assert_eq!(
        predicate("mtp.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Skip,
    );

    // Contrast: `all` policy WOULD quantize the same MTP layer linear.
    let base_all = build_qwen35_recipe(4, 64);
    let quant_mtp_all = "all";
    let predicate_all: Box<dyn Fn(&str) -> QuantDecision + Send + Sync> =
        if quant_mtp_all != "off" && quant_mtp_all != "split" {
            apply_mtp_quant_policy(base_all, quant_mtp_all.to_string())
        } else {
            base_all
        };
    assert_ne!(
        predicate_all("mtp.layers.0.self_attn.q_proj.weight"),
        QuantDecision::Skip,
        "the `all` policy must re-enable MTP layer-linear quantization"
    );
}

// ── stale legacy sidecar removal in split mode ──

#[test]
fn remove_stale_legacy_mtp_artifacts_removes_all_known_sidecars() {
    let tmp = std::env::temp_dir().join(format!("convert_split_stale_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("mtp")).expect("mkdir mtp/");
    // Create every legacy sidecar candidate plus an unrelated file.
    std::fs::write(tmp.join("mtp.safetensors"), b"stale").unwrap();
    std::fs::write(tmp.join("mtp/weights.safetensors"), b"stale").unwrap();
    std::fs::write(tmp.join("model-mtp.safetensors"), b"stale").unwrap();
    std::fs::write(tmp.join("mtplx_runtime.json"), b"{}").unwrap();
    std::fs::write(tmp.join("config.json"), b"{}").unwrap();
    // A drafter dir that must be left untouched.
    std::fs::create_dir_all(tmp.join("mtp-drafter")).unwrap();
    std::fs::write(tmp.join("mtp-drafter/model.safetensors"), b"keep").unwrap();

    remove_stale_legacy_mtp_artifacts(&tmp).expect("removal must succeed");

    assert!(!tmp.join("mtp.safetensors").exists());
    assert!(!tmp.join("mtp/weights.safetensors").exists());
    assert!(!tmp.join("model-mtp.safetensors").exists());
    assert!(!tmp.join("mtplx_runtime.json").exists());
    // Unrelated files + the drafter dir survive.
    assert!(tmp.join("config.json").exists());
    assert!(tmp.join("mtp-drafter/model.safetensors").exists());
    // The `mtp/` parent dir is left in place (only its file was removed).
    assert!(tmp.join("mtp").is_dir());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn remove_stale_legacy_mtp_artifacts_is_noop_on_clean_dir() {
    let tmp = std::env::temp_dir().join(format!("convert_split_clean_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");
    std::fs::write(tmp.join("config.json"), b"{}").unwrap();
    // No sidecars present → must succeed without error and touch nothing.
    remove_stale_legacy_mtp_artifacts(&tmp).expect("noop must succeed");
    assert!(tmp.join("config.json").exists());
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Integration test: convert a real Google gemma-QAT checkpoint through the
/// full `convert_model` pipeline and verify the output config + tensor shapes.
///
/// Skipped automatically when the checkpoint is absent so CI stays green on
/// machines without the model file.
#[tokio::test]
#[ignore]
#[allow(clippy::excessive_precision)]
async fn convert_model_gemma_qat_integration() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_gemma_qat_integration",
    ) {
        return;
    }
    let ckpt = std::path::PathBuf::from(
        "/Users/brooklyn/.mlx-node/models/gemma-4-e2b-it-qat-mobile-transformers",
    );
    if !ckpt.exists() {
        eprintln!("SKIP: gemma-QAT checkpoint not found at {}", ckpt.display());
        return;
    }

    let tmp = std::env::temp_dir().join(format!(
        "gemma_qat_convert_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    let result = convert_model(ConversionOptions {
        input_dir: ckpt.to_string_lossy().to_string(),
        output_dir: tmp.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("gemma4".to_string()),
        quantize: None,
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("convert_model must succeed for gemma-QAT checkpoint");

    eprintln!(
        "Converted {} tensors from gemma-QAT checkpoint",
        result.num_tensors
    );

    // --- Config block checks ---
    let config_path = tmp.join("config.json");
    let config_str = std::fs::read_to_string(&config_path).expect("config.json must exist");
    let config: serde_json::Value =
        serde_json::from_str(&config_str).expect("config.json must be valid JSON");
    assert!(
        config.get("quantization").is_some(),
        "output config.json must have a 'quantization' block"
    );
    let quant = &config["quantization"];
    assert_eq!(
        quant["mode"].as_str(),
        Some("affine"),
        "top-level quantization.mode must be 'affine'"
    );

    // lm_head: 2-bit affine
    let lm_head_key = "language_model.model.lm_head";
    let lm = quant.get(lm_head_key).unwrap_or_else(|| {
        panic!("quantization block must contain per-layer override for {lm_head_key}")
    });
    assert_eq!(lm["bits"].as_i64(), Some(2), "{lm_head_key} bits must be 2");
    assert_eq!(
        lm["mode"].as_str(),
        Some("affine"),
        "{lm_head_key} mode must be 'affine'"
    );

    // embed_tokens: 2-bit affine, group_size=128
    let et_key = "language_model.model.embed_tokens";
    let et = quant.get(et_key).unwrap_or_else(|| {
        panic!("quantization block must contain per-layer override for {et_key}")
    });
    assert_eq!(et["bits"].as_i64(), Some(2), "{et_key} bits must be 2");
    assert_eq!(
        et["group_size"].as_i64(),
        Some(128),
        "{et_key} group_size must be 128"
    );
    assert_eq!(
        et["mode"].as_str(),
        Some("affine"),
        "{et_key} mode must be 'affine'"
    );

    // embed_tokens_per_layer: 4-bit affine, group_size=128
    let ple_key = "language_model.model.embed_tokens_per_layer";
    let ple = quant.get(ple_key).unwrap_or_else(|| {
        panic!("quantization block must contain per-layer override for {ple_key}")
    });
    assert_eq!(ple["bits"].as_i64(), Some(4), "{ple_key} bits must be 4");
    assert_eq!(
        ple["group_size"].as_i64(),
        Some(128),
        "{ple_key} group_size must be 128"
    );
    assert_eq!(
        ple["mode"].as_str(),
        Some("affine"),
        "{ple_key} mode must be 'affine'"
    );

    // layers.0.self_attn.q_proj: 4-bit affine
    let q_proj_key = "language_model.model.layers.0.self_attn.q_proj";
    let qp = quant.get(q_proj_key).unwrap_or_else(|| {
        panic!("quantization block must contain per-layer override for {q_proj_key}")
    });
    assert_eq!(qp["bits"].as_i64(), Some(4), "{q_proj_key} bits must be 4");
    assert_eq!(
        qp["mode"].as_str(),
        Some("affine"),
        "{q_proj_key} mode must be 'affine'"
    );

    // layers.20.mlp.down_proj: 2-bit affine (layer >= 15 → 2-bit MLP)
    let down_key = "language_model.model.layers.20.mlp.down_proj";
    let dp = quant.get(down_key).unwrap_or_else(|| {
        panic!("quantization block must contain per-layer override for {down_key}")
    });
    assert_eq!(dp["bits"].as_i64(), Some(2), "{down_key} bits must be 2");
    assert_eq!(
        dp["mode"].as_str(),
        Some("affine"),
        "{down_key} mode must be 'affine'"
    );

    // All per-layer entries (objects) must have mode == "affine"
    if let Some(obj) = quant.as_object() {
        for (k, v) in obj {
            if v.is_object() {
                assert_eq!(
                    v["mode"].as_str(),
                    Some("affine"),
                    "per-layer entry {k} mode must be 'affine', got {:?}",
                    v["mode"]
                );
            }
        }
    }

    // --- Dequant spot-check: layers.0.self_attn.q_proj ---
    // Load the output shard containing the q_proj triplet, dequantize, and
    // assert that scales[0,0] equals the source weight_scale[0] golden value.
    let index_path = tmp.join("model.safetensors.index.json");
    let (w_arr, s_arr, b_arr) = if index_path.exists() {
        // Sharded output: find which shard holds the q_proj weight.
        let index_str = std::fs::read_to_string(&index_path).expect("index.json must be readable");
        let index: serde_json::Value =
            serde_json::from_str(&index_str).expect("index.json must be valid JSON");
        let weight_map = index["weight_map"]
            .as_object()
            .expect("weight_map must be an object");
        let shard_name = weight_map
            .get("language_model.model.layers.0.self_attn.q_proj.weight")
            .and_then(|v| v.as_str())
            .expect("q_proj.weight must appear in weight_map");
        let shard_path = tmp.join(shard_name);
        let shard_tensors = load_safetensors_lazy(&shard_path).expect("shard must load");
        (
            shard_tensors
                .get("language_model.model.layers.0.self_attn.q_proj.weight")
                .expect("q_proj.weight must be in shard")
                .clone(),
            shard_tensors
                .get("language_model.model.layers.0.self_attn.q_proj.scales")
                .expect("q_proj.scales must be in shard")
                .clone(),
            shard_tensors
                .get("language_model.model.layers.0.self_attn.q_proj.biases")
                .expect("q_proj.biases must be in shard")
                .clone(),
        )
    } else {
        let single = tmp.join("model.safetensors");
        let tensors = load_safetensors_lazy(&single).expect("model.safetensors must load");
        (
            tensors
                .get("language_model.model.layers.0.self_attn.q_proj.weight")
                .expect("q_proj.weight")
                .clone(),
            tensors
                .get("language_model.model.layers.0.self_attn.q_proj.scales")
                .expect("q_proj.scales")
                .clone(),
            tensors
                .get("language_model.model.layers.0.self_attn.q_proj.biases")
                .expect("q_proj.biases")
                .clone(),
        )
    };
    // scales[0, 0] must equal the source weight_scale[0] golden: 0.001944516087.
    // This verifies the lossless repack: the affine per-group scale in row-0,
    // group-0 must match the original per-row weight_scale (all groups in row 0
    // share the same symmetric-per-row scale after the repack).
    let scales_f32 = s_arr.to_float32().expect("scales must be f32");
    let scale_00 = scales_f32.first().expect("scales must be non-empty");
    assert!(
        (scale_00 - 0.001944516087_f32).abs() < 1e-6,
        "q_proj scales[0,0] = {scale_00} != golden 0.001944516087"
    );
    eprintln!("q_proj scales[0,0] = {scale_00} (golden 0.001944516087) ✓");
    // Suppress unused-variable warnings for the weight and biases arrays we
    // loaded alongside scales (loaded to confirm they exist; scale is the check).
    let _ = (&w_arr, &b_arr);

    // --- Vision tensor is floating/dense (no .scales sibling) ---
    // Find a vision_tower weight key in the output shards and confirm there
    // is no adjacent .scales key (I8 modules were dequanted to bf16).
    let (found_vision_weight, found_vision_scales) = if index_path.exists() {
        let index_str = std::fs::read_to_string(&index_path).expect("index.json must be readable");
        let index: serde_json::Value = serde_json::from_str(&index_str).unwrap();
        let weight_map = index["weight_map"].as_object().unwrap();
        let has_weight = weight_map
            .keys()
            .any(|k| k.starts_with("vision_tower.") && k.ends_with(".weight"));
        let has_scales = weight_map
            .keys()
            .any(|k| k.starts_with("vision_tower.") && k.ends_with(".scales"));
        (has_weight, has_scales)
    } else {
        let single = tmp.join("model.safetensors");
        let tensors = load_safetensors_lazy(&single).expect("model.safetensors must load");
        let has_weight = tensors
            .keys()
            .any(|k| k.starts_with("vision_tower.") && k.ends_with(".weight"));
        let has_scales = tensors
            .keys()
            .any(|k| k.starts_with("vision_tower.") && k.ends_with(".scales"));
        (has_weight, has_scales)
    };
    assert!(
        found_vision_weight,
        "output must contain at least one vision_tower.*.weight tensor"
    );
    assert!(
        !found_vision_scales,
        "vision_tower tensors must be floating/dense: no .scales sidecar expected"
    );
    eprintln!("vision_tower tensors are dense (no .scales) ✓");

    let _ = std::fs::remove_dir_all(&tmp);
}

/// Gemma-prequant conversions must write an HONEST top-level
/// `quantization` block. The importer repacks
/// every 2/4-bit module to MLX affine at group_size=128 (mode "affine",
/// bits per the E2B schedule) and records a complete per-layer override
/// for each — but the top-level values come from the `--quantize` CLI
/// defaults (group_size=64), which this path never uses. An external
/// mlx-lm-style loader that trusts the top-level default for any tensor
/// lacking an override would mis-dequantize at group 64.
///
/// Fully synthetic (tiny tensors, no checkpoint needed): drives the real
/// `convert_model` pipeline end-to-end and asserts on the WRITTEN
/// config.json.
#[tokio::test]
async fn convert_model_gemma_prequant_top_level_block_is_honest() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_gemma_prequant_top_level_block_is_honest",
    ) {
        return;
    }
    let base = std::env::temp_dir().join(format!(
        "gemma_prequant_toplevel_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");

    // config.json: gemma quant_method + the exact E2B module_quant_configs
    // schedule `validate_e2b_qat_schedule` pins.
    let config = serde_json::json!({
        "tie_word_embeddings": false,
        "quantization_config": {
            "quant_method": "gemma",
            "module_quant_configs": {
                "^lm_head$": { "num_bits": 2 },
                "language_model\\.embed_tokens$": { "num_bits": 2 },
                "language_model\\.embed_tokens_per_layer$": { "num_bits": 4 },
                "language_model\\.layers\\.(\\d|1[0-4])\\.mlp\\.": { "num_bits": 4 },
                "language_model\\.layers\\.\\d+\\.mlp\\.": { "num_bits": 2 },
                "language_model\\.layers\\.\\d+\\.self_attn\\.": { "num_bits": 4 }
            }
        }
    });
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .expect("write config.json");

    // Synthetic source tensors in the wNa8o8 layout:
    //  - 4-bit packed U8 `[out, in/2]` + per-row f32 scale `[out, 1]`
    //  - 2-bit packed U8 `[out, in/4]` + per-row f32 scale
    //  - I8 gate `[out, in]` + per-row f32 scale (dequants to dense bf16)
    //  - float norm passthrough
    // Two 4-bit modules vs one 2-bit module makes the modal bit-width an
    // unambiguous 4, mirroring the real E2B checkpoint where 4-bit
    // modules dominate.
    let mut src: HashMap<String, MxArray> = HashMap::new();
    let row_scales = [0.5f32, 0.25, 0.125, 0.0625];
    for name in ["q_proj", "k_proj"] {
        // 4-bit, in_features=128 → 64 packed bytes per row.
        src.insert(
            format!("model.language_model.layers.0.self_attn.{name}.weight"),
            MxArray::from_uint8(&[0x88u8; 4 * 64], &[4, 64]).unwrap(),
        );
        src.insert(
            format!("model.language_model.layers.0.self_attn.{name}.weight_scale"),
            MxArray::from_float32(&row_scales, &[4, 1]).unwrap(),
        );
    }
    // 2-bit MLP linear (layer 20 ≥ 15), in_features=128 → 32 bytes per row.
    src.insert(
        "model.language_model.layers.20.mlp.down_proj.weight".to_string(),
        MxArray::from_uint8(&[0x66u8; 4 * 32], &[4, 32]).unwrap(),
    );
    src.insert(
        "model.language_model.layers.20.mlp.down_proj.weight_scale".to_string(),
        MxArray::from_float32(&row_scales, &[4, 1]).unwrap(),
    );
    // I8 per-layer gate → dense bf16 `.weight`, no `.scales`, no override.
    src.insert(
        "model.language_model.layers.0.per_layer_input_gate.weight".to_string(),
        MxArray::from_int8(&[7i8; 4 * 16], &[4, 16]).unwrap(),
    );
    src.insert(
        "model.language_model.layers.0.per_layer_input_gate.weight_scale".to_string(),
        MxArray::from_float32(&row_scales, &[4, 1]).unwrap(),
    );
    // Float passthrough.
    src.insert(
        "model.language_model.layers.0.input_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.0f32; 16], &[16]).unwrap(),
    );
    mlx_core::utils::safetensors::save_safetensors(input.join("model.safetensors"), &mut src, None)
        .expect("write synthetic model.safetensors");

    let result = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("gemma4".to_string()),
        quantize: None,
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("synthetic gemma-prequant conversion must succeed");
    assert!(result.num_tensors > 0);

    let config_str =
        std::fs::read_to_string(output.join("config.json")).expect("output config.json must exist");
    let out_config: serde_json::Value =
        serde_json::from_str(&config_str).expect("output config.json must be valid JSON");
    // Surviving into the output, the gemma source alias would contradict
    // the block below and the loader refuses disagreeing aliases.
    assert!(
        out_config.get("quantization_config").is_none(),
        "the source alias must not survive: {:?}",
        out_config.get("quantization_config")
    );
    let block = out_config
        .get("quantization")
        .expect("output config.json must carry a top-level `quantization` block");
    assert_eq!(
        block["group_size"].as_i64(),
        Some(128),
        "top-level group_size must match the 128-group affine sidecars the \
         importer writes, got {:?}",
        block["group_size"]
    );
    assert_eq!(
        block["bits"].as_i64(),
        Some(4),
        "top-level bits must be the modal sidecar bit-width (4), got {:?}",
        block["bits"]
    );
    assert_eq!(
        block["mode"].as_str(),
        Some("affine"),
        "top-level mode must be 'affine', got {:?}",
        block["mode"]
    );
    // Per-layer overrides keep their true (schedule) values.
    assert_eq!(
        block["language_model.model.layers.0.self_attn.q_proj"]["group_size"].as_i64(),
        Some(128)
    );
    assert_eq!(
        block["language_model.model.layers.0.self_attn.q_proj"]["bits"].as_i64(),
        Some(4)
    );
    assert_eq!(
        block["language_model.model.layers.20.mlp.down_proj"]["bits"].as_i64(),
        Some(2)
    );
    // The I8-dequant gate is dense: it must NOT get an override entry.
    assert!(
        block
            .get("language_model.model.layers.0.per_layer_input_gate")
            .is_none(),
        "I8-dequant modules are dense bf16 and must not carry an override"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn convert_model_nvidia_recipe_rejects_real_config_model_type_despite_m_override() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_nvidia_recipe_rejects_real_config_model_type_despite_m_override",
    ) {
        return;
    }
    // `-m qwen3_5` must NOT smuggle a real UNSUPPORTED
    // directory past the nvidia gate. The gate reads the input config.json's
    // actual model_type (lfm2 — still unsupported now that gemma4 is
    // allowed), so the run is rejected even though --model-type claims
    // qwen3_5. Only config.json is written — the gate must fire before
    // weights load, so the error is the model-type reject, not a
    // missing-safetensors error.
    let base = std::env::temp_dir().join(format!(
        "nvidia_gate_realconfig_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "lfm2",
            "tie_word_embeddings": false
        }))
        .unwrap(),
    )
    .expect("write config.json");

    let err = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("qwen3_5".to_string()), // caller's lie
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("nvidia".to_string()),
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .err()
    .expect("nvidia recipe must reject a real lfm2 config even with -m qwen3_5");
    assert!(
        err.reason.contains("only supported for model types") && err.reason.contains("lfm2"),
        "expected the nvidia model-type reject naming the real config type lfm2, got: {}",
        err.reason
    );
}

#[tokio::test]
async fn convert_model_nvidia_recipe_rejects_gemma4_config_with_qwen_override() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_nvidia_recipe_rejects_gemma4_config_with_qwen_override",
    ) {
        return;
    }
    // `-m qwen3_5` on a real gemma4 directory must NOT
    // sanitize as Qwen. The gate now allows gemma4, but the sanitizer
    // dispatches on --model-type; the family-agreement check rejects the
    // mismatch (config gemma4_unified vs requested qwen3_5) before the wrong
    // sanitizer runs. Only config.json is written — the gate must fire
    // before weights load, so the error is the family-mismatch reject, not a
    // missing-safetensors error.
    let base = std::env::temp_dir().join(format!(
        "nvidia_gate_gemma4_qwen_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "gemma4_unified",
            "tie_word_embeddings": false
        }))
        .unwrap(),
    )
    .expect("write config.json");

    let err = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("qwen3_5".to_string()), // caller's lie
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("nvidia".to_string()),
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .err()
    .expect("nvidia recipe must reject a gemma4 config sanitized with -m qwen3_5");
    assert!(
        err.reason
            .contains("different model family than the input config"),
        "expected the nvidia family-mismatch reject for gemma4 config + qwen3_5 override, got: {}",
        err.reason
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn convert_model_nvidia_recipe_rejects_gemma4_moe_from_text_config() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_nvidia_recipe_rejects_gemma4_moe_from_text_config",
    ) {
        return;
    }
    // Real gemma MoE configs carry `enable_moe_block`
    // under `text_config` (the root key is absent), and the loader resolves
    // it nested-first (`get_config_bool`). The gate must mirror that: a
    // gemma4 config whose enable_moe_block lives in text_config=true is MoE
    // and must be rejected (its `experts.switch_glu.*` keys would fall
    // through to bf16). Belt-and-braces: set the root key to false to prove
    // nested wins. Only config.json is written — the gate fires before
    // weights load.
    let base = std::env::temp_dir().join(format!(
        "nvidia_gate_gemma4_moe_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "gemma4_unified",
            "tie_word_embeddings": false,
            "enable_moe_block": false, // root says dense…
            "text_config": { "enable_moe_block": true } // …nested (loader-canonical) says MoE
        }))
        .unwrap(),
    )
    .expect("write config.json");

    let err = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("gemma4_unified".to_string()),
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("nvidia".to_string()),
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .err()
    .expect("nvidia recipe must reject a gemma4 MoE config (enable_moe_block in text_config)");
    assert!(
        err.reason.contains("only dense gemma4"),
        "expected the nvidia dense-only reject for a text_config MoE gemma4, got: {}",
        err.reason
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn convert_model_nvidia_recipe_rejects_gemma_qat_via_alias_override() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_nvidia_recipe_rejects_gemma_qat_via_alias_override",
    ) {
        return;
    }
    // A gemma-QAT source (`quant_method: "gemma"`) with an
    // aliased `-m gemma4_unified` must NOT slip the already-quantized
    // rejection into the generic quantizer. The FAMILY predicate
    // `is_gemma_qat_family` (gemma4/gemma4_unified collapse via
    // nvidia_recipe_family) still catches the alias for the reject. The
    // config declares model_type gemma4, so the nvidia family-agreement check
    // passes (both collapse to gemma) — the QAT gate is what must reject.
    // Only config.json is written.
    let base = std::env::temp_dir().join(format!(
        "nvidia_gate_gemma_qat_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "gemma4",
            "tie_word_embeddings": false,
            "quantization_config": { "quant_method": "gemma" }
        }))
        .unwrap(),
    )
    .expect("write config.json");

    let err = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("gemma4_unified".to_string()), // aliased override
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("nvidia".to_string()),
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .err()
    .expect("gemma-QAT source with aliased -m gemma4_unified must be rejected");
    assert!(
        err.reason
            .contains("gemma-QAT checkpoints are already quantized"),
        "expected the gemma-QAT already-quantized reject, got: {}",
        err.reason
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn convert_model_rejects_unified_gemma_qat_before_e2b_importer() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::convert_model_rejects_unified_gemma_qat_before_e2b_importer",
    ) {
        return;
    }
    // A gemma4_unified QAT (audio-carrying) must NOT reach the E2B
    // prequantized importer, which is EXACT-"gemma4" only and DROPS AUDIO.
    // The fixture uses the EXACT E2B language schedule, so
    // `validate_e2b_qat_schedule` passes and only the unified marker can
    // reject it. With the role split, the
    // unified marker (model_type gemma4_unified / unified architecture) trips
    // the explicit unified-QAT reject FIRST — hermetically, before the
    // convert mutex + enter_cpu, so no output directory is even created.
    let base = std::env::temp_dir().join(format!(
        "unified_gemma_qat_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).expect("create synthetic input dir");
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "tie_word_embeddings": false,
            // A real (non-null) audio_config: the unified checkpoint carries
            // audio the E2B importer would silently drop.
            "audio_config": { "input_feat_size": 128 },
            "quantization_config": {
                "quant_method": "gemma",
                // EXACT E2B schedule — so the pre-fix path would validate + import.
                "module_quant_configs": {
                    "^lm_head$": { "num_bits": 2 },
                    "language_model\\.embed_tokens$": { "num_bits": 2 },
                    "language_model\\.embed_tokens_per_layer$": { "num_bits": 4 },
                    "language_model\\.layers\\.(\\d|1[0-4])\\.mlp\\.": { "num_bits": 4 },
                    "language_model\\.layers\\.\\d+\\.mlp\\.": { "num_bits": 2 },
                    "language_model\\.layers\\.\\d+\\.self_attn\\.": { "num_bits": 4 }
                }
            }
        }))
        .unwrap(),
    )
    .expect("write config.json");

    let err = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: Some("gemma4_unified".to_string()),
        quantize: None, // NO quant flags: escapes the already-quantized family reject
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .err()
    .expect("unified gemma-QAT must be rejected before the E2B importer");
    assert!(
        err.reason.contains("unified gemma QAT is not supported"),
        "expected the unified gemma-QAT reject, got: {}",
        err.reason
    );
    // Hermetic: the reject fires before create_dir_all(&output_dir), so no
    // audio-dropped E2B output is ever produced. Under the pre-fix single
    // predicate the output dir WOULD have been created — this discriminates.
    assert!(
        !output.exists(),
        "no output directory should be created for a rejected unified gemma-QAT"
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// Pin the NVFP4 byte-layout contract: NVIDIA stores fp4 codes low-nibble
/// first and MLX packs the same byte stream into u32 by plain LE
/// concatenation, so the repack is a pure reinterpretation. Checked
/// against hand-computed words, then against MLX's own nvfp4 dequantizer.
#[test]
fn nemotron_nvfp4_u8_repack_matches_mlx_oracle() {
    use mlx_core::convert::recipe::repack_nvfp4_u8_to_u32;

    let codes: Vec<u8> = vec![
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5,
        13, 6, 14, 7, 15,
    ];
    // NVIDIA U8 layout: byte j = codes[2j] | (codes[2j+1] << 4).
    let bytes: Vec<u8> = codes.chunks(2).map(|c| c[0] | (c[1] << 4)).collect();
    assert_eq!(
        bytes,
        vec![
            0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5,
            0xe6, 0xf7,
        ]
    );
    let u8_arr = MxArray::from_uint8(&bytes, &[2, 8]).unwrap();
    let repacked = repack_nvfp4_u8_to_u32(&u8_arr).unwrap();
    assert_eq!(
        repacked.to_uint32().unwrap().to_vec(),
        vec![0x76543210u32, 0xfedcba98, 0xb3a29180, 0xf7e6d5c4],
        "nvfp4 U8->u32 repack must be plain LE byte concatenation"
    );

    // 0x38 is the unit E4M3 scale byte (== 1.0).
    let scales = MxArray::from_uint8(&[0x38, 0x38], &[2, 1]).unwrap();
    let mode_c = std::ffi::CString::new("nvfp4").unwrap();
    let dequant_handle = unsafe {
        mlx_sys::mlx_dequantize(
            repacked.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            0, // float32
            mode_c.as_ptr(),
        )
    };
    assert!(!dequant_handle.is_null(), "mlx_dequantize for nvfp4 failed");
    let dequant = MxArray::from_handle(dequant_handle, "nvfp4_dequant").unwrap();
    let decoded: Vec<f32> = dequant.to_float32().unwrap().to_vec();
    let lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    assert_eq!(decoded.len(), codes.len());
    for (i, (got, code)) in decoded.iter().zip(codes.iter()).enumerate() {
        // Code 8 is negative zero. The former array-export add-zero
        // kernel erased its sign; compare with the native scalar too so
        // this oracle checks dequantization independently of export.
        assert_eq!(got.to_bits(), dequant.item_at_float32(i).unwrap().to_bits());
        let want = lut[*code as usize];
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "nvfp4 dequant of repacked element {i}: code {code}"
        );
    }
}

/// E4M3 decode/encode round-trips, plus the pinned reason the ingest never
/// folds `weight_scale_2` into the per-group scale. S2 must stay at the
/// real checkpoint's magnitude: at any s2 near 1 the products stay in
/// E4M3's NORMAL range and the fold looks like a harmless one-ulp re-round.
#[test]
fn nemotron_e4m3_decode_roundtrip_and_subnormal_fold_is_lossy() {
    use mlx_core::convert::recipe::decode_e4m3;
    use mlx_core::convert::recipe::encode_e4m3_round;

    assert_eq!(decode_e4m3(0x00), 0.0, "zero");
    assert_eq!(decode_e4m3(0x80), -0.0, "negative zero");
    // 0x3E = sign 0, exp 0b0111 = 7, mant 0b110 = 6 -> 2^0 * 1.75
    assert_eq!(decode_e4m3(0x3E), 1.75, "normal 1.75");
    // e4m3 max finite: exp 15, mant 6 -> 2^8 * 1.75 = 448
    assert_eq!(decode_e4m3(0x7E), 448.0, "max positive");
    assert_eq!(decode_e4m3(0xFE), -448.0, "max negative");
    // subnormal: exp 0, mant 1 -> 2^-6 * 1/8
    assert!((decode_e4m3(0x01) - 0.001953125).abs() < 1e-9, "subnormal");

    assert_eq!(encode_e4m3_round(448.0), 0x7E, "saturate positive");
    assert_eq!(encode_e4m3_round(500.0), 0x7E, "clamp positive");
    assert_eq!(encode_e4m3_round(-500.0), 0xFE, "clamp negative");
    assert_eq!(encode_e4m3_round(0.0), 0x00, "zero encodes zero");
    assert_eq!(encode_e4m3_round(1.75), 0x3E, "exact representable");

    const S2: f32 = 8.646647e-5;
    // E4M3's smallest NORMAL magnitude; below it relative precision
    // collapses onto a fixed 2^-9 step.
    const E4M3_MIN_NORMAL: f32 = 0.015625; // 2^-6

    let mut subnormal = 0usize;
    let mut lossy = 0usize;
    let mut total = 0usize;
    // Below 0x38 (= 1.0) the product underflows E4M3 entirely, which would
    // make the point trivially.
    for b in 0x38u8..=0x7E {
        let product = decode_e4m3(b) * S2;
        let reencoded = decode_e4m3(encode_e4m3_round(product));
        let rel = (reencoded - product).abs() / product;
        total += 1;
        if product < E4M3_MIN_NORMAL {
            subnormal += 1;
        }
        if rel > 0.05 {
            lossy += 1;
        }
    }
    assert_eq!(total, 71);
    assert!(
        subnormal * 3 >= total * 2,
        "expected the great majority of decode_e4m3(b) * {S2} products to be E4M3-subnormal, got {subnormal}/{total}"
    );
    assert!(
        lossy * 2 > total,
        "expected re-encoding decode_e4m3(b) * {S2} through E4M3 to lose >5% for a majority of bytes, got {lossy}/{total}"
    );

    // Concrete anchors: 0x60 decodes to 32.0, and 32.0 * S2 is subnormal.
    let p60 = decode_e4m3(0x60) * S2;
    assert!(p60 < E4M3_MIN_NORMAL);
    let r60 = (decode_e4m3(encode_e4m3_round(p60)) - p60).abs() / p60;
    assert!(
        r60 > 0.25,
        "0x60 fold error {r60} should be ~0.294, not within an ulp"
    );
    let p70 = decode_e4m3(0x70) * S2;
    assert!(p70 < E4M3_MIN_NORMAL);
    let r70 = (decode_e4m3(encode_e4m3_round(p70)) - p70).abs() / p70;
    assert!(r70 > 0.05, "0x70 fold error {r70} should be ~0.059");
}

/// The NVFP4 ingest keeps the per-group E4M3 scale bytes BYTE-IDENTICAL in
/// `.scales` and emits `weight_scale_2` as a separate Float32
/// `.global_scale` ([E] for stacked experts). Reintroducing the fold fails
/// (i) on the first scale byte and (iii) numerically — but only because the
/// fixture keeps a RANK-0 weight_scale_2 at the real subnormal magnitude
/// and scales spanning 0x01 (subnormal) through 0x7E (max finite).
#[test]
fn nemotron_nvfp4_ingest_keeps_e4m3_scales_byte_identical_and_emits_global_scale() {
    use mlx_core::convert::recipe::ConversionRecipe;
    use mlx_core::convert::recipe::NemotronHRecipe;
    use mlx_core::convert::recipe::decode_e4m3;

    // Per-expert spread, so a scalar implementation mis-scales all but one.
    const S2: [f32; 3] = [8.646647e-5, 5.658e-5, 2.124e-4];
    // Scale bytes spanning subnormal (0x01) to max finite (0x7E).
    const WS: [u8; 8] = [0x01, 0x08, 0x20, 0x3E, 0x5A, 0x70, 0x7E, 0x38];
    // Two fp4 codes per byte, low nibble first: [N=2, K/2=32] => K = 64,
    // four 16-wide groups per row, matching WS's 8 scale bytes.
    const W: [u8; 64] = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE,
        0xF0, 0x02, 0x46, 0x8A, 0xCE, 0x13, 0x57, 0x9B, 0xDF, 0x24, 0x68, 0xAC, 0xE0, 0x35, 0x79,
        0xBD, 0xF1, 0x0F, 0x1E, 0x2D, 0x3C, 0x4B, 0x5A, 0x69, 0x78, 0x87, 0x96, 0xA5, 0xB4, 0xC3,
        0xD2, 0xE1, 0xF0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC,
        0xDD, 0xEE, 0xFF, 0x00,
    ];

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    for (e, s2) in S2.iter().enumerate() {
        for proj in ["up_proj", "down_proj"] {
            let base = format!("backbone.layers.0.mixer.experts.{e}.{proj}");
            weights.insert(
                format!("{base}.weight"),
                MxArray::from_uint8(&W, &[2, 32]).unwrap(),
            );
            weights.insert(
                format!("{base}.weight_scale"),
                MxArray::from_uint8(&WS, &[2, 4]).unwrap(),
            );
            // RANK-0 scalar, exactly like the real tensor.
            weights.insert(
                format!("{base}.weight_scale_2"),
                MxArray::from_float32(&[*s2], &[]).unwrap(),
            );
        }
    }
    weights.insert(
        "backbone.layers.0.norm.weight".to_string(),
        MxArray::from_float32(&[1.0; 4], &[4]).unwrap(),
    );

    let config = serde_json::json!({
        "layers_block_type": ["moe"],
        "n_routed_experts": 3,
    });
    let out = NemotronHRecipe
        .sanitize(weights, &config, "bfloat16", false, false)
        .expect("ingest must succeed");

    let base = "backbone.layers.0.mixer.experts.up_proj";
    let scales = &out[&format!("{base}.scales")];
    assert!(matches!(scales.dtype().unwrap(), DType::Uint8));
    assert_eq!(scales.shape().unwrap().as_ref(), &[3, 2, 4]);
    let scale_bytes = scales.to_uint8().unwrap();
    for e in 0..3 {
        for (g, want) in WS.iter().enumerate() {
            assert_eq!(
                scale_bytes[e * WS.len() + g],
                *want,
                "expert {e} group {g}: .scales byte must equal the source weight_scale byte VERBATIM (the fold is gone)"
            );
        }
    }

    let gs = &out[&format!("{base}.global_scale")];
    assert!(
        matches!(gs.dtype().unwrap(), DType::Float32),
        "global_scale must stay Float32 — bf16 rounds 8.6e-5 with ~0.4% error"
    );
    assert_eq!(gs.shape().unwrap().as_ref(), &[3]);
    let gs_vals: Vec<f32> = gs.to_float32().unwrap().to_vec();
    for (e, want) in S2.iter().enumerate() {
        assert_eq!(
            gs_vals[e].to_bits(),
            want.to_bits(),
            "global_scale[{e}] must be the source weight_scale_2 bit-for-bit"
        );
    }
    assert!(out.contains_key(&format!("{base}.weight")));

    // (iii) dequant(.weight, .scales) * global_scale[e] reproduces the
    // reference LUT[code] * decode_e4m3(ws) * s2.
    let packed = &out[&format!("{base}.weight")];
    let mode_c = std::ffi::CString::new("nvfp4").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            0, // float32
            mode_c.as_ptr(),
        )
    };
    assert!(!handle.is_null());
    let dequant = MxArray::from_handle(handle, "nvfp4_dequant").unwrap();
    assert_eq!(dequant.shape().unwrap().as_ref(), &[3, 2, 64]);
    let got: Vec<f32> = dequant.to_float32().unwrap().to_vec();

    let lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut codes: Vec<usize> = Vec::with_capacity(128);
    for b in W.iter() {
        codes.push((b & 0x0F) as usize);
        codes.push((b >> 4) as usize);
    }
    // 1e-6: the only arithmetic between reference and checkpoint is one f32
    // multiply of exactly-representable factors, so this must be exact.
    let mut max_rel = 0.0f64;
    for e in 0..3usize {
        for row in 0..2usize {
            for col in 0..64usize {
                let elem = row * 64 + col;
                let group = col / 16;
                let want = lut[codes[elem]] as f64
                    * decode_e4m3(WS[row * 4 + group]) as f64
                    * S2[e] as f64;
                // The runtime applies global_scale[e] on the OUTPUT.
                let g = got[e * 128 + elem] as f64 * gs_vals[e] as f64;
                if want == 0.0 {
                    assert_eq!(g, 0.0);
                    continue;
                }
                max_rel = max_rel.max((g - want).abs() / want.abs());
            }
        }
    }
    assert!(
        max_rel < 1e-6,
        "reconstruction vs the exact NVIDIA reference: max rel {max_rel:e} (the fold scored ~8e-2)"
    );
}

/// lm_head's ingest dequant must use the EXACT scale (raw weight_scale into
/// F32, then * weight_scale_2), not a folded E4M3 scale. The bf16 tolerance
/// below is what makes the folded path fail.
#[test]
fn nemotron_lm_head_dequant_uses_the_exact_global_scale() {
    use mlx_core::convert::recipe::decode_e4m3;
    use mlx_core::convert::recipe::dequant_nvfp4_to_bf16_exact;

    const S2: f32 = 8.646647e-5;
    const WS: [u8; 4] = [0x60, 0x70, 0x3E, 0x7E];
    const W: [u8; 32] = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE,
        0xF0, 0x02, 0x46, 0x8A, 0xCE, 0x13, 0x57, 0x9B, 0xDF, 0x24, 0x68, 0xAC, 0xE0, 0x35, 0x79,
        0xBD, 0xF1,
    ];
    // [N=2, K/2=16] -> K = 32, two groups of 16 per row.
    let weight = MxArray::from_uint8(&W, &[2, 16]).unwrap();
    let ws = MxArray::from_uint8(&WS, &[2, 2]).unwrap();

    let head = dequant_nvfp4_to_bf16_exact(&weight, &ws, S2).unwrap();
    assert!(matches!(head.dtype().unwrap(), DType::BFloat16));
    assert_eq!(head.shape().unwrap().as_ref(), &[2, 32]);
    let got: Vec<f32> = head.to_float32().unwrap().to_vec();

    let lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut codes: Vec<usize> = Vec::with_capacity(64);
    for b in W.iter() {
        codes.push((b & 0x0F) as usize);
        codes.push((b >> 4) as usize);
    }
    // bf16 keeps 8 significant bits -> 2^-8 worst-case relative rounding.
    let mut max_rel = 0.0f64;
    for row in 0..2usize {
        for col in 0..32usize {
            let elem = row * 32 + col;
            let want =
                lut[codes[elem]] as f64 * decode_e4m3(WS[row * 2 + col / 16]) as f64 * S2 as f64;
            let g = got[elem] as f64;
            if want == 0.0 {
                assert_eq!(g, 0.0);
                continue;
            }
            max_rel = max_rel.max((g - want).abs() / want.abs());
        }
    }
    assert!(
        max_rel < 0.004,
        "lm_head dequant max rel {max_rel:e} exceeds the bf16 budget (0.4%) — the folded scale scores 0.059..0.29"
    );
}

/// The FP8 -> affine-8/32 requant must stay within a budget tight enough to
/// reject the mxfp8 grid. Gaussian weights are load-bearing: a smooth ramp
/// passes a loose budget while saying nothing about real weights.
#[test]
fn nemotron_fp8_to_affine8_requant_error_within_tolerance() {
    use mlx_core::convert::recipe::fp8_to_affine8;

    // FIXED seed (splitmix64 + Box-Muller), not `random_normal`: unseeded,
    // the mxfp8 anchor's margin swings run to run and both budgets go flaky.
    const ROWS: i64 = 256;
    const COLS: i64 = 2688;
    let n = (ROWS * COLS) as usize;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let unit = |v: u64| -> f64 { ((v >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
    let mut values: Vec<f32> = Vec::with_capacity(n + 1);
    while values.len() < n {
        let r = (-2.0 * unit(next_u64()).ln()).sqrt();
        let theta = std::f64::consts::TAU * unit(next_u64());
        values.push((r * theta.cos() * 0.02) as f32);
        values.push((r * theta.sin() * 0.02) as f32);
    }
    values.truncate(n);
    let w = MxArray::from_float32(&values, &[ROWS, COLS]).unwrap();
    let amax = w
        .abs()
        .unwrap()
        .max(None, None)
        .unwrap()
        .item_at_float32(0)
        .unwrap();
    assert!(amax > 0.0, "fixture amax must be positive");
    // Encode the way NVIDIA did: ONE per-tensor scale s = amax/448.
    let s = amax / 448.0;
    let w_fp8 = w.div_scalar(s as f64).unwrap().to_fp8().unwrap();
    let scale = MxArray::from_float32(&[s], &[1]).unwrap();

    // Reference is the exact reconstruction from the checkpoint bytes: the
    // source E4M3 error is not ours to budget, only the requant is.
    let reference = w_fp8
        .from_fp8(DType::Float32)
        .unwrap()
        .mul_scalar(s as f64)
        .unwrap();
    let reference_v: Vec<f32> = reference.to_float32().unwrap().to_vec();
    let ref_amax = reference_v.iter().fold(0.0f32, |m, v| m.max(v.abs()));

    let (packed, scales, biases) = fp8_to_affine8(&w_fp8, &scale).unwrap();
    assert!(
        matches!(packed.dtype().unwrap(), DType::Uint32),
        "affine-8 weight is packed u32"
    );
    assert_eq!(packed.shape().unwrap().to_vec(), vec![ROWS, COLS / 4]);
    // BF16 sidecars, not F32: the requant casts to BF16 before mlx_quantize
    // so the affine qmm stays in the bf16 activation dtype.
    assert!(
        matches!(scales.dtype().unwrap(), DType::BFloat16),
        "affine-8 scales must be BF16, got {:?}",
        scales.dtype().unwrap()
    );
    assert_eq!(scales.shape().unwrap().to_vec(), vec![ROWS, COLS / 32]);
    assert!(
        matches!(biases.dtype().unwrap(), DType::BFloat16),
        "affine-8 biases must be BF16, got {:?}",
        biases.dtype().unwrap()
    );
    assert_eq!(biases.shape().unwrap().to_vec(), vec![ROWS, COLS / 32]);

    let rel_err = |restored: &[f32]| -> (f64, f64) {
        let mut se = 0.0f64;
        let mut ref_se = 0.0f64;
        let mut max_abs = 0.0f64;
        for (a, b) in reference_v.iter().zip(restored) {
            let d = (*a as f64) - (*b as f64);
            se += d * d;
            ref_se += (*a as f64) * (*a as f64);
            max_abs = max_abs.max(d.abs());
        }
        ((se / ref_se).sqrt(), max_abs / ref_amax as f64)
    };

    let affine_mode = std::ffi::CString::new("affine").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            packed.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            32,
            8,
            DType::Float32 as i32,
            affine_mode.as_ptr(),
        )
    };
    assert!(!handle.is_null(), "mlx_dequantize for affine-8 failed");
    let restored: Vec<f32> = MxArray::from_handle(handle, "affine8_dequant")
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    assert_eq!(restored.len(), reference_v.len());
    let (rel_rms, max_rel) = rel_err(&restored);
    println!("affine8 requant: rel_rms={rel_rms:.6} max|d|/amax={max_rel:.6}");
    assert!(
        rel_rms < 0.010,
        "affine-8 requant relative RMS {rel_rms} exceeds the measured budget (0.6366%)"
    );
    assert!(
        max_rel < 0.015,
        "affine-8 requant max|d|/amax {max_rel} exceeds the measured budget (0.8669%)"
    );

    // ANTI-VACUITY: `mlx_quantize`'s own mxfp8 on this exact fixture fails
    // the budget, so the assertions above discriminate rather than always
    // passing. Since upstream 02adf7b21 MLX rounds the E8M0 scale up, the
    // same rule as convert's own encoder, so nothing clips any more: the
    // remaining 2.96% rel RMS / 3.73% max is E4M3's own grid, still about
    // 3x the affine budget. Through pin 053e43fec MLX rounded to nearest,
    // clipped whole groups and missed by ~10x.
    let mxfp8_mode = std::ffi::CString::new("mxfp8").unwrap();
    let (mx_p, mx_s, mx_b) =
        quantize_with_optional_tiling(&reference, 32, 8, mxfp8_mode.as_c_str(), "mxfp8_anchor")
            .unwrap();
    assert!(mx_b.is_none(), "mxfp8 has no biases sidecar");
    let mx_handle = unsafe {
        mlx_sys::mlx_dequantize(
            mx_p.as_raw_ptr(),
            mx_s.as_raw_ptr(),
            std::ptr::null_mut(),
            32,
            8,
            DType::Float32 as i32,
            mxfp8_mode.as_ptr(),
        )
    };
    assert!(!mx_handle.is_null(), "mlx_dequantize for mxfp8 failed");
    let mx_restored: Vec<f32> = MxArray::from_handle(mx_handle, "mxfp8_dequant")
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let (mx_rel_rms, mx_max_rel) = rel_err(&mx_restored);
    println!("mxfp8 anchor: rel_rms={mx_rel_rms:.6} max|d|/amax={mx_max_rel:.6}");
    assert!(
        mx_rel_rms > 0.020,
        "mxfp8 must FAIL the affine RMS budget by at least 2x, got {mx_rel_rms}"
    );
    assert!(
        mx_max_rel > 0.030,
        "mxfp8 must FAIL the affine max|d|/amax budget by at least 2x, got {mx_max_rel}"
    );
}

/// The ingest's config quantization block: nvfp4 default plus per-layer
/// affine-8/32 input_amax overrides, in the shape quant_dispatch parses.
#[test]
fn nemotron_h_config_quant_block_emission_shape() {
    use mlx_core::convert::recipe::nemotron_h_quant_metadata;

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "backbone.layers.0.mixer.in_proj.input_scale".to_string(),
        MxArray::from_float32(&[0.25], &[1]).unwrap(),
    );
    weights.insert(
        "backbone.layers.0.mixer.out_proj.input_scale".to_string(),
        MxArray::from_float32(&[0.5], &[1]).unwrap(),
    );
    // A non-mamba tensor with a .input_scale-looking tail must not match.
    weights.insert(
        "backbone.layers.12.mixer.k_proj.k_scale".to_string(),
        MxArray::from_float32(&[0.125], &[1]).unwrap(),
    );
    let overrides = nemotron_h_quant_metadata(&weights).unwrap();
    assert_eq!(overrides.len(), 2, "only in_proj/out_proj input_scales");

    let quant_obj = build_quantization_object(
        4,
        Some(16),
        "nvfp4",
        &overrides,
        /* is_privacy_filter */ false,
        /* skip_mtp */ true,
    );
    let obj = quant_obj.as_object().unwrap();
    assert_eq!(obj["bits"], 4);
    assert_eq!(obj["group_size"], 16);
    assert_eq!(obj["mode"], "nvfp4");
    let in_proj = obj
        .get("language_model.model.backbone.layers.0.mixer.in_proj")
        .expect("normalized per-layer override present");
    assert_eq!(
        in_proj["mode"], "affine",
        "the mamba projections are affine-8/32 — mxfp8 clips ~50% of groups"
    );
    assert_eq!(in_proj["bits"], 8);
    assert_eq!(in_proj["group_size"], 32);
    let amax = in_proj["input_amax"].as_f64().unwrap();
    assert!(
        (amax - 448.0 * 0.25).abs() < 1e-6,
        "input_amax = 448 * input_scale"
    );
    let out_proj = obj
        .get("language_model.model.backbone.layers.0.mixer.out_proj")
        .expect("out_proj override present");
    assert!((out_proj["input_amax"].as_f64().unwrap() - 448.0 * 0.5).abs() < 1e-6);
    assert!(
        !obj.contains_key("language_model.model.backbone.layers.12.mixer.k_proj"),
        "k_scale is not an activation-fp8 site"
    );
}

/// A quantized `mtp.*` projection must be REFUSED (mtp is retained verbatim
/// with no dequant path), and its sidecar DROPPED, not copied through —
/// which is why the drop-key check runs BEFORE the `mtp.` short-circuit.
#[test]
fn nemotron_h_refuses_a_quantized_mtp_projection_and_drops_its_sidecar() {
    use mlx_core::convert::recipe::NemotronHRecipe;

    let config = serde_json::json!({
        "layers_block_type": ["mamba"],
        "n_routed_experts": 2,
    });
    let f32_arr = |n: usize, shape: &[i64]| MxArray::from_float32(&vec![0.5; n], shape).unwrap();

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "mtp.layers.0.mixer.q_proj.weight".to_string(),
        f32_arr(16, &[4, 4]),
    );
    weights.insert(
        "mtp.layers.0.mixer.q_proj.weight_scale".to_string(),
        f32_arr(1, &[1]),
    );
    let err = match NemotronHRecipe.sanitize(weights, &config, "bfloat16", false, false) {
        Ok(_) => panic!("a quantized MTP projection must be refused"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("mtp.layers.0.mixer.q_proj"),
        "{}",
        err.reason
    );
    assert!(err.reason.contains("verbatim"), "{}", err.reason);

    // An orphan mtp.* sidecar is DROPPED, not copied through as a weight.
    let mut weights: HashMap<String, MxArray> = HashMap::new();
    weights.insert(
        "mtp.layers.0.mixer.q_proj.weight".to_string(),
        f32_arr(16, &[4, 4]),
    );
    weights.insert(
        "mtp.layers.0.mixer.k_proj.weight_scale".to_string(),
        f32_arr(1, &[1]),
    );
    weights.insert(
        "mtp.layers.0.mixer.k_proj.input_scale".to_string(),
        f32_arr(1, &[1]),
    );
    let out = NemotronHRecipe
        .sanitize(weights, &config, "bfloat16", false, false)
        .expect("an orphan sidecar is dropped, not an error");
    assert!(out.contains_key("mtp.layers.0.mixer.q_proj.weight"));
    assert!(
        !out.keys().any(|k| k.ends_with(".weight_scale")),
        "mtp.* scale sidecars must be dropped: {:?}",
        out.keys().collect::<Vec<_>>()
    );
    assert!(!out.keys().any(|k| k.ends_with(".input_scale")));
}

/// End-to-end synthetic ingest across every classification arm.
#[test]
fn nemotron_h_ingest_classifies_and_stacks_synthetic_fixture() {
    use mlx_core::convert::recipe::ConversionRecipe;
    use mlx_core::convert::recipe::NemotronHRecipe;

    let mut weights: HashMap<String, MxArray> = HashMap::new();
    // NVFP4 expert groups (K = 16 -> U8 [4, 8] weight, U8 [4, 1] scales).
    for e in 0..2 {
        for proj in ["up_proj", "down_proj"] {
            let base = format!("backbone.layers.0.mixer.experts.{e}.{proj}");
            weights.insert(
                format!("{base}.weight"),
                MxArray::from_uint8(
                    &[
                        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78,
                        0x9A, 0xBC, 0xDE, 0xF0, 0x02, 0x46, 0x8A, 0xCE, 0x13, 0x57, 0x9B, 0xDF,
                        0x24, 0x68, 0xAC, 0xE0, 0x35, 0x79, 0xBD, 0xF1,
                    ],
                    &[4, 8],
                )
                .unwrap(),
            );
            weights.insert(
                format!("{base}.weight_scale"),
                MxArray::from_uint8(&[0x3E, 0x3F, 0x40, 0x41], &[4, 1]).unwrap(),
            );
            weights.insert(
                format!("{base}.weight_scale_2"),
                MxArray::from_float32(&[2.0], &[1]).unwrap(),
            );
        }
    }
    for proj in ["up_proj", "down_proj"] {
        let base = format!("backbone.layers.0.mixer.shared_experts.{proj}");
        weights.insert(
            format!("{base}.weight"),
            MxArray::from_uint8(
                &[
                    0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0x11, 0x33, 0x55, 0x77, 0x99,
                    0xBB, 0xDD, 0xFF, 0x20, 0x42, 0x64, 0x86, 0xA8, 0xCA, 0xEC, 0x0F, 0x21, 0x43,
                    0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0E,
                ],
                &[4, 8],
            )
            .unwrap(),
        );
        weights.insert(
            format!("{base}.weight_scale"),
            MxArray::from_uint8(&[0x42, 0x43, 0x44, 0x45], &[4, 1]).unwrap(),
        );
        weights.insert(
            format!("{base}.weight_scale_2"),
            MxArray::from_float32(&[3.0], &[1]).unwrap(),
        );
    }
    weights.insert(
        "lm_head.weight".to_string(),
        MxArray::from_uint8(
            &[
                0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC,
                0xDE, 0xF0, 0x02, 0x46, 0x8A, 0xCE, 0x13, 0x57, 0x9B, 0xDF, 0x24, 0x68, 0xAC, 0xE0,
                0x35, 0x79, 0xBD, 0xF1,
            ],
            &[4, 8],
        )
        .unwrap(),
    );
    weights.insert(
        "lm_head.weight_scale".to_string(),
        MxArray::from_uint8(&[0x3E, 0x3F, 0x40, 0x41], &[4, 1]).unwrap(),
    );
    weights.insert(
        "lm_head.weight_scale_2".to_string(),
        MxArray::from_float32(&[1.5], &[1]).unwrap(),
    );
    // mamba layer FP8 in_proj/out_proj (K = 64).
    for proj in ["in_proj", "out_proj"] {
        let base = format!("backbone.layers.1.mixer.{proj}");
        let f32v: Vec<f32> = (0..4 * 64).map(|i| ((i as f32) - 128.0) * 0.02).collect();
        let fp8 = MxArray::from_float32(&f32v, &[4, 64])
            .unwrap()
            .to_fp8()
            .unwrap();
        weights.insert(format!("{base}.weight"), fp8);
        weights.insert(
            format!("{base}.weight_scale"),
            MxArray::from_float32(&[0.5], &[1]).unwrap(),
        );
        weights.insert(
            format!("{base}.input_scale"),
            MxArray::from_float32(&[0.0625], &[1]).unwrap(),
        );
    }
    weights.insert(
        "backbone.layers.2.mixer.k_proj.k_scale".to_string(),
        MxArray::from_float32(&[0.1], &[1]).unwrap(),
    );
    weights.insert(
        "backbone.layers.2.mixer.v_proj.v_scale".to_string(),
        MxArray::from_float32(&[0.2], &[1]).unwrap(),
    );
    weights.insert(
        "backbone.embeddings.weight".to_string(),
        MxArray::from_float32(&[0.0; 16], &[4, 4]).unwrap(),
    );
    weights.insert(
        "backbone.layers.0.norm.weight".to_string(),
        MxArray::from_float32(&[1.0; 4], &[4]).unwrap(),
    );
    weights.insert(
        "backbone.layers.0.mixer.gate.weight".to_string(),
        MxArray::from_float32(&[0.5; 8], &[2, 4]).unwrap(),
    );
    weights.insert(
        "backbone.layers.0.mixer.gate.e_score_correction_bias".to_string(),
        MxArray::from_float32(&[0.25; 2], &[2]).unwrap(),
    );
    weights.insert(
        "backbone.layers.1.mixer.conv1d.weight".to_string(),
        MxArray::from_float32(&[1.0; 16], &[4, 1, 4]).unwrap(),
    );
    weights.insert(
        "backbone.layers.1.mixer.conv1d.bias".to_string(),
        MxArray::from_float32(&[0.0; 4], &[4]).unwrap(),
    );
    weights.insert(
        "backbone.layers.1.mixer.A_log".to_string(),
        MxArray::from_float32(&[0.1; 4], &[4]).unwrap(),
    );
    weights.insert(
        "backbone.norm_f.weight".to_string(),
        MxArray::from_float32(&[1.0; 4], &[4]).unwrap(),
    );
    weights.insert(
        "mtp.layers.0.mixer.q_proj.weight".to_string(),
        MxArray::from_float32(&[1.0; 16], &[4, 4]).unwrap(),
    );
    weights.insert(
        "mtp.layers.1.mixer.experts.0.up_proj.weight".to_string(),
        MxArray::from_float32(&[2.0; 16], &[4, 4]).unwrap(),
    );
    weights.insert(
        "mtp.layers.1.final_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.0; 4], &[4]).unwrap(),
    );

    let config = serde_json::json!({
        "layers_block_type": ["moe", "mamba"],
        "n_routed_experts": 2,
    });
    let out = NemotronHRecipe
        .sanitize(weights, &config, "bfloat16", false, false)
        .expect("ingest must succeed");

    let up_w = &out["backbone.layers.0.mixer.experts.up_proj.weight"];
    assert!(matches!(up_w.dtype().unwrap(), DType::Uint32));
    assert_eq!(up_w.shape().unwrap().as_ref(), &[2, 4, 2]);
    let up_s = &out["backbone.layers.0.mixer.experts.up_proj.scales"];
    assert!(matches!(up_s.dtype().unwrap(), DType::Uint8));
    assert_eq!(up_s.shape().unwrap().as_ref(), &[2, 4, 1]);
    let dn_w = &out["backbone.layers.0.mixer.experts.down_proj.weight"];
    assert_eq!(dn_w.shape().unwrap().as_ref(), &[2, 4, 2]);

    // [E] Float32 global scale: weight_scale_2 varies per expert.
    for proj in ["up_proj", "down_proj"] {
        let gs = &out[&format!("backbone.layers.0.mixer.experts.{proj}.global_scale")];
        assert!(matches!(gs.dtype().unwrap(), DType::Float32));
        assert_eq!(gs.shape().unwrap().as_ref(), &[2]);
        assert_eq!(gs.to_float32().unwrap().to_vec(), vec![2.0f32, 2.0]);
    }

    let sh_w = &out["backbone.layers.0.mixer.shared_experts.up_proj.weight"];
    assert!(matches!(sh_w.dtype().unwrap(), DType::Uint32));
    assert_eq!(sh_w.shape().unwrap().as_ref(), &[4, 2]);
    assert!(out.contains_key("backbone.layers.0.mixer.shared_experts.up_proj.scales"));
    let sh_gs = &out["backbone.layers.0.mixer.shared_experts.up_proj.global_scale"];
    assert!(matches!(sh_gs.dtype().unwrap(), DType::Float32));
    assert_eq!(sh_gs.shape().unwrap().as_ref(), &[1]);
    assert_eq!(sh_gs.to_float32().unwrap().to_vec(), vec![3.0f32]);

    let head = &out["lm_head.weight"];
    assert!(matches!(head.dtype().unwrap(), DType::BFloat16));
    assert_eq!(head.shape().unwrap().as_ref(), &[4, 16]);

    // Affine 8-bit group-32: FLOATING .scales AND mandatory .biases
    // (mxfp8 would emit u8 scales and no biases).
    let ip = &out["backbone.layers.1.mixer.in_proj.weight"];
    assert!(matches!(ip.dtype().unwrap(), DType::Uint32));
    assert_eq!(ip.shape().unwrap().as_ref(), &[4, 16]);
    for proj in ["in_proj", "out_proj"] {
        let s = &out[&format!("backbone.layers.1.mixer.{proj}.scales")];
        let b = &out[&format!("backbone.layers.1.mixer.{proj}.biases")];
        assert!(
            matches!(s.dtype().unwrap(), DType::BFloat16),
            "{proj}.scales must be BF16 (affine), got {:?}",
            s.dtype().unwrap()
        );
        assert!(
            matches!(b.dtype().unwrap(), DType::BFloat16),
            "{proj}.biases must be BF16 (affine), got {:?}",
            b.dtype().unwrap()
        );
        assert_eq!(b.shape().unwrap().to_vec(), s.shape().unwrap().to_vec());
    }
    assert!(out.contains_key("backbone.layers.1.mixer.out_proj.weight"));

    // Router retained VERBATIM at source F32: the Passthrough arm's BF16
    // cast would collapse e_score_correction_bias onto one value.
    assert!(matches!(
        out["backbone.layers.0.mixer.gate.weight"].dtype().unwrap(),
        DType::Float32
    ));
    assert!(matches!(
        out["backbone.layers.0.mixer.gate.e_score_correction_bias"]
            .dtype()
            .unwrap(),
        DType::Float32
    ));
    assert!(matches!(
        out["backbone.embeddings.weight"].dtype().unwrap(),
        DType::BFloat16
    ));
    assert!(matches!(
        out["backbone.layers.1.mixer.A_log"].dtype().unwrap(),
        DType::BFloat16
    ));
    assert!(matches!(
        out["backbone.layers.1.mixer.conv1d.weight"]
            .dtype()
            .unwrap(),
        DType::BFloat16
    ));

    assert!(out.contains_key("mtp.layers.0.mixer.q_proj.weight"));
    assert!(out.contains_key("mtp.layers.1.mixer.experts.0.up_proj.weight"));
    assert!(out.contains_key("mtp.layers.1.final_layernorm.weight"));

    assert!(!out.keys().any(|k| k.ends_with(".weight_scale")));
    assert!(!out.keys().any(|k| k.ends_with(".weight_scale_2")));

    // Key-set contract: every nvfp4 group emits .weight + .scales +
    // .global_scale — including shared_experts, which are silently and
    // hugely wrong without it — and nothing else emits one.
    for key in out.keys() {
        let Some(base) = key.strip_suffix(".scales") else {
            continue;
        };
        let is_nvfp4 = base.contains(".mixer.experts.") || base.contains(".mixer.shared_experts.");
        assert_eq!(
            out.contains_key(&format!("{base}.global_scale")),
            is_nvfp4,
            "{base}: .global_scale presence must track nvfp4-ness"
        );
    }
    assert!(
        !out.contains_key("lm_head.global_scale"),
        "lm_head is dequantized to bf16 at convert; its global scale is folded into the dequant"
    );
    assert!(!out.contains_key("backbone.layers.1.mixer.in_proj.global_scale"));
    assert!(!out.contains_key("backbone.layers.1.mixer.out_proj.global_scale"));
    assert!(!out.keys().any(|k| k.ends_with(".input_scale")));
    assert!(!out.keys().any(|k| k.ends_with(".k_scale")));
    assert!(!out.keys().any(|k| k.ends_with(".v_scale")));
    // No indexed per-expert keys remain in the body; the fused pairs replace
    // them. mtp.* experts legitimately keep their indices.
    assert!(!out.keys().any(|k| {
        k.starts_with("backbone.layers.") && {
            let Some(rest) = k.split_once(".mixer.experts.") else {
                return false;
            };
            rest.1
                .split('.')
                .next()
                .is_some_and(|i| !i.is_empty() && i.chars().all(|c| c.is_ascii_digit()))
        }
    }));
}

/// An FP8 group's affine-8/32 config override is derived from `.input_scale`.
/// Without the sidecar the payload is affine but the declared mode stays
/// nvfp4, so the checkpoint converts cleanly and then fails to load.
#[test]
fn nemotron_h_fp8_group_without_input_scale_is_rejected_at_ingest() {
    use mlx_core::convert::recipe::ConversionRecipe;
    use mlx_core::convert::recipe::NemotronHRecipe;

    fn fixture(with_input_scale: bool) -> HashMap<String, MxArray> {
        let mut weights: HashMap<String, MxArray> = HashMap::new();
        let base = "backbone.layers.0.mixer.in_proj";
        let f32v: Vec<f32> = (0..4 * 64).map(|i| ((i as f32) - 128.0) * 0.02).collect();
        weights.insert(
            format!("{base}.weight"),
            MxArray::from_float32(&f32v, &[4, 64])
                .unwrap()
                .to_fp8()
                .unwrap(),
        );
        weights.insert(
            format!("{base}.weight_scale"),
            MxArray::from_float32(&[0.5], &[1]).unwrap(),
        );
        if with_input_scale {
            weights.insert(
                format!("{base}.input_scale"),
                MxArray::from_float32(&[0.0625], &[1]).unwrap(),
            );
        }
        weights
    }

    let config = serde_json::json!({
        "layers_block_type": ["mamba"],
        "n_routed_experts": 2,
    });

    // ANTI-VACUITY: the same fixture WITH the sidecar must ingest cleanly,
    // or the rejection below could be any unrelated fixture gap.
    NemotronHRecipe
        .sanitize(fixture(true), &config, "bfloat16", false, false)
        .expect("the fixture must ingest when .input_scale is present");

    let err = match NemotronHRecipe.sanitize(fixture(false), &config, "bfloat16", false, false) {
        Ok(_) => panic!("an FP8 group without .input_scale must be rejected"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("input_scale"),
        "the error must name the missing sidecar, got: {}",
        err.reason
    );
    assert!(
        err.reason.contains("backbone.layers.0.mixer.in_proj"),
        "the error must name the offending group, got: {}",
        err.reason
    );
}

/// The ingest guard rejects every quantize-time flag, keyed on either the
/// CLI model_type or the source config.
#[test]
fn nemotron_h_ingest_options_guard() {
    assert!(
        validate_nemotron_h_ingest_options(
            Some("nemotron_h"),
            None,
            true,
            None,
            false,
            None,
            "off"
        )
        .is_err(),
        "--quantize must be rejected"
    );
    assert!(
        validate_nemotron_h_ingest_options(
            Some("nemotron_h"),
            None,
            false,
            Some("unsloth"),
            false,
            None,
            "off"
        )
        .is_err(),
        "--q-recipe must be rejected"
    );
    assert!(
        validate_nemotron_h_ingest_options(
            Some("nemotron_h"),
            None,
            false,
            None,
            true,
            None,
            "off"
        )
        .is_err(),
        "--q-mxfp must be rejected"
    );
    assert!(
        validate_nemotron_h_ingest_options(
            Some("nemotron_h"),
            None,
            false,
            None,
            false,
            Some("/tmp/imatrix.gguf"),
            "off"
        )
        .is_err(),
        "--imatrix-path must be rejected"
    );
    assert!(
        validate_nemotron_h_ingest_options(
            Some("nemotron_h"),
            None,
            false,
            None,
            false,
            None,
            "all"
        )
        .is_err(),
        "--q-mtp must be rejected"
    );
    validate_nemotron_h_ingest_options(Some("nemotron_h"), None, false, None, false, None, "off")
        .expect("clean convert accepted");
    let cfg = serde_json::json!({ "model_type": "nemotron_h" });
    assert!(
        validate_nemotron_h_ingest_options(None, Some(&cfg), true, None, false, None, "off")
            .is_err()
    );
    // The driver detects the family via this same predicate, so the guard
    // must agree or the generic quantize block runs after the sanitizer.
    let arch_only = serde_json::json!({ "architectures": ["NemotronHForCausalLM"] });
    assert!(
        validate_nemotron_h_ingest_options(None, Some(&arch_only), true, None, false, None, "off")
            .is_err(),
        "architecture-only Nemotron config must reject --quantize"
    );
    validate_nemotron_h_ingest_options(None, Some(&arch_only), false, None, false, None, "off")
        .expect("architecture-only Nemotron accepted without quant flags");
    validate_nemotron_h_ingest_options(Some("qwen3_5"), None, true, None, false, None, "off")
        .expect("other families unaffected");
}

/// The family predicate mirrors the native parser's authoritative-
/// architecture policy: the architecture alone is enough, and it wins over
/// a conflicting model_type.
#[test]
fn nemotron_h_config_predicate_matches_parser_policy() {
    let by_type = serde_json::json!({ "model_type": "nemotron_h" });
    assert!(is_nemotron_h_config(&by_type));

    let by_arch_only = serde_json::json!({ "architectures": ["NemotronHForCausalLM"] });
    assert!(
        is_nemotron_h_config(&by_arch_only),
        "architecture-only config must resolve to the family"
    );

    let wrong_type_with_arch = serde_json::json!({
        "model_type": "llama",
        "architectures": ["NemotronHForCausalLM"]
    });
    assert!(
        is_nemotron_h_config(&wrong_type_with_arch),
        "the architecture is authoritative over a wrong model_type"
    );

    let bare_string_arch = serde_json::json!({
        "architectures": "NemotronHForCausalLM"
    });
    assert!(
        is_nemotron_h_config(&bare_string_arch),
        "the registry-blessed bare-string architectures form must resolve to the family"
    );

    let wrong_type_no_arch = serde_json::json!({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"]
    });
    assert!(!is_nemotron_h_config(&wrong_type_no_arch));

    let empty = serde_json::json!({});
    assert!(!is_nemotron_h_config(&empty));
}

/// Dtype-cast ownership must key on the EFFECTIVE model type, so a
/// config-detected nemotron_h still keeps the generic cast off its source
/// F32 scale sidecars.
#[test]
fn nemotron_dtype_cast_ownership_uses_effective_model_type() {
    assert!(
        dtype_cast_owned_by_sanitizer(Some("nemotron_h")),
        "the ingest sanitizer must own the cast"
    );
    assert!(
        !dtype_cast_owned_by_sanitizer(None),
        "no effective family means the generic cast runs"
    );
    assert!(
        dtype_cast_owned_by_sanitizer(Some("qwen3")),
        "qwen3 recipe owns its dtype cast"
    );
    assert!(
        !dtype_cast_owned_by_sanitizer(Some("gemma4")),
        "gemma4 relies on the generic dtype cast"
    );
    // The registry gate pins owns_dtype_cast per family; this pins WHICH
    // model type the driver feeds it.
}

/// The authoritative architecture wins over an explicit but conflicting
/// model type; non-Nemotron callers keep their supplied type.
#[test]
fn effective_recipe_model_type_canonicalizes_authoritative_nemotron() {
    let nemotron_cfg = serde_json::json!({
        "model_type": "qwen3_5",
        "architectures": ["NemotronHForCausalLM"]
    });
    assert_eq!(
        effective_recipe_model_type(Some("qwen3_5"), &nemotron_cfg).as_deref(),
        Some("nemotron_h"),
        "-m qwen3_5 on a Nemotron config must dispatch the Nemotron ingest"
    );
    assert_eq!(
        effective_recipe_model_type(None, &nemotron_cfg).as_deref(),
        Some("nemotron_h"),
        "omitted -m with a Nemotron config must dispatch the ingest"
    );
    let other_cfg = serde_json::json!({ "model_type": "qwen3_5" });
    assert_eq!(
        effective_recipe_model_type(Some("qwen3_5"), &other_cfg).as_deref(),
        Some("qwen3_5"),
        "non-Nemotron callers keep their supplied type"
    );
    assert_eq!(
        effective_recipe_model_type(None, &other_cfg),
        None,
        "no family detected and no supplied type stays None"
    );
}

#[tokio::test]
async fn prism_hadamard_marker_rejects_standard_conversion() {
    if !mlx_core::test_support::in_own_process(
        "convert::tests::prism_hadamard_marker_rejects_standard_conversion",
    ) {
        return;
    }
    for (label, config) in [
        (
            "root marker",
            serde_json::json!({
                "model_type": "qwen3_5",
                "prism_hadamard": {
                    "version": 1,
                    "block_size": 1024,
                    "transform": "normalized-sylvester-walsh-hadamard",
                    "axis": "input-last-dimension",
                    "sign_mode": "explicit",
                    "weight_names": ["layers.0.mlp.gate_proj.weight"],
                    "inverse_weight_names": ["embedding.weight"],
                    "sign_widths": [1024],
                    "sign_values": [1],
                    "gdn_v_grouped": true
                }
            }),
        ),
        (
            "nested marker",
            serde_json::json!({
                "model_type": "qwen3_5",
                "text_config": { "prism_hadamard": {} }
            }),
        ),
        (
            "pack alias",
            serde_json::json!({ "model_type": "prism_hadamard_qwen35" }),
        ),
    ] {
        let base = std::env::temp_dir().join(format!(
            "prism_hadamard_convert_guard_{}_{}_{}",
            label.replace(' ', "_"),
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let input = base.join("in");
        let output = base.join("out");
        std::fs::create_dir_all(&input).expect("create synthetic input dir");
        std::fs::write(
            input.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .expect("write config.json");
        let err = convert_model(ConversionOptions {
            input_dir: input.to_string_lossy().to_string(),
            output_dir: output.to_string_lossy().to_string(),
            dtype: None,
            verbose: Some(false),
            model_type: None,
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await
        .err()
        .unwrap_or_else(|| panic!("{label}: a prism_hadamard checkpoint must be rejected"));
        assert!(
            err.reason.contains("prism_hadamard"),
            "{label}: the error must name the rotation contract: {}",
            err.reason
        );
        assert!(
            !output.join("model.safetensors").exists(),
            "{label}: no output may be written for a rotation contract"
        );
        std::fs::remove_dir_all(&base).ok();
    }
}

#[tokio::test]
async fn clairic_sidecar_xor_and_clef_mutual_exclusion() {
    let base = std::env::temp_dir().join(format!(
        "clairic_convert_guard_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));

    let run = |name: &str, files: &[&str]| {
        let input = base.join(format!("{name}_in"));
        let output = base.join(format!("{name}_out"));
        std::fs::create_dir_all(&input).unwrap();
        for f in files {
            std::fs::write(input.join(f), b"{}").unwrap();
        }
        async move {
            convert_model(ConversionOptions {
                input_dir: input.to_string_lossy().to_string(),
                output_dir: output.to_string_lossy().to_string(),
                dtype: None,
                verbose: Some(false),
                model_type: None,
                quantize: Some(false),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: None,
                quant_recipe: None,
                imatrix_path: None,
                quant_mxfp: None,
                quant_mtp: None,
            })
            .await
        }
    };

    let err_cfg_only = run("cfg_only", &["clair_head_config.json"])
        .await
        .err()
        .expect("config-only clairic checkpoint must fail");
    assert!(
        err_cfg_only.reason.contains(
            "Incomplete Clairic checkpoint: both clair_head_config.json and clair_head.safetensors are required"
        ),
        "unexpected error: {}",
        err_cfg_only.reason
    );

    let err_weights_only = run("weights_only", &["clair_head.safetensors"])
        .await
        .err()
        .expect("weights-only clairic checkpoint must fail");
    assert!(
        err_weights_only.reason.contains(
            "Incomplete Clairic checkpoint: both clair_head_config.json and clair_head.safetensors are required"
        ),
        "unexpected error: {}",
        err_weights_only.reason
    );

    let err_both = run(
        "both_heads",
        &[
            "joint_head_config.json",
            "joint_head.safetensors",
            "clair_head_config.json",
            "clair_head.safetensors",
        ],
    )
    .await
    .err()
    .expect("checkpoint with both CLEF and Clairic heads must fail");
    assert!(
        err_both.reason.contains("Ambiguous checkpoint"),
        "unexpected error: {}",
        err_both.reason
    );

    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn qwen35_clairic_preserves_fp32_rmsnorm_weights() {
    let cfg = serde_json::json!({
        "model_type": "qwen3_5",
        "text_config": { "num_hidden_layers": 1 }
    });
    let raw_norm_vals = vec![0.123_456_7_f32, 2.007_812_5, -0.333_333_34, 1.500_001];
    let build = || {
        let mut w = HashMap::new();
        w.insert(
            "model.language_model.layers.0.input_layernorm.weight".to_string(),
            MxArray::from_float32(&raw_norm_vals, &[4])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
        w.insert(
            "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
            MxArray::zeros(&[4, 4], Some(DType::Float32)).unwrap(),
        );
        w
    };

    // Standard Qwen3.5 keeps bfloat16 when target_dtype is bfloat16.
    let standard = recipe::Qwen35Recipe { is_moe: false }
        .sanitize_with_options(build(), &cfg, "bfloat16", false, false, false)
        .unwrap();
    let std_norm = &standard["language_model.model.layers.0.input_layernorm.weight"];
    assert_eq!(std_norm.dtype().unwrap(), DType::BFloat16);

    // Clairic mode computes exact fp32 (v.astype(f32) + 1.0) and preserves Float32 dtype,
    // while non-norm weights still cast to bfloat16.
    let clairic = recipe::Qwen35Recipe { is_moe: false }
        .sanitize_with_options(build(), &cfg, "bfloat16", false, false, true)
        .unwrap();
    let cl_norm = &clairic["language_model.model.layers.0.input_layernorm.weight"];
    assert_eq!(cl_norm.dtype().unwrap(), DType::Float32);
    let expected: Vec<f32> = MxArray::from_float32(&raw_norm_vals, &[4])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .add_scalar(1.0)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let actual: Vec<f32> = cl_norm.to_float32().unwrap().to_vec();
    assert_eq!(actual, expected);
    assert_eq!(
        clairic["language_model.model.layers.0.self_attn.q_proj.weight"]
            .dtype()
            .unwrap(),
        DType::BFloat16
    );
}

#[tokio::test]
async fn clairic_stale_head_sidecars_removed_on_reused_output_dir() {
    let base = std::env::temp_dir().join(format!(
        "clairic_stale_sidecar_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let input = base.join("in");
    let output = base.join("out");
    std::fs::create_dir_all(&input).unwrap();
    std::fs::create_dir_all(&output).unwrap();

    // Plain Qwen3.5 checkpoint (no Clairic or CLEF head sidecars).
    let config = serde_json::json!({
        "model_type": "qwen3_5",
        "num_hidden_layers": 1,
        "tie_word_embeddings": false,
    });
    std::fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut src: HashMap<String, MxArray> = HashMap::new();
    src.insert(
        "model.layers.0.input_layernorm.weight".to_string(),
        MxArray::from_float32(&[1.0f32; 4], &[4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
    );
    mlx_core::utils::safetensors::save_safetensors(input.join("model.safetensors"), &mut src, None)
        .unwrap();

    // Pre-populate output_dir with stale Clairic and CLEF head sidecars.
    let stale_files = [
        "clair_head_config.json",
        "clair_head.safetensors",
        "joint_head_config.json",
        "joint_head.safetensors",
    ];
    for f in stale_files {
        std::fs::write(output.join(f), b"stale").unwrap();
        assert!(output.join(f).exists());
    }

    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("convert_model should succeed");

    for f in stale_files {
        assert!(
            !output.join(f).exists(),
            "stale sidecar {f} must be removed when absent from input_dir"
        );
    }

    std::fs::remove_dir_all(&base).ok();
}

// ============================================================================
// Fish Audio conversion recipes: fish_qwen3_omni, fish_atd, fish_omni
// ============================================================================

fn fish_det_tensor(shape: &[i64], seed: u64, scale: f32) -> MxArray {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
        data.push((u * 2.0 - 1.0) * scale);
    }
    MxArray::from_float32(&data, shape).expect("fish_det_tensor")
}

fn fish_build_synthetic_audio_encoder_weights(
    ds: i64,
    d_model: i64,
    ffn: i64,
    num_mel_bins: i64,
    out_dim: i64,
    encoder_layers: usize,
    prefix: &str,
) -> HashMap<String, MxArray> {
    let mut w = HashMap::new();
    let conv_out_bins = (((num_mel_bins + 1) / 2 + 1) / 2 + 1) / 2;
    let conv_in = ds * conv_out_bins;
    let proj_hidden = d_model;

    // PyTorch OIHW layout `[out_ch, in_ch, 3, 3]` for conv2d1/2/3.
    w.insert(
        format!("{prefix}conv2d1.weight"),
        fish_det_tensor(&[ds, 1, 3, 3], 101, 0.1),
    );
    w.insert(
        format!("{prefix}conv2d1.bias"),
        fish_det_tensor(&[ds], 102, 0.05),
    );
    w.insert(
        format!("{prefix}conv2d2.weight"),
        fish_det_tensor(&[ds, ds, 3, 3], 201, 0.1),
    );
    w.insert(
        format!("{prefix}conv2d2.bias"),
        fish_det_tensor(&[ds], 202, 0.05),
    );
    w.insert(
        format!("{prefix}conv2d3.weight"),
        fish_det_tensor(&[ds, ds, 3, 3], 301, 0.1),
    );
    w.insert(
        format!("{prefix}conv2d3.bias"),
        fish_det_tensor(&[ds], 302, 0.05),
    );
    w.insert(
        format!("{prefix}conv_out.weight"),
        fish_det_tensor(&[d_model, conv_in], 401, 0.08),
    );

    for layer in 0..encoder_layers {
        let lp = format!("{prefix}layers.{layer}.");
        let base = 1000 + (layer as u64) * 100;
        w.insert(
            format!("{lp}self_attn_layer_norm.weight"),
            MxArray::ones(&[d_model], Some(DType::Float32)).unwrap(),
        );
        w.insert(
            format!("{lp}self_attn_layer_norm.bias"),
            MxArray::zeros(&[d_model], Some(DType::Float32)).unwrap(),
        );
        for (idx, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            let s = base + 10 + (idx as u64) * 4;
            w.insert(
                format!("{lp}self_attn.{proj}.weight"),
                fish_det_tensor(&[d_model, d_model], s, 0.08),
            );
            w.insert(
                format!("{lp}self_attn.{proj}.bias"),
                fish_det_tensor(&[d_model], s + 1, 0.02),
            );
        }
        w.insert(
            format!("{lp}final_layer_norm.weight"),
            MxArray::ones(&[d_model], Some(DType::Float32)).unwrap(),
        );
        w.insert(
            format!("{lp}final_layer_norm.bias"),
            MxArray::zeros(&[d_model], Some(DType::Float32)).unwrap(),
        );
        w.insert(
            format!("{lp}fc1.weight"),
            fish_det_tensor(&[ffn, d_model], base + 50, 0.08),
        );
        w.insert(
            format!("{lp}fc1.bias"),
            fish_det_tensor(&[ffn], base + 51, 0.02),
        );
        w.insert(
            format!("{lp}fc2.weight"),
            fish_det_tensor(&[d_model, ffn], base + 60, 0.08),
        );
        w.insert(
            format!("{lp}fc2.bias"),
            fish_det_tensor(&[d_model], base + 61, 0.02),
        );
    }

    w.insert(
        format!("{prefix}ln_post.weight"),
        MxArray::ones(&[d_model], Some(DType::Float32)).unwrap(),
    );
    w.insert(
        format!("{prefix}ln_post.bias"),
        MxArray::zeros(&[d_model], Some(DType::Float32)).unwrap(),
    );
    w.insert(
        format!("{prefix}proj1.weight"),
        fish_det_tensor(&[proj_hidden, d_model], 9010, 0.08),
    );
    w.insert(
        format!("{prefix}proj1.bias"),
        fish_det_tensor(&[proj_hidden], 9011, 0.02),
    );
    w.insert(
        format!("{prefix}proj2.weight"),
        fish_det_tensor(&[out_dim, proj_hidden], 9020, 0.08),
    );
    w.insert(
        format!("{prefix}proj2.bias"),
        fish_det_tensor(&[out_dim], 9021, 0.02),
    );
    w
}

fn fish_tiny_dac_config(
    num_codebooks: usize,
    semantic_codebook_size: usize,
) -> mlx_core::models::fish_s2_pro::codec::FishDacConfig {
    mlx_core::models::fish_s2_pro::codec::FishDacConfig {
        sample_rate: 44100,
        encoder_dim: 4,
        encoder_rates: vec![2],
        encoder_transformer_layers: vec![0],
        encoder_transformer_window: 4,
        latent_dim: 8,
        decoder_dim: 8,
        decoder_rates: vec![2],
        n_residual_codebooks: num_codebooks.saturating_sub(1),
        semantic_codebook_size,
        residual_codebook_size: 8,
        codebook_dim: 4,
        downsample_factor: vec![2],
        pre_post_n_layer: 1,
        pre_post_n_head: 2,
        pre_post_head_dim: 4,
        pre_post_intermediate: 16,
        pre_post_window: 4,
        transformer_rope_base: 10_000.0,
        transformer_norm_eps: 1e-5,
    }
}

fn fish_build_synthetic_dac_weights(
    cfg: &mlx_core::models::fish_s2_pro::codec::FishDacConfig,
) -> HashMap<String, MxArray> {
    let mut map = HashMap::new();
    let mut seed = 100u64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    let add_wn_conv1d = |map: &mut HashMap<String, MxArray>,
                         next_seed: &mut dyn FnMut() -> u64,
                         prefix: &str,
                         out_c: i64,
                         in_c: i64,
                         k: i64,
                         wrapped: bool| {
        let g = fish_det_tensor(&[out_c, 1, 1], next_seed(), 0.08)
            .abs()
            .unwrap()
            .add_scalar(0.05)
            .unwrap();
        let v = fish_det_tensor(&[out_c, in_c, k], next_seed(), 0.25);
        let b = fish_det_tensor(&[out_c], next_seed(), 0.02);
        if wrapped {
            map.insert(
                format!("{prefix}.conv.parametrizations.weight.original0"),
                g,
            );
            map.insert(
                format!("{prefix}.conv.parametrizations.weight.original1"),
                v,
            );
            map.insert(format!("{prefix}.conv.bias"), b);
        } else {
            map.insert(format!("{prefix}.weight_g"), g);
            map.insert(format!("{prefix}.weight_v"), v);
            map.insert(format!("{prefix}.bias"), b);
        }
    };

    let add_wn_transconv1d = |map: &mut HashMap<String, MxArray>,
                              next_seed: &mut dyn FnMut() -> u64,
                              prefix: &str,
                              in_c: i64,
                              out_c: i64,
                              k: i64| {
        let g = fish_det_tensor(&[in_c, 1, 1], next_seed(), 0.08)
            .abs()
            .unwrap()
            .add_scalar(0.05)
            .unwrap();
        let v = fish_det_tensor(&[in_c, out_c, k], next_seed(), 0.25);
        let b = fish_det_tensor(&[out_c], next_seed(), 0.02);
        map.insert(
            format!("{prefix}.conv.parametrizations.weight.original0"),
            g,
        );
        map.insert(
            format!("{prefix}.conv.parametrizations.weight.original1"),
            v,
        );
        map.insert(format!("{prefix}.conv.bias"), b);
    };

    let add_snake = |map: &mut HashMap<String, MxArray>,
                     next_seed: &mut dyn FnMut() -> u64,
                     prefix: &str,
                     dim: i64| {
        let alpha = fish_det_tensor(&[1, dim, 1], next_seed(), 0.3)
            .abs()
            .unwrap()
            .add_scalar(0.5)
            .unwrap();
        map.insert(format!("{prefix}.alpha"), alpha);
    };

    let add_convnext = |map: &mut HashMap<String, MxArray>,
                        next_seed: &mut dyn FnMut() -> u64,
                        prefix: &str,
                        dim: i64| {
        map.insert(
            format!("{prefix}.dwconv.conv.weight"),
            fish_det_tensor(&[dim, 1, 7], next_seed(), 0.2),
        );
        map.insert(
            format!("{prefix}.dwconv.conv.bias"),
            fish_det_tensor(&[dim], next_seed(), 0.05),
        );
        map.insert(
            format!("{prefix}.norm.weight"),
            MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            format!("{prefix}.norm.bias"),
            MxArray::zeros(&[dim], Some(DType::Float32)).unwrap(),
        );
        map.insert(
            format!("{prefix}.pwconv1.weight"),
            fish_det_tensor(&[dim * 4, dim], next_seed(), 0.15),
        );
        map.insert(
            format!("{prefix}.pwconv1.bias"),
            fish_det_tensor(&[dim * 4], next_seed(), 0.05),
        );
        map.insert(
            format!("{prefix}.pwconv2.weight"),
            fish_det_tensor(&[dim, dim * 4], next_seed(), 0.15),
        );
        map.insert(
            format!("{prefix}.pwconv2.bias"),
            fish_det_tensor(&[dim], next_seed(), 0.05),
        );
        map.insert(
            format!("{prefix}.gamma"),
            fish_det_tensor(&[dim], next_seed(), 0.1),
        );
    };

    let add_transformer = |map: &mut HashMap<String, MxArray>,
                           next_seed: &mut dyn FnMut() -> u64,
                           prefix: &str,
                           n_layer: usize,
                           dim: i64,
                           n_head: usize,
                           head_dim: i64,
                           inter: i64| {
        let q_size = (n_head as i64) * head_dim;
        for l in 0..n_layer {
            let lp = format!("{prefix}.layers.{l}");
            map.insert(
                format!("{lp}.attention.wqkv.weight"),
                fish_det_tensor(&[3 * q_size, dim], next_seed(), 0.15),
            );
            map.insert(
                format!("{lp}.attention.wo.weight"),
                fish_det_tensor(&[dim, q_size], next_seed(), 0.15),
            );
            map.insert(
                format!("{lp}.feed_forward.w1.weight"),
                fish_det_tensor(&[inter, dim], next_seed(), 0.15),
            );
            map.insert(
                format!("{lp}.feed_forward.w2.weight"),
                fish_det_tensor(&[dim, inter], next_seed(), 0.15),
            );
            map.insert(
                format!("{lp}.feed_forward.w3.weight"),
                fish_det_tensor(&[inter, dim], next_seed(), 0.15),
            );
            map.insert(
                format!("{lp}.attention_norm.weight"),
                MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
            );
            map.insert(
                format!("{lp}.ffn_norm.weight"),
                MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
            );
            map.insert(
                format!("{lp}.attention_layer_scale.gamma"),
                fish_det_tensor(&[dim], next_seed(), 0.1),
            );
            map.insert(
                format!("{lp}.ffn_layer_scale.gamma"),
                fish_det_tensor(&[dim], next_seed(), 0.1),
            );
        }
        map.insert(
            format!("{prefix}.norm.weight"),
            MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
        );
    };

    // Encoder
    add_wn_conv1d(
        &mut map,
        &mut next_seed,
        "encoder.block.0",
        cfg.encoder_dim,
        1,
        7,
        true,
    );
    let mut d = cfg.encoder_dim;
    for (idx, (&stride, &nt)) in cfg
        .encoder_rates
        .iter()
        .zip(cfg.encoder_transformer_layers.iter())
        .enumerate()
    {
        let in_d = d;
        d *= 2;
        let bp = format!("encoder.block.{}", idx + 1);
        for r in 0..3 {
            let rp = format!("{bp}.block.{r}");
            add_snake(&mut map, &mut next_seed, &format!("{rp}.block.0"), in_d);
            add_wn_conv1d(
                &mut map,
                &mut next_seed,
                &format!("{rp}.block.1"),
                in_d,
                in_d,
                7,
                true,
            );
            add_snake(&mut map, &mut next_seed, &format!("{rp}.block.2"), in_d);
            add_wn_conv1d(
                &mut map,
                &mut next_seed,
                &format!("{rp}.block.3"),
                in_d,
                in_d,
                1,
                true,
            );
        }
        add_snake(&mut map, &mut next_seed, &format!("{bp}.block.3"), in_d);
        add_wn_conv1d(
            &mut map,
            &mut next_seed,
            &format!("{bp}.block.4"),
            d,
            in_d,
            2 * stride,
            true,
        );
        if nt > 0 {
            let hd = if d >= 64 && d % 64 == 0 {
                64
            } else {
                (d / 2).max(2)
            };
            add_transformer(
                &mut map,
                &mut next_seed,
                &format!("{bp}.block.5"),
                nt,
                d,
                (d / hd) as usize,
                hd,
                d * 3,
            );
        }
    }
    let enc_s_idx = cfg.encoder_rates.len() + 1;
    let enc_c_idx = cfg.encoder_rates.len() + 2;
    add_snake(
        &mut map,
        &mut next_seed,
        &format!("encoder.block.{enc_s_idx}"),
        d,
    );
    add_wn_conv1d(
        &mut map,
        &mut next_seed,
        &format!("encoder.block.{enc_c_idx}"),
        cfg.latent_dim,
        d,
        3,
        true,
    );

    // Quantizer
    add_wn_conv1d(
        &mut map,
        &mut next_seed,
        "quantizer.semantic_quantizer.quantizers.0.in_proj",
        cfg.codebook_dim,
        cfg.latent_dim,
        1,
        false,
    );
    add_wn_conv1d(
        &mut map,
        &mut next_seed,
        "quantizer.semantic_quantizer.quantizers.0.out_proj",
        cfg.latent_dim,
        cfg.codebook_dim,
        1,
        false,
    );
    map.insert(
        "quantizer.semantic_quantizer.quantizers.0.codebook.weight".to_string(),
        fish_det_tensor(
            &[cfg.semantic_codebook_size as i64, cfg.codebook_dim],
            next_seed(),
            0.5,
        ),
    );
    for i in 0..cfg.n_residual_codebooks {
        let qp = format!("quantizer.quantizer.quantizers.{i}");
        add_wn_conv1d(
            &mut map,
            &mut next_seed,
            &format!("{qp}.in_proj"),
            cfg.codebook_dim,
            cfg.latent_dim,
            1,
            false,
        );
        add_wn_conv1d(
            &mut map,
            &mut next_seed,
            &format!("{qp}.out_proj"),
            cfg.latent_dim,
            cfg.codebook_dim,
            1,
            false,
        );
        map.insert(
            format!("{qp}.codebook.weight"),
            fish_det_tensor(
                &[cfg.residual_codebook_size as i64, cfg.codebook_dim],
                next_seed(),
                0.5,
            ),
        );
    }
    for (idx, &f) in cfg.downsample_factor.iter().enumerate() {
        map.insert(
            format!("quantizer.downsample.{idx}.0.conv.weight"),
            fish_det_tensor(&[cfg.latent_dim, cfg.latent_dim, f], next_seed(), 0.15),
        );
        map.insert(
            format!("quantizer.downsample.{idx}.0.conv.bias"),
            fish_det_tensor(&[cfg.latent_dim], next_seed(), 0.05),
        );
        add_convnext(
            &mut map,
            &mut next_seed,
            &format!("quantizer.downsample.{idx}.1"),
            cfg.latent_dim,
        );
    }
    for (idx, &f) in cfg.downsample_factor.iter().rev().enumerate() {
        map.insert(
            format!("quantizer.upsample.{idx}.0.conv.weight"),
            fish_det_tensor(&[cfg.latent_dim, cfg.latent_dim, f], next_seed(), 0.15),
        );
        map.insert(
            format!("quantizer.upsample.{idx}.0.conv.bias"),
            fish_det_tensor(&[cfg.latent_dim], next_seed(), 0.05),
        );
        add_convnext(
            &mut map,
            &mut next_seed,
            &format!("quantizer.upsample.{idx}.1"),
            cfg.latent_dim,
        );
    }
    add_transformer(
        &mut map,
        &mut next_seed,
        "quantizer.pre_module",
        cfg.pre_post_n_layer,
        cfg.latent_dim,
        cfg.pre_post_n_head,
        cfg.pre_post_head_dim,
        cfg.pre_post_intermediate,
    );
    add_transformer(
        &mut map,
        &mut next_seed,
        "quantizer.post_module",
        cfg.pre_post_n_layer,
        cfg.latent_dim,
        cfg.pre_post_n_head,
        cfg.pre_post_head_dim,
        cfg.pre_post_intermediate,
    );

    // Decoder
    add_wn_conv1d(
        &mut map,
        &mut next_seed,
        "decoder.model.0",
        cfg.decoder_dim,
        cfg.latent_dim,
        7,
        true,
    );
    let mut dec_in = cfg.decoder_dim;
    for (idx, &stride) in cfg.decoder_rates.iter().enumerate() {
        let dec_out = dec_in / 2;
        let dp = format!("decoder.model.{}", idx + 1);
        add_snake(&mut map, &mut next_seed, &format!("{dp}.block.0"), dec_in);
        add_wn_transconv1d(
            &mut map,
            &mut next_seed,
            &format!("{dp}.block.1"),
            dec_in,
            dec_out,
            2 * stride,
        );
        for r in 0..3 {
            let rp = format!("{dp}.block.{}", r + 2);
            add_snake(&mut map, &mut next_seed, &format!("{rp}.block.0"), dec_out);
            add_wn_conv1d(
                &mut map,
                &mut next_seed,
                &format!("{rp}.block.1"),
                dec_out,
                dec_out,
                7,
                true,
            );
            add_snake(&mut map, &mut next_seed, &format!("{rp}.block.2"), dec_out);
            add_wn_conv1d(
                &mut map,
                &mut next_seed,
                &format!("{rp}.block.3"),
                dec_out,
                dec_out,
                1,
                true,
            );
        }
        dec_in = dec_out;
    }
    let dec_s_idx = cfg.decoder_rates.len() + 1;
    let dec_c_idx = cfg.decoder_rates.len() + 2;
    add_snake(
        &mut map,
        &mut next_seed,
        &format!("decoder.model.{dec_s_idx}"),
        dec_in,
    );
    add_wn_conv1d(
        &mut map,
        &mut next_seed,
        &format!("decoder.model.{dec_c_idx}"),
        1,
        dec_in,
        7,
        true,
    );

    map
}

fn fish_write_dac_pth(
    path: &Path,
    weights: &HashMap<String, MxArray>,
    generator_prefix: bool,
    bf16_key: Option<&str>,
    add_filtered_missing_keys: bool,
) {
    use std::io::Write;

    let mut pkl: Vec<u8> = vec![0x80, 2];
    let push_global = |buf: &mut Vec<u8>, m: &str, n: &str| {
        buf.push(b'c');
        buf.extend_from_slice(m.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(n.as_bytes());
        buf.push(b'\n');
    };
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.push(b'X');
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_int = |buf: &mut Vec<u8>, v: i64| {
        if (0..=255).contains(&v) {
            buf.push(b'K');
            buf.push(v as u8);
        } else if (0..=65535).contains(&v) {
            buf.push(b'M');
            buf.extend_from_slice(&(v as u16).to_le_bytes());
        } else {
            buf.push(b'J');
            buf.extend_from_slice(&(v as i32).to_le_bytes());
        }
    };
    let push_tensor = |buf: &mut Vec<u8>,
                       storage_cls: &str,
                       key: &str,
                       numel: i64,
                       shape: &[i64],
                       stride: &[i64]| {
        push_global(buf, "torch._utils", "_rebuild_tensor_v2");
        buf.push(b'(');
        buf.push(b'(');
        push_str(buf, "storage");
        push_global(buf, "torch", storage_cls);
        push_str(buf, key);
        push_str(buf, "cpu");
        push_int(buf, numel);
        buf.push(b't');
        buf.push(b'Q'); // BINPERSID
        push_int(buf, 0);
        buf.push(b'(');
        for &d in shape {
            push_int(buf, d);
        }
        buf.push(b't');
        buf.push(b'(');
        for &s in stride {
            push_int(buf, s);
        }
        buf.push(b't');
        buf.push(0x89); // NEWFALSE
        push_global(buf, "collections", "OrderedDict");
        buf.push(b')');
        buf.push(b'R');
        buf.push(b't');
        buf.push(b'R');
    };

    push_global(&mut pkl, "collections", "OrderedDict");
    pkl.push(b')');
    pkl.push(b'R');
    pkl.push(b'(');

    let mut keys: Vec<&String> = weights.keys().collect();
    keys.sort();
    let mut storage_entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(keys.len());

    for (idx, raw_key) in keys.into_iter().enumerate() {
        let arr = &weights[raw_key];
        let shape: Vec<i64> = arr.shape().unwrap().to_vec();
        let mut stride = vec![1i64; shape.len()];
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            stride[axis] = stride[axis + 1] * shape[axis + 1];
        }
        let f32_vals = arr
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let numel = f32_vals.len() as i64;
        let storage_key = idx.to_string();
        let full_key = if generator_prefix {
            format!("generator.{raw_key}")
        } else {
            raw_key.clone()
        };
        push_str(&mut pkl, &full_key);
        if bf16_key == Some(raw_key.as_str()) {
            let bytes: Vec<u8> = f32_vals
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            push_tensor(
                &mut pkl,
                "BFloat16Storage",
                &storage_key,
                numel,
                &shape,
                &stride,
            );
            storage_entries.push((format!("codec/data/{storage_key}"), bytes));
        } else {
            let bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            push_tensor(
                &mut pkl,
                "FloatStorage",
                &storage_key,
                numel,
                &shape,
                &stride,
            );
            storage_entries.push((format!("codec/data/{storage_key}"), bytes));
        }
    }

    if add_filtered_missing_keys {
        let prefix = if generator_prefix { "generator." } else { "" };
        push_str(
            &mut pkl,
            &format!("{prefix}quantizer.pre_module.causal_mask"),
        );
        push_tensor(&mut pkl, "BoolStorage", "99999", 4, &[2, 2], &[2, 1]);
        push_str(&mut pkl, &format!("{prefix}quantizer.pre_module.freqs_cis"));
        push_tensor(&mut pkl, "BFloat16Storage", "99998", 4, &[2, 2], &[2, 1]);
    }

    pkl.push(b'u');
    pkl.push(b'.');

    let zip_file = fs::File::create(path).unwrap();
    let mut zw = zip::ZipWriter::new(zip_file);
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zw.start_file("codec/data.pkl", opts).unwrap();
    zw.write_all(&pkl).unwrap();
    for (name, bytes) in &storage_entries {
        zw.start_file(name, opts).unwrap();
        zw.write_all(bytes).unwrap();
    }
    zw.finish().unwrap();
}

#[tokio::test]
async fn fish_s2_pro_recipe_sanitizes_quantizes_copies_codec_and_loads() {
    use mlx_core::models::fish_s2_pro::{
        codec::{FishDacCodec, FishDacConfig},
        config::FishS2ProConfig,
        model::DualARTransformer,
        weights::{CodecWeights, LmWeights},
    };

    let base = std::env::temp_dir().join(format!("fish_s2_pro_convert_{}", uuid::Uuid::new_v4()));
    let input = base.join("in");
    let output_q = base.join("out_q4");
    fs::create_dir_all(&input).unwrap();

    let dim = 64i64;
    let intermediate = 128i64;
    let n_head = 4i64;
    let n_local_heads = 2i64;
    let head_dim = 16i64;
    let slow_qkv = (n_head + 2 * n_local_heads) * head_dim;
    let slow_o_in = n_head * head_dim;
    let vocab_size = 64i64;
    let fast_vocab = 16i64;
    let num_codebooks = 4i64;

    let dac_cfg = fish_tiny_dac_config(num_codebooks as usize, fast_vocab as usize);

    let config_json = serde_json::json!({
        "model_type": "fish_qwen3_omni",
        "pad_token_id": 0,
        "eos_token_id": 2,
        "audio_pad_token_id": 3,
        "semantic_start_token_id": 32,
        "semantic_end_token_id": 47,
        "sample_rate": 44100,
        "codec_config": serde_json::to_value(&dac_cfg).unwrap(),
        "text_config": {
            "vocab_size": vocab_size,
            "n_layer": 1,
            "n_head": n_head,
            "dim": dim,
            "intermediate_size": intermediate,
            "n_local_heads": n_local_heads,
            "head_dim": head_dim,
            "rope_base": 1_000_000.0,
            "norm_eps": 1e-6,
            "max_seq_len": 128,
            "tie_word_embeddings": true,
            "attention_qkv_bias": false,
            "attention_o_bias": false,
            "attention_qk_norm": true
        },
        "audio_decoder_config": {
            "vocab_size": fast_vocab,
            "n_layer": 1,
            "n_head": n_head,
            "dim": dim,
            "intermediate_size": intermediate,
            "n_local_heads": n_local_heads,
            "head_dim": head_dim,
            "rope_base": 1_000_000.0,
            "norm_eps": 1e-6,
            "max_seq_len": 8,
            "text_dim": dim,
            "num_codebooks": num_codebooks,
            "attention_qkv_bias": false,
            "attention_o_bias": false,
            "attention_qk_norm": false
        }
    });
    fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();

    // Build HF-keyed DualAR weights (`text_model.model.*` + `audio_decoder.*`),
    // including a tied `output.weight` that sanitize must drop.
    let mut hf_weights = HashMap::new();
    hf_weights.insert(
        "text_model.model.embeddings.weight".to_string(),
        fish_det_tensor(&[vocab_size, dim], 1, 0.2),
    );
    hf_weights.insert(
        "text_model.model.output.weight".to_string(),
        fish_det_tensor(&[vocab_size, dim], 2, 0.2),
    );
    hf_weights.insert(
        "audio_decoder.codebook_embeddings.weight".to_string(),
        fish_det_tensor(&[fast_vocab * num_codebooks, dim], 3, 0.2),
    );
    hf_weights.insert(
        "text_model.model.layers.0.attention.wqkv.weight".to_string(),
        fish_det_tensor(&[slow_qkv, dim], 4, 0.15),
    );
    hf_weights.insert(
        "text_model.model.layers.0.attention.wo.weight".to_string(),
        fish_det_tensor(&[dim, slow_o_in], 5, 0.15),
    );
    hf_weights.insert(
        "text_model.model.layers.0.attention.q_norm.weight".to_string(),
        MxArray::ones(&[head_dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "text_model.model.layers.0.attention.k_norm.weight".to_string(),
        MxArray::ones(&[head_dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "text_model.model.layers.0.attention_norm.weight".to_string(),
        MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "text_model.model.layers.0.feed_forward.w1.weight".to_string(),
        fish_det_tensor(&[intermediate, dim], 6, 0.15),
    );
    hf_weights.insert(
        "text_model.model.layers.0.feed_forward.w2.weight".to_string(),
        fish_det_tensor(&[dim, intermediate], 7, 0.15),
    );
    hf_weights.insert(
        "text_model.model.layers.0.feed_forward.w3.weight".to_string(),
        fish_det_tensor(&[intermediate, dim], 8, 0.15),
    );
    hf_weights.insert(
        "text_model.model.layers.0.ffn_norm.weight".to_string(),
        MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "text_model.model.norm.weight".to_string(),
        MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
    );
    // Fast-AR weights
    hf_weights.insert(
        "audio_decoder.embeddings.weight".to_string(),
        fish_det_tensor(&[fast_vocab, dim], 9, 0.2),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.attention.wqkv.weight".to_string(),
        fish_det_tensor(&[slow_qkv, dim], 10, 0.15),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.attention.wo.weight".to_string(),
        fish_det_tensor(&[dim, slow_o_in], 11, 0.15),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.attention_norm.weight".to_string(),
        MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.feed_forward.w1.weight".to_string(),
        fish_det_tensor(&[intermediate, dim], 12, 0.15),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.feed_forward.w2.weight".to_string(),
        fish_det_tensor(&[dim, intermediate], 13, 0.15),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.feed_forward.w3.weight".to_string(),
        fish_det_tensor(&[intermediate, dim], 14, 0.15),
    );
    hf_weights.insert(
        "audio_decoder.layers.0.ffn_norm.weight".to_string(),
        MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "audio_decoder.norm.weight".to_string(),
        MxArray::ones(&[dim], Some(DType::Float32)).unwrap(),
    );
    hf_weights.insert(
        "audio_decoder.output.weight".to_string(),
        fish_det_tensor(&[fast_vocab, dim], 15, 0.15),
    );

    // 1. Direct sanitize + idempotency + keep_dense check
    let sanitized_once = recipe::FishS2ProRecipe
        .sanitize(hf_weights.clone(), &config_json, "bfloat16", true, false)
        .expect("FishS2Pro sanitize pass 1");
    assert!(!sanitized_once.contains_key("model.output.weight"));
    assert!(sanitized_once.contains_key("model.embeddings.weight"));
    assert!(sanitized_once.contains_key("model.codebook_embeddings.weight"));
    assert!(sanitized_once.contains_key("model.layers.0.attention.wqkv.weight"));
    assert!(sanitized_once.contains_key("model.fast_layers.0.attention.wqkv.weight"));
    assert!(sanitized_once.contains_key("model.fast_output.weight"));

    let sanitized_twice = recipe::FishS2ProRecipe
        .sanitize(
            sanitized_once.clone(),
            &config_json,
            "bfloat16",
            true,
            false,
        )
        .expect("FishS2Pro sanitize pass 2 must be idempotent");
    let keys_once: HashSet<_> = sanitized_once.keys().collect();
    let keys_twice: HashSet<_> = sanitized_twice.keys().collect();
    assert_eq!(keys_once, keys_twice);

    assert!(!recipe::FishS2ProRecipe.keep_dense("model.fast_layers.0.attention.wqkv.weight"));
    assert!(recipe::FishS2ProRecipe.keep_dense("model.fast_embeddings.weight"));
    assert!(recipe::FishS2ProRecipe.keep_dense("model.fast_output.weight"));
    assert!(recipe::FishS2ProRecipe.keep_dense("model.fast_project_in.weight"));
    assert!(recipe::FishS2ProRecipe.keep_dense("model.codebook_embeddings.weight"));
    assert!(recipe::FishS2ProRecipe.keep_dense("model.embeddings.weight"));
    assert!(recipe::FishS2ProRecipe.keep_dense("model.output.weight"));
    assert!(!recipe::FishS2ProRecipe.keep_dense("model.layers.0.attention.wqkv.weight"));

    // Save HF weights + complete valid synthetic codec.safetensors for end-to-end convert_model
    let mut disk_weights = hf_weights;
    mlx_core::utils::safetensors::save_safetensors(
        input.join("model.safetensors"),
        &mut disk_weights,
        None,
    )
    .unwrap();
    let dac_weights = fish_build_synthetic_dac_weights(&dac_cfg);
    let mut codec_tensors = dac_weights.clone();
    mlx_core::utils::safetensors::save_safetensors(
        input.join("codec.safetensors"),
        &mut codec_tensors,
        None,
    )
    .unwrap();

    // 2. Guard rejects unsupported quant modes / recipes
    for (mode, recipe_opt) in [
        (Some("nvfp4"), None),
        (Some("sym8"), None),
        (Some("affine"), Some("qwen3_5")),
    ] {
        let err = convert_model(ConversionOptions {
            input_dir: input.to_string_lossy().to_string(),
            output_dir: base.join("out_bad").to_string_lossy().to_string(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: Some("fish_qwen3_omni".to_string()),
            quantize: Some(true),
            quant_bits: Some(4),
            quant_group_size: Some(32),
            quant_mode: mode.map(str::to_string),
            quant_recipe: recipe_opt.map(str::to_string),
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await
        .err()
        .expect("unsupported Fish S2-Pro quant config must fail");
        assert!(
            err.reason.contains("Fish S2-Pro") || err.reason.contains("sym8"),
            "unexpected error for mode={mode:?} recipe={recipe_opt:?}: {}",
            err.reason
        );
    }

    // 3. End-to-end 4-bit affine convert_model (auto-detected via model_type: None)
    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output_q.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(true),
        quant_bits: Some(4),
        quant_group_size: Some(32),
        quant_mode: Some("affine".to_string()),
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("Fish S2-Pro 4-bit convert_model should succeed");

    assert!(output_q.join("codec.safetensors").is_file());
    // Same-dir sidecar copy must be a safe no-op
    let from_pth = convert_fish_s2_pro_codec_sidecar(&output_q, &output_q, false).unwrap();
    assert!(!from_pth);
    let loaded_codec = CodecWeights::load(&output_q, false).expect("CodecWeights::load");
    assert!(
        loaded_codec
            .tensors
            .contains_key("decoder.model.0.weight_g")
    );
    let loaded_dac_cfg = FishDacConfig::load_from_dir(&output_q).expect("FishDacConfig::load");
    let _loaded_dac =
        FishDacCodec::load(&loaded_codec, loaded_dac_cfg).expect("FishDacCodec::load(output_q)");

    let out_cfg = FishS2ProConfig::load(&output_q).expect("FishS2ProConfig::load");
    let loaded_lm =
        LmWeights::load(&output_q, out_cfg.quantization.as_ref()).expect("LmWeights::load");
    assert!(
        loaded_lm
            .tensors
            .contains_key("layers.0.attention.wqkv.scales"),
        "Slow-AR layer linear should be quantized"
    );
    assert!(
        loaded_lm
            .tensors
            .contains_key("fast_layers.0.attention.wqkv.scales"),
        "Fast-AR transformer layers should be quantized"
    );
    assert!(
        loaded_lm
            .tensors
            .contains_key("fast_layers.0.feed_forward.w1.scales"),
        "Fast-AR feed-forward layers should be quantized"
    );
    assert!(
        !loaded_lm.tensors.contains_key("fast_embeddings.scales"),
        "fast_embeddings must remain dense"
    );
    assert!(
        !loaded_lm.tensors.contains_key("fast_output.scales"),
        "fast_output must remain dense"
    );
    assert!(
        !loaded_lm.tensors.contains_key("fast_project_in.scales"),
        "fast_project_in must remain dense"
    );
    assert!(
        !loaded_lm.tensors.contains_key("embeddings.scales"),
        "Slow-AR embeddings must remain dense"
    );
    assert!(
        !loaded_lm.tensors.contains_key("codebook_embeddings.scales"),
        "codebook_embeddings must remain dense"
    );

    let mut model = DualARTransformer::load(&loaded_lm, out_cfg).expect("DualARTransformer::load");
    model
        .prepare_allowed_lm_head(2)
        .expect("prepare_allowed_lm_head");
    let seq = MxArray::from_int32(
        &[
            5, 35, 40, // row 0
            0, 3, 8, // cb 0
            0, 2, 5, // cb 1
            0, 1, 9, // cb 2
            0, 0, 11, // cb 3
        ],
        &[1, 5, 3],
    )
    .unwrap();
    let mut cache = model.make_slow_cache().unwrap();
    let (logits, hidden) = model.forward_slow_allowed(&seq, &mut cache, 2).unwrap();
    assert_eq!(logits.shape().unwrap().as_ref(), &[1, 17]);
    assert_eq!(hidden.shape().unwrap().as_ref(), &[1, 1, dim]);
    assert!(
        logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // 4. Test PyTorch `codec.pth` -> normalized F32 `codec.safetensors` conversion
    //    (verifies `generator.` stripping, `.conv.parametrizations.weight.original0/1`
    //    -> `weight_g`/`weight_v` pre-folding, `.conv.bias` -> `.bias`, `.causal_mask`/
    //    `.freqs_cis` skipping before storage read, BF16->F32 upcast, conv1d MLX
    //    pre-transpose + `mlx_node_tts_format = 1`, and full runtime `FishDacCodec::load` parity).
    {
        let pth_in = base.join("in_pth");
        let pth_out = base.join("out_pth");
        fs::create_dir_all(&pth_in).unwrap();
        let mut stale_cfg = config_json.clone();
        stale_cfg["mlx_node_tts_format"] = serde_json::json!(1);
        fs::write(
            pth_in.join("config.json"),
            serde_json::to_string_pretty(&stale_cfg).unwrap(),
        )
        .unwrap();
        fs::copy(
            input.join("model.safetensors"),
            pth_in.join("model.safetensors"),
        )
        .unwrap();

        let bf16_target = "decoder.model.0.conv.parametrizations.weight.original0";
        let expected_g: Vec<f32> = dac_weights[bf16_target]
            .to_float32_vec()
            .unwrap()
            .into_iter()
            .map(|v| half::bf16::from_f32(v).to_f32())
            .collect();
        fish_write_dac_pth(
            &pth_in.join("codec.pth"),
            &dac_weights,
            true,
            Some(bf16_target),
            true,
        );

        convert_model(ConversionOptions {
            input_dir: pth_in.to_string_lossy().to_string(),
            output_dir: pth_out.to_string_lossy().to_string(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: Some("fish_qwen3_omni".to_string()),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await
        .expect("Fish S2-Pro convert_model with codec.pth should succeed");

        assert!(pth_out.join("codec.safetensors").is_file());
        let saved_cfg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(pth_out.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(
            saved_cfg.get("mlx_node_tts_format"),
            Some(&serde_json::json!(1)),
            "codec converted from codec.pth must stamp mlx_node_tts_format = 1 for pre-transposed MLX conv layout"
        );
        let codec_loaded = CodecWeights::load(&pth_out, true)
            .expect("CodecWeights::load(pth_out, mlx_layout=true)");
        let expected_folded_pairs = dac_weights
            .keys()
            .filter(|k| k.ends_with(".original0") || k.ends_with(".weight_g"))
            .count();
        assert!(
            expected_folded_pairs > 0,
            "synthetic DAC fixture must contain weight-norm conv pairs"
        );
        assert_eq!(
            codec_loaded.tensors.len(),
            dac_weights.len() - expected_folded_pairs,
            "each weight_g/weight_v pair must pre-fold into a single .weight tensor"
        );
        assert!(
            !codec_loaded
                .tensors
                .keys()
                .any(|k| k.ends_with(".weight_g") || k.ends_with(".weight_v")),
            "codec.safetensors converted from codec.pth must have no unfolded weight_g/weight_v left"
        );
        assert_eq!(
            codec_loaded.tensors["decoder.model.0.weight"]
                .dtype()
                .unwrap(),
            DType::Float32
        );
        assert_eq!(
            codec_loaded.tensors["decoder.model.0.bias"]
                .dtype()
                .unwrap(),
            DType::Float32
        );
        let g_shape = dac_weights[bf16_target].shape().unwrap();
        let expected_g_arr = MxArray::from_float32(&expected_g, g_shape.as_ref()).unwrap();
        let orig_v = &dac_weights["decoder.model.0.conv.parametrizations.weight.original1"];
        let eps = MxArray::scalar_float(1e-12).unwrap();
        let expected_norm = orig_v
            .square()
            .unwrap()
            .sum(Some(&[1, 2]), Some(true))
            .unwrap()
            .sqrt()
            .unwrap()
            .maximum(&eps)
            .unwrap();
        // Regular Conv1d is pre-transposed [0, 2, 1]: [out, in, k] -> [out, k, in].
        let expected_folded_mlx = expected_g_arr
            .mul(orig_v)
            .unwrap()
            .div(&expected_norm)
            .unwrap()
            .transpose(Some(&[0, 2, 1]))
            .unwrap();
        assert_eq!(
            codec_loaded.tensors["decoder.model.0.weight"]
                .shape()
                .unwrap()
                .as_ref(),
            expected_folded_mlx.shape().unwrap().as_ref()
        );
        let expected_folded = expected_folded_mlx.to_float32_vec().unwrap();
        let actual_folded = codec_loaded.tensors["decoder.model.0.weight"]
            .to_float32_vec()
            .unwrap();
        assert_eq!(actual_folded.len(), expected_folded.len());
        for (i, (got, want)) in actual_folded.iter().zip(expected_folded.iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6,
                "pre-folded/transposed decoder.model.0.weight mismatch at {i}: got={got}, want={want}"
            );
        }
        // Transposed Conv1d (`quantizer.upsample.0.0.weight` and `decoder.model.1.block.1.weight`)
        // must be pre-transposed with `[1, 2, 0]` (`[in, out, k] -> [out, k, in]`).
        let expected_up0 = dac_weights["quantizer.upsample.0.0.conv.weight"]
            .transpose(Some(&[1, 2, 0]))
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let actual_up0 = codec_loaded.tensors["quantizer.upsample.0.0.weight"]
            .to_float32_vec()
            .unwrap();
        assert_eq!(actual_up0.len(), expected_up0.len());
        for (i, (got, want)) in actual_up0.iter().zip(expected_up0.iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6,
                "pre-transposed quantizer.upsample.0.0.weight mismatch at {i}: got={got}, want={want}"
            );
        }

        let pth_dac_cfg =
            FishDacConfig::load_from_dir(&pth_out).expect("FishDacConfig::load(pth_out)");
        let pth_dac = FishDacCodec::load(&codec_loaded, pth_dac_cfg.clone())
            .expect("FishDacCodec::load(pth_out, mlx_layout=true)");
        // Verify full runtime decode parity against PyTorch layout weights (with matching BF16 g).
        let mut pt_ref_map = dac_weights.clone();
        pt_ref_map.insert(bf16_target.to_string(), expected_g_arr);
        let pt_ref_weights = CodecWeights::from_raw(pt_ref_map, false).unwrap();
        let pt_ref_dac = FishDacCodec::load(&pt_ref_weights, pth_dac_cfg.clone()).unwrap();
        let test_codes = MxArray::from_int32(
            &[
                1, 2, 3, 4, // cb 0
                0, 1, 2, 3, // cb 1
                2, 3, 0, 1, // cb 2
                1, 0, 3, 2, // cb 3
            ],
            &[1, 4, 4],
        )
        .unwrap();
        let audio_mlx = pth_dac
            .decode(&test_codes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let audio_pt = pt_ref_dac
            .decode(&test_codes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(audio_mlx.len(), audio_pt.len());
        let max_audio_diff = audio_mlx
            .iter()
            .zip(audio_pt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_audio_diff < 1e-4,
            "pre-transposed mlx_node_tts_format=1 DAC decode diverged from PyTorch layout by {max_audio_diff}"
        );
    }

    fs::remove_dir_all(&base).ok();
}

fn write_minimal_fish_s2_pro_input(input: &Path) {
    fs::create_dir_all(input).unwrap();
    let config_json = serde_json::json!({
        "model_type": "fish_qwen3_omni",
        "pad_token_id": 0,
        "eos_token_id": 2,
        "audio_pad_token_id": 3,
        "semantic_start_token_id": 32,
        "semantic_end_token_id": 47,
        "sample_rate": 44100,
        "text_config": {
            "vocab_size": 16,
            "n_layer": 1,
            "n_head": 2,
            "dim": 16,
            "intermediate_size": 32,
            "n_local_heads": 1,
            "head_dim": 8,
            "tie_word_embeddings": true
        },
        "audio_decoder_config": {
            "vocab_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "dim": 16,
            "intermediate_size": 32,
            "n_local_heads": 1,
            "head_dim": 8,
            "text_dim": 16,
            "num_codebooks": 2
        }
    });
    fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();
    let mut weights = HashMap::from([(
        "text_model.model.embeddings.weight".to_string(),
        MxArray::ones(&[16, 16], Some(DType::Float32)).unwrap(),
    )]);
    mlx_core::utils::safetensors::save_safetensors(
        input.join("model.safetensors"),
        &mut weights,
        None,
    )
    .unwrap();
}

#[tokio::test]
async fn fish_s2_pro_convert_rejects_missing_codec_without_touching_existing_output() {
    let base = std::env::temp_dir().join(format!(
        "fish_s2_pro_missing_codec_{}",
        uuid::Uuid::new_v4()
    ));
    let input = base.join("in");
    let output = base.join("out_existing");
    let output_new = base.join("out_nonexistent");

    write_minimal_fish_s2_pro_input(&input);
    fs::create_dir_all(&output).unwrap();

    let sentinel_model = b"sentinel-backbone-weights-must-remain-untouched";
    let sentinel_config = b"{\"sentinel\":\"keep-old-config\"}\n";
    fs::write(output.join("model.safetensors"), sentinel_model).unwrap();
    fs::write(output.join("config.json"), sentinel_config).unwrap();

    let err = convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .err()
    .expect("fish_qwen3_omni conversion without codec must fail");

    assert!(
        err.reason.contains("codec.safetensors") && err.reason.contains("codec.pth"),
        "expected missing codec error, got: {}",
        err.reason
    );
    assert_eq!(
        fs::read(output.join("model.safetensors")).unwrap(),
        sentinel_model,
        "existing model.safetensors must remain byte-identical on missing codec"
    );
    assert_eq!(
        fs::read(output.join("config.json")).unwrap(),
        sentinel_config,
        "existing config.json must remain byte-identical on missing codec"
    );
    assert!(!output.join("model.safetensors.index.json").exists());
    assert!(!output.join("codec.safetensors").exists());

    // Direct sidecar helper must also fail instead of silently returning Ok(false).
    assert!(convert_fish_s2_pro_codec_sidecar(&input, &output, false).is_err());

    // A non-existent destination must not even be created when codec preflight fails.
    assert!(
        convert_model(ConversionOptions {
            input_dir: input.to_string_lossy().to_string(),
            output_dir: output_new.to_string_lossy().to_string(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: Some("fish_qwen3_omni".to_string()),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await
        .is_err()
    );
    assert!(!output_new.exists());

    fs::remove_dir_all(&base).ok();
}

#[tokio::test]
async fn fish_s2_pro_convert_rejects_corrupt_codec_without_touching_existing_output() {
    let base = std::env::temp_dir().join(format!(
        "fish_s2_pro_corrupt_codec_{}",
        uuid::Uuid::new_v4()
    ));

    let sentinel_model = b"sentinel-backbone-weights-corrupt-codec-check";
    let sentinel_config = b"{\"sentinel\":\"preserve-before-codec-validation\"}\n";

    // Build a truncated SafeTensors archive (valid header claiming 16 bytes, only 4 bytes payload).
    let truncated_header =
        br#"{"decoder.model.0.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    let mut truncated_st = Vec::new();
    truncated_st.extend_from_slice(&(truncated_header.len() as u64).to_le_bytes());
    truncated_st.extend_from_slice(truncated_header);
    truncated_st.extend_from_slice(&[0u8; 4]);

    let cases: [(&str, Option<&[u8]>, Option<&[u8]>); 4] = [
        ("corrupt_pth", None, Some(b"not-a-valid-pytorch-zip")),
        ("corrupt_st", Some(b"not-a-valid-safetensors"), None),
        ("truncated_st", Some(truncated_st.as_slice()), None),
        // Empty codec.safetensors must NOT fall through to codec.pth.
        ("empty_st_no_fallthrough", Some(b""), Some(b"dummy-pth")),
    ];

    for (label, st_bytes, pth_bytes) in cases {
        let case_dir = base.join(label);
        let input = case_dir.join("in");
        let output = case_dir.join("out_existing");
        write_minimal_fish_s2_pro_input(&input);
        fs::create_dir_all(&output).unwrap();

        if let Some(bytes) = st_bytes {
            fs::write(input.join("codec.safetensors"), bytes).unwrap();
        }
        if let Some(bytes) = pth_bytes {
            fs::write(input.join("codec.pth"), bytes).unwrap();
        }

        fs::write(output.join("model.safetensors"), sentinel_model).unwrap();
        fs::write(output.join("config.json"), sentinel_config).unwrap();

        let err = convert_model(ConversionOptions {
            input_dir: input.to_string_lossy().to_string(),
            output_dir: output.to_string_lossy().to_string(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: Some("fish_qwen3_omni".to_string()),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await
        .err()
        .unwrap_or_else(|| panic!("case '{label}' must fail conversion"));

        if label == "empty_st_no_fallthrough" {
            assert!(
                err.reason.contains("empty"),
                "empty codec.safetensors must fail directly instead of falling through to codec.pth, got: {}",
                err.reason
            );
        }

        assert_eq!(
            fs::read(output.join("model.safetensors")).unwrap(),
            sentinel_model,
            "case '{label}': existing model.safetensors must remain byte-identical"
        );
        assert_eq!(
            fs::read(output.join("config.json")).unwrap(),
            sentinel_config,
            "case '{label}': existing config.json must remain byte-identical"
        );
        assert!(
            !output.join("model.safetensors.index.json").exists(),
            "case '{label}': index must not be written"
        );
        assert!(
            !output.join("codec.safetensors").exists(),
            "case '{label}': codec.safetensors must not be written"
        );
    }

    fs::remove_dir_all(&base).ok();
}

#[tokio::test]
async fn fish_s2_pro_convert_rejects_incomplete_or_mismatched_codec_without_touching_existing_output()
 {
    let base = std::env::temp_dir().join(format!(
        "fish_s2_pro_incomplete_codec_{}",
        uuid::Uuid::new_v4()
    ));
    let sentinel_model = b"sentinel-backbone-weights-incomplete-codec-check";
    let sentinel_config = b"{\"sentinel\":\"preserve-before-dac-validation\"}\n";
    let tiny_dac_cfg = fish_tiny_dac_config(2, 8);
    let valid_dac_weights = fish_build_synthetic_dac_weights(&tiny_dac_cfg);

    for case in [
        "partial_st_single_tensor_default_schema",
        "partial_pth_single_layer",
        "missing_codebook_tensor_st",
        "wrong_shape_codebook_st",
        "wrong_mlx_layout_flag_st",
    ] {
        let case_dir = base.join(case);
        let input = case_dir.join("in");
        let output = case_dir.join("out_existing");
        write_minimal_fish_s2_pro_input(&input);
        fs::create_dir_all(&output).unwrap();
        fs::write(output.join("model.safetensors"), sentinel_model).unwrap();
        fs::write(output.join("config.json"), sentinel_config).unwrap();

        if case != "partial_st_single_tensor_default_schema" {
            let mut cfg_val: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(input.join("config.json")).unwrap())
                    .unwrap();
            cfg_val["codec_config"] = serde_json::to_value(&tiny_dac_cfg).unwrap();
            if case == "wrong_mlx_layout_flag_st" {
                // Claims pre-transposed MLX conv1d layout while codec.safetensors stays PyTorch layout.
                cfg_val["mlx_node_tts_format"] = serde_json::json!(1);
            }
            fs::write(
                input.join("config.json"),
                serde_json::to_string_pretty(&cfg_val).unwrap(),
            )
            .unwrap();
        }

        match case {
            "partial_st_single_tensor_default_schema" => {
                let mut partial = HashMap::from([(
                    "decoder.model.0.weight_g".to_string(),
                    MxArray::ones(&[4, 1, 1], Some(DType::Float32)).unwrap(),
                )]);
                mlx_core::utils::safetensors::save_safetensors(
                    input.join("codec.safetensors"),
                    &mut partial,
                    None,
                )
                .unwrap();
            }
            "partial_pth_single_layer" => {
                let partial = HashMap::from([
                    (
                        "decoder.model.0.conv.parametrizations.weight.original0".to_string(),
                        MxArray::ones(&[8, 1, 1], Some(DType::Float32)).unwrap(),
                    ),
                    (
                        "decoder.model.0.conv.parametrizations.weight.original1".to_string(),
                        MxArray::ones(&[8, 8, 7], Some(DType::Float32)).unwrap(),
                    ),
                    (
                        "decoder.model.0.conv.bias".to_string(),
                        MxArray::zeros(&[8], Some(DType::Float32)).unwrap(),
                    ),
                ]);
                fish_write_dac_pth(&input.join("codec.pth"), &partial, true, None, false);
            }
            "missing_codebook_tensor_st" => {
                let mut missing = valid_dac_weights.clone();
                missing.remove("quantizer.semantic_quantizer.quantizers.0.codebook.weight");
                mlx_core::utils::safetensors::save_safetensors(
                    input.join("codec.safetensors"),
                    &mut missing,
                    None,
                )
                .unwrap();
            }
            "wrong_shape_codebook_st" => {
                let mut bad_shape = valid_dac_weights.clone();
                bad_shape.insert(
                    "quantizer.semantic_quantizer.quantizers.0.codebook.weight".to_string(),
                    MxArray::zeros(&[3, 4], Some(DType::Float32)).unwrap(),
                );
                mlx_core::utils::safetensors::save_safetensors(
                    input.join("codec.safetensors"),
                    &mut bad_shape,
                    None,
                )
                .unwrap();
            }
            "wrong_mlx_layout_flag_st" => {
                let mut pt_layout = valid_dac_weights.clone();
                mlx_core::utils::safetensors::save_safetensors(
                    input.join("codec.safetensors"),
                    &mut pt_layout,
                    None,
                )
                .unwrap();
            }
            _ => unreachable!(),
        }

        let err = convert_model(ConversionOptions {
            input_dir: input.to_string_lossy().to_string(),
            output_dir: output.to_string_lossy().to_string(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: Some("fish_qwen3_omni".to_string()),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        })
        .await
        .err()
        .unwrap_or_else(|| panic!("case '{case}' must fail Fish DAC codec validation"));

        assert!(
            err.reason.contains("Fish DAC"),
            "case '{case}': expected Fish DAC validation error, got: {}",
            err.reason
        );
        assert_eq!(
            fs::read(output.join("model.safetensors")).unwrap(),
            sentinel_model,
            "case '{case}': existing model.safetensors must remain untouched"
        );
        assert_eq!(
            fs::read(output.join("config.json")).unwrap(),
            sentinel_config,
            "case '{case}': existing config.json must remain untouched"
        );
        assert!(!output.join("model.safetensors.index.json").exists());
        assert!(!output.join("codec.safetensors").exists());
    }

    fs::remove_dir_all(&base).ok();
}

#[test]
fn fish_s2_pro_codec_sidecar_pinned_handle_survives_atomic_replacement_and_removal() {
    use mlx_core::models::fish_s2_pro::codec::FishDacCodec;
    use mlx_core::models::fish_s2_pro::weights::CodecWeights;

    let base =
        std::env::temp_dir().join(format!("fish_s2_pro_pinned_codec_{}", uuid::Uuid::new_v4()));
    let input = base.join("in");
    let output_replaced = base.join("out_replaced");
    let output_removed = base.join("out_removed");
    fs::create_dir_all(&input).unwrap();
    fs::create_dir_all(&output_replaced).unwrap();
    fs::create_dir_all(&output_removed).unwrap();

    let dac_cfg = fish_tiny_dac_config(2, 8);
    let config_json = serde_json::json!({
        "model_type": "fish_qwen3_omni",
        "codec_config": serde_json::to_value(&dac_cfg).unwrap(),
    });
    let mut codec_tensors = fish_build_synthetic_dac_weights(&dac_cfg);
    let src_codec = input.join("codec.safetensors");
    mlx_core::utils::safetensors::save_safetensors(&src_codec, &mut codec_tensors, None).unwrap();
    let original_bytes = fs::read(&src_codec).unwrap();
    assert!(!original_bytes.is_empty());

    // 1. Prepare opens and validates `codec.safetensors` once, pinning its open File handle.
    let prepared_replace =
        prepare_fish_s2_pro_codec_sidecar(&input, &config_json, false).expect("prepare codec");
    let prepared_same_dir = prepare_fish_s2_pro_codec_sidecar(&input, &config_json, false)
        .expect("prepare codec for same-dir replacement check");

    // Atomically replace `input/codec.safetensors` with corrupt bytes AFTER preflight.
    let corrupt_bytes = b"corrupted-replacement-after-preflight";
    let tmp_corrupt = input.join(".codec.safetensors.corrupt.tmp");
    fs::write(&tmp_corrupt, corrupt_bytes).unwrap();
    fs::rename(&tmp_corrupt, &src_codec).unwrap();
    assert_eq!(fs::read(&src_codec).unwrap(), corrupt_bytes);

    // Publishing to `output_replaced` must stream the pinned v1 inode, not the corrupt path!
    let from_pth =
        write_fish_s2_pro_codec_sidecar(prepared_replace, &output_replaced, false).unwrap();
    assert!(!from_pth);
    assert_eq!(
        fs::read(output_replaced.join("codec.safetensors")).unwrap(),
        original_bytes,
        "published codec.safetensors must match the validated v1 inode byte-for-byte"
    );
    let loaded = CodecWeights::load(&output_replaced, false).expect("CodecWeights::load");
    let _dac = FishDacCodec::load(&loaded, dac_cfg.clone()).expect("FishDacCodec::load");

    // On Unix, even when publishing back to `input` itself, `FileIdentity` detects that
    // the on-disk path was replaced with a different inode (`same_file == false`) and
    // publishes the validated v1 bytes instead of silently leaving the corrupt replacement.
    #[cfg(unix)]
    {
        let from_pth_same =
            write_fish_s2_pro_codec_sidecar(prepared_same_dir, &input, false).unwrap();
        assert!(!from_pth_same);
        assert_eq!(
            fs::read(&src_codec).unwrap(),
            original_bytes,
            "same-dir publish after atomic replacement must overwrite corrupt replacement with validated v1"
        );
    }
    #[cfg(not(unix))]
    {
        drop(prepared_same_dir);
    }

    // 2. Unlinking `input/codec.safetensors` between prepare and publish on Unix must still
    //    succeed by copying from the pinned open file descriptor.
    #[cfg(unix)]
    {
        let prepared_unlink =
            prepare_fish_s2_pro_codec_sidecar(&input, &config_json, false).expect("prepare v1");
        fs::remove_file(&src_codec).unwrap();
        assert!(!src_codec.exists());

        let from_pth_unlink =
            write_fish_s2_pro_codec_sidecar(prepared_unlink, &output_removed, false).unwrap();
        assert!(!from_pth_unlink);
        assert_eq!(
            fs::read(output_removed.join("codec.safetensors")).unwrap(),
            original_bytes,
            "published codec.safetensors must survive source unlink via pinned File handle"
        );
    }

    // 3. Same-dir publish with no concurrent replacement remains a safe no-op.
    let prepared_noop =
        prepare_fish_s2_pro_codec_sidecar(&output_replaced, &config_json, false).unwrap();
    let from_pth_noop =
        write_fish_s2_pro_codec_sidecar(prepared_noop, &output_replaced, false).unwrap();
    assert!(!from_pth_noop);
    assert_eq!(
        fs::read(output_replaced.join("codec.safetensors")).unwrap(),
        original_bytes
    );

    fs::remove_dir_all(&base).ok();
}

#[tokio::test]
async fn fish_atd_recipe_sanitizes_quantizes_copies_mel_calibration_and_loads() {
    use mlx_core::models::fish_atd::model::FishAtdInner;

    let base = std::env::temp_dir().join(format!("fish_atd_convert_{}", uuid::Uuid::new_v4()));
    let input = base.join("in");
    let output = base.join("out_q4");
    fs::create_dir_all(&input).unwrap();

    let hidden = 64i64;
    let intermediate = 128i64;
    let vocab = 64i64;
    let head_dim = 16i64;
    let num_heads = 4i64;
    let num_kv_heads = 2i64;
    let lin_k_heads = 2i64;
    let lin_v_heads = 4i64;
    let lin_head_dim = 16i64;
    let conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim; // 128
    let value_dim = lin_v_heads * lin_head_dim; // 64
    let ds = 8i64;
    let d_model = 32i64;
    let enc_ffn = 64i64;

    let config_json = serde_json::json!({
        "model_type": "fish_atd",
        "architectures": ["FishAtdForConditionalGeneration"],
        "tie_word_embeddings": true,
        "audio_encoder_config": {
            "model_type": "fish_atd_audio_encoder",
            "attention_segment_mode": "sample",
            "attention_window_size": [255, 0],
            "conv_block_limit": 500,
            "d_model": d_model,
            "downsample_hidden_size": ds,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": enc_ffn,
            "encoder_layers": 1,
            "max_source_positions": 1024,
            "n_window": 50,
            "n_window_infer": 800,
            "num_mel_bins": 128,
            "output_dim": hidden,
            "pe_mode": "rope",
            "rope_base": 10000.0,
            "scale_embedding": false
        },
        "text_config": {
            "model_type": "fish_atd_text",
            "attention_bias": false,
            "attn_output_gate": true,
            "eos_token_id": 2,
            "full_attention_interval": 2,
            "head_dim": head_dim,
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "layer_types": ["linear_attention", "full_attention"],
            "layernorm_zero_centered_gamma": true,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": lin_head_dim,
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_value_head_dim": lin_head_dim,
            "max_position_embeddings": 1024,
            "mlp_layer_types": ["dense", "dense"],
            "num_attention_heads": num_heads,
            "num_hidden_layers": 2,
            "num_key_value_heads": num_kv_heads,
            "pad_token_id": 0,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "rope_type": "default"
            },
            "rotary_interleaved": false,
            "tie_word_embeddings": true,
            "use_qk_norm": true,
            "vocab_size": vocab
        },
        "turn_detection": {
            "chunk_duration_sec": 0.32,
            "tokens_per_chunk": 8,
            "audio_slots_per_chunk": 4,
            "chunk_frames": 300,
            "chunk_encoder_frames": [35, 39],
            "preroll_chunks": 4,
            "max_chunks": 2000,
            "turn_token_ids": [10, 11, 12, 13, 14, 15, 16, 17],
            "turn_token_names": [
                "<|background_user_silent|>",
                "<|background_user_speak|>",
                "<|background_third_party|>",
                "<|user_turn_taken|>",
                "<|user_backchannel|>",
                "<|user_turn_end_eager|>",
                "<|user_turn_resumed|>",
                "<|user_turn_end|>"
            ],
            "background_token_ids": [10, 11, 12],
            "state_token_ids": { "playing": 18, "idle": 19 },
            "turn_slot_token_id": 20,
            "audio_start_token_id": 21,
            "audio_end_token_id": 22,
            "audio_pad_token_id": 23
        }
    });
    fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();
    fs::write(
        input.join("mel_calibration.json"),
        r#"{"sample_rate":16000,"n_fft":400,"win_length":400,"hop_length":160,"n_mels":128,"f_min":0.0,"f_max":8000.0,"center":false,"floor":-6.558402478694916,"norm_offset":4.0,"norm_scale":4.0}"#,
    )
    .unwrap();

    let mut raw = fish_build_synthetic_audio_encoder_weights(
        ds,
        d_model,
        enc_ffn,
        128,
        hidden,
        1,
        "audio_encoder.",
    );
    // Language model weights (raw HF format: zero-centered norms ~0.0, conv1d [C, 1, 4], split GDN)
    raw.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        fish_det_tensor(&[vocab, hidden], 500, 0.1),
    );
    raw.insert(
        "model.language_model.norm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    // Layer 0: linear_attention (GDN)
    raw.insert(
        "model.language_model.layers.0.input_layernorm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.0.post_attention_layernorm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight".to_string(),
        fish_det_tensor(&[conv_dim, hidden], 510, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.in_proj_z.weight".to_string(),
        fish_det_tensor(&[value_dim, hidden], 511, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.in_proj_a.weight".to_string(),
        fish_det_tensor(&[lin_v_heads, hidden], 512, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.in_proj_b.weight".to_string(),
        fish_det_tensor(&[lin_v_heads, hidden], 513, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.conv1d.weight".to_string(),
        fish_det_tensor(&[conv_dim, 1, 4], 514, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.A_log".to_string(),
        MxArray::from_float32(
            &[0.123_456_7, -0.234_567_8, 0.345_678_9, -0.456_789],
            &[lin_v_heads],
        )
        .unwrap(),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.dt_bias".to_string(),
        MxArray::from_float32(
            &[0.111_111_1, 0.222_222_2, 0.333_333_3, 0.444_444_4],
            &[lin_v_heads],
        )
        .unwrap(),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.norm.weight".to_string(),
        MxArray::ones(&[lin_head_dim], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.0.linear_attn.out_proj.weight".to_string(),
        fish_det_tensor(&[hidden, value_dim], 515, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.mlp.gate_proj.weight".to_string(),
        fish_det_tensor(&[intermediate, hidden], 516, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.mlp.up_proj.weight".to_string(),
        fish_det_tensor(&[intermediate, hidden], 517, 0.1),
    );
    raw.insert(
        "model.language_model.layers.0.mlp.down_proj.weight".to_string(),
        fish_det_tensor(&[hidden, intermediate], 518, 0.1),
    );
    // Layer 1: full_attention (with attn_output_gate => q_proj out = 2 * num_heads * head_dim)
    raw.insert(
        "model.language_model.layers.1.input_layernorm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.1.post_attention_layernorm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.1.self_attn.q_proj.weight".to_string(),
        fish_det_tensor(&[2 * num_heads * head_dim, hidden], 520, 0.1),
    );
    raw.insert(
        "model.language_model.layers.1.self_attn.k_proj.weight".to_string(),
        fish_det_tensor(&[num_kv_heads * head_dim, hidden], 521, 0.1),
    );
    raw.insert(
        "model.language_model.layers.1.self_attn.v_proj.weight".to_string(),
        fish_det_tensor(&[num_kv_heads * head_dim, hidden], 522, 0.1),
    );
    raw.insert(
        "model.language_model.layers.1.self_attn.o_proj.weight".to_string(),
        fish_det_tensor(&[hidden, num_heads * head_dim], 523, 0.1),
    );
    raw.insert(
        "model.language_model.layers.1.self_attn.q_norm.weight".to_string(),
        MxArray::zeros(&[head_dim], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.1.self_attn.k_norm.weight".to_string(),
        MxArray::zeros(&[head_dim], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "model.language_model.layers.1.mlp.gate_proj.weight".to_string(),
        fish_det_tensor(&[intermediate, hidden], 524, 0.1),
    );
    raw.insert(
        "model.language_model.layers.1.mlp.up_proj.weight".to_string(),
        fish_det_tensor(&[intermediate, hidden], 525, 0.1),
    );
    raw.insert(
        "model.language_model.layers.1.mlp.down_proj.weight".to_string(),
        fish_det_tensor(&[hidden, intermediate], 526, 0.1),
    );

    // 1. Direct sanitize + idempotency + F32 GDN scalar preservation + split GDN keys
    let sanitized = recipe::FishAtdRecipe
        .sanitize(raw.clone(), &config_json, "bfloat16", true, false)
        .expect("FishAtdRecipe sanitize");
    assert_eq!(
        sanitized["audio_encoder.conv2d1.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[ds, 3, 3, 1],
        "conv2d1 must transpose OIHW -> OHWI"
    );
    assert_eq!(
        sanitized["audio_encoder.conv2d2.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[ds, 3, 3, ds]
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.linear_attn.conv1d.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[conv_dim, 4, 1],
        "GDN conv1d must transpose [C, 1, 4] -> [C, 4, 1]"
    );
    assert!(
        sanitized.contains_key("language_model.model.layers.0.linear_attn.in_proj_qkv.weight")
            && sanitized.contains_key("language_model.model.layers.0.linear_attn.in_proj_z.weight")
            && sanitized.contains_key("language_model.model.layers.0.linear_attn.in_proj_a.weight")
            && sanitized.contains_key("language_model.model.layers.0.linear_attn.in_proj_b.weight"),
        "GDN projections must stay split in converted checkpoint"
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.linear_attn.A_log"]
            .dtype()
            .unwrap(),
        DType::Float32
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.linear_attn.dt_bias"]
            .dtype()
            .unwrap(),
        DType::Float32
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.linear_attn.norm.weight"]
            .dtype()
            .unwrap(),
        DType::Float32
    );
    let shifted_norm = sanitized["language_model.model.layers.0.input_layernorm.weight"]
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert!((shifted_norm[0] - 1.0).abs() < 1e-2);

    // Second sanitize pass must be idempotent (no double conv transpose or norm shift)
    let sanitized2 = recipe::FishAtdRecipe
        .sanitize(sanitized.clone(), &config_json, "bfloat16", true, false)
        .expect("FishAtdRecipe sanitize pass 2");
    assert_eq!(
        sanitized2["audio_encoder.conv2d1.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[ds, 3, 3, 1]
    );
    let norm2 = sanitized2["language_model.model.layers.0.input_layernorm.weight"]
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert!((norm2[0] - 1.0).abs() < 1e-2, "must not double-shift norm");

    // 2. End-to-end 4-bit affine convert_model + mel_calibration.json copy + FishAtdInner::load
    mlx_core::utils::safetensors::save_safetensors(input.join("model.safetensors"), &mut raw, None)
        .unwrap();

    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(true),
        quant_bits: Some(4),
        quant_group_size: Some(32),
        quant_mode: Some("affine".to_string()),
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("Fish ATD convert_model should succeed");

    assert!(
        output.join("mel_calibration.json").is_file(),
        "mel_calibration.json must be copied to converted fish_atd directory"
    );

    let out_tensors = load_safetensors_lazy(&output.join("model.safetensors")).unwrap();
    assert!(
        !out_tensors
            .keys()
            .any(|k| k.starts_with("audio_encoder.") && k.ends_with(".scales")),
        "audio_encoder must remain dense"
    );
    assert!(
        out_tensors.contains_key("language_model.model.layers.1.mlp.gate_proj.scales"),
        "LM linears should be quantized"
    );

    let (mut loaded, _bytes) = FishAtdInner::load(&output).expect("FishAtdInner::load");
    let mel = MxArray::zeros(&[128, 300], Some(DType::Float32)).unwrap();
    let mut caches = mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache::fresh_layer_caches(
        &loaded.config.text_config,
    );
    let (logits, probs) = loaded
        .forward_chunk(
            &mel,
            loaded.config.turn_detection.turn_slot_token_id,
            false,
            &mut caches,
        )
        .expect("FishAtdInner::forward_chunk");
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert_eq!(probs.len(), 8);
    assert!(probs.iter().all(|v| v.is_finite() && *v >= 0.0));

    // 3. Re-converting a fish_atd source WITHOUT `mel_calibration.json` (inline
    //    calibration in config.json only) into an existing output dir MUST remove
    //    any stale `mel_calibration.json` so FishAtdConfig::load_from_dir reads
    //    the new checkpoint's inline calibration instead of the stale override.
    let inline_input = base.join("in_inline_cal");
    fs::create_dir_all(&inline_input).unwrap();
    let mut inline_cfg = config_json.clone();
    inline_cfg["turn_detection"]["mel_calibration"] = serde_json::json!({
        "sample_rate": 16000,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "n_mels": 128,
        "f_min": 0.0,
        "f_max": 8000.0,
        "center": false,
        "floor": -5.25,
        "norm_offset": 4.0,
        "norm_scale": 4.0
    });
    fs::write(
        inline_input.join("config.json"),
        serde_json::to_string_pretty(&inline_cfg).unwrap(),
    )
    .unwrap();
    fs::copy(
        input.join("model.safetensors"),
        inline_input.join("model.safetensors"),
    )
    .unwrap();
    assert!(!inline_input.join("mel_calibration.json").exists());

    // Pre-populate `output` with a stale `mel_calibration.json` carrying a different floor.
    fs::write(
        output.join("mel_calibration.json"),
        r#"{"sample_rate":16000,"n_fft":400,"win_length":400,"hop_length":160,"n_mels":128,"f_min":0.0,"f_max":8000.0,"center":false,"floor":-1.25,"norm_offset":4.0,"norm_scale":4.0}"#,
    )
    .unwrap();

    convert_model(ConversionOptions {
        input_dir: inline_input.to_string_lossy().to_string(),
        output_dir: output.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(false),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: None,
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    })
    .await
    .expect("Fish ATD re-conversion without mel_calibration.json should succeed");

    assert!(
        !output.join("mel_calibration.json").exists(),
        "stale mel_calibration.json must be removed when new fish_atd source omits it"
    );
    let (reloaded_cfg, _) =
        mlx_core::models::fish_atd::config::FishAtdConfig::load_from_dir(&output)
            .expect("FishAtdConfig::load_from_dir after reconversion");
    assert_eq!(
        reloaded_cfg.turn_detection.mel_calibration.floor,
        Some(-5.25),
        "FishAtdConfig::load_from_dir must read the new checkpoint's inline floor, not stale mel_calibration.json"
    );

    fs::remove_dir_all(&base).ok();
}

#[tokio::test]
async fn fish_omni_recipe_rejects_drama3_sanitizes_mixed_experts_and_loads() {
    use mlx_core::models::fish_omni::persistence::load_fish_omni_inner;
    use tokenizers::{AddedToken, Tokenizer, pre_tokenizers::byte_level::ByteLevel};

    // 1. Drama 3 rejection (non-null audio_decoder_config) & missing audio_encoder_config
    let drama3_cfg = serde_json::json!({
        "model_type": "fish_omni",
        "audio_encoder_config": { "downsample_hidden_size": 8 },
        "audio_decoder_config": { "vocab_size": 4096 }
    });
    let err = recipe::FishOmniRecipe
        .sanitize(HashMap::new(), &drama3_cfg, "bfloat16", false, false)
        .err()
        .expect("Drama 3 config must be rejected");
    assert!(
        err.reason.contains("audio_decoder_config"),
        "unexpected Drama 3 error: {}",
        err.reason
    );

    let missing_enc_cfg = serde_json::json!({
        "model_type": "fish_omni",
        "audio_decoder_config": null
    });
    let err = recipe::FishOmniRecipe
        .sanitize(HashMap::new(), &missing_enc_cfg, "bfloat16", false, false)
        .err()
        .expect("missing audio_encoder_config must be rejected");
    assert!(
        err.reason.contains("audio_encoder_config"),
        "unexpected missing encoder error: {}",
        err.reason
    );

    // 2. Synthetic mixed-expert checkpoint (main layers Format B pre-stacked + MTP Format A individual)
    let base = std::env::temp_dir().join(format!("fish_omni_convert_{}", uuid::Uuid::new_v4()));
    let input = base.join("in");
    let out_unsloth = base.join("out_unsloth_mxfp");
    let out_nvidia = base.join("out_nvidia");
    fs::create_dir_all(&input).unwrap();

    // Write minimal tokenizer.json with Fish audio tokens
    let vocab_map: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let bpe: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({ "type": "BPE", "vocab": vocab_map, "merges": [] }).to_string(),
    )
    .unwrap();
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_tokens([
        AddedToken::from("<|endoftext|>", true),
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<|audio_start|>", true),
        AddedToken::from("<|audio_end|>", true),
        AddedToken::from("<|audio_pad|>", true),
    ])
    .unwrap();
    let vocab_size = tok.get_vocab_size(true) as i64;
    let pad_id = tok.token_to_id("<|endoftext|>").unwrap() as i32;
    let eos_id = tok.token_to_id("<|im_end|>").unwrap() as i32;
    let audio_start_id = tok.token_to_id("<|audio_start|>").unwrap() as i32;
    let audio_end_id = tok.token_to_id("<|audio_end|>").unwrap() as i32;
    let audio_pad_id = tok.token_to_id("<|audio_pad|>").unwrap() as i32;
    tok.save(input.join("tokenizer.json"), false).unwrap();

    let hidden = 64i64;
    let moe_inter = 64i64;
    let shared_inter = 64i64;
    let num_experts = 4usize;
    let head_dim = 16i64;
    let num_heads = 4i64;
    let num_kv_heads = 2i64;
    let lin_k_heads = 2i64;
    let lin_v_heads = 4i64;
    let lin_head_dim = 16i64;
    let conv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim; // 128
    let value_dim = lin_v_heads * lin_head_dim; // 64
    let ds = 8i64;
    let d_model = 32i64;
    let enc_ffn = 64i64;

    let audio_encoder_cfg = serde_json::json!({
        "model_type": "fish_qwen3_audio_encoder",
        "attention_segment_mode": "sample",
        "attention_window_size": [255, 0],
        "conv_block_limit": 500,
        "d_model": d_model,
        "downsample_hidden_size": ds,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": enc_ffn,
        "encoder_layers": 1,
        "max_source_positions": 1024,
        "n_window": 50,
        "n_window_infer": 800,
        "num_mel_bins": 128,
        "output_dim": hidden,
        "pe_mode": "rope",
        "rope_base": 10000.0,
        "scale_embedding": false
    });
    let text_cfg = serde_json::json!({
        "model_type": "fish_omni_text",
        "attention_bias": false,
        "attn_output_gate": true,
        "eos_token_id": eos_id,
        "full_attention_interval": 2,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "layer_types": ["linear_attention", "full_attention"],
        "layernorm_zero_centered_gamma": true,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": lin_head_dim,
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_value_head_dim": lin_head_dim,
        "max_position_embeddings": 1024,
        "mlp_layer_types": ["moe", "moe"],
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "num_attention_heads": num_heads,
        "num_hidden_layers": 2,
        "num_key_value_heads": num_kv_heads,
        "mtp_num_hidden_layers": 1,
        "pad_token_id": pad_id,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rope_type": "default"
        },
        "rotary_interleaved": false,
        "tie_word_embeddings": false,
        "use_qk_norm": true,
        "vocab_size": vocab_size
    });
    let config_json = serde_json::json!({
        "model_type": "fish_omni",
        "architectures": ["FishOmniModel"],
        "audio_decoder_config": null,
        "audio_start_token_id": audio_start_id,
        "audio_end_token_id": audio_end_id,
        "audio_pad_token_id": audio_pad_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "audio_encoder_config": audio_encoder_cfg,
        "text_config": text_cfg
    });
    fs::write(
        input.join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();

    let mut raw = fish_build_synthetic_audio_encoder_weights(
        ds,
        d_model,
        enc_ffn,
        128,
        hidden,
        1,
        "audio_encoder.",
    );
    raw.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        fish_det_tensor(&[vocab_size, hidden], 600, 0.1),
    );
    raw.insert(
        "model.language_model.norm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "lm_head.weight".to_string(),
        fish_det_tensor(&[vocab_size, hidden], 601, 0.1),
    );

    // Main layers 0 (linear_attention) and 1 (full_attention) with Format B pre-stacked experts
    for l in 0..2 {
        let lp = format!("model.language_model.layers.{l}");
        raw.insert(
            format!("{lp}.input_layernorm.weight"),
            MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
        );
        raw.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
        );
        if l == 0 {
            raw.insert(
                format!("{lp}.linear_attn.in_proj_qkv.weight"),
                fish_det_tensor(&[conv_dim, hidden], 610, 0.1),
            );
            raw.insert(
                format!("{lp}.linear_attn.in_proj_z.weight"),
                fish_det_tensor(&[value_dim, hidden], 611, 0.1),
            );
            raw.insert(
                format!("{lp}.linear_attn.in_proj_a.weight"),
                fish_det_tensor(&[lin_v_heads, hidden], 612, 0.1),
            );
            raw.insert(
                format!("{lp}.linear_attn.in_proj_b.weight"),
                fish_det_tensor(&[lin_v_heads, hidden], 613, 0.1),
            );
            raw.insert(
                format!("{lp}.linear_attn.conv1d.weight"),
                fish_det_tensor(&[conv_dim, 1, 4], 614, 0.1),
            );
            raw.insert(
                format!("{lp}.linear_attn.A_log"),
                MxArray::from_float32(&[0.1, -0.2, 0.3, -0.4], &[lin_v_heads]).unwrap(),
            );
            raw.insert(
                format!("{lp}.linear_attn.dt_bias"),
                MxArray::from_float32(&[0.05, 0.15, 0.25, 0.35], &[lin_v_heads]).unwrap(),
            );
            raw.insert(
                format!("{lp}.linear_attn.norm.weight"),
                MxArray::ones(&[lin_head_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{lp}.linear_attn.out_proj.weight"),
                fish_det_tensor(&[hidden, value_dim], 615, 0.1),
            );
        } else {
            raw.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                fish_det_tensor(&[2 * num_heads * head_dim, hidden], 620, 0.1),
            );
            raw.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                fish_det_tensor(&[num_kv_heads * head_dim, hidden], 621, 0.1),
            );
            raw.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                fish_det_tensor(&[num_kv_heads * head_dim, hidden], 622, 0.1),
            );
            raw.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                fish_det_tensor(&[hidden, num_heads * head_dim], 623, 0.1),
            );
            raw.insert(
                format!("{lp}.self_attn.q_norm.weight"),
                MxArray::zeros(&[head_dim], Some(DType::Float32)).unwrap(),
            );
            raw.insert(
                format!("{lp}.self_attn.k_norm.weight"),
                MxArray::zeros(&[head_dim], Some(DType::Float32)).unwrap(),
            );
        }
        // Pre-stacked MoE experts (Format B, suffixless)
        raw.insert(
            format!("{lp}.mlp.gate.weight"),
            fish_det_tensor(&[num_experts as i64, hidden], 630 + l as u64, 0.1),
        );
        raw.insert(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            fish_det_tensor(&[1, hidden], 640 + l as u64, 0.1),
        );
        raw.insert(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            fish_det_tensor(&[shared_inter, hidden], 650 + l as u64, 0.1),
        );
        raw.insert(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            fish_det_tensor(&[shared_inter, hidden], 660 + l as u64, 0.1),
        );
        raw.insert(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            fish_det_tensor(&[hidden, shared_inter], 670 + l as u64, 0.1),
        );
        raw.insert(
            format!("{lp}.mlp.experts.gate_up_proj"),
            fish_det_tensor(
                &[num_experts as i64, 2 * moe_inter, hidden],
                680 + l as u64,
                0.1,
            ),
        );
        raw.insert(
            format!("{lp}.mlp.experts.down_proj"),
            fish_det_tensor(
                &[num_experts as i64, hidden, moe_inter],
                690 + l as u64,
                0.1,
            ),
        );
    }

    // MTP layer 0 with Format A individual experts (exact real realtime1-mini-thinker layout!)
    raw.insert(
        "mtp.fc.weight".to_string(),
        fish_det_tensor(&[hidden, 2 * hidden], 700, 0.1),
    );
    raw.insert(
        "mtp.pre_fc_norm_embedding.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.pre_fc_norm_hidden.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.norm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.layers.0.input_layernorm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.layers.0.post_attention_layernorm.weight".to_string(),
        MxArray::zeros(&[hidden], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.layers.0.self_attn.q_proj.weight".to_string(),
        fish_det_tensor(&[2 * num_heads * head_dim, hidden], 710, 0.1),
    );
    raw.insert(
        "mtp.layers.0.self_attn.k_proj.weight".to_string(),
        fish_det_tensor(&[num_kv_heads * head_dim, hidden], 711, 0.1),
    );
    raw.insert(
        "mtp.layers.0.self_attn.v_proj.weight".to_string(),
        fish_det_tensor(&[num_kv_heads * head_dim, hidden], 712, 0.1),
    );
    raw.insert(
        "mtp.layers.0.self_attn.o_proj.weight".to_string(),
        fish_det_tensor(&[hidden, num_heads * head_dim], 713, 0.1),
    );
    raw.insert(
        "mtp.layers.0.self_attn.q_norm.weight".to_string(),
        MxArray::zeros(&[head_dim], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.layers.0.self_attn.k_norm.weight".to_string(),
        MxArray::zeros(&[head_dim], Some(DType::Float32)).unwrap(),
    );
    raw.insert(
        "mtp.layers.0.mlp.gate.weight".to_string(),
        fish_det_tensor(&[num_experts as i64, hidden], 720, 0.1),
    );
    raw.insert(
        "mtp.layers.0.mlp.shared_expert_gate.weight".to_string(),
        fish_det_tensor(&[1, hidden], 721, 0.1),
    );
    raw.insert(
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight".to_string(),
        fish_det_tensor(&[shared_inter, hidden], 722, 0.1),
    );
    raw.insert(
        "mtp.layers.0.mlp.shared_expert.up_proj.weight".to_string(),
        fish_det_tensor(&[shared_inter, hidden], 723, 0.1),
    );
    raw.insert(
        "mtp.layers.0.mlp.shared_expert.down_proj.weight".to_string(),
        fish_det_tensor(&[hidden, shared_inter], 724, 0.1),
    );
    for e in 0..num_experts {
        raw.insert(
            format!("mtp.layers.0.mlp.experts.{e}.gate_proj.weight"),
            fish_det_tensor(&[moe_inter, hidden], 730 + e as u64, 0.1),
        );
        raw.insert(
            format!("mtp.layers.0.mlp.experts.{e}.up_proj.weight"),
            fish_det_tensor(&[moe_inter, hidden], 740 + e as u64, 0.1),
        );
        raw.insert(
            format!("mtp.layers.0.mlp.experts.{e}.down_proj.weight"),
            fish_det_tensor(&[hidden, moe_inter], 750 + e as u64, 0.1),
        );
    }

    // Direct sanitize: verifies BOTH pre-stacked main layers AND individual MTP experts convert!
    let sanitized = recipe::FishOmniRecipe
        .sanitize(raw.clone(), &config_json, "bfloat16", false, false)
        .expect("FishOmniRecipe sanitize");
    assert_eq!(
        sanitized["audio_encoder.conv2d1.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[ds, 3, 3, 1]
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[num_experts as i64, moe_inter, hidden]
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.mlp.switch_mlp.down_proj.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[num_experts as i64, hidden, moe_inter]
    );
    assert_eq!(
        sanitized["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[num_experts as i64, moe_inter, hidden]
    );
    assert_eq!(
        sanitized["mtp.layers.0.mlp.switch_mlp.down_proj.weight"]
            .shape()
            .unwrap()
            .as_ref(),
        &[num_experts as i64, hidden, moe_inter]
    );
    assert!(
        !sanitized.keys().any(|k| k.contains(".mlp.experts.")),
        "all raw experts must be normalized to switch_mlp"
    );
    let mtp_norm = sanitized["mtp.pre_fc_norm_embedding.weight"]
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert!(
        (mtp_norm[0] - 1.0).abs() < 1e-2,
        "raw MTP norms must shift +1"
    );
    assert_eq!(
        sanitized["language_model.model.layers.0.linear_attn.A_log"]
            .dtype()
            .unwrap(),
        DType::Float32
    );
    assert!(recipe::FishOmniRecipe.keep_dense("audio_encoder.conv2d1.weight"));
    assert!(recipe::FishOmniRecipe.keep_dense("language_model.model.layers.0.mlp.gate.weight"));
    assert!(
        recipe::FishOmniRecipe
            .keep_dense("language_model.model.layers.0.mlp.shared_expert_gate.weight")
    );

    // Save HF weights for end-to-end mixed-precision convert_model + loader verification
    mlx_core::utils::safetensors::save_safetensors(input.join("model.safetensors"), &mut raw, None)
        .unwrap();

    // 3a. `--quantize --q-recipe unsloth --q-mxfp` end-to-end + load_fish_omni_inner
    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: out_unsloth.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("unsloth".to_string()),
        imatrix_path: None,
        quant_mxfp: Some(true),
        quant_mtp: None,
    })
    .await
    .expect("FishOmni convert_model (--q-recipe unsloth --q-mxfp) should succeed");

    let unsloth_tensors = load_safetensors_lazy(&out_unsloth.join("model.safetensors")).unwrap();
    assert!(
        !unsloth_tensors
            .keys()
            .any(|k| k.starts_with("audio_encoder.") && k.ends_with(".scales")),
        "audio_encoder must stay dense"
    );
    assert!(
        !unsloth_tensors.contains_key("language_model.model.layers.0.mlp.gate.scales")
            && !unsloth_tensors
                .contains_key("language_model.model.layers.0.mlp.shared_expert_gate.scales"),
        "router gates must stay dense"
    );
    assert!(
        unsloth_tensors
            .contains_key("language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales"),
        "switch_mlp experts must be quantized"
    );
    let (loaded_unsloth, _) =
        load_fish_omni_inner(&out_unsloth).expect("load_fish_omni_inner (unsloth mxfp)");
    assert!(loaded_unsloth.has_mtp_weights());

    // 3b. `--quantize --q-recipe nvidia` end-to-end + load_fish_omni_inner
    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: out_nvidia.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(true),
        quant_bits: None,
        quant_group_size: None,
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("nvidia".to_string()),
        imatrix_path: None,
        quant_mxfp: Some(false),
        quant_mtp: None,
    })
    .await
    .expect("FishOmni convert_model (--q-recipe nvidia) should succeed");

    let (loaded_nvidia, _) =
        load_fish_omni_inner(&out_nvidia).expect("load_fish_omni_inner (nvidia)");
    assert!(loaded_nvidia.has_mtp_weights());

    // 3c. `--quantize --q-mode nvfp4 --q-recipe nvfp4_mxfp8` end-to-end + load_fish_omni_inner
    let out_nvfp4_mxfp8 = base.join("out_nvfp4_mxfp8");
    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: out_nvfp4_mxfp8.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(true),
        quant_bits: Some(4),
        quant_group_size: Some(16),
        quant_mode: Some("nvfp4".to_string()),
        quant_recipe: Some("nvfp4_mxfp8".to_string()),
        imatrix_path: None,
        quant_mxfp: Some(false),
        quant_mtp: None,
    })
    .await
    .expect("FishOmni convert_model (--q-mode nvfp4 --q-recipe nvfp4_mxfp8) should succeed");
    let (loaded_nvfp4, _) =
        load_fish_omni_inner(&out_nvfp4_mxfp8).expect("load_fish_omni_inner (nvfp4_mxfp8)");
    assert!(loaded_nvfp4.has_mtp_weights());

    // 3d. `--quantize --q-recipe qwen3_5` end-to-end + load_fish_omni_inner
    let out_qwen35 = base.join("out_qwen35");
    convert_model(ConversionOptions {
        input_dir: input.to_string_lossy().to_string(),
        output_dir: out_qwen35.to_string_lossy().to_string(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: None,
        quantize: Some(true),
        quant_bits: Some(4),
        quant_group_size: Some(32),
        quant_mode: Some("affine".to_string()),
        quant_recipe: Some("qwen3_5".to_string()),
        imatrix_path: None,
        quant_mxfp: Some(false),
        quant_mtp: None,
    })
    .await
    .expect("FishOmni convert_model (--q-recipe qwen3_5) should succeed");
    let (loaded_q35, _) =
        load_fish_omni_inner(&out_qwen35).expect("load_fish_omni_inner (qwen3_5)");
    assert!(loaded_q35.has_mtp_weights());

    fs::remove_dir_all(&base).ok();
}

#[test]
fn fish_omni_and_fish_atd_mixed_precision_recipes_protect_audio_encoder_and_final_eight() {
    // Realistic 40-LM-layer fish_omni key set with 32 audio_encoder layers + MTP layer 0.
    let mut omni_keys: Vec<String> = Vec::new();
    for a in 0..32 {
        omni_keys.push(format!("audio_encoder.layers.{a}.self_attn.q_proj.weight"));
        omni_keys.push(format!("audio_encoder.layers.{a}.fc1.weight"));
        // Synthetic adversarial key name containing `.mlp.down_proj.weight` under audio_encoder
        omni_keys.push(format!("audio_encoder.layers.{a}.mlp.down_proj.weight"));
    }
    omni_keys.push("audio_encoder.conv2d1.weight".to_string());
    omni_keys.push("audio_encoder.proj1.weight".to_string());
    omni_keys.push("language_model.model.embed_tokens.weight".to_string());
    omni_keys.push("language_model.lm_head.weight".to_string());
    for l in 0..40 {
        if (l + 1) % 4 == 0 {
            omni_keys.push(format!(
                "language_model.model.layers.{l}.self_attn.q_proj.weight"
            ));
            omni_keys.push(format!(
                "language_model.model.layers.{l}.self_attn.o_proj.weight"
            ));
        } else {
            omni_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.in_proj_qkv.weight"
            ));
            omni_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.in_proj_z.weight"
            ));
            omni_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.in_proj_a.weight"
            ));
            omni_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.in_proj_b.weight"
            ));
            omni_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.out_proj.weight"
            ));
        }
        omni_keys.push(format!("language_model.model.layers.{l}.mlp.gate.weight"));
        omni_keys.push(format!(
            "language_model.model.layers.{l}.mlp.shared_expert_gate.weight"
        ));
        omni_keys.push(format!(
            "language_model.model.layers.{l}.mlp.switch_mlp.gate_proj.weight"
        ));
        omni_keys.push(format!(
            "language_model.model.layers.{l}.mlp.switch_mlp.up_proj.weight"
        ));
        omni_keys.push(format!(
            "language_model.model.layers.{l}.mlp.switch_mlp.down_proj.weight"
        ));
    }
    omni_keys.push("mtp.fc.weight".to_string());
    omni_keys.push("mtp.layers.0.mlp.switch_mlp.gate_proj.weight".to_string());

    let omni_cfg = serde_json::json!({
        "model_type": "fish_omni",
        "audio_encoder_config": { "encoder_layers": 32 },
        "audio_decoder_config": null,
        "text_config": { "model_type": "fish_omni_text", "num_hidden_layers": 40 }
    });
    let drama3_cfg = serde_json::json!({
        "model_type": "fish_omni",
        "audio_encoder_config": { "encoder_layers": 32 },
        "audio_decoder_config": { "vocab_size": 4096 },
        "text_config": { "model_type": "fish_omni_text", "num_hidden_layers": 40 }
    });

    // Checkpoint family verification
    assert!(is_qwen35_hybrid_checkpoint(
        &omni_cfg,
        Some("fish_omni"),
        &omni_keys
    ));
    assert!(
        !is_qwen35_hybrid_checkpoint(&drama3_cfg, Some("fish_omni"), &omni_keys),
        "Drama 3 must NOT qualify as a verified Qwen3.5 hybrid fish_omni checkpoint"
    );
    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "unsloth",
            None,
            true,
            "affine",
            &omni_cfg,
            Some("fish_omni"),
            &omni_keys,
        )
        .unwrap(),
        Some(OfficialUnslothRecipeKind::QwenMxfp)
    );
    assert_eq!(
        select_and_validate_official_unsloth_recipe(
            "nvfp4_mxfp8",
            None,
            false,
            "nvfp4",
            &omni_cfg,
            Some("fish_omni"),
            &omni_keys,
        )
        .unwrap(),
        Some(OfficialUnslothRecipeKind::QwenNvfp4Mxfp8)
    );
    validate_nvidia_recipe_options(
        Some("fish_omni"),
        Some("fish_omni"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("nvidia recipe must accept fish_omni");

    // Verify Official Unsloth MXFP predicate on 40-layer fish_omni (final_eight_start = 32)
    let pred_mxfp = build_official_unsloth_recipe(&omni_keys, OfficialUnslothRecipeKind::QwenMxfp);
    for k in omni_keys.iter().filter(|k| k.starts_with("audio_encoder.")) {
        assert_eq!(
            pred_mxfp(k),
            QuantDecision::Skip,
            "audio_encoder key '{k}' must stay BF16"
        );
    }
    // Layers 0..31 experts -> mxfp4 4/32; layers 32..39 experts -> mxfp8 8/32
    assert_eq!(
        pred_mxfp("language_model.model.layers.31.mlp.switch_mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string()
        }
    );
    assert_eq!(
        pred_mxfp("language_model.model.layers.32.mlp.switch_mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string()
        }
    );
    // Attention / GDN -> mxfp8 8/32; in_proj_a/b, router gates, embed_tokens, mtp -> Skip
    assert_eq!(
        pred_mxfp("language_model.model.layers.3.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string()
        }
    );
    assert_eq!(
        pred_mxfp("language_model.model.layers.0.linear_attn.in_proj_qkv.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string()
        }
    );
    assert_eq!(
        pred_mxfp("language_model.model.layers.0.linear_attn.in_proj_a.weight"),
        QuantDecision::Skip
    );
    assert_eq!(
        pred_mxfp("language_model.model.layers.0.mlp.gate.weight"),
        QuantDecision::Skip
    );
    assert_eq!(
        pred_mxfp("language_model.model.embed_tokens.weight"),
        QuantDecision::Skip
    );
    assert_eq!(
        pred_mxfp("mtp.layers.0.mlp.switch_mlp.gate_proj.weight"),
        QuantDecision::Skip
    );

    // Verify NVIDIA recipe keeps all audio_encoder.* and mtp.* as Skip
    let pred_nvidia = build_nvidia_recipe();
    for k in omni_keys.iter().filter(|k| k.starts_with("audio_encoder.")) {
        assert_eq!(pred_nvidia(k), QuantDecision::Skip);
    }
    assert_eq!(
        pred_nvidia("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string()
        }
    );
    assert_eq!(
        pred_nvidia("language_model.model.layers.3.self_attn.q_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string()
        }
    );
    assert_eq!(
        pred_nvidia("mtp.layers.0.mlp.switch_mlp.gate_proj.weight"),
        QuantDecision::Skip
    );

    // Crucial regression check: 24-LM-layer fish_atd with 32 audio_encoder layers!
    // audio_encoder.layers.0..31 MUST NOT pollute num_layers -> final_eight_start must be 16, NOT 24!
    let mut atd_keys: Vec<String> = Vec::new();
    for a in 0..32 {
        atd_keys.push(format!("audio_encoder.layers.{a}.self_attn.q_proj.weight"));
    }
    for l in 0..24 {
        if (l + 1) % 4 == 0 {
            atd_keys.push(format!(
                "language_model.model.layers.{l}.self_attn.q_proj.weight"
            ));
        } else {
            atd_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.in_proj_qkv.weight"
            ));
            atd_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.in_proj_z.weight"
            ));
            atd_keys.push(format!(
                "language_model.model.layers.{l}.linear_attn.out_proj.weight"
            ));
        }
        atd_keys.push(format!(
            "language_model.model.layers.{l}.mlp.gate_proj.weight"
        ));
    }
    let atd_cfg = serde_json::json!({
        "model_type": "fish_atd",
        "audio_encoder_config": { "encoder_layers": 32 },
        "text_config": { "model_type": "fish_atd_text", "num_hidden_layers": 24 }
    });
    assert!(is_qwen35_hybrid_checkpoint(
        &atd_cfg,
        Some("fish_atd"),
        &atd_keys
    ));
    validate_nvidia_recipe_options(
        Some("fish_atd"),
        Some("fish_atd"),
        false,
        None,
        false,
        None,
        None,
    )
    .expect("nvidia recipe must accept fish_atd");

    let pred_atd = build_official_unsloth_recipe(&atd_keys, OfficialUnslothRecipeKind::QwenMxfp);
    assert_eq!(
        pred_atd("language_model.model.layers.15.mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 4,
            group_size: 32,
            mode: "mxfp4".to_string()
        },
        "layer 15 < final_eight_start (16) must be mxfp4"
    );
    assert_eq!(
        pred_atd("language_model.model.layers.16.mlp.gate_proj.weight"),
        QuantDecision::Custom {
            bits: 8,
            group_size: 32,
            mode: "mxfp8".to_string()
        },
        "layer 16 >= final_eight_start (16) must be mxfp8 (not polluted by audio_encoder.layers.31)"
    );
    assert_eq!(
        pred_atd("audio_encoder.layers.31.self_attn.q_proj.weight"),
        QuantDecision::Skip
    );
}

#[test]
fn nvfp4_encode_bf16_rows_and_quantize_bit_exact_vs_mlx_quantize() {
    use mlx_core::quant::mxfp8_weight::{encode_bf16_rows_nvfp4, quantize_nvfp4};

    fn assert_nvfp4_bit_exact(label: &str, w: &MxArray, check_bf16_raw: bool) {
        let (ref_w, ref_s, ref_b) = quantize_reference(w, 16, 4, "nvfp4");
        assert!(ref_b.is_none(), "{label}: nvfp4 must not emit biases");
        let (got_w, got_s) = quantize_nvfp4(w, label).expect("quantize_nvfp4");

        assert_eq!(got_w.dtype().unwrap(), DType::Uint32, "{label}: w dtype");
        assert_eq!(got_s.dtype().unwrap(), DType::Uint8, "{label}: s dtype");
        assert_eq!(
            got_w.shape().unwrap().as_ref(),
            ref_w.shape().unwrap().as_ref(),
            "{label}: w shape"
        );
        assert_eq!(
            got_s.shape().unwrap().as_ref(),
            ref_s.shape().unwrap().as_ref(),
            "{label}: s shape"
        );

        let ref_w_vec = ref_w.to_uint32().unwrap().to_vec();
        let ref_s_vec = ref_s.to_uint8().unwrap();
        let got_w_vec = got_w.to_uint32().unwrap().to_vec();
        let got_s_vec = got_s.to_uint8().unwrap();
        assert_eq!(
            got_s_vec, ref_s_vec,
            "{label}: scales mismatch vs mlx_quantize"
        );
        assert_eq!(
            got_w_vec, ref_w_vec,
            "{label}: weights mismatch vs mlx_quantize"
        );

        if check_bf16_raw {
            let shape = w.shape().unwrap();
            let k = *shape.as_ref().last().unwrap() as usize;
            let raw_u16 = w.to_uint16_native().unwrap();
            let mut raw_le = Vec::with_capacity(raw_u16.len() * 2);
            for bits in raw_u16 {
                raw_le.extend_from_slice(&bits.to_le_bytes());
            }
            let (raw_w, raw_s) =
                encode_bf16_rows_nvfp4(&raw_le, k).expect("encode_bf16_rows_nvfp4");
            assert_eq!(
                raw_s, ref_s_vec,
                "{label}: encode_bf16_rows_nvfp4 scales mismatch"
            );
            assert_eq!(
                raw_w, ref_w_vec,
                "{label}: encode_bf16_rows_nvfp4 weights mismatch"
            );
        }
    }

    // 1. Hand-crafted edge blocks (8 blocks of 16 = 128 cols, 1 row):
    //    block 0: all +0.0
    //    block 1: mixed +0.0 and -0.0
    //    block 2: tiny sub-scale values (amax / 6.0 rounds to E4M3 0x00), both signs
    //    block 3: E4M3 subnormal scale (amax = 6 * 3/512)
    //    block 4: exact E2M1 ties-to-even midpoints at scale = 1.0 (amax = 6.0)
    //    block 5: non-power-of-two E4M3 scale = 1.5 (amax = 9.0), testing v * (1/s) vs v / s
    //    block 6: scale saturation to E4M3 max 448.0 (0x7E)
    //    block 7: negative/positive large-dynamic-range mix
    let mut edge_f32: Vec<f32> = Vec::with_capacity(8 * 16);
    // block 0
    edge_f32.extend_from_slice(&[0.0f32; 16]);
    // block 1
    for i in 0..16 {
        edge_f32.push(if i % 2 == 0 { 0.0f32 } else { -0.0f32 });
    }
    // block 2: max = 1e-4 => 1e-4 / 6 = 1.67e-5 < 2^-10 => scale_byte = 0x00
    for i in 0..16 {
        let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
        edge_f32.push(sign * (1e-6f32 * (i as f32 + 1.0)));
    }
    // block 3: E4M3 subnormal scale (3/512)
    let sub_scale = 3.0f32 / 512.0;
    for i in 0..16 {
        let v = if i == 0 {
            6.0 * sub_scale
        } else {
            ((i as f32) - 7.5) * 0.5 * sub_scale
        };
        edge_f32.push(v);
    }
    // block 4: E2M1 midpoints at scale = 1.0
    edge_f32.extend_from_slice(&[
        6.0, -6.0, 5.0, -5.0, 3.5, -3.5, 2.5, -2.5, 1.75, -1.75, 1.25, -1.25, 0.75, -0.75, 0.25,
        -0.25,
    ]);
    // block 5: non-power-of-2 E4M3 scale = 1.5 (1.875 * (1/1.5) = 1.2500001 -> 0x3, whereas 1.875 / 1.5 = 1.25 -> 0x2)
    edge_f32.extend_from_slice(&[
        9.0, -9.0, 1.875, -1.875, 5.25, -5.25, 3.75, -3.75, 2.625, -2.625, 1.125, -1.125, 0.375,
        -0.375, 7.5, -7.5,
    ]);
    // block 6: saturating scale >= 448.0 * 6 = 2688.0 (within F16 max 65504)
    edge_f32.extend_from_slice(&[
        4000.0, -4000.0, 2240.0, -2240.0, 1568.0, -1568.0, 1120.0, -1120.0, 784.0, -784.0, 560.0,
        -560.0, 336.0, -336.0, 112.0, -112.0,
    ]);
    // block 7: mixed signs & sub-midpoint perturbations
    edge_f32.extend_from_slice(&[
        -12.0, 11.5, 8.25, -7.0, 4.75, -3.25, 2.125, -1.625, 0.875, -0.5, 0.125, -0.0625, 0.0,
        -0.0, 6.25, -9.5,
    ]);

    let edge_f32_arr = MxArray::from_float32(&edge_f32, &[1, 128]).unwrap();
    let edge_bf16_u16: Vec<u16> = edge_f32
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_bits())
        .collect();
    let edge_bf16_arr = MxArray::from_bfloat16(&edge_bf16_u16, &[1, 128]).unwrap();
    let edge_f16_u16: Vec<u16> = edge_f32
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    let edge_f16_arr = MxArray::from_float16(&edge_f16_u16, &[1, 128]).unwrap();

    assert_nvfp4_bit_exact("edge_bf16", &edge_bf16_arr, true);
    assert_nvfp4_bit_exact("edge_f16", &edge_f16_arr, false);
    assert_nvfp4_bit_exact("edge_f32", &edge_f32_arr, false);

    // 2. Large 2-D BF16 matrix (>= 64 KiB -> exercises multi-threaded std::thread::scope path)
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u16 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 24.0;
        half::bf16::from_f32(f).to_bits()
    };
    let big_2d_u16: Vec<u16> = (0..(256 * 256)).map(|_| next_u16()).collect();
    let big_2d_bf16 = MxArray::from_bfloat16(&big_2d_u16, &[256, 256]).unwrap();
    assert_nvfp4_bit_exact("big_2d_256x256_bf16", &big_2d_bf16, true);

    // 3. Large 3-D MoE expert stack [16, 64, 128] (256 KiB BF16 -> multi-threaded 3-D)
    let moe_u16: Vec<u16> = (0..(16 * 64 * 128)).map(|_| next_u16()).collect();
    let moe_bf16 = MxArray::from_bfloat16(&moe_u16, &[16, 64, 128]).unwrap();
    assert_nvfp4_bit_exact("moe_3d_16x64x128_bf16", &moe_bf16, true);

    // 4. End-to-end convert `quantize_weights` routing for mode="nvfp4"
    let mut weights = HashMap::new();
    weights.insert(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        big_2d_bf16.clone(),
    );
    let overrides =
        quantize_weights(&mut weights, 4, 16, "nvfp4", false).expect("quantize_weights(nvfp4)");
    assert!(
        overrides.is_empty(),
        "uniform nvfp4 layer should not emit non-default overrides: {overrides:?}"
    );
    assert!(!weights.contains_key("model.layers.0.mlp.gate_proj.biases"));
    let (ref_w, ref_s, _) = quantize_reference(&big_2d_bf16, 16, 4, "nvfp4");
    assert_eq!(
        weights["model.layers.0.mlp.gate_proj.weight"]
            .to_uint32()
            .unwrap()
            .to_vec(),
        ref_w.to_uint32().unwrap().to_vec()
    );
    assert_eq!(
        weights["model.layers.0.mlp.gate_proj.scales"]
            .to_uint8()
            .unwrap(),
        ref_s.to_uint8().unwrap()
    );
}

#[test]
fn mxfp8_quantize_3d_moe_and_multithreaded_parity() {
    use mlx_core::quant::mxfp8_weight::{encode_bf16_rows_mxfp8, quantize_mxfp8};

    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let (e, o, i) = (16usize, 64usize, 128usize);
    let mut bf16_u16 = Vec::with_capacity(e * o * i);
    let mut bf16_le = Vec::with_capacity(e * o * i * 2);
    for _ in 0..(e * o * i) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let val = (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 10.0;
        let bits = half::bf16::from_f32(val).to_bits();
        bf16_u16.push(bits);
        bf16_le.extend_from_slice(&bits.to_le_bytes());
    }

    let arr_bf16 = MxArray::from_bfloat16(&bf16_u16, &[e as i64, o as i64, i as i64]).unwrap();
    let (q_w, q_s) = quantize_mxfp8(&arr_bf16, "moe_3d_bf16").expect("quantize_mxfp8 3D BF16");
    assert_eq!(q_w.dtype().unwrap(), DType::Uint32);
    assert_eq!(q_s.dtype().unwrap(), DType::Uint8);
    assert_eq!(
        q_w.shape().unwrap().as_ref(),
        &[e as i64, o as i64, (i / 4) as i64]
    );
    assert_eq!(
        q_s.shape().unwrap().as_ref(),
        &[e as i64, o as i64, (i / 32) as i64]
    );

    let (ref_w, ref_s) = encode_bf16_rows_mxfp8(&bf16_le, i).expect("encode_bf16_rows_mxfp8");
    assert_eq!(q_w.to_uint32().unwrap().to_vec(), ref_w);
    assert_eq!(q_s.to_uint8().unwrap(), ref_s);

    // Same BF16-exact values represented as F32 and F16 must produce identical 3-D MXFP8 output.
    let vals_f32: Vec<f32> = bf16_u16
        .iter()
        .map(|&bits| f32::from_bits((bits as u32) << 16))
        .collect();
    let arr_f32 = MxArray::from_float32(&vals_f32, &[e as i64, o as i64, i as i64]).unwrap();
    let (q_w_f32, q_s_f32) = quantize_mxfp8(&arr_f32, "moe_3d_f32").expect("quantize_mxfp8 3D F32");
    assert_eq!(
        q_w_f32.shape().unwrap().as_ref(),
        &[e as i64, o as i64, (i / 4) as i64]
    );
    assert_eq!(
        q_s_f32.shape().unwrap().as_ref(),
        &[e as i64, o as i64, (i / 32) as i64]
    );
    assert_eq!(q_w_f32.to_uint32().unwrap().to_vec(), ref_w);
    assert_eq!(q_s_f32.to_uint8().unwrap(), ref_s);

    let vals_f16: Vec<u16> = vals_f32
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    let arr_f16 = MxArray::from_float16(&vals_f16, &[e as i64, o as i64, i as i64]).unwrap();
    let (q_w_f16, q_s_f16) = quantize_mxfp8(&arr_f16, "moe_3d_f16").expect("quantize_mxfp8 3D F16");
    assert_eq!(
        q_w_f16.shape().unwrap().as_ref(),
        &[e as i64, o as i64, (i / 4) as i64]
    );
    assert_eq!(
        q_s_f16.shape().unwrap().as_ref(),
        &[e as i64, o as i64, (i / 32) as i64]
    );
    // Every F16 value decoded back to F32 and quantized as F32 must match F16 bit-for-bit.
    let f16_as_f32: Vec<f32> = vals_f16
        .iter()
        .map(|&bits| half::f16::from_bits(bits).to_f32())
        .collect();
    let arr_f16_f32 = MxArray::from_float32(&f16_as_f32, &[e as i64, o as i64, i as i64]).unwrap();
    let (ref_w_f16, ref_s_f16) =
        quantize_mxfp8(&arr_f16_f32, "moe_3d_f16_ref").expect("quantize_mxfp8 3D F16 ref");
    assert_eq!(
        q_w_f16.to_uint32().unwrap().to_vec(),
        ref_w_f16.to_uint32().unwrap().to_vec()
    );
    assert_eq!(q_s_f16.to_uint8().unwrap(), ref_s_f16.to_uint8().unwrap());
}
