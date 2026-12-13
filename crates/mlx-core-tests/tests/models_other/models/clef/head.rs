use std::collections::HashMap;
use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::clef::encoding::{EncodedQuestion, EncodedRecord};
use mlx_core::models::clef::head::{HeadConfig, JointHead};
use mlx_core::models::quantized_linear::LinearProj;

mod tests {
    use super::*;

    #[test]
    fn joint_head_matches_independent_pytorch_fixture() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../__test__/fixtures/clef");
        let head = JointHead::load(&root, 8).unwrap();
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("head.json")).unwrap())
                .unwrap();
        let array = |name: &str, shape: &[i64]| {
            let data: Vec<f32> = fixture[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let record = EncodedRecord {
            input_ids: (0..24).collect(),
            questions: vec![
                EncodedQuestion {
                    id: "10".into(),
                    kind: 1,
                    span: (1, 3),
                    option_spans: vec![(3, 5), (5, 7)],
                    option_ids: vec!["a".into(), "b".into()],
                },
                EncodedQuestion {
                    id: "2".into(),
                    kind: 2,
                    span: (7, 9),
                    option_spans: vec![(9, 11), (11, 13), (13, 15)],
                    option_ids: vec!["0".into(), "1".into(), "2".into()],
                },
                EncodedQuestion {
                    id: "flag".into(),
                    kind: 0,
                    span: (15, 17),
                    option_spans: vec![(17, 19), (19, 21)],
                    option_ids: vec!["true".into(), "false".into()],
                },
            ],
        };
        let output_proj = LinearProj::Standard(
            mlx_core::nn::Linear::from_weights(&array("output", &[32, 8]), None).unwrap(),
        );
        let actual = head
            .forward(&array("hidden", &[1, 24, 8]), &record, &output_proj)
            .unwrap();
        let max_error = actual
            .iter()
            .enumerate()
            .flat_map(|(q, values)| values.iter().enumerate().map(move |(i, &v)| (q, i, v)))
            .map(|(q, i, v)| (v - fixture["probabilities"][q][i].as_f64().unwrap()).abs())
            .fold(0.0f64, f64::max);
        eprintln!("CLEF Metal probability max absolute error: {max_error}");
        assert!(max_error < 1e-4, "Metal head drift: {max_error}");
        assert!(JointHead::load(&root, 16).is_err());
        let mut weights = mlx_core::utils::safetensors::load_safetensors_lazy(
            root.join("joint_head.safetensors"),
        )
        .unwrap();
        weights.remove("layers.0.norm1.bias");
        let config = serde_json::from_str(
            &std::fs::read_to_string(root.join("joint_head_config.json")).unwrap(),
        )
        .unwrap();
        assert!(JointHead::from_weights(config, weights, 8).is_err());
    }

    #[test]
    fn mixed_f32_f16_head_unifies_to_bf16_on_cuda_and_matches_reference() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../__test__/fixtures/clef");
        let ref_head = JointHead::load(&root, 8).unwrap();
        let config: HeadConfig = serde_json::from_str(
            &std::fs::read_to_string(root.join("joint_head_config.json")).unwrap(),
        )
        .unwrap();
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("head.json")).unwrap())
                .unwrap();
        let array = |name: &str, shape: &[i64]| {
            let data: Vec<f32> = fixture[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let fp32_weights = mlx_core::utils::safetensors::load_safetensors_lazy(
            root.join("joint_head.safetensors"),
        )
        .unwrap();
        // Mirror GGUF `extract_clef_head_assets`: 2D linear/attention weights
        // decode to Float16 while 1D norms/biases and 0D scalars stay Float32.
        let mut mixed_weights: HashMap<String, MxArray> =
            HashMap::with_capacity(fp32_weights.len());
        for (name, tensor) in fp32_weights {
            let converted = if tensor.ndim().unwrap() == 2 && name != "type_embedding.weight" {
                tensor.astype(DType::Float16).unwrap()
            } else {
                tensor
            };
            mixed_weights.insert(name, converted);
        }
        let mixed_head = JointHead::from_weights(config, mixed_weights, 8).unwrap();

        // All-Float32 checkpoints must remain untouched even on CUDA, and
        // `self_attn` must only bake `in_proj_t` (not unused cross-attn slices).
        assert_eq!(
            ref_head.w("hidden_norm.weight").dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            ref_head.d("memory_projection.weight_t").dtype().unwrap(),
            DType::Float32
        );
        assert_eq!(
            ref_head.d("layers.0.self_attn.in_proj_t").dtype().unwrap(),
            DType::Float32
        );
        assert!(
            !ref_head.derived.contains_key("layers.0.self_attn.q"),
            "self_attn should not bake unused cross-attention q/kv slices"
        );

        if mlx_core::accelerator::cuda_ops_available() {
            for (name, tensor) in &mixed_head.weights {
                assert_eq!(
                    tensor.dtype().unwrap(),
                    DType::BFloat16,
                    "expected unified BFloat16 weight on CUDA for {name}"
                );
            }
            for (name, tensor) in &mixed_head.derived {
                assert_eq!(
                    tensor.dtype().unwrap(),
                    DType::BFloat16,
                    "expected unified BFloat16 derived tensor on CUDA for {name}"
                );
            }
        }

        let record = EncodedRecord {
            input_ids: (0..24).collect(),
            questions: vec![
                EncodedQuestion {
                    id: "10".into(),
                    kind: 1,
                    span: (1, 3),
                    option_spans: vec![(3, 5), (5, 7)],
                    option_ids: vec!["a".into(), "b".into()],
                },
                EncodedQuestion {
                    id: "2".into(),
                    kind: 2,
                    span: (7, 9),
                    option_spans: vec![(9, 11), (11, 13), (13, 15)],
                    option_ids: vec!["0".into(), "1".into(), "2".into()],
                },
                EncodedQuestion {
                    id: "flag".into(),
                    kind: 0,
                    span: (15, 17),
                    option_spans: vec![(17, 19), (19, 21)],
                    option_ids: vec!["true".into(), "false".into()],
                },
            ],
        };
        let hidden = array("hidden", &[1, 24, 8]);
        let output_proj = LinearProj::Standard(
            mlx_core::nn::Linear::from_weights(&array("output", &[32, 8]), None).unwrap(),
        );
        let expected = ref_head.forward(&hidden, &record, &output_proj).unwrap();
        let actual = mixed_head.forward(&hidden, &record, &output_proj).unwrap();
        let max_error = actual
            .iter()
            .zip(&expected)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_error < 5e-3,
            "mixed F32+F16 head drifted from FP32 reference: max_error={max_error}"
        );
        let hidden_bf16 = hidden.astype(DType::BFloat16).unwrap();
        let actual_bf16 = mixed_head
            .forward(&hidden_bf16, &record, &output_proj)
            .unwrap();
        let max_error_bf16 = actual_bf16
            .iter()
            .zip(&expected)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_error_bf16 < 5e-3,
            "mixed F32+F16 head with BF16 hidden drifted from FP32 reference: max_error={max_error_bf16}"
        );
    }

    #[test]
    fn gelu_exact_preserves_floating_dtype_and_matches_reference() {
        let vals: Vec<f32> = (-20..=20).map(|i| i as f32 * 0.25).collect();
        let x_f32 = MxArray::from_float32(&vals, &[vals.len() as i64]).unwrap();
        let ref_out = JointHead::gelu_exact(&x_f32).unwrap();
        assert_eq!(ref_out.dtype().unwrap(), DType::Float32);
        let ref_vals = ref_out.to_float32().unwrap();
        for (dtype, tol) in [(DType::Float16, 2e-2_f32), (DType::BFloat16, 5e-2_f32)] {
            let x = x_f32.astype(dtype).unwrap();
            let y = JointHead::gelu_exact(&x).unwrap();
            assert_eq!(y.dtype().unwrap(), dtype, "gelu_exact changed {dtype:?}");
            let got = y.astype(DType::Float32).unwrap().to_float32().unwrap();
            let max_err = got
                .iter()
                .zip(ref_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < tol,
                "gelu_exact drift for {dtype:?}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn span_means_compacted_path_matches_full_cumsum() {
        // Long sequence (T = 256, H = 16) where sparse spans cover well under
        // half of T (triggering the compacted take + cumsum path), including
        // non-contiguous, out-of-order, single-token, and overlapping spans.
        let t = 256usize;
        let h = 16usize;
        let data: Vec<f32> = (0..t * h)
            .map(|i| {
                let row = (i / h) as f32;
                let col = (i % h) as f32;
                (row * 0.13 + col * 0.37).sin() * 2.5 + (row * 0.07 - col * 0.19).cos() * 0.75
            })
            .collect();
        let x_f32 = MxArray::from_float32(&data, &[t as i64, h as i64]).unwrap();
        let spans: Vec<(usize, usize)> = vec![
            (3, 8),     // early span
            (5, 11),    // overlaps (3, 8)
            (120, 121), // single-token span
            (240, 255), // near-end span (where full cumsum accumulates 255 rows)
            (10, 15),   // out-of-order, overlaps (5, 11)
            (200, 212), // non-contiguous mid-late span
        ];
        let total_len: usize = spans.iter().map(|&(s, e)| e - s).sum();
        assert!(total_len * 2 < t, "test must exercise the compacted path");

        // FP32 input -> FP32 output must match full cumsum within < 1e-5.
        let full_f32_ref = JointHead::span_means_from_cumsum(
            &JointHead::span_cumsum(&x_f32).unwrap(),
            DType::Float32,
            &spans,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        let compact_f32_arr = JointHead::span_means(&x_f32, DType::Float32, &spans).unwrap();
        assert_eq!(compact_f32_arr.dtype().unwrap(), DType::Float32);
        assert_eq!(
            compact_f32_arr.shape().unwrap().as_ref(),
            &[spans.len() as i64, h as i64]
        );
        let compact_f32 = compact_f32_arr.to_float32().unwrap();
        let f32_err = compact_f32
            .iter()
            .zip(full_f32_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            f32_err < 1e-5,
            "compacted span_means (FP32) drifted from full cumsum: max_err={f32_err}"
        );

        // BF16 input -> FP32 output (no BF16 output quantization noise) must also
        // match full cumsum within < 1e-5, and BF16 output must preserve dtype/shape.
        let x_bf16 = x_f32.astype(DType::BFloat16).unwrap();
        let full_bf16_f32 = JointHead::span_means_from_cumsum(
            &JointHead::span_cumsum(&x_bf16).unwrap(),
            DType::Float32,
            &spans,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        let compact_bf16_f32 = JointHead::span_means(&x_bf16, DType::Float32, &spans)
            .unwrap()
            .to_float32()
            .unwrap();
        let bf16_f32_err = compact_bf16_f32
            .iter()
            .zip(full_bf16_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bf16_f32_err < 1e-5,
            "compacted span_means (BF16 -> FP32) drifted from full cumsum: max_err={bf16_f32_err}"
        );
        let compact_bf16 = JointHead::span_means(&x_bf16, DType::BFloat16, &spans).unwrap();
        assert_eq!(compact_bf16.dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            compact_bf16.shape().unwrap().as_ref(),
            &[spans.len() as i64, h as i64]
        );

        // Dense coverage (total_len * 2 >= t) exercises the direct cumsum path.
        let dense_spans = vec![(0, 140), (120, 256)];
        let dense_total: usize = dense_spans.iter().map(|&(s, e)| e - s).sum();
        assert!(dense_total * 2 >= t);
        let dense_expected = JointHead::span_means_from_cumsum(
            &JointHead::span_cumsum(&x_f32).unwrap(),
            DType::Float32,
            &dense_spans,
        )
        .unwrap()
        .to_float32()
        .unwrap();
        let dense_actual = JointHead::span_means(&x_f32, DType::Float32, &dense_spans)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(dense_actual.as_ref(), dense_expected.as_ref());

        // Out-of-bounds or inverted spans must fail cleanly.
        assert!(JointHead::span_means(&x_f32, DType::Float32, &[(10, 5)]).is_err());
        assert!(JointHead::span_means(&x_f32, DType::Float32, &[(0, t + 1)]).is_err());
    }

    #[test]
    fn bake_derived_drops_duplicate_2d_raw_weights_and_deduplicates_option_lookup() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../__test__/fixtures/clef");
        let raw_weights = mlx_core::utils::safetensors::load_safetensors_lazy(
            root.join("joint_head.safetensors"),
        )
        .unwrap();
        let raw_total_bytes: u64 = raw_weights.values().map(|a| a.nbytes() as u64).sum();
        let head = JointHead::load(&root, 8).unwrap();

        // Baked 2D linear/attention weights and split cross-attention biases
        // must no longer be retained in `head.weights`.
        assert!(!head.weights.contains_key("memory_projection.weight"));
        assert!(
            !head
                .weights
                .contains_key("layers.0.self_attn.in_proj_weight")
        );
        assert!(
            !head
                .weights
                .contains_key("evidence_layers.0.attention.in_proj_weight")
        );
        assert!(
            !head
                .weights
                .contains_key("evidence_layers.0.attention.in_proj_bias")
        );
        // Active 1D norms/biases, self-attn bias, and type embeddings stay live.
        assert!(head.weights.contains_key("hidden_norm.weight"));
        assert!(head.weights.contains_key("type_embedding.weight"));
        assert!(head.weights.contains_key("layers.0.self_attn.in_proj_bias"));
        // With duplicate 2D raw tensors dropped, total `nbytes()` stays close
        // to the original checkpoint size (plus tiny baked scalars), well under
        // the old 2x raw+derived double-count.
        assert!(
            head.nbytes() < raw_total_bytes + 64,
            "expected baked JointHead nbytes ({}) to avoid doubling raw size ({})",
            head.nbytes(),
            raw_total_bytes
        );

        // Verify `group_mean_embeds` deduplicates repeated option token IDs
        // while returning identical probabilities to a non-deduplicated lookup.
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("head.json")).unwrap())
                .unwrap();
        let array = |name: &str, shape: &[i64]| {
            let data: Vec<f32> = fixture[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let hidden = array("hidden", &[1, 24, 8]);
        let output = array("output", &[32, 8]);
        // Repeat the same option token IDs across 4 options (16 tokens total, only 4 unique).
        let repeated_ids = vec![
            0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9,
        ];
        let record = EncodedRecord {
            input_ids: repeated_ids,
            questions: vec![
                EncodedQuestion {
                    id: "q1".into(),
                    kind: 0,
                    span: (1, 4),
                    option_spans: vec![(4, 8), (8, 12)],
                    option_ids: vec!["true".into(), "false".into()],
                },
                EncodedQuestion {
                    id: "q2".into(),
                    kind: 0,
                    span: (1, 4),
                    option_spans: vec![(12, 16), (16, 20)],
                    option_ids: vec!["true".into(), "false".into()],
                },
            ],
        };
        let mut requested_len = 0usize;
        let actual = head
            .forward_with_rows(&hidden, &record, |ids| {
                requested_len = ids.len();
                let idx = MxArray::from_uint32(ids, &[ids.len() as i64])?;
                output.take(&idx, 0)
            })
            .unwrap();
        assert_eq!(
            requested_len, 4,
            "expected 16 repeated option tokens to deduplicate to 4 unique IDs"
        );
        // Compare against `LinearProj` (exact same math via `forward`).
        let output_proj =
            LinearProj::Standard(mlx_core::nn::Linear::from_weights(&output, None).unwrap());
        let expected = head.forward(&hidden, &record, &output_proj).unwrap();
        assert_eq!(actual, expected);
    }
}
