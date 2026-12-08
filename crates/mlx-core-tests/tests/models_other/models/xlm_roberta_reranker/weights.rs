use std::collections::HashMap;

use mlx_core::array::MxArray;
use mlx_core::models::quant_dispatch::{KQuantLayout, PerLayerMode, PerLayerQuant};
use mlx_core::models::xlm_roberta_reranker::weights::Weights;

mod tests {
    use super::*;

    #[test]
    fn unsupported_declarations_are_rejected_without_packed_tensors() {
        for quantization in [
            serde_json::json!({"mode":"mxfp8","bits":8,"group_size":32}),
            serde_json::json!({"mode":"affine","bits":8,"group_size":64}),
            serde_json::json!({"classifier.dense":{"mode":"mxfp8","bits":8,"group_size":32}}),
            serde_json::json!({"classifier.dense":{}}),
            serde_json::json!({"classifier.dense":false}),
            serde_json::json!({"roberta.embeddings.word_embeddings":{}}),
            serde_json::json!({"roberta.encoder.layer.0.attention.self.query":false}),
        ] {
            assert!(
                Weights::from_tensors(
                    HashMap::new(),
                    &serde_json::json!({"quantization":quantization})
                )
                .is_err()
            );
        }
        for quantization in [
            serde_json::json!({"mode":"affine","bits":4,"group_size":64}),
            serde_json::json!({"mode":"mxfp4","bits":4,"group_size":32}),
        ] {
            assert!(
                Weights::from_tensors(
                    HashMap::new(),
                    &serde_json::json!({"quantization":quantization})
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn packed_linear_keeps_additive_bias_including_single_output_head() {
        for mode in [PerLayerMode::Affine, PerLayerMode::Mxfp4] {
            for rows in [1, 64] {
                let name = if mode == PerLayerMode::Affine {
                    "affine"
                } else {
                    "mxfp4"
                };
                let data: Vec<f32> = (0..rows * 64)
                    .map(|i| ((i % 31) as f32 - 15.0) * 0.01)
                    .collect();
                let dense = MxArray::from_float32(&data, &[rows, 64]).unwrap();
                let mut q = std::ptr::null_mut();
                let mut s = std::ptr::null_mut();
                let mut b = std::ptr::null_mut();
                let mode_c = std::ffi::CString::new(name).unwrap();
                assert!(unsafe {
                    mlx_sys::mlx_quantize(
                        dense.as_raw_ptr(),
                        32,
                        4,
                        mode_c.as_ptr(),
                        &mut q,
                        &mut s,
                        &mut b,
                    )
                });
                let mut tensors = HashMap::new();
                tensors.insert(
                    "classifier.out_proj.weight".into(),
                    MxArray::from_handle(q, "q").unwrap(),
                );
                tensors.insert(
                    "classifier.out_proj.scales".into(),
                    MxArray::from_handle(s, "s").unwrap(),
                );
                if !b.is_null() {
                    tensors.insert(
                        "classifier.out_proj.biases".into(),
                        MxArray::from_handle(b, "b").unwrap(),
                    );
                }
                let bias = MxArray::from_float32(
                    &(0..rows).map(|i| 0.2 + i as f32 * 0.03).collect::<Vec<_>>(),
                    &[rows],
                )
                .unwrap();
                tensors.insert("classifier.out_proj.bias".into(), bias.clone());
                let weights = Weights {
                    tensors,
                    overrides: HashMap::new(),
                    default: PerLayerQuant {
                        bits: 4,
                        group_size: 32,
                        mode,
                        input_amax: None,
                        layout: KQuantLayout::RowMajor,
                    },
                    has_quant_config: true,
                };
                let projection = weights.linear("classifier.out_proj", rows, 64).unwrap();
                let x = MxArray::from_float32(
                    &(0..128).map(|i| (i % 13) as f32 * 0.02).collect::<Vec<_>>(),
                    &[2, 64],
                )
                .unwrap();
                let w = projection
                    .take_dequantized_rows(&(0..rows as u32).collect::<Vec<_>>())
                    .unwrap();
                let expected = x
                    .matmul(&w.transpose(Some(&[1, 0])).unwrap())
                    .unwrap()
                    .add(&bias)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let actual = projection.forward(&x).unwrap().to_float32().unwrap();
                for (a, b) in actual.iter().zip(expected.iter()) {
                    assert!((a - b).abs() < 1e-4, "{name} bias lost: {a} != {b}");
                }
            }
        }
    }
}
