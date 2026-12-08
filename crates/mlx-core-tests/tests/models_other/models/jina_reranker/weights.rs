use std::collections::HashMap;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::jina_reranker::weights::{Weights, canonical_key};
use mlx_core::models::quant_dispatch::{KQuantLayout, PerLayerMode, PerLayerQuant};

mod tests {
    use super::*;

    #[test]
    fn conflicting_quantization_aliases_fail_before_tensor_validation() {
        let raw = serde_json::json!({"quantization": {
            "bits": 4, "group_size": 64,
            "model.layers.0.self_attn.q_proj": {"bits": 4, "group_size": 64},
            "layers.0.self_attn.q_proj": {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        }});
        let error = Weights::from_tensors(HashMap::new(), &raw).err().unwrap();
        assert!(error.reason.contains("duplicate quantization declaration"));
    }

    #[test]
    fn unsupported_quantization_declarations_fail_even_without_packed_tensors() {
        for quantization in [
            serde_json::json!({"mode":"mxfp8","bits":8,"group_size":32}),
            serde_json::json!({"mode":"affine","bits":8,"group_size":64}),
            serde_json::json!({"projector.0":{"mode":"mxfp8","bits":8,"group_size":32}}),
            serde_json::json!({"projector.0":false}),
            serde_json::json!({"projector.0":{}}),
        ] {
            assert!(
                Weights::from_tensors(
                    HashMap::new(),
                    &serde_json::json!({"quantization": quantization})
                )
                .is_err()
            );
        }
    }

    #[test]
    fn unused_lm_head_override_is_not_a_ranking_quantization_declaration() {
        let weights = Weights::from_tensors(
            HashMap::new(),
            &serde_json::json!({"quantization":{
                "mode":"affine", "bits":4, "group_size":64,
                "model.lm_head":{"mode":"mxfp8","bits":8,"group_size":32}
            }}),
        )
        .unwrap();
        assert!(weights.overrides.is_empty());
    }

    fn fixture() -> Weights {
        Weights {
            tensors: HashMap::new(),
            overrides: HashMap::new(),
            default: PerLayerQuant {
                bits: 4,
                group_size: 32,
                mode: PerLayerMode::Affine,
                input_amax: None,
                layout: KQuantLayout::RowMajor,
            },
            has_quant_config: true,
        }
    }

    #[test]
    fn missing_dense_and_incomplete_packed_weights_fail_before_dispatch() {
        let mut w = fixture();
        assert!(w.linear("q", 32, 32).is_err());
        w.tensors.insert(
            "q.weight".into(),
            MxArray::ones(&[32, 4], Some(DType::Uint32)).unwrap(),
        );
        assert!(w.linear("q", 32, 32).is_err());
        w.tensors.insert(
            "q.scales".into(),
            MxArray::ones(&[32, 1], Some(DType::BFloat16)).unwrap(),
        );
        assert!(w.linear("q", 32, 32).is_err());
        w.tensors.insert(
            "q.biases".into(),
            MxArray::ones(&[32, 2], Some(DType::BFloat16)).unwrap(),
        );
        assert!(w.linear("q", 32, 32).is_err());
        w.tensors.insert(
            "q.biases".into(),
            MxArray::ones(&[32, 1], Some(DType::BFloat16)).unwrap(),
        );
        assert!(w.linear("q", 32, 32).unwrap().is_quantized());
        w.has_quant_config = false;
        assert!(w.linear("q", 32, 32).is_err());
    }

    #[test]
    fn projector_aliases_preserve_quantization_sidecars() {
        assert_eq!(
            canonical_key("projector.layers.0.scales"),
            "projector.0.scales"
        );
        assert_eq!(canonical_key("linear2.weight"), "projector.2.weight");
        assert_eq!(
            canonical_key("model.layers.3.self_attn.q_proj.weight"),
            "layers.3.self_attn.q_proj.weight"
        );
    }
}
