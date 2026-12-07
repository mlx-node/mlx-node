pub(crate) use mlx_core::models::qwen3_5::dflash2::loader::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{LinearProj, QuantizedLinear};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::DFlash2Model;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::compiled::CompiledDraft;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::config::{
    DFlash2Config, DraftExecutionPolicy, RawConfig,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::layers::{
    DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::selector::CandidateSelector;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Embedding, Linear, RMSNorm, RoPE};
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::safetensors::{SafeTensorsFile, TensorInfo, load_safetensors_lazy};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use std::collections::HashMap;
#[allow(unused_imports)]
pub(crate) use std::fs;
#[allow(unused_imports)]
pub(crate) use std::path::{Path, PathBuf};

mod tests {
    use super::*;

    #[test]
    fn dflash2_resident_bytes_reads_header_dtypes_for_f32_codebooks() {
        let dir = std::env::temp_dir().join(format!(
            "mlx-dflash2-header-dtypes-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 1024,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 1,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10_000, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 512
        });
        fs::write(dir.join("config.json"), json.to_string()).unwrap();
        let config = read_dflash2_config(&dir).unwrap();

        let mut tensors = HashMap::new();
        for (name, shape) in expected_tensor_shapes(&config) {
            let dtype = if name == "candidate_selector.predecessor_codebook"
                || name == "candidate_selector.successor_codebook"
            {
                DType::Float32
            } else {
                DType::BFloat16
            };
            let array = MxArray::random_normal(&shape, 0.0, 0.02, Some(dtype)).unwrap();
            tensors.insert(name, array);
        }
        mlx_core::utils::safetensors::save_safetensors(
            dir.join("model.safetensors"),
            &mut tensors,
            None,
        )
        .unwrap();

        let estimated = dflash2_resident_bytes(&dir, &config).unwrap();
        let (loaded, loaded_bytes) = load_dflash2(&dir).unwrap();
        assert_eq!(loaded.weight_bytes, loaded_bytes);
        assert_eq!(
            estimated, loaded_bytes,
            "header-derived dflash2_resident_bytes must match load_dflash2 exactly for BF16 projections + F32 codebooks"
        );

        // Verify F32 codebooks were NOT undercounted at BF16 (2 B/elem):
        // adding an F32 sidecar mask_embedding must also match `load_dflash2` exactly.
        let extra_f32_codebook_bytes = (2 * config.vocab_size * config.selector_rank * 2) as u64;
        let bf16_codebook_dir =
            std::env::temp_dir().join(format!("mlx-dflash2-header-bf16-{}", uuid::Uuid::new_v4()));
        mlx_core::models::qwen3_5::dflash2::test_helpers::write_test_checkpoint(
            &bf16_codebook_dir,
            &json,
        )
        .unwrap();
        let estimated_bf16 = dflash2_resident_bytes(&bf16_codebook_dir, &config).unwrap();
        assert_eq!(
            estimated - estimated_bf16,
            extra_f32_codebook_bytes,
            "F32 codebooks must add exact +2 B/elem over BF16 codebooks"
        );

        let mut sidecar = HashMap::new();
        sidecar.insert(
            MASK_EMBEDDING_KEY.to_string(),
            MxArray::random_normal(
                &[config.hidden_size as i64],
                0.0,
                0.02,
                Some(DType::Float32),
            )
            .unwrap(),
        );
        mlx_core::utils::safetensors::save_safetensors(
            dir.join("mask_embedding.safetensors"),
            &mut sidecar,
            None,
        )
        .unwrap();
        let estimated_with_mask = dflash2_resident_bytes(&dir, &config).unwrap();
        let (_loaded_mask, loaded_mask_bytes) = load_dflash2(&dir).unwrap();
        assert_eq!(
            estimated_with_mask, loaded_mask_bytes,
            "F32 sidecar mask_embedding must match load_dflash2 exactly"
        );
        assert_eq!(
            estimated_with_mask - estimated,
            (config.hidden_size * 4) as u64
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&bf16_codebook_dir);
    }
}
