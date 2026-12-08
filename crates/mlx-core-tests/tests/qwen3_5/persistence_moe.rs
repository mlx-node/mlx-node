pub(crate) use mlx_core::models::qwen3_5::persistence_moe::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::cold_tier::{CheckpointFiles, CheckpointLoadGuard};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::checkpoint_source::CheckpointSource;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::mtp_drafter::{DrafterBodyVariant, MTP_MOE_LAYER_LINEAR_SUFFIXES};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::paged_config::PagedCacheConfig;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quant_dispatch::PlainFp8Residency;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quant_dispatch::{
    default_per_layer_quant, has_kquant_mode, has_sym8_mode, parse_quant_settings,
    select_quantization_block,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, PerLayerMode, PerLayerQuant,
    is_quantized_checkpoint,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::model::{Qwen35Inner, qwen35_dense_vision_active};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::mtp::Qwen3_5MTPModule;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::persistence::{
    MTP_LAYER_LINEAR_SUFFIXES, apply_weights_inner_with_residency,
    augment_mtplx_mtp_quantization_with_suffixes, embedding_compute_dtype, merge_split_projections,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5_moe::config::Qwen3_5MoeConfig;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5_moe::model::Qwen3_5MoeModel;
#[allow(unused_imports)]
pub(crate) use mlx_core::tokenizer::Qwen3Tokenizer;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf_import::PreloadInput;
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::encoder::QwenVisionEncoder;
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::qwen::processing::QwenImageProcessor;
#[allow(unused_imports)]
pub(crate) use serde_json::Value;
#[allow(unused_imports)]
pub(crate) use std::collections::HashMap;
#[allow(unused_imports)]
pub(crate) use std::fs;
#[allow(unused_imports)]
pub(crate) use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub(crate) use std::sync::Arc;

#[path = "persistence_moe_tests.rs"]
mod persistence_moe_tests;

mod outer_scale_tests {
    use super::*;

    #[test]
    fn normalize_moe_weight_map_preserves_outer_scales_on_fused_and_down_proj() {
        let mut params = HashMap::new();
        // Fused gate_up_proj with [E] .scale, .global_scale, .weight_scale_2 + weight [E, 4, 8]
        params.insert(
            "layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            MxArray::zeros(&[2, 4, 8], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.mlp.experts.gate_up_proj.scale".to_string(),
            MxArray::from_float32(&[0.5, 1.5], &[2]).unwrap(),
        );
        params.insert(
            "layers.0.mlp.experts.gate_up_proj.global_scale".to_string(),
            MxArray::from_float32(&[10.0, 20.0], &[2]).unwrap(),
        );
        params.insert(
            "layers.0.mlp.experts.down_proj.weight".to_string(),
            MxArray::zeros(&[2, 8, 2], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "layers.0.mlp.experts.down_proj.scale".to_string(),
            MxArray::from_float32(&[0.25, 0.75], &[2]).unwrap(),
        );
        params.insert(
            "layers.0.mlp.experts.down_proj.weight_scale_2".to_string(),
            MxArray::from_float32(&[0.125, 0.375], &[2]).unwrap(),
        );

        let out = normalize_moe_weight_map(params, false, false, false, 2).unwrap();
        assert!(out.contains_key("layers.0.mlp.switch_mlp.gate_proj.weight"));
        assert!(out.contains_key("layers.0.mlp.switch_mlp.up_proj.weight"));
        assert_eq!(
            out["layers.0.mlp.switch_mlp.gate_proj.scale"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[0.5f32, 1.5]
        );
        assert_eq!(
            out["layers.0.mlp.switch_mlp.up_proj.scale"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[0.5f32, 1.5]
        );
        assert_eq!(
            out["layers.0.mlp.switch_mlp.gate_proj.global_scale"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[10.0f32, 20.0]
        );
        assert_eq!(
            out["layers.0.mlp.switch_mlp.up_proj.global_scale"]
                .to_float32()
                .unwrap()
                .as_ref(),
            &[10.0f32, 20.0]
        );
        assert!(out.contains_key("layers.0.mlp.switch_mlp.down_proj.scale"));
        assert!(out.contains_key("layers.0.mlp.switch_mlp.down_proj.weight_scale_2"));
        assert!(!out.contains_key("layers.0.mlp.switch_mlp.down_proj.scale.weight"));
    }

    #[test]
    fn merge_split_projections_keeps_scaled_nvfp4_gdn_projections_split() {
        let mut params = HashMap::new();
        for (name, rows) in [
            ("layers.0.linear_attn.in_proj_qkv", 16i64),
            ("layers.0.linear_attn.in_proj_z", 8i64),
            ("layers.0.linear_attn.in_proj_b", 4i64),
            ("layers.0.linear_attn.in_proj_a", 4i64),
        ] {
            params.insert(
                format!("{name}.weight"),
                MxArray::zeros(&[rows, 8], Some(DType::Uint32)).unwrap(),
            );
            params.insert(
                format!("{name}.scales"),
                MxArray::zeros(&[rows, 4], Some(DType::Uint8)).unwrap(),
            );
        }
        params.insert(
            "layers.0.linear_attn.in_proj_qkv.global_scale".to_string(),
            MxArray::from_float32(&[2688.0], &[1]).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.in_proj_z.global_scale".to_string(),
            MxArray::from_float32(&[5376.0], &[1]).unwrap(),
        );
        params.insert(
            "layers.0.linear_attn.in_proj_b.weight_scale_2".to_string(),
            MxArray::from_float32(&[0.5], &[1]).unwrap(),
        );

        let plq = HashMap::new();
        super::merge_split_projections(&mut params, &plq).unwrap();

        // Both pairs MUST stay split so neither outer scale is orphaned/dropped!
        assert!(!params.contains_key("layers.0.linear_attn.in_proj_qkvz.weight"));
        assert!(!params.contains_key("layers.0.linear_attn.in_proj_ba.weight"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_qkv.weight"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_qkv.global_scale"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_z.weight"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_z.global_scale"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_b.weight"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_b.weight_scale_2"));
        assert!(params.contains_key("layers.0.linear_attn.in_proj_a.weight"));
    }
}
