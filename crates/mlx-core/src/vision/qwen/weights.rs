//! Load the shared Qwen vision tower from normalized tensors.
use super::encoder::{QwenVisionConfig, QwenVisionEncoder};
use crate::array::MxArray;
use crate::nn::LayerNorm;
use crate::vision::encoder::{VisionAttention, VisionEncoderLayer, VisionMLP};
use crate::vision::projector::SpatialProjector;
use napi::{Error, Result};
use serde_json::Value;
use std::collections::HashMap;
use tracing::info;

/// Parse vision config from JSON.
pub(crate) fn parse_vision_config(raw: &Value) -> QwenVisionConfig {
    let vision_cfg = raw.get("vision_config");

    let get = |key: &str, default: i32| -> i32 {
        vision_cfg
            .and_then(|v| v[key].as_i64())
            .unwrap_or(default as i64) as i32
    };

    QwenVisionConfig {
        hidden_size: get("hidden_size", 1152),
        intermediate_size: get("intermediate_size", 4304),
        num_heads: get("num_heads", 16),
        num_layers: vision_cfg
            .and_then(|v| {
                v["depth"]
                    .as_i64()
                    .or_else(|| v["num_hidden_layers"].as_i64())
            })
            .unwrap_or(27) as i32,
        patch_size: get("patch_size", 16),
        spatial_merge_size: get("spatial_merge_size", 2),
        image_size: get("image_size", 768),
        out_hidden_size: get("out_hidden_size", 4096),
    }
}

/// Collapse a 5D Conv3d patch-embed weight into a 2D MLX Conv2d kernel
/// `[out, kH, kW, in]` by summing over the temporal axis (`kD`).
///
/// Supports both:
/// - MLX NDHWC layout `[out, kD, kH, kW, in]` (sum axis 1), and
/// - PyTorch / HuggingFace NCDHW layout `[out, in, kD, kH, kW]` (transpose to
///   NDHWC first, then sum axis 1).
///
/// The image processor duplicates the static frame across the temporal axis, so
/// the effective 2D kernel is the sum of the temporal slices (matches mlx-vlm
/// `qwen3_vl/vision.py`). Summing all `kD` slices keeps this robust if `kD != 2`.
pub fn collapse_patch_embed_conv3d(pe_weight: &MxArray) -> Result<MxArray> {
    let shape = pe_weight.shape()?;
    let ndhwc = if shape.len() == 5 && shape[1] == 3 && shape[4] != 3 {
        pe_weight.transpose(Some(&[0, 2, 3, 4, 1]))?
    } else {
        pe_weight.clone()
    };
    ndhwc.sum(Some(&[1]), None)
}

/// Load vision encoder weights from params.
pub fn load_vision_weights(
    encoder: &mut QwenVisionEncoder,
    params: &HashMap<String, MxArray>,
    config: &QwenVisionConfig,
) -> Result<()> {
    let get = |key: &str| -> Result<&MxArray> {
        params
            .get(key)
            .ok_or_else(|| Error::from_reason(format!("Missing vision weight: {}", key)))
    };

    let get_opt = |key: &str| -> Option<&MxArray> { params.get(key) };

    // Patch embedding is the required load anchor: the encoder constructor
    // starts with a zero-valued placeholder, so silently accepting a missing
    // projection would install an image-blind tower. Check the already
    // normalized key used by both dense and MoE loaders. Keep both supported
    // checkpoint layouts: 4D Conv2d [out, kH, kW, in] and 5D Conv3d
    // [out, kD, kH, kW, in]. For Conv3d, the static frame is duplicated across
    // the temporal axis, so the effective 2D kernel is the sum of its slices.
    let pe_weight = get("patch_embed.proj.weight")?;
    let pe_bias = get_opt("patch_embed.proj.bias");
    let ndim = pe_weight.ndim()?;
    if ndim == 5 {
        let conv2d_weight = collapse_patch_embed_conv3d(pe_weight)?;
        encoder.set_patch_embed(&conv2d_weight, pe_bias)?;
    } else if let Some(pe_weight_1) = get_opt("patch_embed.proj.weight.1") {
        // llama.cpp exports Qwen3-VL / Qwen3.5 Conv3d patch_embed as two 4D NCHW
        // temporal slices (`v.patch_embd.weight` + `v.patch_embd.weight.1`, each
        // `[out, 3, kH, kW]` after GGUF dimension reversal). Sum both temporal
        // slices and convert NCHW -> MLX NHWC `[out, kH, kW, 3]`.
        let summed = pe_weight.add(pe_weight_1)?;
        let shape = summed.shape()?;
        let conv2d_weight = if shape.len() == 4 && shape[1] == 3 && shape[3] != 3 {
            summed.transpose(Some(&[0, 2, 3, 1]))?
        } else {
            summed
        };
        encoder.set_patch_embed(&conv2d_weight, pe_bias)?;
    } else {
        let shape = pe_weight.shape()?;
        if shape.len() == 4 && shape[1] == 3 && shape[3] != 3 {
            let conv2d_weight = pe_weight.transpose(Some(&[0, 2, 3, 1]))?;
            encoder.set_patch_embed(&conv2d_weight, pe_bias)?;
        } else {
            encoder.set_patch_embed(pe_weight, pe_bias)?;
        }
    }

    // Position embedding
    if let Some(pos_embed) = get_opt("pos_embed.weight") {
        encoder.set_pos_embed(pos_embed);
    }

    // Encoder layers (blocks.0..blocks.N)
    for layer_idx in 0..config.num_layers {
        let prefix = format!("blocks.{}", layer_idx);

        let qkv_w = get(&format!("{}.attn.qkv.weight", prefix))?;
        let qkv_b = get_opt(&format!("{}.attn.qkv.bias", prefix));
        let proj_w = get(&format!("{}.attn.proj.weight", prefix))?;
        let proj_b = get_opt(&format!("{}.attn.proj.bias", prefix));

        let attn = VisionAttention::new(
            config.hidden_size as u32,
            config.num_heads as u32,
            qkv_w,
            qkv_b,
            proj_w,
            proj_b,
        )?;

        let fc1_w = get(&format!("{}.mlp.linear_fc1.weight", prefix))?;
        let fc1_b = get_opt(&format!("{}.mlp.linear_fc1.bias", prefix));
        let fc2_w = get(&format!("{}.mlp.linear_fc2.weight", prefix))?;
        let fc2_b = get_opt(&format!("{}.mlp.linear_fc2.bias", prefix));

        let mlp = VisionMLP::new(fc1_w, fc1_b, fc2_w, fc2_b)?;

        let norm1_w = get(&format!("{}.norm1.weight", prefix))?;
        let norm1_b = get_opt(&format!("{}.norm1.bias", prefix));
        let norm2_w = get(&format!("{}.norm2.weight", prefix))?;
        let norm2_b = get_opt(&format!("{}.norm2.bias", prefix));

        let ln1 = LayerNorm::from_weights(norm1_w, norm1_b, Some(1e-6))?;
        let ln2 = LayerNorm::from_weights(norm2_w, norm2_b, Some(1e-6))?;

        let layer = VisionEncoderLayer::new(&ln1, &ln2, &attn, &mlp);
        encoder.add_layer(&layer);
    }

    // Merger (spatial projector)
    let ln_q_w = get("merger.norm.weight")?;
    let ln_q_b = get("merger.norm.bias")?;
    let fc1_w = get("merger.linear_fc1.weight")?;
    let fc1_b = get("merger.linear_fc1.bias")?;
    let fc2_w = get("merger.linear_fc2.weight")?;
    let fc2_b = get("merger.linear_fc2.bias")?;

    let merger = SpatialProjector::new(
        config.spatial_merge_size as u32,
        ln_q_w,
        ln_q_b,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
    )?;
    encoder.set_merger(merger);

    info!(
        "Loaded vision encoder: {} layers, merger ready",
        config.num_layers
    );
    Ok(())
}
