//! Weight Loading (Persistence) for Qianfan-OCR
//!
//! Transforms HuggingFace InternVL weight keys to the internal format
//! and handles Conv2d NCHW→NHWC transposition for the vision encoder's
//! patch embedding.

use crate::array::MxArray;
use std::collections::HashMap;

/// Transform a HuggingFace InternVL weight key to the internal key format.
///
/// The model has 745 weights split across three prefixes:
/// - `vision_model.*` (340 keys) → `vision.*`
/// - `language_model.*` (399 keys) → `lm.*`
/// - `mlp1.*` (6 keys) → `bridge.*`
pub fn transform_key(key: &str) -> String {
    // --- Vision encoder keys ---
    if let Some(rest) = key.strip_prefix("vision_model.") {
        // Embeddings
        if let Some(rest) = rest.strip_prefix("embeddings.") {
            // All embedding keys keep the vision.embeddings prefix
            return format!("vision.embeddings.{rest}");
        }
        // Encoder layers
        if let Some(rest) = rest.strip_prefix("encoder.layers.") {
            // rest is like "{n}.attn.proj.weight"
            // Find the layer number
            if let Some(dot_pos) = rest.find('.') {
                let layer_num = &rest[..dot_pos];
                let suffix = &rest[dot_pos + 1..];

                let new_suffix = suffix;
                return format!("vision.layers.{layer_num}.{new_suffix}");
            }
        }
        // Anything else under vision_model (shouldn't happen for known weights)
        return format!("vision.{rest}");
    }

    // --- Bridge MLP keys (mlp1 is Sequential: 0=LN, 1=Linear, 3=Linear) ---
    if let Some(rest) = key.strip_prefix("mlp1.") {
        let new_rest = match rest {
            "0.weight" => "ln.weight",
            "0.bias" => "ln.bias",
            "1.weight" => "linear1.weight",
            "1.bias" => "linear1.bias",
            "3.weight" => "linear2.weight",
            "3.bias" => "linear2.bias",
            _ => rest,
        };
        return format!("bridge.{new_rest}");
    }

    // --- Language model keys ---
    if let Some(rest) = key.strip_prefix("language_model.") {
        if let Some(rest) = rest.strip_prefix("model.") {
            // embed_tokens
            if let Some(suffix) = rest.strip_prefix("embed_tokens.") {
                return format!("lm.embedding.{suffix}");
            }
            // final norm
            if let Some(suffix) = rest.strip_prefix("norm.") {
                return format!("lm.final_norm.{suffix}");
            }
            // layers: pass through self_attn/mlp/layernorm subkeys unchanged
            if let Some(rest) = rest.strip_prefix("layers.") {
                return format!("lm.layers.{rest}");
            }
        }
        // lm_head
        if let Some(suffix) = rest.strip_prefix("lm_head.") {
            return format!("lm.lm_head.{suffix}");
        }
    }

    // Fallback: return key unchanged
    key.to_string()
}

/// Check if a weight needs Conv2d NCHW→NHWC transposition.
///
/// Only the vision encoder's patch embedding Conv2d weight needs transposing.
/// PyTorch stores Conv2d as [out_channels, in_channels, kH, kW] (NCHW),
/// but MLX expects [out_channels, kH, kW, in_channels] (NHWC).
pub fn needs_conv2d_transpose(key: &str, weight: &MxArray) -> bool {
    if !key.contains("patch_embedding.weight") || weight.ndim().unwrap_or(0) != 4 {
        return false;
    }
    // Detect PyTorch OIHW vs MLX OHWI by checking dim layout.
    // PyTorch: [O, I, H, W] — for RGB input, dim[1]=3, dim[2]=kernel
    // MLX:     [O, H, W, I] — for RGB input, dim[1]=kernel, dim[3]=3
    // Only transpose if it looks like OIHW (dim[1] < dim[2]).
    if let Ok(shape) = weight.shape()
        && shape.len() == 4
    {
        return shape[1] < shape[2]; // OIHW: in_channels < kernel_h
    }
    false
}

/// Transpose a Conv2d weight from PyTorch NCHW to MLX NHWC format.
///
/// [O, I, H, W] → [O, H, W, I]
pub fn transpose_conv2d_weight(weight: &MxArray) -> napi::Result<MxArray> {
    weight.transpose(Some(&[0, 2, 3, 1]))
}

/// Load and transform Qianfan-OCR weights from HuggingFace format.
///
/// Applies key transformations and Conv2d transposition for all weights.
pub fn load_qianfan_ocr_weights(
    weights: HashMap<String, MxArray>,
) -> napi::Result<HashMap<String, MxArray>> {
    let mut result = HashMap::with_capacity(weights.len());
    for (key, value) in weights {
        let new_key = transform_key(&key);
        let new_value = if needs_conv2d_transpose(&new_key, &value) {
            transpose_conv2d_weight(&value)?
        } else {
            value
        };
        result.insert(new_key, new_value);
    }
    Ok(result)
}
