//! MLP Bridge with Pixel Shuffle
//!
//! Connects InternViT vision encoder output [B, 1024, 1024] to Qwen3 LM input [B, 256, 2560].
//!
//! Pipeline:
//! 1. pixel_shuffle_v2: [B, 1024, 1024] -> [B, 256, 4096]
//!    (spatial 2x2 block merging into channel dimension)
//! 2. LayerNorm(4096)
//! 3. Linear(4096, 2560) + GELU
//! 4. Linear(2560, 2560)

use std::collections::HashMap;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::nn::activations::Activations;
use crate::nn::{LayerNorm, Linear};

use crate::vision::cnn::get_tensor;

// ============================================================================
// Pixel Shuffle v2
// ============================================================================

/// Pixel shuffle (v2) downsampling that merges 2x2 spatial blocks into channels.
///
/// Matches the Python InternVL implementation exactly (all 4D operations):
///   1. reshape [N,W,H,C] -> [N, W, H*s, C/s]   (merge trailing H into C)
///   2. permute(0,2,1,3)                          (swap spatial axes)
///   3. reshape [N, H*s, W*s, C/s²]              (merge trailing W into C)
///   4. permute(0,2,1,3)                          (v2: spatial transpose)
///
/// Input:  `[B, seq_len, hidden_size]` where `seq_len = H*W` (e.g. 1024 = 32x32)
/// Output: `[B, new_h * new_w, new_c]` where spatial dims are halved and channels 4x
pub fn pixel_shuffle_v2(x: &MxArray, scale_factor: f64) -> Result<MxArray> {
    let shape = x.shape()?;
    let n = shape[0];
    let seq_len = shape[1];
    let c = shape[2];

    let hw = (seq_len as f64).sqrt() as i64;
    if hw * hw != seq_len {
        return Err(Error::from_reason(format!(
            "pixel_shuffle_v2: seq_len ({}) is not a perfect square",
            seq_len
        )));
    }
    let h = hw;
    let w = hw;

    let new_h = (h as f64 * scale_factor) as i64;
    let new_w = (w as f64 * scale_factor) as i64;
    let new_c = (c as f64 / (scale_factor * scale_factor)) as i64;

    // Python: n, w, h, c = x.size()  -- names axis-1 as W, axis-2 as H
    // Reshape to spatial grid: [N, W, H, C]
    let x = x.reshape(&[n, w, h, c])?;

    // Step 1: N,W,H,C -> N, W, H*scale, C/scale
    // Merges trailing H into C (contiguous last two dims)
    let x = x.reshape(&[n, w, new_h, (c as f64 / scale_factor) as i64])?;

    // Step 2: permute(0,2,1,3) -- swap W and new_h
    let x = x.transpose(Some(&[0, 2, 1, 3]))?;
    // [N, new_h, W, C/scale]

    // Step 3: N, new_h, W, C/scale -> N, new_h, new_w, C/scale^2
    // Merges trailing W into C (contiguous last two dims)
    let x = x.reshape(&[n, new_h, new_w, new_c])?;

    // Step 4: v2 permute(0,2,1,3) -- swap the two spatial axes
    let x = x.transpose(Some(&[0, 2, 1, 3]))?;

    // Flatten spatial to sequence: [N, new_h*new_w, new_c]
    x.reshape(&[n, new_h * new_w, new_c])
}

// ============================================================================
// InternVLBridge
// ============================================================================

/// MLP bridge that projects pixel-shuffled vision features to the LM hidden dimension.
///
/// Forward: vision_output [B, 1024, 1024]
///   -> pixel_shuffle_v2 -> [B, 256, 4096]
///   -> LayerNorm         -> [B, 256, 4096]
///   -> Linear(4096, 2560) -> GELU -> Linear(2560, 2560)
///   -> [B, 256, 2560]
pub struct InternVLBridge {
    ln: LayerNorm,
    linear1: Linear,
    linear2: Linear,
    downsample_ratio: f64,
}

impl InternVLBridge {
    pub fn build(
        weights: &HashMap<String, MxArray>,
        prefix: &str,
        downsample_ratio: f64,
    ) -> Result<Self> {
        let ln = LayerNorm::from_weights(
            &get_tensor(weights, &format!("{prefix}.ln.weight"))?,
            Some(&get_tensor(weights, &format!("{prefix}.ln.bias"))?),
            None,
        )?;

        let linear1 = Linear::from_weights(
            &get_tensor(weights, &format!("{prefix}.linear1.weight"))?,
            Some(&get_tensor(weights, &format!("{prefix}.linear1.bias"))?),
        )?;

        let linear2 = Linear::from_weights(
            &get_tensor(weights, &format!("{prefix}.linear2.weight"))?,
            Some(&get_tensor(weights, &format!("{prefix}.linear2.bias"))?),
        )?;

        Ok(Self {
            ln,
            linear1,
            linear2,
            downsample_ratio,
        })
    }

    /// Forward: vision_output [B, seq_len, hidden_size] -> [B, new_seq_len, llm_hidden]
    pub fn forward(&self, vision_output: &MxArray) -> Result<MxArray> {
        // 1. Pixel shuffle: [B, 1024, 1024] -> [B, 256, 4096]
        let x = pixel_shuffle_v2(vision_output, self.downsample_ratio)?;

        // 2. LayerNorm
        let x = self.ln.forward(&x)?;

        // 3. Linear1 + GELU
        let x = self.linear1.forward(&x)?;
        let x = Activations::gelu(&x)?;

        // 4. Linear2
        self.linear2.forward(&x)
    }
}

impl Clone for InternVLBridge {
    fn clone(&self) -> Self {
        Self {
            ln: self.ln.clone(),
            linear1: self.linear1.clone(),
            linear2: self.linear2.clone(),
            downsample_ratio: self.downsample_ratio,
        }
    }
}
