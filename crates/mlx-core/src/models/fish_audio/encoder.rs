use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mlx_sys as sys;
use napi::bindgen_prelude::{Error, Result};

use crate::array::{
    DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal,
    scaled_dot_product_attention_windowed,
};
use crate::nn::{Activations, LayerNorm, Linear, RoPE};
use crate::vision::cnn::layers::NativeConv2d;

use super::config::{FishAudioEncoderConfig, get_feat_extract_output_lengths};

const LAYER_NORM_EPS: f64 = 1e-5;
const FP16_CLAMP_LIMIT: f64 = 64_504.0;
const ROLLING_CACHE_SLACK: usize = 256;
const ROLLING_CACHE_ALIGN: usize = 32;

fn required<'a>(weights: &'a HashMap<String, MxArray>, key: &str) -> Result<&'a MxArray> {
    weights.get(key).ok_or_else(|| {
        Error::from_reason(format!(
            "FishCausalAudioEncoder: missing required weight tensor '{key}'"
        ))
    })
}

fn validate_shape(key: &str, arr: &MxArray, expected: &[i64]) -> Result<()> {
    let shape = arr.shape()?;
    if shape.as_ref() != expected {
        return Err(Error::from_reason(format!(
            "FishCausalAudioEncoder: tensor '{key}' expected shape {expected:?}, got {:?}",
            shape.as_ref()
        )));
    }
    Ok(())
}

/// Biasless `NativeConv2d` paired with its `[out_ch]` bias so `conv2d -> bias + gelu_exact`
/// runs in two dispatches (`conv2d` + fused `bias_gelu_exact`) instead of three.
struct Conv2dBiasGelu {
    conv: NativeConv2d,
    weight_ohwi: MxArray,
    bias: MxArray,
}

impl Conv2dBiasGelu {
    fn forward(&self, input: &MxArray) -> Result<MxArray> {
        let raw = self.conv.forward(input)?;
        Activations::bias_gelu_exact(&raw, &self.bias)
    }
}

fn load_conv2d(
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    name: &str,
    out_ch: usize,
    in_ch: usize,
) -> Result<(Conv2dBiasGelu, DType)> {
    let w_key = format!("{prefix}{name}.weight");
    let b_key = format!("{prefix}{name}.bias");
    let w = required(weights, &w_key)?;
    let b = required(weights, &b_key)?;

    let out_ch_i = out_ch as i64;
    let in_ch_i = in_ch as i64;
    let shape = w.shape()?;
    if shape.len() != 4 || shape[0] != out_ch_i {
        return Err(Error::from_reason(format!(
            "FishCausalAudioEncoder: conv weight '{w_key}' expected 4D with out_ch={out_ch_i}, got {:?}",
            shape.as_ref()
        )));
    }

    // Auto-transpose PyTorch OIHW [O, I, kH, kW] -> MLX OHWI [O, kH, kW, I]
    // while accepting weights already stored in MLX OHWI layout.
    let weight_ohwi = if shape[1] == in_ch_i
        && shape[2] == 3
        && shape[3] == 3
        && shape[3] != in_ch_i
    {
        w.transpose(Some(&[0, 2, 3, 1]))?
    } else if shape[1] == 3 && shape[2] == 3 && shape[3] == in_ch_i {
        w.clone()
    } else {
        return Err(Error::from_reason(format!(
            "FishCausalAudioEncoder: conv weight '{w_key}' expected [{out_ch_i}, 3, 3, {in_ch_i}] (OHWI) or [{out_ch_i}, {in_ch_i}, 3, 3] (OIHW), got {:?}",
            shape.as_ref()
        )));
    };

    validate_shape(&b_key, b, &[out_ch_i])?;
    let dtype = weight_ohwi.dtype()?;
    let conv = NativeConv2d::new(&weight_ohwi, None, (2, 2), (1, 1), (1, 1), 1);
    Ok((
        Conv2dBiasGelu {
            conv,
            weight_ohwi,
            bias: b.clone(),
        },
        dtype,
    ))
}

fn load_linear(
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    name: &str,
    out_features: usize,
    in_features: usize,
    has_bias: bool,
) -> Result<Linear> {
    let w_key = format!("{prefix}{name}.weight");
    let w = required(weights, &w_key)?;
    validate_shape(&w_key, w, &[out_features as i64, in_features as i64])?;
    let bias = if has_bias {
        let b_key = format!("{prefix}{name}.bias");
        let b = required(weights, &b_key)?;
        validate_shape(&b_key, b, &[out_features as i64])?;
        Some(b)
    } else {
        None
    };
    Linear::from_weights(w, bias)
}

fn load_linear_split_bias(
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<(Linear, MxArray)> {
    let w_key = format!("{prefix}{name}.weight");
    let b_key = format!("{prefix}{name}.bias");
    let w = required(weights, &w_key)?;
    let b = required(weights, &b_key)?;
    validate_shape(&w_key, w, &[out_features as i64, in_features as i64])?;
    validate_shape(&b_key, b, &[out_features as i64])?;
    Ok((Linear::from_weights(w, None)?, b.clone()))
}

fn load_stacked_qkv(
    weights: &HashMap<String, MxArray>,
    attn_prefix: &str,
    d_model: usize,
) -> Result<Linear> {
    let d = d_model as i64;
    let q_w_key = format!("{attn_prefix}q_proj.weight");
    let k_w_key = format!("{attn_prefix}k_proj.weight");
    let v_w_key = format!("{attn_prefix}v_proj.weight");
    let q_b_key = format!("{attn_prefix}q_proj.bias");
    let k_b_key = format!("{attn_prefix}k_proj.bias");
    let v_b_key = format!("{attn_prefix}v_proj.bias");

    let q_w = required(weights, &q_w_key)?;
    let k_w = required(weights, &k_w_key)?;
    let v_w = required(weights, &v_w_key)?;
    let q_b = required(weights, &q_b_key)?;
    let k_b = required(weights, &k_b_key)?;
    let v_b = required(weights, &v_b_key)?;

    validate_shape(&q_w_key, q_w, &[d, d])?;
    validate_shape(&k_w_key, k_w, &[d, d])?;
    validate_shape(&v_w_key, v_w, &[d, d])?;
    validate_shape(&q_b_key, q_b, &[d])?;
    validate_shape(&k_b_key, k_b, &[d])?;
    validate_shape(&v_b_key, v_b, &[d])?;

    let qkv_w = MxArray::concatenate_many(vec![q_w, k_w, v_w], Some(0))?;
    let qkv_b = MxArray::concatenate_many(vec![q_b, k_b, v_b], Some(0))?;
    Linear::from_weights(&qkv_w, Some(&qkv_b))
}

fn add_bias_residual_layer_norm(
    norm: &LayerNorm,
    x: &MxArray,
    bias: Option<&MxArray>,
    residual: &MxArray,
) -> Result<(MxArray, MxArray)> {
    if let Some(pair) = norm.forward_bias_residual_add(x, bias, residual) {
        return Ok(pair);
    }
    let with_bias = match bias {
        Some(b) => x.add(b)?,
        None => x.clone(),
    };
    let h = residual.add(&with_bias)?;
    let normed = norm.forward(&h)?;
    Ok((h, normed))
}

fn load_layer_norm(
    weights: &HashMap<String, MxArray>,
    prefix: &str,
    name: &str,
    dims: usize,
) -> Result<LayerNorm> {
    let w_key = format!("{prefix}{name}.weight");
    let b_key = format!("{prefix}{name}.bias");
    let w = required(weights, &w_key)?;
    let b = required(weights, &b_key)?;
    validate_shape(&w_key, w, &[dims as i64])?;
    validate_shape(&b_key, b, &[dims as i64])?;
    LayerNorm::from_weights(w, Some(b), Some(LAYER_NORM_EPS))
}

enum AttentionMaskMode {
    Full,
    Causal,
    CausalWindowed(i32),
    Mask(MxArray),
}

fn build_offline_window_mask(
    seg_len: usize,
    window: Option<(i32, i32)>,
) -> Result<AttentionMaskMode> {
    let Some((left, right)) = window else {
        return Ok(AttentionMaskMode::Full);
    };
    if left < 0 && right < 0 {
        return Ok(AttentionMaskMode::Full);
    }
    if right == 0 {
        if left < 0 || left as usize >= seg_len.saturating_sub(1) {
            return Ok(AttentionMaskMode::Causal);
        }
        if let Some(window_size) = left.checked_add(1) {
            return Ok(AttentionMaskMode::CausalWindowed(window_size));
        }
    }

    let n = seg_len as i64;
    let q_pos = MxArray::arange(0.0, n as f64, Some(1.0), Some(DType::Int32))?.reshape(&[n, 1])?;
    let k_pos = MxArray::arange(0.0, n as f64, Some(1.0), Some(DType::Int32))?.reshape(&[1, n])?;

    let left_mask = if left >= 0 {
        let left_s = MxArray::scalar_int(left)?;
        let min_k = q_pos.sub(&left_s)?;
        Some(k_pos.greater_equal(&min_k)?)
    } else {
        None
    };
    let right_mask = if right >= 0 {
        let right_s = MxArray::scalar_int(right)?;
        let max_k = q_pos.add(&right_s)?;
        Some(k_pos.less_equal(&max_k)?)
    } else {
        None
    };

    let mask = match (left_mask, right_mask) {
        (Some(l), Some(r)) => l.logical_and(&r)?,
        (Some(l), None) => l,
        (None, Some(r)) => r,
        (None, None) => return Ok(AttentionMaskMode::Full),
    };
    Ok(AttentionMaskMode::Mask(mask))
}

fn build_tail_window_mask(
    start: usize,
    end: usize,
    seg_len: usize,
    window: Option<(i32, i32)>,
) -> Result<AttentionMaskMode> {
    let Some((left, right)) = window else {
        return Ok(AttentionMaskMode::Full);
    };
    if left < 0 && right < 0 {
        return Ok(AttentionMaskMode::Full);
    }
    let q_len = end - start;
    if right == 0 && end == seg_len {
        if left < 0 || left as usize >= end.saturating_sub(1) {
            if q_len == 1 {
                return Ok(AttentionMaskMode::Full);
            }
            return Ok(AttentionMaskMode::Causal);
        }
        if let Some(window_size) = left.checked_add(1) {
            return Ok(AttentionMaskMode::CausalWindowed(window_size));
        }
    }

    let q_pos = MxArray::arange(start as f64, end as f64, Some(1.0), Some(DType::Int32))?
        .reshape(&[q_len as i64, 1])?;
    let k_pos = MxArray::arange(0.0, seg_len as f64, Some(1.0), Some(DType::Int32))?
        .reshape(&[1, seg_len as i64])?;

    let left_mask = if left >= 0 {
        let left_s = MxArray::scalar_int(left)?;
        let min_k = q_pos.sub(&left_s)?;
        Some(k_pos.greater_equal(&min_k)?)
    } else {
        None
    };
    let right_mask = if right >= 0 {
        let right_s = MxArray::scalar_int(right)?;
        let max_k = q_pos.add(&right_s)?;
        Some(k_pos.less_equal(&max_k)?)
    } else {
        None
    };

    let mask = match (left_mask, right_mask) {
        (Some(l), Some(r)) => l.logical_and(&r)?,
        (Some(l), None) => l,
        (None, Some(r)) => r,
        (None, None) => return Ok(AttentionMaskMode::Full),
    };
    Ok(AttentionMaskMode::Mask(mask))
}

fn build_streaming_window_mask(
    q_len: usize,
    hist_len: usize,
    window: Option<(i32, i32)>,
) -> Result<AttentionMaskMode> {
    let left_bound = match window {
        None => {
            return Err(Error::from_reason(
                "FishCausalAudioEncoder: streaming mode requires causal attention (right=0), got full bidirectional attention (window_size=None)",
            ));
        }
        Some((left, right)) => {
            if right != 0 {
                return Err(Error::from_reason(format!(
                    "FishCausalAudioEncoder: streaming mode requires causal attention (right=0), got window_size=({left}, {right})"
                )));
            }
            if left < 0 { None } else { Some(left) }
        }
    };

    let k_len = hist_len + q_len;
    let max_q_pos = k_len.saturating_sub(1);
    match left_bound {
        None => {
            if q_len == 1 {
                Ok(AttentionMaskMode::Full)
            } else {
                Ok(AttentionMaskMode::Causal)
            }
        }
        Some(left) if (left as usize) >= max_q_pos => {
            if q_len == 1 {
                Ok(AttentionMaskMode::Full)
            } else {
                Ok(AttentionMaskMode::Causal)
            }
        }
        Some(left) => {
            if let Some(window_size) = left.checked_add(1) {
                return Ok(AttentionMaskMode::CausalWindowed(window_size));
            }
            let q_pos =
                MxArray::arange(hist_len as f64, k_len as f64, Some(1.0), Some(DType::Int32))?
                    .reshape(&[q_len as i64, 1])?;
            let k_pos = MxArray::arange(0.0, k_len as f64, Some(1.0), Some(DType::Int32))?
                .reshape(&[1, k_len as i64])?;
            let causal = k_pos.less_equal(&q_pos)?;
            let left_s = MxArray::scalar_int(left)?;
            let min_k = q_pos.sub(&left_s)?;
            let in_window = k_pos.greater_equal(&min_k)?;
            Ok(AttentionMaskMode::Mask(causal.logical_and(&in_window)?))
        }
    }
}

fn run_sdpa(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    scale: f64,
    mask_mode: &AttentionMaskMode,
) -> Result<MxArray> {
    match mask_mode {
        AttentionMaskMode::Full => scaled_dot_product_attention(q, k, v, scale, None),
        AttentionMaskMode::Causal => scaled_dot_product_attention_causal(q, k, v, scale),
        AttentionMaskMode::CausalWindowed(window_size) => {
            scaled_dot_product_attention_windowed(q, k, v, scale, *window_size, "causal", None)
        }
        AttentionMaskMode::Mask(mask) => scaled_dot_product_attention(q, k, v, scale, Some(mask)),
    }
}

fn rolling_buffer_capacity(max_window: usize, keep: usize) -> usize {
    let raw = if max_window <= 1024 {
        max_window
            .saturating_mul(2)
            .max(max_window.saturating_add(ROLLING_CACHE_SLACK))
            .max(keep)
    } else {
        let grown = keep.saturating_add(ROLLING_CACHE_SLACK);
        let aligned = grown
            .div_ceil(ROLLING_CACHE_SLACK)
            .saturating_mul(ROLLING_CACHE_SLACK);
        aligned
            .min(max_window.saturating_add(ROLLING_CACHE_SLACK))
            .max(keep)
    };
    raw.div_ceil(ROLLING_CACHE_ALIGN)
        .saturating_mul(ROLLING_CACHE_ALIGN)
}

struct LayerKvBuffer {
    /// Pre-allocated rolling buffer `[1, num_heads, capacity, head_dim]`.
    k: MxArray,
    v: MxArray,
    /// Shared copy-on-write flag set whenever this buffer is cloned so both the
    /// original and cloned cache detach via `deep_copy()` before in-place GPU
    /// writes (`store_kv_pair`) can mutate the backing storage.
    shared: Arc<AtomicBool>,
    /// Start index of valid cached past tokens in `[0..write_head]`.
    valid_start: usize,
    /// Exclusive end index of valid cached past tokens (`write_head <= capacity`).
    write_head: usize,
    /// Allocated sequence capacity along axis 2.
    capacity: usize,
}

impl Clone for LayerKvBuffer {
    fn clone(&self) -> Self {
        self.shared.store(true, Ordering::Release);
        Self {
            k: self.k.clone(),
            v: self.v.clone(),
            shared: Arc::clone(&self.shared),
            valid_start: self.valid_start,
            write_head: self.write_head,
            capacity: self.capacity,
        }
    }
}

enum LayerCacheUpdate {
    Clear,
    InPlace {
        k: Option<MxArray>,
        v: Option<MxArray>,
        valid_start: usize,
        write_head: usize,
    },
    Replace(LayerKvBuffer),
}

/// Rolling per-layer `(K, V)` cache for causal streaming audio encoding.
///
/// Each layer retains at most `left` past tokens (255 for Realtime1-Mini Thinker) inside an
/// amortized double-capacity rolling buffer that compacts only when the write head reaches
/// capacity. Memory is bounded regardless of stream duration, and cloning is O(num_layers)
/// handle increments with copy-on-write detachment before in-place writes so speculative
/// `draft()` branches remain completely isolated.
#[derive(Clone)]
pub struct FishAudioEncoderCache {
    /// Per-layer rolling `(k, v)` buffers shaped `[1, num_heads, capacity, head_dim]`.
    layers: Vec<Option<LayerKvBuffer>>,
    /// Per-layer maximum past token count retained (`left` window).
    max_windows: Vec<usize>,
    /// Total committed audio tokens (RoPE offset in `"sample"` mode; taken modulo segment
    /// capacity in `"block"` mode).
    position: usize,
}

impl FishAudioEncoderCache {
    fn new(max_windows: Vec<usize>) -> Self {
        let num_layers = max_windows.len();
        Self {
            layers: vec![None; num_layers],
            max_windows,
            position: 0,
        }
    }

    /// Number of audio tokens committed into this cache (next RoPE offset).
    pub fn position(&self) -> usize {
        self.position
    }

    /// Number of encoder transformer layers tracked by this cache.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Maximum left window capacity across all layers.
    pub fn max_window(&self) -> usize {
        self.max_windows.iter().copied().max().unwrap_or(0)
    }

    /// Number of cached past tokens currently stored in `layer_idx`.
    pub fn valid_len(&self, layer_idx: usize) -> Result<usize> {
        let Some(entry) = self.layers.get(layer_idx) else {
            return Err(Error::from_reason(format!(
                "FishAudioEncoderCache: layer index {layer_idx} out of bounds (layers={})",
                self.layers.len()
            )));
        };
        match entry {
            Some(buf) => Ok(buf.write_head.saturating_sub(buf.valid_start)),
            None => Ok(0),
        }
    }

    /// Clear all cached KV entries and reset `position` back to 0.
    pub fn reset(&mut self) {
        self.layers.fill(None);
        self.position = 0;
    }
}

struct FishAudioEncoderLayer {
    self_attn_layer_norm: LayerNorm,
    /// Stacked `[3 * d_model, d_model]` QKV projection + `[3 * d_model]` bias.
    qkv_proj: Linear,
    /// Biasless `out_proj` (`out_bias` is fused into `final_layer_norm`).
    out_proj: Linear,
    out_bias: MxArray,
    final_layer_norm: LayerNorm,
    /// Biasless `fc1` (`fc1_bias` is fused into `Activations::bias_gelu_exact`).
    fc1: Linear,
    fc1_bias: MxArray,
    /// Biasless `fc2` (`fc2_bias` is fused into the next layer's norm or `ln_post`).
    fc2: Linear,
    fc2_bias: MxArray,
    rope: Option<RoPE>,
    window_size: Option<(i32, i32)>,
    num_heads: i64,
    head_dim: i64,
    d_model: i64,
    attn_scale: f64,
    clamp_fp16: bool,
}

impl FishAudioEncoderLayer {
    fn from_weights(
        config: &FishAudioEncoderConfig,
        weights: &HashMap<String, MxArray>,
        prefix: &str,
        layer_idx: usize,
        dtype: DType,
    ) -> Result<Self> {
        let layer_prefix = format!("{prefix}layers.{layer_idx}.");
        let attn_prefix = format!("{layer_prefix}self_attn.");
        let d_model = config.d_model;
        let ffn_dim = config.encoder_ffn_dim;
        let head_dim = config.head_dim();

        let rope = if config.pe_mode == "rope" {
            // CRITICAL: Fish Audio uses interleaved complex RoPE (`traditional = true`).
            Some(RoPE::new(
                head_dim as i32,
                Some(true),
                Some(config.rope_base),
                None,
            ))
        } else {
            None
        };

        let (out_proj, out_bias) =
            load_linear_split_bias(weights, &attn_prefix, "out_proj", d_model, d_model)?;
        let (fc1, fc1_bias) =
            load_linear_split_bias(weights, &layer_prefix, "fc1", ffn_dim, d_model)?;
        let (fc2, fc2_bias) =
            load_linear_split_bias(weights, &layer_prefix, "fc2", d_model, ffn_dim)?;

        Ok(Self {
            self_attn_layer_norm: load_layer_norm(
                weights,
                &layer_prefix,
                "self_attn_layer_norm",
                d_model,
            )?,
            qkv_proj: load_stacked_qkv(weights, &attn_prefix, d_model)?,
            out_proj,
            out_bias,
            final_layer_norm: load_layer_norm(weights, &layer_prefix, "final_layer_norm", d_model)?,
            fc1,
            fc1_bias,
            fc2,
            fc2_bias,
            rope,
            window_size: config.window_for_layer(layer_idx),
            num_heads: config.encoder_attention_heads as i64,
            head_dim: head_dim as i64,
            d_model: d_model as i64,
            attn_scale: 1.0 / (head_dim as f64).sqrt(),
            clamp_fp16: dtype == DType::Float16,
        })
    }

    fn collect_weight_arrays(&self, out: &mut Vec<MxArray>) {
        out.push(self.self_attn_layer_norm.get_weight());
        out.push(self.self_attn_layer_norm.get_bias());
        out.push(self.qkv_proj.get_weight());
        if let Some(b) = self.qkv_proj.get_bias() {
            out.push(b);
        }
        out.push(self.out_proj.get_weight());
        out.push(self.out_bias.clone());
        out.push(self.final_layer_norm.get_weight());
        out.push(self.final_layer_norm.get_bias());
        out.push(self.fc1.get_weight());
        out.push(self.fc1_bias.clone());
        out.push(self.fc2.get_weight());
        out.push(self.fc2_bias.clone());
    }

    fn split_qkv_bthd(
        &self,
        normed: &MxArray,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let qkv = self.qkv_proj.forward(normed)?;
        let parts = qkv.split_sections(&[self.d_model, 2 * self.d_model], -1)?;
        let [q_lin, k_lin, v_lin]: [MxArray; 3] = parts.try_into().map_err(|_| {
            Error::from_reason("FishCausalAudioEncoder: QKV split did not return 3 tensors")
        })?;

        let q_bthd = q_lin.reshape(&[1, seq_len, self.num_heads, self.head_dim])?;
        let k_bthd = k_lin.reshape(&[1, seq_len, self.num_heads, self.head_dim])?;
        let v_bthd = v_lin.reshape(&[1, seq_len, self.num_heads, self.head_dim])?;
        Ok((q_bthd, k_bthd, v_bthd))
    }

    fn finalize_qkv_from_bthd(
        &self,
        q_bthd: &MxArray,
        k_bthd: &MxArray,
        v_bthd: &MxArray,
        rope_offset: i32,
        rope_offsets: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let v = v_bthd.transpose(Some(&[0, 2, 1, 3]))?;

        if let Some(ref rope) = self.rope {
            if self.head_dim % 32 == 0
                && (crate::accelerator::metal_ops_available()
                    || crate::accelerator::cuda_ops_available())
            {
                let owned_offsets;
                let offsets = match rope_offsets {
                    Some(arr) => arr,
                    None => {
                        owned_offsets = MxArray::from_int32(&[rope_offset], &[1])?;
                        &owned_offsets
                    }
                };
                if let Some((q, k)) =
                    rope.fused_qk_norm_rope(q_bthd, k_bthd, None, None, offsets)?
                {
                    return Ok((q, k, v));
                }
            }
            let q = rope.forward(&q_bthd.transpose(Some(&[0, 2, 1, 3]))?, Some(rope_offset))?;
            let k = rope.forward(&k_bthd.transpose(Some(&[0, 2, 1, 3]))?, Some(rope_offset))?;
            Ok((q, k, v))
        } else {
            let q = q_bthd.transpose(Some(&[0, 2, 1, 3]))?;
            let k = k_bthd.transpose(Some(&[0, 2, 1, 3]))?;
            Ok((q, k, v))
        }
    }

    fn project_qkv(
        &self,
        normed: &MxArray,
        seq_len: i64,
        rope_offset: i32,
        rope_offsets: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let (q_bthd, k_bthd, v_bthd) = self.split_qkv_bthd(normed, seq_len)?;
        self.finalize_qkv_from_bthd(&q_bthd, &k_bthd, &v_bthd, rope_offset, rope_offsets)
    }

    fn finish_attn_and_ffn(
        &self,
        attended: &MxArray,
        residual: &MxArray,
        next_norm: &LayerNorm,
    ) -> Result<(MxArray, MxArray)> {
        let attn_mm = self.out_proj.forward(attended)?;
        let (h_mid, mlp_in) = add_bias_residual_layer_norm(
            &self.final_layer_norm,
            &attn_mm,
            Some(&self.out_bias),
            residual,
        )?;
        let fc1_mm = self.fc1.forward(&mlp_in)?;
        let activated = Activations::bias_gelu_exact(&fc1_mm, &self.fc1_bias)?;
        let fc2_mm = self.fc2.forward(&activated)?;

        if self.clamp_fp16 {
            let out = h_mid
                .add(&fc2_mm.add(&self.fc2_bias)?)?
                .clip(Some(-FP16_CLAMP_LIMIT), Some(FP16_CLAMP_LIMIT))?;
            let normed_next = next_norm.forward(&out)?;
            Ok((out, normed_next))
        } else {
            add_bias_residual_layer_norm(next_norm, &fc2_mm, Some(&self.fc2_bias), &h_mid)
        }
    }

    fn forward_segment_fused(
        &self,
        hidden_states: &MxArray,
        normed: &MxArray,
        next_norm: &LayerNorm,
        mask_mode: &AttentionMaskMode,
        rope_offsets: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray)> {
        let seq_len = hidden_states.shape_at(1)?;
        let (q, k, v) = self.project_qkv(normed, seq_len, 0, rope_offsets)?;

        let attended = run_sdpa(&q, &k, &v, self.attn_scale, mask_mode)?
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[1, seq_len, self.d_model])?;
        self.finish_attn_and_ffn(&attended, hidden_states, next_norm)
    }

    /// Final-layer tail-sliced forward: computes K/V over all `seg_len` tokens so attention
    /// context is identical to full forward, but computes Q, SDPA, `out_proj`, FFN, and
    /// `ln_post` exclusively for tokens `[start..end)`.
    fn forward_tail_final_layer(
        &self,
        hidden_states: &MxArray,
        normed: &MxArray,
        ln_post: &LayerNorm,
        start: usize,
        end: usize,
    ) -> Result<MxArray> {
        let seg_len = hidden_states.shape_at(1)?;
        let tail_len = (end - start) as i64;
        let q_rope_offset = i32::try_from(start).map_err(|_| {
            Error::from_reason("FishCausalAudioEncoder: tail slice start overflows i32")
        })?;

        let qkv_b = self.qkv_proj.bias_ref().ok_or_else(|| {
            Error::from_reason("FishCausalAudioEncoder: stacked qkv_proj missing bias")
        })?;
        let qkv_w_t = self.qkv_proj.weight_t_ref();

        // Project Q only for [start..end) and K/V for all [0..seg_len).
        let normed_q = normed.slice_axis(1, start as i64, end as i64)?;
        let q_w_t = qkv_w_t.slice_axis(1, 0, self.d_model)?;
        let q_b = qkv_b.slice_axis(0, 0, self.d_model)?;
        let q_lin = normed_q.addmm(&q_b, &q_w_t, None, None)?;

        let kv_w_t = qkv_w_t.slice_axis(1, self.d_model, 3 * self.d_model)?;
        let kv_b = qkv_b.slice_axis(0, self.d_model, 3 * self.d_model)?;
        let kv_lin = normed.addmm(&kv_b, &kv_w_t, None, None)?;
        let kv_parts = kv_lin.split_sections(&[self.d_model], -1)?;
        let [k_lin, v_lin]: [MxArray; 2] = kv_parts.try_into().map_err(|_| {
            Error::from_reason("FishCausalAudioEncoder: KV split did not return 2 tensors")
        })?;

        let mut q = q_lin
            .reshape(&[1, tail_len, self.num_heads, self.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let mut k = k_lin
            .reshape(&[1, seg_len, self.num_heads, self.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let v = v_lin
            .reshape(&[1, seg_len, self.num_heads, self.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        if let Some(ref rope) = self.rope {
            q = rope.forward(&q, Some(q_rope_offset))?;
            k = rope.forward(&k, Some(0))?;
        }

        let mask_mode = build_tail_window_mask(start, end, seg_len as usize, self.window_size)?;
        let attended = run_sdpa(&q, &k, &v, self.attn_scale, &mask_mode)?
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[1, tail_len, self.d_model])?;

        let h_tail = hidden_states.slice_axis(1, start as i64, end as i64)?;
        let (_, post_tail) = self.finish_attn_and_ffn(&attended, &h_tail, ln_post)?;
        post_tail.reshape(&[tail_len, self.d_model])
    }

    fn alloc_rolling_buffer(
        &self,
        k_src: &MxArray,
        v_src: &MxArray,
        total_len: usize,
        max_window: usize,
    ) -> Result<LayerKvBuffer> {
        let keep = total_len.min(max_window);
        let cap = rolling_buffer_capacity(max_window, keep);
        let (k_tail, v_tail) = if total_len > keep {
            let start = (total_len - keep) as i64;
            (
                k_src.slice_axis(2, start, total_len as i64)?,
                v_src.slice_axis(2, start, total_len as i64)?,
            )
        } else {
            (k_src.clone(), v_src.clone())
        };

        let mut buf_k = MxArray::zeros(
            &[1, self.num_heads, cap as i64, self.head_dim],
            Some(k_tail.dtype()?),
        )?;
        let mut buf_v = MxArray::zeros(
            &[1, self.num_heads, cap as i64, self.head_dim],
            Some(v_tail.dtype()?),
        )?;
        if keep > 0 {
            if let Some((new_k, new_v)) =
                crate::kernels::kv::store_kv_pair(&buf_k, &buf_v, &k_tail, &v_tail, 0)?
            {
                buf_k = new_k;
                buf_v = new_v;
            } else {
                buf_k.slice_assign_axis_inplace(2, 0, keep as i64, &k_tail)?;
                buf_v.slice_assign_axis_inplace(2, 0, keep as i64, &v_tail)?;
            }
        }
        Ok(LayerKvBuffer {
            k: buf_k,
            v: buf_v,
            shared: Arc::new(AtomicBool::new(false)),
            valid_start: 0,
            write_head: keep,
            capacity: cap,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streaming_fused(
        &self,
        hidden_states: &MxArray,
        normed: &MxArray,
        next_norm: &LayerNorm,
        rope_offset: i32,
        rope_offsets: &mut Option<MxArray>,
        cache_slot: &mut Option<LayerKvBuffer>,
        mask_mode: &AttentionMaskMode,
        max_window: usize,
        advance_cache: bool,
    ) -> Result<(MxArray, MxArray, Option<LayerCacheUpdate>)> {
        let seq_len = hidden_states.shape_at(1)?;
        let seq_len_usize = seq_len as usize;
        let (q_bthd, k_bthd, v_bthd) = self.split_qkv_bthd(normed, seq_len)?;

        // CUDA fused fast path: single-launch RoPE + in-place KV cache write
        // (eliminating QK-RoPE + 2x KV-store: 3 launches -> 1 launch per layer).
        // Keep `q_out_bthd = false` (canonical BHSD) so `sdpa_cudnn` receives
        // uniform BHSD `{Q, K, V, O}` layouts rather than mixed BSHD/BHSD.
        if advance_cache
            && max_window > 0
            && crate::accelerator::cuda_ops_available()
            && self.head_dim % 32 == 0
            && let Some(ref rope) = self.rope
            && !rope.has_custom_freqs()
            && let Some(slot) = cache_slot.as_mut()
            && slot.write_head + seq_len_usize <= slot.capacity
            && let Ok(write_pos) = i32::try_from(slot.write_head)
        {
            let q_dtype = q_bthd.dtype()?;
            if matches!(q_dtype, DType::BFloat16 | DType::Float32)
                && slot.k.dtype()? == q_dtype
                && slot.v.dtype()? == q_dtype
            {
                // Copy-on-write detach when cloned caches (e.g. `draft()`) share buffers.
                if slot.shared.load(Ordering::Acquire)
                    || Arc::strong_count(&slot.k.handle) > 1
                    || Arc::strong_count(&slot.v.handle) > 1
                {
                    slot.k = slot.k.deep_copy()?;
                    slot.v = slot.v.deep_copy()?;
                    slot.shared = Arc::new(AtomicBool::new(false));
                }
                let mut out_q = std::ptr::null_mut();
                let mut out_k_cache = std::ptr::null_mut();
                let mut out_v_cache = std::ptr::null_mut();
                let ok = unsafe {
                    sys::mlx_qk_norm_rope_kv_store_ext_cuda(
                        q_bthd.as_raw_ptr(),
                        k_bthd.as_raw_ptr(),
                        v_bthd.as_raw_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        slot.k.as_raw_ptr(),
                        slot.v.as_raw_ptr(),
                        write_pos,
                        rope_offset,
                        0.0,
                        rope.base(),
                        rope.scale(),
                        rope.dims(),
                        rope.traditional(),
                        false,
                        false,
                        &mut out_q,
                        &mut out_k_cache,
                        &mut out_v_cache,
                    )
                };
                if ok && !out_q.is_null() && !out_k_cache.is_null() && !out_v_cache.is_null() {
                    let q = MxArray::from_handle(out_q, "fish_audio_qk_rope_kv_store:q")?;
                    let new_k =
                        MxArray::from_handle(out_k_cache, "fish_audio_qk_rope_kv_store:k_cache")?;
                    let new_v =
                        MxArray::from_handle(out_v_cache, "fish_audio_qk_rope_kv_store:v_cache")?;
                    let new_head = slot.write_head + seq_len_usize;
                    let k_all = new_k.slice_axis(2, slot.valid_start as i64, new_head as i64)?;
                    let v_all = new_v.slice_axis(2, slot.valid_start as i64, new_head as i64)?;
                    let new_valid_start = new_head.saturating_sub(max_window).max(slot.valid_start);
                    let update = Some(LayerCacheUpdate::InPlace {
                        k: Some(new_k),
                        v: Some(new_v),
                        valid_start: new_valid_start,
                        write_head: new_head,
                    });
                    let attended = run_sdpa(&q, &k_all, &v_all, self.attn_scale, mask_mode)?
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&[1, seq_len, self.d_model])?;
                    let (h_next, normed_next) =
                        self.finish_attn_and_ffn(&attended, hidden_states, next_norm)?;
                    return Ok((h_next, normed_next, update));
                }
            }
        }

        let fallback_offsets = if self.rope.is_some()
            && self.head_dim % 32 == 0
            && (crate::accelerator::metal_ops_available()
                || crate::accelerator::cuda_ops_available())
        {
            if rope_offsets.is_none() {
                *rope_offsets = Some(MxArray::from_int32(&[rope_offset], &[1])?);
            }
            rope_offsets.as_ref()
        } else {
            None
        };
        let (q, k, v) =
            self.finalize_qkv_from_bthd(&q_bthd, &k_bthd, &v_bthd, rope_offset, fallback_offsets)?;

        let (k_all, v_all, update) = if !advance_cache {
            let (ka, va) = match cache_slot.as_ref() {
                Some(slot) if slot.write_head > slot.valid_start => {
                    let k_prev =
                        slot.k
                            .slice_axis(2, slot.valid_start as i64, slot.write_head as i64)?;
                    let v_prev =
                        slot.v
                            .slice_axis(2, slot.valid_start as i64, slot.write_head as i64)?;
                    (
                        MxArray::concatenate(&k_prev, &k, 2)?,
                        MxArray::concatenate(&v_prev, &v, 2)?,
                    )
                }
                _ => (k, v),
            };
            (ka, va, None)
        } else if max_window == 0 {
            (k, v, Some(LayerCacheUpdate::Clear))
        } else {
            match cache_slot.as_mut() {
                None => {
                    let buf = self.alloc_rolling_buffer(&k, &v, seq_len_usize, max_window)?;
                    (k, v, Some(LayerCacheUpdate::Replace(buf)))
                }
                Some(slot) if slot.write_head + seq_len_usize <= slot.capacity => {
                    // Copy-on-write detach when cloned caches (e.g. `draft()`) share buffers.
                    if slot.shared.load(Ordering::Acquire)
                        || Arc::strong_count(&slot.k.handle) > 1
                        || Arc::strong_count(&slot.v.handle) > 1
                    {
                        slot.k = slot.k.deep_copy()?;
                        slot.v = slot.v.deep_copy()?;
                        slot.shared = Arc::new(AtomicBool::new(false));
                    }
                    let new_head = slot.write_head + seq_len_usize;
                    let (new_k_opt, new_v_opt, ka, va) = if let Ok(write_pos) =
                        i32::try_from(slot.write_head)
                        && let Some((new_k, new_v)) =
                            crate::kernels::kv::store_kv_pair(&slot.k, &slot.v, &k, &v, write_pos)?
                    {
                        let ka = new_k.slice_axis(2, slot.valid_start as i64, new_head as i64)?;
                        let va = new_v.slice_axis(2, slot.valid_start as i64, new_head as i64)?;
                        (Some(new_k), Some(new_v), ka, va)
                    } else {
                        slot.k.slice_assign_axis_inplace(
                            2,
                            slot.write_head as i64,
                            new_head as i64,
                            &k,
                        )?;
                        slot.v.slice_assign_axis_inplace(
                            2,
                            slot.write_head as i64,
                            new_head as i64,
                            &v,
                        )?;
                        let ka = slot
                            .k
                            .slice_axis(2, slot.valid_start as i64, new_head as i64)?;
                        let va = slot
                            .v
                            .slice_axis(2, slot.valid_start as i64, new_head as i64)?;
                        (None, None, ka, va)
                    };
                    let new_valid_start = new_head.saturating_sub(max_window).max(slot.valid_start);
                    (
                        ka,
                        va,
                        Some(LayerCacheUpdate::InPlace {
                            k: new_k_opt,
                            v: new_v_opt,
                            valid_start: new_valid_start,
                            write_head: new_head,
                        }),
                    )
                }
                Some(slot) => {
                    let hist_len = slot.write_head.saturating_sub(slot.valid_start);
                    let (ka, va) = if hist_len > 0 {
                        let k_prev = slot.k.slice_axis(
                            2,
                            slot.valid_start as i64,
                            slot.write_head as i64,
                        )?;
                        let v_prev = slot.v.slice_axis(
                            2,
                            slot.valid_start as i64,
                            slot.write_head as i64,
                        )?;
                        (
                            MxArray::concatenate(&k_prev, &k, 2)?,
                            MxArray::concatenate(&v_prev, &v, 2)?,
                        )
                    } else {
                        (k, v)
                    };
                    let total_k = hist_len + seq_len_usize;
                    let buf = self.alloc_rolling_buffer(&ka, &va, total_k, max_window)?;
                    (ka, va, Some(LayerCacheUpdate::Replace(buf)))
                }
            }
        };

        let attended = run_sdpa(&q, &k_all, &v_all, self.attn_scale, mask_mode)?
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[1, seq_len, self.d_model])?;
        let (h_next, normed_next) =
            self.finish_attn_and_ffn(&attended, hidden_states, next_norm)?;
        Ok((h_next, normed_next, update))
    }
}

/// Shared Fish Audio 3-stage Conv2d + causal sliding-window RoPE Transformer audio encoder.
///
/// Used by both `fishaudio/realtime1-mini-thinker` (`output_dim = 2048`) and
/// `fishaudio/realtime1-mini-atd` (`output_dim = 2560`).
pub struct FishCausalAudioEncoder {
    config: FishAudioEncoderConfig,
    conv2d1: Conv2dBiasGelu,
    conv2d2: Conv2dBiasGelu,
    conv2d3: Conv2dBiasGelu,
    conv_out: Linear,
    layers: Vec<FishAudioEncoderLayer>,
    ln_post: LayerNorm,
    /// Biasless `proj1` (`proj1_bias` is fused into `Activations::bias_gelu_exact`).
    proj1: Linear,
    proj1_bias: MxArray,
    proj2: Linear,
    dtype: DType,
}

impl FishCausalAudioEncoder {
    /// Load `FishCausalAudioEncoder` from a weight map under `prefix` (e.g. `"audio_encoder."` or `""`).
    pub fn from_weights(
        config: FishAudioEncoderConfig,
        weights: &HashMap<String, MxArray>,
        prefix: &str,
    ) -> Result<Self> {
        config.validate()?;

        let normalized_prefix = if prefix.is_empty() || prefix.ends_with('.') {
            prefix.to_owned()
        } else {
            format!("{prefix}.")
        };

        let ds = config.downsample_hidden_size;
        let (conv2d1, dtype) = load_conv2d(weights, &normalized_prefix, "conv2d1", ds, 1)?;
        let (conv2d2, _) = load_conv2d(weights, &normalized_prefix, "conv2d2", ds, ds)?;
        let (conv2d3, _) = load_conv2d(weights, &normalized_prefix, "conv2d3", ds, ds)?;

        let conv_out = load_linear(
            weights,
            &normalized_prefix,
            "conv_out",
            config.d_model,
            config.conv_out_in_features(),
            false,
        )?;

        let layers = (0..config.encoder_layers)
            .map(|idx| {
                FishAudioEncoderLayer::from_weights(
                    &config,
                    weights,
                    &normalized_prefix,
                    idx,
                    dtype,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let ln_post = load_layer_norm(weights, &normalized_prefix, "ln_post", config.d_model)?;
        let proj_hidden = config.proj_hidden_size();
        let (proj1, proj1_bias) = load_linear_split_bias(
            weights,
            &normalized_prefix,
            "proj1",
            proj_hidden,
            config.d_model,
        )?;
        let proj2 = load_linear(
            weights,
            &normalized_prefix,
            "proj2",
            config.output_dim,
            proj_hidden,
            true,
        )?;

        Ok(Self {
            config,
            conv2d1,
            conv2d2,
            conv2d3,
            conv_out,
            layers,
            ln_post,
            proj1,
            proj1_bias,
            proj2,
            dtype,
        })
    }

    /// Return all resident weight/bias arrays owned by this encoder (including transposed
    /// OHWI conv weights and stacked QKV projections) for eager load-time materialization.
    pub fn weight_arrays(&self) -> Vec<MxArray> {
        let mut out = Vec::with_capacity(13 + self.layers.len() * 12);
        for conv in [&self.conv2d1, &self.conv2d2, &self.conv2d3] {
            out.push(conv.weight_ohwi.clone());
            out.push(conv.bias.clone());
        }
        out.push(self.conv_out.get_weight());
        for layer in &self.layers {
            layer.collect_weight_arrays(&mut out);
        }
        out.push(self.ln_post.get_weight());
        out.push(self.ln_post.get_bias());
        out.push(self.proj1.get_weight());
        out.push(self.proj1_bias.clone());
        out.push(self.proj2.get_weight());
        if let Some(b) = self.proj2.get_bias() {
            out.push(b);
        }
        out
    }

    /// Encoder configuration.
    pub fn config(&self) -> &FishAudioEncoderConfig {
        &self.config
    }

    /// Compute dtype of the encoder weights.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Maximum tokens per independent attention segment in `"block"` mode, or `None` in `"sample"` mode.
    pub fn block_segment_capacity(&self) -> Option<usize> {
        if self.config.attention_segment_mode != "block" {
            return None;
        }
        let window = self.config.conv_block_frames();
        if window == 0 {
            return None;
        }
        let ratio = self.config.n_window_infer / window;
        let full_block_t_dim = get_feat_extract_output_lengths(window);
        let seg_cap = full_block_t_dim.checked_mul(ratio)?;
        (seg_cap > 0).then_some(seg_cap)
    }

    /// Validate that appending `additional_tokens` starting at `current_position` fits within
    /// `max_source_positions` (per segment in `"block"` mode, cumulatively in `"sample"` mode)
    /// and that every local RoPE offset fits in `i32`.
    pub fn validate_streaming_capacity(
        &self,
        current_position: usize,
        additional_tokens: usize,
    ) -> Result<()> {
        let next_position = current_position
            .checked_add(additional_tokens)
            .ok_or_else(|| Error::from_reason("FishCausalAudioEncoder: position overflow"))?;

        if let Some(seg_cap) = self.block_segment_capacity() {
            // Splitting `[current_position .. current_position + additional_tokens)` across
            // `seg_cap` boundaries produces a first sub-slice `[local_pos .. local_pos + first_take)`
            // followed (if crossing a boundary) by segments starting at local position 0 of length
            // `<= seg_cap`. Crossing a boundary implies `local_pos + first_take == seg_cap`, so
            // checking this first sub-slice validates the maximum `local_pos + take` and maximum
            // `local_pos` across every sub-slice in O(1).
            let local_pos = current_position % seg_cap;
            let first_take = (seg_cap - local_pos).min(additional_tokens);
            let seg_end = local_pos + first_take;
            if seg_end > self.config.max_source_positions {
                return Err(Error::from_reason(format!(
                    "FishCausalAudioEncoder: block segment position {seg_end} exceeds max_source_positions={}",
                    self.config.max_source_positions
                )));
            }
            i32::try_from(local_pos).map_err(|_| {
                Error::from_reason("FishCausalAudioEncoder: RoPE offset overflows i32")
            })?;
            Ok(())
        } else {
            if next_position > self.config.max_source_positions {
                return Err(Error::from_reason(format!(
                    "FishCausalAudioEncoder: streaming position {next_position} exceeds max_source_positions={}",
                    self.config.max_source_positions
                )));
            }
            i32::try_from(current_position).map_err(|_| {
                Error::from_reason("FishCausalAudioEncoder: RoPE offset overflows i32")
            })?;
            Ok(())
        }
    }

    /// Allocate a fresh per-session rolling KV cache sized to each layer's left attention window.
    pub fn create_streaming_cache(&self) -> FishAudioEncoderCache {
        let max_windows = self
            .layers
            .iter()
            .map(|layer| match layer.window_size {
                None => self.config.max_source_positions,
                Some((left, _)) if left < 0 => self.config.max_source_positions,
                Some((left, _)) => left as usize,
            })
            .collect();
        FishAudioEncoderCache::new(max_windows)
    }

    /// Pack `[n_mels, total_frames]` into `2 * n_window` (100-frame) blocks with
    /// `pad_width = min(total_frames, 100)`, run Conv2d1..3 + GELU + `conv_out`,
    /// and return `(stem_tokens [total_tokens, d_model], block_t_dim)`.
    fn run_conv_stem(&self, mel: &MxArray) -> Result<(MxArray, usize)> {
        let shape = mel.shape()?;
        if shape.len() != 2 || shape[0] != self.config.num_mel_bins as i64 {
            return Err(Error::from_reason(format!(
                "FishCausalAudioEncoder: expected mel [n_mels={}, frames], got {:?}",
                self.config.num_mel_bins,
                shape.as_ref()
            )));
        }
        let total_frames = shape[1] as usize;
        if total_frames == 0 {
            return Ok((
                MxArray::zeros(&[0, self.config.d_model as i64], Some(self.dtype))?,
                0,
            ));
        }

        let window = self.config.conv_block_frames();
        let num_blocks = total_frames.div_ceil(window);
        let pad_width = total_frames.min(window);
        let padded_total_frames = num_blocks * pad_width;
        let pad_right = padded_total_frames - total_frames;

        // Pad before casting to compute dtype so BF16/F16 never promote back to F32.
        let padded = if pad_right > 0 {
            if mel.dtype()? == DType::Float32 {
                let pad_right_i32 = i32::try_from(pad_right).map_err(|_| {
                    Error::from_reason("FishCausalAudioEncoder: conv padding overflows i32")
                })?;
                mel.pad(&[0, 0, 0, pad_right_i32], 0.0)?
            } else {
                let zeros = MxArray::zeros(
                    &[self.config.num_mel_bins as i64, pad_right as i64],
                    Some(mel.dtype()?),
                )?;
                MxArray::concatenate(mel, &zeros, 1)?
            }
        } else {
            mel.clone()
        };

        let typed = if padded.dtype()? == self.dtype {
            padded
        } else {
            padded.astype(self.dtype)?
        };

        // [n_mels, num_blocks, pad_width] -> [num_blocks, n_mels, pad_width, 1] (NHWC)
        let blocks = typed
            .reshape(&[
                self.config.num_mel_bins as i64,
                num_blocks as i64,
                pad_width as i64,
            ])?
            .transpose(Some(&[1, 0, 2]))?
            .reshape(&[
                num_blocks as i64,
                self.config.num_mel_bins as i64,
                pad_width as i64,
                1,
            ])?;

        let chunk_cap = self.config.conv_chunksize;
        let mut stem_parts = Vec::with_capacity(num_blocks.div_ceil(chunk_cap));
        let mut block_t_dim = 0usize;

        for start in (0..num_blocks).step_by(chunk_cap) {
            let end = (start + chunk_cap).min(num_blocks);
            let slice = if start == 0 && end == num_blocks {
                blocks.clone()
            } else {
                blocks.slice_axis(0, start as i64, end as i64)?
            };
            let x = self.conv2d1.forward(&slice)?;
            let x = self.conv2d2.forward(&x)?;
            let x = self.conv2d3.forward(&x)?;

            let b_chunk = x.shape_at(0)?;
            let f_dim = x.shape_at(1)?;
            let t_dim = x.shape_at(2)?;
            let c_dim = x.shape_at(3)?;
            block_t_dim = t_dim as usize;

            // NHWC [B, F', T', C] -> [B, T', C, F'] -> [B, T', C * F'] (matching PyTorch permute(0, 3, 1, 2))
            let flat =
                x.transpose(Some(&[0, 2, 3, 1]))?
                    .reshape(&[b_chunk, t_dim, c_dim * f_dim])?;
            stem_parts.push(self.conv_out.forward(&flat)?);
        }

        let projected = if stem_parts.len() == 1 {
            match stem_parts.pop() {
                Some(only) => only,
                None => {
                    return Err(Error::from_reason(
                        "FishCausalAudioEncoder: empty conv stem output",
                    ));
                }
            }
        } else {
            let refs: Vec<&MxArray> = stem_parts.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?
        };

        let flat_tokens = num_blocks * block_t_dim;
        let total_tokens = get_feat_extract_output_lengths(total_frames);
        let tokens = projected.reshape(&[flat_tokens as i64, self.config.d_model as i64])?;
        let trimmed = if total_tokens < flat_tokens {
            tokens.slice_axis(0, 0, total_tokens as i64)?
        } else {
            tokens
        };
        Ok((trimmed, block_t_dim))
    }

    /// Run all encoder layers and `ln_post` over a contiguous segment `[seg_len, d_model]`,
    /// returning the `ln_post`-normalized tensor `[seg_len, d_model]`.
    fn run_segment_transformer(&self, segment: &MxArray) -> Result<MxArray> {
        let seg_len = segment.shape_at(0)? as usize;
        if seg_len > self.config.max_source_positions {
            return Err(Error::from_reason(format!(
                "FishCausalAudioEncoder: segment length {seg_len} exceeds max_source_positions={}",
                self.config.max_source_positions
            )));
        }
        if self.layers.is_empty() {
            return self.ln_post.forward(segment);
        }

        let mut h = segment.reshape(&[1, seg_len as i64, self.config.d_model as i64])?;
        let mut normed = self.layers[0].self_attn_layer_norm.forward(&h)?;
        let mut cached_mask: Option<(Option<(i32, i32)>, AttentionMaskMode)> = None;
        let rope_offsets = ((crate::accelerator::metal_ops_available()
            || crate::accelerator::cuda_ops_available())
            && self.layers[0].rope.is_some()
            && self.layers[0].head_dim % 32 == 0)
            .then(|| MxArray::from_int32(&[0], &[1]))
            .transpose()?;

        for (index, layer) in self.layers.iter().enumerate() {
            let need_rebuild = match &cached_mask {
                Some((win, _)) => *win != layer.window_size,
                None => true,
            };
            if need_rebuild {
                let mask_mode = build_offline_window_mask(seg_len, layer.window_size)?;
                cached_mask = Some((layer.window_size, mask_mode));
            }
            let mask_mode = match &cached_mask {
                Some((_, mode)) => mode,
                None => {
                    return Err(Error::from_reason(
                        "FishCausalAudioEncoder: missing cached offline attention mask",
                    ));
                }
            };
            let next_norm = if index + 1 < self.layers.len() {
                &self.layers[index + 1].self_attn_layer_norm
            } else {
                &self.ln_post
            };
            let (h_next, normed_next) = layer.forward_segment_fused(
                &h,
                &normed,
                next_norm,
                mask_mode,
                rope_offsets.as_ref(),
            )?;
            h = h_next;
            normed = normed_next;
        }

        normed.reshape(&[seg_len as i64, self.config.d_model as i64])
    }

    /// Run layers `0..num_layers-1` on the full segment and the final layer + `ln_post`
    /// exclusively on tokens `[start..end)`, returning `[end - start, d_model]`.
    fn run_segment_transformer_slice_tail(
        &self,
        segment: &MxArray,
        start: usize,
        end: usize,
    ) -> Result<MxArray> {
        let seg_len = segment.shape_at(0)? as usize;
        if seg_len > self.config.max_source_positions {
            return Err(Error::from_reason(format!(
                "FishCausalAudioEncoder: segment length {seg_len} exceeds max_source_positions={}",
                self.config.max_source_positions
            )));
        }
        if self.layers.is_empty() {
            let sliced = segment.slice_axis(0, start as i64, end as i64)?;
            return self.ln_post.forward(&sliced);
        }
        if start == 0 && end == seg_len {
            return self.run_segment_transformer(segment);
        }

        let mut h = segment.reshape(&[1, seg_len as i64, self.config.d_model as i64])?;
        let mut normed = self.layers[0].self_attn_layer_norm.forward(&h)?;
        let mut cached_mask: Option<(Option<(i32, i32)>, AttentionMaskMode)> = None;
        let last_idx = self.layers.len() - 1;
        let rope_offsets = (last_idx > 0
            && (crate::accelerator::metal_ops_available()
                || crate::accelerator::cuda_ops_available())
            && self.layers[0].rope.is_some()
            && self.layers[0].head_dim % 32 == 0)
            .then(|| MxArray::from_int32(&[0], &[1]))
            .transpose()?;

        for index in 0..last_idx {
            let layer = &self.layers[index];
            let need_rebuild = match &cached_mask {
                Some((win, _)) => *win != layer.window_size,
                None => true,
            };
            if need_rebuild {
                let mask_mode = build_offline_window_mask(seg_len, layer.window_size)?;
                cached_mask = Some((layer.window_size, mask_mode));
            }
            let mask_mode = match &cached_mask {
                Some((_, mode)) => mode,
                None => {
                    return Err(Error::from_reason(
                        "FishCausalAudioEncoder: missing cached offline attention mask",
                    ));
                }
            };
            let next_norm = &self.layers[index + 1].self_attn_layer_norm;
            let (h_next, normed_next) = layer.forward_segment_fused(
                &h,
                &normed,
                next_norm,
                mask_mode,
                rope_offsets.as_ref(),
            )?;
            h = h_next;
            normed = normed_next;
        }

        self.layers[last_idx].forward_tail_final_layer(&h, &normed, &self.ln_post, start, end)
    }

    fn project_from_normed(&self, normed_post: &MxArray) -> Result<MxArray> {
        let p1_mm = self.proj1.forward(normed_post)?;
        let projected = Activations::bias_gelu_exact(&p1_mm, &self.proj1_bias)?;
        self.proj2.forward(&projected)
    }

    /// Encode a log-mel spectrogram `[n_mels, total_frames]` into `[total_tokens, output_dim]`.
    pub fn forward(&self, mel: &MxArray) -> Result<MxArray> {
        let (stem, block_t_dim) = self.run_conv_stem(mel)?;
        let total_tokens = stem.shape_at(0)? as usize;
        if total_tokens == 0 {
            return MxArray::zeros(&[0, self.config.output_dim as i64], Some(self.dtype));
        }

        let post_normed = if self.config.attention_segment_mode == "block" {
            let ratio = self.config.n_window_infer / self.config.conv_block_frames();
            let seg_cap = block_t_dim * ratio;
            if seg_cap == 0 || total_tokens <= seg_cap {
                self.run_segment_transformer(&stem)?
            } else {
                let mut outputs = Vec::with_capacity(total_tokens.div_ceil(seg_cap));
                for start in (0..total_tokens).step_by(seg_cap) {
                    let end = (start + seg_cap).min(total_tokens);
                    let seg = stem.slice_axis(0, start as i64, end as i64)?;
                    outputs.push(self.run_segment_transformer(&seg)?);
                }
                let refs: Vec<&MxArray> = outputs.iter().collect();
                MxArray::concatenate_many(refs, Some(0))?
            }
        } else {
            self.run_segment_transformer(&stem)?
        };

        self.project_from_normed(&post_normed)
    }

    /// Encode `[n_mels, total_frames]` and return only output tokens `[start..end)` with shape
    /// `[end - start, output_dim]`, mathematically identical to `forward(mel).slice_axis(0, start, end)`.
    ///
    /// Runs layers `0..num_layers - 1` over all tokens so attention context is identical, then
    /// computes final-layer Q, SDPA, `out_proj`, FFN, `ln_post`, and `proj1`/`proj2` exclusively
    /// on `[start..end)`. For ATD (`[35..39)` of `39`), this skips 89.7% of final-layer +
    /// projector compute.
    pub fn forward_slice_tail(&self, mel: &MxArray, start: usize, end: usize) -> Result<MxArray> {
        let (stem, block_t_dim) = self.run_conv_stem(mel)?;
        let total_tokens = stem.shape_at(0)? as usize;
        if start > end || end > total_tokens {
            return Err(Error::from_reason(format!(
                "FishCausalAudioEncoder::forward_slice_tail: invalid slice [{start}, {end}) for total_tokens={total_tokens}"
            )));
        }
        if start == end {
            return MxArray::zeros(&[0, self.config.output_dim as i64], Some(self.dtype));
        }

        let post_normed = if self.config.attention_segment_mode == "block" {
            let ratio = self.config.n_window_infer / self.config.conv_block_frames();
            let seg_cap = block_t_dim * ratio;
            if seg_cap == 0 || total_tokens <= seg_cap {
                self.run_segment_transformer_slice_tail(&stem, start, end)?
            } else {
                let mut outputs = Vec::new();
                for seg_start in (0..total_tokens).step_by(seg_cap) {
                    let seg_end = (seg_start + seg_cap).min(total_tokens);
                    if seg_end <= start || seg_start >= end {
                        continue;
                    }
                    let local_start = start.saturating_sub(seg_start);
                    let local_end = end.min(seg_end) - seg_start;
                    let seg = stem.slice_axis(0, seg_start as i64, seg_end as i64)?;
                    outputs.push(self.run_segment_transformer_slice_tail(
                        &seg,
                        local_start,
                        local_end,
                    )?);
                }
                if outputs.len() == 1 {
                    match outputs.pop() {
                        Some(only) => only,
                        None => {
                            return Err(Error::from_reason(
                                "FishCausalAudioEncoder::forward_slice_tail: empty block output",
                            ));
                        }
                    }
                } else {
                    let refs: Vec<&MxArray> = outputs.iter().collect();
                    MxArray::concatenate_many(refs, Some(0))?
                }
            }
        } else {
            self.run_segment_transformer_slice_tail(&stem, start, end)?
        };

        self.project_from_normed(&post_normed)
    }

    /// Run all encoder layers and `ln_post` over one streaming stem slice `[slice_tokens, d_model]`
    /// starting at `rope_offset` against `cache_layers`, committing layer cache updates atomically
    /// iff `advance_cache` is true.
    fn run_streaming_stem_slice(
        &self,
        stem_slice: &MxArray,
        rope_offset: i32,
        cache_layers: &mut [Option<LayerKvBuffer>],
        max_windows: &[usize],
        advance_cache: bool,
    ) -> Result<MxArray> {
        let slice_tokens = stem_slice.shape_at(0)? as usize;
        let mut h = stem_slice.reshape(&[1, slice_tokens as i64, self.config.d_model as i64])?;
        let mut normed = self.layers[0].self_attn_layer_norm.forward(&h)?;
        let mut pending_updates: Vec<LayerCacheUpdate> = if advance_cache {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };
        let mut cached_mask: Option<(usize, Option<(i32, i32)>, AttentionMaskMode)> = None;
        let mut rope_offsets: Option<MxArray> = None;

        for (idx, layer) in self.layers.iter().enumerate() {
            let hist_len = cache_layers[idx]
                .as_ref()
                .map_or(0, |buf| buf.write_head.saturating_sub(buf.valid_start));

            let need_rebuild = match &cached_mask {
                Some((h_len, win, _)) => *h_len != hist_len || *win != layer.window_size,
                None => true,
            };
            if need_rebuild {
                let mask_mode =
                    build_streaming_window_mask(slice_tokens, hist_len, layer.window_size)?;
                cached_mask = Some((hist_len, layer.window_size, mask_mode));
            }
            let mask_mode = match &cached_mask {
                Some((_, _, mode)) => mode,
                None => {
                    return Err(Error::from_reason(
                        "FishCausalAudioEncoder: missing cached streaming attention mask",
                    ));
                }
            };

            let next_norm = if idx + 1 < self.layers.len() {
                &self.layers[idx + 1].self_attn_layer_norm
            } else {
                &self.ln_post
            };
            let (next_h, next_normed, update) = layer.forward_streaming_fused(
                &h,
                &normed,
                next_norm,
                rope_offset,
                &mut rope_offsets,
                &mut cache_layers[idx],
                mask_mode,
                max_windows[idx],
                advance_cache,
            )?;
            h = next_h;
            normed = next_normed;
            if let Some(upd) = update {
                pending_updates.push(upd);
            }
        }

        // Commit atomically after every layer succeeds.
        if advance_cache {
            for (slot, update) in cache_layers.iter_mut().zip(pending_updates) {
                match update {
                    LayerCacheUpdate::Clear => *slot = None,
                    LayerCacheUpdate::InPlace {
                        k,
                        v,
                        valid_start,
                        write_head,
                    } => {
                        if let Some(buf) = slot.as_mut() {
                            if let Some(new_k) = k {
                                buf.k = new_k;
                            }
                            if let Some(new_v) = v {
                                buf.v = new_v;
                            }
                            buf.valid_start = valid_start;
                            buf.write_head = write_head;
                        }
                    }
                    LayerCacheUpdate::Replace(buf) => *slot = Some(buf),
                }
            }
        }

        normed.reshape(&[slice_tokens as i64, self.config.d_model as i64])
    }

    /// Encode one causal mel chunk `[n_mels, frames]` against a rolling `cache`.
    ///
    /// Successive calls over 100-frame blocks (plus any trailing sub-100-frame tail) with
    /// `advance_cache = true` are numerically equivalent to offline [`Self::forward`] over the
    /// concatenated spectrogram. Passing `advance_cache = false` encodes a speculative tail
    /// without mutating `cache`.
    pub fn forward_streaming(
        &self,
        mel: &MxArray,
        cache: &mut FishAudioEncoderCache,
        advance_cache: bool,
    ) -> Result<MxArray> {
        if cache.layers.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "FishCausalAudioEncoder: cache layer count ({}) does not match encoder layers ({})",
                cache.layers.len(),
                self.layers.len()
            )));
        }

        let shape = mel.shape()?;
        if shape.len() != 2 || shape[0] != self.config.num_mel_bins as i64 {
            return Err(Error::from_reason(format!(
                "FishCausalAudioEncoder: expected mel chunk [n_mels={}, frames], got {:?}",
                self.config.num_mel_bins,
                shape.as_ref()
            )));
        }

        let orig_frames = shape[1] as usize;
        if orig_frames == 0 {
            return MxArray::zeros(&[0, self.config.output_dim as i64], Some(self.dtype));
        }

        // Validate all layer windows before starting so non-causal layers fail cleanly.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            match layer.window_size {
                None => {
                    return Err(Error::from_reason(format!(
                        "FishCausalAudioEncoder: layer {layer_idx} has full bidirectional attention (window_size=None); streaming mode requires causal attention (right=0)"
                    )));
                }
                Some((left, right)) if right != 0 => {
                    return Err(Error::from_reason(format!(
                        "FishCausalAudioEncoder: layer {layer_idx} has non-causal window_size=({left}, {right}); streaming mode requires causal attention (right=0)"
                    )));
                }
                Some(_) => {}
            }
        }

        let window = self.config.conv_block_frames();
        // Match offline pack_audio_blocks padding: when a sub-window tail follows at least
        // one prior chunk (cache.position > 0), offline Conv2d pads the tail block with zeros
        // to `window` (100) frames before conv2d1 so conv2d2/3 boundary frames see
        // `gelu(conv1.bias)` rather than 0.
        let (stem, _) = if cache.position > 0 && orig_frames < window {
            let pad_right = window - orig_frames;
            let padded_mel = if mel.dtype()? == DType::Float32 {
                let pad_right_i32 = i32::try_from(pad_right).map_err(|_| {
                    Error::from_reason("FishCausalAudioEncoder: streaming padding overflows i32")
                })?;
                mel.pad(&[0, 0, 0, pad_right_i32], 0.0)?
            } else {
                let zeros = MxArray::zeros(
                    &[self.config.num_mel_bins as i64, pad_right as i64],
                    Some(mel.dtype()?),
                )?;
                MxArray::concatenate(mel, &zeros, 1)?
            };
            let (hidden_all, block_t_dim) = self.run_conv_stem(&padded_mel)?;
            let num_tokens = get_feat_extract_output_lengths(orig_frames) as i64;
            (hidden_all.slice_axis(0, 0, num_tokens)?, block_t_dim)
        } else {
            self.run_conv_stem(mel)?
        };

        let num_tokens = stem.shape_at(0)? as usize;
        if num_tokens == 0 {
            return MxArray::zeros(&[0, self.config.output_dim as i64], Some(self.dtype));
        }

        self.validate_streaming_capacity(cache.position, num_tokens)?;
        let next_position = cache
            .position
            .checked_add(num_tokens)
            .ok_or_else(|| Error::from_reason("FishCausalAudioEncoder: position overflow"))?;

        let post_2d = match self.block_segment_capacity() {
            None => {
                // `"sample"` mode: single-pass streaming over the full stem.
                let rope_offset = i32::try_from(cache.position).map_err(|_| {
                    Error::from_reason("FishCausalAudioEncoder: RoPE offset overflows i32")
                })?;

                if self.layers.is_empty() {
                    let post = self.ln_post.forward(&stem)?;
                    if advance_cache {
                        cache.position = next_position;
                    }
                    return self.project_from_normed(&post);
                }

                let post = self.run_streaming_stem_slice(
                    &stem,
                    rope_offset,
                    &mut cache.layers,
                    &cache.max_windows,
                    advance_cache,
                )?;
                if advance_cache {
                    cache.position = next_position;
                }
                post
            }
            Some(block_seg_cap) => {
                // `"block"` mode: split at every `block_seg_cap` boundary so each segment restarts
                // with empty KV history and local RoPE position 0, matching offline `forward()`.
                let mut slices = Vec::new();
                let mut cursor = 0usize;
                while cursor < num_tokens {
                    let cur_global = cache.position + cursor;
                    let local_pos = cur_global % block_seg_cap;
                    let take = (block_seg_cap - local_pos).min(num_tokens - cursor);
                    let rope_offset = i32::try_from(local_pos).map_err(|_| {
                        Error::from_reason("FishCausalAudioEncoder: RoPE offset overflows i32")
                    })?;
                    slices.push((cursor, take, local_pos, rope_offset));
                    cursor += take;
                }

                if self.layers.is_empty() {
                    let post = self.ln_post.forward(&stem)?;
                    if advance_cache {
                        cache.position = next_position;
                    }
                    return self.project_from_normed(&post);
                }

                let mut outputs = Vec::with_capacity(slices.len());
                let mut next_layers: Option<Vec<Option<LayerKvBuffer>>> = None;

                for &(start, take, local_pos, rope_offset) in &slices {
                    let is_last = start + take == num_tokens;
                    let ends_at_boundary = local_pos + take == block_seg_cap;
                    let keep_cache_after = advance_cache && is_last && !ends_at_boundary;

                    let sub_stem = if start == 0 && take == num_tokens {
                        stem.clone()
                    } else {
                        stem.slice_axis(0, start as i64, (start + take) as i64)?
                    };

                    let post_slice = if local_pos == 0 {
                        let mut fresh_layers = vec![None; self.layers.len()];
                        let out = self.run_streaming_stem_slice(
                            &sub_stem,
                            rope_offset,
                            &mut fresh_layers,
                            &cache.max_windows,
                            keep_cache_after,
                        )?;
                        if keep_cache_after {
                            next_layers = Some(fresh_layers);
                        }
                        out
                    } else {
                        self.run_streaming_stem_slice(
                            &sub_stem,
                            rope_offset,
                            &mut cache.layers,
                            &cache.max_windows,
                            keep_cache_after,
                        )?
                    };
                    outputs.push(post_slice);
                }

                if advance_cache {
                    if let Some(fresh_layers) = next_layers {
                        cache.layers = fresh_layers;
                    } else if next_position.is_multiple_of(block_seg_cap) {
                        cache.layers.fill(None);
                    }
                    cache.position = next_position;
                }

                if outputs.len() == 1 {
                    match outputs.pop() {
                        Some(only) => only,
                        None => {
                            return Err(Error::from_reason(
                                "FishCausalAudioEncoder: empty block streaming output",
                            ));
                        }
                    }
                } else {
                    let refs: Vec<&MxArray> = outputs.iter().collect();
                    MxArray::concatenate_many(refs, Some(0))?
                }
            }
        };

        self.project_from_normed(&post_2d)
    }
}
