//! Qwen3-VL Vision Transformer (`Qwen3VLVisionModel`) with DeepStack multi-scale mergers.
//!
//! Exact match to HuggingFace `transformers` (`modeling_qwen3_vl.py`) and `mmproj-BF16.gguf`:
//! - Patch embed (`Linear(1536 -> 1152, bias=True)` from stacked `[w0, w1]` + bias)
//! - Learned 2D position embeddings (`Float32 [2304, 1152]`) resampled with
//!   `fast_pos_embed_interpolate` (`align_corners = true`, spatial-merge-block order) in FP32,
//!   cast to BF16 and added to `patch_embed(pixel_values)`
//! - 2D Vision RoPE (`head_dim = 72`, `rotary_dim = 36`, `half_rotary = 18`, `theta = 10000.0`)
//! - 27 full-attention ViT blocks (no windowing; per-image `cu_seqlens` with `SegmentBucket`
//!   batching, `LayerNorm(1152, eps=1e-6)`, fused `attn_qkv` -> Metal/CUDA QKV+RoPE split,
//!   `ffn_up -> gelu_pytorch_tanh -> ffn_down`)
//! - Final patch merger (`use_postshuffle_norm = false`: `LayerNorm(1152)` -> `reshape(-1, 4608)`
//!   -> `fc1(4608->4608)` -> exact `GELU` -> `fc2(4608->4096)`)
//! - DeepStack patch mergers at blocks `[8, 16, 24]` (`use_postshuffle_norm = true`:
//!   `reshape(-1, 4608)` -> `LayerNorm(4608)` -> `fc1(4608->4608)` -> exact `GELU` -> `fc2(4608->4096)`)

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray, scaled_dot_product_attention};
use crate::nn::{Activations, LayerNorm, Linear};
use crate::vision::rope_vision::{
    apply_rotary_pos_emb_vision_precomputed, precompute_rotary_cos_sin,
    precompute_rotary_cos_sin_half,
};

use super::config::Qwen3VlVisionConfig;

/// Interval (in ViT blocks) between non-blocking async pipeline flushes
/// (`flush_graph_barrier_with_context`) so Metal dispatches work early and recycles
/// intermediate buffers without stalling CPU graph construction.
const VIT_PIPELINE_FLUSH_INTERVAL: usize = 6;

/// Apply tanh GELU approximation (`gelu_pytorch_tanh`), preferring the AOT Metal/CUDA
/// kernel when available and falling back to [`Activations::gelu`] elsewhere.
#[inline]
fn apply_gelu_approx_metal_or_fallback(x: &MxArray) -> Result<MxArray> {
    if crate::accelerator::metal_ops_available()
        || crate::models::qwen_image::transformer_21::qwen_image_cuda_fast_enabled()
    {
        // SAFETY: `x` is a live `MxArray` handle; null bias denotes no additive bias.
        let handle = unsafe {
            sys::mlx_qwen_image_bias_gelu_approx(x.as_raw_ptr().cast_const(), std::ptr::null())
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "qwen3_vl_vision_gelu_approx");
        }
    }
    Activations::gelu(x)
}

/// Contiguous run of equal-length attention segments in `cu_seqlens`,
/// batched into a single `[count, num_heads, seg_len, head_dim]` SDPA call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegmentBucket {
    start: i64,
    end: i64,
    count: i64,
    seg_len: i64,
}

fn bucket_cu_seqlens(cu_seqlens: &[i64]) -> Result<Vec<SegmentBucket>> {
    let mut buckets: Vec<SegmentBucket> = Vec::new();
    for window in cu_seqlens.windows(2) {
        let start = window[0];
        let end = window[1];
        if end <= start {
            continue;
        }
        let seg_len = end - start;
        if let Some(last) = buckets.last_mut()
            && last.end == start
            && last.seg_len == seg_len
        {
            last.end = end;
            last.count += 1;
        } else {
            buckets.push(SegmentBucket {
                start,
                end,
                count: 1,
                seg_len,
            });
        }
    }
    if buckets.is_empty() {
        return Err(Error::from_reason(
            "Qwen3-VL vision attention received empty cu_seqlens segments",
        ));
    }
    Ok(buckets)
}

fn tile_half_cos_sin(cos: &MxArray, sin: &MxArray) -> Result<(MxArray, MxArray)> {
    let half_dim = cos.shape_at(1)?;
    let cos_3d = cos.reshape(&[-1, 1, half_dim])?;
    let sin_3d = sin.reshape(&[-1, 1, half_dim])?;
    let cos_full = MxArray::tile(&cos_3d, &[1, 1, 2])?;
    let sin_full = MxArray::tile(&sin_3d, &[1, 1, 2])?;
    Ok((cos_full, sin_full))
}

fn add_residual_layer_norm(
    norm: &LayerNorm,
    x: &MxArray,
    residual: &MxArray,
) -> Result<(MxArray, MxArray)> {
    if let Some(pair) = norm.forward_bias_residual_add(x, None, residual) {
        return Ok(pair);
    }
    let h = residual.add(x)?;
    let normed = norm.forward(&h)?;
    Ok((h, normed))
}

/// QKV projection supporting both fused `attn_qkv` and split `attn_{q,k,v}` checkpoints.
pub enum VisionQkvProj {
    Split { q: Linear, k: Linear, v: Linear },
    Fused(Linear),
}

/// Multi-head self-attention for a Qwen3-VL vision block (full per-image attention).
pub struct Qwen3VlVisionAttention {
    pub qkv: VisionQkvProj,
    pub proj: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f64,
}

impl Qwen3VlVisionAttention {
    pub fn new(qkv: VisionQkvProj, proj: Linear, num_heads: usize, head_dim: usize) -> Self {
        Self {
            qkv,
            proj,
            num_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    fn try_fused_qkv_rope_split(
        &self,
        qkv: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        batch_segments: i64,
    ) -> Option<(MxArray, MxArray, MxArray)> {
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda && crate::accelerator::metal_ops_available();
        if (!use_cuda && !use_metal)
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || batch_segments < 1
        {
            return None;
        }
        let num_heads = i32::try_from(self.num_heads).ok()?;
        let head_dim = i32::try_from(self.head_dim).ok()?;
        let batch_segments_i32 = i32::try_from(batch_segments).ok()?;
        let mut out_q = std::ptr::null_mut();
        let mut out_k = std::ptr::null_mut();
        let mut out_v = std::ptr::null_mut();
        // SAFETY: all input handles are valid live MxArray pointers and output slots are writable.
        let ok = unsafe {
            if use_cuda {
                sys::mlx_vision_qkv_rope_split_cuda(
                    qkv.as_raw_ptr().cast_const(),
                    cos.as_raw_ptr().cast_const(),
                    sin.as_raw_ptr().cast_const(),
                    num_heads,
                    head_dim,
                    batch_segments_i32,
                    &mut out_q,
                    &mut out_k,
                    &mut out_v,
                )
            } else {
                sys::mlx_qwen_image_vision_qkv_rope_split(
                    qkv.as_raw_ptr().cast_const(),
                    cos.as_raw_ptr().cast_const(),
                    sin.as_raw_ptr().cast_const(),
                    num_heads,
                    head_dim,
                    batch_segments_i32,
                    &mut out_q,
                    &mut out_k,
                    &mut out_v,
                )
            }
        };
        if !ok || out_q.is_null() || out_k.is_null() || out_v.is_null() {
            if !out_q.is_null() {
                unsafe { sys::mlx_array_delete(out_q) };
            }
            if !out_k.is_null() {
                unsafe { sys::mlx_array_delete(out_k) };
            }
            if !out_v.is_null() {
                unsafe { sys::mlx_array_delete(out_v) };
            }
            return None;
        }
        let q = MxArray::from_handle(out_q, "qwen3_vl_vision_qkv_rope_split:q").ok()?;
        let k = MxArray::from_handle(out_k, "qwen3_vl_vision_qkv_rope_split:k").ok()?;
        let v = MxArray::from_handle(out_v, "qwen3_vl_vision_qkv_rope_split:v").ok()?;
        Some((q, k, v))
    }

    /// Forward pass over `[seq_len, hidden_size]` with precomputed FP32 vision RoPE
    /// `(cos, sin)` of shape either `[seq_len, head_dim / 2]` (untiled half-dim for
    /// fused CUDA/Metal kernels — `half_d = 36 % 4 == 0` hits the `vec4` fast path!)
    /// or `[seq_len, 1, head_dim]` (tiled), and per-image segment boundaries `cu_seqlens`.
    pub fn forward(
        &self,
        hidden_states: &MxArray,
        cu_seqlens: &[i64],
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<MxArray> {
        let seq_len = hidden_states.shape_at(0)?;
        let n_heads = self.num_heads as i64;
        let head_dim = self.head_dim as i64;
        let hidden_size = n_heads * head_dim;

        let buckets = bucket_cu_seqlens(cu_seqlens)?;
        let single_full_span =
            buckets.len() == 1 && buckets[0].start == 0 && buckets[0].end == seq_len;

        let fused_qkv = match &self.qkv {
            VisionQkvProj::Fused(qkv) => Some(qkv.forward(hidden_states)?),
            VisionQkvProj::Split { .. } => None,
        };

        let cos_ndim = cos.ndim()?;
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda && crate::accelerator::metal_ops_available();
        if let Some(ref combined) = fused_qkv
            && (use_cuda || use_metal)
            && self.head_dim > 0
            && self.head_dim.is_multiple_of(2)
        {
            let owned_half = if use_cuda
                && cos_ndim == 3
                && sin.ndim()? == 3
                && cos.shape_at(1)? == 1
                && sin.shape_at(1)? == 1
                && cos.shape_at(2)? == head_dim
                && sin.shape_at(2)? == head_dim
            {
                let half = head_dim / 2;
                let cos_h = cos.slice_axis(2, 0, half)?.squeeze(Some(&[1]))?;
                let sin_h = sin.slice_axis(2, 0, half)?.squeeze(Some(&[1]))?;
                Some((cos_h, sin_h))
            } else {
                None
            };
            let half_pair = if cos_ndim == 2 && sin.ndim()? == 2 {
                Some((cos, sin))
            } else {
                owned_half.as_ref().map(|(c, s)| (c, s))
            };

            if let Some((cos_h, sin_h)) = half_pair {
                if single_full_span {
                    if let Some((q, k, v)) =
                        self.try_fused_qkv_rope_split(combined, cos_h, sin_h, buckets[0].count)
                    {
                        let attended = scaled_dot_product_attention(&q, &k, &v, self.scale, None)?;
                        let attn_out = attended
                            .transpose(Some(&[0, 2, 1, 3]))?
                            .reshape(&[seq_len, hidden_size])?;
                        return self.proj.forward(&attn_out);
                    }
                } else {
                    let mut bucket_outs = Vec::with_capacity(buckets.len());
                    let mut all_fused_ok = true;
                    for b in &buckets {
                        let qkv_b = combined.slice_axis(0, b.start, b.end)?;
                        let cos_b = cos_h.slice_axis(0, b.start, b.end)?;
                        let sin_b = sin_h.slice_axis(0, b.start, b.end)?;
                        let Some((q_b, k_b, v_b)) =
                            self.try_fused_qkv_rope_split(&qkv_b, &cos_b, &sin_b, b.count)
                        else {
                            all_fused_ok = false;
                            break;
                        };
                        let seg_out =
                            scaled_dot_product_attention(&q_b, &k_b, &v_b, self.scale, None)?;
                        let seg_out = seg_out
                            .transpose(Some(&[0, 2, 1, 3]))?
                            .reshape(&[b.count * b.seg_len, hidden_size])?;
                        bucket_outs.push(seg_out);
                    }
                    if all_fused_ok {
                        let attn_out = if bucket_outs.len() == 1 {
                            bucket_outs.remove(0)
                        } else {
                            let refs: Vec<&MxArray> = bucket_outs.iter().collect();
                            MxArray::concatenate_many(refs, Some(0))?
                        };
                        return self.proj.forward(&attn_out);
                    }
                }
            }
        }

        // Portable MLX path (CPU / Split QKV / fused kernel fallback).
        let (q, k, v) = match (&self.qkv, fused_qkv) {
            (VisionQkvProj::Split { q, k, v }, _) => {
                let q = q
                    .forward(hidden_states)?
                    .reshape(&[seq_len, n_heads, head_dim])?;
                let k = k
                    .forward(hidden_states)?
                    .reshape(&[seq_len, n_heads, head_dim])?;
                let v = v
                    .forward(hidden_states)?
                    .reshape(&[seq_len, n_heads, head_dim])?;
                (q, k, v)
            }
            (VisionQkvProj::Fused(_), Some(combined)) => {
                let parts = combined.split_sections(&[hidden_size, 2 * hidden_size], -1)?;
                let q = parts[0].reshape(&[seq_len, n_heads, head_dim])?;
                let k = parts[1].reshape(&[seq_len, n_heads, head_dim])?;
                let v = parts[2].reshape(&[seq_len, n_heads, head_dim])?;
                (q, k, v)
            }
            (VisionQkvProj::Fused(qkv), None) => {
                let combined = qkv.forward(hidden_states)?;
                let parts = combined.split_sections(&[hidden_size, 2 * hidden_size], -1)?;
                let q = parts[0].reshape(&[seq_len, n_heads, head_dim])?;
                let k = parts[1].reshape(&[seq_len, n_heads, head_dim])?;
                let v = parts[2].reshape(&[seq_len, n_heads, head_dim])?;
                (q, k, v)
            }
        };

        // 2D Vision RoPE in FP32, cast back to Q/K dtype.
        let owned_full_cos_sin = if cos_ndim == 2 {
            Some(tile_half_cos_sin(cos, sin)?)
        } else {
            None
        };
        let (cos_full, sin_full) = match owned_full_cos_sin.as_ref() {
            Some((c, s)) => (c, s),
            None => (cos, sin),
        };
        let q = apply_rotary_pos_emb_vision_precomputed(&q, cos_full, sin_full)?;
        let k = apply_rotary_pos_emb_vision_precomputed(&k, cos_full, sin_full)?;

        let attn_out = if single_full_span {
            let b = buckets[0];
            let q_b = q
                .reshape(&[b.count, b.seg_len, n_heads, head_dim])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_b = k
                .reshape(&[b.count, b.seg_len, n_heads, head_dim])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let v_b = v
                .reshape(&[b.count, b.seg_len, n_heads, head_dim])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            scaled_dot_product_attention(&q_b, &k_b, &v_b, self.scale, None)?
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&[seq_len, hidden_size])?
        } else {
            let mut bucket_outs = Vec::with_capacity(buckets.len());
            for b in &buckets {
                let q_b = q
                    .slice_axis(0, b.start, b.end)?
                    .reshape(&[b.count, b.seg_len, n_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k_b = k
                    .slice_axis(0, b.start, b.end)?
                    .reshape(&[b.count, b.seg_len, n_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v_b = v
                    .slice_axis(0, b.start, b.end)?
                    .reshape(&[b.count, b.seg_len, n_heads, head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let seg_out = scaled_dot_product_attention(&q_b, &k_b, &v_b, self.scale, None)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[b.count * b.seg_len, hidden_size])?;
                bucket_outs.push(seg_out);
            }
            if bucket_outs.len() == 1 {
                bucket_outs.remove(0)
            } else {
                let refs: Vec<&MxArray> = bucket_outs.iter().collect();
                MxArray::concatenate_many(refs, Some(0))?
            }
        };

        self.proj.forward(&attn_out)
    }
}

/// GELU (`gelu_pytorch_tanh`) feed-forward MLP with biases for a Qwen3-VL vision block.
pub struct Qwen3VlVisionMlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl Qwen3VlVisionMlp {
    pub fn new(fc1: Linear, fc2: Linear) -> Self {
        Self { fc1, fc2 }
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let h = self.fc1.forward(x)?;
        // Qwen3-VL ViT blocks use `hidden_act = "gelu_pytorch_tanh"`.
        let act = apply_gelu_approx_metal_or_fallback(&h)?;
        self.fc2.forward(&act)
    }
}

/// Single Qwen3-VL vision transformer block (`LayerNorm` pre-norm, full attention, GELU MLP).
pub struct Qwen3VlVisionBlock {
    pub norm1: LayerNorm,
    pub attn: Qwen3VlVisionAttention,
    pub norm2: LayerNorm,
    pub mlp: Qwen3VlVisionMlp,
}

impl Qwen3VlVisionBlock {
    /// Execute a block whose `norm1(hidden_states)` was already computed (e.g. via the
    /// previous block's fused `LayerNorm::forward_bias_residual_add`), returning
    /// `(hidden_after_attn, mlp_out)` so the caller can fuse the trailing residual add with
    /// the next block's `norm1` or final `merger.norm`.
    pub(crate) fn forward_pre_normed(
        &self,
        hidden_states: &MxArray,
        normed1: &MxArray,
        cu_seqlens: &[i64],
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let attn_out = self.attn.forward(normed1, cu_seqlens, cos, sin)?;
        let (hidden_after_attn, normed2) =
            add_residual_layer_norm(&self.norm2, &attn_out, hidden_states)?;
        let mlp_out = self.mlp.forward(&normed2)?;
        Ok((hidden_after_attn, mlp_out))
    }

    pub fn forward(
        &self,
        hidden_states: &MxArray,
        cu_seqlens: &[i64],
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<MxArray> {
        let normed1 = self.norm1.forward(hidden_states)?;
        let (hidden_after_attn, mlp_out) =
            self.forward_pre_normed(hidden_states, &normed1, cu_seqlens, cos, sin)?;
        hidden_after_attn.add(&mlp_out)
    }
}

/// Spatial patch merger (`Qwen3VLVisionPatchMerger`):
/// - Final merger (`use_postshuffle_norm = false`):
///   `LayerNorm(1152)` -> `reshape([-1, 4608])` -> `fc1(4608->4608)` -> exact `GELU` -> `fc2(4608->4096)`
/// - DeepStack merger (`use_postshuffle_norm = true`):
///   `reshape([-1, 4608])` -> `LayerNorm(4608)` -> `fc1(4608->4608)` -> exact `GELU` -> `fc2(4608->4096)`
pub struct Qwen3VlPatchMerger {
    pub norm: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub merged_hidden_size: usize,
    pub use_postshuffle_norm: bool,
}

impl Qwen3VlPatchMerger {
    pub fn new(
        norm: LayerNorm,
        fc1: Linear,
        fc2: Linear,
        merged_hidden_size: usize,
        use_postshuffle_norm: bool,
    ) -> Self {
        Self {
            norm,
            fc1,
            fc2,
            merged_hidden_size,
            use_postshuffle_norm,
        }
    }

    /// Run `reshape([-1, merged_hidden_size]) -> fc1 -> gelu_exact -> fc2` on an already
    /// pre-normed tensor (only valid when `use_postshuffle_norm == false`).
    pub(crate) fn forward_from_normed(&self, normed: &MxArray) -> Result<MxArray> {
        let reshaped = normed.reshape(&[-1, self.merged_hidden_size as i64])?;
        let h = self.fc1.forward(&reshaped)?;
        let h = Activations::gelu_exact(&h)?;
        self.fc2.forward(&h)
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        if self.use_postshuffle_norm {
            let reshaped = x.reshape(&[-1, self.merged_hidden_size as i64])?;
            let normed = self.norm.forward(&reshaped)?;
            let h = self.fc1.forward(&normed)?;
            let h = Activations::gelu_exact(&h)?;
            self.fc2.forward(&h)
        } else {
            let normed = self.norm.forward(x)?;
            self.forward_from_normed(&normed)
        }
    }
}

/// Bilinearly interpolate a square learned 2D position-embedding table `[side * side, hidden_size]`
/// to each image's `(t, h, w)` grid with `align_corners = true`, emitting rows directly in
/// spatial-merge-block order `(t, h / merge, w / merge, merge, merge)` in `Float32`.
///
/// Exact match to `Qwen3VLVisionModel.fast_pos_embed_interpolate` /
/// `transformers.vision_utils.get_vision_interpolation_indices_and_weights(mode="bilinear", align_corners=True)`.
pub fn fast_pos_embed_interpolate(
    pos_embed: &MxArray,
    grid_thw: &[[i32; 3]],
    num_grid_per_side: usize,
    spatial_merge_size: usize,
) -> Result<MxArray> {
    fast_pos_embed_interpolate_as(
        pos_embed,
        grid_thw,
        num_grid_per_side,
        spatial_merge_size,
        DType::Float32,
    )
}

fn fast_pos_embed_interpolate_as(
    pos_embed: &MxArray,
    grid_thw: &[[i32; 3]],
    num_grid_per_side: usize,
    spatial_merge_size: usize,
    target_dtype: DType,
) -> Result<MxArray> {
    if grid_thw.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "fast_pos_embed_interpolate: grid_thw cannot be empty",
        ));
    }
    if num_grid_per_side == 0 || spatial_merge_size == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "fast_pos_embed_interpolate: invalid num_grid_per_side={num_grid_per_side} or spatial_merge_size={spatial_merge_size}"
            ),
        ));
    }

    let pos_shape = pos_embed.shape()?;
    let expected_positions = num_grid_per_side
        .checked_mul(num_grid_per_side)
        .ok_or_else(|| Error::from_reason("pos_embed grid size overflow"))?;
    if pos_shape.len() != 2 || pos_shape[0] != expected_positions as i64 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "fast_pos_embed_interpolate: pos_embed shape {:?} does not match expected [{expected_positions}, hidden_size]",
                pos_shape.as_ref()
            ),
        ));
    }
    let hidden_size = pos_shape[1];

    let mut total_patches = 0usize;
    for &[grid_t, grid_h, grid_w] in grid_thw {
        if grid_t <= 0 || grid_h <= 0 || grid_w <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "fast_pos_embed_interpolate: invalid grid_thw [{grid_t}, {grid_h}, {grid_w}]"
                ),
            ));
        }
        if !(grid_h as usize).is_multiple_of(spatial_merge_size)
            || !(grid_w as usize).is_multiple_of(spatial_merge_size)
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "fast_pos_embed_interpolate: grid [{grid_t}, {grid_h}, {grid_w}] must be divisible by spatial_merge_size ({spatial_merge_size})"
                ),
            ));
        }
        let patches = (grid_t as usize)
            .checked_mul(grid_h as usize)
            .and_then(|n| n.checked_mul(grid_w as usize))
            .ok_or_else(|| Error::from_reason("fast_pos_embed_interpolate patch count overflow"))?;
        total_patches = total_patches
            .checked_add(patches)
            .ok_or_else(|| Error::from_reason("fast_pos_embed_interpolate total patch overflow"))?;
    }

    let total_quad = total_patches
        .checked_mul(4)
        .ok_or_else(|| Error::from_reason("fast_pos_embed_interpolate corner count overflow"))?;

    let side_i32 = num_grid_per_side as i32;
    let side_max_i32 = side_i32 - 1;
    let side_max_f64 = side_max_i32 as f64;
    let side_max_f32 = side_max_i32 as f32;

    // Fill all 4 corner quadrants directly in-place (no 8 intermediate Vecs + copies).
    let mut all_idx = vec![0i32; total_quad];
    let mut all_wt = vec![0.0f32; total_quad];
    {
        let (idx00, rest) = all_idx.split_at_mut(total_patches);
        let (idx01, rest) = rest.split_at_mut(total_patches);
        let (idx10, idx11) = rest.split_at_mut(total_patches);

        let (wt00, rest) = all_wt.split_at_mut(total_patches);
        let (wt01, rest) = rest.split_at_mut(total_patches);
        let (wt10, wt11) = rest.split_at_mut(total_patches);

        let mut h_taps: Vec<(i32, i32, f32)> = Vec::new();
        let mut w_taps: Vec<(i32, i32, f32)> = Vec::new();
        let mut out_pos = 0usize;

        for &[grid_t, grid_h, grid_w] in grid_thw {
            let t = grid_t as usize;
            let h = grid_h as usize;
            let w = grid_w as usize;
            let mh_count = h / spatial_merge_size;
            let mw_count = w / spatial_merge_size;

            let h_denom = (h - 1).max(1) as f64;
            let w_denom = (w - 1).max(1) as f64;

            h_taps.clear();
            h_taps.reserve(h);
            for row in 0..h {
                let src = if h == 1 {
                    0.0_f32
                } else {
                    (((row as f64) * side_max_f64 / h_denom) as f32).clamp(0.0, side_max_f32)
                };
                let fl = (src.floor() as i32).clamp(0, side_max_i32);
                let cl = (fl + 1).min(side_max_i32);
                let dh = src - (fl as f32);
                h_taps.push((fl * side_i32, cl * side_i32, dh));
            }

            w_taps.clear();
            w_taps.reserve(w);
            for col in 0..w {
                let src = if w == 1 {
                    0.0_f32
                } else {
                    (((col as f64) * side_max_f64 / w_denom) as f32).clamp(0.0, side_max_f32)
                };
                let fl = (src.floor() as i32).clamp(0, side_max_i32);
                let cl = (fl + 1).min(side_max_i32);
                let dw = src - (fl as f32);
                w_taps.push((fl, cl, dw));
            }

            for _ in 0..t {
                for mh in 0..mh_count {
                    for mw in 0..mw_count {
                        for sh in 0..spatial_merge_size {
                            let (base_h0, base_h1, dh) = h_taps[mh * spatial_merge_size + sh];
                            let one_minus_dh = 1.0_f32 - dh;
                            for sw in 0..spatial_merge_size {
                                let (w0, w1, dw) = w_taps[mw * spatial_merge_size + sw];
                                let one_minus_dw = 1.0_f32 - dw;

                                idx00[out_pos] = base_h0 + w0;
                                idx01[out_pos] = base_h0 + w1;
                                idx10[out_pos] = base_h1 + w0;
                                idx11[out_pos] = base_h1 + w1;

                                wt00[out_pos] = one_minus_dh * one_minus_dw;
                                wt01[out_pos] = one_minus_dh * dw;
                                wt10[out_pos] = dh * one_minus_dw;
                                wt11[out_pos] = dh * dw;
                                out_pos += 1;
                            }
                        }
                    }
                }
            }
        }
        debug_assert_eq!(out_pos, total_patches);
    }

    let n = total_patches as i64;
    // Cast the small `[num_grid_per_side^2, hidden_size]` table (and tiny `[4, n, 1]`
    // weights) before the `[4, n, hidden_size]` gather to avoid allocating an FP32
    // 4-corner gather buffer when running in BF16/FP16.
    let pos_cast = if pos_embed.dtype()? == target_dtype {
        pos_embed.clone()
    } else {
        pos_embed.astype(target_dtype)?
    };
    let idx_arr = MxArray::from_int32(&all_idx, &[4 * n])?;
    let wt_f32 = MxArray::from_float32(&all_wt, &[4, n, 1])?;
    let wt_arr = if target_dtype == DType::Float32 {
        wt_f32
    } else {
        wt_f32.astype(target_dtype)?
    };

    let gathered = pos_cast.take(&idx_arr, 0)?.reshape(&[4, n, hidden_size])?;
    gathered.mul(&wt_arr)?.sum(Some(&[0]), None)
}

/// Compute 2D vision RoPE frequencies `[total_patches, head_dim / 2]` (`Float32`)
/// in Qwen3-VL merge-grouped `(t, grid_h/merge, grid_w/merge, merge, merge)` order.
///
/// For default Qwen3-VL (`head_dim = 72`, `theta = 10000.0`):
/// `rotary_dim = 36`, `half_rotary = 18` frequencies for `h` followed by `18` for `w`.
pub fn compute_vision_rotary_pos_emb(
    grid_thw: &[[i32; 3]],
    head_dim: usize,
    spatial_merge_size: usize,
    theta: f64,
) -> Result<MxArray> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) || spatial_merge_size == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_vision_rotary_pos_emb: head_dim ({head_dim}) must be a positive multiple of 4 and spatial_merge_size ({spatial_merge_size}) > 0"
            ),
        ));
    }

    let rotary_dim = head_dim / 2; // 36 for head_dim=72
    let half_rotary = rotary_dim / 2; // 18 frequencies for h, 18 for w

    let inv_freq: Vec<f32> = (0..half_rotary)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / theta.powf(exp)) as f32
        })
        .collect();

    let mut total_patches = 0usize;
    for &[t, h, w] in grid_thw {
        if t <= 0 || h <= 0 || w <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("compute_vision_rotary_pos_emb: invalid grid [{t}, {h}, {w}]"),
            ));
        }
        if !(h as usize).is_multiple_of(spatial_merge_size)
            || !(w as usize).is_multiple_of(spatial_merge_size)
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "compute_vision_rotary_pos_emb: grid [{t}, {h}, {w}] must be divisible by spatial_merge_size ({spatial_merge_size})"
                ),
            ));
        }
        total_patches = total_patches
            .checked_add((t as usize) * (h as usize) * (w as usize))
            .ok_or_else(|| Error::from_reason("vision RoPE patch count overflow"))?;
    }

    let mut freqs = Vec::with_capacity(total_patches * rotary_dim);
    for &[grid_t, grid_h, grid_w] in grid_thw {
        let t = grid_t as usize;
        let h = grid_h as usize;
        let w = grid_w as usize;
        let mh_count = h / spatial_merge_size;
        let mw_count = w / spatial_merge_size;

        for _ in 0..t {
            for mh in 0..mh_count {
                for mw in 0..mw_count {
                    for sh in 0..spatial_merge_size {
                        let h_pos = (mh * spatial_merge_size + sh) as f32;
                        for sw in 0..spatial_merge_size {
                            let w_pos = (mw * spatial_merge_size + sw) as f32;
                            for &inv_f in &inv_freq {
                                freqs.push(h_pos * inv_f);
                            }
                            for &inv_f in &inv_freq {
                                freqs.push(w_pos * inv_f);
                            }
                        }
                    }
                }
            }
        }
    }

    MxArray::from_float32(&freqs, &[total_patches as i64, rotary_dim as i64])
}

/// Complete Qwen3-VL Vision Transformer with DeepStack mergers.
pub struct Qwen3VlVisionModel {
    pub config: Qwen3VlVisionConfig,
    /// Linearized Conv3d patch projection: `[1152, 1536]` + `[1152]` bias.
    pub patch_embed: Linear,
    /// Learned 2D position embedding table: `Float32 [2304, 1152]`.
    pub pos_embed: MxArray,
    /// 27 full-attention ViT blocks.
    pub blocks: Vec<Qwen3VlVisionBlock>,
    /// Final spatial patch merger (`use_postshuffle_norm = false`).
    pub merger: Qwen3VlPatchMerger,
    /// DeepStack spatial patch mergers (`use_postshuffle_norm = true`), aligned 1:1 with
    /// `config.deepstack_visual_indexes` (default `[8, 16, 24]`).
    pub deepstack_mergers: Vec<Qwen3VlPatchMerger>,
}

impl Qwen3VlVisionModel {
    pub fn new(
        config: Qwen3VlVisionConfig,
        patch_embed: Linear,
        pos_embed: MxArray,
        blocks: Vec<Qwen3VlVisionBlock>,
        merger: Qwen3VlPatchMerger,
        deepstack_mergers: Vec<Qwen3VlPatchMerger>,
    ) -> Result<Self> {
        if deepstack_mergers.len() != config.deepstack_visual_indexes.len() {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlVisionModel::new: deepstack_mergers.len() ({}) != deepstack_visual_indexes.len() ({})",
                    deepstack_mergers.len(),
                    config.deepstack_visual_indexes.len()
                ),
            ));
        }
        for (i, &idx) in config.deepstack_visual_indexes.iter().enumerate() {
            if idx >= blocks.len() {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Qwen3VlVisionModel::new: deepstack_visual_indexes[{i}] ({idx}) >= blocks.len() ({})",
                        blocks.len()
                    ),
                ));
            }
            if config.deepstack_visual_indexes[..i].contains(&idx) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Qwen3VlVisionModel::new: duplicate deepstack_visual_indexes entry ({idx})"
                    ),
                ));
            }
        }
        Ok(Self {
            config,
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
        })
    }

    pub fn config(&self) -> &Qwen3VlVisionConfig {
        &self.config
    }

    /// Encode concatenated preprocessed patch tensors `[total_patches, 1536]` into:
    /// - `image_embeds`: `[total_merged_tokens, out_hidden_size]`
    /// - `deepstack_embeds`: `Vec<MxArray>` (one `[total_merged_tokens, out_hidden_size]` per
    ///   DeepStack index in `config.deepstack_visual_indexes`, default 3 tensors at blocks 8, 16, 24).
    pub fn forward(
        &self,
        pixel_values: &MxArray,
        grid_thw: &[[i32; 3]],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        if grid_thw.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                "Qwen3VlVisionModel::forward: grid_thw cannot be empty",
            ));
        }

        // Cast pixel values to the vision compute dtype (matches patch_embed weight, typically BF16).
        let compute_dtype = self.patch_embed.weight_ref().dtype()?;
        let pv = if pixel_values.dtype()? == compute_dtype {
            pixel_values.clone()
        } else {
            pixel_values.astype(compute_dtype)?
        };

        // 1. Patch embedding: [N_patches, 1536] -> [N_patches, 1152]
        let patch_embeds = self.patch_embed.forward(&pv)?;
        let seq_len = patch_embeds.shape_at(0)?;

        // 2. Interpolate learned 2D position embeddings (`align_corners = true`,
        //    spatial-merge-block order) directly in `compute_dtype` to avoid an FP32
        //    4-corner gather buffer on BF16 models, then add.
        let pos_embeds = fast_pos_embed_interpolate_as(
            &self.pos_embed,
            grid_thw,
            self.config.num_grid_per_side(),
            self.config.spatial_merge_size,
            compute_dtype,
        )?;
        let hidden_states = patch_embeds.add(&pos_embeds)?;

        // 3. 2D vision RoPE frequencies [N_patches, 36] (FP32).
        let rotary_pos_emb = compute_vision_rotary_pos_emb(
            grid_thw,
            self.config.head_dim(),
            self.config.spatial_merge_size,
            self.config.rope_theta,
        )?;

        // Precompute FP32 (cos, sin): untiled `[seq_len, head_dim / 2]` when CUDA or Metal
        // fused QKV+RoPE can run across all blocks, else tiled `[seq_len, 1, head_dim]`.
        let use_fused_half_rope = (crate::accelerator::cuda_ops_available()
            || crate::accelerator::metal_ops_available())
            && self.config.head_dim() > 0
            && self.config.head_dim().is_multiple_of(2)
            && self
                .blocks
                .iter()
                .all(|b| matches!(b.attn.qkv, VisionQkvProj::Fused(_)));
        let (cos, sin) = if use_fused_half_rope {
            precompute_rotary_cos_sin_half(&rotary_pos_emb)?
        } else {
            precompute_rotary_cos_sin(&rotary_pos_emb)?
        };

        // Full per-frame/per-image attention segment boundaries (no windowing).
        let mut cu_seqlens = Vec::with_capacity(grid_thw.len() + 1);
        cu_seqlens.push(0i64);
        for &[t, h, w] in grid_thw {
            let frame_patches = i64::from(h) * i64::from(w);
            for _ in 0..t {
                let last = *cu_seqlens.last().unwrap_or(&0);
                cu_seqlens.push(last + frame_patches);
            }
        }
        if cu_seqlens.last().copied() != Some(seq_len) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Qwen3VlVisionModel::forward: grid_thw covers {} patches, but pixel_values has {seq_len} rows",
                    cu_seqlens.last().copied().unwrap_or(0)
                ),
            ));
        }

        // 4. Run 27 ViT blocks with fused residual+LayerNorm across block boundaries,
        //    extracting DeepStack features at `config.deepstack_visual_indexes` (`[8, 16, 24]`).
        let mut deepstack_slots: Vec<Option<MxArray>> = vec![None; self.deepstack_mergers.len()];
        let merged = if !self.blocks.is_empty() {
            let mut h = hidden_states;
            let mut normed1 = self.blocks[0].norm1.forward(&h)?;
            let last_block_idx = self.blocks.len() - 1;
            let mut final_merged: Option<MxArray> = None;
            let mut pending_ds_flush: Vec<usize> = Vec::new();

            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let (h_after_attn, mlp_out) =
                    block.forward_pre_normed(&h, &normed1, &cu_seqlens, &cos, &sin)?;

                if layer_idx < last_block_idx {
                    let (next_h, next_normed1) = add_residual_layer_norm(
                        &self.blocks[layer_idx + 1].norm1,
                        &mlp_out,
                        &h_after_attn,
                    )?;
                    if let Some(ds_pos) = self
                        .config
                        .deepstack_visual_indexes
                        .iter()
                        .position(|&idx| idx == layer_idx)
                    {
                        deepstack_slots[ds_pos] =
                            Some(self.deepstack_mergers[ds_pos].forward(&next_h)?);
                        pending_ds_flush.push(ds_pos);
                    }
                    h = next_h;
                    normed1 = next_normed1;

                    if (layer_idx + 1).is_multiple_of(VIT_PIPELINE_FLUSH_INTERVAL) {
                        let mut flush_refs: Vec<&MxArray> =
                            Vec::with_capacity(2 + pending_ds_flush.len());
                        flush_refs.push(&h);
                        flush_refs.push(&normed1);
                        for &ds_pos in &pending_ds_flush {
                            if let Some(ref feat) = deepstack_slots[ds_pos] {
                                flush_refs.push(feat);
                            }
                        }
                        MxArray::flush_single_stream_gpu_barrier_with_context(
                            &flush_refs,
                            "qwen3_vl_vit_pipeline",
                        )?;
                        pending_ds_flush.clear();
                    }
                } else if !self.merger.use_postshuffle_norm {
                    let (h_final, normed_final) =
                        add_residual_layer_norm(&self.merger.norm, &mlp_out, &h_after_attn)?;
                    if let Some(ds_pos) = self
                        .config
                        .deepstack_visual_indexes
                        .iter()
                        .position(|&idx| idx == layer_idx)
                    {
                        deepstack_slots[ds_pos] =
                            Some(self.deepstack_mergers[ds_pos].forward(&h_final)?);
                    }
                    final_merged = Some(self.merger.forward_from_normed(&normed_final)?);
                } else {
                    let h_final = h_after_attn.add(&mlp_out)?;
                    if let Some(ds_pos) = self
                        .config
                        .deepstack_visual_indexes
                        .iter()
                        .position(|&idx| idx == layer_idx)
                    {
                        deepstack_slots[ds_pos] =
                            Some(self.deepstack_mergers[ds_pos].forward(&h_final)?);
                    }
                    final_merged = Some(self.merger.forward(&h_final)?);
                }
            }
            final_merged.ok_or_else(|| {
                Error::from_reason(
                    "Qwen3VlVisionModel::forward: final_merged missing after non-empty blocks",
                )
            })?
        } else {
            self.merger.forward(&hidden_states)?
        };

        let mut deepstack_embeds = Vec::with_capacity(deepstack_slots.len());
        for (i, slot) in deepstack_slots.into_iter().enumerate() {
            let feat = slot.ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen3VlVisionModel::forward: DeepStack feature slot {i} was not populated"
                ))
            })?;
            deepstack_embeds.push(feat);
        }

        Ok((merged, deepstack_embeds))
    }
}
