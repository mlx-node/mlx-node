//! Qwen2.5-VL Vision Transformer (`Qwen2_5_VisionTransformerPretrainedModel`).
//!
//! Exact match to HuggingFace `transformers` and `mmproj-BF16.gguf`:
//! - Patch embed (`[N_patches, 1176]` -> `[N_patches, 1280]`)
//! - 2D Vision RoPE (`head_dim = 80`, `rotary_dim = 40`, `theta = 10000.0`)
//! - Windowed attention (`window_size = 112` -> `4x4` merged windows) with full
//!   per-image attention on `fullatt_block_indexes = [7, 15, 23, 31]`
//! - SwiGLU MLP with biases in every block
//! - Patch merger (`RMSNorm(1280)` -> reshape `(-1, 5120)` -> `Linear(5120, 5120)` ->
//!   exact `GELU` -> `Linear(5120, 3584)`) + reverse window un-permutation.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray, scaled_dot_product_attention};
use crate::nn::{Activations, Linear, RMSNorm};
use crate::vision::rope_vision::{
    apply_rotary_pos_emb_vision_precomputed, precompute_rotary_cos_sin,
    precompute_rotary_cos_sin_half,
};

use super::config::Qwen2_5VlVisionConfig;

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
            "Qwen2.5-VL vision attention received empty cu_seqlens segments",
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

/// QKV projection supporting both llama.cpp `mmproj` split `attn_{q,k,v}`
/// and HuggingFace fused `attn.qkv` checkpoints.
pub enum VisionQkvProj {
    Split { q: Linear, k: Linear, v: Linear },
    Fused(Linear),
}

/// Multi-head self-attention for a Qwen2.5-VL vision block.
pub struct Qwen2_5VlVisionAttention {
    pub qkv: VisionQkvProj,
    pub proj: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f64,
}

impl Qwen2_5VlVisionAttention {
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
        let q = MxArray::from_handle(out_q, "vision_qkv_rope_split:q").ok()?;
        let k = MxArray::from_handle(out_k, "vision_qkv_rope_split:k").ok()?;
        let v = MxArray::from_handle(out_v, "vision_qkv_rope_split:v").ok()?;
        Some((q, k, v))
    }

    /// Forward pass over `[seq_len, hidden_size]` with precomputed FP32 vision RoPE
    /// `(cos, sin)` of shape either `[seq_len, head_dim / 2]` (untiled half-dim for
    /// fused CUDA/Metal kernels) or `[seq_len, 1, head_dim]` (tiled), and segment
    /// boundaries `cu_seqlens`.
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

        // Compute fused QKV once if available; attempt CUDA/Metal fused QKV+RoPE+split+transpose
        // per equal-length bucket before falling back to the portable MLX path.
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
            // Preserve existing CUDA half-slicing for 3D `[S, 1, D]` tables.
            // On Metal, only use the half-width fused kernel when the caller passes explicit
            // 2D `[S, D/2]` tables (as `Qwen2_5VlVisionModel::forward` does); full-width 3D
            // `[S, 1, D]` tables fall through to the portable path so independent phases in
            // the upper half `D/2..D` are preserved exactly.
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

        // Batched SDPA per equal-length segment bucket:
        // [count * seg_len, num_heads, head_dim] -> [count, num_heads, seg_len, head_dim].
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

/// Gate + Up projection for a Qwen2.5-VL vision MLP: either fused `[2 * I, H]`
/// (paired with `swiglu_from_stacked`) or split `gate` / `up` (paired with `swiglu_compiled`).
pub enum VisionMlpGateUp {
    Fused(Linear),
    Split { gate: Linear, up: Linear },
}

/// SwiGLU MLP with biases for a Qwen2.5-VL vision block.
pub struct Qwen2_5VlVisionMlp {
    pub gate_up: VisionMlpGateUp,
    pub down_proj: Linear,
}

impl Qwen2_5VlVisionMlp {
    pub fn new(gate_proj: Linear, up_proj: Linear, down_proj: Linear) -> Self {
        Self {
            gate_up: VisionMlpGateUp::Split {
                gate: gate_proj,
                up: up_proj,
            },
            down_proj,
        }
    }

    pub fn new_fused(gate_up: Linear, down_proj: Linear) -> Self {
        Self {
            gate_up: VisionMlpGateUp::Fused(gate_up),
            down_proj,
        }
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let act = match &self.gate_up {
            VisionMlpGateUp::Fused(gate_up) => {
                let stacked = gate_up.forward(x)?;
                Activations::swiglu_from_stacked(&stacked)?
            }
            VisionMlpGateUp::Split { gate, up } => {
                let g = gate.forward(x)?;
                let u = up.forward(x)?;
                Activations::swiglu_compiled(&g, &u)?
            }
        };
        self.down_proj.forward(&act)
    }
}

/// Single Qwen2.5-VL vision transformer block.
pub struct Qwen2_5VlVisionBlock {
    pub norm1: RMSNorm,
    pub attn: Qwen2_5VlVisionAttention,
    pub norm2: RMSNorm,
    pub mlp: Qwen2_5VlVisionMlp,
}

impl Qwen2_5VlVisionBlock {
    /// Execute a block whose `norm1(hidden_states)` was already computed (e.g. via
    /// the previous block's fused `forward_residual_add`), returning `(hidden_after_attn, mlp_out)`
    /// so the caller can fuse the final residual add with the next block's `norm1` or `merger.ln_q`.
    pub(crate) fn forward_pre_normed(
        &self,
        hidden_states: &MxArray,
        normed1: &MxArray,
        cu_seqlens: &[i64],
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let attn_out = self.attn.forward(normed1, cu_seqlens, cos, sin)?;
        let (hidden_states, normed2) =
            match self.norm2.forward_residual_add(hidden_states, &attn_out) {
                Some(pair) => pair,
                None => {
                    let h = hidden_states.add(&attn_out)?;
                    let n = self.norm2.forward(&h)?;
                    (h, n)
                }
            };
        let mlp_out = self.mlp.forward(&normed2)?;
        Ok((hidden_states, mlp_out))
    }

    pub fn forward(
        &self,
        hidden_states: &MxArray,
        cu_seqlens: &[i64],
        cos: &MxArray,
        sin: &MxArray,
    ) -> Result<MxArray> {
        let normed1 = self.norm1.forward(hidden_states)?;
        let (hidden_states, mlp_out) =
            self.forward_pre_normed(hidden_states, &normed1, cu_seqlens, cos, sin)?;
        hidden_states.add(&mlp_out)
    }
}

/// Spatial patch merger (`v.post_ln` + `mm.0` + exact `GELU` + `mm.2`).
pub struct Qwen2_5VlPatchMerger {
    pub ln_q: RMSNorm,
    pub mlp_0: Linear,
    pub mlp_2: Linear,
    pub merged_hidden_size: usize,
}

impl Qwen2_5VlPatchMerger {
    pub fn new(ln_q: RMSNorm, mlp_0: Linear, mlp_2: Linear, merged_hidden_size: usize) -> Self {
        Self {
            ln_q,
            mlp_0,
            mlp_2,
            merged_hidden_size,
        }
    }

    pub(crate) fn forward_from_normed(&self, normed: &MxArray) -> Result<MxArray> {
        let reshaped = normed.reshape(&[-1, self.merged_hidden_size as i64])?;
        let h = self.mlp_0.forward(&reshaped)?;
        let h = Activations::gelu_exact(&h)?;
        self.mlp_2.forward(&h)
    }

    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let normed = self.ln_q.forward(x)?;
        self.forward_from_normed(&normed)
    }
}

/// Compute `window_index` and deduplicated `cu_window_seqlens` for Qwen2.5-VL
/// windowed attention, matching `Qwen2_5_VisionTransformerPretrainedModel.get_window_index`.
///
/// - `window_index`: permutation of `0..total_merged_tokens` ordering merged spatial
///   tokens into `vit_merger_window_size x vit_merger_window_size` (`4x4`) windows.
/// - `cu_window_seqlens`: strictly increasing cumulative **patch** offsets
///   (starting at `0`, ending at `total_merged_tokens * spatial_merge_unit`).
pub fn compute_window_index(
    grid_thw: &[[i32; 3]],
    window_size: usize,
    spatial_merge_size: usize,
    patch_size: usize,
) -> Result<(Vec<i32>, Vec<i64>)> {
    if spatial_merge_size == 0 || patch_size == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "compute_window_index requires positive spatial_merge_size and patch_size",
        ));
    }
    let vit_merger_window_size = window_size / spatial_merge_size / patch_size;
    if vit_merger_window_size == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_window_index: window_size ({window_size}) too small for spatial_merge_size ({spatial_merge_size}) * patch_size ({patch_size})"
            ),
        ));
    }
    let spatial_merge_unit = (spatial_merge_size * spatial_merge_size) as i64;

    let mut window_index: Vec<i32> = Vec::new();
    let mut cu_window_seqlens: Vec<i64> = vec![0];
    let mut window_index_id: i32 = 0;

    for &[grid_t, grid_h, grid_w] in grid_thw {
        if grid_t <= 0 || grid_h <= 0 || grid_w <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("invalid grid_thw [{grid_t}, {grid_h}, {grid_w}]"),
            ));
        }
        if !(grid_h as usize).is_multiple_of(spatial_merge_size)
            || !(grid_w as usize).is_multiple_of(spatial_merge_size)
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "grid_thw [{grid_t}, {grid_h}, {grid_w}] must be divisible by spatial_merge_size ({spatial_merge_size})"
                ),
            ));
        }
        let t = grid_t as usize;
        let llm_h = (grid_h as usize) / spatial_merge_size;
        let llm_w = (grid_w as usize) / spatial_merge_size;

        let num_win_h = llm_h.div_ceil(vit_merger_window_size);
        let num_win_w = llm_w.div_ceil(vit_merger_window_size);

        for ti in 0..t {
            let t_base = (ti * llm_h * llm_w) as i32;
            // Group windows with equal token counts within this frame (preserving first-seen
            // length order) so windowed attention batches each length bucket into a single
            // SDPA call. Keeping every frame contiguous preserves full-attention boundaries,
            // and `reverse_window_index` restores the exact original spatial order.
            let mut length_buckets: Vec<(i64, Vec<Vec<i32>>)> = Vec::new();
            for wh in 0..num_win_h {
                let r_start = wh * vit_merger_window_size;
                let r_end = (r_start + vit_merger_window_size).min(llm_h);
                for ww in 0..num_win_w {
                    let c_start = ww * vit_merger_window_size;
                    let c_end = (c_start + vit_merger_window_size).min(llm_w);
                    let count = ((r_end - r_start) * (c_end - c_start)) as i64;
                    if count == 0 {
                        continue;
                    }
                    let mut win_tokens = Vec::with_capacity(count as usize);
                    for r in r_start..r_end {
                        for c in c_start..c_end {
                            let local_idx = t_base + (r * llm_w + c) as i32;
                            win_tokens.push(window_index_id + local_idx);
                        }
                    }
                    if let Some((_, group)) =
                        length_buckets.iter_mut().find(|(len, _)| *len == count)
                    {
                        group.push(win_tokens);
                    } else {
                        length_buckets.push((count, vec![win_tokens]));
                    }
                }
            }
            for (count, group) in length_buckets {
                for win_tokens in group {
                    window_index.extend(win_tokens);
                    let last = *cu_window_seqlens.last().unwrap_or(&0);
                    cu_window_seqlens.push(last + count * spatial_merge_unit);
                }
            }
        }
        window_index_id += (t * llm_h * llm_w) as i32;
    }

    Ok((window_index, cu_window_seqlens))
}

/// Invert a permutation `window_index` (`0..n`) so that
/// `reordered.take(&reverse_window_index(&window_index), 0)` restores original order.
pub fn reverse_window_index(window_index: &[i32]) -> Vec<i32> {
    let mut reverse = vec![0i32; window_index.len()];
    for (new_pos, &orig_idx) in window_index.iter().enumerate() {
        reverse[orig_idx as usize] = new_pos as i32;
    }
    reverse
}

/// Compute 2D vision RoPE frequencies `[total_patches, head_dim / 2]` (`Float32`)
/// in Qwen2.5-VL merge-grouped `(grid_h/merge, grid_w/merge, merge, merge)` order.
pub fn compute_vision_rotary_pos_emb(
    grid_thw: &[[i32; 3]],
    head_dim: usize,
    spatial_merge_size: usize,
    theta: f64,
) -> Result<MxArray> {
    let rotary_dim = head_dim / 2; // 40 for head_dim=80
    let half_rotary = rotary_dim / 2; // 20 frequencies for h, 20 for w

    let inv_freq: Vec<f32> = (0..half_rotary)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / theta.powf(exp)) as f32
        })
        .collect();

    let total_patches: usize = grid_thw
        .iter()
        .map(|&[t, h, w]| (t as usize) * (h as usize) * (w as usize))
        .sum();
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

/// Complete Qwen2.5-VL Vision Transformer.
pub struct Qwen2_5VlVisionModel {
    pub config: Qwen2_5VlVisionConfig,
    /// Linearized Conv3d patch projection: `[1280, 1176]` (no bias).
    pub patch_embed: Linear,
    pub blocks: Vec<Qwen2_5VlVisionBlock>,
    pub merger: Qwen2_5VlPatchMerger,
}

impl Qwen2_5VlVisionModel {
    pub fn new(
        config: Qwen2_5VlVisionConfig,
        patch_embed: Linear,
        blocks: Vec<Qwen2_5VlVisionBlock>,
        merger: Qwen2_5VlPatchMerger,
    ) -> Self {
        Self {
            config,
            patch_embed,
            blocks,
            merger,
        }
    }

    pub fn config(&self) -> &Qwen2_5VlVisionConfig {
        &self.config
    }

    /// Delegate to [`compute_window_index`] using this model's config.
    pub fn get_window_index(&self, grid_thw: &[[i32; 3]]) -> Result<(Vec<i32>, Vec<i64>)> {
        compute_window_index(
            grid_thw,
            self.config.window_size,
            self.config.spatial_merge_size,
            self.config.patch_size,
        )
    }

    /// Encode concatenated preprocessed patch tensors `[total_patches, 1176]`
    /// into language-space visual embeddings `[total_merged_tokens, out_hidden_size]` (`BFloat16`).
    pub fn forward(&self, pixel_values: &MxArray, grid_thw: &[[i32; 3]]) -> Result<MxArray> {
        if grid_thw.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                "Qwen2_5VlVisionModel::forward: grid_thw cannot be empty",
            ));
        }

        // Cast pixel values to the vision compute dtype (matches patch_embed weight, typically BF16).
        let compute_dtype = self.patch_embed.weight_ref().dtype()?;
        let pv = if pixel_values.dtype()? == compute_dtype {
            pixel_values.clone()
        } else {
            pixel_values.astype(compute_dtype)?
        };

        // 1. Patch embedding: [N_patches, 1176] -> [N_patches, 1280]
        let mut hidden_states = self.patch_embed.forward(&pv)?;
        let seq_len = hidden_states.shape_at(0)?;
        let hidden_size = hidden_states.shape_at(1)?;

        // 2. 2D vision RoPE frequencies: [N_patches, 40] (FP32)
        let rotary_pos_emb = compute_vision_rotary_pos_emb(
            grid_thw,
            self.config.head_dim(),
            self.config.spatial_merge_size,
            self.config.rope_theta,
        )?;
        let rotary_dim = rotary_pos_emb.shape_at(1)?;

        // 3. Window permutation indices and cumulative patch offsets.
        let (window_index, cu_window_seqlens) = self.get_window_index(grid_thw)?;
        let merge_unit = self.config.spatial_merge_unit() as i64;
        let num_merged = seq_len / merge_unit;
        if num_merged as usize != window_index.len() {
            return Err(Error::from_reason(format!(
                "Qwen2.5-VL vision patch count mismatch: seq_len={seq_len} (merged={num_merged}) vs window_index.len()={}",
                window_index.len()
            )));
        }

        let win_idx_arr = MxArray::from_int32(&window_index, &[num_merged])?;

        // Reorder hidden_states and rotary_pos_emb by window_index (each merged token = 4 patches).
        hidden_states = hidden_states
            .reshape(&[num_merged, merge_unit, hidden_size])?
            .take(&win_idx_arr, 0)?
            .reshape(&[seq_len, hidden_size])?;

        let rotary_pos_emb = rotary_pos_emb
            .reshape(&[num_merged, merge_unit, rotary_dim])?
            .take(&win_idx_arr, 0)?
            .reshape(&[seq_len, rotary_dim])?;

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

        // Full-attention segment boundaries (one segment per frame/image: h * w patches).
        let mut cu_seqlens = Vec::with_capacity(grid_thw.len() + 1);
        cu_seqlens.push(0i64);
        for &[t, h, w] in grid_thw {
            let frame_patches = i64::from(h) * i64::from(w);
            for _ in 0..t {
                let last = *cu_seqlens.last().unwrap_or(&0);
                cu_seqlens.push(last + frame_patches);
            }
        }

        // 4. Run 32 ViT blocks (windowed attention except fullatt_block_indexes) and
        // 5. Patch merger, fusing every inter-block and post-block (residual add + RMSNorm).
        let merged = if let Some((first, rest)) = self.blocks.split_first() {
            let first_segs = if self.config.is_fullatt_block(0) {
                &cu_seqlens
            } else {
                &cu_window_seqlens
            };
            let normed1 = first.norm1.forward(&hidden_states)?;
            let (mut hidden, mut mlp_out) =
                first.forward_pre_normed(&hidden_states, &normed1, first_segs, &cos, &sin)?;

            for (offset, block) in rest.iter().enumerate() {
                let layer_idx = offset + 1;
                let segs = if self.config.is_fullatt_block(layer_idx) {
                    &cu_seqlens
                } else {
                    &cu_window_seqlens
                };
                let (h, normed) = match block.norm1.forward_residual_add(&hidden, &mlp_out) {
                    Some(pair) => pair,
                    None => {
                        let h = hidden.add(&mlp_out)?;
                        let n = block.norm1.forward(&h)?;
                        (h, n)
                    }
                };
                let (next_h, next_mlp) = block.forward_pre_normed(&h, &normed, segs, &cos, &sin)?;
                hidden = next_h;
                mlp_out = next_mlp;
            }

            let normed_post = match self.merger.ln_q.forward_residual_add(&hidden, &mlp_out) {
                Some((_, normed)) => normed,
                None => {
                    let h = hidden.add(&mlp_out)?;
                    self.merger.ln_q.forward(&h)?
                }
            };
            self.merger.forward_from_normed(&normed_post)?
        } else {
            self.merger.forward(&hidden_states)?
        };

        // 6. Un-permute back to original spatial order.
        let reverse_indices = reverse_window_index(&window_index);
        let rev_arr = MxArray::from_int32(&reverse_indices, &[num_merged])?;
        let out = merged.take(&rev_arr, 0)?;

        if out.dtype()? == DType::BFloat16 {
            Ok(out)
        } else {
            out.astype(DType::BFloat16)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_window_index_round_trip_single_and_multi_image() {
        // Test non-multiple-of-4 merged grid (14x14) and multiple-of-4 merged grid (8x12).
        let grids = vec![[1, 28, 28], [1, 16, 24]];
        let (window_index, cu_window_seqlens) = compute_window_index(&grids, 112, 2, 14).unwrap();

        let total_merged = 14 * 14 + 8 * 12; // 196 + 96 = 292
        assert_eq!(window_index.len(), total_merged);
        assert_eq!(*cu_window_seqlens.first().unwrap(), 0);
        assert_eq!(
            *cu_window_seqlens.last().unwrap(),
            (total_merged * 4) as i64
        );

        // Verify cu_window_seqlens is strictly increasing.
        for pair in cu_window_seqlens.windows(2) {
            assert!(
                pair[1] > pair[0],
                "cu_window_seqlens must be strictly increasing"
            );
        }

        // Verify window_index is a bijection on 0..total_merged and reverse restores identity.
        let rev = reverse_window_index(&window_index);
        assert_eq!(rev.len(), total_merged);
        let orig: Vec<i32> = (0..total_merged as i32).collect();
        let permuted: Vec<i32> = window_index.iter().map(|&idx| orig[idx as usize]).collect();
        let restored: Vec<i32> = rev.iter().map(|&idx| permuted[idx as usize]).collect();
        assert_eq!(restored, orig);

        // Verify exact window count: 14x14 -> 4x4=16 windows; 8x12 -> 2x3=6 windows -> 22 windows.
        assert_eq!(cu_window_seqlens.len(), 1 + 16 + 6);
    }

    #[test]
    fn test_window_index_exact_values_small_grid() {
        // grid [1, 12, 10] -> merged grid 6x5, window 4x4:
        //   win(0,0): rows 0..4, cols 0..4 -> 16 merged (64 patches)
        //   win(0,1): rows 0..4, cols 4..5 ->  4 merged (16 patches)
        //   win(1,0): rows 4..6, cols 0..4 ->  8 merged (32 patches)
        //   win(1,1): rows 4..6, cols 4..5 ->  2 merged ( 8 patches)
        let (win_idx, cu) = compute_window_index(&[[1, 12, 10]], 112, 2, 14).unwrap();
        assert_eq!(cu, vec![0, 64, 80, 112, 120]);
        assert_eq!(win_idx.len(), 30);
        // First 4 entries of win(0,0) are row 0 cols 0..4 -> 0, 1, 2, 3;
        // next 4 entries are row 1 cols 0..4 -> 5, 6, 7, 8.
        assert_eq!(&win_idx[0..8], &[0, 1, 2, 3, 5, 6, 7, 8]);
        // win(0,1) is rows 0..4 col 4 -> 4, 9, 14, 19.
        assert_eq!(&win_idx[16..20], &[4, 9, 14, 19]);
        // win(1,1) is rows 4..6 col 4 -> 24, 29.
        assert_eq!(&win_idx[28..30], &[24, 29]);
    }

    #[test]
    fn test_window_index_length_bucketing_within_frames() {
        // 392x392 -> grid [1, 28, 28] -> merged 14x14 -> 4x4 windows:
        //   9 full 4x4 windows (64 patches each),
        //   6 edge 4x2 / 2x4 windows (32 patches each),
        //   1 corner 2x2 window (16 patches).
        let (win_idx, cu) = compute_window_index(&[[1, 28, 28]], 112, 2, 14).unwrap();
        let buckets = bucket_cu_seqlens(&cu).unwrap();
        assert_eq!(
            buckets,
            vec![
                SegmentBucket {
                    start: 0,
                    end: 576,
                    count: 9,
                    seg_len: 64,
                },
                SegmentBucket {
                    start: 576,
                    end: 768,
                    count: 6,
                    seg_len: 32,
                },
                SegmentBucket {
                    start: 768,
                    end: 784,
                    count: 1,
                    seg_len: 16,
                },
            ]
        );
        // Verify exact bijection via reverse_window_index.
        let rev = reverse_window_index(&win_idx);
        let restored: Vec<i32> = rev.iter().map(|&i| win_idx[i as usize]).collect();
        assert_eq!(restored, (0..196i32).collect::<Vec<_>>());

        // Grid divisible by 4 (merged 8x12) -> single uniform bucket of 6 windows x 64 patches.
        let (_, cu_uniform) = compute_window_index(&[[1, 16, 24]], 112, 2, 14).unwrap();
        let uniform_buckets = bucket_cu_seqlens(&cu_uniform).unwrap();
        assert_eq!(
            uniform_buckets,
            vec![SegmentBucket {
                start: 0,
                end: 384,
                count: 6,
                seg_len: 64,
            }]
        );
    }

    #[test]
    fn test_vision_attention_full_width_non_mirrored_rope_preserves_both_halves() {
        use crate::vision::rope_vision::rotate_half;

        if crate::accelerator::cuda_ops_available() {
            return;
        }

        let num_heads = 2usize;
        let head_dim = 8usize;
        let half_dim = head_dim / 2;
        let hidden = (num_heads * head_dim) as i64;
        let seq_len = 6i64;
        let cu_seqlens = [0i64, 4, 6];

        let make_mat = |rows: i64, cols: i64, seed: f32, dtype: DType| {
            let vals: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i as f32 * 0.071 + seed).sin()) * 0.45)
                .collect();
            let arr = MxArray::from_float32(&vals, &[rows, cols]).unwrap();
            if dtype == DType::Float32 {
                arr
            } else {
                arr.astype(dtype).unwrap()
            }
        };
        let make_bias = |rows: i64, seed: f32, dtype: DType| {
            let vals: Vec<f32> = (0..rows as usize)
                .map(|i| ((i as f32 * 0.19 + seed).cos()) * 0.05)
                .collect();
            let arr = MxArray::from_float32(&vals, &[rows]).unwrap();
            if dtype == DType::Float32 {
                arr
            } else {
                arr.astype(dtype).unwrap()
            }
        };
        let max_abs_diff = |a: &MxArray, b: &MxArray| -> f32 {
            let va = a.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            let vb = b.astype(DType::Float32).unwrap().to_float32_vec().unwrap();
            assert_eq!(va.len(), vb.len());
            va.iter()
                .zip(vb.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0_f32, f32::max)
        };

        // Construct an explicitly non-mirrored 3D `[S, 1, D]` RoPE table where the upper half
        // `D/2..D` carries independent phases from the lower half `0..D/2`.
        let mut cos_vals = vec![0.0_f32; seq_len as usize * head_dim];
        let mut sin_vals = vec![0.0_f32; seq_len as usize * head_dim];
        for s in 0..seq_len as usize {
            let row = s * head_dim;
            for d in 0..half_dim {
                let angle_lo = ((s * 3 + d + 1) as f32) * 0.23 + 0.15;
                let angle_hi = ((s * 5 + d + 2) as f32) * 0.41 + 1.35;
                cos_vals[row + d] = angle_lo.cos();
                sin_vals[row + d] = angle_lo.sin();
                cos_vals[row + half_dim + d] = angle_hi.cos();
                sin_vals[row + half_dim + d] = angle_hi.sin();
            }
        }
        assert!(
            (cos_vals[0] - cos_vals[half_dim]).abs() > 0.2
                && (sin_vals[0] - sin_vals[half_dim]).abs() > 0.2,
            "test table must have distinct lower and upper halves"
        );
        let cos_3d = MxArray::from_float32(&cos_vals, &[seq_len, 1, head_dim as i64]).unwrap();
        let sin_3d = MxArray::from_float32(&sin_vals, &[seq_len, 1, head_dim as i64]).unwrap();
        let cos_half_2d = cos_3d
            .slice_axis(2, 0, half_dim as i64)
            .unwrap()
            .squeeze(Some(&[1]))
            .unwrap();
        let sin_half_2d = sin_3d
            .slice_axis(2, 0, half_dim as i64)
            .unwrap()
            .squeeze(Some(&[1]))
            .unwrap();

        for dtype in [DType::Float32, DType::BFloat16] {
            let tol = if dtype == DType::Float32 { 1e-5 } else { 2e-3 };
            let wq = make_mat(hidden, hidden, 0.1, dtype);
            let wk = make_mat(hidden, hidden, 0.2, dtype);
            let wv = make_mat(hidden, hidden, 0.3, dtype);
            let bq = make_bias(hidden, 0.4, dtype);
            let bk = make_bias(hidden, 0.5, dtype);
            let bv = make_bias(hidden, 0.6, dtype);
            let wp = make_mat(hidden, hidden, 0.7, dtype);
            let bp = make_bias(hidden, 0.8, dtype);

            let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0)).unwrap();
            let bqkv = MxArray::concatenate_many(vec![&bq, &bk, &bv], Some(0)).unwrap();
            let qkv_lin = Linear::from_weights(&wqkv, Some(&bqkv)).unwrap();
            let proj_lin = Linear::from_weights(&wp, Some(&bp)).unwrap();

            let x_vals: Vec<f32> = (0..(seq_len * hidden) as usize)
                .map(|i| (i as f32 * 0.29 + 0.3).sin())
                .collect();
            let mut x = MxArray::from_float32(&x_vals, &[seq_len, hidden]).unwrap();
            if dtype != DType::Float32 {
                x = x.astype(dtype).unwrap();
            }

            // Explicit portable `q * cos + rotate_half(q) * sin` reference on the same fused QKV.
            let combined = qkv_lin.forward(&x).unwrap();
            let parts = combined.split_sections(&[hidden, 2 * hidden], -1).unwrap();
            let q_raw = parts[0]
                .reshape(&[seq_len, num_heads as i64, head_dim as i64])
                .unwrap();
            let k_raw = parts[1]
                .reshape(&[seq_len, num_heads as i64, head_dim as i64])
                .unwrap();
            let v_raw = parts[2]
                .reshape(&[seq_len, num_heads as i64, head_dim as i64])
                .unwrap();
            let q_ref = q_raw
                .mul(&cos_3d)
                .unwrap()
                .add(&rotate_half(&q_raw).unwrap().mul(&sin_3d).unwrap())
                .unwrap()
                .astype(dtype)
                .unwrap();
            let k_ref = k_raw
                .mul(&cos_3d)
                .unwrap()
                .add(&rotate_half(&k_raw).unwrap().mul(&sin_3d).unwrap())
                .unwrap()
                .astype(dtype)
                .unwrap();

            let scale = 1.0 / (head_dim as f64).sqrt();
            let mut seg_outs = Vec::new();
            for win in cu_seqlens.windows(2) {
                let (s0, s1) = (win[0], win[1]);
                let q_s = q_ref
                    .slice_axis(0, s0, s1)
                    .unwrap()
                    .reshape(&[1, s1 - s0, num_heads as i64, head_dim as i64])
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap();
                let k_s = k_ref
                    .slice_axis(0, s0, s1)
                    .unwrap()
                    .reshape(&[1, s1 - s0, num_heads as i64, head_dim as i64])
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap();
                let v_s = v_raw
                    .slice_axis(0, s0, s1)
                    .unwrap()
                    .reshape(&[1, s1 - s0, num_heads as i64, head_dim as i64])
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap();
                let att = scaled_dot_product_attention(&q_s, &k_s, &v_s, scale, None)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[s1 - s0, hidden])
                    .unwrap();
                seg_outs.push(att);
            }
            let att_ref = MxArray::concatenate_many(seg_outs.iter().collect(), Some(0)).unwrap();
            let expected = proj_lin.forward(&att_ref).unwrap();

            let attn_fused = Qwen2_5VlVisionAttention::new(
                VisionQkvProj::Fused(qkv_lin),
                proj_lin,
                num_heads,
                head_dim,
            );
            let got = attn_fused
                .forward(&x, &cu_seqlens, &cos_3d, &sin_3d)
                .unwrap();
            let half_mirrored = attn_fused
                .forward(&x, &cu_seqlens, &cos_half_2d, &sin_half_2d)
                .unwrap();

            assert_eq!(got.dtype().unwrap(), dtype);
            let diff_ref = max_abs_diff(&got, &expected);
            let diff_mirrored = max_abs_diff(&got, &half_mirrored);
            assert!(
                diff_ref <= tol,
                "full-width non-mirrored vision RoPE mismatch (dtype={dtype:?}): diff={diff_ref} > {tol}"
            );
            assert!(
                diff_mirrored > 1e-2,
                "full-width non-mirrored vision RoPE must differ from half-mirrored output (dtype={dtype:?}): diff_mirrored={diff_mirrored}"
            );
        }
    }
}
