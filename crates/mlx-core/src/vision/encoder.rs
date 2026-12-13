//! Vision Encoder
//!
//! Internal implementation - not exposed to TypeScript.
//! Transformer encoder layers for vision models.
//! Uses GELU activation and LayerNorm (not RMSNorm like language models).

use crate::array::MxArray;
use crate::array::attention::scaled_dot_product_attention;
use crate::nn::activations::Activations;
use crate::nn::{LayerNorm, Linear};
use crate::vision::rope_vision::{
    apply_rotary_pos_emb_vision_precomputed, precompute_rotary_cos_sin,
    precompute_rotary_cos_sin_half,
};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use std::sync::Arc;

/// If `segment_boundaries` partitions `0..seq_len` into `K >= 1` equal-length
/// segments of length `L > 0` (`K * L == seq_len`), returns `Some((K, L))`.
/// Otherwise returns `None`.
fn uniform_segment_layout(segment_boundaries: &[i64], seq_len: i64) -> Option<(i64, i64)> {
    let num_segments = segment_boundaries.len().checked_sub(1)?;
    if num_segments == 0 {
        return None;
    }
    let seg_len = segment_boundaries[1] - segment_boundaries[0];
    if seg_len <= 0 {
        return None;
    }
    if segment_boundaries
        .windows(2)
        .all(|pair| pair[1] - pair[0] == seg_len)
        && (num_segments as i64).checked_mul(seg_len) == Some(seq_len)
    {
        Some((num_segments as i64, seg_len))
    } else {
        None
    }
}

fn tile_half_cos_sin(cos: &MxArray, sin: &MxArray) -> Result<(MxArray, MxArray)> {
    let half_dim = cos.shape_at(1)?;
    let cos_3d = cos.reshape(&[-1, 1, half_dim])?;
    let sin_3d = sin.reshape(&[-1, 1, half_dim])?;
    let cos_full = MxArray::tile(&cos_3d, &[1, 1, 2])?;
    let sin_full = MxArray::tile(&sin_3d, &[1, 1, 2])?;
    Ok((cos_full, sin_full))
}

#[cfg(all(test, not(feature = "test-hooks")))]
thread_local! {
    /// Test-only call counter for [`VisionAttention::build_attention_mask`],
    /// used to assert that callers hoist mask construction once per forward
    /// pass instead of rebuilding it on every transformer layer.
    /// Thread-local so concurrently-running unrelated tests (which also
    /// exercise vision attention) can't interfere with a given test's count.
    pub(crate) static BUILD_ATTENTION_MASK_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "test-hooks")]
thread_local! {
    /// Test-only call counter for [`VisionAttention::build_attention_mask`],
    /// used to assert that callers hoist mask construction once per forward
    /// pass instead of rebuilding it on every transformer layer.
    /// Thread-local so concurrently-running unrelated tests (which also
    /// exercise vision attention) can't interfere with a given test's count.
    #[doc(hidden)]
    pub static BUILD_ATTENTION_MASK_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Vision Attention (internal)
///
/// Self-attention for vision transformers with fused QKV projection.
pub struct VisionAttention {
    /// Fused Q/K/V projection [dim, dim * 3]
    qkv: Arc<Linear>,
    /// Output projection [dim, dim]
    out_proj: Arc<Linear>,
    /// Number of attention heads
    num_heads: u32,
    /// Dimension per head
    head_dim: u32,
    /// Attention scale factor
    scale: f32,
}

impl VisionAttention {
    /// Create a new Vision Attention layer
    ///
    /// # Arguments
    /// * `dim` - Model dimension
    /// * `num_heads` - Number of attention heads
    /// * `qkv_weight` - Fused QKV weight [dim * 3, dim]
    /// * `qkv_bias` - Optional QKV bias [dim * 3]
    /// * `out_weight` - Output projection weight [dim, dim]
    /// * `out_bias` - Optional output bias [dim]
    pub fn new(
        dim: u32,
        num_heads: u32,
        qkv_weight: &MxArray,
        qkv_bias: Option<&MxArray>,
        out_weight: &MxArray,
        out_bias: Option<&MxArray>,
    ) -> Result<Self> {
        if num_heads == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "num_heads must be greater than 0",
            ));
        }
        if !dim.is_multiple_of(num_heads) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "dim ({}) must be divisible by num_heads ({})",
                    dim, num_heads
                ),
            ));
        }
        let head_dim = dim / num_heads;
        let scale = (head_dim as f32).powf(-0.5);

        let qkv = Linear::from_weights(qkv_weight, qkv_bias)?;
        let out_proj = Linear::from_weights(out_weight, out_bias)?;

        Ok(Self {
            qkv: Arc::new(qkv),
            out_proj: Arc::new(out_proj),
            num_heads,
            head_dim,
            scale,
        })
    }

    /// Get the QKV projection weight
    pub fn get_qkv_weight(&self) -> MxArray {
        self.qkv.get_weight()
    }

    /// Get the QKV projection bias
    pub fn get_qkv_bias(&self) -> Option<MxArray> {
        self.qkv.get_bias()
    }

    /// Get the output projection weight
    pub fn get_out_proj_weight(&self) -> MxArray {
        self.out_proj.get_weight()
    }

    /// Get the output projection bias
    pub fn get_out_proj_bias(&self) -> Option<MxArray> {
        self.out_proj.get_bias()
    }

    /// Build attention mask from cumulative sequence lengths.
    ///
    /// Creates a mask where positions within the same sub-sequence can attend
    /// to each other (mask=0) and positions in different sub-sequences are
    /// penalized (mask=1). This matches the Python mlx-vlm implementation.
    ///
    /// This is a pure function of `cu_seqlens`/`seq_len`/`dtype`. Callers that
    /// run multiple transformer layers per forward pass (e.g. a full vision
    /// encoder stack) share one `cu_seqlens` across all layers -- build the
    /// mask once via this function and reuse it (see
    /// [`Self::forward_with_mask`]) instead of calling [`Self::forward`]
    /// once per layer, which would rebuild an identical mask every time.
    ///
    /// # Arguments
    /// * `cu_seqlens` - Cumulative sequence lengths, e.g. [0, 196, 392]
    /// * `seq_len` - Total sequence length
    /// * `dtype` - Output dtype for the mask
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn build_attention_mask(
        cu_seqlens: &MxArray,
        seq_len: i64,
        dtype: crate::array::DType,
    ) -> Result<MxArray> {
        Self::build_attention_mask_inner(cu_seqlens, seq_len, dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn build_attention_mask(
        cu_seqlens: &MxArray,
        seq_len: i64,
        dtype: crate::array::DType,
    ) -> Result<MxArray> {
        Self::build_attention_mask_inner(cu_seqlens, seq_len, dtype)
    }

    fn build_attention_mask_inner(
        cu_seqlens: &MxArray,
        seq_len: i64,
        dtype: crate::array::DType,
    ) -> Result<MxArray> {
        #[cfg(any(test, feature = "test-hooks"))]
        BUILD_ATTENTION_MASK_CALLS.with(|c| c.set(c.get() + 1));

        // Eval cu_seqlens so we can read values
        cu_seqlens.eval();
        let num_boundaries = cu_seqlens.size()? as usize;

        // positions = arange(0, seq_len) as int32: [seq_len]
        let positions = MxArray::arange(
            0.0,
            seq_len as f64,
            Some(1.0),
            Some(crate::array::DType::Int32),
        )?;

        // Build segment_ids: for each position, which segment it belongs to.
        // segment_ids[i] = number of boundaries in cu_seqlens[1..n-1] that are <= i
        // Start with zeros
        let mut segment_ids = MxArray::zeros(&[seq_len], Some(crate::array::DType::Int32))?;

        // For each interior boundary (skip first=0 and last=seq_len),
        // increment segment_ids where positions >= boundary
        for b in 1..num_boundaries.saturating_sub(1) {
            let boundary_val = cu_seqlens.item_at_int32(b)?;
            let boundary = MxArray::from_int32(&[boundary_val], &[1])?;
            // (positions >= boundary) broadcasts [seq_len] >= [1] -> [seq_len] bool
            let ge = positions.greater_equal(&boundary)?;
            // Cast bool to int32 and accumulate
            let ge_int = ge.astype(crate::array::DType::Int32)?;
            segment_ids = segment_ids.add(&ge_int)?;
        }

        // Build mask: segment_ids[i] != segment_ids[j] -> 1.0, else 0.0
        // row_ids: [seq_len, 1], col_ids: [1, seq_len] -> broadcast to [seq_len, seq_len]
        let row_ids = segment_ids.reshape(&[seq_len, 1])?;
        let col_ids = segment_ids.reshape(&[1, seq_len])?;
        let mask_bool = row_ids.not_equal(&col_ids)?;

        // Convert to additive mask: masked positions get large negative value
        // SDPA adds mask to scores, so -1e9 makes cross-segment attention near-zero
        let mask = mask_bool.astype(dtype)?;
        let neg_inf = MxArray::full(&[1], napi::Either::A(-1e9), Some(dtype))?;
        let mask = mask.mul(&neg_inf)?;
        mask.reshape(&[1, seq_len, seq_len])
    }

    fn try_fused_qkv_rope_split_cuda(
        &self,
        qkv: &MxArray,
        cos: &MxArray,
        sin: &MxArray,
        batch_segments: i64,
    ) -> Option<(MxArray, MxArray, MxArray)> {
        if !crate::accelerator::cuda_ops_available()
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
        let ok = unsafe {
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
        let q = MxArray::from_handle(out_q, "vision_qkv_rope_split_cuda:q").ok()?;
        let k = MxArray::from_handle(out_k, "vision_qkv_rope_split_cuda:k").ok()?;
        let v = MxArray::from_handle(out_v, "vision_qkv_rope_split_cuda:v").ok()?;
        Some((q, k, v))
    }

    fn attention_inputs(
        &self,
        x: &MxArray,
        rotary_pos_emb: Option<&MxArray>,
        rotary_cos_sin: Option<(&MxArray, &MxArray)>,
        batch_segments: i64,
    ) -> Result<(MxArray, MxArray, MxArray, i64)> {
        let shape = x.shape()?;
        let seq_len = shape[0];
        let _dim = shape[1];

        // QKV projection: [seq_len, dim] -> [seq_len, dim*3]
        let qkv = self.qkv.forward(x)?;

        // CUDA fused fast path: QKV split + exact FP32 2D RoPE + transpose directly to
        // [batch_segments, num_heads, seq_len / batch_segments, head_dim].
        let mut owned_full_cos_sin: Option<(MxArray, MxArray)> = None;
        if let Some((cos, sin)) = rotary_cos_sin {
            let cos_ndim = cos.ndim()?;
            if cos_ndim == 2 {
                if let Some((q, k, v)) =
                    self.try_fused_qkv_rope_split_cuda(&qkv, cos, sin, batch_segments)
                {
                    return Ok((q, k, v, seq_len));
                }
                owned_full_cos_sin = Some(tile_half_cos_sin(cos, sin)?);
            } else if crate::accelerator::cuda_ops_available()
                && self.head_dim > 0
                && self.head_dim.is_multiple_of(2)
                && cos_ndim == 3
                && sin.ndim()? == 3
                && cos.shape_at(1)? == 1
                && sin.shape_at(1)? == 1
                && cos.shape_at(2)? == i64::from(self.head_dim)
                && sin.shape_at(2)? == i64::from(self.head_dim)
            {
                let half = i64::from(self.head_dim / 2);
                let cos_h = cos.slice_axis(2, 0, half)?.squeeze(Some(&[1]))?;
                let sin_h = sin.slice_axis(2, 0, half)?.squeeze(Some(&[1]))?;
                if let Some((q, k, v)) =
                    self.try_fused_qkv_rope_split_cuda(&qkv, &cos_h, &sin_h, batch_segments)
                {
                    return Ok((q, k, v, seq_len));
                }
            }
        } else if let Some(freqs) = rotary_pos_emb
            && crate::accelerator::cuda_ops_available()
            && self.head_dim > 0
            && self.head_dim.is_multiple_of(2)
        {
            let (cos_h, sin_h) = precompute_rotary_cos_sin_half(freqs)?;
            if let Some((q, k, v)) =
                self.try_fused_qkv_rope_split_cuda(&qkv, &cos_h, &sin_h, batch_segments)
            {
                return Ok((q, k, v, seq_len));
            }
            owned_full_cos_sin = Some(tile_half_cos_sin(&cos_h, &sin_h)?);
        }

        // Reshape to [seq_len, 3, num_heads, head_dim]
        let qkv = qkv.reshape(&[seq_len, 3, self.num_heads as i64, self.head_dim as i64])?;

        // Transpose to [3, seq_len, num_heads, head_dim]
        let qkv = qkv.transpose(Some(&[1, 0, 2, 3]))?;

        // Split Q, K, V: each [1, seq_len, num_heads, head_dim] -> [seq_len, num_heads, head_dim]
        let q = qkv.slice_axis(0, 0, 1)?.squeeze(Some(&[0]))?;
        let k = qkv.slice_axis(0, 1, 2)?.squeeze(Some(&[0]))?;
        let v = qkv.slice_axis(0, 2, 3)?.squeeze(Some(&[0]))?;

        // Apply rotary position embeddings if provided
        let (q, k) = if let Some((ref cos, ref sin)) = owned_full_cos_sin {
            let q_rot = apply_rotary_pos_emb_vision_precomputed(&q, cos, sin)?;
            let k_rot = apply_rotary_pos_emb_vision_precomputed(&k, cos, sin)?;
            (q_rot, k_rot)
        } else if let Some((cos, sin)) = rotary_cos_sin {
            let q_rot = apply_rotary_pos_emb_vision_precomputed(&q, cos, sin)?;
            let k_rot = apply_rotary_pos_emb_vision_precomputed(&k, cos, sin)?;
            (q_rot, k_rot)
        } else if let Some(freqs) = rotary_pos_emb {
            let (cos, sin) = precompute_rotary_cos_sin(freqs)?;
            let q_rot = apply_rotary_pos_emb_vision_precomputed(&q, &cos, &sin)?;
            let k_rot = apply_rotary_pos_emb_vision_precomputed(&k, &cos, &sin)?;
            (q_rot, k_rot)
        } else {
            (q, k)
        };

        // Reshape to [batch_segments, seg_len, num_heads, head_dim] then transpose to
        // [batch_segments, num_heads, seg_len, head_dim] for SDPA
        let seg_len = seq_len / batch_segments;
        let q = q
            .reshape(&[
                batch_segments,
                seg_len,
                self.num_heads as i64,
                self.head_dim as i64,
            ])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let k = k
            .reshape(&[
                batch_segments,
                seg_len,
                self.num_heads as i64,
                self.head_dim as i64,
            ])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let v = v
            .reshape(&[
                batch_segments,
                seg_len,
                self.num_heads as i64,
                self.head_dim as i64,
            ])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        Ok((q, k, v, seq_len))
    }

    fn project_attention_output(&self, output: MxArray, seq_len: i64) -> Result<MxArray> {
        // Transpose back: [K, num_heads, seg_len, head_dim] -> [K, seg_len, num_heads, head_dim]
        let output = output.transpose(Some(&[0, 2, 1, 3]))?;

        // Reshape: [seq_len, dim] (K * seg_len == seq_len)
        let output = output.reshape(&[seq_len, (self.num_heads * self.head_dim) as i64])?;

        // Output projection
        self.out_proj.forward(&output)
    }

    /// Forward pass using a pre-built additive attention mask.
    ///
    /// Prefer this over [`Self::forward`] when calling it once per layer
    /// across multiple layers in the same forward pass with the same
    /// `cu_seqlens`/`seq_len`/`dtype`: build the mask once with
    /// [`Self::build_attention_mask`] and reuse it here instead of
    /// rebuilding an identical mask on every call.
    ///
    /// # Arguments
    /// * `x` - Input tensor [seq_len, dim]
    /// * `attention_mask` - Pre-built additive mask [1, seq_len, seq_len] (or `None` for full attention)
    /// * `rotary_pos_emb` - Rotary position embeddings [seq_len, head_dim/2]
    ///
    /// # Returns
    /// * Output tensor [seq_len, dim]
    pub fn forward_with_mask(
        &self,
        x: &MxArray,
        attention_mask: Option<&MxArray>,
        rotary_pos_emb: Option<&MxArray>,
    ) -> Result<MxArray> {
        let (q, k, v, seq_len) = self.attention_inputs(x, rotary_pos_emb, None, 1)?;

        // Use fused scaled dot-product attention (Metal/CUDA kernel)
        // mask shape [1, seq_len, seq_len] broadcasts to [1, num_heads, seq_len, seq_len]
        let output = scaled_dot_product_attention(&q, &k, &v, self.scale as f64, attention_mask)?;

        self.project_attention_output(output, seq_len)
    }

    fn forward_segmented_inner(
        &self,
        x: &MxArray,
        segment_boundaries: &[i64],
        rotary_pos_emb: Option<&MxArray>,
        rotary_cos_sin: Option<(&MxArray, &MxArray)>,
    ) -> Result<MxArray> {
        let seq_len = x.shape()?[0];
        if segment_boundaries.len() < 2
            || segment_boundaries.first().copied() != Some(0)
            || segment_boundaries.last().copied() != Some(seq_len)
            || segment_boundaries.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "vision attention segment boundaries must be a contiguous, non-empty cover of 0..{seq_len}, got {segment_boundaries:?}"
                ),
            ));
        }

        let uniform = uniform_segment_layout(segment_boundaries, seq_len);
        let batch_segments = uniform.map_or(1, |(k, _)| k);
        let (q, k, v, _) =
            self.attention_inputs(x, rotary_pos_emb, rotary_cos_sin, batch_segments)?;

        let output = if uniform.is_some() {
            // Uniform-length segments (single image or uniform multi-page PDF/frames):
            // q, k, v are already [K, num_heads, L, head_dim] -> single batched SDPA.
            scaled_dot_product_attention(&q, &k, &v, self.scale as f64, None)?
        } else {
            let mut outputs = Vec::with_capacity(segment_boundaries.len() - 1);
            for pair in segment_boundaries.windows(2) {
                let start = pair[0];
                let end = pair[1];
                let q_segment = q.slice_axis(2, start, end)?;
                let k_segment = k.slice_axis(2, start, end)?;
                let v_segment = v.slice_axis(2, start, end)?;
                outputs.push(scaled_dot_product_attention(
                    &q_segment,
                    &k_segment,
                    &v_segment,
                    self.scale as f64,
                    None,
                )?);
            }
            let refs: Vec<&MxArray> = outputs.iter().collect();
            MxArray::concatenate_many(refs, Some(2))?
        };
        self.project_attention_output(output, seq_len)
    }

    /// Forward variable-length image segments without constructing a global
    /// quadratic block-diagonal mask.
    ///
    /// Q/K/V projections and the output projection still run once over the
    /// concatenated token stream. Only SDPA is split at the cumulative segment
    /// boundaries, matching mlx-vlm's Qwen3-VL vision attention. Since the old
    /// additive mask allowed attention only within each segment, this preserves
    /// the same attention semantics while reducing mask storage from
    /// `O(total_tokens^2)` to zero and attention work to
    /// `O(sum(segment_tokens^2))`.
    pub fn forward_segmented(
        &self,
        x: &MxArray,
        segment_boundaries: &[i64],
        rotary_pos_emb: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_segmented_inner(x, segment_boundaries, rotary_pos_emb, None)
    }

    /// Variant of [`Self::forward_segmented`] taking precomputed FP32
    /// `(cos, sin)` tensors from [`precompute_rotary_cos_sin`] so multi-layer
    /// vision stacks avoid recomputing RoPE trig/tile on every layer.
    pub fn forward_segmented_with_cos_sin(
        &self,
        x: &MxArray,
        segment_boundaries: &[i64],
        rotary_cos_sin: Option<(&MxArray, &MxArray)>,
    ) -> Result<MxArray> {
        self.forward_segmented_inner(x, segment_boundaries, None, rotary_cos_sin)
    }

    /// Forward pass, building the attention mask from `cu_seqlens` internally.
    ///
    /// Prefer [`Self::forward_with_mask`] when calling this repeatedly with
    /// the same `cu_seqlens`/`seq_len`/`dtype` across multiple layers in one
    /// forward pass (e.g. a transformer stack): build the mask once and
    /// reuse it, instead of rebuilding an identical mask on every call.
    ///
    /// # Arguments
    /// * `x` - Input tensor [seq_len, dim]
    /// * `cu_seqlens` - Cumulative sequence lengths for variable-length batching
    /// * `rotary_pos_emb` - Rotary position embeddings [seq_len, head_dim/2]
    ///
    /// # Returns
    /// * Output tensor [seq_len, dim]
    pub fn forward(
        &self,
        x: &MxArray,
        cu_seqlens: &MxArray,
        rotary_pos_emb: Option<&MxArray>,
    ) -> Result<MxArray> {
        let seq_len = x.shape()?[0];
        let input_dtype = x.dtype()?;
        let attention_mask = Self::build_attention_mask(cu_seqlens, seq_len, input_dtype)?;
        self.forward_with_mask(x, Some(&attention_mask), rotary_pos_emb)
    }
}

/// Vision MLP (internal)
///
/// Feed-forward network for vision transformers with GELU activation.
#[derive(Clone)]
pub struct VisionMLP {
    /// First linear layer (expansion)
    fc1: Arc<Linear>,
    /// Second linear layer (projection)
    fc2: Arc<Linear>,
}

impl VisionMLP {
    /// Create a new Vision MLP
    ///
    /// # Arguments
    /// * `fc1_weight` - First layer weight [intermediate_size, dim]
    /// * `fc1_bias` - Optional first layer bias
    /// * `fc2_weight` - Second layer weight [dim, intermediate_size]
    /// * `fc2_bias` - Optional second layer bias
    pub fn new(
        fc1_weight: &MxArray,
        fc1_bias: Option<&MxArray>,
        fc2_weight: &MxArray,
        fc2_bias: Option<&MxArray>,
    ) -> Result<Self> {
        let fc1 = Linear::from_weights(fc1_weight, fc1_bias)?;
        let fc2 = Linear::from_weights(fc2_weight, fc2_bias)?;

        Ok(Self {
            fc1: Arc::new(fc1),
            fc2: Arc::new(fc2),
        })
    }

    /// Get fc1 weight
    pub fn get_fc1_weight(&self) -> MxArray {
        self.fc1.get_weight()
    }

    /// Get fc1 bias
    pub fn get_fc1_bias(&self) -> Option<MxArray> {
        self.fc1.get_bias()
    }

    /// Get fc2 weight
    pub fn get_fc2_weight(&self) -> MxArray {
        self.fc2.get_weight()
    }

    /// Get fc2 bias
    pub fn get_fc2_bias(&self) -> Option<MxArray> {
        self.fc2.get_bias()
    }

    /// Forward pass with GELU activation
    ///
    /// # Arguments
    /// * `x` - Input tensor
    ///
    /// # Returns
    /// * Output tensor
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let hidden = self.fc1.forward(x)?;
        let activated = Activations::gelu(&hidden)?;
        self.fc2.forward(&activated)
    }
}

/// Vision Encoder Layer (internal)
///
/// Single transformer encoder layer for vision models.
/// Uses pre-norm architecture with LayerNorm.
pub struct VisionEncoderLayer {
    /// Pre-attention LayerNorm
    layer_norm1: Arc<LayerNorm>,
    /// Post-attention LayerNorm
    layer_norm2: Arc<LayerNorm>,
    /// Self-attention
    self_attn: Arc<VisionAttention>,
    /// Feed-forward MLP
    mlp: Arc<VisionMLP>,
}

impl VisionEncoderLayer {
    /// Create a new Vision Encoder Layer
    pub fn new(
        layer_norm1: &LayerNorm,
        layer_norm2: &LayerNorm,
        self_attn: &VisionAttention,
        mlp: &VisionMLP,
    ) -> Self {
        Self {
            layer_norm1: Arc::new(layer_norm1.clone()),
            layer_norm2: Arc::new(layer_norm2.clone()),
            self_attn: Arc::new(VisionAttention {
                qkv: self_attn.qkv.clone(),
                out_proj: self_attn.out_proj.clone(),
                num_heads: self_attn.num_heads,
                head_dim: self_attn.head_dim,
                scale: self_attn.scale,
            }),
            mlp: Arc::new(VisionMLP {
                fc1: mlp.fc1.clone(),
                fc2: mlp.fc2.clone(),
            }),
        }
    }

    /// Get the self-attention module
    pub fn self_attn(&self) -> &VisionAttention {
        &self.self_attn
    }

    /// Get the MLP module
    pub fn mlp(&self) -> &VisionMLP {
        &self.mlp
    }

    /// Get LayerNorm 1 (pre-attention)
    pub fn layer_norm1(&self) -> &LayerNorm {
        &self.layer_norm1
    }

    /// Get LayerNorm 2 (post-attention)
    pub fn layer_norm2(&self) -> &LayerNorm {
        &self.layer_norm2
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

    /// Forward pass using a pre-built additive attention mask.
    ///
    /// Prefer this over [`Self::forward`] when a caller runs multiple layers
    /// per forward pass with the same `cu_seqlens` (e.g. a full encoder
    /// stack): build the mask once (see
    /// [`VisionAttention::build_attention_mask`]) and reuse it across all
    /// layers instead of rebuilding an identical mask per layer.
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [seq_len, dim]
    /// * `attention_mask` - Pre-built additive mask [1, seq_len, seq_len] (or `None` for full attention)
    /// * `rotary_pos_emb` - Rotary position embeddings
    ///
    /// # Returns
    /// * Output tensor [seq_len, dim]
    pub fn forward_with_mask(
        &self,
        hidden_states: &MxArray,
        attention_mask: Option<&MxArray>,
        rotary_pos_emb: Option<&MxArray>,
    ) -> Result<MxArray> {
        // Self-attention with residual fused into layer_norm2
        let normed = self.layer_norm1.forward(hidden_states)?;
        let attn_output =
            self.self_attn
                .forward_with_mask(&normed, attention_mask, rotary_pos_emb)?;
        let (hidden_states, normed2) =
            Self::add_residual_layer_norm(&self.layer_norm2, &attn_output, hidden_states)?;

        // MLP with residual
        let mlp_output = self.mlp.forward(&normed2)?;
        hidden_states.add(&mlp_output)
    }

    /// Forward with attention split at variable-length image/frame boundaries.
    /// Pointwise norms/MLP and both residuals remain on the concatenated stream;
    /// only the attention operation is segmented.
    pub fn forward_segmented(
        &self,
        hidden_states: &MxArray,
        segment_boundaries: &[i64],
        rotary_pos_emb: Option<&MxArray>,
    ) -> Result<MxArray> {
        let normed = self.layer_norm1.forward(hidden_states)?;
        let attn_output =
            self.self_attn
                .forward_segmented(&normed, segment_boundaries, rotary_pos_emb)?;
        let (hidden_states, normed2) =
            Self::add_residual_layer_norm(&self.layer_norm2, &attn_output, hidden_states)?;

        let mlp_output = self.mlp.forward(&normed2)?;
        hidden_states.add(&mlp_output)
    }

    /// Forward with segmented attention using precomputed FP32 `(cos, sin)`
    /// rotary embeddings hoisted once per forward pass.
    pub fn forward_segmented_with_cos_sin(
        &self,
        hidden_states: &MxArray,
        segment_boundaries: &[i64],
        rotary_cos_sin: Option<(&MxArray, &MxArray)>,
    ) -> Result<MxArray> {
        let normed = self.layer_norm1.forward(hidden_states)?;
        let (hidden_states, mlp_output) = self.forward_segmented_from_normed(
            hidden_states,
            &normed,
            segment_boundaries,
            rotary_cos_sin,
        )?;
        hidden_states.add(&mlp_output)
    }

    /// Forward with segmented attention given an already-normalized `normed1`
    /// (`layer_norm1(hidden_states)`), returning `(hidden_states_after_attn, mlp_output)`
    /// so multi-layer callers can fuse `hidden_states_after_attn + mlp_output`
    /// into the next layer's `layer_norm1`.
    pub(crate) fn forward_segmented_from_normed(
        &self,
        hidden_states: &MxArray,
        normed1: &MxArray,
        segment_boundaries: &[i64],
        rotary_cos_sin: Option<(&MxArray, &MxArray)>,
    ) -> Result<(MxArray, MxArray)> {
        let attn_output = self.self_attn.forward_segmented_with_cos_sin(
            normed1,
            segment_boundaries,
            rotary_cos_sin,
        )?;
        let (hidden_states, normed2) =
            Self::add_residual_layer_norm(&self.layer_norm2, &attn_output, hidden_states)?;

        let mlp_output = self.mlp.forward(&normed2)?;
        Ok((hidden_states, mlp_output))
    }

    /// Forward pass, building the attention mask from `cu_seqlens` internally.
    ///
    /// Prefer [`Self::forward_with_mask`] when calling this repeatedly with
    /// the same `cu_seqlens` across multiple layers in one forward pass.
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [seq_len, dim]
    /// * `cu_seqlens` - Cumulative sequence lengths
    /// * `rotary_pos_emb` - Rotary position embeddings
    ///
    /// # Returns
    /// * Output tensor [seq_len, dim]
    pub fn forward(
        &self,
        hidden_states: &MxArray,
        cu_seqlens: &MxArray,
        rotary_pos_emb: Option<&MxArray>,
    ) -> Result<MxArray> {
        // Self-attention with residual fused into layer_norm2
        let normed = self.layer_norm1.forward(hidden_states)?;
        let attn_output = self
            .self_attn
            .forward(&normed, cu_seqlens, rotary_pos_emb)?;
        let (hidden_states, normed2) =
            Self::add_residual_layer_norm(&self.layer_norm2, &attn_output, hidden_states)?;

        // MLP with residual
        let mlp_output = self.mlp.forward(&normed2)?;
        hidden_states.add(&mlp_output)
    }
}

/// Build cumulative per-image/frame segment boundaries from `grid_thw` for
/// [`VisionEncoderLayer::forward_segmented`].
///
/// Validates that the cumulative boundaries cover `total_seq_len` exactly
/// without overflowing `i64`.
pub(crate) fn build_vision_segment_boundaries(
    grid_thw: &MxArray,
    total_seq_len: i64,
) -> Result<Vec<i64>> {
    let grid_data = grid_thw.to_int32()?;
    let num_images = grid_thw.shape()?[0] as usize;

    let mut segment_boundaries: Vec<i64> = vec![0];
    for img_idx in 0..num_images {
        let t = i64::from(grid_data[img_idx * 3]);
        let h_dim = i64::from(grid_data[img_idx * 3 + 1]);
        let w_dim = i64::from(grid_data[img_idx * 3 + 2]);
        let segment_len = h_dim
            .checked_mul(w_dim)
            .ok_or_else(|| Error::from_reason("Vision segment length overflow"))?;
        for _ in 0..t {
            let prev = *segment_boundaries.last().unwrap_or(&0);
            segment_boundaries.push(
                prev.checked_add(segment_len).ok_or_else(|| {
                    Error::from_reason("Vision cumulative segment length overflow")
                })?,
            );
        }
    }
    if segment_boundaries.last().copied() != Some(total_seq_len) {
        return Err(Error::from_reason(format!(
            "Vision grid covers {} patches but patch embedding produced {total_seq_len}",
            segment_boundaries.last().copied().unwrap_or(0),
        )));
    }
    Ok(segment_boundaries)
}

impl Clone for VisionEncoderLayer {
    fn clone(&self) -> Self {
        Self {
            layer_norm1: self.layer_norm1.clone(),
            layer_norm2: self.layer_norm2.clone(),
            self_attn: self.self_attn.clone(),
            mlp: self.mlp.clone(),
        }
    }
}
