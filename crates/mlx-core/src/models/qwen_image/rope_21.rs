//! 3D Multi-Axis Rotary Position Embeddings (RoPE) for Qwen-Image 2.1.
//!
//! Exact match to `diffusers` `QwenImage21Rope` (`theta = 10000.0`, `axes_dims = [16, 56, 56]`)
//! and `sdcpp` `QwenImage21Layout`:
//! - Single-stream interleaved text/image sequence where each VLM `<|image_pad|>` slot expands to
//!   a `2×2` group of 4 latent tokens (`expand_vlm_image_mask`).
//! - Contiguous text runs of length `T` emit `(pos + k, pos + k, pos + k)` for `k in 0..T` and
//!   advance `pos += T`.
//! - Each image block `(h, w)` (delimited by `img_shapes`, NOT by merging adjacent `true` runs)
//!   freezes the frame axis at `pos`, lays out zero-centered spatial coordinates
//!   `h in [-(h - h/2) .. h/2)` and `w in [-(w - w/2) .. w/2)`, and advances
//!   `pos += max(h, w)` (NOT `+ 1`).
//! - Produces FP32 `[S, 64]` `(cos, sin)` tables split into contiguous `prefix` and `target`
//!   slices for KV-cache prefill (`joint_*` / `prefix_*`) and cached decode steps (`target_*`).
//! - Applies interleaved complex-pair rotation `(x_even * cos - x_odd * sin, x_even * sin + x_odd * cos)`
//!   in `Float32` on `[B, H, S, D]` tensors, cast back to the input dtype.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

/// Number of latent tokens represented by a single Qwen3-VL `<|image_pad|>` vision slot (`2×2`).
pub const VLM_IMG_TOKENS_PER_SLOT: usize = 4;

/// Default RoPE base frequency `theta` for Qwen-Image 2.1.
pub const QWEN_IMAGE_21_ROPE_THETA: f64 = 10_000.0;

/// Default per-axis RoPE dimensions `[frame, height, width]` for Qwen-Image 2.1 (sum = 128).
pub const QWEN_IMAGE_21_ROPE_AXES_DIMS: [i32; 3] = [16, 56, 56];

/// Precomputed FP32 cosine/sine tables for the Qwen-Image 2.1 single-stream joint sequence.
///
/// Every tensor has 2D shape `[S, half_dim]` (`[S, 64]` for `axes_dims = [16, 56, 56]`) in `Float32`.
/// Because the target image occupies the contiguous tail `[prefix_len..prefix_len + target_len]`,
/// `prefix_*` and `target_*` are direct slices of `joint_*`.
#[derive(Clone)]
pub struct QwenImage21RopeEmbeddings {
    /// Prefix (text + condition images) cosines: `[prefix_len, half_dim]` (`Float32`).
    pub prefix_cos: MxArray,
    /// Prefix (text + condition images) sines: `[prefix_len, half_dim]` (`Float32`).
    pub prefix_sin: MxArray,
    /// Target image cosines: `[target_len, half_dim]` (`Float32`).
    pub target_cos: MxArray,
    /// Target image sines: `[target_len, half_dim]` (`Float32`).
    pub target_sin: MxArray,
    /// Full joint sequence cosines: `[prefix_len + target_len, half_dim]` (`Float32`).
    pub joint_cos: MxArray,
    /// Full joint sequence sines: `[prefix_len + target_len, half_dim]` (`Float32`).
    pub joint_sin: MxArray,
    /// Number of prefix tokens (all text tokens and condition-image latent tokens).
    pub prefix_len: usize,
    /// Number of target image latent tokens (`h_target * w_target`).
    pub target_len: usize,
}

/// Expand a VLM-granularity image mask (`length = L_vlm + target_tokens / 4`) into the
/// joint transformer sequence mask by repeating every `true` slot 4× (`2×2` latent tokens)
/// while keeping every `false` text token at length 1.
pub fn expand_vlm_image_mask(img_mask_vlm: &[bool]) -> Vec<bool> {
    let true_count = img_mask_vlm.iter().filter(|&&b| b).count();
    let false_count = img_mask_vlm.len() - true_count;
    let mut expanded = Vec::with_capacity(false_count + true_count * VLM_IMG_TOKENS_PER_SLOT);
    for &is_img in img_mask_vlm {
        if is_img {
            expanded.extend_from_slice(&[true; VLM_IMG_TOKENS_PER_SLOT]);
        } else {
            expanded.push(false);
        }
    }
    expanded
}

/// Zero-centered starting coordinate for a spatial axis (`height` or `width`) of size `len`:
/// `-(len - len / 2)`, producing indices `-(len - len / 2) .. (len / 2)`.
///
/// Examples:
/// - `len = 64` -> `-32..=31`
/// - `len = 65` -> `-33..=31`
/// - `len = 2`  -> `-1..=0`
#[inline]
pub fn spatial_axis_start(len: usize) -> i64 {
    -((len - len / 2) as i64)
}

/// Compute exact 3-axis `(frame, height, width)` integer position IDs for every token of the
/// expanded joint sequence (`expanded_mask.len()` entries).
///
/// Block boundaries are taken strictly from `img_shapes` (condition images first, target image
/// last), so two adjacent image blocks with no text between them stay separate blocks and each
/// advances `position += max(h, w)`.
pub fn compute_position_ids(
    img_shapes: &[(usize, usize)],
    expanded_mask: &[bool],
) -> Result<Vec<[i64; 3]>> {
    if img_shapes.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "QwenImage21EmbedRope: img_shapes must contain at least the target image shape",
        ));
    }
    let mut expected_img_tokens = 0usize;
    for (idx, &(h, w)) in img_shapes.iter().enumerate() {
        if h == 0 || w == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("QwenImage21EmbedRope: image {idx} has zero spatial dimension ({h}, {w})"),
            ));
        }
        expected_img_tokens = h
            .checked_mul(w)
            .and_then(|area| expected_img_tokens.checked_add(area))
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    "QwenImage21EmbedRope: image token count overflow",
                )
            })?;
    }

    let actual_img_tokens = expanded_mask.iter().filter(|&&b| b).count();
    if actual_img_tokens != expected_img_tokens {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21EmbedRope: expanded image mask marks {actual_img_tokens} image tokens, \
                 but img_shapes sums to {expected_img_tokens}"
            ),
        ));
    }

    let total_len = expanded_mask.len();
    let mut positions = Vec::with_capacity(total_len);
    let mut cursor = 0usize;
    let mut position = 0i64;

    for (idx, &(h, w)) in img_shapes.iter().enumerate() {
        let block_start = expanded_mask[cursor..]
            .iter()
            .position(|&b| b)
            .map(|off| cursor + off)
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21EmbedRope: missing image mask slots for image {idx} ({h}x{w}) at cursor {cursor}"
                    ),
                )
            })?;

        // Contiguous text run [cursor .. block_start]
        let text_len = block_start - cursor;
        for k in 0..text_len {
            let p = position + k as i64;
            positions.push([p, p, p]);
        }
        position += text_len as i64;

        // Image block [block_start .. block_start + h * w]
        let block_len = h * w;
        let block_end = block_start + block_len;
        if block_end > total_len || !expanded_mask[block_start..block_end].iter().all(|&b| b) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21EmbedRope: image block {idx} ({h}x{w} = {block_len} tokens) at \
                     [{block_start}..{block_end}] does not align with contiguous true slots in expanded_mask"
                ),
            ));
        }

        let h_start = spatial_axis_start(h);
        let w_start = spatial_axis_start(w);
        for r in 0..h {
            let h_pos = h_start + r as i64;
            for c in 0..w {
                let w_pos = w_start + c as i64;
                positions.push([position, h_pos, w_pos]);
            }
        }

        cursor = block_end;
        position += h.max(w) as i64;
    }

    // Optional trailing text tokens after the last image block.
    if cursor < total_len {
        if expanded_mask[cursor..].iter().any(|&b| b) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21EmbedRope: unexpected image mask slot(s) after final image block at cursor {cursor}"
                ),
            ));
        }
        let trailing = total_len - cursor;
        for k in 0..trailing {
            let p = position + k as i64;
            positions.push([p, p, p]);
        }
    }

    Ok(positions)
}

/// 3D `(frame, height, width)` single-stream RoPE generator for Qwen-Image 2.1.
#[derive(Debug, Clone)]
pub struct QwenImage21EmbedRope {
    theta: f64,
    axes_dims: [i32; 3],
    inv_freqs: [Vec<f64>; 3],
    half_dim: usize,
}

impl Default for QwenImage21EmbedRope {
    fn default() -> Self {
        Self::new(QWEN_IMAGE_21_ROPE_THETA, QWEN_IMAGE_21_ROPE_AXES_DIMS)
    }
}

impl QwenImage21EmbedRope {
    /// Create a new Qwen-Image 2.1 3D RoPE generator.
    ///
    /// Standard Qwen-Image 2.1 parameters: `theta = 10000.0`, `axes_dims = [16, 56, 56]`.
    pub fn new(theta: f64, axes_dims: [i32; 3]) -> Self {
        assert!(
            theta.is_finite() && theta > 0.0,
            "QwenImage21EmbedRope theta must be finite and > 0, got {theta}"
        );
        let mut inv_freqs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut half_dim = 0usize;

        for (axis, &d) in axes_dims.iter().enumerate() {
            assert!(
                d > 0 && d % 2 == 0,
                "QwenImage21EmbedRope axis {axis} dim must be positive and even, got {d}"
            );
            let half = (d / 2) as usize;
            half_dim += half;
            let mut freqs = Vec::with_capacity(half);
            for k in 0..half {
                let exponent = (2 * k) as f64 / (d as f64);
                freqs.push(1.0 / theta.powf(exponent));
            }
            inv_freqs[axis] = freqs;
        }

        Self {
            theta,
            axes_dims,
            inv_freqs,
            half_dim,
        }
    }

    /// RoPE base frequency `theta`.
    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// Per-axis RoPE dimensions `[frame_dim, height_dim, width_dim]`.
    pub fn axes_dims(&self) -> [i32; 3] {
        self.axes_dims
    }

    /// Total number of complex frequency pairs (`sum(axes_dims) / 2`, e.g. `64`).
    pub fn half_dim(&self) -> usize {
        self.half_dim
    }

    #[inline]
    fn axis_cos_sin(&self, axis: usize, pos: i64) -> (Vec<f32>, Vec<f32>) {
        let freqs = &self.inv_freqs[axis];
        let p = pos as f64;
        let mut cos_v = Vec::with_capacity(freqs.len());
        let mut sin_v = Vec::with_capacity(freqs.len());
        for &inv_f in freqs {
            let angle = p * inv_f;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
        (cos_v, sin_v)
    }

    /// Compute FP32 `[S_joint, 64]` `(cos, sin)` tables (and `prefix` / `target` slices) from
    /// per-image `(h_lat, w_lat)` shapes (condition images first, target image last) and the
    /// VLM-granularity image mask `img_mask_vlm` (length `L_vlm + target_tokens / 4`, `true` at
    /// `<|image_pad|>` slots and appended target slots).
    pub fn forward(
        &self,
        img_shapes: &[(usize, usize)],
        img_mask_vlm: &[bool],
    ) -> Result<QwenImage21RopeEmbeddings> {
        let expanded_mask = expand_vlm_image_mask(img_mask_vlm);
        self.forward_expanded(img_shapes, &expanded_mask)
    }

    /// Compute FP32 `[S_joint, 64]` `(cos, sin)` tables (and `prefix` / `target` slices) from
    /// an already-expanded per-token `expanded_mask`.
    ///
    /// Requires the final entry in `img_shapes` (the target image) to occupy the contiguous
    /// tail `[prefix_len..S_joint]` of `expanded_mask`.
    pub fn forward_expanded(
        &self,
        img_shapes: &[(usize, usize)],
        expanded_mask: &[bool],
    ) -> Result<QwenImage21RopeEmbeddings> {
        if img_shapes.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21EmbedRope: img_shapes cannot be empty",
            ));
        }

        let mut expected_img_tokens = 0usize;
        for (idx, &(h, w)) in img_shapes.iter().enumerate() {
            if h == 0 || w == 0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21EmbedRope: image {idx} has zero spatial dimension ({h}, {w})"
                    ),
                ));
            }
            expected_img_tokens = h
                .checked_mul(w)
                .and_then(|area| expected_img_tokens.checked_add(area))
                .ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "QwenImage21EmbedRope: image token count overflow",
                    )
                })?;
        }

        let actual_img_tokens = expanded_mask.iter().filter(|&&b| b).count();
        if actual_img_tokens != expected_img_tokens {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21EmbedRope: expanded image mask marks {actual_img_tokens} image tokens, \
                     but img_shapes sums to {expected_img_tokens}"
                ),
            ));
        }

        let total_len = expanded_mask.len();
        let &(target_h, target_w) = img_shapes.last().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "QwenImage21EmbedRope: img_shapes cannot be empty",
            )
        })?;
        let target_len = target_h * target_w;
        let prefix_len = total_len - target_len;

        // Verify the target image occupies the exact contiguous tail [prefix_len..total_len].
        if !expanded_mask[prefix_len..total_len].iter().all(|&b| b) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21EmbedRope: target image ({target_h}x{target_w} = {target_len} tokens) \
                     must occupy the contiguous tail [{prefix_len}..{total_len}] of the joint sequence"
                ),
            ));
        }

        // Build [total_len, half_dim] cos/sin buffers with O(H + W) trig calls per image block.
        let mut cos_buf = Vec::with_capacity(total_len * self.half_dim);
        let mut sin_buf = Vec::with_capacity(total_len * self.half_dim);

        let mut cursor = 0usize;
        let mut position = 0i64;
        for (idx, &(h, w)) in img_shapes.iter().enumerate() {
            let block_start = expanded_mask[cursor..]
                .iter()
                .position(|&b| b)
                .map(|off| cursor + off)
                .ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImage21EmbedRope: missing image mask slots for image {idx} ({h}x{w}) at cursor {cursor}"
                        ),
                    )
                })?;

            let block_len = h * w;
            let block_end = block_start + block_len;
            if block_end > total_len || !expanded_mask[block_start..block_end].iter().all(|&b| b) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21EmbedRope: image block {idx} ({h}x{w} = {block_len} tokens) at \
                         [{block_start}..{block_end}] does not align with contiguous true slots in expanded_mask"
                    ),
                ));
            }

            // Text run [cursor .. block_start]: shared scalar position on all 3 axes.
            let text_len = block_start - cursor;
            for k in 0..text_len {
                let p = (position + k as i64) as f64;
                for freqs in &self.inv_freqs {
                    for &inv_f in freqs {
                        let angle = p * inv_f;
                        cos_buf.push(angle.cos() as f32);
                        sin_buf.push(angle.sin() as f32);
                    }
                }
            }
            position += text_len as i64;

            // Image block (h, w): constant frame `position`, zero-centered (h, w).
            let (cos_f, sin_f) = self.axis_cos_sin(0, position);
            let h_start = spatial_axis_start(h);
            let w_start = spatial_axis_start(w);
            let height_table: Vec<(Vec<f32>, Vec<f32>)> = (0..h)
                .map(|r| self.axis_cos_sin(1, h_start + r as i64))
                .collect();
            let width_table: Vec<(Vec<f32>, Vec<f32>)> = (0..w)
                .map(|c| self.axis_cos_sin(2, w_start + c as i64))
                .collect();

            for (cos_h, sin_h) in &height_table {
                for (cos_w, sin_w) in &width_table {
                    cos_buf.extend_from_slice(&cos_f);
                    cos_buf.extend_from_slice(cos_h);
                    cos_buf.extend_from_slice(cos_w);

                    sin_buf.extend_from_slice(&sin_f);
                    sin_buf.extend_from_slice(sin_h);
                    sin_buf.extend_from_slice(sin_w);
                }
            }

            cursor = block_end;
            position += h.max(w) as i64;
        }

        if cursor != total_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21EmbedRope: target image did not terminate at total_len={total_len} (cursor={cursor})"
                ),
            ));
        }

        let half_dim_i64 = self.half_dim as i64;
        let joint_cos = MxArray::from_float32(&cos_buf, &[total_len as i64, half_dim_i64])?;
        let joint_sin = MxArray::from_float32(&sin_buf, &[total_len as i64, half_dim_i64])?;

        let (prefix_cos, prefix_sin) = if prefix_len == 0 {
            (
                MxArray::zeros(&[0, half_dim_i64], Some(DType::Float32))?,
                MxArray::zeros(&[0, half_dim_i64], Some(DType::Float32))?,
            )
        } else {
            (
                joint_cos.slice_axis(0, 0, prefix_len as i64)?,
                joint_sin.slice_axis(0, 0, prefix_len as i64)?,
            )
        };
        let target_cos = joint_cos.slice_axis(0, prefix_len as i64, total_len as i64)?;
        let target_sin = joint_sin.slice_axis(0, prefix_len as i64, total_len as i64)?;

        Ok(QwenImage21RopeEmbeddings {
            prefix_cos,
            prefix_sin,
            target_cos,
            target_sin,
            joint_cos,
            joint_sin,
            prefix_len,
            target_len,
        })
    }
}

/// Portable reference implementation of Qwen-Image 2.1 interleaved rotary position embeddings
/// on `[B, H, S, D]` tensors.
///
/// Matches `diffusers` `apply_rotary_emb_qwen` using explicit real/imaginary pairs in `Float32`:
/// - `x_bhsd`: `[B, H, S, D]` (any float dtype; rotated in `Float32` and cast back to `x_bhsd.dtype()`).
/// - `cos`, `sin`: `[S, D / 2]` (`Float32`, broadcast across `B` and `H`).
///
/// For each adjacent pair `(x_even, x_odd) = (x[..., 2k], x[..., 2k + 1])`:
/// ```text
/// out_even = x_even * cos[k] - x_odd * sin[k]
/// out_odd  = x_even * sin[k] + x_odd * cos[k]
/// ```
pub fn apply_qwen_image_21_rope(x_bhsd: &MxArray, cos: &MxArray, sin: &MxArray) -> Result<MxArray> {
    let x_shape = x_bhsd.shape()?;
    if x_shape.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "apply_qwen_image_21_rope: expected 4D [B, H, S, D], got {:?}",
                x_shape.as_ref()
            ),
        ));
    }
    let (b, h, s, d) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
    if d <= 0 || d % 2 != 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("apply_qwen_image_21_rope: expected positive even head_dim D, got {d}"),
        ));
    }
    let half_d = d / 2;

    let cos_shape = cos.shape()?;
    let sin_shape = sin.shape()?;
    if cos_shape.as_ref() != [s, half_d] || sin_shape.as_ref() != [s, half_d] {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "apply_qwen_image_21_rope: expected cos/sin shape [{s}, {half_d}], got cos={:?}, sin={:?}",
                cos_shape.as_ref(),
                sin_shape.as_ref()
            ),
        ));
    }
    if s == 0 {
        return Ok(x_bhsd.clone());
    }

    let orig_dtype = x_bhsd.dtype()?;
    let x_f32_owned;
    let x_f32 = if orig_dtype == DType::Float32 {
        x_bhsd
    } else {
        x_f32_owned = x_bhsd.astype(DType::Float32)?;
        &x_f32_owned
    };

    let cos_f32 = if cos.dtype()? == DType::Float32 {
        cos.reshape(&[1, 1, s, half_d, 1])?
    } else {
        cos.astype(DType::Float32)?.reshape(&[1, 1, s, half_d, 1])?
    };
    let sin_f32 = if sin.dtype()? == DType::Float32 {
        sin.reshape(&[1, 1, s, half_d, 1])?
    } else {
        sin.astype(DType::Float32)?.reshape(&[1, 1, s, half_d, 1])?
    };

    let x_pairs = x_f32.reshape(&[b, h, s, half_d, 2])?;
    let x_even = x_pairs.slice_axis(4, 0, 1)?;
    let x_odd = x_pairs.slice_axis(4, 1, 2)?;

    let out_even = x_even.mul(&cos_f32)?.sub(&x_odd.mul(&sin_f32)?)?;
    let out_odd = x_even.mul(&sin_f32)?.add(&x_odd.mul(&cos_f32)?)?;

    let out = MxArray::concatenate(&out_even, &out_odd, 4)?.reshape(&[b, h, s, d])?;

    if orig_dtype == DType::Float32 {
        Ok(out)
    } else {
        out.astype(orig_dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_position_ids_t2i() {
        // 3 text tokens followed by a 2×4 target image (8 tokens -> 2 VLM slots).
        let img_shapes = [(2usize, 4usize)];
        let img_mask_vlm = [false, false, false, true, true];
        let expanded = expand_vlm_image_mask(&img_mask_vlm);
        assert_eq!(expanded.len(), 3 + 8);

        let pos = compute_position_ids(&img_shapes, &expanded).unwrap();
        let expected = vec![
            // Text tokens 0..3: (p, p, p)
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            // Target image (2x4): frame=3, h in [-1, 0], w in [-2, -1, 0, 1]
            [3, -1, -2],
            [3, -1, -1],
            [3, -1, 0],
            [3, -1, 1],
            [3, 0, -2],
            [3, 0, -1],
            [3, 0, 0],
            [3, 0, 1],
        ];
        assert_eq!(pos, expected);
    }

    #[test]
    fn test_position_ids_1_image_edit_non_square_advance() {
        // Text (2) + Cond img (2x4 = 8 tokens -> 2 slots; max(2,4)=4!) + Text (2) + Target (4x2 = 8 tokens -> 2 slots)
        let img_shapes = [(2usize, 4usize), (4usize, 2usize)];
        let img_mask_vlm = [false, false, true, true, false, false, true, true];
        let expanded = expand_vlm_image_mask(&img_mask_vlm);
        assert_eq!(expanded.len(), 2 + 8 + 2 + 8);

        let pos = compute_position_ids(&img_shapes, &expanded).unwrap();
        // Text 0..2 -> positions 0, 1; position becomes 2.
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]);
        // Cond img 0 (2x4): frame = 2, h in [-1, 0], w in [-2, -1, 0, 1].
        assert_eq!(pos[2], [2, -1, -2]);
        assert_eq!(pos[9], [2, 0, 1]);
        // position advances by max(2, 4) = 4 -> position = 6 (NOT 3!).
        assert_eq!(pos[10], [6, 6, 6]);
        assert_eq!(pos[11], [7, 7, 7]);
        // Target img (4x2): frame = 8, h in [-2, -1, 0, 1], w in [-1, 0].
        assert_eq!(pos[12], [8, -2, -1]);
        assert_eq!(pos[13], [8, -2, 0]);
        assert_eq!(pos[18], [8, 1, -1]);
        assert_eq!(pos[19], [8, 1, 0]);
    }

    #[test]
    fn test_position_ids_2_adjacent_images_split_by_img_shapes() {
        // Two condition images (2x4) and (4x2) sitting directly adjacent with NO text between them!
        // img_mask_vlm has 4 consecutive `true` slots (2 + 2) -> must NOT be merged into one block.
        let img_shapes = [(2usize, 4usize), (4usize, 2usize), (2usize, 2usize)];
        let img_mask_vlm = [
            false, false, // 2 text tokens (pos 0, 1) -> pos = 2
            true, true, // cond img 0: 2x4 (8 tokens), frame = 2 -> pos += max(2,4) = 6
            true, true,  // cond img 1: 4x2 (8 tokens), frame = 6 -> pos += max(4,2) = 10
            false, // 1 text token (pos 10) -> pos = 11
            true,  // target img: 2x2 (4 tokens), frame = 11 -> pos += max(2,2) = 13
        ];
        let expanded = expand_vlm_image_mask(&img_mask_vlm);
        assert_eq!(expanded.len(), 2 + 8 + 8 + 1 + 4);

        let pos = compute_position_ids(&img_shapes, &expanded).unwrap();
        // Text 0..2
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]);
        // Cond img 0 [2..10]: frame = 2
        for p in &pos[2..10] {
            assert_eq!(p[0], 2);
        }
        assert_eq!(pos[2], [2, -1, -2]);
        assert_eq!(pos[9], [2, 0, 1]);
        // Cond img 1 [10..18]: frame = 6 (split cleanly from cond img 0!)
        for p in &pos[10..18] {
            assert_eq!(p[0], 6);
        }
        assert_eq!(pos[10], [6, -2, -1]);
        assert_eq!(pos[17], [6, 1, 0]);
        // Text [18]: pos = 10
        assert_eq!(pos[18], [10, 10, 10]);
        // Target img [19..23]: frame = 11
        assert_eq!(pos[19], [11, -1, -1]);
        assert_eq!(pos[20], [11, -1, 0]);
        assert_eq!(pos[21], [11, 0, -1]);
        assert_eq!(pos[22], [11, 0, 0]);
    }

    #[test]
    fn test_negative_hw_symmetry_even_and_odd() {
        // Even: 64 -> -32..=31; 2 -> -1..=0
        assert_eq!(spatial_axis_start(64), -32);
        assert_eq!(spatial_axis_start(64) + 64 - 1, 31);
        assert_eq!(spatial_axis_start(2), -1);
        assert_eq!(spatial_axis_start(2) + 2 - 1, 0);

        // Odd: 65 -> -33..=31; 3 -> -2..=0; 1 -> -1..=-1
        assert_eq!(spatial_axis_start(65), -33);
        assert_eq!(spatial_axis_start(65) + 65 - 1, 31);
        assert_eq!(spatial_axis_start(3), -2);
        assert_eq!(spatial_axis_start(3) + 3 - 1, 0);
        assert_eq!(spatial_axis_start(1), -1);

        // Verify cos(-k) == cos(+k) and sin(-k) == -sin(+k) on symmetric spatial pairs.
        let rope = QwenImage21EmbedRope::default();
        // Target 4x4 with 0 prefix text tokens: h in [-2, -1, 0, 1], w in [-2, -1, 0, 1].
        let emb = rope.forward(&[(4, 4)], &[true; 4]).unwrap();
        assert_eq!(emb.prefix_len, 0);
        assert_eq!(emb.target_len, 16);
        let cos = emb.target_cos.to_float32_vec().unwrap();
        let sin = emb.target_sin.to_float32_vec().unwrap();

        // Token (r=1, c=1) has (h=-1, w=-1); token (r=3, c=3) has (h=+1, w=+1); both have frame=0.
        let idx_neg = (4 + 1) * 64;
        let idx_pos = (3 * 4 + 3) * 64;
        // Frame axis [0..8]: frame=0 -> cos=1, sin=0
        for k in 0..8 {
            assert!((cos[idx_neg + k] - 1.0).abs() < 1e-7);
            assert!(sin[idx_neg + k].abs() < 1e-7);
        }
        // Height [8..36] & Width [36..64]: cos(-1) == cos(+1), sin(-1) == -sin(+1)
        for k in 8..64 {
            assert!((cos[idx_neg + k] - cos[idx_pos + k]).abs() < 1e-6);
            assert!((sin[idx_neg + k] + sin[idx_pos + k]).abs() < 1e-6);
        }
        // Token (r=2, c=2) has (frame=0, h=0, w=0) -> all cos == 1, all sin == 0.
        let idx_zero = (2 * 4 + 2) * 64;
        for k in 0..64 {
            assert!((cos[idx_zero + k] - 1.0).abs() < 1e-7);
            assert!(sin[idx_zero + k].abs() < 1e-7);
        }
    }

    #[test]
    fn test_rope_tables_match_position_ids_and_prefix_target_slices() {
        let rope = QwenImage21EmbedRope::default();
        let img_shapes = [(2usize, 4usize), (2usize, 2usize)];
        let img_mask_vlm = [false, true, true, false, false, true];
        let expanded = expand_vlm_image_mask(&img_mask_vlm);
        let pos = compute_position_ids(&img_shapes, &expanded).unwrap();

        let emb = rope.forward(&img_shapes, &img_mask_vlm).unwrap();
        assert_eq!(emb.prefix_len, 1 + 8 + 2);
        assert_eq!(emb.target_len, 4);
        assert_eq!(emb.prefix_cos.shape().unwrap().as_ref(), &[11, 64]);
        assert_eq!(emb.prefix_sin.shape().unwrap().as_ref(), &[11, 64]);
        assert_eq!(emb.target_cos.shape().unwrap().as_ref(), &[4, 64]);
        assert_eq!(emb.target_sin.shape().unwrap().as_ref(), &[4, 64]);
        assert_eq!(emb.joint_cos.shape().unwrap().as_ref(), &[15, 64]);
        assert_eq!(emb.joint_sin.shape().unwrap().as_ref(), &[15, 64]);

        let joint_cos = emb.joint_cos.to_float32_vec().unwrap();
        let joint_sin = emb.joint_sin.to_float32_vec().unwrap();
        let prefix_cos = emb.prefix_cos.to_float32_vec().unwrap();
        let target_cos = emb.target_cos.to_float32_vec().unwrap();

        assert_eq!(&joint_cos[..11 * 64], prefix_cos.as_slice());
        assert_eq!(&joint_cos[11 * 64..], target_cos.as_slice());

        // Compare every element against direct angle computation from `pos`.
        let axis_dims = [16usize, 56, 56];
        for (tok, &[pf, ph, pw]) in pos.iter().enumerate() {
            let coords = [pf, ph, pw];
            let mut offset = tok * 64;
            for (axis, &d) in axis_dims.iter().enumerate() {
                for k in 0..(d / 2) {
                    let inv_f = 1.0 / 10_000.0_f64.powf((2 * k) as f64 / d as f64);
                    let angle = (coords[axis] as f64) * inv_f;
                    assert!((joint_cos[offset] - angle.cos() as f32).abs() < 1e-6);
                    assert!((joint_sin[offset] - angle.sin() as f32).abs() < 1e-6);
                    offset += 1;
                }
            }
        }
    }

    #[test]
    fn test_apply_qwen_image_21_rope_norm_and_exact_interleaved_pairs() {
        let rope = QwenImage21EmbedRope::default();
        let emb = rope
            .forward(&[(2, 4)], &[false, false, true, true])
            .unwrap();
        // S = 2 + 8 = 10, B = 2, H = 3, D = 128
        let (b, h, s, d) = (2usize, 3usize, 10usize, 128usize);
        let data: Vec<f32> = (0..b * h * s * d)
            .map(|i| ((i as f32) * 0.137).sin() * 2.0)
            .collect();
        let x = MxArray::from_float32(&data, &[b as i64, h as i64, s as i64, d as i64]).unwrap();

        let y = apply_qwen_image_21_rope(&x, &emb.joint_cos, &emb.joint_sin).unwrap();
        assert_eq!(y.dtype().unwrap(), DType::Float32);
        assert_eq!(
            y.shape().unwrap().as_ref(),
            &[b as i64, h as i64, s as i64, d as i64]
        );
        let y_v = y.to_float32_vec().unwrap();
        let cos_v = emb.joint_cos.to_float32_vec().unwrap();
        let sin_v = emb.joint_sin.to_float32_vec().unwrap();

        for bi in 0..b {
            for hi in 0..h {
                for si in 0..s {
                    let base = ((bi * h + hi) * s + si) * d;
                    let mut norm_x2 = 0.0f64;
                    let mut norm_y2 = 0.0f64;
                    for k in 0..(d / 2) {
                        let xe = data[base + 2 * k];
                        let xo = data[base + 2 * k + 1];
                        let c = cos_v[si * 64 + k];
                        let sn = sin_v[si * 64 + k];
                        let exp_e = xe * c - xo * sn;
                        let exp_o = xe * sn + xo * c;
                        let got_e = y_v[base + 2 * k];
                        let got_o = y_v[base + 2 * k + 1];
                        assert!((got_e - exp_e).abs() < 1e-5);
                        assert!((got_o - exp_o).abs() < 1e-5);
                        norm_x2 += (xe as f64).powi(2) + (xo as f64).powi(2);
                        norm_y2 += (got_e as f64).powi(2) + (got_o as f64).powi(2);
                    }
                    assert!(
                        (norm_x2.sqrt() - norm_y2.sqrt()).abs() < 1e-4,
                        "L2 norm not preserved at (b={bi}, h={hi}, s={si})"
                    );
                }
            }
        }

        // Verify BF16 input rotates in FP32 and returns BF16 cleanly.
        let x_bf16 = x.astype(DType::BFloat16).unwrap();
        let y_bf16 = apply_qwen_image_21_rope(&x_bf16, &emb.joint_cos, &emb.joint_sin).unwrap();
        assert_eq!(y_bf16.dtype().unwrap(), DType::BFloat16);
        let y_bf16_v = y_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let max_diff = y_v
            .iter()
            .zip(y_bf16_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.03, "BF16 RoPE diff too large: {max_diff}");
    }

    #[test]
    fn test_invalid_inputs_rejected() {
        let rope = QwenImage21EmbedRope::default();
        // Empty img_shapes
        assert!(rope.forward(&[], &[false]).is_err());
        // Zero spatial dim
        assert!(rope.forward(&[(0, 4)], &[false]).is_err());
        // Mismatched total image token count (4 slots = 16 tokens != 2*4 = 8)
        assert!(
            rope.forward(&[(2, 4)], &[false, true, true, true, true])
                .is_err()
        );
        // Non-contiguous image block (8 tokens split by a false in the middle)
        assert!(rope.forward(&[(2, 4)], &[true, false, true]).is_err());
        // Trailing text token after target image (target is not at contiguous tail)
        assert!(rope.forward(&[(2, 2)], &[false, true, false]).is_err());
    }
}
