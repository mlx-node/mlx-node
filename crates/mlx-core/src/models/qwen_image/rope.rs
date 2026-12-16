//! 3D Multi-Axis Rotary Position Embeddings (RoPE) for Qwen-Image.
//!
//! Exact match to `diffusers` `QwenEmbedRope` (`theta = 10000.0`,
//! `axes_dims_rope = [16, 56, 56]`, `scale_rope = true`) and
//! `apply_rotary_emb_qwen` using explicit real/imaginary interleaved pairs
//! in `Float32` (no `complex64` dependency).

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

/// Precomputed FP32 cosine/sine tables for image and text streams.
#[derive(Clone)]
pub struct QwenRopeEmbeddings {
    /// Image stream cosines: `[1, total_img_tokens, 1, head_dim / 2]` (`Float32`).
    pub img_cos: MxArray,
    /// Image stream sines: `[1, total_img_tokens, 1, head_dim / 2]` (`Float32`).
    pub img_sin: MxArray,
    /// Text stream cosines: `[1, txt_seq_len, 1, head_dim / 2]` (`Float32`).
    pub txt_cos: MxArray,
    /// Text stream sines: `[1, txt_seq_len, 1, head_dim / 2]` (`Float32`).
    pub txt_sin: MxArray,
    /// Pre-expanded 5D image cosines `[1, total_img_tokens, 1, head_dim / 2, 1]` (`Float32`)
    /// for zero-overhead [`apply_qwen_rope_5d`] inside transformer blocks.
    pub(crate) img_cos_5d: MxArray,
    /// Pre-expanded 5D image sines `[1, total_img_tokens, 1, head_dim / 2, 1]` (`Float32`).
    pub(crate) img_sin_5d: MxArray,
    /// Pre-expanded 5D text cosines `[1, txt_seq_len, 1, head_dim / 2, 1]` (`Float32`).
    pub(crate) txt_cos_5d: MxArray,
    /// Pre-expanded 5D text sines `[1, txt_seq_len, 1, head_dim / 2, 1]` (`Float32`).
    pub(crate) txt_sin_5d: MxArray,
    /// Ordered image grid shapes `(frame, height, width)` used to build `img_cos`/`img_sin`.
    pub(crate) img_shapes: Vec<(usize, usize, usize)>,
    /// RoPE configuration `(theta_bits, axes_dims, scale_rope)` used to build `img_cos`/`img_sin`.
    pub(crate) rope_key: (u64, [i32; 3], bool),
}

/// 3D `(frame, height, width)` RoPE generator matching `diffusers` `QwenEmbedRope`.
#[derive(Debug, Clone)]
pub struct QwenEmbedRope {
    theta: f64,
    axes_dims: [i32; 3],
    scale_rope: bool,
    inv_freqs: [Vec<f64>; 3],
    half_dim: usize,
}

impl QwenEmbedRope {
    /// Create a new 3D RoPE generator.
    ///
    /// Standard Qwen-Image parameters: `theta = 10000.0`, `axes_dims = [16, 56, 56]`,
    /// `scale_rope = true`.
    pub fn new(theta: f64, axes_dims: [i32; 3], scale_rope: bool) -> Self {
        let mut inv_freqs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut half_dim = 0usize;

        for (axis, &d) in axes_dims.iter().enumerate() {
            assert!(
                d > 0 && d % 2 == 0,
                "QwenEmbedRope axis {axis} dim must be positive and even, got {d}"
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
            scale_rope,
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

    /// Whether spatial height/width positions are centered around 0.
    pub fn scale_rope(&self) -> bool {
        self.scale_rope
    }

    /// Total half head dimension (`sum(axes_dims) / 2`, e.g. `64`).
    pub fn half_dim(&self) -> usize {
        self.half_dim
    }

    #[inline]
    fn config_key(&self) -> (u64, [i32; 3], bool) {
        (self.theta.to_bits(), self.axes_dims, self.scale_rope)
    }

    /// Compute `(cos, sin)` vectors for a single scalar position along `axis` (`0=f, 1=h, 2=w`).
    #[inline]
    fn axis_cos_sin(&self, axis: usize, pos: f64) -> (Vec<f32>, Vec<f32>) {
        let freqs = &self.inv_freqs[axis];
        let mut cos_v = Vec::with_capacity(freqs.len());
        let mut sin_v = Vec::with_capacity(freqs.len());
        for &inv_f in freqs {
            let angle = pos * inv_f;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
        (cos_v, sin_v)
    }

    /// Position index range for a spatial axis (`height` or `width`) of size `len`.
    ///
    /// When `scale_rope == true`, matches diffusers:
    /// `cat([neg_freqs[-(len - len // 2):], pos_freqs[:len // 2]])`, i.e.
    /// `-(len - len / 2) .. (len / 2)`.
    #[inline]
    pub fn spatial_axis_start(&self, len: usize) -> i64 {
        if self.scale_rope {
            -((len - len / 2) as i64)
        } else {
            0
        }
    }

    /// Compute FP32 `(cos, sin)` tables for all images in `img_shapes` and `txt_seq_len` text tokens.
    ///
    /// Each entry in `img_shapes` is `(frame_count, height_patches, width_patches)`:
    /// - Single-image generation (2512): `&[(1, h_p, w_p)]`
    /// - Multi-image editing (Edit-2511): `&[(1, h_target, w_target), (1, h_ref, w_ref), ...]`
    ///
    /// Image `idx` gets frame positions `idx .. idx + frame_count` (matching
    /// `diffusers` `QwenEmbedRope._compute_video_freqs(frame, height, width, idx)`).
    /// Text tokens `p in 0..txt_seq_len` receive position `max_vid_index + p` on all
    /// three axes, where `max_vid_index = max(h_p / 2, w_p / 2)` when `scale_rope` is
    /// true (or `max(h_p, w_p)` otherwise).
    pub fn forward(
        &self,
        img_shapes: &[(usize, usize, usize)],
        txt_seq_len: usize,
    ) -> Result<QwenRopeEmbeddings> {
        let total_img_tokens: usize = img_shapes
            .iter()
            .try_fold(0usize, |acc, &(f, h, w)| {
                f.checked_mul(h)
                    .and_then(|fh| fh.checked_mul(w))
                    .and_then(|n| acc.checked_add(n))
            })
            .ok_or_else(|| Error::from_reason("QwenEmbedRope: image token count overflow"))?;

        let mut img_cos_buf = Vec::with_capacity(total_img_tokens * self.half_dim);
        let mut img_sin_buf = Vec::with_capacity(total_img_tokens * self.half_dim);

        for (idx, &(frames, height, width)) in img_shapes.iter().enumerate() {
            let h_start = self.spatial_axis_start(height);
            let w_start = self.spatial_axis_start(width);

            // Precompute per-axis trig rows once per image (O(F + H + W) trig calls instead of O(F*H*W)).
            let frame_table: Vec<(Vec<f32>, Vec<f32>)> = (0..frames)
                .map(|f| self.axis_cos_sin(0, (idx + f) as f64))
                .collect();
            let height_table: Vec<(Vec<f32>, Vec<f32>)> = (0..height)
                .map(|h| self.axis_cos_sin(1, (h_start + h as i64) as f64))
                .collect();
            let width_table: Vec<(Vec<f32>, Vec<f32>)> = (0..width)
                .map(|w| self.axis_cos_sin(2, (w_start + w as i64) as f64))
                .collect();

            for (cos_f, sin_f) in &frame_table {
                for (cos_h, sin_h) in &height_table {
                    for (cos_w, sin_w) in &width_table {
                        img_cos_buf.extend_from_slice(cos_f);
                        img_cos_buf.extend_from_slice(cos_h);
                        img_cos_buf.extend_from_slice(cos_w);

                        img_sin_buf.extend_from_slice(sin_f);
                        img_sin_buf.extend_from_slice(sin_h);
                        img_sin_buf.extend_from_slice(sin_w);
                    }
                }
            }
        }

        let (txt_cos, txt_sin, txt_cos_5d, txt_sin_5d) =
            self.compute_txt_tables(img_shapes, txt_seq_len)?;

        let half_dim_i64 = self.half_dim as i64;
        let img_shape = [1, total_img_tokens as i64, 1, half_dim_i64];

        let img_cos = MxArray::from_float32(&img_cos_buf, &img_shape)?;
        let img_sin = MxArray::from_float32(&img_sin_buf, &img_shape)?;

        let img_cos_5d = img_cos.expand_dims(4)?;
        let img_sin_5d = img_sin.expand_dims(4)?;

        Ok(QwenRopeEmbeddings {
            img_cos,
            img_sin,
            txt_cos,
            txt_sin,
            img_cos_5d,
            img_sin_5d,
            txt_cos_5d,
            txt_sin_5d,
            img_shapes: img_shapes.to_vec(),
            rope_key: self.config_key(),
        })
    }

    /// Compute text-only FP32 `(txt_cos, txt_sin, txt_cos_5d, txt_sin_5d)` tables
    /// starting at `max_vid_index` derived from `img_shapes`.
    fn compute_txt_tables(
        &self,
        img_shapes: &[(usize, usize, usize)],
        txt_seq_len: usize,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        // First unused positive index for text tokens across all images.
        let max_vid_index: usize = img_shapes
            .iter()
            .map(|&(_, h, w)| {
                if self.scale_rope {
                    (h / 2).max(w / 2)
                } else {
                    h.max(w)
                }
            })
            .max()
            .unwrap_or(0);

        let mut txt_cos_buf = Vec::with_capacity(txt_seq_len * self.half_dim);
        let mut txt_sin_buf = Vec::with_capacity(txt_seq_len * self.half_dim);

        for p in 0..txt_seq_len {
            let pos = (max_vid_index + p) as f64;
            for freqs in &self.inv_freqs {
                for &inv_f in freqs {
                    let angle = pos * inv_f;
                    txt_cos_buf.push(angle.cos() as f32);
                    txt_sin_buf.push(angle.sin() as f32);
                }
            }
        }

        let txt_shape = [1, txt_seq_len as i64, 1, self.half_dim as i64];
        let txt_cos = MxArray::from_float32(&txt_cos_buf, &txt_shape)?;
        let txt_sin = MxArray::from_float32(&txt_sin_buf, &txt_shape)?;
        let txt_cos_5d = txt_cos.expand_dims(4)?;
        let txt_sin_5d = txt_sin.expand_dims(4)?;
        Ok((txt_cos, txt_sin, txt_cos_5d, txt_sin_5d))
    }

    /// Reuse the precomputed image RoPE tables (`img_cos`, `img_sin`, `img_cos_5d`,
    /// `img_sin_5d`) from `shared` while computing fresh text RoPE tables for
    /// `txt_seq_len` (e.g. CFG negative prompts with identical `img_shapes`).
    pub fn compute_with_shared_img_rope(
        &self,
        shared: &QwenRopeEmbeddings,
        img_shapes: &[(usize, usize, usize)],
        txt_seq_len: usize,
    ) -> Result<QwenRopeEmbeddings> {
        if shared.rope_key != self.config_key() {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenEmbedRope::compute_with_shared_img_rope: shared RoPE config (theta={}, axes_dims={:?}, scale_rope={}) does not match receiver (theta={}, axes_dims={:?}, scale_rope={})",
                    f64::from_bits(shared.rope_key.0),
                    shared.rope_key.1,
                    shared.rope_key.2,
                    self.theta,
                    self.axes_dims,
                    self.scale_rope,
                ),
            ));
        }
        if shared.img_shapes.as_slice() != img_shapes {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenEmbedRope::compute_with_shared_img_rope: shared img_shapes {:?} does not match requested {:?}",
                    shared.img_shapes, img_shapes
                ),
            ));
        }
        let total_img_tokens: usize = img_shapes
            .iter()
            .try_fold(0usize, |acc, &(f, h, w)| {
                f.checked_mul(h)
                    .and_then(|fh| fh.checked_mul(w))
                    .and_then(|n| acc.checked_add(n))
            })
            .ok_or_else(|| Error::from_reason("QwenEmbedRope: image token count overflow"))?;
        let expected_img_shape = [1, total_img_tokens as i64, 1, self.half_dim as i64];
        let shared_shape = shared.img_cos.shape()?;
        if shared_shape.as_ref() != expected_img_shape {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenEmbedRope::compute_with_shared_img_rope: shared img_cos shape {:?} does not match expected {:?}",
                    shared_shape.as_ref(),
                    expected_img_shape
                ),
            ));
        }

        let (txt_cos, txt_sin, txt_cos_5d, txt_sin_5d) =
            self.compute_txt_tables(img_shapes, txt_seq_len)?;

        Ok(QwenRopeEmbeddings {
            img_cos: shared.img_cos.clone(),
            img_sin: shared.img_sin.clone(),
            txt_cos,
            txt_sin,
            img_cos_5d: shared.img_cos_5d.clone(),
            img_sin_5d: shared.img_sin_5d.clone(),
            txt_cos_5d,
            txt_sin_5d,
            img_shapes: shared.img_shapes.clone(),
            rope_key: shared.rope_key,
        })
    }
}

/// Internal fast path for Qwen-Image interleaved RoPE with known 4D shape `[b, s, h, d]`
/// and pre-expanded FP32 5D `[1, S, 1, D/2, 1]` `cos_5d` / `sin_5d` tables.
///
/// Slicing axis 4 directly into `[B, S, H, D/2, 1]` halves and concatenating along axis 4
/// eliminates `split` + 2× `squeeze` + `stack` (4 fewer ops × 240 calls = 960 ops/pass)
/// and avoids redundant shape/ndim/dtype FFI roundtrips.
#[inline]
pub(crate) fn apply_qwen_rope_5d(
    x: &MxArray,
    cos_5d: &MxArray,
    sin_5d: &MxArray,
    b: i64,
    s: i64,
    h: i64,
    d: i64,
) -> Result<MxArray> {
    let orig_dtype = x.dtype()?;
    let half_d = d / 2;

    let x_f32_owned;
    let x_f32 = if orig_dtype == DType::Float32 {
        x
    } else {
        x_f32_owned = x.astype(DType::Float32)?;
        &x_f32_owned
    };

    let x_pairs = x_f32.reshape(&[b, s, h, half_d, 2])?;
    let x_real = x_pairs.slice_axis(4, 0, 1)?;
    let x_imag = x_pairs.slice_axis(4, 1, 2)?;

    let out_real = x_real.mul(cos_5d)?.sub(&x_imag.mul(sin_5d)?)?;
    let out_imag = x_real.mul(sin_5d)?.add(&x_imag.mul(cos_5d)?)?;

    let out = MxArray::concatenate(&out_real, &out_imag, 4)?.reshape(&[b, s, h, d])?;

    if orig_dtype == DType::Float32 {
        Ok(out)
    } else {
        out.astype(orig_dtype)
    }
}

/// Apply Qwen-Image interleaved rotary position embeddings to `x`.
///
/// Matches `diffusers` `apply_rotary_emb_qwen` without using `complex64`:
/// - `x`: `[B, S, H, D]` (any float dtype; rotated in `Float32` and cast back)
/// - `cos`, `sin`: `[1, S, 1, D/2]` or `[1, S, 1, D/2, 1]` (`Float32`, broadcast across `B` and `H`)
///
/// Adjacent pairs `(x[..., 2k], x[..., 2k+1])` are treated as `(real, imag)` and
/// rotated by `(cos[k], sin[k])`:
/// ```text
/// out_real = x_real * cos - x_imag * sin
/// out_imag = x_real * sin + x_imag * cos
/// ```
pub fn apply_qwen_rope(x: &MxArray, cos: &MxArray, sin: &MxArray) -> Result<MxArray> {
    let shape = x.shape()?;
    if shape.len() != 4 {
        return Err(Error::from_reason(format!(
            "apply_qwen_rope expects 4D input [B, S, H, D], got shape {:?}",
            shape.as_ref()
        )));
    }
    let (b, s, h, d) = (shape[0], shape[1], shape[2], shape[3]);
    if d <= 0 || d % 2 != 0 {
        return Err(Error::from_reason(format!(
            "apply_qwen_rope expects positive even head_dim D, got {d}"
        )));
    }

    let cos_f32_owned;
    let cos_f32 = if cos.dtype()? == DType::Float32 {
        cos
    } else {
        cos_f32_owned = cos.astype(DType::Float32)?;
        &cos_f32_owned
    };
    let sin_f32_owned;
    let sin_f32 = if sin.dtype()? == DType::Float32 {
        sin
    } else {
        sin_f32_owned = sin.astype(DType::Float32)?;
        &sin_f32_owned
    };

    let cos_5d_owned;
    let cos_5d = if cos_f32.ndim()? == 4 {
        cos_5d_owned = cos_f32.expand_dims(4)?;
        &cos_5d_owned
    } else {
        cos_f32
    };
    let sin_5d_owned;
    let sin_5d = if sin_f32.ndim()? == 4 {
        sin_5d_owned = sin_f32.expand_dims(4)?;
        &sin_5d_owned
    } else {
        sin_f32
    };

    apply_qwen_rope_5d(x, cos_5d, sin_5d, b, s, h, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_preserves_vector_norm() {
        let rope = QwenEmbedRope::new(10000.0, [16, 56, 56], true);
        let emb = rope.forward(&[(1, 4, 4)], 6).unwrap();

        assert_eq!(emb.img_cos.shape().unwrap().as_ref(), &[1, 16, 1, 64]);
        assert_eq!(emb.img_sin.shape().unwrap().as_ref(), &[1, 16, 1, 64]);
        assert_eq!(emb.txt_cos.shape().unwrap().as_ref(), &[1, 6, 1, 64]);
        assert_eq!(emb.txt_sin.shape().unwrap().as_ref(), &[1, 6, 1, 64]);
        assert_eq!(emb.img_cos_5d.shape().unwrap().as_ref(), &[1, 16, 1, 64, 1]);
        assert_eq!(emb.txt_cos_5d.shape().unwrap().as_ref(), &[1, 6, 1, 64, 1]);

        // Deterministic input [B=1, S=16, H=2, D=128].
        let n = 16 * 2 * 128;
        let data: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.137).sin()) * 2.0).collect();
        let x = MxArray::from_float32(&data, &[1, 16, 2, 128]).unwrap();
        let y = apply_qwen_rope(&x, &emb.img_cos, &emb.img_sin).unwrap();
        let y_data = y.to_float32_vec().unwrap();

        // Check per-head vector L2 norm preservation.
        for tok in 0..16 {
            for head in 0..2 {
                let offset = (tok * 2 + head) * 128;
                let norm_x: f32 = data[offset..offset + 128]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt();
                let norm_y: f32 = y_data[offset..offset + 128]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    (norm_x - norm_y).abs() < 1e-5,
                    "norm not preserved at tok={tok} head={head}: {norm_x} vs {norm_y}"
                );
            }
        }

        // Fast 5D path must match public 4D path bit-for-bit.
        let y_fast = apply_qwen_rope_5d(&x, &emb.img_cos_5d, &emb.img_sin_5d, 1, 16, 2, 128)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(y_data, y_fast);
    }

    #[test]
    fn test_rope_zero_position_is_identity() {
        let rope = QwenEmbedRope::new(10000.0, [16, 56, 56], true);
        // For (1, 2, 2) with scale_rope=true:
        //   f = [0], h = [-1, 0], w = [-1, 0]
        // Token index 3 is (f=0, h=0, w=0), where every angle is 0 -> cos=1, sin=0.
        let emb = rope.forward(&[(1, 2, 2)], 1).unwrap();
        let cos = emb.img_cos.to_float32_vec().unwrap();
        let sin = emb.img_sin.to_float32_vec().unwrap();

        let tok3_offset = 3 * 64;
        for k in 0..64 {
            assert!((cos[tok3_offset + k] - 1.0).abs() < 1e-7);
            assert!(sin[tok3_offset + k].abs() < 1e-7);
        }

        // Apply RoPE to a [1, 4, 1, 128] tensor and check token 3 is unchanged.
        let data: Vec<f32> = (0..4 * 128).map(|i| (i as f32) * 0.01 - 1.5).collect();
        let x = MxArray::from_float32(&data, &[1, 4, 1, 128]).unwrap();
        let y = apply_qwen_rope(&x, &emb.img_cos, &emb.img_sin).unwrap();
        let y_data = y.to_float32_vec().unwrap();

        let off = 3 * 128;
        for d in 0..128 {
            assert!(
                (data[off + d] - y_data[off + d]).abs() < 1e-6,
                "zero-position token should be identity at dim {d}: {} vs {}",
                data[off + d],
                y_data[off + d]
            );
        }
    }

    #[test]
    fn test_centered_hw_indices_even_odd_and_multi_image_frames() {
        let rope = QwenEmbedRope::new(10000.0, [16, 56, 56], true);

        // Even 64 -> -32..=31
        assert_eq!(rope.spatial_axis_start(64), -32);
        assert_eq!(rope.spatial_axis_start(64) + 64 - 1, 31);

        // Odd 65 -> -33..=31
        assert_eq!(rope.spatial_axis_start(65), -33);
        assert_eq!(rope.spatial_axis_start(65) + 65 - 1, 31);

        // Multi-image: target (1, 2, 2) gets frame=0, reference (1, 2, 2) gets frame=1.
        let emb = rope.forward(&[(1, 2, 2), (1, 2, 2)], 2).unwrap();
        assert_eq!(emb.img_cos.shape().unwrap().as_ref(), &[1, 8, 1, 64]);

        let cos = emb.img_cos.to_float32_vec().unwrap();
        let sin = emb.img_sin.to_float32_vec().unwrap();

        // Image 0, token 0: frame_pos = 0 -> first 8 cos == 1.0, sin == 0.0.
        for k in 0..8 {
            assert!((cos[k] - 1.0).abs() < 1e-7);
            assert!(sin[k].abs() < 1e-7);
        }

        // Image 1, token 0 (global token 4): frame_pos = 1 -> cos(1 * inv_freq[0]) = cos(1.0).
        let img1_off = 4 * 64;
        assert!((cos[img1_off] - 1.0_f64.cos() as f32).abs() < 1e-6);
        assert!((sin[img1_off] - 1.0_f64.sin() as f32).abs() < 1e-6);

        // Text token 0 gets pos = max(2/2, 2/2) = 1 on all 3 axes.
        let txt_cos = emb.txt_cos.to_float32_vec().unwrap();
        let txt_sin = emb.txt_sin.to_float32_vec().unwrap();
        // Axis 0 k=0 (offset 0), axis 1 k=0 (offset 8), axis 2 k=0 (offset 36) all have inv_freq = 1.0.
        for &axis_off in &[0usize, 8, 36] {
            assert!((txt_cos[axis_off] - 1.0_f64.cos() as f32).abs() < 1e-6);
            assert!((txt_sin[axis_off] - 1.0_f64.sin() as f32).abs() < 1e-6);
            // Text token 1 has pos = 2.
            assert!((txt_cos[64 + axis_off] - 2.0_f64.cos() as f32).abs() < 1e-6);
            assert!((txt_sin[64 + axis_off] - 2.0_f64.sin() as f32).abs() < 1e-6);
        }
    }

    #[test]
    fn test_compute_with_shared_img_rope_matches_forward() {
        let rope = QwenEmbedRope::new(10000.0, [16, 56, 56], true);
        let shapes = [(1, 4, 6), (1, 2, 4)];
        let pos_emb = rope.forward(&shapes, 12).unwrap();
        let neg_shared = rope
            .compute_with_shared_img_rope(&pos_emb, &shapes, 3)
            .unwrap();
        let neg_full = rope.forward(&shapes, 3).unwrap();

        assert_eq!(
            neg_shared.img_cos.to_float32_vec().unwrap(),
            neg_full.img_cos.to_float32_vec().unwrap()
        );
        assert_eq!(
            neg_shared.img_sin.to_float32_vec().unwrap(),
            neg_full.img_sin.to_float32_vec().unwrap()
        );
        assert_eq!(
            neg_shared.txt_cos.to_float32_vec().unwrap(),
            neg_full.txt_cos.to_float32_vec().unwrap()
        );
        assert_eq!(
            neg_shared.txt_sin.to_float32_vec().unwrap(),
            neg_full.txt_sin.to_float32_vec().unwrap()
        );
        assert_eq!(
            neg_shared.txt_cos_5d.shape().unwrap().as_ref(),
            &[1, 3, 1, 64, 1]
        );
        assert_eq!(
            neg_shared.txt_sin_5d.shape().unwrap().as_ref(),
            &[1, 3, 1, 64, 1]
        );

        // Mismatched image token count must be rejected.
        assert!(
            rope.compute_with_shared_img_rope(&pos_emb, &[(1, 2, 2)], 3)
                .is_err()
        );
        // Equal token count (4*6 + 2*4 = 32) with different grid geometry or order must be rejected.
        let single_grid = rope.forward(&[(1, 4, 6)], 4).unwrap();
        assert!(
            rope.compute_with_shared_img_rope(&single_grid, &[(1, 2, 12)], 4)
                .is_err()
        );
        assert!(
            rope.compute_with_shared_img_rope(&pos_emb, &[(1, 2, 4), (1, 4, 6)], 3)
                .is_err()
        );
        // Mismatched RoPE config (`theta`, `axes_dims`, or `scale_rope`) must be rejected.
        let other_theta = QwenEmbedRope::new(5000.0, [16, 56, 56], true);
        assert!(
            other_theta
                .compute_with_shared_img_rope(&pos_emb, &shapes, 3)
                .is_err()
        );
        let unscaled = QwenEmbedRope::new(10000.0, [16, 56, 56], false);
        assert!(
            unscaled
                .compute_with_shared_img_rope(&pos_emb, &shapes, 3)
                .is_err()
        );
        let other_axes = QwenEmbedRope::new(10000.0, [32, 48, 48], true);
        assert!(
            other_axes
                .compute_with_shared_img_rope(&pos_emb, &shapes, 3)
                .is_err()
        );
    }
}
