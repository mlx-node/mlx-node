use std::collections::VecDeque;
use std::io::Cursor;

use image::metadata::Orientation;
use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage, Rgba, RgbaImage,
};
use napi::bindgen_prelude::{Error, Result};

use crate::array::attention::scaled_dot_product_attention;
use crate::array::{DType, MxArray};
use crate::nn::{Activations, LayerNorm, Linear};
use crate::tools::inkling::{CONTENT_IMAGE_ID, IMAGE_PAD_ID};
use crate::vision::validate::{MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, image_processing_error};

use super::config::Inkling2VisionConfig;

/// Maximum merged vision tokens per image (matches llama.cpp `mtmd-image.cpp` cap of 4096).
pub const MAX_VISION_TOKENS: usize = 4096;

#[cfg(feature = "test-hooks")]
thread_local! {
    static VISION_ENCODE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "test-hooks")]
pub fn reset_vision_encode_calls() {
    VISION_ENCODE_CALLS.with(|c| c.set(0));
}

#[cfg(feature = "test-hooks")]
pub fn vision_encode_calls() -> usize {
    VISION_ENCODE_CALLS.with(std::cell::Cell::get)
}

#[inline]
fn oriented_dimensions(w: usize, h: usize, orientation: Orientation) -> (usize, usize) {
    match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (h, w),
        Orientation::NoTransforms
        | Orientation::Rotate180
        | Orientation::FlipHorizontal
        | Orientation::FlipVertical => (w, h),
    }
}

/// Header-only grid probe: validates payload size, image format, pixel count, and
/// decoder allocation limits, reads dimensions + EXIF orientation without decoding
/// any pixels, and returns `(grid_rows, grid_cols)` identical to [`preprocess_image_bytes`].
pub fn probe_image_grid_bytes(
    bytes: &[u8],
    config: &Inkling2VisionConfig,
) -> Result<(usize, usize)> {
    let alignment = config.alignment();
    if alignment == 0 {
        return Err(Error::from_reason(
            "Inkling2 vision: alignment (patch_size * spatial_merge_size) must be > 0",
        ));
    }
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(image_processing_error(format!(
            "Inkling2 vision: image payload length {} out of range 1..={MAX_IMAGE_BYTES}",
            bytes.len()
        )));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| {
            image_processing_error(format!("Inkling2 vision: failed to read image: {e}"))
        })?;
    match reader.format() {
        Some(ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::Gif | ImageFormat::WebP) => {}
        other => {
            return Err(image_processing_error(format!(
                "Inkling2 vision: unsupported image format {other:?}"
            )));
        }
    }
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(16).max(128 * 1024 * 1024));
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(|e| {
        image_processing_error(format!("Inkling2 vision: failed to decode image: {e}"))
    })?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(image_processing_error(format!(
            "Inkling2 vision: image dimensions {w}x{h} exceed {MAX_IMAGE_PIXELS} pixel limit"
        )));
    }
    limits.reserve(decoder.total_bytes()).map_err(|e| {
        image_processing_error(format!(
            "Inkling2 vision: decoded image exceeds allocation limit: {e}"
        ))
    })?;
    decoder.set_limits(limits).map_err(|e| {
        image_processing_error(format!(
            "Inkling2 vision: failed to apply decoder allocation limits: {e}"
        ))
    })?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let (orig_w, orig_h) = oriented_dimensions(w as usize, h as usize, orientation);
    let (target_w, target_h) = fit_vision_dimensions(orig_w, orig_h, alignment, MAX_VISION_TOKENS);
    let grid_rows = target_h.div_ceil(alignment);
    let grid_cols = target_w.div_ceil(alignment);
    let total_tokens = grid_rows.saturating_mul(grid_cols);
    if total_tokens > MAX_VISION_TOKENS {
        return Err(Error::from_reason(format!(
            "Inkling2 vision: padded token grid {grid_rows}x{grid_cols} ({total_tokens}) exceeds limit {MAX_VISION_TOKENS}"
        )));
    }
    Ok((grid_rows, grid_cols))
}

/// Preprocessed image tensor ready for [`Inkling2VisionEncoder::encode`].
pub struct PreprocessedImage {
    /// Normalized pixel values `[H_pad, W_pad, 3]` in FP32.
    pub pixels: MxArray,
    /// Number of merged token rows (`H_pad / (patch_size * spatial_merge_size)`).
    pub grid_rows: usize,
    /// Number of merged token cols (`W_pad / (patch_size * spatial_merge_size)`).
    pub grid_cols: usize,
}

impl PreprocessedImage {
    pub fn num_tokens(&self) -> usize {
        self.grid_rows * self.grid_cols
    }
}

/// Preprocess raw image bytes (PNG/JPEG/WebP/etc.) according to Inkling2's PE-Lang spec:
/// 1. Apply EXIF orientation transpose before dimension/grid calculations.
/// 2. Optionally downscale only if aligned area exceeds `MAX_VISION_TOKENS` (`4096` merged cells)
///    using bilinear resampling (`FilterType::Triangle`; premultiplied RGBA for transparent images).
/// 3. Composite alpha channel (if any) onto an 8×8 checkerboard (`204` / `153`) at final size.
/// 4. Pad bottom & right to multiples of `alignment = patch_size * spatial_merge_size` (`40`)
///    using pixel value **`-1.0`**.
/// 5. Normalize per channel: `(v / 255.0 - mean[c]) / std[c]` (for `mean=0.5, std=0.5`,
///    equals `2.0 * (v / 255.0) - 1.0`, mapping padding `-1` to `-257/255`).
pub fn preprocess_image_bytes(
    bytes: &[u8],
    config: &Inkling2VisionConfig,
) -> Result<PreprocessedImage> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(image_processing_error(format!(
            "Inkling2 vision: image payload length {} out of range 1..={MAX_IMAGE_BYTES}",
            bytes.len()
        )));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| {
            image_processing_error(format!("Inkling2 vision: failed to read image: {e}"))
        })?;
    match reader.format() {
        Some(ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::Gif | ImageFormat::WebP) => {}
        other => {
            return Err(image_processing_error(format!(
                "Inkling2 vision: unsupported image format {other:?}"
            )));
        }
    }
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(16).max(128 * 1024 * 1024));
    reader.limits(limits.clone());
    let mut decoder = reader.into_decoder().map_err(|e| {
        image_processing_error(format!("Inkling2 vision: failed to decode image: {e}"))
    })?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(image_processing_error(format!(
            "Inkling2 vision: image dimensions {w}x{h} exceed {MAX_IMAGE_PIXELS} pixel limit"
        )));
    }
    // Enforce the same output-buffer reservation and remaining decoder allocation
    // budget that `ImageReader::decode` applies before `DynamicImage::from_decoder`.
    limits.reserve(decoder.total_bytes()).map_err(|e| {
        image_processing_error(format!(
            "Inkling2 vision: decoded image exceeds allocation limit: {e}"
        ))
    })?;
    decoder.set_limits(limits).map_err(|e| {
        image_processing_error(format!(
            "Inkling2 vision: failed to apply decoder allocation limits: {e}"
        ))
    })?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| {
        image_processing_error(format!("Inkling2 vision: failed to decode image: {e}"))
    })?;
    img.apply_orientation(orientation);
    preprocess_dynamic_image(&img, config)
}

#[inline]
fn triangle_kernel(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0 { 1.0 - ax } else { 0.0 }
}

/// Compute 1-D Triangle (bilinear) filter support `[left, right)`, pixel-center coordinate,
/// and reciprocal weight sum `inv_sum` matching `image::imageops::FilterType::Triangle`.
#[inline]
fn triangle_axis_span(out_idx: u32, src_len: u32, ratio: f32, sratio: f32) -> (u32, u32, f32, f32) {
    let input_c = (out_idx as f32 + 0.5) * ratio;
    let left = ((input_c - sratio).floor() as i64).clamp(0, i64::from(src_len) - 1) as u32;
    let right =
        ((input_c + sratio).ceil() as i64).clamp(i64::from(left) + 1, i64::from(src_len)) as u32;
    let center = input_c - 0.5;
    let mut sum = 0.0f32;
    for k in left..right {
        sum += triangle_kernel((k as f32 - center) / sratio);
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    (left, right, center, inv_sum)
}

#[inline]
fn triangle_axis_span_counted(
    out_idx: u32,
    src_len: u32,
    ratio: f32,
    sratio: f32,
    evals: Option<&mut u64>,
) -> (u32, u32, f32, f32) {
    let span = triangle_axis_span(out_idx, src_len, ratio, sratio);
    if let Some(count) = evals {
        *count += u64::from(span.1 - span.0);
    }
    span
}

#[inline]
pub fn unpremultiply_rgba_pixel(px: [f32; 4]) -> Rgba<u8> {
    let a_f = px[3].clamp(0.0, 1.0);
    let a_u8 = (a_f * 255.0).round().clamp(0.0, 255.0) as u8;
    if a_f <= 0.0 || a_u8 == 0 {
        Rgba([0, 0, 0, 0])
    } else {
        let r = ((px[0] / a_f) * 255.0).round().clamp(0.0, 255.0) as u8;
        let g = ((px[1] / a_f) * 255.0).round().clamp(0.0, 255.0) as u8;
        let b = ((px[2] / a_f) * 255.0).round().clamp(0.0, 255.0) as u8;
        Rgba([r, g, b, a_u8])
    }
}

/// Bilinear resize of an RGBA image in premultiplied-alpha space (matching PIL's
/// `Image.resize(..., Image.Resampling.BILINEAR)` so hidden RGB values under `alpha == 0`
/// cannot bleed into opaque borders).
///
/// Streams row-by-row directly from `&RgbaImage` (on-the-fly `u8 -> f32` premultiply) so we
/// never allocate a full-source `Rgba32FImage` (`16 B/src-pixel`); working memory is bounded
/// to at most a few `target_w`-wide `f32x4` rows.
pub fn resize_rgba_premultiplied_bilinear(
    rgba: &RgbaImage,
    target_w: u32,
    target_h: u32,
) -> RgbaImage {
    resize_rgba_premultiplied_bilinear_inner(rgba, target_w, target_h, None)
}

pub fn resize_rgba_premultiplied_bilinear_inner(
    rgba: &RgbaImage,
    target_w: u32,
    target_h: u32,
    mut v_weight_evals: Option<&mut u64>,
) -> RgbaImage {
    let (w, h) = rgba.dimensions();
    let mut out = RgbaImage::new(target_w, target_h);
    if w == 0 || h == 0 || target_w == 0 || target_h == 0 {
        return out;
    }

    let h_ratio = w as f32 / target_w as f32;
    let h_sratio = h_ratio.max(1.0);
    // Precompute horizontal filter taps when the flat weight table stays <= ~2 MiB;
    // fall back to on-the-fly tap evaluation for extreme ultra-wide strips.
    let precompute_h = u64::from(w) + u64::from(target_w) <= 262_144;
    let mut h_spans: Vec<(u32, usize, usize)> = Vec::new();
    let mut h_weights: Vec<f32> = Vec::new();
    if precompute_h {
        h_spans.reserve(target_w as usize);
        for outx in 0..target_w {
            let (left, right, center, inv_sum) = triangle_axis_span(outx, w, h_ratio, h_sratio);
            let start = h_weights.len();
            for x in left..right {
                h_weights.push(triangle_kernel((x as f32 - center) / h_sratio) * inv_sum);
            }
            h_spans.push((left, start, h_weights.len() - start));
        }
    }

    let resample_row_horizontal = |y: u32, dst_row: &mut [[f32; 4]]| {
        if precompute_h {
            for (outx, &(left, start, len)) in h_spans.iter().enumerate() {
                let mut acc = [0.0f32; 4];
                for (off, &wt) in h_weights[start..start + len].iter().enumerate() {
                    if wt == 0.0 {
                        continue;
                    }
                    let p = rgba.get_pixel(left + off as u32, y).0;
                    let a = f32::from(p[3]) / 255.0;
                    acc[0] += ((f32::from(p[0]) / 255.0) * a) * wt;
                    acc[1] += ((f32::from(p[1]) / 255.0) * a) * wt;
                    acc[2] += ((f32::from(p[2]) / 255.0) * a) * wt;
                    acc[3] += a * wt;
                }
                dst_row[outx] = acc;
            }
        } else {
            for outx in 0..target_w {
                let (left, right, center, inv_sum) = triangle_axis_span(outx, w, h_ratio, h_sratio);
                let mut acc = [0.0f32; 4];
                for x in left..right {
                    let wt = triangle_kernel((x as f32 - center) / h_sratio) * inv_sum;
                    if wt == 0.0 {
                        continue;
                    }
                    let p = rgba.get_pixel(x, y).0;
                    let a = f32::from(p[3]) / 255.0;
                    acc[0] += ((f32::from(p[0]) / 255.0) * a) * wt;
                    acc[1] += ((f32::from(p[1]) / 255.0) * a) * wt;
                    acc[2] += ((f32::from(p[2]) / 255.0) * a) * wt;
                    acc[3] += a * wt;
                }
                dst_row[outx as usize] = acc;
            }
        }
    };

    let v_ratio = h as f32 / target_h as f32;
    let v_sratio = v_ratio.max(1.0);
    let row_len = target_w as usize;

    if h >= target_h {
        // Downscale / 1:1 push-accumulate: with Triangle support == v_ratio, each source row
        // contributes to at most 2-3 active output rows regardless of vertical scale factor.
        // Cache `pending_span` so each output row's vertical weight sum is computed ONCE
        // rather than re-scanned on every intervening source row (`O(h + target_h)` total).
        struct ActiveOutRow {
            outy: u32,
            v_right: u32,
            center_y: f32,
            inv_sum_y: f32,
            accum: Vec<[f32; 4]>,
        }

        let mut next_outy = 0u32;
        let mut pending_span = Some(triangle_axis_span_counted(
            0,
            h,
            v_ratio,
            v_sratio,
            v_weight_evals.as_deref_mut(),
        ));
        let mut active: VecDeque<ActiveOutRow> = VecDeque::with_capacity(4);
        let mut free_bufs: Vec<Vec<[f32; 4]>> = Vec::with_capacity(4);
        let mut h_row = vec![[0.0f32; 4]; row_len];

        for y in 0..h {
            while let Some((v_left, v_right, center_y, inv_sum_y)) = pending_span {
                if v_left > y {
                    break;
                }
                let mut accum = free_bufs
                    .pop()
                    .unwrap_or_else(|| vec![[0.0f32; 4]; row_len]);
                accum.fill([0.0; 4]);
                active.push_back(ActiveOutRow {
                    outy: next_outy,
                    v_right,
                    center_y,
                    inv_sum_y,
                    accum,
                });
                next_outy += 1;
                pending_span = if next_outy < target_h {
                    Some(triangle_axis_span_counted(
                        next_outy,
                        h,
                        v_ratio,
                        v_sratio,
                        v_weight_evals.as_deref_mut(),
                    ))
                } else {
                    None
                };
            }

            if !active.is_empty() {
                resample_row_horizontal(y, &mut h_row);
                if let Some(count) = v_weight_evals.as_deref_mut() {
                    *count += active.len() as u64;
                }
                for row in &mut active {
                    let vy = triangle_kernel((y as f32 - row.center_y) / v_sratio) * row.inv_sum_y;
                    if vy != 0.0 {
                        for (acc, &hp) in row.accum.iter_mut().zip(&h_row) {
                            acc[0] += hp[0] * vy;
                            acc[1] += hp[1] * vy;
                            acc[2] += hp[2] * vy;
                            acc[3] += hp[3] * vy;
                        }
                    }
                }
            }

            while let Some(row) = active.pop_front() {
                if y + 1 < row.v_right {
                    active.push_front(row);
                    break;
                }
                for (outx, &px) in row.accum.iter().enumerate() {
                    out.put_pixel(outx as u32, row.outy, unpremultiply_rgba_pixel(px));
                }
                free_bufs.push(row.accum);
            }
        }
    } else {
        // Vertical upscale pull-window: with v_sratio == 1.0, each output row samples at most
        // 3 consecutive source rows (`O(target_h)` total vertical weight evaluations).
        let mut cached_start_y = 0u32;
        let mut cached_rows: VecDeque<Vec<[f32; 4]>> = VecDeque::with_capacity(4);
        let mut free_bufs: Vec<Vec<[f32; 4]>> = Vec::with_capacity(4);
        let mut out_row = vec![[0.0f32; 4]; row_len];

        for outy in 0..target_h {
            let (v_left, v_right, center_y, inv_sum_y) = triangle_axis_span_counted(
                outy,
                h,
                v_ratio,
                v_sratio,
                v_weight_evals.as_deref_mut(),
            );
            while cached_start_y < v_left {
                if let Some(buf) = cached_rows.pop_front() {
                    free_bufs.push(buf);
                }
                cached_start_y += 1;
            }
            if cached_rows.is_empty() {
                cached_start_y = v_left;
            }
            while cached_start_y + (cached_rows.len() as u32) < v_right {
                let src_y = cached_start_y + (cached_rows.len() as u32);
                let mut buf = free_bufs
                    .pop()
                    .unwrap_or_else(|| vec![[0.0f32; 4]; row_len]);
                resample_row_horizontal(src_y, &mut buf);
                cached_rows.push_back(buf);
            }

            out_row.fill([0.0; 4]);
            if let Some(count) = v_weight_evals.as_deref_mut() {
                *count += u64::from(v_right - v_left);
            }
            for y in v_left..v_right {
                let vy = triangle_kernel((y as f32 - center_y) / v_sratio) * inv_sum_y;
                if vy != 0.0 {
                    let src_row = &cached_rows[(y - cached_start_y) as usize];
                    for (acc, &hp) in out_row.iter_mut().zip(src_row) {
                        acc[0] += hp[0] * vy;
                        acc[1] += hp[1] * vy;
                        acc[2] += hp[2] * vy;
                        acc[3] += hp[3] * vy;
                    }
                }
            }
            for (outx, &px) in out_row.iter().enumerate() {
                out.put_pixel(outx as u32, outy, unpremultiply_rgba_pixel(px));
            }
        }
    }

    out
}

/// Composite an RGBA image onto the Inkling2 8×8 `(204, 153)` grey checkerboard using
/// exact integer rounding `(rgb * a + bg * (255 - a) + 127) / 255`.
fn composite_rgba_onto_checkerboard(rgba: &RgbaImage) -> RgbImage {
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x, y).0;
            let a = u16::from(p[3]);
            let bg: u16 = if ((x / 8) + (y / 8)) % 2 == 0 {
                204
            } else {
                153
            };
            let inv_a = 255 - a;
            let r = ((u16::from(p[0]) * a + bg * inv_a + 127) / 255) as u8;
            let g = ((u16::from(p[1]) * a + bg * inv_a + 127) / 255) as u8;
            let b = ((u16::from(p[2]) * a + bg * inv_a + 127) / 255) as u8;
            out.put_pixel(x, y, image::Rgb([r, g, b]));
        }
    }
    out
}

/// Compute largest aspect-preserving `(new_w, new_h)` with `1 <= new_w <= w`, `1 <= new_h <= h`,
/// and padded merged-token count `new_h.div_ceil(alignment) * new_w.div_ceil(alignment) <= max_tokens`.
pub fn fit_vision_dimensions(
    w: usize,
    h: usize,
    alignment: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let grid_ok = |cw: usize, ch: usize| -> bool {
        ch.div_ceil(alignment)
            .saturating_mul(cw.div_ceil(alignment))
            <= max_tokens
    };
    if grid_ok(w, h) {
        return (w, h);
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best = (1usize, 1usize);
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        let cw = ((w as f64 * mid).floor() as usize).clamp(1, w);
        let ch = ((h as f64 * mid).floor() as usize).clamp(1, h);
        if grid_ok(cw, ch) {
            best = (cw, ch);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

pub fn preprocess_dynamic_image(
    img: &DynamicImage,
    config: &Inkling2VisionConfig,
) -> Result<PreprocessedImage> {
    let alignment = config.alignment();
    if alignment == 0 {
        return Err(Error::from_reason(
            "Inkling2 vision: alignment (patch_size * spatial_merge_size) must be > 0",
        ));
    }

    let (orig_w, orig_h) = (img.width() as usize, img.height() as usize);
    if orig_w == 0 || orig_h == 0 {
        return Err(Error::from_reason(
            "image_processing_error: Could not process image (Inkling2 vision: empty image)",
        ));
    }

    // 1. Cap oversized images at MAX_VISION_TOKENS merged tokens (never upscaling, always
    //    checking the post-padding grid) using bilinear resampling (`FilterType::Triangle`).
    // 2. For transparent images, resize in premultiplied RGBA space FIRST and then composite
    //    onto the 8×8 `(204, 153)` checkerboard at final `(target_w, target_h)` so checkerboard
    //    squares stay crisp 8×8 pixels (matching Splash `server/images.py:249-298`).
    let (target_w, target_h) = fit_vision_dimensions(orig_w, orig_h, alignment, MAX_VISION_TOKENS);
    let rgb = if img.color().has_alpha() {
        let mut rgba = img.to_rgba8();
        if target_w != orig_w || target_h != orig_h {
            rgba = resize_rgba_premultiplied_bilinear(&rgba, target_w as u32, target_h as u32);
        }
        composite_rgba_onto_checkerboard(&rgba)
    } else {
        let mut rgb = img.to_rgb8();
        if target_w != orig_w || target_h != orig_h {
            rgb = image::imageops::resize(
                &rgb,
                target_w as u32,
                target_h as u32,
                image::imageops::FilterType::Triangle,
            );
        }
        rgb
    };
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);

    // 3 & 4. Pad bottom/right to multiples of `alignment` with `-1.0` and normalize.
    let grid_rows = h.div_ceil(alignment);
    let grid_cols = w.div_ceil(alignment);
    let total_tokens = grid_rows.saturating_mul(grid_cols);
    if total_tokens > MAX_VISION_TOKENS {
        return Err(Error::from_reason(format!(
            "Inkling2 vision: padded token grid {grid_rows}x{grid_cols} ({total_tokens}) exceeds limit {MAX_VISION_TOKENS}"
        )));
    }
    let h_pad = grid_rows * alignment;
    let w_pad = grid_cols * alignment;
    let inv_std = [
        1.0_f32 / config.image_std[0],
        1.0_f32 / config.image_std[1],
        1.0_f32 / config.image_std[2],
    ];
    let pad_norm = [
        (-1.0_f32 / 255.0 - config.image_mean[0]) * inv_std[0],
        (-1.0_f32 / 255.0 - config.image_mean[1]) * inv_std[1],
        (-1.0_f32 / 255.0 - config.image_mean[2]) * inv_std[2],
    ];

    let mut data = vec![0.0_f32; h_pad * w_pad * 3];
    for y in 0..h_pad {
        for x in 0..w_pad {
            let dst = (y * w_pad + x) * 3;
            if y < h && x < w {
                let px = rgb.get_pixel(x as u32, y as u32).0;
                data[dst] = (f32::from(px[0]) / 255.0 - config.image_mean[0]) * inv_std[0];
                data[dst + 1] = (f32::from(px[1]) / 255.0 - config.image_mean[1]) * inv_std[1];
                data[dst + 2] = (f32::from(px[2]) / 255.0 - config.image_mean[2]) * inv_std[2];
            } else {
                data[dst] = pad_norm[0];
                data[dst + 1] = pad_norm[1];
                data[dst + 2] = pad_norm[2];
            }
        }
    }

    let pixels = MxArray::from_float32(&data, &[h_pad as i64, w_pad as i64, 3])?;
    Ok(PreprocessedImage {
        pixels,
        grid_rows: h_pad / alignment,
        grid_cols: w_pad / alignment,
    })
}

/// Expand each `<|content_image|>` (`200005`) token in `prompt_ids` into
/// `[200005, 200054, ..., 200054]` (`count` copies of `IMAGE_PAD_ID = 200054`),
/// returning `(expanded_tokens, per_image_pad_spans)` where each `(pad_start, pad_end)` is the
/// half-open range of `IMAGE_PAD_ID` indices belonging to that image.
pub fn expand_image_tokens_with_spans(
    prompt_ids: &[u32],
    image_token_counts: &[usize],
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let total_pad: usize = image_token_counts.iter().sum();
    let mut expanded = Vec::with_capacity(prompt_ids.len() + total_pad);
    let mut spans = Vec::with_capacity(image_token_counts.len());
    let mut img_idx = 0usize;
    for &tok in prompt_ids {
        expanded.push(tok);
        if tok == CONTENT_IMAGE_ID {
            let count = *image_token_counts.get(img_idx).ok_or_else(|| {
                Error::from_reason(format!(
                    "expand_image_tokens: prompt has more <|content_image|> markers than provided images ({})",
                    image_token_counts.len()
                ))
            })?;
            let pad_start = expanded.len();
            expanded.extend(std::iter::repeat_n(IMAGE_PAD_ID, count));
            let pad_end = expanded.len();
            spans.push((pad_start, pad_end));
            img_idx += 1;
        }
    }
    if img_idx != image_token_counts.len() {
        return Err(Error::from_reason(format!(
            "expand_image_tokens: provided {} image(s) but prompt had {img_idx} <|content_image|> marker(s)",
            image_token_counts.len()
        )));
    }
    Ok((expanded, spans))
}

/// Expand each `<|content_image|>` (`200005`) token in `prompt_ids` into
/// `[200005, 200054, ..., 200054]` (`count` copies of `IMAGE_PAD_ID = 200054`).
pub fn expand_image_tokens(prompt_ids: &[u32], image_token_counts: &[usize]) -> Result<Vec<u32>> {
    expand_image_tokens_with_spans(prompt_ids, image_token_counts).map(|(expanded, _)| expanded)
}

/// Dense linear layer for the PE-Lang ViT that keeps matrix multiplications in `weight.dtype()`
/// (BF16 for BF16/Q8_0 checkpoints, FP32 for F32 checkpoints) while preserving an optional
/// higher-precision FP32 bias without triggering `addmm` weight promotion.
pub struct VisionLinear {
    pub linear: Linear,
    pub f32_bias: Option<MxArray>,
}

impl VisionLinear {
    pub fn from_weights(weight: &MxArray, bias: Option<&MxArray>) -> Result<Self> {
        let w_dtype = weight.dtype()?;
        if let Some(b) = bias
            && b.dtype()? != w_dtype
        {
            let linear = Linear::from_weights(weight, None)?;
            let b_shape = b.shape()?;
            let out_features = weight.shape_at(0)?;
            if b_shape.len() != 1 || b_shape[0] != out_features {
                return Err(Error::from_reason(format!(
                    "Inkling2 vision: bias shape {:?} does not match weight out_features {out_features}",
                    b_shape.as_ref()
                )));
            }
            let f32_bias = if b.dtype()? == DType::Float32 {
                b.clone()
            } else {
                b.astype(DType::Float32)?
            };
            return Ok(Self {
                linear,
                f32_bias: Some(f32_bias),
            });
        }
        Ok(Self {
            linear: Linear::from_weights(weight, bias)?,
            f32_bias: None,
        })
    }

    pub fn weight_dtype(&self) -> Result<DType> {
        self.linear.get_weight().dtype()
    }

    /// Run `x @ W^T + b` with GEMM in `weight.dtype()` and return in `out_dtype`.
    pub fn forward_cast(&self, x: &MxArray, out_dtype: DType) -> Result<MxArray> {
        let w_dtype = self.weight_dtype()?;
        let x_in = if x.dtype()? == w_dtype {
            x.clone()
        } else {
            x.astype(w_dtype)?
        };
        let y = self.linear.forward(&x_in)?;
        let y = if let Some(ref b) = self.f32_bias {
            let y_f32 = if y.dtype()? == DType::Float32 {
                y
            } else {
                y.astype(DType::Float32)?
            };
            y_f32.add(b)?
        } else {
            y
        };
        if y.dtype()? == out_dtype {
            Ok(y)
        } else {
            y.astype(out_dtype)
        }
    }

    /// Run `x @ W^T + b` with GEMM in `weight.dtype()` and return in FP32 for residual scaling.
    pub fn forward_f32(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_cast(x, DType::Float32)
    }

    pub fn weight_arrays(&self) -> Vec<MxArray> {
        let mut arrays = Vec::with_capacity(2);
        arrays.push(self.linear.get_weight());
        if let Some(b) = self.linear.get_bias() {
            arrays.push(b);
        }
        if let Some(ref b) = self.f32_bias {
            arrays.push(b.clone());
        }
        arrays
    }

    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = self.linear.ensure_cuda_device()?;
        if let Some(ref mut b) = self.f32_bias {
            promoted += b.promote_cuda_device()?;
        }
        Ok(promoted)
    }
}

/// One ViT block of the 23-layer PE-Lang vision encoder.
pub struct Inkling2VisionBlock {
    pub norm1: LayerNorm,
    pub q_proj: VisionLinear,
    pub k_proj: VisionLinear,
    pub v_proj: VisionLinear,
    pub o_proj: VisionLinear,
    /// LayerScale 1 (`[hidden_size]`, kept in FP32).
    pub ls1: MxArray,
    pub norm2: LayerNorm,
    pub fc1: VisionLinear,
    pub fc2: VisionLinear,
    /// LayerScale 2 (`[hidden_size]`, kept in FP32).
    pub ls2: MxArray,
}

impl Inkling2VisionBlock {
    /// Forward one ViT block keeping `hidden` and both LayerScale residual updates in FP32,
    /// casting to `matmul_dtype` (`q_proj` weight dtype) only after `norm1`/`norm2` for the
    /// linear projections and bidirectional SDPA (matching Splash `InklingVision.cpp` &
    /// `dense_linear.metal`).
    pub fn forward(
        &self,
        hidden: &MxArray,
        cos_table: &MxArray,
        sin_table: &MxArray,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<MxArray> {
        let n = hidden.shape()?[0];
        let d = hidden.shape()?[1];
        let matmul_dtype = self.q_proj.weight_dtype()?;

        let x_norm = self.norm1.forward(hidden)?;
        let x = if x_norm.dtype()? == matmul_dtype {
            x_norm
        } else {
            x_norm.astype(matmul_dtype)?
        };
        let q = self.q_proj.forward_cast(&x, matmul_dtype)?.reshape(&[
            n,
            num_heads as i64,
            head_dim as i64,
        ])?;
        let k = self.k_proj.forward_cast(&x, matmul_dtype)?.reshape(&[
            n,
            num_heads as i64,
            head_dim as i64,
        ])?;
        let v = self.v_proj.forward_cast(&x, matmul_dtype)?.reshape(&[
            n,
            num_heads as i64,
            head_dim as i64,
        ])?;

        // 2D interleaved axial RoPE on Q and K
        let q_rot = apply_2d_interleaved_rope(&q, cos_table, sin_table)?;
        let k_rot = apply_2d_interleaved_rope(&k, cos_table, sin_table)?;

        // Bidirectional SDPA: expects `[B=1, H, N, D]`
        let q_bhnd = q_rot.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let k_bhnd = k_rot.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let v_bhnd = v.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        let attn = scaled_dot_product_attention(&q_bhnd, &k_bhnd, &v_bhnd, scale, None)?
            .squeeze(Some(&[0]))?
            .transpose(Some(&[1, 0, 2]))?
            .reshape(&[n, d])?;

        let attn_out_f32 = self.o_proj.forward_f32(&attn)?;
        let ls1_f32 = if self.ls1.dtype()? == DType::Float32 {
            self.ls1.clone()
        } else {
            self.ls1.astype(DType::Float32)?
        };
        let h1 = hidden.add(&attn_out_f32.mul(&ls1_f32)?)?;

        let x2_norm = self.norm2.forward(&h1)?;
        let x2 = if x2_norm.dtype()? == matmul_dtype {
            x2_norm
        } else {
            x2_norm.astype(matmul_dtype)?
        };
        let fc1_out = self.fc1.forward_cast(&x2, matmul_dtype)?;
        let gelu_out = Activations::gelu_exact(&fc1_out)?;
        let mlp_out_f32 = self.fc2.forward_f32(&gelu_out)?;
        let ls2_f32 = if self.ls2.dtype()? == DType::Float32 {
            self.ls2.clone()
        } else {
            self.ls2.astype(DType::Float32)?
        };
        h1.add(&mlp_out_f32.mul(&ls2_f32)?)
    }

    pub fn weight_arrays(&self) -> Vec<MxArray> {
        let mut arrays = Vec::with_capacity(20);
        arrays.push(self.norm1.get_weight());
        arrays.push(self.norm1.get_bias());
        for l in [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.fc1,
            &self.fc2,
        ] {
            arrays.extend(l.weight_arrays());
        }
        arrays.push(self.ls1.clone());
        arrays.push(self.norm2.get_weight());
        arrays.push(self.norm2.get_bias());
        arrays.push(self.ls2.clone());
        arrays
    }

    pub(crate) fn ensure_cuda_device(&mut self, layer_norm_eps: f64) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        promoted += promote_layer_norm_cuda(&mut self.norm1, layer_norm_eps)?;
        promoted += self.q_proj.ensure_cuda_device()?;
        promoted += self.k_proj.ensure_cuda_device()?;
        promoted += self.v_proj.ensure_cuda_device()?;
        promoted += self.o_proj.ensure_cuda_device()?;
        promoted += self.ls1.promote_cuda_device()?;
        promoted += promote_layer_norm_cuda(&mut self.norm2, layer_norm_eps)?;
        promoted += self.fc1.ensure_cuda_device()?;
        promoted += self.fc2.ensure_cuda_device()?;
        promoted += self.ls2.promote_cuda_device()?;
        Ok(promoted)
    }
}

fn promote_layer_norm_cuda(ln: &mut LayerNorm, eps: f64) -> Result<usize> {
    let mut w = ln.get_weight();
    let mut b = ln.get_bias();
    let wb = w.promote_cuda_device()?;
    let bb = b.promote_cuda_device()?;
    if wb > 0 || bb > 0 {
        *ln = LayerNorm::from_weights(&w, Some(&b), Some(eps))?;
    }
    Ok(wb + bb)
}

/// Complete PE-Lang ViT + 2×2 spatial merge projector (`mmproj-BF16/F32/Q8_0.gguf` or SafeTensors).
pub struct Inkling2VisionEncoder {
    pub config: Inkling2VisionConfig,
    /// `[hidden_size]` (F32/BF16)
    pub class_embedding: MxArray,
    /// `[hidden_size]` (F32/BF16)
    pub class_position_embedding: MxArray,
    /// Patch embedding weight flattened to `[hidden_size, 3 * patch_size * patch_size]` in CHW `(c, ph, pw)` order.
    pub patch_weight_flat: MxArray,
    /// Base position embedding table `[grid_size * grid_size, hidden_size]` (F32, row-major `(y, x)`).
    pub position_embedding: MxArray,
    pub pre_ln: LayerNorm,
    pub blocks: Vec<Inkling2VisionBlock>,
    /// Projector `mm.1` (`4096 -> 4096`, optional bias) and `mm.2` (`4096 -> 2304`, optional bias).
    pub proj_fc1: VisionLinear,
    pub proj_fc2: VisionLinear,
}

impl Inkling2VisionEncoder {
    /// Encode raw image bytes (PNG/JPEG/etc.) into `[grid_rows * grid_cols, projection_dim]` BF16 embeddings,
    /// returning `(embeddings, grid_rows, grid_cols)`.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<(MxArray, usize, usize)> {
        let prep = preprocess_image_bytes(bytes, &self.config)?;
        let emb = self.encode(&prep)?;
        Ok((emb, prep.grid_rows, prep.grid_cols))
    }

    /// Run ViT + 2×2 spatial merge + MLP projector on a preprocessed image.
    /// Keeps the residual stream in FP32 through `pre_ln` and all ViT blocks, then casts to
    /// projector dtype before the spatial merge + MLP and returns `[grid_rows * grid_cols, projection_dim]`
    /// in BF16 (ready to overwrite `IMAGE_PAD_ID` positions **after** `embed_norm`).
    pub fn encode(&self, prep: &PreprocessedImage) -> Result<MxArray> {
        #[cfg(feature = "test-hooks")]
        VISION_ENCODE_CALLS.with(|c| c.set(c.get().saturating_add(1)));
        let p = self.config.patch_size;
        let m = self.config.spatial_merge_size;
        let h_p = prep.grid_rows * m;
        let w_p = prep.grid_cols * m;
        let n_patches = h_p * w_p;
        let hidden_size = self.config.hidden_size;

        // 1. Patch embedding via exact stride=patch_size reshape + matmul in FP32
        // `[H_pad, W_pad, 3]` -> `[h_p, p, w_p, p, 3]` -> `[h_p, w_p, 3, p, p]` -> `[n_patches, 3*p*p]`
        let patches_chw = prep
            .pixels
            .reshape(&[h_p as i64, p as i64, w_p as i64, p as i64, 3])?
            .transpose(Some(&[0, 2, 4, 1, 3]))?
            .reshape(&[n_patches as i64, (3 * p * p) as i64])?;
        let w_t = self
            .patch_weight_flat
            .astype(DType::Float32)?
            .transpose(None)?;
        let patch_emb = patches_chw.matmul(&w_t)?; // `[n_patches, D]` FP32

        // 2. Bilinearly interpolate position embedding (`align_corners = false`) in FP32
        let pos_emb = bilinear_interp_posemb(
            &self.position_embedding,
            self.config.posemb_grid_size(),
            h_p,
            w_p,
        )?;
        let patch_with_pos = patch_emb.add(&pos_emb)?; // FP32

        // 3. Prepend CLS token (`class_embedding + class_position_embedding`) + `pre_ln` in FP32
        let cls = self
            .class_embedding
            .astype(DType::Float32)?
            .add(&self.class_position_embedding.astype(DType::Float32)?)?
            .reshape(&[1, hidden_size as i64])?;
        let seq = MxArray::concatenate(&cls, &patch_with_pos, 0)?; // `[n_patches + 1, D]` FP32
        let pre_ln_out = self.pre_ln.forward(&seq)?;
        let mut hidden = if pre_ln_out.dtype()? == DType::Float32 {
            pre_ln_out
        } else {
            pre_ln_out.astype(DType::Float32)?
        };

        // 4. Build 2D interleaved axial RoPE cos/sin tables (`CLS` at `(-1, -1)` -> pos `(0, 0)`, angle 0)
        let head_dim = self.config.head_dim();
        let (cos_table, sin_table) =
            build_2d_rope_tables(h_p, w_p, head_dim, self.config.rope_theta)?;

        // 5. ViT blocks (FP32 residual stream throughout)
        for blk in &self.blocks {
            hidden = blk.forward(
                &hidden,
                &cos_table,
                &sin_table,
                self.config.num_attention_heads,
                head_dim,
            )?;
        }

        // 6. Drop CLS, cast to projector weight dtype, and 2×2 spatial merge:
        // `(rows, m, cols, m, D)` -> `(rows, cols, m, m, D)` -> `(rows*cols, m*m*D)`
        let patches_out = hidden.slice(&[1, 0], &[(n_patches + 1) as i64, hidden_size as i64])?;
        let proj_dtype = self.proj_fc1.weight_dtype()?;
        let patches_cast = if patches_out.dtype()? == proj_dtype {
            patches_out
        } else {
            patches_out.astype(proj_dtype)?
        };
        let merged_dim = (m * m * hidden_size) as i64;
        let merged = patches_cast
            .reshape(&[
                prep.grid_rows as i64,
                m as i64,
                prep.grid_cols as i64,
                m as i64,
                hidden_size as i64,
            ])?
            .transpose(Some(&[0, 2, 1, 3, 4]))?
            .reshape(&[(prep.grid_rows * prep.grid_cols) as i64, merged_dim])?;

        // 7. Projector: `mm.2(gelu_exact(mm.1(merged)))` -> BF16
        let h_proj = self.proj_fc1.forward_cast(&merged, proj_dtype)?;
        let act = Activations::gelu_exact(&h_proj)?;
        let out = self.proj_fc2.forward_cast(&act, proj_dtype)?;
        if out.dtype()? == DType::BFloat16 {
            Ok(out)
        } else {
            out.astype(DType::BFloat16)
        }
    }

    pub fn weight_arrays(&self) -> Vec<MxArray> {
        let mut arrays = vec![
            self.class_embedding.clone(),
            self.class_position_embedding.clone(),
            self.patch_weight_flat.clone(),
            self.position_embedding.clone(),
            self.pre_ln.get_weight(),
            self.pre_ln.get_bias(),
        ];
        for b in &self.blocks {
            arrays.extend(b.weight_arrays());
        }
        arrays.extend(self.proj_fc1.weight_arrays());
        arrays.extend(self.proj_fc2.weight_arrays());
        arrays
    }

    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let eps = self.config.layer_norm_eps;
        let mut promoted = 0usize;
        promoted += self.class_embedding.promote_cuda_device()?;
        promoted += self.class_position_embedding.promote_cuda_device()?;
        promoted += self.patch_weight_flat.promote_cuda_device()?;
        promoted += self.position_embedding.promote_cuda_device()?;
        promoted += promote_layer_norm_cuda(&mut self.pre_ln, eps)?;
        for blk in &mut self.blocks {
            promoted += blk.ensure_cuda_device(eps)?;
        }
        promoted += self.proj_fc1.ensure_cuda_device()?;
        promoted += self.proj_fc2.ensure_cuda_device()?;
        Ok(promoted)
    }
}

/// Bilinear interpolation of `[grid * grid, D]` position embeddings to `[h_p * w_p, D]`
/// with PyTorch `align_corners = false` in FP32.
fn bilinear_interp_posemb(
    pos_table: &MxArray,
    src_grid: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<MxArray> {
    let table_f32 = if pos_table.dtype()? == DType::Float32 {
        pos_table.clone()
    } else {
        pos_table.astype(DType::Float32)?
    };
    if dst_h == src_grid && dst_w == src_grid {
        return Ok(table_f32);
    }

    let hidden_dim = table_f32.shape_at(1)?;
    let table_2d = table_f32.reshape(&[src_grid as i64, src_grid as i64, hidden_dim])?;
    let interp =
        crate::vision::interpolate::bilinear_interpolate(&table_2d, dst_h as i64, dst_w as i64)?;
    interp.reshape(&[(dst_h * dst_w) as i64, hidden_dim])
}

/// Build 2D interleaved axial RoPE `(cos, sin)` tables `[h_p * w_p + 1, 1, head_dim / 2]` in FP32.
///
/// Matches vLLM `ops/vision.py` & llama.cpp `mtmd-graph.cpp`:
/// - `head_dim = 64` -> `half = 32` interleaved pairs `(2p, 2p+1)`:
///   - `p in 0..16` (first half dims `0..32`): X-axis `pos_w = x + 1`, `omega_p = theta^(-p / 16)`.
///   - `p in 16..32` (second half dims `32..64`): Y-axis `pos_h = y + 1`, `omega_{p-16} = theta^(-(p-16) / 16)`.
/// - Row `0` (CLS): `pos_w = 0, pos_h = 0` -> angle `0` (cos=1, sin=0).
pub fn build_2d_rope_tables(
    h_p: usize,
    w_p: usize,
    head_dim: usize,
    theta: f64,
) -> Result<(MxArray, MxArray)> {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let n_tokens = h_p * w_p + 1;

    let mut freqs = Vec::with_capacity(quarter);
    for m in 0..quarter {
        let exponent = -4.0 * (m as f64) / (head_dim as f64);
        freqs.push(theta.powf(exponent));
    }

    let mut cos_vals = Vec::with_capacity(n_tokens * half);
    let mut sin_vals = Vec::with_capacity(n_tokens * half);

    // Row 0: CLS token -> angle 0 -> cos = 1, sin = 0
    cos_vals.extend(std::iter::repeat_n(1.0_f32, half));
    sin_vals.extend(std::iter::repeat_n(0.0_f32, half));

    for y in 0..h_p {
        let pos_h = (y + 1) as f64;
        for x in 0..w_p {
            let pos_w = (x + 1) as f64;
            // First half (dims 0..32): X-axis
            for &f in &freqs {
                let angle = pos_w * f;
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
            // Second half (dims 32..64): Y-axis
            for &f in &freqs {
                let angle = pos_h * f;
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
        }
    }

    let cos = MxArray::from_float32(&cos_vals, &[n_tokens as i64, 1, half as i64])?;
    let sin = MxArray::from_float32(&sin_vals, &[n_tokens as i64, 1, half as i64])?;
    Ok((cos, sin))
}

/// Apply interleaved 2D RoPE to `x` `[N, H, head_dim]` using FP32 `cos`, `sin` `[N, 1, head_dim/2]`.
pub fn apply_2d_interleaved_rope(
    x: &MxArray,
    cos_table: &MxArray,
    sin_table: &MxArray,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let n = shape[0];
    let h = shape[1];
    let d = shape[2];
    let half = d / 2;
    let out_dtype = x.dtype()?;

    let x_f32 = x.astype(DType::Float32)?.reshape(&[n, h, half, 2])?;
    let even = x_f32
        .slice(&[0, 0, 0, 0], &[n, h, half, 1])?
        .squeeze(Some(&[-1]))?;
    let odd = x_f32
        .slice(&[0, 0, 0, 1], &[n, h, half, 2])?
        .squeeze(Some(&[-1]))?;

    let rot_even = even.mul(cos_table)?.sub(&odd.mul(sin_table)?)?;
    let rot_odd = even.mul(sin_table)?.add(&odd.mul(cos_table)?)?;

    let stacked = MxArray::stack(vec![&rot_even, &rot_odd], Some(-1))?.reshape(&[n, h, d])?;
    if out_dtype != DType::Float32 {
        stacked.astype(out_dtype)
    } else {
        Ok(stacked)
    }
}
