//! Image preprocessing, RGBA-on-white flattening, `<|image_pad|>` expansion, and
//! 3D M-RoPE position IDs matching HuggingFace `Qwen2VLImageProcessor` / `Qwen3VLModel`
//! and `diffusers` `QwenImage21Pipeline`.

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, RgbImage};
use napi::bindgen_prelude::*;

use crate::array::MxArray;

use super::config::Qwen3VlVisionConfig;

/// Preprocessed still image ready for `Qwen3VlVisionModel::forward`.
pub struct ProcessedImage {
    /// Merge-grouped normalized patch tensor of shape
    /// `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]` (`Float32`).
    ///
    /// For default Qwen3-VL config (`patch_size=16, temporal_patch_size=2`):
    /// shape is `[grid_h * grid_w, 1536]` with inner layout `(C=3, T=2, pH=16, pW=16)`
    /// matching Conv3d weight `[1152, 3, 2, 16, 16]`.
    pub pixel_values: MxArray,
    /// Patch grid dimensions `[grid_t, grid_h, grid_w]` (`grid_t = 1` for still images).
    pub grid_thw: [i32; 3],
    /// Number of merged language-space vision tokens `(grid_h / merge) * (grid_w / merge)`.
    pub num_merged_tokens: usize,
}

/// Alpha-composite a potentially transparent image onto an opaque pure white `(255, 255, 255)`
/// background and return an `RgbImage`.
///
/// Matches `diffusers` `QwenImage21Pipeline` / PIL
/// `Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), rgba).convert("RGB")`:
/// `out = round((fg * a + 255 * (255 - a)) / 255)`.
///
/// Because `255` is odd, `(fg * a + 255 * (255 - a)) / 255.0` never lands on an exact `.5`,
/// so `(fg * a + 255 * (255 - a) + 127) / 255` equals exact nearest-integer rounding for all
/// `fg, a in 0..=255`.
pub fn flatten_rgba_on_white(img: &DynamicImage) -> RgbImage {
    let composite_rgba8 = |rgba: &image::RgbaImage| -> RgbImage {
        let (w, h) = rgba.dimensions();
        let (src_px, _) = rgba.as_raw().as_chunks::<4>();
        let mut out = RgbImage::new(w, h);
        let (dst_px, _) = out.as_mut().as_chunks_mut::<3>();
        for (px_in, px_out) in src_px.iter().zip(dst_px.iter_mut()) {
            let a = u32::from(px_in[3]);
            if a == 255 {
                px_out[0] = px_in[0];
                px_out[1] = px_in[1];
                px_out[2] = px_in[2];
            } else if a == 0 {
                px_out[0] = 255;
                px_out[1] = 255;
                px_out[2] = 255;
            } else {
                let bg = 255u32 * (255u32 - a);
                px_out[0] = ((u32::from(px_in[0]) * a + bg + 127) / 255) as u8;
                px_out[1] = ((u32::from(px_in[1]) * a + bg + 127) / 255) as u8;
                px_out[2] = ((u32::from(px_in[2]) * a + bg + 127) / 255) as u8;
            }
        }
        out
    };

    match img {
        DynamicImage::ImageRgb8(rgb) => rgb.clone(),
        DynamicImage::ImageRgba8(rgba) => composite_rgba8(rgba),
        other if other.color().has_alpha() => {
            let rgba = other.to_rgba8();
            composite_rgba8(&rgba)
        }
        other => other.to_rgb8(),
    }
}

/// Exact Qwen3-VL `smart_resize`: rounds `(height, width)` to multiples of `factor`
/// (default `patch_size * spatial_merge_size = 32`) while keeping total pixels in
/// `[min_pixels, max_pixels]` and preserving aspect ratio.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("smart_resize requires positive dimensions, got ({height}, {width})"),
        ));
    }
    if factor == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "smart_resize requires positive factor, got 0",
        ));
    }
    if min_pixels > max_pixels {
        return Err(Error::new(
            Status::InvalidArg,
            format!("smart_resize requires min_pixels ({min_pixels}) <= max_pixels ({max_pixels})"),
        ));
    }

    let mut h = height as u64;
    let mut w = width as u64;
    let f = factor as u64;

    if h < f {
        w = (w * f) / h;
        h = f;
    }
    if w < f {
        h = (h * f) / w;
        w = f;
    }

    let aspect = (h.max(w) as f64) / (h.min(w) as f64);
    if aspect > 200.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("smart_resize: absolute aspect ratio must be <= 200, got {aspect:.1}"),
        ));
    }

    let f_f64 = f as f64;
    let mut h_bar = ((h as f64 / f_f64).round() as u64).max(1) * f;
    let mut w_bar = ((w as f64 / f_f64).round() as u64).max(1) * f;

    let min_px = min_pixels as u64;
    let max_px = max_pixels as u64;

    if h_bar.saturating_mul(w_bar) > max_px {
        let beta = ((h as f64 * w as f64) / (max_px as f64)).sqrt();
        let h_steps = (h as f64 / beta / f_f64).floor() as u64;
        let w_steps = (w as f64 / beta / f_f64).floor() as u64;
        if h_steps == 0 || w_steps == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "smart_resize: max_pixels ({max_pixels}) is too small for factor ({factor})"
                ),
            ));
        }
        h_bar = h_steps * f;
        w_bar = w_steps * f;
    } else if h_bar.saturating_mul(w_bar) < min_px {
        let beta = ((min_px as f64) / (h as f64 * w as f64)).sqrt();
        h_bar = ((h as f64 * beta / f_f64).ceil() as u64).max(1) * f;
        w_bar = ((w as f64 * beta / f_f64).ceil() as u64).max(1) * f;
    }

    let h_out = u32::try_from(h_bar).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("smart_resize height overflow: {h_bar}"),
        )
    })?;
    let w_out = u32::try_from(w_bar).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("smart_resize width overflow: {w_bar}"),
        )
    })?;
    Ok((h_out, w_out))
}

/// Extract normalized merge-grouped patch tensors from an `RgbImage` whose dimensions
/// are already positive multiples of `cfg.resize_factor()` (`patch_size * spatial_merge_size`).
fn extract_patches_from_rgb(rgb: &RgbImage, cfg: &Qwen3VlVisionConfig) -> Result<ProcessedImage> {
    let patch_size = cfg.patch_size;
    let merge_size = cfg.spatial_merge_size;
    let temporal_patch_size = cfg.temporal_patch_size;
    if patch_size == 0 || merge_size == 0 || temporal_patch_size == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "invalid vision config geometry: patch_size={patch_size}, merge_size={merge_size}, temporal_patch_size={temporal_patch_size}"
            ),
        ));
    }
    let factor = cfg.resize_factor();
    let (w_u32, h_u32) = rgb.dimensions();
    if w_u32 == 0 || h_u32 == 0 || !w_u32.is_multiple_of(factor) || !h_u32.is_multiple_of(factor) {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "image dimensions ({w_u32}x{h_u32}) must be positive multiples of resize_factor ({factor})"
            ),
        ));
    }
    for c in 0..3 {
        if !cfg.image_mean[c].is_finite()
            || !cfg.image_std[c].is_finite()
            || cfg.image_std[c] == 0.0
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "invalid vision normalization stats at channel {c}: mean={}, std={}",
                    cfg.image_mean[c], cfg.image_std[c]
                ),
            ));
        }
    }

    // Precompute per-channel u8 -> normalized f32 LUT (exact scalar arithmetic).
    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        let mean = cfg.image_mean[c];
        let std = cfg.image_std[c];
        for (i, slot) in lut[c].iter_mut().enumerate() {
            *slot = ((i as f32) / 255.0 - mean) / std;
        }
    }

    let height = h_u32 as usize;
    let width = w_u32 as usize;
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let mh_count = grid_h / merge_size;
    let mw_count = grid_w / merge_size;
    let num_patches = grid_h * grid_w;
    let patch_area = patch_size * patch_size;
    let channel_stride = temporal_patch_size * patch_area;
    let patch_dim = 3 * channel_stride;

    let mut data = vec![0.0f32; num_patches * patch_dim];
    let raw = rgb.as_raw();
    let row_stride = width * 3;
    let [lut_r, lut_g, lut_b] = lut;

    // Outer order: (grid_t=1, grid_h/merge, grid_w/merge, merge_h, merge_w)
    // Inner order: (C=3, temporal_patch_size, patch_h, patch_w)
    let mut patch_iter = data.chunks_exact_mut(patch_dim);
    for mh in 0..mh_count {
        for mw in 0..mw_count {
            for sh in 0..merge_size {
                let y_base = (mh * merge_size + sh) * patch_size;
                for sw in 0..merge_size {
                    let x_base = (mw * merge_size + sw) * patch_size;
                    let dst = patch_iter.next().ok_or_else(|| {
                        Error::from_reason("patch buffer exhausted during image preprocessing")
                    })?;
                    let (dst_r, rest) = dst.split_at_mut(channel_stride);
                    let (dst_g, dst_b) = rest.split_at_mut(channel_stride);

                    // Fill temporal slice 0 directly from the RGB image.
                    for py in 0..patch_size {
                        let src_row_off = (y_base + py) * row_stride + x_base * 3;
                        let src_row = &raw[src_row_off..src_row_off + patch_size * 3];
                        let dst_off = py * patch_size;
                        for px in 0..patch_size {
                            let s = px * 3;
                            dst_r[dst_off + px] = lut_r[src_row[s] as usize];
                            dst_g[dst_off + px] = lut_g[src_row[s + 1] as usize];
                            dst_b[dst_off + px] = lut_b[src_row[s + 2] as usize];
                        }
                    }

                    // Duplicate temporal slice 0 into slices 1..temporal_patch_size.
                    for tp in 1..temporal_patch_size {
                        let dst_start = tp * patch_area;
                        dst_r.copy_within(0..patch_area, dst_start);
                        dst_g.copy_within(0..patch_area, dst_start);
                        dst_b.copy_within(0..patch_area, dst_start);
                    }
                }
            }
        }
    }

    let pixel_values = MxArray::from_float32(&data, &[num_patches as i64, patch_dim as i64])?;
    let num_merged_tokens = mh_count * mw_count;

    Ok(ProcessedImage {
        pixel_values,
        grid_thw: [1, grid_h as i32, grid_w as i32],
        num_merged_tokens,
    })
}

/// Preprocess a condition image to an explicit `(target_height, target_width)` (each a positive
/// multiple of `patch_size * spatial_merge_size = 32`) into Qwen3-VL merge-grouped patch tensors.
///
/// Transparent inputs are alpha-composited onto pure white `(255, 255, 255)` before resizing.
pub fn preprocess_condition_image_to_size(
    img: &DynamicImage,
    target_height: u32,
    target_width: u32,
    cfg: &Qwen3VlVisionConfig,
) -> Result<ProcessedImage> {
    let factor = cfg.resize_factor();
    if factor == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "invalid vision config: resize_factor is 0",
        ));
    }
    if target_height == 0
        || target_width == 0
        || !target_height.is_multiple_of(factor)
        || !target_width.is_multiple_of(factor)
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "preprocess_condition_image_to_size: target ({target_width}x{target_height}) must be positive multiples of {factor}"
            ),
        ));
    }

    let (orig_w, orig_h) = img.dimensions();
    let owned_rgb: RgbImage;
    let rgb: &RgbImage = match img {
        DynamicImage::ImageRgb8(rgb_buf) if orig_w == target_width && orig_h == target_height => {
            rgb_buf
        }
        DynamicImage::ImageRgb8(rgb_buf) => {
            owned_rgb = image::imageops::resize(
                rgb_buf,
                target_width,
                target_height,
                FilterType::CatmullRom,
            );
            &owned_rgb
        }
        other => {
            let flat = flatten_rgba_on_white(other);
            owned_rgb = if orig_w == target_width && orig_h == target_height {
                flat
            } else {
                image::imageops::resize(&flat, target_width, target_height, FilterType::CatmullRom)
            };
            &owned_rgb
        }
    };

    extract_patches_from_rgb(rgb, cfg)
}

/// Preprocess a condition image at its EXACT current dimensions (no `smart_resize`),
/// requiring `(width, height)` to already be positive multiples of `patch_size * spatial_merge_size` (32).
///
/// Used by `QwenImage21Pipeline` after resizing condition images to `(input_width, input_height)`
/// multiples of 32, guaranteeing `<|image_pad|>` count equals `(H / 32) * (W / 32) == (H_lat * W_lat) / 4`.
pub fn preprocess_condition_image_exact(
    img: &DynamicImage,
    cfg: &Qwen3VlVisionConfig,
) -> Result<ProcessedImage> {
    let (w, h) = img.dimensions();
    preprocess_condition_image_to_size(img, h, w, cfg)
}

/// Preprocess a condition image using `smart_resize` into Qwen3-VL merge-grouped patch tensors.
///
/// Steps:
/// 1. `smart_resize` to multiples of `patch_size * spatial_merge_size` (32).
/// 2. Flatten RGBA onto white (or borrow RGB8) and resize with bicubic (`FilterType::CatmullRom`).
/// 3. Rescale `/ 255.0` and normalize `(c - mean[c]) / std[c]` (default `mean=std=[0.5, 0.5, 0.5]`).
/// 4. Duplicate frame along `temporal_patch_size` (2) and extract patches in
///    `(grid_t=1, grid_h/merge, grid_w/merge, merge_h, merge_w, C=3, temporal_patch, patch_h, patch_w)`
///    order, flattened to `[grid_h * grid_w, 1536]`.
pub fn preprocess_condition_image(
    img: &DynamicImage,
    cfg: &Qwen3VlVisionConfig,
) -> Result<ProcessedImage> {
    let (orig_w, orig_h) = img.dimensions();
    let (h_bar, w_bar) = smart_resize(
        orig_h,
        orig_w,
        cfg.resize_factor(),
        cfg.min_pixels,
        cfg.max_pixels,
    )?;
    preprocess_condition_image_to_size(img, h_bar, w_bar, cfg)
}

/// Compute the merged language-token count for one image grid `[t, h, w]`.
fn merged_tokens_for_grid(grid: [i32; 3], merge_size: i32) -> Result<(usize, usize, usize, usize)> {
    if merge_size <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("merge_size must be positive, got {merge_size}"),
        ));
    }
    let [t, h, w] = grid;
    if t <= 0 || h <= 0 || w <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("image grid dimensions must be positive, got [{t}, {h}, {w}]"),
        ));
    }
    if h % merge_size != 0 || w % merge_size != 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("image grid [{t}, {h}, {w}] must be divisible by merge_size ({merge_size})"),
        ));
    }
    let llm_t = t as usize;
    let llm_h = (h / merge_size) as usize;
    let llm_w = (w / merge_size) as usize;
    let count = llm_t
        .checked_mul(llm_h)
        .and_then(|n| n.checked_mul(llm_w))
        .ok_or_else(|| Error::from_reason("merged image token count overflow"))?;
    Ok((llm_t, llm_h, llm_w, count))
}

/// Expand each single `image_token_id` placeholder in `input_ids` into
/// `t * (h / merge_size) * (w / merge_size)` consecutive `image_token_id` tokens.
///
/// If `input_ids` already contains the fully expanded count, passes through unchanged.
pub fn expand_image_tokens(
    input_ids: &[u32],
    image_grids: &[[i32; 3]],
    image_token_id: u32,
    merge_size: i32,
) -> Result<Vec<u32>> {
    let mut per_image_counts = Vec::with_capacity(image_grids.len());
    let mut total_expected = 0usize;
    for &grid in image_grids {
        let (_, _, _, count) = merged_tokens_for_grid(grid, merge_size)?;
        per_image_counts.push(count);
        total_expected = total_expected
            .checked_add(count)
            .ok_or_else(|| Error::from_reason("total expanded image token count overflow"))?;
    }

    let existing = input_ids.iter().filter(|&&id| id == image_token_id).count();
    if image_grids.is_empty() {
        if existing != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "expand_image_tokens: found {existing} image placeholder token(s) but no image grids were supplied"
                ),
            ));
        }
        return Ok(input_ids.to_vec());
    }

    if existing == image_grids.len() {
        let expanded_len = input_ids
            .len()
            .checked_add(total_expected)
            .and_then(|n| n.checked_sub(existing))
            .ok_or_else(|| Error::from_reason("expanded token sequence length overflow"))?;
        let mut out = Vec::with_capacity(expanded_len);
        let mut counts = per_image_counts.into_iter();
        for &tok in input_ids {
            if tok == image_token_id {
                let count = counts.next().ok_or_else(|| {
                    Error::from_reason("image placeholder count mismatch during expansion")
                })?;
                out.extend(std::iter::repeat_n(image_token_id, count));
            } else {
                out.push(tok);
            }
        }
        return Ok(out);
    }

    if existing == total_expected {
        return Ok(input_ids.to_vec());
    }

    Err(Error::new(
        Status::InvalidArg,
        format!(
            "expand_image_tokens: found {existing} occurrences of image_token_id ({image_token_id}), \
             expected {} unexpanded placeholder(s) or {total_expected} expanded token(s)",
            image_grids.len()
        ),
    ))
}

/// Compute 3D M-RoPE `position_ids` of shape `[3, 1, seq_len]` (`Int32`) matching
/// `Qwen3VLModel.get_rope_index` for batch=1.
///
/// - Text tokens (including `<|vision_start|>` and `<|vision_end|>`) advance all 3
///   axes `(t, h, w)` together by 1 from `st_idx`.
/// - Each contiguous run of `image_token_id` tokens receives 3D grid positions
///   `(st_idx + t_i, st_idx + h_i, st_idx + w_i)` in `(t, h, w)` row-major order,
///   where `llm_grid_t = t`, `llm_grid_h = h / merge_size`, `llm_grid_w = w / merge_size`.
/// - The next `st_idx` after an image block is `st_idx + max(llm_grid_t, llm_grid_h, llm_grid_w)`.
pub fn compute_mrope_position_ids(
    input_ids: &[u32],
    image_grids: &[[i32; 3]],
    vision_start_id: u32,
    image_token_id: u32,
    merge_size: i32,
) -> Result<MxArray> {
    let seq_len = input_ids.len();
    if seq_len == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "compute_mrope_position_ids: input_ids cannot be empty",
        ));
    }

    if image_grids.is_empty() {
        if input_ids.contains(&image_token_id) {
            return Err(Error::new(
                Status::InvalidArg,
                "compute_mrope_position_ids: input_ids contains image_token_id but image_grids is empty",
            ));
        }
        let pos: Vec<i32> = (0..seq_len as i32).collect();
        let mut flat = Vec::with_capacity(3 * seq_len);
        flat.extend_from_slice(&pos);
        flat.extend_from_slice(&pos);
        flat.extend_from_slice(&pos);
        return MxArray::from_int32(&flat, &[3, 1, seq_len as i64]);
    }

    // Collect contiguous runs of `image_token_id`.
    let mut image_runs: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0usize;
    while idx < seq_len {
        if input_ids[idx] == image_token_id {
            let start = idx;
            while idx < seq_len && input_ids[idx] == image_token_id {
                idx += 1;
            }
            image_runs.push((start, idx));
        } else {
            idx += 1;
        }
    }

    let mut grid_infos = Vec::with_capacity(image_grids.len());
    let mut total_expected = 0usize;
    for &grid in image_grids {
        let info = merged_tokens_for_grid(grid, merge_size)?;
        total_expected += info.3;
        grid_infos.push(info);
    }

    let total_found: usize = image_runs.iter().map(|(s, e)| e - s).sum();
    if total_found != total_expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_mrope_position_ids: image token count mismatch (expected {total_expected} from grids, found {total_found} in input_ids)"
            ),
        ));
    }

    let per_image_spans: Vec<(usize, (usize, usize, usize, usize))> = if image_runs.len()
        == image_grids.len()
    {
        for (i, &(start, end)) in image_runs.iter().enumerate() {
            let expected = grid_infos[i].3;
            let actual = end - start;
            if actual != expected {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "compute_mrope_position_ids: image run {i} has {actual} tokens, expected {expected}"
                    ),
                ));
            }
        }
        // Check `vision_start_id` consistency when markers are present.
        let vision_start_image_count = input_ids
            .windows(2)
            .filter(|w| w[0] == vision_start_id && w[1] == image_token_id)
            .count();
        if vision_start_image_count > 0 && vision_start_image_count != image_runs.len() {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "compute_mrope_position_ids: found {vision_start_image_count} <|vision_start|>+<|image_pad|> transitions for {} image run(s)",
                    image_runs.len()
                ),
            ));
        }
        image_runs
            .into_iter()
            .zip(grid_infos)
            .map(|((start, _), info)| (start, info))
            .collect()
    } else if image_runs.len() == 1 {
        let mut cursor = image_runs[0].0;
        let mut spans = Vec::with_capacity(grid_infos.len());
        for info in grid_infos {
            spans.push((cursor, info));
            cursor += info.3;
        }
        spans
    } else {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "compute_mrope_position_ids: found {} image runs for {} image grids",
                image_runs.len(),
                image_grids.len()
            ),
        ));
    };

    let mut pos_t = Vec::with_capacity(seq_len);
    let mut pos_h = Vec::with_capacity(seq_len);
    let mut pos_w = Vec::with_capacity(seq_len);

    let mut cursor = 0usize;
    let mut st_idx = 0i32;

    for (run_start, (llm_t, llm_h, llm_w, count)) in per_image_spans {
        // Text tokens before this image (includes `<|vision_start|>`).
        for _ in cursor..run_start {
            pos_t.push(st_idx);
            pos_h.push(st_idx);
            pos_w.push(st_idx);
            st_idx += 1;
        }

        // Image tokens: (t, h, w) in row-major order.
        let base = st_idx;
        for ti in 0..llm_t {
            for hi in 0..llm_h {
                for wi in 0..llm_w {
                    pos_t.push(base + ti as i32);
                    pos_h.push(base + hi as i32);
                    pos_w.push(base + wi as i32);
                }
            }
        }
        let max_extent = llm_t.max(llm_h).max(llm_w) as i32;
        st_idx = base + max_extent;
        cursor = run_start + count;
    }

    // Trailing text tokens after the last image (includes `<|vision_end|>`).
    for _ in cursor..seq_len {
        pos_t.push(st_idx);
        pos_h.push(st_idx);
        pos_w.push(st_idx);
        st_idx += 1;
    }

    debug_assert_eq!(pos_t.len(), seq_len);
    debug_assert_eq!(pos_h.len(), seq_len);
    debug_assert_eq!(pos_w.len(), seq_len);

    let mut flat = Vec::with_capacity(3 * seq_len);
    flat.extend_from_slice(&pos_t);
    flat.extend_from_slice(&pos_h);
    flat.extend_from_slice(&pos_w);
    MxArray::from_int32(&flat, &[3, 1, seq_len as i64])
}
