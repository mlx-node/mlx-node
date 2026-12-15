//! Image preprocessing, `<|image_pad|>` expansion, and 3D M-RoPE position IDs
//! matching HuggingFace `Qwen2VLImageProcessor` and `Qwen2_5_VLForConditionalGeneration`.

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use napi::bindgen_prelude::*;

use crate::array::MxArray;

use super::config::Qwen2_5VlVisionConfig;

/// Preprocessed still image ready for `Qwen2_5VlVisionModel::forward`.
pub struct ProcessedImage {
    /// Merge-grouped normalized patch tensor of shape
    /// `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]` (`Float32`).
    ///
    /// For default Qwen2.5-VL config (`patch_size=14, temporal_patch_size=2`):
    /// shape is `[grid_h * grid_w, 1176]` with inner layout `(C=3, T=2, pH=14, pW=14)`
    /// matching Conv3d weight `[1280, 3, 2, 14, 14]`.
    pub pixel_values: MxArray,
    /// Patch grid dimensions `[grid_t, grid_h, grid_w]` (`grid_t = 1` for still images).
    pub grid_thw: [i32; 3],
    /// Number of merged language-space vision tokens `(grid_h / merge) * (grid_w / merge)`.
    pub num_merged_tokens: usize,
}

/// Exact Qwen2.5-VL `smart_resize`: rounds `(height, width)` to multiples of `factor`
/// (default `patch_size * spatial_merge_size = 28`) while keeping total pixels in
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

/// Preprocess a condition image into Qwen2.5-VL merge-grouped patch tensors.
///
/// Steps (exact match to `Qwen2VLImageProcessor`):
/// 1. `smart_resize` to multiples of `patch_size * spatial_merge_size` (28).
/// 2. Convert to RGB8 and resize with bicubic (`FilterType::CatmullRom`).
/// 3. Rescale `/ 255.0` and normalize `(c - mean[c]) / std[c]`.
/// 4. Duplicate frame along `temporal_patch_size` (2) and extract patches in
///    `(grid_t=1, grid_h/merge, grid_w/merge, merge_h, merge_w, C=3, temporal_patch, patch_h, patch_w)`
///    order, flattened to `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]`.
pub fn preprocess_condition_image(
    img: &DynamicImage,
    cfg: &Qwen2_5VlVisionConfig,
) -> Result<ProcessedImage> {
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

    let (orig_w, orig_h) = img.dimensions();
    let (h_bar, w_bar) = smart_resize(
        orig_h,
        orig_w,
        cfg.resize_factor(),
        cfg.min_pixels,
        cfg.max_pixels,
    )?;

    let owned_rgb: image::RgbImage;
    let rgb: &image::RgbImage = match img {
        DynamicImage::ImageRgb8(rgb_buf) if orig_w == w_bar && orig_h == h_bar => rgb_buf,
        DynamicImage::ImageRgb8(rgb_buf) => {
            owned_rgb = image::imageops::resize(rgb_buf, w_bar, h_bar, FilterType::CatmullRom);
            &owned_rgb
        }
        other => {
            let rgb_buf = other.to_rgb8();
            owned_rgb = if orig_w == w_bar && orig_h == h_bar {
                rgb_buf
            } else {
                image::imageops::resize(&rgb_buf, w_bar, h_bar, FilterType::CatmullRom)
            };
            &owned_rgb
        }
    };

    // Precompute per-channel u8 -> normalized f32 LUT (exact scalar arithmetic).
    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        let mean = cfg.image_mean[c];
        let std = cfg.image_std[c];
        for (i, slot) in lut[c].iter_mut().enumerate() {
            *slot = ((i as f32) / 255.0 - mean) / std;
        }
    }

    let height = h_bar as usize;
    let width = w_bar as usize;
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
/// `Qwen2_5_VLForConditionalGeneration.get_rope_index` for batch=1.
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

    // If `vision_start_id` is used in the sequence, validate that every image run preceded
    // by a token (when each image has its own run) does not silently drift in count.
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

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_smart_resize_standard_and_bounds() {
        // 384x384 -> rounds to 14*28 = 392x392
        assert_eq!(
            smart_resize(384, 384, 28, 3136, 12_845_056).unwrap(),
            (392, 392)
        );
        // 384x512 -> 392x504
        assert_eq!(
            smart_resize(384, 512, 28, 3136, 12_845_056).unwrap(),
            (392, 504)
        );
        // Already exact multiple of 28
        assert_eq!(
            smart_resize(280, 560, 28, 3136, 12_845_056).unwrap(),
            (280, 560)
        );

        // Exceeds max_pixels -> shrinks to fit within max_pixels as multiples of 28
        let (h, w) = smart_resize(4000, 4000, 28, 3136, 1_000_000).unwrap();
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h as u64) * (w as u64) <= 1_000_000);

        // Below min_pixels -> grows to meet min_pixels as multiples of 28
        let (h, w) = smart_resize(28, 28, 28, 3136, 12_845_056).unwrap();
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h as u64) * (w as u64) >= 3136);
        assert_eq!((h, w), (56, 56));
    }

    #[test]
    fn test_preprocess_condition_image_shape_and_temporal_duplication() {
        let cfg = Qwen2_5VlVisionConfig::default();
        // 56x84 image (exact multiples of 28 -> grid_h=4, grid_w=6 -> 24 patches, 6 merged tokens)
        let mut img = RgbImage::new(84, 56);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([(x * 3) as u8, (y * 4) as u8, ((x + y) % 256) as u8]);
        }
        let processed = preprocess_condition_image(&DynamicImage::ImageRgb8(img), &cfg).unwrap();
        assert_eq!(processed.grid_thw, [1, 4, 6]);
        assert_eq!(processed.num_merged_tokens, 6);
        let shape = processed.pixel_values.shape().unwrap();
        assert_eq!(shape.as_ref(), &[24, 1176]);

        // Verify temporal slice 0 and temporal slice 1 are identical for every channel & patch.
        let vals = processed.pixel_values.to_float32().unwrap();
        let patch_area = 14 * 14;
        for p in 0..24 {
            let base = p * 1176;
            for c in 0..3 {
                let c_off = base + c * 2 * patch_area;
                let t0 = &vals[c_off..c_off + patch_area];
                let t1 = &vals[c_off + patch_area..c_off + 2 * patch_area];
                assert_eq!(t0, t1, "temporal slices differ at patch {p}, channel {c}");
            }
        }
    }

    #[test]
    fn test_expand_image_tokens_multiple_images() {
        let vs = 151_652u32;
        let ve = 151_653u32;
        let img = 151_655u32;
        let ids = vec![10, vs, img, ve, 20, vs, img, ve, 30];
        let grids = vec![[1, 4, 6], [1, 2, 4]]; // merged: 2*3=6 and 1*2=2
        let expanded = expand_image_tokens(&ids, &grids, img, 2).unwrap();
        assert_eq!(
            expanded,
            vec![
                10, vs, img, img, img, img, img, img, ve, 20, vs, img, img, ve, 30
            ]
        );
        // Idempotent when already expanded.
        let expanded_again = expand_image_tokens(&expanded, &grids, img, 2).unwrap();
        assert_eq!(expanded_again, expanded);
    }

    #[test]
    fn test_compute_mrope_position_ids_single_and_multi_image() {
        let vs = 151_652u32;
        let ve = 151_653u32;
        let img = 151_655u32;
        // [tok0, vs, img x 6 (llm_h=2, llm_w=3), ve, tok1]
        let ids = vec![10, vs, img, img, img, img, img, img, ve, 20];
        let grids = vec![[1, 4, 6]];
        let pos = compute_mrope_position_ids(&ids, &grids, vs, img, 2).unwrap();
        assert_eq!(pos.shape().unwrap().as_ref(), &[3, 1, 10]);

        let data = pos.to_int32().unwrap();
        let t = &data[0..10];
        let h = &data[10..20];
        let w = &data[20..30];

        // Prefix: tok0=0, vs=1 -> image starts at base=2
        // Image (h=2, w=3):
        //   t: [2, 2, 2, 2, 2, 2]
        //   h: [2, 2, 2, 3, 3, 3]
        //   w: [2, 3, 4, 2, 3, 4]
        // Next st_idx = 2 + max(1, 2, 3) = 5 -> ve=5, tok1=6
        assert_eq!(t, &[0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(h, &[0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(w, &[0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
    }
}
