//! Shared Image Processing for Vision-Language Models
//!
//! Handles smart resizing, normalization, patch extraction, and batch
//! aggregation for Qwen VLMs and PaddleOCR-VL.

use crate::array::MxArray;
use image::RgbImage;
use napi::bindgen_prelude::*;

/// Smart resize that maintains aspect ratio within pixel bounds (internal)
pub fn smart_resize(
    height: i32,
    width: i32,
    factor: i32,
    min_pixels: i32,
    max_pixels: i32,
) -> Result<(i32, i32)> {
    // Validate inputs to prevent division by zero
    if height <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("height must be positive, got {}", height),
        ));
    }
    if width <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("width must be positive, got {}", width),
        ));
    }
    if factor <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("factor must be positive, got {}", factor),
        ));
    }

    let mut h = height;
    let mut w = width;

    // Ensure minimum dimensions
    if h < factor {
        w = (w * factor) / h;
        h = factor;
    }
    if w < factor {
        h = (h * factor) / w;
        w = factor;
    }

    // Check aspect ratio
    let aspect = (h.max(w) as f64) / (h.min(w) as f64);
    if aspect > 200.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "Absolute aspect ratio must be smaller than 200, got {:.1}",
                aspect
            ),
        ));
    }

    // Round to factor
    let mut h_bar = ((h as f64 / factor as f64).round() * factor as f64) as i32;
    let mut w_bar = ((w as f64 / factor as f64).round() * factor as f64) as i32;

    // Adjust to fit within pixel bounds
    let total_pixels = h_bar * w_bar;

    if total_pixels > max_pixels {
        let beta = ((h as f64 * w as f64) / max_pixels as f64).sqrt();
        h_bar = ((h as f64 / beta / factor as f64).floor() * factor as f64) as i32;
        w_bar = ((w as f64 / beta / factor as f64).floor() * factor as f64) as i32;

        // Guard against zero-sized output when max_pixels is too small
        if h_bar <= 0 || w_bar <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Invalid resize dimensions [{}, {}]: maxPixels ({}) may be too small for factor ({}). Minimum maxPixels should be {}.",
                    h_bar,
                    w_bar,
                    max_pixels,
                    factor,
                    factor * factor
                ),
            ));
        }
    } else if total_pixels < min_pixels {
        let beta = (min_pixels as f64 / (h as f64 * w as f64)).sqrt();
        h_bar = ((h as f64 * beta / factor as f64).ceil() * factor as f64) as i32;
        w_bar = ((w as f64 * beta / factor as f64).ceil() * factor as f64) as i32;
    }

    Ok((h_bar, w_bar))
}

/// Image processing configuration (internal)
#[derive(Debug, Clone)]
pub struct ImageProcessorConfig {
    pub min_pixels: i32,
    pub max_pixels: i32,
    pub patch_size: i32,
    pub temporal_patch_size: i32,
    pub merge_size: i32,
    pub image_mean: Vec<f64>,
    pub image_std: Vec<f64>,
    pub do_rescale: bool,
    pub do_normalize: bool,
}

impl Default for ImageProcessorConfig {
    fn default() -> Self {
        Self {
            min_pixels: 147384,
            max_pixels: 2822400,
            patch_size: 14,
            temporal_patch_size: 1,
            merge_size: 2,
            image_mean: vec![0.5, 0.5, 0.5],
            image_std: vec![0.5, 0.5, 0.5],
            do_rescale: true,
            do_normalize: true,
        }
    }
}

/// Processed single image output (internal)
pub struct ProcessedImage {
    /// Pixel values as MxArray [num_patches, channels, patch_h, patch_w]
    pixel_values: MxArray,
    /// Grid dimensions [t, h, w]
    image_grid_thw: Vec<i32>,
}

impl ProcessedImage {
    /// Create a new ProcessedImage
    pub fn new(pixel_values: MxArray, image_grid_thw: Vec<i32>) -> Self {
        Self {
            pixel_values,
            image_grid_thw,
        }
    }

    /// Get pixel values [num_patches, channels, patch_h, patch_w]
    pub fn pixel_values(&self) -> MxArray {
        self.pixel_values.clone()
    }

    /// Get grid dimensions [t, h, w]
    pub fn image_grid_thw(&self) -> Vec<i32> {
        self.image_grid_thw.clone()
    }
}

/// Aggregate individually processed images into a batched result.
///
/// Concatenates pixel values along axis 0 and builds the grid_thw array.
/// Shared by both PaddleOCR-VL and Qwen VLMs.
pub fn aggregate_processed_images(images: Vec<ProcessedImage>) -> Result<ProcessedImages> {
    if images.is_empty() {
        return Err(Error::new(Status::InvalidArg, "images cannot be empty"));
    }

    let num_images = images.len() as i64;
    let mut all_pixel_values: Vec<MxArray> = Vec::with_capacity(images.len());
    let mut all_grid_thw: Vec<i32> = Vec::with_capacity(images.len() * 3);
    let mut grids_thw_raw: Vec<[i32; 3]> = Vec::with_capacity(images.len());

    for processed in images {
        all_pixel_values.push(processed.pixel_values());
        let g = processed.image_grid_thw();
        all_grid_thw.extend_from_slice(&g);
        if g.len() == 3 {
            grids_thw_raw.push([g[0], g[1], g[2]]);
        }
    }

    let pixel_values = if all_pixel_values.len() == 1 {
        all_pixel_values.remove(0)
    } else {
        let refs: Vec<&MxArray> = all_pixel_values.iter().collect();
        MxArray::concatenate_many(refs, Some(0))?
    };

    let grid_thw = MxArray::from_int32(&all_grid_thw, &[num_images, 3])?;
    Ok(ProcessedImages::with_grids_raw(
        pixel_values,
        grid_thw,
        grids_thw_raw,
    ))
}

/// Processed multiple images output (internal)
///
/// Used internally by VLM models to pass batch-processed image data.
pub struct ProcessedImages {
    /// Pixel values as MxArray [total_patches, channels, patch_h, patch_w]
    pixel_values: MxArray,
    /// Grid dimensions [num_images, 3] with [t, h, w] per image
    grid_thw: MxArray,
    /// CPU-side `[t, h, w]` grids per image populated at construction time
    /// without GPU readback, when available.
    grids_thw_raw: Vec<[i32; 3]>,
}

impl ProcessedImages {
    /// Create a new ProcessedImages
    pub fn new(pixel_values: MxArray, grid_thw: MxArray) -> Self {
        Self {
            pixel_values,
            grid_thw,
            grids_thw_raw: Vec::new(),
        }
    }

    /// Create a new ProcessedImages carrying CPU-side `[t, h, w]` grid
    /// metadata so downstream callers avoid redundant `grid_thw.to_int32()`
    /// GPU syncs.
    pub fn with_grids_raw(
        pixel_values: MxArray,
        grid_thw: MxArray,
        grids_thw_raw: Vec<[i32; 3]>,
    ) -> Self {
        Self {
            pixel_values,
            grid_thw,
            grids_thw_raw,
        }
    }

    /// Get pixel values [total_patches, C, patch_h, patch_w]
    pub fn pixel_values(&self) -> MxArray {
        self.pixel_values.clone()
    }

    /// Get grid dimensions [num_images, 3]
    pub fn grid_thw(&self) -> MxArray {
        self.grid_thw.clone()
    }

    /// Get CPU-side `[t, h, w]` grid dimensions per image (empty if
    /// constructed via [`Self::new`] without CPU grid metadata).
    pub fn grids_thw_raw(&self) -> &[[i32; 3]] {
        &self.grids_thw_raw
    }
}

/// Normalize a resized RGB image into a contiguous `Vec<f32>` laid out in
/// `[num_patches, 3, patch_h, patch_w]` order along with `[grid_t, grid_h, grid_w]`
/// and `patch_size`.
///
/// Pure CPU helper (no MLX FFI calls), safe to run across worker threads via
/// `std::thread::scope`.
pub(crate) fn extract_image_patches_raw(
    rgb_img: &RgbImage,
    config: &ImageProcessorConfig,
) -> Result<(Vec<f32>, [i32; 3], usize)> {
    let patch_size = usize::try_from(config.patch_size).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("patch_size must be positive, got {}", config.patch_size),
        )
    })?;
    if patch_size == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "patch_size must be positive, got 0",
        ));
    }

    let (width_u32, height_u32) = rgb_img.dimensions();
    let (height, width) = (height_u32 as usize, width_u32 as usize);
    let channels = 3usize;

    let mean: [f32; 3] = if config.do_normalize {
        if config.image_mean.len() < channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "image_mean must have at least {channels} elements, got {}",
                    config.image_mean.len()
                ),
            ));
        }
        [
            config.image_mean[0] as f32,
            config.image_mean[1] as f32,
            config.image_mean[2] as f32,
        ]
    } else {
        [0.0; 3]
    };
    let std: [f32; 3] = if config.do_normalize {
        if config.image_std.len() < channels {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "image_std must have at least {channels} elements, got {}",
                    config.image_std.len()
                ),
            ));
        }
        [
            config.image_std[0] as f32,
            config.image_std[1] as f32,
            config.image_std[2] as f32,
        ]
    } else {
        [1.0; 3]
    };

    // Precompute per-channel u8 -> f32 normalization LUT using the exact same
    // floating-point operations as the scalar formula (100% bit-identical).
    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..channels {
        for (i, slot) in lut[c].iter_mut().enumerate() {
            let mut value = i as f32;
            if config.do_rescale {
                value /= 255.0;
            }
            if config.do_normalize {
                value = (value - mean[c]) / std[c];
            }
            *slot = value;
        }
    }

    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let grid_t = 1usize;
    let num_patches = grid_t * grid_h * grid_w;
    let patch_area = patch_size * patch_size;
    let patch_elems = channels * patch_area;

    // Extract normalized patches directly in [num_patches, C, patch_h, patch_w] order
    // by indexing raw interleaved RGB bytes once per pixel and writing all 3 channel planes.
    let mut patch_data: Vec<f32> = vec![0.0f32; num_patches * patch_elems];
    let raw = rgb_img.as_raw();
    let row_stride = width * channels;
    let [lut_r, lut_g, lut_b] = lut;

    let mut patch_iter = patch_data.chunks_exact_mut(patch_elems);
    for ph in 0..grid_h {
        let y_base = ph * patch_size;
        for pw in 0..grid_w {
            let x_base = pw * patch_size;
            let Some(dst) = patch_iter.next() else {
                break;
            };
            let (dst_r, rest) = dst.split_at_mut(patch_area);
            let (dst_g, dst_b) = rest.split_at_mut(patch_area);
            for py in 0..patch_size {
                let row_off = (y_base + py) * row_stride + x_base * channels;
                let src_row = &raw[row_off..row_off + patch_size * channels];
                let dst_off = py * patch_size;
                let dr = &mut dst_r[dst_off..dst_off + patch_size];
                let dg = &mut dst_g[dst_off..dst_off + patch_size];
                let db = &mut dst_b[dst_off..dst_off + patch_size];
                for px in 0..patch_size {
                    let s = px * 3;
                    dr[px] = lut_r[src_row[s] as usize];
                    dg[px] = lut_g[src_row[s + 1] as usize];
                    db[px] = lut_b[src_row[s + 2] as usize];
                }
            }
        }
    }

    Ok((
        patch_data,
        [grid_t as i32, grid_h as i32, grid_w as i32],
        patch_size,
    ))
}

/// Normalize a resized RGB image and pack pixels into `[num_patches, 3, patch_h, patch_w]`
/// with `grid_thw = [1, grid_h, grid_w]`.
///
/// Shared by both PaddleOCR-VL and Qwen VLM image processors.
pub fn extract_image_patches(
    rgb_img: &RgbImage,
    config: &ImageProcessorConfig,
) -> Result<ProcessedImage> {
    let (patch_data, grid, patch_size) = extract_image_patches_raw(rgb_img, config)?;
    let num_patches = (grid[0] as usize) * (grid[1] as usize) * (grid[2] as usize);
    let pixel_values = MxArray::from_float32(
        &patch_data,
        &[num_patches as i64, 3, patch_size as i64, patch_size as i64],
    )?;

    Ok(ProcessedImage::new(pixel_values, grid.to_vec()))
}
