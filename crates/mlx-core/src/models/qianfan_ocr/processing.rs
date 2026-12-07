//! Image Processing for Qianfan-OCR (InternVL Dynamic Tiling)
//!
//! InternVL uses a "dynamic tiling" approach: instead of resizing images to a
//! single fixed size, it splits images into 1-12 tiles of 448x448 plus an
//! optional thumbnail, allowing the model to handle various resolutions and
//! aspect ratios.
//!
//! Pipeline:
//! 1. Find the best (rows, cols) grid for the image's aspect ratio
//! 2. Resize image to (cols * 448, rows * 448)
//! 3. Split into rows * cols tiles of 448x448
//! 4. Optionally append a thumbnail (original resized to 448x448)
//! 5. Normalize each tile with ImageNet mean/std
//! 6. Stack into a single MxArray [num_tiles, 448, 448, 3] (NHWC for MLX)

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};
use crate::models::qianfan_ocr::config::QianfanOCRConfig;

// ============================================================================
// ProcessedImage
// ============================================================================

/// Result of processing a single image through dynamic tiling.
pub struct ProcessedImage {
    /// Pixel values as MxArray [num_tiles, 448, 448, 3] in bf16 (NHWC)
    pub pixel_values: MxArray,
    /// Total number of tiles (including thumbnail if added)
    pub num_tiles: u32,
}

// ============================================================================
// find_closest_aspect_ratio
// ============================================================================

/// Find the best (rows, cols) grid that matches the image's aspect ratio.
///
/// Enumerates all valid (rows, cols) pairs where `min_num <= rows*cols <= max_num`,
/// then picks the pair whose target ratio (cols/rows) is closest to the image's
/// aspect ratio. Ties are broken by preferring grids whose total pixel area is
/// closer to (but not less than half of) the original image area.
pub fn find_closest_aspect_ratio(
    aspect_ratio: f64,
    min_num: u32,
    max_num: u32,
    image_size: u32,
    orig_width: u32,
    orig_height: u32,
) -> (u32, u32) {
    // Collect all valid (rows, cols) pairs
    let mut target_ratios: Vec<(u32, u32)> = Vec::new();
    for n in min_num..=max_num {
        for i in 1..=n {
            for j in 1..=n {
                let product = i * j;
                if product >= min_num && product <= max_num {
                    // Deduplicate: only add if not already present
                    let pair = (i, j);
                    if !target_ratios.contains(&pair) {
                        target_ratios.push(pair);
                    }
                }
            }
        }
    }

    // Sort by total tiles (rows * cols) ascending for stable tie-breaking
    target_ratios.sort_by_key(|&(r, c)| r * c);

    let area = orig_width as f64 * orig_height as f64;
    let mut best_ratio = (1u32, 1u32);
    let mut best_ratio_diff = f64::INFINITY;

    for &(rows, cols) in &target_ratios {
        // Target aspect ratio: cols / rows (width_tiles / height_tiles)
        let target_aspect_ratio = cols as f64 / rows as f64;
        let ratio_diff = (aspect_ratio - target_aspect_ratio).abs();

        if ratio_diff < best_ratio_diff {
            best_ratio_diff = ratio_diff;
            best_ratio = (rows, cols);
        } else if (ratio_diff - best_ratio_diff).abs() < f64::EPSILON {
            // Tied — prefer grid whose area covers the original image
            let grid_area = rows as f64 * cols as f64 * (image_size as f64).powi(2);
            if area > 0.5 * grid_area {
                best_ratio = (rows, cols);
            }
        }
    }

    best_ratio
}

// ============================================================================
// dynamic_preprocess
// ============================================================================

/// Split an image into tiles using dynamic resolution tiling.
///
/// 1. Find best (rows, cols) grid for the image's aspect ratio
/// 2. Resize to (cols * image_size, rows * image_size)
/// 3. Split into rows * cols tiles of image_size x image_size
/// 4. If `use_thumbnail` and more than 1 tile, append a thumbnail
pub fn dynamic_preprocess(
    image: &DynamicImage,
    min_num: u32,
    max_num: u32,
    image_size: u32,
    use_thumbnail: bool,
) -> Vec<DynamicImage> {
    let (orig_width, orig_height) = image.dimensions();
    let aspect_ratio = orig_width as f64 / orig_height as f64;

    let (rows, cols) = find_closest_aspect_ratio(
        aspect_ratio,
        min_num,
        max_num,
        image_size,
        orig_width,
        orig_height,
    );

    let target_width = cols * image_size;
    let target_height = rows * image_size;

    // Resize to target grid dimensions (bicubic / CatmullRom)
    let resized = image.resize_exact(target_width, target_height, FilterType::CatmullRom);

    // Split into tiles
    let mut tiles: Vec<DynamicImage> = Vec::with_capacity((rows * cols + 1) as usize);
    for row in 0..rows {
        for col in 0..cols {
            let x = col * image_size;
            let y = row * image_size;
            let tile = resized.crop_imm(x, y, image_size, image_size);
            tiles.push(tile);
        }
    }

    // Optionally append thumbnail
    if use_thumbnail && tiles.len() > 1 {
        let thumbnail = image.resize_exact(image_size, image_size, FilterType::CatmullRom);
        tiles.push(thumbnail);
    }

    tiles
}

// ============================================================================
// QianfanImageProcessor
// ============================================================================

/// Image processor for Qianfan-OCR using InternVL-style dynamic tiling.
pub struct QianfanImageProcessor {
    #[cfg(not(feature = "test-hooks"))]
    image_size: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub image_size: u32,
    #[cfg(not(feature = "test-hooks"))]
    min_dynamic_patch: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub min_dynamic_patch: u32,
    #[cfg(not(feature = "test-hooks"))]
    max_dynamic_patch: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub max_dynamic_patch: u32,
    dynamic_image_size: bool,
    #[cfg(not(feature = "test-hooks"))]
    use_thumbnail: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub use_thumbnail: bool,
    #[cfg(not(feature = "test-hooks"))]
    mean: [f32; 3],
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub mean: [f32; 3],
    #[cfg(not(feature = "test-hooks"))]
    std: [f32; 3],
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub std: [f32; 3],
}

impl QianfanImageProcessor {
    /// Create a new processor from model configuration.
    pub fn new(config: &QianfanOCRConfig) -> Self {
        Self {
            image_size: config.vision_config.image_size as u32,
            min_dynamic_patch: config.min_dynamic_patch as u32,
            max_dynamic_patch: config.max_dynamic_patch as u32,
            dynamic_image_size: config.dynamic_image_size,
            use_thumbnail: config.use_thumbnail,
            // ImageNet normalization constants
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }

    /// Process a single image from raw encoded bytes (PNG/JPEG/etc).
    ///
    /// Returns pixel values as [num_tiles, 448, 448, 3] in bf16 (NHWC format
    /// for MLX's vision encoder).
    pub fn process(&self, image_bytes: &[u8]) -> Result<ProcessedImage> {
        let img = image::load_from_memory(image_bytes).map_err(|e| {
            crate::vision::validate::image_processing_error(format!("Failed to decode image: {e}"))
        })?;

        let tiles = if self.dynamic_image_size {
            dynamic_preprocess(
                &img,
                self.min_dynamic_patch,
                self.max_dynamic_patch,
                self.image_size,
                self.use_thumbnail,
            )
        } else {
            // Static: single tile resized to image_size x image_size
            vec![img.resize_exact(
                self.image_size,
                self.image_size,
                image::imageops::FilterType::CatmullRom,
            )]
        };

        let num_tiles = tiles.len() as u32;
        let h = self.image_size as usize;
        let w = self.image_size as usize;
        let channels = 3usize;

        // Pre-allocate for all tiles in NHWC layout: [num_tiles, H, W, C]
        let mut pixel_data: Vec<f32> = Vec::with_capacity(num_tiles as usize * h * w * channels);

        for tile in &tiles {
            let rgb = tile.to_rgb8();
            for chunk in rgb.as_raw().chunks_exact(channels) {
                for (c, &byte) in chunk.iter().enumerate() {
                    // Rescale to [0, 1] then normalize with ImageNet stats
                    let value = byte as f32 / 255.0;
                    let normalized = (value - self.mean[c]) / self.std[c];
                    pixel_data.push(normalized);
                }
            }
        }

        // Create MxArray [num_tiles, H, W, C] — NHWC for MLX vision encoder
        let pixel_values = MxArray::from_float32(
            &pixel_data,
            &[num_tiles as i64, h as i64, w as i64, channels as i64],
        )?;

        // Convert to bf16 for inference
        let pixel_values = pixel_values.astype(DType::BFloat16)?;

        Ok(ProcessedImage {
            pixel_values,
            num_tiles,
        })
    }

    /// Process multiple images from raw encoded bytes.
    pub fn process_many(&self, images: &[&[u8]]) -> Result<Vec<ProcessedImage>> {
        images.iter().map(|data| self.process(data)).collect()
    }
}
