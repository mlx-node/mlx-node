/// Image processing shared by Qwen VLMs
///
/// Handles image preprocessing including smart resizing, normalization,
/// and patch extraction. Adapted from PaddleOCR-VL processing module
/// with model-specific resize budgets.
use crate::vision::processing::{
    ImageProcessorConfig, ProcessedImage, ProcessedImages, aggregate_processed_images,
    extract_image_patches, smart_resize,
};
use image::ImageReader;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, RgbImage};
use napi::bindgen_prelude::*;
use std::io::Cursor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QwenImageGeometry {
    resized_height: usize,
    resized_width: usize,
    grid_t: i32,
    grid_h: i32,
    grid_w: i32,
}

/// Compute the merged language-token count for one Qwen vision grid.
///
/// Both the non-mutating capacity planner and the real image-processing path
/// use this helper so pre-SSE prompt sizing cannot drift from the number of
/// image embeddings produced during prefill.
pub(crate) fn merged_image_token_count(
    grid_t: i32,
    grid_h: i32,
    grid_w: i32,
    spatial_merge_size: i32,
) -> Result<usize> {
    if spatial_merge_size <= 0 {
        return Err(Error::from_reason(format!(
            "spatial_merge_size must be positive, got {spatial_merge_size}"
        )));
    }
    if grid_t < 0 || grid_h < 0 || grid_w < 0 {
        return Err(Error::from_reason(format!(
            "vision grid dimensions must be non-negative, got [{grid_t}, {grid_h}, {grid_w}]"
        )));
    }

    let patches = i64::from(grid_t)
        .checked_mul(i64::from(grid_h))
        .and_then(|n| n.checked_mul(i64::from(grid_w)))
        .ok_or_else(|| Error::from_reason("vision grid patch count overflow"))?;
    let merge = i64::from(spatial_merge_size);
    let merge_factor = merge
        .checked_mul(merge)
        .ok_or_else(|| Error::from_reason("spatial merge factor overflow"))?;
    usize::try_from(patches / merge_factor)
        .map_err(|_| Error::from_reason("merged image token count overflow"))
}

/// Qwen3.5-VL image processor configuration
pub(crate) fn qwen35_vl_processor_config() -> ImageProcessorConfig {
    ImageProcessorConfig {
        min_pixels: 147384,
        max_pixels: 2822400,
        patch_size: 16,
        temporal_patch_size: 2, // Qwen3.5-VL uses temporal_patch_size=2
        merge_size: 2,
        image_mean: vec![0.5, 0.5, 0.5],
        image_std: vec![0.5, 0.5, 0.5],
        do_rescale: true,
        do_normalize: true,
    }
}

/// Image processor for Qwen VLMs
///
/// Processes images into patches suitable for the vision encoder.
/// For images (not video), the temporal dimension is handled by
/// duplicating the frame (temporal_patch_size=2).
pub struct QwenImageProcessor {
    config: ImageProcessorConfig,
}

impl QwenImageProcessor {
    pub fn new(config: Option<ImageProcessorConfig>) -> Self {
        Self {
            config: config.unwrap_or_else(qwen35_vl_processor_config),
        }
    }

    /// Get the resize factor (patch_size * merge_size)
    fn resize_factor(&self) -> i32 {
        self.config.patch_size * self.config.merge_size
    }

    /// Process a single image from encoded bytes
    pub fn process_bytes(&self, data: &[u8]) -> Result<ProcessedImage> {
        let img = image::load_from_memory(data).map_err(|e| {
            crate::vision::validate::image_processing_error(format!("Failed to decode image: {e}"))
        })?;
        self.process_image(img)
    }

    /// Process multiple images from encoded bytes
    pub fn process_many(&self, images: &[&[u8]]) -> Result<ProcessedImages> {
        let processed: Vec<ProcessedImage> = images
            .iter()
            .map(|data| self.process_bytes(data))
            .collect::<Result<_>>()?;
        aggregate_processed_images(processed)
    }

    /// Process a single already-decoded [`DynamicImage`] without re-decoding raw bytes.
    pub(crate) fn process_dynamic_image(&self, img: DynamicImage) -> Result<ProcessedImage> {
        self.process_image(img)
    }

    /// Process multiple images, reusing already-decoded [`DynamicImage`]s when
    /// present and falling back to decoding raw bytes when `None`.
    pub(crate) fn process_many_with_decoded<'a>(
        &self,
        images: impl IntoIterator<Item = (&'a [u8], Option<DynamicImage>)>,
    ) -> Result<ProcessedImages> {
        let processed: Vec<ProcessedImage> = images
            .into_iter()
            .map(|(raw, decoded)| match decoded {
                Some(img) => self.process_dynamic_image(img),
                None => self.process_bytes(raw),
            })
            .collect::<Result<_>>()?;
        aggregate_processed_images(processed)
    }

    /// Plan the exact merged language-token count for each encoded image
    /// without decoding pixels into f32 patches or allocating any MLX arrays.
    ///
    /// Capacity preflight only depends on encoded dimensions, smart-resize
    /// policy, patch size, and the model's spatial merge size. Inspecting image
    /// dimensions through `ImageReader::into_dimensions` avoids the transient
    /// RGB/f32 tensors created by [`Self::process_bytes`] while sharing the same
    /// geometry helper as the real processing path.
    pub(crate) fn plan_merged_token_counts(
        &self,
        images: &[&[u8]],
        spatial_merge_size: i32,
    ) -> Result<Vec<usize>> {
        self.plan_grids_and_token_counts(images, spatial_merge_size)
            .map(|(_, counts)| counts)
    }

    /// Plan both `[grid_t, grid_h, grid_w]` and merged language-token counts
    /// directly from pre-validated `(width, height)` image dimensions without
    /// re-parsing encoded image headers.
    pub(crate) fn plan_grids_and_token_counts_from_dimensions(
        &self,
        dims: &[(u32, u32)],
        spatial_merge_size: i32,
    ) -> Result<(Vec<[i32; 3]>, Vec<usize>)> {
        let mut grids = Vec::with_capacity(dims.len());
        let mut counts = Vec::with_capacity(dims.len());
        for &(width, height) in dims {
            let geometry = self.plan_geometry(width, height)?;
            let count = merged_image_token_count(
                geometry.grid_t,
                geometry.grid_h,
                geometry.grid_w,
                spatial_merge_size,
            )?;
            grids.push([geometry.grid_t, geometry.grid_h, geometry.grid_w]);
            counts.push(count);
        }
        Ok((grids, counts))
    }

    /// Plan both `[grid_t, grid_h, grid_w]` and merged language-token counts
    /// for each encoded image from image headers alone (no pixel decoding, no
    /// resizing, no MLX array allocation).
    pub fn plan_grids_and_token_counts(
        &self,
        images: &[&[u8]],
        spatial_merge_size: i32,
    ) -> Result<(Vec<[i32; 3]>, Vec<usize>)> {
        let mut dims = Vec::with_capacity(images.len());
        for data in images {
            let reader = ImageReader::new(Cursor::new(*data))
                .with_guessed_format()
                .map_err(|e| {
                    crate::vision::validate::image_processing_error(format!(
                        "Failed to inspect image format: {e}"
                    ))
                })?;
            let (width, height) = reader.into_dimensions().map_err(|e| {
                crate::vision::validate::image_processing_error(format!(
                    "Failed to inspect image dimensions: {e}"
                ))
            })?;
            dims.push((width, height));
        }
        self.plan_grids_and_token_counts_from_dimensions(&dims, spatial_merge_size)
    }

    fn plan_geometry(&self, orig_width: u32, orig_height: u32) -> Result<QwenImageGeometry> {
        // Smart resize to maintain aspect ratio within pixel bounds. This is
        // the single geometry source used by both planning and processing.
        let (new_height, new_width) = smart_resize(
            orig_height as i32,
            orig_width as i32,
            self.resize_factor(),
            self.config.min_pixels,
            self.config.max_pixels,
        )?;
        let patch_size = self.config.patch_size;
        Ok(QwenImageGeometry {
            resized_height: new_height as usize,
            resized_width: new_width as usize,
            grid_t: 1,
            grid_h: new_height / patch_size,
            grid_w: new_width / patch_size,
        })
    }

    /// Plan the `[grid_t, grid_h, grid_w]` vision grid dimensions for an image
    /// without resizing pixels or allocating any MLX arrays.
    pub(crate) fn plan_grid_thw(&self, orig_width: u32, orig_height: u32) -> Result<[i32; 3]> {
        let geometry = self.plan_geometry(orig_width, orig_height)?;
        Ok([geometry.grid_t, geometry.grid_h, geometry.grid_w])
    }

    /// Process a single already-decoded RGB image without re-encoding.
    #[allow(dead_code)]
    pub(crate) fn process_rgb_image(&self, img: &RgbImage) -> Result<ProcessedImage> {
        let (orig_width, orig_height) = img.dimensions();
        let geometry = self.plan_geometry(orig_width, orig_height)?;
        let rgb_img = image::imageops::resize(
            img,
            geometry.resized_width as u32,
            geometry.resized_height as u32,
            FilterType::CatmullRom,
        );
        self.process_resized_rgb(&rgb_img, geometry)
    }

    /// Process multiple already-decoded RGB images without re-encoding.
    #[allow(dead_code)]
    pub(crate) fn process_many_rgb(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        let processed: Vec<ProcessedImage> = images
            .iter()
            .map(|img| self.process_rgb_image(img))
            .collect::<Result<_>>()?;
        aggregate_processed_images(processed)
    }

    /// Internal: Process a loaded image
    fn process_image(&self, img: DynamicImage) -> Result<ProcessedImage> {
        let (orig_width, orig_height) = img.dimensions();

        let geometry = self.plan_geometry(orig_width, orig_height)?;
        let new_height = geometry.resized_height;
        let new_width = geometry.resized_width;

        let resized = img.resize_exact(new_width as u32, new_height as u32, FilterType::CatmullRom);
        let rgb_img: RgbImage = resized.to_rgb8();
        self.process_resized_rgb(&rgb_img, geometry)
    }

    fn process_resized_rgb(
        &self,
        rgb_img: &RgbImage,
        _geometry: QwenImageGeometry,
    ) -> Result<ProcessedImage> {
        extract_image_patches(rgb_img, &self.config)
    }
}

#[cfg(test)]
mod tests {
    use super::{ImageProcessorConfig, QwenImageProcessor};
    use crate::models::gemma4::image_processor::Gemma4ImageProcessor;
    use image::{DynamicImage, ImageFormat, RgbImage};
    use std::io::Cursor;

    // Valid 1x1 GIF89a image with a two-entry global color table.
    const ONE_PIXEL_GIF: &[u8] = &[
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xff, 0xff, 0xff, 0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3b,
    ];

    #[test]
    fn qwen35_and_gemma4_processors_accept_gif_bytes() {
        let qwen = QwenImageProcessor::new(Some(ImageProcessorConfig {
            min_pixels: 16 * 16,
            max_pixels: 16 * 16,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 1,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            do_rescale: true,
            do_normalize: true,
        }));
        let qwen_image = qwen
            .process_bytes(ONE_PIXEL_GIF)
            .expect("Qwen3.5 GIF decode");
        assert_eq!(qwen_image.image_grid_thw(), vec![1, 1, 1]);

        let gemma = Gemma4ImageProcessor::new(1, 1, 1);
        let gemma_image = gemma
            .process_bytes(ONE_PIXEL_GIF)
            .expect("Gemma4 GIF decode");
        assert_eq!(gemma_image.num_soft_tokens, 1);
    }

    fn png(width: u32, height: u32) -> Vec<u8> {
        let image = DynamicImage::ImageRgb8(RgbImage::new(width, height));
        let mut encoded = Cursor::new(Vec::new());
        image
            .write_to(&mut encoded, ImageFormat::Png)
            .expect("encode test PNG");
        encoded.into_inner()
    }

    #[test]
    fn cpu_geometry_plan_matches_real_processing_grids() {
        let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
            min_pixels: 32 * 32,
            max_pixels: 64 * 64,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            do_rescale: true,
            do_normalize: true,
        }));
        let wide = png(64, 32);
        let square = png(32, 32);
        let planned = processor
            .plan_merged_token_counts(&[&wide, &square], 2)
            .expect("plan image tokens");

        let wide_processed = processor.process_bytes(&wide).expect("process wide image");
        let square_processed = processor
            .process_bytes(&square)
            .expect("process square image");

        assert_eq!(wide_processed.image_grid_thw(), vec![1, 2, 4]);
        assert_eq!(square_processed.image_grid_thw(), vec![1, 2, 2]);
        assert_eq!(planned, vec![2, 1]);
    }

    #[test]
    fn process_rgb_matches_encoded_png() {
        let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
            min_pixels: 32 * 32,
            max_pixels: 64 * 64,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            do_rescale: true,
            do_normalize: true,
        }));
        let mut rgb = RgbImage::new(64, 32);
        for (x, y, p) in rgb.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 3) as u8, (y * 7) as u8, ((x + y) * 5) as u8]);
        }
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(rgb.clone())
            .write_to(&mut encoded, ImageFormat::Png)
            .expect("encode PNG");
        let from_png = processor
            .process_bytes(&encoded.into_inner())
            .expect("process PNG");
        let from_rgb = processor.process_rgb_image(&rgb).expect("process RGB");

        assert_eq!(from_png.image_grid_thw(), from_rgb.image_grid_thw());
        assert_eq!(
            from_png.pixel_values().to_float32().unwrap().as_ref(),
            from_rgb.pixel_values().to_float32().unwrap().as_ref()
        );

        let batch = processor
            .process_many_rgb(&[rgb.clone(), rgb])
            .expect("process many RGB");
        assert_eq!(
            batch.grid_thw().to_int32().unwrap().as_ref(),
            &[1, 2, 4, 1, 2, 4]
        );
    }

    #[test]
    fn plan_grid_thw_matches_process_rgb_image() -> napi::Result<()> {
        let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
            min_pixels: 32 * 32,
            max_pixels: 64 * 64,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            do_rescale: true,
            do_normalize: true,
        }));
        let rgb = RgbImage::new(64, 32);
        let planned = processor.plan_grid_thw(rgb.width(), rgb.height())?;
        let processed = processor.process_rgb_image(&rgb)?;
        assert_eq!(planned.as_slice(), processed.image_grid_thw().as_slice());
        Ok(())
    }
}
