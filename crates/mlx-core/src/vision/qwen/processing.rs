/// Image processing shared by Qwen VLMs
///
/// Handles image preprocessing including smart resizing, normalization,
/// and patch extraction. Adapted from PaddleOCR-VL processing module
/// with model-specific resize budgets.
use crate::array::MxArray;
use crate::vision::processing::{
    ImageProcessorConfig, ProcessedImage, ProcessedImages, aggregate_processed_images,
    extract_image_patches, extract_image_patches_raw, smart_resize,
};
use image::ImageReader;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, RgbImage};
use napi::bindgen_prelude::*;
use std::io::Cursor;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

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
#[derive(Clone)]
pub struct QwenImageProcessor {
    config: ImageProcessorConfig,
}

impl QwenImageProcessor {
    pub fn new(config: Option<ImageProcessorConfig>) -> Self {
        Self {
            config: config.unwrap_or_else(qwen35_vl_processor_config),
        }
    }

    /// Return a cloned processor with `max_pixels` capped to `max_pixels`
    /// (clamped into `[min_pixels, self.config.max_pixels]`) when `Some(cap)`
    /// with `cap > 0`.
    pub fn with_max_pixels(&self, max_pixels: Option<u32>) -> Self {
        let mut cfg = self.config.clone();
        if let Some(cap) = max_pixels
            && cap > 0
        {
            let cap_i32 = i32::try_from(cap).unwrap_or(i32::MAX);
            cfg.max_pixels = cfg.max_pixels.min(cap_i32).max(cfg.min_pixels);
        }
        Self { config: cfg }
    }

    /// Patch size configured for this processor (e.g. `16`).
    #[inline]
    pub(crate) fn patch_size(&self) -> i32 {
        self.config.patch_size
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
        self.process_many_with_decoded_impl(images.iter().map(|&data| (data, None)))
    }

    /// Process multiple images, reusing already-decoded [`DynamicImage`]s when
    /// present and falling back to decoding raw bytes when `None`.
    ///
    /// For multi-image batches (`len > 1`), decode, `CatmullRom` resize, and
    /// LUT-normalized patch extraction run in parallel on CPU via
    /// `std::thread::scope` (capped at `min(len, available_parallelism, 4)`).
    /// When items require raw-byte decoding (`None`, e.g. [`Self::process_many`]),
    /// worker concurrency is further bounded by header-probed peak per-worker
    /// decode + `imageops::resize` RAM (`src_w * src_h * max_bpp` plus, when
    /// resized, `src_w * dst_h * 16` for `vertical_sample`'s `Rgba32FImage`
    /// intermediate and `dst_w * dst_h * max_bpp` for the resized output; `4 Bpp`
    /// for 8-bit/JPEG/GIF/WebP and 16-bit grayscale/gray-alpha PNGs, `8 Bpp` for
    /// 16-bit RGB/RGBA PNGs; `<= 128 MiB` concurrent RAM) so typical edit batches
    /// (e.g. 1024²) fan out across up to 4 cores while large / 16-bit images and
    /// unreadable headers stay within budget or fall back cleanly to sequential
    /// execution. In all cases, extracted patches concatenate into a single
    /// `MxArray::from_float32` + `MxArray::from_int32` with CPU `grids_thw_raw`.
    /// Single-image batches run inline with zero thread spawn overhead.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn process_many_with_decoded<'a>(
        &self,
        images: impl IntoIterator<Item = (&'a [u8], Option<DynamicImage>)>,
    ) -> Result<ProcessedImages> {
        self.process_many_with_decoded_impl(images)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn process_many_with_decoded<'a>(
        &self,
        images: impl IntoIterator<Item = (&'a [u8], Option<DynamicImage>)>,
    ) -> Result<ProcessedImages> {
        self.process_many_with_decoded_impl(images)
    }

    fn process_many_with_decoded_impl<'a>(
        &self,
        images: impl IntoIterator<Item = (&'a [u8], Option<DynamicImage>)>,
    ) -> Result<ProcessedImages> {
        let mut items: Vec<(&'a [u8], Option<DynamicImage>)> = images.into_iter().collect();
        if items.is_empty() {
            return Err(Error::new(Status::InvalidArg, "images cannot be empty"));
        }
        if items.len() == 1 {
            let (raw, decoded) = items.remove(0);
            let single = self.process_one_raw(raw, decoded)?;
            return build_processed_images_from_raw(vec![single]);
        }

        let num_images = items.len();
        let hw_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MAX_PARALLEL_DECODE_WORKERS)
            .min(num_images);

        // Pre-decoded batches already live in host RAM under the caller's own
        // memory budget. For raw-byte decode batches (`decoded = None`, e.g.
        // `process_many`), cap concurrent decode workers using fast header
        // dimension/bit-depth probes plus planned resize workspace (`Rgba32FImage`
        // vertical intermediate + resized output when dimensions change) so peak
        // simultaneous worker RAM stays bounded within 128 MiB.
        let all_predecoded = items.iter().all(|(_, decoded)| decoded.is_some());
        let max_workers = if all_predecoded {
            hw_workers
        } else {
            self.parallel_raw_decode_workers(
                items
                    .iter()
                    .filter_map(|(raw, decoded)| decoded.is_none().then_some(*raw)),
                hw_workers,
            )
        };

        if max_workers <= 1 {
            let mut raw_results = Vec::with_capacity(num_images);
            for (raw, decoded) in items {
                raw_results.push(self.process_one_raw(raw, decoded)?);
            }
            return build_processed_images_from_raw(raw_results);
        }

        type RawPatchTuple = (Vec<f32>, [i32; 3], usize);

        // Pop items strictly in ascending index order (`0..num_images`) so if
        // worker B fails at index `j` and sets `failed`, every lower index `< j`
        // has already been claimed and will finish — preserving deterministic
        // lowest-index error propagation matching sequential execution.
        let queue = Mutex::new(items.into_iter().enumerate());
        let failed = AtomicBool::new(false);

        let worker = || -> Result<Vec<(usize, Result<RawPatchTuple>)>> {
            let mut local = Vec::new();
            loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let next_item = {
                    let mut guard = queue.lock().map_err(|_| {
                        Error::from_reason("vision image processing queue lock poisoned")
                    })?;
                    guard.next()
                };
                let Some((idx, (raw, decoded))) = next_item else {
                    break;
                };
                let res = self.process_one_raw(raw, decoded);
                if res.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
                local.push((idx, res));
            }
            Ok(local)
        };

        let mut ordered: Vec<Option<Result<RawPatchTuple>>> =
            (0..num_images).map(|_| None).collect();
        let mut infra_err: Option<Error> = None;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(max_workers - 1);
            for _ in 0..(max_workers - 1) {
                match std::thread::Builder::new()
                    .name("qwen-img-proc".into())
                    .spawn_scoped(scope, worker)
                {
                    Ok(handle) => handles.push(handle),
                    Err(err) => {
                        tracing::debug!(
                            "qwen vision image worker spawn failed ({err}); draining on calling thread"
                        );
                        break;
                    }
                }
            }
            let main_res = worker();
            match main_res {
                Ok(local) => {
                    for (idx, res) in local {
                        ordered[idx] = Some(res);
                    }
                }
                Err(e) => {
                    failed.store(true, Ordering::Relaxed);
                    infra_err = Some(e);
                }
            }
            for handle in handles {
                match handle.join() {
                    Ok(Ok(local)) => {
                        for (idx, res) in local {
                            ordered[idx] = Some(res);
                        }
                    }
                    Ok(Err(e)) => {
                        if infra_err.is_none() {
                            infra_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if infra_err.is_none() {
                            infra_err = Some(Error::from_reason(
                                "vision image processing worker thread panicked",
                            ));
                        }
                    }
                }
            }
        });

        let mut raw_results = Vec::with_capacity(num_images);
        for slot in ordered {
            match slot {
                Some(Ok(raw)) => raw_results.push(raw),
                Some(Err(e)) => return Err(e),
                None => {
                    if let Some(e) = infra_err.take() {
                        return Err(e);
                    }
                    return Err(Error::from_reason(
                        "vision image processing worker dropped an image slot",
                    ));
                }
            }
        }
        if let Some(e) = infra_err {
            return Err(e);
        }

        build_processed_images_from_raw(raw_results)
    }

    fn process_one_raw(
        &self,
        raw: &[u8],
        decoded: Option<DynamicImage>,
    ) -> Result<(Vec<f32>, [i32; 3], usize)> {
        match decoded {
            Some(img) => self.process_dynamic_image_raw(img),
            None => self.process_bytes_raw(raw),
        }
    }

    fn process_bytes_raw(&self, data: &[u8]) -> Result<(Vec<f32>, [i32; 3], usize)> {
        let img = image::load_from_memory(data).map_err(|e| {
            crate::vision::validate::image_processing_error(format!("Failed to decode image: {e}"))
        })?;
        self.process_dynamic_image_raw(img)
    }

    fn process_dynamic_image_raw(&self, img: DynamicImage) -> Result<(Vec<f32>, [i32; 3], usize)> {
        match img {
            DynamicImage::ImageRgb8(rgb) => self.process_rgb_image_raw(&rgb),
            other => {
                let (orig_width, orig_height) = other.dimensions();
                let geometry = self.plan_geometry(orig_width, orig_height)?;
                let resized = if orig_width == geometry.resized_width as u32
                    && orig_height == geometry.resized_height as u32
                {
                    other
                } else {
                    other.resize_exact(
                        geometry.resized_width as u32,
                        geometry.resized_height as u32,
                        FilterType::CatmullRom,
                    )
                };
                let rgb_img: RgbImage = resized.into_rgb8();
                extract_image_patches_raw(&rgb_img, &self.config)
            }
        }
    }

    /// Plan the exact merged language-token count for each encoded image
    /// without decoding pixels into f32 patches or allocating any MLX arrays.
    ///
    /// Capacity preflight only depends on encoded dimensions, smart-resize
    /// policy, patch size, and the model's spatial merge size. Inspecting image
    /// dimensions through `ImageReader::into_dimensions` avoids the transient
    /// RGB/f32 tensors created by [`Self::process_bytes`] while sharing the same
    /// geometry helper as the real processing path.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn plan_merged_token_counts(
        &self,
        images: &[&[u8]],
        spatial_merge_size: i32,
    ) -> Result<Vec<usize>> {
        self.plan_merged_token_counts_impl(images, spatial_merge_size)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn plan_merged_token_counts(
        &self,
        images: &[&[u8]],
        spatial_merge_size: i32,
    ) -> Result<Vec<usize>> {
        self.plan_merged_token_counts_impl(images, spatial_merge_size)
    }

    fn plan_merged_token_counts_impl(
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn plan_grid_thw(&self, orig_width: u32, orig_height: u32) -> Result<[i32; 3]> {
        self.plan_grid_thw_impl(orig_width, orig_height)
    }

    /// Plan the `[grid_t, grid_h, grid_w]` vision grid dimensions for an image
    /// without resizing pixels or allocating any MLX arrays.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn plan_grid_thw(&self, orig_width: u32, orig_height: u32) -> Result<[i32; 3]> {
        self.plan_grid_thw_impl(orig_width, orig_height)
    }

    fn plan_grid_thw_impl(&self, orig_width: u32, orig_height: u32) -> Result<[i32; 3]> {
        let geometry = self.plan_geometry(orig_width, orig_height)?;
        Ok([geometry.grid_t, geometry.grid_h, geometry.grid_w])
    }

    /// Process a single already-decoded RGB image without re-encoding.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn process_rgb_image(&self, img: &RgbImage) -> Result<ProcessedImage> {
        self.process_rgb_image_impl(img)
    }

    /// Process a single already-decoded RGB image without re-encoding.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn process_rgb_image(&self, img: &RgbImage) -> Result<ProcessedImage> {
        self.process_rgb_image_impl(img)
    }

    /// Process a single already-decoded RGB image into pure-CPU normalized
    /// patch floats (`[num_patches, 3, patch_h, patch_w]`), `[t, h, w]` grid,
    /// and `patch_size` without creating MLX arrays (safe on worker threads).
    pub(crate) fn process_rgb_image_raw(
        &self,
        img: &RgbImage,
    ) -> Result<(Vec<f32>, [i32; 3], usize)> {
        let (orig_width, orig_height) = img.dimensions();
        let geometry = self.plan_geometry(orig_width, orig_height)?;
        if orig_width == geometry.resized_width as u32
            && orig_height == geometry.resized_height as u32
        {
            return extract_image_patches_raw(img, &self.config);
        }
        let rgb_img = image::imageops::resize(
            img,
            geometry.resized_width as u32,
            geometry.resized_height as u32,
            FilterType::CatmullRom,
        );
        extract_image_patches_raw(&rgb_img, &self.config)
    }

    fn process_rgb_image_impl(&self, img: &RgbImage) -> Result<ProcessedImage> {
        let (orig_width, orig_height) = img.dimensions();
        let geometry = self.plan_geometry(orig_width, orig_height)?;
        if orig_width == geometry.resized_width as u32
            && orig_height == geometry.resized_height as u32
        {
            return self.process_resized_rgb(img, geometry);
        }
        let rgb_img = image::imageops::resize(
            img,
            geometry.resized_width as u32,
            geometry.resized_height as u32,
            FilterType::CatmullRom,
        );
        self.process_resized_rgb(&rgb_img, geometry)
    }

    /// Process multiple already-decoded RGB images without re-encoding.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn process_many_rgb(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.process_many_rgb_impl(images)
    }

    /// Process multiple already-decoded RGB images without re-encoding.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn process_many_rgb(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.process_many_rgb_impl(images)
    }

    #[allow(dead_code)]
    fn process_many_rgb_impl(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        let processed: Vec<ProcessedImage> = images
            .iter()
            .map(|img| self.process_rgb_image_impl(img))
            .collect::<Result<_>>()?;
        aggregate_processed_images(processed)
    }

    /// Internal: Process a loaded image
    fn process_image(&self, img: DynamicImage) -> Result<ProcessedImage> {
        let (patch_data, grid, patch_size) = self.process_dynamic_image_raw(img)?;
        let num_patches = (grid[0] as i64) * (grid[1] as i64) * (grid[2] as i64);
        let pixel_values = MxArray::from_float32(
            &patch_data,
            &[num_patches, 3, patch_size as i64, patch_size as i64],
        )?;
        Ok(ProcessedImage::new(pixel_values, grid.to_vec()))
    }

    fn process_resized_rgb(
        &self,
        rgb_img: &RgbImage,
        _geometry: QwenImageGeometry,
    ) -> Result<ProcessedImage> {
        extract_image_patches(rgb_img, &self.config)
    }
    fn parallel_raw_decode_workers<'a>(
        &self,
        raw_images: impl IntoIterator<Item = &'a [u8]>,
        hw_workers: usize,
    ) -> usize {
        if hw_workers <= 1 {
            return 1;
        }
        let mut max_worker_bytes: u64 = 0;
        for raw in raw_images {
            let Ok((w, h, max_bpp)) = super::prompt::probe_header_dimensions_and_max_bpp(raw)
            else {
                return 1;
            };
            let Ok(geometry) = self.plan_geometry(w, h) else {
                return 1;
            };
            let src_w = u64::from(w);
            let src_h = u64::from(h);
            let dst_w = geometry.resized_width as u64;
            let dst_h = geometry.resized_height as u64;
            let decoded_bytes = src_w.saturating_mul(src_h).saturating_mul(max_bpp);
            // `image::imageops::resize` allocates `vertical_sample`'s
            // `Rgba32FImage` (`src_w * dst_h * 16` B) while the decoded source
            // image is live, then allocates the resized `dst_w * dst_h * max_bpp`
            // output while both source and `Rgba32FImage` are still live. Both
            // `process_rgb_image_raw` and `process_dynamic_image_raw` skip resize
            // when source and target dimensions match.
            let resize_bytes = if src_w == dst_w && src_h == dst_h {
                0
            } else {
                let vertical_sample_bytes = src_w.saturating_mul(dst_h).saturating_mul(16);
                let resized_bytes = dst_w.saturating_mul(dst_h).saturating_mul(max_bpp);
                vertical_sample_bytes.saturating_add(resized_bytes)
            };
            let worker_bytes = decoded_bytes.saturating_add(resize_bytes);
            max_worker_bytes = max_worker_bytes.max(worker_bytes);
        }
        if max_worker_bytes == 0 {
            return 1;
        }
        let mem_capped_workers = usize::try_from(PARALLEL_DECODE_MAX_BYTES / max_worker_bytes)
            .unwrap_or(MAX_PARALLEL_DECODE_WORKERS)
            .max(1);
        hw_workers.min(mem_capped_workers)
    }
}

const PARALLEL_DECODE_MAX_BYTES: u64 = 128 * 1024 * 1024;
const MAX_PARALLEL_DECODE_WORKERS: usize = 4;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parallel_raw_decode_workers_for_test(
    processor: &QwenImageProcessor,
    images: &[&[u8]],
) -> usize {
    processor.parallel_raw_decode_workers(
        images.iter().copied(),
        MAX_PARALLEL_DECODE_WORKERS.min(images.len()),
    )
}

fn build_processed_images_from_raw(
    raw_results: Vec<(Vec<f32>, [i32; 3], usize)>,
) -> Result<ProcessedImages> {
    if raw_results.is_empty() {
        return Err(Error::new(Status::InvalidArg, "images cannot be empty"));
    }
    if raw_results.len() == 1 {
        let Some((patch_data, grid, patch_size)) = raw_results.into_iter().next() else {
            return Err(Error::new(Status::InvalidArg, "images cannot be empty"));
        };
        let num_patches = i64::from(grid[0]) * i64::from(grid[1]) * i64::from(grid[2]);
        let pixel_values = MxArray::from_float32(
            &patch_data,
            &[num_patches, 3, patch_size as i64, patch_size as i64],
        )?;
        let grid_thw = MxArray::from_int32(&grid, &[1, 3])?;
        return Ok(ProcessedImages::with_grids_raw(
            pixel_values,
            grid_thw,
            vec![grid],
        ));
    }

    let patch_size = raw_results[0].2;
    let mut total_elems = 0usize;
    let mut total_patches = 0i64;
    for (buf, grid, ps) in &raw_results {
        if *ps != patch_size {
            return Err(Error::new(
                Status::InvalidArg,
                format!("mismatched patch_size in image batch: expected {patch_size}, got {ps}"),
            ));
        }
        total_elems = total_elems
            .checked_add(buf.len())
            .ok_or_else(|| Error::from_reason("image batch patch buffer overflow"))?;
        let patches = i64::from(grid[0])
            .checked_mul(i64::from(grid[1]))
            .and_then(|n| n.checked_mul(i64::from(grid[2])))
            .ok_or_else(|| Error::from_reason("image batch patch count overflow"))?;
        total_patches = total_patches
            .checked_add(patches)
            .ok_or_else(|| Error::from_reason("image batch patch count overflow"))?;
    }

    let num_images = raw_results.len();
    let mut all_patches = Vec::with_capacity(total_elems);
    let mut grid_flat = Vec::with_capacity(num_images * 3);
    let mut grids_raw = Vec::with_capacity(num_images);

    for (buf, grid, _) in raw_results {
        all_patches.extend_from_slice(&buf);
        grid_flat.extend_from_slice(&grid);
        grids_raw.push(grid);
    }

    let pixel_values = MxArray::from_float32(
        &all_patches,
        &[total_patches, 3, patch_size as i64, patch_size as i64],
    )?;
    let grid_thw = MxArray::from_int32(&grid_flat, &[num_images as i64, 3])?;
    Ok(ProcessedImages::with_grids_raw(
        pixel_values,
        grid_thw,
        grids_raw,
    ))
}
