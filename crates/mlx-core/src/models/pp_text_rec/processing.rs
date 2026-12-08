//! Text Recognition Image Preprocessing
//!
//! Resize cropped text line images to fixed height (48) with variable width,
//! then normalize for the recognition model.
//!
//! **Dynamic width expansion** (matching PaddleOCR's behavior):
//! - For single images: the output width equals the resized width based on aspect
//!   ratio, clamped to `max_width`. No zero-padding is applied.
//! - For batches: the maximum aspect ratio across all images is computed, and all
//!   images are padded to a common width = min(ceil(target_height * max_ratio), max_width).
//!
//! PaddleOCR uses OpenCV which loads images as BGR. Our image loading uses RGB.
//! We swap R<->B channels before normalization to match PaddleOCR's convention.

use crate::array::MxArray;
use image::imageops::FilterType;

/// PaddleOCR uses cv2.INTER_LINEAR (bilinear). The closest equivalent
/// in the `image` crate is `FilterType::Triangle` (bilinear interpolation).
const RESIZE_FILTER: FilterType = FilterType::Triangle;
use napi::bindgen_prelude::*;

/// Image processor for text recognition.
pub struct TextRecImageProcessor {
    /// Target image height
    #[cfg(not(feature = "test-hooks"))]
    target_height: u32,
    /// Target image height
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub target_height: u32,
    /// Maximum image width (upper bound to prevent OOM)
    #[cfg(not(feature = "test-hooks"))]
    max_width: u32,
    /// Maximum image width (upper bound to prevent OOM)
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub max_width: u32,
    /// Image mean for normalization in BGR order (applied after RGB→BGR channel swap)
    mean: [f32; 3],
    /// Image std for normalization in BGR order (applied after RGB→BGR channel swap)
    std: [f32; 3],
}

impl TextRecImageProcessor {
    pub fn new(target_height: u32, max_width: u32) -> Self {
        Self {
            target_height,
            max_width,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }

    /// Compute the resized width for a given image, preserving aspect ratio.
    ///
    /// Following PaddleOCR's `resize_norm_img`:
    ///   resized_w = ceil(imgH * (w / h)), clamped to [1, img_w_limit]
    #[cfg(not(feature = "test-hooks"))]
    fn compute_resized_width(&self, width: u32, height: u32, img_w_limit: u32) -> u32 {
        self.compute_resized_width_inner(width, height, img_w_limit)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn compute_resized_width(&self, width: u32, height: u32, img_w_limit: u32) -> u32 {
        self.compute_resized_width_inner(width, height, img_w_limit)
    }

    fn compute_resized_width_inner(&self, width: u32, height: u32, img_w_limit: u32) -> u32 {
        if height == 0 {
            return 1;
        }
        let ratio = width as f64 / height as f64;
        let new_w = (self.target_height as f64 * ratio).ceil() as u32;
        new_w.max(1).min(img_w_limit)
    }

    /// Process encoded image bytes for recognition.
    ///
    /// The output width equals the actual resized width (based on aspect ratio),
    /// clamped to `max_width`. No zero-padding is applied for single images.
    ///
    /// Returns pixel_values: [1, target_height, resized_width, 3] normalized float32
    pub fn process(&self, data: &[u8]) -> Result<MxArray> {
        let img = image::load_from_memory(data).map_err(|e| {
            Error::new(
                Status::GenericFailure,
                format!("Failed to decode image: {e}"),
            )
        })?;

        let rgb_img = img.to_rgb8();
        self.process_rgb_single(&rgb_img, rgb_img.width(), rgb_img.height())
    }

    /// Process a single RGB image without zero-padding.
    ///
    /// Resizes to target_height, computes width from aspect ratio (clamped to max_width),
    /// and outputs a tensor of shape [1, target_height, resized_width, 3].
    /// Swaps R<->B channels to match PaddleOCR's BGR convention before normalization.
    fn process_rgb_single(
        &self,
        img: &image::RgbImage,
        width: u32,
        height: u32,
    ) -> Result<MxArray> {
        let new_w = self.compute_resized_width(width, height, self.max_width);
        let new_h = self.target_height;

        // Resize and normalize in BGR order (RGB -> BGR channel swap)
        let resized = image::imageops::resize(img, new_w, new_h, RESIZE_FILTER);
        crate::vision::cnn::rgb_to_nhwc_f32(&resized, Some(self.mean), Some(self.std), true)
    }
}
