//! Strict preflight image validation exported to NAPI (`validateImageBytes`)
//! and shared across Rust vision loaders.
//!
//! Accepts ONLY `JPEG | PNG | GIF | WebP`, enforces non-empty payloads up to
//! 32 MiB and valid dimensions up to 32 MP, and runs a full decode under
//! bounded [`image::Limits`] so truncated/corrupt bodies and unsupported
//! formats (BMP, TIFF, HEIC, garbage) fail deterministically with the
//! structured `image_processing_error:` prefix.

use std::io::Cursor;

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use napi::bindgen_prelude::{AsyncTask, Env, Error, Result, Status, Task, Uint8Array};
use napi_derive::napi;

/// Structured prefix recognized by `@mlx-node/lm`'s `isImageProcessingError`
/// to map native image failures to HTTP 400 instead of HTTP 500.
pub const IMAGE_PROCESSING_ERROR_PREFIX: &str = "image_processing_error:";

/// Canonical client-safe error message returned for corrupt or unsupported images.
pub const IMAGE_PROCESSING_ERROR_MESSAGE: &str = "image_processing_error: Could not process image";

/// Maximum encoded image byte length accepted by preflight validation (32 MiB).
pub const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum decoded pixel area accepted by preflight validation (32 MP).
pub const MAX_IMAGE_PIXELS: u64 = 32_000_000;

/// Build a structured `image_processing_error:` NAPI error with diagnostic detail.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn image_processing_error(detail: impl std::fmt::Display) -> Error {
    image_processing_error_inner(detail)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn image_processing_error(detail: impl std::fmt::Display) -> Error {
    image_processing_error_inner(detail)
}

fn image_processing_error_inner(detail: impl std::fmt::Display) -> Error {
    Error::new(
        Status::InvalidArg,
        format!("{IMAGE_PROCESSING_ERROR_MESSAGE} ({detail})"),
    )
}

fn open_validated_image_reader(bytes: &[u8]) -> Result<ImageReader<Cursor<&[u8]>>> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(Error::new(
            Status::InvalidArg,
            IMAGE_PROCESSING_ERROR_MESSAGE,
        ));
    }

    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?;

    match reader.format() {
        Some(ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::Gif | ImageFormat::WebP) => {}
        _ => {
            return Err(Error::new(
                Status::InvalidArg,
                IMAGE_PROCESSING_ERROR_MESSAGE,
            ));
        }
    }

    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(16).max(128 * 1024 * 1024));
    reader.limits(limits);
    Ok(reader)
}

/// Validate encoded image bytes at header level ONLY (zero pixel decoding) and return
/// `(width, height)`, optionally adjusted for EXIF orientation:
/// - Non-empty and `<= 32 MiB`
/// - Format strictly in `{JPEG, PNG, GIF, WebP}` (rejects BMP, TIFF, HEIC, etc.)
/// - Bounded `image::Limits`
/// - Dimensions `w > 0`, `h > 0`, and `w * h <= 32 MP`
pub fn validate_image_header_dimensions(
    bytes: &[u8],
    apply_exif_orientation: bool,
) -> Result<(u32, u32)> {
    let reader = open_validated_image_reader(bytes)?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?;

    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(Error::new(
            Status::InvalidArg,
            IMAGE_PROCESSING_ERROR_MESSAGE,
        ));
    }

    if apply_exif_orientation
        && matches!(
            decoder.orientation().ok(),
            Some(
                Orientation::Rotate90
                    | Orientation::Rotate270
                    | Orientation::Rotate90FlipH
                    | Orientation::Rotate270FlipH
            )
        )
    {
        Ok((h, w))
    } else {
        Ok((w, h))
    }
}

fn validate_and_decode_image_bytes_impl(
    bytes: &[u8],
    apply_exif_orientation: bool,
) -> Result<DynamicImage> {
    let reader = open_validated_image_reader(bytes)?;

    let mut decoder = reader
        .into_decoder()
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?;

    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(Error::new(
            Status::InvalidArg,
            IMAGE_PROCESSING_ERROR_MESSAGE,
        ));
    }

    let orientation = if apply_exif_orientation {
        decoder.orientation().ok()
    } else {
        None
    };

    let mut img = DynamicImage::from_decoder(decoder)
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?;
    if let Some(orientation) = orientation {
        img.apply_orientation(orientation);
    }
    Ok(img)
}

/// Validate encoded image bytes in Rust and return the decoded [`DynamicImage`]:
/// - Non-empty and `<= 32 MiB`
/// - Format strictly in `{JPEG, PNG, GIF, WebP}` (rejects BMP, TIFF, HEIC, etc.)
/// - Dimensions `w > 0`, `h > 0`, and `w * h <= 32 MP`
/// - Full decode under bounded `image::Limits` so truncated/corrupt bodies fail
pub fn validate_and_decode_image_bytes_slice(bytes: &[u8]) -> Result<DynamicImage> {
    validate_and_decode_image_bytes_impl(bytes, false)
}

/// Like [`validate_and_decode_image_bytes_slice`], additionally reading and applying EXIF
/// orientation in the same single `ImageReader` open (avoiding a second header parse).
pub fn validate_and_decode_image_bytes_upright(bytes: &[u8]) -> Result<DynamicImage> {
    validate_and_decode_image_bytes_impl(bytes, true)
}

/// Validate encoded image bytes in Rust:
/// - Non-empty and `<= 32 MiB`
/// - Format strictly in `{JPEG, PNG, GIF, WebP}` (rejects BMP, TIFF, HEIC, etc.)
/// - Dimensions `w > 0`, `h > 0`, and `w * h <= 32 MP`
/// - Full decode under bounded `image::Limits` so truncated/corrupt bodies fail
pub fn validate_image_bytes_slice(bytes: &[u8]) -> Result<()> {
    validate_and_decode_image_bytes_slice(bytes).map(|_| ())
}

/// Validate raw encoded image bytes before starting inference or committing SSE
/// headers (exported to JS as `validateImageBytes`).
#[napi]
pub fn validate_image_bytes(data: Uint8Array) -> Result<()> {
    validate_image_bytes_slice(data.as_ref())
}

/// Async libuv worker-pool task backing [`validate_image_bytes_async`].
pub struct ValidateImageBytesTask {
    bytes: Option<Vec<u8>>,
}

impl ValidateImageBytesTask {
    fn from_slice(slice: &[u8]) -> Self {
        let bytes = if slice.is_empty() || slice.len() > MAX_IMAGE_BYTES {
            None
        } else {
            Some(slice.to_vec())
        };
        Self { bytes }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_slice_for_test(slice: &[u8]) -> Self {
        Self::from_slice(slice)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_bytes_for_test(&self) -> bool {
        self.bytes.is_some()
    }
}

impl Task for ValidateImageBytesTask {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<Self::Output> {
        let Some(ref bytes) = self.bytes else {
            return Err(Error::new(
                Status::InvalidArg,
                IMAGE_PROCESSING_ERROR_MESSAGE,
            ));
        };
        validate_image_bytes_slice(bytes)
    }

    fn resolve(&mut self, _env: Env, _output: Self::Output) -> Result<Self::JsValue> {
        Ok(())
    }
}

/// Validate raw encoded image bytes on libuv's worker thread pool without
/// blocking the JS event loop (exported to JS as `validateImageBytesAsync`).
#[napi(ts_return_type = "Promise<void>")]
pub fn validate_image_bytes_async(data: Uint8Array) -> AsyncTask<ValidateImageBytesTask> {
    AsyncTask::new(ValidateImageBytesTask::from_slice(data.as_ref()))
}
