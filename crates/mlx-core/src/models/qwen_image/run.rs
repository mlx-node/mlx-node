//! What a caller can watch and stop while a picture is drawn.

use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use image::codecs::jpeg::JpegEncoder;
use image::imageops::{FilterType, resize};
use image::{ExtendedColorType, ImageEncoder, RgbImage};
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

use super::vae::{AutoencoderKLQwenImage, unpack_latents_nhwc};

/// Rejection text of a cancelled `generate()` / `edit()`.
pub const CANCELLED_MESSAGE: &str = "Image generation cancelled";

/// Longest side of a step preview, in VAE latent cells (8 px each).
pub const PREVIEW_LATENT_SIDE: usize = 48;

/// Longest side of a result's JPEG thumbnail in pixels.
pub const THUMBNAIL_SIDE: u32 = 768;

const JPEG_QUALITY: u8 = 85;

/// A small JPEG of the picture as the model sees it after a denoising step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenImagePreview {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// One denoising progress event. `step` counts finished steps; `step == 0` says
/// the prompt is encoded and the first step starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenImageStepEvent {
    pub step: u32,
    pub total: u32,
    pub preview: Option<QwenImagePreview>,
}

type StepListener = Box<dyn FnMut(QwenImageStepEvent) + Send>;

/// The listener and the stop flag of one `generate()` / `edit()` call.
#[derive(Default)]
pub struct QwenImageRun {
    cancelled: Arc<AtomicBool>,
    on_step: Option<StepListener>,
}

impl QwenImageRun {
    pub fn new(cancelled: Arc<AtomicBool>, on_step: Option<StepListener>) -> Self {
        Self { cancelled, on_step }
    }

    pub(super) fn is_watched(&self) -> bool {
        self.on_step.is_some()
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(super) fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::new(Status::Cancelled, CANCELLED_MESSAGE))
        } else {
            Ok(())
        }
    }

    pub(super) fn emit(&mut self, step: usize, total: usize, preview: Option<QwenImagePreview>) {
        if let Some(on_step) = self.on_step.as_mut() {
            on_step(QwenImageStepEvent {
                step: step as u32,
                total: total as u32,
                preview,
            });
        }
    }
}

/// `(rows, columns)` of a preview in latent cells: the shape of the picture, its
/// longest side at most [`PREVIEW_LATENT_SIDE`], never larger than the source.
pub fn preview_latent_dims(h_lat: usize, w_lat: usize) -> (usize, usize) {
    let longest = h_lat.max(w_lat);
    if longest <= PREVIEW_LATENT_SIDE {
        return (h_lat, w_lat);
    }
    let fit = |side: usize| {
        ((side * PREVIEW_LATENT_SIDE) as f64 / longest as f64)
            .round()
            .max(1.0) as usize
    };
    (fit(h_lat), fit(w_lat))
}

/// Row-major `[out, input]` matrix that averages `input` cells into `out` cells by overlap.
pub fn area_weights(out: usize, input: usize) -> Vec<f32> {
    let scale = input as f64 / out as f64;
    let mut weights = vec![0.0f32; out * input];
    for row in 0..out {
        let (start, end) = (row as f64 * scale, (row + 1) as f64 * scale);
        for col in start.floor() as usize..(end.ceil() as usize).min(input) {
            let overlap = end.min((col + 1) as f64) - start.max(col as f64);
            weights[row * input + col] = (overlap / scale) as f32;
        }
    }
    weights
}

/// Lazy `[1, h, w, 3]` uint8 preview of the clean picture that `noise_pred` implies
/// at `sigma`: a flow model predicts `noise - x0`, so `x0 = x_sigma - sigma * pred`.
pub(super) fn build_preview(
    vae: &AutoencoderKLQwenImage,
    latents: &MxArray,
    noise_pred: &MxArray,
    sigma: f64,
    height: u32,
    width: u32,
) -> Result<MxArray> {
    let x0 = latents
        .astype(DType::Float32)?
        .sub(&noise_pred.astype(DType::Float32)?.mul_scalar(sigma)?)?;
    let cells = unpack_latents_nhwc(&x0, height as usize, width as usize)?;
    let shape = cells.shape()?;
    let (h_lat, w_lat, channels) = (shape[1], shape[2], shape[3]);
    let (h, w) = preview_latent_dims(h_lat as usize, w_lat as usize);
    let (h, w) = (h as i64, w as i64);

    let rows = MxArray::from_float32(&area_weights(h as usize, h_lat as usize), &[h, h_lat])?;
    let columns = MxArray::from_float32(&area_weights(w as usize, w_lat as usize), &[w, w_lat])?;
    let small = columns
        .matmul(
            &rows
                .matmul(&cells.reshape(&[h_lat, w_lat * channels])?)?
                .reshape(&[h, w_lat, channels])?,
        )?
        .reshape(&[1, h, w, channels])?;

    let rgb = vae.decode(&small)?.astype(DType::Float32)?;
    rgb.clip(Some(-1.0), Some(1.0))?
        .add_scalar(1.0)?
        .mul_scalar(127.5)?
        .round()?
        .astype(DType::Uint8)
}

/// Encode an evaluated [`build_preview`] array.
pub(super) fn encode_preview(rgb: &MxArray) -> Result<QwenImagePreview> {
    let shape = rgb.shape()?;
    let (height, width) = (shape[1] as u32, shape[2] as u32);
    Ok(QwenImagePreview {
        jpeg: encode_jpeg(&rgb.to_uint8()?, width, height)?,
        width,
        height,
    })
}

/// `rgb` as a JPEG of at most [`THUMBNAIL_SIDE`] px on its longest side.
pub(super) fn encode_thumbnail(rgb: &RgbImage) -> Result<Vec<u8>> {
    let (width, height) = rgb.dimensions();
    let longest = width.max(height);
    if longest <= THUMBNAIL_SIDE {
        return encode_jpeg(rgb.as_raw(), width, height);
    }
    let fit = |side: u32| {
        ((u64::from(side) * u64::from(THUMBNAIL_SIDE) + u64::from(longest / 2))
            / u64::from(longest))
        .max(1) as u32
    };
    let small = resize(rgb, fit(width), fit(height), FilterType::Triangle);
    encode_jpeg(small.as_raw(), small.width(), small.height())
}

fn encode_jpeg(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(Cursor::new(&mut jpeg), JPEG_QUALITY)
        .write_image(rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| Error::from_reason(format!("Failed to encode JPEG image: {e}")))?;
    Ok(jpeg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_keeps_the_shape_and_never_grows() {
        assert_eq!(preview_latent_dims(128, 128), (48, 48));
        assert_eq!(preview_latent_dims(90, 160), (27, 48));
        assert_eq!(preview_latent_dims(160, 90), (48, 27));
        assert_eq!(preview_latent_dims(32, 20), (32, 20));
        assert_eq!(preview_latent_dims(512, 2), (48, 1));
    }

    #[test]
    fn area_weights_average_every_cell_once() {
        for (out, input) in [(48, 128), (27, 90), (48, 166), (5, 5), (1, 2)] {
            let weights = area_weights(out, input);
            for row in 0..out {
                let sum: f32 = weights[row * input..(row + 1) * input].iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "{out}x{input} row {row}: {sum}");
            }
            let share = out as f32 / input as f32;
            for col in 0..input {
                let sum: f32 = (0..out).map(|row| weights[row * input + col]).sum();
                assert!((sum - share).abs() < 1e-5, "{out}x{input} col {col}: {sum}");
            }
        }
    }

    #[test]
    fn a_thumbnail_keeps_the_shape() {
        for (source, expected) in [
            ((1664, 928), (768, 428)),
            ((928, 1664), (428, 768)),
            ((512, 512), (512, 512)),
        ] {
            let jpeg = encode_thumbnail(&RgbImage::new(source.0, source.1)).unwrap();
            let small = image::load_from_memory(&jpeg).unwrap().to_rgb8();
            assert_eq!(small.dimensions(), expected);
        }
    }

    #[test]
    fn a_cancelled_run_fails_its_check() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let run = QwenImageRun::new(Arc::clone(&cancelled), None);
        assert!(run.check().is_ok());
        cancelled.store(true, Ordering::Release);
        assert_eq!(run.check().unwrap_err().reason.as_str(), CANCELLED_MESSAGE);
    }
}
