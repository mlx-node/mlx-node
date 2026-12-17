//! What a caller can watch and stop while a picture is drawn.

use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use image::codecs::jpeg::JpegEncoder;
use image::imageops::{FilterType, resize};
use image::{ExtendedColorType, ImageEncoder, RgbImage};
use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

use super::vae::{AutoencoderKLQwenImage, unpack_latents_nhwc};
use super::vae_21::{AutoencoderKLQwenImage21, unpack_latents_21_nhwc};

/// Rejection text of a cancelled `generate()` / `edit()`.
pub const CANCELLED_MESSAGE: &str = "Image generation cancelled";

/// Longest side of a v1 step preview, in VAE latent cells (8 px each; 48 * 8 = 384 px).
pub const PREVIEW_LATENT_SIDE: usize = 48;

/// Longest side of a Qwen-Image 2.1 step preview, in VAE latent cells (16 px each; 24 * 16 = 384 px).
pub const PREVIEW_LATENT_SIDE_21: usize = 24;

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
/// longest side at most `max_side`, never larger than the source.
pub fn preview_latent_dims_with_max(h_lat: usize, w_lat: usize, max_side: usize) -> (usize, usize) {
    let longest = h_lat.max(w_lat);
    if longest <= max_side || max_side == 0 {
        return (h_lat, w_lat);
    }
    let fit = |side: usize| ((side * max_side) as f64 / longest as f64).round().max(1.0) as usize;
    (fit(h_lat), fit(w_lat))
}

/// `(rows, columns)` of a v1 preview in latent cells: the shape of the picture, its
/// longest side at most [`PREVIEW_LATENT_SIDE`], never larger than the source.
pub fn preview_latent_dims(h_lat: usize, w_lat: usize) -> (usize, usize) {
    preview_latent_dims_with_max(h_lat, w_lat, PREVIEW_LATENT_SIDE)
}

/// `(rows, columns)` of a Qwen-Image 2.1 preview in latent cells: the shape of the picture, its
/// longest side at most [`PREVIEW_LATENT_SIDE_21`], never larger than the source.
pub fn preview_latent_dims_21(h_lat: usize, w_lat: usize) -> (usize, usize) {
    preview_latent_dims_with_max(h_lat, w_lat, PREVIEW_LATENT_SIDE_21)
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

/// Precomputed separable area-averaging matrices reused across all preview steps of a
/// denoising run so `area_weights` vectors are built and uploaded once instead of per step.
pub(super) struct PreviewDownsampler {
    h_lat: i64,
    w_lat: i64,
    out_h: i64,
    out_w: i64,
    rows: Option<MxArray>,
    columns: Option<MxArray>,
}

impl PreviewDownsampler {
    pub(super) fn new(h_lat: usize, w_lat: usize, max_side: usize) -> Result<Self> {
        let (out_h, out_w) = preview_latent_dims_with_max(h_lat, w_lat, max_side);
        let (h_lat_i, w_lat_i) = (h_lat as i64, w_lat as i64);
        let (out_h_i, out_w_i) = (out_h as i64, out_w as i64);
        let rows = if out_h == h_lat {
            None
        } else {
            Some(MxArray::from_float32(
                &area_weights(out_h, h_lat),
                &[out_h_i, h_lat_i],
            )?)
        };
        let columns = if out_w == w_lat {
            None
        } else {
            Some(MxArray::from_float32(
                &area_weights(out_w, w_lat),
                &[out_w_i, w_lat_i],
            )?)
        };
        Ok(Self {
            h_lat: h_lat_i,
            w_lat: w_lat_i,
            out_h: out_h_i,
            out_w: out_w_i,
            rows,
            columns,
        })
    }

    pub(super) fn downsample(&self, cells: &MxArray) -> Result<MxArray> {
        let channels = cells.shape_at(3)?;
        match (&self.rows, &self.columns) {
            (None, None) => Ok(cells.clone()),
            (Some(rows), Some(columns)) => columns
                .matmul(
                    &rows
                        .matmul(&cells.reshape(&[self.h_lat, self.w_lat * channels])?)?
                        .reshape(&[self.out_h, self.w_lat, channels])?,
                )?
                .reshape(&[1, self.out_h, self.out_w, channels]),
            (Some(rows), None) => rows
                .matmul(&cells.reshape(&[self.h_lat, self.w_lat * channels])?)?
                .reshape(&[1, self.out_h, self.w_lat, channels]),
            (None, Some(columns)) => columns
                .matmul(&cells.reshape(&[self.h_lat, self.w_lat, channels])?)?
                .reshape(&[1, self.h_lat, self.out_w, channels]),
        }
    }
}

fn ensure_f32(arr: &MxArray) -> Result<MxArray> {
    if arr.dtype()? == DType::Float32 {
        Ok(arr.clone())
    } else {
        arr.astype(DType::Float32)
    }
}

/// Lazy `[1, h, w, 3]` uint8 preview of the clean picture that `noise_pred` implies
/// at `sigma`, reusing an optional precomputed [`PreviewDownsampler`].
pub(super) fn build_preview_with_downsampler(
    vae: &AutoencoderKLQwenImage,
    latents: &MxArray,
    noise_pred: &MxArray,
    sigma: f64,
    height: u32,
    width: u32,
    downsampler: Option<&PreviewDownsampler>,
) -> Result<MxArray> {
    let lat_f32 = ensure_f32(latents)?;
    let pred_f32 = ensure_f32(noise_pred)?;
    let x0 = lat_f32.sub(&pred_f32.mul_scalar(sigma)?)?;
    let cells = unpack_latents_nhwc(&x0, height as usize, width as usize)?;
    let small = match downsampler {
        Some(ds) => ds.downsample(&cells)?,
        None => {
            let shape = cells.shape()?;
            let ds =
                PreviewDownsampler::new(shape[1] as usize, shape[2] as usize, PREVIEW_LATENT_SIDE)?;
            ds.downsample(&cells)?
        }
    };

    let decoded = vae.decode(&small)?;
    if crate::accelerator::metal_ops_available() {
        // SAFETY: `decoded` is a live `MxArray` handle; C++ validates dtype and returns null on miss.
        let handle = unsafe { sys::mlx_qwen_image_to_rgb_u8(decoded.as_raw_ptr().cast_const()) };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "qwen_image_preview_to_rgb_u8");
        }
    }
    let rgb = ensure_f32(&decoded)?;
    rgb.clip(Some(-1.0), Some(1.0))?
        .add_scalar(1.0)?
        .mul_scalar(127.5)?
        .round()?
        .astype(DType::Uint8)
}

/// Lazy `[1, h, w, 3]` uint8 preview of the clean picture that `noise_pred` implies
/// at `sigma`: a flow model predicts `noise - x0`, so `x0 = x_sigma - sigma * pred`.
#[allow(dead_code)]
pub(super) fn build_preview(
    vae: &AutoencoderKLQwenImage,
    latents: &MxArray,
    noise_pred: &MxArray,
    sigma: f64,
    height: u32,
    width: u32,
) -> Result<MxArray> {
    build_preview_with_downsampler(vae, latents, noise_pred, sigma, height, width, None)
}

/// Lazy `[1, h, w, 3]` uint8 preview of the clean Qwen-Image 2.1 picture that `noise_pred`
/// implies at `sigma`, reusing an optional precomputed [`PreviewDownsampler`].
pub(super) fn build_preview_21_with_downsampler(
    vae: &AutoencoderKLQwenImage21,
    latents: &MxArray,
    noise_pred: &MxArray,
    sigma: f64,
    height: u32,
    width: u32,
    downsampler: Option<&PreviewDownsampler>,
) -> Result<MxArray> {
    let lat_f32 = ensure_f32(latents)?;
    let pred_f32 = ensure_f32(noise_pred)?;
    let x0 = lat_f32.sub(&pred_f32.mul_scalar(sigma)?)?;
    let h_lat = (height / 16) as usize;
    let w_lat = (width / 16) as usize;
    let cells = unpack_latents_21_nhwc(&x0, h_lat, w_lat)?;
    let small = match downsampler {
        Some(ds) => ds.downsample(&cells)?,
        None => {
            let shape = cells.shape()?;
            let ds = PreviewDownsampler::new(
                shape[1] as usize,
                shape[2] as usize,
                PREVIEW_LATENT_SIDE_21,
            )?;
            ds.downsample(&cells)?
        }
    };

    let decoded = vae.decode(&small)?;
    let rgba = ensure_f32(&decoded)?.clip(Some(-1.0), Some(1.0))?;
    // Algebraically exact RGBA-over-white compositing + [-1, 1] -> [0, 255] uint8 in one pass:
    //   a01      = (alpha + 1) * 0.5   in [0, 1]
    //   rgb_comp = rgb * a01 + (1 - a01) = 1 + (rgb - 1) * a01   in [-1, 1]
    //   u8_f32   = (rgb_comp + 1) * 127.5 = 255 + (rgb - 1) * ((alpha + 1) * 63.75) in [0, 255]
    let rgb = rgba.slice_axis(3, 0, 3)?;
    let alpha = rgba.slice_axis(3, 3, 4)?;
    let a_scale = alpha.add_scalar(1.0)?.mul_scalar(63.75)?;
    rgb.sub_scalar(1.0)?
        .mul(&a_scale)?
        .add_scalar(255.0)?
        .round()?
        .astype(DType::Uint8)
}

/// Lazy `[1, h, w, 3]` uint8 preview of the clean Qwen-Image 2.1 picture that `noise_pred`
/// implies at `sigma`: `x0 = x_sigma - sigma * pred`, unpacked to `[1, H/16, W/16, 64]`,
/// area-downsampled to at most [`PREVIEW_LATENT_SIDE_21`] latent cells on its longest side,
/// decoded to RGBA in `[-1, 1]`, composited over white, and quantized to `[0, 255]` RGB uint8
/// compatible directly with [`encode_preview`].
pub fn build_preview_21(
    vae: &AutoencoderKLQwenImage21,
    latents: &MxArray,
    noise_pred: &MxArray,
    sigma: f64,
    height: u32,
    width: u32,
) -> Result<MxArray> {
    build_preview_21_with_downsampler(vae, latents, noise_pred, sigma, height, width, None)
}

/// Encode an evaluated [`build_preview`] or [`build_preview_21`] array.
pub fn encode_preview(rgb: &MxArray) -> Result<QwenImagePreview> {
    let shape = rgb.shape()?;
    let (height, width) = (shape[1] as u32, shape[2] as u32);
    Ok(QwenImagePreview {
        jpeg: encode_jpeg(&rgb.to_uint8()?, width, height)?,
        width,
        height,
    })
}

/// Target `(width, height)` of a thumbnail fitting within [`THUMBNAIL_SIDE`] px on its longest side.
pub(super) fn thumbnail_dims(width: u32, height: u32) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= THUMBNAIL_SIDE {
        return (width, height);
    }
    let fit = |side: u32| {
        ((u64::from(side) * u64::from(THUMBNAIL_SIDE) + u64::from(longest / 2))
            / u64::from(longest))
        .max(1) as u32
    };
    (fit(width), fit(height))
}

/// `rgb` as a JPEG of at most [`THUMBNAIL_SIDE`] px on its longest side.
pub(super) fn encode_thumbnail(rgb: &RgbImage) -> Result<Vec<u8>> {
    let (width, height) = rgb.dimensions();
    let (tw, th) = thumbnail_dims(width, height);
    if tw == width && th == height {
        return encode_jpeg(rgb.as_raw(), width, height);
    }
    let small = resize(rgb, tw, th, FilterType::Triangle);
    encode_jpeg(small.as_raw(), small.width(), small.height())
}

pub(super) fn encode_jpeg(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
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

        assert_eq!(preview_latent_dims_21(64, 64), (24, 24));
        assert_eq!(preview_latent_dims_21(32, 64), (12, 24));
        assert_eq!(preview_latent_dims_21(64, 32), (24, 12));
        assert_eq!(preview_latent_dims_21(16, 10), (16, 10));
        assert_eq!(preview_latent_dims_21(256, 2), (24, 1));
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
