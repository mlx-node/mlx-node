//! End-to-end Qwen-Image inference pipelines:
//! - Text-to-Image (`Qwen-Image-2512`, 50-step base or 4-step LightX2V Lightning)
//! - Multi-image Editing (`Qwen-Image-Edit-2511`, `zero_cond_t = true`, 40-step base or 4-step Lightning)
//! - Optional sequential CPU/VRAM offload (`offload = true`) that loads each stage
//!   (VAE encode -> Qwen2.5-VL encoder -> MMDiT transformer -> VAE decode) on demand,
//!   materializes outputs, drops the stage weights, and drains MLX's caching allocator.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, GenericImageView, ImageEncoder, RgbImage};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use rand::RngExt;
use tokenizers::Tokenizer;
use tracing::{info, warn};

use crate::array::{DType, MxArray, clear_cache, synchronize_and_clear_cache};
use crate::models::qwen2_5_vl::{Qwen2_5VlEncoder, Qwen2_5VlVisionConfig, smart_resize};
use crate::tokenizer::load_hf_tokenizer_from_dir;
use crate::utils::gguf::parse_gguf;
use crate::vision::validate::{
    MAX_IMAGE_BYTES, validate_and_decode_image_bytes_upright, validate_image_header_dimensions,
};

use super::config::{FlowMatchSchedulerConfig, QwenImageTransformerConfig, QwenImageVaeConfig};
use super::lora::LoraCollection;
use super::pipeline_21::QwenImage21Pipeline;
use super::run::{
    PREVIEW_LATENT_SIDE, PreviewDownsampler, QwenImageRun, build_preview_with_downsampler,
    encode_preview, encode_thumbnail,
};
use super::scheduler::FlowMatchEulerDiscreteScheduler;
use super::transformer::{
    QwenImageTransformer, infer_num_layers_from_gguf, known_lora_target_dims,
};
use super::transformer_21::is_qwen_image_21_transformer_gguf;
use super::vae::{AutoencoderKLQwenImage, pack_latents_nhwc, unpack_latents_nhwc};

/// Official `diffusers` prompt template for `Qwen-Image-2512` text-to-image generation.
pub const T2I_PROMPT_TEMPLATE: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// Number of leading template tokens dropped from `Qwen2.5-VL` hidden states for T2I.
pub const T2I_DROP_PREFIX: usize = 34;

/// Official `diffusers` prompt template for `Qwen-Image-Edit-2511` multimodal editing.
pub const EDIT_PROMPT_TEMPLATE: &str = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// Number of leading template tokens dropped from `Qwen2.5-VL` hidden states for Edit-2511.
pub const EDIT_DROP_PREFIX: usize = 64;

/// Target pixel area for condition images fed to the `Qwen2.5-VL` vision tower (`384 * 384`).
pub const CONDITION_IMAGE_AREA: f64 = (384 * 384) as f64;

/// Target pixel area for condition images fed to the VAE and default Edit output resolution (`1024 * 1024`).
pub const VAE_IMAGE_AREA: f64 = (1024 * 1024) as f64;

/// Maximum prompt tokens retained after dropping the T2I template prefix (`diffusers` default).
pub const MAX_PROMPT_TOKENS: usize = 1024;

/// Maximum allowed UTF-8 byte length for a prompt or negative prompt (64 KiB).
pub const MAX_PROMPT_BYTES: usize = 64 * 1024;

/// Maximum allowed expanded sequence length (text + merged vision tokens) in `edit()`.
pub const MAX_EDIT_TOTAL_TOKENS: usize = 8192;

/// Maximum allowed denoising inference steps for `generate()` and `edit()`.
pub const MAX_INFERENCE_STEPS: u32 = 200;

/// Minimum allowed output image dimension (width or height) in pixels.
pub const MIN_IMAGE_DIM: u32 = 16;

/// Maximum allowed output image dimension (width or height) in pixels.
pub const MAX_IMAGE_DIM: u32 = 4096;

/// Maximum allowed total output pixels (`width * height`).
pub const MAX_OUTPUT_PIXELS: u64 = 4096 * 4096;

/// Maximum allowed reference images in a single `edit()` request.
pub const MAX_EDIT_IMAGES: usize = 16;

/// Maximum allowed encoded byte size per input image buffer (32 MiB, aligned with vision preflight).
pub const MAX_INPUT_IMAGE_BYTES: usize = MAX_IMAGE_BYTES;

/// Maximum allowed total encoded byte size across all input image buffers (256 MiB).
pub const MAX_TOTAL_INPUT_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// Maximum allowed cumulative decoded pixel area across all reference images in `edit()` (128 MP).
pub const MAX_TOTAL_DECODED_PIXELS: u64 = 128_000_000;

/// Maximum per-axis dimension accepted for source reference images in `edit()`.
pub(super) const MAX_SOURCE_IMAGE_DIM: u32 = 16_384;

/// Maximum estimated concurrent decoded pixels across parallel `edit()` decode workers
/// (~128 MiB RGBA8 live across workers: 32 MP images decode 1 at a time, 1-8 MP run 4x parallel).
pub(super) const MAX_CONCURRENT_DECODE_PIXELS: u64 = 32_000_000;

/// Minimum allowed target pixel area for VAE reference image encoding in `edit()` (`32 * 32`).
pub const MIN_REF_IMAGE_AREA: u32 = 32 * 32;

/// Maximum allowed target pixel area for VAE reference image encoding in `edit()` (`1024 * 1024`,
/// matching diffusers `VAE_IMAGE_AREA` so VAE mid-block attention stays bounded at `128x128`).
pub const MAX_REF_IMAGE_AREA: u32 = 1024 * 1024;

/// Maximum allowed total packed image tokens (target + all reference images) fed to the MMDiT
/// denoiser in `edit()`.
pub const MAX_DENOISER_IMAGE_TOKENS: usize = 32_768;

/// Sentinel tensor present in `Qwen-Image-Edit-2511` GGUFs indicating `zero_cond_t = true`.
const ZERO_COND_T_SENTINEL: &str = "__index_timestep_zero__";

/// Mask keeping randomly generated seeds within JavaScript's exact 53-bit safe integer range.
pub(super) const JS_SAFE_SEED_MASK: u64 = 0x001F_FFFF_FFFF_FFFF;

/// Validate that denoising `steps` is within `1..=MAX_INFERENCE_STEPS`.
pub fn validate_inference_steps(steps: u32) -> Result<()> {
    if steps == 0 || steps > MAX_INFERENCE_STEPS {
        return Err(Error::new(
            Status::InvalidArg,
            format!("QwenImagePipeline: steps must be in 1..={MAX_INFERENCE_STEPS}, got {steps}"),
        ));
    }
    Ok(())
}

/// Validate that `true_cfg_scale` is finite and non-negative.
pub fn validate_true_cfg_scale(true_cfg_scale: f32) -> Result<()> {
    if !true_cfg_scale.is_finite() || true_cfg_scale < 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline: true_cfg_scale must be finite and >= 0, got {true_cfg_scale}"
            ),
        ));
    }
    Ok(())
}

/// Validate output image `(width, height)` against dimension and pixel-budget bounds.
pub fn validate_output_dimensions(
    width: u32,
    height: u32,
    require_multiple_of_16: bool,
) -> Result<()> {
    if !(MIN_IMAGE_DIM..=MAX_IMAGE_DIM).contains(&width)
        || !(MIN_IMAGE_DIM..=MAX_IMAGE_DIM).contains(&height)
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline: width ({width}) and height ({height}) must be in {MIN_IMAGE_DIM}..={MAX_IMAGE_DIM}"
            ),
        ));
    }
    if require_multiple_of_16 && (!width.is_multiple_of(16) || !height.is_multiple_of(16)) {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline: width ({width}) and height ({height}) must be multiples of 16"
            ),
        ));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("QwenImagePipeline: pixel count overflow for {width}x{height}"),
            )
        })?;
    if pixels > MAX_OUTPUT_PIXELS {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline: output area {width}x{height} ({pixels} px) exceeds max {MAX_OUTPUT_PIXELS} px"
            ),
        ));
    }
    Ok(())
}

/// Validate encoded reference image buffers for `edit()` (count, non-empty, per-image & total byte limits).
pub fn validate_edit_image_buffers(images: &[Vec<u8>]) -> Result<()> {
    if images.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "QwenImagePipeline::edit requires at least one input image",
        ));
    }
    if images.len() > MAX_EDIT_IMAGES {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline::edit accepts at most {MAX_EDIT_IMAGES} input images, got {}",
                images.len()
            ),
        ));
    }
    let mut total_bytes: usize = 0;
    for (idx, bytes) in images.iter().enumerate() {
        if bytes.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                format!("QwenImagePipeline::edit: input image {idx} is empty"),
            ));
        }
        if bytes.len() > MAX_INPUT_IMAGE_BYTES {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImagePipeline::edit: input image {idx} size {} bytes exceeds max {MAX_INPUT_IMAGE_BYTES} bytes",
                    bytes.len()
                ),
            ));
        }
        total_bytes = total_bytes
            .checked_add(bytes.len())
            .filter(|&sum| sum <= MAX_TOTAL_INPUT_IMAGE_BYTES)
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImagePipeline::edit: total input image bytes exceed max {MAX_TOTAL_INPUT_IMAGE_BYTES} bytes"
                    ),
                )
            })?;
    }
    Ok(())
}

/// Validate per-image source dimensions `(w, h)` (non-zero, no overflow, axis `<= 16_384`,
/// aspect ratio `<= 200:1`) and return `w * h`.
pub(super) fn validate_source_image_dimensions(
    w: u32,
    h: u32,
    idx: usize,
    label: &str,
) -> Result<u64> {
    if w == 0 || h == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{label}: input image {idx} has zero dimension ({w}x{h})"),
        ));
    }
    let img_pixels = u64::from(w).checked_mul(u64::from(h)).ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            format!("{label}: input image {idx} pixel count overflow ({w}x{h})"),
        )
    })?;
    let (max_dim, min_dim) = if w >= h { (w, h) } else { (h, w) };
    if max_dim > MAX_SOURCE_IMAGE_DIM || u64::from(max_dim) > u64::from(min_dim) * 200 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{label}: input image {idx} dimensions ({w}x{h}) exceed max axis {MAX_SOURCE_IMAGE_DIM} or 200:1 aspect ratio"
            ),
        ));
    }
    Ok(img_pixels)
}

/// Fast header-only preflight over all `edit()` reference images BEFORE decoding any pixels:
/// - Validates format, payload byte cap, and header dimensions (EXIF-oriented, zero pixel decode)
/// - Enforces per-image axis (`<= 16_384`) and aspect-ratio (`<= 200:1`) caps
/// - Enforces cumulative pixel budget (`<= MAX_TOTAL_DECODED_PIXELS`, 128 MP)
///
/// Returns `max_img_pixels` across the batch so callers can cap concurrent decode workers.
pub(super) fn preflight_edit_image_headers(images: &[Vec<u8>], label: &str) -> Result<u64> {
    let mut preflight_total_pixels: u64 = 0;
    let mut max_img_pixels: u64 = 1;
    for (idx, bytes) in images.iter().enumerate() {
        let (w, h) = validate_image_header_dimensions(bytes, true).map_err(|e| {
            Error::new(
                Status::InvalidArg,
                format!("{} ({label}: input image {idx})", e.reason),
            )
        })?;
        let img_pixels = validate_source_image_dimensions(w, h, idx, label)?;
        preflight_total_pixels = preflight_total_pixels
            .checked_add(img_pixels)
            .filter(|&sum| sum <= MAX_TOTAL_DECODED_PIXELS)
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "{label}: cumulative decoded pixels exceed max {MAX_TOTAL_DECODED_PIXELS} px"
                    ),
                )
            })?;
        max_img_pixels = max_img_pixels.max(img_pixels);
    }
    Ok(max_img_pixels)
}

/// Bound parallel decode workers by both host parallelism and estimated live decoded pixels
/// (`MAX_CONCURRENT_DECODE_PIXELS / max_img_pixels`, clamped to `1..=4`).
pub(super) fn edit_decode_worker_count(
    num_images: usize,
    max_img_pixels: u64,
    available_parallelism: usize,
) -> usize {
    let pixel_capped = (MAX_CONCURRENT_DECODE_PIXELS / max_img_pixels.max(1)).clamp(1, 4) as usize;
    available_parallelism
        .clamp(1, 4)
        .min(num_images.max(1))
        .min(pixel_capped)
}

/// Validate UTF-8 byte lengths of `prompt` and optional `negative_prompt` before formatting or tokenizing.
pub fn validate_prompt_bytes(prompt: &str, negative_prompt: Option<&str>) -> Result<()> {
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline: prompt length {} bytes exceeds max {MAX_PROMPT_BYTES} bytes",
                prompt.len()
            ),
        ));
    }
    if let Some(neg) = negative_prompt
        && neg.len() > MAX_PROMPT_BYTES
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline: negative_prompt length {} bytes exceeds max {MAX_PROMPT_BYTES} bytes",
                neg.len()
            ),
        ));
    }
    Ok(())
}

/// Validate all parameters for [`QwenImagePipeline::generate`] prior to allocating tensors or running models.
pub fn validate_generate_params(params: &QwenImageGenerateParams) -> Result<()> {
    validate_prompt_bytes(&params.prompt, params.negative_prompt.as_deref())?;
    validate_inference_steps(params.steps)?;
    validate_true_cfg_scale(params.true_cfg_scale)?;
    validate_output_dimensions(params.width, params.height, true)?;
    Ok(())
}

/// Validate that `ref_image_area` is within `MIN_REF_IMAGE_AREA..=MAX_REF_IMAGE_AREA`.
pub fn validate_ref_image_area(ref_image_area: u32) -> Result<()> {
    if !(MIN_REF_IMAGE_AREA..=MAX_REF_IMAGE_AREA).contains(&ref_image_area) {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline::edit: ref_image_area ({ref_image_area}) must be in {MIN_REF_IMAGE_AREA}..={MAX_REF_IMAGE_AREA}"
            ),
        ));
    }
    Ok(())
}

/// The size of one of `images` references when the caller names no area: 1 MP, or the largest one that leaves room for
/// the others and `target_tokens` in [`MAX_DENOISER_IMAGE_TOKENS`].
pub(super) fn default_reference_size(
    ratio: f64,
    images: usize,
    target_tokens: usize,
) -> (u32, u32) {
    let share = MAX_DENOISER_IMAGE_TOKENS.saturating_sub(target_tokens) / images.max(1);
    let mut area = VAE_IMAGE_AREA;
    loop {
        let (w, h) = calculate_dimensions(area, ratio);
        if (w / 16) as usize * (h / 16) as usize <= share || area < f64::from(MIN_REF_IMAGE_AREA) {
            return (w, h);
        }
        area *= 0.98;
    }
}

/// Validate all parameters for [`QwenImagePipeline::edit`] prior to decoding images or running models.
pub fn validate_edit_params(params: &QwenImageEditParams) -> Result<()> {
    validate_prompt_bytes(&params.prompt, params.negative_prompt.as_deref())?;
    validate_edit_image_buffers(&params.images)?;
    validate_inference_steps(params.steps)?;
    validate_true_cfg_scale(params.true_cfg_scale)?;
    if let Some(area) = params.ref_image_area {
        validate_ref_image_area(area)?;
    }
    match (params.width, params.height) {
        (Some(w), Some(h)) => validate_output_dimensions(w, h, false)?,
        (Some(w), None) => {
            if !(MIN_IMAGE_DIM..=MAX_IMAGE_DIM).contains(&w) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImagePipeline::edit: width ({w}) must be in {MIN_IMAGE_DIM}..={MAX_IMAGE_DIM}"
                    ),
                ));
            }
        }
        (None, Some(h)) => {
            if !(MIN_IMAGE_DIM..=MAX_IMAGE_DIM).contains(&h) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImagePipeline::edit: height ({h}) must be in {MIN_IMAGE_DIM}..={MAX_IMAGE_DIM}"
                    ),
                ));
            }
        }
        (None, None) => {}
    }
    Ok(())
}

/// Compute aspect-ratio-preserving `(width, height)` with approximate area `target_area`,
/// rounding both dimensions to the nearest multiple of 32 (clamped `>= 32`).
///
/// Matches `diffusers` `QwenImageEditPlusPipeline` `calculate_dimensions(target_area, ratio)`.
pub fn calculate_dimensions(target_area: f64, ratio: f64) -> (u32, u32) {
    let safe_area = if target_area.is_finite() && target_area > 0.0 {
        target_area
    } else {
        VAE_IMAGE_AREA
    };
    let safe_ratio = if ratio.is_finite() && ratio > 0.0 {
        ratio
    } else {
        1.0
    };

    let width = (safe_area * safe_ratio).sqrt();
    let height = width / safe_ratio;

    let w = ((width / 32.0).round() as u32).saturating_mul(32).max(32);
    let h = ((height / 32.0).round() as u32).saturating_mul(32).max(32);
    (w, h)
}

/// `img` turned the way the EXIF orientation of `bytes` says: cameras store a sideways picture and a tag.
#[cfg(test)]
fn upright(mut img: DynamicImage, bytes: &[u8]) -> DynamicImage {
    use image::{ImageDecoder, ImageReader};
    let orientation = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()
        .and_then(|reader| reader.into_decoder().ok())
        .and_then(|mut decoder| decoder.orientation().ok());
    if let Some(orientation) = orientation {
        img.apply_orientation(orientation);
    }
    img
}

/// Resize `img` directly to `(width, height)` as `DynamicImage::ImageRgb8` using
/// bicubic (`FilterType::CatmullRom`) filtering.
///
/// Unlike `DynamicImage::resize_exact` (which widens RGB8 inputs to RGBA8 and
/// filters 4 channels), resizing `RgbImage` directly filters 3 channels and keeps
/// `ImageRgb8` so downstream `image_to_vae_nhwc` and `preprocess_condition_image`
/// hit their zero-copy RGB8 fast paths.
fn resize_to_rgb8(img: &DynamicImage, width: u32, height: u32) -> DynamicImage {
    match img {
        DynamicImage::ImageRgb8(rgb) => DynamicImage::ImageRgb8(image::imageops::resize(
            rgb,
            width,
            height,
            FilterType::CatmullRom,
        )),
        other => DynamicImage::ImageRgb8(image::imageops::resize(
            &other.to_rgb8(),
            width,
            height,
            FilterType::CatmullRom,
        )),
    }
}

/// Convert a `DynamicImage` into an FP32 NHWC tensor `[1, H, W, 3]` scaled to `[-1.0, 1.0]`
/// for [`AutoencoderKLQwenImage::encode`].
pub fn image_to_vae_nhwc(img: &DynamicImage) -> Result<MxArray> {
    let owned_rgb;
    let rgb: &RgbImage = match img {
        DynamicImage::ImageRgb8(buf) => buf,
        other => {
            owned_rgb = other.to_rgb8();
            &owned_rgb
        }
    };
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("image_to_vae_nhwc: image has zero dimension ({w}x{h})"),
        ));
    }

    // Upload raw RGB8 bytes (4x smaller than a CPU Vec<f32>) and normalize
    // `(byte / 127.5) - 1.0` in Float32 on GPU (exact bit-for-bit match to [-1.0, 1.0]).
    let u8_arr = MxArray::from_uint8(rgb.as_raw(), &[1, h as i64, w as i64, 3])?;
    u8_arr.div_scalar(127.5)?.sub_scalar(1.0)
}

/// Convert a decoded NHWC image `[1, H, W, 3]` in `[-1.0, 1.0]` into PNG-encoded bytes.
pub fn vae_nhwc_to_png(img_nhwc: &MxArray) -> Result<Vec<u8>> {
    encode_png(&vae_nhwc_to_rgb(img_nhwc)?)
}

fn vae_nhwc_to_rgb(img_nhwc: &MxArray) -> Result<RgbImage> {
    let shape = img_nhwc.shape()?;
    if shape.len() != 4 || shape[0] != 1 || shape[3] != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "vae_nhwc_to_png: expected shape [1, H, W, 3], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    let h = u32::try_from(shape[1]).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("vae_nhwc_to_png: invalid height {}", shape[1]),
        )
    })?;
    let w = u32::try_from(shape[2]).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("vae_nhwc_to_png: invalid width {}", shape[2]),
        )
    })?;
    if h == 0 || w == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("vae_nhwc_to_png: image has zero dimension ({w}x{h})"),
        ));
    }

    // Convert [-1, 1] -> [0, 255] uint8 on GPU (replacing any non-finite values with 0.0)
    // so the GPU->CPU copy is 4x smaller than copying Float32 pixels.
    // On Metal, a single fused AOT kernel (`mlx_qwen_image_to_rgb_u8`) replaces all 7 ops.
    let metal_u8 = if crate::accelerator::metal_ops_available() {
        // SAFETY: `img_nhwc` is a live `MxArray` handle; C++ validates dtype and returns null on miss.
        let handle = unsafe { sys::mlx_qwen_image_to_rgb_u8(img_nhwc.as_raw_ptr().cast_const()) };
        if !handle.is_null() {
            Some(MxArray::from_handle(handle, "qwen_image_to_rgb_u8")?)
        } else {
            None
        }
    } else {
        None
    };
    let u8_img = match metal_u8 {
        Some(arr) => arr,
        None => {
            let f32_img = if img_nhwc.dtype()? == DType::Float32 {
                img_nhwc.clone()
            } else {
                img_nhwc.astype(DType::Float32)?
            };
            // Keep `.clip(Some(-1.0), Some(1.0))` for public API safety; values in [-1, 1] map
            // monotonically into [0.0, 255.0], so no second [0, 255] clip pass is needed.
            let zero = MxArray::scalar_float(0.0)?;
            let finite_img = f32_img.isfinite()?.where_(&f32_img, &zero)?;
            finite_img
                .clip(Some(-1.0), Some(1.0))?
                .add_scalar(1.0)?
                .mul_scalar(127.5)?
                .round()?
                .astype(DType::Uint8)?
        }
    };
    let rgb_bytes = u8_img.to_uint8()?;

    RgbImage::from_raw(w, h, rgb_bytes).ok_or_else(|| {
        Error::from_reason(format!(
            "vae_nhwc_to_png: pixel buffer size mismatch for {w}x{h} RGB image"
        ))
    })
}

fn encode_png(rgb: &RgbImage) -> Result<Vec<u8>> {
    // Pre-allocate and use single-pass `Up` PNG filtering instead of `PngEncoder::new`'s
    // 5-pass `Adaptive` filter search (100% lossless PNG, ~5-8 ms faster at 1024²).
    let mut png_bytes = Vec::with_capacity(rgb.as_raw().len());
    let encoder = PngEncoder::new_with_quality(
        Cursor::new(&mut png_bytes),
        CompressionType::Fast,
        PngFilterType::Up,
    );
    encoder
        .write_image(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            ExtendedColorType::Rgb8,
        )
        .map_err(|e| Error::from_reason(format!("Failed to encode PNG image: {e}")))?;
    Ok(png_bytes)
}

/// Apply Qwen-Image True CFG combination with per-token channel L2 norm rescaling in FP32:
/// `comb = neg + scale * (cond - neg)`
/// `out  = comb * (norm(cond, dim=-1) / (norm(comb, dim=-1) + 1e-12))`
pub fn apply_cfg_norm_rescale(
    cond_pred: &MxArray,
    neg_pred: &MxArray,
    true_cfg_scale: f32,
) -> Result<MxArray> {
    let cond_f32 = if cond_pred.dtype()? == DType::Float32 {
        cond_pred.clone()
    } else {
        cond_pred.astype(DType::Float32)?
    };
    let neg_f32 = if neg_pred.dtype()? == DType::Float32 {
        neg_pred.clone()
    } else {
        neg_pred.astype(DType::Float32)?
    };

    let diff = cond_f32.sub(&neg_f32)?;
    let comb = neg_f32.add(&diff.mul_scalar(f64::from(true_cfg_scale))?)?;

    let cond_norm = cond_f32.square()?.sum(Some(&[-1]), Some(true))?.sqrt()?;
    let comb_norm = comb
        .square()?
        .sum(Some(&[-1]), Some(true))?
        .sqrt()?
        .add_scalar(1e-12)?;
    comb.mul(&cond_norm.div(&comb_norm)?)
}

/// Configuration for loading [`QwenImagePipeline`].
#[derive(Debug, Clone)]
pub struct QwenImagePipelineConfig {
    /// Path to the Qwen-Image MMDiT transformer `.gguf` file (`2512` or `Edit-2511`).
    pub transformer_path: PathBuf,
    /// Path to the `Qwen2.5-VL-7B` text encoder `.gguf` file.
    pub text_encoder_path: PathBuf,
    /// Optional path to the `Qwen2.5-VL` vision projector (`mmproj`) `.gguf` file (required for `edit`).
    pub mmproj_path: Option<PathBuf>,
    /// Path to the `AutoencoderKLQwenImage` `.safetensors` file (Diffusers or ComfyUI layout).
    pub vae_path: PathBuf,
    /// Path to the HuggingFace tokenizer directory (`tokenizer.json` or `vocab.json` + `merges.txt`).
    pub tokenizer_dir: PathBuf,
    /// Optional path to a LoRA `.safetensors` file (e.g. LightX2V Lightning 4-step LoRA).
    pub lora_path: Option<PathBuf>,
    /// LoRA scaling multiplier (typically `1.0`).
    pub lora_strength: f32,
    /// Enable LightX2V Lightning scheduler preset (`mu = ln(3)`, `shift_terminal = None`).
    pub lightning: bool,
    /// Sequential CPU/VRAM offload: load each stage on demand, drop it, and clear MLX cache.
    pub offload: bool,
    /// Optional explicit path to `transformer/config.json` (auto-discovered if `None`).
    pub transformer_config_path: Option<PathBuf>,
    /// Optional explicit path to `vae/config.json` (auto-discovered if `None`).
    pub vae_config_path: Option<PathBuf>,
    /// Optional explicit path to `scheduler/scheduler_config.json` (auto-discovered if `None`).
    pub scheduler_config_path: Option<PathBuf>,
}

/// Pure-Rust parameters for text-to-image generation (`Qwen-Image-2512`).
#[derive(Debug, Clone)]
pub struct QwenImageGenerateParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub true_cfg_scale: f32,
    pub seed: Option<u64>,
}

/// Pure-Rust parameters for multi-image editing (`Qwen-Image-Edit-2511`).
#[derive(Debug, Clone)]
pub struct QwenImageEditParams {
    pub images: Vec<Vec<u8>>,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub ref_image_area: Option<u32>,
    pub steps: u32,
    pub true_cfg_scale: f32,
    pub seed: Option<u64>,
}

/// Pure-Rust output from [`QwenImagePipeline::generate`] or [`QwenImagePipeline::edit`].
#[derive(Debug, Clone)]
pub struct QwenImageOutput {
    pub png: Vec<u8>,
    /// JPEG of the picture, at most [`THUMBNAIL_SIDE`] px on its longest side.
    pub thumbnail: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub steps: u32,
    pub encode_ms: f64,
    pub denoise_ms: f64,
    pub decode_ms: f64,
}

/// End-to-end Qwen-Image v1 (`Qwen-Image-2512` T2I / `Qwen-Image-Edit-2511`) inference pipeline
/// with optional sequential offload.
pub struct QwenImageV1Pipeline {
    config: QwenImagePipelineConfig,
    vae_config: QwenImageVaeConfig,
    scheduler_config: FlowMatchSchedulerConfig,
    transformer_config: Option<QwenImageTransformerConfig>,
    effective_transformer_config: QwenImageTransformerConfig,
    is_edit_model: bool,
    tokenizer: Tokenizer,
    text_encoder: Option<Qwen2_5VlEncoder>,
    vae: Option<AutoencoderKLQwenImage>,
    transformer: Option<QwenImageTransformer>,
    lora: Option<LoraCollection>,
    wired: Option<std::sync::Arc<crate::stream::WiredResidency>>,
}

enum QwenImagePipelineInner {
    V1(Box<QwenImageV1Pipeline>),
    V21(Box<QwenImage21Pipeline>),
}

/// End-to-end Qwen-Image inference pipeline supporting `Qwen-Image-2512` T2I,
/// `Qwen-Image-Edit-2511` multi-image editing, and unified `Qwen-Image-2.1`
/// (auto-detected from the transformer GGUF header) with optional sequential offload.
pub struct QwenImagePipeline {
    inner: QwenImagePipelineInner,
}

pub(super) fn ensure_file_exists(path: &Path, label: &str) -> Result<()> {
    if !path.is_file() {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{label} file not found: {}", path.display()),
        ));
    }
    Ok(())
}

pub(super) fn ensure_dir_exists(path: &Path, label: &str) -> Result<()> {
    if !path.is_dir() {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{label} directory not found: {}", path.display()),
        ));
    }
    Ok(())
}

pub(super) fn resolve_optional_config<T, F>(
    explicit: Option<&Path>,
    candidates: &[PathBuf],
    loader: F,
    label: &str,
) -> Result<Option<T>>
where
    F: Fn(&Path) -> Result<T>,
{
    if let Some(path) = explicit {
        ensure_file_exists(path, label)?;
        return Ok(Some(loader(path)?));
    }
    for candidate in candidates {
        if candidate.is_file() {
            return Ok(Some(loader(candidate)?));
        }
    }
    Ok(None)
}

pub(super) fn tokenize_formatted(
    tokenizer: &Tokenizer,
    formatted: &str,
    max_len: Option<usize>,
) -> Result<Vec<u32>> {
    // `add_special_tokens = false`: HuggingFace `AddedVocabulary` still matches special tokens
    // such as `<|im_start|>`, `<|im_end|>`, `<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`
    // to their exact token IDs while preventing any post-processor from injecting extra BOS/EOS.
    let encoding = tokenizer
        .encode(formatted, false)
        .map_err(|e| Error::from_reason(format!("Failed to tokenize Qwen-Image prompt: {e}")))?;
    let mut ids = encoding.get_ids().to_vec();
    if let Some(limit) = max_len
        && ids.len() > limit
    {
        ids.truncate(limit);
    }
    Ok(ids)
}

fn encode_t2i_prompts(
    encoder: &Qwen2_5VlEncoder,
    tokenizer: &Tokenizer,
    prompt: &str,
    negative_prompt: Option<&str>,
) -> Result<(MxArray, Option<MxArray>)> {
    let formatted = T2I_PROMPT_TEMPLATE.replacen("{}", prompt, 1);
    let max_len = MAX_PROMPT_TOKENS + T2I_DROP_PREFIX;
    let ids = tokenize_formatted(tokenizer, &formatted, Some(max_len))?;
    let prompt_embeds = encoder.encode_text(&ids, T2I_DROP_PREFIX)?;

    let neg_embeds = match negative_prompt {
        Some(neg) => {
            let neg_formatted = T2I_PROMPT_TEMPLATE.replacen("{}", neg, 1);
            let neg_ids = tokenize_formatted(tokenizer, &neg_formatted, Some(max_len))?;
            Some(encoder.encode_text(&neg_ids, T2I_DROP_PREFIX)?)
        }
        None => None,
    };

    if let Some(ref neg) = neg_embeds {
        MxArray::eval_arrays_with_context(&[&prompt_embeds, neg], "qwen_image_t2i_encode")?;
    } else {
        MxArray::eval_arrays_with_context(&[&prompt_embeds], "qwen_image_t2i_encode")?;
    }
    Ok((prompt_embeds, neg_embeds))
}

fn count_merged_vision_tokens(
    vlm_images: &[DynamicImage],
    vision_cfg: &Qwen2_5VlVisionConfig,
) -> Result<usize> {
    let factor = vision_cfg.resize_factor();
    if factor == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "QwenImagePipeline::edit: invalid vision resize_factor 0",
        ));
    }
    let mut total: usize = 0;
    for img in vlm_images {
        let (orig_w, orig_h) = img.dimensions();
        let (h_bar, w_bar) = smart_resize(
            orig_h,
            orig_w,
            factor,
            vision_cfg.min_pixels,
            vision_cfg.max_pixels,
        )?;
        let merged = ((h_bar / factor) as usize)
            .checked_mul((w_bar / factor) as usize)
            .ok_or_else(|| {
                Error::from_reason("QwenImagePipeline::edit: vision token count overflow")
            })?;
        total = total.checked_add(merged).ok_or_else(|| {
            Error::from_reason("QwenImagePipeline::edit: total vision token count overflow")
        })?;
    }
    Ok(total)
}

fn validate_edit_expanded_tokens(
    ids: &[u32],
    num_images: usize,
    total_vision_tokens: usize,
    label: &str,
) -> Result<()> {
    let text_tokens = ids.len().saturating_sub(num_images);
    let expanded_tokens = text_tokens
        .checked_add(total_vision_tokens)
        .ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("QwenImagePipeline::edit: {label} expanded token count overflow"),
            )
        })?;
    if expanded_tokens > MAX_EDIT_TOTAL_TOKENS {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImagePipeline::edit: {label} expanded sequence length ({expanded_tokens} tokens = {text_tokens} text + {total_vision_tokens} vision) exceeds max {MAX_EDIT_TOTAL_TOKENS} tokens"
            ),
        ));
    }
    Ok(())
}

fn encode_edit_prompts(
    encoder: &Qwen2_5VlEncoder,
    tokenizer: &Tokenizer,
    vlm_images: &[DynamicImage],
    base_img_prompt: &str,
    prompt: &str,
    negative_prompt: Option<&str>,
    pending_image_latents: Option<&MxArray>,
) -> Result<(MxArray, Option<MxArray>)> {
    let user_content = format!("{base_img_prompt}{prompt}");
    let formatted = EDIT_PROMPT_TEMPLATE.replacen("{}", &user_content, 1);
    let ids = tokenize_formatted(tokenizer, &formatted, None)?;

    let neg_ids = match negative_prompt {
        Some(neg) => {
            let neg_user_content = format!("{base_img_prompt}{neg}");
            let neg_formatted = EDIT_PROMPT_TEMPLATE.replacen("{}", &neg_user_content, 1);
            Some(tokenize_formatted(tokenizer, &neg_formatted, None)?)
        }
        None => None,
    };

    // Enforce the expanded (text + merged vision) token budget for both positive and negative
    // prompts before running any multimodal forward pass.
    let total_vision_tokens =
        count_merged_vision_tokens(vlm_images, &encoder.config().vision_config)?;
    validate_edit_expanded_tokens(&ids, vlm_images.len(), total_vision_tokens, "prompt")?;
    if let Some(ref neg_ids) = neg_ids {
        validate_edit_expanded_tokens(
            neg_ids,
            vlm_images.len(),
            total_vision_tokens,
            "negative_prompt",
        )?;
    }

    let vision = encoder.encode_vision_images_async(vlm_images)?;
    let prompt_embeds = encoder.encode_multimodal_with_vision(&ids, &vision, EDIT_DROP_PREFIX)?;

    let neg_embeds = match neg_ids {
        Some(ref neg_ids) => {
            Some(encoder.encode_multimodal_with_vision(neg_ids, &vision, EDIT_DROP_PREFIX)?)
        }
        None => None,
    };

    let mut eval_targets: Vec<&MxArray> = Vec::with_capacity(3);
    eval_targets.push(&prompt_embeds);
    if let Some(ref neg) = neg_embeds {
        eval_targets.push(neg);
    }
    if let Some(pending) = pending_image_latents {
        eval_targets.push(pending);
    }
    MxArray::eval_arrays_with_context(&eval_targets, "qwen_image_edit_encode")?;
    crate::array::memory::synchronize_checked("qwen_image_edit_encode")?;
    Ok((prompt_embeds, neg_embeds))
}

fn encode_reference_vae_latents(
    vae: &AutoencoderKLQwenImage,
    vae_images: &[DynamicImage],
    sync_eval: bool,
) -> Result<MxArray> {
    let mut packed_refs = Vec::with_capacity(vae_images.len());
    let mut prev_packed: Option<MxArray> = None;
    let total_refs = vae_images.len();
    for (idx, img) in vae_images.iter().enumerate() {
        let nhwc = image_to_vae_nhwc(img)?;
        let latents = vae.encode(&nhwc)?;
        let packed = pack_latents_nhwc(&latents)?;
        // Double-buffered async submission across multiple reference images:
        // overlap CPU preprocessing of image `i + 1` with GPU VAE encoding of
        // image `i` while bounding in-flight VAE activations to at most 2 images.
        if idx + 1 < total_refs {
            MxArray::async_eval_arrays_with_context(&[&packed], "qwen_image_ref_vae_encode")?;
            if let Some(prev) = prev_packed.take() {
                MxArray::eval_arrays_with_context(&[&prev], "qwen_image_ref_vae_pipeline_wait")?;
            }
            prev_packed = Some(packed.clone());
        }
        packed_refs.push(packed);
    }

    let image_latents = if packed_refs.len() == 1 {
        packed_refs.remove(0)
    } else {
        let refs: Vec<&MxArray> = packed_refs.iter().collect();
        MxArray::concatenate_many(refs, Some(1))?
    };

    if sync_eval {
        MxArray::eval_arrays_with_context(&[&image_latents], "qwen_image_edit_vae_encode")?;
        crate::array::memory::synchronize_checked("qwen_image_edit_vae_encode")?;
    } else {
        // Resident mode on Metal: submit reference VAE encode asynchronously so GPU
        // VAE execution overlaps with CPU vision preprocessing and VLM graph submission.
        // `encode_edit_prompts` waits on `&image_latents` and runs `synchronize_checked`.
        MxArray::async_eval_arrays_with_context(&[&image_latents], "qwen_image_edit_vae_encode")?;
    }
    Ok(image_latents)
}

/// What a step preview needs besides the latents.
#[derive(Clone, Copy)]
struct PreviewTarget<'a> {
    vae: &'a AutoencoderKLQwenImage,
    height: u32,
    width: u32,
}

/// A submitted denoising step: its latents and, for a watched run, its preview.
pub(super) struct SubmittedStep {
    pub(super) latents: MxArray,
    pub(super) preview: Option<MxArray>,
}

impl SubmittedStep {
    pub(super) fn arrays(&self) -> Vec<&MxArray> {
        std::iter::once(&self.latents)
            .chain(self.preview.as_ref())
            .collect()
    }

    /// Wait for the step, then report it as `done` of `total`.
    pub(super) fn finish(&self, run: &mut QwenImageRun, done: usize, total: usize) -> Result<()> {
        MxArray::eval_arrays_with_context(&self.arrays(), "qwen_image_denoise_pipeline_wait")?;
        self.report(run, done, total);
        Ok(())
    }

    pub(super) fn report(&self, run: &mut QwenImageRun, done: usize, total: usize) {
        if !run.is_watched() {
            return;
        }
        let preview = self.preview.as_ref().and_then(|rgb| {
            encode_preview(rgb)
                .inspect_err(|error| warn!(%error, "Qwen-Image step preview failed"))
                .ok()
        });
        run.emit(done, total, preview);
    }
}

fn denoise_latents(
    transformer: &QwenImageTransformer,
    mut latents: MxArray,
    image_latents: Option<&MxArray>,
    prompt_embeds: &MxArray,
    neg_prompt_embeds: Option<&MxArray>,
    img_shapes: &[(usize, usize, usize)],
    target_seq_len: usize,
    scheduler: &FlowMatchEulerDiscreteScheduler,
    true_cfg_scale: f32,
    run: &mut QwenImageRun,
    preview: Option<PreviewTarget<'_>>,
) -> Result<MxArray> {
    let timesteps = scheduler.timesteps();
    let num_train_timesteps = scheduler.config().num_train_timesteps as f64;
    let image_latents_bf16 = match image_latents {
        Some(ref_lat) => {
            if ref_lat.dtype()? == DType::BFloat16 {
                Some(ref_lat.clone())
            } else {
                Some(ref_lat.astype(DType::BFloat16)?)
            }
        }
        None => None,
    };

    // Hoist step-invariant text projections (`txt_norm` + `txt_in`) and 3D RoPE tables
    // out of the denoising loop so they run once instead of per-step / per-CFG pass.
    let pos_embeds_bf16;
    let pos_embeds_in = if prompt_embeds.dtype()? == DType::BFloat16 {
        prompt_embeds
    } else {
        pos_embeds_bf16 = prompt_embeds.astype(DType::BFloat16)?;
        &pos_embeds_bf16
    };
    let pos_seq_len = usize::try_from(pos_embeds_in.shape_at(1)?).map_err(|_| {
        Error::from_reason("QwenImagePipeline: prompt_embeds has invalid sequence length")
    })?;
    let pos_txt_proj = transformer.prepare_text(pos_embeds_in)?;
    let pos_rope = transformer.compute_rope(img_shapes, pos_seq_len)?;

    let neg_prepared = match neg_prompt_embeds {
        Some(neg_embeds) => {
            let neg_embeds_bf16;
            let neg_embeds_in = if neg_embeds.dtype()? == DType::BFloat16 {
                neg_embeds
            } else {
                neg_embeds_bf16 = neg_embeds.astype(DType::BFloat16)?;
                &neg_embeds_bf16
            };
            let neg_seq_len = usize::try_from(neg_embeds_in.shape_at(1)?).map_err(|_| {
                Error::from_reason(
                    "QwenImagePipeline: neg_prompt_embeds has invalid sequence length",
                )
            })?;
            let neg_txt_proj = transformer.prepare_text(neg_embeds_in)?;
            let neg_rope = if neg_seq_len == pos_seq_len {
                pos_rope.clone()
            } else {
                transformer.pos_embed().compute_with_shared_img_rope(
                    &pos_rope,
                    img_shapes,
                    neg_seq_len,
                )?
            };
            Some((neg_txt_proj, neg_rope))
        }
        None => None,
    };

    // Kick off step-invariant text projections (and optional BF16 reference latent cast)
    // asynchronously so step 0 graph construction begins immediately with zero host stall.
    let mut prepare_arrays: Vec<&MxArray> = Vec::with_capacity(3);
    prepare_arrays.push(&pos_txt_proj);
    if let Some((ref neg_txt_proj, _)) = neg_prepared {
        prepare_arrays.push(neg_txt_proj);
    }
    if let Some(ref ref_bf16) = image_latents_bf16 {
        prepare_arrays.push(ref_bf16);
    }
    MxArray::async_eval_arrays_with_context(&prepare_arrays, "qwen_image_prepare_text")?;

    let total_steps = timesteps.len();
    let preview_downsampler = if total_steps > 1 {
        preview
            .map(|target| {
                PreviewDownsampler::new(
                    (target.height / 8) as usize,
                    (target.width / 8) as usize,
                    PREVIEW_LATENT_SIDE,
                )
            })
            .transpose()?
    } else {
        None
    };

    let mut submitted: Option<SubmittedStep> = None;
    run.emit(0, total_steps, None);

    for (step_idx, &timestep) in timesteps.iter().enumerate() {
        if let Err(cancelled) = run.check() {
            // Nothing may stay in flight: a later run must not meet this run's GPU error.
            if let Some(prev) = submitted.take() {
                MxArray::eval_arrays_with_context(
                    &prev.arrays(),
                    "qwen_image_denoise_cancel_drain",
                )?;
            }
            crate::array::memory::synchronize_checked("qwen_image_denoise_cancel_drain")?;
            return Err(cancelled);
        }
        let t_sigma = (timestep / num_train_timesteps) as f32;
        let latents_bf16 = if latents.dtype()? == DType::BFloat16 {
            latents.clone()
        } else {
            latents.astype(DType::BFloat16)?
        };

        let model_input = match image_latents_bf16 {
            Some(ref ref_bf16) => MxArray::concatenate(&latents_bf16, ref_bf16, 1)?,
            None => latents_bf16,
        };

        // Precompute `img_in`, timestep embedding, all 60 blocks' AdaLN modulations, and
        // `norm_out` scale/shift ONCE per step (shared across both conditional and CFG passes).
        let total_img_tokens = usize::try_from(model_input.shape_at(1)?).unwrap_or(target_seq_len);
        let step_ctx = transformer.prepare_step_context(&model_input, t_sigma)?;
        let target_len_i64 = target_seq_len as i64;

        let raw_cond = if target_seq_len <= total_img_tokens {
            transformer.forward_prepared_target_only(
                &step_ctx,
                &pos_txt_proj,
                &pos_rope,
                target_seq_len,
            )?
        } else {
            transformer.forward_prepared(&step_ctx, &pos_txt_proj, &pos_rope, target_seq_len)?
        };
        let cond_pred = if raw_cond.shape_at(1)? != target_len_i64 {
            raw_cond.slice_axis(1, 0, target_len_i64)?
        } else {
            raw_cond
        };

        let noise_pred = if let Some((ref neg_txt_proj, ref neg_rope)) = neg_prepared {
            let raw_neg = if target_seq_len <= total_img_tokens {
                transformer.forward_prepared_target_only(
                    &step_ctx,
                    neg_txt_proj,
                    neg_rope,
                    target_seq_len,
                )?
            } else {
                transformer.forward_prepared(&step_ctx, neg_txt_proj, neg_rope, target_seq_len)?
            };
            let neg_pred = if raw_neg.shape_at(1)? != target_len_i64 {
                raw_neg.slice_axis(1, 0, target_len_i64)?
            } else {
                raw_neg
            };
            apply_cfg_norm_rescale(&cond_pred, &neg_pred, true_cfg_scale)?
        } else {
            cond_pred
        };

        let is_final_step = step_idx + 1 == total_steps;
        // Skip preview VAE decode on the final step: full VAE decode runs immediately after
        // denoising, and the final progress event carries `preview: None`.
        let step_preview = if !is_final_step {
            preview.and_then(|target| {
                build_preview_with_downsampler(
                    target.vae,
                    &latents,
                    &noise_pred,
                    timestep / num_train_timesteps,
                    target.height,
                    target.width,
                    preview_downsampler.as_ref(),
                )
                .inspect_err(|error| warn!(%error, "Qwen-Image step preview failed"))
                .ok()
            })
        } else {
            None
        };
        latents = scheduler.step(&noise_pred, step_idx, &latents)?;
        let step = SubmittedStep {
            latents: latents.clone(),
            preview: step_preview,
        };

        if !is_final_step {
            // Double-buffered pipelining: submit step `i` asynchronously FIRST so the GPU
            // executes step `i` while the CPU reads back and JPEG-encodes step `i - 1`'s
            // preview, keeping at most 2 steps in flight.
            MxArray::async_eval_arrays_with_context(&step.arrays(), "qwen_image_denoise_step")?;
            if let Some(prev) = submitted.take()
                && let Err(err) = prev.finish(run, step_idx, total_steps)
            {
                let _ = MxArray::eval_arrays_with_context(
                    &step.arrays(),
                    "qwen_image_denoise_error_drain",
                );
                let _ = crate::array::memory::synchronize_checked("qwen_image_denoise_error_drain");
                return Err(err);
            }
            submitted = Some(step);
        } else {
            // Final step: submit asynchronously before finishing step `total_steps - 1` so the
            // GPU runs the final denoising step while the CPU encodes the previous preview, then
            // wait and verify stream completion.
            if let Some(prev) = submitted.take() {
                MxArray::async_eval_arrays_with_context(
                    &step.arrays(),
                    "qwen_image_denoise_final",
                )?;
                if let Err(err) = prev.finish(run, step_idx, total_steps) {
                    let _ = MxArray::eval_arrays_with_context(
                        &step.arrays(),
                        "qwen_image_denoise_error_drain",
                    );
                    let _ =
                        crate::array::memory::synchronize_checked("qwen_image_denoise_error_drain");
                    return Err(err);
                }
            }
            MxArray::eval_arrays_with_context(&step.arrays(), "qwen_image_denoise_final")?;
            crate::array::memory::synchronize_checked("qwen_image_denoise_final")?;
            run.check()?;
            step.report(run, total_steps, total_steps);
        }
    }

    Ok(latents)
}

/// The PNG and the JPEG thumbnail of the picture `latents` holds.
fn decode_latents(
    vae: &AutoencoderKLQwenImage,
    latents: &MxArray,
    height: u32,
    width: u32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let unpacked = unpack_latents_nhwc(latents, height as usize, width as usize)?;
    let rgb = vae_nhwc_to_rgb(&vae.decode(&unpacked)?)?;
    std::thread::scope(|scope| {
        let thumb_handle = scope.spawn(|| encode_thumbnail(&rgb));
        let png = encode_png(&rgb)?;
        let thumbnail = thumb_handle
            .join()
            .map_err(|_| Error::from_reason("Thumbnail encoding thread panicked"))??;
        Ok((png, thumbnail))
    })
}

impl QwenImagePipeline {
    /// Load and validate a `QwenImagePipeline`, auto-detecting Qwen-Image 2.1 vs Qwen-Image v1
    /// (`2512` / `Edit-2511`) from the transformer GGUF header.
    pub fn load(config: QwenImagePipelineConfig) -> Result<Self> {
        ensure_file_exists(&config.transformer_path, "Transformer GGUF")?;
        if is_qwen_image_21_transformer_gguf(&config.transformer_path)? {
            return Ok(Self {
                inner: QwenImagePipelineInner::V21(Box::new(QwenImage21Pipeline::load(config)?)),
            });
        }
        Ok(Self {
            inner: QwenImagePipelineInner::V1(Box::new(QwenImageV1Pipeline::load(config)?)),
        })
    }

    /// Whether the loaded pipeline is Qwen-Image 2.1 (single-stream DiT + Qwen3-VL + RGBA VAE).
    pub fn is_v21(&self) -> bool {
        matches!(self.inner, QwenImagePipelineInner::V21(_))
    }

    /// Whether the loaded checkpoint supports image editing (`true` for Qwen-Image 2.1 and Edit-2511).
    pub fn is_edit_model(&self) -> bool {
        match &self.inner {
            QwenImagePipelineInner::V1(p) => p.is_edit_model(),
            QwenImagePipelineInner::V21(_) => true,
        }
    }

    /// Whether a LoRA adapter is configured for this pipeline.
    pub fn has_lora(&self) -> bool {
        match &self.inner {
            QwenImagePipelineInner::V1(p) => p.has_lora(),
            QwenImagePipelineInner::V21(_) => false,
        }
    }

    /// Whether Lightning scheduler mode is enabled.
    pub fn is_lightning(&self) -> bool {
        match &self.inner {
            QwenImagePipelineInner::V1(p) => p.is_lightning(),
            QwenImagePipelineInner::V21(_) => false,
        }
    }

    /// Borrow the pipeline configuration.
    pub fn config(&self) -> &QwenImagePipelineConfig {
        match &self.inner {
            QwenImagePipelineInner::V1(p) => p.config(),
            QwenImagePipelineInner::V21(p) => p.config(),
        }
    }

    /// Run text-to-image generation.
    pub fn generate(&mut self, params: QwenImageGenerateParams) -> Result<QwenImageOutput> {
        match &mut self.inner {
            QwenImagePipelineInner::V1(p) => p.generate(params),
            QwenImagePipelineInner::V21(p) => p.generate(params),
        }
    }

    /// [`Self::generate`] that reports each step to `run` and stops when `run` is cancelled.
    pub fn generate_with(
        &mut self,
        params: QwenImageGenerateParams,
        run: &mut QwenImageRun,
    ) -> Result<QwenImageOutput> {
        match &mut self.inner {
            QwenImagePipelineInner::V1(p) => p.generate_with(params, run),
            QwenImagePipelineInner::V21(p) => p.generate_with(params, run),
        }
    }

    /// Run multi-image editing.
    pub fn edit(&mut self, params: QwenImageEditParams) -> Result<QwenImageOutput> {
        match &mut self.inner {
            QwenImagePipelineInner::V1(p) => p.edit(params),
            QwenImagePipelineInner::V21(p) => p.edit(params),
        }
    }

    /// [`Self::edit`] that reports each step to `run` and stops when `run` is cancelled.
    pub fn edit_with(
        &mut self,
        params: QwenImageEditParams,
        run: &mut QwenImageRun,
    ) -> Result<QwenImageOutput> {
        match &mut self.inner {
            QwenImagePipelineInner::V1(p) => p.edit_with(params, run),
            QwenImagePipelineInner::V21(p) => p.edit_with(params, run),
        }
    }
}

impl QwenImageV1Pipeline {
    /// Load and validate a `QwenImageV1Pipeline`.
    ///
    /// Even when `config.offload == true`, validates all checkpoint paths, loads the
    /// tokenizer and JSON configs, and inspects GGUF headers (detecting Edit-2511's
    /// `__index_timestep_zero__` sentinel) immediately at load time.
    pub fn load(config: QwenImagePipelineConfig) -> Result<Self> {
        ensure_file_exists(&config.transformer_path, "Transformer GGUF")?;
        ensure_file_exists(&config.text_encoder_path, "Text encoder GGUF")?;
        ensure_file_exists(&config.vae_path, "VAE safetensors")?;
        ensure_dir_exists(&config.tokenizer_dir, "Tokenizer")?;
        if let Some(ref mmproj) = config.mmproj_path {
            ensure_file_exists(mmproj, "Vision projector (mmproj) GGUF")?;
        }
        if let Some(ref lora) = config.lora_path {
            ensure_file_exists(lora, "LoRA safetensors")?;
        }
        if !config.lora_strength.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImagePipeline: lora_strength must be finite, got {}",
                    config.lora_strength
                ),
            ));
        }
        if config.lora_path.is_some() && config.lora_strength <= 0.0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImagePipeline: lora_strength must be finite and > 0 when lora_path is set, got {}",
                    config.lora_strength
                ),
            ));
        }

        let tokenizer = load_hf_tokenizer_from_dir(&config.tokenizer_dir)?;

        let transformer_parent = config
            .transformer_path
            .parent()
            .unwrap_or_else(|| Path::new("."));
        let vae_parent = config.vae_path.parent().unwrap_or_else(|| Path::new("."));

        let mut transformer_config = resolve_optional_config(
            config.transformer_config_path.as_deref(),
            &[
                transformer_parent.join("transformer").join("config.json"),
                transformer_parent.join("config.json"),
            ],
            |p| QwenImageTransformerConfig::from_json_file(p),
            "Transformer config",
        )?;

        let vae_config = resolve_optional_config(
            config.vae_config_path.as_deref(),
            &[vae_parent.join("config.json")],
            |p| QwenImageVaeConfig::from_json_file(p),
            "VAE config",
        )?
        .unwrap_or_default();

        let scheduler_config = resolve_optional_config(
            config.scheduler_config_path.as_deref(),
            &[
                transformer_parent
                    .join("scheduler")
                    .join("scheduler_config.json"),
                transformer_parent.join("scheduler_config.json"),
            ],
            |p| FlowMatchSchedulerConfig::from_json_file(p),
            "Scheduler config",
        )?
        .unwrap_or_default();

        // Validate GGUF headers immediately and detect `zero_cond_t` (`Edit-2511`).
        let transformer_gguf = parse_gguf(&config.transformer_path)?;
        let has_zero_cond_t = transformer_gguf
            .tensors
            .iter()
            .any(|t| t.name == ZERO_COND_T_SENTINEL);
        if let Some(ref mut cfg) = transformer_config
            && has_zero_cond_t
        {
            cfg.zero_cond_t = true;
        }
        let is_edit_model =
            has_zero_cond_t || transformer_config.as_ref().is_some_and(|c| c.zero_cond_t);

        let _ = parse_gguf(&config.text_encoder_path)?;
        if let Some(ref mmproj) = config.mmproj_path {
            let _ = parse_gguf(mmproj)?;
        }

        let effective_transformer_config = transformer_config.clone().unwrap_or_else(|| {
            let mut default_cfg = QwenImageTransformerConfig::default();
            if let Some(inferred_layers) = infer_num_layers_from_gguf(&transformer_gguf) {
                default_cfg.num_layers = inferred_layers;
            }
            if has_zero_cond_t {
                default_cfg.zero_cond_t = true;
            }
            default_cfg
        });

        let (wired, text_encoder, vae, transformer, lora) = if config.offload {
            if let Some(ref lora_path) = config.lora_path {
                let known_targets = known_lora_target_dims(&effective_transformer_config);
                let matched = LoraCollection::validate_safetensors_metadata(
                    lora_path,
                    config.lora_strength,
                    Some(&known_targets),
                )?;
                if matched == 0 {
                    return Err(Error::new(
                        Status::InvalidArg,
                        "QwenImagePipeline: LoRA matched 0 transformer projections",
                    ));
                }
                info!(
                    "Validated LoRA metadata {} ({matched} matching projections) for offload mode",
                    lora_path.display()
                );
            }
            info!(
                "Initialized QwenImagePipeline in sequential offload mode (edit={}, lora={}, lightning={})",
                is_edit_model,
                config.lora_path.is_some(),
                config.lightning
            );
            (None, None, None, None, None)
        } else {
            info!(
                "Loading QwenImagePipeline resident models (edit={}, lora={}, lightning={})",
                is_edit_model,
                config.lora_path.is_some(),
                config.lightning
            );
            let encoder = Qwen2_5VlEncoder::from_gguf(
                &config.text_encoder_path,
                config.mmproj_path.as_deref(),
            )?;
            let vae =
                AutoencoderKLQwenImage::from_safetensors(&config.vae_path, vae_config.clone())?;
            let lora = if let Some(ref lora_path) = config.lora_path {
                let known_targets = known_lora_target_dims(&effective_transformer_config);
                let collection = LoraCollection::from_safetensors_validated(
                    lora_path,
                    config.lora_strength,
                    DType::BFloat16,
                    Some(&known_targets),
                )?;
                Some(collection)
            } else {
                None
            };
            let transformer = QwenImageTransformer::from_gguf_with_lora(
                &config.transformer_path,
                transformer_config.clone(),
                lora.as_ref(),
            )?;
            // Acquire the resident Metal wired lease AFTER loading VLM/VAE/LoRA/DiT weights
            // so all final live weights are batched into a single `ResidencySets::resize()`
            // commit instead of synchronous `MTLResidencySet::commit()` per buffer during load.
            let wired = Some(crate::stream::WiredResidency::new(
                crate::stream::WiredResidency::working_set_minus_pools,
            ));
            (wired, Some(encoder), Some(vae), Some(transformer), lora)
        };

        Ok(Self {
            config,
            vae_config,
            scheduler_config,
            transformer_config,
            effective_transformer_config,
            is_edit_model,
            tokenizer,
            text_encoder,
            vae,
            transformer,
            lora,
            wired,
        })
    }

    /// Whether the loaded transformer checkpoint is an Edit-2511 model (`zero_cond_t = true`).
    pub fn is_edit_model(&self) -> bool {
        self.is_edit_model
    }

    /// Whether a LoRA adapter is configured for this pipeline.
    pub fn has_lora(&self) -> bool {
        self.config.lora_path.is_some() || self.lora.is_some()
    }

    /// Whether Lightning scheduler mode is enabled.
    pub fn is_lightning(&self) -> bool {
        self.config.lightning
    }

    /// Borrow the pipeline configuration.
    pub fn config(&self) -> &QwenImagePipelineConfig {
        &self.config
    }

    fn build_scheduler(
        &self,
        steps: u32,
        target_seq_len: usize,
    ) -> FlowMatchEulerDiscreteScheduler {
        let cfg = if self.config.lightning {
            FlowMatchSchedulerConfig::lightning()
        } else {
            self.scheduler_config.clone()
        };
        let mut scheduler = FlowMatchEulerDiscreteScheduler::new(cfg);
        scheduler.set_timesteps(steps as usize, target_seq_len);
        scheduler
    }

    fn sample_initial_latents(&self, height: u32, width: u32, seed: u64) -> Result<MxArray> {
        let h_lat = (2 * (height / 16)) as i64;
        let w_lat = (2 * (width / 16)) as i64;
        let z_dim = i64::from(self.vae_config.z_dim);
        let noise_nhwc = MxArray::random_normal_seeded(
            &[1, h_lat, w_lat, z_dim],
            0.0,
            1.0,
            Some(DType::Float32),
            seed,
        )?;
        pack_latents_nhwc(&noise_nhwc)
    }

    /// Lazily load `AutoencoderKLQwenImage` on first use and keep it resident (~242 MB)
    /// even in `offload` mode to eliminate repeated VAE reloads across encode/decode stages.
    fn ensure_vae(&mut self) -> Result<&AutoencoderKLQwenImage> {
        if self.vae.is_none() {
            let vae = AutoencoderKLQwenImage::from_safetensors(
                &self.config.vae_path,
                self.vae_config.clone(),
            )?;
            self.vae = Some(vae);
        }
        self.vae
            .as_ref()
            .ok_or_else(|| Error::from_reason("QwenImagePipeline: VAE is not loaded"))
    }

    fn preview_target(
        &self,
        run: &QwenImageRun,
        height: u32,
        width: u32,
    ) -> Option<PreviewTarget<'_>> {
        let vae = self.vae.as_ref().filter(|_| run.is_watched())?;
        Some(PreviewTarget { vae, height, width })
    }

    fn load_offloaded_transformer(&self) -> Result<QwenImageTransformer> {
        let lora = if let Some(ref lora_path) = self.config.lora_path {
            let known_targets = known_lora_target_dims(&self.effective_transformer_config);
            let collection = LoraCollection::from_safetensors_validated(
                lora_path,
                self.config.lora_strength,
                DType::BFloat16,
                Some(&known_targets),
            )?;
            Some(collection)
        } else {
            None
        };
        QwenImageTransformer::from_gguf_with_lora(
            &self.config.transformer_path,
            self.transformer_config.clone(),
            lora.as_ref(),
        )
    }

    fn acquire_wired_guard(
        &self,
    ) -> (
        Option<crate::stream::WiredUse>,
        Option<crate::stream::WiredLimitContext>,
    ) {
        if let Some(ref w) = self.wired {
            let mut u = w.begin();
            u.mark();
            (Some(u), None)
        } else {
            // Respect Metal working-set availability and subtract any resident paged-KV
            // pool residency sets BEFORE opening a GPU stream or acquiring a lease.
            let budget = crate::stream::WiredResidency::working_set_minus_pools();
            if budget > 0 {
                (
                    None,
                    Some(crate::stream::WiredLimitContext::bounded(
                        budget,
                        vec![crate::stream::Stream::default(
                            crate::accelerator::default_stream_device(),
                        )],
                    )),
                )
            } else {
                (None, None)
            }
        }
    }

    /// Run text-to-image generation (`Qwen-Image-2512`).
    pub fn generate(&mut self, params: QwenImageGenerateParams) -> Result<QwenImageOutput> {
        self.generate_with(params, &mut QwenImageRun::default())
    }

    /// [`Self::generate`] that reports each step to `run` and stops when `run` is cancelled.
    pub fn generate_with(
        &mut self,
        params: QwenImageGenerateParams,
        run: &mut QwenImageRun,
    ) -> Result<QwenImageOutput> {
        validate_generate_params(&params)?;
        run.check()?;

        // Keep Metal GPU working set wired for the duration of generation:
        // resident mode reuses the model-lifetime `WiredResidency` lease without
        // unwire/rewire churn, while offload mode scopes a per-call `WiredLimitContext`.
        let _wired_guard = self.acquire_wired_guard();

        let seed = params
            .seed
            .unwrap_or_else(|| rand::rng().random::<u64>() & JS_SAFE_SEED_MASK);
        let do_true_cfg = params.true_cfg_scale > 1.0 && params.negative_prompt.is_some();
        let neg_prompt = if do_true_cfg {
            params.negative_prompt.as_deref()
        } else {
            None
        };

        // Stage 1: Qwen2.5-VL text encoding
        let encode_start = Instant::now();
        let (prompt_embeds, neg_prompt_embeds) = if self.config.offload {
            let encoder = Qwen2_5VlEncoder::from_gguf(&self.config.text_encoder_path, None)?;
            let encoded =
                encode_t2i_prompts(&encoder, &self.tokenizer, &params.prompt, neg_prompt)?;
            drop(encoder);
            synchronize_and_clear_cache();
            encoded
        } else {
            let encoder = self.text_encoder.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImagePipeline: text encoder is not loaded")
            })?;
            encode_t2i_prompts(encoder, &self.tokenizer, &params.prompt, neg_prompt)?
        };
        let encode_ms = encode_start.elapsed().as_secs_f64() * 1000.0;

        run.check()?;
        if run.is_watched() && params.steps > 1 {
            self.ensure_vae()?;
        }

        // Stage 2: Flow-matching MMDiT denoising
        let denoise_start = Instant::now();
        let target_h_patches = (params.height / 16) as usize;
        let target_w_patches = (params.width / 16) as usize;
        let target_seq_len = target_h_patches * target_w_patches;
        let img_shapes = [(1usize, target_h_patches, target_w_patches)];

        let init_latents = self.sample_initial_latents(params.height, params.width, seed)?;
        let scheduler = self.build_scheduler(params.steps, target_seq_len);
        let preview = self.preview_target(run, params.height, params.width);

        let latents = if self.config.offload {
            let transformer = self.load_offloaded_transformer()?;
            let out = denoise_latents(
                &transformer,
                init_latents,
                None,
                &prompt_embeds,
                neg_prompt_embeds.as_ref(),
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            )?;
            drop(transformer);
            drop(prompt_embeds);
            drop(neg_prompt_embeds);
            synchronize_and_clear_cache();
            out
        } else {
            let transformer = self.transformer.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImagePipeline: transformer is not loaded")
            })?;
            let out = denoise_latents(
                transformer,
                init_latents,
                None,
                &prompt_embeds,
                neg_prompt_embeds.as_ref(),
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            )?;
            drop(prompt_embeds);
            drop(neg_prompt_embeds);
            out
        };
        let denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;

        // Stage 3: VAE decode + PNG encode (keep 242 MB VAE resident even in offload mode)
        run.check()?;
        let decode_start = Instant::now();
        let vae = self.ensure_vae()?;
        let (png, thumbnail) = decode_latents(vae, &latents, params.height, params.width)?;
        drop(latents);
        if self.config.offload {
            synchronize_and_clear_cache();
        } else if !crate::accelerator::metal_ops_available() {
            clear_cache();
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        Ok(QwenImageOutput {
            png,
            thumbnail,
            width: params.width,
            height: params.height,
            seed,
            steps: params.steps,
            encode_ms,
            denoise_ms,
            decode_ms,
        })
    }

    /// Run multi-image editing (`Qwen-Image-Edit-2511`).
    pub fn edit(&mut self, params: QwenImageEditParams) -> Result<QwenImageOutput> {
        self.edit_with(params, &mut QwenImageRun::default())
    }

    /// [`Self::edit`] that reports each step to `run` and stops when `run` is cancelled.
    pub fn edit_with(
        &mut self,
        params: QwenImageEditParams,
        run: &mut QwenImageRun,
    ) -> Result<QwenImageOutput> {
        validate_edit_params(&params)?;
        run.check()?;

        let mmproj_path = self.config.mmproj_path.clone().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "QwenImagePipeline::edit requires mmproj_path (Qwen2.5-VL vision projector GGUF)",
            )
        })?;

        let encode_start = Instant::now();
        // With no size the target is 1 MP, which its rounded sides take to less than 4,400 tokens.
        let target_tokens = match (params.width, params.height) {
            (Some(w), Some(h)) => (w / 16) as usize * (h / 16) as usize,
            _ => 4_400,
        };

        // When the text encoder is already resident, resolve its exact Qwen2.5-VL vision
        // geometry once so each condition image resizes directly to its final `smart_resize`
        // target (e.g. 1024² -> 392² instead of 1024² -> 384² -> 392²). In offload mode the
        // mmproj vision factor is not known until load, so keep `(cond_w, cond_h)` and let
        // `preprocess_condition_image` apply the loaded mmproj's exact `smart_resize` once.
        let resident_vision_cfg = self
            .text_encoder
            .as_ref()
            .map(|e| e.config().vision_config.clone());

        // Fast header-only preflight over all reference images BEFORE decoding any pixels:
        // enforces format/size, per-image axis/aspect limits, and cumulative 128 MP budget,
        // and computes `max_preflight_pixels` to bound concurrent decode live bytes.
        let max_preflight_pixels =
            preflight_edit_image_headers(&params.images, "QwenImagePipeline::edit")?;

        // Decode, EXIF-orient, and resize reference images under strict vision limits
        // ({JPEG, PNG, GIF, WebP}, <= 32 MiB, <= 32 MP per image, <= 128 MP cumulative).
        // For multi-image edits, parallelize across at most `workers <= 4` (further capped by
        // `MAX_CONCURRENT_DECODE_PIXELS / max_preflight_pixels`) while preserving exact
        // index-order error reporting and post-decode cumulative pixel-budget re-verification.
        let decode_one = |idx: usize,
                          bytes: &[u8]|
         -> Result<(
            u32,
            u32,
            u64,
            (usize, usize, usize),
            DynamicImage,
            DynamicImage,
        )> {
            let img = validate_and_decode_image_bytes_upright(bytes).map_err(|e| {
                Error::new(
                    Status::InvalidArg,
                    format!("{} (QwenImagePipeline::edit: input image {idx})", e.reason),
                )
            })?;
            let (w, h) = img.dimensions();
            // Re-verify actual decoded dimensions in case an image header lied.
            let img_pixels =
                validate_source_image_dimensions(w, h, idx, "QwenImagePipeline::edit")?;
            let ratio = (w as f64) / (h as f64);

            let (cond_w, cond_h) = calculate_dimensions(CONDITION_IMAGE_AREA, ratio);
            let (vlm_w, vlm_h) = match resident_vision_cfg.as_ref() {
                Some(vision_cfg) if vision_cfg.resize_factor() > 0 => {
                    let factor = vision_cfg.resize_factor();
                    match smart_resize(
                        cond_h,
                        cond_w,
                        factor,
                        vision_cfg.min_pixels,
                        vision_cfg.max_pixels,
                    ) {
                        // Only pre-snap when `smart_resize` is idempotent on `(h_bar, w_bar)`
                        // (e.g. does not push an extreme aspect ratio past 200:1 on re-entry).
                        Ok((h_bar, w_bar))
                            if smart_resize(
                                h_bar,
                                w_bar,
                                factor,
                                vision_cfg.min_pixels,
                                vision_cfg.max_pixels,
                            )
                            .ok()
                                == Some((h_bar, w_bar)) =>
                        {
                            (w_bar, h_bar)
                        }
                        _ => (cond_w, cond_h),
                    }
                }
                _ => (cond_w, cond_h),
            };

            let (vae_w, vae_h) = match params.ref_image_area {
                Some(area) => calculate_dimensions(f64::from(area), ratio),
                None => default_reference_size(ratio, params.images.len(), target_tokens),
            };
            let ref_shape = (1usize, (vae_h / 16) as usize, (vae_w / 16) as usize);

            // Produce `vlm_img` directly in `ImageRgb8` at `(vlm_w, vlm_h)` so
            // `preprocess_condition_image` hits its zero-copy exact-size RGB8 fast path,
            // and move `img` without resampling whenever `(w, h)` already matches `(vae_w, vae_h)`.
            let (vlm_img, vae_img) = if w == vae_w && h == vae_h {
                let vlm = if w == vlm_w && h == vlm_h {
                    match &img {
                        DynamicImage::ImageRgb8(rgb) => DynamicImage::ImageRgb8(rgb.clone()),
                        other => DynamicImage::ImageRgb8(other.to_rgb8()),
                    }
                } else {
                    resize_to_rgb8(&img, vlm_w, vlm_h)
                };
                (vlm, img)
            } else if w == vlm_w && h == vlm_h {
                let vae = resize_to_rgb8(&img, vae_w, vae_h);
                let vlm = match img {
                    DynamicImage::ImageRgb8(rgb) => DynamicImage::ImageRgb8(rgb),
                    other => DynamicImage::ImageRgb8(other.to_rgb8()),
                };
                (vlm, vae)
            } else {
                // Convert non-RGB8 sources at most once so both 3-channel resizes share the buffer.
                let owned_rgb;
                let rgb: &RgbImage = match &img {
                    DynamicImage::ImageRgb8(buf) => buf,
                    other => {
                        owned_rgb = other.to_rgb8();
                        &owned_rgb
                    }
                };
                let vlm = DynamicImage::ImageRgb8(image::imageops::resize(
                    rgb,
                    vlm_w,
                    vlm_h,
                    FilterType::CatmullRom,
                ));
                let vae = DynamicImage::ImageRgb8(image::imageops::resize(
                    rgb,
                    vae_w,
                    vae_h,
                    FilterType::CatmullRom,
                ));
                (vlm, vae)
            };
            Ok((w, h, img_pixels, ref_shape, vlm_img, vae_img))
        };

        let avail_parallelism = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let workers =
            edit_decode_worker_count(params.images.len(), max_preflight_pixels, avail_parallelism);
        let decoded_refs = if params.images.len() == 1 || workers <= 1 {
            params
                .images
                .iter()
                .enumerate()
                .map(|(idx, bytes)| decode_one(idx, bytes))
                .collect::<Result<Vec<_>>>()?
        } else {
            let next_idx = AtomicUsize::new(0);
            let any_err = AtomicBool::new(false);
            let slots: Vec<Mutex<Option<Result<_>>>> =
                (0..params.images.len()).map(|_| Mutex::new(None)).collect();
            let images_ref = &params.images;
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        loop {
                            if any_err.load(Ordering::Relaxed) {
                                break;
                            }
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= images_ref.len() {
                                break;
                            }
                            let res = decode_one(idx, &images_ref[idx]);
                            if res.is_err() {
                                any_err.store(true, Ordering::Relaxed);
                            }
                            *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                        }
                    });
                }
            });
            let mut ordered = Vec::with_capacity(params.images.len());
            for (idx, slot) in slots.into_iter().enumerate() {
                let res = slot
                    .into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .unwrap_or_else(|| decode_one(idx, &params.images[idx]));
                ordered.push(res?);
            }
            ordered
        };

        let mut vlm_images = Vec::with_capacity(decoded_refs.len());
        let mut vae_images = Vec::with_capacity(decoded_refs.len());
        let mut ref_img_shapes = Vec::with_capacity(decoded_refs.len());
        let mut base_img_prompt = String::new();
        let mut total_decoded_pixels: u64 = 0;
        let mut last_dims: Option<(u32, u32)> = None;

        for (idx, (w, h, img_pixels, ref_shape, vlm_img, vae_img)) in
            decoded_refs.into_iter().enumerate()
        {
            total_decoded_pixels = total_decoded_pixels
                .checked_add(img_pixels)
                .filter(|&sum| sum <= MAX_TOTAL_DECODED_PIXELS)
                .ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImagePipeline::edit: cumulative decoded pixels exceed max {MAX_TOTAL_DECODED_PIXELS} px"
                        ),
                    )
                })?;
            last_dims = Some((w, h));
            ref_img_shapes.push(ref_shape);
            vlm_images.push(vlm_img);
            vae_images.push(vae_img);
            base_img_prompt.push_str(&format!(
                "Picture {}: <|vision_start|><|image_pad|><|vision_end|>",
                idx + 1
            ));
        }

        // Compute output dimensions from explicit params or last input image's aspect ratio,
        // rounded down to a multiple of 16 (>= 16), then validate against bounds before running models.
        let (last_w, last_h) =
            last_dims.ok_or_else(|| Error::from_reason("Decoded image list unexpectedly empty"))?;
        let (calc_w, calc_h) =
            calculate_dimensions(VAE_IMAGE_AREA, (last_w as f64) / (last_h as f64));
        let width = (params.width.unwrap_or(calc_w) / 16 * 16).max(MIN_IMAGE_DIM);
        let height = (params.height.unwrap_or(calc_h) / 16 * 16).max(MIN_IMAGE_DIM);
        validate_output_dimensions(width, height, true)?;

        let target_h_patches = (height / 16) as usize;
        let target_w_patches = (width / 16) as usize;
        let target_seq_len = target_h_patches
            .checked_mul(target_w_patches)
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    "QwenImagePipeline::edit: target image token count overflow",
                )
            })?;

        let total_img_tokens = ref_img_shapes
            .iter()
            .try_fold(target_seq_len, |acc, &(_, ref_h_patches, ref_w_patches)| {
                ref_h_patches
                    .checked_mul(ref_w_patches)
                    .and_then(|n| acc.checked_add(n))
            })
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    "QwenImagePipeline::edit: total denoiser image token count overflow",
                )
            })?;
        if total_img_tokens > MAX_DENOISER_IMAGE_TOKENS {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImagePipeline::edit: total denoiser image tokens ({total_img_tokens}) exceeds max {MAX_DENOISER_IMAGE_TOKENS}"
                ),
            ));
        }

        let mut img_shapes = Vec::with_capacity(ref_img_shapes.len() + 1);
        img_shapes.push((1usize, target_h_patches, target_w_patches));
        img_shapes.extend(ref_img_shapes);

        // Keep Metal GPU working set wired for the duration of GPU editing (after all
        // CPU request validation and image decoding have succeeded): resident mode reuses
        // the model-lifetime `WiredResidency` lease without unwire/rewire churn, while
        // offload mode scopes a per-call `WiredLimitContext`.
        let _wired_guard = self.acquire_wired_guard();

        let seed = params
            .seed
            .unwrap_or_else(|| rand::rng().random::<u64>() & JS_SAFE_SEED_MASK);
        let do_true_cfg = params.true_cfg_scale > 1.0 && params.negative_prompt.is_some();
        let neg_prompt = if do_true_cfg {
            params.negative_prompt.as_deref()
        } else {
            None
        };

        // Stage 1a: VAE encode reference images -> packed `image_latents`
        // (keep 242 MB VAE resident even in offload mode)
        if !self.config.offload && self.text_encoder.is_none() {
            return Err(Error::from_reason(
                "QwenImagePipeline: text encoder is not loaded",
            ));
        }
        let vae_sync_eval = self.config.offload || !crate::accelerator::supports_async_overlap();
        let image_latents = {
            let vae = self.ensure_vae()?;
            encode_reference_vae_latents(vae, &vae_images, vae_sync_eval)?
        };
        drop(vae_images);
        if self.config.offload {
            synchronize_and_clear_cache();
        }

        // Stage 1b: Qwen2.5-VL multimodal prompt encoding
        let (prompt_embeds, neg_prompt_embeds) = if self.config.offload {
            let encoder = Qwen2_5VlEncoder::from_gguf(
                &self.config.text_encoder_path,
                Some(mmproj_path.as_path()),
            )?;
            let encoded = encode_edit_prompts(
                &encoder,
                &self.tokenizer,
                &vlm_images,
                &base_img_prompt,
                &params.prompt,
                neg_prompt,
                None,
            )?;
            drop(encoder);
            synchronize_and_clear_cache();
            encoded
        } else {
            let encoder = self.text_encoder.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImagePipeline: text encoder is not loaded")
            })?;
            let pending_ref = (!vae_sync_eval).then_some(&image_latents);
            let encoded = encode_edit_prompts(
                encoder,
                &self.tokenizer,
                &vlm_images,
                &base_img_prompt,
                &params.prompt,
                neg_prompt,
                pending_ref,
            );
            if encoded.is_err() && pending_ref.is_some() {
                // Drain in-flight async VAE work before returning an early VLM/validation error
                // so any GPU error on the VAE stream is not left pending for a future request.
                let _ = MxArray::eval_arrays_with_context(
                    &[&image_latents],
                    "qwen_image_edit_vae_error_drain",
                );
                let _ =
                    crate::array::memory::synchronize_checked("qwen_image_edit_vae_error_drain");
            }
            encoded?
        };
        drop(vlm_images);
        let encode_ms = encode_start.elapsed().as_secs_f64() * 1000.0;

        run.check()?;

        // Stage 2: Flow-matching MMDiT denoising over [target_latents, image_latents]
        let denoise_start = Instant::now();
        let init_latents = self.sample_initial_latents(height, width, seed)?;
        let scheduler = self.build_scheduler(params.steps, target_seq_len);
        let preview = self.preview_target(run, height, width);

        let latents = if self.config.offload {
            let transformer = self.load_offloaded_transformer()?;
            let out = denoise_latents(
                &transformer,
                init_latents,
                Some(&image_latents),
                &prompt_embeds,
                neg_prompt_embeds.as_ref(),
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            )?;
            drop(transformer);
            drop(image_latents);
            drop(prompt_embeds);
            drop(neg_prompt_embeds);
            synchronize_and_clear_cache();
            out
        } else {
            let transformer = self.transformer.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImagePipeline: transformer is not loaded")
            })?;
            let out = denoise_latents(
                transformer,
                init_latents,
                Some(&image_latents),
                &prompt_embeds,
                neg_prompt_embeds.as_ref(),
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            )?;
            drop(image_latents);
            drop(prompt_embeds);
            drop(neg_prompt_embeds);
            out
        };
        let denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;

        // Stage 3: VAE decode target latents + PNG encode (keep 242 MB VAE resident even in offload mode)
        run.check()?;
        let decode_start = Instant::now();
        let vae = self.ensure_vae()?;
        let (png, thumbnail) = decode_latents(vae, &latents, height, width)?;
        drop(latents);
        if self.config.offload {
            synchronize_and_clear_cache();
        } else if !crate::accelerator::metal_ops_available() {
            clear_cache();
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        Ok(QwenImageOutput {
            png,
            thumbnail,
            width,
            height,
            seed,
            steps: params.steps,
            encode_ms,
            denoise_ms,
            decode_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use image::codecs::jpeg::JpegEncoder;

    #[test]
    fn every_allowed_number_of_references_fits() {
        assert_eq!(default_reference_size(1.0, 1, 4_400), (1024, 1024));
        assert_eq!(default_reference_size(1.0, 6, 4_400), (1024, 1024));
        for target_tokens in [4_096, 104 * 58, 96 * 96] {
            for images in 1..=MAX_EDIT_IMAGES {
                for ratio in [0.1, 0.25, 9.0 / 16.0, 0.75, 1.0, 1.5, 16.0 / 9.0, 3.0, 10.0] {
                    let (w, h) = default_reference_size(ratio, images, target_tokens);
                    let tokens = (w / 16 * (h / 16)) as usize * images + target_tokens;
                    assert!(
                        tokens <= MAX_DENOISER_IMAGE_TOKENS,
                        "{images} of {w}x{h}: {tokens}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_photo_stored_on_its_side_is_turned() {
        let mut plain = Vec::new();
        let stored = RgbImage::from_fn(32, 16, |x, _| {
            if x < 16 {
                Rgb([250, 0, 0])
            } else {
                Rgb([0, 0, 250])
            }
        });
        JpegEncoder::new_with_quality(Cursor::new(&mut plain), 95)
            .write_image(stored.as_raw(), 32, 16, ExtendedColorType::Rgb8)
            .unwrap();
        let decode = |bytes: &[u8]| upright(image::load_from_memory(bytes).unwrap(), bytes);
        assert_eq!(decode(&plain).dimensions(), (32, 16));

        // Orientation 6: turn the stored picture 90 degrees clockwise.
        let exif = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        let mut tagged = plain[..2].to_vec();
        tagged.extend([0xff, 0xe1]);
        tagged.extend((exif.len() as u16 + 2).to_be_bytes());
        tagged.extend(exif);
        tagged.extend(&plain[2..]);
        let turned = decode(&tagged).to_rgb8();
        assert_eq!(turned.dimensions(), (16, 32));
        assert!(
            turned.get_pixel(8, 4)[0] > 200,
            "the left side goes to the top"
        );
        assert!(turned.get_pixel(8, 28)[2] > 200);

        // Single-open `validate_and_decode_image_bytes_upright` must match identically.
        assert_eq!(
            validate_and_decode_image_bytes_upright(&plain)
                .unwrap()
                .dimensions(),
            (32, 16)
        );
        let single_open_turned = validate_and_decode_image_bytes_upright(&tagged)
            .unwrap()
            .to_rgb8();
        assert_eq!(single_open_turned.dimensions(), (16, 32));
        assert_eq!(single_open_turned.as_raw(), turned.as_raw());
    }

    #[test]
    fn test_calculate_dimensions() {
        assert_eq!(calculate_dimensions(VAE_IMAGE_AREA, 1.0), (1024, 1024));
        assert_eq!(calculate_dimensions(CONDITION_IMAGE_AREA, 1.0), (384, 384));
        assert_eq!(
            calculate_dimensions(VAE_IMAGE_AREA, 16.0 / 9.0),
            (1376, 768)
        );
        // Very extreme aspect ratio still clamps each axis to >= 32 and multiple of 32.
        let (w, h) = calculate_dimensions(CONDITION_IMAGE_AREA, 1000.0);
        assert!(w >= 32 && w % 32 == 0);
        assert_eq!(h, 32);
    }

    #[test]
    fn test_image_vae_png_roundtrip() {
        let mut src = RgbImage::new(32, 16);
        for (x, y, px) in src.enumerate_pixels_mut() {
            *px = Rgb([(x * 8) as u8, (y * 16) as u8, ((x + y) * 5) as u8]);
        }
        let dyn_img = DynamicImage::ImageRgb8(src.clone());
        let nhwc = image_to_vae_nhwc(&dyn_img).unwrap();
        assert_eq!(nhwc.dtype().unwrap(), DType::Float32);
        assert_eq!(nhwc.shape().unwrap().as_ref(), &[1, 16, 32, 3]);

        let png = vae_nhwc_to_png(&nhwc).unwrap();
        let decoded = image::load_from_memory(&png).unwrap().to_rgb8();
        assert_eq!(decoded.dimensions(), (32, 16));
        for (a, b) in src.as_raw().iter().zip(decoded.as_raw().iter()) {
            assert!(
                a.abs_diff(*b) <= 1,
                "RGB roundtrip drift > 1: orig={a}, got={b}"
            );
        }
    }

    #[test]
    fn test_cfg_norm_rescale_preserves_cond_l2_norm() {
        let cond =
            MxArray::from_float32(&[3.0, 4.0, 0.0, 0.0, 0.0, 5.0, 12.0, 0.0], &[1, 2, 4]).unwrap();
        let neg =
            MxArray::from_float32(&[1.0, 1.0, 1.0, 1.0, -1.0, 2.0, 3.0, 4.0], &[1, 2, 4]).unwrap();

        let rescaled = apply_cfg_norm_rescale(&cond, &neg, 4.0).unwrap();
        assert_eq!(rescaled.shape().unwrap().as_ref(), &[1, 2, 4]);
        let vals = rescaled.to_float32_vec().unwrap();

        // Token 0 cond norm = 5.0; token 1 cond norm = 13.0.
        let n0: f32 = vals[0..4].iter().map(|v| v * v).sum::<f32>().sqrt();
        let n1: f32 = vals[4..8].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((n0 - 5.0).abs() < 1e-4, "token 0 norm mismatch: {n0}");
        assert!((n1 - 13.0).abs() < 1e-4, "token 1 norm mismatch: {n1}");
    }

    fn png_crc32(bytes: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    /// Craft a minimal PNG with valid signature + valid IHDR (with valid CRC-32) + truncated
    /// IDAT header (zero pixel payload) so header inspection succeeds while full decode fails.
    fn craft_png_header_only(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(45);
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        out.extend_from_slice(&13u32.to_be_bytes());
        let mut ihdr = Vec::with_capacity(17);
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(2); // color type: RGB
        ihdr.push(0); // compression
        ihdr.push(0); // filter
        ihdr.push(0); // interlace
        let crc = png_crc32(&ihdr);
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&crc.to_be_bytes());
        // Truncated IDAT chunk header (stops `png::Decoder::read_info` cleanly without pixels).
        out.extend_from_slice(&4u32.to_be_bytes());
        out.extend_from_slice(b"IDAT");
        out
    }

    #[test]
    fn test_edit_decode_worker_count_bounds_live_pixels() {
        // 32 MP images decode 1 at a time (~128 MiB live RGBA8) even on 8-core hosts.
        assert_eq!(edit_decode_worker_count(4, 32_000_000, 8), 1);
        // 16 MP images run 2x parallel (~128 MiB live).
        assert_eq!(edit_decode_worker_count(4, 16_000_000, 8), 2);
        // 1-8 MP images still run full 4x parallel.
        assert_eq!(edit_decode_worker_count(4, 8_000_000, 8), 4);
        assert_eq!(edit_decode_worker_count(4, 1_000_000, 8), 4);
        // Respects smaller image count and smaller host parallelism.
        assert_eq!(edit_decode_worker_count(2, 1_000_000, 8), 2);
        assert_eq!(edit_decode_worker_count(4, 1_000_000, 2), 2);
        assert_eq!(edit_decode_worker_count(1, 1_000_000, 8), 1);
    }

    #[test]
    fn test_preflight_edit_image_headers_rejects_over_128mp_before_decode() {
        // 5 x 6000x5000 = 150 MP > 128 MP (each is 30 MP <= 32 MP per-image cap).
        // Because these PNGs have NO pixel body, any full pixel decode would fail with
        // `image_processing_error: Could not process image`, proving the cumulative check runs first.
        let hdr_30mp = craft_png_header_only(6000, 5000);
        assert!(validate_and_decode_image_bytes_upright(&hdr_30mp).is_err());

        let four_ok = vec![hdr_30mp.clone(); 4]; // 120 MP <= 128 MP
        assert_eq!(
            preflight_edit_image_headers(&four_ok, "QwenImagePipeline::edit").unwrap(),
            30_000_000
        );

        let five_over = vec![hdr_30mp; 5]; // 150 MP > 128 MP
        let err = preflight_edit_image_headers(&five_over, "QwenImagePipeline::edit").unwrap_err();
        assert_eq!(err.status, Status::InvalidArg);
        assert!(
            err.reason.contains("cumulative decoded pixels exceed max"),
            "expected cumulative pixel budget rejection before decode, got: {}",
            err.reason
        );

        // Single 6000x6000 = 36 MP > 32 MP per-image cap is also rejected by header preflight.
        let hdr_36mp = craft_png_header_only(6000, 6000);
        let err_single =
            preflight_edit_image_headers(&[hdr_36mp], "QwenImagePipeline::edit").unwrap_err();
        assert_eq!(err_single.status, Status::InvalidArg);
        assert!(err_single.reason.contains("image_processing_error:"));
    }

    #[test]
    fn test_template_prefix_drop_counts_if_tokenizer_present() {
        let tok_dir = Path::new(r"D:\mlx-node\models\qwen-image-shared\processor");
        if !tok_dir.is_dir() {
            return;
        }
        let tokenizer = load_hf_tokenizer_from_dir(tok_dir).unwrap();

        let t2i_prefix = T2I_PROMPT_TEMPLATE.split("{}").next().unwrap();
        let t2i_ids = tokenize_formatted(&tokenizer, t2i_prefix, None).unwrap();
        assert_eq!(t2i_ids.len(), T2I_DROP_PREFIX);
        assert_eq!(t2i_ids[0], 151_644); // <|im_start|>

        let edit_prefix = EDIT_PROMPT_TEMPLATE.split("{}").next().unwrap();
        let edit_ids = tokenize_formatted(&tokenizer, edit_prefix, None).unwrap();
        assert_eq!(edit_ids.len(), EDIT_DROP_PREFIX);
        assert_eq!(edit_ids[0], 151_644); // <|im_start|>
    }
}
