//! End-to-end Qwen-Image 2.1 unified inference pipeline:
//! - Text-to-Image and Multi-Image Editing in a single unified model (`QwenImage21Transformer` +
//!   `Qwen3VlEncoder` + `AutoencoderKLQwenImage21`)
//! - Native RGBA transparency: preserves 4-channel alpha through reference encoding and decodes
//!   transparent generations as `RGBA8` PNGs (or crisp `RGB8` PNGs when opaque) with
//!   white-composited JPEG thumbnails and step previews
//! - Step-invariant prefix KV caching (`prefill_prefix` + `forward_step_cached_emb` /
//!   `forward_cached_step_batched_cfg`), sharing `StepMod21` and `img_in(latents)` across CFG
//!   conditional & unconditional passes (with hoisted `PreparedUncachedContext21` fallback when
//!   prefix KV cache exceeds the GPU memory budget)
//! - Zero-bubble double-buffered denoising loop with cooperative cancellation and step previews
//! - Resident mode (`WiredResidency` acquired after all weights load) and sequential offload mode
//!   (`offload = true`, loading/dropping `Qwen3VlEncoder` and `QwenImage21Transformer` per stage
//!   while keeping `AutoencoderKLQwenImage21` resident)

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, GenericImageView, ImageEncoder, RgbImage, RgbaImage};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use rand::RngExt;
use tokenizers::Tokenizer;
use tracing::{info, warn};

use crate::array::{DType, MxArray, clear_cache, synchronize_and_clear_cache};
use crate::models::qwen3_vl::{Qwen3VlEncoder, is_qwen3_vl_gguf, validate_qwen3_vl_mmproj_gguf};
use crate::tokenizer::load_hf_tokenizer_from_dir;
use crate::vision::validate::validate_and_decode_image_bytes_upright;

use super::config::{FlowMatchSchedulerConfig, QwenImage21TransformerConfig};
use super::pipeline::{
    JS_SAFE_SEED_MASK, MAX_DENOISER_IMAGE_TOKENS, MAX_IMAGE_DIM, MAX_OUTPUT_PIXELS,
    QwenImageEditParams, QwenImageGenerateParams, QwenImageOutput, QwenImagePipelineConfig,
    SubmittedStep, VAE_IMAGE_AREA, calculate_dimensions, default_reference_size,
    edit_decode_worker_count, ensure_dir_exists, ensure_file_exists, preflight_edit_image_headers,
    resolve_optional_config, tokenize_formatted, validate_edit_image_buffers,
    validate_inference_steps, validate_prompt_bytes, validate_ref_image_area,
    validate_source_image_dimensions, validate_true_cfg_scale,
};
use super::rope_21::VLM_IMG_TOKENS_PER_SLOT;
use super::run::{
    PREVIEW_LATENT_SIDE_21, PreviewDownsampler, QwenImageRun, build_preview_21_with_downsampler,
    encode_thumbnail,
};
use super::scheduler::FlowMatchEulerDiscreteScheduler;
use super::transformer_21::{
    PreparedUncachedContext21, QwenImage21PrefixKvCache, QwenImage21Transformer,
    qwen_image_cuda_fast_enabled,
};
use super::vae_21::{
    AutoencoderKLQwenImage21, QwenImage21VaeConfig, is_qwen_image_21_vae_safetensors,
    pack_latents_21_nhwc, unpack_latents_21_nhwc,
};

/// Disable MLX CUDA Graph capture across dynamic-shape Qwen-Image 2.1 GPU stages
/// (VLM/image encode, DiT denoising, VAE decode) unless explicitly opted in via
/// `MLX_QWEN_IMAGE_CUDA_GRAPHS=1` or disabled via `MLX_QWEN_IMAGE_CUDA_FAST=0`.
fn acquire_qwen_image_cuda_graphs_guard() -> Option<crate::accelerator::CudaGraphsGuard> {
    if !qwen_image_cuda_fast_enabled() {
        return None;
    }
    if let Ok(val) = std::env::var("MLX_QWEN_IMAGE_CUDA_GRAPHS") {
        let trimmed = val.trim();
        if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
            return None;
        }
    }
    Some(crate::accelerator::CudaGraphsGuard::disable_for_prefill())
}

/// Official `diffusers` `QwenImage21Pipeline` system prompt.
pub const QWEN_21_SYSTEM_PROMPT: &str = "Comprehend and analyze the provided prompt.";

/// Exact system-turn prefix tokenized to determine `drop_prefix` (14 tokens on official Qwen3-VL
/// tokenizer, keeping `<|im_start|>user\n` onward).
pub const QWEN_21_SYSTEM_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Minimum allowed output image dimension (width or height) for Qwen-Image 2.1 (must be a
/// multiple of `vae_scale_factor * 2 = 32` so target latent grids divide cleanly into 2×2 slots).
pub const MIN_IMAGE_DIM_21: u32 = 32;

/// Minimum alpha byte below which a decoded Qwen-Image 2.1 image is treated as transparent and
/// saved as `RGBA8` PNG; pixels with all `alpha >= 245` are stripped to crisp `RGB8` PNG.
pub const ALPHA_OPAQUE_THRESHOLD: u8 = 245;

/// Maximum allowed expanded sequence length (text + merged vision tokens) in Qwen-Image 2.1.
pub const MAX_EDIT_TOTAL_TOKENS_21: usize = 12_288;

/// Validate Qwen-Image 2.1 output `(width, height)`: both must be multiples of `32` in
/// `32..=MAX_IMAGE_DIM` and `width * height <= MAX_OUTPUT_PIXELS`.
pub fn validate_output_dimensions_21(width: u32, height: u32) -> Result<()> {
    if !(MIN_IMAGE_DIM_21..=MAX_IMAGE_DIM).contains(&width)
        || !(MIN_IMAGE_DIM_21..=MAX_IMAGE_DIM).contains(&height)
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline: width ({width}) and height ({height}) must be in {MIN_IMAGE_DIM_21}..={MAX_IMAGE_DIM}"
            ),
        ));
    }
    if !width.is_multiple_of(32) || !height.is_multiple_of(32) {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline: width ({width}) and height ({height}) must be multiples of 32"
            ),
        ));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("QwenImage21Pipeline: pixel count overflow for {width}x{height}"),
            )
        })?;
    if pixels > MAX_OUTPUT_PIXELS {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline: output area {width}x{height} ({pixels} px) exceeds max {MAX_OUTPUT_PIXELS} px"
            ),
        ));
    }
    Ok(())
}

/// Validate all parameters for [`QwenImage21Pipeline::generate`] prior to running models.
pub fn validate_generate_params_21(params: &QwenImageGenerateParams) -> Result<()> {
    validate_prompt_bytes(&params.prompt, params.negative_prompt.as_deref())?;
    validate_inference_steps(params.steps)?;
    validate_true_cfg_scale(params.true_cfg_scale)?;
    validate_output_dimensions_21(params.width, params.height)?;
    Ok(())
}

/// Validate all parameters for [`QwenImage21Pipeline::edit`] prior to decoding images or running models.
pub fn validate_edit_params_21(params: &QwenImageEditParams) -> Result<()> {
    validate_prompt_bytes(&params.prompt, params.negative_prompt.as_deref())?;
    validate_edit_image_buffers(&params.images)?;
    validate_inference_steps(params.steps)?;
    validate_true_cfg_scale(params.true_cfg_scale)?;
    if let Some(area) = params.ref_image_area {
        validate_ref_image_area(area)?;
    }
    match (params.width, params.height) {
        (Some(w), Some(h)) => validate_output_dimensions_21(w, h)?,
        (Some(w), None) => {
            if !(MIN_IMAGE_DIM_21..=MAX_IMAGE_DIM).contains(&w) || !w.is_multiple_of(32) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21Pipeline::edit: width ({w}) must be a multiple of 32 in {MIN_IMAGE_DIM_21}..={MAX_IMAGE_DIM}"
                    ),
                ));
            }
        }
        (None, Some(h)) => {
            if !(MIN_IMAGE_DIM_21..=MAX_IMAGE_DIM).contains(&h) || !h.is_multiple_of(32) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImage21Pipeline::edit: height ({h}) must be a multiple of 32 in {MIN_IMAGE_DIM_21}..={MAX_IMAGE_DIM}"
                    ),
                ));
            }
        }
        (None, None) => {}
    }
    Ok(())
}

/// Format a Qwen-Image 2.1 text-to-image prompt (exact match to `diffusers` `QwenImage21Pipeline`).
///
/// Empty prompts `""` are replaced with `" "` because Qwen3-VL has no BOS token.
pub fn format_t2i_prompt_21(prompt: &str) -> String {
    let text = if prompt.is_empty() { " " } else { prompt };
    format!("{QWEN_21_SYSTEM_PREFIX}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
}

/// Format a Qwen-Image 2.1 image-conditioned editing prompt for `num_images >= 1` reference images
/// (exact match to `diffusers` `QwenImage21Pipeline`).
///
/// Places a single space between consecutive `<image{i}><|vision_start|><|image_pad|><|vision_end|>`
/// tags and NO space between the final `<|vision_end|>` and `{prompt}`. Empty prompts `""` are
/// replaced with `" "`.
pub fn format_edit_prompt_21(prompt: &str, num_images: usize) -> Result<String> {
    if num_images == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "format_edit_prompt_21 requires num_images >= 1",
        ));
    }
    let text = if prompt.is_empty() { " " } else { prompt };
    let img_prefix = (1..=num_images)
        .map(|i| format!("<image{i}><|vision_start|><|image_pad|><|vision_end|>"))
        .collect::<Vec<_>>()
        .join(" ");
    Ok(format!(
        "{QWEN_21_SYSTEM_PREFIX}<|im_start|>user\n{img_prefix}{text}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

/// Tokenize [`QWEN_21_SYSTEM_PREFIX`] with `add_special_tokens = false` to compute the exact
/// number of leading system-turn tokens to drop from Qwen3-VL hidden states (14 tokens on the
/// official Qwen3-VL tokenizer, retaining `<|im_start|>user\n` onward).
pub fn compute_drop_prefix_21(tokenizer: &Tokenizer) -> Result<usize> {
    let encoding = tokenizer
        .encode(QWEN_21_SYSTEM_PREFIX, false)
        .map_err(|e| {
            Error::from_reason(format!(
                "Failed to tokenize Qwen-Image 2.1 system prefix: {e}"
            ))
        })?;
    let drop_prefix = encoding.get_ids().len();
    if drop_prefix == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "QwenImage21Pipeline: QWEN_21_SYSTEM_PREFIX tokenized to 0 tokens",
        ));
    }
    Ok(drop_prefix)
}

/// Resize `img` to `(width, height)` using bicubic (`FilterType::CatmullRom`) filtering:
/// - Opaque inputs (`!img.color().has_alpha()`) stay `DynamicImage::ImageRgb8` (3-channel resize,
///   25% smaller H2D upload to VAE with GPU alpha=1.0 append, and hits `qwen3_vl/processing.rs`'s
///   zero-copy `ImageRgb8` fast path).
/// - Alpha-bearing inputs stay `DynamicImage::ImageRgba8` preserving the alpha channel intact.
fn resize_preserving_opacity(img: DynamicImage, width: u32, height: u32) -> DynamicImage {
    let (orig_w, orig_h) = img.dimensions();
    if !img.color().has_alpha() {
        return match img {
            DynamicImage::ImageRgb8(rgb) if orig_w == width && orig_h == height => {
                DynamicImage::ImageRgb8(rgb)
            }
            DynamicImage::ImageRgb8(rgb) => DynamicImage::ImageRgb8(image::imageops::resize(
                &rgb,
                width,
                height,
                FilterType::CatmullRom,
            )),
            other if orig_w == width && orig_h == height => {
                DynamicImage::ImageRgb8(other.to_rgb8())
            }
            other => DynamicImage::ImageRgb8(image::imageops::resize(
                &other.to_rgb8(),
                width,
                height,
                FilterType::CatmullRom,
            )),
        };
    }

    match img {
        DynamicImage::ImageRgba8(rgba) if orig_w == width && orig_h == height => {
            DynamicImage::ImageRgba8(rgba)
        }
        DynamicImage::ImageRgba8(rgba) => DynamicImage::ImageRgba8(image::imageops::resize(
            &rgba,
            width,
            height,
            FilterType::CatmullRom,
        )),
        other if orig_w == width && orig_h == height => DynamicImage::ImageRgba8(other.to_rgba8()),
        other => DynamicImage::ImageRgba8(image::imageops::resize(
            &other.to_rgba8(),
            width,
            height,
            FilterType::CatmullRom,
        )),
    }
}

/// Convert a `DynamicImage` into an FP32 NHWC RGBA tensor `[1, H, W, 4]` scaled to `[-1.0, 1.0]`
/// for [`AutoencoderKLQwenImage21::encode`], preserving the alpha channel intact.
///
/// For opaque inputs (`!img.color().has_alpha()`), uploads 3-channel RGB8 bytes (25% smaller H2D
/// transfer, zero CPU RGB->RGBA expansion) and appends an exact `+1.0` alpha plane on GPU.
pub fn image_to_vae_21_nhwc(img: &DynamicImage) -> Result<MxArray> {
    if !img.color().has_alpha() {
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
                format!("image_to_vae_21_nhwc: image has zero dimension ({w}x{h})"),
            ));
        }
        let u8_arr = MxArray::from_uint8(rgb.as_raw(), &[1, h as i64, w as i64, 3])?;
        let rgb_f32 = u8_arr.div_scalar(127.5)?.sub_scalar(1.0)?;
        let alpha_ones = MxArray::ones(&[1, h as i64, w as i64, 1], Some(DType::Float32))?;
        return MxArray::concatenate(&rgb_f32, &alpha_ones, 3);
    }

    let owned_rgba;
    let rgba: &RgbaImage = match img {
        DynamicImage::ImageRgba8(buf) => buf,
        other => {
            owned_rgba = other.to_rgba8();
            &owned_rgba
        }
    };
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("image_to_vae_21_nhwc: image has zero dimension ({w}x{h})"),
        ));
    }
    let u8_arr = MxArray::from_uint8(rgba.as_raw(), &[1, h as i64, w as i64, 4])?;
    u8_arr.div_scalar(127.5)?.sub_scalar(1.0)
}

/// Convert a decoded Qwen-Image 2.1 NHWC RGBA tensor `[1, H, W, 4]` in `[-1.0, 1.0]` into an
/// [`RgbaImage`] (`[0..=255]` uint8).
pub fn vae_21_nhwc_to_rgba(img_nhwc: &MxArray) -> Result<RgbaImage> {
    let shape = img_nhwc.shape()?;
    if shape.len() != 4 || shape[0] != 1 || shape[3] != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "vae_21_nhwc_to_rgba: expected shape [1, H, W, 4], got {:?}",
                shape.as_ref()
            ),
        ));
    }
    let h = u32::try_from(shape[1]).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("vae_21_nhwc_to_rgba: invalid height {}", shape[1]),
        )
    })?;
    let w = u32::try_from(shape[2]).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("vae_21_nhwc_to_rgba: invalid width {}", shape[2]),
        )
    })?;
    if h == 0 || w == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("vae_21_nhwc_to_rgba: image has zero dimension ({w}x{h})"),
        ));
    }

    // `mlx_qwen_image_to_rgb_u8` operates purely elementwise over `x.size()`, so it handles
    // `[1, H, W, 4]` RGBA directly in one fused Metal/CUDA dispatch.
    let gpu_u8 = if crate::accelerator::metal_ops_available() || qwen_image_cuda_fast_enabled() {
        // SAFETY: `img_nhwc` is a live `MxArray` handle; C++ validates dtype and returns null on miss.
        let handle = unsafe { sys::mlx_qwen_image_to_rgb_u8(img_nhwc.as_raw_ptr().cast_const()) };
        if !handle.is_null() {
            Some(MxArray::from_handle(handle, "qwen_image_21_to_rgba_u8")?)
        } else {
            None
        }
    } else {
        None
    };
    let u8_img = match gpu_u8 {
        Some(arr) => arr,
        None => {
            let f32_img = if img_nhwc.dtype()? == DType::Float32 {
                img_nhwc.clone()
            } else {
                img_nhwc.astype(DType::Float32)?
            };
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
    let rgba_bytes = u8_img.to_uint8()?;

    RgbaImage::from_raw(w, h, rgba_bytes).ok_or_else(|| {
        Error::from_reason(format!(
            "vae_21_nhwc_to_rgba: pixel buffer size mismatch for {w}x{h} RGBA image"
        ))
    })
}

/// Whether `rgba` contains any genuinely transparent pixel (`alpha < ALPHA_OPAQUE_THRESHOLD`).
pub fn has_transparency(rgba: &RgbaImage) -> bool {
    rgba.as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] < ALPHA_OPAQUE_THRESHOLD)
}

/// Strip the alpha channel from an opaque `RgbaImage` directly into an `RgbImage` without
/// blending, keeping crisp opaque RGB pixels.
pub fn strip_alpha_to_rgb(rgba: &RgbaImage) -> RgbImage {
    let (w, h) = rgba.dimensions();
    let (src_px, _) = rgba.as_raw().as_chunks::<4>();
    let mut out = RgbImage::new(w, h);
    let (dst_px, _) = out.as_mut().as_chunks_mut::<3>();
    for (px_in, px_out) in src_px.iter().zip(dst_px.iter_mut()) {
        px_out[0] = px_in[0];
        px_out[1] = px_in[1];
        px_out[2] = px_in[2];
    }
    out
}

/// Alpha-composite an `RgbaImage` onto pure white `(255, 255, 255)` for JPEG thumbnails.
pub fn composite_rgba_on_white(rgba: &RgbaImage) -> RgbImage {
    let (w, h) = rgba.dimensions();
    let (src_px, _) = rgba.as_raw().as_chunks::<4>();
    let mut out = RgbImage::new(w, h);
    let (dst_px, _) = out.as_mut().as_chunks_mut::<3>();
    for (px_in, px_out) in src_px.iter().zip(dst_px.iter_mut()) {
        let a = u32::from(px_in[3]);
        if a == 255 {
            px_out[0] = px_in[0];
            px_out[1] = px_in[1];
            px_out[2] = px_in[2];
        } else if a == 0 {
            px_out[0] = 255;
            px_out[1] = 255;
            px_out[2] = 255;
        } else {
            let bg = 255u32 * (255u32 - a);
            px_out[0] = ((u32::from(px_in[0]) * a + bg + 127) / 255) as u8;
            px_out[1] = ((u32::from(px_in[1]) * a + bg + 127) / 255) as u8;
            px_out[2] = ((u32::from(px_in[2]) * a + bg + 127) / 255) as u8;
        }
    }
    out
}

fn encode_png_rgb(rgb: &RgbImage) -> Result<Vec<u8>> {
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
        .map_err(|e| Error::from_reason(format!("Failed to encode RGB PNG image: {e}")))?;
    Ok(png_bytes)
}

fn encode_png_rgba(rgba: &RgbaImage) -> Result<Vec<u8>> {
    let mut png_bytes = Vec::with_capacity(rgba.as_raw().len());
    let encoder = PngEncoder::new_with_quality(
        Cursor::new(&mut png_bytes),
        CompressionType::Fast,
        PngFilterType::Up,
    );
    encoder
        .write_image(
            rgba.as_raw(),
            rgba.width(),
            rgba.height(),
            ExtendedColorType::Rgba8,
        )
        .map_err(|e| Error::from_reason(format!("Failed to encode RGBA PNG image: {e}")))?;
    Ok(png_bytes)
}

/// Encode an `RgbaImage` as `RGBA8` PNG if any pixel has `alpha < ALPHA_OPAQUE_THRESHOLD`, else
/// strip near-255 alpha and encode crisp `RGB8` PNG. Returns `(png_bytes, encoded_as_rgba)`.
pub fn encode_rgba_or_rgb_png(rgba: &RgbaImage) -> Result<(Vec<u8>, bool)> {
    if has_transparency(rgba) {
        Ok((encode_png_rgba(rgba)?, true))
    } else {
        let rgb = strip_alpha_to_rgb(rgba);
        Ok((encode_png_rgb(&rgb)?, false))
    }
}

/// Encode both the final PNG (`RGBA8` when transparent, `RGB8` when opaque) and the JPEG
/// thumbnail (white-composited before downscaling to `<= 768px` when transparent, direct RGB
/// when opaque) concurrently.
pub fn encode_rgba_png_and_thumbnail(rgba: &RgbaImage) -> Result<(Vec<u8>, Vec<u8>)> {
    if has_transparency(rgba) {
        std::thread::scope(|scope| {
            let thumb_handle = scope.spawn(|| {
                // Composite straight-alpha RGBA onto white BEFORE downscaling so RGB values
                // under fully transparent (`alpha == 0`) pixels never bleed into opaque edges
                // during resizing, and downscaling filters 3-channel RGB instead of 4-channel RGBA.
                let composited = composite_rgba_on_white(rgba);
                encode_thumbnail(&composited)
            });
            let png = encode_png_rgba(rgba)?;
            let thumbnail = thumb_handle
                .join()
                .map_err(|_| Error::from_reason("Thumbnail encoding thread panicked"))??;
            Ok((png, thumbnail))
        })
    } else {
        let rgb = strip_alpha_to_rgb(rgba);
        std::thread::scope(|scope| {
            let thumb_handle = scope.spawn(|| encode_thumbnail(&rgb));
            let png = encode_png_rgb(&rgb)?;
            let thumbnail = thumb_handle
                .join()
                .map_err(|_| Error::from_reason("Thumbnail encoding thread panicked"))??;
            Ok((png, thumbnail))
        })
    }
}

/// Convert a decoded Qwen-Image 2.1 NHWC RGBA tensor `[1, H, W, 4]` in `[-1.0, 1.0]` directly
/// into PNG bytes (`RGBA8` when transparent, `RGB8` when opaque).
pub fn vae_21_nhwc_to_png(img_nhwc: &MxArray) -> Result<Vec<u8>> {
    let rgba = vae_21_nhwc_to_rgba(img_nhwc)?;
    let (png, _) = encode_rgba_or_rgb_png(&rgba)?;
    Ok(png)
}

/// Apply Qwen-Image 2.1 classifier-free guidance in FP32 WITHOUT guidance norm rescaling
/// (exact match to `diffusers` `pipeline_qwenimage21.py:813`):
/// `out = neg + true_cfg_scale * (cond - neg)`.
pub fn apply_cfg_21(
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
    neg_f32.add(&diff.mul_scalar(f64::from(true_cfg_scale))?)
}

/// Check if an auto-discovered JSON config has a `_class_name` field that contradicts `expected`.
/// Returns `true` if `_class_name` is absent or equals `expected`.
fn json_class_name_matches(path: &Path, expected: &str) -> bool {
    let Ok(content) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) else {
        return true;
    };
    match val.get("_class_name").and_then(|v| v.as_str()) {
        Some(name) => name == expected,
        None => true,
    }
}

fn push_unique_candidate(candidates: &mut Vec<PathBuf>, path: PathBuf) {
    if !candidates.contains(&path) {
        candidates.push(path);
    }
}

fn resolve_optional_config_checked<T, F>(
    explicit: Option<&Path>,
    candidates: &[PathBuf],
    expected_class: &str,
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
        if candidate.is_file() && json_class_name_matches(candidate, expected_class) {
            return Ok(Some(loader(candidate)?));
        }
    }
    Ok(None)
}

fn validate_t2i_token_len_21(ids: &[u32], drop_prefix: usize, label: &str) -> Result<usize> {
    if ids.len() <= drop_prefix {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline: {label} tokenized to {} tokens <= drop_prefix ({drop_prefix})",
                ids.len()
            ),
        ));
    }
    let prompt_len = ids.len() - drop_prefix;
    if prompt_len > MAX_EDIT_TOTAL_TOKENS_21 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline: {label} sequence length ({prompt_len} tokens) exceeds max {MAX_EDIT_TOTAL_TOKENS_21} tokens"
            ),
        ));
    }
    Ok(prompt_len)
}

fn validate_edit_expanded_tokens_21(
    ids: &[u32],
    num_images: usize,
    total_vision_tokens: usize,
    drop_prefix: usize,
    image_token_id: u32,
    label: &str,
) -> Result<()> {
    let placeholder_count = ids.iter().filter(|&&id| id == image_token_id).count();
    if placeholder_count != num_images {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline::edit: {label} contains {placeholder_count} <|image_pad|> tokens, expected {num_images}"
            ),
        ));
    }
    let text_tokens = ids.len().saturating_sub(num_images);
    let expanded_tokens = text_tokens
        .checked_add(total_vision_tokens)
        .ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("QwenImage21Pipeline::edit: {label} expanded token count overflow"),
            )
        })?;
    if expanded_tokens <= drop_prefix {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline::edit: {label} expanded length ({expanded_tokens}) <= drop_prefix ({drop_prefix})"
            ),
        ));
    }
    let post_drop_tokens = expanded_tokens - drop_prefix;
    if post_drop_tokens > MAX_EDIT_TOTAL_TOKENS_21 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "QwenImage21Pipeline::edit: {label} expanded sequence length ({post_drop_tokens} tokens) exceeds max {MAX_EDIT_TOTAL_TOKENS_21} tokens"
            ),
        ));
    }
    Ok(())
}

type EncodedPrompt21 = (MxArray, Vec<bool>);

fn encode_t2i_prompts_21(
    encoder: &Qwen3VlEncoder,
    tokenizer: &Tokenizer,
    drop_prefix: usize,
    prompt: &str,
    negative_prompt: Option<&str>,
) -> Result<(EncodedPrompt21, Option<EncodedPrompt21>)> {
    let formatted = format_t2i_prompt_21(prompt);
    let ids = tokenize_formatted(tokenizer, &formatted, None)?;
    let prompt_len = validate_t2i_token_len_21(&ids, drop_prefix, "prompt")?;

    let neg_ids = match negative_prompt {
        Some(neg) => {
            let neg_formatted = format_t2i_prompt_21(neg);
            let n_ids = tokenize_formatted(tokenizer, &neg_formatted, None)?;
            let neg_len = validate_t2i_token_len_21(&n_ids, drop_prefix, "negative_prompt")?;
            Some((n_ids, neg_len))
        }
        None => None,
    };

    // Always pass `apply_final_norm = false` for Qwen-Image 2.1 (pre-norm last-layer hidden state).
    // When CFG is active, batch pos + neg into a single `B = 2` causal forward pass.
    let (prompt_embeds, neg_encoded) = match neg_ids {
        Some((ref n_ids, neg_len)) => {
            let (pos_emb, neg_emb) = encoder.encode_text_pair(&ids, n_ids, drop_prefix, false)?;
            (pos_emb, Some((neg_emb, vec![false; neg_len])))
        }
        None => (encoder.encode_text(&ids, drop_prefix, false)?, None),
    };
    let pos_mask = vec![false; prompt_len];

    if let Some((ref neg_embeds, _)) = neg_encoded {
        MxArray::eval_arrays_with_context(
            &[&prompt_embeds, neg_embeds],
            "qwen_image_21_t2i_encode",
        )?;
    } else {
        MxArray::eval_arrays_with_context(&[&prompt_embeds], "qwen_image_21_t2i_encode")?;
    }
    crate::array::memory::synchronize_checked("qwen_image_21_t2i_encode")?;

    Ok(((prompt_embeds, pos_mask), neg_encoded))
}

fn encode_edit_prompts_21(
    encoder: &Qwen3VlEncoder,
    tokenizer: &Tokenizer,
    drop_prefix: usize,
    cond_images: &[DynamicImage],
    prompt: &str,
    negative_prompt: Option<&str>,
    pending_image_latents: Option<&MxArray>,
) -> Result<(EncodedPrompt21, Option<EncodedPrompt21>)> {
    let formatted = format_edit_prompt_21(prompt, cond_images.len())?;
    let ids = tokenize_formatted(tokenizer, &formatted, None)?;

    let neg_ids = match negative_prompt {
        Some(neg) => {
            let neg_formatted = format_edit_prompt_21(neg, cond_images.len())?;
            Some(tokenize_formatted(tokenizer, &neg_formatted, None)?)
        }
        None => None,
    };

    // Validate exact merged vision token count and expanded sequence length BEFORE running ViT.
    let resize_factor = encoder.config().vision_config.resize_factor();
    if resize_factor == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "QwenImage21Pipeline::edit: invalid Qwen3-VL vision resize_factor 0",
        ));
    }
    let mut total_vision_tokens: usize = 0;
    for img in cond_images {
        let (w, h) = img.dimensions();
        if !w.is_multiple_of(resize_factor) || !h.is_multiple_of(resize_factor) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Pipeline::edit: condition image ({w}x{h}) is not divisible by vision resize_factor ({resize_factor})"
                ),
            ));
        }
        let merged = ((w / resize_factor) as usize)
            .checked_mul((h / resize_factor) as usize)
            .ok_or_else(|| {
                Error::from_reason("QwenImage21Pipeline::edit: vision token count overflow")
            })?;
        total_vision_tokens = total_vision_tokens.checked_add(merged).ok_or_else(|| {
            Error::from_reason("QwenImage21Pipeline::edit: total vision token count overflow")
        })?;
    }

    let image_token_id = encoder.config().image_token_id;
    validate_edit_expanded_tokens_21(
        &ids,
        cond_images.len(),
        total_vision_tokens,
        drop_prefix,
        image_token_id,
        "prompt",
    )?;
    if let Some(ref n_ids) = neg_ids {
        validate_edit_expanded_tokens_21(
            n_ids,
            cond_images.len(),
            total_vision_tokens,
            drop_prefix,
            image_token_id,
            "negative_prompt",
        )?;
    }

    // Encode vision once (flattening RGBA onto white internally for Qwen3-VL ViT). When CFG is
    // active, compute the shared visual prefix once with a temporary KV cache and run only the
    // short positive/negative text suffixes against it.
    let vision = encoder.encode_vision_images_exact_async(cond_images)?;
    let ((prompt_embeds, pos_mask), neg_encoded) = match neg_ids {
        Some(ref n_ids) => {
            let (pos, neg) = encoder.encode_multimodal_pair_with_vision_and_mask(
                &ids,
                n_ids,
                &vision,
                drop_prefix,
                false,
            )?;
            (pos, Some(neg))
        }
        None => (
            encoder.encode_multimodal_with_vision_and_mask(&ids, &vision, drop_prefix, false)?,
            None,
        ),
    };

    let mut eval_targets: Vec<&MxArray> = Vec::with_capacity(3);
    eval_targets.push(&prompt_embeds);
    if let Some((ref neg_embeds, _)) = neg_encoded {
        eval_targets.push(neg_embeds);
    }
    if let Some(pending) = pending_image_latents {
        eval_targets.push(pending);
    }
    MxArray::eval_arrays_with_context(&eval_targets, "qwen_image_21_edit_encode")?;
    crate::array::memory::synchronize_checked("qwen_image_21_edit_encode")?;

    Ok(((prompt_embeds, pos_mask), neg_encoded))
}

fn encode_reference_vae_latents_21(
    vae: &AutoencoderKLQwenImage21,
    cond_images: &[DynamicImage],
    sync_eval: bool,
) -> Result<MxArray> {
    let mut packed_refs = Vec::with_capacity(cond_images.len());
    let mut prev_packed: Option<MxArray> = None;
    let total_refs = cond_images.len();
    for (idx, img) in cond_images.iter().enumerate() {
        let nhwc = image_to_vae_21_nhwc(img)?;
        let latents = vae.encode(&nhwc)?;
        let packed = pack_latents_21_nhwc(&latents)?;
        // Double-buffered async submission across multiple reference images.
        if idx + 1 < total_refs {
            MxArray::async_eval_arrays_with_context(&[&packed], "qwen_image_21_ref_vae_encode")?;
            if let Some(prev) = prev_packed.take() {
                MxArray::eval_arrays_with_context(&[&prev], "qwen_image_21_ref_vae_pipeline_wait")?;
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
        MxArray::eval_arrays_with_context(&[&image_latents], "qwen_image_21_edit_vae_encode")?;
        crate::array::memory::synchronize_checked("qwen_image_21_edit_vae_encode")?;
    } else {
        // Resident mode on Metal: submit reference VAE encode asynchronously so GPU VAE
        // execution overlaps with CPU vision preprocessing and VLM graph submission.
        MxArray::async_eval_arrays_with_context(
            &[&image_latents],
            "qwen_image_21_edit_vae_encode",
        )?;
    }
    Ok(image_latents)
}

/// Estimate total byte footprint of persistent prefix KV cache(s) retained across
/// denoising steps: `2 (K, V) * num_layers * (pos_prefix_tokens + neg_prefix_tokens) * inner_dim * elem_bytes`.
pub(crate) fn estimate_prefix_kv_cache_bytes(
    pos_prefix_tokens: usize,
    neg_prefix_tokens: usize,
    num_layers: usize,
    inner_dim: usize,
    elem_bytes: usize,
) -> u64 {
    let total_tokens = (pos_prefix_tokens as u64).saturating_add(neg_prefix_tokens as u64);
    2u64.saturating_mul(num_layers as u64)
        .saturating_mul(total_tokens)
        .saturating_mul(inner_dim as u64)
        .saturating_mul(elem_bytes as u64)
}

/// Decide whether the persistent prefix KV cache fits comfortably in the remaining GPU
/// memory budget (`<= avail / 3`, leaving 2/3 of remaining working set for per-step
/// activations, SDPA buffers, and VAE decode).
///
/// When `memory_limit_bytes == 0` (device limit unavailable), preserves the cached path.
pub(crate) fn should_use_prefix_kv_cache(
    kv_bytes: u64,
    memory_limit_bytes: u64,
    active_bytes: u64,
) -> bool {
    if memory_limit_bytes == 0 {
        return true;
    }
    let avail = memory_limit_bytes.saturating_sub(active_bytes);
    let kv_budget = avail / 3;
    kv_bytes <= kv_budget
}

/// Minimum host physical RAM (`24 GiB`) required before Tier-2 offload may keep the DiT
/// resident across requests. Strictly excludes 16 GiB Macs regardless of MLX's default
/// Metal allocator limit (`min(1.5 * working_set, 0.95 * physical_memory)` ~= 15.2 GiB).
const MIN_DIT_RESIDENT_PHYSICAL_BYTES: u64 = 24u64 << 30;

/// Working-set headroom (`1.5 GiB`) reserved for activations and scratch buffers during Stage 1
/// when deciding whether DiT can stay resident in `offload = true` mode.
const DIT_RESIDENT_HEADROOM_BYTES: u64 = 1536u64 << 20;

/// Inputs to [`should_keep_dit_resident_in_offload`], capturing host RAM, GPU working-set /
/// allocator limits, live memory, and checkpoint sizes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OffloadResidencyInputs {
    pub physical_memory_bytes: Option<u64>,
    pub working_set_bytes: Option<u64>,
    pub memory_limit_bytes: u64,
    pub active_bytes: u64,
    pub resident_pipeline_bytes: u64,
    pub dit_bytes: u64,
    pub encoder_bytes: u64,
    pub vae_bytes: u64,
}

/// Decide whether Tier-2 offload (keep DiT + VAE resident across requests, offload only Qwen3-VL)
/// fits safely inside the GPU working set without breaking 16 GiB Mac strict sequential offload.
///
/// - Requires host physical RAM `>= 24 GiB` (strictly excludes 16 GiB Macs even when MLX's
///   allocator limit defaults to `~15.2 GiB`).
/// - Requires a known non-zero GPU `working_set_bytes` (never guesses when unknown), bounded by
///   `memory_limit_bytes` when non-zero.
/// - Requires all component file sizes (`dit_bytes`, `encoder_bytes`, `vae_bytes`) to be `> 0`.
/// - Accounts for live MLX allocations outside this pipeline's already-resident `dit` / `vae`
///   (`other_active = active_bytes.saturating_sub(resident_pipeline_bytes)`).
/// - Requires `other_active + dit_bytes + encoder_bytes + vae_bytes + 1.5 GiB <= effective_budget`.
pub(crate) fn should_keep_dit_resident_in_offload(inputs: OffloadResidencyInputs) -> bool {
    let Some(phys) = inputs.physical_memory_bytes else {
        return false;
    };
    if phys < MIN_DIT_RESIDENT_PHYSICAL_BYTES {
        return false;
    }
    let Some(ws) = inputs.working_set_bytes.filter(|&w| w > 0) else {
        return false;
    };
    if inputs.dit_bytes == 0 || inputs.encoder_bytes == 0 || inputs.vae_bytes == 0 {
        return false;
    }
    let effective_budget = if inputs.memory_limit_bytes > 0 {
        ws.min(inputs.memory_limit_bytes)
    } else {
        ws
    };
    let other_active = inputs
        .active_bytes
        .saturating_sub(inputs.resident_pipeline_bytes);
    let needed = other_active
        .saturating_add(inputs.dit_bytes)
        .saturating_add(inputs.encoder_bytes)
        .saturating_add(inputs.vae_bytes)
        .saturating_add(DIT_RESIDENT_HEADROOM_BYTES);
    needed <= effective_budget
}

#[derive(Clone, Copy)]
struct PreviewTarget21<'a> {
    vae: &'a AutoencoderKLQwenImage21,
    height: u32,
    width: u32,
}

enum DenoiseContext21 {
    Cached {
        cond_kv: QwenImage21PrefixKvCache,
        neg_kv: Option<QwenImage21PrefixKvCache>,
    },
    Uncached {
        cond_ctx: PreparedUncachedContext21,
        neg_ctx: Option<PreparedUncachedContext21>,
    },
}

#[allow(clippy::too_many_arguments)]
fn denoise_latents_21(
    transformer: &QwenImage21Transformer,
    mut latents: MxArray,
    ref_latents: Option<&MxArray>,
    prompt_embeds: &MxArray,
    pos_vlm_mask: &[bool],
    neg_prompt: Option<(&MxArray, &[bool])>,
    img_shapes: &[(usize, usize)],
    target_seq_len: usize,
    scheduler: &FlowMatchEulerDiscreteScheduler,
    true_cfg_scale: f32,
    run: &mut QwenImageRun,
    preview: Option<PreviewTarget21<'_>>,
) -> Result<MxArray> {
    let timesteps = scheduler.timesteps();
    let num_train_timesteps = scheduler.config().num_train_timesteps as f64;
    let target_vlm_slots = target_seq_len / VLM_IMG_TOKENS_PER_SLOT;

    // Append `target_tokens / 4` `true` entries to each VLM image-pad mask before prefill.
    let mut pos_img_mask = Vec::with_capacity(pos_vlm_mask.len() + target_vlm_slots);
    pos_img_mask.extend_from_slice(pos_vlm_mask);
    pos_img_mask.extend(std::iter::repeat_n(true, target_vlm_slots));

    let neg_img_mask = neg_prompt.map(|(_, mask)| {
        let mut full = Vec::with_capacity(mask.len() + target_vlm_slots);
        full.extend_from_slice(mask);
        full.extend(std::iter::repeat_n(true, target_vlm_slots));
        full
    });

    let ref_tokens: usize = img_shapes[..img_shapes.len().saturating_sub(1)]
        .iter()
        .map(|&(h, w)| h.saturating_mul(w))
        .fold(0usize, usize::saturating_add);
    let pos_text_tokens = pos_vlm_mask.iter().filter(|&&is_img| !is_img).count();
    let pos_prefix_tokens = pos_text_tokens.saturating_add(ref_tokens);
    let neg_prefix_tokens = neg_prompt.map_or(0, |(_, mask)| {
        mask.iter()
            .filter(|&&is_img| !is_img)
            .count()
            .saturating_add(ref_tokens)
    });

    let cfg = transformer.config();
    let elem_bytes = match transformer.compute_dtype() {
        DType::Float32 => 4,
        _ => 2,
    };
    let bf16_kv_bytes = estimate_prefix_kv_cache_bytes(
        pos_prefix_tokens,
        neg_prefix_tokens,
        transformer.num_layers(),
        usize::try_from(cfg.inner_dim()).unwrap_or(0),
        elem_bytes,
    );
    let cfg_batch: i64 = if neg_prompt.is_some() { 2 } else { 1 };
    let sage_kv_bytes = (transformer.estimate_cuda_sage_prefix_cache_bytes_for_shape(
        pos_prefix_tokens,
        target_seq_len,
        cfg_batch,
    ) as u64)
        .saturating_add(transformer.estimate_cuda_sage_prefix_cache_bytes_for_shape(
            neg_prefix_tokens,
            target_seq_len,
            cfg_batch,
        ) as u64);
    let kv_bytes = bf16_kv_bytes.saturating_add(sage_kv_bytes);
    let mem_limit = crate::array::memory::memory_limit_bytes();
    let active_bytes = crate::array::memory::active_memory_bytes();
    let kv_fits_budget = should_use_prefix_kv_cache(kv_bytes, mem_limit, active_bytes);
    let use_kv_cache = cfg.causal_condition && kv_fits_budget;
    if cfg.causal_condition && !kv_fits_budget {
        info!(
            kv_bytes,
            active_bytes,
            mem_limit,
            kv_mib = kv_bytes / (1 << 20),
            active_mib = active_bytes / (1 << 20),
            mem_limit_mib = mem_limit / (1 << 20),
            pos_prefix_tokens,
            neg_prefix_tokens,
            "Qwen-Image 2.1 prefix KV cache exceeds memory budget; switching to memory-bounded forward_joint_uncached (zero persistent 32-layer KV cache, identical block-causal math)"
        );
    }

    let denoise_ctx = if use_kv_cache {
        let cond_kv =
            transformer.prefill_prefix(prompt_embeds, ref_latents, img_shapes, &pos_img_mask)?;
        let neg_kv = match (neg_prompt, neg_img_mask.as_deref()) {
            (Some((neg_embeds, _)), Some(neg_mask)) => {
                Some(transformer.prefill_prefix(neg_embeds, ref_latents, img_shapes, neg_mask)?)
            }
            _ => None,
        };

        // Ensure all prefix KV cache tensors & target RoPE tables are asynchronously flushed
        // before step 0 graph construction starts.
        let mut prefill_refs: Vec<&MxArray> = Vec::with_capacity(
            cond_kv.layers.len() * 2 + 2 + neg_kv.as_ref().map_or(0, |n| n.layers.len() * 2 + 2),
        );
        for (k, v) in &cond_kv.layers {
            prefill_refs.push(k);
            prefill_refs.push(v);
        }
        prefill_refs.push(&cond_kv.target_cos);
        prefill_refs.push(&cond_kv.target_sin);
        if let Some(ref nkv) = neg_kv {
            for (k, v) in &nkv.layers {
                prefill_refs.push(k);
                prefill_refs.push(v);
            }
            prefill_refs.push(&nkv.target_cos);
            prefill_refs.push(&nkv.target_sin);
        }
        MxArray::async_eval_arrays_with_context(&prefill_refs, "qwen_image_21_prefill")?;
        DenoiseContext21::Cached { cond_kv, neg_kv }
    } else {
        // Hoist step-invariant RoPE tables, projected prefix hidden states, t=0 modulation, and
        // block-causal segment masks ONCE before the denoising loop starts.
        let cond_ctx = transformer.prepare_uncached_context(
            prompt_embeds,
            ref_latents,
            img_shapes,
            &pos_img_mask,
        )?;
        let neg_ctx = match (neg_prompt, neg_img_mask.as_deref()) {
            (Some((neg_embeds, _)), Some(neg_mask)) => Some(transformer.prepare_uncached_context(
                neg_embeds,
                ref_latents,
                img_shapes,
                neg_mask,
            )?),
            _ => None,
        };
        let mut prepare_refs = cond_ctx.eval_arrays();
        if let Some(ref nctx) = neg_ctx {
            prepare_refs.extend(nctx.eval_arrays());
        }
        MxArray::async_eval_arrays_with_context(&prepare_refs, "qwen_image_21_uncached_prepare")?;
        DenoiseContext21::Uncached { cond_ctx, neg_ctx }
    };

    let total_steps = timesteps.len();
    let preview_downsampler = if total_steps > 1 {
        preview
            .map(|target| {
                PreviewDownsampler::new(
                    (target.height / 16) as usize,
                    (target.width / 16) as usize,
                    PREVIEW_LATENT_SIDE_21,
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
            // Drain all in-flight GPU work so a later run never encounters this run's error.
            if let Some(prev) = submitted.take() {
                MxArray::eval_arrays_with_context(
                    &prev.arrays(),
                    "qwen_image_21_denoise_cancel_drain",
                )?;
            }
            crate::array::memory::synchronize_checked("qwen_image_21_denoise_cancel_drain")?;
            return Err(cancelled);
        }

        let t_sigma = (timestep / num_train_timesteps) as f32;
        // Share BOTH `step_mod` and `target_emb = img_in(latents)` across cond & uncond CFG
        // in both cached-KV and hoisted-uncached modes.
        let step_mod = transformer.prepare_step_modulation(t_sigma)?;
        let target_emb = transformer.project_image_latents(&latents)?;
        let noise_pred = match &denoise_ctx {
            DenoiseContext21::Cached { cond_kv, neg_kv } => {
                if let Some(nkv) = neg_kv {
                    let (cond_pred, neg_pred) = transformer.forward_cached_step_batched_cfg(
                        &target_emb,
                        &step_mod,
                        cond_kv,
                        nkv,
                    )?;
                    apply_cfg_21(&cond_pred, &neg_pred, true_cfg_scale)?
                } else {
                    transformer.forward_step_cached_emb(&target_emb, &step_mod, cond_kv)?
                }
            }
            DenoiseContext21::Uncached { cond_ctx, neg_ctx } => {
                let cond_pred = transformer.forward_joint_uncached_prepared_emb(
                    &target_emb,
                    &step_mod,
                    cond_ctx,
                )?;
                if let Some(nctx) = neg_ctx {
                    MxArray::async_eval_arrays_with_context(
                        &[&cond_pred],
                        "qwen_image_21_dit_joint_cond",
                    )?;
                    let neg_pred = transformer.forward_joint_uncached_prepared_emb(
                        &target_emb,
                        &step_mod,
                        nctx,
                    )?;
                    apply_cfg_21(&cond_pred, &neg_pred, true_cfg_scale)?
                } else {
                    cond_pred
                }
            }
        };

        let is_final_step = step_idx + 1 == total_steps;
        // Skip preview VAE decode on the final step: full VAE decode runs immediately after
        // denoising, and the final progress event carries `preview: None`.
        let step_preview = if !is_final_step {
            preview.and_then(|target| {
                build_preview_21_with_downsampler(
                    target.vae,
                    &latents,
                    &noise_pred,
                    timestep / num_train_timesteps,
                    target.height,
                    target.width,
                    preview_downsampler.as_ref(),
                )
                .inspect_err(|error| warn!(%error, "Qwen-Image 2.1 step preview failed"))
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
            MxArray::async_eval_arrays_with_context(&step.arrays(), "qwen_image_21_denoise_step")?;
            if let Some(prev) = submitted.take()
                && let Err(err) = prev.finish(run, step_idx, total_steps)
            {
                let _ = MxArray::eval_arrays_with_context(
                    &step.arrays(),
                    "qwen_image_21_denoise_error_drain",
                );
                let _ =
                    crate::array::memory::synchronize_checked("qwen_image_21_denoise_error_drain");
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
                    "qwen_image_21_denoise_final",
                )?;
                if let Err(err) = prev.finish(run, step_idx, total_steps) {
                    let _ = MxArray::eval_arrays_with_context(
                        &step.arrays(),
                        "qwen_image_21_denoise_error_drain",
                    );
                    let _ = crate::array::memory::synchronize_checked(
                        "qwen_image_21_denoise_error_drain",
                    );
                    return Err(err);
                }
            }
            MxArray::eval_arrays_with_context(&step.arrays(), "qwen_image_21_denoise_final")?;
            crate::array::memory::synchronize_checked("qwen_image_21_denoise_final")?;
            run.check()?;
            step.report(run, total_steps, total_steps);
        }
    }

    Ok(latents)
}

fn decode_latents_21(
    vae: &AutoencoderKLQwenImage21,
    latents: &MxArray,
    height: u32,
    width: u32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let h_lat = (height / 16) as usize;
    let w_lat = (width / 16) as usize;
    let unpacked = unpack_latents_21_nhwc(latents, h_lat, w_lat)?;
    let rgba = vae_21_nhwc_to_rgba(&vae.decode(&unpacked)?)?;
    encode_rgba_png_and_thumbnail(&rgba)
}

/// On-disk identity snapshot for invalidating a Tier-2 cached offload transformer if the
/// checkpoint file at `transformer_path` is atomically replaced or modified between requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TransformerFileIdentity {
    len: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl TransformerFileIdentity {
    fn from_path(path: &Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        Some(Self::from_metadata(&meta))
    }

    fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev: meta.dev(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            ctime: meta.ctime(),
            #[cfg(unix)]
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

/// End-to-end Qwen-Image 2.1 inference pipeline supporting unified Text-to-Image, Multi-Image
/// Editing, native RGBA transparency, step previews, cancellation, and sequential offload.
pub struct QwenImage21Pipeline {
    config: QwenImagePipelineConfig,
    vae_config: QwenImage21VaeConfig,
    scheduler_config: FlowMatchSchedulerConfig,
    transformer_config: Option<QwenImage21TransformerConfig>,
    tokenizer: Tokenizer,
    drop_prefix: usize,
    text_encoder: Option<Qwen3VlEncoder>,
    vae: Option<AutoencoderKLQwenImage21>,
    transformer: Option<QwenImage21Transformer>,
    transformer_identity: Option<TransformerFileIdentity>,
    wired: Option<std::sync::Arc<crate::stream::WiredResidency>>,
}

impl QwenImage21Pipeline {
    /// Load and validate a `QwenImage21Pipeline`.
    ///
    /// Even when `config.offload == true`, validates all checkpoint paths, verifies GGUF /
    /// SafeTensors model-family compatibility (`Qwen3-VL` text encoder + `AutoencoderKLQwenImage21`
    /// RGBA VAE), loads the tokenizer and JSON configs, and computes `drop_prefix`.
    pub fn load(config: QwenImagePipelineConfig) -> Result<Self> {
        ensure_file_exists(&config.transformer_path, "Transformer GGUF")?;
        ensure_file_exists(&config.text_encoder_path, "Text encoder GGUF")?;
        ensure_file_exists(&config.vae_path, "VAE safetensors")?;
        ensure_dir_exists(&config.tokenizer_dir, "Tokenizer")?;
        if let Some(ref mmproj) = config.mmproj_path {
            ensure_file_exists(mmproj, "Vision projector (mmproj) GGUF")?;
        }
        if config.lora_path.is_some() {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21Pipeline: LoRA adapters (lora_path) are not supported for Qwen-Image 2.1 yet",
            ));
        }
        if config.lightning {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImage21Pipeline: lightning scheduler mode is not supported for Qwen-Image 2.1",
            ));
        }

        // Validate component checkpoint families immediately before loading weights.
        if !is_qwen3_vl_gguf(&config.text_encoder_path)? {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Pipeline: text_encoder_path must be a Qwen3-VL GGUF (general.architecture == \"qwen3vl\") for a Qwen-Image 2.1 transformer: {}",
                    config.text_encoder_path.display()
                ),
            ));
        }
        if !is_qwen_image_21_vae_safetensors(&config.vae_path)? {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Pipeline: vae_path must be a Qwen-Image 2.1 RGBA VAE safetensors (z_dim=64, out_channels=4) for a Qwen-Image 2.1 transformer: {}",
                    config.vae_path.display()
                ),
            ));
        }
        if let Some(ref mmproj) = config.mmproj_path {
            validate_qwen3_vl_mmproj_gguf(mmproj).map_err(|err| {
                let detail = err.reason.strip_prefix("qwen3_vl: ").unwrap_or(&err.reason);
                Error::new(err.status, format!("QwenImage21Pipeline: {detail}"))
            })?;
        }

        let tokenizer = load_hf_tokenizer_from_dir(&config.tokenizer_dir)?;
        let drop_prefix = compute_drop_prefix_21(&tokenizer)?;

        let transformer_parent = config
            .transformer_path
            .parent()
            .unwrap_or_else(|| Path::new("."));
        let vae_parent = config.vae_path.parent().unwrap_or_else(|| Path::new("."));
        let vae_grandparent = vae_parent.parent();
        let tokenizer_parent = config.tokenizer_dir.parent();

        let mut transformer_candidates = Vec::new();
        push_unique_candidate(
            &mut transformer_candidates,
            transformer_parent.join("transformer").join("config.json"),
        );
        push_unique_candidate(
            &mut transformer_candidates,
            transformer_parent.join("config.json"),
        );
        if let Some(p) = vae_grandparent {
            push_unique_candidate(
                &mut transformer_candidates,
                p.join("transformer").join("config.json"),
            );
        }
        if let Some(p) = tokenizer_parent {
            push_unique_candidate(
                &mut transformer_candidates,
                p.join("transformer").join("config.json"),
            );
        }
        let transformer_config = resolve_optional_config_checked(
            config.transformer_config_path.as_deref(),
            &transformer_candidates,
            "QwenImage21Transformer2DModel",
            |p| QwenImage21TransformerConfig::from_json_file(p),
            "Transformer 2.1 config",
        )?;

        let mut vae_candidates = Vec::new();
        push_unique_candidate(&mut vae_candidates, vae_parent.join("config.json"));
        if let Some(p) = tokenizer_parent {
            push_unique_candidate(&mut vae_candidates, p.join("vae").join("config.json"));
        }
        let vae_config = resolve_optional_config_checked(
            config.vae_config_path.as_deref(),
            &vae_candidates,
            "AutoencoderKLQwenImage21",
            |p| QwenImage21VaeConfig::from_json_file(p),
            "VAE 2.1 config",
        )?
        .unwrap_or_default();

        let mut scheduler_candidates = Vec::new();
        push_unique_candidate(
            &mut scheduler_candidates,
            transformer_parent
                .join("scheduler")
                .join("scheduler_config.json"),
        );
        push_unique_candidate(
            &mut scheduler_candidates,
            transformer_parent.join("scheduler_config.json"),
        );
        if let Some(p) = vae_grandparent {
            push_unique_candidate(
                &mut scheduler_candidates,
                p.join("scheduler").join("scheduler_config.json"),
            );
        }
        if let Some(p) = tokenizer_parent {
            push_unique_candidate(
                &mut scheduler_candidates,
                p.join("scheduler").join("scheduler_config.json"),
            );
        }
        let scheduler_config = resolve_optional_config(
            config.scheduler_config_path.as_deref(),
            &scheduler_candidates,
            |p| FlowMatchSchedulerConfig::from_json_file(p),
            "Scheduler config",
        )?
        .unwrap_or_default();

        if crate::accelerator::cuda_ops_available() {
            // SAFETY: idempotent CUDA default-mempool configuration keeping `ReleaseThreshold = UINT64_MAX`
            // so Windows WDDM keeps freed pool blocks warm across load -> encode -> denoise -> decode.
            unsafe {
                sys::mlx_cuda_configure_mempool_for_inference();
            }
        }

        let (wired, text_encoder, vae, transformer, transformer_identity) = if config.offload {
            info!(
                "Initialized QwenImage21Pipeline in sequential offload mode (mmproj={}, drop_prefix={})",
                config.mmproj_path.is_some(),
                drop_prefix
            );
            (None, None, None, None, None)
        } else {
            info!(
                "Loading QwenImage21Pipeline resident models (mmproj={}, drop_prefix={})",
                config.mmproj_path.is_some(),
                drop_prefix
            );
            let encoder = Qwen3VlEncoder::from_gguf(
                &config.text_encoder_path,
                config.mmproj_path.as_deref(),
            )?;
            let vae =
                AutoencoderKLQwenImage21::from_safetensors(&config.vae_path, vae_config.clone())?;
            let id_before = TransformerFileIdentity::from_path(&config.transformer_path);
            let transformer = QwenImage21Transformer::from_gguf(
                &config.transformer_path,
                transformer_config.clone(),
            )?;
            let id_after = TransformerFileIdentity::from_path(&config.transformer_path);
            let transformer_identity = if id_before.is_some() && id_before == id_after {
                id_before
            } else {
                None
            };
            // Acquire the resident Metal wired lease AFTER loading VLM/VAE/DiT weights so all
            // live weights batch into a single `ResidencySets::resize()` commit.
            let wired = Some(crate::stream::WiredResidency::new(
                crate::stream::WiredResidency::working_set_minus_pools,
            ));
            (
                wired,
                Some(encoder),
                Some(vae),
                Some(transformer),
                transformer_identity,
            )
        };

        Ok(Self {
            config,
            vae_config,
            scheduler_config,
            transformer_config,
            tokenizer,
            drop_prefix,
            text_encoder,
            vae,
            transformer,
            transformer_identity,
            wired,
        })
    }

    /// Borrow the pipeline configuration.
    pub fn config(&self) -> &QwenImagePipelineConfig {
        &self.config
    }

    /// Number of leading system-turn tokens dropped from Qwen3-VL hidden states.
    pub fn drop_prefix(&self) -> usize {
        self.drop_prefix
    }

    fn build_scheduler(
        &self,
        steps: u32,
        target_seq_len: usize,
    ) -> FlowMatchEulerDiscreteScheduler {
        let mut scheduler = FlowMatchEulerDiscreteScheduler::new(self.scheduler_config.clone());
        scheduler.set_timesteps(steps as usize, target_seq_len);
        scheduler
    }

    fn sample_initial_latents(&self, height: u32, width: u32, seed: u64) -> Result<MxArray> {
        let h_lat = (height / 16) as i64;
        let w_lat = (width / 16) as i64;
        let target_tokens = h_lat * w_lat;
        let z_dim = i64::from(self.vae_config.z_dim);
        MxArray::random_normal_seeded(
            &[1, target_tokens, z_dim],
            0.0,
            1.0,
            Some(DType::Float32),
            seed,
        )
    }

    /// Lazily load `AutoencoderKLQwenImage21` on first use and keep it resident even in offload
    /// mode to avoid repeated reloads across encode, preview, and decode stages.
    fn ensure_vae(&mut self) -> Result<&AutoencoderKLQwenImage21> {
        if self.vae.is_none() {
            let vae = AutoencoderKLQwenImage21::from_safetensors(
                &self.config.vae_path,
                self.vae_config.clone(),
            )?;
            self.vae = Some(vae);
        }
        self.vae
            .as_ref()
            .ok_or_else(|| Error::from_reason("QwenImage21Pipeline: VAE is not loaded"))
    }

    fn drop_cached_transformer(&mut self) {
        if self.transformer.take().is_some() {
            self.transformer_identity = None;
            synchronize_and_clear_cache();
        }
    }

    /// Drop any Tier-2 offload cached transformer whose backing file on disk changed since load.
    fn invalidate_stale_offload_transformer(&mut self) {
        if !self.config.offload || self.transformer.is_none() {
            return;
        }
        let current = TransformerFileIdentity::from_path(&self.config.transformer_path);
        if current.is_none() || self.transformer_identity != current {
            self.drop_cached_transformer();
        }
    }

    /// Lazily load `QwenImage21Transformer` into `self.transformer` (used by Tier-2 offload on
    /// 24 GB+ Macs to avoid reloading the 7.64 GB DiT + SplashTiled64 repack on every request).
    /// Invalidates and reloads if the checkpoint file identity on disk changed since load.
    fn ensure_transformer(&mut self) -> Result<()> {
        self.invalidate_stale_offload_transformer();
        if self.transformer.is_none() {
            let id_before = TransformerFileIdentity::from_path(&self.config.transformer_path);
            let transformer = QwenImage21Transformer::from_gguf(
                &self.config.transformer_path,
                self.transformer_config.clone(),
            )?;
            let id_after = TransformerFileIdentity::from_path(&self.config.transformer_path);
            self.transformer = Some(transformer);
            self.transformer_identity = if id_before.is_some() && id_before == id_after {
                id_before
            } else {
                None
            };
        }
        Ok(())
    }

    fn can_keep_dit_resident_in_offload(&self, include_mmproj: bool) -> bool {
        let physical_memory_bytes = crate::utils::host::physical_memory();
        let working_set_bytes = crate::engine::memory_plan::effective_working_set();
        let memory_limit_bytes = crate::array::memory::memory_limit_bytes();
        let active_bytes = crate::array::memory::active_memory_bytes();
        let dit_bytes = std::fs::metadata(&self.config.transformer_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let lm_bytes = std::fs::metadata(&self.config.text_encoder_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let mmproj_bytes = if include_mmproj {
            let Some(mmproj_path) = self.config.mmproj_path.as_deref() else {
                return false;
            };
            let Ok(meta) = std::fs::metadata(mmproj_path) else {
                return false;
            };
            if meta.len() == 0 {
                return false;
            }
            meta.len()
        } else {
            0
        };
        let vae_bytes = std::fs::metadata(&self.config.vae_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let resident_pipeline_bytes = (if self.transformer.is_some() {
            dit_bytes
        } else {
            0
        })
        .saturating_add(if self.vae.is_some() { vae_bytes } else { 0 });
        should_keep_dit_resident_in_offload(OffloadResidencyInputs {
            physical_memory_bytes,
            working_set_bytes,
            memory_limit_bytes,
            active_bytes,
            resident_pipeline_bytes,
            dit_bytes,
            encoder_bytes: lm_bytes.saturating_add(mmproj_bytes),
            vae_bytes,
        })
    }

    fn preview_target(
        &self,
        run: &QwenImageRun,
        height: u32,
        width: u32,
    ) -> Option<PreviewTarget21<'_>> {
        let vae = self.vae.as_ref().filter(|_| run.is_watched())?;
        Some(PreviewTarget21 { vae, height, width })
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

    /// Run text-to-image generation with Qwen-Image 2.1.
    pub fn generate(&mut self, params: QwenImageGenerateParams) -> Result<QwenImageOutput> {
        self.generate_with(params, &mut QwenImageRun::default())
    }

    /// [`Self::generate`] that reports each step to `run` and stops when `run` is cancelled.
    pub fn generate_with(
        &mut self,
        params: QwenImageGenerateParams,
        run: &mut QwenImageRun,
    ) -> Result<QwenImageOutput> {
        validate_generate_params_21(&params)?;
        run.check()?;

        let _wired_guard = self.acquire_wired_guard();
        let _cuda_graphs_guard = acquire_qwen_image_cuda_graphs_guard();
        if crate::accelerator::cuda_ops_available() {
            // SAFETY: idempotent CUDA default-mempool configuration (safe no-op off CUDA).
            unsafe {
                sys::mlx_cuda_configure_mempool_for_inference();
            }
        }

        let seed = params
            .seed
            .unwrap_or_else(|| rand::rng().random::<u64>() & JS_SAFE_SEED_MASK);
        let do_true_cfg = params.true_cfg_scale > 1.0 && params.negative_prompt.is_some();
        let neg_prompt = if do_true_cfg {
            params.negative_prompt.as_deref()
        } else {
            None
        };

        // 3-tier offload policy:
        // - Tier 1 (`offload == false`): VLM + DiT + VAE all resident.
        // - Tier 2 (`offload == true`, physical RAM >= 24 GiB, and other_active+DiT+VLM+VAE+headroom
        //   fits inside the GPU working set): offload Qwen3-VL after Stage 1, keep DiT + VAE resident.
        // - Tier 3 (`offload == true`, 16 GiB Macs or oversized weights): strict sequential offload.
        self.invalidate_stale_offload_transformer();
        let keep_dit_in_offload =
            self.config.offload && self.can_keep_dit_resident_in_offload(false);
        if self.config.offload && !keep_dit_in_offload {
            self.drop_cached_transformer();
        }

        // Stage 1: Qwen3-VL text encoding (`apply_final_norm = false`)
        let encode_start = Instant::now();
        let ((prompt_embeds, pos_vlm_mask), neg_encoded) = if self.config.offload {
            let encoder = Qwen3VlEncoder::from_gguf(&self.config.text_encoder_path, None)?;
            let encoded = encode_t2i_prompts_21(
                &encoder,
                &self.tokenizer,
                self.drop_prefix,
                &params.prompt,
                neg_prompt,
            )?;
            drop(encoder);
            synchronize_and_clear_cache();
            encoded
        } else {
            let encoder = self.text_encoder.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImage21Pipeline: text encoder is not loaded")
            })?;
            encode_t2i_prompts_21(
                encoder,
                &self.tokenizer,
                self.drop_prefix,
                &params.prompt,
                neg_prompt,
            )?
        };
        let encode_ms = encode_start.elapsed().as_secs_f64() * 1000.0;

        run.check()?;
        if run.is_watched() && params.steps > 1 {
            self.ensure_vae()?;
        }

        // Stage 2: Single-stream DiT denoising with prefix KV caching
        let denoise_start = Instant::now();
        let target_h_lat = (params.height / 16) as usize;
        let target_w_lat = (params.width / 16) as usize;
        let target_seq_len = target_h_lat * target_w_lat;
        let img_shapes = [(target_h_lat, target_w_lat)];

        let init_latents = self.sample_initial_latents(params.height, params.width, seed)?;
        let scheduler = self.build_scheduler(params.steps, target_seq_len);
        let neg_ref = neg_encoded
            .as_ref()
            .map(|(emb, mask)| (emb, mask.as_slice()));

        if keep_dit_in_offload {
            self.ensure_transformer()?;
        }
        let preview = self.preview_target(run, params.height, params.width);

        let latents = if self.config.offload && !keep_dit_in_offload {
            let transformer = QwenImage21Transformer::from_gguf(
                &self.config.transformer_path,
                self.transformer_config.clone(),
            )?;
            let out = denoise_latents_21(
                &transformer,
                init_latents,
                None,
                &prompt_embeds,
                &pos_vlm_mask,
                neg_ref,
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            )?;
            drop(transformer);
            drop(prompt_embeds);
            drop(neg_encoded);
            synchronize_and_clear_cache();
            out
        } else {
            let transformer = self.transformer.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImage21Pipeline: transformer is not loaded")
            })?;
            let res = denoise_latents_21(
                transformer,
                init_latents,
                None,
                &prompt_embeds,
                &pos_vlm_mask,
                neg_ref,
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            );
            drop(prompt_embeds);
            drop(neg_encoded);
            if self.config.offload {
                synchronize_and_clear_cache();
                if !self.can_keep_dit_resident_in_offload(false) {
                    self.drop_cached_transformer();
                }
            }
            res?
        };
        let denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;

        // Stage 3: RGBA VAE decode + adaptive RGBA8/RGB8 PNG & thumbnail encode
        run.check()?;
        let decode_start = Instant::now();
        let vae = self.ensure_vae()?;
        let (png, thumbnail) = decode_latents_21(vae, &latents, params.height, params.width)?;
        drop(latents);
        if self.config.offload {
            synchronize_and_clear_cache();
        } else if !crate::accelerator::metal_ops_available()
            && !crate::accelerator::cuda_ops_available()
        {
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

    /// Run multi-image editing with Qwen-Image 2.1.
    pub fn edit(&mut self, params: QwenImageEditParams) -> Result<QwenImageOutput> {
        self.edit_with(params, &mut QwenImageRun::default())
    }

    /// [`Self::edit`] that reports each step to `run` and stops when `run` is cancelled.
    pub fn edit_with(
        &mut self,
        params: QwenImageEditParams,
        run: &mut QwenImageRun,
    ) -> Result<QwenImageOutput> {
        validate_edit_params_21(&params)?;
        run.check()?;

        let mmproj_path = self.config.mmproj_path.clone().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "QwenImage21Pipeline::edit requires mmproj_path (Qwen3-VL vision projector GGUF)",
            )
        })?;

        let encode_start = Instant::now();
        let target_tokens_est = match (params.width, params.height) {
            (Some(w), Some(h)) => (w / 16) as usize * (h / 16) as usize,
            _ => 4_400,
        };

        // Fast header-only preflight over all reference images BEFORE decoding any pixels:
        // enforces format/size, per-image axis/aspect limits, and cumulative 128 MP budget,
        // and computes `max_preflight_pixels` to bound concurrent decode live bytes.
        let max_preflight_pixels =
            preflight_edit_image_headers(&params.images, "QwenImage21Pipeline::edit")?;

        // Decode, EXIF-orient, and resize reference images (multiples of 32), preserving alpha
        // when present and keeping opaque images as RGB8. Multi-image requests parallelize across
        // up to 4 workers (capped by `MAX_CONCURRENT_DECODE_PIXELS / max_preflight_pixels`) while
        // preserving deterministic index-order errors and post-decode pixel-budget re-verification.
        let decode_one =
            |idx: usize, bytes: &[u8]| -> Result<(u32, u32, u64, (usize, usize), DynamicImage)> {
                let img = validate_and_decode_image_bytes_upright(bytes).map_err(|e| {
                    Error::new(
                        Status::InvalidArg,
                        format!(
                            "{} (QwenImage21Pipeline::edit: input image {idx})",
                            e.reason
                        ),
                    )
                })?;
                let (w, h) = img.dimensions();
                // Re-verify actual decoded dimensions in case an image header lied.
                let img_pixels =
                    validate_source_image_dimensions(w, h, idx, "QwenImage21Pipeline::edit")?;
                let ratio = (w as f64) / (h as f64);

                let (input_w, input_h) = match params.ref_image_area {
                    Some(area) => calculate_dimensions(f64::from(area), ratio),
                    None => default_reference_size(ratio, params.images.len(), target_tokens_est),
                };
                let shape = ((input_h / 16) as usize, (input_w / 16) as usize);
                let resized = resize_preserving_opacity(img, input_w, input_h);
                Ok((w, h, img_pixels, shape, resized))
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

        let mut cond_images = Vec::with_capacity(decoded_refs.len());
        let mut cond_img_shapes = Vec::with_capacity(decoded_refs.len());
        let mut total_decoded_pixels: u64 = 0;
        let mut last_dims: Option<(u32, u32)> = None;

        for (w, h, img_pixels, shape, resized) in decoded_refs {
            total_decoded_pixels = total_decoded_pixels
                .checked_add(img_pixels)
                .filter(|&sum| sum <= super::pipeline::MAX_TOTAL_DECODED_PIXELS)
                .ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImage21Pipeline::edit: cumulative decoded pixels exceed max {} px",
                            super::pipeline::MAX_TOTAL_DECODED_PIXELS
                        ),
                    )
                })?;
            last_dims = Some((w, h));
            cond_img_shapes.push(shape);
            cond_images.push(resized);
        }

        // Derive omitted target width/height from the last reference image (multiples of 32).
        let (last_w, last_h) =
            last_dims.ok_or_else(|| Error::from_reason("Decoded image list unexpectedly empty"))?;
        let (calc_w, calc_h) =
            calculate_dimensions(VAE_IMAGE_AREA, (last_w as f64) / (last_h as f64));
        let width = params.width.unwrap_or(calc_w);
        let height = params.height.unwrap_or(calc_h);
        validate_output_dimensions_21(width, height)?;

        let target_h_lat = (height / 16) as usize;
        let target_w_lat = (width / 16) as usize;
        let target_seq_len = target_h_lat.checked_mul(target_w_lat).ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "QwenImage21Pipeline::edit: target image token count overflow",
            )
        })?;

        let total_img_tokens = cond_img_shapes
            .iter()
            .try_fold(target_seq_len, |acc, &(ref_h_lat, ref_w_lat)| {
                ref_h_lat
                    .checked_mul(ref_w_lat)
                    .and_then(|n| acc.checked_add(n))
            })
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    "QwenImage21Pipeline::edit: total denoiser image token count overflow",
                )
            })?;
        if total_img_tokens > MAX_DENOISER_IMAGE_TOKENS {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImage21Pipeline::edit: total denoiser image tokens ({total_img_tokens}) exceeds max {MAX_DENOISER_IMAGE_TOKENS}"
                ),
            ));
        }

        // Qwen-Image 2.1 layout places CONDITION images first and TARGET image LAST.
        let mut img_shapes = Vec::with_capacity(cond_img_shapes.len() + 1);
        img_shapes.extend(cond_img_shapes);
        img_shapes.push((target_h_lat, target_w_lat));

        let _wired_guard = self.acquire_wired_guard();
        let _cuda_graphs_guard = acquire_qwen_image_cuda_graphs_guard();
        if crate::accelerator::cuda_ops_available() {
            // SAFETY: idempotent CUDA default-mempool configuration (safe no-op off CUDA).
            unsafe {
                sys::mlx_cuda_configure_mempool_for_inference();
            }
        }

        let seed = params
            .seed
            .unwrap_or_else(|| rand::rng().random::<u64>() & JS_SAFE_SEED_MASK);
        let do_true_cfg = params.true_cfg_scale > 1.0 && params.negative_prompt.is_some();
        let neg_prompt = if do_true_cfg {
            params.negative_prompt.as_deref()
        } else {
            None
        };

        // Verify resident text encoder & vision tower before launching async VAE work.
        if !self.config.offload {
            let encoder = self.text_encoder.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImage21Pipeline: text encoder is not loaded")
            })?;
            if !encoder.has_vision() {
                return Err(Error::new(
                    Status::InvalidArg,
                    "QwenImage21Pipeline::edit requires a loaded vision tower (mmproj_path)",
                ));
            }
        }

        // 3-tier offload check for Edit (accounts for mmproj alongside Qwen3-VL LM).
        self.invalidate_stale_offload_transformer();
        let mut keep_dit_in_offload =
            self.config.offload && self.can_keep_dit_resident_in_offload(true);
        if self.config.offload && !keep_dit_in_offload {
            self.drop_cached_transformer();
        }

        // Stage 1a: VAE encode reference images -> packed `ref_latents`
        let vae_sync_eval = self.config.offload
            || !(crate::accelerator::supports_async_overlap()
                || crate::accelerator::cuda_ops_available());
        let ref_latents = {
            let vae = self.ensure_vae()?;
            encode_reference_vae_latents_21(vae, &cond_images, vae_sync_eval)?
        };
        if self.config.offload {
            synchronize_and_clear_cache();
            // Re-check before loading Qwen3-VL + mmproj in case VAE load or another active
            // model pushed live memory over the Tier-2 working-set budget.
            if self.transformer.is_some() && !self.can_keep_dit_resident_in_offload(true) {
                self.drop_cached_transformer();
                keep_dit_in_offload = false;
            }
        }

        // Stage 1b: Qwen3-VL multimodal encoding (flattens RGBA over white internally for ViT)
        let ((prompt_embeds, pos_vlm_mask), neg_encoded) = if self.config.offload {
            let encoder = Qwen3VlEncoder::from_gguf(
                &self.config.text_encoder_path,
                Some(mmproj_path.as_path()),
            )?;
            let encoded = encode_edit_prompts_21(
                &encoder,
                &self.tokenizer,
                self.drop_prefix,
                &cond_images,
                &params.prompt,
                neg_prompt,
                None,
            )?;
            drop(encoder);
            synchronize_and_clear_cache();
            encoded
        } else {
            let encoder = self.text_encoder.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImage21Pipeline: text encoder is not loaded")
            })?;
            let pending_ref = (!vae_sync_eval).then_some(&ref_latents);
            let encoded = encode_edit_prompts_21(
                encoder,
                &self.tokenizer,
                self.drop_prefix,
                &cond_images,
                &params.prompt,
                neg_prompt,
                pending_ref,
            );
            if encoded.is_err() && pending_ref.is_some() {
                // Drain in-flight async VAE work before returning an early VLM/validation error.
                let _ = MxArray::eval_arrays_with_context(
                    &[&ref_latents],
                    "qwen_image_21_edit_vae_error_drain",
                );
                let _ =
                    crate::array::memory::synchronize_checked("qwen_image_21_edit_vae_error_drain");
            }
            encoded?
        };
        drop(cond_images);
        let encode_ms = encode_start.elapsed().as_secs_f64() * 1000.0;

        run.check()?;

        // Stage 2: Single-stream DiT denoising with prefix KV caching over [text, cond_imgs, target]
        let denoise_start = Instant::now();
        let init_latents = self.sample_initial_latents(height, width, seed)?;
        let scheduler = self.build_scheduler(params.steps, target_seq_len);
        let neg_ref = neg_encoded
            .as_ref()
            .map(|(emb, mask)| (emb, mask.as_slice()));

        if keep_dit_in_offload {
            self.ensure_transformer()?;
        }
        let preview = self.preview_target(run, height, width);

        let latents = if self.config.offload && !keep_dit_in_offload {
            let transformer = QwenImage21Transformer::from_gguf(
                &self.config.transformer_path,
                self.transformer_config.clone(),
            )?;
            let out = denoise_latents_21(
                &transformer,
                init_latents,
                Some(&ref_latents),
                &prompt_embeds,
                &pos_vlm_mask,
                neg_ref,
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            )?;
            drop(transformer);
            drop(ref_latents);
            drop(prompt_embeds);
            drop(neg_encoded);
            synchronize_and_clear_cache();
            out
        } else {
            let transformer = self.transformer.as_ref().ok_or_else(|| {
                Error::from_reason("QwenImage21Pipeline: transformer is not loaded")
            })?;
            let res = denoise_latents_21(
                transformer,
                init_latents,
                Some(&ref_latents),
                &prompt_embeds,
                &pos_vlm_mask,
                neg_ref,
                &img_shapes,
                target_seq_len,
                &scheduler,
                params.true_cfg_scale,
                run,
                preview,
            );
            drop(ref_latents);
            drop(prompt_embeds);
            drop(neg_encoded);
            if self.config.offload {
                synchronize_and_clear_cache();
                if !self.can_keep_dit_resident_in_offload(true) {
                    self.drop_cached_transformer();
                }
            }
            res?
        };
        let denoise_ms = denoise_start.elapsed().as_secs_f64() * 1000.0;

        // Stage 3: RGBA VAE decode + adaptive RGBA8/RGB8 PNG & thumbnail encode
        run.check()?;
        let decode_start = Instant::now();
        let vae = self.ensure_vae()?;
        let (png, thumbnail) = decode_latents_21(vae, &latents, height, width)?;
        drop(latents);
        if self.config.offload {
            synchronize_and_clear_cache();
        } else if !crate::accelerator::metal_ops_available()
            && !crate::accelerator::cuda_ops_available()
        {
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

    const MIB: u64 = 1u64 << 20;
    const GIB: u64 = 1u64 << 30;

    #[test]
    fn test_estimate_prefix_kv_cache_bytes() {
        // 2 (K,V) * 32 layers * 4096 inner_dim * 2 B (BF16) = 524,288 B = 0.5 MiB / token.
        assert_eq!(
            estimate_prefix_kv_cache_bytes(1, 0, 32, 4096, 2),
            512 * 1024
        );
        // Normal T2I: 512 tokens = 256 MiB.
        assert_eq!(
            estimate_prefix_kv_cache_bytes(512, 0, 32, 4096, 2),
            256 * MIB
        );
        // Guided 4x 1024x1024 ref tokens (16,384 per pass) = 16 GiB for ref tokens alone.
        assert_eq!(
            estimate_prefix_kv_cache_bytes(16_384, 16_384, 32, 4096, 2),
            16 * GIB
        );
        // FP32 doubles the footprint.
        assert_eq!(
            estimate_prefix_kv_cache_bytes(512, 0, 32, 4096, 4),
            512 * MIB
        );
        // Saturating arithmetic cannot overflow on extreme inputs.
        assert_eq!(
            estimate_prefix_kv_cache_bytes(usize::MAX, usize::MAX, 32, 4096, 4),
            u64::MAX
        );
    }

    #[test]
    fn test_should_use_prefix_kv_cache_memory_budget_policy() {
        let active_offload_7_1_gib = (7.1 * (GIB as f64)) as u64;
        let mem_16_gib_mac = 11 * GIB;
        let mem_32_gib_mac = 24 * GIB;
        let mem_64_gib_mac = 48 * GIB;

        // Guided 4x1024x1024 edit (~16.08 GiB KV cache): must disable KV cache on both 16 GiB and 32 GiB Macs.
        let guided_4ref_kv = estimate_prefix_kv_cache_bytes(16_384 + 128, 16_384 + 32, 32, 4096, 2);
        assert!(guided_4ref_kv > 16 * GIB);
        assert!(!should_use_prefix_kv_cache(
            guided_4ref_kv,
            mem_16_gib_mac,
            active_offload_7_1_gib
        ));
        assert!(!should_use_prefix_kv_cache(
            guided_4ref_kv,
            mem_32_gib_mac,
            active_offload_7_1_gib
        ));

        // Normal T2I (512 tokens = 256 MiB): must keep KV cache enabled on a 16 GiB Mac.
        let t2i_kv = estimate_prefix_kv_cache_bytes(512, 0, 32, 4096, 2);
        assert_eq!(t2i_kv, 256 * MIB);
        assert!(should_use_prefix_kv_cache(
            t2i_kv,
            mem_16_gib_mac,
            active_offload_7_1_gib
        ));

        // Single 1024x1024 unguided edit (4096 + 128 tokens ~= 2.06 GiB):
        // enabled on 64+ GiB Mac (mem_limit = 48 GiB, active = 12 GiB -> budget 12 GiB),
        // disabled on 16 GiB Mac (mem_limit = 11 GiB, active = 7.1 GiB -> budget 1.3 GiB).
        let single_ref_kv = estimate_prefix_kv_cache_bytes(4096 + 128, 0, 32, 4096, 2);
        assert!(should_use_prefix_kv_cache(
            single_ref_kv,
            mem_64_gib_mac,
            12 * GIB
        ));
        assert!(!should_use_prefix_kv_cache(
            single_ref_kv,
            mem_16_gib_mac,
            active_offload_7_1_gib
        ));

        // Unknown device limit (0) preserves existing cached path.
        assert!(should_use_prefix_kv_cache(
            guided_4ref_kv,
            0,
            active_offload_7_1_gib
        ));

        // Active exceeding limit saturates avail to 0 -> rejects non-zero cache.
        assert!(!should_use_prefix_kv_cache(1, 10 * GIB, 12 * GIB));
        assert!(should_use_prefix_kv_cache(0, 10 * GIB, 12 * GIB));
    }

    #[test]
    fn test_should_keep_dit_resident_in_offload_3_tier_policy() {
        let gib = |x: f64| (x * (GIB as f64)) as u64;
        let dit_q4 = gib(6.6);
        let dit_q8 = gib(7.12); // ~7.64 GB
        let dit_q8_heavy = gib(7.64);
        let dit_bf16 = 14 * GIB;
        let lm_q4 = gib(4.52); // ~4.85 GB
        let lm_q6 = gib(6.3);
        let mmproj = gib(0.96); // ~1.03 GB
        let mmproj_small = gib(0.8);
        let vae = gib(0.84); // ~0.90 GB
        let vae_small = gib(0.5);

        let make = |phys: Option<u64>,
                    ws: Option<u64>,
                    limit: u64,
                    active: u64,
                    resident_pipe: u64,
                    dit: u64,
                    enc: u64,
                    vae_sz: u64| OffloadResidencyInputs {
            physical_memory_bytes: phys,
            working_set_bytes: ws,
            memory_limit_bytes: limit,
            active_bytes: active,
            resident_pipeline_bytes: resident_pipe,
            dit_bytes: dit,
            encoder_bytes: enc,
            vae_bytes: vae_sz,
        };

        // Regression: 16 GiB Mac with working_set = 10.7 GiB and MLX's actual default
        // memory_limit = min(1.5 * 10.7, 0.95 * 16) = 15.2 GiB MUST NEVER retain DiT
        // (for Q4, Q8, or even tiny synthetic weights).
        let ws_16g = gib(10.7);
        let limit_16g = gib(15.2);
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(16 * GIB),
            Some(ws_16g),
            limit_16g,
            0,
            0,
            dit_q4,
            lm_q6,
            vae_small
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(16 * GIB),
            Some(ws_16g),
            limit_16g,
            0,
            0,
            dit_q8,
            lm_q4,
            vae
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(16 * GIB),
            Some(ws_16g),
            limit_16g,
            0,
            0,
            GIB,
            GIB,
            GIB
        )));

        // Unknown physical RAM, unknown/zero working set, or zero component sizes -> false.
        assert!(!should_keep_dit_resident_in_offload(make(
            None,
            Some(16 * GIB),
            16 * GIB,
            0,
            0,
            dit_q8,
            lm_q4,
            vae
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            None,
            22 * GIB,
            0,
            0,
            dit_q8,
            lm_q4,
            vae
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(0),
            22 * GIB,
            0,
            0,
            dit_q8,
            lm_q4,
            vae
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            22 * GIB,
            0,
            0,
            0,
            lm_q4,
            vae
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            22 * GIB,
            0,
            0,
            dit_q8,
            0,
            vae
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            22 * GIB,
            0,
            0,
            dit_q8,
            lm_q4,
            0
        )));

        // 24 GiB Mac (working_set = 16 GiB, MLX default memory_limit ~= 22.8 GiB):
        // effective_budget = min(16 GiB, 22.8 GiB) = 16 GiB.
        let limit_24g = gib(22.8);
        // Q4 T2I (6.6 + 6.3 + 0.5 + 1.5 = 14.9 GiB <= 16 GiB) -> Tier-2.
        assert!(should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            0,
            0,
            dit_q4,
            lm_q6,
            vae_small
        )));
        // Q8 + Q4 LM (+ mmproj) + VAE + 1.5 GiB headroom (13.98 / 14.94 GiB <= 16 GiB) -> Tier-2.
        assert!(should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            0,
            0,
            dit_q8,
            lm_q4,
            vae
        )));
        assert!(should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            0,
            0,
            dit_q8,
            lm_q4 + mmproj,
            vae
        )));
        // Heavy Q8 + 6.3 GiB LM: T2I (15.94 GiB <= 16 GiB) fits, Edit (+0.8 GiB mmproj = 16.74 GiB)
        // safely falls back to strict sequential offload!
        assert!(should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            0,
            0,
            dit_q8_heavy,
            lm_q6,
            vae_small
        )));
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            0,
            0,
            dit_q8_heavy,
            lm_q6 + mmproj_small,
            vae_small
        )));
        // Active memory headroom: another 2 GiB model live in MLX pushes 24 GiB Q4/Q8 over budget.
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            2 * GIB,
            0,
            dit_q4,
            lm_q6,
            vae_small
        )));
        // Already-resident DiT + VAE are not double-counted against active_bytes.
        assert!(should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            dit_q8 + vae,
            dit_q8 + vae,
            dit_q8,
            lm_q4 + mmproj,
            vae
        )));
        // Already-resident DiT + VAE PLUS another 2 GiB resident model exceeds 16 GiB -> false.
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            dit_q8 + vae + 2 * GIB,
            dit_q8 + vae,
            dit_q8,
            lm_q4 + mmproj,
            vae
        )));
        // Explicit MLX memory_limit below working_set caps effective_budget.
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            12 * GIB,
            0,
            0,
            dit_q8,
            lm_q4,
            vae
        )));
        // 24 GiB Mac with oversized BF16 DiT (14 GiB): exceeds 16 GiB -> strict full offload.
        assert!(!should_keep_dit_resident_in_offload(make(
            Some(24 * GIB),
            Some(16 * GIB),
            limit_24g,
            0,
            0,
            dit_bf16,
            lm_q4,
            vae
        )));

        // 32 GiB+ Mac (working_set = 24 GiB, memory_limit ~= 30.4 GiB): Q8+mmproj and BF16+Q4+mmproj fit.
        let limit_32g = gib(30.4);
        assert!(should_keep_dit_resident_in_offload(make(
            Some(32 * GIB),
            Some(24 * GIB),
            limit_32g,
            0,
            0,
            dit_q8,
            lm_q4 + mmproj,
            vae
        )));
        assert!(should_keep_dit_resident_in_offload(make(
            Some(32 * GIB),
            Some(24 * GIB),
            limit_32g,
            0,
            0,
            dit_bf16,
            lm_q4 + mmproj,
            vae
        )));
    }

    #[test]
    fn test_image_to_vae_21_nhwc_opaque_rgb_matches_rgba() {
        let mut rgb = RgbImage::new(32, 16);
        let mut rgba = RgbaImage::new(32, 16);
        for y in 0..16u32 {
            for x in 0..32u32 {
                let r = (x * 8) as u8;
                let g = (y * 16) as u8;
                let b = ((x + y) * 5) as u8;
                rgb.put_pixel(x, y, image::Rgb([r, g, b]));
                rgba.put_pixel(x, y, image::Rgba([r, g, b, 255]));
            }
        }
        let from_rgb = image_to_vae_21_nhwc(&DynamicImage::ImageRgb8(rgb))
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let from_rgba = image_to_vae_21_nhwc(&DynamicImage::ImageRgba8(rgba))
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(from_rgb, from_rgba);
    }

    #[test]
    fn test_transformer_file_identity_detects_same_size_atomic_replacement() {
        let dir = std::env::temp_dir().join(format!(
            "mlx_node_dit21_identity_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("model.gguf");
        let replacement = dir.join("model.gguf.new");
        std::fs::write(&target, b"AAAAAAAA").unwrap();
        let id1 = TransformerFileIdentity::from_path(&target).unwrap();
        assert_eq!(id1, TransformerFileIdentity::from_path(&target).unwrap());

        // Atomic same-size replacement changes inode/ctime even when byte length is identical.
        std::fs::write(&replacement, b"BBBBBBBB").unwrap();
        std::fs::rename(&replacement, &target).unwrap();
        let id2 = TransformerFileIdentity::from_path(&target).unwrap();
        assert_ne!(id1, id2);

        std::fs::remove_file(&target).unwrap();
        assert!(TransformerFileIdentity::from_path(&target).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
