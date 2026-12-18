//! Qwen-Image diffusion model family (`Qwen-Image-2512` T2I, `Qwen-Image-Edit-2511`
//! multi-image editing, and LightX2V Lightning 4-step/8-step LoRA acceleration).
//!
//! Architecture:
//! - Pure-Rust pipeline and model components (`config`, `lora`, `rope`, `scheduler`,
//!   `transformer`, `vae`, `pipeline`).
//! - NAPI-RS `QwenImageModel` wrapper backed by a dedicated [`ModelThread`] so all MLX
//!   arrays and GPU work remain affine to a single OS thread while JS callers await
//!   async promises.

pub mod config;
pub mod lora;
pub mod pipeline;
pub mod pipeline_21;
pub mod rope;
pub mod rope_21;
pub mod run;
pub mod scheduler;
pub mod transformer;
pub mod transformer_21;
pub mod vae;
pub mod vae_21;

pub use config::{
    FlowMatchSchedulerConfig, QwenImage21TransformerConfig, QwenImageTransformerConfig,
    QwenImageVaeConfig,
};
pub use lora::{LoraCollection, LoraLinear, LoraWeights, MAX_LORA_TOTAL_BYTES};
pub use pipeline::{
    CONDITION_IMAGE_AREA, EDIT_DROP_PREFIX, EDIT_PROMPT_TEMPLATE, MAX_DENOISER_IMAGE_TOKENS,
    MAX_EDIT_IMAGES, MAX_EDIT_TOTAL_TOKENS, MAX_IMAGE_DIM, MAX_INFERENCE_STEPS,
    MAX_INPUT_IMAGE_BYTES, MAX_OUTPUT_PIXELS, MAX_PROMPT_BYTES, MAX_PROMPT_TOKENS,
    MAX_REF_IMAGE_AREA, MAX_TOTAL_DECODED_PIXELS, MAX_TOTAL_INPUT_IMAGE_BYTES, MIN_IMAGE_DIM,
    MIN_REF_IMAGE_AREA, QwenImageEditParams, QwenImageGenerateParams, QwenImageOutput,
    QwenImagePipeline, QwenImagePipelineConfig, QwenImageV1Pipeline, T2I_DROP_PREFIX,
    T2I_PROMPT_TEMPLATE, VAE_IMAGE_AREA, apply_cfg_norm_rescale, calculate_dimensions,
    image_to_vae_nhwc, vae_nhwc_to_png, validate_edit_image_buffers, validate_edit_params,
    validate_generate_params, validate_inference_steps, validate_output_dimensions,
    validate_prompt_bytes, validate_ref_image_area, validate_true_cfg_scale,
};
pub use pipeline_21::{
    ALPHA_OPAQUE_THRESHOLD, MAX_EDIT_TOTAL_TOKENS_21, MIN_IMAGE_DIM_21, QWEN_21_SYSTEM_PREFIX,
    QWEN_21_SYSTEM_PROMPT, QwenImage21Pipeline, apply_cfg_21, composite_rgba_on_white,
    compute_drop_prefix_21, encode_rgba_or_rgb_png, encode_rgba_png_and_thumbnail,
    format_edit_prompt_21, format_t2i_prompt_21, has_transparency, image_to_vae_21_nhwc,
    strip_alpha_to_rgb, vae_21_nhwc_to_png, vae_21_nhwc_to_rgba, validate_edit_params_21,
    validate_generate_params_21, validate_output_dimensions_21,
};
pub use rope::{QwenEmbedRope, QwenRopeEmbeddings, apply_qwen_rope};
pub use rope_21::{
    QWEN_IMAGE_21_ROPE_AXES_DIMS, QWEN_IMAGE_21_ROPE_THETA, QwenImage21EmbedRope,
    QwenImage21RopeEmbeddings, VLM_IMG_TOKENS_PER_SLOT, apply_qwen_image_21_rope,
    compute_position_ids, expand_vlm_image_mask,
};
pub use run::{
    CANCELLED_MESSAGE, PREVIEW_LATENT_SIDE, PREVIEW_LATENT_SIDE_21, QwenImagePreview, QwenImageRun,
    QwenImageStepEvent, THUMBNAIL_SIDE, area_weights, build_preview_21, encode_preview,
    preview_latent_dims, preview_latent_dims_21, preview_latent_dims_with_max,
};
pub use scheduler::{FlowMatchEulerDiscreteScheduler, calculate_shift};
pub use transformer::{
    QwenImageTransformer, QwenImageTransformerBlock, StepSharedContext, known_lora_target_dims,
    validate_lora_collection,
};
pub use transformer_21::{
    DiT21Proj, DiT21QkvProj, QwenImage21PrefixKvCache, QwenImage21TextProjection,
    QwenImage21Transformer, QwenImage21TransformerBlock, StepMod21,
    is_qwen_image_21_transformer_gguf, qwen_image_force_non_nax_env,
    sinusoidal_timestep_embedding_21_f32,
};
pub use vae::{AutoencoderKLQwenImage, pack_latents_nhwc, unpack_latents_nhwc};
pub use vae_21::{
    AutoencoderKLQwenImage21, QwenImage21VaeConfig, is_qwen_image_21_vae_safetensors,
    pack_latents_21_nhwc, unpack_latents_21_nhwc,
};

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;

use crate::array::synchronize_and_clear_cache;
use crate::model_thread::{ModelThread, ResponseTx, send_and_await};

/// Options for loading [`QwenImageModel`].
#[napi(object)]
#[derive(Debug, Clone)]
pub struct QwenImageLoadOptions {
    /// Path to the Qwen-Image MMDiT transformer `.gguf` file (`2512` or `Edit-2511`).
    pub transformer_path: String,
    /// Path to the `Qwen2.5-VL-7B` text encoder `.gguf` file.
    pub text_encoder_path: String,
    /// Optional path to the `Qwen2.5-VL` vision projector (`mmproj`) `.gguf` file (required for `edit()`).
    pub mmproj_path: Option<String>,
    /// Path to the `AutoencoderKLQwenImage` `.safetensors` file (Diffusers or ComfyUI layout).
    pub vae_path: String,
    /// Path to the HuggingFace tokenizer directory.
    pub tokenizer_dir: String,
    /// Optional path to a LoRA `.safetensors` file (e.g. LightX2V Lightning 4-step LoRA).
    pub lora_path: Option<String>,
    /// LoRA scaling strength (default: `1.0`).
    pub lora_strength: Option<f64>,
    /// Enable LightX2V Lightning scheduler preset (`mu = ln(3)`, `shift_terminal = None`). Default: `false`.
    pub lightning: Option<bool>,
    /// Sequential CPU/VRAM offload between encoder, transformer, and VAE stages. Default: `false`.
    pub offload: Option<bool>,
    /// Optional explicit path to `transformer/config.json` (auto-discovered if omitted).
    pub transformer_config_path: Option<String>,
    /// Optional explicit path to `vae/config.json` (auto-discovered if omitted).
    pub vae_config_path: Option<String>,
    /// Optional explicit path to `scheduler/scheduler_config.json` (auto-discovered if omitted).
    pub scheduler_config_path: Option<String>,
}

/// Options for [`QwenImageModel::generate`] (`Qwen-Image-2512` text-to-image).
#[napi(object)]
#[derive(Debug, Clone)]
pub struct QwenImageGenerateOptions {
    /// Text prompt describing the image to generate.
    pub prompt: String,
    /// Optional negative prompt for classifier-free guidance (e.g. `" "`).
    pub negative_prompt: Option<String>,
    /// Output image width in pixels (positive multiple of 16, default: `1024`).
    pub width: Option<u32>,
    /// Output image height in pixels (positive multiple of 16, default: `1024`).
    pub height: Option<u32>,
    /// Number of Euler denoising steps (default: `4` when `lightning` is enabled, else `50`).
    pub steps: Option<u32>,
    /// True CFG guidance scale (`> 1.0` enables CFG when `negativePrompt` is set; default: `1.0` for Lightning, else `4.0`).
    pub true_cfg_scale: Option<f64>,
    /// Optional non-negative RNG seed for reproducible noise sampling.
    pub seed: Option<i64>,
}

/// Options for [`QwenImageModel::edit`] (`Qwen-Image-Edit-2511` multi-image editing).
#[napi(object)]
pub struct QwenImageEditOptions {
    /// One or more reference images encoded as PNG/JPEG/WebP buffers.
    pub images: Vec<Buffer>,
    /// Text instruction describing how to edit or combine the input image(s).
    pub prompt: String,
    /// Optional negative prompt for classifier-free guidance (e.g. `" "`).
    pub negative_prompt: Option<String>,
    /// Optional output image width in pixels (defaults to aspect-preserving `1024x1024` area from last image, rounded to multiple of 16).
    pub width: Option<u32>,
    /// Optional output image height in pixels (defaults to aspect-preserving `1024x1024` area from last image, rounded to multiple of 16).
    pub height: Option<u32>,
    /// Optional target pixel area for VAE reference image encoding (defaults to `1024 * 1024` for diffusers parity; valid range `32*32..=1024*1024`).
    pub ref_image_area: Option<u32>,
    /// Number of Euler denoising steps (default: `4` when `lightning` is enabled, else `40`).
    pub steps: Option<u32>,
    /// True CFG guidance scale (`> 1.0` enables CFG when `negativePrompt` is set; default: `1.0` for Lightning, else `4.0`).
    pub true_cfg_scale: Option<f64>,
    /// Optional non-negative RNG seed for reproducible noise sampling.
    pub seed: Option<i64>,
}

/// Output returned by [`QwenImageModel::generate`] and [`QwenImageModel::edit`].
#[napi(object)]
pub struct QwenImageResult {
    /// Generated image encoded as PNG bytes.
    pub png: Buffer,
    /// JPEG of the image, at most 768 pixels on its longest side.
    pub thumbnail: Buffer,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// RNG seed used to sample the initial noise latents.
    pub seed: i64,
    /// Number of denoising steps executed.
    pub steps: u32,
    /// Prompt / condition image encoding time in milliseconds.
    pub encode_ms: f64,
    /// Diffusion transformer denoising loop time in milliseconds.
    pub denoise_ms: f64,
    /// VAE decoding and PNG encoding time in milliseconds.
    pub decode_ms: f64,
}

/// Progress of a running [`QwenImageModel::generate`] or [`QwenImageModel::edit`].
#[napi(object)]
pub struct QwenImageStep {
    /// Finished denoising steps. `0` says the prompt is encoded and the first step starts.
    pub step: u32,
    /// Denoising steps of this run.
    pub total: u32,
    /// Small JPEG of the picture so far, in the shape of the result. Absent for step `0`.
    pub preview: Option<Buffer>,
    /// Width of `preview` in pixels.
    pub preview_width: Option<u32>,
    /// Height of `preview` in pixels.
    pub preview_height: Option<u32>,
}

impl From<QwenImageStepEvent> for QwenImageStep {
    fn from(event: QwenImageStepEvent) -> Self {
        let size = event.preview.as_ref().map(|p| (p.width, p.height));
        Self {
            step: event.step,
            total: event.total,
            preview: event.preview.map(|p| Buffer::from(p.jpeg)),
            preview_width: size.map(|(width, _)| width),
            preview_height: size.map(|(_, height)| height),
        }
    }
}

type StepCallback = ThreadsafeFunction<QwenImageStep, (), QwenImageStep, Status, false>;

/// Cooperative cancellation token for a queued or running `generate()` / `edit()`.
/// The run stops before its next denoising step and rejects with `"Image generation cancelled"`.
#[napi]
pub struct QwenImageCancellation {
    flag: Arc<AtomicBool>,
}

#[napi]
impl QwenImageCancellation {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    #[napi]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }
}

impl Default for QwenImageCancellation {
    fn default() -> Self {
        Self::new()
    }
}

fn build_run(
    on_step: Option<StepCallback>,
    cancellation: Option<&QwenImageCancellation>,
) -> QwenImageRun {
    QwenImageRun::new(
        cancellation
            .map(|token| Arc::clone(&token.flag))
            .unwrap_or_default(),
        on_step.map(|callback| {
            Box::new(move |event: QwenImageStepEvent| {
                callback.call(event.into(), ThreadsafeFunctionCallMode::NonBlocking);
            }) as Box<dyn FnMut(QwenImageStepEvent) + Send>
        }),
    )
}

impl From<QwenImageOutput> for QwenImageResult {
    fn from(out: QwenImageOutput) -> Self {
        Self {
            png: Buffer::from(out.png),
            thumbnail: Buffer::from(out.thumbnail),
            width: out.width,
            height: out.height,
            seed: out.seed as i64,
            steps: out.steps,
            encode_ms: out.encode_ms,
            denoise_ms: out.denoise_ms,
            decode_ms: out.decode_ms,
        }
    }
}

fn parse_optional_seed(seed: Option<i64>) -> Result<Option<u64>> {
    match seed {
        None => Ok(None),
        Some(s) if s < 0 => Err(Error::new(
            Status::InvalidArg,
            format!("QwenImageModel: seed must be non-negative, got {s}"),
        )),
        Some(s) => Ok(Some(s as u64)),
    }
}

struct QwenImageThreadState {
    pipeline: Option<QwenImagePipeline>,
}

struct QwenImageInitMeta {
    is_v21: bool,
    is_edit_model: bool,
    has_lora: bool,
    lightning: bool,
}

enum QwenImageCmd {
    Generate {
        params: QwenImageGenerateParams,
        run: QwenImageRun,
        reply: ResponseTx<QwenImageOutput>,
    },
    Edit {
        params: QwenImageEditParams,
        run: QwenImageRun,
        reply: ResponseTx<QwenImageOutput>,
    },
    Dispose {
        reply: ResponseTx<()>,
    },
}

fn handle_cmd(state: &mut QwenImageThreadState, cmd: QwenImageCmd) {
    match cmd {
        QwenImageCmd::Generate {
            params,
            mut run,
            reply,
        } => {
            let res = match state.pipeline.as_mut() {
                Some(pipeline) => pipeline.generate_with(params, &mut run),
                None => Err(Error::from_reason("Qwen-Image model is disposed")),
            };
            let _ = reply.send(res);
        }
        QwenImageCmd::Edit {
            params,
            mut run,
            reply,
        } => {
            let res = match state.pipeline.as_mut() {
                Some(pipeline) => pipeline.edit_with(params, &mut run),
                None => Err(Error::from_reason("Qwen-Image model is disposed")),
            };
            let _ = reply.send(res);
        }
        QwenImageCmd::Dispose { reply } => {
            state.pipeline = None;
            synchronize_and_clear_cache();
            let _ = reply.send(Ok(()));
        }
    }
}

/// Maximum number of concurrent/queued `generate()` / `edit()` requests permitted per model.
pub const MAX_PENDING_JOBS: usize = 4;

struct InFlightPermit {
    counter: Arc<AtomicUsize>,
}

impl InFlightPermit {
    fn try_acquire(counter: &Arc<AtomicUsize>) -> Result<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= MAX_PENDING_JOBS {
                return Err(Error::new(
                    Status::GenericFailure,
                    format!(
                        "ResourceExhausted: QwenImageModel already has {MAX_PENDING_JOBS} pending jobs in flight"
                    ),
                ));
            }
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(Self {
                        counter: Arc::clone(counter),
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for InFlightPermit {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// NAPI wrapper for `Qwen-Image-2512` (text-to-image) and `Qwen-Image-Edit-2511`
/// (multi-image editing), backed by a dedicated MLX model thread.
#[napi]
pub struct QwenImageModel {
    thread: Arc<ModelThread<QwenImageCmd>>,
    shutdown: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    is_v21: bool,
    is_edit_model: bool,
    has_lora: bool,
    lightning: bool,
}

#[napi]
impl QwenImageModel {
    /// Load a Qwen-Image pipeline (`Qwen-Image-2512` or `Qwen-Image-Edit-2511`) on a
    /// dedicated MLX worker thread.
    #[napi(factory)]
    pub async fn load(options: QwenImageLoadOptions) -> Result<Self> {
        let lora_strength = options.lora_strength.unwrap_or(1.0);
        if !lora_strength.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                format!("QwenImageModel::load: loraStrength must be finite, got {lora_strength}"),
            ));
        }
        if options.lora_path.is_some() && lora_strength <= 0.0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageModel::load: loraStrength must be finite and > 0 when loraPath is set, got {lora_strength}"
                ),
            ));
        }
        let config = QwenImagePipelineConfig {
            transformer_path: PathBuf::from(options.transformer_path),
            text_encoder_path: PathBuf::from(options.text_encoder_path),
            mmproj_path: options.mmproj_path.map(PathBuf::from),
            vae_path: PathBuf::from(options.vae_path),
            tokenizer_dir: PathBuf::from(options.tokenizer_dir),
            lora_path: options.lora_path.map(PathBuf::from),
            lora_strength: lora_strength as f32,
            lightning: options.lightning.unwrap_or(false),
            offload: options.offload.unwrap_or(false),
            transformer_config_path: options.transformer_config_path.map(PathBuf::from),
            vae_config_path: options.vae_config_path.map(PathBuf::from),
            scheduler_config_path: options.scheduler_config_path.map(PathBuf::from),
        };

        let (thread, init_rx) = ModelThread::spawn_with_init(
            move || {
                let pipeline = QwenImagePipeline::load(config)?;
                let meta = QwenImageInitMeta {
                    is_v21: pipeline.is_v21(),
                    is_edit_model: pipeline.is_edit_model(),
                    has_lora: pipeline.has_lora(),
                    lightning: pipeline.is_lightning(),
                };
                Ok((
                    QwenImageThreadState {
                        pipeline: Some(pipeline),
                    },
                    meta,
                ))
            },
            handle_cmd,
        );

        let meta = init_rx
            .await
            .map_err(|_| Error::from_reason("Qwen-Image model thread exited during load"))??;

        Ok(Self {
            thread: Arc::new(thread),
            shutdown: Arc::new(AtomicBool::new(false)),
            in_flight: Arc::new(AtomicUsize::new(0)),
            is_v21: meta.is_v21,
            is_edit_model: meta.is_edit_model,
            has_lora: meta.has_lora,
            lightning: meta.lightning,
        })
    }

    /// Generate an image from a text prompt (`Qwen-Image-2512`). `onStep` reports each
    /// denoising step with a small preview; `cancellation` stops the run before its next step.
    #[napi]
    pub async fn generate(
        &self,
        options: QwenImageGenerateOptions,
        #[napi(ts_arg_type = "((step: QwenImageStep) => void) | undefined | null")] on_step: Option<
            StepCallback,
        >,
        cancellation: Option<&QwenImageCancellation>,
    ) -> Result<QwenImageResult> {
        let run = build_run(on_step, cancellation);
        if self.shutdown.load(Ordering::Acquire) {
            return Err(Error::from_reason("Qwen-Image model is disposed"));
        }

        let (default_steps, default_cfg) = if self.is_v21 {
            (40, 1.0)
        } else if self.lightning {
            (4, 1.0)
        } else {
            (50, 4.0)
        };
        let seed = parse_optional_seed(options.seed)?;

        let params = QwenImageGenerateParams {
            prompt: options.prompt,
            negative_prompt: options.negative_prompt,
            width: options.width.unwrap_or(1024),
            height: options.height.unwrap_or(1024),
            steps: options.steps.unwrap_or(default_steps),
            true_cfg_scale: options.true_cfg_scale.unwrap_or(default_cfg) as f32,
            seed,
        };
        if self.is_v21 {
            validate_generate_params_21(&params)?;
        } else {
            validate_generate_params(&params)?;
        }

        let _permit = InFlightPermit::try_acquire(&self.in_flight)?;

        let output = send_and_await(&self.thread, |reply| QwenImageCmd::Generate {
            params,
            run,
            reply,
        })
        .await?;
        Ok(output.into())
    }

    /// Edit or combine one or more input images with a text instruction (`Qwen-Image-Edit-2511`).
    /// `onStep` and `cancellation` work as in [`Self::generate`].
    #[napi]
    pub fn edit<'env>(
        &self,
        env: &'env Env,
        options: QwenImageEditOptions,
        #[napi(ts_arg_type = "((step: QwenImageStep) => void) | undefined | null")] on_step: Option<
            StepCallback,
        >,
        cancellation: Option<&QwenImageCancellation>,
    ) -> Result<PromiseRaw<'env, QwenImageResult>> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(Error::from_reason("Qwen-Image model is disposed"));
        }

        let (default_steps, default_cfg) = if self.is_v21 {
            (40, 1.0)
        } else if self.lightning {
            (4, 1.0)
        } else {
            (40, 4.0)
        };
        let seed = parse_optional_seed(options.seed)?;

        // Validate prompts, ref_image_area, input image count, and byte limits synchronously on the
        // JS thread before copying Buffers or spawning background work.
        validate_prompt_bytes(&options.prompt, options.negative_prompt.as_deref())?;
        if let Some(area) = options.ref_image_area {
            validate_ref_image_area(area)?;
        }
        if options.images.is_empty() {
            return Err(Error::new(
                Status::InvalidArg,
                "QwenImageModel::edit requires at least one input image",
            ));
        }
        if options.images.len() > MAX_EDIT_IMAGES {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "QwenImageModel::edit accepts at most {MAX_EDIT_IMAGES} input images, got {}",
                    options.images.len()
                ),
            ));
        }
        let mut total_bytes: usize = 0;
        for (idx, buf) in options.images.iter().enumerate() {
            if buf.is_empty() {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("QwenImageModel::edit: input image {idx} is empty"),
                ));
            }
            if buf.len() > MAX_INPUT_IMAGE_BYTES {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "QwenImageModel::edit: input image {idx} size {} bytes exceeds max {MAX_INPUT_IMAGE_BYTES} bytes",
                        buf.len()
                    ),
                ));
            }
            total_bytes = total_bytes
                .checked_add(buf.len())
                .filter(|&sum| sum <= MAX_TOTAL_INPUT_IMAGE_BYTES)
                .ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        format!(
                            "QwenImageModel::edit: total input image bytes exceed max {MAX_TOTAL_INPUT_IMAGE_BYTES} bytes"
                        ),
                    )
                })?;
        }

        let permit = InFlightPermit::try_acquire(&self.in_flight)?;

        // Copy JS Buffer contents synchronously on the JS thread before returning the promise
        // so subsequent JS mutations to the caller's Buffers cannot race native decoding.
        let images: Vec<Vec<u8>> = options.images.into_iter().map(|b| b.to_vec()).collect();

        let params = QwenImageEditParams {
            images,
            prompt: options.prompt,
            negative_prompt: options.negative_prompt,
            width: options.width,
            height: options.height,
            ref_image_area: options.ref_image_area,
            steps: options.steps.unwrap_or(default_steps),
            true_cfg_scale: options.true_cfg_scale.unwrap_or(default_cfg) as f32,
            seed,
        };

        let run = build_run(on_step, cancellation);
        let thread = Arc::clone(&self.thread);
        env.spawn_future(async move {
            let _permit = permit;
            let output =
                send_and_await(&thread, |reply| QwenImageCmd::Edit { params, run, reply }).await?;
            Ok(output.into())
        })
    }

    /// Whether the loaded pipeline is Qwen-Image 2.1 (single-stream DiT + Qwen3-VL + RGBA VAE).
    #[napi(getter)]
    pub fn is_v21(&self) -> bool {
        self.is_v21
    }

    /// Whether the loaded checkpoint supports image editing (`true` for Qwen-Image 2.1 and Edit-2511).
    #[napi(getter)]
    pub fn is_edit_model(&self) -> bool {
        self.is_edit_model
    }

    /// Whether a LoRA adapter is configured on this model.
    #[napi(getter)]
    pub fn has_lora(&self) -> bool {
        self.has_lora
    }

    /// Lock-free check for whether the dedicated MLX worker thread is healthy.
    #[napi]
    pub fn is_model_thread_healthy(&self) -> bool {
        self.thread.is_healthy()
    }

    /// Diagnostic reason if the dedicated MLX worker thread panicked or exited.
    #[napi]
    pub fn model_thread_panic_reason(&self) -> Option<String> {
        self.thread.panic_reason()
    }

    /// Release all loaded weights and drain the MLX allocator cache.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.shutdown.store(true, Ordering::Release);
        send_and_await(&self.thread, |reply| QwenImageCmd::Dispose { reply }).await
    }
}
