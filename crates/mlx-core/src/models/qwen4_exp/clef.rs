//! Clef-2 uses only the Qwen4 trunk. The vocabulary table supplies lexical
//! features for the joint head and is never projected over the prompt.
use super::{decoder::Decoder, load_plan, media, memory, weights::Store};
use crate::{
    model_thread::{ModelThread, ResponseTx},
    models::clef::{check_cancel, encoding, head::JointHead, tokenizer},
    tokenizer::Qwen3Tokenizer,
};
use napi::{Error, Result};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

pub(crate) struct Decide {
    pub request: encoding::Request,
    pub cancelled: Arc<AtomicBool>,
    pub reply: ResponseTx<String>,
}

struct State {
    decoder: Decoder,
    tokenizer: Qwen3Tokenizer,
    head: JointHead,
    vision: media::Vision,
    ceiling: u64,
}

fn directory(path: &Path) -> &Path {
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
    {
        path.parent().unwrap_or(Path::new("."))
    } else {
        path
    }
}

pub(crate) fn is_checkpoint(path: &Path) -> Result<bool> {
    let dir = directory(path);
    let config = dir.join("config.json");
    if !config.is_file() {
        return Ok(false);
    }
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(config)?)?;
    if !matches!(
        raw["model_type"].as_str(),
        Some("qwen4_moe" | "qwen4_exp" | "qwen4_moe_text" | "qwen4_exp_text")
    ) {
        return Ok(false);
    }
    if !dir.join("joint_head_config.json").is_file()
        || !dir.join("joint_head.safetensors").is_file()
    {
        return Err(Error::from_reason("Clef-2 requires both joint head assets"));
    }
    if dir.join("clair_head_config.json").exists() || dir.join("clair_head.safetensors").exists() {
        return Err(Error::from_reason("Ambiguous CLEF and Clairic checkpoint"));
    }
    Ok(true)
}

pub(crate) async fn load(path: String) -> Result<ModelThread<Decide>> {
    let (thread, ready) = ModelThread::spawn_with_init(
        move || Ok((State::open(PathBuf::from(path))?, ())),
        |state,
         Decide {
             request,
             cancelled,
             reply,
         }| {
            if reply.is_closed() {
                return;
            }
            let result = state.decide(&request, cancelled);
            // Never carry KV, PLE history or cancellation into the next record.
            state.decoder.cancelled = None;
            state.decoder.reset();
            let _ = reply.send(result);
        },
    );
    ready
        .await
        .map_err(|_| Error::from_reason("Clef-2 model thread exited during load"))??;
    Ok(thread)
}

impl State {
    fn open(path: PathBuf) -> Result<Self> {
        let _ = super::precision::Plan::current();
        let dir = directory(&path);
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let mut target = path.clone();
        if path.is_dir()
            && !dir.join("model.safetensors.index.json").exists()
            && !dir.join("model.safetensors").exists()
        {
            let mut files = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension()
                        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
                        && !p
                            .file_name()
                            .is_some_and(|s| s.to_string_lossy().starts_with("mmproj"))
                });
            target = files
                .next()
                .ok_or_else(|| Error::from_reason("Clef-2 backbone is missing or incomplete"))?;
            if files.next().is_some() {
                return Err(Error::from_reason(
                    "Specify the Clef-2 GGUF file explicitly",
                ));
            }
        }
        // CPU-only builds use the bounded on-demand store directly. GPU
        // builds also plan hot projections and resident expert banks.
        let gpu = crate::accelerator::host_has_metal() || crate::accelerator::host_has_cuda();
        let mut weights = if gpu {
            Store::open(&target)?
        } else {
            Store::open_descriptors(&target)?
        };
        let mut config = load_plan::checkpoint_config(&weights, &target)?;
        let limit = config.max_position_embeddings.min(16384) as u32;
        load_plan::serve_context("Clef-2", &mut config, Some(limit))?;
        weights.set_mtp_disabled(true);
        weights.decision_only = true;
        weights.plan.hot_bytes = weights.hot_bytes()?;
        // A Metal build can report backend support without an accessible
        // device. Check the fallible probe before the first MLX allocation
        // in the joint head, which otherwise aborts the inference server.
        let live = if gpu {
            Some(memory::live_memory().ok_or_else(|| {
                Error::from_reason(
                    "Clef-2 cannot determine the device memory budget. Check GPU access.",
                )
            })?)
        } else {
            None
        };
        let tokenizer = tokenizer::load(dir, config.vocab_size)?;
        let head = JointHead::load(dir, config.hidden_size as i64)?;
        let vision = media::Vision::metadata(&raw, &weights, &config)?;
        let Some(live) = live else {
            let mut decoder = Decoder::new(config, weights)?;
            decoder.context_window = limit as usize;
            return Ok(Self {
                decoder,
                tokenizer,
                head,
                vision,
                ceiling: 0,
            });
        };
        let mut inventory = weights.load_inventory(&config, vision.available())?;
        inventory.store_fixed_bytes = inventory.store_fixed_bytes.saturating_add(head.nbytes());
        let margin = load_plan::host_margin();
        let ceiling =
            crate::engine::memory_plan::hard_budget_bytes(live.working_set_bytes, None, margin);
        // No published prefix states. Retain the prompt's mixed hidden rows
        // and their concatenated copy while the joint head consumes them.
        let hidden_bytes = u64::from(limit) * config.hidden_size as u64 * 4 * 2;
        let plan = load_plan::plan_lanes_with_margin(
            "Clef-2",
            &config,
            &inventory,
            live,
            None,
            Some(limit),
            false,
            false,
            Default::default(),
            hidden_bytes,
            margin,
        )?;
        weights.set_active_ceiling(ceiling);
        weights.set_store_plan(plan.store, inventory.store_fixed_bytes);
        let staging = load_plan::state_staging(&config, false, false);
        let mut decoder = Decoder::new(config, weights)?;
        decoder.register_cache_limit();
        decoder.weights.select_residency(
            inventory
                .store_fixed_bytes
                .saturating_add(plan.store.row_cache_bytes)
                .saturating_add(plan.allowance)
                .saturating_add(staging),
        )?;
        decoder.weights.prepare_hot()?;
        decoder.weights.prepare_post_hot_banks()?;
        decoder.adopt_plan(limit as usize, plan.allowance_tokens);
        Ok(Self {
            decoder,
            tokenizer,
            head,
            vision,
            ceiling,
        })
    }

    fn decide(
        &mut self,
        request: &encoding::Request,
        cancelled: Arc<AtomicBool>,
    ) -> Result<String> {
        check_cancel(&cancelled)?;
        self.decoder.cancelled = Some(cancelled.clone());
        let tokenize = |frags: &[String]| self.tokenizer.encode_batch_sync(frags, Some(false));
        let limit = self.decoder.context_window;
        let (record, media) = if request.images.is_empty() {
            (encoding::encode(request, tokenize, limit)?, None)
        } else {
            use mlx_clairic::{
                embedded::{parse_embedded_image_json, validate_request_media},
                settings::{MAX_IMAGE_BYTES, MAX_PIXELS},
            };
            if !self.vision.available() {
                return Err(encoding::invalid("Clef-2 vision weights are missing"));
            }
            // Check the signature and dimensions first. Leave pixel decoding
            // to the shared encoder on cache misses for unrotated images.
            let images = request
                .images
                .iter()
                .map(|v| parse_embedded_image_json(v, false, MAX_IMAGE_BYTES, MAX_PIXELS))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| encoding::invalid(e.message))?;
            validate_request_media(&images, &[], &[]).map_err(|e| encoding::invalid(e.message))?;
            let mut raw = images
                .iter()
                .map(|img| {
                    base64_simd::STANDARD
                        .decode_to_vec(&img.base64)
                        .map_err(|e| encoding::invalid(e.to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut dims = media::IMAGE_LIMITS
                .validate_dimensions(&raw)
                .map_err(|e| encoding::invalid(e.reason))?;
            let mut decoded = Vec::new();
            for ((img, bytes), dim) in images.iter().zip(&mut raw).zip(&mut dims) {
                check_cancel(&cancelled)?;
                if u64::from(dim.0) * u64::from(dim.1) > MAX_PIXELS as u64 {
                    return Err(encoding::invalid("image dimensions are too large"));
                }
                if img.rotation_degrees() == 0 {
                    decoded.push(None);
                } else {
                    let rgb = img
                        .to_rgb_image()
                        .map_err(|e| encoding::invalid(e.to_string()))?;
                    *dim = rgb.dimensions();
                    decoded.push(Some(image::DynamicImage::ImageRgb8(rgb)));
                }
                bytes.extend(img.rotation_degrees().to_le_bytes());
            }
            let digests = crate::engine::cache::compute_image_cache_keys(&raw).1;
            for bytes in &mut raw {
                bytes.truncate(bytes.len() - 2);
            }
            let (grids, counts) =
                media::image_processor().plan_grids_and_token_counts_from_dimensions(&dims, 2)?;
            let record = encoding::encode_with_images(request, tokenize, limit, &counts)?;
            let mut media =
                media::Prepared::new(&record.input_ids, raw, decoded, grids, counts, digests, 0)
                    .map_err(|e| encoding::invalid(e.reason))?;
            self.vision.encode_suffix(
                &mut self.decoder,
                &mut media,
                0,
                &record.input_ids,
                0,
                self.ceiling,
            )?;
            self.decoder.positions = std::mem::take(&mut media.positions);
            self.decoder.rope_delta = media.delta;
            (record, Some(media))
        };
        check_cancel(&cancelled)?;
        let hidden = self
            .decoder
            .prefill_decision(&record.input_ids, media.as_ref())?;
        self.decoder.reset();
        check_cancel(&cancelled)?;
        let key = self.decoder.key("lm_head.weight", "output.weight");
        let probabilities = self.head.forward_with_rows(&hidden, &record, |ids| {
            let ids: Vec<_> = ids.iter().map(|&id| id as usize).collect();
            self.decoder.weights.lookup_rows(&key, &ids)
        })?;
        check_cancel(&cancelled)?;
        encoding::response(&record, probabilities)
    }
}
