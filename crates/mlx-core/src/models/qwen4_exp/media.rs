//! Lazily loaded Qwen3-VL vision tower, shared with Qwen3.5, with a bounded
//! image admission policy and Qwen4's interleaved three-axis RoPE.
use super::{Inner, config::Config, weights::Store};
use crate::array::MxArray;
use crate::engine::backend::{PagedBackend, TurnOutput, WholeTurnArgs};
use crate::vision::qwen::prompt::{
    IMAGE_TOKEN_ID, compute_image_token_counts_per_image, get_rope_index, inject_image_placeholders,
};
use crate::vision::qwen::{
    encoder::{QwenVisionConfig, QwenVisionEncoder},
    processing::QwenImageProcessor,
};
use napi::{Error, Result};
use std::collections::HashMap;

pub(super) const IMAGE_LIMITS: crate::vision::qwen::prompt::ImageLimits =
    crate::vision::qwen::prompt::ImageLimits {
        max_images: 4,
        max_pixels: 16_777_216,
        max_encoded_bytes: 32 << 20,
    };

pub(super) fn image_processor() -> QwenImageProcessor {
    QwenImageProcessor::new(Some(crate::vision::processing::ImageProcessorConfig {
        min_pixels: 65536,
        max_pixels: 262144,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }))
}

pub struct Vision {
    config: Option<QwenVisionConfig>,
    encoder: Option<QwenVisionEncoder>,
}
pub struct Prepared {
    pub embeddings: MxArray,
    pub positions: Vec<[i64; 3]>,
    pub delta: i64,
    pub digests: Vec<crate::engine::cache::ImageCacheDigest>,
}

/// The vision tower is bounded as a whole, but its merger matrix is larger
/// than one staging read. Assemble it without relaxing the store's read cap.
pub(super) fn load_vision_tensor(store: &mut Store, name: &str) -> Result<MxArray> {
    let d = store.descriptor(name)?;
    let rows = d.rows()?;
    let width = d.width()?;
    if !name.starts_with("visual.") || rows as u128 * width as u128 * 4 > (2u128 << 30) {
        return Err(Error::from_reason(
            "Qwen4 vision tensor exceeds its materialization budget",
        ));
    }
    let shape: Vec<i64> = d.shape.iter().map(|&x| x as i64).collect();
    let chunk = (super::weights::MAX_READ_BYTES as usize / 4 / width).max(1);
    let mut values = Vec::new();
    for first in (0..rows).step_by(chunk) {
        values.push(
            store
                .read_uncached(name, first, (rows - first).min(chunk))?
                .dense()?,
        );
    }
    let value = if values.len() == 1 {
        values.remove(0)
    } else {
        MxArray::concatenate_many(values.iter().collect(), Some(0))?
    }
    .reshape(&shape)?;
    MxArray::eval_arrays_with_context(&[&value], "qwen4::media::bounded_tensor")?;
    Ok(value)
}

impl Vision {
    pub fn available(&self) -> bool {
        self.config.is_some()
    }
    pub(super) fn validate_metadata_entries(
        raw: &serde_json::Value,
        visual_tensors: &[(&str, &super::weights::Tensor)],
        target: &Config,
    ) -> Result<QwenVisionConfig> {
        let v = &raw["vision_config"];
        let cfg = crate::vision::qwen::weights::parse_vision_config(raw);
        if cfg.hidden_size <= 0
            || cfg.hidden_size > 2048
            || cfg.intermediate_size <= 0
            || cfg.intermediate_size > 8192
            || cfg.num_heads <= 0
            || cfg.num_heads > 64
            || cfg.num_layers <= 0
            || cfg.num_layers > 64
            || cfg.hidden_size % cfg.num_heads != 0
            || (cfg.hidden_size / cfg.num_heads) % 4 != 0
            || cfg.out_hidden_size as usize != target.hidden_size
            || cfg.patch_size != 16
            || cfg.spatial_merge_size != 2
            || v["temporal_patch_size"].as_i64() != Some(2)
            || v["deepstack_visual_indexes"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        {
            return Err(Error::from_reason("Unsupported Qwen4 vision geometry"));
        }
        let mut by_name: HashMap<&str, &super::weights::Tensor> =
            HashMap::with_capacity(visual_tensors.len());
        let mut bytes: u128 = 0;
        for &(k, t) in visual_tensors {
            if by_name.insert(k, t).is_some() {
                return Err(Error::from_reason(format!(
                    "Qwen4 vision duplicate tensor '{k}'"
                )));
            }
            bytes = bytes.saturating_add(t.shape.iter().map(|&d| d as u128).product::<u128>() * 4);
        }
        let patch0 = by_name.get("visual.patch_embed.proj.weight").copied();
        if visual_tensors.is_empty() || bytes > (2u128 << 30) || patch0.is_none() {
            return Err(Error::from_reason(
                "Qwen4 vision tensors missing or exceed the 2 GiB F32-equivalent budget",
            ));
        }
        let h = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let out = cfg.out_hidden_size as usize;
        let merge = cfg.spatial_merge_size as usize;
        let merge_dim = h * merge * merge;
        let patch_shape_5d = [h, 3, 2, 16, 16];
        let patch_shape_4d = [h, 3, 16, 16];
        let Some(patch0) = patch0 else {
            return Err(Error::from_reason(
                "Qwen4 vision tensors missing or exceed the 2 GiB F32-equivalent budget",
            ));
        };
        let patch1 = by_name.get("visual.patch_embed.proj.weight.1").copied();
        let valid_patch = (patch0.shape == patch_shape_5d && patch1.is_none())
            || (patch0.shape == patch_shape_4d
                && patch1.is_some_and(|t| t.shape == patch_shape_4d));
        if !valid_patch {
            return Err(Error::from_reason(
                "Qwen4 vision patch tensor shape mismatch",
            ));
        }
        let require = |key: &str, expected: &[usize]| -> Result<()> {
            let Some(tensor) = by_name.get(key) else {
                return Err(Error::from_reason(format!(
                    "Qwen4 vision missing required tensor '{key}'"
                )));
            };
            if tensor.shape != expected {
                return Err(Error::from_reason(format!(
                    "Qwen4 vision tensor '{key}' shape {:?} != expected {expected:?}",
                    tensor.shape
                )));
            }
            Ok(())
        };
        let check_opt = |key: &str, expected: &[usize]| -> Result<()> {
            if let Some(tensor) = by_name.get(key)
                && tensor.shape != expected
            {
                return Err(Error::from_reason(format!(
                    "Qwen4 vision tensor '{key}' shape {:?} != expected {expected:?}",
                    tensor.shape
                )));
            }
            Ok(())
        };
        check_opt("visual.patch_embed.proj.bias", &[h])?;
        if let Some(pos) = by_name.get("visual.pos_embed.weight") {
            let valid_pos = pos.shape.len() == 2 && pos.shape[1] == h && {
                let num_pos = pos.shape[0];
                let base = num_pos.isqrt();
                num_pos > 0 && base * base == num_pos
            };
            if !valid_pos {
                return Err(Error::from_reason(format!(
                    "Qwen4 vision tensor 'visual.pos_embed.weight' has invalid shape {:?} for hidden_size={h}",
                    pos.shape
                )));
            }
        }
        for i in 0..cfg.num_layers {
            require(&format!("visual.blocks.{i}.norm1.weight"), &[h])?;
            check_opt(&format!("visual.blocks.{i}.norm1.bias"), &[h])?;
            require(&format!("visual.blocks.{i}.norm2.weight"), &[h])?;
            check_opt(&format!("visual.blocks.{i}.norm2.bias"), &[h])?;
            require(&format!("visual.blocks.{i}.attn.qkv.weight"), &[3 * h, h])?;
            check_opt(&format!("visual.blocks.{i}.attn.qkv.bias"), &[3 * h])?;
            require(&format!("visual.blocks.{i}.attn.proj.weight"), &[h, h])?;
            check_opt(&format!("visual.blocks.{i}.attn.proj.bias"), &[h])?;
            require(
                &format!("visual.blocks.{i}.mlp.linear_fc1.weight"),
                &[inter, h],
            )?;
            check_opt(&format!("visual.blocks.{i}.mlp.linear_fc1.bias"), &[inter])?;
            require(
                &format!("visual.blocks.{i}.mlp.linear_fc2.weight"),
                &[h, inter],
            )?;
            check_opt(&format!("visual.blocks.{i}.mlp.linear_fc2.bias"), &[h])?;
        }
        require("visual.merger.norm.weight", &[h])?;
        require("visual.merger.norm.bias", &[h])?;
        let Some(fc1_w) = by_name.get("visual.merger.linear_fc1.weight") else {
            return Err(Error::from_reason(
                "Qwen4 vision missing required tensor 'visual.merger.linear_fc1.weight'",
            ));
        };
        if fc1_w.shape.len() != 2 || fc1_w.shape[0] == 0 || fc1_w.shape[1] != merge_dim {
            return Err(Error::from_reason(format!(
                "Qwen4 vision tensor 'visual.merger.linear_fc1.weight' shape {:?} != expected [hidden > 0, {merge_dim}]",
                fc1_w.shape
            )));
        }
        let merger_hidden = fc1_w.shape[0];
        require("visual.merger.linear_fc1.bias", &[merger_hidden])?;
        require("visual.merger.linear_fc2.weight", &[out, merger_hidden])?;
        require("visual.merger.linear_fc2.bias", &[out])?;
        Ok(cfg)
    }

    pub fn metadata(raw: &serde_json::Value, store: &Store, target: &Config) -> Result<Self> {
        if raw.get("vision_config").is_none() {
            return Ok(Self {
                config: None,
                encoder: None,
            });
        }
        let tensors: Vec<(&str, &super::weights::Tensor)> = store
            .tensors
            .iter()
            .filter(|(key, _)| key.starts_with("visual."))
            .map(|(k, t)| (k.as_str(), t))
            .collect();
        let cfg = Self::validate_metadata_entries(raw, &tensors, target)?;
        Ok(Self {
            config: Some(cfg),
            encoder: None,
        })
    }
    #[cfg(test)]
    pub(super) fn encoder(&self) -> Option<&QwenVisionEncoder> {
        self.encoder.as_ref()
    }
    #[cfg(test)]
    pub(super) fn load_for_test(&mut self, store: &mut Store) -> Result<()> {
        self.load(store)
    }
    fn load(&mut self, store: &mut Store) -> Result<()> {
        if self.encoder.is_some() {
            return Ok(());
        }
        let cfg = self.config.clone().ok_or_else(|| {
            Error::from_reason(
                "Qwen4 GGUF omits vision weights; place a matching companion mmproj-*.gguf beside the model (or in its parent directory), or set auxiliaryModelPath to the matching original HF checkpoint",
            )
        })?;
        let mut params = HashMap::new();
        let mut names: Vec<_> = store
            .tensors
            .keys()
            .filter(|k| k.starts_with("visual."))
            .cloned()
            .collect();
        names.sort();
        for key in names {
            let is_gguf = store.descriptor(&key)?.is_gguf();
            let mut value = load_vision_tensor(store, &key)?;
            if key == "visual.patch_embed.proj.weight" && value.ndim()? == 5 {
                value = value.transpose(Some(&[0, 2, 3, 4, 1]))?;
            }
            if is_gguf && value.dtype()? != crate::array::DType::BFloat16 {
                value = value.astype(crate::array::DType::BFloat16)?;
            }
            MxArray::eval_arrays_with_context(&[&value], "qwen4::media::value")?;
            params.insert(
                key.strip_prefix("visual.").unwrap_or(&key).to_string(),
                value,
            );
        }
        let mut encoder = QwenVisionEncoder::new(cfg.clone())?;
        crate::vision::qwen::weights::load_vision_weights(&mut encoder, &params, &cfg)?;
        self.encoder = Some(encoder);
        Ok(())
    }
}
impl Inner {
    pub fn run_media(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if args.media.images.is_empty() || !args.media.audio.is_empty() {
            return Err(Error::from_reason(
                "Qwen4 accepts 1-4 images per rendered conversation; audio is not part of this checkpoint",
            ));
        }
        self.decoder.check_cancelled()?;
        IMAGE_LIMITS.validate(args.media.images)?;
        for bytes in args.media.images {
            crate::vision::validate::validate_image_bytes_slice(bytes)?;
        }
        let processor = image_processor();
        let refs: Vec<_> = args.media.images.iter().map(Vec::as_slice).collect();
        let counts = processor.plan_merged_token_counts(&refs, 2)?;
        let tokens = inject_image_placeholders(args.tokens, &counts)?;
        if tokens.len() > self.decoder.context_window {
            return Err(Error::from_reason(
                "Qwen4 expanded image prompt exceeds context budget",
            ));
        }
        self.vision.load(&mut self.decoder.weights)?;
        let encoder = self
            .vision
            .encoder
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 vision encoder was not initialized"))?;
        let mut grids = Vec::new();
        let mut features = Vec::new();
        for bytes in refs {
            self.decoder.check_cancelled()?;
            let image = processor.process_many(&[bytes])?;
            let grid = image.grid_thw();
            let actual = compute_image_token_counts_per_image(&grid, 2)?;
            let feature = encoder.forward(&image.pixel_values().expand_dims(0)?, &grid)?;
            MxArray::eval_arrays_with_context(&[&feature], "qwen4::media::feature")?;
            if feature.shape_at(0)? as usize != actual[0] {
                return Err(Error::from_reason("Qwen4 vision feature count mismatch"));
            }
            features.push(feature);
            grids.push(grid);
            crate::array::memory::clear_cache();
        }
        let text_dtype = self.decoder.embed_token(tokens[0])?.dtype()?;
        let features =
            MxArray::concatenate_many(features.iter().collect(), Some(0))?.astype(text_dtype)?;
        let grid = MxArray::concatenate_many(grids.iter().collect(), Some(0))?;
        let ids = MxArray::from_uint32(&tokens, &[1, tokens.len() as i64])?;
        let (positions, delta) = get_rope_index(&ids, Some(&grid), 2, IMAGE_TOKEN_ID)?;
        let positions = positions.to_int32()?;
        let axes = (0..tokens.len())
            .map(|i| {
                [
                    positions[i] as i64,
                    positions[tokens.len() + i] as i64,
                    positions[2 * tokens.len() + i] as i64,
                ]
            })
            .collect();
        let mut embeddings = Vec::with_capacity(tokens.len());
        let mut feature_row = 0;
        for &token in &tokens {
            let embedding = if token == IMAGE_TOKEN_ID as u32 {
                let row = features
                    .slice_axis(0, feature_row, feature_row + 1)?
                    .expand_dims(0)?;
                feature_row += 1;
                row
            } else {
                self.decoder.embed_token(token)?
            };
            embeddings.push(embedding);
        }
        let embeddings = MxArray::concatenate_many(embeddings.iter().collect(), Some(1))?;
        MxArray::eval_arrays_with_context(&[&embeddings], "qwen4::media::embeddings")?;
        self.abort_paged_turn();
        self.media_prefill = Some(Prepared {
            embeddings,
            positions: axes,
            delta,
            digests: crate::engine::cache::compute_image_cache_keys(args.media.images).1,
        });
        let mut expanded = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: args.tokenizer,
            eos_id: args.eos_id,
            config: args.config,
            params: args.params,
            thinking: args.thinking,
            plan: args.plan,
            sink: args.sink,
            cancelled: args.cancelled,
            media: args.media,
        };
        let result = crate::engine::paged_turn::run_paged_turn(self, &mut expanded);
        self.media_prefill = None;
        result
    }
}
