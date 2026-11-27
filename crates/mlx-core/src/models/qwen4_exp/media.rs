//! Lazily loaded Qwen3-VL vision tower, shared with Qwen3.5, with a bounded
//! image admission policy and Qwen4's interleaved three-axis RoPE.
use super::{Inner, config::Config, weights::Store};
use crate::array::MxArray;
use crate::engine::backend::{TurnOutput, WholeTurnArgs};
use crate::engine::cache::ImageCacheDigest;
use crate::vision::qwen::prompt::{
    IMAGE_TOKEN_ID, compute_image_token_counts_per_image, get_rope_index, inject_image_placeholders,
};
use crate::vision::qwen::{
    encoder::{QwenVisionConfig, QwenVisionEncoder},
    processing::QwenImageProcessor,
};
use napi::{Error, Result};
use std::collections::{HashMap, VecDeque};

const VISION_CACHE_MAX_ENTRIES: usize = 16;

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
    identity: Option<String>,
    fingerprint: u64,
    encoder: Option<QwenVisionEncoder>,
    cache: HashMap<(ImageCacheDigest, [i32; 3]), MxArray>,
    cache_order: VecDeque<(ImageCacheDigest, [i32; 3])>,
    #[cfg(test)]
    encoder_forward_calls: usize,
}
pub struct Prepared {
    /// Raw encoded image payloads kept until `paged_prefill` observes the
    /// actual post-`prime_prefix_state` prefix length (`base`). Cleared once
    /// materialized or skipped when `base >= last_image_end`.
    pub raw_images: Vec<Vec<u8>>,
    pub grids_thw: Vec<[i32; 3]>,
    pub counts: Vec<usize>,
    /// `Some((offset, embeddings))` covering `tokens[offset..]` when at least
    /// one image token lies at or after `offset`. Lazily materialized at the
    /// start of `paged_prefill`; stays `None` when every image lies strictly
    /// before the actual cached prefix so prefill runs plain text tokens.
    pub suffix_embeddings: Option<(usize, MxArray)>,
    pub positions: Vec<[i64; 3]>,
    pub delta: i64,
    pub digests: Vec<ImageCacheDigest>,
    pub image_runs: Vec<(usize, usize)>,
    pub image_token_positions: Vec<(u32, u64)>,
    pub last_image_end: usize,
}

/// 256-bit canonical image payload digest words (little-endian), matching
/// [`ImageCacheDigest`]'s exact 256-bit identity for serialization in
/// `prefix_disk`.
pub(super) type MediaDigest = [u64; 4];

/// Extract the canonical 256-bit little-endian words for each
/// [`ImageCacheDigest`] so Qwen4 prefix cells can persist and restore media
/// identity through `prefix_disk`.
pub(super) fn digest_words(digests: &[ImageCacheDigest]) -> Option<Vec<MediaDigest>> {
    if digests.is_empty() {
        return Some(Vec::new());
    }
    let tokens = vec![0u32; digests.len()];
    let counts = vec![1usize; digests.len()];
    let mapped =
        crate::engine::cache::map_expanded_image_token_positions(&tokens, 0, &counts, digests)
            .ok()?;
    if mapped.len() != digests.len() * 4 {
        return None;
    }
    Some(
        mapped
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| [chunk[0].1, chunk[1].1, chunk[2].1, chunk[3].1])
            .collect(),
    )
}

impl Prepared {
    /// Exact causal `(rope_delta, digests, media_prompt_len)` at block row
    /// `row` (`row <= positions.len()`).
    pub(super) fn media_metadata_at(&self, row: usize) -> Option<(i64, Vec<MediaDigest>, usize)> {
        let mut completed_digests = Vec::with_capacity(self.digests.len());
        let mut media_prompt_len = 0usize;
        for (&(start, end), &digest) in self.image_runs.iter().zip(&self.digests) {
            if end <= row {
                completed_digests.push(digest);
                media_prompt_len = end;
            } else if start < row {
                // Boundary splits this image run: record the digest and
                // partial end; any resume here runs via `run_media`, which
                // installs the full `positions` and `digests`.
                completed_digests.push(digest);
                media_prompt_len = row;
            }
        }
        let rope_delta = if row >= self.last_image_end {
            self.delta
        } else if row == 0 || self.positions.is_empty() {
            0
        } else {
            let max_pos = self.positions[..row.min(self.positions.len())]
                .iter()
                .flat_map(|axes| axes.iter().copied())
                .max()
                .unwrap_or(0);
            max_pos + 1 - row as i64
        };
        Some((
            rope_delta,
            digest_words(&completed_digests)?,
            media_prompt_len,
        ))
    }
}

fn find_image_runs(tokens: &[u32], counts: &[usize]) -> Result<Vec<(usize, usize)>> {
    let mut runs = Vec::with_capacity(counts.len());
    let mut pos = 0usize;
    for &count in counts {
        while pos < tokens.len() && tokens[pos] != IMAGE_TOKEN_ID as u32 {
            pos += 1;
        }
        if pos + count > tokens.len()
            || !tokens[pos..pos + count]
                .iter()
                .all(|&t| t == IMAGE_TOKEN_ID as u32)
        {
            return Err(Error::from_reason(
                "Qwen4 expanded image placeholder layout mismatch",
            ));
        }
        runs.push((pos, pos + count));
        pos += count;
    }
    if tokens[pos..].contains(&(IMAGE_TOKEN_ID as u32)) {
        return Err(Error::from_reason(
            "Qwen4 expanded prompt has unexpected trailing image tokens",
        ));
    }
    Ok(runs)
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
    pub(super) fn identity(&self) -> Option<&str> {
        self.identity.as_deref()
    }
    pub(super) fn fingerprint(&self) -> u64 {
        self.fingerprint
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
                identity: None,
                fingerprint: 0,
                encoder: None,
                cache: HashMap::new(),
                cache_order: VecDeque::new(),
                #[cfg(test)]
                encoder_forward_calls: 0,
            });
        }
        let tensors: Vec<(&str, &super::weights::Tensor)> = store
            .tensors
            .iter()
            .filter(|(key, _)| key.starts_with("visual."))
            .map(|(k, t)| (k.as_str(), t))
            .collect();
        let cfg = Self::validate_metadata_entries(raw, &tensors, target)?;
        let (identity, fingerprint) = match store.vision_identity_parts(&raw["vision_config"]) {
            Some((id, fp)) => (Some(id), fp),
            None => (None, 0),
        };
        Ok(Self {
            config: Some(cfg),
            identity,
            fingerprint,
            encoder: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            #[cfg(test)]
            encoder_forward_calls: 0,
        })
    }
    pub(super) fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
    }
    fn get_cached(&self, key: (ImageCacheDigest, [i32; 3])) -> Option<MxArray> {
        self.cache.get(&key).cloned()
    }
    fn insert_cached(&mut self, key: (ImageCacheDigest, [i32; 3]), feature: MxArray) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.cache.entry(key) {
            entry.insert(feature);
            return;
        }
        while self.cache.len() >= VISION_CACHE_MAX_ENTRIES {
            if let Some(oldest) = self.cache_order.pop_front() {
                self.cache.remove(&oldest);
            } else {
                break;
            }
        }
        self.cache_order.push_back(key);
        self.cache.insert(key, feature);
    }
    #[cfg(test)]
    pub(super) fn encoder(&self) -> Option<&QwenVisionEncoder> {
        self.encoder.as_ref()
    }
    #[cfg(test)]
    pub(super) fn encoder_forward_calls(&self) -> usize {
        self.encoder_forward_calls
    }
    #[cfg(test)]
    pub(super) fn drop_encoder_and_cache_for_test(&mut self) {
        self.encoder = None;
        self.clear_cache();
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
    /// Lazily load ViT, encode any image whose span extends past the actual
    /// post-`prime_prefix_state` prefix length `base`, and splice text + image
    /// embeddings for `suffix` (`tokens[base..]`).
    ///
    /// When `base >= last_image_end`, every image lies strictly inside the
    /// reused prefix so ViT is never loaded and `encoder.forward` is never run.
    pub(super) fn prepare_media_suffix_embeddings(
        &mut self,
        base: usize,
        suffix: &[u32],
    ) -> Result<()> {
        let Some(mut media) = self.media_prefill.take() else {
            return Ok(());
        };
        let result = (|| -> Result<()> {
            if base >= media.last_image_end || suffix.is_empty() {
                media.suffix_embeddings = None;
                return Ok(());
            }
            if let Some((offset, _)) = &media.suffix_embeddings
                && *offset <= base
            {
                return Ok(());
            }
            let processor = image_processor();
            let mut per_image_features: Vec<Option<MxArray>> = vec![None; media.raw_images.len()];
            for (idx, &(_, run_end)) in media.image_runs.iter().enumerate() {
                if run_end <= base {
                    continue;
                }
                self.decoder.check_cancelled()?;
                let cache_key = (media.digests[idx], media.grids_thw[idx]);
                if let Some(cached_feat) = self.vision.get_cached(cache_key) {
                    per_image_features[idx] = Some(cached_feat);
                    continue;
                }
                let raw = media.raw_images.get(idx).ok_or_else(|| {
                    Error::from_reason("Qwen4 missing raw image payload for media prefill")
                })?;
                self.vision.load(&mut self.decoder.weights)?;
                let image = processor.process_many(&[raw.as_slice()])?;
                let grid = image.grid_thw();
                let actual = compute_image_token_counts_per_image(&grid, 2)?;
                if actual.first().copied() != Some(media.counts[idx]) {
                    return Err(Error::from_reason(
                        "Qwen4 vision planned token count mismatch",
                    ));
                }
                let encoder = self.vision.encoder.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 vision encoder was not initialized")
                })?;
                let feature = encoder.forward(&image.pixel_values().expand_dims(0)?, &grid)?;
                MxArray::eval_arrays_with_context(&[&feature], "qwen4::media::feature")?;
                if feature.shape_at(0)? as usize != actual[0] {
                    return Err(Error::from_reason("Qwen4 vision feature count mismatch"));
                }
                #[cfg(test)]
                {
                    self.vision.encoder_forward_calls += 1;
                }
                self.vision.insert_cached(cache_key, feature.clone());
                per_image_features[idx] = Some(feature);
                crate::array::memory::clear_cache();
            }
            let sample_text_token = suffix
                .iter()
                .copied()
                .find(|&t| t != IMAGE_TOKEN_ID as u32)
                .or_else(|| {
                    self.decoder
                        .history
                        .iter()
                        .copied()
                        .find(|&t| t != IMAGE_TOKEN_ID as u32)
                })
                .unwrap_or(suffix[0]);
            let text_dtype = self.decoder.embed_token(sample_text_token)?.dtype()?;

            // Build suffix embeddings with batched text-span lookup spliced at
            // the contiguous image spans (at most 2*4+1 = 9 slices total).
            let full_end = base + suffix.len();
            let mut pieces: Vec<MxArray> = Vec::with_capacity(media.image_runs.len() * 2 + 1);
            let mut cursor = base;
            for (idx, &(run_start, run_end)) in media.image_runs.iter().enumerate() {
                if run_end <= cursor {
                    continue;
                }
                if run_start >= full_end {
                    break;
                }
                if run_start > cursor {
                    pieces.push(
                        self.decoder
                            .embed_tokens(&suffix[(cursor - base)..(run_start - base)])?,
                    );
                    cursor = run_start;
                }
                let seg_end = run_end.min(full_end);
                let feature = per_image_features[idx].as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 missing prepared image features for suffix")
                })?;
                let feat_from = (cursor - run_start) as i64;
                let feat_to = (seg_end - run_start) as i64;
                let mut slice = feature.slice_axis(0, feat_from, feat_to)?.expand_dims(0)?;
                if slice.dtype()? != text_dtype {
                    slice = slice.astype(text_dtype)?;
                }
                pieces.push(slice);
                cursor = seg_end;
            }
            if cursor < full_end {
                pieces.push(self.decoder.embed_tokens(&suffix[(cursor - base)..])?);
            }
            let embeddings = if pieces.len() == 1 {
                pieces.remove(0)
            } else {
                MxArray::concatenate_many(pieces.iter().collect(), Some(1))?
            };
            MxArray::eval_arrays_with_context(&[&embeddings], "qwen4::media::embeddings")?;
            media.suffix_embeddings = Some((base, embeddings));
            Ok(())
        })();
        self.media_prefill = Some(media);
        result
    }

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
        let digests = crate::engine::cache::compute_image_cache_keys(args.media.images).1;
        // Header-only geometry planning: zero pixel decode and zero ViT work.
        // ViT loading, pixel decoding, and embedding splicing are deferred
        // until `paged_prefill` knows the true post-`prime_prefix_state` base.
        let (grids_thw, counts) = processor.plan_grids_and_token_counts(&refs, 2)?;
        let tokens = inject_image_placeholders(args.tokens, &counts)?;
        let effective_window = self.effective_context_limit().min(u32::MAX as usize) as u32;
        let max_output =
            crate::engine::scheduler::context_output_budget(tokens.len(), effective_window)?;
        let mut expanded_params = args.params.clone();
        expanded_params.max_new_tokens = expanded_params
            .max_new_tokens
            .min(i32::try_from(max_output).unwrap_or(i32::MAX));
        let mut expanded_config = args.config.clone();
        expanded_config.max_new_tokens = Some(expanded_params.max_new_tokens);
        let image_runs = find_image_runs(&tokens, &counts)?;
        let last_image_end = image_runs.last().map_or(0, |&(_, end)| end);
        let image_token_positions = crate::engine::cache::map_expanded_image_token_positions(
            &tokens,
            IMAGE_TOKEN_ID as u32,
            &counts,
            &digests,
        )
        .map_err(Error::from_reason)?;
        let grid_flat: Vec<i32> = grids_thw
            .iter()
            .flat_map(|grid| grid.iter().copied())
            .collect();
        let grid_arr = MxArray::from_int32(&grid_flat, &[grids_thw.len() as i64, 3])?;
        let ids = MxArray::from_uint32(&tokens, &[1, tokens.len() as i64])?;
        let (positions_arr, delta) = get_rope_index(&ids, Some(&grid_arr), 2, IMAGE_TOKEN_ID)?;
        let positions_flat = positions_arr.to_int32()?;
        let axes: Vec<[i64; 3]> = (0..tokens.len())
            .map(|i| {
                [
                    positions_flat[i] as i64,
                    positions_flat[tokens.len() + i] as i64,
                    positions_flat[2 * tokens.len() + i] as i64,
                ]
            })
            .collect();

        self.media_prefill = Some(Prepared {
            raw_images: args.media.images.to_vec(),
            grids_thw,
            counts,
            suffix_embeddings: None,
            positions: axes,
            delta,
            digests,
            image_runs,
            image_token_positions,
            last_image_end,
        });
        let arm_draft = matches!(
            args.plan.decoder,
            crate::engine::plan::DecoderPlan::Speculative(
                crate::engine::plan::SpeculativeKind::DraftModel
            )
        ) && self.exclusive_draft_eligible();
        if arm_draft && let Err(error) = self.arm_exclusive_draft_turn() {
            self.media_prefill = None;
            return Err(error);
        }
        let mut expanded = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: args.tokenizer,
            eos_id: args.eos_id,
            config: &expanded_config,
            params: &expanded_params,
            thinking: args.thinking,
            plan: args.plan,
            sink: args.sink,
            cancelled: args.cancelled,
            media: args.media,
        };
        let result = crate::engine::paged_turn::run_paged_turn(self, &mut expanded);
        self.disarm_exclusive_draft_turn();
        self.media_prefill = None;
        result
    }
}
