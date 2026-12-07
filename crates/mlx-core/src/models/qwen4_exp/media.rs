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
use std::collections::{HashMap, HashSet, VecDeque};

pub const VISION_CACHE_MAX_ENTRIES: usize = 128;
/// Maximum merged visual tokens produced per image by [`image_processor`]
/// (`max_pixels = 262_144`, `patch_size = 16`, `merge_size = 2`: `262_144 / (16 * 16 * 4) = 256`).
pub(super) const MAX_TOKENS_PER_IMAGE: usize = 256;
const VALIDATED_DIGEST_CACHE_MAX_ENTRIES: usize = 512;

/// Worst-case device memory reserved for the L1 vision feature cache in BF16
/// (`VISION_CACHE_MAX_ENTRIES × MAX_TOKENS_PER_IMAGE × hidden_size × 2`).
pub fn vision_feature_cache_budget_bytes(c: &Config) -> u64 {
    (VISION_CACHE_MAX_ENTRIES as u64)
        .saturating_mul(MAX_TOKENS_PER_IMAGE as u64)
        .saturating_mul(c.hidden_size as u64)
        .saturating_mul(2)
}

pub const IMAGE_LIMITS: crate::vision::qwen::prompt::ImageLimits =
    crate::vision::qwen::prompt::ImageLimits {
        max_images: 64,
        max_pixels: 16_777_216,
        max_total_pixels: 256 << 20,
        max_encoded_bytes: 32 << 20,
        max_total_encoded_bytes: 128 << 20,
    };

pub fn image_processor() -> QwenImageProcessor {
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
    cache: HashMap<(u64, ImageCacheDigest, [i32; 3]), MxArray>,
    cache_order: VecDeque<(u64, ImageCacheDigest, [i32; 3])>,
    cache_bytes: usize,
    max_cache_bytes: usize,
    /// Bounded CPU-only LRU set of 256-bit SHA-256 digests whose raw bytes
    /// already passed full `validate_image_bytes_slice` decoding. Never cleared
    /// by `clear_cache()` because byte-payload validity is a pure property of
    /// the immutable bytes, independent of GPU feature tensors or `cache_salt`.
    validated_digests: HashSet<ImageCacheDigest>,
    validated_digest_order: VecDeque<ImageCacheDigest>,
    #[cfg(any(test, feature = "test-hooks"))]
    encoder_forward_calls: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    full_image_validations: usize,
}
pub struct Prepared {
    /// Raw encoded image payloads kept until `paged_prefill` observes the
    /// actual post-`prime_prefix_state` prefix length (`base`). Cleared once
    /// materialized or skipped when `base >= last_image_end`.
    pub raw_images: Vec<Vec<u8>>,
    pub grids_thw: Vec<[i32; 3]>,
    pub counts: Vec<usize>,
    /// `Some((offset, features))` holding shallow MLX refcount handles to
    /// per-image vision features covering every image extending past `offset`
    /// (`run_end > offset`). Spliced one bounded prefill chunk at a time via
    /// [`splice_media_slice_embeddings`] with zero monolithic suffix buffer;
    /// stays `None` when every image lies strictly before the cached prefix.
    pub encoded_features: Option<(usize, Vec<Option<MxArray>>)>,
    pub positions: Vec<[i64; 3]>,
    pub delta: i64,
    pub digests: Vec<ImageCacheDigest>,
    pub image_runs: Vec<(usize, usize)>,
    pub image_token_positions: Vec<(u32, u64)>,
    pub last_image_end: usize,
    pub cache_salt: u64,
}

/// 256-bit canonical image payload digest words (little-endian), matching
/// [`ImageCacheDigest`]'s exact 256-bit identity for serialization in
/// `prefix_disk`.
pub type MediaDigest = [u64; 4];

/// Per-sequence media identity for a scheduled cached-image turn whose image
/// spans either lie strictly inside a covering cached prefix
/// (`cached >= last_image_end`) or resume from a partial-image RAM prefix
/// bridged via pre-encoded `vision.cache` features
/// (`0 < cached < last_image_end`). Never holds raw encoded image bytes.
#[derive(Clone)]
pub struct MediaPrefixSpec {
    pub image_runs: Vec<(usize, usize)>,
    pub image_token_positions: Vec<(u32, u64)>,
    pub last_image_end: usize,
    pub digests: Vec<MediaDigest>,
    pub raw_digests: Vec<ImageCacheDigest>,
    pub grids_thw: Vec<[i32; 3]>,
    /// Shallow `Arc`-cloned `vision.cache` features pinned at commit ONLY for
    /// images with `run_end > base` on a partial-image bridge (zero GPU copies,
    /// cleared once prefill reaches `last_image_end`). Empty for full-covering
    /// hits.
    pub cached_features: Vec<Option<MxArray>>,
}

impl MediaPrefixSpec {
    /// Exact `MediaDigest` list recorded by [`Prepared::media_metadata_at`] at
    /// `row`: every image whose placeholder run starts strictly before `row`
    /// (`run_start < row`).
    pub(super) fn digests_at(&self, row: usize) -> Vec<MediaDigest> {
        self.image_runs
            .iter()
            .zip(&self.digests)
            .filter_map(|(&(start, _), &digest)| (start < row).then_some(digest))
            .collect()
    }

    /// Whether any image placeholder run in this spec overlaps `[start..end)`.
    pub(super) fn overlaps_image_run(&self, start: usize, end: usize) -> bool {
        self.image_runs
            .iter()
            .any(|&(run_start, run_end)| run_end > start && run_start < end)
    }
}

/// Header-only validation and placeholder expansion for scheduled cached-media
/// admission (zero pixel decoding, zero ViT loading).
pub fn plan_cached_media_prefix(
    tokens: &[u32],
    images: &[Vec<u8>],
) -> Result<(Vec<u32>, MediaPrefixSpec)> {
    let dims = IMAGE_LIMITS.validate_dimensions(images)?;
    let processor = image_processor();
    let raw_digests = crate::engine::cache::compute_image_cache_keys(images).1;
    let (grids_thw, counts) = processor.plan_grids_and_token_counts_from_dimensions(&dims, 2)?;
    let expanded_tokens = inject_image_placeholders(tokens, &counts)?;
    let image_runs = find_image_runs(&expanded_tokens, &counts)?;
    let last_image_end = image_runs.last().map_or(0, |&(_, end)| end);
    let image_token_positions = crate::engine::cache::map_expanded_image_token_positions(
        &expanded_tokens,
        IMAGE_TOKEN_ID as u32,
        &counts,
        &raw_digests,
    )
    .map_err(Error::from_reason)?;
    let digests = digest_words(&raw_digests)
        .ok_or_else(|| Error::from_reason("Qwen4 failed to extract media digest words"))?;
    Ok((
        expanded_tokens,
        MediaPrefixSpec {
            image_runs,
            image_token_positions,
            last_image_end,
            digests,
            raw_digests,
            grids_thw,
            cached_features: Vec::new(),
        },
    ))
}

/// Extract the canonical 256-bit little-endian words for each
/// [`ImageCacheDigest`] so Qwen4 prefix cells can persist and restore media
/// identity through `prefix_disk`.
pub fn digest_words(digests: &[ImageCacheDigest]) -> Option<Vec<MediaDigest>> {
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
    /// Exact causal `(rope_delta, digests, media_prompt_len, splits_image)` at
    /// block row `row` (`row <= positions.len()`). `splits_image` is `true`
    /// only when an image run strictly straddles `row` (`start < row < end`),
    /// and `false` when every covered image ends at or before `row` (`end <= row`).
    pub(super) fn media_metadata_at(
        &self,
        row: usize,
    ) -> Option<(i64, Vec<MediaDigest>, usize, bool)> {
        let mut completed_digests = Vec::with_capacity(self.digests.len());
        let mut media_prompt_len = 0usize;
        let mut splits_image = false;
        for (&(start, end), &digest) in self.image_runs.iter().zip(&self.digests) {
            if end <= row {
                completed_digests.push(digest);
                media_prompt_len = end;
            } else if start < row {
                // Boundary splits this image run: record the digest and
                // partial end; any resume here runs via `run_media` or the
                // cached-feature partial-image bridge.
                completed_digests.push(digest);
                media_prompt_len = row;
                splits_image = true;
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
            splits_image,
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
pub fn load_vision_tensor(store: &mut Store, name: &str) -> Result<MxArray> {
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
    pub fn identity(&self) -> Option<&str> {
        self.identity.as_deref()
    }
    pub fn fingerprint(&self) -> u64 {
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
                cache_bytes: 0,
                max_cache_bytes: 0,
                validated_digests: HashSet::new(),
                validated_digest_order: VecDeque::new(),
                #[cfg(any(test, feature = "test-hooks"))]
                encoder_forward_calls: 0,
                #[cfg(any(test, feature = "test-hooks"))]
                full_image_validations: 0,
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
        let max_cache_bytes =
            usize::try_from(vision_feature_cache_budget_bytes(target)).unwrap_or(usize::MAX);
        Ok(Self {
            config: Some(cfg),
            identity,
            fingerprint,
            encoder: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            max_cache_bytes,
            validated_digests: HashSet::new(),
            validated_digest_order: VecDeque::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            encoder_forward_calls: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            full_image_validations: 0,
        })
    }
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
        self.cache_bytes = 0;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn is_digest_validated(&self, digest: &ImageCacheDigest) -> bool {
        self.validated_digests.contains(digest)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn clear_validated_digests_for_test(&mut self) {
        self.validated_digests.clear();
        self.validated_digest_order.clear();
    }
    pub fn touch_validated_digest(&mut self, digest: &ImageCacheDigest) -> bool {
        if !self.validated_digests.contains(digest) {
            return false;
        }
        if let Some(pos) = self
            .validated_digest_order
            .iter()
            .position(|entry| entry == digest)
            && pos + 1 < self.validated_digest_order.len()
            && let Some(moved) = self.validated_digest_order.remove(pos)
        {
            self.validated_digest_order.push_back(moved);
        }
        true
    }
    pub fn record_validated_digest(&mut self, digest: ImageCacheDigest) {
        if self.touch_validated_digest(&digest) {
            return;
        }
        while self.validated_digests.len() >= VALIDATED_DIGEST_CACHE_MAX_ENTRIES {
            if let Some(oldest) = self.validated_digest_order.pop_front() {
                self.validated_digests.remove(&oldest);
            } else {
                break;
            }
        }
        self.validated_digest_order.push_back(digest);
        self.validated_digests.insert(digest);
    }
    pub fn has_cached(&self, key: &(u64, ImageCacheDigest, [i32; 3])) -> bool {
        self.cache.contains_key(key)
    }
    pub fn has_cached_digest(&self, cache_salt: u64, digest: &ImageCacheDigest) -> bool {
        self.cache
            .keys()
            .any(|(salt, d, _)| *salt == cache_salt && d == digest)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn peek_cached(&self, key: &(u64, ImageCacheDigest, [i32; 3])) -> Option<&MxArray> {
        self.cache.get(key)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn cache_bytes(&self) -> usize {
        self.cache_bytes
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn max_cache_bytes(&self) -> usize {
        self.max_cache_bytes
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_max_cache_bytes_for_test(&mut self, max_bytes: usize) {
        self.max_cache_bytes = max_bytes;
        while self.cache_bytes > self.max_cache_bytes {
            if let Some(oldest) = self.cache_order.pop_front() {
                if let Some(evicted) = self.cache.remove(&oldest) {
                    self.cache_bytes = self.cache_bytes.saturating_sub(evicted.nbytes());
                }
            } else {
                break;
            }
        }
    }
    pub(super) fn cache_covers_from(
        &self,
        spec: &MediaPrefixSpec,
        depth: usize,
        cache_salt: u64,
    ) -> bool {
        if spec.image_runs.len() != spec.raw_digests.len()
            || spec.image_runs.len() != spec.grids_thw.len()
        {
            return false;
        }
        spec.image_runs
            .iter()
            .enumerate()
            .filter(|&(_, &(_, run_end))| run_end > depth)
            .all(|(i, _)| self.has_cached(&(cache_salt, spec.raw_digests[i], spec.grids_thw[i])))
    }
    fn touch_cached(&mut self, key: &(u64, ImageCacheDigest, [i32; 3])) {
        if let Some(pos) = self.cache_order.iter().position(|entry| entry == key)
            && pos + 1 < self.cache_order.len()
            && let Some(moved) = self.cache_order.remove(pos)
        {
            self.cache_order.push_back(moved);
        }
    }
    fn get_cached(&mut self, key: (u64, ImageCacheDigest, [i32; 3])) -> Option<MxArray> {
        let feat = self.cache.get(&key).cloned()?;
        self.touch_cached(&key);
        Some(feat)
    }
    fn remove_cached_key(&mut self, key: &(u64, ImageCacheDigest, [i32; 3])) {
        if let Some(removed) = self.cache.remove(key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(removed.nbytes());
        }
        if let Some(pos) = self.cache_order.iter().position(|entry| entry == key) {
            self.cache_order.remove(pos);
        }
    }
    fn insert_cached(&mut self, key: (u64, ImageCacheDigest, [i32; 3]), feature: MxArray) {
        let entry_bytes = feature.nbytes();
        if entry_bytes > self.max_cache_bytes {
            self.remove_cached_key(&key);
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.cache.entry(key) {
            let old = entry.insert(feature);
            self.cache_bytes = self
                .cache_bytes
                .saturating_sub(old.nbytes())
                .saturating_add(entry_bytes);
            self.touch_cached(&key);
            while self.cache_bytes > self.max_cache_bytes {
                if let Some(oldest) = self.cache_order.pop_front() {
                    if let Some(evicted) = self.cache.remove(&oldest) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(evicted.nbytes());
                    }
                } else {
                    break;
                }
            }
            return;
        }
        while self.cache.len() >= VISION_CACHE_MAX_ENTRIES
            || self.cache_bytes.saturating_add(entry_bytes) > self.max_cache_bytes
        {
            if let Some(oldest) = self.cache_order.pop_front() {
                if let Some(evicted) = self.cache.remove(&oldest) {
                    self.cache_bytes = self.cache_bytes.saturating_sub(evicted.nbytes());
                }
            } else {
                break;
            }
        }
        self.cache_order.push_back(key);
        self.cache.insert(key, feature);
        self.cache_bytes = self.cache_bytes.saturating_add(entry_bytes);
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn encoder(&self) -> Option<&QwenVisionEncoder> {
        self.encoder.as_ref()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn encoder_forward_calls(&self) -> usize {
        self.encoder_forward_calls
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn full_image_validations(&self) -> usize {
        self.full_image_validations
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn reset_full_image_validations_for_test(&mut self) {
        self.full_image_validations = 0;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn drop_encoder_for_test(&mut self) {
        self.encoder = None;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn drop_encoder_and_cache_for_test(&mut self) {
        self.encoder = None;
        self.clear_cache();
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn load_for_test(&mut self, store: &mut Store) -> Result<()> {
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
/// Build bounded per-slice spliced embeddings covering absolute prompt range
/// `[base .. base + chunk.len())` (bounded by `<= prefill_chunk_size`) for
/// both cold media prefill and scheduled partial-image bridges. Returns
/// `Ok(None)` with ZERO extra embedding buffer when no image run overlaps
/// `[base .. base + chunk.len())`, so plain text chunks run directly through
/// `decoder.prefill_chunk_ahead` with `decoder.positions`.
pub fn splice_media_slice_embeddings(
    decoder: &mut super::decoder::Decoder,
    chunk: &[u32],
    image_runs: &[(usize, usize)],
    cached_features: &[Option<MxArray>],
    base: usize,
) -> Result<Option<MxArray>> {
    let slice_end = base.saturating_add(chunk.len());
    let overlaps = image_runs
        .iter()
        .any(|&(run_start, run_end)| run_end > base && run_start < slice_end);
    if chunk.is_empty() || !overlaps {
        return Ok(None);
    }
    if cached_features.len() != image_runs.len() {
        return Err(Error::from_reason(
            "Qwen4 cached media feature layout mismatch",
        ));
    }
    let sample_text_token = chunk
        .iter()
        .copied()
        .find(|&t| t != IMAGE_TOKEN_ID as u32)
        .or_else(|| {
            decoder
                .history
                .iter()
                .copied()
                .find(|&t| t != IMAGE_TOKEN_ID as u32)
        })
        .unwrap_or(chunk[0]);
    let text_dtype = decoder.embed_token(sample_text_token)?.dtype()?;

    let mut pieces: Vec<MxArray> = Vec::with_capacity(image_runs.len() * 2 + 1);
    let mut cursor = base;
    for (idx, &(run_start, run_end)) in image_runs.iter().enumerate() {
        if run_end <= cursor {
            continue;
        }
        if run_start >= slice_end {
            break;
        }
        if run_start > cursor {
            pieces.push(decoder.embed_tokens(&chunk[(cursor - base)..(run_start - base)])?);
            cursor = run_start;
        }
        let seg_end = run_end.min(slice_end);
        let feature = cached_features
            .get(idx)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                Error::from_reason("Qwen4 missing cached image feature for slice embeddings")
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
    if cursor < slice_end {
        pieces.push(decoder.embed_tokens(&chunk[(cursor - base)..])?);
    }
    let embeddings = if pieces.len() == 1 {
        pieces.remove(0)
    } else {
        MxArray::concatenate_many(pieces.iter().collect(), Some(1))?
    };
    Ok(Some(embeddings))
}

/// Build bounded per-slice spliced embeddings for a scheduled partial-image
/// bridge by delegating to [`splice_media_slice_embeddings`].
pub fn splice_cached_media_slice_embeddings(
    decoder: &mut super::decoder::Decoder,
    chunk: &[u32],
    spec: &MediaPrefixSpec,
    base: usize,
) -> Result<Option<MxArray>> {
    splice_media_slice_embeddings(
        decoder,
        chunk,
        &spec.image_runs,
        &spec.cached_features,
        base,
    )
}

impl Inner {
    /// Whether `self.vision.cache` already holds pre-encoded vision features
    /// for `cache_salt` covering every image whose placeholder span extends
    /// past `depth`.
    pub fn vision_cache_covers_from(
        &self,
        spec: &MediaPrefixSpec,
        depth: usize,
        cache_salt: u64,
    ) -> bool {
        self.vision.cache_covers_from(spec, depth, cache_salt)
    }

    /// Compute pure-integer 3D M-RoPE positions `(axes, delta)` over `tokens`
    /// and collect shallow `Arc`-clones of pre-encoded `vision.cache` features
    /// for every image whose span extends past `base` (`run_end > base`).
    /// Performs ZERO embedding lookup, ZERO concatenation, ZERO GPU eval,
    /// ZERO pixel decode, ZERO `Vision::load`, and ZERO `encoder.forward`.
    pub(super) fn plan_cached_media_rope(
        &mut self,
        tokens: &[u32],
        spec: &MediaPrefixSpec,
        base: usize,
        cache_salt: u64,
    ) -> Result<(Vec<[i64; 3]>, i64, Vec<Option<MxArray>>)> {
        if base >= spec.last_image_end || spec.last_image_end > tokens.len() {
            return Err(Error::from_reason(
                "Qwen4 cached media tail range out of bounds",
            ));
        }
        if spec.image_runs.len() != spec.raw_digests.len()
            || spec.image_runs.len() != spec.grids_thw.len()
        {
            return Err(Error::from_reason(
                "Qwen4 cached media spec geometry mismatch",
            ));
        }
        let mut cached_features: Vec<Option<MxArray>> = vec![None; spec.image_runs.len()];
        for (idx, &(run_start, run_end)) in spec.image_runs.iter().enumerate() {
            if run_end <= base {
                continue;
            }
            let key = (cache_salt, spec.raw_digests[idx], spec.grids_thw[idx]);
            let feat = self.vision.get_cached(key).ok_or_else(|| {
                Error::from_reason("Qwen4 vision feature cache miss for partial media prefix")
            })?;
            if feat.shape_at(0)? as usize != run_end.saturating_sub(run_start) {
                return Err(Error::from_reason(
                    "Qwen4 cached vision feature count mismatch",
                ));
            }
            cached_features[idx] = Some(feat);
        }

        let grid_flat: Vec<i32> = spec
            .grids_thw
            .iter()
            .flat_map(|grid| grid.iter().copied())
            .collect();
        let grid_arr = MxArray::from_int32(&grid_flat, &[spec.grids_thw.len() as i64, 3])?;
        let ids = MxArray::from_uint32(tokens, &[1, tokens.len() as i64])?;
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

        Ok((axes, delta, cached_features))
    }

    /// Lazily load ViT and encode any image whose span extends past the actual
    /// post-`prime_prefix_state` prefix length `base`, pinning shallow MLX
    /// handles in `media.encoded_features` so `paged_prefill` splices one
    /// bounded chunk at a time without allocating a monolithic suffix buffer.
    ///
    /// When `base >= last_image_end`, every image lies strictly inside the
    /// reused prefix so ViT is never loaded and `encoder.forward` is never run.
    pub(super) fn prepare_media_suffix_embeddings(
        &mut self,
        base: usize,
        suffix: &[u32],
        cache_salt: u64,
    ) -> Result<()> {
        let Some(mut media) = self.media_prefill.take() else {
            return Ok(());
        };
        let result = (|| -> Result<()> {
            if base >= media.last_image_end || suffix.is_empty() {
                media.encoded_features = None;
                return Ok(());
            }
            if let Some((offset, _)) = &media.encoded_features
                && *offset <= base
            {
                return Ok(());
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

            let processor = image_processor();
            let mut per_image_features: Vec<Option<MxArray>> = vec![None; media.image_runs.len()];
            for (idx, &(_, run_end)) in media.image_runs.iter().enumerate() {
                if run_end <= base {
                    continue;
                }
                self.decoder.check_cancelled()?;
                let cache_key = (cache_salt, media.digests[idx], media.grids_thw[idx]);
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
                let mut feature = encoder.forward(&image.pixel_values().expand_dims(0)?, &grid)?;
                if feature.dtype()? != text_dtype {
                    feature = feature.astype(text_dtype)?;
                }
                MxArray::eval_arrays_with_context(&[&feature], "qwen4::media::feature")?;
                if feature.shape_at(0)? as usize != actual[0] {
                    return Err(Error::from_reason("Qwen4 vision feature count mismatch"));
                }
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.vision.encoder_forward_calls += 1;
                }
                self.vision.insert_cached(cache_key, feature.clone());
                per_image_features[idx] = Some(feature);
                crate::array::memory::clear_cache();
            }
            media.encoded_features = Some((base, per_image_features));
            Ok(())
        })();
        self.media_prefill = Some(media);
        result
    }

    pub fn run_media_owned(
        &mut self,
        args: &mut WholeTurnArgs<'_>,
        images: Vec<Vec<u8>>,
    ) -> Result<TurnOutput> {
        if images.is_empty() || !args.media.audio.is_empty() {
            return Err(Error::from_reason(format!(
                "Qwen4 accepts 1-{} images per rendered conversation; audio is not part of this checkpoint",
                IMAGE_LIMITS.max_images
            )));
        }
        self.decoder.check_cancelled()?;
        // Header-only validation, grid planning, placeholder expansion, and
        // context-window check run BEFORE SHA-256 hashing or full pixel decode
        // so unsupported formats or over-context requests fail fast with zero
        // pixel decoding.
        let dims = IMAGE_LIMITS.validate_dimensions(&images)?;
        let processor = image_processor();
        // Header-only geometry planning: zero pixel decode and zero ViT work.
        // ViT loading, pixel decoding, and embedding splicing are deferred
        // until `paged_prefill` knows the true post-`prime_prefix_state` base.
        let (grids_thw, counts) =
            processor.plan_grids_and_token_counts_from_dimensions(&dims, 2)?;
        let tokens = inject_image_placeholders(args.tokens, &counts)?;
        let effective_window = self.effective_context_limit().min(u32::MAX as usize) as u32;
        let max_output =
            crate::engine::scheduler::context_output_budget(tokens.len(), effective_window)?;
        let digests = crate::engine::cache::compute_image_cache_keys(&images).1;
        for (bytes, digest) in images.iter().zip(&digests) {
            self.decoder.check_cancelled()?;
            if !self.vision.touch_validated_digest(digest) {
                crate::vision::validate::validate_image_bytes_slice(bytes)?;
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.vision.full_image_validations += 1;
                }
                self.vision.record_validated_digest(*digest);
            }
        }
        let explicit_max_new = args
            .config
            .explicit_max_new_tokens()
            .filter(|&m| m > 0)
            .map(|m| m as usize);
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
            raw_images: images,
            grids_thw,
            counts,
            encoded_features: None,
            positions: axes,
            delta,
            digests,
            image_runs,
            image_token_positions,
            last_image_end,
            cache_salt: args.params.cache_salt,
        });
        let arm_draft = matches!(
            args.plan.decoder,
            crate::engine::plan::DecoderPlan::Speculative(
                crate::engine::plan::SpeculativeKind::DraftModel
            )
        ) && self.decoder.weights.refresh_direct_fill_ready()
            && self.exclusive_draft_eligible();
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
            media: crate::engine::plan::MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        self.turn_explicit_max_new_tokens = explicit_max_new;
        let result = crate::engine::paged_turn::run_paged_turn(self, &mut expanded);
        self.turn_explicit_max_new_tokens = None;
        self.disarm_exclusive_draft_turn();
        self.media_prefill = None;
        result
    }
}
