//! Companion `mmproj-*.gguf` discovery, lazy ViT loading, bounded LRU feature
//! cache, header-only image planning, token expansion, 3D M-RoPE position
//! construction, image-aware block keys, and multimodal turn orchestration for
//! `hy_v4_flash`.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use napi::{Error, Result, Status};

use super::chat::{EOS, Inner};
use super::engram::IMAGE_TOKEN;
use super::prefill::BLOCK_ROWS;
use super::prefix_state::IMAGE_TAG;
use super::vision::{
    Hy4MmprojSpec, Hy4VisionConfig, Hy4VisionEncoder, decode_and_preprocess, fingerprint_words,
    probe_image_dimensions_header_only,
};
use crate::array::{DType, MxArray};
use crate::engine::backend::{TurnOutput, WholeTurnArgs};
use crate::engine::cache::{
    ImageCacheDigest, build_paged_extra_keys, compute_image_cache_keys,
    map_expanded_image_token_positions,
};
use crate::engine::plan::{DecoderPlan, SpeculativeKind};
use crate::vision::validate::image_processing_error;

/// Maximum images per rendered conversation (matches `HY4S` codec cap).
pub const MAX_MEDIA_DIGESTS: usize = 64;

/// Bounded LRU vision feature cache limits.
const VISION_CACHE_MAX_ENTRIES: usize = 8;
const VISION_CACHE_MAX_BYTES: u64 = 64 << 20;

/// 256-bit canonical image payload digest words (little-endian), matching
/// [`ImageCacheDigest`] for serialization in `HY4S`.
pub type MediaDigest = [u64; 4];

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 media: {msg}"))
}

/// Extract canonical 256-bit little-endian words for each [`ImageCacheDigest`].
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn digest_words(digests: &[ImageCacheDigest]) -> Option<Vec<MediaDigest>> {
    digest_words_inner(digests)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn digest_words(digests: &[ImageCacheDigest]) -> Option<Vec<MediaDigest>> {
    digest_words_inner(digests)
}

fn digest_words_inner(digests: &[ImageCacheDigest]) -> Option<Vec<MediaDigest>> {
    if digests.is_empty() {
        return Some(Vec::new());
    }
    let tokens = vec![0u32; digests.len()];
    let counts = vec![1usize; digests.len()];
    let mapped = map_expanded_image_token_positions(&tokens, 0, &counts, digests).ok()?;
    if mapped.len() != digests.len() * 4 {
        return None;
    }
    Some(
        mapped
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0].1, c[1].1, c[2].1, c[3].1])
            .collect(),
    )
}

/// Discover and header-validate a companion `mmproj-*.gguf` beside `model_path`
/// (first sibling directory, then parent directory when `model_path` sits in a
/// quant/variant subfolder, matching `ggufProjectorChecksParent('hy_v4_flash')`).
///
/// Candidates are fully validated via [`Hy4MmprojSpec::open`] BEFORE ranking
/// (`BF16 > F16 > F32`). Fails closed (`None`) on same-tier ties in the same
/// directory.
pub fn discover_hy4_mmproj(model_path: &Path, expected_dim: usize) -> Option<Hy4MmprojSpec> {
    let base_dir = if model_path.is_dir() {
        model_path.to_path_buf()
    } else {
        model_path.parent()?.to_path_buf()
    };
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(4);
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut push_dir = |dir: PathBuf| {
        let key = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen.insert(key) {
            dirs.push(dir);
        }
    };
    push_dir(base_dir.clone());
    if let Ok(canon) = std::fs::canonicalize(&base_dir) {
        push_dir(canon.clone());
        if let Some(parent) = canon.parent() {
            push_dir(parent.to_path_buf());
        }
    }
    if let Some(parent) = base_dir.parent() {
        push_dir(parent.to_path_buf());
    }

    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut valid: Vec<(u8, Hy4MmprojSpec)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if !lower.ends_with(".gguf") || !lower.contains("mmproj") {
                continue;
            }
            match Hy4MmprojSpec::open(&path, expected_dim) {
                Ok(spec) => {
                    let tier = crate::utils::gguf::mmproj_dtype_tier(&spec.path);
                    valid.push((tier, spec));
                }
                Err(e) => {
                    tracing::debug!(
                        "hy_v4_flash: skipping mmproj candidate {}: {}",
                        path.display(),
                        e.reason
                    );
                }
            }
        }
        if valid.is_empty() {
            continue;
        }
        let best_tier = valid.iter().map(|(t, _)| *t).min().unwrap_or(u8::MAX);
        let mut winners: Vec<Hy4MmprojSpec> = valid
            .into_iter()
            .filter_map(|(t, spec)| (t == best_tier).then_some(spec))
            .collect();
        if winners.len() > 1 {
            tracing::warn!(
                "hy_v4_flash: ambiguous mmproj candidates at dtype tier {best_tier} in {}; disabling vision",
                dir.display()
            );
            return None;
        }
        return winners.pop();
    }
    None
}

/// Header-only plan for one image (no pixel decode, no ViT weights loaded).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedImage {
    pub ph: usize,
    pub pw: usize,
    pub oh: usize,
    pub ow: usize,
    pub token_count: usize,
    pub(crate) digest: ImageCacheDigest,
}

impl PlannedImage {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn digest_for_test(&self) -> ImageCacheDigest {
        self.digest
    }
}

/// Zero-copy, header-only image grid & token-count planning (ZERO SHA-256
/// hashing, ZERO pixel decoding, ZERO JPEG body copy!). Checks image count,
/// encoded byte limits (`<= 32 MiB`), strict format allowlist, and pixel caps
/// (`<= 32 MP`) before computing per-image `(ph, pw, oh, ow, token_count)`.
fn plan_image_grids_header_only<B: AsRef<[u8]>>(
    images: &[B],
    cfg: &Hy4VisionConfig,
) -> Result<Vec<(usize, usize, usize, usize, usize)>> {
    if images.len() > MAX_MEDIA_DIGESTS {
        return Err(image_processing_error(format!(
            "image count exceeds the {MAX_MEDIA_DIGESTS} image conversation budget"
        )));
    }
    let mut grids = Vec::with_capacity(images.len());
    for bytes in images {
        let (w, h) = probe_image_dimensions_header_only(bytes.as_ref())?;
        let (_, _, ph, pw, oh, ow, token_count) = cfg.plan_grid(h as usize, w as usize)?;
        grids.push((ph, pw, oh, ow, token_count));
    }
    Ok(grids)
}

/// Header-only token count planning for `expandedPromptTokenCount` — skips
/// SHA/cache digest hashing and works directly over borrowed `&[u8]` slices!
pub fn plan_image_token_counts_header_only<B: AsRef<[u8]>>(
    images: &[B],
    cfg: &Hy4VisionConfig,
) -> Result<Vec<usize>> {
    Ok(plan_image_grids_header_only(images, cfg)?
        .into_iter()
        .map(|(_, _, _, _, token_count)| token_count)
        .collect())
}

/// Zero-copy expanded prompt token count over borrowed image slices: checks
/// image count (`<= MAX_MEDIA_DIGESTS`) and per-image byte limits
/// (`<= MAX_IMAGE_BYTES`) directly on borrowed slices before any header probe
/// (ZERO image body copy, ZERO SHA hashing, ZERO pixel decode, ZERO ViT load).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn expanded_prompt_token_count_for_slices(
    tokens: &[u32],
    images: &[&[u8]],
    cfg: Option<&Hy4VisionConfig>,
) -> Result<u32> {
    expanded_prompt_token_count_for_slices_inner(tokens, images, cfg)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn expanded_prompt_token_count_for_slices(
    tokens: &[u32],
    images: &[&[u8]],
    cfg: Option<&Hy4VisionConfig>,
) -> Result<u32> {
    expanded_prompt_token_count_for_slices_inner(tokens, images, cfg)
}

fn expanded_prompt_token_count_for_slices_inner(
    tokens: &[u32],
    images: &[&[u8]],
    cfg: Option<&Hy4VisionConfig>,
) -> Result<u32> {
    if images.is_empty() {
        return u32::try_from(tokens.len())
            .map_err(|_| bad("rendered prompt token count exceeds u32"));
    }
    if images.len() > MAX_MEDIA_DIGESTS {
        return Err(image_processing_error(format!(
            "image count exceeds the {MAX_MEDIA_DIGESTS} image conversation budget"
        )));
    }
    for bytes in images {
        if bytes.is_empty() || bytes.len() > crate::vision::validate::MAX_IMAGE_BYTES {
            return Err(Error::new(
                Status::InvalidArg,
                crate::vision::validate::IMAGE_PROCESSING_ERROR_MESSAGE,
            ));
        }
    }
    let cfg = cfg.ok_or_else(|| {
        bad("hy_v4_flash has no companion mmproj-*.gguf; cannot plan expanded image tokens")
    })?;
    let counts = plan_image_token_counts_header_only(images, cfg)?;
    let expanded_len = crate::vision::qwen::prompt::expanded_image_prompt_len_with_token_id(
        tokens,
        &counts,
        IMAGE_TOKEN as i32,
    )?;
    u32::try_from(expanded_len).map_err(|_| bad("expanded prompt token count exceeds u32"))
}

/// Zero-copy expanded prompt token count over `ChatMessage.images` (borrows
/// `Uint8Array` slices directly without copying any image body).
pub(crate) fn expanded_prompt_token_count_from_messages(
    tokens: &[u32],
    messages: &[crate::tokenizer::ChatMessage],
    cfg: Option<&Hy4VisionConfig>,
) -> Result<u32> {
    let mut slices: Vec<&[u8]> = Vec::new();
    for msg in messages {
        if let Some(ref imgs) = msg.images {
            for img in imgs {
                if slices.len() >= MAX_MEDIA_DIGESTS {
                    return Err(image_processing_error(format!(
                        "image count exceeds the {MAX_MEDIA_DIGESTS} image conversation budget"
                    )));
                }
                let bytes: &[u8] = img.as_ref();
                if bytes.is_empty() || bytes.len() > crate::vision::validate::MAX_IMAGE_BYTES {
                    return Err(Error::new(
                        Status::InvalidArg,
                        crate::vision::validate::IMAGE_PROCESSING_ERROR_MESSAGE,
                    ));
                }
                slices.push(bytes);
            }
        }
    }
    expanded_prompt_token_count_for_slices(tokens, &slices, cfg)
}

/// Inspect image headers only (bounded format + size + dimension guardrails
/// checked BEFORE computing any SHA/cache digest; ZERO pixel decoding and ZERO
/// JPEG full-buffer copies!) to plan per-image patch grids and expanded token
/// counts without decoding rasters or loading ViT weights.
pub fn plan_images_header_only(
    images: &[Vec<u8>],
    cfg: &Hy4VisionConfig,
) -> Result<Vec<PlannedImage>> {
    // Enforce count + byte limits + zero-copy header dimensions BEFORE hashing!
    let grids = plan_image_grids_header_only(images, cfg)?;
    let (_, digests) = compute_image_cache_keys(images);
    if digests.len() != grids.len() {
        return Err(bad("image cache digest count mismatch"));
    }
    Ok(grids
        .into_iter()
        .zip(digests)
        .map(|((ph, pw, oh, ow, token_count), digest)| PlannedImage {
            ph,
            pw,
            oh,
            ow,
            token_count,
            digest,
        })
        .collect())
}

/// Replace each single `IMAGE_TOKEN` placeholder in `tokens` with `counts[i]` copies.
/// Accepts either one placeholder per image (the standard template output) or an
/// already-expanded sequence containing `counts.iter().sum()` placeholders.
pub fn expand_image_tokens(tokens: &[u32], counts: &[usize]) -> Result<Vec<u32>> {
    if counts.contains(&0) {
        return Err(bad("image produced zero vision tokens"));
    }
    let total: usize = counts
        .iter()
        .try_fold(0usize, |acc, &c| acc.checked_add(c))
        .ok_or_else(|| bad("expanded image token count overflow"))?;
    let placeholders = tokens.iter().filter(|&&t| t == IMAGE_TOKEN).count();
    if placeholders == total && total != counts.len() {
        return Ok(tokens.to_vec());
    }
    if placeholders != counts.len() {
        return Err(bad(format!(
            "image placeholder count ({placeholders}) does not match provided image count ({}) or expanded total ({total})",
            counts.len()
        )));
    }
    let extra: usize = counts.iter().map(|&c| c.saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(tokens.len().saturating_add(extra));
    let mut img_idx = 0usize;
    for &tok in tokens {
        if tok == IMAGE_TOKEN {
            let count = counts[img_idx];
            out.extend(std::iter::repeat_n(IMAGE_TOKEN, count));
            img_idx += 1;
        } else {
            out.push(tok);
        }
    }
    Ok(out)
}

/// Locate contiguous `IMAGE_TOKEN` spans in an already-expanded prompt.
pub fn find_image_runs(tokens: &[u32], counts: &[usize]) -> Result<Vec<(usize, usize)>> {
    let mut runs = Vec::with_capacity(counts.len());
    let mut pos = 0usize;
    for &count in counts {
        while pos < tokens.len() && tokens[pos] != IMAGE_TOKEN {
            pos += 1;
        }
        if pos + count > tokens.len() || !tokens[pos..pos + count].iter().all(|&t| t == IMAGE_TOKEN)
        {
            return Err(bad("expanded image placeholder layout mismatch"));
        }
        runs.push((pos, pos + count));
        pos += count;
    }
    if tokens[pos..].contains(&IMAGE_TOKEN) {
        return Err(bad("expanded prompt has unexpected trailing image tokens"));
    }
    Ok(runs)
}

/// Build 3D M-RoPE positions `[t, h, w]` for every token in `tokens`, matching
/// `modeling_hy_v4_flash.py::get_rope_index`:
/// - Each text token uses `[cursor, cursor, cursor]` and advances `cursor += 1`.
/// - Each image of merged grid `(oh, ow)` emits `oh * (ow + 1)` positions
///   `(pos_0, pos_0 + r, pos_0 + c)` for `r in 0..oh`, `c in 0..(ow + 1)` and
///   advances `cursor = pos_0 + max(oh, ow + 1)`.
/// - Returns `(positions, rope_delta)` where `rope_delta = final_cursor - tokens.len() as i64 <= 0`.
pub fn build_mrope_positions(
    tokens: &[u32],
    plans: &[PlannedImage],
    runs: &[(usize, usize)],
) -> Result<(Vec<[i64; 3]>, i64)> {
    if plans.len() != runs.len() {
        return Err(bad("image plan / run count mismatch"));
    }
    let mut positions = Vec::with_capacity(tokens.len());
    let mut cursor = 0i64;
    let mut tok_idx = 0usize;
    for (plan, &(start, end)) in plans.iter().zip(runs) {
        if start < tok_idx || end > tokens.len() || end - start != plan.token_count {
            return Err(bad(format!(
                "invalid image span [{start}, {end}) for planned count {}",
                plan.token_count
            )));
        }
        while tok_idx < start {
            positions.push([cursor, cursor, cursor]);
            cursor += 1;
            tok_idx += 1;
        }
        let pos0 = cursor;
        for r in 0..plan.oh {
            for c in 0..(plan.ow + 1) {
                positions.push([pos0, pos0 + r as i64, pos0 + c as i64]);
            }
        }
        cursor = pos0 + plan.oh.max(plan.ow + 1) as i64;
        tok_idx = end;
    }
    while tok_idx < tokens.len() {
        positions.push([cursor, cursor, cursor]);
        cursor += 1;
        tok_idx += 1;
    }
    let delta = cursor - tokens.len() as i64;
    Ok((positions, delta))
}

/// Combine Hy4's per-block cold pass keys with image identity on every block
/// overlapping an image token, including a trailing partial block so decode
/// completing that block preserves `IMAGE_TAG` identity in `turn_keys`.
///
/// Every overlapping block appends `[IMAGE_TAG, fp0, fp1, fp2, fp3, grid_dims..., image_extra...]`.
/// Non-overlapping whole blocks stay identical to text-only pass keys, and a
/// pure-text trailing partial block is omitted.
pub fn build_image_block_keys(
    tokens: &[u32],
    pass: &[Vec<u64>],
    vision_fp: [u64; 4],
    plans: &[PlannedImage],
    runs: &[(usize, usize)],
) -> Result<Vec<Vec<u64>>> {
    let counts: Vec<usize> = plans.iter().map(|p| p.token_count).collect();
    let digests: Vec<ImageCacheDigest> = plans.iter().map(|p| p.digest).collect();
    let token_positions =
        map_expanded_image_token_positions(tokens, IMAGE_TOKEN, &counts, &digests).map_err(bad)?;
    let img_extra = build_paged_extra_keys(tokens.len(), BLOCK_ROWS as u32, &token_positions);
    let whole_blocks = tokens.len() / BLOCK_ROWS;
    let total_blocks = tokens.len().div_ceil(BLOCK_ROWS);
    let mut out = Vec::with_capacity(total_blocks);
    for b in 0..total_blocks {
        let mut key = pass.get(b).cloned().unwrap_or_default();
        let extra = img_extra.get(b).map(Vec::as_slice).unwrap_or(&[]);
        if !extra.is_empty() {
            let blk_start = b * BLOCK_ROWS;
            let blk_end = blk_start + BLOCK_ROWS;
            key.push(IMAGE_TAG);
            key.extend_from_slice(&vision_fp);
            for (plan, &(run_start, run_end)) in plans.iter().zip(runs) {
                if run_start < blk_end && run_end > blk_start {
                    key.push(((plan.oh as u64) << 32) | (plan.ow as u64));
                }
            }
            key.extend_from_slice(extra);
        } else if b >= whole_blocks {
            // Pure-text trailing partial block: keep `out.len() == whole_blocks`.
            continue;
        }
        out.push(key);
    }
    Ok(out)
}

/// Lazy vision tower + bounded LRU feature cache owned by `Inner`.
pub struct Vision {
    spec: Option<Hy4MmprojSpec>,
    config: Option<Hy4VisionConfig>,
    fingerprint: Option<[u8; 32]>,
    encoder: Option<Hy4VisionEncoder>,
    cache: HashMap<(ImageCacheDigest, usize, usize), (MxArray, u64)>,
    cache_order: VecDeque<(ImageCacheDigest, usize, usize)>,
    cache_bytes: u64,
    #[cfg(feature = "test-hooks")]
    decode_calls: usize,
    #[cfg(feature = "test-hooks")]
    encoder_forward_calls: usize,
}

impl Vision {
    pub fn none() -> Self {
        Self {
            spec: None,
            config: None,
            fingerprint: None,
            encoder: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            #[cfg(feature = "test-hooks")]
            decode_calls: 0,
            #[cfg(feature = "test-hooks")]
            encoder_forward_calls: 0,
        }
    }

    pub fn from_spec(spec: Hy4MmprojSpec) -> Self {
        let config = Some(spec.config.clone());
        let fingerprint = Some(spec.fingerprint);
        Self {
            spec: Some(spec),
            config,
            fingerprint,
            encoder: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            #[cfg(feature = "test-hooks")]
            decode_calls: 0,
            #[cfg(feature = "test-hooks")]
            encoder_forward_calls: 0,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_encoder_for_test(encoder: Hy4VisionEncoder, fingerprint: [u8; 32]) -> Self {
        let config = Some(encoder.config.clone());
        Self {
            spec: None,
            config,
            fingerprint: Some(fingerprint),
            encoder: Some(encoder),
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            decode_calls: 0,
            encoder_forward_calls: 0,
        }
    }

    pub fn available(&self) -> bool {
        self.config.is_some()
    }

    pub fn config(&self) -> Option<&Hy4VisionConfig> {
        self.config.as_ref()
    }

    pub fn fingerprint(&self) -> Option<[u8; 32]> {
        self.fingerprint
    }

    pub fn fingerprint_words(&self) -> [u64; 4] {
        self.fingerprint.map(fingerprint_words).unwrap_or([0; 4])
    }

    pub fn estimated_bytes(&self) -> u64 {
        self.spec.as_ref().map_or(0, |s| s.estimated_bytes)
    }

    pub fn is_loaded(&self) -> bool {
        self.encoder.is_some()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
        self.cache_bytes = 0;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn decode_calls(&self) -> usize {
        self.decode_calls
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn encoder_forward_calls(&self) -> usize {
        self.encoder_forward_calls
    }

    fn ensure_loaded(&mut self) -> Result<&Hy4VisionEncoder> {
        if self.encoder.is_none() {
            let spec = self.spec.as_ref().ok_or_else(|| {
                bad(
                    "hy_v4_flash has no companion mmproj-*.gguf; place mmproj-Hy4-flash-*.gguf beside the model (or in its parent directory)",
                )
            })?;
            let enc = Hy4VisionEncoder::load(spec)?;
            self.encoder = Some(enc);
        }
        self.encoder
            .as_ref()
            .ok_or_else(|| bad("vision encoder was not initialized"))
    }

    fn get_cached(&mut self, key: (ImageCacheDigest, usize, usize)) -> Option<MxArray> {
        let feat = self.cache.get(&key).map(|(arr, _)| arr.clone())?;
        if let Some(pos) = self.cache_order.iter().position(|k| k == &key) {
            self.cache_order.remove(pos);
            self.cache_order.push_back(key);
        }
        Some(feat)
    }

    fn insert_cached(&mut self, key: (ImageCacheDigest, usize, usize), feat: MxArray, bytes: u64) {
        if bytes > VISION_CACHE_MAX_BYTES {
            return;
        }
        if let Some((_, prev_bytes)) = self.cache.remove(&key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(prev_bytes);
            if let Some(pos) = self.cache_order.iter().position(|k| k == &key) {
                self.cache_order.remove(pos);
            }
        }
        while self.cache.len() >= VISION_CACHE_MAX_ENTRIES
            || self.cache_bytes.saturating_add(bytes) > VISION_CACHE_MAX_BYTES
        {
            let Some(oldest) = self.cache_order.pop_front() else {
                break;
            };
            if let Some((_, old_bytes)) = self.cache.remove(&oldest) {
                self.cache_bytes = self.cache_bytes.saturating_sub(old_bytes);
            }
        }
        self.cache_order.push_back(key);
        self.cache.insert(key, (feat, bytes));
        self.cache_bytes = self.cache_bytes.saturating_add(bytes);
    }

    /// Encode one image (checking bounded LRU cache first, then performing a
    /// single bounded raster decode + preprocess and lazily loading ViT weights
    /// ONLY on cache miss). Returns `[oh * (ow + 1), dim]` BF16.
    pub fn encode_image(&mut self, raw: &[u8], plan: &PlannedImage) -> Result<MxArray> {
        let key = (plan.digest, plan.oh, plan.ow);
        if let Some(cached) = self.get_cached(key) {
            return Ok(cached);
        }
        let cfg = self
            .config
            .clone()
            .ok_or_else(|| bad("vision config unavailable"))?;
        #[cfg(feature = "test-hooks")]
        {
            self.decode_calls += 1;
        }
        let (pixels, ph, pw, oh, ow) = decode_and_preprocess(raw, &cfg)?;
        if ph != plan.ph || pw != plan.pw || oh != plan.oh || ow != plan.ow {
            return Err(bad(format!(
                "decoded image grid ({oh}x{ow}) does not match header plan ({}x{})",
                plan.oh, plan.ow
            )));
        }
        let encoder = self.ensure_loaded()?;
        let feat = encoder.forward(&pixels, ph, pw)?;
        if feat.shape_at(0)? as usize != plan.token_count {
            return Err(bad(format!(
                "vision feature count {} != planned {}",
                feat.shape_at(0)?,
                plan.token_count
            )));
        }
        #[cfg(feature = "test-hooks")]
        {
            self.encoder_forward_calls += 1;
        }
        let bytes = (plan.token_count as u64)
            .saturating_mul(cfg.projection_dim as u64)
            .saturating_mul(2);
        self.insert_cached(key, feat.clone(), bytes);
        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
        Ok(feat)
    }
}

/// Active multimodal turn state prepared BEFORE prefix lookup and ViT encoding.
pub struct Prepared {
    pub raw_images: Vec<Vec<u8>>,
    pub plans: Vec<PlannedImage>,
    pub runs: Vec<(usize, usize)>,
    pub positions: Vec<[i64; 3]>,
    pub delta: i64,
    pub digest_words: Vec<MediaDigest>,
    pub last_image_end: usize,
    /// Encoded image features `(run_start, run_end, features [run_end - run_start, dim] BF16)`
    /// ONLY for images overlapping the uncached suffix (`run_end > base`).
    /// Stays empty when ViT is skipped (`base >= last_image_end`), and text-only
    /// chunks never allocate or splice a full-suffix tensor.
    pub encoded_images: Vec<(usize, usize, MxArray)>,
}

impl Prepared {
    /// Whether chunk `[from, end)` overlaps at least one image span.
    pub fn chunk_overlaps_image(&self, from: usize, end: usize) -> bool {
        self.runs
            .iter()
            .any(|&(run_start, run_end)| run_start < end && run_end > from)
    }

    /// Exact causal `(rope_delta, digests, media_prompt_len)` at block row `row`.
    pub fn media_metadata_at(&self, row: usize) -> (i64, Vec<MediaDigest>, usize) {
        let mut completed = Vec::with_capacity(self.digest_words.len());
        let mut media_prompt_len = 0usize;
        let mut row_inside_image = false;
        for (&(start, end), &word) in self.runs.iter().zip(&self.digest_words) {
            if end <= row {
                completed.push(word);
                media_prompt_len = end;
            } else if start < row {
                completed.push(word);
                media_prompt_len = row;
                row_inside_image = true;
            } else if start == row {
                row_inside_image = true;
            }
        }
        let rope_delta = if row >= self.last_image_end {
            self.delta
        } else if row == 0 || self.positions.is_empty() {
            0
        } else if !row_inside_image && row < self.positions.len() {
            // O(1): at any text position `row`, all three axes equal `cursor`,
            // so `rope_delta = cursor - row`.
            self.positions[row][0] - row as i64
        } else {
            let max_pos = self.positions[..row.min(self.positions.len())]
                .iter()
                .flat_map(|axes| axes.iter().copied())
                .max()
                .unwrap_or(0);
            max_pos + 1 - row as i64
        };
        (rope_delta, completed, media_prompt_len)
    }

    /// Materialize spliced embeddings `[end - from, dim]` strictly for chunk
    /// `[from, end)` when it overlaps at least one image run. Pure-text chunks
    /// (before, between, or after images) return `Ok(None)` so they use the
    /// regular text embedding path with zero extra allocation!
    pub fn chunk_embeddings(
        &self,
        from: usize,
        end: usize,
        chunk_tokens: &[u32],
        token_embd: &super::weights::Dense,
    ) -> Result<Option<MxArray>> {
        if chunk_tokens.len() != end.saturating_sub(from) {
            return Err(bad(format!(
                "chunk_tokens len {} != range {from}..{end}",
                chunk_tokens.len()
            )));
        }
        if !self.chunk_overlaps_image(from, end) {
            return Ok(None);
        }
        let mut pieces: Vec<MxArray> = Vec::with_capacity(self.encoded_images.len() * 2 + 1);
        let mut cursor = from;
        for &(run_start, run_end) in &self.runs {
            if run_end <= cursor {
                continue;
            }
            if run_start >= end {
                break;
            }
            if run_start > cursor {
                let text_slice = &chunk_tokens[(cursor - from)..(run_start - from)];
                let ids = MxArray::from_uint32(text_slice, &[text_slice.len() as i64])?;
                pieces.push(token_embd.rows(&ids)?.astype(DType::Float32)?);
                cursor = run_start;
            }
            let seg_end = run_end.min(end);
            let (_, _, feat) = self
                .encoded_images
                .iter()
                .find(|&&(s, e, _)| s == run_start && e == run_end)
                .ok_or_else(|| bad("missing prepared image feature for overlapping chunk"))?;
            let feat_from = (cursor - run_start) as i64;
            let feat_to = (seg_end - run_start) as i64;
            let dim = feat.shape_at(1)?;
            let slice = feat
                .slice(&[feat_from, 0], &[feat_to, dim])?
                .astype(DType::Float32)?;
            pieces.push(slice);
            cursor = seg_end;
        }
        if cursor < end {
            let text_slice = &chunk_tokens[(cursor - from)..];
            let ids = MxArray::from_uint32(text_slice, &[text_slice.len() as i64])?;
            pieces.push(token_embd.rows(&ids)?.astype(DType::Float32)?);
        }
        let embeddings = if pieces.len() == 1 {
            pieces.remove(0)
        } else {
            MxArray::concatenate_many(pieces.iter().collect(), Some(0))?
        };
        Ok(Some(embeddings))
    }

    /// Slice 3D M-RoPE positions ONLY when chunk `[from, end)` actually
    /// overlaps at least one image span. Pure-text chunks (before, between, or
    /// after images) return `None` so they take the fused 1D Metal MLA and
    /// indexer fast paths with exact causal `rope_delta`!
    pub fn chunk_positions_3d(&self, from: usize, end: usize) -> Option<&[[i64; 3]]> {
        if !self.chunk_overlaps_image(from, end) {
            return None;
        }
        self.positions.get(from..end)
    }
}

impl Inner {
    /// Lazily load ViT and encode ONLY images with `run_end > base`, storing
    /// per-image feature tensors for per-chunk splicing (never splicing the
    /// full prompt suffix).
    ///
    /// When `base >= last_image_end`, every image lies inside the reused prefix,
    /// so ViT weights are NEVER loaded and `encoder.forward` is NEVER called!
    pub(crate) fn prepare_media_suffix_embeddings(
        &mut self,
        base: usize,
        suffix: &[u32],
    ) -> Result<()> {
        let Some(mut media) = self.media_prefill.take() else {
            return Ok(());
        };
        let res = (|| -> Result<()> {
            if base >= media.last_image_end || suffix.is_empty() {
                media.encoded_images.clear();
                return Ok(());
            }
            for (idx, &(run_start, run_end)) in media.runs.iter().enumerate() {
                if run_end <= base {
                    continue;
                }
                if media
                    .encoded_images
                    .iter()
                    .any(|&(s, e, _)| s == run_start && e == run_end)
                {
                    continue;
                }
                if self
                    .cancel
                    .as_ref()
                    .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
                {
                    return Err(Error::from_reason(super::chat::PREFILL_CANCELLED));
                }
                let raw = media
                    .raw_images
                    .get(idx)
                    .ok_or_else(|| bad("missing raw image payload for media prefill"))?;
                let feat = self.vision.encode_image(raw, &media.plans[idx])?;
                media.encoded_images.push((run_start, run_end, feat));
            }
            Ok(())
        })();
        self.media_prefill = Some(media);
        res
    }

    /// Execute a multimodal turn (1..=64 images) through paged or flat path,
    /// skipping ViT whenever the prefix cache already covers all images.
    pub(crate) fn run_media(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if !args.media.audio.is_empty() {
            return Err(bad("audio inputs are not supported by hy_v4_flash"));
        }
        if args.media.images.is_empty() {
            return Err(bad("multimodal turn requires at least one image"));
        }
        let cfg = self
            .vision
            .config()
            .cloned()
            .ok_or_else(|| {
                bad(
                    "hy_v4_flash has no companion mmproj-*.gguf; place mmproj-Hy4-flash-*.gguf beside the model (or in its parent directory)",
                )
            })?;
        // Header-only bounded validation + planning: zero pixel decode, zero ViT load!
        // Full single-pass raster decode runs lazily in `Vision::encode_image` ONLY
        // for images that miss both the prefix cache and the LRU feature cache.
        let plans = plan_images_header_only(args.media.images, &cfg)?;
        let counts: Vec<usize> = plans.iter().map(|p| p.token_count).collect();
        let expanded = expand_image_tokens(args.tokens, &counts)?;

        // Enforce context budget before any prefix lookup / ViT load.
        let effective_window = self.store.ctx.min(u32::MAX as usize) as u32;
        let max_output =
            crate::engine::scheduler::context_output_budget(expanded.len(), effective_window)?;
        let mut expanded_params = args.params.clone();
        expanded_params.max_new_tokens = expanded_params
            .max_new_tokens
            .min(i32::try_from(max_output).unwrap_or(i32::MAX));
        let mut expanded_config = args.config.clone();
        expanded_config.max_new_tokens = Some(expanded_params.max_new_tokens);

        let runs = find_image_runs(&expanded, &counts)?;
        let (positions, delta) = build_mrope_positions(&expanded, &plans, &runs)?;
        let digests: Vec<ImageCacheDigest> = plans.iter().map(|p| p.digest).collect();
        let words =
            digest_words(&digests).ok_or_else(|| bad("failed to encode image digest words"))?;
        let last_image_end = runs.last().map_or(0, |&(_, end)| end);

        let prepared = Prepared {
            raw_images: args.media.images.to_vec(),
            plans,
            runs,
            positions,
            delta,
            digest_words: words,
            last_image_end,
            encoded_images: Vec::new(),
        };

        self.media_prefill = Some(prepared);

        let mut expanded_args = WholeTurnArgs {
            tokens: &expanded,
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

        let result = if self.paged.is_some() {
            match args.plan.decoder {
                DecoderPlan::Speculative(SpeculativeKind::DraftModel)
                    if self.drafter.is_dfly2() =>
                {
                    crate::engine::dspark_turn::run_paged_dspark_turn(self, &mut expanded_args)
                }
                _ => crate::engine::paged_turn::run_paged_turn(self, &mut expanded_args),
            }
        } else {
            match args.plan.decoder {
                DecoderPlan::Speculative(SpeculativeKind::DraftModel)
                    if self.drafter.is_dfly2() =>
                {
                    crate::engine::dspark_turn::run_flat_dspark_turn(self, &mut expanded_args)
                }
                _ => self.run_flat_ar_media_turn(&mut expanded_args),
            }
        };

        self.media_prefill = None;
        result
    }

    /// Flat autoregressive multimodal turn (used when `MLX_SERVE_FORCE_SERIAL=1`
    /// or `row_cap < 2` and no DFly2 drafter is active).
    fn run_flat_ar_media_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        use crate::decode_profiler::DecodeProfiler;
        use crate::engine::backend::{
            ChatBackend, DecodeStep, FinalizeArgs, ResetScope, SaveStateArgs, TurnSetup,
        };
        use crate::engine::decode::{DecodeLoopArgs, TurnStreaming, run_decode_loop};
        use crate::engine::finalize::compute_performance_metrics;
        use crate::engine::params::generated_capacity_hint;
        use crate::engine::penalties::{ReasoningTracker, apply_all_penalties_with_prompt_len};
        use crate::stream::Stream;
        use std::time::Instant;

        let tokens = args.tokens;
        let p = args.params;
        let reuse_cache = p.reuse_cache;
        let report_perf = p.report_performance || p.perf_metrics;
        let max_new_tokens = p.max_new_tokens;
        let generation_start = report_perf.then(Instant::now);
        let mut first_token_instant: Option<Instant> = None;

        let hit = self.verify_cache_prefix(tokens, reuse_cache);
        let (prefill_tokens, cached_prefix_len) = if hit > 0 && hit < tokens.len() {
            (tokens[hit..].to_vec(), hit)
        } else {
            if let Err(err) = self.reset_caches(ResetScope::PrefixMiss) {
                let _ = self.reset_caches(ResetScope::Command);
                return Err(err);
            }
            (tokens.to_vec(), 0)
        };

        let mut token_history = tokens.to_vec();
        let mut generated_tokens = Vec::with_capacity(generated_capacity_hint(max_new_tokens));
        let mut finish_reason = String::from("length");
        let generation_stream = Stream::generation();
        let mut profiler = DecodeProfiler::new_for_turn(
            self.profiler_label(false, args.sink.is_some()),
            self.family_name(),
            p.perf_metrics,
            report_perf,
        );
        profiler.set_prompt_tokens(prefill_tokens.len() as u32);
        profiler.snapshot_memory_before();

        let close = self.think_end_for_turn(args.config, args.tokenizer);
        let mut reasoning_tracker = ReasoningTracker::from_setup(&args.thinking, &close);
        let extra_eos_ids = self.extra_eos_ids();
        let eos_before_emit = self.eos_before_emit();
        let stream_skip_special = self.stream_skip_special_tokens();
        let mut turn_streaming = args.sink.map(|_| {
            TurnStreaming::new(
                self,
                args.tokenizer.inner(),
                args.thinking.enabled,
                stream_skip_special,
            )
        });
        let turn_token_observer = self.turn_token_observer();

        let turn_res: Result<()> = (|| {
            let progress = args.sink.and_then(|s| s.progress());
            if let Some(progress) = progress {
                progress.begin_prefill(prefill_tokens.len() as u32, cached_prefix_len as u32);
            }
            profiler.begin_prefill();
            let last_logits = self.prefill(&prefill_tokens, generation_stream)?;
            profiler.end_prefill();

            let last_logits = apply_all_penalties_with_prompt_len(
                last_logits,
                &token_history,
                token_history.len(),
                p,
            )?;
            let y = crate::sampling::sample(&last_logits, p.sampling_config)?;
            y.eval();
            if let Some(progress) = progress {
                progress.first_token();
                profiler.note_progress_first_token();
            }
            self.eval_caches()?;
            if report_perf {
                first_token_instant = Some(Instant::now());
            }

            {
                let turn_setup = TurnSetup {
                    params: p,
                    is_delta: false,
                    total_seq_len: tokens.len(),
                };
                let mut step = self.begin_decode(&turn_setup)?;
                if let Some(label) = step.profiler_relabel() {
                    profiler.set_label(label);
                }
                let streaming_ctx = match (args.sink, turn_streaming.as_mut()) {
                    (Some(sink), Some(ts)) => ts.ctx(Some(sink), args.cancelled),
                    _ => None,
                };
                run_decode_loop(
                    &mut step,
                    DecodeLoopArgs {
                        y,
                        params: p,
                        reasoning_tracker: &mut reasoning_tracker,
                        profiler: &mut profiler,
                        max_new_tokens,
                        eos_id: EOS,
                        extra_eos_ids: &extra_eos_ids,
                        eos_before_emit,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf,
                        generation_stream,
                        cancel_flag: args.cancelled,
                        turn_token_observer,
                    },
                    streaming_ctx,
                )?;
                if finish_reason == "length"
                    && let Some(&last_token) = generated_tokens.last()
                {
                    step.materialize_final(last_token)?;
                }
                step.end_decode()?;
            }
            Ok(())
        })();

        if let Err(err) = turn_res {
            let _ = self.reset_caches(ResetScope::Command);
            return Err(err);
        }

        self.save_cache_state(SaveStateArgs {
            reuse_cache,
            is_delta: false,
            has_images: true,
            generated_tokens: &generated_tokens,
            finish_reason: &finish_reason,
            save_tokens: tokens,
            save_expanded_tokens: Some(tokens),
            image_cache_key: 0,
        });

        let performance = if report_perf {
            compute_performance_metrics(
                generation_start,
                first_token_instant,
                prefill_tokens.len(),
                generated_tokens.len(),
            )
            .map(|mut m| {
                self.augment_performance(&profiler, &mut m);
                profiler.fill_request_perf_metrics(&mut m);
                m
            })
        } else {
            None
        };
        let reasoning = reasoning_tracker.outcome();

        if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
            let full_text = args
                .tokenizer
                .decode_sync(&generated_tokens, stream_skip_special)
                .unwrap_or_else(|e| {
                    tracing::warn!("Failed to decode generated tokens: {}", e);
                    String::new()
                });
            ts.flush_residual(&full_text, p.include_reasoning, sink);
        }

        let pre_finalize_finish_reason = finish_reason.clone();
        let mut result = match self.finalize_turn(FinalizeArgs {
            tokenizer: args.tokenizer,
            generated_tokens: &generated_tokens,
            finish_reason,
            think_end_id: close.think_end_id,
            think_end_str: close.think_end_str.as_deref(),
            think_end_extra_ids: &close.think_end_extra_ids,
            performance,
            include_reasoning: p.include_reasoning,
            thinking_enabled: args.thinking.enabled,
            prompt_tokens: tokens.len() as u32,
            reasoning,
        }) {
            Ok(res) => res,
            Err(err) => {
                let _ = self.reset_caches(ResetScope::Command);
                return Err(err);
            }
        };
        if reuse_cache {
            let logical_prompt = self.template_history_comparison_tokens(tokens);
            args.tokenizer.record_turn_token_history(
                p.cache_salt,
                &logical_prompt,
                &generated_tokens,
                &pre_finalize_finish_reason,
                EOS,
                &extra_eos_ids,
                false,
            );
        }
        result.thinking_enabled = args.thinking.enabled;
        result.cached_tokens = cached_prefix_len as u32;

        if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
            ts.emitter.finish(&result, sink);
            return Ok(TurnOutput::Streamed);
        }
        Ok(TurnOutput::Complete(Box::new(result)))
    }
}
