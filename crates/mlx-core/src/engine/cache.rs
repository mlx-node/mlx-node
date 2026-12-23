//! Prefix-cache verification and post-turn cache-state persistence,
//! plus the multimodal (image) cache-key helpers.

use std::borrow::Cow;

use sha2::{Digest, Sha256};

use crate::transformer::paged_kv_cache_adapter::PagedTurnPlan;

const IMAGE_PAYLOAD_DIGEST_DOMAIN_V1: &[u8] = b"mlx-node:image-payload-digest:v1\0";
const IMAGE_SET_HOT_LINEAGE_DOMAIN_V1: &[u8] = b"mlx-node:image-set-hot-lineage:v1\0";

/// Stable image-bearing `extra_keys` layout marker (`IMGKEY01` in LE bytes).
///
/// Bump this when the word layout emitted by [`build_paged_extra_keys`] changes.
#[cfg(not(feature = "test-hooks"))]
const IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1: u64 = u64::from_le_bytes(*b"IMGKEY01");
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1: u64 = u64::from_le_bytes(*b"IMGKEY01");

/// Image preprocessing semantics marker (`PREPR001` in LE bytes).
///
/// Bump this whenever raw-payload decoding, resizing, placeholder expansion, or
/// vision-embedding semantics change in a way that can alter cached K/V state.
/// Keeping it at the image-bearing block-key seam invalidates durable entries
/// across such changes without perturbing text-only keys.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const IMAGE_KV_PREPROCESSING_SEMANTICS_V1: u64 = u64::from_le_bytes(*b"PREPR001");
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const IMAGE_KV_PREPROCESSING_SEMANTICS_V1: u64 = u64::from_le_bytes(*b"PREPR001");

/// Image preprocessing semantics marker for the Metal BF16/FP16 vision fast
/// path (`PREPRMB1` in LE bytes).
///
/// Isolates image-bearing KV and GDN prefix entries produced under
/// `QwenVisionEncoder::metal_bf16_fast_path_active()` from FP32-vision
/// (`PREPR001`) entries across upgrades and rollbacks while leaving pure-text
/// and pre-image blocks byte-identical (empty `extra_keys`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) const IMAGE_KV_PREPROCESSING_SEMANTICS_METAL_BF16_V1: u64 =
    u64::from_le_bytes(*b"PREPRMB1");
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const IMAGE_KV_PREPROCESSING_SEMANTICS_METAL_BF16_V1: u64 = u64::from_le_bytes(*b"PREPRMB1");

/// Stable, collision-resistant identity of one raw image payload.
///
/// Persistent paged-prefix keys carry all 256 bits. The compact `u64` image-set
/// key returned alongside these digests is only for same-process hot lineage.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ImageCacheDigest([u8; 32]);

impl ImageCacheDigest {
    #[cfg(not(feature = "test-hooks"))]
    fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[cfg(not(feature = "test-hooks"))]
    fn extra_key_words(self) -> [u64; 4] {
        self.extra_key_words_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn extra_key_words(self) -> [u64; 4] {
        self.extra_key_words_inner()
    }

    fn extra_key_words_inner(self) -> [u64; 4] {
        let mut words = [0u64; 4];
        for (word, bytes) in words.iter_mut().zip(self.0.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        words
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn from_test_word(word: u64) -> Self {
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&word.to_le_bytes());
        Self(bytes)
    }
}

/// Load-bearing typed error prefix used when `chat_session_continue_sync`
/// rejects an image parameter because images are changing mid-session.
///
/// Wire contract: when the Rust session-continue path detects that the
/// caller is trying to switch the active image set after a session has
/// already been initialized with different images, it returns a
/// `napi::Error` whose message begins with this prefix. The TypeScript
/// session layer pattern-matches the prefix to recognize the condition
/// and trigger an image-change restart (tearing down the old session
/// state and re-entering the `chat_session_start` path).
///
/// Because TS matches on the literal prefix, this constant MUST NOT
/// change without a coordinated update on both sides of the NAPI
/// boundary.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const IMAGE_CHANGE_RESTART_PREFIX: &str = "IMAGE_CHANGE_REQUIRES_SESSION_RESTART:";
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const IMAGE_CHANGE_RESTART_PREFIX: &str = "IMAGE_CHANGE_REQUIRES_SESSION_RESTART:";

/// Candidate-vs-effective prefix decision for a hybrid image prefill.
///
/// Paged K/V and recurrent GDN state form one logical cache entry. A K/V hit is
/// only effective when the matching GDN sidecar was restored; otherwise the
/// caller must restart the adapter cold while retaining the already prepared
/// vision embeddings for a position-zero prefill.
mod vlm_prefix_res_vis {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct VlmPagedPrefixResolution {
        pub candidate_cached_prefix_len: u32,
        pub effective_plan: PagedTurnPlan,
        pub gdn_prefix_already_primed: bool,
        pub downgraded_to_cold: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use vlm_prefix_res_vis::VlmPagedPrefixResolution;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use vlm_prefix_res_vis::VlmPagedPrefixResolution;

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn vlm_prefix_requires_cold_restart(
    candidate_cached_prefix_len: u32,
    gdn_prefix_already_primed: bool,
) -> bool {
    vlm_prefix_requires_cold_restart_inner(candidate_cached_prefix_len, gdn_prefix_already_primed)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn vlm_prefix_requires_cold_restart(
    candidate_cached_prefix_len: u32,
    gdn_prefix_already_primed: bool,
) -> bool {
    vlm_prefix_requires_cold_restart_inner(candidate_cached_prefix_len, gdn_prefix_already_primed)
}

fn vlm_prefix_requires_cold_restart_inner(
    candidate_cached_prefix_len: u32,
    gdn_prefix_already_primed: bool,
) -> bool {
    candidate_cached_prefix_len > 0 && !gdn_prefix_already_primed
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_vlm_paged_prefix(
    candidate_plan: PagedTurnPlan,
    gdn_prefix_already_primed: bool,
    restart_cold: impl FnOnce() -> Result<PagedTurnPlan, String>,
) -> Result<VlmPagedPrefixResolution, String> {
    resolve_vlm_paged_prefix_inner(candidate_plan, gdn_prefix_already_primed, restart_cold)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_vlm_paged_prefix(
    candidate_plan: PagedTurnPlan,
    gdn_prefix_already_primed: bool,
    restart_cold: impl FnOnce() -> Result<PagedTurnPlan, String>,
) -> Result<VlmPagedPrefixResolution, String> {
    resolve_vlm_paged_prefix_inner(candidate_plan, gdn_prefix_already_primed, restart_cold)
}

fn resolve_vlm_paged_prefix_inner(
    candidate_plan: PagedTurnPlan,
    gdn_prefix_already_primed: bool,
    restart_cold: impl FnOnce() -> Result<PagedTurnPlan, String>,
) -> Result<VlmPagedPrefixResolution, String> {
    let downgraded_to_cold = vlm_prefix_requires_cold_restart(
        candidate_plan.cached_prefix_len,
        gdn_prefix_already_primed,
    );
    let effective_plan = if downgraded_to_cold {
        let cold_plan = restart_cold()?;
        if cold_plan.cached_prefix_len != 0 {
            return Err(format!(
                "VLM cold restart retained {} cached token(s)",
                cold_plan.cached_prefix_len
            ));
        }
        cold_plan
    } else {
        candidate_plan
    };

    Ok(VlmPagedPrefixResolution {
        candidate_cached_prefix_len: candidate_plan.cached_prefix_len,
        effective_plan,
        gdn_prefix_already_primed: !downgraded_to_cold && gdn_prefix_already_primed,
        downgraded_to_cold,
    })
}

/// Hash raw image bytes with an explicitly versioned, process-stable digest.
fn hash_image_payload(bytes: &[u8]) -> ImageCacheDigest {
    let mut hasher = Sha256::new();
    hasher.update(IMAGE_PAYLOAD_DIGEST_DOMAIN_V1);
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    ImageCacheDigest(hasher.finalize().into())
}

fn hash_image_payloads<T: AsRef<[u8]>>(all_images: &[T]) -> Vec<ImageCacheDigest> {
    all_images
        .iter()
        .map(|image| hash_image_payload(image.as_ref()))
        .collect()
}

/// Compute a compact hot-lineage key and one stable digest per raw image.
///
/// The returned vector preserves input order and is the identity used by
/// image-aware paged-prefix cache keys. The first tuple field combines that same
/// vector for same-process live-session lineage only. Durable block keys must
/// use the full per-image digests. Each raw image is hashed exactly once.
pub fn compute_image_cache_keys<T: AsRef<[u8]>>(all_images: &[T]) -> (u64, Vec<ImageCacheDigest>) {
    let per_image_digests = hash_image_payloads(all_images);
    (combine_image_hashes(&per_image_digests), per_image_digests)
}

/// Combine image digests into a compact, deterministic hot-lineage key.
///
/// This key is intentionally not used by persistent block identity.
/// Order matters: different orderings of the same images produce different keys.
#[cfg(not(feature = "test-hooks"))]
fn combine_image_hashes(digests: &[ImageCacheDigest]) -> u64 {
    combine_image_hashes_inner(digests)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn combine_image_hashes(digests: &[ImageCacheDigest]) -> u64 {
    combine_image_hashes_inner(digests)
}

fn combine_image_hashes_inner(digests: &[ImageCacheDigest]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(IMAGE_SET_HOT_LINEAGE_DOMAIN_V1);
    hasher.update((digests.len() as u64).to_le_bytes());
    for digest in digests {
        hasher.update(digest.as_bytes());
    }
    let combined: [u8; 32] = hasher.finalize().into();
    u64::from_le_bytes(combined[..8].try_into().unwrap_or_default())
}

/// Compute a combined cache key from raw image bytes.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn compute_image_cache_key(all_images: &[Vec<u8>]) -> u64 {
    compute_image_cache_keys(all_images).0
}

/// Compute a combined cache key from raw image bytes.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn compute_image_cache_key(all_images: &[Vec<u8>]) -> u64 {
    compute_image_cache_keys(all_images).0
}

/// Collapse expanded media-placeholder runs recorded by a cache sidecar back
/// to one logical marker per run.
///
/// Only positions named by `media_token_positions` are collapsed. Repeated
/// occurrences of the same special token outside those positions (for
/// example, model-generated output) remain byte-for-byte unchanged.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn collapse_cached_media_placeholder_runs<'a>(
    tokens: &'a [u32],
    media_token_id: u32,
    media_token_positions: &[(u32, u64)],
) -> Cow<'a, [u32]> {
    collapse_cached_media_placeholder_runs_inner(tokens, media_token_id, media_token_positions)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn collapse_cached_media_placeholder_runs<'a>(
    tokens: &'a [u32],
    media_token_id: u32,
    media_token_positions: &[(u32, u64)],
) -> Cow<'a, [u32]> {
    collapse_cached_media_placeholder_runs_inner(tokens, media_token_id, media_token_positions)
}

fn collapse_cached_media_placeholder_runs_inner<'a>(
    tokens: &'a [u32],
    media_token_id: u32,
    media_token_positions: &[(u32, u64)],
) -> Cow<'a, [u32]> {
    if media_token_positions.is_empty() {
        return Cow::Borrowed(tokens);
    }

    let positions = media_token_positions
        .iter()
        .map(|(position, _)| *position as usize)
        .collect::<std::collections::BTreeSet<_>>();
    let mut collapsed = Vec::with_capacity(tokens.len());
    let mut inside_marked_run = false;
    for (index, &token) in tokens.iter().enumerate() {
        let marked_placeholder = token == media_token_id && positions.contains(&index);
        if marked_placeholder {
            if !inside_marked_run {
                collapsed.push(token);
            }
            inside_marked_run = true;
        } else {
            collapsed.push(token);
            inside_marked_run = false;
        }
    }
    Cow::Owned(collapsed)
}

/// Associate every expanded image-placeholder token with its source digest.
///
/// Qwen-style VLM preprocessing expands each logical image into a known number
/// of placeholder tokens. The counts and digests are both ordered exactly like
/// the raw image list. This helper walks the already-expanded prompt in absolute
/// token order and emits all four digest words at every placeholder position.
/// The flattened `(token_position, digest_word)` representation preserves the
/// existing paged-adapter side-channel type while ensuring persistent block
/// keys receive the complete 256-bit identity.
///
/// The placeholder token id is an argument so this generic cache module does
/// not depend on a Qwen model constant. The mapping rejects ambiguous metadata:
/// there must be one positive token count per image digest, and the total count
/// must exactly equal the number of placeholder ids in `expanded_tokens`.
pub fn map_expanded_image_token_positions(
    expanded_tokens: &[u32],
    image_token_id: u32,
    per_image_token_counts: &[usize],
    per_image_digests: &[ImageCacheDigest],
) -> Result<Vec<(u32, u64)>, String> {
    if per_image_token_counts.len() != per_image_digests.len() {
        return Err(format!(
            "image metadata cardinality mismatch: {} token counts for {} image digests",
            per_image_token_counts.len(),
            per_image_digests.len(),
        ));
    }

    if let Some((image_index, _)) = per_image_token_counts
        .iter()
        .enumerate()
        .find(|(_, count)| **count == 0)
    {
        return Err(format!(
            "image metadata contains zero expanded tokens for image {image_index}",
        ));
    }

    let expected_placeholders = per_image_token_counts
        .iter()
        .try_fold(0usize, |total, &count| total.checked_add(count))
        .ok_or_else(|| "expanded image placeholder count overflow".to_string())?;
    let actual_placeholders = expanded_tokens
        .iter()
        .filter(|&&token| token == image_token_id)
        .count();
    if actual_placeholders != expected_placeholders {
        return Err(format!(
            "expanded image placeholder mismatch: prompt contains {actual_placeholders}, image metadata requires {expected_placeholders}",
        ));
    }

    let ordered_digests = per_image_token_counts
        .iter()
        .copied()
        .zip(per_image_digests.iter().copied())
        .flat_map(|(count, image_digest)| std::iter::repeat_n(image_digest, count));
    expanded_tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| **token == image_token_id)
        .zip(ordered_digests)
        .map(|((token_position, _), image_digest)| {
            let token_position = u32::try_from(token_position).map_err(|_| {
                format!(
                    "expanded image placeholder position {token_position} exceeds the u32 cache-key range",
                )
            })?;
            Ok((token_position, image_digest))
        })
        .collect::<Result<Vec<_>, String>>()
        .map(|positions| {
            positions
                .into_iter()
                .flat_map(|(token_position, image_digest)| {
                    image_digest
                        .extra_key_words()
                        .into_iter()
                        .map(move |word| (token_position, word))
                })
                .collect()
        })
}

/// Build per-block extra_keys for the paged adapter's prefix-cache walk.
///
/// Multimodal cache isolation: when the prompt contains image tokens,
/// the per-block extra_keys ensure that "same prompt + different image"
/// produces a cache miss (preventing stale-image KV reuse). For
/// text-only prompts (`token_image_positions` is empty), every block gets
/// an empty extra_keys vec — bit-equal to passing `&[]` uniformly to the
/// uniform `find_cached_prefix` / `finalize_turn_keep_live` API.
///
/// `total_tokens` is the FULL prompt length (cached prefix + new suffix
/// the request will write). The number of full blocks covered is
/// `total_tokens / block_size`; the trailing partial block (if any) is
/// not registered until full and so gets no entry here.
///
/// `token_image_positions` should be sorted by `token_pos` for stable
/// hashes (the helper preserves input order; reordered inputs would
/// produce different hashes). [`map_expanded_image_token_positions`] produces
/// this sorted form directly for Qwen-style expanded placeholder runs.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn build_paged_extra_keys(
    total_tokens: usize,
    block_size: u32,
    token_image_positions: &[(u32, u64)],
) -> Vec<Vec<u64>> {
    build_paged_extra_keys_impl(
        total_tokens,
        block_size,
        token_image_positions,
        IMAGE_KV_PREPROCESSING_SEMANTICS_V1,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_paged_extra_keys(
    total_tokens: usize,
    block_size: u32,
    token_image_positions: &[(u32, u64)],
) -> Vec<Vec<u64>> {
    build_paged_extra_keys_impl(
        total_tokens,
        block_size,
        token_image_positions,
        IMAGE_KV_PREPROCESSING_SEMANTICS_V1,
    )
}

/// Like [`build_paged_extra_keys`], stamping non-empty image-bearing blocks
/// with `semantics_marker` in the 2-word header
/// `[IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1, semantics_marker]`. Pure-text and
/// pre-image blocks continue to emit `vec![]`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn build_paged_extra_keys_with_semantics(
    total_tokens: usize,
    block_size: u32,
    token_image_positions: &[(u32, u64)],
    semantics_marker: u64,
) -> Vec<Vec<u64>> {
    build_paged_extra_keys_impl(
        total_tokens,
        block_size,
        token_image_positions,
        semantics_marker,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_paged_extra_keys_with_semantics(
    total_tokens: usize,
    block_size: u32,
    token_image_positions: &[(u32, u64)],
    semantics_marker: u64,
) -> Vec<Vec<u64>> {
    build_paged_extra_keys_impl(
        total_tokens,
        block_size,
        token_image_positions,
        semantics_marker,
    )
}

fn build_paged_extra_keys_impl(
    total_tokens: usize,
    block_size: u32,
    token_image_positions: &[(u32, u64)],
    semantics_marker: u64,
) -> Vec<Vec<u64>> {
    let block_size_us = block_size as usize;
    if block_size_us == 0 {
        return Vec::new();
    }
    // Cover every block the request might register (full blocks only).
    // The adapter's per-block API tolerates an over-long vec by indexing
    // only what it needs, so erring high is safe.
    let num_blocks = total_tokens.div_ceil(block_size_us);
    let mut per_block =
        crate::transformer::paged_kv_cache_adapter::compute_per_block_image_extra_keys(
            token_image_positions,
            num_blocks,
            block_size,
        );
    for extra_keys in &mut per_block {
        if !extra_keys.is_empty() {
            extra_keys.insert(0, semantics_marker);
            extra_keys.insert(0, IMAGE_BLOCK_EXTRA_KEYS_FORMAT_V1);
        }
    }
    per_block
}

/// Direct-ownership version of `save_cache_state` for dedicated-thread models.
///
/// Takes `&mut` refs instead of `Arc<RwLock<>>`. Used by Qwen3.5 Dense on
/// its dedicated model thread.
///
/// `drop_last_always` selects the trailing-token policy, which depends on
/// whether the decode driver forwarded the final committed token into the
/// physical cache:
/// - MTP/macro cores: callers pass `drop_last_always = !last_token_in_cache`.
///   The `decode_loop!` macro and the engine's MTP loop do NOT always forward the
///   stop token before checking it — the AR loop skips the forward on its final
///   step (incl. `max_new_tokens == 1`), and the MTP loop's pre-forward seed
///   re-check and Step-A post-check stop on a token that has not yet been
///   forwarded. Those macros write `last_in_cache = false` on exactly those
///   unforwarded-stop arms, so the helper drops the terminal token when it was
///   unforwarded OR the finish reason is `length`; otherwise it is kept.
/// - `true` (generic `run_decode_loop` flow): the shared loop skips the final
///   committed token's forward on EVERY exit kind, so it is never in the
///   physical cache; the trailing token is dropped unconditionally to keep
///   `cached_token_history.len() == physical_cache_len`. Qwen3.5's GDN
///   recurrent state is non-invertible, so (unlike qwen3/gemma4) it cannot
///   materialize the token with an extra forward and must drop it — same
///   contract as lfm2's `save_cache_state`.
#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn save_cache_state_direct<C>(
    reuse_cache: bool,
    has_images: bool,
    generated_tokens: &[u32],
    finish_reason: &str,
    drop_last_always: bool,
    tokens: &[u32],
    expanded_tokens: Option<&[u32]>,
    image_cache_key: u64,
    cached_token_history: &mut Vec<u32>,
    cached_image_key: &mut Option<u64>,
    cached_rope_deltas: &mut Option<i32>,
    caches: &mut Option<Vec<C>>,
) {
    save_cache_state_direct_inner(
        reuse_cache,
        has_images,
        generated_tokens,
        finish_reason,
        drop_last_always,
        tokens,
        expanded_tokens,
        image_cache_key,
        cached_token_history,
        cached_image_key,
        cached_rope_deltas,
        caches,
    );
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn save_cache_state_direct<C>(
    reuse_cache: bool,
    has_images: bool,
    generated_tokens: &[u32],
    finish_reason: &str,
    drop_last_always: bool,
    tokens: &[u32],
    expanded_tokens: Option<&[u32]>,
    image_cache_key: u64,
    cached_token_history: &mut Vec<u32>,
    cached_image_key: &mut Option<u64>,
    cached_rope_deltas: &mut Option<i32>,
    caches: &mut Option<Vec<C>>,
) {
    save_cache_state_direct_inner(
        reuse_cache,
        has_images,
        generated_tokens,
        finish_reason,
        drop_last_always,
        tokens,
        expanded_tokens,
        image_cache_key,
        cached_token_history,
        cached_image_key,
        cached_rope_deltas,
        caches,
    );
}

#[allow(clippy::too_many_arguments)]
fn save_cache_state_direct_inner<C>(
    reuse_cache: bool,
    has_images: bool,
    generated_tokens: &[u32],
    finish_reason: &str,
    drop_last_always: bool,
    tokens: &[u32],
    expanded_tokens: Option<&[u32]>,
    image_cache_key: u64,
    cached_token_history: &mut Vec<u32>,
    cached_image_key: &mut Option<u64>,
    cached_rope_deltas: &mut Option<i32>,
    caches: &mut Option<Vec<C>>,
) {
    if reuse_cache {
        let mut full_history = if has_images {
            expanded_tokens.unwrap_or(tokens).to_vec()
        } else {
            tokens.to_vec()
        };
        let drop_last = drop_last_always || finish_reason == "length";
        let history_tokens = if drop_last && !generated_tokens.is_empty() {
            &generated_tokens[..generated_tokens.len() - 1]
        } else {
            generated_tokens
        };
        full_history.extend_from_slice(history_tokens);
        *cached_token_history = full_history;
        *cached_image_key = if has_images {
            Some(image_cache_key)
        } else {
            None
        };
    } else {
        *caches = None;
        cached_token_history.clear();
        *cached_image_key = None;
        *cached_rope_deltas = None;
    }
}

/// Commit session state after a model-specific text-only suffix continuation.
///
/// A specialized model path may append a text suffix on top of live KV caches
/// without touching the
/// image attention state baked in by the preceding prefill. The "current
/// turn is text-only" signal (`has_images == false`) MUST NOT be conflated
/// with "the session has no image context" — the KV caches still encode
/// every image patch from the earlier `chat_session_start` / VLM prefill,
/// and clearing `cached_image_key` here would make the next cache-prefix
/// verify think the session is pure text and accept a future image-carrying
/// turn via the delta path (which produces garbage because the mrope
/// offset `cached_rope_deltas` is stale for the new image grid).
///
/// This helper is identical to [`save_cache_state_direct`] except that it
/// leaves `cached_image_key` untouched on the `reuse_cache=true` branch.
/// The full-reset `reuse_cache=false` branch still clears everything —
/// same invariant as the prefill helper.
///
/// `drop_last_always` has the same meaning as in [`save_cache_state_direct`]:
/// `true` (generic `run_decode_loop` flow) drops the never-forwarded final
/// token on every exit; the MTP/macro cores pass `!last_token_in_cache`, which
/// drops the terminal token when the macro stopped on an unforwarded token
/// (final-step AR stop, MTP seed / Step-A stop) OR the finish reason is
/// `length`.
#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn save_cache_state_after_delta<C>(
    reuse_cache: bool,
    generated_tokens: &[u32],
    finish_reason: &str,
    drop_last_always: bool,
    save_tokens: &[u32],
    cached_token_history: &mut Vec<u32>,
    cached_image_key: &mut Option<u64>,
    cached_rope_deltas: &mut Option<i32>,
    caches: &mut Option<Vec<C>>,
) {
    save_cache_state_after_delta_inner(
        reuse_cache,
        generated_tokens,
        finish_reason,
        drop_last_always,
        save_tokens,
        cached_token_history,
        cached_image_key,
        cached_rope_deltas,
        caches,
    );
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn save_cache_state_after_delta<C>(
    reuse_cache: bool,
    generated_tokens: &[u32],
    finish_reason: &str,
    drop_last_always: bool,
    save_tokens: &[u32],
    cached_token_history: &mut Vec<u32>,
    cached_image_key: &mut Option<u64>,
    cached_rope_deltas: &mut Option<i32>,
    caches: &mut Option<Vec<C>>,
) {
    save_cache_state_after_delta_inner(
        reuse_cache,
        generated_tokens,
        finish_reason,
        drop_last_always,
        save_tokens,
        cached_token_history,
        cached_image_key,
        cached_rope_deltas,
        caches,
    );
}

#[allow(clippy::too_many_arguments)]
fn save_cache_state_after_delta_inner<C>(
    reuse_cache: bool,
    generated_tokens: &[u32],
    finish_reason: &str,
    drop_last_always: bool,
    save_tokens: &[u32],
    cached_token_history: &mut Vec<u32>,
    cached_image_key: &mut Option<u64>,
    cached_rope_deltas: &mut Option<i32>,
    caches: &mut Option<Vec<C>>,
) {
    if reuse_cache {
        let mut full_history = save_tokens.to_vec();
        let drop_last = drop_last_always || finish_reason == "length";
        let history_tokens = if drop_last && !generated_tokens.is_empty() {
            &generated_tokens[..generated_tokens.len() - 1]
        } else {
            generated_tokens
        };
        full_history.extend_from_slice(history_tokens);
        *cached_token_history = full_history;
        // `cached_image_key` intentionally preserved — see doc comment.
    } else {
        *caches = None;
        cached_token_history.clear();
        *cached_image_key = None;
        *cached_rope_deltas = None;
    }
}

/// Direct-ownership version of `verify_cache_prefix` for dedicated-thread models.
///
/// Takes direct refs instead of `Arc<RwLock<>>`. Used by Qwen3.5 Dense on
/// its dedicated model thread.
///
/// # Return-value invariant (load-bearing)
///
/// This helper returns **either `0` (cache miss — caller MUST reset caches
/// before prefill) or `cached.len()` (exact-append hit — the new prompt
/// strictly extends the cached history)**. It **never** returns an
/// intermediate value such as "the first K tokens match, rewind to K".
///
/// That all-or-nothing contract is what makes it safe to drive Qwen3.5's
/// **hybrid linear + attention stack**. The Gated Delta Net (GDN) layers
/// carry a *recurrent* state (`conv_state`, `recurrent_state` in
/// [`crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache::Linear`]) that folds every
/// absorbed token irreversibly into its hidden state — unlike a standard
/// KV cache, a GDN cache **cannot be trimmed or rewound mid-sequence**
/// without corrupting the representation. A non-zero return from this
/// function therefore always means "the incoming tokens are a *pure append*
/// on top of the cached state; continue decoding from the current live
/// caches". No mid-sequence rewind ever happens.
///
/// Any future modification that would relax this contract (e.g. returning
/// a prefix count less than `cached.len()`) MUST simultaneously ensure the
/// caller either (a) restricts the relaxation to pure-KVCache models or
/// (b) introduces GDN-state checkpointing to enable mid-sequence rewinds.
/// Neither has been done — the invariant here is the sole reason it is
/// safe for Qwen3.5 Dense and MoE to run `reset_caches_sync()` only in
/// the `cached_prefix_len == 0` (miss) branch of the session turn core
/// rather than unconditionally on the session-start path.
///
/// ## Sanctioned exception (pure-KV only): qwen3 flat exact-match rewind
///
/// One family-side relaxation under clause (a) is on the books: qwen3's
/// FLAT path (a pure standard-KV stack with an explicit `cache_idx`
/// write pointer) handles the exact-match corner by rewinding one slot
/// and re-forwarding the last token ("Zero delta — re-run last token"
/// in `models/qwen3/model.rs`). Its `ChatBackend::verify_cache_prefix`
/// impl MAY therefore return `cached.len() - 1` on an exact match —
/// see the trait rustdoc in [`crate::engine::backend`] for the exact
/// shape. This helper itself stays all-or-nothing; the exception lives
/// only in that family impl, and is forbidden for any cache with
/// recurrent (GDN / conv) state.
#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn verify_cache_prefix_direct(
    reuse_cache: bool,
    has_images: bool,
    tokens: &[u32],
    tokens_for_matching: &[u32],
    image_cache_key: u64,
    cached_token_history: &[u32],
    cached_image_key: &Option<u64>,
    has_caches: bool,
) -> usize {
    verify_cache_prefix_direct_inner(
        reuse_cache,
        has_images,
        tokens,
        tokens_for_matching,
        image_cache_key,
        cached_token_history,
        cached_image_key,
        has_caches,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn verify_cache_prefix_direct(
    reuse_cache: bool,
    has_images: bool,
    tokens: &[u32],
    tokens_for_matching: &[u32],
    image_cache_key: u64,
    cached_token_history: &[u32],
    cached_image_key: &Option<u64>,
    has_caches: bool,
) -> usize {
    verify_cache_prefix_direct_inner(
        reuse_cache,
        has_images,
        tokens,
        tokens_for_matching,
        image_cache_key,
        cached_token_history,
        cached_image_key,
        has_caches,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_cache_prefix_direct_inner(
    reuse_cache: bool,
    has_images: bool,
    tokens: &[u32],
    tokens_for_matching: &[u32],
    image_cache_key: u64,
    cached_token_history: &[u32],
    cached_image_key: &Option<u64>,
    has_caches: bool,
) -> usize {
    if !reuse_cache {
        return 0;
    }
    let cached = cached_token_history;
    if has_images {
        if let Some(cached_key) = *cached_image_key
            && cached_key == image_cache_key
            && !cached.is_empty()
            && tokens_for_matching.len() >= cached.len()
            && tokens_for_matching[..cached.len()] == cached[..]
            && has_caches
        {
            return cached.len();
        }
        0
    } else if !cached.is_empty()
        && tokens.len() >= cached.len()
        && tokens[..cached.len()] == cached[..]
        && has_caches
    {
        cached.len()
    } else {
        0
    }
}
