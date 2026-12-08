//! Gemma4's sliding-window state as a cold-tier [`ColdSidecar`].
//!
//! # Why gemma4 needs one at all
//!
//! Gemma4 is a HYBRID: `Gemma4Inner` sizes its paged pool over the PHYSICAL
//! FULL-ATTENTION layers only (`physical_full_attention_layer_count`, and the
//! `num_layers` it feeds into `PagedAttentionConfig`). The interleaved sliding
//! layers keep their K/V in a per-layer [`RotatingKVCache`] that the pool never
//! sees. A restored paged prefix therefore reconstructs only part of the model
//! state, and the missing half has to come from somewhere: today it is
//! RECOMPUTED by `run_sliding_only_prefill`, which re-runs the decoder over the
//! whole reused prefix. This sidecar persists it instead.
//!
//! # The payload
//!
//! One [`RotatingKVCacheSnapshot`] per PHYSICAL sliding layer — `keys` in slot
//! 0, `values` in slot 1, layer-major in decoder order. "Physical" is
//! load-bearing: a `SharedOnSliding` KV-shared alias consumes its anchor's
//! stash and never advances a slot of its own (see
//! `gemma4_sliding_caches_ready_at`), so it holds no state. Counting aliases in
//! `num_layers` would shift every later layer's tensors by the alias count and
//! restore plausible-looking garbage rather than fail.
//!
//! # Why a boundary below one window is still a real state
//!
//! A rotating cache holds `min(offset, window)` tokens, so its payload length
//! is constant only once `offset >= window`. That is a PAYLOAD-FORMAT fact,
//! not a hit rule, and the two must not be conflated: a 512-row snapshot at
//! offset 512 with `max_size` 1024 is a first-class PRE-WRAP state.
//! `RotatingKVCache::restore_snapshot` hard-checks
//! `cached_tokens == expected_cached_tokens(offset, max_size)`, and 512 is
//! exactly what that returns — it is neither a truncation nor a pad, and
//! padding is still not an escape hatch (a full-window payload at offset 512
//! would be rejected).
//!
//! So the layout is boundary-invariant in SHAPE RULE, not in byte count:
//! [`ColdSidecarPolicy::new_boundary_scaled`] declares the token axis as the
//! one that follows the boundary, and `expected_at` stamps
//! `dims[2] = min(boundary, window)` with `bytes_per_tensor` scaled to match.
//! [`layout_at`] derives the identical value on the capture side, so
//! `load_sidecar`'s layout-equality check still compares two independently
//! computed layouts. At and above the window the rule is the IDENTITY, so
//! every sidecar written before the axis existed still loads — no fingerprint
//! or on-disk format change.
//!
//! Refusing sub-window boundaries is what made this sidecar INERT: gemma4's
//! real window is 1024 and typical chat prompts are shorter, so
//! `ColdTierWalk::deepest_backed_boundary` found nothing to back and the whole
//! restore aborted while capture still wrote K/V blocks nobody could read
//! back. Zero remains unrepresentable in both directions —
//! `ColdSidecar::validate` refuses a zero boundary and `restore_snapshot`
//! refuses a zero-row cache — and that stays the fail-closed floor: below it
//! the walk reconciles down and recomputes.
//!
//! # Why the chain key, not a window-local key
//!
//! A sliding layer's K/V at position `i` is projected from a hidden state that
//! has already passed through the interleaved FULL-attention layers, which
//! attend to the ENTIRE prefix. The state at a boundary is therefore NOT a
//! function of the last `window` tokens, and two prompts agreeing only on their
//! last `window` tokens must never share a sidecar. The parent-linked chain
//! from block 0 that `ColdTierWalk::deepest_backed_boundary` builds is exactly
//! the right identity — the same per-block `extra_keys` (image-aware) and
//! `cache_salt` as the K/V chain, under the `SlidingWindow` domain tag.

use mlx_paged_attn::{ColdGroup, ColdSidecarLayout, ColdSidecarPolicy};
use napi::bindgen_prelude::*;

use crate::array::DType;
use crate::array::MxArray;
use crate::transformer::rotating_kv_cache::RotatingKVCacheSnapshot;

use super::config::Gemma4Config;

/// `keys` then `values`. Sliding layers never share K with V —
/// `attention.rs` gates `k_is_v` on `is_global`, so the count is fixed at 2.
pub const TENSORS_PER_LAYER: u32 = 2;

/// The one element type this sidecar is written and read in. The snapshot type
/// promises no dtype (see `gemma4_sliding_checkpoint_estimated_bytes`, which
/// budgets 4 bytes/elem for exactly that reason), so an f32 sliding cache must
/// SKIP capture rather than write f32 bytes under a bf16 label. `load_sidecar`
/// compares the whole layout, so a mismatch on the read side is already a miss.
pub const SIDECAR_DTYPE: &str = "BFloat16";

/// Geometry of gemma4's out-of-pool sliding state, derived once from the
/// config. Every field is boundary-invariant, which is what lets it back a
/// [`ColdSidecarPolicy`]; the one thing a boundary moves is how many of the
/// window's token rows a payload actually carries (see [`payload_tokens`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlidingSidecarGeometry {
    /// `config.sliding_window` — the rotating cache's `max_size`, and the
    /// CEILING on the token count a payload carries.
    pub window: u32,
    /// Count of PHYSICAL sliding layers: `is_sliding_layer && !is_kv_shared_layer`.
    pub physical_layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

impl SlidingSidecarGeometry {
    /// `[batch, kv_heads, tokens, head_dim]` — the shape
    /// `RotatingKVCache::restore_snapshot` validates against, with `batch`
    /// pinned to 1 (the adapter is scoped to one request at a time). The
    /// TOKEN axis is index 2, which is the axis
    /// [`ColdSidecarPolicy::new_boundary_scaled`] is told to scale.
    pub fn dims(&self, tokens: u32) -> Vec<u32> {
        vec![1, self.kv_heads, tokens, self.head_dim]
    }

    pub fn bytes_per_tensor(&self, tokens: u32) -> Option<usize> {
        self.elements_per_tensor(tokens)?
            .checked_mul(std::mem::size_of::<u16>())
    }

    /// Elements per state tensor, i.e. the `to_uint16_native` length a capture
    /// must produce and a restore must consume.
    fn elements_per_tensor(&self, tokens: u32) -> Option<usize> {
        (self.kv_heads as usize)
            .checked_mul(tokens as usize)?
            .checked_mul(self.head_dim as usize)
    }

    /// Geometry bytes folded into the cold-tier fingerprint.
    ///
    /// [`crate::cold_tier::ColdTierGeometry`] describes the POOL, which for
    /// gemma4 covers only the full-attention layers — two configs with the same
    /// full-attention pool but a different `sliding_window` or a different
    /// `layer_types` split would produce the same pool geometry. The serialized
    /// `Gemma4Config` blob already carries those fields, but binding them
    /// explicitly makes the sidecar's identity independent of that blob's
    /// serde surface ever changing.
    pub fn fingerprint_component(&self) -> Vec<u8> {
        format!(
            "gemma4-sliding-sidecar:v1:window={}:layers={}:kv_heads={}:head_dim={}:dtype={}:tensors={}",
            self.window,
            self.physical_layers,
            self.kv_heads,
            self.head_dim,
            SIDECAR_DTYPE,
            TENSORS_PER_LAYER,
        )
        .into_bytes()
    }
}

/// Decoder indices of the layers that OWN sliding state, in order. The
/// `layer * TENSORS_PER_LAYER + slot` ordering of the payload is stated in
/// terms of this vector's positions.
pub fn physical_sliding_layers(config: &Gemma4Config) -> Vec<usize> {
    (0..config.num_hidden_layers.max(0) as usize)
        .filter(|&i| config.is_sliding_layer(i) && !config.is_kv_shared_layer(i))
        .collect()
}

/// Derive the sidecar geometry, or `None` when this checkpoint has no
/// out-of-pool sliding state to persist (an all-global `layer_types`, or a
/// nonsensical window/head geometry). `None` means "install no policy": the
/// family then behaves exactly as it did before sidecars existed.
pub fn geometry(config: &Gemma4Config) -> Option<SlidingSidecarGeometry> {
    let physical_layers = u32::try_from(physical_sliding_layers(config).len()).ok()?;
    if physical_layers == 0 {
        return None;
    }
    let window = u32::try_from(config.sliding_window).ok()?;
    let kv_heads = u32::try_from(config.effective_kv_heads(false)).ok()?;
    let head_dim = u32::try_from(config.effective_head_dim(false)).ok()?;
    if window == 0 || kv_heads == 0 || head_dim == 0 {
        return None;
    }
    let geo = SlidingSidecarGeometry {
        window,
        physical_layers,
        kv_heads,
        head_dim,
    };
    // A geometry whose LARGEST payload cannot be sized is not persistable at
    // all; every sub-window payload is a fraction of it.
    geo.bytes_per_tensor(window)?;
    Some(geo)
}

/// Token rows a sidecar anchored at `boundary_tokens` carries: exactly what a
/// live `RotatingKVCache` holds there
/// (`RotatingKVCache::expected_cached_tokens` = `min(offset, max_size)`).
///
/// Total, and deliberately the SAME `min` [`ColdSidecarPolicy::expected_at`]
/// applies to its scaled axis — including at `boundary_tokens == 0`, where
/// both yield zero rows. The policy template is built by [`template_layout`]
/// rather than by passing 0 here, so that the read and capture sides never
/// disagree about what 0 means.
pub fn payload_tokens(geo: &SlidingSidecarGeometry, boundary_tokens: u32) -> u32 {
    boundary_tokens.min(geo.window)
}

/// The layout a sidecar anchored at `boundary_tokens` must have. `boundary` is
/// stamped by [`ColdSidecarPolicy::expected_at`] on the read side; the capture
/// side builds the same value here so the two compare equal.
///
/// The token axis and `bytes_per_tensor` both come from [`payload_tokens`],
/// which restates the same `min(boundary, extent)` rule the policy's scaled
/// axis applies. The two are derived independently and must agree — that is
/// what makes `load_sidecar`'s layout-equality check worth anything, and it is
/// pinned by `policy_expected_at_matches_layout_at_on_every_candidate_boundary`.
pub fn layout_at(geo: &SlidingSidecarGeometry, boundary_tokens: u32) -> ColdSidecarLayout {
    layout_carrying(geo, boundary_tokens, payload_tokens(geo, boundary_tokens))
}

/// The geometry template [`policy`] declares a boundary-scaled axis on: a
/// FULL-window payload labelled `boundary_tokens: 0`.
///
/// Not `layout_at(geo, 0)`. [`ColdSidecarPolicy::new_boundary_scaled`] clamps
/// every scaled extent against the template's own, so a zero-row template
/// would freeze the token axis at zero and scale every real boundary to
/// nothing — and `validate_geometry` would reject it first. The label stays 0
/// because the policy is boundary-invariant and `expected_at` overwrites it.
pub fn template_layout(geo: &SlidingSidecarGeometry) -> ColdSidecarLayout {
    layout_carrying(geo, 0, geo.window)
}

/// Shared constructor: a layout LABELLED `boundary_tokens` that physically
/// carries `tokens` rows. The two differ only for [`template_layout`].
fn layout_carrying(
    geo: &SlidingSidecarGeometry,
    boundary_tokens: u32,
    tokens: u32,
) -> ColdSidecarLayout {
    ColdSidecarLayout {
        group: ColdGroup::SlidingWindow,
        boundary_tokens,
        num_layers: geo.physical_layers,
        tensors_per_layer: TENSORS_PER_LAYER,
        dtype: SIDECAR_DTYPE.to_string(),
        dims: geo.dims(tokens),
        // The full-window `bytes_per_tensor` is checked non-`None` by
        // `geometry`, and `tokens <= window`, so this cannot overflow either.
        bytes_per_tensor: geo.bytes_per_tensor(tokens).unwrap_or(0),
    }
}

/// Build the reconcile-down policy for this config, or `None` when there is no
/// sliding state to back (see [`geometry`]).
///
/// The template is [`template_layout`] — a FULL-window payload — with axis 2
/// (the token axis of `[1, kv_heads, window, head_dim]`) declared
/// boundary-scaled, so `expected_at(b)` reproduces `layout_at(&geo, b)` for
/// every `b > 0`.
pub fn policy(config: &Gemma4Config) -> Option<ColdSidecarPolicy> {
    let geo = geometry(config)?;
    policy_for_geometry(&geo)
}

/// Build the same exact-boundary policy for another hybrid family using this
/// codec. Keeping the constructor beside the codec prevents its template from
/// drifting from [`layout_at`].
pub fn policy_for_geometry(geo: &SlidingSidecarGeometry) -> Option<ColdSidecarPolicy> {
    ColdSidecarPolicy::new_boundary_scaled(template_layout(geo), 2).ok()
}

/// Encode the live K/V suffix read from a paged sliding-group adapter.
/// Arrays are layer-major and shaped `[1, kv_heads, live_tokens, head_dim]`.
pub(crate) fn encode_layer_kv(
    geo: &SlidingSidecarGeometry,
    layer_kv: &[(MxArray, MxArray)],
    boundary_tokens: u32,
) -> Result<Option<Vec<Vec<u8>>>> {
    if layer_kv.len() != geo.physical_layers as usize || boundary_tokens == 0 {
        return Ok(None);
    }
    let cached = payload_tokens(geo, boundary_tokens);
    let Some(elements) = geo.elements_per_tensor(cached) else {
        return Ok(None);
    };
    let expected_shape = [
        1i64,
        geo.kv_heads as i64,
        cached as i64,
        geo.head_dim as i64,
    ];
    let mut tensors = Vec::with_capacity(layer_kv.len() * TENSORS_PER_LAYER as usize);
    for (keys, values) in layer_kv {
        for array in [keys, values] {
            if array.dtype()? != DType::BFloat16
                || array.shape()?.as_ref() != expected_shape.as_slice()
            {
                return Ok(None);
            }
            let raw = array.to_uint16_native()?;
            if raw.len() != elements {
                return Ok(None);
            }
            tensors.push(
                raw.into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
        }
    }
    Ok(Some(tensors))
}

/// Decode a validated sidecar into the exact arrays consumed by
/// `PagedKVCacheAdapter::restore_sliding_prefix_for`.
pub(crate) fn decode_layer_kv(
    geo: &SlidingSidecarGeometry,
    tensors: &[Vec<u8>],
    boundary_tokens: u32,
) -> Result<Option<Vec<(MxArray, MxArray)>>> {
    if boundary_tokens == 0
        || tensors.len() != geo.physical_layers as usize * TENSORS_PER_LAYER as usize
    {
        return Ok(None);
    }
    let cached = payload_tokens(geo, boundary_tokens);
    let Some(elements) = geo.elements_per_tensor(cached) else {
        return Ok(None);
    };
    let shape = [
        1i64,
        geo.kv_heads as i64,
        cached as i64,
        geo.head_dim as i64,
    ];
    let mut layer_kv = Vec::with_capacity(geo.physical_layers as usize);
    for pair in tensors.as_chunks::<{ TENSORS_PER_LAYER as usize }>().0 {
        let mut arrays = Vec::with_capacity(TENSORS_PER_LAYER as usize);
        for bytes in pair {
            if bytes.len() != elements * std::mem::size_of::<u16>() {
                return Ok(None);
            }
            let raw = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| u16::from_le_bytes(*bytes))
                .collect::<Vec<_>>();
            arrays.push(MxArray::from_bfloat16(&raw, &shape)?);
        }
        let mut arrays = arrays.into_iter();
        let Some(keys) = arrays.next() else {
            return Ok(None);
        };
        let Some(values) = arrays.next() else {
            return Ok(None);
        };
        if arrays.next().is_some() {
            return Ok(None);
        }
        layer_kv.push((keys, values));
    }
    Ok(Some(layer_kv))
}

/// Serialize the in-memory snapshots for one boundary into the layer-major
/// tensor payload.
///
/// `snapshots` is indexed by DECODER layer (length `num_hidden_layers`, `None`
/// at global and KV-shared slots), exactly as `snapshot_gemma4_sliding_caches`
/// produces it.
///
/// Returns `Ok(None)` — a graceful skip, never an error — when the state does
/// not match the layout this boundary implies: a missing physical layer, a
/// wrong offset, a non-bf16 element type, or a shape that is not
/// `[1, kv_heads, min(boundary, window), head_dim]`. Skipping is the
/// fail-closed direction: writing bytes that do not match the label would
/// produce a sidecar that restores wrong state instead of missing.
///
/// The caller must have materialized the snapshots first
/// (`materialize_gemma4_sliding_snapshots` = `copy()` + `eval_arrays`); the
/// `copy` is mandatory because `temporal_order` can hand back a clone that
/// ALIASES live storage which the single-token update path rewrites in place.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn encode_tensors(
    config: &Gemma4Config,
    geo: &SlidingSidecarGeometry,
    snapshots: &[Option<RotatingKVCacheSnapshot>],
    boundary_tokens: u32,
) -> Result<Option<Vec<Vec<u8>>>> {
    let layers = physical_sliding_layers(config);
    if layers.len() != geo.physical_layers as usize
        || snapshots.len() != config.num_hidden_layers.max(0) as usize
    {
        return Ok(None);
    }
    let cached = payload_tokens(geo, boundary_tokens);
    let Some(elements) = geo.elements_per_tensor(cached) else {
        return Ok(None);
    };
    let expected_shape = [
        1i64,
        geo.kv_heads as i64,
        cached as i64,
        geo.head_dim as i64,
    ];

    let mut tensors = Vec::with_capacity(layers.len() * TENSORS_PER_LAYER as usize);
    for &layer_idx in &layers {
        let Some(Some(snapshot)) = snapshots.get(layer_idx) else {
            return Ok(None);
        };
        // The rotating cache's own invariants, restated against the geometry
        // this boundary's layout promises. `restore_snapshot` re-derives
        // `cached_tokens` from `offset`/`max_size` as `min(offset, max_size)`,
        // which is precisely `cached`, so these must agree here or the restored
        // cache would be rejected later — after 100s of MiB were written. The
        // `offset` check stays exact: only `cached_tokens` saturates.
        if snapshot.offset != boundary_tokens as i32
            || snapshot.max_size != geo.window as i32
            || snapshot.keep != 0
            || snapshot.cached_tokens != cached as i32
        {
            return Ok(None);
        }
        for array in [&snapshot.keys, &snapshot.values] {
            // FAIL CLOSED on dtype: reinterpreting f32 storage as bf16 would
            // be silent corruption, so refuse to capture at all.
            if array.dtype()? != DType::BFloat16 {
                return Ok(None);
            }
            if array.shape()?.as_ref() != expected_shape.as_slice() {
                return Ok(None);
            }
            let raw = array.to_uint16_native()?;
            if raw.len() != elements {
                return Ok(None);
            }
            let mut bytes = Vec::with_capacity(elements * std::mem::size_of::<u16>());
            for value in raw {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            tensors.push(bytes);
        }
    }
    Ok(Some(tensors))
}

/// Rebuild the per-decoder-layer snapshot vector from a validated sidecar
/// payload, ready for `restore_gemma4_sliding_caches`.
///
/// `tensors` must already have passed [`mlx_paged_attn::ColdSidecar`]
/// validation (tensor count and per-tensor byte length pinned by the layout);
/// this re-checks anyway so a contract slip is a graceful `None` rather than a
/// panic or a wrong-shaped array. Alias (KV-shared) and global slots are left
/// `None`, matching what `restore_gemma4_sliding_caches` expects.
pub fn decode_snapshots(
    config: &Gemma4Config,
    geo: &SlidingSidecarGeometry,
    tensors: &[Vec<u8>],
    boundary_tokens: u32,
) -> Result<Option<Vec<Option<RotatingKVCacheSnapshot>>>> {
    let layers = physical_sliding_layers(config);
    if layers.len() != geo.physical_layers as usize
        || tensors.len() != layers.len() * TENSORS_PER_LAYER as usize
    {
        return Ok(None);
    }
    // Boundary 0 carries no rows and is not a candidate — `ColdSidecar`
    // refuses to store one, so reaching here means a caller invented the boundary. Refuse
    // before building zero-length arrays and handing back an "empty state"
    // that would look like a successful restore of nothing.
    if boundary_tokens == 0 {
        return Ok(None);
    }
    // A payload carries `min(offset, window)` rows — exactly the count
    // `restore_snapshot` re-derives from `offset`/`max_size` — so the byte
    // length below is what separates a sub-window sidecar from a full-window
    // one recorded at the same boundary. A payload whose length disagrees is a
    // miss, never a reshape.
    let cached = payload_tokens(geo, boundary_tokens);
    let Some(elements) = geo.elements_per_tensor(cached) else {
        return Ok(None);
    };
    let shape = [
        1i64,
        geo.kv_heads as i64,
        cached as i64,
        geo.head_dim as i64,
    ];

    let mut snapshots: Vec<Option<RotatingKVCacheSnapshot>> = (0..config.num_hidden_layers.max(0)
        as usize)
        .map(|_| None)
        .collect();
    for (ordinal, &layer_idx) in layers.iter().enumerate() {
        let mut arrays = Vec::with_capacity(TENSORS_PER_LAYER as usize);
        for slot in 0..TENSORS_PER_LAYER as usize {
            let Some(bytes) = tensors.get(ordinal * TENSORS_PER_LAYER as usize + slot) else {
                return Ok(None);
            };
            if bytes.len() != elements * std::mem::size_of::<u16>() {
                return Ok(None);
            }
            let raw: Vec<u16> = bytes
                .as_chunks::<{ std::mem::size_of::<u16>() }>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            arrays.push(MxArray::from_bfloat16(&raw, &shape)?);
        }
        let (Some(values), Some(keys)) = (arrays.pop(), arrays.pop()) else {
            return Ok(None);
        };
        let Some(slot) = snapshots.get_mut(layer_idx) else {
            return Ok(None);
        };
        *slot = Some(RotatingKVCacheSnapshot {
            keys,
            values,
            offset: boundary_tokens as i32,
            max_size: geo.window as i32,
            // `Gemma4LayerCache::new_sliding` always builds
            // `RotatingKVCache::new(window, None)`, so `keep` is 0 and
            // `restore_snapshot` rejects any other value.
            keep: 0,
            cached_tokens: cached as i32,
        });
    }
    Ok(Some(snapshots))
}
