//! Bytes of the disk tier: a KV block of the indexed trunk layers, a stored
//! state, and an MTP segment.
//!
//! ```text
//! block, per indexed layer   keys   = latent cols 0..half of rows 32i..32i+32, f16 native
//!                            values = latent cols half..2·half of those rows ‖ pooled keys of their groups
//!                            the pool page's blobs (`read_block_all_layers`), from either source
//! state                      header (magic, format, row, per layer kind + len, draft rows)
//!                            then every array's dtype and shape, then their bytes: one fixed span
//! segment                    header, K/V [32, row] f16, pooled keys [32 / kpool, d] f16
//! ```
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::sync::Arc;

use mlx_paged_attn::{ColdCacheLayout, ColdLayerBlock};
use napi::Result;

use super::cache::{WINDOW_SLACK, WindowRingSnapshot};
use super::config::{Attn, HyV4FlashConfig};
use super::indexer::{IndexerGeometry, TokTail};
use super::paged::{BLOCK, PAGE_DTYPE, PageGeometry};
use super::prefill::BLOCK_ROWS;
use super::prefix_state::{DraftState, OpenRows, PrefixState, Segment, StateLayer};
use crate::array::{DType, MxArray};
use crate::disk_tier::binary_codec::{
    DTYPE_F16, DTYPE_F32, RawArray, Reader, Sink, Span, Writer, copy_arrays_d2h_batch_cuda,
};

const STATE_MAGIC: &[u8; 4] = b"HY4S";
const SEGMENT_MAGIC: &[u8; 4] = b"HY4G";
/// Payload format of a state and a segment object (v3 adds bounded `TokTail::recent_group_pos` alongside multimodal media metadata + `open_pos`).
pub const FORMAT: u32 = 3;

/// The cold layout of one block of the pool `g` describes.
pub fn block_layout(g: &PageGeometry) -> ColdCacheLayout {
    let plane = BLOCK as usize * g.half as usize * 2;
    ColdCacheLayout {
        block_size: BLOCK,
        num_layers: g.layers,
        num_kv_heads: 1,
        head_size: g.half,
        cache_dtype: format!("{PAGE_DTYPE:?}"),
        key_bytes_per_layer: plane,
        value_bytes_per_layer: plane + g.index_rows as usize * g.index_dim as usize * 2,
    }
}

/// One layer's page blobs from the f16 bits of a block's latent rows
/// `latent [32, 2·half]` and its pooled keys `pooled [index_rows, d]`.
pub fn split_block(latent: &[u16], pooled: &[u16], half: usize) -> ColdLayerBlock {
    let rows = latent.len() / (2 * half).max(1);
    let mut keys = Vec::with_capacity(rows * half * 2);
    let mut values = Vec::with_capacity(rows * half * 2 + pooled.len() * 2);
    for row in latent.chunks_exact(2 * half) {
        for &v in &row[..half] {
            keys.extend_from_slice(&v.to_ne_bytes());
        }
        for &v in &row[half..] {
            values.extend_from_slice(&v.to_ne_bytes());
        }
    }
    for &v in pooled {
        values.extend_from_slice(&v.to_ne_bytes());
    }
    ColdLayerBlock { keys, values }
}

/// The inverse of [`split_block`]: `(latent, pooled)` f16 bits of a block
/// of `g`; `None` when the blobs are not of its sizes.
pub fn join_block(layer: &ColdLayerBlock, g: &PageGeometry) -> Option<(Vec<u16>, Vec<u16>)> {
    let half = g.half as usize;
    let plane = BLOCK as usize * half * 2;
    let index = g.index_rows as usize * g.index_dim as usize * 2;
    if layer.keys.len() != plane || layer.values.len() != plane + index {
        return None;
    }
    let bits = |b: &[u8]| -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes(*c))
            .collect()
    };
    let (k, v) = (bits(&layer.keys), bits(&layer.values[..plane]));
    let mut latent = Vec::with_capacity(BLOCK as usize * 2 * half);
    for (kr, vr) in k.chunks_exact(half).zip(v.chunks_exact(half)) {
        latent.extend_from_slice(kr);
        latent.extend_from_slice(vr);
    }
    Some((latent, bits(&layer.values[plane..])))
}

/// What one trunk layer of a state is.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerShape {
    Window { window: usize, width: i64 },
    Tail(IndexerGeometry),
}

/// The shape of a load's states: its trunk layers and, with the MTP layer,
/// the draft's indexer, K/V width and seed width.
#[derive(Debug, Clone, PartialEq)]
pub struct StateShape {
    pub layers: Vec<LayerShape>,
    pub draft: Option<DraftShape>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DraftShape {
    pub index: IndexerGeometry,
    pub width: i64,
    pub dim: i64,
}

impl DraftShape {
    /// Exact encoded byte length of one valid `HY4G` MTP draft segment for `self`.
    pub fn segment_encoded_bytes(&self) -> u64 {
        let per = BLOCK_ROWS / self.index.kpool.max(1);
        // Header: magic (4) + format (4) + rows (8) + array count (4) +
        // 2 * 2D array descriptors (present + code + ndim + 2 * u64 = 19 bytes each).
        let header = 4 + 4 + 8 + 4 + 2 * (3 + 2 * 8);
        let data = BLOCK_ROWS * self.width as usize * 2 + per * self.index.head_dim * 2;
        (header + data) as u64
    }
}

impl StateShape {
    /// The states of `cfg`'s trunk, with the MTP layer's draft when `mtp`.
    pub fn of(cfg: &HyV4FlashConfig, mtp: bool) -> Result<Self> {
        let width = cfg.mla.kv_row() as i64;
        let layers = cfg
            .trunk()
            .iter()
            .enumerate()
            .map(|(l, lc)| match lc.attn {
                Attn::Sliding => Ok(LayerShape::Window {
                    window: cfg.window,
                    width,
                }),
                Attn::Indexed => IndexerGeometry::of(cfg, l).map(LayerShape::Tail),
            })
            .collect::<Result<Vec<_>>>()?;
        let draft = if mtp {
            Some(DraftShape {
                index: IndexerGeometry::of(cfg, cfg.n_layers)?,
                width,
                dim: cfg.dim as i64,
            })
        } else {
            None
        };
        Ok(Self { layers, draft })
    }

    /// The bytes one state record spans: room for the most rows any
    /// state of this shape holds (including media header + per-layer open_pos
    /// and bounded `recent_group_pos`).
    pub fn span_bytes(&self) -> u64 {
        let arrays = self.layers.len() + if self.draft.is_some() { 4 } else { 0 };
        let media_header = 1 + 8 + 8 + 4 + super::media::MAX_MEDIA_DIGESTS * 32;
        let mut bytes = 64 + media_header + self.layers.len() * (9 + 25) + arrays * (3 + 2 * 8);
        for l in &self.layers {
            bytes += match l {
                LayerShape::Window { window, width } => {
                    (window + WINDOW_SLACK) * *width as usize * 2
                }
                LayerShape::Tail(g) => {
                    let recent_hdr = 4 + super::indexer::max_recent_group_pos(g) * 32;
                    recent_hdr + tail_keep(g) * g.head_dim * 4
                }
            };
        }
        if let Some(d) = &self.draft {
            let open = BLOCK_ROWS - 1;
            bytes += open * d.width as usize * 2
                + open / d.index.kpool.max(1) * d.index.head_dim * 2
                + tail_keep(&d.index) * d.index.head_dim * 4
                + d.dim as usize * 4;
        }
        bytes as u64
    }

    /// The bytes one trunk-only (no MTP draft) state record spans: used for
    /// multimodal checkpoints which persist `draft: None` and 0 draft segments
    /// even when native MTP is loaded.
    pub fn trunk_span_bytes(&self) -> u64 {
        let arrays = self.layers.len();
        let media_header = 1 + 8 + 8 + 4 + super::media::MAX_MEDIA_DIGESTS * 32;
        let mut bytes = 64 + media_header + self.layers.len() * (9 + 25) + arrays * (3 + 2 * 8);
        for l in &self.layers {
            bytes += match l {
                LayerShape::Window { window, width } => {
                    (window + WINDOW_SLACK) * *width as usize * 2
                }
                LayerShape::Tail(g) => {
                    let recent_hdr = 4 + super::indexer::max_recent_group_pos(g) * 32;
                    recent_hdr + tail_keep(g) * g.head_dim * 4
                }
            };
        }
        bytes as u64
    }

    /// Resident RAM bytes a decoded state at `row` holds: its fixed state
    /// span plus all whole MTP draft segments when `draft` is present.
    pub fn resident_bytes_at(&self, row: usize) -> u64 {
        let segments = self.draft.as_ref().map_or(0, |d| {
            let per = BLOCK_ROWS / d.index.kpool.max(1);
            let segment_bytes =
                (BLOCK_ROWS * d.width as usize * 2 + per * d.index.head_dim * 2) as u64;
            super::persist::segments_at(row) as u64 * segment_bytes
        });
        self.span_bytes().saturating_add(segments)
    }

    /// Resident RAM bytes a decoded state at `row` holds, taking media
    /// classification into account: multimodal checkpoints omit native MTP
    /// draft open rows, tail, seed, and segments.
    pub fn resident_bytes_for(&self, row: usize, is_media: bool) -> u64 {
        if is_media {
            self.trunk_span_bytes()
        } else {
            self.resident_bytes_at(row)
        }
    }
}

/// Most `tok_k` rows a tail holds (`TokTail::keep`).
fn tail_keep(g: &IndexerGeometry) -> usize {
    g.kpool.saturating_sub(1) + WINDOW_SLACK
}

// ---------------------------------------------------------------------------
// States.
// ---------------------------------------------------------------------------

/// A state's arrays in their encoded order: each trunk layer's held rows,
/// then the draft's open K/V and pooled rows, its tail rows and its seed.
fn state_arrays(s: &PrefixState) -> Vec<Option<&MxArray>> {
    let mut arrays: Vec<Option<&MxArray>> = s
        .layers
        .iter()
        .map(|l| match l {
            StateLayer::Window(r) => r.rows(),
            StateLayer::Tail(t) => t.rows(),
        })
        .collect();
    if let Some(d) = &s.draft {
        arrays.push(d.open.as_ref().map(|o| &o.kv));
        arrays.push(d.open.as_ref().and_then(|o| o.pooled.as_ref()));
        arrays.push(d.tail.rows());
        arrays.push(Some(&d.seed));
    }
    arrays
}

fn encode_state_to<S: Sink>(out: &mut Writer<S>, s: &PrefixState) -> Result<bool> {
    if s.media_digests.len() > super::media::MAX_MEDIA_DIGESTS {
        return Ok(false);
    }
    out.put(STATE_MAGIC);
    out.u32(FORMAT);
    out.u64(s.row as u64);
    out.u32(s.layers.len() as u32);
    out.u8(u8::from(s.is_media()));
    out.u64(s.rope_delta as u64);
    out.u64(s.media_prompt_len as u64);
    out.u32(s.media_digests.len() as u32);
    for digest in &s.media_digests {
        for &word in digest {
            out.u64(word);
        }
    }
    for l in &s.layers {
        match l {
            StateLayer::Window(r) => {
                out.u8(0);
                out.u64(r.len() as u64);
            }
            StateLayer::Tail(t) => {
                out.u8(1);
                out.u64(t.len() as u64);
                match t.open_pos() {
                    Some([p0, p1, p2]) => {
                        out.u8(1);
                        out.u64(p0 as u64);
                        out.u64(p1 as u64);
                        out.u64(p2 as u64);
                    }
                    None => out.u8(0),
                }
                let recent = t.recent_group_pos();
                let max_recent = super::indexer::max_recent_group_pos_for(t.kpool(), t.keep());
                if recent.len() > max_recent {
                    return Ok(false);
                }
                out.u32(recent.len() as u32);
                for &(gid, [p0, p1, p2]) in recent {
                    out.u64(gid as u64);
                    out.u64(p0 as u64);
                    out.u64(p1 as u64);
                    out.u64(p2 as u64);
                }
            }
        }
    }
    match &s.draft {
        Some(d) => {
            out.u8(1);
            out.u64(d.segments.len() as u64);
            out.u64(d.tail.len() as u64);
        }
        None => out.u8(0),
    }
    out.arrays(&state_arrays(s), false)
}

/// `s`'s bytes written into `into`, zeros after them to its end. False when
/// they do not fit or a dtype has no code.
pub fn encode_state_into(s: &PrefixState, into: &mut [u8]) -> Result<bool> {
    let mut out = Writer(Span::new(into));
    if !encode_state_to(&mut out, s)? {
        return Ok(false);
    }
    Ok(out.into_inner().finish_zeroed())
}

fn valid_window_raw(raw: Option<&RawArray<'_>>, window: usize, width: i64, len: usize) -> bool {
    if width <= 0 || window + WINDOW_SLACK == 0 {
        return false;
    }
    let held = match raw {
        None => 0,
        Some(raw) => match raw.shape.as_slice() {
            &[n, w] if raw.code == DTYPE_F16 && w == width && n > 0 => match usize::try_from(n) {
                Ok(n) => n,
                Err(_) => return false,
            },
            _ => return false,
        },
    };
    (len == 0 || held > 0)
        && held <= window + WINDOW_SLACK
        && held <= len
        && held >= len.min(window)
}

fn valid_tail_raw(raw: Option<&RawArray<'_>>, g: &IndexerGeometry, len: usize) -> bool {
    if g.kpool == 0 {
        return false;
    }
    let Ok(width) = i64::try_from(g.head_dim) else {
        return false;
    };
    if width <= 0 {
        return false;
    }
    let held = match raw {
        None => 0,
        Some(raw) => match raw.shape.as_slice() {
            &[n, w] if raw.code == DTYPE_F32 && w == width && n > 0 => match usize::try_from(n) {
                Ok(n) => n,
                Err(_) => return false,
            },
            _ => return false,
        },
    };
    let open = len % g.kpool;
    held <= tail_keep(g) && held <= len && held >= open
}

fn eval_decoded_arrays(arrays: &[&MxArray]) -> Result<()> {
    #[cfg(feature = "test-hooks")]
    if let Some(reason) = test_hooks::eval_fault() {
        return Err(napi::Error::from_reason(reason));
    }
    if !arrays.is_empty() {
        MxArray::eval_arrays(arrays)?;
    }
    Ok(())
}

/// Decodes [`encode_state_into`] bytes for `shape` and whole draft `segments`,
/// optionally enforcing `expected_row` during host-side header validation.
///
/// - `Ok(Some(state))`: valid payload decoded and materialized into MLX arrays.
/// - `Ok(None)`: confirmed invalid/corrupt payload (magic, version, row, framing,
///   layer kind, dtype, shape, bounds, or truncation), detected purely on the host
///   before any MLX allocation.
/// - `Err(e)`: transient MLX runtime allocation, cast, or `eval_arrays` failure
///   on a structurally valid payload.
pub fn try_decode_state_at(
    bytes: &[u8],
    shape: &StateShape,
    expected_row: Option<usize>,
    segments: Vec<Arc<Segment>>,
) -> Result<Option<PrefixState>> {
    #[cfg(feature = "test-hooks")]
    test_hooks::record_decode_state_call();

    // Phase 1: Pure host payload validation (ZERO MLX calls).
    let mut r = Reader::new(bytes);
    if r.take(4) != Some(STATE_MAGIC.as_slice()) || r.u32() != Some(FORMAT) {
        return Ok(None);
    }
    let Some(row) = r.usize() else {
        return Ok(None);
    };
    if row == 0
        || !row.is_multiple_of(BLOCK_ROWS)
        || expected_row.is_some_and(|want| row != want)
        || r.u32().map(|n| n as usize) != Some(shape.layers.len())
    {
        return Ok(None);
    }
    let is_media = match r.u8() {
        Some(0) => false,
        Some(1) => true,
        _ => return Ok(None),
    };
    let Some(rope_delta_raw) = r.u64() else {
        return Ok(None);
    };
    let rope_delta = rope_delta_raw as i64;
    let Some(media_prompt_len) = r.usize() else {
        return Ok(None);
    };
    let Some(digests_len) = r.u32().map(|n| n as usize) else {
        return Ok(None);
    };
    if digests_len > super::media::MAX_MEDIA_DIGESTS || is_media != (digests_len > 0) {
        return Ok(None);
    }
    let mut media_digests = Vec::with_capacity(digests_len);
    for _ in 0..digests_len {
        let (Some(w0), Some(w1), Some(w2), Some(w3)) = (r.u64(), r.u64(), r.u64(), r.u64()) else {
            return Ok(None);
        };
        media_digests.push([w0, w1, w2, w3]);
    }
    let mut layer_open_pos: Vec<(Option<[i64; 3]>, Vec<(usize, [i64; 3])>)> =
        Vec::with_capacity(shape.layers.len());
    for l in &shape.layers {
        let expected_kind = match l {
            LayerShape::Window { .. } => 0u8,
            LayerShape::Tail(_) => 1u8,
        };
        if r.u8() != Some(expected_kind) || r.usize() != Some(row) {
            return Ok(None);
        }
        let meta = match l {
            LayerShape::Window { .. } => (None, Vec::new()),
            LayerShape::Tail(g) => {
                let open_pos = match r.u8() {
                    Some(0) => None,
                    Some(1) => {
                        let (Some(p0), Some(p1), Some(p2)) = (r.u64(), r.u64(), r.u64()) else {
                            return Ok(None);
                        };
                        Some([p0 as i64, p1 as i64, p2 as i64])
                    }
                    _ => return Ok(None),
                };
                let Some(recent_len) = r.u32().map(|n| n as usize) else {
                    return Ok(None);
                };
                if g.kpool == 0 || recent_len > super::indexer::max_recent_group_pos(g) {
                    return Ok(None);
                }
                let max_groups = row / g.kpool;
                let mut recent = Vec::with_capacity(recent_len);
                for _ in 0..recent_len {
                    let (Some(gid), Some(p0), Some(p1), Some(p2)) =
                        (r.usize(), r.u64(), r.u64(), r.u64())
                    else {
                        return Ok(None);
                    };
                    if gid >= max_groups {
                        return Ok(None);
                    }
                    recent.push((gid, [p0 as i64, p1 as i64, p2 as i64]));
                }
                (open_pos, recent)
            }
        };
        layer_open_pos.push(meta);
    }
    let draft_hdr = match r.u8() {
        Some(0) => None,
        Some(1) => match (r.usize(), r.usize()) {
            (Some(whole), Some(m)) => Some((whole, m)),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    let expected_draft = shape.draft.is_some() && !is_media;
    if draft_hdr.is_some() != expected_draft {
        return Ok(None);
    }
    if draft_hdr.is_none() && !segments.is_empty() {
        return Ok(None);
    }
    let count = shape.layers.len() + if draft_hdr.is_some() { 4 } else { 0 };
    let Some(raw_arrays) = r.raw_arrays(count, false) else {
        return Ok(None);
    };
    let mut raw_iter = raw_arrays.into_iter();
    let mut layer_raws = Vec::with_capacity(shape.layers.len());
    for l in &shape.layers {
        let Some(raw) = raw_iter.next() else {
            return Ok(None);
        };
        let valid = match l {
            LayerShape::Window { window, width } => {
                valid_window_raw(raw.as_ref(), *window, *width, row)
            }
            LayerShape::Tail(g) => valid_tail_raw(raw.as_ref(), g, row),
        };
        if !valid {
            return Ok(None);
        }
        layer_raws.push(raw);
    }
    let draft_raws = match (draft_hdr, &shape.draft) {
        (Some((whole, m)), Some(ds)) => {
            if ds.index.kpool == 0
                || !BLOCK_ROWS.is_multiple_of(ds.index.kpool)
                || ds.width <= 0
                || ds.dim <= 0
                || ds.index.head_dim == 0
            {
                return Ok(None);
            }
            let Ok(head_dim) = i64::try_from(ds.index.head_dim) else {
                return Ok(None);
            };
            let (Some(kv_raw), Some(pooled_raw), Some(tail_raw), Some(Some(seed_raw))) = (
                raw_iter.next(),
                raw_iter.next(),
                raw_iter.next(),
                raw_iter.next(),
            ) else {
                return Ok(None);
            };
            if m.checked_add(1) != Some(row) || whole != segments.len() || whole != m / BLOCK_ROWS {
                return Ok(None);
            }
            let per = (BLOCK_ROWS / ds.index.kpool) as i64;
            for seg in &segments {
                let kv_ok = seg.kv.dtype().ok() == Some(DType::Float16)
                    && seg.kv.shape().ok().as_deref() == Some(&[BLOCK_ROWS as i64, ds.width][..]);
                let pooled_ok = seg.pooled.dtype().ok() == Some(DType::Float16)
                    && seg.pooled.shape().ok().as_deref() == Some(&[per, head_dim][..]);
                if !kv_ok || !pooled_ok {
                    return Ok(None);
                }
            }
            let open_rows = m - whole * BLOCK_ROWS;
            let closed_open = open_rows / ds.index.kpool;
            let open_raw = if open_rows == 0 {
                if kv_raw.is_some() || pooled_raw.is_some() {
                    return Ok(None);
                }
                None
            } else {
                let Some(kv) = kv_raw else {
                    return Ok(None);
                };
                if kv.code != DTYPE_F16 || kv.shape.as_slice() != [open_rows as i64, ds.width] {
                    return Ok(None);
                }
                let pooled = if closed_open > 0 {
                    let Some(p) = pooled_raw else {
                        return Ok(None);
                    };
                    if p.code != DTYPE_F16 || p.shape.as_slice() != [closed_open as i64, head_dim] {
                        return Ok(None);
                    }
                    Some(p)
                } else {
                    if pooled_raw.is_some() {
                        return Ok(None);
                    }
                    None
                };
                Some((kv, pooled))
            };
            if seed_raw.code != DTYPE_F32 || seed_raw.shape.as_slice() != [1, ds.dim] {
                return Ok(None);
            }
            if !valid_tail_raw(tail_raw.as_ref(), &ds.index, m) {
                return Ok(None);
            }
            Some((ds, m, open_raw, tail_raw, seed_raw))
        }
        (None, _) => None,
        _ => return Ok(None),
    };
    if raw_iter.next().is_some() {
        return Ok(None);
    }

    // Phase 2: MLX allocation, cast, and evaluation (all failures are transient MLX errors).
    #[cfg(feature = "test-hooks")]
    test_hooks::record_decode_state_phase2_call();
    let mut layers = Vec::with_capacity(shape.layers.len());
    for ((l, raw), (open_pos, recent_pos)) in
        shape.layers.iter().zip(layer_raws).zip(layer_open_pos)
    {
        let rows = raw.map(|a| a.to_mx_array()).transpose()?;
        layers.push(match l {
            LayerShape::Window { window, width } => StateLayer::Window(
                WindowRingSnapshot::of_rows(*window, WINDOW_SLACK, *width, rows, row)?,
            ),
            LayerShape::Tail(g) => {
                let mut t = TokTail::of_rows(g, rows, row)?;
                t.set_open_pos(open_pos);
                if !recent_pos.is_empty() {
                    t.set_recent_group_pos(recent_pos);
                }
                StateLayer::Tail(t)
            }
        });
    }
    let draft = match draft_raws {
        Some((ds, m, open_raw, tail_raw, seed_raw)) => {
            let open = match open_raw {
                Some((kv_raw, pooled_raw)) => Some(OpenRows {
                    kv: kv_raw.to_mx_array()?,
                    pooled: pooled_raw.map(|a| a.to_mx_array()).transpose()?,
                }),
                None => None,
            };
            let tail_arr = tail_raw.map(|a| a.to_mx_array()).transpose()?;
            let seed = seed_raw.to_mx_array()?;
            Some(DraftState {
                segments,
                open,
                tail: TokTail::of_rows(&ds.index, tail_arr, m)?,
                seed,
            })
        }
        None => None,
    };
    let state = PrefixState {
        row,
        layers,
        draft,
        rope_delta,
        media_digests,
        media_prompt_len,
    };
    let live = state_arrays(&state);
    let live: Vec<&MxArray> = live.into_iter().flatten().collect();
    eval_decoded_arrays(&live)?;
    Ok(Some(state))
}

/// The state of [`encode_state_into`] of a load of `shape`, its draft's
/// whole segments `segments`: `Ok(None)` for corrupt/invalid bytes, `Err` for
/// transient MLX materialization/evaluation failure.
pub fn try_decode_state(
    bytes: &[u8],
    shape: &StateShape,
    segments: Vec<Arc<Segment>>,
) -> Result<Option<PrefixState>> {
    try_decode_state_at(bytes, shape, None, segments)
}

/// The state of [`encode_state_into`] of a load of `shape`, its draft's
/// whole segments `segments`; `None` for bytes that are not one.
pub fn decode_state(
    bytes: &[u8],
    shape: &StateShape,
    segments: Vec<Arc<Segment>>,
) -> Option<PrefixState> {
    try_decode_state(bytes, shape, segments).ok().flatten()
}

// ---------------------------------------------------------------------------
// MTP segments.
// ---------------------------------------------------------------------------

/// One segment's bytes.
pub fn encode_segment(s: &Segment) -> Result<Option<Vec<u8>>> {
    let mut out = Writer(Vec::new());
    out.put(SEGMENT_MAGIC);
    out.u32(FORMAT);
    out.u64(BLOCK_ROWS as u64);
    let ok = out.arrays(&[Some(&s.kv), Some(&s.pooled)], false)?;
    Ok(ok.then(|| out.into_inner()))
}

/// Batch-encodes `segments` into `HY4G` byte buffers byte-for-byte identical to
/// calling [`encode_segment`] on each segment.
///
/// On CUDA, collects all `2 * K` segment tensors (`kv` and `pooled` across the
/// batch) and transfers them in ONE [`copy_arrays_d2h_batch_cuda`] call instead
/// of `2 * K` individual D2H synchronizations.
pub fn encode_segments_batch(segments: &[&Segment]) -> Result<Option<Vec<Vec<u8>>>> {
    if segments.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if segments.len() == 1
        || !cfg!(target_endian = "little")
        || !crate::accelerator::cuda_ops_available()
    {
        let mut out = Vec::with_capacity(segments.len());
        for &seg in segments {
            let Some(bytes) = encode_segment(seg)? else {
                return Ok(None);
            };
            out.push(bytes);
        }
        return Ok(Some(out));
    }

    let mut buffers: Vec<Vec<u8>> = Vec::with_capacity(segments.len());
    let mut payload_ranges: Vec<(usize, usize)> = Vec::with_capacity(segments.len());
    let mut all_specs: Vec<(usize, &MxArray, usize, usize)> =
        Vec::with_capacity(segments.len() * 2);
    let mut batch_eligible = true;

    for (seg_idx, &seg) in segments.iter().enumerate() {
        let mut out = Writer(Vec::new());
        out.put(SEGMENT_MAGIC);
        out.u32(FORMAT);
        out.u64(BLOCK_ROWS as u64);
        let Some((_codes, _data, exact_batch)) =
            out.write_array_headers(&[Some(&seg.kv), Some(&seg.pooled)], false)?
        else {
            return Ok(None);
        };
        let Some((total_bytes, specs)) = exact_batch else {
            batch_eligible = false;
            break;
        };
        let mut buf = out.into_inner();
        let header_len = buf.len();
        if buf.try_reserve_exact(total_bytes).is_err() {
            batch_eligible = false;
            break;
        }
        for spec in specs {
            all_specs.push((seg_idx, spec.array, header_len + spec.offset, spec.nbytes));
        }
        payload_ranges.push((header_len, total_bytes));
        buffers.push(buf);
    }

    if batch_eligible {
        // Derive one base pointer per buffer up front so multiple specs targeting
        // the same segment buffer never re-borrow `buffers[seg_idx]`.
        let base_ptrs: Vec<*mut u8> = buffers.iter_mut().map(Vec::as_mut_ptr).collect();
        let batch: Vec<(&MxArray, *mut std::ffi::c_void, usize)> = all_specs
            .iter()
            .map(|&(seg_idx, arr, dst_off, len)| {
                // SAFETY: `base_ptrs[seg_idx]` points to `buffers[seg_idx]` whose
                // capacity is >= `header_len + total_bytes`; every
                // `(seg_idx, dst_off..dst_off + len)` is disjoint and within spare capacity.
                let ptr = unsafe { base_ptrs[seg_idx].add(dst_off) }.cast::<std::ffi::c_void>();
                (arr, ptr, len)
            })
            .collect();
        // SAFETY: `buffers` are not moved, reallocated, or touched until
        // `copy_arrays_d2h_batch_cuda` completes, and every `arr` stays live.
        let ok = unsafe { copy_arrays_d2h_batch_cuda(&batch)? };
        if ok {
            for (buf, &(header_len, total_bytes)) in buffers.iter_mut().zip(&payload_ranges) {
                // SAFETY: `copy_arrays_d2h_batch_cuda` returned `Ok(true)`, guaranteeing
                // every byte in `[header_len..header_len + total_bytes)` was initialized.
                unsafe {
                    buf.set_len(header_len + total_bytes);
                }
            }
            return Ok(Some(buffers));
        }
    }

    let mut out = Vec::with_capacity(segments.len());
    for &seg in segments {
        let Some(bytes) = encode_segment(seg)? else {
            return Ok(None);
        };
        out.push(bytes);
    }
    Ok(Some(out))
}

/// The inverse of [`encode_segment`] for the draft of `shape`: `Ok(None)` for
/// confirmed invalid/corrupt bytes, `Err` for transient MLX materialization or
/// evaluation failure.
pub fn try_decode_segment(bytes: &[u8], shape: &DraftShape) -> Result<Option<Segment>> {
    // Phase 1: Pure host payload validation (ZERO MLX calls).
    let mut r = Reader::new(bytes);
    if r.take(4) != Some(SEGMENT_MAGIC.as_slice())
        || r.u32() != Some(FORMAT)
        || r.usize() != Some(BLOCK_ROWS)
    {
        return Ok(None);
    }
    let Some(raw_arrays) = r.raw_arrays(2, false) else {
        return Ok(None);
    };
    let mut raw_iter = raw_arrays.into_iter();
    let (Some(Some(kv_raw)), Some(Some(pooled_raw))) = (raw_iter.next(), raw_iter.next()) else {
        return Ok(None);
    };
    if !r.at_end() {
        return Ok(None);
    }
    if shape.index.kpool == 0
        || !BLOCK_ROWS.is_multiple_of(shape.index.kpool)
        || shape.width <= 0
        || shape.index.head_dim == 0
    {
        return Ok(None);
    }
    let Ok(head_dim) = i64::try_from(shape.index.head_dim) else {
        return Ok(None);
    };
    let per = (BLOCK_ROWS / shape.index.kpool) as i64;
    let fits = kv_raw.code == DTYPE_F16
        && kv_raw.shape.as_slice() == [BLOCK_ROWS as i64, shape.width]
        && pooled_raw.code == DTYPE_F16
        && pooled_raw.shape.as_slice() == [per, head_dim];
    if !fits {
        return Ok(None);
    }

    // Phase 2: MLX allocation and evaluation (all failures are transient MLX errors).
    let kv = kv_raw.to_mx_array()?;
    let pooled = pooled_raw.to_mx_array()?;
    eval_decoded_arrays(&[&kv, &pooled])?;
    Ok(Some(Segment { kv, pooled }))
}

/// The inverse of [`encode_segment`] for the draft of `shape`.
pub fn decode_segment(bytes: &[u8], shape: &DraftShape) -> Option<Segment> {
    try_decode_segment(bytes, shape).ok().flatten()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::test_hooks::{
    TestEvalFaultGuard, test_decode_state_calls, test_decode_state_phase2_calls,
};

#[cfg(feature = "test-hooks")]
mod test_hooks {
    use std::cell::{Cell, RefCell};

    thread_local! {
        static DECODE_STATE_CALLS: Cell<usize> = const { Cell::new(0) };
        static DECODE_STATE_PHASE2_CALLS: Cell<usize> = const { Cell::new(0) };
        static EVAL_FAULT: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    pub(super) fn record_decode_state_call() {
        DECODE_STATE_CALLS.with(|c| c.set(c.get().saturating_add(1)));
    }

    pub(super) fn record_decode_state_phase2_call() {
        DECODE_STATE_PHASE2_CALLS.with(|c| c.set(c.get().saturating_add(1)));
    }

    pub(super) fn eval_fault() -> Option<String> {
        EVAL_FAULT.with(|slot| slot.borrow().clone())
    }

    /// Number of times `try_decode_state_at` has been entered on the current
    /// thread (used to assert early fallbacks skip decoding/MLX allocation).
    pub fn test_decode_state_calls() -> usize {
        DECODE_STATE_CALLS.with(Cell::get)
    }

    /// Number of times `try_decode_state_at` passed Phase 1 host validation and
    /// entered Phase 2 MLX allocation on the current thread.
    pub fn test_decode_state_phase2_calls() -> usize {
        DECODE_STATE_PHASE2_CALLS.with(Cell::get)
    }

    /// Thread-local RAII fault injector forcing `eval_decoded_arrays` inside
    /// `try_decode_state` / `try_decode_segment` to return a transient MLX
    /// evaluation error while armed.
    pub struct TestEvalFaultGuard {
        prev: Option<String>,
    }

    impl TestEvalFaultGuard {
        pub fn arm(reason: impl Into<String>) -> Self {
            let prev = EVAL_FAULT.with(|slot| slot.borrow_mut().replace(reason.into()));
            Self { prev }
        }
    }

    impl Drop for TestEvalFaultGuard {
        fn drop(&mut self) {
            EVAL_FAULT.with(|slot| *slot.borrow_mut() = self.prev.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_segments_batch_matches_encode_segment_byte_for_byte() {
        let width = 8usize;
        let per = 4usize;
        let head_dim = 6usize;

        let make_seg = |seed: u16, transpose_pooled: bool| -> Segment {
            let kv_bits: Vec<u16> = (0..(BLOCK_ROWS * width))
                .map(|i| {
                    0x3C00u16
                        .wrapping_add(seed.wrapping_mul(31))
                        .wrapping_add(i as u16)
                })
                .collect();
            let kv = MxArray::from_float16(&kv_bits, &[BLOCK_ROWS as i64, width as i64])
                .unwrap()
                .copy()
                .unwrap();

            let pooled_bits: Vec<u16> = (0..(per * head_dim))
                .map(|i| {
                    0x4000u16
                        .wrapping_add(seed.wrapping_mul(17))
                        .wrapping_add(i as u16)
                })
                .collect();
            let pooled = if transpose_pooled {
                // Build a non-row-contiguous transposed view of the target shape `[per, head_dim]`.
                MxArray::from_float16(&pooled_bits, &[head_dim as i64, per as i64])
                    .unwrap()
                    .copy()
                    .unwrap()
                    .transpose(None)
                    .unwrap()
            } else {
                MxArray::from_float16(&pooled_bits, &[per as i64, head_dim as i64])
                    .unwrap()
                    .copy()
                    .unwrap()
            };
            Segment { kv, pooled }
        };

        let s0 = make_seg(1, false);
        let s1 = make_seg(2, false);
        let s2 = make_seg(3, true);
        let s3 = make_seg(4, false);

        // Empty batch.
        assert_eq!(
            encode_segments_batch(&[]).unwrap().unwrap(),
            Vec::<Vec<u8>>::new()
        );

        // Singleton batch.
        let one_batch = encode_segments_batch(&[&s0]).unwrap().unwrap();
        let one_single = encode_segment(&s0).unwrap().unwrap();
        assert_eq!(one_batch, vec![one_single]);

        // Contiguous multi-segment batch.
        let batch_contig = encode_segments_batch(&[&s0, &s1, &s3]).unwrap().unwrap();
        let expected_contig: Vec<Vec<u8>> = [&s0, &s1, &s3]
            .into_iter()
            .map(|s| encode_segment(s).unwrap().unwrap())
            .collect();
        assert_eq!(batch_contig, expected_contig);

        // Mixed contiguous + non-row-contiguous transposed view batch.
        let batch_mixed = encode_segments_batch(&[&s0, &s2, &s3]).unwrap().unwrap();
        let expected_mixed: Vec<Vec<u8>> = [&s0, &s2, &s3]
            .into_iter()
            .map(|s| encode_segment(s).unwrap().unwrap())
            .collect();
        assert_eq!(batch_mixed, expected_mixed);

        // Unsupported dtype (BFloat16 since allow_bf16 = false) returns Ok(None).
        let bad = Segment {
            kv: MxArray::from_bfloat16(
                &vec![0x3F80u16; BLOCK_ROWS * width],
                &[BLOCK_ROWS as i64, width as i64],
            )
            .unwrap(),
            pooled: MxArray::from_float16(
                &vec![0x3C00u16; per * head_dim],
                &[per as i64, head_dim as i64],
            )
            .unwrap(),
        };
        assert!(encode_segments_batch(&[&s0, &bad]).unwrap().is_none());
    }
}
