use napi::bindgen_prelude::*;

use super::DFlash2Model;
use super::config::DFlash2Config;
use super::layers::{SlidingMaskMemo, memo_ring_mask, memo_sliding_mask};
use super::spanned_head::is_wide_vocab_token_for;
use crate::array::MxArray;
use crate::models::quantized_linear::QuantizedLinear;
use crate::models::qwen3_5::draft_context::DraftContextWindow;

pub fn store_window_tail(
    window: &[MxArray],
    keys: &MxArray,
    values: &MxArray,
) -> Result<Vec<MxArray>> {
    crate::kernels::kv::store_window_tail(window, keys, values)?
        .ok_or_else(|| Error::from_reason("compiled draft KV tail-store contract failed"))
}

/// Whether draft projections of the given row widths may be row-merged (and
/// the merge sliced back into views):
/// - Tiled64 K-quant/affine linears, whose kernels decode and reduce each
///   output row the same way at any width, and whose layout concatenates and
///   slices in whole 64-row tiles (`w % KQUANT_TILE_ROWS == 0`).
/// - Compacted symmetric Q8_0 (`mode == "affine"`, `bits == 8`,
///   `group_size == 32`, `is_symmetric_q8()`, `biases == None`), whose Metal
///   NAX (`inkling2_q8_sym_matmul_nax_*`) and CUDA kernels reduce every output
///   row identically at any positive width, collapsing 45 draft matmuls into
///   25 and 10 context commit matmuls into 1.
/// - On CUDA, standard row-major affine Q4/g64 draft weights and NVFP4
///   (`bits == 4`, `group_size == 16`, `biases == None`) weights (with shared
///   or per-segment FP32 outer scales via `hy4::nvfp4_few_scaled` /
///   `hy4::nvfp4_prefill_scaled` / `hy4::nvfp4_matmul_swiglu_stacked`).
pub fn kquant_rows_merge(packed: &QuantizedLinear, widths: &[i64]) -> bool {
    use crate::models::quant_dispatch::{KQUANT_TILE_ROWS, split_kquant_layout};
    let (base_mode, tiled) = split_kquant_layout(packed.mode());
    if tiled {
        return widths.iter().all(|w| w % KQUANT_TILE_ROWS == 0);
    }
    if base_mode == "affine"
        && packed.bits() == 8
        && packed.group_size() == 32
        && packed.is_symmetric_q8()
        && packed.get_biases().is_none()
        && !widths.is_empty()
        && widths.iter().all(|&w| w > 0)
    {
        return true;
    }
    // On CUDA, NVFP4 draft weights merge cleanly along axis 0 with shared or
    // segmented FP32 outer scales (collapsing q|k|v, gate|up, and 10-layer context_kv).
    if crate::accelerator::cuda_ops_available()
        && packed.is_nvfp4()
        && !widths.is_empty()
        && widths.iter().all(|&w| w > 0)
    {
        return true;
    }
    // On CUDA, standard row-major affine Q4/g64 draft weights concatenate
    // and slice cleanly along axis 0, collapsing 35 matmuls/cycle into 11.
    crate::accelerator::cuda_ops_available()
        && base_mode == "affine"
        && packed.bits() == 4
        && packed.group_size() == 64
}

/// Spare physical ring slots beyond `sliding_window + block_size + 1` so normal
/// decode appends (`<= block_size + 1`) stay strictly in the dead gap ahead of
/// `start % slots` even after wraparound, turning `materialize_append_rollbacks`
/// into a 0-sync no-op.
pub const DRAFT_RING_GUARD_SLOTS: usize = 16;

/// Default capacity of the long-context pre-RoPE Draft KV Archive (~80 MiB BF16
/// per lane across 5 draft layers × 8 KV heads × 128 head_dim).
pub const DRAFT_ARCHIVE_CAP: usize = 16_384;

/// Minimum number of newest contiguous tokens always retained at their true
/// positions at the tail of the virtual 2,048-slot retrieved draft window.
/// Remaining slots (`window_rows - n_ret`) are also filled with contiguous
/// recent tokens so the virtual window NEVER drops recent context to empty slots.
pub const ARCHIVE_RECENT_TAIL: i64 = 1023;

/// Maximum number of evicted 4-token QSA blocks (`< end - window_rows`) packed
/// ahead of the contiguous recent tail (`256 * 4 = 1,024`; `1,024 + 1,023 = 2,047`).
pub const ARCHIVE_MAX_BLOCKS: usize = 256;

/// Committed-token interval between virtual retrieved window refreshes.
pub const ARCHIVE_REFRESH_INTERVAL: i64 = 128;

/// Minimum number of eligible archived 4-token blocks required before building
/// or refreshing the virtual retrieved draft window.
pub const ARCHIVE_MIN_BLOCKS: usize = 16;

/// Write `keys` / `values` rows at `offset` in place via `store_kv_pair` (or
/// cloned-handle `slice_assign_axis_inplace` on CPU/fallback).
fn store_kv_pair_or_fallback(
    buffer_keys: &MxArray,
    buffer_values: &MxArray,
    offset: i64,
    keys: &MxArray,
    values: &MxArray,
    label: &str,
) -> Result<(MxArray, MxArray)> {
    let rows = keys.shape_at(2)?;
    let k_cap = buffer_keys.shape_at(2)?;
    let v_cap = buffer_values.shape_at(2)?;
    if offset < 0 || rows < 0 || offset + rows > k_cap || offset + rows > v_cap {
        return Err(Error::from_reason(format!(
            "{label} store_rows out of bounds: offset={offset}, rows={rows}, k_cap={k_cap}, v_cap={v_cap}"
        )));
    }
    if let Some((new_k, new_v)) =
        crate::kernels::kv::store_kv_pair(buffer_keys, buffer_values, keys, values, offset as i32)?
    {
        return Ok((new_k, new_v));
    }
    // Clone the C++ `mlx::core::array` handle before `slice_assign_axis_inplace`
    // overwrites its descriptor so any saved handle clone stays untouched.
    let mut next_k = MxArray::from_handle(
        unsafe { mlx_sys::mlx_array_clone_handle(buffer_keys.as_raw_ptr()) },
        "dflash2_store_rows_clone_k",
    )?;
    let mut next_v = MxArray::from_handle(
        unsafe { mlx_sys::mlx_array_clone_handle(buffer_values.as_raw_ptr()) },
        "dflash2_store_rows_clone_v",
    )?;
    next_k.slice_assign_axis_inplace(2, offset, offset + rows, keys)?;
    next_v.slice_assign_axis_inplace(2, offset, offset + rows, values)?;
    Ok((next_k, next_v))
}

/// Compute the disjoint contiguous ring-slot ranges `[lo, hi)` in `[0, slots)`
/// that are currently live in `[start, end)` AND will be written by appending
/// `append_rows` rows at `base` (keeping at most `window_rows` newest rows).
fn overwritten_ring_slot_ranges(
    start: i64,
    end: i64,
    slots: i64,
    window_rows: i64,
    base: i64,
    append_rows: i64,
) -> Vec<(i64, i64)> {
    if end <= start || append_rows <= 0 || slots <= 0 || window_rows <= 0 {
        return Vec::new();
    }
    let live_len = (end - start).min(slots);
    let live_first = start.rem_euclid(slots);
    let live_seg1 = live_len.min(slots - live_first);
    let mut live_ranges = [(0i64, 0i64); 2];
    let mut live_count = 1usize;
    live_ranges[0] = (live_first, live_first + live_seg1);
    if live_seg1 < live_len {
        live_ranges[1] = (0, live_len - live_seg1);
        live_count = 2;
    }

    let (write_base, write_rows) = if append_rows > window_rows {
        let skip = append_rows - window_rows;
        (base + skip, window_rows)
    } else {
        (base, append_rows)
    };
    let write_first = write_base.rem_euclid(slots);
    let write_seg1 = write_rows.min(slots - write_first);
    let mut write_ranges = [(0i64, 0i64); 2];
    let mut write_count = 1usize;
    write_ranges[0] = (write_first, write_first + write_seg1);
    if write_seg1 < write_rows {
        write_ranges[1] = (0, write_rows - write_seg1);
        write_count = 2;
    }

    let mut out = Vec::new();
    for &(l_lo, l_hi) in &live_ranges[..live_count] {
        for &(w_lo, w_hi) in &write_ranges[..write_count] {
            let lo = l_lo.max(w_lo);
            let hi = l_hi.min(w_hi);
            if lo < hi {
                out.push((lo, hi));
            }
        }
    }
    out
}

/// Filter, sort ascending, deduplicate, and cap QSA 4-token block IDs to
/// blocks fully covered by `[archive_start, recent_start)`.
///
/// Returns an empty vector when fewer than `min_blocks` eligible blocks pass;
/// otherwise returns up to the newest `max_blocks` strictly ascending block IDs.
pub fn filter_archive_blocks(
    selected_blocks: &[i32],
    archive_start: i64,
    recent_start: i64,
    max_blocks: usize,
    min_blocks: usize,
) -> Vec<i32> {
    if selected_blocks.is_empty() || max_blocks == 0 || recent_start <= archive_start {
        return Vec::new();
    }
    let mut blocks: Vec<i32> = selected_blocks
        .iter()
        .copied()
        .filter(|&b| {
            if b < 0 {
                return false;
            }
            let p0 = i64::from(b) * 4;
            p0 >= archive_start && p0 + 4 <= recent_start
        })
        .collect();
    if blocks.is_empty() {
        return blocks;
    }
    blocks.sort_unstable();
    blocks.dedup();
    if blocks.len() < min_blocks {
        return Vec::new();
    }
    if blocks.len() > max_blocks {
        let drop_n = blocks.len() - max_blocks;
        blocks.drain(..drop_n);
    }
    blocks
}

/// One draft layer's pre-RoPE ring buffer inside [`DraftKvArchive`].
pub struct DraftKvArchiveLayer {
    pub keys_pre_rope: Option<MxArray>,
    pub values: Option<MxArray>,
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::expect_used)]
impl Clone for DraftKvArchiveLayer {
    fn clone(&self) -> Self {
        let keys_pre_rope = self
            .keys_pre_rope
            .as_ref()
            .map(|k| k.deep_copy().expect("clone DraftKvArchiveLayer keys"));
        let values = self
            .values
            .as_ref()
            .map(|v| v.deep_copy().expect("clone DraftKvArchiveLayer values"));
        let mut to_eval = Vec::with_capacity(2);
        if let Some(ref k) = keys_pre_rope {
            to_eval.push(k);
        }
        if let Some(ref v) = values {
            to_eval.push(v);
        }
        if !to_eval.is_empty() {
            MxArray::eval_arrays(&to_eval).expect("eval cloned DraftKvArchiveLayer buffers");
        }
        Self {
            keys_pre_rope,
            values,
        }
    }
}

/// Long-context (16K-token) ring archive storing **post-`k_norm`, pre-RoPE**
/// draft Keys + Values for every draft layer.
///
/// Storing pre-RoPE Keys lets [`DFlash2ContextCache::maybe_refresh_virtual_window`]
/// pack arbitrary QSA-selected archived blocks ahead of the recent tail and
/// apply ONE fresh RoPE pass at strictly non-negative contiguous virtual
/// positions (`virt_pos >= 0`) with zero 2× BF16 RoPE rounding error.
pub struct DraftKvArchive {
    pub layers: Vec<DraftKvArchiveLayer>,
    pub start: i64,
    pub end: i64,
    cap: i64,
    slots: i64,
}

#[cfg(any(test, feature = "test-hooks"))]
impl Clone for DraftKvArchive {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            start: self.start,
            end: self.end,
            cap: self.cap,
            slots: self.slots,
        }
    }
}

struct DraftArchiveLayerRollback {
    prev_keys: Option<MxArray>,
    prev_values: Option<MxArray>,
    saved_segments: Vec<(i64, MxArray, MxArray)>,
}

struct DraftArchiveRollback {
    layers: Vec<DraftArchiveLayerRollback>,
    prev_start: i64,
    prev_end: i64,
}

impl DraftKvArchive {
    pub fn new(num_layers: usize, cap: usize) -> Self {
        let cap = (cap.max(1)) as i64;
        let slots = cap + DRAFT_RING_GUARD_SLOTS as i64;
        Self {
            layers: (0..num_layers)
                .map(|_| DraftKvArchiveLayer {
                    keys_pre_rope: None,
                    values: None,
                })
                .collect(),
            start: 0,
            end: 0,
            cap,
            slots,
        }
    }

    pub fn cap(&self) -> usize {
        self.cap as usize
    }

    /// Physical ring slot count (`cap + DRAFT_RING_GUARD_SLOTS`).
    pub fn slots(&self) -> i64 {
        self.slots
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> i64 {
        (self.end - self.start).max(0)
    }

    pub fn has_buffers(&self) -> bool {
        !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(|l| l.keys_pre_rope.is_some() && l.values.is_some())
    }

    /// True when this archive has allocated buffers and covers logical token
    /// prefix ending at `cached_len` (`start < cached_len <= end`).
    pub fn covers(&self, cached_len: i64) -> bool {
        cached_len > 0 && self.has_buffers() && self.start < cached_len && cached_len <= self.end
    }

    /// O(1) prefix truncation for cross-turn reuse (0 GPU work): when
    /// `new_end` lies inside `[start, end]`, moves `end = new_end`; otherwise
    /// resets logical bounds while retaining allocated buffers.
    pub fn truncate_to(&mut self, new_end: i64) {
        if new_end >= self.start && new_end <= self.end {
            self.end = new_end;
        } else {
            self.reset();
        }
    }

    /// Drop logical coverage; keep pre-allocated ring buffers.
    pub fn reset(&mut self) {
        self.start = 0;
        self.end = 0;
    }

    /// Release GPU ring buffers (e.g. when evicting excess idle lane archives).
    pub fn clear_buffers(&mut self) {
        for layer in &mut self.layers {
            layer.keys_pre_rope = None;
            layer.values = None;
        }
        self.start = 0;
        self.end = 0;
    }

    pub fn buffer_bytes(&self) -> u64 {
        self.layers.iter().fold(0u64, |sum, layer| {
            let k = layer
                .keys_pre_rope
                .as_ref()
                .map_or(0, |a| a.nbytes() as u64);
            let v = layer.values.as_ref().map_or(0, |a| a.nbytes() as u64);
            sum.saturating_add(k).saturating_add(v)
        })
    }

    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for layer in &self.layers {
            out.extend(layer.keys_pre_rope.as_ref());
            out.extend(layer.values.as_ref());
        }
    }

    /// Append `[1, HK, T, D]` `(k_pre_rope, v)` pairs for every layer at
    /// logical row `base`.
    pub fn append(&mut self, base: i64, pre_rope_kv: &[(MxArray, MxArray)]) -> Result<()> {
        if pre_rope_kv.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "DraftKvArchive append layer mismatch: {} != {}",
                pre_rope_kv.len(),
                self.layers.len()
            )));
        }
        if pre_rope_kv.is_empty() {
            return Ok(());
        }
        let orig_rows = pre_rope_kv[0].0.shape_at(2)?;
        if orig_rows == 0 {
            return Ok(());
        }
        let (base, skip, rows) = if orig_rows > self.cap {
            (
                base + (orig_rows - self.cap),
                orig_rows - self.cap,
                self.cap,
            )
        } else {
            (base, 0, orig_rows)
        };
        if base != self.end || rows == self.cap {
            self.start = base;
            self.end = base;
        }
        let slot = base.rem_euclid(self.slots);
        let first = rows.min(self.slots - slot);
        for (layer, (k_in, v_in)) in self.layers.iter_mut().zip(pre_rope_kv.iter()) {
            let sliced;
            let (k_src, v_src) = if skip > 0 {
                sliced = (
                    k_in.slice_axis(2, skip, orig_rows)?,
                    v_in.slice_axis(2, skip, orig_rows)?,
                );
                (&sliced.0, &sliced.1)
            } else {
                (k_in, v_in)
            };
            if layer.keys_pre_rope.is_none() || layer.values.is_none() {
                let mk_buf = |arr: &MxArray| -> Result<MxArray> {
                    MxArray::zeros(
                        &[
                            arr.shape_at(0)?,
                            arr.shape_at(1)?,
                            self.slots,
                            arr.shape_at(3)?,
                        ],
                        Some(arr.dtype()?),
                    )
                };
                layer.keys_pre_rope = Some(mk_buf(k_src)?);
                layer.values = Some(mk_buf(v_src)?);
            }
            let (Some(bk), Some(bv)) = (&layer.keys_pre_rope, &layer.values) else {
                return Err(Error::from_reason("DraftKvArchive missing buffers"));
            };
            if first == rows {
                let (nk, nv) =
                    store_kv_pair_or_fallback(bk, bv, slot, k_src, v_src, "DraftKvArchive")?;
                layer.keys_pre_rope = Some(nk);
                layer.values = Some(nv);
            } else {
                let (nk1, nv1) = store_kv_pair_or_fallback(
                    bk,
                    bv,
                    slot,
                    &k_src.slice_axis(2, 0, first)?,
                    &v_src.slice_axis(2, 0, first)?,
                    "DraftKvArchive",
                )?;
                let (nk2, nv2) = store_kv_pair_or_fallback(
                    &nk1,
                    &nv1,
                    0,
                    &k_src.slice_axis(2, first, rows)?,
                    &v_src.slice_axis(2, first, rows)?,
                    "DraftKvArchive",
                )?;
                layer.keys_pre_rope = Some(nk2);
                layer.values = Some(nv2);
            }
        }
        self.end = base + rows;
        self.start = self.start.max(self.end - self.cap);
        Ok(())
    }

    fn overwritten_live_slot_ranges(&self, base: i64, append_rows: i64) -> Vec<(i64, i64)> {
        if !self.has_buffers() {
            return Vec::new();
        }
        overwritten_ring_slot_ranges(
            self.start,
            self.end,
            self.slots,
            self.cap,
            base,
            append_rows,
        )
    }

    fn snapshot_for_append(&self, base: i64, append_rows: i64) -> Result<DraftArchiveRollback> {
        let overwritten = self.overwritten_live_slot_ranges(base, append_rows);
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mut saved_segments = Vec::with_capacity(overwritten.len());
            if !overwritten.is_empty()
                && let (Some(keys), Some(values)) = (&layer.keys_pre_rope, &layer.values)
            {
                let k_cap = keys.shape_at(2)?;
                let v_cap = values.shape_at(2)?;
                for &(lo, hi) in &overwritten {
                    if lo < 0 || hi > k_cap || hi > v_cap {
                        return Err(Error::from_reason(format!(
                            "DraftKvArchive snapshot out of bounds: range=[{lo}, {hi}), k_cap={k_cap}, v_cap={v_cap}"
                        )));
                    }
                    let saved_k = keys.slice_axis(2, lo, hi)?.deep_copy()?;
                    let saved_v = values.slice_axis(2, lo, hi)?.deep_copy()?;
                    saved_segments.push((lo, saved_k, saved_v));
                }
            }
            layers.push(DraftArchiveLayerRollback {
                prev_keys: layer.keys_pre_rope.clone(),
                prev_values: layer.values.clone(),
                saved_segments,
            });
        }
        Ok(DraftArchiveRollback {
            layers,
            prev_start: self.start,
            prev_end: self.end,
        })
    }

    fn restore_append_rollback(&mut self, rollback: DraftArchiveRollback) -> Result<bool> {
        if rollback.layers.len() != self.layers.len() {
            self.reset();
            return Err(Error::from_reason(format!(
                "DraftKvArchive rollback layer count {} != {}",
                rollback.layers.len(),
                self.layers.len()
            )));
        }
        self.start = rollback.prev_start;
        self.end = rollback.prev_end;
        let mut restored_segments = false;
        for (layer, saved) in self.layers.iter_mut().zip(rollback.layers) {
            layer.keys_pre_rope = saved.prev_keys;
            layer.values = saved.prev_values;
            if !saved.saved_segments.is_empty() {
                restored_segments = true;
                for (lo, saved_k, saved_v) in saved.saved_segments {
                    let (Some(bk), Some(bv)) = (&layer.keys_pre_rope, &layer.values) else {
                        return Err(Error::from_reason(
                            "DraftKvArchive rollback missing ring buffers",
                        ));
                    };
                    let (nk, nv) = store_kv_pair_or_fallback(
                        bk,
                        bv,
                        lo,
                        &saved_k,
                        &saved_v,
                        "DraftKvArchive",
                    )?;
                    layer.keys_pre_rope = Some(nk);
                    layer.values = Some(nv);
                }
            }
        }
        Ok(restored_segments)
    }
}

/// One draft layer's attention context (Splash `draft_attention_split_phase`):
/// a ring of `slots` K and V rows, row p at slot p % slots, whose live rows
/// are the newest `window_rows` (`sliding_window - 1`), logical rows `[start, end)`.
/// The buffers hold `reserve` rows past the ring, where a proposal's block lands.
/// Appends write their slots in place (`mlx_kv_store_rows`), and the attention reads
/// the buffers in place, so neither the commit nor the propose copies the
/// window, and nothing ever grows.
pub struct DraftKvWindow {
    pub keys: Option<MxArray>,
    pub values: Option<MxArray>,
    pub start: i64,
    pub end: i64,
    slots: i64,
    window_rows: i64,
    reserve: i64,
}

/// Saved pre-append state of one [`DraftKvWindow`], including eagerly
/// materialized deep copies of any live ring slot ranges that an in-place
/// append of `append_rows` will overwrite.
pub struct DraftWindowRollback {
    prev_keys: Option<MxArray>,
    prev_values: Option<MxArray>,
    prev_start: i64,
    prev_end: i64,
    /// Disjoint `(slot_offset, saved_keys, saved_values)` slices copied from
    /// live ring slots that the append will overwrite in place. Empty whenever
    /// the append only writes dead slots (e.g. ring not yet full).
    pub saved_segments: Vec<(i64, MxArray, MxArray)>,
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::expect_used)]
impl Clone for DraftKvWindow {
    fn clone(&self) -> Self {
        // Deep-copy and eagerly materialize ring buffers: `deep_copy` is lazy,
        // and in-place `store_rows` mutates the source window's GPU storage.
        let keys = self
            .keys
            .as_ref()
            .map(|k| k.deep_copy().expect("clone DraftKvWindow keys"));
        let values = self
            .values
            .as_ref()
            .map(|v| v.deep_copy().expect("clone DraftKvWindow values"));
        let mut to_eval = Vec::with_capacity(2);
        if let Some(ref k) = keys {
            to_eval.push(k);
        }
        if let Some(ref v) = values {
            to_eval.push(v);
        }
        if !to_eval.is_empty() {
            MxArray::eval_arrays(&to_eval).expect("eval cloned DraftKvWindow buffers");
        }
        Self {
            keys,
            values,
            start: self.start,
            end: self.end,
            slots: self.slots,
            window_rows: self.window_rows,
            reserve: self.reserve,
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Draft ring buffers allocated on this thread.
    pub static RING_ALLOCATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn note_ring_allocation() {
    #[cfg(any(test, feature = "test-hooks"))]
    RING_ALLOCATIONS.with(|count| count.set(count.get() + 1));
}

/// Where a block's attention keys come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKeys {
    /// An empty window: the block alone.
    Alone,
    /// Not wrapped: buffer rows `[start, end + rows)` are the live rows and
    /// the block in logical order.
    Linear,
    /// Wrapped: the whole ring in slot order, then the block at `slots`.
    Ring,
    /// The block does not fit past the rows: the live rows copied in
    /// logical order, then the block.
    Copied,
}

impl DraftKvWindow {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(slots: i64, reserve: i64) -> Self {
        Self::new_with_guard(slots, reserve, 0)
    }

    pub fn new_with_guard(sliding_window: i64, reserve: i64, extra_ring_slots: i64) -> Self {
        let window = sliding_window.max(2);
        let extra = extra_ring_slots.max(0);
        Self {
            keys: None,
            values: None,
            start: 0,
            end: 0,
            slots: window + extra,
            window_rows: window - 1,
            reserve: reserve.max(0),
        }
    }

    fn new_matching_geometry(other: &Self) -> Self {
        Self {
            keys: None,
            values: None,
            start: 0,
            end: 0,
            slots: other.slots,
            window_rows: other.window_rows,
            reserve: other.reserve,
        }
    }

    /// Physical ring slot count (`>= sliding_window`).
    pub fn slots(&self) -> i64 {
        self.slots
    }

    /// Live rows.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> i64 {
        self.end - self.start
    }

    pub(super) fn window(&self) -> i64 {
        self.window_rows
    }

    fn capacity(&self) -> Result<i64> {
        self.keys.as_ref().map_or(Ok(0), |keys| keys.shape_at(2))
    }

    /// Rows past `slots` have been written: live rows sit at `p % slots`.
    pub fn wrapped(&self) -> bool {
        self.end > self.slots
    }

    /// Drops the rows; the buffers stay.
    fn reset(&mut self) {
        self.start = 0;
        self.end = 0;
    }

    /// Bytes of the K and V buffers allocated so far.
    fn buffer_bytes(&self) -> u64 {
        [&self.keys, &self.values]
            .into_iter()
            .flatten()
            .fold(0u64, |sum, buffer| {
                sum.saturating_add(buffer.nbytes() as u64)
            })
    }

    /// The live rows as `[B, H, len, D]` in logical order, `None` when
    /// empty; a wrapped window is copied.
    pub fn view(&self) -> Option<(MxArray, MxArray)> {
        if self.end == self.start {
            return None;
        }
        let (keys, values) = (self.keys.as_ref()?, self.values.as_ref()?);
        if !self.wrapped() {
            return Some((
                keys.slice_axis(2, self.start, self.end).ok()?,
                values.slice_axis(2, self.start, self.end).ok()?,
            ));
        }
        let first = self.start % self.slots;
        let last = (self.end - 1) % self.slots + 1;
        let read = |buffer: &MxArray| -> Option<MxArray> {
            if first < last {
                return buffer.slice_axis(2, first, last).ok();
            }
            MxArray::concatenate(
                &buffer.slice_axis(2, first, self.slots).ok()?,
                &buffer.slice_axis(2, 0, last).ok()?,
                2,
            )
            .ok()
        };
        Some((read(keys)?, read(values)?))
    }

    /// Append `[B, H, T, D]` rows (any strides) at logical row `base`; only
    /// the newest `slots - 1` rows stay live. Rows that do not continue the
    /// window replace it.
    pub fn append(&mut self, base: i64, keys: &MxArray, values: &MxArray) -> Result<()> {
        let mut rows = keys.shape_at(2)?;
        let mut base = base;
        let tail;
        let (keys, values) = if rows > self.window() {
            let skip = rows - self.window();
            tail = (
                keys.slice_axis(2, skip, rows)?,
                values.slice_axis(2, skip, rows)?,
            );
            base += skip;
            rows = self.window();
            (&tail.0, &tail.1)
        } else {
            (keys, values)
        };
        if base != self.end || rows == self.window() {
            self.start = base;
            self.end = base;
        }
        if self.keys.is_none() || self.values.is_none() {
            let capacity = self.slots + self.reserve;
            let buffer = |rows: &MxArray| -> Result<MxArray> {
                MxArray::zeros(
                    &[
                        rows.shape_at(0)?,
                        rows.shape_at(1)?,
                        capacity,
                        rows.shape_at(3)?,
                    ],
                    Some(rows.dtype()?),
                )
            };
            self.keys = Some(buffer(keys)?);
            self.values = Some(buffer(values)?);
            note_ring_allocation();
        }
        let slot = base % self.slots;
        let first = rows.min(self.slots - slot);
        if first == rows {
            self.store_rows(slot, keys, values)?;
        } else {
            self.store_rows(
                slot,
                &keys.slice_axis(2, 0, first)?,
                &values.slice_axis(2, 0, first)?,
            )?;
            self.store_rows(
                0,
                &keys.slice_axis(2, first, rows)?,
                &values.slice_axis(2, first, rows)?,
            )?;
        }
        self.end = base + rows;
        self.start = self.start.max(self.end - self.window());
        Ok(())
    }

    pub fn block_keys(&self, rows: i64) -> Result<BlockKeys> {
        if self.end == self.start {
            return Ok(BlockKeys::Alone);
        }
        let capacity = self.capacity()?;
        Ok(if !self.wrapped() && self.end + rows <= capacity {
            BlockKeys::Linear
        } else if self.wrapped() && self.slots + rows <= capacity {
            BlockKeys::Ring
        } else {
            BlockKeys::Copied
        })
    }

    /// The buffer rows a block of `rows` attends over in place, the block
    /// last; `None` when it does not attend in place.
    pub fn block_range(&self, rows: i64) -> Result<Option<(i64, i64)>> {
        Ok(match self.block_keys(rows)? {
            BlockKeys::Linear => Some((self.start, self.end + rows)),
            BlockKeys::Ring => Some((0, self.slots + rows)),
            BlockKeys::Alone | BlockKeys::Copied => None,
        })
    }

    /// The mask of a block of `rows` queries at `query_base` over
    /// [`Self::with_block`]'s keys.
    pub fn block_mask(
        &self,
        memo: &mut SlidingMaskMemo,
        query_base: i32,
        rows: i64,
        window: i64,
        causal: bool,
    ) -> Result<Option<MxArray>> {
        match self.block_keys(rows)? {
            BlockKeys::Alone => {
                memo_sliding_mask(memo, query_base, rows, query_base, rows, window, causal)
            }
            BlockKeys::Linear | BlockKeys::Copied => {
                let start = i32::try_from(self.start)
                    .map_err(|_| Error::from_reason("DFlash2 draft window start exceeds i32"))?;
                memo_sliding_mask(
                    memo,
                    query_base,
                    rows,
                    start,
                    self.len() + rows,
                    window,
                    causal,
                )
            }
            BlockKeys::Ring => memo_ring_mask(
                memo,
                i64::from(query_base),
                rows,
                self.start,
                self.end,
                self.slots,
                window,
                causal,
            ),
        }
    }

    /// The attention keys for a block: the window, then the block's
    /// `[B, H, T, D]` rows, which land past the rows in place (one
    /// dispatch). The written rows are dead to the window and are
    /// overwritten by a later append, whose store is ordered after this one
    /// by the shared handle.
    pub fn with_block(&mut self, keys: &MxArray, values: &MxArray) -> Result<(MxArray, MxArray)> {
        let rows = keys.shape_at(2)?;
        let at = match self.block_keys(rows)? {
            BlockKeys::Alone => return Ok((keys.clone(), values.clone())),
            BlockKeys::Copied => {
                let (context_keys, context_values) = self
                    .view()
                    .ok_or_else(|| Error::from_reason("DFlash2 draft window lost its rows"))?;
                if context_keys.shape_at(0)? != keys.shape_at(0)?
                    || context_keys.shape_at(1)? != keys.shape_at(1)?
                    || context_keys.shape_at(3)? != keys.shape_at(3)?
                    || context_values.shape_at(0)? != values.shape_at(0)?
                    || context_values.shape_at(1)? != values.shape_at(1)?
                    || context_values.shape_at(3)? != values.shape_at(3)?
                {
                    return Err(Error::from_reason(
                        "DFlash2 draft window buffer shape mismatch in with_block",
                    ));
                }
                return Ok((
                    MxArray::concatenate(&context_keys, keys, 2)?,
                    MxArray::concatenate(&context_values, values, 2)?,
                ));
            }
            BlockKeys::Linear => self.end,
            BlockKeys::Ring => self.slots,
        };
        self.store_rows(at, keys, values)?;
        let (from, to) = self
            .block_range(rows)?
            .ok_or_else(|| Error::from_reason("DFlash2 draft block lost its range"))?;
        let (Some(buffer_keys), Some(buffer_values)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason("DFlash2 draft window lost its buffers"));
        };
        Ok((
            buffer_keys.slice_axis(2, from, to)?,
            buffer_values.slice_axis(2, from, to)?,
        ))
    }

    /// Write `keys` / `values` rows at `offset` in place and adopt the store
    /// primitive's handles (same buffers); without Metal, slice_update.
    fn store_rows(&mut self, offset: i64, keys: &MxArray, values: &MxArray) -> Result<()> {
        let (Some(buffer_keys), Some(buffer_values)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason("DFlash2 draft window has no buffers"));
        };
        let (new_k, new_v) = store_kv_pair_or_fallback(
            buffer_keys,
            buffer_values,
            offset,
            keys,
            values,
            "DFlash2 draft window",
        )?;
        self.keys = Some(new_k);
        self.values = Some(new_v);
        Ok(())
    }

    /// Compute the disjoint contiguous ring-slot ranges `[lo, hi)` in
    /// `[0, self.slots)` that are currently live in `[self.start, self.end)`
    /// AND will be written by [`Self::append`] for `append_rows` rows at `base`.
    fn overwritten_live_slot_ranges(&self, base: i64, append_rows: i64) -> Vec<(i64, i64)> {
        if self.keys.is_none() || self.values.is_none() {
            return Vec::new();
        }
        overwritten_ring_slot_ranges(
            self.start,
            self.end,
            self.slots,
            self.window(),
            base,
            append_rows,
        )
    }

    /// Capture a pre-append rollback snapshot for `append_rows` starting at
    /// `base`. Copies only live ring slots that would be overwritten in place;
    /// caller must evaluate all `saved_segments` before mutating the buffer.
    fn snapshot_for_append(&self, base: i64, append_rows: i64) -> Result<DraftWindowRollback> {
        let overwritten = self.overwritten_live_slot_ranges(base, append_rows);
        let mut saved_segments = Vec::with_capacity(overwritten.len());
        if !overwritten.is_empty()
            && let (Some(keys), Some(values)) = (&self.keys, &self.values)
        {
            let k_cap = keys.shape_at(2)?;
            let v_cap = values.shape_at(2)?;
            for (lo, hi) in overwritten {
                if lo < 0 || hi > k_cap || hi > v_cap {
                    return Err(Error::from_reason(format!(
                        "DFlash2 draft window snapshot out of bounds: range=[{lo}, {hi}), k_cap={k_cap}, v_cap={v_cap}"
                    )));
                }
                let saved_k = keys.slice_axis(2, lo, hi)?.deep_copy()?;
                let saved_v = values.slice_axis(2, lo, hi)?.deep_copy()?;
                saved_segments.push((lo, saved_k, saved_v));
            }
        }
        Ok(DraftWindowRollback {
            prev_keys: self.keys.clone(),
            prev_values: self.values.clone(),
            prev_start: self.start,
            prev_end: self.end,
            saved_segments,
        })
    }

    /// Restore a [`DraftWindowRollback`]; returns `true` when saved segments
    /// were written back into the ring buffers and require an eval barrier.
    fn restore_append_rollback(&mut self, rollback: DraftWindowRollback) -> Result<bool> {
        self.keys = rollback.prev_keys;
        self.values = rollback.prev_values;
        self.start = rollback.prev_start;
        self.end = rollback.prev_end;
        let restored_segments = !rollback.saved_segments.is_empty();
        for (lo, saved_k, saved_v) in rollback.saved_segments {
            self.store_rows(lo, &saved_k, &saved_v)?;
        }
        Ok(restored_segments)
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.extend(self.keys.as_ref());
        out.extend(self.values.as_ref());
    }
}

/// One segment's draft K/V for every layer, projected at `base` and not yet
/// stored: `(keys, values)` per layer as `[B, HK, rows, D]`, plus optional
/// post-`k_norm`, pre-RoPE `(k_pre_rope, values)` pairs when [`DraftKvArchive`]
/// is active.
pub struct ProjectedContext {
    base: i32,
    rows: i64,
    kv: Vec<(MxArray, MxArray)>,
    pre_rope_kv: Option<Vec<(MxArray, MxArray)>>,
}

impl ProjectedContext {
    pub(super) fn new(
        base: i32,
        rows: i64,
        kv: Vec<(MxArray, MxArray)>,
        pre_rope_kv: Option<Vec<(MxArray, MxArray)>>,
    ) -> Self {
        Self {
            base,
            rows,
            kv,
            pre_rope_kv,
        }
    }
}

/// Fallible, production-safe rollback snapshot for [`DFlash2ContextCache`]
/// across an in-place `append` / `append_batched` call.
///
/// Captures O(1) handle clones when the ring is not overwriting live slots,
/// and eagerly copies only the `<= append_rows` overwritten ring rows when
/// the ring wraps over live entries.
pub struct DFlash2AppendRollback {
    #[cfg(not(feature = "test-hooks"))]
    layers: Vec<DraftWindowRollback>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub layers: Vec<DraftWindowRollback>,
    archive: Option<DraftArchiveRollback>,
    prev_mask_memo: SlidingMaskMemo,
    prev_logical_len: i32,
    prev_kv_end: i32,
    prev_token_history_len: usize,
    prev_wide_vocab: bool,
}

impl DFlash2AppendRollback {
    /// Collect every saved overwritten-slot array across all layers that must
    /// be materialized before in-place `append` / `append_batched` mutates the
    /// ring buffers.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn collect_saved_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.collect_saved_arrays_inner(out);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn collect_saved_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.collect_saved_arrays_inner(out);
    }

    fn collect_saved_arrays_inner<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for layer in &self.layers {
            for (_, k, v) in &layer.saved_segments {
                out.push(k);
                out.push(v);
            }
        }
        if let Some(archive) = &self.archive {
            for layer in &archive.layers {
                for (_, k, v) in &layer.saved_segments {
                    out.push(k);
                    out.push(v);
                }
            }
        }
    }
}

pub struct DFlash2ContextCache {
    #[cfg(not(feature = "test-hooks"))]
    pub(super) layers: Vec<DraftKvWindow>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub layers: Vec<DraftKvWindow>,
    /// Optional 16K-token pre-RoPE Draft KV Archive (enabled on CUDA fast when
    /// memory budget permits).
    pub(super) archive: Option<DraftKvArchive>,
    /// Optional virtual 2,048-slot retrieved window populated from `archive`
    /// using Layer 39 QSA block selection + contiguous non-negative RoPE.
    pub(super) virtual_windows: Option<Vec<DraftKvWindow>>,
    /// Logical token count `end` at which `virtual_windows` was last refreshed.
    virtual_refresh_end: i64,
    /// Logical token count `end` at which a virtual window refresh was last
    /// attempted (succeeded or skipped), or `-1` when no cooldown is active.
    virtual_refresh_attempt_end: i64,
    /// Number of archived 4-token blocks packed by the most recent refresh.
    last_retrieved_blocks: usize,
    /// The sliding mask depends only on the window/block geometry, which
    /// repeats once the window is full, so it is built once and reused.
    pub(super) mask_memo: SlidingMaskMemo,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) logical_len: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub logical_len: i32,
    /// Position one past the newest row the windows hold. `record_only`
    /// advances `logical_len` alone, so the windows do not end at
    /// `logical_len` until enough later rows are appended.
    #[cfg(not(feature = "test-hooks"))]
    kv_end: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub kv_end: i32,
    /// Exact token prefix represented by every layer cache above.
    ///
    /// A length alone is not cache provenance: an unrelated paged request can
    /// end at the same position. Keep the ids beside the draft K/V so a warm
    /// DFlash2 continuation is admitted only for the prefix that produced it.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) token_history: Vec<u32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub token_history: Vec<u32>,
    /// Target vocabulary size (`config.vocab_size`), used to select the
    /// model-appropriate adaptive spanned vocabulary range.
    vocab_size: usize,
    /// True once any prompt, accepted, or anchor token falls outside this
    /// model's spanned draft vocabulary (e.g. Qwen3.8 `[0, 98_304) U [248_032, 248_320)`
    /// or Inkling-2-Mini `[0, low_end) U [199_936, 200_058)`).
    #[cfg(not(feature = "test-hooks"))]
    wide_vocab: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub wide_vocab: bool,
    /// Saved per-layer `(keys, values)` ring handles captured before a batched
    /// `propose_with_batched` call mutates `DraftKvWindow` in place via
    /// `with_block`. Restoring them drops any lazy `KvStoreRows` handles whose
    /// inputs depend on a failed shared batched forward graph before solo retry.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) pre_propose_handles: Option<Vec<(Option<MxArray>, Option<MxArray>)>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub pre_propose_handles: Option<Vec<(Option<MxArray>, Option<MxArray>)>>,
    /// Parallel saved `(keys, values)` ring handles for `virtual_windows`.
    pre_propose_virtual_handles: Option<Vec<(Option<MxArray>, Option<MxArray>)>>,
}

#[cfg(any(test, feature = "test-hooks"))]
impl Clone for DFlash2ContextCache {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            archive: self.archive.clone(),
            virtual_windows: self.virtual_windows.clone(),
            virtual_refresh_end: self.virtual_refresh_end,
            virtual_refresh_attempt_end: self.virtual_refresh_attempt_end,
            last_retrieved_blocks: self.last_retrieved_blocks,
            mask_memo: self.mask_memo.clone(),
            logical_len: self.logical_len,
            kv_end: self.kv_end,
            token_history: self.token_history.clone(),
            vocab_size: self.vocab_size,
            wide_vocab: self.wide_vocab,
            pre_propose_handles: None,
            pre_propose_virtual_handles: None,
        }
    }
}

impl DFlash2ContextCache {
    pub fn new(config: &DFlash2Config) -> Self {
        Self::new_with_guard_slots(config, 0)
    }

    /// Create a draft context cache whose physical ring allocates
    /// `sliding_window + block_size + 1 + guard_slots` slots when
    /// `guard_slots > 0` (retaining at most `sliding_window - 1` live rows).
    /// Leaving at least `block_size + 1 + guard_slots + 1` dead slots ahead of
    /// `start % slots` ensures normal decode appends never overwrite live slots
    /// across wraparound, eliminating the pre-append rollback GPU sync.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new_with_guard_slots(config: &DFlash2Config, guard_slots: usize) -> Self {
        Self::new_with_guard_slots_inner(config, guard_slots)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new_with_guard_slots(config: &DFlash2Config, guard_slots: usize) -> Self {
        Self::new_with_guard_slots_inner(config, guard_slots)
    }

    fn new_with_guard_slots_inner(config: &DFlash2Config, guard_slots: usize) -> Self {
        let reserve = config.block_size as i64 + 1;
        let extra = if guard_slots > 0 {
            reserve + guard_slots as i64
        } else {
            0
        };
        Self {
            layers: (0..config.num_hidden_layers)
                .map(|_| {
                    DraftKvWindow::new_with_guard(config.sliding_window as i64, reserve, extra)
                })
                .collect(),
            archive: None,
            virtual_windows: None,
            virtual_refresh_end: 0,
            virtual_refresh_attempt_end: -1,
            last_retrieved_blocks: 0,
            mask_memo: None,
            logical_len: 0,
            kv_end: 0,
            token_history: Vec::new(),
            vocab_size: config.vocab_size,
            wide_vocab: false,
            pre_propose_handles: None,
            pre_propose_virtual_handles: None,
        }
    }

    /// Clear any active virtual retrieved windows and reset refresh/block-count
    /// metadata so callers never observe stale `last_retrieved_blocks`.
    fn invalidate_virtual_windows(&mut self) {
        self.virtual_windows = None;
        self.virtual_refresh_end = 0;
        self.virtual_refresh_attempt_end = -1;
        self.last_retrieved_blocks = 0;
        self.pre_propose_virtual_handles = None;
    }

    /// Enable the long-context pre-RoPE Draft KV Archive with ring capacity
    /// `cap` (default [`DRAFT_ARCHIVE_CAP`] = 16,384). Buffers are allocated
    /// lazily on first write.
    pub fn enable_archive(&mut self, cap: usize) {
        let cap = cap.max(1);
        if self.archive.as_ref().is_some_and(|a| a.cap() == cap) {
            return;
        }
        self.archive = Some(DraftKvArchive::new(self.layers.len(), cap));
        self.invalidate_virtual_windows();
    }

    /// Configured archive capacity in tokens (`0` when archive is disabled).
    pub fn archive_cap(&self) -> usize {
        self.archive.as_ref().map_or(0, DraftKvArchive::cap)
    }

    /// Whether the long-context Draft KV Archive is enabled.
    pub fn archive_enabled(&self) -> bool {
        self.archive.is_some()
    }

    /// Finalize logical cursor, provenance, wide-vocab tracking, optional
    /// misaligned virtual-window invalidation, and saved propose handles after
    /// a batched KV store commits all ring buffers.
    pub(super) fn finish_batched_append_metadata(
        &mut self,
        next: i32,
        token_ids: &[u32],
        invalidate_virtual: bool,
    ) {
        if invalidate_virtual {
            self.invalidate_virtual_windows();
        }
        self.logical_len = next;
        self.kv_end = next;
        self.token_history.extend_from_slice(token_ids);
        self.observe_tokens(token_ids);
        self.pre_propose_handles = None;
        self.pre_propose_virtual_handles = None;
    }

    /// Allocated GPU bytes held by the archive ring buffers alone.
    pub fn archive_buffer_bytes(&self) -> u64 {
        self.archive
            .as_ref()
            .map_or(0, DraftKvArchive::buffer_bytes)
    }

    /// True when the archive currently holds live rows covering `[start, end)`.
    pub fn archive_has_rows(&self) -> bool {
        self.archive
            .as_ref()
            .is_some_and(|a| a.has_buffers() && a.len() > 0)
    }

    /// True when the archive has allocated buffers covering `cached_len`
    /// (`start < cached_len <= end`).
    pub fn archive_covers(&self, cached_len: i64) -> bool {
        self.archive.as_ref().is_some_and(|a| a.covers(cached_len))
    }

    /// Logical `[start, end)` range currently covered by the archive.
    pub fn archive_range(&self) -> Option<(i64, i64)> {
        self.archive.as_ref().map(|a| (a.start, a.end))
    }

    /// Release archive GPU ring buffers and drop any virtual window while
    /// keeping the archive enabled (for evicting excess idle lane archives).
    pub fn clear_archive_buffers(&mut self) {
        if let Some(archive) = self.archive.as_mut() {
            archive.clear_buffers();
        }
        self.invalidate_virtual_windows();
    }

    /// Take ownership of the archive out of this cache (leaving an empty
    /// archive shell of the same capacity if enabled) for cross-turn adoption.
    pub fn take_archive(&mut self) -> Option<DraftKvArchive> {
        let taken = self.archive.take()?;
        let cap = taken.cap();
        let num_layers = self.layers.len();
        self.archive = Some(DraftKvArchive::new(num_layers, cap));
        self.invalidate_virtual_windows();
        Some(taken)
    }

    /// Attach an adopted [`DraftKvArchive`] (e.g. truncated to `cached_len` on
    /// cross-turn `ram_state` resume), replacing any empty shell.
    pub fn attach_archive(&mut self, archive: DraftKvArchive) {
        if archive.layers.len() != self.layers.len() {
            return;
        }
        self.archive = Some(archive);
        self.invalidate_virtual_windows();
    }

    /// Number of archived 4-token blocks packed by the most recent refresh.
    pub fn last_retrieved_blocks(&self) -> usize {
        self.last_retrieved_blocks
    }

    /// Logical `[start, end)` range of the active virtual retrieved window,
    /// if valid and aligned with `self.logical_len`.
    pub fn virtual_window_range(&self) -> Option<(i64, i64)> {
        if !self.virtual_windows_valid() {
            return None;
        }
        let first = self.virtual_windows.as_ref()?.first()?;
        Some((first.start, first.end))
    }

    #[inline]
    fn archive_recent_tail_for_window(window_rows: i64) -> i64 {
        if window_rows >= ARCHIVE_RECENT_TAIL + 4 {
            ARCHIVE_RECENT_TAIL
        } else {
            (window_rows / 4).max(1)
        }
    }

    pub(super) fn virtual_windows_valid(&self) -> bool {
        let expected_end = i64::from(self.logical_len);
        self.virtual_windows.as_ref().is_some_and(|vw| {
            vw.len() == self.layers.len()
                && !vw.is_empty()
                && vw.iter().all(|w| w.end == expected_end && w.end > w.start)
        })
    }

    pub(super) fn active_windows(&self) -> &[DraftKvWindow] {
        if self.virtual_windows_valid() {
            self.virtual_windows.as_deref().unwrap_or(&self.layers)
        } else {
            &self.layers
        }
    }

    pub(super) fn active_windows_mut(&mut self) -> &mut [DraftKvWindow] {
        if self.virtual_windows_valid() {
            self.virtual_windows
                .as_deref_mut()
                .unwrap_or(&mut self.layers)
        } else {
            &mut self.layers
        }
    }

    pub(super) fn active_windows_and_mask_memo_mut(
        &mut self,
    ) -> (&mut [DraftKvWindow], &mut SlidingMaskMemo) {
        let use_virtual = self.virtual_windows_valid();
        let windows = if use_virtual {
            self.virtual_windows
                .as_deref_mut()
                .unwrap_or(&mut self.layers)
        } else {
            &mut self.layers
        };
        (windows, &mut self.mask_memo)
    }

    /// Record that a virtual window refresh attempt at the current logical
    /// length was skipped (e.g. dense QSA row with no sparse block IDs) so
    /// [`Self::needs_virtual_refresh`] backs off for [`ARCHIVE_REFRESH_INTERVAL`]
    /// tokens instead of stalling D2H every cycle.
    pub fn note_virtual_refresh_skipped(&mut self) {
        self.virtual_refresh_attempt_end = i64::from(self.logical_len);
    }

    /// True when long-context archive retrieval should refresh `virtual_windows`
    /// using the latest Layer-39 QSA selected block IDs.
    pub fn needs_virtual_refresh(&self) -> bool {
        let Some(archive) = self.archive.as_ref() else {
            return false;
        };
        let Some(first_win) = self.layers.first() else {
            return false;
        };
        let window_rows = first_win.window();
        let sliding_window = window_rows + 1;
        let end = i64::from(self.logical_len);
        if end <= sliding_window || archive.end != end || !archive.has_buffers() {
            return false;
        }
        if self.virtual_refresh_attempt_end >= 0
            && end >= self.virtual_refresh_attempt_end
            && (end - self.virtual_refresh_attempt_end) < ARCHIVE_REFRESH_INTERVAL
        {
            return false;
        }
        let recent_tail = Self::archive_recent_tail_for_window(window_rows);
        let evicted_end = end - window_rows;
        let max_ret_tokens = (window_rows - recent_tail).min(evicted_end).max(0);
        let max_blocks = ((max_ret_tokens / 4) as usize).min(ARCHIVE_MAX_BLOCKS);
        let min_blocks = if max_blocks >= ARCHIVE_MIN_BLOCKS {
            ARCHIVE_MIN_BLOCKS
        } else if max_blocks > 0 {
            1
        } else {
            0
        };
        if min_blocks == 0
            || archive.start > evicted_end
            || archive.start + (min_blocks * 4) as i64 > evicted_end
        {
            return false;
        }
        !self.virtual_windows_valid()
            || (end - self.virtual_refresh_end) >= ARCHIVE_REFRESH_INTERVAL
    }

    /// Repack up to [`ARCHIVE_MAX_BLOCKS`] (256) QSA-selected evicted 4-token
    /// blocks (`< end - window_rows`) from the 16K pre-RoPE archive + the
    /// remaining `window_rows - N_ret` (`>= 1,023`) contiguous recent tokens
    /// into `virtual_windows` with ONE contiguous non-negative RoPE pass
    /// (`virt_start = end - window_rows >= 0`), keeping all `window_rows` slots
    /// 100% populated.
    ///
    /// Returns `Ok(true)` when `virtual_windows` was refreshed, `Ok(false)` when
    /// skipped (archive disabled, short context, within refresh interval, or
    /// fewer than [`ARCHIVE_MIN_BLOCKS`] eligible evicted blocks).
    pub fn maybe_refresh_virtual_window(
        &mut self,
        model: &DFlash2Model,
        selected_blocks: &[i32],
    ) -> Result<bool> {
        if !self.needs_virtual_refresh() {
            return Ok(false);
        }
        let end = i64::from(self.logical_len);
        self.virtual_refresh_attempt_end = end;
        if selected_blocks.is_empty() {
            return Ok(false);
        }
        let Some(archive) = self.archive.as_ref() else {
            return Ok(false);
        };
        let num_layers = self.layers.len();
        if num_layers == 0 || num_layers != model.layers.len() || archive.layers.len() != num_layers
        {
            return Ok(false);
        }
        if !archive.has_buffers() {
            return Ok(false);
        }
        let window_rows = self.layers[0].window();
        let recent_tail = Self::archive_recent_tail_for_window(window_rows);
        let evicted_end = end - window_rows;
        let max_ret_tokens = (window_rows - recent_tail).min(evicted_end).max(0);
        let max_blocks = ((max_ret_tokens / 4) as usize).min(ARCHIVE_MAX_BLOCKS);
        let min_blocks = if max_blocks >= ARCHIVE_MIN_BLOCKS {
            ARCHIVE_MIN_BLOCKS
        } else {
            1
        };
        let blocks = filter_archive_blocks(
            selected_blocks,
            archive.start,
            evicted_end,
            max_blocks,
            min_blocks,
        );
        if blocks.is_empty() {
            return Ok(false);
        }

        let n_ret = (blocks.len() * 4) as i64;
        let n_recent = window_rows - n_ret;
        let recent_start = end - n_recent;
        if recent_start < archive.start || n_recent < recent_tail {
            return Ok(false);
        }
        let n_total = n_ret + n_recent;
        let virt_start = recent_start - n_ret;
        if virt_start < 0 {
            return Ok(false);
        }
        let Ok(_virt_start_i32) = i32::try_from(virt_start) else {
            return Ok(false);
        };

        let mut slot_indices = Vec::with_capacity(n_total as usize);
        for &b in &blocks {
            let base_p = i64::from(b) * 4;
            for off in 0..4i64 {
                slot_indices.push((base_p + off).rem_euclid(archive.slots) as i32);
            }
        }
        for p in recent_start..end {
            slot_indices.push(p.rem_euclid(archive.slots) as i32);
        }
        let slot_idx_arr = MxArray::from_int32(&slot_indices, &[n_total])?;
        self.apply_virtual_window_gather(model, &slot_idx_arr, virt_start, end, blocks.len())
    }

    /// Zero-D2H GPU counterpart to [`Self::maybe_refresh_virtual_window`]:
    /// builds the `[window_rows]` archive gather-index tensor directly on CUDA
    /// from Layer-39 QSA outputs `(block_ids, num_selected, row_is_dense)` at
    /// `row_idx`, then runs [`Self::apply_virtual_window_gather`] with one
    /// contiguous RoPE pass starting at `virt_start = end - window_rows`.
    ///
    /// When `row_is_dense[row_idx] != 0` or fewer than `min_blocks` evicted
    /// blocks are eligible, the GPU kernel fills `gather_indices` with the
    /// contiguous recent window `[end - window_rows, end) mod archive.slots`, so
    /// `virtual_windows` matches the contiguous sliding window bit-exact with
    /// zero host synchronization.
    pub fn maybe_refresh_virtual_window_gpu(
        &mut self,
        model: &DFlash2Model,
        block_ids: &MxArray,
        num_selected: &MxArray,
        row_is_dense: &MxArray,
        row_idx: usize,
    ) -> Result<bool> {
        if !self.needs_virtual_refresh() {
            return Ok(false);
        }
        let Some(archive) = self.archive.as_ref() else {
            return Ok(false);
        };
        let num_layers = self.layers.len();
        if num_layers == 0
            || num_layers != model.layers.len()
            || archive.layers.len() != num_layers
            || !archive.has_buffers()
        {
            return Ok(false);
        }
        let window_rows = self.layers[0].window();
        let Ok(window_rows_usize) = usize::try_from(window_rows) else {
            return Ok(false);
        };
        let end = archive.end;
        let recent_tail = Self::archive_recent_tail_for_window(window_rows);
        let evicted_end = end - window_rows;
        let virt_start = evicted_end;
        if virt_start < 0 || i32::try_from(virt_start).is_err() {
            return Ok(false);
        }
        let max_ret_tokens = (window_rows - recent_tail)
            .min(evicted_end - archive.start)
            .max(0);
        let max_blocks = ((max_ret_tokens / 4) as usize).min(ARCHIVE_MAX_BLOCKS);
        let min_blocks = if max_blocks > 0 && max_blocks < ARCHIVE_MIN_BLOCKS {
            1
        } else {
            ARCHIVE_MIN_BLOCKS
        };
        let archive_start = archive.start;
        let archive_slots = archive.slots;
        self.virtual_refresh_attempt_end = end;
        let Some(slot_idx_arr) = crate::kernels::qwen4::build_archive_gather_idx_cuda(
            block_ids,
            num_selected,
            row_is_dense,
            row_idx,
            archive_start,
            end,
            archive_slots,
            window_rows_usize,
            max_blocks,
            min_blocks,
        )?
        else {
            return Ok(false);
        };
        self.apply_virtual_window_gather(model, &slot_idx_arr, virt_start, end, 0)
    }

    /// Gather pre-RoPE K and V from `self.archive` at `slot_idx_arr` (`[window_rows]`
    /// int32), apply one contiguous RoPE pass starting at `virt_start`, and populate
    /// `self.virtual_windows` with the resulting virtual window ending at `end`.
    pub(crate) fn apply_virtual_window_gather(
        &mut self,
        model: &DFlash2Model,
        slot_idx_arr: &MxArray,
        virt_start: i64,
        end: i64,
        retrieved_blocks: usize,
    ) -> Result<bool> {
        if virt_start < 0 {
            return Ok(false);
        }
        let Ok(virt_start_i32) = i32::try_from(virt_start) else {
            return Ok(false);
        };
        let Some(archive) = self.archive.as_ref() else {
            return Ok(false);
        };
        let num_layers = self.layers.len();
        if num_layers == 0 || num_layers != model.layers.len() || archive.layers.len() != num_layers
        {
            return Ok(false);
        }

        let mut gathered_k = Vec::with_capacity(num_layers);
        let mut gathered_v = Vec::with_capacity(num_layers);
        for layer in &archive.layers {
            let (Some(k_buf), Some(v_buf)) = (&layer.keys_pre_rope, &layer.values) else {
                return Ok(false);
            };
            gathered_k.push(k_buf.take(slot_idx_arr, 2)?);
            gathered_v.push(v_buf.take(slot_idx_arr, 2)?);
        }

        // Virtual positions `[virt_start, virt_start + n_total)` are strictly
        // contiguous and `>= 0` (retrieved blocks occupy `[virt_start, recent_start)`
        // and recent tokens sit at their exact true positions `[recent_start, end)`),
        // so ONE scalar-offset `RoPE::forward` across all stacked layers handles
        // both retrieved and recent tokens in a single dispatch.
        let first_attn = &model.layers[0].attention;
        let uniform_rope = model.layers.iter().all(|l| {
            l.attention.num_kv_heads == first_attn.num_kv_heads
                && l.attention.head_dim == first_attn.head_dim
                && l.attention.rope.dims() == first_attn.rope.dims()
                && l.attention.rope.traditional() == first_attn.rope.traditional()
                && l.attention.rope.base() == first_attn.rope.base()
                && l.attention.rope.scale() == first_attn.rope.scale()
                && !l.attention.rope.has_custom_freqs()
        });
        let roped_layers = if num_layers == 1 {
            vec![
                first_attn
                    .rope
                    .forward(&gathered_k[0], Some(virt_start_i32))?,
            ]
        } else if uniform_rope {
            let all_k = MxArray::concatenate_many(gathered_k.iter().collect(), Some(1))?;
            let roped = first_attn.rope.forward(&all_k, Some(virt_start_i32))?;
            let head_bounds: Vec<i64> = (1..num_layers as i64)
                .map(|i| i * first_attn.num_kv_heads)
                .collect();
            roped.split_sections(&head_bounds, 1)?
        } else {
            let mut out = Vec::with_capacity(num_layers);
            for (layer, k_g) in model.layers.iter().zip(&gathered_k) {
                out.push(layer.attention.rope.forward(k_g, Some(virt_start_i32))?);
            }
            out
        };

        let mut v_wins = self.virtual_windows.take().unwrap_or_else(|| {
            self.layers
                .iter()
                .map(DraftKvWindow::new_matching_geometry)
                .collect()
        });
        self.virtual_refresh_end = 0;
        self.last_retrieved_blocks = 0;
        self.pre_propose_virtual_handles = None;
        if v_wins.len() != num_layers {
            v_wins = self
                .layers
                .iter()
                .map(DraftKvWindow::new_matching_geometry)
                .collect();
        }
        for ((vw, k_r), v_g) in v_wins
            .iter_mut()
            .zip(roped_layers.iter())
            .zip(gathered_v.iter())
        {
            vw.reset();
            vw.append(virt_start, k_r, v_g)?;
        }
        self.virtual_windows = Some(v_wins);
        self.virtual_refresh_end = end;
        self.last_retrieved_blocks = retrieved_blocks;
        self.mask_memo = None;
        self.pre_propose_handles = None;
        self.pre_propose_virtual_handles = None;
        Ok(true)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn save_pre_propose_handles(&mut self) {
        self.save_pre_propose_handles_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn save_pre_propose_handles(&mut self) {
        self.save_pre_propose_handles_inner();
    }

    fn save_pre_propose_handles_inner(&mut self) {
        self.pre_propose_handles = Some(
            self.layers
                .iter()
                .map(|window| (window.keys.clone(), window.values.clone()))
                .collect(),
        );
        self.pre_propose_virtual_handles = self.virtual_windows.as_ref().map(|vw| {
            vw.iter()
                .map(|window| (window.keys.clone(), window.values.clone()))
                .collect()
        });
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn restore_pre_propose_handles(&mut self) {
        self.restore_pre_propose_handles_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn restore_pre_propose_handles(&mut self) {
        self.restore_pre_propose_handles_inner();
    }

    fn restore_pre_propose_handles_inner(&mut self) {
        if let Some(saved) = self.pre_propose_handles.take() {
            for (window, (keys, values)) in self.layers.iter_mut().zip(saved) {
                window.keys = keys;
                window.values = values;
            }
        }
        if let Some(saved_v) = self.pre_propose_virtual_handles.take()
            && let Some(v_wins) = self.virtual_windows.as_mut()
        {
            for (window, (keys, values)) in v_wins.iter_mut().zip(saved_v) {
                window.keys = keys;
                window.values = values;
            }
        }
    }

    pub(crate) fn clear_pre_propose_handles(&mut self) {
        self.pre_propose_handles = None;
        self.pre_propose_virtual_handles = None;
    }

    /// True if appending `append_rows` at `self.logical_len` would overwrite
    /// any currently live ring slots in any layer (requiring a synchronous
    /// WAR-safe rollback copy before an in-place `append_batched`).
    pub fn will_overwrite_live_slots(&self, append_rows: usize) -> bool {
        let Ok(rows) = i64::try_from(append_rows) else {
            return true;
        };
        let base = i64::from(self.logical_len);
        self.layers
            .iter()
            .any(|window| !window.overwritten_live_slot_ranges(base, rows).is_empty())
            || self
                .archive
                .as_ref()
                .is_some_and(|a| !a.overwritten_live_slot_ranges(base, rows).is_empty())
    }

    /// Build a lazy pre-append rollback snapshot for `append_rows` rows without
    /// evaluating any saved overwritten-slot copies yet.
    ///
    /// Callers batching multiple lanes MUST materialize all lanes' saved arrays
    /// via [`Self::materialize_append_rollbacks`] (or
    /// [`DFlash2AppendRollback::collect_saved_arrays`]) in one synchronous eval
    /// barrier BEFORE any in-place `append` / `append_batched` mutates the ring
    /// buffers.
    ///
    /// Why synchronous eval instead of `async_eval` (`flush_graph_barrier`):
    /// MLX allocates Metal buffers with `MTLResourceHazardTrackingModeUntracked`,
    /// and `metal::CommandEncoder::end_encoding()` only inserts cross-encoder
    /// fences for RAW/WAW (`prev_ce_outputs_`), NOT WAR (Write-After-Read)
    /// across `async_eval`'s `finalize()` commit boundary. An async snapshot
    /// copy reading a ring buffer followed by in-place `KvStoreRows` writing
    /// that ring buffer in the next command buffer can race on Apple Silicon.
    /// Batching all lanes into one synchronous eval preserves WAR safety while
    /// reducing N per-lane blocking GPU waits to 1 (and 0 waits when pre-wrap).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn snapshot_for_append_lazy(
        &self,
        append_rows: usize,
    ) -> Result<DFlash2AppendRollback> {
        self.snapshot_for_append_lazy_inner(append_rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn snapshot_for_append_lazy(&self, append_rows: usize) -> Result<DFlash2AppendRollback> {
        self.snapshot_for_append_lazy_inner(append_rows)
    }

    fn snapshot_for_append_lazy_inner(&self, append_rows: usize) -> Result<DFlash2AppendRollback> {
        let rows = i64::try_from(append_rows).map_err(|_| {
            Error::from_reason(format!(
                "DFlash2 rollback append_rows {append_rows} exceeds i64"
            ))
        })?;
        let base = i64::from(self.logical_len);
        let mut layers = Vec::with_capacity(self.layers.len());
        for window in &self.layers {
            layers.push(window.snapshot_for_append(base, rows)?);
        }
        let archive = self
            .archive
            .as_ref()
            .map(|a| a.snapshot_for_append(base, rows))
            .transpose()?;
        Ok(DFlash2AppendRollback {
            layers,
            archive,
            prev_mask_memo: self.mask_memo.clone(),
            prev_logical_len: self.logical_len,
            prev_kv_end: self.kv_end,
            prev_token_history_len: self.token_history.len(),
            prev_wide_vocab: self.wide_vocab,
        })
    }

    /// Materialize all overwritten-slot copies across one or more lazy
    /// [`DFlash2AppendRollback`] snapshots in a single synchronous eval barrier
    /// so in-place `KvStoreRows` cannot overwrite live ring storage before the
    /// snapshot copies finish reading it. No-op (zero GPU waits) when every
    /// snapshot is pre-wrap.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn materialize_append_rollbacks(
        rollbacks: &[&DFlash2AppendRollback],
        context: &str,
    ) -> Result<()> {
        Self::materialize_append_rollbacks_inner(rollbacks, context)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn materialize_append_rollbacks(
        rollbacks: &[&DFlash2AppendRollback],
        context: &str,
    ) -> Result<()> {
        Self::materialize_append_rollbacks_inner(rollbacks, context)
    }

    fn materialize_append_rollbacks_inner(
        rollbacks: &[&DFlash2AppendRollback],
        context: &str,
    ) -> Result<()> {
        let mut to_eval: Vec<&MxArray> = Vec::new();
        for rb in rollbacks {
            rb.collect_saved_arrays(&mut to_eval);
        }
        if !to_eval.is_empty() {
            if crate::accelerator::cuda_ops_available() {
                // CUDA's single default stream is strictly FIFO: submitting the
                // snapshot copies asynchronously guarantees Graph 1's ring reads
                // complete before Graph 2's in-place `KvStoreRows` writes without
                // blocking the host thread. Metal/CPU keep the synchronous eval
                // barrier for untracked Metal WAR hazards.
                MxArray::async_eval_arrays_with_context(&to_eval, context)?;
            } else {
                MxArray::eval_arrays_with_context(&to_eval, context)?;
            }
        }
        Ok(())
    }

    /// Capture a fallible rollback snapshot before an in-place `append` /
    /// `append_batched` of `append_rows` rows.
    ///
    /// When the ring is not overwriting any live slots, this performs O(1)
    /// handle clones with zero GPU copies and zero evaluations. When the ring
    /// is full and wrapping, only the `<= append_rows` overwritten live ring
    /// rows per layer are deep-copied and eagerly materialized in one eval
    /// barrier before the append mutates the buffers in place.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn snapshot_for_append(&self, append_rows: usize) -> Result<DFlash2AppendRollback> {
        let rollback = self.snapshot_for_append_lazy(append_rows)?;
        Self::materialize_append_rollbacks(&[&rollback], "dflash2::snapshot_for_append")?;
        Ok(rollback)
    }

    /// Restore a [`DFlash2AppendRollback`] captured prior to an in-place
    /// append, writing back any overwritten wrapped ring slots and evaluating
    /// the restore barrier so GPU buffers are bit-exact before the next
    /// proposal. On error, resets the cache so no half-restored state remains.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn restore_append_rollback(
        &mut self,
        rollback: DFlash2AppendRollback,
    ) -> Result<()> {
        self.restore_append_rollback_inner(rollback)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn restore_append_rollback(&mut self, rollback: DFlash2AppendRollback) -> Result<()> {
        self.restore_append_rollback_inner(rollback)
    }

    fn restore_append_rollback_inner(&mut self, rollback: DFlash2AppendRollback) -> Result<()> {
        if rollback.layers.len() != self.layers.len() {
            self.reset();
            return Err(Error::from_reason(format!(
                "DFlash2 rollback layer count {} != cache layers {}",
                rollback.layers.len(),
                self.layers.len()
            )));
        }
        if self.token_history.len() < rollback.prev_token_history_len {
            self.reset();
            return Err(Error::from_reason(format!(
                "DFlash2 rollback token history length {} exceeds current {}",
                rollback.prev_token_history_len,
                self.token_history.len()
            )));
        }
        let mut any_restored_segments = false;
        for (window, saved) in self.layers.iter_mut().zip(rollback.layers) {
            match window.restore_append_rollback(saved) {
                Ok(restored) => any_restored_segments |= restored,
                Err(err) => {
                    self.reset();
                    return Err(err);
                }
            }
        }
        if let (Some(archive), Some(saved_arch)) = (self.archive.as_mut(), rollback.archive) {
            match archive.restore_append_rollback(saved_arch) {
                Ok(restored) => any_restored_segments |= restored,
                Err(err) => {
                    self.reset();
                    return Err(err);
                }
            }
        }
        self.invalidate_virtual_windows();
        self.mask_memo = rollback.prev_mask_memo;
        self.logical_len = rollback.prev_logical_len;
        self.kv_end = rollback.prev_kv_end;
        self.token_history.truncate(rollback.prev_token_history_len);
        self.wide_vocab = rollback.prev_wide_vocab;
        self.pre_propose_handles = None;
        if any_restored_segments {
            let mut to_eval = Vec::new();
            self.collect_arrays(&mut to_eval);
            if !to_eval.is_empty()
                && let Err(err) =
                    MxArray::eval_arrays_with_context(&to_eval, "dflash2::restore_append_rollback")
            {
                self.reset();
                return Err(err);
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn observe_token(&mut self, token: u32) {
        self.observe_token_inner(token);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn observe_token(&mut self, token: u32) {
        self.observe_token_inner(token);
    }

    fn observe_token_inner(&mut self, token: u32) {
        if !self.wide_vocab && is_wide_vocab_token_for(self.vocab_size, token) {
            self.wide_vocab = true;
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn observe_tokens(&mut self, token_ids: &[u32]) {
        self.observe_tokens_inner(token_ids);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn observe_tokens(&mut self, token_ids: &[u32]) {
        self.observe_tokens_inner(token_ids);
    }

    fn observe_tokens_inner(&mut self, token_ids: &[u32]) {
        if !self.wide_vocab
            && token_ids
                .iter()
                .any(|&t| is_wide_vocab_token_for(self.vocab_size, t))
        {
            self.wide_vocab = true;
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn wide_vocab(&self) -> bool {
        self.wide_vocab
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn wide_vocab(&self) -> bool {
        self.wide_vocab
    }

    /// Splash `DFlashDraft::vocabulary` 64-token sliding window: returns `true`
    /// (use full wide vocabulary) when `anchor` or any of the last
    /// `SPANNED_VOCAB_WINDOW - 1` (63) tokens in `token_history` lies outside
    /// `layout`'s narrow span `[0, low_end) U [high_start, valid_vocab_size)`.
    /// Once 64 consecutive tokens stay in the subset, the draft automatically
    /// recovers the fast spanned head.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn wide_vocab_window(
        &self,
        layout: super::spanned_head::SpannedVocabLayout,
        anchor: u32,
    ) -> bool {
        self.wide_vocab_window_inner(layout, anchor)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn wide_vocab_window(
        &self,
        layout: super::spanned_head::SpannedVocabLayout,
        anchor: u32,
    ) -> bool {
        self.wide_vocab_window_inner(layout, anchor)
    }

    fn wide_vocab_window_inner(
        &self,
        layout: super::spanned_head::SpannedVocabLayout,
        anchor: u32,
    ) -> bool {
        if layout.is_wide_token(anchor) {
            return true;
        }
        let tail_limit = super::spanned_head::SPANNED_VOCAB_WINDOW.saturating_sub(1);
        let start = self.token_history.len().saturating_sub(tail_limit);
        self.token_history[start..]
            .iter()
            .any(|&tok| layout.is_wide_token(tok))
    }

    pub fn append(
        &mut self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        let projected = self.project(model, fused_context, base)?;
        self.append_projected(projected, token_ids)
    }

    /// Every layer's draft K/V for `fused_context` rows at `base`, the
    /// context's next position; `append_projected` stores them.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn project(
        &self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<ProjectedContext> {
        self.project_inner(model, fused_context, base)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project(
        &self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<ProjectedContext> {
        self.project_inner(model, fused_context, base)
    }

    fn project_inner(
        &self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<ProjectedContext> {
        if base != self.logical_len {
            return Err(Error::from_reason(format!(
                "DFlash2 context append starts at {base}, expected {}",
                self.logical_len
            )));
        }
        if usize::try_from(self.logical_len).ok() != Some(self.token_history.len()) {
            return Err(Error::from_reason(format!(
                "DFlash2 context provenance length {} does not match logical length {}",
                self.token_history.len(),
                self.logical_len
            )));
        }
        if self.archive.is_some() {
            let triples = model.project_context_rows_with_pre_rope(fused_context, base, None)?;
            let mut kv = Vec::with_capacity(triples.len());
            let mut pre_rope = Vec::with_capacity(triples.len());
            for (k_pre, k_post, v) in triples {
                kv.push((k_post, v.clone()));
                pre_rope.push((k_pre, v));
            }
            return Ok(ProjectedContext {
                base,
                rows: fused_context.shape_at(1)?,
                kv,
                pre_rope_kv: Some(pre_rope),
            });
        }
        Ok(ProjectedContext {
            base,
            rows: fused_context.shape_at(1)?,
            kv: model.project_context(fused_context, base)?,
            pre_rope_kv: None,
        })
    }

    pub(crate) fn append_projected(
        &mut self,
        projected: ProjectedContext,
        token_ids: &[u32],
    ) -> Result<()> {
        if projected.base != self.logical_len {
            return Err(Error::from_reason(format!(
                "DFlash2 context append starts at {}, expected {}",
                projected.base, self.logical_len
            )));
        }
        let rows = projected.rows as usize;
        if rows != token_ids.len() {
            return Err(Error::from_reason(format!(
                "DFlash2 context append has {rows} hidden rows for {} token ids",
                token_ids.len()
            )));
        }
        if projected.kv.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "DFlash2 context append projected {} layers for {} windows",
                projected.kv.len(),
                self.layers.len()
            )));
        }
        let next = self
            .logical_len
            .checked_add(i32::try_from(rows).map_err(|_| {
                Error::from_reason(format!(
                    "DFlash2 context append row count {rows} exceeds i32"
                ))
            })?)
            .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;
        let base_i64 = i64::from(projected.base);
        for ((keys, values), window) in projected.kv.iter().zip(self.layers.iter_mut()) {
            window.append(base_i64, keys, values)?;
        }
        if let (Some(archive), Some(pre_rope)) =
            (self.archive.as_mut(), projected.pre_rope_kv.as_ref())
        {
            archive.append(base_i64, pre_rope)?;
        }
        if let Some(v_wins) = self.virtual_windows.as_mut() {
            let aligned = v_wins.len() == projected.kv.len()
                && !v_wins.is_empty()
                && projected.rows < v_wins[0].window()
                && v_wins.iter().all(|w| w.end == base_i64);
            if aligned {
                for ((keys, values), vw) in projected.kv.iter().zip(v_wins.iter_mut()) {
                    vw.append(base_i64, keys, values)?;
                }
            } else {
                self.invalidate_virtual_windows();
            }
        }
        self.logical_len = next;
        self.kv_end = next;
        self.token_history.extend_from_slice(token_ids);
        self.observe_tokens(token_ids);
        self.pre_propose_handles = None;
        self.pre_propose_virtual_handles = None;
        Ok(())
    }

    /// Batched counterpart to [`Self::append`]: validates every lane's cursor,
    /// provenance, and layer count BEFORE mutating any ring, projects all lanes'
    /// concatenated `fused_all` (`[1, sum(token_ids_i.len()), H]`) in one batched
    /// K/V pass, and appends each lane's slice into its own sliding window.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn append_batched(
        model: &DFlash2Model,
        fused_all: &MxArray,
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<()> {
        Self::append_batched_inner(model, fused_all, lanes)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn append_batched(
        model: &DFlash2Model,
        fused_all: &MxArray,
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<()> {
        Self::append_batched_inner(model, fused_all, lanes)
    }

    fn append_batched_inner(
        model: &DFlash2Model,
        fused_all: &MxArray,
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<()> {
        if lanes.is_empty() {
            return Ok(());
        }
        let mut segments = Vec::with_capacity(lanes.len());
        let mut total_rows = 0usize;
        for (cache, token_ids) in lanes.iter() {
            let keep = token_ids.len();
            if keep == 0 {
                return Err(Error::from_reason(
                    "DFlash2ContextCache::append_batched requires non-empty token_ids per lane",
                ));
            }
            if usize::try_from(cache.logical_len).ok() != Some(cache.token_history.len()) {
                return Err(Error::from_reason(format!(
                    "DFlash2 context provenance length {} does not match logical length {}",
                    cache.token_history.len(),
                    cache.logical_len
                )));
            }
            if cache.layers.len() != model.layers.len() {
                return Err(Error::from_reason(format!(
                    "DFlash2 context layer count {} != model layers {}",
                    cache.layers.len(),
                    model.layers.len()
                )));
            }
            let keep_i32 = i32::try_from(keep).map_err(|_| {
                Error::from_reason(format!(
                    "DFlash2 context append row count {keep} exceeds i32"
                ))
            })?;
            cache
                .logical_len
                .checked_add(keep_i32)
                .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;
            segments.push((cache.logical_len, keep));
            total_rows = total_rows
                .checked_add(keep)
                .ok_or_else(|| Error::from_reason("DFlash2 batched append total rows overflow"))?;
        }
        if fused_all.shape_at(0)? != 1 || fused_all.shape_at(1)? as usize != total_rows {
            return Err(Error::from_reason(format!(
                "DFlash2ContextCache::append_batched fused_all shape {:?} does not match [1, {total_rows}, _]",
                fused_all.shape()?.as_ref()
            )));
        }

        let any_archive = lanes.iter().any(|(cache, _)| cache.archive.is_some());
        let per_lane_proj: Vec<super::LaneProjectedKv> = if any_archive {
            let per_lane_triples =
                model.project_context_batched_with_pre_rope(fused_all, &segments)?;
            lanes
                .iter()
                .zip(per_lane_triples)
                .map(|((cache, _), triples)| {
                    let mut kv = Vec::with_capacity(triples.len());
                    let mut pre_rope = if cache.archive.is_some() {
                        Some(Vec::with_capacity(triples.len()))
                    } else {
                        None
                    };
                    for (k_pre, k_post, v) in triples {
                        if let Some(ref mut pr) = pre_rope {
                            pr.push((k_pre, v.clone()));
                        }
                        kv.push((k_post, v));
                    }
                    super::LaneProjectedKv {
                        kv,
                        pre_rope_kv: pre_rope,
                    }
                })
                .collect()
        } else {
            model
                .project_context_batched(fused_all, &segments)?
                .into_iter()
                .map(|kv| super::LaneProjectedKv {
                    kv,
                    pre_rope_kv: None,
                })
                .collect()
        };

        if model.try_batched_store_lanes(lanes, &segments, &per_lane_proj)? {
            return Ok(());
        }

        for (((cache, token_ids), &(base, keep)), proj) in
            lanes.iter_mut().zip(segments.iter()).zip(per_lane_proj)
        {
            cache.append_projected(
                ProjectedContext {
                    base,
                    rows: keep as i64,
                    kv: proj.kv,
                    pre_rope_kv: proj.pre_rope_kv,
                },
                token_ids,
            )?;
        }
        Ok(())
    }

    /// Project a full eight-row verifier block, then store only its retained
    /// prefix. This schedule keeps FC and merged K/V on the M8 kernels;
    /// unretained rows never enter a cache or its token provenance.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn append_full_width_prefix(
        &mut self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        self.append_full_width_prefix_inner(model, fused_context, base, token_ids)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn append_full_width_prefix(
        &mut self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        self.append_full_width_prefix_inner(model, fused_context, base, token_ids)
    }

    fn append_full_width_prefix_inner(
        &mut self,
        model: &DFlash2Model,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        let keep = token_ids.len();
        if fused_context.shape_at(1)? != 8 || model.merged_rows() != 8 || keep == 0 || keep > 8 {
            return Err(Error::from_reason(
                "full-width DFlash2 context requires eight projected rows and 1..=8 retained rows",
            ));
        }
        if base != self.logical_len
            || usize::try_from(self.logical_len).ok() != Some(self.token_history.len())
            || self.layers.len() != model.layers.len()
        {
            return Err(Error::from_reason(
                "full-width DFlash2 context prefix has inconsistent position, token provenance, or layer count",
            ));
        }
        let next = self
            .logical_len
            .checked_add(keep as i32)
            .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;
        // Construct and validate every prefix before adopting any store handle.
        // Projection/shape failures therefore cannot partly advance a window.
        let (prefixes, pre_rope_prefixes): (
            Vec<(MxArray, MxArray)>,
            Option<Vec<(MxArray, MxArray)>>,
        ) = if self.archive.is_some() {
            let triples =
                model.project_context_rows_with_pre_rope(fused_context, base, Some(keep as i64))?;
            let mut kv = Vec::with_capacity(triples.len());
            let mut pre_rope = Vec::with_capacity(triples.len());
            for (k_pre, k_post, v) in triples {
                kv.push((k_post, v.clone()));
                pre_rope.push((k_pre, v));
            }
            (kv, Some(pre_rope))
        } else {
            (
                model.project_context_rows(fused_context, base, Some(keep as i64))?,
                None,
            )
        };
        if prefixes.len() != self.layers.len() {
            return Err(Error::from_reason(
                "full-width DFlash2 context projection lost a layer",
            ));
        }
        for (keys, values) in &prefixes {
            if keys.shape_at(2)? != keep as i64
                || values.shape()?.as_ref() != keys.shape()?.as_ref()
            {
                return Err(Error::from_reason(
                    "full-width DFlash2 context K/V geometry changed",
                ));
            }
        }
        let base_i64 = i64::from(base);
        for ((keys, values), window) in prefixes.iter().zip(self.layers.iter_mut()) {
            window.append(base_i64, keys, values)?;
        }
        if let (Some(archive), Some(pre_rope)) = (self.archive.as_mut(), pre_rope_prefixes.as_ref())
        {
            archive.append(base_i64, pre_rope)?;
        }
        if let Some(v_wins) = self.virtual_windows.as_mut() {
            let aligned = v_wins.len() == prefixes.len()
                && !v_wins.is_empty()
                && (keep as i64) < v_wins[0].window()
                && v_wins.iter().all(|w| w.end == base_i64);
            if aligned {
                for ((keys, values), vw) in prefixes.iter().zip(v_wins.iter_mut()) {
                    vw.append(base_i64, keys, values)?;
                }
            } else {
                self.invalidate_virtual_windows();
            }
        }
        self.logical_len = next;
        self.kv_end = next;
        self.token_history.extend_from_slice(token_ids);
        self.observe_tokens(token_ids);
        self.pre_propose_handles = None;
        self.pre_propose_virtual_handles = None;
        Ok(())
    }

    /// Advance logical length and token provenance WITHOUT writing draft
    /// K/V. Prefill uses this for rows older than the sliding window's
    /// retained tail: those rows would be evicted by later appends unread,
    /// so their fc fusion + per-layer K/V projections are dead work.
    pub fn record_only(&mut self, token_ids: &[u32]) -> Result<()> {
        self.logical_len = self
            .logical_len
            .checked_add(i32::try_from(token_ids.len()).map_err(|_| {
                Error::from_reason(format!(
                    "DFlash2 context skip row count {} exceeds i32",
                    token_ids.len()
                ))
            })?)
            .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;
        self.token_history.extend_from_slice(token_ids);
        self.observe_tokens(token_ids);
        self.invalidate_virtual_windows();
        self.pre_propose_handles = None;
        Ok(())
    }

    pub fn logical_len(&self) -> i32 {
        self.logical_len
    }

    /// Bytes of every layer's ring buffers allocated so far.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.buffer_bytes_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn buffer_bytes(&self) -> u64 {
        self.buffer_bytes_inner()
    }

    fn buffer_bytes_inner(&self) -> u64 {
        let base = self.layers.iter().fold(0u64, |sum, window| {
            sum.saturating_add(window.buffer_bytes())
        });
        let arch = self
            .archive
            .as_ref()
            .map_or(0, DraftKvArchive::buffer_bytes);
        let virt = self.virtual_windows.as_ref().map_or(0, |vw| {
            vw.iter()
                .fold(0u64, |sum, w| sum.saturating_add(w.buffer_bytes()))
        });
        base.saturating_add(arch).saturating_add(virt)
    }

    /// Host heap capacity (in bytes) held by the token provenance history.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn host_bytes(&self) -> u64 {
        (self.token_history.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn host_bytes(&self) -> u64 {
        (self.token_history.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64)
    }

    /// Drops every row and the provenance; the ring buffers stay for the
    /// next lane (Splash `QwenStateStorage::releaseLane`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reset(&mut self) {
        self.reset_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reset(&mut self) {
        self.reset_inner();
    }

    fn reset_inner(&mut self) {
        for window in &mut self.layers {
            window.reset();
        }
        if let Some(archive) = self.archive.as_mut() {
            archive.reset();
        }
        self.invalidate_virtual_windows();
        self.logical_len = 0;
        self.kv_end = 0;
        self.token_history.clear();
        self.wide_vocab = false;
        self.pre_propose_handles = None;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn window_views(&self) -> Vec<Option<(MxArray, MxArray)>> {
        self.layers.iter().map(DraftKvWindow::view).collect()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn virtual_window_views(&self) -> Option<Vec<Option<(MxArray, MxArray)>>> {
        self.virtual_windows
            .as_ref()
            .map(|vw| vw.iter().map(DraftKvWindow::view).collect())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn archive_layer_buffers(&self) -> Option<Vec<Option<(MxArray, MxArray)>>> {
        self.archive.as_ref().map(|arch| {
            arch.layers
                .iter()
                .map(|l| Some((l.keys_pre_rope.clone()?, l.values.clone()?)))
                .collect()
        })
    }

    pub fn token_history(&self) -> &[u32] {
        &self.token_history
    }

    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for window in &self.layers {
            window.collect_arrays(out);
        }
        if let Some(archive) = self.archive.as_ref() {
            archive.collect_arrays(out);
        }
        if let Some(v_wins) = self.virtual_windows.as_ref() {
            for vw in v_wins {
                vw.collect_arrays(out);
            }
        }
    }

    pub fn eval(&self) -> Result<()> {
        let mut arrays = Vec::new();
        self.collect_arrays(&mut arrays);
        if arrays.is_empty() {
            Ok(())
        } else {
            MxArray::eval_arrays(&arrays)
        }
    }

    pub fn async_eval(&self) -> Result<()> {
        let mut arrays = Vec::new();
        self.collect_arrays(&mut arrays);
        if arrays.is_empty() {
            Ok(())
        } else {
            MxArray::async_eval_arrays_with_context(&arrays, "dflash2::context_cache_async_eval")
        }
    }

    /// Splash `QwenStateStorage::restore` with the draft side: the ring
    /// of a state at `lineage.len()`, whose newest rows (at most the ring's
    /// `sliding_window - 1`) are projected again from `window`'s 4-bit rows
    /// into `ring`'s buffers.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn restore(
        ring: DFlash2ContextCache,
        model: &DFlash2Model,
        window: &DraftContextWindow,
        lineage: &[u32],
    ) -> Result<DFlash2ContextCache> {
        Self::restore_inner(ring, model, window, lineage, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn restore(
        ring: DFlash2ContextCache,
        model: &DFlash2Model,
        window: &DraftContextWindow,
        lineage: &[u32],
    ) -> Result<DFlash2ContextCache> {
        Self::restore_inner(ring, model, window, lineage, false)
    }

    /// Async counterpart to [`Self::restore`]: submits the restored draft KV
    /// ring asynchronously on overlap-capable GPU backends (Metal / CUDA) so
    /// prefix-hit Turn 2+ restore overlaps with subsequent suffix prefill or
    /// decode without stalling the host thread.
    ///
    /// Callers restoring from a live mutable [`DraftContextWindow`] MUST first
    /// freeze a read-only snapshot via `DraftContextWindow::detach_snapshot()`
    /// so later `store_rows` writes cannot race with the in-flight async reads.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn restore_async(
        ring: DFlash2ContextCache,
        model: &DFlash2Model,
        window: &DraftContextWindow,
        lineage: &[u32],
    ) -> Result<DFlash2ContextCache> {
        Self::restore_inner(ring, model, window, lineage, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn restore_async(
        ring: DFlash2ContextCache,
        model: &DFlash2Model,
        window: &DraftContextWindow,
        lineage: &[u32],
    ) -> Result<DFlash2ContextCache> {
        Self::restore_inner(ring, model, window, lineage, true)
    }

    fn restore_inner(
        mut ring: DFlash2ContextCache,
        model: &DFlash2Model,
        window: &DraftContextWindow,
        lineage: &[u32],
        async_eval: bool,
    ) -> Result<DFlash2ContextCache> {
        let depth = u32::try_from(lineage.len())
            .map_err(|_| Error::from_reason("DFlash2 state lineage exceeds u32"))?;
        let ring_rows = (model.config.sliding_window as u32).saturating_sub(1);
        let needed_first = depth.saturating_sub(ring_rows);
        // When a live window holds rows past `depth` (e.g. after rollback), it
        // still covers the full `[needed_first, depth)` slice as long as
        // `window.end() >= depth && window.begin() <= needed_first`. Preserve
        // exact-end partial windows (`window.end() == depth`), where `first`
        // clamps to `window.begin().max(needed_first)`.
        let covers_depth = if window.end() == depth {
            true
        } else {
            window.end() > depth && window.begin() <= needed_first
        };
        if !covers_depth || window.width() as usize != model.config.hidden_size {
            return Err(Error::from_reason(format!(
                "DFlash2 context window [{}, {}) of width {} does not cover [{needed_first}, {depth}) for the {depth}-token state",
                window.begin(),
                window.end(),
                window.width()
            )));
        }
        ring.reset();
        let first = window.begin().max(needed_first);
        ring.record_only(&lineage[..first as usize])?;
        if first < depth {
            let rows = window.load_rows(first, depth - first)?;
            let fused = rows.reshape(&[1, i64::from(depth - first), i64::from(window.width())])?;
            let projected = ring.project(model, &fused, first as i32)?;
            ring.append_projected(projected, &lineage[first as usize..])?;
            if async_eval
                && (crate::accelerator::supports_async_overlap()
                    || crate::accelerator::cuda_ops_available())
            {
                ring.async_eval()?;
            } else {
                ring.eval()?;
            }
        }
        ring.clear_pre_propose_handles();
        Ok(ring)
    }
}
