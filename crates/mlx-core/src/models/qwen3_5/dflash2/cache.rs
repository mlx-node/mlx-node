use napi::bindgen_prelude::*;

use super::DFlash2Model;
use super::config::DFlash2Config;
use super::layers::{SlidingMaskMemo, memo_ring_mask, memo_sliding_mask};
use super::spanned_head::is_wide_vocab_token_for;
use crate::array::MxArray;
use crate::models::quantized_linear::QuantizedLinear;
use crate::models::qwen3_5::draft_context::DraftContextWindow;

pub(super) fn store_window_tail(
    window: &[MxArray],
    keys: &MxArray,
    values: &MxArray,
) -> Result<Vec<MxArray>> {
    crate::kernels::kv::store_window_tail(window, keys, values)?
        .ok_or_else(|| Error::from_reason("compiled draft KV tail-store contract failed"))
}

/// Whether draft projections of the given row widths may be row-merged (and
/// the merge sliced back into views): only Tiled64 K-quant/affine linears,
/// whose kernels decode and reduce each output row the same way at any
/// width, and whose layout concatenates and slices in whole 64-row tiles, so
/// every width must be a tile multiple. A projection still on MLX's affine
/// route (no Metal, or a shape the tiled kernels do not take) is not merged:
/// its per-row `qmv` / GEMM choice follows the width.
pub(super) fn kquant_rows_merge(packed: &QuantizedLinear, widths: &[i64]) -> bool {
    use crate::models::quant_dispatch::{KQUANT_TILE_ROWS, split_kquant_layout};
    let (base_mode, tiled) = split_kquant_layout(packed.mode());
    if tiled {
        return widths.iter().all(|w| w % KQUANT_TILE_ROWS == 0);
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

/// One draft layer's attention context (Splash `draft_attention_split_phase`):
/// a ring of `slots` K and V rows, row p at slot p % slots, whose live rows
/// are the newest `window_rows` (`sliding_window - 1`), logical rows `[start, end)`.
/// The buffers hold `reserve` rows past the ring, where a proposal's block lands.
/// Appends write their slots in place (`mlx_kv_store_rows`), and the attention reads
/// the buffers in place, so neither the commit nor the propose copies the
/// window, and nothing ever grows.
pub(crate) struct DraftKvWindow {
    pub(super) keys: Option<MxArray>,
    pub(super) values: Option<MxArray>,
    pub(super) start: i64,
    pub(super) end: i64,
    slots: i64,
    window_rows: i64,
    reserve: i64,
}

/// Saved pre-append state of one [`DraftKvWindow`], including eagerly
/// materialized deep copies of any live ring slot ranges that an in-place
/// append of `append_rows` will overwrite.
pub(crate) struct DraftWindowRollback {
    prev_keys: Option<MxArray>,
    prev_values: Option<MxArray>,
    prev_start: i64,
    prev_end: i64,
    /// Disjoint `(slot_offset, saved_keys, saved_values)` slices copied from
    /// live ring slots that the append will overwrite in place. Empty whenever
    /// the append only writes dead slots (e.g. ring not yet full).
    saved_segments: Vec<(i64, MxArray, MxArray)>,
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

#[cfg(test)]
thread_local! {
    /// Draft ring buffers allocated on this thread.
    pub(crate) static RING_ALLOCATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn note_ring_allocation() {
    #[cfg(test)]
    RING_ALLOCATIONS.with(|count| count.set(count.get() + 1));
}

/// Where a block's attention keys come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockKeys {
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
    #[cfg(test)]
    pub(super) fn new(slots: i64, reserve: i64) -> Self {
        Self::new_with_guard(slots, reserve, 0)
    }

    pub(super) fn new_with_guard(sliding_window: i64, reserve: i64, extra_ring_slots: i64) -> Self {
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

    /// Physical ring slot count (`>= sliding_window`).
    pub(super) fn slots(&self) -> i64 {
        self.slots
    }

    /// Live rows.
    pub(crate) fn len(&self) -> i64 {
        self.end - self.start
    }

    fn window(&self) -> i64 {
        self.window_rows
    }

    fn capacity(&self) -> Result<i64> {
        self.keys.as_ref().map_or(Ok(0), |keys| keys.shape_at(2))
    }

    /// Rows past `slots` have been written: live rows sit at `p % slots`.
    pub(super) fn wrapped(&self) -> bool {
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
    pub(crate) fn view(&self) -> Option<(MxArray, MxArray)> {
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
    pub(super) fn append(&mut self, base: i64, keys: &MxArray, values: &MxArray) -> Result<()> {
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

    fn block_keys(&self, rows: i64) -> Result<BlockKeys> {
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
    pub(super) fn block_range(&self, rows: i64) -> Result<Option<(i64, i64)>> {
        Ok(match self.block_keys(rows)? {
            BlockKeys::Linear => Some((self.start, self.end + rows)),
            BlockKeys::Ring => Some((0, self.slots + rows)),
            BlockKeys::Alone | BlockKeys::Copied => None,
        })
    }

    /// The mask of a block of `rows` queries at `query_base` over
    /// [`Self::with_block`]'s keys.
    pub(super) fn block_mask(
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
    pub(super) fn with_block(
        &mut self,
        keys: &MxArray,
        values: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let rows = keys.shape_at(2)?;
        let at = match self.block_keys(rows)? {
            BlockKeys::Alone => return Ok((keys.clone(), values.clone())),
            BlockKeys::Copied => {
                let (context_keys, context_values) = self
                    .view()
                    .ok_or_else(|| Error::from_reason("DFlash2 draft window lost its rows"))?;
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
        let rows = keys.shape_at(2)?;
        let (Some(buffer_keys), Some(buffer_values)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason("DFlash2 draft window has no buffers"));
        };
        let k_cap = buffer_keys.shape_at(2)?;
        let v_cap = buffer_values.shape_at(2)?;
        if offset < 0 || rows < 0 || offset + rows > k_cap || offset + rows > v_cap {
            return Err(Error::from_reason(format!(
                "DFlash2 draft window store_rows out of bounds: offset={offset}, rows={rows}, k_cap={k_cap}, v_cap={v_cap}"
            )));
        }
        if let Some((new_k, new_v)) = crate::kernels::kv::store_kv_pair(
            buffer_keys,
            buffer_values,
            keys,
            values,
            offset as i32,
        )? {
            self.keys = Some(new_k);
            self.values = Some(new_v);
            return Ok(());
        }
        // Clone the C++ `mlx::core::array` handle before `slice_assign_axis_inplace`
        // overwrites its descriptor so any saved `pre_propose_handles` clone of the
        // old `Arc<MxHandle>` stays untouched on non-Metal (CUDA/CPU) backends too.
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
        self.keys = Some(next_k);
        self.values = Some(next_v);
        Ok(())
    }

    /// Compute the disjoint contiguous ring-slot ranges `[lo, hi)` in
    /// `[0, self.slots)` that are currently live in `[self.start, self.end)`
    /// AND will be written by [`Self::append`] for `append_rows` rows at `base`.
    fn overwritten_live_slot_ranges(&self, base: i64, append_rows: i64) -> Vec<(i64, i64)> {
        if self.keys.is_none()
            || self.values.is_none()
            || self.end <= self.start
            || append_rows <= 0
        {
            return Vec::new();
        }
        let live_len = (self.end - self.start).min(self.slots);
        let live_first = self.start.rem_euclid(self.slots);
        let live_seg1 = live_len.min(self.slots - live_first);
        let mut live_ranges = [(0i64, 0i64); 2];
        let mut live_count = 1usize;
        live_ranges[0] = (live_first, live_first + live_seg1);
        if live_seg1 < live_len {
            live_ranges[1] = (0, live_len - live_seg1);
            live_count = 2;
        }

        let (write_base, write_rows) = if append_rows > self.window() {
            let skip = append_rows - self.window();
            (base + skip, self.window())
        } else {
            (base, append_rows)
        };
        let write_first = write_base.rem_euclid(self.slots);
        let write_seg1 = write_rows.min(self.slots - write_first);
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
/// stored: `(keys, values)` per layer as `[B, HK, rows, D]`.
pub(crate) struct ProjectedContext {
    base: i32,
    rows: i64,
    kv: Vec<(MxArray, MxArray)>,
}

/// Fallible, production-safe rollback snapshot for [`DFlash2ContextCache`]
/// across an in-place `append` / `append_batched` call.
///
/// Captures O(1) handle clones when the ring is not overwriting live slots,
/// and eagerly copies only the `<= append_rows` overwritten ring rows when
/// the ring wraps over live entries.
pub struct DFlash2AppendRollback {
    layers: Vec<DraftWindowRollback>,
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
    pub(crate) fn collect_saved_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for layer in &self.layers {
            for (_, k, v) in &layer.saved_segments {
                out.push(k);
                out.push(v);
            }
        }
    }
}

pub struct DFlash2ContextCache {
    pub(super) layers: Vec<DraftKvWindow>,
    /// The sliding mask depends only on the window/block geometry, which
    /// repeats once the window is full, so it is built once and reused.
    pub(super) mask_memo: SlidingMaskMemo,
    pub(super) logical_len: i32,
    /// Position one past the newest row the windows hold. `record_only`
    /// advances `logical_len` alone, so the windows do not end at
    /// `logical_len` until enough later rows are appended.
    kv_end: i32,
    /// Exact token prefix represented by every layer cache above.
    ///
    /// A length alone is not cache provenance: an unrelated paged request can
    /// end at the same position. Keep the ids beside the draft K/V so a warm
    /// DFlash2 continuation is admitted only for the prefix that produced it.
    pub(super) token_history: Vec<u32>,
    /// Target vocabulary size (`config.vocab_size`), used to select the
    /// model-appropriate adaptive spanned vocabulary range.
    vocab_size: usize,
    /// True once any prompt, accepted, or anchor token falls outside this
    /// model's spanned draft vocabulary (e.g. Qwen3.8 `[0, 98_304) U [248_032, 248_320)`
    /// or Inkling-2-Mini `[0, low_end) U [199_936, 200_058)`).
    wide_vocab: bool,
    /// Saved per-layer `(keys, values)` ring handles captured before a batched
    /// `propose_with_batched` call mutates `DraftKvWindow` in place via
    /// `with_block`. Restoring them drops any lazy `KvStoreRows` handles whose
    /// inputs depend on a failed shared batched forward graph before solo retry.
    pub(super) pre_propose_handles: Option<Vec<(Option<MxArray>, Option<MxArray>)>>,
}

#[cfg(any(test, feature = "test-hooks"))]
impl Clone for DFlash2ContextCache {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            mask_memo: self.mask_memo.clone(),
            logical_len: self.logical_len,
            kv_end: self.kv_end,
            token_history: self.token_history.clone(),
            vocab_size: self.vocab_size,
            wide_vocab: self.wide_vocab,
            pre_propose_handles: None,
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
    pub(crate) fn new_with_guard_slots(config: &DFlash2Config, guard_slots: usize) -> Self {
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
            mask_memo: None,
            logical_len: 0,
            kv_end: 0,
            token_history: Vec::new(),
            vocab_size: config.vocab_size,
            wide_vocab: false,
            pre_propose_handles: None,
        }
    }

    pub(crate) fn save_pre_propose_handles(&mut self) {
        self.pre_propose_handles = Some(
            self.layers
                .iter()
                .map(|window| (window.keys.clone(), window.values.clone()))
                .collect(),
        );
    }

    pub(crate) fn restore_pre_propose_handles(&mut self) {
        if let Some(saved) = self.pre_propose_handles.take() {
            for (window, (keys, values)) in self.layers.iter_mut().zip(saved) {
                window.keys = keys;
                window.values = values;
            }
        }
    }

    pub(crate) fn clear_pre_propose_handles(&mut self) {
        self.pre_propose_handles = None;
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
    pub(crate) fn snapshot_for_append_lazy(
        &self,
        append_rows: usize,
    ) -> Result<DFlash2AppendRollback> {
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
        Ok(DFlash2AppendRollback {
            layers,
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
    pub(crate) fn materialize_append_rollbacks(
        rollbacks: &[&DFlash2AppendRollback],
        context: &str,
    ) -> Result<()> {
        let mut to_eval: Vec<&MxArray> = Vec::new();
        for rb in rollbacks {
            rb.collect_saved_arrays(&mut to_eval);
        }
        if !to_eval.is_empty() {
            MxArray::eval_arrays_with_context(&to_eval, context)?;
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
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn snapshot_for_append(&self, append_rows: usize) -> Result<DFlash2AppendRollback> {
        let rollback = self.snapshot_for_append_lazy(append_rows)?;
        Self::materialize_append_rollbacks(&[&rollback], "dflash2::snapshot_for_append")?;
        Ok(rollback)
    }

    /// Restore a [`DFlash2AppendRollback`] captured prior to an in-place
    /// append, writing back any overwritten wrapped ring slots and evaluating
    /// the restore barrier so GPU buffers are bit-exact before the next
    /// proposal. On error, resets the cache so no half-restored state remains.
    pub(crate) fn restore_append_rollback(
        &mut self,
        rollback: DFlash2AppendRollback,
    ) -> Result<()> {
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

    pub(crate) fn observe_token(&mut self, token: u32) {
        if !self.wide_vocab && is_wide_vocab_token_for(self.vocab_size, token) {
            self.wide_vocab = true;
        }
    }

    pub(crate) fn observe_tokens(&mut self, token_ids: &[u32]) {
        if !self.wide_vocab
            && token_ids
                .iter()
                .any(|&t| is_wide_vocab_token_for(self.vocab_size, t))
        {
            self.wide_vocab = true;
        }
    }

    pub(crate) fn wide_vocab(&self) -> bool {
        self.wide_vocab
    }

    /// Splash `DFlashDraft::vocabulary` 64-token sliding window: returns `true`
    /// (use full wide vocabulary) when `anchor` or any of the last
    /// `SPANNED_VOCAB_WINDOW - 1` (63) tokens in `token_history` lies outside
    /// `layout`'s narrow span `[0, low_end) U [high_start, valid_vocab_size)`.
    /// Once 64 consecutive tokens stay in the subset, the draft automatically
    /// recovers the fast spanned head.
    pub(crate) fn wide_vocab_window(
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
    pub(crate) fn project(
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
        Ok(ProjectedContext {
            base,
            rows: fused_context.shape_at(1)?,
            kv: model.project_context(fused_context, base)?,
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
        for ((keys, values), window) in projected.kv.iter().zip(self.layers.iter_mut()) {
            window.append(i64::from(projected.base), keys, values)?;
        }
        self.logical_len = next;
        self.kv_end = next;
        self.token_history.extend_from_slice(token_ids);
        self.observe_tokens(token_ids);
        self.pre_propose_handles = None;
        Ok(())
    }

    /// Batched counterpart to [`Self::append`]: validates every lane's cursor,
    /// provenance, and layer count BEFORE mutating any ring, projects all lanes'
    /// concatenated `fused_all` (`[1, sum(token_ids_i.len()), H]`) in one batched
    /// K/V pass, and appends each lane's slice into its own sliding window.
    pub(crate) fn append_batched(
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

        let per_lane_kv = model.project_context_batched(fused_all, &segments)?;
        for (((cache, token_ids), &(base, keep)), kv) in
            lanes.iter_mut().zip(segments.iter()).zip(per_lane_kv)
        {
            cache.append_projected(
                ProjectedContext {
                    base,
                    rows: keep as i64,
                    kv,
                },
                token_ids,
            )?;
        }
        Ok(())
    }

    /// Project a full eight-row verifier block, then store only its retained
    /// prefix. This schedule keeps FC and merged K/V on the M8 kernels;
    /// unretained rows never enter a cache or its token provenance.
    pub(crate) fn append_full_width_prefix(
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
        let prefixes = model.project_context_rows(fused_context, base, Some(keep as i64))?;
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
        for ((keys, values), window) in prefixes.iter().zip(self.layers.iter_mut()) {
            window.append(i64::from(base), keys, values)?;
        }
        self.logical_len = next;
        self.kv_end = next;
        self.token_history.extend_from_slice(token_ids);
        self.observe_tokens(token_ids);
        self.pre_propose_handles = None;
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
        self.pre_propose_handles = None;
        Ok(())
    }

    pub fn logical_len(&self) -> i32 {
        self.logical_len
    }

    /// Bytes of every layer's ring buffers allocated so far.
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.layers.iter().fold(0u64, |sum, window| {
            sum.saturating_add(window.buffer_bytes())
        })
    }

    /// Host heap capacity (in bytes) held by the token provenance history.
    pub(crate) fn host_bytes(&self) -> u64 {
        (self.token_history.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64)
    }

    /// Drops every row and the provenance; the ring buffers stay for the
    /// next lane (Splash `QwenStateStorage::releaseLane`).
    pub(crate) fn reset(&mut self) {
        for window in &mut self.layers {
            window.reset();
        }
        self.logical_len = 0;
        self.kv_end = 0;
        self.token_history.clear();
        self.wide_vocab = false;
        self.pre_propose_handles = None;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn window_views(&self) -> Vec<Option<(MxArray, MxArray)>> {
        self.layers.iter().map(DraftKvWindow::view).collect()
    }

    pub fn token_history(&self) -> &[u32] {
        &self.token_history
    }

    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for window in &self.layers {
            window.collect_arrays(out);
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

    /// Splash `QwenStateStorage::restore` with the draft side: the ring
    /// of a state at `lineage.len()`, whose newest rows (at most the ring's
    /// `sliding_window - 1`) are projected again from `window`'s 4-bit rows
    /// into `ring`'s buffers.
    pub(crate) fn restore(
        mut ring: DFlash2ContextCache,
        model: &DFlash2Model,
        window: &DraftContextWindow,
        lineage: &[u32],
    ) -> Result<DFlash2ContextCache> {
        let depth = u32::try_from(lineage.len())
            .map_err(|_| Error::from_reason("DFlash2 state lineage exceeds u32"))?;
        if window.end() != depth || window.width() as usize != model.config.hidden_size {
            return Err(Error::from_reason(format!(
                "DFlash2 context window [{}, {}) of width {} does not end the {depth}-token state",
                window.begin(),
                window.end(),
                window.width()
            )));
        }
        ring.reset();
        let ring_rows = (model.config.sliding_window as u32).saturating_sub(1);
        let first = window.begin().max(depth.saturating_sub(ring_rows));
        ring.record_only(&lineage[..first as usize])?;
        if first < depth {
            let rows = window.load_rows(first, depth - first)?;
            let fused = rows.reshape(&[1, i64::from(depth - first), i64::from(window.width())])?;
            let projected = ring.project(model, &fused, first as i32)?;
            ring.append_projected(projected, &lineage[first as usize..])?;
            ring.eval()?;
        }
        ring.clear_pre_propose_handles();
        Ok(ring)
    }
}

#[cfg(test)]
mod rollback_tests {
    use super::*;
    use crate::array::DType;
    use crate::models::quantized_linear::LinearProj;
    use crate::models::qwen3_5::dflash2::compiled::CompiledDraft;
    use crate::models::qwen3_5::dflash2::config::DraftExecutionPolicy;
    use crate::models::qwen3_5::dflash2::layers::{
        DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv,
    };
    use crate::models::qwen3_5::dflash2::selector::CandidateSelector;
    use crate::nn::{Embedding, Linear, RMSNorm, RoPE};

    fn det_bf16(shape: &[i64], seed: u64, scale: f32) -> MxArray {
        let len = shape.iter().product::<i64>() as usize;
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            vals.push(u * scale);
        }
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn build_two_layer_wrap_model(sliding_window: usize) -> DFlash2Model {
        let hidden = 32usize;
        let head_dim = 8usize;
        let num_heads = 2usize;
        let num_kv_heads = 2usize;
        let intermediate = 64usize;
        let config = DFlash2Config {
            block_size: 7,
            mask_token_id: 0,
            target_layers: vec![0, 1],
            target_num_layers: Some(2),
            hidden_size: hidden,
            intermediate_size: intermediate,
            num_hidden_layers: 2,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            vocab_size: 32,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 128,
            sliding_window,
            is_causal: false,
            conv_group_size: head_dim,
            conv_kernel_size: 2,
            selector_rank: 8,
            selector_top_k: 4,
            rope_theta: 10_000.0,
            final_logit_softcapping: None,
            selector_softcap_mode: None,
            valid_vocab_size: None,
            capture_final_norm: None,
            embedding_normalization: None,
        };
        let execution_policy = DraftExecutionPolicy::capture();
        let seed = std::cell::Cell::new(100u64);
        let next_seed = || {
            let next = seed.get() + 1;
            seed.set(next);
            next
        };
        let linear = |input: usize, output: usize| -> LinearProj {
            let mut layer = Linear::new(input as u32, output as u32, Some(false)).unwrap();
            layer
                .set_weight(&det_bf16(&[output as i64, input as i64], next_seed(), 0.25))
                .unwrap();
            LinearProj::Standard(layer)
        };
        let norm = |size: usize| -> RMSNorm {
            let mut layer = RMSNorm::new(size as u32, Some(config.rms_norm_eps)).unwrap();
            layer
                .set_weight(&MxArray::ones(&[size as i64], Some(DType::BFloat16)).unwrap())
                .unwrap();
            layer
        };
        let embedding = |rows: usize, width: usize| -> Embedding {
            let mut layer = Embedding::new(rows as u32, width as u32).unwrap();
            layer
                .load_weight(&det_bf16(&[rows as i64, width as i64], next_seed(), 0.25))
                .unwrap();
            layer
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            let attention = DFlash2Attention {
                tensor_attention_enabled: execution_policy.tensor_attention(),
                q_proj: linear(hidden, num_heads * head_dim),
                k_proj: linear(hidden, num_kv_heads * head_dim),
                v_proj: linear(hidden, num_kv_heads * head_dim),
                o_proj: linear(num_heads * head_dim, hidden),
                qkv_proj: None,
                q_norm: norm(head_dim),
                k_norm: norm(head_dim),
                rope: RoPE::new(head_dim as i32, Some(false), Some(config.rope_theta), None),
                num_heads: num_heads as i64,
                num_kv_heads: num_kv_heads as i64,
                head_dim: head_dim as i64,
            };
            let mlp = DFlash2Mlp {
                gate_proj: linear(hidden, intermediate),
                up_proj: linear(hidden, intermediate),
                down_proj: linear(intermediate, hidden),
                gate_up: None,
            };
            let attention_conv = GroupedDynamicCausalConv {
                base_kernel: det_bf16(&[2, 2, hidden as i64], next_seed(), 0.25),
                kernel_projection: linear(hidden, 2 * 2 * (hidden / head_dim)),
                kernel_size: 2,
                group_size: head_dim,
            };
            let mlp_conv = GroupedDynamicCausalConv {
                base_kernel: det_bf16(&[2, 2, hidden as i64], next_seed(), 0.25),
                kernel_projection: linear(hidden, 2 * 2 * (hidden / head_dim)),
                kernel_size: 2,
                group_size: head_dim,
            };
            layers.push(DFlash2Layer {
                attention,
                mlp,
                input_norm: norm(hidden),
                post_attention_norm: norm(hidden),
                attention_conv,
                mlp_conv,
            });
        }
        DFlash2Model {
            execution_policy,
            fc: linear(hidden * config.target_layers.len(), hidden),
            hidden_norm: norm(hidden),
            norm: norm(hidden),
            selector: CandidateSelector {
                predecessor_codebook: embedding(config.vocab_size, config.selector_rank),
                successor_codebook: embedding(config.vocab_size, config.selector_rank),
                hidden_projection: linear(hidden, config.selector_rank),
                top_k: config.selector_top_k,
                rank: config.selector_rank,
                vocab_size: config.vocab_size,
                valid_vocab_size: config.valid_vocab_size,
                post_softcap: config.post_edge_softcap(),
            },
            mask_embedding: None,
            layers,
            config,
            weight_bytes: 0,
            context_kv: None,
            compiled: CompiledDraft::default(),
        }
    }

    fn bf16_bits(arr: &MxArray) -> Vec<u16> {
        arr.eval();
        arr.to_uint16_native().unwrap().to_vec()
    }

    fn assert_caches_bit_exact(
        got: &DFlash2ContextCache,
        oracle: &DFlash2ContextCache,
        label: &str,
    ) {
        assert_eq!(got.logical_len, oracle.logical_len, "{label}: logical_len");
        assert_eq!(got.kv_end, oracle.kv_end, "{label}: kv_end");
        assert_eq!(
            got.token_history, oracle.token_history,
            "{label}: token_history"
        );
        assert_eq!(got.wide_vocab, oracle.wide_vocab, "{label}: wide_vocab");
        assert_eq!(
            got.layers.len(),
            oracle.layers.len(),
            "{label}: layer count"
        );
        let got_views = got.window_views();
        let oracle_views = oracle.window_views();
        for (layer, ((gw, ow), (gv, ov))) in got
            .layers
            .iter()
            .zip(&oracle.layers)
            .zip(got_views.iter().zip(&oracle_views))
            .enumerate()
        {
            assert_eq!(
                (gw.start, gw.end),
                (ow.start, ow.end),
                "{label} layer {layer}: (start, end)"
            );
            let (gk, gv_arr) = gv.as_ref().expect("restored view present");
            let (ok, ov_arr) = ov.as_ref().expect("oracle view present");
            assert_eq!(
                gk.shape().unwrap().as_ref(),
                ok.shape().unwrap().as_ref(),
                "{label} layer {layer}: K shape"
            );
            assert_eq!(
                gv_arr.shape().unwrap().as_ref(),
                ov_arr.shape().unwrap().as_ref(),
                "{label} layer {layer}: V shape"
            );
            assert_eq!(
                bf16_bits(gk),
                bf16_bits(ok),
                "{label} layer {layer}: K bits must match untouched oracle bit-for-bit"
            );
            assert_eq!(
                bf16_bits(gv_arr),
                bf16_bits(ov_arr),
                "{label} layer {layer}: V bits must match untouched oracle bit-for-bit"
            );
        }
    }

    /// Production rollback path across a wrapped ring (`end > slots`) where
    /// `append_batched` writes `>= 2` rows crossing the `slots - 1 -> 0` ring
    /// boundary AND executes on GPU (mutating the shared ring buffers in place).
    /// Restoring the rollback must recover every single K and V bit of every
    /// layer identically to an untouched oracle.
    #[test]
    fn rollback_wrapped_ring_across_boundary_restores_gpu_overwritten_kv_bit_exact() {
        let model = build_two_layer_wrap_model(8);
        let hidden = model.config.hidden_size as i64;
        let mut cache = DFlash2ContextCache::new(&model.config);
        let mut oracle = DFlash2ContextCache::new(&model.config);
        let mut peer = DFlash2ContextCache::new(&model.config);

        // Fill `cache` and `oracle` to logical_len = 13 on an 8-slot ring:
        // wrapped (`end = 13 > slots = 8`), live logical positions `[6, 13)`
        // occupy ring slots `{6, 7, 0, 1, 2, 3, 4}` (dead slot is `5`).
        let mut pos = 0i32;
        for (step, chunk) in [5usize, 4, 4].into_iter().enumerate() {
            let fused = det_bf16(&[1, chunk as i64, hidden], 1000 + step as u64, 0.5);
            let toks: Vec<u32> = (0..chunk)
                .map(|i| 1 + ((pos as usize + i) % 15) as u32)
                .collect();
            cache.append(&model, &fused, pos, &toks).unwrap();
            oracle.append(&model, &fused, pos, &toks).unwrap();
            pos += chunk as i32;
        }
        let peer_init = det_bf16(&[1, 3, hidden], 2000, 0.5);
        peer.append(&model, &peer_init, 0, &[2, 3, 4]).unwrap();

        cache.eval().unwrap();
        oracle.eval().unwrap();
        peer.eval().unwrap();
        assert!(
            cache.layers[0].wrapped(),
            "ring must be wrapped (end > slots)"
        );
        assert_eq!((cache.layers[0].start, cache.layers[0].end), (6, 13));
        assert_caches_bit_exact(&cache, &oracle, "pre-append baseline");

        // Append 4 rows at base = 13: writes slots 5 (dead), 6 (live), 7 (live),
        // and wraps across `slots - 1 -> 0` to overwrite slot 0 (live).
        let append_rows = 4usize;
        let rollback = cache.snapshot_for_append(append_rows).unwrap();
        for (l, layer_rb) in rollback.layers.iter().enumerate() {
            let ranges: Vec<(i64, i64)> = layer_rb
                .saved_segments
                .iter()
                .map(|(lo, k, _)| (*lo, *lo + k.shape_at(2).unwrap()))
                .collect();
            assert_eq!(
                ranges,
                vec![(6, 8), (0, 1)],
                "layer {l}: must snapshot exact overwritten live slot ranges across wrap boundary"
            );
        }

        let new_cache_fused = det_bf16(&[1, append_rows as i64, hidden], 3001, 2.0);
        let new_peer_fused = det_bf16(&[1, 2, hidden], 3002, 2.0);
        let fused_all =
            MxArray::concatenate_many(vec![&new_cache_fused, &new_peer_fused], Some(1)).unwrap();
        let new_cache_toks = [10u32, 11, 12, 13];
        let new_peer_toks = [5u32, 6];
        DFlash2ContextCache::append_batched(
            &model,
            &fused_all,
            &mut [(&mut cache, &new_cache_toks), (&mut peer, &new_peer_toks)],
        )
        .unwrap();

        // Eagerly evaluate the appended ring buffers on GPU so in-place
        // `mlx_kv_store_rows` actually overwrites the shared GPU storage.
        cache.eval().unwrap();
        assert_eq!(cache.logical_len(), 17);
        let overwritten_k = bf16_bits(&cache.window_views()[0].as_ref().unwrap().0);
        let oracle_k = bf16_bits(&oracle.window_views()[0].as_ref().unwrap().0);
        assert_ne!(
            overwritten_k, oracle_k,
            "GPU-evaluated append_batched must have mutated live ring buffer in place"
        );

        // Restore via production rollback path and verify bit-exact equality.
        cache.restore_append_rollback(rollback).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback wrapped boundary");

        // Subsequent append on the restored cache must stay bit-exact with oracle.
        let follow_fused = det_bf16(&[1, 3, hidden], 4001, 0.75);
        let follow_toks = [7u32, 8, 9];
        cache
            .append(&model, &follow_fused, 13, &follow_toks)
            .unwrap();
        oracle
            .append(&model, &follow_fused, 13, &follow_toks)
            .unwrap();
        cache.eval().unwrap();
        oracle.eval().unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback subsequent append");
    }

    /// Verifies both the zero-copy non-wrapping fast path (`saved_segments`
    /// empty) and the first-wrap transition (`end == slots - 1` -> wrapped)
    /// under GPU-evaluated `append_batched` + `restore_append_rollback`.
    #[test]
    fn rollback_pre_wrap_and_first_wrap_boundary_are_exact() {
        let model = build_two_layer_wrap_model(8);
        let hidden = model.config.hidden_size as i64;
        let mut cache = DFlash2ContextCache::new(&model.config);
        let mut oracle = DFlash2ContextCache::new(&model.config);
        let mut peer = DFlash2ContextCache::new(&model.config);

        // 1. Non-wrapping fast path: logical_len = 3, append 3 -> writes dead slots [3, 6).
        let init_fused = det_bf16(&[1, 3, hidden], 5001, 0.5);
        cache.append(&model, &init_fused, 0, &[1, 2, 3]).unwrap();
        oracle.append(&model, &init_fused, 0, &[1, 2, 3]).unwrap();
        peer.append(&model, &init_fused, 0, &[1, 2, 3]).unwrap();
        cache.eval().unwrap();
        oracle.eval().unwrap();
        peer.eval().unwrap();

        let rb_nowrap = cache.snapshot_for_append(3).unwrap();
        assert!(
            rb_nowrap.layers.iter().all(|l| l.saved_segments.is_empty()),
            "non-wrapping append must not copy any ring rows"
        );
        let add_a = det_bf16(&[1, 3, hidden], 5002, 1.5);
        let add_p = det_bf16(&[1, 2, hidden], 5003, 1.5);
        let fused_all = MxArray::concatenate_many(vec![&add_a, &add_p], Some(1)).unwrap();
        DFlash2ContextCache::append_batched(
            &model,
            &fused_all,
            &mut [(&mut cache, &[4, 5, 6]), (&mut peer, &[4, 5])],
        )
        .unwrap();
        cache.eval().unwrap();
        cache.restore_append_rollback(rb_nowrap).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback non-wrapping fast path");

        // 2. First-wrap transition: advance to logical_len = 7 (live `[0, 7)`, dead slot `7`),
        // then append 3 rows writing dead slot `7` and wrapping to overwrite live slots `[0, 2)`.
        let fill4 = det_bf16(&[1, 4, hidden], 5004, 0.5);
        cache.append(&model, &fill4, 3, &[4, 5, 6, 7]).unwrap();
        oracle.append(&model, &fill4, 3, &[4, 5, 6, 7]).unwrap();
        cache.eval().unwrap();
        oracle.eval().unwrap();
        assert!(!cache.layers[0].wrapped());
        assert_eq!((cache.layers[0].start, cache.layers[0].end), (0, 7));

        let rb_first_wrap = cache.snapshot_for_append(3).unwrap();
        for layer_rb in &rb_first_wrap.layers {
            let ranges: Vec<(i64, i64)> = layer_rb
                .saved_segments
                .iter()
                .map(|(lo, k, _)| (*lo, *lo + k.shape_at(2).unwrap()))
                .collect();
            assert_eq!(ranges, vec![(0, 2)]);
        }
        let add_wrap = det_bf16(&[1, 3, hidden], 5005, 2.0);
        let fused_wrap = MxArray::concatenate_many(vec![&add_wrap, &add_p], Some(1)).unwrap();
        DFlash2ContextCache::append_batched(
            &model,
            &fused_wrap,
            &mut [(&mut cache, &[8, 9, 10]), (&mut peer, &[6, 7])],
        )
        .unwrap();
        cache.eval().unwrap();
        cache.restore_append_rollback(rb_first_wrap).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "post-rollback first-wrap transition");
    }

    /// Multi-lane (4-lane) wrapped-ring rollback across distinct wrap
    /// boundaries: `snapshot_for_append_lazy` performs 0 GPU waits across all
    /// 4 lanes, `materialize_append_rollbacks` collapses all 4 wrapped lanes
    /// into ONE shared GPU wait (not 4), GPU-evaluated `append_batched`
    /// overwrites live ring storage in place on every lane, and
    /// `restore_append_rollback` recovers every K/V bit on every lane and layer
    /// identically to untouched oracles (under both default and generation
    /// streams).
    #[test]
    fn batched_wrapped_ring_rollback_materializes_in_one_eval_and_restores_all_lanes_bit_exact() {
        use crate::stream::{Stream, StreamContext};

        for use_generation_stream in [false, true] {
            let _stream_ctx =
                use_generation_stream.then(|| StreamContext::new(Stream::generation()));
            let stream_label = if use_generation_stream {
                "generation-stream"
            } else {
                "default-stream"
            };
            let model = build_two_layer_wrap_model(8);
            let hidden = model.config.hidden_size as i64;

            // Four wrapped lanes at distinct ring offsets, each appending rows
            // that overwrite live slots across the `7 -> 0` wrap boundary:
            // - lane 0: len=13 (dead=5), append 4 -> writes 5,6,7,0 -> overwrites [6,8) & [0,1)
            // - lane 1: len=14 (dead=6), append 3 -> writes 6,7,0   -> overwrites [7,8) & [0,1)
            // - lane 2: len=15 (dead=7), append 4 -> writes 7,0,1,2 -> overwrites [0,3)
            // - lane 3: len=12 (dead=4), append 5 -> writes 4,5,6,7,0 -> overwrites [5,8) & [0,1)
            let lane_specs: [(Vec<usize>, usize, Vec<(i64, i64)>); 4] = [
                (vec![5, 4, 4], 4, vec![(6, 8), (0, 1)]),
                (vec![5, 5, 4], 3, vec![(7, 8), (0, 1)]),
                (vec![5, 5, 5], 4, vec![(0, 3)]),
                (vec![4, 4, 4], 5, vec![(5, 8), (0, 1)]),
            ];

            let mut lanes: Vec<DFlash2ContextCache> = (0..lane_specs.len())
                .map(|_| DFlash2ContextCache::new(&model.config))
                .collect();
            let mut oracles: Vec<DFlash2ContextCache> = (0..lane_specs.len())
                .map(|_| DFlash2ContextCache::new(&model.config))
                .collect();

            for (lane_idx, (chunks, _, _)) in lane_specs.iter().enumerate() {
                let mut pos = 0i32;
                for (step, &chunk) in chunks.iter().enumerate() {
                    let seed = 10_000 + (lane_idx as u64) * 100 + step as u64;
                    let fused = det_bf16(&[1, chunk as i64, hidden], seed, 0.5);
                    let toks: Vec<u32> = (0..chunk)
                        .map(|i| 1 + ((lane_idx * 7 + pos as usize + i) % 15) as u32)
                        .collect();
                    lanes[lane_idx].append(&model, &fused, pos, &toks).unwrap();
                    oracles[lane_idx]
                        .append(&model, &fused, pos, &toks)
                        .unwrap();
                    pos += chunk as i32;
                }
                lanes[lane_idx].eval().unwrap();
                oracles[lane_idx].eval().unwrap();
                assert!(
                    lanes[lane_idx].layers[0].wrapped(),
                    "{stream_label} lane {lane_idx}: must be wrapped before batch snapshot"
                );
                assert_caches_bit_exact(
                    &lanes[lane_idx],
                    &oracles[lane_idx],
                    &format!("{stream_label} lane {lane_idx} baseline"),
                );
            }

            // 1. Lazy snapshots across all 4 wrapped lanes perform ZERO waited evals.
            let _ = crate::array::take_waited_evals();
            let mut rollbacks: Vec<DFlash2AppendRollback> = Vec::with_capacity(lanes.len());
            for (lane_idx, (_, append_rows, expected_ranges)) in lane_specs.iter().enumerate() {
                let rb = lanes[lane_idx]
                    .snapshot_for_append_lazy(*append_rows)
                    .unwrap();
                for (l, layer_rb) in rb.layers.iter().enumerate() {
                    let ranges: Vec<(i64, i64)> = layer_rb
                        .saved_segments
                        .iter()
                        .map(|(lo, k, _)| (*lo, *lo + k.shape_at(2).unwrap()))
                        .collect();
                    assert_eq!(
                        ranges, *expected_ranges,
                        "{stream_label} lane {lane_idx} layer {l}: overwritten ranges mismatch"
                    );
                }
                rollbacks.push(rb);
            }
            assert!(
                crate::array::take_waited_evals().is_empty(),
                "{stream_label}: snapshot_for_append_lazy must not trigger any blocking eval"
            );

            // 2. One shared `materialize_append_rollbacks` performs EXACTLY ONE waited eval.
            let rb_refs: Vec<&DFlash2AppendRollback> = rollbacks.iter().collect();
            DFlash2ContextCache::materialize_append_rollbacks(
                &rb_refs,
                "dflash2::snapshot_for_append_batch",
            )
            .unwrap();
            assert_eq!(
                crate::array::take_waited_evals(),
                vec!["dflash2::snapshot_for_append_batch".to_string()],
                "{stream_label}: 4 wrapped lanes must materialize in ONE shared eval, not 4"
            );

            // 3. Evaluate `append_batched` across all 4 lanes so GPU storage is
            //    mutated in place on every lane.
            let new_fused: Vec<MxArray> = lane_specs
                .iter()
                .enumerate()
                .map(|(lane_idx, (_, append_rows, _))| {
                    det_bf16(
                        &[1, *append_rows as i64, hidden],
                        20_000 + lane_idx as u64,
                        2.5,
                    )
                })
                .collect();
            let fused_all = MxArray::concatenate_many(new_fused.iter().collect(), Some(1)).unwrap();
            let new_toks: Vec<Vec<u32>> = lane_specs
                .iter()
                .enumerate()
                .map(|(lane_idx, (_, append_rows, _))| {
                    (0..*append_rows)
                        .map(|i| 16 + ((lane_idx * 3 + i) % 15) as u32)
                        .collect()
                })
                .collect();
            {
                let mut batch_args: Vec<(&mut DFlash2ContextCache, &[u32])> = lanes
                    .iter_mut()
                    .zip(&new_toks)
                    .map(|(cache, toks)| (cache, toks.as_slice()))
                    .collect();
                DFlash2ContextCache::append_batched(&model, &fused_all, &mut batch_args).unwrap();
            }
            let mut mutated_arrays: Vec<&MxArray> = Vec::new();
            for lane in &lanes {
                lane.collect_arrays(&mut mutated_arrays);
            }
            MxArray::eval_arrays_with_context(&mutated_arrays, "test::overwrite_all_lanes")
                .unwrap();

            for (lane_idx, (lane, oracle)) in lanes.iter().zip(&oracles).enumerate() {
                let got_k = bf16_bits(&lane.window_views()[0].as_ref().unwrap().0);
                let exp_k = bf16_bits(&oracle.window_views()[0].as_ref().unwrap().0);
                assert_ne!(
                    got_k, exp_k,
                    "{stream_label} lane {lane_idx}: GPU append_batched must have mutated live ring in place"
                );
            }

            // 4. Restore all 4 lanes and assert bit-exact K/V recovery on every
            //    lane and layer, plus bit-exact follow-up append.
            for (lane_idx, ((lane, oracle), rb)) in lanes
                .iter_mut()
                .zip(oracles.iter_mut())
                .zip(rollbacks)
                .enumerate()
            {
                lane.restore_append_rollback(rb).unwrap();
                assert_caches_bit_exact(
                    lane,
                    oracle,
                    &format!("{stream_label} lane {lane_idx} post-rollback"),
                );
                let follow_pos = lane.logical_len();
                let follow_fused = det_bf16(&[1, 3, hidden], 30_000 + lane_idx as u64, 0.75);
                let follow_toks = [4u32, 5, 6];
                lane.append(&model, &follow_fused, follow_pos, &follow_toks)
                    .unwrap();
                oracle
                    .append(&model, &follow_fused, follow_pos, &follow_toks)
                    .unwrap();
                lane.eval().unwrap();
                oracle.eval().unwrap();
                assert_caches_bit_exact(
                    lane,
                    oracle,
                    &format!("{stream_label} lane {lane_idx} post-rollback follow-up"),
                );
            }
        }
    }

    /// With `DRAFT_RING_GUARD_SLOTS` (+16 spare slots past `sliding_window + block_size + 1`),
    /// a wrapped ring (`end > slots > sliding_window`) has ZERO overwritten live
    /// slots for normal decode appends (`<= block_size + 1`), turning
    /// `materialize_append_rollbacks` into a 0-sync no-op, while an oversized
    /// append that exceeds the guard margin still snapshots and restores
    /// bit-for-bit identically to an untouched oracle.
    #[test]
    fn wrapped_guard_slot_ring_has_zero_sync_normal_appends_and_exact_oversized_rollback() {
        let model = build_two_layer_wrap_model(32);
        let hidden = model.config.hidden_size as i64;
        // sliding_window = 32, block_size = 7 -> reserve = 8, guard = 16 -> slots = 56,
        // window_rows = 31 -> 25 spare dead slots ahead of `start % slots`.
        let mut cache =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        let mut oracle =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        assert_eq!(
            cache.layers[0].slots(),
            32 + 8 + DRAFT_RING_GUARD_SLOTS as i64
        );

        // Advance past physical `slots` (56) so the ring is genuinely wrapped.
        let mut pos = 0i32;
        for step in 0..10u64 {
            let chunk = 7usize;
            let fused = det_bf16(&[1, chunk as i64, hidden], 70_000 + step, 0.5);
            let toks: Vec<u32> = (0..chunk)
                .map(|i| 1 + ((pos as usize + i) % 15) as u32)
                .collect();
            cache.append(&model, &fused, pos, &toks).unwrap();
            oracle.append(&model, &fused, pos, &toks).unwrap();
            pos += chunk as i32;
        }
        cache.eval().unwrap();
        oracle.eval().unwrap();
        assert!(
            cache.layers[0].wrapped(),
            "guard-slot ring must be wrapped (end={} > slots={})",
            cache.layers[0].end,
            cache.layers[0].slots()
        );
        assert_eq!(
            cache.layers[0].len(),
            model.config.sliding_window as i64 - 1,
            "live window length must remain sliding_window - 1"
        );
        assert_caches_bit_exact(&cache, &oracle, "wrapped guard-slot baseline");

        // 1. Normal decode appends across multiple wrap steps (4, 7, 8 rows)
        //    must have EMPTY overwritten live ranges and trigger ZERO waited evals!
        for (wave, &append_rows) in [4usize, 7, 8, 4].iter().enumerate() {
            let _ = crate::array::take_waited_evals();
            let rb = cache.snapshot_for_append_lazy(append_rows).unwrap();
            for (l, layer_rb) in rb.layers.iter().enumerate() {
                assert!(
                    layer_rb.saved_segments.is_empty(),
                    "wave {wave} layer {l}: normal append_rows={append_rows} on wrapped guard ring must overwrite 0 live slots"
                );
            }
            DFlash2ContextCache::materialize_append_rollbacks(
                &[&rb],
                "dflash2::snapshot_for_append_batch",
            )
            .unwrap();
            assert!(
                crate::array::take_waited_evals().is_empty(),
                "wave {wave}: materialize_append_rollbacks must be a 0-sync no-op on wrapped guard ring"
            );

            // Rollback on a normal append still restores pre-append state bit-exact!
            let base = cache.logical_len();
            let fused = det_bf16(&[1, append_rows as i64, hidden], 71_000 + wave as u64, 1.5);
            let toks: Vec<u32> = (0..append_rows).map(|i| 5 + (i as u32)).collect();
            cache.append(&model, &fused, base, &toks).unwrap();
            cache.eval().unwrap();
            cache.restore_append_rollback(rb).unwrap();
            assert_caches_bit_exact(&cache, &oracle, &format!("normal wave {wave} rollback"));

            // Advance both caches across wraparound so subsequent waves test fresh offsets.
            cache.append(&model, &fused, base, &toks).unwrap();
            oracle.append(&model, &fused, base, &toks).unwrap();
            cache.eval().unwrap();
            oracle.eval().unwrap();
        }

        // 2. Oversized append (> reserve + GUARD_SLOTS + 1 = 25 rows, e.g. 29 rows)
        //    overwrites 4 live slots, materializes in 1 sync, and restores bit-exact!
        assert!(
            !cache.will_overwrite_live_slots(1),
            "1-row warm append must stay in dead guard slots"
        );
        assert!(
            !cache.will_overwrite_live_slots(8),
            "8-row warm decode append must stay in dead guard slots"
        );
        let oversized = 29usize;
        assert!(
            cache.will_overwrite_live_slots(oversized),
            "oversized warm append past guard slots must report will_overwrite_live_slots=true"
        );
        let _ = crate::array::take_waited_evals();
        let rb_big = cache.snapshot_for_append_lazy(oversized).unwrap();
        let total_saved: i64 = rb_big.layers[0]
            .saved_segments
            .iter()
            .map(|(_, k, _)| k.shape_at(2).unwrap())
            .sum();
        assert_eq!(
            total_saved, 4,
            "oversized append of 29 rows past 25 spare slots must save exactly 4 overwritten live rows"
        );
        DFlash2ContextCache::materialize_append_rollbacks(
            &[&rb_big],
            "dflash2::snapshot_for_append_batch",
        )
        .unwrap();
        assert_eq!(
            crate::array::take_waited_evals(),
            vec!["dflash2::snapshot_for_append_batch".to_string()],
            "oversized append must materialize saved live segments in one barrier"
        );

        let base = cache.logical_len();
        let big_fused = det_bf16(&[1, oversized as i64, hidden], 72_000, 2.5);
        let big_toks: Vec<u32> = (0..oversized).map(|i| 1 + (i % 15) as u32).collect();
        cache.append(&model, &big_fused, base, &big_toks).unwrap();
        cache.eval().unwrap();
        let mutated_k = bf16_bits(&cache.window_views()[0].as_ref().unwrap().0);
        let oracle_k = bf16_bits(&oracle.window_views()[0].as_ref().unwrap().0);
        assert_ne!(mutated_k, oracle_k);

        cache.restore_append_rollback(rb_big).unwrap();
        assert_caches_bit_exact(&cache, &oracle, "oversized wrapped guard-slot rollback");
    }

    #[test]
    fn causal_block_masks_cover_alone_linear_within_window_linear_overflow_and_ring() {
        let mut memo = super::super::layers::SlidingMaskMemo::default();
        let window_size = 16i64;
        let rows = 8i64;

        // 1. BlockKeys::Alone (empty cache, key_len == 8 <= window):
        //    non-causal returns None; causal MUST build an 8x8 lower-triangular mask!
        let empty = DraftKvWindow::new(window_size, rows);
        assert_eq!(empty.block_keys(rows).unwrap(), BlockKeys::Alone);
        assert!(
            empty
                .block_mask(&mut memo, 0, rows, window_size, false)
                .unwrap()
                .is_none()
        );
        let alone_mask = empty
            .block_mask(&mut memo, 0, rows, window_size, true)
            .unwrap()
            .expect("causal BlockKeys::Alone with query_len=8 must return a mask");
        assert_eq!(alone_mask.shape().unwrap().as_ref(), &[1, 1, rows, rows]);
        let alone_vals = alone_mask.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..rows as usize {
            for c in 0..rows as usize {
                assert_eq!(
                    alone_vals[r * rows as usize + c] != 0,
                    c <= r,
                    "Alone causal mask mismatch at ({r}, {c})"
                );
            }
        }

        // 2. BlockKeys::Linear with key_len <= window (4 context + 8 block = 12 <= 16):
        //    non-causal returns None; causal MUST mask out future block keys!
        let mut lin = DraftKvWindow::new(window_size, rows);
        let k4 = MxArray::zeros(&[1, 2, 4, 8], Some(DType::BFloat16)).unwrap();
        let v4 = MxArray::zeros(&[1, 2, 4, 8], Some(DType::BFloat16)).unwrap();
        lin.append(0, &k4, &v4).unwrap();
        assert_eq!(lin.block_keys(rows).unwrap(), BlockKeys::Linear);
        assert!(
            lin.block_mask(&mut memo, 4, rows, window_size, false)
                .unwrap()
                .is_none()
        );
        let lin_mask = lin
            .block_mask(&mut memo, 4, rows, window_size, true)
            .unwrap()
            .expect("causal Linear mask with key_len <= window must not be None");
        assert_eq!(lin_mask.shape().unwrap().as_ref(), &[1, 1, rows, 12]);
        let lin_vals = lin_mask.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..rows as usize {
            let q_pos = 4 + r as i64;
            for c in 0..12usize {
                let k_pos = c as i64;
                let expected = k_pos <= q_pos && (q_pos - k_pos) < window_size;
                assert_eq!(
                    lin_vals[r * 12 + c] != 0,
                    expected,
                    "Linear (<=window) causal mask mismatch at ({r}, {c})"
                );
            }
        }

        // 3. BlockKeys::Linear with key_len > window (12 context + 8 block = 20 > 16):
        let k8 = MxArray::zeros(&[1, 2, 8, 8], Some(DType::BFloat16)).unwrap();
        let v8 = MxArray::zeros(&[1, 2, 8, 8], Some(DType::BFloat16)).unwrap();
        lin.append(4, &k8, &v8).unwrap();
        assert_eq!(lin.block_keys(rows).unwrap(), BlockKeys::Linear);
        let lin_over = lin
            .block_mask(&mut memo, 12, rows, window_size, true)
            .unwrap()
            .expect("causal Linear mask (>window)");
        assert_eq!(lin_over.shape().unwrap().as_ref(), &[1, 1, rows, 20]);
        let over_vals = lin_over.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..rows as usize {
            let q_pos = 12 + r as i64;
            for c in 0..20usize {
                let k_pos = c as i64;
                let expected = k_pos <= q_pos && (q_pos - k_pos) < window_size;
                assert_eq!(
                    over_vals[r * 20 + c] != 0,
                    expected,
                    "Linear (>window) causal mask mismatch at ({r}, {c})"
                );
            }
        }

        // 4. BlockKeys::Ring (wrapped past slots): verify exact causal + window visibility
        //    for both gap = 0 (`query_base == end`) and negative gap (`query_base == end - 2`).
        let mut ring = DraftKvWindow::new(window_size, rows);
        let k20 = MxArray::zeros(&[1, 2, 20, 8], Some(DType::BFloat16)).unwrap();
        let v20 = MxArray::zeros(&[1, 2, 20, 8], Some(DType::BFloat16)).unwrap();
        ring.append(0, &k20, &v20).unwrap();
        ring.append(20, &k20, &v20).unwrap();
        assert_eq!(ring.block_keys(rows).unwrap(), BlockKeys::Ring);
        let slots = ring.slots();
        let cols = (slots + rows) as usize;
        for query_base in [ring.end as i32, (ring.end - 2) as i32] {
            let ring_mask = ring
                .block_mask(&mut memo, query_base, rows, window_size, true)
                .unwrap()
                .expect("causal Ring mask");
            assert_eq!(
                ring_mask.shape().unwrap().as_ref(),
                &[1, 1, rows, cols as i64]
            );
            let ring_vals = ring_mask.astype(DType::Int32).unwrap().to_int32().unwrap();
            let gap = i64::from(query_base) - ring.end;
            for r in 0..rows as usize {
                let q_pos = i64::from(query_base) + r as i64;
                for col in 0..cols {
                    let expected = if (col as i64) < slots {
                        // Ring slot `col` holds logical position `p` in `[ring.start, ring.end)`
                        // with `p % slots == col` (if live).
                        let d = (ring.end - 1 - col as i64).rem_euclid(slots);
                        let p = ring.end - 1 - d;
                        p >= ring.start && p <= q_pos && (q_pos - p) < window_size
                    } else {
                        let j = col as i64 - slots;
                        let p = ring.end + j;
                        let _ = gap;
                        p <= q_pos && (q_pos - p) < window_size
                    };
                    assert_eq!(
                        ring_vals[r * cols + col] != 0,
                        expected,
                        "Ring causal mask mismatch at query_base={query_base}, ({r}, {col})"
                    );
                }
            }
        }
    }
}
