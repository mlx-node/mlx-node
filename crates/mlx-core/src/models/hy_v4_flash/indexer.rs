//! Hy4 k-pool indexer (llama.cpp PR #32517 `build_kpool_select`): picks the
//! cells an indexed layer attends.
//!
//! ```text
//! tok_k  = rms(attn_k·x)·k_norm                     [n, d] f32, not roped
//! group g = positions [kp·g, kp·g + kp), closed once all members are in
//! pooled = Σ_slot (Wv·tok_k)·softmax_slot(Wg·tok_k + ape)   per channel
//! key_g  = rope(rms(pooled)·compressor_norm, kp·g)  -> PooledBuf, f16, in place
//! iq     = rope(q_b·qr, t)  [n, H, d]               w = proj·x · (H·d)^-½
//! score[t, g] = Σ_h w[t, h]·relu(iq[t, h]·key_g)    g < visible(t)
//! cells(t) = kp cells of each of the top n_top groups + own tail kp·visible(t) ..= t
//! ```
//!
//! With `select_tail` a group is visible to `t` once it ends before `t`
//! (`visible = t / kp`), else once it ends at or before `t`. Rows with at most
//! `n_top` visible groups attend every earlier cell. Other rows pick on the
//! GPU: score descending, ties to the lowest group. Groups close before any
//! row of the call is scored, so a chunked call picks what one call picks.

use std::ops::Range;

use napi::{Error, Result};

use super::cache::{LatentBuf, WINDOW_SLACK};
use super::config::{Attn, HyV4FlashConfig};
use super::moe::{RowKind, per_row, qlinear_for};
use super::ops::{
    RopePos, fast_partial_mrope_tail_with_pos, fast_partial_rope_tail,
    fast_partial_rope_tail_with_rope_pos, rms_norm, rope_inv_freqs, rope_positions_3d_f32,
};
use super::weights::{Dense, IndexerWeights};
use crate::array::{DType, MxArray};
use crate::models::moe_common::{INDEX_CHUNK_BYTES, inv_freqs, linear};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 indexer: {msg}"))
}

/// The sizes and rules one layer's indexer runs with.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerGeometry {
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub kpool: usize,
    /// History groups picked by score.
    pub n_top: usize,
    /// The query's own group is attended through its tail cells.
    pub select_tail: bool,
    pub eps: f32,
    pub weight_scale: f32,
    pub rope_theta: f32,
}

/// What one call `[start, start + n)` does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallPlan {
    /// Groups the call closes (pooled rows written).
    pub groups: Range<usize>,
    /// Open positions carried in from earlier calls.
    pub open_in: Range<usize>,
    /// Open positions carried out to the next call.
    pub tail_out: Range<usize>,
    /// Rows that attend every earlier cell.
    pub dense: Range<usize>,
    /// Rows that pick groups by score.
    pub sparse: Range<usize>,
    /// Index row width of the call.
    pub kmax: usize,
    /// Pooled keys scored (every group closed after the call).
    pub cols: usize,
}

impl IndexerGeometry {
    /// The indexer of layer `layer` of `cfg`; refuses a sliding layer.
    pub fn of(cfg: &HyV4FlashConfig, layer: usize) -> Result<Self> {
        let l = cfg
            .layers
            .get(layer)
            .ok_or_else(|| bad(format!("layer {layer} of {}", cfg.layers.len())))?;
        if l.attn != Attn::Indexed {
            return Err(bad(format!("layer {layer} is a sliding-window layer")));
        }
        let ix = &cfg.indexer;
        Ok(Self {
            n_heads: ix.n_heads,
            head_dim: ix.head_dim,
            rope_dim: cfg.mla.rope_dim,
            kpool: ix.kpool,
            n_top: ix.n_top_pool(),
            select_tail: ix.select_tail,
            eps: cfg.norm_eps,
            weight_scale: ix.weight_scale(),
            rope_theta: l.rope_theta,
        })
    }

    /// Groups query `t` may pick from.
    pub fn visible(&self, t: usize) -> usize {
        if self.select_tail {
            t / self.kpool
        } else {
            (t + 1) / self.kpool
        }
    }

    pub fn picked(&self, t: usize) -> usize {
        self.visible(t).min(self.n_top)
    }

    /// The own-group cells query `t` attends besides its picked groups.
    pub fn tail_cells(&self, t: usize) -> Range<usize> {
        self.kpool * self.visible(t)..t + 1
    }

    /// Cells query `t` attends.
    pub fn cells(&self, t: usize) -> usize {
        self.kpool * self.picked(t) + self.tail_cells(t).len()
    }

    /// Query `t` attends every earlier cell.
    pub fn is_dense(&self, t: usize) -> bool {
        self.visible(t) <= self.n_top
    }

    /// The first query that picks by score.
    pub fn first_sparse(&self) -> usize {
        self.kpool * (self.n_top + 1) - usize::from(!self.select_tail)
    }

    /// Index slots of the own-group tail.
    pub fn tail_slots(&self) -> usize {
        self.kpool - usize::from(!self.select_tail)
    }

    /// Index row width of a call with a scored row.
    pub fn kmax(&self) -> usize {
        self.kpool * self.n_top + self.tail_slots()
    }

    pub fn plan(&self, start: usize, n: usize) -> CallPlan {
        let kp = self.kpool;
        let end = start + n;
        let (before, after) = (start / kp, end / kp);
        let split = self.first_sparse().clamp(start, end);
        CallPlan {
            groups: before..after,
            open_in: kp * before..start,
            tail_out: kp * after..end,
            dense: start..split,
            sparse: split..end,
            kmax: if split < end { self.kmax() } else { end },
            cols: after,
        }
    }
}

/// Bytes of one score row over `cols` pooled keys (`[heads, cols]` f32).
pub fn score_row_bytes(heads: usize, cols: usize) -> usize {
    4 * heads * cols
}

/// Query rows per score sub-chunk within `budget`.
pub fn score_rows(heads: usize, cols: usize, budget: usize) -> usize {
    (budget / score_row_bytes(heads, cols).max(1)).max(1)
}

/// Index rows of the dense queries `start..start + n`: row `t` lists
/// `0..=t`, padded with `-1` to `width` slots.
pub fn dense_rows(start: usize, n: usize, width: usize) -> Result<Vec<i32>> {
    let mut idx = Vec::with_capacity(n * width);
    for t in start..start + n {
        if t >= width {
            return Err(bad(format!("dense row {t} does not fit {width} slots")));
        }
        idx.extend((0..=t).map(|k| k as i32));
        idx.extend(std::iter::repeat_n(-1, width - t - 1));
    }
    Ok(idx)
}

/// `[r, n_top]` i32 ids of the groups each score row picks, ascending, `-1`
/// where a row has fewer visible groups. Row `i` sees groups `<
/// visible[i]`; it takes the `n_top` best by score, ties to the lowest
/// group. `scores [r, cols]` f32, `cols >= n_top`.
pub fn pick_groups(scores: &MxArray, visible: &[i32], n_top: usize) -> Result<MxArray> {
    let d = scores.shape()?.as_ref().to_vec();
    let &[r, cols] = d.as_slice() else {
        return Err(bad(format!("scores must be [rows, groups], got {d:?}")));
    };
    let top = i64::try_from(n_top).map_err(|_| bad("n_top exceeds i64"))?;
    if r != visible.len() as i64 || top == 0 || cols < top {
        return Err(bad(format!(
            "scores {d:?} for {} rows and {n_top} picks",
            visible.len()
        )));
    }
    let i32_of = |v: i64| i32::try_from(v).map_err(|_| bad(format!("{v} exceeds i32")));
    let kth = i32_of(top - 1)?;
    let ids = MxArray::arange(0.0, cols as f64, None, Some(DType::Int32))?.reshape(&[1, cols])?;
    let vis = ids.less(&MxArray::from_int32(visible, &[r, 1])?)?;
    let inf = MxArray::from_float32(&[f32::INFINITY], &[1])?;
    // ascending order of `neg` is the pick order; invisible groups sort last
    let neg = vis.where_(&scores.astype(DType::Float32)?.negative()?, &inf)?;
    let th = neg
        .partition(kth, Some(-1))?
        .slice(&[0, top - 1], &[r, top])?;
    let better = neg.less(&th)?;
    let tie = neg.equal(&th)?.logical_and(&vis)?;
    let need = MxArray::from_int32(&[i32_of(top)?], &[1])?
        .sub(&better.astype(DType::Int32)?.sum(Some(&[-1]), Some(true))?)?;
    let rank = tie.astype(DType::Int32)?.cumsum(-1)?;
    let sel = better.logical_or(&tie.logical_and(&rank.less_equal(&need)?)?)?;
    let past = MxArray::from_int32(&[i32_of(cols)?], &[1])?;
    let key = sel.where_(&ids, &ids.add(&past)?)?;
    let got = key
        .partition(kth, Some(-1))?
        .slice(&[0, 0], &[r, top])?
        .sort(Some(-1))?;
    got.less(&past)?
        .where_(&got, &MxArray::from_int32(&[-1], &[1])?)
}

/// Group ids `[r, k]` (`-1` = none) -> their cells `[r, k·kpool]`.
pub fn group_cells(ids: &MxArray, kpool: usize) -> Result<MxArray> {
    let r = ids.shape_at(0)?;
    let k = ids.shape_at(1)?;
    let kp = kpool as i64;
    let ids = ids.reshape(&[r, k, 1])?;
    let base = ids.mul(&MxArray::from_int32(&[kpool as i32], &[1])?)?;
    let slot =
        MxArray::arange(0.0, kpool as f64, None, Some(DType::Int32))?.reshape(&[1, 1, kp])?;
    ids.greater_equal(&MxArray::from_int32(&[0], &[1])?)?
        .where_(&base.add(&slot)?, &MxArray::from_int32(&[-1], &[1])?)?
        .reshape(&[r, k * kp])
}

/// `Σ_h w[r, h]·relu(q[r, h]·key_g)`: `q [r, H, d]`, `w [r, H]`, `keys
/// [cols, d]` -> `[r, cols]` f32.
pub fn scores(q: &MxArray, w: &MxArray, keys: &MxArray) -> Result<MxArray> {
    let r = q.shape_at(0)?;
    let h = q.shape_at(1)?;
    let d = q.shape_at(2)?;
    let cols = keys.shape_at(0)?;
    let sc = q
        .astype(DType::Float32)?
        .reshape(&[r * h, d])?
        .matmul(&keys.astype(DType::Float32)?.transpose(Some(&[1, 0]))?)?
        .reshape(&[r, h, cols])?;
    sc.maximum(&MxArray::from_float32(&[0.0], &[1])?)?
        .mul(&w.astype(DType::Float32)?.reshape(&[r, h, 1])?)?
        .sum(Some(&[1]), Some(false))
}

/// Extra slots reserved in [`TokTail`]'s circular ring beyond `keep` so
/// decode steps up to 6 rows write disjoint slots and roll back in O(1)
/// without cloning the ring buffer.
pub(crate) const TAIL_ROLLBACK_SLACK: usize = 6;

fn linear_tail_range(
    buf: &MxArray,
    cap: usize,
    width: i64,
    first_pos: usize,
    count: usize,
    detach: bool,
) -> Result<MxArray> {
    let lo = first_pos % cap;
    if lo + count <= cap {
        let view = buf.slice(&[lo as i64, 0], &[(lo + count) as i64, width])?;
        if detach { view.deep_copy() } else { Ok(view) }
    } else {
        let head = buf.slice(&[lo as i64, 0], &[cap as i64, width])?;
        let tail = buf.slice(&[0, 0], &[(lo + count - cap) as i64, width])?;
        MxArray::concatenate(&head, &tail, 0)
    }
}

/// RoPE position mode for indexer key compression and query rotation:
/// - `OneD { rope_delta }`: text-only (`rope_delta == 0`, keeping `try_kpool_compress`
///   100% active) or post-image decode (`rope_delta <= 0`, shifted 1D positions).
/// - `ThreeD { positions, sections }`: multimodal prefill overlapping image tokens,
///   rotating each pooled group at the 3D position `[t, h, w]` of its FIRST member.
#[derive(Clone, Copy, Debug)]
pub enum IndexerPos<'a> {
    OneD {
        rope_delta: i64,
    },
    ThreeD {
        positions: &'a [[i64; 3]],
        sections: [usize; 3],
    },
}

impl Default for IndexerPos<'_> {
    fn default() -> Self {
        Self::OneD { rope_delta: 0 }
    }
}

fn shifted_u64(cell: usize, rope_delta: i64) -> Result<u64> {
    let v = (cell as i64).checked_add(rope_delta).ok_or_else(|| {
        bad(format!(
            "shifted position overflow at {cell} + {rope_delta}"
        ))
    })?;
    u64::try_from(v).map_err(|_| bad(format!("negative shifted position {v}")))
}

/// `tok_k` rows of positions `len - held .. len` (the open group and up to
/// `WINDOW_SLACK` positions before it), f32. Live tails use a fixed circular
/// ring buffer (`ring_cap > 0`) updated in place via `Hy4RingWrite`; snapshots
/// and restored `of_rows` tails hold a linear `[held, width]` array (`ring_cap == 0`).
#[derive(Clone)]
pub struct TokTail {
    kpool: usize,
    width: i64,
    keep: usize,
    rows: Option<MxArray>,
    ring_cap: usize,
    held: usize,
    len: usize,
    /// First-member 3D M-RoPE position `[t, h, w]` of the currently open group
    /// (`len % kpool != 0`) whenever opened during a 3D multimodal chunk or a
    /// shifted 1D step (`rope_delta != 0`).
    open_pos: Option<[i64; 3]>,
    /// Tiny CPU history `(group_id, [t, h, w])` of recently closed non-plain
    /// groups within `keep` rows so truncation / DFly2 rollback can reopen a
    /// closed group with its exact original first-member M-RoPE coordinate.
    /// Stays empty (zero allocations) on plain 1D text-only paths.
    recent_group_pos: Vec<(usize, [i64; 3])>,
}

impl TokTail {
    #[cfg(not(feature = "test-hooks"))]
    fn new(g: &IndexerGeometry) -> Self {
        Self::new_inner(g)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(g: &IndexerGeometry) -> Self {
        Self::new_inner(g)
    }

    fn new_inner(g: &IndexerGeometry) -> Self {
        Self {
            kpool: g.kpool,
            width: g.head_dim as i64,
            keep: g.kpool - 1 + WINDOW_SLACK,
            rows: None,
            ring_cap: 0,
            held: 0,
            len: 0,
            open_pos: None,
            recent_group_pos: Vec::new(),
        }
    }

    /// 3D M-RoPE position of the currently open group's first member, if opened
    /// during a 3D multimodal chunk or shifted 1D step.
    pub fn open_pos(&self) -> Option<[i64; 3]> {
        self.open_pos
    }

    pub fn set_open_pos(&mut self, open_pos: Option<[i64; 3]>) {
        self.open_pos = open_pos;
    }

    pub fn kpool(&self) -> usize {
        self.kpool
    }

    /// Recently closed non-plain groups `(group_id, [t, h, w])` retained within
    /// the tail rollback window so truncation/rewind restores `open_pos`.
    pub fn recent_group_pos(&self) -> &[(usize, [i64; 3])] {
        &self.recent_group_pos
    }

    pub fn set_recent_group_pos(&mut self, entries: Vec<(usize, [i64; 3])>) {
        self.recent_group_pos = entries;
        self.prune_recent_group_pos();
    }

    fn record_closed_group_pos(&mut self, group_id: usize, pos: [i64; 3]) {
        if let Some(entry) = self
            .recent_group_pos
            .iter_mut()
            .rev()
            .find(|(g, _)| *g == group_id)
        {
            entry.1 = pos;
        } else {
            self.recent_group_pos.push((group_id, pos));
        }
    }

    fn prune_recent_group_pos(&mut self) {
        if self.recent_group_pos.is_empty() {
            return;
        }
        let min_group = self.len.saturating_sub(self.keep) / self.kpool;
        self.recent_group_pos.retain(|&(g, _)| g >= min_group);
    }
}

/// Upper bound on `TokTail::recent_group_pos` entries for a given `(kpool, keep)`.
pub(crate) fn max_recent_group_pos_for(kpool: usize, keep: usize) -> usize {
    keep / kpool.max(1) + 2
}

/// Upper bound on `TokTail::recent_group_pos` entries for `g`.
pub(crate) fn max_recent_group_pos(g: &IndexerGeometry) -> usize {
    let keep = g.kpool.saturating_sub(1) + WINDOW_SLACK;
    max_recent_group_pos_for(g.kpool, keep)
}

impl TokTail {
    pub(crate) fn target_ring_cap(&self) -> usize {
        self.keep + TAIL_ROLLBACK_SLACK
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn ring_cap(&self) -> usize {
        self.ring_cap
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ring_cap(&self) -> usize {
        self.ring_cap
    }

    /// Max rows a push can append without touching any of the `keep` held rows,
    /// enabling O(1) rollback with zero buffer clone.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn rollback_slack(&self) -> usize {
        self.ring_cap.saturating_sub(self.keep)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn rollback_slack(&self) -> usize {
        self.ring_cap.saturating_sub(self.keep)
    }

    /// Positions seen.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `tok_k` rows held now.
    pub fn held(&self) -> usize {
        self.held
    }

    /// Most `tok_k` rows ever held.
    pub fn keep(&self) -> usize {
        self.keep
    }

    /// A tail of `len` positions holding `rows [held, d]` (f32), the
    /// `tok_k` rows of its last `held` positions. Refused past `keep` rows,
    /// past `len`, or without the open group's rows.
    pub fn of_rows(g: &IndexerGeometry, rows: Option<MxArray>, len: usize) -> Result<Self> {
        let mut t = Self::new(g);
        let held = match &rows {
            None => 0,
            Some(r) => match r.shape()?.as_ref() {
                &[n, w] if w == t.width && n > 0 => n as usize,
                s => {
                    return Err(bad(format!("tail rows {s:?}, need [n > 0, {}]", t.width)));
                }
            },
        };
        let open = len % t.kpool;
        if held > t.keep || held > len || held < open {
            return Err(bad(format!(
                "a tail of {len} positions with {held} rows (keep {}, open {open})",
                t.keep
            )));
        }
        t.rows = rows.map(|r| r.astype(DType::Float32)).transpose()?;
        t.ring_cap = 0;
        t.held = held;
        t.len = len;
        Ok(t)
    }

    /// The held rows `[held, d]` f32 (for linear snapshots / `of_rows`).
    pub fn rows(&self) -> Option<&MxArray> {
        self.rows.as_ref()
    }

    /// Detached linear oldest-first `[held, d]` copy (unevaluated).
    pub(crate) fn snapshot_lazy(&self) -> Result<Self> {
        if self.held == 0 {
            return Ok(Self {
                kpool: self.kpool,
                width: self.width,
                keep: self.keep,
                rows: None,
                ring_cap: 0,
                held: 0,
                len: self.len,
                open_pos: self.open_pos,
                recent_group_pos: self.recent_group_pos.clone(),
            });
        }
        let buf = self
            .rows
            .as_ref()
            .ok_or_else(|| bad("tok_k rows missing"))?;
        let linear = if self.ring_cap == 0 {
            buf.clone()
        } else {
            let first_pos = self.len - self.held;
            linear_tail_range(buf, self.ring_cap, self.width, first_pos, self.held, true)?
        };
        Ok(Self {
            kpool: self.kpool,
            width: self.width,
            keep: self.keep,
            rows: Some(linear),
            ring_cap: 0,
            held: self.held,
            len: self.len,
            open_pos: self.open_pos,
            recent_group_pos: self.recent_group_pos.clone(),
        })
    }

    /// Detached linear oldest-first copy as of an earlier position `target_len <= self.len`
    /// (unevaluated). Returns `Ok(None)` when `target_len > self.len` or the open group
    /// rows needed at `target_len` are no longer held.
    pub(crate) fn snapshot_at_lazy(&self, target_len: usize) -> Result<Option<Self>> {
        if target_len == self.len {
            return self.snapshot_lazy().map(Some);
        }
        if target_len > self.len {
            return Ok(None);
        }
        let first_valid = self.len - self.held;
        let closed = target_len / self.kpool;
        if target_len > closed * self.kpool && closed * self.kpool < first_valid {
            return Ok(None);
        }
        let snap_held = target_len.saturating_sub(first_valid).min(self.keep);
        let rows = if snap_held == 0 {
            None
        } else {
            let buf = self
                .rows
                .as_ref()
                .ok_or_else(|| bad("tok_k rows missing"))?;
            let first_pos = target_len - snap_held;
            let linear = if self.ring_cap == 0 {
                let lo = (first_pos - first_valid) as i64;
                let hi = (target_len - first_valid) as i64;
                buf.slice(&[lo, 0], &[hi, self.width])?.deep_copy()?
            } else {
                linear_tail_range(buf, self.ring_cap, self.width, first_pos, snap_held, true)?
            };
            Some(linear)
        };
        let open_pos = if target_len.is_multiple_of(self.kpool) {
            None
        } else if closed < self.len / self.kpool {
            self.recent_group_pos
                .iter()
                .rev()
                .find(|&&(g, _)| g == closed)
                .map(|&(_, p)| p)
        } else {
            self.open_pos
        };
        let min_group = target_len.saturating_sub(self.keep) / self.kpool;
        let recent_group_pos = self
            .recent_group_pos
            .iter()
            .copied()
            .filter(|&(g, _)| g >= min_group && g < closed)
            .collect();
        Ok(Some(Self {
            kpool: self.kpool,
            width: self.width,
            keep: self.keep,
            rows,
            ring_cap: 0,
            held: snap_held,
            len: target_len,
            open_pos,
            recent_group_pos,
        }))
    }

    /// Evaluated detached linear oldest-first `[held, d]` snapshot so live ring
    /// buffers drop back to refcount 1.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn snapshot(&self) -> Result<Self> {
        let snap = self.snapshot_lazy()?;
        if let Some(rows) = snap.rows()
            && self.ring_cap > 0
        {
            MxArray::eval_arrays_with_context(&[rows], "hy_v4_flash indexer tail snapshot")?;
        }
        Ok(snap)
    }

    pub fn nbytes(&self) -> usize {
        self.rows.as_ref().map_or(0, MxArray::nbytes)
    }

    /// Positions of the open group when `groups` groups are pooled.
    fn open(&self, groups: usize) -> Range<usize> {
        self.kpool * groups..self.len
    }

    /// Backing buffer, start slot, and circular capacity for reading the last
    /// `n` held rows without slicing or concatenating.
    fn open_ring_args(&self, n: usize) -> Result<Option<(&MxArray, usize, usize)>> {
        if n == 0 {
            return Ok(None);
        }
        if n > self.held {
            return Err(bad(format!("{n} open rows needed, {} held", self.held)));
        }
        let buf = self
            .rows
            .as_ref()
            .ok_or_else(|| bad("tok_k rows missing"))?;
        if self.ring_cap > 0 {
            let first = self.len - n;
            Ok(Some((buf, first % self.ring_cap, self.ring_cap)))
        } else {
            Ok(Some((buf, self.held - n, self.held)))
        }
    }

    /// The last `n` held rows (`n <= held`) in oldest-first linear order.
    fn last_rows(&self, n: usize) -> Result<Option<MxArray>> {
        if n == 0 {
            return Ok(None);
        }
        let held = self.held;
        if n > held {
            return Err(bad(format!("{n} open rows needed, {held} held")));
        }
        let r = self
            .rows
            .as_ref()
            .ok_or_else(|| bad("tok_k rows missing"))?;
        if self.ring_cap > 0 {
            let first = self.len - n;
            Ok(Some(linear_tail_range(
                r,
                self.ring_cap,
                self.width,
                first,
                n,
                false,
            )?))
        } else {
            Ok(Some(r.slice(
                &[(held - n) as i64, 0],
                &[held as i64, self.width],
            )?))
        }
    }

    /// Appends `tok [n, d]` (positions `len..len + n`) via in-place donated
    /// circular ring write.
    #[cfg(not(feature = "test-hooks"))]
    fn push(&mut self, tok: &MxArray) -> Result<()> {
        self.push_inner(tok)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn push(&mut self, tok: &MxArray) -> Result<()> {
        self.push_inner(tok)
    }

    fn push_inner(&mut self, tok: &MxArray) -> Result<()> {
        let n = tok.shape_at(0)? as usize;
        let cap = if self.ring_cap > 0 {
            self.ring_cap
        } else {
            self.target_ring_cap()
        };
        let cap_i64 = i64::try_from(cap).map_err(|_| bad("tail ring capacity exceeds i64"))?;

        let prev = if self.ring_cap > 0 {
            match self.rows.take() {
                Some(b) => b,
                None => MxArray::zeros(&[cap_i64, self.width], Some(DType::Float32))?,
            }
        } else {
            let zero = MxArray::zeros(&[cap_i64, self.width], Some(DType::Float32))?;
            if let Some(linear) = self.rows.take()
                && self.held > 0
            {
                let first_pos = self.len - self.held;
                let filled = super::ops::ring_write(&zero, &linear, first_pos % cap, cap)?;
                drop(zero);
                filled
            } else {
                zero
            }
        };

        let (src, write_start) = if n > cap {
            (
                tok.slice(&[(n - cap) as i64, 0], &[n as i64, self.width])?,
                self.len + n - cap,
            )
        } else {
            (tok.clone(), self.len)
        };
        let next = super::ops::ring_write(&prev, &src, write_start % cap, cap)?;
        drop(prev);
        self.rows = Some(next);
        self.ring_cap = cap;
        if let Some(buf) = self.rows.as_ref() {
            super::stats::defer(buf, "hy_v4_flash indexer tail")?;
        }
        self.held = (self.held + n).min(self.keep);
        self.len += n;
        Ok(())
    }

    /// Cuts this tail to `len` positions in place. O(1) metadata-only when
    /// backed by a circular ring; refused when open rows of `len` are gone.
    #[cfg(not(feature = "test-hooks"))]
    fn truncate_in_place(&mut self, len: usize) -> Result<()> {
        self.truncate_in_place_inner(len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn truncate_in_place(&mut self, len: usize) -> Result<()> {
        self.truncate_in_place_inner(len)
    }

    fn truncate_in_place_inner(&mut self, len: usize) -> Result<()> {
        let now = self.len;
        if len > now {
            return Err(bad(format!("truncate to {len}, {now} positions held")));
        }
        if len == now {
            return Ok(());
        }
        let closed = len / self.kpool;
        let first = now - self.held;
        if len > closed * self.kpool && closed * self.kpool < first {
            return Err(bad(format!(
                "truncate {now} -> {len} needs tok_k from {}, held from {first}",
                closed * self.kpool
            )));
        }
        let rem = len.saturating_sub(first);
        let next_open_pos = if len.is_multiple_of(self.kpool) {
            None
        } else if closed < now / self.kpool {
            self.recent_group_pos
                .iter()
                .rev()
                .find(|&&(g, _)| g == closed)
                .map(|&(_, p)| p)
        } else {
            self.open_pos
        };
        if self.ring_cap > 0 {
            self.held = rem;
            self.len = len;
            self.open_pos = next_open_pos;
            self.recent_group_pos.retain(|&(g, _)| g < closed);
            return Ok(());
        }
        let rows = match (&self.rows, rem) {
            (_, 0) => None,
            (Some(r), k) => {
                let r = r.slice(&[0, 0], &[k as i64, self.width])?.deep_copy()?;
                super::stats::defer(&r, "hy_v4_flash indexer tail")?;
                Some(r)
            }
            (None, _) => return Err(bad("tok_k rows missing")),
        };
        self.rows = rows;
        self.held = rem;
        self.len = len;
        self.open_pos = next_open_pos;
        self.recent_group_pos.retain(|&(g, _)| g < closed);
        Ok(())
    }

    /// Reverts a circular-ring push of at most `rollback_slack()` rows in O(1),
    /// restoring the exact `prev_held` rows that were untouched in disjoint slots.
    #[cfg(not(feature = "test-hooks"))]
    fn rollback_push(&mut self, prev_len: usize, prev_held: usize) {
        self.rollback_push_inner(prev_len, prev_held);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn rollback_push(&mut self, prev_len: usize, prev_held: usize) {
        self.rollback_push_inner(prev_len, prev_held);
    }

    fn rollback_push_inner(&mut self, prev_len: usize, prev_held: usize) {
        self.len = prev_len;
        self.held = prev_held;
        let closed = prev_len / self.kpool;
        self.recent_group_pos.retain(|&(g, _)| g < closed);
    }

    fn rollback_push_with_pos(
        &mut self,
        prev_len: usize,
        prev_held: usize,
        prev_open_pos: Option<[i64; 3]>,
        prev_recent_group_pos: Vec<(usize, [i64; 3])>,
    ) {
        self.len = prev_len;
        self.held = prev_held;
        self.open_pos = prev_open_pos;
        self.recent_group_pos = prev_recent_group_pos;
    }

    /// GPU-resident circular ring push on CUDA `device == 0` via `kernels::hy4::ring_write`.
    pub(crate) fn cuda_push(&mut self, tok: &MxArray) -> Result<()> {
        self.cuda_push_with_detach(tok, false)
    }

    /// Like [`Self::cuda_push`]; when `detach_prev` is true (used only on large
    /// prefill chunks whose linear compressor still holds a lazy view of the
    /// previous ring), allocates or copies the destination buffer so in-place
    /// `Hy4RingWriteCuda` cannot overwrite the previous ring before it is read.
    fn cuda_push_with_detach(&mut self, tok: &MxArray, detach_prev: bool) -> Result<()> {
        let tok_f32 = if tok.dtype()? == DType::Float32 {
            tok.clone()
        } else {
            tok.astype(DType::Float32)?
        };
        let n = tok_f32.shape_at(0)? as usize;
        let cap = if self.ring_cap > 0 {
            self.ring_cap
        } else {
            self.target_ring_cap()
        };
        let cap_i64 = i64::try_from(cap).map_err(|_| bad("tail ring capacity exceeds i64"))?;
        let alloc_ring = || -> Result<MxArray> {
            if let Some(b) = MxArray::alloc_gpu_uninit(&[cap_i64, self.width], DType::Float32)? {
                return Ok(b);
            }
            let b = MxArray::zeros(&[cap_i64, self.width], Some(DType::Float32))?;
            MxArray::eval_arrays_with_context(&[&b], "hy_v4_flash indexer tail alloc")?;
            Ok(b)
        };

        let prev = if self.ring_cap > 0 {
            match self.rows.take() {
                Some(mut b) => {
                    if detach_prev {
                        if n >= cap {
                            alloc_ring()?
                        } else {
                            if b.is_available() {
                                b.promote_cuda_device()?;
                            }
                            b.deep_copy()?
                        }
                    } else {
                        if b.is_available() {
                            b.promote_cuda_device()?;
                        }
                        b
                    }
                }
                None => alloc_ring()?,
            }
        } else {
            let base = alloc_ring()?;
            if let Some(linear) = self.rows.take()
                && self.held > 0
            {
                let first_pos = self.len - self.held;
                let filled = super::ops::ring_write(&base, &linear, first_pos % cap, cap)?;
                drop(base);
                filled
            } else {
                base
            }
        };

        let (src, write_start) = if n > cap {
            (
                tok_f32.slice(&[(n - cap) as i64, 0], &[n as i64, self.width])?,
                self.len + n - cap,
            )
        } else {
            (tok_f32, self.len)
        };
        let next = match crate::kernels::hy4::ring_write_in_place(
            &prev,
            &src,
            write_start as i64,
            cap as i32,
        )? {
            Some(updated) => updated,
            None => super::ops::ring_write(&prev, &src, write_start % cap, cap)?,
        };
        drop(prev);
        super::stats::defer(&next, "hy_v4_flash indexer tail")?;
        self.rows = Some(next);
        self.ring_cap = cap;
        self.held = (self.held + n).min(self.keep);
        self.len += n;
        Ok(())
    }
}

/// The lengths and open rows of an indexer state, to go back to later.
#[derive(Clone)]
pub struct IndexerMark {
    tail: TokTail,
}

impl IndexerMark {
    pub fn len(&self) -> usize {
        self.tail.len
    }

    pub fn is_empty(&self) -> bool {
        self.tail.len == 0
    }

    pub fn tail(&self) -> &TokTail {
        &self.tail
    }

    /// The groups pooled at the mark; refused past the `pooled` groups held.
    fn groups(&self, pooled: usize) -> Result<usize> {
        let closed = self.tail.len / self.tail.kpool;
        if closed > pooled {
            return Err(bad(format!(
                "restore to {} positions, {pooled} groups pooled",
                self.tail.len
            )));
        }
        Ok(closed)
    }
}

/// Direct backing storage for fused indexer scoring without materializing
/// `[cols, d]` f32 keys.
enum ScoreKeys {
    Flat { pool: MxArray },
    Paged { pool: MxArray, pages: MxArray },
}

/// The pooled keys of the closed groups, in group order.
trait PooledKeys {
    fn groups(&self) -> usize;
    /// Storage dtype of pooled rows (`f16` in production, `f32` under test override).
    fn storage_dtype(&self) -> DType;
    /// Writes `keys [k, d]` as groups `first..first + k`; `first` must
    /// equal `groups()`.
    fn store(&mut self, keys: &MxArray, first: usize) -> Result<()>;
    /// Groups `0..k`, `[k, d]` f16.
    fn read(&self, k: usize) -> Result<MxArray>;
    /// Forgets the groups past `k` (`k <= groups()`).
    fn cut(&mut self, k: usize) -> Result<()>;
    /// Raw f16 pool view for fused scoring, when available.
    fn score_keys(&self) -> Result<Option<ScoreKeys>> {
        Ok(None)
    }
}

impl PooledKeys for LatentBuf {
    fn groups(&self) -> usize {
        self.len()
    }

    fn storage_dtype(&self) -> DType {
        super::cache::row_dtype()
    }

    fn store(&mut self, keys: &MxArray, first: usize) -> Result<()> {
        self.write(keys, first)
    }

    fn read(&self, k: usize) -> Result<MxArray> {
        self.rows()?.slice(&[0, 0], &[k as i64, self.width()])
    }

    fn cut(&mut self, k: usize) -> Result<()> {
        self.truncate(k)
    }

    fn score_keys(&self) -> Result<Option<ScoreKeys>> {
        if self.is_empty() {
            return Ok(None);
        }
        Ok(Some(ScoreKeys::Flat {
            pool: self.rows()?.clone(),
        }))
    }
}

/// A paged sequence's pooled keys: the index plane of pool layer `layer`
/// of the adapter's active request.
struct PlaneKeys<'a> {
    adapter: &'a mut PagedKVCacheAdapter,
    layer: u32,
    groups: &'a mut usize,
    pages: Option<MxArray>,
}

impl PooledKeys for PlaneKeys<'_> {
    fn groups(&self) -> usize {
        *self.groups
    }

    fn storage_dtype(&self) -> DType {
        match self.adapter.layer_kv_pool().index_dtype() {
            mlx_paged_attn::metal::MetalDtype::Float16 => DType::Float16,
            mlx_paged_attn::metal::MetalDtype::BFloat16 => DType::BFloat16,
            _ => DType::Float32,
        }
    }

    fn store(&mut self, keys: &MxArray, first: usize) -> Result<()> {
        if first != *self.groups {
            return Err(bad(format!(
                "index plane write at group {first}, {} pooled",
                self.groups
            )));
        }
        let k = keys.shape_at(0)? as usize;
        let at = u32::try_from(first).map_err(|_| bad("group id exceeds u32"))?;
        let written = self
            .adapter
            .store_index_rows(self.layer, keys, at)
            .map_err(bad)?;
        super::stats::defer(&written, "hy_v4_flash paged index store")?;
        *self.groups += k;
        Ok(())
    }

    fn read(&self, k: usize) -> Result<MxArray> {
        let k = u32::try_from(k).map_err(|_| bad("group count exceeds u32"))?;
        self.adapter.index_rows(self.layer, k).map_err(bad)
    }

    fn cut(&mut self, k: usize) -> Result<()> {
        if k > *self.groups {
            return Err(bad(format!(
                "index plane cut to {k} groups, {} pooled",
                self.groups
            )));
        }
        *self.groups = k;
        Ok(())
    }

    fn score_keys(&self) -> Result<Option<ScoreKeys>> {
        let Some(pages) = self.pages.as_ref() else {
            return Ok(None);
        };
        let pool = self.adapter.index_pool_array(self.layer).map_err(bad)?;
        Ok(Some(ScoreKeys::Paged {
            pool,
            pages: pages.clone(),
        }))
    }
}

/// Per-sequence indexer state of one layer: pooled keys of the closed
/// groups (one f16 `[cap / kpool, d]` buffer written in place) and the
/// `tok_k` tail.
pub struct IndexerState {
    pooled: LatentBuf,
    tail: TokTail,
}

impl IndexerState {
    /// Empty state for a context of `cap` positions.
    pub fn new(cap: usize, g: &IndexerGeometry) -> Self {
        Self {
            pooled: LatentBuf::new(cap / g.kpool, g.head_dim as i64),
            tail: TokTail::new(g),
        }
    }

    /// Positions seen.
    pub fn len(&self) -> usize {
        self.tail.len
    }

    pub fn is_empty(&self) -> bool {
        self.tail.is_empty()
    }

    /// Closed groups (pooled rows live).
    pub fn pooled_len(&self) -> usize {
        self.pooled.len()
    }

    /// The pooled key buffer; rows `0..pooled_len()` are live. A caller must
    /// not keep the handle past its call.
    pub fn pooled_rows(&self) -> Result<&MxArray> {
        self.pooled.rows()
    }

    /// Positions of the open group.
    pub fn open(&self) -> Range<usize> {
        self.tail.open(self.pooled.len())
    }

    /// `tok_k` rows held.
    pub fn held(&self) -> usize {
        self.tail.held
    }

    pub fn tail(&self) -> &TokTail {
        &self.tail
    }

    pub(crate) fn cuda_pooled_buf_clone(&self) -> Option<MxArray> {
        self.pooled.cuda_buf_clone()
    }

    pub(crate) fn cuda_restore_pooled_buf(&mut self, buf: Option<MxArray>) {
        self.pooled.cuda_restore_buf_opt(buf);
    }

    pub(crate) fn cuda_tail_rows_clone(&self) -> Option<MxArray> {
        self.tail.rows.clone()
    }

    pub(crate) fn cuda_restore_tail_rows(&mut self, rows: Option<MxArray>) {
        self.tail.rows = rows;
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_pooled_buf_available(&self) -> bool {
        self.pooled.is_buf_available()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_pooled_buf_available(&self) -> bool {
        self.pooled.is_buf_available()
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_tail_buf_available(&self) -> bool {
        self.tail.rows.as_ref().is_none_or(MxArray::is_available)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_tail_buf_available(&self) -> bool {
        self.tail.rows.as_ref().is_none_or(MxArray::is_available)
    }

    pub fn mark(&self) -> IndexerMark {
        IndexerMark {
            tail: self
                .tail
                .snapshot_lazy()
                .unwrap_or_else(|_| self.tail.clone()),
        }
    }

    /// Goes back to `m`; the pooled rows below `m`'s closed groups must not
    /// have been rewritten since.
    pub fn restore(&mut self, m: IndexerMark) -> Result<()> {
        restore_in(&mut self.pooled, &mut self.tail, m)
    }

    /// Reverts a ring push of at most `rollback_slack()` rows in O(1),
    /// restoring exact `prev_len`, `prev_held`, and closed group count.
    pub(crate) fn rollback_push(&mut self, prev_len: usize, prev_held: usize) -> Result<()> {
        self.pooled.cut(prev_len / self.tail.kpool)?;
        self.tail.rollback_push(prev_len, prev_held);
        Ok(())
    }

    pub(crate) fn rollback_push_with_pos(
        &mut self,
        prev_len: usize,
        prev_held: usize,
        prev_open_pos: Option<[i64; 3]>,
        prev_recent_group_pos: Vec<(usize, [i64; 3])>,
    ) -> Result<()> {
        self.pooled.cut(prev_len / self.tail.kpool)?;
        self.tail
            .rollback_push_with_pos(prev_len, prev_held, prev_open_pos, prev_recent_group_pos);
        Ok(())
    }

    /// Reverts a failed first write on a previously empty indexer state.
    pub(crate) fn reset_empty(&mut self) -> Result<()> {
        self.pooled.cut(0)?;
        self.tail.rows = None;
        self.tail.ring_cap = 0;
        self.tail.held = 0;
        self.tail.len = 0;
        self.tail.open_pos = None;
        self.tail.recent_group_pos.clear();
        Ok(())
    }

    /// Fills an empty state: the pooled keys `[k, d]` of groups `0..k`
    /// (none when `k = 0`) and `tail`, which must close exactly `k` groups.
    pub fn fill(&mut self, pooled: Option<&MxArray>, tail: TokTail) -> Result<()> {
        if !self.is_empty() || !self.pooled.is_empty() {
            return Err(bad("fill of an indexer that holds positions"));
        }
        if (tail.kpool, tail.width) != (self.tail.kpool, self.tail.width) {
            return Err(bad("fill with a tail of another indexer"));
        }
        let k = pooled.map(|p| p.shape_at(0)).transpose()?.unwrap_or(0) as usize;
        if tail.len / tail.kpool != k {
            return Err(bad(format!(
                "a tail of {} positions over {k} pooled groups",
                tail.len
            )));
        }
        if let Some(p) = pooled {
            self.pooled.write(p, 0)?;
        }
        self.tail = tail;
        Ok(())
    }

    /// Appends the pooled keys `[k, d]` of the next closed groups to a state
    /// being filled, which has seen no position yet.
    pub fn append_pooled(&mut self, pooled: &MxArray) -> Result<()> {
        if !self.is_empty() {
            return Err(bad("fill of an indexer that holds positions"));
        }
        if pooled.shape_at(0)? > 0 {
            let at = self.pooled.len();
            self.pooled.write(pooled, at)?;
        }
        Ok(())
    }

    /// Ends a fill by [`Self::append_pooled`]: `tail` must close exactly
    /// the groups appended.
    pub fn close_fill(&mut self, tail: TokTail) -> Result<()> {
        if !self.is_empty() {
            return Err(bad("fill of an indexer that holds positions"));
        }
        if (tail.kpool, tail.width) != (self.tail.kpool, self.tail.width) {
            return Err(bad("fill with a tail of another indexer"));
        }
        let k = self.pooled.len();
        if tail.len / tail.kpool != k {
            return Err(bad(format!(
                "a tail of {} positions over {k} pooled groups",
                tail.len
            )));
        }
        self.tail = tail;
        Ok(())
    }

    /// Drops the positions past `len`. Refused when the open rows of `len`
    /// are no longer held.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        let mut tail = self.tail.clone();
        tail.truncate_in_place(len)?;
        self.pooled.truncate(len / tail.kpool)?;
        self.tail = tail;
        Ok(())
    }

    pub fn nbytes(&self) -> usize {
        self.pooled.nbytes() + self.tail.nbytes()
    }
}

/// Transactional rollback snapshot for [`PagedIndexerState`] across deferred CUDA writes.
pub(crate) struct PagedIndexerCudaRollback {
    rows: Option<MxArray>,
    ring_cap: usize,
    len: usize,
    held: usize,
    groups: usize,
    open_pos: Option<[i64; 3]>,
    recent_group_pos: Vec<(usize, [i64; 3])>,
}

/// Per-sequence indexer state of one layer of a paged sequence: the pooled
/// keys live in the index plane of pool layer `layer` (8 groups per 32-row
/// block), so only the count and the `tok_k` tail are held here.
pub struct PagedIndexerState {
    layer: u32,
    groups: usize,
    tail: TokTail,
}

impl PagedIndexerState {
    pub fn new(layer: u32, g: &IndexerGeometry) -> Self {
        Self {
            layer,
            groups: 0,
            tail: TokTail::new(g),
        }
    }

    /// The state at `tail.len()` positions with every closed group in the
    /// index plane.
    pub fn at(layer: u32, tail: TokTail) -> Self {
        Self {
            layer,
            groups: tail.len / tail.kpool,
            tail,
        }
    }

    /// The pool layer.
    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// Positions seen.
    pub fn len(&self) -> usize {
        self.tail.len
    }

    pub fn is_empty(&self) -> bool {
        self.tail.is_empty()
    }

    /// Closed groups (index plane rows live).
    pub fn pooled_len(&self) -> usize {
        self.groups
    }

    /// Positions of the open group.
    pub fn open(&self) -> Range<usize> {
        self.tail.open(self.groups)
    }

    pub fn tail(&self) -> &TokTail {
        &self.tail
    }

    /// Whether the currently open group carries a recorded M-RoPE / shifted 1D coordinate.
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_open_pos(&self) -> bool {
        self.tail.open_pos.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_open_pos(&self) -> bool {
        self.tail.open_pos.is_some()
    }

    /// Whether the currently open group carries a recorded `open_pos` that does not
    /// match the 1D shifted coordinate `[open.start + rope_delta; 3]`.
    pub(crate) fn has_non_1d_open_pos(&self, rope_delta: i64) -> bool {
        let Some(open_p3) = self.tail.open_pos else {
            return false;
        };
        let open = self.open();
        if open.is_empty() {
            return true;
        }
        let expected = i64::try_from(open.start)
            .ok()
            .and_then(|s| s.checked_add(rope_delta))
            .filter(|&p| p >= 0)
            .map(|p| [p, p, p]);
        expected != Some(open_p3)
    }

    /// Snapshots every mutable field of this state for transactional rollback across
    /// deferred CUDA writes.
    pub(crate) fn cuda_snapshot_state(&self) -> PagedIndexerCudaRollback {
        PagedIndexerCudaRollback {
            rows: self.tail.rows.clone(),
            ring_cap: self.tail.ring_cap,
            len: self.tail.len,
            held: self.tail.held,
            groups: self.groups,
            open_pos: self.tail.open_pos,
            recent_group_pos: self.tail.recent_group_pos.clone(),
        }
    }

    /// Restores all mutable fields captured by [`Self::cuda_snapshot_state`].
    ///
    /// When `rb.ring_cap > 0 && in_place_written > 0`, defensively clamps
    /// `self.tail.held` to `rb.held.min(rb.ring_cap.saturating_sub(in_place_written))`
    /// so no overwritten circular-ring slot can remain counted in `held`.
    pub(crate) fn cuda_restore_state(
        &mut self,
        rb: PagedIndexerCudaRollback,
        in_place_written: usize,
    ) {
        self.tail.rows = rb.rows;
        self.tail.ring_cap = rb.ring_cap;
        self.tail.len = rb.len;
        self.tail.held = if rb.ring_cap > 0 && in_place_written > 0 {
            rb.held.min(rb.ring_cap.saturating_sub(in_place_written))
        } else {
            rb.held
        };
        self.groups = rb.groups;
        self.tail.open_pos = rb.open_pos;
        self.tail.recent_group_pos = rb.recent_group_pos;
    }

    pub fn mark(&self) -> IndexerMark {
        IndexerMark {
            tail: self
                .tail
                .snapshot_lazy()
                .unwrap_or_else(|_| self.tail.clone()),
        }
    }

    /// Goes back to `m`; the index plane rows below `m`'s closed groups must
    /// not have been rewritten since.
    pub fn restore(&mut self, m: IndexerMark) -> Result<()> {
        self.groups = m.groups(self.groups)?;
        self.tail = m.tail;
        Ok(())
    }

    /// Drops the positions past `len`. Refused when the open rows of `len`
    /// are no longer held.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        self.tail.truncate_in_place(len)?;
        self.groups = len / self.tail.kpool;
        Ok(())
    }

    /// Bytes held outside the pool.
    pub fn nbytes(&self) -> usize {
        self.tail.nbytes()
    }
}

fn restore_in<P: PooledKeys>(pooled: &mut P, tail: &mut TokTail, m: IndexerMark) -> Result<()> {
    let closed = m.groups(pooled.groups())?;
    pooled.cut(closed)?;
    *tail = m.tail;
    Ok(())
}

/// What an indexed layer needs besides its attention weights.
pub struct Indexing<'a> {
    pub indexer: &'a Indexer,
    pub weights: &'a IndexerWeights,
    pub state: &'a mut IndexerState,
    pub kind: RowKind,
}

/// `Indexing` of a paged sequence.
pub struct PagedIndexing<'a> {
    pub indexer: &'a Indexer,
    pub weights: &'a IndexerWeights,
    pub state: &'a mut PagedIndexerState,
    pub kind: RowKind,
}

/// Wave-hoisted indexer projections computed once over all owners' rows
/// (`tok_k` for every row, plus `iq` and `hw` when at least one owner has
/// sparse rows) and sliced per owner in the attention core.
#[derive(Clone)]
pub struct PrecomputedIndexer {
    pub tok_k: MxArray,
    pub iq: Option<MxArray>,
    pub hw: Option<MxArray>,
}

impl PrecomputedIndexer {
    /// Owner `owner`'s rows of a wave's precomputed indexer projections.
    pub fn owner(&self, wave: &super::batch::Wave, owner: usize) -> Result<Self> {
        Ok(Self {
            tok_k: wave.owner_rows(&self.tok_k, owner)?,
            iq: self
                .iq
                .as_ref()
                .map(|q| wave.owner_rows(q, owner))
                .transpose()?,
            hw: self
                .hw
                .as_ref()
                .map(|w| wave.owner_rows(w, owner))
                .transpose()?,
        })
    }
}

/// One lane's inputs and mutable indexer state for [`Indexer::select_paged_slots_batch`].
pub struct PagedBatchLane<'a> {
    pub seq: SeqId,
    pub x: &'a MxArray,
    pub qr: &'a MxArray,
    pub start: usize,
    pub pre: Option<&'a PrecomputedIndexer>,
    pub state: &'a mut PagedIndexerState,
    pub slots: &'a super::paged::SlotMap,
}

/// Pre-built wave-wide GPU metadata for multi-lane batched paged indexer
/// scoring + top-k, hoisted once per wave and reused across all indexed
/// layers (cutting 72 -> 6 host->GPU `from_int32` uploads and 48 -> 4 CPU
/// `block_ids()` scans per 12-layer wave).
pub struct WaveIndexerBatchMeta {
    geometry: (usize, usize, bool, usize, usize),
    lane_specs: Vec<(SeqId, usize, usize)>,
    lane_tables: Vec<(u64, u64)>,
    plans: Vec<CallPlan>,
    sparse_indices: Vec<usize>,
    sparse_page_counts: Vec<usize>,
    sparse_starts: Vec<usize>,
    sparse_counts: Vec<usize>,
    pt_arr: MxArray,
    meta_arr: MxArray,
    vis_arr: MxArray,
    ts_arr: MxArray,
    tl_arr: MxArray,
    rl_arr: MxArray,
    n_g_max: usize,
    max_s_per_lane: usize,
    kmax: usize,
}

enum PagedRollback {
    Fast {
        prev_len: usize,
        prev_held: usize,
        prev_groups: usize,
        had_buf: bool,
        prev_open_pos: Option<[i64; 3]>,
        prev_recent_group_pos: Vec<(usize, [i64; 3])>,
    },
    Mark(IndexerMark),
}

fn rollback_paged_lanes(lanes: &mut [PagedBatchLane<'_>], saved: Vec<PagedRollback>) {
    for (lane, rb) in lanes.iter_mut().zip(saved) {
        match rb {
            PagedRollback::Fast {
                prev_len,
                prev_held,
                prev_groups,
                had_buf,
                prev_open_pos,
                prev_recent_group_pos,
            } => {
                lane.state.groups = prev_groups;
                if !had_buf {
                    lane.state.tail.rows = None;
                    lane.state.tail.ring_cap = 0;
                    lane.state.tail.held = 0;
                    lane.state.tail.len = 0;
                    lane.state.tail.open_pos = prev_open_pos;
                    lane.state.tail.recent_group_pos = prev_recent_group_pos;
                } else {
                    lane.state.tail.rollback_push_with_pos(
                        prev_len,
                        prev_held,
                        prev_open_pos,
                        prev_recent_group_pos,
                    );
                }
            }
            PagedRollback::Mark(mark) => {
                let _ = lane.state.restore(mark);
            }
        }
    }
}

/// The rows of one call at positions `start..start + n`: `x [n, dim]`
/// (`rms(h)·attn_norm`) and `qr [n, q_lora]`. Decode rows take the f32 head
/// weights one row per call, so a row's picks do not depend on the others.
#[derive(Clone, Copy)]
pub struct Call<'a> {
    pub x: &'a MxArray,
    pub qr: &'a MxArray,
    pub start: usize,
    pub kind: RowKind,
}

/// The indexer of one layer; the weights stay in `Resident`.
pub struct Indexer {
    g: IndexerGeometry,
    inv_freqs: MxArray,
    rope_sections: [usize; 3],
}

fn want(d: &Dense, axis: u32, n: usize, what: &str) -> Result<()> {
    let got = d.shape_at(axis)?;
    if got != n as i64 {
        return Err(bad(format!("{what} axis {axis} is {got}, need {n}")));
    }
    Ok(())
}

fn want_shape(a: &MxArray, shape: &[usize], what: &str) -> Result<()> {
    let got = a.shape()?.as_ref().to_vec();
    if !got.iter().map(|&x| x as usize).eq(shape.iter().copied()) {
        return Err(bad(format!("{what} is {got:?}, need {shape:?}")));
    }
    Ok(())
}

impl Indexer {
    /// Checks `w` against `g`.
    pub fn new(g: IndexerGeometry, w: &IndexerWeights) -> Result<Self> {
        if g.n_heads == 0
            || g.kpool < 2
            || g.n_top == 0
            || g.rope_dim == 0
            || !g.rope_dim.is_multiple_of(2)
            || g.rope_dim >= g.head_dim
        {
            return Err(bad(format!("degenerate geometry {g:?}")));
        }
        let d = g.head_dim;
        want(&w.attn_k, 0, d, "indexer.attn_k")?;
        want(&w.q_b, 0, g.n_heads * d, "indexer.attn_q_b")?;
        want(&w.proj, 0, g.n_heads, "indexer.proj")?;
        want(&w.proj, 1, w.attn_k.shape_at(1)? as usize, "indexer.proj")?;
        want_shape(&w.k_norm, &[d], "indexer.k_norm")?;
        want_shape(&w.compressor_value, &[d, d], "indexer_compressor_value")?;
        want_shape(&w.compressor_gate, &[d, d], "indexer_compressor_gate")?;
        want_shape(&w.compressor_ape, &[g.kpool, d], "indexer_compressor_ape")?;
        want_shape(&w.compressor_norm, &[d], "indexer_compressor_norm")?;
        let inv_freqs = rope_inv_freqs(&inv_freqs(g.rope_dim, g.rope_theta, None))?;
        let rope_sections = super::config::default_rope_sections(g.rope_dim);
        Ok(Self {
            g,
            inv_freqs,
            rope_sections,
        })
    }

    pub fn with_rope_sections(mut self, rope_sections: [usize; 3]) -> Self {
        self.rope_sections = rope_sections;
        self
    }

    pub fn geometry(&self) -> &IndexerGeometry {
        &self.g
    }

    /// RoPE on the last `rope_dim` dims of `x [r, .., d]` at `positions`.
    pub fn rope(&self, x: &MxArray, positions: &[u64]) -> Result<MxArray> {
        fast_partial_rope_tail(x, &self.inv_freqs, positions)
    }

    /// `rms(attn_k·x)·k_norm` `[n, d]` f32.
    pub fn tok_k(&self, w: &IndexerWeights, x: &MxArray) -> Result<MxArray> {
        self.tok_k_for(w, x, RowKind::Prefill)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn tok_k_for(
        &self,
        w: &IndexerWeights,
        x: &MxArray,
        kind: RowKind,
    ) -> Result<MxArray> {
        self.tok_k_for_inner(w, x, kind)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn tok_k_for(&self, w: &IndexerWeights, x: &MxArray, kind: RowKind) -> Result<MxArray> {
        self.tok_k_for_inner(w, x, kind)
    }

    fn tok_k_for_inner(&self, w: &IndexerWeights, x: &MxArray, kind: RowKind) -> Result<MxArray> {
        rms_norm(
            &qlinear_for(&x.astype(DType::Float32)?, &w.attn_k, kind)?,
            &w.k_norm,
            self.g.eps,
        )
    }

    /// Pooled keys `[k, d]` f32 of groups `first..first + k` from their
    /// members `grp [k, kpool, d]`.
    pub fn pool(&self, w: &IndexerWeights, grp: &MxArray, first: usize) -> Result<MxArray> {
        let k = grp.shape_at(0)? as usize;
        let grp = grp.astype(DType::Float32)?;
        if k > 0
            && self.g.head_dim == 128
            && self.g.kpool == 4
            && let Some(keys) = super::ops::try_kpool_compress(
                None,
                &grp.reshape(&[(k * 4) as i64, 128])?,
                &w.compressor_value,
                &w.compressor_gate,
                &w.compressor_ape,
                &w.compressor_norm,
                &self.inv_freqs,
                k,
                first,
                0,
                0,
                1,
                self.g.eps,
                DType::Float32,
            )?
        {
            return Ok(keys);
        }
        let v = linear(&grp, &w.compressor_value)?;
        let gt =
            linear(&grp, &w.compressor_gate)?.add(&w.compressor_ape.astype(DType::Float32)?)?;
        let m = gt.max(Some(&[1]), Some(true))?;
        let e = gt.sub(&m)?.exp()?;
        let p = e.div(&e.sum(Some(&[1]), Some(true))?)?;
        let pooled = v.mul(&p)?.sum(Some(&[1]), Some(false))?;
        let normed = rms_norm(&pooled, &w.compressor_norm, self.g.eps)?;
        let pos: Vec<u64> = (first..first + k)
            .map(|g| (g * self.g.kpool) as u64)
            .collect();
        self.rope(&normed, &pos)
    }

    /// Roped index queries `[r, H, d]` of `qr [r, q_lora]` at `positions`.
    pub fn queries(&self, w: &IndexerWeights, qr: &MxArray, positions: &[u64]) -> Result<MxArray> {
        self.queries_for(w, qr, positions, RowKind::Prefill)
    }

    pub(crate) fn queries_for(
        &self,
        w: &IndexerWeights,
        qr: &MxArray,
        positions: &[u64],
        kind: RowKind,
    ) -> Result<MxArray> {
        let r = qr.shape_at(0)?;
        let q = qlinear_for(&qr.astype(DType::Float32)?, &w.q_b, kind)?.reshape(&[
            r,
            self.g.n_heads as i64,
            self.g.head_dim as i64,
        ])?;
        self.rope(&q, positions)
    }

    /// Pooled keys `[k, d]` f32 of groups `first..first + k` from their
    /// members `grp [k, kpool, d]`, rotating with either 1D shifted positions
    /// or explicit per-group 3D M-RoPE positions.
    pub fn pool_with_pos(
        &self,
        w: &IndexerWeights,
        grp: &MxArray,
        first: usize,
        group_pos_3d: Option<(&[[i64; 3]], [usize; 3])>,
        rope_delta: i64,
    ) -> Result<MxArray> {
        if group_pos_3d.is_none() && rope_delta == 0 {
            return self.pool(w, grp, first);
        }
        let k = grp.shape_at(0)? as usize;
        let grp = grp.astype(DType::Float32)?;
        let v = linear(&grp, &w.compressor_value)?;
        let gt =
            linear(&grp, &w.compressor_gate)?.add(&w.compressor_ape.astype(DType::Float32)?)?;
        let m = gt.max(Some(&[1]), Some(true))?;
        let e = gt.sub(&m)?.exp()?;
        let p = e.div(&e.sum(Some(&[1]), Some(true))?)?;
        let pooled = v.mul(&p)?.sum(Some(&[1]), Some(false))?;
        let normed = rms_norm(&pooled, &w.compressor_norm, self.g.eps)?;
        match group_pos_3d {
            Some((pos3d, sections)) => {
                let pos_arr = rope_positions_3d_f32(pos3d)?;
                fast_partial_mrope_tail_with_pos(&normed, &self.inv_freqs, &pos_arr, sections)
            }
            None => {
                let pos: Vec<u64> = (first..first + k)
                    .map(|g| shifted_u64(g * self.g.kpool, rope_delta))
                    .collect::<Result<_>>()?;
                self.rope(&normed, &pos)
            }
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn queries_for_with_pos(
        &self,
        w: &IndexerWeights,
        qr: &MxArray,
        pos_arr: &MxArray,
        kind: RowKind,
    ) -> Result<MxArray> {
        self.queries_for_with_rope_pos(w, qr, RopePos::OneD(pos_arr), kind)
    }

    pub(crate) fn queries_for_with_rope_pos(
        &self,
        w: &IndexerWeights,
        qr: &MxArray,
        pos: RopePos<'_>,
        kind: RowKind,
    ) -> Result<MxArray> {
        let r = qr.shape_at(0)?;
        let q = qlinear_for(&qr.astype(DType::Float32)?, &w.q_b, kind)?.reshape(&[
            r,
            self.g.n_heads as i64,
            self.g.head_dim as i64,
        ])?;
        fast_partial_rope_tail_with_rope_pos(&q, &self.inv_freqs, pos)
    }

    /// Head weights `proj·x · (H·d)^-½` `[r, H]`; single-dispatch row-invariant
    /// for both f32 and quantized `proj` at decode widths (`M <= 32`).
    pub fn head_weights(&self, w: &IndexerWeights, x: &MxArray, kind: RowKind) -> Result<MxArray> {
        if let Some(hw) = super::ops::try_f32_head_weights(x, &w.proj, self.g.weight_scale)? {
            return Ok(hw);
        }
        let one = |r: &MxArray| {
            qlinear_for(&r.astype(DType::Float32)?, &w.proj, kind)?
                .mul_scalar(f64::from(self.g.weight_scale))
        };
        match kind {
            RowKind::Decode if !w.proj.is_qmm() || x.shape_at(0)? > 32 => per_row(x, one),
            _ => one(x),
        }
    }

    /// Pools the groups the call `x [n, dim]` at `start` closes and carries
    /// its open rows; `start` must equal `st.len()`. On error `st` holds
    /// what it held before.
    pub fn update(
        &self,
        w: &IndexerWeights,
        x: &MxArray,
        start: usize,
        st: &mut IndexerState,
    ) -> Result<()> {
        let n = x.shape_at(0)? as usize;
        let fast_rollback = (st.tail.len == 0 && n <= st.tail.target_ring_cap())
            || (st.tail.ring_cap > 0 && n <= st.tail.rollback_slack());
        if fast_rollback {
            let (prev_len, prev_held, prev_groups, had_buf) = (
                st.tail.len,
                st.tail.held,
                st.pooled.groups(),
                st.tail.rows.is_some(),
            );
            let out = self.update_in(
                w,
                x,
                start,
                &mut st.pooled,
                &mut st.tail,
                RowKind::Prefill,
                None,
            );
            if out.is_err() {
                st.pooled.cut(prev_groups)?;
                if !had_buf {
                    st.tail.rows = None;
                    st.tail.ring_cap = 0;
                    st.tail.held = 0;
                    st.tail.len = 0;
                } else {
                    st.tail.rollback_push(prev_len, prev_held);
                }
            }
            return out;
        }
        let mark = st.mark();
        let out = self.update_in(
            w,
            x,
            start,
            &mut st.pooled,
            &mut st.tail,
            RowKind::Prefill,
            None,
        );
        if out.is_err() {
            st.restore(mark)?;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn update_in<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        x: &MxArray,
        start: usize,
        pooled: &mut P,
        tail: &mut TokTail,
        kind: RowKind,
        pre_tok_k: Option<&MxArray>,
    ) -> Result<()> {
        self.update_in_with_pos(
            w,
            x,
            start,
            pooled,
            tail,
            kind,
            pre_tok_k,
            IndexerPos::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_in_with_pos<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        x: &MxArray,
        start: usize,
        pooled: &mut P,
        tail: &mut TokTail,
        kind: RowKind,
        pre_tok_k: Option<&MxArray>,
        pos: IndexerPos<'_>,
    ) -> Result<()> {
        let n = x.shape_at(0)? as usize;
        if n == 0 || start != tail.len || tail.kpool != self.g.kpool {
            return Err(bad(format!(
                "update of {n} rows at {start}, {} positions held",
                tail.len
            )));
        }
        if let IndexerPos::ThreeD { positions, .. } = pos
            && positions.len() != n
        {
            return Err(bad(format!(
                "3D indexer update got {} positions for {n} rows",
                positions.len()
            )));
        }
        let kp = self.g.kpool;
        let plan = self.g.plan(start, n);
        let open = tail.open(pooled.groups());
        if pooled.groups() != plan.groups.start || open != plan.open_in {
            return Err(bad(format!(
                "state holds {} groups and open {open:?}, the call needs {:?} and {:?}",
                pooled.groups(),
                plan.groups,
                plan.open_in
            )));
        }
        // If a group opened in unshifted plain 1D (`open_pos == None`) and a 3D
        // image chunk (or shifted 1D chunk) now enters that SAME group, freeze
        // the group's original unshifted first-member coordinate BEFORE applying
        // the new tokens so a later shifted 1D close never retroactively shifts it!
        if !plan.open_in.is_empty()
            && tail.open_pos.is_none()
            && !matches!(pos, IndexerPos::OneD { rope_delta: 0 })
        {
            let open_cell = plan.open_in.start as i64;
            tail.open_pos = Some([open_cell, open_cell, open_cell]);
        }
        let tok = match pre_tok_k {
            Some(t) => {
                let d = self.g.head_dim as i64;
                if t.ndim()? != 2 || t.shape_at(0)? as usize != n || t.shape_at(1)? != d {
                    return Err(bad(format!(
                        "precomputed tok_k shape {:?}, need [{n}, {d}]",
                        t.shape()?.as_ref()
                    )));
                }
                if t.dtype()? == DType::Float32 {
                    t.clone()
                } else {
                    t.astype(DType::Float32)?
                }
            }
            None => self.tok_k_for(w, x, kind)?,
        };
        let mut closed_non_plain: Vec<(usize, [i64; 3])> = Vec::new();
        if !plan.groups.is_empty() {
            let k = plan.groups.len();
            let open_len = plan.open_in.len();
            let plain_1d =
                matches!(pos, IndexerPos::OneD { rope_delta: 0 }) && tail.open_pos.is_none();
            let fused = if plain_1d && self.g.head_dim == 128 && kp == 4 {
                let (tail_buf, tail_start, tail_cap) = match tail.open_ring_args(open_len)? {
                    Some((buf, s, c)) => (Some(buf), s, c),
                    None => (None, 0, 1),
                };
                super::ops::try_kpool_compress(
                    tail_buf,
                    &tok,
                    &w.compressor_value,
                    &w.compressor_gate,
                    &w.compressor_ape,
                    &w.compressor_norm,
                    &self.inv_freqs,
                    k,
                    plan.groups.start,
                    open_len,
                    tail_start,
                    tail_cap,
                    self.g.eps,
                    pooled.storage_dtype(),
                )?
            } else {
                None
            };
            let keys = match fused {
                Some(keys) => keys,
                None => {
                    let d = self.g.head_dim as i64;
                    let all = match tail.last_rows(open_len)? {
                        Some(open) => MxArray::concatenate(&open, &tok, 0)?,
                        None => tok.clone(),
                    };
                    let grp = all
                        .slice(&[0, 0], &[(k * kp) as i64, d])?
                        .reshape(&[k as i64, kp as i64, d])?;
                    match pos {
                        IndexerPos::ThreeD {
                            positions,
                            sections,
                        } => {
                            let mut group_pos = Vec::with_capacity(k);
                            for g in plan.groups.clone() {
                                let cell = g * kp;
                                let p3 = if cell < start {
                                    tail.open_pos
                                        .unwrap_or([cell as i64, cell as i64, cell as i64])
                                } else {
                                    positions[cell - start]
                                };
                                group_pos.push(p3);
                                closed_non_plain.push((g, p3));
                            }
                            self.pool_with_pos(
                                w,
                                &grp,
                                plan.groups.start,
                                Some((&group_pos, sections)),
                                0,
                            )?
                        }
                        IndexerPos::OneD { rope_delta } => {
                            if let Some(open_p3) = tail.open_pos {
                                let mut group_pos = Vec::with_capacity(k);
                                for g in plan.groups.clone() {
                                    let cell = g * kp;
                                    let p3 = if cell < start {
                                        open_p3
                                    } else {
                                        let p = shifted_u64(cell, rope_delta)? as i64;
                                        [p, p, p]
                                    };
                                    group_pos.push(p3);
                                    closed_non_plain.push((g, p3));
                                }
                                self.pool_with_pos(
                                    w,
                                    &grp,
                                    plan.groups.start,
                                    Some((&group_pos, self.rope_sections)),
                                    0,
                                )?
                            } else {
                                if rope_delta != 0 {
                                    for g in plan.groups.clone() {
                                        let cell = g * kp;
                                        let p = shifted_u64(cell, rope_delta)? as i64;
                                        closed_non_plain.push((g, [p, p, p]));
                                    }
                                }
                                self.pool_with_pos(w, &grp, plan.groups.start, None, rope_delta)?
                            }
                        }
                    }
                }
            };
            pooled.store(&keys, plan.groups.start)?;
        }
        tail.push(&tok)?;
        for (g, p3) in closed_non_plain {
            tail.record_closed_group_pos(g, p3);
        }
        tail.prune_recent_group_pos();
        if plan.tail_out.is_empty() {
            tail.open_pos = None;
        } else if plan.tail_out.start >= start {
            tail.open_pos = match pos {
                IndexerPos::ThreeD { positions, .. } => {
                    Some(positions[plan.tail_out.start - start])
                }
                IndexerPos::OneD { rope_delta } => {
                    if rope_delta != 0 {
                        let p = shifted_u64(plan.tail_out.start, rope_delta)? as i64;
                        Some([p, p, p])
                    } else {
                        None
                    }
                }
            };
        }
        Ok(())
    }

    /// Index rows `[n, plan.kmax]` i32 (`-1` = no cell) of `call`, after
    /// `update` of the same call.
    pub fn cells(&self, w: &IndexerWeights, call: Call<'_>, st: &IndexerState) -> Result<MxArray> {
        self.cells_in(w, call, &st.pooled, &st.tail, None, None)
    }

    fn cells_in<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pooled: &P,
        tail: &TokTail,
        map_pages: Option<&MxArray>,
        pre: Option<&PrecomputedIndexer>,
    ) -> Result<MxArray> {
        self.cells_in_with_pos(w, call, pooled, tail, map_pages, pre, IndexerPos::default())
    }

    #[allow(clippy::too_many_arguments)]
    fn cells_in_with_pos<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pooled: &P,
        tail: &TokTail,
        map_pages: Option<&MxArray>,
        pre: Option<&PrecomputedIndexer>,
        pos: IndexerPos<'_>,
    ) -> Result<MxArray> {
        let start = call.start;
        let n = call.x.shape_at(0)? as usize;
        let plan = self.g.plan(start, n);
        if tail.len != start + n || pooled.groups() != plan.cols {
            return Err(bad(format!(
                "cells of [{start}, {}) with {} positions and {} groups",
                start + n,
                tail.len,
                pooled.groups()
            )));
        }
        let width = plan.kmax;
        let mut parts = Vec::new();
        if !plan.dense.is_empty() {
            let rows = plan.dense.len();
            let dense = MxArray::from_int32(
                &dense_rows(plan.dense.start, rows, width)?,
                &[rows as i64, width as i64],
            )?;
            let dense = match map_pages {
                Some(pages) => super::paged::slot_ids(pages, &dense)?,
                None => dense,
            };
            parts.push(dense);
        }
        if !plan.sparse.is_empty() {
            parts.push(self.sparse_cells_with_pos(w, call, &plan, pooled, map_pages, pre, pos)?);
        }
        match parts.len() {
            1 => Ok(parts.swap_remove(0)),
            _ => MxArray::concatenate_many(parts.iter().collect(), Some(0)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_q_hw_pos(
        &self,
        w: &IndexerWeights,
        x: &MxArray,
        qr: &MxArray,
        start: usize,
        sp: &Range<usize>,
        kind: RowKind,
        pre: Option<&PrecomputedIndexer>,
        pos: IndexerPos<'_>,
    ) -> Result<(MxArray, MxArray)> {
        let g = &self.g;
        let n_call = x.shape_at(0)?;
        let lo_r = (sp.start - start) as i64;
        let hi_r = (sp.end - start) as i64;
        let rows = |a: &MxArray| -> Result<MxArray> {
            if lo_r == 0 && hi_r == n_call {
                Ok(a.clone())
            } else {
                a.slice(&[lo_r, 0], &[hi_r, a.shape_at(1)?])
            }
        };
        let (h, d) = (g.n_heads as i64, g.head_dim as i64);
        let q = match pre.and_then(|p| p.iq.as_ref()) {
            Some(iq) => {
                if iq.ndim()? != 3
                    || iq.shape_at(0)? != n_call
                    || iq.shape_at(1)? != h
                    || iq.shape_at(2)? != d
                {
                    return Err(bad(format!(
                        "precomputed iq shape {:?}, need [{n_call}, {h}, {d}]",
                        iq.shape()?.as_ref()
                    )));
                }
                if lo_r == 0 && hi_r == n_call {
                    iq.clone()
                } else {
                    iq.slice(&[lo_r, 0, 0], &[hi_r, h, d])?
                }
            }
            None => match pos {
                IndexerPos::OneD { rope_delta } => {
                    let pos_1d: Vec<u64> = sp
                        .clone()
                        .map(|t| shifted_u64(t, rope_delta))
                        .collect::<Result<_>>()?;
                    self.queries_for(w, &rows(qr)?, &pos_1d, kind)?
                }
                IndexerPos::ThreeD {
                    positions,
                    sections,
                } => {
                    let sp_3d = positions
                        .get((sp.start - start)..(sp.end - start))
                        .ok_or_else(|| bad("3D indexer query positions out of bounds"))?;
                    let pos_arr = rope_positions_3d_f32(sp_3d)?;
                    self.queries_for_with_rope_pos(
                        w,
                        &rows(qr)?,
                        RopePos::ThreeD {
                            pos: &pos_arr,
                            sections,
                        },
                        kind,
                    )?
                }
            },
        };
        let hw = match pre.and_then(|p| p.hw.as_ref()) {
            Some(hw_pre) => {
                if hw_pre.ndim()? != 2 || hw_pre.shape_at(0)? != n_call || hw_pre.shape_at(1)? != h
                {
                    return Err(bad(format!(
                        "precomputed hw shape {:?}, need [{n_call}, {h}]",
                        hw_pre.shape()?.as_ref()
                    )));
                }
                if lo_r == 0 && hi_r == n_call {
                    hw_pre.clone()
                } else {
                    hw_pre.slice(&[lo_r, 0], &[hi_r, h])?
                }
            }
            None => self.head_weights(w, &rows(x)?, kind)?,
        };
        Ok((q, hw))
    }

    /// The picks of the scored rows over `pooled` (logical cells when
    /// `map_pages` is `None`, physical slots when `Some`).
    #[allow(clippy::too_many_arguments)]
    fn sparse_cells_with_pos<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        plan: &CallPlan,
        pooled: &P,
        map_pages: Option<&MxArray>,
        pre: Option<&PrecomputedIndexer>,
        pos: IndexerPos<'_>,
    ) -> Result<MxArray> {
        let g = &self.g;
        let sp = &plan.sparse;
        let (q, hw) =
            self.sparse_q_hw_pos(w, call.x, call.qr, call.start, sp, call.kind, pre, pos)?;
        let to_i32 = |v: usize| i32::try_from(v).map_err(|_| bad(format!("{v} exceeds i32")));
        let slots = g.tail_slots();
        let mut visible = Vec::with_capacity(sp.len());
        let mut tail_starts = Vec::with_capacity(sp.len());
        let mut tail_lens = Vec::with_capacity(sp.len());
        for t in sp.clone() {
            visible.push(to_i32(g.visible(t))?);
            let cells = g.tail_cells(t);
            let k = cells.len();
            if k > slots {
                return Err(bad(format!("tail of {t} has {k} cells, {slots} slots")));
            }
            tail_starts.push(to_i32(cells.start)?);
            tail_lens.push(to_i32(k)?);
        }

        let score_keys = pooled.score_keys()?;
        let can_fused_score =
            score_keys.is_some() && g.head_dim == 128 && (1..=16).contains(&g.n_heads);
        let mut flat_keys_f32: Option<MxArray> = None;

        let (h, d) = (g.n_heads as i64, g.head_dim as i64);
        let per = if can_fused_score {
            (INDEX_CHUNK_BYTES / (4 * plan.cols.max(1))).max(1)
        } else {
            score_rows(g.n_heads, plan.cols, INDEX_CHUNK_BYTES)
        };
        let total = sp.len();
        let mut outs = Vec::new();
        let mut lo = 0;
        while lo < total {
            let hi = (lo + per).min(total);
            let c = (hi - lo) as i64;
            let (qc, wc) = if lo == 0 && hi == total {
                (q.clone(), hw.clone())
            } else {
                (
                    q.slice(&[lo as i64, 0, 0], &[hi as i64, h, d])?,
                    hw.slice(&[lo as i64, 0], &[hi as i64, h])?,
                )
            };
            let vis_arr = MxArray::from_int32(&visible[lo..hi], &[c])?;
            let sc = match score_keys.as_ref() {
                Some(ScoreKeys::Flat { pool }) => super::ops::try_indexer_score_causal(
                    &qc,
                    &wc,
                    pool,
                    None,
                    Some(&vis_arr),
                    plan.cols,
                    0,
                )?,
                Some(ScoreKeys::Paged { pool, pages }) => super::ops::try_indexer_score_causal(
                    &qc,
                    &wc,
                    pool,
                    Some(pages),
                    Some(&vis_arr),
                    plan.cols,
                    0,
                )?,
                None => None,
            };
            let sc = match sc {
                Some(sc) => sc,
                None => {
                    let keys = match flat_keys_f32.as_ref() {
                        Some(k) => k,
                        None => {
                            flat_keys_f32.insert(pooled.read(plan.cols)?.astype(DType::Float32)?)
                        }
                    };
                    scores(&qc, &wc, keys)?
                }
            };
            let ts_arr = MxArray::from_int32(&tail_starts[lo..hi], &[c])?;
            let tl_arr = MxArray::from_int32(&tail_lens[lo..hi], &[c])?;
            let idx = match super::ops::try_indexer_topk_cells(
                &sc,
                &vis_arr,
                &ts_arr,
                &tl_arr,
                map_pages,
                g.n_top,
                g.kpool,
                plan.kmax,
                super::paged::BLOCK as usize,
            )? {
                Some(idx) => idx,
                None => {
                    let ids = pick_groups(&sc, &visible[lo..hi], g.n_top)?;
                    let mut tails = Vec::with_capacity((hi - lo) * slots);
                    for idx_r in lo..hi {
                        let s0 = tail_starts[idx_r];
                        let tl = tail_lens[idx_r] as usize;
                        for off in 0..tl {
                            tails.push(s0 + off as i32);
                        }
                        tails.extend(std::iter::repeat_n(-1, slots - tl));
                    }
                    let tail = MxArray::from_int32(&tails, &[c, slots as i64])?;
                    let logical = MxArray::concatenate(&group_cells(&ids, g.kpool)?, &tail, 1)?;
                    match map_pages {
                        Some(pages) => super::paged::slot_ids(pages, &logical)?,
                        None => logical,
                    }
                }
            };
            if per < total {
                super::stats::eval(&[&idx], "hy_v4_flash indexer pick")?;
            }
            outs.push(idx);
            lo = hi;
        }
        match outs.len() {
            1 => Ok(outs.swap_remove(0)),
            _ => MxArray::concatenate_many(outs.iter().collect(), Some(0)),
        }
    }

    /// `update` then `cells`; on error `st` holds what it held before.
    pub fn select(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        st: &mut IndexerState,
    ) -> Result<MxArray> {
        self.select_with_pre(w, call, None, st)
    }

    /// `select` reusing optional wave-hoisted indexer projections.
    pub fn select_with_pre(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pre: Option<&PrecomputedIndexer>,
        st: &mut IndexerState,
    ) -> Result<MxArray> {
        self.select_with_pre_pos(w, call, pre, st, IndexerPos::default())
    }

    /// `select_with_pre` with explicit 1D shifted or 3D M-RoPE positions.
    pub fn select_with_pre_pos(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pre: Option<&PrecomputedIndexer>,
        st: &mut IndexerState,
        pos: IndexerPos<'_>,
    ) -> Result<MxArray> {
        self.select_in_with_pos(w, call, &mut st.pooled, &mut st.tail, None, pre, pos)
    }

    /// Single-row read-only selection without mutating `st` when `select_tail`
    /// guarantees the new row never scores its own group (`visible(t) == t / kpool`).
    /// Falls back to [`Self::select`] for multi-row calls or `!select_tail`.
    pub fn select_readonly(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        st: &mut IndexerState,
    ) -> Result<MxArray> {
        let n = call.x.shape_at(0)? as usize;
        if n != 1 || !self.g.select_tail {
            return self.select(w, call, st);
        }
        let start = call.start;
        let groups_before = start / self.g.kpool;
        if st.tail.len != start || st.pooled.groups() != groups_before {
            return Err(bad(format!(
                "select_readonly at {start} with {} positions and {} groups",
                st.tail.len,
                st.pooled.groups()
            )));
        }
        let mut plan = self.g.plan(start, 1);
        plan.cols = groups_before;
        if !plan.dense.is_empty() {
            return MxArray::from_int32(
                &dense_rows(plan.dense.start, 1, plan.kmax)?,
                &[1, plan.kmax as i64],
            );
        }
        self.sparse_cells_with_pos(
            w,
            call,
            &plan,
            &st.pooled,
            None,
            None,
            IndexerPos::default(),
        )
    }

    /// `select` for a paged sequence: the pooled keys go to and come from
    /// the index plane of the adapter's active request. Returns logical cell ids.
    pub fn select_paged(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        st: &mut PagedIndexerState,
        adapter: &mut PagedKVCacheAdapter,
    ) -> Result<MxArray> {
        let pages = adapter
            .block_table()
            .filter(|t| !t.block_ids().is_empty())
            .map(|t| super::paged::page_ids(&t.block_ids()))
            .transpose()?;
        let mut keys = PlaneKeys {
            adapter,
            layer: st.layer,
            groups: &mut st.groups,
            pages,
        };
        self.select_in(w, call, &mut keys, &mut st.tail, None, None)
    }

    /// `select` for a paged sequence returning physical slot ids directly
    /// (`pages[c / 32] * 32 + c % 32`, `-1` kept) via `slots`.
    pub fn select_paged_slots(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        st: &mut PagedIndexerState,
        adapter: &mut PagedKVCacheAdapter,
        slots: &super::paged::SlotMap,
    ) -> Result<MxArray> {
        self.select_paged_slots_with_pre(w, call, None, st, adapter, slots)
    }

    /// `select_paged_slots` reusing optional wave-hoisted indexer projections.
    pub fn select_paged_slots_with_pre(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pre: Option<&PrecomputedIndexer>,
        st: &mut PagedIndexerState,
        adapter: &mut PagedKVCacheAdapter,
        slots: &super::paged::SlotMap,
    ) -> Result<MxArray> {
        self.select_paged_slots_with_pre_pos(
            w,
            call,
            pre,
            st,
            adapter,
            slots,
            IndexerPos::default(),
        )
    }

    /// `select_paged_slots_with_pre` with explicit 1D shifted or 3D M-RoPE positions.
    #[allow(clippy::too_many_arguments)]
    pub fn select_paged_slots_with_pre_pos(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pre: Option<&PrecomputedIndexer>,
        st: &mut PagedIndexerState,
        adapter: &mut PagedKVCacheAdapter,
        slots: &super::paged::SlotMap,
        pos: IndexerPos<'_>,
    ) -> Result<MxArray> {
        let pages = slots.pages(adapter)?.clone();
        let mut keys = PlaneKeys {
            adapter,
            layer: st.layer,
            groups: &mut st.groups,
            pages: Some(pages.clone()),
        };
        self.select_in_with_pos(w, call, &mut keys, &mut st.tail, Some(&pages), pre, pos)
    }

    /// Builds wave-hoisted GPU metadata for [`Self::select_paged_slots_batch_with_meta`]
    /// once per wave so all indexed layers share the same 6 GPU index/page arrays
    /// without per-layer `block_ids()` scans or `from_int32` uploads.
    /// Returns `Ok(None)` when the wave is not eligible for the batched kernel
    /// (`< 2` sparse lanes, `S_tot > 32`, `max_s_per_lane > 16`, unsupported
    /// head geometry, or incomplete/missing block tables).
    pub fn build_paged_batch_meta(
        &self,
        lane_specs: &[(SeqId, usize, usize)],
        adapter: &PagedKVCacheAdapter,
    ) -> Result<Option<WaveIndexerBatchMeta>> {
        let g = &self.g;
        if lane_specs.len() < 2
            || g.head_dim != 128
            || !(1..=16).contains(&g.n_heads)
            || lane_specs.iter().any(|&(_, _, n)| n == 0)
        {
            return Ok(None);
        }
        let index_rows = adapter.layer_kv_pool().layout().index_rows as usize;
        if index_rows == 0 {
            return Ok(None);
        }
        let plans: Vec<CallPlan> = lane_specs
            .iter()
            .map(|&(_, start, n)| g.plan(start, n))
            .collect();
        let sparse_indices: Vec<usize> = plans
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (!p.sparse.is_empty()).then_some(i))
            .collect();
        let total_sparse_rows: usize = sparse_indices.iter().map(|&i| plans[i].sparse.len()).sum();
        let max_s_per_lane: usize = sparse_indices
            .iter()
            .map(|&i| plans[i].sparse.len())
            .max()
            .unwrap_or(0);
        if sparse_indices.len() < 2
            || !(1..=32).contains(&total_sparse_rows)
            || !(1..=16).contains(&max_s_per_lane)
        {
            return Ok(None);
        }

        let mut lane_tables = Vec::with_capacity(lane_specs.len());
        for &(seq, _, _) in lane_specs {
            let Some(table) = adapter.block_table_for(seq) else {
                return Ok(None);
            };
            lane_tables.push((table.metadata_identity(), table.physical_revision()));
        }

        let block_size = super::paged::BLOCK as usize;
        let n_sparse = sparse_indices.len();
        let mut sparse_bids: Vec<Vec<i32>> = Vec::with_capacity(n_sparse);
        let mut sparse_page_counts: Vec<usize> = Vec::with_capacity(n_sparse);
        for &lane_idx in &sparse_indices {
            let seq = lane_specs[lane_idx].0;
            let Some(table) = adapter.block_table_for(seq) else {
                return Ok(None);
            };
            let bids = table
                .block_ids()
                .into_iter()
                .map(|b| i32::try_from(b).map_err(|_| bad(format!("page {b} exceeds i32"))))
                .collect::<Result<Vec<i32>>>()?;
            let plan = &plans[lane_idx];
            if bids.len().saturating_mul(index_rows) < plan.cols
                || (plan.sparse.end - 1) / block_size >= bids.len()
            {
                return Ok(None);
            }
            sparse_page_counts.push(bids.len());
            sparse_bids.push(bids);
        }

        let max_pages = sparse_page_counts.iter().copied().max().unwrap_or(0);
        let n_g_max = sparse_indices
            .iter()
            .map(|&i| plans[i].cols)
            .max()
            .unwrap_or(0);
        if max_pages == 0 || n_g_max == 0 {
            return Ok(None);
        }

        let to_i32 = |v: usize| i32::try_from(v).map_err(|_| bad(format!("{v} exceeds i32")));
        let slots_tail = g.tail_slots();
        let kmax = g.kmax();

        let mut lane_meta = Vec::with_capacity(n_sparse * 4);
        let mut page_table = Vec::with_capacity(n_sparse * max_pages);
        let mut visible_all = Vec::with_capacity(total_sparse_rows);
        let mut tail_starts_all = Vec::with_capacity(total_sparse_rows);
        let mut tail_lens_all = Vec::with_capacity(total_sparse_rows);
        let mut row_lane = Vec::with_capacity(total_sparse_rows);
        let mut sparse_starts = Vec::with_capacity(n_sparse);
        let mut sparse_counts = Vec::with_capacity(n_sparse);

        for (li, (&lane_idx, bids)) in sparse_indices.iter().zip(&sparse_bids).enumerate() {
            let plan = &plans[lane_idx];
            let sp = &plan.sparse;
            let s_start = visible_all.len();
            let s_count = sp.len();
            lane_meta.extend_from_slice(&[
                to_i32(s_start)?,
                to_i32(s_count)?,
                to_i32(plan.cols)?,
                0,
            ]);
            page_table.extend_from_slice(bids);
            page_table.extend(std::iter::repeat_n(0i32, max_pages - bids.len()));
            for t in sp.clone() {
                visible_all.push(to_i32(g.visible(t))?);
                let cells = g.tail_cells(t);
                let k = cells.len();
                if k > slots_tail {
                    return Err(bad(format!(
                        "tail of {t} has {k} cells, {slots_tail} slots"
                    )));
                }
                tail_starts_all.push(to_i32(cells.start)?);
                tail_lens_all.push(to_i32(k)?);
                row_lane.push(to_i32(li)?);
            }
            sparse_starts.push(s_start);
            sparse_counts.push(s_count);
        }

        let s_tot_i64 = total_sparse_rows as i64;
        let pt_arr = MxArray::from_int32(&page_table, &[n_sparse as i64, max_pages as i64])?;
        let meta_arr = MxArray::from_int32(&lane_meta, &[n_sparse as i64, 4])?;
        let vis_arr = MxArray::from_int32(&visible_all, &[s_tot_i64])?;
        let ts_arr = MxArray::from_int32(&tail_starts_all, &[s_tot_i64])?;
        let tl_arr = MxArray::from_int32(&tail_lens_all, &[s_tot_i64])?;
        let rl_arr = MxArray::from_int32(&row_lane, &[s_tot_i64])?;

        Ok(Some(WaveIndexerBatchMeta {
            geometry: (g.kpool, g.n_top, g.select_tail, g.head_dim, g.n_heads),
            lane_specs: lane_specs.to_vec(),
            lane_tables,
            plans,
            sparse_indices,
            sparse_page_counts,
            sparse_starts,
            sparse_counts,
            pt_arr,
            meta_arr,
            vis_arr,
            ts_arr,
            tl_arr,
            rl_arr,
            n_g_max,
            max_s_per_lane,
            kmax,
        }))
    }

    fn meta_matches(&self, m: &WaveIndexerBatchMeta, lanes: &[PagedBatchLane<'_>]) -> Result<bool> {
        let g = &self.g;
        if m.geometry != (g.kpool, g.n_top, g.select_tail, g.head_dim, g.n_heads)
            || m.lane_specs.len() != lanes.len()
            || m.lane_tables.len() != lanes.len()
        {
            return Ok(false);
        }
        for (i, lane) in lanes.iter().enumerate() {
            let n = usize::try_from(lane.x.shape_at(0)?)
                .map_err(|_| bad("negative batch row count"))?;
            if m.lane_specs[i] != (lane.seq, lane.start, n)
                || m.lane_tables[i] != lane.slots.table_key()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Multi-lane batched `select_paged_slots`: updates every lane's pooled
    /// keys and `tok_k` tail, then runs a single batched Metal score + top-k
    /// pass across all sparse lanes (`>= 2` sparse lanes, `S_tot <= 32`) with
    /// 100% bitwise identical slot IDs to per-lane `select_paged_slots`.
    /// On error, every lane's indexer state is rolled back cleanly.
    pub fn select_paged_slots_batch(
        &self,
        w: &IndexerWeights,
        lanes: &mut [PagedBatchLane<'_>],
        adapter: &mut PagedKVCacheAdapter,
        kind: RowKind,
    ) -> Result<Vec<MxArray>> {
        self.select_paged_slots_batch_with_meta(w, lanes, adapter, kind, None)
    }

    /// [`Self::select_paged_slots_batch`] reusing wave-hoisted
    /// [`WaveIndexerBatchMeta`] when provided and matching this wave's
    /// geometry and lane block tables.
    pub fn select_paged_slots_batch_with_meta(
        &self,
        w: &IndexerWeights,
        lanes: &mut [PagedBatchLane<'_>],
        adapter: &mut PagedKVCacheAdapter,
        kind: RowKind,
        meta: Option<&WaveIndexerBatchMeta>,
    ) -> Result<Vec<MxArray>> {
        self.select_paged_slots_batch_with_meta_deltas(w, lanes, adapter, kind, meta, None)
    }

    /// [`Self::select_paged_slots_batch_with_meta`] with per-lane 1D `rope_delta`s
    /// (for mixed text + post-image decode waves).
    pub fn select_paged_slots_batch_with_meta_deltas(
        &self,
        w: &IndexerWeights,
        lanes: &mut [PagedBatchLane<'_>],
        adapter: &mut PagedKVCacheAdapter,
        kind: RowKind,
        meta: Option<&WaveIndexerBatchMeta>,
        rope_deltas: Option<&[i64]>,
    ) -> Result<Vec<MxArray>> {
        if lanes.is_empty() {
            return Ok(Vec::new());
        }
        let mut saved: Vec<PagedRollback> = Vec::with_capacity(lanes.len());
        let res = self.select_paged_slots_batch_inner(
            w,
            lanes,
            adapter,
            kind,
            meta,
            rope_deltas,
            &mut saved,
        );
        if res.is_err() {
            rollback_paged_lanes(lanes, saved);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn select_paged_slots_batch_inner(
        &self,
        w: &IndexerWeights,
        lanes: &mut [PagedBatchLane<'_>],
        adapter: &mut PagedKVCacheAdapter,
        kind: RowKind,
        meta: Option<&WaveIndexerBatchMeta>,
        rope_deltas: Option<&[i64]>,
        saved: &mut Vec<PagedRollback>,
    ) -> Result<Vec<MxArray>> {
        let delta_of = |i: usize| rope_deltas.and_then(|d| d.get(i).copied()).unwrap_or(0);
        let reusable_meta = match meta {
            Some(m) if self.meta_matches(m, lanes)? => Some(m),
            _ => None,
        };
        let mut owned_plans = if reusable_meta.is_some() {
            Vec::new()
        } else {
            Vec::with_capacity(lanes.len())
        };

        // Step A: update every lane's pooled keys and tail, recording rollback state first.
        // `update_in` never reads `PlaneKeys.pages`, so verify `SlotMap` on CPU without
        // triggering an eager GPU page upload.
        for (i, lane) in lanes.iter_mut().enumerate() {
            let n = usize::try_from(lane.x.shape_at(0)?)
                .map_err(|_| bad("negative batch row count"))?;
            adapter.activate_request(lane.seq).map_err(bad)?;
            lane.slots.verify(adapter)?;
            let fast_rollback = (lane.state.tail.len == 0
                && n <= lane.state.tail.target_ring_cap())
                || (lane.state.tail.ring_cap > 0 && n <= lane.state.tail.rollback_slack());
            if fast_rollback {
                saved.push(PagedRollback::Fast {
                    prev_len: lane.state.tail.len,
                    prev_held: lane.state.tail.held,
                    prev_groups: lane.state.groups,
                    had_buf: lane.state.tail.rows.is_some(),
                    prev_open_pos: lane.state.tail.open_pos,
                    prev_recent_group_pos: lane.state.tail.recent_group_pos.clone(),
                });
            } else {
                saved.push(PagedRollback::Mark(lane.state.mark()));
            }
            let mut keys = PlaneKeys {
                adapter,
                layer: lane.state.layer,
                groups: &mut lane.state.groups,
                pages: None,
            };
            let pre_tok_k = lane.pre.map(|p| &p.tok_k);
            self.update_in_with_pos(
                w,
                lane.x,
                lane.start,
                &mut keys,
                &mut lane.state.tail,
                kind,
                pre_tok_k,
                IndexerPos::OneD {
                    rope_delta: delta_of(i),
                },
            )?;
            let expected_cols = if let Some(m) = reusable_meta {
                m.plans[i].cols
            } else {
                let plan = self.g.plan(lane.start, n);
                let cols = plan.cols;
                owned_plans.push(plan);
                cols
            };
            if lane.state.tail.len != lane.start + n || lane.state.groups != expected_cols {
                return Err(bad(format!(
                    "cells of [{}, {}) with {} positions and {} groups",
                    lane.start,
                    lane.start + n,
                    lane.state.tail.len,
                    lane.state.groups
                )));
            }
        }

        // Step B: try single batched Metal score + top-k across all sparse lanes.
        if let Some(m) = reusable_meta {
            let same_layer = m
                .sparse_indices
                .first()
                .map(|&first| {
                    let layer0 = lanes[first].state.layer;
                    m.sparse_indices
                        .iter()
                        .all(|&i| lanes[i].state.layer == layer0)
                })
                .unwrap_or(false);
            if same_layer
                && let Some(outs) = self.try_batched_paged_cells(
                    w,
                    lanes,
                    adapter,
                    kind,
                    &m.plans,
                    &m.sparse_indices,
                    0,
                    m.max_s_per_lane,
                    Some(m),
                    rope_deltas,
                )?
            {
                return Ok(outs);
            }
        } else {
            let sparse_lanes: Vec<usize> = owned_plans
                .iter()
                .enumerate()
                .filter_map(|(i, p)| (!p.sparse.is_empty()).then_some(i))
                .collect();
            let total_sparse_rows: usize = sparse_lanes
                .iter()
                .map(|&i| owned_plans[i].sparse.len())
                .sum();
            let max_s_per_lane: usize = sparse_lanes
                .iter()
                .map(|&i| owned_plans[i].sparse.len())
                .max()
                .unwrap_or(0);
            let same_layer = sparse_lanes
                .first()
                .map(|&first| {
                    let layer0 = lanes[first].state.layer;
                    sparse_lanes.iter().all(|&i| lanes[i].state.layer == layer0)
                })
                .unwrap_or(false);

            if sparse_lanes.len() >= 2
                && same_layer
                && self.g.head_dim == 128
                && (1..=16).contains(&self.g.n_heads)
                && (1..=32).contains(&total_sparse_rows)
                && (1..=16).contains(&max_s_per_lane)
                && let Some(outs) = self.try_batched_paged_cells(
                    w,
                    lanes,
                    adapter,
                    kind,
                    &owned_plans,
                    &sparse_lanes,
                    total_sparse_rows,
                    max_s_per_lane,
                    None,
                    rope_deltas,
                )?
            {
                return Ok(outs);
            }
        }

        // Per-lane fallback (dense-only waves, < 2 sparse lanes, > 32 rows, or non-Metal).
        let mut outs = Vec::with_capacity(lanes.len());
        for (i, lane) in lanes.iter_mut().enumerate() {
            adapter.activate_request(lane.seq).map_err(bad)?;
            let pages = lane.slots.pages(adapter)?.clone();
            let keys = PlaneKeys {
                adapter,
                layer: lane.state.layer,
                groups: &mut lane.state.groups,
                pages: Some(pages.clone()),
            };
            let call = Call {
                x: lane.x,
                qr: lane.qr,
                start: lane.start,
                kind,
            };
            outs.push(self.cells_in_with_pos(
                w,
                call,
                &keys,
                &lane.state.tail,
                Some(&pages),
                lane.pre,
                IndexerPos::OneD {
                    rope_delta: delta_of(i),
                },
            )?);
        }
        Ok(outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_batched_paged_cells(
        &self,
        w: &IndexerWeights,
        lanes: &[PagedBatchLane<'_>],
        adapter: &PagedKVCacheAdapter,
        kind: RowKind,
        plans: &[CallPlan],
        sparse_lanes: &[usize],
        total_sparse_rows: usize,
        max_s_per_lane: usize,
        cached_meta: Option<&WaveIndexerBatchMeta>,
        rope_deltas: Option<&[i64]>,
    ) -> Result<Option<Vec<MxArray>>> {
        let delta_of = |i: usize| rope_deltas.and_then(|d| d.get(i).copied()).unwrap_or(0);
        let g = &self.g;
        let layer = lanes[sparse_lanes[0]].state.layer;
        let k_pool = adapter.index_pool_array(layer).map_err(bad)?;
        if k_pool.ndim()? != 3 || k_pool.dtype()? != DType::Float16 {
            return Ok(None);
        }
        let index_rows = k_pool.shape_at(1)? as usize;
        if index_rows == 0 {
            return Ok(None);
        }

        let block_size = super::paged::BLOCK as usize;
        let n_sparse = sparse_lanes.len();
        let mut qs = Vec::with_capacity(n_sparse);
        let mut ws = Vec::with_capacity(n_sparse);

        let (kmax, slots_all, mut owned_starts, mut owned_counts);
        let (sparse_starts, sparse_counts): (&[usize], &[usize]);

        if let Some(m) = cached_meta {
            for (&lane_idx, &page_count) in m.sparse_indices.iter().zip(&m.sparse_page_counts) {
                let lane = &lanes[lane_idx];
                let plan = &m.plans[lane_idx];
                let sp = &plan.sparse;
                if page_count.saturating_mul(index_rows) < plan.cols
                    || (sp.end - 1) / block_size >= page_count
                {
                    return Err(bad(format!(
                        "lane {lane_idx} has {page_count} pages, need groups {} / end {}",
                        plan.cols, sp.end
                    )));
                }
                let (q_l, hw_l) = self.sparse_q_hw_pos(
                    w,
                    lane.x,
                    lane.qr,
                    lane.start,
                    sp,
                    kind,
                    lane.pre,
                    IndexerPos::OneD {
                        rope_delta: delta_of(lane_idx),
                    },
                )?;
                qs.push(q_l);
                ws.push(hw_l);
            }
            let q_all = MxArray::concatenate_many(qs.iter().collect(), Some(0))?;
            let w_all = MxArray::concatenate_many(ws.iter().collect(), Some(0))?;
            let Some(sc_all) = super::ops::try_indexer_score_decode_batched(
                &q_all,
                &w_all,
                &k_pool,
                Some(&m.pt_arr),
                &m.meta_arr,
                m.n_g_max,
                m.max_s_per_lane,
            )?
            else {
                return Ok(None);
            };
            let Some(s_all) = super::ops::try_indexer_topk_cells_batched(
                &sc_all,
                &m.vis_arr,
                &m.ts_arr,
                &m.tl_arr,
                Some(&m.pt_arr),
                &m.rl_arr,
                g.n_top,
                g.kpool,
                m.kmax,
                block_size,
            )?
            else {
                return Ok(None);
            };
            kmax = m.kmax;
            slots_all = s_all;
            sparse_starts = &m.sparse_starts;
            sparse_counts = &m.sparse_counts;
        } else {
            let mut sparse_bids = Vec::with_capacity(n_sparse);
            for &lane_idx in sparse_lanes {
                let bids = adapter
                    .block_table_for(lanes[lane_idx].seq)
                    .ok_or_else(|| bad("paged batch lane has no active block table"))?
                    .block_ids()
                    .into_iter()
                    .map(|b| i32::try_from(b).map_err(|_| bad(format!("page {b} exceeds i32"))))
                    .collect::<Result<Vec<i32>>>()?;
                sparse_bids.push(bids);
            }
            let max_pages = sparse_bids.iter().map(Vec::len).max().unwrap_or(0);
            let n_g_max = sparse_lanes
                .iter()
                .map(|&i| plans[i].cols)
                .max()
                .unwrap_or(0);
            if max_pages == 0 || n_g_max == 0 {
                return Ok(None);
            }

            let to_i32 = |v: usize| i32::try_from(v).map_err(|_| bad(format!("{v} exceeds i32")));
            let slots_tail = g.tail_slots();
            kmax = g.kmax();

            let mut lane_meta = Vec::with_capacity(n_sparse * 4);
            let mut page_table = Vec::with_capacity(n_sparse * max_pages);
            let mut visible_all = Vec::with_capacity(total_sparse_rows);
            let mut tail_starts_all = Vec::with_capacity(total_sparse_rows);
            let mut tail_lens_all = Vec::with_capacity(total_sparse_rows);
            let mut row_lane = Vec::with_capacity(total_sparse_rows);
            owned_starts = Vec::with_capacity(n_sparse);
            owned_counts = Vec::with_capacity(n_sparse);

            for (li, (&lane_idx, bids)) in sparse_lanes.iter().zip(&sparse_bids).enumerate() {
                let lane = &lanes[lane_idx];
                let plan = &plans[lane_idx];
                let sp = &plan.sparse;
                if bids.len().saturating_mul(index_rows) < plan.cols
                    || (sp.end - 1) / block_size >= bids.len()
                {
                    return Err(bad(format!(
                        "lane {lane_idx} has {} pages, need groups {} / end {}",
                        bids.len(),
                        plan.cols,
                        sp.end
                    )));
                }
                let s_start = visible_all.len();
                let s_count = sp.len();
                let (q_l, hw_l) = self.sparse_q_hw_pos(
                    w,
                    lane.x,
                    lane.qr,
                    lane.start,
                    sp,
                    kind,
                    lane.pre,
                    IndexerPos::OneD {
                        rope_delta: delta_of(lane_idx),
                    },
                )?;
                qs.push(q_l);
                ws.push(hw_l);
                lane_meta.extend_from_slice(&[
                    to_i32(s_start)?,
                    to_i32(s_count)?,
                    to_i32(plan.cols)?,
                    0,
                ]);
                page_table.extend_from_slice(bids);
                page_table.extend(std::iter::repeat_n(0i32, max_pages - bids.len()));
                for t in sp.clone() {
                    visible_all.push(to_i32(g.visible(t))?);
                    let cells = g.tail_cells(t);
                    let k = cells.len();
                    if k > slots_tail {
                        return Err(bad(format!(
                            "tail of {t} has {k} cells, {slots_tail} slots"
                        )));
                    }
                    tail_starts_all.push(to_i32(cells.start)?);
                    tail_lens_all.push(to_i32(k)?);
                    row_lane.push(to_i32(li)?);
                }
                owned_starts.push(s_start);
                owned_counts.push(s_count);
            }

            let q_all = MxArray::concatenate_many(qs.iter().collect(), Some(0))?;
            let w_all = MxArray::concatenate_many(ws.iter().collect(), Some(0))?;
            let pt_arr = MxArray::from_int32(&page_table, &[n_sparse as i64, max_pages as i64])?;
            let meta_arr = MxArray::from_int32(&lane_meta, &[n_sparse as i64, 4])?;
            let Some(sc_all) = super::ops::try_indexer_score_decode_batched(
                &q_all,
                &w_all,
                &k_pool,
                Some(&pt_arr),
                &meta_arr,
                n_g_max,
                max_s_per_lane,
            )?
            else {
                return Ok(None);
            };

            let s_tot_i64 = total_sparse_rows as i64;
            let vis_arr = MxArray::from_int32(&visible_all, &[s_tot_i64])?;
            let ts_arr = MxArray::from_int32(&tail_starts_all, &[s_tot_i64])?;
            let tl_arr = MxArray::from_int32(&tail_lens_all, &[s_tot_i64])?;
            let rl_arr = MxArray::from_int32(&row_lane, &[s_tot_i64])?;
            let Some(s_all) = super::ops::try_indexer_topk_cells_batched(
                &sc_all,
                &vis_arr,
                &ts_arr,
                &tl_arr,
                Some(&pt_arr),
                &rl_arr,
                g.n_top,
                g.kpool,
                kmax,
                block_size,
            )?
            else {
                return Ok(None);
            };
            slots_all = s_all;
            sparse_starts = &owned_starts;
            sparse_counts = &owned_counts;
        }

        let mut outs = Vec::with_capacity(lanes.len());
        let mut sp_pos = 0usize;
        for (i, plan) in plans.iter().enumerate() {
            if sp_pos < n_sparse && sparse_lanes[sp_pos] == i {
                let s_start = sparse_starts[sp_pos];
                let s_count = sparse_counts[sp_pos];
                sp_pos += 1;
                let sp_slots = slots_all.slice(
                    &[s_start as i64, 0],
                    &[(s_start + s_count) as i64, kmax as i64],
                )?;
                if !plan.dense.is_empty() {
                    let rows = plan.dense.len();
                    let dense = MxArray::from_int32(
                        &dense_rows(plan.dense.start, rows, plan.kmax)?,
                        &[rows as i64, plan.kmax as i64],
                    )?;
                    let pages = lanes[i].slots.pages_for(adapter, lanes[i].seq)?;
                    let dense_slots = super::paged::slot_ids(pages, &dense)?;
                    outs.push(MxArray::concatenate(&dense_slots, &sp_slots, 0)?);
                } else {
                    outs.push(sp_slots);
                }
            } else {
                let rows = plan.dense.len();
                let dense = MxArray::from_int32(
                    &dense_rows(plan.dense.start, rows, plan.kmax)?,
                    &[rows as i64, plan.kmax as i64],
                )?;
                let pages = lanes[i].slots.pages_for(adapter, lanes[i].seq)?;
                outs.push(super::paged::slot_ids(pages, &dense)?);
            }
        }
        Ok(Some(outs))
    }

    fn select_in<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pooled: &mut P,
        tail: &mut TokTail,
        map_pages: Option<&MxArray>,
        pre: Option<&PrecomputedIndexer>,
    ) -> Result<MxArray> {
        self.select_in_with_pos(w, call, pooled, tail, map_pages, pre, IndexerPos::default())
    }

    #[allow(clippy::too_many_arguments)]
    fn select_in_with_pos<P: PooledKeys>(
        &self,
        w: &IndexerWeights,
        call: Call<'_>,
        pooled: &mut P,
        tail: &mut TokTail,
        map_pages: Option<&MxArray>,
        pre: Option<&PrecomputedIndexer>,
        pos: IndexerPos<'_>,
    ) -> Result<MxArray> {
        let n = call.x.shape_at(0)? as usize;
        let pre_tok_k = pre.map(|p| &p.tok_k);
        let fast_rollback = (tail.len == 0 && n <= tail.target_ring_cap())
            || (tail.ring_cap > 0 && n <= tail.rollback_slack());
        if fast_rollback {
            let (prev_len, prev_held, prev_groups, had_buf, prev_open_pos, prev_recent_group_pos) = (
                tail.len,
                tail.held,
                pooled.groups(),
                tail.rows.is_some(),
                tail.open_pos,
                tail.recent_group_pos.clone(),
            );
            let out = self
                .update_in_with_pos(
                    w, call.x, call.start, pooled, tail, call.kind, pre_tok_k, pos,
                )
                .and_then(|()| self.cells_in_with_pos(w, call, pooled, tail, map_pages, pre, pos));
            if out.is_err() {
                pooled.cut(prev_groups)?;
                if !had_buf {
                    tail.rows = None;
                    tail.ring_cap = 0;
                    tail.held = 0;
                    tail.len = 0;
                    tail.open_pos = prev_open_pos;
                    tail.recent_group_pos = prev_recent_group_pos;
                } else {
                    tail.rollback_push_with_pos(
                        prev_len,
                        prev_held,
                        prev_open_pos,
                        prev_recent_group_pos,
                    );
                }
            }
            return out;
        }
        let mark = IndexerMark {
            tail: tail.snapshot_lazy().unwrap_or_else(|_| tail.clone()),
        };
        let out = self
            .update_in_with_pos(
                w, call.x, call.start, pooled, tail, call.kind, pre_tok_k, pos,
            )
            .and_then(|()| self.cells_in_with_pos(w, call, pooled, tail, map_pages, pre, pos));
        if out.is_err() {
            restore_in(pooled, tail, mark)?;
        }
        out
    }

    fn cuda_update_in(
        &self,
        w: &IndexerWeights,
        tok_k: &MxArray,
        inv_freq: &MxArray,
        start: usize,
        st: &mut IndexerState,
    ) -> Result<()> {
        let n = tok_k.shape_at(0)? as usize;
        if n == 0 || start != st.tail.len || st.tail.kpool != self.g.kpool {
            return Err(bad(format!(
                "cuda update of {n} rows at {start}, {} positions held",
                st.tail.len
            )));
        }
        let kp = self.g.kpool;
        let plan = self.g.plan(start, n);
        let open = st.tail.open(st.pooled.len());
        if st.pooled.len() != plan.groups.start || open != plan.open_in {
            return Err(bad(format!(
                "state holds {} groups and open {open:?}, the call needs {:?} and {:?}",
                st.pooled.len(),
                plan.groups,
                plan.open_in
            )));
        }
        let tok_f32 = if tok_k.dtype()? == DType::Float32 {
            tok_k.clone()
        } else {
            tok_k.astype(DType::Float32)?
        };
        let k = plan.groups.len();
        let cap = if st.tail.ring_cap > 0 {
            st.tail.ring_cap
        } else {
            st.tail.target_ring_cap()
        };
        // Constant-topology circular ring path for decode / verify / draft / commit:
        // push `tok_f32` into the circular `tail` ring first, then unconditionally
        // invoke `Hy4KpoolCompressCuda` in ring mode (reading `((start_group + g) * kp + s) % cap`,
        // including `k == 0` as a 1-block no-op). Eliminates `last_rows` wrap
        // `concatenate`, `slice`, and conditional graph-node churn across steps.
        // Require the full span from the oldest incoming open-group row through the
        // end of the append (`plan.open_in.len() + n`) to fit inside `cap` whenever
        // `k > 0` so `cuda_push` never overwrites an open group before compression reads it.
        let ring_span = if k > 0 { plan.open_in.len() + n } else { n };
        if ring_span <= cap && kp <= 16 && st.pooled.cap() > 0 {
            st.tail.cuda_push(&tok_f32)?;
            let tail_buf = st
                .tail
                .rows
                .as_ref()
                .ok_or_else(|| bad("tok_k tail ring buffer missing after push"))?;
            let pooled_buf = st.pooled.cuda_ensure_buf(plan.groups.end.max(1))?;
            let ring_kpool = -(((k as i32) << 8) | (kp as i32));
            if let Some(updated) = crate::kernels::hy4::kpool_compress(
                tail_buf,
                &w.compressor_value,
                &w.compressor_gate,
                &w.compressor_ape,
                &w.compressor_norm,
                inv_freq,
                pooled_buf,
                plan.groups.start as i64,
                ring_kpool,
                self.g.eps,
            )? {
                st.pooled.cuda_commit(updated, plan.groups.end)?;
                return Ok(());
            }
            if k > 0 {
                let d = self.g.head_dim as i64;
                let grp_tok = linear_tail_range(
                    tail_buf,
                    st.tail.ring_cap,
                    d,
                    plan.groups.start * kp,
                    k * kp,
                    false,
                )?;
                let grp = grp_tok.reshape(&[k as i64, kp as i64, d])?;
                let keys = self.pool(w, &grp, plan.groups.start)?;
                st.pooled.write(&keys, plan.groups.start)?;
            }
            return Ok(());
        }

        let used_prev_tail = !plan.groups.is_empty() && !plan.open_in.is_empty();
        if !plan.groups.is_empty() {
            let open_len = plan.open_in.len();
            let d = self.g.head_dim as i64;
            let all = match st.tail.last_rows(open_len)? {
                Some(open_rows) => MxArray::concatenate(&open_rows, &tok_f32, 0)?,
                None => tok_f32.clone(),
            };
            let need_rows = (k * kp) as i64;
            let grp_tok = if all.shape_at(0)? == need_rows {
                all
            } else {
                all.slice(&[0, 0], &[need_rows, d])?
            };
            let pooled_buf = st.pooled.cuda_ensure_buf(plan.groups.end)?;
            if let Some(updated) = crate::kernels::hy4::kpool_compress(
                &grp_tok,
                &w.compressor_value,
                &w.compressor_gate,
                &w.compressor_ape,
                &w.compressor_norm,
                inv_freq,
                pooled_buf,
                plan.groups.start as i64,
                kp as i32,
                self.g.eps,
            )? {
                st.pooled.cuda_commit(updated, plan.groups.end)?;
            } else {
                let grp = grp_tok.reshape(&[k as i64, kp as i64, d])?;
                let keys = self.pool(w, &grp, plan.groups.start)?;
                st.pooled.write(&keys, plan.groups.start)?;
            }
        }
        st.tail.cuda_push_with_detach(&tok_f32, used_prev_tail)
    }

    fn cuda_select_from_state(
        &self,
        q_idx_raw: &MxArray,
        w_proj: &MxArray,
        inv_freq: &MxArray,
        slot_start: usize,
        rope_start: usize,
        st: &mut IndexerState,
    ) -> Result<MxArray> {
        let top_k = ((self.g.n_top + usize::from(self.g.select_tail)) * self.g.kpool) as i32;
        let dummy_pooled;
        let pooled_buf: &MxArray = if st.pooled.cap() > 0 {
            st.pooled.cuda_ensure_buf(st.pooled.len().max(1))?
        } else {
            let d = self.g.head_dim as i64;
            dummy_pooled = match MxArray::alloc_gpu_uninit(&[1, d], super::cache::ROW_DTYPE)? {
                Some(b) => b,
                None => MxArray::zeros(&[1, d], Some(super::cache::ROW_DTYPE))?,
            };
            &dummy_pooled
        };
        crate::kernels::hy4::indexer_select(
            q_idx_raw,
            w_proj,
            pooled_buf,
            inv_freq,
            slot_start as i64,
            rope_start as i64,
            self.g.kpool as i32,
            top_k,
            self.g.select_tail,
            self.g.weight_scale,
        )?
        .ok_or_else(|| bad("hy4::indexer_select CUDA kernel declined input"))
    }

    /// CUDA fast path for `update`: compresses newly closed groups directly into
    /// `st.pooled`'s GPU `device == 0` slab and pushes `tok_k` into `st.tail`'s GPU ring.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn cuda_update(
        &self,
        w: &IndexerWeights,
        tok_k: &MxArray,
        inv_freq: &MxArray,
        start: usize,
        st: &mut IndexerState,
    ) -> Result<()> {
        self.cuda_update_inner(w, tok_k, inv_freq, start, st)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn cuda_update(
        &self,
        w: &IndexerWeights,
        tok_k: &MxArray,
        inv_freq: &MxArray,
        start: usize,
        st: &mut IndexerState,
    ) -> Result<()> {
        self.cuda_update_inner(w, tok_k, inv_freq, start, st)
    }

    fn cuda_update_inner(
        &self,
        w: &IndexerWeights,
        tok_k: &MxArray,
        inv_freq: &MxArray,
        start: usize,
        st: &mut IndexerState,
    ) -> Result<()> {
        let n = tok_k.shape_at(0)? as usize;
        let fast_rollback = (st.tail.len == 0 && n <= st.tail.target_ring_cap())
            || (st.tail.ring_cap > 0 && n <= st.tail.rollback_slack());
        if fast_rollback {
            let (prev_len, prev_held, prev_groups, had_buf) = (
                st.tail.len,
                st.tail.held,
                st.pooled.len(),
                st.tail.rows.is_some(),
            );
            let out = self.cuda_update_in(w, tok_k, inv_freq, start, st);
            if out.is_err() {
                st.pooled.truncate(prev_groups)?;
                if !had_buf {
                    st.tail.rows = None;
                    st.tail.ring_cap = 0;
                    st.tail.held = 0;
                    st.tail.len = 0;
                } else {
                    st.tail.rollback_push(prev_len, prev_held);
                }
            }
            return out;
        }
        let mark = st.mark();
        let out = self.cuda_update_in(w, tok_k, inv_freq, start, st);
        if out.is_err() {
            st.restore(mark)?;
        }
        out
    }

    /// CUDA fast path for `select`: updates `st` via `kpool_compress` + `ring_write`
    /// and selects top-K cell indices `[M, kmax]` i32 via `hy4::indexer_select`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_select(
        &self,
        w: &IndexerWeights,
        tok_k: &MxArray,
        q_idx_raw: &MxArray,
        w_proj: &MxArray,
        inv_freq: &MxArray,
        slot_start: usize,
        rope_start: usize,
        st: &mut IndexerState,
    ) -> Result<MxArray> {
        let n = tok_k.shape_at(0)? as usize;
        let fast_rollback = (st.tail.len == 0 && n <= st.tail.target_ring_cap())
            || (st.tail.ring_cap > 0 && n <= st.tail.rollback_slack());
        if fast_rollback {
            let (prev_len, prev_held, prev_groups, had_buf) = (
                st.tail.len,
                st.tail.held,
                st.pooled.len(),
                st.tail.rows.is_some(),
            );
            let out = self
                .cuda_update_in(w, tok_k, inv_freq, slot_start, st)
                .and_then(|()| {
                    self.cuda_select_from_state(
                        q_idx_raw, w_proj, inv_freq, slot_start, rope_start, st,
                    )
                });
            if out.is_err() {
                st.pooled.truncate(prev_groups)?;
                if !had_buf {
                    st.tail.rows = None;
                    st.tail.ring_cap = 0;
                    st.tail.held = 0;
                    st.tail.len = 0;
                } else {
                    st.tail.rollback_push(prev_len, prev_held);
                }
            }
            return out;
        }
        let mark = st.mark();
        let out = self
            .cuda_update_in(w, tok_k, inv_freq, slot_start, st)
            .and_then(|()| {
                self.cuda_select_from_state(q_idx_raw, w_proj, inv_freq, slot_start, rope_start, st)
            });
        if out.is_err() {
            st.restore(mark)?;
        }
        out
    }

    /// CUDA fast path for single-row read-only selection (`select_tail == true`),
    /// avoiding `tok_k` projection and state mutation on the final MTP draft step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_select_readonly(
        &self,
        q_idx_raw: &MxArray,
        w_proj: &MxArray,
        inv_freq: &MxArray,
        slot_start: usize,
        rope_start: usize,
        st: &mut IndexerState,
    ) -> Result<MxArray> {
        let n = q_idx_raw.shape_at(0)? as usize;
        if n != 1 || !self.g.select_tail {
            return Err(bad(format!(
                "cuda_select_readonly requires n == 1 and select_tail (got n={n}, select_tail={})",
                self.g.select_tail
            )));
        }
        let groups_before = slot_start / self.g.kpool;
        if st.tail.len != slot_start || st.pooled.len() != groups_before {
            return Err(bad(format!(
                "cuda_select_readonly at {slot_start} with {} positions and {} groups",
                st.tail.len,
                st.pooled.len()
            )));
        }
        self.cuda_select_from_state(q_idx_raw, w_proj, inv_freq, slot_start, rope_start, st)
    }

    /// CUDA fast path for paged indexer updates: compresses newly closed groups
    /// directly into `adapter`'s paged `f16` index pool via `hy4::kpool_compress_paged`
    /// and pushes `tok_k` into `st.tail`'s GPU circular ring.
    ///
    /// When `k == 0` (no groups close), only `st.tail` is updated and `index_pool`
    /// is never touched (zero WAR flush).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_update_paged(
        &self,
        w: &IndexerWeights,
        tok_k: &MxArray,
        inv_freq: &MxArray,
        start: usize,
        rope_delta: i64,
        st: &mut PagedIndexerState,
        adapter: &mut PagedKVCacheAdapter,
        dst_slots: Option<&MxArray>,
        in_place_written: &mut usize,
    ) -> Result<()> {
        let n = tok_k.shape_at(0)? as usize;
        if n == 0 || start != st.tail.len || st.tail.kpool != self.g.kpool {
            return Err(bad(format!(
                "cuda paged update of {n} rows at {start}, {} positions held",
                st.tail.len
            )));
        }
        let kp = self.g.kpool;
        let plan = self.g.plan(start, n);
        let open = st.tail.open(st.groups);
        if st.groups != plan.groups.start || open != plan.open_in {
            return Err(bad(format!(
                "paged state holds {} groups and open {open:?}, the call needs {:?} and {:?}",
                st.groups, plan.groups, plan.open_in
            )));
        }
        if let Some(open_p3) = st.tail.open_pos {
            let expected = if plan.open_in.is_empty() {
                None
            } else {
                let p = shifted_u64(plan.open_in.start, rope_delta)? as i64;
                Some([p, p, p])
            };
            if expected != Some(open_p3) {
                return Err(bad(format!(
                    "cuda_update_paged cannot close open_pos {open_p3:?} with 1D rope_delta {rope_delta}"
                )));
            }
        }
        // Pre-validate shifted 1D positions before mutating GPU state.
        let mut closed_non_plain: Vec<(usize, [i64; 3])> = Vec::new();
        if rope_delta != 0 {
            for g in plan.groups.clone() {
                let p = shifted_u64(g * kp, rope_delta)? as i64;
                closed_non_plain.push((g, [p, p, p]));
            }
        }
        let next_open_pos = if plan.tail_out.is_empty() {
            None
        } else if plan.tail_out.start >= start {
            if rope_delta != 0 {
                let p = shifted_u64(plan.tail_out.start, rope_delta)? as i64;
                Some([p, p, p])
            } else {
                None
            }
        } else {
            st.tail.open_pos
        };

        let tok_f32 = if tok_k.dtype()? == DType::Float32 {
            tok_k.clone()
        } else {
            tok_k.astype(DType::Float32)?
        };
        let had_ring = st.tail.ring_cap > 0;
        // Detach before pushing whenever an in-place circular push would wrap
        // into pre-step `held` rows (only possible on long prefills where
        // `n > rollback_slack()`), keeping pre-wave `rows` intact for rollback.
        let detach_tail =
            had_ring && st.tail.held + n > st.tail.ring_cap && n > st.tail.rollback_slack();
        let k = plan.groups.len();
        if k == 0 {
            if had_ring && !detach_tail {
                *in_place_written = n;
            }
            st.tail.cuda_push_with_detach(&tok_f32, detach_tail)?;
            st.tail.prune_recent_group_pos();
            st.tail.open_pos = next_open_pos;
            return Ok(());
        }

        let slots = dst_slots.ok_or_else(|| {
            bad(format!(
                "cuda_update_paged requires dst_slots for {k} closed groups"
            ))
        })?;
        if slots.ndim()? != 1 || slots.shape_at(0)? as usize != k {
            return Err(bad(format!(
                "cuda_update_paged dst_slots shape {:?}, need [{k}]",
                slots.shape()?.as_ref()
            )));
        }
        let index_pool = adapter.index_pool_array(st.layer).map_err(bad)?;
        let ring_span = plan.open_in.len() + n;
        let cap = if st.tail.ring_cap > 0 {
            st.tail.ring_cap
        } else {
            st.tail.target_ring_cap()
        };

        if ring_span <= cap && kp <= 16 {
            if had_ring && !detach_tail {
                *in_place_written = n;
            }
            st.tail.cuda_push_with_detach(&tok_f32, detach_tail)?;
            let tail_buf = st
                .tail
                .rows
                .as_ref()
                .ok_or_else(|| bad("tok_k tail ring buffer missing after push"))?;
            let ring_kpool = -(((k as i32) << 8) | (kp as i32));
            let updated = crate::kernels::hy4::kpool_compress_paged(
                tail_buf,
                &w.compressor_value,
                &w.compressor_gate,
                &w.compressor_ape,
                &w.compressor_norm,
                inv_freq,
                &index_pool,
                slots,
                plan.groups.start as i64,
                rope_delta,
                ring_kpool,
                self.g.eps,
            )?
            .ok_or_else(|| bad("hy4::kpool_compress_paged CUDA kernel declined ring input"))?;
            super::stats::defer(&updated, "hy_v4_flash paged index store")?;
            adapter
                .commit_native_index_write(st.layer, updated)
                .map_err(bad)?;
            st.groups = plan.groups.end;
        } else {
            let used_prev_tail = !plan.open_in.is_empty();
            let open_len = plan.open_in.len();
            let d = self.g.head_dim as i64;
            let all = match st.tail.last_rows(open_len)? {
                Some(open_rows) => MxArray::concatenate(&open_rows, &tok_f32, 0)?,
                None => tok_f32.clone(),
            };
            let need_rows = (k * kp) as i64;
            let grp_tok = if all.shape_at(0)? == need_rows {
                all
            } else {
                all.slice(&[0, 0], &[need_rows, d])?
            };
            let updated = crate::kernels::hy4::kpool_compress_paged(
                &grp_tok,
                &w.compressor_value,
                &w.compressor_gate,
                &w.compressor_ape,
                &w.compressor_norm,
                inv_freq,
                &index_pool,
                slots,
                plan.groups.start as i64,
                rope_delta,
                kp as i32,
                self.g.eps,
            )?
            .ok_or_else(|| bad("hy4::kpool_compress_paged CUDA kernel declined linear input"))?;
            super::stats::defer(&updated, "hy_v4_flash paged index store")?;
            adapter
                .commit_native_index_write(st.layer, updated)
                .map_err(bad)?;
            let detach_linear = used_prev_tail || detach_tail;
            if had_ring && !detach_linear {
                *in_place_written = n;
            }
            st.tail.cuda_push_with_detach(&tok_f32, detach_linear)?;
            st.groups = plan.groups.end;
        }

        for (g, p3) in closed_non_plain {
            st.tail.record_closed_group_pos(g, p3);
        }
        st.tail.prune_recent_group_pos();
        st.tail.open_pos = next_open_pos;
        Ok(())
    }
}
