//! The Hy4 trunk (llama.cpp PR #32517 graph), f32 activations:
//!
//! ```text
//! ids ─► token_embd rows ─► hc copies ─► 42 × Block ─► hc_head ─► rms·output_norm = h_trunk ─► output ─► logits
//! ```
//!
//! A step runs layer by layer over the rows of one or more owners (a
//! `Wave`): decode rows of any number of sequences, or one sequence's
//! prefill slice, which is never fused with other rows. Ops group as
//! `batch.rs` lists them, so an owner's rows give the same bits alone and
//! among others. `step` runs flat sessions; `wave` runs any `Owners`.
//!
//! A `Session` is one sequence; its latent and pooled buffers are written
//! in place, so a session is never cloned: snapshots are lengths plus
//! window clones (`Mark`), and a failed or cancelled step puts every owner
//! back at its start.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use napi::{Error, Result};

use super::bank::KqBank;
use super::batch::{Core, Group, Op, Owners, Wave, group};
use super::block::{Block, EngramIn, HcCarry, LayerState};
use super::cache::{LatentBuf, LayerCache, WINDOW_SLACK, WindowRing, WindowRingSnapshot};
use super::config::HyV4FlashConfig;
use super::engram::{Hasher, keeps};
use super::indexer::{IndexerMark, IndexerState};
use super::moe::{ExpertSource, Routes, RowKind, per_row, qlinear_for};
use super::ops::{
    HEAD_CHUNK, hc_bridge_head, hc_head_norm, head_chunks, head_logits, rope_positions_f32,
    try_bf16_lm_head,
};
use super::prefix_state::StateLayer;
use super::rows::{EngramRows, PrefetchHandle};
use super::stats::{DeferScope, Phase, prof_end, prof_start};
use super::weights::{Dense, HcWeights, LayerWeights, Resident};
use crate::array::{DType, MxArray};

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 model: {msg}"))
}

/// The trunk tensors a `Model` runs on.
pub trait TrunkWeights {
    fn token_embd(&self) -> &Dense;
    fn output(&self) -> &Dense;
    fn output_norm(&self) -> &MxArray;
    fn output_hc(&self) -> &HcWeights;
    fn layers(&self) -> &[LayerWeights];
}

impl TrunkWeights for Resident {
    fn token_embd(&self) -> &Dense {
        &self.token_embd
    }
    fn output(&self) -> &Dense {
        &self.output
    }
    fn output_norm(&self) -> &MxArray {
        &self.output_norm
    }
    fn output_hc(&self) -> &HcWeights {
        &self.output_hc
    }
    fn layers(&self) -> &[LayerWeights] {
        &self.layers
    }
}

/// Which rows of a call get logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    None,
    Last,
    All,
}

/// Which indexed trunk layers should return their selected top-k key indices
/// alongside `Output`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopkCapture<'a> {
    pub layers: &'a [usize],
    pub last_row_only: bool,
}

/// What a call returns besides the state update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Want {
    pub logits: Logits,
    /// Every row's `h_trunk = rms(hc_head(X))·output_norm` `[n, d]` f32
    /// (the MTP layer's input).
    pub hidden: bool,
    /// Selected indexer top-k key indices for layers requested via `TopkCapture`.
    pub topk: bool,
}

impl Want {
    pub const LAST: Self = Self {
        logits: Logits::Last,
        hidden: false,
        topk: false,
    };
    pub const ALL: Self = Self {
        logits: Logits::All,
        hidden: false,
        topk: false,
    };
    pub const STATE: Self = Self {
        logits: Logits::None,
        hidden: false,
        topk: false,
    };
}

pub struct Output {
    /// f32 `[1 or n, vocab]`.
    pub logits: Option<MxArray>,
    /// f32 `[n, d]`.
    pub hidden: Option<MxArray>,
    /// Captured `(layer_index, topk_indices)` pairs (`[1 or rows, kmax]` i32).
    pub topk: Vec<(usize, MxArray)>,
}

/// Per-layer debug dump of one step (owners' rows in order).
#[derive(Default)]
pub struct Trace {
    /// Engram table rows `[pos][engram layer][col]` (global ids).
    pub engram_rows: Vec<u32>,
    /// One entry per layer (`None` on the dense one), every row of the step.
    pub routes: Vec<Option<Routes>>,
    /// Keep each layer's output streams `[n, hc, d]` in `out`.
    pub keep_out: bool,
    pub out: Vec<MxArray>,
    /// Layer `l`'s input streams `[n, hc, d]` replaced by `inputs[l]` when
    /// it is `Some`.
    #[cfg(test)]
    pub inputs: Vec<Option<MxArray>>,
}

/// One owner's part of a step: `ids` appended to `sess`, and what the step
/// returns for them.
pub struct OwnerRows<'a> {
    pub sess: &'a mut Session,
    pub ids: &'a [u32],
    pub want: Want,
}

/// `Owners` over flat sessions; the sessions' tokens are appended by
/// `Model::step` after the wave.
struct FlatOwners<'s, 'a, 'm> {
    owners: &'s mut [OwnerRows<'a>],
    embeds: Option<&'m MxArray>,
    positions_3d: Option<&'m [[i64; 3]]>,
}

impl Owners for FlatOwners<'_, '_, '_> {
    fn count(&self) -> usize {
        self.owners.len()
    }

    fn ids(&self, owner: usize) -> &[u32] {
        match self.owners.get(owner) {
            Some(o) => o.ids,
            None => &[],
        }
    }

    fn history(&self, owner: usize) -> &[u32] {
        match self.owners.get(owner) {
            Some(o) => o.sess.tokens(),
            None => &[],
        }
    }

    fn want(&self, owner: usize) -> Want {
        self.owners.get(owner).map_or(Want::STATE, |o| o.want)
    }

    fn embeds(&self) -> Option<&MxArray> {
        self.embeds
    }

    fn rope_delta(&self, owner: usize) -> i64 {
        self.owners.get(owner).map_or(0, |o| o.sess.rope_delta)
    }

    fn positions_3d(&self) -> Option<&[[i64; 3]]> {
        self.positions_3d
    }

    fn core(&mut self, owner: usize, call: Core<'_>) -> Result<MxArray> {
        let l = call.blk.layer();
        let st = self
            .owners
            .get_mut(owner)
            .ok_or_else(|| bad(format!("owner {owner} of the wave")))?
            .sess
            .layers
            .get_mut(l)
            .ok_or_else(|| bad(format!("session without layer {l}")))?;
        call.blk.core_flat_with_topk_pre_pos(
            call.w,
            call.p,
            call.start,
            st,
            call.kind,
            call.topk_out,
            call.topk_last_row_only,
            call.indexer_pre,
            call.indexer_pos,
        )
    }
}

/// f32 logits `[s, vocab]` of `x [s, d]`: each row is `head_logits` of
/// that row alone, the f32 head chunks cast once for all rows. A Q8 head
/// is one `qlinear` call.
pub fn head_rows(x: &MxArray, head: &Dense) -> Result<MxArray> {
    head_rows_for(x, head, RowKind::Prefill)
}

/// [`head_rows`] with explicit [`RowKind`] so `RowKind::Decode` keeps Q8
/// heads on the bitwise row-invariant decode kernel across `1..=32` rows.
pub fn head_rows_for(x: &MxArray, head: &Dense, kind: RowKind) -> Result<MxArray> {
    let xf = x.astype(DType::Float32)?;
    if head.is_qmm() {
        return qlinear_for(&xf, head, kind);
    }
    if let Some(logits) = try_bf16_lm_head(&xf, head)? {
        return Ok(logits);
    }
    if xf.shape_at(0)? == 1 {
        return head_logits(&xf, head);
    }
    head_chunks(head, HEAD_CHUNK, xf.shape_at(0)?, |w| {
        let wt = w.transpose(Some(&[1, 0]))?;
        per_row(&xf, |r| r.matmul(&wt))
    })
}

/// Engram table rows `[pos][layer][col]` of the call `ids` after `history`,
/// hashing only the last `back` ids of the history (the n-gram reach).
pub fn call_engram_rows(
    hasher: &Hasher,
    back: usize,
    history: &[u32],
    ids: &[u32],
) -> Result<Vec<u32>> {
    let k = back.min(history.len());
    let mut ctx = Vec::with_capacity(k + ids.len());
    ctx.extend_from_slice(&history[history.len() - k..]);
    ctx.extend_from_slice(ids);
    hasher.call_rows(&ctx, k)
}

/// The latent rows and the indexer of indexed layer `l`.
fn latent_of(st: &mut LayerState, l: usize) -> Result<(&mut LatentBuf, &mut IndexerState)> {
    match (&mut st.cache, st.index.as_mut()) {
        (LayerCache::Latent(buf), Some(ix)) => Ok((buf, ix)),
        _ => Err(bad(format!("layer {l} is not indexed"))),
    }
}

/// Whether `IndexerState::truncate(len)` keeps the open `tok_k` rows it
/// needs (the refusal rule of `indexer.rs` `truncate`).
fn index_keeps(st: &IndexerState, len: usize, kpool: usize) -> bool {
    let closed = len / kpool * kpool;
    let first = st.len() - st.held();
    len <= closed || closed >= first
}

#[derive(Clone)]
enum LayerMark {
    Window(Option<WindowRingSnapshot>),
    Latent {
        len: usize,
        index: Option<IndexerMark>,
    },
}

enum ShortIndexMark {
    Fast {
        prev_len: usize,
        prev_held: usize,
        had_buf: bool,
        prev_open_pos: Option<[i64; 3]>,
        prev_recent_group_pos: Vec<(usize, [i64; 3])>,
    },
    Full(IndexerMark),
}

enum StepMark {
    Short {
        len: usize,
        index: Vec<Option<ShortIndexMark>>,
    },
    Full(Mark),
}

/// A point of a session to go back to: valid while no write lands below
/// its length (`Session::restore` refuses it after one).
#[derive(Clone)]
pub struct Mark {
    len: usize,
    /// The call that wrote position `len - 1`.
    last: Option<u64>,
    layers: Vec<LayerMark>,
    rope_delta: i64,
    media_digests: Vec<super::media::MediaDigest>,
    media_prompt_len: usize,
}

impl Mark {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn rope_delta(&self) -> i64 {
        self.rope_delta
    }

    pub fn media_digests(&self) -> &[super::media::MediaDigest] {
        &self.media_digests
    }

    pub fn media_prompt_len(&self) -> usize {
        self.media_prompt_len
    }

    pub fn is_media(&self) -> bool {
        !self.media_digests.is_empty()
    }

    /// Each trunk layer's part outside the latent and pooled buffers at
    /// the mark: a sliding layer's ring, an indexed layer's `tok_k` tail.
    pub fn state_layers(&self) -> Result<Vec<StateLayer>> {
        self.layers
            .iter()
            .enumerate()
            .map(|(l, m)| match m {
                LayerMark::Window(Some(r)) => Ok(StateLayer::Window(r.clone())),
                LayerMark::Window(None) => {
                    Err(bad(format!("layer {l}: window snapshot unavailable")))
                }
                LayerMark::Latent {
                    index: Some(im), ..
                } => Ok(StateLayer::Tail(im.tail().clone())),
                LayerMark::Latent { index: None, .. } => Err(bad(format!(
                    "layer {l}: an indexed layer without an indexer"
                ))),
            })
            .collect()
    }
}

/// One sequence's state: its token ids and every layer's attention state.
pub struct Session {
    tokens: Vec<u32>,
    /// Per position, the call that wrote it (`calls` at that call).
    written: Vec<u64>,
    calls: u64,
    cap: usize,
    kpool: usize,
    layers: Vec<LayerState>,
    rope_delta: i64,
    media_digests: Vec<super::media::MediaDigest>,
    media_prompt_len: usize,
}

impl Session {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Most positions the session may hold.
    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn layers(&self) -> &[LayerState] {
        &self.layers
    }

    pub(crate) fn layers_mut(&mut self) -> &mut [LayerState] {
        &mut self.layers
    }

    pub fn rope_delta(&self) -> i64 {
        self.rope_delta
    }

    pub fn media_digests(&self) -> &[super::media::MediaDigest] {
        &self.media_digests
    }

    pub fn media_prompt_len(&self) -> usize {
        self.media_prompt_len
    }

    pub fn is_media(&self) -> bool {
        !self.media_digests.is_empty()
    }

    pub fn set_media(
        &mut self,
        rope_delta: i64,
        digests: Vec<super::media::MediaDigest>,
        media_prompt_len: usize,
    ) {
        self.rope_delta = rope_delta;
        self.media_digests = digests;
        self.media_prompt_len = media_prompt_len;
    }
    pub fn nbytes(&self) -> usize {
        self.layers.iter().map(LayerState::nbytes).sum::<usize>()
            + self.tokens.len() * std::mem::size_of::<u32>()
            + self.written.len() * std::mem::size_of::<u64>()
    }

    pub fn mark(&self) -> Mark {
        let mut layers: Vec<LayerMark> = self
            .layers
            .iter()
            .map(|st| match &st.cache {
                LayerCache::Window(r) => LayerMark::Window(r.snapshot_lazy().ok()),
                LayerCache::Latent(b) => LayerMark::Latent {
                    len: b.len(),
                    index: st.index.as_ref().map(IndexerState::mark),
                },
            })
            .collect();
        let live: Vec<&MxArray> = layers
            .iter()
            .filter_map(|lm| match lm {
                LayerMark::Window(Some(s)) => s.rows(),
                LayerMark::Latent {
                    index: Some(im), ..
                } => im.tail().rows(),
                _ => None,
            })
            .collect();
        if !live.is_empty()
            && MxArray::eval_arrays_with_context(&live, "hy_v4_flash session mark").is_err()
        {
            for lm in &mut layers {
                if let LayerMark::Window(w) = lm {
                    *w = None;
                }
            }
        }
        Mark {
            len: self.tokens.len(),
            last: self.written.last().copied(),
            layers,
            rope_delta: self.rope_delta,
            media_digests: self.media_digests.clone(),
            media_prompt_len: self.media_prompt_len,
        }
    }

    pub(crate) fn can_short_mark(&self, rows: usize) -> bool {
        if rows <= WINDOW_SLACK {
            return true;
        }
        if rows > super::indexer::TAIL_ROLLBACK_SLACK {
            return false;
        }
        self.layers.iter().all(|st| match &st.cache {
            LayerCache::Window(r) => {
                let kept_after = (r.kept() + rows).min(r.cap());
                let left = kept_after.saturating_sub(rows);
                left >= r.len().min(r.window())
            }
            LayerCache::Latent(_) => true,
        })
    }

    fn step_mark(&self, rows: usize) -> StepMark {
        if self.can_short_mark(rows) {
            StepMark::Short {
                len: self.tokens.len(),
                index: self
                    .layers
                    .iter()
                    .map(|st| {
                        st.index.as_ref().map(|ix| {
                            let tail = ix.tail();
                            let fast = (tail.is_empty() && rows <= tail.target_ring_cap())
                                || (tail.ring_cap() > 0 && rows <= tail.rollback_slack());
                            if fast {
                                ShortIndexMark::Fast {
                                    prev_len: tail.len(),
                                    prev_held: tail.held(),
                                    had_buf: tail.rows().is_some(),
                                    prev_open_pos: tail.open_pos(),
                                    prev_recent_group_pos: tail.recent_group_pos().to_vec(),
                                }
                            } else {
                                ShortIndexMark::Full(ix.mark())
                            }
                        })
                    })
                    .collect(),
            }
        } else {
            StepMark::Full(self.mark())
        }
    }

    fn restore_step(&mut self, m: &StepMark) -> Result<()> {
        match m {
            StepMark::Full(mark) => self.restore(mark),
            StepMark::Short { len, index } => {
                for (st, im) in self.layers.iter_mut().zip(index) {
                    if let (Some(ix), Some(saved)) = (st.index.as_mut(), im) {
                        match saved {
                            ShortIndexMark::Fast {
                                prev_len,
                                prev_held,
                                had_buf,
                                prev_open_pos,
                                prev_recent_group_pos,
                            } => {
                                if !*had_buf {
                                    ix.reset_empty()?;
                                } else {
                                    ix.rollback_push_with_pos(
                                        *prev_len,
                                        *prev_held,
                                        *prev_open_pos,
                                        prev_recent_group_pos.clone(),
                                    )?;
                                }
                            }
                            ShortIndexMark::Full(mark) => ix.restore(mark.clone())?,
                        }
                    }
                }
                for st in &mut self.layers {
                    match &mut st.cache {
                        LayerCache::Window(r) if r.len() > *len => r.truncate(*len)?,
                        LayerCache::Latent(b) if b.len() > *len => b.truncate(*len)?,
                        _ => {}
                    }
                }
                self.tokens.truncate(*len);
                self.written.truncate(*len);
                Ok(())
            }
        }
    }

    /// Goes back to `m` (taken from this session at a length <= now).
    /// Refused, with nothing changed, when a position below `m`'s length was
    /// rewritten since `m` was taken.
    pub fn restore(&mut self, m: &Mark) -> Result<()> {
        self.fits(m)?;
        let rebuilt: Vec<Option<WindowRing>> = self
            .layers
            .iter()
            .zip(&m.layers)
            .map(|(st, lm)| match (&st.cache, lm) {
                (LayerCache::Window(r), LayerMark::Window(Some(saved))) => {
                    WindowRing::from_snapshot(saved, r.slack()).map(Some)
                }
                (LayerCache::Latent(_), LayerMark::Latent { .. }) => Ok(None),
                _ => Err(bad("layer kinds changed during restore")),
            })
            .collect::<Result<_>>()?;
        for (st, lm) in self.layers.iter_mut().zip(&m.layers) {
            if let (
                Some(ix),
                LayerMark::Latent {
                    index: Some(im), ..
                },
            ) = (st.index.as_mut(), lm)
            {
                ix.restore(im.clone())?;
            }
        }
        for ((st, lm), ring) in self.layers.iter_mut().zip(&m.layers).zip(rebuilt) {
            match (&mut st.cache, lm, ring) {
                (LayerCache::Window(r), LayerMark::Window(_), Some(fresh)) => *r = fresh,
                (LayerCache::Latent(b), LayerMark::Latent { len, .. }, None) => b.truncate(*len)?,
                _ => return Err(bad("layer kinds changed during restore")),
            }
        }
        self.tokens.truncate(m.len);
        self.written.truncate(m.len);
        self.rope_delta = m.rope_delta;
        self.media_digests = m.media_digests.clone();
        self.media_prompt_len = m.media_prompt_len;
        Ok(())
    }

    /// Whether `restore(m)` would succeed.
    pub fn can_restore(&self, m: &Mark) -> bool {
        self.fits(m).is_ok()
    }

    /// Fills an empty session with the `tokens` of a stored state: every
    /// sliding layer gets its ring of `layers`, every indexed layer (in
    /// trunk order) its latent rows and pooled keys from `runs`, one
    /// `(rows [n, width], keys [n / kpool, d])` per indexed layer each, and
    /// its tail. On error the session stays empty.
    pub fn fill(
        &mut self,
        tokens: &[u32],
        layers: &[StateLayer],
        runs: &mut dyn Iterator<Item = Vec<(MxArray, MxArray)>>,
    ) -> Result<()> {
        let b = tokens.len();
        if !self.tokens.is_empty() || b == 0 || b > self.cap {
            return Err(bad(format!(
                "a fill of {b} positions into a session of {} (context {})",
                self.tokens.len(),
                self.cap
            )));
        }
        if layers.len() != self.layers.len() {
            return Err(bad(format!(
                "a state of {} layers for a trunk of {}",
                layers.len(),
                self.layers.len()
            )));
        }
        let out = self.fill_layers(b, layers, runs);
        if out.is_err() {
            for st in &mut self.layers {
                let _ = st.cache.truncate(0);
                if let Some(ix) = st.index.as_mut() {
                    let _ = ix.truncate(0);
                }
            }
            return out;
        }
        self.calls += 1;
        self.tokens.extend_from_slice(tokens);
        self.written = vec![self.calls; b];
        Ok(())
    }

    fn fill_layers(
        &mut self,
        b: usize,
        layers: &[StateLayer],
        runs: &mut dyn Iterator<Item = Vec<(MxArray, MxArray)>>,
    ) -> Result<()> {
        let mut indexed = Vec::new();
        for (l, (st, part)) in self.layers.iter_mut().zip(layers).enumerate() {
            match (&mut st.cache, st.index.as_ref(), part) {
                (LayerCache::Window(r), None, StateLayer::Window(s)) if s.len() == b => {
                    *r = WindowRing::from_snapshot(s, r.slack())?;
                }
                (LayerCache::Latent(_), Some(_), StateLayer::Tail(t)) if t.len() == b => {
                    indexed.push((l, t));
                }
                _ => return Err(bad(format!("layer {l}: the state is not of this model"))),
            }
        }
        for run in runs {
            if run.len() != indexed.len() {
                return Err(bad(format!(
                    "{} latent row sets for {} indexed layers",
                    run.len(),
                    indexed.len()
                )));
            }
            for (&(l, _), (rows, keys)) in indexed.iter().zip(&run) {
                let (buf, ix) = latent_of(&mut self.layers[l], l)?;
                let at = buf.len();
                buf.write(rows, at)?;
                ix.append_pooled(keys)?;
            }
        }
        for (l, t) in indexed {
            let (buf, ix) = latent_of(&mut self.layers[l], l)?;
            if buf.len() != b {
                return Err(bad(format!(
                    "layer {l}: latent rows end at {} of {b}",
                    buf.len()
                )));
            }
            ix.close_fill(t.clone())?;
        }
        Ok(())
    }

    fn fits(&self, m: &Mark) -> Result<()> {
        if m.layers.len() != self.layers.len() || m.len > self.tokens.len() {
            return Err(bad(format!(
                "mark of {} positions / {} layers for a session of {} / {}",
                m.len,
                m.layers.len(),
                self.tokens.len(),
                self.layers.len()
            )));
        }
        let last = m
            .len
            .checked_sub(1)
            .and_then(|i| self.written.get(i).copied());
        if last != m.last {
            return Err(bad(format!(
                "mark of {} positions: its rows were rewritten since",
                m.len
            )));
        }
        for (l, (st, lm)) in self.layers.iter().zip(&m.layers).enumerate() {
            let fits = match (&st.cache, lm) {
                (LayerCache::Window(_), LayerMark::Window(Some(_))) => st.index.is_none(),
                (LayerCache::Latent(b), LayerMark::Latent { len, index }) => {
                    *len <= b.len() && st.index.is_some() == index.is_some()
                }
                _ => false,
            };
            if !fits {
                return Err(bad(format!("layer {l}: the mark is not of this session")));
            }
        }
        Ok(())
    }

    /// Drops the positions past `len`. Refused, with nothing changed, when
    /// a window or an indexer no longer holds the rows `len` needs.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        let now = self.tokens.len();
        if len > now {
            return Err(bad(format!("truncate to {len}, {now} positions held")));
        }
        if len == now {
            return Ok(());
        }
        if let Some(l) = self.layers.iter().position(|st| {
            st.index
                .as_ref()
                .is_some_and(|ix| !index_keeps(ix, len, self.kpool))
        }) {
            return Err(bad(format!(
                "truncate {now} -> {len}: layer {l}'s indexer no longer holds the open rows"
            )));
        }
        if let Some(l) = self.layers.iter().position(|st| match &st.cache {
            LayerCache::Window(r) => !r.can_truncate(len),
            LayerCache::Latent(_) => false,
        }) {
            return Err(bad(format!(
                "truncate {now} -> {len}: layer {l}'s window no longer holds the rows"
            )));
        }
        for st in &mut self.layers {
            if let Some(ix) = st.index.as_mut() {
                ix.truncate(len)?;
            }
            match &mut st.cache {
                LayerCache::Window(r) => r.truncate(len)?,
                LayerCache::Latent(b) => b.truncate(len)?,
            }
        }
        self.tokens.truncate(len);
        self.written.truncate(len);
        if len == 0 {
            self.rope_delta = 0;
            self.media_digests.clear();
            self.media_prompt_len = 0;
        }
        Ok(())
    }
}

struct PrefillChunkPlan {
    start: usize,
    end: usize,
    /// Pre-hashed Engram table row IDs per Engram layer (`[n_engram][rows * n_cols]`).
    layer_ids: Vec<Vec<u32>>,
    /// Handles pre-submitted during the prior chunk (`[n_engram]`).
    handles: Vec<Option<PrefetchHandle>>,
}

struct EngramLookahead {
    prompt: Vec<u32>,
    chunks: Vec<PrefillChunkPlan>,
    cursor: usize,
}

struct DecodeOwnerKey {
    start: usize,
    history_tail: Vec<u32>,
    ids: Vec<u32>,
}

/// Pre-hashed, in-flight Engram row prefetches for an upcoming decode wave.
pub struct DecodeEngramPrefetch {
    owners: Vec<DecodeOwnerKey>,
    rows: Vec<u32>,
    handles: Vec<Option<PrefetchHandle>>,
}

impl DecodeEngramPrefetch {
    /// True when every in-flight Engram layer handle in this prefetch has completed.
    pub fn is_ready(&self) -> bool {
        self.handles
            .iter()
            .all(|h| h.as_ref().is_none_or(PrefetchHandle::is_ready))
    }
}

pub struct Model {
    cfg: HyV4FlashConfig,
    weights: Box<dyn TrunkWeights>,
    blocks: Vec<Block>,
    hasher: Hasher,
    table: Box<dyn EngramRows>,
    /// The distinct banks the blocks gather from.
    banks: Vec<Arc<KqBank>>,
    engram_lookahead: Mutex<Option<EngramLookahead>>,
    cuda_cache: Option<super::cuda_forward::CudaForwardCache>,
    decode_engram_prefetch: Mutex<Option<DecodeEngramPrefetch>>,
}

/// Refuses an empty call or one past the session's context.
fn check_room(o: &OwnerRows<'_>) -> Result<()> {
    let (n, start) = (o.ids.len(), o.sess.tokens.len());
    if n == 0 {
        return Err(bad("empty call"));
    }
    if start + n > o.sess.cap {
        return Err(bad(format!(
            "{start} + {n} tokens exceed the context of {}",
            o.sess.cap
        )));
    }
    Ok(())
}

fn want_dims(d: &Dense, rows: usize, cols: usize, what: &str) -> Result<()> {
    let got = (d.shape_at(0)?, d.shape_at(1)?);
    if got != (rows as i64, cols as i64) {
        return Err(bad(format!("{what} is {got:?}, need ({rows}, {cols})")));
    }
    Ok(())
}

impl Model {
    /// `experts(layer)` gives the routed experts of each MoE trunk layer;
    /// `table` serves the Engram rows. The calling thread runs every later
    /// call of this model: it is set to true f32 GEMMs here.
    pub fn new(
        cfg: HyV4FlashConfig,
        weights: Box<dyn TrunkWeights>,
        mut experts: impl FnMut(usize) -> Result<ExpertSource>,
        table: Box<dyn EngramRows>,
    ) -> Result<Self> {
        // NAX GPUs run f32 GEMMs in TF32 under MLX's default unless the
        // thread opts out
        crate::array::set_thread_tf32(Some(false));
        let layers = weights.layers();
        if layers.len() != cfg.n_layers {
            return Err(bad(format!(
                "{} layer weight sets for {} trunk layers",
                layers.len(),
                cfg.n_layers
            )));
        }
        want_dims(weights.token_embd(), cfg.vocab_size, cfg.dim, "token_embd")?;
        want_dims(weights.output(), cfg.vocab_size, cfg.dim, "output")?;
        let mut banks: Vec<Arc<KqBank>> = Vec::new();
        let mut expert_sources: Vec<Option<ExpertSource>> = Vec::with_capacity(layers.len());
        for (l, lc) in cfg.layers.iter().enumerate().take(layers.len()) {
            let src = if lc.dense_ffn {
                None
            } else {
                Some(experts(l)?)
            };
            if let Some(ExpertSource::Bank(b)) = &src
                && !banks.iter().any(|k| Arc::ptr_eq(k, b))
            {
                banks.push(Arc::clone(b));
            }
            expert_sources.push(src);
        }
        let source_refs: Vec<Option<&ExpertSource>> =
            expert_sources.iter().map(Option::as_ref).collect();
        let cuda_cache = super::cuda_forward::CudaForwardCache::build(&cfg, layers, &source_refs)?;
        let blocks = layers
            .iter()
            .zip(expert_sources)
            .enumerate()
            .map(|(l, (w, src))| Block::new(&cfg, l, w, src))
            .collect::<Result<Vec<_>>>()?;
        let hasher = Hasher::new(&cfg.engram)?;
        Ok(Self {
            cfg,
            weights,
            blocks,
            hasher,
            table,
            banks,
            engram_lookahead: Mutex::new(None),
            cuda_cache,
            decode_engram_prefetch: Mutex::new(None),
        })
    }

    /// Pre-hashes Engram row IDs ONLY for kept (`keep[p] == true`) positions
    /// across all chunks of a multi-chunk prefill so chunk `k+1`'s Engram
    /// layers can be prefetched asynchronously during chunk `k` without ever
    /// queuing SSD reads for masked image rows or stalling the cursor on
    /// all-image chunks.
    pub fn begin_prefill_engram(&self, prompt: &[u32], from: usize, ends: &[usize]) {
        let n_engram = self.hasher.n_layers();
        let n_cols = self.hasher.n_cols();
        if ends.len() < 2 || from >= prompt.len() || n_engram == 0 || n_cols == 0 {
            self.clear_prefill_engram();
            return;
        }
        let keep_all = keeps(&prompt[from..], self.cfg.engram.pad_token_id);
        let any_kept_in_prompt = keep_all.iter().any(|&k| k);
        let all_rows = if any_kept_in_prompt {
            let Ok(rows) = self.hasher.call_rows(prompt, from) else {
                self.clear_prefill_engram();
                return;
            };
            Some(rows)
        } else {
            None
        };
        let stride = n_engram * n_cols;
        let mut chunks = Vec::with_capacity(ends.len());
        let mut start = from;
        for &end in ends {
            if end <= start || end > prompt.len() {
                self.clear_prefill_engram();
                return;
            }
            let pos_lo = start - from;
            let pos_hi = end - from;
            let kept_count = keep_all[pos_lo..pos_hi].iter().filter(|&&k| k).count();
            let mut layer_ids = Vec::with_capacity(n_engram);
            if let Some(ref rows_buf) = all_rows
                && kept_count > 0
            {
                for e in 0..n_engram {
                    let mut ids_e = Vec::with_capacity(kept_count * n_cols);
                    for (p, &kept) in keep_all.iter().enumerate().take(pos_hi).skip(pos_lo) {
                        if kept {
                            let base = p * stride + e * n_cols;
                            ids_e.extend_from_slice(&rows_buf[base..base + n_cols]);
                        }
                    }
                    layer_ids.push(ids_e);
                }
            } else {
                for _ in 0..n_engram {
                    layer_ids.push(Vec::new());
                }
            }
            chunks.push(PrefillChunkPlan {
                start,
                end,
                layer_ids,
                handles: (0..n_engram).map(|_| None).collect(),
            });
            start = end;
        }
        *self
            .engram_lookahead
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(EngramLookahead {
            prompt: prompt.to_vec(),
            chunks,
            cursor: 0,
        });
    }

    /// Clears any active prefill Engram lookahead plan and cancels unused handles.
    pub fn clear_prefill_engram(&self) {
        *self
            .engram_lookahead
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    pub(crate) fn clear_prefill_engram_for_prompt(&self, prompt: &[u32]) {
        let mut g = self
            .engram_lookahead
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if g.as_ref().is_some_and(|la| la.prompt == prompt) {
            *g = None;
        }
    }

    pub(crate) fn has_prefill_engram(&self, prompt: &[u32], start: usize) -> bool {
        let g = self
            .engram_lookahead
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.as_ref().is_some_and(|la| {
            la.prompt.len() >= prompt.len()
                && la.prompt[..prompt.len()] == *prompt
                && la.chunks.get(la.cursor).is_some_and(|c| c.start == start)
        })
    }

    fn take_engram_chunk(
        &self,
        start: usize,
        ids: &[u32],
        history: &[u32],
    ) -> Option<(Vec<Vec<u32>>, Vec<Option<PrefetchHandle>>)> {
        let mut g = self
            .engram_lookahead
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let la = g.as_mut()?;
        let cur = la.chunks.get_mut(la.cursor)?;
        if cur.start != start
            || cur.end != start + ids.len()
            || la.prompt.len() < cur.end
            || la.prompt[cur.start..cur.end] != *ids
        {
            return None;
        }
        let back = self.cfg.engram.max_ngram.saturating_sub(1);
        let lo = start.saturating_sub(back);
        if history.len() < start || la.prompt[lo..start] != history[lo..start] {
            return None;
        }
        let layer_ids = std::mem::take(&mut cur.layer_ids);
        let handles = std::mem::take(&mut cur.handles);
        la.cursor += 1;
        Some((layer_ids, handles))
    }

    fn prefetch_next_engram_layer(&self, e: usize) {
        let next_req = {
            let g = self
                .engram_lookahead
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            g.as_ref().and_then(|la| {
                // Skip all-masked (image-only) chunks whose `layer_ids[e]` are empty
                // so we never queue SSD reads for masked rows and keep at most one
                // non-empty future chunk in flight.
                let next = la
                    .chunks
                    .get(la.cursor..)?
                    .iter()
                    .find(|c| e < c.layer_ids.len() && !c.layer_ids[e].is_empty())?;
                if e < next.handles.len() && next.handles[e].is_none() {
                    Some((next.start, next.end, next.layer_ids[e].clone()))
                } else {
                    None
                }
            })
        };
        let Some((start, end, ids)) = next_req else {
            return;
        };
        if let Ok(Some(handle)) = self.table.prefetch(e, &ids) {
            let mut g = self
                .engram_lookahead
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(la) = g.as_mut()
                && let Some(chunks) = la.chunks.get_mut(la.cursor..)
                && let Some(next) = chunks.iter_mut().find(|c| c.start == start && c.end == end)
                && e < next.handles.len()
                && next.handles[e].is_none()
            {
                next.handles[e] = Some(handle);
            }
        }
    }

    /// Pre-hashes and asynchronously prefetches all Engram layers for an
    /// upcoming decode wave of `(history, ids)` pairs per owner.
    ///
    /// Pass the returned handle to [`Self::arm_decode_engram`] so the next
    /// matching decode wave reuses these in-flight handles. Returns `Ok(None)`
    /// when `owner_seqs` is empty, any lane has empty `ids`, there are no
    /// Engram layers, or the backing table does not support async prefetch.
    pub fn prefetch_engram_tokens(
        &self,
        owner_seqs: &[(&[u32], &[u32])],
    ) -> Result<Option<DecodeEngramPrefetch>> {
        let n_engram = self.hasher.n_layers();
        let n_cols = self.hasher.n_cols();
        if owner_seqs.is_empty()
            || n_engram == 0
            || n_cols == 0
            || owner_seqs.iter().any(|&(_, ids)| ids.is_empty())
        {
            return Ok(None);
        }
        let back = self.cfg.engram.max_ngram.saturating_sub(1);
        let mut owners = Vec::with_capacity(owner_seqs.len());
        let mut rows = Vec::new();
        for &(history, ids) in owner_seqs {
            if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
                return Err(bad(format!(
                    "token id {id} outside the vocab of {}",
                    self.cfg.vocab_size
                )));
            }
            let k = back.min(history.len());
            owners.push(DecodeOwnerKey {
                start: history.len(),
                history_tail: history[history.len() - k..].to_vec(),
                ids: ids.to_vec(),
            });
            rows.extend(call_engram_rows(&self.hasher, back, history, ids)?);
        }
        let mut handles = Vec::with_capacity(n_engram);
        for e in 0..n_engram {
            handles.push(self.table.prefetch(e, &self.hasher.layer_ids(&rows, e)?)?);
        }
        if handles.iter().all(Option::is_none) {
            return Ok(None);
        }
        Ok(Some(DecodeEngramPrefetch {
            owners,
            rows,
            handles,
        }))
    }

    /// Pre-warms the Engram LRU cache for each lane's anchor token
    /// `(history, anchor)` across all Engram layers (e.g. while a drafter runs
    /// on the GPU). Keep the returned handles alive until the draft pass
    /// finishes so workers populate the LRU cache; dropping them early cancels
    /// any unfinished reads without blocking.
    pub fn warm_engram_anchors(
        &self,
        owner_anchors: &[(&[u32], u32)],
    ) -> Result<Vec<PrefetchHandle>> {
        let n_engram = self.hasher.n_layers();
        let n_cols = self.hasher.n_cols();
        if owner_anchors.is_empty() || n_engram == 0 || n_cols == 0 || !self.table.cache_enabled() {
            return Ok(Vec::new());
        }
        let back = self.cfg.engram.max_ngram.saturating_sub(1);
        let mut rows = Vec::new();
        for &(history, anchor) in owner_anchors {
            if anchor as usize >= self.cfg.vocab_size {
                return Err(bad(format!(
                    "token id {anchor} outside the vocab of {}",
                    self.cfg.vocab_size
                )));
            }
            rows.extend(call_engram_rows(&self.hasher, back, history, &[anchor])?);
        }
        let mut handles = Vec::with_capacity(n_engram);
        for e in 0..n_engram {
            if let Some(h) = self.table.prefetch(e, &self.hasher.layer_ids(&rows, e)?)? {
                handles.push(h);
            }
        }
        Ok(handles)
    }

    /// Arms a pre-fetched [`DecodeEngramPrefetch`] for the next matching decode
    /// wave, replacing and cancelling any previously armed prefetch.
    pub fn arm_decode_engram(&self, prefetched: DecodeEngramPrefetch) {
        *self
            .decode_engram_prefetch
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(prefetched);
    }

    /// Clears and cancels any armed decode Engram prefetch.
    pub fn clear_decode_engram(&self) {
        *self
            .decode_engram_prefetch
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    fn take_decode_engram(
        &self,
        owners: &dyn Owners,
        wave: &Wave,
    ) -> Option<(Vec<u32>, Vec<Option<PrefetchHandle>>)> {
        let armed = self
            .decode_engram_prefetch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()?;
        if armed.owners.len() != wave.owners() {
            return None;
        }
        let back = self.cfg.engram.max_ngram.saturating_sub(1);
        for (i, (key, span)) in armed.owners.iter().zip(wave.spans()).enumerate() {
            let hist = owners.history(i);
            let ids = owners.ids(i);
            let k = back.min(hist.len());
            if key.start != span.start
                || key.ids != ids
                || key.history_tail != hist[hist.len() - k..]
            {
                return None;
            }
        }
        Some((armed.rows, armed.handles))
    }

    pub fn cfg(&self) -> &HyV4FlashConfig {
        &self.cfg
    }

    pub fn weights(&self) -> &dyn TrunkWeights {
        self.weights.as_ref()
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub(crate) fn cuda_cache(&self) -> Option<&super::cuda_forward::CudaForwardCache> {
        self.cuda_cache.as_ref()
    }

    pub(crate) fn table(&self) -> &dyn EngramRows {
        self.table.as_ref()
    }

    pub(crate) fn hasher(&self) -> &Hasher {
        &self.hasher
    }

    pub(crate) fn banks(&self) -> &[Arc<KqBank>] {
        &self.banks
    }

    pub(crate) fn take_engram_chunk_cuda(
        &self,
        start: usize,
        ids: &[u32],
        history: &[u32],
    ) -> Option<(Vec<Vec<u32>>, Vec<Option<PrefetchHandle>>)> {
        self.take_engram_chunk(start, ids, history)
    }

    pub(crate) fn prefetch_next_engram_layer_cuda(&self, e: usize) {
        self.prefetch_next_engram_layer(e);
    }

    pub fn bank_is_direct(&self) -> bool {
        !self.banks.is_empty() && self.banks.iter().all(|b| b.is_direct())
    }

    fn decode_prefetch_active(&self) -> bool {
        self.banks.iter().any(|b| {
            !b.is_direct() && b.prefetch() && b.decode_prefetch() && b.staging_layers() >= 2
        })
    }

    /// An empty sequence of at most `cap` positions (the admitted context);
    /// its indexed-layer buffers are made at the first write and kept. A new
    /// conversation reuses a session through `truncate(0)`: a second live
    /// session holds a second set of buffers the admission did not charge.
    pub fn new_session(&self, cap: usize) -> Result<Session> {
        if cap == 0 || cap > self.cfg.context_length {
            return Err(bad(format!(
                "context {cap} outside 1..={}",
                self.cfg.context_length
            )));
        }
        let window_slack = if self.cuda_cache.is_some() {
            super::cache::WINDOW_RING_SLACK
        } else {
            WINDOW_SLACK
        };
        Ok(Session {
            tokens: Vec::new(),
            written: Vec::new(),
            calls: 0,
            cap,
            kpool: self.cfg.indexer.kpool,
            layers: self
                .blocks
                .iter()
                .map(|b| b.new_state_with_slack(cap, window_slack))
                .collect(),
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
        })
    }

    /// Runs `ids` at the end of `sess` as one owner's `kind` rows; see
    /// `step`.
    pub fn forward(
        &self,
        sess: &mut Session,
        ids: &[u32],
        kind: RowKind,
        want: Want,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
    ) -> Result<Output> {
        self.forward_with_topk(sess, ids, kind, want, cancel, trace, None)
    }

    /// `forward` with optional target top-k index capture on selected indexed layers.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_topk(
        &self,
        sess: &mut Session,
        ids: &[u32],
        kind: RowKind,
        want: Want,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
    ) -> Result<Output> {
        self.forward_with_media(
            sess,
            ids,
            kind,
            want,
            cancel,
            trace,
            capture_topk,
            None,
            None,
        )
    }

    /// `forward_with_topk` with optional pre-spliced embeddings and 3D M-RoPE
    /// positions for flat multimodal prefill chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_media(
        &self,
        sess: &mut Session,
        ids: &[u32],
        kind: RowKind,
        want: Want,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
        embeds: Option<&MxArray>,
        positions_3d: Option<&[[i64; 3]]>,
    ) -> Result<Output> {
        let mut owners = [OwnerRows { sess, ids, want }];
        self.step_with_topk_media(
            &mut owners,
            kind,
            cancel,
            trace,
            capture_topk,
            embeds,
            positions_3d,
        )?
        .pop()
        .ok_or_else(|| bad("no output"))
    }

    /// `forward` with the last row's f32 logits `[1, vocab]` only.
    pub fn forward_last(
        &self,
        sess: &mut Session,
        ids: &[u32],
        kind: RowKind,
        cancel: Option<&dyn Fn(usize) -> bool>,
    ) -> Result<MxArray> {
        self.forward(sess, ids, kind, Want::LAST, cancel, None)?
            .logits
            .ok_or_else(|| bad("no logits"))
    }

    /// Runs every owner's ids at the end of its session in one step of
    /// `kind`; a prefill step takes exactly one owner. `cancel(layer)` is
    /// asked before each layer; a cancelled or failed step leaves every
    /// session as it was. One output per owner, in order.
    pub fn step(
        &self,
        owners: &mut [OwnerRows<'_>],
        kind: RowKind,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
    ) -> Result<Vec<Output>> {
        self.step_with_topk(owners, kind, cancel, trace, None)
    }

    /// `step` with optional target top-k index capture on selected indexed layers.
    pub fn step_with_topk(
        &self,
        owners: &mut [OwnerRows<'_>],
        kind: RowKind,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
    ) -> Result<Vec<Output>> {
        self.step_with_topk_media(owners, kind, cancel, trace, capture_topk, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_with_topk_media(
        &self,
        owners: &mut [OwnerRows<'_>],
        kind: RowKind,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
        embeds: Option<&MxArray>,
        positions_3d: Option<&[[i64; 3]]>,
    ) -> Result<Vec<Output>> {
        if owners.iter().any(|o| {
            o.sess.layers.len() != self.blocks.len() || o.sess.kpool != self.cfg.indexer.kpool
        }) {
            return Err(bad("a session belongs to another model"));
        }
        for o in owners.iter() {
            check_room(o)?;
        }
        let spans: Vec<(usize, usize)> = owners
            .iter()
            .map(|o| (o.sess.tokens.len(), o.ids.len()))
            .collect();
        let wave = Wave::new(kind, &spans, None)?;
        let marks: Vec<StepMark> = owners
            .iter()
            .map(|o| o.sess.step_mark(o.ids.len()))
            .collect();
        let use_cuda_fast = owners.len() == 1
            && trace.is_none()
            && capture_topk.is_none()
            && !owners[0].want.topk
            && embeds.is_none()
            && positions_3d.is_none()
            && !owners[0].sess.is_media()
            && owners[0].sess.rope_delta() == 0
            && self.cuda_cache.is_some()
            && super::cuda_forward::cuda_fast_enabled()
            && owners[0].ids.len() <= 65_535
            && owners[0]
                .ids
                .len()
                .saturating_mul(self.cfg.moe.n_used.max(1))
                <= 262_144;
        let out = if use_cuda_fast {
            let o = &mut owners[0];
            super::cuda_forward::forward_trunk_cuda(self, o.sess, o.ids, kind, o.want, cancel)
                .map(|single| vec![single])
        } else {
            self.wave_with_topk(
                &mut FlatOwners {
                    owners: &mut *owners,
                    embeds,
                    positions_3d,
                },
                &wave,
                cancel,
                trace,
                capture_topk,
            )
        };
        match &out {
            Ok(_) => {
                for o in owners.iter_mut() {
                    let sess = &mut *o.sess;
                    sess.calls += 1;
                    sess.written
                        .extend(std::iter::repeat_n(sess.calls, o.ids.len()));
                    sess.tokens.extend_from_slice(o.ids);
                }
            }
            Err(e) => {
                let lost: Vec<String> = owners
                    .iter_mut()
                    .zip(&marks)
                    .filter_map(|(o, m)| o.sess.restore_step(m).err().map(|r| r.reason))
                    .collect();
                if !lost.is_empty() {
                    return Err(bad(format!(
                        "{}; sessions could not be restored: {}",
                        e.reason,
                        lost.join("; ")
                    )));
                }
            }
        }
        out
    }

    /// Runs the rows of `wave` layer by layer, owner `i`'s ids from
    /// `owners.ids(i)` at its span's start, its attention state through
    /// `owners.core`. `cancel(layer)` is asked before each layer. On error
    /// the caller puts every owner's state back; on success the caller
    /// records the owners' new tokens. One output per owner, in order.
    /// A decode wave commits each layer without waiting and syncs only at
    /// its router reads and its head; on return no GPU work of the wave
    /// is in flight and every bank step it planned is settled.
    pub fn wave(
        &self,
        owners: &mut dyn Owners,
        wave: &Wave,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
    ) -> Result<Vec<Output>> {
        self.wave_with_topk(owners, wave, cancel, trace, None)
    }

    /// `wave` with optional target top-k index capture on selected indexed layers.
    pub fn wave_with_topk(
        &self,
        owners: &mut dyn Owners,
        wave: &Wave,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
    ) -> Result<Vec<Output>> {
        self.wave_with_topk_async_head(owners, wave, cancel, trace, capture_topk, false)
    }

    /// `wave_with_topk` that can submit the head + deferred writes non-blockingly
    /// on direct decode waves (`async_head = true`), leaving the single blocking
    /// wait to the caller (e.g., scheduled speculative acceptance). On any error,
    /// drains GPU work synchronously before returning.
    pub(crate) fn wave_with_topk_async_head(
        &self,
        owners: &mut dyn Owners,
        wave: &Wave,
        cancel: Option<&dyn Fn(usize) -> bool>,
        trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
        async_head: bool,
    ) -> Result<Vec<Output>> {
        let scope = DeferScope::enter();
        let out = self.wave_layers(owners, wave, cancel, trace, capture_topk, async_head);
        if out.is_err() {
            crate::array::synchronize();
        }
        // the head eval waited for every gather (each one feeds the final
        // streams); a failed wave was drained above; when `async_head` defers
        // the head sync it only activates in direct mode where `settle_all()`
        // is a no-op.
        for b in &self.banks {
            b.settle_all();
        }
        drop(scope);
        out
    }

    fn wave_layers(
        &self,
        owners: &mut dyn Owners,
        wave: &Wave,
        cancel: Option<&dyn Fn(usize) -> bool>,
        mut trace: Option<&mut Trace>,
        capture_topk: Option<TopkCapture<'_>>,
        async_head: bool,
    ) -> Result<Vec<Output>> {
        self.check_wave(owners, wave)?;
        let total = wave.rows();
        let mut ids = Vec::with_capacity(total);
        let mut keep = Vec::with_capacity(total);
        let mut rows = Vec::new();
        let n_engram = self.hasher.n_layers();
        let mut handles: Vec<Option<PrefetchHandle>> = Vec::with_capacity(n_engram);
        let mut lookahead_layer_ids: Option<Vec<Vec<u32>>> = None;
        let tp = prof_start();
        for i in 0..wave.owners() {
            let call = owners.ids(i);
            keep.extend(keeps(call, self.cfg.engram.pad_token_id));
            ids.extend_from_slice(call);
        }
        let all_keep = keep.iter().all(|&k| k);
        let any_keep = keep.iter().any(|&k| k);
        let n_cols = self.hasher.n_cols();
        let engram_hd = self.cfg.engram.head_dim;
        let mut filtered_kept_ids: Option<Vec<Vec<u32>>> = None;

        let matched_lookahead = if wave.kind() == RowKind::Prefill && wave.owners() == 1 {
            let span = wave.spans()[0];
            if let Some((layer_ids, mut pre_handles)) =
                self.take_engram_chunk(span.start, owners.ids(0), owners.history(0))
            {
                if any_keep {
                    for (e, lids) in layer_ids.iter().enumerate() {
                        let h = match pre_handles.get_mut(e).and_then(Option::take) {
                            Some(h) => Some(h),
                            None if !lids.is_empty() => self.table.prefetch(e, lids)?,
                            None => None,
                        };
                        handles.push(h);
                    }
                    if trace.is_some() {
                        if all_keep {
                            let n_pos = span.rows;
                            rows.reserve(n_pos * n_engram * n_cols);
                            for p in 0..n_pos {
                                for lids in &layer_ids {
                                    let base = p * n_cols;
                                    rows.extend_from_slice(&lids[base..base + n_cols]);
                                }
                            }
                        } else {
                            rows.extend(call_engram_rows(
                                &self.hasher,
                                self.cfg.engram.max_ngram - 1,
                                owners.history(0),
                                owners.ids(0),
                            )?);
                        }
                    }
                    lookahead_layer_ids = Some(layer_ids);
                } else {
                    handles.resize_with(n_engram, || None);
                    if trace.is_some() {
                        rows.extend(call_engram_rows(
                            &self.hasher,
                            self.cfg.engram.max_ngram - 1,
                            owners.history(0),
                            owners.ids(0),
                        )?);
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let matched_decode_prefetch =
            if all_keep && !matched_lookahead && wave.kind() == RowKind::Decode {
                if let Some((pre_rows, pre_handles)) = self.take_decode_engram(owners, wave) {
                    rows = pre_rows;
                    handles = pre_handles;
                    true
                } else {
                    false
                }
            } else {
                false
            };
        if !matched_lookahead && !matched_decode_prefetch {
            if any_keep || trace.is_some() {
                for i in 0..wave.owners() {
                    rows.extend(call_engram_rows(
                        &self.hasher,
                        self.cfg.engram.max_ngram - 1,
                        owners.history(i),
                        owners.ids(i),
                    )?);
                }
            }
            if all_keep {
                for e in 0..n_engram {
                    handles.push(self.table.prefetch(e, &self.hasher.layer_ids(&rows, e)?)?);
                }
            } else if any_keep {
                let mut per_layer = Vec::with_capacity(n_engram);
                for e in 0..n_engram {
                    let all_e = self.hasher.layer_ids(&rows, e)?;
                    let mut kept_e = Vec::with_capacity(all_e.len());
                    for (pos, &k) in keep.iter().enumerate() {
                        if k {
                            let base = pos * n_cols;
                            kept_e.extend_from_slice(&all_e[base..base + n_cols]);
                        }
                    }
                    handles.push(self.table.prefetch(e, &kept_e)?);
                    per_layer.push(kept_e);
                }
                filtered_kept_ids = Some(per_layer);
            } else {
                // Every position in this chunk has `!keep` (e.g., 100% image tokens):
                // skip SSD Engram reads completely and feed zeros (masked out in engram.rs).
                handles.resize_with(n_engram, || None);
            }
        }
        prof_end(Phase::Engram, tp, &[])?;
        if let Some(t) = trace.as_deref_mut() {
            t.engram_rows = rows.clone();
        }
        let w = self.weights.as_ref();
        let (ni, hc, dim) = (total as i64, self.cfg.hc.count as i64, self.cfg.dim as i64);
        let embed_rows = match owners.embeds() {
            Some(emb) => {
                if emb.ndim()? != 2 || emb.shape_at(0)? != ni || emb.shape_at(1)? != dim {
                    return Err(bad(format!(
                        "pre-spliced embeds shape {:?}, need [{ni}, {dim}]",
                        emb.shape()?.as_ref()
                    )));
                }
                if emb.dtype()? == DType::Float32 {
                    emb.clone()
                } else {
                    emb.astype(DType::Float32)?
                }
            }
            None => {
                let tok = MxArray::from_uint32(&ids, &[ni])?;
                w.token_embd().rows(&tok)?.astype(DType::Float32)?
            }
        };
        let mut carry = HcCarry::Streams(
            embed_rows
                .reshape(&[ni, 1, dim])?
                .broadcast_to(&[ni, hc, dim])?,
        );
        let direct = self.bank_is_direct();
        if direct && wave.kind() == RowKind::Decode {
            let mut from_prefill = false;
            let mut stale = false;
            for b in &self.banks {
                from_prefill |= b.take_prefill_ran();
                stale |= b.residency_stale(Duration::from_secs(1));
            }
            if from_prefill {
                crate::array::clear_cache();
            }
            if from_prefill || stale {
                for b in &self.banks {
                    b.keep_residency_alive();
                }
            }
        }
        let prefill_ahead = !direct
            && wave.kind() == RowKind::Prefill
            && total >= super::block::READ_AHEAD_MIN_ROWS;
        let decode_ahead = !direct
            && wave.kind().is_decode()
            && total <= super::block::DECODE_READ_AHEAD_MAX_ROWS
            && self.decode_prefetch_active();
        let keep_out = trace.as_deref().is_some_and(|t| t.keep_out);
        let mut pending_trace_out = false;
        let wave_pos_3d_arr;
        let wave_pos_1d_arr;
        let wave_rope_pos = if let Some(pos3d) = owners.positions_3d() {
            if pos3d.len() != total {
                return Err(bad(format!(
                    "wave 3D positions len {} != {total} rows",
                    pos3d.len()
                )));
            }
            wave_pos_3d_arr = super::ops::rope_positions_3d_f32(pos3d)?;
            super::ops::RopePos::ThreeD {
                pos: &wave_pos_3d_arr,
                sections: self.cfg.rope_sections,
            }
        } else {
            let shifted = wave.positions_with_deltas(|i| owners.rope_delta(i))?;
            wave_pos_1d_arr = rope_positions_f32(&shifted)?;
            super::ops::RopePos::OneD(&wave_pos_1d_arr)
        };
        let n_owners = wave.owners();
        let mut captured: Vec<Vec<(usize, MxArray)>> = vec![Vec::new(); n_owners];
        for (l, blk) in self.blocks.iter().enumerate() {
            if cancel.is_some_and(|c| c(l)) {
                return Err(bad(format!("cancelled before layer {l}")));
            }
            let table_rows = match blk.engram() {
                Some(e) if !any_keep => {
                    // All-masked chunk (e.g. 100% image tokens): skip SSD reads,
                    // zero-buffer allocation, CPU->GPU upload, and Engram projection,
                    // while still advancing lookahead prefetch for the next text chunk.
                    if matched_lookahead {
                        self.prefetch_next_engram_layer(e);
                    }
                    Some(Vec::new())
                }
                Some(e) => {
                    let tp = prof_start();
                    let r = if !all_keep {
                        let fetched = match handles.get_mut(e).and_then(Option::take) {
                            Some(h) => self.table.take_prefetched(h)?,
                            None => {
                                let lids = filtered_kept_ids
                                    .as_ref()
                                    .or(lookahead_layer_ids.as_ref())
                                    .and_then(|v| v.get(e))
                                    .ok_or_else(|| bad("missing filtered engram layer ids"))?;
                                self.table.rows(e, lids)?
                            }
                        };
                        let stride = n_cols * engram_hd;
                        let mut full = vec![0.0f32; total * stride];
                        let mut src = 0usize;
                        for (pos, &k) in keep.iter().enumerate() {
                            if k {
                                let dst = pos * stride;
                                full[dst..dst + stride]
                                    .copy_from_slice(&fetched[src..src + stride]);
                                src += stride;
                            }
                        }
                        full
                    } else {
                        match handles.get_mut(e).and_then(Option::take) {
                            Some(h) => {
                                if wave.kind() == RowKind::Decode && !h.is_ready() {
                                    match &carry {
                                        HcCarry::Streams(y) => {
                                            MxArray::flush_graph_barrier_with_context(
                                                &[y],
                                                "hy_v4_flash engram wait carry",
                                            )?;
                                        }
                                        HcCarry::Pending { y, res, post, .. } => {
                                            MxArray::flush_graph_barrier_with_context(
                                                &[y, res, post],
                                                "hy_v4_flash engram wait carry",
                                            )?;
                                        }
                                    }
                                }
                                self.table.take_prefetched(h)?
                            }
                            None => match lookahead_layer_ids.as_ref().and_then(|v| v.get(e)) {
                                Some(lids) => self.table.rows(e, lids)?,
                                None => self.table.rows(e, &self.hasher.layer_ids(&rows, e)?)?,
                            },
                        }
                    };
                    prof_end(Phase::Engram, tp, &[])?;
                    if matched_lookahead {
                        self.prefetch_next_engram_layer(e);
                    }
                    Some(r)
                }
                None => None,
            };
            let engram = table_rows.as_deref().map(|r| EngramIn {
                rows: r,
                keep: &keep,
            });
            #[cfg(test)]
            if let Some(Some(xi)) = trace.as_deref().and_then(|t| t.inputs.get(l)) {
                let injected = xi.clone();
                if pending_trace_out {
                    let prev_x = carry.into_streams(self.cfg.norm_eps)?;
                    if let Some(t) = trace.as_deref_mut() {
                        t.out.push(prev_x);
                    }
                    pending_trace_out = false;
                }
                carry = HcCarry::Streams(injected);
            }
            let need_routes = trace.is_some();
            let next = ((prefill_ahead || decode_ahead) && l + 1 < self.blocks.len())
                .then(|| (&self.blocks[l + 1], &w.layers()[l + 1]));
            let mut prev_out_slot = None;
            let cap_here = capture_topk.filter(|c| c.layers.contains(&l));
            let mut layer_topk: Vec<Option<MxArray>> = if cap_here.is_some() {
                vec![None; n_owners]
            } else {
                Vec::new()
            };
            let topk_sink = cap_here.map(|c| (layer_topk.as_mut_slice(), c.last_row_only));
            let (next_carry, routes) = blk.forward_carry_with_rope_pos(
                &w.layers()[l],
                carry,
                wave,
                Some(wave_rope_pos),
                owners,
                engram,
                next,
                need_routes,
                pending_trace_out.then_some(&mut prev_out_slot),
                topk_sink,
            )?;
            if cap_here.is_some() {
                for (i, slot) in layer_topk.into_iter().enumerate() {
                    if let Some(arr) = slot {
                        captured[i].push((l, arr));
                    }
                }
            }
            if pending_trace_out {
                if let (Some(t), Some(prev_x)) = (trace.as_deref_mut(), prev_out_slot) {
                    t.out.push(prev_x);
                }
                pending_trace_out = false;
            }
            match wave.kind() {
                RowKind::Prefill if !direct => {
                    match &next_carry {
                        HcCarry::Streams(y) => super::stats::eval(&[y], "hy_v4_flash layer")?,
                        HcCarry::Pending { y, res, post, .. } => {
                            super::stats::eval(&[y, res, post], "hy_v4_flash layer")?
                        }
                    }
                    for b in &self.banks {
                        b.settle_all();
                    }
                }
                RowKind::Prefill | RowKind::Decode => {
                    // Flush direct decode at layer 1 (L0 dense + L1 MoE, both
                    // without Engram) to wake the idle GPU immediately after
                    // propose_batch, then every 8 layers (8, 16, 24, 32) so
                    // Metal stays continuously fed without startup stall. For
                    // large prefill chunks (> 2048 rows), flush every layer so
                    // peak Metal scratch stays bounded to one layer.
                    let flush = if !direct {
                        true
                    } else if wave.kind() == RowKind::Decode {
                        matches!(l, 1 | 8 | 16 | 24 | 32)
                    } else if total > 2048 {
                        true
                    } else {
                        l >= 2 && (l - 2).is_multiple_of(3)
                    };
                    if flush {
                        match &next_carry {
                            HcCarry::Streams(y) => {
                                MxArray::flush_graph_barrier_with_context(
                                    &[y],
                                    "hy_v4_flash layer async",
                                )?;
                            }
                            HcCarry::Pending { y, res, post, .. } => {
                                MxArray::flush_graph_barrier_with_context(
                                    &[y, res, post],
                                    "hy_v4_flash layer async",
                                )?;
                            }
                        }
                        if direct && wave.kind() == RowKind::Prefill {
                            super::stats::async_flush("hy_v4_flash prefill deferred")?;
                        }
                    }
                }
            }
            carry = next_carry;
            if let Some(t) = trace.as_deref_mut() {
                t.routes.push(routes);
                if keep_out {
                    match &carry {
                        HcCarry::Streams(y) => t.out.push(y.clone()),
                        HcCarry::Pending { .. } => pending_trace_out = true,
                    }
                }
            }
        }
        if direct && wave.kind() == RowKind::Prefill {
            for b in &self.banks {
                b.mark_prefill_wave();
                b.keep_residency_alive();
            }
        }
        if pending_trace_out {
            let x_last = carry.into_streams(self.cfg.norm_eps)?;
            if let Some(t) = trace {
                t.out.push(x_last.clone());
            }
            carry = HcCarry::Streams(x_last);
        }
        let defer_head_sync =
            async_head && direct && wave.kind().is_decode() && !super::stats::profiling();
        let tp = prof_start();
        let outs = self.heads_carry(carry, owners, wave, captured, defer_head_sync)?;
        prof_end(Phase::Head, tp, &[])?;
        if direct
            && wave.kind() == RowKind::Prefill
            && (0..wave.owners()).any(|i| owners.want(i).logits != Logits::None)
        {
            crate::array::clear_cache();
        }
        Ok(outs)
    }

    /// Refuses a wave whose owners do not match it: count, rows, starts
    /// (each owner's history is as long as its start) and vocab ids.
    fn check_wave(&self, owners: &dyn Owners, wave: &Wave) -> Result<()> {
        if owners.count() != wave.owners() {
            return Err(bad(format!(
                "{} owners for a wave of {}",
                owners.count(),
                wave.owners()
            )));
        }
        for (i, s) in wave.spans().iter().enumerate() {
            let (ids, history) = (owners.ids(i), owners.history(i));
            if ids.len() != s.rows || history.len() != s.start {
                return Err(bad(format!(
                    "owner {i}: {} ids after {} tokens for {} rows at {}",
                    ids.len(),
                    history.len(),
                    s.rows,
                    s.start
                )));
            }
            if let Some(id) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
                return Err(bad(format!(
                    "token id {id} outside the vocab of {}",
                    self.cfg.vocab_size
                )));
            }
        }
        Ok(())
    }

    /// `rms(hc_head(x))·output_norm` of the streams `x [r, hc, d]`.
    fn trunk_out(&self, x: &MxArray) -> Result<MxArray> {
        let w = self.weights.as_ref();
        let eps = self.cfg.norm_eps;
        hc_head_norm(x, w.output_hc(), w.output_norm(), eps, self.cfg.hc.eps)
    }

    /// `trunk_out` as `Op::TrunkOut` groups for `kind`.
    fn trunk_rows(&self, x: &MxArray, kind: RowKind) -> Result<MxArray> {
        match group(Op::TrunkOut, kind) {
            Group::Row => per_row(x, |r| self.trunk_out(r)),
            Group::Fused | Group::Owner => self.trunk_out(x),
        }
    }

    /// `rms(hc_head(x))·output_norm` directly from `carry` (fuses the final
    /// `post_norm + hc_post_identity + hc_head + output_norm` when `Pending`).
    fn trunk_out_carry(&self, carry: &HcCarry) -> Result<MxArray> {
        let w = self.weights.as_ref();
        let eps = self.cfg.norm_eps;
        match carry {
            HcCarry::Streams(x) => self.trunk_out(x),
            HcCarry::Pending {
                y,
                res,
                post,
                post_norm,
            } => hc_bridge_head(
                y,
                res,
                post,
                post_norm,
                w.output_hc(),
                Some(w.output_norm()),
                eps,
                self.cfg.hc.eps,
            ),
        }
    }

    /// Slices rows `lo..hi` of `carry` before applying `trunk_out_carry`.
    fn trunk_out_carry_slice(&self, carry: &HcCarry, lo: i64, hi: i64) -> Result<MxArray> {
        let w = self.weights.as_ref();
        let eps = self.cfg.norm_eps;
        match carry {
            HcCarry::Streams(x) => {
                let (hc, d) = (x.shape_at(1)?, x.shape_at(2)?);
                let sub = x.slice(&[lo, 0, 0], &[hi, hc, d])?;
                self.trunk_out(&sub)
            }
            HcCarry::Pending {
                y,
                res,
                post,
                post_norm,
            } => {
                let (hc, d) = (res.shape_at(1)?, res.shape_at(2)?);
                let ys = y.slice(&[lo, 0], &[hi, d])?;
                let rs = res.slice(&[lo, 0, 0], &[hi, hc, d])?;
                let ps = post.slice(&[lo, 0], &[hi, hc])?;
                hc_bridge_head(
                    &ys,
                    &rs,
                    &ps,
                    post_norm,
                    w.output_hc(),
                    Some(w.output_norm()),
                    eps,
                    self.cfg.hc.eps,
                )
            }
        }
    }

    /// Every owner's outputs from `carry`, evaluated together with the trunk
    /// output and what `stats::defer` holds.
    fn heads_carry(
        &self,
        carry: HcCarry,
        owners: &dyn Owners,
        wave: &Wave,
        mut captured: Vec<Vec<(usize, MxArray)>>,
        defer_head_sync: bool,
    ) -> Result<Vec<Output>> {
        let kind = wave.kind();
        let n_owners = wave.owners();
        let any_wanted = (0..n_owners).any(|i| {
            let want = owners.want(i);
            want.hidden || want.logits != Logits::None
        });
        if !any_wanted {
            let anchor = match &carry {
                HcCarry::Streams(x) => x,
                HcCarry::Pending { y, .. } => y,
            };
            let outs: Vec<Output> = captured
                .into_iter()
                .map(|topk| Output {
                    logits: None,
                    hidden: None,
                    topk,
                })
                .collect();
            let live: Vec<&MxArray> = std::iter::once(anchor)
                .chain(outs.iter().flat_map(|o| o.topk.iter().map(|(_, a)| a)))
                .collect();
            if defer_head_sync {
                super::stats::async_eval(&live, "hy_v4_flash head async")?;
            } else {
                super::stats::eval(&live, "hy_v4_flash head")?;
            }
            return Ok(outs);
        }

        // Fast path for single-owner prefill needing only the final row's logits:
        // avoid computing hc_head + output_norm on the other S-1 rows.
        if n_owners == 1
            && !owners.want(0).hidden
            && owners.want(0).logits == Logits::Last
            && wave.rows() > 1
        {
            let last = (wave.rows() - 1) as i64;
            let h = self.trunk_out_carry_slice(&carry, last, last + 1)?;
            let mut outs = vec![Output {
                logits: None,
                hidden: None,
                topk: captured.pop().unwrap_or_default(),
            }];
            let anchor = match &carry {
                HcCarry::Streams(x) => x,
                HcCarry::Pending { y, .. } => y,
            };
            self.eval_head_logits(
                anchor,
                &mut outs,
                vec![h],
                &[(0, 0, 1)],
                owners,
                wave,
                defer_head_sync,
            )?;
            return Ok(outs);
        }

        let all_trunk = match group(Op::TrunkOut, kind) {
            Group::Row => {
                let x = carry.into_streams(self.cfg.norm_eps)?;
                let h = self.trunk_rows(&x, kind)?;
                return self.heads_from_trunk(&x, &h, owners, wave, captured, defer_head_sync);
            }
            Group::Fused | Group::Owner => self.trunk_out_carry(&carry)?,
        };

        let mut outs = Vec::with_capacity(n_owners);
        let mut logit_hs: Vec<MxArray> = Vec::new();
        let mut logit_spans: Vec<(usize, i64, i64)> = Vec::new();
        let mut row_off = 0i64;
        for (i, topk) in captured.into_iter().enumerate() {
            let want = owners.want(i);
            let span = wave.spans()[i];
            let hidden = if want.hidden {
                Some(wave.owner_rows(&all_trunk, i)?)
            } else {
                None
            };
            let h = match want.logits {
                Logits::None => None,
                Logits::All => Some(match &hidden {
                    Some(h) => h.clone(),
                    None => wave.owner_rows(&all_trunk, i)?,
                }),
                Logits::Last => {
                    let n = span.rows as i64;
                    let h = if let Some(h) = &hidden {
                        if n == 1 {
                            h.clone()
                        } else if kind == RowKind::Decode {
                            h.slice(&[n - 1, 0], &[n, h.shape_at(1)?])?
                        } else {
                            let last = (span.lo + span.rows - 1) as i64;
                            self.trunk_out_carry_slice(&carry, last, last + 1)?
                        }
                    } else if kind == RowKind::Decode || n == 1 {
                        let ho = wave.owner_rows(&all_trunk, i)?;
                        if n == 1 {
                            ho
                        } else {
                            ho.slice(&[n - 1, 0], &[n, ho.shape_at(1)?])?
                        }
                    } else {
                        let last = (span.lo + span.rows - 1) as i64;
                        self.trunk_out_carry_slice(&carry, last, last + 1)?
                    };
                    Some(h)
                }
            };
            if let Some(h) = h {
                let rows = h.shape_at(0)?;
                logit_spans.push((i, row_off, rows));
                row_off += rows;
                logit_hs.push(h);
            }
            outs.push(Output {
                logits: None,
                hidden,
                topk,
            });
        }
        self.eval_head_logits(
            match &carry {
                HcCarry::Streams(x) => x,
                HcCarry::Pending { y, .. } => y,
            },
            &mut outs,
            logit_hs,
            &logit_spans,
            owners,
            wave,
            defer_head_sync,
        )?;
        Ok(outs)
    }

    fn heads_from_trunk(
        &self,
        anchor: &MxArray,
        all_trunk: &MxArray,
        owners: &dyn Owners,
        wave: &Wave,
        captured: Vec<Vec<(usize, MxArray)>>,
        defer_head_sync: bool,
    ) -> Result<Vec<Output>> {
        let n_owners = wave.owners();
        let mut outs = Vec::with_capacity(n_owners);
        let mut logit_hs: Vec<MxArray> = Vec::new();
        let mut logit_spans: Vec<(usize, i64, i64)> = Vec::new();
        let mut row_off = 0i64;
        for (i, topk) in captured.into_iter().enumerate() {
            let want = owners.want(i);
            let ho = wave.owner_rows(all_trunk, i)?;
            let hidden = want.hidden.then(|| ho.clone());
            let h = match want.logits {
                Logits::None => None,
                Logits::All => Some(ho),
                Logits::Last => {
                    let n = ho.shape_at(0)?;
                    Some(if n == 1 {
                        ho
                    } else {
                        ho.slice(&[n - 1, 0], &[n, ho.shape_at(1)?])?
                    })
                }
            };
            if let Some(h) = h {
                let rows = h.shape_at(0)?;
                logit_spans.push((i, row_off, rows));
                row_off += rows;
                logit_hs.push(h);
            }
            outs.push(Output {
                logits: None,
                hidden,
                topk,
            });
        }
        self.eval_head_logits(
            anchor,
            &mut outs,
            logit_hs,
            &logit_spans,
            owners,
            wave,
            defer_head_sync,
        )?;
        Ok(outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_head_logits(
        &self,
        anchor: &MxArray,
        outs: &mut [Output],
        mut logit_hs: Vec<MxArray>,
        logit_spans: &[(usize, i64, i64)],
        owners: &dyn Owners,
        wave: &Wave,
        defer_head_sync: bool,
    ) -> Result<()> {
        let kind = wave.kind();
        let n_owners = wave.owners();
        if !logit_hs.is_empty() {
            let head = self.weights.output();
            let all_h = if logit_hs.len() == 1 {
                logit_hs.swap_remove(0)
            } else {
                MxArray::concatenate_many(logit_hs.iter().collect(), Some(0))?
            };
            let all_logits = if group(Op::VocabHead, kind) != Group::Row
                && kind == RowKind::Prefill
                && n_owners == 1
                && owners.want(0).logits == Logits::All
            {
                head_logits(&all_h, head)?
            } else {
                head_rows_for(&all_h, head, kind)?
            };
            if logit_spans.len() == 1 {
                outs[logit_spans[0].0].logits = Some(all_logits);
            } else {
                let vocab = all_logits.shape_at(1)?;
                for &(owner, lo, rows) in logit_spans {
                    outs[owner].logits = Some(all_logits.slice(&[lo, 0], &[lo + rows, vocab])?);
                }
            }
        }
        let live: Vec<&MxArray> = std::iter::once(anchor)
            .chain(outs.iter().flat_map(|o| {
                o.logits
                    .iter()
                    .chain(o.hidden.iter())
                    .chain(o.topk.iter().map(|(_, a)| a))
            }))
            .collect();
        if defer_head_sync {
            super::stats::async_eval(&live, "hy_v4_flash head async")?;
        } else {
            super::stats::eval(&live, "hy_v4_flash head")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use super::super::f8::is_nan_code;
    use super::super::rows::F8Table;
    use super::super::scan::Located;
    use super::super::test_support::{
        Rng, TINY_CLASSES, TINY_CTX, TINY_V, Temp, TinyWeightsOpts, bank_fixture, read_bits,
        tiny_cfg, tiny_weights_opts,
    };
    use super::*;
    use crate::moe_stream::io::ShardSet;
    use crate::utils::gguf::{GgufTensorInfo, GgufTensorType};

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum SpyEv {
        Prefetch(usize, usize),
        Take,
        SyncRows(usize),
    }

    struct SpyTable {
        inner: Arc<F8Table>,
        events: Arc<Mutex<Vec<SpyEv>>>,
    }

    impl EngramRows for SpyTable {
        fn rows(&self, layer: usize, ids: &[u32]) -> Result<Vec<f32>> {
            self.events.lock().unwrap().push(SpyEv::SyncRows(layer));
            self.inner.rows(layer, ids)
        }

        fn prefetch(&self, layer: usize, ids: &[u32]) -> Result<Option<PrefetchHandle>> {
            self.events
                .lock()
                .unwrap()
                .push(SpyEv::Prefetch(layer, ids.len()));
            self.inner.prefetch(layer, ids)
        }

        fn take_prefetched(&self, handle: PrefetchHandle) -> Result<Vec<f32>> {
            self.events.lock().unwrap().push(SpyEv::Take);
            self.inner.take_prefetched(handle)
        }

        fn cache_enabled(&self) -> bool {
            self.inner.cache_enabled()
        }
    }

    struct DecodeTestRig {
        _bank_dir: Temp,
        _table_dir: Temp,
        bank: Arc<KqBank>,
        shards: Arc<ShardSet>,
        table: Arc<F8Table>,
        events: Arc<Mutex<Vec<SpyEv>>>,
        model: Model,
    }

    impl Drop for DecodeTestRig {
        fn drop(&mut self) {
            let _ = self.bank.end_turn();
        }
    }

    fn decode_rig(seed: u64, cache_rows: usize) -> DecodeTestRig {
        let cfg = tiny_cfg();
        let (bank, _, bank_dir, _) = bank_fixture(&cfg.moe, &TINY_CLASSES, [4, 4], 0, seed);
        let head_dim = cfg.engram.head_dim;
        let total_rows = cfg
            .engram
            .head_offsets
            .iter()
            .zip(&cfg.engram.head_vocab_sizes)
            .map(|(&o, &n)| o + n)
            .max()
            .unwrap();
        let raw_f8: Vec<u8> = Rng::new(seed + 17)
            .bytes(total_rows as usize * head_dim)
            .into_iter()
            .map(|b| if is_nan_code(b) { b ^ 1 } else { b })
            .collect();
        let table_dir = Temp::new("decode-engram");
        let path = table_dir.write("engram.bin", &raw_f8);
        let loc = Located {
            shard: 0,
            data_offset: 0,
            info: GgufTensorInfo {
                name: "per_layer_token_embd.weight".into(),
                n_dims: 2,
                dims: vec![head_dim as u64, total_rows],
                tensor_type: GgufTensorType::MXFP8,
                offset: 0,
            },
        };
        let shards = Arc::new(ShardSet::open(&[path.as_path()]).unwrap());
        let table = Arc::new(
            F8Table::open_with_options(Arc::clone(&shards), 0, &loc, &cfg.engram, 4, cache_rows)
                .unwrap(),
        );
        let events = Arc::new(Mutex::new(Vec::new()));
        let b = Arc::clone(&bank);
        let opts = TinyWeightsOpts {
            seed: seed + 3,
            ..Default::default()
        };
        let model = Model::new(
            cfg.clone(),
            Box::new(tiny_weights_opts(&cfg, opts)),
            move |_| Ok(ExpertSource::Bank(Arc::clone(&b))),
            Box::new(SpyTable {
                inner: Arc::clone(&table),
                events: Arc::clone(&events),
            }),
        )
        .unwrap();
        DecodeTestRig {
            _bank_dir: bank_dir,
            _table_dir: table_dir,
            bank,
            shards,
            table,
            events,
            model,
        }
    }

    fn prefilled(model: &Model, ids: &[u32]) -> Session {
        let mut s = model.new_session(TINY_CTX).unwrap();
        model
            .forward(&mut s, ids, RowKind::Prefill, Want::STATE, None, None)
            .unwrap();
        s
    }

    #[test]
    fn arm_decode_engram_hit_reuses_handles_and_matches_unarmed_bitwise() {
        let rig = decode_rig(41, 0);
        let p0 = Rng::new(1).ids(10, TINY_V);
        let p1 = Rng::new(2).ids(14, TINY_V);
        let d0: &[u32] = &[7, 13];
        let d1: &[u32] = &[21];

        // Reference unarmed decode wave.
        let mut r0 = prefilled(&rig.model, &p0);
        let mut r1 = prefilled(&rig.model, &p1);
        let mut ref_trace = Trace::default();
        let ref_outs = {
            let mut owners = [
                OwnerRows {
                    sess: &mut r0,
                    ids: d0,
                    want: Want::ALL,
                },
                OwnerRows {
                    sess: &mut r1,
                    ids: d1,
                    want: Want::ALL,
                },
            ];
            rig.model
                .step(&mut owners, RowKind::Decode, None, Some(&mut ref_trace))
                .unwrap()
        };

        // Armed decode wave: prefetch_engram_tokens -> arm_decode_engram -> step.
        let mut s0 = prefilled(&rig.model, &p0);
        let mut s1 = prefilled(&rig.model, &p1);
        rig.events.lock().unwrap().clear();

        let pre = rig
            .model
            .prefetch_engram_tokens(&[(s0.tokens(), d0), (s1.tokens(), d1)])
            .unwrap()
            .expect("F8Table supports async prefetch");
        let n_engram = rig.model.hasher.n_layers();
        let n_cols = rig.model.hasher.n_cols();
        let want_prefetches: Vec<SpyEv> = (0..n_engram)
            .map(|e| SpyEv::Prefetch(e, (d0.len() + d1.len()) * n_cols))
            .collect();
        assert_eq!(*rig.events.lock().unwrap(), want_prefetches);

        rig.model.arm_decode_engram(pre);
        let mut armed_trace = Trace::default();
        let armed_outs = {
            let mut owners = [
                OwnerRows {
                    sess: &mut s0,
                    ids: d0,
                    want: Want::ALL,
                },
                OwnerRows {
                    sess: &mut s1,
                    ids: d1,
                    want: Want::ALL,
                },
            ];
            rig.model
                .step(&mut owners, RowKind::Decode, None, Some(&mut armed_trace))
                .unwrap()
        };

        // Zero additional Prefetch or SyncRows calls inside wave_layers.
        let mut expected_events = want_prefetches;
        expected_events.extend(std::iter::repeat_n(SpyEv::Take, n_engram));
        assert_eq!(*rig.events.lock().unwrap(), expected_events);
        assert_eq!(armed_trace.engram_rows, ref_trace.engram_rows);
        for (a, r) in armed_outs.iter().zip(&ref_outs) {
            assert_eq!(
                read_bits(a.logits.as_ref().unwrap()),
                read_bits(r.logits.as_ref().unwrap())
            );
        }
        assert!(
            rig.model.decode_engram_prefetch.lock().unwrap().is_none(),
            "armed prefetch must be consumed one-shot"
        );
    }

    #[test]
    fn arm_decode_engram_mismatch_drops_and_falls_back_cleanly() {
        let rig = decode_rig(59, 0);
        let p0 = Rng::new(11).ids(12, TINY_V);
        let p1 = Rng::new(12).ids(12, TINY_V);
        let actual_ids: &[u32] = &[9, 17];

        // Reference wave for actual_ids on p0.
        let mut s_ref = prefilled(&rig.model, &p0);
        let ref_bits = read_bits(
            rig.model
                .forward(
                    &mut s_ref,
                    actual_ids,
                    RowKind::Decode,
                    Want::ALL,
                    None,
                    None,
                )
                .unwrap()
                .logits
                .as_ref()
                .unwrap(),
        );

        let n_engram = rig.model.hasher.n_layers();
        let n_cols = rig.model.hasher.n_cols();

        // Case 1: token ids mismatch.
        let mut s1 = prefilled(&rig.model, &p0);
        rig.events.lock().unwrap().clear();
        let bad_ids = rig
            .model
            .prefetch_engram_tokens(&[(s1.tokens(), &[5, 6])])
            .unwrap()
            .unwrap();
        rig.model.arm_decode_engram(bad_ids);
        let out1 = rig
            .model
            .forward(&mut s1, actual_ids, RowKind::Decode, Want::ALL, None, None)
            .unwrap();
        assert_eq!(read_bits(out1.logits.as_ref().unwrap()), ref_bits);
        // Must have fallen back to fresh prefetch (2x n_engram prefetches: armed + fallback).
        let prefetches = rig
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|ev| matches!(ev, SpyEv::Prefetch(_, n) if *n == 2 * n_cols))
            .count();
        assert_eq!(prefetches, 2 * n_engram);
        assert!(rig.model.decode_engram_prefetch.lock().unwrap().is_none());

        // Case 2: owner count mismatch.
        let mut s2 = prefilled(&rig.model, &p0);
        let wrong_owners = rig
            .model
            .prefetch_engram_tokens(&[(s2.tokens(), actual_ids), (&p1, &[3])])
            .unwrap()
            .unwrap();
        rig.model.arm_decode_engram(wrong_owners);
        let out2 = rig
            .model
            .forward(&mut s2, actual_ids, RowKind::Decode, Want::ALL, None, None)
            .unwrap();
        assert_eq!(read_bits(out2.logits.as_ref().unwrap()), ref_bits);
        assert!(rig.model.decode_engram_prefetch.lock().unwrap().is_none());

        // Case 3: same history length but different history tail.
        let mut altered_hist = p0.clone();
        *altered_hist.last_mut().unwrap() = (altered_hist.last().unwrap() + 1) % TINY_V as u32;
        let mut s3 = prefilled(&rig.model, &p0);
        let wrong_hist = rig
            .model
            .prefetch_engram_tokens(&[(&altered_hist, actual_ids)])
            .unwrap()
            .unwrap();
        rig.model.arm_decode_engram(wrong_hist);
        let out3 = rig
            .model
            .forward(&mut s3, actual_ids, RowKind::Decode, Want::ALL, None, None)
            .unwrap();
        assert_eq!(read_bits(out3.logits.as_ref().unwrap()), ref_bits);

        // Case 4: different span start length.
        let mut s4 = prefilled(&rig.model, &p0);
        let wrong_start = rig
            .model
            .prefetch_engram_tokens(&[(&p0[..p0.len() - 1], actual_ids)])
            .unwrap()
            .unwrap();
        rig.model.arm_decode_engram(wrong_start);
        let out4 = rig
            .model
            .forward(&mut s4, actual_ids, RowKind::Decode, Want::ALL, None, None)
            .unwrap();
        assert_eq!(read_bits(out4.logits.as_ref().unwrap()), ref_bits);
    }

    #[test]
    fn warm_engram_anchors_populates_lru_cache_for_subsequent_prefetch() {
        let rig = decode_rig(71, 256);
        let p0 = Rng::new(21).ids(10, TINY_V);
        let p1 = Rng::new(22).ids(12, TINY_V);
        let (a0, a1) = (5u32, 19u32);

        assert_eq!(rig.table.cache_stats(), (0, 0));
        let warm = rig
            .model
            .warm_engram_anchors(&[(&p0, a0), (&p1, a1)])
            .unwrap();
        assert_eq!(warm.len(), rig.model.hasher.n_layers());

        // Wait until worker pool finishes caching all anchor rows, then drop without wait().
        let deadline = Instant::now() + Duration::from_secs(5);
        while !warm.iter().all(PrefetchHandle::is_ready) {
            assert!(Instant::now() < deadline, "anchor warm timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (_, misses_after_warm) = rig.table.cache_stats();
        assert!(misses_after_warm > 0);
        drop(warm);

        // Full verify prefetch with the same anchors + new drafts hits cache for all anchor rows.
        let pre = rig
            .model
            .prefetch_engram_tokens(&[(&p0, &[a0, 31, 42]), (&p1, &[a1, 7, 11])])
            .unwrap()
            .unwrap();
        let (hits_after_full, _) = rig.table.cache_stats();
        assert!(
            hits_after_full >= misses_after_warm,
            "expected anchor rows ({misses_after_warm}) to hit cache, got {hits_after_full}"
        );
        drop(pre);
    }

    #[test]
    fn warm_engram_anchors_skips_io_when_cache_disabled() {
        let rig = decode_rig(72, 0);
        assert!(!rig.table.cache_enabled());
        let p0 = Rng::new(23).ids(10, TINY_V);
        let p1 = Rng::new(24).ids(12, TINY_V);
        let (a0, a1) = (5u32, 19u32);

        rig.events.lock().unwrap().clear();
        let warm = rig
            .model
            .warm_engram_anchors(&[(&p0, a0), (&p1, a1)])
            .unwrap();
        assert!(
            warm.is_empty(),
            "warm_engram_anchors must return no handles when cache is disabled"
        );
        assert!(
            rig.events.lock().unwrap().is_empty(),
            "warm_engram_anchors must issue zero table prefetches/reads when cache is disabled"
        );
        assert_eq!(
            rig.table.read_stats().0,
            0,
            "warm_engram_anchors must read 0 bytes from disk when cache is disabled"
        );
        assert_eq!(rig.table.cache_stats(), (0, 0));
    }

    #[test]
    fn decode_wave_with_pending_engram_flushes_and_matches_ready_bitwise() {
        let rig = decode_rig(83, 0);
        let p0 = Rng::new(31).ids(12, TINY_V);
        let ids: &[u32] = &[11, 23];

        // Ready reference (0 ms delay, pre-waited).
        let mut s_ready = prefilled(&rig.model, &p0);
        let pre = rig
            .model
            .prefetch_engram_tokens(&[(s_ready.tokens(), ids)])
            .unwrap()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pre.is_ready() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        rig.model.arm_decode_engram(pre);
        let want_bits = read_bits(
            rig.model
                .forward(&mut s_ready, ids, RowKind::Decode, Want::ALL, None, None)
                .unwrap()
                .logits
                .as_ref()
                .unwrap(),
        );

        // Delayed SSD reads: `!h.is_ready()` triggers GPU carry async_eval before blocking.
        let mut s_delayed = prefilled(&rig.model, &p0);
        rig.shards.delay_ms.store(25, Ordering::Relaxed);
        let got_bits = read_bits(
            rig.model
                .forward(&mut s_delayed, ids, RowKind::Decode, Want::ALL, None, None)
                .unwrap()
                .logits
                .as_ref()
                .unwrap(),
        );
        rig.shards.delay_ms.store(0, Ordering::Relaxed);
        assert_eq!(got_bits, want_bits);
    }
}
