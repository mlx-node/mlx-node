//! Warm prefix reuse: the cell a sequence keeps outside the KV pool (GDN
//! convolution history, GDN recurrent matrices, PLE history, and on a load
//! with the MTP head the draft history) stored at rows of a prompt's lineage,
//! beside the prefix cache's KV blocks (Splash d8af1054 `StateCache`: a
//! replay point before the generation prompt and rolling checkpoints every
//! 4,096 tokens, docs/internals.md).
//!
//! A pass reads its own rows' K/V at BF16 and every earlier row from the
//! pool, so a prefill's bits depend on where its passes are cut. Every pass
//! end is a pure function of the prompt ([`pass_ends`]): the prefill window
//! from the previous end, cut at the block before every assistant message
//! opening, so a cold prefill of a prompt makes the passes every earlier turn
//! of its conversation made below its replay row. Each KV block's
//! prefix-cache key also binds the tokens and ends of its whole pass (see
//! [`pass_keys`]): two runs share a block only when both ran that same pass
//! over the same tokens, and a key match below a state's row proves the row
//! is an end of the new prompt.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::decoder::GroupLimit;
use crate::array::MxArray;
use crate::disk_tier::plan::planned_checkpoints;
use crate::disk_tier::store::{
    Entry, EntryId, HybridStateStore, Lineage, StateBytes, StoreHit, lineage_bytes,
};
use crate::models::qwen3_5::draft_context::{DRAFT_CONTEXT_GROUP, DraftContextWindow};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

/// Splash `kPrefillCheckpointTokens`.
pub const CHECKPOINT_INTERVAL: usize = 4096;

/// Rows of one KV page: a state sits on a whole block.
pub const BLOCK_ROWS: usize = 32;

/// Maximum explicit structural prefix breakpoints retained per sequence.
pub const MAX_SEQ_PREFIX_BREAKPOINTS: usize = 8;

/// Seconds after the last open turn closes before inactive prefix data is
/// demoted to the model's SSD tier.
const IDLE_DEMOTE_DELAY: Duration = Duration::from_secs(30);

/// Seconds an individual closed owner (and its durable RAM prefix entries)
/// stays idle before per-owner demotion to SSD while sibling turns remain open.
pub const PER_OWNER_IDLE_DEMOTE_DELAY: Duration = Duration::from_secs(10);

/// Rate-limiting interval between per-owner active-demotion checks inside
/// `tick_state_disk` (bypassed when `per_owner_idle_demote_delay_override` is
/// set in tests).
const PER_OWNER_IDLE_DEMOTE_INTERVAL: Duration = Duration::from_secs(1);

/// Cached GDN recurrent matrix for one linear layer: per-32 symmetric INT8
/// codes + BF16 scales (Splash StateCodec, 3.765x smaller), or FP32 fallback
/// for tiny unit fixtures whose key head dimension is not a multiple of 32.
#[derive(Clone)]
pub enum RecurrentCell {
    Int8 { codes: MxArray, scales: MxArray },
    F32(MxArray),
}

impl RecurrentCell {
    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        let (first, second) = match self {
            Self::Int8 { codes, scales } => (Some(codes), Some(scales)),
            Self::F32(array) => (Some(array), None),
        };
        first.into_iter().chain(second)
    }

    pub(super) fn bytes(&self) -> u64 {
        self.arrays().map(|array| array.nbytes() as u64).sum()
    }
}

/// One layer's part of a cell. A full-attention layer keeps only its count
/// of pooled indexer blocks: at a block row no indexer key waits for a
/// block, and the pooled keys live in the KV pages.
pub struct LayerCell {
    pub conv: Option<MxArray>,
    pub recurrent: Option<RecurrentCell>,
    pub ple_conv: Option<MxArray>,
    pub index_blocks: usize,
}

impl LayerCell {
    pub(super) fn clone_handles(&self) -> Self {
        Self {
            conv: self.conv.clone(),
            recurrent: self.recurrent.clone(),
            ple_conv: self.ple_conv.clone(),
            index_blocks: self.index_blocks,
        }
    }

    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        self.conv
            .iter()
            .chain(self.recurrent.iter().flat_map(RecurrentCell::arrays))
            .chain(self.ple_conv.iter())
    }

    pub fn bytes(&self) -> u64 {
        self.conv.as_ref().map_or(0, |a| a.nbytes() as u64)
            + self.recurrent.as_ref().map_or(0, RecurrentCell::bytes)
            + self.ple_conv.as_ref().map_or(0, |a| a.nbytes() as u64)
    }
}

/// Draft rows `[kW, (k + 1)W)` of one draft pass: F32 K and V
/// (`[1, heads, W, dim]`) and the pooled indexer keys (`[W / ratio, dim]`).
/// Immutable, in storage of their own: the states of one lineage share them.
#[derive(Clone)]
pub struct Segment {
    pub keys: MxArray,
    pub values: MxArray,
    pub index: MxArray,
}

/// The MTP owner at a state's row `D`: the draft passes of its first
/// `c = floor((D - 1) / W) * W` rows, the target hidden rows waiting for the
/// next draft pass (`[1, D - 1 - c, width]`, their tokens are the lineage's
/// rows `c + 1 ..= D - 1`), and the seed hidden row of row `D - 1`.
#[derive(Clone)]
pub struct DraftCell {
    pub segments: Vec<Segment>,
    pub waiting: Option<MxArray>,
    pub seed: MxArray,
}

impl DraftCell {
    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        self.segments
            .iter()
            .flat_map(|segment| [&segment.keys, &segment.values, &segment.index])
            .chain(self.waiting.iter())
            .chain(std::iter::once(&self.seed))
    }
}

/// A sequence's state outside the KV pool at one row, with the prefill
/// window of the load that produced it. Its arrays own their storage; a
/// load with the MTP head always carries the draft part for text turns.
pub struct Cell {
    pub grid: usize,
    pub layers: Vec<LayerCell>,
    pub draft: Option<DraftCell>,
    pub is_media: bool,
    pub rope_delta: i64,
    pub media_digests: Vec<super::media::MediaDigest>,
    pub media_prompt_len: usize,
    pub media_splits_image: bool,
}

impl Cell {
    /// Shallow handle clone of the pure-text recurrent layers (omitting native
    /// MTP `draft` segments) for migrating live RAM prefix cells from
    /// `LayerKVPool` into `SsdKvPool`'s `SsdPrefixCellStore`.
    pub(super) fn clone_handles_without_draft(&self) -> Self {
        Self {
            grid: self.grid,
            layers: self.layers.iter().map(LayerCell::clone_handles).collect(),
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        }
    }

    pub fn is_media(&self) -> bool {
        self.is_media
            || !self.media_digests.is_empty()
            || self.rope_delta != 0
            || self.media_prompt_len > 0
            || self.media_splits_image
    }

    pub fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        self.layers
            .iter()
            .flat_map(LayerCell::arrays)
            .chain(self.draft.iter().flat_map(DraftCell::arrays))
    }

    pub(super) fn bytes(&self) -> u64 {
        self.layers.iter().map(LayerCell::bytes).sum::<u64>()
            + self
                .draft
                .iter()
                .flat_map(DraftCell::arrays)
                .map(|array| array.nbytes() as u64)
                .sum::<u64>()
    }
}

impl StateBytes for Cell {
    fn state_bytes(&self) -> u64 {
        self.bytes()
    }
}

/// Host-packed 4-bit [`DraftContextWindow`] snapshot paired with a stored
/// prefix state in [`States`]. Holds the compact quantized ring bytes in host
/// RAM (~2.25 MiB for `H=2048, slots=2048`) so cached prefix states retain
/// DFlash2 context without pinning MLX/Metal GPU buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedDraftWindow {
    bytes: Vec<u8>,
    width: u32,
    slots: u32,
    begin: u32,
    end: u32,
    fusion_fingerprint: [u8; 32],
}

impl PackedDraftWindow {
    /// Snapshot every valid row of `window` into host-packed 4-bit ring bytes,
    /// tagged with the attached DFlash2 model's 32-byte `fusion_fingerprint`.
    /// Returns `Ok(None)` when `window` is empty.
    pub fn from_window(
        window: &DraftContextWindow,
        fusion_fingerprint: [u8; 32],
    ) -> napi::Result<Option<Self>> {
        if window.end() <= window.begin() {
            return Ok(None);
        }
        let expected =
            usize::try_from(DraftContextWindow::bytes(window.width(), window.slots()))
                .map_err(|_| napi::Error::from_reason("draft context window size overflow"))?;
        let bytes = window.host_bytes()?;
        if bytes.len() != expected {
            return Ok(None);
        }
        Ok(Some(Self {
            bytes,
            width: window.width(),
            slots: window.slots(),
            begin: window.begin(),
            end: window.end(),
            fusion_fingerprint,
        }))
    }

    /// Snapshot `[begin, end)` from `window` into a `target_slots`-slot 4-bit
    /// ring buffer, tagged with `fusion_fingerprint`. Returns `Ok(None)` when
    /// the range is empty or out of bounds.
    pub fn from_window_range(
        window: &DraftContextWindow,
        begin: u32,
        end: u32,
        target_slots: u32,
        fusion_fingerprint: [u8; 32],
    ) -> napi::Result<Option<Self>> {
        if begin >= end
            || target_slots == 0
            || end - begin > target_slots
            || begin < window.begin()
            || end > window.end()
        {
            return Ok(None);
        }
        let expected = usize::try_from(DraftContextWindow::bytes(window.width(), target_slots))
            .map_err(|_| napi::Error::from_reason("draft context window size overflow"))?;
        let bytes = window.repack_range_bytes(begin, end, target_slots)?;
        if bytes.len() != expected {
            return Ok(None);
        }
        Ok(Some(Self {
            bytes,
            width: window.width(),
            slots: target_slots,
            begin,
            end,
            fusion_fingerprint,
        }))
    }

    /// Validate and wrap raw 4-bit ring bytes decoded from disk.
    pub fn from_raw(
        width: u32,
        slots: u32,
        begin: u32,
        end: u32,
        fusion_fingerprint: [u8; 32],
        bytes: Vec<u8>,
    ) -> Option<Self> {
        if width == 0
            || !width.is_multiple_of(DRAFT_CONTEXT_GROUP)
            || slots == 0
            || begin >= end
            || end - begin > slots
            || bytes.len() as u64 != DraftContextWindow::bytes(width, slots)
        {
            return None;
        }
        Some(Self {
            bytes,
            width,
            slots,
            begin,
            end,
            fusion_fingerprint,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    pub fn begin(&self) -> u32 {
        self.begin
    }

    pub fn end(&self) -> u32 {
        self.end
    }

    pub fn fusion_fingerprint(&self) -> &[u8; 32] {
        &self.fusion_fingerprint
    }

    pub fn valid_len(&self) -> u32 {
        self.end.saturating_sub(self.begin)
    }

    pub fn nbytes(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Whether this packed window's geometry matches `config`.
    pub fn matches_draft(&self, config: &crate::models::qwen3_5::dflash2::DFlash2Config) -> bool {
        self.width as usize == config.hidden_size
            && self.slots > 0
            && self.begin < self.end
            && self.end - self.begin <= self.slots
            && self.bytes.len() as u64 == DraftContextWindow::bytes(self.width, self.slots)
    }

    /// Whether both geometry and DFlash2 fusion weights match `config` and
    /// `fusion_fingerprint`.
    pub fn matches_draft_with_fingerprint(
        &self,
        config: &crate::models::qwen3_5::dflash2::DFlash2Config,
        fusion_fingerprint: &[u8; 32],
    ) -> bool {
        self.matches_draft(config) && &self.fusion_fingerprint == fusion_fingerprint
    }

    /// Upload these host-packed bytes into a live [`DraftContextWindow`].
    pub fn to_window(&self) -> napi::Result<DraftContextWindow> {
        let mut window = DraftContextWindow::new(self.width, self.slots)?;
        if !window.read_bytes(&self.bytes, self.begin, self.end)? {
            return Err(napi::Error::from_reason(
                "failed to upload packed DFlash2 context window",
            ));
        }
        Ok(window)
    }

    /// Upload these host-packed bytes into a live [`DraftContextWindow`] with
    /// `target_slots` ring slots.
    pub fn to_window_with_slots(&self, target_slots: u32) -> napi::Result<DraftContextWindow> {
        let window = self.to_window()?;
        if target_slots == self.slots {
            Ok(window)
        } else {
            window.repack_into_slots(target_slots)
        }
    }
}

#[inline]
fn same_stream(a: crate::stream::Stream, b: crate::stream::Stream) -> bool {
    a.inner.device_type == b.inner.device_type && a.inner.index == b.inner.index
}

/// Fail-closed checked synchronization of a specific producer stream.
///
/// Unlike `Stream::synchronize()` (which swallows C++ / Metal stream errors),
/// this routes through `synchronize_checked` on `stream` via `StreamContext`
/// and fails closed if `mlx_default_device()` does not match `stream.device()`.
fn synchronize_producer_stream_checked(
    stream: crate::stream::Stream,
    context: &str,
) -> napi::Result<()> {
    if unsafe { mlx_sys::mlx_default_device() } != (stream.device() as i32) {
        return Err(napi::Error::from_reason(format!(
            "cannot checked-synchronize producer stream {:?} while default device differs in {context}",
            stream.device()
        )));
    }
    let _ctx = crate::stream::StreamContext::new(stream);
    crate::array::memory::synchronize_checked(context)
}

/// Draft context window paired with a RAM-resident prefix state in [`States`]:
/// either a zero-sync device-side [`DraftContextWindow`] detached during
/// prefill (avoiding mid-prefill GPU-to-host drains) or a host-packed
/// [`PackedDraftWindow`] (restored from SSD or lazily packed at turn close,
/// disk encode, or warm restore).
pub enum StoredDraftWindow {
    Device {
        window: Arc<DraftContextWindow>,
        captured_at: Instant,
        fusion_fingerprint: [u8; 32],
        producer_stream: crate::stream::Stream,
        gpu_verified: bool,
        expedited: bool,
    },
    Host(Arc<PackedDraftWindow>),
}

impl StoredDraftWindow {
    pub fn width(&self) -> u32 {
        match self {
            Self::Device { window, .. } => window.width(),
            Self::Host(packed) => packed.width(),
        }
    }

    pub fn slots(&self) -> u32 {
        match self {
            Self::Device { window, .. } => window.slots(),
            Self::Host(packed) => packed.slots(),
        }
    }

    pub fn begin(&self) -> u32 {
        match self {
            Self::Device { window, .. } => window.begin(),
            Self::Host(packed) => packed.begin(),
        }
    }

    pub fn end(&self) -> u32 {
        match self {
            Self::Device { window, .. } => window.end(),
            Self::Host(packed) => packed.end(),
        }
    }

    pub fn fusion_fingerprint(&self) -> &[u8; 32] {
        match self {
            Self::Device {
                fusion_fingerprint, ..
            } => fusion_fingerprint,
            Self::Host(packed) => packed.fusion_fingerprint(),
        }
    }

    pub fn nbytes(&self) -> u64 {
        match self {
            Self::Device { window, .. } => window.nbytes(),
            Self::Host(packed) => packed.nbytes(),
        }
    }

    pub fn matches_draft(&self, config: &crate::models::qwen3_5::dflash2::DFlash2Config) -> bool {
        match self {
            Self::Device { window, .. } => {
                window.width() as usize == config.hidden_size
                    && window.slots() > 0
                    && window.begin() < window.end()
                    && window.end() - window.begin() <= window.slots()
            }
            Self::Host(packed) => packed.matches_draft(config),
        }
    }

    pub fn matches_draft_with_fingerprint(
        &self,
        config: &crate::models::qwen3_5::dflash2::DFlash2Config,
        fusion_fingerprint: &[u8; 32],
    ) -> bool {
        self.matches_draft(config) && self.fusion_fingerprint() == fusion_fingerprint
    }
}

/// Rehydrate a [`crate::models::qwen3_5::dflash2::DFlash2ContextCache`] from a
/// persisted [`PackedDraftWindow`] at `lineage.len()`, projecting its newest
/// 4-bit fused context rows back into the ring's K/V buffers.
pub fn restore_dflash2_context_from_packed(
    ring: crate::models::qwen3_5::dflash2::DFlash2ContextCache,
    model: &crate::models::qwen3_5::dflash2::DFlash2Model,
    packed: &PackedDraftWindow,
    lineage: &[u32],
) -> napi::Result<crate::models::qwen3_5::dflash2::DFlash2ContextCache> {
    let expected_fp = model.context_fusion_fingerprint_32()?;
    if !packed.matches_draft_with_fingerprint(&model.config, &expected_fp)
        || packed.end() as usize != lineage.len()
    {
        return Err(napi::Error::from_reason(format!(
            "packed DFlash2 context window [{}, {}) width={} does not match draft hidden={} depth={} or fusion fingerprint",
            packed.begin(),
            packed.end(),
            packed.width(),
            model.config.hidden_size,
            lineage.len(),
        )));
    }
    let window = packed.to_window()?;
    crate::models::qwen3_5::dflash2::DFlash2ContextCache::restore(ring, model, &window, lineage)
}

/// Staged 4-bit draft context window restored for a warm prefix hit until the
/// DFlash2 lane initializes (`begin_draft_turn` / `draft_stepper`).
///
/// Keeping `Device` snapshots directly on GPU avoids a redundant GPU->CPU
/// `to_uint8()` pack + CPU->GPU re-upload on every warm RAM prefix hit while
/// `Host` handles SSD-restored or already-packed entries seamlessly.
#[derive(Clone)]
pub enum RestoredDraftWindow {
    Device {
        window: Arc<DraftContextWindow>,
        fusion_fingerprint: [u8; 32],
    },
    Host(Arc<PackedDraftWindow>),
}

impl From<Arc<PackedDraftWindow>> for RestoredDraftWindow {
    fn from(packed: Arc<PackedDraftWindow>) -> Self {
        Self::Host(packed)
    }
}

impl RestoredDraftWindow {
    pub fn end(&self) -> u32 {
        match self {
            Self::Device { window, .. } => window.end(),
            Self::Host(packed) => packed.end(),
        }
    }

    pub fn restore_dflash2_context(
        &self,
        ring: crate::models::qwen3_5::dflash2::DFlash2ContextCache,
        model: &crate::models::qwen3_5::dflash2::DFlash2Model,
        lineage: &[u32],
    ) -> napi::Result<crate::models::qwen3_5::dflash2::DFlash2ContextCache> {
        match self {
            Self::Device {
                window,
                fusion_fingerprint,
            } => {
                let expected_fp = model.context_fusion_fingerprint_32()?;
                if fusion_fingerprint != &expected_fp
                    || window.width() as usize != model.config.hidden_size
                    || window.slots() == 0
                    || window.begin() >= window.end()
                    || window.end() - window.begin() > window.slots()
                    || window.end() as usize != lineage.len()
                {
                    return Err(napi::Error::from_reason(format!(
                        "device DFlash2 context window [{}, {}) width={} does not match draft hidden={} depth={} or fusion fingerprint",
                        window.begin(),
                        window.end(),
                        window.width(),
                        model.config.hidden_size,
                        lineage.len(),
                    )));
                }
                crate::models::qwen3_5::dflash2::DFlash2ContextCache::restore(
                    ring,
                    model,
                    window.as_ref(),
                    lineage,
                )
            }
            Self::Host(packed) => restore_dflash2_context_from_packed(ring, model, packed, lineage),
        }
    }
}

/// Heap-pinned key identifying a live RAM [`Cell`] during synchronous
/// `PrefixDisk` encoding even when `HybridStateStore::entries` shifts elements.
pub(super) type CellEncodeKey = (usize, usize, usize, usize);

pub(super) fn cell_encode_key(cell: &Cell) -> Option<CellEncodeKey> {
    let first = cell.layers.first()?;
    Some((
        cell.layers.as_ptr() as usize,
        cell.layers.len(),
        cell.grid,
        first.index_blocks,
    ))
}

/// A row where the turn publishes a state; a checkpoint is disposable, and a
/// structural prefix head (`BP1` / `BP2`) persists on disk even if superseded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub row: usize,
    pub checkpoint: bool,
    pub head: bool,
}

/// Merge assistant-opening `cuts` and structural prefix `anchors` into one
/// strictly positive, sorted, deduplicated list of pass cut rows.
pub fn merge_cuts(cuts: &[usize], anchors: &[usize]) -> Vec<usize> {
    let mut merged = Vec::with_capacity(cuts.len() + anchors.len());
    merged.extend(cuts.iter().copied().filter(|&row| row > 0));
    merged.extend(anchors.iter().copied().filter(|&row| row > 0));
    merged.sort_unstable();
    merged.dedup();
    merged
}

/// The block rows before every assistant message opening (`open`, the
/// token ids of `<|im_start|>assistant`) past the first block, ascending and
/// without repeats. Whether a row is one depends only on the tokens up to
/// the end of its block's opening.
pub fn boundaries(tokens: &[u32], open: &[u32]) -> Vec<usize> {
    let Some(&first) = open.first() else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for (at, &token) in tokens.iter().enumerate().skip(1) {
        if token != first || !tokens[at..].starts_with(open) {
            continue;
        }
        let row = at - at % BLOCK_ROWS;
        if row > 0 && rows.last() != Some(&row) {
            rows.push(row);
        }
    }
    rows
}

/// Every pass end of a `len`-token prompt: from each end the next is the
/// first of the window `rows_at(end)` admits there, the next boundary, and
/// `len`. A cold prefill and every warm resume of the prompt cut there.
pub fn pass_ends(len: usize, boundaries: &[usize], rows_at: impl Fn(usize) -> usize) -> Vec<usize> {
    pass_ends_from(0, len, boundaries, rows_at)
}

/// Every pass end of a `len`-token prompt starting at `start`: walks from
/// `start` instead of `0` so incremental resumes do not split needlessly on
/// a cold-grid boundary when pass-invariant keys + single-pass checkpointing
/// are active.
pub fn pass_ends_from(
    start: usize,
    len: usize,
    boundaries: &[usize],
    rows_at: impl Fn(usize) -> usize,
) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut next = 0;
    let mut at = start.min(len);
    while at < len {
        while boundaries.get(next).is_some_and(|&row| row <= at) {
            next += 1;
        }
        let mut end = (at + rows_at(at).max(1)).min(len);
        if let Some(&row) = boundaries.get(next) {
            end = end.min(row);
        }
        ends.push(end);
        at = end;
    }
    ends
}

/// The per-block extra keys of a prompt with pass ends `ends` (prefill
/// window `grid`): block `j` carries one key of the tokens of the passes from
/// the last end at or before its first row to the first end at or after its
/// last, of those ends and of the ends between them. A row's bits can depend
/// on the later rows of its pass (kernel shapes, expert batches), so a block
/// is only the same as another run's when those passes were. Blocks of the
/// final pass get no key: it ends at the prompt's length, which a longer
/// prompt does not cut at, and a short key list stops the pool's lookup
/// there.
pub fn pass_keys(tokens: &[u32], ends: &[usize], grid: usize) -> Vec<Vec<u64>> {
    pass_keys_inner(tokens, ends, grid, &[])
}

/// Pass-invariant per-block extra keys for BF16 paged text pools:
/// removes INT8-KV per-block quantization cut dependence and adopts
/// pass-invariant empty text keys (matching `qwen3_5` / `inkling2`) so Design B
/// rolling turn-end decode checkpoints hit across arbitrary chunk boundaries on
/// follow-up turns, accepting the bounded numeric variance between INT8-act Q8
/// prefill (`M >= 128` / MoE `M >= 17`) and BF16 decode (`M <= 16`).
pub(super) fn bf16_text_keys(tokens: &[u32]) -> Vec<Vec<u64>> {
    vec![Vec::new(); tokens.len() / BLOCK_ROWS]
}

fn pass_keys_inner(
    tokens: &[u32],
    ends: &[usize],
    grid: usize,
    image_token_positions: &[(u32, u64)],
) -> Vec<Vec<u64>> {
    let Some(&last) = ends.last() else {
        return Vec::new();
    };
    let mut keys = Vec::new();
    let mut before = 0;
    let mut after = 0;
    let mut memo: Option<(usize, usize, u64)> = None;
    for block in 0.. {
        let (low, high) = (block * BLOCK_ROWS, (block + 1) * BLOCK_ROWS);
        while ends.get(before).is_some_and(|&end| end <= low) {
            before += 1;
        }
        while ends.get(after).is_some_and(|&end| end < high) {
            after += 1;
        }
        let Some(&end) = ends.get(after) else {
            break;
        };
        if end == last {
            break;
        }
        let start = before.checked_sub(1).map_or(0, |index| ends[index]);
        let key = match memo {
            Some((s, e, key)) if s == start && e == end => key,
            _ => {
                let mut extra = vec![grid as u64, start as u64, end as u64];
                extra.extend(
                    ends[before..after]
                        .iter()
                        .filter(|&&row| row > start && row < end)
                        .map(|&row| row as u64),
                );
                if !image_token_positions.is_empty() {
                    for &(pos, digest) in image_token_positions
                        .iter()
                        .filter(|&&(pos, _)| (pos as usize) >= start && (pos as usize) < end)
                    {
                        extra.push(pos as u64);
                        extra.push(digest);
                    }
                }
                let key = mlx_paged_attn::hash_tokens(&tokens[start..end], 0, &extra);
                memo = Some((start, end, key));
                key
            }
        };
        keys.push(vec![key]);
    }
    keys
}

/// Domain marker prepended to block 0's extra keys for image-bearing turns
/// (`Q4IMG001` in LE bytes). Text-only `pass_keys` emit 0 or 1 key word per
/// block; block 0 here always carries at least 2 words (`domain`, `pass_key`,
/// plus any block-0 image digests), keeping image and text prefix namespaces
/// strictly disjoint.
pub const IMAGE_TURN_EXTRA_KEY_DOMAIN_V1: u64 = u64::from_le_bytes(*b"Q4IMG001");

/// Whether `extra_keys` carries pass-invariant pure-text keys (from
/// [`bf16_text_keys`] or an empty key slice): zero key words per block,
/// carrying neither pass-boundary hashes from [`pass_keys`] nor media domain
/// markers from [`image_block_keys`] / [`pass_invariant_media_keys`].
pub fn is_pass_invariant_text_keys(extra_keys: &[Vec<u64>]) -> bool {
    extra_keys.iter().all(Vec::is_empty)
}

/// Whether `extra_keys` came from [`image_block_keys`] or
/// [`pass_invariant_media_keys`] (a media-bearing lineage whose stored cell
/// carries media metadata and no inline MTP draft history).
///
/// Pure-text keys emit 0 words per block ([`bf16_text_keys`]) or 1 word per
/// block ([`pass_keys`]), so any block carrying `[IMAGE_TURN_EXTRA_KEY_DOMAIN_V1,
/// vision_fingerprint, ...]` (`len() >= 2`) is strictly disjoint from all
/// text namespaces.
pub fn is_media_extra_keys(extra_keys: &[Vec<u64>]) -> bool {
    extra_keys
        .iter()
        .any(|keys| keys.len() >= 2 && keys[0] == IMAGE_TURN_EXTRA_KEY_DOMAIN_V1)
}

/// Per-block extra keys for an image-bearing prompt with pass ends `ends`
/// under prefill window `grid` and attached vision projector fingerprint
/// `vision_fingerprint`. Every block before the final pass carries both its
/// pass key (binding `grid`, `[start, end)`, internal ends, tokens, and image
/// digests in that pass) and its per-block 256-bit image digests from
/// `build_paged_extra_keys`. Block 0 prepends `[IMAGE_TURN_EXTRA_KEY_DOMAIN_V1,
/// vision_fingerprint]` so image and text prefix chains are strictly disjoint
/// and different projectors never share cached blocks or prefix states.
pub fn image_block_keys(
    tokens: &[u32],
    ends: &[usize],
    grid: usize,
    vision_fingerprint: u64,
    image_token_positions: &[(u32, u64)],
) -> Vec<Vec<u64>> {
    let mut keys = pass_keys_inner(tokens, ends, grid, image_token_positions);
    if keys.is_empty() {
        return keys;
    }
    let image_keys = crate::engine::cache::build_paged_extra_keys(
        keys.len() * BLOCK_ROWS,
        BLOCK_ROWS as u32,
        image_token_positions,
    );
    for (block, extra) in keys.iter_mut().zip(image_keys) {
        block.extend(extra);
    }
    keys[0].insert(0, vision_fingerprint);
    keys[0].insert(0, IMAGE_TURN_EXTRA_KEY_DOMAIN_V1);
    keys
}

/// Pass-invariant per-block extra keys for BF16/Metal single-pass media turns.
///
/// Full blocks strictly before `first_image_start` (`0 .. first_image_start / BLOCK_ROWS`)
/// emit `vec![]`, matching [`bf16_text_keys`] verbatim so the first image turn
/// reuses any cached pure-text prefix without cold re-prefill. The full block
/// containing `first_image_start` prepends `[IMAGE_TURN_EXTRA_KEY_DOMAIN_V1,
/// vision_fingerprint]` before its per-block image digests so post-image chains
/// stay strictly disjoint from text chains and across vision projectors. Every
/// post-image pure-text block emits `vec![]`, allowing pass-invariant single-pass
/// checkpointing on subsequent cached-media turns.
pub fn pass_invariant_media_keys(
    tokens: &[u32],
    vision_fingerprint: u64,
    image_runs: &[(usize, usize)],
    image_token_positions: &[(u32, u64)],
) -> Vec<Vec<u64>> {
    let blocks = tokens.len() / BLOCK_ROWS;
    if blocks == 0 {
        return Vec::new();
    }
    let mut keys = crate::engine::cache::build_paged_extra_keys(
        blocks * BLOCK_ROWS,
        BLOCK_ROWS as u32,
        image_token_positions,
    );
    let first_image_start = image_runs
        .iter()
        .map(|&(start, _)| start)
        .min()
        .or_else(|| {
            image_token_positions
                .iter()
                .map(|&(pos, _)| pos as usize)
                .min()
        });
    if let Some(first_image_start) = first_image_start {
        let first_image_block = first_image_start / BLOCK_ROWS;
        if first_image_block < keys.len() {
            keys[first_image_block].insert(0, vision_fingerprint);
            keys[first_image_block].insert(0, IMAGE_TURN_EXTRA_KEY_DOMAIN_V1);
        }
    }
    keys
}

/// The replay point: the block row before the last assistant opening (the
/// generation prompt, Splash `Engine::promptReplayBoundary`), else the last
/// block-aligned pass end before the prompt's last token.
pub fn replay_row(boundaries: &[usize], ends: &[usize], len: usize) -> usize {
    if let Some(&row) = boundaries.last() {
        return row;
    }
    let body = len.saturating_sub(1);
    ends.iter()
        .rev()
        .copied()
        .find(|&end| end <= body && end.is_multiple_of(BLOCK_ROWS))
        .unwrap_or(0)
}

/// The turn's points in `(resume, replay]`: rolling checkpoints every
/// `interval` rows (Splash `plannedCheckpoints`), each moved to the first
/// block-aligned pass end at or after it that leaves one window before the
/// replay point, then the replay point. A window that is not whole KV blocks
/// plans nothing.
#[cfg(any(test, feature = "test-hooks"))]
pub fn plan_points(
    resume: usize,
    replay: usize,
    ends: &[usize],
    grid: usize,
    interval: usize,
) -> Vec<Point> {
    plan_points_with_anchors(resume, replay, ends, grid, interval, &[])
}

/// [`plan_points`] with token-deterministic structural prefix `anchors`
/// (`BP1`, `BP2`). Every anchor in `(resume, replay)` present in `ends` is
/// planned with `checkpoint: false, head: true` (never dropped by the
/// `end + grid <= replay` checkpoint margin, upgrading any coinciding rolling
/// checkpoint). If an anchor coincides with `replay`, the replay point itself
/// carries `head: true`.
pub fn plan_points_with_anchors(
    resume: usize,
    replay: usize,
    ends: &[usize],
    grid: usize,
    interval: usize,
    anchors: &[usize],
) -> Vec<Point> {
    if grid == 0 || !grid.is_multiple_of(BLOCK_ROWS) || replay <= resume {
        return Vec::new();
    }
    let interval = interval.max(grid).next_multiple_of(grid);
    let (Ok(resume32), Ok(replay32), Ok(interval32), Ok(grid32)) = (
        u32::try_from(resume),
        u32::try_from(replay),
        u32::try_from(interval),
        u32::try_from(grid),
    ) else {
        return Vec::new();
    };
    let mut points: Vec<Point> = Vec::new();
    for row in planned_checkpoints(resume32, replay32, interval32, grid32) {
        let Some(end) = ends.iter().copied().find(|&end| {
            end >= row as usize && end.is_multiple_of(BLOCK_ROWS) && end + grid <= replay
        }) else {
            continue;
        };
        if points.last().map(|point| point.row) != Some(end) {
            points.push(Point {
                row: end,
                checkpoint: true,
                head: false,
            });
        }
    }
    for &anchor in anchors {
        if anchor <= resume
            || anchor >= replay
            || !anchor.is_multiple_of(BLOCK_ROWS)
            || ends.binary_search(&anchor).is_err()
        {
            continue;
        }
        let head_point = Point {
            row: anchor,
            checkpoint: false,
            head: true,
        };
        match points.binary_search_by_key(&anchor, |point| point.row) {
            Ok(idx) => points[idx] = head_point,
            Err(idx) => points.insert(idx, head_point),
        }
    }
    let replay_is_head = anchors
        .iter()
        .any(|&anchor| anchor == replay && anchor > 0 && anchor.is_multiple_of(BLOCK_ROWS));
    points.push(Point {
        row: replay,
        checkpoint: false,
        head: replay_is_head,
    });
    points
}

/// A text prompt's passes: the block rows before its assistant openings
/// ([`boundaries`]), its structural prefix anchors (`BP1`, `BP2`), every pass
/// end ([`pass_ends`]) and, when it may reuse, its blocks' keys ([`pass_keys`]).
pub(super) struct PassPlan {
    pub(super) cuts: Vec<usize>,
    pub(super) anchors: Vec<usize>,
    pub(super) ssd_tip_anchor: Option<usize>,
    pub(super) ends: Vec<usize>,
    pub(super) keys: Vec<Vec<u64>>,
    pub(super) single_pass_ckpt: bool,
}

/// The states an idle sweep releases and the hot KV chain hashes that must
/// stay because a state with a RAM copy (or any media prefix) still needs
/// them. `durable` entries lose only their RAM copy; `checkpoints` are
/// disposable states whose prefix an intact durable state already covers, so
/// they are retired outright.
pub(super) struct IdleDemotionPlan {
    pub(super) durable: Vec<EntryId>,
    pub(super) checkpoints: Vec<EntryId>,
    pub(super) keep: HashSet<u64>,
}

/// What the store published, refused and dropped since load. A refusal
/// counts one point (or one read-back from disk for room and live); a skip
/// counts one turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub restored: u64,
    pub published: u64,
    pub retired: u64,
    /// The room left none even after the oldest states went.
    pub refused_room: u64,
    /// The host's free memory or MLX's active ceiling had no room.
    pub refused_live: u64,
    /// The blocks below the point did not register.
    pub refused_register: u64,
    /// A pass a cold prefill does not run came before the point.
    pub refused_off_grid: u64,
    /// A load with the MTP head had no draft history of the cold run there.
    pub refused_draft: u64,
    /// A text turn whose request asked for no reuse: it plans no point.
    pub skipped_reuse_off: u64,
    /// A turn that may publish planned no point: no block-aligned row past
    /// its resume row before its last token, or a window that is not whole
    /// KV blocks.
    pub skipped_no_points: u64,
    /// A turn ended before its replay point was reached: a pass ran past
    /// it, or the turn was cancelled, failed or reset first.
    pub missed_replay: u64,
    pub dropped_kv: u64,
    pub dropped_memory: u64,
    /// States `prune` found stale: their grid no longer matched or a block of
    /// their cached KV chain was gone. Counted whether the state was dropped
    /// or kept disk-only.
    pub stale_kv: u64,
    /// RAM copies of stored states dropped or removed for any reason,
    /// including memory-pressure releases and command resets. Nondurable
    /// removals also count in `dropped_kv`/`dropped_memory`.
    pub ram_dropped: u64,
    /// Attempts to stage a durable state back from disk that did not finish
    /// in the caller's wait window (the state stays on disk and the lookup
    /// falls back to an older RAM prefix), and attempts that failed and
    /// removed the state from the store.
    pub disk_read_busy: u64,
    pub disk_read_failed: u64,
}

/// The running turn's pass ends and points (Splash `Request::stateBoundaries`,
/// `stateBoundaryCursor`, `latestCheckpoint`).
pub struct Turn {
    pub salt: u64,
    pub prompt_len: usize,
    /// Whether this turn is permitted to publish prefix states (`reuse_cache`).
    pub publish: bool,
    /// Whether this turn carries image media (`extra_keys` from
    /// [`image_block_keys`] rather than text [`pass_keys`]).
    pub is_media: bool,
    /// The row the turn resumed at (0 when cold).
    pub resume: usize,
    /// Highest pass end reached so far (initialized to `resume`, updated in
    /// [`Turn::reach`]) so late coalesce registrations never insert behind the
    /// live frontier.
    pub last_end: usize,
    /// Every pass end of the prompt ([`pass_ends`]), ascending, the last at
    /// `prompt_len`.
    pub ends: Vec<usize>,
    /// The prompt up to its last point.
    pub lineage: Vec<u32>,
    /// The chain hashes of `lineage`'s whole blocks, computed once.
    pub chain: Vec<u64>,
    /// [`pass_keys`] of `lineage`'s whole blocks.
    pub keys: Vec<Vec<u64>>,
    pub points: Vec<Point>,
    /// Rows dynamically inserted into `points` by cold-prefix coalescing
    /// (kept disjoint from static `BP1`/`BP2`/checkpoint/replay points so
    /// unregistering never removes static points).
    pub dynamic_points: HashSet<usize>,
    pub cursor: usize,
    /// A pass ended at the replay point.
    pub reached_replay: bool,
    /// Every pass so far is the pass a cold prefill runs there.
    pub canonical: bool,
    /// Blocks whose states this turn resumed from or published as its
    /// replay point, in use until it ends.
    pub uses: Vec<u64>,
    /// The turn's rolling checkpoint.
    pub checkpoint: Option<EntryId>,
    /// The turn's replay state and its row, which its end parks for the
    /// disk.
    pub replay: Option<(EntryId, usize)>,
    /// Single-pass Metal prefill checkpointing active: `replay` may lie
    /// strictly inside a prefill pass and is captured in-kernel at `ckpt_row`.
    pub single_pass_ckpt: bool,
}

impl Turn {
    fn is_end(&self, row: usize) -> bool {
        self.ends.binary_search(&row).is_ok()
    }

    /// The first pass end past `row`.
    pub fn next_end(&self, row: usize) -> Option<usize> {
        let at = self.ends.partition_point(|&end| end <= row);
        self.ends.get(at).copied()
    }

    /// Whether a pass over `[start, end)` is one a cold prefill runs.
    pub fn cold_pass(&self, start: usize, end: usize) -> bool {
        (start == self.resume || start == 0 || self.is_end(start)) && self.is_end(end)
    }

    /// An unreached block-aligned point strictly inside `(start, end)` eligible
    /// for single-pass Metal in-kernel checkpointing (`(point.row - start) % 16 == 0`).
    pub fn interior_point(&self, start: usize, end: usize) -> Option<Point> {
        if !self.single_pass_ckpt || end <= start {
            return None;
        }
        self.points
            .get(self.cursor..)?
            .iter()
            .copied()
            .find(|point| {
                point.row > start
                    && point.row < end
                    && point.row.is_multiple_of(BLOCK_ROWS)
                    && (point.row - start).is_multiple_of(16)
            })
    }

    /// Whether this single-pass turn still has an unreached interior point
    /// strictly inside one of its remaining planned passes (and thus reserves
    /// one `row_state_bytes` checkpoint frontier until reached or closed).
    pub fn has_pending_interior_point(&self) -> bool {
        if !self.single_pass_ckpt || self.cursor >= self.points.len() {
            return false;
        }
        let mut at = self.last_end.max(self.resume);
        for &end in &self.ends {
            if end <= at {
                continue;
            }
            if self.interior_point(at, end).is_some() {
                return true;
            }
            at = end;
        }
        false
    }

    /// The passes over `[from, to)`, grouped into the runs a layer-major
    /// group may hold: consecutive cold passes of exactly `grid` rows, the
    /// last of a run possibly one of at least 256 rows, at most `limit`'s
    /// windows, never past a group cut ([`Turn::group_cuts`]). Every other
    /// pass is a run of its own.
    pub fn runs(
        &self,
        from: usize,
        to: usize,
        grid: usize,
        limit: GroupLimit,
    ) -> Vec<Vec<(usize, usize)>> {
        let cuts = self.group_cuts(from, to, limit);
        let mut runs: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut open = false;
        let mut at = from;
        while at < to {
            let end = self.next_end(at).map_or(to, |end| end.min(to));
            let rows = end - at;
            let fits = self.cold_pass(at, end)
                && (rows == grid || rows >= 256)
                && self.interior_point(at, end).is_none();
            match runs.last_mut() {
                Some(run) if open && fits => run.push((at, end)),
                _ => runs.push(vec![(at, end)]),
            }
            open = fits
                && rows == grid
                && !cuts.contains(&end)
                && runs.last().is_some_and(|run| run.len() < limit.per_group());
            at = end;
        }
        runs
    }

    /// The point a pass `[start, end)` reached, past the points inside it;
    /// `cut_ok` tells whether the pass is the one a cold prefill runs there.
    pub fn reach(&mut self, end: usize, cut_ok: bool) -> Option<Point> {
        self.canonical &= cut_ok;
        self.last_end = self.last_end.max(end);
        while self
            .points
            .get(self.cursor)
            .is_some_and(|point| point.row < end)
        {
            self.cursor += 1;
        }
        let point = self
            .points
            .get(self.cursor)
            .copied()
            .filter(|point| point.row == end)?;
        self.cursor += 1;
        let is_replay = self.points.last().is_some_and(|last| last.row == point.row);
        self.reached_replay |= is_replay;
        Some(point)
    }

    /// Whether this turn may lead cross-lane cold-prefix coalescing.
    pub fn can_lead_coalesce(&self) -> bool {
        self.publish && !self.is_media && self.canonical
    }

    /// Canonical, block-aligned, publishable pass ends past `computed` that
    /// a follower prompt can coalesce onto without mutating `self.ends` or
    /// diverging `pass_keys`.
    pub fn extra_prefill_breaks(&self, computed: usize) -> Vec<u32> {
        let floor = computed.max(self.last_end).max(self.resume);
        self.ends
            .iter()
            .copied()
            .filter(|&end| {
                end > floor && end <= self.lineage.len() && end.is_multiple_of(BLOCK_ROWS)
            })
            .filter_map(|end| u32::try_from(end).ok())
            .collect()
    }

    /// Register a dynamic coalesce publish point at canonical pass end `row`
    /// without mutating `self.ends`. Returns `false` if `row` is not an
    /// upcoming canonical block-aligned end in `self.ends` (causing the
    /// scheduler's `try_coalesce_waiting_turn` to walk `extra_prefill_breaks`
    /// downward to the largest canonical end <= `shared_break`).
    pub fn register_dynamic_point(&mut self, row: usize) -> bool {
        if !self.can_lead_coalesce()
            || row == 0
            || !row.is_multiple_of(BLOCK_ROWS)
            || row <= self.resume
            || row <= self.last_end
            || row > self.lineage.len()
        {
            return false;
        }
        let blocks = row / BLOCK_ROWS;
        if blocks > self.chain.len() || blocks > self.keys.len() {
            return false;
        }
        if self.ends.binary_search(&row).is_err() {
            return false;
        }
        match self.points.binary_search_by_key(&row, |point| point.row) {
            Ok(idx) => idx >= self.cursor,
            Err(idx) => {
                if idx < self.cursor {
                    return false;
                }
                self.points.insert(
                    idx,
                    Point {
                        row,
                        checkpoint: false,
                        head: true,
                    },
                );
                self.dynamic_points.insert(row);
                true
            }
        }
    }

    /// Remove a previously registered dynamic coalesce point if it has not yet
    /// been reached; static `BP1`/`BP2`/checkpoint/replay points are untouched.
    pub fn unregister_dynamic_point(&mut self, row: usize) -> bool {
        if !self.dynamic_points.remove(&row) {
            return false;
        }
        if let Ok(idx) = self.points.binary_search_by_key(&row, |point| point.row)
            && idx >= self.cursor
        {
            self.points.remove(idx);
            return true;
        }
        false
    }

    /// The rows inside `(start, end)` a layer-major group over
    /// `[start, end)` ends at, so that a group holds no captured cell of its
    /// own: the deepest checkpoint and the replay point for one whole group;
    /// every point for groups of a few windows, whose runs then end at the
    /// same rows whatever range a call covers.
    pub fn group_cuts(&self, start: usize, end: usize, limit: GroupLimit) -> Vec<usize> {
        let inside = |point: &&Point| point.row > start && point.row < end;
        if let GroupLimit::Windows(_) = limit {
            return self
                .points
                .iter()
                .filter(inside)
                .map(|point| point.row)
                .collect();
        }
        let mut cuts: Vec<usize> = self
            .points
            .iter()
            .filter(inside)
            .filter(|point| point.checkpoint)
            .map(|point| point.row)
            .max()
            .into_iter()
            .chain(
                self.points
                    .iter()
                    .filter(inside)
                    .filter(|point| !point.checkpoint)
                    .map(|point| point.row),
            )
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts
    }
}

/// Per-sequence Design B rolling decode checkpoint tracker for lossless BF16
/// paged text turns. Holds at most one unpromoted `StateClass::Checkpoint`
/// `(id, publication, depth)` captured at the deepest 32-token decode boundary,
/// promoted to durable `StateClass::Ordinary` + SSD write-behind on clean turn
/// close or retired on abort/preemption without touching `BP1`/`BP2` anchors.
#[derive(Clone, Copy, Debug)]
pub struct DecodeTrack {
    pub(super) salt: u64,
    pub(super) reuse: bool,
    pub(super) is_media: bool,
    pub checkpoint: Option<(EntryId, u64, usize)>,
}

/// Memoized text prompt block-hash chain built during `scheduled_prefix_probe`
/// and reused across repeated admission probes and `prime_prefix_state_inner`.
///
/// Reusing `chain` is valid only while `tokens_guard` is still live (proving
/// the `AdmittedPagedTurn`'s `Vec<u32>` buffer at `tokens_ptr` has not been
/// dropped/reallocated), `tokens` has matching `(ptr, len)`, and the hashing
/// policy inputs (`salt`, `grid`, `pass_invariant`, and when `!pass_invariant`,
/// `keys`) are unchanged.
struct CachedTextChain {
    tokens_guard: std::sync::Weak<()>,
    tokens_ptr: usize,
    tokens_len: usize,
    salt: u64,
    grid: usize,
    pass_invariant: bool,
    keys: Vec<Vec<u64>>,
    chain: Vec<u64>,
}

impl CachedTextChain {
    fn matches(
        &self,
        tokens: &[u32],
        salt: u64,
        grid: usize,
        pass_invariant: bool,
        keys: &[Vec<u64>],
    ) -> bool {
        self.tokens_guard.strong_count() > 0
            && self.tokens_ptr == tokens.as_ptr() as usize
            && self.tokens_len == tokens.len()
            && self.salt == salt
            && self.grid == grid
            && self.pass_invariant == pass_invariant
            && (pass_invariant || self.keys.as_slice() == keys)
    }
}

/// One loaded model's stored states and the running turns' points. Model
/// thread only.
pub struct States {
    pub store: HybridStateStore<Cell>,
    pub turns: HashMap<SeqId, Turn>,
    /// Active Design B rolling decode trackers (also populated on `warm == true`
    /// live continuations where `turns` has no prefill entry).
    pub decode_tracks: HashMap<SeqId, DecodeTrack>,
    /// Incrementally maintained block-hash chains for active text-only rolling
    /// decode tracks (`(salt, chain)`), avoiding O(L) full-prefix SipHash
    /// recomputation on every 512-token rolling checkpoint.
    pub(super) decode_chains: HashMap<SeqId, (u64, Vec<u64>)>,
    /// 4-bit DFlash2 context windows paired 1:1 with RAM-resident entries in
    /// `store` (keyed by `EntryId`). Newly published checkpoints store a
    /// zero-sync device-side snapshot (`StoredDraftWindow::Device`) and are
    /// lazily packed to host RAM (`StoredDraftWindow::Host`) at turn close,
    /// disk encode, or warm restore.
    entry_draft_windows: HashMap<EntryId, StoredDraftWindow>,
    /// Optional minimum age before [`Self::build_cell_draft_window_encode_map`]
    /// packs a [`StoredDraftWindow::Device`] entry into host RAM (set during
    /// active-decode `poll_disk_landings` so fresh device snapshots do not
    /// trigger mid-decode GPU syncs before `disk.delay` elapses).
    pub(super) draft_window_pack_min_age: Option<Duration>,
    /// Per-sequence live 4-bit DFlash2 context windows maintained during
    /// prefill so published prefix states snapshot the trailing `sliding_window`
    /// rows.
    pub draft_windows: HashMap<SeqId, DraftContextWindow>,
    /// Restored `PackedDraftWindow`s handed off from `prime_prefix_state_inner`
    /// to DFlash2 lane initialization (`begin_draft_turn` / `draft_stepper`).
    restored_draft_windows: HashMap<SeqId, RestoredDraftWindow>,
    /// Cached `(Weak<DFlash2Model>, [u8; 32])` content-bound fusion fingerprint
    /// (`DFlash2Model::context_fusion_fingerprint`) for the currently attached
    /// draft model. Automatically invalidates on any in-process `set_draft`
    /// swap or clear without raw-pointer ABA reuse risk.
    draft_fusion_fingerprint: Option<(
        std::sync::Weak<crate::models::qwen3_5::dflash2::DFlash2Model>,
        [u8; 32],
    )>,
    /// Normalized per-sequence explicit structural prefix breakpoints
    /// (`cache_control` / `<system-reminder>`), block-aligned to `BLOCK_ROWS`.
    pub seq_prefix_breakpoints: HashMap<SeqId, Vec<u32>>,
    /// The token ids that open an assistant message (`<|im_start|>`
    /// `assistant`), which cut the passes and place the replay point; empty
    /// when the tokenizer has no single `<|im_start|>` token.
    pub open: Vec<u32>,
    /// The token ids that open a user message (`<|im_start|>user`), which
    /// place token-deterministic structural prefix anchors (`BP1`, `BP2`).
    pub user_open: Vec<u32>,
    pub interval: usize,
    pub counters: Counters,
    /// Monotonic generation bumped whenever RAM-resident prefix states change
    /// (`publish_prefix_point`, `reclaim_with`, `prune`, `release`, `reset`)
    /// so `HybridSchedulerState::stored_prefix` re-probes waiting turns.
    pub(super) probe_generation: u64,
    /// Bounded cache of recently probed text prompt block-hash chains so
    /// `scheduled_prefix_probe` and `prime_prefix_state_inner` avoid hashing
    /// the entire 120K–220K prompt twice.
    probed_text_chains: std::cell::RefCell<Vec<CachedTextChain>>,
    /// Memoized `(allocator_identity, removal_epoch, ram_generation, grid)`
    /// of the last completed [`Self::prune`] sweep:
    /// - When `(allocator_identity, removal_epoch, grid)` match and
    ///   `ram_generation` is unchanged, exit in O(1).
    /// - When `(allocator_identity, removal_epoch, grid)` match and only new
    ///   RAM entries were inserted/promoted (`ram_generation` advanced), only
    ///   check entries with `entry.ram_generation() > checked_ram_gen` instead
    ///   of re-scanning all historical entries.
    /// - When `removal_epoch`, allocator, or `grid` changes, re-verify every
    ///   RAM entry.
    last_pruned: Option<(usize, u64, u64, usize)>,
    /// When all open turns closed and none opened since. The idle demotion
    /// delay starts here and a new turn clears it.
    idle_since: Option<Instant>,
    /// Per-owner idle timestamp stamped when a scheduled turn closes/finalizes
    /// and cleared when opened, activated, or removed.
    row_idle_since: HashMap<SeqId, Instant>,
    /// Per-entry last-used timestamp stamped on insert, promote, reuse, touch,
    /// and `end_use`, cleaned up on drop/remove/clear.
    entry_last_used_at: HashMap<EntryId, Instant>,
    /// Last wall-clock time `maybe_demote_idle_owners_while_active` ran its
    /// periodic scan.
    last_per_owner_demote_check: Option<Instant>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub min_anchor_tokens: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    pub room_override: Option<u64>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub prune_checked_entries: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub idle_demote_delay_override: Option<Duration>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub per_owner_idle_demote_delay_override: Option<Duration>,
}

impl States {
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn new(open: Vec<u32>) -> Self {
        Self::with_user_open(open, Vec::new())
    }

    pub fn with_user_open(open: Vec<u32>, user_open: Vec<u32>) -> Self {
        Self {
            store: HybridStateStore::new(BLOCK_ROWS as u32),
            turns: HashMap::new(),
            decode_tracks: HashMap::new(),
            decode_chains: HashMap::new(),
            entry_draft_windows: HashMap::new(),
            draft_window_pack_min_age: None,
            draft_windows: HashMap::new(),
            restored_draft_windows: HashMap::new(),
            draft_fusion_fingerprint: None,
            seq_prefix_breakpoints: HashMap::new(),
            open,
            user_open,
            interval: CHECKPOINT_INTERVAL,
            counters: Counters::default(),
            probe_generation: 0,
            probed_text_chains: std::cell::RefCell::new(Vec::new()),
            last_pruned: None,
            idle_since: None,
            row_idle_since: HashMap::new(),
            entry_last_used_at: HashMap::new(),
            last_per_owner_demote_check: None,
            #[cfg(any(test, feature = "test-hooks"))]
            min_anchor_tokens: crate::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            #[cfg(any(test, feature = "test-hooks"))]
            room_override: None,
            #[cfg(any(test, feature = "test-hooks"))]
            prune_checked_entries: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            idle_demote_delay_override: None,
            #[cfg(any(test, feature = "test-hooks"))]
            per_owner_idle_demote_delay_override: None,
        }
    }

    /// Current RAM-state probe generation.
    pub(super) fn probe_generation(&self) -> u64 {
        self.probe_generation
    }

    /// Advance the probe generation after any mutation to RAM-resident states.
    pub(super) fn bump_probe_generation(&mut self) {
        self.probe_generation = self.probe_generation.wrapping_add(1);
    }

    pub fn structural_anchors(&self, tokens: &[u32]) -> Vec<usize> {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            crate::disk_tier::prefix_disk::structural_prefix_anchors_with_min(
                tokens,
                &self.open,
                &self.user_open,
                BLOCK_ROWS,
                self.min_anchor_tokens,
            )
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            crate::disk_tier::prefix_disk::structural_prefix_anchors(
                tokens,
                &self.open,
                &self.user_open,
                BLOCK_ROWS,
            )
        }
    }

    pub fn bytes(&self) -> u64 {
        self.store
            .bytes()
            .state_bytes
            .saturating_add(self.entry_draft_windows_bytes())
    }

    /// Clear all live and staged per-sequence DFlash2 draft context windows
    /// together with the cached draft-model fusion fingerprint (e.g. when
    /// swapping or detaching the active draft model via `set_draft`).
    pub fn clear_active_draft_windows(&mut self) {
        self.draft_windows.clear();
        self.restored_draft_windows.clear();
        self.draft_fusion_fingerprint = None;
    }

    /// Return the cached 32-byte DFlash2 `context_fusion_fingerprint` for
    /// `model`, recomputing only when `model` is first seen or changed (e.g.
    /// via an in-process `set_draft` swap). Changing or clearing `model` also
    /// clears live per-sequence `draft_windows` / `restored_draft_windows` so
    /// fused activations from two draft models are never mixed.
    pub fn draft_fusion_fingerprint_for(
        &mut self,
        model: Option<&Arc<crate::models::qwen3_5::dflash2::DFlash2Model>>,
    ) -> Option<[u8; 32]> {
        let Some(model) = model else {
            if self.draft_fusion_fingerprint.take().is_some() {
                self.draft_windows.clear();
                self.restored_draft_windows.clear();
            }
            return None;
        };
        if let Some((ref weak, fp)) = self.draft_fusion_fingerprint
            && weak
                .upgrade()
                .is_some_and(|cached| Arc::ptr_eq(&cached, model))
        {
            return Some(fp);
        }
        self.draft_windows.clear();
        self.restored_draft_windows.clear();
        let fp = match model.context_fusion_fingerprint_32() {
            Ok(fp) => fp,
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    error = %err,
                    "failed to compute DFlash2 context_fusion_fingerprint; skipping draft context window capture/restore"
                );
                self.draft_fusion_fingerprint = None;
                return None;
            }
        };
        self.draft_fusion_fingerprint = Some((Arc::downgrade(model), fp));
        Some(fp)
    }

    pub fn entry_draft_window(&self, id: EntryId) -> Option<Arc<PackedDraftWindow>> {
        match self.entry_draft_windows.get(&id)? {
            StoredDraftWindow::Host(packed) => Some(Arc::clone(packed)),
            StoredDraftWindow::Device {
                window,
                fusion_fingerprint,
                producer_stream,
                gpu_verified,
                ..
            } => {
                if !*gpu_verified
                    && synchronize_producer_stream_checked(
                        *producer_stream,
                        "qwen4::draft_window_pack::sync",
                    )
                    .is_err()
                {
                    return None;
                }
                PackedDraftWindow::from_window(window, *fusion_fingerprint)
                    .ok()
                    .flatten()
                    .map(Arc::new)
            }
        }
    }

    pub fn entry_stored_draft_window(&self, id: EntryId) -> Option<&StoredDraftWindow> {
        self.entry_draft_windows.get(&id)
    }

    pub fn entry_draft_window_bytes(&self, id: EntryId) -> u64 {
        self.entry_draft_windows
            .get(&id)
            .map_or(0, StoredDraftWindow::nbytes)
    }

    pub fn set_entry_draft_window(&mut self, id: EntryId, window: Arc<PackedDraftWindow>) {
        self.entry_draft_windows
            .insert(id, StoredDraftWindow::Host(window));
    }

    pub fn set_entry_draft_window_device(
        &mut self,
        id: EntryId,
        window: DraftContextWindow,
        fusion_fingerprint: [u8; 32],
    ) {
        self.entry_draft_windows.insert(
            id,
            StoredDraftWindow::Device {
                window: Arc::new(window),
                captured_at: Instant::now(),
                fusion_fingerprint,
                producer_stream: crate::stream::Stream::default(
                    crate::accelerator::default_stream_device(),
                ),
                gpu_verified: false,
                expedited: false,
            },
        );
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_entry_draft_window_device_on_stream(
        &mut self,
        id: EntryId,
        window: DraftContextWindow,
        fusion_fingerprint: [u8; 32],
        producer_stream: crate::stream::Stream,
    ) {
        self.entry_draft_windows.insert(
            id,
            StoredDraftWindow::Device {
                window: Arc::new(window),
                captured_at: Instant::now(),
                fusion_fingerprint,
                producer_stream,
                gpu_verified: false,
                expedited: false,
            },
        );
    }

    /// Mark a RAM-resident `StoredDraftWindow::Device` entry as expedited
    /// (called when `PrefixDisk::expedite_point(id)` makes its state due
    /// ahead of `disk.delay`) so `build_cell_draft_window_encode_map(true)`
    /// packs it even before `min_age` elapses.
    pub fn mark_entry_draft_window_expedited(&mut self, id: EntryId) {
        if let Some(StoredDraftWindow::Device { expedited, .. }) =
            self.entry_draft_windows.get_mut(&id)
        {
            *expedited = true;
        }
    }

    /// Whether any RAM-resident non-checkpoint entry without a disk copy still
    /// holds an unpacked [`StoredDraftWindow::Device`]. When `true` and a
    /// target tree commit is pending (`allow_gpu_sync == false`), SSD polls
    /// keep due points queued rather than dispatching them without `Q4DW`
    /// trailers.
    pub fn has_unpacked_disk_device_draft_windows(&self) -> bool {
        self.entry_draft_windows.iter().any(|(&id, stored)| {
            matches!(stored, StoredDraftWindow::Device { .. })
                && self.store.get(id).is_some_and(|entry| {
                    !entry.checkpoint() && entry.disk().is_none() && entry.ram().is_some()
                })
        })
    }

    pub fn set_entry_stored_draft_window(&mut self, id: EntryId, window: StoredDraftWindow) {
        self.entry_draft_windows.insert(id, window);
    }

    pub fn remove_entry_draft_window(&mut self, id: EntryId) -> Option<StoredDraftWindow> {
        self.entry_draft_windows.remove(&id)
    }

    /// Discard every unverified [`StoredDraftWindow::Device`] snapshot whose
    /// `producer_stream` matches `stream`, preserving all target [`Cell`]s in
    /// `self.store`, already-verified snapshots, and snapshots produced on
    /// other streams.
    pub fn discard_unverified_device_draft_windows_for_stream(
        &mut self,
        stream: crate::stream::Stream,
    ) {
        self.entry_draft_windows.retain(|_, stored| {
            !matches!(
                stored,
                StoredDraftWindow::Device {
                    gpu_verified: false,
                    producer_stream,
                    ..
                } if same_stream(*producer_stream, stream)
            )
        });
    }

    /// Verify via a fail-closed per-stream GPU sync that all unverified
    /// [`StoredDraftWindow::Device`] entries among `target_ids` completed
    /// their async GPU writes on their respective `producer_stream`s before
    /// any host read, snapshot, or SSD encode.
    ///
    /// - Returns `true` immediately (zero syncs) when none of `target_ids` is
    ///   an unverified `Device` window.
    /// - For each unique `producer_stream` among unverified `Device` entries in
    ///   `target_ids`:
    ///   - On `Ok(())`, marks ONLY `Device` windows currently in
    ///     `self.entry_draft_windows` matching that stream as
    ///     `gpu_verified = true` (never marking entries from other streams).
    ///   - On `Err(err)`, logs a warning and removes every unverified `Device`
    ///     window matching that failed stream while preserving all target
    ///     [`Cell`]s in `self.store` and snapshots from other streams.
    pub fn verify_device_draft_windows_gpu(&mut self, target_ids: &[EntryId]) -> bool {
        let mut streams: Vec<crate::stream::Stream> = Vec::new();
        for id in target_ids {
            if let Some(StoredDraftWindow::Device {
                gpu_verified: false,
                producer_stream,
                ..
            }) = self.entry_draft_windows.get(id)
                && !streams.iter().any(|&s| same_stream(s, *producer_stream))
            {
                streams.push(*producer_stream);
            }
        }
        if streams.is_empty() {
            return true;
        }
        let mut all_ok = true;
        for stream in streams {
            match synchronize_producer_stream_checked(stream, "qwen4::draft_window_pack::sync") {
                Ok(()) => {
                    for stored in self.entry_draft_windows.values_mut() {
                        if let StoredDraftWindow::Device {
                            producer_stream,
                            gpu_verified,
                            ..
                        } = stored
                            && same_stream(*producer_stream, stream)
                        {
                            *gpu_verified = true;
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        error = %err,
                        stream_device = ?stream.device(),
                        stream_index = stream.inner.index,
                        "GPU sync failed while validating detached DraftContextWindow snapshots; discarding unverified device draft windows on failed stream"
                    );
                    self.discard_unverified_device_draft_windows_for_stream(stream);
                    all_ok = false;
                }
            }
        }
        all_ok
    }

    /// Return `id`'s host-packed [`PackedDraftWindow`], lazily packing a
    /// [`StoredDraftWindow::Device`] entry in place into
    /// [`StoredDraftWindow::Host`] so its MLX device handle is released.
    pub fn pack_entry_draft_window(&mut self, id: EntryId) -> Option<Arc<PackedDraftWindow>> {
        if let Some(StoredDraftWindow::Host(packed)) = self.entry_draft_windows.get(&id) {
            return Some(Arc::clone(packed));
        }
        if !self.entry_draft_windows.contains_key(&id) {
            return None;
        }
        if !self.verify_device_draft_windows_gpu(&[id]) {
            return None;
        }
        let packed = match self.entry_draft_windows.get(&id)? {
            StoredDraftWindow::Host(packed) => return Some(Arc::clone(packed)),
            StoredDraftWindow::Device {
                window,
                fusion_fingerprint,
                ..
            } => match PackedDraftWindow::from_window(window, *fusion_fingerprint) {
                Ok(Some(packed)) => Arc::new(packed),
                Ok(None) => return None,
                Err(err) => {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        error = %err,
                        "failed to pack device DraftContextWindow to host; keeping device window"
                    );
                    return None;
                }
            },
        };
        self.entry_draft_windows
            .insert(id, StoredDraftWindow::Host(Arc::clone(&packed)));
        Some(packed)
    }

    pub fn entry_draft_windows_bytes(&self) -> u64 {
        self.entry_draft_windows
            .values()
            .map(StoredDraftWindow::nbytes)
            .sum()
    }

    pub fn live_draft_windows_bytes(&self) -> u64 {
        self.draft_windows
            .values()
            .map(DraftContextWindow::nbytes)
            .sum()
    }

    pub fn live_draft_windows_bytes_excluding(&self, excluded: &[SeqId]) -> u64 {
        self.draft_windows
            .iter()
            .filter(|(seq, _)| !excluded.contains(seq))
            .map(|(_, window)| window.nbytes())
            .sum()
    }

    /// Prune any `entry_draft_windows` whose store entry was removed or lost
    /// its RAM copy.
    pub fn retain_ram_draft_windows(&mut self) {
        let store = &self.store;
        self.entry_draft_windows
            .retain(|id, _| store.get(*id).is_some_and(|entry| entry.ram().is_some()));
    }

    /// Build a transient heap-keyed map of RAM cells to their attached
    /// `PackedDraftWindow`s for synchronous `PrefixDisk` encoding, lazily
    /// packing any eligible [`StoredDraftWindow::Device`] entries into
    /// [`StoredDraftWindow::Host`] in place so parked entries release their
    /// MLX device handles.
    ///
    /// When `allow_gpu_sync` is `false` (e.g. a target tree commit is still
    /// pending confirmation), all [`StoredDraftWindow::Device`] entries are
    /// skipped so neither stream syncs nor `to_uint8()` host reads can consume
    /// a pending target GPU error; already-packed [`StoredDraftWindow::Host`]
    /// entries are still included.
    pub(super) fn build_cell_draft_window_encode_map(
        &mut self,
        allow_gpu_sync: bool,
    ) -> HashMap<CellEncodeKey, Arc<PackedDraftWindow>> {
        if self.entry_draft_windows.is_empty() {
            return HashMap::new();
        }
        let now = Instant::now();
        let min_age = self.draft_window_pack_min_age;
        let ids: Vec<EntryId> = self.entry_draft_windows.keys().copied().collect();
        if allow_gpu_sync {
            let eligible_unverified_device_ids: Vec<EntryId> = ids
                .iter()
                .copied()
                .filter(|&id| {
                    let Some(entry) = self.store.get(id) else {
                        return false;
                    };
                    if entry.checkpoint() || entry.disk().is_some() {
                        return false;
                    }
                    let Some(cell) = entry.ram() else {
                        return false;
                    };
                    if cell_encode_key(cell).is_none() {
                        return false;
                    }
                    matches!(
                        self.entry_draft_windows.get(&id),
                        Some(StoredDraftWindow::Device {
                            captured_at,
                            gpu_verified: false,
                            expedited,
                            ..
                        }) if *expedited
                            || !min_age
                                .is_some_and(|age| now.saturating_duration_since(*captured_at) < age)
                    )
                })
                .collect();
            if !eligible_unverified_device_ids.is_empty() {
                let _ = self.verify_device_draft_windows_gpu(&eligible_unverified_device_ids);
            }
        }
        let mut map = HashMap::with_capacity(ids.len());
        for id in ids {
            let Some(entry) = self.store.get(id) else {
                continue;
            };
            if entry.checkpoint() || entry.disk().is_some() {
                continue;
            }
            let Some(cell) = entry.ram() else {
                continue;
            };
            let Some(key) = cell_encode_key(cell) else {
                continue;
            };
            let (packed, promote_to_host) = match self.entry_draft_windows.get(&id) {
                Some(StoredDraftWindow::Host(packed)) => (Some(Arc::clone(packed)), false),
                Some(StoredDraftWindow::Device {
                    window,
                    captured_at,
                    fusion_fingerprint,
                    gpu_verified,
                    expedited,
                    ..
                }) => {
                    if !allow_gpu_sync
                        || !*gpu_verified
                        || (!*expedited
                            && min_age.is_some_and(|age| {
                                now.saturating_duration_since(*captured_at) < age
                            }))
                    {
                        (None, false)
                    } else {
                        match PackedDraftWindow::from_window(window, *fusion_fingerprint) {
                            Ok(Some(packed)) => (Some(Arc::new(packed)), true),
                            Ok(None) => (None, false),
                            Err(err) => {
                                tracing::warn!(
                                    target: "mlx_core::qwen4_exp::prefix",
                                    error = %err,
                                    "failed to pack device DraftContextWindow for disk encode; encoding cell without Q4DW trailer"
                                );
                                (None, false)
                            }
                        }
                    }
                }
                None => (None, false),
            };
            if let Some(packed) = packed {
                if promote_to_host {
                    self.entry_draft_windows
                        .insert(id, StoredDraftWindow::Host(Arc::clone(&packed)));
                }
                map.insert(key, packed);
            }
        }
        map
    }

    pub fn set_restored_draft_window(
        &mut self,
        seq: SeqId,
        window: impl Into<RestoredDraftWindow>,
    ) {
        self.restored_draft_windows.insert(seq, window.into());
    }

    pub fn take_restored_draft_window(&mut self, seq: SeqId) -> Option<RestoredDraftWindow> {
        self.restored_draft_windows.remove(&seq)
    }

    pub fn peek_restored_draft_window(&self, seq: SeqId) -> Option<&RestoredDraftWindow> {
        self.restored_draft_windows.get(&seq)
    }

    pub fn clear_seq_draft_window(&mut self, seq: SeqId) {
        self.draft_windows.remove(&seq);
        self.restored_draft_windows.remove(&seq);
    }

    pub fn seq_prefix_breakpoints(&self, seq: SeqId) -> &[u32] {
        self.seq_prefix_breakpoints
            .get(&seq)
            .map_or(&[], Vec::as_slice)
    }

    /// Normalize and install per-sequence explicit structural prefix
    /// breakpoints (`cache_control` / `<system-reminder>`), flooring raw
    /// offsets to `BLOCK_ROWS` and keeping strictly positive offsets up to
    /// `((prompt_tokens - 1) / BLOCK_ROWS) * BLOCK_ROWS`.
    pub fn set_seq_prefix_breakpoints(
        &mut self,
        seq: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        let bs = BLOCK_ROWS as u32;
        let max_block = (prompt_tokens.saturating_sub(1) / bs) * bs;
        let mut normalized: Vec<u32> = breakpoints
            .iter()
            .copied()
            .map(|raw| (raw / bs) * bs)
            .filter(|&aligned| aligned > 0 && aligned <= max_block)
            .collect();
        normalized.sort_unstable();
        normalized.dedup();
        normalized.truncate(MAX_SEQ_PREFIX_BREAKPOINTS);
        if normalized.is_empty() {
            self.seq_prefix_breakpoints.remove(&seq);
        } else {
            self.seq_prefix_breakpoints.insert(seq, normalized);
        }
    }

    pub fn clear_seq_prefix_breakpoints(&mut self, seq: SeqId) {
        self.seq_prefix_breakpoints.remove(&seq);
    }

    /// Structural prefix anchors (`BP1`, `BP2`) merged with any installed
    /// block-aligned per-sequence explicit breakpoints (`cache_control` /
    /// `<system-reminder>`), strictly positive, `< tokens.len()`, sorted and
    /// deduplicated.
    pub fn anchors_for_seq(&self, seq: Option<SeqId>, tokens: &[u32]) -> Vec<usize> {
        let mut anchors = self.structural_anchors(tokens);
        if let Some(seq) = seq {
            let extra = self.seq_prefix_breakpoints(seq);
            if !extra.is_empty() {
                anchors.extend(
                    extra
                        .iter()
                        .map(|&bp| bp as usize)
                        .filter(|&bp| bp > 0 && bp < tokens.len() && bp.is_multiple_of(BLOCK_ROWS)),
                );
                anchors.sort_unstable();
                anchors.dedup();
            }
        }
        anchors
    }

    /// A turn opened (or is opening): the all-turns-closed idle window ends.
    pub(super) fn note_turn_open(&mut self) {
        self.idle_since = None;
    }

    /// All open turns closed: start (or keep) the idle window and return the
    /// instant the inactive prefix demotion is due.
    pub(super) fn note_turns_closed(&mut self, now: Instant) -> Instant {
        let delay = self.idle_demote_delay();
        let since = *self.idle_since.get_or_insert(now);
        since.checked_add(delay).unwrap_or(now)
    }

    pub(super) fn idle_since(&self) -> Option<Instant> {
        self.idle_since
    }

    /// Cancel the idle window after a demotion sweep or a reset.
    pub(super) fn clear_idle(&mut self) {
        self.idle_since = None;
    }

    /// Delay from all-turns-closed to the idle prefix demotion. Tests may
    /// override it to sweep immediately.
    pub(super) fn idle_demote_delay(&self) -> Duration {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(delay) = self.idle_demote_delay_override {
            return delay;
        }
        IDLE_DEMOTE_DELAY
    }

    /// Delay before per-owner idle demotion runs while sibling turns are open.
    pub(super) fn per_owner_idle_demote_delay(&self) -> Duration {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(delay) = self.per_owner_idle_demote_delay_override {
            return delay;
        }
        PER_OWNER_IDLE_DEMOTE_DELAY
    }

    /// Stamp `seq` as idle starting at `now`.
    pub(super) fn note_row_idle(&mut self, seq: SeqId, now: Instant) {
        self.row_idle_since.insert(seq, now);
    }

    /// Clear `seq`'s per-owner idle timestamp.
    pub(super) fn clear_row_idle(&mut self, seq: SeqId) {
        self.row_idle_since.remove(&seq);
    }

    /// Instant when `seq` became idle, if tracked.
    pub(super) fn row_idle_since(&self, seq: SeqId) -> Option<Instant> {
        self.row_idle_since.get(&seq).copied()
    }

    /// Record `now` as the last-used wall-clock time for RAM entry `id`.
    pub(super) fn touch_entry(&mut self, id: EntryId, now: Instant) {
        self.entry_last_used_at.insert(id, now);
    }

    /// Last-used timestamp for RAM entry `id`, if tracked.
    pub(super) fn entry_last_used(&self, id: EntryId) -> Option<Instant> {
        self.entry_last_used_at.get(&id).copied()
    }

    /// Remove any tracked last-used timestamp for `id`.
    pub(super) fn remove_entry_timestamp(&mut self, id: EntryId) {
        self.entry_last_used_at.remove(&id);
    }

    /// Rate limiter for `maybe_demote_idle_owners_while_active`. Always
    /// returns `true` when `per_owner_idle_demote_delay_override` is set so
    /// unit tests run deterministically without sleeping 1 s.
    pub(super) fn should_run_per_owner_demote_check(&mut self, now: Instant) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.per_owner_idle_demote_delay_override.is_some() {
            self.last_per_owner_demote_check = Some(now);
            return true;
        }
        if self.last_per_owner_demote_check.is_some_and(|last| {
            now.saturating_duration_since(last) < PER_OWNER_IDLE_DEMOTE_INTERVAL
        }) {
            return false;
        }
        self.last_per_owner_demote_check = Some(now);
        true
    }

    /// Resolve which disposable checkpoints in `candidates` have at least one
    /// deeper, non-media, SSD-intact entry covering their salt and chain
    /// prefix. Scans `self.store.entries()` at most once and indexes
    /// candidates by `(salt, chain.len(), chain.last().copied())` so unrelated
    /// lineages and diverging shared-prefix branches reject in O(1) without
    /// full-chain comparisons or `ssd_intact` probes, verifying full chain
    /// equality only on a terminal-hash match.
    fn collect_covered_checkpoints<'a>(
        &'a self,
        candidates: &[&'a Entry<Cell>],
        is_media: &impl Fn(&Entry<Cell>) -> bool,
        intact_memo: &mut HashMap<EntryId, bool>,
        ssd_intact: &impl Fn(&Entry<Cell>) -> bool,
    ) -> Vec<EntryId> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut by_terminal: HashMap<(u64, usize, Option<u64>), Vec<usize>> = HashMap::new();
        let mut lens_by_salt: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut min_depth = usize::MAX;
        for (idx, ckpt) in candidates.iter().enumerate() {
            min_depth = min_depth.min(ckpt.depth());
            let salt = ckpt.salt();
            let chain = ckpt.chain();
            let len = chain.len();
            by_terminal
                .entry((salt, len, chain.last().copied()))
                .or_default()
                .push(idx);
            lens_by_salt.entry(salt).or_default().push(len);
        }
        for lens in lens_by_salt.values_mut() {
            lens.sort_unstable();
            lens.dedup();
        }
        let mut covered = vec![false; candidates.len()];
        let mut remaining = candidates.len();
        for other in self.store.entries() {
            if remaining == 0 {
                break;
            }
            if other.depth() <= min_depth
                || is_media(other)
                || intact_memo.get(&other.id()) == Some(&false)
            {
                continue;
            }
            let salt = other.salt();
            let Some(salt_lens) = lens_by_salt.get(&salt) else {
                continue;
            };
            let other_chain = other.chain();
            let mut other_intact: Option<bool> = None;
            for &ckpt_len in salt_lens {
                if ckpt_len > other_chain.len() {
                    break;
                }
                let term = ckpt_len.checked_sub(1).map(|i| other_chain[i]);
                let key = (salt, ckpt_len, term);
                let has_depth_candidate = by_terminal.get(&key).is_some_and(|bucket| {
                    bucket
                        .iter()
                        .any(|&idx| other.depth() > candidates[idx].depth())
                });
                if !has_depth_candidate {
                    continue;
                }
                let is_intact = *other_intact.get_or_insert_with(|| {
                    *intact_memo
                        .entry(other.id())
                        .or_insert_with(|| ssd_intact(other))
                });
                if !is_intact {
                    break;
                }
                if let Some(bucket) = by_terminal.get_mut(&key) {
                    bucket.retain(|&idx| {
                        let ckpt = candidates[idx];
                        let is_covered = other.depth() > ckpt.depth()
                            && other_chain[..ckpt_len] == ckpt.chain()[..];
                        if is_covered {
                            covered[idx] = true;
                            remaining -= 1;
                            false
                        } else {
                            true
                        }
                    });
                    if bucket.is_empty() {
                        by_terminal.remove(&key);
                    }
                }
            }
        }
        candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, ckpt)| covered[idx].then_some(ckpt.id()))
            .collect()
    }

    /// Select durable RAM entries (and covered disposable checkpoints) whose
    /// per-entry idle age `>= delay` so `maybe_demote_idle_owners_while_active`
    /// can demote them to SSD without touching entries in use, media entries,
    /// or entries referenced by active `decode_tracks` / `turns`.
    pub(super) fn plan_per_owner_ram_demotion(
        &self,
        now: Instant,
        delay: Duration,
        ssd_intact: &impl Fn(&Entry<Cell>) -> bool,
    ) -> (Vec<EntryId>, Vec<EntryId>) {
        if !self
            .entry_last_used_at
            .values()
            .any(|&last_used| now.saturating_duration_since(last_used) >= delay)
        {
            return (Vec::new(), Vec::new());
        }
        let is_media = |entry: &Entry<Cell>| {
            entry.ram().is_some_and(Cell::is_media) || is_media_extra_keys(entry.extra_keys())
        };
        let mut referenced: HashSet<EntryId> = HashSet::new();
        for track in self.decode_tracks.values() {
            if let Some((cid, _, _)) = track.checkpoint {
                referenced.insert(cid);
            }
        }
        for turn in self.turns.values() {
            if let Some(cid) = turn.checkpoint {
                referenced.insert(cid);
            }
            if let Some((rid, _)) = turn.replay {
                referenced.insert(rid);
            }
        }
        let mut durable = Vec::new();
        let mut checkpoint_candidates: Vec<&Entry<Cell>> = Vec::new();
        let mut intact_memo: HashMap<EntryId, bool> = HashMap::new();
        for entry in self.store.entries() {
            let id = entry.id();
            if entry.ram().is_none()
                || self.store.in_use(entry.mark())
                || is_media(entry)
                || referenced.contains(&id)
            {
                continue;
            }
            let Some(&last_used) = self.entry_last_used_at.get(&id) else {
                continue;
            };
            if now.saturating_duration_since(last_used) < delay {
                continue;
            }
            let is_intact = ssd_intact(entry);
            intact_memo.insert(id, is_intact);
            if is_intact {
                durable.push(id);
            } else if entry.checkpoint() && entry.disk().is_none() {
                checkpoint_candidates.push(entry);
            }
        }
        let checkpoints = self.collect_covered_checkpoints(
            &checkpoint_candidates,
            &is_media,
            &mut intact_memo,
            ssd_intact,
        );
        (durable, checkpoints)
    }

    /// Choose the inactive text states an idle sweep may release. A state is
    /// demoted only when it is not in use and its whole KV chain (and, with
    /// the MTP head, its draft segments) is already intact on the SSD tier.
    /// Disposable checkpoints are retired only when a deeper intact text
    /// state covers their prefix, so the conversation itself stays
    /// restorable. Media states and every state that keeps a RAM copy keep
    /// their hot KV chain blocks.
    pub(super) fn plan_idle_demotion(
        &self,
        ssd_intact: &impl Fn(&Entry<Cell>) -> bool,
    ) -> IdleDemotionPlan {
        let is_media = |entry: &Entry<Cell>| {
            entry.ram().is_some_and(Cell::is_media) || is_media_extra_keys(entry.extra_keys())
        };
        let mut durable = Vec::new();
        let mut checkpoint_candidates: Vec<&Entry<Cell>> = Vec::new();
        let mut intact_memo: HashMap<EntryId, bool> = HashMap::new();
        for entry in self.store.entries() {
            if entry.ram().is_none() || self.store.in_use(entry.mark()) || is_media(entry) {
                continue;
            }
            let id = entry.id();
            let is_intact = ssd_intact(entry);
            intact_memo.insert(id, is_intact);
            if is_intact {
                durable.push(id);
            } else if entry.checkpoint() && entry.disk().is_none() {
                checkpoint_candidates.push(entry);
            }
        }
        let checkpoints = self.collect_covered_checkpoints(
            &checkpoint_candidates,
            &is_media,
            &mut intact_memo,
            ssd_intact,
        );
        let demoted: HashSet<EntryId> = durable.iter().chain(checkpoints.iter()).copied().collect();
        let mut keep = HashSet::new();
        for entry in self.store.entries() {
            let media = is_media(entry);
            if (entry.ram().is_some() && !demoted.contains(&entry.id())) || media {
                keep.extend(entry.chain().iter().copied());
            }
        }
        IdleDemotionPlan {
            durable,
            checkpoints,
            keep,
        }
    }

    /// Retire a disposable checkpoint whose prefix a deeper intact state
    /// covers. Only the RAM copy goes; such a checkpoint is never persisted.
    pub(super) fn retire_checkpoint(&mut self, id: EntryId) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        if !entry.checkpoint() || entry.ram().is_none() || entry.disk().is_some() {
            return false;
        }
        if !self.store.remove(id) {
            return false;
        }
        self.entry_draft_windows.remove(&id);
        self.entry_last_used_at.remove(&id);
        self.counters.retired = self.counters.retired.saturating_add(1);
        self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
        self.bump_probe_generation();
        true
    }

    /// A command reset: every turn ends; a state whose whole chain is on
    /// disk keeps its disk copy alone when `keep_durable`, every other one
    /// goes.
    pub fn reset(&mut self, keep_durable: bool) {
        self.idle_since = None;
        self.row_idle_since.clear();
        self.last_per_owner_demote_check = None;
        self.last_pruned = None;
        self.probed_text_chains.borrow_mut().clear();
        self.decode_tracks.clear();
        self.decode_chains.clear();
        self.draft_windows.clear();
        self.restored_draft_windows.clear();
        self.seq_prefix_breakpoints.clear();
        let seqs: Vec<SeqId> = self.turns.keys().copied().collect();
        for seq in seqs {
            self.end_turn(seq);
        }
        if !keep_durable {
            let had_ram = self
                .store
                .entries()
                .filter(|entry| entry.ram().is_some())
                .count();
            self.store.clear();
            self.entry_draft_windows.clear();
            self.entry_last_used_at.clear();
            self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(had_ram as u64);
            self.bump_probe_generation();
            return;
        }
        let entries: Vec<(EntryId, bool)> = self
            .store
            .entries()
            .map(|entry| (entry.id(), durable(entry)))
            .collect();
        let mut changed = false;
        for (id, kept) in entries {
            let had_ram = self.store.get(id).is_some_and(|e| e.ram().is_some());
            if kept {
                if had_ram {
                    self.store.drop_ram(id);
                    self.entry_draft_windows.remove(&id);
                    self.entry_last_used_at.remove(&id);
                    self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
                    changed = true;
                }
            } else if self.store.remove(id) {
                self.entry_draft_windows.remove(&id);
                self.entry_last_used_at.remove(&id);
                if had_ram {
                    self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
                }
                changed = true;
            }
        }
        if changed {
            self.bump_probe_generation();
        }
    }

    /// Drops the RAM copy of every state with a block of its chain no longer
    /// cached: a state whose whole chain is on disk stays there alone, any
    /// other goes. A state made with another prefill window goes; one on
    /// disk only stays.
    pub fn prune(&mut self, adapter: &PagedKVCacheAdapter, grid: usize) {
        let alloc_id = adapter.allocator_identity();
        let ram_gen = self.store.ram_generation();
        #[cfg(any(test, feature = "test-hooks"))]
        let mut checked_entries = 0u64;
        let (removal_epoch, stale) = adapter.with_prefix_cache_probe(|alloc| {
            let epoch = alloc.prefix_cache_removal_epoch();
            let checked_ram_gen = match self.last_pruned {
                Some((prev_alloc, prev_epoch, prev_ram_gen, prev_grid))
                    if prev_alloc == alloc_id && prev_epoch == epoch && prev_grid == grid =>
                {
                    if prev_ram_gen == ram_gen {
                        return (epoch, None);
                    }
                    Some(prev_ram_gen)
                }
                _ => None,
            };
            let stale: Vec<(EntryId, bool)> = self
                .store
                .entries()
                .filter_map(|entry| {
                    let cell = entry.ram()?;
                    if checked_ram_gen.is_some_and(|checked| entry.ram_generation() <= checked) {
                        return None;
                    }
                    #[cfg(any(test, feature = "test-hooks"))]
                    {
                        checked_entries += 1;
                    }
                    if cell.grid != grid {
                        return Some((entry.id(), false));
                    }
                    let cached = alloc.all_cached(entry.chain());
                    (!cached).then(|| (entry.id(), durable(entry)))
                })
                .collect();
            (epoch, Some(stale))
        });
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.prune_checked_entries = self.prune_checked_entries.saturating_add(checked_entries);
        }
        let Some(stale) = stale else {
            return;
        };
        let mut changed = false;
        for (id, kept) in stale {
            self.counters.stale_kv = self.counters.stale_kv.saturating_add(1);
            if kept {
                self.store.drop_ram(id);
                self.entry_draft_windows.remove(&id);
                self.entry_last_used_at.remove(&id);
                self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
                changed = true;
            } else if self.store.remove(id) {
                self.entry_draft_windows.remove(&id);
                self.entry_last_used_at.remove(&id);
                self.counters.dropped_kv += 1;
                self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
                changed = true;
            }
        }
        if changed {
            self.bump_probe_generation();
        }
        self.last_pruned = Some((alloc_id, removal_epoch, self.store.ram_generation(), grid));
    }

    /// The deepest RAM-resident text state whose lineage is a strict prefix of
    /// `tokens` under `keys` and `salt`, matching `grid`, AND whose entire KV
    /// block chain (`0..depth/BLOCK_ROWS`) is currently hot in `adapter`,
    /// reusing a precomputed block hash `chain` (from `self.store.compute_chain`)
    /// and holding a single allocator lock across candidate checks.
    pub(super) fn match_ram_with_chain(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        grid: usize,
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        adapter.with_prefix_cache_probe(|alloc| {
            self.store
                .deepest_accepted_within_with_chain(lineage, chain, usize::MAX, |id| {
                    let Some(entry) = self.store.get(id) else {
                        return false;
                    };
                    let Some(cell) = entry.ram() else {
                        return false;
                    };
                    cell.grid == grid && !cell.is_media() && alloc.all_cached(entry.chain())
                })
        })
    }

    /// Like [`Self::match_ram_with_chain`], reusing or memoizing the computed
    /// block-hash chain in `probed_text_chains` when `tokens_identity` is live
    /// so repeated admission probes and `prime_prefix_state_inner` avoid
    /// hashing long text prompts multiple times.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn match_ram_cached(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        tokens_identity: Option<&std::sync::Arc<()>>,
        keys: &[Vec<u64>],
        salt: u64,
        grid: usize,
        pass_invariant: bool,
    ) -> Option<StoreHit> {
        const MAX_CACHED_CHAINS: usize = 4;
        {
            let mut chains = self.probed_text_chains.borrow_mut();
            chains.retain(|entry| entry.tokens_guard.strong_count() > 0);
            if let Some(entry) = chains
                .iter()
                .find(|entry| entry.matches(tokens, salt, grid, pass_invariant, keys))
            {
                return self.match_ram_with_chain(adapter, tokens, keys, &entry.chain, salt, grid);
            }
        }
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        let hit = self.match_ram_with_chain(adapter, tokens, keys, &chain, salt, grid);
        if let Some(identity) = tokens_identity {
            let mut chains = self.probed_text_chains.borrow_mut();
            chains.retain(|entry| entry.tokens_guard.strong_count() > 0);
            if chains.len() >= MAX_CACHED_CHAINS {
                chains.remove(0);
            }
            chains.push(CachedTextChain {
                tokens_guard: std::sync::Arc::downgrade(identity),
                tokens_ptr: tokens.as_ptr() as usize,
                tokens_len: tokens.len(),
                salt,
                grid,
                pass_invariant,
                keys: if pass_invariant {
                    Vec::new()
                } else {
                    keys.to_vec()
                },
                chain,
            });
        }
        hit
    }

    /// Consume a memoized text prompt block-hash chain populated by
    /// [`Self::match_ram_cached`] if its identity guard is still live and all
    /// hashing parameters match.
    pub(super) fn take_probed_text_chain(
        &self,
        tokens: &[u32],
        salt: u64,
        grid: usize,
        pass_invariant: bool,
        keys: &[Vec<u64>],
    ) -> Option<Vec<u64>> {
        let mut chains = self.probed_text_chains.borrow_mut();
        chains.retain(|entry| entry.tokens_guard.strong_count() > 0);
        let idx = chains
            .iter()
            .position(|entry| entry.matches(tokens, salt, grid, pass_invariant, keys))?;
        Some(chains.swap_remove(idx).chain)
    }

    /// Whether any stored state in RAM (or on disk when `include_disk`) is a
    /// media-bearing prefix cell for `salt`. Fast pre-check so brand-new cold
    /// images (and cross-salt requests) skip hashing and `prepare_chat`
    /// immediately and route straight to the exclusive barrier.
    pub(super) fn has_any_media_entry(&self, salt: u64, include_disk: bool) -> bool {
        self.store.entries().any(|entry| {
            entry.salt() == salt
                && (entry.ram().is_some_and(Cell::is_media)
                    || (include_disk
                        && entry.ram().is_none()
                        && is_media_extra_keys(entry.extra_keys())))
        })
    }

    /// Whether any RAM-resident media cell for `salt` matches `digests`: either
    /// an exact full match (`cell.media_digests == digests`) whose boundary
    /// does not split an image (`!cell.media_splits_image`) or whose split
    /// image stays cached in `vision.cache`, or a non-empty prefix match
    /// (`digests.starts_with(&cell.media_digests)`) whose remaining images —
    /// including a split last matched image when `cell.media_splits_image` —
    /// are cached in `vision.cache`.
    pub fn has_matching_media_ram(
        &self,
        digests: &[super::media::MediaDigest],
        salt: u64,
        vision_has_digest: impl Fn(usize) -> bool,
    ) -> bool {
        self.store.entries().any(|entry| {
            if entry.salt() != salt {
                return false;
            }
            let Some(cell) = entry.ram() else {
                return false;
            };
            if !cell.is_media() || cell.media_digests.is_empty() {
                return false;
            }
            if cell.media_digests == digests {
                return !cell.media_splits_image || vision_has_digest(digests.len() - 1);
            }
            if cell.media_digests.len() < digests.len() && digests.starts_with(&cell.media_digests)
            {
                let tail_start = if cell.media_splits_image {
                    cell.media_digests.len().saturating_sub(1)
                } else {
                    cell.media_digests.len()
                };
                return (tail_start..digests.len()).all(&vision_has_digest);
            }
            false
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn match_media_ram_in_alloc(
        &self,
        alloc: &mlx_paged_attn::BlockAllocator,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        grid: usize,
        min_depth: usize,
        digests: &[super::media::MediaDigest],
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        self.store
            .deepest_accepted_within_with_chain(lineage, chain, usize::MAX, |id| {
                let Some(entry) = self.store.get(id) else {
                    return false;
                };
                entry.depth() >= min_depth
                    && entry.ram().is_some_and(|cell| {
                        cell.grid == grid && cell.is_media() && cell.media_digests == digests
                    })
                    && alloc.all_cached(entry.chain())
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn match_partial_media_ram_in_alloc(
        &self,
        alloc: &mlx_paged_attn::BlockAllocator,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        grid: usize,
        spec: &super::media::MediaPrefixSpec,
        vision_covers: impl Fn(usize) -> bool,
    ) -> Option<StoreHit> {
        let max_depth = spec.last_image_end.checked_sub(1)?;
        if max_depth == 0 {
            return None;
        }
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        self.store
            .deepest_accepted_within_with_chain(lineage, chain, max_depth, |id| {
                let Some(entry) = self.store.get(id) else {
                    return false;
                };
                let depth = entry.depth();
                depth > 0
                    && entry.ram().is_some_and(|cell| {
                        cell.grid == grid
                            && cell.is_media()
                            && cell.media_digests == spec.digests_at(depth)
                    })
                    && vision_covers(depth)
                    && alloc.all_cached(entry.chain())
            })
    }

    /// Probe full-covering and partial-image RAM media states under a single
    /// allocator lock acquisition, returning the hit together with the exact
    /// `prefix_cache_removal_epoch` observed under that lock.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn match_media_or_partial_ram_with_chain_and_epoch(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        grid: usize,
        spec: &super::media::MediaPrefixSpec,
        vision_covers: impl Fn(usize) -> bool,
    ) -> (Option<StoreHit>, u64) {
        adapter.with_prefix_cache_probe(|alloc| {
            let epoch = alloc.prefix_cache_removal_epoch();
            let hit = self
                .match_media_ram_in_alloc(
                    alloc,
                    tokens,
                    keys,
                    chain,
                    salt,
                    grid,
                    spec.last_image_end,
                    &spec.digests,
                )
                .or_else(|| {
                    self.match_partial_media_ram_in_alloc(
                        alloc,
                        tokens,
                        keys,
                        chain,
                        salt,
                        grid,
                        spec,
                        vision_covers,
                    )
                });
            (hit, epoch)
        })
    }

    /// Like [`Self::match_media_ram`], reusing a precomputed block hash `chain`
    /// and holding a single allocator lock across candidate checks.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn match_media_ram_with_chain(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        grid: usize,
        min_depth: usize,
        digests: &[super::media::MediaDigest],
    ) -> Option<StoreHit> {
        adapter.with_prefix_cache_probe(|alloc| {
            self.match_media_ram_in_alloc(
                alloc, tokens, keys, chain, salt, grid, min_depth, digests,
            )
        })
    }

    /// The deepest RAM-resident media state at `depth >= min_depth` whose
    /// lineage is a strict prefix of `tokens` under `keys` and `salt`, matching
    /// `grid` and `digests`, AND whose entire KV block chain is currently hot
    /// in `adapter`. Pure read-only probe suitable for `scheduled_prefix_probe_for`
    /// and `try_prepare_cached_media_turn`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn match_media_ram(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        grid: usize,
        min_depth: usize,
        digests: &[super::media::MediaDigest],
    ) -> Option<StoreHit> {
        self.store.entries().next()?;
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        self.match_media_ram_with_chain(
            adapter, tokens, keys, &chain, salt, grid, min_depth, digests,
        )
    }

    /// Like [`Self::lookup_media_ram`], reusing a precomputed block hash
    /// `chain` (called after `prune` during `prime_prefix_state`).
    pub(super) fn lookup_media_ram_with_chain(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        min_depth: usize,
        digests: &[super::media::MediaDigest],
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        self.store
            .deepest_accepted_within_with_chain(lineage, chain, usize::MAX, |id| {
                let Some(entry) = self.store.get(id) else {
                    return false;
                };
                entry.depth() >= min_depth
                    && entry
                        .ram()
                        .is_some_and(|cell| cell.is_media() && cell.media_digests == digests)
            })
    }

    /// The deepest RAM-resident media state at `depth >= min_depth` matching
    /// `digests` (called after `prune` during `prime_prefix_state`).
    #[allow(dead_code)]
    pub(super) fn lookup_media_ram(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        min_depth: usize,
        digests: &[super::media::MediaDigest],
    ) -> Option<StoreHit> {
        self.store.entries().next()?;
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        self.lookup_media_ram_with_chain(tokens, keys, &chain, salt, min_depth, digests)
    }

    /// Like [`Self::match_partial_media_ram`], reusing a precomputed block hash
    /// `chain` and holding a single allocator lock across candidate checks.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn match_partial_media_ram_with_chain(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        grid: usize,
        spec: &super::media::MediaPrefixSpec,
        vision_covers: impl Fn(usize) -> bool,
    ) -> Option<StoreHit> {
        adapter.with_prefix_cache_probe(|alloc| {
            self.match_partial_media_ram_in_alloc(
                alloc,
                tokens,
                keys,
                chain,
                salt,
                grid,
                spec,
                vision_covers,
            )
        })
    }

    /// The deepest RAM-resident media state at `0 < depth < spec.last_image_end`
    /// whose lineage is a strict prefix of `tokens` under `keys` and `salt`,
    /// matching `grid` and `spec.digests_at(depth)`, whose entire KV block chain
    /// is currently hot in `adapter`, and satisfying `vision_covers(depth)`
    /// (every remaining image extending past `depth` is cached in `vision.cache`).
    /// Pure read-only probe suitable for `probe_stored_media_ram` and
    /// `probe_covering_media_prefix`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn match_partial_media_ram(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        grid: usize,
        spec: &super::media::MediaPrefixSpec,
        vision_covers: impl Fn(usize) -> bool,
    ) -> Option<StoreHit> {
        if self.store.entries().next().is_none() || spec.last_image_end <= 1 {
            return None;
        }
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        self.match_partial_media_ram_with_chain(
            adapter,
            tokens,
            keys,
            &chain,
            salt,
            grid,
            spec,
            vision_covers,
        )
    }

    /// Like [`Self::lookup_partial_media_ram`], reusing a precomputed block
    /// hash `chain` (called after `prune` during `prime_prefix_state`).
    pub(super) fn lookup_partial_media_ram_with_chain(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        spec: &super::media::MediaPrefixSpec,
        vision_covers: impl Fn(usize) -> bool,
    ) -> Option<StoreHit> {
        let max_depth = spec.last_image_end.checked_sub(1)?;
        if max_depth == 0 {
            return None;
        }
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        self.store
            .deepest_accepted_within_with_chain(lineage, chain, max_depth, |id| {
                let Some(entry) = self.store.get(id) else {
                    return false;
                };
                let depth = entry.depth();
                depth > 0
                    && entry.ram().is_some_and(|cell| {
                        cell.is_media() && cell.media_digests == spec.digests_at(depth)
                    })
                    && vision_covers(depth)
            })
    }

    /// The deepest RAM-resident media state at `0 < depth < spec.last_image_end`
    /// matching `spec.digests_at(depth)` and `vision_covers(depth)` (called
    /// after `prune` during `prime_prefix_state`).
    #[allow(dead_code)]
    pub(super) fn lookup_partial_media_ram(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        spec: &super::media::MediaPrefixSpec,
        vision_covers: impl Fn(usize) -> bool,
    ) -> Option<StoreHit> {
        if self.store.entries().next().is_none() || spec.last_image_end <= 1 {
            return None;
        }
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        self.lookup_partial_media_ram_with_chain(tokens, keys, &chain, salt, spec, vision_covers)
    }

    /// Like [`Self::lookup_ram`], reusing a precomputed block hash `chain`.
    pub(super) fn lookup_ram_with_chain(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        self.store
            .deepest_accepted_within_with_chain(lineage, chain, usize::MAX, |id| {
                self.store
                    .get(id)
                    .is_some_and(|entry| entry.ram().is_some())
            })
    }

    /// The deepest state with a RAM copy whose lineage is a strict prefix of
    /// `tokens`, whose blocks carry `keys` ([`pass_keys`]).
    #[allow(dead_code)]
    pub(super) fn lookup_ram(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
    ) -> Option<StoreHit> {
        self.store.entries().next()?;
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        self.lookup_ram_with_chain(tokens, keys, &chain, salt)
    }

    /// Like [`Self::disk_only_above`], reusing a precomputed block hash `chain`.
    pub(super) fn disk_only_above_with_chain(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        floor: usize,
    ) -> Vec<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        self.store
            .collect_matching_above_with_chain(lineage, chain, floor, |entry| entry.ram().is_none())
    }

    /// The states of `tokens` on disk only, deeper than `floor`, the deepest
    /// first.
    #[allow(dead_code)]
    pub(super) fn disk_only_above(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        floor: usize,
    ) -> Vec<StoreHit> {
        if self.store.entries().next().is_none() {
            return Vec::new();
        }
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let chain = self.store.compute_chain(lineage);
        self.disk_only_above_with_chain(tokens, keys, &chain, salt, floor)
    }

    /// Ends `seq`'s turn: the states it used become the newest of their
    /// class (Splash `StateCache::unuse`). What it published stays.
    pub(super) fn end_turn(&mut self, seq: SeqId) {
        self.clear_seq_draft_window(seq);
        if let Some(turn) = self.turns.remove(&seq) {
            if !turn.points.is_empty() && !turn.reached_replay {
                self.counters.missed_replay += 1;
            }
            if !turn.uses.is_empty() {
                let now = Instant::now();
                let mut touched = Vec::new();
                for block in turn.uses {
                    self.store.end_use(block);
                    for entry in self.store.entries() {
                        if entry.mark() == block && entry.ram().is_some() {
                            touched.push(entry.id());
                        }
                    }
                }
                for id in touched {
                    self.entry_last_used_at.insert(id, now);
                }
            }
        }
    }

    /// Builds a lazy eviction cursor that collects eligible RAM entries in one
    /// pass and sorts each tier at most once across an entire multi-victim plan:
    /// checkpoints first (ascending publication, zero `is_durable` calls), then
    /// ordinary states in stable ascending `last_used` order (yielding each
    /// durable entry immediately on first hit, and queuing non-durable
    /// non-media / media fallbacks already in ascending `last_used` order).
    fn victim_cursor(&self, skip: &[EntryId]) -> VictimCursor {
        let mut checkpoints = Vec::new();
        let mut ordinary = Vec::new();
        for entry in self.store.entries() {
            if entry.ram().is_none()
                || !entry.disk().is_none_or(|copy| copy.landed)
                || self.store.in_use(entry.mark())
                || skip.contains(&entry.id())
            {
                continue;
            }
            if entry.checkpoint() {
                checkpoints.push((entry.publication(), entry.id()));
            } else {
                ordinary.push((entry.last_used(), entry.id()));
            }
        }
        if checkpoints.len() > 1 {
            checkpoints.sort_by_key(|&(pub_seq, _)| pub_seq);
        }
        VictimCursor {
            checkpoints,
            ckpt_pos: 0,
            ordinary,
            ordinary_sorted: false,
            ord_pos: 0,
            non_media: std::collections::VecDeque::new(),
            media: std::collections::VecDeque::new(),
        }
    }

    /// The state memory gives up first: a checkpoint (oldest publication),
    /// else an ordinary state — preferring durable (SSD-backed) entries whose
    /// RAM drop is lossless, then non-media entries, then non-durable media
    /// entries, breaking ties by least recently used. Only a RAM copy with no
    /// disk write in flight, never one in use, nor one of `skip`.
    #[cfg(test)]
    fn victim_with(
        &self,
        skip: &[EntryId],
        is_durable: &impl Fn(&Entry<Cell>) -> bool,
    ) -> Option<EntryId> {
        self.victim_cursor(skip).next(&self.store, is_durable)
    }

    /// Bytes freed in `self.store` (plus any attached [`PackedDraftWindow`])
    /// if `id`'s RAM copy is released.
    fn entry_ram_gives(&self, id: EntryId) -> u64 {
        let base = self.store.get(id).map_or(0, |entry| {
            let lineage = if durable(entry) {
                lineage_bytes(entry.depth(), entry.chain().len())
            } else {
                0
            };
            entry.state_bytes().saturating_sub(lineage)
        });
        let dw = self
            .entry_draft_windows
            .get(&id)
            .map_or(0, StoredDraftWindow::nbytes);
        base.saturating_add(dw)
    }

    /// The states to drop so that `need` more bytes fit in `room`, and the
    /// bytes they hold; `None` when the states in use alone leave too
    /// little. Drops nothing. Uses `is_durable` to decide which entries get
    /// durable-first RAM eviction priority.
    pub(super) fn room_for_with(
        &self,
        room: u64,
        need: u64,
        is_durable: &impl Fn(&Entry<Cell>) -> bool,
    ) -> Option<(Vec<EntryId>, u64)> {
        if self.bytes().saturating_add(need) <= room {
            return Some((Vec::new(), 0));
        }
        let mut cursor = self.victim_cursor(&[]);
        let mut victims = Vec::new();
        let mut freed = 0u64;
        while self.bytes().saturating_sub(freed).saturating_add(need) > room {
            let id = cursor.next(&self.store, is_durable)?;
            freed = freed.saturating_add(self.entry_ram_gives(id));
            victims.push(id);
        }
        Some((victims, freed))
    }

    /// [`Self::room_for_with`] using [`durable`] as the durability check.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn room_for(&self, room: u64, need: u64) -> Option<(Vec<EntryId>, u64)> {
        self.room_for_with(room, need, &durable)
    }

    /// Memory gives up `id`'s RAM copy: a state whose whole chain is on disk
    /// stays there alone, any other goes.
    pub fn release(&mut self, id: EntryId) {
        self.entry_draft_windows.remove(&id);
        self.entry_last_used_at.remove(&id);
        if release(&mut self.store, &mut self.counters, id) {
            self.bump_probe_generation();
        }
    }

    /// Gives up RAM copies toward `shortfall` bytes; the bytes freed. Uses
    /// `is_durable` to decide which entries get durable-first eviction order.
    pub(super) fn reclaim_with(
        &mut self,
        shortfall: u64,
        is_durable: &impl Fn(&Entry<Cell>) -> bool,
    ) -> u64 {
        if shortfall == 0 {
            return 0;
        }
        let before = self.bytes();
        let mut cursor = self.victim_cursor(&[]);
        while before.saturating_sub(self.bytes()) < shortfall {
            let Some(id) = cursor.next(&self.store, is_durable) else {
                break;
            };
            self.release(id);
        }
        before.saturating_sub(self.bytes())
    }
}

/// Single-sort, lazy eviction cursor over [`States`], ensuring multi-victim
/// plans evaluate `is_durable` at most once per entry, sort at most once, and
/// check durability immediately before each release in [`States::reclaim_with`].
struct VictimCursor {
    checkpoints: Vec<(u64, EntryId)>,
    ckpt_pos: usize,
    ordinary: Vec<(u64, EntryId)>,
    ordinary_sorted: bool,
    ord_pos: usize,
    non_media: std::collections::VecDeque<EntryId>,
    media: std::collections::VecDeque<EntryId>,
}

impl VictimCursor {
    fn next(
        &mut self,
        store: &HybridStateStore<Cell>,
        is_durable: &impl Fn(&Entry<Cell>) -> bool,
    ) -> Option<EntryId> {
        if let Some(&(_, id)) = self.checkpoints.get(self.ckpt_pos) {
            self.ckpt_pos += 1;
            return Some(id);
        }
        if !self.ordinary_sorted {
            if self.ordinary.len() > 1 {
                // Stable sort by `last_used` ascending preserves store iteration
                // order on ties, matching `Iterator::min_by_key` exactly.
                self.ordinary.sort_by_key(|&(last_used, _)| last_used);
            }
            self.ordinary_sorted = true;
        }
        while let Some(&(_, id)) = self.ordinary.get(self.ord_pos) {
            self.ord_pos += 1;
            let Some(entry) = store.get(id) else {
                continue;
            };
            if is_durable(entry) {
                return Some(id);
            }
            if entry.ram().is_some_and(Cell::is_media) {
                self.media.push_back(id);
            } else {
                self.non_media.push_back(id);
            }
        }
        self.non_media
            .pop_front()
            .or_else(|| self.media.pop_front())
    }
}

/// [`States::release`] over the store and counters alone, while a turn is
/// borrowed. Returns `true` when an entry's RAM copy was dropped or removed.
pub(super) fn release(
    store: &mut HybridStateStore<Cell>,
    counters: &mut Counters,
    id: EntryId,
) -> bool {
    if store.get(id).is_some_and(durable) {
        let had_ram = store.get(id).is_some_and(|entry| entry.ram().is_some());
        store.drop_ram(id);
        if had_ram {
            counters.ram_dropped = counters.ram_dropped.saturating_add(1);
        }
        had_ram
    } else if store.remove(id) {
        counters.dropped_memory += 1;
        counters.ram_dropped = counters.ram_dropped.saturating_add(1);
        true
    } else {
        false
    }
}

/// A landed disk copy whose whole chain is on disk too: the state comes back
/// from there.
pub fn durable(entry: &Entry<Cell>) -> bool {
    entry
        .disk()
        .is_some_and(|copy| copy.landed && !copy.chain_owed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probed_text_chain_reuses_while_guard_live_and_invalidates_on_drop() {
        let states = States::with_user_open(Vec::new(), Vec::new());
        let tokens: Vec<u32> = (0..128).map(|i| 10 + i).collect();
        let keys = bf16_text_keys(&tokens);
        let salt = 42u64;
        let grid = 64usize;
        let expected_chain = states.store.compute_chain(Lineage {
            tokens: &tokens,
            extra_keys: &keys,
            salt,
        });

        let guard = std::sync::Arc::new(());
        states
            .probed_text_chains
            .borrow_mut()
            .push(CachedTextChain {
                tokens_guard: std::sync::Arc::downgrade(&guard),
                tokens_ptr: tokens.as_ptr() as usize,
                tokens_len: tokens.len(),
                salt,
                grid,
                pass_invariant: true,
                keys: Vec::new(),
                chain: expected_chain.clone(),
            });

        // Mismatched salt or grid must NOT consume the cached chain.
        assert!(
            states
                .take_probed_text_chain(&tokens, salt + 1, grid, true, &keys)
                .is_none()
        );
        assert!(
            states
                .take_probed_text_chain(&tokens, salt, grid + 32, true, &keys)
                .is_none()
        );

        // Matching probe while `guard` is live consumes the exact chain once.
        let taken = states
            .take_probed_text_chain(&tokens, salt, grid, true, &keys)
            .expect("live guard with matching parameters must hit");
        assert_eq!(taken, expected_chain);
        assert!(
            states
                .take_probed_text_chain(&tokens, salt, grid, true, &keys)
                .is_none(),
            "second take after consumption must miss"
        );

        // Dropping the identity guard immediately invalidates any cached entry
        // even for the exact same `(ptr, len)` (zero ABA risk).
        states
            .probed_text_chains
            .borrow_mut()
            .push(CachedTextChain {
                tokens_guard: std::sync::Arc::downgrade(&guard),
                tokens_ptr: tokens.as_ptr() as usize,
                tokens_len: tokens.len(),
                salt,
                grid,
                pass_invariant: true,
                keys: Vec::new(),
                chain: expected_chain,
            });
        drop(guard);
        assert!(
            states
                .take_probed_text_chain(&tokens, salt, grid, true, &keys)
                .is_none(),
            "dropped identity guard must never match even at the same pointer and length"
        );
    }

    fn dummy_cell(is_media: bool) -> Cell {
        Cell {
            grid: 64,
            layers: Vec::new(),
            draft: None,
            is_media,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        }
    }

    fn insert_dummy(
        states: &mut States,
        seed: u32,
        class: crate::disk_tier::store::StateClass,
        is_media: bool,
    ) -> EntryId {
        let tokens: Vec<u32> = (0..BLOCK_ROWS as u32).map(|i| seed * 100 + i).collect();
        states
            .store
            .insert(Lineage::text(&tokens, 0), dummy_cell(is_media), class)
            .unwrap()
            .id
    }

    #[test]
    fn victim_with_short_circuits_on_oldest_durable_entry() {
        use crate::disk_tier::store::StateClass;
        use std::cell::Cell as StdCell;

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let ids: Vec<EntryId> = (0..50)
            .map(|i| insert_dummy(&mut states, i, StateClass::Ordinary, false))
            .collect();

        // All durable: must stop after inspecting only the single oldest entry.
        let calls = StdCell::new(0usize);
        let victim = states.victim_with(&[], &|_| {
            calls.set(calls.get() + 1);
            true
        });
        assert_eq!(victim, Some(ids[0]));
        assert_eq!(
            calls.get(),
            1,
            "victim_with must stop immediately upon finding the oldest durable entry"
        );

        // First 3 non-durable, remaining 47 durable: must inspect exactly 4 entries.
        let calls = StdCell::new(0usize);
        let victim = states.victim_with(&[], &|entry| {
            calls.set(calls.get() + 1);
            entry.id() != ids[0] && entry.id() != ids[1] && entry.id() != ids[2]
        });
        assert_eq!(victim, Some(ids[3]));
        assert_eq!(
            calls.get(),
            4,
            "victim_with must scan in ascending last_used order and stop at the first durable hit"
        );

        // `room_for_with` needing 2 victims out of 50 durable entries must only call
        // `is_durable` once per victim (2 total, not 2 * 50).
        let entry_bytes = states.store.get(ids[0]).unwrap().state_bytes();
        let total_bytes = states.bytes();
        let need = entry_bytes * 2;
        let calls = StdCell::new(0usize);
        let (victims, freed) = states
            .room_for_with(total_bytes, need, &|_| {
                calls.set(calls.get() + 1);
                true
            })
            .expect("room_for_with must find 2 victims");
        assert_eq!(victims, vec![ids[0], ids[1]]);
        assert!(freed >= need);
        assert_eq!(
            calls.get(),
            2,
            "room_for_with must invoke is_durable once per durable victim"
        );
    }

    #[test]
    fn victim_with_preserves_checkpoint_and_media_protection_priority() {
        use crate::disk_tier::store::StateClass;
        use std::cell::Cell as StdCell;

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let media_oldest = insert_dummy(&mut states, 1, StateClass::Ordinary, true);
        let text_mid = insert_dummy(&mut states, 2, StateClass::Ordinary, false);
        let media_newest = insert_dummy(&mut states, 3, StateClass::Ordinary, true);
        let cp_older = insert_dummy(&mut states, 4, StateClass::Checkpoint, false);
        let cp_newer = insert_dummy(&mut states, 5, StateClass::Checkpoint, false);

        // 1. Checkpoints always go first by oldest publication, with 0 `is_durable` calls.
        let calls = StdCell::new(0usize);
        let v1 = states.victim_with(&[], &|_| {
            calls.set(calls.get() + 1);
            true
        });
        assert_eq!(v1, Some(cp_older));
        assert_eq!(
            calls.get(),
            0,
            "checkpoint eviction must not call is_durable"
        );

        let v2 = states.victim_with(&[cp_older], &|_| {
            calls.set(calls.get() + 1);
            true
        });
        assert_eq!(v2, Some(cp_newer));
        assert_eq!(calls.get(), 0);

        // 2. With checkpoints skipped and none durable, non-media goes before older media.
        let skip_cps = [cp_older, cp_newer];
        assert_eq!(states.victim_with(&skip_cps, &|_| false), Some(text_mid));

        // 3. With non-media also skipped, oldest media goes before newer media.
        assert_eq!(
            states.victim_with(&[cp_older, cp_newer, text_mid], &|_| false),
            Some(media_oldest)
        );

        // 4. A durable media entry (lossless RAM drop) outranks non-durable text and
        //    short-circuits on the very first check.
        let calls = StdCell::new(0usize);
        let v_durable_media = states.victim_with(&skip_cps, &|entry| {
            calls.set(calls.get() + 1);
            entry.id() == media_oldest
        });
        assert_eq!(v_durable_media, Some(media_oldest));
        assert_eq!(calls.get(), 1);
        assert_ne!(media_newest, media_oldest);
    }

    #[test]
    fn idle_demotion_retires_only_covered_checkpoints_and_keeps_media() {
        use crate::disk_tier::store::StateClass;

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let shallow: Vec<u32> = (0..BLOCK_ROWS as u32).map(|i| 100 + i).collect();
        let deep: Vec<u32> = (0..2 * BLOCK_ROWS as u32).map(|i| 100 + i).collect();
        let checkpoint = states
            .store
            .insert(
                Lineage::text(&shallow, 0),
                dummy_cell(false),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let replay = states
            .store
            .insert(
                Lineage::text(&deep, 0),
                dummy_cell(false),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let other: Vec<u32> = (0..BLOCK_ROWS as u32).map(|i| 700 + i).collect();
        let uncovered = states
            .store
            .insert(
                Lineage::text(&other, 0),
                dummy_cell(false),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let media = insert_dummy(&mut states, 9, StateClass::Ordinary, true);

        // The SSD check is true for the replay state and deliberately true
        // for the media state too: media stays regardless of durability.
        let intacts = |entry: &Entry<Cell>| entry.id() == replay || entry.id() == media;
        let plan = states.plan_idle_demotion(&intacts);
        assert_eq!(plan.durable, vec![replay]);
        assert_eq!(plan.checkpoints, vec![checkpoint]);
        let media_chain = states.store.get(media).unwrap().chain().to_vec();
        let replay_chain = states.store.get(replay).unwrap().chain().to_vec();
        let checkpoint_chain = states.store.get(checkpoint).unwrap().chain().to_vec();
        let uncovered_chain = states.store.get(uncovered).unwrap().chain().to_vec();
        assert!(media_chain.iter().all(|hash| plan.keep.contains(hash)));
        assert!(
            uncovered_chain.iter().all(|hash| plan.keep.contains(hash)),
            "an uncovered checkpoint stays RAM-resident with its chain"
        );
        assert!(replay_chain.iter().all(|hash| !plan.keep.contains(hash)));
        assert!(
            checkpoint_chain
                .iter()
                .all(|hash| !plan.keep.contains(hash))
        );

        // A state used by a live turn is never demoted; the checkpoint is
        // still covered by that deeper intact SSD state.
        let mark = states.store.get(replay).unwrap().mark();
        states.store.use_state(mark);
        let plan = states.plan_idle_demotion(&intacts);
        assert!(plan.durable.is_empty());
        assert_eq!(plan.checkpoints, vec![checkpoint]);
        let kept: Vec<u64> = states.store.get(replay).unwrap().chain().to_vec();
        assert!(kept.iter().all(|hash| plan.keep.contains(hash)));
    }

    #[test]
    fn per_owner_demotion_skips_unaged_and_disk_only_ssd_intact_probes() {
        use crate::disk_tier::store::StateClass;
        use std::cell::Cell as StdCell;

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let deep: Vec<u32> = (0..(BLOCK_ROWS * 2) as u32).map(|i| 200 + i).collect();
        let ckpt = states
            .store
            .insert(
                Lineage::text(&deep[..BLOCK_ROWS], 0),
                dummy_cell(false),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let cover = states
            .store
            .insert(
                Lineage::text(&deep, 0),
                dummy_cell(false),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let unrelated_disk = insert_dummy(&mut states, 42, StateClass::Ordinary, false);
        // Simulate an already-demoted disk-only entry (`ram().is_none()`).
        assert!(states.store.drop_ram(unrelated_disk).is_some());

        let now = Instant::now();
        let delay = Duration::from_secs(10);
        states.touch_entry(ckpt, now);
        states.touch_entry(cover, now);

        // 1. When nothing is aged past `delay`, zero `ssd_intact` probes run.
        let probes = StdCell::new(0usize);
        let (durable, checkpoints) =
            states.plan_per_owner_ram_demotion(now + Duration::from_secs(5), delay, &|_| {
                probes.set(probes.get() + 1);
                true
            });
        assert!(durable.is_empty());
        assert!(checkpoints.is_empty());
        assert_eq!(
            probes.get(),
            0,
            "unaged entries must not trigger any ssd_intact probe"
        );

        // 2. When `cover` is aged and durable, only `cover` is probed (not
        //    `unrelated_disk` or the unaged `ckpt`).
        states.touch_entry(ckpt, now + Duration::from_secs(15));
        let probes = StdCell::new(0usize);
        let (durable, checkpoints) =
            states.plan_per_owner_ram_demotion(now + Duration::from_secs(15), delay, &|entry| {
                probes.set(probes.get() + 1);
                entry.id() == cover || entry.id() == unrelated_disk
            });
        assert_eq!(durable, vec![cover]);
        assert!(checkpoints.is_empty());
        assert_eq!(
            probes.get(),
            1,
            "only the aged RAM candidate should be probed when no checkpoints are aged"
        );

        // 3. When `ckpt` is aged and `cover` is disk-only (still intact on SSD),
        //    `ckpt` is retired while `unrelated_disk` (non-matching prefix) is never probed.
        assert!(states.store.drop_ram(cover).is_some());
        states.remove_entry_timestamp(cover);
        let probed_ids = std::cell::RefCell::new(Vec::new());
        let (durable, checkpoints) =
            states.plan_per_owner_ram_demotion(now + Duration::from_secs(30), delay, &|entry| {
                probed_ids.borrow_mut().push(entry.id());
                entry.id() == cover || entry.id() == unrelated_disk
            });
        assert!(durable.is_empty());
        assert_eq!(checkpoints, vec![ckpt]);
        let probed = probed_ids.into_inner();
        assert!(probed.contains(&ckpt));
        assert!(probed.contains(&cover));
        assert!(
            !probed.contains(&unrelated_disk),
            "unrelated disk-only entries must not be probed during checkpoint cover check"
        );

        // 4. Multiple uncovered checkpoints + deeper unrelated disk-only entries:
        //    no valid cover exists -> zero checkpoints retired, zero probes on
        //    deeper unrelated disk-only entries, and `cover` probed at most once.
        let deep_b: Vec<u32> = (0..(BLOCK_ROWS * 3) as u32).map(|i| 500 + i).collect();
        let ckpt_b1 = states
            .store
            .insert(
                Lineage::text(&deep_b[..BLOCK_ROWS], 0),
                dummy_cell(false),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let ckpt_b2 = states
            .store
            .insert(
                Lineage::text(&deep_b[..BLOCK_ROWS * 2], 0),
                dummy_cell(false),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let deeper_unrelated_toks: Vec<u32> =
            (0..(BLOCK_ROWS * 4) as u32).map(|i| 900 + i).collect();
        let deeper_unrelated_disk = states
            .store
            .insert(
                Lineage::text(&deeper_unrelated_toks, 0),
                dummy_cell(false),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        assert!(states.store.drop_ram(deeper_unrelated_disk).is_some());
        states.touch_entry(ckpt_b1, now);
        states.touch_entry(ckpt_b2, now);

        let probed_no_cover = std::cell::RefCell::new(Vec::new());
        let (durable, checkpoints) =
            states.plan_per_owner_ram_demotion(now + Duration::from_secs(30), delay, &|entry| {
                probed_no_cover.borrow_mut().push(entry.id());
                false
            });
        assert!(durable.is_empty());
        assert!(checkpoints.is_empty());
        let probed = probed_no_cover.into_inner();
        assert!(
            !probed.contains(&deeper_unrelated_disk),
            "deeper unrelated disk-only entries must be rejected by root index before ssd_intact"
        );
        assert_eq!(
            probed.iter().filter(|&&id| id == cover).count(),
            1,
            "potential covering entry must be probed at most once even when not intact"
        );

        // When a single deeper cover for lineage B IS intact, both checkpoints
        // in lineage B are retired in one pass while unrelated entries stay unprobed.
        let cover_b = states
            .store
            .insert(
                Lineage::text(&deep_b, 0),
                dummy_cell(false),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        assert!(states.store.drop_ram(cover_b).is_some());
        let probed_multi = std::cell::RefCell::new(Vec::new());
        let (durable, checkpoints) =
            states.plan_per_owner_ram_demotion(now + Duration::from_secs(30), delay, &|entry| {
                probed_multi.borrow_mut().push(entry.id());
                entry.id() == cover_b
            });
        assert!(durable.is_empty());
        assert_eq!(checkpoints, vec![ckpt_b1, ckpt_b2]);
        let probed = probed_multi.into_inner();
        assert!(
            !probed.contains(&deeper_unrelated_disk),
            "deeper unrelated disk-only entries must not be probed when lineage B is covered"
        );
        assert_eq!(
            probed.iter().filter(|&&id| id == cover_b).count(),
            1,
            "shared covering entry must be probed once to retire both checkpoints"
        );

        // 5. Same-salt branches sharing a long prefix that diverge right at the
        //    checkpoint block must reject in O(1) via terminal-hash lookup
        //    without triggering any `ssd_intact` probes on diverging branches.
        let mut diverging_ids = Vec::new();
        for branch_idx in 0..8u32 {
            let mut toks = deep_b[..BLOCK_ROWS * 3].to_vec();
            // Diverge in block 2 (before `ckpt_b2` at 2*BLOCK_ROWS) and stay
            // deeper than `ckpt_b2` (depth 3*BLOCK_ROWS).
            toks[BLOCK_ROWS * 2 - 1] = 10_000 + branch_idx;
            toks[BLOCK_ROWS * 3 - 1] = 20_000 + branch_idx;
            let id = states
                .store
                .insert(
                    Lineage::text(&toks, 0),
                    dummy_cell(false),
                    StateClass::Ordinary,
                )
                .unwrap()
                .id;
            assert!(states.store.drop_ram(id).is_some());
            diverging_ids.push(id);
        }
        // Only keep `ckpt_b2` aged so `ckpt_b1` (depth 1*BLOCK_ROWS, shared by
        // the branches) is not a candidate and `ckpt_b2` (depth 2*BLOCK_ROWS,
        // diverged in block 2) has zero terminal-hash matches among the branches.
        states.touch_entry(ckpt, now + Duration::from_secs(30));
        states.touch_entry(ckpt_b1, now + Duration::from_secs(30));
        states.touch_entry(ckpt_b2, now);
        let probed_div = std::cell::RefCell::new(Vec::new());
        let (durable, checkpoints) =
            states.plan_per_owner_ram_demotion(now + Duration::from_secs(30), delay, &|entry| {
                probed_div.borrow_mut().push(entry.id());
                false
            });
        assert!(durable.is_empty());
        assert!(checkpoints.is_empty());
        let probed = probed_div.into_inner();
        for div_id in &diverging_ids {
            assert!(
                !probed.contains(div_id),
                "shared-prefix branch diverging before checkpoint must not trigger ssd_intact probe"
            );
        }
        assert!(probed.contains(&ckpt_b2));
        assert_eq!(
            probed.iter().filter(|&&id| id == cover_b).count(),
            1,
            "only the true prefix-matching cover should be probed"
        );
    }

    #[test]
    fn draft_context_window_ram_disk_roundtrip_and_context_restore() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;
        use crate::models::qwen3_5::config::Qwen3_5Config;
        use crate::models::qwen3_5::dflash2::{
            DFlash2ContextCache, tiny_dflash2_model_for_stepper_test,
        };

        let target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 256,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let draft =
            Arc::new(tiny_dflash2_model_for_stepper_test(&target).expect("tiny DFlash2 model"));
        let width = draft.config.context_width();
        let slots = draft.config.sliding_window as u32; // 8
        let ring_rows = draft.config.sliding_window - 1; // 7
        let cached = BLOCK_ROWS; // 32 (> slots, exercises ring wrap)

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let fusion_fp = states
            .draft_fusion_fingerprint_for(Some(&draft))
            .expect("32-byte DFlash2 fusion fingerprint");

        let mut raw_bf16 = Vec::with_capacity(cached * width as usize);
        for r in 0..cached {
            for c in 0..width as usize {
                let v = ((r as f32 + 1.0) * 0.17 + (c as f32) * 0.09).sin();
                raw_bf16.push(half::bf16::from_f32(v).to_bits());
            }
        }
        let fused = MxArray::from_bfloat16(&raw_bf16, &[cached as i64, width as i64]).unwrap();
        let mut live_win = DraftContextWindow::new(width, slots).unwrap();
        live_win.store_rows(&fused, 0).unwrap();
        assert_eq!(live_win.begin(), cached as u32 - slots);
        assert_eq!(live_win.end(), cached as u32);

        let packed = Arc::new(
            PackedDraftWindow::from_window(&live_win, fusion_fp)
                .unwrap()
                .expect("non-empty packed window"),
        );
        assert_eq!(packed.begin(), cached as u32 - slots);
        assert_eq!(packed.end(), cached as u32);
        assert_eq!(packed.valid_len(), slots);
        assert_eq!(packed.fusion_fingerprint(), &fusion_fp);
        assert!(packed.matches_draft(&draft.config));
        assert!(packed.matches_draft_with_fingerprint(&draft.config, &fusion_fp));

        // RAM States storage + byte accounting.
        let lineage: Vec<u32> = (0..cached as u32).map(|i| (i % 29) + 3).collect();
        let conv = MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap();
        let cell = Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(conv),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let id = states
            .store
            .insert(Lineage::text(&lineage, 7), cell, StateClass::Ordinary)
            .unwrap()
            .id;
        let base_bytes = states.store.bytes().state_bytes;
        states.set_entry_draft_window(id, Arc::clone(&packed));
        assert_eq!(states.bytes(), base_bytes + packed.nbytes());
        assert_eq!(states.entry_draft_windows_bytes(), packed.nbytes());
        assert_eq!(states.entry_draft_window(id), Some(Arc::clone(&packed)));

        // Disk Q4DW trailer roundtrip + backward compatibility with trailer-less v5.
        let stored_cell = states.store.get(id).unwrap().ram().unwrap();
        let trailer_bytes =
            super::super::prefix_disk::draft_window_trailer_bytes(width, slots) as usize;
        let mut buf = vec![0u8; 4096 + trailer_bytes];
        assert!(
            super::super::prefix_disk::encode_cell_with_draft_window_into(
                stored_cell,
                Some(&packed),
                &mut buf,
            )
            .unwrap()
        );
        let (decoded_cell, decoded_window) =
            super::super::prefix_disk::decode_cell_with_draft_window(&buf, 1, false, Vec::new())
                .expect("decode cell with Q4DW trailer");
        assert_eq!(decoded_cell.grid, 64);
        let decoded_packed = decoded_window.expect("Q4DW trailer must roundtrip");
        assert_eq!(decoded_packed, *packed);

        // Old trailer-less v5 buffer still decodes cleanly with `draft_window = None`.
        let mut old_buf = vec![0u8; 4096];
        assert!(super::super::prefix_disk::encode_cell_into(stored_cell, &mut old_buf).unwrap());
        let (old_cell, old_window) = super::super::prefix_disk::decode_cell_with_draft_window(
            &old_buf,
            1,
            false,
            Vec::new(),
        )
        .expect("trailer-less v5 record must still decode");
        assert_eq!(old_cell.grid, 64);
        assert!(old_window.is_none());

        // Restore DFlash2ContextCache from disk-decoded PackedDraftWindow.
        let restored = restore_dflash2_context_from_packed(
            DFlash2ContextCache::new(&draft.config),
            &draft,
            &decoded_packed,
            &lineage,
        )
        .expect("restore DFlash2ContextCache from packed window");
        assert_eq!(restored.logical_len(), cached as i32);
        assert_eq!(restored.token_history(), lineage.as_slice());
        let views = restored.window_views();
        assert_eq!(views.len(), draft.config.num_hidden_layers);
        let (k, v) = views[0]
            .as_ref()
            .expect("restored K/V view must be populated");
        assert_eq!(k.shape_at(2).unwrap() as usize, ring_rows);
        assert_eq!(v.shape_at(2).unwrap() as usize, ring_rows);
        let k_vals = k.astype(DType::Float32).unwrap().to_float32().unwrap();
        let v_vals = v.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert!(k_vals.iter().all(|x| x.is_finite()));
        assert!(v_vals.iter().all(|x| x.is_finite()));
        assert!(
            k_vals.iter().any(|&x| x.abs() > 1e-6) && v_vals.iter().any(|&x| x.abs() > 1e-6),
            "restored K/V rows must contain non-zero projected values"
        );

        // Releasing RAM drops the paired PackedDraftWindow and restores byte accounting.
        states.release(id);
        assert!(states.entry_draft_window(id).is_none());
        assert_eq!(states.entry_draft_windows_bytes(), 0);
        assert_eq!(states.bytes(), 0);
    }

    #[test]
    fn device_draft_window_detaches_without_aliasing_and_lazily_packs_to_host() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;

        let width = DRAFT_CONTEXT_GROUP;
        let slots = 8u32;
        let first_rows = BLOCK_ROWS;
        let second_rows = 4usize;

        let make_fused = |rows: usize, bias: f32| {
            let mut raw = Vec::with_capacity(rows * width as usize);
            for r in 0..rows {
                for c in 0..width as usize {
                    let v = ((r as f32 + bias) * 0.21 + (c as f32) * 0.07).sin();
                    raw.push(half::bf16::from_f32(v).to_bits());
                }
            }
            MxArray::from_bfloat16(&raw, &[rows as i64, width as i64]).unwrap()
        };

        let mut live = DraftContextWindow::new(width, slots).unwrap();
        live.store_rows(&make_fused(first_rows, 1.0), 0).unwrap();
        let fp = [0xA5u8; 32];
        let expected_at_32 = PackedDraftWindow::from_window(&live, fp)
            .unwrap()
            .expect("non-empty window at 32");

        // Detach a zero-sync device snapshot, then mutate `live` with further
        // rows: the detached snapshot must keep row 32's exact bytes.
        let frozen = live.detach_snapshot().unwrap();
        live.store_rows(&make_fused(second_rows, 9.0), first_rows as u32)
            .unwrap();
        assert_eq!(live.end(), (first_rows + second_rows) as u32);
        assert_eq!(frozen.end(), first_rows as u32);

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let lineage_ord: Vec<u32> = (0..first_rows as u32).map(|i| 10 + i).collect();
        let lineage_cp: Vec<u32> = (0..first_rows as u32).map(|i| 200 + i).collect();
        let make_cell = || Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let ord_id = states
            .store
            .insert(
                Lineage::text(&lineage_ord, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let cp_id = states
            .store
            .insert(
                Lineage::text(&lineage_cp, 1),
                make_cell(),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let frozen_cp = live.detach_snapshot().unwrap();

        let base_bytes = states.store.bytes().state_bytes;
        states.set_entry_draft_window_device(ord_id, frozen, fp);
        states.set_entry_draft_window_device(cp_id, frozen_cp, fp);
        let expected_dw_bytes = DraftContextWindow::bytes(width, slots);
        assert_eq!(states.entry_draft_window_bytes(ord_id), expected_dw_bytes);
        assert_eq!(states.entry_draft_windows_bytes(), expected_dw_bytes * 2);
        assert_eq!(states.bytes(), base_bytes + expected_dw_bytes * 2);
        assert!(matches!(
            states.entry_stored_draft_window(ord_id),
            Some(StoredDraftWindow::Device { .. })
        ));

        // When `draft_window_pack_min_age` has not elapsed, encode map skips
        // packing fresh `Device` snapshots (zero mid-decode sync).
        states.draft_window_pack_min_age = Some(Duration::from_secs(60));
        assert!(states.build_cell_draft_window_encode_map(true).is_empty());
        assert!(matches!(
            states.entry_stored_draft_window(ord_id),
            Some(StoredDraftWindow::Device { .. })
        ));

        // Without min-age deferral (e.g. turn close / flush), ordinary entries
        // pack in place to `Host` with exact bytes while disposable checkpoints
        // stay unpacked (never written to SSD).
        states.draft_window_pack_min_age = None;
        let encode_map = states.build_cell_draft_window_encode_map(true);
        let ord_key = cell_encode_key(states.store.get(ord_id).unwrap().ram().unwrap()).unwrap();
        assert_eq!(encode_map.len(), 1);
        assert_eq!(*encode_map[&ord_key], expected_at_32);
        assert!(matches!(
            states.entry_stored_draft_window(ord_id),
            Some(StoredDraftWindow::Host(_))
        ));
        assert!(matches!(
            states.entry_stored_draft_window(cp_id),
            Some(StoredDraftWindow::Device { .. })
        ));
        assert_eq!(states.entry_draft_windows_bytes(), expected_dw_bytes * 2);
    }

    #[test]
    fn seq_prefix_breakpoints_align_and_plan_durable_head_points() {
        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let seq: SeqId = 7;
        let prompt_len = 256usize;
        let tokens: Vec<u32> = (0..prompt_len as u32).map(|i| 100 + i).collect();

        states.set_seq_prefix_breakpoints(
            seq,
            prompt_len as u32,
            &[0, 15, 33, 64, 95, 192, 256, 512],
        );
        assert_eq!(states.seq_prefix_breakpoints(seq), &[32, 64, 192]);

        let anchors = states.anchors_for_seq(Some(seq), &tokens);
        assert_eq!(anchors, vec![32, 64, 192]);

        let ends = pass_ends_from(0, prompt_len, &anchors, |_| 512);
        assert_eq!(ends, vec![32, 64, 192, 256]);

        let replay = 224usize;
        let points = plan_points_with_anchors(0, replay, &ends, 64, CHECKPOINT_INTERVAL, &anchors);
        assert_eq!(
            points,
            vec![
                Point {
                    row: 32,
                    checkpoint: false,
                    head: true,
                },
                Point {
                    row: 64,
                    checkpoint: false,
                    head: true,
                },
                Point {
                    row: 192,
                    checkpoint: false,
                    head: true,
                },
                Point {
                    row: 224,
                    checkpoint: false,
                    head: false,
                },
            ]
        );

        states.clear_seq_prefix_breakpoints(seq);
        assert!(states.seq_prefix_breakpoints(seq).is_empty());
    }

    #[test]
    fn draft_window_fusion_fingerprint_mismatch_discards_window_and_invalidates_cache() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;
        use crate::models::qwen3_5::config::Qwen3_5Config;
        use crate::models::qwen3_5::dflash2::tiny_dflash2_model_for_stepper_test;

        let target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 256,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        // Two distinct DFlash2 drafts with identical geometry (width=64, slots=8)
        // but different fusion weights -> distinct 32-byte fusion fingerprints.
        let draft_a =
            Arc::new(tiny_dflash2_model_for_stepper_test(&target).expect("tiny DFlash2 model A"));
        let draft_b =
            Arc::new(tiny_dflash2_model_for_stepper_test(&target).expect("tiny DFlash2 model B"));
        let width = draft_a.config.context_width();
        let slots = draft_a.config.sliding_window as u32;
        assert_eq!(width, draft_b.config.context_width());
        assert_eq!(slots, draft_b.config.sliding_window as u32);

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let fp_a = states
            .draft_fusion_fingerprint_for(Some(&draft_a))
            .expect("fp_a");
        assert_eq!(
            states.draft_fusion_fingerprint_for(Some(&draft_a)),
            Some(fp_a),
            "repeat lookup for same Arc must hit cache"
        );

        let fused =
            MxArray::ones(&[BLOCK_ROWS as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let mut live = DraftContextWindow::new(width, slots).unwrap();
        live.store_rows(&fused, 0).unwrap();
        let packed_a = Arc::new(
            PackedDraftWindow::from_window(&live, fp_a)
                .unwrap()
                .expect("packed_a"),
        );
        let device_a = live.detach_snapshot().unwrap();
        states.draft_windows.insert(1, live);
        states.set_restored_draft_window(1, Arc::clone(&packed_a));

        let lineage: Vec<u32> = (0..BLOCK_ROWS as u32).map(|i| 5 + i).collect();
        let cell = Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let id = states
            .store
            .insert(Lineage::text(&lineage, 3), cell, StateClass::Ordinary)
            .unwrap()
            .id;
        states.set_entry_draft_window_device(id, device_a, fp_a);

        // Swapping to draft_b invalidates the cached fingerprint and clears
        // live per-sequence draft windows while leaving RAM entry windows
        // tagged with draft_a's fingerprint for mismatch rejection on restore.
        let fp_b = states
            .draft_fusion_fingerprint_for(Some(&draft_b))
            .expect("fp_b");
        assert_ne!(fp_a, fp_b);
        assert!(states.draft_windows.is_empty());
        assert!(states.peek_restored_draft_window(1).is_none());

        let stored = states
            .entry_stored_draft_window(id)
            .expect("device draft window still attached to entry");
        assert!(stored.matches_draft(&draft_b.config));
        assert!(
            !stored.matches_draft_with_fingerprint(&draft_b.config, &fp_b),
            "Device draft window tagged with draft_a must fail draft_b fingerprint check"
        );
        assert!(stored.matches_draft_with_fingerprint(&draft_a.config, &fp_a));

        // Encode Q4DW v2 trailer to disk buffer and verify roundtrip + mismatch detection.
        let stored_cell = states.store.get(id).unwrap().ram().unwrap();
        let trailer_bytes =
            super::super::prefix_disk::draft_window_trailer_bytes(width, slots) as usize;
        let mut buf = vec![0u8; 4096 + trailer_bytes];
        assert!(
            super::super::prefix_disk::encode_cell_with_draft_window_into(
                stored_cell,
                Some(&packed_a),
                &mut buf,
            )
            .unwrap()
        );
        let (decoded_cell, decoded_dw) =
            super::super::prefix_disk::decode_cell_with_draft_window(&buf, 1, false, Vec::new())
                .expect("Q4DW v2 payload must decode");
        assert_eq!(decoded_cell.grid, 64);
        let decoded_packed = decoded_dw.expect("Q4DW v2 trailer must be present");
        assert_eq!(decoded_packed.fusion_fingerprint(), &fp_a);
        assert!(decoded_packed.matches_draft(&draft_b.config));
        assert!(
            !decoded_packed.matches_draft_with_fingerprint(&draft_b.config, &fp_b),
            "same-geometry Q4DW trailer from draft_a must be rejected for draft_b while keeping valid target Cell"
        );

        // Clearing draft clears cached fingerprint and returns None.
        assert_eq!(states.draft_fusion_fingerprint_for(None), None);
    }

    #[test]
    fn device_draft_window_pack_fails_closed_on_gpu_sync_error_and_respects_min_age() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;

        let width = DRAFT_CONTEXT_GROUP;
        let slots = 8u32;
        let rows = BLOCK_ROWS;
        let fp = [0x5Au8; 32];

        let fused = MxArray::ones(&[rows as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let make_cell = || Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let make_device_snapshot = || {
            let mut win = DraftContextWindow::new(width, slots).unwrap();
            win.store_rows(&fused, 0).unwrap();
            win.detach_snapshot().unwrap()
        };

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let lineage_a: Vec<u32> = (0..rows as u32).map(|i| 100 + i).collect();
        let lineage_b: Vec<u32> = (0..rows as u32).map(|i| 300 + i).collect();
        let lineage_c: Vec<u32> = (0..rows as u32).map(|i| 500 + i).collect();
        let id_a = states
            .store
            .insert(
                Lineage::text(&lineage_a, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let id_b = states
            .store
            .insert(
                Lineage::text(&lineage_b, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let id_c = states
            .store
            .insert(
                Lineage::text(&lineage_c, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;

        states.set_entry_draft_window_device(id_a, make_device_snapshot(), fp);
        assert!(matches!(
            states.entry_stored_draft_window(id_a),
            Some(StoredDraftWindow::Device {
                gpu_verified: false,
                ..
            })
        ));

        // 1. When `min_age` defers all `Device` entries, `build_cell_draft_window_encode_map(true)`
        //    must NOT trigger `synchronize_checked` at all.
        {
            let _fail = crate::array::fail_native_call_at(
                "qwen4::draft_window_pack::sync",
                "simulated Metal draft window sync failure",
            );
            states.draft_window_pack_min_age = Some(Duration::from_secs(60));
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            assert!(
                states.build_cell_draft_window_encode_map(true).is_empty(),
                "min_age-deferred Device entry must be skipped"
            );
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                0,
                "min_age-deferred Device entry must not trigger synchronize_checked"
            );
            assert!(
                matches!(
                    states.entry_stored_draft_window(id_a),
                    Some(StoredDraftWindow::Device {
                        gpu_verified: false,
                        ..
                    })
                ),
                "min_age-deferred Device entry must remain intact and unverified"
            );

            // 2. Once eligible (`min_age = None`), `build_cell_draft_window_encode_map(true)`
            //    calls `synchronize_checked("qwen4::draft_window_pack::sync")`. On sync
            //    failure, the unverified Device window is discarded (empty encode map)
            //    while the target `Cell` in `states.store` remains intact.
            states.draft_window_pack_min_age = None;
            assert!(
                states.build_cell_draft_window_encode_map(true).is_empty(),
                "sync failure must prevent packing Device window into encode map"
            );
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "eligible unverified Device entry must trigger synchronize_checked once"
            );
            assert!(
                states.entry_stored_draft_window(id_a).is_none(),
                "unverified Device draft window must be discarded after sync failure"
            );
            assert!(
                states.store.get(id_a).and_then(|e| e.ram()).is_some(),
                "target prefix Cell in states.store must remain intact after sync failure"
            );
        }

        // 3. `pack_entry_draft_window` also validates via `synchronize_checked` and
        //    discards the unverified Device window on failure while keeping `Cell` intact.
        states.set_entry_draft_window_device(id_b, make_device_snapshot(), fp);
        {
            let _fail = crate::array::fail_native_call_at(
                "qwen4::draft_window_pack::sync",
                "simulated Metal draft window pack sync failure",
            );
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            assert!(
                states.pack_entry_draft_window(id_b).is_none(),
                "pack_entry_draft_window must return None on GPU sync failure"
            );
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "pack_entry_draft_window must invoke synchronize_checked for unverified Device entry"
            );
            assert!(
                states.entry_stored_draft_window(id_b).is_none(),
                "unverified Device draft window must be discarded on pack sync failure"
            );
            assert!(
                states.store.get(id_b).and_then(|e| e.ram()).is_some(),
                "target prefix Cell in states.store must remain intact on pack sync failure"
            );
        }

        // 4. Clean sync verifies all currently resident `Device` windows so a sibling
        //    packs without issuing a second GPU sync.
        states.set_entry_draft_window_device(id_b, make_device_snapshot(), fp);
        states.set_entry_draft_window_device(id_c, make_device_snapshot(), fp);
        crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
        assert!(states.pack_entry_draft_window(id_b).is_some());
        assert_eq!(
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
            1
        );
        assert!(matches!(
            states.entry_stored_draft_window(id_c),
            Some(StoredDraftWindow::Device {
                gpu_verified: true,
                ..
            })
        ));
        assert!(states.pack_entry_draft_window(id_c).is_some());
        assert_eq!(
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
            1,
            "already-verified sibling Device window must pack with zero extra syncs"
        );
    }

    #[test]
    fn clear_active_draft_windows_and_restore_context_enforces_fusion_fingerprint() {
        use crate::array::DType;
        use crate::models::qwen3_5::config::Qwen3_5Config;
        use crate::models::qwen3_5::dflash2::{
            DFlash2ContextCache, tiny_dflash2_model_for_stepper_test,
        };

        let target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 256,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let draft_a =
            Arc::new(tiny_dflash2_model_for_stepper_test(&target).expect("tiny DFlash2 model A"));
        let draft_b =
            Arc::new(tiny_dflash2_model_for_stepper_test(&target).expect("tiny DFlash2 model B"));
        let fp_a = draft_a.context_fusion_fingerprint_32().expect("fp_a");
        let fp_b = draft_b.context_fusion_fingerprint_32().expect("fp_b");
        assert_ne!(fp_a, fp_b);

        let width = draft_a.config.context_width();
        let slots = draft_a.config.sliding_window as u32;
        let cached = BLOCK_ROWS;
        let lineage: Vec<u32> = (0..cached as u32).map(|i| (i % 29) + 3).collect();

        let fused = MxArray::ones(&[cached as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let mut live = DraftContextWindow::new(width, slots).unwrap();
        live.store_rows(&fused, 0).unwrap();
        let packed_a = Arc::new(
            PackedDraftWindow::from_window(&live, fp_a)
                .unwrap()
                .expect("packed_a"),
        );
        let packed_b = Arc::new(
            PackedDraftWindow::from_window(&live, fp_b)
                .unwrap()
                .expect("packed_b"),
        );

        // 1. `clear_active_draft_windows()` clears `draft_windows`,
        //    `restored_draft_windows`, and cached `draft_fusion_fingerprint`.
        let mut states = States::with_user_open(Vec::new(), Vec::new());
        assert_eq!(
            states.draft_fusion_fingerprint_for(Some(&draft_a)),
            Some(fp_a)
        );
        assert!(states.draft_fusion_fingerprint.is_some());
        states.draft_windows.insert(1, live);
        states.set_restored_draft_window(1, Arc::clone(&packed_a));
        assert!(!states.draft_windows.is_empty());
        assert!(states.peek_restored_draft_window(1).is_some());

        states.clear_active_draft_windows();
        assert!(
            states.draft_windows.is_empty(),
            "clear_active_draft_windows must clear draft_windows"
        );
        assert!(
            states.restored_draft_windows.is_empty(),
            "clear_active_draft_windows must clear restored_draft_windows"
        );
        assert!(
            states.draft_fusion_fingerprint.is_none(),
            "clear_active_draft_windows must clear cached draft_fusion_fingerprint"
        );

        // 2. `restore_dflash2_context_from_packed` rejects a same-geometry
        //    `PackedDraftWindow` with a mismatched `fusion_fingerprint` and
        //    accepts one matching `model.context_fusion_fingerprint_32()`.
        assert!(packed_a.matches_draft(&draft_b.config));
        let err = match restore_dflash2_context_from_packed(
            DFlash2ContextCache::new(&draft_b.config),
            &draft_b,
            &packed_a,
            &lineage,
        ) {
            Ok(_) => panic!("mismatched fusion_fingerprint must be rejected"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("fusion fingerprint"),
            "unexpected error: {err}"
        );

        let restored = restore_dflash2_context_from_packed(
            DFlash2ContextCache::new(&draft_b.config),
            &draft_b,
            &packed_b,
            &lineage,
        )
        .expect("matching fusion_fingerprint must succeed");
        assert_eq!(restored.logical_len(), cached as i32);
        assert_eq!(restored.token_history(), lineage.as_slice());
    }

    #[test]
    fn build_cell_draft_window_encode_map_skips_device_sync_when_tree_commit_pending() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;

        let width = DRAFT_CONTEXT_GROUP;
        let slots = 8u32;
        let rows = BLOCK_ROWS;
        let fp = [0x6Bu8; 32];

        let fused = MxArray::ones(&[rows as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let make_cell = || Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let make_device_snapshot = || {
            let mut win = DraftContextWindow::new(width, slots).unwrap();
            win.store_rows(&fused, 0).unwrap();
            win.detach_snapshot().unwrap()
        };
        let host_packed = {
            let mut win = DraftContextWindow::new(width, slots).unwrap();
            win.store_rows(&fused, 0).unwrap();
            Arc::new(
                PackedDraftWindow::from_window(&win, fp)
                    .unwrap()
                    .expect("host packed draft window"),
            )
        };

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        states.draft_window_pack_min_age = None;
        let lineage_dev: Vec<u32> = (0..rows as u32).map(|i| 10 + i).collect();
        let lineage_host: Vec<u32> = (0..rows as u32).map(|i| 210 + i).collect();
        let lineage_verified: Vec<u32> = (0..rows as u32).map(|i| 410 + i).collect();
        let id_device = states
            .store
            .insert(
                Lineage::text(&lineage_dev, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let id_host = states
            .store
            .insert(
                Lineage::text(&lineage_host, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let id_verified = states
            .store
            .insert(
                Lineage::text(&lineage_verified, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;

        states.set_entry_draft_window_device(id_verified, make_device_snapshot(), fp);
        assert!(states.verify_device_draft_windows_gpu(&[id_verified]));
        states.set_entry_draft_window_device(id_device, make_device_snapshot(), fp);
        states.set_entry_draft_window(id_host, Arc::clone(&host_packed));

        let host_key = cell_encode_key(states.store.get(id_host).unwrap().ram().unwrap()).unwrap();
        let dev_key = cell_encode_key(states.store.get(id_device).unwrap().ram().unwrap()).unwrap();
        let verified_key =
            cell_encode_key(states.store.get(id_verified).unwrap().ram().unwrap()).unwrap();

        {
            let _fail = crate::array::fail_native_call_at(
                "qwen4::draft_window_pack::sync",
                "simulated pending tree commit sync failure",
            );
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));

            // While a target tree commit is pending (`allow_gpu_sync = false`),
            // skip ALL `Device` entries (verified or unverified) without touching
            // GPU syncs or `to_uint8()`, while still returning `Host` entries.
            let pending_map = states.build_cell_draft_window_encode_map(false);
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                0,
                "allow_gpu_sync=false must issue zero synchronize_checked calls"
            );
            assert_eq!(pending_map.len(), 1);
            assert_eq!(pending_map.get(&host_key), Some(&host_packed));
            assert!(!pending_map.contains_key(&dev_key));
            assert!(!pending_map.contains_key(&verified_key));
            assert!(
                matches!(
                    states.entry_stored_draft_window(id_device),
                    Some(StoredDraftWindow::Device {
                        gpu_verified: false,
                        ..
                    })
                ),
                "unverified Device entry must remain intact and unverified when skipped"
            );
            assert!(
                matches!(
                    states.entry_stored_draft_window(id_verified),
                    Some(StoredDraftWindow::Device {
                        gpu_verified: true,
                        ..
                    })
                ),
                "verified Device entry must not be read/promoted while tree commit is pending"
            );

            // The armed native failure must still be unconsumed; enabling
            // `allow_gpu_sync = true` now consumes it on `id_device`, discards
            // `id_device`, and packs both `id_host` and already-verified `id_verified`.
            let flushed_map = states.build_cell_draft_window_encode_map(true);
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "armed failure must remain unconsumed until allow_gpu_sync=true"
            );
            assert!(
                states.entry_stored_draft_window(id_device).is_none(),
                "unverified Device entry must be discarded once sync fails"
            );
            assert!(
                states.store.get(id_device).and_then(|e| e.ram()).is_some(),
                "target prefix Cell must stay intact after Device window discard"
            );
            assert_eq!(flushed_map.len(), 2);
            assert_eq!(flushed_map.get(&host_key), Some(&host_packed));
            assert!(flushed_map.contains_key(&verified_key));
            assert!(!flushed_map.contains_key(&dev_key));
            assert!(matches!(
                states.entry_stored_draft_window(id_verified),
                Some(StoredDraftWindow::Host(_))
            ));
        }
    }

    #[test]
    fn verify_device_draft_windows_tracks_producer_stream_and_isolates_failures() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;
        use crate::stream::{DeviceType, Stream, StreamContext};

        let width = DRAFT_CONTEXT_GROUP;
        let slots = 8u32;
        let rows = BLOCK_ROWS;
        let fp = [0x7Cu8; 32];

        let default_dev = crate::accelerator::default_stream_device();
        let default_stream = Stream::default(default_dev);
        let gen_stream = Stream::generation();

        let fused = MxArray::ones(&[rows as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let make_cell = || Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let make_device_snapshot_on = |stream: Stream| {
            let _ctx = StreamContext::new(stream);
            let mut win = DraftContextWindow::new(width, slots).unwrap();
            win.store_rows(&fused, 0).unwrap();
            let frozen = win.detach_snapshot().unwrap();
            let mut bufs = Vec::with_capacity(1);
            frozen.collect_arrays(&mut bufs);
            if !bufs.is_empty() {
                MxArray::async_eval_arrays(&bufs);
            }
            frozen
        };

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        states.draft_window_pack_min_age = None;
        let lineage_def: Vec<u32> = (0..rows as u32).map(|i| 20 + i).collect();
        let lineage_gen: Vec<u32> = (0..rows as u32).map(|i| 220 + i).collect();
        let lineage_gen_ok: Vec<u32> = (0..rows as u32).map(|i| 420 + i).collect();
        let id_default = states
            .store
            .insert(
                Lineage::text(&lineage_def, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let id_gen = states
            .store
            .insert(
                Lineage::text(&lineage_gen, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let id_gen_verified = states
            .store
            .insert(
                Lineage::text(&lineage_gen_ok, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let default_key =
            cell_encode_key(states.store.get(id_default).unwrap().ram().unwrap()).unwrap();
        let gen_key = cell_encode_key(states.store.get(id_gen).unwrap().ram().unwrap()).unwrap();

        if !same_stream(default_stream, gen_stream) {
            states.set_entry_draft_window_device_on_stream(
                id_default,
                make_device_snapshot_on(default_stream),
                fp,
                default_stream,
            );
            states.set_entry_draft_window_device_on_stream(
                id_gen,
                make_device_snapshot_on(gen_stream),
                fp,
                gen_stream,
            );

            // 1. Verifying `id_default` on `default_stream` marks ONLY
            //    `default_stream` snapshots verified, leaving `id_gen`
            //    unverified.
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            assert!(states.verify_device_draft_windows_gpu(&[id_default]));
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1
            );
            assert!(matches!(
                states.entry_stored_draft_window(id_default),
                Some(StoredDraftWindow::Device {
                    gpu_verified: true,
                    producer_stream,
                    ..
                }) if same_stream(*producer_stream, default_stream)
            ));
            assert!(
                matches!(
                    states.entry_stored_draft_window(id_gen),
                    Some(StoredDraftWindow::Device {
                        gpu_verified: false,
                        producer_stream,
                        ..
                    }) if same_stream(*producer_stream, gen_stream)
                ),
                "syncing default_stream must not mark gen_stream snapshots gpu_verified"
            );
            assert!(same_stream(Stream::default(default_dev), default_stream));

            // 2. While active stream is `default_stream`, failing checked sync
            //    on `gen_stream` discards `id_gen`, preserves already-verified
            //    `id_default` (which packs into the encode map), and restores
            //    `default_stream`.
            {
                let _fail = crate::array::fail_native_call_at(
                    "qwen4::draft_window_pack::sync",
                    "simulated gen_stream failure",
                );
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
                let encode_map = states.build_cell_draft_window_encode_map(true);
                assert_eq!(
                    crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                    1
                );
                assert!(
                    states.entry_stored_draft_window(id_gen).is_none(),
                    "failed gen_stream sync must discard id_gen"
                );
                assert!(
                    states.store.get(id_gen).and_then(|e| e.ram()).is_some(),
                    "target Cell for id_gen must remain intact"
                );
                assert_eq!(encode_map.len(), 1);
                assert!(encode_map.contains_key(&default_key));
                assert!(!encode_map.contains_key(&gen_key));
                assert!(matches!(
                    states.entry_stored_draft_window(id_default),
                    Some(StoredDraftWindow::Host(_))
                ));
                assert!(
                    same_stream(Stream::default(default_dev), default_stream),
                    "active default stream must be restored after producer-stream sync failure"
                );
            }

            // 3. `discard_unverified_device_draft_windows_for_stream(gen_stream)`
            //    drops only unverified `gen_stream` snapshots while preserving
            //    verified `gen_stream` snapshots and unverified `default_stream`
            //    snapshots.
            states.set_entry_draft_window_device_on_stream(
                id_gen_verified,
                make_device_snapshot_on(gen_stream),
                fp,
                gen_stream,
            );
            assert!(states.verify_device_draft_windows_gpu(&[id_gen_verified]));
            states.set_entry_draft_window_device_on_stream(
                id_default,
                make_device_snapshot_on(default_stream),
                fp,
                default_stream,
            );
            states.set_entry_draft_window_device_on_stream(
                id_gen,
                make_device_snapshot_on(gen_stream),
                fp,
                gen_stream,
            );

            states.discard_unverified_device_draft_windows_for_stream(gen_stream);
            assert!(
                states.entry_stored_draft_window(id_gen).is_none(),
                "unverified gen_stream snapshot must be discarded"
            );
            assert!(
                matches!(
                    states.entry_stored_draft_window(id_gen_verified),
                    Some(StoredDraftWindow::Device {
                        gpu_verified: true,
                        ..
                    })
                ),
                "already-verified gen_stream snapshot must be preserved"
            );
            assert!(
                matches!(
                    states.entry_stored_draft_window(id_default),
                    Some(StoredDraftWindow::Device {
                        gpu_verified: false,
                        ..
                    })
                ),
                "unverified default_stream snapshot must not be discarded by gen_stream invalidation"
            );
        } else {
            states.set_entry_draft_window_device_on_stream(
                id_default,
                make_device_snapshot_on(default_stream),
                fp,
                default_stream,
            );
            states.discard_unverified_device_draft_windows_for_stream(default_stream);
            assert!(states.entry_stored_draft_window(id_default).is_none());
        }

        // 4. Mismatched default-device check fails closed without calling
        //    `synchronize_checked` (never falls back to void `stream.synchronize()`).
        let other_dev = if default_dev == DeviceType::Gpu {
            DeviceType::Cpu
        } else {
            DeviceType::Gpu
        };
        let other_stream = Stream::default(other_dev);
        states.set_entry_draft_window_device_on_stream(
            id_gen,
            make_device_snapshot_on(default_stream),
            fp,
            other_stream,
        );
        crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
        assert!(
            !states.verify_device_draft_windows_gpu(&[id_gen]),
            "device mismatch must fail closed"
        );
        assert_eq!(
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
            0
        );
        assert!(states.entry_stored_draft_window(id_gen).is_none());
    }

    #[test]
    fn expedited_device_draft_window_bypasses_min_age_and_reports_unpacked_disk_state() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;

        let width = DRAFT_CONTEXT_GROUP;
        let slots = 8u32;
        let rows = BLOCK_ROWS;
        let fp = [0x8Du8; 32];

        let fused = MxArray::ones(&[rows as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let make_cell = || Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let make_device_snapshot = || {
            let mut win = DraftContextWindow::new(width, slots).unwrap();
            win.store_rows(&fused, 0).unwrap();
            win.detach_snapshot().unwrap()
        };

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        let lineage_ord: Vec<u32> = (0..rows as u32).map(|i| 30 + i).collect();
        let lineage_cp: Vec<u32> = (0..rows as u32).map(|i| 330 + i).collect();
        let id = states
            .store
            .insert(
                Lineage::text(&lineage_ord, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;
        let cp_id = states
            .store
            .insert(
                Lineage::text(&lineage_cp, 1),
                make_cell(),
                StateClass::Checkpoint,
            )
            .unwrap()
            .id;
        let key = cell_encode_key(states.store.get(id).unwrap().ram().unwrap()).unwrap();

        // A disposable checkpoint with a Device draft window never goes to disk
        // and must not report an unpacked disk device draft window.
        states.set_entry_draft_window_device(cp_id, make_device_snapshot(), fp);
        assert!(
            !states.has_unpacked_disk_device_draft_windows(),
            "checkpoint Device draft window must not block SSD polls"
        );

        states.set_entry_draft_window_device(id, make_device_snapshot(), fp);
        assert!(
            states.has_unpacked_disk_device_draft_windows(),
            "durable non-checkpoint RAM entry with Device draft window must report unpacked disk state"
        );

        // With `min_age = 60s` and `expedited = false`, encode map skips `id`
        // with zero GPU syncs.
        states.draft_window_pack_min_age = Some(Duration::from_secs(60));
        crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
        assert!(
            states.build_cell_draft_window_encode_map(true).is_empty(),
            "fresh non-expedited Device draft window must be skipped by min_age"
        );
        assert_eq!(
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
            0,
            "min_age-deferred Device draft window must perform zero GPU syncs"
        );
        assert!(matches!(
            states.entry_stored_draft_window(id),
            Some(StoredDraftWindow::Device {
                gpu_verified: false,
                expedited: false,
                ..
            })
        ));
        assert!(states.has_unpacked_disk_device_draft_windows());

        // Once expedited, `build_cell_draft_window_encode_map(true)` verifies
        // and packs `id` into `StoredDraftWindow::Host` even while `min_age`
        // has not elapsed, clearing `has_unpacked_disk_device_draft_windows()`.
        states.mark_entry_draft_window_expedited(id);
        assert!(matches!(
            states.entry_stored_draft_window(id),
            Some(StoredDraftWindow::Device {
                gpu_verified: false,
                expedited: true,
                ..
            })
        ));
        crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
        let encode_map = states.build_cell_draft_window_encode_map(true);
        assert_eq!(
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
            1,
            "expedited Device draft window must verify on GPU despite min_age"
        );
        assert_eq!(encode_map.len(), 1);
        assert!(encode_map.contains_key(&key));
        assert!(matches!(
            states.entry_stored_draft_window(id),
            Some(StoredDraftWindow::Host(_))
        ));
        assert!(
            !states.has_unpacked_disk_device_draft_windows(),
            "packing the durable Device draft window to Host must clear unpacked disk state"
        );
    }

    #[test]
    fn on_scheduled_prefill_sync_failed_discards_unverified_device_snapshot_before_pack() {
        use crate::array::DType;
        use crate::disk_tier::store::StateClass;
        use crate::stream::{Stream, StreamContext};

        let width = DRAFT_CONTEXT_GROUP;
        let slots = 8u32;
        let rows = BLOCK_ROWS;
        let fp = [0x9Eu8; 32];
        let gen_stream = Stream::generation();

        let fused = MxArray::ones(&[rows as i64, width as i64], Some(DType::BFloat16)).unwrap();
        let make_cell = || Cell {
            grid: 64,
            layers: vec![LayerCell {
                conv: Some(MxArray::ones(&[1, 4, 8], Some(DType::BFloat16)).unwrap()),
                recurrent: None,
                ple_conv: None,
                index_blocks: 1,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let frozen = {
            let _ctx = StreamContext::new(gen_stream);
            let mut win = DraftContextWindow::new(width, slots).unwrap();
            win.store_rows(&fused, 0).unwrap();
            let frozen = win.detach_snapshot().unwrap();
            let mut bufs = Vec::with_capacity(1);
            frozen.collect_arrays(&mut bufs);
            if !bufs.is_empty() {
                MxArray::async_eval_arrays(&bufs);
            }
            frozen
        };

        let mut states = States::with_user_open(Vec::new(), Vec::new());
        states.draft_window_pack_min_age = None;
        let lineage: Vec<u32> = (0..rows as u32).map(|i| 50 + i).collect();
        let id = states
            .store
            .insert(
                Lineage::text(&lineage, 1),
                make_cell(),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;

        states.set_entry_draft_window_device_on_stream(id, frozen, fp, gen_stream);
        assert!(matches!(
            states.entry_stored_draft_window(id),
            Some(StoredDraftWindow::Device {
                gpu_verified: false,
                ..
            })
        ));

        // Simulate `on_scheduled_prefill_sync_failed(gen_stream)` running right
        // after the scheduler's post-slice checked sync consumed the stream's
        // one-shot GPU error.
        states.discard_unverified_device_draft_windows_for_stream(gen_stream);

        assert!(
            states.pack_entry_draft_window(id).is_none(),
            "warm restore pack_entry_draft_window must return None after failed-stream discard"
        );
        assert!(
            states.build_cell_draft_window_encode_map(true).is_empty(),
            "SSD encode map must not reuse a snapshot discarded on prefill sync failure"
        );
        assert!(
            states.store.get(id).and_then(|e| e.ram()).is_some(),
            "target Cell in states.store must remain intact"
        );
    }
}
