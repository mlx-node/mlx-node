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
use std::time::{Duration, Instant};

use super::decoder::GroupLimit;
use crate::array::MxArray;
use crate::disk_tier::plan::planned_checkpoints;
use crate::disk_tier::store::{
    Entry, EntryId, HybridStateStore, Lineage, StateBytes, StoreHit, lineage_bytes,
};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

/// Splash `kPrefillCheckpointTokens`.
pub const CHECKPOINT_INTERVAL: usize = 4096;

/// Rows of one KV page: a state sits on a whole block.
pub const BLOCK_ROWS: usize = 32;

/// Seconds after the last open turn closes before inactive prefix data is
/// demoted to the model's SSD tier.
const IDLE_DEMOTE_DELAY: Duration = Duration::from_secs(30);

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
    #[cfg(any(test, feature = "test-hooks"))]
    pub min_anchor_tokens: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    pub room_override: Option<u64>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub prune_checked_entries: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub idle_demote_delay_override: Option<Duration>,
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
            open,
            user_open,
            interval: CHECKPOINT_INTERVAL,
            counters: Counters::default(),
            probe_generation: 0,
            probed_text_chains: std::cell::RefCell::new(Vec::new()),
            last_pruned: None,
            idle_since: None,
            #[cfg(any(test, feature = "test-hooks"))]
            min_anchor_tokens: crate::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            #[cfg(any(test, feature = "test-hooks"))]
            room_override: None,
            #[cfg(any(test, feature = "test-hooks"))]
            prune_checked_entries: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            idle_demote_delay_override: None,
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
        self.store.bytes().state_bytes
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
        let intact_entries: Vec<(EntryId, usize, u64, Vec<u64>)> = self
            .store
            .entries()
            .filter(|entry| !is_media(entry) && ssd_intact(entry))
            .map(|entry| {
                (
                    entry.id(),
                    entry.depth(),
                    entry.salt(),
                    entry.chain().to_vec(),
                )
            })
            .collect();
        let intact: HashSet<EntryId> = intact_entries.iter().map(|entry| entry.0).collect();
        let mut durable = Vec::new();
        let mut checkpoints = Vec::new();
        for entry in self.store.entries() {
            if entry.ram().is_none() || self.store.in_use(entry.mark()) || is_media(entry) {
                continue;
            }
            let id = entry.id();
            if intact.contains(&id) {
                durable.push(id);
            } else if entry.checkpoint()
                && entry.disk().is_none()
                && intact_entries.iter().any(|(_, depth, salt, chain)| {
                    *depth > entry.depth()
                        && *salt == entry.salt()
                        && chain.len() >= entry.chain().len()
                        && chain[..entry.chain().len()] == entry.chain()[..]
                })
            {
                checkpoints.push(id);
            }
        }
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
        self.counters.retired = self.counters.retired.saturating_add(1);
        self.counters.dropped_memory = self.counters.dropped_memory.saturating_add(1);
        self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
        self.bump_probe_generation();
        true
    }

    /// A command reset: every turn ends; a state whose whole chain is on
    /// disk keeps its disk copy alone when `keep_durable`, every other one
    /// goes.
    pub fn reset(&mut self, keep_durable: bool) {
        self.idle_since = None;
        self.last_pruned = None;
        self.probed_text_chains.borrow_mut().clear();
        self.decode_tracks.clear();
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
                    self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
                    changed = true;
                }
            } else if self.store.remove(id) {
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
                self.counters.ram_dropped = self.counters.ram_dropped.saturating_add(1);
                changed = true;
            } else if self.store.remove(id) {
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
        if let Some(turn) = self.turns.remove(&seq) {
            if !turn.points.is_empty() && !turn.reached_replay {
                self.counters.missed_replay += 1;
            }
            for block in turn.uses {
                self.store.end_use(block);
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

    /// Bytes freed in `self.store` if `id`'s RAM copy is released.
    fn entry_ram_gives(&self, id: EntryId) -> u64 {
        self.store.get(id).map_or(0, |entry| {
            let lineage = if durable(entry) {
                lineage_bytes(entry.depth(), entry.chain().len())
            } else {
                0
            };
            entry.state_bytes().saturating_sub(lineage)
        })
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
}
