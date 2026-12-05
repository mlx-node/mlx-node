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

use super::decoder::GroupLimit;
use crate::array::MxArray;
use crate::disk_tier::plan::planned_checkpoints;
use crate::disk_tier::store::{
    Entry, EntryId, HybridStateStore, Lineage, StateBytes, StoreHit, lineage_bytes,
};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

/// Splash `kPrefillCheckpointTokens`.
pub(super) const CHECKPOINT_INTERVAL: usize = 4096;

/// Rows of one KV page: a state sits on a whole block.
pub(super) const BLOCK_ROWS: usize = 32;

/// Cached GDN recurrent matrix for one linear layer: per-32 symmetric INT8
/// codes + BF16 scales (Splash StateCodec, 3.765x smaller), or FP32 fallback
/// for tiny unit fixtures whose key head dimension is not a multiple of 32.
#[derive(Clone)]
pub(super) enum RecurrentCell {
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
pub(super) struct LayerCell {
    pub(super) conv: Option<MxArray>,
    pub(super) recurrent: Option<RecurrentCell>,
    pub(super) ple_conv: Option<MxArray>,
    pub(super) index_blocks: usize,
}

impl LayerCell {
    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        self.conv
            .iter()
            .chain(self.recurrent.iter().flat_map(RecurrentCell::arrays))
            .chain(self.ple_conv.iter())
    }

    pub(super) fn bytes(&self) -> u64 {
        self.conv.as_ref().map_or(0, |a| a.nbytes() as u64)
            + self.recurrent.as_ref().map_or(0, RecurrentCell::bytes)
            + self.ple_conv.as_ref().map_or(0, |a| a.nbytes() as u64)
    }
}

/// Draft rows `[kW, (k + 1)W)` of one draft pass: F32 K and V
/// (`[1, heads, W, dim]`) and the pooled indexer keys (`[W / ratio, dim]`).
/// Immutable, in storage of their own: the states of one lineage share them.
#[derive(Clone)]
pub(super) struct Segment {
    pub(super) keys: MxArray,
    pub(super) values: MxArray,
    pub(super) index: MxArray,
}

/// The MTP owner at a state's row `D`: the draft passes of its first
/// `c = floor((D - 1) / W) * W` rows, the target hidden rows waiting for the
/// next draft pass (`[1, D - 1 - c, width]`, their tokens are the lineage's
/// rows `c + 1 ..= D - 1`), and the seed hidden row of row `D - 1`.
#[derive(Clone)]
pub(super) struct DraftCell {
    pub(super) segments: Vec<Segment>,
    pub(super) waiting: Option<MxArray>,
    pub(super) seed: MxArray,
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
pub(super) struct Cell {
    pub(super) grid: usize,
    pub(super) layers: Vec<LayerCell>,
    pub(super) draft: Option<DraftCell>,
    pub(super) is_media: bool,
    pub(super) rope_delta: i64,
    pub(super) media_digests: Vec<super::media::MediaDigest>,
    pub(super) media_prompt_len: usize,
    pub(super) media_splits_image: bool,
}

impl Cell {
    pub(super) fn is_media(&self) -> bool {
        self.is_media
            || !self.media_digests.is_empty()
            || self.rope_delta != 0
            || self.media_prompt_len > 0
            || self.media_splits_image
    }

    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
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
pub(super) struct Point {
    pub(super) row: usize,
    pub(super) checkpoint: bool,
    pub(super) head: bool,
}

/// Merge assistant-opening `cuts` and structural prefix `anchors` into one
/// strictly positive, sorted, deduplicated list of pass cut rows.
pub(super) fn merge_cuts(cuts: &[usize], anchors: &[usize]) -> Vec<usize> {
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
pub(super) fn boundaries(tokens: &[u32], open: &[u32]) -> Vec<usize> {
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
pub(super) fn pass_ends(
    len: usize,
    boundaries: &[usize],
    rows_at: impl Fn(usize) -> usize,
) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut next = 0;
    let mut at = 0;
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
pub(super) fn pass_keys(tokens: &[u32], ends: &[usize], grid: usize) -> Vec<Vec<u64>> {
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
const IMAGE_TURN_EXTRA_KEY_DOMAIN_V1: u64 = u64::from_le_bytes(*b"Q4IMG001");

/// Whether `extra_keys` came from [`image_block_keys`] (a media-bearing turn
/// whose stored cell carries no inline MTP draft history).
pub(super) fn is_media_extra_keys(extra_keys: &[Vec<u64>]) -> bool {
    extra_keys
        .first()
        .is_some_and(|keys| keys.len() >= 3 && keys[0] == IMAGE_TURN_EXTRA_KEY_DOMAIN_V1)
}

/// Per-block extra keys for an image-bearing prompt with pass ends `ends`
/// under prefill window `grid` and attached vision projector fingerprint
/// `vision_fingerprint`. Every block before the final pass carries both its
/// pass key (binding `grid`, `[start, end)`, internal ends, tokens, and image
/// digests in that pass) and its per-block 256-bit image digests from
/// `build_paged_extra_keys`. Block 0 prepends `[IMAGE_TURN_EXTRA_KEY_DOMAIN_V1,
/// vision_fingerprint]` so image and text prefix chains are strictly disjoint
/// and different projectors never share cached blocks or prefix states.
pub(super) fn image_block_keys(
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

/// The replay point: the block row before the last assistant opening (the
/// generation prompt, Splash `Engine::promptReplayBoundary`), else the last
/// block-aligned pass end before the prompt's last token.
pub(super) fn replay_row(boundaries: &[usize], ends: &[usize], len: usize) -> usize {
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
#[cfg(test)]
pub(super) fn plan_points(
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
pub(super) fn plan_points_with_anchors(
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
}

/// What the store published, refused and dropped since load. A refusal
/// counts one point (or one read-back from disk for room and live); a skip
/// counts one turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counters {
    pub(super) restored: u64,
    pub(super) published: u64,
    pub(super) retired: u64,
    /// The room left none even after the oldest states went.
    pub(super) refused_room: u64,
    /// The host's free memory or MLX's active ceiling had no room.
    pub(super) refused_live: u64,
    /// The blocks below the point did not register.
    pub(super) refused_register: u64,
    /// A pass a cold prefill does not run came before the point.
    pub(super) refused_off_grid: u64,
    /// A load with the MTP head had no draft history of the cold run there.
    pub(super) refused_draft: u64,
    /// A text turn whose request asked for no reuse: it plans no point.
    pub(super) skipped_reuse_off: u64,
    /// A turn that may publish planned no point: no block-aligned row past
    /// its resume row before its last token, or a window that is not whole
    /// KV blocks.
    pub(super) skipped_no_points: u64,
    /// A turn ended before its replay point was reached: a pass ran past
    /// it, or the turn was cancelled, failed or reset first.
    pub(super) missed_replay: u64,
    pub(super) dropped_kv: u64,
    pub(super) dropped_memory: u64,
}

/// The running turn's pass ends and points (Splash `Request::stateBoundaries`,
/// `stateBoundaryCursor`, `latestCheckpoint`).
pub(super) struct Turn {
    pub(super) salt: u64,
    pub(super) prompt_len: usize,
    /// Whether this turn is permitted to publish prefix states (`reuse_cache`).
    pub(super) publish: bool,
    /// Whether this turn carries image media (`extra_keys` from
    /// [`image_block_keys`] rather than text [`pass_keys`]).
    pub(super) is_media: bool,
    /// The row the turn resumed at (0 when cold).
    pub(super) resume: usize,
    /// Highest pass end reached so far (initialized to `resume`, updated in
    /// [`Turn::reach`]) so late coalesce registrations never insert behind the
    /// live frontier.
    pub(super) last_end: usize,
    /// Every pass end of the prompt ([`pass_ends`]), ascending, the last at
    /// `prompt_len`.
    pub(super) ends: Vec<usize>,
    /// The prompt up to its last point.
    pub(super) lineage: Vec<u32>,
    /// The chain hashes of `lineage`'s whole blocks, computed once.
    pub(super) chain: Vec<u64>,
    /// [`pass_keys`] of `lineage`'s whole blocks.
    pub(super) keys: Vec<Vec<u64>>,
    pub(super) points: Vec<Point>,
    /// Rows dynamically inserted into `points` by cold-prefix coalescing
    /// (kept disjoint from static `BP1`/`BP2`/checkpoint/replay points so
    /// unregistering never removes static points).
    pub(super) dynamic_points: HashSet<usize>,
    pub(super) cursor: usize,
    /// A pass ended at the replay point.
    pub(super) reached_replay: bool,
    /// Every pass so far is the pass a cold prefill runs there.
    pub(super) canonical: bool,
    /// Blocks whose states this turn resumed from or published as its
    /// replay point, in use until it ends.
    pub(super) uses: Vec<u64>,
    /// The turn's rolling checkpoint.
    pub(super) checkpoint: Option<EntryId>,
    /// The turn's replay state and its row, which its end parks for the
    /// disk.
    pub(super) replay: Option<(EntryId, usize)>,
}

impl Turn {
    fn is_end(&self, row: usize) -> bool {
        self.ends.binary_search(&row).is_ok()
    }

    /// The first pass end past `row`.
    pub(super) fn next_end(&self, row: usize) -> Option<usize> {
        let at = self.ends.partition_point(|&end| end <= row);
        self.ends.get(at).copied()
    }

    /// Whether a pass over `[start, end)` is one a cold prefill runs.
    pub(super) fn cold_pass(&self, start: usize, end: usize) -> bool {
        (start == self.resume || start == 0 || self.is_end(start)) && self.is_end(end)
    }

    /// The passes over `[from, to)`, grouped into the runs a layer-major
    /// group may hold: consecutive cold passes of exactly `grid` rows, the
    /// last of a run possibly one of at least 256 rows, at most `limit`'s
    /// windows, never past a group cut ([`Turn::group_cuts`]). Every other
    /// pass is a run of its own.
    pub(super) fn runs(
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
            let fits = self.cold_pass(at, end) && (rows == grid || rows >= 256);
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
    pub(super) fn reach(&mut self, end: usize, cut_ok: bool) -> Option<Point> {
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
    pub(super) fn can_lead_coalesce(&self) -> bool {
        self.publish && !self.is_media && self.canonical
    }

    /// Canonical, block-aligned, publishable pass ends past `computed` that
    /// a follower prompt can coalesce onto without mutating `self.ends` or
    /// diverging `pass_keys`.
    pub(super) fn extra_prefill_breaks(&self, computed: usize) -> Vec<u32> {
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
    pub(super) fn register_dynamic_point(&mut self, row: usize) -> bool {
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
    pub(super) fn unregister_dynamic_point(&mut self, row: usize) -> bool {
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
    pub(super) fn group_cuts(&self, start: usize, end: usize, limit: GroupLimit) -> Vec<usize> {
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
pub(super) struct DecodeTrack {
    pub(super) salt: u64,
    pub(super) reuse: bool,
    pub(super) is_media: bool,
    pub(super) checkpoint: Option<(EntryId, u64, usize)>,
}

/// One loaded model's stored states and the running turns' points. Model
/// thread only.
pub(super) struct States {
    pub(super) store: HybridStateStore<Cell>,
    pub(super) turns: HashMap<SeqId, Turn>,
    /// Active Design B rolling decode trackers (also populated on `warm == true`
    /// live continuations where `turns` has no prefill entry).
    pub(super) decode_tracks: HashMap<SeqId, DecodeTrack>,
    /// The token ids that open an assistant message (`<|im_start|>`
    /// `assistant`), which cut the passes and place the replay point; empty
    /// when the tokenizer has no single `<|im_start|>` token.
    pub(super) open: Vec<u32>,
    /// The token ids that open a user message (`<|im_start|>user`), which
    /// place token-deterministic structural prefix anchors (`BP1`, `BP2`).
    pub(super) user_open: Vec<u32>,
    pub(super) interval: usize,
    pub(super) counters: Counters,
    /// Monotonic generation bumped whenever RAM-resident prefix states change
    /// (`publish_prefix_point`, `reclaim_with`, `prune`, `release`, `reset`)
    /// so `HybridSchedulerState::stored_prefix` re-probes waiting turns.
    pub(super) probe_generation: u64,
    #[cfg(test)]
    pub(super) min_anchor_tokens: usize,
    #[cfg(test)]
    pub(super) room_override: Option<u64>,
}

impl States {
    #[cfg(test)]
    pub(super) fn new(open: Vec<u32>) -> Self {
        Self::with_user_open(open, Vec::new())
    }

    pub(super) fn with_user_open(open: Vec<u32>, user_open: Vec<u32>) -> Self {
        Self {
            store: HybridStateStore::new(BLOCK_ROWS as u32),
            turns: HashMap::new(),
            decode_tracks: HashMap::new(),
            open,
            user_open,
            interval: CHECKPOINT_INTERVAL,
            counters: Counters::default(),
            probe_generation: 0,
            #[cfg(test)]
            min_anchor_tokens: crate::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            #[cfg(test)]
            room_override: None,
        }
    }

    /// Advance the probe generation after any mutation to RAM-resident states.
    pub(super) fn bump_probe_generation(&mut self) {
        self.probe_generation = self.probe_generation.wrapping_add(1);
    }

    pub(super) fn structural_anchors(&self, tokens: &[u32]) -> Vec<usize> {
        #[cfg(test)]
        {
            crate::disk_tier::prefix_disk::structural_prefix_anchors_with_min(
                tokens,
                &self.open,
                &self.user_open,
                BLOCK_ROWS,
                self.min_anchor_tokens,
            )
        }
        #[cfg(not(test))]
        {
            crate::disk_tier::prefix_disk::structural_prefix_anchors(
                tokens,
                &self.open,
                &self.user_open,
                BLOCK_ROWS,
            )
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.store.bytes().state_bytes
    }

    /// A command reset: every turn ends; a state whose whole chain is on
    /// disk keeps its disk copy alone when `keep_durable`, every other one
    /// goes.
    pub(super) fn reset(&mut self, keep_durable: bool) {
        self.decode_tracks.clear();
        let seqs: Vec<SeqId> = self.turns.keys().copied().collect();
        for seq in seqs {
            self.end_turn(seq);
        }
        if !keep_durable {
            self.store.clear();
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
            if kept {
                if self.store.get(id).is_some_and(|e| e.ram().is_some()) {
                    self.store.drop_ram(id);
                    changed = true;
                }
            } else if self.store.remove(id) {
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
    pub(super) fn prune(&mut self, adapter: &PagedKVCacheAdapter, grid: usize) {
        let stale: Vec<(EntryId, bool)> = self
            .store
            .entries()
            .filter_map(|entry| {
                let cell = entry.ram()?;
                if cell.grid != grid {
                    return Some((entry.id(), false));
                }
                let cached = entry
                    .chain()
                    .iter()
                    .all(|&hash| adapter.prefix_cached(hash));
                (!cached).then(|| (entry.id(), durable(entry)))
            })
            .collect();
        let mut changed = false;
        for (id, kept) in stale {
            if kept {
                self.store.drop_ram(id);
                changed = true;
            } else if self.store.remove(id) {
                self.counters.dropped_kv += 1;
                changed = true;
            }
        }
        if changed {
            self.bump_probe_generation();
        }
    }

    /// The deepest RAM-resident text state whose lineage is a strict prefix of
    /// `tokens` under `keys` and `salt`, matching `grid`, AND whose entire KV
    /// block chain (`0..depth/BLOCK_ROWS`) is currently hot in `adapter`.
    /// Pure read-only probe suitable for `scheduled_prefix_probe`.
    pub(super) fn match_ram(
        &self,
        adapter: &PagedKVCacheAdapter,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        grid: usize,
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let mut hit = self.store.lookup(lineage)?;
        loop {
            if let Some(entry) = self.store.get(hit.id)
                && let Some(cell) = entry.ram()
                && cell.grid == grid
                && !cell.is_media()
                && entry
                    .chain()
                    .iter()
                    .all(|&hash| adapter.prefix_cached(hash))
            {
                return Some(hit);
            }
            hit = self
                .store
                .lookup_within(lineage, hit.depth.checked_sub(1)?)?;
        }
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
    pub(super) fn has_matching_media_ram(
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

    /// The deepest RAM-resident media state at `depth >= min_depth` whose
    /// lineage is a strict prefix of `tokens` under `keys` and `salt`, matching
    /// `grid` and `digests`, AND whose entire KV block chain is currently hot
    /// in `adapter`. Pure read-only probe suitable for `scheduled_prefix_probe_for`
    /// and `try_prepare_cached_media_turn`.
    #[allow(clippy::too_many_arguments)]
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
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let mut hit = self.store.lookup(lineage)?;
        while hit.depth >= min_depth {
            if let Some(entry) = self.store.get(hit.id)
                && let Some(cell) = entry.ram()
                && cell.grid == grid
                && cell.is_media()
                && cell.media_digests == digests
                && entry
                    .chain()
                    .iter()
                    .all(|&hash| adapter.prefix_cached(hash))
            {
                return Some(hit);
            }
            hit = self
                .store
                .lookup_within(lineage, hit.depth.checked_sub(1)?)?;
        }
        None
    }

    /// The deepest RAM-resident media state at `depth >= min_depth` matching
    /// `digests` (called after `prune` during `prime_prefix_state`).
    pub(super) fn lookup_media_ram(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        min_depth: usize,
        digests: &[super::media::MediaDigest],
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let mut hit = self.store.lookup(lineage)?;
        while hit.depth >= min_depth {
            if let Some(entry) = self.store.get(hit.id)
                && let Some(cell) = entry.ram()
                && cell.is_media()
                && cell.media_digests == digests
            {
                return Some(hit);
            }
            hit = self
                .store
                .lookup_within(lineage, hit.depth.checked_sub(1)?)?;
        }
        None
    }

    /// The deepest RAM-resident media state at `0 < depth < spec.last_image_end`
    /// whose lineage is a strict prefix of `tokens` under `keys` and `salt`,
    /// matching `grid` and `spec.digests_at(depth)`, whose entire KV block chain
    /// is currently hot in `adapter`, and satisfying `vision_covers(depth)`
    /// (every remaining image extending past `depth` is cached in `vision.cache`).
    /// Pure read-only probe suitable for `probe_stored_media_ram` and
    /// `probe_covering_media_prefix`.
    #[allow(clippy::too_many_arguments)]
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
            .deepest_accepted_within(lineage, max_depth, |id| {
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
                    && entry
                        .chain()
                        .iter()
                        .all(|&hash| adapter.prefix_cached(hash))
            })
    }

    /// The deepest RAM-resident media state at `0 < depth < spec.last_image_end`
    /// matching `spec.digests_at(depth)` and `vision_covers(depth)` (called
    /// after `prune` during `prime_prefix_state`).
    pub(super) fn lookup_partial_media_ram(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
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
            .deepest_accepted_within(lineage, max_depth, |id| {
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

    /// The deepest state with a RAM copy whose lineage is a strict prefix of
    /// `tokens`, whose blocks carry `keys` ([`pass_keys`]).
    pub(super) fn lookup_ram(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
    ) -> Option<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let mut hit = self.store.lookup(lineage)?;
        loop {
            if self
                .store
                .get(hit.id)
                .is_some_and(|entry| entry.ram().is_some())
            {
                return Some(hit);
            }
            hit = self
                .store
                .lookup_within(lineage, hit.depth.checked_sub(1)?)?;
        }
    }

    /// The states of `tokens` on disk only, deeper than `floor`, the deepest
    /// first.
    pub(super) fn disk_only_above(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        floor: usize,
    ) -> Vec<StoreHit> {
        let lineage = Lineage {
            tokens,
            extra_keys: keys,
            salt,
        };
        let mut out = Vec::new();
        let mut hit = self.store.lookup(lineage);
        while let Some(found) = hit.filter(|found| found.depth > floor) {
            if self
                .store
                .get(found.id)
                .is_some_and(|entry| entry.ram().is_none())
            {
                out.push(found);
            }
            hit = self.store.lookup_within(lineage, found.depth - 1);
        }
        out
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

    /// The state memory gives up first: a checkpoint (oldest publication),
    /// else an ordinary state — preferring durable (SSD-backed) entries whose
    /// RAM drop is lossless, then non-media entries, then non-durable media
    /// entries, breaking ties by least recently used. Only a RAM copy with no
    /// disk write in flight, never one in use, nor one of `skip`.
    fn victim_with(
        &self,
        skip: &[EntryId],
        is_durable: &impl Fn(&Entry<Cell>) -> bool,
    ) -> Option<EntryId> {
        let free = || {
            self.store.entries().filter(|entry| {
                entry.ram().is_some()
                    && entry.disk().is_none_or(|copy| copy.landed)
                    && !self.store.in_use(entry.mark())
                    && !skip.contains(&entry.id())
            })
        };
        free()
            .filter(|entry| entry.checkpoint())
            .min_by_key(|entry| entry.publication())
            .or_else(|| {
                free().min_by_key(|entry| {
                    let non_durable = !is_durable(entry);
                    let protect_media = non_durable && entry.ram().is_some_and(Cell::is_media);
                    (non_durable, protect_media, entry.last_used())
                })
            })
            .map(|entry| entry.id())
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
        let mut victims = Vec::new();
        let mut freed = 0u64;
        while self.bytes().saturating_sub(freed).saturating_add(need) > room {
            let id = self.victim_with(&victims, is_durable)?;
            let gives = self.store.get(id).map_or(0, |entry| {
                let lineage = if durable(entry) {
                    lineage_bytes(entry.depth(), entry.chain().len())
                } else {
                    0
                };
                entry.state_bytes().saturating_sub(lineage)
            });
            freed = freed.saturating_add(gives);
            victims.push(id);
        }
        Some((victims, freed))
    }

    /// [`Self::room_for_with`] using [`durable`] as the durability check.
    #[cfg(test)]
    pub(super) fn room_for(&self, room: u64, need: u64) -> Option<(Vec<EntryId>, u64)> {
        self.room_for_with(room, need, &durable)
    }

    /// Memory gives up `id`'s RAM copy: a state whose whole chain is on disk
    /// stays there alone, any other goes.
    pub(super) fn release(&mut self, id: EntryId) {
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
        let before = self.bytes();
        while before.saturating_sub(self.bytes()) < shortfall {
            let Some(id) = self.victim_with(&[], is_durable) else {
                break;
            };
            self.release(id);
        }
        before.saturating_sub(self.bytes())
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
        had_ram
    } else if store.remove(id) {
        counters.dropped_memory += 1;
        true
    } else {
        false
    }
}

/// A landed disk copy whose whole chain is on disk too: the state comes back
/// from there.
pub(super) fn durable(entry: &Entry<Cell>) -> bool {
    entry
        .disk()
        .is_some_and(|copy| copy.landed && !copy.chain_owed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(points: &[Point]) -> Vec<(usize, bool)> {
        points
            .iter()
            .map(|point| (point.row, point.checkpoint))
            .collect()
    }

    const OPEN: [u32; 2] = [9, 8];

    fn grid(window: usize) -> impl Fn(usize) -> usize {
        move |_| window
    }

    /// Pass ends follow the prompt: the plain grid without an opening; with
    /// openings at rows 40, 70 and 200 on a 64-row window the grid restarts
    /// at each block row before them; two openings in one block are one
    /// end; an opening in the first block is none; a window the scratch
    /// halves past a row halves the passes there.
    /// Mutation: the grid is not restarted at a boundary → red.
    #[test]
    fn pass_ends_follow_the_prompt() {
        let mut tokens = vec![1u32; 300];
        assert_eq!(boundaries(&tokens, &OPEN), Vec::<usize>::new());
        assert_eq!(
            pass_ends(300, &[], grid(64)),
            [64, 128, 192, 256, 300],
            "no opening: the plain grid"
        );
        for at in [40, 70, 200] {
            tokens[at..at + 2].copy_from_slice(&OPEN);
        }
        let cuts = boundaries(&tokens, &OPEN);
        assert_eq!(cuts, [32, 64, 192]);
        assert_eq!(
            pass_ends(300, &cuts, grid(64)),
            [32, 64, 128, 192, 256, 300]
        );
        assert_eq!(
            pass_ends(300, &[160], grid(64)),
            [64, 128, 160, 224, 288, 300],
            "the grid restarts at a boundary"
        );
        tokens[50..52].copy_from_slice(&OPEN);
        assert_eq!(
            boundaries(&tokens, &OPEN),
            [32, 64, 192],
            "openings at 40 and 50 share one block"
        );
        tokens[5..7].copy_from_slice(&OPEN);
        assert_eq!(
            boundaries(&tokens, &OPEN),
            [32, 64, 192],
            "an opening in the first block cuts nothing"
        );
        tokens[71] = 1;
        assert_eq!(
            boundaries(&tokens, &OPEN),
            [32, 192],
            "the role token is part of the opening"
        );
        let halved = |row: usize| if row >= 128 { 16 } else { 64 };
        assert_eq!(
            pass_ends(200, &[192], halved),
            [64, 128, 144, 160, 176, 192, 200]
        );
        assert!(pass_ends(0, &[], grid(64)).is_empty());
    }

    /// The replay point is the block row before the last opening; without an
    /// opening it is the last block-aligned end before the last token.
    #[test]
    fn the_replay_point_is_the_block_before_the_generation_prompt() {
        let ends = pass_ends(1030, &[], grid(1024));
        assert_eq!(replay_row(&[], &ends, 1030), 1024);
        assert_eq!(replay_row(&[], &ends, 1024), 0);
        let mut tokens = vec![1u32; 1030];
        tokens[1026..1028].copy_from_slice(&OPEN);
        let cuts = boundaries(&tokens, &OPEN);
        assert_eq!(cuts, [1024]);
        let ends = pass_ends(1030, &cuts, grid(1024));
        assert_eq!(replay_row(&cuts, &ends, 1030), 1024);
        tokens[1026] = 1;
        tokens[700..702].copy_from_slice(&OPEN);
        let cuts = boundaries(&tokens, &OPEN);
        let ends = pass_ends(1030, &cuts, grid(1024));
        assert_eq!(ends, [672, 1030]);
        assert_eq!(replay_row(&cuts, &ends, 1030), 672);
        let halved = pass_ends(100, &[], grid(16));
        assert_eq!(replay_row(&[], &halved, 100), 96);
        assert_eq!(replay_row(&[], &pass_ends(100, &[], grid(48)), 100), 96);
    }

    /// Points keep to the pass ends: checkpoints every interval with a
    /// one-window margin before the replay point, then the replay point; a
    /// resumed turn plans only past its resume row; a window that is not
    /// whole blocks or a replay point at the resume row plans nothing; a
    /// checkpoint moves to the first block-aligned end at or after its row.
    #[test]
    fn the_state_plan_keeps_to_the_pass_ends() {
        let plain = |len: usize, window: usize| pass_ends(len, &[], grid(window));
        assert_eq!(
            rows(&plan_points(0, 61_440, &plain(62_000, 1024), 1024, 4096)),
            [
                (4096, true),
                (8192, true),
                (12_288, true),
                (16_384, true),
                (20_480, true),
                (24_576, true),
                (28_672, true),
                (32_768, true),
                (36_864, true),
                (40_960, true),
                (45_056, true),
                (49_152, true),
                (53_248, true),
                (57_344, true),
                (61_440, false)
            ]
        );
        let ends = plain(6000, 1024);
        assert_eq!(
            rows(&plan_points(0, 4096, &ends, 1024, 4096)),
            [(4096, false)]
        );
        assert_eq!(
            rows(&plan_points(0, 5120, &ends, 1024, 4096)),
            [(4096, true), (5120, false)]
        );
        assert_eq!(
            rows(&plan_points(
                57_344,
                61_440,
                &plain(62_000, 1024),
                1024,
                4096
            )),
            [(61_440, false)]
        );
        let ends = plain(100, 32);
        assert_eq!(
            rows(&plan_points(0, 96, &ends, 32, 32)),
            [(32, true), (64, true), (96, false)]
        );
        assert!(plan_points(0, 96, &plain(100, 48), 48, 48).is_empty());
        assert!(plan_points(96, 96, &ends, 32, 32).is_empty());
        assert!(plan_points(0, 0, &ends, 1024, 4096).is_empty());
        let moved = pass_ends(9000, &[2976, 4192], grid(1024));
        assert_eq!(
            rows(&plan_points(0, 7264, &moved, 1024, 4096)),
            [(4192, true), (7264, false)],
            "the checkpoint at 4,096 moves to the next end"
        );
    }

    /// A block's key binds its pass: blocks of one pass share a key, the
    /// final pass has none, and a prompt cut elsewhere keys a block
    /// differently even over the same tokens.
    /// Mutation: the key leaves out the ends inside its passes → red.
    #[test]
    fn pass_keys_bind_the_pass() {
        let tokens: Vec<u32> = (0..250).map(|i| i % 50).collect();
        let ends = pass_ends(250, &[], grid(64));
        let keys = pass_keys(&tokens, &ends, 64);
        assert_eq!(
            keys.len(),
            6,
            "the block of the pass ending at 250 has no key"
        );
        assert_eq!(keys[0], keys[1]);
        assert_ne!(keys[1], keys[2]);
        let cut = pass_ends(250, &[32], grid(64));
        assert_eq!(cut, [32, 96, 160, 224, 250]);
        let other = pass_keys(&tokens, &cut, 64);
        assert_ne!(other[0], keys[0]);
        let short = pass_ends(250, &[], grid(16));
        let short_keys = pass_keys(&tokens, &short, 16);
        assert_eq!(short_keys.len(), 7);
        assert_ne!(short_keys[0], short_keys[1]);
        assert_ne!(
            pass_keys(&tokens, &[32, 64, 250], 32)[0],
            pass_keys(&tokens, &[16, 32, 64, 250], 32)[0],
            "a block over two passes is not the block of one"
        );
    }

    /// A pass that runs past points skips them; a cut off the ends ends the
    /// turn's publications; a group stops at the deepest checkpoint and the
    /// replay point inside it; runs hold whole windows only.
    #[test]
    fn a_turn_reaches_its_points_in_order() {
        let ends = pass_ends(100, &[], grid(32));
        let mut turn = Turn {
            salt: 0,
            prompt_len: 100,
            publish: true,
            is_media: false,
            resume: 0,
            last_end: 0,
            ends: ends.clone(),
            lineage: Vec::new(),
            chain: Vec::new(),
            keys: Vec::new(),
            points: plan_points(0, 96, &ends, 32, 32),
            dynamic_points: HashSet::new(),
            cursor: 0,
            reached_replay: false,
            canonical: true,
            uses: Vec::new(),
            checkpoint: None,
            replay: None,
        };
        assert_eq!(turn.group_cuts(0, 100, GroupLimit::Whole), [64, 96]);
        assert_eq!(turn.group_cuts(32, 96, GroupLimit::Whole), [64]);
        assert_eq!(
            turn.runs(0, 100, 32, GroupLimit::Whole),
            [vec![(0, 32), (32, 64)], vec![(64, 96)], vec![(96, 100)]]
        );
        assert_eq!(turn.next_end(40), Some(64));
        assert_eq!(turn.next_end(100), None);
        assert!(turn.cold_pass(32, 64) && !turn.cold_pass(32, 48));
        assert_eq!(
            turn.reach(64, true),
            Some(Point {
                row: 64,
                checkpoint: true,
                head: false,
            })
        );
        assert!(turn.canonical);
        assert_eq!(turn.reach(80, false), None);
        assert!(!turn.canonical);
        assert_eq!(
            turn.reach(96, true),
            Some(Point {
                row: 96,
                checkpoint: false,
                head: false,
            })
        );
        assert!(!turn.canonical);
    }

    /// Groups of at most four 1,024-row windows end at every point: with an
    /// assistant opening at row 2,976 the passes shift off the 4,096 grid,
    /// so the checkpoint planned at 4,096 sits at the pass end 5,024, inside
    /// a four-window span that starts at 2,976. No capped run holds a point,
    /// none holds more than four windows, and a run over part of the prompt
    /// is a run over the whole. One whole group still cuts only at the
    /// deepest checkpoint and the replay point.
    /// MUTATION: capped runs cut only at the deepest checkpoint -> the run
    /// from 2,976 holds the point at 5,024 -> red.
    #[test]
    fn capped_groups_end_at_every_point() {
        let (len, boundaries) = (15_100, [2_976, 14_976]);
        let ends = pass_ends(len, &boundaries, grid(1_024));
        let replay = replay_row(&boundaries, &ends, len);
        let turn = Turn {
            salt: 0,
            prompt_len: len,
            publish: true,
            is_media: false,
            resume: 0,
            last_end: 0,
            ends: ends.clone(),
            lineage: Vec::new(),
            chain: Vec::new(),
            keys: Vec::new(),
            points: plan_points(0, replay, &ends, 1_024, CHECKPOINT_INTERVAL),
            dynamic_points: HashSet::new(),
            cursor: 0,
            reached_replay: false,
            canonical: true,
            uses: Vec::new(),
            checkpoint: None,
            replay: None,
        };
        let rows: Vec<usize> = turn.points.iter().map(|point| point.row).collect();
        assert_eq!(rows, [5_024, 9_120, 13_216, 14_976]);
        let capped = turn.runs(0, len, 1_024, GroupLimit::Windows(4));
        assert_eq!(
            capped
                .iter()
                .map(|run| (run[0].0, run[run.len() - 1].1, run.len()))
                .collect::<Vec<_>>(),
            [
                (0, 2_976, 3),
                (2_976, 5_024, 2),
                (5_024, 9_120, 4),
                (9_120, 13_216, 4),
                (13_216, 14_976, 2),
                (14_976, 15_100, 1),
            ]
        );
        for run in &capped {
            let (start, end) = (run[0].0, run[run.len() - 1].1);
            assert!(
                rows.iter().all(|&row| row <= start || row >= end),
                "a capped run holds a point: {run:?}"
            );
        }
        let part = turn.runs(2_976, 13_216, 1_024, GroupLimit::Windows(4));
        assert_eq!(part, capped[1..4]);
        let whole = turn.runs(0, len, 1_024, GroupLimit::Whole);
        assert_eq!(
            whole
                .iter()
                .map(|run| (run[0].0, run[run.len() - 1].1))
                .collect::<Vec<_>>(),
            [
                (0, 2_976),
                (2_976, 13_216),
                (13_216, 14_976),
                (14_976, 15_100)
            ]
        );
    }

    /// Image block keys bind pass boundaries, prefill window `grid`, and image
    /// digests: block 0 is strictly disjoint from text `pass_keys` even when
    /// block 0 has only text tokens, different pass cuts or images anywhere in
    /// a pass produce distinct keys, final-pass blocks emit no key, and Turn 1
    /// and Turn 2 sharing prefix passes emit identical keys up to replay.
    #[test]
    fn image_block_keys_bind_pass_cuts_grid_and_image_digests() {
        let mut t1 = vec![1u32; 110];
        t1[100..102].copy_from_slice(&OPEN);
        // Image sits in rows 36..66 (blocks 1 and 2; block 0 is pure text).
        let img_a: Vec<(u32, u64)> = (36..66u32)
            .flat_map(|pos| [(pos, 0xAAAA_0001u64), (pos, 0xAAAA_0002u64)])
            .collect();
        let img_b: Vec<(u32, u64)> = (36..66u32)
            .flat_map(|pos| [(pos, 0xBBBB_0001u64), (pos, 0xBBBB_0002u64)])
            .collect();

        // Prompt-prefix-invariant cuts: assistant opening (96) + image end (96).
        let mut cuts1 = boundaries(&t1, &OPEN);
        cuts1.push(66usize.next_multiple_of(BLOCK_ROWS));
        cuts1.sort_unstable();
        cuts1.dedup();
        assert_eq!(cuts1, [96]);
        let ends1 = pass_ends(t1.len(), &cuts1, grid(1024));
        assert_eq!(ends1, [96, 110]);
        assert_eq!(replay_row(&cuts1, &ends1, t1.len()), 96);

        let fp_a = 0x1111_2222_3333_4444u64;
        let fp_b = 0x5555_6666_7777_8888u64;
        let img_keys1 = image_block_keys(&t1, &ends1, 1024, fp_a, &img_a);
        let text_keys1 = pass_keys(&t1, &ends1, 1024);
        assert_eq!(
            img_keys1.len(),
            3,
            "blocks 0..3 covered; final pass omitted"
        );
        assert_eq!(text_keys1.len(), 3);
        assert_eq!(text_keys1[0].len(), 1);
        assert!(
            img_keys1[0].len() >= 3
                && img_keys1[0][0] == IMAGE_TURN_EXTRA_KEY_DOMAIN_V1
                && img_keys1[0][1] == fp_a,
            "image block 0 must carry domain tag + vision_fingerprint + pass_key and stay disjoint from text"
        );
        assert!(is_media_extra_keys(&img_keys1));
        assert!(!is_media_extra_keys(&text_keys1));
        assert_ne!(img_keys1[0], text_keys1[0]);

        // Different vision projector fingerprint changes block 0 (and therefore
        // every chained block hash in the prefix).
        let img_keys_fp_b = image_block_keys(&t1, &ends1, 1024, fp_b, &img_a);
        assert_ne!(img_keys1[0], img_keys_fp_b[0]);

        // Different image inside pass [0, 96) changes every block in that pass,
        // including pure-text block 0, preventing first-writer-wins KV reuse.
        let img_keys_b = image_block_keys(&t1, &ends1, 1024, fp_a, &img_b);
        assert_ne!(img_keys1[0], img_keys_b[0]);
        assert_ne!(img_keys1[1], img_keys_b[1]);
        assert_ne!(img_keys1[2], img_keys_b[2]);

        // Different pass cuts over identical tokens and image change keys.
        let ends_cut = pass_ends(t1.len(), &[64, 96], grid(1024));
        let img_keys_cut = image_block_keys(&t1, &ends_cut, 1024, fp_a, &img_a);
        assert_ne!(img_keys1[0], img_keys_cut[0]);
        assert_ne!(img_keys1[2], img_keys_cut[2]);

        // Different prefill grid over identical pass ends changes keys.
        let img_keys_grid = image_block_keys(&t1, &ends1, 512, fp_a, &img_a);
        assert_ne!(img_keys1[0], img_keys_grid[0]);

        // Turn 2 extends Turn 1: shared prefix passes [0, 96) produce identical
        // block keys for blocks 0..3 so Turn 2 hits Turn 1's replay state.
        let mut t2 = t1.clone();
        t2.resize(150, 2);
        t2[138..140].copy_from_slice(&OPEN);
        let mut cuts2 = boundaries(&t2, &OPEN);
        cuts2.push(66usize.next_multiple_of(BLOCK_ROWS));
        cuts2.sort_unstable();
        cuts2.dedup();
        assert_eq!(cuts2, [96, 128]);
        let ends2 = pass_ends(t2.len(), &cuts2, grid(1024));
        assert_eq!(ends2, [96, 128, 150]);
        assert_eq!(replay_row(&cuts2, &ends2, t2.len()), 128);
        let img_keys2 = image_block_keys(&t2, &ends2, 1024, fp_a, &img_a);
        assert_eq!(img_keys2.len(), 4);
        assert_eq!(img_keys2[..3], img_keys1[..3]);

        // Non-chat prompt (no assistant openings): image-end cut still yields
        // replay row 96 covered by `image_block_keys`.
        let raw_cuts = vec![66usize.next_multiple_of(BLOCK_ROWS)];
        let raw_ends = pass_ends(t1.len(), &raw_cuts, grid(1024));
        assert_eq!(replay_row(&raw_cuts, &raw_ends, t1.len()), 96);
        assert_eq!(
            image_block_keys(&t1, &raw_ends, 1024, fp_a, &img_a).len(),
            3
        );
    }

    #[test]
    fn structural_anchors_portato_plan_and_turn_key_invariance() {
        const USER: [u32; 2] = [9, 7];
        let states = States::with_user_open(OPEN.to_vec(), USER.to_vec());

        let fill = |len: usize, seed: u32| -> Vec<u32> {
            (0..len)
                .map(|i| 100 + ((i as u32) * 11 + seed) % 500)
                .collect()
        };

        // 4-user Portato Turn 1: BP1 = 12_640, BP2 = 20_768, replay = 20_800 (only 32 tokens past BP2!).
        let mut t1 = Vec::new();
        t1.extend(fill(12_650, 1));
        t1.extend(USER); // pos 12_650 -> BP1 = 12_640
        t1.extend(fill(2_998, 2));
        t1.extend(USER);
        t1.extend(fill(2_998, 3));
        t1.extend(USER);
        t1.extend(fill(2_118, 4));
        t1.extend(USER); // pos 20_770 -> BP2 = 20_768
        t1.extend(fill(33, 5));
        let asst1 = t1.len(); // pos 20_805 -> replay = 20_800
        t1.extend(OPEN);
        t1.extend(fill(3, 6));

        let anchors1 = states.structural_anchors(&t1);
        assert_eq!(anchors1, vec![12_640, 20_768]);
        let cuts1 = boundaries(&t1, &OPEN);
        assert_eq!(cuts1, vec![20_800]);
        let pass_cuts1 = merge_cuts(&cuts1, &anchors1);
        assert_eq!(pass_cuts1, vec![12_640, 20_768, 20_800]);
        let ends1 = pass_ends(t1.len(), &pass_cuts1, grid(1024));
        let replay1 = replay_row(&cuts1, &ends1, t1.len());
        assert_eq!(replay1, 20_800);
        let keys1 = pass_keys(&t1, &ends1, 1024);
        assert_eq!(keys1.len(), replay1 / BLOCK_ROWS);

        let points1 =
            plan_points_with_anchors(0, replay1, &ends1, 1024, CHECKPOINT_INTERVAL, &anchors1);
        // BP1 (12_640) and BP2 (20_768) MUST both appear with checkpoint=false, head=true
        // (BP2 must NOT be dropped even though 20_768 + 1024 > 20_800!).
        assert!(points1.contains(&Point {
            row: 12_640,
            checkpoint: false,
            head: true,
        }));
        assert!(points1.contains(&Point {
            row: 20_768,
            checkpoint: false,
            head: true,
        }));
        assert_eq!(
            points1.last(),
            Some(&Point {
                row: 20_800,
                checkpoint: false,
                head: false,
            })
        );

        // Turn::reach does NOT mark reached_replay until the final replay point.
        let mut turn = Turn {
            salt: 0,
            prompt_len: t1.len(),
            publish: true,
            is_media: false,
            resume: 0,
            last_end: 0,
            ends: ends1.clone(),
            lineage: Vec::new(),
            chain: Vec::new(),
            keys: Vec::new(),
            points: points1.clone(),
            dynamic_points: HashSet::new(),
            cursor: 0,
            reached_replay: false,
            canonical: true,
            uses: Vec::new(),
            checkpoint: None,
            replay: None,
        };
        assert_eq!(
            turn.reach(12_640, true),
            Some(Point {
                row: 12_640,
                checkpoint: false,
                head: true,
            })
        );
        assert!(
            !turn.reached_replay,
            "reaching interior BP1 must not mark reached_replay"
        );
        assert_eq!(
            turn.reach(20_768, true),
            Some(Point {
                row: 20_768,
                checkpoint: false,
                head: true,
            })
        );
        assert!(
            !turn.reached_replay,
            "reaching interior BP2 must not mark reached_replay"
        );
        assert_eq!(
            turn.reach(20_800, true),
            Some(Point {
                row: 20_800,
                checkpoint: false,
                head: false,
            })
        );
        assert!(turn.reached_replay);

        // Turn 2: extends Turn 1 with reply, user turn, and second assistant opening.
        let mut t2 = t1.clone();
        t2.extend(fill(120, 7));
        t2.extend(USER);
        t2.extend(fill(80, 8));
        t2.extend(OPEN);
        t2.extend(fill(3, 9));

        let anchors2 = states.structural_anchors(&t2);
        assert_eq!(anchors2, anchors1, "Turn 2 anchors must match Turn 1");
        let cuts2 = boundaries(&t2, &OPEN);
        let pass_cuts2 = merge_cuts(&cuts2, &anchors2);
        let ends2 = pass_ends(t2.len(), &pass_cuts2, grid(1024));
        let keys2 = pass_keys(&t2, &ends2, 1024);
        let end_idx1 = ends1.iter().position(|&e| e == replay1).unwrap();
        assert_eq!(
            ends2[..=end_idx1],
            ends1[..=end_idx1],
            "Turn 2 pass_ends up to Turn 1 replay must be bit-exact"
        );
        assert_eq!(
            keys2[..replay1 / BLOCK_ROWS],
            keys1[..],
            "Turn 2 pass_keys up to Turn 1 replay must be bit-exact"
        );

        // Short-query case: pos(u3) and first_asst share block 20_768 (BP2 == replay1).
        let mut short_q = t1[..20_770].to_vec();
        short_q.extend(USER);
        short_q.extend(fill(10, 10));
        short_q.extend(OPEN); // pos 20_782 -> block 20_768 == BP2!
        short_q.extend(fill(3, 11));
        let sq_anchors = states.structural_anchors(&short_q);
        assert_eq!(sq_anchors, vec![12_640, 20_768]);
        let sq_cuts = boundaries(&short_q, &OPEN);
        let sq_ends = pass_ends(
            short_q.len(),
            &merge_cuts(&sq_cuts, &sq_anchors),
            grid(1024),
        );
        let sq_replay = replay_row(&sq_cuts, &sq_ends, short_q.len());
        assert_eq!(sq_replay, 20_768);
        let sq_points = plan_points_with_anchors(
            0,
            sq_replay,
            &sq_ends,
            1024,
            CHECKPOINT_INTERVAL,
            &sq_anchors,
        );
        assert_eq!(
            sq_points.last(),
            Some(&Point {
                row: 20_768,
                checkpoint: false,
                head: true,
            }),
            "when BP2 coincides with replay, replay itself carries head=true without duplication"
        );
        assert_eq!(sq_points.iter().filter(|p| p.row == 20_768).count(), 1);
        let sq_keys = pass_keys(&short_q, &sq_ends, 1024);
        assert_eq!(
            sq_keys[..20_768 / BLOCK_ROWS],
            keys1[..20_768 / BLOCK_ROWS],
            "short query BP2==replay shares bit-exact pass_keys with longer query"
        );

        // Prompt without asst_open: emits ONLY BP1, and replay_row uses the final
        // block-aligned pass end before len-1 (NOT BP1!).
        let no_asst = &t1[..asst1];
        let na_anchors = states.structural_anchors(no_asst);
        assert_eq!(na_anchors, vec![12_640]);
        let na_cuts = boundaries(no_asst, &OPEN);
        assert!(na_cuts.is_empty());
        let na_ends = pass_ends(
            no_asst.len(),
            &merge_cuts(&na_cuts, &na_anchors),
            grid(1024),
        );
        let na_replay = replay_row(&na_cuts, &na_ends, no_asst.len());
        assert!(
            na_replay > 12_640,
            "without asst_open, replay_row ({na_replay}) must not collapse onto BP1"
        );
    }

    #[test]
    fn recurrent_cell_bytes_and_dynamic_coalesce_points() {
        let codes = MxArray::from_int8(&vec![0i8; 48 * 128 * 128], &[1, 48, 128, 128]).unwrap();
        let scales = MxArray::from_bfloat16(&vec![0u16; 48 * 128 * 4], &[1, 48, 128, 4]).unwrap();
        let int8_layer = LayerCell {
            conv: None,
            recurrent: Some(RecurrentCell::Int8 { codes, scales }),
            ple_conv: None,
            index_blocks: 0,
        };
        assert_eq!(int8_layer.bytes(), 786_432 + 49_152);
        let f32_layer = LayerCell {
            conv: None,
            recurrent: Some(RecurrentCell::F32(
                MxArray::from_float32(&vec![0.0f32; 8 * 8], &[1, 1, 8, 8]).unwrap(),
            )),
            ple_conv: None,
            index_blocks: 0,
        };
        assert_eq!(f32_layer.bytes(), 256);

        let ends = pass_ends(5_000, &[], grid(1_024));
        let replay = 4_096;
        let blocks = replay / BLOCK_ROWS;
        let mut turn = Turn {
            salt: 0,
            prompt_len: 5_000,
            publish: true,
            is_media: false,
            resume: 0,
            last_end: 0,
            ends: ends.clone(),
            lineage: vec![1u32; replay],
            chain: vec![42u64; blocks],
            keys: vec![vec![7u64]; blocks],
            points: plan_points(0, replay, &ends, 1_024, CHECKPOINT_INTERVAL),
            dynamic_points: HashSet::new(),
            cursor: 0,
            reached_replay: false,
            canonical: true,
            uses: Vec::new(),
            checkpoint: None,
            replay: None,
        };
        assert!(turn.can_lead_coalesce());
        assert_eq!(
            turn.extra_prefill_breaks(0),
            vec![1_024, 2_048, 3_072, 4_096]
        );
        // Non-canonical row (not in turn.ends) is refused without mutating turn.ends.
        assert!(!turn.register_dynamic_point(1_536));
        assert_eq!(turn.ends, ends);
        // Canonical row 2048 registers cleanly as dynamic head point.
        assert!(turn.register_dynamic_point(2_048));
        assert!(turn.dynamic_points.contains(&2_048));
        assert_eq!(turn.points[0].row, 2_048);
        assert!(turn.points[0].head && !turn.points[0].checkpoint);
        // Static replay point 4096 returns true without entering dynamic_points.
        assert!(turn.register_dynamic_point(4_096));
        assert!(!turn.dynamic_points.contains(&4_096));
        assert!(!turn.unregister_dynamic_point(4_096));
        assert!(turn.points.iter().any(|p| p.row == 4_096));
        // Unregistering dynamic 2048 removes it cleanly.
        assert!(turn.unregister_dynamic_point(2_048));
        assert!(!turn.points.iter().any(|p| p.row == 2_048));
        // Advance past 1024 -> registering 1024 now fails.
        assert_eq!(turn.reach(1_024, true), None);
        assert!(!turn.register_dynamic_point(1_024));
        // Re-register 3072, reach it, and verify unregister leaves reached point intact.
        assert!(turn.register_dynamic_point(3_072));
        assert_eq!(
            turn.reach(3_072, true),
            Some(Point {
                row: 3_072,
                checkpoint: false,
                head: true,
            })
        );
        assert!(!turn.unregister_dynamic_point(3_072));
        assert_eq!(turn.cursor, 1);
    }
}
