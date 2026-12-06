//! The disk tier of the warm prefix states: Qwen4 adapter over the shared
//! Parker-thread [`crate::disk_tier::prefix_disk::PrefixDisk`] and
//! [`crate::disk_tier::binary_codec`].

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
#[cfg(test)]
use std::time::Instant;

use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheKey, ColdGroup};
use napi::Result;

use super::media::MediaDigest;
use super::prefix_state::{BLOCK_ROWS, Cell, DraftCell, LayerCell, RecurrentCell, Segment};
use crate::array::{DType, MxArray};
use crate::disk_tier::DiskTier;
use crate::disk_tier::binary_codec::{Reader, Sink, Span, Writer};
use crate::disk_tier::prefix_disk::{
    DiskRead, DiskTelemetry, FlushPolicy, PoolBlocks, PrefixCodec, PrefixDisk,
};
use crate::disk_tier::store::{EntryId, HybridStateStore};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

pub(super) use crate::disk_tier::prefix_disk::{Closer, QUEUE_BYTES};
#[cfg(test)]
pub(super) use crate::disk_tier::prefix_disk::{DELAY, MINIMUM_ROWS};

/// Payload format of a state and a segment object (v5 adds per-layer 1-byte
/// `RecurrentCell` tags for per-32 symmetric INT8 + BF16 scale recurrent state).
const FORMAT: u32 = 5;
const MAGIC: &[u8; 4] = b"Q4PS";
const RECURRENT_NONE: u8 = 0;
const RECURRENT_F32: u8 = 1;
const RECURRENT_INT8: u8 = 2;
/// Upper bound on encoded `media_digests` per state (`IMAGE_LIMITS.max_images` is 64)
/// so corrupted disk payloads cannot allocate unbounded vectors during decode.
const MAX_MEDIA_DIGESTS: usize = 64;

/// Counters of the stored states and of their disk tier, read by
/// `residencyInfo`.
#[derive(Default)]
pub(super) struct Telemetry {
    pub(super) states: AtomicU64,
    pub(super) state_bytes: AtomicU64,
    /// The store's counters at its last sync.
    counters: Mutex<super::prefix_state::Counters>,
    /// Shared Parker-thread disk counters.
    disk: Arc<DiskTelemetry>,
}

impl Deref for Telemetry {
    type Target = DiskTelemetry;

    fn deref(&self) -> &Self::Target {
        &self.disk
    }
}

impl Telemetry {
    pub(super) fn sync(&self, states: &super::prefix_state::States) {
        let bytes = states.store.bytes();
        let in_memory = states
            .store
            .entries()
            .filter(|entry| entry.ram().is_some())
            .count();
        self.states.store(in_memory as u64, Ordering::Relaxed);
        self.state_bytes.store(bytes.state_bytes, Ordering::Relaxed);
        *self
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = states.counters;
    }

    /// The store's counters at its last sync.
    pub(super) fn counters(&self) -> super::prefix_state::Counters {
        *self
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The tier as a turn's row reports it: 0 off, 1 persistent, 2
    /// temporary; off once `tier` takes no write any more.
    pub(super) fn mode(&self, tier: &crate::disk_tier::TierHandle) -> u64 {
        self.disk.mode(tier)
    }
}

/// The cold keys of the first `blocks` whole blocks of `tokens` in `group`,
/// block `i` keyed by `keys[i]` (the pass keys).
#[cfg(test)]
pub(super) fn chain(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    tokens: &[u32],
    keys: &[Vec<u64>],
    salt: u64,
    blocks: usize,
) -> Vec<ColdCacheKey> {
    let mut out = Vec::with_capacity(blocks);
    let mut parent = None;
    for (i, extra) in keys.iter().enumerate().take(blocks) {
        let Some(toks) = tokens.get(i * BLOCK_ROWS..(i + 1) * BLOCK_ROWS) else {
            break;
        };
        let key = ColdCacheKey::chain(group, fingerprint, parent, toks, extra, salt, i);
        out.push(key);
        parent = Some(key);
    }
    out
}

// ---------------------------------------------------------------------------
// Codec: header (magic, format, grid, layers, draft flag, media metadata,
// each layer's pooled indexer blocks) + shared binary_codec arrays (BF16/F16/F32).
// ---------------------------------------------------------------------------

struct MediaHeaderRef<'a> {
    is_media: bool,
    rope_delta: i64,
    media_prompt_len: usize,
    media_digests: &'a [MediaDigest],
}

impl MediaHeaderRef<'static> {
    const NONE: Self = Self {
        is_media: false,
        rope_delta: 0,
        media_prompt_len: 0,
        media_digests: &[],
    };
}

struct DecodedHeader {
    grid: usize,
    index_blocks: Vec<usize>,
    recurrent_tags: Vec<u8>,
    draft: bool,
    is_media: bool,
    rope_delta: i64,
    media_prompt_len: usize,
    media_digests: Vec<MediaDigest>,
}

fn valid_int8_recurrent(codes: &MxArray, scales: &MxArray) -> bool {
    let Ok(DType::Int8) = codes.dtype() else {
        return false;
    };
    let Ok(DType::BFloat16) = scales.dtype() else {
        return false;
    };
    let (Ok(cn), Ok(sn)) = (codes.ndim(), scales.ndim()) else {
        return false;
    };
    if cn == 0 || cn != sn {
        return false;
    }
    for axis in 0..cn - 1 {
        let (Ok(cd), Ok(sd)) = (codes.shape_at(axis), scales.shape_at(axis)) else {
            return false;
        };
        if cd != sd {
            return false;
        }
    }
    let (Ok(kd), Ok(ks)) = (codes.shape_at(cn - 1), scales.shape_at(cn - 1)) else {
        return false;
    };
    let block = crate::array::state_codec::STATE_CODEC_BLOCK as i64;
    kd > 0 && kd % block == 0 && ks == kd / block
}

fn encode_to<S: Sink>(
    out: &mut Writer<S>,
    grid: usize,
    index_blocks: &[usize],
    recurrent_tags: &[u8],
    draft: bool,
    media: MediaHeaderRef<'_>,
    arrays: &[Option<&MxArray>],
) -> Result<bool> {
    if recurrent_tags.len() != index_blocks.len() {
        return Ok(false);
    }
    if media.media_digests.len() > MAX_MEDIA_DIGESTS {
        return Ok(false);
    }
    if media.is_media && draft {
        return Ok(false);
    }
    if !media.is_media
        && (media.rope_delta != 0 || media.media_prompt_len != 0 || !media.media_digests.is_empty())
    {
        return Ok(false);
    }
    out.put(MAGIC);
    out.u32(FORMAT);
    out.u64(grid as u64);
    out.u32(index_blocks.len() as u32);
    out.u8(u8::from(draft));
    out.u8(u8::from(media.is_media));
    out.u64(media.rope_delta as u64);
    out.u64(media.media_prompt_len as u64);
    out.u32(media.media_digests.len() as u32);
    for words in media.media_digests {
        for &word in words {
            out.u64(word);
        }
    }
    for &blocks in index_blocks {
        out.u64(blocks as u64);
    }
    for &tag in recurrent_tags {
        out.u8(tag);
    }
    out.arrays(arrays, true)
}

fn encode(
    grid: usize,
    index_blocks: &[usize],
    recurrent_tags: &[u8],
    draft: bool,
    media: MediaHeaderRef<'_>,
    arrays: &[Option<&MxArray>],
) -> Result<Option<Vec<u8>>> {
    let mut out = Writer(Vec::new());
    let encoded = encode_to(
        &mut out,
        grid,
        index_blocks,
        recurrent_tags,
        draft,
        media,
        arrays,
    )?;
    Ok(encoded.then(|| out.into_inner()))
}

fn decode_header(reader: &mut Reader<'_>, bytes_len: usize) -> Option<DecodedHeader> {
    if reader.take(4)? != MAGIC || reader.u32()? != FORMAT {
        return None;
    }
    let grid = reader.usize()?;
    let layers = reader.u32()? as usize;
    let draft = match reader.u8()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let is_media = match reader.u8()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let rope_delta = reader.u64()? as i64;
    let media_prompt_len = reader.usize()?;
    let digests_len = reader.u32()? as usize;
    if digests_len > MAX_MEDIA_DIGESTS {
        return None;
    }
    if !is_media && (rope_delta != 0 || media_prompt_len != 0 || digests_len != 0) {
        return None;
    }
    if is_media && draft {
        return None;
    }
    let mut media_digests = Vec::with_capacity(digests_len);
    for _ in 0..digests_len {
        let words = [reader.u64()?, reader.u64()?, reader.u64()?, reader.u64()?];
        media_digests.push(words);
    }
    if layers > bytes_len / 9 {
        return None;
    }
    let index_blocks = (0..layers)
        .map(|_| reader.usize())
        .collect::<Option<Vec<_>>>()?;
    let mut recurrent_tags = Vec::with_capacity(layers);
    for _ in 0..layers {
        let tag = reader.u8()?;
        if !matches!(tag, RECURRENT_NONE | RECURRENT_F32 | RECURRENT_INT8) {
            return None;
        }
        recurrent_tags.push(tag);
    }
    Some(DecodedHeader {
        grid,
        index_blocks,
        recurrent_tags,
        draft,
        is_media,
        rope_delta,
        media_prompt_len,
        media_digests,
    })
}

fn cell_arrays(cell: &Cell) -> Option<(Vec<Option<&MxArray>>, Vec<usize>, Vec<u8>)> {
    let mut arrays: Vec<Option<&MxArray>> = Vec::new();
    let mut tags: Vec<u8> = Vec::with_capacity(cell.layers.len());
    for layer in &cell.layers {
        arrays.push(layer.conv.as_ref());
        match &layer.recurrent {
            None => tags.push(RECURRENT_NONE),
            Some(RecurrentCell::F32(arr)) => {
                if arr.dtype().ok()? != DType::Float32 {
                    return None;
                }
                tags.push(RECURRENT_F32);
                arrays.push(Some(arr));
            }
            Some(RecurrentCell::Int8 { codes, scales }) => {
                if !valid_int8_recurrent(codes, scales) {
                    return None;
                }
                tags.push(RECURRENT_INT8);
                arrays.push(Some(codes));
                arrays.push(Some(scales));
            }
        }
        arrays.push(layer.ple_conv.as_ref());
    }
    if let Some(draft) = &cell.draft {
        arrays.push(draft.waiting.as_ref());
        arrays.push(Some(&draft.seed));
    }
    let blocks = cell.layers.iter().map(|layer| layer.index_blocks).collect();
    Some((arrays, blocks, tags))
}

fn cell_media_header(cell: &Cell) -> MediaHeaderRef<'_> {
    MediaHeaderRef {
        is_media: cell.is_media(),
        rope_delta: cell.rope_delta,
        media_prompt_len: cell.media_prompt_len,
        media_digests: &cell.media_digests,
    }
}

/// A state's bytes written into `into`, zeros after them to its end, so a
/// state record is one fixed span whatever its row and a reused buffer
/// carries nothing of the last state. False when they do not fit or a dtype
/// has no code.
pub(super) fn encode_cell_into(cell: &Cell, into: &mut [u8]) -> Result<bool> {
    let Some((arrays, blocks, tags)) = cell_arrays(cell) else {
        return Ok(false);
    };
    let mut out = Writer(Span::new(into));
    if !encode_to(
        &mut out,
        cell.grid,
        &blocks,
        &tags,
        cell.draft.is_some(),
        cell_media_header(cell),
        &arrays,
    )? {
        return Ok(false);
    }
    Ok(out.into_inner().finish_zeroed())
}

/// The bytes a state's encoding takes, before any padding.
#[cfg(test)]
pub(super) fn encoded_len(cell: &Cell) -> usize {
    let (arrays, blocks, tags) = cell_arrays(cell).unwrap();
    encode(
        cell.grid,
        &blocks,
        &tags,
        cell.draft.is_some(),
        cell_media_header(cell),
        &arrays,
    )
    .unwrap()
    .unwrap()
    .len()
}

/// The state of [`encode_cell_into`] with `segments` as its draft passes;
/// `None` when the bytes are not a state of `layers` layers. Media states
/// carry no inline MTP draft history even when `lane_has_mtp` is true.
pub(super) fn decode_cell(
    bytes: &[u8],
    layers: usize,
    lane_has_mtp: bool,
    segments: Vec<Segment>,
) -> Option<Cell> {
    let mut reader = Reader::new(bytes);
    let header = decode_header(&mut reader, bytes.len())?;
    let expected_draft = lane_has_mtp && !header.is_media;
    if header.index_blocks.len() != layers
        || header.recurrent_tags.len() != layers
        || header.draft != expected_draft
    {
        return None;
    }
    if !header.draft && !segments.is_empty() {
        return None;
    }
    let mut expected_arrays = 0usize;
    for &tag in &header.recurrent_tags {
        let rec_arrays = match tag {
            RECURRENT_NONE => 0,
            RECURRENT_F32 => 1,
            RECURRENT_INT8 => 2,
            _ => return None,
        };
        expected_arrays = expected_arrays.checked_add(2 + rec_arrays)?;
    }
    if header.draft {
        expected_arrays = expected_arrays.checked_add(2)?;
    }
    let mut arrays = reader.arrays(expected_arrays, true)?;
    let draft = if header.draft {
        let seed = arrays.pop()??;
        let waiting = arrays.pop()?;
        Some(DraftCell {
            segments,
            waiting,
            seed,
        })
    } else {
        None
    };
    let mut arrays = arrays.into_iter();
    let layers = header
        .index_blocks
        .into_iter()
        .zip(header.recurrent_tags)
        .map(|(index_blocks, tag)| {
            let conv = arrays.next()?;
            let recurrent = match tag {
                RECURRENT_NONE => None,
                RECURRENT_F32 => {
                    let arr = arrays.next()??;
                    if arr.dtype().ok()? != DType::Float32 {
                        return None;
                    }
                    Some(RecurrentCell::F32(arr))
                }
                RECURRENT_INT8 => {
                    let codes = arrays.next()??;
                    let scales = arrays.next()??;
                    if !valid_int8_recurrent(&codes, &scales) {
                        return None;
                    }
                    Some(RecurrentCell::Int8 { codes, scales })
                }
                _ => return None,
            };
            let ple_conv = arrays.next()?;
            Some(LayerCell {
                conv,
                recurrent,
                ple_conv,
                index_blocks,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Cell {
        grid: header.grid,
        layers,
        draft,
        is_media: header.is_media,
        rope_delta: header.rope_delta,
        media_digests: header.media_digests,
        media_prompt_len: header.media_prompt_len,
        media_splits_image: header.is_media,
    })
}

fn encode_segment(grid: usize, segment: &Segment) -> Result<Option<Vec<u8>>> {
    encode(
        grid,
        &[],
        &[],
        false,
        MediaHeaderRef::NONE,
        &[
            Some(&segment.keys),
            Some(&segment.values),
            Some(&segment.index),
        ],
    )
}

fn decode_segment(bytes: &[u8]) -> Option<(usize, Segment)> {
    let mut reader = Reader::new(bytes);
    let header = decode_header(&mut reader, bytes.len())?;
    if !header.index_blocks.is_empty()
        || !header.recurrent_tags.is_empty()
        || header.draft
        || header.is_media
    {
        return None;
    }
    let arrays = reader.arrays(3, true)?;
    if !reader.at_end() {
        return None;
    }
    let mut arrays = arrays.into_iter();
    let segment = Segment {
        keys: arrays.next()??,
        values: arrays.next()??,
        index: arrays.next()??,
    };
    let ready = [&segment.keys, &segment.values, &segment.index];
    MxArray::eval_arrays(&ready).ok()?;
    Some((header.grid, segment))
}

// ---------------------------------------------------------------------------
// Qwen4 PrefixCodec and Disk wrapper over shared PrefixDisk.
// ---------------------------------------------------------------------------

type Store = HybridStateStore<Cell>;

/// The shape of a load's state records.
pub(super) struct LaneShape {
    /// One state's payload: every state record is this long.
    pub(super) span: u64,
    pub(super) layers: usize,
    pub(super) grid: usize,
    pub(super) has_mtp: bool,
}

pub(super) struct Qwen4Codec {
    span: u64,
    layers: usize,
    grid: usize,
    has_mtp: bool,
}

impl Qwen4Codec {
    pub(super) fn from_shape(shape: &LaneShape) -> Self {
        Self {
            span: shape.span,
            layers: shape.layers,
            grid: shape.grid,
            has_mtp: shape.has_mtp,
        }
    }
}

impl PrefixCodec for Qwen4Codec {
    type StoreState = Cell;
    type DecodedState = Cell;
    type Segment = Segment;

    const BLOCK_ROWS: usize = BLOCK_ROWS;
    const THREAD_NAME: &'static str = "qwen4-prefix-parker";
    const LOG_PREFIX: &'static str = "qwen4_exp";
    const EXTEND_CURSOR: bool = true;
    const FLUSH_POLICY: FlushPolicy = FlushPolicy::PointsOnly;
    const COUNT_ON_TIER_BYTES: bool = true;

    fn spans(&self) -> Vec<u64> {
        vec![self.span]
    }

    fn geometry(&self) -> String {
        format!(
            "qwen4-cell-v{} {} {} {} {}\n",
            FORMAT,
            self.layers,
            self.grid,
            self.span,
            u8::from(self.has_mtp)
        )
    }

    fn has_draft(&self) -> bool {
        self.has_mtp
    }

    fn segment_stride(&self) -> usize {
        self.grid
    }

    fn segment_format(&self) -> u32 {
        FORMAT
    }

    fn state_matches_lane(&self, cell: &Cell, _row: usize) -> bool {
        let expected_draft = self.has_mtp && !cell.is_media();
        cell.grid == self.grid
            && cell.layers.len() == self.layers
            && cell.draft.is_some() == expected_draft
            && cell.media_digests.len() <= MAX_MEDIA_DIGESTS
    }

    fn state_segment_count(&self, cell: &Cell) -> usize {
        cell.draft.as_ref().map_or(0, |draft| draft.segments.len())
    }

    fn expected_segment_count(&self, row: usize, stride: usize) -> usize {
        (super::memory::cached_draft_rows(row as u64, stride as u64) as usize)
            .checked_div(stride)
            .unwrap_or(0)
    }

    fn encode_state_into(&self, cell: &Cell, into: &mut [u8]) -> Result<bool> {
        encode_cell_into(cell, into)
    }

    fn decode_state(&self, bytes: &[u8], row: usize, segments: Vec<Segment>) -> Option<Cell> {
        let mut cell = decode_cell(bytes, self.layers, self.has_mtp, segments)?;
        cell.media_splits_image = cell.is_media && cell.media_prompt_len >= row;
        let arrays: Vec<&MxArray> = cell.arrays().collect();
        if !arrays.is_empty() {
            MxArray::eval_arrays(&arrays).ok()?;
        }
        (cell.grid == self.grid).then_some(cell)
    }

    fn encode_segment(&self, stride: usize, segment: &Segment) -> Result<Option<Vec<u8>>> {
        encode_segment(stride, segment)
    }

    fn decode_segment(&self, bytes: &[u8]) -> Option<Segment> {
        let (window, segment) = decode_segment(bytes)?;
        (window == self.grid).then_some(segment)
    }
}

/// What [`Disk::read_state`] gave back.
pub(super) enum Read {
    Cell(Cell),
    /// The staging buffer did not come back in time: the object stays.
    Busy,
    /// It did not read back: the object is gone.
    Failed,
}

pub(super) struct Disk(PrefixDisk<Qwen4Codec>);

impl Deref for Disk {
    type Target = PrefixDisk<Qwen4Codec>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Disk {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Disk {
    /// The states over `tier`, its parker started.
    pub(super) fn open(
        tier: Arc<DiskTier>,
        telemetry: Arc<Telemetry>,
        shape: &LaneShape,
    ) -> Result<Self> {
        let codec = Qwen4Codec::from_shape(shape);
        PrefixDisk::open(tier, Arc::clone(&telemetry.disk), codec).map(Self)
    }

    /// The adapter restores the KV blocks of a state's chain from this
    /// store; its prefix lookups run only below a state's row.
    pub(super) fn attach(&self, adapter: &mut PagedKVCacheAdapter) {
        self.0.attach_kv_only(adapter);
    }

    /// Weak: the waiting states, the queued copies and the tier go with this
    /// disk, not with the napi object, whose memory V8 does not see.
    pub(super) fn closer(&self) -> Weak<Closer> {
        self.0.closer()
    }

    /// The napi object's handle on the tier.
    pub(super) fn tier_handle(&self) -> crate::disk_tier::TierHandle {
        self.0.tier_handle()
    }

    /// Memory has dropped `total` stored states so far: a growth asks a
    /// temporary tier for copies for the next `DEMAND_WINDOW`.
    pub(super) fn drops(&mut self, total: u64) {
        self.0.drops(total);
    }

    /// After a command reset the next prime reads nothing from disk: the
    /// purged prefix is prefilled again.
    pub(super) fn reset(&mut self) {
        self.0.reset();
    }

    pub(super) fn take_skip(&mut self) -> bool {
        self.0.take_skip()
    }

    pub(super) fn skips(&self) -> bool {
        self.0.skips()
    }

    pub(super) fn start(
        &mut self,
        seq: SeqId,
        lineage: &[u32],
        keys: &[Vec<u64>],
        hot: &[u64],
        salt: u64,
        window: usize,
    ) {
        self.0.start(seq, lineage, keys, hot, salt, window);
    }

    pub(super) fn published(
        &mut self,
        store: &Store,
        seq: SeqId,
        row: usize,
        draft: Option<&DraftCell>,
        replay: Option<EntryId>,
        head: bool,
    ) {
        self.0.published_with_head(
            store,
            seq,
            row,
            draft.map(|d| d.segments.as_slice()),
            replay,
            head,
        );
    }

    pub(super) fn top_up(&mut self, seq: SeqId, adapter: &mut PagedKVCacheAdapter) {
        self.0.top_up(seq, &mut PoolBlocks(adapter));
    }

    pub(super) fn expedite_point(&mut self, id: EntryId) {
        self.0.expedite_point(id);
    }

    pub(super) fn close(&mut self, seq: SeqId) {
        self.0.close(seq);
    }

    pub(super) fn step(&mut self, store: &mut Store, adapter: &mut PagedKVCacheAdapter) -> bool {
        self.0.step(store, &mut PoolBlocks(adapter))
    }

    pub(super) fn poll_landings(
        &mut self,
        store: &mut Store,
        adapter: &mut PagedKVCacheAdapter,
    ) -> bool {
        self.0.poll_landings(store, &mut PoolBlocks(adapter))
    }

    pub(super) fn step_now(&mut self, store: &mut Store, adapter: &mut PagedKVCacheAdapter) {
        self.0.step_now(store, &mut PoolBlocks(adapter));
    }

    #[cfg(test)]
    pub(super) fn flush_points(
        &mut self,
        store: &mut Store,
        adapter: &mut PagedKVCacheAdapter,
        deadline: Instant,
    ) -> bool {
        self.0
            .flush_points(store, &mut PoolBlocks(adapter), deadline)
    }

    pub(super) fn dispose(&mut self, store: &mut Store, adapter: &mut PagedKVCacheAdapter) {
        self.0.dispose(store, &mut PoolBlocks(adapter));
    }

    pub(super) fn chain_whole(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        row: usize,
        adapter: &PagedKVCacheAdapter,
        draft_window: Option<usize>,
    ) -> Option<Vec<ColdCacheKey>> {
        self.0.chain_whole(
            tokens,
            keys,
            salt,
            row,
            false,
            &|hash| adapter.prefix_cached(hash),
            draft_window,
        )
    }

    pub(super) fn discard(&mut self, store: &mut Store, id: EntryId) {
        self.0.discard(store, id);
    }

    /// Pure in-memory check (zero disk I/O) that `entry` has a landed disk
    /// copy whose state object, full SSD KV block chain, and any required
    /// `HybridDraft` segments are still intact in the cold-cache index.
    pub(super) fn entry_ssd_intact(&self, entry: &crate::disk_tier::store::Entry<Cell>) -> bool {
        let Some(copy) = entry.disk().filter(|copy| copy.landed && !copy.chain_owed) else {
            return false;
        };
        if !self
            .0
            .manager
            .contains_in(&copy.key, ColdGroup::DFlash2State)
        {
            return false;
        }
        let is_media = entry.ram().map_or_else(
            || super::prefix_state::is_media_extra_keys(entry.extra_keys()),
            Cell::is_media,
        );
        let expect_draft = self.0.codec.has_mtp && !is_media;
        self.0
            .chain_whole(
                entry.tokens(),
                entry.extra_keys(),
                entry.salt(),
                entry.depth(),
                true,
                &|_| false,
                expect_draft.then_some(self.0.codec.grid),
            )
            .is_some()
    }

    pub(super) fn note_restored(&self) {
        self.0.restored();
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn adopt(&mut self, store: &mut Store, config: &super::config::Config) -> u64 {
        self.adopt_with_tokenizer(store, config, None)
    }

    pub(super) fn adopt_with_tokenizer(
        &mut self,
        store: &mut Store,
        config: &super::config::Config,
        tokenizer: Option<&crate::tokenizer::Qwen3Tokenizer>,
    ) -> u64 {
        if !self.0.closer.tier.persistent || store.entries().next().is_some() {
            return 0;
        }
        let tier = Arc::clone(&self.0.closer.tier);
        let spans = self.0.codec.spans();
        let geometry = self.0.codec.geometry();
        let (grid, has_mtp) = (self.0.codec.grid, self.0.codec.has_mtp);
        let fp = self.0.fingerprint;
        let manager = Arc::clone(&self.0.manager);
        let codec = &self.0.codec;
        let adopted =
            crate::disk_tier::state_disk::adopt_states(store, &tier, &spans, &geometry, |label| {
                let row = label.tokens.len();
                let is_media = super::prefix_state::is_media_extra_keys(&label.extra_keys);
                let expect_draft = has_mtp && !is_media;
                if expect_draft {
                    let lineage = crate::disk_tier::store::Lineage {
                        tokens: &label.tokens,
                        extra_keys: &label.extra_keys,
                        salt: label.salt,
                    };
                    let draft_chain = crate::disk_tier::state_disk::lineage_keys(
                        ColdGroup::HybridDraft,
                        fp,
                        lineage,
                        BLOCK_ROWS as u32,
                    );
                    let count = codec.expected_segment_count(row, grid);
                    for k in 0..count {
                        let key = crate::disk_tier::binary_codec::draft_segment_key(
                            fp,
                            &draft_chain,
                            &label.tokens,
                            BLOCK_ROWS,
                            grid,
                            k,
                        )?;
                        if !manager.contains_in(&key, ColdGroup::HybridDraft) {
                            return None;
                        }
                    }
                }
                Some((
                    super::memory::state_bytes(config, row as u64, grid as u64, expect_draft),
                    u32::try_from(row).ok()?,
                ))
            });
        self.0
            .telemetry
            .adopted
            .fetch_add(adopted, Ordering::Relaxed);
        if adopted > 0 {
            tracing::info!("qwen4_exp: took back {adopted} stored states from the SSD cache");
            if let Some(tokenizer) = tokenizer {
                crate::disk_tier::state_disk::seed_adopted_history(store, tokenizer, false);
            }
        }
        adopted
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_state(
        &mut self,
        store: &mut Store,
        key: ColdCacheKey,
        row: usize,
        extra_keys: &[Vec<u64>],
        segment_keys: &[ColdCacheKey],
        (layers, grid, draft): (usize, usize, bool),
        bound: u64,
    ) -> Read {
        if (layers, grid, draft) != (self.0.codec.layers, self.0.codec.grid, self.0.codec.has_mtp) {
            self.0.remove_object(&key);
            DiskTelemetry::bump(&self.0.telemetry.dropped_chain);
            return Read::Failed;
        }
        match self
            .0
            .read_state(store, key, row, extra_keys, segment_keys, bound)
        {
            DiskRead::State(cell) => Read::Cell(cell),
            DiskRead::Busy | DiskRead::Io => Read::Busy,
            DiskRead::Failed => Read::Failed,
        }
    }
}

/// Everything that changes a stored state's or block's bits: the model and
/// its checkpoint files, any attached vision projector, the config (quant and
/// KV format included), the page layout, the prefill window and its halving,
/// the assistant opening, the draft head, the GPU generation + core count and
/// this format.
#[allow(clippy::too_many_arguments)]
pub(super) fn fingerprint(
    checkpoint: &str,
    auxiliary: Option<&std::path::Path>,
    vision_identity: Option<&str>,
    config: &super::config::Config,
    pool: &mlx_paged_attn::LayerKVPool,
    window: usize,
    open: &[u32],
    scratch: Option<u64>,
    has_mtp: bool,
) -> Option<ColdCacheFingerprint> {
    #[cfg(target_os = "macos")]
    let gpu_cores = unsafe { mlx_sys::mlx_gpu_core_count() }.max(0) as u32;
    #[cfg(not(target_os = "macos"))]
    let gpu_cores = 0u32;
    fingerprint_with_gpu_cores(
        checkpoint,
        auxiliary,
        vision_identity,
        config,
        pool,
        window,
        open,
        scratch,
        has_mtp,
        gpu_cores,
    )
}

#[allow(clippy::too_many_arguments)]
fn fingerprint_with_gpu_cores(
    checkpoint: &str,
    auxiliary: Option<&std::path::Path>,
    vision_identity: Option<&str>,
    config: &super::config::Config,
    pool: &mlx_paged_attn::LayerKVPool,
    window: usize,
    open: &[u32],
    scratch: Option<u64>,
    has_mtp: bool,
    gpu_cores: u32,
) -> Option<ColdCacheFingerprint> {
    let mut parts: Vec<Vec<u8>> = vec![
        b"qwen4_exp".to_vec(),
        b"qwen4-prefix-v5".to_vec(),
        checkpoint.as_bytes().to_vec(),
    ];
    if super::cuda_qwen4_fast_enabled() {
        // Bind CUDA fast-path execution math (grouped K-quant & NVFP4 kernels)
        // without invalidating macOS Metal's `qwen4-prefix-v5` caches.
        parts.push(b"cuda-fast-v2".to_vec());
    }
    if let Some(vision) = vision_identity {
        parts.push(b"vision".to_vec());
        parts.push(vision.as_bytes().to_vec());
    }
    if let Some(dir) = auxiliary {
        parts.push(b"auxiliary".to_vec());
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".safetensors") || name == "config.json")
            .collect();
        names.sort();
        for name in names {
            let meta = std::fs::metadata(dir.join(&name)).ok()?;
            let mtime = meta
                .modified()
                .ok()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_nanos();
            parts.push(name.into_bytes());
            parts.push(meta.len().to_le_bytes().to_vec());
            parts.push(mtime.to_le_bytes().to_vec());
        }
    }
    parts.push(serde_json::to_vec(config).ok()?);
    parts.push(config.served_context_tokens().to_le_bytes().to_vec());
    parts.push(format!("{:?}", config.rope_scaling).into_bytes());
    let layout = pool.layout();
    for value in [
        u64::from(pool.block_size()),
        pool.num_layers() as u64,
        u64::from(pool.config().num_kv_heads),
        u64::from(pool.config().head_size),
        u64::from(layout.values_token_major),
        u64::from(layout.index_rows),
        u64::from(layout.index_dimension),
        window as u64,
        scratch.unwrap_or(0),
        u64::from(scratch.is_some()),
        u64::from(has_mtp),
    ] {
        parts.push(value.to_le_bytes().to_vec());
    }
    parts.push(format!("{:?}", pool.cache_dtype()).into_bytes());
    parts.push(open.iter().flat_map(|id| id.to_le_bytes()).collect());
    parts.push(
        unsafe { mlx_sys::mlx_gpu_architecture_gen() }
            .to_le_bytes()
            .to_vec(),
    );
    parts.push(gpu_cores.to_le_bytes().to_vec());
    parts.push(
        u64::from(super::decoder::prefix_state_fp32_enabled())
            .to_le_bytes()
            .to_vec(),
    );
    if !crate::accelerator::host_has_metal() {
        let caps = crate::accelerator::caps();
        match caps.host_gpu {
            crate::accelerator::HostGpuBackend::Cuda => {
                parts.push(b"cuda".to_vec());
                let (major, minor) = caps.cuda_sm.unwrap_or((0, 0));
                parts.push(vec![major, minor]);
            }
            crate::accelerator::HostGpuBackend::Metal => {
                parts.push(b"metal".to_vec());
            }
            crate::accelerator::HostGpuBackend::None => {
                parts.push(b"cpu".to_vec());
            }
        }
    }
    Some(ColdCacheFingerprint::from_components(
        parts.iter().map(Vec::as_slice),
    ))
}

#[cfg(test)]
mod v5_tests {
    use super::*;

    /// Q4PS v5 roundtrip for Int8, F32, and None recurrent layers; rejects v4
    /// format tags, invalid Int8 scale geometry, unknown recurrent tags; and
    /// changes fingerprint when `gpu_cores` changes.
    #[test]
    fn prefix_disk_v5_roundtrip_and_fingerprint_epoch() {
        let conv = MxArray::from_bfloat16(&[0x3f80u16; 16], &[1, 4, 4]).unwrap();
        let codes_in: Vec<i8> = (-64..64i8).collect();
        let scales_in: Vec<u16> = vec![0x3f80, 0x4000, 0x7fc0, 0x3c00];
        let codes = MxArray::from_int8(&codes_in, &[1, 2, 2, 32]).unwrap();
        let scales = MxArray::from_bfloat16(&scales_in, &[1, 2, 2, 1]).unwrap();
        let f32_in = vec![1.25f32, -0.5, 0.0, 4.0];
        let f32_rec = MxArray::from_float32(&f32_in, &[1, 1, 2, 2]).unwrap();

        let cell = Cell {
            grid: 1024,
            layers: vec![
                LayerCell {
                    conv: Some(conv),
                    recurrent: Some(RecurrentCell::Int8 {
                        codes: codes.clone(),
                        scales,
                    }),
                    ple_conv: None,
                    index_blocks: 0,
                },
                LayerCell {
                    conv: None,
                    recurrent: Some(RecurrentCell::F32(f32_rec)),
                    ple_conv: None,
                    index_blocks: 0,
                },
                LayerCell {
                    conv: None,
                    recurrent: None,
                    ple_conv: None,
                    index_blocks: 7,
                },
            ],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };

        let len = encoded_len(&cell);
        let mut buf = vec![0u8; len + 64];
        assert!(encode_cell_into(&cell, &mut buf).unwrap());
        assert_eq!(&buf[0..4], b"Q4PS");
        assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 5);

        let decoded = decode_cell(&buf, 3, false, Vec::new()).unwrap();
        assert_eq!(decoded.grid, 1024);
        assert_eq!(decoded.layers.len(), 3);
        match decoded.layers[0].recurrent.as_ref().unwrap() {
            RecurrentCell::Int8 { codes, scales } => {
                assert_eq!(codes.dtype().unwrap(), DType::Int8);
                assert_eq!(scales.dtype().unwrap(), DType::BFloat16);
                assert_eq!(codes.to_int8().unwrap(), codes_in);
                assert_eq!(scales.to_uint16_native().unwrap(), scales_in);
            }
            RecurrentCell::F32(_) => panic!("expected Int8 recurrent cell"),
        }
        match decoded.layers[1].recurrent.as_ref().unwrap() {
            RecurrentCell::F32(arr) => {
                assert_eq!(arr.to_float32_vec().unwrap(), f32_in);
            }
            RecurrentCell::Int8 { .. } => panic!("expected F32 recurrent cell"),
        }
        assert!(decoded.layers[2].recurrent.is_none());
        assert_eq!(decoded.layers[2].index_blocks, 7);

        // Reject FORMAT == 4 payload.
        let mut v4_buf = buf.clone();
        v4_buf[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(decode_cell(&v4_buf, 3, false, Vec::new()).is_none());

        // Reject unknown recurrent tag (byte immediately after 3*8 index_blocks).
        let tags_offset = 4 + 4 + 8 + 4 + 1 + 1 + 8 + 8 + 4 + 3 * 8;
        let mut bad_tag = buf.clone();
        bad_tag[tags_offset] = 9;
        assert!(decode_cell(&bad_tag, 3, false, Vec::new()).is_none());

        // Reject invalid Int8 scale geometry during encode too.
        let bad_scales = MxArray::from_bfloat16(&[0x3f80u16; 8], &[1, 2, 2, 2]).unwrap();
        let bad_cell = Cell {
            grid: 1024,
            layers: vec![LayerCell {
                conv: None,
                recurrent: Some(RecurrentCell::Int8 {
                    codes,
                    scales: bad_scales,
                }),
                ple_conv: None,
                index_blocks: 0,
            }],
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let mut bad_buf = vec![0u8; 4096];
        assert!(!encode_cell_into(&bad_cell, &mut bad_buf).unwrap());

        // Fingerprint changes when gpu_cores changes (e.g. 10-core vs 40-core Mac).
        let cfg = super::super::memory::flash_next_config();
        let pool_cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 1,
            gpu_memory_mb: 64,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        if let Ok(pool) = mlx_paged_attn::LayerKVPool::new(
            pool_cfg,
            2,
            2,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            let fp10 = fingerprint_with_gpu_cores(
                "ckpt",
                None,
                None,
                &cfg,
                &pool,
                1024,
                &[],
                None,
                false,
                10,
            )
            .unwrap();
            let fp40 = fingerprint_with_gpu_cores(
                "ckpt",
                None,
                None,
                &cfg,
                &pool,
                1024,
                &[],
                None,
                false,
                40,
            )
            .unwrap();
            assert_ne!(fp10, fp40, "fingerprint must bind gpu_cores");

            let fp_int8 = {
                let _g = super::super::decoder::scoped_prefix_state_fp32(false);
                fingerprint_with_gpu_cores(
                    "ckpt",
                    None,
                    None,
                    &cfg,
                    &pool,
                    1024,
                    &[],
                    None,
                    false,
                    40,
                )
                .unwrap()
            };
            let fp_fp32 = {
                let _g = super::super::decoder::scoped_prefix_state_fp32(true);
                fingerprint_with_gpu_cores(
                    "ckpt",
                    None,
                    None,
                    &cfg,
                    &pool,
                    1024,
                    &[],
                    None,
                    false,
                    40,
                )
                .unwrap()
            };
            assert_ne!(
                fp_int8, fp_fp32,
                "fingerprint must bind prefix_state_fp32_enabled"
            );
        }
    }
}
