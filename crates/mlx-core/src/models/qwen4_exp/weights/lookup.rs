//! Row-addressable embedding / PLE lookup for `Store`: Metal bank-coalesced
//! batched `WindowBank` LRU, CUDA batched raw-row gather, and background row
//! prefetch.

use super::super::row_fetch::{Fetcher, Job};
use super::{LookupStats, MAX_READ_BYTES, Store, Weight, array_bytes, err};
use crate::array::MxArray;
use napi::Result;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Reader threads for token/PLE rows: 17 random 90 B-2.7 KB reads per token.
/// Direct expert fills yield while these rows are pending.
const ROW_READERS: usize = 32;

/// Maximum inputs per `MxArray::concatenate_many` node in the bank-coalesced
/// gather tree so extreme warm-cache fragmentation never builds a wide concat.
const MAX_CONCAT_FANIN: usize = 32;

/// GGML 16-entry non-linear codebook for `IQ4_NL` (matches `kIQ4NLValues` in
/// `crates/mlx-sys/src/metal/kquant/kquant.h` and `mlx_kquant.cpp`).
#[cfg(unix)]
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Decode one `IQ4_NL` row directly into IEEE BF16 raw `u16` bits.
///
/// Layout per 32-element (18-byte) block (`gguf_kquant.rs` `IQ4NL`):
/// - `blk[0..2]`: little-endian `f16` block scale `d`
/// - `blk[2..18]`: 16 bytes of packed 4-bit codes where byte `lane` stores
///   element `lane` in the low nibble (`& 0x0f`) and element `lane + 16` in
///   the high nibble (`>> 4`).
///
/// Building the 16-entry per-block BF16 LUT matches `kquant_dequantize`
/// (`bfloat(float(d) * float(kIQ4NLValues[code]))`) bit-for-bit with half the
/// multiply/round work and zero branches.
#[cfg(unix)]
#[inline]
fn decode_iq4nl_row_bf16(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 18);
    for (blk, out) in src
        .as_chunks::<18>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut lut = [0u16; 16];
        for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
            *slot = half::bf16::from_f32(d * (kv as f32)).to_bits();
        }
        let qs = &blk[2..18];
        for lane in 0..16 {
            let b = qs[lane];
            out[lane] = lut[(b & 0x0f) as usize];
            out[lane + 16] = lut[(b >> 4) as usize];
        }
    }
}

/// Decode one `Q8_0` row directly into IEEE BF16 raw `u16` bits.
///
/// Layout per 32-element (34-byte) block:
/// - `blk[0..2]`: little-endian `f16` block scale `d`
/// - `blk[2..34]`: 32 signed `i8` codes (`q`)
///
/// Matches GGML `dequantize_row_q8_0` (`bf16(float(d) * float(q))`) bit-for-bit.
#[cfg(unix)]
#[inline]
fn decode_q8_0_row_bf16(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    for (blk, out) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
            *slot = half::bf16::from_f32(d * (q as i8 as f32)).to_bits();
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Copy)]
enum InlineMmapFormat {
    Iq4Nl,
    Q8_0,
}

#[cfg(unix)]
#[inline]
fn decode_inline_rows(
    format: InlineMmapFormat,
    table_bytes: &[u8],
    row_bytes: usize,
    width: usize,
    ids: &[usize],
    dst: &mut [u16],
) {
    match format {
        InlineMmapFormat::Iq4Nl => {
            for (i, &row_id) in ids.iter().enumerate() {
                let src_off = row_id * row_bytes;
                let dst_off = i * width;
                decode_iq4nl_row_bf16(
                    &table_bytes[src_off..src_off + row_bytes],
                    &mut dst[dst_off..dst_off + width],
                );
            }
        }
        InlineMmapFormat::Q8_0 => {
            for (i, &row_id) in ids.iter().enumerate() {
                let src_off = row_id * row_bytes;
                let dst_off = i * width;
                decode_q8_0_row_bf16(
                    &table_bytes[src_off..src_off + row_bytes],
                    &mut dst[dst_off..dst_off + width],
                );
            }
        }
    }
}

/// One lookup window's Metal buffer, shared by the rows it imported. It is
/// released with its last row view, so it is charged whole until then.
pub struct WindowBank {
    pub bytes: u64,
    pub(super) views: usize,
    /// Backing `[retain, width]` decoded Metal buffer for O(1) bank-coalesced `take()`.
    pub(super) buffer: MxArray,
    /// Row ID -> slot index within `buffer` (unique per bank).
    pub(super) slots: HashMap<usize, i32>,
}

/// Concatenate a slice of arrays in bounded fan-in rounds (<= `MAX_CONCAT_FANIN`
/// inputs per MLX concat node).
fn concatenate_bounded(mut parts: Vec<MxArray>) -> Result<MxArray> {
    if parts.len() == 1 {
        return parts
            .pop()
            .ok_or_else(|| err("concatenate_bounded expected non-empty parts"));
    }
    while parts.len() > MAX_CONCAT_FANIN {
        let mut next = Vec::with_capacity(parts.len().div_ceil(MAX_CONCAT_FANIN));
        for chunk in parts.chunks(MAX_CONCAT_FANIN) {
            if chunk.len() == 1 {
                next.push(chunk[0].clone());
            } else {
                next.push(MxArray::concatenate_many(chunk.iter().collect(), Some(0))?);
            }
        }
        parts = next;
    }
    if parts.len() == 1 {
        parts
            .pop()
            .ok_or_else(|| err("concatenate_bounded expected final part"))
    } else {
        MxArray::concatenate_many(parts.iter().collect(), Some(0))
    }
}

/// Read `row_id` directly into `dst` (zero intermediate `Vec<u8>` on Unix).
fn read_row_into(
    d: &super::Tensor,
    file: &std::fs::File,
    row_id: usize,
    dst: &mut [u8],
) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let (offset, bytes) = d.range(row_id, 1)?;
        if dst.len() != bytes as usize {
            return Err(err("SSD row payload does not match its descriptor"));
        }
        file.read_exact_at(dst, offset).map_err(err)
    }
    #[cfg(not(unix))]
    {
        let bytes = d.read_rows(file, row_id, 1)?;
        if dst.len() != bytes.len() {
            return Err(err("SSD row payload does not match its descriptor"));
        }
        dst.copy_from_slice(&bytes);
        Ok(())
    }
}

/// One cached raw quantized row in the CUDA host-RAM row cache, with a CLOCK
/// (second-chance) reference bit set on every cache hit.
pub struct RawRowEntry {
    pub bytes: Vec<u8>,
    pub referenced: bool,
}

/// Byte cap for the CUDA host-RAM raw-row cache (`token_embd` /
/// `per_layer_token_embd`). Uses 75% of the row-cache budget up to 768 MiB
/// (3x the original 256 MiB CLOCK cap while keeping host WDDM commit bounded),
/// defaults to 256 MiB when unbounded (`0`), and respects tiny budgets
/// (`< 16 MiB`) verbatim so unit tests can exercise tight eviction bounds.
pub fn cuda_raw_rows_limit(cache_limit: u64) -> u64 {
    if cache_limit == 0 {
        256 << 20
    } else {
        let three_quarters = ((cache_limit as u128 * 3) / 4) as u64;
        three_quarters.min(768 << 20).max(cache_limit.min(16 << 20))
    }
}

/// Borrowed lookup key for `HashMap<(String, usize), RawRowEntry>` so CUDA
/// raw-row cache checks and reads allocate zero `String`s.
trait RawRowKey {
    fn raw_row_key(&self) -> (&str, usize);
}

impl RawRowKey for (String, usize) {
    fn raw_row_key(&self) -> (&str, usize) {
        (self.0.as_str(), self.1)
    }
}

struct RawRowKeyRef<'a>(&'a str, usize);

impl RawRowKey for RawRowKeyRef<'_> {
    fn raw_row_key(&self) -> (&str, usize) {
        (self.0, self.1)
    }
}

impl<'a> std::borrow::Borrow<dyn RawRowKey + 'a> for (String, usize) {
    fn borrow(&self) -> &(dyn RawRowKey + 'a) {
        self
    }
}

impl PartialEq for dyn RawRowKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.raw_row_key() == other.raw_row_key()
    }
}

impl Eq for dyn RawRowKey + '_ {}

impl std::hash::Hash for dyn RawRowKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (name, row) = self.raw_row_key();
        name.hash(state);
        row.hash(state);
    }
}

#[inline]
fn raw_row_get_mut<'a>(
    map: &'a mut HashMap<(String, usize), RawRowEntry>,
    name: &str,
    row_id: usize,
) -> Option<&'a mut RawRowEntry> {
    let key = RawRowKeyRef(name, row_id);
    map.get_mut(&key as &(dyn RawRowKey + '_))
}

#[inline]
pub fn raw_row_contains(
    map: &HashMap<(String, usize), RawRowEntry>,
    name: &str,
    row_id: usize,
) -> bool {
    let key = RawRowKeyRef(name, row_id);
    map.contains_key(&key as &(dyn RawRowKey + '_))
}

/// Borrowed lookup key for `HashMap<(String, usize, usize), Arc<Weight>>` so
/// decoded-row LRU presence checks allocate zero `String`s.
trait CacheKey {
    fn cache_key(&self) -> (&str, usize, usize);
}

impl CacheKey for (String, usize, usize) {
    fn cache_key(&self) -> (&str, usize, usize) {
        (self.0.as_str(), self.1, self.2)
    }
}

struct CacheKeyRef<'a>(&'a str, usize, usize);

impl CacheKey for CacheKeyRef<'_> {
    fn cache_key(&self) -> (&str, usize, usize) {
        (self.0, self.1, self.2)
    }
}

impl<'a> std::borrow::Borrow<dyn CacheKey + 'a> for (String, usize, usize) {
    fn borrow(&self) -> &(dyn CacheKey + 'a) {
        self
    }
}

impl PartialEq for dyn CacheKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cache_key() == other.cache_key()
    }
}

impl Eq for dyn CacheKey + '_ {}

impl std::hash::Hash for dyn CacheKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (name, start, rows) = self.cache_key();
        name.hash(state);
        start.hash(state);
        rows.hash(state);
    }
}

#[inline]
fn cache_contains(
    map: &HashMap<(String, usize, usize), Arc<Weight>>,
    name: &str,
    start: usize,
    rows: usize,
) -> bool {
    let key = CacheKeyRef(name, start, rows);
    map.contains_key(&key as &(dyn CacheKey + '_))
}

impl Store {
    /// True when `name` is an `mmap`-backed GGUF `IQ4_NL` or `Q8_0` table (not
    /// in `self.banks`) whose rows decode inline into contiguous BF16 without
    /// `Fetcher`, `KQuantRepacker` / affine repack, GPU `mlx_dequantize`, or
    /// `WindowBank` LRU churn.
    #[cfg(unix)]
    fn can_direct_mmap_inline(&self, name: &str) -> bool {
        !self.banks.contains_key(name)
            && self.tensors.get(name).is_some_and(|d| {
                matches!(
                    d.encoding,
                    super::Encoding::Gguf(
                        crate::utils::gguf::GgufTensorType::IQ4NL
                            | crate::utils::gguf::GgufTensorType::Q8_0
                    )
                ) && self.mapped_files.contains_key(&d.path)
            })
    }

    #[cfg(not(unix))]
    #[inline]
    fn can_direct_mmap_inline(&self, _name: &str) -> bool {
        false
    }

    /// True when background `Fetcher` row prefetch is unnecessary for `name`
    /// (already GPU-resident in `self.banks` or served by zero-churn inline
    /// `mmap` `IQ4_NL` / `Q8_0` -> `BF16`).
    pub fn skips_row_prefetch(&self, name: &str) -> bool {
        self.banks.contains_key(name) || self.can_direct_mmap_inline(name)
    }

    /// Issue non-blocking OS `madvise(MADV_WILLNEED)` hints for `rows` of an
    /// `mmap`-backed table so page-ins overlap with GPU compute (no-op when
    /// resident in `self.banks`, not `mmap`-backed, or on non-Unix platforms).
    pub(in super::super) fn advise_mmap_rows(&self, name: &str, rows: &[usize]) {
        #[cfg(unix)]
        {
            if rows.is_empty() || self.banks.contains_key(name) {
                return;
            }
            let Some(d) = self.tensors.get(name) else {
                return;
            };
            let Some(mapped) = self.mapped_files.get(&d.path) else {
                return;
            };
            let Ok(total_rows) = d.rows() else {
                return;
            };
            let Ok(row_bytes_u64) = d.row_bytes() else {
                return;
            };
            let Ok(row_bytes) = usize::try_from(row_bytes_u64) else {
                return;
            };
            if row_bytes == 0 {
                return;
            }
            let mut unique: Vec<usize> = rows.iter().copied().filter(|&r| r < total_rows).collect();
            if unique.is_empty() {
                return;
            }
            unique.sort_unstable();
            unique.dedup();
            let mut ranges: Vec<(u64, usize)> = Vec::with_capacity(unique.len());
            for row in unique {
                if let Some(off) = (row as u64)
                    .checked_mul(row_bytes_u64)
                    .and_then(|rel| d.offset.checked_add(rel))
                {
                    ranges.push((off, row_bytes));
                }
            }
            mapped.advise_willneed(&ranges);
        }
        #[cfg(not(unix))]
        let _ = (name, rows);
    }

    /// Zero-churn inline `IQ4_NL` / `Q8_0` -> `BF16` decode directly from the
    /// shard `mmap`. Eliminates `HashMap` dedup, `KQuantRepacker` / affine
    /// repack, MLX staging allocs, GPU `mlx_dequantize`, and `WindowBank`
    /// `slice_axis`/`HashMap`/`touch` churn across both `M = 1` AR decode
    /// (~1.5 µs) and `M = 1024..8192` prefill (< 1 ms parallel across up to 16
    /// threads), with no 65,536-row cap.
    #[cfg(unix)]
    fn lookup_rows_mmap_inline(
        &mut self,
        name: &str,
        ids: &[usize],
        total_rows: usize,
        width: usize,
    ) -> Result<Option<MxArray>> {
        let Some(d) = self.tensors.get(name) else {
            return Ok(None);
        };
        let (format, block_bytes) = match d.encoding {
            super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::IQ4NL) => {
                (InlineMmapFormat::Iq4Nl, 18usize)
            }
            super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::Q8_0) => {
                (InlineMmapFormat::Q8_0, 34usize)
            }
            _ => return Ok(None),
        };
        if !width.is_multiple_of(32) {
            return Ok(None);
        }
        let row_bytes = (width / 32) * block_bytes;
        if d.row_bytes()? as usize != row_bytes {
            return Ok(None);
        }
        let Some(mapped) = self.mapped_files.get(&d.path).cloned() else {
            return Ok(None);
        };
        let Some(table_len) = total_rows.checked_mul(row_bytes) else {
            return Ok(None);
        };
        let Some(table_bytes) = mapped.slice(d.offset, table_len) else {
            return Ok(None);
        };
        let total_elems = ids
            .len()
            .checked_mul(width)
            .ok_or_else(|| err("Inline mmap lookup output size overflow"))?;
        let shape = [ids.len() as i64, width as i64];

        self.lookup
            .lookups
            .fetch_add(ids.len() as u64, Ordering::Relaxed);
        self.count_bytes_read((ids.len() as u64).saturating_mul(row_bytes as u64));

        // Stack fast path for `M = 1` AR decode (16 rows x 128 = 2048 BF16 = 4 KiB):
        // zero heap allocations, ~1.5 us end-to-end.
        if ids.len() <= 256 && total_elems <= 2048 {
            let mut stack_out = [0u16; 2048];
            let dst = &mut stack_out[..total_elems];
            decode_inline_rows(format, table_bytes, row_bytes, width, ids, dst);
            return MxArray::from_bfloat16(dst, &shape).map(Some);
        }

        #[cfg(not(any(test, feature = "test-hooks")))]
        let allow_workers = true;
        #[cfg(any(test, feature = "test-hooks"))]
        let allow_workers = self.row_readers;

        let mut out = vec![0u16; total_elems];
        if ids.len() <= 256 || !allow_workers {
            decode_inline_rows(format, table_bytes, row_bytes, width, ids, &mut out);
        } else {
            let max_workers = std::thread::available_parallelism()
                .map_or(8, std::num::NonZeroUsize::get)
                .min(16);
            let workers = max_workers.min(ids.len().div_ceil(256)).max(1);
            let chunk_rows = ids.len().div_ceil(workers);
            std::thread::scope(|scope| {
                for (id_chunk, out_chunk) in ids
                    .chunks(chunk_rows)
                    .zip(out.chunks_mut(chunk_rows * width))
                {
                    scope.spawn(move || {
                        decode_inline_rows(
                            format,
                            table_bytes,
                            row_bytes,
                            width,
                            id_chunk,
                            out_chunk,
                        );
                    });
                }
            });
        }
        MxArray::from_bfloat16(&out, &shape).map(Some)
    }

    /// Gather a bounded lookup window, sharing duplicate rows. Decoded rows
    /// use the existing Store-owned LRU and its byte accounting, so no second
    /// cache is reserved. The gather stays lazy: the layer that consumes it
    /// submits the imports and dequantizations with its own graph instead of
    /// draining the GPU at the token start.
    pub fn lookup_rows(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        let (total_rows, width) = {
            let d = self.descriptor(name)?;
            (d.rows()?, d.width()?)
        };
        if ids.is_empty() || ids.iter().any(|&id| id >= total_rows) {
            return Err(err("Lookup window exceeds tensor or staging bounds"));
        }
        #[cfg(unix)]
        if !self.banks.contains_key(name)
            && let Some(arr) = self.lookup_rows_mmap_inline(name, ids, total_rows, width)?
        {
            return Ok(arr);
        }
        if super::super::cuda_qwen4_fast_enabled()
            && !self.banks.contains_key(name)
            && (self.plan.direct || total_rows > 1024)
        {
            // Deduplicate the full `ids` slice first, then chunk only unique
            // rows within MAX_READ_BYTES and 65,535 rows so duplicate rows
            // across C=4096..8192 prefill chunks (e.g. PLE 16*M = 65K..131K)
            // are never decoded or uploaded multiple times.
            let max_rows = ((MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize)
                .clamp(1, 65535);
            return self.lookup_rows_cuda_batched(name, ids, max_rows);
        }
        // Automatically chunk large prefill windows (e.g. M = 4096..8192) so
        // each staging batch respects `MAX_READ_BYTES` and 65,536 rows without
        // failing large prefill chunks.
        let max_rows =
            ((MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize).clamp(1, 65536);
        if ids.len() > max_rows {
            let mut parts = Vec::with_capacity(ids.len().div_ceil(max_rows));
            for chunk in ids.chunks(max_rows) {
                parts.push(self.lookup_rows_chunk(name, chunk)?);
            }
            return concatenate_bounded(parts);
        }
        self.lookup_rows_chunk(name, ids)
    }

    fn lookup_rows_chunk(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        // Single-row warm-LRU fast path (e.g. decode `embed_token`): avoids
        // `Tensor::clone()`, `HashMap`, and `Vec` allocations while preserving
        // exact lookup stats and LRU touch semantics.
        if ids.len() == 1 && !self.banks.contains_key(name) {
            let key = (name.to_owned(), ids[0], 1);
            if let Some(w) = self.cache.get(&key).cloned() {
                LookupStats::count(&self.lookup.lookups);
                if !self.protected.contains(&key) {
                    self.touch(key);
                }
                return w.dense_pending();
            }
        }

        // 1. Deduplicate `ids` in one pass into `unique_ids` and `order`.
        let mut unique_ids: Vec<usize> = Vec::with_capacity(ids.len());
        let mut order: Vec<i32> = Vec::with_capacity(ids.len());
        let mut identity = true;
        if ids.len() <= 32 {
            for (pos, &id) in ids.iter().enumerate() {
                let slot = if let Some(idx) = unique_ids.iter().position(|&u| u == id) {
                    identity = false;
                    idx as i32
                } else {
                    let slot = unique_ids.len() as i32;
                    if slot as usize != pos {
                        identity = false;
                    }
                    unique_ids.push(id);
                    slot
                };
                order.push(slot);
            }
        } else {
            let mut unique_map: HashMap<usize, i32> = HashMap::with_capacity(ids.len());
            for (pos, &id) in ids.iter().enumerate() {
                let slot = if let Some(&slot) = unique_map.get(&id) {
                    identity = false;
                    slot
                } else {
                    let slot = unique_ids.len() as i32;
                    if slot as usize != pos {
                        identity = false;
                    }
                    unique_ids.push(id);
                    unique_map.insert(id, slot);
                    slot
                };
                order.push(slot);
            }
        }

        // Fast path for tensors fully resident in `self.banks`: 1 take + 1 dequant
        // instead of per-row slice + dequant + N-way concat.
        if let Some(bank) = self.banks.get(name).cloned() {
            for _ in &unique_ids {
                LookupStats::count(&self.lookup.lookups);
            }
            if bank.scales.is_none() {
                let all_ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
                return bank
                    .values
                    .take(&MxArray::from_int32(&all_ids, &[all_ids.len() as i64])?, 0);
            }
            let uniq_i32: Vec<i32> = unique_ids.iter().map(|&id| id as i32).collect();
            let idx_arr = MxArray::from_int32(&uniq_i32, &[uniq_i32.len() as i64])?;
            let gathered = Weight {
                values: bank.values.take(&idx_arr, 0)?,
                dense_bf16: None,
                scales: bank
                    .scales
                    .as_ref()
                    .map(|s| s.take(&idx_arr, 0))
                    .transpose()?,
                biases: bank
                    .biases
                    .as_ref()
                    .map(|b| b.take(&idx_arr, 0))
                    .transpose()?,
                qlinear: None,
                ..(*bank).clone()
            };
            let dense = gathered.dense_pending()?;
            return if identity {
                Ok(dense)
            } else {
                dense.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
            };
        }

        // 2. Partition `unique_ids` into cached hits (grouped by `bank_id` for
        //    coalesced `bank.buffer.take`) and misses.
        let mut bank_hits: HashMap<u64, Vec<(usize, i32, MxArray)>> = HashMap::new();
        let mut bank_buffers: HashMap<u64, MxArray> = HashMap::new();
        let mut bank_order: Vec<u64> = Vec::new();
        let mut standalone_hits: Vec<(usize, MxArray)> = Vec::new();
        let mut hit_rows: Vec<usize> = Vec::new();
        let mut miss_ids: Vec<(usize, usize)> = Vec::new();
        let mut cache_key = (name.to_owned(), 0usize, 1usize);

        for (unique_slot, &row_id) in unique_ids.iter().enumerate() {
            LookupStats::count(&self.lookup.lookups);
            cache_key.1 = row_id;
            if let Some(w) = self.cache.get(&cache_key).cloned() {
                if !self.protected.contains(&cache_key) {
                    hit_rows.push(row_id);
                }
                if let Some(&bank_id) = self.row_bank.get(&cache_key)
                    && let Some(bank) = self.window_banks.get(&bank_id)
                    && let Some(&slot_in_bank) = bank.slots.get(&row_id)
                {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        bank_buffers.entry(bank_id)
                    {
                        entry.insert(bank.buffer.clone());
                        bank_order.push(bank_id);
                    }
                    bank_hits.entry(bank_id).or_default().push((
                        unique_slot,
                        slot_in_bank,
                        w.values.clone(),
                    ));
                } else {
                    standalone_hits.push((unique_slot, w.dense_pending()?));
                }
            } else {
                LookupStats::count(&self.lookup.misses);
                miss_ids.push((unique_slot, row_id));
            }
        }

        // Touch hits before any eviction so rows hit by this window stay ahead
        // of stale entries from older windows.
        for row_id in hit_rows {
            self.touch((name.to_owned(), row_id, 1));
        }

        // 3. Batched raw-byte gather + ONE `import_bytes` + ONE `dense_pending()`
        //    for ALL `M = miss_ids.len()` misses.
        let miss_count = miss_ids.len();
        let mut fresh_opt: Option<MxArray> = None;

        if miss_count > 0 {
            let d = self.descriptor(name)?.clone();
            let row_bytes = d.row_bytes()? as usize;
            let total_raw_bytes = (miss_count as u64).saturating_mul(row_bytes as u64);

            // Check active memory budget and macOS growth headroom ONCE for the batch.
            if let Some(limit) =
                self.active_limit(crate::cache_limit::coordinator().registered_pool_bytes())
            {
                super::super::memory::check_active_memory_budget(
                    limit,
                    crate::array::memory::anonymous_active_memory,
                    crate::array::memory::clear_cache,
                    std::thread::sleep,
                )?;
            }
            super::super::memory::maintain_freelist(self.plan.physical_bytes);
            if cfg!(target_os = "macos") && self.growth_bytes >= 256 << 20 {
                super::super::memory::check_growth_headroom(self.plan.use_direct_turn_floor())?;
                self.growth_bytes = 0;
            }

            let mut raw_buf = vec![0u8; miss_count.saturating_mul(row_bytes)];

            // Pull any prefetched rows from `self.rows` via O(N) `take_many`.
            let mut need_read: Vec<(usize, usize)> = Vec::new();
            if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = miss_ids
                    .iter()
                    .map(|&(_, row_id)| (name.to_string(), row_id))
                    .collect();
                let fetched = fetcher.take_many(&keys);
                for (miss_idx, (&(_, row_id), item)) in miss_ids.iter().zip(fetched).enumerate() {
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            let dst = miss_idx * row_bytes;
                            raw_buf[dst..dst + row_bytes].copy_from_slice(&bytes);
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push((miss_idx, row_id));
                        }
                    }
                }
            } else {
                need_read.extend(
                    miss_ids
                        .iter()
                        .enumerate()
                        .map(|(miss_idx, &(_, row_id))| (miss_idx, row_id)),
                );
            }

            if !need_read.is_empty() {
                // Sort ascending by row_id (= ascending file offset) for sequential I/O.
                need_read.sort_unstable_by_key(|&(_, row_id)| row_id);

                #[cfg(not(any(test, feature = "test-hooks")))]
                let allow_workers = true;
                #[cfg(any(test, feature = "test-hooks"))]
                let allow_workers = self.row_readers;

                // Fast zero-syscall mmap gather when the tensor's shard is mapped
                // (e.g. `per_layer_token_embd.weight`): avoids `Fetcher` mutex /
                // condvar wakeups, `Job` heap allocations, and `pread` syscalls.
                #[cfg(unix)]
                if let Some(mapped) = self.mapped_files.get(&d.path).cloned() {
                    let mut fallback = Vec::new();
                    if need_read.len() <= 256 || !allow_workers {
                        for &(miss_idx, row_id) in &need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && let Some(src) = mapped.slice(offset, row_bytes)
                            {
                                let dst = miss_idx * row_bytes;
                                raw_buf[dst..dst + row_bytes].copy_from_slice(src);
                            } else {
                                fallback.push((miss_idx, row_id));
                            }
                        }
                    } else {
                        let mut ranges: Vec<(usize, u64)> = Vec::with_capacity(need_read.len());
                        for &(miss_idx, row_id) in &need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && mapped.slice(offset, row_bytes).is_some()
                            {
                                ranges.push((miss_idx, offset));
                            } else {
                                fallback.push((miss_idx, row_id));
                            }
                        }
                        if !ranges.is_empty() {
                            let mut scratch = vec![0u8; ranges.len().saturating_mul(row_bytes)];
                            let workers = 16usize.min(ranges.len().div_ceil(64)).max(1);
                            let chunk_rows = ranges.len().div_ceil(workers);
                            let mapped_ref = &mapped;
                            std::thread::scope(|scope| {
                                for (r_chunk, s_chunk) in ranges
                                    .chunks(chunk_rows)
                                    .zip(scratch.chunks_mut(chunk_rows * row_bytes))
                                {
                                    scope.spawn(move || {
                                        for (i, &(_, offset)) in r_chunk.iter().enumerate() {
                                            if let Some(src) = mapped_ref.slice(offset, row_bytes) {
                                                let off = i * row_bytes;
                                                s_chunk[off..off + row_bytes].copy_from_slice(src);
                                            }
                                        }
                                    });
                                }
                            });
                            for (i, &(miss_idx, _)) in ranges.iter().enumerate() {
                                let src = i * row_bytes;
                                let dst = miss_idx * row_bytes;
                                raw_buf[dst..dst + row_bytes]
                                    .copy_from_slice(&scratch[src..src + row_bytes]);
                            }
                        }
                    }
                    need_read = fallback;
                }

                if allow_workers && need_read.len() >= 32 {
                    if self.rows.is_none() {
                        self.rows = Some(
                            Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending))
                                .map_err(err)?,
                        );
                    }
                    let file = self.file(&d.path)?;
                    let path = self.path_arc(&d.path);
                    let mut jobs = Vec::with_capacity(need_read.len());
                    let mut keys = Vec::with_capacity(need_read.len());
                    for &(_, row_id) in &need_read {
                        let (offset, len) = d.range(row_id, 1)?;
                        let key = (name.to_string(), row_id);
                        jobs.push(Job {
                            key: key.clone(),
                            file: Arc::clone(&file),
                            path: Some(Arc::clone(&path)),
                            offset,
                            len: len as usize,
                        });
                        keys.push(key);
                    }
                    if let Some(fetcher) = self.rows.as_ref() {
                        fetcher.request(jobs);
                        let got = fetcher.take_many(&keys);
                        let mut fallback = Vec::new();
                        for (&(miss_idx, row_id), item) in need_read.iter().zip(got) {
                            match item {
                                Some((Ok(bytes), _)) if bytes.len() == row_bytes => {
                                    let dst = miss_idx * row_bytes;
                                    raw_buf[dst..dst + row_bytes].copy_from_slice(&bytes);
                                }
                                _ => fallback.push((miss_idx, row_id)),
                            }
                        }
                        need_read = fallback;
                    }
                }

                if !need_read.is_empty() {
                    let file = self.file(&d.path)?;
                    for (miss_idx, row_id) in need_read {
                        let dst = miss_idx * row_bytes;
                        read_row_into(&d, &file, row_id, &mut raw_buf[dst..dst + row_bytes])?;
                    }
                }
            }

            // ONE import + ONE lazy dequantization for all `M` misses.
            let fresh = d
                .import_bytes_with_cache(&raw_buf, miss_count, false)?
                .dense_pending()?;
            self.count_bytes_read(total_raw_bytes);

            let total_fresh_bytes = array_bytes(&fresh)?;
            let row_decoded_bytes = total_fresh_bytes / (miss_count as u64);
            self.growth_bytes += total_fresh_bytes;

            // 4. Exact LRU eviction & `WindowBank` insertion matching sequential
            //    per-row eviction semantics (preserving every `weights/tests.rs` invariant).
            let evict_target = self.cache_limit.saturating_sub(MAX_READ_BYTES * 3);
            let non_evictable = self
                .bank_bytes
                .saturating_add(self.slot_bytes)
                .saturating_add(self.protected_bytes);
            if non_evictable > evict_target {
                self.evict_to(evict_target)?;
            }
            let room = evict_target.saturating_sub(non_evictable);
            let max_surviving = room
                .checked_div(row_decoded_bytes)
                .map_or(miss_count, |n| n as usize + 1);
            let retain = miss_count.min(max_surviving);
            let dropped = miss_count - retain;
            let target_before =
                evict_target.saturating_sub((retain.saturating_sub(1) as u64) * row_decoded_bytes);
            self.evict_to(target_before)?;

            if dropped > 0 {
                self.lookup
                    .evicted_rows
                    .fetch_add(dropped as u64, Ordering::Relaxed);
                self.lookup
                    .evicted_row_bytes
                    .fetch_add((dropped as u64) * row_decoded_bytes, Ordering::Relaxed);
            }

            if retain == 1 {
                let (_, row_id) = miss_ids[miss_count - 1];
                let single = if miss_count == 1 {
                    fresh.clone()
                } else {
                    fresh
                        .slice_axis(0, (miss_count - 1) as i64, miss_count as i64)?
                        .deep_copy()?
                };
                let single_bytes = array_bytes(&single)?;
                let key = (name.to_string(), row_id, 1);
                self.cache.insert(
                    key,
                    Arc::new(Weight {
                        values: single,
                        dense_bf16: None,
                        scales: None,
                        biases: None,
                        group: 0,
                        bits: 0,
                        mode: String::new(),
                        q8_symmetric_128: false,
                        qlinear: None,
                    }),
                );
                self.cache_bytes += single_bytes;
                self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            } else if retain > 1 {
                let bank_buf = if retain == miss_count {
                    fresh.clone()
                } else {
                    fresh
                        .slice_axis(0, dropped as i64, miss_count as i64)?
                        .deep_copy()?
                };
                let bank_bytes = array_bytes(&bank_buf)?;
                let bank_id = self.next_window_bank;
                self.next_window_bank += 1;
                let mut slots = HashMap::with_capacity(retain);
                for (i, &(_, row_id)) in miss_ids[dropped..].iter().enumerate() {
                    let key = (name.to_string(), row_id, 1);
                    let view = bank_buf.slice_axis(0, i as i64, i as i64 + 1)?;
                    self.cache.insert(
                        key.clone(),
                        Arc::new(Weight {
                            values: view,
                            dense_bf16: None,
                            scales: None,
                            biases: None,
                            group: 0,
                            bits: 0,
                            mode: String::new(),
                            q8_symmetric_128: false,
                            qlinear: None,
                        }),
                    );
                    self.row_bank.insert(key, bank_id);
                    slots.insert(row_id, i as i32);
                }
                self.window_banks.insert(
                    bank_id,
                    WindowBank {
                        bytes: bank_bytes,
                        views: retain,
                        buffer: bank_buf,
                        slots,
                    },
                );
                self.cache_bytes += bank_bytes;
                self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            }

            // Re-touch every live row of this window in `unique_ids` order so
            // relative LRU recency between hits and misses matches sequential order.
            for &row_id in &unique_ids {
                cache_key.1 = row_id;
                if self.cache.contains_key(&cache_key) && !self.protected.contains(&cache_key) {
                    self.touch(cache_key.clone());
                }
            }

            fresh_opt = Some(fresh);
        }

        // 5. Bank-coalesced gather (ZERO 16k-input `concatenate_many`!).
        let hits_count = unique_ids.len() - miss_count;

        // Fast path A (cold prefill: 0 hits): `fresh` already holds all `U` unique rows in order.
        if hits_count == 0 {
            let fresh = fresh_opt.ok_or_else(|| err("Lookup missed all rows without batch"))?;
            return if identity {
                Ok(fresh)
            } else {
                fresh.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
            };
        }

        // Fast path B (all warm hits from 1 WindowBank, 0 misses, 0 standalone hits):
        if miss_count == 0 && standalone_hits.is_empty() && bank_order.len() == 1 {
            let bank_id = bank_order[0];
            let hit_list = &bank_hits[&bank_id];
            if hit_list.len() == 1 && order.len() == 1 {
                return Ok(hit_list[0].2.clone());
            }
            let mut slot_of_unique = vec![0i32; unique_ids.len()];
            for &(unique_slot, slot_in_bank, _) in hit_list {
                slot_of_unique[unique_slot] = slot_in_bank;
            }
            let bank_order_ids: Vec<i32> =
                order.iter().map(|&u| slot_of_unique[u as usize]).collect();
            let bank_buf = &bank_buffers[&bank_id];
            return bank_buf.take(
                &MxArray::from_int32(&bank_order_ids, &[bank_order_ids.len() as i64])?,
                0,
            );
        }

        // Fast path C (1 standalone hit, 0 misses, 0 banked hits, 1 output row):
        if miss_count == 0
            && bank_order.is_empty()
            && standalone_hits.len() == 1
            && order.len() == 1
        {
            return standalone_hits
                .pop()
                .map(|(_, view)| view)
                .ok_or_else(|| err("Lookup missing standalone hit"));
        }
        // General path: 1 `fresh` + 1 coalesced `take()` per multi-hit bank + standalone views.
        let mut parts: Vec<MxArray> = Vec::with_capacity(
            usize::from(fresh_opt.is_some()) + bank_order.len() + standalone_hits.len(),
        );
        let mut unique_pos = vec![0i32; unique_ids.len()];
        let mut offset = 0i32;

        if let Some(fresh) = fresh_opt {
            for (miss_idx, &(unique_slot, _)) in miss_ids.iter().enumerate() {
                unique_pos[unique_slot] = offset + miss_idx as i32;
            }
            offset += miss_count as i32;
            parts.push(fresh);
        }

        for bank_id in bank_order {
            let mut hit_list = bank_hits.remove(&bank_id).unwrap_or_default();
            if hit_list.len() == 1 {
                if let Some((unique_slot, _, view)) = hit_list.pop() {
                    unique_pos[unique_slot] = offset;
                    offset += 1;
                    parts.push(view);
                }
            } else if !hit_list.is_empty() {
                let bank_slots: Vec<i32> = hit_list.iter().map(|&(_, s, _)| s).collect();
                let bank_buf = &bank_buffers[&bank_id];
                let gathered = bank_buf.take(
                    &MxArray::from_int32(&bank_slots, &[bank_slots.len() as i64])?,
                    0,
                )?;
                for (j, &(unique_slot, _, _)) in hit_list.iter().enumerate() {
                    unique_pos[unique_slot] = offset + j as i32;
                }
                offset += hit_list.len() as i32;
                parts.push(gathered);
            }
        }

        for (unique_slot, view) in standalone_hits {
            unique_pos[unique_slot] = offset;
            offset += 1;
            parts.push(view);
        }

        let window = concatenate_bounded(parts)?;
        let final_order: Vec<i32> = order.iter().map(|&u| unique_pos[u as usize]).collect();
        if final_order.len() == offset as usize
            && final_order.iter().enumerate().all(|(i, &p)| p == i as i32)
        {
            Ok(window)
        } else {
            window.take(
                &MxArray::from_int32(&final_order, &[final_order.len() as i64])?,
                0,
            )
        }
    }

    /// CUDA batched row gather: deduplicates the full `ids` slice first,
    /// collects raw quantized bytes for every unique row (from the host raw-row
    /// cache via `&str` lookup, parallel `Fetcher::take_many`, or ascending
    /// pread), packs unique rows into bounded chunks of at most `max_rows`, and
    /// runs `import_bytes` + GPU `dequantize` only on unique rows.
    pub fn lookup_rows_cuda_batched(
        &mut self,
        name: &str,
        ids: &[usize],
        max_rows: usize,
    ) -> Result<MxArray> {
        let d = self.descriptor(name)?.clone();
        let row_bytes = d.row_bytes()? as usize;
        let max_rows = max_rows.max(1);

        let init_cap = ids.len().min(65536);
        let mut unique_map: HashMap<usize, i32> = HashMap::with_capacity(init_cap);
        let mut unique_ids: Vec<usize> = Vec::with_capacity(init_cap);
        let mut order: Vec<i32> = Vec::with_capacity(ids.len());
        let mut identity = true;
        for (pos, &id) in ids.iter().enumerate() {
            let slot = if let Some(&slot) = unique_map.get(&id) {
                identity = false;
                slot
            } else {
                let slot = i32::try_from(unique_ids.len())
                    .map_err(|_| err("CUDA batched lookup unique row count exceeds i32"))?;
                if slot as usize != pos {
                    identity = false;
                }
                unique_ids.push(id);
                unique_map.insert(id, slot);
                slot
            };
            order.push(slot);
        }

        let num_unique = unique_ids.len();
        let num_chunks = num_unique.div_ceil(max_rows);
        let mut flats: Vec<(usize, Vec<u8>)> = (0..num_chunks)
            .map(|c| {
                let start = c * max_rows;
                let chunk_rows = (num_unique - start).min(max_rows);
                (chunk_rows, vec![0u8; chunk_rows.saturating_mul(row_bytes)])
            })
            .collect();

        let mut missing: Vec<(usize, usize)> = Vec::new();
        for (slot, &row_id) in unique_ids.iter().enumerate() {
            LookupStats::count(&self.lookup.lookups);
            if let Some(entry) = raw_row_get_mut(&mut self.cuda_raw_rows, name, row_id)
                && entry.bytes.len() == row_bytes
            {
                entry.referenced = true;
                let c = slot / max_rows;
                let off = (slot % max_rows) * row_bytes;
                flats[c].1[off..off + row_bytes].copy_from_slice(&entry.bytes);
            } else {
                LookupStats::count(&self.lookup.misses);
                missing.push((slot, row_id));
            }
        }

        if !missing.is_empty() {
            let fetched = if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = missing
                    .iter()
                    .map(|&(_, row_id)| (name.to_string(), row_id))
                    .collect();
                Some(fetcher.take_many(&keys))
            } else {
                None
            };

            let mut need_read: Vec<(usize, usize)> = Vec::new();
            let raw_limit = self.cuda_raw_rows_budget();

            let mut ready_rows: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(missing.len());
            if let Some(fetched) = fetched {
                for (&(slot, row_id), item) in missing.iter().zip(fetched) {
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            ready_rows.push((slot, row_id, bytes));
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push((slot, row_id));
                        }
                    }
                }
            } else {
                need_read.extend_from_slice(&missing);
            }

            if !need_read.is_empty() {
                need_read.sort_unstable_by_key(|&(_, row_id)| row_id);
                #[cfg(not(any(test, feature = "test-hooks")))]
                let allow_workers = true;
                #[cfg(any(test, feature = "test-hooks"))]
                let allow_workers = self.row_readers;

                #[cfg(unix)]
                if let Some(mapped) = self.mapped_files.get(&d.path).cloned() {
                    let mut fallback = Vec::new();
                    if need_read.len() <= 256 || !allow_workers {
                        for (slot, row_id) in need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && let Some(src) = mapped.slice(offset, row_bytes)
                            {
                                ready_rows.push((slot, row_id, src.to_vec()));
                            } else {
                                fallback.push((slot, row_id));
                            }
                        }
                    } else {
                        let mut ranges: Vec<(usize, usize, u64)> =
                            Vec::with_capacity(need_read.len());
                        for (slot, row_id) in need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && mapped.slice(offset, row_bytes).is_some()
                            {
                                ranges.push((slot, row_id, offset));
                            } else {
                                fallback.push((slot, row_id));
                            }
                        }
                        if !ranges.is_empty() {
                            let mut scratch = vec![0u8; ranges.len().saturating_mul(row_bytes)];
                            let workers = 16usize.min(ranges.len().div_ceil(64)).max(1);
                            let chunk_rows = ranges.len().div_ceil(workers);
                            let mapped_ref = &mapped;
                            std::thread::scope(|scope| {
                                for (r_chunk, s_chunk) in ranges
                                    .chunks(chunk_rows)
                                    .zip(scratch.chunks_mut(chunk_rows * row_bytes))
                                {
                                    scope.spawn(move || {
                                        for (i, &(_, _, offset)) in r_chunk.iter().enumerate() {
                                            if let Some(src) = mapped_ref.slice(offset, row_bytes) {
                                                let off = i * row_bytes;
                                                s_chunk[off..off + row_bytes].copy_from_slice(src);
                                            }
                                        }
                                    });
                                }
                            });
                            for (i, &(slot, row_id, _)) in ranges.iter().enumerate() {
                                let src = i * row_bytes;
                                ready_rows.push((
                                    slot,
                                    row_id,
                                    scratch[src..src + row_bytes].to_vec(),
                                ));
                            }
                        }
                    }
                    need_read = fallback;
                }

                if allow_workers && need_read.len() >= 8 {
                    if self.rows.is_none() {
                        self.rows = Some(
                            Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending))
                                .map_err(err)?,
                        );
                    }
                    let file = self.file(&d.path)?;
                    let path = self.path_arc(&d.path);
                    let mut jobs = Vec::with_capacity(need_read.len());
                    let mut keys = Vec::with_capacity(need_read.len());
                    for &(_, row_id) in &need_read {
                        let (offset, len) = d.range(row_id, 1)?;
                        let key = (name.to_string(), row_id);
                        jobs.push(Job {
                            key: key.clone(),
                            file: Arc::clone(&file),
                            path: Some(Arc::clone(&path)),
                            offset,
                            len: len as usize,
                        });
                        keys.push(key);
                    }
                    if let Some(fetcher) = self.rows.as_ref() {
                        fetcher.request(jobs);
                        let got = fetcher.take_many(&keys);
                        let mut fallback = Vec::new();
                        for (&(slot, row_id), item) in need_read.iter().zip(got) {
                            match item {
                                Some((Ok(bytes), _)) if bytes.len() == row_bytes => {
                                    ready_rows.push((slot, row_id, bytes));
                                }
                                _ => fallback.push((slot, row_id)),
                            }
                        }
                        need_read = fallback;
                    }
                }
                if !need_read.is_empty() {
                    let file = self.file(&d.path)?;
                    for (slot, row_id) in need_read {
                        let bytes = d.read_rows(&file, row_id, 1)?;
                        ready_rows.push((slot, row_id, bytes));
                    }
                }
            }

            let total_read_bytes = (ready_rows.len() as u64).saturating_mul(row_bytes as u64);
            self.count_bytes_read(total_read_bytes);

            for (slot, row_id, bytes) in ready_rows {
                let c = slot / max_rows;
                let off = (slot % max_rows) * row_bytes;
                flats[c].1[off..off + row_bytes].copy_from_slice(&bytes);
                self.insert_cuda_raw_row(name, row_id, bytes, raw_limit);
            }
        }

        let dense = if flats.len() == 1 {
            let (chunk_rows, flat) = &flats[0];
            d.import_bytes_with_cache(flat, *chunk_rows, false)?
                .dense_pending()?
        } else {
            let mut parts = Vec::with_capacity(flats.len());
            for (chunk_rows, flat) in &flats {
                parts.push(
                    d.import_bytes_with_cache(flat, *chunk_rows, false)?
                        .dense_pending()?,
                );
            }
            MxArray::concatenate_many(parts.iter().collect(), Some(0))?
        };
        if identity {
            Ok(dense)
        } else {
            dense.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
        }
    }

    /// Effective host-RAM byte cap for `cuda_raw_rows`: uses the memory plan's
    /// dedicated `row_cache_bytes` share when planned (clamped by `cache_limit`
    /// if lower), or `cache_limit` directly when unplanned.
    pub fn cuda_raw_rows_budget(&self) -> u64 {
        let effective = match self.store_plan.map(|plan| plan.row_cache_bytes) {
            Some(row_bytes) if row_bytes > 0 && self.cache_limit > 0 => {
                row_bytes.min(self.cache_limit)
            }
            Some(row_bytes) if row_bytes > 0 => row_bytes,
            _ => self.cache_limit,
        };
        cuda_raw_rows_limit(effective)
    }

    /// Insert one raw quantized row into the host-RAM CUDA row cache, using
    /// O(1) CLOCK (second-chance) eviction whenever inserting `bytes` would
    /// exceed `raw_limit`.
    fn insert_cuda_raw_row(&mut self, name: &str, row_id: usize, bytes: Vec<u8>, raw_limit: u64) {
        let b = bytes.len() as u64;
        if b == 0 || b > raw_limit {
            return;
        }
        let mismatched_len =
            if let Some(existing) = raw_row_get_mut(&mut self.cuda_raw_rows, name, row_id) {
                if existing.bytes.len() == bytes.len() {
                    existing.referenced = true;
                    return;
                }
                Some(existing.bytes.len() as u64)
            } else {
                None
            };
        if let Some(old_len) = mismatched_len {
            let _ = self.cuda_raw_rows.remove(&(name.to_string(), row_id));
            self.cuda_raw_rows_bytes = self.cuda_raw_rows_bytes.saturating_sub(old_len);
        }
        while self.cuda_raw_rows_bytes.saturating_add(b) > raw_limit {
            let Some(evict) = self.cuda_raw_rows_order.pop_front() else {
                // Defensive resync if the clock ring ever emptied unexpectedly.
                self.cuda_raw_rows_bytes = self
                    .cuda_raw_rows
                    .values()
                    .map(|e| e.bytes.len() as u64)
                    .sum();
                break;
            };
            let give_second_chance = self.cuda_raw_rows.get_mut(&evict).map(|entry| {
                if entry.referenced {
                    entry.referenced = false;
                    true
                } else {
                    false
                }
            });
            match give_second_chance {
                Some(true) => {
                    self.cuda_raw_rows_order.push_back(evict);
                }
                Some(false) => {
                    if let Some(old) = self.cuda_raw_rows.remove(&evict) {
                        self.cuda_raw_rows_bytes = self
                            .cuda_raw_rows_bytes
                            .saturating_sub(old.bytes.len() as u64);
                    }
                }
                None => {}
            }
        }
        let key = (name.to_string(), row_id);
        self.cuda_raw_rows.insert(
            key.clone(),
            RawRowEntry {
                bytes,
                referenced: false,
            },
        );
        self.cuda_raw_rows_order.push_back(key);
        self.cuda_raw_rows_bytes = self.cuda_raw_rows_bytes.saturating_add(b);
    }

    /// Fast single-table row prefetch: checks `self.banks`, the hot decoded
    /// LRU, and the CUDA raw-row cache via zero-allocation `&str` lookups
    /// before allocating dedup/job structures or touching the 32-thread
    /// `Fetcher`, returning immediately on warm hits.
    pub fn prefetch_table_rows(&mut self, name: &str, rows: &[usize]) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if !self.row_readers {
            return Ok(());
        }
        if rows.is_empty() || self.skips_row_prefetch(name) {
            return Ok(());
        }
        let has_cuda_raw = !self.cuda_raw_rows.is_empty();
        let mut first_miss = None;
        for (idx, &row) in rows.iter().enumerate() {
            if cache_contains(&self.cache, name, row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, row))
            {
                continue;
            }
            first_miss = Some(idx);
            break;
        }
        let Some(first_miss) = first_miss else {
            return Ok(());
        };
        let d = self.descriptor(name)?.clone();
        let file = self.file(&d.path)?;
        let path = self.path_arc(&d.path);
        let rem = &rows[first_miss..];
        let mut seen = HashSet::with_capacity(rem.len().min(65536));
        let mut jobs = Vec::with_capacity(rem.len().min(65536));
        for &row in rem {
            if !seen.insert(row)
                || cache_contains(&self.cache, name, row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, row))
            {
                continue;
            }
            let (offset, len) = d.range(row, 1)?;
            jobs.push(Job {
                key: (name.to_owned(), row),
                file: Arc::clone(&file),
                path: Some(Arc::clone(&path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // One ascending sweep per table instead of a random walk of the
        // checkpoint: the rows of a window are read in file order.
        jobs.sort_by_key(|job| (Arc::as_ptr(&job.file) as usize, job.offset));
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Alias for [`Self::prefetch_table_rows`], kept for internal callers
    /// invoking single-table prefetch under its CUDA branch name.
    #[allow(dead_code)]
    pub(in super::super) fn prefetch_tensor_rows(
        &mut self,
        name: &str,
        rows: &[usize],
    ) -> Result<()> {
        self.prefetch_table_rows(name, rows)
    }

    /// Start reading rows `(tensor, row)` on the reader threads; rows the
    /// LRU or a bank already holds are skipped. `read_impl` takes the bytes
    /// when it imports the row.
    pub fn prefetch_rows(&mut self, keys: &[(String, usize)]) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if !self.row_readers {
            return Ok(());
        }
        if keys.is_empty() {
            return Ok(());
        }
        let has_cuda_raw = !self.cuda_raw_rows.is_empty();
        let mut first_miss = None;
        for (idx, (name, row)) in keys.iter().enumerate() {
            if self.skips_row_prefetch(name)
                || cache_contains(&self.cache, name, *row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, *row))
            {
                continue;
            }
            first_miss = Some(idx);
            break;
        }
        let Some(first_miss) = first_miss else {
            return Ok(());
        };
        let rem = &keys[first_miss..];
        let mut seen = HashSet::with_capacity(rem.len());
        let mut jobs = Vec::with_capacity(rem.len());
        let mut last_table: Option<(
            &str,
            super::Tensor,
            Arc<std::fs::File>,
            Arc<std::path::PathBuf>,
        )> = None;
        for (name, row) in rem {
            if !seen.insert((name.as_str(), *row))
                || self.skips_row_prefetch(name)
                || cache_contains(&self.cache, name, *row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, *row))
            {
                continue;
            }
            let reuse = last_table
                .as_ref()
                .is_some_and(|(cached_name, _, _, _)| *cached_name == name.as_str());
            if !reuse {
                let d = self.descriptor(name)?.clone();
                let file = self.file(&d.path)?;
                let path = self.path_arc(&d.path);
                last_table = Some((name.as_str(), d, file, path));
            }
            let Some((_, d, file, path)) = last_table.as_ref() else {
                continue;
            };
            let (offset, len) = d.range(*row, 1)?;
            jobs.push(Job {
                key: (name.clone(), *row),
                file: Arc::clone(file),
                path: Some(Arc::clone(path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // One ascending sweep per table instead of a random walk of the
        // checkpoint: the rows of a window are read in file order.
        jobs.sort_by_key(|job| (Arc::as_ptr(&job.file) as usize, job.offset));
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Finish the reads in flight, then stop the reader threads: the rows
    /// they fetched stay ready, a row requested later is read late.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pause_rows(&mut self) {
        if let Some(fetcher) = &mut self.rows {
            fetcher.wait_idle();
            fetcher.pause();
        }
    }
}
