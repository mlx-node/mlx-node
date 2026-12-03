//! Row-addressable embedding / PLE lookup for `Store`: Metal shared-buffer
//! `WindowBank` LRU, CUDA batched raw-row gather, and background row prefetch.

use super::super::row_fetch::{Fetcher, Job};
use super::{LookupStats, MAX_READ_BYTES, Store, Weight, array_bytes, err};
use crate::array::MxArray;
use napi::Result;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Reader threads for token/PLE rows: 17 random 90 B-2.7 KB reads per token.
/// Direct expert fills yield while these rows are pending.
const ROW_READERS: usize = 32;

/// One lookup window's Metal buffer, shared by the rows it imported. It is
/// released with its last row view, so it is charged whole until then.
pub(super) struct WindowBank {
    pub(super) bytes: u64,
    pub(super) views: usize,
}

/// One cached raw quantized row in the CUDA host-RAM row cache, with a CLOCK
/// (second-chance) reference bit set on every cache hit.
pub(super) struct RawRowEntry {
    pub(super) bytes: Vec<u8>,
    pub(super) referenced: bool,
}

/// Byte cap for the CUDA host-RAM raw-row cache (`token_embd` /
/// `per_layer_token_embd`). Uses 75% of the row-cache budget up to 768 MiB
/// (3x the original 256 MiB CLOCK cap while keeping host WDDM commit bounded),
/// defaults to 256 MiB when unbounded (`0`), and respects tiny budgets
/// (`< 16 MiB`) verbatim so unit tests can exercise tight eviction bounds.
pub(super) fn cuda_raw_rows_limit(cache_limit: u64) -> u64 {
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
fn raw_row_contains(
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
    /// Gather a bounded lookup window, sharing duplicate rows. Decoded rows
    /// use the existing Store-owned LRU and its byte accounting, so no second
    /// cache is reserved. The gather stays lazy: the layer that consumes it
    /// submits the imports and dequantizations with its own graph instead of
    /// draining the GPU at the token start.
    pub fn lookup_rows(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        let d = self.descriptor(name)?;
        let total_rows = d.rows()?;
        let width = d.width()?;
        if ids.is_empty() || ids.iter().any(|&id| id >= total_rows) {
            return Err(err("Lookup window exceeds tensor or staging bounds"));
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
        if ids.len() > 65536
            || (ids.len() as u64)
                .saturating_mul(width as u64)
                .saturating_mul(4)
                > MAX_READ_BYTES
        {
            return Err(err("Lookup window exceeds tensor or staging bounds"));
        }
        let mut unique = HashMap::new();
        let mut rows = Vec::new();
        let mut order = Vec::with_capacity(ids.len());
        let mut imported = Vec::new();
        let banked = self.banks.contains_key(name);
        for &id in ids {
            let slot = if let Some(&slot) = unique.get(&id) {
                slot
            } else {
                LookupStats::count(&self.lookup.lookups);
                let miss = !banked && !cache_contains(&self.cache, name, id, 1);
                if miss {
                    LookupStats::count(&self.lookup.misses);
                }
                let row = self.read_impl(name, id, 1, true)?.dense_pending()?;
                let slot = rows.len();
                rows.push(row);
                if miss {
                    imported.push((id, slot));
                }
                unique.insert(id, slot);
                slot
            };
            order.push(slot as i32);
        }
        if let [row] = rows.as_slice()
            && order.len() == 1
        {
            return Ok(row.clone());
        }
        // The rows this window imported and still holds share one Metal
        // buffer: each buffer is a Metal resource and MLX aborts at ~499k of
        // them, which one buffer per row reached on the third fresh
        // 10k-token prompt. Rows the LRU already held keep their buffer, so
        // no buffer carries a slot nothing points to, and a window's buffer
        // is charged whole until its last row view is evicted. The window
        // then takes that buffer as ONE concatenation input beside the held
        // rows: one input per imported row again would add a copy dispatch
        // per import to every layer of every decode token (measured 11 us
        // per 2-hit/6-miss lookup, 0.5 ms per token over 48 layers).
        imported.retain(|&(id, _)| cache_contains(&self.cache, name, id, 1));
        if imported.len() > 1 {
            let fresh = MxArray::concatenate_many(
                imported.iter().map(|&(_, slot)| &rows[slot]).collect(),
                Some(0),
            )?;
            let bytes = array_bytes(&fresh)?;
            let id = self.next_window_bank;
            self.next_window_bank += 1;
            let mut rehomed = 0;
            let mut position = vec![0i32; rows.len()];
            let mut is_imported = vec![false; rows.len()];
            for (i, &(row, slot)) in imported.iter().enumerate() {
                let key = (name.to_string(), row, 1);
                let view = fresh.slice_axis(0, i as i64, i as i64 + 1)?;
                let entry = self
                    .cache
                    .get_mut(&key)
                    .ok_or_else(|| err("Qwen4 decoded row left the LRU inside its window"))?;
                rehomed += entry.bytes()?;
                *entry = Arc::new(Weight {
                    values: view,
                    dense_bf16: None,
                    scales: None,
                    biases: None,
                    group: 0,
                    bits: 0,
                    mode: String::new(),
                    q8_symmetric_128: false,
                    qlinear: None,
                });
                self.row_bank.insert(key, id);
                position[slot] = i as i32;
                is_imported[slot] = true;
            }
            self.window_banks.insert(
                id,
                WindowBank {
                    bytes,
                    views: imported.len(),
                },
            );
            self.cache_bytes = self.cache_bytes - rehomed + bytes;
            self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            let mut parts = vec![&fresh];
            for (slot, row) in rows.iter().enumerate() {
                if !is_imported[slot] {
                    position[slot] = (imported.len() + parts.len() - 1) as i32;
                    parts.push(row);
                }
            }
            let order: Vec<i32> = order.iter().map(|&slot| position[slot as usize]).collect();
            let window = if parts.len() == 1 {
                fresh
            } else {
                MxArray::concatenate_many(parts, Some(0))?
            };
            return window.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0);
        }
        let window = MxArray::concatenate_many(rows.iter().collect(), Some(0))?;
        window.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
    }

    /// CUDA batched row gather: deduplicates the full `ids` slice first,
    /// collects raw quantized bytes for every unique row (from the host raw-row
    /// cache via `&str` lookup, parallel `Fetcher::take_many`, or ascending
    /// pread), packs unique rows into bounded chunks of at most `max_rows`, and
    /// runs `import_bytes` + GPU `dequantize` only on unique rows.
    fn lookup_rows_cuda_batched(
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
                #[cfg(not(test))]
                let allow_workers = true;
                #[cfg(test)]
                let allow_workers = self.row_readers;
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
    fn cuda_raw_rows_budget(&self) -> u64 {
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

    /// Prefetch rows of a single tensor `name` without allocating owned
    /// `String`s per input row: skips banked, cached, or duplicate rows using
    /// `&str` lookups and only allocates keys for genuinely missing rows.
    pub(in super::super) fn prefetch_tensor_rows(
        &mut self,
        name: &str,
        rows: &[usize],
    ) -> Result<()> {
        #[cfg(test)]
        if !self.row_readers {
            return Ok(());
        }
        if rows.is_empty() || self.banks.contains_key(name) {
            return Ok(());
        }
        let d = self.descriptor(name)?.clone();
        let file = self.file(&d.path)?;
        let path = self.path_arc(&d.path);
        let mut seen: HashSet<usize> = HashSet::with_capacity(rows.len().min(65536));
        let mut jobs = Vec::new();
        for &row in rows {
            if !seen.insert(row)
                || cache_contains(&self.cache, name, row, 1)
                || raw_row_contains(&self.cuda_raw_rows, name, row)
            {
                continue;
            }
            let (offset, len) = d.range(row, 1)?;
            jobs.push(Job {
                key: (name.to_string(), row),
                file: Arc::clone(&file),
                path: Some(Arc::clone(&path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        jobs.sort_by_key(|job| job.offset);
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Start reading rows `(tensor, row)` on the reader threads; rows the
    /// LRU or a bank already holds are skipped. `read_impl` takes the bytes
    /// when it imports the row.
    pub fn prefetch_rows(&mut self, keys: &[(String, usize)]) -> Result<()> {
        #[cfg(test)]
        if !self.row_readers {
            return Ok(());
        }
        let mut seen = HashSet::new();
        let mut jobs = Vec::new();
        for (name, row) in keys {
            if !seen.insert((name.as_str(), *row))
                || self.banks.contains_key(name)
                || cache_contains(&self.cache, name, *row, 1)
                || raw_row_contains(&self.cuda_raw_rows, name, *row)
            {
                continue;
            }
            let d = self.descriptor(name)?.clone();
            let (offset, len) = d.range(*row, 1)?;
            let file = self.file(&d.path)?;
            let path = self.path_arc(&d.path);
            jobs.push(Job {
                key: (name.clone(), *row),
                file,
                path: Some(path),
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
    #[cfg(test)]
    pub(in crate::models) fn pause_rows(&mut self) {
        if let Some(fetcher) = &mut self.rows {
            fetcher.wait_idle();
            fetcher.pause();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::DType;
    use crate::engine::memory_plan::StorePlan;
    use std::path::PathBuf;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("qwen4-lookup-{label}-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_q5_1_rows_gguf(dir: &std::path::Path, rows: usize) -> PathBuf {
        let path = dir.join("rows.gguf");
        let name = "token_embd.weight";
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let arch = "general.architecture";
        b.extend((arch.len() as u64).to_le_bytes());
        b.extend(arch.bytes());
        b.extend(8u32.to_le_bytes());
        let val = "qwen4exp";
        b.extend((val.len() as u64).to_le_bytes());
        b.extend(val.bytes());
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.bytes());
        b.extend(2u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend((rows as u64).to_le_bytes());
        b.extend(7u32.to_le_bytes()); // Q5_1: 24 bytes/row for width 32
        b.extend(0u64.to_le_bytes());
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        for row in 0..rows {
            b.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
            b.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
            b.extend(((row as u32).wrapping_mul(7919)).to_le_bytes());
            b.extend([(row & 0xff) as u8; 16]);
        }
        std::fs::write(&path, &b).unwrap();
        path
    }

    #[test]
    fn cuda_raw_rows_limit_scales_budget_cleanly() {
        const MIB: u64 = 1 << 20;
        // Unbounded (0) defaults to 256 MiB.
        assert_eq!(cuda_raw_rows_limit(0), 256 * MIB);
        // Tiny budgets (< 16 MiB) are respected verbatim so tight tests evict cleanly.
        assert_eq!(cuda_raw_rows_limit(96), 96);
        assert_eq!(cuda_raw_rows_limit(1 * MIB), 1 * MIB);
        assert_eq!(cuda_raw_rows_limit(4 * MIB), 4 * MIB);
        assert_eq!(cuda_raw_rows_limit(16 * MIB), 16 * MIB);
        // Just above 16 MiB keeps the 16 MiB floor until 75% exceeds it.
        assert_eq!(cuda_raw_rows_limit(20 * MIB), 16 * MIB);
        assert_eq!(cuda_raw_rows_limit(24 * MIB), 18 * MIB);
        assert_eq!(cuda_raw_rows_limit(512 * MIB), 384 * MIB);
        assert_eq!(cuda_raw_rows_limit(1024 * MIB), 768 * MIB);
        // Spark row_cache_bytes = 1,664 MiB and higher budgets cap at 768 MiB without overflowing.
        assert_eq!(cuda_raw_rows_limit(1664 * MIB), 768 * MIB);
        assert_eq!(cuda_raw_rows_limit(2048 * MIB), 768 * MIB);
        assert_eq!(cuda_raw_rows_limit(8192 * MIB), 768 * MIB);
        assert_eq!(cuda_raw_rows_limit(u64::MAX), 768 * MIB);
    }

    #[test]
    fn cuda_raw_rows_budget_respects_store_plan_and_cache_limit() {
        const MIB: u64 = 1 << 20;
        let dir = TempDir::new("budget");
        let path = write_q5_1_rows_gguf(&dir.0, 8);
        let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();

        // Planned store on Spark: cache_limit = fixed + experts + row_cache (~82.5 GiB),
        // row_cache_bytes = 1,664 MiB -> raw cache caps at 768 MiB.
        store.set_store_plan(
            StorePlan {
                whole: true,
                expert_cap_bytes: 76 << 30,
                row_cache_bytes: 1664 * MIB,
            },
            5 << 30,
        );
        assert_eq!(store.cuda_raw_rows_budget(), 768 * MIB);

        // Tighter planned row_cache_bytes (e.g. 384 MiB) never overshoots its share.
        store.set_store_plan(
            StorePlan {
                whole: false,
                expert_cap_bytes: 20 << 30,
                row_cache_bytes: 384 * MIB,
            },
            5 << 30,
        );
        assert_eq!(store.cuda_raw_rows_budget(), 288 * MIB);

        // Explicit small cache_limit overrides a larger store_plan.
        store.set_cache_limit(192);
        assert_eq!(store.cuda_raw_rows_budget(), 192);

        // Unplanned store uses cache_limit directly.
        store.store_plan = None;
        store.set_cache_limit(1664 * MIB);
        assert_eq!(store.cuda_raw_rows_budget(), 768 * MIB);
        store.set_cache_limit(0);
        assert_eq!(store.cuda_raw_rows_budget(), 256 * MIB);
    }

    #[test]
    fn cuda_raw_rows_clock_eviction_keeps_hot_rows_and_tracks_bytes() {
        let dir = TempDir::new("clock");
        let path = write_q5_1_rows_gguf(&dir.0, 12);
        let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();
        let name = "token_embd.weight";
        let d = store.descriptor(name).unwrap().clone();
        let row_bytes = d.row_bytes().unwrap() as usize;
        assert_eq!(row_bytes, 24);

        // Capacity = exactly 4 rows (96 bytes).
        let cap_bytes = (4 * row_bytes) as u64;
        store.set_cache_limit(cap_bytes);
        assert_eq!(store.cuda_raw_rows_budget(), cap_bytes);

        let check_values = |actual: &MxArray, ids: &[usize]| {
            let expected: Vec<MxArray> = ids
                .iter()
                .map(|&id| d.import_rows(id, 1).unwrap().dense().unwrap())
                .collect();
            let expected = MxArray::concatenate_many(expected.iter().collect(), Some(0))
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let got = actual
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            assert_eq!(got, expected, "decoded mismatch for ids {ids:?}");
        };

        let check_accounting = |store: &Store| {
            let sum: u64 = store
                .cuda_raw_rows
                .values()
                .map(|e| e.bytes.len() as u64)
                .sum();
            assert_eq!(store.cuda_raw_rows_bytes, sum);
            assert!(store.cuda_raw_rows_bytes <= cap_bytes);
            assert_eq!(store.cuda_raw_rows_order.len(), store.cuda_raw_rows.len());
        };

        // 1. Fill cache to capacity with [0, 1, 2, 3].
        let batch0 = store
            .lookup_rows_cuda_batched(name, &[0, 1, 2, 3], 65535)
            .unwrap();
        check_values(&batch0, &[0, 1, 2, 3]);
        check_accounting(&store);
        assert_eq!(store.cuda_raw_rows.len(), 4);
        assert_eq!(store.cuda_raw_rows_bytes, cap_bytes);
        assert_eq!(store.lookup.misses(), 4);

        // 2. Hit row 0 -> marks row 0 referenced without incrementing misses.
        let hit0 = store
            .lookup_rows_cuda_batched(name, &[0, 0], 65535)
            .unwrap();
        check_values(&hit0, &[0, 0]);
        assert_eq!(store.lookup.misses(), 4);
        assert!(store.cuda_raw_rows[&(name.to_string(), 0)].referenced);

        // 3. Insert 2 cold rows [4, 5]: CLOCK gives row 0 a second chance and
        //    evicts unreferenced cold rows 1 and 2 instead.
        let batch1 = store
            .lookup_rows_cuda_batched(name, &[4, 5], 65535)
            .unwrap();
        check_values(&batch1, &[4, 5]);
        check_accounting(&store);
        assert!(
            raw_row_contains(&store.cuda_raw_rows, name, 0),
            "hot row 0 must survive CLOCK eviction"
        );
        assert!(
            !store.cuda_raw_rows[&(name.to_string(), 0)].referenced,
            "second chance clears the reference bit"
        );
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 1));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 2));
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 3));
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 4));
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 5));
        assert_eq!(store.lookup.misses(), 6);

        // 4. Touch row 0 again, then overflow with 3 cold rows [6, 7, 8]:
        //    unreferenced rows 3, 4, 5 are evicted while hot row 0 still survives.
        let hit0_again = store.lookup_rows_cuda_batched(name, &[0], 65535).unwrap();
        check_values(&hit0_again, &[0]);
        assert_eq!(store.lookup.misses(), 6);
        let batch2 = store
            .lookup_rows_cuda_batched(name, &[6, 7, 8], 65535)
            .unwrap();
        check_values(&batch2, &[6, 7, 8]);
        check_accounting(&store);
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 0));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 3));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 4));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 5));
        assert_eq!(store.cuda_raw_rows.len(), 4);

        // 5. Stop touching row 0 and flood with 4 fresh rows [9, 10, 11, 1]:
        //    row 0 is now cold and gets evicted cleanly (no permanent pinning).
        let batch3 = store
            .lookup_rows_cuda_batched(name, &[9, 10, 11, 1], 65535)
            .unwrap();
        check_values(&batch3, &[9, 10, 11, 1]);
        check_accounting(&store);
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 0));
        assert_eq!(store.cuda_raw_rows.len(), 4);
        assert_eq!(store.cuda_raw_rows_bytes, cap_bytes);
    }
}
