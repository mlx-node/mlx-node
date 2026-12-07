//! Engram table rows read by `pread` from the GGUF table's own shard (its
//! own `F_NOCACHE` + `F_RDAHEAD 0` descriptor; never mapped, never a Metal
//! buffer). Misses are coalesced into 16 KiB-aligned spans bridging gaps up to
//! 32 KiB (`MAX_COALESCE_GAP`, capped at 256 KiB), served by a persistent
//! worker pool with one reusable `AlignedBuf` per worker, a bounded raw-MXFP8
//! LRU cache (`evict_cache_to`), and `fstat` in-place overwrite protection.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use napi::{Error, Result};

use super::engram::{EngramRows, row_bytes};
use super::stats::{ENGRAM_BYTES, ENGRAM_NS};
use crate::models::engram_hash::EngramConfig;
use crate::moe_stream::io::{AlignedBuf, Extent, ShardSet};
use crate::moe_stream::row_io::{RowLruCache, coalesce_spans};
use crate::utils::gguf::{GgufTensorInfo, GgufTensorType, decode_mxfp8_rows};

pub const DEFAULT_ENGRAM_THREADS: usize = 8;
pub const ENGRAM_CACHE_ENV: &str = "MLX_DSV41_ENGRAM_CACHE_MB";
pub const DEFAULT_ENGRAM_CACHE_MB: usize = 128;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("deepseek_v41 engram rows: {msg}"))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn parse_cache_mb(raw: Option<&str>) -> Result<usize> {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(DEFAULT_ENGRAM_CACHE_MB);
    };
    v.parse::<usize>().map_err(|_| {
        bad(format!(
            "{ENGRAM_CACHE_ENV}={v:?}: expected a non-negative integer (MiB)"
        ))
    })
}

struct RawBuf<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

// SAFETY: `RawBuf<T>` exclusively owns its heap allocation (equivalent to `Vec<T>`).
unsafe impl<T: Send> Send for RawBuf<T> {}

impl<T> RawBuf<T> {
    fn from_vec(v: Vec<T>) -> Self {
        let mut md = std::mem::ManuallyDrop::new(v);
        Self {
            ptr: md.as_mut_ptr(),
            len: md.len(),
            cap: md.capacity(),
        }
    }

    fn view(&self) -> RawSlice<T> {
        RawSlice {
            ptr: self.ptr,
            len: self.len,
        }
    }

    /// SAFETY: caller must guarantee no concurrent writers remain.
    unsafe fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// SAFETY: caller must guarantee all concurrent writes have happened-before
    /// this call and no further accesses through any [`RawSlice`] occur.
    unsafe fn take_vec(&mut self) -> Vec<T> {
        let (ptr, len, cap) = (self.ptr, self.len, self.cap);
        self.ptr = std::ptr::NonNull::dangling().as_ptr();
        self.len = 0;
        self.cap = 0;
        if cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(ptr, len, cap) }
        }
    }
}

impl<T> Drop for RawBuf<T> {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RawSlice<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: workers write strictly disjoint target index ranges while `tasks_remaining > 0`,
// and the owning `RawBuf<T>` stays alive inside `Arc<RowBatch>` until after `completed` is set.
unsafe impl<T: Send> Send for RawSlice<T> {}
unsafe impl<T: Send> Sync for RawSlice<T> {}

impl<T: Copy> RawSlice<T> {
    /// SAFETY: caller must guarantee `offset + src.len() <= self.len`, the
    /// backing `RawBuf<T>` is still alive, and no other thread touches this range.
    unsafe fn write_at(&self, offset: usize, src: &[T]) {
        assert!(offset + src.len() <= self.len);
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
            }
        }
    }
}

struct SpanDesc {
    start: u64,
    end: u64,
    targets_lo: usize,
    targets_hi: usize,
}

#[derive(Default)]
struct QueueState {
    batches: VecDeque<Arc<RowBatch>>,
    shutdown: bool,
}

struct TableShared {
    shard: ShardSet,
    base: u64,
    file_len: u64,
    head_dim: usize,
    row_bytes: usize,
    cache_enabled: bool,
    cache: Mutex<RowLruCache>,
    queue: Mutex<QueueState>,
    ready: Condvar,
    bytes: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
}

struct BatchState {
    output: RawBuf<f32>,
    miss_raw: RawBuf<u8>,
    err: Option<Error>,
}

struct RowBatch {
    cancelled: AtomicBool,
    completed: AtomicBool,
    tasks_remaining: AtomicUsize,
    next_span: AtomicUsize,
    spans: Vec<SpanDesc>,
    /// Flat `(miss_idx, uniq_idx, row_id)` targets sliced by each [`SpanDesc`].
    targets: Vec<(usize, usize, u32)>,
    output_view: RawSlice<f32>,
    miss_raw_view: RawSlice<u8>,
    state: Mutex<BatchState>,
    done: Condvar,
    shared: Arc<TableShared>,
    ids: Vec<u32>,
    uniq: Vec<u32>,
    miss_ids: Vec<u32>,
    ids_are_uniq_order: bool,
}

impl RowBatch {
    fn claim_span(&self) -> Option<usize> {
        let n = self.spans.len();
        if self.next_span.load(Ordering::Relaxed) < n {
            let idx = self.next_span.fetch_add(1, Ordering::Relaxed);
            if idx < n {
                return Some(idx);
            }
        }
        None
    }

    fn has_unclaimed(&self) -> bool {
        self.next_span.load(Ordering::Relaxed) < self.spans.len()
    }
}

/// Handle for an in-flight asynchronous DeepSeek V4.1 Engram row fetch.
pub struct PrefetchHandle {
    batch: Arc<RowBatch>,
    waited: bool,
}

impl PrefetchHandle {
    pub fn is_ready(&self) -> bool {
        self.batch.completed.load(Ordering::Acquire)
    }

    pub fn wait(mut self) -> Result<Vec<f32>> {
        self.waited = true;
        let t0 = Instant::now();
        let mut st = lock(&self.batch.state);
        while !self.batch.completed.load(Ordering::Acquire) {
            st = self
                .batch
                .done
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if let Some(err) = st.err.take() {
            ENGRAM_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Err(err);
        }
        // SAFETY: `completed` was observed with `Acquire`, so all worker writes finished.
        let uniq_dec = unsafe { st.output.take_vec() };
        drop(st);

        let hd = self.batch.shared.head_dim;
        let out = if self.batch.ids_are_uniq_order {
            uniq_dec
        } else {
            let mut out = vec![0f32; self.batch.ids.len() * hd];
            for (&id, o) in self.batch.ids.iter().zip(out.chunks_mut(hd)) {
                let k = self
                    .batch
                    .uniq
                    .binary_search(&id)
                    .map_err(|_| bad("lost row"))?;
                o.copy_from_slice(&uniq_dec[k * hd..(k + 1) * hd]);
            }
            out
        };
        ENGRAM_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(out)
    }
}

impl Drop for PrefetchHandle {
    fn drop(&mut self) {
        if !self.waited {
            self.batch.cancelled.store(true, Ordering::Release);
        }
    }
}

fn next_span_job(shared: &TableShared) -> Option<(Arc<RowBatch>, usize)> {
    let mut q = lock(&shared.queue);
    loop {
        while let Some(front) = q.batches.front() {
            if let Some(idx) = front.claim_span() {
                let batch = Arc::clone(front);
                if !front.has_unclaimed() {
                    q.batches.pop_front();
                }
                return Some((batch, idx));
            }
            q.batches.pop_front();
        }
        if q.shutdown {
            return None;
        }
        q = shared.ready.wait(q).unwrap_or_else(PoisonError::into_inner);
    }
}

fn run_span(
    shared: &TableShared,
    batch: &RowBatch,
    span: &SpanDesc,
    targets: &[(usize, usize, u32)],
    buf: &mut AlignedBuf,
    raw_scratch: &mut Vec<u8>,
    dec_scratch: &mut Vec<f32>,
) -> Result<()> {
    let hd = shared.head_dim;
    let rb = shared.row_bytes;
    let n = targets.len();
    let span_len = span.end - span.start;
    let e = Extent {
        shard: 0,
        offset: span.start,
        len: span_len,
    };
    let page_bytes = shared.shard.read_aligned(e, buf)?;
    shared.bytes.fetch_add(span_len, Ordering::Relaxed);
    ENGRAM_BYTES.fetch_add(span_len, Ordering::Relaxed);
    if batch.cancelled.load(Ordering::Relaxed) {
        return Ok(());
    }
    dec_scratch.resize(n * hd, 0.0);
    raw_scratch.clear();
    if shared.cache_enabled {
        raw_scratch.reserve(n * rb);
    }
    for (i, &(_miss_idx, _uniq_idx, row_id)) in targets.iter().enumerate() {
        let off = shared.base + u64::from(row_id) * rb as u64;
        let rel = (off - span.start) as usize;
        let raw = &page_bytes[rel..rel + rb];
        decode_mxfp8_rows(raw, &mut dec_scratch[i * hd..(i + 1) * hd])?;
        if shared.cache_enabled {
            raw_scratch.extend_from_slice(raw);
        }
    }
    if batch.cancelled.load(Ordering::Relaxed) {
        return Ok(());
    }
    for (i, &(miss_idx, uniq_idx, _row_id)) in targets.iter().enumerate() {
        // SAFETY: Every target has distinct `uniq_idx` and `miss_idx`, and
        // `tasks_remaining > 0` guarantees the buffers remain alive.
        unsafe {
            batch
                .output_view
                .write_at(uniq_idx * hd, &dec_scratch[i * hd..(i + 1) * hd]);
            if shared.cache_enabled {
                batch
                    .miss_raw_view
                    .write_at(miss_idx * rb, &raw_scratch[i * rb..(i + 1) * rb]);
            }
        }
    }
    Ok(())
}

fn process_span(
    shared: &TableShared,
    batch: &RowBatch,
    span_idx: usize,
    buf: &mut AlignedBuf,
    raw_scratch: &mut Vec<u8>,
    dec_scratch: &mut Vec<f32>,
) {
    let rb = shared.row_bytes;
    if !batch.cancelled.load(Ordering::Relaxed) {
        let span = &batch.spans[span_idx];
        let targets = &batch.targets[span.targets_lo..span.targets_hi];
        let res = catch_unwind(AssertUnwindSafe(|| {
            run_span(shared, batch, span, targets, buf, raw_scratch, dec_scratch)
        }))
        .unwrap_or_else(|_| Err(bad("reader panicked")));
        if let Err(e) = res {
            let mut st = lock(&batch.state);
            st.err.get_or_insert(e);
            drop(st);
            batch.cancelled.store(true, Ordering::Release);
        }
    }
    if batch.tasks_remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        let mut st = lock(&batch.state);
        if shared.cache_enabled
            && !batch.miss_ids.is_empty()
            && st.err.is_none()
            && !batch.cancelled.load(Ordering::Acquire)
        {
            // SAFETY: all worker writes to `miss_raw_view` completed before `tasks_remaining` hit 0.
            let miss_raw = unsafe { st.miss_raw.as_slice() };
            let mut cache = lock(&shared.cache);
            for (i, &row_id) in batch.miss_ids.iter().enumerate() {
                cache.insert(row_id, &miss_raw[i * rb..(i + 1) * rb]);
            }
        }
        // SAFETY: no worker accesses `miss_raw_view` after `tasks_remaining` reaches 0.
        let _ = unsafe { st.miss_raw.take_vec() };
        batch.completed.store(true, Ordering::Release);
        drop(st);
        batch.done.notify_all();
    }
}

fn worker(shared: &TableShared) {
    let mut buf = AlignedBuf::new();
    let mut raw_scratch: Vec<u8> = Vec::new();
    let mut dec_scratch: Vec<f32> = Vec::new();
    while let Some((batch, first_span)) = next_span_job(shared) {
        let mut span_idx = first_span;
        loop {
            process_span(
                shared,
                &batch,
                span_idx,
                &mut buf,
                &mut raw_scratch,
                &mut dec_scratch,
            );
            match batch.claim_span() {
                Some(next) => span_idx = next,
                None => break,
            }
        }
    }
}

pub struct PreadTable {
    shared: Arc<TableShared>,
    n_rows: u64,
    cols: usize,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
    workers: Vec<JoinHandle<()>>,
}

impl PreadTable {
    /// `info` is `per_layer_token_embd.weight` (MXFP8 `[rows, head_dim]`) in
    /// the shard at `path`, whose data section starts at `data_offset`.
    pub fn open(
        path: &Path,
        data_offset: u64,
        info: &GgufTensorInfo,
        cfg: &EngramConfig,
    ) -> Result<Self> {
        let cache_mb = parse_cache_mb(std::env::var(ENGRAM_CACHE_ENV).ok().as_deref())?;
        let budget_bytes = cache_mb
            .checked_mul(1 << 20)
            .ok_or_else(|| bad(format!("{ENGRAM_CACHE_ENV}={cache_mb}: overflows usize")))?;
        Self::open_with_options(
            path,
            data_offset,
            info,
            cfg,
            DEFAULT_ENGRAM_THREADS,
            budget_bytes,
        )
    }

    pub fn open_with_options(
        path: &Path,
        data_offset: u64,
        info: &GgufTensorInfo,
        cfg: &EngramConfig,
        threads: usize,
        cache_budget_bytes: usize,
    ) -> Result<Self> {
        if threads == 0 {
            return Err(bad("0 engram worker threads"));
        }
        let shape = info.mlx_shape();
        let rb = row_bytes(cfg.head_dim);
        if info.tensor_type != GgufTensorType::MXFP8
            || shape.len() != 2
            || shape[1] as usize != cfg.head_dim
            || info.data_size()? != shape[0] as u64 * rb as u64
        {
            return Err(bad(format!(
                "{}: {} {shape:?} is not an MXFP8 table of width {}",
                info.name,
                info.tensor_type.name(),
                cfg.head_dim
            )));
        }
        let cols = cfg.n_cols();
        let want = cols * cfg.layers.len();
        if cfg.head_offsets.len() < want || cfg.head_vocab_sizes.len() < want {
            return Err(bad("head offsets / sizes shorter than the columns"));
        }
        let shard = ShardSet::open(&[path])?;
        let file_len = shard
            .file(0)
            .ok_or_else(|| bad("missing shard 0"))?
            .metadata()
            .map_err(|e| bad(format!("stat '{}': {e}", path.display())))?
            .len();
        let cache = RowLruCache::from_budget_bytes(cache_budget_bytes, rb);
        let shared = Arc::new(TableShared {
            shard,
            base: data_offset + info.offset,
            file_len,
            head_dim: cfg.head_dim,
            row_bytes: rb,
            cache_enabled: cache.capacity() > 0,
            cache: Mutex::new(cache),
            queue: Mutex::new(QueueState::default()),
            ready: Condvar::new(),
            bytes: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        });
        let mut table = Self {
            shared,
            n_rows: shape[0] as u64,
            cols,
            offsets: cfg.head_offsets.clone(),
            sizes: cfg.head_vocab_sizes.clone(),
            workers: Vec::with_capacity(threads),
        };
        for i in 0..threads {
            let shared = Arc::clone(&table.shared);
            let handle = std::thread::Builder::new()
                .name(format!("dsv41-engram-{i}"))
                .spawn(move || worker(&shared))
                .map_err(|e| bad(format!("spawn engram worker {i}: {e}")))?;
            table.workers.push(handle);
        }
        Ok(table)
    }

    /// Evict cached rows under memory pressure down to `target_bytes`
    /// (`0` releases all backing slab/index allocations).
    pub fn evict_cache_to(&self, target_bytes: usize) -> usize {
        lock(&self.shared.cache).evict_to(target_bytes)
    }

    pub fn read_bytes(&self) -> u64 {
        self.shared.bytes.load(Ordering::Relaxed)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (
            self.shared.hits.load(Ordering::Relaxed),
            self.shared.misses.load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    pub(crate) fn cache_len(&self) -> usize {
        lock(&self.shared.cache).len()
    }

    fn check_ids(&self, layer: usize, ids: &[u32]) -> Result<()> {
        if !ids.len().is_multiple_of(self.cols) {
            return Err(bad(format!("{} ids for {} columns", ids.len(), self.cols)));
        }
        for (i, &id) in ids.iter().enumerate() {
            let g = layer * self.cols + i % self.cols;
            let (lo, n) = match (self.offsets.get(g), self.sizes.get(g)) {
                (Some(&lo), Some(&n)) => (lo, n),
                _ => return Err(bad(format!("engram layer {layer} has no column {g}"))),
            };
            let id = u64::from(id);
            if id < lo || id >= lo + n || id >= self.n_rows {
                return Err(bad(format!(
                    "row {id} outside column {g}'s [{lo}, {}) (table {} rows)",
                    lo + n,
                    self.n_rows
                )));
            }
        }
        Ok(())
    }

    /// Submit an asynchronous coalesced row fetch on the persistent worker pool.
    pub fn prefetch_rows(&self, layer: usize, ids: &[u32]) -> Result<PrefetchHandle> {
        self.check_ids(layer, ids)?;
        let t0 = Instant::now();
        let hd = self.shared.head_dim;
        let rb = self.shared.row_bytes;
        if ids.is_empty() {
            let output = RawBuf::from_vec(Vec::new());
            let miss_raw = RawBuf::from_vec(Vec::new());
            let output_view = output.view();
            let miss_raw_view = miss_raw.view();
            let batch = Arc::new(RowBatch {
                cancelled: AtomicBool::new(false),
                completed: AtomicBool::new(true),
                tasks_remaining: AtomicUsize::new(0),
                next_span: AtomicUsize::new(0),
                spans: Vec::new(),
                targets: Vec::new(),
                output_view,
                miss_raw_view,
                state: Mutex::new(BatchState {
                    output,
                    miss_raw,
                    err: None,
                }),
                done: Condvar::new(),
                shared: Arc::clone(&self.shared),
                ids: Vec::new(),
                uniq: Vec::new(),
                miss_ids: Vec::new(),
                ids_are_uniq_order: true,
            });
            return Ok(PrefetchHandle {
                batch,
                waited: false,
            });
        }

        let ids_are_uniq_order = ids.windows(2).all(|w| w[0] < w[1]);
        let uniq = if ids_are_uniq_order {
            ids.to_vec()
        } else {
            let mut u = ids.to_vec();
            u.sort_unstable();
            u.dedup();
            u
        };

        let mut uniq_dec = vec![0f32; uniq.len() * hd];
        let mut misses: Vec<(usize, u32)> = Vec::new();
        let mut hit_raw: Vec<u8> = Vec::new();
        let mut hit_targets: Vec<(usize, usize)> = Vec::new();
        let mut hit_count = 0u64;
        let mut miss_count = 0u64;

        if self.shared.cache_enabled {
            let mut cache = lock(&self.shared.cache);
            if !cache.is_empty() {
                let est = uniq.len().min(cache.len());
                hit_raw.reserve(est * rb);
                hit_targets.reserve(est);
            }
            for (u_idx, &id) in uniq.iter().enumerate() {
                if let Some(raw) = cache.get(id) {
                    let hit_idx = hit_targets.len();
                    hit_raw.extend_from_slice(raw);
                    hit_targets.push((hit_idx, u_idx));
                    hit_count += 1;
                } else {
                    misses.push((u_idx, id));
                    miss_count += 1;
                }
            }
        } else {
            misses.extend(uniq.iter().copied().enumerate());
            miss_count = uniq.len() as u64;
        }
        if hit_count > 0 {
            self.shared.hits.fetch_add(hit_count, Ordering::Relaxed);
        }
        if miss_count > 0 {
            self.shared.misses.fetch_add(miss_count, Ordering::Relaxed);
        }

        for &(hit_idx, u_idx) in &hit_targets {
            let raw = &hit_raw[hit_idx * rb..(hit_idx + 1) * rb];
            decode_mxfp8_rows(raw, &mut uniq_dec[u_idx * hd..(u_idx + 1) * hd])?;
        }

        let miss_ids: Vec<u32> = misses.iter().map(|&(_, id)| id).collect();
        if !miss_ids.is_empty() {
            self.shared.shard.verify_shard_fd(0)?;
        }
        let raw_spans = coalesce_spans(&miss_ids, self.shared.base, rb, self.shared.file_len);
        let n_spans = raw_spans.len();
        let mut spans = Vec::with_capacity(n_spans);
        let mut targets = Vec::with_capacity(misses.len());
        let mut cursor = 0usize;
        for span in raw_spans {
            let lo = targets.len();
            for row_id in span.rows {
                let miss_idx = cursor;
                let (uniq_idx, expected_id) = misses[miss_idx];
                debug_assert_eq!(row_id, expected_id);
                targets.push((miss_idx, uniq_idx, row_id));
                cursor += 1;
            }
            spans.push(SpanDesc {
                start: span.start,
                end: span.end,
                targets_lo: lo,
                targets_hi: targets.len(),
            });
        }
        assert_eq!(cursor, misses.len());

        let miss_raw_vec = if self.shared.cache_enabled && !miss_ids.is_empty() {
            vec![0u8; miss_ids.len() * rb]
        } else {
            Vec::new()
        };
        let output = RawBuf::from_vec(uniq_dec);
        let miss_raw = RawBuf::from_vec(miss_raw_vec);
        let output_view = output.view();
        let miss_raw_view = miss_raw.view();

        let batch = Arc::new(RowBatch {
            cancelled: AtomicBool::new(false),
            completed: AtomicBool::new(n_spans == 0),
            tasks_remaining: AtomicUsize::new(n_spans),
            next_span: AtomicUsize::new(0),
            spans,
            targets,
            output_view,
            miss_raw_view,
            state: Mutex::new(BatchState {
                output,
                miss_raw,
                err: None,
            }),
            done: Condvar::new(),
            shared: Arc::clone(&self.shared),
            ids: if ids_are_uniq_order {
                Vec::new()
            } else {
                ids.to_vec()
            },
            uniq,
            miss_ids,
            ids_are_uniq_order,
        });

        if n_spans > 0 {
            {
                let mut q = lock(&self.shared.queue);
                if q.shutdown {
                    return Err(bad("engram worker pool is shut down"));
                }
                q.batches.push_back(Arc::clone(&batch));
            }
            let wake = n_spans.min(self.workers.len());
            if wake >= self.workers.len() {
                self.shared.ready.notify_all();
            } else {
                for _ in 0..wake {
                    self.shared.ready.notify_one();
                }
            }
        }
        ENGRAM_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(PrefetchHandle {
            batch,
            waited: false,
        })
    }
}

impl Drop for PreadTable {
    fn drop(&mut self) {
        {
            let mut q = lock(&self.shared.queue);
            q.shutdown = true;
        }
        self.shared.ready.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl EngramRows for PreadTable {
    fn rows(&self, layer: usize, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefetch_rows(layer, ids)?.wait()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek_v41::engram::ResidentTable;
    use std::io::Write;

    #[test]
    fn pooled_pread_table_cache_coalesce_evict_and_overwrite_guard() {
        const HD: usize = 64;
        let rb = row_bytes(HD); // 66 B
        let n_rows = 2048u64;
        let mut raw = vec![0u8; n_rows as usize * rb];
        for r in 0..n_rows as usize {
            for b in 0..(HD / 32) {
                let off = r * rb + b * 33;
                raw[off] = 127; // E8M0 scale = 1.0
                for j in 1..33 {
                    // Valid non-NaN F8_E4M3 codes (avoid 0x7F / 0xFF).
                    raw[off + j] = ((r * 13 + b * 7 + j) % 0x70) as u8;
                }
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "mlx-dsv41-rows-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("engram.gguf");
        std::fs::write(&path, &raw).unwrap();

        let cfg = EngramConfig {
            layers: vec![1],
            max_ngram: 2,
            n_heads: 2,
            head_dim: HD,
            multipliers: vec![3, 5],
            head_offsets: vec![0, 1024],
            head_vocab_sizes: vec![1024, 1024],
            pad_token_id: 0,
            token_map: vec![0, 1, 2, 3],
            compressed_vocab_size: 4,
            vocab_size: None,
        };
        let info = GgufTensorInfo {
            name: "per_layer_token_embd.weight".into(),
            n_dims: 2,
            dims: vec![HD as u64, n_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        };
        let resident = ResidentTable::new(raw, HD).unwrap();
        let table = PreadTable::open_with_options(&path, 0, &info, &cfg, 4, 1 << 20).unwrap();

        let ids = vec![5u32, 1029, 250, 1274, 5, 1029];
        let got = table.rows(0, &ids).unwrap();
        let want = resident.rows(0, &ids).unwrap();
        assert_eq!(
            got.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            want.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
        );
        assert_eq!(table.cache_len(), 4);
        assert_eq!(table.cache_stats(), (0, 4));
        let bytes_after_cold = table.read_bytes();
        assert!(bytes_after_cold > 0);

        // Repeat lookup hits LRU cache with zero disk reads.
        let got2 = table.rows(0, &ids).unwrap();
        assert_eq!(
            got2.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            want.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
        );
        assert_eq!(table.read_bytes(), bytes_after_cold);
        assert_eq!(table.cache_stats(), (4, 4));

        // evict_cache_to(0) frees memory and forces re-read on next lookup.
        let freed = table.evict_cache_to(0);
        assert!(freed > 0);
        assert_eq!(table.cache_len(), 0);
        let got3 = table.rows(0, &ids).unwrap();
        assert_eq!(
            got3.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            want.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
        );
        assert!(table.read_bytes() > bytes_after_cold);

        // In-place modification after cache eviction fails fast via fstat guard.
        table.evict_cache_to(0);
        {
            let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.set_len(path.metadata().unwrap().len() - 1).unwrap();
            f.write_all(&[0]).unwrap();
            f.sync_all().unwrap();
        }
        assert!(
            table.rows(0, &ids).is_err(),
            "in-place overwrite must fail fast on next disk fetch"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
