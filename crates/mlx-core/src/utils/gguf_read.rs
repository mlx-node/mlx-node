use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use napi::{Error, Result};

use crate::array::alloc::SendPtr;
use crate::utils::gguf::GgufFile;

pub(crate) const PAGE_CACHE_ENV: &str = "MLX_GGUF_PAGE_CACHE";

mod page_cache_vis {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PageCacheMode {
        Auto,
        On,
        Off,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use page_cache_vis::PageCacheMode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use page_cache_vis::PageCacheMode;

impl PageCacheMode {
    pub fn from_env() -> Result<Self> {
        Self::parse(std::env::var(PAGE_CACHE_ENV).ok().as_deref())
    }

    pub fn parse(value: Option<&str>) -> Result<Self> {
        let Some(raw) = value else {
            return Ok(Self::Auto);
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "on" | "1" | "true" => Ok(Self::On),
            "off" | "0" | "false" => Ok(Self::Off),
            _ => Err(Error::from_reason(format!(
                "{PAGE_CACHE_ENV}={raw:?} is not valid; use auto, on or off"
            ))),
        }
    }

    pub fn nocache(self, load_bytes: u64, ram: Option<u64>) -> bool {
        match self {
            Self::On => false,
            Self::Off => true,
            Self::Auto => ram.is_some_and(|ram| load_bytes > ram / 2),
        }
    }
}

// On Windows, `seek_read` on a single synchronous `File` handle serializes
// concurrent threads on the kernel `FileObject->Lock` and issues chunks out of
// order, defeating `FILE_FLAG_SEQUENTIAL_SCAN` read-ahead. Use 1 sequential
// reader thread on Windows so Windows Cache Manager drives deep async NVMe
// read-ahead into the staging ring while the GPU repacks the previous window.
#[cfg(windows)]
pub(crate) const READ_THREADS: usize = 1;
#[cfg(not(windows))]
pub(crate) const READ_THREADS: usize = 8;
pub(crate) const CHUNK_BYTES: usize = 16 << 20;
pub const ALIGN: u64 = 16 << 10;
pub(crate) const SLOT_BYTES: usize = 64 << 20;
pub(crate) const SLOTS: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Band {
    pub tensor: usize,
    pub row0: usize,
    pub rows: usize,
    pub src_off: usize,
    pub bytes: usize,
}

mod window_vis {
    use super::Band;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Window {
        pub file_off: u64,
        pub len: usize,
        pub bands: Vec<Band>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use window_vis::Window;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use window_vis::Window;

fn floor_align(v: u64) -> u64 {
    v - v % ALIGN
}

fn ceil_align(v: u64) -> Option<u64> {
    v.checked_next_multiple_of(ALIGN)
}

/// Rows of a tensor as the repack sees them (all dims but the innermost) and
/// the bytes of one row. A tensor whose bytes do not split evenly into rows is
/// one unit.
fn row_geometry(h: &GgufFile, index: usize) -> Result<(usize, u64, u64)> {
    let t = &h.tensors[index];
    let bytes = t.data_size()?;
    let rows = t
        .dims
        .iter()
        .skip(1)
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .unwrap_or(0);
    if rows == 0 || !bytes.is_multiple_of(rows) {
        return Ok((1, bytes, bytes));
    }
    let rows = usize::try_from(rows)
        .map_err(|_| Error::from_reason(format!("GGUF tensor '{}' has too many rows", t.name)))?;
    Ok((rows, bytes / rows as u64, bytes))
}

struct OpenWindow {
    file_off: u64,
    end: u64,
    bands: Vec<Band>,
}

impl OpenWindow {
    fn close(self, file_len: u64) -> Result<Window> {
        let end = ceil_align(self.end)
            .ok_or_else(|| Error::from_reason("GGUF read window end overflows u64"))?
            .min(file_len);
        let len = usize::try_from(end - self.file_off)
            .map_err(|_| Error::from_reason("GGUF read window does not fit in memory"))?;
        Ok(Window {
            file_off: self.file_off,
            len,
            bands: self.bands,
        })
    }
}

/// Windows over `h`'s tensors in offset order. Each window starts on an
/// `ALIGN` boundary, ends on one (or at EOF) and is at most `slot_bytes` long
/// after rounding. A tensor is one band or several row bands; a band's row
/// count is a multiple of `row_multiple(tensor)` except the tensor's last.
pub(crate) fn plan_reads(
    h: &GgufFile,
    file_len: u64,
    slot_bytes: usize,
    row_multiple: &dyn Fn(usize) -> usize,
) -> Result<Vec<Window>> {
    let slot = slot_bytes as u64;
    let mut order: Vec<usize> = (0..h.tensors.len()).collect();
    order.sort_by_key(|&i| h.tensors[i].offset);

    let mut windows = Vec::new();
    let mut open: Option<OpenWindow> = None;
    let mut prev_end = 0u64;
    for index in order {
        let t = &h.tensors[index];
        let (rows, row_bytes, bytes) = row_geometry(h, index)?;
        if bytes == 0 {
            continue;
        }
        let start = h.data_offset.checked_add(t.offset).ok_or_else(|| {
            Error::from_reason(format!("GGUF tensor '{}' offset overflows", t.name))
        })?;
        let end = start
            .checked_add(bytes)
            .filter(|&end| end <= file_len)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF tensor '{}' ends past the end of the file ({file_len} bytes)",
                    t.name
                ))
            })?;
        if start < prev_end {
            return Err(Error::from_reason(format!(
                "GGUF tensor '{}' overlaps the tensor before it",
                t.name
            )));
        }
        prev_end = end;
        let unit = row_multiple(index).max(1);

        let mut row0 = 0usize;
        while row0 < rows {
            let band_start = start + row0 as u64 * row_bytes;
            let window = open.get_or_insert_with(|| OpenWindow {
                file_off: floor_align(band_start),
                end: band_start,
                bands: Vec::new(),
            });
            let limit = window.file_off.saturating_add(slot);
            let max_end = if file_len <= limit {
                file_len
            } else {
                floor_align(limit)
            };
            let fit = max_end.saturating_sub(band_start) / row_bytes;
            let left = rows - row0;
            let take = if fit >= left as u64 {
                left
            } else {
                (fit as usize / unit) * unit
            };
            if take == 0 {
                if window.bands.is_empty() {
                    return Err(Error::from_reason(format!(
                        "GGUF tensor '{}': {unit} row(s) of {row_bytes} bytes do not fit in a \
                         {slot_bytes}-byte read slot",
                        t.name
                    )));
                }
                if let Some(full) = open.take() {
                    windows.push(full.close(file_len)?);
                }
                continue;
            }
            let band_bytes = take as u64 * row_bytes;
            window.bands.push(Band {
                tensor: index,
                row0,
                rows: take,
                src_off: (band_start - window.file_off) as usize,
                bytes: band_bytes as usize,
            });
            window.end = band_start + band_bytes;
            row0 += take;
        }
    }
    if let Some(last) = open.take() {
        windows.push(last.close(file_len)?);
    }
    Ok(windows)
}

/// One positional read into a batch's buffer at `buf_off`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRead {
    pub file_off: u64,
    pub len: usize,
    pub buf_off: usize,
}

/// Reads that land in one staging buffer of `len` bytes, and the bands they
/// hold (`src_off` is the band's offset in that buffer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub len: usize,
    pub reads: Vec<BatchRead>,
    pub bands: Vec<Band>,
}

impl From<Window> for Batch {
    fn from(window: Window) -> Self {
        Self {
            len: window.len,
            reads: vec![BatchRead {
                file_off: window.file_off,
                len: window.len,
                buf_off: 0,
            }],
            bands: window.bands,
        }
    }
}

mod span_vis {
    /// `bytes` bytes of the file at `off` that hold `rows` rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Span {
        pub off: u64,
        pub bytes: u64,
        pub rows: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use span_vis::Span;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use span_vis::Span;

/// Reads of exactly `spans`: each span rounded out to `ALIGN` (the end
/// clamped to `file_len`); spans whose rounded ranges touch or overlap share
/// one read, so no byte between two spans that share no page is read. Reads
/// go in offset order, each at an `ALIGN` offset of its batch, into batches
/// of at most `batch_bytes`. Each span is one band of its batch: `tensor` is
/// the span's index, `row0` 0.
pub(crate) fn plan_ranges(spans: &[Span], file_len: u64, batch_bytes: usize) -> Result<Vec<Batch>> {
    let limit = batch_bytes as u64;
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| spans[i].off);
    let mut reads: Vec<(u64, u64, Vec<usize>)> = Vec::new();
    for index in order {
        let span = spans[index];
        let end = span
            .off
            .checked_add(span.bytes)
            .filter(|&end| span.bytes > 0 && end <= file_len)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF range of {} bytes at {} is empty or ends past the file ({file_len} bytes)",
                    span.bytes, span.off
                ))
            })?;
        let lo = floor_align(span.off);
        let hi = ceil_align(end)
            .ok_or_else(|| Error::from_reason("GGUF range end overflows u64"))?
            .min(file_len);
        if hi - lo > limit {
            return Err(Error::from_reason(format!(
                "GGUF range of {} bytes at {} does not fit a {batch_bytes}-byte batch",
                span.bytes, span.off
            )));
        }
        match reads.last_mut() {
            Some((start, stop, members)) if lo <= *stop && hi.max(*stop) - *start <= limit => {
                *stop = hi.max(*stop);
                members.push(index);
            }
            _ => reads.push((lo, hi, vec![index])),
        }
    }
    let mut batches: Vec<Batch> = Vec::new();
    for (start, stop, members) in reads {
        let len = (stop - start) as usize;
        let fits = batches.last().is_some_and(|batch| {
            ceil_align(batch.len as u64).is_some_and(|at| at + stop - start <= limit)
        });
        if !fits {
            batches.push(Batch {
                len: 0,
                reads: Vec::new(),
                bands: Vec::new(),
            });
        }
        let batch = batches
            .last_mut()
            .ok_or_else(|| Error::from_reason("GGUF range batch disappeared"))?;
        let buf_off = ceil_align(batch.len as u64)
            .ok_or_else(|| Error::from_reason("GGUF batch offset overflows u64"))?
            as usize;
        for index in members {
            let span = spans[index];
            batch.bands.push(Band {
                tensor: index,
                row0: 0,
                rows: span.rows,
                src_off: buf_off + (span.off - start) as usize,
                bytes: span.bytes as usize,
            });
        }
        batch.reads.push(BatchRead {
            file_off: start,
            len,
            buf_off,
        });
        batch.len = buf_off + len;
    }
    Ok(batches)
}

pub trait ReadAt: Send + Sync {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()>;
}

#[cfg(unix)]
impl ReadAt for std::fs::File {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, off)
    }
}

#[cfg(windows)]
impl ReadAt for std::fs::File {
    fn read_exact_at(&self, mut buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            match read_at(self, buf, off) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    off += n as u64;
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

pub(crate) fn read_at(file: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, buf, off)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_read(file, buf, off)
    }
}

mod read_error_vis {
    use std::path::PathBuf;

    #[derive(Debug)]
    pub struct GgufReadError {
        pub path: PathBuf,
        pub offset: u64,
        pub len: usize,
        pub source: std::io::Error,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use read_error_vis::GgufReadError;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use read_error_vis::GgufReadError;

impl fmt::Display for GgufReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "failed to read GGUF '{}' at offset {} ({} bytes): {}",
            self.path.display(),
            self.offset,
            self.len,
            self.source
        )
    }
}

impl std::error::Error for GgufReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl From<GgufReadError> for Error {
    fn from(e: GgufReadError) -> Self {
        Error::from_reason(e.to_string())
    }
}

struct Job {
    ticket: u64,
    dst: SendPtr<u8>,
    len: usize,
    off: u64,
}

#[derive(Default)]
struct TicketState {
    pending: usize,
    skipped: bool,
    error: Option<GgufReadError>,
}

struct FirstError {
    offset: u64,
    len: usize,
    raw: Option<i32>,
    kind: std::io::ErrorKind,
    message: String,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Job>,
    tickets: HashMap<u64, TicketState>,
    in_flight: usize,
    closed: bool,
    first_error: Option<FirstError>,
}

impl State {
    /// Drop every queued chunk; their tickets end with the first error.
    fn drain(&mut self) {
        while let Some(job) = self.queue.pop_front() {
            self.in_flight -= 1;
            if let Some(t) = self.tickets.get_mut(&job.ticket) {
                t.pending -= 1;
                t.skipped = true;
            }
        }
    }
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    stop: AtomicBool,
    #[cfg(any(test, feature = "test-hooks"))]
    submitted: std::sync::atomic::AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

mod reader_vis {
    use std::path::PathBuf;
    use std::sync::Arc;

    use super::Shared;

    /// The queue of positional reads that a reader's workers serve, split into
    /// chunks; a ticket ends when every chunk queued under it has.
    pub struct ReadQueue {
        pub(super) shared: Arc<Shared>,
        pub(super) path: PathBuf,
        pub(super) chunk: usize,
    }

    /// Parallel positional reads into caller-owned buffers. Workers live in the
    /// caller's thread scope, so a buffer handed to `submit` must outlive that
    /// scope or be waited on before it is freed.
    pub struct Reader<'s> {
        pub(super) queue: ReadQueue,
        pub(super) scope: std::marker::PhantomData<&'s ()>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use reader_vis::{ReadQueue, Reader};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use reader_vis::{ReadQueue, Reader};

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    static READER_SPAWN_FAILURE_AT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

impl<'s> Reader<'s> {
    pub fn start(
        scope: &'s std::thread::Scope<'s, '_>,
        src: &'s dyn ReadAt,
        path: &'s Path,
        threads: usize,
        chunk: usize,
    ) -> Self {
        // Keep the owner live during startup so a spawn panic closes earlier workers.
        let reader = Self {
            queue: ReadQueue::new(path, chunk),
            scope: std::marker::PhantomData,
        };
        for _index in 0..threads.max(1) {
            let shared = Arc::clone(&reader.queue.shared);
            #[cfg(any(test, feature = "test-hooks"))]
            if READER_SPAWN_FAILURE_AT.with(|failure| failure.get()) == Some(_index) {
                panic!("injected Reader spawn failure");
            }
            scope.spawn(move || worker(&shared, src, path));
        }
        reader
    }
}

impl std::ops::Deref for Reader<'_> {
    type Target = ReadQueue;

    fn deref(&self) -> &ReadQueue {
        &self.queue
    }
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        self.queue.close();
    }
}

/// A reader whose workers live as long as it does: one source, reads queued
/// by any number of callers in turn. A buffer handed to `submit` must stay
/// alive until its ticket is waited on or `recover` returns.
pub(crate) struct ReaderPool {
    queue: ReadQueue,
    workers: Vec<std::thread::JoinHandle<()>>,
    next_ticket: u64,
}

impl ReaderPool {
    /// `Self` exists before the first spawn: a failed spawn drops it and
    /// `Drop` closes and joins the workers already running.
    pub(crate) fn start(
        src: Arc<dyn ReadAt>,
        path: &Path,
        threads: usize,
        chunk: usize,
    ) -> std::io::Result<Self> {
        let mut pool = Self {
            queue: ReadQueue::new(path, chunk),
            workers: Vec::with_capacity(threads.max(1)),
            next_ticket: 0,
        };
        for _ in 0..threads.max(1) {
            let shared = Arc::clone(&pool.queue.shared);
            let src = Arc::clone(&src);
            let path = path.to_path_buf();
            let worker_handle = std::thread::Builder::new()
                .name("mlx-gguf-reader".into())
                .spawn(move || worker(&shared, &*src, &path))?;
            pool.workers.push(worker_handle);
        }
        Ok(pool)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn threads(&self) -> usize {
        self.workers.len()
    }

    /// `count` tickets no earlier caller used; returns the first.
    pub(crate) fn tickets(&mut self, count: usize) -> u64 {
        let first = self.next_ticket;
        self.next_ticket += count as u64;
        first
    }

    /// After a failed or abandoned caller: drop its queued reads, wait for
    /// the reads a worker still runs (they write the caller's buffers), and
    /// serve reads again.
    pub(crate) fn recover(&self) {
        let shared = &self.queue.shared;
        let mut state = shared.lock();
        state.drain();
        while state.in_flight > 0 {
            state = shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.tickets.clear();
        state.first_error = None;
        shared.stop.store(false, Ordering::Release);
    }
}

impl std::ops::Deref for ReaderPool {
    type Target = ReadQueue;

    fn deref(&self) -> &ReadQueue {
        &self.queue
    }
}

impl Drop for ReaderPool {
    fn drop(&mut self) {
        self.queue.close();
        for worker_handle in self.workers.drain(..) {
            let _ = worker_handle.join();
        }
    }
}

impl ReadQueue {
    fn new(path: &Path, chunk: usize) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
                stop: AtomicBool::new(false),
                #[cfg(any(test, feature = "test-hooks"))]
                submitted: std::sync::atomic::AtomicU64::new(0),
            }),
            path: path.to_path_buf(),
            chunk: chunk.max(1),
        }
    }

    /// Bytes every `submit` so far queued for reading.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub fn submitted_bytes(&self) -> u64 {
        self.shared.submitted.load(Ordering::Relaxed)
    }

    /// Stop every read and let the workers return once the queue is empty.
    fn close(&self) {
        self.stop();
        self.shared.lock().closed = true;
        self.shared.changed.notify_all();
    }

    pub fn submit(&self, ticket: u64, dst: SendPtr<u8>, dst_len: usize, file_off: u64) {
        let mut state = self.shared.lock();
        let entry = state.tickets.entry(ticket).or_default();
        if self.shared.stop.load(Ordering::Acquire) {
            entry.skipped = true;
            return;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        self.shared
            .submitted
            .fetch_add(dst_len as u64, Ordering::Relaxed);
        let mut chunks = 0usize;
        let mut done = 0usize;
        while done < dst_len {
            let len = self.chunk.min(dst_len - done);
            state.queue.push_back(Job {
                ticket,
                dst: SendPtr(dst.0.wrapping_add(done)),
                len,
                off: file_off + done as u64,
            });
            done += len;
            chunks += 1;
        }
        state.in_flight += chunks;
        if let Some(t) = state.tickets.get_mut(&ticket) {
            t.pending += chunks;
        }
        drop(state);
        self.shared.changed.notify_all();
    }

    pub fn wait(&self, ticket: u64) -> std::result::Result<(), GgufReadError> {
        let mut state = self.shared.lock();
        loop {
            match state.tickets.get(&ticket) {
                None => {
                    return Err(GgufReadError {
                        path: self.path.to_path_buf(),
                        offset: 0,
                        len: 0,
                        source: std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!("GGUF read ticket {ticket} was never submitted"),
                        ),
                    });
                }
                Some(t) if t.pending == 0 => {
                    let t = state.tickets.remove(&ticket).unwrap_or_default();
                    if let Some(e) = t.error {
                        return Err(e);
                    }
                    if t.skipped {
                        return Err(self.stopped_error(&state));
                    }
                    return Ok(());
                }
                Some(_) => {
                    state = self
                        .shared
                        .changed
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }

    fn stopped_error(&self, state: &State) -> GgufReadError {
        match &state.first_error {
            Some(first) => GgufReadError {
                path: self.path.to_path_buf(),
                offset: first.offset,
                len: first.len,
                source: match first.raw {
                    Some(code) => std::io::Error::from_raw_os_error(code),
                    None => std::io::Error::new(first.kind, first.message.clone()),
                },
            },
            None => GgufReadError {
                path: self.path.to_path_buf(),
                offset: 0,
                len: 0,
                source: std::io::Error::new(std::io::ErrorKind::Interrupted, "GGUF read stopped"),
            },
        }
    }

    pub fn wait_all_issued(&self) {
        let mut state = self.shared.lock();
        while state.in_flight > 0 {
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn stop(&self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.lock().drain();
        self.shared.changed.notify_all();
    }
}

fn worker(shared: &Shared, src: &dyn ReadAt, path: &Path) {
    loop {
        let job = {
            let mut state = shared.lock();
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closed {
                    return;
                }
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        let result = if shared.stop.load(Ordering::Acquire) {
            None
        } else {
            // SAFETY: `submit`'s caller keeps `dst..dst+len` alive and unaliased
            // until the ticket is waited on or the scope ends.
            let buf = unsafe { std::slice::from_raw_parts_mut(job.dst.0, job.len) };
            Some(src.read_exact_at(buf, job.off))
        };
        let mut state = shared.lock();
        state.in_flight -= 1;
        match result {
            Some(Ok(())) => {}
            None => {
                if let Some(t) = state.tickets.get_mut(&job.ticket) {
                    t.skipped = true;
                }
            }
            Some(Err(source)) => {
                shared.stop.store(true, Ordering::Release);
                if state.first_error.is_none() {
                    state.first_error = Some(FirstError {
                        offset: job.off,
                        len: job.len,
                        raw: source.raw_os_error(),
                        kind: source.kind(),
                        message: source.to_string(),
                    });
                }
                if let Some(t) = state.tickets.get_mut(&job.ticket)
                    && t.error.is_none()
                {
                    t.error = Some(GgufReadError {
                        path: path.to_path_buf(),
                        offset: job.off,
                        len: job.len,
                        source,
                    });
                }
                state.drain();
            }
        }
        if let Some(t) = state.tickets.get_mut(&job.ticket) {
            t.pending -= 1;
        }
        drop(state);
        shared.changed.notify_all();
    }
}

/// Open a GGUF file for large sequential reads. On Windows, passes
/// `FILE_FLAG_SEQUENTIAL_SCAN` so the Cache Manager aggressively prefetches
/// and recycles pages behind the read cursor.
pub(crate) fn open_file(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_SEQUENTIAL_SCAN;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_SEQUENTIAL_SCAN)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        std::fs::File::open(path)
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn set_nocache(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: `file` owns an open descriptor; F_NOCACHE only changes caching.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn set_nocache(_file: &std::fs::File) -> std::io::Result<()> {
    Ok(())
}

#[cfg(unix)]
const RESIDENT_PROBES: usize = 8;
#[cfg(unix)]
const RESIDENT_PROBE_PAGES: usize = 16;

/// Fraction of sampled pages of `file[..len]` in the page cache. Maps the file
/// and asks mincore; never touches a page.
#[cfg(unix)]
pub(crate) fn sampled_resident_fraction(file: &std::fs::File, len: u64) -> Option<f64> {
    use std::os::fd::AsRawFd;
    let len = usize::try_from(len).ok().filter(|&l| l > 0)?;
    // SAFETY: sysconf only reads system configuration.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .ok()
        .filter(|&p| p > 0)?;
    // SAFETY: a read-only shared mapping of an open descriptor; unmapped below.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return None;
    }
    let pages = len.div_ceil(page);
    let mut vec = [0u8; RESIDENT_PROBE_PAGES];
    let mut sampled = 0usize;
    let mut resident = 0usize;
    let mut failed = false;
    for probe in 0..RESIDENT_PROBES {
        let first = pages * probe / RESIDENT_PROBES;
        let count = RESIDENT_PROBE_PAGES.min(pages - first);
        if count == 0 {
            continue;
        }
        let bytes = (count * page).min(len - first * page);
        // SAFETY: the range lies inside the live mapping and `vec` holds one
        // byte per page of it; mincore only reads.
        let rc = unsafe {
            libc::mincore(
                base.cast::<u8>()
                    .add(first * page)
                    .cast::<std::ffi::c_void>(),
                bytes,
                vec.as_mut_ptr().cast(),
            )
        };
        if rc != 0 {
            failed = true;
            break;
        }
        sampled += count;
        resident += vec[..count].iter().filter(|&&flags| flags & 1 != 0).count();
    }
    // SAFETY: `base`/`len` is the mapping created above.
    unsafe { libc::munmap(base, len) };
    if failed || sampled == 0 {
        return None;
    }
    Some(resident as f64 / sampled as f64)
}

#[cfg(not(unix))]
pub(crate) fn sampled_resident_fraction(_file: &std::fs::File, _len: u64) -> Option<f64> {
    None
}

pub(crate) fn log_load_start(path: &Path, load_bytes: u64, nocache: bool, resident: Option<f64>) {
    let resident = resident.map_or_else(|| "unknown".to_string(), |r| format!("{:.0}%", r * 100.0));
    tracing::info!(
        "GGUF load '{}': {:.2} GB, page cache {}, resident {}",
        path.display(),
        load_bytes as f64 / 1e9,
        if nocache { "bypassed" } else { "used" },
        resident
    );
}

const SLOW_DISK_MIN_BYTES: u64 = 4 << 30;
const SLOW_DISK_GBPS: f64 = 2.0;

fn slow_disk_rate(load_bytes: u64, first_gib_secs: f64) -> Option<f64> {
    if load_bytes < SLOW_DISK_MIN_BYTES || first_gib_secs <= 0.0 || !first_gib_secs.is_finite() {
        return None;
    }
    let gbps = (1u64 << 30) as f64 / first_gib_secs / 1e9;
    (gbps < SLOW_DISK_GBPS).then_some(gbps)
}

pub(crate) fn maybe_log_slow_disk(path: &Path, load_bytes: u64, first_gib_secs: f64) {
    if let Some(gbps) = slow_disk_rate(load_bytes, first_gib_secs) {
        tracing::warn!(
            "GGUF '{}' reads at {:.2} GB/s; loading {:.1} GB from this disk will be slow. \
             An internal SSD loads it several times faster.",
            path.display(),
            gbps,
            load_bytes as f64 / 1e9
        );
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::path::Path;

    use napi::Result;

    use super::{Batch, GgufFile};
    pub use super::{GgufReadError, PageCacheMode, ReadQueue, Reader, Span, Window};

    pub const SLOTS: usize = super::SLOTS;
    pub const CHUNK_BYTES: usize = super::CHUNK_BYTES;

    pub fn plan_reads(
        h: &GgufFile,
        file_len: u64,
        slot_bytes: usize,
        row_multiple: &dyn Fn(usize) -> usize,
    ) -> Result<Vec<Window>> {
        super::plan_reads(h, file_len, slot_bytes, row_multiple)
    }

    pub fn plan_ranges(spans: &[Span], file_len: u64, batch_bytes: usize) -> Result<Vec<Batch>> {
        super::plan_ranges(spans, file_len, batch_bytes)
    }

    pub fn row_geometry(h: &GgufFile, index: usize) -> Result<(usize, u64, u64)> {
        super::row_geometry(h, index)
    }

    pub fn set_reader_spawn_failure_at(at: Option<usize>) {
        super::READER_SPAWN_FAILURE_AT.with(|failure| failure.set(at));
    }

    pub fn sampled_resident_fraction(file: &std::fs::File, len: u64) -> Option<f64> {
        super::sampled_resident_fraction(file, len)
    }

    pub fn slow_disk_rate(load_bytes: u64, first_gib_secs: f64) -> Option<f64> {
        super::slow_disk_rate(load_bytes, first_gib_secs)
    }

    pub fn open_file(path: &Path) -> std::io::Result<std::fs::File> {
        super::open_file(path)
    }
}
