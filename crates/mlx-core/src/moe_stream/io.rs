//! Shard descriptors and the persistent `pread` pool.
//!
//! Every shard is read through one `O_RDONLY` descriptor with `F_NOCACHE` and
//! `F_RDAHEAD 0` (macOS); nothing here maps a file. The reader that finishes
//! an MXFP4 extent repacks it straight into its slot, in row bands that idle
//! readers help with. A failed or short read fails its ticket and never runs
//! the repack, so the slot's bytes stay as they were and the caller does not
//! publish it. A [`Read::repack`] hands the extent's bytes to the caller's
//! CPU repack on the reader thread, under the same rule.

use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use napi::{Error, Result};

use super::repack::SlotRepack;
use crate::array::alloc::SendPtr;
use crate::cold_tier::ShardIdentity;
use crate::utils::gguf::GgufTensorInfo;
use crate::utils::gguf_read::read_at;

/// Reader threads of the product pool (8-16 read within 1 % of each other).
pub const DEFAULT_THREADS: usize = 12;
pub const MAX_THREADS: usize = 18;
/// GGUF bytes per repack band of one slot read: a 6.27 MB expert matrix is
/// repacked as 6 bands, so the bands after the read run on idle readers
/// instead of adding one whole-matrix repack to the layer step.
pub const REPACK_BAND_BYTES: usize = 1 << 20;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("moe_stream io: {msg}"))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `O_RDONLY` + `FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS` on Windows
/// so random Engram row reads bypass the Windows System Cache lock under heavy
/// CUDA memory pinning.
#[cfg(windows)]
pub fn open_unbuffered(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

/// `O_RDONLY` + `F_NOCACHE` 1 + `F_RDAHEAD` 0.
pub fn open_nocache(path: &Path) -> Result<File> {
    let file = File::open(path).map_err(|e| bad(format!("open '{}': {e}", path.display())))?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        for (cmd, arg, what) in [
            (libc::F_NOCACHE, 1, "F_NOCACHE"),
            (libc::F_RDAHEAD, 0, "F_RDAHEAD"),
        ] {
            // SAFETY: `file` owns an open descriptor; both commands only
            // change caching / readahead.
            if unsafe { libc::fcntl(file.as_raw_fd(), cmd, arg) } != 0 {
                return Err(bad(format!(
                    "{what} on '{}': {}",
                    path.display(),
                    std::io::Error::last_os_error()
                )));
            }
        }
    }
    Ok(file)
}

/// `O_RDONLY` + `F_RDAHEAD` 0 without `F_NOCACHE` so clean file-backed pages
/// remain in the OS page cache without speculative read-ahead.
fn open_cached_no_rdahead(path: &Path) -> Result<File> {
    let file = File::open(path).map_err(|e| bad(format!("open '{}': {e}", path.display())))?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` owns an open descriptor; `F_RDAHEAD` only disables
        // speculative read-ahead.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0) } != 0 {
            return Err(bad(format!(
                "F_RDAHEAD on '{}': {}",
                path.display(),
                std::io::Error::last_os_error()
            )));
        }
    }
    Ok(file)
}

struct Shard {
    path: PathBuf,
    file: File,
    len: u64,
    stat: ShardIdentity,
}

/// The shards one model reads, indexed as given to [`ShardSet::open`].
pub struct ShardSet {
    shards: Vec<Shard>,
    #[cfg(any(test, feature = "test-hooks"))]
    fault: Mutex<Option<(usize, u64)>>,
    /// Test hook: every read sleeps this many ms first.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub delay_ms: std::sync::atomic::AtomicU64,
}

impl ShardSet {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        for p in paths {
            let path = p.as_ref().to_path_buf();
            let file = open_nocache(&path)?;
            let meta = file
                .metadata()
                .map_err(|e| bad(format!("stat '{}': {e}", path.display())))?;
            shards.push(Shard {
                len: meta.len(),
                stat: ShardIdentity::from_metadata(&meta),
                path,
                file,
            });
        }
        Ok(Self {
            shards,
            #[cfg(any(test, feature = "test-hooks"))]
            fault: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            delay_ms: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Opens `paths` with per-shard OS page-cache policy: `allow_page_cache[i]`
    /// omits `F_NOCACHE` (keeping `F_RDAHEAD 0`), while `false` sets both
    /// `F_NOCACHE 1` and `F_RDAHEAD 0` like [`ShardSet::open`].
    pub fn open_with_cache<P: AsRef<Path>>(paths: &[P], allow_page_cache: &[bool]) -> Result<Self> {
        if paths.len() != allow_page_cache.len() {
            return Err(bad(format!(
                "{} shard paths for {} page-cache flags",
                paths.len(),
                allow_page_cache.len()
            )));
        }
        let mut shards = Vec::with_capacity(paths.len());
        for (p, &cached) in paths.iter().zip(allow_page_cache) {
            let path = p.as_ref().to_path_buf();
            let file = if cached {
                open_cached_no_rdahead(&path)?
            } else {
                open_nocache(&path)?
            };
            let meta = file
                .metadata()
                .map_err(|e| bad(format!("stat '{}': {e}", path.display())))?;
            shards.push(Shard {
                len: meta.len(),
                stat: ShardIdentity::from_metadata(&meta),
                path,
                file,
            });
        }
        Ok(Self {
            shards,
            #[cfg(any(test, feature = "test-hooks"))]
            fault: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            delay_ms: std::sync::atomic::AtomicU64::new(0),
        })
    }

    pub fn len(&self) -> usize {
        self.shards.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }

    pub fn path(&self, shard: usize) -> Option<&Path> {
        self.shards.get(shard).map(|s| s.path.as_path())
    }

    /// The shard's descriptor (header parsing; data goes through the pool).
    pub fn file(&self, shard: usize) -> Option<&File> {
        self.shards.get(shard).map(|s| &s.file)
    }

    /// Test hook: inject an `EIO` failure on reads intersecting `(shard, offset)`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_fault(&self, fault: Option<(usize, u64)>) {
        *lock(&self.fault) = fault;
    }

    /// Fails when any shard changed (size, inode, mtime) since `open`, by
    /// its descriptor or by its path (an atomic replace keeps the old inode
    /// open).
    pub fn recheck(&self) -> Result<()> {
        for s in &self.shards {
            let stat = |m: std::io::Result<std::fs::Metadata>| {
                m.map(|m| ShardIdentity::from_metadata(&m))
                    .map_err(|e| bad(format!("stat '{}': {e}", s.path.display())))
            };
            if stat(s.file.metadata())? != s.stat || stat(std::fs::metadata(&s.path))? != s.stat {
                return Err(bad(format!(
                    "'{}' changed since it was opened",
                    s.path.display()
                )));
            }
        }
        Ok(())
    }

    /// Lightweight `fstat` verification on one shard's open descriptor
    /// (`dev`, `ino`, `len`, `mtime`, `mtime_nsec`): fails fast on in-place
    /// checkpoint overwrites/truncations while preserving POSIX unlinked-inode
    /// reads across atomic rename replacement.
    pub fn verify_shard_fd(&self, shard: usize) -> Result<()> {
        let s = self
            .shards
            .get(shard)
            .ok_or_else(|| bad(format!("shard {} of {}", shard, self.shards.len())))?;
        let meta = s
            .file
            .metadata()
            .map_err(|e| bad(format!("fstat '{}': {e}", s.path.display())))?;
        if ShardIdentity::from_metadata(&meta) != s.stat {
            return Err(bad(format!(
                "'{}' modified in place since it was opened",
                s.path.display()
            )));
        }
        Ok(())
    }

    fn check(&self, e: &Extent) -> Result<()> {
        let s = self
            .shards
            .get(e.shard)
            .ok_or_else(|| bad(format!("shard {} of {}", e.shard, self.shards.len())))?;
        if e.len == 0 || e.offset.checked_add(e.len).is_none_or(|end| end > s.len) {
            return Err(bad(format!(
                "extent {}+{} outside '{}' ({} bytes)",
                e.offset,
                e.len,
                s.path.display(),
                s.len
            )));
        }
        Ok(())
    }

    /// The bytes of `e`, read as whole `ALIGN` pages into `buf` (pages past
    /// the file end excepted) so `F_NOCACHE` leaves no page cached.
    pub fn read_aligned<'b>(&self, e: Extent, buf: &'b mut AlignedBuf) -> Result<&'b [u8]> {
        self.check(&e)?;
        self.window(e, buf, |err| {
            bad(format!(
                "read {} bytes at {} of shard {}: {err}",
                e.len, e.offset, e.shard
            ))
        })
    }

    /// Re-opens a per-worker buffered `FILE_FLAG_RANDOM_ACCESS` handle (without
    /// `FILE_FLAG_NO_BUFFERING`) directly from the shard's validated kernel
    /// handle via Win32 `ReOpenFile`, avoiding NTFS `SharedCacheMap` /
    /// `Fcb->MainResource` exclusive cache-flush serialization while remaining
    /// bound to the exact underlying `FCB`/inode independent of filesystem path
    /// replacements. Verifies the handle's [`ShardIdentity`] still matches
    /// `s.stat` so in-place mutations are rejected.
    #[cfg(windows)]
    pub fn open_random_access(&self, shard: usize) -> Option<File> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle};
        use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_RANDOM_ACCESS, FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ,
            FILE_SHARE_WRITE, ReOpenFile,
        };
        let s = self.shards.get(shard)?;
        // SAFETY: `s.file.as_raw_handle()` is a live Win32 file handle for the
        // duration of this call; `ReOpenFile` creates an independent kernel
        // `FILE_OBJECT` referencing the exact same underlying `FCB`/inode.
        let handle = unsafe {
            ReOpenFile(
                s.file.as_raw_handle() as HANDLE,
                FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_FLAG_RANDOM_ACCESS,
            )
        };
        if handle == INVALID_HANDLE_VALUE || handle.is_null() {
            return None;
        }
        // SAFETY: `handle` is a fresh owned Win32 file handle returned by `ReOpenFile`.
        let f = unsafe { File::from_raw_handle(handle as _) };
        let meta = f.metadata().ok()?;
        if ShardIdentity::from_metadata(&meta) == s.stat {
            Some(f)
        } else {
            None
        }
    }

    /// Reads exact `e.len` bytes at `e.offset` from a caller-owned handle
    /// (such as a per-worker `FILE_FLAG_RANDOM_ACCESS` handle on Windows) into
    /// `buf`, delegating to [`Self::read_aligned`] when test fault/delay hooks
    /// are active.
    #[cfg(windows)]
    pub fn read_aligned_with_handle<'b>(
        &self,
        file: &File,
        e: Extent,
        buf: &'b mut AlignedBuf,
    ) -> Result<&'b [u8]> {
        use std::os::windows::fs::FileExt;

        self.check(&e)?;
        #[cfg(any(test, feature = "test-hooks"))]
        if self.delay_ms.load(std::sync::atomic::Ordering::Relaxed) > 0
            || lock(&self.fault).is_some()
        {
            return self.read_aligned(e, buf);
        }

        let len = usize::try_from(e.len).map_err(|_| bad("extent length exceeds usize"))?;
        let bytes = buf.get(len)?;
        let mut done = 0usize;
        while done < len {
            match file.seek_read(&mut bytes[done..len], e.offset + done as u64) {
                Ok(0) => {
                    return Err(bad(format!(
                        "read {} bytes at {} of shard {}: unexpected EOF at {done}",
                        e.len, e.offset, e.shard
                    )));
                }
                Ok(n) => done += n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => {
                    return Err(bad(format!(
                        "read {} bytes at {} of shard {}: {err}",
                        e.len, e.offset, e.shard
                    )));
                }
            }
        }
        Ok(&bytes[..len])
    }

    /// Reads `e` through a caller-owned `FILE_FLAG_NO_BUFFERING` handle on
    /// Windows using 4 KiB sector-aligned offset, buffer, and length (note
    /// `AlignedBuf` is 16 KiB-aligned). Falls back to [`Self::read_aligned`]
    /// if the unbuffered read cannot satisfy the request (e.g. non-4K sector
    /// device or active test fault/delay hooks).
    #[cfg(windows)]
    pub fn read_aligned_unbuffered<'b>(
        &self,
        file: &File,
        e: Extent,
        buf: &'b mut AlignedBuf,
    ) -> Result<&'b [u8]> {
        use std::os::windows::fs::FileExt;
        const SECTOR: u64 = 4096;

        self.check(&e)?;
        #[cfg(any(test, feature = "test-hooks"))]
        if self.delay_ms.load(std::sync::atomic::Ordering::Relaxed) > 0
            || lock(&self.fault).is_some()
        {
            return self.read_aligned(e, buf);
        }

        let len = usize::try_from(e.len).map_err(|_| bad("extent length exceeds usize"))?;
        let start = e.offset & !(SECTOR - 1);
        let head = (e.offset - start) as usize;
        let need = head
            .checked_add(len)
            .ok_or_else(|| bad("unbuffered read window overflows usize"))?;
        let aligned_len = need
            .checked_next_multiple_of(SECTOR as usize)
            .ok_or_else(|| bad("unbuffered read length overflows usize"))?;

        let ok = {
            let bytes = buf.get(aligned_len)?;
            let mut done = 0usize;
            let mut failed = false;
            while done < need {
                // `FILE_FLAG_NO_BUFFERING` requires offset, pointer, and length
                // to be sector-aligned; abort to fallback on any misaligned partial read.
                if !done.is_multiple_of(SECTOR as usize) {
                    failed = true;
                    break;
                }
                match file.seek_read(&mut bytes[done..aligned_len], start + done as u64) {
                    Ok(0) => break,
                    Ok(n) => done += n,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        failed = true;
                        break;
                    }
                }
            }
            !failed && done >= need
        };
        if ok {
            let bytes = buf.get(aligned_len)?;
            return Ok(&bytes[head..head + len]);
        }
        self.read_aligned(e, buf)
    }

    fn window<'b>(
        &self,
        e: Extent,
        buf: &'b mut AlignedBuf,
        io_err: impl Fn(std::io::Error) -> Error,
    ) -> Result<&'b [u8]> {
        let len = usize::try_from(e.len).map_err(|_| bad("extent length exceeds usize"))?;
        let start = e.offset - e.offset % ALIGN as u64;
        let end = (e.offset + e.len)
            .checked_next_multiple_of(ALIGN as u64)
            .ok_or_else(|| bad("extent end overflows"))?
            .min(self.shards[e.shard].len);
        let window = usize::try_from(end - start).map_err(|_| bad("read window size"))?;
        let head = (e.offset - start) as usize;
        let bytes = buf.get(window)?;
        self.read_at_least(e.shard, bytes, start, head + len)
            .map_err(io_err)?;
        Ok(&bytes[head..head + len])
    }

    /// Fills `buf` from `offset`; the file may end early, but not before
    /// `need` bytes.
    fn read_at_least(
        &self,
        shard: usize,
        buf: &mut [u8],
        offset: u64,
        need: usize,
    ) -> std::io::Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        std::thread::sleep(std::time::Duration::from_millis(
            self.delay_ms.load(std::sync::atomic::Ordering::Relaxed),
        ));
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some((s, at)) = *lock(&self.fault)
            && s == shard
            && (offset..offset + buf.len() as u64).contains(&at)
        {
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        }
        let file = &self.shards[shard].file;
        let mut done = 0;
        while done < buf.len() {
            match read_at(file, &mut buf[done..], offset + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        if done < need {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        Ok(())
    }
}

/// `len` bytes at `offset` of shard `shard`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub shard: usize,
    pub offset: u64,
    pub len: u64,
}

impl Extent {
    /// Expert `expert` of a 3-D expert tensor (`[n_experts, out, in]`, expert
    /// outermost) whose shard data section starts at `data_offset`.
    pub fn expert(
        shard: usize,
        data_offset: u64,
        info: &GgufTensorInfo,
        expert: usize,
    ) -> Result<Self> {
        let shape = info.mlx_shape();
        if shape.len() != 3 || shape[0] <= 0 {
            return Err(bad(format!(
                "{}: expected a 3-D expert tensor, got {shape:?}",
                info.name
            )));
        }
        let n = shape[0] as u64;
        let size = info.data_size()?;
        if !size.is_multiple_of(n) || expert as u64 >= n {
            return Err(bad(format!(
                "{}: expert {expert} of {n} ({size} bytes)",
                info.name
            )));
        }
        let per = size / n;
        let offset = data_offset
            .checked_add(info.offset)
            .and_then(|o| o.checked_add(per * expert as u64))
            .ok_or_else(|| bad(format!("{}: offset overflows", info.name)))?;
        Ok(Self {
            shard,
            offset,
            len: per,
        })
    }
}

/// A CPU repack of one extent's bytes, run on the reader thread that read
/// them.
pub type RepackFn = Arc<dyn Fn(&[u8]) -> Result<()> + Send + Sync>;

enum Sink {
    Slot { repack: SlotRepack, slot: usize },
    Raw(SendPtr<u8>),
    Repack(RepackFn),
}

/// One extent and where its bytes go.
pub struct Read {
    pub extent: Extent,
    sink: Sink,
}

impl Read {
    /// MXFP4 blocks of one expert, repacked into `slot` of `repack`.
    pub fn slot(extent: Extent, repack: &SlotRepack, slot: usize) -> Self {
        Self {
            extent,
            sink: Sink::Slot {
                repack: *repack,
                slot,
            },
        }
    }

    /// Bytes copied as they are to `dst` (`extent.len` bytes). A failed read
    /// may leave `dst` partly written.
    pub fn raw(extent: Extent, dst: *mut u8) -> Self {
        Self {
            extent,
            sink: Sink::Raw(SendPtr(dst)),
        }
    }

    /// The extent's bytes, read as whole `ALIGN` pages, passed to `f`; a
    /// failed or short read never calls it, and an error or panic of `f`
    /// fails the read.
    pub fn repack(extent: Extent, f: RepackFn) -> Self {
        Self {
            extent,
            sink: Sink::Repack(f),
        }
    }

    fn check(&self) -> Result<Option<(usize, usize)>> {
        match &self.sink {
            Sink::Slot { repack, slot } => {
                if *slot >= repack.slots() || self.extent.len != repack.slot_bytes() {
                    return Err(bad(format!(
                        "slot {slot} of {} with {} bytes, the slot takes {}",
                        repack.slots(),
                        self.extent.len,
                        repack.slot_bytes()
                    )));
                }
                Ok(Some(repack.key(*slot)))
            }
            Sink::Raw(p) if p.0.is_null() => Err(bad("null raw destination")),
            Sink::Raw(_) | Sink::Repack(_) => Ok(None),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    High,
    Low,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStats {
    pub reads: usize,
    pub bytes: u64,
    /// Submit to the last read done.
    pub ns: u64,
    /// Longest submit-to-done of one read (queue wait included).
    pub max_latency_ns: u64,
    /// Summed over reads.
    pub read_ns: u64,
    pub repack_ns: u64,
}

struct BatchState {
    remaining: usize,
    stats: IoStats,
    failures: Vec<String>,
}

struct Batch {
    start: Instant,
    state: Mutex<BatchState>,
    done: Condvar,
}

impl Batch {
    fn finish(&self, out: Result<(u64, u64, u64)>) {
        let at = self.start.elapsed().as_nanos() as u64;
        let mut st = lock(&self.state);
        match out {
            Ok((bytes, read_ns, repack_ns)) => {
                st.stats.bytes += bytes;
                st.stats.read_ns += read_ns;
                st.stats.repack_ns += repack_ns;
            }
            Err(e) => st.failures.push(e.reason.clone()),
        }
        st.stats.max_latency_ns = st.stats.max_latency_ns.max(at);
        st.remaining -= 1;
        if st.remaining == 0 {
            st.stats.ns = at;
            self.done.notify_all();
        }
    }

    fn wait(&self) -> MutexGuard<'_, BatchState> {
        let mut st = lock(&self.state);
        while st.remaining > 0 {
            st = self.done.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        st
    }
}

/// A submitted batch. Dropping it without [`Ticket::wait`] still blocks
/// until every read of the batch is done.
pub struct Ticket {
    batch: Arc<Batch>,
}

impl Ticket {
    /// Blocks until the batch is done; any failed read fails the batch.
    pub fn wait(self) -> Result<IoStats> {
        let st = self.batch.wait();
        if st.failures.is_empty() {
            return Ok(st.stats);
        }
        Err(bad(format!(
            "{} of {} reads failed: {}",
            st.failures.len(),
            st.stats.reads,
            st.failures
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ")
        )))
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        drop(self.batch.wait());
    }
}

/// Waits for a batch without its ticket (the owner of the destinations
/// keeps one per batch in flight, so it never frees them under a read).
#[derive(Clone)]
pub struct BatchWatch(Arc<Batch>);

impl BatchWatch {
    pub fn wait(&self) {
        drop(self.0.wait());
    }

    pub fn done(&self) -> bool {
        lock(&self.0.state).remaining == 0
    }
}

impl Ticket {
    pub fn watch(&self) -> BatchWatch {
        BatchWatch(Arc::clone(&self.batch))
    }
}

struct ReadJob {
    batch: Arc<Batch>,
    read: Read,
}

enum Job {
    Read(ReadJob),
    /// Help with the row bands of a slot read whose bytes are in.
    Band(Arc<Bands>),
}

/// The repack of one slot read, split into row bands. The reader that
/// owns the bytes takes bands too and waits until every band is done
/// before its buffer is reused, so `src` outlives every band.
struct Bands {
    repack: SlotRepack,
    slot: usize,
    src: SendPtr<u8>,
    row_bytes: usize,
    rows: usize,
    rows_per_band: usize,
    n: usize,
    next: AtomicUsize,
    repack_ns: AtomicU64,
    state: Mutex<(usize, Option<String>)>,
    done: Condvar,
}

impl Bands {
    /// Runs bands until none is left to take.
    fn help(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            let t = Instant::now();
            let row0 = i * self.rows_per_band;
            let rows = self.rows_per_band.min(self.rows - row0);
            // SAFETY: `src` holds `rows * row_bytes` bytes until every band
            // is done (the reader waits in `wait`); bands are disjoint.
            let blocks = unsafe {
                std::slice::from_raw_parts(
                    self.src.0.add(row0 * self.row_bytes),
                    rows * self.row_bytes,
                )
            };
            let out = catch_unwind(AssertUnwindSafe(|| {
                self.repack.write_rows(self.slot, row0, rows, blocks)
            }))
            .unwrap_or_else(|_| Err(bad("repack panicked")));
            self.repack_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let mut st = lock(&self.state);
            st.0 += 1;
            if let Err(e) = out {
                st.1.get_or_insert(e.reason);
            }
            if st.0 == self.n {
                self.done.notify_all();
            }
        }
    }

    fn wait(&self) -> Result<u64> {
        let mut st = lock(&self.state);
        while st.0 < self.n {
            st = self.done.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        match st.1.take() {
            Some(e) => Err(Error::from_reason(e)),
            None => Ok(self.repack_ns.load(Ordering::Relaxed)),
        }
    }
}

#[derive(Default)]
struct Queues {
    high: VecDeque<Job>,
    low: VecDeque<Job>,
    shutdown: bool,
}

struct Shared {
    shards: Arc<ShardSet>,
    queue: Mutex<Queues>,
    ready: Condvar,
    band_bytes: usize,
}

/// Persistent reader threads over one [`ShardSet`].
pub struct IoPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl IoPool {
    pub fn new(shards: Arc<ShardSet>, threads: usize) -> Result<Self> {
        Self::with_band_bytes(shards, threads, REPACK_BAND_BYTES)
    }

    /// `band_bytes`: GGUF bytes per repack band (tests use small bands).
    pub fn with_band_bytes(
        shards: Arc<ShardSet>,
        threads: usize,
        band_bytes: usize,
    ) -> Result<Self> {
        if threads == 0 || threads > MAX_THREADS {
            return Err(bad(format!("{threads} reader threads")));
        }
        if band_bytes == 0 {
            return Err(bad("repack band of 0 bytes"));
        }
        let shared = Arc::new(Shared {
            shards,
            queue: Mutex::new(Queues::default()),
            ready: Condvar::new(),
            band_bytes,
        });
        let mut pool = Self {
            shared,
            workers: Vec::with_capacity(threads),
        };
        for i in 0..threads {
            let shared = Arc::clone(&pool.shared);
            let handle = std::thread::Builder::new()
                .name(format!("moe-io-{i}"))
                .spawn(move || worker(&shared))
                .map_err(|e| bad(format!("spawn reader {i}: {e}")))?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    pub fn threads(&self) -> usize {
        self.workers.len()
    }

    pub fn shards(&self) -> &Arc<ShardSet> {
        &self.shared.shards
    }

    /// Queue `reads`; nothing is queued when any read is invalid. High
    /// priority reads run before every queued low priority read.
    ///
    /// # Safety
    /// Every destination stays valid, and no one else reads or writes it,
    /// until the ticket is waited or dropped. Raw destinations of one batch
    /// do not overlap each other or any slot (two reads into one slot are
    /// refused); the repack callbacks of one batch write disjoint memory
    /// that no other read of the batch writes.
    pub unsafe fn submit(&self, reads: Vec<Read>, priority: Priority) -> Result<Ticket> {
        let mut seen = HashSet::new();
        for r in &reads {
            self.shared.shards.check(&r.extent)?;
            if let Some(key) = r.check()?
                && !seen.insert(key)
            {
                return Err(bad(format!("slot {} read twice in one batch", key.1)));
            }
        }
        let batch = Arc::new(Batch {
            start: Instant::now(),
            state: Mutex::new(BatchState {
                remaining: reads.len(),
                stats: IoStats {
                    reads: reads.len(),
                    ..IoStats::default()
                },
                failures: Vec::new(),
            }),
            done: Condvar::new(),
        });
        if !reads.is_empty() {
            let mut q = lock(&self.shared.queue);
            if q.shutdown {
                return Err(bad("pool is shut down"));
            }
            let dq = match priority {
                Priority::High => &mut q.high,
                Priority::Low => &mut q.low,
            };
            dq.extend(reads.into_iter().map(|read| {
                Job::Read(ReadJob {
                    batch: Arc::clone(&batch),
                    read,
                })
            }));
            drop(q);
            self.shared.ready.notify_all();
        }
        Ok(Ticket { batch })
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        lock(&self.shared.queue).shutdown = true;
        self.shared.ready.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn next_job(shared: &Shared) -> Option<Job> {
    let mut q = lock(&shared.queue);
    loop {
        if let Some(job) = q.high.pop_front().or_else(|| q.low.pop_front()) {
            return Some(job);
        }
        if q.shutdown {
            return None;
        }
        q = shared.ready.wait(q).unwrap_or_else(PoisonError::into_inner);
    }
}

/// Slot reads cover whole `ALIGN` pages into an `ALIGN`-aligned buffer:
/// measured on this Mac, an unaligned `F_NOCACHE` pread of a 6.3 MB expert
/// left ~83 % of its pages in the page cache.
const ALIGN: usize = 16 << 10;

/// A reusable `ALIGN`-aligned read buffer.
pub struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

// SAFETY: the buffer owns its allocation; nothing else aliases it.
unsafe impl Send for AlignedBuf {}

impl Default for AlignedBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignedBuf {
    pub fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn get(&mut self, len: usize) -> Result<&mut [u8]> {
        if len > self.cap {
            self.release();
            let cap = len
                .checked_next_multiple_of(ALIGN)
                .ok_or_else(|| bad("read buffer size overflows"))?;
            let layout = std::alloc::Layout::from_size_align(cap, ALIGN)
                .map_err(|e| bad(format!("read buffer layout: {e}")))?;
            // SAFETY: `layout` has a non-zero size (`cap >= len > 0`).
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return Err(bad(format!("read buffer of {cap} bytes: out of memory")));
            }
            (self.ptr, self.cap) = (ptr, cap);
        }
        // SAFETY: `ptr` holds `cap >= len` bytes owned by this buffer; the
        // reader writes them before anyone reads them.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, len) })
    }

    fn release(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated in `get` with this exact layout.
            unsafe {
                std::alloc::dealloc(
                    self.ptr,
                    std::alloc::Layout::from_size_align_unchecked(self.cap, ALIGN),
                )
            };
            (self.ptr, self.cap) = (std::ptr::null_mut(), 0);
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.release();
    }
}

fn worker(shared: &Shared) {
    let mut buf = AlignedBuf::new();
    while let Some(job) = next_job(shared) {
        let job = match job {
            Job::Band(b) => {
                b.help();
                continue;
            }
            Job::Read(job) => job,
        };
        let out = catch_unwind(AssertUnwindSafe(|| run(shared, &job.read, &mut buf)))
            .unwrap_or_else(|_| Err(bad("reader panicked")));
        job.batch.finish(out);
    }
}

/// Repack of a slot read whose bytes are in: one band inline, else bands
/// that idle readers take from the front of the high queue while this
/// reader takes them too; returns when every band is done.
fn repack_bands(shared: &Shared, repack: &SlotRepack, slot: usize, bytes: &[u8]) -> Result<u64> {
    let row_bytes = repack.row_bytes();
    let rows = repack.rows_per_slot();
    let rows_per_band = (shared.band_bytes / row_bytes).clamp(1, rows);
    let n = rows.div_ceil(rows_per_band);
    if n == 1 {
        let t = Instant::now();
        repack.write(slot, bytes)?;
        return Ok(t.elapsed().as_nanos() as u64);
    }
    if bytes.len() != rows * row_bytes {
        return Err(bad(format!(
            "{} bytes for a slot of {rows} rows of {row_bytes}",
            bytes.len()
        )));
    }
    let bands = Arc::new(Bands {
        repack: *repack,
        slot,
        src: SendPtr(bytes.as_ptr().cast_mut()),
        row_bytes,
        rows,
        rows_per_band,
        n,
        next: AtomicUsize::new(0),
        repack_ns: AtomicU64::new(0),
        state: Mutex::new((0, None)),
        done: Condvar::new(),
    });
    {
        let mut q = lock(&shared.queue);
        for _ in 1..n {
            q.high.push_front(Job::Band(Arc::clone(&bands)));
        }
    }
    shared.ready.notify_all();
    bands.help();
    bands.wait()
}

/// `(bytes, read_ns, repack_ns)`.
fn run(shared: &Shared, read: &Read, buf: &mut AlignedBuf) -> Result<(u64, u64, u64)> {
    let shards = &shared.shards;
    let e = read.extent;
    let len = usize::try_from(e.len).map_err(|_| bad("extent length exceeds usize"))?;
    let t0 = Instant::now();
    let io_err = |err: std::io::Error| {
        let what = if err.kind() == std::io::ErrorKind::UnexpectedEof {
            "short read (file ended)".to_string()
        } else {
            err.to_string()
        };
        bad(format!(
            "read {len} bytes at {} of '{}': {what}",
            e.offset,
            shards
                .path(e.shard)
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        ))
    };
    match &read.sink {
        Sink::Raw(dst) => {
            // SAFETY: `submit`'s contract: `dst` holds `len` bytes owned by
            // this read until the ticket is done.
            let out = unsafe { std::slice::from_raw_parts_mut(dst.0, len) };
            shards
                .read_at_least(e.shard, out, e.offset, len)
                .map_err(io_err)?;
            Ok((e.len, t0.elapsed().as_nanos() as u64, 0))
        }
        Sink::Slot { repack, slot } => {
            let bytes = shards.window(e, buf, io_err)?;
            let read_ns = t0.elapsed().as_nanos() as u64;
            let repack_ns = repack_bands(shared, repack, *slot, bytes)?;
            Ok((e.len, read_ns, repack_ns))
        }
        Sink::Repack(f) => {
            let bytes = shards.window(e, buf, io_err)?;
            let read_ns = t0.elapsed().as_nanos() as u64;
            let t = Instant::now();
            f(bytes)?;
            Ok((e.len, read_ns, t.elapsed().as_nanos() as u64))
        }
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn open_random_access_verifies_shard_identity_and_reads_exact_extent() {
        let dir = std::env::temp_dir().join(format!(
            "mlx_node_io_rand_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard.bin");
        let payload: Vec<u8> = (0..8192u32)
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &payload).unwrap();
        let orig_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();

        let shards = ShardSet::open(&[&path]).unwrap();
        let handle = shards
            .open_random_access(0)
            .expect("matching shard must open random-access handle");
        let mut buf = AlignedBuf::new();
        let got = shards
            .read_aligned_with_handle(
                &handle,
                Extent {
                    shard: 0,
                    offset: 137,
                    len: 4096,
                },
                &mut buf,
            )
            .unwrap();
        assert_eq!(got, &payload[137..137 + 4096]);
        drop(handle);

        // Atomically displace the original file at `path` and write a different
        // payload of the EXACT same length and preserved modification time.
        // `ReOpenFile` must stay bound to the original FCB and still read the
        // original bytes rather than the replacement at `path`.
        let displaced = dir.join("shard.old.bin");
        std::fs::rename(&path, &displaced).unwrap();
        let replacement: Vec<u8> = payload.iter().map(|b| !b).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&replacement).unwrap();
            f.sync_all().unwrap();
            f.set_modified(orig_mtime).unwrap();
        }
        assert!(
            ShardIdentity::from_metadata(&std::fs::metadata(&path).unwrap())
                == ShardIdentity::from_metadata(&std::fs::metadata(&displaced).unwrap()),
            "replacement file should spoof both length and mtime"
        );
        let reopened = shards
            .open_random_access(0)
            .expect("ReOpenFile must stay bound to original shard after path replacement");
        let got_after_replace = shards
            .read_aligned_with_handle(
                &reopened,
                Extent {
                    shard: 0,
                    offset: 137,
                    len: 4096,
                },
                &mut buf,
            )
            .unwrap();
        assert_eq!(
            got_after_replace,
            &payload[137..137 + 4096],
            "ReOpenFile handle must still read original shard bytes, not replacement path"
        );
        drop(reopened);

        // Modify the original underlying shard in place so ShardIdentity no longer matches.
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&displaced)
                .unwrap();
            f.write_all(&[0xAA; 16]).unwrap();
            f.sync_all().unwrap();
        }
        assert!(
            shards.open_random_access(0).is_none(),
            "in-place modified shard must fail identity check and return None"
        );

        drop(shards);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
