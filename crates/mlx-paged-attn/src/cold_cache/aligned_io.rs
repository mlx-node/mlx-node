//! 16 KiB-aligned, `F_NOCACHE` I/O primitives for `ColdCacheManager`.
//!
//! On Apple Silicon, `fcntl(fd, F_NOCACHE, 1)` only bypasses the Unified Buffer
//! Cache (UBC) when file offset, buffer pointer, and transfer length are all
//! multiples of the 16 KiB VM page size. This module provides reusable aligned
//! buffers, vectored `pwritev`/`preadv` loops, and macOS/Linux preallocation
//! helpers without using `unwrap()`/`expect()`.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::File;
use std::io::{self, Write};
use std::ptr::NonNull;

/// Apple Silicon VM page size (16 KiB) required for true `F_NOCACHE` I/O.
pub(super) const IO_ALIGN: usize = 16 * 1024;

/// Maximum iovecs submitted per `pwritev`/`preadv` syscall (well under POSIX
/// `IOV_MAX` = 1024 on macOS/Linux).
#[cfg(unix)]
const MAX_IOV_PER_CALL: usize = 64;

/// Best-effort page-cache bypass and readahead suppression on open handles.
#[cfg(target_os = "macos")]
pub(super) fn configure_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `fd` is owned by `file` for the duration of the call; errors on
    // non-supporting filesystems (e.g. FUSE/NFS) are intentionally ignored.
    unsafe {
        let fd = file.as_raw_fd();
        let _ = libc::fcntl(fd, libc::F_NOCACHE, 1);
        let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub(super) fn configure_nocache(_file: &File) {}

/// Best-effort contiguous disk extent preallocation for the admitted range
/// `[offset, offset + bytes)` that leaves `st_size` unchanged.
///
/// Callers MUST pass only the admitted batch/header bytes (never an uncharged
/// full segment target) so preallocation can never breach `quota_bytes` or
/// `reserve_bytes`.
#[cfg(target_os = "macos")]
pub(super) fn preallocate_segment_range(file: &File, _offset: u64, bytes: u64) {
    use std::os::unix::io::AsRawFd;
    if bytes == 0 {
        return;
    }
    let len = match i64::try_from(bytes) {
        Ok(v) => v,
        Err(_) => return,
    };
    let fd = file.as_raw_fd();
    let mut store = libc::fstore_t {
        fst_flags: libc::F_ALLOCATECONTIG | libc::F_ALLOCATEALL,
        fst_posmode: libc::F_PEOFPOSMODE,
        fst_offset: 0,
        fst_length: len,
        fst_bytesalloc: 0,
    };
    // SAFETY: `store` is a valid POD struct passed to macOS `F_PREALLOCATE`.
    let rc = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &mut store) };
    if rc != 0 {
        store.fst_flags = libc::F_ALLOCATEALL;
        store.fst_bytesalloc = 0;
        let _ = unsafe { libc::fcntl(fd, libc::F_PREALLOCATE, &mut store) };
    }
}

#[cfg(target_os = "linux")]
pub(super) fn preallocate_segment_range(file: &File, offset: u64, bytes: u64) {
    use std::os::unix::io::AsRawFd;
    if bytes == 0 {
        return;
    }
    if let (Ok(off), Ok(len)) = (libc::off_t::try_from(offset), libc::off_t::try_from(bytes)) {
        // SAFETY: `fd` is valid; `FALLOC_FL_KEEP_SIZE` reserves blocks for
        // `[offset, offset + bytes)` without extending `st_size`.
        let _ = unsafe { libc::fallocate(file.as_raw_fd(), libc::FALLOC_FL_KEEP_SIZE, off, len) };
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(super) fn preallocate_segment_range(_file: &File, _offset: u64, _bytes: u64) {}

/// Non-blocking exclusive per-open-file-description lock (`flock(LOCK_EX | LOCK_NB)`
/// on Unix; `LockFileEx` on Windows).
///
/// Because `flock` / `LockFileEx` bind to the open file description/handle rather
/// than the PID, this protects an active segment against eviction by BOTH other
/// processes AND sibling `ColdCacheManager` instances in the same process.
#[cfg(unix)]
pub(super) fn try_lock_segment_exclusive(file: &File) -> bool {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    loop {
        // SAFETY: `fd` is owned by `file` for the duration of the syscall.
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return true;
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return false;
    }
}

#[cfg(windows)]
pub(super) fn try_lock_segment_exclusive(file: &File) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;
    // Lock a single sentinel byte beyond EOF (`u64::MAX - 1`) because Windows
    // `LockFileEx` enforces mandatory byte-range locks; locking offset 0 would
    // fail concurrent readers inspecting the segment header at Page 0.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    overlapped.Anonymous.Anonymous.Offset = u32::MAX - 1;
    overlapped.Anonymous.Anonymous.OffsetHigh = u32::MAX;
    let rc = unsafe {
        LockFileEx(
            file.as_raw_handle() as _,
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            &mut overlapped,
        )
    };
    rc != 0
}

#[cfg(not(any(unix, windows)))]
pub(super) fn try_lock_segment_exclusive(_file: &File) -> bool {
    true
}

/// Release a previously acquired exclusive segment lock.
#[cfg(unix)]
pub(super) fn unlock_segment(file: &File) {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    loop {
        // SAFETY: `fd` is owned by `file` for the duration of the syscall.
        let rc = unsafe { libc::flock(fd, libc::LOCK_UN) };
        if rc == 0 {
            return;
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return;
        }
    }
}

#[cfg(windows)]
pub(super) fn unlock_segment(file: &File) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    overlapped.Anonymous.Anonymous.Offset = u32::MAX - 1;
    overlapped.Anonymous.Anonymous.OffsetHigh = u32::MAX;
    let _ = unsafe { UnlockFileEx(file.as_raw_handle() as _, 0, 1, 0, &mut overlapped) };
}

#[cfg(not(any(unix, windows)))]
pub(super) fn unlock_segment(_file: &File) {}

/// Returns `true` when the open file descriptor still has at least one directory
/// link (`st_nlink > 0` on Unix), guarding against appending into an externally
/// unlinked inode.
#[cfg(unix)]
pub(super) fn file_is_still_linked(file: &File) -> bool {
    rustix::fs::fstat(file).is_ok_and(|st| st.st_nlink > 0)
}

#[cfg(not(unix))]
pub(super) fn file_is_still_linked(_file: &File) -> bool {
    true
}

/// Best-effort hint to drop flushed/read segment pages on Linux (no-op on macOS
/// where `F_NOCACHE` already prevents page-cache insertion).
#[cfg(target_os = "linux")]
pub(super) fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    use std::os::unix::io::AsRawFd;
    if let (Ok(off), Ok(l)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) {
        let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), off, l, libc::POSIX_FADV_DONTNEED) };
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn fadvise_dontneed(_file: &File, _offset: u64, _len: u64) {}

/// Owned, 16 KiB-aligned, 16 KiB-multiple heap buffer.
pub(super) struct AlignedIoBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedIoBuf` exclusively owns its heap allocation and has no
// interior mutability or thread affinity.
unsafe impl Send for AlignedIoBuf {}

impl AlignedIoBuf {
    /// Allocate a zero-initialized buffer of at least `min_bytes`, rounded up
    /// to a non-zero multiple of [`IO_ALIGN`].
    pub(super) fn new(min_bytes: usize) -> io::Result<Self> {
        let len = min_bytes
            .max(IO_ALIGN)
            .checked_next_multiple_of(IO_ALIGN)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "aligned buffer overflow")
            })?;
        let layout = Layout::from_size_align(len, IO_ALIGN)
            .map_err(|e| io::Error::other(format!("aligned buffer layout: {e}")))?;
        // SAFETY: `layout.size() >= IO_ALIGN > 0`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "aligned buffer OOM"))?;
        Ok(Self { ptr, len, layout })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedIoBuf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// Positional read up to `dst.len()` bytes starting at `offset` (returns short
/// count only on EOF).
#[cfg(unix)]
pub(super) fn pread_up_to(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < dst.len() {
        let next_off = offset
            .checked_add(total as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pread offset overflow"))?;
        match file.read_at(&mut dst[total..], next_off) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(windows)]
pub(super) fn pread_up_to(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut total = 0usize;
    while total < dst.len() {
        let next_off = offset
            .checked_add(total as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pread offset overflow"))?;
        match file.seek_read(&mut dst[total..], next_off) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(not(any(unix, windows)))]
pub(super) fn pread_up_to(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    let mut total = 0usize;
    while total < dst.len() {
        match f.read(&mut dst[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// Positional read that fills `dst` completely or returns `UnexpectedEof`.
pub(super) fn pread_exact(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    let got = pread_up_to(file, offset, dst)?;
    if got < dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "short pread at offset {offset}: got {got} < {} bytes",
                dst.len()
            ),
        ));
    }
    Ok(())
}

/// Positional write that writes all of `src` starting at `offset`.
#[cfg(unix)]
pub(super) fn pwrite_all(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < src.len() {
        let next_off = offset
            .checked_add(total as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pwrite offset overflow"))?;
        match file.write_at(&src[total..], next_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "pwrite returned 0 bytes",
                ));
            }
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(super) fn pwrite_all(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut total = 0usize;
    while total < src.len() {
        let next_off = offset
            .checked_add(total as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pwrite offset overflow"))?;
        match file.seek_write(&src[total..], next_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "seek_write returned 0 bytes",
                ));
            }
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub(super) fn pwrite_all(file: &File, offset: u64, src: &[u8]) -> io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(src)
}

/// Vectored positional write (`pwritev`) of all buffers in `bufs` starting at
/// `offset`, handling `EINTR`, `IOV_MAX`, and partial writes.
#[cfg(unix)]
pub(super) fn pwritev_all(file: &File, offset: u64, bufs: &[&[u8]]) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    let mut cur_off = offset;
    let mut buf_idx = 0usize;
    let mut inner_off = 0usize;

    while buf_idx < bufs.len() {
        // Skip empty slices.
        if inner_off >= bufs[buf_idx].len() {
            buf_idx += 1;
            inner_off = 0;
            continue;
        }
        let mut iovs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; MAX_IOV_PER_CALL];
        let mut count = 0usize;
        let mut scan_idx = buf_idx;
        let mut scan_off = inner_off;
        while scan_idx < bufs.len() && count < MAX_IOV_PER_CALL {
            let slice = &bufs[scan_idx][scan_off..];
            if !slice.is_empty() {
                iovs[count] = libc::iovec {
                    iov_base: slice.as_ptr() as *mut libc::c_void,
                    iov_len: slice.len(),
                };
                count += 1;
            }
            scan_idx += 1;
            scan_off = 0;
        }
        let off_t = libc::off_t::try_from(cur_off)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pwritev offset overflow"))?;
        // SAFETY: `iovs[..count]` point to live `bufs` slices for this syscall.
        let written = unsafe { libc::pwritev(fd, iovs.as_ptr(), count as libc::c_int, off_t) };
        if written < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if written == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "pwritev returned 0 bytes",
            ));
        }
        let mut adv = written as usize;
        cur_off = cur_off.checked_add(adv as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "pwritev offset overflow")
        })?;
        while adv > 0 && buf_idx < bufs.len() {
            let rem = bufs[buf_idx].len() - inner_off;
            if adv >= rem {
                adv -= rem;
                buf_idx += 1;
                inner_off = 0;
            } else {
                inner_off += adv;
                adv = 0;
            }
        }
    }
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn pwritev_all(file: &File, offset: u64, bufs: &[&[u8]]) -> io::Result<()> {
    let mut cur_off = offset;
    for buf in bufs {
        pwrite_all(file, cur_off, buf)?;
        cur_off = cur_off.checked_add(buf.len() as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "pwritev offset overflow")
        })?;
    }
    Ok(())
}

/// Vectored positional read (`preadv`) filling every buffer in `bufs` starting
/// at `offset`, handling `EINTR`, `IOV_MAX`, partial reads, and EOF.
#[cfg(unix)]
#[allow(dead_code)]
pub(super) fn preadv_all(file: &File, offset: u64, bufs: &mut [&mut [u8]]) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    let mut cur_off = offset;
    let mut buf_idx = 0usize;
    let mut inner_off = 0usize;

    while buf_idx < bufs.len() {
        if inner_off >= bufs[buf_idx].len() {
            buf_idx += 1;
            inner_off = 0;
            continue;
        }
        let mut iovs = [libc::iovec {
            iov_base: std::ptr::null_mut(),
            iov_len: 0,
        }; MAX_IOV_PER_CALL];
        let mut count = 0usize;
        let mut scan_idx = buf_idx;
        let mut scan_off = inner_off;
        while scan_idx < bufs.len() && count < MAX_IOV_PER_CALL {
            let slice = &mut bufs[scan_idx][scan_off..];
            if !slice.is_empty() {
                iovs[count] = libc::iovec {
                    iov_base: slice.as_mut_ptr() as *mut libc::c_void,
                    iov_len: slice.len(),
                };
                count += 1;
            }
            scan_idx += 1;
            scan_off = 0;
        }
        let off_t = libc::off_t::try_from(cur_off)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "preadv offset overflow"))?;
        // SAFETY: `iovs[..count]` point to disjoint mutable `bufs` slices.
        let got = unsafe { libc::preadv(fd, iovs.as_ptr(), count as libc::c_int, off_t) };
        if got < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if got == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("preadv hit EOF at offset {cur_off}"),
            ));
        }
        let mut adv = got as usize;
        cur_off = cur_off
            .checked_add(adv as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "preadv offset overflow"))?;
        while adv > 0 && buf_idx < bufs.len() {
            let rem = bufs[buf_idx].len() - inner_off;
            if adv >= rem {
                adv -= rem;
                buf_idx += 1;
                inner_off = 0;
            } else {
                inner_off += adv;
                adv = 0;
            }
        }
    }
    Ok(())
}

#[cfg(not(unix))]
#[allow(dead_code)]
pub(super) fn preadv_all(file: &File, offset: u64, bufs: &mut [&mut [u8]]) -> io::Result<()> {
    let mut cur_off = offset;
    for buf in bufs.iter_mut() {
        pread_exact(file, cur_off, buf)?;
        cur_off = cur_off
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "preadv offset overflow"))?;
    }
    Ok(())
}

/// Write `data` to `file` using 16 KiB-aligned bounce chunks for the aligned
/// prefix so per-object `F_NOCACHE` writes avoid UBC bloat while preserving
/// exact `st_size == data.len()`.
#[cfg(target_os = "macos")]
pub(super) fn write_all_aligned_chunks(file: &mut File, data: &[u8]) -> io::Result<()> {
    const CHUNK: usize = 256 * 1024;
    let aligned_prefix = data.len() & !(IO_ALIGN - 1);
    if aligned_prefix > 0 {
        let mut buf = AlignedIoBuf::new(aligned_prefix.min(CHUNK))?;
        let mut off = 0usize;
        while off < aligned_prefix {
            let take = (aligned_prefix - off).min(buf.len());
            buf.as_mut_slice()[..take].copy_from_slice(&data[off..off + take]);
            file.write_all(&buf.as_slice()[..take])?;
            off += take;
        }
    }
    if aligned_prefix < data.len() {
        file.write_all(&data[aligned_prefix..])?;
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub(super) fn write_all_aligned_chunks(file: &mut File, data: &[u8]) -> io::Result<()> {
    file.write_all(data)
}

/// Bounded read of `file` (at most `max_bytes`; returns `Ok(None)` if longer)
/// using 16 KiB-aligned `AlignedIoBuf` chunks on macOS so `F_NOCACHE` per-object
/// loads keep aligned I/O without ever allocating past `max_bytes + 1`.
pub(super) fn read_bounded_aligned<F>(
    file: &File,
    max_bytes: u64,
    mut before_chunk: F,
) -> io::Result<Option<Vec<u8>>>
where
    F: FnMut() -> io::Result<()>,
{
    const MAX_CHUNK: usize = 256 * 1024;
    let limit = max_bytes.saturating_add(1);
    let buf_bytes = usize::try_from(limit)
        .unwrap_or(MAX_CHUNK)
        .clamp(IO_ALIGN, MAX_CHUNK);
    let mut aligned = AlignedIoBuf::new(buf_bytes)?;
    let mut out = Vec::new();
    let mut offset = 0u64;

    loop {
        before_chunk()?;
        let remaining_cap = limit.saturating_sub(out.len() as u64);
        if remaining_cap == 0 {
            return Ok(None);
        }
        let req_len = usize::try_from(remaining_cap)
            .unwrap_or(aligned.len())
            .min(aligned.len())
            .next_multiple_of(IO_ALIGN)
            .min(aligned.len());
        let got = pread_up_to(file, offset, &mut aligned.as_mut_slice()[..req_len])?;
        if got == 0 {
            break;
        }
        let keep = got.min(usize::try_from(remaining_cap).unwrap_or(got));
        out.extend_from_slice(&aligned.as_slice()[..keep]);
        if out.len() as u64 > max_bytes {
            return Ok(None);
        }
        offset = offset
            .checked_add(got as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read offset overflow"))?;
        if got < req_len {
            break;
        }
    }
    Ok(Some(out))
}
