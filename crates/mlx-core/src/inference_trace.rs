use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Upper bound on a single inference trace file before truncating in place so
/// long verbose tracing runs cannot grow unboundedly on disk. Matches
/// `kMaxTraceFileBytes` in `crates/mlx-sys/src/common/mlx_common.h`.
pub const MAX_TRACE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const TRACE_BUFFER_CAPACITY: usize = 8 * 1024;
const NATIVE_ERROR_PREFIX: &[u8] = b"native_error context=";
/// Cap on `native_error` records retained across in-place trace rotation so
/// verbose `[MLX_TRACE]` truncation cannot erase class-(b) signals while
/// repeated native errors stay strictly bounded on disk.
pub const MAX_PRESERVED_NATIVE_ERROR_LINES: usize = 20;
pub const MAX_PRESERVED_NATIVE_ERROR_BYTES: usize = 64 * 1024;
pub const ROTATE_SCAN_CHUNK_BYTES: usize = 64 * 1024;

static TRACE_WRITER: Mutex<Option<BufWriter<File>>> = Mutex::new(None);

pub(crate) fn enabled() -> bool {
    trace_file().is_some()
}

pub fn env_flag_value_enabled(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub(crate) fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| env_flag_value_enabled(&value))
}

pub fn env_flag_value_or_default(value: Option<&str>, default_when_unset: bool) -> bool {
    value
        .map(env_flag_value_enabled)
        .unwrap_or(default_when_unset)
}

pub(crate) fn env_flag_enabled_or_default(name: &str, default_when_unset: bool) -> bool {
    std::env::var(name)
        .map(|value| env_flag_value_or_default(Some(&value), default_when_unset))
        .unwrap_or(default_when_unset)
}

fn trace_file() -> Option<&'static str> {
    static TRACE_FILE: OnceLock<Option<String>> = OnceLock::new();
    TRACE_FILE
        .get_or_init(|| {
            if !env_flag_enabled("MLX_INFERENCE_TRACE") {
                return None;
            }
            std::env::var("MLX_INFERENCE_TRACE_FILE")
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        })
        .as_deref()
}

fn open_trace_writer(path: &Path) -> std::io::Result<BufWriter<File>> {
    // Only request read access when `path` does not exist yet or is a regular
    // file. Opening a FIFO/pipe with O_RDWR would keep its read end open inside
    // our persistent handle even after an external reader disconnects.
    let should_open_read = match std::fs::metadata(path) {
        Ok(meta) => meta.is_file(),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    };
    let file = if should_open_read {
        OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(path)
            .or_else(|_| OpenOptions::new().create(true).append(true).open(path))?
    } else {
        OpenOptions::new().create(true).append(true).open(path)?
    };
    Ok(BufWriter::with_capacity(TRACE_BUFFER_CAPACITY, file))
}

struct LockedWriter<'a> {
    writer: &'a mut BufWriter<File>,
    locked: bool,
}

impl<'a> LockedWriter<'a> {
    fn lock(writer: &'a mut BufWriter<File>) -> Self {
        let locked = writer.get_ref().lock().is_ok();
        Self { writer, locked }
    }
}

impl Drop for LockedWriter<'_> {
    fn drop(&mut self) {
        if self.locked {
            let _ = self.writer.get_ref().unlock();
        }
    }
}

/// Exact grammar of `mlx_trace_native_error`:
/// `^native_error context=(\S+) detail="([^"]*)"$`.
/// Matches `parseNativeErrorLine` in `packages/desktop/src/main/supervisor/trace.ts`
/// so routine `[MLX_TRACE]` lines mentioning `error=` or `native_error` mid-line
/// are discarded during rotation.
fn is_native_error_line(line: &[u8]) -> bool {
    let Some(rest) = line.strip_prefix(NATIVE_ERROR_PREFIX) else {
        return false;
    };
    let Some(sep) = rest.iter().position(|&b| b == b' ') else {
        return false;
    };
    let context = &rest[..sep];
    if context.is_empty() || context.iter().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    let Some(detail_with_quote) = rest[sep..].strip_prefix(b" detail=\"") else {
        return false;
    };
    let Some(detail) = detail_with_quote.strip_suffix(b"\"") else {
        return false;
    };
    !detail.contains(&b'"')
}

/// Stream-scan the locked trace file from offset 0 in fixed chunks, collecting
/// up to `max_lines` / `max_bytes` earliest `native_error` lines with bounded
/// memory regardless of line length. Propagates seek/read I/O errors so callers
/// never truncate destructively when preservation scanning fails.
fn collect_preserved_native_errors(
    file: &File,
    max_lines: usize,
    max_bytes: usize,
) -> std::io::Result<Vec<u8>> {
    if max_lines == 0 || max_bytes == 0 {
        return Ok(Vec::new());
    }
    (&*file).seek(SeekFrom::Start(0))?;

    let mut preserved = Vec::new();
    let mut preserved_lines = 0usize;
    let mut current_line = Vec::new();
    let mut skipping_line = false;
    let mut buf = vec![0u8; ROTATE_SCAN_CHUNK_BYTES];

    loop {
        let n = match (&*file).read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };

        let mut pos = 0;
        while pos < n {
            let slice = &buf[pos..n];
            if skipping_line {
                if let Some(nl) = memchr::memchr(b'\n', slice) {
                    pos += nl + 1;
                    skipping_line = false;
                    current_line.clear();
                } else {
                    break;
                }
                continue;
            }

            let (segment, ended_with_nl) = match memchr::memchr(b'\n', slice) {
                Some(nl) => (&slice[..nl], true),
                None => (slice, false),
            };
            pos += segment.len() + usize::from(ended_with_nl);

            // Bound per-line buffering to remaining byte budget (+1 for optional
            // trailing `\r` stripped before storing with `\n`).
            let max_raw_line = max_bytes.saturating_sub(preserved.len());
            if current_line.len().saturating_add(segment.len()) > max_raw_line {
                current_line.clear();
                if !ended_with_nl {
                    skipping_line = true;
                }
                continue;
            }

            // Incremental prefix check: skip non-`native_error` lines without
            // copying them into `current_line`.
            let cur_len = current_line.len();
            if cur_len < NATIVE_ERROR_PREFIX.len() {
                let check_len = (NATIVE_ERROR_PREFIX.len() - cur_len).min(segment.len());
                if segment[..check_len] != NATIVE_ERROR_PREFIX[cur_len..cur_len + check_len] {
                    current_line.clear();
                    if !ended_with_nl {
                        skipping_line = true;
                    }
                    continue;
                }
            }

            current_line.extend_from_slice(segment);

            if ended_with_nl {
                let trimmed = current_line.strip_suffix(b"\r").unwrap_or(&current_line);
                if is_native_error_line(trimmed) && preserved.len() + trimmed.len() < max_bytes {
                    preserved.extend_from_slice(trimmed);
                    preserved.push(b'\n');
                    preserved_lines += 1;
                    if preserved_lines >= max_lines || preserved.len() >= max_bytes {
                        return Ok(preserved);
                    }
                }
                current_line.clear();
            }
        }
    }

    Ok(preserved)
}

fn truncate_locked_file_preserving_native_errors(file: &File) -> std::io::Result<()> {
    // Only truncate once preservation scanning succeeds completely. If seeking
    // or reading fails (for example on a write-only fallback handle with
    // `EBADF`), abort rotation and leave existing contents intact.
    let preserved = collect_preserved_native_errors(
        file,
        MAX_PRESERVED_NATIVE_ERROR_LINES,
        MAX_PRESERVED_NATIVE_ERROR_BYTES,
    )?;
    file.set_len(0)?;
    if !preserved.is_empty() {
        // On non-O_APPEND handles (Windows truncation handle), `set_len(0)` does
        // not reset the file pointer; seek back to 0 so preserved records are
        // written at byte 0 rather than after a zero-filled hole.
        (&*file).seek(SeekFrom::Start(0))?;
        (&*file).write_all(&preserved)?;
    }
    Ok(())
}

#[cfg(unix)]
fn is_unlinked(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.nlink() == 0
}

#[cfg(not(unix))]
fn is_unlinked(_meta: &std::fs::Metadata) -> bool {
    false
}

#[cfg(unix)]
fn is_same_file(meta: &std::fs::Metadata, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .is_ok_and(|path_meta| meta.dev() == path_meta.dev() && meta.ino() == path_meta.ino())
}

#[cfg(not(unix))]
fn is_same_file(_meta: &std::fs::Metadata, _path: &Path) -> bool {
    true
}

#[cfg(not(unix))]
fn truncate_non_unix_if_oversized(path: &Path, max_bytes: u64) -> std::io::Result<()> {
    // Open read+write without a write-only fallback: if the file cannot be
    // scanned to preserve `native_error` lines, fail before truncating.
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    let locked = file.lock().is_ok();
    let result = if file
        .metadata()
        .is_ok_and(|meta| meta.is_file() && meta.len() >= max_bytes)
    {
        truncate_locked_file_preserving_native_errors(&file)
    } else {
        Ok(())
    };
    if locked {
        let _ = file.unlock();
    }
    result
}

enum PrepOutcome {
    Ready,
    Reopen,
    #[cfg(not(unix))]
    TruncateAndReopen,
    #[cfg(unix)]
    Abort,
}

fn prepare_locked_file(
    file: &File,
    path: &Path,
    max_bytes: u64,
    #[cfg(not(unix))] already_rotated: bool,
) -> PrepOutcome {
    let Ok(meta) = file.metadata() else {
        return PrepOutcome::Ready;
    };
    if is_unlinked(&meta) {
        return PrepOutcome::Reopen;
    }
    if max_bytes > 0 && meta.is_file() && meta.len() >= max_bytes {
        if !is_same_file(&meta, path) {
            // `path` was externally renamed/replaced: leave both the archived
            // inode and the replacement file untouched, and reopen `path`.
            return PrepOutcome::Reopen;
        }
        #[cfg(unix)]
        {
            // Truncate the locked open fd in place (`ftruncate`) while
            // preserving bounded `native_error` lines: serialized under `flock`
            // with C++ `mlx_trace_native_error`, preserves the inode, and can
            // never truncate a replacement file at `path`.
            return if truncate_locked_file_preserving_native_errors(file).is_ok() {
                PrepOutcome::Ready
            } else {
                PrepOutcome::Abort
            };
        }
        #[cfg(not(unix))]
        {
            return if already_rotated {
                PrepOutcome::Ready
            } else {
                PrepOutcome::TruncateAndReopen
            };
        }
    }
    PrepOutcome::Ready
}

fn write_line_to_slot(
    slot: &mut Option<BufWriter<File>>,
    path: &Path,
    max_bytes: u64,
    args: std::fmt::Arguments<'_>,
) {
    #[cfg(not(unix))]
    let mut rotated = false;

    for _attempt in 0..2 {
        if slot.is_none() {
            let Ok(writer) = open_trace_writer(path) else {
                return;
            };
            *slot = Some(writer);
        }

        let Some(writer) = slot.as_mut() else {
            return;
        };

        let (outcome, write_failed) = {
            // Hold an exclusive advisory file lock (`flock` on Unix, `LockFileEx`
            // on Windows) across size check, in-place rotation, and flush so
            // concurrent Rust and C++ writers cannot race rotation and erase a
            // freshly written `native_error` line.
            let guard = LockedWriter::lock(writer);
            let outcome = prepare_locked_file(
                guard.writer.get_ref(),
                path,
                max_bytes,
                #[cfg(not(unix))]
                rotated,
            );
            if matches!(outcome, PrepOutcome::Ready) {
                // Format the whole line into the BufWriter and flush once so each
                // line is a single write syscall on the persistent fd (no per-line
                // open/close) and remains immediately visible to readers.
                let failed = writeln!(guard.writer, "{args}")
                    .and_then(|()| guard.writer.flush())
                    .is_err();
                (outcome, failed)
            } else {
                (outcome, false)
            }
        };

        if matches!(outcome, PrepOutcome::Ready) {
            if write_failed {
                *slot = None;
            }
            return;
        }

        // Lock has been released; drop the handle before reopening or truncating.
        *slot = None;
        match outcome {
            PrepOutcome::Ready => return,
            #[cfg(unix)]
            PrepOutcome::Abort => return,
            PrepOutcome::Reopen => continue,
            #[cfg(not(unix))]
            PrepOutcome::TruncateAndReopen => {
                if truncate_non_unix_if_oversized(path, max_bytes).is_err() {
                    return;
                }
                rotated = true;
            }
        }
    }
}

pub(crate) fn write(args: std::fmt::Arguments<'_>) {
    let Some(path) = trace_file() else {
        return;
    };
    let mut guard = TRACE_WRITER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    write_line_to_slot(&mut guard, Path::new(path), MAX_TRACE_FILE_BYTES, args);
}

pub(crate) fn elapsed_ms(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct TestTraceSink {
    slot: Option<BufWriter<File>>,
}

#[cfg(feature = "test-hooks")]
impl TestTraceSink {
    pub fn new() -> Self {
        Self { slot: None }
    }

    /// Construct a sink backed by a write-only append handle (no `read(true)`),
    /// matching the write-only fallback path so Unix tests can verify rotation
    /// aborts safely instead of truncating when scanning returns `EBADF`.
    #[cfg(unix)]
    pub fn from_write_only(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            slot: Some(BufWriter::with_capacity(TRACE_BUFFER_CAPACITY, file)),
        })
    }

    pub fn try_truncate_preserving_native_errors(file: &File) -> std::io::Result<()> {
        truncate_locked_file_preserving_native_errors(file)
    }

    pub fn write_line(&mut self, path: &Path, max_bytes: u64, args: std::fmt::Arguments<'_>) {
        write_line_to_slot(&mut self.slot, path, max_bytes, args);
    }

    pub fn is_open(&self) -> bool {
        self.slot.is_some()
    }

    pub fn file_len(&self) -> Option<u64> {
        self.slot
            .as_ref()
            .and_then(|writer| writer.get_ref().metadata().ok().map(|meta| meta.len()))
    }

    #[cfg(unix)]
    pub fn raw_fd(&self) -> Option<std::os::unix::io::RawFd> {
        use std::os::unix::io::AsRawFd;
        self.slot
            .as_ref()
            .map(|writer| writer.get_ref().as_raw_fd())
    }
}

#[cfg(feature = "test-hooks")]
impl Default for TestTraceSink {
    fn default() -> Self {
        Self::new()
    }
}
