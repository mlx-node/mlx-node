use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Upper bound on a single inference trace file before truncating in place so
/// long verbose tracing runs cannot grow unboundedly on disk. Matches
/// `kMaxTraceFileBytes` in `crates/mlx-sys/src/common/mlx_common.h`.
const MAX_TRACE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const TRACE_BUFFER_CAPACITY: usize = 8 * 1024;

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
    let file = OpenOptions::new().create(true).append(true).open(path)?;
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
    let file = OpenOptions::new().create(true).write(true).open(path)?;
    let locked = file.lock().is_ok();
    let result = if file.metadata().is_ok_and(|meta| meta.len() >= max_bytes) {
        file.set_len(0)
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
    Abort,
}

fn prepare_locked_file(file: &File, path: &Path, max_bytes: u64) -> PrepOutcome {
    let Ok(meta) = file.metadata() else {
        return PrepOutcome::Ready;
    };
    if is_unlinked(&meta) {
        return PrepOutcome::Reopen;
    }
    if max_bytes > 0 && meta.len() >= max_bytes {
        if !is_same_file(&meta, path) {
            // `path` was externally renamed/replaced: leave both the archived
            // inode and the replacement file untouched, and reopen `path`.
            return PrepOutcome::Reopen;
        }
        #[cfg(unix)]
        {
            // Truncate the locked open fd in place (`ftruncate`): serialized
            // under `flock` with C++ `mlx_trace_native_error`, preserves the
            // inode, and can never truncate a replacement file at `path`.
            return if file.set_len(0).is_ok() {
                PrepOutcome::Ready
            } else {
                PrepOutcome::Abort
            };
        }
        #[cfg(not(unix))]
        {
            return PrepOutcome::TruncateAndReopen;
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
            // on Windows) across size check, in-place truncation, and flush so
            // concurrent Rust and C++ writers cannot race rotation and erase a
            // freshly written `native_error` line.
            let guard = LockedWriter::lock(writer);
            let outcome = prepare_locked_file(guard.writer.get_ref(), path, max_bytes);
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
            PrepOutcome::Ready | PrepOutcome::Abort => return,
            PrepOutcome::Reopen => continue,
            #[cfg(not(unix))]
            PrepOutcome::TruncateAndReopen => {
                if truncate_non_unix_if_oversized(path, max_bytes).is_err() {
                    return;
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn file_len(file: &File) -> u64 {
        file.metadata().map(|meta| meta.len()).unwrap_or(0)
    }

    fn temp_trace_path(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "mlx-inference-trace-{name}-{}-{nanos}.log",
            std::process::id()
        ))
    }

    #[test]
    fn persistent_sink_flushes_each_line_immediately() {
        let path = temp_trace_path("flush");
        let mut slot = None;

        write_line_to_slot(
            &mut slot,
            &path,
            MAX_TRACE_FILE_BYTES,
            format_args!("first=1"),
        );
        assert!(slot.is_some());
        assert_eq!(fs::read_to_string(&path).unwrap(), "first=1\n");

        write_line_to_slot(
            &mut slot,
            &path,
            MAX_TRACE_FILE_BYTES,
            format_args!("second={}", 2),
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "first=1\nsecond=2\n");
        assert_eq!(
            file_len(slot.as_ref().unwrap().get_ref()),
            "first=1\nsecond=2\n".len() as u64
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn persistent_sink_truncates_once_size_cap_is_reached() {
        let path = temp_trace_path("rotate");
        let mut slot = None;
        let max_bytes = 20;

        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("0123456789"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "0123456789\n");

        // Still under cap (11 < 20): appends normally.
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("abcdefghij"));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "0123456789\nabcdefghij\n"
        );

        // Now at 22 >= 20: next write truncates before writing.
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("after_rotate"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "after_rotate\n");
        assert_eq!(
            file_len(slot.as_ref().unwrap().get_ref()),
            "after_rotate\n".len() as u64
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn initial_open_rotates_preexisting_oversized_file() {
        let path = temp_trace_path("preexisting");
        fs::write(&path, "x".repeat(64)).unwrap();

        let mut slot = None;
        write_line_to_slot(&mut slot, &path, 32, format_args!("fresh_line"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "fresh_line\n");
        assert_eq!(
            file_len(slot.as_ref().unwrap().get_ref()),
            "fresh_line\n".len() as u64
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn persistent_sink_accounts_for_external_appends_before_rotating() {
        let path = temp_trace_path("external-append");
        let mut slot = None;
        let max_bytes = 32;

        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("rust=1"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "rust=1\n");

        // Simulate C++ `mlx_trace_native_error` appending directly to the same
        // path while Rust's persistent fd stays open.
        {
            let mut ext = OpenOptions::new().append(true).open(&path).unwrap();
            writeln!(ext, "native_error context=eval detail=\"oom\"").unwrap();
        }
        assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

        // Rust's fstat check sees the true on-disk size and truncates before writing.
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("after_cpp"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "after_cpp\n");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn persistent_sink_preserves_lines_after_external_in_place_truncation() {
        let path = temp_trace_path("external-trunc");
        let mut slot = None;
        let max_bytes = 40;

        write_line_to_slot(
            &mut slot,
            &path,
            max_bytes,
            format_args!("{}", "a".repeat(30)),
        );
        assert_eq!(fs::metadata(&path).unwrap().len(), 31);

        // Simulate C++ truncating in place (O_TRUNC) and writing a native_error line.
        {
            let mut trunc = OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            writeln!(trunc, "native_error context=eval detail=\"x\"").unwrap();
        }

        // Rust's open O_APPEND fd sees the post-truncation length (39 < 40) and
        // appends without wiping the freshly written native_error line.
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("rust_after"));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "native_error context=eval detail=\"x\"\nrust_after\n"
        );

        let _ = fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn persistent_sink_reopens_after_external_unlink_without_truncating_replacement() {
        let path = temp_trace_path("unlink-replace");
        let mut slot = None;
        let max_bytes = 20;

        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("0123456789"));
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("abcdefghij"));
        assert_eq!(fs::metadata(&path).unwrap().len(), 22);

        // Unlink the old file and create a smaller replacement at `path`.
        fs::remove_file(&path).unwrap();
        fs::write(&path, "new_file\n").unwrap();

        // Rust detects the unlinked fd (`nlink == 0`), reopens `path`, and
        // appends without truncating the smaller replacement file.
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("after_unlink"));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "new_file\nafter_unlink\n"
        );

        let _ = fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn persistent_sink_reopens_after_external_rename_without_truncating_either_file() {
        let path = temp_trace_path("rename-replace");
        let archived = temp_trace_path("rename-archived");
        let mut slot = None;
        let max_bytes = 20;

        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("0123456789"));
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("abcdefghij"));
        assert_eq!(fs::metadata(&path).unwrap().len(), 22);

        // Rename the oversized file away and create a smaller replacement at `path`.
        fs::rename(&path, &archived).unwrap();
        fs::write(&path, "replacement\n").unwrap();

        // Rust detects `!is_same_file`, leaves BOTH the archived file and the
        // replacement file un-truncated, reopens `path`, and appends.
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("after_rename"));
        assert_eq!(
            fs::read_to_string(&archived).unwrap(),
            "0123456789\nabcdefghij\n"
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "replacement\nafter_rename\n"
        );

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&archived);
    }

    #[cfg(unix)]
    #[test]
    fn flock_serializes_concurrent_truncation_preserving_external_native_error() {
        let path = temp_trace_path("concurrent-flock");
        let mut slot = None;
        let max_bytes = 20;

        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("0123456789"));
        write_line_to_slot(&mut slot, &path, max_bytes, format_args!("abcdefghij"));
        assert_eq!(fs::metadata(&path).unwrap().len(), 22);

        // Simulate C++ `mlx_trace_native_error` holding `flock(LOCK_EX)` on an
        // independent append handle before Rust runs its next write.
        let mut ext = OpenOptions::new().append(true).open(&path).unwrap();
        ext.lock().unwrap();

        let rust_path = path.clone();
        let handle = std::thread::spawn(move || {
            write_line_to_slot(&mut slot, &rust_path, max_bytes, format_args!("rust_after"));
        });

        // Give the Rust thread time to block on `file.lock()`.
        std::thread::sleep(std::time::Duration::from_millis(25));

        // C++ checks size (>= 20), truncates its locked fd in place, writes its
        // fresh `native_error` line (< 20 bytes), and releases `flock`.
        assert!(ext.metadata().unwrap().len() >= max_bytes);
        ext.set_len(0).unwrap();
        writeln!(ext, "native_error").unwrap();
        ext.flush().unwrap();
        ext.unlock().unwrap();

        handle.join().unwrap();

        // Once Rust acquires `flock`, it sees the post-truncation length (13 < 20)
        // and appends without erasing C++'s freshly written line.
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "native_error\nrust_after\n"
        );

        let _ = fs::remove_file(&path);
    }
}
