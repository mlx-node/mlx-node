use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_core::inference_trace::{
    MAX_PRESERVED_NATIVE_ERROR_BYTES, MAX_PRESERVED_NATIVE_ERROR_LINES, MAX_TRACE_FILE_BYTES,
    ROTATE_SCAN_CHUNK_BYTES, TestTraceSink, env_flag_value_enabled, env_flag_value_or_default,
};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn temp_trace_path(name: &str) -> PathBuf {
    let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "mlx-inference-trace-{name}-{}-{nanos}-{seq}.log",
        std::process::id()
    ))
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct EnvGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: callers hold `ENV_LOCK` for the lifetime of this guard.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, prev }
    }

    fn unset(key: &'static str) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: callers hold `ENV_LOCK` for the lifetime of this guard.
        unsafe {
            std::env::remove_var(key);
        }
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: see `EnvGuard::set`.
        unsafe {
            match self.prev.take() {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

struct FailNextNativeGuard;

impl FailNextNativeGuard {
    fn arm(message: &str) -> Self {
        let cstr = CString::new(message).expect("fault message has no interior NUL");
        unsafe {
            mlx_sys::mlx_test_fail_next_native_call(cstr.as_ptr());
        }
        Self
    }
}

impl Drop for FailNextNativeGuard {
    fn drop(&mut self) {
        unsafe {
            mlx_sys::mlx_test_fail_next_native_call(std::ptr::null());
        }
    }
}

#[test]
fn env_flag_value_enabled_accepts_only_explicit_truthy_values() {
    for value in ["1", "true", "TRUE", " yes ", "On"] {
        assert!(env_flag_value_enabled(value), "{value:?} should enable");
    }

    for value in ["", "0", "false", "no", "off", "abc", "enabled", "2"] {
        assert!(
            !env_flag_value_enabled(value),
            "{value:?} should not enable"
        );
    }
}

#[test]
fn env_flag_value_or_default_uses_default_only_when_unset() {
    assert!(env_flag_value_or_default(None, true));
    assert!(!env_flag_value_or_default(None, false));
    assert!(env_flag_value_or_default(Some("on"), false));
    assert!(!env_flag_value_or_default(Some("abc"), true));
}

#[test]
fn persistent_sink_flushes_each_line_immediately() {
    let path = temp_trace_path("flush");
    let mut sink = TestTraceSink::new();

    sink.write_line(&path, MAX_TRACE_FILE_BYTES, format_args!("first=1"));
    assert!(sink.is_open());
    assert_eq!(fs::read_to_string(&path).unwrap(), "first=1\n");

    sink.write_line(&path, MAX_TRACE_FILE_BYTES, format_args!("second={}", 2));
    assert_eq!(fs::read_to_string(&path).unwrap(), "first=1\nsecond=2\n");
    assert_eq!(sink.file_len(), Some("first=1\nsecond=2\n".len() as u64));

    let _ = fs::remove_file(&path);
}

#[test]
fn persistent_sink_truncates_once_size_cap_is_reached() {
    let path = temp_trace_path("rotate");
    let mut sink = TestTraceSink::new();
    let max_bytes = 20;

    sink.write_line(&path, max_bytes, format_args!("0123456789"));
    assert_eq!(fs::read_to_string(&path).unwrap(), "0123456789\n");

    // Still under cap (11 < 20): appends normally.
    sink.write_line(&path, max_bytes, format_args!("abcdefghij"));
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "0123456789\nabcdefghij\n"
    );

    // Now at 22 >= 20: next write truncates before writing.
    sink.write_line(&path, max_bytes, format_args!("after_rotate"));
    assert_eq!(fs::read_to_string(&path).unwrap(), "after_rotate\n");
    assert_eq!(sink.file_len(), Some("after_rotate\n".len() as u64));

    let _ = fs::remove_file(&path);
}

#[test]
fn initial_open_rotates_preexisting_oversized_file() {
    let path = temp_trace_path("preexisting");
    fs::write(&path, "x".repeat(64)).unwrap();

    let mut sink = TestTraceSink::new();
    sink.write_line(&path, 32, format_args!("fresh_line"));
    assert_eq!(fs::read_to_string(&path).unwrap(), "fresh_line\n");
    assert_eq!(sink.file_len(), Some("fresh_line\n".len() as u64));

    let _ = fs::remove_file(&path);
}

#[test]
fn persistent_sink_accounts_for_external_appends_before_rotating() {
    let path = temp_trace_path("external-append");
    let mut sink = TestTraceSink::new();
    let max_bytes = 32;

    sink.write_line(&path, max_bytes, format_args!("rust=1"));
    assert_eq!(fs::read_to_string(&path).unwrap(), "rust=1\n");

    // Simulate another writer appending ordinary trace lines directly to the
    // same path while Rust's persistent fd stays open.
    {
        let mut ext = OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(ext, "[MLX_TRACE] external_writer=1 payload=0123456789").unwrap();
    }
    assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

    // Rust's fstat check sees the true on-disk size and truncates before writing.
    sink.write_line(&path, max_bytes, format_args!("after_ext"));
    assert_eq!(fs::read_to_string(&path).unwrap(), "after_ext\n");

    let _ = fs::remove_file(&path);
}

#[test]
fn rotation_preserves_native_error_that_pushes_file_over_cap() {
    let path = temp_trace_path("preserve-native-error-crossing-cap");
    let mut sink = TestTraceSink::new();
    let max_bytes = 128;

    // Fill close to cap with routine Rust trace lines.
    sink.write_line(
        &path,
        max_bytes,
        format_args!("[MLX_TRACE] prefill {}", "a".repeat(80)),
    );
    assert!(fs::metadata(&path).unwrap().len() < max_bytes);

    // C++ `mlx_trace_native_error` appends a `native_error` record that pushes
    // the file over `max_bytes`.
    let native_err = "native_error context=array_eval detail=\"[metal::malloc] out of memory\"";
    {
        let mut ext = OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(ext, "{native_err}").unwrap();
    }
    assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

    // The very next Rust trace write rotates the oversized file, dropping the
    // old `[MLX_TRACE]` line while preserving the `native_error` record.
    sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] after_rotate=1"));
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        format!("{native_err}\n[MLX_TRACE] after_rotate=1\n")
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn rotation_preserves_matching_native_errors_and_drops_firehose_and_false_positives() {
    let path = temp_trace_path("preserve-selective");
    let mut sink = TestTraceSink::new();
    let max_bytes = 256;

    let valid_1 = "native_error context=array_eval detail=\"模型 failed\"";
    let valid_2 = "native_error context=paged_attention_forward detail=\"\"";
    fs::write(
        &path,
        format!(
            "[MLX_TRACE] gemma4 fallback error=shape mismatch\n\
             [MLX_TRACE] note native_error context=eval detail=\"fake\"\n\
             {valid_1}\n\
             native_error context=eval detail=\"bad\" trailing\n\
             native_error context=eval\n\
             native_error context=a\tb detail=\"ws\"\n\
             {valid_2}\r\n\
             [MLX_TRACE] filler={}\n",
            "z".repeat(200)
        ),
    )
    .unwrap();
    assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

    sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] post_rotate=1"));
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        format!("{valid_1}\n{valid_2}\n[MLX_TRACE] post_rotate=1\n")
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn rotation_caps_preserved_native_errors_by_line_count() {
    let path = temp_trace_path("preserve-line-cap");
    let mut sink = TestTraceSink::new();
    let max_bytes = 256;

    let total = MAX_PRESERVED_NATIVE_ERROR_LINES + 10;
    let mut initial = String::new();
    for i in 0..total {
        initial.push_str(&format!("native_error context=eval detail=\"err_{i}\"\n"));
    }
    fs::write(&path, &initial).unwrap();

    sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] post_cap=1"));
    let content = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = content.lines().collect();

    assert_eq!(lines.len(), MAX_PRESERVED_NATIVE_ERROR_LINES + 1);
    for (i, line) in lines
        .iter()
        .take(MAX_PRESERVED_NATIVE_ERROR_LINES)
        .enumerate()
    {
        assert_eq!(
            *line,
            format!("native_error context=eval detail=\"err_{i}\"")
        );
    }
    assert_eq!(lines.last(), Some(&"[MLX_TRACE] post_cap=1"));

    let _ = fs::remove_file(&path);
}

#[test]
fn rotation_caps_preserved_native_errors_by_byte_budget() {
    let path = temp_trace_path("preserve-byte-cap");
    let mut sink = TestTraceSink::new();
    let max_bytes = (MAX_PRESERVED_NATIVE_ERROR_BYTES as u64) * 2;

    // 10 lines of ~10 KiB each (~100 KiB total > 64 KiB byte cap, well under 20 line cap).
    let payload = "x".repeat(10 * 1024);
    let mut initial = String::new();
    for i in 0..10 {
        initial.push_str(&format!(
            "native_error context=eval_{i} detail=\"{payload}\"\n"
        ));
    }
    initial.push_str(&format!("[MLX_TRACE] pad={}\n", "p".repeat(64 * 1024)));
    fs::write(&path, &initial).unwrap();
    assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

    sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] post_bytes=1"));
    let content = fs::read_to_string(&path).unwrap();
    let preserved_part = content
        .strip_suffix("[MLX_TRACE] post_bytes=1\n")
        .expect("new Rust line should follow preserved native_error lines");

    assert!(!preserved_part.is_empty());
    assert!(preserved_part.len() <= MAX_PRESERVED_NATIVE_ERROR_BYTES);
    assert!(preserved_part.contains("context=eval_0"));
    assert!(!preserved_part.contains("context=eval_9"));

    let _ = fs::remove_file(&path);
}

#[test]
fn rotation_preserves_native_error_spanning_scan_chunk_boundary() {
    let path = temp_trace_path("preserve-chunk-boundary");
    let mut sink = TestTraceSink::new();
    let max_bytes = (ROTATE_SCAN_CHUNK_BYTES as u64) + 16;

    // Place a `native_error` line so its prefix ("native_error context=") is
    // split directly across the `ROTATE_SCAN_CHUNK_BYTES` chunk read boundary.
    let prefix_pad = ROTATE_SCAN_CHUNK_BYTES - 10;
    let mut initial = format!("{}\n", "a".repeat(prefix_pad - 1));
    assert_eq!(initial.len(), prefix_pad);
    let split_error = "native_error context=array_eval detail=\"split across chunk\"";
    initial.push_str(split_error);
    initial.push('\n');
    fs::write(&path, &initial).unwrap();
    assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

    sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] after_chunk=1"));
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        format!("{split_error}\n[MLX_TRACE] after_chunk=1\n")
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn rotation_handles_oversized_line_without_newlines_before_native_error() {
    let path = temp_trace_path("preserve-after-huge-line");
    let mut sink = TestTraceSink::new();
    let max_bytes = (ROTATE_SCAN_CHUNK_BYTES as u64) + 1024;

    let huge_line = "b".repeat(ROTATE_SCAN_CHUNK_BYTES + 4096);
    let native_err = "native_error context=eval detail=\"after huge line\"";
    fs::write(&path, format!("{huge_line}\n{native_err}\n")).unwrap();

    sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] after_huge=1"));
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        format!("{native_err}\n[MLX_TRACE] after_huge=1\n")
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn persistent_sink_preserves_lines_after_external_in_place_truncation() {
    let path = temp_trace_path("external-trunc");
    let mut sink = TestTraceSink::new();
    let max_bytes = 40;

    sink.write_line(&path, max_bytes, format_args!("{}", "a".repeat(30)));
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
    sink.write_line(&path, max_bytes, format_args!("rust_after"));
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
    let mut sink = TestTraceSink::new();
    let max_bytes = 20;

    sink.write_line(&path, max_bytes, format_args!("0123456789"));
    sink.write_line(&path, max_bytes, format_args!("abcdefghij"));
    assert_eq!(fs::metadata(&path).unwrap().len(), 22);

    // Unlink the old file and create a smaller replacement at `path`.
    fs::remove_file(&path).unwrap();
    fs::write(&path, "new_file\n").unwrap();

    // Rust detects the unlinked fd (`nlink == 0`), reopens `path`, and
    // appends without truncating the smaller replacement file.
    sink.write_line(&path, max_bytes, format_args!("after_unlink"));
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
    let mut sink = TestTraceSink::new();
    let max_bytes = 20;

    sink.write_line(&path, max_bytes, format_args!("0123456789"));
    sink.write_line(&path, max_bytes, format_args!("abcdefghij"));
    assert_eq!(fs::metadata(&path).unwrap().len(), 22);

    // Rename the oversized file away and create a smaller replacement at `path`.
    fs::rename(&path, &archived).unwrap();
    fs::write(&path, "replacement\n").unwrap();

    // Rust detects `!is_same_file`, leaves BOTH the archived file and the
    // replacement file un-truncated, reopens `path`, and appends.
    sink.write_line(&path, max_bytes, format_args!("after_rename"));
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
    let mut sink = TestTraceSink::new();
    let max_bytes = 20;

    sink.write_line(&path, max_bytes, format_args!("0123456789"));
    sink.write_line(&path, max_bytes, format_args!("abcdefghij"));
    assert_eq!(fs::metadata(&path).unwrap().len(), 22);

    // Simulate C++ `mlx_trace_native_error` holding `flock(LOCK_EX)` on an
    // independent append handle before Rust runs its next write.
    let mut ext = OpenOptions::new().append(true).open(&path).unwrap();
    ext.lock().unwrap();

    let rust_path = path.clone();
    let handle = std::thread::spawn(move || {
        sink.write_line(&rust_path, max_bytes, format_args!("rust_after"));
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

#[test]
fn cpp_native_error_writes_dedicated_non_rotating_channel_and_mirrors_trace_file() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let trace_path = temp_trace_path("cpp-trace-mirror");
    let error_path = temp_trace_path("cpp-native-errors");
    let _trace_guard = EnvGuard::set("MLX_INFERENCE_TRACE_FILE", trace_path.to_str().unwrap());
    let _error_guard = EnvGuard::set("MLX_NATIVE_ERROR_FILE", error_path.to_str().unwrap());

    let mut sink = TestTraceSink::new();
    let max_bytes = 128;
    sink.write_line(
        &trace_path,
        max_bytes,
        format_args!("[MLX_TRACE] prefill {}", "a".repeat(90)),
    );
    assert!(fs::metadata(&trace_path).unwrap().len() < max_bytes);

    {
        let _fail = FailNextNativeGuard::arm("injected \"oom\"\nline2");
        let ok = unsafe {
            mlx_sys::mlx_eval_with_error(std::ptr::null_mut(), 0, std::ptr::null_mut(), 0)
        };
        assert!(!ok);
    }

    let expected_line = "native_error context=eval detail=\"injected  oom  line2\"\n";
    assert_eq!(fs::read_to_string(&error_path).unwrap(), expected_line);
    assert!(fs::metadata(&trace_path).unwrap().len() >= max_bytes);

    // Next Rust write rotates `trace_path`: `native_error` survives in BOTH
    // the rotated trace file AND the untouched dedicated channel.
    sink.write_line(
        &trace_path,
        max_bytes,
        format_args!("[MLX_TRACE] after_rotate=1"),
    );
    assert_eq!(fs::read_to_string(&error_path).unwrap(), expected_line);
    assert_eq!(
        fs::read_to_string(&trace_path).unwrap(),
        format!("{expected_line}[MLX_TRACE] after_rotate=1\n")
    );

    let _ = fs::remove_file(&trace_path);
    let _ = fs::remove_file(&error_path);
}

#[test]
fn cpp_native_error_stops_without_truncating_dedicated_channel_at_cap() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let error_path = temp_trace_path("cpp-native-errors-cap");
    let _cleanup = TempFileGuard(error_path.clone());
    let _trace_guard = EnvGuard::unset("MLX_INFERENCE_TRACE_FILE");
    let _error_guard = EnvGuard::set("MLX_NATIVE_ERROR_FILE", error_path.to_str().unwrap());

    // First prove the C++ writer actually appends when below the 4 MiB cap
    // (guards against a stale env cache making the cap check pass vacuously).
    let first_line = "native_error context=eval detail=\"earliest_root_cause\"\n";
    fs::write(&error_path, first_line).unwrap();
    {
        let _fail = FailNextNativeGuard::arm("before_cap");
        let ok = unsafe {
            mlx_sys::mlx_eval_with_error(std::ptr::null_mut(), 0, std::ptr::null_mut(), 0)
        };
        assert!(!ok);
    }
    let expected_prefix = format!("{first_line}native_error context=eval detail=\"before_cap\"\n");
    assert_eq!(fs::read_to_string(&error_path).unwrap(), expected_prefix);

    // Now pad the dedicated channel to the 4 MiB cap (`kMaxNativeErrorFileBytes`)
    // while keeping the earliest records at byte 0.
    let cap_bytes = 4 * 1024 * 1024;
    let mut padded = Vec::with_capacity(cap_bytes);
    padded.extend_from_slice(expected_prefix.as_bytes());
    padded.resize(cap_bytes, b'x');
    fs::write(&error_path, &padded).unwrap();

    {
        let _fail = FailNextNativeGuard::arm("later_cascade");
        let ok = unsafe {
            mlx_sys::mlx_eval_with_error(std::ptr::null_mut(), 0, std::ptr::null_mut(), 0)
        };
        assert!(!ok);
    }

    // Must stop rather than truncate: size unchanged and earliest errors intact.
    let after = fs::read(&error_path).unwrap();
    assert_eq!(after.len(), cap_bytes);
    assert!(after.starts_with(expected_prefix.as_bytes()));
}

#[test]
fn cpp_native_error_does_not_truncate_oversized_trace_file_or_erase_earlier_errors() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let trace_path = temp_trace_path("cpp-oversized-trace-no-trunc");
    let _cleanup = TempFileGuard(trace_path.clone());
    let _trace_guard = EnvGuard::set("MLX_INFERENCE_TRACE_FILE", trace_path.to_str().unwrap());
    let _error_guard = EnvGuard::unset("MLX_NATIVE_ERROR_FILE");

    // Pre-populate `MLX_INFERENCE_TRACE_FILE` at the 64 MiB rotation threshold
    // with an earlier `native_error` at byte 0.
    let earlier_line = "native_error context=array_eval detail=\"earlier_root_cause\"\n";
    let cap_bytes = MAX_TRACE_FILE_BYTES as usize;
    let mut initial = vec![b'a'; cap_bytes];
    initial[..earlier_line.len()].copy_from_slice(earlier_line.as_bytes());
    initial[cap_bytes - 1] = b'\n';
    fs::write(&trace_path, &initial).unwrap();

    // C++ mirrors `native_error` without truncating `MLX_INFERENCE_TRACE_FILE`
    // (Rust is the sole rotating owner), so the earlier error is preserved.
    {
        let _fail = FailNextNativeGuard::arm("second_error");
        let ok = unsafe {
            mlx_sys::mlx_eval_with_error(std::ptr::null_mut(), 0, std::ptr::null_mut(), 0)
        };
        assert!(!ok);
    }

    let second_line = "native_error context=eval detail=\"second_error\"\n";
    let after_cpp_len = fs::metadata(&trace_path).unwrap().len();
    assert_eq!(after_cpp_len, (cap_bytes + second_line.len()) as u64);

    // When Rust next writes to the oversized file, Rust rotates it down from
    // 64 MiB+ while preserving BOTH native_error records.
    let mut sink = TestTraceSink::new();
    sink.write_line(
        &trace_path,
        MAX_TRACE_FILE_BYTES,
        format_args!("[MLX_TRACE] post_64mib_rotate=1"),
    );
    assert_eq!(
        fs::read_to_string(&trace_path).unwrap(),
        format!("{earlier_line}{second_line}[MLX_TRACE] post_64mib_rotate=1\n")
    );
}

#[cfg(unix)]
#[test]
fn non_regular_fifo_opens_write_only_without_keeping_read_end_open() {
    use std::io::{BufRead, BufReader};
    use std::os::unix::ffi::OsStrExt;

    let fifo_path = temp_trace_path("fifo-write-only");
    let _cleanup = TempFileGuard(fifo_path.clone());
    let c_path = CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
    let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());

    let reader_path = fifo_path.clone();
    let reader = std::thread::spawn(move || {
        let file = fs::File::open(&reader_path).unwrap();
        let mut line = String::new();
        BufReader::new(file).read_line(&mut line).unwrap();
        line
    });

    let mut sink = TestTraceSink::new();
    sink.write_line(&fifo_path, MAX_TRACE_FILE_BYTES, format_args!("fifo_msg=1"));
    assert!(sink.is_open());

    // Confirm the persistent fd was opened write-only (O_WRONLY), not O_RDWR.
    let fd = sink.raw_fd().expect("FIFO sink should have open fd");
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(flags & libc::O_ACCMODE, libc::O_WRONLY);

    // Once the sole external reader closes its end, a subsequent write must
    // fail with EPIPE and drop the broken slot rather than silently writing
    // into a self-held O_RDWR read end.
    assert_eq!(reader.join().unwrap(), "fifo_msg=1\n");
    sink.write_line(&fifo_path, MAX_TRACE_FILE_BYTES, format_args!("after_eof"));
    assert!(!sink.is_open());
}

#[test]
fn rotation_aborts_without_truncating_when_handle_is_not_readable() {
    let path = temp_trace_path("write-only-no-truncate");
    let _cleanup = TempFileGuard(path.clone());
    let max_bytes = 64;

    let initial = format!(
        "native_error context=array_eval detail=\"must_survive\"\n[MLX_TRACE] pad={}\n",
        "x".repeat(64)
    );
    fs::write(&path, &initial).unwrap();
    assert!(fs::metadata(&path).unwrap().len() >= max_bytes);

    // A write-only handle cannot be scanned (`EBADF` on Unix,
    // `ERROR_ACCESS_DENIED` on Windows), so rotation must return an error
    // without calling `set_len(0)` or erasing the existing `native_error` line.
    let write_only = OpenOptions::new().append(true).open(&path).unwrap();
    assert!(TestTraceSink::try_truncate_preserving_native_errors(&write_only).is_err());
    assert_eq!(fs::read_to_string(&path).unwrap(), initial);

    #[cfg(unix)]
    {
        let mut sink = TestTraceSink::from_write_only(&path).unwrap();
        sink.write_line(&path, max_bytes, format_args!("[MLX_TRACE] blocked=1"));
        assert!(!sink.is_open());
        assert_eq!(fs::read_to_string(&path).unwrap(), initial);
    }
}

#[test]
fn cpp_native_error_does_not_duplicate_when_both_env_vars_match() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let shared_path = temp_trace_path("cpp-shared-path");
    let _trace_guard = EnvGuard::set("MLX_INFERENCE_TRACE_FILE", shared_path.to_str().unwrap());
    let _error_guard = EnvGuard::set("MLX_NATIVE_ERROR_FILE", shared_path.to_str().unwrap());

    {
        let _fail = FailNextNativeGuard::arm("single_write");
        let ok = unsafe {
            mlx_sys::mlx_eval_with_error(std::ptr::null_mut(), 0, std::ptr::null_mut(), 0)
        };
        assert!(!ok);
    }

    assert_eq!(
        fs::read_to_string(&shared_path).unwrap(),
        "native_error context=eval detail=\"single_write\"\n"
    );

    let _ = fs::remove_file(&shared_path);
}
