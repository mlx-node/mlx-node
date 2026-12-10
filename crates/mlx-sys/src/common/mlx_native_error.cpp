// Native error trace writer (`mlx_node::mlx_trace_native_error`).
//
// Kept in its own translation unit (without including `mlx_common.h`) so
// platform OS headers — notably `<windows.h>`, whose `<basetsd.h>` typedefs
// `INT32` and `UINT32` collide with `BridgeDType` in `mlx_common.h` — never
// leak into the rest of the C++ bridge, and so every translation unit shares
// a single process-wide `std::mutex`.

#include <cstddef>
#include <ios>
#include <mutex>
#include <string>

#ifndef _WIN32
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace mlx_node {

namespace {

// Upper bound on a single inference trace file before Rust rotates in place;
// matches `MAX_TRACE_FILE_BYTES` in `crates/mlx-core/src/inference_trace.rs`.
constexpr std::streamoff kMaxTraceFileBytes = 64 * 1024 * 1024;

// Upper bound on the dedicated non-rotating native-error channel
// (`MLX_NATIVE_ERROR_FILE`). Once full, writes stop rather than truncating so
// the earliest class-(b) errors are never erased before a supervisor reads them
// while disk usage stays strictly bounded under runaway error loops.
constexpr std::streamoff kMaxNativeErrorFileBytes = 4 * 1024 * 1024;

// Non-truncating safety ceiling when mirroring `native_error` records into
// `MLX_INFERENCE_TRACE_FILE`. Rust (`inference_trace.rs`) is the sole rotating
// owner of `MLX_INFERENCE_TRACE_FILE` so C++ never truncates away earlier
// `native_error` lines; this ceiling bounds disk usage when verbose Rust
// tracing is disabled and native errors fire repeatedly.
constexpr std::streamoff kMaxTraceMirrorFileBytes =
    kMaxTraceFileBytes + kMaxNativeErrorFileBytes;

// Process-wide lock serializing C++ `mlx_trace_native_error` size checks,
// in-place truncations, and appends across all translation units.
std::mutex& mlx_trace_native_error_mutex() {
  static std::mutex mutex;
  return mutex;
}

#ifndef _WIN32
void mlx_append_native_error_line(const char* path,
                                  const std::string& line,
                                  std::streamoff max_bytes) {
  int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0666);
  if (fd < 0) return;
  struct FdGuard {
    int handle;
    bool locked;
    ~FdGuard() {
      if (locked) ::flock(handle, LOCK_UN);
      ::close(handle);
    }
  } guard{fd, false};

  int lock_rc = 0;
  do {
    lock_rc = ::flock(fd, LOCK_EX);
  } while (lock_rc < 0 && errno == EINTR);
  guard.locked = (lock_rc == 0);

  struct stat st;
  const bool is_regular = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
  const off_t start_size = is_regular ? st.st_size : 0;
  if (is_regular && static_cast<std::streamoff>(start_size) >= max_bytes) {
    return;
  }

  const char* data = line.data();
  size_t remaining = line.size();
  size_t written = 0;
  while (remaining > 0) {
    const ssize_t n = ::write(fd, data, remaining);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) {
      break;
    }
    data += n;
    written += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
  }

  if (written < line.size() && written > 0 && is_regular && guard.locked) {
    // Roll back a partial append (e.g. ENOSPC) while still holding `flock` so a
    // truncated fragment cannot fuse with the next `native_error` line.
    if (::ftruncate(fd, start_size) != 0) {}
  }
}
#else
std::wstring mlx_get_env_wide(const wchar_t* name) {
  std::wstring value;
  DWORD size = 0;
  for (;;) {
    ::SetLastError(ERROR_SUCCESS);
    const DWORD got =
        ::GetEnvironmentVariableW(name, size > 0 ? value.data() : nullptr, size);
    if (got == 0) {
      return {};
    }
    if (got < size) {
      value.resize(got);
      return value;
    }
    size = got;
    value.resize(size);
  }
}

void mlx_append_native_error_line(const wchar_t* path,
                                  const std::string& line,
                                  std::streamoff max_bytes) {
  HANDLE handle = ::CreateFileW(
      path,
      GENERIC_WRITE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_ALWAYS,
      FILE_ATTRIBUTE_NORMAL,
      nullptr);
  if (handle == INVALID_HANDLE_VALUE) return;

  OVERLAPPED lock_ov{};
  struct HandleGuard {
    HANDLE handle;
    OVERLAPPED* ov;
    bool locked;
    ~HandleGuard() {
      if (locked) ::UnlockFileEx(handle, 0, MAXDWORD, MAXDWORD, ov);
      ::CloseHandle(handle);
    }
  } guard{handle, &lock_ov, false};

  // Serialize against Rust `File::lock()` (which locks the full range with
  // `LockFileEx(LOCKFILE_EXCLUSIVE_LOCK)`).
  guard.locked =
      (::LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &lock_ov) != 0);

  ::SetLastError(ERROR_SUCCESS);
  const DWORD file_type = ::GetFileType(handle);
  if (file_type == FILE_TYPE_UNKNOWN && ::GetLastError() != NO_ERROR) {
    return;
  }
  const bool is_disk = (file_type == FILE_TYPE_DISK);

  LARGE_INTEGER start_size{};
  if (is_disk) {
    // Seeking to FILE_END under `LockFileEx` needs only `GENERIC_WRITE`
    // (no `FILE_READ_ATTRIBUTES` required), returns `start_size` for the cap
    // check and partial-write rollback, and ensures `WriteFile` appends at EOF
    // rather than overwriting offset 0.
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(handle, zero, &start_size, FILE_END)) {
      return;
    }
    if (start_size.QuadPart >= static_cast<LONGLONG>(max_bytes)) {
      return;
    }
  }

  const char* data = line.data();
  size_t remaining = line.size();
  size_t written = 0;
  while (remaining > 0) {
    const DWORD chunk =
        remaining > static_cast<size_t>(MAXDWORD)
            ? MAXDWORD
            : static_cast<DWORD>(remaining);
    DWORD n = 0;
    if (!::WriteFile(handle, data, chunk, &n, nullptr) || n == 0) {
      break;
    }
    data += n;
    written += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
  }

  if (written < line.size() && written > 0 && is_disk && guard.locked) {
    if (::SetFilePointerEx(handle, start_size, nullptr, FILE_BEGIN)) {
      ::SetEndOfFile(handle);
    }
  }
}
#endif

}  // namespace

// Always writes when MLX_NATIVE_ERROR_FILE or MLX_INFERENCE_TRACE_FILE is set
// (even if MLX_INFERENCE_TRACE is unset/off) so class-(b) swallowed C++
// exceptions remain observable without enabling the verbose Rust [MLX_TRACE]
// firehose. When MLX_NATIVE_ERROR_FILE is set, it serves as a dedicated
// non-rotating detection channel isolated from Rust trace rotation; the record
// is also mirrored to MLX_INFERENCE_TRACE_FILE (without truncating it — Rust
// owns rotation) when set to a distinct path so verbose traces keep inline
// error context.
void mlx_trace_native_error(const char* context, const char* detail) {
#ifndef _WIN32
  std::string error_path;
  if (const char* p = std::getenv("MLX_NATIVE_ERROR_FILE"); p && *p) {
    error_path = p;
  }
  std::string trace_path;
  if (const char* p = std::getenv("MLX_INFERENCE_TRACE_FILE"); p && *p) {
    trace_path = p;
  }
#else
  std::wstring error_path = mlx_get_env_wide(L"MLX_NATIVE_ERROR_FILE");
  std::wstring trace_path = mlx_get_env_wide(L"MLX_INFERENCE_TRACE_FILE");
#endif
  if (error_path.empty() && trace_path.empty()) return;

  std::string line;
  line.reserve(64);
  line += "native_error context=";
  line += (context ? context : "unknown");
  line += " detail=\"";
  if (detail) {
    for (const char* p = detail; *p; ++p) {
      char c = *p;
      line.push_back((c == '\n' || c == '\r' || c == '"') ? ' ' : c);
    }
  }
  line += "\"\n";

  std::lock_guard<std::mutex> lock(mlx_trace_native_error_mutex());
  if (!error_path.empty()) {
    mlx_append_native_error_line(error_path.c_str(), line, kMaxNativeErrorFileBytes);
  }
  if (!trace_path.empty() && trace_path != error_path) {
    mlx_append_native_error_line(trace_path.c_str(), line, kMaxTraceMirrorFileBytes);
  }
}

}  // namespace mlx_node
