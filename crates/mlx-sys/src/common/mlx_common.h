#pragma once

#include "mlx/mlx.h"
#include "mlx/fast.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/memory.h"
#include "mlx/compile.h"
#include "mlx/compile_impl.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx_metallib_fallback.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <iostream>
#include <unordered_map>
#include <mutex>
#ifndef _WIN32
#include <cerrno>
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
#ifdef MLX_NODE_CUDA_ENABLED
#include <shared_mutex>
#endif

namespace mlx_node {

#ifdef MLX_NODE_CUDA_ENABLED
// Shared-exclusive lock coordinating MLX GPU evaluation/synchronization
// against process-wide CUDA graph mode toggles (`mlx_cuda_set_use_graphs`).
// Readers acquire shared access (re-entrant via per-thread depth so nested
// helpers never deadlock on a writer-preferring `std::shared_mutex`);
// `mlx_cuda_set_use_graphs` acquires exclusive access so `use_cuda_graphs_flag`
// never flips while any thread's CommandEncoder has queued graph nodes or an
// open CaptureContext/ConcurrentContext.
std::shared_mutex& mlx_cuda_graphs_eval_mutex() noexcept;
uint32_t& mlx_cuda_graphs_eval_read_depth() noexcept;

class CudaGraphsEvalReadLock {
 public:
  CudaGraphsEvalReadLock() {
    uint32_t& depth = mlx_cuda_graphs_eval_read_depth();
    if (depth == 0) {
      mlx_cuda_graphs_eval_mutex().lock_shared();
    }
    ++depth;
  }

  ~CudaGraphsEvalReadLock() noexcept {
    uint32_t& depth = mlx_cuda_graphs_eval_read_depth();
    if (depth > 0) {
      --depth;
      if (depth == 0) {
        mlx_cuda_graphs_eval_mutex().unlock_shared();
      }
    }
  }

  CudaGraphsEvalReadLock(const CudaGraphsEvalReadLock&) = delete;
  CudaGraphsEvalReadLock& operator=(const CudaGraphsEvalReadLock&) = delete;
  CudaGraphsEvalReadLock(CudaGraphsEvalReadLock&&) = delete;
  CudaGraphsEvalReadLock& operator=(CudaGraphsEvalReadLock&&) = delete;
};
#else
// Zero-overhead no-op on Metal / CPU / non-CUDA builds. User-provided empty
// constructor/destructor prevent `-Wunused-variable` under `-Wall -Wextra -Werror`
// while still optimizing to zero instructions.
struct CudaGraphsEvalReadLock {
  CudaGraphsEvalReadLock() noexcept {}
  ~CudaGraphsEvalReadLock() noexcept {}

  CudaGraphsEvalReadLock(const CudaGraphsEvalReadLock&) = delete;
  CudaGraphsEvalReadLock& operator=(const CudaGraphsEvalReadLock&) = delete;
  CudaGraphsEvalReadLock(CudaGraphsEvalReadLock&&) = delete;
  CudaGraphsEvalReadLock& operator=(CudaGraphsEvalReadLock&&) = delete;
};
#endif

}  // namespace mlx_node

using mlx_node::CudaGraphsEvalReadLock;

// Forward declaration of opaque handle type for FFI
struct mlx_array;

// Stream struct for FFI (matches Rust definition)
struct mlx_stream {
  int32_t index;
  int32_t device_type;  // 0 = CPU, 1 = GPU
};

namespace mlx::core::fast::paged {

// Standardized metadata that EVERY paged-attention model's compiled forward
// receives. Shapes are FIXED at compile time (sentinel-padded contents); only
// contents change per request — that's what keeps the compile cache hitting
// across calls instead of re-tracing on every shape change.
//
// The struct is a thin POD-style aggregator — it does NOT own the arrays.
// Callers (the Rust adapter) materialize the arrays once per request,
// hand the struct into the compiled graph, and the arrays die with the
// caller's stack frame. No copies, no ref counting beyond MLX's own
// `array` machinery.
struct PagedAttentionInputs {
  // Global token position of the first new token in this request, broadcast
  // as a `[1]` int32 array so the compile cache treats it as a tracer rather
  // than a fixed scalar (matches the per-request `offset` array threaded
  // through `mlx_qwen35.cpp` today).
  array offset_arr;

  // Per-request block table, sentinel-padded with -1 to a fixed
  // `[1, max_blocks_per_seq]` int32 shape. The kernel reads
  // `block_table[seq_idx, block_idx]` and uses -1 entries as a dispatch-time
  // skip signal (validated by `paged_attention` factory).
  array block_table;

  // Per-token slot mapping for the current write chunk, sentinel-padded with
  // -1 to a fixed `[chunk_size_max]` int64 shape. The kernel reads
  // `slot_mapping[token_idx]` and computes `block_id = slot / block_size`
  // for the K/V write target. Sentinel slots are skipped on dispatch
  // (validated factory-side).
  array slot_mapping;

  // Valid prefix length of `slot_mapping` (so the write kernel knows how
  // many tokens of the padded chunk are real). `[1]` int32.
  array num_valid_tokens;

  // Valid prefix length of `block_table` (so the gather kernel knows how
  // many blocks of the padded table are real). `[1]` int32.
  array num_valid_blocks;

  // Total context length so far for this single-request adapter (= number of
  // tokens already recorded after the chunk being written), threaded as a
  // `[1]` int32 array so the kernel reads `context_lens[seq_idx=0]` from
  // the right place. Mirrors vLLM's `seq_lens` argument to the
  // `paged_attention` kernel (one entry per dispatched sequence).
  array seq_lens;
};

}  // namespace mlx::core::fast::paged

// =============================================================================
// NA int8 W8A8 lazy graph builder (defined in mlx_na_int8.cpp).
//
// Contract:
//   x    : [M,K] activations (bf16; non-bf16 defensively cast)
//   w_kn : [K,N] CONTIGUOUS int8 kernel operand, pre-transposed at load/
//          registration time (NOT the checkpoint [N,K] tensor)
//   s_w  : [N] f32 per-output-channel weight scale
//   returns LAZY bf16 [M,N] = x @ w^T (composes into the surrounding graph)
//
// Throws std::runtime_error on contract violations (the extern "C" wrapper
// translates to cerr + false for Rust).
// =============================================================================
namespace na_int8 {
mlx::core::array w8a8_linear_lazy(const mlx::core::array& x,
                                  const mlx::core::array& w_kn,
                                  const mlx::core::array& s_w);
}  // namespace na_int8

// Splash `NativeRuntime::executionFailed`: the native exception a reader or
// synchronize caught on this thread. Each such entry point clears it first;
// `mlx_take_native_error` hands it to Rust and clears it.
inline std::string& mlx_native_error_slot() {
  thread_local std::string slot;
  return slot;
}

// Process-wide lock serializing C++ `mlx_trace_native_error` size checks,
// in-place truncations, and appends across all translation units.
inline std::mutex& mlx_trace_native_error_mutex() {
  static std::mutex mutex;
  return mutex;
}

// Test-only: the next eval, read or synchronize entry on this thread throws
// this text once (`mlx_test_fail_next_native_call`).
inline std::string& mlx_test_native_failure() {
  thread_local std::string text;
  return text;
}

inline void mlx_throw_test_native_failure() {
  auto& text = mlx_test_native_failure();
  if (!text.empty()) {
    std::string message;
    message.swap(text);
    throw std::runtime_error(message);
  }
}

namespace {
using mlx::core::add;
using mlx::core::arange;
using mlx::core::array;
using mlx::core::astype;
using mlx::core::clip;
using mlx::core::concatenate;
using mlx::core::copy;
using mlx::core::exp;
using mlx::core::eye;
using mlx::core::full;
using mlx::core::linspace;
using mlx::core::log;
using mlx::core::logsumexp;
using mlx::core::matmul;
using mlx::core::maximum;
using mlx::core::mean;
using mlx::core::minimum;
using mlx::core::ones;
using mlx::core::reshape;
using mlx::core::Shape;
using mlx::core::ShapeElem;
using mlx::core::slice;
using mlx::core::squeeze;
using mlx::core::stack;
using mlx::core::sum;
using mlx::core::take;
using mlx::core::transpose;
using mlx::core::zeros;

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

#ifndef _WIN32
inline void mlx_append_native_error_line(const char* path,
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
inline std::wstring mlx_get_env_wide(const wchar_t* name) {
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

inline void mlx_append_native_error_line(const wchar_t* path,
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

// Always writes when MLX_NATIVE_ERROR_FILE or MLX_INFERENCE_TRACE_FILE is set
// (even if MLX_INFERENCE_TRACE is unset/off) so class-(b) swallowed C++
// exceptions remain observable without enabling the verbose Rust [MLX_TRACE]
// firehose. When MLX_NATIVE_ERROR_FILE is set, it serves as a dedicated
// non-rotating detection channel isolated from Rust trace rotation; the record
// is also mirrored to MLX_INFERENCE_TRACE_FILE (without truncating it — Rust
// owns rotation) when set to a distinct path so verbose traces keep inline
// error context.
inline void mlx_trace_native_error(const char* context, const char* detail) {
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

inline void mlx_record_native_error(const char* context, const char* detail) {
  mlx_native_error_slot() = detail ? detail : "unknown exception";
  mlx_trace_native_error(context, detail);
}

// Comparison operations
using mlx::core::equal;
using mlx::core::greater;
using mlx::core::greater_equal;
using mlx::core::less;
using mlx::core::less_equal;
using mlx::core::not_equal;

// Logical operations
using mlx::core::logical_and;
using mlx::core::logical_not;
using mlx::core::logical_or;
using mlx::core::where;

// Reduction operations
using mlx::core::argmax;
using mlx::core::argmin;
using mlx::core::cumprod;
using mlx::core::cumsum;
using mlx::core::max;
using mlx::core::min;
using mlx::core::prod;
using mlx::core::std;
using mlx::core::var;

// Array manipulation
using mlx::core::argpartition;
using mlx::core::argsort;
using mlx::core::broadcast_to;
using mlx::core::expand_dims;
using mlx::core::pad;
using mlx::core::partition;
using mlx::core::repeat;
using mlx::core::roll;
using mlx::core::sort;
using mlx::core::split;
using mlx::core::tile;

// Math operations
using mlx::core::abs;
using mlx::core::ceil;
using mlx::core::cos;
using mlx::core::cosh;
using mlx::core::floor;
using mlx::core::negative;
using mlx::core::power;
using mlx::core::round;
using mlx::core::sign;
using mlx::core::sin;
using mlx::core::sinh;
using mlx::core::sqrt;
using mlx::core::square;
using mlx::core::tan;
using mlx::core::tanh;

// Fast operations
namespace fast = mlx::core::fast;

// Stream and evaluation
using mlx::core::async_eval;
using mlx::core::clear_cache;
using mlx::core::default_device;
using mlx::core::default_stream;
using mlx::core::Device;
using mlx::core::eval;
using mlx::core::flatten;
using mlx::core::new_stream;
using mlx::core::scatter;
using mlx::core::sigmoid;
using mlx::core::Stream;
using mlx::core::StreamContext;

Shape make_shape(const int64_t* dims, size_t ndim) {
  Shape shape;
  shape.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    shape.push_back(static_cast<ShapeElem>(dims[i]));
  }
  return shape;
}

std::vector<int> make_axes(const int32_t* axes, size_t len) {
  std::vector<int> result;
  result.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    result.push_back(static_cast<int>(axes[i]));
  }
  return result;
}

enum BridgeDType : int32_t {
  FLOAT32 = 0,
  INT32 = 1,
  FLOAT16 = 2,
  BFLOAT16 = 3,
  UINT32 = 4,
  UINT8 = 5,
  INT8 = 6,  // sym8 per-channel symmetric int8 checkpoint weights
};

mlx::core::Dtype to_mlx_dtype(int32_t code) {
  switch (code) {
    case FLOAT32:
      return mlx::core::float32;
    case INT32:
      return mlx::core::int32;
    case FLOAT16:
      return mlx::core::float16;
    case BFLOAT16:
      return mlx::core::bfloat16;
    case UINT32:
      return mlx::core::uint32;
    case UINT8:
      return mlx::core::uint8;
    case INT8:
      return mlx::core::int8;
    default:
      return mlx::core::float32;
  }
}

int32_t from_mlx_dtype(mlx::core::Dtype dtype) {
  switch (dtype) {
    case mlx::core::float32:
      return FLOAT32;
    case mlx::core::int32:
      return INT32;
    case mlx::core::float16:
      return FLOAT16;
    case mlx::core::bfloat16:
      return BFLOAT16;
    case mlx::core::uint32:
      return UINT32;
    case mlx::core::uint8:
      return UINT8;
    case mlx::core::int8:
      return INT8;
    default:
      return -1;
  }
}

// Export logical row-major values. When `arr` already has the target dtype,
// avoid constructing `flatten` / `astype` graph nodes: evaluate/wait on the
// existing array handle directly and only call `contiguous()` if the
// materialized layout is not row-contiguous.
template <typename T>
bool copy_to_buffer_as(const array& arr, T* out, size_t len, mlx::core::Dtype dtype) {
  if (arr.size() != len) return false;
  if (len == 0) return true;
  try {
    CudaGraphsEvalReadLock graphs_eval_lock;
    if (arr.dtype() == dtype) {
      array host = arr;
      if (!host.is_available()) {
        host.eval();
      }
      // Check row_contiguous after evaluation: unscheduled arrays default
      // ArrayDesc::flags to {true, true, true} until their primitive sets the
      // actual strides/flags. Also avoids calling contiguous() unconditionally
      // (which would copy a small contiguous slice backed by a large parent).
      if (!host.flags().row_contiguous) {
        host = contiguous(host);
        host.eval();
      }
      const T* data = host.data<T>();
      std::copy(data, data + len, out);
      return true;
    }
    auto host = astype(flatten(arr), dtype);
    host.eval();
    // Calling contiguous unconditionally would also copy a small contiguous
    // slice backed by a large parent allocation (MLX's retention heuristic).
    if (!host.flags().row_contiguous) {
      host = contiguous(host);
      host.eval();
    }
    const T* data = host.data<T>();
    std::copy(data, data + len, out);
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] copy_to_buffer: " << e.what() << std::endl;
    return false;
  }
}

bool copy_to_buffer(const array& arr, float* out, size_t len) {
  return copy_to_buffer_as(arr, out, len, mlx::core::float32);
}

bool copy_to_buffer(const array& arr, int32_t* out, size_t len) {
  return copy_to_buffer_as(arr, out, len, mlx::core::int32);
}

bool copy_to_buffer(const array& arr, uint32_t* out, size_t len) {
  return copy_to_buffer_as(arr, out, len, mlx::core::uint32);
}

}  // namespace
