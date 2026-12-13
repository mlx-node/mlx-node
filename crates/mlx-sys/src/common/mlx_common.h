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

// Copy an already-available, row-contiguous CUDA device array (`cbuf->device >= 0`)
// into host buffer `dst` using a persistent per-device pinned staging buffer and
// non-blocking D2H stream, avoiding MLX's `array::data<T>()` -> `move_to_unified_memory()`
// (`cudaMallocHost`/`cudaFreeHost`) churn. Returns `false` for host/unified arrays
// (`cbuf->device < 0`) or fallback cases so the caller falls back to `host.data<T>()`.
bool mlx_cuda_copy_device_array_to_host(
    const mlx::core::array& host, void* dst, size_t nbytes);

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

// Appends one `native_error` trace line when `MLX_NATIVE_ERROR_FILE` or
// `MLX_INFERENCE_TRACE_FILE` is set. Implemented in `mlx_native_error.cpp` so
// platform OS headers (notably `<windows.h>`, whose `<basetsd.h>` typedefs
// `INT32`/`UINT32` collide with `BridgeDType`) never leak into `mlx_common.h`
// and all translation units share one process-wide lock.
void mlx_trace_native_error(const char* context, const char* detail);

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

using mlx_node::mlx_trace_native_error;

inline void mlx_record_native_error(const char* context, const char* detail) {
  mlx_native_error_slot() = detail ? detail : "unknown exception";
  mlx_node::mlx_trace_native_error(context, detail);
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
    array host = (arr.dtype() == dtype) ? arr : astype(flatten(arr), dtype);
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
#ifdef MLX_NODE_CUDA_ENABLED
    if (mlx_node::mlx_cuda_copy_device_array_to_host(
            host, out, len * sizeof(T))) {
      return true;
    }
#endif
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
