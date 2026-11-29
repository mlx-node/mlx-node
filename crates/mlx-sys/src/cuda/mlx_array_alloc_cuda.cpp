// CUDA-specific device-memory array allocation and host-to-device promotion
// helpers.

#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include <cuda_runtime_api.h>
#include <mutex>
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifdef MLX_NODE_CUDA_ENABLED
using mlx::core::array;

bool known_dtype_code(int32_t code) {
  return code >= 0 && code <= 6;
}

mlx_array* wrap(array a) {
  return reinterpret_cast<mlx_array*>(new array(std::move(a)));
}

struct CudaAllocStream {
  std::mutex mu;
  cudaStream_t stream{nullptr};
  int dev{0};

  cudaStream_t ensure(int device_idx) {
    if (stream == nullptr || dev != device_idx) {
      mlx::core::cu::device(device_idx).make_current();
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
      cudaError_t err =
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
      if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("cudaStreamCreateWithFlags failed: ") +
            cudaGetErrorString(err));
      }
      dev = device_idx;
    } else {
      mlx::core::cu::device(device_idx).make_current();
    }
    return stream;
  }
};

CudaAllocStream& cuda_alloc_stream() {
  static auto* s = new CudaAllocStream();
  return *s;
}

const mlx::core::cu::CudaBuffer* eligible_cuda_host_buffer(array* arr) {
  if (arr->status() != array::Status::available) {
    CudaGraphsEvalReadLock graphs_eval_lock;
    arr->eval();
  }
  // Skip empty tensors and <= 8 byte scalar-pool tensors
  // (CudaAllocator::malloc_async always places <= 8 byte allocations in
  // SmallSizePool with device == -1).
  if (!arr->flags().row_contiguous || arr->data_size() != arr->size() ||
      arr->nbytes() <= 8 || arr->buffer().ptr() == nullptr) {
    return nullptr;
  }
  auto* src_cbuf =
      static_cast<const mlx::core::cu::CudaBuffer*>(arr->buffer().ptr());
  if (src_cbuf == nullptr || src_cbuf->device >= 0 ||
      src_cbuf->data == nullptr) {
    return nullptr;
  }
  return src_cbuf;
}

// Match MLX's `cu::supports_managed_memory()` in `backend/cuda/allocator.cpp`:
// unified memory uses `cudaMallocManaged` (freed with `cudaFree`) iff every
// CUDA device supports concurrent managed access, otherwise `cudaMallocHost`
// (freed with `cudaFreeHost`).
bool supports_managed_memory_local() {
  static const bool supported = []() {
    const int device_count = mlx::core::gpu::device_count();
    for (int i = 0; i < device_count; ++i) {
      if (!mlx::core::cu::device(i).concurrent_managed_access()) {
        return false;
      }
    }
    return device_count > 0;
  }();
  return supported;
}

void free_raw_device_ptr(void* p, int dev) noexcept {
  if (p == nullptr) {
    return;
  }
  try {
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (mlx::core::cu::device(dev).memory_pools()) {
      cudaStream_t stream = s.ensure(dev);
      cudaFreeAsync(p, stream);
    } else {
      mlx::core::cu::device(dev).make_current();
      cudaFree(p);
    }
  } catch (...) {
    // Best-effort cleanup during shutdown or error; never throw across deleter.
    cudaFree(p);
  }
}

struct RawCudaDeviceGuard {
  void* ptr{nullptr};
  int dev{0};

  ~RawCudaDeviceGuard() noexcept {
    if (ptr != nullptr) {
      free_raw_device_ptr(ptr, dev);
    }
  }

  void release() noexcept {
    ptr = nullptr;
  }
};

// Custom `allocator::Data` deleter for external KV planes allocated outside
// `cu::allocator()`. Never calls `cu::allocator().free(...)` so MLX's
// `active_memory_` stays untouched (zero double-counting with
// `mlx_core::cache_limit::register_pool`). Safely frees both raw VRAM
// (`device >= 0`) and buffers migrated via `move_to_unified_memory`
// (`device == -1`).
void free_external_kv_plane(mlx::core::allocator::Buffer b) noexcept {
  auto* cbuf = static_cast<mlx::core::cu::CudaBuffer*>(b.ptr());
  if (cbuf == nullptr) {
    return;
  }
  if (cbuf->data != nullptr) {
    if (cbuf->device >= 0) {
      free_raw_device_ptr(cbuf->data, cbuf->device);
    } else if (supports_managed_memory_local()) {
      cudaFree(cbuf->data);
    } else {
      cudaFreeHost(cbuf->data);
    }
  }
  delete cbuf;
}

// Resolve a byte slice inside an available, row-contiguous CUDA array WITHOUT
// calling `arr->data<T>()` (which would trigger `move_to_unified_memory()`).
bool resolve_kv_array_slice(const array* arr,
                            size_t byte_offset,
                            size_t nbytes,
                            void*& out_ptr) {
  if (arr == nullptr || arr->status() != array::Status::available ||
      !arr->flags().row_contiguous || !arr->data_shared_ptr() ||
      arr->offset() < 0) {
    return false;
  }
  const auto* cbuf =
      static_cast<const mlx::core::cu::CudaBuffer*>(arr->buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    return false;
  }
  const size_t arr_nbytes = arr->nbytes();
  if (byte_offset > arr_nbytes || nbytes > arr_nbytes - byte_offset) {
    return false;
  }
  const size_t base_offset = static_cast<size_t>(arr->offset());
  if (base_offset > cbuf->size || byte_offset > cbuf->size - base_offset ||
      nbytes > (cbuf->size - base_offset) - byte_offset) {
    return false;
  }
  out_ptr = static_cast<char*>(cbuf->data) + base_offset + byte_offset;
  return true;
}

struct ResolvedKvCopy {
  void* dst;
  const void* src;
  size_t nbytes;
};

bool execute_resolved_kv_copies(int dev_idx,
                                const std::vector<ResolvedKvCopy>& ops,
                                const char* label) {
  if (ops.empty()) {
    return true;
  }
  auto& s = cuda_alloc_stream();
  std::lock_guard<std::mutex> lock(s.mu);
  cudaStream_t stream = s.ensure(dev_idx);
  for (const auto& op : ops) {
    if (op.nbytes == 0 || op.dst == op.src) {
      continue;
    }
    cudaError_t err = cudaMemcpyAsync(
        op.dst, op.src, op.nbytes, cudaMemcpyDefault, stream);
    if (err != cudaSuccess) {
      // Drain any previously enqueued async copies before returning so caller
      // host buffers cannot be freed while DMA is still in flight.
      cudaStreamSynchronize(stream);
      std::fprintf(stderr, "[MLX] %s: cudaMemcpyAsync failed: %s\n", label,
                   cudaGetErrorString(err));
      return false;
    }
  }
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[MLX] %s: cudaStreamSynchronize failed: %s\n", label,
                 cudaGetErrorString(err));
    return false;
  }
  return true;
}
#endif

}  // namespace

extern "C" {

// Allocate a row-contiguous uninitialized leaf array directly in CUDA device
// memory (`device == 0`, `cudaMallocAsync`) so GPU kernels get full L2 cache
// and unified-memory bandwidth on Windows WDDM. Returns null on non-CUDA
// builds or allocation failure.
mlx_array* mlx_array_alloc_gpu_uninit(const int64_t* shape,
                                      size_t ndim,
                                      int32_t dtype_code) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available() || (ndim > 0 && !shape) ||
        !known_dtype_code(dtype_code)) {
      return nullptr;
    }
    auto dtype = to_mlx_dtype(dtype_code);
    mlx::core::Shape target;
    target.reserve(ndim);
    size_t numel = 1;
    for (size_t i = 0; i < ndim; ++i) {
      if (shape[i] <= 0 ||
          shape[i] > std::numeric_limits<mlx::core::ShapeElem>::max()) {
        return nullptr;
      }
      const size_t d = static_cast<size_t>(shape[i]);
      if (numel > std::numeric_limits<size_t>::max() / d) return nullptr;
      numel *= d;
      target.push_back(static_cast<mlx::core::ShapeElem>(shape[i]));
    }
    if (numel > std::numeric_limits<size_t>::max() / dtype.size()) {
      return nullptr;
    }
    const size_t bytes = numel * dtype.size();
    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    cudaStream_t stream = s.ensure(dev_idx);
    auto buf = mlx::core::cu::allocator().malloc_async(bytes, dev_idx, stream);
    if (buf.ptr() == nullptr) return nullptr;
    mlx::core::allocator::Data data_owner(
        buf, [](mlx::core::allocator::Buffer b) {
          mlx::core::allocator::allocator().free(b);
        });
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
      throw std::runtime_error(
          std::string("cudaStreamSynchronize failed: ") +
          cudaGetErrorString(err));
    }
    array a(std::move(data_owner), std::move(target), dtype);
    return wrap(std::move(a));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] array_alloc_gpu_uninit: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#else
  (void)shape;
  (void)ndim;
  (void)dtype_code;
  return nullptr;
#endif
}

// Promote a settled, row-contiguous CUDA pinned-host array (`device == -1`)
// into CUDA device memory (`device >= 0`) via async H2D copy. Returns a new
// `mlx_array*` if copied, or null if already on GPU device / unsupported /
// non-CUDA build (caller keeps the original array on null).
mlx_array* mlx_array_ensure_cuda_device(mlx_array* handle) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!handle || !mlx::core::cu::is_available()) return nullptr;
    auto* arr = reinterpret_cast<array*>(handle);
    const auto* src_cbuf = eligible_cuda_host_buffer(arr);
    if (src_cbuf == nullptr) {
      return nullptr;
    }
    const size_t bytes = arr->nbytes();
    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    const void* src_ptr =
        static_cast<const char*>(src_cbuf->data) + arr->offset();
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    cudaStream_t stream = s.ensure(dev_idx);
    auto buf = mlx::core::cu::allocator().malloc_async(bytes, dev_idx, stream);
    if (buf.ptr() == nullptr) return nullptr;
    mlx::core::allocator::Data data_owner(
        buf, [](mlx::core::allocator::Buffer b) {
          mlx::core::allocator::allocator().free(b);
        });
    auto* dst_cbuf = static_cast<mlx::core::cu::CudaBuffer*>(buf.ptr());
    cudaError_t err = cudaMemcpyAsync(
        dst_cbuf->data, src_ptr, bytes, cudaMemcpyDefault, stream);
    if (err != cudaSuccess) {
      cudaStreamSynchronize(stream);
      throw std::runtime_error(
          std::string("cudaMemcpyAsync H2D failed: ") +
          cudaGetErrorString(err));
    }
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
      throw std::runtime_error(
          std::string("cudaStreamSynchronize H2D failed: ") +
          cudaGetErrorString(err));
    }
    array out(std::move(data_owner), arr->shape(), arr->dtype());
    return wrap(std::move(out));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] array_ensure_cuda_device: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#else
  (void)handle;
  return nullptr;
#endif
}

// Return `arr->nbytes()` iff `handle` is a CUDA host-backed (`device < 0`)
// array eligible for `mlx_array_ensure_cuda_device`, else `0`.
size_t mlx_array_cuda_host_bytes(mlx_array* handle) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!handle || !mlx::core::cu::is_available()) return 0;
    auto* arr = reinterpret_cast<array*>(handle);
    return eligible_cuda_host_buffer(arr) != nullptr ? arr->nbytes() : 0;
  } catch (...) {
    return 0;
  }
#else
  (void)handle;
  return 0;
#endif
}

// Allocate an external, zero-initialized CUDA device KV plane directly via
// `cudaMallocAsync`/`cudaMalloc`, bypassing `cu::allocator()` so MLX's
// `active_memory_` does not double-count `LayerKVPool` (which is tracked as
// external memory via `mlx_core::cache_limit::register_pool`).
mlx_array* mlx_array_alloc_cuda_kv_plane(const int64_t* shape,
                                         size_t ndim,
                                         int32_t dtype_code) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available() || ndim == 0 || shape == nullptr ||
        !known_dtype_code(dtype_code)) {
      return nullptr;
    }
    const auto dtype = to_mlx_dtype(dtype_code);
    mlx::core::Shape target;
    target.reserve(ndim);
    size_t numel = 1;
    for (size_t i = 0; i < ndim; ++i) {
      if (shape[i] <= 0 ||
          shape[i] > std::numeric_limits<mlx::core::ShapeElem>::max()) {
        return nullptr;
      }
      const size_t d = static_cast<size_t>(shape[i]);
      if (numel > std::numeric_limits<size_t>::max() / d) {
        return nullptr;
      }
      numel *= d;
      target.push_back(static_cast<mlx::core::ShapeElem>(shape[i]));
    }
    if (numel == 0 || numel > std::numeric_limits<size_t>::max() / dtype.size()) {
      return nullptr;
    }
    const size_t bytes = numel * dtype.size();
    if (bytes == 0) {
      return nullptr;
    }

    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    void* ptr = nullptr;
    {
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      cudaStream_t stream = s.ensure(dev_idx);
      const bool use_pools = mlx::core::cu::device(dev_idx).memory_pools();
      cudaError_t err = use_pools ? cudaMallocAsync(&ptr, bytes, stream)
                                  : cudaMalloc(&ptr, bytes);
      if (err != cudaSuccess || ptr == nullptr) {
        std::fprintf(stderr,
                     "[MLX] mlx_array_alloc_cuda_kv_plane: alloc failed (%zu bytes): %s\n",
                     bytes, cudaGetErrorString(err));
        return nullptr;
      }
      err = cudaMemsetAsync(ptr, 0, bytes, stream);
      if (err != cudaSuccess) {
        if (use_pools) {
          cudaFreeAsync(ptr, stream);
        } else {
          cudaFree(ptr);
        }
        cudaStreamSynchronize(stream);
        std::fprintf(stderr,
                     "[MLX] mlx_array_alloc_cuda_kv_plane: cudaMemsetAsync failed: %s\n",
                     cudaGetErrorString(err));
        return nullptr;
      }
      err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        if (use_pools) {
          cudaFreeAsync(ptr, stream);
        } else {
          cudaFree(ptr);
        }
        cudaStreamSynchronize(stream);
        std::fprintf(stderr,
                     "[MLX] mlx_array_alloc_cuda_kv_plane: cudaStreamSynchronize failed: %s\n",
                     cudaGetErrorString(err));
        return nullptr;
      }
    }

    // Construct CudaBuffer & allocator::Data OUTSIDE `cuda_alloc_stream().mu`
    // so any exception cleanup never re-enters the stream mutex.
    RawCudaDeviceGuard ptr_guard{ptr, dev_idx};
    auto cbuf = std::make_unique<mlx::core::cu::CudaBuffer>(
        mlx::core::cu::CudaBuffer{ptr_guard.ptr, bytes, dev_idx});
    mlx::core::allocator::Data data_owner(
        mlx::core::allocator::Buffer(cbuf.get()), free_external_kv_plane);
    cbuf.release();
    ptr_guard.release();
    array a(std::move(data_owner), std::move(target), dtype);
    return wrap(std::move(a));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_array_alloc_cuda_kv_plane: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#else
  (void)shape;
  (void)ndim;
  (void)dtype_code;
  return nullptr;
#endif
}

bool mlx_cuda_kv_copy_d2d_batch(mlx_array* const* dsts,
                                const size_t* dst_offsets,
                                const mlx_array* const* srcs,
                                const size_t* src_offsets,
                                const size_t* nbytes,
                                size_t count) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    if (dsts == nullptr || dst_offsets == nullptr || srcs == nullptr ||
        src_offsets == nullptr || nbytes == nullptr) {
      return false;
    }
    CudaGraphsEvalReadLock graphs_eval_lock;
    const auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    mlx::core::cu::get_command_encoder(gpu_stream).synchronize();

    std::vector<ResolvedKvCopy> ops;
    ops.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const size_t len = nbytes[i];
      void* dst_ptr = nullptr;
      void* src_ptr = nullptr;
      if (!resolve_kv_array_slice(
              reinterpret_cast<const array*>(dsts[i]), dst_offsets[i], len,
              dst_ptr) ||
          !resolve_kv_array_slice(
              reinterpret_cast<const array*>(srcs[i]), src_offsets[i], len,
              src_ptr)) {
        return false;
      }
      if (len > 0 && dst_ptr != src_ptr) {
        const auto d_addr = reinterpret_cast<std::uintptr_t>(dst_ptr);
        const auto s_addr = reinterpret_cast<std::uintptr_t>(src_ptr);
        if ((d_addr < s_addr && s_addr - d_addr < len) ||
            (s_addr < d_addr && d_addr - s_addr < len)) {
          return false;
        }
      }
      ops.push_back(ResolvedKvCopy{dst_ptr, src_ptr, len});
    }
    return execute_resolved_kv_copies(
        gpu_stream.device.index, ops, "mlx_cuda_kv_copy_d2d_batch");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_cuda_kv_copy_d2d_batch: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
#else
  (void)dsts;
  (void)dst_offsets;
  (void)srcs;
  (void)src_offsets;
  (void)nbytes;
  (void)count;
  return false;
#endif
}

bool mlx_cuda_kv_copy_d2d(mlx_array* dst,
                          size_t dst_byte_offset,
                          const mlx_array* src,
                          size_t src_byte_offset,
                          size_t nbytes) {
#ifdef MLX_NODE_CUDA_ENABLED
  return mlx_cuda_kv_copy_d2d_batch(
      &dst, &dst_byte_offset, &src, &src_byte_offset, &nbytes, 1);
#else
  (void)dst;
  (void)dst_byte_offset;
  (void)src;
  (void)src_byte_offset;
  (void)nbytes;
  return false;
#endif
}

bool mlx_cuda_kv_copy_d2h_batch(const mlx_array* const* srcs,
                                const size_t* src_offsets,
                                void* const* host_dsts,
                                const size_t* nbytes,
                                size_t count) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    if (srcs == nullptr || src_offsets == nullptr || host_dsts == nullptr ||
        nbytes == nullptr) {
      return false;
    }
    CudaGraphsEvalReadLock graphs_eval_lock;
    const auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    mlx::core::cu::get_command_encoder(gpu_stream).synchronize();

    std::vector<ResolvedKvCopy> ops;
    ops.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const size_t len = nbytes[i];
      void* src_ptr = nullptr;
      if (!resolve_kv_array_slice(
              reinterpret_cast<const array*>(srcs[i]), src_offsets[i], len,
              src_ptr)) {
        return false;
      }
      if (len > 0 && host_dsts[i] == nullptr) {
        return false;
      }
      ops.push_back(ResolvedKvCopy{host_dsts[i], src_ptr, len});
    }
    return execute_resolved_kv_copies(
        gpu_stream.device.index, ops, "mlx_cuda_kv_copy_d2h_batch");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_cuda_kv_copy_d2h_batch: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
#else
  (void)srcs;
  (void)src_offsets;
  (void)host_dsts;
  (void)nbytes;
  (void)count;
  return false;
#endif
}

bool mlx_cuda_kv_copy_h2d_batch(mlx_array* const* dsts,
                                const size_t* dst_offsets,
                                const void* const* host_srcs,
                                const size_t* nbytes,
                                size_t count) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    if (dsts == nullptr || dst_offsets == nullptr || host_srcs == nullptr ||
        nbytes == nullptr) {
      return false;
    }
    CudaGraphsEvalReadLock graphs_eval_lock;
    const auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    mlx::core::cu::get_command_encoder(gpu_stream).synchronize();

    std::vector<ResolvedKvCopy> ops;
    ops.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const size_t len = nbytes[i];
      void* dst_ptr = nullptr;
      if (!resolve_kv_array_slice(
              reinterpret_cast<const array*>(dsts[i]), dst_offsets[i], len,
              dst_ptr)) {
        return false;
      }
      if (len > 0 && host_srcs[i] == nullptr) {
        return false;
      }
      ops.push_back(ResolvedKvCopy{dst_ptr, host_srcs[i], len});
    }
    return execute_resolved_kv_copies(
        gpu_stream.device.index, ops, "mlx_cuda_kv_copy_h2d_batch");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_cuda_kv_copy_h2d_batch: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
#else
  (void)dsts;
  (void)dst_offsets;
  (void)host_srcs;
  (void)nbytes;
  (void)count;
  return false;
#endif
}

}  // extern "C"
