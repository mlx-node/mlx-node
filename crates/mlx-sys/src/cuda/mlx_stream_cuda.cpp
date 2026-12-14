// CUDA-specific device queries, free-memory probe, and CUDA graph toggles.

#include "mlx_common.h"
#include "mlx_stream.h"

#include <variant>

#ifdef MLX_NODE_CUDA_ENABLED
#include <cuda_runtime_api.h>
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#endif

namespace mlx_node {

#ifdef MLX_NODE_CUDA_ENABLED
std::shared_mutex& mlx_cuda_graphs_eval_mutex() noexcept {
  // Intentionally leaked so background threads or late destructors during
  // process shutdown never lock a destroyed mutex.
  static auto* mu = new std::shared_mutex();
  return *mu;
}

uint32_t& mlx_cuda_graphs_eval_read_depth() noexcept {
  thread_local uint32_t depth = 0;
  return depth;
}
#endif

int32_t cuda_device_static_memory_info(
    uint64_t* out_total,
    bool* out_is_unified) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return 0;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
      int device = 0;
      if (cudaGetDevice(&device) != cudaSuccess || device < 0 ||
          device >= count) {
        device = 0;
      }
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        if (out_total) *out_total = static_cast<uint64_t>(prop.totalGlobalMem);
        if (out_is_unified) *out_is_unified = (prop.integrated != 0);
        return 1;
      }
    }
  } catch (...) {
    return -1;
  }
#else
  (void)out_total;
  (void)out_is_unified;
#endif
  return 0;
}

int32_t cuda_gpu_device_name(char* out_buf, size_t buf_len) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return 0;
    }
    if (out_buf == nullptr || buf_len == 0) {
      return -1;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      cudaGetLastError();
      return 0;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 ||
        device >= count) {
      cudaGetLastError();
      device = 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
        prop.name[0] != '\0') {
      size_t len = 0;
      while (len < sizeof(prop.name) && prop.name[len] != '\0') {
        ++len;
      }
      size_t copy_len = std::min(len, buf_len - 1);
      std::memcpy(out_buf, prop.name, copy_len);
      out_buf[copy_len] = '\0';
      return 1;
    }
    cudaGetLastError();
    return -1;
  } catch (...) {
    return -1;
  }
#else
  (void)out_buf;
  (void)buf_len;
#endif
  return 0;
}

}  // namespace mlx_node

#ifdef MLX_NODE_CUDA_INCLUDE_DIR
// Authoritative path to `<OUT_DIR>/cuda-include` read from the built `.node`
// addon by `packages/core/linux-cuda-include.ts`. Volatile-read from the
// exported `mlx_cuda_is_available()` below so `--gc-sections` and LTO never
// strip the marker string.
static const char* volatile kMlxNodeCudaIncludeDir =
    "MLX_NODE_CUDA_INCLUDE_DIR=" MLX_NODE_CUDA_INCLUDE_DIR;
#endif

#if defined(_WIN32) && defined(MLX_NODE_WINDOWS_BUILD_UNIT)
#define MLX_NODE_STR_IMPL(x) #x
#define MLX_NODE_STR(x) MLX_NODE_STR_IMPL(x)
static const char kWindowsBuildUnitMarker[] =
    "\0MLX_NODE_WINDOWS_BUILD_UNIT=" MLX_NODE_STR(MLX_NODE_WINDOWS_BUILD_UNIT);
#undef MLX_NODE_STR
#undef MLX_NODE_STR_IMPL
#endif

extern "C" {

// Check if CUDA backend is compiled in AND at least one CUDA GPU is visible.
bool mlx_cuda_is_available() {
#ifdef MLX_NODE_CUDA_INCLUDE_DIR
  (void)kMlxNodeCudaIncludeDir;
#endif
#if defined(_WIN32) && defined(MLX_NODE_WINDOWS_BUILD_UNIT)
  // Keep the NUL-framed build-unit marker live through MSVC /OPT:REF so
  // packages/core/build.ts can bind the built .node addon to its exact mlx-sys
  // build unit even when the linker places nonzero bytes immediately before it.
  const volatile char* marker = kWindowsBuildUnitMarker;
  (void)marker[1];
#endif
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    return mlx::core::cu::is_available() && mlx::core::gpu::device_count() > 0;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

// Query CUDA device 0 compute capability without constructing a primary context.
bool mlx_cuda_compute_capability(int32_t* out_major, int32_t* out_minor) {
  if (out_major) *out_major = 0;
  if (out_minor) *out_minor = 0;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= count) {
      dev = 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
      return false;
    }
    if (out_major) *out_major = static_cast<int32_t>(prop.major);
    if (out_minor) *out_minor = static_cast<int32_t>(prop.minor);
    return true;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

// Query active CUDA device multiprocessor (SM) count without constructing a
// primary context. Returns 0 on non-CUDA builds or when no CUDA GPU is visible.
int32_t mlx_cuda_sm_count() {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      cudaGetLastError();
      return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= count) {
      cudaGetLastError();
      dev = 0;
    }
    int val = 0;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) ==
            cudaSuccess &&
        val > 0) {
      return static_cast<int32_t>(val);
    }
    cudaGetLastError();
    return 0;
  } catch (...) {
    return 0;
  }
#else
  return 0;
#endif
}

// Query dynamic free GPU memory (NVML-first on discrete CUDA via MLX device_info;
// falls back to cudaMemGetInfo when NVML only reports a WDDM dedicated carveout
// on integrated/unified GPUs like RTX Spark N1X). Returns 0 on success, -1 otherwise.
int32_t mlx_device_free_memory(uint64_t* out_free) {
  if (out_free) *out_free = 0;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (mlx::core::gpu::device_count() <= 0) {
      return -1;
    }
    cudaDeviceProp prop{};
    const bool have_prop = (cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    const auto& info = mlx::core::gpu::device_info(0);
    auto free_it = info.find("free_memory");
    auto total_it = info.find("total_memory");
    const bool nvml_has_free =
        free_it != info.end() && std::holds_alternative<size_t>(free_it->second);
    const size_t nvml_total =
        (total_it != info.end() && std::holds_alternative<size_t>(total_it->second))
            ? std::get<size_t>(total_it->second)
            : 0;
    const bool nvml_is_wddm_carveout =
        have_prop && prop.integrated != 0 && prop.totalGlobalMem > 0 &&
        nvml_total < prop.totalGlobalMem / 2;
    if (nvml_has_free && !nvml_is_wddm_carveout) {
      if (out_free) *out_free = static_cast<uint64_t>(std::get<size_t>(free_it->second));
      return 0;
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      if (out_free) *out_free = static_cast<uint64_t>(free_bytes);
      return 0;
    }
    return -1;
  } catch (...) {
    return -1;
  }
#else
  return -1;
#endif
}

// Toggle MLX's CUDA graph capture dynamically (returns previous value).
// Used to disable graph capture during large prefill passes while keeping it
// enabled for low-latency decode. No-op (returns false) on non-CUDA builds.
bool mlx_cuda_set_use_graphs(bool enable) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (mlx_node::mlx_cuda_graphs_eval_read_depth() > 0) {
      std::cerr << "[MLX] Refusing mlx_cuda_set_use_graphs("
                << (enable ? "true" : "false")
                << ") while CUDA eval read lock is held on current thread"
                << std::endl;
      return mlx::core::cu::get_use_cuda_graphs();
    }
    std::unique_lock<std::shared_mutex> lk(
        mlx_node::mlx_cuda_graphs_eval_mutex());
    return mlx::core::cu::set_use_cuda_graphs(enable);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] Exception in mlx_cuda_set_use_graphs: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#else
  (void)enable;
  return false;
#endif
}

bool mlx_cuda_get_use_graphs() {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    return mlx::core::cu::get_use_cuda_graphs();
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

}  // extern "C"
