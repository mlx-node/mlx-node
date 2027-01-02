// CUDA-specific device-memory array allocation and host-to-device promotion
// helpers.

#include "mlx_common.h"
#include "cuda/cuda_workspace_registry.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <utility>
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/memory.h"
#include "mlx_cuda_ops.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifdef MLX_NODE_CUDA_ENABLED
using mlx::core::array;

constexpr int32_t kHostUploadBoolDTypeCode = 7;

bool known_dtype_code(int32_t code) {
  return code >= 0 && code <= 6;
}

bool known_host_upload_dtype_code(int32_t code) {
  return known_dtype_code(code) || code == kHostUploadBoolDTypeCode;
}

mlx::core::Dtype host_upload_dtype_from_code(int32_t code) {
  if (code == kHostUploadBoolDTypeCode) {
    return mlx::core::bool_;
  }
  return to_mlx_dtype(code);
}

mlx_array* wrap(array a) {
  return reinterpret_cast<mlx_array*>(new array(std::move(a)));
}

struct KvStageDesc {
  uint64_t dev_ptr;
  uint64_t stage_off;
  uint64_t nbytes;
};
static_assert(sizeof(KvStageDesc) == 24, "KvStageDesc layout mismatch");

constexpr size_t kKvStageMaxBytes = size_t{8} << 20;    // 8 MiB staging cap (<= 16 MiB pinned+dev)
constexpr size_t kKvStageAlignBytes = size_t{1} << 20;  // 1 MiB growth granularity
constexpr size_t kKvMaxDescsPerChunk = 8192;            // 192 KiB pinned + 192 KiB dev descs
constexpr size_t kKvCoalesceThreshold = 4;

constexpr size_t kUploadRingSlots = 4;
constexpr size_t kUploadSlotMaxBytes = size_t{16} << 20;    // 16 MiB per slot (64 MiB max ring)
constexpr size_t kUploadSlotAlignBytes = size_t{64} << 10;  // 64 KiB growth granularity

inline size_t align_up_upload(size_t n) noexcept {
  if (n == 0) {
    return kUploadSlotAlignBytes;
  }
  const size_t rem = n % kUploadSlotAlignBytes;
  if (rem == 0) {
    return n;
  }
  if (n > std::numeric_limits<size_t>::max() - (kUploadSlotAlignBytes - rem)) {
    return kUploadSlotMaxBytes;
  }
  return n + (kUploadSlotAlignBytes - rem);
}

inline size_t align_up_stage(size_t n) noexcept {
  if (n == 0) {
    return kKvStageAlignBytes;
  }
  const size_t rem = n % kKvStageAlignBytes;
  if (rem == 0) {
    return n;
  }
  if (n > std::numeric_limits<size_t>::max() - (kKvStageAlignBytes - rem)) {
    return kKvStageMaxBytes;
  }
  return n + (kKvStageAlignBytes - rem);
}

inline size_t align_up_16(size_t n) noexcept {
  if (n > std::numeric_limits<size_t>::max() - 15) {
    return n;
  }
  return (n + 15) & ~size_t{15};
}

static const char kKvStageCopyCudaSrc[] = R"cuda(
typedef unsigned char u8_t;
typedef unsigned int u32_t;
typedef unsigned long long u64_t;

struct KvStageDesc {
  u64_t dev_ptr;
  u64_t stage_off;
  u64_t nbytes;
};

__device__ __forceinline__ void copy_slice_block(
    u8_t* dst, const u8_t* src, u64_t nbytes) {
  const u64_t tid = static_cast<u64_t>(threadIdx.x);
  const u64_t stride = static_cast<u64_t>(blockDim.x);
  const u64_t dst_addr = reinterpret_cast<u64_t>(dst);
  const u64_t src_addr = reinterpret_cast<u64_t>(src);

  if (((dst_addr | src_addr) & 15ull) == 0ull && nbytes >= 16ull) {
    const u64_t vec_count = nbytes >> 4;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (u64_t i = tid; i < vec_count; i += stride) {
      d4[i] = s4[i];
    }
    const u64_t tail_off = vec_count << 4;
    for (u64_t i = tail_off + tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
    return;
  }

  if (((dst_addr | src_addr) & 3ull) == 0ull && nbytes >= 4ull) {
    const u64_t vec_count = nbytes >> 2;
    u32_t* d1 = reinterpret_cast<u32_t*>(dst);
    const u32_t* s1 = reinterpret_cast<const u32_t*>(src);
    for (u64_t i = tid; i < vec_count; i += stride) {
      d1[i] = s1[i];
    }
    const u64_t tail_off = vec_count << 2;
    for (u64_t i = tail_off + tid; i < nbytes; i += stride) {
      dst[i] = src[i];
    }
    return;
  }

  for (u64_t i = tid; i < nbytes; i += stride) {
    dst[i] = src[i];
  }
}

extern "C" __global__ void mlx_kv_gather_d2d_kernel(
    u8_t* stage_base,
    const KvStageDesc* descs,
    u32_t count) {
  for (u32_t op_idx = blockIdx.x; op_idx < count; op_idx += gridDim.x) {
    const KvStageDesc d = descs[op_idx];
    const u8_t* src = reinterpret_cast<const u8_t*>(d.dev_ptr);
    u8_t* dst = stage_base + d.stage_off;
    copy_slice_block(dst, src, d.nbytes);
  }
}

extern "C" __global__ void mlx_kv_scatter_d2d_kernel(
    const u8_t* stage_base,
    const KvStageDesc* descs,
    u32_t count) {
  for (u32_t op_idx = blockIdx.x; op_idx < count; op_idx += gridDim.x) {
    const KvStageDesc d = descs[op_idx];
    const u8_t* src = stage_base + d.stage_off;
    u8_t* dst = reinterpret_cast<u8_t*>(d.dev_ptr);
    copy_slice_block(dst, src, d.nbytes);
  }
}
)cuda";

struct CudaAllocStream {
  std::mutex mu;
  cudaStream_t stream{nullptr};
  int dev{0};
  // True when one or more `mlx_array_alloc_cuda_kv_plane` async zero-inits or
  // `free_raw_device_ptr` async frees have been queued on `stream` without an
  // intervening host sync.
  bool kv_alloc_pending{false};

  // Saved `cudaMemPoolAttrReleaseThreshold` while one or more `LayerKVPool`
  // resizes are in flight so intermediate batch syncs keep freed old KV planes
  // warm in the default mempool instead of releasing them back to OS/WDDM.
  size_t resize_mempool_depth{0};
  int resize_mempool_dev{-1};
  uint64_t resize_mempool_prev_threshold{0};
  bool resize_mempool_saved{false};

  // Reusable pinned host and GPU staging buffers for batched D2H/H2D transfers.
  // Owned by the leaked `cuda_alloc_stream()` singleton so static destructors
  // never call CUDA APIs during process teardown / Windows Loader Lock.
  void* pinned_stage{nullptr};
  size_t pinned_stage_cap{0};
  void* dev_stage{nullptr};
  size_t dev_stage_cap{0};
  KvStageDesc* pinned_descs{nullptr};
  size_t pinned_descs_cap{0};
  KvStageDesc* dev_descs{nullptr};
  size_t dev_descs_cap{0};

  // Reusable 4-slot pinned host ring for fast H2D weight & block-table uploads
  // without per-tensor `cudaMallocHost`/`cudaFreeHost` or `encoder.synchronize()`.
  struct UploadRingSlot {
    void* ptr{nullptr};
    size_t cap{0};
    cudaEvent_t done_event{nullptr};
    bool in_flight{false};
  };
  UploadRingSlot upload_ring[kUploadRingSlots]{};
  size_t upload_ring_cursor{0};
  bool upload_pending{false};

  bool has_upload_staging_locked() const noexcept {
    for (size_t i = 0; i < kUploadRingSlots; ++i) {
      if (upload_ring[i].ptr != nullptr || upload_ring[i].done_event != nullptr) {
        return true;
      }
    }
    return false;
  }

  void clear_upload_in_flight_locked() noexcept {
    upload_pending = false;
    for (size_t i = 0; i < kUploadRingSlots; ++i) {
      upload_ring[i].in_flight = false;
    }
  }

  void release_upload_staging_locked() noexcept {
    if (stream != nullptr && (upload_pending || kv_alloc_pending)) {
      cudaStreamSynchronize(stream);
      kv_alloc_pending = false;
    }
    clear_upload_in_flight_locked();
    for (size_t i = 0; i < kUploadRingSlots; ++i) {
      if (upload_ring[i].done_event != nullptr) {
        cudaEventDestroy(upload_ring[i].done_event);
        upload_ring[i].done_event = nullptr;
      }
      if (upload_ring[i].ptr != nullptr) {
        cudaFreeHost(upload_ring[i].ptr);
        upload_ring[i].ptr = nullptr;
        upload_ring[i].cap = 0;
      }
    }
    upload_ring_cursor = 0;
  }

  size_t ensure_upload_slot_locked(size_t slot_idx, size_t needed) {
    auto& slot = upload_ring[slot_idx];
    if (slot.done_event == nullptr) {
      if (cudaEventCreateWithFlags(&slot.done_event, cudaEventDisableTiming) !=
          cudaSuccess) {
        cudaGetLastError();
        return 0;
      }
    }
    const size_t target = std::min(
        kUploadSlotMaxBytes,
        align_up_upload(std::max(needed, kUploadSlotAlignBytes)));
    if (slot.ptr != nullptr && slot.cap >= target) {
      return slot.cap;
    }
    if (slot.in_flight) {
      if (cudaEventSynchronize(slot.done_event) != cudaSuccess) {
        cudaGetLastError();
        return 0;
      }
      slot.in_flight = false;
    }
    void* next = nullptr;
    if (cudaHostAlloc(&next, target, cudaHostAllocPortable) == cudaSuccess) {
      if (slot.ptr != nullptr) {
        cudaFreeHost(slot.ptr);
      }
      slot.ptr = next;
      slot.cap = target;
      return slot.cap;
    }
    cudaGetLastError();
    if (slot.ptr != nullptr && slot.cap > 0) {
      return slot.cap;
    }
    for (size_t try_cap = target / 2; try_cap >= kUploadSlotAlignBytes;
         try_cap /= 2) {
      const size_t aligned = align_up_upload(try_cap);
      if (cudaHostAlloc(&next, aligned, cudaHostAllocPortable) == cudaSuccess) {
        slot.ptr = next;
        slot.cap = aligned;
        return slot.cap;
      }
      cudaGetLastError();
    }
    return 0;
  }

  void release_staging_locked() noexcept {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
      kv_alloc_pending = false;
    }
    release_upload_staging_locked();
    if (dev_stage != nullptr) {
      cudaFree(dev_stage);
      dev_stage = nullptr;
      dev_stage_cap = 0;
    }
    if (dev_descs != nullptr) {
      cudaFree(dev_descs);
      dev_descs = nullptr;
      dev_descs_cap = 0;
    }
    if (pinned_stage != nullptr) {
      cudaFreeHost(pinned_stage);
      pinned_stage = nullptr;
      pinned_stage_cap = 0;
    }
    if (pinned_descs != nullptr) {
      cudaFreeHost(pinned_descs);
      pinned_descs = nullptr;
      pinned_descs_cap = 0;
    }
  }

  cudaStream_t ensure(int device_idx) {
    if (stream == nullptr || dev != device_idx) {
      if (stream != nullptr) {
        mlx::core::cu::device(dev).make_current();
        release_staging_locked();
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
      mlx::core::cu::device(device_idx).make_current();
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

  size_t ensure_pinned_stage_locked(size_t needed) {
    const size_t target = std::min(
        kKvStageMaxBytes, align_up_stage(std::max(needed, kKvStageAlignBytes)));
    if (pinned_stage != nullptr && pinned_stage_cap >= target) {
      return pinned_stage_cap;
    }
    void* next = nullptr;
    if (cudaHostAlloc(&next, target, cudaHostAllocPortable) == cudaSuccess) {
      if (pinned_stage != nullptr) {
        cudaFreeHost(pinned_stage);
      }
      pinned_stage = next;
      pinned_stage_cap = target;
      return pinned_stage_cap;
    }
    cudaGetLastError();
    if (pinned_stage != nullptr && pinned_stage_cap > 0) {
      return pinned_stage_cap;
    }
    for (size_t try_cap = target / 2; try_cap >= kKvStageAlignBytes;
         try_cap /= 2) {
      const size_t aligned = align_up_stage(try_cap);
      if (cudaHostAlloc(&next, aligned, cudaHostAllocPortable) == cudaSuccess) {
        pinned_stage = next;
        pinned_stage_cap = aligned;
        return pinned_stage_cap;
      }
      cudaGetLastError();
    }
    return 0;
  }

  size_t ensure_dev_stage_locked(size_t needed) {
    const size_t target = std::min(
        kKvStageMaxBytes, align_up_stage(std::max(needed, kKvStageAlignBytes)));
    if (dev_stage != nullptr && dev_stage_cap >= target) {
      return dev_stage_cap;
    }
    void* next = nullptr;
    if (cudaMalloc(&next, target) == cudaSuccess) {
      if (dev_stage != nullptr) {
        cudaFree(dev_stage);
      }
      dev_stage = next;
      dev_stage_cap = target;
      return dev_stage_cap;
    }
    cudaGetLastError();
    if (dev_stage != nullptr && dev_stage_cap > 0) {
      return dev_stage_cap;
    }
    for (size_t try_cap = target / 2; try_cap >= kKvStageAlignBytes;
         try_cap /= 2) {
      const size_t aligned = align_up_stage(try_cap);
      if (cudaMalloc(&next, aligned) == cudaSuccess) {
        dev_stage = next;
        dev_stage_cap = aligned;
        return dev_stage_cap;
      }
      cudaGetLastError();
    }
    return 0;
  }

  size_t ensure_descs_locked(size_t count) {
    const size_t clamped = std::min(count, kKvMaxDescsPerChunk);
    const size_t target =
        std::min(kKvMaxDescsPerChunk, std::max<size_t>(clamped, 256));
    if (pinned_descs == nullptr || pinned_descs_cap < target) {
      void* next_host = nullptr;
      if (cudaHostAlloc(
              &next_host,
              target * sizeof(KvStageDesc),
              cudaHostAllocPortable) == cudaSuccess) {
        if (pinned_descs != nullptr) {
          cudaFreeHost(pinned_descs);
        }
        pinned_descs = static_cast<KvStageDesc*>(next_host);
        pinned_descs_cap = target;
      } else {
        cudaGetLastError();
      }
    }
    if (dev_descs == nullptr || dev_descs_cap < target) {
      void* next_dev = nullptr;
      if (cudaMalloc(&next_dev, target * sizeof(KvStageDesc)) == cudaSuccess) {
        if (dev_descs != nullptr) {
          cudaFree(dev_descs);
        }
        dev_descs = static_cast<KvStageDesc*>(next_dev);
        dev_descs_cap = target;
      } else {
        cudaGetLastError();
      }
    }
    return std::min(pinned_descs_cap, dev_descs_cap);
  }
};

CudaAllocStream& cuda_alloc_stream() {
  static auto* s = new CudaAllocStream();
  return *s;
}

std::atomic<uint64_t> g_kv_oom_retries{0};
std::atomic<uint64_t> g_kv_vmm_live_bytes{0};
std::atomic<uint64_t> g_kv_legacy_live_bytes{0};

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
      s.kv_alloc_pending = true;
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
  const uint64_t bytes = static_cast<uint64_t>(cbuf->size);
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
  if (bytes > 0) {
    g_kv_legacy_live_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
  }
}

// Resolve a byte slice inside an available, row-contiguous CUDA array WITHOUT
// calling `arr->data<T>()` (which would trigger `move_to_unified_memory()`).
bool resolve_kv_array_slice(const array* arr,
                            size_t byte_offset,
                            size_t nbytes,
                            void*& out_ptr,
                            int* out_device = nullptr) {
  if (arr == nullptr || !arr->is_available() ||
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
  if (out_device != nullptr) {
    *out_device = cbuf->device;
  }
  return true;
}

struct ResolvedKvCopy {
  void* dst;
  const void* src;
  size_t nbytes;
  int device{-1};
};

bool execute_direct_copies_locked(CudaAllocStream& s,
                                  cudaStream_t stream,
                                  const ResolvedKvCopy* ops,
                                  size_t count,
                                  const char* label) {
  bool any_enqueued = false;
  for (size_t i = 0; i < count; ++i) {
    const auto& op = ops[i];
    if (op.nbytes == 0 || op.dst == op.src) {
      continue;
    }
    cudaError_t err = cudaMemcpyAsync(
        op.dst, op.src, op.nbytes, cudaMemcpyDefault, stream);
    if (err != cudaSuccess) {
      // Drain any previously enqueued async copies before returning so caller
      // host buffers cannot be freed while DMA is still in flight.
      if (cudaStreamSynchronize(stream) == cudaSuccess) {
        s.kv_alloc_pending = false;
      }
      std::fprintf(stderr, "[MLX] %s: cudaMemcpyAsync failed: %s\n", label,
                   cudaGetErrorString(err));
      return false;
    }
    any_enqueued = true;
  }
  if (!any_enqueued && !s.kv_alloc_pending) {
    return true;
  }
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[MLX] %s: cudaStreamSynchronize failed: %s\n", label,
                 cudaGetErrorString(err));
    return false;
  }
  s.kv_alloc_pending = false;
  return true;
}

bool execute_resolved_kv_copies(int dev_idx,
                                const std::vector<ResolvedKvCopy>& ops,
                                const char* label) {
  if (ops.empty()) {
    return true;
  }
  auto& s = cuda_alloc_stream();
  std::lock_guard<std::mutex> lock(s.mu);
  cudaStream_t stream = s.ensure(dev_idx);
  return execute_direct_copies_locked(s, stream, ops.data(), ops.size(), label);
}

bool has_overlapping_dsts(const ResolvedKvCopy* ops, size_t count) {
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
  ranges.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    if (ops[i].nbytes == 0 || ops[i].dst == ops[i].src) {
      continue;
    }
    const auto start = reinterpret_cast<std::uintptr_t>(ops[i].dst);
    if (ops[i].nbytes > std::numeric_limits<std::uintptr_t>::max() - start) {
      return true;
    }
    ranges.emplace_back(start, start + ops[i].nbytes);
  }
  if (ranges.size() <= 1) {
    return false;
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].first < ranges[i - 1].second) {
      return true;
    }
  }
  return false;
}

bool execute_d2h_device_run_locked(CudaAllocStream& s,
                                   cudaStream_t stream,
                                   int dev_idx,
                                   const ResolvedKvCopy* ops,
                                   size_t count,
                                   const char* label) {
  size_t total_needed = 0;
  size_t active_count = 0;
  for (size_t i = 0; i < count; ++i) {
    if (ops[i].nbytes == 0 || ops[i].dst == ops[i].src) {
      continue;
    }
    ++active_count;
    const size_t padded = align_up_16(ops[i].nbytes);
    if (total_needed < kKvStageMaxBytes) {
      const size_t room = kKvStageMaxBytes - total_needed;
      total_needed += std::min(padded, room);
    }
  }
  if (active_count == 0) {
    return true;
  }

  const size_t pinned_cap = s.ensure_pinned_stage_locked(total_needed);
  if (pinned_cap == 0) {
    return execute_direct_copies_locked(s, stream, ops, count, label);
  }

  CUfunction gather_fn = nullptr;
  size_t dev_cap = 0;
  size_t desc_cap = 0;
  if (active_count >= kKvCoalesceThreshold) {
    dev_cap = s.ensure_dev_stage_locked(std::min(total_needed, pinned_cap));
    desc_cap = s.ensure_descs_locked(active_count);
    if (dev_cap >= kKvStageAlignBytes && desc_cap >= kKvCoalesceThreshold) {
      try {
        gather_fn = mlx::core::cu::jit_kernel(
            mlx::core::cu::device(dev_idx),
            kKvStageCopyCudaSrc,
            "mlx_kv_gather_d2d_kernel");
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[MLX] %s: gather JIT fallback: %s\n", label,
                     e.what());
        gather_fn = nullptr;
      } catch (...) {
        gather_fn = nullptr;
      }
    }
  }
  const bool can_gather = (gather_fn != nullptr);
  const size_t chunk_cap =
      can_gather ? std::min(pinned_cap, dev_cap) : pinned_cap;
  const size_t max_chunk_ops =
      can_gather ? desc_cap : std::numeric_limits<size_t>::max();

  size_t idx = 0;
  while (idx < count) {
    if (ops[idx].nbytes == 0 || ops[idx].dst == ops[idx].src) {
      ++idx;
      continue;
    }

    // Oversized single op: double-buffer through two pinned `upload_ring`
    // slots (up to 16 MiB each) so D2H DMA of slice `k+1` on `stream` overlaps
    // CPU `memcpy` of slice `k`, falling back to `pinned_stage` if ring alloc
    // fails.
    if (ops[idx].nbytes > chunk_cap) {
      const auto* src_bytes = static_cast<const uint8_t*>(ops[idx].src);
      auto* dst_bytes = static_cast<uint8_t*>(ops[idx].dst);
      const size_t half =
          std::max<size_t>((ops[idx].nbytes + 1) / 2, kKvStageAlignBytes);
      const size_t cap0 = s.ensure_upload_slot_locked(0, half);
      const size_t cap1 = s.ensure_upload_slot_locked(1, half);
      if (cap0 > 0 && cap1 > 0) {
        for (size_t r = 0; r < 2; ++r) {
          if (s.upload_ring[r].in_flight) {
            cudaError_t wait_err =
                cudaEventSynchronize(s.upload_ring[r].done_event);
            if (wait_err != cudaSuccess) {
              cudaStreamSynchronize(stream);
              s.clear_upload_in_flight_locked();
              s.kv_alloc_pending = false;
              std::fprintf(
                  stderr,
                  "[MLX] %s: cudaEventSynchronize pre-D2H failed: %s\n",
                  label, cudaGetErrorString(wait_err));
              return false;
            }
            s.upload_ring[r].in_flight = false;
          }
        }
        void* bufs[2] = {s.upload_ring[0].ptr, s.upload_ring[1].ptr};
        cudaEvent_t events[2] = {
            s.upload_ring[0].done_event, s.upload_ring[1].done_event};
        const size_t slice_cap = std::min(cap0, cap1);
        size_t cur_off = 0;
        size_t cur_len = std::min(slice_cap, ops[idx].nbytes);
        int cur_slot = 0;

        cudaError_t err = cudaMemcpyAsync(
            bufs[cur_slot], src_bytes + cur_off, cur_len,
            cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          s.clear_upload_in_flight_locked();
          s.kv_alloc_pending = false;
          std::fprintf(stderr, "[MLX] %s: cudaMemcpyAsync D2H failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        err = cudaEventRecord(events[cur_slot], stream);
        if (err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          s.clear_upload_in_flight_locked();
          s.kv_alloc_pending = false;
          std::fprintf(stderr, "[MLX] %s: cudaEventRecord D2H failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }

        while (cur_off < ops[idx].nbytes) {
          const size_t next_off = cur_off + cur_len;
          const int next_slot = cur_slot ^ 1;
          size_t next_len = 0;
          if (next_off < ops[idx].nbytes) {
            next_len = std::min(slice_cap, ops[idx].nbytes - next_off);
            err = cudaMemcpyAsync(
                bufs[next_slot], src_bytes + next_off, next_len,
                cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) {
              cudaStreamSynchronize(stream);
              s.clear_upload_in_flight_locked();
              s.kv_alloc_pending = false;
              std::fprintf(stderr, "[MLX] %s: cudaMemcpyAsync D2H failed: %s\n",
                           label, cudaGetErrorString(err));
              return false;
            }
            err = cudaEventRecord(events[next_slot], stream);
            if (err != cudaSuccess) {
              cudaStreamSynchronize(stream);
              s.clear_upload_in_flight_locked();
              s.kv_alloc_pending = false;
              std::fprintf(stderr, "[MLX] %s: cudaEventRecord D2H failed: %s\n",
                           label, cudaGetErrorString(err));
              return false;
            }
          }

          err = cudaEventSynchronize(events[cur_slot]);
          if (err != cudaSuccess) {
            cudaStreamSynchronize(stream);
            s.clear_upload_in_flight_locked();
            s.kv_alloc_pending = false;
            std::fprintf(
                stderr,
                "[MLX] %s: cudaEventSynchronize D2H failed: %s\n",
                label, cudaGetErrorString(err));
            return false;
          }
          std::memcpy(dst_bytes + cur_off, bufs[cur_slot], cur_len);
          cur_off = next_off;
          cur_len = next_len;
          cur_slot = next_slot;
        }
        s.kv_alloc_pending = false;
        ++idx;
        continue;
      }

      size_t off = 0;
      while (off < ops[idx].nbytes) {
        const size_t slice = std::min(pinned_cap, ops[idx].nbytes - off);
        cudaError_t err = cudaMemcpyAsync(
            s.pinned_stage, src_bytes + off, slice, cudaMemcpyDeviceToHost,
            stream);
        if (err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          std::fprintf(stderr, "[MLX] %s: cudaMemcpyAsync D2H failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
          std::fprintf(stderr,
                       "[MLX] %s: cudaStreamSynchronize D2H failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        s.kv_alloc_pending = false;
        std::memcpy(dst_bytes + off, s.pinned_stage, slice);
        off += slice;
      }
      ++idx;
      continue;
    }

    size_t chunk_end = idx;
    size_t chunk_ops = 0;
    size_t padded_bytes = 0;
    size_t raw_bytes = 0;
    uint8_t* contig_base = nullptr;
    bool host_contiguous = true;

    while (chunk_end < count && chunk_ops < max_chunk_ops) {
      const auto& op = ops[chunk_end];
      if (op.nbytes == 0 || op.dst == op.src) {
        ++chunk_end;
        continue;
      }
      if (op.nbytes > chunk_cap) {
        break;
      }
      const size_t padded = align_up_16(op.nbytes);
      if (padded_bytes + padded > chunk_cap) {
        break;
      }
      if (chunk_ops == 0) {
        contig_base = static_cast<uint8_t*>(op.dst);
      } else if (host_contiguous) {
        const auto base_addr = reinterpret_cast<std::uintptr_t>(contig_base);
        const auto cur_addr = reinterpret_cast<std::uintptr_t>(op.dst);
        if (raw_bytes > std::numeric_limits<std::uintptr_t>::max() - base_addr ||
            cur_addr != base_addr + raw_bytes) {
          host_contiguous = false;
        }
      }
      padded_bytes += padded;
      raw_bytes += op.nbytes;
      ++chunk_ops;
      ++chunk_end;
    }

    if (can_gather && chunk_ops >= kKvCoalesceThreshold) {
      size_t stage_off = 0;
      size_t d_idx = 0;
      for (size_t k = idx; k < chunk_end; ++k) {
        const auto& op = ops[k];
        if (op.nbytes == 0 || op.dst == op.src) {
          continue;
        }
        s.pinned_descs[d_idx++] = KvStageDesc{
            static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(op.src)),
            static_cast<uint64_t>(stage_off),
            static_cast<uint64_t>(op.nbytes)};
        stage_off += host_contiguous ? op.nbytes : align_up_16(op.nbytes);
      }
      const size_t stage_bytes = stage_off;

      cudaError_t err = cudaMemcpyAsync(
          s.dev_descs, s.pinned_descs, chunk_ops * sizeof(KvStageDesc),
          cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) {
        cudaStreamSynchronize(stream);
        std::fprintf(stderr,
                     "[MLX] %s: cudaMemcpyAsync gather descs failed: %s\n",
                     label, cudaGetErrorString(err));
        return false;
      }

      CUdeviceptr stage_arg = reinterpret_cast<CUdeviceptr>(s.dev_stage);
      CUdeviceptr descs_arg = reinterpret_cast<CUdeviceptr>(s.dev_descs);
      uint32_t count_arg = static_cast<uint32_t>(chunk_ops);
      void* kernel_args[3] = {&stage_arg, &descs_arg, &count_arg};
      const unsigned int grid_dim =
          static_cast<unsigned int>(std::min<size_t>(chunk_ops, 4096));
      CUresult cu_err = cuLaunchKernel(
          gather_fn,
          grid_dim, 1, 1,
          128, 1, 1,
          0,
          static_cast<CUstream>(stream),
          kernel_args,
          nullptr);
      if (cu_err != CUDA_SUCCESS) {
        cudaStreamSynchronize(stream);
        const char* err_str = nullptr;
        cuGetErrorString(cu_err, &err_str);
        std::fprintf(stderr, "[MLX] %s: gather cuLaunchKernel failed: %s\n",
                     label, err_str ? err_str : "unknown");
        return false;
      }

      err = cudaMemcpyAsync(
          s.pinned_stage, s.dev_stage, stage_bytes, cudaMemcpyDeviceToHost,
          stream);
      if (err != cudaSuccess) {
        cudaStreamSynchronize(stream);
        std::fprintf(stderr,
                     "[MLX] %s: cudaMemcpyAsync stage D2H failed: %s\n", label,
                     cudaGetErrorString(err));
        return false;
      }

      err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        std::fprintf(stderr,
                     "[MLX] %s: cudaStreamSynchronize gather D2H failed: %s\n",
                     label, cudaGetErrorString(err));
        return false;
      }
      s.kv_alloc_pending = false;

      if (host_contiguous) {
        std::memcpy(contig_base, s.pinned_stage, stage_bytes);
      } else {
        const auto* stage_bytes_ptr =
            static_cast<const uint8_t*>(s.pinned_stage);
        size_t desc_i = 0;
        for (size_t k = idx; k < chunk_end; ++k) {
          const auto& op = ops[k];
          if (op.nbytes == 0 || op.dst == op.src) {
            continue;
          }
          std::memcpy(
              op.dst,
              stage_bytes_ptr + s.pinned_descs[desc_i++].stage_off,
              op.nbytes);
        }
      }
    } else {
      auto* stage_bytes_ptr = static_cast<uint8_t*>(s.pinned_stage);
      size_t stage_off = 0;
      for (size_t k = idx; k < chunk_end; ++k) {
        const auto& op = ops[k];
        if (op.nbytes == 0 || op.dst == op.src) {
          continue;
        }
        cudaError_t err = cudaMemcpyAsync(
            stage_bytes_ptr + stage_off, op.src, op.nbytes,
            cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          std::fprintf(stderr,
                       "[MLX] %s: cudaMemcpyAsync pinned D2H failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        stage_off += host_contiguous ? op.nbytes : align_up_16(op.nbytes);
      }
      cudaError_t err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        std::fprintf(stderr,
                     "[MLX] %s: cudaStreamSynchronize pinned D2H failed: %s\n",
                     label, cudaGetErrorString(err));
        return false;
      }
      s.kv_alloc_pending = false;
      if (host_contiguous) {
        std::memcpy(contig_base, stage_bytes_ptr, raw_bytes);
      } else {
        stage_off = 0;
        for (size_t k = idx; k < chunk_end; ++k) {
          const auto& op = ops[k];
          if (op.nbytes == 0 || op.dst == op.src) {
            continue;
          }
          std::memcpy(op.dst, stage_bytes_ptr + stage_off, op.nbytes);
          stage_off += align_up_16(op.nbytes);
        }
      }
    }

    idx = chunk_end;
  }
  return true;
}

bool execute_batched_kv_d2h(int dev_idx,
                            const std::vector<ResolvedKvCopy>& ops,
                            const char* label) {
  size_t i = 0;
  while (i < ops.size()) {
    if (ops[i].nbytes == 0 || ops[i].dst == ops[i].src) {
      ++i;
      continue;
    }
    if (ops[i].device < 0) {
      std::memcpy(ops[i].dst, ops[i].src, ops[i].nbytes);
      ++i;
      continue;
    }
    if (ops[i].device == dev_idx) {
      size_t j = i + 1;
      while (j < ops.size() &&
             (ops[j].nbytes == 0 || ops[j].dst == ops[j].src ||
              ops[j].device == dev_idx)) {
        ++j;
      }
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      cudaStream_t stream = s.ensure(dev_idx);
      if (!execute_d2h_device_run_locked(
              s, stream, dev_idx, ops.data() + i, j - i, label)) {
        return false;
      }
      i = j;
      continue;
    }
    size_t j = i + 1;
    while (j < ops.size() &&
           (ops[j].nbytes == 0 || ops[j].dst == ops[j].src ||
            (ops[j].device >= 0 && ops[j].device != dev_idx))) {
      ++j;
    }
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    cudaStream_t stream = s.ensure(dev_idx);
    if (!execute_direct_copies_locked(s, stream, ops.data() + i, j - i, label)) {
      return false;
    }
    i = j;
  }
  return true;
}

bool execute_h2d_device_run_locked(CudaAllocStream& s,
                                   cudaStream_t stream,
                                   int dev_idx,
                                   const ResolvedKvCopy* ops,
                                   size_t count,
                                   const char* label) {
  size_t total_needed = 0;
  size_t active_count = 0;
  for (size_t i = 0; i < count; ++i) {
    if (ops[i].nbytes == 0 || ops[i].dst == ops[i].src) {
      continue;
    }
    ++active_count;
    const size_t padded = align_up_16(ops[i].nbytes);
    if (total_needed < kKvStageMaxBytes) {
      const size_t room = kKvStageMaxBytes - total_needed;
      total_needed += std::min(padded, room);
    }
  }
  if (active_count == 0) {
    return true;
  }

  const size_t pinned_cap = s.ensure_pinned_stage_locked(total_needed);
  if (pinned_cap == 0) {
    return execute_direct_copies_locked(s, stream, ops, count, label);
  }

  CUfunction scatter_fn = nullptr;
  size_t dev_cap = 0;
  size_t desc_cap = 0;
  if (active_count >= kKvCoalesceThreshold &&
      !has_overlapping_dsts(ops, count)) {
    dev_cap = s.ensure_dev_stage_locked(std::min(total_needed, pinned_cap));
    desc_cap = s.ensure_descs_locked(active_count);
    if (dev_cap >= kKvStageAlignBytes && desc_cap >= kKvCoalesceThreshold) {
      try {
        scatter_fn = mlx::core::cu::jit_kernel(
            mlx::core::cu::device(dev_idx),
            kKvStageCopyCudaSrc,
            "mlx_kv_scatter_d2d_kernel");
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[MLX] %s: scatter JIT fallback: %s\n", label,
                     e.what());
        scatter_fn = nullptr;
      } catch (...) {
        scatter_fn = nullptr;
      }
    }
  }
  const bool can_scatter = (scatter_fn != nullptr);
  const size_t chunk_cap =
      can_scatter ? std::min(pinned_cap, dev_cap) : pinned_cap;
  const size_t max_chunk_ops =
      can_scatter ? desc_cap : std::numeric_limits<size_t>::max();

  size_t idx = 0;
  while (idx < count) {
    if (ops[idx].nbytes == 0 || ops[idx].dst == ops[idx].src) {
      ++idx;
      continue;
    }

    if (ops[idx].nbytes > chunk_cap) {
      const auto* src_bytes = static_cast<const uint8_t*>(ops[idx].src);
      auto* dst_bytes = static_cast<uint8_t*>(ops[idx].dst);
      size_t off = 0;
      while (off < ops[idx].nbytes) {
        const size_t slice = std::min(pinned_cap, ops[idx].nbytes - off);
        std::memcpy(s.pinned_stage, src_bytes + off, slice);
        cudaError_t err = cudaMemcpyAsync(
            dst_bytes + off, s.pinned_stage, slice, cudaMemcpyHostToDevice,
            stream);
        if (err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          std::fprintf(stderr, "[MLX] %s: cudaMemcpyAsync H2D failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
          std::fprintf(stderr,
                       "[MLX] %s: cudaStreamSynchronize H2D failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        s.kv_alloc_pending = false;
        off += slice;
      }
      ++idx;
      continue;
    }

    size_t chunk_end = idx;
    size_t chunk_ops = 0;
    size_t padded_bytes = 0;
    size_t raw_bytes = 0;
    const uint8_t* contig_base = nullptr;
    bool host_contiguous = true;

    while (chunk_end < count && chunk_ops < max_chunk_ops) {
      const auto& op = ops[chunk_end];
      if (op.nbytes == 0 || op.dst == op.src) {
        ++chunk_end;
        continue;
      }
      if (op.nbytes > chunk_cap) {
        break;
      }
      const size_t padded = align_up_16(op.nbytes);
      if (padded_bytes + padded > chunk_cap) {
        break;
      }
      if (chunk_ops == 0) {
        contig_base = static_cast<const uint8_t*>(op.src);
      } else if (host_contiguous) {
        const auto base_addr = reinterpret_cast<std::uintptr_t>(contig_base);
        const auto cur_addr = reinterpret_cast<std::uintptr_t>(op.src);
        if (raw_bytes > std::numeric_limits<std::uintptr_t>::max() - base_addr ||
            cur_addr != base_addr + raw_bytes) {
          host_contiguous = false;
        }
      }
      padded_bytes += padded;
      raw_bytes += op.nbytes;
      ++chunk_ops;
      ++chunk_end;
    }

    auto* stage_bytes_ptr = static_cast<uint8_t*>(s.pinned_stage);
    if (can_scatter && chunk_ops >= kKvCoalesceThreshold) {
      size_t stage_off = 0;
      size_t d_idx = 0;
      if (host_contiguous) {
        std::memcpy(stage_bytes_ptr, contig_base, raw_bytes);
      }
      for (size_t k = idx; k < chunk_end; ++k) {
        const auto& op = ops[k];
        if (op.nbytes == 0 || op.dst == op.src) {
          continue;
        }
        if (!host_contiguous) {
          std::memcpy(stage_bytes_ptr + stage_off, op.src, op.nbytes);
        }
        s.pinned_descs[d_idx++] = KvStageDesc{
            static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(op.dst)),
            static_cast<uint64_t>(stage_off),
            static_cast<uint64_t>(op.nbytes)};
        stage_off += host_contiguous ? op.nbytes : align_up_16(op.nbytes);
      }
      const size_t stage_bytes = stage_off;

      cudaError_t err = cudaMemcpyAsync(
          s.dev_stage, s.pinned_stage, stage_bytes, cudaMemcpyHostToDevice,
          stream);
      if (err != cudaSuccess) {
        cudaStreamSynchronize(stream);
        std::fprintf(stderr,
                     "[MLX] %s: cudaMemcpyAsync stage H2D failed: %s\n", label,
                     cudaGetErrorString(err));
        return false;
      }

      err = cudaMemcpyAsync(
          s.dev_descs, s.pinned_descs, chunk_ops * sizeof(KvStageDesc),
          cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) {
        cudaStreamSynchronize(stream);
        std::fprintf(stderr,
                     "[MLX] %s: cudaMemcpyAsync scatter descs failed: %s\n",
                     label, cudaGetErrorString(err));
        return false;
      }

      CUdeviceptr stage_arg = reinterpret_cast<CUdeviceptr>(s.dev_stage);
      CUdeviceptr descs_arg = reinterpret_cast<CUdeviceptr>(s.dev_descs);
      uint32_t count_arg = static_cast<uint32_t>(chunk_ops);
      void* kernel_args[3] = {&stage_arg, &descs_arg, &count_arg};
      const unsigned int grid_dim =
          static_cast<unsigned int>(std::min<size_t>(chunk_ops, 4096));
      CUresult cu_err = cuLaunchKernel(
          scatter_fn,
          grid_dim, 1, 1,
          128, 1, 1,
          0,
          static_cast<CUstream>(stream),
          kernel_args,
          nullptr);
      if (cu_err != CUDA_SUCCESS) {
        cudaStreamSynchronize(stream);
        const char* err_str = nullptr;
        cuGetErrorString(cu_err, &err_str);
        std::fprintf(stderr, "[MLX] %s: scatter cuLaunchKernel failed: %s\n",
                     label, err_str ? err_str : "unknown");
        return false;
      }

      err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        std::fprintf(stderr,
                     "[MLX] %s: cudaStreamSynchronize scatter H2D failed: %s\n",
                     label, cudaGetErrorString(err));
        return false;
      }
      s.kv_alloc_pending = false;
    } else {
      if (host_contiguous) {
        std::memcpy(stage_bytes_ptr, contig_base, raw_bytes);
      }
      size_t stage_off = 0;
      for (size_t k = idx; k < chunk_end; ++k) {
        const auto& op = ops[k];
        if (op.nbytes == 0 || op.dst == op.src) {
          continue;
        }
        if (!host_contiguous) {
          std::memcpy(stage_bytes_ptr + stage_off, op.src, op.nbytes);
        }
        cudaError_t err = cudaMemcpyAsync(
            op.dst, stage_bytes_ptr + stage_off, op.nbytes,
            cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          std::fprintf(stderr,
                       "[MLX] %s: cudaMemcpyAsync pinned H2D failed: %s\n",
                       label, cudaGetErrorString(err));
          return false;
        }
        stage_off += host_contiguous ? op.nbytes : align_up_16(op.nbytes);
      }
      cudaError_t err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        std::fprintf(stderr,
                     "[MLX] %s: cudaStreamSynchronize pinned H2D failed: %s\n",
                     label, cudaGetErrorString(err));
        return false;
      }
      s.kv_alloc_pending = false;
    }

    idx = chunk_end;
  }
  return true;
}

bool execute_batched_kv_h2d(int dev_idx,
                            const std::vector<ResolvedKvCopy>& ops,
                            const char* label) {
  size_t i = 0;
  while (i < ops.size()) {
    if (ops[i].nbytes == 0 || ops[i].dst == ops[i].src) {
      ++i;
      continue;
    }
    if (ops[i].device < 0) {
      std::memcpy(ops[i].dst, ops[i].src, ops[i].nbytes);
      ++i;
      continue;
    }
    if (ops[i].device == dev_idx) {
      size_t j = i + 1;
      while (j < ops.size() &&
             (ops[j].nbytes == 0 || ops[j].dst == ops[j].src ||
              ops[j].device == dev_idx)) {
        ++j;
      }
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      cudaStream_t stream = s.ensure(dev_idx);
      if (!execute_h2d_device_run_locked(
              s, stream, dev_idx, ops.data() + i, j - i, label)) {
        return false;
      }
      i = j;
      continue;
    }
    size_t j = i + 1;
    while (j < ops.size() &&
           (ops[j].nbytes == 0 || ops[j].dst == ops[j].src ||
            (ops[j].device >= 0 && ops[j].device != dev_idx))) {
      ++j;
    }
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    cudaStream_t stream = s.ensure(dev_idx);
    if (!execute_direct_copies_locked(s, stream, ops.data() + i, j - i, label)) {
      return false;
    }
    i = j;
  }
  return true;
}

// ============================================================================
// Process-wide CUDA static workspace cleaner registry
// ============================================================================
struct WorkspaceCleanerRegistry {
  std::mutex mu;
  std::vector<void (*)()> cleaners;
};

WorkspaceCleanerRegistry& workspace_cleaner_registry() {
  // Intentionally leaked so static teardown never races CUDA/driver unload.
  static auto* reg = new WorkspaceCleanerRegistry();
  return *reg;
}

// ============================================================================
// CUDA Virtual Memory Management (VMM) zero-copy KV planes
// ============================================================================
constexpr size_t kVmmMaxChunkBytes = size_t{16} << 20;

inline size_t align_up_vmm(size_t n, size_t align) noexcept {
  if (align == 0 || n == 0) {
    return 0;
  }
  const size_t rem = n % align;
  if (rem == 0) {
    return n;
  }
  const size_t pad = align - rem;
  if (n > std::numeric_limits<size_t>::max() - pad) {
    return 0;
  }
  return n + pad;
}

inline size_t vmm_max_chunk_bytes(size_t gran_min) noexcept {
  if (gran_min == 0) {
    return 0;
  }
  if (kVmmMaxChunkBytes <= gran_min) {
    return gran_min;
  }
  return (kVmmMaxChunkBytes / gran_min) * gran_min;
}

bool parse_kv_shape(const int64_t* shape,
                    size_t ndim,
                    int32_t dtype_code,
                    mlx::core::Shape& out_shape,
                    mlx::core::Dtype& out_dtype,
                    size_t& out_bytes) {
  if (ndim == 0 || shape == nullptr || !known_dtype_code(dtype_code)) {
    return false;
  }
  const auto dtype = to_mlx_dtype(dtype_code);
  mlx::core::Shape target;
  target.reserve(ndim);
  size_t numel = 1;
  for (size_t i = 0; i < ndim; ++i) {
    if (shape[i] <= 0 ||
        shape[i] > std::numeric_limits<mlx::core::ShapeElem>::max()) {
      return false;
    }
    const size_t d = static_cast<size_t>(shape[i]);
    if (numel > std::numeric_limits<size_t>::max() / d) {
      return false;
    }
    numel *= d;
    target.push_back(static_cast<mlx::core::ShapeElem>(shape[i]));
  }
  if (numel == 0 || numel > std::numeric_limits<size_t>::max() / dtype.size()) {
    return false;
  }
  const size_t bytes = numel * dtype.size();
  if (bytes == 0) {
    return false;
  }
  out_shape = std::move(target);
  out_dtype = dtype;
  out_bytes = bytes;
  return true;
}

struct CudaVmmProbe {
  bool supported{false};
  size_t gran_min{0};
  int dev{0};
};

const CudaVmmProbe& probe_cuda_vmm() {
  static const CudaVmmProbe result = []() -> CudaVmmProbe {
    CudaVmmProbe p{};
    if (!mlx::core::cu::is_available()) {
      return p;
    }
    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    mlx::core::cu::device(dev_idx).make_current();
    // Ensure CUDA primary context is initialized before driver VMM queries.
    if (cudaFree(nullptr) != cudaSuccess) {
      cudaGetLastError();
      return p;
    }
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, dev_idx) != CUDA_SUCCESS) {
      return p;
    }
    int vmm_supported = 0;
    if (cuDeviceGetAttribute(
            &vmm_supported,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            cu_dev) != CUDA_SUCCESS ||
        vmm_supported == 0) {
      return p;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_idx;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(
            &gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        gran == 0) {
      return p;
    }
    p.supported = true;
    p.gran_min = gran;
    p.dev = dev_idx;
    return p;
  }();
  return result;
}

bool vmm_disabled_by_env() noexcept {
  const char* env = std::getenv("MLX_CUDA_KV_VMM");
  return env != nullptr && std::strcmp(env, "0") == 0;
}

constexpr int32_t kVmmFaultAllocSync = 1;
constexpr int32_t kVmmFaultUnmap = 2;
constexpr int32_t kVmmFaultSetAccess = 4;
thread_local int32_t g_vmm_test_fault = 0;

struct VmmChunk {
  CUmemGenericAllocationHandle handle{0};
  size_t offset{0};
  size_t size{0};
  bool access_set{true};
};

struct CudaVmmPlane {
  std::mutex mu;
  int dev{0};
  CUdeviceptr base{0};
  size_t va_size{0};
  size_t max_bytes{0};
  size_t gran_min{0};
  size_t max_chunk_bytes{0};
  std::vector<VmmChunk> chunks;
  size_t mapped_bytes{0};
  size_t logical_bytes{0};
  size_t target_mapped_bytes{0};
  std::multiset<size_t> active_view_bytes;

  ~CudaVmmPlane() noexcept {
    if (base == 0) {
      return;
    }
    try {
      bool sync_ok = true;
      {
        auto& s = cuda_alloc_stream();
        std::lock_guard<std::mutex> slock(s.mu);
        if (s.kv_alloc_pending && s.stream != nullptr) {
          mlx::core::cu::device(s.dev).make_current();
          cudaError_t sync_err = cudaStreamSynchronize(s.stream);
          if (sync_err == cudaSuccess) {
            s.kv_alloc_pending = false;
          } else {
            sync_ok = false;
            std::fprintf(
                stderr,
                "[MLX] mlx_cuda_kv_vmm: ~CudaVmmPlane alloc stream sync failed: %s\n",
                cudaGetErrorString(sync_err));
          }
        }
      }
      if (!sync_ok) {
        return;
      }
      mlx::core::cu::device(dev).make_current();
      while (!chunks.empty()) {
        const VmmChunk c = chunks.back();
        CUresult unmap_rc = cuMemUnmap(base + c.offset, c.size);
        if (unmap_rc != CUDA_SUCCESS) {
          const char* err_str = nullptr;
          cuGetErrorString(unmap_rc, &err_str);
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_vmm: ~CudaVmmPlane cuMemUnmap(%zu) failed: %s\n",
              c.size, err_str ? err_str : "unknown");
          return;
        }
        chunks.pop_back();
        mapped_bytes = c.offset;
        g_kv_vmm_live_bytes.fetch_sub(
            static_cast<uint64_t>(c.size), std::memory_order_acq_rel);
        CUresult rel_rc = cuMemRelease(c.handle);
        if (rel_rc != CUDA_SUCCESS) {
          const char* err_str = nullptr;
          cuGetErrorString(rel_rc, &err_str);
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_vmm: ~CudaVmmPlane cuMemRelease(%zu) failed: %s\n",
              c.size, err_str ? err_str : "unknown");
        }
      }
      CUresult free_rc = cuMemAddressFree(base, va_size);
      if (free_rc != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(free_rc, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: ~CudaVmmPlane cuMemAddressFree(%zu) failed: %s\n",
            va_size, err_str ? err_str : "unknown");
      }
      base = 0;
    } catch (...) {
    }
  }

  void rollback_chunks_locked(size_t keep_count) noexcept {
    if (chunks.size() <= keep_count) {
      return;
    }
    try {
      mlx::core::cu::device(dev).make_current();
    } catch (...) {
      std::fprintf(
          stderr,
          "[MLX] mlx_cuda_kv_vmm: rollback make_current failed; retaining %zu chunk(s)\n",
          chunks.size() - keep_count);
      return;
    }
    while (chunks.size() > keep_count) {
      const VmmChunk c = chunks.back();
      CUresult unmap_rc = (g_vmm_test_fault & kVmmFaultUnmap) != 0
          ? CUDA_ERROR_UNKNOWN
          : cuMemUnmap(base + c.offset, c.size);
      if (unmap_rc != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(unmap_rc, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: rollback cuMemUnmap(%zu) failed: %s\n",
            c.size, err_str ? err_str : "unknown");
        break;
      }
      chunks.pop_back();
      mapped_bytes = c.offset;
      g_kv_vmm_live_bytes.fetch_sub(
          static_cast<uint64_t>(c.size), std::memory_order_acq_rel);
      CUresult rel_rc = cuMemRelease(c.handle);
      if (rel_rc != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(rel_rc, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: rollback cuMemRelease(%zu) failed: %s\n",
            c.size, err_str ? err_str : "unknown");
      }
    }
  }

  void reclaim_tail_locked() noexcept {
    const size_t max_view = active_view_bytes.empty()
        ? 0
        : *active_view_bytes.rbegin();
    const size_t keep_bytes = std::max(target_mapped_bytes, max_view);
    bool synced_alloc_stream = false;
    while (!chunks.empty() && chunks.back().offset >= keep_bytes) {
      if (!synced_alloc_stream) {
        try {
          auto& s = cuda_alloc_stream();
          std::lock_guard<std::mutex> slock(s.mu);
          if (s.kv_alloc_pending && s.stream != nullptr) {
            mlx::core::cu::device(s.dev).make_current();
            cudaError_t sync_err = (g_vmm_test_fault & kVmmFaultAllocSync) != 0
                ? cudaErrorUnknown
                : cudaStreamSynchronize(s.stream);
            if (sync_err != cudaSuccess) {
              std::fprintf(
                  stderr,
                  "[MLX] mlx_cuda_kv_vmm: pre-unmap alloc stream sync failed: %s\n",
                  cudaGetErrorString(sync_err));
              return;
            }
            s.kv_alloc_pending = false;
          }
        } catch (...) {
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_vmm: pre-unmap alloc stream sync threw; deferring unmap\n");
          return;
        }
        synced_alloc_stream = true;
      }
      try {
        mlx::core::cu::device(dev).make_current();
      } catch (...) {
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: pre-unmap make_current failed; deferring unmap\n");
        return;
      }
      const VmmChunk c = chunks.back();
      CUresult unmap_rc = (g_vmm_test_fault & kVmmFaultUnmap) != 0
          ? CUDA_ERROR_UNKNOWN
          : cuMemUnmap(base + c.offset, c.size);
      if (unmap_rc != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(unmap_rc, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: cuMemUnmap(%zu) failed: %s\n",
            c.size, err_str ? err_str : "unknown");
        break;
      }
      chunks.pop_back();
      mapped_bytes = c.offset;
      g_kv_vmm_live_bytes.fetch_sub(
          static_cast<uint64_t>(c.size), std::memory_order_acq_rel);
      CUresult rel_rc = cuMemRelease(c.handle);
      if (rel_rc != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(rel_rc, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: cuMemRelease(%zu) failed: %s\n",
            c.size, err_str ? err_str : "unknown");
      }
    }
  }

  size_t reclaimable_cutoff_bytes_locked() const noexcept {
    if (chunks.empty()) {
      return 0;
    }
    const size_t tail_offset = chunks.back().offset;
    if (tail_offset == 0) {
      return 0;
    }
    // Highest active view excluding one entry for the pool's own current view.
    size_t max_other_view = 0;
    bool skipped_self = false;
    for (auto it = active_view_bytes.rbegin(); it != active_view_bytes.rend();
         ++it) {
      if (!skipped_self && *it == target_mapped_bytes) {
        skipped_self = true;
        continue;
      }
      max_other_view = *it;
      break;
    }
    if (tail_offset < max_other_view) {
      return 0;
    }
    return tail_offset;
  }

  CUresult create_chunk_with_oom_retry(
      CUmemGenericAllocationHandle* out_handle,
      size_t chunk_size,
      const CUmemAllocationProp& prop,
      uint32_t* out_oom_retries) {
    mlx::core::cu::device(dev).make_current();
    CUresult err = cuMemCreate(out_handle, chunk_size, &prop, 0);
    if (err != CUDA_ERROR_OUT_OF_MEMORY) {
      return err;
    }
    g_kv_oom_retries.fetch_add(1, std::memory_order_relaxed);
    if (out_oom_retries != nullptr) {
      ++(*out_oom_retries);
    }
    // Step 1: Sync alloc stream to drain pending async frees.
    {
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> slock(s.mu);
      if (s.stream != nullptr) {
        mlx::core::cu::device(s.dev).make_current();
        if (cudaStreamSynchronize(s.stream) == cudaSuccess) {
          s.kv_alloc_pending = false;
        }
      }
    }
    mlx::core::cu::device(dev).make_current();
    err = cuMemCreate(out_handle, chunk_size, &prop, 0);
    if (err != CUDA_ERROR_OUT_OF_MEMORY) {
      return err;
    }
    // Step 2: Reclaim MLX's buffer cache.
    mlx::core::clear_cache();
    mlx::core::cu::device(dev).make_current();
    std::fprintf(
        stderr,
        "[MLX] mlx_cuda_kv_vmm: OOM retry after clear_cache (%zu bytes)\n",
        chunk_size);
    err = cuMemCreate(out_handle, chunk_size, &prop, 0);
    if (err != CUDA_ERROR_OUT_OF_MEMORY) {
      return err;
    }
    // Step 3: Trim default CUDA mempool back to OS/WDDM.
    {
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> slock(s.mu);
      if (s.stream != nullptr) {
        mlx::core::cu::device(s.dev).make_current();
        if (cudaStreamSynchronize(s.stream) == cudaSuccess) {
          s.kv_alloc_pending = false;
        }
      }
    }
    mlx::core::cu::device(dev).make_current();
    if (mlx::core::cu::device(dev).memory_pools()) {
      cudaMemPool_t mempool = nullptr;
      if (cudaDeviceGetDefaultMemPool(&mempool, dev) == cudaSuccess &&
          mempool != nullptr) {
        cudaMemPoolTrimTo(mempool, 0);
      }
      cudaGetLastError();
    }
    return cuMemCreate(out_handle, chunk_size, &prop, 0);
  }

  bool map_up_to_locked(size_t need_mapped, uint32_t* out_oom_retries) {
    if (need_mapped > va_size) {
      return false;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;

    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    for (auto& c : chunks) {
      if (c.offset >= need_mapped) {
        break;
      }
      if (!c.access_set) {
        mlx::core::cu::device(dev).make_current();
        CUresult err = (g_vmm_test_fault & kVmmFaultSetAccess) != 0
            ? CUDA_ERROR_UNKNOWN
            : cuMemSetAccess(base + c.offset, c.size, &access, 1);
        if (err != CUDA_SUCCESS) {
          const char* err_str = nullptr;
          cuGetErrorString(err, &err_str);
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_vmm: cuMemSetAccess retry(%zu) failed: %s\n",
              c.size, err_str ? err_str : "unknown");
          return false;
        }
        c.access_set = true;
      }
    }

    if (need_mapped <= mapped_bytes) {
      return true;
    }
    if (max_chunk_bytes == 0) {
      return false;
    }

    const size_t initial_chunks = chunks.size();
    const size_t total_remaining = need_mapped - mapped_bytes;
    const size_t extra_chunks =
        (total_remaining - 1) / max_chunk_bytes + 1;
    chunks.reserve(initial_chunks + extra_chunks);

    while (mapped_bytes < need_mapped) {
      const size_t remaining = need_mapped - mapped_bytes;
      const size_t chunk_size = std::min(remaining, max_chunk_bytes);
      CUmemGenericAllocationHandle handle = 0;
      CUresult err = create_chunk_with_oom_retry(
          &handle, chunk_size, prop, out_oom_retries);
      if (err != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(err, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: cuMemCreate(%zu) failed: %s\n",
            chunk_size, err_str ? err_str : "unknown");
        rollback_chunks_locked(initial_chunks);
        return false;
      }
      err = cuMemMap(base + mapped_bytes, chunk_size, 0, handle, 0);
      if (err != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(err, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: cuMemMap(%zu) failed: %s\n",
            chunk_size, err_str ? err_str : "unknown");
        cuMemRelease(handle);
        rollback_chunks_locked(initial_chunks);
        return false;
      }
      chunks.push_back(VmmChunk{handle, mapped_bytes, chunk_size, false});
      mapped_bytes += chunk_size;
      g_kv_vmm_live_bytes.fetch_add(
          static_cast<uint64_t>(chunk_size), std::memory_order_acq_rel);
      err = (g_vmm_test_fault & kVmmFaultSetAccess) != 0
          ? CUDA_ERROR_UNKNOWN
          : cuMemSetAccess(base + chunks.back().offset, chunk_size, &access, 1);
      if (err != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(err, &err_str);
        std::fprintf(
            stderr,
            "[MLX] mlx_cuda_kv_vmm: cuMemSetAccess(%zu) failed: %s\n",
            chunk_size, err_str ? err_str : "unknown");
        rollback_chunks_locked(initial_chunks);
        return false;
      }
      chunks.back().access_set = true;
    }
    return true;
  }
};

struct VmmViewRegGuard {
  std::shared_ptr<CudaVmmPlane> plane;
  size_t view_mapped_bytes{0};
  bool active{true};

  ~VmmViewRegGuard() noexcept {
    if (!active || !plane) {
      return;
    }
    try {
      std::lock_guard<std::mutex> lock(plane->mu);
      auto it = plane->active_view_bytes.find(view_mapped_bytes);
      if (it != plane->active_view_bytes.end()) {
        plane->active_view_bytes.erase(it);
      }
      plane->reclaim_tail_locked();
    } catch (...) {
    }
  }
};

mlx_array* make_vmm_view_after_reg(std::shared_ptr<CudaVmmPlane> plane,
                                   size_t logical_bytes,
                                   size_t view_mapped_bytes,
                                   mlx::core::Shape target,
                                   mlx::core::Dtype dtype) {
  VmmViewRegGuard reg_guard{plane, view_mapped_bytes, true};
  auto cbuf = std::make_unique<mlx::core::cu::CudaBuffer>(
      mlx::core::cu::CudaBuffer{
          reinterpret_cast<void*>(plane->base), logical_bytes, plane->dev});
  auto plane_ref = std::move(plane);
  mlx::core::allocator::Data data_owner(
      mlx::core::allocator::Buffer(cbuf.get()),
      [plane_ref = std::move(plane_ref),
       view_mapped_bytes](mlx::core::allocator::Buffer b) noexcept {
        auto* cb = static_cast<mlx::core::cu::CudaBuffer*>(b.ptr());
        if (cb != nullptr) {
          if (cb->device < 0 && cb->data != nullptr &&
              cb->data != reinterpret_cast<void*>(plane_ref->base)) {
            if (supports_managed_memory_local()) {
              cudaFree(cb->data);
            } else {
              cudaFreeHost(cb->data);
            }
          }
          delete cb;
        }
        try {
          std::lock_guard<std::mutex> lock(plane_ref->mu);
          auto it = plane_ref->active_view_bytes.find(view_mapped_bytes);
          if (it != plane_ref->active_view_bytes.end()) {
            plane_ref->active_view_bytes.erase(it);
          }
          plane_ref->reclaim_tail_locked();
        } catch (...) {
        }
      });
  cbuf.release();
  reg_guard.active = false;
  array a(std::move(data_owner), std::move(target), dtype);
  return wrap(std::move(a));
}
#endif

#ifdef MLX_NODE_CUDA_ENABLED
bool cuda_kv_copy_d2h_batch_impl(const mlx_array* const* srcs,
                                 const size_t* src_offsets,
                                 void* const* host_dsts,
                                 const size_t* nbytes,
                                 size_t count,
                                 bool sync_compute_stream,
                                 const char* label) {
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
    if (sync_compute_stream) {
      mlx::core::cu::get_command_encoder(gpu_stream).synchronize();
    }

    std::vector<ResolvedKvCopy> ops;
    ops.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const size_t len = nbytes[i];
      void* src_ptr = nullptr;
      int src_device = -1;
      if (!resolve_kv_array_slice(
              reinterpret_cast<const array*>(srcs[i]), src_offsets[i], len,
              src_ptr, &src_device)) {
        return false;
      }
      if (len > 0 && host_dsts[i] == nullptr) {
        return false;
      }
      ops.push_back(ResolvedKvCopy{host_dsts[i], src_ptr, len, src_device});
    }
    return execute_batched_kv_d2h(gpu_stream.device.index, ops, label);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] %s: %s\n", label, e.what());
    return false;
  } catch (...) {
    return false;
  }
}

bool cuda_kv_copy_h2d_batch_impl(mlx_array* const* dsts,
                                 const size_t* dst_offsets,
                                 const void* const* host_srcs,
                                 const size_t* nbytes,
                                 size_t count,
                                 bool sync_compute_stream,
                                 const char* label) {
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
    if (sync_compute_stream) {
      mlx::core::cu::get_command_encoder(gpu_stream).synchronize();
    }

    std::vector<ResolvedKvCopy> ops;
    ops.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const size_t len = nbytes[i];
      void* dst_ptr = nullptr;
      int dst_device = -1;
      if (!resolve_kv_array_slice(
              reinterpret_cast<const array*>(dsts[i]), dst_offsets[i], len,
              dst_ptr, &dst_device)) {
        return false;
      }
      if (len > 0 && host_srcs[i] == nullptr) {
        return false;
      }
      ops.push_back(ResolvedKvCopy{dst_ptr, host_srcs[i], len, dst_device});
    }
    return execute_batched_kv_h2d(gpu_stream.device.index, ops, label);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] %s: %s\n", label, e.what());
    return false;
  } catch (...) {
    return false;
  }
}
#endif

}  // namespace

struct mlx_cuda_vmm_plane {
#ifdef MLX_NODE_CUDA_ENABLED
  std::shared_ptr<CudaVmmPlane> impl;
#else
  int unused{0};
#endif
};

#ifdef MLX_NODE_CUDA_ENABLED
void mlx_cuda_register_workspace_cleaner(void (*fn)()) {
  if (fn == nullptr) {
    return;
  }
  auto& reg = workspace_cleaner_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  if (std::find(reg.cleaners.begin(), reg.cleaners.end(), fn) ==
      reg.cleaners.end()) {
    reg.cleaners.push_back(fn);
  }
}
#endif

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
    s.kv_alloc_pending = false;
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
    s.kv_alloc_pending = false;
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

// Allocate `count` row-contiguous uninitialized leaf arrays directly in CUDA
// device memory (`device == 0`, `cudaMallocAsync`) under ONE alloc-stream lock
// and ONE `cudaStreamSynchronize`. On OOM at item `i`, stops queueing, syncs
// `0..i`, leaves `outputs[i..count] == nullptr`, and returns `i`.
size_t mlx_array_alloc_gpu_uninit_batch(const int64_t* const* shapes,
                                        const size_t* ndims,
                                        const int32_t* dtypes,
                                        mlx_array** outputs,
                                        size_t count) {
  if (outputs != nullptr) {
    for (size_t i = 0; i < count; ++i) {
      outputs[i] = nullptr;
    }
  }
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (count == 0 || !mlx::core::cu::is_available() || shapes == nullptr ||
        ndims == nullptr || dtypes == nullptr || outputs == nullptr) {
      return 0;
    }
    struct AllocSpec {
      mlx::core::Shape target;
      mlx::core::Dtype dtype{mlx::core::float32};
      size_t bytes{0};
    };
    std::vector<AllocSpec> specs;
    specs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const size_t ndim = ndims[i];
      const int64_t* shape = shapes[i];
      const int32_t dtype_code = dtypes[i];
      if ((ndim > 0 && shape == nullptr) || !known_dtype_code(dtype_code)) {
        return 0;
      }
      auto dtype = to_mlx_dtype(dtype_code);
      mlx::core::Shape target;
      target.reserve(ndim);
      size_t numel = 1;
      for (size_t d_idx = 0; d_idx < ndim; ++d_idx) {
        if (shape[d_idx] <= 0 ||
            shape[d_idx] > std::numeric_limits<mlx::core::ShapeElem>::max()) {
          return 0;
        }
        const size_t d = static_cast<size_t>(shape[d_idx]);
        if (numel > std::numeric_limits<size_t>::max() / d) {
          return 0;
        }
        numel *= d;
        target.push_back(static_cast<mlx::core::ShapeElem>(shape[d_idx]));
      }
      if (numel > std::numeric_limits<size_t>::max() / dtype.size()) {
        return 0;
      }
      specs.push_back(AllocSpec{std::move(target), dtype, numel * dtype.size()});
    }

    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    struct PendingAlloc {
      size_t idx;
      mlx::core::allocator::Data data_owner;
    };
    std::vector<PendingAlloc> pending;
    pending.reserve(count);
    {
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      cudaStream_t stream = s.ensure(dev_idx);
      for (size_t i = 0; i < count; ++i) {
        mlx::core::allocator::Buffer buf{nullptr};
        try {
          buf = mlx::core::cu::allocator().malloc_async(
              specs[i].bytes, dev_idx, stream);
        } catch (...) {
          cudaGetLastError();
          break;
        }
        if (buf.ptr() == nullptr) {
          cudaGetLastError();
          break;
        }
        mlx::core::allocator::Data data_owner(
            buf, [](mlx::core::allocator::Buffer b) {
              mlx::core::allocator::allocator().free(b);
            });
        pending.push_back(PendingAlloc{i, std::move(data_owner)});
      }
      if (pending.empty()) {
        return 0;
      }
      cudaError_t err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        std::fprintf(
            stderr,
            "[MLX] array_alloc_gpu_uninit_batch: cudaStreamSynchronize failed: %s\n",
            cudaGetErrorString(err));
        return 0;
      }
      s.kv_alloc_pending = false;
    }

    size_t produced = 0;
    for (auto& p : pending) {
      array a(
          std::move(p.data_owner),
          std::move(specs[p.idx].target),
          specs[p.idx].dtype);
      outputs[p.idx] = wrap(std::move(a));
      ++produced;
    }
    return produced;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] array_alloc_gpu_uninit_batch: %s\n", e.what());
    for (size_t i = 0; i < count; ++i) {
      if (outputs[i] != nullptr) {
        delete reinterpret_cast<array*>(outputs[i]);
        outputs[i] = nullptr;
      }
    }
    return 0;
  } catch (...) {
    for (size_t i = 0; i < count; ++i) {
      if (outputs[i] != nullptr) {
        delete reinterpret_cast<array*>(outputs[i]);
        outputs[i] = nullptr;
      }
    }
    return 0;
  }
#else
  (void)shapes;
  (void)ndims;
  (void)dtypes;
  (void)count;
  return 0;
#endif
}

// Promote a batch of settled, row-contiguous CUDA pinned-host arrays
// (`device == -1`) into CUDA device memory (`device >= 0`) under ONE
// `cuda_alloc_stream().mu` lock and ONE `cudaStreamSynchronize`.
// On OOM at item `i`, stops queueing, syncs `0..i`, leaves `outputs[i..count]`
// null, and returns the number of promoted arrays.
size_t mlx_array_ensure_cuda_device_batch(mlx_array* const* inputs,
                                          mlx_array** outputs,
                                          size_t count) {
  if (outputs != nullptr) {
    for (size_t i = 0; i < count; ++i) {
      outputs[i] = nullptr;
    }
  }
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (count == 0 || !mlx::core::cu::is_available() || inputs == nullptr ||
        outputs == nullptr) {
      return 0;
    }
    struct EligibleItem {
      size_t idx;
      const array* arr;
      const void* src_ptr;
      size_t bytes;
    };
    std::vector<EligibleItem> items;
    items.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (inputs[i] == nullptr) {
        continue;
      }
      auto* arr = reinterpret_cast<array*>(inputs[i]);
      const auto* src_cbuf = eligible_cuda_host_buffer(arr);
      if (src_cbuf == nullptr) {
        continue;
      }
      const void* src_ptr =
          static_cast<const char*>(src_cbuf->data) + arr->offset();
      items.push_back(EligibleItem{i, arr, src_ptr, arr->nbytes()});
    }
    if (items.empty()) {
      return 0;
    }

    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    struct PendingCopy {
      size_t idx;
      const array* src_arr;
      mlx::core::allocator::Data data_owner;
    };
    std::vector<PendingCopy> pending;
    pending.reserve(items.size());
    {
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      cudaStream_t stream = s.ensure(dev_idx);
      std::optional<mlx::core::allocator::Data> failed_owner;
      for (const auto& item : items) {
        mlx::core::allocator::Buffer buf{nullptr};
        try {
          buf = mlx::core::cu::allocator().malloc_async(
              item.bytes, dev_idx, stream);
        } catch (...) {
          cudaGetLastError();
          break;
        }
        if (buf.ptr() == nullptr) {
          cudaGetLastError();
          break;
        }
        mlx::core::allocator::Data data_owner(
            buf, [](mlx::core::allocator::Buffer b) {
              mlx::core::allocator::allocator().free(b);
            });
        auto* dst_cbuf = static_cast<mlx::core::cu::CudaBuffer*>(buf.ptr());
        cudaError_t err = cudaMemcpyAsync(
            dst_cbuf->data, item.src_ptr, item.bytes, cudaMemcpyDefault, stream);
        if (err != cudaSuccess) {
          std::fprintf(
              stderr,
              "[MLX] array_ensure_cuda_device_batch: cudaMemcpyAsync H2D failed: %s\n",
              cudaGetErrorString(err));
          failed_owner.emplace(std::move(data_owner));
          break;
        }
        pending.push_back(PendingCopy{item.idx, item.arr, std::move(data_owner)});
      }
      if (pending.empty() && !failed_owner) {
        return 0;
      }
      cudaError_t err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        std::fprintf(
            stderr,
            "[MLX] array_ensure_cuda_device_batch: cudaStreamSynchronize failed: %s\n",
            cudaGetErrorString(err));
        return 0;
      }
      s.kv_alloc_pending = false;
      failed_owner.reset();
      if (pending.empty()) {
        return 0;
      }
    }

    size_t promoted = 0;
    for (auto& p : pending) {
      array out(std::move(p.data_owner), p.src_arr->shape(), p.src_arr->dtype());
      outputs[p.idx] = wrap(std::move(out));
      ++promoted;
    }
    return promoted;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] array_ensure_cuda_device_batch: %s\n", e.what());
    for (size_t i = 0; i < count; ++i) {
      if (outputs[i] != nullptr) {
        delete reinterpret_cast<array*>(outputs[i]);
        outputs[i] = nullptr;
      }
    }
    return 0;
  } catch (...) {
    for (size_t i = 0; i < count; ++i) {
      if (outputs[i] != nullptr) {
        delete reinterpret_cast<array*>(outputs[i]);
        outputs[i] = nullptr;
      }
    }
    return 0;
  }
#else
  (void)inputs;
  (void)count;
  return 0;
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

// Allocate an external CUDA device KV plane directly via
// `cudaMallocAsync`/`cudaMalloc`, bypassing `cu::allocator()` so MLX's
// `active_memory_` does not double-count `LayerKVPool` (which is tracked as
// external memory via `mlx_core::cache_limit::register_pool`).
//
// Only the suffix `[zero_offset_bytes .. total_bytes)` is asynchronously
// zero-initialized via `cudaMemsetAsync`; pass `zero_offset_bytes == 0` for
// fresh pools and `old_plane_bytes` during `grow_to`/`shrink_to` where
// `[0 .. old_plane_bytes)` is immediately overwritten by `cudaMemcpyAsync`.
//
// `cudaMallocAsync` + `cudaMemsetAsync` are enqueued asynchronously on
// `cuda_alloc_stream()` with ZERO per-plane host sync (avoiding 40+ sequential
// WDDM sync stalls during pool creation and `grow_to()`). Callers flush once
// per batch via `mlx_cuda_kv_copy_d2d_batch` (either with the batched D2D
// copies in `grow_to`/`shrink_to`/`move_blocks`, or with `count == 0` in
// `LayerKVPool::new*`); `free_external_kv_plane` also runs `cudaFreeAsync` on
// the exact same `cuda_alloc_stream()`, preserving strict stream order on
// early error drops.
mlx_array* mlx_array_alloc_cuda_kv_plane_zero_from(const int64_t* shape,
                                                   size_t ndim,
                                                   int32_t dtype_code,
                                                   size_t zero_offset_bytes) {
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
      std::unique_lock<std::mutex> lock(s.mu);
      cudaStream_t stream = s.ensure(dev_idx);
      const bool use_pools = mlx::core::cu::device(dev_idx).memory_pools();
      cudaError_t err = use_pools ? cudaMallocAsync(&ptr, bytes, stream)
                                  : cudaMalloc(&ptr, bytes);
      if (err == cudaErrorMemoryAllocation) {
        g_kv_oom_retries.fetch_add(1, std::memory_order_relaxed);
        cudaGetLastError();
        // Step 1: Drain queued async frees on `stream` without trimming the
        // mempool back to OS/WDDM so recently freed old KV planes can be reused.
        if (use_pools) {
          if (cudaStreamSynchronize(stream) == cudaSuccess) {
            s.kv_alloc_pending = false;
          }
          err = cudaMallocAsync(&ptr, bytes, stream);
        }
        // Step 2: Reclaim MLX's `cu::allocator()` buffer cache (up to 8 GiB on
        // Windows WDDM). Release `s.mu` first to avoid lock-order inversion
        // with `cu::allocator().mutex_`.
        if (err == cudaErrorMemoryAllocation) {
          cudaGetLastError();
          lock.unlock();
          mlx::core::clear_cache();
          lock.lock();
          stream = s.ensure(dev_idx);
          std::fprintf(
              stderr,
              "[MLX] mlx_array_alloc_cuda_kv_plane: OOM retry after clear_cache (%zu bytes)\n",
              bytes);
          err = use_pools ? cudaMallocAsync(&ptr, bytes, stream)
                          : cudaMalloc(&ptr, bytes);
        }
        // Step 3: Last-resort mempool trim back to OS/WDDM.
        if (use_pools && err == cudaErrorMemoryAllocation) {
          cudaGetLastError();
          if (cudaStreamSynchronize(stream) == cudaSuccess) {
            s.kv_alloc_pending = false;
          }
          cudaMemPool_t mempool = nullptr;
          if (cudaDeviceGetDefaultMemPool(&mempool, dev_idx) == cudaSuccess &&
              mempool != nullptr) {
            cudaMemPoolTrimTo(mempool, 0);
          }
          err = cudaMallocAsync(&ptr, bytes, stream);
        }
      }
      if (err != cudaSuccess || ptr == nullptr) {
        if (err != cudaSuccess) {
          cudaGetLastError();
        }
        std::fprintf(stderr,
                     "[MLX] mlx_array_alloc_cuda_kv_plane: alloc failed (%zu bytes): %s\n",
                     bytes, cudaGetErrorString(err));
        return nullptr;
      }
      if (zero_offset_bytes < bytes) {
        const size_t zero_bytes = bytes - zero_offset_bytes;
        void* zero_ptr = static_cast<char*>(ptr) + zero_offset_bytes;
        err = cudaMemsetAsync(zero_ptr, 0, zero_bytes, stream);
        if (err != cudaSuccess) {
          if (use_pools) {
            cudaFreeAsync(ptr, stream);
          } else {
            cudaFree(ptr);
          }
          if (cudaStreamSynchronize(stream) == cudaSuccess) {
            s.kv_alloc_pending = false;
          }
          std::fprintf(stderr,
                       "[MLX] mlx_array_alloc_cuda_kv_plane: cudaMemsetAsync failed: %s\n",
                       cudaGetErrorString(err));
          return nullptr;
        }
      }
      s.kv_alloc_pending = true;
    }

    // Construct CudaBuffer & allocator::Data OUTSIDE `cuda_alloc_stream().mu`
    // so any exception cleanup never re-enters the stream mutex.
    RawCudaDeviceGuard ptr_guard{ptr, dev_idx};
    auto cbuf = std::make_unique<mlx::core::cu::CudaBuffer>(
        mlx::core::cu::CudaBuffer{ptr_guard.ptr, bytes, dev_idx});
    mlx::core::allocator::Data data_owner(
        mlx::core::allocator::Buffer(cbuf.get()), free_external_kv_plane);
    // `data_owner` now owns `cbuf` and unconditionally runs
    // `free_external_kv_plane` on destruction (including if `array(...)` or
    // `wrap(...)` throws), so this `fetch_add` pairs 1:1 with the final
    // deleter's `fetch_sub` across pool resize, pool drop, and retained views.
    cbuf.release();
    ptr_guard.release();
    g_kv_legacy_live_bytes.fetch_add(
        static_cast<uint64_t>(bytes), std::memory_order_acq_rel);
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
  (void)zero_offset_bytes;
  return nullptr;
#endif
}

mlx_array* mlx_array_alloc_cuda_kv_plane(const int64_t* shape,
                                         size_t ndim,
                                         int32_t dtype_code) {
  return mlx_array_alloc_cuda_kv_plane_zero_from(shape, ndim, dtype_code, 0);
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
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      if (s.kv_alloc_pending && s.stream != nullptr) {
        mlx::core::cu::device(s.dev).make_current();
        cudaError_t err = cudaStreamSynchronize(s.stream);
        if (err != cudaSuccess) {
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_copy_d2d_batch: flush cudaStreamSynchronize failed: %s\n",
              cudaGetErrorString(err));
          return false;
        }
        s.kv_alloc_pending = false;
      }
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
      ops.push_back(ResolvedKvCopy{dst_ptr, src_ptr, len, -1});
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
  return cuda_kv_copy_d2h_batch_impl(
      srcs, src_offsets, host_dsts, nbytes, count,
      /*sync_compute_stream=*/true, "mlx_cuda_kv_copy_d2h_batch");
#else
  (void)srcs;
  (void)src_offsets;
  (void)host_dsts;
  (void)nbytes;
  (void)count;
  return false;
#endif
}

// Batched D2H copy on `cuda_alloc_stream()` WITHOUT synchronizing MLX's
// default GPU compute stream.
//
// Safety contract: Caller MUST have already synchronized all GPU streams that
// read/write the source plane slices before invoking this function, and source
// slices must be disjoint from any work concurrently executing on `gpu_stream`.
// `execute_batched_kv_d2h` still synchronizes `cuda_alloc_stream()` before
// returning so host buffers are 100% populated on return.
bool mlx_cuda_kv_copy_d2h_batch_no_compute_sync(const mlx_array* const* srcs,
                                                const size_t* src_offsets,
                                                void* const* host_dsts,
                                                const size_t* nbytes,
                                                size_t count) {
#ifdef MLX_NODE_CUDA_ENABLED
  return cuda_kv_copy_d2h_batch_impl(
      srcs, src_offsets, host_dsts, nbytes, count,
      /*sync_compute_stream=*/false,
      "mlx_cuda_kv_copy_d2h_batch_no_compute_sync");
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
  return cuda_kv_copy_h2d_batch_impl(
      dsts, dst_offsets, host_srcs, nbytes, count,
      /*sync_compute_stream=*/true, "mlx_cuda_kv_copy_h2d_batch");
#else
  (void)dsts;
  (void)dst_offsets;
  (void)host_srcs;
  (void)nbytes;
  (void)count;
  return false;
#endif
}

// Batched H2D copy on `cuda_alloc_stream()` WITHOUT synchronizing MLX's
// default GPU compute stream.
//
// Safety contract: Caller MUST have already synchronized all GPU streams that
// read/write the destination plane slices before invoking this function, and
// destination slices must be disjoint from any work concurrently executing on
// `gpu_stream`. `execute_batched_kv_h2d` still synchronizes
// `cuda_alloc_stream()` before returning so device memory is 100% written
// before CPU returns and encodes subsequent kernels on `gpu_stream`.
bool mlx_cuda_kv_copy_h2d_batch_no_compute_sync(mlx_array* const* dsts,
                                                const size_t* dst_offsets,
                                                const void* const* host_srcs,
                                                const size_t* nbytes,
                                                size_t count) {
#ifdef MLX_NODE_CUDA_ENABLED
  return cuda_kv_copy_h2d_batch_impl(
      dsts, dst_offsets, host_srcs, nbytes, count,
      /*sync_compute_stream=*/false,
      "mlx_cuda_kv_copy_h2d_batch_no_compute_sync");
#else
  (void)dsts;
  (void)dst_offsets;
  (void)host_srcs;
  (void)nbytes;
  (void)count;
  return false;
#endif
}

// Allocate a CUDA device-resident leaf array (`device >= 0`) directly from raw
// host bytes using the persistent 4-slot pinned staging ring on
// `cuda_alloc_stream()`, avoiding per-tensor `cudaMallocHost`/`cudaFreeHost`
// and MLX's 16 KiB `move_to_device_memory` `encoder.synchronize()` cliff.
//
// - When `sync_after_copy == true`, drains only `cuda_alloc_stream()` on CPU
//   (`cudaEventSynchronize(last_done_event)`) before returning so the device
//   buffer is immediately visible to any host or cross-stream consumer.
// - When `sync_after_copy == false`, orders `default_stream(Device::gpu)` on
//   the GPU to wait for `last_done_event` via `cudaStreamWaitEvent` (avoiding
//   CPU stalls when `malloc_async` reuses a buffer with an in-flight
//   `alloc_event`), and updates `dst_cbuf->alloc_event` to a post-copy event
//   on `cuda_alloc_stream()` so MLX's allocator (`malloc_async` reuse,
//   `free_streams_` async free, and `move_to_unified_memory`) can never race
//   with the in-flight H2D DMA even if the returned array is dropped early.
//   Falls back to `cudaEventSynchronize(last_done_event)` if
//   `default_stream(Device::gpu)` is actively capturing a CUDA Graph, has no
//   command encoder on this thread, or CUDA memory pools are unavailable.
//
// Returns nullptr on non-CUDA builds, CPU default device, `nbytes <= 8`,
// invalid shape/dtype, or allocation failure (caller falls back cleanly).
mlx_array* mlx_array_from_host_bytes_cuda_pooled(const void* data,
                                                 size_t nbytes,
                                                 const int64_t* shape,
                                                 size_t ndim,
                                                 int32_t dtype_code,
                                                 bool sync_after_copy) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available() ||
        mlx::core::default_device() != mlx::core::Device::gpu ||
        data == nullptr || nbytes <= 8 || (ndim > 0 && shape == nullptr) ||
        !known_host_upload_dtype_code(dtype_code)) {
      return nullptr;
    }
    const auto dtype = host_upload_dtype_from_code(dtype_code);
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
    if (numel > std::numeric_limits<size_t>::max() / dtype.size() ||
        numel * dtype.size() != nbytes) {
      return nullptr;
    }

    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    cudaStream_t stream = s.ensure(dev_idx);

    auto buf = mlx::core::cu::allocator().malloc_async(nbytes, dev_idx, stream);
    if (buf.ptr() == nullptr) {
      cudaGetLastError();
      return nullptr;
    }
    mlx::core::allocator::Data data_owner(
        buf, [](mlx::core::allocator::Buffer b) {
          mlx::core::allocator::allocator().free(b);
        });
    auto* dst_cbuf = static_cast<mlx::core::cu::CudaBuffer*>(buf.ptr());
    if (dst_cbuf == nullptr || dst_cbuf->device < 0 ||
        dst_cbuf->data == nullptr) {
      return nullptr;
    }

    const auto* src_bytes = static_cast<const uint8_t*>(data);
    auto* dst_bytes = static_cast<uint8_t*>(dst_cbuf->data);
    size_t off = 0;
    cudaEvent_t last_done_event = nullptr;
    while (off < nbytes) {
      const size_t slot_idx = s.upload_ring_cursor++ % kUploadRingSlots;
      const size_t remaining = nbytes - off;
      const size_t slot_cap = s.ensure_upload_slot_locked(slot_idx, remaining);
      if (slot_cap == 0) {
        if (off > 0) {
          cudaStreamSynchronize(stream);
          s.clear_upload_in_flight_locked();
          s.kv_alloc_pending = false;
        }
        return nullptr;
      }
      auto& slot = s.upload_ring[slot_idx];
      if (slot.in_flight) {
        cudaError_t wait_err = cudaEventSynchronize(slot.done_event);
        if (wait_err != cudaSuccess) {
          cudaStreamSynchronize(stream);
          s.clear_upload_in_flight_locked();
          s.kv_alloc_pending = false;
          return nullptr;
        }
        slot.in_flight = false;
      }
      const size_t chunk = std::min(remaining, slot_cap);
      std::memcpy(slot.ptr, src_bytes + off, chunk);
      cudaError_t err = cudaMemcpyAsync(
          dst_bytes + off, slot.ptr, chunk, cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) {
        cudaStreamSynchronize(stream);
        s.clear_upload_in_flight_locked();
        s.kv_alloc_pending = false;
        std::fprintf(
            stderr,
            "[MLX] mlx_array_from_host_bytes_cuda_pooled: cudaMemcpyAsync H2D failed: %s\n",
            cudaGetErrorString(err));
        return nullptr;
      }
      err = cudaEventRecord(slot.done_event, stream);
      if (err != cudaSuccess) {
        cudaStreamSynchronize(stream);
        s.clear_upload_in_flight_locked();
        s.kv_alloc_pending = false;
        return nullptr;
      }
      slot.in_flight = true;
      last_done_event = slot.done_event;
      s.upload_pending = true;
      off += chunk;
    }

    if (last_done_event != nullptr) {
      bool ordered_on_gpu = false;
      if (!sync_after_copy && mlx::core::cu::device(dev_idx).memory_pools()) {
        // Order `default_stream(Device::gpu)` on the GPU to wait for
        // `last_done_event` without stalling the CPU. Guard with
        // `cudaStreamIsCapturing` so we never inject an external stream wait
        // while a CUDA Graph capture is active on `default_cuda_stream`.
        cudaStream_t default_cuda_stream = nullptr;
        try {
          const auto gpu_stream =
              mlx::core::default_stream(mlx::core::Device::gpu);
          default_cuda_stream =
              mlx::core::cu::get_command_encoder(gpu_stream).stream();
        } catch (...) {
          default_cuda_stream = nullptr;
        }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (default_cuda_stream != nullptr &&
            cudaStreamIsCapturing(default_cuda_stream, &cap_status) ==
                cudaSuccess &&
            cap_status == cudaStreamCaptureStatusNone) {
          // Attach a post-H2D completion event on `cuda_alloc_stream()` to
          // `dst_cbuf->alloc_event` so MLX's allocator (`malloc_async` cache
          // reuse, `try_release_cuda_buffer` async free on `free_streams_`,
          // and `move_to_unified_memory` CPU readback) can never recycle,
          // free, or read `dst_cbuf->data` before the H2D DMA finishes — even
          // if the returned `array` is dropped before any compute kernel runs.
          cudaEvent_t old_ev = dst_cbuf->alloc_event;
          cudaEvent_t copy_ev = nullptr;
          const bool reuse_old =
              (old_ev != nullptr && cudaEventQuery(old_ev) == cudaSuccess);
          if (reuse_old) {
            copy_ev = old_ev;
          } else {
            if (old_ev != nullptr) {
              cudaGetLastError();  // clear cudaErrorNotReady
            }
            if (cudaEventCreateWithFlags(&copy_ev, cudaEventDisableTiming) !=
                cudaSuccess) {
              cudaGetLastError();
              copy_ev = nullptr;
            }
          }
          if (copy_ev != nullptr &&
              cudaEventRecord(copy_ev, stream) == cudaSuccess) {
            if (!reuse_old) {
              if (old_ev != nullptr) {
                // `malloc_async` already enqueued `cudaStreamWaitEvent(stream,
                // old_ev, 0)`. CUDA defers event destruction until pending
                // waits complete.
                cudaEventDestroy(old_ev);
              }
              dst_cbuf->alloc_event = copy_ev;
            }
            if (cudaStreamWaitEvent(default_cuda_stream, last_done_event, 0) ==
                cudaSuccess) {
              ordered_on_gpu = true;
            } else {
              cudaGetLastError();
            }
          } else {
            cudaGetLastError();
            if (!reuse_old && copy_ev != nullptr) {
              cudaEventDestroy(copy_ev);
            }
          }
        } else {
          cudaGetLastError();
        }
      }

      if (!ordered_on_gpu) {
        // Wait only for this upload's completion event on the isolated copy
        // stream (not MLX's compute stream), ensuring the device buffer is
        // visible to any subsequent compute kernel or host/cross-stream reader.
        cudaError_t err = cudaEventSynchronize(last_done_event);
        if (err != cudaSuccess) {
          std::fprintf(
              stderr,
              "[MLX] mlx_array_from_host_bytes_cuda_pooled: cudaEventSynchronize failed: %s\n",
              cudaGetErrorString(err));
          return nullptr;
        }
        s.clear_upload_in_flight_locked();
        s.kv_alloc_pending = false;
      }
    }

    try {
      array a(std::move(data_owner), std::move(target), dtype);
      return wrap(std::move(a));
    } catch (...) {
      if (!sync_after_copy) {
        cudaStreamSynchronize(stream);
        s.clear_upload_in_flight_locked();
        s.kv_alloc_pending = false;
      }
      throw;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_array_from_host_bytes_cuda_pooled: %s\n",
                 e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#else
  (void)data;
  (void)nbytes;
  (void)shape;
  (void)ndim;
  (void)dtype_code;
  (void)sync_after_copy;
  return nullptr;
#endif
}

// Drain any queued async pooled H2D uploads on `cuda_alloc_stream()` so all
// uploaded device buffers are visible to MLX's default GPU stream.
// Fast-paths out with zero CUDA calls when no upload is pending.
bool mlx_cuda_flush_upload_stream() {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.upload_pending || s.stream == nullptr) {
      return true;
    }
    if (s.dev >= 0) {
      mlx::core::cu::device(s.dev).make_current();
    }
    cudaError_t err = cudaStreamSynchronize(s.stream);
    if (err != cudaSuccess) {
      std::fprintf(
          stderr,
          "[MLX] mlx_cuda_flush_upload_stream: cudaStreamSynchronize failed: %s\n",
          cudaGetErrorString(err));
      return false;
    }
    s.clear_upload_in_flight_locked();
    s.kv_alloc_pending = false;
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_cuda_flush_upload_stream: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
#else
  return true;
#endif
}

// Drain pending pooled H2D uploads and free the pinned upload staging ring.
// Fast-paths out with zero CUDA calls when nothing is allocated/pending.
void mlx_cuda_release_upload_staging() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.upload_pending && !s.has_upload_staging_locked()) {
      return;
    }
    if (s.dev >= 0) {
      mlx::core::cu::device(s.dev).make_current();
    }
    s.release_upload_staging_locked();
  } catch (...) {
  }
#endif
}

// Release reusable CUDA pinned/device KV transfer staging buffers.
// Fast-paths out with zero CUDA calls when all staging pointers are null
// so CPU-only hosts or processes that never ran KV transfers never initialize
// a CUDA context.
void mlx_cuda_release_kv_staging() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.kv_alloc_pending && !s.upload_pending &&
        !s.has_upload_staging_locked() && s.pinned_stage == nullptr &&
        s.dev_stage == nullptr && s.pinned_descs == nullptr &&
        s.dev_descs == nullptr) {
      return;
    }
    if (s.dev >= 0) {
      mlx::core::cu::device(s.dev).make_current();
    }
    s.release_staging_locked();
  } catch (...) {
  }
#endif
}

void mlx_cuda_release_static_workspaces() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    std::vector<void (*)()> snapshot;
    {
      auto& reg = workspace_cleaner_registry();
      std::lock_guard<std::mutex> lock(reg.mu);
      snapshot = reg.cleaners;
    }
    for (auto fn : snapshot) {
      try {
        fn();
      } catch (...) {
      }
    }
  } catch (...) {
  }
#endif
}

// Return total bytes currently retained by the CUDA batched KV transfer
// staging buffers (pinned host + device staging + pinned/device descriptors).
// Returns 0 on non-CUDA builds or when released / unallocated (without
// initializing a CUDA stream or context).
size_t mlx_cuda_kv_staging_bytes() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.pinned_stage_cap + s.dev_stage_cap +
        (s.pinned_descs_cap + s.dev_descs_cap) * sizeof(KvStageDesc);
  } catch (...) {
    return 0;
  }
#else
  return 0;
#endif
}

// Temporarily raise the default CUDA mempool's `ReleaseThreshold` to
// `UINT64_MAX` while a batched KV pool resize is in flight so intermediate
// `cudaStreamSynchronize` calls keep freed old KV planes warm inside the
// mempool for subsequent batches to reuse without OS/WDDM unmap/remap stalls.
// Must be paired with `mlx_cuda_kv_mempool_end_resize()` iff this returns true.
bool mlx_cuda_kv_mempool_begin_resize() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return false;
    }
    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    if (!mlx::core::cu::device(dev_idx).memory_pools()) {
      return false;
    }
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.resize_mempool_depth > 0) {
      if (s.resize_mempool_dev != dev_idx) {
        return false;
      }
      ++s.resize_mempool_depth;
      return true;
    }
    mlx::core::cu::device(dev_idx).make_current();
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, dev_idx) != cudaSuccess ||
        pool == nullptr) {
      cudaGetLastError();
      return false;
    }
    uint64_t prev = 0;
    if (cudaMemPoolGetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &prev) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    uint64_t hold = std::numeric_limits<uint64_t>::max();
    if (cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &hold) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    s.resize_mempool_dev = dev_idx;
    s.resize_mempool_prev_threshold = prev;
    s.resize_mempool_saved = true;
    s.resize_mempool_depth = 1;
    return true;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

// Restore the default CUDA mempool's `ReleaseThreshold` saved by
// `mlx_cuda_kv_mempool_begin_resize()`.
void mlx_cuda_kv_mempool_end_resize() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.resize_mempool_depth == 0) {
      return;
    }
    --s.resize_mempool_depth;
    if (s.resize_mempool_depth == 0 && s.resize_mempool_saved) {
      const int dev_idx = s.resize_mempool_dev;
      uint64_t prev = s.resize_mempool_prev_threshold;
      s.resize_mempool_saved = false;
      s.resize_mempool_dev = -1;
      mlx::core::cu::device(dev_idx).make_current();
      cudaMemPool_t pool = nullptr;
      if (cudaDeviceGetDefaultMemPool(&pool, dev_idx) == cudaSuccess &&
          pool != nullptr) {
        cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &prev);
      }
      cudaGetLastError();
    }
  } catch (...) {
  }
#endif
}

// Configure the steady-state `cudaMemPoolAttrReleaseThreshold` on the active
// GPU's default CUDA mempool.
//
// If one or more `LayerKVPool` resizes are currently holding the threshold at
// `UINT64_MAX` on the same device (`s.resize_mempool_depth > 0`), update the
// saved restore value instead of clobbering `UINT64_MAX`, so
// `mlx_cuda_kv_mempool_end_resize()` restores this threshold when the resize
// finishes.
//
// Returns true on success; false on non-CUDA builds, devices without memory
// pool support, or CUDA API errors.
bool mlx_cuda_set_default_mempool_release_threshold(
    uint64_t threshold_bytes) noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return false;
    }
    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    if (!mlx::core::cu::device(dev_idx).memory_pools()) {
      return false;
    }
    auto& s = cuda_alloc_stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.resize_mempool_depth > 0 && s.resize_mempool_dev == dev_idx) {
      s.resize_mempool_prev_threshold = threshold_bytes;
      s.resize_mempool_saved = true;
      return true;
    }
    mlx::core::cu::device(dev_idx).make_current();
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, dev_idx) != cudaSuccess ||
        pool == nullptr) {
      cudaGetLastError();
      return false;
    }
    uint64_t val = threshold_bytes;
    if (cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &val) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return true;
  } catch (...) {
    return false;
  }
#else
  (void)threshold_bytes;
  return false;
#endif
}

bool mlx_cuda_configure_mempool_for_inference() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  return mlx_cuda_set_default_mempool_release_threshold(
      std::numeric_limits<uint64_t>::max());
#else
  return false;
#endif
}

// Explicitly trim the active GPU's default CUDA mempool down to at most
// `min_bytes_to_keep` reserved bytes (ignoring `ReleaseThreshold`), returning
// unused segments to the OS/WDDM. Called after `mlx_clear_cache()` on explicit
// drains (model unload, idle release, OOM recovery) so raising
// `ReleaseThreshold` never prevents OS memory reclamation.
//
// Returns true on success; false on non-CUDA builds, devices without memory
// pool support, or CUDA API errors.
bool mlx_cuda_trim_default_mempool(uint64_t min_bytes_to_keep) noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (!mlx::core::cu::is_available()) {
      return false;
    }
    const int dev_idx =
        mlx::core::default_stream(mlx::core::Device::gpu).device.index;
    if (!mlx::core::cu::device(dev_idx).memory_pools()) {
      return false;
    }
    {
      auto& s = cuda_alloc_stream();
      std::lock_guard<std::mutex> lock(s.mu);
      if (s.stream != nullptr && s.dev == dev_idx && s.kv_alloc_pending) {
        mlx::core::cu::device(dev_idx).make_current();
        if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
          cudaGetLastError();
          return false;
        }
        s.kv_alloc_pending = false;
      }
    }
    mlx::core::cu::device(dev_idx).make_current();
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, dev_idx) != cudaSuccess ||
        pool == nullptr) {
      cudaGetLastError();
      return false;
    }
    const size_t keep = static_cast<size_t>(std::min<uint64_t>(
        min_bytes_to_keep,
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
    if (cudaMemPoolTrimTo(pool, keep) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return true;
  } catch (...) {
    return false;
  }
#else
  (void)min_bytes_to_keep;
  return false;
#endif
}

// Monotonic count of `cudaErrorMemoryAllocation` retries observed inside
// `mlx_array_alloc_cuda_kv_plane_zero_from`.
uint64_t mlx_cuda_kv_oom_retry_count() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  return g_kv_oom_retries.load(std::memory_order_relaxed);
#else
  return 0;
#endif
}

bool mlx_cuda_kv_vmm_is_supported() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (vmm_disabled_by_env()) {
      return false;
    }
    return probe_cuda_vmm().supported;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

size_t mlx_cuda_kv_vmm_granularity() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    const auto& p = probe_cuda_vmm();
    return p.supported ? p.gran_min : 0;
  } catch (...) {
    return 0;
  }
#else
  return 0;
#endif
}

size_t mlx_cuda_kv_vmm_max_chunk_bytes() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  return kVmmMaxChunkBytes;
#else
  return 0;
#endif
}

mlx_cuda_vmm_plane* mlx_cuda_kv_vmm_plane_create(const int64_t* shape,
                                                 size_t ndim,
                                                 int32_t dtype_code,
                                                 size_t max_bytes,
                                                 mlx_array** out_view) {
  if (out_view != nullptr) {
    *out_view = nullptr;
  }
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (out_view == nullptr || max_bytes == 0 ||
        !mlx_cuda_kv_vmm_is_supported()) {
      return nullptr;
    }
    const auto& probe = probe_cuda_vmm();
    if (!probe.supported || probe.gran_min == 0) {
      return nullptr;
    }
    mlx::core::Shape target;
    mlx::core::Dtype dtype = mlx::core::float32;
    size_t initial_bytes = 0;
    if (!parse_kv_shape(shape, ndim, dtype_code, target, dtype, initial_bytes)) {
      return nullptr;
    }
    if (initial_bytes > max_bytes) {
      return nullptr;
    }
    const size_t va_size = align_up_vmm(max_bytes, probe.gran_min);
    const size_t initial_mapped = align_up_vmm(initial_bytes, probe.gran_min);
    const size_t chunk_cap = vmm_max_chunk_bytes(probe.gran_min);
    if (va_size == 0 || initial_mapped == 0 || initial_mapped > va_size ||
        chunk_cap == 0) {
      return nullptr;
    }

    const int dev_idx = probe.dev;
    mlx::core::cu::device(dev_idx).make_current();
    CUdeviceptr base = 0;
    CUresult cu_err = cuMemAddressReserve(&base, va_size, probe.gran_min, 0, 0);
    if (cu_err != CUDA_SUCCESS || base == 0) {
      const char* err_str = nullptr;
      cuGetErrorString(cu_err, &err_str);
      std::fprintf(
          stderr,
          "[MLX] mlx_cuda_kv_vmm_plane_create: cuMemAddressReserve(%zu) failed: %s\n",
          va_size, err_str ? err_str : "unknown");
      return nullptr;
    }

    auto plane = std::make_shared<CudaVmmPlane>();
    plane->dev = dev_idx;
    plane->base = base;
    plane->va_size = va_size;
    plane->max_bytes = max_bytes;
    plane->gran_min = probe.gran_min;
    plane->max_chunk_bytes = chunk_cap;

    {
      std::lock_guard<std::mutex> lock(plane->mu);
      if (!plane->map_up_to_locked(initial_mapped, nullptr)) {
        return nullptr;
      }
      {
        auto& s = cuda_alloc_stream();
        std::lock_guard<std::mutex> slock(s.mu);
        cudaStream_t stream = s.ensure(dev_idx);
        cudaError_t err = cudaMemsetAsync(
            reinterpret_cast<void*>(plane->base), 0, initial_bytes, stream);
        if (err != cudaSuccess) {
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_vmm_plane_create: cudaMemsetAsync failed: %s\n",
              cudaGetErrorString(err));
          return nullptr;
        }
        s.kv_alloc_pending = true;
      }
      plane->logical_bytes = initial_bytes;
      plane->target_mapped_bytes = initial_mapped;
      plane->active_view_bytes.insert(initial_mapped);
    }

    auto holder = std::make_unique<mlx_cuda_vmm_plane>();
    mlx_array* view = make_vmm_view_after_reg(
        plane, initial_bytes, initial_mapped, std::move(target), dtype);
    holder->impl = std::move(plane);
    *out_view = view;
    return holder.release();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_cuda_kv_vmm_plane_create: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#else
  (void)shape;
  (void)ndim;
  (void)dtype_code;
  (void)max_bytes;
  return nullptr;
#endif
}

mlx_array* mlx_cuda_kv_vmm_plane_resize_ex(mlx_cuda_vmm_plane* plane_handle,
                                           const int64_t* new_shape,
                                           size_t ndim,
                                           int32_t dtype_code,
                                           size_t preserved_bytes,
                                           uint32_t* out_oom_retries,
                                           bool zero_new_bytes) {
  if (out_oom_retries != nullptr) {
    *out_oom_retries = 0;
  }
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (plane_handle == nullptr || !plane_handle->impl ||
        !mlx::core::cu::is_available()) {
      return nullptr;
    }
    mlx::core::Shape target;
    mlx::core::Dtype dtype = mlx::core::float32;
    size_t new_bytes = 0;
    if (!parse_kv_shape(new_shape, ndim, dtype_code, target, dtype, new_bytes)) {
      return nullptr;
    }
    auto plane = plane_handle->impl;
    if (new_bytes > plane->max_bytes || new_bytes > plane->va_size) {
      return nullptr;
    }
    const size_t new_target_mapped = align_up_vmm(new_bytes, plane->gran_min);
    if (new_target_mapped == 0 || new_target_mapped > plane->va_size) {
      return nullptr;
    }

    bool need_gpu_sync = false;
    {
      std::lock_guard<std::mutex> lock(plane->mu);
      need_gpu_sync = new_bytes < plane->logical_bytes ||
                      plane->mapped_bytes > new_target_mapped ||
                      (zero_new_bytes && preserved_bytes < plane->logical_bytes &&
                       new_bytes > preserved_bytes);
    }
    if (need_gpu_sync) {
      // Ensure no queued GPU kernel on MLX's default stream is still reading
      // or writing tail pages before unmapping or zero-reinitializing them.
      CudaGraphsEvalReadLock graphs_eval_lock;
      const auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
      mlx::core::cu::get_command_encoder(gpu_stream).synchronize();
    }

    {
      std::lock_guard<std::mutex> lock(plane->mu);
      const size_t old_logical = plane->logical_bytes;
      const size_t prev_chunks = plane->chunks.size();

      if (new_bytes > old_logical) {
        if (!plane->map_up_to_locked(new_target_mapped, out_oom_retries)) {
          return nullptr;
        }
      }

      const size_t zero_start = std::min(old_logical, preserved_bytes);
      if (zero_new_bytes && new_bytes > zero_start) {
        // Strictly zero-initialize newly mapped chunks, prior gran_min slack
        // bytes, AND any unshrunk tail bytes above `preserved_bytes` left over
        // from an earlier partial shrink failure.
        auto& s = cuda_alloc_stream();
        std::lock_guard<std::mutex> slock(s.mu);
        cudaStream_t stream = s.ensure(plane->dev);
        void* zero_ptr =
            reinterpret_cast<char*>(plane->base) + zero_start;
        cudaError_t err = cudaMemsetAsync(
            zero_ptr, 0, new_bytes - zero_start, stream);
        if (err != cudaSuccess) {
          std::fprintf(
              stderr,
              "[MLX] mlx_cuda_kv_vmm_plane_resize: cudaMemsetAsync failed: %s\n",
              cudaGetErrorString(err));
          plane->rollback_chunks_locked(prev_chunks);
          return nullptr;
        }
        s.kv_alloc_pending = true;
      }

      plane->logical_bytes = new_bytes;
      plane->target_mapped_bytes = new_target_mapped;
      plane->active_view_bytes.insert(new_target_mapped);
      if (new_bytes < old_logical || plane->mapped_bytes > new_target_mapped) {
        plane->reclaim_tail_locked();
      }
    }

    return make_vmm_view_after_reg(
        plane, new_bytes, new_target_mapped, std::move(target), dtype);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[MLX] mlx_cuda_kv_vmm_plane_resize: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#else
  (void)plane_handle;
  (void)new_shape;
  (void)ndim;
  (void)dtype_code;
  (void)preserved_bytes;
  (void)zero_new_bytes;
  return nullptr;
#endif
}

mlx_array* mlx_cuda_kv_vmm_plane_resize(mlx_cuda_vmm_plane* plane_handle,
                                        const int64_t* new_shape,
                                        size_t ndim,
                                        int32_t dtype_code,
                                        size_t preserved_bytes,
                                        uint32_t* out_oom_retries) {
  return mlx_cuda_kv_vmm_plane_resize_ex(plane_handle,
                                         new_shape,
                                         ndim,
                                         dtype_code,
                                         preserved_bytes,
                                         out_oom_retries,
                                         true);
}

size_t mlx_cuda_kv_vmm_plane_mapped_bytes(
    const mlx_cuda_vmm_plane* plane_handle) noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (plane_handle == nullptr || !plane_handle->impl) {
      return 0;
    }
    auto plane = plane_handle->impl;
    std::lock_guard<std::mutex> lock(plane->mu);
    return plane->mapped_bytes;
  } catch (...) {
    return 0;
  }
#else
  (void)plane_handle;
  return 0;
#endif
}

uint64_t mlx_cuda_kv_vmm_live_bytes() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  return g_kv_vmm_live_bytes.load(std::memory_order_acquire);
#else
  return 0;
#endif
}

uint64_t mlx_cuda_kv_legacy_live_bytes() noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  return g_kv_legacy_live_bytes.load(std::memory_order_acquire);
#else
  return 0;
#endif
}

size_t mlx_cuda_kv_vmm_plane_reclaimable_cutoff_bytes(
    const mlx_cuda_vmm_plane* plane_handle) noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    if (plane_handle == nullptr || !plane_handle->impl) {
      return 0;
    }
    auto plane = plane_handle->impl;
    std::lock_guard<std::mutex> lock(plane->mu);
    return plane->reclaimable_cutoff_bytes_locked();
  } catch (...) {
    return 0;
  }
#else
  (void)plane_handle;
  return 0;
#endif
}

void mlx_cuda_kv_vmm_set_fault_for_test(int32_t fault_mask) noexcept {
#ifdef MLX_NODE_CUDA_ENABLED
  g_vmm_test_fault = fault_mask;
#else
  (void)fault_mask;
#endif
}

void mlx_cuda_kv_vmm_plane_destroy(mlx_cuda_vmm_plane* plane) noexcept {
  delete plane;
}

}  // extern "C"
