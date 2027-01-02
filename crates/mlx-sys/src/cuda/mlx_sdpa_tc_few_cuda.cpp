#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx_cuda_ops.h"

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"
#include "mlx/primitives.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mlx_node {

namespace {

struct PinnedD2HStageEntry {
  std::mutex mu;
  cudaStream_t stream{nullptr};
  void* pinned_buf{nullptr};
  size_t pinned_cap{0};
};

PinnedD2HStageEntry& get_pinned_d2h_stage(int device_id) {
  static std::mutex map_mu;
  // Intentionally leaked so CUDA handles are not torn down during static
  // destruction; pinned buffers are explicitly freed via the workspace cleaner.
  static auto* entries =
      new std::unordered_map<int, std::unique_ptr<PinnedD2HStageEntry>>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<std::pair<int, PinnedD2HStageEntry*>> snapshot;
      {
        std::lock_guard<std::mutex> lk(map_mu);
        snapshot.reserve(entries->size());
        for (auto& kv : *entries) {
          snapshot.emplace_back(kv.first, kv.second.get());
        }
      }
      for (auto& [dev_id, entry] : snapshot) {
        std::lock_guard<std::mutex> lk(entry->mu);
        mlx::core::cu::device(dev_id).make_current();
        if (entry->stream != nullptr) {
          cudaStreamSynchronize(entry->stream);
        }
        if (entry->pinned_buf != nullptr) {
          cudaFreeHost(entry->pinned_buf);
          entry->pinned_buf = nullptr;
          entry->pinned_cap = 0;
        }
      }
    });
    return true;
  }();
  (void)registered;
  std::lock_guard<std::mutex> lk(map_mu);
  auto& ptr = (*entries)[device_id];
  if (!ptr) {
    ptr = std::make_unique<PinnedD2HStageEntry>();
  }
  return *ptr;
}

}  // namespace

bool mlx_cuda_copy_device_array_to_host(
    const mlx::core::array& host, void* dst, size_t nbytes) {
  if (dst == nullptr || nbytes == 0 ||
      host.status() != mlx::core::array::Status::available ||
      !host.flags().row_contiguous || host.offset() < 0 ||
      nbytes > host.nbytes()) {
    return false;
  }
  const auto* cbuf =
      static_cast<const mlx::core::cu::CudaBuffer*>(host.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr || cbuf->device < 0) {
    return false;
  }
  const size_t base_offset = static_cast<size_t>(host.offset());
  if (base_offset > cbuf->size || nbytes > cbuf->size - base_offset) {
    return false;
  }

  constexpr size_t kMinPinnedBytes = size_t{64} << 10;   // 64 KiB
  constexpr size_t kMaxPinnedBytes = size_t{4} << 20;    // 4 MiB
  const int device_id = cbuf->device;
  auto& entry = get_pinned_d2h_stage(device_id);
  std::lock_guard<std::mutex> lk(entry.mu);
  mlx::core::cu::device(device_id).make_current();
  if (entry.stream == nullptr) {
    if (cudaStreamCreateWithFlags(&entry.stream, cudaStreamNonBlocking) !=
        cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  if (cbuf->alloc_event != nullptr) {
    if (cudaStreamWaitEvent(entry.stream, cbuf->alloc_event, 0) !=
        cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  const size_t raw_target =
      std::min(kMaxPinnedBytes, std::max(nbytes, kMinPinnedBytes));
  const size_t target =
      ((raw_target + kMinPinnedBytes - 1) / kMinPinnedBytes) * kMinPinnedBytes;
  if (entry.pinned_cap < target) {
    void* next_buf = nullptr;
    if (cudaHostAlloc(&next_buf, target, cudaHostAllocPortable) ==
        cudaSuccess) {
      if (entry.pinned_buf != nullptr) {
        cudaFreeHost(entry.pinned_buf);
      }
      entry.pinned_buf = next_buf;
      entry.pinned_cap = target;
    } else {
      cudaGetLastError();
    }
  }

  const char* src_bytes = static_cast<const char*>(cbuf->data) + base_offset;
  char* dst_bytes = static_cast<char*>(dst);
  if (entry.pinned_buf != nullptr && entry.pinned_cap > 0) {
    for (size_t off = 0; off < nbytes;) {
      const size_t chunk = std::min(nbytes - off, entry.pinned_cap);
      if (cudaMemcpyAsync(
              entry.pinned_buf, src_bytes + off, chunk, cudaMemcpyDeviceToHost,
              entry.stream) != cudaSuccess ||
          cudaStreamSynchronize(entry.stream) != cudaSuccess) {
        cudaGetLastError();
        return false;
      }
      std::memcpy(dst_bytes + off, entry.pinned_buf, chunk);
      off += chunk;
    }
    return true;
  }

  if (cudaMemcpyAsync(
          dst_bytes, src_bytes, nbytes, cudaMemcpyDeviceToHost, entry.stream) !=
          cudaSuccess ||
      cudaStreamSynchronize(entry.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

}  // namespace mlx_node

namespace mlx::core::sdpa_few {
namespace {

constexpr size_t kSdpaFewIdleResidentBytes = size_t{32} << 20;

inline array sdpa_few_alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

// Persistent per-(device, stream) workspace for Flash-Decoding split partials
// (`partial_o`, `partial_m`, `partial_l`). Eliminates 3 * N_layers per-step
// `cudaMallocAsync` calls and keeps small decode workspaces pointer-stable for
// CUDA Graphs. Workspaces > 32 MiB are released on idle completion; all
// workspaces are freed via `mlx_cuda_register_workspace_cleaner`.
struct SdpaFewWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_o = 0;
  size_t cap_ml = 0;
  std::optional<array> partial_o;  // [cap_o]  bfloat16
  std::optional<array> partial_m;  // [cap_ml] float32
  std::optional<array> partial_l;  // [cap_ml] float32

  static size_t opt_bytes(const std::optional<array>& a) {
    return a ? a->nbytes() : 0;
  }

  size_t total_bytes_locked() const {
    return opt_bytes(partial_o) + opt_bytes(partial_m) + opt_bytes(partial_l);
  }

  void reset_locked() {
    partial_o.reset();
    partial_m.reset();
    partial_l.reset();
    cap_o = 0;
    cap_ml = 0;
  }

  static size_t bucket_size(size_t need, size_t min_sz, size_t step) {
    if (need <= min_sz) return min_sz;
    return ((need + step - 1) / step) * step;
  }

  void ensure_locked(size_t need_o, size_t need_ml, cu::CommandEncoder& encoder) {
    const bool grow_o = !partial_o || need_o > cap_o;
    const bool grow_ml = !partial_m || !partial_l || need_ml > cap_ml;
    if (!grow_o && !grow_ml) {
      return;
    }

    size_t next_cap_o = cap_o;
    size_t next_cap_ml = cap_ml;
    std::optional<array> next_o, next_m, next_l;
    if (grow_o) {
      next_cap_o = std::min(
          static_cast<size_t>(INT32_MAX),
          bucket_size(std::max(need_o, cap_o), 4096ULL * 256, 4096ULL * 256));
      next_o.emplace(sdpa_few_alloc_persistent(
          {static_cast<int>(next_cap_o)}, bfloat16, encoder));
    }
    if (grow_ml) {
      next_cap_ml = std::min(
          static_cast<size_t>(INT32_MAX),
          bucket_size(std::max(need_ml, cap_ml), 4096ULL, 4096ULL));
      next_m.emplace(sdpa_few_alloc_persistent(
          {static_cast<int>(next_cap_ml)}, float32, encoder));
      next_l.emplace(sdpa_few_alloc_persistent(
          {static_cast<int>(next_cap_ml)}, float32, encoder));
    }

    if (grow_o) {
      if (partial_o) {
        encoder.add_temporary(std::move(*partial_o));
      }
      partial_o = std::move(next_o);
      cap_o = next_cap_o;
    }
    if (grow_ml) {
      if (partial_m) {
        encoder.add_temporary(std::move(*partial_m));
      }
      if (partial_l) {
        encoder.add_temporary(std::move(*partial_l));
      }
      partial_m = std::move(next_m);
      partial_l = std::move(next_l);
      cap_ml = next_cap_ml;
    }
  }
};

SdpaFewWorkspace& get_sdpa_few_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, SdpaFewWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<SdpaFewWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(mu);
        entries.reserve(map->size());
        for (auto& kv : *map) {
          entries.push_back(&kv.second);
        }
      }
      for (auto* ws : entries) {
        std::lock_guard<std::mutex> lk(ws->mu);
        ++ws->use_gen;
        ws->reset_locked();
      }
    });
    return true;
  }();
  (void)registered;
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

struct SdpaFewPartials {
  array partial_o;
  array partial_m;
  array partial_l;
};

SdpaFewPartials acquire_sdpa_few_partials(
    int B, int Hkv, int num_splits, int M, int D,
    cu::CommandEncoder& encoder, const Stream& stream) {
  const uint64_t need_ml64 =
      static_cast<uint64_t>(B) * static_cast<uint64_t>(Hkv) *
      static_cast<uint64_t>(num_splits) * static_cast<uint64_t>(M);
  const uint64_t need_o64 = need_ml64 * static_cast<uint64_t>(D);
  if (need_o64 <= static_cast<uint64_t>(INT32_MAX) &&
      need_ml64 <= static_cast<uint64_t>(INT32_MAX)) {
    auto& ws = get_sdpa_few_workspace(
        encoder.device().cuda_device(), stream.index);
    uint64_t my_gen = 0;
    size_t ws_bytes = 0;
    std::optional<array> po_ref, pm_ref, pl_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          static_cast<size_t>(need_o64), static_cast<size_t>(need_ml64),
          encoder);
      my_gen = ++ws.use_gen;
      ws_bytes = ws.total_bytes_locked();
      po_ref = *ws.partial_o;
      pm_ref = *ws.partial_m;
      pl_ref = *ws.partial_l;
    }
    encoder.add_temporary(*po_ref);
    encoder.add_temporary(*pm_ref);
    encoder.add_temporary(*pl_ref);
    if (ws_bytes > kSdpaFewIdleResidentBytes) {
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen &&
            ws.total_bytes_locked() > kSdpaFewIdleResidentBytes) {
          ws.reset_locked();
        }
      });
    }
    return SdpaFewPartials{
        std::move(*po_ref), std::move(*pm_ref), std::move(*pl_ref)};
  }

  array partial_o(Shape{B, Hkv, num_splits, M, D}, bfloat16, nullptr, {});
  array partial_m(Shape{B, Hkv, num_splits, M}, float32, nullptr, {});
  array partial_l(Shape{B, Hkv, num_splits, M}, float32, nullptr, {});
  partial_o.set_data(cu::malloc_async(partial_o.nbytes(), encoder));
  partial_m.set_data(cu::malloc_async(partial_m.nbytes(), encoder));
  partial_l.set_data(cu::malloc_async(partial_l.nbytes(), encoder));
  encoder.add_temporary(partial_o);
  encoder.add_temporary(partial_m);
  encoder.add_temporary(partial_l);
  return SdpaFewPartials{
      std::move(partial_o), std::move(partial_m), std::move(partial_l)};
}

inline array ensure_gate_aligned_gpu(
    const array& a, int B, const Stream& stream, cu::CommandEncoder& encoder) {
  const bool ok = a.strides(2) == 1 &&
      a.strides(1) >= 0 && (a.strides(1) % 2 == 0) &&
      (B == 1 || (a.strides(0) >= 0 && (a.strides(0) % 2 == 0))) &&
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 4 == 0);
  if (ok) {
    return a;
  }
  auto copy = contiguous_copy_gpu(a, stream);
  encoder.add_temporary(copy);
  return copy;
}

static const char sdpa_tc_few_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/sdpa_tc_few.cu.inc"
    ;

bool sdpa_tc_few_disk_cache_enabled() {
  static const bool enabled = []() {
#if defined(_WIN32)
    wchar_t buf[16] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_CUDA_DISK_CACHE", buf, 16);
    if (len == 1 && buf[0] == L'0') {
      return false;
    }
    return true;
#else
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
  }();
  return enabled;
}

static constexpr const char* kHotSdpaTcFewEntries[] = {
    "mlx_node_sdpa_small_k_cuda<128,0,true,false>",
    "mlx_node_sdpa_tc_split<128,2,1,0>",
    "mlx_node_sdpa_tc_split<128,4,1,0>",
    "mlx_node_sdpa_tc_reduce<128,true,false>",
    "mlx_node_sdpa_tc_split_batched<128,2,1,0>",
    "mlx_node_sdpa_tc_split_batched<128,4,1,0>",
    "mlx_node_sdpa_tc_reduce_batched<128>",
};

CUfunction sdpa_tc_few_hot_kernel(cu::Device& device, std::string_view entry) {
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotSdpaTcFewEntries));
    for (const char* name : kHotSdpaTcFewEntries) {
      s->emplace(name);
    }
    return s;
  }();
  if (device.compute_capability_major() < 8 ||
      hot_set->find(entry) == hot_set->end()) {
    return cu::jit_kernel(device, sdpa_tc_few_source, entry);
  }

  struct DeviceKernelTable {
    std::deque<std::string> entry_storage;
    std::unordered_map<std::string_view, CUfunction> kernels;
  };
  const int dev_id = device.cuda_device();
  thread_local std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>
      tl_tables;
  if (auto it = tl_tables.find(dev_id); it != tl_tables.end()) {
    if (auto kit = it->second->kernels.find(entry);
        kit != it->second->kernels.end()) {
      return kit->second;
    }
  }

  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>();
  std::shared_ptr<const DeviceKernelTable> table;
  {
    std::lock_guard<std::mutex> lk(*mu);
    if (auto it = dev_tables->find(dev_id); it != dev_tables->end()) {
      table = it->second;
    } else {
      const std::string_view src(
          sdpa_tc_few_source, sizeof(sdpa_tc_few_source) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kHotSdpaTcFewEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = sdpa_tc_few_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_sdpa_tc_few_hot_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_sdpa_tc_few_hot_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));
      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kHotSdpaTcFewEntries));
            for (const char* name : kHotSdpaTcFewEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);
      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kHotSdpaTcFewEntries));
      for (const char* name : kHotSdpaTcFewEntries) {
        CUfunction fn = module.get_kernel(name);
        built->entry_storage.emplace_back(name);
        built->kernels.emplace(
            std::string_view(built->entry_storage.back()), fn);
      }
      table = std::move(built);
      dev_tables->emplace(dev_id, table);
    }
  }
  tl_tables[dev_id] = table;
  return table->kernels.at(entry);
}

static const char sdpa_prefill_d256_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/sdpa_prefill_d256.cu.inc"
    ;

class SdpaTcFewCuda : public UnaryPrimitive {
public:
  SdpaTcFewCuda(
      Stream stream,
      float scale,
      int mask_mode,
      int cache_len = 0,
      bool out_bthd = false,
      bool gated = false,
      bool shared_prefix = false)
      : UnaryPrimitive(stream),
        scale_(scale),
        mask_mode_(mask_mode),
        cache_len_(cache_len),
        out_bthd_(out_bthd),
        gated_(gated),
        shared_prefix_(shared_prefix) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("SdpaTcFewCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_kv_aligned = [&](const array& a) -> array {
      const bool ok = a.strides(3) == 1 && (a.strides(2) % 8 == 0) &&
          (a.strides(1) % 8 == 0) && (a.strides(0) % 8 == 0) &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 16 == 0);
      if (ok) {
        return a;
      }
      auto copy = contiguous_copy_gpu(a, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    const size_t base_kv_inputs = shared_prefix_ ? 5u : 3u;
    if (inputs.size() < base_kv_inputs || (gated_ && !out_bthd_)) {
      throw std::invalid_argument("SdpaTcFewCuda: invalid input configuration");
    }

    const bool use_small_k = !shared_prefix_ &&
        (mask_mode_ == 0 || mask_mode_ == 1) &&
        inputs[1].shape(2) >= 1 && inputs[1].shape(2) <= 32 &&
        (inputs[0].shape(3) == 128 || inputs[0].shape(3) == 256);

    array q = use_small_k
        ? ensure_kv_aligned(inputs[0])
        : cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    std::optional<array> k_pre_opt;
    std::optional<array> v_pre_opt;
    if (shared_prefix_) {
      k_pre_opt = ensure_kv_aligned(inputs[1]);
      v_pre_opt = ensure_kv_aligned(inputs[2]);
    }
    array k = ensure_kv_aligned(inputs[shared_prefix_ ? 3u : 1u]);
    array v = ensure_kv_aligned(inputs[shared_prefix_ ? 4u : 2u]);

    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    const int K_len = k.shape(2);
    const int P_len = shared_prefix_ ? k_pre_opt->shape(2) : 0;
    const int K_total = P_len + K_len;
    if (B <= 0 || B > 65535 || Hkv <= 0 || Hkv > 65535 ||
        Hq < Hkv || Hq % Hkv != 0 || Q_len < 1 || Q_len > 16) {
      throw std::invalid_argument("SdpaTcFewCuda: unsupported replay shape");
    }
    if (shared_prefix_) {
      if (mask_mode_ < 0 || mask_mode_ > 2 ||
          k_pre_opt->shape(0) != 1 || k_pre_opt->shape(1) != Hkv ||
          P_len < 1 || k_pre_opt->shape(3) != D ||
          v_pre_opt->shape() != k_pre_opt->shape() ||
          k.shape(0) != B || k.shape(3) != D || v.shape() != k.shape() ||
          (mask_mode_ == 0 && K_len < Q_len)) {
        throw std::invalid_argument("SdpaTcFewCuda: unsupported shared-prefix shape");
      }
    }
    const int gqa = Hq / Hkv;
    if (gqa > 96) {
      throw std::invalid_argument("SdpaTcFewCuda: unsupported replay shape");
    }
    const int M = gqa * Q_len;
    const int num_q_tiles = (M <= 96) ? 1 : 2;
    const int M_tile = (num_q_tiles == 1) ? M : (gqa * 8);
    const int num_warps = (M_tile + 15) / 16;
    if (static_cast<int64_t>(B) * num_q_tiles > 65535 ||
        (D != 128 && D != 256) || K_len < 1 ||
        (out_bthd_ && Hq > std::numeric_limits<int>::max() / D) ||
        M < 1 || (num_q_tiles == 2 && (Q_len <= 8 || M_tile > 96)) ||
        num_warps < 1 || num_warps > 6) {
      throw std::invalid_argument("SdpaTcFewCuda: unsupported replay shape");
    }
    const int total_tiles = shared_prefix_
        ? (((P_len + 31) / 32) + ((K_len + 31) / 32))
        : ((K_len + 31) / 32);
    const int max_splits = (Hkv >= 8) ? 6 : ((Hkv >= 4) ? 8 : ((num_q_tiles == 2) ? 12 : 16));
    const int num_splits = std::min(max_splits, std::max(1, total_tiles));

    size_t next_idx = base_kv_inputs;
    std::optional<array> gate_arr;
    CUdeviceptr gate_ptr = 0;
    int64_t gate_sb = 0;
    int64_t gate_st = 0;
    if (gated_) {
      if (inputs.size() <= next_idx) {
        throw std::invalid_argument("SdpaTcFewCuda: missing gate input");
      }
      const auto& g_in = inputs[next_idx++];
      if (g_in.dtype() != bfloat16 || g_in.ndim() != 3 ||
          g_in.shape(0) != B || g_in.shape(1) != Q_len ||
          g_in.shape(2) != Hq * D) {
        throw std::invalid_argument("SdpaTcFewCuda: unsupported gate shape");
      }
      gate_arr = ensure_gate_aligned_gpu(g_in, B, stream(), encoder);
      gate_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*gate_arr));
      gate_sb = (B == 1) ? 0LL : gate_arr->strides(0);
      gate_st = gate_arr->strides(1);
    }

    const int d_idx = (D == 256) ? 1 : 0;
    if (use_small_k) {
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      encoder.set_input_array(q);
      encoder.set_input_array(k);
      encoder.set_input_array(v);
      if (gate_arr) {
        encoder.set_input_array(*gate_arr);
      }
      encoder.set_output_array(out);

      // [D==256 ? 1 : 0][MASK_MODE: 0=unmasked, 1=causal][out_mode: 0=bhtd, 1=bthd, 2=bthd+gate]
      static constexpr const char* kSmallKEntries[2][2][3] = {
          {{"mlx_node_sdpa_small_k_cuda<128,0,false,false>",
            "mlx_node_sdpa_small_k_cuda<128,0,true,false>",
            "mlx_node_sdpa_small_k_cuda<128,0,true,true>"},
           {"mlx_node_sdpa_small_k_cuda<128,1,false,false>",
            "mlx_node_sdpa_small_k_cuda<128,1,true,false>",
            "mlx_node_sdpa_small_k_cuda<128,1,true,true>"}},
          {{"mlx_node_sdpa_small_k_cuda<256,0,false,false>",
            "mlx_node_sdpa_small_k_cuda<256,0,true,false>",
            "mlx_node_sdpa_small_k_cuda<256,0,true,true>"},
           {"mlx_node_sdpa_small_k_cuda<256,1,false,false>",
            "mlx_node_sdpa_small_k_cuda<256,1,true,false>",
            "mlx_node_sdpa_small_k_cuda<256,1,true,true>"}},
      };
      const int small_k_mask_mode = (mask_mode_ == 0) ? 1 : 0;
      const int out_mode = !out_bthd_ ? 0 : (gated_ ? 2 : 1);
      auto small_k_kernel = sdpa_tc_few_hot_kernel(
          encoder.device(),
          kSmallKEntries[d_idx][small_k_mask_mode][out_mode]);
      cu::KernelArgs args;
      args.append(q);
      args.append(k);
      args.append(v);
      args.append(out);
      args.append<int32_t>(Hq);
      args.append<int32_t>(gqa);
      args.append<int32_t>(Q_len);
      args.append<int32_t>(K_len);
      args.append<int64_t>(q.strides(0));
      args.append<int64_t>(q.strides(1));
      args.append<int64_t>(q.strides(2));
      args.append<int64_t>(k.strides(0));
      args.append<int64_t>(k.strides(1));
      args.append<int64_t>(k.strides(2));
      args.append<int64_t>(v.strides(0));
      args.append<int64_t>(v.strides(1));
      args.append<int64_t>(v.strides(2));
      args.append<float>(scale_);
      args.append<CUdeviceptr>(gate_ptr);
      args.append<int64_t>(gate_sb);
      args.append<int64_t>(gate_st);
      encoder.add_kernel_node_raw(
          small_k_kernel,
          dim3(static_cast<uint32_t>(Hq), static_cast<uint32_t>(Q_len),
               static_cast<uint32_t>(B)),
          dim3(32, 1, 1), {}, 0, args.args());
      return;
    }

    auto partials = acquire_sdpa_few_partials(
        B, Hkv, num_splits, M, D, encoder, stream());
    const array& partial_o = partials.partial_o;
    const array& partial_m = partials.partial_m;
    const array& partial_l = partials.partial_l;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(q);
    if (shared_prefix_) {
      encoder.set_input_array(*k_pre_opt);
      encoder.set_input_array(*v_pre_opt);
    }
    encoder.set_input_array(k);
    encoder.set_input_array(v);
    CUdeviceptr mask_ptr = 0;
    int64_t mask_sb = 0;
    int64_t mask_sq = 0;
    if (mask_mode_ == 2) {
      if (inputs.size() <= next_idx) {
        throw std::invalid_argument("SdpaTcFewCuda: missing mask input");
      }
      array m = cu::ensure_row_contiguous_aligned<1>(
          inputs[next_idx], stream(), encoder);
      if (m.dtype() != bool_ || m.ndim() != 4 ||
          (m.shape(0) != 1 && m.shape(0) != B) || m.shape(1) != 1 ||
          (m.shape(2) != 1 && m.shape(2) != Q_len) || m.shape(3) != K_total) {
        throw std::invalid_argument("SdpaTcFewCuda: unsupported mask shape");
      }
      encoder.set_input_array(m);
      mask_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(m));
      mask_sb = (m.shape(0) == 1)
          ? 0LL
          : static_cast<int64_t>(m.shape(2)) * static_cast<int64_t>(m.shape(3));
      mask_sq = (m.shape(2) == 1) ? 0LL : static_cast<int64_t>(m.shape(3));
    } else if (mask_mode_ == 3) {
      if (inputs.size() <= next_idx) {
        throw std::invalid_argument("SdpaTcFewCuda: missing tree mask input");
      }
      array tm = cu::ensure_row_contiguous_aligned<4>(
          inputs[next_idx], stream(), encoder);
      encoder.set_input_array(tm);
      mask_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(tm));
    }
    encoder.set_output_array(partial_o);
    encoder.set_output_array(partial_m);
    encoder.set_output_array(partial_l);

    constexpr float kLog2E = 1.4426950408889634f;
    if (shared_prefix_) {
      static constexpr const char* kSharedPrefixSplitEntries[2][6][3] = {
          {{"mlx_node_sdpa_tc_split_shared_prefix<128,1,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,1,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,1,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<128,2,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,2,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,2,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<128,3,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,3,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,3,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<128,4,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,4,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,4,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<128,5,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,5,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,5,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<128,6,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,6,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<128,6,2,0>"}},
          {{"mlx_node_sdpa_tc_split_shared_prefix<256,1,0,1>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,1,1,1>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,1,2,1>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<256,2,0,1>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,2,1,1>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,2,2,1>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<256,3,0,1>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,3,1,1>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,3,2,1>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<256,4,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,4,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,4,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<256,5,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,5,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,5,2,0>"},
           {"mlx_node_sdpa_tc_split_shared_prefix<256,6,0,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,6,1,0>",
            "mlx_node_sdpa_tc_split_shared_prefix<256,6,2,0>"}},
      };
      auto split_kernel = sdpa_tc_few_hot_kernel(
          encoder.device(),
          kSharedPrefixSplitEntries[d_idx][num_warps - 1][mask_mode_]);
      cu::KernelArgs sargs;
      sargs.append(q);
      sargs.append(*k_pre_opt);
      sargs.append(*v_pre_opt);
      sargs.append(k);
      sargs.append(v);
      sargs.append<CUdeviceptr>(mask_ptr);
      sargs.append(partial_o);
      sargs.append(partial_m);
      sargs.append(partial_l);
      sargs.append<int32_t>(Hkv);
      sargs.append<int32_t>(gqa);
      sargs.append<int32_t>(Q_len);
      sargs.append<int32_t>(P_len);
      sargs.append<int32_t>(K_len);
      sargs.append<int64_t>(k_pre_opt->strides(1));
      sargs.append<int64_t>(k_pre_opt->strides(2));
      sargs.append<int64_t>(v_pre_opt->strides(1));
      sargs.append<int64_t>(v_pre_opt->strides(2));
      sargs.append<int64_t>(k.strides(0));
      sargs.append<int64_t>(k.strides(1));
      sargs.append<int64_t>(k.strides(2));
      sargs.append<int64_t>(v.strides(0));
      sargs.append<int64_t>(v.strides(1));
      sargs.append<int64_t>(v.strides(2));
      sargs.append<float>(scale_ * kLog2E);
      sargs.append<int32_t>(num_splits);
      sargs.append<int32_t>(num_q_tiles);
      sargs.append<int64_t>(mask_sb);
      sargs.append<int64_t>(mask_sq);
      encoder.add_kernel_node_raw(
          split_kernel, dim3(num_splits, Hkv, B * num_q_tiles),
          dim3(32, num_warps, 1), {}, 0, sargs.args());
    } else {
      // [D==256 ? 1 : 0][num_warps - 1][mask_mode]
      // Q_HI_MODE=1 (sQ_hi in SMEM) for D=256 && num_warps<=3; else Q_HI_MODE=0.
      static constexpr const char* kSplitEntries[2][6][4] = {
          {{"mlx_node_sdpa_tc_split<128,1,0,0>", "mlx_node_sdpa_tc_split<128,1,1,0>",
            "mlx_node_sdpa_tc_split<128,1,2,0>", "mlx_node_sdpa_tc_split<128,1,3,0>"},
           {"mlx_node_sdpa_tc_split<128,2,0,0>", "mlx_node_sdpa_tc_split<128,2,1,0>",
            "mlx_node_sdpa_tc_split<128,2,2,0>", "mlx_node_sdpa_tc_split<128,2,3,0>"},
           {"mlx_node_sdpa_tc_split<128,3,0,0>", "mlx_node_sdpa_tc_split<128,3,1,0>",
            "mlx_node_sdpa_tc_split<128,3,2,0>", "mlx_node_sdpa_tc_split<128,3,3,0>"},
           {"mlx_node_sdpa_tc_split<128,4,0,0>", "mlx_node_sdpa_tc_split<128,4,1,0>",
            "mlx_node_sdpa_tc_split<128,4,2,0>", "mlx_node_sdpa_tc_split<128,4,3,0>"},
           {"mlx_node_sdpa_tc_split<128,5,0,0>", "mlx_node_sdpa_tc_split<128,5,1,0>",
            "mlx_node_sdpa_tc_split<128,5,2,0>", "mlx_node_sdpa_tc_split<128,5,3,0>"},
           {"mlx_node_sdpa_tc_split<128,6,0,0>", "mlx_node_sdpa_tc_split<128,6,1,0>",
            "mlx_node_sdpa_tc_split<128,6,2,0>", "mlx_node_sdpa_tc_split<128,6,3,0>"}},
          {{"mlx_node_sdpa_tc_split<256,1,0,1>", "mlx_node_sdpa_tc_split<256,1,1,1>",
            "mlx_node_sdpa_tc_split<256,1,2,1>", "mlx_node_sdpa_tc_split<256,1,3,1>"},
           {"mlx_node_sdpa_tc_split<256,2,0,1>", "mlx_node_sdpa_tc_split<256,2,1,1>",
            "mlx_node_sdpa_tc_split<256,2,2,1>", "mlx_node_sdpa_tc_split<256,2,3,1>"},
           {"mlx_node_sdpa_tc_split<256,3,0,1>", "mlx_node_sdpa_tc_split<256,3,1,1>",
            "mlx_node_sdpa_tc_split<256,3,2,1>", "mlx_node_sdpa_tc_split<256,3,3,1>"},
           {"mlx_node_sdpa_tc_split<256,4,0,0>", "mlx_node_sdpa_tc_split<256,4,1,0>",
            "mlx_node_sdpa_tc_split<256,4,2,0>", "mlx_node_sdpa_tc_split<256,4,3,0>"},
           {"mlx_node_sdpa_tc_split<256,5,0,0>", "mlx_node_sdpa_tc_split<256,5,1,0>",
            "mlx_node_sdpa_tc_split<256,5,2,0>", "mlx_node_sdpa_tc_split<256,5,3,0>"},
           {"mlx_node_sdpa_tc_split<256,6,0,0>", "mlx_node_sdpa_tc_split<256,6,1,0>",
            "mlx_node_sdpa_tc_split<256,6,2,0>", "mlx_node_sdpa_tc_split<256,6,3,0>"}},
      };
      auto split_kernel = sdpa_tc_few_hot_kernel(
          encoder.device(),
          kSplitEntries[d_idx][num_warps - 1][mask_mode_]);
      cu::KernelArgs sargs;
      sargs.append(q);
      sargs.append(k);
      sargs.append(v);
      sargs.append<CUdeviceptr>(mask_ptr);
      sargs.append(partial_o);
      sargs.append(partial_m);
      sargs.append(partial_l);
      sargs.append<int32_t>(Hkv);
      sargs.append<int32_t>(gqa);
      sargs.append<int32_t>(Q_len);
      sargs.append<int32_t>(K_len);
      sargs.append<int32_t>(cache_len_);
      sargs.append<int64_t>(k.strides(0));
      sargs.append<int64_t>(k.strides(1));
      sargs.append<int64_t>(k.strides(2));
      sargs.append<int64_t>(v.strides(0));
      sargs.append<int64_t>(v.strides(1));
      sargs.append<int64_t>(v.strides(2));
      sargs.append<float>(scale_ * kLog2E);
      sargs.append<int32_t>(num_splits);
      sargs.append<int32_t>(num_q_tiles);
      sargs.append<int64_t>(mask_sb);
      sargs.append<int64_t>(mask_sq);
      encoder.add_kernel_node_raw(
          split_kernel, dim3(num_splits, Hkv, B * num_q_tiles),
          dim3(32, num_warps, 1), {}, 0, sargs.args());
    }

    encoder.set_input_array(partial_o);
    encoder.set_input_array(partial_m);
    encoder.set_input_array(partial_l);
    if (gate_arr) {
      encoder.set_input_array(*gate_arr);
    }
    encoder.set_output_array(out);
    // Mark persistent workspace buffers as outputs of the reduce kernel so
    // CUDA Graph dependency tracking enforces strict happens-before before reuse.
    encoder.set_output_array(partial_o);
    encoder.set_output_array(partial_m);
    encoder.set_output_array(partial_l);
    static constexpr const char* kReduceEntries[2][3] = {
        {"mlx_node_sdpa_tc_reduce<128,false,false>",
         "mlx_node_sdpa_tc_reduce<128,true,false>",
         "mlx_node_sdpa_tc_reduce<128,true,true>"},
        {"mlx_node_sdpa_tc_reduce<256,false,false>",
         "mlx_node_sdpa_tc_reduce<256,true,false>",
         "mlx_node_sdpa_tc_reduce<256,true,true>"},
    };
    const int reduce_mode = !out_bthd_ ? 0 : (gated_ ? 2 : 1);
    auto reduce_kernel = sdpa_tc_few_hot_kernel(
        encoder.device(),
        kReduceEntries[d_idx][reduce_mode]);
    cu::KernelArgs rargs;
    rargs.append(partial_o);
    rargs.append(partial_m);
    rargs.append(partial_l);
    rargs.append(out);
    rargs.append<int32_t>(Hkv);
    rargs.append<int32_t>(M);
    rargs.append<int32_t>(num_splits);
    rargs.append<int32_t>(gqa);
    rargs.append<int32_t>(Q_len);
    rargs.append<CUdeviceptr>(gate_ptr);
    rargs.append<int64_t>(gate_sb);
    rargs.append<int64_t>(gate_st);
    encoder.add_kernel_node_raw(
        reduce_kernel, dim3(M, Hkv, B), dim3(32, 1, 1), {}, 0, rargs.args());
  }

  DEFINE_NAME(SdpaTcFewCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SdpaTcFewCuda*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->mask_mode_ == mask_mode_ &&
        rhs->cache_len_ == cache_len_ && rhs->out_bthd_ == out_bthd_ &&
        rhs->gated_ == gated_ && rhs->shared_prefix_ == shared_prefix_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (out_bthd_) {
      const auto& q = inputs[0];
      return {Shape{q.shape(0), q.shape(2), q.shape(1) * q.shape(3)}};
    }
    return {inputs[0].shape()};
  }

private:
  float scale_;
  int mask_mode_;
  int cache_len_;
  bool out_bthd_;
  bool gated_;
  bool shared_prefix_;
};

struct SdpaFewBatchedParams {
  CUdeviceptr K[8];
  CUdeviceptr V[8];
  CUdeviceptr M[8];
  int64_t k_sh[8];
  int64_t k_ss[8];
  int64_t v_sh[8];
  int64_t v_ss[8];
  int64_t m_sq[8];
  int32_t k_len[8];
  int32_t lane_splits[8];
};
static_assert(
    sizeof(SdpaFewBatchedParams) == 576 && alignof(SdpaFewBatchedParams) == 8);

struct SdpaFewLaneSplits {
  int32_t splits[8];
};
static_assert(
    sizeof(SdpaFewLaneSplits) == 32 && alignof(SdpaFewLaneSplits) == 4);

class SdpaTcFewBatchedCuda : public UnaryPrimitive {
public:
  SdpaTcFewBatchedCuda(
      Stream stream,
      float scale,
      int num_lanes,
      uint8_t mask_bitmask)
      : UnaryPrimitive(stream),
        scale_(scale),
        num_lanes_(num_lanes),
        mask_bitmask_(mask_bitmask) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("SdpaTcFewBatchedCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    const int N = num_lanes_;
    if (N < 1 || N > 8) {
      throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported lane count");
    }
    size_t mask_count = 0;
    for (int b = 0; b < N; ++b) {
      if ((mask_bitmask_ >> b) & 1u) ++mask_count;
    }
    if (inputs.size() != static_cast<size_t>(1 + 2 * N) + mask_count) {
      throw std::invalid_argument("SdpaTcFewBatchedCuda: input count mismatch");
    }

    auto ensure_kv_aligned = [&](const array& a) -> array {
      const bool ok = a.strides(3) == 1 && (a.strides(2) % 8 == 0) &&
          (a.strides(1) % 8 == 0) && (a.strides(0) % 8 == 0) &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 16 == 0);
      if (ok) {
        return a;
      }
      auto copy = contiguous_copy_gpu(a, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    if (q.dtype() != bfloat16 || q.ndim() != 4 || q.shape(0) != N) {
      throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported query shape");
    }
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    if ((D != 128 && D != 256) || Q_len < 1 || Q_len > 16 || Hq <= 0 ||
        Hq > std::numeric_limits<int>::max() / D) {
      throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported query geometry");
    }

    std::vector<array> ks;
    std::vector<array> vs;
    std::vector<array> ms;
    ks.reserve(N);
    vs.reserve(N);
    ms.reserve(mask_count);

    int Hkv = 0;
    size_t mask_idx = static_cast<size_t>(1 + 2 * N);
    SdpaFewBatchedParams params{};
    SdpaFewLaneSplits lane_splits{};
    for (int b = 0; b < N; ++b) {
      array k = ensure_kv_aligned(inputs[1 + b]);
      array v = ensure_kv_aligned(inputs[1 + N + b]);
      if (k.dtype() != bfloat16 || v.dtype() != bfloat16 ||
          k.ndim() != 4 || v.ndim() != 4 ||
          k.shape(0) != 1 || k.shape(2) < 1 || k.shape(3) != D ||
          v.shape() != k.shape()) {
        throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported KV shape");
      }
      if (b == 0) {
        Hkv = k.shape(1);
        if (Hkv <= 0 || Hkv > 65535 || Hq < Hkv || Hq % Hkv != 0) {
          throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported head count");
        }
      } else if (k.shape(1) != Hkv) {
        throw std::invalid_argument("SdpaTcFewBatchedCuda: mismatched Hkv across lanes");
      }
      const int K_len = k.shape(2);
      params.K[b] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(k));
      params.V[b] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(v));
      params.k_sh[b] = k.strides(1);
      params.k_ss[b] = k.strides(2);
      params.v_sh[b] = v.strides(1);
      params.v_ss[b] = v.strides(2);
      params.k_len[b] = K_len;

      if ((mask_bitmask_ >> b) & 1u) {
        array m = cu::ensure_row_contiguous_aligned<1>(
            inputs[mask_idx++], stream(), encoder);
        int64_t m_sq = 0;
        if (m.dtype() == bool_ && m.ndim() == 4 &&
            m.shape(0) == 1 && m.shape(1) == 1 &&
            (m.shape(2) == 1 || m.shape(2) == Q_len) && m.shape(3) == K_len) {
          m_sq = (m.shape(2) == 1) ? 0LL : static_cast<int64_t>(K_len);
        } else if (m.dtype() == bool_ && m.ndim() == 2 &&
                   (m.shape(0) == 1 || m.shape(0) == Q_len) &&
                   m.shape(1) == K_len) {
          m_sq = (m.shape(0) == 1) ? 0LL : static_cast<int64_t>(K_len);
        } else {
          throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported mask shape");
        }
        params.M[b] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(m));
        params.m_sq[b] = m_sq;
        ms.push_back(std::move(m));
      } else {
        params.M[b] = 0;
        params.m_sq[b] = 0;
      }
      ks.push_back(std::move(k));
      vs.push_back(std::move(v));
    }

    const int gqa = Hq / Hkv;
    if (gqa > 96) {
      throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported GQA ratio");
    }
    const int M = gqa * Q_len;
    const int num_q_tiles = (M <= 96) ? 1 : 2;
    const int M_tile = (num_q_tiles == 1) ? M : (gqa * 8);
    const int num_warps = (M_tile + 15) / 16;
    if (M < 1 || (num_q_tiles == 2 && (Q_len <= 8 || M_tile > 96)) ||
        num_warps < 1 || num_warps > 6) {
      throw std::invalid_argument("SdpaTcFewBatchedCuda: unsupported warp tile");
    }

    const int max_splits_cap =
        (Hkv >= 8) ? 6 : ((Hkv >= 4) ? 8 : ((num_q_tiles == 2) ? 12 : 16));
    int max_splits = 1;
    for (int b = 0; b < N; ++b) {
      const int total_tiles = (params.k_len[b] + 31) / 32;
      const int ns = std::min(max_splits_cap, std::max(1, total_tiles));
      params.lane_splits[b] = ns;
      lane_splits.splits[b] = ns;
      max_splits = std::max(max_splits, ns);
    }

    auto partials = acquire_sdpa_few_partials(
        N, Hkv, max_splits, M, D, encoder, stream());
    const array& partial_o = partials.partial_o;
    const array& partial_m = partials.partial_m;
    const array& partial_l = partials.partial_l;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(q);
    for (int b = 0; b < N; ++b) {
      encoder.set_input_array(ks[b]);
      encoder.set_input_array(vs[b]);
    }
    for (const auto& m : ms) {
      encoder.set_input_array(m);
    }
    encoder.set_output_array(partial_o);
    encoder.set_output_array(partial_m);
    encoder.set_output_array(partial_l);

    // [D==256 ? 1 : 0][num_warps - 1][has_any_mask ? 1 : 0]
    static constexpr const char* kBatchedSplitEntries[2][6][2] = {
        {{"mlx_node_sdpa_tc_split_batched<128,1,1,0>",
          "mlx_node_sdpa_tc_split_batched<128,1,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<128,2,1,0>",
          "mlx_node_sdpa_tc_split_batched<128,2,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<128,3,1,0>",
          "mlx_node_sdpa_tc_split_batched<128,3,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<128,4,1,0>",
          "mlx_node_sdpa_tc_split_batched<128,4,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<128,5,1,0>",
          "mlx_node_sdpa_tc_split_batched<128,5,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<128,6,1,0>",
          "mlx_node_sdpa_tc_split_batched<128,6,4,0>"}},
        {{"mlx_node_sdpa_tc_split_batched<256,1,1,1>",
          "mlx_node_sdpa_tc_split_batched<256,1,4,1>"},
         {"mlx_node_sdpa_tc_split_batched<256,2,1,1>",
          "mlx_node_sdpa_tc_split_batched<256,2,4,1>"},
         {"mlx_node_sdpa_tc_split_batched<256,3,1,1>",
          "mlx_node_sdpa_tc_split_batched<256,3,4,1>"},
         {"mlx_node_sdpa_tc_split_batched<256,4,1,0>",
          "mlx_node_sdpa_tc_split_batched<256,4,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<256,5,1,0>",
          "mlx_node_sdpa_tc_split_batched<256,5,4,0>"},
         {"mlx_node_sdpa_tc_split_batched<256,6,1,0>",
          "mlx_node_sdpa_tc_split_batched<256,6,4,0>"}},
    };
    const int d_idx = (D == 256) ? 1 : 0;
    const int m_idx = (mask_bitmask_ != 0u) ? 1 : 0;
    auto split_kernel = sdpa_tc_few_hot_kernel(
        encoder.device(),
        kBatchedSplitEntries[d_idx][num_warps - 1][m_idx]);
    constexpr float kLog2E = 1.4426950408889634f;
    cu::KernelArgs sargs;
    sargs.append(q);
    sargs.append_ptr(&params);
    sargs.append(partial_o);
    sargs.append(partial_m);
    sargs.append(partial_l);
    sargs.append<int32_t>(N);
    sargs.append<int32_t>(Hkv);
    sargs.append<int32_t>(gqa);
    sargs.append<int32_t>(Q_len);
    sargs.append<float>(scale_ * kLog2E);
    sargs.append<int32_t>(max_splits);
    sargs.append<int32_t>(num_q_tiles);
    encoder.add_kernel_node_raw(
        split_kernel, dim3(max_splits, Hkv, N * num_q_tiles),
        dim3(32, num_warps, 1), {}, 0, sargs.args());

    encoder.set_input_array(partial_o);
    encoder.set_input_array(partial_m);
    encoder.set_input_array(partial_l);
    encoder.set_output_array(out);
    encoder.set_output_array(partial_o);
    encoder.set_output_array(partial_m);
    encoder.set_output_array(partial_l);
    static constexpr const char* kBatchedReduceEntries[2] = {
        "mlx_node_sdpa_tc_reduce_batched<128>",
        "mlx_node_sdpa_tc_reduce_batched<256>",
    };
    auto reduce_kernel = sdpa_tc_few_hot_kernel(
        encoder.device(), kBatchedReduceEntries[d_idx]);
    cu::KernelArgs rargs;
    rargs.append(partial_o);
    rargs.append(partial_m);
    rargs.append(partial_l);
    rargs.append(out);
    rargs.append_ptr(&lane_splits);
    rargs.append<int32_t>(Hkv);
    rargs.append<int32_t>(M);
    rargs.append<int32_t>(max_splits);
    rargs.append<int32_t>(gqa);
    rargs.append<int32_t>(Q_len);
    encoder.add_kernel_node_raw(
        reduce_kernel, dim3(M, Hkv, N), dim3(32, 1, 1), {}, 0, rargs.args());
  }

  DEFINE_NAME(SdpaTcFewBatchedCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SdpaTcFewBatchedCuda*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->num_lanes_ == num_lanes_ &&
        rhs->mask_bitmask_ == mask_bitmask_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q = inputs[0];
    return {Shape{q.shape(0), q.shape(2), q.shape(1) * q.shape(3)}};
  }

private:
  float scale_;
  int num_lanes_;
  uint8_t mask_bitmask_;
};

class SdpaPrefillD256Cuda : public UnaryPrimitive {
public:
  SdpaPrefillD256Cuda(
      Stream stream,
      float scale,
      int mask_mode = 0,
      bool gated_bthd = false,
      bool shared_prefix = false)
      : UnaryPrimitive(stream),
        scale_(scale),
        mask_mode_(mask_mode),
        gated_bthd_(gated_bthd),
        shared_prefix_(shared_prefix) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("SdpaPrefillD256Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    const size_t base_kv_inputs = shared_prefix_ ? 5u : 3u;
    const size_t mask_idx = base_kv_inputs + (gated_bthd_ ? 1u : 0u);
    const bool has_mask = (mask_mode_ == 1 || mask_mode_ == 3);
    const size_t min_inputs = mask_idx + (has_mask ? 1u : 0u);
    if (mask_mode_ < 0 || mask_mode_ > 3 || inputs.size() < min_inputs ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16 ||
        inputs[2].dtype() != bfloat16 || inputs[0].ndim() != 4 ||
        inputs[1].ndim() != 4 || inputs[2].ndim() != 4) {
      throw std::invalid_argument("SdpaPrefillD256Cuda: unsupported replay shape");
    }
    if (shared_prefix_ &&
        (inputs[3].dtype() != bfloat16 || inputs[4].dtype() != bfloat16 ||
         inputs[3].ndim() != 4 || inputs[4].ndim() != 4)) {
      throw std::invalid_argument("SdpaPrefillD256Cuda: unsupported shared-prefix shape");
    }

    auto ensure_strided_aligned = [&](const array& a) -> array {
      const bool ok = a.strides(3) == 1 &&
          a.strides(2) >= 0 && (a.strides(2) % 8 == 0) &&
          a.strides(1) >= 0 && (a.strides(1) % 8 == 0) &&
          a.strides(0) >= 0 && (a.strides(0) % 8 == 0) &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 16 == 0);
      if (ok) {
        return a;
      }
      auto copy = contiguous_copy_gpu(a, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    array q = ensure_strided_aligned(inputs[0]);
    std::optional<array> k_pre_opt;
    std::optional<array> v_pre_opt;
    if (shared_prefix_) {
      k_pre_opt = ensure_strided_aligned(inputs[1]);
      v_pre_opt = ensure_strided_aligned(inputs[2]);
    }
    array k = ensure_strided_aligned(inputs[shared_prefix_ ? 3u : 1u]);
    array v = ensure_strided_aligned(inputs[shared_prefix_ ? 4u : 2u]);

    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    const int K_len = k.shape(2);
    const int P_len = shared_prefix_ ? k_pre_opt->shape(2) : 0;
    const int K_total = P_len + K_len;
    const bool k_len_ok =
        (mask_mode_ == 0 || mask_mode_ == 3) ? (K_len >= Q_len) : (K_len >= 1);
    if (B <= 0 || B > 65535 || Hkv <= 0 || Hkv > 65535 ||
        Hq < Hkv || Hq % Hkv != 0 || D != 256 ||
        Hq > std::numeric_limits<int>::max() / D ||
        Q_len < 9 || !k_len_ok || k.shape(0) != B || k.shape(3) != D ||
        v.shape() != k.shape()) {
      throw std::invalid_argument("SdpaPrefillD256Cuda: unsupported replay shape");
    }
    if (shared_prefix_ &&
        (k_pre_opt->shape(0) != 1 || k_pre_opt->shape(1) != Hkv ||
         P_len < 1 || k_pre_opt->shape(3) != D ||
         v_pre_opt->shape() != k_pre_opt->shape())) {
      throw std::invalid_argument("SdpaPrefillD256Cuda: unsupported shared-prefix shape");
    }
    const int gqa = Hq / Hkv;
    const int64_t num_q_blocks = (static_cast<int64_t>(Q_len) + 63) / 64;
    if (num_q_blocks * gqa > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument("SdpaPrefillD256Cuda: grid size exceeds CUDA limits");
    }

    std::optional<array> gate_arr;
    CUdeviceptr gate_ptr = 0;
    int64_t gate_sb = 0;
    int64_t gate_st = 0;
    if (gated_bthd_) {
      const auto& g_in = inputs[base_kv_inputs];
      if (g_in.dtype() != bfloat16 || g_in.ndim() != 3 ||
          g_in.shape(0) != B || g_in.shape(1) != Q_len ||
          g_in.shape(2) != Hq * D) {
        throw std::invalid_argument("SdpaPrefillD256Cuda: unsupported gate shape");
      }
      gate_arr = ensure_gate_aligned_gpu(g_in, B, stream(), encoder);
      gate_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*gate_arr));
      gate_sb = (B == 1) ? 0LL : gate_arr->strides(0);
      gate_st = gate_arr->strides(1);
    }

    std::optional<array> mask_arr;
    CUdeviceptr mask_ptr = 0;
    int64_t mask_sb = 0;
    int64_t mask_sq = 0;
    if (has_mask) {
      array m =
          cu::ensure_row_contiguous_aligned<1>(inputs[mask_idx], stream(), encoder);
      const bool mask_ok = (mask_mode_ == 3)
          ? (m.dtype() == bool_ && m.ndim() == 4 &&
             (m.shape(0) == 1 || m.shape(0) == B) && m.shape(1) == 1 &&
             m.shape(2) == 1 && m.shape(3) >= K_total)
          : (m.dtype() == bool_ && m.ndim() == 4 &&
             (m.shape(0) == 1 || m.shape(0) == B) && m.shape(1) == 1 &&
             (m.shape(2) == 1 || m.shape(2) == Q_len) && m.shape(3) == K_total);
      if (!mask_ok) {
        throw std::invalid_argument("SdpaPrefillD256Cuda: unsupported mask shape");
      }
      mask_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(m));
      mask_sb = (m.shape(0) == 1)
          ? 0LL
          : static_cast<int64_t>(m.shape(2)) * static_cast<int64_t>(m.shape(3));
      mask_sq = (mask_mode_ == 3 || m.shape(2) == 1)
          ? 0LL
          : static_cast<int64_t>(m.shape(3));
      mask_arr = std::move(m);
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(q);
    if (shared_prefix_) {
      encoder.set_input_array(*k_pre_opt);
      encoder.set_input_array(*v_pre_opt);
    }
    encoder.set_input_array(k);
    encoder.set_input_array(v);
    if (gate_arr) {
      encoder.set_input_array(*gate_arr);
    }
    if (mask_arr) {
      encoder.set_input_array(*mask_arr);
    }
    encoder.set_output_array(out);

    static constexpr const char* kPrefillEntries[2][2][4] = {
        {{
             "mlx_node_sdpa_prefill_d256<0,false,false>",
             "mlx_node_sdpa_prefill_d256<1,false,false>",
             "mlx_node_sdpa_prefill_d256<2,false,false>",
             "mlx_node_sdpa_prefill_d256<3,false,false>",
         },
         {
             "mlx_node_sdpa_prefill_d256<0,true,false>",
             "mlx_node_sdpa_prefill_d256<1,true,false>",
             "mlx_node_sdpa_prefill_d256<2,true,false>",
             "mlx_node_sdpa_prefill_d256<3,true,false>",
         }},
        {{
             "mlx_node_sdpa_prefill_d256<0,false,true>",
             "mlx_node_sdpa_prefill_d256<1,false,true>",
             "mlx_node_sdpa_prefill_d256<2,false,true>",
             "mlx_node_sdpa_prefill_d256<3,false,true>",
         },
         {
             "mlx_node_sdpa_prefill_d256<0,true,true>",
             "mlx_node_sdpa_prefill_d256<1,true,true>",
             "mlx_node_sdpa_prefill_d256<2,true,true>",
             "mlx_node_sdpa_prefill_d256<3,true,true>",
         }},
    };
    auto kernel = cu::jit_kernel(
        encoder.device(),
        sdpa_prefill_d256_source,
        kPrefillEntries[shared_prefix_ ? 1 : 0][gated_bthd_ ? 1 : 0][mask_mode_]);
    constexpr float kLog2E = 1.4426950408889634f;
    const CUdeviceptr k_pre_ptr = shared_prefix_
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*k_pre_opt))
        : 0;
    const CUdeviceptr v_pre_ptr = shared_prefix_
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*v_pre_opt))
        : 0;
    cu::KernelArgs args;
    args.append(q);
    args.append(k);
    args.append(v);
    args.append(out);
    args.append<int32_t>(Hkv);
    args.append<int32_t>(gqa);
    args.append<int32_t>(Q_len);
    args.append<int32_t>(K_len);
    args.append<int64_t>(q.strides(0));
    args.append<int64_t>(q.strides(1));
    args.append<int64_t>(q.strides(2));
    args.append<int64_t>(k.strides(0));
    args.append<int64_t>(k.strides(1));
    args.append<int64_t>(k.strides(2));
    args.append<int64_t>(v.strides(0));
    args.append<int64_t>(v.strides(1));
    args.append<int64_t>(v.strides(2));
    args.append<float>(scale_ * kLog2E);
    args.append<CUdeviceptr>(mask_ptr);
    args.append<int64_t>(mask_sb);
    args.append<int64_t>(mask_sq);
    args.append<CUdeviceptr>(gate_ptr);
    args.append<int64_t>(gate_sb);
    args.append<int64_t>(gate_st);
    args.append<CUdeviceptr>(k_pre_ptr);
    args.append<CUdeviceptr>(v_pre_ptr);
    args.append<int32_t>(P_len);
    args.append<int64_t>(shared_prefix_ ? k_pre_opt->strides(1) : 0LL);
    args.append<int64_t>(shared_prefix_ ? k_pre_opt->strides(2) : 0LL);
    args.append<int64_t>(shared_prefix_ ? v_pre_opt->strides(1) : 0LL);
    args.append<int64_t>(shared_prefix_ ? v_pre_opt->strides(2) : 0LL);

    encoder.add_kernel_node_raw(
        kernel,
        dim3(static_cast<uint32_t>(num_q_blocks * gqa), Hkv, B),
        dim3(128, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(SdpaPrefillD256Cuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SdpaPrefillD256Cuda*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->mask_mode_ == mask_mode_ &&
        rhs->gated_bthd_ == gated_bthd_ &&
        rhs->shared_prefix_ == shared_prefix_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (gated_bthd_) {
      const auto& q = inputs[0];
      return {Shape{q.shape(0), q.shape(2), q.shape(1) * q.shape(3)}};
    }
    return {inputs[0].shape()};
  }

private:
  float scale_;
  int mask_mode_;
  bool gated_bthd_;
  bool shared_prefix_;
};

mlx_array* sdpa_prefill_d256_dispatch(
    mlx_array* q_handle,
    mlx_array* k_pre_handle,
    mlx_array* v_pre_handle,
    mlx_array* k_handle,
    mlx_array* v_handle,
    mlx_array* gate_handle,
    mlx_array* mask_handle,
    float scale,
    bool is_causal,
    bool gated_bthd,
    bool shared_prefix,
    const char* op_name) {
  try {
    if (!q_handle || !k_handle || !v_handle ||
        (shared_prefix && (!k_pre_handle || !v_pre_handle)) ||
        (gated_bthd && !gate_handle) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_handle);
    const auto& k = *reinterpret_cast<array*>(k_handle);
    const auto& v = *reinterpret_cast<array*>(v_handle);
    if (q.dtype() != bfloat16 || k.dtype() != bfloat16 ||
        v.dtype() != bfloat16 || q.ndim() != 4 || k.ndim() != 4 ||
        v.ndim() != 4) {
      return nullptr;
    }
    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    const int K_len = k.shape(2);
    if (B <= 0 || B > 65535 || Hkv <= 0 || Hkv > 65535 ||
        Hq < Hkv || Hq % Hkv != 0 || D != 256 ||
        Hq > std::numeric_limits<int>::max() / D ||
        Q_len < 9 || k.shape(0) != B || k.shape(3) != D ||
        v.shape() != k.shape()) {
      return nullptr;
    }
    int P_len = 0;
    if (shared_prefix) {
      const auto& kp = *reinterpret_cast<array*>(k_pre_handle);
      const auto& vp = *reinterpret_cast<array*>(v_pre_handle);
      if (kp.dtype() != bfloat16 || vp.dtype() != bfloat16 ||
          kp.ndim() != 4 || vp.ndim() != 4 ||
          kp.shape(0) != 1 || kp.shape(1) != Hkv ||
          kp.shape(2) < 1 || kp.shape(3) != D ||
          vp.shape() != kp.shape()) {
        return nullptr;
      }
      P_len = kp.shape(2);
    }
    const int K_total = P_len + K_len;
    const int gqa = Hq / Hkv;
    const int64_t num_q_blocks = (static_cast<int64_t>(Q_len) + 63) / 64;
    if (num_q_blocks * gqa > std::numeric_limits<int32_t>::max()) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve((shared_prefix ? 5u : 3u) + (gated_bthd ? 1u : 0u) + 1u);
    inputs.push_back(q);
    if (shared_prefix) {
      inputs.push_back(*reinterpret_cast<array*>(k_pre_handle));
      inputs.push_back(*reinterpret_cast<array*>(v_pre_handle));
    }
    inputs.push_back(k);
    inputs.push_back(v);
    if (gated_bthd) {
      const auto& gate = *reinterpret_cast<array*>(gate_handle);
      if (gate.dtype() != bfloat16 || gate.ndim() != 3 ||
          gate.shape(0) != B || gate.shape(1) != Q_len ||
          gate.shape(2) != Hq * D) {
        return nullptr;
      }
      inputs.push_back(gate);
    }
    int mask_mode = 0;
    if (mask_handle) {
      const auto& mask = *reinterpret_cast<array*>(mask_handle);
      if (is_causal) {
        if (K_len < Q_len || mask.dtype() != bool_ || mask.ndim() != 4 ||
            (mask.shape(0) != 1 && mask.shape(0) != B) || mask.shape(1) != 1 ||
            mask.shape(2) != 1 || mask.shape(3) < K_total) {
          return nullptr;
        }
        inputs.push_back(mask);
        mask_mode = 3;
      } else {
        if (K_len < 1 || mask.dtype() != bool_ || mask.ndim() != 4 ||
            (mask.shape(0) != 1 && mask.shape(0) != B) || mask.shape(1) != 1 ||
            (mask.shape(2) != 1 && mask.shape(2) != Q_len) ||
            mask.shape(3) != K_total) {
          return nullptr;
        }
        inputs.push_back(mask);
        mask_mode = 1;
      }
    } else if (is_causal) {
      if (K_len < Q_len) {
        return nullptr;
      }
      mask_mode = 0;
    } else {
      if (K_len < 1) {
        return nullptr;
      }
      mask_mode = 2;
    }
    const Shape out_shape =
        gated_bthd ? Shape{B, Q_len, Hq * D} : q.shape();
    auto result = array(
        out_shape, bfloat16,
        std::make_shared<SdpaPrefillD256Cuda>(
            default_stream(Device::gpu), scale, mask_mode, gated_bthd,
            shared_prefix),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << op_name << " error: " << e.what() << std::endl;
  }
  return nullptr;
}

mlx_array* sdpa_tc_few_masked_dispatch(
    mlx_array* q_handle,
    mlx_array* k_pre_handle,
    mlx_array* v_pre_handle,
    mlx_array* k_handle,
    mlx_array* v_handle,
    mlx_array* gate_handle,
    mlx_array* mask_handle,
    float scale,
    bool is_causal,
    bool out_bthd,
    bool gated,
    bool shared_prefix,
    const char* op_name) {
  try {
    if (!q_handle || !k_handle || !v_handle ||
        (shared_prefix && (!k_pre_handle || !v_pre_handle)) ||
        (gated && (!gate_handle || !out_bthd)) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_handle);
    const auto& k = *reinterpret_cast<array*>(k_handle);
    const auto& v = *reinterpret_cast<array*>(v_handle);
    if (q.dtype() != bfloat16 || k.dtype() != bfloat16 ||
        v.dtype() != bfloat16 || q.ndim() != 4 || k.ndim() != 4 ||
        v.ndim() != 4) {
      return nullptr;
    }
    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    const int K_len = k.shape(2);
    if (B <= 0 || B > 65535 || Hkv <= 0 || Hkv > 65535 ||
        Hq < Hkv || Hq % Hkv != 0 ||
        (D != 128 && D != 256) ||
        (out_bthd && Hq > std::numeric_limits<int>::max() / D) ||
        Q_len < 1 || Q_len > 16 ||
        k.shape(0) != B || k.shape(3) != D || v.shape() != k.shape()) {
      return nullptr;
    }
    int P_len = 0;
    if (shared_prefix) {
      const auto& kp = *reinterpret_cast<array*>(k_pre_handle);
      const auto& vp = *reinterpret_cast<array*>(v_pre_handle);
      if (kp.dtype() != bfloat16 || vp.dtype() != bfloat16 ||
          kp.ndim() != 4 || vp.ndim() != 4 ||
          kp.shape(0) != 1 || kp.shape(1) != Hkv ||
          kp.shape(2) < 1 || kp.shape(3) != D ||
          vp.shape() != kp.shape()) {
        return nullptr;
      }
      P_len = kp.shape(2);
    }
    const int K_total = P_len + K_len;
    const int gqa = Hq / Hkv;
    if (gqa > 96) {
      return nullptr;
    }
    const int M = gqa * Q_len;
    const bool ok_single = (M >= 1 && M <= 96);
    const bool ok_two_tile = (Q_len > 8 && gqa * 8 <= 96);
    if (!ok_single && !ok_two_tile) {
      return nullptr;
    }
    const int num_q_tiles = (M <= 96) ? 1 : 2;
    if (static_cast<int64_t>(B) * num_q_tiles > 65535) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve((shared_prefix ? 5u : 3u) + (gated ? 1u : 0u) + 1u);
    inputs.push_back(q);
    if (shared_prefix) {
      inputs.push_back(*reinterpret_cast<array*>(k_pre_handle));
      inputs.push_back(*reinterpret_cast<array*>(v_pre_handle));
    }
    inputs.push_back(k);
    inputs.push_back(v);
    if (gated) {
      const auto& gate = *reinterpret_cast<array*>(gate_handle);
      if (gate.dtype() != bfloat16 || gate.ndim() != 3 ||
          gate.shape(0) != B || gate.shape(1) != Q_len ||
          gate.shape(2) != Hq * D) {
        return nullptr;
      }
      inputs.push_back(gate);
    }
    int mask_mode = 0;
    if (mask_handle) {
      const auto& mask = *reinterpret_cast<array*>(mask_handle);
      if (is_causal || K_len < 1 || mask.dtype() != bool_ || mask.ndim() != 4 ||
          (mask.shape(0) != 1 && mask.shape(0) != B) || mask.shape(1) != 1 ||
          (mask.shape(2) != 1 && mask.shape(2) != Q_len) ||
          mask.shape(3) != K_total) {
        return nullptr;
      }
      inputs.push_back(mask);
      mask_mode = 2;
    } else if (is_causal) {
      if (K_len < Q_len) {
        return nullptr;
      }
      mask_mode = 0;
    } else {
      if (K_len < 1) {
        return nullptr;
      }
      mask_mode = 1;
    }
    const Shape out_shape =
        out_bthd ? Shape{B, Q_len, Hq * D} : q.shape();
    auto result = array(
        out_shape, bfloat16,
        std::make_shared<SdpaTcFewCuda>(
            default_stream(Device::gpu), scale, mask_mode, 0, out_bthd, gated,
            shared_prefix),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << op_name << " error: " << e.what() << std::endl;
  }
  return nullptr;
}

void precompile_sdpa_tc_few_hot_module_impl(cu::Device& device) {
  if (device.compute_capability_major() < 8) {
    return;
  }
  (void)sdpa_tc_few_hot_kernel(device, kHotSdpaTcFewEntries[0]);
}

} // namespace
} // namespace mlx::core::sdpa_few

namespace mlx_node::muse_glimmer_cuda {

void precompile_dflash2_sdpa_tc_few_module(mlx::core::cu::Device& device) {
  mlx::core::sdpa_few::precompile_sdpa_tc_few_hot_module_impl(device);
}

} // namespace mlx_node::muse_glimmer_cuda

extern "C" mlx_array* mlx_sdpa_tc_few_masked_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* mask_handle, float scale, bool is_causal) {
  return mlx::core::sdpa_few::sdpa_tc_few_masked_dispatch(
      q_handle, nullptr, nullptr, k_handle, v_handle, nullptr, mask_handle,
      scale, is_causal, false, false, false, "mlx_sdpa_tc_few_masked_cuda");
}

extern "C" mlx_array* mlx_sdpa_tc_few_masked_bthd_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* mask_handle, float scale, bool is_causal) {
  return mlx::core::sdpa_few::sdpa_tc_few_masked_dispatch(
      q_handle, nullptr, nullptr, k_handle, v_handle, nullptr, mask_handle,
      scale, is_causal, true, false, false, "mlx_sdpa_tc_few_masked_bthd_cuda");
}

extern "C" mlx_array* mlx_sdpa_tc_few_gated_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* gate_handle, mlx_array* mask_handle, float scale,
    bool is_causal) {
  return mlx::core::sdpa_few::sdpa_tc_few_masked_dispatch(
      q_handle, nullptr, nullptr, k_handle, v_handle, gate_handle, mask_handle,
      scale, is_causal, true, true, false, "mlx_sdpa_tc_few_gated_cuda");
}

extern "C" mlx_array* mlx_sdpa_tc_few_shared_prefix_cuda(
    mlx_array* q_handle,
    mlx_array* k_pre_handle,
    mlx_array* v_pre_handle,
    mlx_array* k_suf_handle,
    mlx_array* v_suf_handle,
    mlx_array* gate_handle,
    mlx_array* mask_handle,
    float scale,
    bool is_causal) {
  const bool gated = (gate_handle != nullptr);
  return mlx::core::sdpa_few::sdpa_tc_few_masked_dispatch(
      q_handle, k_pre_handle, v_pre_handle, k_suf_handle, v_suf_handle,
      gate_handle, mask_handle, scale, is_causal, gated, gated, true,
      "mlx_sdpa_tc_few_shared_prefix_cuda");
}

extern "C" mlx_array* mlx_sdpa_tc_few_batched_bthd_cuda(
    mlx_array* q_handle,
    mlx_array* const* k_handles,
    mlx_array* const* v_handles,
    mlx_array* const* mask_handles,
    int32_t num_lanes,
    float scale) {
  try {
    using namespace mlx::core;
    if (!q_handle || !k_handles || !v_handles ||
        num_lanes < 1 || num_lanes > 8 ||
        !std::isfinite(scale) || scale <= 0.0f ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_handle);
    if (q.dtype() != bfloat16 || q.ndim() != 4 || q.shape(0) != num_lanes) {
      return nullptr;
    }
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    if ((D != 128 && D != 256) || Q_len < 1 || Q_len > 16 || Hq <= 0 ||
        Hq > std::numeric_limits<int>::max() / D) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(static_cast<size_t>(1 + 3 * num_lanes));
    inputs.push_back(q);
    int Hkv = 0;
    for (int b = 0; b < num_lanes; ++b) {
      if (!k_handles[b] || !v_handles[b]) return nullptr;
      const auto& k = *reinterpret_cast<array*>(k_handles[b]);
      const auto& v = *reinterpret_cast<array*>(v_handles[b]);
      if (k.dtype() != bfloat16 || v.dtype() != bfloat16 ||
          k.ndim() != 4 || v.ndim() != 4 ||
          k.shape(0) != 1 || k.shape(2) < 1 || k.shape(3) != D ||
          v.shape() != k.shape()) {
        return nullptr;
      }
      if (b == 0) {
        Hkv = k.shape(1);
        if (Hkv <= 0 || Hkv > 65535 || Hq < Hkv || Hq % Hkv != 0) {
          return nullptr;
        }
      } else if (k.shape(1) != Hkv) {
        return nullptr;
      }
      inputs.push_back(k);
    }
    for (int b = 0; b < num_lanes; ++b) {
      inputs.push_back(*reinterpret_cast<array*>(v_handles[b]));
    }
    const int gqa = Hq / Hkv;
    if (gqa > 96) return nullptr;
    const int M = gqa * Q_len;
    const bool ok_single = (M >= 1 && M <= 96);
    const bool ok_two_tile = (Q_len > 8 && gqa * 8 <= 96);
    if (!ok_single && !ok_two_tile) return nullptr;

    uint8_t mask_bitmask = 0u;
    for (int b = 0; b < num_lanes; ++b) {
      if (mask_handles && mask_handles[b]) {
        const auto& m = *reinterpret_cast<array*>(mask_handles[b]);
        const int K_len = inputs[1 + b].shape(2);
        const bool ok_4d = m.ndim() == 4 && m.shape(0) == 1 &&
            m.shape(1) == 1 && (m.shape(2) == 1 || m.shape(2) == Q_len) &&
            m.shape(3) == K_len;
        const bool ok_2d = m.ndim() == 2 &&
            (m.shape(0) == 1 || m.shape(0) == Q_len) && m.shape(1) == K_len;
        if (m.dtype() != bool_ || (!ok_4d && !ok_2d)) {
          return nullptr;
        }
        mask_bitmask |= static_cast<uint8_t>(1u << b);
        inputs.push_back(m);
      }
    }
    auto result = array(
        Shape{num_lanes, Q_len, Hq * D}, bfloat16,
        std::make_shared<sdpa_few::SdpaTcFewBatchedCuda>(
            default_stream(Device::gpu), scale, num_lanes, mask_bitmask),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_sdpa_tc_few_batched_bthd_cuda error: " << e.what()
              << std::endl;
  }
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_few_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    float scale) {
  return mlx_sdpa_tc_few_masked_cuda(
      q_handle, k_handle, v_handle, nullptr, scale, true);
}

extern "C" mlx_array* mlx_sdpa_tc_tree_few_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* tree_mask_handle, int32_t cache_len, float scale) {
  try {
    using namespace mlx::core;
    if (!q_handle || !k_handle || !v_handle || !tree_mask_handle ||
        cache_len < 0 || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_handle);
    const auto& k = *reinterpret_cast<array*>(k_handle);
    const auto& v = *reinterpret_cast<array*>(v_handle);
    const auto& tm = *reinterpret_cast<array*>(tree_mask_handle);
    if (q.dtype() != bfloat16 || k.dtype() != bfloat16 ||
        v.dtype() != bfloat16 || tm.dtype() != uint32 ||
        q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || tm.ndim() != 1) {
      return nullptr;
    }
    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    const int K_len = k.shape(2);
    if (B <= 0 || B > 65535 || Hkv <= 0 || Hkv > 65535 ||
        Hq < Hkv || Hq % Hkv != 0 ||
        (D != 128 && D != 256) || Q_len < 1 || Q_len > 16 || K_len < 1 ||
        k.shape(0) != B || k.shape(3) != D || v.shape() != k.shape() ||
        tm.shape(0) != Q_len) {
      return nullptr;
    }
    const int gqa = Hq / Hkv;
    if (gqa > 96) {
      return nullptr;
    }
    const int M = gqa * Q_len;
    const bool ok_single = (M >= 1 && M <= 96);
    const bool ok_two_tile = (Q_len > 8 && gqa * 8 <= 96);
    if (!ok_single && !ok_two_tile) {
      return nullptr;
    }
    const int num_q_tiles = (M <= 96) ? 1 : 2;
    if (static_cast<int64_t>(B) * num_q_tiles > 65535) {
      return nullptr;
    }
    std::vector<array> inputs{q, k, v, tm};
    auto result = array(
        q.shape(), bfloat16,
        std::make_shared<sdpa_few::SdpaTcFewCuda>(
            default_stream(Device::gpu), scale, 3, cache_len),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_sdpa_tc_tree_few_cuda error: " << e.what() << std::endl;
  }
  return nullptr;
}

// FlashAttention-2 D=256 BF16 prefill SDPA on CUDA with optional boolean mask.
// When `is_causal == true` and `mask_handle != nullptr` (MASK_MODE = 3),
// `mask` must be a 4D bool tensor of shape [1 | B, 1, 1, >= K_len] and the
// kernel applies `causal & (mask | self_diagonal)`:
//   (k <= K_len - Q_len + q) && (mask[b, 0, 0, k] || k == K_len - Q_len + q)
// Forcing the causal self-diagonal keeps softmax well-defined on padded query
// rows where all preceding keys are masked out.
extern "C" mlx_array* mlx_sdpa_prefill_d256_masked_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* mask_handle, float scale, bool is_causal) {
  return mlx::core::sdpa_few::sdpa_prefill_d256_dispatch(
      q_handle, nullptr, nullptr, k_handle, v_handle, nullptr, mask_handle,
      scale, is_causal, false, false, "mlx_sdpa_prefill_d256_masked_cuda");
}

extern "C" mlx_array* mlx_sdpa_prefill_d256_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    float scale) {
  return mlx_sdpa_prefill_d256_masked_cuda(
      q_handle, k_handle, v_handle, nullptr, scale, true);
}

// FlashAttention-2 D=256 BF16 prefill SDPA on CUDA with fused [B, Q_len, Hq*256]
// transpose+reshape and sigmoid(gate) multiplication in the epilogue.
// Accepts strided `gate` [B, Q_len, Hq*256] (bf16, last dim contiguous, even
// outer strides, 4B aligned base pointer) without copying.
extern "C" mlx_array* mlx_cuda_sdpa_prefill_d256_gated(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* gate_handle, mlx_array* mask_handle, float scale,
    bool is_causal) {
  return mlx::core::sdpa_few::sdpa_prefill_d256_dispatch(
      q_handle, nullptr, nullptr, k_handle, v_handle, gate_handle, mask_handle,
      scale, is_causal, true, false, "mlx_cuda_sdpa_prefill_d256_gated");
}

// Two-phase shared-prefix FlashAttention-2 D=256 BF16 prefill SDPA on CUDA.
// Reads immutable shared prefix K_pre/V_pre [1, Hkv, P, 256] in Phase 1 (100%
// valid, L2-shared across all B) and per-sequence suffix K_suf/V_suf [B, Hkv, S, 256]
// in Phase 2. When `gate_handle != nullptr`, fuses BTHD layout + sigmoid(gate).
extern "C" mlx_array* mlx_cuda_sdpa_prefill_d256_shared_prefix(
    mlx_array* q_handle,
    mlx_array* k_pre_handle,
    mlx_array* v_pre_handle,
    mlx_array* k_suf_handle,
    mlx_array* v_suf_handle,
    mlx_array* gate_handle,
    mlx_array* mask_handle,
    float scale,
    bool is_causal) {
  const bool gated_bthd = (gate_handle != nullptr);
  return mlx::core::sdpa_few::sdpa_prefill_d256_dispatch(
      q_handle, k_pre_handle, v_pre_handle, k_suf_handle, v_suf_handle,
      gate_handle, mask_handle, scale, is_causal, gated_bthd, true,
      "mlx_cuda_sdpa_prefill_d256_shared_prefix");
}

#else

extern "C" mlx_array* mlx_sdpa_tc_few_masked_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* mask_handle, float scale, bool is_causal) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_few_masked_bthd_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* mask_handle, float scale, bool is_causal) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_few_gated_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* gate_handle, mlx_array* mask_handle, float scale,
    bool is_causal) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)gate_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_few_shared_prefix_cuda(
    mlx_array* q_handle,
    mlx_array* k_pre_handle,
    mlx_array* v_pre_handle,
    mlx_array* k_suf_handle,
    mlx_array* v_suf_handle,
    mlx_array* gate_handle,
    mlx_array* mask_handle,
    float scale,
    bool is_causal) {
  (void)q_handle;
  (void)k_pre_handle;
  (void)v_pre_handle;
  (void)k_suf_handle;
  (void)v_suf_handle;
  (void)gate_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_few_batched_bthd_cuda(
    mlx_array* q_handle,
    mlx_array* const* k_handles,
    mlx_array* const* v_handles,
    mlx_array* const* mask_handles,
    int32_t num_lanes,
    float scale) {
  (void)q_handle;
  (void)k_handles;
  (void)v_handles;
  (void)mask_handles;
  (void)num_lanes;
  (void)scale;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_few_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    float scale) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)scale;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_tc_tree_few_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* tree_mask_handle, int32_t cache_len, float scale) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)tree_mask_handle;
  (void)cache_len;
  (void)scale;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_prefill_d256_masked_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* mask_handle, float scale, bool is_causal) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

extern "C" mlx_array* mlx_sdpa_prefill_d256_cuda(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    float scale) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)scale;
  return nullptr;
}

extern "C" mlx_array* mlx_cuda_sdpa_prefill_d256_gated(
    mlx_array* q_handle, mlx_array* k_handle, mlx_array* v_handle,
    mlx_array* gate_handle, mlx_array* mask_handle, float scale,
    bool is_causal) {
  (void)q_handle;
  (void)k_handle;
  (void)v_handle;
  (void)gate_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

extern "C" mlx_array* mlx_cuda_sdpa_prefill_d256_shared_prefix(
    mlx_array* q_handle,
    mlx_array* k_pre_handle,
    mlx_array* v_pre_handle,
    mlx_array* k_suf_handle,
    mlx_array* v_suf_handle,
    mlx_array* gate_handle,
    mlx_array* mask_handle,
    float scale,
    bool is_causal) {
  (void)q_handle;
  (void)k_pre_handle;
  (void)v_pre_handle;
  (void)k_suf_handle;
  (void)v_suf_handle;
  (void)gate_handle;
  (void)mask_handle;
  (void)scale;
  (void)is_causal;
  return nullptr;
}

#endif
