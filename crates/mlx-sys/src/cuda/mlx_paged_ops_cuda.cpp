// Generic CUDA NVRTC Paged-KV & Paged-Attention custom primitives and C ABI
// bridge for `crates/mlx-sys`.
//
// Compiles cleanly as an empty translation unit when `MLX_NODE_CUDA_ENABLED` is
// not defined (e.g. macOS Metal and CPU-only builds).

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
#include "mlx_paged_ops.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cuda/cuda_workspace_registry.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include "mlx_cuda_ops.h"

namespace mlx_node::inkling2_cuda {
void record_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
void record_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder, const mlx::core::array& buf);
void clear_kv_pool_reads(const mlx::core::cu::CommandEncoder& encoder);
void commit_if_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
void commit_if_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder, const mlx::core::array& buf);
}  // namespace mlx_node::inkling2_cuda

namespace {

using namespace mlx::core;
using mlx::core::fast::KvDtype;
using mlx::core::fast::require_known_kv_dtype;

inline void ensure_paged_smem_carveout(CUfunction fn, int carveout_pct) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> configured;
  std::lock_guard<std::mutex> lock(mu);
  auto it = configured.find(fn);
  if (it != configured.end() && it->second == carveout_pct) {
    return;
  }
  cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  configured[fn] = carveout_pct;
}

static const char kPagedOpsCudaSrc[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen4_kv_nvfp4.cu.inc"
#include "cuda/paged_ops.cu.inc"
    ;

bool paged_ops_disk_cache_enabled() {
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

static constexpr const char* kHotMusePagedEntries[] = {
    "mlx_muse_qkv_prep_d128_cuda<false>",
    "mlx_muse_qkv_prep_d128_cuda<true>",
    "mlx_paged_kv_write_f16<false>",
    "mlx_paged_kv_write_int8<0>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<0,false,false>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<0,false,true>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<0,true,false>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<0,true,true>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<1,false,false>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<1,false,true>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<1,true,false>",
    "mlx_paged_prefill_tc_d128_gqa16_cuda<1,true,true>",
    "mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<0,false>",
    "mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<0,true>",
    "mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<1,false>",
    "mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<1,true>",
    "mlx_paged_prefill_reduce_cuda<false>",
    "mlx_paged_prefill_reduce_cuda<true>",
    "mlx_paged_prefill_reduce_multi_lane_cuda<false>",
    "mlx_paged_prefill_reduce_multi_lane_cuda<true>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<1,false,false>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<1,false,true>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<1,true,false>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<1,true,true>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<2,false,false>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<2,false,true>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<2,true,false>",
    "mlx_paged_attention_grouped_gqa16_d128_cuda<2,true,true>",
    "mlx_paged_attention_v2_reduce_cuda<1,false>",
    "mlx_paged_attention_v2_reduce_cuda<1,true>",
    "mlx_paged_attention_v2_reduce_cuda<2,false>",
    "mlx_paged_attention_v2_reduce_cuda<2,true>",
};

CUfunction paged_ops_hot_kernel(cu::Device& device, std::string_view entry) {
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotMusePagedEntries));
    for (const char* name : kHotMusePagedEntries) {
      s->emplace(name);
    }
    return s;
  }();
  if (hot_set->find(entry) == hot_set->end()) {
    return cu::jit_kernel(device, kPagedOpsCudaSrc, entry);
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
          kPagedOpsCudaSrc, sizeof(kPagedOpsCudaSrc) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kHotMusePagedEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = paged_ops_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_paged_ops_muse_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_paged_ops_muse_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));
      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kHotMusePagedEntries));
            for (const char* name : kHotMusePagedEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);
      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kHotMusePagedEntries));
      for (const char* name : kHotMusePagedEntries) {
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

struct PendingCudaGateScope {
  bool active{false};
  int base_committed{0};
  int total_rows{0};
  int consumed_rows{0};
  int gate_fused_rows{0};
  int expected_num_q_heads{0};
  int expected_num_kv_heads{0};
  int expected_head_size{0};
  std::optional<array> gate_2d;
};

thread_local PendingCudaGateScope g_pending_cuda_gate_scope;

constexpr int kPagedPartitionSize = 512;
constexpr int kPagedAttnThreads = 256;
constexpr int64_t kVarlenWorkspaceRows = 2048;
constexpr int kPagedPrefillTileRows = 8;
constexpr int kPagedPrefillMaxRows = 4096;
constexpr int kPagedPrefillMaxSplits = 32;
constexpr int kPagedVerifyMaxSplits = 128;
constexpr int kPagedVerifyRows = 16;

constexpr int paged_prefill_stride(int rows) {
  return ((rows + 31) / 32) * 32;
}

// Persistent per-(device, stream) V2 scratch workspace (`exp_sums`,
// `max_logits`, `tmp_out`). Eliminates 3 * N_layers per-step `cu::malloc_async`
// calls and keeps decode scratch pointer-stable for CUDA Graphs.
constexpr size_t kPagedV2IdleResidentBytes = size_t{32} << 20;

struct PagedAttnV2Workspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_stats = 0;
  size_t cap_tmp = 0;
  std::optional<array> exp_sums;
  std::optional<array> max_logits;
  std::optional<array> tmp_out;

  static size_t opt_bytes(const std::optional<array>& a) {
    return a ? a->nbytes() : 0;
  }

  size_t total_bytes_locked() const {
    return opt_bytes(exp_sums) + opt_bytes(max_logits) + opt_bytes(tmp_out);
  }

  void reset_locked() {
    exp_sums.reset();
    max_logits.reset();
    tmp_out.reset();
    cap_stats = 0;
    cap_tmp = 0;
  }

  static size_t bucket_size(size_t need, size_t min_sz, size_t step) {
    if (need <= min_sz) return min_sz;
    return ((need + step - 1) / step) * step;
  }

  static array alloc_f32(size_t elems, cu::CommandEncoder& encoder) {
    array a(Shape{static_cast<int>(elems)}, float32, nullptr, {});
    a.set_data(cu::malloc_async(a.nbytes(), encoder));
    return a;
  }

  void ensure_locked(
      size_t need_stats, size_t need_tmp, cu::CommandEncoder& encoder) {
    const bool grow_stats = !exp_sums || !max_logits || need_stats > cap_stats;
    const bool grow_tmp = !tmp_out || need_tmp > cap_tmp;
    if (!grow_stats && !grow_tmp) {
      return;
    }
    const size_t max_i32 =
        static_cast<size_t>(std::numeric_limits<int>::max());
    size_t next_stats = cap_stats;
    size_t next_tmp = cap_tmp;
    std::optional<array> next_es, next_ml, next_to;
    if (grow_stats) {
      next_stats = std::min(
          max_i32,
          bucket_size(std::max(need_stats, cap_stats), 16384ULL, 16384ULL));
      next_es.emplace(alloc_f32(next_stats, encoder));
      next_ml.emplace(alloc_f32(next_stats, encoder));
    }
    if (grow_tmp) {
      next_tmp = std::min(
          max_i32,
          bucket_size(
              std::max(need_tmp, cap_tmp),
              16384ULL * 128ULL,
              16384ULL * 128ULL));
      next_to.emplace(alloc_f32(next_tmp, encoder));
    }
    if (grow_stats) {
      if (exp_sums) encoder.add_temporary(std::move(*exp_sums));
      if (max_logits) encoder.add_temporary(std::move(*max_logits));
      exp_sums = std::move(next_es);
      max_logits = std::move(next_ml);
      cap_stats = next_stats;
    }
    if (grow_tmp) {
      if (tmp_out) encoder.add_temporary(std::move(*tmp_out));
      tmp_out = std::move(next_to);
      cap_tmp = next_tmp;
    }
  }
};

PagedAttnV2Workspace& get_paged_attn_v2_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, PagedAttnV2Workspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<PagedAttnV2Workspace*> entries;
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

struct PagedAttnV2Scratch {
  array exp_sums;
  array max_logits;
  array tmp_out;
};

PagedAttnV2Scratch acquire_paged_attn_v2_scratch(
    size_t need_stats,
    size_t need_tmp,
    cu::CommandEncoder& encoder,
    const Stream& stream) {
  auto& ws = get_paged_attn_v2_workspace(
      encoder.device().cuda_device(), stream.index);
  uint64_t my_gen = 0;
  size_t ws_bytes = 0;
  std::optional<array> es_ref, ml_ref, to_ref;
  {
    std::lock_guard<std::mutex> lk(ws.mu);
    ws.ensure_locked(need_stats, need_tmp, encoder);
    my_gen = ++ws.use_gen;
    ws_bytes = ws.total_bytes_locked();
    es_ref = *ws.exp_sums;
    ml_ref = *ws.max_logits;
    to_ref = *ws.tmp_out;
  }
  encoder.add_temporary(*es_ref);
  encoder.add_temporary(*ml_ref);
  encoder.add_temporary(*to_ref);
  if (ws_bytes > kPagedV2IdleResidentBytes) {
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen &&
          ws.total_bytes_locked() > kPagedV2IdleResidentBytes) {
        ws.reset_locked();
      }
    });
  }
  return PagedAttnV2Scratch{
      std::move(*es_ref), std::move(*ml_ref), std::move(*to_ref)};
}

constexpr int64_t ceil_div_nonnegative_i32(int32_t value, int32_t divisor) {
  const int64_t wide_value = static_cast<int64_t>(value);
  const int64_t wide_divisor = static_cast<int64_t>(divisor);
  return wide_value / wide_divisor + (wide_value % wide_divisor != 0);
}

inline CUdeviceptr ptr_with_byte_offset(const array& arr, int64_t byte_offset) {
  return reinterpret_cast<CUdeviceptr>(
      static_cast<char*>(gpu_ptr<void>(arr)) + static_cast<size_t>(byte_offset));
}

int x_pack_for(KvDtype kv_dtype) {
  switch (kv_dtype) {
    case KvDtype::Fp16:
    case KvDtype::Bf16:
      return 8;
    case KvDtype::Int8:
    case KvDtype::Nvfp4:
      return 16;
  }
  return 8;
}

Dtype io_dtype_for_kv_dtype(KvDtype kv_dtype) {
  switch (kv_dtype) {
    case KvDtype::Fp16:
      return float16;
    case KvDtype::Bf16:
    case KvDtype::Int8:
    case KvDtype::Nvfp4:
      return bfloat16;
  }
  return bfloat16;
}

Dtype cache_dtype_for_kv_dtype(KvDtype kv_dtype) {
  switch (kv_dtype) {
    case KvDtype::Fp16:
      return float16;
    case KvDtype::Bf16:
      return bfloat16;
    case KvDtype::Int8:
      return int8;
    case KvDtype::Nvfp4:
      return uint8;
  }
  return bfloat16;
}

bool is_supported_head_size(int head_size) {
  switch (head_size) {
    case 32:
    case 64:
    case 80:
    case 96:
    case 112:
    case 120:
    case 128:
    case 192:
    case 256:
    case 512:
      return true;
    default:
      return false;
  }
}

bool is_supported_block_size(int block_size) {
  return block_size == 8 || block_size == 16 || block_size == 32;
}

int64_t paged_prefill_workspace_floats(
    int rows, int splits, int num_q_heads, int head_size) {
  const int64_t tiles =
      (static_cast<int64_t>(rows) + kPagedPrefillTileRows - 1) /
      kPagedPrefillTileRows;
  return tiles * static_cast<int64_t>(splits) *
      static_cast<int64_t>(kPagedPrefillTileRows) *
      static_cast<int64_t>(num_q_heads) *
      (static_cast<int64_t>(head_size) + 2);
}

// In MLX, unscheduled/tracer arrays carry default `Flags{true, true, true}` and
// `offset == 0` until their producer primitive executes `eval_gpu`. Only skip
// `contiguous(..., false, s)` when `arr` is already evaluated (and not a
// tracer) so lazy non-contiguous views (e.g., `Split`+`Reshape` from merged
// `kv_proj`) are materialized before `eval_gpu`. `Contiguous::eval_gpu` is
// zero-copy (`copy_shared_buffer`) when its evaluated input is already
// row-contiguous and compact, while preserving non-zero offsets on compact
// slices so `require_row_contiguous_head_offset` still rejects unaligned views.
array ensure_row_contiguous(
    const array& arr, Stream s, bool require_zero_offset = false) {
  if (!arr.is_tracer() && arr.status() != array::Status::unscheduled &&
      arr.flags().row_contiguous &&
      (!require_zero_offset || arr.offset() == 0)) {
    return arr;
  }
  return contiguous(arr, false, s);
}

// Non-blocking per-device D2H copy stream used ONLY for arrays whose
// `status() == array::Status::available` (guaranteed completely written before
// any stream work in the active CommandEncoder). Copying on an independent
// `cudaStreamNonBlocking` stream avoids both legacy-stream-0 serialization and
// `encoder.commit()` + `cudaStreamSynchronize(encoder.stream())` stalls when
// MLX's allocator migrated metadata >= 16 KiB (`cu::page_size`) to device RAM.
void copy_available_device_to_host(
    int device_index, void* dst, const void* src, size_t nbytes) {
  static std::mutex mu;
  static std::vector<cudaStream_t> streams;
  std::lock_guard<std::mutex> lock(mu);
  if (device_index < 0) {
    throw std::runtime_error(
        "copy_available_device_to_host: invalid CUDA device index");
  }
  const size_t idx = static_cast<size_t>(device_index);
  cu::device(device_index).make_current();
  if (idx >= streams.size()) {
    streams.resize(idx + 1, nullptr);
  }
  if (streams[idx] == nullptr) {
    CHECK_CUDA_ERROR(
        cudaStreamCreateWithFlags(&streams[idx], cudaStreamNonBlocking));
  }
  CHECK_CUDA_ERROR(
      cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, streams[idx]));
  CHECK_CUDA_ERROR(cudaStreamSynchronize(streams[idx]));
}

// Safely read small host/device metadata arrays (`seq_lens`, `block_table`,
// `cu_seqlens_q`, `slot_mapping`, `slots`) WITHOUT calling `arr.data<T>()`,
// which would trigger `move_to_unified_memory` with a null stream and
// permanently migrate GPU buffers or ignore uncommitted CommandEncoder nodes.
//
// Fast path: any array that is already `Status::available` is guaranteed
// completely written (`array::init` synchronously finishes
// `move_to_device_memory`, and `wait()`/`is_available()` verify event
// completion). Host-resident (`cbuf->device == -1`) copies via `std::memcpy`;
// device-resident (`cbuf->device >= 0`, e.g. >= 16 KiB `slot_mapping` or
// `block_table`) copies on a dedicated `cudaStreamNonBlocking` stream without
// committing or synchronizing `encoder.stream()`.
//
// NOTE: intentionally checks `arr.status() == array::Status::available` (NOT
// `arr.is_available()`) because inside `eval_gpu`, same-tape intermediates
// produced during synchronous `eval()` have `Status::evaluated` with no event
// while still uncommitted in `encoder` — those MUST take the slow path below.
template <typename T>
void read_metadata_host(
    const array& arr, cu::CommandEncoder& encoder, std::vector<T>& out) {
  const size_t n = arr.size();
  out.resize(n);
  if (n == 0) {
    return;
  }
  const auto* cbuf = static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    throw std::runtime_error("read_metadata_host: null backing CudaBuffer");
  }
  const char* src = static_cast<const char*>(cbuf->data) + arr.offset();
  if (arr.status() == array::Status::available) {
    if (cbuf->device == -1) {
      std::memcpy(out.data(), src, n * sizeof(T));
    } else {
      copy_available_device_to_host(cbuf->device, out.data(), src, n * sizeof(T));
      if (cbuf->device != encoder.device().cuda_device()) {
        encoder.device().make_current();
      }
    }
    return;
  }
  encoder.device().make_current();
  encoder.commit();
  mlx_node::inkling2_cuda::clear_kv_pool_reads(encoder);
  if (cbuf->device >= 0) {
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost,
        encoder.stream()));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(encoder.stream()));
  } else {
    CHECK_CUDA_ERROR(cudaStreamSynchronize(encoder.stream()));
    std::memcpy(out.data(), src, n * sizeof(T));
  }
}

// Small 64-entry LRU cache of validated available `block_table` (1D/2D)
// and `slot_mapping` arrays (both host-resident `cbuf->device == -1` and
// device-resident `cbuf->device >= 0`). Holding the ref-counted `array`
// prevents its `id()` and backing buffer from being freed/reused while cached,
// and registering with `mlx_cuda_register_workspace_cleaner` releases retained
// references on synchronized idle / model-unload drains.
struct ValidatedBlockTableCache {
  static constexpr size_t kMaxEntries = 64;

  struct Entry1D {
    array arr;
    const void* buf_ptr;
    int64_t validated_used;
    int32_t validated_num_blocks;
  };

  struct Entry2D {
    array arr;
    const void* buf_ptr;
    uint32_t num_seqs;
    uint32_t max_blocks_per_seq;
    int32_t validated_num_blocks;
    std::vector<int64_t> validated_used_per_row;
  };

  struct SlotEntry {
    array arr;
    const void* buf_ptr;
    int64_t validated_num_tokens;
    int64_t validated_pool_capacity;
  };

  std::mutex mu;
  std::deque<Entry1D> lru_1d;
  std::deque<Entry2D> lru_2d;
  std::deque<SlotEntry> lru_slots;

  static ValidatedBlockTableCache& instance() {
    static auto* cache = new ValidatedBlockTableCache();
    static const bool registered = []() {
      mlx_cuda_register_workspace_cleaner([]() {
        auto& c = instance();
        std::deque<Entry1D> drop_1d;
        std::deque<Entry2D> drop_2d;
        std::deque<SlotEntry> drop_slots;
        {
          std::lock_guard<std::mutex> lk(c.mu);
          drop_1d.swap(c.lru_1d);
          drop_2d.swap(c.lru_2d);
          drop_slots.swap(c.lru_slots);
        }
      });
      return true;
    }();
    (void)registered;
    return *cache;
  }

  bool lookup_1d(const array& block_table, int64_t used, int32_t num_blocks) {
    const void* cur_ptr = block_table.buffer().ptr();
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = lru_1d.begin(); it != lru_1d.end(); ++it) {
      if (it->arr.id() == block_table.id() &&
          it->buf_ptr == cur_ptr &&
          it->arr.offset() == block_table.offset() &&
          it->arr.data_size() == block_table.data_size()) {
        if (used <= it->validated_used &&
            num_blocks >= it->validated_num_blocks) {
          if (it != lru_1d.begin()) {
            Entry1D hit = std::move(*it);
            lru_1d.erase(it);
            lru_1d.push_front(std::move(hit));
          }
          return true;
        }
        return false;
      }
    }
    return false;
  }

  void insert_1d(const array& block_table, int64_t used, int32_t num_blocks) {
    const void* cur_ptr = block_table.buffer().ptr();
    std::optional<Entry1D> evicted;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (auto it = lru_1d.begin(); it != lru_1d.end(); ++it) {
        if (it->arr.id() == block_table.id() &&
            it->arr.offset() == block_table.offset() &&
            it->arr.data_size() == block_table.data_size()) {
          if (it->buf_ptr != cur_ptr ||
              !(used <= it->validated_used &&
                num_blocks >= it->validated_num_blocks)) {
            it->buf_ptr = cur_ptr;
            it->validated_used = used;
            it->validated_num_blocks = num_blocks;
          }
          if (it != lru_1d.begin()) {
            Entry1D updated = std::move(*it);
            lru_1d.erase(it);
            lru_1d.push_front(std::move(updated));
          }
          return;
        }
      }
      if (lru_1d.size() >= kMaxEntries) {
        evicted.emplace(std::move(lru_1d.back()));
        lru_1d.pop_back();
      }
      lru_1d.push_front(Entry1D{block_table, cur_ptr, used, num_blocks});
    }
  }

  bool lookup_2d(
      const array& block_table,
      uint32_t num_seqs,
      uint32_t max_blocks_per_seq,
      const std::vector<int32_t>& host_seq_lens,
      int32_t block_size,
      int32_t num_blocks) {
    const void* cur_ptr = block_table.buffer().ptr();
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = lru_2d.begin(); it != lru_2d.end(); ++it) {
      if (it->arr.id() == block_table.id() &&
          it->buf_ptr == cur_ptr &&
          it->arr.offset() == block_table.offset() &&
          it->arr.data_size() == block_table.data_size() &&
          it->num_seqs == num_seqs &&
          it->max_blocks_per_seq == max_blocks_per_seq) {
        if (num_blocks < it->validated_num_blocks ||
            it->validated_used_per_row.size() != num_seqs) {
          return false;
        }
        for (uint32_t i = 0; i < num_seqs; ++i) {
          if (ceil_div_nonnegative_i32(host_seq_lens[i], block_size) >
              it->validated_used_per_row[i]) {
            return false;
          }
        }
        if (it != lru_2d.begin()) {
          Entry2D hit = std::move(*it);
          lru_2d.erase(it);
          lru_2d.push_front(std::move(hit));
        }
        return true;
      }
    }
    return false;
  }

  void insert_2d(
      const array& block_table,
      uint32_t num_seqs,
      uint32_t max_blocks_per_seq,
      std::vector<int64_t> used_per_row,
      int32_t num_blocks) {
    const void* cur_ptr = block_table.buffer().ptr();
    std::optional<Entry2D> evicted;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (auto it = lru_2d.begin(); it != lru_2d.end(); ++it) {
        if (it->arr.id() == block_table.id() &&
            it->arr.offset() == block_table.offset() &&
            it->arr.data_size() == block_table.data_size() &&
            it->num_seqs == num_seqs &&
            it->max_blocks_per_seq == max_blocks_per_seq) {
          bool already_covered = (it->buf_ptr == cur_ptr) &&
              (num_blocks >= it->validated_num_blocks) &&
              (it->validated_used_per_row.size() == used_per_row.size());
          if (already_covered) {
            for (size_t i = 0; i < used_per_row.size(); ++i) {
              if (used_per_row[i] > it->validated_used_per_row[i]) {
                already_covered = false;
                break;
              }
            }
          }
          if (!already_covered) {
            it->buf_ptr = cur_ptr;
            it->validated_num_blocks = num_blocks;
            it->validated_used_per_row = std::move(used_per_row);
          }
          if (it != lru_2d.begin()) {
            Entry2D updated = std::move(*it);
            lru_2d.erase(it);
            lru_2d.push_front(std::move(updated));
          }
          return;
        }
      }
      if (lru_2d.size() >= kMaxEntries) {
        evicted.emplace(std::move(lru_2d.back()));
        lru_2d.pop_back();
      }
      lru_2d.push_front(Entry2D{
          block_table, cur_ptr, num_seqs, max_blocks_per_seq, num_blocks,
          std::move(used_per_row)});
    }
  }

  bool lookup_slots(
      const array& slot_mapping, int64_t num_tokens, int64_t pool_capacity) {
    const void* cur_ptr = slot_mapping.buffer().ptr();
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = lru_slots.begin(); it != lru_slots.end(); ++it) {
      if (it->arr.id() == slot_mapping.id() &&
          it->buf_ptr == cur_ptr &&
          it->arr.offset() == slot_mapping.offset() &&
          it->arr.data_size() == slot_mapping.data_size()) {
        if (num_tokens <= it->validated_num_tokens &&
            pool_capacity >= it->validated_pool_capacity) {
          if (it != lru_slots.begin()) {
            SlotEntry hit = std::move(*it);
            lru_slots.erase(it);
            lru_slots.push_front(std::move(hit));
          }
          return true;
        }
        return false;
      }
    }
    return false;
  }

  void insert_slots(
      const array& slot_mapping, int64_t num_tokens, int64_t pool_capacity) {
    const void* cur_ptr = slot_mapping.buffer().ptr();
    std::optional<SlotEntry> evicted;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (auto it = lru_slots.begin(); it != lru_slots.end(); ++it) {
        if (it->arr.id() == slot_mapping.id() &&
            it->arr.offset() == slot_mapping.offset() &&
            it->arr.data_size() == slot_mapping.data_size()) {
          if (it->buf_ptr != cur_ptr ||
              !(num_tokens <= it->validated_num_tokens &&
                pool_capacity >= it->validated_pool_capacity)) {
            it->buf_ptr = cur_ptr;
            it->validated_num_tokens = num_tokens;
            it->validated_pool_capacity = pool_capacity;
          }
          if (it != lru_slots.begin()) {
            SlotEntry updated = std::move(*it);
            lru_slots.erase(it);
            lru_slots.push_front(std::move(updated));
          }
          return;
        }
      }
      if (lru_slots.size() >= kMaxEntries) {
        evicted.emplace(std::move(lru_slots.back()));
        lru_slots.pop_back();
      }
      lru_slots.push_front(
          SlotEntry{slot_mapping, cur_ptr, num_tokens, pool_capacity});
    }
  }
};

// Full-coverage block-table validator for 1D tables (prefill / tree-verify):
// - Host-resident (`Status::available && cbuf->device == -1`): validates all
//   `used` entries directly in host RAM with no size cap (zero CUDA calls).
// - Device-resident (`Status::available && cbuf->device >= 0`): checks the
//   16-entry LRU cache; on miss reads via `read_metadata_host`, validates all
//   `used` entries, and caches `(block_table, used, num_blocks)`.
// - Lazy (`Status != available`): always reads via `read_metadata_host` and
//   validates all `used` entries without caching.
void validate_block_table_1d(
    const array& block_table,
    int64_t used,
    int32_t num_blocks,
    cu::CommandEncoder& encoder,
    const char* op_name) {
  if (used <= 0) {
    return;
  }
  auto check_entries = [&](const int32_t* tbl) {
    for (int64_t j = 0; j < used; ++j) {
      const int32_t blk = tbl[j];
      if (blk < 0 || blk >= num_blocks) {
        std::ostringstream msg;
        msg << "[runtime] " << op_name << ": block_table[" << j << "] (" << blk
            << ") out of range [0, " << num_blocks << ")";
        throw std::invalid_argument(msg.str());
      }
    }
  };

  if (block_table.status() == array::Status::available) {
    const auto* cbuf =
        static_cast<const cu::CudaBuffer*>(block_table.buffer().ptr());
    if (cbuf == nullptr || cbuf->data == nullptr) {
      throw std::runtime_error(
          "validate_block_table_1d: null backing CudaBuffer");
    }
    auto& cache = ValidatedBlockTableCache::instance();
    if (cache.lookup_1d(block_table, used, num_blocks)) {
      return;
    }
    if (cbuf->device == -1) {
      const auto* tbl = reinterpret_cast<const int32_t*>(
          static_cast<const char*>(cbuf->data) + block_table.offset());
      check_entries(tbl);
    } else {
      std::vector<int32_t> host_table;
      read_metadata_host<int32_t>(block_table, encoder, host_table);
      check_entries(host_table.data());
    }
    cache.insert_1d(block_table, used, num_blocks);
    return;
  }

  std::vector<int32_t> host_table;
  read_metadata_host<int32_t>(block_table, encoder, host_table);
  check_entries(host_table.data());
}

// Full-coverage block-table validator for 2D tables (decode / varlen):
// - Host-resident (`Status::available && cbuf->device == -1`): validates all
//   used `(i, j)` entries directly in host RAM with no size cap.
// - Device-resident (`Status::available && cbuf->device >= 0`): checks the
//   16-entry LRU cache keyed by `(arr, num_seqs, max_blocks_per_seq,
//   used_per_row, num_blocks)`; validates via `read_metadata_host` on miss.
// - Lazy (`Status != available`): always reads via `read_metadata_host` and
//   validates all used `(i, j)` entries without caching.
void validate_block_table_2d(
    const array& block_table,
    const std::vector<int32_t>& host_seq_lens,
    uint32_t num_seqs,
    uint32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t num_blocks,
    cu::CommandEncoder& encoder,
    const char* op_name) {
  if (num_seqs == 0) {
    return;
  }
  bool any_used = false;
  for (uint32_t i = 0; i < num_seqs; ++i) {
    if (host_seq_lens[i] > 0) {
      any_used = true;
      break;
    }
  }
  if (!any_used) {
    return;
  }
  auto check_entries = [&](const int32_t* tbl) {
    for (uint32_t i = 0; i < num_seqs; ++i) {
      const int64_t num_used_blocks =
          ceil_div_nonnegative_i32(host_seq_lens[i], block_size);
      const size_t row_off =
          static_cast<size_t>(i) * static_cast<size_t>(max_blocks_per_seq);
      for (int64_t j = 0; j < num_used_blocks; ++j) {
        const int32_t blk = tbl[row_off + static_cast<size_t>(j)];
        if (blk < 0 || blk >= num_blocks) {
          std::ostringstream msg;
          msg << "[runtime] " << op_name << ": block_table[" << i << ", " << j
              << "] (" << blk << ") out of range [0, " << num_blocks << ")";
          throw std::invalid_argument(msg.str());
        }
      }
    }
  };

  if (block_table.status() == array::Status::available) {
    const auto* cbuf =
        static_cast<const cu::CudaBuffer*>(block_table.buffer().ptr());
    if (cbuf == nullptr || cbuf->data == nullptr) {
      throw std::runtime_error(
          "validate_block_table_2d: null backing CudaBuffer");
    }
    auto& cache = ValidatedBlockTableCache::instance();
    if (cache.lookup_2d(
            block_table, num_seqs, max_blocks_per_seq, host_seq_lens,
            block_size, num_blocks)) {
      return;
    }
    if (cbuf->device == -1) {
      const auto* tbl = reinterpret_cast<const int32_t*>(
          static_cast<const char*>(cbuf->data) + block_table.offset());
      check_entries(tbl);
    } else {
      std::vector<int32_t> host_table;
      read_metadata_host<int32_t>(block_table, encoder, host_table);
      check_entries(host_table.data());
    }
    std::vector<int64_t> used_per_row(num_seqs);
    for (uint32_t i = 0; i < num_seqs; ++i) {
      used_per_row[i] = ceil_div_nonnegative_i32(host_seq_lens[i], block_size);
    }
    cache.insert_2d(
        block_table, num_seqs, max_blocks_per_seq, std::move(used_per_row),
        num_blocks);
    return;
  }

  std::vector<int32_t> host_table;
  read_metadata_host<int32_t>(block_table, encoder, host_table);
  check_entries(host_table.data());
}

// Full-coverage `slot_mapping` bounds validator (negative slots are valid
// padding skips; any non-negative slot >= `pool_capacity` is rejected).
void validate_slot_mapping_1d(
    const array& slot_mapping,
    int64_t num_tokens,
    int64_t pool_capacity,
    cu::CommandEncoder& encoder,
    const char* op_name) {
  if (num_tokens <= 0) {
    return;
  }
  auto check_slots = [&](const int64_t* slots) {
    int64_t max_slot = -1;
    for (int64_t i = 0; i < num_tokens; ++i) {
      if (slots[i] >= 0 && slots[i] > max_slot) {
        max_slot = slots[i];
      }
    }
    if (max_slot >= pool_capacity) {
      std::ostringstream msg;
      msg << "[runtime] " << op_name << ": slot_mapping max (" << max_slot
          << ") exceeds pool capacity (" << pool_capacity << ")";
      throw std::invalid_argument(msg.str());
    }
  };

  if (slot_mapping.status() == array::Status::available) {
    const auto* cbuf =
        static_cast<const cu::CudaBuffer*>(slot_mapping.buffer().ptr());
    if (cbuf == nullptr || cbuf->data == nullptr) {
      throw std::runtime_error(
          "validate_slot_mapping_1d: null backing CudaBuffer");
    }
    auto& cache = ValidatedBlockTableCache::instance();
    if (cache.lookup_slots(slot_mapping, num_tokens, pool_capacity)) {
      return;
    }
    if (cbuf->device == -1) {
      const auto* slots = reinterpret_cast<const int64_t*>(
          static_cast<const char*>(cbuf->data) + slot_mapping.offset());
      check_slots(slots);
    } else {
      std::vector<int64_t> host_slots;
      read_metadata_host<int64_t>(slot_mapping, encoder, host_slots);
      check_slots(host_slots.data());
    }
    cache.insert_slots(slot_mapping, num_tokens, pool_capacity);
    return;
  }

  std::vector<int64_t> host_slots;
  read_metadata_host<int64_t>(slot_mapping, encoder, host_slots);
  check_slots(host_slots.data());
}

void validate_paged_attention_plan(
    uint8_t route_hint, uint32_t grouped_stripes) {
  if (grouped_stripes != 0 &&
      (grouped_stripes < 4 ||
       grouped_stripes > (route_hint == 3 ? 1024u : 256u) ||
       (grouped_stripes & (grouped_stripes - 1)) != 0 ||
       (route_hint != 1 && route_hint != 3))) {
    throw std::invalid_argument(
        "paged attention stripes require grouped route and a supported power of two");
  }
  if (route_hint > 3) {
    throw std::invalid_argument(
        "paged_attention_with_route_hint: route_hint must be 0, 1, 2, or 3");
  }
}

void require_row_contiguous(
    const array& arr, const char* op_name, const char* input_name) {
  if (!arr.flags().row_contiguous) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << input_name
        << " must be row-contiguous";
    throw std::invalid_argument(msg.str());
  }
}

bool is_head_aligned_offset(const array& arr) {
  if (arr.offset() == 0) {
    return true;
  }
  const int64_t head_bytes = arr.ndim() == 0
      ? 0
      : static_cast<int64_t>(arr.shape(-1)) *
          static_cast<int64_t>(arr.itemsize());
  return head_bytes > 0 && arr.offset() % head_bytes == 0;
}

void require_row_contiguous_head_offset(
    const array& arr, const char* op_name, const char* input_name) {
  require_row_contiguous(arr, op_name, input_name);
  if (is_head_aligned_offset(arr)) {
    return;
  }
  const int64_t head_bytes = arr.ndim() == 0
      ? 0
      : static_cast<int64_t>(arr.shape(-1)) *
          static_cast<int64_t>(arr.itemsize());
  std::ostringstream msg;
  msg << "[validator] [" << op_name << "] " << input_name
      << " offset must be a multiple of one head (" << head_bytes
      << " bytes); got offset " << arr.offset();
  throw std::invalid_argument(msg.str());
}

void require_row_contiguous_zero_offset(
    const array& arr, const char* op_name, const char* input_name) {
  require_row_contiguous(arr, op_name, input_name);
  if (arr.offset() != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << input_name
        << " must have offset 0; got offset " << arr.offset();
    throw std::invalid_argument(msg.str());
  }
}

void validate_kv_scales(
    const array& k_pool,
    const array& k_scale,
    const array& v_scale,
    int num_kv_heads,
    int block_size,
    int head_size,
    KvDtype kv_dtype,
    bool read,
    const char* op_name) {
  if (kv_dtype == KvDtype::Nvfp4) {
    if (read) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] nvfp4 paged attention is served via QSA kernels, not PagedAttentionCuda";
      throw std::invalid_argument(msg.str());
    }
    if (head_size <= 0 || (head_size % 16) != 0) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] nvfp4 requires head_size > 0 divisible by 16; got " << head_size;
      throw std::invalid_argument(msg.str());
    }
    if (k_scale.dtype() != uint8 || v_scale.dtype() != uint8) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] nvfp4 k_scale / v_scale must be uint8";
      throw std::invalid_argument(msg.str());
    }
    const Shape expected{
        k_pool.ndim() > 0 ? k_pool.shape(0) : 0, num_kv_heads, block_size,
        head_size / 16};
    if (k_scale.shape() != expected || v_scale.shape() != expected) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] nvfp4 k_scale / v_scale must be uint8 [num_blocks, "
          << "num_kv_heads, block_size, head_size/16]";
      throw std::invalid_argument(msg.str());
    }
    return;
  }
  if (k_scale.dtype() != float32 || v_scale.dtype() != float32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] k_scale / v_scale must be float32";
    throw std::invalid_argument(msg.str());
  }
  if (kv_dtype != KvDtype::Int8) {
    if (k_scale.size() != 1 || v_scale.size() != 1) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] k_scale / v_scale must be 1-element arrays";
      throw std::invalid_argument(msg.str());
    }
    return;
  }
  const Shape expected{
      k_pool.ndim() > 0 ? k_pool.shape(0) : 0, num_kv_heads, block_size};
  if (k_scale.shape() != expected || v_scale.shape() != expected) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] int8 k_scale / v_scale must be float32 [num_blocks, "
        << "num_kv_heads, block_size] = [" << expected[0] << ", "
        << expected[1] << ", " << expected[2] << "]";
    throw std::invalid_argument(msg.str());
  }
  if (head_size != 128 && head_size != 256) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] int8 paged pools have head_size "
        << "128 or 256 only; got " << head_size;
    throw std::invalid_argument(msg.str());
  }
  if (read && block_size != 16 && block_size != 32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] int8 paged reads have block_size "
        << "16 or 32 only; got " << block_size;
    throw std::invalid_argument(msg.str());
  }
}

void validate_score_scales(
    const array& score_scales,
    int rows,
    int num_q_heads,
    KvDtype kv_dtype,
    const char* op_name) {
  require_row_contiguous_zero_offset(score_scales, op_name, "score_scales");
  if (kv_dtype != KvDtype::Int8 || score_scales.dtype() != float32 ||
      score_scales.shape() != Shape{rows, num_q_heads}) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] score_scales must be float32 [query rows, query heads] over INT8 pages";
    throw std::invalid_argument(msg.str());
  }
}

void validate_keys_token_major_read_pools(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    int block_size,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    const char* op_name) {
  if (kv_dtype != KvDtype::Int8 || block_size != 32 || q.dtype() != bfloat16 ||
      (head_size != 128 && head_size != 256)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] keys-token-major read requires int8, block_size 32, bf16 queries, "
        << "and head_size 128 or 256; got kv_dtype "
        << static_cast<int>(kv_dtype) << ", block_size " << block_size
        << ", head_size " << head_size;
    throw std::invalid_argument(msg.str());
  }
  const Shape keys{k_pool.shape(0), num_kv_heads, block_size, head_size};
  const Shape values{k_pool.shape(0), num_kv_heads, head_size, block_size};
  if (k_pool.shape() != keys || v_pool.shape() != values) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] keys-token-major page needs K "
        << "[num_blocks, " << num_kv_heads << ", " << block_size << ", "
        << head_size << "] and V [num_blocks, " << num_kv_heads << ", "
        << head_size << ", " << block_size << "]";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_kv_write_inputs(
    const array& k_pool,
    const array& v_pool,
    const array& new_k,
    const array& new_v,
    const array& slot_mapping,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_kv_heads,
    int head_size,
    int x_pack,
    KvDtype kv_dtype,
    bool values_token_major,
    const char* op_name) {
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous(new_k, op_name, "new_k");
  require_row_contiguous(new_v, op_name, "new_v");
  require_row_contiguous_zero_offset(slot_mapping, op_name, "slot_mapping");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");

  if (num_kv_heads <= 0 || num_kv_heads > 65535) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] num_kv_heads (" << num_kv_heads
        << ") must be in 1..65535";
    throw std::invalid_argument(msg.str());
  }
  if (head_size <= 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] head_size (" << head_size
        << ") must be > 0";
    throw std::invalid_argument(msg.str());
  }
  if (block_size <= 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_size (" << block_size
        << ") must be > 0";
    throw std::invalid_argument(msg.str());
  }
  if (x_pack <= 0 || head_size % x_pack != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] x_pack (" << x_pack
        << ") must be positive and divide head_size (" << head_size << ")";
    throw std::invalid_argument(msg.str());
  }

  const bool keys_token_major = !values_token_major && k_pool.ndim() == 4;
  const int x_pack_expected = (values_token_major || keys_token_major)
      ? head_size
      : x_pack_for(kv_dtype);
  if (x_pack != x_pack_expected) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] x_pack (" << x_pack
        << ") disagrees with expected x_pack (" << x_pack_expected
        << ") for kv_dtype " << static_cast<int>(kv_dtype);
    throw std::invalid_argument(msg.str());
  }

  const auto expected_cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (k_pool.dtype() != expected_cache_dtype ||
      v_pool.dtype() != expected_cache_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] k_pool / v_pool dtype disagrees with expected cache dtype "
        << expected_cache_dtype;
    throw std::invalid_argument(msg.str());
  }
  const auto expected_io_dtype = io_dtype_for_kv_dtype(kv_dtype);
  if (new_k.dtype() != expected_io_dtype ||
      new_v.dtype() != expected_io_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] new_k / new_v dtype disagrees with expected io dtype "
        << expected_io_dtype;
    throw std::invalid_argument(msg.str());
  }

  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/false, op_name);

  if (kv_dtype == KvDtype::Nvfp4 && !values_token_major) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] nvfp4 paged KV write requires values_token_major layout";
    throw std::invalid_argument(msg.str());
  }

  if (values_token_major) {
    const int stored_head_dim =
        (kv_dtype == KvDtype::Nvfp4) ? (head_size / 2) : head_size;
    const Shape page{
        k_pool.ndim() > 0 ? k_pool.shape(0) : 0, num_kv_heads, block_size,
        stored_head_dim};
    if (k_pool.shape() != page || v_pool.shape() != page) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] token-major page needs K and V "
          << "[num_blocks, " << num_kv_heads << ", " << block_size << ", "
          << stored_head_dim << "]";
      throw std::invalid_argument(msg.str());
    }
  } else if (keys_token_major) {
    if (kv_dtype != KvDtype::Int8 || block_size != 32) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] keys-token-major page requires int8 and block_size 32; got "
          << "kv_dtype " << static_cast<int>(kv_dtype) << ", block_size "
          << block_size;
      throw std::invalid_argument(msg.str());
    }
    const Shape keys{k_pool.shape(0), num_kv_heads, block_size, head_size};
    const Shape values{k_pool.shape(0), num_kv_heads, head_size, block_size};
    if (k_pool.shape() != keys || v_pool.shape() != values) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] keys-token-major page needs K "
          << "[num_blocks, " << num_kv_heads << ", " << block_size << ", "
          << head_size << "] and V [num_blocks, " << num_kv_heads << ", "
          << head_size << ", " << block_size << "]";
      throw std::invalid_argument(msg.str());
    }
  } else {
    if (k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] vLLM pools must have k_pool rank 5 and v_pool rank 4";
      throw std::invalid_argument(msg.str());
    }
    if (k_pool.shape(1) != num_kv_heads ||
        k_pool.shape(2) != head_size / x_pack ||
        k_pool.shape(3) != block_size || k_pool.shape(4) != x_pack ||
        v_pool.shape(1) != num_kv_heads || v_pool.shape(2) != head_size ||
        v_pool.shape(3) != block_size) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] vLLM pool shape mismatch";
      throw std::invalid_argument(msg.str());
    }
  }
  if (k_pool.shape(0) != v_pool.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] k_pool num_blocks ("
        << k_pool.shape(0) << ") disagrees with v_pool num_blocks ("
        << v_pool.shape(0) << ")";
    throw std::invalid_argument(msg.str());
  }

  if (new_k.ndim() != 3 || new_v.ndim() != 3) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] new_k and new_v must be rank 3 [num_tokens, num_kv_heads, head_size]";
    throw std::invalid_argument(msg.str());
  }
  if (new_k.shape(1) != num_kv_heads || new_v.shape(1) != num_kv_heads ||
      new_k.shape(2) != head_size || new_v.shape(2) != head_size ||
      new_k.shape(0) != new_v.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] new_k / new_v shape mismatch";
    throw std::invalid_argument(msg.str());
  }

  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int64 ||
      slot_mapping.shape(0) != new_k.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] slot_mapping must be rank 1 int64 [num_tokens]";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_attention_common(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    KvDtype kv_dtype,
    bool is_varlen,
    const char* op_name) {
  require_row_contiguous_head_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(block_table, op_name, "block_table");
  require_row_contiguous_zero_offset(seq_lens, op_name, "seq_lens");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");

  if (sliding_window < 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] sliding_window (" << sliding_window
        << ") must be >= 0";
    throw std::invalid_argument(msg.str());
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] invalid head counts: num_q_heads="
        << num_q_heads << ", num_kv_heads=" << num_kv_heads;
    throw std::invalid_argument(msg.str());
  }
  if (!is_supported_block_size(block_size)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_size (" << block_size
        << ") must be 8, 16, or 32";
    throw std::invalid_argument(msg.str());
  }
  if (!is_supported_head_size(head_size)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] unsupported head_size ("
        << head_size << ")";
    throw std::invalid_argument(msg.str());
  }

  const int x_pack_expected = x_pack_for(kv_dtype);
  if (head_size % x_pack_expected != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] head_size (" << head_size
        << ") must be divisible by x_pack (" << x_pack_expected << ")";
    throw std::invalid_argument(msg.str());
  }

  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/true, op_name);

  if (q.ndim() != 3 || q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q must be rank 3 [rows, num_q_heads, head_size]";
    throw std::invalid_argument(msg.str());
  }
  const auto expected_io_dtype = io_dtype_for_kv_dtype(kv_dtype);
  const auto expected_cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (q.dtype() != expected_io_dtype ||
      k_pool.dtype() != expected_cache_dtype ||
      v_pool.dtype() != expected_cache_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q/k_pool/v_pool dtype mismatch for kv_dtype "
        << static_cast<int>(kv_dtype);
    throw std::invalid_argument(msg.str());
  }

  const bool keys_token_major = k_pool.ndim() == 4;
  if (keys_token_major) {
    validate_keys_token_major_read_pools(
        q, k_pool, v_pool, block_size, num_kv_heads, head_size, kv_dtype,
        op_name);
  } else {
    if (k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] k_pool must be rank 5 (or rank 4 INT8 KTM) and v_pool rank 4";
      throw std::invalid_argument(msg.str());
    }
    if (k_pool.shape(0) != v_pool.shape(0) ||
        k_pool.shape(1) != num_kv_heads || v_pool.shape(1) != num_kv_heads ||
        k_pool.shape(2) != head_size / x_pack_expected ||
        k_pool.shape(3) != block_size || k_pool.shape(4) != x_pack_expected ||
        v_pool.shape(2) != head_size || v_pool.shape(3) != block_size) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] pool plane shape mismatch";
      throw std::invalid_argument(msg.str());
    }
  }
  if (k_pool.shape(0) != v_pool.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] k_pool/v_pool num_blocks mismatch";
    throw std::invalid_argument(msg.str());
  }

  if (block_table.ndim() != 2 || block_table.dtype() != int32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] block_table must be rank 2 int32 [num_seqs, max_blocks_per_seq]";
    throw std::invalid_argument(msg.str());
  }
  if (seq_lens.ndim() != 1 || seq_lens.dtype() != int32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] seq_lens must be rank 1 int32 [num_seqs]";
    throw std::invalid_argument(msg.str());
  }
  if (is_varlen) {
    if (block_table.shape(0) != seq_lens.shape(0)) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] block_table.shape(0) != seq_lens.shape(0)";
      throw std::invalid_argument(msg.str());
    }
  } else {
    if (block_table.shape(0) != q.shape(0) || seq_lens.shape(0) != q.shape(0)) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] block_table / seq_lens leading dim disagrees with q.shape(0)";
      throw std::invalid_argument(msg.str());
    }
  }
}

void validate_paged_attention_varlen_inputs(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    KvDtype kv_dtype,
    const char* op_name) {
  require_row_contiguous_zero_offset(cu_seqlens_q, op_name, "cu_seqlens_q");
  validate_paged_attention_common(
      q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale, block_size,
      num_q_heads, num_kv_heads, head_size, sliding_window, kv_dtype,
      /*is_varlen=*/true, op_name);
  if (cu_seqlens_q.ndim() != 1 || cu_seqlens_q.dtype() != int32 ||
      cu_seqlens_q.shape(0) != seq_lens.shape(0) + 1) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] cu_seqlens_q must be rank 1 int32 [num_seqs + 1]";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_prefill_inputs(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& block_table,
    const array& workspace,
    int committed_tokens,
    int rows,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    KvDtype kv_dtype,
    bool int8_queries,
    float scale,
    const char* op_name) {
  require_row_contiguous_head_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");
  require_row_contiguous_zero_offset(block_table, op_name, "block_table");
  require_row_contiguous_zero_offset(workspace, op_name, "workspace");

  if (kv_dtype != KvDtype::Bf16 && kv_dtype != KvDtype::Int8) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] kv_dtype must be bf16 or int8";
    throw std::invalid_argument(msg.str());
  }
  if (int8_queries && kv_dtype != KvDtype::Int8) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] int8_queries requires int8 pages";
    throw std::invalid_argument(msg.str());
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] invalid head counts";
    throw std::invalid_argument(msg.str());
  }
  if (!is_supported_head_size(head_size)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] unsupported head_size "
        << head_size;
    throw std::invalid_argument(msg.str());
  }
  if (block_size != 16 && block_size != 32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_size must be 16 or 32; got "
        << block_size;
    throw std::invalid_argument(msg.str());
  }
  if (max_splits != kPagedPrefillMaxSplits &&
      max_splits != kPagedVerifyMaxSplits) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] max_splits must be 32 (prefill) or 128 (verify)";
    throw std::invalid_argument(msg.str());
  }
  const int max_rows = (max_splits == kPagedVerifyMaxSplits)
      ? kPagedVerifyRows
      : kPagedPrefillMaxRows;
  if (rows <= 0 || rows > max_rows) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] rows (" << rows
        << ") must be in 1.." << max_rows;
    throw std::invalid_argument(msg.str());
  }
  if (splits <= 0 || splits > max_splits) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] splits (" << splits
        << ") must be in 1.." << max_splits;
    throw std::invalid_argument(msg.str());
  }
  if (committed_tokens < 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] committed_tokens must be >= 0";
    throw std::invalid_argument(msg.str());
  }
  if (sliding_window < 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] sliding_window must be >= 0";
    throw std::invalid_argument(msg.str());
  }
  if (std::abs(scale * std::sqrt(static_cast<float>(head_size)) - 1.0f) >
      1e-6f) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] scale must be 1/sqrt(head_size)";
    throw std::invalid_argument(msg.str());
  }
  if (q.ndim() != 3 || q.dtype() != bfloat16 || q.shape(0) != rows ||
      q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q must be bf16 [rows, num_q_heads, head_size]";
    throw std::invalid_argument(msg.str());
  }

  const int x = x_pack_for(kv_dtype);
  const auto cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (k_pool.dtype() != cache_dtype || v_pool.dtype() != cache_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] k_pool / v_pool dtype must match kv_dtype";
    throw std::invalid_argument(msg.str());
  }
  const bool keys_token_major = k_pool.ndim() == 4;
  if ((!keys_token_major && k_pool.ndim() != 5) || v_pool.ndim() != 4) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] k_pool must be rank 5 (or rank 4 KTM) and v_pool rank 4";
    throw std::invalid_argument(msg.str());
  }
  const int num_blocks = k_pool.shape(0);
  if (keys_token_major) {
    validate_keys_token_major_read_pools(
        q, k_pool, v_pool, block_size, num_kv_heads, head_size, kv_dtype,
        op_name);
  } else if (
      k_pool.shape() !=
          Shape{num_blocks, num_kv_heads, head_size / x, block_size, x} ||
      v_pool.shape() !=
          Shape{num_blocks, num_kv_heads, head_size, block_size}) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] vLLM pool plane shape mismatch";
    throw std::invalid_argument(msg.str());
  }

  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/true, op_name);

  if (block_table.dtype() != int32 ||
      !(block_table.ndim() == 1 ||
        (block_table.ndim() == 2 && block_table.shape(0) == 1))) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] block_table must be int32 [table_entries] or [1, table_entries]";
    throw std::invalid_argument(msg.str());
  }
  const int64_t needed =
      (static_cast<int64_t>(committed_tokens) + rows + block_size - 1) /
      block_size;
  if (static_cast<int64_t>(block_table.size()) < needed) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_table holds "
        << block_table.size() << " entries; need at least " << needed;
    throw std::invalid_argument(msg.str());
  }
  // When splits == 1, Stage 1 writes BF16 directly to out_attn and never reads
  // or writes workspace, so CUDA chunks in 2049..=4096 (always splits == 1)
  // reuse the standard 2048-row workspace bound without extra VRAM.
  const int64_t min_ws = (splits == 1)
      ? 0
      : paged_prefill_workspace_floats(rows, splits, num_q_heads, head_size);
  if (workspace.dtype() != float32 ||
      static_cast<int64_t>(workspace.size()) < min_ws) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] workspace must be float32 of at least " << min_ws << " elements";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_query_codes_inputs(
    const array& q,
    const array& positions,
    int num_q_heads,
    int head_size,
    const char* op_name) {
  require_row_contiguous_zero_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(positions, op_name, "positions");
  if (q.ndim() != 3 || q.dtype() != bfloat16 || q.shape(0) <= 0 ||
      q.shape(1) != num_q_heads || q.shape(2) != head_size ||
      (head_size != 128 && head_size != 256) || num_q_heads <= 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q must be bf16 [rows > 0, num_q_heads, 128 or 256]";
    throw std::invalid_argument(msg.str());
  }
  if (positions.ndim() != 1 || positions.dtype() != int32 ||
      positions.shape(0) != q.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] positions must be int32 [rows]";
    throw std::invalid_argument(msg.str());
  }
}

// Shared dispatcher for `PagedAttentionCuda` and `PagedAttentionVarlenCuda`.
void dispatch_paged_attention_cuda(
    cu::CommandEncoder& encoder,
    const Stream& stream,
    array& out,
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array* cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    const array* score_scales,
    int num_seqs,
    int num_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int block_size,
    int max_context_len,
    int max_blocks_per_seq,
    float scale,
    float softcap,
    int sliding_window,
    KvDtype kv_dtype) {
  const bool is_varlen = (cu_seqlens_q != nullptr);
  const bool keys_token_major = (k_pool.ndim() == 4);
  const int cache_mode = (kv_dtype == KvDtype::Fp16)
      ? 0
      : (kv_dtype == KvDtype::Bf16 ? 1 : (keys_token_major ? 3 : 2));
  const int out_mode =
      (kv_dtype == KvDtype::Fp16) ? 0 : (kv_dtype == KvDtype::Bf16 ? 1 : 2);
  const float softcapping = (softcap == 0.0f) ? 1.0f : softcap;
  const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));

  const bool use_grouped_gqa16_d128 =
      (head_size == 128) &&
      (num_kv_heads > 0) &&
      ((num_q_heads / num_kv_heads) == 16) &&
      (cache_mode == 1 || cache_mode == 2 || cache_mode == 3) &&
      ((cache_mode == 1 && (block_size == 8 || block_size == 16 || block_size == 32)) ||
       (cache_mode != 1 && (block_size == 16 || block_size == 32))) &&
      (((reinterpret_cast<uintptr_t>(gpu_ptr<void>(k_pool)) |
         reinterpret_cast<uintptr_t>(gpu_ptr<void>(v_pool))) & 15u) == 0);

  // Adaptive partition size for low-H_kv grouped GQA-16 decode (e.g. Muse-Glimmer
  // H_kv=2, SWA=2048): shrink partition_size to 128/256 so active CTAs saturate
  // 48 SMs instead of leaving 83% idle at kPagedPartitionSize=512.
  int partition_size = kPagedPartitionSize;
  if (use_grouped_gqa16_d128 && (num_rows * num_kv_heads) <= 16) {
    const int eff_ctx = (sliding_window > 0)
        ? std::min(max_context_len, sliding_window)
        : max_context_len;
    if (eff_ctx <= 4096) {
      partition_size = 128;
    } else if (eff_ctx <= 16384) {
      partition_size = 256;
    }
    while (partition_size < kPagedPartitionSize &&
           (max_context_len + partition_size - 1) / partition_size > 512) {
      partition_size *= 2;
    }
  }
  const bool use_v2 = use_grouped_gqa16_d128
      ? (max_context_len > std::max(partition_size, 256))
      : (max_context_len > partition_size);

  static constexpr const char* kStage1Entries[4][2][2] = {
      {
          {"mlx_paged_attention_cuda<0,false,false>",
           "mlx_paged_attention_cuda<0,false,true>"},
          {"mlx_paged_attention_cuda<0,true,false>",
           "mlx_paged_attention_cuda<0,true,true>"},
      },
      {
          {"mlx_paged_attention_cuda<1,false,false>",
           "mlx_paged_attention_cuda<1,false,true>"},
          {"mlx_paged_attention_cuda<1,true,false>",
           "mlx_paged_attention_cuda<1,true,true>"},
      },
      {
          {"mlx_paged_attention_cuda<2,false,false>",
           "mlx_paged_attention_cuda<2,false,true>"},
          {"mlx_paged_attention_cuda<2,true,false>",
           "mlx_paged_attention_cuda<2,true,true>"},
      },
      {
          {"mlx_paged_attention_cuda<3,false,false>",
           "mlx_paged_attention_cuda<3,false,true>"},
          {"mlx_paged_attention_cuda<3,true,false>",
           "mlx_paged_attention_cuda<3,true,true>"},
      },
  };
  static constexpr const char* kGroupedGqa16D128Entries[3][2][2] = {
      {
          {"mlx_paged_attention_grouped_gqa16_d128_cuda<1,false,false>",
           "mlx_paged_attention_grouped_gqa16_d128_cuda<1,false,true>"},
          {"mlx_paged_attention_grouped_gqa16_d128_cuda<1,true,false>",
           "mlx_paged_attention_grouped_gqa16_d128_cuda<1,true,true>"},
      },
      {
          {"mlx_paged_attention_grouped_gqa16_d128_cuda<2,false,false>",
           "mlx_paged_attention_grouped_gqa16_d128_cuda<2,false,true>"},
          {"mlx_paged_attention_grouped_gqa16_d128_cuda<2,true,false>",
           "mlx_paged_attention_grouped_gqa16_d128_cuda<2,true,true>"},
      },
      {
          {"mlx_paged_attention_grouped_gqa16_d128_cuda<3,false,false>",
           "mlx_paged_attention_grouped_gqa16_d128_cuda<3,false,true>"},
          {"mlx_paged_attention_grouped_gqa16_d128_cuda<3,true,false>",
           "mlx_paged_attention_grouped_gqa16_d128_cuda<3,true,true>"},
      },
  };
  const auto stage1_entry = [&](bool is_v2_kernel) -> const char* {
    if (use_grouped_gqa16_d128) {
      return kGroupedGqa16D128Entries[cache_mode - 1][is_varlen ? 1 : 0]
                                     [is_v2_kernel ? 1 : 0];
    }
    return kStage1Entries[cache_mode][is_varlen ? 1 : 0][is_v2_kernel ? 1 : 0];
  };
  const uint32_t stage1_grid_y = static_cast<uint32_t>(
      use_grouped_gqa16_d128 ? num_kv_heads : num_q_heads);
  const uint32_t stage1_block_x =
      use_grouped_gqa16_d128 ? 512u : static_cast<uint32_t>(kPagedAttnThreads);
  static constexpr const char* kReduceEntries[3][2] = {
      {"mlx_paged_attention_v2_reduce_cuda<0,false>",
       "mlx_paged_attention_v2_reduce_cuda<0,true>"},
      {"mlx_paged_attention_v2_reduce_cuda<1,false>",
       "mlx_paged_attention_v2_reduce_cuda<1,true>"},
      {"mlx_paged_attention_v2_reduce_cuda<2,false>",
       "mlx_paged_attention_v2_reduce_cuda<2,true>"},
  };

  mlx_node::inkling2_cuda::record_kv_pool_read(
      encoder, k_pool, v_pool,
      kv_dtype == KvDtype::Int8 ? &k_scale : nullptr,
      kv_dtype == KvDtype::Int8 ? &v_scale : nullptr);

  if (!use_v2) {
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    encoder.set_input_array(block_table);
    encoder.set_input_array(seq_lens);
    if (is_varlen) {
      encoder.set_input_array(*cu_seqlens_q);
    }
    if (score_scales != nullptr) {
      encoder.set_input_array(*score_scales);
    }
    encoder.set_output_array(out);

    auto kernel = paged_ops_hot_kernel(
        encoder.device(), stage1_entry(false));
    cu::KernelArgs args;
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append(out);
    args.append(q);
    args.append(k_pool);
    args.append(v_pool);
    args.append(k_scale);
    args.append(v_scale);
    args.append(block_table);
    args.append(seq_lens);
    if (is_varlen) {
      args.append(*cu_seqlens_q);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (score_scales != nullptr) {
      args.append(*score_scales);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(num_seqs);
    args.append<int32_t>(num_q_heads);
    args.append<int32_t>(num_kv_heads);
    args.append<int32_t>(head_size);
    args.append<int32_t>(block_size);
    args.append<int32_t>(max_blocks_per_seq);
    args.append<int32_t>(1);
    args.append<int32_t>(sliding_window);
    args.append<float>(scale);
    args.append<float>(softcapping);
    args.append<int32_t>(partition_size);
    args.append<int32_t>(num_blocks);

    encoder.add_kernel_node_raw(
        kernel, dim3(num_rows, stage1_grid_y, 1), dim3(stage1_block_x, 1, 1),
        {}, 0, args.args());
    return;
  }

  const int max_num_partitions =
      (max_context_len + partition_size - 1) / partition_size;
  if (max_num_partitions > 65535) {
    throw std::runtime_error(
        "PagedAttentionCuda: max_num_partitions exceeds CUDA grid.z limit (65535)");
  }

  // Tile single-sequence varlen V2 queries so scratch buffers stay bounded at
  // <= kVarlenWorkspaceRows row-partitions even at 1M+ context (mirroring Metal).
  const bool can_tile = is_varlen && (num_seqs == 1);
  const int tile_rows = can_tile
      ? static_cast<int>(std::clamp<int64_t>(
            kVarlenWorkspaceRows / static_cast<int64_t>(max_num_partitions),
            1,
            num_rows))
      : num_rows;
  const int num_tiles = (num_rows + tile_rows - 1) / tile_rows;
  const bool tiled = can_tile && (num_tiles > 1);

  const int64_t exp_sums_elems = static_cast<int64_t>(tile_rows) *
      static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(max_num_partitions);
  const int64_t tmp_out_elems =
      exp_sums_elems * static_cast<int64_t>(head_size);
  if (exp_sums_elems > std::numeric_limits<int>::max() ||
      tmp_out_elems > std::numeric_limits<int>::max()) {
    throw std::runtime_error(
        "PagedAttentionCuda: V2 workspace size exceeds INT_MAX");
  }

  auto scratch = acquire_paged_attn_v2_scratch(
      static_cast<size_t>(exp_sums_elems),
      static_cast<size_t>(tmp_out_elems),
      encoder,
      stream);
  array& exp_sums = scratch.exp_sums;
  array& max_logits = scratch.max_logits;
  array& tmp_out = scratch.tmp_out;

  std::optional<array> tile_meta;
  if (tiled) {
    std::vector<int32_t> host_meta(static_cast<size_t>(num_tiles) * 3u);
    for (int t = 0; t < num_tiles; ++t) {
      const int first = t * tile_rows;
      const int end = std::min(num_rows, first + tile_rows);
      host_meta[static_cast<size_t>(t) * 3u + 0u] =
          max_context_len - (num_rows - end);
      host_meta[static_cast<size_t>(t) * 3u + 1u] = 0;
      host_meta[static_cast<size_t>(t) * 3u + 2u] = end - first;
    }
    tile_meta.emplace(host_meta.data(), Shape{3 * num_tiles}, int32);
    encoder.add_temporary(*tile_meta);
  }

  auto stage1_kernel = paged_ops_hot_kernel(
      encoder.device(), stage1_entry(true));
  auto stage2_kernel = paged_ops_hot_kernel(
      encoder.device(), kReduceEntries[out_mode][is_varlen ? 1 : 0]);

  const int64_t q_row_bytes = static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(head_size) * static_cast<int64_t>(q.itemsize());
  const int64_t out_row_bytes = static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(head_size) * static_cast<int64_t>(out.itemsize());
  const int64_t ss_row_bytes =
      static_cast<int64_t>(num_q_heads) * static_cast<int64_t>(sizeof(float));

  for (int t = 0; t < num_tiles; ++t) {
    const int first = t * tile_rows;
    const int rows = std::min(tile_rows, num_rows - first);
    const int64_t q_off = static_cast<int64_t>(first) * q_row_bytes;
    const int64_t out_off = static_cast<int64_t>(first) * out_row_bytes;
    const int64_t ss_off = static_cast<int64_t>(first) * ss_row_bytes;
    const array& seq_arr = tiled ? *tile_meta : seq_lens;
    const int64_t seq_off = tiled ? static_cast<int64_t>(t) * 12 : int64_t{0};
    const array* cu_arr = tiled ? &(*tile_meta) : cu_seqlens_q;
    const int64_t cu_off = tiled ? static_cast<int64_t>(t) * 12 + 4 : int64_t{0};

    // Stage 1: partitioned attention into FP32 temporaries.
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    encoder.set_input_array(block_table);
    encoder.set_input_array(seq_arr);
    if (is_varlen && !tiled) {
      encoder.set_input_array(*cu_arr);
    }
    if (score_scales != nullptr) {
      encoder.set_input_array(*score_scales);
    }
    encoder.set_output_array(exp_sums);
    encoder.set_output_array(max_logits);
    encoder.set_output_array(tmp_out);

    cu::KernelArgs stage1_args;
    stage1_args.append(exp_sums);
    stage1_args.append(max_logits);
    stage1_args.append(tmp_out);
    stage1_args.append<CUdeviceptr>(0);
    stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(q, q_off));
    stage1_args.append(k_pool);
    stage1_args.append(v_pool);
    stage1_args.append(k_scale);
    stage1_args.append(v_scale);
    stage1_args.append(block_table);
    stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(seq_arr, seq_off));
    if (is_varlen) {
      stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(*cu_arr, cu_off));
    } else {
      stage1_args.append<CUdeviceptr>(0);
    }
    if (score_scales != nullptr) {
      stage1_args.append<CUdeviceptr>(
          ptr_with_byte_offset(*score_scales, ss_off));
    } else {
      stage1_args.append<CUdeviceptr>(0);
    }
    stage1_args.append<int32_t>(num_seqs);
    stage1_args.append<int32_t>(num_q_heads);
    stage1_args.append<int32_t>(num_kv_heads);
    stage1_args.append<int32_t>(head_size);
    stage1_args.append<int32_t>(block_size);
    stage1_args.append<int32_t>(max_blocks_per_seq);
    stage1_args.append<int32_t>(max_num_partitions);
    stage1_args.append<int32_t>(sliding_window);
    stage1_args.append<float>(scale);
    stage1_args.append<float>(softcapping);
    stage1_args.append<int32_t>(partition_size);
    stage1_args.append<int32_t>(num_blocks);

    encoder.add_kernel_node_raw(
        stage1_kernel, dim3(rows, stage1_grid_y, max_num_partitions),
        dim3(stage1_block_x, 1, 1), {}, 0, stage1_args.args());

    // Stage 2: FP32 partition-order reduction into final output.
    // Register scratch buffers with set_output_array (not set_input_array) so
    // CUDA-graph node_map_ advances to Stage 2, enforcing WAR before tile t+1
    // Stage 1 reuses exp_sums / max_logits / tmp_out.
    encoder.set_output_array(exp_sums);
    encoder.set_output_array(max_logits);
    encoder.set_output_array(tmp_out);
    encoder.set_input_array(seq_arr);
    if (is_varlen && !tiled) {
      encoder.set_input_array(*cu_arr);
    }
    encoder.set_output_array(out);

    cu::KernelArgs stage2_args;
    stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(out, out_off));
    stage2_args.append(exp_sums);
    stage2_args.append(max_logits);
    stage2_args.append(tmp_out);
    stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(seq_arr, seq_off));
    if (is_varlen) {
      stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(*cu_arr, cu_off));
    } else {
      stage2_args.append<CUdeviceptr>(0);
    }
    stage2_args.append<int32_t>(num_seqs);
    stage2_args.append<int32_t>(num_q_heads);
    stage2_args.append<int32_t>(head_size);
    stage2_args.append<int32_t>(max_num_partitions);
    stage2_args.append<int32_t>(partition_size);

    encoder.add_kernel_node_raw(
        stage2_kernel, dim3(rows, num_q_heads, 1),
        dim3(kPagedAttnThreads, 1, 1), {}, 0, stage2_args.args());
  }
}

// =============================================================================
// Primitive 1: PagedKVWriteCuda
// =============================================================================
class PagedKVWriteCuda final : public Primitive {
 public:
  PagedKVWriteCuda(
      Stream stream,
      int block_size,
      int num_kv_heads,
      int head_size,
      int x_pack,
      KvDtype kv_dtype,
      bool values_token_major,
      std::uintptr_t verified_slot_mapping_id = 0,
      int64_t verified_num_blocks = 0)
      : Primitive(stream),
        block_size_(block_size),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        x_pack_(x_pack),
        kv_dtype_(kv_dtype),
        values_token_major_(values_token_major),
        verified_slot_mapping_id_(verified_slot_mapping_id),
        verified_num_blocks_(verified_num_blocks) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedKVWriteCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 7 || outputs.size() != 4) {
      throw std::runtime_error(
          "PagedKVWriteCuda: expected 7 inputs and 4 outputs");
    }
    const array& k_pool = inputs[0];
    const array& v_pool = inputs[1];
    const array& new_k = inputs[2];
    const array& new_v = inputs[3];
    const array& slot_mapping = inputs[4];
    const array& k_scale = inputs[5];
    const array& v_scale = inputs[6];

    validate_paged_kv_write_inputs(
        k_pool, v_pool, new_k, new_v, slot_mapping, k_scale, v_scale,
        block_size_, num_kv_heads_, head_size_, x_pack_, kv_dtype_,
        values_token_major_, "PagedKVWriteCuda::eval_gpu");

    outputs[0].copy_shared_buffer(k_pool);
    outputs[1].copy_shared_buffer(v_pool);
    outputs[2].copy_shared_buffer(k_scale);
    outputs[3].copy_shared_buffer(v_scale);

    const int num_tokens = static_cast<int>(new_k.shape(0));
    if (num_tokens == 0) {
      return;
    }

    auto& encoder = cu::get_command_encoder(stream());

    // Per-runtime slot-id bounds check (including compile-cache replay).
    // Skip the redundant D2H scan when the exact same immutable `slot_mapping`
    // array was already verified against `k_pool.shape(0)` at factory time.
    const int64_t num_blocks = static_cast<int64_t>(k_pool.shape(0));
    if (verified_slot_mapping_id_ == 0 ||
        slot_mapping.id() != verified_slot_mapping_id_ ||
        num_blocks != verified_num_blocks_) {
      std::vector<int64_t> host_slots;
      read_metadata_host<int64_t>(slot_mapping, encoder, host_slots);
      const int64_t pool_capacity = num_blocks * static_cast<int64_t>(block_size_);
      int64_t max_slot = -1;
      for (int64_t slot : host_slots) {
        if (slot >= 0 && slot > max_slot) {
          max_slot = slot;
        }
      }
      if (max_slot >= pool_capacity) {
        std::ostringstream msg;
        msg << "[runtime] PagedKVWriteCuda::eval_gpu: slot_mapping max ("
            << max_slot << ") exceeds pool capacity (" << pool_capacity << ")";
        throw std::invalid_argument(msg.str());
      }
    }

    const bool has_scales =
        (kv_dtype_ == KvDtype::Int8 || kv_dtype_ == KvDtype::Nvfp4);
    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool,
        has_scales ? &k_scale : nullptr,
        has_scales ? &v_scale : nullptr);

    // Register read-only inputs and ONLY the aliased output pools/scales
    // (never set_input_array on mutated pools/scales so CommandEncoder tracks
    // WAW/RAW dependencies without inflating bytes_in_graph_).
    encoder.set_input_array(new_k);
    encoder.set_input_array(new_v);
    encoder.set_input_array(slot_mapping);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    encoder.set_output_array(outputs[3]);

    if (kv_dtype_ == KvDtype::Nvfp4) {
      auto kernel = cu::jit_kernel(
          encoder.device(), kPagedOpsCudaSrc, "mlx_paged_kv_write_nvfp4");
      cu::KernelArgs args;
      args.append(new_k);
      args.append(new_v);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(slot_mapping);
      args.append(outputs[2]);
      args.append(outputs[3]);
      args.append<int32_t>(num_tokens);
      args.append<int32_t>(num_kv_heads_);
      args.append<int32_t>(head_size_);
      args.append<int32_t>(block_size_);
      const int64_t total_rows = static_cast<int64_t>(num_tokens) *
          static_cast<int64_t>(num_kv_heads_) * 2LL;
      const int warps_per_cta = (total_rows <= 64) ? 1 : 4;
      const int64_t grid_x = (total_rows + warps_per_cta - 1) / warps_per_cta;
      if (grid_x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("PagedKVWriteCuda: NVFP4 grid size overflow");
      }
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
          dim3(warps_per_cta * 32, 1, 1), {}, 0, args.args());
    } else if (kv_dtype_ == KvDtype::Int8) {
      const bool keys_token_major = !values_token_major_ && k_pool.ndim() == 4;
      const int layout_mode =
          values_token_major_ ? 1 : (keys_token_major ? 2 : 0);
      static constexpr const char* kInt8Entries[3] = {
          "mlx_paged_kv_write_int8<0>",
          "mlx_paged_kv_write_int8<1>",
          "mlx_paged_kv_write_int8<2>",
      };
      auto kernel =
          paged_ops_hot_kernel(encoder.device(), kInt8Entries[layout_mode]);
      cu::KernelArgs args;
      args.append(new_k);
      args.append(new_v);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(slot_mapping);
      args.append(outputs[2]);
      args.append(outputs[3]);
      args.append<int32_t>(num_tokens);
      args.append<int32_t>(num_kv_heads_);
      args.append<int32_t>(head_size_);
      args.append<int32_t>(block_size_);
      const int64_t total_rows = static_cast<int64_t>(num_tokens) *
          static_cast<int64_t>(num_kv_heads_) * 2LL;
      const int warps_per_cta = (total_rows <= 64) ? 1 : 4;
      const int64_t grid_x = (total_rows + warps_per_cta - 1) / warps_per_cta;
      if (grid_x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("PagedKVWriteCuda: INT8 grid size overflow");
      }
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
          dim3(warps_per_cta * 32, 1, 1), {}, 0, args.args());
    } else {
      const char* entry = values_token_major_
          ? "mlx_paged_kv_write_f16<true>"
          : "mlx_paged_kv_write_f16<false>";
      auto kernel = paged_ops_hot_kernel(encoder.device(), entry);
      cu::KernelArgs args;
      args.append(new_k);
      args.append(new_v);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(slot_mapping);
      args.append<int32_t>(num_tokens);
      args.append<int32_t>(num_kv_heads_);
      args.append<int32_t>(head_size_);
      args.append<int32_t>(block_size_);
      encoder.add_kernel_node_raw(
          kernel, dim3(num_tokens, 1, 1), dim3(kPagedAttnThreads, 1, 1), {}, 0,
          args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedKVWriteCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 7) {
      throw std::runtime_error(
          "PagedKVWriteCuda::output_shapes: expected 7 inputs");
    }
    return {
        inputs[0].shape(), inputs[1].shape(), inputs[5].shape(),
        inputs[6].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedKVWriteCuda*>(&other);
    return rhs && block_size_ == rhs->block_size_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        x_pack_ == rhs->x_pack_ && kv_dtype_ == rhs->kv_dtype_ &&
        values_token_major_ == rhs->values_token_major_ &&
        verified_slot_mapping_id_ == rhs->verified_slot_mapping_id_ &&
        verified_num_blocks_ == rhs->verified_num_blocks_;
  }

  DEFINE_NAME(PagedKVWriteCuda);

 private:
  int block_size_;
  int num_kv_heads_;
  int head_size_;
  int x_pack_;
  KvDtype kv_dtype_;
  bool values_token_major_;
  std::uintptr_t verified_slot_mapping_id_;
  int64_t verified_num_blocks_;
};

// =============================================================================
// Primitive 2: PagedAttentionCuda
// =============================================================================
class PagedAttentionCuda final : public Primitive {
 public:
  PagedAttentionCuda(
      Stream stream,
      float scale,
      float softcap,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype,
      uint8_t route_hint,
      uint32_t grouped_stripes)
      : Primitive(stream),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype),
        route_hint_(route_hint),
        grouped_stripes_(grouped_stripes) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    validate_paged_attention_plan(route_hint_, grouped_stripes_);
    if ((inputs.size() != 7 && inputs.size() != 8) || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedAttentionCuda: expected 7 or 8 inputs and 1 output");
    }
    const array& q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& block_table = inputs[3];
    const array& seq_lens = inputs[4];
    const array& k_scale = inputs[5];
    const array& v_scale = inputs[6];
    const array* score_scales = inputs.size() == 8 ? &inputs[7] : nullptr;

    validate_paged_attention_common(
        q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale,
        block_size_, num_q_heads_, num_kv_heads_, head_size_, sliding_window_,
        kv_dtype_, /*is_varlen=*/false, "PagedAttentionCuda::eval_gpu");
    if (score_scales != nullptr) {
      validate_score_scales(
          *score_scales, q.shape(0), num_q_heads_, kv_dtype_,
          "PagedAttentionCuda::eval_gpu");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const uint32_t num_seqs = static_cast<uint32_t>(q.shape(0));
    const uint32_t max_blocks_per_seq =
        static_cast<uint32_t>(block_table.shape(1));
    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));

    std::vector<int32_t> host_seq_lens;
    read_metadata_host<int32_t>(seq_lens, encoder, host_seq_lens);

    const int64_t max_seq_len_bound = static_cast<int64_t>(max_blocks_per_seq) *
        static_cast<int64_t>(block_size_);
    int32_t max_context_len = 0;
    for (uint32_t i = 0; i < num_seqs; ++i) {
      const int32_t s = host_seq_lens[i];
      if (s < 0 || static_cast<int64_t>(s) > max_seq_len_bound) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionCuda::eval_gpu: seq_lens[" << i << "] ("
            << s << ") out of range [0, " << max_seq_len_bound << "]";
        throw std::invalid_argument(msg.str());
      }
      if (s > max_context_len) {
        max_context_len = s;
      }
    }
    validate_block_table_2d(
        block_table, host_seq_lens, num_seqs, max_blocks_per_seq, block_size_,
        num_blocks, encoder, "PagedAttentionCuda::eval_gpu");
    if (max_context_len <= 0) {
      throw std::runtime_error(
          "PagedAttentionCuda: max_context_len from seq_lens must be > 0");
    }

    array& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    dispatch_paged_attention_cuda(
        encoder, stream(), out, q, k_pool, v_pool, block_table, seq_lens,
        /*cu_seqlens_q=*/nullptr, k_scale, v_scale, score_scales,
        static_cast<int>(num_seqs), static_cast<int>(num_seqs), num_q_heads_,
        num_kv_heads_, head_size_, block_size_, max_context_len,
        static_cast<int>(max_blocks_per_seq), scale_, softcap_, sliding_window_,
        kv_dtype_);
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 3) {
      throw std::runtime_error(
          "PagedAttentionCuda::output_shapes: q must be rank 3");
    }
    return {Shape{inputs[0].shape(0), num_q_heads_, head_size_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedAttentionCuda*>(&other);
    return rhs && scale_ == rhs->scale_ && softcap_ == rhs->softcap_ &&
        block_size_ == rhs->block_size_ && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ &&
        kv_dtype_ == rhs->kv_dtype_ && route_hint_ == rhs->route_hint_ &&
        grouped_stripes_ == rhs->grouped_stripes_;
  }

  DEFINE_NAME(PagedAttentionCuda);

 private:
  float scale_;
  float softcap_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
  uint8_t route_hint_;
  uint32_t grouped_stripes_;
};

// =============================================================================
// Primitive 3: PagedAttentionVarlenCuda
// =============================================================================
class PagedAttentionVarlenCuda final : public Primitive {
 public:
  PagedAttentionVarlenCuda(
      Stream stream,
      float scale,
      float softcap,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype)
      : Primitive(stream),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionVarlenCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if ((inputs.size() != 8 && inputs.size() != 9) || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedAttentionVarlenCuda: expected 8 or 9 inputs and 1 output");
    }
    const array& q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& block_table = inputs[3];
    const array& seq_lens = inputs[4];
    const array& cu_seqlens_q = inputs[5];
    const array& k_scale = inputs[6];
    const array& v_scale = inputs[7];
    const array* score_scales = inputs.size() == 9 ? &inputs[8] : nullptr;

    validate_paged_attention_varlen_inputs(
        q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale,
        v_scale, block_size_, num_q_heads_, num_kv_heads_, head_size_,
        sliding_window_, kv_dtype_, "PagedAttentionVarlenCuda::eval_gpu");
    if (score_scales != nullptr) {
      validate_score_scales(
          *score_scales, q.shape(0), num_q_heads_, kv_dtype_,
          "PagedAttentionVarlenCuda::eval_gpu");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const uint32_t num_seqs = static_cast<uint32_t>(seq_lens.shape(0));
    const uint32_t total_queries = static_cast<uint32_t>(q.shape(0));
    const uint32_t max_blocks_per_seq =
        static_cast<uint32_t>(block_table.shape(1));
    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));

    std::vector<int32_t> host_seq_lens;
    std::vector<int32_t> host_cu_seqlens;
    read_metadata_host<int32_t>(seq_lens, encoder, host_seq_lens);
    read_metadata_host<int32_t>(cu_seqlens_q, encoder, host_cu_seqlens);

    const int64_t max_seq_len_bound = static_cast<int64_t>(max_blocks_per_seq) *
        static_cast<int64_t>(block_size_);
    int32_t max_context_len = 0;
    for (uint32_t i = 0; i < num_seqs; ++i) {
      const int32_t s = host_seq_lens[i];
      if (s < 0 || static_cast<int64_t>(s) > max_seq_len_bound) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: seq_lens[" << i
            << "] (" << s << ") out of range [0, " << max_seq_len_bound << "]";
        throw std::invalid_argument(msg.str());
      }
      if (s > max_context_len) {
        max_context_len = s;
      }
    }
    validate_block_table_2d(
        block_table, host_seq_lens, num_seqs, max_blocks_per_seq, block_size_,
        num_blocks, encoder, "PagedAttentionVarlenCuda::eval_gpu");

    if (host_cu_seqlens[0] != 0) {
      std::ostringstream msg;
      msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: cu_seqlens_q[0] ("
          << host_cu_seqlens[0] << ") must be 0";
      throw std::invalid_argument(msg.str());
    }
    if (static_cast<uint32_t>(host_cu_seqlens[num_seqs]) != total_queries) {
      std::ostringstream msg;
      msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: cu_seqlens_q["
          << num_seqs << "] (" << host_cu_seqlens[num_seqs]
          << ") must equal total_queries (" << total_queries << ")";
      throw std::invalid_argument(msg.str());
    }
    for (uint32_t i = 0; i < num_seqs; ++i) {
      if (host_cu_seqlens[i + 1] < host_cu_seqlens[i]) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: cu_seqlens_q not "
            << "monotone non-decreasing at index " << i;
        throw std::invalid_argument(msg.str());
      }
      const int32_t query_span = host_cu_seqlens[i + 1] - host_cu_seqlens[i];
      if (query_span > host_seq_lens[i]) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: query span ("
            << query_span << ") exceeds seq_lens[" << i << "] ("
            << host_seq_lens[i] << ")";
        throw std::invalid_argument(msg.str());
      }
    }
    if (num_seqs == 0 || total_queries == 0 || max_context_len <= 0) {
      throw std::runtime_error(
          "PagedAttentionVarlenCuda: num_seqs, total_queries, and "
          "max_context_len must be > 0");
    }

    array& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    dispatch_paged_attention_cuda(
        encoder, stream(), out, q, k_pool, v_pool, block_table, seq_lens,
        &cu_seqlens_q, k_scale, v_scale, score_scales,
        static_cast<int>(num_seqs), static_cast<int>(total_queries),
        num_q_heads_, num_kv_heads_, head_size_, block_size_, max_context_len,
        static_cast<int>(max_blocks_per_seq), scale_, softcap_, sliding_window_,
        kv_dtype_);
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionVarlenCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 3) {
      throw std::runtime_error(
          "PagedAttentionVarlenCuda::output_shapes: q must be rank 3");
    }
    return {Shape{inputs[0].shape(0), num_q_heads_, head_size_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedAttentionVarlenCuda*>(&other);
    return rhs && scale_ == rhs->scale_ && softcap_ == rhs->softcap_ &&
        block_size_ == rhs->block_size_ && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ && kv_dtype_ == rhs->kv_dtype_;
  }

  DEFINE_NAME(PagedAttentionVarlenCuda);

 private:
  float scale_;
  float softcap_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
};

// =============================================================================
// Primitive 4: PagedQueryCodesCuda
// =============================================================================
class PagedQueryCodesCuda final : public Primitive {
 public:
  PagedQueryCodesCuda(
      Stream stream, int num_q_heads, int head_size, uint32_t from, float scale)
      : Primitive(stream),
        num_q_heads_(num_q_heads),
        head_size_(head_size),
        from_(from),
        scale_(scale) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedQueryCodesCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 2 || outputs.size() != 2) {
      throw std::runtime_error(
          "PagedQueryCodesCuda: expected 2 inputs and 2 outputs");
    }
    const array& q = inputs[0];
    const array& positions = inputs[1];
    validate_paged_query_codes_inputs(
        q, positions, num_q_heads_, head_size_, "PagedQueryCodesCuda::eval_gpu");

    auto& encoder = cu::get_command_encoder(stream());
    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    encoder.set_input_array(q);
    encoder.set_input_array(positions);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);

    const char* entry = (head_size_ == 256)
        ? "mlx_paged_query_codes_cuda<256>"
        : "mlx_paged_query_codes_cuda<128>";
    auto kernel = cu::jit_kernel(encoder.device(), kPagedOpsCudaSrc, entry);

    const uint32_t rows = static_cast<uint32_t>(q.shape(0));
    const uint64_t total_pairs =
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(num_q_heads_);
    const uint32_t grid_x = static_cast<uint32_t>((total_pairs + 63) / 64);

    cu::KernelArgs args;
    args.append(q);
    args.append(positions);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint32_t>(rows);
    args.append<uint32_t>(static_cast<uint32_t>(num_q_heads_));
    args.append<uint32_t>(from_);
    args.append<float>(scale_);

    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(kPagedAttnThreads, 1, 1), {}, 0,
        args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedQueryCodesCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 2 || inputs[0].ndim() != 3) {
      throw std::runtime_error(
          "PagedQueryCodesCuda::output_shapes: expected 2 inputs");
    }
    return {inputs[0].shape(), Shape{inputs[0].shape(0), num_q_heads_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedQueryCodesCuda*>(&other);
    return rhs && num_q_heads_ == rhs->num_q_heads_ &&
        head_size_ == rhs->head_size_ && from_ == rhs->from_ &&
        scale_ == rhs->scale_;
  }

  DEFINE_NAME(PagedQueryCodesCuda);

 private:
  int num_q_heads_;
  int head_size_;
  uint32_t from_;
  float scale_;
};

// =============================================================================
// Primitive 5: PagedPrefillAttentionCuda
// =============================================================================
void validate_paged_prefill_tree_rows(
    const array& tree_rows, int rows, const char* op_name) {
  require_row_contiguous_zero_offset(tree_rows, op_name, "tree_rows");
  if (tree_rows.ndim() != 2 || tree_rows.dtype() != uint32 ||
      tree_rows.shape(0) != rows || tree_rows.shape(1) != 2 || rows > 32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] tree_rows must be uint32 [rows, 2] with rows <= 32";
    throw std::invalid_argument(msg.str());
  }
}

class PagedPrefillAttentionCuda final : public Primitive {
 public:
  PagedPrefillAttentionCuda(
      Stream stream,
      int committed_tokens,
      int rows,
      int splits,
      int max_splits,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      KvDtype kv_dtype,
      bool int8_queries,
      float scale,
      bool has_gate = false,
      int sliding_window = 0,
      bool has_tree = false)
      : Primitive(stream),
        committed_tokens_(committed_tokens),
        rows_(rows),
        splits_(splits),
        max_splits_(max_splits),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        kv_dtype_(kv_dtype),
        int8_queries_(int8_queries),
        scale_(scale),
        has_gate_(has_gate),
        sliding_window_(sliding_window),
        has_tree_(has_tree) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedPrefillAttentionCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_inputs =
        7u + (has_gate_ ? 1u : 0u) + (has_tree_ ? 1u : 0u);
    if (inputs.size() != expected_inputs || outputs.size() != 2) {
      throw std::runtime_error(
          "PagedPrefillAttentionCuda: unexpected input/output count");
    }
    auto& encoder = cu::get_command_encoder(stream());
    array q = inputs[0];
    if (!q.flags().row_contiguous || !is_head_aligned_offset(q)) {
      auto copy = contiguous_copy_gpu(q, stream());
      encoder.add_temporary(copy);
      q = std::move(copy);
    }
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& k_scale = inputs[3];
    const array& v_scale = inputs[4];
    const array& block_table = inputs[5];
    const array& workspace = inputs[6];
    size_t next_idx = 7u;
    const array* gate_in = has_gate_ ? &inputs[next_idx++] : nullptr;
    const array* tree_rows = has_tree_ ? &inputs[next_idx++] : nullptr;

    validate_paged_prefill_inputs(
        q, k_pool, v_pool, k_scale, v_scale, block_table, workspace,
        committed_tokens_, rows_, splits_, max_splits_, block_size_,
        num_q_heads_, num_kv_heads_, head_size_, sliding_window_, kv_dtype_,
        int8_queries_, scale_, "PagedPrefillAttentionCuda::eval_gpu");
    if (tree_rows != nullptr) {
      validate_paged_prefill_tree_rows(
          *tree_rows, rows_, "PagedPrefillAttentionCuda::eval_gpu");
    }

    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));
    const int64_t used =
        (static_cast<int64_t>(committed_tokens_) + rows_ + block_size_ - 1) /
        block_size_;
    validate_block_table_1d(
        block_table, used, num_blocks, encoder,
        "PagedPrefillAttentionCuda::eval_gpu");

    // Prepare optional gate BEFORE registering inputs on encoder so any
    // fallback contiguous copy is emitted as its own prior node.
    std::optional<array> gate_arr;
    CUdeviceptr gate_ptr = 0;
    int64_t gate_row_stride = 0;
    if (gate_in != nullptr) {
      const array& g_in = *gate_in;
      const int64_t gate_cols =
          static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(head_size_);
      if (g_in.dtype() != bfloat16 || g_in.ndim() != 2 ||
          g_in.shape(0) != rows_ || g_in.shape(1) != gate_cols) {
        throw std::invalid_argument(
            "PagedPrefillAttentionCuda::eval_gpu: gate must be bf16 [rows, Hq * D]");
      }
      const bool gate_ok = g_in.strides(1) == 1 &&
          g_in.strides(0) >= 0 && (g_in.strides(0) % 2 == 0) &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(g_in)) % 4 == 0);
      if (gate_ok) {
        gate_arr = g_in;
      } else {
        auto copy = contiguous_copy_gpu(g_in, stream());
        encoder.add_temporary(copy);
        gate_arr = std::move(copy);
      }
      gate_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*gate_arr));
      gate_row_stride = gate_arr->strides(0);
    }

    array& out_attn = outputs[0];
    array& out_ws = outputs[1];
    out_attn.set_data(cu::malloc_async(out_attn.nbytes(), encoder));
    out_ws.copy_shared_buffer(workspace);

    const bool keys_token_major = (k_pool.ndim() == 4);
    const int cache_mode = (kv_dtype_ == KvDtype::Bf16)
        ? 0
        : (keys_token_major ? 2 : 1);
    const int group = num_q_heads_ / num_kv_heads_;
    const int64_t stats_offset = static_cast<int64_t>(rows_) *
        static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(splits_) *
        static_cast<int64_t>(head_size_);

    const bool ptrs_tc_aligned =
        (reinterpret_cast<uintptr_t>(gpu_ptr<void>(q)) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(gpu_ptr<void>(k_pool)) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(gpu_ptr<void>(v_pool)) & 15u) == 0 &&
        (splits_ == 1 ||
         (reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_ws)) & 7u) == 0);

    const bool use_tc_d128 =
        !int8_queries_ &&
        encoder.device().compute_capability_major() >= 8 &&
        head_size_ == 128 &&
        (block_size_ == 16 || block_size_ == 32) &&
        ((group >= 16 && rows_ >= 1) ||
         (group >= 4 && (group % 4) == 0 && rows_ >= 4)) &&
        ptrs_tc_aligned;

    const bool use_tc_d256 =
        !has_tree_ &&
        sliding_window_ == 0 &&
        !int8_queries_ &&
        encoder.device().compute_capability_major() >= 8 &&
        rows_ >= 17 &&
        head_size_ == 256 &&
        (block_size_ == 16 || block_size_ == 32) &&
        ptrs_tc_aligned;

    // Stage 1: TC FlashAttention-2 (D=128 or D=256, sm_80+) or scalar split-K.
    // Writes directly to out_attn when splits == 1 (fusing gate if armed),
    // otherwise writes FP32 partials + natural-log stats into out_ws.
    const bool stage1_gate = has_gate_ && (splits_ == 1);
    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        kv_dtype_ == KvDtype::Int8 ? &k_scale : nullptr,
        kv_dtype_ == KvDtype::Int8 ? &v_scale : nullptr);
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    encoder.set_input_array(block_table);
    if (tree_rows != nullptr) {
      encoder.set_input_array(*tree_rows);
    }
    if (stage1_gate) {
      encoder.set_input_array(*gate_arr);
    }
    // Do NOT call set_input_array(workspace): out_ws aliases workspace.
    encoder.set_output_array(out_ws);
    if (splits_ == 1) {
      encoder.set_output_array(out_attn);
    }

    if (use_tc_d128) {
      static constexpr const char* kTcD128Entries[3][2][2] = {
          {
              {"mlx_paged_prefill_tc_d128_gqa16_cuda<0,false,false>",
               "mlx_paged_prefill_tc_d128_gqa16_cuda<0,false,true>"},
              {"mlx_paged_prefill_tc_d128_gqa16_cuda<0,true,false>",
               "mlx_paged_prefill_tc_d128_gqa16_cuda<0,true,true>"},
          },
          {
              {"mlx_paged_prefill_tc_d128_gqa16_cuda<1,false,false>",
               "mlx_paged_prefill_tc_d128_gqa16_cuda<1,false,true>"},
              {"mlx_paged_prefill_tc_d128_gqa16_cuda<1,true,false>",
               "mlx_paged_prefill_tc_d128_gqa16_cuda<1,true,true>"},
          },
          {
              {"mlx_paged_prefill_tc_d128_gqa16_cuda<2,false,false>",
               "mlx_paged_prefill_tc_d128_gqa16_cuda<2,false,true>"},
              {"mlx_paged_prefill_tc_d128_gqa16_cuda<2,true,false>",
               "mlx_paged_prefill_tc_d128_gqa16_cuda<2,true,true>"},
          },
      };
      const char* tc_entry =
          kTcD128Entries[cache_mode][stage1_gate ? 1 : 0][has_tree_ ? 1 : 0];
      auto tc_kernel = paged_ops_hot_kernel(encoder.device(), tc_entry);
      constexpr float kLog2E = 1.4426950408889634f;
      const int num_fused = rows_ * group;
      const uint32_t grid_x = static_cast<uint32_t>((num_fused + 127) / 128);

      cu::KernelArgs tc_args;
      tc_args.append(q);
      tc_args.append(k_pool);
      tc_args.append(v_pool);
      tc_args.append(k_scale);
      tc_args.append(v_scale);
      tc_args.append(block_table);
      tc_args.append(out_ws);
      tc_args.append(out_attn);
      tc_args.append<CUdeviceptr>(stage1_gate ? gate_ptr : CUdeviceptr{0});
      if (tree_rows != nullptr) {
        tc_args.append(*tree_rows);
      } else {
        tc_args.append<CUdeviceptr>(0);
      }
      tc_args.append<int64_t>(stats_offset);
      tc_args.append<int64_t>(stage1_gate ? gate_row_stride : int64_t{0});
      tc_args.append<int32_t>(committed_tokens_);
      tc_args.append<int32_t>(rows_);
      tc_args.append<int32_t>(splits_);
      tc_args.append<int32_t>(block_size_);
      tc_args.append<int32_t>(num_q_heads_);
      tc_args.append<int32_t>(num_kv_heads_);
      tc_args.append<int32_t>(sliding_window_);
      tc_args.append<int32_t>(num_blocks);
      tc_args.append<float>(scale_ * kLog2E);

      encoder.add_kernel_node_raw(
          tc_kernel, dim3(grid_x, num_kv_heads_, splits_),
          dim3(256, 1, 1), {}, 0, tc_args.args());
    } else if (use_tc_d256) {
      const bool use_gqa4 = (group >= 4) && ((group % 4) == 0);
      static constexpr const char* kTcEntries[3][2] = {
          {"mlx_paged_prefill_tc_d256_cuda<0,false>",
           "mlx_paged_prefill_tc_d256_cuda<0,true>"},
          {"mlx_paged_prefill_tc_d256_cuda<1,false>",
           "mlx_paged_prefill_tc_d256_cuda<1,true>"},
          {"mlx_paged_prefill_tc_d256_cuda<2,false>",
           "mlx_paged_prefill_tc_d256_cuda<2,true>"},
      };
      static constexpr const char* kTcGqa4Entries[3][2] = {
          {"mlx_paged_prefill_tc_d256_gqa4_cuda<0,false>",
           "mlx_paged_prefill_tc_d256_gqa4_cuda<0,true>"},
          {"mlx_paged_prefill_tc_d256_gqa4_cuda<1,false>",
           "mlx_paged_prefill_tc_d256_gqa4_cuda<1,true>"},
          {"mlx_paged_prefill_tc_d256_gqa4_cuda<2,false>",
           "mlx_paged_prefill_tc_d256_gqa4_cuda<2,true>"},
      };
      const char* tc_entry = use_gqa4
          ? kTcGqa4Entries[cache_mode][stage1_gate ? 1 : 0]
          : kTcEntries[cache_mode][stage1_gate ? 1 : 0];
      auto tc_kernel = cu::jit_kernel(
          encoder.device(), kPagedOpsCudaSrc, tc_entry);
      ensure_paged_smem_carveout(tc_kernel, 100);
      constexpr float kLog2E = 1.4426950408889634f;
      const uint32_t grid_x = use_gqa4
          ? static_cast<uint32_t>(((rows_ + 15) / 16) * (group / 4))
          : static_cast<uint32_t>(((rows_ + 63) / 64) * group);

      cu::KernelArgs tc_args;
      tc_args.append(q);
      tc_args.append(k_pool);
      tc_args.append(v_pool);
      tc_args.append(k_scale);
      tc_args.append(v_scale);
      tc_args.append(block_table);
      tc_args.append(out_ws);
      tc_args.append(out_attn);
      tc_args.append<CUdeviceptr>(stage1_gate ? gate_ptr : CUdeviceptr{0});
      tc_args.append<int64_t>(stats_offset);
      tc_args.append<int64_t>(stage1_gate ? gate_row_stride : int64_t{0});
      tc_args.append<int32_t>(committed_tokens_);
      tc_args.append<int32_t>(rows_);
      tc_args.append<int32_t>(splits_);
      tc_args.append<int32_t>(block_size_);
      tc_args.append<int32_t>(num_q_heads_);
      tc_args.append<int32_t>(num_kv_heads_);
      tc_args.append<int32_t>(num_blocks);
      tc_args.append<float>(scale_ * kLog2E);

      encoder.add_kernel_node_raw(
          tc_kernel, dim3(grid_x, num_kv_heads_, splits_),
          dim3(128, 1, 1), {}, 0, tc_args.args());
    } else {
      static constexpr const char* kSplitEntries[3][2] = {
          {"mlx_paged_prefill_split_cuda<0,false>", nullptr},
          {"mlx_paged_prefill_split_cuda<1,false>",
           "mlx_paged_prefill_split_cuda<1,true>"},
          {"mlx_paged_prefill_split_cuda<2,false>",
           "mlx_paged_prefill_split_cuda<2,true>"},
      };
      const char* split_entry = kSplitEntries[cache_mode][int8_queries_ ? 1 : 0];
      const int num_fused = rows_ * group;
      const int num_fused_tiles = (num_fused + 7) / 8;
      const uint32_t elem_bytes = (cache_mode == 0) ? 2u : 1u;
      const uint32_t smem_bytes = static_cast<uint32_t>(block_size_) *
          static_cast<uint32_t>(head_size_) * elem_bytes;

      auto split_kernel =
          cu::jit_kernel(encoder.device(), kPagedOpsCudaSrc, split_entry);
      cu::KernelArgs split_args;
      split_args.append(q);
      split_args.append(k_pool);
      split_args.append(v_pool);
      split_args.append(k_scale);
      split_args.append(v_scale);
      split_args.append(block_table);
      split_args.append(out_ws);
      split_args.append(out_attn);
      split_args.append<CUdeviceptr>(stage1_gate ? gate_ptr : CUdeviceptr{0});
      split_args.append<int64_t>(stats_offset);
      split_args.append<int64_t>(stage1_gate ? gate_row_stride : int64_t{0});
      split_args.append<int32_t>(committed_tokens_);
      split_args.append<int32_t>(rows_);
      split_args.append<int32_t>(splits_);
      split_args.append<int32_t>(block_size_);
      split_args.append<int32_t>(num_q_heads_);
      split_args.append<int32_t>(num_kv_heads_);
      split_args.append<int32_t>(head_size_);
      split_args.append<float>(scale_);
      split_args.append<int32_t>(sliding_window_);
      if (tree_rows != nullptr) {
        split_args.append(*tree_rows);
      } else {
        split_args.append<CUdeviceptr>(0);
      }
      split_args.append<int32_t>(num_blocks);

      encoder.add_kernel_node_raw(
          split_kernel, dim3(num_fused_tiles, num_kv_heads_, splits_),
          dim3(kPagedAttnThreads, 1, 1), {}, smem_bytes, split_args.args());
    }

    if (splits_ > 1) {
      // Stage 2: Reduce splits from out_ws into BF16 out_attn (with optional gate).
      // Use set_output_array (not set_input_array) on out_ws so CommandEncoder
      // advances node_map_[ws_buf] to Stage 2, preventing a CUDA-graph WAR race
      // if a subsequent prefill call reuses out_ws in the same graph.
      if (has_gate_) {
        encoder.set_input_array(*gate_arr);
      }
      encoder.set_output_array(out_ws);
      encoder.set_output_array(out_attn);

      const char* reduce_entry = has_gate_
          ? "mlx_paged_prefill_reduce_cuda<true>"
          : "mlx_paged_prefill_reduce_cuda<false>";
      auto reduce_kernel = paged_ops_hot_kernel(encoder.device(), reduce_entry);
      cu::KernelArgs reduce_args;
      reduce_args.append(out_ws);
      reduce_args.append(out_attn);
      reduce_args.append<CUdeviceptr>(has_gate_ ? gate_ptr : CUdeviceptr{0});
      reduce_args.append<int64_t>(stats_offset);
      reduce_args.append<int64_t>(has_gate_ ? gate_row_stride : int64_t{0});
      reduce_args.append<int32_t>(rows_);
      reduce_args.append<int32_t>(splits_);
      reduce_args.append<int32_t>(num_q_heads_);
      reduce_args.append<int32_t>(head_size_);

      const uint32_t reduce_block_x = (head_size_ == 128)
          ? 128u
          : static_cast<uint32_t>(kPagedAttnThreads);
      encoder.add_kernel_node_raw(
          reduce_kernel, dim3(rows_, num_q_heads_, 1),
          dim3(reduce_block_x, 1, 1), {}, 0, reduce_args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedPrefillAttentionCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const size_t expected_inputs =
        7u + (has_gate_ ? 1u : 0u) + (has_tree_ ? 1u : 0u);
    if (inputs.size() != expected_inputs) {
      throw std::runtime_error(
          "PagedPrefillAttentionCuda::output_shapes: unexpected input count");
    }
    return {Shape{rows_, num_q_heads_, head_size_}, inputs[6].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedPrefillAttentionCuda*>(&other);
    return rhs && committed_tokens_ == rhs->committed_tokens_ &&
        rows_ == rhs->rows_ && splits_ == rhs->splits_ &&
        max_splits_ == rhs->max_splits_ && block_size_ == rhs->block_size_ &&
        num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        kv_dtype_ == rhs->kv_dtype_ && int8_queries_ == rhs->int8_queries_ &&
        scale_ == rhs->scale_ && has_gate_ == rhs->has_gate_ &&
        sliding_window_ == rhs->sliding_window_ &&
        has_tree_ == rhs->has_tree_;
  }

  DEFINE_NAME(PagedPrefillAttentionCuda);

 private:
  int committed_tokens_;
  int rows_;
  int splits_;
  int max_splits_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  KvDtype kv_dtype_;
  bool int8_queries_;
  float scale_;
  bool has_gate_;
  int sliding_window_;
  bool has_tree_;
};

// =============================================================================
// Primitive 5A: PagedPrefillMultiLaneCuda (batched VerifyTree / prefill, D=128)
// =============================================================================
constexpr size_t kPagedMultiLaneMaxLanes = 8;

struct PagedPrefillMultiLaneDesc {
  uint64_t block_table[8];
  uint64_t tree_rows[8];
  int32_t committed[8];
  int32_t rows[8];
  int32_t q_row_offset[8];
  int32_t out_row_offset[8];
  int32_t splits[8];
  int32_t tile_base[8];
  int32_t ws_row_offset[8];
  int32_t num_lanes;
  int32_t total_q_tiles;
  int32_t total_rows;
  int32_t max_splits;
};
static_assert(sizeof(PagedPrefillMultiLaneDesc) == 368);

struct MultiLaneVerifyMetaCuda {
  int committed_tokens{0};
  int rows{0};
  int q_row_offset{0};
  int out_row_offset{0};
  int splits{1};
  bool int8_queries{false};
  bool has_tree{false};

  bool operator==(const MultiLaneVerifyMetaCuda& o) const {
    return committed_tokens == o.committed_tokens && rows == o.rows &&
        q_row_offset == o.q_row_offset && out_row_offset == o.out_row_offset &&
        splits == o.splits && int8_queries == o.int8_queries &&
        has_tree == o.has_tree;
  }
};

int64_t multi_lane_workspace_floats_cuda(
    const std::vector<MultiLaneVerifyMetaCuda>& lanes,
    int num_q_heads,
    int head_size) {
  int64_t total_row_splits = 0;
  for (const auto& ln : lanes) {
    if (ln.splits > 1) {
      total_row_splits +=
          static_cast<int64_t>(ln.rows) * static_cast<int64_t>(ln.splits);
    }
  }
  return total_row_splits * static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(head_size + 2);
}

void validate_paged_prefill_multi_lane_inputs_cuda(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& workspace,
    const array* gate,
    const std::vector<const array*>& block_tables,
    const std::vector<const array*>& tree_rows,
    const std::vector<MultiLaneVerifyMetaCuda>& lanes,
    int total_rows,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    KvDtype kv_dtype,
    float scale,
    const char* op_name) {
  auto reject = [&](const char* what) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << what;
    throw std::invalid_argument(msg.str());
  };
  if (lanes.empty() || lanes.size() > kPagedMultiLaneMaxLanes ||
      block_tables.size() != lanes.size() || tree_rows.size() != lanes.size()) {
    reject("num_lanes must be in 1..=8");
  }
  if (kv_dtype != KvDtype::Bf16 && kv_dtype != KvDtype::Int8) {
    reject("kv_dtype must be bf16 or int8");
  }
  if (head_size != 128 || (block_size != 16 && block_size != 32)) {
    reject("requires head_size == 128 and block_size in {16, 32}");
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    reject("invalid head counts");
  }
  if (sliding_window < 0) {
    reject("sliding_window must be >= 0");
  }
  if (std::abs(scale * std::sqrt(static_cast<float>(head_size)) - 1.0f) >
      1e-6f) {
    reject("scale must be 1/sqrt(head_size)");
  }

  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");
  require_row_contiguous_zero_offset(workspace, op_name, "workspace");

  if (q.dtype() != bfloat16 || q.ndim() != 3 ||
      q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    reject("q must be bf16 [total_q_rows, num_q_heads, 128]");
  }
  const int q_total_rows = q.shape(0);

  const int x = x_pack_for(kv_dtype);
  const auto cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (k_pool.dtype() != cache_dtype || v_pool.dtype() != cache_dtype ||
      k_pool.ndim() != 5 || v_pool.ndim() != 4) {
    reject("requires vLLM rank-5 k_pool and rank-4 v_pool matching kv_dtype");
  }
  const int num_blocks = k_pool.shape(0);
  if (num_blocks <= 0 ||
      k_pool.shape() !=
          Shape{num_blocks, num_kv_heads, head_size / x, block_size, x} ||
      v_pool.shape() !=
          Shape{num_blocks, num_kv_heads, head_size, block_size}) {
    reject("vLLM pool shape mismatch");
  }
  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/true, op_name);

  int expected_q_offset = 0;
  int expected_out_offset = 0;
  for (size_t i = 0; i < lanes.size(); ++i) {
    const auto& ln = lanes[i];
    const int max_lane_rows = ln.has_tree ? 32 : kPagedPrefillMaxRows;
    if (ln.committed_tokens < 0 || ln.rows <= 0 || ln.rows > max_lane_rows ||
        ln.splits <= 0 || ln.splits > kPagedVerifyMaxSplits) {
      reject("lane committed/rows/splits out of range");
    }
    if (ln.int8_queries) {
      reject("INT8 queries are not supported by CUDA multi-lane paged prefill");
    }
    if (ln.q_row_offset != expected_q_offset) {
      reject("lane q_row_offset must be packed contiguously");
    }
    if (static_cast<int64_t>(ln.q_row_offset) + ln.rows > q_total_rows) {
      reject("lane q_row_offset + rows exceeds q.shape(0)");
    }
    expected_q_offset += ln.rows;
    if (ln.out_row_offset != expected_out_offset) {
      reject("lane out_row_offset must be packed contiguously");
    }
    expected_out_offset += ln.rows;

    const array* bt = block_tables[i];
    if (bt == nullptr || bt->dtype() != int32 ||
        !(bt->ndim() == 1 || (bt->ndim() == 2 && bt->shape(0) == 1))) {
      reject("block_table must be int32 [table_entries] or [1, table_entries]");
    }
    const int64_t needed_blocks =
        (static_cast<int64_t>(ln.committed_tokens) + ln.rows + block_size - 1) /
        block_size;
    if (static_cast<int64_t>(bt->size()) < needed_blocks) {
      reject("block_table too small for lane");
    }

    const array* tr = tree_rows[i];
    if (ln.has_tree) {
      if (tr == nullptr || tr->dtype() != uint32 || tr->ndim() != 2 ||
          tr->shape() != Shape{ln.rows, 2}) {
        reject("tree_rows must be uint32 [rows, 2]");
      }
    } else if (tr != nullptr) {
      reject("unexpected tree_rows for non-tree lane");
    }
  }
  if (expected_out_offset != total_rows || total_rows <= 0) {
    reject("total_rows mismatch");
  }

  const int64_t ws_needed =
      multi_lane_workspace_floats_cuda(lanes, num_q_heads, head_size);
  if (workspace.dtype() != float32 ||
      static_cast<int64_t>(workspace.size()) < ws_needed) {
    reject("workspace too small or wrong dtype");
  }
  if (ws_needed > 0) {
    const array::Data* ws_data = workspace.data_shared_ptr().get();
    if (ws_data != nullptr) {
      bool aliases_input =
          ws_data == q.data_shared_ptr().get() ||
          ws_data == k_pool.data_shared_ptr().get() ||
          ws_data == v_pool.data_shared_ptr().get() ||
          ws_data == k_scale.data_shared_ptr().get() ||
          ws_data == v_scale.data_shared_ptr().get() ||
          (gate != nullptr && ws_data == gate->data_shared_ptr().get());
      for (size_t i = 0; !aliases_input && i < lanes.size(); ++i) {
        if (block_tables[i] != nullptr &&
            ws_data == block_tables[i]->data_shared_ptr().get()) {
          aliases_input = true;
        }
        if (tree_rows[i] != nullptr &&
            ws_data == tree_rows[i]->data_shared_ptr().get()) {
          aliases_input = true;
        }
      }
      if (aliases_input) {
        reject(
            "workspace must not alias q, gate, metadata, or KV pool/scale inputs");
      }
    }
  }

  if (gate != nullptr) {
    const int gate_cols = num_q_heads * head_size;
    if (gate->dtype() != bfloat16 ||
        !((gate->ndim() == 2 && gate->shape() == Shape{total_rows, gate_cols}) ||
          (gate->ndim() == 3 &&
           gate->shape() == Shape{total_rows, num_q_heads, head_size}))) {
      reject("gate must be bf16 [total_rows, Hq*128] or [total_rows, Hq, 128]");
    }
  }
}

class PagedPrefillMultiLaneCuda final : public Primitive {
 public:
  PagedPrefillMultiLaneCuda(
      Stream stream,
      std::vector<MultiLaneVerifyMetaCuda> lanes,
      int total_rows,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype,
      float scale,
      bool has_gate)
      : Primitive(stream),
        lanes_(std::move(lanes)),
        total_rows_(total_rows),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype),
        scale_(scale),
        has_gate_(has_gate) {
    tree_count_ = 0;
    for (const auto& ln : lanes_) {
      if (ln.has_tree) {
        ++tree_count_;
      }
    }
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedPrefillMultiLaneCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_inputs =
        6u + (has_gate_ ? 1u : 0u) + lanes_.size() + tree_count_;
    if (inputs.size() != expected_inputs || outputs.size() != 2u) {
      throw std::runtime_error(
          "PagedPrefillMultiLaneCuda: unexpected input/output count");
    }
    auto& encoder = cu::get_command_encoder(stream());
    if (encoder.device().compute_capability_major() < 8) {
      throw std::runtime_error(
          "PagedPrefillMultiLaneCuda requires sm_80+ CUDA GPU");
    }

    array q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& k_scale = inputs[3];
    const array& v_scale = inputs[4];
    const array& workspace = inputs[5];
    size_t next_idx = 6u;
    const array* gate_in = has_gate_ ? &inputs[next_idx++] : nullptr;

    std::vector<const array*> bt_in_ptrs(lanes_.size(), nullptr);
    for (size_t i = 0; i < lanes_.size(); ++i) {
      bt_in_ptrs[i] = &inputs[next_idx++];
    }
    std::vector<const array*> tr_in_ptrs(lanes_.size(), nullptr);
    for (size_t i = 0; i < lanes_.size(); ++i) {
      if (lanes_[i].has_tree) {
        tr_in_ptrs[i] = &inputs[next_idx++];
      }
    }

    validate_paged_prefill_multi_lane_inputs_cuda(
        q, k_pool, v_pool, k_scale, v_scale, workspace, gate_in, bt_in_ptrs,
        tr_in_ptrs, lanes_, total_rows_, block_size_, num_q_heads_,
        num_kv_heads_, head_size_, sliding_window_, kv_dtype_, scale_,
        "PagedPrefillMultiLaneCuda::eval_gpu");

    // Materialize unaligned / non-contiguous Q, metadata, and gate BEFORE
    // registering kernel inputs on `encoder`.
    if (!q.flags().row_contiguous ||
        (reinterpret_cast<uintptr_t>(gpu_ptr<void>(q)) & 15u) != 0) {
      auto copy = contiguous_copy_gpu(q, stream());
      encoder.add_temporary(copy);
      q = std::move(copy);
    }

    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));
    std::vector<array> bt_arrs;
    bt_arrs.reserve(lanes_.size());
    std::vector<std::optional<array>> tr_arrs;
    tr_arrs.reserve(lanes_.size());
    for (size_t i = 0; i < lanes_.size(); ++i) {
      array bt = cu::ensure_row_contiguous_aligned<4>(
          *bt_in_ptrs[i], stream(), encoder);
      const int64_t used =
          (static_cast<int64_t>(lanes_[i].committed_tokens) + lanes_[i].rows +
           block_size_ - 1) /
          block_size_;
      validate_block_table_1d(
          bt, used, num_blocks, encoder, "PagedPrefillMultiLaneCuda::eval_gpu");
      bt_arrs.push_back(std::move(bt));

      if (lanes_[i].has_tree) {
        array tr = cu::ensure_row_contiguous_aligned<4>(
            *tr_in_ptrs[i], stream(), encoder);
        tr_arrs.push_back(std::move(tr));
      } else {
        tr_arrs.push_back(std::nullopt);
      }
    }

    std::optional<array> gate_arr;
    CUdeviceptr gate_ptr = 0;
    int64_t gate_row_stride = 0;
    if (gate_in != nullptr) {
      const array& g_in = *gate_in;
      const int64_t gate_cols =
          static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(head_size_);
      if (g_in.ndim() == 2) {
        const bool gate_ok = g_in.strides(1) == 1 &&
            g_in.strides(0) >= gate_cols && (g_in.strides(0) % 2 == 0) &&
            (reinterpret_cast<uintptr_t>(gpu_ptr<void>(g_in)) % 4 == 0);
        if (gate_ok) {
          gate_arr = g_in;
          gate_row_stride = g_in.strides(0);
        } else {
          auto copy = contiguous_copy_gpu(g_in, stream());
          encoder.add_temporary(copy);
          gate_arr = std::move(copy);
          gate_row_stride = gate_cols;
        }
      } else {
        const bool gate_ok = g_in.flags().row_contiguous &&
            (reinterpret_cast<uintptr_t>(gpu_ptr<void>(g_in)) % 4 == 0);
        if (gate_ok) {
          gate_arr = g_in;
        } else {
          auto copy = contiguous_copy_gpu(g_in, stream());
          encoder.add_temporary(copy);
          gate_arr = std::move(copy);
        }
        gate_row_stride = gate_cols;
      }
      gate_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*gate_arr));
    }

    array& out_attn = outputs[0];
    array& out_ws = outputs[1];
    out_attn.set_data(cu::malloc_async(out_attn.nbytes(), encoder));
    out_ws.copy_shared_buffer(workspace);

    if ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(k_pool)) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(gpu_ptr<void>(v_pool)) & 15u) != 0) {
      throw std::invalid_argument(
          "PagedPrefillMultiLaneCuda: k_pool / v_pool must be 16-byte aligned");
    }

    const int group = num_q_heads_ / num_kv_heads_;
    constexpr int kBrFused = 128;
    PagedPrefillMultiLaneDesc desc{};
    desc.num_lanes = static_cast<int32_t>(lanes_.size());
    desc.total_rows = total_rows_;

    int32_t tile_cursor = 0;
    int32_t ws_row_cursor = 0;
    int32_t max_splits = 1;
    bool any_split1 = false;
    for (size_t i = 0; i < lanes_.size(); ++i) {
      const auto& ln = lanes_[i];
      desc.block_table[i] =
          reinterpret_cast<uint64_t>(gpu_ptr<void>(bt_arrs[i]));
      desc.tree_rows[i] = tr_arrs[i].has_value()
          ? reinterpret_cast<uint64_t>(gpu_ptr<void>(*tr_arrs[i]))
          : 0ULL;
      desc.committed[i] = ln.committed_tokens;
      desc.rows[i] = ln.rows;
      desc.q_row_offset[i] = ln.q_row_offset;
      desc.out_row_offset[i] = ln.out_row_offset;
      desc.splits[i] = ln.splits;
      desc.tile_base[i] = tile_cursor;
      desc.ws_row_offset[i] = ws_row_cursor;
      const int32_t lane_tiles = (ln.rows * group + kBrFused - 1) / kBrFused;
      tile_cursor += lane_tiles;
      if (ln.splits > 1) {
        ws_row_cursor += ln.rows * ln.splits;
        if (ln.splits > max_splits) {
          max_splits = ln.splits;
        }
      } else {
        any_split1 = true;
      }
    }
    desc.total_q_tiles = tile_cursor;
    desc.max_splits = max_splits;

    if (max_splits > 1 &&
        (reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_ws)) & 7u) != 0) {
      throw std::invalid_argument(
          "PagedPrefillMultiLaneCuda: workspace must be 8-byte aligned");
    }

    const int64_t stats_offset = static_cast<int64_t>(ws_row_cursor) *
        static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(head_size_);
    const int cache_mode = (kv_dtype_ == KvDtype::Bf16) ? 0 : 1;
    const bool stage1_gate = has_gate_ && any_split1;

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        kv_dtype_ == KvDtype::Int8 ? &k_scale : nullptr,
        kv_dtype_ == KvDtype::Int8 ? &v_scale : nullptr);

    // Stage 1: register ALL inputs and outputs on CommandEncoder.
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    if (stage1_gate) {
      encoder.set_input_array(*gate_arr);
    }
    for (size_t i = 0; i < lanes_.size(); ++i) {
      encoder.set_input_array(bt_arrs[i]);
      if (tr_arrs[i].has_value()) {
        encoder.set_input_array(*tr_arrs[i]);
      }
    }
    // Do NOT call set_input_array(workspace): out_ws aliases workspace.
    encoder.set_output_array(out_ws);
    if (any_split1) {
      encoder.set_output_array(out_attn);
    }

    static constexpr const char* kMultiLaneEntries[2][2] = {
        {"mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<0,false>",
         "mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<0,true>"},
        {"mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<1,false>",
         "mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda<1,true>"},
    };
    auto tc_kernel = paged_ops_hot_kernel(
        encoder.device(), kMultiLaneEntries[cache_mode][stage1_gate ? 1 : 0]);
    constexpr float kLog2E = 1.4426950408889634f;

    cu::KernelArgs tc_args;
    tc_args.append(q);
    tc_args.append(k_pool);
    tc_args.append(v_pool);
    tc_args.append(k_scale);
    tc_args.append(v_scale);
    tc_args.append(out_ws);
    tc_args.append(out_attn);
    tc_args.append<CUdeviceptr>(stage1_gate ? gate_ptr : CUdeviceptr{0});
    tc_args.append_ptr(&desc);
    tc_args.append<int64_t>(stats_offset);
    tc_args.append<int64_t>(stage1_gate ? gate_row_stride : int64_t{0});
    tc_args.append<int32_t>(block_size_);
    tc_args.append<int32_t>(num_q_heads_);
    tc_args.append<int32_t>(num_kv_heads_);
    tc_args.append<int32_t>(sliding_window_);
    tc_args.append<int32_t>(num_blocks);
    tc_args.append<float>(scale_ * kLog2E);

    encoder.add_kernel_node_raw(
        tc_kernel,
        dim3(static_cast<uint32_t>(desc.total_q_tiles), num_kv_heads_,
             static_cast<uint32_t>(max_splits)),
        dim3(256, 1, 1), {}, 0, tc_args.args());

    // Stage 2: reduce splits > 1 lanes from out_ws into BF16 out_attn.
    if (max_splits > 1) {
      if (has_gate_) {
        encoder.set_input_array(*gate_arr);
      }
      encoder.set_output_array(out_ws);
      encoder.set_output_array(out_attn);

      const char* reduce_entry = has_gate_
          ? "mlx_paged_prefill_reduce_multi_lane_cuda<true>"
          : "mlx_paged_prefill_reduce_multi_lane_cuda<false>";
      auto reduce_kernel = paged_ops_hot_kernel(encoder.device(), reduce_entry);

      cu::KernelArgs reduce_args;
      reduce_args.append(out_ws);
      reduce_args.append(out_attn);
      reduce_args.append<CUdeviceptr>(has_gate_ ? gate_ptr : CUdeviceptr{0});
      reduce_args.append_ptr(&desc);
      reduce_args.append<int64_t>(stats_offset);
      reduce_args.append<int64_t>(has_gate_ ? gate_row_stride : int64_t{0});
      reduce_args.append<int32_t>(num_q_heads_);

      encoder.add_kernel_node_raw(
          reduce_kernel,
          dim3(static_cast<uint32_t>(total_rows_), num_q_heads_, 1),
          dim3(128, 1, 1), {}, 0, reduce_args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedPrefillMultiLaneCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const size_t expected_inputs =
        6u + (has_gate_ ? 1u : 0u) + lanes_.size() + tree_count_;
    if (inputs.size() != expected_inputs) {
      throw std::runtime_error(
          "PagedPrefillMultiLaneCuda::output_shapes: unexpected input count");
    }
    return {Shape{total_rows_, num_q_heads_, head_size_}, inputs[5].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedPrefillMultiLaneCuda*>(&other);
    return rhs && lanes_ == rhs->lanes_ && total_rows_ == rhs->total_rows_ &&
        block_size_ == rhs->block_size_ && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ &&
        kv_dtype_ == rhs->kv_dtype_ && scale_ == rhs->scale_ &&
        has_gate_ == rhs->has_gate_;
  }

  DEFINE_NAME(PagedPrefillMultiLaneCuda);

 private:
  std::vector<MultiLaneVerifyMetaCuda> lanes_;
  int total_rows_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
  float scale_;
  bool has_gate_;
  size_t tree_count_{0};
};

// =============================================================================
// Primitive 5B: PagedQkNormRopeKvWriteCuda (D=256, 5 pool layouts, BF16/FP32 w)
// =============================================================================
void validate_paged_qk_norm_rope_kv_write_inputs(
    const array& q_raw,
    const array& k_raw,
    const array& v_raw,
    const array& wq,
    const array& wk,
    const array& slot_mapping,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int block_size,
    int rope_dims,
    float rope_base,
    uint32_t kv_mode,
    bool precise_f32,
    const char* op_name) {
  if (head_size != 256) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] head_size must be 256");
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] invalid head counts");
  }
  if (kv_mode > 4u) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] kv_mode must be in 0..4");
  }
  if (block_size <= 0 || (kv_mode == 0u && block_size != 32)) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] invalid block_size");
  }
  if (rope_dims < 0 || rope_dims > head_size || (rope_dims & 1) != 0) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] rope_dims must be even in 0..256");
  }
  if (rope_dims > 0 && !(rope_base > 0.0f)) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] rope_base must be positive");
  }
  if (q_raw.ndim() != 4 || k_raw.ndim() != 4 || v_raw.ndim() != 4 ||
      q_raw.dtype() != bfloat16 || k_raw.dtype() != bfloat16 ||
      v_raw.dtype() != bfloat16) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name +
        "] q_raw, k_raw, v_raw must be rank-4 bfloat16 [1, T, H, 256]");
  }
  const int num_tokens = q_raw.shape(1);
  if (num_tokens <= 0 ||
      q_raw.shape() != Shape{1, num_tokens, num_q_heads, head_size} ||
      k_raw.shape() != Shape{1, num_tokens, num_kv_heads, head_size} ||
      v_raw.shape() != Shape{1, num_tokens, num_kv_heads, head_size}) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] q_raw/k_raw/v_raw shape mismatch");
  }
  const Dtype expected_w_dtype = precise_f32 ? float32 : bfloat16;
  if (wq.ndim() != 1 || wk.ndim() != 1 ||
      wq.shape(0) != head_size || wk.shape(0) != head_size ||
      wq.dtype() != expected_w_dtype || wk.dtype() != expected_w_dtype) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] wq/wk shape or dtype mismatch");
  }
  require_row_contiguous_zero_offset(slot_mapping, op_name, "slot_mapping");
  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int64 ||
      slot_mapping.shape(0) != num_tokens) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name +
        "] slot_mapping must be int64 [num_tokens]");
  }
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");
  const int num_blocks = k_pool.ndim() > 0 ? k_pool.shape(0) : 0;
  if (num_blocks <= 0 || v_pool.ndim() < 1 || v_pool.shape(0) != num_blocks) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] pool num_blocks mismatch");
  }
  const bool is_int8 = (kv_mode == 0u || kv_mode == 3u || kv_mode == 4u);
  const Dtype cache_dt = is_int8 ? int8 : bfloat16;
  if (k_pool.dtype() != cache_dt || v_pool.dtype() != cache_dt ||
      k_scale.dtype() != float32 || v_scale.dtype() != float32) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] pool/scale dtype mismatch");
  }
  if (is_int8) {
    const Shape sc_shape{num_blocks, num_kv_heads, block_size};
    if (k_scale.shape() != sc_shape || v_scale.shape() != sc_shape) {
      throw std::invalid_argument(
          std::string("[validator] [") + op_name + "] INT8 scale shape mismatch");
    }
  } else if (k_scale.size() != 1 || v_scale.size() != 1) {
    throw std::invalid_argument(
        std::string("[validator] [") + op_name + "] BF16 scale must be 1-element");
  }
  if (kv_mode == 0u) {
    if (k_pool.shape() != Shape{num_blocks, num_kv_heads, block_size, head_size} ||
        v_pool.shape() != Shape{num_blocks, num_kv_heads, head_size, block_size}) {
      throw std::invalid_argument(
          std::string("[validator] [") + op_name + "] INT8-KTM pool shape mismatch");
    }
  } else if (kv_mode == 1u) {
    if (k_pool.shape() != Shape{num_blocks, num_kv_heads, head_size / 8, block_size, 8} ||
        v_pool.shape() != Shape{num_blocks, num_kv_heads, head_size, block_size}) {
      throw std::invalid_argument(
          std::string("[validator] [") + op_name + "] BF16-vLLM pool shape mismatch");
    }
  } else if (kv_mode == 2u || kv_mode == 4u) {
    const Shape vt{num_blocks, num_kv_heads, block_size, head_size};
    if (k_pool.shape() != vt || v_pool.shape() != vt) {
      throw std::invalid_argument(
          std::string("[validator] [") + op_name + "] VT pool shape mismatch");
    }
  } else {
    // kv_mode == 3u: INT8-vLLM
    if (k_pool.shape() != Shape{num_blocks, num_kv_heads, head_size / 16, block_size, 16} ||
        v_pool.shape() != Shape{num_blocks, num_kv_heads, head_size, block_size}) {
      throw std::invalid_argument(
          std::string("[validator] [") + op_name + "] INT8-vLLM pool shape mismatch");
    }
  }
}

class PagedQkNormRopeKvWriteCuda final : public Primitive {
 public:
  PagedQkNormRopeKvWriteCuda(
      Stream stream,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int block_size,
      int rope_dims,
      int rope_offset,
      float eps,
      float rope_base,
      float rope_scale,
      uint32_t kv_mode,
      bool precise_f32,
      std::uintptr_t verified_slot_mapping_id = 0,
      int64_t verified_num_blocks = 0)
      : Primitive(stream),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        block_size_(block_size),
        rope_dims_(rope_dims),
        rope_offset_(rope_offset),
        eps_(eps),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        kv_mode_(kv_mode),
        precise_f32_(precise_f32),
        verified_slot_mapping_id_(verified_slot_mapping_id),
        verified_num_blocks_(verified_num_blocks) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedQkNormRopeKvWriteCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 10 || outputs.size() != 5) {
      throw std::runtime_error(
          "PagedQkNormRopeKvWriteCuda: expected 10 inputs and 5 outputs");
    }
    const array& q_raw = inputs[0];
    const array& k_raw = inputs[1];
    const array& v_raw = inputs[2];
    const array& wq_raw = inputs[3];
    const array& wk_raw = inputs[4];
    const array& slot_mapping = inputs[5];
    const array& k_pool = inputs[6];
    const array& v_pool = inputs[7];
    const array& k_scale = inputs[8];
    const array& v_scale = inputs[9];

    validate_paged_qk_norm_rope_kv_write_inputs(
        q_raw, k_raw, v_raw, wq_raw, wk_raw, slot_mapping, k_pool, v_pool,
        k_scale, v_scale, num_q_heads_, num_kv_heads_, head_size_, block_size_,
        rope_dims_, rope_base_, kv_mode_, precise_f32_,
        "PagedQkNormRopeKvWriteCuda::eval_gpu");

    auto& encoder = cu::get_command_encoder(stream());
    const int num_tokens = q_raw.shape(1);

    const void* kp_buf = k_pool.buffer().ptr();
    const void* vp_buf = v_pool.buffer().ptr();
    if (kp_buf == vp_buf ||
        kp_buf == q_raw.buffer().ptr() || kp_buf == k_raw.buffer().ptr() ||
        kp_buf == v_raw.buffer().ptr() ||
        vp_buf == q_raw.buffer().ptr() || vp_buf == k_raw.buffer().ptr() ||
        vp_buf == v_raw.buffer().ptr()) {
      throw std::invalid_argument(
          "PagedQkNormRopeKvWriteCuda: pool buffer aliases input");
    }

    const int64_t num_blocks = static_cast<int64_t>(k_pool.shape(0));
    if (verified_slot_mapping_id_ == 0 ||
        slot_mapping.id() != verified_slot_mapping_id_ ||
        num_blocks != verified_num_blocks_) {
      std::vector<int64_t> host_slots;
      read_metadata_host<int64_t>(slot_mapping, encoder, host_slots);
      const int64_t pool_capacity =
          num_blocks * static_cast<int64_t>(block_size_);
      int64_t max_slot = -1;
      for (int64_t slot : host_slots) {
        if (slot >= 0 && slot > max_slot) {
          max_slot = slot;
        }
      }
      if (max_slot >= pool_capacity) {
        std::ostringstream msg;
        msg << "[runtime] PagedQkNormRopeKvWriteCuda::eval_gpu: slot_mapping max ("
            << max_slot << ") exceeds pool capacity (" << pool_capacity << ")";
        throw std::invalid_argument(msg.str());
      }
    }

    const bool is_int8_mode =
        (kv_mode_ == 0u || kv_mode_ == 3u || kv_mode_ == 4u);
    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool,
        is_int8_mode ? &k_scale : nullptr,
        is_int8_mode ? &v_scale : nullptr);

    // Ensure strided Q/K/V have innermost stride 1 and non-negative outer strides
    // BEFORE registering inputs on encoder.
    auto ensure_last_contig = [&](const array& x) -> array {
      if (x.strides(3) == 1 && x.strides(1) >= 0 && x.strides(2) >= 0) {
        return x;
      }
      auto copy = contiguous_copy_gpu(x, stream());
      encoder.add_temporary(copy);
      return copy;
    };
    array q_in = ensure_last_contig(q_raw);
    array k_in = ensure_last_contig(k_raw);
    array v_in = ensure_last_contig(v_raw);
    array wq = cu::ensure_row_contiguous_aligned<4>(wq_raw, stream(), encoder);
    array wk = cu::ensure_row_contiguous_aligned<4>(wk_raw, stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].copy_shared_buffer(k_pool);
    outputs[2].copy_shared_buffer(v_pool);
    outputs[3].copy_shared_buffer(k_scale);
    outputs[4].copy_shared_buffer(v_scale);

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(wq);
    encoder.set_input_array(wk);
    encoder.set_input_array(slot_mapping);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    encoder.set_output_array(outputs[3]);
    encoder.set_output_array(outputs[4]);

    static constexpr const char* kEntries[5][2] = {
        {"mlx_paged_qk_norm_rope_kv_write_d256<0,false>",
         "mlx_paged_qk_norm_rope_kv_write_d256<0,true>"},
        {"mlx_paged_qk_norm_rope_kv_write_d256<1,false>",
         "mlx_paged_qk_norm_rope_kv_write_d256<1,true>"},
        {"mlx_paged_qk_norm_rope_kv_write_d256<2,false>",
         "mlx_paged_qk_norm_rope_kv_write_d256<2,true>"},
        {"mlx_paged_qk_norm_rope_kv_write_d256<3,false>",
         "mlx_paged_qk_norm_rope_kv_write_d256<3,true>"},
        {"mlx_paged_qk_norm_rope_kv_write_d256<4,false>",
         "mlx_paged_qk_norm_rope_kv_write_d256<4,true>"},
    };
    auto kernel = cu::jit_kernel(
        encoder.device(), kPagedOpsCudaSrc,
        kEntries[kv_mode_][precise_f32_ ? 1 : 0]);

    const float log2_base = (rope_dims_ > 0) ? std::log2(rope_base_) : 0.0f;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) *
        static_cast<int64_t>(num_q_heads_ + 2 * num_kv_heads_);
    const int warps_per_cta = (total_warps <= 64) ? 1 : 4;
    const int64_t grid_x = (total_warps + warps_per_cta - 1) / warps_per_cta;
    if (grid_x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error(
          "PagedQkNormRopeKvWriteCuda: grid size overflow");
    }

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    args.append(wq);
    args.append(wk);
    args.append(slot_mapping);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append(outputs[3]);
    args.append(outputs[4]);
    args.append<int32_t>(num_tokens);
    args.append<int32_t>(num_q_heads_);
    args.append<int32_t>(num_kv_heads_);
    args.append<int32_t>(block_size_);
    args.append<int32_t>(rope_dims_);
    args.append<int32_t>(rope_offset_);
    args.append<float>(eps_);
    args.append<float>(log2_base);
    args.append<float>(rope_scale_);
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(v_in.strides(1));
    args.append<int64_t>(v_in.strides(2));

    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
        dim3(warps_per_cta * 32, 1, 1), {}, 0, args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedQkNormRopeKvWriteCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 10) {
      throw std::runtime_error(
          "PagedQkNormRopeKvWriteCuda::output_shapes: expected 10 inputs");
    }
    return {
        Shape{inputs[0].shape(1), num_q_heads_, head_size_},
        inputs[6].shape(),
        inputs[7].shape(),
        inputs[8].shape(),
        inputs[9].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedQkNormRopeKvWriteCuda*>(&other);
    return rhs && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        block_size_ == rhs->block_size_ && rope_dims_ == rhs->rope_dims_ &&
        rope_offset_ == rhs->rope_offset_ && eps_ == rhs->eps_ &&
        rope_base_ == rhs->rope_base_ && rope_scale_ == rhs->rope_scale_ &&
        kv_mode_ == rhs->kv_mode_ && precise_f32_ == rhs->precise_f32_ &&
        verified_slot_mapping_id_ == rhs->verified_slot_mapping_id_ &&
        verified_num_blocks_ == rhs->verified_num_blocks_;
  }

  DEFINE_NAME(PagedQkNormRopeKvWriteCuda);

 private:
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int block_size_;
  int rope_dims_;
  int rope_offset_;
  float eps_;
  float rope_base_;
  float rope_scale_;
  uint32_t kv_mode_;
  bool precise_f32_;
  std::uintptr_t verified_slot_mapping_id_;
  int64_t verified_num_blocks_;
};

// =============================================================================
// Primitive 5C: MuseQkvPrepD128Cuda (D=128, BF16 vLLM or INT8 vLLM)
// =============================================================================
void validate_muse_qkv_prep_inputs_cuda(
    const array& qkv_gate,
    const array* offsets,
    const array& slot_mapping,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int rope_dims,
    float rope_base,
    KvDtype kv_dtype,
    bool in_eval_gpu,
    const char* op_name) {
  constexpr int kHeadDim = 128;
  auto reject = [&](const char* what) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << what;
    throw std::invalid_argument(msg.str());
  };
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads % num_kv_heads != 0) {
    reject("num_q_heads must be a positive multiple of num_kv_heads");
  }
  if (block_size < 1) {
    reject("block_size must be >= 1");
  }
  if (kv_dtype != KvDtype::Bf16 && kv_dtype != KvDtype::Int8) {
    reject("kv_dtype must be Bf16 (1) or Int8 (3)");
  }
  if (rope_dims < 0 || rope_dims > kHeadDim || (rope_dims % 2) != 0) {
    reject("rope_dims must be even in [0, 128]");
  }
  if (rope_dims > 0 && !(rope_base > 0.0f)) {
    reject("rope_base must be positive when rope_dims > 0");
  }
  if (qkv_gate.ndim() != 2 || qkv_gate.dtype() != bfloat16) {
    reject("qkv_gate must be rank-2 bfloat16 [T, total_dim]");
  }
  const int num_tokens = qkv_gate.shape(0);
  if (num_tokens <= 0 || num_tokens > kPagedPrefillMaxRows) {
    reject("num_tokens must be in 1..4096");
  }
  const int min_cols = (num_q_heads + 2 * num_kv_heads) * kHeadDim;
  if (qkv_gate.shape(1) < min_cols) {
    reject("qkv_gate width smaller than (num_q_heads + 2 * num_kv_heads) * 128");
  }
  if (in_eval_gpu && !qkv_gate.flags().row_contiguous) {
    if (qkv_gate.strides(1) != 1 || qkv_gate.strides(0) < min_cols) {
      reject("qkv_gate must have strides(1) == 1 and strides(0) >= min_cols");
    }
  }
  if (rope_dims > 0) {
    if (offsets == nullptr) {
      reject("offsets is required when rope_dims > 0");
    }
    require_row_contiguous(*offsets, op_name, "offsets");
    if (offsets->dtype() != int32 || offsets->ndim() != 1 ||
        offsets->shape(0) != num_tokens) {
      reject("offsets must be int32 [num_tokens]");
    }
  } else if (offsets != nullptr) {
    require_row_contiguous(*offsets, op_name, "offsets");
    if (offsets->dtype() != int32 || offsets->ndim() != 1 ||
        offsets->shape(0) != num_tokens) {
      reject("offsets must be int32 [num_tokens]");
    }
  }

  require_row_contiguous(slot_mapping, op_name, "slot_mapping");
  if (slot_mapping.dtype() != int64 || slot_mapping.ndim() != 1 ||
      slot_mapping.shape(0) != num_tokens) {
    reject("slot_mapping must be int64 [num_tokens]");
  }

  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");

  if (kv_dtype == KvDtype::Int8) {
    if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
        k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      reject("INT8-vLLM requires rank-5 int8 k_pool and rank-4 int8 v_pool");
    }
    const int num_blocks = k_pool.shape(0);
    if (num_blocks <= 0 ||
        k_pool.shape() !=
            Shape{num_blocks, num_kv_heads, kHeadDim / 16, block_size, 16} ||
        v_pool.shape() !=
            Shape{num_blocks, num_kv_heads, kHeadDim, block_size}) {
      reject("INT8-vLLM pool shape mismatch");
    }
    if (k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
        k_scale.shape() != Shape{num_blocks, num_kv_heads, block_size} ||
        v_scale.shape() != Shape{num_blocks, num_kv_heads, block_size}) {
      reject("INT8-vLLM scale shape/dtype mismatch");
    }
  } else {
    if (k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
        k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      reject("BF16-vLLM requires rank-5 bf16 k_pool and rank-4 bf16 v_pool");
    }
    const int num_blocks = k_pool.shape(0);
    if (num_blocks <= 0 ||
        k_pool.shape() !=
            Shape{num_blocks, num_kv_heads, kHeadDim / 8, block_size, 8} ||
        v_pool.shape() !=
            Shape{num_blocks, num_kv_heads, kHeadDim, block_size}) {
      reject("BF16-vLLM pool shape mismatch");
    }
    if (k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
        k_scale.size() != 1 || v_scale.size() != 1) {
      reject("BF16-vLLM scales must be 1-element float32");
    }
  }
}

class MuseQkvPrepD128Cuda final : public Primitive {
 public:
  MuseQkvPrepD128Cuda(
      Stream stream,
      int num_q_heads,
      int num_kv_heads,
      int block_size,
      float q_scale,
      float eps,
      int rope_dims,
      float rope_base,
      float rope_scale,
      bool traditional_rope,
      KvDtype kv_dtype,
      bool has_offsets)
      : Primitive(stream),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        block_size_(block_size),
        q_scale_(q_scale),
        eps_(eps),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        traditional_rope_(traditional_rope),
        kv_dtype_(kv_dtype),
        has_offsets_(has_offsets) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("MuseQkvPrepD128Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_inputs = has_offsets_ ? 7u : 6u;
    if (inputs.size() != expected_inputs || outputs.size() != 5u) {
      throw std::runtime_error("MuseQkvPrepD128Cuda: input/output count mismatch");
    }
    const array& qkv_gate_raw = inputs[0];
    const array& slot_mapping = inputs[1];
    const array& k_pool = inputs[2];
    const array& v_pool = inputs[3];
    const array& k_scale = inputs[4];
    const array& v_scale = inputs[5];
    const array* offsets = has_offsets_ ? &inputs[6] : nullptr;

    // Validate shapes, dtypes, and non-qkv contiguity before inspecting strides
    // so a valid transposed/broadcast BF16 view can be materialized below rather
    // than throwing after lazy construction succeeded.
    validate_muse_qkv_prep_inputs_cuda(
        qkv_gate_raw, offsets, slot_mapping, k_pool, v_pool, k_scale, v_scale,
        num_q_heads_, num_kv_heads_, block_size_, rope_dims_, rope_base_,
        kv_dtype_, /*in_eval_gpu=*/false, "MuseQkvPrepD128Cuda::eval_gpu");

    const void* kp_buf = k_pool.buffer().ptr();
    const void* vp_buf = v_pool.buffer().ptr();
    if (kp_buf == vp_buf || kp_buf == qkv_gate_raw.buffer().ptr() ||
        vp_buf == qkv_gate_raw.buffer().ptr()) {
      throw std::invalid_argument(
          "MuseQkvPrepD128Cuda: pool buffer aliases input");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const int num_tokens = qkv_gate_raw.shape(0);
    const int64_t pool_capacity =
        static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size_);

    validate_slot_mapping_1d(
        slot_mapping, num_tokens, pool_capacity, encoder,
        "MuseQkvPrepD128Cuda::eval_gpu");

    const bool is_int8 = (kv_dtype_ == KvDtype::Int8);
    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool,
        is_int8 ? &k_scale : nullptr,
        is_int8 ? &v_scale : nullptr);

    const int min_cols = (num_q_heads_ + 2 * num_kv_heads_) * 128;
    array qkv_gate = qkv_gate_raw;
    if (!qkv_gate.flags().row_contiguous &&
        (qkv_gate.strides(1) != 1 || qkv_gate.strides(0) < min_cols)) {
      auto copy = contiguous_copy_gpu(qkv_gate_raw, stream());
      encoder.add_temporary(copy);
      qkv_gate = std::move(copy);
    }
    validate_muse_qkv_prep_inputs_cuda(
        qkv_gate, offsets, slot_mapping, k_pool, v_pool, k_scale, v_scale,
        num_q_heads_, num_kv_heads_, block_size_, rope_dims_, rope_base_,
        kv_dtype_, /*in_eval_gpu=*/true, "MuseQkvPrepD128Cuda::eval_gpu");
    const int64_t row_stride = qkv_gate.flags().row_contiguous
        ? static_cast<int64_t>(qkv_gate.shape(1))
        : static_cast<int64_t>(qkv_gate.strides(0));

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].copy_shared_buffer(k_pool);
    outputs[2].copy_shared_buffer(v_pool);
    outputs[3].copy_shared_buffer(k_scale);
    outputs[4].copy_shared_buffer(v_scale);

    encoder.set_input_array(qkv_gate);
    encoder.set_input_array(slot_mapping);
    if (offsets != nullptr) {
      encoder.set_input_array(*offsets);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    encoder.set_output_array(outputs[3]);
    encoder.set_output_array(outputs[4]);

    const char* entry = is_int8
        ? "mlx_muse_qkv_prep_d128_cuda<true>"
        : "mlx_muse_qkv_prep_d128_cuda<false>";
    auto kernel = paged_ops_hot_kernel(encoder.device(), entry);

    const float log2_base = (rope_dims_ > 0) ? std::log2(rope_base_) : 0.0f;
    const int64_t total_warps =
        static_cast<int64_t>(num_tokens) *
        (static_cast<int64_t>(num_q_heads_) +
         2LL * static_cast<int64_t>(num_kv_heads_));
    const int warps_per_cta = (total_warps <= 64) ? 1 : 4;
    const int64_t grid_x = (total_warps + warps_per_cta - 1) / warps_per_cta;
    if (grid_x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("MuseQkvPrepD128Cuda: grid size overflow");
    }

    cu::KernelArgs args;
    args.append(qkv_gate);
    if (offsets != nullptr) {
      args.append(*offsets);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(slot_mapping);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append(outputs[3]);
    args.append(outputs[4]);
    args.append<int32_t>(num_tokens);
    args.append<int64_t>(row_stride);
    args.append<int32_t>(num_q_heads_);
    args.append<int32_t>(num_kv_heads_);
    args.append<int32_t>(block_size_);
    args.append<int64_t>(pool_capacity);
    args.append<float>(q_scale_);
    args.append<float>(eps_);
    args.append<int32_t>(rope_dims_);
    args.append<float>(log2_base);
    args.append<float>(rope_scale_);
    args.append<int32_t>(traditional_rope_ ? 1 : 0);

    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
        dim3(warps_per_cta * 32, 1, 1), {}, 0, args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("MuseQkvPrepD128Cuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const size_t expected_inputs = has_offsets_ ? 7u : 6u;
    if (inputs.size() != expected_inputs) {
      throw std::runtime_error("MuseQkvPrepD128Cuda::output_shapes: input mismatch");
    }
    const int num_tokens = inputs[0].shape(0);
    return {
        Shape{num_tokens, num_q_heads_, 128},
        inputs[2].shape(),
        inputs[3].shape(),
        inputs[4].shape(),
        inputs[5].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const MuseQkvPrepD128Cuda*>(&other);
    return rhs && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && block_size_ == rhs->block_size_ &&
        q_scale_ == rhs->q_scale_ && eps_ == rhs->eps_ &&
        rope_dims_ == rhs->rope_dims_ && rope_base_ == rhs->rope_base_ &&
        rope_scale_ == rhs->rope_scale_ &&
        traditional_rope_ == rhs->traditional_rope_ &&
        kv_dtype_ == rhs->kv_dtype_ && has_offsets_ == rhs->has_offsets_;
  }

  DEFINE_NAME(MuseQkvPrepD128Cuda);

 private:
  int num_q_heads_;
  int num_kv_heads_;
  int block_size_;
  float q_scale_;
  float eps_;
  int rope_dims_;
  float rope_base_;
  float rope_scale_;
  bool traditional_rope_;
  KvDtype kv_dtype_;
  bool has_offsets_;
};

// =============================================================================
// Primitive 6: PagedIndexStoreCuda
// =============================================================================
class PagedIndexStoreCuda final : public Primitive {
 public:
  explicit PagedIndexStoreCuda(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedIndexStoreCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 3 || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedIndexStoreCuda: expected 3 inputs and 1 output");
    }
    const array& plane = inputs[0];
    const array& rows = inputs[1];
    const array& slots = inputs[2];
    const bool is_fp8 = (plane.dtype() == uint8 && rows.dtype() == bfloat16);
    const bool is_16bit =
        ((plane.dtype() == bfloat16 || plane.dtype() == float16) &&
         rows.dtype() == plane.dtype());
    if ((!is_fp8 && !is_16bit) || plane.ndim() < 2 || rows.ndim() != 2 ||
        plane.shape(plane.ndim() - 1) != rows.shape(1) || slots.ndim() != 1 ||
        slots.dtype() != int32 || slots.shape(0) != rows.shape(0) ||
        !plane.flags().row_contiguous || plane.offset() != 0 ||
        !rows.flags().row_contiguous || !slots.flags().row_contiguous ||
        slots.offset() != 0) {
      throw std::invalid_argument(
          "PagedIndexStoreCuda: requires bf16/f16 plane (matching rows) or "
          "uint8 FP8 plane (bf16 rows), contiguous [n, dim] rows, and "
          "contiguous int32 [n] slots");
    }

    const int64_t count = static_cast<int64_t>(rows.shape(0));
    const int64_t dim = static_cast<int64_t>(rows.shape(1));
    if (count > 0 && dim <= 0) {
      throw std::invalid_argument(
          "PagedIndexStoreCuda: non-empty rows with dim == 0");
    }

    outputs[0].copy_shared_buffer(plane);
    if (count == 0 || dim == 0) {
      return;
    }

    auto& encoder = cu::get_command_encoder(stream());
    std::vector<int32_t> host_slots;
    read_metadata_host<int32_t>(slots, encoder, host_slots);
    const int64_t capacity = static_cast<int64_t>(plane.size()) / dim;
    for (size_t i = 0; i < host_slots.size(); ++i) {
      if (host_slots[i] < 0 || static_cast<int64_t>(host_slots[i]) >= capacity) {
        throw std::invalid_argument(
            "PagedIndexStoreCuda: an index slot lies outside the plane");
      }
    }

    // Only flush uncommitted reader nodes in the active CUDA graph if this
    // index plane was already read earlier in the current graph (prevents WAR
    // without shattering per-layer writes into separate CUDA graphs).
    mlx_node::inkling2_cuda::commit_if_pool_ptr_read(encoder, outputs[0]);

    encoder.set_input_array(rows);
    encoder.set_input_array(slots);
    encoder.set_output_array(outputs[0]);

    const char* entry =
        is_fp8 ? "mlx_paged_index_store_fp8_cuda" : "mlx_paged_index_store_cuda";
    auto kernel = cu::jit_kernel(encoder.device(), kPagedOpsCudaSrc, entry);
    const uint64_t total = (is_fp8 && ((dim & 1) == 0))
        ? (static_cast<uint64_t>(count) * static_cast<uint64_t>(dim >> 1))
        : (static_cast<uint64_t>(count) * static_cast<uint64_t>(dim));
    const uint64_t grid_x = (total + kPagedAttnThreads - 1) / kPagedAttnThreads;
    if (grid_x > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("PagedIndexStoreCuda: grid size overflow");
    }

    cu::KernelArgs args;
    args.append(outputs[0]);
    args.append(rows);
    args.append(slots);
    args.append<uint32_t>(static_cast<uint32_t>(dim));
    args.append<uint32_t>(static_cast<uint32_t>(count));

    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
        dim3(kPagedAttnThreads, 1, 1), {}, 0, args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedIndexStoreCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::runtime_error(
          "PagedIndexStoreCuda::output_shapes: empty inputs");
    }
    return {inputs[0].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const PagedIndexStoreCuda*>(&other) != nullptr;
  }

  DEFINE_NAME(PagedIndexStoreCuda);
};

// =============================================================================
// Primitive 7: PagedIndexDequantFp8Cuda (uint8 signed FP8 E4M3 -> BF16)
// =============================================================================
class PagedIndexDequantFp8Cuda final : public Primitive {
 public:
  explicit PagedIndexDequantFp8Cuda(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedIndexDequantFp8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 1 || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedIndexDequantFp8Cuda: expected 1 input and 1 output");
    }
    const array& src = inputs[0];
    if (src.dtype() != uint8 || !src.flags().row_contiguous) {
      throw std::invalid_argument(
          "PagedIndexDequantFp8Cuda: requires contiguous uint8 input");
    }
    auto& encoder = cu::get_command_encoder(stream());
    array& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const uint64_t total_elems = static_cast<uint64_t>(src.size());
    if (total_elems == 0) {
      return;
    }

    encoder.set_input_array(src);
    encoder.set_output_array(out);

    auto kernel = cu::jit_kernel(
        encoder.device(), kPagedOpsCudaSrc,
        "mlx_paged_index_dequant_fp8_kernel");
    const bool vec2 = ((total_elems & 1ull) == 0ull) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(src)) & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(out)) & 3u) == 0u);
    const uint64_t work = vec2 ? (total_elems >> 1) : total_elems;
    const uint64_t grid_x = (work + kPagedAttnThreads - 1) / kPagedAttnThreads;
    if (grid_x > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("PagedIndexDequantFp8Cuda: grid size overflow");
    }

    cu::KernelArgs args;
    args.append(src);
    args.append(out);
    args.append<uint64_t>(total_elems);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
        dim3(kPagedAttnThreads, 1, 1), {}, 0, args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedIndexDequantFp8Cuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::runtime_error(
          "PagedIndexDequantFp8Cuda::output_shapes: empty inputs");
    }
    return {inputs[0].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const PagedIndexDequantFp8Cuda*>(&other) != nullptr;
  }

  DEFINE_NAME(PagedIndexDequantFp8Cuda);
};

} // namespace

// =============================================================================
// Internal C++ entry point for `mlx_paged_index_store` (called from
// `mlx_kv_store_metal.cpp`)
// =============================================================================
namespace mlx_node_internal {

bool paged_index_store_cuda(
    mlx_array* plane, mlx_array* rows, mlx_array* slots, mlx_array** out) {
  if (out) {
    *out = nullptr;
  }
  try {
    using namespace mlx::core;
    if (!plane || !rows || !slots || !out) {
      throw std::invalid_argument("null argument");
    }
    const auto& p = *reinterpret_cast<array*>(plane);
    const auto& r_raw = *reinterpret_cast<array*>(rows);
    const auto& s_raw = *reinterpret_cast<array*>(slots);
    if (!cu::is_available() || default_device() != Device::gpu) {
      throw std::invalid_argument("requires CUDA GPU device");
    }
    auto s_stream = default_stream(Device::gpu);
    const auto r =
        ensure_row_contiguous(r_raw, s_stream, /*require_zero_offset=*/true);
    const auto s =
        ensure_row_contiguous(s_raw, s_stream, /*require_zero_offset=*/true);
    const bool is_fp8 = (p.dtype() == uint8 && r.dtype() == bfloat16);
    const bool is_16bit =
        ((p.dtype() == bfloat16 || p.dtype() == float16) &&
         r.dtype() == p.dtype());
    if ((!is_fp8 && !is_16bit) || r.ndim() != 2 || p.ndim() < 2 ||
        p.shape(p.ndim() - 1) != r.shape(1) || s.ndim() != 1 ||
        s.dtype() != int32 || s.shape(0) != r.shape(0) ||
        !p.flags().row_contiguous || p.offset() != 0) {
      throw std::invalid_argument(
          "a bf16/f16 plane (matching rows) or uint8 FP8 plane (bf16 rows), "
          "[n, dim] rows, and int32 [n] slots");
    }
    if (!detail::in_tracing()) {
      (void)s.is_available();
    }
    auto outputs = array::make_arrays(
        {p.shape()}, {p.dtype()},
        std::make_shared<PagedIndexStoreCuda>(s_stream),
        {p, r, s});
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_paged_index_store (cuda): %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "mlx_paged_index_store (cuda): unknown exception\n");
    return false;
  }
}

} // namespace mlx_node_internal

// =============================================================================
// C ABI exports (7 symbols replacing the non-Metal stubs on CUDA builds)
// =============================================================================
extern "C" {

bool mlx_paged_kv_write_forward(
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* new_k_ptr,
    mlx_array* new_v_ptr,
    mlx_array* slot_mapping_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    int block_size,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    bool values_token_major,
    mlx_array** out_k_pool_ptr,
    mlx_array** out_v_pool_ptr,
    mlx_array** out_k_scale_ptr,
    mlx_array** out_v_scale_ptr) {
  for (mlx_array** out :
       {out_k_pool_ptr, out_v_pool_ptr, out_k_scale_ptr, out_v_scale_ptr}) {
    if (out) {
      *out = nullptr;
    }
  }
  if (!k_pool_ptr || !v_pool_ptr || !new_k_ptr || !new_v_ptr ||
      !slot_mapping_ptr || !k_scale_ptr || !v_scale_ptr || !out_k_pool_ptr ||
      !out_v_pool_ptr || !out_k_scale_ptr || !out_v_scale_ptr) {
    return false;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_kv_write_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& new_k_raw = *reinterpret_cast<array*>(new_k_ptr);
    const auto& new_v_raw = *reinterpret_cast<array*>(new_v_ptr);
    const auto& slot_mapping = *reinterpret_cast<array*>(slot_mapping_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto new_k = ensure_row_contiguous(new_k_raw, s);
    auto new_v = ensure_row_contiguous(new_v_raw, s);

    const int x_pack =
        (values_token_major || k_pool.ndim() == 4) ? head_size : x_pack_for(kv_dtype);

    validate_paged_kv_write_inputs(
        k_pool, v_pool, new_k, new_v, slot_mapping, k_scale, v_scale,
        block_size, num_kv_heads, head_size, x_pack, kv_dtype,
        values_token_major, "paged_kv_write");

    // Factory-side slot-id bounds check (mirrors Metal; skipped during trace).
    // Never call `slot_mapping.data<int64_t>()` on CUDA.
    std::uintptr_t verified_slot_mapping_id = 0;
    int64_t verified_num_blocks = 0;
    if (!detail::in_tracing() && slot_mapping.shape(0) > 0) {
      int64_t max_slot_v = -1;
      if (slot_mapping.is_available()) {
        const auto* cbuf =
            static_cast<const cu::CudaBuffer*>(slot_mapping.buffer().ptr());
        if (cbuf == nullptr || cbuf->data == nullptr) {
          throw std::runtime_error(
              "paged_kv_write: null slot_mapping CudaBuffer");
        }
        const size_t n = slot_mapping.size();
        const char* src =
            static_cast<const char*>(cbuf->data) + slot_mapping.offset();
        if (cbuf->device == -1) {
          const auto* slots = reinterpret_cast<const int64_t*>(src);
          for (size_t i = 0; i < n; ++i) {
            if (slots[i] >= 0 && slots[i] > max_slot_v) {
              max_slot_v = slots[i];
            }
          }
        } else {
          std::vector<int64_t> host_slots(n);
          copy_available_device_to_host(
              cbuf->device, host_slots.data(), src, n * sizeof(int64_t));
          for (int64_t slot : host_slots) {
            if (slot >= 0 && slot > max_slot_v) {
              max_slot_v = slot;
            }
          }
        }
      } else {
        CudaGraphsEvalReadLock graphs_eval_lock;
        array max_slot = mlx::core::max(slot_mapping);
        mlx::core::eval(max_slot);
        max_slot_v = max_slot.item<int64_t>();
      }
      const int64_t pool_capacity =
          static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size);
      if (max_slot_v >= pool_capacity) {
        std::ostringstream msg;
        msg << "[runtime] [paged_kv_write] slot_mapping max (" << max_slot_v
            << ") exceeds pool capacity (" << pool_capacity << ")";
        throw std::invalid_argument(msg.str());
      }
      verified_slot_mapping_id = slot_mapping.id();
      verified_num_blocks = static_cast<int64_t>(k_pool.shape(0));
    }

    auto primitive = std::make_shared<PagedKVWriteCuda>(
        s, block_size, num_kv_heads, head_size, x_pack, kv_dtype,
        values_token_major, verified_slot_mapping_id, verified_num_blocks);
    auto results = array::make_arrays(
        {k_pool.shape(), v_pool.shape(), k_scale.shape(), v_scale.shape()},
        {k_pool.dtype(), v_pool.dtype(), k_scale.dtype(), v_scale.dtype()},
        std::move(primitive),
        {k_pool, v_pool, new_k, new_v, slot_mapping, k_scale, v_scale});

    *out_k_pool_ptr = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_v_pool_ptr = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_k_scale_ptr =
        reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_v_scale_ptr =
        reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_kv_write_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error("paged_kv_write_forward", "unknown exception");
    return false;
  }
}

mlx_array* mlx_paged_attention_forward_with_plan(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    uint8_t route_hint,
    uint32_t grouped_stripes,
    mlx_array* score_scales_ptr) {
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !block_table_ptr ||
      !seq_lens_ptr || !k_scale_ptr || !v_scale_ptr) {
    return nullptr;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_attention_forward requires CUDA");
    }
    validate_paged_attention_plan(route_hint, grouped_stripes);
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& seq_lens = *reinterpret_cast<array*>(seq_lens_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto q = ensure_row_contiguous(q_raw, s, /*require_zero_offset=*/true);

    validate_paged_attention_common(
        q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale, block_size,
        num_q_heads, num_kv_heads, head_size, sliding_window, kv_dtype,
        /*is_varlen=*/false, "paged_attention");
    if (!detail::in_tracing()) {
      (void)block_table.is_available();
      (void)seq_lens.is_available();
    }

    std::vector<array> inputs = {
        q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale};
    if (score_scales_ptr != nullptr) {
      const auto& ss = *reinterpret_cast<array*>(score_scales_ptr);
      validate_score_scales(
          ss, q.shape(0), num_q_heads, kv_dtype, "paged_attention");
      inputs.push_back(ss);
    }

    auto primitive = std::make_shared<PagedAttentionCuda>(
        s, scale, softcap, block_size, num_q_heads, num_kv_heads, head_size,
        sliding_window, kv_dtype, route_hint, grouped_stripes);
    Shape out_shape = {q.shape(0), num_q_heads, head_size};
    auto out_dtype = io_dtype_for_kv_dtype(kv_dtype);
    array out(std::move(out_shape), out_dtype, std::move(primitive),
              std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_attention_forward_with_route", e.what());
    return nullptr;
  } catch (...) {
    mlx_trace_native_error(
        "paged_attention_forward_with_route", "unknown exception");
    return nullptr;
  }
}

mlx_array* mlx_paged_attention_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw) {
  return mlx_paged_attention_forward_with_plan(
      q_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, seq_lens_ptr, k_scale_ptr,
      v_scale_ptr, scale, softcap, sliding_window, block_size, num_q_heads,
      num_kv_heads, head_size, kv_dtype_raw, /*route_hint=*/0,
      /*grouped_stripes=*/0, /*score_scales_ptr=*/nullptr);
}

mlx_array* mlx_paged_attention_varlen_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* cu_seqlens_q_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    mlx_array* score_scales_ptr) {
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !block_table_ptr ||
      !seq_lens_ptr || !cu_seqlens_q_ptr || !k_scale_ptr || !v_scale_ptr) {
    return nullptr;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_attention_varlen_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& seq_lens = *reinterpret_cast<array*>(seq_lens_ptr);
    const auto& cu_seqlens_q = *reinterpret_cast<array*>(cu_seqlens_q_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto q = ensure_row_contiguous(q_raw, s, /*require_zero_offset=*/true);

    validate_paged_attention_varlen_inputs(
        q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale,
        v_scale, block_size, num_q_heads, num_kv_heads, head_size,
        sliding_window, kv_dtype, "paged_attention_varlen");
    if (!detail::in_tracing()) {
      (void)block_table.is_available();
      (void)seq_lens.is_available();
      (void)cu_seqlens_q.is_available();
    }

    std::vector<array> inputs = {q,        k_pool,       v_pool,  block_table,
                                 seq_lens, cu_seqlens_q, k_scale, v_scale};
    if (score_scales_ptr != nullptr) {
      const auto& ss = *reinterpret_cast<array*>(score_scales_ptr);
      validate_score_scales(
          ss, q.shape(0), num_q_heads, kv_dtype, "paged_attention_varlen");
      inputs.push_back(ss);
    }

    auto primitive = std::make_shared<PagedAttentionVarlenCuda>(
        s, scale, softcap, block_size, num_q_heads, num_kv_heads, head_size,
        sliding_window, kv_dtype);
    Shape out_shape = {q.shape(0), num_q_heads, head_size};
    auto out_dtype = io_dtype_for_kv_dtype(kv_dtype);
    array out(std::move(out_shape), out_dtype, std::move(primitive),
              std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_attention_varlen_forward", e.what());
    return nullptr;
  } catch (...) {
    mlx_trace_native_error(
        "paged_attention_varlen_forward", "unknown exception");
    return nullptr;
  }
}

bool mlx_paged_query_codes_forward(
    mlx_array* q_ptr,
    mlx_array* positions_ptr,
    uint32_t from,
    float scale,
    mlx_array** out_codes,
    mlx_array** out_score_scales) {
  if (out_codes) {
    *out_codes = nullptr;
  }
  if (out_score_scales) {
    *out_score_scales = nullptr;
  }
  if (!q_ptr || !positions_ptr || !out_codes || !out_score_scales) {
    return false;
  }

  try {
    using namespace mlx::core;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_query_codes_forward requires CUDA");
    }
    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& pos_raw = *reinterpret_cast<array*>(positions_ptr);
    if (q_raw.ndim() != 3 || q_raw.dtype() != bfloat16 ||
        (q_raw.shape(2) != 128 && q_raw.shape(2) != 256) ||
        q_raw.shape(0) <= 0 || q_raw.shape(1) <= 0) {
      throw std::invalid_argument(
          "[validator] [paged_query_codes] q must be bf16 [rows, query heads, 128 or 256]");
    }
    if (pos_raw.ndim() != 1 || pos_raw.dtype() != int32 ||
        pos_raw.shape(0) != q_raw.shape(0)) {
      throw std::invalid_argument(
          "[validator] [paged_query_codes] positions must be int32 [rows]");
    }
    auto s = to_stream(StreamOrDevice{});
    auto q = ensure_row_contiguous(q_raw, s, /*require_zero_offset=*/true);
    auto positions =
        ensure_row_contiguous(pos_raw, s, /*require_zero_offset=*/true);

    const int num_q_heads = q.shape(1);
    const int head_size = q.shape(2);
    auto primitive = std::make_shared<PagedQueryCodesCuda>(
        s, num_q_heads, head_size, from, scale);
    auto results = array::make_arrays(
        {q.shape(), Shape{q.shape(0), num_q_heads}}, {bfloat16, float32},
        std::move(primitive), {q, positions});
    *out_codes = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_score_scales =
        reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_query_codes_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error("paged_query_codes_forward", "unknown exception");
    return false;
  }
}

static bool paged_prefill_attention_forward_cuda_impl(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    mlx_array* tree_rows_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace,
    const char* op_name) {
  if (out_attention) {
    *out_attention = nullptr;
  }
  if (out_workspace) {
    *out_workspace = nullptr;
  }
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !k_scale_ptr || !v_scale_ptr ||
      !block_table_ptr || !workspace_ptr || !out_attention || !out_workspace) {
    return false;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error(std::string(op_name) + " requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& workspace = *reinterpret_cast<array*>(workspace_ptr);

    if (q_raw.ndim() != 3 || q_raw.shape(1) != num_q_heads ||
        q_raw.shape(2) != head_size) {
      throw std::invalid_argument(
          std::string("[validator] [") + op_name +
          "] q must be [rows, num_q_heads, head_size]");
    }
    const int rows = q_raw.shape(0);

    auto s = to_stream(StreamOrDevice{});
    // Every `q` read inside `PagedPrefillAttentionCuda::eval_gpu` uses
    // `gpu_ptr<void>(q)` / `KernelArgs::append(q)` (honoring `q.offset()`),
    // and `eval_gpu` materializes non-contiguous or non-head-aligned views on
    // demand. Passing evaluated head-aligned row-contiguous views and lazy
    // slices (e.g. `q_lane = q_all[row_start:row_end]`) directly skips MLX
    // `Contiguous::eval_gpu` copy kernels on every sliced lane, while forcing
    // a fresh zero-offset copy for evaluated views with unaligned offsets.
    array q_bf16 = q_raw.dtype() == bfloat16
        ? ((!q_raw.is_tracer() && q_raw.status() != array::Status::unscheduled)
               ? ((!q_raw.flags().row_contiguous ||
                   !is_head_aligned_offset(q_raw))
                      ? copy(q_raw, s)
                      : q_raw)
               : (!q_raw.flags().row_contiguous ? contiguous(q_raw, false, s)
                                                : q_raw))
        : astype(q_raw, bfloat16, s);

    validate_paged_prefill_inputs(
        q_bf16, k_pool, v_pool, k_scale, v_scale, block_table, workspace,
        committed_tokens, rows, splits, max_splits, block_size, num_q_heads,
        num_kv_heads, head_size, sliding_window, kv_dtype, int8_queries, scale,
        op_name);
    if (!detail::in_tracing()) {
      (void)block_table.is_available();
    }

    std::optional<array> tree_rows_arr;
    if (tree_rows_ptr != nullptr) {
      const auto& tr_raw = *reinterpret_cast<array*>(tree_rows_ptr);
      array tr = ensure_row_contiguous(tr_raw, s, /*require_zero_offset=*/true);
      validate_paged_prefill_tree_rows(tr, rows, op_name);
      tree_rows_arr = std::move(tr);
    }

    auto& scope = g_pending_cuda_gate_scope;
    bool has_gate = false;
    std::vector<array> inputs = {
        q_bf16, k_pool, v_pool, k_scale, v_scale, block_table, workspace};
    if (scope.active &&
        scope.gate_2d.has_value() &&
        num_q_heads == scope.expected_num_q_heads &&
        num_kv_heads == scope.expected_num_kv_heads &&
        head_size == scope.expected_head_size &&
        committed_tokens == scope.base_committed + scope.consumed_rows &&
        rows > 0 && scope.consumed_rows + rows <= scope.total_rows) {
      const int row_offset = committed_tokens - scope.base_committed;
      const int gate_cols = num_q_heads * head_size;
      if (row_offset == 0 && rows == scope.total_rows) {
        inputs.push_back(*scope.gate_2d);
      } else {
        inputs.push_back(slice(
            *scope.gate_2d,
            {row_offset, 0},
            {row_offset + rows, gate_cols},
            s));
      }
      has_gate = true;
    }
    const bool has_tree = tree_rows_arr.has_value();
    if (has_tree) {
      inputs.push_back(std::move(*tree_rows_arr));
    }

    auto primitive = std::make_shared<PagedPrefillAttentionCuda>(
        s, committed_tokens, rows, splits, max_splits, block_size, num_q_heads,
        num_kv_heads, head_size, kv_dtype, int8_queries, scale, has_gate,
        sliding_window, has_tree);
    auto results = array::make_arrays(
        {Shape{rows, num_q_heads, head_size}, workspace.shape()},
        {bfloat16, float32}, std::move(primitive), std::move(inputs));

    if (has_gate) {
      scope.consumed_rows += rows;
      scope.gate_fused_rows += rows;
      if (scope.consumed_rows == scope.total_rows) {
        scope.active = false;
      }
    }

    *out_attention =
        reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_workspace =
        reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error(op_name, e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error(op_name, "unknown exception");
    return false;
  }
}

bool mlx_paged_prefill_attention_forward_with_window(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace) {
  return paged_prefill_attention_forward_cuda_impl(
      q_ptr, k_pool_ptr, v_pool_ptr, k_scale_ptr, v_scale_ptr, block_table_ptr,
      workspace_ptr, /*tree_rows_ptr=*/nullptr, committed_tokens, splits,
      max_splits, block_size, num_q_heads, num_kv_heads, head_size,
      sliding_window, kv_dtype_raw, int8_queries, scale, out_attention,
      out_workspace, "paged_prefill_attention_forward");
}

bool mlx_paged_prefill_attention_forward_tree(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    mlx_array* tree_rows_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace) {
  return paged_prefill_attention_forward_cuda_impl(
      q_ptr, k_pool_ptr, v_pool_ptr, k_scale_ptr, v_scale_ptr, block_table_ptr,
      workspace_ptr, tree_rows_ptr, committed_tokens, splits, max_splits,
      block_size, num_q_heads, num_kv_heads, head_size, sliding_window,
      kv_dtype_raw, int8_queries, scale, out_attention, out_workspace,
      "paged_prefill_attention_forward_tree");
}

bool mlx_muse_qkv_prep_d128(
    mlx_array* qkv_gate_ptr,
    mlx_array* offsets_ptr,
    mlx_array* slot_mapping_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    float q_scale,
    float eps,
    int rope_dims,
    float rope_base,
    float rope_scale,
    bool traditional_rope,
    uint8_t kv_dtype_raw,
    mlx_array** out_q_staged,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale) {
  for (mlx_array** out :
       {out_q_staged, out_k_pool, out_v_pool, out_k_scale, out_v_scale}) {
    if (out) {
      *out = nullptr;
    }
  }
  if (!qkv_gate_ptr || !slot_mapping_ptr || !k_pool_ptr || !v_pool_ptr ||
      !k_scale_ptr || !v_scale_ptr || !out_q_staged || !out_k_pool ||
      !out_v_pool || !out_k_scale || !out_v_scale) {
    return false;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available() || default_device() != Device::gpu) {
      return false;
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    auto s = to_stream(StreamOrDevice{});
    const auto& qkv_in = *reinterpret_cast<array*>(qkv_gate_ptr);
    array qkv_gate = (qkv_in.ndim() == 3 && qkv_in.shape(0) == 1)
        ? squeeze(qkv_in, 0, s)
        : qkv_in;
    const auto& sm_in = *reinterpret_cast<array*>(slot_mapping_ptr);
    array slot_mapping =
        ensure_row_contiguous(sm_in, s, /*require_zero_offset=*/false);
    std::optional<array> offsets_in;
    if (offsets_ptr != nullptr) {
      const auto& off = *reinterpret_cast<array*>(offsets_ptr);
      offsets_in =
          ensure_row_contiguous(off, s, /*require_zero_offset=*/false);
    }
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    validate_muse_qkv_prep_inputs_cuda(
        qkv_gate, offsets_in ? &*offsets_in : nullptr, slot_mapping, k_pool,
        v_pool, k_scale, v_scale, num_q_heads, num_kv_heads, block_size,
        rope_dims, rope_base, kv_dtype, /*in_eval_gpu=*/false,
        "mlx_muse_qkv_prep_d128");
    if (!detail::in_tracing()) {
      (void)slot_mapping.is_available();
    }

    const int num_tokens = qkv_gate.shape(0);
    auto prim = std::make_shared<MuseQkvPrepD128Cuda>(
        s, num_q_heads, num_kv_heads, block_size, q_scale, eps, rope_dims,
        rope_base, rope_scale, traditional_rope, kv_dtype,
        offsets_in.has_value());
    std::vector<array> prim_inputs{
        qkv_gate, slot_mapping, k_pool, v_pool, k_scale, v_scale};
    if (offsets_in.has_value()) {
      prim_inputs.push_back(*offsets_in);
    }
    auto results = array::make_arrays(
        {Shape{num_tokens, num_q_heads, 128},
         k_pool.shape(),
         v_pool.shape(),
         k_scale.shape(),
         v_scale.shape()},
        {bfloat16, k_pool.dtype(), v_pool.dtype(), k_scale.dtype(),
         v_scale.dtype()},
        std::move(prim),
        std::move(prim_inputs));

    *out_q_staged =
        reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_k_pool =
        reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_v_pool =
        reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_k_scale =
        reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    *out_v_scale =
        reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("muse_qkv_prep_d128", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error("muse_qkv_prep_d128", "unknown exception");
    return false;
  }
}

bool mlx_paged_prefill_attention_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace) {
  return mlx_paged_prefill_attention_forward_with_window(
      q_ptr, k_pool_ptr, v_pool_ptr, k_scale_ptr, v_scale_ptr, block_table_ptr,
      workspace_ptr, committed_tokens, splits, max_splits, block_size,
      num_q_heads, num_kv_heads, head_size, /*sliding_window=*/0, kv_dtype_raw,
      int8_queries, scale, out_attention, out_workspace);
}

bool mlx_paged_prefill_mpp_builds() {
  return mlx::core::cu::is_available();
}

bool mlx_paged_prefill_swa_supported() {
  return mlx::core::cu::is_available();
}

bool mlx_muse_verify_batch_supported() {
  try {
    return mlx::core::cu::is_available() &&
        mlx::core::cu::device(mlx::core::Device::gpu)
            .compute_capability_major() >= 8;
  } catch (...) {
    return false;
  }
}

bool mlx_paged_prefill_attention_multi_lane(
    mlx_array* q_staged_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* workspace_ptr,
    mlx_array* gate_ptr,
    int num_lanes,
    mlx_array* const* block_tables_ptr,
    mlx_array* const* tree_rows_ptr,
    const int* committed_tokens,
    const int* rows,
    const int* q_row_offsets,
    const int* splits,
    const uint8_t* int8_queries,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype_raw,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace) {
  if (out_attention) {
    *out_attention = nullptr;
  }
  if (out_workspace) {
    *out_workspace = nullptr;
  }
  if (!q_staged_ptr || !k_pool_ptr || !v_pool_ptr || !k_scale_ptr ||
      !v_scale_ptr || !workspace_ptr || !block_tables_ptr ||
      !committed_tokens || !rows || !q_row_offsets || !splits ||
      !int8_queries || !out_attention || !out_workspace || num_lanes <= 0 ||
      static_cast<size_t>(num_lanes) > kPagedMultiLaneMaxLanes) {
    return false;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available() || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    auto s = to_stream(StreamOrDevice{});
    const auto& q_raw = *reinterpret_cast<array*>(q_staged_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);
    const auto& workspace = *reinterpret_cast<array*>(workspace_ptr);

    array q = q_raw;
    if (q.ndim() == 4 && num_kv_heads > 0 && num_q_heads % num_kv_heads == 0 &&
        q.shape(0) == num_kv_heads &&
        q.shape(2) == (num_q_heads / num_kv_heads) && q.shape(3) == head_size) {
      q = reshape(
          transpose(q, {1, 0, 2, 3}, s), {q.shape(1), num_q_heads, head_size},
          s);
    }

    std::vector<MultiLaneVerifyMetaCuda> lanes;
    lanes.reserve(static_cast<size_t>(num_lanes));
    std::vector<array> bt_arrays;
    bt_arrays.reserve(static_cast<size_t>(num_lanes));
    std::vector<std::optional<array>> tr_arrays;
    tr_arrays.reserve(static_cast<size_t>(num_lanes));

    int total_rows = 0;
    for (int i = 0; i < num_lanes; ++i) {
      if (!block_tables_ptr[i]) {
        throw std::invalid_argument(
            "mlx_paged_prefill_attention_multi_lane: null block_table");
      }
      const auto& bt_raw = *reinterpret_cast<array*>(block_tables_ptr[i]);
      array bt = ensure_row_contiguous(bt_raw, s, /*require_zero_offset=*/false);
      if (!detail::in_tracing()) {
        (void)bt.is_available();
      }
      bt_arrays.push_back(std::move(bt));

      const bool has_tree =
          (tree_rows_ptr != nullptr && tree_rows_ptr[i] != nullptr);
      if (has_tree) {
        const auto& tr_raw = *reinterpret_cast<array*>(tree_rows_ptr[i]);
        tr_arrays.push_back(
            ensure_row_contiguous(tr_raw, s, /*require_zero_offset=*/false));
      } else {
        tr_arrays.push_back(std::nullopt);
      }

      lanes.push_back(MultiLaneVerifyMetaCuda{
          committed_tokens[i],
          rows[i],
          q_row_offsets[i],
          total_rows,
          splits[i],
          int8_queries[i] != 0,
          has_tree});
      total_rows += rows[i];
    }

    std::optional<array> gate_in;
    if (gate_ptr != nullptr) {
      const auto& gate_raw = *reinterpret_cast<array*>(gate_ptr);
      if (gate_raw.ndim() == 3 && gate_raw.shape(0) == 1 &&
          gate_raw.shape(1) == total_rows &&
          gate_raw.shape(2) == num_q_heads * head_size) {
        gate_in = squeeze(gate_raw, 0, s);
      } else {
        gate_in = gate_raw;
      }
    }

    std::vector<const array*> bt_ptrs;
    std::vector<const array*> tr_ptrs;
    bt_ptrs.reserve(lanes.size());
    tr_ptrs.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
      bt_ptrs.push_back(&bt_arrays[i]);
      tr_ptrs.push_back(tr_arrays[i] ? &*tr_arrays[i] : nullptr);
    }

    validate_paged_prefill_multi_lane_inputs_cuda(
        q, k_pool, v_pool, k_scale, v_scale, workspace,
        gate_in ? &*gate_in : nullptr, bt_ptrs, tr_ptrs, lanes, total_rows,
        block_size, num_q_heads, num_kv_heads, head_size, sliding_window,
        kv_dtype, scale, "mlx_paged_prefill_attention_multi_lane");

    auto prim = std::make_shared<PagedPrefillMultiLaneCuda>(
        s, std::move(lanes), total_rows, block_size, num_q_heads, num_kv_heads,
        head_size, sliding_window, kv_dtype, scale, gate_in.has_value());

    std::vector<array> prim_inputs;
    prim_inputs.reserve(6u + (gate_in ? 1u : 0u) + bt_arrays.size() * 2u);
    prim_inputs.push_back(std::move(q));
    prim_inputs.push_back(k_pool);
    prim_inputs.push_back(v_pool);
    prim_inputs.push_back(k_scale);
    prim_inputs.push_back(v_scale);
    prim_inputs.push_back(workspace);
    if (gate_in.has_value()) {
      prim_inputs.push_back(std::move(*gate_in));
    }
    for (auto& bt : bt_arrays) {
      prim_inputs.push_back(std::move(bt));
    }
    for (auto& tr : tr_arrays) {
      if (tr.has_value()) {
        prim_inputs.push_back(std::move(*tr));
      }
    }

    auto results = array::make_arrays(
        {Shape{total_rows, num_q_heads, head_size}, workspace.shape()},
        {bfloat16, float32}, std::move(prim), std::move(prim_inputs));
    *out_attention =
        reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_workspace =
        reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_prefill_attention_multi_lane", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error(
        "paged_prefill_attention_multi_lane", "unknown exception");
    return false;
  }
}

bool mlx_paged_prefill_gate_scope_arm_cuda(
    mlx_array* gate_ptr,
    int base_committed,
    int total_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_size) {
  g_pending_cuda_gate_scope = PendingCudaGateScope{};
  if (gate_ptr == nullptr || base_committed < 0 || total_rows <= 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 ||
      num_q_heads % num_kv_heads != 0 || head_size <= 0) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (!cu::is_available()) {
      return false;
    }
    const auto& g = *reinterpret_cast<array*>(gate_ptr);
    if (g.dtype() != bfloat16) {
      return false;
    }
    auto s = to_stream(StreamOrDevice{});
    const int gate_cols = num_q_heads * head_size;
    PendingCudaGateScope scope;
    scope.base_committed = base_committed;
    scope.total_rows = total_rows;
    scope.expected_num_q_heads = num_q_heads;
    scope.expected_num_kv_heads = num_kv_heads;
    scope.expected_head_size = head_size;
    if (g.ndim() == 3 && g.shape(0) == 1 && g.shape(1) == total_rows &&
        g.shape(2) == gate_cols) {
      scope.gate_2d = squeeze(g, 0, s);
    } else if (g.ndim() == 2 && g.shape(0) == total_rows &&
               g.shape(1) == gate_cols) {
      scope.gate_2d = g;
    } else if (g.ndim() == 3 && g.shape(0) == total_rows &&
               g.shape(1) == num_q_heads && g.shape(2) == head_size &&
               !g.is_tracer() && g.status() != array::Status::unscheduled &&
               g.flags().row_contiguous) {
      scope.gate_2d = reshape(g, {total_rows, gate_cols}, s);
    } else {
      return false;
    }
    scope.active = true;
    g_pending_cuda_gate_scope = std::move(scope);
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_prefill_gate_scope_arm_cuda", e.what());
    g_pending_cuda_gate_scope = PendingCudaGateScope{};
    return false;
  } catch (...) {
    mlx_trace_native_error(
        "paged_prefill_gate_scope_arm_cuda", "unknown exception");
    g_pending_cuda_gate_scope = PendingCudaGateScope{};
    return false;
  }
}

int32_t mlx_paged_prefill_gate_scope_disarm_cuda() {
  const int32_t fused =
      static_cast<int32_t>(g_pending_cuda_gate_scope.gate_fused_rows);
  g_pending_cuda_gate_scope = PendingCudaGateScope{};
  return fused;
}

bool mlx_paged_qk_norm_rope_kv_write_cuda(
    mlx_array* q_raw_ptr,
    mlx_array* k_raw_ptr,
    mlx_array* v_raw_ptr,
    mlx_array* wq_ptr,
    mlx_array* wk_ptr,
    mlx_array* slot_mapping_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int block_size,
    int rope_dims,
    int rope_offset,
    float eps,
    float rope_base,
    float rope_scale,
    uint32_t kv_mode,
    bool precise_f32,
    mlx_array** out_q,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale) {
  for (mlx_array** out :
       {out_q, out_k_pool, out_v_pool, out_k_scale, out_v_scale}) {
    if (out) {
      *out = nullptr;
    }
  }
  if (!q_raw_ptr || !k_raw_ptr || !v_raw_ptr || !wq_ptr || !wk_ptr ||
      !slot_mapping_ptr || !k_pool_ptr || !v_pool_ptr || !k_scale_ptr ||
      !v_scale_ptr || !out_q || !out_k_pool || !out_v_pool || !out_k_scale ||
      !out_v_scale) {
    return false;
  }

  try {
    using namespace mlx::core;
    if (!cu::is_available() || default_device() != Device::gpu) {
      return false;
    }
    const auto& q_raw = *reinterpret_cast<array*>(q_raw_ptr);
    const auto& k_raw = *reinterpret_cast<array*>(k_raw_ptr);
    const auto& v_raw = *reinterpret_cast<array*>(v_raw_ptr);
    const auto& wq_in = *reinterpret_cast<array*>(wq_ptr);
    const auto& wk_in = *reinterpret_cast<array*>(wk_ptr);
    const auto& slot_mapping_in = *reinterpret_cast<array*>(slot_mapping_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto wq = ensure_row_contiguous(wq_in, s);
    auto wk = ensure_row_contiguous(wk_in, s);
    auto slot_mapping =
        ensure_row_contiguous(slot_mapping_in, s, /*require_zero_offset=*/true);

    validate_paged_qk_norm_rope_kv_write_inputs(
        q_raw, k_raw, v_raw, wq, wk, slot_mapping, k_pool, v_pool, k_scale,
        v_scale, num_q_heads, num_kv_heads, head_size, block_size, rope_dims,
        rope_base, kv_mode, precise_f32, "paged_qk_norm_rope_kv_write_cuda");

    // Factory-side slot-id bounds check (mirrors mlx_paged_kv_write_forward).
    std::uintptr_t verified_slot_mapping_id = 0;
    int64_t verified_num_blocks = 0;
    if (!detail::in_tracing() && slot_mapping.shape(0) > 0) {
      int64_t max_slot_v = -1;
      if (slot_mapping.is_available()) {
        const auto* cbuf =
            static_cast<const cu::CudaBuffer*>(slot_mapping.buffer().ptr());
        if (cbuf == nullptr || cbuf->data == nullptr) {
          throw std::runtime_error(
              "paged_qk_norm_rope_kv_write_cuda: null slot_mapping CudaBuffer");
        }
        const size_t n = slot_mapping.size();
        const char* src =
            static_cast<const char*>(cbuf->data) + slot_mapping.offset();
        if (cbuf->device == -1) {
          const auto* slots = reinterpret_cast<const int64_t*>(src);
          for (size_t i = 0; i < n; ++i) {
            if (slots[i] >= 0 && slots[i] > max_slot_v) {
              max_slot_v = slots[i];
            }
          }
        } else {
          std::vector<int64_t> host_slots(n);
          copy_available_device_to_host(
              cbuf->device, host_slots.data(), src, n * sizeof(int64_t));
          for (int64_t slot : host_slots) {
            if (slot >= 0 && slot > max_slot_v) {
              max_slot_v = slot;
            }
          }
        }
      } else {
        CudaGraphsEvalReadLock graphs_eval_lock;
        array max_slot = mlx::core::max(slot_mapping);
        mlx::core::eval(max_slot);
        max_slot_v = max_slot.item<int64_t>();
      }
      const int64_t pool_capacity =
          static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size);
      if (max_slot_v >= pool_capacity) {
        std::ostringstream msg;
        msg << "[runtime] [paged_qk_norm_rope_kv_write_cuda] slot_mapping max ("
            << max_slot_v << ") exceeds pool capacity (" << pool_capacity << ")";
        throw std::invalid_argument(msg.str());
      }
      verified_slot_mapping_id = slot_mapping.id();
      verified_num_blocks = static_cast<int64_t>(k_pool.shape(0));
    }

    const int num_tokens = q_raw.shape(1);
    auto primitive = std::make_shared<PagedQkNormRopeKvWriteCuda>(
        s, num_q_heads, num_kv_heads, head_size, block_size, rope_dims,
        rope_offset, eps, rope_base, rope_scale, kv_mode, precise_f32,
        verified_slot_mapping_id, verified_num_blocks);
    auto results = array::make_arrays(
        {Shape{num_tokens, num_q_heads, head_size},
         k_pool.shape(),
         v_pool.shape(),
         k_scale.shape(),
         v_scale.shape()},
        {bfloat16, k_pool.dtype(), v_pool.dtype(), k_scale.dtype(),
         v_scale.dtype()},
        std::move(primitive),
        {q_raw, k_raw, v_raw, wq, wk, slot_mapping, k_pool, v_pool, k_scale,
         v_scale});

    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_k_scale =
        reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    *out_v_scale =
        reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_qk_norm_rope_kv_write_cuda", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error(
        "paged_qk_norm_rope_kv_write_cuda", "unknown exception");
    return false;
  }
}

mlx_array* mlx_paged_index_dequant_fp8_cuda(mlx_array* src_ptr) {
  if (!src_ptr) {
    return nullptr;
  }
  try {
    using namespace mlx::core;
    if (!cu::is_available() || default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& src_raw = *reinterpret_cast<array*>(src_ptr);
    if (src_raw.dtype() != uint8) {
      throw std::invalid_argument(
          "mlx_paged_index_dequant_fp8_cuda: input must be uint8");
    }
    auto s = default_stream(Device::gpu);
    auto src = ensure_row_contiguous(src_raw, s, /*require_zero_offset=*/true);
    auto outputs = array::make_arrays(
        {src.shape()}, {bfloat16},
        std::make_shared<PagedIndexDequantFp8Cuda>(s), {src});
    return reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_index_dequant_fp8_cuda", e.what());
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("paged_index_dequant_fp8_cuda", "unknown exception");
    return nullptr;
  }
}

} // extern "C"

namespace mlx_node::muse_glimmer_cuda {

void precompile_paged_ops_module(mlx::core::cu::Device& device) {
  (void)paged_ops_hot_kernel(device, kHotMusePagedEntries[0]);
}

}  // namespace mlx_node::muse_glimmer_cuda

#else // !MLX_NODE_CUDA_ENABLED

#include <cstdint>

extern "C" {

mlx_array* mlx_paged_index_dequant_fp8_cuda(mlx_array* src_ptr) {
  (void)src_ptr;
  return nullptr;
}

bool mlx_paged_prefill_gate_scope_arm_cuda(
    mlx_array*, int, int, int, int, int) {
  return false;
}

int32_t mlx_paged_prefill_gate_scope_disarm_cuda() {
  return 0;
}

bool mlx_paged_qk_norm_rope_kv_write_cuda(
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    mlx_array*,
    int,
    int,
    int,
    int,
    int,
    int,
    float,
    float,
    float,
    uint32_t,
    bool,
    mlx_array** out_q,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale) {
  if (out_q) *out_q = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scale) *out_k_scale = nullptr;
  if (out_v_scale) *out_v_scale = nullptr;
  return false;
}

} // extern "C"

#endif // MLX_NODE_CUDA_ENABLED
