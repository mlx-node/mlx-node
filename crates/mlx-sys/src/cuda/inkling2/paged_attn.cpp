// Inkling-2-Mini CUDA NVRTC Paged-Attention & Paged-Prefill custom primitives
// and C ABI bridge for `crates/mlx-sys`.
//
// Compiles cleanly as an empty translation unit when `MLX_NODE_CUDA_ENABLED` is
// not defined (e.g. macOS Metal and CPU-only builds).

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "cuda/inkling2/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include "mlx_cuda_ops.h"
#include "mlx_paged_ops.h"

namespace mlx_node::inkling2_cuda {

namespace {

struct EncoderReadState {
  uint64_t epoch = 0;
  std::unordered_map<uintptr_t, uint64_t> read_ptrs;
};

struct KvPoolReadState {
  std::mutex mu;
  std::unordered_map<const mlx::core::cu::CommandEncoder*, EncoderReadState>
      by_encoder;
};

KvPoolReadState& kv_pool_read_state() {
  static auto* state = new KvPoolReadState();
  return *state;
}

void arm_epoch_cleanup_handler(
    mlx::core::cu::CommandEncoder& encoder, uint64_t my_epoch) {
  const auto* enc_ptr = &encoder;
  encoder.add_completed_handler([enc_ptr, my_epoch]() {
    auto& st = kv_pool_read_state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.by_encoder.find(enc_ptr);
    if (it == st.by_encoder.end()) {
      return;
    }
    auto& map = it->second.read_ptrs;
    for (auto pit = map.begin(); pit != map.end();) {
      if (pit->second <= my_epoch) {
        pit = map.erase(pit);
      } else {
        ++pit;
      }
    }
  });
}

}  // namespace

void record_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale) {
  if (!mlx::core::cu::get_use_cuda_graphs()) {
    return;
  }
  uint64_t my_epoch = 0;
  {
    auto& st = kv_pool_read_state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto& es = st.by_encoder[&encoder];
    my_epoch = ++es.epoch;
    es.read_ptrs[reinterpret_cast<uintptr_t>(k_pool.buffer().ptr())] = my_epoch;
    es.read_ptrs[reinterpret_cast<uintptr_t>(v_pool.buffer().ptr())] = my_epoch;
    if (k_scale != nullptr) {
      es.read_ptrs[reinterpret_cast<uintptr_t>(k_scale->buffer().ptr())] =
          my_epoch;
    }
    if (v_scale != nullptr) {
      es.read_ptrs[reinterpret_cast<uintptr_t>(v_scale->buffer().ptr())] =
          my_epoch;
    }
  }
  arm_epoch_cleanup_handler(encoder, my_epoch);
}

void record_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder, const mlx::core::array& buf) {
  if (!mlx::core::cu::get_use_cuda_graphs()) {
    return;
  }
  uint64_t my_epoch = 0;
  {
    auto& st = kv_pool_read_state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto& es = st.by_encoder[&encoder];
    my_epoch = ++es.epoch;
    es.read_ptrs[reinterpret_cast<uintptr_t>(buf.buffer().ptr())] = my_epoch;
  }
  arm_epoch_cleanup_handler(encoder, my_epoch);
}

void clear_kv_pool_reads(const mlx::core::cu::CommandEncoder& encoder) {
  auto& st = kv_pool_read_state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (auto it = st.by_encoder.find(&encoder); it != st.by_encoder.end()) {
    it->second.read_ptrs.clear();
  }
}

void commit_if_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale) {
  if (!mlx::core::cu::get_use_cuda_graphs()) {
    return;
  }
  bool needs_commit = false;
  {
    auto& st = kv_pool_read_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (auto it = st.by_encoder.find(&encoder); it != st.by_encoder.end()) {
      auto& map = it->second.read_ptrs;
      needs_commit =
          map.count(reinterpret_cast<uintptr_t>(k_pool.buffer().ptr())) != 0 ||
          map.count(reinterpret_cast<uintptr_t>(v_pool.buffer().ptr())) != 0 ||
          (k_scale != nullptr &&
           map.count(reinterpret_cast<uintptr_t>(k_scale->buffer().ptr())) !=
               0) ||
          (v_scale != nullptr &&
           map.count(reinterpret_cast<uintptr_t>(v_scale->buffer().ptr())) !=
               0);
      if (needs_commit) {
        map.clear();
      }
    }
  }
  if (needs_commit) {
    // Flush uncommitted reader nodes in the active CUDA graph before encoding
    // an in-place KV pool overwrite (prevents intra-graph WAR without
    // shattering independent per-layer writes within the same 48-visit step).
    encoder.commit();
  }
}

void commit_if_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder, const mlx::core::array& buf) {
  if (!mlx::core::cu::get_use_cuda_graphs()) {
    return;
  }
  bool needs_commit = false;
  {
    auto& st = kv_pool_read_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (auto it = st.by_encoder.find(&encoder); it != st.by_encoder.end()) {
      auto& map = it->second.read_ptrs;
      needs_commit =
          map.count(reinterpret_cast<uintptr_t>(buf.buffer().ptr())) != 0;
      if (needs_commit) {
        map.clear();
      }
    }
  }
  if (needs_commit) {
    // Flush uncommitted reader nodes in the active CUDA graph before encoding
    // an in-place pool overwrite (prevents intra-graph WAR without shattering
    // unrelated per-layer writes).
    encoder.commit();
  }
}

}  // namespace mlx_node::inkling2_cuda

namespace {

using namespace mlx::core;
using mlx::core::fast::KvDtype;
using mlx::core::fast::require_known_kv_dtype;

static const char kInk2PagedAttnCudaSrc[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/inkling2_paged_attn.cu.inc"
    ;

const char* ink2_tc_entry_name(
    bool is_int8,
    bool is_local,
    bool use_rel_w,
    bool gate_sink,
    bool want_lse,
    bool is_varlen);

const char* ink2_stage1_entry_name(bool is_int8, bool is_v2, bool has_tree);

const std::vector<const char*>& paged_attn_bundle_entries(
    cu::Device& device, bool is_int8) {
  auto build = [](bool i8, bool sm80) {
    std::vector<const char*> entries;
    entries.reserve(22);
    if (sm80) {
      for (int is_varlen = 0; is_varlen < 2; ++is_varlen) {
        for (int is_local = 0; is_local < 2; ++is_local) {
          for (int use_rel_w = 0; use_rel_w < 2; ++use_rel_w) {
            for (int gate_sink = 0; gate_sink < 2; ++gate_sink) {
              entries.push_back(ink2_tc_entry_name(
                  i8,
                  is_local != 0,
                  use_rel_w != 0,
                  gate_sink != 0,
                  /*want_lse=*/false,
                  is_varlen != 0));
            }
          }
        }
      }
    }
    entries.push_back("ink2_paged_prefill_reduce_cuda");
    entries.push_back(ink2_stage1_entry_name(i8, /*is_v2=*/false, /*has_tree=*/false));
    entries.push_back(ink2_stage1_entry_name(i8, /*is_v2=*/false, /*has_tree=*/true));
    entries.push_back(ink2_stage1_entry_name(i8, /*is_v2=*/true, /*has_tree=*/false));
    entries.push_back(ink2_stage1_entry_name(i8, /*is_v2=*/true, /*has_tree=*/true));
    entries.push_back("ink2_paged_attention_v2_reduce_cuda");
    return entries;
  };
  static const std::vector<const char*> kI8Sm80 = build(true, true);
  static const std::vector<const char*> kI8Base = build(true, false);
  static const std::vector<const char*> kBf16Sm80 = build(false, true);
  static const std::vector<const char*> kBf16Base = build(false, false);
  const bool sm80 = device.compute_capability_major() >= 8;
  if (is_int8) {
    return sm80 ? kI8Sm80 : kI8Base;
  }
  return sm80 ? kBf16Sm80 : kBf16Base;
}

inline CUfunction paged_attn_kernel(
    cu::Device& device, bool is_int8, std::string_view entry) {
  return mlx_node::inkling2_cuda::ink2_jit_bundled_kernel(
      device,
      is_int8 ? "paged_attn_i8" : "paged_attn_bf16",
      std::string_view(kInk2PagedAttnCudaSrc, sizeof(kInk2PagedAttnCudaSrc) - 1),
      paged_attn_bundle_entries(device, is_int8),
      entry);
}

constexpr int kInk2PartitionSize = 512;
constexpr int kInk2AttnThreads = 256;
constexpr int64_t kInk2VarlenWorkspaceRows = 2048;
constexpr int kInk2PrefillTileRows = 8;
constexpr int kInk2PrefillMaxRows = 4096;
constexpr int kInk2PrefillMaxSplits = 32;
constexpr int kInk2VerifyMaxSplits = 128;
constexpr int kInk2VerifyRows = 16;

inline CUdeviceptr ptr_with_byte_offset(const array& arr, int64_t byte_offset) {
  return reinterpret_cast<CUdeviceptr>(
      static_cast<char*>(gpu_ptr<void>(arr)) + static_cast<size_t>(byte_offset));
}

struct Ink2AttnExtra {
  uint32_t has_gate_sink;
  uint32_t gate_row_stride;
  uint32_t gate_is_f32;
  uint32_t sink_row_stride;
  uint32_t sink_is_f32;
  uint32_t write_lse;
  uint32_t rel_mode;
  uint32_t rel_bias_is_f32;
};
static_assert(sizeof(Ink2AttnExtra) == 32, "Ink2AttnExtra layout mismatch");

constexpr int64_t ceil_div_nonnegative_i32(int32_t value, int32_t divisor) {
  const int64_t wide_value = static_cast<int64_t>(value);
  const int64_t wide_divisor = static_cast<int64_t>(divisor);
  return wide_value / wide_divisor + (wide_value % wide_divisor != 0);
}

int64_t ink2_paged_prefill_workspace_floats(
    int rows, int splits, int num_q_heads, int head_size) {
  const int64_t tiles =
      (static_cast<int64_t>(rows) + kInk2PrefillTileRows - 1) /
      kInk2PrefillTileRows;
  return tiles * static_cast<int64_t>(splits) *
      static_cast<int64_t>(kInk2PrefillTileRows) *
      static_cast<int64_t>(num_q_heads) *
      (static_cast<int64_t>(head_size) + 2);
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

// Copy already-available GPU-resident metadata (e.g. >= 16 KiB host arrays
// promoted via move_to_device_memory during construction, such as long-context
// block_table) on a dedicated non-blocking D2H stream with a small pinned
// staging buffer so we never commit or stall `encoder.stream()`.
inline void copy_available_device_to_host(
    int device_id, void* dst, const void* src, size_t nbytes) {
  constexpr size_t kMaxPinnedStagingBytes = size_t{1} << 20;  // 1 MiB
  struct D2HStreamEntry {
    std::mutex mu;
    cudaStream_t stream{nullptr};
    void* pinned_buf{nullptr};
    size_t pinned_cap{0};
  };
  static auto& entries = *[]() {
    return new std::unordered_map<int, std::unique_ptr<D2HStreamEntry>>();
  }();
  static std::mutex map_mu;
  D2HStreamEntry* entry = nullptr;
  {
    std::lock_guard<std::mutex> lk(map_mu);
    auto& ptr = entries[device_id];
    if (!ptr) {
      ptr = std::make_unique<D2HStreamEntry>();
    }
    entry = ptr.get();
  }
  std::lock_guard<std::mutex> lk(entry->mu);
  cu::device(device_id).make_current();
  if (entry->stream == nullptr) {
    CHECK_CUDA_ERROR(
        cudaStreamCreateWithFlags(&entry->stream, cudaStreamNonBlocking));
  }
  if (nbytes <= kMaxPinnedStagingBytes) {
    if (entry->pinned_cap < nbytes) {
      void* next_buf = nullptr;
      if (cudaMallocHost(&next_buf, nbytes) == cudaSuccess) {
        if (entry->pinned_buf != nullptr) {
          cudaFreeHost(entry->pinned_buf);
        }
        entry->pinned_buf = next_buf;
        entry->pinned_cap = nbytes;
      } else {
        cudaGetLastError();
      }
    }
    if (entry->pinned_buf != nullptr && entry->pinned_cap >= nbytes) {
      CHECK_CUDA_ERROR(cudaMemcpyAsync(
          entry->pinned_buf, src, nbytes, cudaMemcpyDeviceToHost,
          entry->stream));
      CHECK_CUDA_ERROR(cudaStreamSynchronize(entry->stream));
      std::memcpy(dst, entry->pinned_buf, nbytes);
      return;
    }
  }
  CHECK_CUDA_ERROR(cudaMemcpyAsync(
      dst, src, nbytes, cudaMemcpyDeviceToHost, entry->stream));
  CHECK_CUDA_ERROR(cudaStreamSynchronize(entry->stream));
}

// Safely copy small contiguous metadata arrays to host without ever calling
// `arr.data<T>()` (which would migrate CUDA buffers to managed memory).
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
  // Safe fast path ONLY when `arr` was already available prior to this eval
  // tape (`Status::available`) OR carries an already-signaled async event.
  // Never call `arr.is_available()` blindly on `Status::evaluated` with no
  // event inside `eval_gpu`: during synchronous `eval_impl(async=false)`, an
  // upstream GPU primitive marks its output `Status::evaluated` with no event
  // before its kernel finishes (and <= 8 B outputs land in small_pool with
  // `cbuf->device == -1`).
  const bool is_ready =
      (arr.status() == array::Status::available) ||
      (arr.status() == array::Status::evaluated &&
       arr.event().valid() && arr.event().is_signaled());
  if (is_ready) {
    if (arr.status() != array::Status::available) {
      (void)arr.is_available();
    }
    if (cbuf->device == -1) {
      std::memcpy(out.data(), src, n * sizeof(T));
      return;
    }
    copy_available_device_to_host(cbuf->device, out.data(), src, n * sizeof(T));
    if (cbuf->device != encoder.device().cuda_device()) {
      encoder.device().make_current();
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

int ink2_cuda_sm_count(int dev_ordinal) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(dev_ordinal); it != cache.end()) {
    return it->second;
  }
  int sms = 48;
  int val = 0;
  if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev_ordinal) ==
          cudaSuccess &&
      val > 0) {
    sms = val;
  } else {
    cudaGetLastError();
  }
  cache[dev_ordinal] = sms;
  return sms;
}

struct I32BlockBounds {
  int32_t min_blk{0};
  int32_t max_blk{-1};
};

// ABA-safe LRU cache of `(min_blk, max_blk)` bounds over immutable,
// already-available, row-contiguous `int32` `block_table` arrays (mirroring
// `paged_ops.cpp::VerifiedI64BoundsCache`). Eliminates 48x/step D2H
// `cudaStreamSynchronize` stalls when `block_table` exceeds MLX's 16 KiB
// small-host threshold (>128K context or multi-lane waves).
class VerifiedI32BlockBoundsCache {
 public:
  static VerifiedI32BlockBoundsCache& instance() {
    static auto* cache = new VerifiedI32BlockBoundsCache();
    return *cache;
  }

  std::optional<I32BlockBounds> lookup(
      const array& arr, const cu::CudaBuffer* cbuf) {
    if (!arr.flags().row_contiguous || arr.dtype() != int32 ||
        arr.size() == 0 || !arr.data_shared_ptr() || cbuf == nullptr ||
        cbuf->data == nullptr) {
      return std::nullopt;
    }
    const array::Data* owner = arr.data_shared_ptr().get();
    const void* data_ptr = cbuf->data;
    const int64_t offset = arr.offset();
    const size_t size = arr.size();

    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < kCapacity; ++i) {
      auto& e = entries_[i];
      if (e.data_owner == owner && e.cbuf_data == data_ptr &&
          e.offset == offset && e.size == size) {
        auto alive = e.weak_data.lock();
        if (alive.get() == owner) {
          e.stamp = ++clock_;
          return e.bounds;
        }
        e.data_owner = nullptr;
        e.cbuf_data = nullptr;
      }
    }
    return std::nullopt;
  }

  void insert(
      const array& arr, const cu::CudaBuffer* cbuf, I32BlockBounds bounds) {
    if (!arr.flags().row_contiguous || arr.dtype() != int32 ||
        arr.size() == 0 || !arr.data_shared_ptr() || cbuf == nullptr ||
        cbuf->data == nullptr) {
      return;
    }
    const auto& owner_sp = arr.data_shared_ptr();
    const array::Data* owner = owner_sp.get();
    const void* data_ptr = cbuf->data;
    const int64_t offset = arr.offset();
    const size_t size = arr.size();

    std::lock_guard<std::mutex> lk(mu_);
    size_t victim = 0;
    uint64_t min_stamp = std::numeric_limits<uint64_t>::max();
    bool found_expired = false;
    for (size_t i = 0; i < kCapacity; ++i) {
      auto& e = entries_[i];
      if (e.data_owner == owner && e.cbuf_data == data_ptr &&
          e.offset == offset && e.size == size) {
        auto alive = e.weak_data.lock();
        if (alive.get() == owner) {
          e.bounds = bounds;
          e.stamp = ++clock_;
          return;
        }
      }
      if (!found_expired &&
          (e.data_owner == nullptr || e.weak_data.expired())) {
        victim = i;
        found_expired = true;
      } else if (!found_expired && e.stamp < min_stamp) {
        min_stamp = e.stamp;
        victim = i;
      }
    }
    auto& dst = entries_[victim];
    dst.weak_data = owner_sp;
    dst.data_owner = owner;
    dst.cbuf_data = data_ptr;
    dst.offset = offset;
    dst.size = size;
    dst.bounds = bounds;
    dst.stamp = ++clock_;
  }

 private:
  static constexpr size_t kCapacity = 16;

  struct Entry {
    std::weak_ptr<array::Data> weak_data;
    const array::Data* data_owner{nullptr};
    const void* cbuf_data{nullptr};
    int64_t offset{0};
    size_t size{0};
    I32BlockBounds bounds{};
    uint64_t stamp{0};
  };

  std::mutex mu_;
  uint64_t clock_{0};
  Entry entries_[kCapacity]{};
};

bool ink2_verify_bt_d2h_enabled() {
  static const bool enabled = []() {
#ifdef _WIN32
    char buf[16] = {};
    const DWORD n = GetEnvironmentVariableA(
        "MLX_INKLING2_VERIFY_BT", buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0) return false;
    if (n >= sizeof(buf)) {
      std::vector<char> big(n);
      const DWORD n2 =
          GetEnvironmentVariableA("MLX_INKLING2_VERIFY_BT", big.data(), n);
      return n2 > 0 && big[0] != '\0' && big[0] != '0';
    }
    return buf[0] != '\0' && buf[0] != '0';
#else
    const char* v = std::getenv("MLX_INKLING2_VERIFY_BT");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
#endif
  }();
  return enabled;
}

void verify_block_table_bounds_1d(
    const array& block_table,
    int64_t used,
    int32_t num_blocks,
    cu::CommandEncoder& encoder) {
  if (used <= 0) {
    return;
  }
  const size_t n = block_table.size();
  const auto* cbuf =
      static_cast<const cu::CudaBuffer*>(block_table.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    throw std::runtime_error(
        "verify_block_table_bounds_1d: null backing CudaBuffer");
  }
  const bool is_ready =
      (block_table.status() == array::Status::available) ||
      (block_table.status() == array::Status::evaluated &&
       block_table.event().valid() && block_table.event().is_signaled());
  if (is_ready && block_table.flags().row_contiguous && cbuf->device == -1 &&
      n <= 64) {
    if (block_table.status() != array::Status::available) {
      (void)block_table.is_available();
    }
    const char* raw =
        static_cast<const char*>(cbuf->data) + block_table.offset();
    for (int64_t j = 0; j < used; ++j) {
      int32_t blk = 0;
      std::memcpy(&blk, raw + static_cast<size_t>(j) * sizeof(int32_t),
                  sizeof(int32_t));
      if (blk < 0 || blk >= num_blocks) {
        throw std::invalid_argument(
            "[runtime] Inkling2PagedPrefillAttentionCuda::eval_gpu: block_table out of range");
      }
    }
    return;
  }
  if (is_ready && block_table.flags().row_contiguous) {
    if (auto cached =
            VerifiedI32BlockBoundsCache::instance().lookup(block_table, cbuf);
        cached && cached->min_blk >= 0 && cached->max_blk < num_blocks) {
      if (block_table.status() != array::Status::available) {
        (void)block_table.is_available();
      }
      return;
    }
  }
  std::vector<int32_t> host_table;
  read_metadata_host<int32_t>(block_table, encoder, host_table);
  int32_t min_all = host_table[0];
  int32_t max_all = host_table[0];
  for (size_t i = 1; i < host_table.size(); ++i) {
    const int32_t v = host_table[i];
    if (v < min_all) min_all = v;
    if (v > max_all) max_all = v;
  }
  if (is_ready && block_table.flags().row_contiguous) {
    const auto* post_cbuf =
        static_cast<const cu::CudaBuffer*>(block_table.buffer().ptr());
    VerifiedI32BlockBoundsCache::instance().insert(
        block_table, post_cbuf, I32BlockBounds{min_all, max_all});
  }
  if (min_all < 0 || max_all >= num_blocks) {
    for (int64_t j = 0; j < used; ++j) {
      const int32_t blk = host_table[static_cast<size_t>(j)];
      if (blk < 0 || blk >= num_blocks) {
        throw std::invalid_argument(
            "[runtime] Inkling2PagedPrefillAttentionCuda::eval_gpu: block_table out of range");
      }
    }
  }
}

void verify_block_table_bounds_2d(
    const array& block_table,
    const std::vector<int32_t>& host_seq_lens,
    int block_size,
    int max_blocks_per_seq,
    int32_t num_blocks,
    cu::CommandEncoder& encoder) {
  const int num_seqs = static_cast<int>(host_seq_lens.size());
  const size_t n = block_table.size();
  if (num_seqs == 0 || n == 0) {
    return;
  }
  const auto* cbuf =
      static_cast<const cu::CudaBuffer*>(block_table.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    throw std::runtime_error(
        "verify_block_table_bounds_2d: null backing CudaBuffer");
  }
  const bool is_ready =
      (block_table.status() == array::Status::available) ||
      (block_table.status() == array::Status::evaluated &&
       block_table.event().valid() && block_table.event().is_signaled());
  if (is_ready && block_table.flags().row_contiguous && cbuf->device == -1 &&
      n <= 64) {
    if (block_table.status() != array::Status::available) {
      (void)block_table.is_available();
    }
    const char* raw =
        static_cast<const char*>(cbuf->data) + block_table.offset();
    for (int i = 0; i < num_seqs; ++i) {
      const int64_t used =
          ceil_div_nonnegative_i32(host_seq_lens[static_cast<size_t>(i)],
                                   block_size);
      const size_t row_off =
          static_cast<size_t>(i) * static_cast<size_t>(max_blocks_per_seq);
      for (int64_t j = 0; j < used; ++j) {
        int32_t blk = 0;
        std::memcpy(
            &blk,
            raw + (row_off + static_cast<size_t>(j)) * sizeof(int32_t),
            sizeof(int32_t));
        if (blk < 0 || blk >= num_blocks) {
          throw std::invalid_argument(
              "[runtime] Inkling2PagedAttentionCuda::eval_gpu: block_table entry out of range");
        }
      }
    }
    return;
  }
  if (is_ready && block_table.flags().row_contiguous) {
    if (auto cached =
            VerifiedI32BlockBoundsCache::instance().lookup(block_table, cbuf);
        cached && cached->min_blk >= 0 && cached->max_blk < num_blocks) {
      if (block_table.status() != array::Status::available) {
        (void)block_table.is_available();
      }
      return;
    }
  }
  std::vector<int32_t> host_table;
  read_metadata_host<int32_t>(block_table, encoder, host_table);
  int32_t min_all = host_table[0];
  int32_t max_all = host_table[0];
  for (size_t i = 1; i < host_table.size(); ++i) {
    const int32_t v = host_table[i];
    if (v < min_all) min_all = v;
    if (v > max_all) max_all = v;
  }
  if (is_ready && block_table.flags().row_contiguous) {
    const auto* post_cbuf =
        static_cast<const cu::CudaBuffer*>(block_table.buffer().ptr());
    VerifiedI32BlockBoundsCache::instance().insert(
        block_table, post_cbuf, I32BlockBounds{min_all, max_all});
  }
  if (min_all < 0 || max_all >= num_blocks) {
    for (int i = 0; i < num_seqs; ++i) {
      const int64_t used =
          ceil_div_nonnegative_i32(host_seq_lens[static_cast<size_t>(i)],
                                   block_size);
      const size_t row_off =
          static_cast<size_t>(i) * static_cast<size_t>(max_blocks_per_seq);
      for (int64_t j = 0; j < used; ++j) {
        const int32_t blk = host_table[row_off + static_cast<size_t>(j)];
        if (blk < 0 || blk >= num_blocks) {
          throw std::invalid_argument(
              "[runtime] Inkling2PagedAttentionCuda::eval_gpu: block_table entry out of range");
        }
      }
    }
  }
}

const char* ink2_tc_entry_name(
    bool is_int8,
    bool is_local,
    bool use_rel_w,
    bool gate_sink,
    bool want_lse,
    bool is_varlen) {
  // [IS_INT8][LOCAL][HAS_REL_W][HAS_GATE_SINK][WANT_LSE][IS_VARLEN]
  static constexpr const char* kEntries[2][2][2][2][2][2] = {
      {{{{{
             "ink2_paged_prefill_tc_cuda<false,false,false,false,false,false>",
             "ink2_paged_prefill_tc_cuda<false,false,false,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,false,false,false,true,false>",
             "ink2_paged_prefill_tc_cuda<false,false,false,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<false,false,false,true,false,false>",
             "ink2_paged_prefill_tc_cuda<false,false,false,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,false,false,true,true,false>",
             "ink2_paged_prefill_tc_cuda<false,false,false,true,true,true>",
         }}},
       {{{
             "ink2_paged_prefill_tc_cuda<false,false,true,false,false,false>",
             "ink2_paged_prefill_tc_cuda<false,false,true,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,false,true,false,true,false>",
             "ink2_paged_prefill_tc_cuda<false,false,true,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<false,false,true,true,false,false>",
             "ink2_paged_prefill_tc_cuda<false,false,true,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,false,true,true,true,false>",
             "ink2_paged_prefill_tc_cuda<false,false,true,true,true,true>",
         }}}},
      {{{{
             "ink2_paged_prefill_tc_cuda<false,true,false,false,false,false>",
             "ink2_paged_prefill_tc_cuda<false,true,false,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,true,false,false,true,false>",
             "ink2_paged_prefill_tc_cuda<false,true,false,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<false,true,false,true,false,false>",
             "ink2_paged_prefill_tc_cuda<false,true,false,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,true,false,true,true,false>",
             "ink2_paged_prefill_tc_cuda<false,true,false,true,true,true>",
         }}},
       {{{
             "ink2_paged_prefill_tc_cuda<false,true,true,false,false,false>",
             "ink2_paged_prefill_tc_cuda<false,true,true,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,true,true,false,true,false>",
             "ink2_paged_prefill_tc_cuda<false,true,true,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<false,true,true,true,false,false>",
             "ink2_paged_prefill_tc_cuda<false,true,true,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<false,true,true,true,true,false>",
             "ink2_paged_prefill_tc_cuda<false,true,true,true,true,true>",
         }}}}},
      {{{{{
             "ink2_paged_prefill_tc_cuda<true,false,false,false,false,false>",
             "ink2_paged_prefill_tc_cuda<true,false,false,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,false,false,false,true,false>",
             "ink2_paged_prefill_tc_cuda<true,false,false,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<true,false,false,true,false,false>",
             "ink2_paged_prefill_tc_cuda<true,false,false,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,false,false,true,true,false>",
             "ink2_paged_prefill_tc_cuda<true,false,false,true,true,true>",
         }}},
       {{{
             "ink2_paged_prefill_tc_cuda<true,false,true,false,false,false>",
             "ink2_paged_prefill_tc_cuda<true,false,true,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,false,true,false,true,false>",
             "ink2_paged_prefill_tc_cuda<true,false,true,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<true,false,true,true,false,false>",
             "ink2_paged_prefill_tc_cuda<true,false,true,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,false,true,true,true,false>",
             "ink2_paged_prefill_tc_cuda<true,false,true,true,true,true>",
         }}}},
      {{{{
             "ink2_paged_prefill_tc_cuda<true,true,false,false,false,false>",
             "ink2_paged_prefill_tc_cuda<true,true,false,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,true,false,false,true,false>",
             "ink2_paged_prefill_tc_cuda<true,true,false,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<true,true,false,true,false,false>",
             "ink2_paged_prefill_tc_cuda<true,true,false,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,true,false,true,true,false>",
             "ink2_paged_prefill_tc_cuda<true,true,false,true,true,true>",
         }}},
       {{{
             "ink2_paged_prefill_tc_cuda<true,true,true,false,false,false>",
             "ink2_paged_prefill_tc_cuda<true,true,true,false,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,true,true,false,true,false>",
             "ink2_paged_prefill_tc_cuda<true,true,true,false,true,true>",
         }},
        {{
             "ink2_paged_prefill_tc_cuda<true,true,true,true,false,false>",
             "ink2_paged_prefill_tc_cuda<true,true,true,true,false,true>",
         },
         {
             "ink2_paged_prefill_tc_cuda<true,true,true,true,true,false>",
             "ink2_paged_prefill_tc_cuda<true,true,true,true,true,true>",
         }}}}},
  };
  return kEntries[is_int8 ? 1 : 0][is_local ? 1 : 0][use_rel_w ? 1 : 0]
                 [gate_sink ? 1 : 0][want_lse ? 1 : 0][is_varlen ? 1 : 0];
}

const char* ink2_stage1_entry_name(bool is_int8, bool is_v2, bool has_tree) {
  static constexpr const char* kStage1Entries[2][2][2] = {
      {{"ink2_paged_attention_cuda<false,false,false>",
        "ink2_paged_attention_cuda<false,false,true>"},
       {"ink2_paged_attention_cuda<false,true,false>",
        "ink2_paged_attention_cuda<false,true,true>"}},
      {{"ink2_paged_attention_cuda<true,false,false>",
        "ink2_paged_attention_cuda<true,false,true>"},
       {"ink2_paged_attention_cuda<true,true,false>",
        "ink2_paged_attention_cuda<true,true,true>"}},
  };
  return kStage1Entries[is_int8 ? 1 : 0][is_v2 ? 1 : 0][has_tree ? 1 : 0];
}

[[noreturn]] void ink2_reject(const char* op_name, const char* detail) {
  std::ostringstream msg;
  msg << "[validator] [" << op_name << "] " << detail;
  throw std::invalid_argument(msg.str());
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

void require_row_contiguous_head_offset(
    const array& arr, const char* op_name, const char* input_name) {
  require_row_contiguous(arr, op_name, input_name);
  if (arr.offset() == 0) {
    return;
  }
  const int64_t head_bytes = arr.ndim() == 0
      ? 0
      : static_cast<int64_t>(arr.shape(-1)) *
          static_cast<int64_t>(arr.itemsize());
  if (head_bytes == 0 || arr.offset() % head_bytes != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << input_name
        << " offset must be a multiple of one head (" << head_bytes
        << " bytes); got offset " << arr.offset();
    throw std::invalid_argument(msg.str());
  }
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
    KvDtype kv_dtype,
    const char* op_name) {
  if (k_scale.dtype() != float32 || v_scale.dtype() != float32) {
    ink2_reject(op_name, "k_scale / v_scale must be float32");
  }
  if (kv_dtype != KvDtype::Int8) {
    if (k_scale.size() != 1 || v_scale.size() != 1) {
      ink2_reject(op_name, "k_scale / v_scale must be 1-element arrays");
    }
    return;
  }
  const Shape expected{
      k_pool.ndim() > 0 ? k_pool.shape(0) : 0, num_kv_heads, block_size};
  if (k_scale.shape() != expected || v_scale.shape() != expected) {
    ink2_reject(
        op_name,
        "int8 k_scale / v_scale must be float32 [num_blocks, num_kv_heads, block_size]");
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
    ink2_reject(
        op_name,
        "score_scales must be float32 [query rows, query heads] over INT8 pages");
  }
}

void validate_inkling2_pool_planes(
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    const char* op_name) {
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");
  if (head_size != 128) {
    ink2_reject(op_name, "inkling2 paged attention requires head_size == 128");
  }
  if (kv_dtype != KvDtype::Int8 && kv_dtype != KvDtype::Bf16) {
    ink2_reject(op_name, "kv_dtype must be Int8 (32-token KTM) or Bf16");
  }
  const auto expected_cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (k_pool.dtype() != expected_cache_dtype ||
      v_pool.dtype() != expected_cache_dtype) {
    ink2_reject(op_name, "k_pool / v_pool dtype disagrees with kv_dtype");
  }
  if (kv_dtype == KvDtype::Int8) {
    if (block_size != 32) {
      ink2_reject(
          op_name, "INT8 Inkling2 pool must use 32-token KTM (block_size == 32)");
    }
    if (k_pool.ndim() != 4 || v_pool.ndim() != 4) {
      ink2_reject(
          op_name, "INT8 KTM requires rank-4 k_pool and rank-4 v_pool");
    }
    const int nb = k_pool.shape(0);
    if (k_pool.shape() != Shape{nb, num_kv_heads, 32, 128} ||
        v_pool.shape() != Shape{nb, num_kv_heads, 128, 32}) {
      ink2_reject(
          op_name,
          "INT8 KTM expects K [nb, H_kv, 32, 128] and V [nb, H_kv, 128, 32]");
    }
  } else {
    if (block_size != 16 && block_size != 32) {
      ink2_reject(op_name, "BF16 Inkling2 pool requires block_size 16 or 32");
    }
    if (k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      ink2_reject(
          op_name, "BF16 pool requires rank-5 k_pool and rank-4 v_pool");
    }
    const int nb = k_pool.shape(0);
    if (k_pool.shape() != Shape{nb, num_kv_heads, 16, block_size, 8} ||
        v_pool.shape() != Shape{nb, num_kv_heads, 128, block_size}) {
      ink2_reject(
          op_name,
          "BF16 pool expects K [nb, H_kv, 16, bs, 8] and V [nb, H_kv, 128, bs]");
    }
  }
  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, kv_dtype, op_name);
}

void validate_inkling2_rel_bias_ex(
    const array* rel_bias,
    const array* rel_bias_w,
    int rows,
    int num_q_heads,
    int rel_extent,
    const char* op_name) {
  if (rel_bias_w != nullptr) {
    if (rel_bias == nullptr || rel_extent <= 0) {
      ink2_reject(
          op_name,
          "rel_bias (r_for_rel) and rel_extent > 0 are required when rel_bias_w is provided");
    }
    require_row_contiguous_head_offset(*rel_bias, op_name, "r_for_rel");
    require_row_contiguous_zero_offset(*rel_bias_w, op_name, "rel_bias_w");
    if (rel_bias->dtype() != float32 || rel_bias_w->dtype() != float32) {
      ink2_reject(op_name, "r_for_rel and rel_bias_w must be float32");
    }
    if (rel_bias->ndim() != 3 ||
        rel_bias->shape() != Shape{rows, num_q_heads, 16}) {
      ink2_reject(
          op_name, "r_for_rel must have shape [total_q, num_q_heads, 16]");
    }
    if (rel_bias_w->ndim() != 2 ||
        rel_bias_w->shape() != Shape{rel_extent, 16}) {
      ink2_reject(op_name, "rel_bias_w must have shape [rel_extent, 16]");
    }
    return;
  }
  if (rel_bias != nullptr) {
    if (rel_extent <= 0) {
      ink2_reject(op_name, "rel_extent must be > 0 when rel_bias is provided");
    }
    require_row_contiguous_head_offset(*rel_bias, op_name, "rel_bias");
    if (rel_bias->dtype() != bfloat16 && rel_bias->dtype() != float32) {
      ink2_reject(op_name, "rel_bias must be bfloat16 or float32");
    }
    if (rel_bias->ndim() != 3 ||
        rel_bias->shape() != Shape{rows, num_q_heads, rel_extent}) {
      ink2_reject(
          op_name,
          "rel_bias must have shape [total_q, num_q_heads, rel_extent]");
    }
  } else if (rel_extent > 0) {
    ink2_reject(op_name, "rel_bias must be provided when rel_extent > 0");
  }
}

std::pair<uint32_t, uint32_t> validate_inkling2_gate_sink(
    const array* gate,
    const array* sink,
    int rows,
    int num_q_heads,
    int head_size,
    const char* op_name) {
  if ((gate == nullptr) != (sink == nullptr)) {
    ink2_reject(op_name, "gate and sink must both be provided or both null");
  }
  if (gate == nullptr) {
    return {0u, 0u};
  }
  if ((gate->dtype() != bfloat16 && gate->dtype() != float32) ||
      (sink->dtype() != bfloat16 && sink->dtype() != float32)) {
    ink2_reject(op_name, "gate and sink must be bfloat16 or float32");
  }
  const int gate_cols = num_q_heads * head_size;
  uint32_t gate_row_stride = static_cast<uint32_t>(gate_cols);
  if (gate->ndim() == 3 &&
      gate->shape() == Shape{rows, num_q_heads, head_size} &&
      gate->flags().row_contiguous) {
    gate_row_stride = static_cast<uint32_t>(gate_cols);
  } else if (
      gate->ndim() == 2 && gate->shape() == Shape{rows, gate_cols} &&
      (gate->flags().row_contiguous ||
       (gate->strides(1) == 1 && gate->strides(0) >= 0))) {
    gate_row_stride = gate->flags().row_contiguous
        ? static_cast<uint32_t>(gate_cols)
        : static_cast<uint32_t>(gate->strides(0));
  } else {
    ink2_reject(
        op_name,
        "gate must be row-contiguous [rows, H, D] or 2D strided [rows, H*D]");
  }
  uint32_t sink_row_stride = static_cast<uint32_t>(num_q_heads);
  if (sink->ndim() == 2 && sink->shape() == Shape{rows, num_q_heads} &&
      (sink->flags().row_contiguous ||
       (sink->strides(1) == 1 && sink->strides(0) >= 0))) {
    sink_row_stride = sink->flags().row_contiguous
        ? static_cast<uint32_t>(num_q_heads)
        : static_cast<uint32_t>(sink->strides(0));
  } else {
    ink2_reject(
        op_name, "sink must be row-contiguous or 2D strided [rows, H]");
  }
  return {gate_row_stride, sink_row_stride};
}

array prepare_inkling2_gate_input(
    const array& gate, int rows, int num_q_heads, int head_size, Stream s) {
  const int gate_cols = num_q_heads * head_size;
  if (gate.ndim() == 3 &&
      gate.shape() == Shape{rows, num_q_heads, head_size} &&
      gate.flags().row_contiguous) {
    return gate;
  }
  if (gate.ndim() == 2 && gate.shape() == Shape{rows, gate_cols} &&
      (gate.flags().row_contiguous ||
       (gate.strides(1) == 1 && gate.strides(0) >= 0))) {
    return gate;
  }
  return contiguous(gate, false, s);
}

array prepare_inkling2_sink_input(
    const array& sink, int rows, int num_q_heads, Stream s) {
  if (sink.ndim() == 2 && sink.shape() == Shape{rows, num_q_heads} &&
      (sink.flags().row_contiguous ||
       (sink.strides(1) == 1 && sink.strides(0) >= 0))) {
    return sink;
  }
  return contiguous(sink, false, s);
}

void validate_inkling2_tree_rows(
    const array* tree_rows, int rows, const char* op_name) {
  if (tree_rows == nullptr) {
    return;
  }
  require_row_contiguous_head_offset(*tree_rows, op_name, "tree_rows");
  if (tree_rows->ndim() != 2 || tree_rows->dtype() != uint32 ||
      tree_rows->shape(0) != rows || tree_rows->shape(1) != 2) {
    ink2_reject(op_name, "tree_rows must be uint32 [rows, 2]");
  }
}

void validate_inkling2_paged_attention_inputs(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    const array* rel_bias,
    const array* rel_bias_w,
    const array* gate,
    const array* sink,
    const array* score_scales,
    const array* tree_rows,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    KvDtype kv_dtype,
    const char* op_name) {
  require_row_contiguous_head_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(block_table, op_name, "block_table");
  require_row_contiguous_zero_offset(seq_lens, op_name, "seq_lens");
  require_row_contiguous_zero_offset(cu_seqlens_q, op_name, "cu_seqlens_q");
  if (sliding_window < 0 || rel_extent < 0) {
    ink2_reject(op_name, "sliding_window and rel_extent must be >= 0");
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    ink2_reject(
        op_name, "num_q_heads must be a positive multiple of num_kv_heads");
  }
  if (q.ndim() != 3 || q.dtype() != bfloat16 || q.shape(0) <= 0 ||
      q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    ink2_reject(op_name, "q must be bfloat16 [total_q, num_q_heads, 128]");
  }
  validate_inkling2_pool_planes(
      k_pool, v_pool, k_scale, v_scale, block_size, num_kv_heads, head_size,
      kv_dtype, op_name);
  if (block_table.ndim() != 2 || block_table.dtype() != int32 ||
      seq_lens.ndim() != 1 || seq_lens.dtype() != int32 ||
      cu_seqlens_q.ndim() != 1 || cu_seqlens_q.dtype() != int32 ||
      block_table.shape(0) != seq_lens.shape(0) ||
      cu_seqlens_q.shape(0) != seq_lens.shape(0) + 1) {
    ink2_reject(
        op_name, "invalid block_table / seq_lens / cu_seqlens_q shape or dtype");
  }
  validate_inkling2_rel_bias_ex(
      rel_bias, rel_bias_w, q.shape(0), num_q_heads, rel_extent, op_name);
  validate_inkling2_gate_sink(
      gate, sink, q.shape(0), num_q_heads, head_size, op_name);
  if (score_scales != nullptr) {
    validate_score_scales(
        *score_scales, q.shape(0), num_q_heads, kv_dtype, op_name);
  }
  validate_inkling2_tree_rows(tree_rows, q.shape(0), op_name);
}

void validate_inkling2_paged_prefill_inputs(
    const array& q_staged,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& block_table,
    const array& workspace,
    const array* rel_bias,
    const array* rel_bias_w,
    const array* gate,
    const array* sink,
    const array* tree_rows,
    int committed_tokens,
    int rows,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    KvDtype kv_dtype,
    bool int8_queries,
    const char* op_name) {
  require_row_contiguous_head_offset(q_staged, op_name, "q_staged");
  require_row_contiguous_zero_offset(block_table, op_name, "block_table");
  require_row_contiguous_zero_offset(workspace, op_name, "workspace");
  if (sliding_window < 0 || rel_extent < 0 || committed_tokens < 0) {
    ink2_reject(
        op_name, "sliding_window, rel_extent, and committed_tokens must be >= 0");
  }
  if (int8_queries && kv_dtype != KvDtype::Int8) {
    ink2_reject(op_name, "INT8 queries require INT8 pages");
  }
  if (num_kv_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads != num_kv_heads * 3) {
    ink2_reject(
        op_name,
        "Inkling2 prefill requires GQA group == 3 (num_q_heads == 3 * num_kv_heads)");
  }
  if (max_splits != kInk2PrefillMaxSplits &&
      max_splits != kInk2VerifyMaxSplits) {
    ink2_reject(op_name, "max_splits must be 32 (prefill) or 128 (verify)");
  }
  const int max_rows = (max_splits == kInk2VerifyMaxSplits)
      ? kInk2VerifyRows
      : kInk2PrefillMaxRows;
  if (rows <= 0 || rows > max_rows) {
    ink2_reject(op_name, "rows out of range");
  }
  if (splits <= 0 || splits > max_splits) {
    ink2_reject(op_name, "splits out of range");
  }
  if (q_staged.dtype() != bfloat16 ||
      q_staged.shape() != Shape{rows, num_q_heads, head_size}) {
    ink2_reject(op_name, "q must be bf16 [rows, num_q_heads, 128]");
  }
  validate_inkling2_pool_planes(
      k_pool, v_pool, k_scale, v_scale, block_size, num_kv_heads, head_size,
      kv_dtype, op_name);
  if (block_table.dtype() != int32) {
    ink2_reject(op_name, "block_table must be int32");
  }
  const int64_t needed =
      (static_cast<int64_t>(committed_tokens) + rows + block_size - 1) /
      block_size;
  if (static_cast<int64_t>(block_table.size()) < needed) {
    ink2_reject(op_name, "block_table too short for committed_tokens + rows");
  }
  // When `splits == 1`, `ink2_paged_prefill_split_cuda` writes directly to
  // `out_attn` / `lse_out` and never dereferences `workspace`, and Stage 2
  // `ink2_paged_prefill_reduce_cuda` does not run.
  const int64_t min_ws_floats = (splits == 1)
      ? int64_t{1}
      : ink2_paged_prefill_workspace_floats(
            rows, splits, num_q_heads, head_size);
  if (workspace.dtype() != float32 ||
      static_cast<int64_t>(workspace.size()) < min_ws_floats) {
    ink2_reject(op_name, "workspace too small");
  }
  validate_inkling2_rel_bias_ex(
      rel_bias, rel_bias_w, rows, num_q_heads, rel_extent, op_name);
  validate_inkling2_gate_sink(
      gate, sink, rows, num_q_heads, head_size, op_name);
  validate_inkling2_tree_rows(tree_rows, rows, op_name);
}

// =============================================================================
// Primitive 1: Inkling2PagedAttentionCuda
// =============================================================================
class Inkling2PagedAttentionCuda final : public Primitive {
 public:
  Inkling2PagedAttentionCuda(
      Stream stream,
      float scale,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      int rel_extent,
      KvDtype kv_dtype,
      bool has_rel_bias,
      bool has_rel_bias_w,
      bool has_gate_sink,
      bool write_lse,
      bool has_score_scales,
      bool has_tree,
      int live_blocks_override,
      bool block_table_validated = false)
      : Primitive(stream),
        scale_(scale),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        rel_extent_(rel_extent),
        kv_dtype_(kv_dtype),
        has_rel_bias_(has_rel_bias),
        has_rel_bias_w_(has_rel_bias_w),
        has_gate_sink_(has_gate_sink),
        write_lse_(write_lse),
        has_score_scales_(has_score_scales),
        has_tree_(has_tree),
        live_blocks_override_(live_blocks_override),
        block_table_validated_(block_table_validated) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2PagedAttentionCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = 8 + (has_rel_bias_ ? 1 : 0) +
        (has_rel_bias_w_ ? 1 : 0) + (has_gate_sink_ ? 2 : 0) +
        (has_score_scales_ ? 1 : 0) + (has_tree_ ? 1 : 0);
    const size_t expected_out = write_lse_ ? 2 : 1;
    if (inputs.size() != expected_in || outputs.size() != expected_out) {
      throw std::runtime_error(
          "Inkling2PagedAttentionCuda: input/output count mismatch");
    }

    const array& q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& block_table = inputs[3];
    const array& seq_lens = inputs[4];
    const array& cu_seqlens_q = inputs[5];
    const array& k_scale = inputs[6];
    const array& v_scale = inputs[7];
    size_t next_idx = 8;
    const array* rel_bias = has_rel_bias_ ? &inputs[next_idx++] : nullptr;
    const array* rel_bias_w = has_rel_bias_w_ ? &inputs[next_idx++] : nullptr;
    const array* gate = has_gate_sink_ ? &inputs[next_idx++] : nullptr;
    const array* sink = has_gate_sink_ ? &inputs[next_idx++] : nullptr;
    const array* score_scales =
        has_score_scales_ ? &inputs[next_idx++] : nullptr;
    const array* tree_rows = has_tree_ ? &inputs[next_idx++] : nullptr;

    validate_inkling2_paged_attention_inputs(
        q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale,
        v_scale, rel_bias, rel_bias_w, gate, sink, score_scales, tree_rows,
        block_size_, num_q_heads_, num_kv_heads_, head_size_, sliding_window_,
        rel_extent_, kv_dtype_, "Inkling2PagedAttentionCuda::eval_gpu");
    const auto [gate_row_stride, sink_row_stride] =
        validate_inkling2_gate_sink(
            gate, sink, q.shape(0), num_q_heads_, head_size_,
            "Inkling2PagedAttentionCuda::eval_gpu");

    auto& encoder = cu::get_command_encoder(stream());

    const int num_seqs = static_cast<int>(seq_lens.shape(0));
    const int total_queries = static_cast<int>(q.shape(0));
    const int max_blocks_per_seq = static_cast<int>(block_table.shape(1));
    const int num_blocks = static_cast<int>(k_pool.shape(0));
    const int64_t max_seq_len_bound =
        static_cast<int64_t>(max_blocks_per_seq) * block_size_;

    std::vector<int32_t> host_seq_lens;
    std::vector<int32_t> host_cu;
    read_metadata_host<int32_t>(seq_lens, encoder, host_seq_lens);
    read_metadata_host<int32_t>(cu_seqlens_q, encoder, host_cu);

    int32_t max_context_len = 0;
    for (int i = 0; i < num_seqs; ++i) {
      const int32_t s = host_seq_lens[static_cast<size_t>(i)];
      if (s < 0 || static_cast<int64_t>(s) > max_seq_len_bound) {
        throw std::invalid_argument(
            "[runtime] Inkling2PagedAttentionCuda::eval_gpu: seq_lens out of range");
      }
      if (s > max_context_len) {
        max_context_len = s;
      }
    }
    if (!block_table_validated_ || ink2_verify_bt_d2h_enabled()) {
      verify_block_table_bounds_2d(
          block_table, host_seq_lens, block_size_, max_blocks_per_seq,
          num_blocks, encoder);
    }
    if (host_cu[0] != 0 ||
        host_cu[static_cast<size_t>(num_seqs)] != total_queries) {
      throw std::invalid_argument(
          "[runtime] Inkling2PagedAttentionCuda::eval_gpu: invalid cu_seqlens_q endpoints");
    }
    const bool is_int8_ktm = (kv_dtype_ == KvDtype::Int8);
    const int group = num_q_heads_ / num_kv_heads_;
    const bool tc_geometry_ok =
        (encoder.device().compute_capability_major() >= 8) &&
        (head_size_ == 128) &&
        (block_size_ == 32) &&
        (group == 3) &&
        (score_scales == nullptr);
    constexpr int32_t kTcMinQSpan = 4;

    int32_t all_active_seqs = 0;
    int32_t all_max_q_span = 0;
    int32_t all_max_active_blks = 0;
    int32_t tc_span_seqs = 0;
    int32_t scalar_max_active_len = 0;
    for (int i = 0; i < num_seqs; ++i) {
      const int32_t span =
          host_cu[static_cast<size_t>(i + 1)] - host_cu[static_cast<size_t>(i)];
      const int32_t s = host_seq_lens[static_cast<size_t>(i)];
      if (span < 0 || span > s) {
        throw std::invalid_argument(
            "[runtime] Inkling2PagedAttentionCuda::eval_gpu: invalid query span");
      }
      if (span == 0) {
        continue;
      }
      ++all_active_seqs;
      if (span > all_max_q_span) {
        all_max_q_span = span;
      }
      if (tc_geometry_ok) {
        if (span >= kTcMinQSpan) {
          ++tc_span_seqs;
        }
        const int32_t seq_committed = s - span;
        const int32_t first_blk =
            (sliding_window_ > 0 && seq_committed + 1 > sliding_window_)
                ? ((seq_committed + 1 - sliding_window_) / block_size_)
                : 0;
        const int32_t last_blk = (s + block_size_ - 1) / block_size_;
        const int32_t active_blks = std::max(0, last_blk - first_blk);
        if (active_blks > all_max_active_blks) {
          all_max_active_blks = active_blks;
        }
      }
      int32_t active = s;
      if (sliding_window_ > 0) {
        const int64_t swa_cap = has_tree_
            ? (static_cast<int64_t>(sliding_window_) + std::max(0, span - 1))
            : static_cast<int64_t>(sliding_window_);
        active = static_cast<int32_t>(std::min<int64_t>(s, swa_cap));
      }
      if (active > scalar_max_active_len) {
        scalar_max_active_len = active;
      }
    }
    if (max_context_len <= 0) {
      throw std::runtime_error(
          "Inkling2PagedAttentionCuda: max_context_len must be > 0");
    }

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    array* lse_out = nullptr;
    if (write_lse_) {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
      lse_out = &outputs[1];
    }

    const uint32_t rel_mode = (rel_extent_ <= 0 || rel_bias == nullptr)
        ? 0u
        : (rel_bias_w != nullptr ? 2u : 1u);
    const Ink2AttnExtra extra{
        has_gate_sink_ ? 1u : 0u,
        gate_row_stride,
        (gate != nullptr && gate->dtype() == float32) ? 1u : 0u,
        sink_row_stride,
        (sink != nullptr && sink->dtype() == float32) ? 1u : 0u,
        write_lse_ ? 1u : 0u,
        rel_mode,
        (rel_bias != nullptr && rel_bias->dtype() == float32) ? 1u : 0u};

    // Route all active lanes in the wave into a single varlen TC launch
    // whenever any lane already qualifies (`span >= kTcMinQSpan`) or on
    // long-context multi-lane tree waves (`active_ctx >= 4096`), eliminating
    // `mixed_batch` double launches (TC + scalar V2) and V2 workspace storms.
    // `ink2_paged_prefill_tc_cuda<..., IS_VARLEN=true>` handles `span >= 1`
    // cleanly with `min_q_span = 1`.
    const bool run_tc = tc_geometry_ok && (all_active_seqs > 0) &&
        ((tc_span_seqs > 0) ||
         (has_tree_ && all_active_seqs > 1 &&
          static_cast<int64_t>(all_max_active_blks) * block_size_ >= 4096));
    const bool run_scalar = !run_tc && (all_active_seqs > 0);
    const bool mixed_batch = false;
    const int32_t tc_active_seqs = run_tc ? all_active_seqs : 0;
    const int32_t tc_max_q_span = run_tc ? all_max_q_span : 0;
    const int32_t tc_max_active_blks = run_tc ? all_max_active_blks : 0;
    const int32_t tc_min_q_span = 1;
    const int32_t scalar_max_q_span = std::numeric_limits<int32_t>::max();

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        is_int8_ktm ? &k_scale : nullptr,
        is_int8_ktm ? &v_scale : nullptr);

    if (run_tc) {
      const int q_blocks_per_seq = (tc_max_q_span * group + 127) / 128;
      const int sm_count = ink2_cuda_sm_count(encoder.device().cuda_device());
      const int base_ctas =
          std::max(1, tc_active_seqs * q_blocks_per_seq * num_kv_heads_);
      int splits = 1;
      if (tc_max_active_blks <= 64) {
        if (tc_max_active_blks > 8 && base_ctas < sm_count) {
          const int wave_splits = (sm_count + base_ctas - 1) / base_ctas;
          splits = std::clamp(wave_splits, 1, std::max(1, tc_max_active_blks / 6));
        }
      } else {
        const int target_waves = (tc_max_active_blks >= 2000) ? 6 : 4;
        int wave_splits = (target_waves * sm_count + base_ctas - 1) / base_ctas;
        if (tc_max_active_blks >= 512) {
          const int single_lane_two_waves =
              2 * ((sm_count + num_kv_heads_ - 1) / num_kv_heads_);
          wave_splits = std::max(wave_splits, single_lane_two_waves);
        }
        const int max_useful = std::max(1, tc_max_active_blks / 4);
        splits = std::clamp(
            wave_splits, 1, std::min(kInk2VerifyMaxSplits, max_useful));
      }
      if (splits > 1) {
        const int64_t per_split_floats = static_cast<int64_t>(total_queries) *
            static_cast<int64_t>(num_q_heads_) *
            static_cast<int64_t>(head_size_ + 2);
        constexpr int64_t kMaxTcVarlenWsFloats = int64_t{64} << 20;
        if (per_split_floats <= 0 || per_split_floats > kMaxTcVarlenWsFloats) {
          splits = 1;
        } else {
          const int max_ws_splits = static_cast<int>(std::min<int64_t>(
              kInk2VerifyMaxSplits, kMaxTcVarlenWsFloats / per_split_floats));
          splits = std::clamp(splits, 1, std::max(1, max_ws_splits));
        }
      }

      std::optional<array> rel_bias_aligned;
      std::optional<array> rel_bias_w_aligned;
      const array* tc_rel_bias = rel_bias;
      const array* tc_rel_bias_w = rel_bias_w;
      if (rel_mode == 2u) {
        rel_bias_aligned =
            cu::ensure_row_contiguous_aligned<16>(*rel_bias, stream(), encoder);
        rel_bias_w_aligned = cu::ensure_row_contiguous_aligned<16>(
            *rel_bias_w, stream(), encoder);
        tc_rel_bias = &(*rel_bias_aligned);
        tc_rel_bias_w = &(*rel_bias_w_aligned);
      }

      const int64_t stats_offset = static_cast<int64_t>(total_queries) *
          static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(splits) *
          static_cast<int64_t>(head_size_);
      std::optional<array> tc_ws;
      if (splits > 1) {
        const int64_t ws_elems = stats_offset +
            static_cast<int64_t>(total_queries) *
                static_cast<int64_t>(num_q_heads_) *
                static_cast<int64_t>(splits) * 2;
        tc_ws.emplace(
            Shape{static_cast<int>(ws_elems)}, float32, nullptr,
            std::vector<array>{});
        tc_ws->set_data(cu::malloc_async(tc_ws->nbytes(), encoder));
        encoder.add_temporary(*tc_ws);
      }

      const bool is_local = (sliding_window_ > 0);
      const bool use_rel_w = (rel_mode == 2u);
      const bool tc_gate_sink = (splits == 1) && has_gate_sink_;
      const bool tc_want_lse = (splits == 1) && write_lse_;
      const char* tc_entry = ink2_tc_entry_name(
          is_int8_ktm, is_local, use_rel_w, tc_gate_sink, tc_want_lse,
          /*is_varlen=*/true);

      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      encoder.set_input_array(k_scale);
      encoder.set_input_array(v_scale);
      encoder.set_input_array(block_table);
      encoder.set_input_array(seq_lens);
      encoder.set_input_array(cu_seqlens_q);
      if (tc_rel_bias != nullptr) encoder.set_input_array(*tc_rel_bias);
      if (tc_rel_bias_w != nullptr) encoder.set_input_array(*tc_rel_bias_w);
      if (tree_rows != nullptr) encoder.set_input_array(*tree_rows);
      if (splits == 1) {
        if (gate != nullptr) encoder.set_input_array(*gate);
        if (sink != nullptr) encoder.set_input_array(*sink);
        encoder.set_output_array(outputs[0]);
        if (lse_out != nullptr) encoder.set_output_array(*lse_out);
      } else {
        encoder.set_output_array(*tc_ws);
      }

      auto tc_kernel =
          paged_attn_kernel(encoder.device(), is_int8_ktm, tc_entry);
      cu::KernelArgs tc_args;
      tc_args.append(q);
      tc_args.append(k_pool);
      tc_args.append(v_pool);
      tc_args.append(k_scale);
      tc_args.append(v_scale);
      tc_args.append(block_table);
      if (tc_rel_bias != nullptr) tc_args.append(*tc_rel_bias);
      else tc_args.append<CUdeviceptr>(0);
      if (tc_rel_bias_w != nullptr) tc_args.append(*tc_rel_bias_w);
      else tc_args.append<CUdeviceptr>(0);
      if (splits == 1 && gate != nullptr) tc_args.append(*gate);
      else tc_args.append<CUdeviceptr>(0);
      if (splits == 1 && sink != nullptr) tc_args.append(*sink);
      else tc_args.append<CUdeviceptr>(0);
      if (tc_ws.has_value()) tc_args.append(*tc_ws);
      else tc_args.append<CUdeviceptr>(0);
      tc_args.append(outputs[0]);
      if (splits == 1 && lse_out != nullptr) tc_args.append(*lse_out);
      else tc_args.append<CUdeviceptr>(0);
      tc_args.append<int64_t>(stats_offset);
      tc_args.append<int32_t>(0);
      tc_args.append<int32_t>(total_queries);
      tc_args.append<int32_t>(splits);
      tc_args.append<int32_t>(num_q_heads_);
      tc_args.append<int32_t>(num_kv_heads_);
      tc_args.append<int32_t>(sliding_window_);
      tc_args.append<int32_t>(rel_extent_);
      tc_args.append<float>(scale_);
      tc_args.append_ptr(&extra);
      tc_args.append(seq_lens);
      tc_args.append(cu_seqlens_q);
      tc_args.append<int32_t>(max_blocks_per_seq);
      tc_args.append<int32_t>(q_blocks_per_seq);
      tc_args.append<int32_t>(tc_min_q_span);
      if (tree_rows != nullptr) tc_args.append(*tree_rows);
      else tc_args.append<CUdeviceptr>(0);

      encoder.add_kernel_node_raw(
          tc_kernel,
          dim3(num_seqs * q_blocks_per_seq, num_kv_heads_, splits),
          dim3(256, 1, 1), {}, 0, tc_args.args());

      if (splits > 1) {
        encoder.set_input_array(*tc_ws);
        if (mixed_batch) encoder.set_input_array(cu_seqlens_q);
        if (gate != nullptr) encoder.set_input_array(*gate);
        if (sink != nullptr) encoder.set_input_array(*sink);
        encoder.set_output_array(outputs[0]);
        if (lse_out != nullptr) encoder.set_output_array(*lse_out);

        auto reduce_kernel = paged_attn_kernel(
            encoder.device(), is_int8_ktm, "ink2_paged_prefill_reduce_cuda");
        cu::KernelArgs reduce_args;
        reduce_args.append(*tc_ws);
        reduce_args.append(outputs[0]);
        if (lse_out != nullptr) reduce_args.append(*lse_out);
        else reduce_args.append<CUdeviceptr>(0);
        if (gate != nullptr) reduce_args.append(*gate);
        else reduce_args.append<CUdeviceptr>(0);
        if (sink != nullptr) reduce_args.append(*sink);
        else reduce_args.append<CUdeviceptr>(0);
        reduce_args.append<int64_t>(stats_offset);
        reduce_args.append<int32_t>(total_queries);
        reduce_args.append<int32_t>(splits);
        reduce_args.append<int32_t>(num_q_heads_);
        reduce_args.append_ptr(&extra);
        if (mixed_batch) reduce_args.append(cu_seqlens_q);
        else reduce_args.append<CUdeviceptr>(0);
        reduce_args.append<int32_t>(mixed_batch ? num_seqs : 0);
        reduce_args.append<int32_t>(tc_min_q_span);

        encoder.add_kernel_node_raw(
            reduce_kernel, dim3(total_queries, num_q_heads_, 1),
            dim3(kInk2AttnThreads, 1, 1), {}, 0, reduce_args.args());
      }
    }

    if (!run_scalar) {
      return;
    }

    const bool use_v1 = (scalar_max_active_len <= kInk2PartitionSize);

    if (use_v1) {
      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      encoder.set_input_array(k_scale);
      encoder.set_input_array(v_scale);
      encoder.set_input_array(block_table);
      encoder.set_input_array(seq_lens);
      encoder.set_input_array(cu_seqlens_q);
      if (rel_bias != nullptr) encoder.set_input_array(*rel_bias);
      if (rel_bias_w != nullptr) encoder.set_input_array(*rel_bias_w);
      if (score_scales != nullptr) encoder.set_input_array(*score_scales);
      if (gate != nullptr) encoder.set_input_array(*gate);
      if (sink != nullptr) encoder.set_input_array(*sink);
      if (tree_rows != nullptr) encoder.set_input_array(*tree_rows);
      encoder.set_output_array(outputs[0]);
      if (lse_out != nullptr) encoder.set_output_array(*lse_out);

      auto kernel = paged_attn_kernel(
          encoder.device(), is_int8_ktm,
          ink2_stage1_entry_name(is_int8_ktm, /*is_v2=*/false, has_tree_));
      cu::KernelArgs args;
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      if (lse_out != nullptr) args.append(*lse_out);
      else args.append<CUdeviceptr>(0);
      args.append(q);
      args.append(k_pool);
      args.append(v_pool);
      args.append(k_scale);
      args.append(v_scale);
      args.append(block_table);
      args.append(seq_lens);
      args.append(cu_seqlens_q);
      if (rel_bias != nullptr) args.append(*rel_bias);
      else args.append<CUdeviceptr>(0);
      if (rel_bias_w != nullptr) args.append(*rel_bias_w);
      else args.append<CUdeviceptr>(0);
      if (score_scales != nullptr) args.append(*score_scales);
      else args.append<CUdeviceptr>(0);
      if (gate != nullptr) args.append(*gate);
      else args.append<CUdeviceptr>(0);
      if (sink != nullptr) args.append(*sink);
      else args.append<CUdeviceptr>(0);
      if (tree_rows != nullptr) args.append(*tree_rows);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(num_seqs);
      args.append<int32_t>(num_q_heads_);
      args.append<int32_t>(num_kv_heads_);
      args.append<int32_t>(block_size_);
      args.append<int32_t>(max_blocks_per_seq);
      args.append<int32_t>(1);
      args.append<int32_t>(sliding_window_);
      args.append<int32_t>(rel_extent_);
      args.append<float>(scale_);
      args.append_ptr(&extra);
      args.append<int32_t>(scalar_max_q_span);

      encoder.add_kernel_node_raw(
          kernel, dim3(total_queries, num_q_heads_, 1),
          dim3(kInk2AttnThreads, 1, 1), {}, 0, args.args());
      return;
    }

    const int max_num_partitions =
        (scalar_max_active_len + kInk2PartitionSize - 1) / kInk2PartitionSize;
    if (max_num_partitions > 65535) {
      throw std::runtime_error(
          "Inkling2PagedAttentionCuda: max_num_partitions exceeds CUDA grid.z limit (65535)");
    }

    // Tile single-sequence non-tree V2 queries so scratch buffers stay bounded
    // at <= kInk2VarlenWorkspaceRows row-partitions even at 1M+ context (mirroring Metal).
    const bool can_tile = (num_seqs == 1) && !has_tree_;
    const int tile_rows = can_tile
        ? static_cast<int>(std::clamp<int64_t>(
              kInk2VarlenWorkspaceRows / static_cast<int64_t>(max_num_partitions),
              1,
              total_queries))
        : total_queries;
    const int num_tiles = (total_queries + tile_rows - 1) / tile_rows;
    const bool tiled = can_tile && (num_tiles > 1);

    const int64_t exp_sums_elems = static_cast<int64_t>(tile_rows) *
        static_cast<int64_t>(num_q_heads_) *
        static_cast<int64_t>(max_num_partitions);
    const int64_t tmp_out_elems =
        exp_sums_elems * static_cast<int64_t>(head_size_);
    if (exp_sums_elems > std::numeric_limits<int>::max() ||
        tmp_out_elems > std::numeric_limits<int>::max()) {
      throw std::runtime_error(
          "Inkling2PagedAttentionCuda: V2 workspace size exceeds INT_MAX");
    }

    array exp_sums(
        Shape{static_cast<int>(exp_sums_elems)}, float32, nullptr, {});
    exp_sums.set_data(cu::malloc_async(exp_sums.nbytes(), encoder));
    encoder.add_temporary(exp_sums);

    array max_logits(
        Shape{static_cast<int>(exp_sums_elems)}, float32, nullptr, {});
    max_logits.set_data(cu::malloc_async(max_logits.nbytes(), encoder));
    encoder.add_temporary(max_logits);

    array tmp_out(
        Shape{static_cast<int>(tmp_out_elems)}, float32, nullptr, {});
    tmp_out.set_data(cu::malloc_async(tmp_out.nbytes(), encoder));
    encoder.add_temporary(tmp_out);

    std::optional<array> tile_meta;
    if (tiled) {
      std::vector<int32_t> host_meta(static_cast<size_t>(num_tiles) * 3u);
      for (int t = 0; t < num_tiles; ++t) {
        const int first = t * tile_rows;
        const int end = std::min(total_queries, first + tile_rows);
        host_meta[static_cast<size_t>(t) * 3u + 0u] =
            max_context_len - (total_queries - end);
        host_meta[static_cast<size_t>(t) * 3u + 1u] = 0;
        host_meta[static_cast<size_t>(t) * 3u + 2u] = end - first;
      }
      tile_meta.emplace(host_meta.data(), Shape{3 * num_tiles}, int32);
      encoder.add_temporary(*tile_meta);
    }

    Ink2AttnExtra stage1_extra = extra;
    stage1_extra.has_gate_sink = 0u;
    stage1_extra.write_lse = 0u;

    auto stage1_kernel = paged_attn_kernel(
        encoder.device(), is_int8_ktm,
        ink2_stage1_entry_name(is_int8_ktm, /*is_v2=*/true, has_tree_));
    auto stage2_kernel = paged_attn_kernel(
        encoder.device(), is_int8_ktm, "ink2_paged_attention_v2_reduce_cuda");

    const int64_t q_row_bytes = static_cast<int64_t>(num_q_heads_) *
        static_cast<int64_t>(head_size_) * static_cast<int64_t>(q.itemsize());
    const int64_t out_row_bytes = static_cast<int64_t>(num_q_heads_) *
        static_cast<int64_t>(head_size_) *
        static_cast<int64_t>(outputs[0].itemsize());
    const int64_t lse_row_bytes =
        static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(sizeof(float));
    const int64_t rel_cols =
        (extra.rel_mode == 2u) ? int64_t{16} : static_cast<int64_t>(rel_extent_);
    const int64_t bias_row_bytes = (rel_bias != nullptr && rel_extent_ > 0)
        ? (static_cast<int64_t>(num_q_heads_) * rel_cols *
           static_cast<int64_t>(rel_bias->itemsize()))
        : int64_t{0};
    const int64_t ss_row_bytes =
        static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(sizeof(float));
    const int64_t gate_row_bytes = (extra.has_gate_sink != 0u && gate != nullptr)
        ? (static_cast<int64_t>(extra.gate_row_stride) *
           static_cast<int64_t>(gate->itemsize()))
        : int64_t{0};
    const int64_t sink_row_bytes = (extra.has_gate_sink != 0u && sink != nullptr)
        ? (static_cast<int64_t>(extra.sink_row_stride) *
           static_cast<int64_t>(sink->itemsize()))
        : int64_t{0};

    for (int t = 0; t < num_tiles; ++t) {
      const int first = t * tile_rows;
      const int rows = std::min(tile_rows, total_queries - first);
      const int64_t q_off = static_cast<int64_t>(first) * q_row_bytes;
      const int64_t out_off = static_cast<int64_t>(first) * out_row_bytes;
      const int64_t lse_off = static_cast<int64_t>(first) * lse_row_bytes;
      const int64_t bias_off = static_cast<int64_t>(first) * bias_row_bytes;
      const int64_t ss_off = static_cast<int64_t>(first) * ss_row_bytes;
      const int64_t gate_off = static_cast<int64_t>(first) * gate_row_bytes;
      const int64_t sink_off = static_cast<int64_t>(first) * sink_row_bytes;
      const array& seq_arr = tiled ? *tile_meta : seq_lens;
      const int64_t seq_off = tiled ? static_cast<int64_t>(t) * 12 : int64_t{0};
      const array& cu_arr = tiled ? *tile_meta : cu_seqlens_q;
      const int64_t cu_off = tiled ? static_cast<int64_t>(t) * 12 + 4 : int64_t{0};

      // Stage 1: partitioned attention into FP32 scratch buffers.
      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      encoder.set_input_array(k_scale);
      encoder.set_input_array(v_scale);
      encoder.set_input_array(block_table);
      encoder.set_input_array(seq_arr);
      if (!tiled) {
        encoder.set_input_array(cu_arr);
      }
      if (rel_bias != nullptr) encoder.set_input_array(*rel_bias);
      if (rel_bias_w != nullptr) encoder.set_input_array(*rel_bias_w);
      if (score_scales != nullptr) encoder.set_input_array(*score_scales);
      if (tree_rows != nullptr) encoder.set_input_array(*tree_rows);
      encoder.set_output_array(exp_sums);
      encoder.set_output_array(max_logits);
      encoder.set_output_array(tmp_out);

      cu::KernelArgs stage1_args;
      stage1_args.append(exp_sums);
      stage1_args.append(max_logits);
      stage1_args.append(tmp_out);
      stage1_args.append<CUdeviceptr>(0);
      stage1_args.append<CUdeviceptr>(0);
      stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(q, q_off));
      stage1_args.append(k_pool);
      stage1_args.append(v_pool);
      stage1_args.append(k_scale);
      stage1_args.append(v_scale);
      stage1_args.append(block_table);
      stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(seq_arr, seq_off));
      stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(cu_arr, cu_off));
      if (rel_bias != nullptr) {
        stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(*rel_bias, bias_off));
      } else {
        stage1_args.append<CUdeviceptr>(0);
      }
      if (rel_bias_w != nullptr) stage1_args.append(*rel_bias_w);
      else stage1_args.append<CUdeviceptr>(0);
      if (score_scales != nullptr) {
        stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(*score_scales, ss_off));
      } else {
        stage1_args.append<CUdeviceptr>(0);
      }
      stage1_args.append<CUdeviceptr>(0);
      stage1_args.append<CUdeviceptr>(0);
      if (tree_rows != nullptr) stage1_args.append(*tree_rows);
      else stage1_args.append<CUdeviceptr>(0);
      stage1_args.append<int32_t>(num_seqs);
      stage1_args.append<int32_t>(num_q_heads_);
      stage1_args.append<int32_t>(num_kv_heads_);
      stage1_args.append<int32_t>(block_size_);
      stage1_args.append<int32_t>(max_blocks_per_seq);
      stage1_args.append<int32_t>(max_num_partitions);
      stage1_args.append<int32_t>(sliding_window_);
      stage1_args.append<int32_t>(rel_extent_);
      stage1_args.append<float>(scale_);
      stage1_args.append_ptr(&stage1_extra);
      stage1_args.append<int32_t>(scalar_max_q_span);

      encoder.add_kernel_node_raw(
          stage1_kernel, dim3(rows, num_q_heads_, max_num_partitions),
          dim3(kInk2AttnThreads, 1, 1), {}, 0, stage1_args.args());

      // Stage 2: FP32 partition reduction -> BF16 out (+ gate/sink) + optional LSE.
      // Register scratch buffers with set_output_array (not set_input_array) so
      // CUDA-graph node_map_ advances to Stage 2, enforcing WAR before tile t+1
      // Stage 1 reuses exp_sums / max_logits / tmp_out.
      encoder.set_output_array(exp_sums);
      encoder.set_output_array(max_logits);
      encoder.set_output_array(tmp_out);
      encoder.set_input_array(seq_arr);
      if (!tiled) {
        encoder.set_input_array(cu_arr);
      }
      if (gate != nullptr) encoder.set_input_array(*gate);
      if (sink != nullptr) encoder.set_input_array(*sink);
      encoder.set_output_array(outputs[0]);
      if (lse_out != nullptr) encoder.set_output_array(*lse_out);

      cu::KernelArgs stage2_args;
      stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(outputs[0], out_off));
      if (lse_out != nullptr) {
        stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(*lse_out, lse_off));
      } else {
        stage2_args.append<CUdeviceptr>(0);
      }
      stage2_args.append(exp_sums);
      stage2_args.append(max_logits);
      stage2_args.append(tmp_out);
      stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(seq_arr, seq_off));
      stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(cu_arr, cu_off));
      if (gate != nullptr) {
        stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(*gate, gate_off));
      } else {
        stage2_args.append<CUdeviceptr>(0);
      }
      if (sink != nullptr) {
        stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(*sink, sink_off));
      } else {
        stage2_args.append<CUdeviceptr>(0);
      }
      stage2_args.append<int32_t>(num_seqs);
      stage2_args.append<int32_t>(num_q_heads_);
      stage2_args.append<int32_t>(max_num_partitions);
      stage2_args.append_ptr(&extra);
      stage2_args.append<int32_t>(scalar_max_q_span);

      encoder.add_kernel_node_raw(
          stage2_kernel, dim3(rows, num_q_heads_, 1),
          dim3(kInk2AttnThreads, 1, 1), {}, 0, stage2_args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Inkling2PagedAttentionCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q = inputs[0];
    if (write_lse_) {
      return {Shape{q.shape(0), num_q_heads_, head_size_},
              Shape{q.shape(0), num_q_heads_}};
    }
    return {Shape{q.shape(0), num_q_heads_, head_size_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2PagedAttentionCuda*>(&other);
    return rhs && scale_ == rhs->scale_ && block_size_ == rhs->block_size_ &&
        num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ &&
        rel_extent_ == rhs->rel_extent_ && kv_dtype_ == rhs->kv_dtype_ &&
        has_rel_bias_ == rhs->has_rel_bias_ &&
        has_rel_bias_w_ == rhs->has_rel_bias_w_ &&
        has_gate_sink_ == rhs->has_gate_sink_ &&
        write_lse_ == rhs->write_lse_ &&
        has_score_scales_ == rhs->has_score_scales_ &&
        has_tree_ == rhs->has_tree_ &&
        live_blocks_override_ == rhs->live_blocks_override_ &&
        block_table_validated_ == rhs->block_table_validated_;
  }

  DEFINE_NAME(Inkling2PagedAttentionCuda);

 private:
  float scale_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  int rel_extent_;
  KvDtype kv_dtype_;
  bool has_rel_bias_;
  bool has_rel_bias_w_;
  bool has_gate_sink_;
  bool write_lse_;
  bool has_score_scales_;
  bool has_tree_;
  int live_blocks_override_;
  bool block_table_validated_;
};

// =============================================================================
// Primitive 2: Inkling2PagedPrefillAttentionCuda
// =============================================================================
class Inkling2PagedPrefillAttentionCuda final : public Primitive {
 public:
  Inkling2PagedPrefillAttentionCuda(
      Stream stream,
      int committed_tokens,
      int rows,
      int splits,
      int max_splits,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      int rel_extent,
      KvDtype kv_dtype,
      bool int8_queries,
      float scale,
      bool has_rel_bias,
      bool has_rel_bias_w,
      bool has_gate_sink,
      bool write_lse,
      bool has_tree,
      int live_blocks_override,
      bool block_table_validated = false)
      : Primitive(stream),
        committed_tokens_(committed_tokens),
        rows_(rows),
        splits_(splits),
        max_splits_(max_splits),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        rel_extent_(rel_extent),
        kv_dtype_(kv_dtype),
        int8_queries_(int8_queries),
        scale_(scale),
        has_rel_bias_(has_rel_bias),
        has_rel_bias_w_(has_rel_bias_w),
        has_gate_sink_(has_gate_sink),
        write_lse_(write_lse),
        has_tree_(has_tree),
        live_blocks_override_(live_blocks_override),
        block_table_validated_(block_table_validated) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2PagedPrefillAttentionCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = 7 + (has_rel_bias_ ? 1 : 0) +
        (has_rel_bias_w_ ? 1 : 0) + (has_gate_sink_ ? 2 : 0) +
        (has_tree_ ? 1 : 0);
    const size_t expected_out = write_lse_ ? 3 : 2;
    if (inputs.size() != expected_in || outputs.size() != expected_out) {
      throw std::runtime_error(
          "Inkling2PagedPrefillAttentionCuda: input/output count mismatch");
    }

    const array& q_staged = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& k_scale = inputs[3];
    const array& v_scale = inputs[4];
    const array& block_table = inputs[5];
    const array& workspace = inputs[6];
    size_t next_idx = 7;
    const array* rel_bias = has_rel_bias_ ? &inputs[next_idx++] : nullptr;
    const array* rel_bias_w = has_rel_bias_w_ ? &inputs[next_idx++] : nullptr;
    const array* gate = has_gate_sink_ ? &inputs[next_idx++] : nullptr;
    const array* sink = has_gate_sink_ ? &inputs[next_idx++] : nullptr;
    const array* tree_rows = has_tree_ ? &inputs[next_idx++] : nullptr;

    validate_inkling2_paged_prefill_inputs(
        q_staged, k_pool, v_pool, k_scale, v_scale, block_table, workspace,
        rel_bias, rel_bias_w, gate, sink, tree_rows, committed_tokens_, rows_,
        splits_, max_splits_, block_size_, num_q_heads_, num_kv_heads_,
        head_size_, sliding_window_, rel_extent_, kv_dtype_, int8_queries_,
        "Inkling2PagedPrefillAttentionCuda::eval_gpu");
    const auto [gate_row_stride, sink_row_stride] =
        validate_inkling2_gate_sink(
            gate, sink, rows_, num_q_heads_, head_size_,
            "Inkling2PagedPrefillAttentionCuda::eval_gpu");

    auto& encoder = cu::get_command_encoder(stream());

    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));
    const int64_t used =
        (static_cast<int64_t>(committed_tokens_) + rows_ + block_size_ - 1) /
        block_size_;
    if (!block_table_validated_ || ink2_verify_bt_d2h_enabled()) {
      verify_block_table_bounds_1d(block_table, used, num_blocks, encoder);
    }

    array& out_attn = outputs[0];
    out_attn.set_data(cu::malloc_async(out_attn.nbytes(), encoder));
    array* lse_out = nullptr;
    size_t ws_idx = 1;
    if (write_lse_) {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
      lse_out = &outputs[1];
      ws_idx = 2;
    }
    array& out_ws = outputs[ws_idx];
    out_ws.copy_shared_buffer(workspace);

    const uint32_t rel_mode = (rel_extent_ <= 0 || rel_bias == nullptr)
        ? 0u
        : (rel_bias_w != nullptr ? 2u : 1u);
    const Ink2AttnExtra extra{
        has_gate_sink_ ? 1u : 0u,
        gate_row_stride,
        (gate != nullptr && gate->dtype() == float32) ? 1u : 0u,
        sink_row_stride,
        (sink != nullptr && sink->dtype() == float32) ? 1u : 0u,
        write_lse_ ? 1u : 0u,
        rel_mode,
        (rel_bias != nullptr && rel_bias->dtype() == float32) ? 1u : 0u};

    const bool is_int8_ktm = (kv_dtype_ == KvDtype::Int8);
    const int group = num_q_heads_ / num_kv_heads_;
    const int64_t stats_offset = static_cast<int64_t>(rows_) *
        static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(splits_) *
        static_cast<int64_t>(head_size_);

    const bool use_tc_prefill =
        (encoder.device().compute_capability_major() >= 8) &&
        (rows_ >= 4) &&
        (head_size_ == 128) &&
        (block_size_ == 32) &&
        (group == 3) &&
        !int8_queries_;

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        is_int8_ktm ? &k_scale : nullptr,
        is_int8_ktm ? &v_scale : nullptr);

    if (use_tc_prefill) {
      std::optional<array> rel_bias_aligned;
      std::optional<array> rel_bias_w_aligned;
      const array* tc_rel_bias = rel_bias;
      const array* tc_rel_bias_w = rel_bias_w;
      if (rel_mode == 2u) {
        rel_bias_aligned =
            cu::ensure_row_contiguous_aligned<16>(*rel_bias, stream(), encoder);
        rel_bias_w_aligned = cu::ensure_row_contiguous_aligned<16>(
            *rel_bias_w, stream(), encoder);
        tc_rel_bias = &(*rel_bias_aligned);
        tc_rel_bias_w = &(*rel_bias_w_aligned);
      }

      const bool is_local = (sliding_window_ > 0);
      const bool use_rel_w = (rel_mode == 2u);
      const bool tc_gate_sink = (splits_ == 1) && has_gate_sink_;
      const bool tc_want_lse = (splits_ == 1) && write_lse_;
      const char* tc_entry = ink2_tc_entry_name(
          is_int8_ktm, is_local, use_rel_w, tc_gate_sink, tc_want_lse,
          /*is_varlen=*/false);

      encoder.set_input_array(q_staged);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      encoder.set_input_array(k_scale);
      encoder.set_input_array(v_scale);
      encoder.set_input_array(block_table);
      if (tc_rel_bias != nullptr) encoder.set_input_array(*tc_rel_bias);
      if (tc_rel_bias_w != nullptr) encoder.set_input_array(*tc_rel_bias_w);
      if (tree_rows != nullptr) encoder.set_input_array(*tree_rows);
      if (splits_ == 1) {
        if (gate != nullptr) encoder.set_input_array(*gate);
        if (sink != nullptr) encoder.set_input_array(*sink);
        encoder.set_output_array(out_attn);
        if (lse_out != nullptr) encoder.set_output_array(*lse_out);
      }
      // Never call set_input_array(workspace): out_ws aliases workspace.
      encoder.set_output_array(out_ws);

      const int total_pairs = rows_ * group;
      const int num_q_blocks = (total_pairs + 127) / 128;

      auto tc_kernel =
          paged_attn_kernel(encoder.device(), is_int8_ktm, tc_entry);
      cu::KernelArgs tc_args;
      tc_args.append(q_staged);
      tc_args.append(k_pool);
      tc_args.append(v_pool);
      tc_args.append(k_scale);
      tc_args.append(v_scale);
      tc_args.append(block_table);
      if (tc_rel_bias != nullptr) tc_args.append(*tc_rel_bias);
      else tc_args.append<CUdeviceptr>(0);
      if (tc_rel_bias_w != nullptr) tc_args.append(*tc_rel_bias_w);
      else tc_args.append<CUdeviceptr>(0);
      if (splits_ == 1 && gate != nullptr) tc_args.append(*gate);
      else tc_args.append<CUdeviceptr>(0);
      if (splits_ == 1 && sink != nullptr) tc_args.append(*sink);
      else tc_args.append<CUdeviceptr>(0);
      tc_args.append(out_ws);
      tc_args.append(out_attn);
      if (splits_ == 1 && lse_out != nullptr) tc_args.append(*lse_out);
      else tc_args.append<CUdeviceptr>(0);
      tc_args.append<int64_t>(stats_offset);
      tc_args.append<int32_t>(committed_tokens_);
      tc_args.append<int32_t>(rows_);
      tc_args.append<int32_t>(splits_);
      tc_args.append<int32_t>(num_q_heads_);
      tc_args.append<int32_t>(num_kv_heads_);
      tc_args.append<int32_t>(sliding_window_);
      tc_args.append<int32_t>(rel_extent_);
      tc_args.append<float>(scale_);
      tc_args.append_ptr(&extra);
      tc_args.append<CUdeviceptr>(0);
      tc_args.append<CUdeviceptr>(0);
      tc_args.append<int32_t>(0);
      tc_args.append<int32_t>(num_q_blocks);
      tc_args.append<int32_t>(1);
      if (tree_rows != nullptr) tc_args.append(*tree_rows);
      else tc_args.append<CUdeviceptr>(0);

      encoder.add_kernel_node_raw(
          tc_kernel, dim3(num_q_blocks, num_kv_heads_, splits_),
          dim3(256, 1, 1), {}, 0, tc_args.args());
    } else {
      static constexpr const char* kSplitEntries[2][2][2] = {
          {{"ink2_paged_prefill_split_cuda<false,false,false>",
            "ink2_paged_prefill_split_cuda<false,false,true>"},
           {nullptr, nullptr}},
          {{"ink2_paged_prefill_split_cuda<true,false,false>",
            "ink2_paged_prefill_split_cuda<true,false,true>"},
           {"ink2_paged_prefill_split_cuda<true,true,false>",
            "ink2_paged_prefill_split_cuda<true,true,true>"}},
      };
      const char* split_entry =
          kSplitEntries[is_int8_ktm ? 1 : 0][int8_queries_ ? 1 : 0]
                       [has_tree_ ? 1 : 0];

      const int num_fused = rows_ * group;
      const int num_fused_tiles = (num_fused + 7) / 8;
      const uint32_t elem_bytes = is_int8_ktm ? 1u : 2u;
      const uint32_t v_stride = is_int8_ktm ? 132u : 130u;
      const uint32_t smem_bytes =
          static_cast<uint32_t>(block_size_) * v_stride * elem_bytes;

      // Stage 1: Split kernel (writes directly to out_attn/lse_out when splits == 1).
      encoder.set_input_array(q_staged);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      encoder.set_input_array(k_scale);
      encoder.set_input_array(v_scale);
      encoder.set_input_array(block_table);
      if (rel_bias != nullptr) encoder.set_input_array(*rel_bias);
      if (rel_bias_w != nullptr) encoder.set_input_array(*rel_bias_w);
      if (tree_rows != nullptr) encoder.set_input_array(*tree_rows);
      if (splits_ == 1) {
        if (gate != nullptr) encoder.set_input_array(*gate);
        if (sink != nullptr) encoder.set_input_array(*sink);
        encoder.set_output_array(out_attn);
        if (lse_out != nullptr) encoder.set_output_array(*lse_out);
      }
      // Never call set_input_array(workspace): out_ws aliases workspace.
      encoder.set_output_array(out_ws);

      auto split_kernel =
          paged_attn_kernel(encoder.device(), is_int8_ktm, split_entry);
      cu::KernelArgs split_args;
      split_args.append(q_staged);
      split_args.append(k_pool);
      split_args.append(v_pool);
      split_args.append(k_scale);
      split_args.append(v_scale);
      split_args.append(block_table);
      if (rel_bias != nullptr) split_args.append(*rel_bias);
      else split_args.append<CUdeviceptr>(0);
      if (rel_bias_w != nullptr) split_args.append(*rel_bias_w);
      else split_args.append<CUdeviceptr>(0);
      if (splits_ == 1 && gate != nullptr) split_args.append(*gate);
      else split_args.append<CUdeviceptr>(0);
      if (splits_ == 1 && sink != nullptr) split_args.append(*sink);
      else split_args.append<CUdeviceptr>(0);
      if (tree_rows != nullptr) split_args.append(*tree_rows);
      else split_args.append<CUdeviceptr>(0);
      split_args.append(out_ws);
      split_args.append(out_attn);
      if (splits_ == 1 && lse_out != nullptr) split_args.append(*lse_out);
      else split_args.append<CUdeviceptr>(0);
      split_args.append<int64_t>(stats_offset);
      split_args.append<int32_t>(committed_tokens_);
      split_args.append<int32_t>(rows_);
      split_args.append<int32_t>(splits_);
      split_args.append<int32_t>(block_size_);
      split_args.append<int32_t>(num_q_heads_);
      split_args.append<int32_t>(num_kv_heads_);
      split_args.append<int32_t>(sliding_window_);
      split_args.append<int32_t>(rel_extent_);
      split_args.append<float>(scale_);
      split_args.append_ptr(&extra);

      encoder.add_kernel_node_raw(
          split_kernel, dim3(num_fused_tiles, num_kv_heads_, splits_),
          dim3(kInk2AttnThreads, 1, 1), {}, smem_bytes, split_args.args());
    }

    if (splits_ > 1) {
      // Stage 2: Reduce splits from out_ws into BF16 out_attn (+ gate/sink) + LSE.
      // Use set_output_array (not set_input_array) on out_ws so CommandEncoder
      // advances node_map_[ws_buf] to Stage 2, preventing a CUDA-graph WAR race
      // if a subsequent prefill call reuses out_ws in the same graph.
      encoder.set_output_array(out_ws);
      if (gate != nullptr) encoder.set_input_array(*gate);
      if (sink != nullptr) encoder.set_input_array(*sink);
      encoder.set_output_array(out_attn);
      if (lse_out != nullptr) encoder.set_output_array(*lse_out);

      auto reduce_kernel = paged_attn_kernel(
          encoder.device(), is_int8_ktm, "ink2_paged_prefill_reduce_cuda");
      cu::KernelArgs reduce_args;
      reduce_args.append(out_ws);
      reduce_args.append(out_attn);
      if (lse_out != nullptr) reduce_args.append(*lse_out);
      else reduce_args.append<CUdeviceptr>(0);
      if (gate != nullptr) reduce_args.append(*gate);
      else reduce_args.append<CUdeviceptr>(0);
      if (sink != nullptr) reduce_args.append(*sink);
      else reduce_args.append<CUdeviceptr>(0);
      reduce_args.append<int64_t>(stats_offset);
      reduce_args.append<int32_t>(rows_);
      reduce_args.append<int32_t>(splits_);
      reduce_args.append<int32_t>(num_q_heads_);
      reduce_args.append_ptr(&extra);
      reduce_args.append<CUdeviceptr>(0);
      reduce_args.append<int32_t>(0);
      reduce_args.append<int32_t>(1);

      encoder.add_kernel_node_raw(
          reduce_kernel, dim3(rows_, num_q_heads_, 1),
          dim3(kInk2AttnThreads, 1, 1), {}, 0, reduce_args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2PagedPrefillAttentionCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (write_lse_) {
      return {Shape{rows_, num_q_heads_, head_size_},
              Shape{rows_, num_q_heads_},
              inputs[6].shape()};
    }
    return {Shape{rows_, num_q_heads_, head_size_}, inputs[6].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Inkling2PagedPrefillAttentionCuda*>(&other);
    return rhs && committed_tokens_ == rhs->committed_tokens_ &&
        rows_ == rhs->rows_ && splits_ == rhs->splits_ &&
        max_splits_ == rhs->max_splits_ && block_size_ == rhs->block_size_ &&
        num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ &&
        rel_extent_ == rhs->rel_extent_ && kv_dtype_ == rhs->kv_dtype_ &&
        int8_queries_ == rhs->int8_queries_ && scale_ == rhs->scale_ &&
        has_rel_bias_ == rhs->has_rel_bias_ &&
        has_rel_bias_w_ == rhs->has_rel_bias_w_ &&
        has_gate_sink_ == rhs->has_gate_sink_ &&
        write_lse_ == rhs->write_lse_ && has_tree_ == rhs->has_tree_ &&
        live_blocks_override_ == rhs->live_blocks_override_ &&
        block_table_validated_ == rhs->block_table_validated_;
  }

  DEFINE_NAME(Inkling2PagedPrefillAttentionCuda);

 private:
  int committed_tokens_;
  int rows_;
  int splits_;
  int max_splits_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  int rel_extent_;
  KvDtype kv_dtype_;
  bool int8_queries_;
  float scale_;
  bool has_rel_bias_;
  bool has_rel_bias_w_;
  bool has_gate_sink_;
  bool write_lse_;
  bool has_tree_;
  int live_blocks_override_;
  bool block_table_validated_;
};

std::vector<array> inkling2_paged_attention_cuda_impl(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    const std::optional<array>& rel_bias,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    Stream s,
    const std::optional<array>& score_scales,
    const std::optional<array>& rel_bias_w,
    const std::optional<array>& gate,
    const std::optional<array>& sink,
    bool write_lse,
    const std::optional<array>& tree_rows,
    int live_blocks_override,
    bool block_table_validated = false) {
  const int rows = q.shape(0);
  std::optional<array> gate_prep = gate
      ? std::optional<array>(
            prepare_inkling2_gate_input(*gate, rows, num_q_heads, head_size, s))
      : std::nullopt;
  std::optional<array> sink_prep = sink
      ? std::optional<array>(
            prepare_inkling2_sink_input(*sink, rows, num_q_heads, s))
      : std::nullopt;
  std::optional<array> tree_prep;
  if (tree_rows) {
    tree_prep = tree_rows->flags().row_contiguous
        ? *tree_rows
        : contiguous(*tree_rows, false, s);
  }
  const array* rel_ptr = rel_bias ? &(*rel_bias) : nullptr;
  const array* rel_w_ptr = rel_bias_w ? &(*rel_bias_w) : nullptr;
  const array* gate_ptr = gate_prep ? &(*gate_prep) : nullptr;
  const array* sink_ptr = sink_prep ? &(*sink_prep) : nullptr;
  const array* ss_ptr = score_scales ? &(*score_scales) : nullptr;
  const array* tree_ptr = tree_prep ? &(*tree_prep) : nullptr;
  validate_inkling2_paged_attention_inputs(
      q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale, v_scale,
      rel_ptr, rel_w_ptr, gate_ptr, sink_ptr, ss_ptr, tree_ptr, block_size,
      num_q_heads, num_kv_heads, head_size, sliding_window, rel_extent,
      kv_dtype, "inkling2_paged_attention_cuda");

  std::vector<array> inputs = {
      q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale, v_scale};
  if (rel_bias) inputs.push_back(*rel_bias);
  if (rel_bias_w) inputs.push_back(*rel_bias_w);
  if (gate_prep && sink_prep) {
    inputs.push_back(*gate_prep);
    inputs.push_back(*sink_prep);
  }
  if (score_scales) inputs.push_back(*score_scales);
  if (tree_prep) inputs.push_back(*tree_prep);

  const bool has_gate_sink = gate_prep.has_value() && sink_prep.has_value();
  auto prim = std::make_shared<Inkling2PagedAttentionCuda>(
      s, scale, block_size, num_q_heads, num_kv_heads, head_size,
      sliding_window, rel_extent, kv_dtype, rel_bias.has_value(),
      rel_bias_w.has_value(), has_gate_sink, write_lse,
      score_scales.has_value(), tree_prep.has_value(), live_blocks_override,
      block_table_validated);
  std::vector<Shape> out_shapes = {Shape{rows, num_q_heads, head_size}};
  std::vector<Dtype> out_dtypes = {bfloat16};
  if (write_lse) {
    out_shapes.push_back(Shape{rows, num_q_heads});
    out_dtypes.push_back(float32);
  }
  return array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes), std::move(prim),
      std::move(inputs));
}

std::vector<array> inkling2_paged_prefill_attention_cuda_impl(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& block_table,
    const array& workspace,
    const std::optional<array>& rel_bias,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    KvDtype kv_dtype,
    bool int8_queries,
    float scale,
    Stream s,
    const std::optional<array>& rel_bias_w,
    const std::optional<array>& gate,
    const std::optional<array>& sink,
    bool write_lse,
    const std::optional<array>& tree_rows,
    int live_blocks_override,
    bool block_table_validated = false) {
  const char* op_name = "inkling2_paged_prefill_attention_cuda";
  if (q.ndim() != 3 || q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    ink2_reject(op_name, "q must be [rows, num_q_heads, head_size]");
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 ||
      num_q_heads % num_kv_heads != 0) {
    ink2_reject(
        op_name, "num_q_heads must be a positive multiple of num_kv_heads");
  }
  const int rows = q.shape(0);
  const int group = num_q_heads / num_kv_heads;
  const bool scale_is_default =
      std::abs(scale * std::sqrt(static_cast<float>(head_size)) - 1.0f) <= 1e-6f;
  const bool use_fast_prefill =
      (group == 3 && head_size == 128 && scale_is_default);

  // Portable fallback for non-G3 or non-default-scale shapes (mirrors Metal).
  if (!use_fast_prefill) {
    const int32_t seq_len_val = committed_tokens + rows;
    const int32_t cu_vals[2] = {0, rows};
    array seq_lens_arr(&seq_len_val, Shape{1}, int32);
    array cu_arr(cu_vals, Shape{2}, int32);
    array bt_2d = (block_table.ndim() == 2)
        ? block_table
        : reshape(block_table, {1, static_cast<int>(block_table.size())}, s);
    array q_bf16 = (q.dtype() == bfloat16 && q.flags().row_contiguous &&
                    q.offset() == 0)
        ? q
        : contiguous(astype(q, bfloat16, s), false, s);
    auto out_vec = inkling2_paged_attention_cuda_impl(
        q_bf16, k_pool, v_pool, bt_2d, seq_lens_arr, cu_arr, k_scale, v_scale,
        rel_bias, scale, sliding_window, rel_extent, block_size, num_q_heads,
        num_kv_heads, head_size, kv_dtype, s, std::nullopt, rel_bias_w, gate,
        sink, write_lse, tree_rows, live_blocks_override,
        block_table_validated);
    out_vec.push_back(workspace);
    return out_vec;
  }

  array staged = (q.dtype() == bfloat16 && q.flags().row_contiguous &&
                  q.offset() == 0)
      ? q
      : contiguous(astype(q, bfloat16, s), false, s);

  std::optional<array> gate_prep = gate
      ? std::optional<array>(
            prepare_inkling2_gate_input(*gate, rows, num_q_heads, head_size, s))
      : std::nullopt;
  std::optional<array> sink_prep = sink
      ? std::optional<array>(
            prepare_inkling2_sink_input(*sink, rows, num_q_heads, s))
      : std::nullopt;
  std::optional<array> tree_prep;
  if (tree_rows) {
    tree_prep = tree_rows->flags().row_contiguous
        ? *tree_rows
        : contiguous(*tree_rows, false, s);
  }
  const array* rel_ptr = rel_bias ? &(*rel_bias) : nullptr;
  const array* rel_w_ptr = rel_bias_w ? &(*rel_bias_w) : nullptr;
  const array* gate_ptr = gate_prep ? &(*gate_prep) : nullptr;
  const array* sink_ptr = sink_prep ? &(*sink_prep) : nullptr;
  const array* tree_ptr = tree_prep ? &(*tree_prep) : nullptr;
  validate_inkling2_paged_prefill_inputs(
      staged, k_pool, v_pool, k_scale, v_scale, block_table, workspace,
      rel_ptr, rel_w_ptr, gate_ptr, sink_ptr, tree_ptr, committed_tokens, rows,
      splits, max_splits, block_size, num_q_heads, num_kv_heads, head_size,
      sliding_window, rel_extent, kv_dtype, int8_queries, op_name);

  std::vector<array> inputs = {
      staged, k_pool, v_pool, k_scale, v_scale, block_table, workspace};
  if (rel_bias) inputs.push_back(*rel_bias);
  if (rel_bias_w) inputs.push_back(*rel_bias_w);
  if (gate_prep && sink_prep) {
    inputs.push_back(*gate_prep);
    inputs.push_back(*sink_prep);
  }
  if (tree_prep) inputs.push_back(*tree_prep);

  const bool has_gate_sink = gate_prep.has_value() && sink_prep.has_value();
  auto prim = std::make_shared<Inkling2PagedPrefillAttentionCuda>(
      s, committed_tokens, rows, splits, max_splits, block_size, num_q_heads,
      num_kv_heads, head_size, sliding_window, rel_extent, kv_dtype,
      int8_queries, scale, rel_bias.has_value(), rel_bias_w.has_value(),
      has_gate_sink, write_lse, tree_prep.has_value(), live_blocks_override,
      block_table_validated);
  std::vector<Shape> out_shapes = {Shape{rows, num_q_heads, head_size}};
  std::vector<Dtype> out_dtypes = {bfloat16};
  if (write_lse) {
    out_shapes.push_back(Shape{rows, num_q_heads});
    out_dtypes.push_back(float32);
  }
  out_shapes.push_back(workspace.shape());
  out_dtypes.push_back(float32);
  return array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes), std::move(prim),
      std::move(inputs));
}

bool inkling2_paged_attention_forward_cuda_entry(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* cu_seqlens_q_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* rel_bias_ptr,
    mlx_array* rel_bias_w_ptr,
    mlx_array* gate_ptr,
    mlx_array* sink_ptr,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    mlx_array* score_scales_ptr,
    mlx_array* tree_rows_ptr,
    int live_blocks,
    bool block_table_validated,
    mlx_array** out_attention,
    mlx_array** out_lse) {
  if (out_attention) *out_attention = nullptr;
  if (out_lse) *out_lse = nullptr;
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !block_table_ptr ||
      !seq_lens_ptr || !cu_seqlens_q_ptr || !k_scale_ptr || !v_scale_ptr ||
      !out_attention) {
    return false;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("inkling2_paged_attention_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    auto s = to_stream(StreamOrDevice{});
    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    array q = (q_raw.dtype() == bfloat16 && q_raw.flags().row_contiguous)
        ? q_raw
        : contiguous(astype(q_raw, bfloat16, s), false, s);
    std::optional<array> rel_bias;
    if (rel_bias_ptr != nullptr) {
      const auto& rb_raw = *reinterpret_cast<array*>(rel_bias_ptr);
      rel_bias =
          rb_raw.flags().row_contiguous ? rb_raw : contiguous(rb_raw, false, s);
    }
    std::optional<array> rel_bias_w;
    if (rel_bias_w_ptr != nullptr) {
      const auto& rw_raw = *reinterpret_cast<array*>(rel_bias_w_ptr);
      rel_bias_w = (rw_raw.flags().row_contiguous && rw_raw.offset() == 0)
          ? rw_raw
          : contiguous(rw_raw, false, s);
    }
    std::optional<array> gate = gate_ptr != nullptr
        ? std::optional<array>(*reinterpret_cast<array*>(gate_ptr))
        : std::nullopt;
    std::optional<array> sink = sink_ptr != nullptr
        ? std::optional<array>(*reinterpret_cast<array*>(sink_ptr))
        : std::nullopt;
    std::optional<array> score_scales;
    if (score_scales_ptr != nullptr) {
      const auto& ss_raw = *reinterpret_cast<array*>(score_scales_ptr);
      score_scales = (ss_raw.flags().row_contiguous && ss_raw.offset() == 0)
          ? ss_raw
          : contiguous(ss_raw, false, s);
    }
    std::optional<array> tree_rows;
    if (tree_rows_ptr != nullptr) {
      const auto& tr_raw = *reinterpret_cast<array*>(tree_rows_ptr);
      tree_rows =
          tr_raw.flags().row_contiguous ? tr_raw : contiguous(tr_raw, false, s);
    }
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& seq_lens = *reinterpret_cast<array*>(seq_lens_ptr);
    const auto& cu_seqlens_q = *reinterpret_cast<array*>(cu_seqlens_q_ptr);
    // Promote any already-completed prior-eval metadata arrays to
    // Status::available before eval_impl begins so eval_gpu takes the zero-sync
    // fast path while still synchronizing on unscheduled/in-flight producers.
    (void)block_table.is_available();
    (void)seq_lens.is_available();
    (void)cu_seqlens_q.is_available();
    const bool write_lse = (out_lse != nullptr);
    auto results = inkling2_paged_attention_cuda_impl(
        q,
        *reinterpret_cast<array*>(k_pool_ptr),
        *reinterpret_cast<array*>(v_pool_ptr),
        block_table,
        seq_lens,
        cu_seqlens_q,
        *reinterpret_cast<array*>(k_scale_ptr),
        *reinterpret_cast<array*>(v_scale_ptr),
        rel_bias,
        scale,
        sliding_window,
        rel_extent,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_size,
        static_cast<KvDtype>(kv_dtype_raw),
        s,
        score_scales,
        rel_bias_w,
        gate,
        sink,
        write_lse,
        tree_rows,
        live_blocks,
        block_table_validated);
    *out_attention =
        reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    if (write_lse) {
      *out_lse = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    }
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_paged_attention_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error(
        "inkling2_paged_attention_forward", "unknown exception");
    return false;
  }
}

bool inkling2_paged_prefill_attention_forward_cuda_entry(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    mlx_array* rel_bias_ptr,
    mlx_array* rel_bias_w_ptr,
    mlx_array* gate_ptr,
    mlx_array* sink_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array* tree_rows_ptr,
    int live_blocks,
    bool block_table_validated,
    mlx_array** out_attention,
    mlx_array** out_lse,
    mlx_array** out_workspace) {
  if (out_attention) *out_attention = nullptr;
  if (out_lse) *out_lse = nullptr;
  if (out_workspace) *out_workspace = nullptr;
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !k_scale_ptr || !v_scale_ptr ||
      !block_table_ptr || !workspace_ptr || !out_attention || !out_workspace) {
    return false;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error(
          "inkling2_paged_prefill_attention_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    auto s = to_stream(StreamOrDevice{});
    std::optional<array> rel_bias;
    if (rel_bias_ptr != nullptr) {
      const auto& rb_raw = *reinterpret_cast<array*>(rel_bias_ptr);
      rel_bias =
          rb_raw.flags().row_contiguous ? rb_raw : contiguous(rb_raw, false, s);
    }
    std::optional<array> rel_bias_w;
    if (rel_bias_w_ptr != nullptr) {
      const auto& rw_raw = *reinterpret_cast<array*>(rel_bias_w_ptr);
      rel_bias_w = (rw_raw.flags().row_contiguous && rw_raw.offset() == 0)
          ? rw_raw
          : contiguous(rw_raw, false, s);
    }
    std::optional<array> gate = gate_ptr != nullptr
        ? std::optional<array>(*reinterpret_cast<array*>(gate_ptr))
        : std::nullopt;
    std::optional<array> sink = sink_ptr != nullptr
        ? std::optional<array>(*reinterpret_cast<array*>(sink_ptr))
        : std::nullopt;
    std::optional<array> tree_rows;
    if (tree_rows_ptr != nullptr) {
      const auto& tr_raw = *reinterpret_cast<array*>(tree_rows_ptr);
      tree_rows =
          tr_raw.flags().row_contiguous ? tr_raw : contiguous(tr_raw, false, s);
    }
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    // Promote any already-completed prior-eval block_table to Status::available
    // before eval_impl begins so eval_gpu takes the zero-sync fast path while
    // still synchronizing on unscheduled/in-flight producers.
    (void)block_table.is_available();
    const bool write_lse = (out_lse != nullptr);
    auto results = inkling2_paged_prefill_attention_cuda_impl(
        *reinterpret_cast<array*>(q_ptr),
        *reinterpret_cast<array*>(k_pool_ptr),
        *reinterpret_cast<array*>(v_pool_ptr),
        *reinterpret_cast<array*>(k_scale_ptr),
        *reinterpret_cast<array*>(v_scale_ptr),
        block_table,
        *reinterpret_cast<array*>(workspace_ptr),
        rel_bias,
        committed_tokens,
        splits,
        max_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_size,
        sliding_window,
        rel_extent,
        static_cast<KvDtype>(kv_dtype_raw),
        int8_queries,
        scale,
        s,
        rel_bias_w,
        gate,
        sink,
        write_lse,
        tree_rows,
        live_blocks,
        block_table_validated);
    *out_attention =
        reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    if (write_lse) {
      *out_lse = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
      *out_workspace =
          reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    } else {
      *out_workspace =
          reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    }
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_paged_prefill_attention_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error(
        "inkling2_paged_prefill_attention_forward", "unknown exception");
    return false;
  }
}

} // namespace

// =============================================================================
// C ABI exports (replacing the non-Metal stubs on CUDA builds + validated/precompile)
// =============================================================================
extern "C" {

bool mlx_inkling2_paged_attention_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* cu_seqlens_q_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* rel_bias_ptr,
    mlx_array* rel_bias_w_ptr,
    mlx_array* gate_ptr,
    mlx_array* sink_ptr,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    mlx_array* score_scales_ptr,
    mlx_array* tree_rows_ptr,
    int live_blocks,
    mlx_array** out_attention,
    mlx_array** out_lse) {
  return inkling2_paged_attention_forward_cuda_entry(
      q_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, seq_lens_ptr,
      cu_seqlens_q_ptr, k_scale_ptr, v_scale_ptr, rel_bias_ptr, rel_bias_w_ptr,
      gate_ptr, sink_ptr, scale, sliding_window, rel_extent, block_size,
      num_q_heads, num_kv_heads, head_size, kv_dtype_raw, score_scales_ptr,
      tree_rows_ptr, live_blocks, /*block_table_validated=*/false,
      out_attention, out_lse);
}

bool mlx_inkling2_paged_attention_forward_validated(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* cu_seqlens_q_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* rel_bias_ptr,
    mlx_array* rel_bias_w_ptr,
    mlx_array* gate_ptr,
    mlx_array* sink_ptr,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    mlx_array* score_scales_ptr,
    mlx_array* tree_rows_ptr,
    int live_blocks,
    bool block_table_validated,
    mlx_array** out_attention,
    mlx_array** out_lse) {
  return inkling2_paged_attention_forward_cuda_entry(
      q_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, seq_lens_ptr,
      cu_seqlens_q_ptr, k_scale_ptr, v_scale_ptr, rel_bias_ptr, rel_bias_w_ptr,
      gate_ptr, sink_ptr, scale, sliding_window, rel_extent, block_size,
      num_q_heads, num_kv_heads, head_size, kv_dtype_raw, score_scales_ptr,
      tree_rows_ptr, live_blocks, block_table_validated, out_attention,
      out_lse);
}

bool mlx_inkling2_paged_prefill_attention_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    mlx_array* rel_bias_ptr,
    mlx_array* rel_bias_w_ptr,
    mlx_array* gate_ptr,
    mlx_array* sink_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array* tree_rows_ptr,
    int live_blocks,
    mlx_array** out_attention,
    mlx_array** out_lse,
    mlx_array** out_workspace) {
  return inkling2_paged_prefill_attention_forward_cuda_entry(
      q_ptr, k_pool_ptr, v_pool_ptr, k_scale_ptr, v_scale_ptr, block_table_ptr,
      workspace_ptr, rel_bias_ptr, rel_bias_w_ptr, gate_ptr, sink_ptr,
      committed_tokens, splits, max_splits, block_size, num_q_heads,
      num_kv_heads, head_size, sliding_window, rel_extent, kv_dtype_raw,
      int8_queries, scale, tree_rows_ptr, live_blocks,
      /*block_table_validated=*/false, out_attention, out_lse, out_workspace);
}

bool mlx_inkling2_paged_prefill_attention_forward_validated(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    mlx_array* rel_bias_ptr,
    mlx_array* rel_bias_w_ptr,
    mlx_array* gate_ptr,
    mlx_array* sink_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array* tree_rows_ptr,
    int live_blocks,
    bool block_table_validated,
    mlx_array** out_attention,
    mlx_array** out_lse,
    mlx_array** out_workspace) {
  return inkling2_paged_prefill_attention_forward_cuda_entry(
      q_ptr, k_pool_ptr, v_pool_ptr, k_scale_ptr, v_scale_ptr, block_table_ptr,
      workspace_ptr, rel_bias_ptr, rel_bias_w_ptr, gate_ptr, sink_ptr,
      committed_tokens, splits, max_splits, block_size, num_q_heads,
      num_kv_heads, head_size, sliding_window, rel_extent, kv_dtype_raw,
      int8_queries, scale, tree_rows_ptr, live_blocks, block_table_validated,
      out_attention, out_lse, out_workspace);
}

bool mlx_inkling2_paged_prefill_mpp_supported() {
  return mlx::core::cu::is_available();
}

int mlx_inkling2_cuda_sm_count() {
  try {
    if (!mlx::core::cu::is_available()) {
      return 0;
    }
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
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) ==
            cudaSuccess &&
        sms > 0) {
      return sms;
    }
    cudaGetLastError();
    return 0;
  } catch (...) {
    return 0;
  }
}

void mlx_inkling2_cuda_precompile_long_ctx(bool use_int8_kv) {
  try {
    using namespace mlx::core;
    if (!cu::is_available() || default_device() != Device::gpu) {
      return;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      cudaGetLastError();
      return;
    }
    auto& dev = cu::device(Device::gpu);
    dev.make_current();

    mlx_node::inkling2_cuda::ink2_jit_warm_bundle(
        dev,
        use_int8_kv ? "paged_attn_i8" : "paged_attn_bf16",
        std::string_view(
            kInk2PagedAttnCudaSrc, sizeof(kInk2PagedAttnCudaSrc) - 1),
        paged_attn_bundle_entries(dev, use_int8_kv));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_cuda_precompile_long_ctx", e.what());
  } catch (...) {
  }
}

} // extern "C"

#else

#include "mlx_paged_ops.h"

extern "C" {

bool mlx_inkling2_paged_attention_forward_validated(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* block_table,
    mlx_array* seq_lens,
    mlx_array* cu_seqlens_q,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* rel_bias,
    mlx_array* rel_bias_w,
    mlx_array* gate,
    mlx_array* sink,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype,
    mlx_array* score_scales,
    mlx_array* tree_rows,
    int live_blocks,
    bool /*block_table_validated*/,
    mlx_array** out_attention,
    mlx_array** out_lse) {
  return mlx_inkling2_paged_attention_forward(
      q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale, v_scale,
      rel_bias, rel_bias_w, gate, sink, scale, sliding_window, rel_extent,
      block_size, num_q_heads, num_kv_heads, head_size, kv_dtype, score_scales,
      tree_rows, live_blocks, out_attention, out_lse);
}

bool mlx_inkling2_paged_prefill_attention_forward_validated(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* block_table,
    mlx_array* workspace,
    mlx_array* rel_bias,
    mlx_array* rel_bias_w,
    mlx_array* gate,
    mlx_array* sink,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    uint8_t kv_dtype,
    bool int8_queries,
    float scale,
    mlx_array* tree_rows,
    int live_blocks,
    bool /*block_table_validated*/,
    mlx_array** out_attention,
    mlx_array** out_lse,
    mlx_array** out_workspace) {
  return mlx_inkling2_paged_prefill_attention_forward(
      q, k_pool, v_pool, k_scale, v_scale, block_table, workspace, rel_bias,
      rel_bias_w, gate, sink, committed_tokens, splits, max_splits, block_size,
      num_q_heads, num_kv_heads, head_size, sliding_window, rel_extent,
      kv_dtype, int8_queries, scale, tree_rows, live_blocks, out_attention,
      out_lse, out_workspace);
}

int mlx_inkling2_cuda_sm_count() {
  return 0;
}

void mlx_inkling2_cuda_precompile_long_ctx(bool /*use_int8_kv*/) {}

} // extern "C"

#endif // MLX_NODE_CUDA_ENABLED
