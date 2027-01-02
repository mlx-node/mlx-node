// CUDA NVRTC backend for Inkling-2-Mini paged-path and helper ops
// (`sconv_k4*`, `qr_clip`, `kv_prep_paged`, `paged_kv_path_commit`,
// `block_attn_res`, `lm_head_softcap*`, `gate_sink`, `situ`,
// `loop_blend_rms_norm`, `pair_rms_norm`).
//
// Compiles cleanly as an empty translation unit when `MLX_NODE_CUDA_ENABLED`
// is not defined (macOS Metal and CPU-only builds).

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

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" uint32_t mlx_inkling2_attn_res_vec4_max_t();

namespace mlx_node::inkling2_cuda {

void clear_kv_pool_reads(const mlx::core::cu::CommandEncoder& encoder);
void commit_if_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);

namespace {

bool ink2_disk_cache_enabled() {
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

struct Ink2BundledTable {
  std::deque<std::string> entry_storage;
  std::unordered_map<std::string_view, CUfunction> kernels;
};

struct Ink2TlBundleKey {
  int dev_id;
  const char* tag;
  bool operator==(const Ink2TlBundleKey& o) const noexcept {
    return dev_id == o.dev_id && (tag == o.tag || std::strcmp(tag, o.tag) == 0);
  }
};

struct Ink2TlBundleKeyHash {
  size_t operator()(const Ink2TlBundleKey& k) const noexcept {
    size_t h = std::hash<int>{}(k.dev_id);
    h ^= std::hash<std::string_view>{}(std::string_view(k.tag)) +
        0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
  }
};

std::shared_ptr<const Ink2BundledTable> get_or_build_bundled_table(
    mlx::core::cu::Device& device,
    const char* tag,
    std::string_view src,
    const std::vector<const char*>& entries) {
  namespace cu = mlx::core::cu;
  const int dev_id = device.cuda_device();
  const std::string map_key = std::to_string(dev_id) + ":" + tag;

  static auto* mu = new std::mutex();
  static auto* tables =
      new std::unordered_map<std::string, std::shared_ptr<const Ink2BundledTable>>();

  std::lock_guard<std::mutex> lk(*mu);
  if (auto it = tables->find(map_key); it != tables->end()) {
    return it->second;
  }

  uint64_t module_hash = cu::fnv1a_64(src);
  for (const char* name : entries) {
    module_hash ^=
        cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (module_hash << 6) + (module_hash >> 2);
  }
  const bool use_disk_cache = ink2_disk_cache_enabled();
  const std::string module_name = use_disk_cache
      ? ("mlx_node_ink2_" + std::string(tag) + "_" + std::to_string(module_hash) +
         "_" + cu::jit_cache_signature(device))
      : ("mlx_node_ink2_" + std::string(tag) + "_" + std::to_string(module_hash) +
         "_" + std::to_string(device.compute_capability_major()) + "_" +
         std::to_string(device.compute_capability_minor()));

  auto& module = cu::get_jit_module(
      device,
      module_name,
      [&] {
        std::vector<std::string> names;
        names.reserve(entries.size());
        for (const char* name : entries) {
          names.emplace_back(name);
        }
        return std::make_tuple(false, std::string(src), std::move(names));
      },
      /*use_disk_cache=*/use_disk_cache);

  auto built = std::make_shared<Ink2BundledTable>();
  built->kernels.reserve(entries.size());
  for (const char* name : entries) {
    CUfunction fn = module.get_kernel(name);
    built->entry_storage.emplace_back(name);
    built->kernels.emplace(std::string_view(built->entry_storage.back()), fn);
  }
  std::shared_ptr<const Ink2BundledTable> table = std::move(built);
  tables->emplace(map_key, table);
  return table;
}

}  // namespace

CUfunction ink2_jit_bundled_kernel(
    mlx::core::cu::Device& device,
    const char* tag,
    std::string_view src,
    const std::vector<const char*>& entries,
    std::string_view entry) {
  const int dev_id = device.cuda_device();
  thread_local std::unordered_map<
      Ink2TlBundleKey,
      std::shared_ptr<const Ink2BundledTable>,
      Ink2TlBundleKeyHash>
      tl_tables;

  const Ink2TlBundleKey key{dev_id, tag};
  if (auto it = tl_tables.find(key); it != tl_tables.end()) {
    const auto& kernels = it->second->kernels;
    if (auto kit = kernels.find(entry); kit != kernels.end()) {
      return kit->second;
    }
    return mlx::core::cu::jit_kernel(device, src, entry);
  }

  bool in_bundle = false;
  for (const char* name : entries) {
    if (entry == name) {
      in_bundle = true;
      break;
    }
  }
  if (!in_bundle) {
    return mlx::core::cu::jit_kernel(device, src, entry);
  }

  auto table = get_or_build_bundled_table(device, tag, src, entries);
  tl_tables[key] = table;
  if (auto kit = table->kernels.find(entry); kit != table->kernels.end()) {
    return kit->second;
  }
  return mlx::core::cu::jit_kernel(device, src, entry);
}

void ink2_jit_warm_bundle(
    mlx::core::cu::Device& device,
    const char* tag,
    std::string_view src,
    const std::vector<const char*>& entries) {
  if (entries.empty()) {
    return;
  }
  (void)get_or_build_bundled_table(device, tag, src, entries);
}

namespace {

using namespace mlx::core;

static const char kInk2PagedOpsCudaSrc[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/inkling2_paged_ops.cu.inc"
    ;

const std::vector<const char*>& paged_ops_bundle_entries(
    mlx::core::cu::Device& device) {
  static const std::vector<const char*> kEntriesSm80 = {
      "ink2_gate_sink_cuda<false>",
      "ink2_gate_sink_cuda<true>",
      "ink2_situ_cuda<false>",
      "ink2_situ_cuda<true>",
      "ink2_loop_blend_rms_norm_cuda<false>",
      "ink2_loop_blend_rms_norm_cuda<true>",
      "ink2_pair_rms_norm_cuda<false>",
      "ink2_pair_rms_norm_cuda<true>",
      "ink2_sconv_k4_cuda<false>",
      "ink2_sconv_k4_cuda<true>",
      "ink2_sconv_k4_ragged_cuda<false>",
      "ink2_sconv_k4_ragged_cuda<true>",
      "ink2_qr_clip_cuda<false>",
      "ink2_qr_clip_cuda<true>",
      "ink2_sconv_k4_kv_prep_cuda<false>",
      "ink2_sconv_k4_kv_prep_cuda<true>",
      "ink2_sconv_k4_kv_prep_paged_cuda",
      "ink2_sconv_k4_kv_prep_paged_i8_tile32_cuda",
      "ink2_qr_clip_sconv_k4_kv_prep_paged_cuda",
      "ink2_qr_clip_sconv_k4_kv_prep_paged_i8_tile32_cuda",
      "ink2_paged_kv_path_commit_cuda",
      "ink2_paged_kv_path_commit_batch_cuda",
      "ink2_block_attn_res_u8_cuda<false, false>",
      "ink2_block_attn_res_u8_cuda<false, true>",
      "ink2_block_attn_res_u8_cuda<true, false>",
      "ink2_block_attn_res_u8_cuda<true, true>",
      "ink2_block_attn_res_cuda<false, false>",
      "ink2_block_attn_res_cuda<false, true>",
      "ink2_block_attn_res_cuda<true, false>",
      "ink2_block_attn_res_cuda<true, true>",
      "ink2_lm_head_softcap_cuda",
      "ink2_lm_head_softcap_argmax_stage1_cuda",
      "ink2_lm_head_softcap_argmax_stage2_cuda",
      "ink2_oproj_sconv_k4_ragged_cuda<false, 1>",
      "ink2_oproj_sconv_k4_ragged_cuda<false, 2>",
      "ink2_oproj_sconv_k4_ragged_cuda<false, 3>",
      "ink2_oproj_sconv_k4_ragged_cuda<false, 4>",
      "ink2_oproj_sconv_k4_ragged_cuda<true, 1>",
      "ink2_oproj_sconv_k4_ragged_cuda<true, 2>",
      "ink2_oproj_sconv_k4_ragged_cuda<true, 3>",
      "ink2_oproj_sconv_k4_ragged_cuda<true, 4>",
  };
  static const std::vector<const char*> kEntriesBase(
      kEntriesSm80.begin(), kEntriesSm80.end() - 8);
  return (device.compute_capability_major() >= 8) ? kEntriesSm80 : kEntriesBase;
}

inline CUfunction paged_ops_kernel(
    mlx::core::cu::Device& device, std::string_view entry) {
  return ink2_jit_bundled_kernel(
      device,
      "paged_ops",
      std::string_view(kInk2PagedOpsCudaSrc, sizeof(kInk2PagedOpsCudaSrc) - 1),
      paged_ops_bundle_entries(device),
      entry);
}

// ============================================================================
// Host-side parameter structs matching `inkling2_paged_ops.cu.inc` byte-for-byte
// ============================================================================
struct Ink2GateSinkParams {
  uint32_t rows;
  uint32_t head_dim;
  uint32_t num_heads;
  uint32_t gate_row_stride;
  uint32_t gate_is_f32;
  uint32_t sink_is_f32;
};
static_assert(sizeof(Ink2GateSinkParams) == 24);

struct Ink2SituParams {
  uint32_t num_rows;
  uint32_t inter_dim;
  float gate_softcap;
  float up_softcap;
  uint32_t interleaved;
  uint32_t has_outer_scale;
  uint32_t outer_scale_is_f32;
  uint32_t _pad;
};
static_assert(sizeof(Ink2SituParams) == 32);

struct Ink2LoopBlendParams {
  uint32_t rows;
  uint32_t dim;
  uint32_t num_streams;
  float eps;
  uint32_t dest_row_stride;
  uint32_t msg_row_stride;
  uint32_t gain_row_stride;
  uint32_t forget_row_stride;
  uint64_t dest_stream_stride;
  uint64_t msg_stream_stride;
  uint64_t gain_stream_stride;
  uint64_t forget_stream_stride;
  uint64_t weight_stream_stride;
  uint32_t flags;
  uint32_t _pad0;
};
static_assert(sizeof(Ink2LoopBlendParams) == 80);

struct Ink2PairRmsNormParams {
  uint32_t rows;
  uint32_t dim;
  uint32_t num_streams;
  float eps;
  uint32_t dest_row_stride;
  uint32_t msg_row_stride;
  uint32_t dest_is_f32;
  uint32_t msg_is_f32;
  uint64_t dest_stream_stride;
  uint64_t msg_stream_stride;
};
static_assert(sizeof(Ink2PairRmsNormParams) == 48);

struct Ink2SconvK4Params {
  uint32_t seq_len;
  uint32_t channels;
  uint32_t is_dynamic;
  uint32_t num_kv_heads;
  uint32_t weight_is_f32;
  uint32_t history_is_f32;
  uint32_t dyn_is_f32;
  uint32_t x_row_stride;
  uint32_t has_tree;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(Ink2SconvK4Params) == 48);

struct Ink2SconvK4RaggedParams {
  uint32_t seq_len;
  uint32_t channels;
  uint32_t num_seqs;
  uint32_t is_dynamic;
  uint32_t num_kv_heads;
  uint32_t packed_hist;
  uint32_t x_row_stride;
  uint32_t res_a_stride;
  uint32_t res_b_stride;
  uint32_t flags;
  uint32_t hist_f32_mask;
  uint32_t has_tree;
};
static_assert(sizeof(Ink2SconvK4RaggedParams) == 48);

struct Ink2QrClipParams {
  uint32_t seq_len;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t d_rel;
  uint32_t q_row_stride;
  uint32_t r_row_stride;
  float qk_thresh;
  float rel_thresh;
  float eps;
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(Ink2QrClipParams) == 48);

struct Ink2SconvK4KvPrepParams {
  uint32_t seq_len;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t num_seqs;
  uint32_t k_row_stride;
  uint32_t v_row_stride;
  float qk_thresh;
  float v_eps;
  float l2_eps;
  uint32_t is_dynamic;
  uint32_t packed_hist;
  uint32_t flags;
  uint32_t k_hist_f32_mask;
  uint32_t v_hist_f32_mask;
  uint32_t has_tree;
  uint32_t _pad1;
  uint32_t k_hist_strides[4];
  uint32_t v_hist_strides[4];
};
static_assert(sizeof(Ink2SconvK4KvPrepParams) == 96);

struct Ink2SconvK4KvPrepPagedParams {
  uint32_t seq_len;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t num_seqs;
  uint32_t k_row_stride;
  uint32_t v_row_stride;
  float qk_thresh;
  float v_eps;
  float l2_eps;
  uint32_t is_dynamic;
  uint32_t packed_hist;
  uint32_t flags;
  uint32_t k_hist_f32_mask;
  uint32_t v_hist_f32_mask;
  uint32_t block_size;
  uint32_t kv_mode;
  uint32_t k_hist_strides[4];
  uint32_t v_hist_strides[4];
};
static_assert(sizeof(Ink2SconvK4KvPrepPagedParams) == 96);

struct Ink2QrClipSconvK4KvPrepPagedParams {
  Ink2QrClipParams qr;
  Ink2SconvK4KvPrepPagedParams kv;
};
static_assert(sizeof(Ink2QrClipSconvK4KvPrepPagedParams) == 144);

struct Ink2PagedKvPathCommitParams {
  uint32_t num_copies;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t block_size;
  uint32_t kv_mode;
  uint32_t _pad0;
  uint64_t total_slots;
};
static_assert(sizeof(Ink2PagedKvPathCommitParams) == 32);

struct Ink2PagedKvPathCommitBatchTable {
  uint64_t k_pool[64];
  uint64_t v_pool[64];
  uint64_t k_scale[64];
  uint64_t v_scale[64];
};
static_assert(sizeof(Ink2PagedKvPathCommitBatchTable) == 2048);

struct Ink2PagedKvPathCommitBatchParams {
  uint32_t num_copies;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t block_size;
  uint32_t kv_mode;
  uint32_t chunk_layers;
  uint64_t total_slots;
};
static_assert(sizeof(Ink2PagedKvPathCommitBatchParams) == 32);

struct Ink2BlockAttnResParams {
  uint32_t rows;
  uint32_t dim;
  uint32_t num_sources;
  uint32_t num_queries;
  float attn_res_eps;
  float norm_eps;
  uint32_t src_f32_mask;
  uint32_t flags;
  uint32_t src_strides[8];
  uint32_t addend_stride;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(Ink2BlockAttnResParams) == 80);

struct Ink2LmHeadSoftcapParams {
  uint32_t rows;
  uint32_t out_cols;
  uint32_t logits_stride;
  uint32_t bias_stride;
  float softcap;
  uint32_t num_splits;
  uint32_t flags;
  uint32_t _pad;
};
static_assert(sizeof(Ink2LmHeadSoftcapParams) == 32);

struct Ink2OProjSconvRaggedParams {
  uint32_t seq_len;
  uint32_t out_dim;
  uint32_t in_dim;
  uint32_t num_seqs;
  uint32_t packed_hist;
  uint32_t res_a_stride;
  uint32_t flags;
  uint32_t hist_f32_mask;
};
static_assert(sizeof(Ink2OProjSconvRaggedParams) == 32);

// ============================================================================
// Common CUDA helpers
// ============================================================================
inline bool is_bf16_or_f32(Dtype dt) {
  return dt == bfloat16 || dt == float32;
}

inline bool validate_tree_rows_array(const array& tr, int expected_rows) {
  return tr.ndim() == 2 && tr.dtype() == uint32 &&
      tr.shape(0) == expected_rows && tr.shape(1) == 2;
}

inline array ensure_row_contiguous_cuda(
    const array& input, const Stream& s, cu::CommandEncoder& encoder) {
  if (input.flags().row_contiguous) {
    return input;
  }
  auto copy = contiguous_copy_gpu(input, s);
  encoder.add_temporary(copy);
  return copy;
}

inline std::pair<array, uint32_t> ensure_2d_strided_cuda(
    const array& input,
    uint32_t rows,
    uint32_t cols,
    const Stream& s,
    cu::CommandEncoder& encoder) {
  if (input.flags().row_contiguous) {
    return {input, cols};
  }
  if (input.ndim() == 2 &&
      static_cast<uint32_t>(input.shape(0)) == rows &&
      static_cast<uint32_t>(input.shape(1)) == cols &&
      input.strides(1) == 1 &&
      input.strides(0) >= 0) {
    return {input, static_cast<uint32_t>(input.strides(0))};
  }
  if (input.ndim() == 1 && rows == 1u &&
      static_cast<uint32_t>(input.shape(0)) == cols &&
      input.strides(0) == 1) {
    return {input, cols};
  }
  return {ensure_row_contiguous_cuda(input, s, encoder), cols};
}

inline std::tuple<array, uint32_t, uint64_t> ensure_3d_stream_strided_cuda(
    const array& input,
    uint32_t streams,
    uint32_t rows,
    uint32_t cols,
    const Stream& s,
    cu::CommandEncoder& encoder) {
  if (input.ndim() == 2 &&
      static_cast<uint32_t>(input.shape(0)) == rows &&
      static_cast<uint32_t>(input.shape(1)) == cols) {
    auto [arr, rs] = ensure_2d_strided_cuda(input, rows, cols, s, encoder);
    return {std::move(arr), rs, uint64_t{0}};
  }
  if (input.ndim() == 3 &&
      (static_cast<uint32_t>(input.shape(0)) == streams || input.shape(0) == 1) &&
      static_cast<uint32_t>(input.shape(1)) == rows &&
      static_cast<uint32_t>(input.shape(2)) == cols) {
    const bool bcast = (input.shape(0) == 1);
    if (input.strides(2) == 1 &&
        input.strides(1) >= 0 &&
        (bcast || input.strides(0) >= 0)) {
      return {
          input,
          static_cast<uint32_t>(input.strides(1)),
          bcast ? uint64_t{0} : static_cast<uint64_t>(input.strides(0))};
    }
    array c = ensure_row_contiguous_cuda(input, s, encoder);
    return {
        std::move(c),
        cols,
        bcast ? uint64_t{0}
              : static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols)};
  }
  array c = ensure_row_contiguous_cuda(input, s, encoder);
  return {
      std::move(c),
      cols,
      streams <= 1u ? uint64_t{0}
                    : static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols)};
}

// Copy already-available GPU-resident metadata (e.g. >= 16 KiB host arrays
// promoted via move_to_device_memory during construction, such as 2048-row i64
// slot_mapping) on a dedicated non-blocking D2H stream with a small pinned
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

// Safely copy a contiguous 1D/N-D metadata array (`slot_mapping`, `src_slots`,
// `dst_slots`) to host without calling `arr.data<T>()`.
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
  clear_kv_pool_reads(encoder);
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

// Atomically read an ALREADY-EVALUATED 1D `int64` array respecting `arr.offset()`
// and `arr.strides(0)` (including strided and negative/reversed slices) on BOTH
// host-resident (`cbuf->device == -1`) and GPU-resident (`cbuf->device >= 0`)
// buffers without calling `arr.data<int64_t>()`.
// Returns false if `arr` is unevaluated/unavailable or has a null buffer.
bool read_available_1d_i64_host(const array& arr, std::vector<int64_t>& out) {
  if (arr.ndim() != 1 || arr.dtype() != int64) {
    return false;
  }
  const int64_t n = static_cast<int64_t>(arr.shape(0));
  out.resize(static_cast<size_t>(n));
  if (n == 0) {
    return true;
  }
  if (!arr.is_available() || !arr.data_shared_ptr()) {
    return false;
  }
  const auto* cbuf = static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    return false;
  }
  const int64_t stride = arr.strides(0);
  const auto* base = reinterpret_cast<const int64_t*>(
      static_cast<const char*>(cbuf->data) + arr.offset());
  if (cbuf->device == -1) {
    for (int64_t i = 0; i < n; ++i) {
      out[static_cast<size_t>(i)] = base[i * stride];
    }
    return true;
  }
  // GPU-resident evaluated array: commit & synchronize the default GPU stream
  // first so any prior asynchronous write to `arr` is visible before D2H copy.
  auto& enc = cu::get_command_encoder(to_stream(Device::gpu));
  enc.device().make_current();
  enc.commit();
  clear_kv_pool_reads(enc);
  CHECK_CUDA_ERROR(cudaStreamSynchronize(enc.stream()));

  const int64_t last_off = (n - 1) * stride;
  const int64_t min_elem = std::min<int64_t>(0, last_off);
  const int64_t max_elem = std::max<int64_t>(0, last_off);
  const int64_t span = max_elem - min_elem + 1;
  if (span <= 4096) {
    std::vector<int64_t> tmp(static_cast<size_t>(span));
    CHECK_CUDA_ERROR(cudaMemcpy(
        tmp.data(),
        base + min_elem,
        static_cast<size_t>(span) * sizeof(int64_t),
        cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < n; ++i) {
      out[static_cast<size_t>(i)] = tmp[static_cast<size_t>(i * stride - min_elem)];
    }
  } else {
    for (int64_t i = 0; i < n; ++i) {
      CHECK_CUDA_ERROR(cudaMemcpy(
          &out[static_cast<size_t>(i)],
          base + i * stride,
          sizeof(int64_t),
          cudaMemcpyDeviceToHost));
    }
  }
  return true;
}

struct I64SlotBounds {
  int64_t min_slot{0};
  int64_t max_slot{-1};
};

// ABA-safe LRU cache of `(min_slot, max_slot)` bounds for immutable,
// already-available, row-contiguous `int64` metadata arrays (`slot_mapping`,
// `src_slots`, `dst_slots`).
//
// Holding `std::weak_ptr<array::Data>` adds zero active-memory retention while
// preventing ABA pointer reuse: a cache entry matches only when
// `weak_data.lock().get() == arr.data_shared_ptr().get()` AND `(cbuf->data,
// offset, size)` match exactly.
class VerifiedI64BoundsCache {
 public:
  static VerifiedI64BoundsCache& instance() {
    static auto* cache = new VerifiedI64BoundsCache();
    return *cache;
  }

  std::optional<I64SlotBounds> lookup(
      const array& arr, const cu::CudaBuffer* cbuf) {
    if (!arr.flags().row_contiguous || arr.dtype() != int64 ||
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
      const array& arr, const cu::CudaBuffer* cbuf, I64SlotBounds bounds) {
    if (!arr.flags().row_contiguous || arr.dtype() != int64 ||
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
  static constexpr size_t kCapacity = 8;

  struct Entry {
    std::weak_ptr<array::Data> weak_data;
    const array::Data* data_owner{nullptr};
    const void* cbuf_data{nullptr};
    int64_t offset{0};
    size_t size{0};
    I64SlotBounds bounds{};
    uint64_t stamp{0};
  };

  std::mutex mu_;
  uint64_t clock_{0};
  Entry entries_[kCapacity]{};
};

I64SlotBounds read_or_cache_i64_slot_bounds(
    const array& arr, cu::CommandEncoder& encoder) {
  const size_t n = arr.size();
  if (n == 0) {
    return I64SlotBounds{0, -1};
  }
  const auto* cbuf = static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    throw std::runtime_error(
        "read_or_cache_i64_slot_bounds: null backing CudaBuffer");
  }
  const bool is_ready =
      (arr.status() == array::Status::available) ||
      (arr.status() == array::Status::evaluated &&
       arr.event().valid() && arr.event().is_signaled());

  // Fast path for tiny host-resident metadata (decode T=1..64): scan directly
  // without mutex contention or evicting larger prefill slot_mapping entries.
  if (is_ready && arr.flags().row_contiguous && cbuf->device == -1 && n <= 64) {
    if (arr.status() != array::Status::available) {
      (void)arr.is_available();
    }
    const char* raw = static_cast<const char*>(cbuf->data) + arr.offset();
    int64_t first = 0;
    std::memcpy(&first, raw, sizeof(int64_t));
    int64_t min_slot = first;
    int64_t max_slot = first;
    for (size_t i = 1; i < n; ++i) {
      int64_t sl = 0;
      std::memcpy(&sl, raw + i * sizeof(int64_t), sizeof(int64_t));
      if (sl < min_slot) min_slot = sl;
      if (sl > max_slot) max_slot = sl;
    }
    return I64SlotBounds{min_slot, max_slot};
  }

  if (is_ready && arr.flags().row_contiguous) {
    if (auto cached = VerifiedI64BoundsCache::instance().lookup(arr, cbuf)) {
      if (arr.status() != array::Status::available) {
        (void)arr.is_available();
      }
      return *cached;
    }
  }

  std::vector<int64_t> host_slots;
  read_metadata_host<int64_t>(arr, encoder, host_slots);
  int64_t min_slot = host_slots[0];
  int64_t max_slot = host_slots[0];
  for (size_t i = 1; i < host_slots.size(); ++i) {
    const int64_t sl = host_slots[i];
    if (sl < min_slot) min_slot = sl;
    if (sl > max_slot) max_slot = sl;
  }
  const I64SlotBounds bounds{min_slot, max_slot};
  if (is_ready && arr.flags().row_contiguous) {
    const auto* post_cbuf =
        static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
    VerifiedI64BoundsCache::instance().insert(arr, post_cbuf, bounds);
  }
  return bounds;
}

bool read_or_cache_available_1d_i64_bounds(
    const array& arr, I64SlotBounds& out_bounds) {
  if (arr.ndim() != 1 || arr.dtype() != int64) {
    return false;
  }
  const int64_t n = static_cast<int64_t>(arr.shape(0));
  if (n == 0) {
    out_bounds = I64SlotBounds{0, -1};
    return true;
  }
  if (!arr.is_available() || !arr.data_shared_ptr()) {
    return false;
  }
  const auto* cbuf = static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    return false;
  }
  if (arr.flags().row_contiguous) {
    if (auto cached = VerifiedI64BoundsCache::instance().lookup(arr, cbuf)) {
      out_bounds = *cached;
      return true;
    }
  }
  std::vector<int64_t> host_vals;
  if (!read_available_1d_i64_host(arr, host_vals)) {
    return false;
  }
  int64_t min_slot = host_vals[0];
  int64_t max_slot = host_vals[0];
  for (size_t i = 1; i < host_vals.size(); ++i) {
    const int64_t v = host_vals[i];
    if (v < min_slot) min_slot = v;
    if (v > max_slot) max_slot = v;
  }
  out_bounds = I64SlotBounds{min_slot, max_slot};
  if (arr.flags().row_contiguous) {
    const auto* post_cbuf =
        static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
    VerifiedI64BoundsCache::instance().insert(arr, post_cbuf, out_bounds);
  }
  return true;
}

inline bool is_ptr_aligned(const array& arr, size_t align) {
  return (reinterpret_cast<uintptr_t>(gpu_ptr<void>(arr)) & (align - 1)) == 0;
}

// ============================================================================
// 1. Inkling2GateSinkCuda
// ============================================================================
class Inkling2GateSinkCuda final : public Primitive {
 public:
  Inkling2GateSinkCuda(Stream s, Dtype out_dtype)
      : Primitive(s), out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2GateSinkCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2GateSinkCuda*>(&other);
    return rhs && out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2GateSinkCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    array o = ensure_row_contiguous_cuda(inputs[0], s, encoder);
    array lse = ensure_row_contiguous_cuda(inputs[2], s, encoder);
    array sink = ensure_row_contiguous_cuda(inputs[3], s, encoder);

    const uint32_t t = static_cast<uint32_t>(o.shape(0));
    const uint32_t num_heads = static_cast<uint32_t>(o.shape(1));
    const uint32_t head_dim = static_cast<uint32_t>(o.shape(2));
    const uint32_t rows = t * num_heads;

    const uint32_t gate_cols = num_heads * head_dim;
    uint32_t gate_row_stride = gate_cols;
    array gate = inputs[1];
    if (gate.flags().row_contiguous) {
      gate_row_stride = gate_cols;
    } else if (
        gate.ndim() == 2 &&
        static_cast<uint32_t>(gate.shape(0)) == t &&
        static_cast<uint32_t>(gate.shape(1)) == gate_cols &&
        gate.strides(1) == 1 &&
        gate.strides(0) >= 0) {
      gate_row_stride = static_cast<uint32_t>(gate.strides(0));
    } else {
      gate = ensure_row_contiguous_cuda(gate, s, encoder);
      gate_row_stride = gate_cols;
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(o);
    encoder.set_input_array(gate);
    encoder.set_input_array(lse);
    encoder.set_input_array(sink);
    encoder.set_output_array(out);

    Ink2GateSinkParams params{
        rows,
        head_dim,
        num_heads,
        gate_row_stride,
        gate.dtype() == float32 ? 1u : 0u,
        sink.dtype() == float32 ? 1u : 0u};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_gate_sink_cuda<true>"
        : "ink2_gate_sink_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(o);
    args.append(gate);
    args.append(lse);
    args.append(sink);
    args.append(out);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(rows, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  Dtype out_dtype_;
};

// ============================================================================
// 2. Inkling2SituCuda
// ============================================================================
class Inkling2SituCuda final : public Primitive {
 public:
  Inkling2SituCuda(
      Stream s,
      float gate_softcap,
      float up_softcap,
      bool interleaved,
      bool has_outer_scale,
      Dtype out_dtype)
      : Primitive(s),
        gate_softcap_(gate_softcap),
        up_softcap_(up_softcap),
        interleaved_(interleaved),
        has_outer_scale_(has_outer_scale),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2SituCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2SituCuda*>(&other);
    return rhs &&
        gate_softcap_ == rhs->gate_softcap_ &&
        up_softcap_ == rhs->up_softcap_ &&
        interleaved_ == rhs->interleaved_ &&
        has_outer_scale_ == rhs->has_outer_scale_ &&
        out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() /= 2;
    return {s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2SituCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    array gate_up = ensure_row_contiguous_cuda(inputs[0], s, encoder);
    std::optional<array> outer_arr;
    std::optional<array> idx_arr;
    uint32_t outer_is_f32 = 1u;
    if (has_outer_scale_) {
      outer_arr = ensure_row_contiguous_cuda(inputs[1], s, encoder);
      idx_arr = ensure_row_contiguous_cuda(inputs[2], s, encoder);
      outer_is_f32 = outer_arr->dtype() == float32 ? 1u : 0u;
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t inter_dim = static_cast<uint32_t>(gate_up.shape(-1) / 2);
    const uint32_t num_rows = static_cast<uint32_t>(
        gate_up.size() / (static_cast<size_t>(inter_dim) * 2));

    encoder.set_input_array(gate_up);
    if (has_outer_scale_) {
      encoder.set_input_array(*outer_arr);
      encoder.set_input_array(*idx_arr);
    }
    encoder.set_output_array(out);

    Ink2SituParams params{
        num_rows,
        inter_dim,
        gate_softcap_,
        up_softcap_,
        interleaved_ ? 1u : 0u,
        has_outer_scale_ ? 1u : 0u,
        outer_is_f32,
        0u};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_situ_cuda<true>"
        : "ink2_situ_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(gate_up);
    if (has_outer_scale_) {
      args.append(*outer_arr);
      args.append(*idx_arr);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append_ptr(&params);

    const uint64_t total =
        static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(inter_dim);
    const uint32_t grid_x = static_cast<uint32_t>((total + 255ull) / 256ull);
    encoder.add_kernel_node_raw(
        fn, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float gate_softcap_;
  float up_softcap_;
  bool interleaved_;
  bool has_outer_scale_;
  Dtype out_dtype_;
};

// ============================================================================
// 3. Inkling2LoopBlendRmsNormCuda
// ============================================================================
class Inkling2LoopBlendRmsNormCuda final : public Primitive {
 public:
  Inkling2LoopBlendRmsNormCuda(
      Stream s, float eps, Dtype out_dtype, Shape out_shape)
      : Primitive(s),
        eps_(eps),
        out_dtype_(out_dtype),
        out_shape_(std::move(out_shape)) {}

  DEFINE_NAME(Inkling2LoopBlendRmsNormCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2LoopBlendRmsNormCuda*>(&other);
    return rhs && eps_ == rhs->eps_ && out_dtype_ == rhs->out_dtype_ &&
        out_shape_ == rhs->out_shape_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {out_shape_};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2LoopBlendRmsNormCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t dim = static_cast<uint32_t>(out_shape_.back());
    const uint32_t num_streams =
        out_shape_.size() == 3 ? static_cast<uint32_t>(out_shape_[0]) : 1u;
    const uint32_t rows = out_shape_.size() == 3
        ? static_cast<uint32_t>(out_shape_[1])
        : static_cast<uint32_t>(outputs[0].size() / dim);

    auto [dest, dest_rs, dest_ss] =
        ensure_3d_stream_strided_cuda(inputs[0], num_streams, rows, dim, s, encoder);
    auto [msg, msg_rs, msg_ss] =
        ensure_3d_stream_strided_cuda(inputs[1], num_streams, rows, dim, s, encoder);
    auto [gain, gain_rs, gain_ss] =
        ensure_3d_stream_strided_cuda(inputs[2], num_streams, rows, dim, s, encoder);
    auto [forget, forget_rs, forget_ss] =
        ensure_3d_stream_strided_cuda(inputs[3], num_streams, rows, dim, s, encoder);
    array weight = ensure_row_contiguous_cuda(inputs[4], s, encoder);
    const uint64_t weight_ss =
        (weight.ndim() == 2 &&
         weight.shape(0) == static_cast<int>(num_streams) &&
         num_streams > 1u)
        ? static_cast<uint64_t>(dim)
        : uint64_t{0};

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(dest);
    encoder.set_input_array(msg);
    encoder.set_input_array(gain);
    encoder.set_input_array(forget);
    encoder.set_input_array(weight);
    encoder.set_output_array(out);

    const uint32_t flags =
        (dest.dtype() == float32 ? 1u : 0u) |
        ((msg.dtype() == float32 ? 1u : 0u) << 1u) |
        ((gain.dtype() == float32 ? 1u : 0u) << 2u) |
        ((forget.dtype() == float32 ? 1u : 0u) << 3u) |
        ((weight.dtype() == float32 ? 1u : 0u) << 4u);

    Ink2LoopBlendParams params{
        rows,
        dim,
        num_streams,
        eps_,
        dest_rs,
        msg_rs,
        gain_rs,
        forget_rs,
        dest_ss,
        msg_ss,
        gain_ss,
        forget_ss,
        weight_ss,
        flags,
        0u};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_loop_blend_rms_norm_cuda<true>"
        : "ink2_loop_blend_rms_norm_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(dest);
    args.append(msg);
    args.append(gain);
    args.append(forget);
    args.append(weight);
    args.append(out);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(rows, num_streams, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float eps_;
  Dtype out_dtype_;
  Shape out_shape_;
};

// ============================================================================
// 4. Inkling2PairRmsNormCuda
// ============================================================================
class Inkling2PairRmsNormCuda final : public Primitive {
 public:
  Inkling2PairRmsNormCuda(
      Stream s, float eps, Shape out_shape, Dtype out_dtype)
      : Primitive(s),
        eps_(eps),
        out_shape_(std::move(out_shape)),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2PairRmsNormCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2PairRmsNormCuda*>(&other);
    return rhs && eps_ == rhs->eps_ && out_shape_ == rhs->out_shape_ &&
        out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {out_shape_};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2PairRmsNormCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t num_streams =
        out_shape_.size() == 3 ? static_cast<uint32_t>(out_shape_[0]) : 1u;
    const uint32_t rows = out_shape_.size() == 3
        ? static_cast<uint32_t>(out_shape_[1])
        : static_cast<uint32_t>(out_shape_[0]);
    const uint32_t dim = static_cast<uint32_t>(out_shape_.back() / 2);

    auto [dest, dest_rs, dest_ss] =
        ensure_3d_stream_strided_cuda(inputs[0], num_streams, rows, dim, s, encoder);
    auto [msg, msg_rs, msg_ss] =
        ensure_3d_stream_strided_cuda(inputs[1], num_streams, rows, dim, s, encoder);

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(dest);
    encoder.set_input_array(msg);
    encoder.set_output_array(out);

    Ink2PairRmsNormParams params{
        rows,
        dim,
        num_streams,
        eps_,
        dest_rs,
        msg_rs,
        dest.dtype() == float32 ? 1u : 0u,
        msg.dtype() == float32 ? 1u : 0u,
        dest_ss,
        msg_ss};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_pair_rms_norm_cuda<true>"
        : "ink2_pair_rms_norm_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(dest);
    args.append(msg);
    args.append(out);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(rows, 2u * num_streams, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float eps_;
  Shape out_shape_;
  Dtype out_dtype_;
};

// ============================================================================
// 5. Inkling2ShortConvK4Cuda
// ============================================================================
class Inkling2ShortConvK4Cuda final : public Primitive {
 public:
  Inkling2ShortConvK4Cuda(
      Stream s,
      bool is_dynamic,
      uint32_t num_kv_heads,
      bool has_tree,
      Dtype out_dtype)
      : Primitive(s),
        is_dynamic_(is_dynamic),
        num_kv_heads_(num_kv_heads),
        has_tree_(has_tree),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2ShortConvK4Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2ShortConvK4Cuda*>(&other);
    return rhs && is_dynamic_ == rhs->is_dynamic_ &&
        num_kv_heads_ == rhs->num_kv_heads_ &&
        has_tree_ == rhs->has_tree_ &&
        out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), Shape{3, inputs[0].shape(1)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2ShortConvK4Cuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t seq_len = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t channels = static_cast<uint32_t>(inputs[0].shape(1));
    auto [x, x_stride] = ensure_2d_strided_cuda(inputs[0], seq_len, channels, s, encoder);
    array w = ensure_row_contiguous_cuda(inputs[1], s, encoder);
    array hist = ensure_row_contiguous_cuda(inputs[2], s, encoder);

    size_t idx = 3;
    std::optional<array> dyn_arr;
    uint32_t dyn_is_f32 = 1u;
    if (is_dynamic_) {
      dyn_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dyn_is_f32 = dyn_arr->dtype() == float32 ? 1u : 0u;
    }
    std::optional<array> tree_arr;
    if (has_tree_) {
      tree_arr = cu::ensure_row_contiguous_aligned<8>(inputs[idx++], s, encoder);
    }

    auto& y_out = outputs[0];
    auto& hist_out = outputs[1];
    y_out.set_data(cu::malloc_async(y_out.nbytes(), encoder));
    hist_out.set_data(cu::malloc_async(hist_out.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(hist);
    if (is_dynamic_) {
      encoder.set_input_array(*dyn_arr);
    }
    if (has_tree_) {
      encoder.set_input_array(*tree_arr);
    }
    encoder.set_output_array(y_out);
    encoder.set_output_array(hist_out);

    Ink2SconvK4Params params{
        seq_len,
        channels,
        is_dynamic_ ? 1u : 0u,
        num_kv_heads_,
        w.dtype() == float32 ? 1u : 0u,
        hist.dtype() == float32 ? 1u : 0u,
        dyn_is_f32,
        x_stride,
        has_tree_ ? 1u : 0u,
        0u,
        0u,
        0u};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_sconv_k4_cuda<true>"
        : "ink2_sconv_k4_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(hist);
    if (is_dynamic_) {
      args.append(*dyn_arr);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(y_out);
    args.append(hist_out);
    if (has_tree_) {
      args.append(*tree_arr);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append_ptr(&params);

    const uint32_t gy = (channels + 255u) / 256u;
    encoder.add_kernel_node_raw(
        fn, dim3(seq_len, gy, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  bool is_dynamic_;
  uint32_t num_kv_heads_;
  bool has_tree_;
  Dtype out_dtype_;
};

// ============================================================================
// 6. Inkling2ShortConvK4RaggedCuda
// ============================================================================
class Inkling2ShortConvK4RaggedCuda final : public Primitive {
 public:
  Inkling2ShortConvK4RaggedCuda(
      Stream s,
      uint32_t num_seqs,
      bool is_dynamic,
      uint32_t num_kv_heads,
      bool packed_hist,
      bool has_res_a,
      bool has_res_b,
      bool has_tree,
      Dtype out_dtype)
      : Primitive(s),
        num_seqs_(num_seqs),
        is_dynamic_(is_dynamic),
        num_kv_heads_(num_kv_heads),
        packed_hist_(packed_hist),
        has_res_a_(has_res_a),
        has_res_b_(has_res_b),
        has_tree_(has_tree),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2ShortConvK4RaggedCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2ShortConvK4RaggedCuda*>(&other);
    return rhs && num_seqs_ == rhs->num_seqs_ &&
        is_dynamic_ == rhs->is_dynamic_ &&
        num_kv_heads_ == rhs->num_kv_heads_ &&
        packed_hist_ == rhs->packed_hist_ &&
        has_res_a_ == rhs->has_res_a_ &&
        has_res_b_ == rhs->has_res_b_ &&
        has_tree_ == rhs->has_tree_ &&
        out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int c = inputs[0].shape(1);
    Shape hs = (num_seqs_ == 1u && !packed_hist_)
        ? Shape{3, c}
        : Shape{static_cast<int>(num_seqs_), 3, c};
    return {inputs[0].shape(), hs};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2ShortConvK4RaggedCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t seq_len = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t channels = static_cast<uint32_t>(inputs[0].shape(1));
    auto [x, x_stride] = ensure_2d_strided_cuda(inputs[0], seq_len, channels, s, encoder);
    array w = ensure_row_contiguous_cuda(inputs[1], s, encoder);

    size_t idx = 2;
    uint32_t flags = (w.dtype() == float32 ? 1u : 0u);
    std::optional<array> dyn_arr;
    if (is_dynamic_) {
      dyn_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      if (dyn_arr->dtype() == float32) flags |= (1u << 1u);
    }

    std::optional<array> cu_arr;
    if (num_seqs_ > 1u) {
      cu_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
    }

    std::optional<array> ra_arr;
    uint32_t ra_stride = channels;
    if (has_res_a_) {
      auto [ra, rs] = ensure_2d_strided_cuda(inputs[idx++], seq_len, channels, s, encoder);
      ra_stride = rs;
      flags |= (1u << 2u);
      if (ra.dtype() == float32) flags |= (1u << 3u);
      ra_arr = std::move(ra);
    }

    std::optional<array> rb_arr;
    uint32_t rb_stride = channels;
    if (has_res_b_) {
      auto [rb, rs] = ensure_2d_strided_cuda(inputs[idx++], seq_len, channels, s, encoder);
      rb_stride = rs;
      flags |= (1u << 4u);
      if (rb.dtype() == float32) flags |= (1u << 5u);
      rb_arr = std::move(rb);
    }

    const uint32_t h_count = packed_hist_ ? 1u : num_seqs_;
    std::vector<array> h_arrs;
    h_arrs.reserve(h_count);
    uint32_t hist_f32_mask = 0u;
    for (uint32_t i = 0; i < h_count; ++i) {
      array h = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      if (h.dtype() == float32) hist_f32_mask |= (1u << i);
      h_arrs.push_back(std::move(h));
    }

    std::optional<array> tree_arr;
    if (has_tree_) {
      tree_arr = cu::ensure_row_contiguous_aligned<8>(inputs[idx++], s, encoder);
    }

    auto& y_out = outputs[0];
    auto& hist_out = outputs[1];
    y_out.set_data(cu::malloc_async(y_out.nbytes(), encoder));
    hist_out.set_data(cu::malloc_async(hist_out.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    if (is_dynamic_) encoder.set_input_array(*dyn_arr);
    if (num_seqs_ > 1u) encoder.set_input_array(*cu_arr);
    if (has_res_a_) encoder.set_input_array(*ra_arr);
    if (has_res_b_) encoder.set_input_array(*rb_arr);
    for (uint32_t i = 0; i < h_count; ++i) {
      encoder.set_input_array(h_arrs[i]);
    }
    if (has_tree_) encoder.set_input_array(*tree_arr);
    encoder.set_output_array(y_out);
    encoder.set_output_array(hist_out);

    Ink2SconvK4RaggedParams params{
        seq_len,
        channels,
        num_seqs_,
        is_dynamic_ ? 1u : 0u,
        num_kv_heads_,
        packed_hist_ ? 1u : 0u,
        x_stride,
        ra_stride,
        rb_stride,
        flags,
        hist_f32_mask,
        has_tree_ ? 1u : 0u};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_sconv_k4_ragged_cuda<true>"
        : "ink2_sconv_k4_ragged_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    if (is_dynamic_) args.append(*dyn_arr); else args.append<CUdeviceptr>(0);
    if (num_seqs_ > 1u) args.append(*cu_arr); else args.append<CUdeviceptr>(0);
    if (has_res_a_) args.append(*ra_arr); else args.append<CUdeviceptr>(0);
    if (has_res_b_) args.append(*rb_arr); else args.append<CUdeviceptr>(0);
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(h_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    args.append(y_out);
    args.append(hist_out);
    if (has_tree_) args.append(*tree_arr); else args.append<CUdeviceptr>(0);
    args.append_ptr(&params);

    const uint32_t gy = (channels + 255u) / 256u;
    encoder.add_kernel_node_raw(
        fn, dim3(seq_len, gy, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t num_seqs_;
  bool is_dynamic_;
  uint32_t num_kv_heads_;
  bool packed_hist_;
  bool has_res_a_;
  bool has_res_b_;
  bool has_tree_;
  Dtype out_dtype_;
};

// ============================================================================
// 7. Inkling2QrClipCuda
// ============================================================================
class Inkling2QrClipCuda final : public Primitive {
 public:
  Inkling2QrClipCuda(
      Stream s,
      uint32_t num_heads,
      uint32_t head_dim,
      uint32_t d_rel,
      float qk_thresh,
      float rel_thresh,
      float eps,
      bool has_tau,
      bool r_round_bf16,
      Dtype q_dtype)
      : Primitive(s),
        num_heads_(num_heads),
        head_dim_(head_dim),
        d_rel_(d_rel),
        qk_thresh_(qk_thresh),
        rel_thresh_(rel_thresh),
        eps_(eps),
        has_tau_(has_tau),
        r_round_bf16_(r_round_bf16),
        q_dtype_(q_dtype) {}

  DEFINE_NAME(Inkling2QrClipCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2QrClipCuda*>(&other);
    return rhs && num_heads_ == rhs->num_heads_ &&
        head_dim_ == rhs->head_dim_ &&
        d_rel_ == rhs->d_rel_ &&
        qk_thresh_ == rhs->qk_thresh_ &&
        rel_thresh_ == rhs->rel_thresh_ &&
        eps_ == rhs->eps_ &&
        has_tau_ == rhs->has_tau_ &&
        r_round_bf16_ == rhs->r_round_bf16_ &&
        q_dtype_ == rhs->q_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int t = inputs[0].shape(0);
    return {
        Shape{t, static_cast<int>(num_heads_), static_cast<int>(head_dim_)},
        Shape{t, static_cast<int>(num_heads_), static_cast<int>(d_rel_)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2QrClipCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t seq_len = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t q_dim = num_heads_ * head_dim_;
    const uint32_t r_dim = num_heads_ * d_rel_;

    auto [q_in, q_stride] = ensure_2d_strided_cuda(inputs[0], seq_len, q_dim, s, encoder);
    auto [r_in, r_stride] = ensure_2d_strided_cuda(inputs[1], seq_len, r_dim, s, encoder);
    array q_clip = ensure_row_contiguous_cuda(inputs[2], s, encoder);
    array rel_clip = ensure_row_contiguous_cuda(inputs[3], s, encoder);

    std::optional<array> tau_arr;
    uint32_t tau_f32 = 1u;
    if (has_tau_) {
      tau_arr = ensure_row_contiguous_cuda(inputs[4], s, encoder);
      tau_f32 = tau_arr->dtype() == float32 ? 1u : 0u;
    }

    auto& q_out = outputs[0];
    auto& r_out = outputs[1];
    q_out.set_data(cu::malloc_async(q_out.nbytes(), encoder));
    r_out.set_data(cu::malloc_async(r_out.nbytes(), encoder));

    encoder.set_input_array(q_in);
    encoder.set_input_array(r_in);
    encoder.set_input_array(q_clip);
    encoder.set_input_array(rel_clip);
    if (has_tau_) {
      encoder.set_input_array(*tau_arr);
    }
    encoder.set_output_array(q_out);
    encoder.set_output_array(r_out);

    const uint32_t flags =
        (q_in.dtype() == float32 ? 1u : 0u) |
        ((r_in.dtype() == float32 ? 1u : 0u) << 1u) |
        ((q_clip.dtype() == float32 ? 1u : 0u) << 2u) |
        ((rel_clip.dtype() == float32 ? 1u : 0u) << 3u) |
        ((has_tau_ ? 1u : 0u) << 4u) |
        (tau_f32 << 5u) |
        ((r_round_bf16_ ? 1u : 0u) << 6u);

    Ink2QrClipParams params{
        seq_len,
        num_heads_,
        head_dim_,
        d_rel_,
        q_stride,
        r_stride,
        qk_thresh_,
        rel_thresh_,
        eps_,
        flags,
        0u,
        0u};

    const char* entry = (q_dtype_ == float32)
        ? "ink2_qr_clip_cuda<true>"
        : "ink2_qr_clip_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(q_in);
    args.append(r_in);
    args.append(q_clip);
    args.append(rel_clip);
    if (has_tau_) args.append(*tau_arr); else args.append<CUdeviceptr>(0);
    args.append(q_out);
    args.append(r_out);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(seq_len, num_heads_, 1), dim3(32, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t num_heads_;
  uint32_t head_dim_;
  uint32_t d_rel_;
  float qk_thresh_;
  float rel_thresh_;
  float eps_;
  bool has_tau_;
  bool r_round_bf16_;
  Dtype q_dtype_;
};

// ============================================================================
// 8. Inkling2ShortConvK4KvPrepCuda
// ============================================================================
class Inkling2ShortConvK4KvPrepCuda final : public Primitive {
 public:
  Inkling2ShortConvK4KvPrepCuda(
      Stream s,
      uint32_t num_kv_heads,
      uint32_t head_dim,
      uint32_t num_seqs,
      bool is_dynamic,
      bool packed_hist,
      bool has_tree,
      float qk_thresh,
      float v_eps,
      float l2_eps,
      Dtype out_dtype)
      : Primitive(s),
        num_kv_heads_(num_kv_heads),
        head_dim_(head_dim),
        num_seqs_(num_seqs),
        is_dynamic_(is_dynamic),
        packed_hist_(packed_hist),
        has_tree_(has_tree),
        qk_thresh_(qk_thresh),
        v_eps_(v_eps),
        l2_eps_(l2_eps),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2ShortConvK4KvPrepCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2ShortConvK4KvPrepCuda*>(&other);
    return rhs && num_kv_heads_ == rhs->num_kv_heads_ &&
        head_dim_ == rhs->head_dim_ &&
        num_seqs_ == rhs->num_seqs_ &&
        is_dynamic_ == rhs->is_dynamic_ &&
        packed_hist_ == rhs->packed_hist_ &&
        has_tree_ == rhs->has_tree_ &&
        qk_thresh_ == rhs->qk_thresh_ &&
        v_eps_ == rhs->v_eps_ &&
        l2_eps_ == rhs->l2_eps_ &&
        out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int t = inputs[0].shape(0);
    const int kv_dim = static_cast<int>(num_kv_heads_ * head_dim_);
    Shape kv_s{t, static_cast<int>(num_kv_heads_), static_cast<int>(head_dim_)};
    Shape hs = (num_seqs_ == 1u && !packed_hist_)
        ? Shape{3, kv_dim}
        : Shape{static_cast<int>(num_seqs_), 3, kv_dim};
    return {kv_s, kv_s, hs, hs};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2ShortConvK4KvPrepCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t seq_len = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t kv_dim = num_kv_heads_ * head_dim_;

    auto [k_in, k_stride] = ensure_2d_strided_cuda(inputs[0], seq_len, kv_dim, s, encoder);
    auto [v_in, v_stride] = ensure_2d_strided_cuda(inputs[1], seq_len, kv_dim, s, encoder);
    array kw = ensure_row_contiguous_cuda(inputs[2], s, encoder);
    array vw = ensure_row_contiguous_cuda(inputs[3], s, encoder);

    size_t idx = 4;
    std::optional<array> dk_arr;
    std::optional<array> dv_arr;
    uint32_t dk_f32 = 1u;
    uint32_t dv_f32 = 1u;
    if (is_dynamic_) {
      dk_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dv_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dk_f32 = dk_arr->dtype() == float32 ? 1u : 0u;
      dv_f32 = dv_arr->dtype() == float32 ? 1u : 0u;
    }

    std::optional<array> cu_arr;
    if (num_seqs_ > 1u) {
      cu_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
    }

    const uint32_t h_count = packed_hist_ ? 1u : num_seqs_;
    std::vector<array> kh_arrs;
    kh_arrs.reserve(h_count);
    uint32_t kh_mask = 0u;
    uint32_t kh_strides[4] = {kv_dim, kv_dim, kv_dim, kv_dim};
    for (uint32_t i = 0; i < h_count; ++i) {
      if (packed_hist_) {
        array kh = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
        if (kh.dtype() == float32) kh_mask |= (1u << i);
        kh_arrs.push_back(std::move(kh));
      } else {
        auto [kh, ks] = ensure_2d_strided_cuda(inputs[idx++], 3u, kv_dim, s, encoder);
        if (kh.dtype() == float32) kh_mask |= (1u << i);
        kh_strides[i] = ks;
        kh_arrs.push_back(std::move(kh));
      }
    }

    std::vector<array> vh_arrs;
    vh_arrs.reserve(h_count);
    uint32_t vh_mask = 0u;
    uint32_t vh_strides[4] = {kv_dim, kv_dim, kv_dim, kv_dim};
    for (uint32_t i = 0; i < h_count; ++i) {
      if (packed_hist_) {
        array vh = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
        if (vh.dtype() == float32) vh_mask |= (1u << i);
        vh_arrs.push_back(std::move(vh));
      } else {
        auto [vh, vs] = ensure_2d_strided_cuda(inputs[idx++], 3u, kv_dim, s, encoder);
        if (vh.dtype() == float32) vh_mask |= (1u << i);
        vh_strides[i] = vs;
        vh_arrs.push_back(std::move(vh));
      }
    }

    std::optional<array> tree_arr;
    if (has_tree_) {
      tree_arr = cu::ensure_row_contiguous_aligned<8>(inputs[idx++], s, encoder);
    }

    for (size_t i = 0; i < 4; ++i) {
      outputs[i].set_data(cu::malloc_async(outputs[i].nbytes(), encoder));
    }

    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(kw);
    encoder.set_input_array(vw);
    if (is_dynamic_) {
      encoder.set_input_array(*dk_arr);
      encoder.set_input_array(*dv_arr);
    }
    if (num_seqs_ > 1u) {
      encoder.set_input_array(*cu_arr);
    }
    for (uint32_t i = 0; i < h_count; ++i) {
      encoder.set_input_array(kh_arrs[i]);
      encoder.set_input_array(vh_arrs[i]);
    }
    if (has_tree_) {
      encoder.set_input_array(*tree_arr);
    }
    for (size_t i = 0; i < 4; ++i) {
      encoder.set_output_array(outputs[i]);
    }

    const uint32_t flags =
        (kw.dtype() == float32 ? 1u : 0u) |
        ((vw.dtype() == float32 ? 1u : 0u) << 1u) |
        (dk_f32 << 2u) |
        (dv_f32 << 3u);

    Ink2SconvK4KvPrepParams params{
        seq_len,
        num_kv_heads_,
        head_dim_,
        num_seqs_,
        k_stride,
        v_stride,
        qk_thresh_,
        v_eps_,
        l2_eps_,
        is_dynamic_ ? 1u : 0u,
        packed_hist_ ? 1u : 0u,
        flags,
        kh_mask,
        vh_mask,
        has_tree_ ? 1u : 0u,
        0u,
        {kh_strides[0], kh_strides[1], kh_strides[2], kh_strides[3]},
        {vh_strides[0], vh_strides[1], vh_strides[2], vh_strides[3]}};

    const char* entry = (out_dtype_ == float32)
        ? "ink2_sconv_k4_kv_prep_cuda<true>"
        : "ink2_sconv_k4_kv_prep_cuda<false>";
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(k_in);
    args.append(v_in);
    args.append(kw);
    args.append(vw);
    if (is_dynamic_) {
      args.append(*dk_arr);
      args.append(*dv_arr);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    if (num_seqs_ > 1u) args.append(*cu_arr); else args.append<CUdeviceptr>(0);
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(kh_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(vh_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append(outputs[3]);
    if (has_tree_) args.append(*tree_arr); else args.append<CUdeviceptr>(0);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(seq_len, 2u * num_kv_heads_, 1), dim3(32, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t num_kv_heads_;
  uint32_t head_dim_;
  uint32_t num_seqs_;
  bool is_dynamic_;
  bool packed_hist_;
  bool has_tree_;
  float qk_thresh_;
  float v_eps_;
  float l2_eps_;
  Dtype out_dtype_;
};

// ============================================================================
// 9. Inkling2ShortConvK4KvPrepPagedCuda
// ============================================================================
class Inkling2ShortConvK4KvPrepPagedCuda final : public Primitive {
 public:
  Inkling2ShortConvK4KvPrepPagedCuda(
      Stream s,
      uint32_t num_kv_heads,
      uint32_t head_dim,
      uint32_t num_seqs,
      uint32_t block_size,
      uint32_t kv_mode,
      bool is_dynamic,
      bool packed_hist,
      bool has_tree,
      float qk_thresh,
      float v_eps,
      float l2_eps)
      : Primitive(s),
        num_kv_heads_(num_kv_heads),
        head_dim_(head_dim),
        num_seqs_(num_seqs),
        block_size_(block_size),
        kv_mode_(kv_mode),
        is_dynamic_(is_dynamic),
        packed_hist_(packed_hist),
        has_tree_(has_tree),
        qk_thresh_(qk_thresh),
        v_eps_(v_eps),
        l2_eps_(l2_eps) {}

  DEFINE_NAME(Inkling2ShortConvK4KvPrepPagedCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Inkling2ShortConvK4KvPrepPagedCuda*>(&other);
    return rhs && num_kv_heads_ == rhs->num_kv_heads_ &&
        head_dim_ == rhs->head_dim_ &&
        num_seqs_ == rhs->num_seqs_ &&
        block_size_ == rhs->block_size_ &&
        kv_mode_ == rhs->kv_mode_ &&
        is_dynamic_ == rhs->is_dynamic_ &&
        packed_hist_ == rhs->packed_hist_ &&
        has_tree_ == rhs->has_tree_ &&
        qk_thresh_ == rhs->qk_thresh_ &&
        v_eps_ == rhs->v_eps_ &&
        l2_eps_ == rhs->l2_eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int kv_dim = static_cast<int>(num_kv_heads_ * head_dim_);
    Shape hs = (num_seqs_ == 1u && !packed_hist_)
        ? Shape{3, kv_dim}
        : Shape{static_cast<int>(num_seqs_), 3, kv_dim};
    return {
        inputs[4].shape(),
        inputs[5].shape(),
        inputs[6].shape(),
        inputs[7].shape(),
        hs,
        hs};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2ShortConvK4KvPrepPagedCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t seq_len = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t kv_dim = num_kv_heads_ * head_dim_;

    const array& k_pool = inputs[4];
    const array& v_pool = inputs[5];
    const array& k_scale = inputs[6];
    const array& v_scale = inputs[7];
    const array& slot_mapping = inputs[8];

    if (slot_mapping.shape(0) != static_cast<int>(seq_len) ||
        slot_mapping.dtype() != int64) {
      throw std::invalid_argument(
          "Inkling2ShortConvK4KvPrepPagedCuda: invalid slot_mapping shape or dtype");
    }

    // Validate slot_mapping bounds on host BEFORE staging kernel inputs/outputs,
    // since `read_or_cache_i64_slot_bounds` may commit `encoder` for non-ready metadata.
    const bool slots_copied = !slot_mapping.flags().row_contiguous;
    array slots = ensure_row_contiguous_cuda(slot_mapping, s, encoder);
    if (seq_len > 0u) {
      const I64SlotBounds bounds = read_or_cache_i64_slot_bounds(slots, encoder);
      const int64_t pool_capacity =
          static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size_);
      if (bounds.max_slot >= pool_capacity) {
        throw std::invalid_argument(
            "Inkling2ShortConvK4KvPrepPagedCuda: slot_mapping exceeds pool capacity");
      }
    }
    if (cu::get_use_cuda_graphs()) {
      // Only flush the active CUDA graph if one of these KV pool buffers was
      // already read by an uncommitted attention node (prevents WAR without
      // shattering a 48-visit step into 48 single-layer graphs).
      commit_if_kv_pool_read(
          encoder, k_pool, v_pool,
          kv_mode_ == 0u ? &k_scale : nullptr,
          kv_mode_ == 0u ? &v_scale : nullptr);
    }
    if (slots_copied) {
      encoder.add_temporary(slots);
    }

    auto [k_in, k_stride] = ensure_2d_strided_cuda(inputs[0], seq_len, kv_dim, s, encoder);
    auto [v_in, v_stride] = ensure_2d_strided_cuda(inputs[1], seq_len, kv_dim, s, encoder);
    array kw = ensure_row_contiguous_cuda(inputs[2], s, encoder);
    array vw = ensure_row_contiguous_cuda(inputs[3], s, encoder);

    size_t idx = 9;
    std::optional<array> dk_arr;
    std::optional<array> dv_arr;
    uint32_t dk_f32 = 1u;
    uint32_t dv_f32 = 1u;
    if (is_dynamic_) {
      dk_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dv_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dk_f32 = dk_arr->dtype() == float32 ? 1u : 0u;
      dv_f32 = dv_arr->dtype() == float32 ? 1u : 0u;
    }

    std::optional<array> cu_arr;
    if (num_seqs_ > 1u) {
      cu_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
    }

    const uint32_t h_count = packed_hist_ ? 1u : num_seqs_;
    std::vector<array> kh_arrs;
    kh_arrs.reserve(h_count);
    uint32_t kh_mask = 0u;
    uint32_t kh_strides[4] = {kv_dim, kv_dim, kv_dim, kv_dim};
    for (uint32_t i = 0; i < h_count; ++i) {
      if (packed_hist_) {
        array kh = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
        if (kh.dtype() == float32) kh_mask |= (1u << i);
        kh_arrs.push_back(std::move(kh));
      } else {
        auto [kh, ks] = ensure_2d_strided_cuda(inputs[idx++], 3u, kv_dim, s, encoder);
        if (kh.dtype() == float32) kh_mask |= (1u << i);
        kh_strides[i] = ks;
        kh_arrs.push_back(std::move(kh));
      }
    }

    std::vector<array> vh_arrs;
    vh_arrs.reserve(h_count);
    uint32_t vh_mask = 0u;
    uint32_t vh_strides[4] = {kv_dim, kv_dim, kv_dim, kv_dim};
    for (uint32_t i = 0; i < h_count; ++i) {
      if (packed_hist_) {
        array vh = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
        if (vh.dtype() == float32) vh_mask |= (1u << i);
        vh_arrs.push_back(std::move(vh));
      } else {
        auto [vh, vs] = ensure_2d_strided_cuda(inputs[idx++], 3u, kv_dim, s, encoder);
        if (vh.dtype() == float32) vh_mask |= (1u << i);
        vh_strides[i] = vs;
        vh_arrs.push_back(std::move(vh));
      }
    }

    std::optional<array> tree_arr;
    if (has_tree_) {
      tree_arr = cu::ensure_row_contiguous_aligned<8>(inputs[idx++], s, encoder);
    }

    // Alias pool & scale outputs in-place; NEVER call set_input_array on aliased buffers!
    outputs[0].copy_shared_buffer(k_pool);
    outputs[1].copy_shared_buffer(v_pool);
    outputs[2].copy_shared_buffer(k_scale);
    outputs[3].copy_shared_buffer(v_scale);
    outputs[4].set_data(cu::malloc_async(outputs[4].nbytes(), encoder));
    outputs[5].set_data(cu::malloc_async(outputs[5].nbytes(), encoder));

    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(kw);
    encoder.set_input_array(vw);
    if (is_dynamic_) {
      encoder.set_input_array(*dk_arr);
      encoder.set_input_array(*dv_arr);
    }
    if (num_seqs_ > 1u) {
      encoder.set_input_array(*cu_arr);
    }
    for (uint32_t i = 0; i < h_count; ++i) {
      encoder.set_input_array(kh_arrs[i]);
      encoder.set_input_array(vh_arrs[i]);
    }
    encoder.set_input_array(slots);
    if (has_tree_) {
      encoder.set_input_array(*tree_arr);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    if (kv_mode_ == 0u) {
      encoder.set_output_array(outputs[2]);
      encoder.set_output_array(outputs[3]);
    }
    encoder.set_output_array(outputs[4]);
    encoder.set_output_array(outputs[5]);

    const uint32_t flags =
        (kw.dtype() == float32 ? 1u : 0u) |
        ((vw.dtype() == float32 ? 1u : 0u) << 1u) |
        (dk_f32 << 2u) |
        (dv_f32 << 3u) |
        ((has_tree_ ? 1u : 0u) << 4u);

    Ink2SconvK4KvPrepPagedParams params{
        seq_len,
        num_kv_heads_,
        head_dim_,
        num_seqs_,
        k_stride,
        v_stride,
        qk_thresh_,
        v_eps_,
        l2_eps_,
        is_dynamic_ ? 1u : 0u,
        packed_hist_ ? 1u : 0u,
        flags,
        kh_mask,
        vh_mask,
        block_size_,
        kv_mode_,
        {kh_strides[0], kh_strides[1], kh_strides[2], kh_strides[3]},
        {vh_strides[0], vh_strides[1], vh_strides[2], vh_strides[3]}};

    const bool use_tile32 = seq_len >= 32u && kv_mode_ == 0u &&
        block_size_ == 32u && head_dim_ == 128u &&
        is_ptr_aligned(outputs[1], 16u);
    CUfunction fn = paged_ops_kernel(
        encoder.device(),
        use_tile32 ? "ink2_sconv_k4_kv_prep_paged_i8_tile32_cuda"
                   : "ink2_sconv_k4_kv_prep_paged_cuda");

    cu::KernelArgs args;
    args.append(k_in);
    args.append(v_in);
    args.append(kw);
    args.append(vw);
    if (is_dynamic_) {
      args.append(*dk_arr);
      args.append(*dv_arr);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    if (num_seqs_ > 1u) args.append(*cu_arr); else args.append<CUdeviceptr>(0);
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(kh_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(vh_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    args.append(outputs[4]);
    args.append(outputs[5]);
    args.append(outputs[0]);
    args.append(outputs[1]);
    if (kv_mode_ == 0u) {
      args.append(outputs[2]);
      args.append(outputs[3]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(slots);
    if (has_tree_) args.append(*tree_arr); else args.append<CUdeviceptr>(0);
    args.append_ptr(&params);

    if (use_tile32) {
      encoder.add_kernel_node_raw(
          fn,
          dim3((seq_len + 31u) / 32u, 2u * num_kv_heads_, 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());
    } else {
      encoder.add_kernel_node_raw(
          fn, dim3(seq_len, 2u * num_kv_heads_, 1), dim3(32, 1, 1), {}, 0, args.args());
    }
  }

 private:
  uint32_t num_kv_heads_;
  uint32_t head_dim_;
  uint32_t num_seqs_;
  uint32_t block_size_;
  uint32_t kv_mode_;
  bool is_dynamic_;
  bool packed_hist_;
  bool has_tree_;
  float qk_thresh_;
  float v_eps_;
  float l2_eps_;
};

// ============================================================================
// 10. Inkling2QrClipSconvK4KvPrepPagedCuda
// ============================================================================
class Inkling2QrClipSconvK4KvPrepPagedCuda final : public Primitive {
 public:
  Inkling2QrClipSconvK4KvPrepPagedCuda(
      Stream s,
      uint32_t num_q_heads,
      uint32_t num_kv_heads,
      uint32_t head_dim,
      uint32_t d_rel,
      uint32_t num_seqs,
      uint32_t block_size,
      uint32_t kv_mode,
      bool has_tau,
      bool r_round_bf16,
      bool is_dynamic,
      bool packed_hist,
      bool has_tree,
      float qk_thresh,
      float rel_thresh,
      float v_eps,
      float l2_eps)
      : Primitive(s),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_dim_(head_dim),
        d_rel_(d_rel),
        num_seqs_(num_seqs),
        block_size_(block_size),
        kv_mode_(kv_mode),
        has_tau_(has_tau),
        r_round_bf16_(r_round_bf16),
        is_dynamic_(is_dynamic),
        packed_hist_(packed_hist),
        has_tree_(has_tree),
        qk_thresh_(qk_thresh),
        rel_thresh_(rel_thresh),
        v_eps_(v_eps),
        l2_eps_(l2_eps) {}

  DEFINE_NAME(Inkling2QrClipSconvK4KvPrepPagedCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Inkling2QrClipSconvK4KvPrepPagedCuda*>(&other);
    return rhs && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ &&
        head_dim_ == rhs->head_dim_ &&
        d_rel_ == rhs->d_rel_ &&
        num_seqs_ == rhs->num_seqs_ &&
        block_size_ == rhs->block_size_ &&
        kv_mode_ == rhs->kv_mode_ &&
        has_tau_ == rhs->has_tau_ &&
        r_round_bf16_ == rhs->r_round_bf16_ &&
        is_dynamic_ == rhs->is_dynamic_ &&
        packed_hist_ == rhs->packed_hist_ &&
        has_tree_ == rhs->has_tree_ &&
        qk_thresh_ == rhs->qk_thresh_ &&
        rel_thresh_ == rhs->rel_thresh_ &&
        v_eps_ == rhs->v_eps_ &&
        l2_eps_ == rhs->l2_eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int t = inputs[0].shape(0);
    const int kv_dim = static_cast<int>(num_kv_heads_ * head_dim_);
    Shape hs = (num_seqs_ == 1u && !packed_hist_)
        ? Shape{3, kv_dim}
        : Shape{static_cast<int>(num_seqs_), 3, kv_dim};
    return {
        Shape{t, static_cast<int>(num_q_heads_), static_cast<int>(head_dim_)},
        Shape{t, static_cast<int>(num_q_heads_), static_cast<int>(d_rel_)},
        inputs[8].shape(),
        inputs[9].shape(),
        inputs[10].shape(),
        inputs[11].shape(),
        hs,
        hs};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2QrClipSconvK4KvPrepPagedCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t seq_len = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t q_dim = num_q_heads_ * head_dim_;
    const uint32_t r_dim = num_q_heads_ * d_rel_;
    const uint32_t kv_dim = num_kv_heads_ * head_dim_;

    const array& k_pool = inputs[8];
    const array& v_pool = inputs[9];
    const array& k_scale = inputs[10];
    const array& v_scale = inputs[11];
    const array& slot_mapping = inputs[12];

    if (slot_mapping.shape(0) != static_cast<int>(seq_len) ||
        slot_mapping.dtype() != int64) {
      throw std::invalid_argument(
          "Inkling2QrClipSconvK4KvPrepPagedCuda: invalid slot_mapping shape or dtype");
    }

    const bool slots_copied = !slot_mapping.flags().row_contiguous;
    array slots = ensure_row_contiguous_cuda(slot_mapping, s, encoder);
    if (seq_len > 0u) {
      const I64SlotBounds bounds = read_or_cache_i64_slot_bounds(slots, encoder);
      const int64_t pool_capacity =
          static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size_);
      if (bounds.max_slot >= pool_capacity) {
        throw std::invalid_argument(
            "Inkling2QrClipSconvK4KvPrepPagedCuda: slot_mapping exceeds pool capacity");
      }
    }
    if (cu::get_use_cuda_graphs()) {
      // Only flush the active CUDA graph if one of these KV pool buffers was
      // already read by an uncommitted attention node (prevents WAR without
      // shattering a 48-visit step into 48 single-layer graphs).
      commit_if_kv_pool_read(
          encoder, k_pool, v_pool,
          kv_mode_ == 0u ? &k_scale : nullptr,
          kv_mode_ == 0u ? &v_scale : nullptr);
    }
    if (slots_copied) {
      encoder.add_temporary(slots);
    }

    auto [q_in, q_stride] = ensure_2d_strided_cuda(inputs[0], seq_len, q_dim, s, encoder);
    auto [r_in, r_stride] = ensure_2d_strided_cuda(inputs[1], seq_len, r_dim, s, encoder);
    array q_clip = ensure_row_contiguous_cuda(inputs[2], s, encoder);
    array rel_clip = ensure_row_contiguous_cuda(inputs[3], s, encoder);

    auto [k_in, k_stride] = ensure_2d_strided_cuda(inputs[4], seq_len, kv_dim, s, encoder);
    auto [v_in, v_stride] = ensure_2d_strided_cuda(inputs[5], seq_len, kv_dim, s, encoder);
    array kw = ensure_row_contiguous_cuda(inputs[6], s, encoder);
    array vw = ensure_row_contiguous_cuda(inputs[7], s, encoder);

    size_t idx = 13;
    std::optional<array> tau_arr;
    uint32_t tau_f32 = 1u;
    if (has_tau_) {
      tau_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      tau_f32 = tau_arr->dtype() == float32 ? 1u : 0u;
    }

    std::optional<array> dk_arr;
    std::optional<array> dv_arr;
    uint32_t dk_f32 = 1u;
    uint32_t dv_f32 = 1u;
    if (is_dynamic_) {
      dk_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dv_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      dk_f32 = dk_arr->dtype() == float32 ? 1u : 0u;
      dv_f32 = dv_arr->dtype() == float32 ? 1u : 0u;
    }

    std::optional<array> cu_arr;
    if (num_seqs_ > 1u) {
      cu_arr = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
    }

    const uint32_t h_count = packed_hist_ ? 1u : num_seqs_;
    std::vector<array> kh_arrs;
    kh_arrs.reserve(h_count);
    uint32_t kh_mask = 0u;
    uint32_t kh_strides[4] = {kv_dim, kv_dim, kv_dim, kv_dim};
    for (uint32_t i = 0; i < h_count; ++i) {
      if (packed_hist_) {
        array kh = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
        if (kh.dtype() == float32) kh_mask |= (1u << i);
        kh_arrs.push_back(std::move(kh));
      } else {
        auto [kh, ks] = ensure_2d_strided_cuda(inputs[idx++], 3u, kv_dim, s, encoder);
        if (kh.dtype() == float32) kh_mask |= (1u << i);
        kh_strides[i] = ks;
        kh_arrs.push_back(std::move(kh));
      }
    }

    std::vector<array> vh_arrs;
    vh_arrs.reserve(h_count);
    uint32_t vh_mask = 0u;
    uint32_t vh_strides[4] = {kv_dim, kv_dim, kv_dim, kv_dim};
    for (uint32_t i = 0; i < h_count; ++i) {
      if (packed_hist_) {
        array vh = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
        if (vh.dtype() == float32) vh_mask |= (1u << i);
        vh_arrs.push_back(std::move(vh));
      } else {
        auto [vh, vs] = ensure_2d_strided_cuda(inputs[idx++], 3u, kv_dim, s, encoder);
        if (vh.dtype() == float32) vh_mask |= (1u << i);
        vh_strides[i] = vs;
        vh_arrs.push_back(std::move(vh));
      }
    }

    std::optional<array> tree_arr;
    if (has_tree_) {
      tree_arr = cu::ensure_row_contiguous_aligned<8>(inputs[idx++], s, encoder);
    }

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    // Alias pool & scale outputs in-place; NEVER set_input_array on aliased buffers!
    outputs[2].copy_shared_buffer(k_pool);
    outputs[3].copy_shared_buffer(v_pool);
    outputs[4].copy_shared_buffer(k_scale);
    outputs[5].copy_shared_buffer(v_scale);
    outputs[6].set_data(cu::malloc_async(outputs[6].nbytes(), encoder));
    outputs[7].set_data(cu::malloc_async(outputs[7].nbytes(), encoder));

    encoder.set_input_array(q_in);
    encoder.set_input_array(r_in);
    encoder.set_input_array(q_clip);
    encoder.set_input_array(rel_clip);
    if (has_tau_) encoder.set_input_array(*tau_arr);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(kw);
    encoder.set_input_array(vw);
    if (is_dynamic_) {
      encoder.set_input_array(*dk_arr);
      encoder.set_input_array(*dv_arr);
    }
    if (num_seqs_ > 1u) encoder.set_input_array(*cu_arr);
    for (uint32_t i = 0; i < h_count; ++i) {
      encoder.set_input_array(kh_arrs[i]);
      encoder.set_input_array(vh_arrs[i]);
    }
    encoder.set_input_array(slots);
    if (has_tree_) encoder.set_input_array(*tree_arr);

    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    encoder.set_output_array(outputs[3]);
    if (kv_mode_ == 0u) {
      encoder.set_output_array(outputs[4]);
      encoder.set_output_array(outputs[5]);
    }
    encoder.set_output_array(outputs[6]);
    encoder.set_output_array(outputs[7]);

    const uint32_t qr_flags =
        (q_in.dtype() == float32 ? 1u : 0u) |
        ((r_in.dtype() == float32 ? 1u : 0u) << 1u) |
        ((q_clip.dtype() == float32 ? 1u : 0u) << 2u) |
        ((rel_clip.dtype() == float32 ? 1u : 0u) << 3u) |
        ((has_tau_ ? 1u : 0u) << 4u) |
        (tau_f32 << 5u) |
        ((r_round_bf16_ ? 1u : 0u) << 6u);
    const uint32_t kv_flags =
        (kw.dtype() == float32 ? 1u : 0u) |
        ((vw.dtype() == float32 ? 1u : 0u) << 1u) |
        (dk_f32 << 2u) |
        (dv_f32 << 3u) |
        ((has_tree_ ? 1u : 0u) << 4u);

    Ink2QrClipSconvK4KvPrepPagedParams params{
        Ink2QrClipParams{
            seq_len,
            num_q_heads_,
            head_dim_,
            d_rel_,
            q_stride,
            r_stride,
            qk_thresh_,
            rel_thresh_,
            l2_eps_,
            qr_flags,
            0u,
            0u},
        Ink2SconvK4KvPrepPagedParams{
            seq_len,
            num_kv_heads_,
            head_dim_,
            num_seqs_,
            k_stride,
            v_stride,
            qk_thresh_,
            v_eps_,
            l2_eps_,
            is_dynamic_ ? 1u : 0u,
            packed_hist_ ? 1u : 0u,
            kv_flags,
            kh_mask,
            vh_mask,
            block_size_,
            kv_mode_,
            {kh_strides[0], kh_strides[1], kh_strides[2], kh_strides[3]},
            {vh_strides[0], vh_strides[1], vh_strides[2], vh_strides[3]}}};

    const bool use_tile32 = seq_len >= 32u && kv_mode_ == 0u &&
        block_size_ == 32u && head_dim_ == 128u &&
        is_ptr_aligned(outputs[3], 16u);
    CUfunction fn = paged_ops_kernel(
        encoder.device(),
        use_tile32 ? "ink2_qr_clip_sconv_k4_kv_prep_paged_i8_tile32_cuda"
                   : "ink2_qr_clip_sconv_k4_kv_prep_paged_cuda");

    cu::KernelArgs args;
    args.append(q_in);
    args.append(r_in);
    args.append(q_clip);
    args.append(rel_clip);
    if (has_tau_) args.append(*tau_arr); else args.append<CUdeviceptr>(0);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(k_in);
    args.append(v_in);
    args.append(kw);
    args.append(vw);
    if (is_dynamic_) {
      args.append(*dk_arr);
      args.append(*dv_arr);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    if (num_seqs_ > 1u) args.append(*cu_arr); else args.append<CUdeviceptr>(0);
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(kh_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(vh_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    args.append(outputs[6]);
    args.append(outputs[7]);
    args.append(outputs[2]);
    args.append(outputs[3]);
    if (kv_mode_ == 0u) {
      args.append(outputs[4]);
      args.append(outputs[5]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(slots);
    if (has_tree_) args.append(*tree_arr); else args.append<CUdeviceptr>(0);
    args.append_ptr(&params);

    if (use_tile32) {
      encoder.add_kernel_node_raw(
          fn,
          dim3((seq_len + 31u) / 32u, num_q_heads_ + 2u * num_kv_heads_, 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());
    } else {
      encoder.add_kernel_node_raw(
          fn,
          dim3(seq_len, num_q_heads_ + 2u * num_kv_heads_, 1),
          dim3(32, 1, 1),
          {},
          0,
          args.args());
    }
  }

 private:
  uint32_t num_q_heads_;
  uint32_t num_kv_heads_;
  uint32_t head_dim_;
  uint32_t d_rel_;
  uint32_t num_seqs_;
  uint32_t block_size_;
  uint32_t kv_mode_;
  bool has_tau_;
  bool r_round_bf16_;
  bool is_dynamic_;
  bool packed_hist_;
  bool has_tree_;
  float qk_thresh_;
  float rel_thresh_;
  float v_eps_;
  float l2_eps_;
};

// ============================================================================
// 11. Inkling2PagedKvPathCommitCuda
// ============================================================================
class Inkling2PagedKvPathCommitCuda final : public Primitive {
 public:
  Inkling2PagedKvPathCommitCuda(
      Stream s,
      uint32_t num_kv_heads,
      uint32_t head_dim,
      uint32_t block_size,
      uint32_t kv_mode)
      : Primitive(s),
        num_kv_heads_(num_kv_heads),
        head_dim_(head_dim),
        block_size_(block_size),
        kv_mode_(kv_mode) {}

  DEFINE_NAME(Inkling2PagedKvPathCommitCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Inkling2PagedKvPathCommitCuda*>(&other);
    return rhs && num_kv_heads_ == rhs->num_kv_heads_ &&
        head_dim_ == rhs->head_dim_ &&
        block_size_ == rhs->block_size_ &&
        kv_mode_ == rhs->kv_mode_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {
        inputs[0].shape(),
        inputs[1].shape(),
        inputs[2].shape(),
        inputs[3].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2PagedKvPathCommitCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const array& k_pool = inputs[0];
    const array& v_pool = inputs[1];
    const array& k_scale = inputs[2];
    const array& v_scale = inputs[3];
    const array& src_slots = inputs[4];
    const array& dst_slots = inputs[5];

    // Alias pool & scale outputs in-place; NEVER set_input_array on aliased buffers!
    outputs[0].copy_shared_buffer(k_pool);
    outputs[1].copy_shared_buffer(v_pool);
    outputs[2].copy_shared_buffer(k_scale);
    outputs[3].copy_shared_buffer(v_scale);

    const uint32_t num_copies = static_cast<uint32_t>(src_slots.shape(0));
    if (num_copies == 0u) {
      return;
    }

    const bool src_copied = !src_slots.flags().row_contiguous;
    const bool dst_copied = !dst_slots.flags().row_contiguous;
    array src_c = ensure_row_contiguous_cuda(src_slots, s, encoder);
    array dst_c = ensure_row_contiguous_cuda(dst_slots, s, encoder);

    const int64_t pool_capacity =
        static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size_);
    const I64SlotBounds src_bounds = read_or_cache_i64_slot_bounds(src_c, encoder);
    const I64SlotBounds dst_bounds = read_or_cache_i64_slot_bounds(dst_c, encoder);
    if (src_bounds.min_slot < 0 || dst_bounds.min_slot < 0 ||
        src_bounds.max_slot >= pool_capacity || dst_bounds.max_slot >= pool_capacity) {
      throw std::invalid_argument(
          "Inkling2PagedKvPathCommitCuda: slot index out of pool bounds");
    }
    const bool has_scales =
        (kv_mode_ == 0u || kv_mode_ == 3u || kv_mode_ == 4u);
    if (cu::get_use_cuda_graphs()) {
      // Only flush the active CUDA graph if one of these KV pool buffers was
      // already read by an uncommitted attention node (prevents WAR without
      // shattering 48-visit tree compaction into 48 single-layer graphs).
      commit_if_kv_pool_read(
          encoder, k_pool, v_pool,
          has_scales ? &k_scale : nullptr,
          has_scales ? &v_scale : nullptr);
    }
    if (src_copied) encoder.add_temporary(src_c);
    if (dst_copied) encoder.add_temporary(dst_c);

    encoder.set_input_array(src_c);
    encoder.set_input_array(dst_c);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    if (has_scales) {
      encoder.set_output_array(outputs[2]);
      encoder.set_output_array(outputs[3]);
    }

    Ink2PagedKvPathCommitParams params{
        num_copies,
        num_kv_heads_,
        head_dim_,
        block_size_,
        kv_mode_,
        0u,
        static_cast<uint64_t>(pool_capacity)};

    CUfunction fn = paged_ops_kernel(
        encoder.device(), "ink2_paged_kv_path_commit_cuda");

    cu::KernelArgs args;
    args.append(outputs[0]);
    args.append(outputs[1]);
    if (has_scales) {
      args.append(outputs[2]);
      args.append(outputs[3]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(src_c);
    args.append(dst_c);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(num_kv_heads_, 1, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t num_kv_heads_;
  uint32_t head_dim_;
  uint32_t block_size_;
  uint32_t kv_mode_;
};

// ============================================================================
// 11b. Inkling2PagedKvPathCommitBatchCuda
//      Batched multi-layer in-place KV slot compaction: processes up to 64
//      layers per single CUDA launch via by-value device pointer table (100%
//      CUDA-Graph safe, 0 H2D memcpy, 0 temporary allocations).
// ============================================================================
class Inkling2PagedKvPathCommitBatchCuda final : public Primitive {
 public:
  Inkling2PagedKvPathCommitBatchCuda(
      Stream s,
      size_t num_layers,
      uint32_t num_kv_heads,
      uint32_t head_dim,
      uint32_t block_size,
      uint32_t kv_mode)
      : Primitive(s),
        num_layers_(num_layers),
        num_kv_heads_(num_kv_heads),
        head_dim_(head_dim),
        block_size_(block_size),
        kv_mode_(kv_mode),
        has_scales_(kv_mode == 0u || kv_mode == 3u || kv_mode == 4u) {}

  DEFINE_NAME(Inkling2PagedKvPathCommitBatchCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Inkling2PagedKvPathCommitBatchCuda*>(&other);
    return rhs != nullptr && num_layers_ == rhs->num_layers_ &&
        num_kv_heads_ == rhs->num_kv_heads_ &&
        head_dim_ == rhs->head_dim_ &&
        block_size_ == rhs->block_size_ &&
        kv_mode_ == rhs->kv_mode_ &&
        has_scales_ == rhs->has_scales_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const size_t n_pools = num_layers_ * (has_scales_ ? 4u : 2u);
    std::vector<Shape> shapes;
    shapes.reserve(n_pools);
    for (size_t i = 0; i < n_pools; ++i) {
      shapes.push_back(inputs[i].shape());
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2PagedKvPathCommitBatchCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    const size_t stride = has_scales_ ? 4u : 2u;
    const size_t n_pools = num_layers_ * stride;
    if (num_layers_ == 0u || inputs.size() != n_pools + 2u ||
        outputs.size() != n_pools) {
      throw std::invalid_argument(
          "Inkling2PagedKvPathCommitBatchCuda: invalid arity");
    }

    // Alias pool & scale outputs in-place; NEVER set_input_array on aliased buffers!
    for (size_t i = 0; i < n_pools; ++i) {
      outputs[i].copy_shared_buffer(inputs[i]);
    }

    const array& src_slots = inputs[n_pools];
    const array& dst_slots = inputs[n_pools + 1u];
    const uint32_t num_copies = static_cast<uint32_t>(src_slots.shape(0));
    if (num_copies == 0u) {
      return;
    }

    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const bool src_copied = !src_slots.flags().row_contiguous;
    const bool dst_copied = !dst_slots.flags().row_contiguous;
    array src_c = ensure_row_contiguous_cuda(src_slots, s, encoder);
    array dst_c = ensure_row_contiguous_cuda(dst_slots, s, encoder);

    const int64_t pool_capacity =
        static_cast<int64_t>(inputs[0].shape(0)) *
        static_cast<int64_t>(block_size_);
    const I64SlotBounds src_bounds = read_or_cache_i64_slot_bounds(src_c, encoder);
    const I64SlotBounds dst_bounds = read_or_cache_i64_slot_bounds(dst_c, encoder);
    if (src_bounds.min_slot < 0 || dst_bounds.min_slot < 0 ||
        src_bounds.max_slot >= pool_capacity || dst_bounds.max_slot >= pool_capacity) {
      throw std::invalid_argument(
          "Inkling2PagedKvPathCommitBatchCuda: slot index out of pool bounds");
    }

    if (cu::get_use_cuda_graphs()) {
      for (size_t l = 0; l < num_layers_; ++l) {
        const size_t base = l * stride;
        commit_if_kv_pool_read(
            encoder,
            inputs[base + 0u],
            inputs[base + 1u],
            has_scales_ ? &inputs[base + 2u] : nullptr,
            has_scales_ ? &inputs[base + 3u] : nullptr);
      }
    }
    if (src_copied) encoder.add_temporary(src_c);
    if (dst_copied) encoder.add_temporary(dst_c);

    CUfunction fn = paged_ops_kernel(
        encoder.device(), "ink2_paged_kv_path_commit_batch_cuda");

    constexpr size_t kMaxChunkLayers = 64u;
    for (size_t l0 = 0; l0 < num_layers_;) {
      size_t n_chunk = 0;
      const void* chunk_ptrs[kMaxChunkLayers * 4u];
      size_t n_ptrs = 0;
      while (n_chunk < kMaxChunkLayers && l0 + n_chunk < num_layers_) {
        const size_t base_out = (l0 + n_chunk) * stride;
        bool conflict = false;
        if (n_chunk > 0) {
          for (size_t j = 0; j < stride && !conflict; ++j) {
            const void* ptr = outputs[base_out + j].buffer().ptr();
            for (size_t k = 0; k < n_ptrs; ++k) {
              if (chunk_ptrs[k] == ptr) {
                conflict = true;
                break;
              }
            }
          }
        }
        if (conflict) {
          break;
        }
        for (size_t j = 0; j < stride; ++j) {
          chunk_ptrs[n_ptrs++] = outputs[base_out + j].buffer().ptr();
        }
        ++n_chunk;
      }

      encoder.set_input_array(src_c);
      encoder.set_input_array(dst_c);

      Ink2PagedKvPathCommitBatchTable table{};
      for (size_t i = 0; i < n_chunk; ++i) {
        const size_t base_out = (l0 + i) * stride;
        encoder.set_output_array(outputs[base_out + 0u]);
        encoder.set_output_array(outputs[base_out + 1u]);
        table.k_pool[i] =
            reinterpret_cast<uint64_t>(gpu_ptr<void>(outputs[base_out + 0u]));
        table.v_pool[i] =
            reinterpret_cast<uint64_t>(gpu_ptr<void>(outputs[base_out + 1u]));
        if (has_scales_) {
          encoder.set_output_array(outputs[base_out + 2u]);
          encoder.set_output_array(outputs[base_out + 3u]);
          table.k_scale[i] =
              reinterpret_cast<uint64_t>(gpu_ptr<void>(outputs[base_out + 2u]));
          table.v_scale[i] =
              reinterpret_cast<uint64_t>(gpu_ptr<void>(outputs[base_out + 3u]));
        }
      }

      Ink2PagedKvPathCommitBatchParams params{
          num_copies,
          num_kv_heads_,
          head_dim_,
          block_size_,
          kv_mode_,
          static_cast<uint32_t>(n_chunk),
          static_cast<uint64_t>(pool_capacity)};

      cu::KernelArgs args;
      args.append_ptr(&table);
      args.append(src_c);
      args.append(dst_c);
      args.append_ptr(&params);

      encoder.add_kernel_node_raw(
          fn,
          dim3(num_kv_heads_, static_cast<uint32_t>(n_chunk), 1),
          dim3(128, 1, 1),
          {},
          0,
          args.args());

      l0 += n_chunk;
    }
  }

 private:
  size_t num_layers_;
  uint32_t num_kv_heads_;
  uint32_t head_dim_;
  uint32_t block_size_;
  uint32_t kv_mode_;
  bool has_scales_;
};

// ============================================================================
// 12. Inkling2BlockAttnResCuda
// ============================================================================
class Inkling2BlockAttnResCuda final : public Primitive {
 public:
  Inkling2BlockAttnResCuda(
      Stream s,
      uint32_t num_sources,
      uint32_t num_queries,
      bool has_addend,
      bool has_norm_weight,
      float attn_res_eps,
      float norm_eps,
      bool squeeze_q1,
      Dtype out_dtype)
      : Primitive(s),
        num_sources_(num_sources),
        num_queries_(num_queries),
        has_addend_(has_addend),
        has_norm_weight_(has_norm_weight),
        attn_res_eps_(attn_res_eps),
        norm_eps_(norm_eps),
        squeeze_q1_(squeeze_q1),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Inkling2BlockAttnResCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2BlockAttnResCuda*>(&other);
    return rhs && num_sources_ == rhs->num_sources_ &&
        num_queries_ == rhs->num_queries_ &&
        has_addend_ == rhs->has_addend_ &&
        has_norm_weight_ == rhs->has_norm_weight_ &&
        attn_res_eps_ == rhs->attn_res_eps_ &&
        norm_eps_ == rhs->norm_eps_ &&
        squeeze_q1_ == rhs->squeeze_q1_ &&
        out_dtype_ == rhs->out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int rows = inputs[0].shape(0);
    const int dim = inputs[0].shape(1);
    if (num_queries_ == 1u && squeeze_q1_) {
      return {Shape{rows, dim}};
    }
    return {Shape{static_cast<int>(num_queries_), rows, dim}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2BlockAttnResCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t rows = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t dim = static_cast<uint32_t>(inputs[0].shape(1));

    Ink2BlockAttnResParams params{};
    params.rows = rows;
    params.dim = dim;
    params.num_sources = num_sources_;
    params.num_queries = num_queries_;
    params.attn_res_eps = attn_res_eps_;
    params.norm_eps = norm_eps_;

    size_t idx = 0;
    std::vector<array> src_arrs;
    src_arrs.reserve(num_sources_);
    for (uint32_t k = 0; k < num_sources_; ++k) {
      auto [src, rs] = ensure_2d_strided_cuda(inputs[idx++], rows, dim, s, encoder);
      if (src.dtype() == float32) {
        params.src_f32_mask |= (1u << k);
      }
      params.src_strides[k] = rs;
      src_arrs.push_back(std::move(src));
    }

    uint32_t flags = 0u;
    std::optional<array> add_arr;
    if (has_addend_) {
      auto [add, rs] = ensure_2d_strided_cuda(inputs[idx++], rows, dim, s, encoder);
      flags |= 1u;
      if (add.dtype() == float32) flags |= (1u << 1u);
      params.addend_stride = rs;
      add_arr = std::move(add);
    }

    array queries = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);

    std::optional<array> nw_arr;
    if (has_norm_weight_) {
      array nw = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      flags |= (1u << 2u);
      if (nw.dtype() == float32) flags |= (1u << 3u);
      const bool bcast = (nw.ndim() == 1) || (nw.shape(0) == 1);
      if (bcast) flags |= (1u << 4u);
      nw_arr = std::move(nw);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t vec4_max_t = mlx_inkling2_attn_res_vec4_max_t();
    const size_t out_align = (out_dtype_ == float32) ? 16u : 8u;
    bool vec4_ok = (rows <= vec4_max_t) && ((dim % 4u) == 0u) &&
        is_ptr_aligned(queries, 16u) &&
        is_ptr_aligned(out, out_align);
    bool vec8_ok = (rows <= vec4_max_t) && ((dim % 8u) == 0u) &&
        (dim <= 2304u) &&
        is_ptr_aligned(queries, 16u) &&
        is_ptr_aligned(out, 16u);
    if (vec4_ok || vec8_ok) {
      for (uint32_t k = 0; k < num_sources_; ++k) {
        const size_t align = src_arrs[k].dtype() == float32 ? 16u : 8u;
        if ((params.src_strides[k] % 4u) != 0u || !is_ptr_aligned(src_arrs[k], align)) {
          vec4_ok = false;
        }
        if ((params.src_strides[k] % 8u) != 0u || !is_ptr_aligned(src_arrs[k], 16u)) {
          vec8_ok = false;
        }
      }
    }
    if ((vec4_ok || vec8_ok) && has_addend_) {
      const size_t align = add_arr->dtype() == float32 ? 16u : 8u;
      if ((params.addend_stride % 4u) != 0u || !is_ptr_aligned(*add_arr, align)) {
        vec4_ok = false;
      }
      if ((params.addend_stride % 8u) != 0u || !is_ptr_aligned(*add_arr, 16u)) {
        vec8_ok = false;
      }
    }
    if ((vec4_ok || vec8_ok) && has_norm_weight_) {
      const size_t align = nw_arr->dtype() == float32 ? 16u : 8u;
      if (!is_ptr_aligned(*nw_arr, align)) {
        vec4_ok = false;
      }
      if (!is_ptr_aligned(*nw_arr, 16u)) {
        vec8_ok = false;
      }
    }
    if (vec4_ok || vec8_ok) {
      flags |= (1u << 5u);
    }
    params.flags = flags;

    for (uint32_t k = 0; k < num_sources_; ++k) {
      encoder.set_input_array(src_arrs[k]);
    }
    if (has_addend_) encoder.set_input_array(*add_arr);
    encoder.set_input_array(queries);
    if (has_norm_weight_) encoder.set_input_array(*nw_arr);
    encoder.set_output_array(out);

    const bool all_bf16 = (params.src_f32_mask == 0u) && !has_addend_;
    static constexpr const char* kU8Entries[2][2] = {
        {"ink2_block_attn_res_u8_cuda<false, false>",
         "ink2_block_attn_res_u8_cuda<false, true>"},
        {"ink2_block_attn_res_u8_cuda<true, false>",
         "ink2_block_attn_res_u8_cuda<true, true>"},
    };
    static constexpr const char* kEntries[2][2] = {
        {"ink2_block_attn_res_cuda<false, false>",
         "ink2_block_attn_res_cuda<false, true>"},
        {"ink2_block_attn_res_cuda<true, false>",
         "ink2_block_attn_res_cuda<true, true>"},
    };
    const char* entry = vec8_ok
        ? kU8Entries[out_dtype_ == float32 ? 1 : 0][all_bf16 ? 1 : 0]
        : kEntries[out_dtype_ == float32 ? 1 : 0][vec4_ok ? 1 : 0];
    CUfunction fn = paged_ops_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    for (uint32_t k = 0; k < 8u; ++k) {
      if (k < num_sources_) args.append(src_arrs[k]); else args.append<CUdeviceptr>(0);
    }
    if (has_addend_) args.append(*add_arr); else args.append<CUdeviceptr>(0);
    args.append(queries);
    if (has_norm_weight_) args.append(*nw_arr); else args.append<CUdeviceptr>(0);
    args.append(out);
    args.append_ptr(&params);

    const uint32_t threads = vec8_ok ? 288u : 256u;
    encoder.add_kernel_node_raw(
        fn, dim3(rows, num_queries_, 1), dim3(threads, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t num_sources_;
  uint32_t num_queries_;
  bool has_addend_;
  bool has_norm_weight_;
  float attn_res_eps_;
  float norm_eps_;
  bool squeeze_q1_;
  Dtype out_dtype_;
};

// ============================================================================
// 13. Inkling2LmHeadSoftcapCuda
// ============================================================================
class Inkling2LmHeadSoftcapCuda final : public Primitive {
 public:
  Inkling2LmHeadSoftcapCuda(
      Stream s,
      uint32_t out_cols,
      float softcap,
      bool has_bias,
      bool bias_round_bf16)
      : Primitive(s),
        out_cols_(out_cols),
        softcap_(softcap),
        has_bias_(has_bias),
        bias_round_bf16_(bias_round_bf16) {}

  DEFINE_NAME(Inkling2LmHeadSoftcapCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2LmHeadSoftcapCuda*>(&other);
    return rhs && out_cols_ == rhs->out_cols_ &&
        softcap_ == rhs->softcap_ &&
        has_bias_ == rhs->has_bias_ &&
        bias_round_bf16_ == rhs->bias_round_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), static_cast<int>(out_cols_)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2LmHeadSoftcapCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    const uint32_t rows = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t in_cols = static_cast<uint32_t>(inputs[0].shape(1));
    auto [logits, logits_stride] =
        ensure_2d_strided_cuda(inputs[0], rows, in_cols, s, encoder);

    uint32_t bias_stride = 0u;
    uint32_t flags = (logits.dtype() == float32 ? 1u : 0u);
    if (bias_round_bf16_) flags |= (1u << 3u);
    std::optional<array> bias_arr;
    if (has_bias_) {
      const uint32_t b_rows = static_cast<uint32_t>(inputs[1].shape(0));
      const uint32_t b_cols = static_cast<uint32_t>(inputs[1].shape(1));
      auto [bias, bs] = ensure_2d_strided_cuda(inputs[1], b_rows, b_cols, s, encoder);
      bias_stride = (b_rows == 1u) ? 0u : bs;
      flags |= (1u << 1u);
      if (bias.dtype() == float32) flags |= (1u << 2u);
      bias_arr = std::move(bias);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(logits);
    if (has_bias_) encoder.set_input_array(*bias_arr);
    encoder.set_output_array(out);

    Ink2LmHeadSoftcapParams params{
        rows, out_cols_, logits_stride, bias_stride, softcap_, 0u, flags, 0u};

    CUfunction fn = paged_ops_kernel(
        encoder.device(), "ink2_lm_head_softcap_cuda");

    cu::KernelArgs args;
    args.append(logits);
    if (has_bias_) args.append(*bias_arr); else args.append<CUdeviceptr>(0);
    args.append(out);
    args.append_ptr(&params);

    const uint32_t gy = (out_cols_ + 255u) / 256u;
    encoder.add_kernel_node_raw(
        fn, dim3(rows, gy, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t out_cols_;
  float softcap_;
  bool has_bias_;
  bool bias_round_bf16_;
};

// ============================================================================
// 14. Inkling2LmHeadSoftcapArgmaxCuda (2-stage GPU argmax)
// ============================================================================
class Inkling2LmHeadSoftcapArgmaxCuda final : public Primitive {
 public:
  Inkling2LmHeadSoftcapArgmaxCuda(
      Stream s,
      uint32_t out_cols,
      float softcap,
      bool has_bias,
      bool bias_round_bf16)
      : Primitive(s),
        out_cols_(out_cols),
        softcap_(softcap),
        has_bias_(has_bias),
        bias_round_bf16_(bias_round_bf16) {}

  DEFINE_NAME(Inkling2LmHeadSoftcapArgmaxCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Inkling2LmHeadSoftcapArgmaxCuda*>(&other);
    return rhs && out_cols_ == rhs->out_cols_ &&
        softcap_ == rhs->softcap_ &&
        has_bias_ == rhs->has_bias_ &&
        bias_round_bf16_ == rhs->bias_round_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2LmHeadSoftcapArgmaxCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    constexpr uint32_t kSplits = 64u;
    const uint32_t rows = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t in_cols = static_cast<uint32_t>(inputs[0].shape(1));
    auto [logits, logits_stride] =
        ensure_2d_strided_cuda(inputs[0], rows, in_cols, s, encoder);

    uint32_t bias_stride = 0u;
    uint32_t flags = (logits.dtype() == float32 ? 1u : 0u);
    if (bias_round_bf16_) flags |= (1u << 3u);
    std::optional<array> bias_arr;
    if (has_bias_) {
      const uint32_t b_rows = static_cast<uint32_t>(inputs[1].shape(0));
      const uint32_t b_cols = static_cast<uint32_t>(inputs[1].shape(1));
      auto [bias, bs] = ensure_2d_strided_cuda(inputs[1], b_rows, b_cols, s, encoder);
      bias_stride = (b_rows == 1u) ? 0u : bs;
      flags |= (1u << 1u);
      if (bias.dtype() == float32) flags |= (1u << 2u);
      bias_arr = std::move(bias);
    }

    array partial_vals = alloc_temp(
        Shape{static_cast<int>(rows * kSplits)}, float32, encoder);
    array partial_idxs = alloc_temp(
        Shape{static_cast<int>(rows * kSplits)}, int32, encoder);

    Ink2LmHeadSoftcapParams params{
        rows, out_cols_, logits_stride, bias_stride, softcap_, kSplits, flags, 0u};

    // Stage 1: per-(row, split) softcap + warp/block argmax reduction
    encoder.set_input_array(logits);
    if (has_bias_) encoder.set_input_array(*bias_arr);
    encoder.set_output_array(partial_vals);
    encoder.set_output_array(partial_idxs);

    CUfunction fn1 = paged_ops_kernel(
        encoder.device(), "ink2_lm_head_softcap_argmax_stage1_cuda");

    cu::KernelArgs args1;
    args1.append(logits);
    if (has_bias_) args1.append(*bias_arr); else args1.append<CUdeviceptr>(0);
    args1.append(partial_vals);
    args1.append(partial_idxs);
    args1.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn1, dim3(rows, kSplits, 1), dim3(256, 1, 1), {}, 0, args1.args());

    // Stage 2: reduce kSplits partials per row -> int32 token ID
    auto& out_ids = outputs[0];
    out_ids.set_data(cu::malloc_async(out_ids.nbytes(), encoder));

    encoder.set_input_array(partial_vals);
    encoder.set_input_array(partial_idxs);
    encoder.set_output_array(out_ids);

    CUfunction fn2 = paged_ops_kernel(
        encoder.device(), "ink2_lm_head_softcap_argmax_stage2_cuda");

    cu::KernelArgs args2;
    args2.append(partial_vals);
    args2.append(partial_idxs);
    args2.append(out_ids);
    args2.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn2, dim3(rows, 1, 1), dim3(64, 1, 1), {}, 0, args2.args());
  }

 private:
  uint32_t out_cols_;
  float softcap_;
  bool has_bias_;
  bool bias_round_bf16_;
};

// ============================================================================
// 15. Inkling2OProjSconvResidualCuda
//     Single-kernel fused o_proj (BF16 dense or SymQ8 U32/I8) + static k=4
//     ragged/tree ShortConv + optional residual + optional tape (T <= 32).
// ============================================================================
class Inkling2OProjSconvResidualCuda final : public Primitive {
 public:
  Inkling2OProjSconvResidualCuda(
      Stream s,
      uint32_t rows,
      uint32_t out_dim,
      uint32_t in_dim,
      bool is_q8,
      bool w_is_signed_i8,
      uint32_t num_seqs,
      bool packed_hist,
      bool has_res_a,
      bool has_tree,
      bool emit_tape)
      : Primitive(s),
        rows_(rows),
        out_dim_(out_dim),
        in_dim_(in_dim),
        is_q8_(is_q8),
        w_is_signed_i8_(w_is_signed_i8),
        num_seqs_(num_seqs),
        packed_hist_(packed_hist),
        has_res_a_(has_res_a),
        has_tree_(has_tree),
        emit_tape_(emit_tape) {}

  DEFINE_NAME(Inkling2OProjSconvResidualCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2OProjSconvResidualCuda*>(&other);
    return rhs && rows_ == rhs->rows_ && out_dim_ == rhs->out_dim_ &&
        in_dim_ == rhs->in_dim_ && is_q8_ == rhs->is_q8_ &&
        w_is_signed_i8_ == rhs->w_is_signed_i8_ &&
        num_seqs_ == rhs->num_seqs_ && packed_hist_ == rhs->packed_hist_ &&
        has_res_a_ == rhs->has_res_a_ && has_tree_ == rhs->has_tree_ &&
        emit_tape_ == rhs->emit_tape_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    Shape y_s{static_cast<int>(rows_), static_cast<int>(out_dim_)};
    Shape h_s = (num_seqs_ == 1u && !packed_hist_)
        ? Shape{3, static_cast<int>(out_dim_)}
        : Shape{static_cast<int>(num_seqs_), 3, static_cast<int>(out_dim_)};
    if (emit_tape_) {
      return {y_s, h_s, y_s};
    }
    return {y_s, h_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Inkling2OProjSconvResidualCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    array y_in = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], s, encoder);
    size_t idx = 2;
    std::optional<array> scales_arr;
    uint32_t scales_dt = 2u;
    if (is_q8_) {
      const auto& sc_in = inputs[idx++];
      if (sc_in.dtype() == float32) {
        scales_dt = 0u;
        scales_arr = cu::ensure_row_contiguous_aligned<4>(sc_in, s, encoder);
      } else {
        scales_dt = (sc_in.dtype() == bfloat16) ? 1u : 2u;
        scales_arr = (((in_dim_ >> 5) & 7u) == 0u)
            ? cu::ensure_row_contiguous_aligned<16>(sc_in, s, encoder)
            : cu::ensure_row_contiguous_aligned<2>(sc_in, s, encoder);
      }
    }
    array conv_w = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);

    std::optional<array> cu_arr;
    if (num_seqs_ > 1u) {
      cu_arr = cu::ensure_row_contiguous_aligned<4>(inputs[idx++], s, encoder);
    }

    std::optional<array> ra_arr;
    uint32_t ra_stride = out_dim_;
    if (has_res_a_) {
      auto [ra, rs] =
          ensure_2d_strided_cuda(inputs[idx++], rows_, out_dim_, s, encoder);
      ra_stride = rs;
      ra_arr = std::move(ra);
    }

    const uint32_t h_count = packed_hist_ ? 1u : num_seqs_;
    std::vector<array> h_arrs;
    h_arrs.reserve(h_count);
    uint32_t hist_f32_mask = 0u;
    for (uint32_t i = 0; i < h_count; ++i) {
      array h = ensure_row_contiguous_cuda(inputs[idx++], s, encoder);
      if (h.dtype() == float32) {
        hist_f32_mask |= (1u << i);
      }
      h_arrs.push_back(std::move(h));
    }

    std::optional<array> tree_arr;
    if (has_tree_) {
      tree_arr = cu::ensure_row_contiguous_aligned<8>(inputs[idx++], s, encoder);
    }

    auto& y_out = outputs[0];
    auto& hist_out = outputs[1];
    y_out.set_data(cu::malloc_async(y_out.nbytes(), encoder));
    hist_out.set_data(cu::malloc_async(hist_out.nbytes(), encoder));
    array* tape_out = nullptr;
    if (emit_tape_) {
      tape_out = &outputs[2];
      tape_out->set_data(cu::malloc_async(tape_out->nbytes(), encoder));
    }

    encoder.set_input_array(y_in);
    encoder.set_input_array(w);
    if (is_q8_) encoder.set_input_array(*scales_arr);
    encoder.set_input_array(conv_w);
    if (num_seqs_ > 1u) encoder.set_input_array(*cu_arr);
    if (has_res_a_) encoder.set_input_array(*ra_arr);
    for (uint32_t i = 0; i < h_count; ++i) {
      encoder.set_input_array(h_arrs[i]);
    }
    if (has_tree_) encoder.set_input_array(*tree_arr);
    encoder.set_output_array(y_out);
    encoder.set_output_array(hist_out);
    if (emit_tape_) encoder.set_output_array(*tape_out);

    const uint32_t flags =
        (conv_w.dtype() == float32 ? 1u : 0u) |
        ((has_res_a_ ? 1u : 0u) << 1u) |
        ((has_res_a_ && ra_arr->dtype() == float32 ? 1u : 0u) << 2u) |
        ((has_tree_ ? 1u : 0u) << 3u) |
        ((emit_tape_ ? 1u : 0u) << 4u) |
        ((w_is_signed_i8_ ? 1u : 0u) << 5u) |
        (scales_dt << 6u);

    Ink2OProjSconvRaggedParams params{
        rows_,
        out_dim_,
        in_dim_,
        num_seqs_,
        packed_hist_ ? 1u : 0u,
        ra_stride,
        flags,
        hist_f32_mask};

    static constexpr const char* kEntries[2][4] = {
        {"ink2_oproj_sconv_k4_ragged_cuda<false, 1>",
         "ink2_oproj_sconv_k4_ragged_cuda<false, 2>",
         "ink2_oproj_sconv_k4_ragged_cuda<false, 3>",
         "ink2_oproj_sconv_k4_ragged_cuda<false, 4>"},
        {"ink2_oproj_sconv_k4_ragged_cuda<true, 1>",
         "ink2_oproj_sconv_k4_ragged_cuda<true, 2>",
         "ink2_oproj_sconv_k4_ragged_cuda<true, 3>",
         "ink2_oproj_sconv_k4_ragged_cuda<true, 4>"},
    };
    const uint32_t t_tile_idx = (rows_ - 1u) >> 3;
    CUfunction fn = paged_ops_kernel(
        encoder.device(), kEntries[is_q8_ ? 1 : 0][t_tile_idx]);

    cu::KernelArgs args;
    args.append(y_in);
    args.append(w);
    if (is_q8_) args.append(*scales_arr); else args.append<CUdeviceptr>(0);
    args.append(conv_w);
    if (num_seqs_ > 1u) args.append(*cu_arr); else args.append<CUdeviceptr>(0);
    if (has_res_a_) args.append(*ra_arr); else args.append<CUdeviceptr>(0);
    for (uint32_t i = 0; i < 4u; ++i) {
      if (i < h_count) args.append(h_arrs[i]); else args.append<CUdeviceptr>(0);
    }
    if (has_tree_) args.append(*tree_arr); else args.append<CUdeviceptr>(0);
    args.append(y_out);
    args.append(hist_out);
    if (emit_tape_) args.append(*tape_out); else args.append<CUdeviceptr>(0);
    args.append_ptr(&params);

    encoder.add_kernel_node_raw(
        fn, dim3(out_dim_ / 16u, 1, 1), dim3(32, 8, 1), {}, 0, args.args());
  }

 private:
  uint32_t rows_;
  uint32_t out_dim_;
  uint32_t in_dim_;
  bool is_q8_;
  bool w_is_signed_i8_;
  uint32_t num_seqs_;
  bool packed_hist_;
  bool has_res_a_;
  bool has_tree_;
  bool emit_tape_;
};

}  // namespace

// ============================================================================
// Public C++ entry points forwarded from `mlx_inkling2_ops.cpp`
// ============================================================================

mlx_array* gate_sink_cuda(
    mlx_array* o_ptr,
    mlx_array* gate_ptr,
    mlx_array* lse_ptr,
    mlx_array* sink_ptr) {
  if (!o_ptr || !gate_ptr || !lse_ptr || !sink_ptr) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& o = *reinterpret_cast<array*>(o_ptr);
    const auto& gate = *reinterpret_cast<array*>(gate_ptr);
    const auto& lse = *reinterpret_cast<array*>(lse_ptr);
    const auto& sink = *reinterpret_cast<array*>(sink_ptr);
    if (o.ndim() != 3 || !is_bf16_or_f32(o.dtype()) ||
        !is_bf16_or_f32(gate.dtype()) || lse.dtype() != float32 ||
        !is_bf16_or_f32(sink.dtype())) {
      return nullptr;
    }
    const int t = o.shape(0);
    const int h = o.shape(1);
    const int d = o.shape(2);
    if (t <= 0 || h <= 0 || d <= 0 ||
        static_cast<int64_t>(gate.size()) != static_cast<int64_t>(o.size()) ||
        lse.ndim() != 2 || lse.shape(0) != t || lse.shape(1) != h ||
        sink.ndim() != 2 || sink.shape(0) != t || sink.shape(1) != h) {
      return nullptr;
    }
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2GateSinkCuda>(s, o.dtype());
    auto res = array(o.shape(), o.dtype(), std::move(prim), {o, gate, lse, sink});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_gate_sink", e.what());
    return nullptr;
  }
}

mlx_array* situ_cuda(
    mlx_array* gate_up_ptr,
    mlx_array* outer_scale_ptr,
    mlx_array* expert_indices_ptr,
    float gate_softcap,
    float up_softcap,
    bool interleaved) {
  if (!gate_up_ptr) {
    return nullptr;
  }
  const bool has_scale = outer_scale_ptr != nullptr;
  if (has_scale != (expert_indices_ptr != nullptr)) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& gate_up = *reinterpret_cast<array*>(gate_up_ptr);
    if (gate_up.ndim() < 1 || !is_bf16_or_f32(gate_up.dtype()) ||
        gate_up.shape(-1) <= 0 || gate_up.shape(-1) % 2 != 0 ||
        gate_up.size() == 0) {
      return nullptr;
    }
    const int64_t num_rows = gate_up.size() / gate_up.shape(-1);
    std::vector<array> inputs = {gate_up};
    if (has_scale) {
      const auto& outer = *reinterpret_cast<array*>(outer_scale_ptr);
      const auto& idx = *reinterpret_cast<array*>(expert_indices_ptr);
      if (outer.ndim() != 1 || !is_bf16_or_f32(outer.dtype()) ||
          idx.dtype() != int32 || static_cast<int64_t>(idx.size()) != num_rows) {
        return nullptr;
      }
      inputs.push_back(outer);
      inputs.push_back(idx);
    }
    Shape out_shape = gate_up.shape();
    out_shape.back() /= 2;
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2SituCuda>(
        s, gate_softcap, up_softcap, interleaved, has_scale, gate_up.dtype());
    auto res = array(
        std::move(out_shape), gate_up.dtype(), std::move(prim), std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_situ", e.what());
    return nullptr;
  }
}

mlx_array* loop_blend_rms_norm_cuda(
    mlx_array* dest_ptr,
    mlx_array* msg_ptr,
    mlx_array* gain_raw_ptr,
    mlx_array* forget_raw_ptr,
    mlx_array* norm_weight_ptr,
    float eps,
    bool output_f32) {
  if (!dest_ptr || !msg_ptr || !gain_raw_ptr || !forget_raw_ptr ||
      !norm_weight_ptr) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& dest = *reinterpret_cast<array*>(dest_ptr);
    const auto& msg = *reinterpret_cast<array*>(msg_ptr);
    const auto& gain = *reinterpret_cast<array*>(gain_raw_ptr);
    const auto& forget = *reinterpret_cast<array*>(forget_raw_ptr);
    const auto& weight = *reinterpret_cast<array*>(norm_weight_ptr);
    if (msg.ndim() < 1 || msg.size() == 0 ||
        !is_bf16_or_f32(dest.dtype()) || !is_bf16_or_f32(msg.dtype()) ||
        !is_bf16_or_f32(gain.dtype()) || !is_bf16_or_f32(forget.dtype()) ||
        !is_bf16_or_f32(weight.dtype()) ||
        gain.shape() != msg.shape() || forget.shape() != msg.shape()) {
      return nullptr;
    }
    const int dim = msg.shape(-1);
    if (msg.ndim() == 3) {
      const int streams = msg.shape(0);
      const int rows = msg.shape(1);
      const bool dest_ok =
          (dest.ndim() == 3 && (dest.shape(0) == streams || dest.shape(0) == 1) &&
           dest.shape(1) == rows && dest.shape(2) == dim) ||
          (dest.ndim() == 2 && dest.shape(0) == rows && dest.shape(1) == dim);
      const bool weight_ok =
          (weight.ndim() == 1 && weight.shape(0) == dim) ||
          (weight.ndim() == 2 &&
           (weight.shape(0) == streams || weight.shape(0) == 1) &&
           weight.shape(1) == dim);
      if (!dest_ok || !weight_ok) {
        return nullptr;
      }
    } else {
      if (dest.shape() != msg.shape() ||
          weight.ndim() != 1 || weight.shape(0) != dim) {
        return nullptr;
      }
    }
    const Dtype out_dtype = output_f32 ? float32 : bfloat16;
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2LoopBlendRmsNormCuda>(
        s, eps, out_dtype, msg.shape());
    auto res = array(
        msg.shape(), out_dtype, std::move(prim),
        {dest, msg, gain, forget, weight});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_loop_blend_rms_norm", e.what());
    return nullptr;
  }
}

bool sconv_k4_cuda(
    mlx_array* x_ptr,
    mlx_array* weight_ptr,
    mlx_array* history_in_ptr,
    mlx_array* dyn_taps_ptr,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history) {
  if (out_y) *out_y = nullptr;
  if (out_history) *out_history = nullptr;
  if (!x_ptr || !weight_ptr || !history_in_ptr || !out_y || !out_history) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_ptr);
    const auto& w = *reinterpret_cast<array*>(weight_ptr);
    const auto& hist = *reinterpret_cast<array*>(history_in_ptr);
    if (x.ndim() != 2 || !is_bf16_or_f32(x.dtype()) ||
        x.shape(0) <= 0 || x.shape(1) <= 0 ||
        w.ndim() != 2 || !is_bf16_or_f32(w.dtype()) ||
        w.shape(0) != x.shape(1) || w.shape(1) != 4 ||
        hist.ndim() != 2 || !is_bf16_or_f32(hist.dtype()) ||
        hist.shape(0) != 3 || hist.shape(1) != x.shape(1)) {
      return false;
    }
    const bool is_dynamic = dyn_taps_ptr != nullptr;
    uint32_t num_kv_heads = 0;
    std::vector<array> inputs = {x, w, hist};
    if (is_dynamic) {
      const auto& dyn = *reinterpret_cast<array*>(dyn_taps_ptr);
      if (dyn.ndim() != 3 || !is_bf16_or_f32(dyn.dtype()) ||
          dyn.shape(0) != x.shape(0) || dyn.shape(1) <= 0 ||
          dyn.shape(2) != 4 || x.shape(1) % dyn.shape(1) != 0) {
        return false;
      }
      num_kv_heads = static_cast<uint32_t>(dyn.shape(1));
      inputs.push_back(dyn);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (!validate_tree_rows_array(tr, x.shape(0))) {
        return false;
      }
      inputs.push_back(tr);
    }
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2ShortConvK4Cuda>(
        s, is_dynamic, num_kv_heads, has_tree, x.dtype());
    auto results = array::make_arrays(
        {x.shape(), Shape{3, x.shape(1)}},
        {x.dtype(), x.dtype()},
        std::move(prim),
        std::move(inputs));
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_history = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_sconv_k4", e.what());
    return false;
  }
}

bool qr_clip_cuda(
    mlx_array* q_in_ptr,
    mlx_array* r_in_ptr,
    mlx_array* q_clip_ptr,
    mlx_array* rel_clip_ptr,
    mlx_array* tau_ptr,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_thresh,
    float rel_thresh,
    float eps,
    bool output_f32,
    bool r_round_bf16,
    mlx_array** out_q,
    mlx_array** out_r) {
  if (out_q) *out_q = nullptr;
  if (out_r) *out_r = nullptr;
  if (!q_in_ptr || !r_in_ptr || !q_clip_ptr || !rel_clip_ptr || !out_q || !out_r) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& q_in = *reinterpret_cast<array*>(q_in_ptr);
    const auto& r_in = *reinterpret_cast<array*>(r_in_ptr);
    const auto& q_clip = *reinterpret_cast<array*>(q_clip_ptr);
    const auto& rel_clip = *reinterpret_cast<array*>(rel_clip_ptr);
    if (num_heads == 0 || head_dim == 0 || d_rel == 0 ||
        q_in.ndim() != 2 || r_in.ndim() != 2 ||
        q_in.shape(0) <= 0 || r_in.shape(0) != q_in.shape(0) ||
        static_cast<uint32_t>(q_in.shape(1)) != num_heads * head_dim ||
        static_cast<uint32_t>(r_in.shape(1)) != num_heads * d_rel ||
        !is_bf16_or_f32(q_in.dtype()) || !is_bf16_or_f32(r_in.dtype()) ||
        !is_bf16_or_f32(q_clip.dtype()) || !is_bf16_or_f32(rel_clip.dtype()) ||
        static_cast<uint64_t>(q_clip.size()) !=
            static_cast<uint64_t>(num_heads) * head_dim ||
        static_cast<uint64_t>(rel_clip.size()) !=
            static_cast<uint64_t>(num_heads) * d_rel) {
      return false;
    }
    std::vector<array> inputs = {q_in, r_in, q_clip, rel_clip};
    const bool has_tau = tau_ptr != nullptr;
    if (has_tau) {
      const auto& tau = *reinterpret_cast<array*>(tau_ptr);
      if (!is_bf16_or_f32(tau.dtype()) ||
          static_cast<int>(tau.size()) != q_in.shape(0)) {
        return false;
      }
      inputs.push_back(tau);
    }
    const Dtype q_dtype = output_f32 ? float32 : bfloat16;
    const int t = q_in.shape(0);
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2QrClipCuda>(
        s, num_heads, head_dim, d_rel, qk_thresh, rel_thresh, eps,
        has_tau, r_round_bf16, q_dtype);
    auto results = array::make_arrays(
        {Shape{t, static_cast<int>(num_heads), static_cast<int>(head_dim)},
         Shape{t, static_cast<int>(num_heads), static_cast<int>(d_rel)}},
        {q_dtype, float32},
        std::move(prim),
        std::move(inputs));
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_r = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_qr_clip", e.what());
    return false;
  }
}

bool sconv_k4_kv_prep_cuda(
    mlx_array* k_in_ptr,
    mlx_array* v_in_ptr,
    mlx_array* k_weight_ptr,
    mlx_array* v_weight_ptr,
    mlx_array* dyn_k_ptr,
    mlx_array* dyn_v_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* const* k_hists_ptr,
    mlx_array* const* v_hists_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float qk_thresh,
    float v_eps,
    float l2_eps,
    mlx_array* tree_rows_ptr,
    mlx_array** out_k,
    mlx_array** out_v,
    mlx_array** out_k_hist,
    mlx_array** out_v_hist) {
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  if (out_k_hist) *out_k_hist = nullptr;
  if (out_v_hist) *out_v_hist = nullptr;
  if (!k_in_ptr || !v_in_ptr || !k_weight_ptr || !v_weight_ptr ||
      !k_hists_ptr || !v_hists_ptr || !out_k || !out_v || !out_k_hist ||
      !out_v_hist ||
      num_seqs == 0 || num_kv_heads == 0 || head_dim == 0 || head_dim > 256u) {
    return false;
  }
  if (!packed_hist && num_seqs > 4u) {
    return false;
  }
  const bool is_dynamic = (dyn_k_ptr != nullptr) || (dyn_v_ptr != nullptr);
  if (is_dynamic && (!dyn_k_ptr || !dyn_v_ptr)) {
    return false;
  }
  if (num_seqs > 1u && !cu_seqlens_ptr) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& k_in = *reinterpret_cast<array*>(k_in_ptr);
    const auto& v_in = *reinterpret_cast<array*>(v_in_ptr);
    const auto& kw = *reinterpret_cast<array*>(k_weight_ptr);
    const auto& vw = *reinterpret_cast<array*>(v_weight_ptr);
    const int kv_dim = static_cast<int>(num_kv_heads * head_dim);
    if (k_in.ndim() != 2 || v_in.ndim() != 2 ||
        k_in.shape(0) <= 0 || k_in.shape(0) != v_in.shape(0) ||
        k_in.shape(1) != kv_dim || v_in.shape(1) != kv_dim ||
        k_in.dtype() != v_in.dtype() || !is_bf16_or_f32(k_in.dtype()) ||
        kw.ndim() != 2 || kw.shape(0) != kv_dim || kw.shape(1) != 4 ||
        !is_bf16_or_f32(kw.dtype()) ||
        vw.ndim() != 2 || vw.shape(0) != kv_dim || vw.shape(1) != 4 ||
        !is_bf16_or_f32(vw.dtype())) {
      return false;
    }
    std::vector<array> inputs = {k_in, v_in, kw, vw};
    if (is_dynamic) {
      const auto& dk = *reinterpret_cast<array*>(dyn_k_ptr);
      const auto& dv = *reinterpret_cast<array*>(dyn_v_ptr);
      if (dk.ndim() != 3 || dv.ndim() != 3 ||
          dk.shape(0) != k_in.shape(0) || dv.shape(0) != k_in.shape(0) ||
          dk.shape(1) != static_cast<int>(num_kv_heads) ||
          dv.shape(1) != static_cast<int>(num_kv_heads) ||
          dk.shape(2) != 4 || dv.shape(2) != 4 ||
          !is_bf16_or_f32(dk.dtype()) || !is_bf16_or_f32(dv.dtype())) {
        return false;
      }
      inputs.push_back(dk);
      inputs.push_back(dv);
    }
    if (num_seqs > 1u) {
      const auto& cu = *reinterpret_cast<array*>(cu_seqlens_ptr);
      if (cu.ndim() != 1 || cu.dtype() != int32 ||
          cu.shape(0) != static_cast<int>(num_seqs + 1u)) {
        return false;
      }
      inputs.push_back(cu);
    }
    const uint32_t h_count = packed_hist ? 1u : num_seqs;
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!k_hists_ptr[i]) return false;
      const auto& kh = *reinterpret_cast<array*>(k_hists_ptr[i]);
      if (!is_bf16_or_f32(kh.dtype())) return false;
      if (packed_hist) {
        if (kh.ndim() != 3 || kh.shape(0) != static_cast<int>(num_seqs) ||
            kh.shape(1) != 3 || kh.shape(2) != kv_dim) {
          return false;
        }
      } else {
        if (kh.ndim() != 2 || kh.shape(0) != 3 || kh.shape(1) != kv_dim) {
          return false;
        }
      }
      inputs.push_back(kh);
    }
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!v_hists_ptr[i]) return false;
      const auto& vh = *reinterpret_cast<array*>(v_hists_ptr[i]);
      if (!is_bf16_or_f32(vh.dtype())) return false;
      if (packed_hist) {
        if (vh.ndim() != 3 || vh.shape(0) != static_cast<int>(num_seqs) ||
            vh.shape(1) != 3 || vh.shape(2) != kv_dim) {
          return false;
        }
      } else {
        if (vh.ndim() != 2 || vh.shape(0) != 3 || vh.shape(1) != kv_dim) {
          return false;
        }
      }
      inputs.push_back(vh);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (!validate_tree_rows_array(tr, k_in.shape(0))) {
        return false;
      }
      inputs.push_back(tr);
    }
    const Dtype dt = k_in.dtype();
    const int t = k_in.shape(0);
    Shape kv_s{t, static_cast<int>(num_kv_heads), static_cast<int>(head_dim)};
    Shape hs = (num_seqs == 1u && !packed_hist)
        ? Shape{3, kv_dim}
        : Shape{static_cast<int>(num_seqs), 3, kv_dim};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2ShortConvK4KvPrepCuda>(
        s, num_kv_heads, head_dim, num_seqs, is_dynamic, packed_hist, has_tree,
        qk_thresh, v_eps, l2_eps, dt);
    auto results = array::make_arrays(
        {kv_s, kv_s, hs, hs},
        {dt, dt, dt, dt},
        std::move(prim),
        std::move(inputs));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_k_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_v_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_sconv_k4_kv_prep", e.what());
    return false;
  }
}

bool sconv_k4_kv_prep_paged_cuda(
    mlx_array* k_in_ptr,
    mlx_array* v_in_ptr,
    mlx_array* k_weight_ptr,
    mlx_array* v_weight_ptr,
    mlx_array* dyn_k_ptr,
    mlx_array* dyn_v_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* const* k_hists_ptr,
    mlx_array* const* v_hists_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* slot_mapping_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_mode,
    float qk_thresh,
    float v_eps,
    float l2_eps,
    mlx_array* tree_rows_ptr,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale,
    mlx_array** out_k_hist,
    mlx_array** out_v_hist) {
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scale) *out_k_scale = nullptr;
  if (out_v_scale) *out_v_scale = nullptr;
  if (out_k_hist) *out_k_hist = nullptr;
  if (out_v_hist) *out_v_hist = nullptr;
  if (!k_in_ptr || !v_in_ptr || !k_weight_ptr || !v_weight_ptr ||
      !k_hists_ptr || !v_hists_ptr || !k_pool_ptr || !v_pool_ptr ||
      !k_scale_ptr || !v_scale_ptr || !slot_mapping_ptr ||
      !out_k_pool || !out_v_pool || !out_k_scale || !out_v_scale ||
      !out_k_hist || !out_v_hist ||
      num_seqs == 0 || num_kv_heads == 0 || head_dim == 0 || head_dim > 256u ||
      block_size == 0 || kv_mode > 2u) {
    return false;
  }
  if (!packed_hist && num_seqs > 4u) {
    return false;
  }
  const bool is_dynamic = (dyn_k_ptr != nullptr) || (dyn_v_ptr != nullptr);
  if (is_dynamic && (!dyn_k_ptr || !dyn_v_ptr)) {
    return false;
  }
  if (num_seqs > 1u && !cu_seqlens_ptr) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& k_in = *reinterpret_cast<array*>(k_in_ptr);
    const auto& v_in = *reinterpret_cast<array*>(v_in_ptr);
    const auto& kw = *reinterpret_cast<array*>(k_weight_ptr);
    const auto& vw = *reinterpret_cast<array*>(v_weight_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);
    const auto& slot_mapping = *reinterpret_cast<array*>(slot_mapping_ptr);
    (void)slot_mapping.is_available();
    const int kv_dim = static_cast<int>(num_kv_heads * head_dim);
    if (k_in.ndim() != 2 || v_in.ndim() != 2 ||
        k_in.shape(0) <= 0 || k_in.shape(0) != v_in.shape(0) ||
        k_in.shape(1) != kv_dim || v_in.shape(1) != kv_dim ||
        k_in.dtype() != bfloat16 || v_in.dtype() != bfloat16 ||
        kw.ndim() != 2 || kw.shape(0) != kv_dim || kw.shape(1) != 4 ||
        !is_bf16_or_f32(kw.dtype()) ||
        vw.ndim() != 2 || vw.shape(0) != kv_dim || vw.shape(1) != 4 ||
        !is_bf16_or_f32(vw.dtype()) ||
        slot_mapping.ndim() != 1 || slot_mapping.shape(0) != k_in.shape(0) ||
        slot_mapping.dtype() != int64) {
      return false;
    }
    if (!k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous ||
        k_pool.offset() != 0 || v_pool.offset() != 0 ||
        k_pool.shape(0) <= 0 || k_pool.shape(0) != v_pool.shape(0)) {
      return false;
    }
    const int nb = k_pool.shape(0);
    const int nkv = static_cast<int>(num_kv_heads);
    const int hd = static_cast<int>(head_dim);
    const int bs = static_cast<int>(block_size);
    if (kv_mode == 0u) {
      if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs} ||
          k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
          !k_scale.flags().row_contiguous || !v_scale.flags().row_contiguous ||
          k_scale.offset() != 0 || v_scale.offset() != 0 ||
          k_scale.shape() != Shape{nb, nkv, bs} ||
          v_scale.shape() != Shape{nb, nkv, bs}) {
        return false;
      }
    } else if (kv_mode == 1u) {
      if (hd % 8 != 0 ||
          k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
          k_pool.shape() != Shape{nb, nkv, hd / 8, bs, 8} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs}) {
        return false;
      }
    } else {
      if (k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, bs, hd}) {
        return false;
      }
    }
    std::vector<array> inputs = {
        k_in, v_in, kw, vw, k_pool, v_pool, k_scale, v_scale, slot_mapping};
    if (is_dynamic) {
      const auto& dk = *reinterpret_cast<array*>(dyn_k_ptr);
      const auto& dv = *reinterpret_cast<array*>(dyn_v_ptr);
      if (dk.ndim() != 3 || dv.ndim() != 3 ||
          dk.shape(0) != k_in.shape(0) || dv.shape(0) != k_in.shape(0) ||
          dk.shape(1) != nkv || dv.shape(1) != nkv ||
          dk.shape(2) != 4 || dv.shape(2) != 4 ||
          !is_bf16_or_f32(dk.dtype()) || !is_bf16_or_f32(dv.dtype())) {
        return false;
      }
      inputs.push_back(dk);
      inputs.push_back(dv);
    }
    if (num_seqs > 1u) {
      const auto& cu = *reinterpret_cast<array*>(cu_seqlens_ptr);
      if (cu.ndim() != 1 || cu.dtype() != int32 ||
          cu.shape(0) != static_cast<int>(num_seqs + 1u)) {
        return false;
      }
      inputs.push_back(cu);
    }
    const uint32_t h_count = packed_hist ? 1u : num_seqs;
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!k_hists_ptr[i]) return false;
      const auto& kh = *reinterpret_cast<array*>(k_hists_ptr[i]);
      if (!is_bf16_or_f32(kh.dtype())) return false;
      if (packed_hist) {
        if (kh.ndim() != 3 || kh.shape(0) != static_cast<int>(num_seqs) ||
            kh.shape(1) != 3 || kh.shape(2) != kv_dim) {
          return false;
        }
      } else {
        if (kh.ndim() != 2 || kh.shape(0) != 3 || kh.shape(1) != kv_dim) {
          return false;
        }
      }
      inputs.push_back(kh);
    }
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!v_hists_ptr[i]) return false;
      const auto& vh = *reinterpret_cast<array*>(v_hists_ptr[i]);
      if (!is_bf16_or_f32(vh.dtype())) return false;
      if (packed_hist) {
        if (vh.ndim() != 3 || vh.shape(0) != static_cast<int>(num_seqs) ||
            vh.shape(1) != 3 || vh.shape(2) != kv_dim) {
          return false;
        }
      } else {
        if (vh.ndim() != 2 || vh.shape(0) != 3 || vh.shape(1) != kv_dim) {
          return false;
        }
      }
      inputs.push_back(vh);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (!validate_tree_rows_array(tr, k_in.shape(0))) {
        return false;
      }
      inputs.push_back(tr);
    }
    Shape hs = (num_seqs == 1u && !packed_hist)
        ? Shape{3, kv_dim}
        : Shape{static_cast<int>(num_seqs), 3, kv_dim};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2ShortConvK4KvPrepPagedCuda>(
        s, num_kv_heads, head_dim, num_seqs, block_size, kv_mode,
        is_dynamic, packed_hist, has_tree, qk_thresh, v_eps, l2_eps);
    auto results = array::make_arrays(
        {k_pool.shape(), v_pool.shape(), k_scale.shape(), v_scale.shape(), hs, hs},
        {k_pool.dtype(), v_pool.dtype(), k_scale.dtype(), v_scale.dtype(), bfloat16, bfloat16},
        std::move(prim),
        std::move(inputs));
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_k_scale = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_v_scale = reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    *out_k_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    *out_v_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[5])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_sconv_k4_kv_prep_paged", e.what());
    return false;
  }
}

bool qr_clip_sconv_k4_kv_prep_paged_cuda(
    mlx_array* q_in_ptr,
    mlx_array* r_in_ptr,
    mlx_array* q_clip_ptr,
    mlx_array* rel_clip_ptr,
    mlx_array* tau_ptr,
    mlx_array* k_in_ptr,
    mlx_array* v_in_ptr,
    mlx_array* k_weight_ptr,
    mlx_array* v_weight_ptr,
    mlx_array* dyn_k_ptr,
    mlx_array* dyn_v_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* const* k_hists_ptr,
    mlx_array* const* v_hists_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* slot_mapping_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t block_size,
    uint32_t kv_mode,
    float qk_thresh,
    float rel_thresh,
    float v_eps,
    float l2_eps,
    bool r_round_bf16,
    mlx_array* tree_rows_ptr,
    mlx_array** out_q,
    mlx_array** out_r,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale,
    mlx_array** out_k_hist,
    mlx_array** out_v_hist) {
  if (out_q) *out_q = nullptr;
  if (out_r) *out_r = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scale) *out_k_scale = nullptr;
  if (out_v_scale) *out_v_scale = nullptr;
  if (out_k_hist) *out_k_hist = nullptr;
  if (out_v_hist) *out_v_hist = nullptr;
  if (!q_in_ptr || !r_in_ptr || !q_clip_ptr || !rel_clip_ptr ||
      !k_in_ptr || !v_in_ptr || !k_weight_ptr || !v_weight_ptr ||
      !k_hists_ptr || !v_hists_ptr || !k_pool_ptr || !v_pool_ptr ||
      !k_scale_ptr || !v_scale_ptr || !slot_mapping_ptr ||
      !out_q || !out_r || !out_k_pool || !out_v_pool || !out_k_scale ||
      !out_v_scale || !out_k_hist || !out_v_hist ||
      num_seqs == 0 || num_q_heads == 0 || num_kv_heads == 0 ||
      head_dim == 0 || head_dim > 256u || d_rel == 0 ||
      block_size == 0 || kv_mode > 2u) {
    return false;
  }
  if (!packed_hist && num_seqs > 4u) {
    return false;
  }
  const bool is_dynamic = (dyn_k_ptr != nullptr) || (dyn_v_ptr != nullptr);
  if (is_dynamic && (!dyn_k_ptr || !dyn_v_ptr)) {
    return false;
  }
  if (num_seqs > 1u && !cu_seqlens_ptr) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& q_in = *reinterpret_cast<array*>(q_in_ptr);
    const auto& r_in = *reinterpret_cast<array*>(r_in_ptr);
    const auto& q_clip = *reinterpret_cast<array*>(q_clip_ptr);
    const auto& rel_clip = *reinterpret_cast<array*>(rel_clip_ptr);
    const auto& k_in = *reinterpret_cast<array*>(k_in_ptr);
    const auto& v_in = *reinterpret_cast<array*>(v_in_ptr);
    const auto& kw = *reinterpret_cast<array*>(k_weight_ptr);
    const auto& vw = *reinterpret_cast<array*>(v_weight_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);
    const auto& slot_mapping = *reinterpret_cast<array*>(slot_mapping_ptr);
    (void)slot_mapping.is_available();
    const int kv_dim = static_cast<int>(num_kv_heads * head_dim);
    if (q_in.ndim() != 2 || r_in.ndim() != 2 ||
        q_in.shape(0) <= 0 || r_in.shape(0) != q_in.shape(0) ||
        static_cast<uint32_t>(q_in.shape(1)) != num_q_heads * head_dim ||
        static_cast<uint32_t>(r_in.shape(1)) != num_q_heads * d_rel ||
        !is_bf16_or_f32(q_in.dtype()) || !is_bf16_or_f32(r_in.dtype()) ||
        !is_bf16_or_f32(q_clip.dtype()) || !is_bf16_or_f32(rel_clip.dtype()) ||
        static_cast<uint64_t>(q_clip.size()) !=
            static_cast<uint64_t>(num_q_heads) * head_dim ||
        static_cast<uint64_t>(rel_clip.size()) !=
            static_cast<uint64_t>(num_q_heads) * d_rel ||
        k_in.ndim() != 2 || v_in.ndim() != 2 ||
        k_in.shape(0) != q_in.shape(0) || v_in.shape(0) != q_in.shape(0) ||
        k_in.shape(1) != kv_dim || v_in.shape(1) != kv_dim ||
        k_in.dtype() != bfloat16 || v_in.dtype() != bfloat16 ||
        kw.ndim() != 2 || kw.shape(0) != kv_dim || kw.shape(1) != 4 ||
        !is_bf16_or_f32(kw.dtype()) ||
        vw.ndim() != 2 || vw.shape(0) != kv_dim || vw.shape(1) != 4 ||
        !is_bf16_or_f32(vw.dtype()) ||
        slot_mapping.ndim() != 1 || slot_mapping.shape(0) != q_in.shape(0) ||
        slot_mapping.dtype() != int64) {
      return false;
    }
    if (!k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous ||
        k_pool.offset() != 0 || v_pool.offset() != 0 ||
        k_pool.shape(0) <= 0 || k_pool.shape(0) != v_pool.shape(0)) {
      return false;
    }
    const int nb = k_pool.shape(0);
    const int nkv = static_cast<int>(num_kv_heads);
    const int hd = static_cast<int>(head_dim);
    const int bs = static_cast<int>(block_size);
    if (kv_mode == 0u) {
      if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs} ||
          k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
          !k_scale.flags().row_contiguous || !v_scale.flags().row_contiguous ||
          k_scale.offset() != 0 || v_scale.offset() != 0 ||
          k_scale.shape() != Shape{nb, nkv, bs} ||
          v_scale.shape() != Shape{nb, nkv, bs}) {
        return false;
      }
    } else if (kv_mode == 1u) {
      if (hd % 8 != 0 ||
          k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
          k_pool.shape() != Shape{nb, nkv, hd / 8, bs, 8} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs}) {
        return false;
      }
    } else {
      if (k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, bs, hd}) {
        return false;
      }
    }
    std::vector<array> inputs = {
        q_in, r_in, q_clip, rel_clip,
        k_in, v_in, kw, vw,
        k_pool, v_pool, k_scale, v_scale, slot_mapping};
    const bool has_tau = tau_ptr != nullptr;
    if (has_tau) {
      const auto& tau = *reinterpret_cast<array*>(tau_ptr);
      if (!is_bf16_or_f32(tau.dtype()) ||
          static_cast<int>(tau.size()) != q_in.shape(0)) {
        return false;
      }
      inputs.push_back(tau);
    }
    if (is_dynamic) {
      const auto& dk = *reinterpret_cast<array*>(dyn_k_ptr);
      const auto& dv = *reinterpret_cast<array*>(dyn_v_ptr);
      if (dk.ndim() != 3 || dv.ndim() != 3 ||
          dk.shape(0) != q_in.shape(0) || dv.shape(0) != q_in.shape(0) ||
          dk.shape(1) != nkv || dv.shape(1) != nkv ||
          dk.shape(2) != 4 || dv.shape(2) != 4 ||
          !is_bf16_or_f32(dk.dtype()) || !is_bf16_or_f32(dv.dtype())) {
        return false;
      }
      inputs.push_back(dk);
      inputs.push_back(dv);
    }
    if (num_seqs > 1u) {
      const auto& cu = *reinterpret_cast<array*>(cu_seqlens_ptr);
      if (cu.ndim() != 1 || cu.dtype() != int32 ||
          cu.shape(0) != static_cast<int>(num_seqs + 1u)) {
        return false;
      }
      inputs.push_back(cu);
    }
    const uint32_t h_count = packed_hist ? 1u : num_seqs;
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!k_hists_ptr[i]) return false;
      const auto& kh = *reinterpret_cast<array*>(k_hists_ptr[i]);
      if (!is_bf16_or_f32(kh.dtype())) return false;
      if (packed_hist) {
        if (kh.ndim() != 3 || kh.shape(0) != static_cast<int>(num_seqs) ||
            kh.shape(1) != 3 || kh.shape(2) != kv_dim) {
          return false;
        }
      } else {
        if (kh.ndim() != 2 || kh.shape(0) != 3 || kh.shape(1) != kv_dim) {
          return false;
        }
      }
      inputs.push_back(kh);
    }
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!v_hists_ptr[i]) return false;
      const auto& vh = *reinterpret_cast<array*>(v_hists_ptr[i]);
      if (!is_bf16_or_f32(vh.dtype())) return false;
      if (packed_hist) {
        if (vh.ndim() != 3 || vh.shape(0) != static_cast<int>(num_seqs) ||
            vh.shape(1) != 3 || vh.shape(2) != kv_dim) {
          return false;
        }
      } else {
        if (vh.ndim() != 2 || vh.shape(0) != 3 || vh.shape(1) != kv_dim) {
          return false;
        }
      }
      inputs.push_back(vh);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (!validate_tree_rows_array(tr, q_in.shape(0))) {
        return false;
      }
      inputs.push_back(tr);
    }
    const int t = q_in.shape(0);
    Shape hs = (num_seqs == 1u && !packed_hist)
        ? Shape{3, kv_dim}
        : Shape{static_cast<int>(num_seqs), 3, kv_dim};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2QrClipSconvK4KvPrepPagedCuda>(
        s, num_q_heads, num_kv_heads, head_dim, d_rel, num_seqs, block_size,
        kv_mode, has_tau, r_round_bf16, is_dynamic, packed_hist, has_tree,
        qk_thresh, rel_thresh, v_eps, l2_eps);
    auto results = array::make_arrays(
        {Shape{t, static_cast<int>(num_q_heads), static_cast<int>(head_dim)},
         Shape{t, static_cast<int>(num_q_heads), static_cast<int>(d_rel)},
         k_pool.shape(), v_pool.shape(), k_scale.shape(), v_scale.shape(),
         hs, hs},
        {bfloat16, float32,
         k_pool.dtype(), v_pool.dtype(), k_scale.dtype(), v_scale.dtype(),
         bfloat16, bfloat16},
        std::move(prim),
        std::move(inputs));
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_r = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    *out_k_scale = reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    *out_v_scale = reinterpret_cast<mlx_array*>(new array(std::move(results[5])));
    *out_k_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[6])));
    *out_v_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[7])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_qr_clip_sconv_k4_kv_prep_paged", e.what());
    return false;
  }
}

bool paged_kv_path_commit_cuda(
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* src_slots_ptr,
    mlx_array* dst_slots_ptr,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_mode,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale) {
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scale) *out_k_scale = nullptr;
  if (out_v_scale) *out_v_scale = nullptr;
  if (!k_pool_ptr || !v_pool_ptr || !k_scale_ptr || !v_scale_ptr ||
      !src_slots_ptr || !dst_slots_ptr ||
      !out_k_pool || !out_v_pool || !out_k_scale || !out_v_scale ||
      num_kv_heads == 0 || head_dim == 0 || block_size == 0 || kv_mode > 4u) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);
    const auto& src_slots = *reinterpret_cast<array*>(src_slots_ptr);
    const auto& dst_slots = *reinterpret_cast<array*>(dst_slots_ptr);
    if (!k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous ||
        k_pool.offset() != 0 || v_pool.offset() != 0 ||
        k_pool.shape(0) <= 0 || k_pool.shape(0) != v_pool.shape(0) ||
        src_slots.ndim() != 1 || dst_slots.ndim() != 1 ||
        src_slots.dtype() != int64 || dst_slots.dtype() != int64 ||
        src_slots.shape(0) != dst_slots.shape(0)) {
      return false;
    }
    const int nb = k_pool.shape(0);
    const int nkv = static_cast<int>(num_kv_heads);
    const int hd = static_cast<int>(head_dim);
    const int bs = static_cast<int>(block_size);
    if (kv_mode == 0u) {
      if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs} ||
          k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
          !k_scale.flags().row_contiguous || !v_scale.flags().row_contiguous ||
          k_scale.offset() != 0 || v_scale.offset() != 0 ||
          k_scale.shape() != Shape{nb, nkv, bs} ||
          v_scale.shape() != Shape{nb, nkv, bs}) {
        return false;
      }
    } else if (kv_mode == 1u) {
      if (hd % 8 != 0 ||
          k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
          k_pool.shape() != Shape{nb, nkv, hd / 8, bs, 8} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs}) {
        return false;
      }
    } else if (kv_mode == 3u) {
      if (hd % 16 != 0 ||
          k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
          k_pool.shape() != Shape{nb, nkv, hd / 16, bs, 16} ||
          v_pool.shape() != Shape{nb, nkv, hd, bs} ||
          k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
          !k_scale.flags().row_contiguous || !v_scale.flags().row_contiguous ||
          k_scale.offset() != 0 || v_scale.offset() != 0 ||
          k_scale.shape() != Shape{nb, nkv, bs} ||
          v_scale.shape() != Shape{nb, nkv, bs}) {
        return false;
      }
    } else if (kv_mode == 4u) {
      if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, bs, hd} ||
          k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
          !k_scale.flags().row_contiguous || !v_scale.flags().row_contiguous ||
          k_scale.offset() != 0 || v_scale.offset() != 0 ||
          k_scale.shape() != Shape{nb, nkv, bs} ||
          v_scale.shape() != Shape{nb, nkv, bs}) {
        return false;
      }
    } else {
      if (k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
          k_pool.shape() != Shape{nb, nkv, bs, hd} ||
          v_pool.shape() != Shape{nb, nkv, bs, hd}) {
        return false;
      }
    }
    const int64_t pool_capacity =
        static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size);
    if (src_slots.shape(0) > 0) {
      I64SlotBounds src_bounds{};
      I64SlotBounds dst_bounds{};
      if (!read_or_cache_available_1d_i64_bounds(src_slots, src_bounds) ||
          !read_or_cache_available_1d_i64_bounds(dst_slots, dst_bounds)) {
        return false;
      }
      if (src_bounds.min_slot < 0 || dst_bounds.min_slot < 0 ||
          src_bounds.max_slot >= pool_capacity ||
          dst_bounds.max_slot >= pool_capacity) {
        return false;
      }
    }
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2PagedKvPathCommitCuda>(
        s, num_kv_heads, head_dim, block_size, kv_mode);
    auto results = array::make_arrays(
        {k_pool.shape(), v_pool.shape(), k_scale.shape(), v_scale.shape()},
        {k_pool.dtype(), v_pool.dtype(), k_scale.dtype(), v_scale.dtype()},
        std::move(prim),
        {k_pool, v_pool, k_scale, v_scale, src_slots, dst_slots});
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_k_scale = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_v_scale = reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_paged_kv_path_commit", e.what());
    return false;
  }
}

bool paged_kv_path_commit_batch_cuda_impl(
    mlx_array* const* k_pools_ptr,
    mlx_array* const* v_pools_ptr,
    mlx_array* const* k_scales_ptr,
    mlx_array* const* v_scales_ptr,
    size_t num_layers,
    mlx_array* src_slots_ptr,
    mlx_array* dst_slots_ptr,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_mode,
    mlx_array** out_k_pools,
    mlx_array** out_v_pools,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  constexpr size_t kMaxBatchLayers = 512u;
  if (num_layers > 0u && num_layers <= kMaxBatchLayers) {
    if (out_k_pools) {
      for (size_t i = 0; i < num_layers; ++i) out_k_pools[i] = nullptr;
    }
    if (out_v_pools) {
      for (size_t i = 0; i < num_layers; ++i) out_v_pools[i] = nullptr;
    }
    if (out_k_scales) {
      for (size_t i = 0; i < num_layers; ++i) out_k_scales[i] = nullptr;
    }
    if (out_v_scales) {
      for (size_t i = 0; i < num_layers; ++i) out_v_scales[i] = nullptr;
    }
  }
  const bool has_scales = (kv_mode == 0u || kv_mode == 3u || kv_mode == 4u);
  if (num_layers == 0u || num_layers > kMaxBatchLayers ||
      !k_pools_ptr || !v_pools_ptr || !src_slots_ptr || !dst_slots_ptr ||
      !out_k_pools || !out_v_pools ||
      (has_scales &&
       (!k_scales_ptr || !v_scales_ptr || !out_k_scales || !out_v_scales)) ||
      num_kv_heads == 0u || head_dim == 0u || block_size == 0u ||
      kv_mode > 4u) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& src_slots = *reinterpret_cast<array*>(src_slots_ptr);
    const auto& dst_slots = *reinterpret_cast<array*>(dst_slots_ptr);
    if (src_slots.ndim() != 1 || dst_slots.ndim() != 1 ||
        src_slots.dtype() != int64 || dst_slots.dtype() != int64 ||
        src_slots.shape(0) != dst_slots.shape(0)) {
      return false;
    }

    const int nkv = static_cast<int>(num_kv_heads);
    const int hd = static_cast<int>(head_dim);
    const int bs = static_cast<int>(block_size);
    if ((kv_mode == 1u && (hd % 8) != 0) || (kv_mode == 3u && (hd % 16) != 0)) {
      return false;
    }

    const size_t stride = has_scales ? 4u : 2u;
    std::vector<array> inputs;
    std::vector<Shape> out_shapes;
    std::vector<Dtype> out_dtypes;
    inputs.reserve(num_layers * stride + 2u);
    out_shapes.reserve(num_layers * stride);
    out_dtypes.reserve(num_layers * stride);

    int nb = 0;
    for (size_t l = 0; l < num_layers; ++l) {
      if (!k_pools_ptr[l] || !v_pools_ptr[l]) {
        return false;
      }
      const auto& k_pool = *reinterpret_cast<array*>(k_pools_ptr[l]);
      const auto& v_pool = *reinterpret_cast<array*>(v_pools_ptr[l]);
      if (!k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous ||
          k_pool.offset() != 0 || v_pool.offset() != 0 ||
          k_pool.shape(0) <= 0 || k_pool.shape(0) != v_pool.shape(0)) {
        return false;
      }
      if (l == 0) {
        nb = k_pool.shape(0);
      } else if (k_pool.shape(0) != nb) {
        return false;
      }
      if (has_scales) {
        if (!k_scales_ptr[l] || !v_scales_ptr[l]) {
          return false;
        }
        const auto& k_scale = *reinterpret_cast<array*>(k_scales_ptr[l]);
        const auto& v_scale = *reinterpret_cast<array*>(v_scales_ptr[l]);
        if (k_scale.dtype() != float32 || v_scale.dtype() != float32 ||
            !k_scale.flags().row_contiguous || !v_scale.flags().row_contiguous ||
            k_scale.offset() != 0 || v_scale.offset() != 0 ||
            k_scale.shape() != Shape{nb, nkv, bs} ||
            v_scale.shape() != Shape{nb, nkv, bs}) {
          return false;
        }
        if (kv_mode == 0u) {
          if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
              k_pool.shape() != Shape{nb, nkv, bs, hd} ||
              v_pool.shape() != Shape{nb, nkv, hd, bs}) {
            return false;
          }
        } else if (kv_mode == 3u) {
          if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
              k_pool.shape() != Shape{nb, nkv, hd / 16, bs, 16} ||
              v_pool.shape() != Shape{nb, nkv, hd, bs}) {
            return false;
          }
        } else {
          // kv_mode == 4u
          if (k_pool.dtype() != int8 || v_pool.dtype() != int8 ||
              k_pool.shape() != Shape{nb, nkv, bs, hd} ||
              v_pool.shape() != Shape{nb, nkv, bs, hd}) {
            return false;
          }
        }
        inputs.push_back(k_pool);
        inputs.push_back(v_pool);
        inputs.push_back(k_scale);
        inputs.push_back(v_scale);
        out_shapes.push_back(k_pool.shape());
        out_shapes.push_back(v_pool.shape());
        out_shapes.push_back(k_scale.shape());
        out_shapes.push_back(v_scale.shape());
        out_dtypes.push_back(k_pool.dtype());
        out_dtypes.push_back(v_pool.dtype());
        out_dtypes.push_back(k_scale.dtype());
        out_dtypes.push_back(v_scale.dtype());
      } else {
        if (kv_mode == 1u) {
          if (k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
              k_pool.shape() != Shape{nb, nkv, hd / 8, bs, 8} ||
              v_pool.shape() != Shape{nb, nkv, hd, bs}) {
            return false;
          }
        } else {
          // kv_mode == 2u
          if (k_pool.dtype() != bfloat16 || v_pool.dtype() != bfloat16 ||
              k_pool.shape() != Shape{nb, nkv, bs, hd} ||
              v_pool.shape() != Shape{nb, nkv, bs, hd}) {
            return false;
          }
        }
        inputs.push_back(k_pool);
        inputs.push_back(v_pool);
        out_shapes.push_back(k_pool.shape());
        out_shapes.push_back(v_pool.shape());
        out_dtypes.push_back(k_pool.dtype());
        out_dtypes.push_back(v_pool.dtype());
      }
    }

    const int64_t pool_capacity =
        static_cast<int64_t>(nb) * static_cast<int64_t>(block_size);
    if (src_slots.shape(0) > 0) {
      I64SlotBounds src_bounds{};
      I64SlotBounds dst_bounds{};
      if (!read_or_cache_available_1d_i64_bounds(src_slots, src_bounds) ||
          !read_or_cache_available_1d_i64_bounds(dst_slots, dst_bounds)) {
        return false;
      }
      if (src_bounds.min_slot < 0 || dst_bounds.min_slot < 0 ||
          src_bounds.max_slot >= pool_capacity ||
          dst_bounds.max_slot >= pool_capacity) {
        return false;
      }
    }

    inputs.push_back(src_slots);
    inputs.push_back(dst_slots);

    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2PagedKvPathCommitBatchCuda>(
        s, num_layers, num_kv_heads, head_dim, block_size, kv_mode);
    auto results = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::move(prim),
        std::move(inputs));

    for (size_t l = 0; l < num_layers; ++l) {
      const size_t base = l * stride;
      out_k_pools[l] =
          reinterpret_cast<mlx_array*>(new array(std::move(results[base + 0u])));
      out_v_pools[l] =
          reinterpret_cast<mlx_array*>(new array(std::move(results[base + 1u])));
      if (has_scales) {
        out_k_scales[l] = reinterpret_cast<mlx_array*>(
            new array(std::move(results[base + 2u])));
        out_v_scales[l] = reinterpret_cast<mlx_array*>(
            new array(std::move(results[base + 3u])));
      }
    }
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_paged_kv_path_commit_batch", e.what());
    for (size_t l = 0; l < num_layers; ++l) {
      if (out_k_pools[l]) {
        delete reinterpret_cast<array*>(out_k_pools[l]);
        out_k_pools[l] = nullptr;
      }
      if (out_v_pools[l]) {
        delete reinterpret_cast<array*>(out_v_pools[l]);
        out_v_pools[l] = nullptr;
      }
      if (has_scales && out_k_scales && out_k_scales[l]) {
        delete reinterpret_cast<array*>(out_k_scales[l]);
        out_k_scales[l] = nullptr;
      }
      if (has_scales && out_v_scales && out_v_scales[l]) {
        delete reinterpret_cast<array*>(out_v_scales[l]);
        out_v_scales[l] = nullptr;
      }
    }
    return false;
  }
}

mlx_array* block_attn_res_cuda(
    mlx_array* const* sources_ptr,
    uint32_t num_sources,
    mlx_array* addend_ptr,
    mlx_array* queries_ptr,
    mlx_array* norm_weight_ptr,
    float attn_res_eps,
    float norm_eps,
    bool squeeze_q1,
    bool output_f32) {
  if (!sources_ptr || num_sources == 0 || num_sources > 8u || !queries_ptr) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& queries = *reinterpret_cast<array*>(queries_ptr);
    if (queries.ndim() != 2 || queries.dtype() != float32 ||
        queries.shape(0) <= 0 || queries.shape(0) > 65535 || queries.shape(1) <= 0) {
      return nullptr;
    }
    const uint32_t num_queries = static_cast<uint32_t>(queries.shape(0));
    const int dim = queries.shape(1);
    std::vector<array> inputs;
    inputs.reserve(num_sources + 3);
    int rows = -1;
    for (uint32_t k = 0; k < num_sources; ++k) {
      if (!sources_ptr[k]) return nullptr;
      const auto& src = *reinterpret_cast<array*>(sources_ptr[k]);
      if (src.ndim() != 2 || src.shape(0) <= 0 || src.shape(1) != dim ||
          !is_bf16_or_f32(src.dtype())) {
        return nullptr;
      }
      if (rows < 0) rows = src.shape(0);
      else if (src.shape(0) != rows) return nullptr;
      inputs.push_back(src);
    }
    const bool has_addend = addend_ptr != nullptr;
    if (has_addend) {
      const auto& add = *reinterpret_cast<array*>(addend_ptr);
      if (add.ndim() != 2 || add.shape(0) != rows || add.shape(1) != dim ||
          !is_bf16_or_f32(add.dtype())) {
        return nullptr;
      }
      inputs.push_back(add);
    }
    inputs.push_back(queries);
    const bool has_norm_weight = norm_weight_ptr != nullptr;
    if (has_norm_weight) {
      const auto& nw = *reinterpret_cast<array*>(norm_weight_ptr);
      const bool ok =
          is_bf16_or_f32(nw.dtype()) &&
          ((nw.ndim() == 1 && nw.shape(0) == dim) ||
           (nw.ndim() == 2 &&
            (nw.shape(0) == 1 || nw.shape(0) == static_cast<int>(num_queries)) &&
            nw.shape(1) == dim));
      if (!ok) return nullptr;
      inputs.push_back(nw);
    }
    const Dtype out_dtype = output_f32 ? float32 : bfloat16;
    Shape out_shape = (num_queries == 1u && squeeze_q1)
        ? Shape{rows, dim}
        : Shape{static_cast<int>(num_queries), rows, dim};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2BlockAttnResCuda>(
        s, num_sources, num_queries, has_addend, has_norm_weight,
        attn_res_eps, norm_eps, squeeze_q1, out_dtype);
    auto res = array(
        std::move(out_shape), out_dtype, std::move(prim), std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_block_attn_res", e.what());
    return nullptr;
  }
}

mlx_array* pair_rms_norm_cuda(
    mlx_array* dest_ptr,
    mlx_array* msg_ptr,
    float eps,
    bool output_f32) {
  if (!dest_ptr || !msg_ptr) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& dest = *reinterpret_cast<array*>(dest_ptr);
    const auto& msg = *reinterpret_cast<array*>(msg_ptr);
    if (!is_bf16_or_f32(dest.dtype()) || !is_bf16_or_f32(msg.dtype()) ||
        msg.size() == 0 || (msg.ndim() != 2 && msg.ndim() != 3)) {
      return nullptr;
    }
    Shape out_shape;
    if (msg.ndim() == 2) {
      const int rows = msg.shape(0);
      const int dim = msg.shape(1);
      if (dest.ndim() != 2 || dest.shape(0) != rows || dest.shape(1) != dim) {
        return nullptr;
      }
      out_shape = Shape{rows, 2 * dim};
    } else {
      const int streams = msg.shape(0);
      const int rows = msg.shape(1);
      const int dim = msg.shape(2);
      const bool dest_ok =
          (dest.ndim() == 3 && (dest.shape(0) == streams || dest.shape(0) == 1) &&
           dest.shape(1) == rows && dest.shape(2) == dim) ||
          (dest.ndim() == 2 && dest.shape(0) == rows && dest.shape(1) == dim);
      if (!dest_ok) {
        return nullptr;
      }
      out_shape = Shape{streams, rows, 2 * dim};
    }
    const Dtype out_dtype = output_f32 ? float32 : bfloat16;
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2PairRmsNormCuda>(
        s, eps, out_shape, out_dtype);
    auto res = array(out_shape, out_dtype, std::move(prim), {dest, msg});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_pair_rms_norm", e.what());
    return nullptr;
  }
}

bool sconv_k4_ragged_cuda(
    mlx_array* x_ptr,
    mlx_array* weight_ptr,
    mlx_array* dyn_taps_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* res_a_ptr,
    mlx_array* res_b_ptr,
    mlx_array* const* hists_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history) {
  if (out_y) *out_y = nullptr;
  if (out_history) *out_history = nullptr;
  if (!x_ptr || !weight_ptr || !hists_ptr || !out_y || !out_history ||
      num_seqs == 0) {
    return false;
  }
  if (!packed_hist && num_seqs > 4u) {
    return false;
  }
  if (num_seqs > 1u && !cu_seqlens_ptr) {
    return false;
  }
  try {
    if (!cu::is_available()) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_ptr);
    const auto& w = *reinterpret_cast<array*>(weight_ptr);
    if (x.ndim() != 2 || !is_bf16_or_f32(x.dtype()) ||
        x.shape(0) <= 0 || x.shape(1) <= 0 ||
        w.ndim() != 2 || !is_bf16_or_f32(w.dtype()) ||
        w.shape(0) != x.shape(1) || w.shape(1) != 4) {
      return false;
    }
    const int t = x.shape(0);
    const int c = x.shape(1);
    std::vector<array> inputs = {x, w};
    const bool is_dynamic = dyn_taps_ptr != nullptr;
    uint32_t num_kv_heads = 0;
    if (is_dynamic) {
      const auto& dyn = *reinterpret_cast<array*>(dyn_taps_ptr);
      if (dyn.ndim() != 3 || !is_bf16_or_f32(dyn.dtype()) ||
          dyn.shape(0) != t || dyn.shape(1) <= 0 || dyn.shape(2) != 4 ||
          c % dyn.shape(1) != 0) {
        return false;
      }
      num_kv_heads = static_cast<uint32_t>(dyn.shape(1));
      inputs.push_back(dyn);
    }
    if (num_seqs > 1u) {
      const auto& cu = *reinterpret_cast<array*>(cu_seqlens_ptr);
      if (cu.ndim() != 1 || cu.dtype() != int32 ||
          cu.shape(0) != static_cast<int>(num_seqs + 1u)) {
        return false;
      }
      inputs.push_back(cu);
    }
    const bool has_res_a = res_a_ptr != nullptr;
    if (has_res_a) {
      const auto& ra = *reinterpret_cast<array*>(res_a_ptr);
      if (ra.ndim() != 2 || ra.shape(0) != t || ra.shape(1) != c ||
          !is_bf16_or_f32(ra.dtype())) {
        return false;
      }
      inputs.push_back(ra);
    }
    const bool has_res_b = res_b_ptr != nullptr;
    if (has_res_b) {
      const auto& rb = *reinterpret_cast<array*>(res_b_ptr);
      if (rb.ndim() != 2 || rb.shape(0) != t || rb.shape(1) != c ||
          !is_bf16_or_f32(rb.dtype())) {
        return false;
      }
      inputs.push_back(rb);
    }
    const uint32_t h_count = packed_hist ? 1u : num_seqs;
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!hists_ptr[i]) return false;
      const auto& h = *reinterpret_cast<array*>(hists_ptr[i]);
      if (!is_bf16_or_f32(h.dtype())) return false;
      if (packed_hist) {
        if (h.ndim() != 3 || h.shape(0) != static_cast<int>(num_seqs) ||
            h.shape(1) != 3 || h.shape(2) != c) {
          return false;
        }
      } else {
        if (h.ndim() != 2 || h.shape(0) != 3 || h.shape(1) != c) {
          return false;
        }
      }
      inputs.push_back(h);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (!validate_tree_rows_array(tr, t)) {
        return false;
      }
      inputs.push_back(tr);
    }
    Shape hs = (num_seqs == 1u && !packed_hist)
        ? Shape{3, c}
        : Shape{static_cast<int>(num_seqs), 3, c};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2ShortConvK4RaggedCuda>(
        s, num_seqs, is_dynamic, num_kv_heads, packed_hist, has_res_a,
        has_res_b, has_tree, x.dtype());
    auto results = array::make_arrays(
        {x.shape(), hs},
        {x.dtype(), x.dtype()},
        std::move(prim),
        std::move(inputs));
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_history = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_sconv_k4_ragged", e.what());
    return false;
  }
}

bool oproj_sconv_k4_ragged_cuda(
    mlx_array* y_ptr,
    mlx_array* weight_ptr,
    mlx_array* scales_ptr,
    mlx_array* conv_weight_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* res_a_ptr,
    mlx_array* const* hists_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history,
    mlx_array** out_tape) {
  if (out_y) *out_y = nullptr;
  if (out_history) *out_history = nullptr;
  if (out_tape) *out_tape = nullptr;
  if (!y_ptr || !weight_ptr || !conv_weight_ptr || !hists_ptr ||
      !out_y || !out_history || num_seqs == 0u || num_seqs > 4u) {
    return false;
  }
  if (num_seqs > 1u && !cu_seqlens_ptr) {
    return false;
  }
  try {
    if (!cu::is_available() || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& y = *reinterpret_cast<array*>(y_ptr);
    const auto& w = *reinterpret_cast<array*>(weight_ptr);
    const auto& conv_w = *reinterpret_cast<array*>(conv_weight_ptr);
    const bool is_q8 = scales_ptr != nullptr;
    if ((y.ndim() != 2 && y.ndim() != 3) || y.dtype() != bfloat16 ||
        w.ndim() != 2 || conv_w.ndim() != 2 ||
        !is_bf16_or_f32(conv_w.dtype())) {
      return false;
    }
    const int t = y.shape(0);
    const int in_dim = (y.ndim() == 2) ? y.shape(1) : (y.shape(1) * y.shape(2));
    const int out_dim = w.shape(0);
    if (t <= 0 || t > 32 || in_dim <= 0 || out_dim <= 0 ||
        (out_dim % 16) != 0 ||
        conv_w.shape(0) != out_dim || conv_w.shape(1) != 4) {
      return false;
    }

    std::vector<array> inputs = {y, w};
    bool w_is_signed_i8 = false;
    if (is_q8) {
      const auto& sc = *reinterpret_cast<array*>(scales_ptr);
      if ((in_dim % 32) != 0 || sc.ndim() != 2 ||
          (sc.dtype() != float16 && sc.dtype() != bfloat16 &&
           sc.dtype() != float32) ||
          sc.shape(0) != out_dim || sc.shape(1) != in_dim / 32) {
        return false;
      }
      if (w.dtype() == uint32 && w.shape(1) == in_dim / 4) {
        w_is_signed_i8 = false;
      } else if (w.dtype() == int8 && w.shape(1) == in_dim) {
        w_is_signed_i8 = true;
      } else {
        return false;
      }
      inputs.push_back(sc);
    } else {
      if (w.dtype() != bfloat16 || (in_dim % 16) != 0 ||
          w.shape(1) != in_dim) {
        return false;
      }
    }
    inputs.push_back(conv_w);

    if (num_seqs > 1u) {
      const auto& cu = *reinterpret_cast<array*>(cu_seqlens_ptr);
      if (cu.ndim() != 1 || cu.dtype() != int32 ||
          cu.shape(0) != static_cast<int>(num_seqs + 1u)) {
        return false;
      }
      inputs.push_back(cu);
    }
    const bool has_res_a = res_a_ptr != nullptr;
    if (has_res_a) {
      const auto& ra = *reinterpret_cast<array*>(res_a_ptr);
      if (ra.ndim() != 2 || ra.shape(0) != t || ra.shape(1) != out_dim ||
          !is_bf16_or_f32(ra.dtype())) {
        return false;
      }
      inputs.push_back(ra);
    }
    const uint32_t h_count = packed_hist ? 1u : num_seqs;
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!hists_ptr[i]) return false;
      const auto& h = *reinterpret_cast<array*>(hists_ptr[i]);
      if (!is_bf16_or_f32(h.dtype())) return false;
      if (packed_hist) {
        if (h.ndim() != 3 || h.shape(0) != static_cast<int>(num_seqs) ||
            h.shape(1) != 3 || h.shape(2) != out_dim) {
          return false;
        }
      } else {
        if (h.ndim() != 2 || h.shape(0) != 3 || h.shape(1) != out_dim) {
          return false;
        }
      }
      inputs.push_back(h);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (!validate_tree_rows_array(tr, t)) {
        return false;
      }
      inputs.push_back(tr);
    }

    const bool emit_tape = out_tape != nullptr;
    Shape y_s{t, out_dim};
    Shape h_s = (num_seqs == 1u && !packed_hist)
        ? Shape{3, out_dim}
        : Shape{static_cast<int>(num_seqs), 3, out_dim};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2OProjSconvResidualCuda>(
        s, static_cast<uint32_t>(t), static_cast<uint32_t>(out_dim),
        static_cast<uint32_t>(in_dim), is_q8, w_is_signed_i8, num_seqs,
        packed_hist, has_res_a, has_tree, emit_tape);
    std::vector<Shape> out_shapes = {y_s, h_s};
    std::vector<Dtype> out_dtypes = {bfloat16, bfloat16};
    if (emit_tape) {
      out_shapes.push_back(y_s);
      out_dtypes.push_back(bfloat16);
    }
    auto results = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), std::move(prim),
        std::move(inputs));
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_history = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    if (emit_tape) {
      *out_tape = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    }
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_oproj_sconv_k4_ragged", e.what());
    return false;
  }
}

mlx_array* lm_head_softcap_cuda_generic(
    mlx_array* logits_ptr,
    mlx_array* bias_ptr,
    uint32_t out_cols,
    float softcap,
    bool bias_round_bf16) {
  if (!logits_ptr || out_cols == 0) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& logits = *reinterpret_cast<array*>(logits_ptr);
    if (logits.ndim() != 2 || !is_bf16_or_f32(logits.dtype()) ||
        logits.shape(0) <= 0 ||
        static_cast<uint32_t>(logits.shape(1)) < out_cols) {
      return nullptr;
    }
    std::vector<array> inputs = {logits};
    const bool has_bias = bias_ptr != nullptr;
    if (has_bias) {
      const auto& bias = *reinterpret_cast<array*>(bias_ptr);
      if (bias.ndim() != 2 || !is_bf16_or_f32(bias.dtype()) ||
          (bias.shape(0) != 1 && bias.shape(0) != logits.shape(0)) ||
          static_cast<uint32_t>(bias.shape(1)) < out_cols) {
        return nullptr;
      }
      inputs.push_back(bias);
    }
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2LmHeadSoftcapCuda>(
        s, out_cols, softcap, has_bias, bias_round_bf16);
    auto res = array(
        Shape{logits.shape(0), static_cast<int>(out_cols)},
        float32,
        std::move(prim),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_lm_head_softcap", e.what());
    return nullptr;
  }
}

mlx_array* lm_head_softcap_argmax_cuda_generic(
    mlx_array* logits_ptr,
    mlx_array* bias_ptr,
    uint32_t out_cols,
    float softcap,
    bool bias_round_bf16) {
  if (!logits_ptr || out_cols == 0) {
    return nullptr;
  }
  try {
    if (!cu::is_available()) {
      return nullptr;
    }
    const auto& logits = *reinterpret_cast<array*>(logits_ptr);
    if (logits.ndim() != 2 || !is_bf16_or_f32(logits.dtype()) ||
        logits.shape(0) <= 0 ||
        static_cast<uint32_t>(logits.shape(1)) < out_cols) {
      return nullptr;
    }
    std::vector<array> inputs = {logits};
    const bool has_bias = bias_ptr != nullptr;
    if (has_bias) {
      const auto& bias = *reinterpret_cast<array*>(bias_ptr);
      if (bias.ndim() != 2 || !is_bf16_or_f32(bias.dtype()) ||
          (bias.shape(0) != 1 && bias.shape(0) != logits.shape(0)) ||
          static_cast<uint32_t>(bias.shape(1)) < out_cols) {
        return nullptr;
      }
      inputs.push_back(bias);
    }
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2LmHeadSoftcapArgmaxCuda>(
        s, out_cols, softcap, has_bias, bias_round_bf16);
    auto res = array(
        Shape{logits.shape(0)},
        int32,
        std::move(prim),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_lm_head_softcap_argmax", e.what());
    return nullptr;
  }
}

}  // namespace mlx_node::inkling2_cuda

namespace mlx_node::muse_glimmer_cuda {

void precompile_inkling2_path_commit_module(mlx::core::cu::Device& device) {
  mlx_node::inkling2_cuda::ink2_jit_warm_bundle(
      device,
      "paged_ops",
      std::string_view(
          mlx_node::inkling2_cuda::kInk2PagedOpsCudaSrc,
          sizeof(mlx_node::inkling2_cuda::kInk2PagedOpsCudaSrc) - 1),
      mlx_node::inkling2_cuda::paged_ops_bundle_entries(device));
}

}  // namespace mlx_node::muse_glimmer_cuda

namespace mlx_node_internal {

bool paged_kv_path_commit_batch_cuda(
    mlx_array* const* k_pools_ptr,
    mlx_array* const* v_pools_ptr,
    mlx_array* const* k_scales_ptr,
    mlx_array* const* v_scales_ptr,
    size_t num_layers,
    mlx_array* src_slots_ptr,
    mlx_array* dst_slots_ptr,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_mode,
    mlx_array** out_k_pools,
    mlx_array** out_v_pools,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  return mlx_node::inkling2_cuda::paged_kv_path_commit_batch_cuda_impl(
      k_pools_ptr, v_pools_ptr, k_scales_ptr, v_scales_ptr, num_layers,
      src_slots_ptr, dst_slots_ptr, num_kv_heads, head_dim, block_size,
      kv_mode, out_k_pools, out_v_pools, out_k_scales, out_v_scales);
}

}  // namespace mlx_node_internal

#endif  // MLX_NODE_CUDA_ENABLED
