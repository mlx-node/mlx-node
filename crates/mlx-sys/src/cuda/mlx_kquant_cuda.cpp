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
#include "mlx_kquant.h"
#include "mlx_cuda_ops.h"

#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"
#include "mlx/transforms_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mlx::core::dflash2_rows {
bool cuda_launches_tree();
}  // namespace mlx::core::dflash2_rows

namespace mlx_node::muse_glimmer_cuda {
void precompile_paged_ops_module(mlx::core::cu::Device& device);
void precompile_inkling2_path_commit_module(mlx::core::cu::Device& device);
void precompile_dflash2_select_tree_module(mlx::core::cu::Device& device);
void precompile_fused_ops_module(mlx::core::cu::Device& device);
void precompile_hy4_nvfp4_few_module(mlx::core::cu::Device& device);
void precompile_hy4_nvfp4_prefill_module(mlx::core::cu::Device& device);
void precompile_hy4_nvfp4_fp4tc_module(mlx::core::cu::Device& device);
void precompile_gguf_repack_module(mlx::core::cu::Device& device);
void precompile_dflash2_sdpa_tc_few_module(mlx::core::cu::Device& device);
}  // namespace mlx_node::muse_glimmer_cuda

namespace mlx::core::kquant {

inline bool validate_kquant_prefill_x(const array& x, int& out_M, int& out_K) {
  if (x.dtype() != bfloat16 || x.ndim() < 2) {
    return false;
  }
  const int K = x.shape(-1);
  const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
  const uint64_t m_pad64 = (M64 > 0)
      ? static_cast<uint64_t>(((M64 + 127) / 128) * 128)
      : 0;
  if (M64 < 9 || M64 > (std::numeric_limits<int32_t>::max() - 127) ||
      K < 512 || (K % 256) != 0 ||
      m_pad64 * static_cast<uint64_t>(K) >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out_M = static_cast<int>(M64);
  out_K = K;
  return true;
}

inline bool validate_kquant_prefill_proj(
    int mode,
    int K,
    const array& w,
    const array& scales,
    const array& biases,
    int& out_N,
    bool& out_is_uniform) {
  out_is_uniform = false;
  if (mode < 0 || mode > 5 || K < 512 || (K % 256) != 0) {
    return false;
  }
  const int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  if (w.ndim() != 2 || w.shape(0) < 64 || (w.shape(0) % 64) != 0 ||
      w.dtype() != uint32 || w.shape(1) != expected_w_cols) {
    return false;
  }
  if (mode == 0 && biases.dtype() == float32) {
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == w.shape(0) &&
           scales.shape(1) == K / 16)) ||
        biases.ndim() != 2 || biases.shape(0) != w.shape(0) ||
        biases.shape(1) != K / 128) {
      return false;
    }
    out_N = w.shape(0);
    out_is_uniform = true;
    return true;
  }
  const int scale_cols = (mode == 3 || mode == 5) ? K / 32 : K / 16;
  const int bias_cols =
      mode == 5 ? K / 32 : ((mode == 0 || mode == 1) ? K / 128 : K / 256);
  const Dtype scale_dtype = (mode == 0 || mode == 1) ? uint8 : int8;
  if (scales.ndim() != 2 || scales.dtype() != scale_dtype ||
      scales.shape(0) != w.shape(0) || scales.shape(1) != scale_cols ||
      biases.ndim() != 2 || biases.dtype() != float16 ||
      biases.shape(0) != w.shape(0) || biases.shape(1) != bias_cols) {
    return false;
  }
  out_N = w.shape(0);
  return true;
}

inline bool validate_kquant_few_proj(
    int mode,
    bool tiled,
    int K,
    const array& w,
    const array& scales,
    const array& biases,
    bool& out_is_uniform) {
  out_is_uniform = false;
  const int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
  if (w.ndim() != 2 || w.shape(0) <= 0 || w.dtype() != uint32 ||
      w.shape(1) != K * bits / 32 || (tiled && w.shape(0) % 64 != 0)) {
    return false;
  }
  if (mode == 0 && tiled && biases.dtype() == float32) {
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == w.shape(0) &&
           scales.shape(1) == K / 16)) ||
        biases.ndim() != 2 || biases.shape(0) != w.shape(0) ||
        biases.shape(1) != K / 128) {
      return false;
    }
    out_is_uniform = true;
    return true;
  }
  const int scale_cols = (mode == 3 || mode == 5) ? K / 32 : K / 16;
  const int bias_cols =
      mode == 5 ? K / 32 : ((mode == 0 || mode == 1) ? K / 128 : K / 256);
  const Dtype scale_dtype = (mode == 0 || mode == 1) ? uint8 : int8;
  return scales.ndim() == 2 && scales.dtype() == scale_dtype &&
      scales.shape(0) == w.shape(0) && scales.shape(1) == scale_cols &&
      biases.ndim() == 2 && biases.dtype() == float16 &&
      biases.shape(0) == w.shape(0) && biases.shape(1) == bias_cols;
}

namespace {

static const char kernel_source[] =
#include "cuda/kquant.cu.inc"
    ;

static const char kquant_few_source[] =
#include "cuda/kquant_few.cu.inc"
    ;

static const char kquant_prefill_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/kquant_prefill.cu.inc"
    ;

bool kquant_disk_cache_enabled() {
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

static constexpr const char* kHotKQuantFewEntries[] = {
    "mlx_node_kquant_quantize_few",
    "mlx_node_kquant_q4k_t64_gemv_bf16<1,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_bf16<2,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_bf16<3,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_bf16<4,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<1,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<2,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<3,4,true>",
    "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<4,4,true>",
    "mlx_node_kquant_matmul_few<0,true,8,1,true>",
    "mlx_node_kquant_matmul_few_swiglu<8,1,true>",
    "mlx_node_kquant_q4k_t64_f32_gemv<1,true>",
    "mlx_node_kquant_q4k_t64_f32_gemv<2,true>",
    "mlx_node_kquant_q4k_t64_f32_gemv<3,true>",
    "mlx_node_kquant_q4k_t64_f32_gemv<4,true>",
    "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<1,true>",
    "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<2,true>",
    "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<3,true>",
    "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<4,true>",
    "mlx_node_kquant_q4k_argmax_stage2",
};

static constexpr const char* kHotKQuantQ4kuFewEntries[] = {
    "mlx_node_kquant_quantize_few_q4ku_segmajor",
    "mlx_node_kquant_q4ku_int8_b16_gemm<2>",
    "mlx_node_kquant_q4ku_int8_b16_gemm<3>",
    "mlx_node_kquant_q4ku_int8_b16_gemm<4>",
    "mlx_node_kquant_q4ku_int8_b16_swiglu<2>",
    "mlx_node_kquant_q4ku_int8_b16_swiglu<3>",
    "mlx_node_kquant_q4ku_int8_b16_swiglu<4>",
    "mlx_node_kquant_q4ku_xsum_bf16",
    "mlx_node_kquant_q4ku_bf16_b16_lm_f32<1>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_f32<2>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_f32<3>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_f32<4>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<1>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<2>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<3>",
    "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<4>",
};

static constexpr const char* kHotKQuantPrefillEntries[] = {
    "mlx_node_kquant_prefill_t64_bf16_64x64<0, false, true>",
    "mlx_node_kquant_prefill_t64_bf16_64x64<0, true, true>",
    "kquant_splitk_reduce_f32_to_bf16",
    "mlx_node_kquant_prefill_t64_bf16<0, true>",
    "mlx_node_kquant_prefill_t64_bf16_swiglu<true>",
};

static constexpr const char* kHotKQuantQ4kuPrefillEntries[] = {
    "mlx_node_kquant_quantize_prefill_q4ku",
    "mlx_node_kquant_prefill_t64_q4ku_int8_128x64",
    "mlx_node_kquant_prefill_t64_q4ku_int8_128x32_swiglu",
};

template <size_t N>
CUfunction kquant_hot_module_lookup(
    cu::Device& device,
    std::string_view src,
    const char* module_prefix,
    const char* const (&entries)[N],
    std::string_view entry,
    std::mutex& mu,
    std::unordered_map<
        int,
        std::shared_ptr<const std::pair<
            std::deque<std::string>,
            std::unordered_map<std::string_view, CUfunction>>>>& dev_tables,
    std::unordered_map<
        int,
        std::shared_ptr<const std::pair<
            std::deque<std::string>,
            std::unordered_map<std::string_view, CUfunction>>>>& tl_tables,
    const std::unordered_set<std::string_view>& hot_set,
    uint64_t module_hash) {
  if (device.compute_capability_major() < 8 ||
      hot_set.find(entry) == hot_set.end()) {
    return cu::jit_kernel(device, src, entry);
  }
  const int dev_id = device.cuda_device();
  if (auto it = tl_tables.find(dev_id); it != tl_tables.end()) {
    if (auto kit = it->second->second.find(entry);
        kit != it->second->second.end()) {
      return kit->second;
    }
  }
  using Table = std::pair<
      std::deque<std::string>,
      std::unordered_map<std::string_view, CUfunction>>;
  std::shared_ptr<const Table> table;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = dev_tables.find(dev_id); it != dev_tables.end()) {
      table = it->second;
    } else {
      const bool use_disk_cache = kquant_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? (std::string(module_prefix) + "_" + std::to_string(module_hash) +
             "_" + cu::jit_cache_signature(device))
          : (std::string(module_prefix) + "_" + std::to_string(module_hash) +
             "_" + std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));
      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(N);
            for (const char* name : entries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);
      auto built = std::make_shared<Table>();
      built->second.reserve(N);
      for (const char* name : entries) {
        CUfunction fn = module.get_kernel(name);
        built->first.emplace_back(name);
        built->second.emplace(std::string_view(built->first.back()), fn);
      }
      table = std::move(built);
      dev_tables.emplace(dev_id, table);
    }
  }
  tl_tables[dev_id] = table;
  return table->second.at(entry);
}

template <size_t N>
uint64_t kquant_hot_module_hash(
    std::string_view src, const char* const (&entries)[N]) {
  uint64_t h = cu::fnv1a_64(src);
  for (const char* name : entries) {
    h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  }
  return h;
}

CUfunction kquant_few_hot_kernel(cu::Device& device, std::string_view entry) {
  static const std::string_view src(
      kquant_few_source, sizeof(kquant_few_source) - 1);
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotKQuantFewEntries));
    for (const char* name : kHotKQuantFewEntries) s->emplace(name);
    return s;
  }();
  static const uint64_t hash =
      kquant_hot_module_hash(src, kHotKQuantFewEntries);
  using Table = std::pair<
      std::deque<std::string>,
      std::unordered_map<std::string_view, CUfunction>>;
  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const Table>>();
  thread_local std::unordered_map<int, std::shared_ptr<const Table>> tl_tables;
  return kquant_hot_module_lookup(
      device, src, "mlx_node_kquant_few_q4ku", kHotKQuantFewEntries, entry,
      *mu, *dev_tables, tl_tables, *hot_set, hash);
}

CUfunction kquant_q4ku_few_hot_kernel(cu::Device& device, std::string_view entry) {
  static const std::string_view src(
      kquant_few_source, sizeof(kquant_few_source) - 1);
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotKQuantQ4kuFewEntries));
    for (const char* name : kHotKQuantQ4kuFewEntries) s->emplace(name);
    return s;
  }();
  static const uint64_t hash =
      kquant_hot_module_hash(src, kHotKQuantQ4kuFewEntries);
  using Table = std::pair<
      std::deque<std::string>,
      std::unordered_map<std::string_view, CUfunction>>;
  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const Table>>();
  thread_local std::unordered_map<int, std::shared_ptr<const Table>> tl_tables;
  return kquant_hot_module_lookup(
      device, src, "mlx_node_kquant_q4ku_few_hot", kHotKQuantQ4kuFewEntries,
      entry, *mu, *dev_tables, tl_tables, *hot_set, hash);
}

CUfunction kquant_prefill_hot_kernel(cu::Device& device, std::string_view entry) {
  static const std::string_view src(
      kquant_prefill_source, sizeof(kquant_prefill_source) - 1);
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotKQuantPrefillEntries));
    for (const char* name : kHotKQuantPrefillEntries) s->emplace(name);
    return s;
  }();
  static const uint64_t hash =
      kquant_hot_module_hash(src, kHotKQuantPrefillEntries);
  using Table = std::pair<
      std::deque<std::string>,
      std::unordered_map<std::string_view, CUfunction>>;
  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const Table>>();
  thread_local std::unordered_map<int, std::shared_ptr<const Table>> tl_tables;
  return kquant_hot_module_lookup(
      device, src, "mlx_node_kquant_prefill_q4ku", kHotKQuantPrefillEntries,
      entry, *mu, *dev_tables, tl_tables, *hot_set, hash);
}

CUfunction kquant_q4ku_prefill_hot_kernel(
    cu::Device& device, std::string_view entry) {
  static const std::string_view src(
      kquant_prefill_source, sizeof(kquant_prefill_source) - 1);
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotKQuantQ4kuPrefillEntries));
    for (const char* name : kHotKQuantQ4kuPrefillEntries) s->emplace(name);
    return s;
  }();
  static const uint64_t hash =
      kquant_hot_module_hash(src, kHotKQuantQ4kuPrefillEntries);
  using Table = std::pair<
      std::deque<std::string>,
      std::unordered_map<std::string_view, CUfunction>>;
  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const Table>>();
  thread_local std::unordered_map<int, std::shared_ptr<const Table>> tl_tables;
  return kquant_hot_module_lookup(
      device, src, "mlx_node_kquant_q4ku_prefill_hot",
      kHotKQuantQ4kuPrefillEntries, entry, *mu, *dev_tables, tl_tables,
      *hot_set, hash);
}

void precompile_kquant_few_hot_module(cu::Device& device) {
  if (device.compute_capability_major() < 8) return;
  (void)kquant_few_hot_kernel(device, kHotKQuantFewEntries[0]);
}

void precompile_kquant_q4ku_few_hot_module(cu::Device& device) {
  if (device.compute_capability_major() < 8) return;
  (void)kquant_q4ku_few_hot_kernel(device, kHotKQuantQ4kuFewEntries[0]);
}

void precompile_kquant_prefill_hot_module(cu::Device& device) {
  if (device.compute_capability_major() < 8) return;
  (void)kquant_prefill_hot_kernel(device, kHotKQuantPrefillEntries[0]);
}

void precompile_kquant_q4ku_prefill_hot_module(cu::Device& device) {
  if (device.compute_capability_major() < 8) return;
  (void)kquant_q4ku_prefill_hot_kernel(device, kHotKQuantQ4kuPrefillEntries[0]);
}

int kquant_sm_count(int cuda_dev) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(cuda_dev); it != cache.end()) {
    return it->second;
  }
  int val = 0;
  if (cuDeviceGetAttribute(
          &val, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cuda_dev) !=
          CUDA_SUCCESS ||
      val <= 0) {
    val = 1;
  }
  cache.emplace(cuda_dev, val);
  return val;
}

int kquant_max_optin_smem(int cuda_dev) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(cuda_dev); it != cache.end()) {
    return it->second;
  }
  int val = 0;
  if (cuDeviceGetAttribute(
          &val, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
          cuda_dev) != CUDA_SUCCESS ||
      val < 0) {
    val = 0;
  }
  cache.emplace(cuda_dev, val);
  return val;
}

bool kquant_configure_kernel(
    CUfunction fn, int dyn_smem_bytes, int carveout_pct) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, std::pair<int, int>> configured;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = configured.find(fn);
      it != configured.end() && it->second.first >= dyn_smem_bytes &&
      it->second.second == carveout_pct) {
    return true;
  }
  if (dyn_smem_bytes > 0) {
    if (cuFuncSetAttribute(
            fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            dyn_smem_bytes) != CUDA_SUCCESS) {
      return false;
    }
  }
  if (carveout_pct >= 0) {
    cuFuncSetAttribute(
        fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  }
  configured[fn] = {dyn_smem_bytes, carveout_pct};
  return true;
}

int kquant_max_active_ctas_per_sm(CUfunction fn, int block_size) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(fn); it != cache.end()) {
    return it->second;
  }
  int ctas = 0;
  if (cuOccupancyMaxActiveBlocksPerMultiprocessor(
          &ctas, fn, block_size, 0) != CUDA_SUCCESS ||
      ctas <= 0) {
    ctas = 2;
  }
  cache.emplace(fn, ctas);
  return ctas;
}

struct ShapeInfo {
  int64_t strides[10]{};
  int32_t shape[10]{};
  int32_t ndim{};
};

struct Quant {
  int bits, group, ratio, scale_bytes, bias_entries;
  bool minimum, codebook, affine, tiled, uniform;
};

ShapeInfo shape_info(const array& a, int trailing_dims) {
  ShapeInfo info;
  const auto ndim = a.ndim() - trailing_dims;
  if (ndim > std::size(info.shape)) {
    throw std::invalid_argument("CUDA K-quant supports at most 10 batch dimensions");
  }
  info.ndim = static_cast<int32_t>(ndim);
  for (int i = 0; i < info.ndim; ++i) {
    info.shape[i] = a.shape(i);
    info.strides[i] = a.strides()[i];
  }
  return info;
}

Quant quant_info(Mode mode, Layout layout, bool uniform = false) {
  if (is_grid(mode)) {
    throw std::invalid_argument(
        std::string("CUDA K-quant does not support mode ") + mode_name(mode));
  }
  return {default_bits(mode), default_group_size(mode), super_ratio(mode),
          scale_bytes_per_group(mode), bias_entries_per_super_block(mode),
          has_sub_min(mode), uses_iq4nl_grid(mode), is_affine(mode),
          layout == Layout::Tiled64, uniform};
}

// Packed codes and their companions must have contiguous elements within each row.
array packed_rows(const array& a, const Stream& stream, cu::CommandEncoder& encoder) {
  if (a.shape(-1) <= 1 || a.strides().back() == 1) {
    return a;
  }
  auto copy = contiguous_copy_gpu(a, stream);
  encoder.add_temporary(copy);
  return copy;
}

void launch(cu::CommandEncoder& encoder, const char* name, const array& out,
            int work_per_block, cu::KernelArgs& args) {
  if (out.dtype() != float32 && out.dtype() != float16 && out.dtype() != bfloat16) {
    throw std::invalid_argument("CUDA K-quant requires float32, float16, or bfloat16");
  }
  const auto entry = std::string(name) + "<" + dtype_to_cuda_type(out.dtype()) + ">";
  const auto& device = encoder.device();
  // Invalidate cached kernels when either their source or GPU architecture changes.
  static const auto source_hash = std::hash<std::string_view>{}(kernel_source);
  const auto module_name =
      std::string(name) + "_" + std::to_string(source_hash) + "_" +
      dtype_to_string(out.dtype()) + "_" +
      std::to_string(device.compute_capability_major()) + "_" +
      std::to_string(device.compute_capability_minor());
  auto& module = cu::get_jit_module(encoder.device(), module_name, [&] {
    return std::make_tuple(false, std::string(kernel_source),
                           std::vector<std::string>{entry});
  });
  const auto blocks = std::min<size_t>((out.size() - 1) / work_per_block + 1, 65535);
  encoder.add_kernel_node_raw(module.get_kernel(entry), dim3(blocks), dim3(128),
                              {}, 0, args.args());
}

void matmul_cuda(const std::vector<array>& inputs, array& out, const Stream& stream,
                 Mode mode, Layout layout, bool transpose) {
  auto& encoder = cu::get_command_encoder(stream);
  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  if (out.size() == 0) {
    return;
  }
  const bool uniform = is_q4k_uniform(mode, layout, inputs[3]);
  const auto q = quant_info(mode, layout, uniform);
  const auto& x = inputs[0];
  const auto w = packed_rows(inputs[1], stream, encoder);
  const auto biases = packed_rows(inputs[3], stream, encoder);
  const auto scales = uniform ? biases : packed_rows(inputs[2], stream, encoder);
  const bool gather = inputs.size() == 6;
  const auto x_batch = shape_info(x, std::min<size_t>(2, x.ndim()));
  const auto w_batch = shape_info(w, 2);
  const auto s_batch = uniform ? ShapeInfo{} : shape_info(scales, 2);
  const auto b_batch = shape_info(biases, 2);
  const auto lhs_shape = gather ? shape_info(inputs[4], 0) : ShapeInfo{};
  const auto rhs_shape = gather ? shape_info(inputs[5], 0) : ShapeInfo{};
  const int M = x.ndim() > 1 ? x.shape(-2) : 1;
  const auto x_row = x.ndim() > 1 ? x.strides()[x.ndim() - 2] : 0;
  auto row_stride = [](const array& a) { return a.strides()[a.ndim() - 2]; };

  cu::KernelArgs args;
  encoder.set_input_array(x);
  args.append(x);
  encoder.set_input_array(w);
  args.append(w);
  if (!uniform) {
    encoder.set_input_array(scales);
  }
  args.append(scales);
  encoder.set_input_array(biases);
  args.append(biases);
  for (int i = 4; i < 6; ++i) {
    if (gather) {
      encoder.set_input_array(inputs[i]);
      args.append(inputs[i]);
    } else {
      args.append<CUdeviceptr>(0);
    }
  }
  encoder.set_output_array(out);
  args.append(out);
  args.append<int64_t>(out.size());
  args.append<int32_t>(M);
  args.append<int32_t>(out.shape(-1));
  args.append<int32_t>(x.shape(-1));
  args.append<int64_t>(x_row);
  args.append<int64_t>(x.strides().back());
  args.append<int64_t>(row_stride(w) * w.itemsize());
  args.append<int64_t>(uniform ? 0 : row_stride(scales) * scales.itemsize());
  args.append<int64_t>(row_stride(biases));
  for (const auto* info : {&x_batch, &w_batch, &s_batch, &b_batch, &lhs_shape, &rhs_shape}) {
    args.append_ptr(info);
  }
  args.append_ptr(&q);
  args.append(transpose);
  launch(encoder, "mlx_node_kquant_matmul", out, 4, args);
}

inline array alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

// Persistent per-(device, stream) workspace for KQuantFew / KQuantFewMulti `act`
// scratch buffer, eliminating per-linear cu::malloc_async churn across 300+
// linears per decode/verify step.
struct KQuantFewWorkspace {
  static constexpr size_t kMaxInt32Size =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());

  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_act = 0;
  std::optional<array> act;

  void reset_locked() {
    act.reset();
    cap_act = 0;
  }

  static size_t bucket_size(size_t need) {
    if (need <= (256u << 10)) return 256u << 10;
    if (need <= (512u << 10)) return 512u << 10;
    if (need <= (1u << 20)) return 1u << 20;
    if (need <= (2u << 20)) return 2u << 20;
    constexpr size_t kStep = 512u << 10;
    const size_t rounded = ((need + kStep - 1) / kStep) * kStep;
    return (rounded < need || rounded > kMaxInt32Size) ? kMaxInt32Size : rounded;
  }

  void ensure_locked(size_t need_bytes, cu::CommandEncoder& encoder) {
    if (act && need_bytes <= cap_act) {
      return;
    }
    if (need_bytes > kMaxInt32Size) {
      throw std::invalid_argument("KQuantFewWorkspace: size exceeds int32");
    }
    const size_t next_cap = bucket_size(need_bytes);
    array next_act =
        alloc_persistent({static_cast<int>(next_cap)}, uint8, encoder);
    if (act) {
      encoder.add_temporary(std::move(*act));
    }
    act = std::move(next_act);
    cap_act = next_cap;
  }
};

KQuantFewWorkspace& get_kquant_few_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, KQuantFewWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<KQuantFewWorkspace*> entries;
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

array acquire_kquant_few_act(
    cu::CommandEncoder& encoder, const Stream& stream, size_t need_bytes) {
  auto& ws = get_kquant_few_workspace(
      encoder.device().cuda_device(), stream.index);
  uint64_t my_gen = 0;
  std::optional<array> act_ref;
  {
    std::lock_guard<std::mutex> lk(ws.mu);
    ws.ensure_locked(need_bytes, encoder);
    my_gen = ++ws.use_gen;
    act_ref = *ws.act;
  }
  array act = std::move(*act_ref);
  encoder.add_temporary(act);
  encoder.add_completed_handler([&ws, my_gen]() {
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.use_gen == my_gen) {
      ws.reset_locked();
    }
  });
  return act;
}

// Persistent per-(device, stream) workspace for zero-DRAM Q4_K argmax partial
// (key, idx) reductions (at most 32 * 256 = 8192 elements = 32 KB per buffer).
struct KQuantArgmaxWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_elems = 0;
  std::optional<array> partial_keys;
  std::optional<array> partial_idxs;

  void reset_locked() {
    partial_keys.reset();
    partial_idxs.reset();
    cap_elems = 0;
  }

  void ensure_locked(size_t need_elems, cu::CommandEncoder& encoder) {
    if (partial_keys && partial_idxs && need_elems <= cap_elems) {
      return;
    }
    const size_t next_cap = std::max<size_t>(8192u, need_elems);
    array next_keys =
        alloc_persistent({static_cast<int>(next_cap)}, uint32, encoder);
    array next_idxs =
        alloc_persistent({static_cast<int>(next_cap)}, int32, encoder);
    if (partial_keys) {
      encoder.add_temporary(std::move(*partial_keys));
    }
    if (partial_idxs) {
      encoder.add_temporary(std::move(*partial_idxs));
    }
    partial_keys = std::move(next_keys);
    partial_idxs = std::move(next_idxs);
    cap_elems = next_cap;
  }
};

KQuantArgmaxWorkspace& get_kquant_argmax_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, KQuantArgmaxWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<KQuantArgmaxWorkspace*> entries;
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

void acquire_kquant_argmax_workspace(
    cu::CommandEncoder& encoder,
    const Stream& stream,
    size_t need_elems,
    std::optional<array>& out_keys,
    std::optional<array>& out_idxs) {
  auto& ws = get_kquant_argmax_workspace(
      encoder.device().cuda_device(), stream.index);
  uint64_t my_gen = 0;
  {
    std::lock_guard<std::mutex> lk(ws.mu);
    ws.ensure_locked(need_elems, encoder);
    my_gen = ++ws.use_gen;
    out_keys = *ws.partial_keys;
    out_idxs = *ws.partial_idxs;
  }
  encoder.add_temporary(*out_keys);
  encoder.add_temporary(*out_idxs);
  encoder.add_completed_handler([&ws, my_gen]() {
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.use_gen == my_gen) {
      ws.reset_locked();
    }
  });
}

void kquant_q4k_t64_gemv_dispatch(
    int M, int N, bool is_uniform, const char*& entry, int& k_warps) {
  static constexpr const char* kGemvEntries[4][2][2] = {
      {{"mlx_node_kquant_q4k_t64_gemv_bf16<1,4,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<1,4,true>"},
       {"mlx_node_kquant_q4k_t64_gemv_bf16<1,8,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<1,8,true>"}},
      {{"mlx_node_kquant_q4k_t64_gemv_bf16<2,4,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<2,4,true>"},
       {"mlx_node_kquant_q4k_t64_gemv_bf16<2,8,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<2,8,true>"}},
      {{"mlx_node_kquant_q4k_t64_gemv_bf16<3,4,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<3,4,true>"},
       {"mlx_node_kquant_q4k_t64_gemv_bf16<3,8,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<3,8,true>"}},
      {{"mlx_node_kquant_q4k_t64_gemv_bf16<4,4,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<4,4,true>"},
       {"mlx_node_kquant_q4k_t64_gemv_bf16<4,8,false>",
        "mlx_node_kquant_q4k_t64_gemv_bf16<4,8,true>"}},
  };
  const int widx = (N < 2048) ? 1 : 0;
  k_warps = widx ? 8 : 4;
  entry = kGemvEntries[M - 1][widx][is_uniform ? 1 : 0];
}

void kquant_few_dispatch(
    int mode, bool tiled, bool is_uniform, int num_halves, int N, int units,
    const char*& entry, int& num_warps) {
#define KQF_ENTRY_W(M, T, H)                                       \
  {"mlx_node_kquant_matmul_few<" #M "," #T ",4," #H ",false>",     \
   "mlx_node_kquant_matmul_few<" #M "," #T ",8," #H ",false>",     \
   "mlx_node_kquant_matmul_few<" #M "," #T ",16," #H ",false>"}
#define KQF_ENTRY_H(M, T)                                          \
  {KQF_ENTRY_W(M, T, 1), KQF_ENTRY_W(M, T, 2),                     \
   KQF_ENTRY_W(M, T, 3), KQF_ENTRY_W(M, T, 4)}
#define KQF_ENTRY_M(M) {KQF_ENTRY_H(M, false), KQF_ENTRY_H(M, true)}
  static constexpr const char* kEntries[6][2][4][3] = {
      KQF_ENTRY_M(0), KQF_ENTRY_M(1), KQF_ENTRY_M(2),
      KQF_ENTRY_M(3), KQF_ENTRY_M(4), KQF_ENTRY_M(5),
  };
#undef KQF_ENTRY_M
#undef KQF_ENTRY_H
#undef KQF_ENTRY_W
  static constexpr const char* kUniformQ4KEntries[4][3] = {
      {"mlx_node_kquant_matmul_few<0,true,4,1,true>",
       "mlx_node_kquant_matmul_few<0,true,8,1,true>",
       "mlx_node_kquant_matmul_few<0,true,16,1,true>"},
      {"mlx_node_kquant_matmul_few<0,true,4,2,true>",
       "mlx_node_kquant_matmul_few<0,true,8,2,true>",
       "mlx_node_kquant_matmul_few<0,true,16,2,true>"},
      {"mlx_node_kquant_matmul_few<0,true,4,3,true>",
       "mlx_node_kquant_matmul_few<0,true,8,3,true>",
       "mlx_node_kquant_matmul_few<0,true,16,3,true>"},
      {"mlx_node_kquant_matmul_few<0,true,4,4,true>",
       "mlx_node_kquant_matmul_few<0,true,8,4,true>",
       "mlx_node_kquant_matmul_few<0,true,16,4,true>"},
  };
  static constexpr int kWarps[3] = {4, 8, 16};
  int widx = 0;
  if (!tiled) {
    widx = (units >= 8 && mode != 0) ? 1 : 0;
  } else if (units < 8) {
    widx = 0;
  } else if ((units % 8 != 0) && (units % 4 == 0) && N >= 2048) {
    // Eliminate W=8 warp tail imbalance (e.g., 27B K=5120 -> units=20, K=17408 -> units=68)
    // when N >= 2048 (>= 128 CTAs) already saturates SM occupancy at W=4 with half the SMEM.
    widx = 0;
  } else {
    // 128-bit cp.async.cg double-buffered SMEM saturates DRAM at W=8 across all K-quant formats.
    widx = 1;
  }
  num_warps = kWarps[widx];
  if (mode == 0 && tiled && is_uniform) {
    entry = kUniformQ4KEntries[num_halves - 1][widx];
  } else {
    entry = kEntries[mode][tiled ? 1 : 0][num_halves - 1][widx];
  }
}

void launch_kquant_few_quantize(
    cu::CommandEncoder& encoder,
    const array& x,
    const array& act,
    int M,
    int K,
    int num_halves) {
  const int units = K / 256;
  encoder.set_input_array(x);
  encoder.set_output_array(act);
  cu::KernelArgs qargs;
  qargs.append(x);
  qargs.append(act);
  qargs.append<int32_t>(M);
  qargs.append<int32_t>(K);
  CUfunction quantize = nullptr;
  if (num_halves == 1) {
    quantize = kquant_few_hot_kernel(
        encoder.device(), "mlx_node_kquant_quantize_few");
  } else if (num_halves == 2) {
    quantize = kquant_few_hot_kernel(
        encoder.device(), "mlx_node_kquant_quantize_few_16");
  } else {
    quantize = kquant_few_hot_kernel(
        encoder.device(), "mlx_node_kquant_quantize_few_nh");
    qargs.append<int32_t>(num_halves);
  }
  const int q_groups = units * 64 * num_halves;
  encoder.add_kernel_node_raw(
      quantize, dim3((q_groups + 15) / 16), dim3(128), {}, 0, qargs.args());
}

void launch_kquant_few_q4ku_segmajor_quantize(
    cu::CommandEncoder& encoder,
    const array& x,
    const array& act,
    int M,
    int M_pad,
    int K) {
  const int units = K / 256;
  const int total_groups = units * M_pad;
  encoder.set_input_array(x);
  encoder.set_output_array(act);
  CUfunction quantize = kquant_q4ku_few_hot_kernel(
      encoder.device(), "mlx_node_kquant_quantize_few_q4ku_segmajor");
  cu::KernelArgs qargs;
  qargs.append(x);
  qargs.append(act);
  qargs.append<int32_t>(M);
  qargs.append<int32_t>(M_pad);
  qargs.append<int32_t>(K);
  encoder.add_kernel_node_raw(
      quantize, dim3(static_cast<uint32_t>((total_groups + 7) / 8)), dim3(256),
      {}, 0, qargs.args());
}

void launch_kquant_q4ku_xsum_bf16(
    cu::CommandEncoder& encoder,
    const array& x,
    const array& xsum_buf,
    int M,
    int M_pad,
    int K) {
  const int units = K / 256;
  const int total_groups = units * M_pad;
  encoder.set_input_array(x);
  encoder.set_output_array(xsum_buf);
  CUfunction fn = kquant_q4ku_few_hot_kernel(
      encoder.device(), "mlx_node_kquant_q4ku_xsum_bf16");
  cu::KernelArgs args;
  args.append(x);
  args.append(xsum_buf);
  args.append<int32_t>(M);
  args.append<int32_t>(M_pad);
  args.append<int32_t>(K);
  encoder.add_kernel_node_raw(
      fn, dim3(static_cast<uint32_t>((total_groups + 7) / 8)), dim3(256),
      {}, 0, args.args());
}

void launch_kquant_q4k_t64_gemv(
    cu::CommandEncoder& encoder,
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    array& out,
    int M,
    int N,
    int K,
    bool is_uniform) {
  const char* entry = nullptr;
  int k_warps = 4;
  kquant_q4k_t64_gemv_dispatch(M, N, is_uniform, entry, k_warps);
  auto kernel = kquant_few_hot_kernel(encoder.device(), entry);
  encoder.set_input_array(w);
  if (!is_uniform) {
    encoder.set_input_array(scales);
  }
  encoder.set_input_array(biases);
  encoder.set_input_array(x);
  encoder.set_output_array(out);
  cu::KernelArgs args;
  args.append(w);
  args.append(scales);
  args.append(biases);
  args.append(x);
  args.append(out);
  args.append<int32_t>(N);
  args.append<int32_t>(K);
  encoder.add_kernel_node_raw(
      kernel, dim3(static_cast<uint32_t>(N / 32)),
      dim3(32, static_cast<uint32_t>(k_warps)), {}, 0, args.args());
}

class KQuantFew : public UnaryPrimitive {
public:
  explicit KQuantFew(Stream stream, int mode, bool tiled, bool is_uniform = false)
      : UnaryPrimitive(stream),
        mode_(mode),
        tiled_(tiled),
        is_uniform_(is_uniform) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantFew requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2) {
      throw std::invalid_argument("KQuantFew: unsupported replay shape");
    }
    const int K = inputs[0].shape(-1);
    const int64_t M64 =
        (K > 0) ? (static_cast<int64_t>(inputs[0].size()) / K) : 0;
    bool is_u = false;
    if (M64 < 1 || M64 > 32 || K < 256 || K % 256 != 0 ||
        !validate_kquant_few_proj(
            mode_, tiled_, K, inputs[1], inputs[2], inputs[3], is_u) ||
        is_u != is_uniform_) {
      throw std::invalid_argument("KQuantFew: unsupported replay shape");
    }
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array biases = is_uniform_
        ? cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array scales = is_uniform_
        ? biases
        : cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    const int N = w.shape(0);
    const int M = static_cast<int>(M64);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    // Single-launch direct BF16 Q4_K Tiled64 GEMV for M in 1..4:
    // eliminates quantize_few launch, act workspace, 8-row padding, and warp tail idle.
    if (mode_ == 0 && tiled_ && M <= 4 && (N % 64) == 0) {
      launch_kquant_q4k_t64_gemv(
          encoder, x, w, scales, biases, out, M, N, K, is_uniform_);
      return;
    }

    const int num_halves = (M + 7) / 8;
    const int units = K / 256;

    // Cand D-2a: Segment-major W4A8 INT8-TC for uniform Q4_K (`q4ku@t64`) at M = 9..32
    // (0 B spills, 2-3 CTAs/SM with carveout=50, K=256 INT32 accum, 0% warp tail idle).
    if (M >= 9 && mode_ == 0 && tiled_ && is_uniform_ &&
        encoder.device().compute_capability_major() >= 8 &&
        (K % 512) == 0 && (N % 16) == 0) {
      static constexpr const char* kD2aGemmEntries[3] = {
          "mlx_node_kquant_q4ku_int8_b16_gemm<2>",
          "mlx_node_kquant_q4ku_int8_b16_gemm<3>",
          "mlx_node_kquant_q4ku_int8_b16_gemm<4>",
      };
      const int M_pad = num_halves * 8;
      const size_t need_act =
          static_cast<size_t>(units) * static_cast<size_t>(M_pad) * 264u;
      array act = acquire_kquant_few_act(encoder, stream(), need_act);
      launch_kquant_few_q4ku_segmajor_quantize(encoder, x, act, M, M_pad, K);
      CUfunction matmul = kquant_q4ku_few_hot_kernel(
          encoder.device(), kD2aGemmEntries[num_halves - 2]);
      kquant_configure_kernel(matmul, 0, 50);
      encoder.set_input_array(w);
      encoder.set_input_array(biases);
      encoder.set_input_array(act);
      encoder.set_output_array(out);
      encoder.set_output_array(act);
      cu::KernelArgs args;
      args.append(w);
      args.append(biases);
      args.append(act);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          matmul, dim3(static_cast<uint32_t>(N / 16)), dim3(32, 8), {}, 0,
          args.args());
      return;
    }

    const size_t need_act =
        static_cast<size_t>(num_halves) * static_cast<size_t>(units) * 2560u;
    array act = acquire_kquant_few_act(encoder, stream(), need_act);

    launch_kquant_few_quantize(encoder, x, act, M, K, num_halves);

    const char* entry = nullptr;
    int num_warps = 4;
    kquant_few_dispatch(
        mode_, tiled_, is_uniform_, num_halves, N, units, entry, num_warps);
    auto matmul = kquant_few_hot_kernel(encoder.device(), entry);
    encoder.set_input_array(w);
    if (!is_uniform_) {
      encoder.set_input_array(scales);
    }
    encoder.set_input_array(biases);
    encoder.set_input_array(act);
    encoder.set_output_array(out);
    // Mark pooled workspace buffer as output so CUDA Graph dependency tracking
    // enforces strict happens-before before subsequent reuse.
    encoder.set_output_array(act);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(act);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    encoder.add_kernel_node_raw(
        matmul, dim3((N + 15) / 16), dim3(32, num_warps), {}, 0, args.args());
  }

  DEFINE_NAME(KQuantFew)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantFew*>(&other);
    return rhs && rhs->mode_ == mode_ && rhs->tiled_ == tiled_ &&
        rhs->is_uniform_ == is_uniform_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2 || inputs[1].ndim() != 2) {
      throw std::invalid_argument("KQuantFew: invalid inputs");
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

private:
  int mode_;
  bool tiled_;
  bool is_uniform_;
};

// Direct FP32-output Tiled64 Q4_K (standard or uniform) matmul on CUDA
// (1 <= M <= 32, N % 64 == 0, K % 256 == 0, BF16 x -> Float32 [..., N]).
// Shares the exact same FP32 accumulation order as KQuantMatmulQ4KArgmaxCuda.
class KQuantMatmulQ4KF32Cuda final : public UnaryPrimitive {
 public:
  KQuantMatmulQ4KF32Cuda(Stream stream, bool is_uniform)
      : UnaryPrimitive(stream), is_uniform_(is_uniform) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantMatmulQ4KF32Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != uint32) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KF32Cuda: invalid input rank, dtype, or count");
    }
    const int K = inputs[0].shape(-1);
    const int N = inputs[1].shape(0);
    if (K < 256 || (K % 256) != 0 || N <= 0 || (N % kTileRows) != 0 ||
        inputs[1].shape(1) != K / 8 ||
        inputs[0].size() % static_cast<size_t>(K) != 0) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KF32Cuda: invalid dimensions");
    }
    const int64_t M64 =
        static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
    if (M64 < 1 || M64 > 32) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KF32Cuda: M must be in 1..32");
    }
    bool is_u = false;
    if (!validate_kquant_few_proj(
            0, /*tiled=*/true, K, inputs[1], inputs[2], inputs[3], is_u) ||
        is_u != is_uniform_) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KF32Cuda: incompatible weight/scale/bias layout");
    }
    const int M = static_cast<int>(M64);
    if (out.dtype() != float32 ||
        out.size() != static_cast<size_t>(M) * static_cast<size_t>(N)) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KF32Cuda: output shape/dtype mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array biases = is_uniform_
        ? cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array scales = is_uniform_
        ? biases
        : cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (M <= 4) {
      encoder.set_input_array(w);
      if (!is_uniform_) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_output_array(out);
      static constexpr const char* kGemvF32Entries[4][2] = {
          {"mlx_node_kquant_q4k_t64_f32_gemv<1,false>",
           "mlx_node_kquant_q4k_t64_f32_gemv<1,true>"},
          {"mlx_node_kquant_q4k_t64_f32_gemv<2,false>",
           "mlx_node_kquant_q4k_t64_f32_gemv<2,true>"},
          {"mlx_node_kquant_q4k_t64_f32_gemv<3,false>",
           "mlx_node_kquant_q4k_t64_f32_gemv<3,true>"},
          {"mlx_node_kquant_q4k_t64_f32_gemv<4,false>",
           "mlx_node_kquant_q4k_t64_f32_gemv<4,true>"},
      };
      auto kernel = kquant_few_hot_kernel(
          encoder.device(), kGemvF32Entries[M - 1][is_uniform_ ? 1 : 0]);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(x);
      args.append(out);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>(N / 32), 1, 1),
          dim3(32, 4, 1), {}, 0, args.args());
    } else if (
        is_uniform_ && encoder.device().compute_capability_major() >= 8 &&
        (K % 512) == 0 && (N % 16) == 0) {
      // Cand D-1a: Exact W4A16 direct-BF16 LM head with pre-summed xsum (carveout=50).
      static constexpr const char* kD1aLmF32Entries[4] = {
          "mlx_node_kquant_q4ku_bf16_b16_lm_f32<1>",
          "mlx_node_kquant_q4ku_bf16_b16_lm_f32<2>",
          "mlx_node_kquant_q4ku_bf16_b16_lm_f32<3>",
          "mlx_node_kquant_q4ku_bf16_b16_lm_f32<4>",
      };
      const int m_tiles = (M + 7) / 8;
      const int M_pad = m_tiles * 8;
      const size_t need_xsum =
          static_cast<size_t>(K / 256) * static_cast<size_t>(M_pad) * sizeof(float);
      array xsum_buf = acquire_kquant_few_act(encoder, stream(), need_xsum);
      launch_kquant_q4ku_xsum_bf16(encoder, x, xsum_buf, M, M_pad, K);
      CUfunction kernel = kquant_q4ku_few_hot_kernel(
          encoder.device(), kD1aLmF32Entries[m_tiles - 1]);
      kquant_configure_kernel(kernel, 0, 50);
      encoder.set_input_array(w);
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_input_array(xsum_buf);
      encoder.set_output_array(out);
      encoder.set_output_array(xsum_buf);
      cu::KernelArgs args;
      args.append(w);
      args.append(biases);
      args.append(x);
      args.append(xsum_buf);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>(N / 16), 1, 1),
          dim3(32, 8, 1), {}, 0, args.args());
    } else {
      encoder.set_input_array(w);
      if (!is_uniform_) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_output_array(out);
      static constexpr const char* kMmaF32Entries[4][2] = {
          {"mlx_node_kquant_q4k_t64_f32_mma<1,false>",
           "mlx_node_kquant_q4k_t64_f32_mma<1,true>"},
          {"mlx_node_kquant_q4k_t64_f32_mma<2,false>",
           "mlx_node_kquant_q4k_t64_f32_mma<2,true>"},
          {"mlx_node_kquant_q4k_t64_f32_mma<3,false>",
           "mlx_node_kquant_q4k_t64_f32_mma<3,true>"},
          {"mlx_node_kquant_q4k_t64_f32_mma<4,false>",
           "mlx_node_kquant_q4k_t64_f32_mma<4,true>"},
      };
      const int m_tiles = (M + 7) / 8;
      auto kernel = kquant_few_hot_kernel(
          encoder.device(), kMmaF32Entries[m_tiles - 1][is_uniform_ ? 1 : 0]);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(x);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>(N / 16), 1, 1),
          dim3(32, 4, 1), {}, 0, args.args());
    }
  }

  DEFINE_NAME(KQuantMatmulQ4KF32Cuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantMatmulQ4KF32Cuda*>(&other);
    return rhs && rhs->is_uniform_ == is_uniform_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
      throw std::invalid_argument("KQuantMatmulQ4KF32Cuda: invalid inputs");
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

 private:
  bool is_uniform_;
};

// Zero-DRAM 2-stage Tiled64 Q4_K (standard or uniform) softcapped argmax on
// CUDA (1 <= M <= 32, N % 64 == 0, K % 256 == 0, BF16 x -> Int32 [M]).
class KQuantMatmulQ4KArgmaxCuda final : public UnaryPrimitive {
 public:
  KQuantMatmulQ4KArgmaxCuda(Stream stream, float softcap, bool is_uniform)
      : UnaryPrimitive(stream), softcap_(softcap), is_uniform_(is_uniform) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantMatmulQ4KArgmaxCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KArgmaxCuda: invalid input rank or count");
    }
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array biases =
        cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder);
    array scales = is_uniform_
        ? biases
        : cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);

    const int K = x.shape(-1);
    const int V = w.shape(0);
    if (K < 256 || (K % 256) != 0 || V <= 0 || (V % 64) != 0 ||
        w.shape(1) != K / 8 || x.size() % static_cast<size_t>(K) != 0) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KArgmaxCuda: invalid dimensions");
    }
    const int64_t M64 =
        static_cast<int64_t>(x.size() / static_cast<size_t>(K));
    if (M64 < 1 || M64 > 32) {
      throw std::invalid_argument(
          "KQuantMatmulQ4KArgmaxCuda: M must be in 1..32");
    }
    const int M = static_cast<int>(M64);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const bool use_d1a = (M >= 5 && is_uniform_ &&
                          encoder.device().compute_capability_major() >= 8 &&
                          (K % 512) == 0 && (V % 16) == 0);
    const int m_tiles = (M + 7) / 8;
    CUfunction stage1 = nullptr;
    if (M <= 4) {
      static constexpr const char* kGemvArgmaxEntries[4][2] = {
          {"mlx_node_kquant_q4k_t64_argmax_gemv_stage1<1,false>",
           "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<1,true>"},
          {"mlx_node_kquant_q4k_t64_argmax_gemv_stage1<2,false>",
           "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<2,true>"},
          {"mlx_node_kquant_q4k_t64_argmax_gemv_stage1<3,false>",
           "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<3,true>"},
          {"mlx_node_kquant_q4k_t64_argmax_gemv_stage1<4,false>",
           "mlx_node_kquant_q4k_t64_argmax_gemv_stage1<4,true>"},
      };
      stage1 = kquant_few_hot_kernel(
          encoder.device(),
          kGemvArgmaxEntries[M - 1][is_uniform_ ? 1 : 0]);
    } else if (use_d1a) {
      static constexpr const char* kD1aArgmaxEntries[4] = {
          "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<1>",
          "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<2>",
          "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<3>",
          "mlx_node_kquant_q4ku_bf16_b16_lm_argmax<4>",
      };
      stage1 = kquant_q4ku_few_hot_kernel(
          encoder.device(), kD1aArgmaxEntries[m_tiles - 1]);
      kquant_configure_kernel(stage1, 0, 50);
    } else {
      static constexpr const char* kMmaArgmaxEntries[4][2] = {
          {"mlx_node_kquant_q4k_t64_argmax_mma_stage1<1,false>",
           "mlx_node_kquant_q4k_t64_argmax_mma_stage1<1,true>"},
          {"mlx_node_kquant_q4k_t64_argmax_mma_stage1<2,false>",
           "mlx_node_kquant_q4k_t64_argmax_mma_stage1<2,true>"},
          {"mlx_node_kquant_q4k_t64_argmax_mma_stage1<3,false>",
           "mlx_node_kquant_q4k_t64_argmax_mma_stage1<3,true>"},
          {"mlx_node_kquant_q4k_t64_argmax_mma_stage1<4,false>",
           "mlx_node_kquant_q4k_t64_argmax_mma_stage1<4,true>"},
      };
      stage1 = kquant_few_hot_kernel(
          encoder.device(),
          kMmaArgmaxEntries[m_tiles - 1][is_uniform_ ? 1 : 0]);
    }

    // SM-aligned persistent CTA grid (eliminates 256/48 = 5.33 wave tail on 48-SM GPUs).
    const int sm_count = kquant_sm_count(encoder.device().cuda_device());
    const int max_tiles = (M <= 4) ? (V / 32) : (V / 16);
    const int ctas_per_sm = (M <= 4)
        ? 4
        : kquant_max_active_ctas_per_sm(stage1, use_d1a ? 256 : 128);
    const int max_mult = std::max(1, 256 / std::max(1, sm_count));
    const int num_ctas = std::max(
        1, std::min(max_tiles, sm_count * std::min(ctas_per_sm, max_mult)));
    const size_t need_elems =
        static_cast<size_t>(M) * static_cast<size_t>(num_ctas);
    std::optional<array> partial_keys_ref;
    std::optional<array> partial_idxs_ref;
    acquire_kquant_argmax_workspace(
        encoder, stream(), need_elems, partial_keys_ref, partial_idxs_ref);
    const array& partial_keys = *partial_keys_ref;
    const array& partial_idxs = *partial_idxs_ref;

    if (M <= 4) {
      encoder.set_input_array(w);
      if (!is_uniform_) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_output_array(partial_keys);
      encoder.set_output_array(partial_idxs);
      cu::KernelArgs s1args;
      s1args.append(w);
      s1args.append(scales);
      s1args.append(biases);
      s1args.append(x);
      s1args.append(partial_keys);
      s1args.append(partial_idxs);
      s1args.append<int32_t>(V);
      s1args.append<int32_t>(K);
      s1args.append<float>(softcap_);
      encoder.add_kernel_node_raw(
          stage1, dim3(static_cast<uint32_t>(num_ctas), 1, 1),
          dim3(32, 4, 1), {}, 0, s1args.args());
    } else if (use_d1a) {
      const int M_pad = m_tiles * 8;
      const size_t need_xsum =
          static_cast<size_t>(K / 256) * static_cast<size_t>(M_pad) * sizeof(float);
      array xsum_buf = acquire_kquant_few_act(encoder, stream(), need_xsum);
      launch_kquant_q4ku_xsum_bf16(encoder, x, xsum_buf, M, M_pad, K);
      encoder.set_input_array(w);
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_input_array(xsum_buf);
      encoder.set_output_array(partial_keys);
      encoder.set_output_array(partial_idxs);
      encoder.set_output_array(xsum_buf);
      cu::KernelArgs s1args;
      s1args.append(w);
      s1args.append(biases);
      s1args.append(x);
      s1args.append(xsum_buf);
      s1args.append(partial_keys);
      s1args.append(partial_idxs);
      s1args.append<int32_t>(M);
      s1args.append<int32_t>(V);
      s1args.append<int32_t>(K);
      s1args.append<float>(softcap_);
      encoder.add_kernel_node_raw(
          stage1, dim3(static_cast<uint32_t>(num_ctas), 1, 1),
          dim3(32, 8, 1), {}, 0, s1args.args());
    } else {
      encoder.set_input_array(w);
      if (!is_uniform_) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_output_array(partial_keys);
      encoder.set_output_array(partial_idxs);
      cu::KernelArgs s1args;
      s1args.append(w);
      s1args.append(scales);
      s1args.append(biases);
      s1args.append(x);
      s1args.append(partial_keys);
      s1args.append(partial_idxs);
      s1args.append<int32_t>(M);
      s1args.append<int32_t>(V);
      s1args.append<int32_t>(K);
      s1args.append<float>(softcap_);
      encoder.add_kernel_node_raw(
          stage1, dim3(static_cast<uint32_t>(num_ctas), 1, 1),
          dim3(32, 4, 1), {}, 0, s1args.args());
    }

    // Stage 2: deterministic lowest-index reduction across num_ctas -> Int32 [M]
    encoder.set_input_array(partial_keys);
    encoder.set_input_array(partial_idxs);
    encoder.set_output_array(out);
    // Mark pooled workspace buffers as outputs so CUDA Graph dependency tracking
    // enforces strict happens-before before reuse.
    encoder.set_output_array(partial_keys);
    encoder.set_output_array(partial_idxs);
    auto stage2 = kquant_few_hot_kernel(
        encoder.device(), "mlx_node_kquant_q4k_argmax_stage2");
    cu::KernelArgs s2args;
    s2args.append(partial_keys);
    s2args.append(partial_idxs);
    s2args.append(out);
    s2args.append<int32_t>(num_ctas);
    encoder.add_kernel_node_raw(
        stage2, dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(256, 1, 1), {}, 0, s2args.args());
  }

  DEFINE_NAME(KQuantMatmulQ4KArgmaxCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantMatmulQ4KArgmaxCuda*>(&other);
    if (!rhs || rhs->is_uniform_ != is_uniform_) {
      return false;
    }
    uint32_t lhs_bits = 0;
    uint32_t rhs_bits = 0;
    std::memcpy(&lhs_bits, &softcap_, sizeof(lhs_bits));
    std::memcpy(&rhs_bits, &rhs->softcap_, sizeof(rhs_bits));
    return lhs_bits == rhs_bits;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int K = inputs[0].shape(-1);
    const int M = (K > 0) ? static_cast<int>(inputs[0].size() / K) : 0;
    return {Shape{M}};
  }

 private:
  float softcap_;
  bool is_uniform_;
};

// Zero-DRAM 2-stage Q6_K RowMajor Greedy Argmax LM Head (M in 1..=16, K % 256 == 0).
// Returns (argmax_ids: int32 [M], max_vals: float32 [M]) without materializing [M, V].
class KQuantQ6kLmHeadArgmax final : public Primitive {
 public:
  explicit KQuantQ6kLmHeadArgmax(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KQuantQ6kLmHeadArgmax requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array biases = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    if (x.ndim() < 2) {
      throw std::invalid_argument("KQuantQ6kLmHeadArgmax: unsupported shape");
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int V = w.shape(0);
    if (M64 < 1 || M64 > 16 || V <= 0 || K < 256 || K % 256 != 0) {
      throw std::invalid_argument("KQuantQ6kLmHeadArgmax: unsupported shape");
    }
    const int M = static_cast<int>(M64);
    const bool m16 = (M > 8);
    const int units = K / 256;

    // 1. Quantize activations x -> act (identical to KQuantFew)
    array act(Shape{units * (m16 ? 5120 : 2560)}, uint8, nullptr, {});
    act.set_data(cu::malloc_async(act.nbytes(), encoder));
    encoder.add_temporary(act);

    encoder.set_input_array(x);
    encoder.set_output_array(act);
    auto quantize = kquant_few_hot_kernel(
        encoder.device(),
        m16 ? "mlx_node_kquant_quantize_few_16" : "mlx_node_kquant_quantize_few");
    cu::KernelArgs qargs;
    qargs.append(x);
    qargs.append(act);
    qargs.append<int32_t>(M);
    qargs.append<int32_t>(K);
    const int q_groups = units * (m16 ? 128 : 64);
    encoder.add_kernel_node_raw(
        quantize, dim3((q_groups + 15) / 16), dim3(128), {}, 0, qargs.args());

    // 2. Stage 1 persistent Q6_K argmax (writes only M * num_ctas candidates!)
    const int num_row_tiles = (V + 15) / 16;
    const int num_ctas = std::min(num_row_tiles, 256);
    array partial_vals(Shape{M, num_ctas}, float32, nullptr, {});
    array partial_idxs(Shape{M, num_ctas}, int32, nullptr, {});
    partial_vals.set_data(cu::malloc_async(partial_vals.nbytes(), encoder));
    partial_idxs.set_data(cu::malloc_async(partial_idxs.nbytes(), encoder));
    encoder.add_temporary(partial_vals);
    encoder.add_temporary(partial_idxs);

    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_input_array(biases);
    encoder.set_input_array(act);
    encoder.set_output_array(partial_vals);
    encoder.set_output_array(partial_idxs);

    auto stage1 = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        m16 ? "mlx_node_kquant_q6k_lm_head_argmax_stage1<8, true>"
            : "mlx_node_kquant_q6k_lm_head_argmax_stage1<8, false>");
    cu::KernelArgs s1args;
    s1args.append(w);
    s1args.append(scales);
    s1args.append(biases);
    s1args.append(act);
    s1args.append(partial_vals);
    s1args.append(partial_idxs);
    s1args.append<int32_t>(M);
    s1args.append<int32_t>(V);
    s1args.append<int32_t>(K);
    encoder.add_kernel_node_raw(
        stage1, dim3(static_cast<uint32_t>(num_ctas), 1, 1),
        dim3(32, 8, 1), {}, 0, s1args.args());

    // 3. Stage 2 final reduction -> (out_ids: i32 [M], out_vals: f32 [M])
    auto& out_ids = outputs[0];
    auto& out_vals = outputs[1];
    out_ids.set_data(cu::malloc_async(out_ids.nbytes(), encoder));
    out_vals.set_data(cu::malloc_async(out_vals.nbytes(), encoder));
    encoder.set_input_array(partial_vals);
    encoder.set_input_array(partial_idxs);
    encoder.set_output_array(out_ids);
    encoder.set_output_array(out_vals);

    auto stage2 = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        "mlx_node_kquant_q6k_lm_head_argmax_stage2");
    cu::KernelArgs s2args;
    s2args.append(partial_vals);
    s2args.append(partial_idxs);
    s2args.append(out_ids);
    s2args.append(out_vals);
    s2args.append<int32_t>(num_ctas);
    encoder.add_kernel_node_raw(
        stage2, dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(256, 1, 1), {}, 0, s2args.args());
  }

  DEFINE_NAME(KQuantQ6kLmHeadArgmax)
  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const KQuantQ6kLmHeadArgmax*>(&other) != nullptr;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int K = inputs[0].shape(-1);
    const int M = (K > 0) ? static_cast<int>(inputs[0].size() / K) : 0;
    return {Shape{M}, Shape{M}};
  }
};

// Persistent per-(device, stream) workspace for KQuantPrefill and
// KQuantPrefillMulti. Eliminates per-GEMM cu::malloc_async churn for
// xq ([K/64, M_pad, 64] uint8), x_scales ([K/256, M_pad] f32), and
// x_qsums ([K/256, M_pad, 8] int16); generation-gated stream completion
// handler returns all buffers to MLX's buffer_cache_ once the stream goes idle.
struct KQuantPrefillWorkspace {
  static constexpr size_t kMaxInt32Size =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());

  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_xq = 0;
  size_t cap_scales = 0;
  size_t cap_qsums = 0;
  size_t cap_meta = 0;
  std::optional<array> xq;
  std::optional<array> x_scales;
  std::optional<array> x_qsums;
  std::optional<array> x_meta;

  void reset_locked() {
    xq.reset();
    x_scales.reset();
    x_qsums.reset();
    x_meta.reset();
    cap_xq = 0;
    cap_scales = 0;
    cap_qsums = 0;
    cap_meta = 0;
  }

  static size_t bucket_size(
      size_t need, size_t b0, size_t b1, size_t b2, size_t b3, size_t step) {
    if (need <= b0) return b0;
    if (need <= b1) return b1;
    if (need <= b2) return b2;
    if (need <= b3) return b3;
    const size_t rounded = ((need + step - 1) / step) * step;
    return (rounded < need || rounded > kMaxInt32Size) ? kMaxInt32Size : rounded;
  }

  void ensure_q4ku_locked(
      size_t need_xq, size_t need_meta_f32, cu::CommandEncoder& encoder) {
    const bool grow_xq = (!xq || need_xq > cap_xq);
    const bool grow_meta = (!x_meta || need_meta_f32 > cap_meta);
    if (!grow_xq && !grow_meta) {
      return;
    }
    size_t next_cap_xq = cap_xq;
    size_t next_cap_meta = cap_meta;
    std::optional<array> next_xq;
    std::optional<array> next_meta;
    if (grow_xq) {
      next_cap_xq = bucket_size(
          need_xq, 4u << 20, 16u << 20, 48u << 20, 96u << 20, 16u << 20);
      next_xq =
          alloc_persistent({static_cast<int>(next_cap_xq)}, uint8, encoder);
    }
    if (grow_meta) {
      next_cap_meta = bucket_size(
          need_meta_f32, 131072, 524288, 1048576, 2097152, 524288);
      next_meta = alloc_persistent(
          {static_cast<int>(next_cap_meta)}, float32, encoder);
    }
    if (grow_xq) {
      if (xq) encoder.add_temporary(std::move(*xq));
      xq = std::move(next_xq);
      cap_xq = next_cap_xq;
    }
    if (grow_meta) {
      if (x_meta) encoder.add_temporary(std::move(*x_meta));
      x_meta = std::move(next_meta);
      cap_meta = next_cap_meta;
    }
  }

  void ensure_locked(
      size_t need_xq, size_t need_scales, size_t need_qsums,
      cu::CommandEncoder& encoder) {
    const bool grow_xq = (!xq || need_xq > cap_xq);
    const bool grow_scales = (!x_scales || need_scales > cap_scales);
    const bool grow_qsums = (!x_qsums || need_qsums > cap_qsums);
    if (!grow_xq && !grow_scales && !grow_qsums) {
      return;
    }

    // Allocate all replacement buffers into local temporaries first so any OOM
    // leaves the existing workspace intact for subsequent requests.
    size_t next_cap_xq = cap_xq;
    size_t next_cap_scales = cap_scales;
    size_t next_cap_qsums = cap_qsums;
    std::optional<array> next_xq;
    std::optional<array> next_scales;
    std::optional<array> next_qsums;

    if (grow_xq) {
      next_cap_xq = bucket_size(
          need_xq, 4u << 20, 16u << 20, 48u << 20, 96u << 20, 16u << 20);
      next_xq =
          alloc_persistent({static_cast<int>(next_cap_xq)}, uint8, encoder);
    }
    if (grow_scales) {
      next_cap_scales = bucket_size(
          need_scales, 65536, 262144, 524288, 1048576, 262144);
      next_scales = alloc_persistent(
          {static_cast<int>(next_cap_scales)}, float32, encoder);
    }
    if (grow_qsums) {
      next_cap_qsums = bucket_size(
          need_qsums, 262144, 1048576, 2097152, 4194304, 1048576);
      next_qsums = alloc_persistent(
          {static_cast<int>(next_cap_qsums)}, int16, encoder);
    }

    // Atomically publish new buffers + capacities, then retire replaced ones
    // through encoder completion so prior enqueued kernels never see freed memory.
    std::optional<array> old_bufs[3];
    size_t n_old = 0;
    auto stage_retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow_xq) {
      stage_retire(xq);
      xq = std::move(next_xq);
      cap_xq = next_cap_xq;
    }
    if (grow_scales) {
      stage_retire(x_scales);
      x_scales = std::move(next_scales);
      cap_scales = next_cap_scales;
    }
    if (grow_qsums) {
      stage_retire(x_qsums);
      x_qsums = std::move(next_qsums);
      cap_qsums = next_cap_qsums;
    }
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }
};

KQuantPrefillWorkspace& get_kquant_prefill_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, KQuantPrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<KQuantPrefillWorkspace*> entries;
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
  uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

enum class KQuantPrefillPath {
  Bf16,
  Bf16_64x64,
  Int8Q4ku_128x64,
  Int8_256,
  Int8Fallback,
};

inline bool is_bf16_path(KQuantPrefillPath path) {
  return path == KQuantPrefillPath::Bf16 ||
      path == KQuantPrefillPath::Bf16_64x64;
}

static constexpr int kQ4kuPrefill128x64Smem = 41984;

struct KQuantPrefillDispatch {
  KQuantPrefillPath path = KQuantPrefillPath::Int8Fallback;
  CUfunction fn = nullptr;
  CUfunction reduce_fn = nullptr;
  int smem_bytes = 0;
  int split_k = 1;
};

int kquant_bf16_smem_bytes(int mode) {
  // Exact DynSmem size in mlx_node_kquant_prefill_t64_bf16<mode>:
  // mode 0,3: 47104 B, mode 1: 48640 B, mode 2: 50176 B.
  const int bits = (mode == 1) ? 5 : ((mode == 2) ? 6 : 4);
  return 24576 + 3 * 2 * (16 * bits) * 16 + 16384;
}

int kquant_int8_256_smem_bytes(int mode, bool is_uniform) {
  // Exact DynSmem size in mlx_node_kquant_prefill_t64_int8_256<mode, is_uniform>:
  // mode 0 uniform (Q4_KU): 83008 B, mode 0 (Q4_K): 94480 B,
  // mode 1 (Q5_K): 97552 B, mode 3 (IQ4_XS): 85072 B.
  const int bits = (mode == 1) ? 5 : 4;
  const bool has_min = (mode == 0 || mode == 1);
  const int wraw = 3 * 2 * 2 * (16 * bits) * 16;
  if (mode == 0 && is_uniform) {
    return 49152 + 16384 + wraw + 32 + 1024 + 1024 + 48 + 1024 + 1024 + 1024;
  }
  return 49152 + 16384 + wraw + 2048 + 2048 + 1024 +
      (has_min ? (1024 + 4096 + 4096 + 256) : 64) + 16 + 1024 + 1024;
}

KQuantPrefillDispatch resolve_kquant_prefill_dispatch(
    cu::CommandEncoder& encoder, int mode, bool is_uniform, int M, int N, int K) {
  static constexpr const char* kPrefillFallbackEntries[6] = {
      "mlx_node_kquant_prefill_t64<0, false>",
      "mlx_node_kquant_prefill_t64<1, false>",
      "mlx_node_kquant_prefill_t64<2, false>",
      "mlx_node_kquant_prefill_t64<3, false>",
      "mlx_node_kquant_prefill_t64<4, false>",
      "mlx_node_kquant_prefill_t64<5, false>",
  };
  static constexpr const char* kPrefillBf16Entries[4] = {
      "mlx_node_kquant_prefill_t64_bf16<0, false>",
      "mlx_node_kquant_prefill_t64_bf16<1, false>",
      "mlx_node_kquant_prefill_t64_bf16<2, false>",
      "mlx_node_kquant_prefill_t64_bf16<3, false>",
  };
  static constexpr const char* kPrefillBf16_64x64Entries[4][2] = {
      {"mlx_node_kquant_prefill_t64_bf16_64x64<0, false, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<0, true, false>"},
      {"mlx_node_kquant_prefill_t64_bf16_64x64<1, false, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<1, true, false>"},
      {"mlx_node_kquant_prefill_t64_bf16_64x64<2, false, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<2, true, false>"},
      {"mlx_node_kquant_prefill_t64_bf16_64x64<3, false, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<3, true, false>"},
  };
  // Q6_K (mode == 2) is intentionally nullptr here and always routes to
  // `mlx_node_kquant_prefill_t64_bf16<2>` (or `bf16_64x64<2>`): Q6_K uses
  // 16-element sub-groups (`sc[16]` per 256-elem superblock), so a single
  // `mma.m16n8k32.s8` (which reduces k=0..31 into one int32) cannot apply
  // distinct sub-scales `sc[2*s]` (k=0..15) and `sc[2*s+1]` (k=16..31) without
  // losing precision. Splitting to `mma.m16n8k16.s8` halves MACs/inst to BF16
  // parity (2048 MACs/inst) while doubling per-MMA I2F+FFMA rescaling overhead
  // and adding INT8 activation quantization error/launch cost, whereas
  // `t64_bf16<2>` applies exact per-16-elem scales in BF16 SMEM unpack at 2
  // CTAs/SM with 0 spills and full BF16 activation precision.
  static constexpr const char* kPrefillInt8_256Entries[4] = {
      "mlx_node_kquant_prefill_t64_int8_256<0, false>",
      "mlx_node_kquant_prefill_t64_int8_256<1, false>",
      nullptr,
      "mlx_node_kquant_prefill_t64_int8_256<3, false>",
  };
  const bool uniform_q4k = (mode == 0 && is_uniform);

  const int sm_major = encoder.device().compute_capability_major();
  if (sm_major >= 8 && mode >= 0 && mode <= 3) {
    const int cuda_dev = encoder.device().cuda_device();
    const int max_optin = kquant_max_optin_smem(cuda_dev);
    // Cand P-2: 128x64x64 INT8-TC for uniform Q4_K (`q4ku@t64`) at M >= 128
    // (2 CTAs/SM, 41,984 B dyn SMEM, K=256 INT32 accum, 0 B spills).
    if (uniform_q4k && M >= 128 && (K % 256) == 0 && (N % 64) == 0 &&
        max_optin >= kQ4kuPrefill128x64Smem) {
      CUfunction fn = kquant_q4ku_prefill_hot_kernel(
          encoder.device(), "mlx_node_kquant_prefill_t64_q4ku_int8_128x64");
      if (kquant_configure_kernel(fn, kQ4kuPrefill128x64Smem, 100)) {
        return {
            KQuantPrefillPath::Int8Q4ku_128x64, fn, nullptr,
            kQ4kuPrefill128x64Smem, 1};
      }
    }

    const int sm_count = kquant_sm_count(cuda_dev);
    const int64_t ctas_128 =
        static_cast<int64_t>((M + 127) / 128) *
        static_cast<int64_t>(((N / 64) + 1) / 2);
    if (M <= 64 || ctas_128 < sm_count) {
      const int64_t ctas_64 =
          static_cast<int64_t>((M + 63) / 64) * static_cast<int64_t>(N / 64);
      const int units = K / 256;
      int split_k = 1;
      if (ctas_64 > 0 && ctas_64 < sm_count && units >= 2) {
        const int64_t target = (sm_count + ctas_64 - 1) / ctas_64;
        split_k = static_cast<int>(
            std::min<int64_t>({target, 8, static_cast<int64_t>(units)}));
        const uint64_t out_elems =
            static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        constexpr uint64_t kMaxPartialBytes = 64ull << 20; // 64 MiB cap
        while (split_k > 1 &&
               static_cast<uint64_t>(split_k) * out_elems * 4ull >
                   kMaxPartialBytes) {
          --split_k;
        }
      }
      const char* entry = uniform_q4k
          ? (split_k > 1
                 ? "mlx_node_kquant_prefill_t64_bf16_64x64<0, true, true>"
                 : "mlx_node_kquant_prefill_t64_bf16_64x64<0, false, true>")
          : kPrefillBf16_64x64Entries[mode][split_k > 1 ? 1 : 0];
      CUfunction fn = kquant_prefill_hot_kernel(encoder.device(), entry);
      kquant_configure_kernel(fn, 0, 100);
      CUfunction reduce_fn = nullptr;
      if (split_k > 1) {
        reduce_fn = kquant_prefill_hot_kernel(
            encoder.device(), "kquant_splitk_reduce_f32_to_bf16");
      }
      return {KQuantPrefillPath::Bf16_64x64, fn, reduce_fn, 0, split_k};
    }

    if (mode == 2 || M < 256) {
      const int smem = kquant_bf16_smem_bytes(mode);
      if (max_optin >= smem) {
        const char* entry = uniform_q4k
            ? "mlx_node_kquant_prefill_t64_bf16<0, true>"
            : kPrefillBf16Entries[mode];
        CUfunction fn = kquant_prefill_hot_kernel(encoder.device(), entry);
        if (kquant_configure_kernel(fn, smem, 100)) {
          return {KQuantPrefillPath::Bf16, fn, nullptr, smem, 1};
        }
      }
    } else if (kPrefillInt8_256Entries[mode] != nullptr) {
      const int smem = kquant_int8_256_smem_bytes(mode, uniform_q4k);
      if (max_optin >= smem) {
        const char* entry = uniform_q4k
            ? "mlx_node_kquant_prefill_t64_int8_256<0, true>"
            : kPrefillInt8_256Entries[mode];
        CUfunction fn = kquant_prefill_hot_kernel(encoder.device(), entry);
        if (kquant_configure_kernel(fn, smem, 100)) {
          return {KQuantPrefillPath::Int8_256, fn, nullptr, smem, 1};
        }
      }
    }
  }
  const char* entry = uniform_q4k
      ? "mlx_node_kquant_prefill_t64<0, true>"
      : kPrefillFallbackEntries[mode];
  CUfunction fn = kquant_prefill_hot_kernel(encoder.device(), entry);
  return {KQuantPrefillPath::Int8Fallback, fn, nullptr, 0, 1};
}

void launch_kquant_bf16_prefill(
    cu::CommandEncoder& encoder,
    const KQuantPrefillDispatch& disp,
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    array& out,
    int M,
    int N,
    int K,
    bool is_uniform) {
  if (disp.path == KQuantPrefillPath::Bf16_64x64) {
    const uint32_t num_tiles = static_cast<uint32_t>(
        static_cast<int64_t>((M + 63) / 64) * static_cast<int64_t>(N / 64));
    if (disp.split_k <= 1) {
      encoder.set_input_array(x);
      encoder.set_input_array(w);
      if (!is_uniform) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(x);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      args.append<int32_t>(1);
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles, 1, 1), dim3(128), {}, 0, args.args());
      return;
    }

    array partials(Shape{disp.split_k, M, N}, float32, nullptr, {});
    partials.set_data(cu::malloc_async(partials.nbytes(), encoder));
    encoder.add_temporary(partials);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    if (!is_uniform) {
      encoder.set_input_array(scales);
    }
    encoder.set_input_array(biases);
    encoder.set_output_array(partials);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(x);
    args.append(partials);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<int32_t>(disp.split_k);
    encoder.add_kernel_node_raw(
        disp.fn,
        dim3(num_tiles, static_cast<uint32_t>(disp.split_k), 1),
        dim3(128),
        {},
        0,
        args.args());

    encoder.set_input_array(partials);
    encoder.set_output_array(out);
    const uint64_t total_elems =
        static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const uint32_t total_f4 = static_cast<uint32_t>(total_elems >> 2);
    cu::KernelArgs rargs;
    rargs.append(partials);
    rargs.append(out);
    rargs.append<uint64_t>(total_elems);
    rargs.append<int32_t>(disp.split_k);
    encoder.add_kernel_node_raw(
        disp.reduce_fn, dim3((total_f4 + 255u) / 256u), dim3(256), {}, 0,
        rargs.args());
    return;
  }

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  if (!is_uniform) {
    encoder.set_input_array(scales);
  }
  encoder.set_input_array(biases);
  encoder.set_output_array(out);
  cu::KernelArgs args;
  args.append(w);
  args.append(scales);
  args.append(biases);
  args.append(x);
  args.append(out);
  args.append<int32_t>(M);
  args.append<int32_t>(N);
  args.append<int32_t>(K);
  const uint32_t num_tiles = static_cast<uint32_t>(
      static_cast<int64_t>((M + 127) / 128) *
      static_cast<int64_t>(((N / 64) + 1) / 2));
  encoder.add_kernel_node_raw(
      disp.fn, dim3(num_tiles), dim3(256), {},
      static_cast<uint32_t>(disp.smem_bytes), args.args());
}

class KQuantPrefill : public UnaryPrimitive {
public:
  explicit KQuantPrefill(Stream stream, int mode, bool is_uniform = false)
      : UnaryPrimitive(stream), mode_(mode), is_uniform_(is_uniform) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantPrefill requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    int M = 0;
    int K = 0;
    int N = 0;
    bool is_uniform = false;
    if (inputs.size() != 4 ||
        !validate_kquant_prefill_x(inputs[0], M, K) ||
        !validate_kquant_prefill_proj(
            mode_, K, inputs[1], inputs[2], inputs[3], N, is_uniform) ||
        is_uniform != is_uniform_ ||
        out.dtype() != bfloat16 ||
        out.size() != static_cast<size_t>(M) * static_cast<size_t>(N)) {
      throw std::invalid_argument("KQuantPrefill: unsupported replay shape");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const auto disp =
        resolve_kquant_prefill_dispatch(encoder, mode_, is_uniform_, M, N, K);

    const int M_pad = ((M + 127) / 128) * 128;
    const uint64_t need_xq64 =
        static_cast<uint64_t>(M_pad) * static_cast<uint64_t>(K);
    CUfunction quantize_fn = nullptr;
    if (!is_bf16_path(disp.path)) {
      if (need_xq64 > KQuantPrefillWorkspace::kMaxInt32Size) {
        throw std::invalid_argument("KQuantPrefill: workspace size exceeds int32");
      }
      quantize_fn = (disp.path == KQuantPrefillPath::Int8Q4ku_128x64)
          ? kquant_q4ku_prefill_hot_kernel(
                encoder.device(), "mlx_node_kquant_quantize_prefill_q4ku")
          : kquant_prefill_hot_kernel(
                encoder.device(), "mlx_node_kquant_quantize_prefill");
    }

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array biases = is_uniform_
        ? cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array scales = is_uniform_
        ? biases
        : cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (is_bf16_path(disp.path)) {
      launch_kquant_bf16_prefill(
          encoder, disp, x, w, scales, biases, out, M, N, K, is_uniform_);
      return;
    }

    const int units = K / 256;
    const int64_t total_groups = static_cast<int64_t>(M_pad) * units;
    const size_t need_xq = static_cast<size_t>(need_xq64);

    if (disp.path == KQuantPrefillPath::Int8Q4ku_128x64) {
      const size_t need_meta_f32 =
          static_cast<size_t>(units) * static_cast<size_t>(M_pad) * 2u;
      auto& ws = get_kquant_prefill_workspace(
          encoder.device().cuda_device(), stream().index);
      uint64_t my_gen = 0;
      std::optional<array> xq_ref, x_meta_ref;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_q4ku_locked(need_xq, need_meta_f32, encoder);
        my_gen = ++ws.use_gen;
        xq_ref = *ws.xq;
        x_meta_ref = *ws.x_meta;
      }
      const array& xq = *xq_ref;
      const array& x_meta = *x_meta_ref;
      encoder.add_temporary(xq);
      encoder.add_temporary(x_meta);
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen) {
          ws.reset_locked();
        }
      });

      encoder.set_input_array(x);
      encoder.set_output_array(xq);
      encoder.set_output_array(x_meta);
      cu::KernelArgs qargs;
      qargs.append(x);
      qargs.append(xq);
      qargs.append(x_meta);
      qargs.append<int32_t>(M);
      qargs.append<int32_t>(M_pad);
      qargs.append<int32_t>(K);
      const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
      encoder.add_kernel_node_raw(
          quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());

      encoder.set_input_array(w);
      encoder.set_input_array(biases);
      encoder.set_input_array(xq);
      encoder.set_input_array(x_meta);
      encoder.set_output_array(out);
      encoder.set_output_array(xq);
      encoder.set_output_array(x_meta);
      cu::KernelArgs args;
      args.append(w);
      args.append(biases);
      args.append(xq);
      args.append(x_meta);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(M_pad);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      const uint32_t num_tiles = static_cast<uint32_t>(
          static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(N / 64));
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles), dim3(256), {},
          static_cast<uint32_t>(disp.smem_bytes), args.args());
      return;
    }

    const size_t need_scales =
        static_cast<size_t>(units) * static_cast<size_t>(M_pad);
    const size_t need_qsums = need_scales * 8;
    auto& ws = get_kquant_prefill_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> xq_ref, x_scales_ref, x_qsums_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(need_xq, need_scales, need_qsums, encoder);
      my_gen = ++ws.use_gen;
      xq_ref = *ws.xq;
      x_scales_ref = *ws.x_scales;
      x_qsums_ref = *ws.x_qsums;
    }
    const array& xq = *xq_ref;
    const array& x_scales = *x_scales_ref;
    const array& x_qsums = *x_qsums_ref;
    encoder.add_temporary(xq);
    encoder.add_temporary(x_scales);
    encoder.add_temporary(x_qsums);
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });

    encoder.set_input_array(x);
    encoder.set_output_array(xq);
    encoder.set_output_array(x_scales);
    encoder.set_output_array(x_qsums);
    cu::KernelArgs qargs;
    qargs.append(x);
    qargs.append(xq);
    qargs.append(x_scales);
    qargs.append(x_qsums);
    qargs.append<int32_t>(M);
    qargs.append<int32_t>(M_pad);
    qargs.append<int32_t>(K);
    const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
    encoder.add_kernel_node_raw(
        quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());

    encoder.set_input_array(w);
    if (!is_uniform_) {
      encoder.set_input_array(scales);
    }
    encoder.set_input_array(biases);
    encoder.set_input_array(xq);
    encoder.set_input_array(x_scales);
    encoder.set_input_array(x_qsums);
    encoder.set_output_array(out);
    // Mark persistent workspace buffers as outputs of the GEMM so CUDA Graph
    // dependency tracking enforces strict happens-before before reuse.
    encoder.set_output_array(xq);
    encoder.set_output_array(x_scales);
    encoder.set_output_array(x_qsums);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(xq);
    args.append(x_scales);
    args.append(x_qsums);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(M_pad);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    if (disp.path == KQuantPrefillPath::Int8_256) {
      const uint32_t num_tiles = static_cast<uint32_t>(
          static_cast<int64_t>((M_pad + 255) / 256) *
          static_cast<int64_t>(((N / 64) + 1) / 2));
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles), dim3(256), {},
          static_cast<uint32_t>(disp.smem_bytes), args.args());
    } else {
      const uint32_t num_tiles = static_cast<uint32_t>(
          static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(N / 64));
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles), dim3(256), {}, 0, args.args());
    }
  }

  DEFINE_NAME(KQuantPrefill)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantPrefill*>(&other);
    return rhs && rhs->mode_ == mode_ && rhs->is_uniform_ == is_uniform_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2 || inputs[1].ndim() != 2) {
      throw std::invalid_argument("KQuantPrefill: invalid inputs");
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

private:
  int mode_;
  bool is_uniform_;
};

class KQuantFewMulti : public Primitive {
public:
  KQuantFewMulti(
      Stream stream,
      std::vector<int> modes,
      std::vector<bool> tiled,
      std::vector<bool> is_uniform)
      : Primitive(stream),
        modes_(std::move(modes)),
        tiled_(std::move(tiled)),
        is_uniform_(std::move(is_uniform)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KQuantFewMulti requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    const size_t count = modes_.size();
    if (inputs.size() != 1 + count * 3 || outputs.size() != count ||
        inputs[0].ndim() < 2) {
      throw std::invalid_argument("KQuantFewMulti: unsupported replay shape");
    }
    const int K = inputs[0].shape(-1);
    const int64_t M64 =
        (K > 0) ? (static_cast<int64_t>(inputs[0].size()) / K) : 0;
    if (M64 < 1 || M64 > 32 || K < 256 || K % 256 != 0) {
      throw std::invalid_argument("KQuantFewMulti: unsupported replay shape");
    }
    for (size_t p = 0; p < count; ++p) {
      bool is_u = false;
      if (!validate_kquant_few_proj(
              modes_[p], tiled_[p], K, inputs[1 + p * 3], inputs[2 + p * 3],
              inputs[3 + p * 3], is_u) ||
          is_u != is_uniform_[p]) {
        throw std::invalid_argument(
            "KQuantFewMulti: unsupported replay projection shape");
      }
    }
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const int M = static_cast<int>(M64);
    const int num_halves = (M + 7) / 8;
    const int units = K / 256;

    bool all_d2a = (M >= 9 &&
                    encoder.device().compute_capability_major() >= 8 &&
                    (K % 512) == 0);
    if (all_d2a) {
      for (size_t p = 0; p < count; ++p) {
        const int N = inputs[1 + p * 3].shape(0);
        if (!(modes_[p] == 0 && tiled_[p] && is_uniform_[p] && (N % 16) == 0)) {
          all_d2a = false;
          break;
        }
      }
    }

    if (all_d2a) {
      static constexpr const char* kD2aGemmEntries[3] = {
          "mlx_node_kquant_q4ku_int8_b16_gemm<2>",
          "mlx_node_kquant_q4ku_int8_b16_gemm<3>",
          "mlx_node_kquant_q4ku_int8_b16_gemm<4>",
      };
      const int M_pad = num_halves * 8;
      const size_t need_act =
          static_cast<size_t>(units) * static_cast<size_t>(M_pad) * 264u;
      array act = acquire_kquant_few_act(encoder, stream(), need_act);
      launch_kquant_few_q4ku_segmajor_quantize(encoder, x, act, M, M_pad, K);
      CUfunction matmul = kquant_q4ku_few_hot_kernel(
          encoder.device(), kD2aGemmEntries[num_halves - 2]);
      kquant_configure_kernel(matmul, 0, 50);
      for (size_t p = 0; p < count; ++p) {
        array w = cu::ensure_row_contiguous_aligned<16>(
            inputs[1 + p * 3], stream(), encoder);
        array biases = cu::ensure_row_contiguous_aligned<8>(
            inputs[3 + p * 3], stream(), encoder);
        const int N = w.shape(0);
        auto& out = outputs[p];
        out.set_data(cu::malloc_async(out.nbytes(), encoder));
        encoder.set_input_array(w);
        encoder.set_input_array(biases);
        encoder.set_input_array(act);
        encoder.set_output_array(out);
        encoder.set_output_array(act);
        cu::KernelArgs args;
        args.append(w);
        args.append(biases);
        args.append(act);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(N);
        args.append<int32_t>(K);
        encoder.add_kernel_node_raw(
            matmul, dim3(static_cast<uint32_t>(N / 16)), dim3(32, 8), {}, 0,
            args.args());
      }
      return;
    }

    bool any_needs_act = false;
    for (size_t p = 0; p < count; ++p) {
      const int N = inputs[1 + p * 3].shape(0);
      if (!(modes_[p] == 0 && tiled_[p] && M <= 4 && (N % 64) == 0)) {
        any_needs_act = true;
        break;
      }
    }

    std::optional<array> act_opt;
    if (any_needs_act) {
      const size_t need_act =
          static_cast<size_t>(num_halves) * static_cast<size_t>(units) * 2560u;
      act_opt.emplace(acquire_kquant_few_act(encoder, stream(), need_act));
      launch_kquant_few_quantize(encoder, x, *act_opt, M, K, num_halves);
    }

    for (size_t p = 0; p < count; ++p) {
      const bool is_u = is_uniform_[p];
      array w = cu::ensure_row_contiguous_aligned<16>(inputs[1 + p * 3], stream(), encoder);
      array biases = is_u
          ? cu::ensure_row_contiguous_aligned<8>(inputs[3 + p * 3], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<4>(inputs[3 + p * 3], stream(), encoder);
      array scales = is_u
          ? biases
          : cu::ensure_row_contiguous_aligned<16>(inputs[2 + p * 3], stream(), encoder);
      const int N = w.shape(0);
      auto& out = outputs[p];
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      if (modes_[p] == 0 && tiled_[p] && M <= 4 && (N % 64) == 0) {
        launch_kquant_q4k_t64_gemv(
            encoder, x, w, scales, biases, out, M, N, K, is_u);
        continue;
      }
      const array& act = *act_opt;
      const char* entry = nullptr;
      int num_warps = 4;
      kquant_few_dispatch(
          modes_[p], tiled_[p], is_u, num_halves, N, units, entry, num_warps);
      auto matmul = kquant_few_hot_kernel(encoder.device(), entry);
      encoder.set_input_array(w);
      if (!is_u) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(act);
      encoder.set_output_array(out);
      // Mark pooled workspace buffer as output of each matmul so CUDA Graph
      // dependency tracking enforces strict happens-before before reuse.
      encoder.set_output_array(act);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(act);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          matmul, dim3((N + 15) / 16), dim3(32, num_warps), {}, 0, args.args());
    }
  }

  DEFINE_NAME(KQuantFewMulti)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantFewMulti*>(&other);
    return rhs && rhs->modes_ == modes_ && rhs->tiled_ == tiled_ &&
        rhs->is_uniform_ == is_uniform_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 1 + modes_.size() * 3 || inputs[0].ndim() < 2) {
      throw std::invalid_argument("KQuantFewMulti: invalid inputs");
    }
    std::vector<Shape> shapes;
    shapes.reserve(modes_.size());
    for (size_t p = 0; p < modes_.size(); ++p) {
      if (inputs[1 + p * 3].ndim() != 2) {
        throw std::invalid_argument("KQuantFewMulti: invalid weight rank");
      }
      auto shape = inputs[0].shape();
      shape.back() = inputs[1 + p * 3].shape(0);
      shapes.push_back(std::move(shape));
    }
    return shapes;
  }

private:
  std::vector<int> modes_;
  std::vector<bool> tiled_;
  std::vector<bool> is_uniform_;
};

class KQuantPrefillMulti : public Primitive {
public:
  KQuantPrefillMulti(
      Stream stream,
      std::vector<int> modes,
      std::vector<bool> is_uniform)
      : Primitive(stream),
        modes_(std::move(modes)),
        is_uniform_(std::move(is_uniform)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KQuantPrefillMulti requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    const size_t count = modes_.size();
    int M = 0;
    int K = 0;
    if (inputs.size() != 1 + count * 3 || outputs.size() != count ||
        !validate_kquant_prefill_x(inputs[0], M, K)) {
      throw std::invalid_argument("KQuantPrefillMulti: unsupported replay shape");
    }

    std::vector<int> proj_Ns;
    proj_Ns.reserve(count);
    for (size_t p = 0; p < count; ++p) {
      int N = 0;
      bool is_u = false;
      if (!validate_kquant_prefill_proj(
              modes_[p], K, inputs[1 + p * 3], inputs[2 + p * 3],
              inputs[3 + p * 3], N, is_u) ||
          is_u != is_uniform_[p] ||
          outputs[p].dtype() != bfloat16 ||
          outputs[p].size() !=
              static_cast<size_t>(M) * static_cast<size_t>(N)) {
        throw std::invalid_argument(
            "KQuantPrefillMulti: unsupported replay projection shape");
      }
      proj_Ns.push_back(N);
    }

    auto& encoder = cu::get_command_encoder(stream());
    std::vector<KQuantPrefillDispatch> dispatches;
    dispatches.reserve(count);
    bool any_q4ku_p2 = false;
    bool any_legacy_int8 = false;
    for (size_t p = 0; p < count; ++p) {
      const auto disp = resolve_kquant_prefill_dispatch(
          encoder, modes_[p], is_uniform_[p], M, proj_Ns[p], K);
      if (disp.path == KQuantPrefillPath::Int8Q4ku_128x64) {
        any_q4ku_p2 = true;
      } else if (!is_bf16_path(disp.path)) {
        any_legacy_int8 = true;
      }
      dispatches.push_back(disp);
    }

    const int M_pad = ((M + 127) / 128) * 128;
    const uint64_t need_xq64 =
        static_cast<uint64_t>(M_pad) * static_cast<uint64_t>(K);
    CUfunction q4ku_quantize_fn = nullptr;
    CUfunction legacy_quantize_fn = nullptr;
    if (any_q4ku_p2 || any_legacy_int8) {
      if (need_xq64 > KQuantPrefillWorkspace::kMaxInt32Size) {
        throw std::invalid_argument(
            "KQuantPrefillMulti: workspace size exceeds int32");
      }
      if (any_q4ku_p2) {
        q4ku_quantize_fn = kquant_q4ku_prefill_hot_kernel(
            encoder.device(), "mlx_node_kquant_quantize_prefill_q4ku");
      }
      if (any_legacy_int8) {
        legacy_quantize_fn = kquant_prefill_hot_kernel(
            encoder.device(), "mlx_node_kquant_quantize_prefill");
      }
    }

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    std::optional<array> xq_ref, x_meta_ref, x_scales_ref, x_qsums_ref;
    if (any_q4ku_p2 || any_legacy_int8) {
      const int units = K / 256;
      const int64_t total_groups = static_cast<int64_t>(M_pad) * units;
      const size_t need_xq = static_cast<size_t>(need_xq64);
      const size_t need_scales =
          static_cast<size_t>(units) * static_cast<size_t>(M_pad);
      const size_t need_qsums = need_scales * 8;
      const size_t need_meta_f32 = need_scales * 2;
      auto& ws = get_kquant_prefill_workspace(
          encoder.device().cuda_device(), stream().index);
      uint64_t my_gen = 0;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (any_q4ku_p2) {
          ws.ensure_q4ku_locked(need_xq, need_meta_f32, encoder);
        }
        if (any_legacy_int8) {
          ws.ensure_locked(need_xq, need_scales, need_qsums, encoder);
        }
        my_gen = ++ws.use_gen;
        xq_ref = *ws.xq;
        if (any_q4ku_p2) x_meta_ref = *ws.x_meta;
        if (any_legacy_int8) {
          x_scales_ref = *ws.x_scales;
          x_qsums_ref = *ws.x_qsums;
        }
      }
      const array& xq = *xq_ref;
      encoder.add_temporary(xq);
      if (any_q4ku_p2) encoder.add_temporary(*x_meta_ref);
      if (any_legacy_int8) {
        encoder.add_temporary(*x_scales_ref);
        encoder.add_temporary(*x_qsums_ref);
      }
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen) {
          ws.reset_locked();
        }
      });

      const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
      if (any_q4ku_p2) {
        encoder.set_input_array(x);
        encoder.set_output_array(xq);
        encoder.set_output_array(*x_meta_ref);
        cu::KernelArgs qargs;
        qargs.append(x);
        qargs.append(xq);
        qargs.append(*x_meta_ref);
        qargs.append<int32_t>(M);
        qargs.append<int32_t>(M_pad);
        qargs.append<int32_t>(K);
        encoder.add_kernel_node_raw(
            q4ku_quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());
      }
      if (any_legacy_int8) {
        encoder.set_input_array(x);
        encoder.set_output_array(xq);
        encoder.set_output_array(*x_scales_ref);
        encoder.set_output_array(*x_qsums_ref);
        cu::KernelArgs qargs;
        qargs.append(x);
        qargs.append(xq);
        qargs.append(*x_scales_ref);
        qargs.append(*x_qsums_ref);
        qargs.append<int32_t>(M);
        qargs.append<int32_t>(M_pad);
        qargs.append<int32_t>(K);
        encoder.add_kernel_node_raw(
            legacy_quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());
      }
    }

    for (size_t p = 0; p < count; ++p) {
      const bool is_u = is_uniform_[p];
      array w = cu::ensure_row_contiguous_aligned<16>(
          inputs[1 + p * 3], stream(), encoder);
      array biases = is_u
          ? cu::ensure_row_contiguous_aligned<8>(
                inputs[3 + p * 3], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<4>(
                inputs[3 + p * 3], stream(), encoder);
      array scales = is_u
          ? biases
          : cu::ensure_row_contiguous_aligned<16>(
                inputs[2 + p * 3], stream(), encoder);
      const int N = w.shape(0);
      auto& out = outputs[p];
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      const auto& disp = dispatches[p];
      if (is_bf16_path(disp.path)) {
        launch_kquant_bf16_prefill(
            encoder, disp, x, w, scales, biases, out, M, N, K, is_u);
      } else if (disp.path == KQuantPrefillPath::Int8Q4ku_128x64) {
        const array& xq = *xq_ref;
        const array& x_meta = *x_meta_ref;
        encoder.set_input_array(w);
        encoder.set_input_array(biases);
        encoder.set_input_array(xq);
        encoder.set_input_array(x_meta);
        encoder.set_output_array(out);
        encoder.set_output_array(xq);
        encoder.set_output_array(x_meta);
        cu::KernelArgs args;
        args.append(w);
        args.append(biases);
        args.append(xq);
        args.append(x_meta);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(M_pad);
        args.append<int32_t>(N);
        args.append<int32_t>(K);
        const uint32_t num_tiles = static_cast<uint32_t>(
            static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(N / 64));
        encoder.add_kernel_node_raw(
            disp.fn, dim3(num_tiles), dim3(256), {},
            static_cast<uint32_t>(disp.smem_bytes), args.args());
      } else {
        const array& xq = *xq_ref;
        const array& x_scales = *x_scales_ref;
        const array& x_qsums = *x_qsums_ref;
        encoder.set_input_array(w);
        if (!is_u) {
          encoder.set_input_array(scales);
        }
        encoder.set_input_array(biases);
        encoder.set_input_array(xq);
        encoder.set_input_array(x_scales);
        encoder.set_input_array(x_qsums);
        encoder.set_output_array(out);
        // Mark persistent workspace buffers as outputs of each GEMM so CUDA Graph
        // dependency tracking enforces strict happens-before before reuse.
        encoder.set_output_array(xq);
        encoder.set_output_array(x_scales);
        encoder.set_output_array(x_qsums);
        cu::KernelArgs args;
        args.append(w);
        args.append(scales);
        args.append(biases);
        args.append(xq);
        args.append(x_scales);
        args.append(x_qsums);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(M_pad);
        args.append<int32_t>(N);
        args.append<int32_t>(K);
        if (disp.path == KQuantPrefillPath::Int8_256) {
          const uint32_t num_tiles = static_cast<uint32_t>(
              static_cast<int64_t>((M_pad + 255) / 256) *
              static_cast<int64_t>(((N / 64) + 1) / 2));
          encoder.add_kernel_node_raw(
              disp.fn, dim3(num_tiles), dim3(256), {},
              static_cast<uint32_t>(disp.smem_bytes), args.args());
        } else {
          const uint32_t num_tiles = static_cast<uint32_t>(
              static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(N / 64));
          encoder.add_kernel_node_raw(
              disp.fn, dim3(num_tiles), dim3(256), {}, 0, args.args());
        }
      }
    }
  }

  DEFINE_NAME(KQuantPrefillMulti)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantPrefillMulti*>(&other);
    return rhs && rhs->modes_ == modes_ && rhs->is_uniform_ == is_uniform_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 1 + modes_.size() * 3 || inputs[0].ndim() < 2) {
      throw std::invalid_argument("KQuantPrefillMulti: invalid inputs");
    }
    std::vector<Shape> shapes;
    shapes.reserve(modes_.size());
    for (size_t p = 0; p < modes_.size(); ++p) {
      if (inputs[1 + p * 3].ndim() != 2) {
        throw std::invalid_argument("KQuantPrefillMulti: invalid weight rank");
      }
      auto shape = inputs[0].shape();
      shape.back() = inputs[1 + p * 3].shape(0);
      shapes.push_back(std::move(shape));
    }
    return shapes;
  }

private:
  std::vector<int> modes_;
  std::vector<bool> is_uniform_;
};

// Fused Stacked `gate_up` SwiGLU (`silu(gate) * up`) for Q4_K / Q4_KU Tiled64:
//   - M in 1..4:    direct BF16 GEMV SwiGLU (`dim3(I/32)`)
//   - M in 5..32:   INT8-MMA Few SwiGLU (`dim3(I/16)`)
//   - M in 33..255: direct BF16 128x64(I) TC SwiGLU (`dim3((M+127)/128 * I/64)`)
//   - M >= 256:     INT8 256x64(I) TC SwiGLU (`dim3((M_pad+255)/256 * I/64)`)
class KQuantMatmulSwiGLUStackedCuda final : public UnaryPrimitive {
 public:
  KQuantMatmulSwiGLUStackedCuda(Stream stream, bool is_uniform)
      : UnaryPrimitive(stream), is_uniform_(is_uniform) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantMatmulSwiGLUStackedCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2) {
      throw std::invalid_argument(
          "KQuantMatmulSwiGLUStackedCuda: unsupported replay shape");
    }
    const int K = inputs[0].shape(-1);
    const int64_t M64 =
        (K > 0) ? (static_cast<int64_t>(inputs[0].size()) / K) : 0;
    bool is_u = false;
    if (M64 < 1 || M64 > (std::numeric_limits<int32_t>::max() - 127) ||
        K < 256 || (K % 256) != 0 ||
        !validate_kquant_few_proj(
            0, /*tiled=*/true, K, inputs[1], inputs[2], inputs[3], is_u) ||
        is_u != is_uniform_) {
      throw std::invalid_argument(
          "KQuantMatmulSwiGLUStackedCuda: unsupported replay shape");
    }
    const int N = inputs[1].shape(0);
    if (N < 128 || (N % 128) != 0) {
      throw std::invalid_argument(
          "KQuantMatmulSwiGLUStackedCuda: N must be a positive multiple of 128");
    }
    const int I = N / 2;
    const int M = static_cast<int>(M64);
    if (out.dtype() != bfloat16 ||
        out.size() != static_cast<size_t>(M) * static_cast<size_t>(I)) {
      throw std::invalid_argument(
          "KQuantMatmulSwiGLUStackedCuda: output shape/dtype mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array biases = is_uniform_
        ? cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array scales = is_uniform_
        ? biases
        : cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (M <= 4) {
      static constexpr const char* kGemvSwiGLUEntries[4][2][2] = {
          {{"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<1,4,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<1,4,true>"},
           {"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<1,8,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<1,8,true>"}},
          {{"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<2,4,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<2,4,true>"},
           {"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<2,8,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<2,8,true>"}},
          {{"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<3,4,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<3,4,true>"},
           {"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<3,8,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<3,8,true>"}},
          {{"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<4,4,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<4,4,true>"},
           {"mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<4,8,false>",
            "mlx_node_kquant_q4k_t64_gemv_swiglu_bf16<4,8,true>"}},
      };
      const int widx = (I < 2048) ? 1 : 0;
      const int k_warps = widx ? 8 : 4;
      auto kernel = kquant_few_hot_kernel(
          encoder.device(),
          kGemvSwiGLUEntries[M - 1][widx][is_uniform_ ? 1 : 0]);
      encoder.set_input_array(w);
      if (!is_uniform_) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(x);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(x);
      args.append(out);
      args.append<int32_t>(I);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>(I / 32)),
          dim3(32, static_cast<uint32_t>(k_warps)), {}, 0, args.args());
      return;
    }

    if (M <= 32) {
      const int num_halves = (M + 7) / 8;
      const int units = K / 256;

      // Cand D-2a: Segment-major W4A8 INT8-TC SwiGLU for uniform Q4_K at M = 9..32
      // (2 CTAs/SM with carveout=50, 0 B spills, fixes 1 CTA/SM collapse at M=32).
      if (M >= 9 && is_uniform_ &&
          encoder.device().compute_capability_major() >= 8 &&
          (K % 256) == 0 && (I % 16) == 0) {
        static constexpr const char* kD2aSwiGLUEntries[3] = {
            "mlx_node_kquant_q4ku_int8_b16_swiglu<2>",
            "mlx_node_kquant_q4ku_int8_b16_swiglu<3>",
            "mlx_node_kquant_q4ku_int8_b16_swiglu<4>",
        };
        const int M_pad = num_halves * 8;
        const size_t need_act =
            static_cast<size_t>(units) * static_cast<size_t>(M_pad) * 264u;
        array act = acquire_kquant_few_act(encoder, stream(), need_act);
        launch_kquant_few_q4ku_segmajor_quantize(encoder, x, act, M, M_pad, K);
        CUfunction matmul = kquant_q4ku_few_hot_kernel(
            encoder.device(), kD2aSwiGLUEntries[num_halves - 2]);
        kquant_configure_kernel(matmul, 0, 50);
        encoder.set_input_array(w);
        encoder.set_input_array(biases);
        encoder.set_input_array(act);
        encoder.set_output_array(out);
        encoder.set_output_array(act);
        cu::KernelArgs args;
        args.append(w);
        args.append(biases);
        args.append(act);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(I);
        args.append<int32_t>(K);
        encoder.add_kernel_node_raw(
            matmul, dim3(static_cast<uint32_t>(I / 16)), dim3(32, 8), {}, 0,
            args.args());
        return;
      }

      static constexpr const char* kFewSwiGLUEntries[2][4][2] = {
          {{"mlx_node_kquant_matmul_few_swiglu<4,1,false>",
            "mlx_node_kquant_matmul_few_swiglu<4,1,true>"},
           {"mlx_node_kquant_matmul_few_swiglu<4,2,false>",
            "mlx_node_kquant_matmul_few_swiglu<4,2,true>"},
           {"mlx_node_kquant_matmul_few_swiglu<4,3,false>",
            "mlx_node_kquant_matmul_few_swiglu<4,3,true>"},
           {"mlx_node_kquant_matmul_few_swiglu<4,4,false>",
            "mlx_node_kquant_matmul_few_swiglu<4,4,true>"}},
          {{"mlx_node_kquant_matmul_few_swiglu<8,1,false>",
            "mlx_node_kquant_matmul_few_swiglu<8,1,true>"},
           {"mlx_node_kquant_matmul_few_swiglu<8,2,false>",
            "mlx_node_kquant_matmul_few_swiglu<8,2,true>"},
           {"mlx_node_kquant_matmul_few_swiglu<8,3,false>",
            "mlx_node_kquant_matmul_few_swiglu<8,3,true>"},
           {"mlx_node_kquant_matmul_few_swiglu<8,4,false>",
            "mlx_node_kquant_matmul_few_swiglu<8,4,true>"}},
      };
      const size_t need_act =
          static_cast<size_t>(num_halves) * static_cast<size_t>(units) * 2560u;
      array act = acquire_kquant_few_act(encoder, stream(), need_act);
      launch_kquant_few_quantize(encoder, x, act, M, K, num_halves);

      const int widx =
          (units < 8 || ((units % 8 != 0) && (units % 4 == 0) && I >= 2048))
              ? 0
              : 1;
      const int num_warps = widx ? 8 : 4;
      auto matmul = kquant_few_hot_kernel(
          encoder.device(),
          kFewSwiGLUEntries[widx][num_halves - 1][is_uniform_ ? 1 : 0]);
      encoder.set_input_array(w);
      if (!is_uniform_) {
        encoder.set_input_array(scales);
      }
      encoder.set_input_array(biases);
      encoder.set_input_array(act);
      encoder.set_output_array(out);
      encoder.set_output_array(act);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(act);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(I);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          matmul, dim3(static_cast<uint32_t>(I / 16)),
          dim3(32, static_cast<uint32_t>(num_warps)), {}, 0, args.args());
      return;
    }

    const int cuda_dev = encoder.device().cuda_device();
    const int max_optin = kquant_max_optin_smem(cuda_dev);
    // Cand P-2: 128x32(I)x64 INT8-TC SwiGLU for uniform Q4_K (`q4ku@t64`) at M >= 128
    // (2 CTAs/SM, 41,984 B dyn SMEM, K=256 INT32 accum, 0 B spills).
    if (M >= 128 && is_uniform_ &&
        encoder.device().compute_capability_major() >= 8 &&
        (K % 256) == 0 && (I % 32) == 0) {
      const int M_pad = ((M + 127) / 128) * 128;
      const uint64_t need_xq64 =
          static_cast<uint64_t>(M_pad) * static_cast<uint64_t>(K);
      if (need_xq64 <= KQuantPrefillWorkspace::kMaxInt32Size &&
          max_optin >= kQ4kuPrefill128x64Smem) {
        CUfunction fn = kquant_q4ku_prefill_hot_kernel(
            encoder.device(),
            "mlx_node_kquant_prefill_t64_q4ku_int8_128x32_swiglu");
        if (kquant_configure_kernel(fn, kQ4kuPrefill128x64Smem, 100)) {
          CUfunction quantize_fn = kquant_q4ku_prefill_hot_kernel(
              encoder.device(), "mlx_node_kquant_quantize_prefill_q4ku");
          const int units = K / 256;
          const int64_t total_groups = static_cast<int64_t>(M_pad) * units;
          const size_t need_xq = static_cast<size_t>(need_xq64);
          const size_t need_meta_f32 =
              static_cast<size_t>(units) * static_cast<size_t>(M_pad) * 2u;
          auto& ws = get_kquant_prefill_workspace(cuda_dev, stream().index);
          uint64_t my_gen = 0;
          std::optional<array> xq_ref, x_meta_ref;
          {
            std::lock_guard<std::mutex> lk(ws.mu);
            ws.ensure_q4ku_locked(need_xq, need_meta_f32, encoder);
            my_gen = ++ws.use_gen;
            xq_ref = *ws.xq;
            x_meta_ref = *ws.x_meta;
          }
          const array& xq = *xq_ref;
          const array& x_meta = *x_meta_ref;
          encoder.add_temporary(xq);
          encoder.add_temporary(x_meta);
          encoder.add_completed_handler([&ws, my_gen]() {
            std::lock_guard<std::mutex> lk(ws.mu);
            if (ws.use_gen == my_gen) {
              ws.reset_locked();
            }
          });

          encoder.set_input_array(x);
          encoder.set_output_array(xq);
          encoder.set_output_array(x_meta);
          cu::KernelArgs qargs;
          qargs.append(x);
          qargs.append(xq);
          qargs.append(x_meta);
          qargs.append<int32_t>(M);
          qargs.append<int32_t>(M_pad);
          qargs.append<int32_t>(K);
          const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
          encoder.add_kernel_node_raw(
              quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());

          encoder.set_input_array(w);
          encoder.set_input_array(biases);
          encoder.set_input_array(xq);
          encoder.set_input_array(x_meta);
          encoder.set_output_array(out);
          encoder.set_output_array(xq);
          encoder.set_output_array(x_meta);
          cu::KernelArgs args;
          args.append(w);
          args.append(biases);
          args.append(xq);
          args.append(x_meta);
          args.append(out);
          args.append<int32_t>(M);
          args.append<int32_t>(M_pad);
          args.append<int32_t>(I);
          args.append<int32_t>(K);
          const uint32_t num_tiles = static_cast<uint32_t>(
              static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(I / 32));
          encoder.add_kernel_node_raw(
              fn, dim3(num_tiles), dim3(256), {},
              static_cast<uint32_t>(kQ4kuPrefill128x64Smem), args.args());
          return;
        }
      }
    }

    if (M >= 256) {
      const int M_pad = ((M + 127) / 128) * 128;
      const uint64_t need_xq64 =
          static_cast<uint64_t>(M_pad) * static_cast<uint64_t>(K);
      const int smem = kquant_int8_256_smem_bytes(0, is_uniform_);
      if (need_xq64 <= KQuantPrefillWorkspace::kMaxInt32Size &&
          max_optin >= smem) {
        const char* entry = is_uniform_
            ? "mlx_node_kquant_prefill_t64_int8_256_swiglu<true>"
            : "mlx_node_kquant_prefill_t64_int8_256_swiglu<false>";
        CUfunction fn = kquant_prefill_hot_kernel(encoder.device(), entry);
        if (kquant_configure_kernel(fn, smem, 100)) {
          CUfunction quantize_fn = kquant_prefill_hot_kernel(
              encoder.device(), "mlx_node_kquant_quantize_prefill");
          const int units = K / 256;
          const int64_t total_groups = static_cast<int64_t>(M_pad) * units;
          const size_t need_xq = static_cast<size_t>(need_xq64);
          const size_t need_scales =
              static_cast<size_t>(units) * static_cast<size_t>(M_pad);
          const size_t need_qsums = need_scales * 8;
          auto& ws = get_kquant_prefill_workspace(cuda_dev, stream().index);
          uint64_t my_gen = 0;
          std::optional<array> xq_ref, x_scales_ref, x_qsums_ref;
          {
            std::lock_guard<std::mutex> lk(ws.mu);
            ws.ensure_locked(need_xq, need_scales, need_qsums, encoder);
            my_gen = ++ws.use_gen;
            xq_ref = *ws.xq;
            x_scales_ref = *ws.x_scales;
            x_qsums_ref = *ws.x_qsums;
          }
          const array& xq = *xq_ref;
          const array& x_scales = *x_scales_ref;
          const array& x_qsums = *x_qsums_ref;
          encoder.add_temporary(xq);
          encoder.add_temporary(x_scales);
          encoder.add_temporary(x_qsums);
          encoder.add_completed_handler([&ws, my_gen]() {
            std::lock_guard<std::mutex> lk(ws.mu);
            if (ws.use_gen == my_gen) {
              ws.reset_locked();
            }
          });

          encoder.set_input_array(x);
          encoder.set_output_array(xq);
          encoder.set_output_array(x_scales);
          encoder.set_output_array(x_qsums);
          cu::KernelArgs qargs;
          qargs.append(x);
          qargs.append(xq);
          qargs.append(x_scales);
          qargs.append(x_qsums);
          qargs.append<int32_t>(M);
          qargs.append<int32_t>(M_pad);
          qargs.append<int32_t>(K);
          const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
          encoder.add_kernel_node_raw(
              quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());

          encoder.set_input_array(w);
          if (!is_uniform_) {
            encoder.set_input_array(scales);
          }
          encoder.set_input_array(biases);
          encoder.set_input_array(xq);
          encoder.set_input_array(x_scales);
          encoder.set_input_array(x_qsums);
          encoder.set_output_array(out);
          encoder.set_output_array(xq);
          encoder.set_output_array(x_scales);
          encoder.set_output_array(x_qsums);
          cu::KernelArgs args;
          args.append(w);
          args.append(scales);
          args.append(biases);
          args.append(xq);
          args.append(x_scales);
          args.append(x_qsums);
          args.append(out);
          args.append<int32_t>(M);
          args.append<int32_t>(M_pad);
          args.append<int32_t>(I);
          args.append<int32_t>(K);
          const uint32_t num_tiles = static_cast<uint32_t>(
              static_cast<int64_t>((M_pad + 255) / 256) *
              static_cast<int64_t>(I / 64));
          encoder.add_kernel_node_raw(
              fn, dim3(num_tiles), dim3(256), {},
              static_cast<uint32_t>(smem), args.args());
          return;
        }
      }
    }

    const int smem = kquant_bf16_smem_bytes(0);
    const char* entry = is_uniform_
        ? "mlx_node_kquant_prefill_t64_bf16_swiglu<true>"
        : "mlx_node_kquant_prefill_t64_bf16_swiglu<false>";
    CUfunction fn = kquant_prefill_hot_kernel(encoder.device(), entry);
    if (!kquant_configure_kernel(fn, smem, 100)) {
      throw std::runtime_error(
          "KQuantMatmulSwiGLUStackedCuda: failed to configure dynamic SMEM");
    }
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    if (!is_uniform_) {
      encoder.set_input_array(scales);
    }
    encoder.set_input_array(biases);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(x);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(I);
    args.append<int32_t>(K);
    const uint32_t num_tiles = static_cast<uint32_t>(
        static_cast<int64_t>((M + 127) / 128) *
        static_cast<int64_t>(I / 64));
    encoder.add_kernel_node_raw(
        fn, dim3(num_tiles), dim3(256), {},
        static_cast<uint32_t>(smem), args.args());
  }

  DEFINE_NAME(KQuantMatmulSwiGLUStackedCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const KQuantMatmulSwiGLUStackedCuda*>(&other);
    return rhs && rhs->is_uniform_ == is_uniform_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2 || inputs[1].ndim() != 2) {
      throw std::invalid_argument(
          "KQuantMatmulSwiGLUStackedCuda: invalid inputs");
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0) / 2;
    return {std::move(shape)};
  }

 private:
  bool is_uniform_;
};

} // namespace

void KQuantMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  matmul_cuda(inputs, out, stream(), mode_, layout_, transpose_);
}

void KQuantGatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  matmul_cuda(inputs, out, stream(), mode_, Layout::RowMajor, transpose_);
}

void KQuantDequantize::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& encoder = cu::get_command_encoder(stream());
  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  if (out.size() == 0) {
    return;
  }
  const bool uniform = (mode_ == Mode::Q4K && inputs[2].dtype() == float32);
  const auto q = quant_info(
      mode_, uniform ? Layout::Tiled64 : Layout::RowMajor, uniform);
  const auto w = packed_rows(inputs[0], stream(), encoder);
  const auto biases = packed_rows(inputs[2], stream(), encoder);
  const auto scales = uniform ? biases : packed_rows(inputs[1], stream(), encoder);
  const auto w_rows = uniform ? ShapeInfo{} : shape_info(w, 1);
  const auto s_rows = uniform ? ShapeInfo{} : shape_info(scales, 1);
  const auto b_rows = uniform ? ShapeInfo{} : shape_info(biases, 1);
  cu::KernelArgs args;
  encoder.set_input_array(w);
  args.append(w);
  if (!uniform) {
    encoder.set_input_array(scales);
  }
  args.append(scales);
  encoder.set_input_array(biases);
  args.append(biases);
  encoder.set_output_array(out);
  args.append(out);
  args.append<int64_t>(out.size());
  args.append<int32_t>(out.shape(-1));
  args.append_ptr(&w_rows);
  args.append_ptr(&s_rows);
  args.append_ptr(&b_rows);
  args.append_ptr(&q);
  launch(encoder, "mlx_node_kquant_dequantize", out, 128, args);
}

std::optional<array> quantized_matmul_q4k_f32_cuda(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    StreamOrDevice s) {
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (st.device != Device::gpu ||
      cu::device(st.device).compute_capability_major() < 8) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 1 || x.size() == 0 ||
      w.dtype() != uint32 || w.ndim() != 2) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K < 256 || (K % 256) != 0 || N <= 0 || (N % kTileRows) != 0 ||
      x.size() % static_cast<size_t>(K) != 0 || w.shape(1) != K / 8) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > 32) {
    return std::nullopt;
  }
  bool is_uniform = false;
  if (!validate_kquant_few_proj(
          0, /*tiled=*/true, K, w, scales, biases, is_uniform)) {
    return std::nullopt;
  }
  Shape out_shape = x.shape();
  out_shape.back() = N;
  return array(
      std::move(out_shape),
      float32,
      std::make_shared<KQuantMatmulQ4KF32Cuda>(st, is_uniform),
      {x, w, scales, biases});
}

std::optional<array> quantized_matmul_q4k_argmax_cuda(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    float softcap,
    StreamOrDevice s) {
  if (detail::in_grad_tracing() || !std::isfinite(softcap) || softcap < 0.0f) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (st.device != Device::gpu ||
      cu::device(st.device).compute_capability_major() < 8) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 1 || x.size() == 0 ||
      w.dtype() != uint32 || w.ndim() != 2) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K < 256 || (K % 256) != 0 || N <= 0 || (N % kTileRows) != 0 ||
      x.size() % static_cast<size_t>(K) != 0 || w.shape(1) != K / 8) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > 32) {
    return std::nullopt;
  }
  const bool is_uniform = is_q4k_uniform(Mode::Q4K, Layout::Tiled64, biases);
  if (is_uniform) {
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == N &&
           scales.shape(1) == K / 16))) {
      return std::nullopt;
    }
    if (biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return std::nullopt;
    }
  } else {
    if (scales.ndim() != 2 || scales.dtype() != uint8 ||
        scales.shape(0) != N || scales.shape(1) != K / 16) {
      return std::nullopt;
    }
    if (biases.ndim() != 2 || biases.dtype() != float16 ||
        biases.shape(0) != N || biases.shape(1) != K / 128) {
      return std::nullopt;
    }
  }
  const float normalized_softcap = (softcap <= 0.0f) ? 0.0f : softcap;
  return array(
      Shape{static_cast<int>(M64)},
      int32,
      std::make_shared<KQuantMatmulQ4KArgmaxCuda>(
          st, normalized_softcap, is_uniform),
      {x, w, scales, biases});
}

} // namespace mlx::core::kquant

extern "C" mlx_array* mlx_kquant_few(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  try {
    using namespace mlx::core;
    if (!x_handle || !w_handle || !scales_handle || !biases_handle || !mode_c ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    const auto parsed = kquant::parse_mode_layout(mode_c);
    if (!parsed) {
      return nullptr;
    }
    const int mode = [&] {
      switch (parsed->mode) {
        case kquant::Mode::Q4K: return 0;
        case kquant::Mode::Q5K: return 1;
        case kquant::Mode::Q6K: return 2;
        case kquant::Mode::IQ4XS: return 3;
        case kquant::Mode::Q3K: return 4;
        case kquant::Mode::IQ4NL: return 5;
        default: return -1;
      }
    }();
    if (mode < 0 || cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const bool tiled = parsed->layout == kquant::Layout::Tiled64;
    std::vector<array> inputs = {
        *reinterpret_cast<array*>(x_handle), *reinterpret_cast<array*>(w_handle),
        *reinterpret_cast<array*>(scales_handle),
        *reinterpret_cast<array*>(biases_handle)};
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& scales = inputs[2];
    const auto& biases = inputs[3];
    if (x.dtype() != bfloat16 || x.ndim() < 2) {
      return nullptr;
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    bool is_uniform = false;
    if (M64 < 1 || M64 > 32 || K < 256 || K % 256 != 0 ||
        !kquant::validate_kquant_few_proj(
            mode, tiled, K, w, scales, biases, is_uniform)) {
      return nullptr;
    }
    auto shape = x.shape();
    shape.back() = w.shape(0);
    auto result = array(
        std::move(shape), bfloat16,
        std::make_shared<kquant::KQuantFew>(
            default_stream(Device::gpu), mode, tiled, is_uniform),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_few error: " << e.what() << std::endl;
  }
  return nullptr;
}

extern "C" mlx_array* mlx_kquant_prefill(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  try {
    using namespace mlx::core;
    if (!x_handle || !w_handle || !scales_handle || !biases_handle || !mode_c ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    const auto parsed = kquant::parse_mode_layout(mode_c);
    if (!parsed || parsed->layout != kquant::Layout::Tiled64) {
      return nullptr;
    }
    const int mode = [&] {
      switch (parsed->mode) {
        case kquant::Mode::Q4K: return 0;
        case kquant::Mode::Q5K: return 1;
        case kquant::Mode::Q6K: return 2;
        case kquant::Mode::IQ4XS: return 3;
        case kquant::Mode::Q3K: return 4;
        case kquant::Mode::IQ4NL: return 5;
        default: return -1;
      }
    }();
    if (mode < 0 || cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    std::vector<array> inputs = {
        *reinterpret_cast<array*>(x_handle), *reinterpret_cast<array*>(w_handle),
        *reinterpret_cast<array*>(scales_handle),
        *reinterpret_cast<array*>(biases_handle)};
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& scales = inputs[2];
    const auto& biases = inputs[3];
    int M = 0;
    int K = 0;
    int N = 0;
    bool is_uniform = false;
    if (!kquant::validate_kquant_prefill_x(x, M, K) ||
        !kquant::validate_kquant_prefill_proj(
            mode, K, w, scales, biases, N, is_uniform)) {
      return nullptr;
    }
    auto shape = x.shape();
    shape.back() = w.shape(0);
    auto result = array(
        std::move(shape), bfloat16,
        std::make_shared<kquant::KQuantPrefill>(
            default_stream(Device::gpu), mode, is_uniform),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_prefill error: " << e.what() << std::endl;
  }
  return nullptr;
}

extern "C" bool mlx_kquant_few_multi(
    mlx_array* x_handle,
    uint32_t count,
    mlx_array* const* weights,
    mlx_array* const* scales_arr,
    mlx_array* const* biases_arr,
    const char* const* modes_c,
    mlx_array** out_handles) {
  if (out_handles) {
    for (uint32_t i = 0; i < count; ++i) out_handles[i] = nullptr;
  }
  try {
    using namespace mlx::core;
    if (!x_handle || count < 2 || count > 4 || !weights || !scales_arr ||
        !biases_arr || !modes_c || !out_handles ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_handle);
    if (x.dtype() != bfloat16 || x.ndim() < 2) {
      return false;
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    if (M64 < 1 || M64 > 32 || K < 256 || K % 256 != 0) {
      return false;
    }
    std::vector<array> inputs;
    inputs.reserve(1 + count * 3);
    inputs.push_back(x);
    std::vector<int> modes;
    std::vector<bool> tiled_flags;
    std::vector<bool> uniform_flags;
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    modes.reserve(count);
    tiled_flags.reserve(count);
    uniform_flags.reserve(count);
    shapes.reserve(count);
    dtypes.reserve(count);
    for (uint32_t p = 0; p < count; ++p) {
      if (!weights[p] || !scales_arr[p] || !biases_arr[p] || !modes_c[p]) {
        return false;
      }
      const auto parsed = kquant::parse_mode_layout(modes_c[p]);
      if (!parsed) return false;
      const int mode = [&] {
        switch (parsed->mode) {
          case kquant::Mode::Q4K: return 0;
          case kquant::Mode::Q5K: return 1;
          case kquant::Mode::Q6K: return 2;
          case kquant::Mode::IQ4XS: return 3;
          case kquant::Mode::Q3K: return 4;
          case kquant::Mode::IQ4NL: return 5;
          default: return -1;
        }
      }();
      if (mode < 0) return false;
      const bool tiled = parsed->layout == kquant::Layout::Tiled64;
      const auto& w = *reinterpret_cast<array*>(weights[p]);
      const auto& sc = *reinterpret_cast<array*>(scales_arr[p]);
      const auto& bi = *reinterpret_cast<array*>(biases_arr[p]);
      bool is_uniform = false;
      if (!kquant::validate_kquant_few_proj(
              mode, tiled, K, w, sc, bi, is_uniform)) {
        return false;
      }
      inputs.push_back(w);
      inputs.push_back(sc);
      inputs.push_back(bi);
      modes.push_back(mode);
      tiled_flags.push_back(tiled);
      uniform_flags.push_back(is_uniform);
      auto shape = x.shape();
      shape.back() = w.shape(0);
      shapes.push_back(std::move(shape));
      dtypes.push_back(bfloat16);
    }
    auto outs = array::make_arrays(
        std::move(shapes), std::move(dtypes),
        std::make_shared<kquant::KQuantFewMulti>(
            default_stream(Device::gpu), std::move(modes),
            std::move(tiled_flags), std::move(uniform_flags)),
        std::move(inputs));
    for (uint32_t p = 0; p < count; ++p) {
      out_handles[p] = reinterpret_cast<mlx_array*>(new array(std::move(outs[p])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_few_multi error: " << e.what() << std::endl;
  }
  return false;
}

extern "C" bool mlx_kquant_prefill_multi(
    mlx_array* x_handle,
    uint32_t count,
    mlx_array* const* weights,
    mlx_array* const* scales_arr,
    mlx_array* const* biases_arr,
    const char* const* modes_c,
    mlx_array** out_handles) {
  if (out_handles) {
    for (uint32_t i = 0; i < count; ++i) out_handles[i] = nullptr;
  }
  try {
    using namespace mlx::core;
    if (!x_handle || count < 2 || count > 4 || !weights || !scales_arr ||
        !biases_arr || !modes_c || !out_handles ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_handle);
    int M = 0;
    int K = 0;
    if (!kquant::validate_kquant_prefill_x(x, M, K)) {
      return false;
    }
    std::vector<array> inputs;
    inputs.reserve(1 + count * 3);
    inputs.push_back(x);
    std::vector<int> modes;
    std::vector<bool> uniform_flags;
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    modes.reserve(count);
    uniform_flags.reserve(count);
    shapes.reserve(count);
    dtypes.reserve(count);
    for (uint32_t p = 0; p < count; ++p) {
      if (!weights[p] || !scales_arr[p] || !biases_arr[p] || !modes_c[p]) {
        return false;
      }
      const auto parsed = kquant::parse_mode_layout(modes_c[p]);
      if (!parsed || parsed->layout != kquant::Layout::Tiled64) return false;
      const int mode = [&] {
        switch (parsed->mode) {
          case kquant::Mode::Q4K: return 0;
          case kquant::Mode::Q5K: return 1;
          case kquant::Mode::Q6K: return 2;
          case kquant::Mode::IQ4XS: return 3;
          case kquant::Mode::Q3K: return 4;
          case kquant::Mode::IQ4NL: return 5;
          default: return -1;
        }
      }();
      if (mode < 0) return false;
      const auto& w = *reinterpret_cast<array*>(weights[p]);
      const auto& sc = *reinterpret_cast<array*>(scales_arr[p]);
      const auto& bi = *reinterpret_cast<array*>(biases_arr[p]);
      int N = 0;
      bool is_uniform = false;
      if (!kquant::validate_kquant_prefill_proj(
              mode, K, w, sc, bi, N, is_uniform)) {
        return false;
      }
      inputs.push_back(w);
      inputs.push_back(sc);
      inputs.push_back(bi);
      modes.push_back(mode);
      uniform_flags.push_back(is_uniform);
      auto shape = x.shape();
      shape.back() = w.shape(0);
      shapes.push_back(std::move(shape));
      dtypes.push_back(bfloat16);
    }
    auto outs = array::make_arrays(
        std::move(shapes), std::move(dtypes),
        std::make_shared<kquant::KQuantPrefillMulti>(
            default_stream(Device::gpu), std::move(modes),
            std::move(uniform_flags)),
        std::move(inputs));
    for (uint32_t p = 0; p < count; ++p) {
      out_handles[p] = reinterpret_cast<mlx_array*>(new array(std::move(outs[p])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_prefill_multi error: " << e.what() << std::endl;
  }
  return false;
}

extern "C" bool mlx_kquant_q6k_lm_head_argmax_cuda(
    mlx_array* x_h,
    mlx_array* w_h,
    mlx_array* s_h,
    mlx_array* d_h,
    mlx_array** out_ids,
    mlx_array** out_vals) {
  if (out_ids) *out_ids = nullptr;
  if (out_vals) *out_vals = nullptr;
  if (!x_h || !w_h || !s_h || !d_h || !out_ids || !out_vals) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& w = *reinterpret_cast<array*>(w_h);
    const auto& sc = *reinterpret_cast<array*>(s_h);
    const auto& bi = *reinterpret_cast<array*>(d_h);
    if (x.dtype() != bfloat16 || x.ndim() < 2 || w.ndim() != 2 ||
        w.dtype() != uint32 || sc.ndim() != 2 || sc.dtype() != int8 ||
        bi.ndim() != 2 || bi.dtype() != float16) {
      return false;
    }
    const int K = x.shape(-1);
    const int V = w.shape(0);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    if (M64 < 1 || M64 > 16 || V <= 0 || K < 256 || (K % 256) != 0 ||
        w.shape(1) != (K * 6) / 32 ||
        sc.shape(0) != V || sc.shape(1) != K / 16 ||
        bi.shape(0) != V || bi.shape(1) != K / 256) {
      return false;
    }
    const int M = static_cast<int>(M64);
    auto stream = default_stream(Device::gpu);
    auto outs = array::make_arrays(
        {Shape{M}, Shape{M}}, {int32, float32},
        std::make_shared<kquant::KQuantQ6kLmHeadArgmax>(stream),
        {x, w, sc, bi});
    *out_ids = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_vals = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_q6k_lm_head_argmax_cuda error: " << e.what() << std::endl;
    return false;
  }
}

extern "C" bool mlx_kquant_matmul_swiglu_stacked_cuda(
    mlx_array* x_ptr,
    mlx_array* w_ptr,
    mlx_array* scales_ptr,
    mlx_array* biases_ptr,
    const char* mode_cstr,
    mlx_array** out_ptr) {
  if (out_ptr) *out_ptr = nullptr;
  if (!x_ptr || !w_ptr || !scales_ptr || !biases_ptr || !mode_cstr || !out_ptr) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (detail::in_grad_tracing() || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto parsed = kquant::parse_mode_layout(mode_cstr);
    if (!parsed || parsed->mode != kquant::Mode::Q4K ||
        parsed->layout != kquant::Layout::Tiled64) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_ptr);
    const auto& w = *reinterpret_cast<array*>(w_ptr);
    const auto& scales = *reinterpret_cast<array*>(scales_ptr);
    const auto& biases = *reinterpret_cast<array*>(biases_ptr);
    if (x.dtype() != bfloat16 || x.ndim() < 2) {
      return false;
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    bool is_uniform = false;
    if (M64 < 1 || M64 > (std::numeric_limits<int32_t>::max() - 127) ||
        K < 256 || (K % 256) != 0 ||
        !kquant::validate_kquant_few_proj(
            0, /*tiled=*/true, K, w, scales, biases, is_uniform)) {
      return false;
    }
    const int N = w.shape(0);
    if (N < 128 || (N % 128) != 0) {
      return false;
    }
    if (M64 >= 33) {
      const int cuda_dev = cu::device(Device::gpu).cuda_device();
      if (kquant::kquant_max_optin_smem(cuda_dev) <
          kquant::kquant_bf16_smem_bytes(0)) {
        return false;
      }
    }
    auto shape = x.shape();
    shape.back() = N / 2;
    auto result = array(
        std::move(shape),
        bfloat16,
        std::make_shared<kquant::KQuantMatmulSwiGLUStackedCuda>(
            default_stream(Device::gpu), is_uniform),
        {x, w, scales, biases});
    *out_ptr = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_matmul_swiglu_stacked_cuda error: " << e.what()
              << std::endl;
    return false;
  }
}

namespace {

void precompile_dflash2_aux_modules(mlx::core::cu::Device& d) {
  using namespace mlx::core;
  static const char dflash2_conv_src[] =
#include "cuda/dflash2_conv.cu.inc"
      ;
  static const char dflash2_topk16_src[] =
#include "cuda/dflash2_topk16.cu.inc"
      ;
  static const char dflash2_selector_edges_src[] =
#include "cuda/dflash2_selector_edges.cu.inc"
      ;
  static const char dflash2_greedy_path_src[] =
#include "cuda/dflash2_greedy_path.cu.inc"
      ;
  static const char kv_window_tail_src[] =
#include "cuda/kv_window_tail.cu.inc"
      ;
  static const char kv_store_rows_src[] =
#include "cuda/kv_store_rows.cu.inc"
      ;
  static const char draft_context_src[] =
#include "cuda/draft_context.cu.inc"
      ;
  (void)cu::jit_kernel(d, dflash2_conv_src, "mlx_dflash2_conv_cuda_kernel<nv_bfloat16>");
  (void)cu::jit_kernel(d, dflash2_topk16_src, "mlx_dflash2_topk16_slice<0>");
  (void)cu::jit_kernel(d, dflash2_topk16_src, "mlx_dflash2_topk16_slice<1>");
  (void)cu::jit_kernel(d, dflash2_topk16_src, "mlx_dflash2_topk16_merge");
  (void)cu::jit_kernel(d, dflash2_topk16_src, "mlx_dflash2_topk16_cuda_kernel");
  (void)cu::jit_kernel(d, dflash2_selector_edges_src, "mlx_dflash2_selector_edges_cuda_kernel");
  (void)cu::jit_kernel(d, dflash2_greedy_path_src, "mlx_dflash2_greedy_path_cuda_kernel");
  (void)cu::jit_kernel(d, kv_window_tail_src, "mlx_kv_window_tail_cuda_kernel");
  (void)cu::jit_kernel(d, kv_window_tail_src, "mlx_kv_window_tail_batched_cuda_kernel");
  (void)cu::jit_kernel(d, kv_store_rows_src, "mlx_node_kv_store_rows_cuda");
  (void)cu::jit_kernel(d, kv_store_rows_src, "mlx_node_kv_store_rows_vec16_cuda");
  (void)cu::jit_kernel(d, draft_context_src, "mlx_node_draft_context_store");
  (void)cu::jit_kernel(d, draft_context_src, "mlx_node_draft_context_load");
  (void)cu::jit_kernel(d, draft_context_src, "mlx_node_draft_context_copy");
}

void muse_glimmer_cuda_precompile_impl(bool include_kquant, bool include_nvfp4) {
  try {
    if (!mlx::core::cu::is_available() || mlx::core::gpu::device_count() <= 0 ||
        mlx::core::default_device() != mlx::core::Device::gpu) {
      return;
    }
    auto& dev = mlx::core::cu::device(mlx::core::Device::gpu);
    if (dev.compute_capability_major() < 8) {
      return;
    }
    dev.make_current();

    using PrecompileFn = void (*)(mlx::core::cu::Device&);
    std::vector<PrecompileFn> workers;
    workers.reserve(12);
    if (include_kquant) {
      workers.push_back(&mlx::core::kquant::precompile_kquant_few_hot_module);
      workers.push_back(&mlx::core::kquant::precompile_kquant_q4ku_few_hot_module);
      workers.push_back(&mlx::core::kquant::precompile_kquant_prefill_hot_module);
      workers.push_back(&mlx::core::kquant::precompile_kquant_q4ku_prefill_hot_module);
      workers.push_back(&mlx_node::muse_glimmer_cuda::precompile_gguf_repack_module);
    }
    if (include_nvfp4) {
      workers.push_back(&mlx_node::muse_glimmer_cuda::precompile_hy4_nvfp4_few_module);
      workers.push_back(&mlx_node::muse_glimmer_cuda::precompile_hy4_nvfp4_prefill_module);
      if (dev.compute_capability_major() >= 12) {
        workers.push_back(&mlx_node::muse_glimmer_cuda::precompile_hy4_nvfp4_fp4tc_module);
      }
    }
    workers.push_back(&mlx_node::muse_glimmer_cuda::precompile_paged_ops_module);
    workers.push_back(&precompile_dflash2_aux_modules);
    workers.push_back(&mlx_node::muse_glimmer_cuda::precompile_dflash2_sdpa_tc_few_module);
    workers.push_back(+[](mlx::core::cu::Device& d) {
      mlx_node::muse_glimmer_cuda::precompile_inkling2_path_commit_module(d);
      mlx_node::muse_glimmer_cuda::precompile_dflash2_select_tree_module(d);
      mlx_node::muse_glimmer_cuda::precompile_fused_ops_module(d);
      (void)mlx::core::dflash2_rows::cuda_launches_tree();
    });

    struct ThreadJoiner {
      std::vector<std::thread> threads;
      ~ThreadJoiner() noexcept {
        for (auto& t : threads) {
          if (t.joinable()) {
            t.join();
          }
        }
      }
    };

    ThreadJoiner joiner;
    joiner.threads.reserve(workers.size());
    for (PrecompileFn fn : workers) {
      joiner.threads.emplace_back([&dev, fn]() {
        try {
          dev.make_current();
          fn(dev);
        } catch (const std::exception& e) {
          std::cerr << "[muse_glimmer] CUDA module precompile warning: "
                    << e.what() << std::endl;
        } catch (...) {
          std::cerr << "[muse_glimmer] CUDA module precompile unknown error"
                    << std::endl;
        }
      });
    }
  } catch (const std::exception& e) {
    std::cerr << "[muse_glimmer] mlx_muse_glimmer_cuda_precompile: "
              << e.what() << std::endl;
  } catch (...) {
  }
}

}  // namespace

extern "C" void mlx_muse_glimmer_cuda_precompile() {
  muse_glimmer_cuda_precompile_impl(/*include_kquant=*/true, /*include_nvfp4=*/true);
}

extern "C" void mlx_muse_glimmer_cuda_precompile_nvfp4() {
  muse_glimmer_cuda_precompile_impl(/*include_kquant=*/false, /*include_nvfp4=*/true);
}

extern "C" void mlx_muse_glimmer_cuda_precompile_kquant() {
  muse_glimmer_cuda_precompile_impl(/*include_kquant=*/true, /*include_nvfp4=*/false);
}

#else
extern "C" mlx_array* mlx_kquant_few(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  (void)x_handle;
  (void)w_handle;
  (void)scales_handle;
  (void)biases_handle;
  (void)mode_c;
  return nullptr;
}

extern "C" mlx_array* mlx_kquant_prefill(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  (void)x_handle;
  (void)w_handle;
  (void)scales_handle;
  (void)biases_handle;
  (void)mode_c;
  return nullptr;
}

extern "C" bool mlx_kquant_few_multi(
    mlx_array*, uint32_t, mlx_array* const*, mlx_array* const*,
    mlx_array* const*, const char* const*, mlx_array**) {
  return false;
}

extern "C" bool mlx_kquant_prefill_multi(
    mlx_array*, uint32_t, mlx_array* const*, mlx_array* const*,
    mlx_array* const*, const char* const*, mlx_array**) {
  return false;
}

extern "C" bool mlx_kquant_q6k_lm_head_argmax_cuda(
    mlx_array*, mlx_array*, mlx_array*, mlx_array*,
    mlx_array**, mlx_array**) {
  return false;
}

extern "C" bool mlx_kquant_matmul_swiglu_stacked_cuda(
    mlx_array*, mlx_array*, mlx_array*, mlx_array*,
    const char*, mlx_array** out_ptr) {
  if (out_ptr) *out_ptr = nullptr;
  return false;
}

extern "C" void mlx_muse_glimmer_cuda_precompile() {}
extern "C" void mlx_muse_glimmer_cuda_precompile_nvfp4() {}
extern "C" void mlx_muse_glimmer_cuda_precompile_kquant() {}
#endif
