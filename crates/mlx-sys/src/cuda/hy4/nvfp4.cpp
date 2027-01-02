#include "cuda/hy4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx/backend/cuda/quantized/qqmm_impl.h"
#include "mlx/backend/cuda/quantized/qqmm_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mlx::core::hy4_nvfp4_cuda {
namespace {

using namespace mlx_node::hy4_cuda;

static const char hy4_nvfp4_few_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_nvfp4_few.cu.inc"
    ;

static const char hy4_nvfp4_prefill_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_nvfp4_prefill.cu.inc"
    ;

static const char hy4_nvfp4_fp4tc_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_nvfp4_fp4tc.cu.inc"
    ;

static const char hy4_grouped_q8_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_grouped_q8.cu.inc"
    ;

bool nvfp4_disk_cache_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

bool hy4_nvfp4_fp4_act_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("MLX_HY4_NVFP4_FP4_ACT");
    return !(v && v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

static constexpr const char* kHotNvfp4FewEntries[] = {
    "hy4_nvfp4_few_u4_2row_m1<2>",
    "hy4_nvfp4_few_u4_2row_m1<4>",
    "hy4_nvfp4_few_mma<1, false>",
    "hy4_nvfp4_few_mma<2, false>",
    "hy4_nvfp4_few_mma<3, false>",
    "hy4_nvfp4_few_mma<4, false>",
    "hy4_nvfp4_swiglu_u4_m1<2>",
    "hy4_nvfp4_swiglu_u4_m1<4>",
    "hy4_nvfp4_swiglu_mma<1, false>",
    "hy4_nvfp4_swiglu_mma<2, false>",
    "hy4_nvfp4_swiglu_mma<3, false>",
    "hy4_nvfp4_swiglu_mma<4, false>",
    "hy4_splitk_reduce_swiglu_f32_to_bf16",
    "hy4_lm_head_nvfp4_u4_2row_m1",
    "hy4_lm_head_nvfp4_mma<1, 0>",
    "hy4_lm_head_nvfp4_mma<1, 1>",
    "hy4_lm_head_nvfp4_mma<1, 2>",
    "hy4_lm_head_nvfp4_mma<2, 0>",
    "hy4_lm_head_nvfp4_mma<2, 1>",
    "hy4_lm_head_nvfp4_mma<2, 2>",
    "hy4_lm_head_nvfp4_mma<3, 0>",
    "hy4_lm_head_nvfp4_mma<3, 1>",
    "hy4_lm_head_nvfp4_mma<3, 2>",
    "hy4_lm_head_nvfp4_mma<4, 0>",
    "hy4_lm_head_nvfp4_mma<4, 1>",
    "hy4_lm_head_nvfp4_mma<4, 2>",
    "hy4_lm_head_nvfp4_bm32_bn64<0>",
    "hy4_lm_head_nvfp4_bm32_bn64<1>",
    "hy4_lm_head_nvfp4_bm32_bn64<2>",
    "hy4_lm_head_argmax_stage2",
};

static constexpr const char* kHotNvfp4PrefillEntries[] = {
    "hy4_nvfp4_x_amax_partial",
    "hy4_nvfp4_quantize_x_swizzled",
    "hy4_nvfp4_prefill_bf16_bm64",
    "hy4_nvfp4_apply_seg_scale_bf16_inplace",
    "hy4_nvfp4_prefill_swiglu_bf16_bm64",
};

static constexpr const char* kHotNvfp4Fp4TcEntries[] = {
    "hy4_nvfp4_quant_bf16_rowwise",
    "hy4_nvfp4_fp4tc_gemm<32, 64, false>",
    "hy4_nvfp4_fp4tc_gemm<32, 64, true>",
    "hy4_nvfp4_fp4tc_gemm<128, 128, false>",
    "hy4_nvfp4_fp4tc_bk512_gemm<2>",
    "hy4_fp4tc_splitk_reduce_bf16",
    "hy4_nvfp4_fp4tc_swiglu<32, false>",
    "hy4_nvfp4_fp4tc_swiglu<32, true>",
    "hy4_nvfp4_fp4tc_swiglu<128, false>",
    "hy4_nvfp4_fp4tc_bk512_swiglu<2>",
    "hy4_fp4tc_splitk_reduce_swiglu_bf16",
};

template <int Tag, size_t N>
CUfunction nvfp4_hot_module_kernel(
    cu::Device& device,
    const char* prefix,
    std::string_view src,
    const char* const (&entries)[N],
    std::string_view entry) {
  static const auto* hot_set = [&]() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(N);
    for (const char* name : entries) {
      s->emplace(name);
    }
    return s;
  }();
  if (hot_set->find(entry) == hot_set->end()) {
    return cu::jit_kernel(device, src, entry);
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
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : entries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = nvfp4_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? (std::string(prefix) + "_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : (std::string(prefix) + "_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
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
      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(N);
      for (const char* name : entries) {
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

CUfunction hy4_nvfp4_few_kernel(cu::Device& device, std::string_view entry) {
  if (device.compute_capability_major() < 8) {
    return cu::jit_kernel(
        device,
        std::string_view(hy4_nvfp4_few_source, sizeof(hy4_nvfp4_few_source) - 1),
        entry);
  }
  return nvfp4_hot_module_kernel<0>(
      device,
      "mlx_node_hy4_nvfp4_few_hot",
      std::string_view(hy4_nvfp4_few_source, sizeof(hy4_nvfp4_few_source) - 1),
      kHotNvfp4FewEntries,
      entry);
}

CUfunction hy4_nvfp4_prefill_kernel(cu::Device& device, std::string_view entry) {
  if (device.compute_capability_major() < 8) {
    return cu::jit_kernel(
        device,
        std::string_view(hy4_nvfp4_prefill_source, sizeof(hy4_nvfp4_prefill_source) - 1),
        entry);
  }
  return nvfp4_hot_module_kernel<1>(
      device,
      "mlx_node_hy4_nvfp4_prefill_hot",
      std::string_view(hy4_nvfp4_prefill_source, sizeof(hy4_nvfp4_prefill_source) - 1),
      kHotNvfp4PrefillEntries,
      entry);
}

CUfunction hy4_nvfp4_fp4tc_kernel(cu::Device& device, std::string_view entry) {
  return nvfp4_hot_module_kernel<2>(
      device,
      "mlx_node_hy4_nvfp4_fp4tc_hot",
      std::string_view(hy4_nvfp4_fp4tc_source, sizeof(hy4_nvfp4_fp4tc_source) - 1),
      kHotNvfp4Fp4TcEntries,
      entry);
}

inline array alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

inline array make_2d_view(const array& backing, int d0, int d1, Dtype dtype) {
  array view(Shape{d0, d1}, dtype, nullptr, {});
  Strides strides{static_cast<int64_t>(d1), 1};
  array::Flags flags{};
  flags.contiguous = true;
  flags.row_contiguous = true;
  flags.col_contiguous = (d0 <= 1 || d1 <= 1);
  view.copy_shared_buffer(
      backing, strides, flags, static_cast<size_t>(d0) * static_cast<size_t>(d1));
  return view;
}

// Persistent per-(device, stream) workspace for Hy4 NVFP4 FP4TC & CublasQQMM.
// Pools x_q (u32), x_s (u8), x_inv_g (f32), x_swizzled_s (u8), amax_partial (f32[128]),
// alpha_dev (f32[1]), beta_dev (f32[1]), and Split-K partials (f32) across calls,
// eliminating per-GEMM cu::malloc_async churn. Registered with
// mlx_cuda_register_workspace_cleaner and released on stream idle.
struct Hy4Nvfp4Workspace {
  static constexpr size_t kMaxInt32Size =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());

  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_xq = 0;
  size_t cap_xs = 0;
  size_t cap_x_inv_g = 0;
  size_t cap_x_swz_s = 0;
  size_t cap_partials = 0;
  std::optional<array> x_q;
  std::optional<array> x_s;
  std::optional<array> x_inv_g;
  std::optional<array> x_swizzled_s;
  std::optional<array> amax_partial;
  std::optional<array> alpha_dev;
  std::optional<array> beta_dev;
  std::optional<array> partials;

  void reset_locked() {
    x_q.reset();
    x_s.reset();
    x_inv_g.reset();
    x_swizzled_s.reset();
    amax_partial.reset();
    alpha_dev.reset();
    beta_dev.reset();
    partials.reset();
    cap_xq = 0;
    cap_xs = 0;
    cap_x_inv_g = 0;
    cap_x_swz_s = 0;
    cap_partials = 0;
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

  void ensure_fp4tc_locked(
      size_t need_xq,
      size_t need_xs,
      size_t need_inv_g,
      size_t need_partials,
      cu::CommandEncoder& encoder) {
    const bool grow_xq = (!x_q || need_xq > cap_xq);
    const bool grow_xs = (!x_s || need_xs > cap_xs);
    const bool grow_inv = (!x_inv_g || need_inv_g > cap_x_inv_g);
    const bool grow_part = (need_partials > 0 && (!partials || need_partials > cap_partials));
    if (!grow_xq && !grow_xs && !grow_inv && !grow_part) {
      return;
    }

    size_t next_cap_xq = cap_xq;
    size_t next_cap_xs = cap_xs;
    size_t next_cap_inv = cap_x_inv_g;
    size_t next_cap_part = cap_partials;
    std::optional<array> next_xq, next_xs, next_inv, next_part;

    if (grow_xq) {
      next_cap_xq = bucket_size(
          need_xq, 262144, 1048576, 4194304, 16777216, 4194304);
      next_xq = alloc_persistent({static_cast<int>(next_cap_xq)}, uint32, encoder);
    }
    if (grow_xs) {
      next_cap_xs = bucket_size(
          need_xs, 131072, 524288, 2097152, 8388608, 2097152);
      next_xs = alloc_persistent({static_cast<int>(next_cap_xs)}, uint8, encoder);
    }
    if (grow_inv) {
      next_cap_inv = bucket_size(need_inv_g, 256, 2048, 8192, 32768, 8192);
      next_inv = alloc_persistent({static_cast<int>(next_cap_inv)}, float32, encoder);
    }
    if (grow_part) {
      next_cap_part = bucket_size(
          need_partials, 524288, 2097152, 8388608, 16777216, 4194304);
      next_part = alloc_persistent({static_cast<int>(next_cap_part)}, float32, encoder);
    }

    std::optional<array> old_bufs[4];
    size_t n_old = 0;
    auto retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow_xq) {
      retire(x_q);
      x_q = std::move(next_xq);
      cap_xq = next_cap_xq;
    }
    if (grow_xs) {
      retire(x_s);
      x_s = std::move(next_xs);
      cap_xs = next_cap_xs;
    }
    if (grow_inv) {
      retire(x_inv_g);
      x_inv_g = std::move(next_inv);
      cap_x_inv_g = next_cap_inv;
    }
    if (grow_part) {
      retire(partials);
      partials = std::move(next_part);
      cap_partials = next_cap_part;
    }
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }

  void ensure_cublas_locked(
      size_t need_xq, size_t need_swz_s, cu::CommandEncoder& encoder) {
    const bool grow_xq = (!x_q || need_xq > cap_xq);
    const bool grow_swz = (!x_swizzled_s || need_swz_s > cap_x_swz_s);
    const bool alloc_fixed = (!amax_partial || !alpha_dev || !beta_dev);
    if (!grow_xq && !grow_swz && !alloc_fixed) {
      return;
    }

    size_t next_cap_xq = cap_xq;
    size_t next_cap_swz = cap_x_swz_s;
    std::optional<array> next_xq, next_swz, next_amax, next_alpha, next_beta;

    if (grow_xq) {
      next_cap_xq = bucket_size(
          need_xq, 262144, 1048576, 4194304, 16777216, 4194304);
      next_xq = alloc_persistent({static_cast<int>(next_cap_xq)}, uint32, encoder);
    }
    if (grow_swz) {
      next_cap_swz = bucket_size(
          need_swz_s, 262144, 1048576, 4194304, 16777216, 4194304);
      next_swz = alloc_persistent({static_cast<int>(next_cap_swz)}, uint8, encoder);
    }
    if (!amax_partial) {
      next_amax = alloc_persistent({128}, float32, encoder);
    }
    if (!alpha_dev) {
      next_alpha = alloc_persistent({1}, float32, encoder);
    }
    if (!beta_dev) {
      next_beta = alloc_persistent({1}, float32, encoder);
    }

    std::optional<array> old_bufs[2];
    size_t n_old = 0;
    auto retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow_xq) {
      retire(x_q);
      x_q = std::move(next_xq);
      cap_xq = next_cap_xq;
    }
    if (grow_swz) {
      retire(x_swizzled_s);
      x_swizzled_s = std::move(next_swz);
      cap_x_swz_s = next_cap_swz;
    }
    if (next_amax) amax_partial = std::move(next_amax);
    if (next_alpha) alpha_dev = std::move(next_alpha);
    if (next_beta) beta_dev = std::move(next_beta);
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }
};

Hy4Nvfp4Workspace& get_hy4_nvfp4_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, Hy4Nvfp4Workspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Hy4Nvfp4Workspace*> entries;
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

void append_scale_args(
    cu::KernelArgs& args,
    int scale_mode,
    int num_segs,
    const std::optional<array>& outer_scale,
    const std::optional<array>& seg_scales,
    const std::optional<array>& seg_ends) {
  if (scale_mode == 1 && outer_scale) {
    args.append(*outer_scale);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<int32_t>(0);
  } else if (scale_mode == 2 && seg_scales && seg_ends) {
    args.append<CUdeviceptr>(0);
    args.append(*seg_scales);
    args.append(*seg_ends);
    args.append<int32_t>(num_segs);
  } else {
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<int32_t>(0);
  }
}

void bind_scale_inputs(
    cu::CommandEncoder& encoder,
    int scale_mode,
    const std::optional<array>& outer_scale,
    const std::optional<array>& seg_scales,
    const std::optional<array>& seg_ends) {
  if (scale_mode == 1 && outer_scale) {
    encoder.set_input_array(*outer_scale);
  } else if (scale_mode == 2 && seg_scales && seg_ends) {
    encoder.set_input_array(*seg_scales);
    encoder.set_input_array(*seg_ends);
  }
}

void launch_hy4_nvfp4_few_mma_dispatch(
    cu::CommandEncoder& encoder,
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int M, int N, int K,
    int scale_mode,
    int num_segs,
    const std::optional<array>& outer_scale,
    const std::optional<array>& seg_scales,
    const std::optional<array>& seg_ends) {
  static constexpr const char* kMmaEntries[4][2] = {
      {"hy4_nvfp4_few_mma<1, false>", "hy4_nvfp4_few_mma<1, true>"},
      {"hy4_nvfp4_few_mma<2, false>", "hy4_nvfp4_few_mma<2, true>"},
      {"hy4_nvfp4_few_mma<3, false>", "hy4_nvfp4_few_mma<3, true>"},
      {"hy4_nvfp4_few_mma<4, false>", "hy4_nvfp4_few_mma<4, true>"},
  };
  const int m_tile_idx = (M <= 8) ? 0 : (M <= 16 ? 1 : (M <= 24 ? 2 : 3));
  const int m_blk = (m_tile_idx + 1) * 8;
  const int m_blocks = (M + m_blk - 1) / m_blk;
  const int row_blocks = (N + 15) / 16;
  const int num_tiles = K >> 9;  // full 512-elem tiles
  const int num_sms = device_sm_count(encoder.device().cuda_device());
  const int base_ctas = row_blocks * m_blocks;
  int split_k = 1;
  if (base_ctas < num_sms * 2 && num_tiles >= 4) {
    const int target = (num_sms * 2 + base_ctas - 1) / base_ctas;
    split_k = std::min({target, num_tiles, 8});
    if (split_k < 2) {
      split_k = 1;
    }
  }

  if (split_k > 1) {
    array partials = alloc_temp({split_k, M, N}, float32, encoder);
    auto fn = hy4_nvfp4_few_kernel(encoder.device(), kMmaEntries[m_tile_idx][1]);
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_output_array(partials);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(scales);
    args.append(partials);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<int32_t>(0);
    encoder.add_kernel_node_raw(
        fn,
        dim3(
            static_cast<uint32_t>(row_blocks),
            static_cast<uint32_t>(split_k),
            static_cast<uint32_t>(m_blocks)),
        dim3(32, 8, 1), {}, 0, args.args());

    auto red_fn = hy4_nvfp4_few_kernel(
        encoder.device(), "hy4_splitk_reduce_f32_to_bf16");
    encoder.set_input_array(partials);
    bind_scale_inputs(encoder, scale_mode, outer_scale, seg_scales, seg_ends);
    encoder.set_output_array(out);
    cu::KernelArgs red_args;
    red_args.append(partials);
    red_args.append(out);
    red_args.append<int32_t>(M);
    red_args.append<int32_t>(N);
    red_args.append<int32_t>(split_k);
    append_scale_args(red_args, scale_mode, num_segs, outer_scale, seg_scales, seg_ends);
    const int total = M * N;
    const bool vec4 = ((total & 3) == 0) && (scale_mode != 2 || (N & 3) == 0);
    const int work = vec4 ? (total >> 2) : total;
    encoder.add_kernel_node_raw(
        red_fn, dim3(static_cast<uint32_t>((work + 63) / 64), 1, 1),
        dim3(64, 1, 1), {}, 0, red_args.args());
    return;
  }

  auto fn = hy4_nvfp4_few_kernel(encoder.device(), kMmaEntries[m_tile_idx][0]);
  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  bind_scale_inputs(encoder, scale_mode, outer_scale, seg_scales, seg_ends);
  encoder.set_output_array(out);
  cu::KernelArgs args;
  args.append(x);
  args.append(w);
  args.append(scales);
  args.append(out);
  args.append<int32_t>(M);
  args.append<int32_t>(N);
  args.append<int32_t>(K);
  append_scale_args(args, scale_mode, num_segs, outer_scale, seg_scales, seg_ends);
  encoder.add_kernel_node_raw(
      fn,
      dim3(
          static_cast<uint32_t>(row_blocks),
          1,
          static_cast<uint32_t>(m_blocks)),
      dim3(32, 8, 1), {}, 0, args.args());
}

constexpr int kFp4TcBm128SmemBytes =
    2 * (128 * 8 * 16 + 128 * 8 * 16 + 128 * 4 * 4 + 128 * 4 * 4);

int select_fp4tc_split_k(int base_ctas, int K, int num_sms) {
  const int k_tiles_256 = (K + 255) / 256;
  if (K < 2048 || k_tiles_256 < 4 || base_ctas <= 0 || num_sms <= 0) {
    return 1;
  }
  if (base_ctas < num_sms * 2) {
    const int target = (num_sms * 3 + base_ctas - 1) / base_ctas;
    const int sk = std::min({target, k_tiles_256 / 2, 8});
    return (sk >= 2) ? sk : 1;
  }
  return 1;
}

void launch_hy4_nvfp4_fp4tc_gemm(
    cu::CommandEncoder& encoder,
    Stream stream,
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int M, int N, int K,
    int scale_mode,
    int num_segs,
    const std::optional<array>& outer_scale,
    const std::optional<array>& seg_scales,
    const std::optional<array>& seg_ends,
    bool use_bm128) {
  const bool use_bk512 = (!use_bm128 && M >= 17 && M <= 32);
  const int num_sms = device_sm_count(encoder.device().cuda_device());
  int split_k = 1;
  const int num_n_tiles_32 = (N + 63) / 64;
  const int num_m_tiles_32 = (M + 31) / 32;
  if (!use_bm128 && !use_bk512) {
    const int base_ctas = num_n_tiles_32 * num_m_tiles_32;
    split_k = select_fp4tc_split_k(base_ctas, K, num_sms);
  }

  const size_t need_xq = static_cast<size_t>(M) * static_cast<size_t>(K >> 3);
  const size_t need_xs = static_cast<size_t>(M) * static_cast<size_t>(K >> 4);
  const size_t need_inv_g = static_cast<size_t>(M);
  const size_t need_partials =
      (split_k > 1) ? (static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N)) : 0u;

  std::optional<array> xq_ref, xs_ref, inv_ref, part_ref;
  const bool fits_ws =
      need_xq <= Hy4Nvfp4Workspace::kMaxInt32Size &&
      need_xs <= Hy4Nvfp4Workspace::kMaxInt32Size &&
      need_inv_g <= Hy4Nvfp4Workspace::kMaxInt32Size &&
      need_partials <= Hy4Nvfp4Workspace::kMaxInt32Size;
  if (fits_ws) {
    auto& ws = get_hy4_nvfp4_workspace(encoder.device().cuda_device(), stream.index);
    uint64_t my_gen = 0;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_fp4tc_locked(need_xq, need_xs, need_inv_g, need_partials, encoder);
      my_gen = ++ws.use_gen;
      xq_ref = *ws.x_q;
      xs_ref = *ws.x_s;
      inv_ref = *ws.x_inv_g;
      if (split_k > 1) {
        part_ref = *ws.partials;
      }
    }
    encoder.add_temporary(*xq_ref);
    encoder.add_temporary(*xs_ref);
    encoder.add_temporary(*inv_ref);
    if (part_ref) {
      encoder.add_temporary(*part_ref);
    }
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });
  } else {
    xq_ref = alloc_temp({M, K / 8}, uint32, encoder);
    xs_ref = alloc_temp({M, K / 16}, uint8, encoder);
    inv_ref = alloc_temp({M}, float32, encoder);
    if (split_k > 1) {
      part_ref = alloc_temp({split_k, M, N}, float32, encoder);
    }
  }
  const array& x_q = *xq_ref;
  const array& x_s = *xs_ref;
  const array& x_inv_g = *inv_ref;

  // Step 1: Per-row BF16 -> NVFP4 activation quantization
  auto qfn = hy4_nvfp4_fp4tc_kernel(
      encoder.device(), "hy4_nvfp4_quant_bf16_rowwise");
  encoder.set_input_array(x);
  encoder.set_output_array(x_q);
  encoder.set_output_array(x_s);
  encoder.set_output_array(x_inv_g);
  cu::KernelArgs qargs;
  qargs.append(x);
  qargs.append(x_q);
  qargs.append(x_s);
  qargs.append(x_inv_g);
  qargs.append<int32_t>(M);
  qargs.append<int32_t>(K);
  encoder.add_kernel_node_raw(
      qfn, dim3(static_cast<uint32_t>(std::min(M, 65535)), 1, 1),
      dim3(256, 1, 1), {}, 0, qargs.args());

  // Step 2: Native Blackwell m16n8k64 FP4xFP4 GEMM
  if (use_bk512) {
    auto fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_nvfp4_fp4tc_bk512_gemm<2>");
    encoder.set_input_array(x_q);
    encoder.set_input_array(x_s);
    encoder.set_input_array(x_inv_g);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    bind_scale_inputs(encoder, scale_mode, outer_scale, seg_scales, seg_ends);
    encoder.set_output_array(out);
    if (fits_ws) {
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s);
      encoder.set_output_array(x_inv_g);
    }
    cu::KernelArgs args;
    args.append(x_q);
    args.append(x_s);
    args.append(x_inv_g);
    args.append(w);
    args.append(scales);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    append_scale_args(args, scale_mode, num_segs, outer_scale, seg_scales, seg_ends);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>((N + 15) / 16), 1, 1),
        dim3(32, 8, 1), {}, 0, args.args());
    return;
  }

  if (use_bm128) {
    auto fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_nvfp4_fp4tc_gemm<128, 128, false>");
    ensure_smem_carveout(fn, 100);
    ensure_dynamic_smem(fn, kFp4TcBm128SmemBytes);
    encoder.set_input_array(x_q);
    encoder.set_input_array(x_s);
    encoder.set_input_array(x_inv_g);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    bind_scale_inputs(encoder, scale_mode, outer_scale, seg_scales, seg_ends);
    encoder.set_output_array(out);
    if (fits_ws) {
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s);
      encoder.set_output_array(x_inv_g);
    }
    cu::KernelArgs args;
    args.append(x_q);
    args.append(x_s);
    args.append(x_inv_g);
    args.append(w);
    args.append(scales);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    append_scale_args(args, scale_mode, num_segs, outer_scale, seg_scales, seg_ends);
    const uint32_t num_m_tiles = static_cast<uint32_t>((M + 127) / 128);
    const uint32_t num_n_tiles = static_cast<uint32_t>((N + 127) / 128);
    encoder.add_kernel_node_raw(
        fn, dim3(num_m_tiles * num_n_tiles, 1, 1), dim3(256, 1, 1),
        {}, kFp4TcBm128SmemBytes, args.args());
    return;
  }

  if (split_k > 1) {
    const array& partials = *part_ref;
    auto fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_nvfp4_fp4tc_gemm<32, 64, true>");
    ensure_smem_carveout(fn, 100);
    encoder.set_input_array(x_q);
    encoder.set_input_array(x_s);
    encoder.set_input_array(x_inv_g);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_output_array(partials);
    if (fits_ws) {
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s);
    }
    cu::KernelArgs args;
    args.append(x_q);
    args.append(x_s);
    args.append(x_inv_g);
    args.append(w);
    args.append(scales);
    args.append(partials);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<int32_t>(0);
    encoder.add_kernel_node_raw(
        fn,
        dim3(
            static_cast<uint32_t>(num_n_tiles_32),
            static_cast<uint32_t>(num_m_tiles_32),
            static_cast<uint32_t>(split_k)),
        dim3(128, 1, 1), {}, 0, args.args());

    auto red_fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_fp4tc_splitk_reduce_bf16");
    encoder.set_input_array(partials);
    encoder.set_input_array(x_inv_g);
    bind_scale_inputs(encoder, scale_mode, outer_scale, seg_scales, seg_ends);
    encoder.set_output_array(out);
    if (fits_ws) {
      encoder.set_output_array(partials);
      encoder.set_output_array(x_inv_g);
    }
    cu::KernelArgs rargs;
    rargs.append(partials);
    rargs.append(x_inv_g);
    rargs.append(out);
    rargs.append<int32_t>(M);
    rargs.append<int32_t>(N);
    rargs.append<int32_t>(split_k);
    append_scale_args(rargs, scale_mode, num_segs, outer_scale, seg_scales, seg_ends);
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t work = ((N & 3) == 0) ? (total >> 2) : total;
    encoder.add_kernel_node_raw(
        red_fn, dim3(static_cast<uint32_t>((work + 255u) / 256u), 1, 1),
        dim3(256, 1, 1), {}, 0, rargs.args());
    return;
  }

  auto fn = hy4_nvfp4_fp4tc_kernel(
      encoder.device(), "hy4_nvfp4_fp4tc_gemm<32, 64, false>");
  ensure_smem_carveout(fn, 100);
  encoder.set_input_array(x_q);
  encoder.set_input_array(x_s);
  encoder.set_input_array(x_inv_g);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  bind_scale_inputs(encoder, scale_mode, outer_scale, seg_scales, seg_ends);
  encoder.set_output_array(out);
  if (fits_ws) {
    encoder.set_output_array(x_q);
    encoder.set_output_array(x_s);
    encoder.set_output_array(x_inv_g);
  }
  cu::KernelArgs args;
  args.append(x_q);
  args.append(x_s);
  args.append(x_inv_g);
  args.append(w);
  args.append(scales);
  args.append(out);
  args.append<int32_t>(M);
  args.append<int32_t>(N);
  args.append<int32_t>(K);
  append_scale_args(args, scale_mode, num_segs, outer_scale, seg_scales, seg_ends);
  encoder.add_kernel_node_raw(
      fn,
      dim3(
          static_cast<uint32_t>(num_n_tiles_32),
          static_cast<uint32_t>(num_m_tiles_32),
          1),
      dim3(128, 1, 1), {}, 0, args.args());
}

void launch_hy4_nvfp4_fp4tc_swiglu(
    cu::CommandEncoder& encoder,
    Stream stream,
    const array& x,
    const array& gu_w,
    const array& gu_s,
    array& out,
    int M, int N, int K,
    const std::optional<array>& outer_scales,
    bool use_bm128) {
  const bool use_bk512 = (!use_bm128 && M >= 17 && M <= 32);
  const int num_sms = device_sm_count(encoder.device().cuda_device());
  int split_k = 1;
  const int num_n_tiles_32 = (N + 31) / 32;
  const int num_m_tiles_32 = (M + 31) / 32;
  if (!use_bm128 && !use_bk512) {
    const int base_ctas = num_n_tiles_32 * num_m_tiles_32;
    split_k = select_fp4tc_split_k(base_ctas, K, num_sms);
  }

  const size_t need_xq = static_cast<size_t>(M) * static_cast<size_t>(K >> 3);
  const size_t need_xs = static_cast<size_t>(M) * static_cast<size_t>(K >> 4);
  const size_t need_inv_g = static_cast<size_t>(M);
  const size_t need_partials =
      (split_k > 1) ? (static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) * 2u) : 0u;

  std::optional<array> xq_ref, xs_ref, inv_ref, part_ref;
  const bool fits_ws =
      need_xq <= Hy4Nvfp4Workspace::kMaxInt32Size &&
      need_xs <= Hy4Nvfp4Workspace::kMaxInt32Size &&
      need_inv_g <= Hy4Nvfp4Workspace::kMaxInt32Size &&
      need_partials <= Hy4Nvfp4Workspace::kMaxInt32Size;
  if (fits_ws) {
    auto& ws = get_hy4_nvfp4_workspace(encoder.device().cuda_device(), stream.index);
    uint64_t my_gen = 0;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_fp4tc_locked(need_xq, need_xs, need_inv_g, need_partials, encoder);
      my_gen = ++ws.use_gen;
      xq_ref = *ws.x_q;
      xs_ref = *ws.x_s;
      inv_ref = *ws.x_inv_g;
      if (split_k > 1) {
        part_ref = *ws.partials;
      }
    }
    encoder.add_temporary(*xq_ref);
    encoder.add_temporary(*xs_ref);
    encoder.add_temporary(*inv_ref);
    if (part_ref) {
      encoder.add_temporary(*part_ref);
    }
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });
  } else {
    xq_ref = alloc_temp({M, K / 8}, uint32, encoder);
    xs_ref = alloc_temp({M, K / 16}, uint8, encoder);
    inv_ref = alloc_temp({M}, float32, encoder);
    if (split_k > 1) {
      part_ref = alloc_temp({split_k, M, N, 2}, float32, encoder);
    }
  }
  const array& x_q = *xq_ref;
  const array& x_s = *xs_ref;
  const array& x_inv_g = *inv_ref;

  // Step 1: Per-row BF16 -> NVFP4 activation quantization
  auto qfn = hy4_nvfp4_fp4tc_kernel(
      encoder.device(), "hy4_nvfp4_quant_bf16_rowwise");
  encoder.set_input_array(x);
  encoder.set_output_array(x_q);
  encoder.set_output_array(x_s);
  encoder.set_output_array(x_inv_g);
  cu::KernelArgs qargs;
  qargs.append(x);
  qargs.append(x_q);
  qargs.append(x_s);
  qargs.append(x_inv_g);
  qargs.append<int32_t>(M);
  qargs.append<int32_t>(K);
  encoder.add_kernel_node_raw(
      qfn, dim3(static_cast<uint32_t>(std::min(M, 65535)), 1, 1),
      dim3(256, 1, 1), {}, 0, qargs.args());

  // Step 2: Native Blackwell m16n8k64 FP4xFP4 Fused Stacked gate_up SwiGLU
  if (use_bk512) {
    auto fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_nvfp4_fp4tc_bk512_swiglu<2>");
    encoder.set_input_array(x_q);
    encoder.set_input_array(x_s);
    encoder.set_input_array(x_inv_g);
    encoder.set_input_array(gu_w);
    encoder.set_input_array(gu_s);
    if (outer_scales) {
      encoder.set_input_array(*outer_scales);
    }
    encoder.set_output_array(out);
    if (fits_ws) {
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s);
      encoder.set_output_array(x_inv_g);
    }
    cu::KernelArgs args;
    args.append(x_q);
    args.append(x_s);
    args.append(x_inv_g);
    args.append(gu_w);
    args.append(gu_s);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    if (outer_scales) {
      args.append(*outer_scales);
    } else {
      args.append<CUdeviceptr>(0);
    }
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>((N + 7) / 8), 1, 1),
        dim3(32, 8, 1), {}, 0, args.args());
    return;
  }

  if (use_bm128) {
    auto fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_nvfp4_fp4tc_swiglu<128, false>");
    ensure_smem_carveout(fn, 100);
    ensure_dynamic_smem(fn, kFp4TcBm128SmemBytes);
    encoder.set_input_array(x_q);
    encoder.set_input_array(x_s);
    encoder.set_input_array(x_inv_g);
    encoder.set_input_array(gu_w);
    encoder.set_input_array(gu_s);
    if (outer_scales) {
      encoder.set_input_array(*outer_scales);
    }
    encoder.set_output_array(out);
    if (fits_ws) {
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s);
      encoder.set_output_array(x_inv_g);
    }
    cu::KernelArgs args;
    args.append(x_q);
    args.append(x_s);
    args.append(x_inv_g);
    args.append(gu_w);
    args.append(gu_s);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    if (outer_scales) {
      args.append(*outer_scales);
    } else {
      args.append<CUdeviceptr>(0);
    }
    const uint32_t num_m_tiles = static_cast<uint32_t>((M + 127) / 128);
    const uint32_t num_n_tiles = static_cast<uint32_t>((N + 63) / 64);
    encoder.add_kernel_node_raw(
        fn, dim3(num_m_tiles * num_n_tiles, 1, 1), dim3(256, 1, 1),
        {}, kFp4TcBm128SmemBytes, args.args());
    return;
  }

  if (split_k > 1) {
    const array& partials = *part_ref;
    auto fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_nvfp4_fp4tc_swiglu<32, true>");
    ensure_smem_carveout(fn, 100);
    encoder.set_input_array(x_q);
    encoder.set_input_array(x_s);
    encoder.set_input_array(x_inv_g);
    encoder.set_input_array(gu_w);
    encoder.set_input_array(gu_s);
    encoder.set_output_array(partials);
    if (fits_ws) {
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s);
    }
    cu::KernelArgs args;
    args.append(x_q);
    args.append(x_s);
    args.append(x_inv_g);
    args.append(gu_w);
    args.append(gu_s);
    args.append(partials);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<CUdeviceptr>(0);
    encoder.add_kernel_node_raw(
        fn,
        dim3(
            static_cast<uint32_t>(num_n_tiles_32),
            static_cast<uint32_t>(num_m_tiles_32),
            static_cast<uint32_t>(split_k)),
        dim3(128, 1, 1), {}, 0, args.args());

    auto red_fn = hy4_nvfp4_fp4tc_kernel(
        encoder.device(), "hy4_fp4tc_splitk_reduce_swiglu_bf16");
    encoder.set_input_array(partials);
    encoder.set_input_array(x_inv_g);
    if (outer_scales) {
      encoder.set_input_array(*outer_scales);
    }
    encoder.set_output_array(out);
    if (fits_ws) {
      encoder.set_output_array(partials);
      encoder.set_output_array(x_inv_g);
    }
    cu::KernelArgs rargs;
    rargs.append(partials);
    rargs.append(x_inv_g);
    rargs.append(out);
    rargs.append<int32_t>(M);
    rargs.append<int32_t>(N);
    rargs.append<int32_t>(split_k);
    if (outer_scales) {
      rargs.append(*outer_scales);
    } else {
      rargs.append<CUdeviceptr>(0);
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    encoder.add_kernel_node_raw(
        red_fn, dim3(static_cast<uint32_t>((total + 255u) / 256u), 1, 1),
        dim3(256, 1, 1), {}, 0, rargs.args());
    return;
  }

  auto fn = hy4_nvfp4_fp4tc_kernel(
      encoder.device(), "hy4_nvfp4_fp4tc_swiglu<32, false>");
  ensure_smem_carveout(fn, 100);
  encoder.set_input_array(x_q);
  encoder.set_input_array(x_s);
  encoder.set_input_array(x_inv_g);
  encoder.set_input_array(gu_w);
  encoder.set_input_array(gu_s);
  if (outer_scales) {
    encoder.set_input_array(*outer_scales);
  }
  encoder.set_output_array(out);
  if (fits_ws) {
    encoder.set_output_array(x_q);
    encoder.set_output_array(x_s);
    encoder.set_output_array(x_inv_g);
  }
  cu::KernelArgs args;
  args.append(x_q);
  args.append(x_s);
  args.append(x_inv_g);
  args.append(gu_w);
  args.append(gu_s);
  args.append(out);
  args.append<int32_t>(M);
  args.append<int32_t>(N);
  args.append<int32_t>(K);
  if (outer_scales) {
    args.append(*outer_scales);
  } else {
    args.append<CUdeviceptr>(0);
  }
  encoder.add_kernel_node_raw(
      fn,
      dim3(
          static_cast<uint32_t>(num_n_tiles_32),
          static_cast<uint32_t>(num_m_tiles_32),
          1),
      dim3(128, 1, 1), {}, 0, args.args());
}

int sidecar_dtype_code(Dtype dt) noexcept {
  if (dt == float32) {
    return 0;
  }
  if (dt == bfloat16) {
    return 1;
  }
  if (dt == float16) {
    return 2;
  }
  return -1;
}

int persistent_ctas(CUfunction fn, int block_size, int dev_ordinal, int max_tiles) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> active_cache;
  int active_per_sm = 0;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = active_cache.find(fn);
    if (it != active_cache.end()) {
      active_per_sm = it->second;
    } else {
      int blocks = 0;
      if (cuOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocks, fn, block_size, 0) == CUDA_SUCCESS &&
          blocks > 0) {
        active_per_sm = blocks;
      } else {
        active_per_sm = 4;
      }
      active_cache[fn] = active_per_sm;
    }
  }
  const int num_sms = device_sm_count(dev_ordinal);
  const int target = active_per_sm * num_sms;
  return std::max(1, std::min(max_tiles, target));
}

// ============================================================================
// 1. Pre-Swizzle NVFP4 Weight Scales to 128x4 cuBLASLt Tiled Layout
// ============================================================================
class Hy4Nvfp4SwizzleScalesCuda final : public UnaryPrimitive {
 public:
  explicit Hy4Nvfp4SwizzleScalesCuda(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4Nvfp4SwizzleScalesCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array sc = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    mlx::core::swizzle_scales(sc, out, encoder, stream());
  }

  DEFINE_NAME(Hy4Nvfp4SwizzleScalesCuda)
  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const Hy4Nvfp4SwizzleScalesCuda*>(&other) != nullptr;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto [pad_n, pad_k16] =
        mlx::core::get_padded_scale_dims(inputs[0].shape(0), inputs[0].shape(1));
    return {Shape{pad_n, pad_k16}};
  }
};

// ============================================================================
// 2. NVFP4 Dense Few-Row Linear (M = 1..32, K % 64 == 0, arbitrary N >= 1,
//    optional FP32 scalar outer_scale or segmented seg_scales/seg_ends)
// ============================================================================
class Hy4Nvfp4FewCuda final : public UnaryPrimitive {
 public:
  Hy4Nvfp4FewCuda(
      Stream stream,
      int scale_mode = 0,
      int num_segs = 0,
      int mode = 0)
      : UnaryPrimitive(stream),
        scale_mode_(scale_mode),
        num_segs_(num_segs),
        mode_(mode) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4Nvfp4FewCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    std::optional<array> outer_scale;
    std::optional<array> seg_scales;
    std::optional<array> seg_ends;
    if (scale_mode_ == 1) {
      outer_scale = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    } else if (scale_mode_ == 2) {
      seg_scales = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
      seg_ends = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    }

    const int K = x.shape(-1);
    const int M = (K > 0) ? static_cast<int>(x.size() / static_cast<size_t>(K)) : 0;
    const int N = w.shape(0);
    if (M < 1 || M > 32 || N < 1 || K < 64 || (K % 64) != 0) {
      throw std::invalid_argument("Hy4Nvfp4FewCuda: unsupported shape");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const bool has_mma = encoder.device().compute_capability_major() >= 8;

    // M == 1 (N >= 192): zero-SMEM 2-row/warp streaming uint4 GEMV (2x x reuse & MLP,
    // 2 warps/CTA for K<=1536, 4 warps/CTA for K>1536) saturates DRAM ceiling.
    if (M == 1 && N >= 192) {
      const bool use_2w = (K <= 1536);
      const int rows_per_cta = use_2w ? 4 : 8;
      auto fn = hy4_nvfp4_few_kernel(
          encoder.device(),
          use_2w ? "hy4_nvfp4_few_u4_2row_m1<2>" : "hy4_nvfp4_few_u4_2row_m1<4>");
      ensure_smem_carveout(fn, 0);

      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      bind_scale_inputs(encoder, scale_mode_, outer_scale, seg_scales, seg_ends);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      args.append(out);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      append_scale_args(args, scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends);
      const uint32_t grid_x =
          static_cast<uint32_t>((N + rows_per_cta - 1) / rows_per_cta);
      const dim3 block = use_2w ? dim3(32, 2, 1) : dim3(32, 4, 1);
      encoder.add_kernel_node_raw(
          fn, dim3(grid_x, 1, 1), block, {}, 0, args.args());
      return;
    }

    // Pre-Ampere fallback (cc < 8): streaming uint4 GEMV (grid.y tiles M > 16)
    if (!has_mma) {
      static constexpr const char* kU4Entries[6] = {
          "hy4_nvfp4_few_u4<1>",
          "hy4_nvfp4_few_u4<2>",
          "hy4_nvfp4_few_u4<3>",
          "hy4_nvfp4_few_u4<4>",
          "hy4_nvfp4_few_u4<8>",
          "hy4_nvfp4_few_u4<16>",
      };
      static constexpr const char* kU4OneRowEntries[6] = {
          "hy4_nvfp4_few_u4_1row<1>",
          "hy4_nvfp4_few_u4_1row<2>",
          "hy4_nvfp4_few_u4_1row<3>",
          "hy4_nvfp4_few_u4_1row<4>",
          "hy4_nvfp4_few_u4_1row<8>",
          "hy4_nvfp4_few_u4_1row<16>",
      };
      static constexpr int kCaps[6] = {1, 2, 3, 4, 8, 16};
      const int m_idx = (M <= 4) ? (M - 1) : (M <= 8 ? 4 : 5);
      const int m_cap = kCaps[m_idx];
      const bool use_1row = (N < 192);
      auto fn = cu::jit_kernel(
          encoder.device(), hy4_nvfp4_few_source,
          use_1row ? kU4OneRowEntries[m_idx] : kU4Entries[m_idx]);
      ensure_smem_carveout(fn, 0);

      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      bind_scale_inputs(encoder, scale_mode_, outer_scale, seg_scales, seg_ends);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      append_scale_args(args, scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends);
      const uint32_t grid_x = use_1row
          ? static_cast<uint32_t>(N)
          : static_cast<uint32_t>((N + 7) / 8);
      const uint32_t grid_y = static_cast<uint32_t>((M + m_cap - 1) / m_cap);
      const dim3 block = use_1row ? dim3(32, 4, 1) : dim3(32, 8, 1);
      encoder.add_kernel_node_raw(
          fn, dim3(grid_x, grid_y, 1), block, {}, 0, args.args());
      return;
    }

    // M in 17..32 on Blackwell (sm_120a/sm_121a): 8-warp BK=512 m16n8k64 FP4xFP4
    // (9.4 KB SMEM, 0 X-SMEM, 0 split-K). For M = 2..16, exact W4A16 hy4_nvfp4_few_mma
    // beats FP4-TC with zero activation quant and zero split-K.
    // Mode 1 (Bf16Tc, e.g. MLX_HY4_NVFP4_PREFILL_MODE=bf16) disables FP4 activation
    // quantization and falls through to exact BF16-activation TC MMA.
    const int cc_major = encoder.device().compute_capability_major();
    if (mode_ != 1 && M >= 17 && cc_major >= 12 &&
        hy4_nvfp4_fp4_act_enabled() && (K & 63) == 0) {
      launch_hy4_nvfp4_fp4tc_gemm(
          encoder, stream(), x, w, scales, out, M, N, K,
          scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends,
          /*use_bm128=*/false);
      return;
    }

    // M in 2..16 (or Bf16Tc / non-Blackwell / narrow N < 192) on sm_80+:
    // 2-stage BK=512 cp.async.cg + exact BF16 TC MMA (+ Split-K)
    launch_hy4_nvfp4_few_mma_dispatch(
        encoder, x, w, scales, out, M, N, K,
        scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends);
  }

  DEFINE_NAME(Hy4Nvfp4FewCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4Nvfp4FewCuda*>(&other);
    return rhs && rhs->scale_mode_ == scale_mode_ &&
        rhs->num_segs_ == num_segs_ && rhs->mode_ == mode_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

 private:
  int scale_mode_;
  int num_segs_;
  int mode_;
};

// ============================================================================
// 3. NVFP4 Dense Prefill Linear (CublasQQMM FP4xFP4 or BM=64 BN=128 BF16 TC
//    or High-Occupancy Split-K few_mma for M <= 63 & narrow N, + fused scaling)
// ============================================================================
class Hy4Nvfp4PrefillCuda final : public UnaryPrimitive {
 public:
  Hy4Nvfp4PrefillCuda(
      Stream stream,
      int mode,
      bool has_swizzled_scales,
      int scale_mode = 0,
      int num_segs = 0)
      : UnaryPrimitive(stream),
        mode_(mode),
        has_swizzled_scales_(has_swizzled_scales),
        scale_mode_(scale_mode),
        num_segs_(num_segs) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4Nvfp4PrefillCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    size_t next_idx = has_swizzled_scales_ ? 4u : 3u;
    std::optional<array> outer_scale;
    std::optional<array> seg_scales;
    std::optional<array> seg_ends;
    if (scale_mode_ == 1) {
      outer_scale = cu::ensure_row_contiguous_aligned<4>(inputs[next_idx], stream(), encoder);
    } else if (scale_mode_ == 2) {
      seg_scales = cu::ensure_row_contiguous_aligned<4>(inputs[next_idx], stream(), encoder);
      seg_ends = cu::ensure_row_contiguous_aligned<4>(inputs[next_idx + 1], stream(), encoder);
    }

    const int K = x.shape(-1);
    const int64_t rows64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int N = w.shape(0);
    if (rows64 < 1 || rows64 > INT32_MAX || N < 1 || K < 64 || (K % 64) != 0) {
      throw std::invalid_argument("Hy4Nvfp4PrefillCuda: unsupported shape");
    }
    const int M = static_cast<int>(rows64);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const int cc_major = encoder.device().compute_capability_major();
    const bool multi_seg = (scale_mode_ == 2 && num_segs_ > 1);
    const bool fp4_act = (cc_major >= 12) && hy4_nvfp4_fp4_act_enabled();

    // On Blackwell (cc >= 12) in Auto mode:
    //  - Scalar M >= 64 with pre-swizzled scales (N % 128 == 0): CublasQQMM
    //  - Unswizzled M >= 64 (avoids 156x/chunk on-the-fly pad_and_swizzle_scales +
    //    676 MiB resident scales_sw!), multi-seg (qkv_gate), or non-128-multiple N:
    //    native BM=128 BN=128 m16n8k64 FP4xFP4 (237 TFLOPS, per-row scale)!
    //  - M in 33..63: native BM=32 BN=64 m16n8k64 FP4xFP4 (+ optional Split-K)!
    const bool use_cublas_fp4 =
        (mode_ == 0 && cc_major >= 10 && M >= (multi_seg ? 128 : 64) &&
         (!fp4_act || (!multi_seg && has_swizzled_scales_)) &&
         N >= 128 && (N % 128) == 0 && (K % 64) == 0) ||
        (mode_ == 2 && cc_major >= 10 && M >= 2 && N >= 16 &&
         (N % 16) == 0 && (K % 64) == 0);

    if (use_cublas_fp4) {
      // Path A: Blackwell native FP4 x FP4 CublasQQMM with dynamic global
      // activation tensor scale (2688 / global_amax -> alpha_device = (global_amax / 2688) * outer_scale).
      // Single scalar outer_scale (or 1-segment seg_scales) absorbs directly into alpha_dev!
      const std::optional<array>& alpha_scale =
          (scale_mode_ == 1) ? outer_scale
                             : ((scale_mode_ == 2 && num_segs_ == 1) ? seg_scales
                                                                     : std::nullopt);

      auto [pad_m, pad_k16] = mlx::core::get_padded_scale_dims(M, K / 16);
      const size_t need_xq = static_cast<size_t>(M) * static_cast<size_t>(K >> 3);
      const size_t need_swz = static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k16);
      const bool fits_ws =
          need_xq <= Hy4Nvfp4Workspace::kMaxInt32Size &&
          need_swz <= Hy4Nvfp4Workspace::kMaxInt32Size;

      std::optional<array> amax_ref, alpha_ref, beta_ref, xq_backing, swz_backing;
      std::optional<array> xq_view, swz_view;
      if (fits_ws) {
        auto& ws = get_hy4_nvfp4_workspace(encoder.device().cuda_device(), stream().index);
        uint64_t my_gen = 0;
        {
          std::lock_guard<std::mutex> lk(ws.mu);
          ws.ensure_cublas_locked(need_xq, need_swz, encoder);
          my_gen = ++ws.use_gen;
          amax_ref = *ws.amax_partial;
          alpha_ref = *ws.alpha_dev;
          beta_ref = *ws.beta_dev;
          xq_backing = *ws.x_q;
          swz_backing = *ws.x_swizzled_s;
        }
        encoder.add_temporary(*amax_ref);
        encoder.add_temporary(*alpha_ref);
        encoder.add_temporary(*beta_ref);
        encoder.add_temporary(*xq_backing);
        encoder.add_temporary(*swz_backing);
        encoder.add_completed_handler([&ws, my_gen]() {
          std::lock_guard<std::mutex> lk(ws.mu);
          if (ws.use_gen == my_gen) {
            ws.reset_locked();
          }
        });
        xq_view = make_2d_view(*xq_backing, M, K / 8, uint32);
        swz_view = make_2d_view(*swz_backing, pad_m, pad_k16, uint8);
      } else {
        amax_ref = alloc_temp({128}, float32, encoder);
        alpha_ref = alloc_temp({1}, float32, encoder);
        beta_ref = alloc_temp({1}, float32, encoder);
        xq_view = alloc_temp({M, K / 8}, uint32, encoder);
        swz_view = alloc_temp({pad_m, pad_k16}, uint8, encoder);
      }

      const array& partial_amax = *amax_ref;
      const array& alpha_dev = *alpha_ref;
      const array& beta_dev = *beta_ref;
      const array& x_q = *xq_view;
      const array& x_s_swizzled = *swz_view;

      const uint64_t total_u4 = (static_cast<uint64_t>(M) * static_cast<uint64_t>(K)) >> 3;
      auto amax_fn = hy4_nvfp4_prefill_kernel(
          encoder.device(), "hy4_nvfp4_x_amax_partial");
      encoder.set_input_array(x);
      encoder.set_output_array(partial_amax);
      cu::KernelArgs amax_args;
      amax_args.append(x);
      amax_args.append(partial_amax);
      amax_args.append<uint64_t>(total_u4);
      encoder.add_kernel_node_raw(
          amax_fn, dim3(128, 1, 1), dim3(256, 1, 1), {}, 0, amax_args.args());

      auto qfn = hy4_nvfp4_prefill_kernel(
          encoder.device(), "hy4_nvfp4_quantize_x_swizzled");
      encoder.set_input_array(x);
      encoder.set_input_array(partial_amax);
      if (alpha_scale) {
        encoder.set_input_array(*alpha_scale);
      }
      if (fits_ws) {
        encoder.set_output_array(partial_amax);
      }
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s_swizzled);
      encoder.set_output_array(alpha_dev);
      encoder.set_output_array(beta_dev);
      cu::KernelArgs qargs;
      qargs.append(x);
      qargs.append(partial_amax);
      qargs.append(x_q);
      qargs.append(x_s_swizzled);
      qargs.append(alpha_dev);
      qargs.append(beta_dev);
      if (alpha_scale) {
        qargs.append(*alpha_scale);
      } else {
        qargs.append<CUdeviceptr>(0);
      }
      qargs.append<int32_t>(M);
      qargs.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          qfn,
          dim3(static_cast<uint32_t>(K / 64), static_cast<uint32_t>(pad_m / 128), 1),
          dim3(256, 1, 1), {}, 0, qargs.args());

      array w_s_swizzled = has_swizzled_scales_
          ? cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder)
          : mlx::core::pad_and_swizzle_scales(scales, encoder, stream());

      mlx::core::GemmScalars scalars;
      scalars.alpha_device = alpha_dev;
      scalars.beta_device = beta_dev;

      if (fits_ws) {
        // Enforce happens-before on persistent workspace buffers in CUDA Graphs.
        encoder.set_output_array(x_q);
        encoder.set_output_array(x_s_swizzled);
        encoder.set_output_array(alpha_dev);
        encoder.set_output_array(beta_dev);
      }

      mlx::core::qqmm_impl(
          encoder,
          M,
          N,
          K,
          /*a_transposed=*/false,
          /*lda=*/K,
          /*b_transposed=*/true,
          /*ldb=*/K,
          out,
          x_q,
          w,
          x_s_swizzled,
          w_s_swizzled,
          QuantizationMode::Nvfp4,
          scalars);

      if (multi_seg) {
        auto seg_fn = hy4_nvfp4_prefill_kernel(
            encoder.device(), "hy4_nvfp4_apply_seg_scale_bf16_inplace");
        encoder.set_input_array(out);
        encoder.set_input_array(*seg_scales);
        encoder.set_input_array(*seg_ends);
        encoder.set_output_array(out);
        cu::KernelArgs sargs;
        sargs.append(out);
        sargs.append(*seg_scales);
        sargs.append(*seg_ends);
        sargs.append<int32_t>(num_segs_);
        sargs.append<int32_t>(M);
        sargs.append<int32_t>(N);
        const uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        const uint64_t work = ((N & 7) == 0) ? (total >> 3) : total;
        encoder.add_kernel_node_raw(
            seg_fn,
            dim3(static_cast<uint32_t>((work + 255ull) / 256ull), 1, 1),
            dim3(256, 1, 1), {}, 0, sargs.args());
      }
      return;
    }

    // Path A2: Blackwell Auto mode for M >= 2 when CublasQQMM is bypassed:
    //  - M = 2..16: exact W4A16 hy4_nvfp4_few_mma (zero quant, zero split-K)
    //  - M = 17..32: 8-warp BK=512 m16n8k64 FP4xFP4 (9.4 KB SMEM, split_k=1)
    //  - M = 33..63: BM=32 BN=64 m16n8k64 FP4xFP4
    //  - M >= 64 (segmented prefill or non-128-multiple N): BM=128 BN=128 FP4xFP4
    if (mode_ == 0 && fp4_act && M >= 2) {
      if (M <= 16) {
        launch_hy4_nvfp4_few_mma_dispatch(
            encoder, x, w, scales, out, M, N, K,
            scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends);
        return;
      }
      launch_hy4_nvfp4_fp4tc_gemm(
          encoder, stream(), x, w, scales, out, M, N, K,
          scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends,
          /*use_bm128=*/(M >= 64));
      return;
    }

    // Path B0: High-occupancy Split-K hy4_nvfp4_few_mma when M <= 63 and BM=64/BN=128
    // would underfill the GPU's SMs (e.g. N <= 6144 on 48-SM RTX Spark -> <= 48 CTAs).
    const int num_sms = device_sm_count(encoder.device().cuda_device());
    const int num_n_tiles_bm64 = (N + 127) / 128;
    if (M <= 63 && num_n_tiles_bm64 <= num_sms) {
      launch_hy4_nvfp4_few_mma_dispatch(
          encoder, x, w, scales, out, M, N, K,
          scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends);
      return;
    }

    // Path B1: Exact BF16-activation x NVFP4-weight BM=64 BN=128 BK=64 TC MMA
    auto fn = hy4_nvfp4_prefill_kernel(
        encoder.device(), "hy4_nvfp4_prefill_bf16_bm64");
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    bind_scale_inputs(encoder, scale_mode_, outer_scale, seg_scales, seg_ends);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(scales);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    append_scale_args(args, scale_mode_, num_segs_, outer_scale, seg_scales, seg_ends);
    const uint32_t num_m_tiles = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t num_n_tiles = static_cast<uint32_t>(num_n_tiles_bm64);
    encoder.add_kernel_node_raw(
        fn, dim3(num_m_tiles * num_n_tiles, 1, 1), dim3(32, 8, 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(Hy4Nvfp4PrefillCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4Nvfp4PrefillCuda*>(&other);
    return rhs && rhs->mode_ == mode_ &&
        rhs->has_swizzled_scales_ == has_swizzled_scales_ &&
        rhs->scale_mode_ == scale_mode_ && rhs->num_segs_ == num_segs_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

 private:
  int mode_;
  bool has_swizzled_scales_;
  int scale_mode_;
  int num_segs_;
};

// ============================================================================
// 3B. Fused Dense NVFP4 Stacked gate_up SwiGLU (arbitrary M >= 1, K % 64 == 0)
// ============================================================================
class Hy4Nvfp4SwiGluStackedCuda final : public UnaryPrimitive {
 public:
  Hy4Nvfp4SwiGluStackedCuda(Stream stream, bool has_outer_scales, int mode = 0)
      : UnaryPrimitive(stream),
        has_outer_scales_(has_outer_scales),
        mode_(mode) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4Nvfp4SwiGluStackedCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array gu_w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array gu_s = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    std::optional<array> outer_scales;
    if (has_outer_scales_) {
      outer_scales = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    }

    const int K = x.shape(-1);
    const int64_t rows64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int N2 = gu_w.shape(0);
    if (rows64 < 1 || rows64 > INT32_MAX || N2 < 2 || (N2 & 1) != 0 ||
        K < 64 || (K % 64) != 0) {
      throw std::invalid_argument("Hy4Nvfp4SwiGluStackedCuda: unsupported shape");
    }
    const int M = static_cast<int>(rows64);
    const int N = N2 / 2;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const bool has_mma = encoder.device().compute_capability_major() >= 8;

    // Regime 1: M == 1 (or pre-Ampere fallback via grid.y = M)
    if (M == 1 || !has_mma) {
      const bool use_2w = (N < 192 || K <= 1536);
      const int cols_per_cta = use_2w ? 2 : 4;
      auto fn = hy4_nvfp4_few_kernel(
          encoder.device(),
          use_2w ? "hy4_nvfp4_swiglu_u4_m1<2>" : "hy4_nvfp4_swiglu_u4_m1<4>");
      ensure_smem_carveout(fn, 0);
      encoder.set_input_array(x);
      encoder.set_input_array(gu_w);
      encoder.set_input_array(gu_s);
      if (outer_scales) {
        encoder.set_input_array(*outer_scales);
      }
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(x);
      args.append(gu_w);
      args.append(gu_s);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      if (outer_scales) {
        args.append(*outer_scales);
      } else {
        args.append<CUdeviceptr>(0);
      }
      const uint32_t grid_x =
          static_cast<uint32_t>((N + cols_per_cta - 1) / cols_per_cta);
      const dim3 block = use_2w ? dim3(32, 2, 1) : dim3(32, 4, 1);
      encoder.add_kernel_node_raw(
          fn, dim3(grid_x, static_cast<uint32_t>(M), 1), block, {}, 0, args.args());
      return;
    }

    const int num_sms = device_sm_count(encoder.device().cuda_device());
    const int num_n_tiles_bm64 = (N + 63) / 64;

    // Blackwell (sm_120a/sm_121a): Native m16n8k64 FP4xFP4 Fused Stacked gate_up SwiGLU!
    //   - M = 2..16: fall through to exact W4A16 hy4_nvfp4_swiglu_mma (zero quant, zero split-K)
    //   - M = 17..32: 8-warp BK=512 m16n8k64 FP4xFP4 (BN_OUT=8, 9.1 KB SMEM, split_k=1)
    //   - M = 33..63 (narrow N): BM=32, BN_OUT=32 FP4xFP4
    //   - M >= 64 (or wide N at M=33..63): BM=128, BN_OUT=64 FP4xFP4 (247.5 TFLOPS prefill)
    // Mode 1 (Bf16Tc, e.g. MLX_HY4_NVFP4_PREFILL_MODE=bf16) disables FP4 activation
    // quantization and falls through to exact BF16-activation TC MMA (Regimes 2/3).
    if (mode_ != 1 &&
        M >= 17 &&
        encoder.device().compute_capability_major() >= 12 &&
        hy4_nvfp4_fp4_act_enabled() &&
        (K & 63) == 0) {
      const bool use_bm128 = !(M <= 32 || (M <= 63 && num_n_tiles_bm64 <= num_sms));
      launch_hy4_nvfp4_fp4tc_swiglu(
          encoder, stream(), x, gu_w, gu_s, out, M, N, K, outer_scales, use_bm128);
      return;
    }

    // Regime 2: M in 2..32 (or M <= 63 with narrow N where BM=64/BN_OUT=64 underfills SMs)
    if (M <= 32 || (M <= 63 && num_n_tiles_bm64 <= num_sms)) {
      static constexpr const char* kSwiGluMma[4][2] = {
          {"hy4_nvfp4_swiglu_mma<1, false>", "hy4_nvfp4_swiglu_mma<1, true>"},
          {"hy4_nvfp4_swiglu_mma<2, false>", "hy4_nvfp4_swiglu_mma<2, true>"},
          {"hy4_nvfp4_swiglu_mma<3, false>", "hy4_nvfp4_swiglu_mma<3, true>"},
          {"hy4_nvfp4_swiglu_mma<4, false>", "hy4_nvfp4_swiglu_mma<4, true>"},
      };
      const int m_tile_idx = (M <= 8) ? 0 : (M <= 16 ? 1 : (M <= 24 ? 2 : 3));
      const int m_blk = (m_tile_idx + 1) * 8;
      const int m_blocks = (M + m_blk - 1) / m_blk;
      const int col_blocks = (N + 7) / 8;
      const int num_tiles = K >> 9;
      const int base_ctas = col_blocks * m_blocks;
      int split_k = 1;
      if (base_ctas < num_sms * 2 && num_tiles >= 4) {
        const int target = (num_sms * 2 + base_ctas - 1) / base_ctas;
        split_k = std::min({target, num_tiles, 8});
        if (split_k < 2) {
          split_k = 1;
        }
      }

      if (split_k > 1) {
        array partials = alloc_temp({split_k, M, N, 2}, float32, encoder);
        auto fn = hy4_nvfp4_few_kernel(
            encoder.device(), kSwiGluMma[m_tile_idx][1]);
        encoder.set_input_array(x);
        encoder.set_input_array(gu_w);
        encoder.set_input_array(gu_s);
        encoder.set_output_array(partials);
        cu::KernelArgs args;
        args.append(x);
        args.append(gu_w);
        args.append(gu_s);
        args.append(partials);
        args.append<int32_t>(M);
        args.append<int32_t>(N);
        args.append<int32_t>(K);
        args.append<CUdeviceptr>(0);
        encoder.add_kernel_node_raw(
            fn,
            dim3(
                static_cast<uint32_t>(col_blocks),
                static_cast<uint32_t>(split_k),
                static_cast<uint32_t>(m_blocks)),
            dim3(32, 8, 1), {}, 0, args.args());

        auto red_fn = hy4_nvfp4_few_kernel(
            encoder.device(), "hy4_splitk_reduce_swiglu_f32_to_bf16");
        encoder.set_input_array(partials);
        if (outer_scales) {
          encoder.set_input_array(*outer_scales);
        }
        encoder.set_output_array(out);
        cu::KernelArgs red_args;
        red_args.append(partials);
        red_args.append(out);
        red_args.append<int32_t>(M);
        red_args.append<int32_t>(N);
        red_args.append<int32_t>(split_k);
        if (outer_scales) {
          red_args.append(*outer_scales);
        } else {
          red_args.append<CUdeviceptr>(0);
        }
        const int total = M * N;
        encoder.add_kernel_node_raw(
            red_fn, dim3(static_cast<uint32_t>((total + 63) / 64), 1, 1),
            dim3(64, 1, 1), {}, 0, red_args.args());
        return;
      }

      auto fn = hy4_nvfp4_few_kernel(
          encoder.device(), kSwiGluMma[m_tile_idx][0]);
      encoder.set_input_array(x);
      encoder.set_input_array(gu_w);
      encoder.set_input_array(gu_s);
      if (outer_scales) {
        encoder.set_input_array(*outer_scales);
      }
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(x);
      args.append(gu_w);
      args.append(gu_s);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      if (outer_scales) {
        args.append(*outer_scales);
      } else {
        args.append<CUdeviceptr>(0);
      }
      encoder.add_kernel_node_raw(
          fn,
          dim3(
              static_cast<uint32_t>(col_blocks),
              1,
              static_cast<uint32_t>(m_blocks)),
          dim3(32, 8, 1), {}, 0, args.args());
      return;
    }

    // Regime 3: Prefill BM=64, BN_OUT=64 TC MMA fused gate_up SwiGLU
    auto fn = hy4_nvfp4_prefill_kernel(
        encoder.device(), "hy4_nvfp4_prefill_swiglu_bf16_bm64");
    encoder.set_input_array(x);
    encoder.set_input_array(gu_w);
    encoder.set_input_array(gu_s);
    if (outer_scales) {
      encoder.set_input_array(*outer_scales);
    }
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(gu_w);
    args.append(gu_s);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    if (outer_scales) {
      args.append(*outer_scales);
    } else {
      args.append<CUdeviceptr>(0);
    }
    const uint32_t num_m_tiles = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t num_n_tiles = static_cast<uint32_t>(num_n_tiles_bm64);
    encoder.add_kernel_node_raw(
        fn, dim3(num_m_tiles * num_n_tiles, 1, 1), dim3(32, 8, 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(Hy4Nvfp4SwiGluStackedCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4Nvfp4SwiGluStackedCuda*>(&other);
    return rhs && rhs->has_outer_scales_ == has_outer_scales_ &&
        rhs->mode_ == mode_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0) / 2;
    return {std::move(shape)};
  }

 private:
  bool has_outer_scales_;
  int mode_;
};

// ============================================================================
// 4. Fused LM Head (NVFP4 / SymQ8 / BF16 / MXFP8) + 2-Stage Zero-DRAM GreedyArgmax
// ============================================================================
class Hy4LmHeadCuda final : public Primitive {
 public:
  Hy4LmHeadCuda(
      Stream stream,
      int weight_mode,
      int out_mode,
      bool has_outer_scale = false,
      float softcap = 0.0f)
      : Primitive(stream),
        weight_mode_(weight_mode),
        out_mode_(out_mode),
        has_outer_scale_(has_outer_scale),
        softcap_(softcap) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Hy4LmHeadCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);

    const int K = x.shape(-1);
    const int64_t rows64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int V = w.shape(0);
    if (rows64 < 1 || rows64 > INT32_MAX || V < 1 || K < 64 || (K % 64) != 0) {
      throw std::invalid_argument("Hy4LmHeadCuda: unsupported shape");
    }
    const int M = static_cast<int>(rows64);

    const bool is_argmax = (out_mode_ >= 1);
    if (!is_argmax) {
      outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    } else {
      outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    }

    const bool has_mma = encoder.device().compute_capability_major() >= 8;
    const int m_tile_idx = (M <= 8) ? 0 : 1;
    const uint32_t m_blocks_16 = static_cast<uint32_t>((M + 15) / 16);

    std::optional<array> partial_vals;
    std::optional<array> partial_idxs;
    int num_ctas = 0;

    if (weight_mode_ == 0) {
      // NVFP4: 2-row/warp streaming uint4 for M==1 logits (out_mode=0, ~280 GB/s),
      // BK=512 cp.async.cg + BF16 TC MMA (M_TILES=1..4 so M<=32 streams W ONCE from DRAM)
      // for out_mode>=1 and M >= 2, with optional FP32 outer_scale + tanh softcap.
      array scales = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
      std::optional<array> outer_scale;
      if (has_outer_scale_) {
        outer_scale = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
      }
      static const bool force_u4 = [] {
        const char* v = std::getenv("MLX_HY4_LM_HEAD_U4");
        return v && v[0] == '1';
      }();
      if (M == 1 && out_mode_ == 0 && !force_u4) {
        auto fn = hy4_nvfp4_few_kernel(
            encoder.device(), "hy4_lm_head_nvfp4_u4_2row_m1");
        ensure_smem_carveout(fn, 0);
        encoder.set_input_array(x);
        encoder.set_input_array(w);
        encoder.set_input_array(scales);
        if (outer_scale) {
          encoder.set_input_array(*outer_scale);
        }
        encoder.set_output_array(outputs[0]);
        cu::KernelArgs args;
        args.append(x);
        args.append(w);
        args.append(scales);
        args.append(outputs[0]);
        args.append<int32_t>(V);
        args.append<int32_t>(K);
        if (outer_scale) {
          args.append(*outer_scale);
        } else {
          args.append<CUdeviceptr>(0);
        }
        args.append<float>(softcap_);
        encoder.add_kernel_node_raw(
            fn, dim3(static_cast<uint32_t>((V + 7) / 8), 1, 1),
            dim3(32, 4, 1), {}, 0, args.args());
        return;
      }
      const bool use_u4 = !has_mma || (force_u4 && M <= 2);
      const bool use_bm32_bn64 = (!use_u4) && (M >= 33);

      const char* entry = nullptr;
      uint32_t grid_y = 1;
      int block_threads = 256;
      dim3 block_dim(32, 8, 1);
      int max_tiles = 0;
      if (use_u4) {
        static constexpr const char* kNvfp4U4[2][3] = {
            {"hy4_lm_head_nvfp4_u4<1, 0>", "hy4_lm_head_nvfp4_u4<1, 1>",
             "hy4_lm_head_nvfp4_u4<1, 2>"},
            {"hy4_lm_head_nvfp4_u4<2, 0>", "hy4_lm_head_nvfp4_u4<2, 1>",
             "hy4_lm_head_nvfp4_u4<2, 2>"},
        };
        const int cap = (M == 1) ? 1 : 2;
        entry = kNvfp4U4[cap == 1 ? 0 : 1][out_mode_];
        grid_y = static_cast<uint32_t>((M + cap - 1) / cap);
        max_tiles = (V + 7) / 8;
      } else if (use_bm32_bn64) {
        static constexpr const char* kNvfp4Bm32Bn64[3] = {
            "hy4_lm_head_nvfp4_bm32_bn64<0>",
            "hy4_lm_head_nvfp4_bm32_bn64<1>",
            "hy4_lm_head_nvfp4_bm32_bn64<2>",
        };
        entry = kNvfp4Bm32Bn64[out_mode_];
        grid_y = static_cast<uint32_t>((M + 31) / 32);
        block_threads = 128;
        block_dim = dim3(32, 4, 1);
        max_tiles = (V + 63) / 64;
      } else {
        static constexpr const char* kNvfp4Mma[4][3] = {
            {"hy4_lm_head_nvfp4_mma<1, 0>", "hy4_lm_head_nvfp4_mma<1, 1>",
             "hy4_lm_head_nvfp4_mma<1, 2>"},
            {"hy4_lm_head_nvfp4_mma<2, 0>", "hy4_lm_head_nvfp4_mma<2, 1>",
             "hy4_lm_head_nvfp4_mma<2, 2>"},
            {"hy4_lm_head_nvfp4_mma<3, 0>", "hy4_lm_head_nvfp4_mma<3, 1>",
             "hy4_lm_head_nvfp4_mma<3, 2>"},
            {"hy4_lm_head_nvfp4_mma<4, 0>", "hy4_lm_head_nvfp4_mma<4, 1>",
             "hy4_lm_head_nvfp4_mma<4, 2>"},
        };
        const int nvfp4_m_idx = (M <= 8) ? 0 : (M <= 16 ? 1 : (M <= 24 ? 2 : 3));
        const int nvfp4_m_blk = (nvfp4_m_idx + 1) * 8;
        entry = kNvfp4Mma[nvfp4_m_idx][out_mode_];
        grid_y = static_cast<uint32_t>((M + nvfp4_m_blk - 1) / nvfp4_m_blk);
        max_tiles = (V + 15) / 16;
      }

      auto fn = hy4_nvfp4_few_kernel(encoder.device(), entry);
      if (use_u4) {
        ensure_smem_carveout(fn, 0);
      } else if (use_bm32_bn64) {
        ensure_smem_carveout(fn, 100);
      }
      num_ctas = is_argmax
          ? persistent_ctas(fn, block_threads, encoder.device().cuda_device(), max_tiles)
          : max_tiles;
      if (is_argmax) {
        partial_vals = alloc_temp({M, num_ctas}, float32, encoder);
        partial_idxs = alloc_temp({M, num_ctas}, int32, encoder);
      }

      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      if (outer_scale) {
        encoder.set_input_array(*outer_scale);
      }
      if (is_argmax) {
        encoder.set_output_array(*partial_vals);
        encoder.set_output_array(*partial_idxs);
      } else {
        encoder.set_output_array(outputs[0]);
      }
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      if (is_argmax) {
        args.append(*partial_vals);
        args.append(*partial_idxs);
      } else {
        args.append(outputs[0]);
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(M);
      args.append<int32_t>(V);
      args.append<int32_t>(K);
      if (outer_scale) {
        args.append(*outer_scale);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append<float>(softcap_);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(num_ctas), grid_y, 1),
          block_dim, {}, 0, args.args());
    } else if (weight_mode_ == 1) {
      // SymQ8: upgraded 16B cp.async.cg MMA hits ~270+ GB/s across M >= 1 (both logits
      // and contiguous-chunk argmax); streaming uint4 remains as pre-Ampere fallback.
      const int sb_dtype = sidecar_dtype_code(inputs[2].dtype());
      if (sb_dtype < 0) {
        throw std::invalid_argument("Hy4LmHeadCuda: unsupported SymQ8 scales dtype");
      }
      array scales = (sb_dtype == 0)
          ? cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder);

      const bool use_u4 = !has_mma;
      const char* entry = nullptr;
      uint32_t grid_y = m_blocks_16;
      if (use_u4) {
        static constexpr const char* kSymQ8U4[3][3][3] = {
            {{"hy4_lm_head_symq8_u4<0, 1, 0>", "hy4_lm_head_symq8_u4<0, 1, 1>",
              "hy4_lm_head_symq8_u4<0, 1, 2>"},
             {"hy4_lm_head_symq8_u4<0, 2, 0>", "hy4_lm_head_symq8_u4<0, 2, 1>",
              "hy4_lm_head_symq8_u4<0, 2, 2>"},
             {"hy4_lm_head_symq8_u4<0, 4, 0>", "hy4_lm_head_symq8_u4<0, 4, 1>",
              "hy4_lm_head_symq8_u4<0, 4, 2>"}},
            {{"hy4_lm_head_symq8_u4<1, 1, 0>", "hy4_lm_head_symq8_u4<1, 1, 1>",
              "hy4_lm_head_symq8_u4<1, 1, 2>"},
             {"hy4_lm_head_symq8_u4<1, 2, 0>", "hy4_lm_head_symq8_u4<1, 2, 1>",
              "hy4_lm_head_symq8_u4<1, 2, 2>"},
             {"hy4_lm_head_symq8_u4<1, 4, 0>", "hy4_lm_head_symq8_u4<1, 4, 1>",
              "hy4_lm_head_symq8_u4<1, 4, 2>"}},
            {{"hy4_lm_head_symq8_u4<2, 1, 0>", "hy4_lm_head_symq8_u4<2, 1, 1>",
              "hy4_lm_head_symq8_u4<2, 1, 2>"},
             {"hy4_lm_head_symq8_u4<2, 2, 0>", "hy4_lm_head_symq8_u4<2, 2, 1>",
              "hy4_lm_head_symq8_u4<2, 2, 2>"},
             {"hy4_lm_head_symq8_u4<2, 4, 0>", "hy4_lm_head_symq8_u4<2, 4, 1>",
              "hy4_lm_head_symq8_u4<2, 4, 2>"}},
        };
        const int cap_idx = (M == 1) ? 0 : (M == 2 ? 1 : 2);
        const int cap = (cap_idx == 0) ? 1 : (cap_idx == 1 ? 2 : 4);
        entry = kSymQ8U4[sb_dtype][cap_idx][out_mode_];
        grid_y = static_cast<uint32_t>((M + cap - 1) / cap);
      } else {
        static constexpr const char* kSymQ8Mma[3][2][3] = {
            {{"hy4_lm_head_symq8_mma<0, 1, 0>", "hy4_lm_head_symq8_mma<0, 1, 1>",
              "hy4_lm_head_symq8_mma<0, 1, 2>"},
             {"hy4_lm_head_symq8_mma<0, 2, 0>", "hy4_lm_head_symq8_mma<0, 2, 1>",
              "hy4_lm_head_symq8_mma<0, 2, 2>"}},
            {{"hy4_lm_head_symq8_mma<1, 1, 0>", "hy4_lm_head_symq8_mma<1, 1, 1>",
              "hy4_lm_head_symq8_mma<1, 1, 2>"},
             {"hy4_lm_head_symq8_mma<1, 2, 0>", "hy4_lm_head_symq8_mma<1, 2, 1>",
              "hy4_lm_head_symq8_mma<1, 2, 2>"}},
            {{"hy4_lm_head_symq8_mma<2, 1, 0>", "hy4_lm_head_symq8_mma<2, 1, 1>",
              "hy4_lm_head_symq8_mma<2, 1, 2>"},
             {"hy4_lm_head_symq8_mma<2, 2, 0>", "hy4_lm_head_symq8_mma<2, 2, 1>",
              "hy4_lm_head_symq8_mma<2, 2, 2>"}},
        };
        entry = kSymQ8Mma[sb_dtype][m_tile_idx][out_mode_];
      }

      auto fn = cu::jit_kernel(encoder.device(), hy4_nvfp4_few_source, entry);
      if (use_u4) {
        ensure_smem_carveout(fn, 0);
      }
      const int max_tiles = use_u4 ? ((V + 7) / 8) : ((V + 15) / 16);
      num_ctas = is_argmax
          ? persistent_ctas(fn, 256, encoder.device().cuda_device(), max_tiles)
          : max_tiles;
      if (is_argmax) {
        partial_vals = alloc_temp({M, num_ctas}, float32, encoder);
        partial_idxs = alloc_temp({M, num_ctas}, int32, encoder);
      }

      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      if (is_argmax) {
        encoder.set_output_array(*partial_vals);
        encoder.set_output_array(*partial_idxs);
      } else {
        encoder.set_output_array(outputs[0]);
      }
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      if (is_argmax) {
        args.append(*partial_vals);
        args.append(*partial_idxs);
      } else {
        args.append(outputs[0]);
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(M);
      args.append<int32_t>(V);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(num_ctas), grid_y, 1),
          dim3(32, 8, 1), {}, 0, args.args());
    } else if (weight_mode_ == 3) {
      // MXFP8: 16B cp.async.cg MMA + UE8M0 scales across M >= 1 (both logits
      // and contiguous-chunk argmax); streaming uint4 remains as pre-Ampere fallback.
      array scales = cu::ensure_row_contiguous_aligned<8>(inputs[2], stream(), encoder);

      const bool use_u4 = !has_mma;
      const char* entry = nullptr;
      uint32_t grid_y = m_blocks_16;
      if (use_u4) {
        static constexpr const char* kMxfp8U4[3][3] = {
            {"hy4_lm_head_mxfp8_u4<1, 0>", "hy4_lm_head_mxfp8_u4<1, 1>",
             "hy4_lm_head_mxfp8_u4<1, 2>"},
            {"hy4_lm_head_mxfp8_u4<2, 0>", "hy4_lm_head_mxfp8_u4<2, 1>",
             "hy4_lm_head_mxfp8_u4<2, 2>"},
            {"hy4_lm_head_mxfp8_u4<4, 0>", "hy4_lm_head_mxfp8_u4<4, 1>",
             "hy4_lm_head_mxfp8_u4<4, 2>"},
        };
        const int cap_idx = (M == 1) ? 0 : (M == 2 ? 1 : 2);
        const int cap = (cap_idx == 0) ? 1 : (cap_idx == 1 ? 2 : 4);
        entry = kMxfp8U4[cap_idx][out_mode_];
        grid_y = static_cast<uint32_t>((M + cap - 1) / cap);
      } else {
        static constexpr const char* kMxfp8Mma[2][3] = {
            {"hy4_lm_head_mxfp8_mma<1, 0>", "hy4_lm_head_mxfp8_mma<1, 1>",
             "hy4_lm_head_mxfp8_mma<1, 2>"},
            {"hy4_lm_head_mxfp8_mma<2, 0>", "hy4_lm_head_mxfp8_mma<2, 1>",
             "hy4_lm_head_mxfp8_mma<2, 2>"},
        };
        entry = kMxfp8Mma[m_tile_idx][out_mode_];
      }

      auto fn = cu::jit_kernel(encoder.device(), hy4_nvfp4_few_source, entry);
      if (use_u4) {
        ensure_smem_carveout(fn, 0);
      }
      const int max_tiles = use_u4 ? ((V + 7) / 8) : ((V + 15) / 16);
      num_ctas = is_argmax
          ? persistent_ctas(fn, 256, encoder.device().cuda_device(), max_tiles)
          : max_tiles;
      if (is_argmax) {
        partial_vals = alloc_temp({M, num_ctas}, float32, encoder);
        partial_idxs = alloc_temp({M, num_ctas}, int32, encoder);
      }

      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      if (is_argmax) {
        encoder.set_output_array(*partial_vals);
        encoder.set_output_array(*partial_idxs);
      } else {
        encoder.set_output_array(outputs[0]);
      }
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      if (is_argmax) {
        args.append(*partial_vals);
        args.append(*partial_idxs);
      } else {
        args.append(outputs[0]);
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(M);
      args.append<int32_t>(V);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(num_ctas), grid_y, 1),
          dim3(32, 8, 1), {}, 0, args.args());
    } else {
      // BF16 dense: M_TILES=1 (M<=8), 2 (9..16), 3 (17..24), 4 (M>=25 -> 32 rows/CTA)
      // so M=17..32 streams the BF16 lm_head weight matrix ONCE from DRAM.
      static constexpr const char* kBf16Mma[4][3] = {
          {"hy4_lm_head_bf16_mma<1, 0>", "hy4_lm_head_bf16_mma<1, 1>",
           "hy4_lm_head_bf16_mma<1, 2>"},
          {"hy4_lm_head_bf16_mma<2, 0>", "hy4_lm_head_bf16_mma<2, 1>",
           "hy4_lm_head_bf16_mma<2, 2>"},
          {"hy4_lm_head_bf16_mma<3, 0>", "hy4_lm_head_bf16_mma<3, 1>",
           "hy4_lm_head_bf16_mma<3, 2>"},
          {"hy4_lm_head_bf16_mma<4, 0>", "hy4_lm_head_bf16_mma<4, 1>",
           "hy4_lm_head_bf16_mma<4, 2>"},
      };
      const int bf16_m_idx = (M <= 8) ? 0 : (M <= 16 ? 1 : (M <= 24 ? 2 : 3));
      const int bf16_m_blk = (bf16_m_idx + 1) * 8;
      const uint32_t bf16_grid_y =
          static_cast<uint32_t>((M + bf16_m_blk - 1) / bf16_m_blk);
      auto fn = cu::jit_kernel(
          encoder.device(), hy4_nvfp4_few_source, kBf16Mma[bf16_m_idx][out_mode_]);
      ensure_smem_carveout(fn, (M <= 8) ? 50 : 25);
      const int max_tiles = (V + 15) / 16;
      num_ctas = is_argmax
          ? persistent_ctas(fn, 256, encoder.device().cuda_device(), max_tiles)
          : max_tiles;
      if (is_argmax) {
        partial_vals = alloc_temp({M, num_ctas}, float32, encoder);
        partial_idxs = alloc_temp({M, num_ctas}, int32, encoder);
      }

      encoder.set_input_array(x);
      encoder.set_input_array(w);
      if (is_argmax) {
        encoder.set_output_array(*partial_vals);
        encoder.set_output_array(*partial_idxs);
      } else {
        encoder.set_output_array(outputs[0]);
      }
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      if (is_argmax) {
        args.append(*partial_vals);
        args.append(*partial_idxs);
      } else {
        args.append(outputs[0]);
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(M);
      args.append<int32_t>(V);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(num_ctas), bf16_grid_y, 1),
          dim3(32, 8, 1), {}, 0, args.args());
    }

    // Stage 2 argmax reduction when out_mode_ >= 1:
    // [M, num_ctas] -> (outputs[0]: i32 [M], outputs[1]: f32 [M])
    if (is_argmax) {
      auto fn2 = hy4_nvfp4_few_kernel(
          encoder.device(), "hy4_lm_head_argmax_stage2");
      encoder.set_input_array(*partial_vals);
      encoder.set_input_array(*partial_idxs);
      encoder.set_output_array(outputs[0]);
      encoder.set_output_array(outputs[1]);
      cu::KernelArgs args2;
      args2.append(*partial_vals);
      args2.append(*partial_idxs);
      args2.append(outputs[0]);
      args2.append(outputs[1]);
      args2.append<int32_t>(M);
      args2.append<int32_t>(num_ctas);
      encoder.add_kernel_node_raw(
          fn2, dim3(static_cast<uint32_t>(std::min(M, 65535)), 1, 1),
          dim3(256, 1, 1), {}, 0, args2.args());
    }
  }

  DEFINE_NAME(Hy4LmHeadCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4LmHeadCuda*>(&other);
    if (!rhs || rhs->weight_mode_ != weight_mode_ || rhs->out_mode_ != out_mode_ ||
        rhs->has_outer_scale_ != has_outer_scale_) {
      return false;
    }
    uint32_t a_bits = 0, b_bits = 0;
    std::memcpy(&a_bits, &softcap_, sizeof(a_bits));
    std::memcpy(&b_bits, &rhs->softcap_, sizeof(b_bits));
    return a_bits == b_bits;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int K = inputs[0].shape(-1);
    const int M = (K > 0) ? static_cast<int>(inputs[0].size() / static_cast<size_t>(K)) : 0;
    if (out_mode_ >= 1) {
      return {Shape{M}, Shape{M}};
    }
    return {Shape{M, inputs[1].shape(0)}};
  }

 private:
  int weight_mode_;
  int out_mode_;
  bool has_outer_scale_;
  float softcap_;
};

// Zero-copy strided view acceptor for Hy4GroupedQ8Cuda x [M, H, in_dim] (bf16).
// Avoids MLX Copy on last-dim slices (e.g. q_nope = q_raw[:, :, :192]) whenever
// each (m, h) row is unit-stride and 16B-aligned.
array prepare_grouped_q8_x(
    const array& x_in,
    int M,
    int n_heads,
    int in_dim,
    const Stream& stream,
    cu::CommandEncoder& encoder,
    int64_t& x_m_stride_u4,
    int64_t& x_h_stride_u4) {
  if (x_in.ndim() == 3 && x_in.shape(0) == M && x_in.shape(1) == n_heads &&
      x_in.shape(2) == in_dim && x_in.strides(2) == 1 &&
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(x_in)) & 15u) == 0) {
    const bool ok_h =
        (n_heads == 1) || (x_in.strides(1) >= 0 && (x_in.strides(1) % 8) == 0);
    const bool ok_m =
        (M == 1) || (x_in.strides(0) >= 0 && (x_in.strides(0) % 8) == 0);
    if (ok_h && ok_m) {
      x_h_stride_u4 = (n_heads == 1) ? 0 : (x_in.strides(1) / 8);
      x_m_stride_u4 = (M == 1) ? 0 : (x_in.strides(0) / 8);
      return x_in;
    }
  }
  array x = cu::ensure_row_contiguous_aligned<16>(x_in, stream, encoder);
  x_h_stride_u4 = static_cast<int64_t>(in_dim) / 8;
  x_m_stride_u4 = static_cast<int64_t>(n_heads) * x_h_stride_u4;
  return x;
}

// Zero-copy strided view acceptor for Hy4GroupedQ8Cuda gate (bf16 [M, H*out_dim] or [M, H, out_dim]).
// Avoids MLX Copy on last-dim slices (e.g. gate = q_kv_gate[:, q_lora+kv_row:]).
array prepare_grouped_q8_gate(
    const array& g_in,
    int M,
    int n_heads,
    int out_dim,
    const Stream& stream,
    cu::CommandEncoder& encoder,
    int64_t& gate_m_stride,
    int64_t& gate_h_stride) {
  const bool aligned2 =
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(g_in)) & 1u) == 0;
  if (aligned2 && g_in.ndim() == 2 && g_in.shape(0) == M &&
      g_in.shape(1) == static_cast<int64_t>(n_heads) * out_dim &&
      g_in.strides(1) == 1 && (M == 1 || g_in.strides(0) >= 0)) {
    gate_m_stride = (M == 1) ? 0 : g_in.strides(0);
    gate_h_stride = out_dim;
    return g_in;
  }
  if (aligned2 && g_in.ndim() == 3 && g_in.shape(0) == M &&
      g_in.shape(1) == n_heads && g_in.shape(2) == out_dim &&
      g_in.strides(2) == 1 && (n_heads == 1 || g_in.strides(1) >= 0) &&
      (M == 1 || g_in.strides(0) >= 0)) {
    gate_m_stride = (M == 1) ? 0 : g_in.strides(0);
    gate_h_stride = (n_heads == 1) ? 0 : g_in.strides(1);
    return g_in;
  }
  array g = cu::ensure_row_contiguous_aligned<2>(g_in, stream, encoder);
  gate_m_stride = static_cast<int64_t>(n_heads) * out_dim;
  gate_h_stride = out_dim;
  return g;
}

// ============================================================================
// 5. Grouped SymQ8 Attention Projection (+ optional fused * sigmoid(gate))
// ============================================================================
class Hy4GroupedQ8Cuda final : public UnaryPrimitive {
 public:
  Hy4GroupedQ8Cuda(
      Stream stream, int n_heads, int in_dim, int out_dim, bool has_gate)
      : UnaryPrimitive(stream),
        n_heads_(n_heads),
        in_dim_(in_dim),
        out_dim_(out_dim),
        has_gate_(has_gate) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4GroupedQ8Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    const int64_t denom = static_cast<int64_t>(n_heads_) * in_dim_;
    const int64_t rows64 = (denom > 0) ? (static_cast<int64_t>(inputs[0].size()) / denom) : 0;
    if (rows64 < 1 || rows64 > INT32_MAX || n_heads_ < 1 || out_dim_ < 1 ||
        in_dim_ < 32 || (in_dim_ % 32) != 0) {
      throw std::invalid_argument("Hy4GroupedQ8Cuda: unsupported shape");
    }
    const int M = static_cast<int>(rows64);

    int64_t x_m_stride_u4 = 0;
    int64_t x_h_stride_u4 = 0;
    array x = prepare_grouped_q8_x(
        inputs[0], M, n_heads_, in_dim_, stream(), encoder, x_m_stride_u4, x_h_stride_u4);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder);
    std::optional<array> gate;
    int64_t gate_m_stride = 0;
    int64_t gate_h_stride = 0;
    if (has_gate_) {
      gate = prepare_grouped_q8_gate(
          inputs[3], M, n_heads_, out_dim_, stream(), encoder, gate_m_stride, gate_h_stride);
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const bool has_mma = encoder.device().compute_capability_major() >= 8;
    const int gate_idx = has_gate_ ? 1 : 0;

    auto bind_and_build_args = [&]() {
      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      if (has_gate_) {
        encoder.set_input_array(*gate);
      }
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      if (has_gate_) {
        args.append(*gate);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(n_heads_);
      args.append<int32_t>(in_dim_);
      args.append<int32_t>(out_dim_);
      args.append<int64_t>(x_m_stride_u4);
      args.append<int64_t>(x_h_stride_u4);
      args.append<int64_t>(gate_m_stride);
      args.append<int64_t>(gate_h_stride);
      return args;
    };

    // Streaming 8-warp uint4 (2x row-pipelined, coalesced epilogue) hits ~260-269 GB/s
    // at M=1..2 and serves as the pre-Ampere fallback; on sm_80+ for M=3..16, BF16 TC MMA
    // beats scalar FMA (especially on k_b M=4 and multi-token verify).
    if (M <= 2 || !has_mma) {
      static constexpr const char* kFewU4[3][2][2][2] = {
          {
              {{"hy4_grouped_q8_few_u4<1, false, false, false>",
                "hy4_grouped_q8_few_u4<1, false, false, true>"},
               {"hy4_grouped_q8_few_u4<1, false, true, false>",
                "hy4_grouped_q8_few_u4<1, false, true, true>"}},
              {{"hy4_grouped_q8_few_u4<1, true, false, false>",
                "hy4_grouped_q8_few_u4<1, true, false, true>"},
               {"hy4_grouped_q8_few_u4<1, true, true, false>",
                "hy4_grouped_q8_few_u4<1, true, true, true>"}},
          },
          {
              {{"hy4_grouped_q8_few_u4<2, false, false, false>",
                "hy4_grouped_q8_few_u4<2, false, false, true>"},
               {"hy4_grouped_q8_few_u4<2, false, true, false>",
                "hy4_grouped_q8_few_u4<2, false, true, true>"}},
              {{"hy4_grouped_q8_few_u4<2, true, false, false>",
                "hy4_grouped_q8_few_u4<2, true, false, true>"},
               {"hy4_grouped_q8_few_u4<2, true, true, false>",
                "hy4_grouped_q8_few_u4<2, true, true, true>"}},
          },
          {
              {{"hy4_grouped_q8_few_u4<4, false, false, false>",
                "hy4_grouped_q8_few_u4<4, false, false, true>"},
               {"hy4_grouped_q8_few_u4<4, false, true, false>",
                "hy4_grouped_q8_few_u4<4, false, true, true>"}},
              {{"hy4_grouped_q8_few_u4<4, true, false, false>",
                "hy4_grouped_q8_few_u4<4, true, false, true>"},
               {"hy4_grouped_q8_few_u4<4, true, true, false>",
                "hy4_grouped_q8_few_u4<4, true, true, true>"}},
          },
      };
      const int m_idx = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      const int cap = (m_idx == 0) ? 1 : (m_idx == 1 ? 2 : 4);
      const int half_warp = (in_dim_ <= 256) ? 1 : 0;
      const int use_smem_x = (in_dim_ <= 512) ? 1 : 0;
      auto fn = cu::jit_kernel(
          encoder.device(), hy4_grouped_q8_source,
          kFewU4[m_idx][half_warp][use_smem_x][gate_idx]);
      auto args = bind_and_build_args();
      encoder.add_kernel_node_raw(
          fn,
          dim3(
              static_cast<uint32_t>((out_dim_ + 31) / 32),
              static_cast<uint32_t>(n_heads_),
              static_cast<uint32_t>((M + cap - 1) / cap)),
          dim3(32, 8, 1), {}, 0, args.args());
      return;
    }

    if (M <= 16) {
      static constexpr const char* kFewMma[2][2] = {
          {"hy4_grouped_q8_few_mma<1, false>", "hy4_grouped_q8_few_mma<1, true>"},
          {"hy4_grouped_q8_few_mma<2, false>", "hy4_grouped_q8_few_mma<2, true>"},
      };
      auto fn = cu::jit_kernel(
          encoder.device(), hy4_grouped_q8_source,
          kFewMma[M <= 8 ? 0 : 1][gate_idx]);
      auto args = bind_and_build_args();
      encoder.add_kernel_node_raw(
          fn,
          dim3(
              static_cast<uint32_t>((out_dim_ + 15) / 16),
              static_cast<uint32_t>(n_heads_), 1),
          dim3(32, 4, 1), {}, 0, args.args());
      return;
    }

    // M >= 17: BM=64, BN=64, BK=64 (or BK=32) double-buffered INT8 TC MMA
    static constexpr const char* kPrefill[2][2] = {
        {"hy4_grouped_q8_prefill_int8<32, false>",
         "hy4_grouped_q8_prefill_int8<32, true>"},
        {"hy4_grouped_q8_prefill_int8<64, false>",
         "hy4_grouped_q8_prefill_int8<64, true>"},
    };
    const int bk64 = ((in_dim_ % 64) == 0) ? 1 : 0;
    auto fn = cu::jit_kernel(
        encoder.device(), hy4_grouped_q8_source, kPrefill[bk64][gate_idx]);
    auto args = bind_and_build_args();
    const uint32_t num_m_tiles = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t num_n_tiles = static_cast<uint32_t>((out_dim_ + 63) / 64);
    encoder.add_kernel_node_raw(
        fn,
        dim3(num_m_tiles * num_n_tiles, static_cast<uint32_t>(n_heads_), 1),
        dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Hy4GroupedQ8Cuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4GroupedQ8Cuda*>(&other);
    return rhs && rhs->n_heads_ == n_heads_ && rhs->in_dim_ == in_dim_ &&
        rhs->out_dim_ == out_dim_ && rhs->has_gate_ == has_gate_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = out_dim_;
    return {std::move(shape)};
  }

 private:
  int n_heads_;
  int in_dim_;
  int out_dim_;
  bool has_gate_;
};

}  // namespace
}  // namespace mlx::core::hy4_nvfp4_cuda

namespace mlx_node::muse_glimmer_cuda {

void precompile_hy4_nvfp4_few_module(mlx::core::cu::Device& device) {
  if (device.compute_capability_major() < 8) {
    return;
  }
  (void)mlx::core::hy4_nvfp4_cuda::hy4_nvfp4_few_kernel(
      device, mlx::core::hy4_nvfp4_cuda::kHotNvfp4FewEntries[0]);
}

void precompile_hy4_nvfp4_prefill_module(mlx::core::cu::Device& device) {
  if (device.compute_capability_major() < 8) {
    return;
  }
  (void)mlx::core::hy4_nvfp4_cuda::hy4_nvfp4_prefill_kernel(
      device, mlx::core::hy4_nvfp4_cuda::kHotNvfp4PrefillEntries[0]);
}

void precompile_hy4_nvfp4_fp4tc_module(mlx::core::cu::Device& device) {
  if (device.compute_capability_major() < 12) {
    return;
  }
  (void)mlx::core::hy4_nvfp4_cuda::hy4_nvfp4_fp4tc_kernel(
      device, mlx::core::hy4_nvfp4_cuda::kHotNvfp4Fp4TcEntries[0]);
}

}  // namespace mlx_node::muse_glimmer_cuda

// ============================================================================
// Exported C FFI Entry Points
// ============================================================================

extern "C" void mlx_hy4_nvfp4_cuda_precompile_hot() {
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
    std::thread t_prefill([&dev]() {
      try {
        dev.make_current();
        mlx_node::muse_glimmer_cuda::precompile_hy4_nvfp4_prefill_module(dev);
      } catch (...) {
      }
    });
    std::thread t_fp4tc([&dev]() {
      try {
        dev.make_current();
        mlx_node::muse_glimmer_cuda::precompile_hy4_nvfp4_fp4tc_module(dev);
      } catch (...) {
      }
    });
    try {
      mlx_node::muse_glimmer_cuda::precompile_hy4_nvfp4_few_module(dev);
    } catch (...) {
    }
    if (t_prefill.joinable()) {
      t_prefill.join();
    }
    if (t_fp4tc.joinable()) {
      t_fp4tc.join();
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_cuda_precompile_hot: %s\n", e.what());
  } catch (...) {
  }
}

extern "C" mlx_array* mlx_hy4_nvfp4_swizzle_scales_cuda(mlx_array* scales) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_nvfp4_cuda;
    if (!scales || default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& sc = *reinterpret_cast<array*>(scales);
    if (sc.ndim() != 2 || sc.dtype() != uint8 ||
        sc.shape(0) < 1 || sc.shape(1) < 1) {
      return nullptr;
    }
    auto [pad_n, pad_k16] = get_padded_scale_dims(sc.shape(0), sc.shape(1));
    auto result = array(
        Shape{pad_n, pad_k16}, uint8,
        std::make_shared<Hy4Nvfp4SwizzleScalesCuda>(default_stream(Device::gpu)),
        {sc});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_swizzle_scales_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_swizzle_scales_cuda: unknown exception\n");
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_nvfp4_few_scaled_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* outer_scale_opt,
    mlx_array* seg_scales_opt,
    mlx_array* seg_ends_opt,
    int32_t mode) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_nvfp4_cuda;
    if (!x || !w || !scales || mode < 0 || mode > 2 ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    if ((seg_scales_opt != nullptr) != (seg_ends_opt != nullptr)) {
      return nullptr;
    }
    if (outer_scale_opt != nullptr && seg_scales_opt != nullptr) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N = wa.shape(0);
    if (K < 64 || (K % 64) != 0 || N < 1 ||
        wa.shape(1) != K / 8 ||
        sa.shape(0) != N || sa.shape(1) != K / 16) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > 32) {
      return nullptr;
    }
    int scale_mode = 0;
    int num_segs = 0;
    std::vector<array> inputs;
    inputs.reserve(5);
    inputs.push_back(xa);
    inputs.push_back(wa);
    inputs.push_back(sa);
    if (outer_scale_opt != nullptr) {
      const auto& osa = *reinterpret_cast<array*>(outer_scale_opt);
      if (osa.dtype() != float32 || osa.size() != 1) {
        return nullptr;
      }
      scale_mode = 1;
      inputs.push_back(osa);
    } else if (seg_scales_opt != nullptr) {
      const auto& ssa = *reinterpret_cast<array*>(seg_scales_opt);
      const auto& sea = *reinterpret_cast<array*>(seg_ends_opt);
      if (ssa.dtype() != float32 || ssa.ndim() != 1 ||
          sea.dtype() != int32 || sea.ndim() != 1 ||
          ssa.shape(0) < 1 || ssa.shape(0) > 16 ||
          sea.shape(0) != ssa.shape(0)) {
        return nullptr;
      }
      scale_mode = 2;
      num_segs = static_cast<int>(ssa.shape(0));
      inputs.push_back(ssa);
      inputs.push_back(sea);
    }
    auto out_shape = xa.shape();
    out_shape.back() = N;
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Hy4Nvfp4FewCuda>(
            default_stream(Device::gpu), scale_mode, num_segs, mode),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_few_scaled_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_few_scaled_cuda: unknown exception\n");
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_nvfp4_few_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    int32_t mode) {
  return mlx_hy4_nvfp4_few_scaled_cuda(
      x, w, scales, nullptr, nullptr, nullptr, mode);
}

extern "C" mlx_array* mlx_hy4_nvfp4_prefill_scaled_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    mlx_array* outer_scale_opt,
    mlx_array* seg_scales_opt,
    mlx_array* seg_ends_opt,
    int32_t mode) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_nvfp4_cuda;
    if (!x || !w || !scales || mode < 0 || mode > 2 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    if ((seg_scales_opt != nullptr) != (seg_ends_opt != nullptr)) {
      return nullptr;
    }
    if (outer_scale_opt != nullptr && seg_scales_opt != nullptr) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N = wa.shape(0);
    if (K < 64 || (K % 64) != 0 || N < 1 ||
        wa.shape(1) != K / 8 ||
        sa.shape(0) != N || sa.shape(1) != K / 16) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > INT32_MAX) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(6);
    inputs.push_back(xa);
    inputs.push_back(wa);
    inputs.push_back(sa);
    const bool has_swz = (swizzled_scales_opt != nullptr);
    if (has_swz) {
      const auto& swza = *reinterpret_cast<array*>(swizzled_scales_opt);
      auto [pad_n, pad_k16] = get_padded_scale_dims(N, K / 16);
      if (swza.dtype() != uint8 || swza.ndim() != 2 ||
          swza.shape(0) != pad_n || swza.shape(1) != pad_k16) {
        return nullptr;
      }
      inputs.push_back(swza);
    }
    int scale_mode = 0;
    int num_segs = 0;
    if (outer_scale_opt != nullptr) {
      const auto& osa = *reinterpret_cast<array*>(outer_scale_opt);
      if (osa.dtype() != float32 || osa.size() != 1) {
        return nullptr;
      }
      scale_mode = 1;
      inputs.push_back(osa);
    } else if (seg_scales_opt != nullptr) {
      const auto& ssa = *reinterpret_cast<array*>(seg_scales_opt);
      const auto& sea = *reinterpret_cast<array*>(seg_ends_opt);
      if (ssa.dtype() != float32 || ssa.ndim() != 1 ||
          sea.dtype() != int32 || sea.ndim() != 1 ||
          ssa.shape(0) < 1 || ssa.shape(0) > 16 ||
          sea.shape(0) != ssa.shape(0)) {
        return nullptr;
      }
      scale_mode = 2;
      num_segs = static_cast<int>(ssa.shape(0));
      inputs.push_back(ssa);
      inputs.push_back(sea);
    }
    auto out_shape = xa.shape();
    out_shape.back() = N;
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Hy4Nvfp4PrefillCuda>(
            default_stream(Device::gpu), mode, has_swz, scale_mode, num_segs),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_prefill_scaled_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_prefill_scaled_cuda: unknown exception\n");
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_nvfp4_prefill_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    int32_t mode) {
  return mlx_hy4_nvfp4_prefill_scaled_cuda(
      x, w, scales, swizzled_scales_opt, nullptr, nullptr, nullptr, mode);
}

extern "C" mlx_array* mlx_hy4_nvfp4_matmul_swiglu_stacked_cuda(
    mlx_array* x,
    mlx_array* gu_w,
    mlx_array* gu_s,
    mlx_array* outer_scales_opt,
    int32_t mode) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_nvfp4_cuda;
    if (!x || !gu_w || !gu_s || mode < 0 || mode > 2 ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(gu_w);
    const auto& sa = *reinterpret_cast<array*>(gu_s);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N2 = wa.shape(0);
    if (K < 64 || (K % 64) != 0 || N2 < 2 || (N2 & 1) != 0 ||
        wa.shape(1) != K / 8 ||
        sa.shape(0) != N2 || sa.shape(1) != K / 16) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > INT32_MAX) {
      return nullptr;
    }
    if (rows > 65535 &&
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(outer_scales_opt ? 4u : 3u);
    inputs.push_back(xa);
    inputs.push_back(wa);
    inputs.push_back(sa);
    const bool has_os = (outer_scales_opt != nullptr);
    if (has_os) {
      const auto& osa = *reinterpret_cast<array*>(outer_scales_opt);
      if (osa.dtype() != float32 || osa.size() != 2) {
        return nullptr;
      }
      inputs.push_back(osa);
    }
    auto out_shape = xa.shape();
    out_shape.back() = N2 / 2;
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Hy4Nvfp4SwiGluStackedCuda>(
            default_stream(Device::gpu), has_os, mode),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_matmul_swiglu_stacked_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_hy4_nvfp4_matmul_swiglu_stacked_cuda: unknown exception\n");
    return nullptr;
  }
}

extern "C" bool mlx_hy4_lm_head_scaled_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales_opt,
    mlx_array* outer_scale_opt,
    float softcap,
    int32_t weight_mode,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b) {
  if (out_a) {
    *out_a = nullptr;
  }
  if (out_b) {
    *out_b = nullptr;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_nvfp4_cuda;
    if (!x || !w || !out_a || (out_mode >= 1 && !out_b) ||
        weight_mode < 0 || weight_mode > 3 ||
        out_mode < 0 || out_mode > 2 ||
        !std::isfinite(softcap) ||
        default_device() != Device::gpu) {
      return false;
    }
    const bool has_os = (outer_scale_opt != nullptr);
    const bool has_cap = (softcap > 0.0f);
    if ((has_os || has_cap) && weight_mode != 0) {
      return false;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 || wa.ndim() != 2) {
      return false;
    }
    const int K = xa.shape(-1);
    const int V = wa.shape(0);
    if (K < 64 || (K % 64) != 0 || V < 1) {
      return false;
    }
    const int64_t rows64 = static_cast<int64_t>(xa.size()) / K;
    if (rows64 < 1 || rows64 > INT32_MAX) {
      return false;
    }
    const int M = static_cast<int>(rows64);

    if (weight_mode == 2 && cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }

    std::vector<array> inputs;
    inputs.reserve(4);
    inputs.push_back(xa);
    inputs.push_back(wa);

    if (weight_mode == 0) {
      if (!scales_opt) {
        return false;
      }
      const auto& sa = *reinterpret_cast<array*>(scales_opt);
      if (wa.dtype() != uint32 || wa.shape(1) != K / 8 ||
          sa.dtype() != uint8 || sa.ndim() != 2 ||
          sa.shape(0) != V || sa.shape(1) != K / 16) {
        return false;
      }
      inputs.push_back(sa);
      if (has_os) {
        const auto& osa = *reinterpret_cast<array*>(outer_scale_opt);
        if (osa.dtype() != float32 || osa.size() != 1) {
          return false;
        }
        inputs.push_back(osa);
      }
    } else if (weight_mode == 1) {
      if (!scales_opt) {
        return false;
      }
      const auto& sa = *reinterpret_cast<array*>(scales_opt);
      if (wa.dtype() != uint32 || wa.shape(1) != K / 4 ||
          sidecar_dtype_code(sa.dtype()) < 0 || sa.ndim() != 2 ||
          sa.shape(0) != V || sa.shape(1) != K / 32) {
        return false;
      }
      inputs.push_back(sa);
    } else if (weight_mode == 3) {
      if (!scales_opt) {
        return false;
      }
      const auto& sa = *reinterpret_cast<array*>(scales_opt);
      if (wa.dtype() != uint32 || wa.shape(1) != K / 4 ||
          sa.dtype() != uint8 || sa.ndim() != 2 ||
          sa.shape(0) != V || sa.shape(1) != K / 32) {
        return false;
      }
      inputs.push_back(sa);
    } else {
      if (scales_opt != nullptr || wa.dtype() != bfloat16 || wa.shape(1) != K) {
        return false;
      }
    }

    const float cap_val = has_cap ? softcap : 0.0f;
    if (out_mode == 0) {
      auto outputs = array::make_arrays(
          {Shape{M, V}}, {float32},
          std::make_shared<Hy4LmHeadCuda>(
              default_stream(Device::gpu), weight_mode, out_mode, has_os, cap_val),
          std::move(inputs));
      *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
      return true;
    }

    auto outputs = array::make_arrays(
        {Shape{M}, Shape{M}}, {int32, float32},
        std::make_shared<Hy4LmHeadCuda>(
            default_stream(Device::gpu), weight_mode, out_mode, has_os, cap_val),
        std::move(inputs));
    *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_b = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_lm_head_scaled_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "mlx_hy4_lm_head_scaled_cuda: unknown exception\n");
    return false;
  }
}

extern "C" bool mlx_hy4_lm_head_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales_opt,
    int32_t weight_mode,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b) {
  return mlx_hy4_lm_head_scaled_cuda(
      x, w, scales_opt, nullptr, 0.0f, weight_mode, out_mode, out_a, out_b);
}

extern "C" mlx_array* mlx_hy4_grouped_q8_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* gate_opt,
    int32_t n_heads,
    int32_t in_dim,
    int32_t out_dim) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_nvfp4_cuda;
    if (!x || !w || !scales || n_heads < 1 || n_heads > 65535 ||
        in_dim < 32 || (in_dim % 32) != 0 || out_dim < 1 ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 3 ||
        xa.shape(-2) != n_heads || xa.shape(-1) != in_dim) {
      return nullptr;
    }
    const int64_t denom = static_cast<int64_t>(n_heads) * in_dim;
    const int64_t rows64 = static_cast<int64_t>(xa.size()) / denom;
    if (rows64 < 1 || rows64 > INT32_MAX) {
      return nullptr;
    }
    const bool w_2d = (wa.ndim() == 2 &&
                       wa.shape(0) == static_cast<int64_t>(n_heads) * out_dim &&
                       wa.shape(1) == in_dim / 4);
    const bool w_3d = (wa.ndim() == 3 && wa.shape(0) == n_heads &&
                       wa.shape(1) == out_dim && wa.shape(2) == in_dim / 4);
    const bool s_2d = (sa.ndim() == 2 &&
                       sa.shape(0) == static_cast<int64_t>(n_heads) * out_dim &&
                       sa.shape(1) == in_dim / 32);
    const bool s_3d = (sa.ndim() == 3 && sa.shape(0) == n_heads &&
                       sa.shape(1) == out_dim && sa.shape(2) == in_dim / 32);
    if (wa.dtype() != uint32 || (!w_2d && !w_3d) ||
        sa.dtype() != float16 || (!s_2d && !s_3d)) {
      return nullptr;
    }

    const bool has_gate = (gate_opt != nullptr);
    std::vector<array> inputs;
    inputs.reserve(has_gate ? 4u : 3u);
    inputs.push_back(xa);
    inputs.push_back(wa);
    inputs.push_back(sa);
    if (has_gate) {
      const auto& ga = *reinterpret_cast<array*>(gate_opt);
      const int64_t expected_elems =
          rows64 * static_cast<int64_t>(n_heads) * out_dim;
      if (ga.dtype() != bfloat16 ||
          static_cast<int64_t>(ga.size()) != expected_elems) {
        return nullptr;
      }
      inputs.push_back(ga);
    }

    auto out_shape = xa.shape();
    out_shape.back() = out_dim;
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Hy4GroupedQ8Cuda>(
            default_stream(Device::gpu), n_heads, in_dim, out_dim, has_gate),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_grouped_q8_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_hy4_grouped_q8_cuda: unknown exception\n");
    return nullptr;
  }
}

#else

// ============================================================================
// Non-CUDA Stubs (macOS / CPU-only builds)
// ============================================================================

extern "C" void mlx_hy4_nvfp4_cuda_precompile_hot() {}

extern "C" mlx_array* mlx_hy4_nvfp4_swizzle_scales_cuda(mlx_array* scales) {
  (void)scales;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_nvfp4_few_scaled_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* outer_scale_opt,
    mlx_array* seg_scales_opt,
    mlx_array* seg_ends_opt,
    int32_t mode) {
  (void)x;
  (void)w;
  (void)scales;
  (void)outer_scale_opt;
  (void)seg_scales_opt;
  (void)seg_ends_opt;
  (void)mode;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_nvfp4_few_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    int32_t mode) {
  (void)x;
  (void)w;
  (void)scales;
  (void)mode;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_nvfp4_prefill_scaled_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    mlx_array* outer_scale_opt,
    mlx_array* seg_scales_opt,
    mlx_array* seg_ends_opt,
    int32_t mode) {
  (void)x;
  (void)w;
  (void)scales;
  (void)swizzled_scales_opt;
  (void)outer_scale_opt;
  (void)seg_scales_opt;
  (void)seg_ends_opt;
  (void)mode;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_nvfp4_prefill_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    int32_t mode) {
  (void)x;
  (void)w;
  (void)scales;
  (void)swizzled_scales_opt;
  (void)mode;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_nvfp4_matmul_swiglu_stacked_cuda(
    mlx_array* x,
    mlx_array* gu_w,
    mlx_array* gu_s,
    mlx_array* outer_scales_opt,
    int32_t mode) {
  (void)x;
  (void)gu_w;
  (void)gu_s;
  (void)outer_scales_opt;
  (void)mode;
  return nullptr;
}

extern "C" bool mlx_hy4_lm_head_scaled_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales_opt,
    mlx_array* outer_scale_opt,
    float softcap,
    int32_t weight_mode,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b) {
  (void)x;
  (void)w;
  (void)scales_opt;
  (void)outer_scale_opt;
  (void)softcap;
  (void)weight_mode;
  (void)out_mode;
  if (out_a) *out_a = nullptr;
  if (out_b) *out_b = nullptr;
  return false;
}

extern "C" bool mlx_hy4_lm_head_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales_opt,
    int32_t weight_mode,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b) {
  (void)x;
  (void)w;
  (void)scales_opt;
  (void)weight_mode;
  (void)out_mode;
  if (out_a) *out_a = nullptr;
  if (out_b) *out_b = nullptr;
  return false;
}

extern "C" mlx_array* mlx_hy4_grouped_q8_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* gate_opt,
    int32_t n_heads,
    int32_t in_dim,
    int32_t out_dim) {
  (void)x;
  (void)w;
  (void)scales;
  (void)gate_opt;
  (void)n_heads;
  (void)in_dim;
  (void)out_dim;
  return nullptr;
}

#endif  // MLX_NODE_CUDA_ENABLED
