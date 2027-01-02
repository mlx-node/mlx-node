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
#include "cuda/cuda_workspace_registry.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mlx::core::inkling2_moe_cuda {
namespace {

using namespace mlx_node::inkling2_cuda;

static const char inkling2_moe_few_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/inkling2_moe_few.cu.inc"
    ;

static const char inkling2_moe_prefill_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/inkling2_moe_prefill.cu.inc"
    ;

inline std::string_view moe_few_src() {
  return std::string_view(
      inkling2_moe_few_source, sizeof(inkling2_moe_few_source) - 1);
}

inline std::string_view moe_prefill_src() {
  return std::string_view(
      inkling2_moe_prefill_source, sizeof(inkling2_moe_prefill_source) - 1);
}

inline CUfunction moe_few_core_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_zero_u32",
      "inkling2_moe_router_plan_few<false>",
      "inkling2_moe_router_plan_few<true>",
      "inkling2_moe_combine_only_few<false>",
      "inkling2_moe_combine_only_few<true>",
      "inkling2_moe_combine_sconv_res_few<false, false, false>",
      "inkling2_moe_combine_sconv_res_few<false, false, true>",
      "inkling2_moe_combine_sconv_res_few<false, true, false>",
      "inkling2_moe_combine_sconv_res_few<false, true, true>",
      "inkling2_moe_combine_sconv_res_few<true, false, false>",
      "inkling2_moe_combine_sconv_res_few<true, false, true>",
      "inkling2_moe_combine_sconv_res_few<true, true, false>",
      "inkling2_moe_combine_sconv_res_few<true, true, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, false, false, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, false, false, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, false, true, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, false, true, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, true, false, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, true, false, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, true, true, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<false, true, true, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, false, false, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, false, false, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, false, true, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, false, true, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, true, false, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, true, false, true>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, true, true, false>",
      "inkling2_moe_combine_sconv_res_ragged_few<true, true, true, true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_few_core", moe_few_src(), kEntries, entry);
}

inline CUfunction moe_few_nvfp4_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_gate_up_situ_nvfp4_few<false, false>",
      "inkling2_moe_gate_up_situ_nvfp4_few<false, true>",
      "inkling2_moe_gate_up_situ_nvfp4_few<true, false>",
      "inkling2_moe_gate_up_situ_nvfp4_few<true, true>",
      "inkling2_moe_down_nvfp4_few<false>",
      "inkling2_moe_down_nvfp4_few<true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_few_nvfp4", moe_few_src(), kEntries, entry);
}

inline CUfunction moe_few_symq8_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_gate_up_situ_symq8_few<false, false>",
      "inkling2_moe_gate_up_situ_symq8_few<false, true>",
      "inkling2_moe_gate_up_situ_symq8_few<true, false>",
      "inkling2_moe_gate_up_situ_symq8_few<true, true>",
      "inkling2_moe_down_symq8_few<false>",
      "inkling2_moe_down_symq8_few<true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_few_symq8", moe_few_src(), kEntries, entry);
}

inline CUfunction moe_few_mxfp8_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_gate_up_situ_mxfp8_few<false, false>",
      "inkling2_moe_gate_up_situ_mxfp8_few<false, true>",
      "inkling2_moe_gate_up_situ_mxfp8_few<true, false>",
      "inkling2_moe_gate_up_situ_mxfp8_few<true, true>",
      "inkling2_moe_down_mxfp8_few<false>",
      "inkling2_moe_down_mxfp8_few<true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_few_mxfp8", moe_few_src(), kEntries, entry);
}

inline CUfunction moe_few_q5k_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_gate_up_situ_q5k_linear_few<false, false>",
      "inkling2_moe_gate_up_situ_q5k_linear_few<false, true>",
      "inkling2_moe_gate_up_situ_q5k_linear_few<true, false>",
      "inkling2_moe_gate_up_situ_q5k_linear_few<true, true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_few_q5k", moe_few_src(), kEntries, entry);
}

inline CUfunction moe_pre_core_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_prefill_router_gemm_tc",
      "inkling2_moe_prefill_topk",
      "inkling2_moe_prefill_route_sort_v2",
      "inkling2_moe_prefill_combine<false>",
      "inkling2_moe_prefill_combine<true>",
      "inkling2_moe_prefill_combine_sconv_res<false, false>",
      "inkling2_moe_prefill_combine_sconv_res<false, true>",
      "inkling2_moe_prefill_combine_sconv_res<true, false>",
      "inkling2_moe_prefill_combine_sconv_res<true, true>",
      "inkling2_moe_prefill_sconv_res<false, true>",
      "inkling2_moe_prefill_sconv_res<true, true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_pre_core", moe_prefill_src(), kEntries, entry);
}

inline CUfunction moe_pre_fp4_kernel(cu::Device& device, std::string_view entry) {
  // CRITICAL ARCH-GATE: ONLY bundle sm_120+ FP4 entries when cc_major >= 12!
  if (device.compute_capability_major() < 12) {
    return cu::jit_kernel(device, moe_prefill_src(), entry);
  }
  static const std::vector<const char*> kEntries = {
      "ink2_quant_bf16_to_nvfp4_cuda",
      "ink2_moe_fp4_gate_up_situ_cuda<128, false, false, false>",
      "ink2_moe_fp4_gate_up_situ_cuda<128, false, false, true>",
      "ink2_moe_fp4_gate_up_situ_cuda<128, true, false, false>",
      "ink2_moe_fp4_gate_up_situ_cuda<128, true, false, true>",
      "ink2_moe_fp4_gate_up_situ_cuda<32, false, true, false>",
      "ink2_moe_fp4_gate_up_situ_cuda<32, false, true, true>",
      "ink2_moe_fp4_gate_up_situ_cuda<32, true, true, false>",
      "ink2_moe_fp4_gate_up_situ_cuda<32, true, true, true>",
      "ink2_moe_fp4_down_cuda<128, false>",
      "ink2_moe_fp4_down_cuda<32, true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_pre_fp4", moe_prefill_src(), kEntries, entry);
}

inline CUfunction moe_pre_fp8_kernel(cu::Device& device, std::string_view entry) {
  // CRITICAL ARCH-GATE: ONLY bundle FP8 entries when cc >= 8.9!
  const int maj = device.compute_capability_major();
  const int min = device.compute_capability_minor();
  if (!(maj > 8 || (maj == 8 && min >= 9))) {
    return cu::jit_kernel(device, moe_prefill_src(), entry);
  }
  static const std::vector<const char*> kEntries = {
      "ink2_quant_bf16_to_fp8_g32_cuda",
      "ink2_moe_fp8_gate_up_situ_cuda<128, false, false, 0>",
      "ink2_moe_fp8_gate_up_situ_cuda<128, false, false, 2>",
      "ink2_moe_fp8_gate_up_situ_cuda<128, true, false, 0>",
      "ink2_moe_fp8_gate_up_situ_cuda<128, true, false, 2>",
      "ink2_moe_fp8_gate_up_situ_cuda<32, false, true, 0>",
      "ink2_moe_fp8_gate_up_situ_cuda<32, false, true, 2>",
      "ink2_moe_fp8_gate_up_situ_cuda<32, true, true, 0>",
      "ink2_moe_fp8_gate_up_situ_cuda<32, true, true, 2>",
      "ink2_moe_fp8_down_cuda<128, false>",
      "ink2_moe_fp8_down_cuda<32, true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_pre_fp8", moe_prefill_src(), kEntries, entry);
}

inline CUfunction moe_pre_i8_kernel(cu::Device& device, std::string_view entry) {
  if (device.compute_capability_major() < 8) {
    return cu::jit_kernel(device, moe_prefill_src(), entry);
  }
  static const std::vector<const char*> kEntries = {
      "ink2_quant_bf16_to_i8_g32_cuda",
      "ink2_moe_i8_gate_up_situ_cuda<1, 128, false, false, 0>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 128, false, false, 1>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 128, true, false, 0>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 128, true, false, 1>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 32, false, true, 0>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 32, false, true, 1>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 32, true, true, 0>",
      "ink2_moe_i8_gate_up_situ_cuda<1, 32, true, true, 1>",
      "ink2_moe_i8_down_cuda<1, 128, false>",
      "ink2_moe_i8_down_cuda<1, 32, true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_pre_i8", moe_prefill_src(), kEntries, entry);
}

inline CUfunction moe_pre_q5k_kernel(cu::Device& device, std::string_view entry) {
  static const std::vector<const char*> kEntries = {
      "inkling2_moe_prefill_route_sort",
      "inkling2_moe_prefill_quantize_x_q5k",
      "inkling2_moe_prefill_gate_up_situ_q5k_bm32<false>",
      "inkling2_moe_prefill_gate_up_situ_q5k_bm32<true>",
  };
  return ink2_jit_bundled_kernel(
      device, "moe_pre_q5k", moe_prefill_src(), kEntries, entry);
}

// Best-effort SMEM/L1 carveout hint (100% = 100 KB SMEM on Blackwell sm_121a
// so 2 CTAs/SM x 38-42.5 KB SMEM fit for BM=128 persistent MoE kernels).
void ensure_smem_carveout(CUfunction fn, int carveout_pct) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> configured;
  std::lock_guard<std::mutex> lock(mu);
  auto it = configured.find(fn);
  if (it != configured.end() && it->second == carveout_pct) {
    return;
  }
  (void)cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  configured[fn] = carveout_pct;
}

int moe_sm_count(int dev_ordinal) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev_ordinal);
  if (it != cache.end()) {
    return it->second;
  }
  int sms = 48;
  CUdevice dev = 0;
  if (cuDeviceGet(&dev, dev_ordinal) == CUDA_SUCCESS) {
    int val = 0;
    if (cuDeviceGetAttribute(
            &val, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS &&
        val > 0) {
      sms = val;
    }
  }
  cache[dev_ordinal] = sms;
  return sms;
}

// Compute 1 exact full resident wave (active_blocks_per_sm * num_sms) for
// persistent MoE GEMM kernels. Must be called AFTER ensure_smem_carveout!
int moe_persistent_ctas(
    CUfunction fn, int block_size, int dev_ordinal, int max_units) {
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
        active_per_sm = (block_size >= 256) ? 2 : 4;
      }
      active_cache[fn] = active_per_sm;
    }
  }
  const int num_sms = moe_sm_count(dev_ordinal);
  const int target = active_per_sm * num_sms;
  return std::max(1, std::min(max_units, target));
}

inline int nonq5k_mode_index(int mode) {
  switch (mode) {
    case 0: return 0; // NVFP4
    case 1: return 1; // SymQ8
    case 2: return 2; // AffineQ8
    case 4: return 3; // MXFP8
    default: return -1;
  }
}

inline bool check_expert_bank(
    const array& a, Dtype expected_dt, int rows_per_exp, int expected_cols) {
  if (a.dtype() != expected_dt) return false;
  if (a.ndim() == 3) {
    return a.shape(0) == kNumExperts && a.shape(1) == rows_per_exp &&
        a.shape(2) == expected_cols;
  }
  if (a.ndim() == 2) {
    return a.shape(0) == kNumExperts * rows_per_exp &&
        a.shape(1) == expected_cols;
  }
  return false;
}

inline bool is_f16_or_bf16(Dtype dt) {
  return dt == float16 || dt == bfloat16;
}

inline bool exact_moe_enabled() {
#ifdef _WIN32
  char buf[16] = {};
  const DWORD n = GetEnvironmentVariableA(
      "MLX_INKLING2_EXACT_MOE", buf, static_cast<DWORD>(sizeof(buf)));
  if (n == 0) return false;
  if (n >= sizeof(buf)) {
    std::vector<char> big(n);
    const DWORD n2 = GetEnvironmentVariableA("MLX_INKLING2_EXACT_MOE", big.data(), n);
    return n2 > 0 && big[0] != '\0' && big[0] != '0';
  }
  return buf[0] != '\0' && buf[0] != '0';
#else
  const char* v = std::getenv("MLX_INKLING2_EXACT_MOE");
  return v != nullptr && v[0] != '\0' && v[0] != '0';
#endif
}

inline array alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

// Persistent bucketed per-(device, stream) workspace for Inkling2MoeCuda prefill.
// Eliminates per-layer cu::malloc_async churn (~6 GB/chunk across 24 layers);
// generation-gated stream completion handler returns all buffers to MLX's
// buffer_cache_ once the stream finishes queued layers.
struct Inkling2MoePrefillWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  int cap_m = 0;
  int cap_tiles = 0;

  // Core buffers (allocated at bucketed M_cap)
  std::optional<array> logits;
  std::optional<array> expert_ids;
  std::optional<array> gamma;
  std::optional<array> sorted_pairs;
  std::optional<array> inv_perm;
  std::optional<array> tile_expert;
  std::optional<array> tile_begin;
  std::optional<array> tile_end;
  std::optional<array> num_tiles;
  std::optional<array> down_out;

  // Optional output scratch (lazily allocated only for tree-taps post_conv)
  std::optional<array> moe_out;

  // Optional format-specific scratch (lazily allocated on demand, retired on grow/idle)
  std::optional<array> mid_bf16;
  std::optional<array> mid_q_fp4;
  std::optional<array> mid_s_fp4;
  std::optional<array> mid_inv_g;
  std::optional<array> mid_q_8;
  std::optional<array> mid_sc_32;
  std::optional<array> mid_sum_32;
  std::optional<array> xq_fp4;
  std::optional<array> xs_fp4;
  std::optional<array> x_inv_g;
  std::optional<array> xq_8;
  std::optional<array> x_sc_32;
  std::optional<array> x_aux_32;

  void reset_locked() {
    logits.reset();
    expert_ids.reset();
    gamma.reset();
    sorted_pairs.reset();
    inv_perm.reset();
    tile_expert.reset();
    tile_begin.reset();
    tile_end.reset();
    num_tiles.reset();
    down_out.reset();
    moe_out.reset();
    mid_bf16.reset();
    mid_q_fp4.reset();
    mid_s_fp4.reset();
    mid_inv_g.reset();
    mid_q_8.reset();
    mid_sc_32.reset();
    mid_sum_32.reset();
    xq_fp4.reset();
    xs_fp4.reset();
    x_inv_g.reset();
    xq_8.reset();
    x_sc_32.reset();
    x_aux_32.reset();
    cap_m = 0;
    cap_tiles = 0;
  }

  void ensure_locked(
      int M, int max_tiles,
      bool need_moe_out,
      bool need_mid_bf16,
      bool need_mid_fp4,
      bool need_mid_inv_g,
      bool need_mid_8,
      bool need_mid_sum,
      bool need_x_fp4,
      bool need_x_8,
      bool need_x_aux,
      cu::CommandEncoder& encoder) {
    const bool grow = (M > cap_m || max_tiles > cap_tiles ||
                       !logits || !expert_ids || !gamma || !sorted_pairs ||
                       !inv_perm || !tile_expert || !tile_begin || !tile_end ||
                       !num_tiles || !down_out);
    const bool alloc_moe_out = need_moe_out && (grow || !moe_out);
    const bool alloc_mid_bf16 = need_mid_bf16 && (grow || !mid_bf16);
    const bool alloc_mid_fp4 =
        need_mid_fp4 && (grow || !mid_q_fp4 || !mid_s_fp4);
    const bool alloc_mid_inv_g = need_mid_inv_g && (grow || !mid_inv_g);
    const bool alloc_mid_8 = need_mid_8 && (grow || !mid_q_8 || !mid_sc_32);
    const bool alloc_mid_sum = need_mid_sum && (grow || !mid_sum_32);
    const bool alloc_x_fp4 =
        need_x_fp4 && (grow || !xq_fp4 || !xs_fp4 || !x_inv_g);
    const bool alloc_x_8 = need_x_8 && (grow || !xq_8 || !x_sc_32);
    const bool alloc_x_aux = need_x_aux && (grow || !x_aux_32);
    if (!grow && !alloc_moe_out && !alloc_mid_bf16 && !alloc_mid_fp4 &&
        !alloc_mid_inv_g && !alloc_mid_8 && !alloc_mid_sum && !alloc_x_fp4 &&
        !alloc_x_8 && !alloc_x_aux) {
      return;
    }

    // Bucket M to 256-token multiples (2048 pairs) so chunk variations avoid churn.
    const int bm = grow
        ? std::max(cap_m, std::max(256, ((M + 255) / 256) * 256))
        : cap_m;
    const int bp = bm * kTopK;
    const int bt = grow
        ? std::max(cap_tiles, std::max(max_tiles, (bp + 31) / 32 + kNumExperts))
        : cap_tiles;

    // Allocate all replacement buffers into local temporaries first so any OOM
    // leaves the existing workspace intact.
    std::optional<array> next_logits, next_expert_ids, next_gamma;
    std::optional<array> next_sorted_pairs, next_inv_perm;
    std::optional<array> next_tile_expert, next_tile_begin, next_tile_end;
    std::optional<array> next_num_tiles, next_down_out;
    std::optional<array> next_moe_out, next_mid_bf16;
    std::optional<array> next_mid_q_fp4, next_mid_s_fp4, next_mid_inv_g;
    std::optional<array> next_mid_q_8, next_mid_sc_32, next_mid_sum_32;
    std::optional<array> next_xq_fp4, next_xs_fp4, next_x_inv_g;
    std::optional<array> next_xq_8, next_x_sc_32, next_x_aux_32;

    if (grow) {
      next_logits = alloc_persistent({bm, kNumExperts}, float32, encoder);
      next_expert_ids = alloc_persistent({bp}, int32, encoder);
      next_gamma = alloc_persistent({bp}, float32, encoder);
      next_sorted_pairs = alloc_persistent({bp}, int32, encoder);
      next_inv_perm = alloc_persistent({bp}, int32, encoder);
      next_tile_expert = alloc_persistent({bt}, int32, encoder);
      next_tile_begin = alloc_persistent({bt}, int32, encoder);
      next_tile_end = alloc_persistent({bt}, int32, encoder);
      next_num_tiles = alloc_persistent({2}, int32, encoder);
      next_down_out = alloc_persistent({bp, kHidden}, bfloat16, encoder);
    }
    if (alloc_moe_out) {
      next_moe_out = alloc_persistent({bm, kHidden}, bfloat16, encoder);
    }
    if (alloc_mid_bf16) {
      next_mid_bf16 = alloc_persistent({bp, kInter}, bfloat16, encoder);
    }
    if (alloc_mid_fp4) {
      next_mid_q_fp4 = alloc_persistent({bp, kInter / 8}, uint32, encoder);
      next_mid_s_fp4 = alloc_persistent({bp, kInter / 16}, uint8, encoder);
    }
    if (alloc_mid_inv_g) {
      next_mid_inv_g = alloc_persistent({bp}, float32, encoder);
    }
    if (alloc_mid_8) {
      next_mid_q_8 = alloc_persistent({bp, kInter}, uint8, encoder);
      next_mid_sc_32 = alloc_persistent({bp, kInter / 32}, float32, encoder);
    }
    if (alloc_mid_sum) {
      next_mid_sum_32 = alloc_persistent({bp, kInter / 32}, float32, encoder);
    }
    if (alloc_x_fp4) {
      next_xq_fp4 = alloc_persistent({bm, kHidden / 8}, uint32, encoder);
      next_xs_fp4 = alloc_persistent({bm, kHidden / 16}, uint8, encoder);
      next_x_inv_g = alloc_persistent({bm}, float32, encoder);
    }
    if (alloc_x_8) {
      next_xq_8 = alloc_persistent({bm, kHidden}, uint8, encoder);
      next_x_sc_32 = alloc_persistent({bm, kHidden / 32}, float32, encoder);
    }
    if (alloc_x_aux) {
      next_x_aux_32 = alloc_persistent({bm, kHidden / 32}, float32, encoder);
    }

    // Atomically publish new buffers + capacities, then retire replaced ones
    // through encoder completion.
    std::optional<array> old_bufs[24];
    size_t n_old = 0;
    auto stage_retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow) {
      stage_retire(logits);
      stage_retire(expert_ids);
      stage_retire(gamma);
      stage_retire(sorted_pairs);
      stage_retire(inv_perm);
      stage_retire(tile_expert);
      stage_retire(tile_begin);
      stage_retire(tile_end);
      stage_retire(num_tiles);
      stage_retire(down_out);
      stage_retire(moe_out);
      stage_retire(mid_bf16);
      stage_retire(mid_q_fp4);
      stage_retire(mid_s_fp4);
      stage_retire(mid_inv_g);
      stage_retire(mid_q_8);
      stage_retire(mid_sc_32);
      stage_retire(mid_sum_32);
      stage_retire(xq_fp4);
      stage_retire(xs_fp4);
      stage_retire(x_inv_g);
      stage_retire(xq_8);
      stage_retire(x_sc_32);
      stage_retire(x_aux_32);

      logits = std::move(next_logits);
      expert_ids = std::move(next_expert_ids);
      gamma = std::move(next_gamma);
      sorted_pairs = std::move(next_sorted_pairs);
      inv_perm = std::move(next_inv_perm);
      tile_expert = std::move(next_tile_expert);
      tile_begin = std::move(next_tile_begin);
      tile_end = std::move(next_tile_end);
      num_tiles = std::move(next_num_tiles);
      down_out = std::move(next_down_out);
      cap_m = bm;
      cap_tiles = bt;
    }
    if (alloc_moe_out) {
      stage_retire(moe_out);
      moe_out = std::move(next_moe_out);
    }
    if (alloc_mid_bf16) {
      stage_retire(mid_bf16);
      mid_bf16 = std::move(next_mid_bf16);
    }
    if (alloc_mid_fp4) {
      stage_retire(mid_q_fp4);
      stage_retire(mid_s_fp4);
      mid_q_fp4 = std::move(next_mid_q_fp4);
      mid_s_fp4 = std::move(next_mid_s_fp4);
    }
    if (alloc_mid_inv_g) {
      stage_retire(mid_inv_g);
      mid_inv_g = std::move(next_mid_inv_g);
    }
    if (alloc_mid_8) {
      stage_retire(mid_q_8);
      stage_retire(mid_sc_32);
      mid_q_8 = std::move(next_mid_q_8);
      mid_sc_32 = std::move(next_mid_sc_32);
    }
    if (alloc_mid_sum) {
      stage_retire(mid_sum_32);
      mid_sum_32 = std::move(next_mid_sum_32);
    }
    if (alloc_x_fp4) {
      stage_retire(xq_fp4);
      stage_retire(xs_fp4);
      stage_retire(x_inv_g);
      xq_fp4 = std::move(next_xq_fp4);
      xs_fp4 = std::move(next_xs_fp4);
      x_inv_g = std::move(next_x_inv_g);
    }
    if (alloc_x_8) {
      stage_retire(xq_8);
      stage_retire(x_sc_32);
      xq_8 = std::move(next_xq_8);
      x_sc_32 = std::move(next_x_sc_32);
    }
    if (alloc_x_aux) {
      stage_retire(x_aux_32);
      x_aux_32 = std::move(next_x_aux_32);
    }
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }
};

inline Inkling2MoePrefillWorkspace& get_prefill_workspace(
    int dev, int stream_idx) {
  static std::mutex map_mu;
  static auto* map =
      new std::unordered_map<uint64_t, Inkling2MoePrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Inkling2MoePrefillWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(map_mu);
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
  std::lock_guard<std::mutex> lk(map_mu);
  return map->try_emplace(key).first->second;
}

struct Inkling2MoeConfig {
  int gu_mode;
  int dn_mode;
  bool gu_interleaved;
  float route_scale;
  bool has_router_bias;
  bool has_gu_biases;
  bool has_gu_outer_scale;
  bool has_dn_biases;
  bool has_dn_outer_scale;
  bool has_post_conv;
  bool has_residual;
  bool has_taps;
  bool update_hist;
  bool emit_hist;
  bool emit_pre_conv;
  bool is_ragged;
  uint32_t num_seqs;
  bool packed_hist;
  bool has_tree;

  bool operator==(const Inkling2MoeConfig& o) const noexcept {
    return gu_mode == o.gu_mode && dn_mode == o.dn_mode &&
        gu_interleaved == o.gu_interleaved && route_scale == o.route_scale &&
        has_router_bias == o.has_router_bias &&
        has_gu_biases == o.has_gu_biases &&
        has_gu_outer_scale == o.has_gu_outer_scale &&
        has_dn_biases == o.has_dn_biases &&
        has_dn_outer_scale == o.has_dn_outer_scale &&
        has_post_conv == o.has_post_conv && has_residual == o.has_residual &&
        has_taps == o.has_taps && update_hist == o.update_hist &&
        emit_hist == o.emit_hist && emit_pre_conv == o.emit_pre_conv &&
        is_ragged == o.is_ragged && num_seqs == o.num_seqs &&
        packed_hist == o.packed_hist && has_tree == o.has_tree;
  }
};

struct UnpackedInputs {
  array x;
  array router_w;
  array gu_w;
  array gu_scales;
  array dn_w;
  array dn_scales;
  std::optional<array> router_bias;
  std::optional<array> gu_biases;
  std::optional<array> gu_outer_scale;
  std::optional<array> dn_biases;
  std::optional<array> dn_outer_scale;
  std::optional<array> post_conv_w;
  std::optional<array> hist_in;
  std::vector<array> ragged_hists;
  std::optional<array> cu_seqlens;
  std::optional<array> tree_rows;
  std::optional<array> residual;
  std::optional<array> conv_taps;
};

class Inkling2MoeCuda final : public Primitive {
 public:
  Inkling2MoeCuda(Stream stream, Inkling2MoeConfig cfg)
      : Primitive(stream), cfg_(cfg) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2MoeCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    size_t idx = 0;
    UnpackedInputs in{
        cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder),
        cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder),
        cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder),
        cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder),
        cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder),
        cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder),
    };
    if (cfg_.has_router_bias) {
      in.router_bias =
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    }
    if (cfg_.has_gu_biases) {
      in.gu_biases =
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    }
    if (cfg_.has_gu_outer_scale) {
      in.gu_outer_scale =
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    }
    if (cfg_.has_dn_biases) {
      in.dn_biases =
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    }
    if (cfg_.has_dn_outer_scale) {
      in.dn_outer_scale =
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    }
    if (cfg_.has_post_conv) {
      in.post_conv_w =
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
      if (cfg_.is_ragged) {
        const uint32_t h_count = cfg_.packed_hist ? 1u : cfg_.num_seqs;
        in.ragged_hists.reserve(h_count);
        for (uint32_t i = 0; i < h_count; ++i) {
          in.ragged_hists.push_back(
              cu::ensure_row_contiguous_aligned<2>(inputs[idx++], stream(), encoder));
        }
        if (cfg_.num_seqs > 1u) {
          in.cu_seqlens =
              cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
        }
        if (cfg_.has_tree) {
          in.tree_rows =
              cu::ensure_row_contiguous_aligned<8>(inputs[idx++], stream(), encoder);
        }
      } else {
        in.hist_in =
            cu::ensure_row_contiguous_aligned<2>(inputs[idx++], stream(), encoder);
      }
    }
    if (cfg_.has_residual) {
      in.residual =
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    }
    if (cfg_.has_taps) {
      in.conv_taps =
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    }

    const int M = static_cast<int>(in.x.size() / kHidden);
    if (M < 1 || M > 65535 || (cfg_.is_ragged && M > 32)) {
      throw std::invalid_argument("Inkling2MoeCuda: unsupported M");
    }

    size_t out_idx = 0;
    array& out_y = outputs[out_idx++];
    out_y.set_data(cu::malloc_async(out_y.nbytes(), encoder));
    array* out_hist = nullptr;
    if (cfg_.emit_hist) {
      out_hist = &outputs[out_idx++];
      out_hist->set_data(cu::malloc_async(out_hist->nbytes(), encoder));
    }
    array* out_pre_conv = nullptr;
    if (cfg_.emit_pre_conv) {
      out_pre_conv = &outputs[out_idx++];
      out_pre_conv->set_data(cu::malloc_async(out_pre_conv->nbytes(), encoder));
    }

    if (M <= 32) {
      eval_few(in, M, out_y, out_hist, out_pre_conv, encoder);
    } else {
      eval_prefill(in, M, out_y, out_hist, out_pre_conv, encoder);
    }
  }

  DEFINE_NAME(Inkling2MoeCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Inkling2MoeCuda*>(&other);
    return rhs && (cfg_ == rhs->cfg_);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    std::vector<Shape> shapes{inputs[0].shape()};
    if (cfg_.emit_hist) {
      if (cfg_.is_ragged && (cfg_.num_seqs > 1u || cfg_.packed_hist)) {
        shapes.push_back(Shape{static_cast<int>(cfg_.num_seqs), 3, kHidden});
      } else {
        shapes.push_back(Shape{3, kHidden});
      }
    }
    if (cfg_.emit_pre_conv) {
      const int m = static_cast<int>(inputs[0].size() / kHidden);
      shapes.push_back(Shape{m, kHidden});
    }
    return shapes;
  }

 private:
  void eval_few(
      const UnpackedInputs& in, int M, array& out_y, array* out_hist,
      array* out_pre_conv, cu::CommandEncoder& encoder) {
    const int P = M * kTopK;
    const int max_unique = std::min(P, kNumExperts);
    const bool is_q5k = (cfg_.gu_mode == 3);
    // Default to unified Tensor Core MMA across M in 1..=32 (m_bucket 1 for M<=8, 2 for M<=32)
    // so M=1 AR and M=2..=32 speculative verification share 0-ULP batch-invariant reduction order.
    static const bool force_gemv_m2 = [] {
      const char* v = std::getenv("MLX_INKLING2_MOE_GEMV");
      return v && v[0] == '1';
    }();
    const int m_bucket = (force_gemv_m2 && M <= 2) ? 0 : (M <= 8 ? 1 : 2);
    const bool allow_hi = (M > 8);
    const int gu_sb_bf16 = (in.gu_scales.dtype() == bfloat16) ? 1 : 0;
    const int dn_sb_bf16 = (in.dn_scales.dtype() == bfloat16) ? 1 : 0;

    auto align256 = [](size_t n) -> size_t {
      return (n + 255u) & ~size_t{255u};
    };
    size_t slab_bytes = 0;
    auto suballoc = [&](size_t bytes) -> size_t {
      const size_t off = slab_bytes;
      slab_bytes += align256(bytes);
      return off;
    };
    const size_t off_logits =
        suballoc(static_cast<size_t>(kNumExperts) * 32u * sizeof(float));
    const size_t off_gamma =
        suballoc(static_cast<size_t>(P) * sizeof(float));
    const size_t off_unique_experts =
        suballoc(static_cast<size_t>(max_unique) * sizeof(int32_t));
    const size_t off_bucket_offsets =
        suballoc(static_cast<size_t>(max_unique + 1) * sizeof(int32_t));
    const size_t off_pair_indices =
        suballoc(static_cast<size_t>(P) * sizeof(int32_t));
    const size_t off_num_unique = suballoc(sizeof(int32_t));
    // Isolated 256B cache line inside VRAM slab for GPU-wide arrival counter.
    const size_t off_arrive_counter = suballoc(16u * sizeof(uint32_t));
    const size_t off_mid =
        suballoc(static_cast<size_t>(P) * static_cast<size_t>(kInter) * sizeof(uint16_t));
    const size_t off_down_pairs =
        suballoc(static_cast<size_t>(P) * static_cast<size_t>(kHidden) * sizeof(uint16_t));
    size_t off_xq = 0, off_x_scales = 0, off_x_sums = 0;
    if (is_q5k) {
      off_xq = suballoc(static_cast<size_t>(M) * static_cast<size_t>(kHidden));
      off_x_scales = suballoc(
          static_cast<size_t>(M) * static_cast<size_t>(kHidden / 32) * sizeof(float));
      off_x_sums = suballoc(
          static_cast<size_t>(M) * static_cast<size_t>(kHidden / 32) * sizeof(float));
    }

    // Coalesce all per-layer scratch buffers into one 256B-aligned VRAM slab
    // (cuts 8-11 cu::malloc_async calls/layer = 384-528 allocs/cycle).
    // Tracking `scratch` across Stages 1A->1B->2->3->4 serializes them cleanly
    // inside CUDA Graphs with zero intra-graph hazards.
    array scratch = alloc_temp({static_cast<int>(slab_bytes)}, uint8, encoder);
    const CUdeviceptr scratch_base =
        reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(scratch));
    const CUdeviceptr logits_ptr = scratch_base + off_logits;
    const CUdeviceptr gamma_ptr = scratch_base + off_gamma;
    const CUdeviceptr unique_experts_ptr = scratch_base + off_unique_experts;
    const CUdeviceptr bucket_offsets_ptr = scratch_base + off_bucket_offsets;
    const CUdeviceptr pair_indices_ptr = scratch_base + off_pair_indices;
    const CUdeviceptr num_unique_ptr = scratch_base + off_num_unique;
    const CUdeviceptr arrive_counter_ptr = scratch_base + off_arrive_counter;
    const CUdeviceptr mid_ptr = scratch_base + off_mid;
    const CUdeviceptr down_pairs_ptr = scratch_base + off_down_pairs;
    const CUdeviceptr xq_ptr = is_q5k ? (scratch_base + off_xq) : 0;
    const CUdeviceptr x_scales_ptr = is_q5k ? (scratch_base + off_x_scales) : 0;
    const CUdeviceptr x_sums_ptr = is_q5k ? (scratch_base + off_x_sums) : 0;

    // 1A. Zero CTA arrival counter (no inputs -> scheduled off critical path in CUDA graphs).
    {
      encoder.set_output_array(scratch);
      auto k_zero =
          moe_few_core_kernel(encoder.device(), "inkling2_moe_zero_u32");
      cu::KernelArgs args;
      args.append<CUdeviceptr>(arrive_counter_ptr);
      encoder.add_kernel_node_raw(
          k_zero, dim3(1, 1, 1), dim3(1, 1, 1), {}, 0, args.args());
    }

    // 1B. Fused Exact-FP32 Router GEMV + Top-8 Routing + Grouping (+ Q8_1 X quant for Q5_K)
    {
      encoder.set_input_array(in.x);
      encoder.set_input_array(in.router_w);
      if (in.router_bias) encoder.set_input_array(*in.router_bias);
      if (in.dn_outer_scale) encoder.set_input_array(*in.dn_outer_scale);
      // set_output_array(scratch) adds the dependency edge from k_zero above.
      encoder.set_output_array(scratch);
      auto k_rp = moe_few_core_kernel(
          encoder.device(),
          is_q5k ? "inkling2_moe_router_plan_few<true>"
                 : "inkling2_moe_router_plan_few<false>");
      cu::KernelArgs args;
      args.append(in.x);
      args.append(in.router_w);
      if (in.router_bias) args.append(*in.router_bias);
      else args.append<CUdeviceptr>(0);
      if (in.dn_outer_scale) args.append(*in.dn_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(logits_ptr);
      args.append<CUdeviceptr>(gamma_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(arrive_counter_ptr);
      args.append<CUdeviceptr>(xq_ptr);
      args.append<CUdeviceptr>(x_scales_ptr);
      args.append<CUdeviceptr>(x_sums_ptr);
      args.append<int32_t>(M);
      args.append<float>(cfg_.route_scale);
      encoder.add_kernel_node_raw(
          k_rp, dim3(kNumExperts, 1, 1), dim3(288, 1, 1), {}, 0, args.args());
    }

    // 2. Hybrid Grouped Gate + Up + SiTU(4, 25) -> mid[P, 1152]
    if (is_q5k && m_bucket > 0) {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      encoder.set_input_array(*in.gu_biases);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kQ5kLinEntries[2][2] = {
          {"inkling2_moe_gate_up_situ_q5k_linear_few<false, false>",
           "inkling2_moe_gate_up_situ_q5k_linear_few<false, true>"},
          {"inkling2_moe_gate_up_situ_q5k_linear_few<true, false>",
           "inkling2_moe_gate_up_situ_q5k_linear_few<true, true>"},
      };
      auto k_gu = moe_few_q5k_kernel(
          encoder.device(),
          kQ5kLinEntries[cfg_.gu_interleaved ? 1 : 0][allow_hi ? 1 : 0]);
      ensure_smem_carveout(k_gu, 50);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      args.append(*in.gu_biases);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(xq_ptr);
      args.append<CUdeviceptr>(x_scales_ptr);
      args.append<CUdeviceptr>(x_sums_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(mid_ptr);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 16, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else if (is_q5k) {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      encoder.set_input_array(*in.gu_biases);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kQ5kGuEntries[2][3] = {
          {"inkling2_moe_gate_up_situ_q5k_few<false, 0>",
           "inkling2_moe_gate_up_situ_q5k_few<false, 1>",
           "inkling2_moe_gate_up_situ_q5k_few<false, 2>"},
          {"inkling2_moe_gate_up_situ_q5k_few<true, 0>",
           "inkling2_moe_gate_up_situ_q5k_few<true, 1>",
           "inkling2_moe_gate_up_situ_q5k_few<true, 2>"},
      };
      auto k_gu = moe_few_q5k_kernel(
          encoder.device(),
          kQ5kGuEntries[cfg_.gu_interleaved ? 1 : 0][m_bucket]);
      ensure_smem_carveout(k_gu, 50);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      args.append(*in.gu_biases);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(xq_ptr);
      args.append<CUdeviceptr>(x_scales_ptr);
      args.append<CUdeviceptr>(x_sums_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(mid_ptr);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 16, max_unique, 1), dim3(32, 4, 1), {}, 0, args.args());
    } else if (cfg_.gu_mode == 0 && m_bucket > 0) {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(in.x);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kNvfp4GuEntries[2][2] = {
          {"inkling2_moe_gate_up_situ_nvfp4_few<false, false>",
           "inkling2_moe_gate_up_situ_nvfp4_few<false, true>"},
          {"inkling2_moe_gate_up_situ_nvfp4_few<true, false>",
           "inkling2_moe_gate_up_situ_nvfp4_few<true, true>"},
      };
      auto k_gu = moe_few_nvfp4_kernel(
          encoder.device(),
          kNvfp4GuEntries[cfg_.gu_interleaved ? 1 : 0][allow_hi ? 1 : 0]);
      ensure_smem_carveout(k_gu, 50);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(in.x);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(mid_ptr);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 16, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else if (cfg_.gu_mode == 1 && m_bucket > 0) {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(in.x);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kSymQ8GuEntries[2][2] = {
          {"inkling2_moe_gate_up_situ_symq8_few<false, false>",
           "inkling2_moe_gate_up_situ_symq8_few<false, true>"},
          {"inkling2_moe_gate_up_situ_symq8_few<true, false>",
           "inkling2_moe_gate_up_situ_symq8_few<true, true>"},
      };
      auto k_gu = moe_few_symq8_kernel(
          encoder.device(),
          kSymQ8GuEntries[cfg_.gu_interleaved ? 1 : 0][allow_hi ? 1 : 0]);
      ensure_smem_carveout(k_gu, 50);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(in.x);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(mid_ptr);
      args.append<int32_t>(gu_sb_bf16);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 16, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else if (cfg_.gu_mode == 4 && m_bucket > 0) {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(in.x);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kMxfp8GuEntries[2][2] = {
          {"inkling2_moe_gate_up_situ_mxfp8_few<false, false>",
           "inkling2_moe_gate_up_situ_mxfp8_few<false, true>"},
          {"inkling2_moe_gate_up_situ_mxfp8_few<true, false>",
           "inkling2_moe_gate_up_situ_mxfp8_few<true, true>"},
      };
      auto k_gu = moe_few_mxfp8_kernel(
          encoder.device(),
          kMxfp8GuEntries[cfg_.gu_interleaved ? 1 : 0][allow_hi ? 1 : 0]);
      ensure_smem_carveout(k_gu, 50);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(in.x);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(mid_ptr);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 16, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      if (in.gu_biases) encoder.set_input_array(*in.gu_biases);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(in.x);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kGuEntries[4][2][3] = {
          {{"inkling2_moe_gate_up_situ_few<0, false, 0>",
            "inkling2_moe_gate_up_situ_few<0, false, 1>",
            "inkling2_moe_gate_up_situ_few<0, false, 2>"},
           {"inkling2_moe_gate_up_situ_few<0, true, 0>",
            "inkling2_moe_gate_up_situ_few<0, true, 1>",
            "inkling2_moe_gate_up_situ_few<0, true, 2>"}},
          {{"inkling2_moe_gate_up_situ_few<1, false, 0>",
            "inkling2_moe_gate_up_situ_few<1, false, 1>",
            "inkling2_moe_gate_up_situ_few<1, false, 2>"},
           {"inkling2_moe_gate_up_situ_few<1, true, 0>",
            "inkling2_moe_gate_up_situ_few<1, true, 1>",
            "inkling2_moe_gate_up_situ_few<1, true, 2>"}},
          {{"inkling2_moe_gate_up_situ_few<2, false, 0>",
            "inkling2_moe_gate_up_situ_few<2, false, 1>",
            "inkling2_moe_gate_up_situ_few<2, false, 2>"},
           {"inkling2_moe_gate_up_situ_few<2, true, 0>",
            "inkling2_moe_gate_up_situ_few<2, true, 1>",
            "inkling2_moe_gate_up_situ_few<2, true, 2>"}},
          {{"inkling2_moe_gate_up_situ_few<4, false, 0>",
            "inkling2_moe_gate_up_situ_few<4, false, 1>",
            "inkling2_moe_gate_up_situ_few<4, false, 2>"},
           {"inkling2_moe_gate_up_situ_few<4, true, 0>",
            "inkling2_moe_gate_up_situ_few<4, true, 1>",
            "inkling2_moe_gate_up_situ_few<4, true, 2>"}},
      };
      const int gm = nonq5k_mode_index(cfg_.gu_mode);
      auto k_gu = moe_few_core_kernel(
          encoder.device(),
          kGuEntries[gm][cfg_.gu_interleaved ? 1 : 0][m_bucket]);
      ensure_smem_carveout(k_gu, 50);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      if (in.gu_biases) args.append(*in.gu_biases);
      else args.append<CUdeviceptr>(0);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(in.x);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(mid_ptr);
      args.append<int32_t>(gu_sb_bf16);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 16, max_unique, 1), dim3(32, 4, 1), {}, 0, args.args());
    }

    // 3. Hybrid Grouped Down Projection -> down_pairs[P, 2304]
    if (cfg_.dn_mode == 0 && m_bucket > 0) {
      encoder.set_input_array(in.dn_w);
      encoder.set_input_array(in.dn_scales);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      const char* dn_entry = allow_hi
          ? "inkling2_moe_down_nvfp4_few<true>"
          : "inkling2_moe_down_nvfp4_few<false>";
      auto k_dn = moe_few_nvfp4_kernel(encoder.device(), dn_entry);
      ensure_smem_carveout(k_dn, 50);
      cu::KernelArgs args;
      args.append(in.dn_w);
      args.append(in.dn_scales);
      args.append<CUdeviceptr>(mid_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(down_pairs_ptr);
      encoder.add_kernel_node_raw(
          k_dn, dim3(kHidden / 32, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else if (cfg_.dn_mode == 1 && m_bucket > 0) {
      encoder.set_input_array(in.dn_w);
      encoder.set_input_array(in.dn_scales);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      const char* dn_entry = allow_hi
          ? "inkling2_moe_down_symq8_few<true>"
          : "inkling2_moe_down_symq8_few<false>";
      auto k_dn = moe_few_symq8_kernel(encoder.device(), dn_entry);
      ensure_smem_carveout(k_dn, 50);
      cu::KernelArgs args;
      args.append(in.dn_w);
      args.append(in.dn_scales);
      args.append<CUdeviceptr>(mid_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(down_pairs_ptr);
      args.append<int32_t>(dn_sb_bf16);
      encoder.add_kernel_node_raw(
          k_dn, dim3(kHidden / 32, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else if (cfg_.dn_mode == 4 && m_bucket > 0) {
      encoder.set_input_array(in.dn_w);
      encoder.set_input_array(in.dn_scales);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      const char* dn_entry = allow_hi
          ? "inkling2_moe_down_mxfp8_few<true>"
          : "inkling2_moe_down_mxfp8_few<false>";
      auto k_dn = moe_few_mxfp8_kernel(encoder.device(), dn_entry);
      ensure_smem_carveout(k_dn, 50);
      cu::KernelArgs args;
      args.append(in.dn_w);
      args.append(in.dn_scales);
      args.append<CUdeviceptr>(mid_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(down_pairs_ptr);
      encoder.add_kernel_node_raw(
          k_dn, dim3(kHidden / 32, max_unique, 1), dim3(32, 9, 1), {}, 0, args.args());
    } else {
      encoder.set_input_array(in.dn_w);
      encoder.set_input_array(in.dn_scales);
      if (in.dn_biases) encoder.set_input_array(*in.dn_biases);
      encoder.set_input_array(scratch);
      encoder.set_output_array(scratch);
      static constexpr const char* kDnEntries[4][3] = {
          {"inkling2_moe_down_few<0, 0>", "inkling2_moe_down_few<0, 1>",
           "inkling2_moe_down_few<0, 2>"},
          {"inkling2_moe_down_few<1, 0>", "inkling2_moe_down_few<1, 1>",
           "inkling2_moe_down_few<1, 2>"},
          {"inkling2_moe_down_few<2, 0>", "inkling2_moe_down_few<2, 1>",
           "inkling2_moe_down_few<2, 2>"},
          {"inkling2_moe_down_few<4, 0>", "inkling2_moe_down_few<4, 1>",
           "inkling2_moe_down_few<4, 2>"},
      };
      const int dm = nonq5k_mode_index(cfg_.dn_mode);
      auto k_dn = moe_few_core_kernel(encoder.device(), kDnEntries[dm][m_bucket]);
      ensure_smem_carveout(k_dn, 50);
      cu::KernelArgs args;
      args.append(in.dn_w);
      args.append(in.dn_scales);
      if (in.dn_biases) args.append(*in.dn_biases);
      else args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(mid_ptr);
      args.append<CUdeviceptr>(unique_experts_ptr);
      args.append<CUdeviceptr>(bucket_offsets_ptr);
      args.append<CUdeviceptr>(pair_indices_ptr);
      args.append<CUdeviceptr>(num_unique_ptr);
      args.append<CUdeviceptr>(down_pairs_ptr);
      args.append<int32_t>(dn_sb_bf16);
      encoder.add_kernel_node_raw(
          k_dn, dim3(kHidden / 64, max_unique, 1), dim3(32, 4, 1), {}, 0, args.args());
    }

    // 4. Fused Combine (+ Optional Static ShortConv k=4 Linear/Tree/Ragged + Residual + Tape + Hist)
    if (!cfg_.has_post_conv) {
      encoder.set_input_array(scratch);
      encoder.set_output_array(out_y);
      if (out_pre_conv) encoder.set_output_array(*out_pre_conv);
      auto k_comb = moe_few_core_kernel(
          encoder.device(),
          cfg_.emit_pre_conv ? "inkling2_moe_combine_only_few<true>"
                             : "inkling2_moe_combine_only_few<false>");
      cu::KernelArgs args;
      args.append<CUdeviceptr>(down_pairs_ptr);
      args.append<CUdeviceptr>(gamma_ptr);
      args.append(out_y);
      if (out_pre_conv) args.append(*out_pre_conv);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(M);
      encoder.add_kernel_node_raw(
          k_comb, dim3(3, M, 1), dim3(96, 1, 1), {}, 0, args.args());
    } else if (cfg_.is_ragged) {
      encoder.set_input_array(scratch);
      encoder.set_input_array(*in.post_conv_w);
      uint32_t hist_f32_mask = 0u;
      for (size_t i = 0; i < in.ragged_hists.size(); ++i) {
        encoder.set_input_array(in.ragged_hists[i]);
        if (in.ragged_hists[i].dtype() == float32) {
          hist_f32_mask |= (1u << i);
        }
      }
      if (in.cu_seqlens) encoder.set_input_array(*in.cu_seqlens);
      if (in.tree_rows) encoder.set_input_array(*in.tree_rows);
      if (in.residual) encoder.set_input_array(*in.residual);
      encoder.set_output_array(out_y);
      if (out_hist) encoder.set_output_array(*out_hist);
      if (out_pre_conv) encoder.set_output_array(*out_pre_conv);
      static constexpr const char* kCombConvRaggedEntries[2][2][2][2] = {
          {{{"inkling2_moe_combine_sconv_res_ragged_few<false, false, false, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<false, false, false, true>"},
            {"inkling2_moe_combine_sconv_res_ragged_few<false, false, true, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<false, false, true, true>"}},
           {{"inkling2_moe_combine_sconv_res_ragged_few<false, true, false, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<false, true, false, true>"},
            {"inkling2_moe_combine_sconv_res_ragged_few<false, true, true, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<false, true, true, true>"}}},
          {{{"inkling2_moe_combine_sconv_res_ragged_few<true, false, false, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<true, false, false, true>"},
            {"inkling2_moe_combine_sconv_res_ragged_few<true, false, true, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<true, false, true, true>"}},
           {{"inkling2_moe_combine_sconv_res_ragged_few<true, true, false, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<true, true, false, true>"},
            {"inkling2_moe_combine_sconv_res_ragged_few<true, true, true, false>",
             "inkling2_moe_combine_sconv_res_ragged_few<true, true, true, true>"}}},
      };
      auto k_cc = moe_few_core_kernel(
          encoder.device(),
          kCombConvRaggedEntries[cfg_.has_residual ? 1 : 0][cfg_.has_tree ? 1 : 0]
                                [cfg_.emit_pre_conv ? 1 : 0][cfg_.packed_hist ? 1 : 0]);
      const uint32_t flags =
          (in.post_conv_w->dtype() == float32 ? 1u : 0u) |
          ((in.residual && in.residual->dtype() == float32 ? 1u : 0u) << 1u) |
          (hist_f32_mask << 4u);
      cu::KernelArgs args;
      args.append<CUdeviceptr>(down_pairs_ptr);
      args.append<CUdeviceptr>(gamma_ptr);
      args.append(*in.post_conv_w);
      for (size_t i = 0; i < 4u; ++i) {
        if (i < in.ragged_hists.size()) args.append(in.ragged_hists[i]);
        else args.append<CUdeviceptr>(0);
      }
      if (in.residual) args.append(*in.residual);
      else args.append<CUdeviceptr>(0);
      if (in.cu_seqlens) args.append(*in.cu_seqlens);
      else args.append<CUdeviceptr>(0);
      if (in.tree_rows) args.append(*in.tree_rows);
      else args.append<CUdeviceptr>(0);
      args.append(out_y);
      if (out_hist) args.append(*out_hist);
      else args.append<CUdeviceptr>(0);
      if (out_pre_conv) args.append(*out_pre_conv);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(M);
      args.append<int32_t>(static_cast<int32_t>(cfg_.num_seqs));
      args.append<int32_t>(cfg_.update_hist ? 1 : 0);
      args.append<uint32_t>(flags);
      encoder.add_kernel_node_raw(
          k_cc, dim3(kHidden / 16, 1, 1), dim3(128, 1, 1), {}, 0, args.args());
    } else {
      encoder.set_input_array(scratch);
      encoder.set_input_array(*in.post_conv_w);
      encoder.set_input_array(*in.hist_in);
      if (in.residual) encoder.set_input_array(*in.residual);
      if (in.conv_taps) encoder.set_input_array(*in.conv_taps);
      encoder.set_output_array(out_y);
      if (out_hist) encoder.set_output_array(*out_hist);
      if (out_pre_conv) encoder.set_output_array(*out_pre_conv);
      static constexpr const char* kCombConvEntries[2][2][2] = {
          {{"inkling2_moe_combine_sconv_res_few<false, false, false>",
            "inkling2_moe_combine_sconv_res_few<false, false, true>"},
           {"inkling2_moe_combine_sconv_res_few<false, true, false>",
            "inkling2_moe_combine_sconv_res_few<false, true, true>"}},
          {{"inkling2_moe_combine_sconv_res_few<true, false, false>",
            "inkling2_moe_combine_sconv_res_few<true, false, true>"},
           {"inkling2_moe_combine_sconv_res_few<true, true, false>",
            "inkling2_moe_combine_sconv_res_few<true, true, true>"}},
      };
      auto k_cc = moe_few_core_kernel(
          encoder.device(),
          kCombConvEntries[cfg_.has_residual ? 1 : 0][cfg_.has_taps ? 1 : 0]
                          [cfg_.emit_pre_conv ? 1 : 0]);
      cu::KernelArgs args;
      args.append<CUdeviceptr>(down_pairs_ptr);
      args.append<CUdeviceptr>(gamma_ptr);
      args.append(*in.post_conv_w);
      args.append(*in.hist_in);
      if (in.residual) args.append(*in.residual);
      else args.append<CUdeviceptr>(0);
      if (in.conv_taps) args.append(*in.conv_taps);
      else args.append<CUdeviceptr>(0);
      args.append(out_y);
      if (out_hist) args.append(*out_hist);
      else args.append<CUdeviceptr>(0);
      if (out_pre_conv) args.append(*out_pre_conv);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(M);
      args.append<int32_t>(cfg_.update_hist ? 1 : 0);
      encoder.add_kernel_node_raw(
          k_cc, dim3(kHidden / 16, 1, 1), dim3(128, 1, 1), {}, 0, args.args());
    }
  }

  void eval_prefill(
      const UnpackedInputs& in, int M, array& out_y, array* out_hist,
      array* out_pre_conv, cu::CommandEncoder& encoder) {
    const int P = M * kTopK;
    const bool is_q5k = (cfg_.gu_mode == 3);
    const int cc_major = encoder.device().compute_capability_major();
    const int cc_minor = encoder.device().compute_capability_minor();
    const bool exact = exact_moe_enabled();
    const bool has_sm120_fp4 = (cc_major >= 12) && !exact;
    const bool has_fp8_tc =
        (cc_major > 8 || (cc_major == 8 && cc_minor >= 9)) && !exact;
    const bool has_i8_tc = (cc_major >= 8) && !exact;

    const bool gu_use_fp4 = (cfg_.gu_mode == 0) && has_sm120_fp4;
    const bool gu_use_i8 =
        (cfg_.gu_mode == 1 || cfg_.gu_mode == 2) && has_i8_tc;
    const bool gu_use_fp8 = (cfg_.gu_mode == 4) && has_fp8_tc;

    const bool dn_use_fp4 = (cfg_.dn_mode == 0) && has_sm120_fp4;
    const bool dn_use_i8 =
        (cfg_.dn_mode == 1 || cfg_.dn_mode == 2) && has_i8_tc;
    const bool dn_use_fp8 = (cfg_.dn_mode == 4) && has_fp8_tc;

    const bool fuse_mid_fp4 = gu_use_fp4 && dn_use_fp4;
    const bool fuse_mid_i8 = gu_use_i8 && dn_use_i8;
    const bool fuse_mid_fp8 = gu_use_fp8 && dn_use_fp8;

    const bool need_bm64_fallback =
        (!is_q5k && !gu_use_fp4 && !gu_use_i8 && !gu_use_fp8) ||
        (!dn_use_fp4 && !dn_use_i8 && !dn_use_fp8);
    const int bm_hot_shift = need_bm64_fallback ? 6 : 7;
    const int bm_hot = 1 << bm_hot_shift;

    // 2-bucket LPT hot (BM=128 native turbo, BM=64 exact fallback) / cold (BM=32)
    // for all non-Q5_K layers; Q5_K keeps BM=32 (num_tiles[1]=0 -> all tiles cold).
    const int max_hot_tiles =
        is_q5k ? 0 : ((P >= 33) ? (std::min(kNumExperts, P / 33) + P / bm_hot) : 0);
    const int max_cold_tiles =
        is_q5k ? ((P + 31) / 32 + kNumExperts) : std::min(kNumExperts, P);
    const int max_tiles = max_hot_tiles + max_cold_tiles;
    if (max_tiles > 65535) {
      throw std::invalid_argument("Inkling2MoeCuda: prefill max_tiles > 65535");
    }
    const int gu_sb_bf16 = (in.gu_scales.dtype() == bfloat16) ? 1 : 0;
    const int dn_sb_bf16 = (in.dn_scales.dtype() == bfloat16) ? 1 : 0;
    const int dev_ordinal = encoder.device().cuda_device();

    // Linear post_conv fuses combine + sconv_res directly from down_out (0 moe_out);
    // only tree-taps post_conv without emit_pre_conv needs intermediate moe_out.
    const bool need_moe_out = cfg_.has_post_conv && cfg_.has_taps && !out_pre_conv;
    const bool need_mid_bf16 =
        !(fuse_mid_fp4 || fuse_mid_i8 || fuse_mid_fp8);
    const bool need_mid_fp4 = dn_use_fp4;
    const bool need_mid_inv_g = dn_use_fp4 && !fuse_mid_fp4;
    const bool need_mid_8 = dn_use_i8 || dn_use_fp8;
    const bool need_mid_sum = dn_use_i8 && (cfg_.dn_mode == 2);
    const bool need_x_fp4 = gu_use_fp4;
    const bool need_x_8 = is_q5k || gu_use_i8 || gu_use_fp8;
    const bool need_x_aux = is_q5k || (gu_use_i8 && cfg_.gu_mode == 2);

    // Acquire persistent per-(device, stream) bucketed workspace.
    auto& ws = get_prefill_workspace(dev_ordinal, stream().index);
    uint64_t my_gen = 0;
    std::optional<array> logits_ref, eids_ref, gamma_ref, sp_ref, invp_ref;
    std::optional<array> te_ref, tb_ref, tend_ref, nt_ref, dn_ref, mo_ref;
    std::optional<array> m_bf16_ref, m_qfp4_ref, m_sfp4_ref, m_invg_ref;
    std::optional<array> m_q8_ref, m_sc32_ref, m_sum32_ref;
    std::optional<array> x_qfp4_ref, x_sfp4_ref, x_invg_ref;
    std::optional<array> x_q8_ref, x_sc32_ref, x_aux32_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          M, max_tiles, need_moe_out,
          need_mid_bf16, need_mid_fp4, need_mid_inv_g, need_mid_8,
          need_mid_sum, need_x_fp4, need_x_8, need_x_aux, encoder);
      my_gen = ++ws.use_gen;
      logits_ref = *ws.logits;
      eids_ref = *ws.expert_ids;
      gamma_ref = *ws.gamma;
      sp_ref = *ws.sorted_pairs;
      invp_ref = *ws.inv_perm;
      te_ref = *ws.tile_expert;
      tb_ref = *ws.tile_begin;
      tend_ref = *ws.tile_end;
      nt_ref = *ws.num_tiles;
      dn_ref = *ws.down_out;
      if (need_moe_out) mo_ref = *ws.moe_out;
      if (need_mid_bf16) m_bf16_ref = *ws.mid_bf16;
      if (need_mid_fp4) { m_qfp4_ref = *ws.mid_q_fp4; m_sfp4_ref = *ws.mid_s_fp4; }
      if (need_mid_inv_g) m_invg_ref = *ws.mid_inv_g;
      if (need_mid_8) { m_q8_ref = *ws.mid_q_8; m_sc32_ref = *ws.mid_sc_32; }
      if (need_mid_sum) m_sum32_ref = *ws.mid_sum_32;
      if (need_x_fp4) { x_qfp4_ref = *ws.xq_fp4; x_sfp4_ref = *ws.xs_fp4; x_invg_ref = *ws.x_inv_g; }
      if (need_x_8) { x_q8_ref = *ws.xq_8; x_sc32_ref = *ws.x_sc_32; }
      if (need_x_aux) x_aux32_ref = *ws.x_aux_32;
    }
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });

    const array& logits = *logits_ref;
    const array& expert_ids = *eids_ref;
    const array& gamma = *gamma_ref;
    const array& sorted_pairs = *sp_ref;
    const array& inv_perm = *invp_ref;
    const array& tile_expert = *te_ref;
    const array& tile_begin = *tb_ref;
    const array& tile_end = *tend_ref;
    const array& num_tiles = *nt_ref;
    const array& down_out = *dn_ref;
    encoder.add_temporary(logits);
    encoder.add_temporary(expert_ids);
    encoder.add_temporary(gamma);
    encoder.add_temporary(sorted_pairs);
    encoder.add_temporary(inv_perm);
    encoder.add_temporary(tile_expert);
    encoder.add_temporary(tile_begin);
    encoder.add_temporary(tile_end);
    encoder.add_temporary(num_tiles);
    encoder.add_temporary(down_out);
    if (mo_ref) encoder.add_temporary(*mo_ref);
    if (m_bf16_ref) encoder.add_temporary(*m_bf16_ref);
    if (m_qfp4_ref) { encoder.add_temporary(*m_qfp4_ref); encoder.add_temporary(*m_sfp4_ref); }
    if (m_invg_ref) encoder.add_temporary(*m_invg_ref);
    if (m_q8_ref) { encoder.add_temporary(*m_q8_ref); encoder.add_temporary(*m_sc32_ref); }
    if (m_sum32_ref) encoder.add_temporary(*m_sum32_ref);
    if (x_qfp4_ref) {
      encoder.add_temporary(*x_qfp4_ref);
      encoder.add_temporary(*x_sfp4_ref);
      encoder.add_temporary(*x_invg_ref);
    }
    if (x_q8_ref) { encoder.add_temporary(*x_q8_ref); encoder.add_temporary(*x_sc32_ref); }
    if (x_aux32_ref) encoder.add_temporary(*x_aux32_ref);

    auto mark_ws_released = [&]() {
      // Mark every touched workspace buffer as an output on the final kernel so
      // MLX's CUDA Graph dependency tracker enforces a strict happens-before
      // edge before any subsequent MoE layer reuses the workspace.
      encoder.set_output_array(logits);
      encoder.set_output_array(expert_ids);
      encoder.set_output_array(gamma);
      encoder.set_output_array(sorted_pairs);
      encoder.set_output_array(inv_perm);
      encoder.set_output_array(tile_expert);
      encoder.set_output_array(tile_begin);
      encoder.set_output_array(tile_end);
      encoder.set_output_array(num_tiles);
      encoder.set_output_array(down_out);
      if (mo_ref) encoder.set_output_array(*mo_ref);
      if (m_bf16_ref) encoder.set_output_array(*m_bf16_ref);
      if (m_qfp4_ref) { encoder.set_output_array(*m_qfp4_ref); encoder.set_output_array(*m_sfp4_ref); }
      if (m_invg_ref) encoder.set_output_array(*m_invg_ref);
      if (m_q8_ref) { encoder.set_output_array(*m_q8_ref); encoder.set_output_array(*m_sc32_ref); }
      if (m_sum32_ref) encoder.set_output_array(*m_sum32_ref);
      if (x_qfp4_ref) {
        encoder.set_output_array(*x_qfp4_ref);
        encoder.set_output_array(*x_sfp4_ref);
        encoder.set_output_array(*x_invg_ref);
      }
      if (x_q8_ref) { encoder.set_output_array(*x_q8_ref); encoder.set_output_array(*x_sc32_ref); }
      if (x_aux32_ref) encoder.set_output_array(*x_aux32_ref);
    };

    // 1. Router GEMM: Hi+Lo BF16-TC by default, exact scalar FP32 when MLX_INKLING2_EXACT_MOE=1
    {
      encoder.set_input_array(in.x);
      encoder.set_input_array(in.router_w);
      encoder.set_output_array(logits);
      if (!exact) {
        auto k_rg = moe_pre_core_kernel(
            encoder.device(), "inkling2_moe_prefill_router_gemm_tc");
        cu::KernelArgs args;
        args.append(in.x);
        args.append(in.router_w);
        args.append(logits);
        args.append<int32_t>(M);
        encoder.add_kernel_node_raw(
            k_rg, dim3(kNumExperts / 64, (M + 63) / 64, 1), dim3(32, 4, 1),
            {}, 0, args.args());
      } else {
        auto k_rg = moe_pre_core_kernel(
            encoder.device(), "inkling2_moe_prefill_router_gemm");
        cu::KernelArgs args;
        args.append(in.x);
        args.append(in.router_w);
        args.append(logits);
        args.append<int32_t>(M);
        encoder.add_kernel_node_raw(
            k_rg, dim3(kNumExperts / 16, (M + 15) / 16, 1), dim3(16, 16, 1),
            {}, 0, args.args());
      }
    }

    // 2A. Exact Top-8 Routing
    {
      encoder.set_input_array(logits);
      if (in.router_bias) encoder.set_input_array(*in.router_bias);
      if (in.dn_outer_scale) encoder.set_input_array(*in.dn_outer_scale);
      encoder.set_output_array(expert_ids);
      encoder.set_output_array(gamma);
      auto k_tk =
          moe_pre_core_kernel(encoder.device(), "inkling2_moe_prefill_topk");
      cu::KernelArgs args;
      args.append(logits);
      if (in.router_bias) args.append(*in.router_bias);
      else args.append<CUdeviceptr>(0);
      if (in.dn_outer_scale) args.append(*in.dn_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(expert_ids);
      args.append(gamma);
      args.append<int32_t>(M);
      args.append<float>(cfg_.route_scale);
      encoder.add_kernel_node_raw(
          k_tk, dim3((M + 7) / 8, 1, 1), dim3(32, 8, 1), {}, 0, args.args());
    }

    // 2B. Route Sort: 512-thread 2-Bucket LPT (hot BM=128 native / BM=64 exact + cold BM=32)
    //     for non-Q5_K, BM=32 counting sort for Q5_K.
    {
      encoder.set_input_array(expert_ids);
      encoder.set_output_array(sorted_pairs);
      encoder.set_output_array(inv_perm);
      encoder.set_output_array(tile_expert);
      encoder.set_output_array(tile_begin);
      encoder.set_output_array(tile_end);
      encoder.set_output_array(num_tiles);
      if (is_q5k) {
        auto k_rs = moe_pre_q5k_kernel(
            encoder.device(), "inkling2_moe_prefill_route_sort");
        cu::KernelArgs args;
        args.append(expert_ids);
        args.append(sorted_pairs);
        args.append(inv_perm);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append<int32_t>(P);
        args.append<int32_t>(5);
        encoder.add_kernel_node_raw(
            k_rs, dim3(1, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      } else {
        auto k_rs = moe_pre_core_kernel(
            encoder.device(), "inkling2_moe_prefill_route_sort_v2");
        cu::KernelArgs args;
        args.append(expert_ids);
        args.append(sorted_pairs);
        args.append(inv_perm);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append<int32_t>(P);
        args.append<int32_t>(bm_hot_shift);
        encoder.add_kernel_node_raw(
            k_rs, dim3(1, 1, 1), dim3(512, 1, 1), {}, 0, args.args());
      }
    }

    // 2C. Activation Quantizer (if native FP4/INT8/FP8 or Q5_K)
    if (is_q5k) {
      encoder.set_input_array(in.x);
      encoder.set_output_array(*x_q8_ref);
      encoder.set_output_array(*x_sc32_ref);
      encoder.set_output_array(*x_aux32_ref);
      auto k_qx = moe_pre_q5k_kernel(
          encoder.device(), "inkling2_moe_prefill_quantize_x_q5k");
      cu::KernelArgs args;
      args.append(in.x);
      args.append(*x_q8_ref);
      args.append(*x_sc32_ref);
      args.append(*x_aux32_ref);
      args.append<int32_t>(M);
      const uint32_t grid_x =
          static_cast<uint32_t>((M * (kHidden / 256) + 7) / 8);
      encoder.add_kernel_node_raw(
          k_qx, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    } else if (gu_use_fp4) {
      encoder.set_input_array(in.x);
      encoder.set_output_array(*x_qfp4_ref);
      encoder.set_output_array(*x_sfp4_ref);
      encoder.set_output_array(*x_invg_ref);
      auto k_qx = moe_pre_fp4_kernel(
          encoder.device(), "ink2_quant_bf16_to_nvfp4_cuda");
      cu::KernelArgs args;
      args.append(in.x);
      args.append(*x_qfp4_ref);
      args.append(*x_sfp4_ref);
      args.append(*x_invg_ref);
      args.append<int32_t>(M);
      args.append<int32_t>(kHidden);
      encoder.add_kernel_node_raw(
          k_qx, dim3(M, 1, 1), dim3(160, 1, 1), {}, 0, args.args());
    } else if (gu_use_i8) {
      encoder.set_input_array(in.x);
      encoder.set_output_array(*x_q8_ref);
      encoder.set_output_array(*x_sc32_ref);
      if (cfg_.gu_mode == 2) encoder.set_output_array(*x_aux32_ref);
      auto k_qx = moe_pre_i8_kernel(
          encoder.device(), "ink2_quant_bf16_to_i8_g32_cuda");
      cu::KernelArgs args;
      args.append(in.x);
      args.append(*x_q8_ref);
      args.append(*x_sc32_ref);
      if (cfg_.gu_mode == 2) args.append(*x_aux32_ref);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(M);
      args.append<int32_t>(kHidden);
      const uint32_t gx = static_cast<uint32_t>((M * (kHidden / 32) + 63) / 64);
      encoder.add_kernel_node_raw(
          k_qx, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    } else if (gu_use_fp8) {
      encoder.set_input_array(in.x);
      encoder.set_output_array(*x_q8_ref);
      encoder.set_output_array(*x_sc32_ref);
      auto k_qx = moe_pre_fp8_kernel(
          encoder.device(), "ink2_quant_bf16_to_fp8_g32_cuda");
      cu::KernelArgs args;
      args.append(in.x);
      args.append(*x_q8_ref);
      args.append(*x_sc32_ref);
      args.append<int32_t>(M);
      args.append<int32_t>(kHidden);
      const uint32_t gx = static_cast<uint32_t>((M * (kHidden / 32) + 63) / 64);
      encoder.add_kernel_node_raw(
          k_qx, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }

    // 3. Grouped Prefill Gate + Up + SiTU(4, 25)
    if (is_q5k) {
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      encoder.set_input_array(*in.gu_biases);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(*x_q8_ref);
      encoder.set_input_array(*x_sc32_ref);
      encoder.set_input_array(*x_aux32_ref);
      encoder.set_input_array(sorted_pairs);
      encoder.set_input_array(tile_expert);
      encoder.set_input_array(tile_begin);
      encoder.set_input_array(tile_end);
      encoder.set_input_array(num_tiles);
      encoder.set_output_array(*m_bf16_ref);
      auto k_gu = moe_pre_q5k_kernel(
          encoder.device(),
          cfg_.gu_interleaved
              ? "inkling2_moe_prefill_gate_up_situ_q5k_bm32<true>"
              : "inkling2_moe_prefill_gate_up_situ_q5k_bm32<false>");
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      args.append(*in.gu_biases);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(*x_q8_ref);
      args.append(*x_sc32_ref);
      args.append(*x_aux32_ref);
      args.append(sorted_pairs);
      args.append(tile_expert);
      args.append(tile_begin);
      args.append(tile_end);
      args.append(num_tiles);
      args.append(*m_bf16_ref);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 64, max_tiles, 1), dim3(32, 4, 1), {}, 0,
          args.args());
    } else if (gu_use_fp4) {
      // Blackwell native sm_120a/sm_121a FP4xFP4 Persistent Gate+Up + Fused SiTU -> NVFP4 (or BF16)
      static constexpr const char* kFp4GuEntries[2][2][2] = {
          // [is_cold][interleaved][fuse_nvfp4]
          {{"ink2_moe_fp4_gate_up_situ_cuda<128, false, false, false>",
            "ink2_moe_fp4_gate_up_situ_cuda<128, false, false, true>"},
           {"ink2_moe_fp4_gate_up_situ_cuda<128, true, false, false>",
            "ink2_moe_fp4_gate_up_situ_cuda<128, true, false, true>"}},
          {{"ink2_moe_fp4_gate_up_situ_cuda<32, false, true, false>",
            "ink2_moe_fp4_gate_up_situ_cuda<32, false, true, true>"},
           {"ink2_moe_fp4_gate_up_situ_cuda<32, true, true, false>",
            "ink2_moe_fp4_gate_up_situ_cuda<32, true, true, true>"}},
      };
      auto launch_fp4_gu = [&](bool is_cold, int gy) {
        if (gy <= 0) return;
        encoder.set_input_array(in.gu_w);
        encoder.set_input_array(in.gu_scales);
        if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
        encoder.set_input_array(*x_qfp4_ref);
        encoder.set_input_array(*x_sfp4_ref);
        encoder.set_input_array(*x_invg_ref);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        if (fuse_mid_fp4) {
          encoder.set_output_array(*m_qfp4_ref);
          encoder.set_output_array(*m_sfp4_ref);
        } else {
          encoder.set_output_array(*m_bf16_ref);
        }
        auto k_gu = moe_pre_fp4_kernel(
            encoder.device(),
            kFp4GuEntries[is_cold ? 1 : 0][cfg_.gu_interleaved ? 1 : 0][fuse_mid_fp4 ? 1 : 0]);
        const int block_sz = is_cold ? 128 : 256;
        ensure_smem_carveout(k_gu, 100);
        const int grid_x = moe_persistent_ctas(
            k_gu, block_sz, dev_ordinal, gy * (kInter / 64));
        cu::KernelArgs args;
        args.append(in.gu_w);
        args.append(in.gu_scales);
        if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
        else args.append<CUdeviceptr>(0);
        args.append(*x_qfp4_ref);
        args.append(*x_sfp4_ref);
        args.append(*x_invg_ref);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        if (fuse_mid_fp4) {
          args.append(*m_qfp4_ref);
          args.append(*m_sfp4_ref);
          args.append<CUdeviceptr>(0);
        } else {
          args.append<CUdeviceptr>(0);
          args.append<CUdeviceptr>(0);
          args.append(*m_bf16_ref);
        }
        encoder.add_kernel_node_raw(
            k_gu, dim3(static_cast<uint32_t>(grid_x), 1, 1),
            dim3(static_cast<uint32_t>(block_sz), 1, 1), {}, 0, args.args());
      };
      launch_fp4_gu(false, max_hot_tiles);
      launch_fp4_gu(true, max_cold_tiles);
    } else if (gu_use_i8) {
      // INT8-TC (m16n8k32.s8) Persistent Gate+Up + Fused SiTU -> INT8 g=32 (or BF16)
      static constexpr const char* kI8GuEntries[2][2][2][2] = {
          // [mode_idx 0=SymQ8,1=AffineQ8][is_cold][interleaved][fuse_i8]
          {{{"ink2_moe_i8_gate_up_situ_cuda<1, 128, false, false, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<1, 128, false, false, 1>"},
            {"ink2_moe_i8_gate_up_situ_cuda<1, 128, true, false, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<1, 128, true, false, 1>"}},
           {{"ink2_moe_i8_gate_up_situ_cuda<1, 32, false, true, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<1, 32, false, true, 1>"},
            {"ink2_moe_i8_gate_up_situ_cuda<1, 32, true, true, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<1, 32, true, true, 1>"}}},
          {{{"ink2_moe_i8_gate_up_situ_cuda<2, 128, false, false, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<2, 128, false, false, 1>"},
            {"ink2_moe_i8_gate_up_situ_cuda<2, 128, true, false, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<2, 128, true, false, 1>"}},
           {{"ink2_moe_i8_gate_up_situ_cuda<2, 32, false, true, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<2, 32, false, true, 1>"},
            {"ink2_moe_i8_gate_up_situ_cuda<2, 32, true, true, 0>",
             "ink2_moe_i8_gate_up_situ_cuda<2, 32, true, true, 1>"}}},
      };
      const int mi = (cfg_.gu_mode == 2) ? 1 : 0;
      auto launch_i8_gu = [&](bool is_cold, int gy) {
        if (gy <= 0) return;
        encoder.set_input_array(in.gu_w);
        encoder.set_input_array(in.gu_scales);
        if (in.gu_biases) encoder.set_input_array(*in.gu_biases);
        if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
        encoder.set_input_array(*x_q8_ref);
        encoder.set_input_array(*x_sc32_ref);
        if (cfg_.gu_mode == 2) encoder.set_input_array(*x_aux32_ref);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        if (fuse_mid_i8) {
          encoder.set_output_array(*m_q8_ref);
          encoder.set_output_array(*m_sc32_ref);
          if (need_mid_sum) encoder.set_output_array(*m_sum32_ref);
        } else {
          encoder.set_output_array(*m_bf16_ref);
        }
        auto k_gu = moe_pre_i8_kernel(
            encoder.device(),
            kI8GuEntries[mi][is_cold ? 1 : 0][cfg_.gu_interleaved ? 1 : 0][fuse_mid_i8 ? 1 : 0]);
        const int block_sz = is_cold ? 128 : 256;
        ensure_smem_carveout(k_gu, 100);
        const int grid_x = moe_persistent_ctas(
            k_gu, block_sz, dev_ordinal, gy * (kInter / 64));
        cu::KernelArgs args;
        args.append(in.gu_w);
        args.append(in.gu_scales);
        if (in.gu_biases) args.append(*in.gu_biases);
        else args.append<CUdeviceptr>(0);
        if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
        else args.append<CUdeviceptr>(0);
        args.append(*x_q8_ref);
        args.append(*x_sc32_ref);
        if (cfg_.gu_mode == 2) args.append(*x_aux32_ref);
        else args.append<CUdeviceptr>(0);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        if (fuse_mid_i8) {
          args.append(*m_q8_ref);
          args.append(*m_sc32_ref);
          if (need_mid_sum) args.append(*m_sum32_ref);
          else args.append<CUdeviceptr>(0);
          args.append<CUdeviceptr>(0);
        } else {
          args.append<CUdeviceptr>(0);
          args.append<CUdeviceptr>(0);
          args.append<CUdeviceptr>(0);
          args.append(*m_bf16_ref);
        }
        args.append<int32_t>(gu_sb_bf16);
        encoder.add_kernel_node_raw(
            k_gu, dim3(static_cast<uint32_t>(grid_x), 1, 1),
            dim3(static_cast<uint32_t>(block_sz), 1, 1), {}, 0, args.args());
      };
      launch_i8_gu(false, max_hot_tiles);
      launch_i8_gu(true, max_cold_tiles);
    } else if (gu_use_fp8) {
      // FP8-TC (m16n8k32.e4m3) Persistent Gate+Up + Fused SiTU -> FP8 g=32 (or BF16)
      static constexpr const char* kFp8GuEntries[2][2][2] = {
          // [is_cold][interleaved][fuse_fp8]
          {{"ink2_moe_fp8_gate_up_situ_cuda<128, false, false, 0>",
            "ink2_moe_fp8_gate_up_situ_cuda<128, false, false, 2>"},
           {"ink2_moe_fp8_gate_up_situ_cuda<128, true, false, 0>",
            "ink2_moe_fp8_gate_up_situ_cuda<128, true, false, 2>"}},
          {{"ink2_moe_fp8_gate_up_situ_cuda<32, false, true, 0>",
            "ink2_moe_fp8_gate_up_situ_cuda<32, false, true, 2>"},
           {"ink2_moe_fp8_gate_up_situ_cuda<32, true, true, 0>",
            "ink2_moe_fp8_gate_up_situ_cuda<32, true, true, 2>"}},
      };
      auto launch_fp8_gu = [&](bool is_cold, int gy) {
        if (gy <= 0) return;
        encoder.set_input_array(in.gu_w);
        encoder.set_input_array(in.gu_scales);
        if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
        encoder.set_input_array(*x_q8_ref);
        encoder.set_input_array(*x_sc32_ref);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        if (fuse_mid_fp8) {
          encoder.set_output_array(*m_q8_ref);
          encoder.set_output_array(*m_sc32_ref);
        } else {
          encoder.set_output_array(*m_bf16_ref);
        }
        auto k_gu = moe_pre_fp8_kernel(
            encoder.device(),
            kFp8GuEntries[is_cold ? 1 : 0][cfg_.gu_interleaved ? 1 : 0][fuse_mid_fp8 ? 1 : 0]);
        const int block_sz = is_cold ? 128 : 256;
        ensure_smem_carveout(k_gu, 100);
        const int grid_x = moe_persistent_ctas(
            k_gu, block_sz, dev_ordinal, gy * (kInter / 64));
        cu::KernelArgs args;
        args.append(in.gu_w);
        args.append(in.gu_scales);
        if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
        else args.append<CUdeviceptr>(0);
        args.append(*x_q8_ref);
        args.append(*x_sc32_ref);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        if (fuse_mid_fp8) {
          args.append(*m_q8_ref);
          args.append(*m_sc32_ref);
          args.append<CUdeviceptr>(0);
        } else {
          args.append<CUdeviceptr>(0);
          args.append<CUdeviceptr>(0);
          args.append(*m_bf16_ref);
        }
        encoder.add_kernel_node_raw(
            k_gu, dim3(static_cast<uint32_t>(grid_x), 1, 1),
            dim3(static_cast<uint32_t>(block_sz), 1, 1), {}, 0, args.args());
      };
      launch_fp8_gu(false, max_hot_tiles);
      launch_fp8_gu(true, max_cold_tiles);
    } else {
      // Exact BF16-TC fallback (MLX_INKLING2_EXACT_MOE=1 or cc < 12 / cc < 8.9)
      encoder.set_input_array(in.gu_w);
      encoder.set_input_array(in.gu_scales);
      if (in.gu_biases) encoder.set_input_array(*in.gu_biases);
      if (in.gu_outer_scale) encoder.set_input_array(*in.gu_outer_scale);
      encoder.set_input_array(in.x);
      encoder.set_input_array(sorted_pairs);
      encoder.set_input_array(tile_expert);
      encoder.set_input_array(tile_begin);
      encoder.set_input_array(tile_end);
      encoder.set_input_array(num_tiles);
      encoder.set_output_array(*m_bf16_ref);
      static constexpr const char* kPreGuEntries[4][2] = {
          {"inkling2_moe_prefill_gate_up_situ_bm64<0, false>",
           "inkling2_moe_prefill_gate_up_situ_bm64<0, true>"},
          {"inkling2_moe_prefill_gate_up_situ_bm64<1, false>",
           "inkling2_moe_prefill_gate_up_situ_bm64<1, true>"},
          {"inkling2_moe_prefill_gate_up_situ_bm64<2, false>",
           "inkling2_moe_prefill_gate_up_situ_bm64<2, true>"},
          {"inkling2_moe_prefill_gate_up_situ_bm64<4, false>",
           "inkling2_moe_prefill_gate_up_situ_bm64<4, true>"},
      };
      const int gm = nonq5k_mode_index(cfg_.gu_mode);
      auto k_gu = moe_pre_core_kernel(
          encoder.device(), kPreGuEntries[gm][cfg_.gu_interleaved ? 1 : 0]);
      ensure_smem_carveout(k_gu, cfg_.gu_mode == 0 ? 50 : 100);
      cu::KernelArgs args;
      args.append(in.gu_w);
      args.append(in.gu_scales);
      if (in.gu_biases) args.append(*in.gu_biases);
      else args.append<CUdeviceptr>(0);
      if (in.gu_outer_scale) args.append(*in.gu_outer_scale);
      else args.append<CUdeviceptr>(0);
      args.append(in.x);
      args.append(sorted_pairs);
      args.append(tile_expert);
      args.append(tile_begin);
      args.append(tile_end);
      args.append(num_tiles);
      args.append(*m_bf16_ref);
      args.append<int32_t>(gu_sb_bf16);
      encoder.add_kernel_node_raw(
          k_gu, dim3(kInter / 128, max_tiles, 1), dim3(32, 8, 1), {}, 0,
          args.args());
    }

    // 4. Grouped Prefill Down Projection -> coalesced BF16 down_out[P, 2304]
    //    Non-persistent 2D grid dim3(18, max_tiles) keeps all 18 N-blocks of a
    //    tile co-resident in L2 for 18x mid reuse!
    if (dn_use_fp4) {
      if (!fuse_mid_fp4) {
        encoder.set_input_array(*m_bf16_ref);
        encoder.set_output_array(*m_qfp4_ref);
        encoder.set_output_array(*m_sfp4_ref);
        encoder.set_output_array(*m_invg_ref);
        auto k_qm = moe_pre_fp4_kernel(
            encoder.device(), "ink2_quant_bf16_to_nvfp4_cuda");
        cu::KernelArgs args;
        args.append(*m_bf16_ref);
        args.append(*m_qfp4_ref);
        args.append(*m_sfp4_ref);
        args.append(*m_invg_ref);
        args.append<int32_t>(P);
        args.append<int32_t>(kInter);
        encoder.add_kernel_node_raw(
            k_qm, dim3(P, 1, 1), dim3(160, 1, 1), {}, 0, args.args());
      }
      auto launch_fp4_dn = [&](bool is_cold, int gy) {
        if (gy <= 0) return;
        encoder.set_input_array(in.dn_w);
        encoder.set_input_array(in.dn_scales);
        encoder.set_input_array(*m_qfp4_ref);
        encoder.set_input_array(*m_sfp4_ref);
        if (m_invg_ref) encoder.set_input_array(*m_invg_ref);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        auto k_dn = moe_pre_fp4_kernel(
            encoder.device(),
            is_cold ? "ink2_moe_fp4_down_cuda<32, true>"
                    : "ink2_moe_fp4_down_cuda<128, false>");
        const int block_sz = is_cold ? 128 : 256;
        ensure_smem_carveout(k_dn, 100);
        cu::KernelArgs args;
        args.append(in.dn_w);
        args.append(in.dn_scales);
        args.append(*m_qfp4_ref);
        args.append(*m_sfp4_ref);
        if (m_invg_ref) args.append(*m_invg_ref);
        else args.append<CUdeviceptr>(0);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        encoder.add_kernel_node_raw(
            k_dn, dim3(kHidden / 128, static_cast<uint32_t>(gy), 1),
            dim3(static_cast<uint32_t>(block_sz), 1, 1), {}, 0, args.args());
      };
      launch_fp4_dn(false, max_hot_tiles);
      launch_fp4_dn(true, max_cold_tiles);
    } else if (dn_use_i8) {
      if (!fuse_mid_i8) {
        encoder.set_input_array(*m_bf16_ref);
        encoder.set_output_array(*m_q8_ref);
        encoder.set_output_array(*m_sc32_ref);
        if (need_mid_sum) encoder.set_output_array(*m_sum32_ref);
        auto k_qm = moe_pre_i8_kernel(
            encoder.device(), "ink2_quant_bf16_to_i8_g32_cuda");
        cu::KernelArgs args;
        args.append(*m_bf16_ref);
        args.append(*m_q8_ref);
        args.append(*m_sc32_ref);
        if (need_mid_sum) args.append(*m_sum32_ref);
        else args.append<CUdeviceptr>(0);
        args.append<int32_t>(P);
        args.append<int32_t>(kInter);
        const uint32_t gx = static_cast<uint32_t>((P * (kInter / 32) + 63) / 64);
        encoder.add_kernel_node_raw(
            k_qm, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
      static constexpr const char* kI8DnEntries[2][2] = {
          {"ink2_moe_i8_down_cuda<1, 128, false>", "ink2_moe_i8_down_cuda<1, 32, true>"},
          {"ink2_moe_i8_down_cuda<2, 128, false>", "ink2_moe_i8_down_cuda<2, 32, true>"},
      };
      const int di = (cfg_.dn_mode == 2) ? 1 : 0;
      auto launch_i8_dn = [&](bool is_cold, int gy) {
        if (gy <= 0) return;
        encoder.set_input_array(in.dn_w);
        encoder.set_input_array(in.dn_scales);
        if (in.dn_biases) encoder.set_input_array(*in.dn_biases);
        encoder.set_input_array(*m_q8_ref);
        encoder.set_input_array(*m_sc32_ref);
        if (need_mid_sum) encoder.set_input_array(*m_sum32_ref);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        auto k_dn = moe_pre_i8_kernel(
            encoder.device(), kI8DnEntries[di][is_cold ? 1 : 0]);
        const int block_sz = is_cold ? 128 : 256;
        ensure_smem_carveout(k_dn, 100);
        cu::KernelArgs args;
        args.append(in.dn_w);
        args.append(in.dn_scales);
        if (in.dn_biases) args.append(*in.dn_biases);
        else args.append<CUdeviceptr>(0);
        args.append(*m_q8_ref);
        args.append(*m_sc32_ref);
        if (need_mid_sum) args.append(*m_sum32_ref);
        else args.append<CUdeviceptr>(0);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(dn_sb_bf16);
        encoder.add_kernel_node_raw(
            k_dn, dim3(kHidden / 128, static_cast<uint32_t>(gy), 1),
            dim3(static_cast<uint32_t>(block_sz), 1, 1), {}, 0, args.args());
      };
      launch_i8_dn(false, max_hot_tiles);
      launch_i8_dn(true, max_cold_tiles);
    } else if (dn_use_fp8) {
      if (!fuse_mid_fp8) {
        encoder.set_input_array(*m_bf16_ref);
        encoder.set_output_array(*m_q8_ref);
        encoder.set_output_array(*m_sc32_ref);
        auto k_qm = moe_pre_fp8_kernel(
            encoder.device(), "ink2_quant_bf16_to_fp8_g32_cuda");
        cu::KernelArgs args;
        args.append(*m_bf16_ref);
        args.append(*m_q8_ref);
        args.append(*m_sc32_ref);
        args.append<int32_t>(P);
        args.append<int32_t>(kInter);
        const uint32_t gx = static_cast<uint32_t>((P * (kInter / 32) + 63) / 64);
        encoder.add_kernel_node_raw(
            k_qm, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
      auto launch_fp8_dn = [&](bool is_cold, int gy) {
        if (gy <= 0) return;
        encoder.set_input_array(in.dn_w);
        encoder.set_input_array(in.dn_scales);
        encoder.set_input_array(*m_q8_ref);
        encoder.set_input_array(*m_sc32_ref);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        auto k_dn = moe_pre_fp8_kernel(
            encoder.device(),
            is_cold ? "ink2_moe_fp8_down_cuda<32, true>"
                    : "ink2_moe_fp8_down_cuda<128, false>");
        const int block_sz = is_cold ? 128 : 256;
        ensure_smem_carveout(k_dn, 100);
        cu::KernelArgs args;
        args.append(in.dn_w);
        args.append(in.dn_scales);
        args.append(*m_q8_ref);
        args.append(*m_sc32_ref);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        encoder.add_kernel_node_raw(
            k_dn, dim3(kHidden / 128, static_cast<uint32_t>(gy), 1),
            dim3(static_cast<uint32_t>(block_sz), 1, 1), {}, 0, args.args());
      };
      launch_fp8_dn(false, max_hot_tiles);
      launch_fp8_dn(true, max_cold_tiles);
    } else {
      encoder.set_input_array(in.dn_w);
      encoder.set_input_array(in.dn_scales);
      if (in.dn_biases) encoder.set_input_array(*in.dn_biases);
      encoder.set_input_array(*m_bf16_ref);
      encoder.set_input_array(tile_expert);
      encoder.set_input_array(tile_begin);
      encoder.set_input_array(tile_end);
      encoder.set_input_array(num_tiles);
      encoder.set_output_array(down_out);
      static constexpr const char* kPreDnEntries[4] = {
          "inkling2_moe_prefill_down_bm64<0>",
          "inkling2_moe_prefill_down_bm64<1>",
          "inkling2_moe_prefill_down_bm64<2>",
          "inkling2_moe_prefill_down_bm64<4>",
      };
      const int dm = nonq5k_mode_index(cfg_.dn_mode);
      auto k_dn = moe_pre_core_kernel(encoder.device(), kPreDnEntries[dm]);
      ensure_smem_carveout(k_dn, 100);
      cu::KernelArgs args;
      args.append(in.dn_w);
      args.append(in.dn_scales);
      if (in.dn_biases) args.append(*in.dn_biases);
      else args.append<CUdeviceptr>(0);
      args.append(*m_bf16_ref);
      args.append(tile_expert);
      args.append(tile_begin);
      args.append(tile_end);
      args.append(num_tiles);
      args.append(down_out);
      args.append<int32_t>(dn_sb_bf16);
      encoder.add_kernel_node_raw(
          k_dn, dim3(kHidden / 128, max_tiles, 1), dim3(32, 8, 1), {}, 0,
          args.args());
    }

    // 5. Finalize: Unsort + Weighted Combine (+ Fused Linear ShortConv/Residual/Hist)
    if (!cfg_.has_post_conv) {
      encoder.set_input_array(down_out);
      encoder.set_input_array(gamma);
      encoder.set_input_array(inv_perm);
      encoder.set_output_array(out_y);
      if (out_pre_conv) encoder.set_output_array(*out_pre_conv);
      mark_ws_released();
      auto k_comb = moe_pre_core_kernel(
          encoder.device(),
          cfg_.emit_pre_conv ? "inkling2_moe_prefill_combine<true>"
                             : "inkling2_moe_prefill_combine<false>");
      cu::KernelArgs args;
      args.append(down_out);
      args.append(gamma);
      args.append(inv_perm);
      args.append(out_y);
      if (out_pre_conv) args.append(*out_pre_conv);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(M);
      encoder.add_kernel_node_raw(
          k_comb, dim3(1, M, 1), dim3(288, 1, 1), {}, 0, args.args());
    } else if (!cfg_.has_taps) {
      // Single-kernel fused Combine + Linear ShortConv(k=4) + Residual + Hist
      // (0-ULP bit-exact with unfused combine + sconv_res, eliminates moe_out DRAM round-trip!)
      encoder.set_input_array(down_out);
      encoder.set_input_array(gamma);
      encoder.set_input_array(inv_perm);
      encoder.set_input_array(*in.post_conv_w);
      encoder.set_input_array(*in.hist_in);
      if (in.residual) encoder.set_input_array(*in.residual);
      encoder.set_output_array(out_y);
      if (out_hist) encoder.set_output_array(*out_hist);
      if (out_pre_conv) encoder.set_output_array(*out_pre_conv);
      mark_ws_released();
      static constexpr const char* kCombConvEntries[2][2] = {
          {"inkling2_moe_prefill_combine_sconv_res<false, false>",
           "inkling2_moe_prefill_combine_sconv_res<false, true>"},
          {"inkling2_moe_prefill_combine_sconv_res<true, false>",
           "inkling2_moe_prefill_combine_sconv_res<true, true>"},
      };
      auto k_cc = moe_pre_core_kernel(
          encoder.device(),
          kCombConvEntries[cfg_.has_residual ? 1 : 0][cfg_.emit_pre_conv ? 1 : 0]);
      cu::KernelArgs args;
      args.append(down_out);
      args.append(gamma);
      args.append(inv_perm);
      args.append(*in.post_conv_w);
      args.append(*in.hist_in);
      if (in.residual) args.append(*in.residual);
      else args.append<CUdeviceptr>(0);
      args.append(out_y);
      if (out_hist) args.append(*out_hist);
      else args.append<CUdeviceptr>(0);
      if (out_pre_conv) args.append(*out_pre_conv);
      else args.append<CUdeviceptr>(0);
      args.append<int32_t>(M);
      args.append<int32_t>(cfg_.update_hist ? 1 : 0);
      const int sms = moe_sm_count(dev_ordinal);
      const int target_gy = std::max(1, (sms * 6 + 8) / 9);
      const int max_gy = std::max(1, M / 64);
      const uint32_t grid_y = static_cast<uint32_t>(std::min(max_gy, target_gy));
      encoder.add_kernel_node_raw(
          k_cc, dim3(9, grid_y, 1), dim3(64, 1, 1), {}, 0, args.args());
    } else {
      // Tree-taps post_conv (speculative tree verification with M >= 17):
      // combine once into pre_conv_buf so shared tree parents never re-read down_out.
      const array& pre_conv_buf = out_pre_conv ? *out_pre_conv : *mo_ref;
      {
        encoder.set_input_array(down_out);
        encoder.set_input_array(gamma);
        encoder.set_input_array(inv_perm);
        encoder.set_output_array(pre_conv_buf);
        auto k_comb = moe_pre_core_kernel(
            encoder.device(), "inkling2_moe_prefill_combine<false>");
        cu::KernelArgs args;
        args.append(down_out);
        args.append(gamma);
        args.append(inv_perm);
        args.append(pre_conv_buf);
        args.append<CUdeviceptr>(0);
        args.append<int32_t>(M);
        encoder.add_kernel_node_raw(
            k_comb, dim3(1, M, 1), dim3(288, 1, 1), {}, 0, args.args());
      }
      // 5B. Static ShortConv(k=4, tree) + Optional Residual + Hist
      {
        encoder.set_input_array(pre_conv_buf);
        encoder.set_input_array(*in.post_conv_w);
        encoder.set_input_array(*in.hist_in);
        if (in.residual) encoder.set_input_array(*in.residual);
        if (in.conv_taps) encoder.set_input_array(*in.conv_taps);
        encoder.set_output_array(out_y);
        if (out_hist) encoder.set_output_array(*out_hist);
        mark_ws_released();
        static constexpr const char* kPreConvTreeEntries[2] = {
            "inkling2_moe_prefill_sconv_res<false, true>",
            "inkling2_moe_prefill_sconv_res<true, true>",
        };
        auto k_sc = moe_pre_core_kernel(
            encoder.device(), kPreConvTreeEntries[cfg_.has_residual ? 1 : 0]);
        cu::KernelArgs args;
        args.append(pre_conv_buf);
        args.append(*in.post_conv_w);
        args.append(*in.hist_in);
        if (in.residual) args.append(*in.residual);
        else args.append<CUdeviceptr>(0);
        if (in.conv_taps) args.append(*in.conv_taps);
        else args.append<CUdeviceptr>(0);
        args.append(out_y);
        if (out_hist) args.append(*out_hist);
        else args.append<CUdeviceptr>(0);
        args.append<int32_t>(M);
        args.append<int32_t>(cfg_.update_hist ? 1 : 0);
        const uint32_t grid_y = static_cast<uint32_t>(std::min(M, 64));
        encoder.add_kernel_node_raw(
            k_sc, dim3(kHidden / 128, grid_y, 1), dim3(128, 1, 1), {}, 0,
            args.args());
      }
    }
  }

  Inkling2MoeConfig cfg_;
};

}  // namespace
}  // namespace mlx::core::inkling2_moe_cuda

extern "C" bool mlx_inkling2_moe_forward_cuda(
    mlx_array* x_h,
    mlx_array* router_w_h,
    mlx_array* router_bias_h,
    mlx_array* gu_w_h,
    mlx_array* gu_scales_h,
    mlx_array* gu_biases_h,
    mlx_array* gu_outer_scale_h,
    int gu_mode,
    bool gu_interleaved,
    mlx_array* dn_w_h,
    mlx_array* dn_scales_h,
    mlx_array* dn_biases_h,
    mlx_array* dn_outer_scale_h,
    int dn_mode,
    float route_scale,
    mlx_array* post_conv_w_h,
    mlx_array* hist_in_h,
    mlx_array* residual_h,
    mlx_array* conv_taps_h,
    bool update_hist,
    bool emit_pre_conv,
    mlx_array** out_y,
    mlx_array** out_hist,
    mlx_array** out_pre_conv) {
  if (out_y) *out_y = nullptr;
  if (out_hist) *out_hist = nullptr;
  if (out_pre_conv) *out_pre_conv = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::inkling2_moe_cuda;
    using namespace mlx_node::inkling2_cuda;

    if (!x_h || !router_w_h || !gu_w_h || !gu_scales_h || !dn_w_h ||
        !dn_scales_h || !out_y || (emit_pre_conv && !out_pre_conv) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& router_w = *reinterpret_cast<array*>(router_w_h);
    const auto& gu_w = *reinterpret_cast<array*>(gu_w_h);
    const auto& gu_scales = *reinterpret_cast<array*>(gu_scales_h);
    const auto& dn_w = *reinterpret_cast<array*>(dn_w_h);
    const auto& dn_scales = *reinterpret_cast<array*>(dn_scales_h);

    if (x.dtype() != bfloat16 || x.ndim() < 2 || x.shape(-1) != kHidden) {
      return false;
    }
    const int64_t m64 = static_cast<int64_t>(x.size()) / kHidden;
    if (m64 < 1 || m64 > 65535) {
      return false;
    }
    const int M = static_cast<int>(m64);

    if (router_w.dtype() != float32 || router_w.ndim() != 2 ||
        router_w.shape(0) != kNumExperts || router_w.shape(1) != kHidden) {
      return false;
    }

    // Validate gate_up banks ([128, 2304, ...], K = 2304, N = 2304)
    constexpr int kN2 = 2 * kInter;
    if (gu_mode == 0) {
      if (gu_biases_h != nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 8) ||
          !check_expert_bank(gu_scales, uint8, kN2, kHidden / 16)) {
        return false;
      }
    } else if (gu_mode == 1) {
      if (gu_biases_h != nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 4) ||
          !is_f16_or_bf16(gu_scales.dtype()) ||
          !check_expert_bank(gu_scales, gu_scales.dtype(), kN2, kHidden / 32)) {
        return false;
      }
    } else if (gu_mode == 2) {
      if (gu_biases_h == nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 4) ||
          !is_f16_or_bf16(gu_scales.dtype()) ||
          !check_expert_bank(gu_scales, gu_scales.dtype(), kN2, kHidden / 32)) {
        return false;
      }
      const auto& gu_b = *reinterpret_cast<array*>(gu_biases_h);
      if (!check_expert_bank(gu_b, gu_scales.dtype(), kN2, kHidden / 32)) {
        return false;
      }
    } else if (gu_mode == 3) {
      if (gu_biases_h == nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, (kHidden / 32) * 5) ||
          !check_expert_bank(gu_scales, uint8, kN2, kHidden / 16)) {
        return false;
      }
      const auto& gu_b = *reinterpret_cast<array*>(gu_biases_h);
      if (!check_expert_bank(gu_b, float16, kN2, kHidden / 128)) {
        return false;
      }
    } else if (gu_mode == 4) {
      if (gu_biases_h != nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 4) ||
          !check_expert_bank(gu_scales, uint8, kN2, kHidden / 32)) {
        return false;
      }
    } else {
      return false;
    }

    // Validate down banks ([128, 2304, ...], K = 1152, N = 2304)
    if (dn_mode == 0) {
      if (dn_biases_h != nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 8) ||
          !check_expert_bank(dn_scales, uint8, kHidden, kInter / 16)) {
        return false;
      }
    } else if (dn_mode == 1) {
      if (dn_biases_h != nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 4) ||
          !is_f16_or_bf16(dn_scales.dtype()) ||
          !check_expert_bank(dn_scales, dn_scales.dtype(), kHidden, kInter / 32)) {
        return false;
      }
    } else if (dn_mode == 2) {
      if (dn_biases_h == nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 4) ||
          !is_f16_or_bf16(dn_scales.dtype()) ||
          !check_expert_bank(dn_scales, dn_scales.dtype(), kHidden, kInter / 32)) {
        return false;
      }
      const auto& dn_b = *reinterpret_cast<array*>(dn_biases_h);
      if (!check_expert_bank(dn_b, dn_scales.dtype(), kHidden, kInter / 32)) {
        return false;
      }
    } else if (dn_mode == 4) {
      if (dn_biases_h != nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 4) ||
          !check_expert_bank(dn_scales, uint8, kHidden, kInter / 32)) {
        return false;
      }
    } else {
      return false;
    }

    std::vector<array> inputs{x, router_w, gu_w, gu_scales, dn_w, dn_scales};
    Inkling2MoeConfig cfg{};
    cfg.gu_mode = gu_mode;
    cfg.dn_mode = dn_mode;
    cfg.gu_interleaved = gu_interleaved;
    cfg.route_scale = route_scale;
    cfg.update_hist = update_hist;
    cfg.emit_pre_conv = emit_pre_conv;

    if (router_bias_h) {
      const auto& rb = *reinterpret_cast<array*>(router_bias_h);
      if (rb.dtype() != float32 || rb.size() != static_cast<size_t>(kNumExperts)) {
        return false;
      }
      cfg.has_router_bias = true;
      inputs.push_back(rb);
    }
    if (gu_biases_h) {
      cfg.has_gu_biases = true;
      inputs.push_back(*reinterpret_cast<array*>(gu_biases_h));
    }
    if (gu_outer_scale_h) {
      const auto& gos = *reinterpret_cast<array*>(gu_outer_scale_h);
      if (gos.dtype() != float32 || gos.size() != static_cast<size_t>(kNumExperts)) {
        return false;
      }
      cfg.has_gu_outer_scale = true;
      inputs.push_back(gos);
    }
    if (dn_biases_h) {
      cfg.has_dn_biases = true;
      inputs.push_back(*reinterpret_cast<array*>(dn_biases_h));
    }
    if (dn_outer_scale_h) {
      const auto& dos = *reinterpret_cast<array*>(dn_outer_scale_h);
      if (dos.dtype() != float32 || dos.size() != static_cast<size_t>(kNumExperts)) {
        return false;
      }
      cfg.has_dn_outer_scale = true;
      inputs.push_back(dos);
    }

    if (post_conv_w_h) {
      if (!hist_in_h) {
        return false;
      }
      const auto& pcw = *reinterpret_cast<array*>(post_conv_w_h);
      const auto& hin = *reinterpret_cast<array*>(hist_in_h);
      if (pcw.dtype() != float32 || pcw.size() != static_cast<size_t>(kHidden) * 4 ||
          hin.dtype() != bfloat16 || hin.size() != static_cast<size_t>(3) * kHidden) {
        return false;
      }
      cfg.has_post_conv = true;
      cfg.emit_hist = (out_hist != nullptr);
      inputs.push_back(pcw);
      inputs.push_back(hin);

      if (residual_h) {
        const auto& res = *reinterpret_cast<array*>(residual_h);
        if (res.dtype() != bfloat16 ||
            res.size() != static_cast<size_t>(M) * kHidden) {
          return false;
        }
        cfg.has_residual = true;
        inputs.push_back(res);
      }
      if (conv_taps_h) {
        const auto& taps = *reinterpret_cast<array*>(conv_taps_h);
        if (taps.dtype() != int32 ||
            taps.size() != static_cast<size_t>(M) * 4) {
          return false;
        }
        cfg.has_taps = true;
        inputs.push_back(taps);
      }
    }

    std::vector<Shape> out_shapes{x.shape()};
    std::vector<Dtype> out_dtypes{bfloat16};
    if (cfg.emit_hist) {
      out_shapes.push_back(Shape{3, kHidden});
      out_dtypes.push_back(bfloat16);
    }
    if (cfg.emit_pre_conv) {
      out_shapes.push_back(Shape{M, kHidden});
      out_dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes),
        std::make_shared<Inkling2MoeCuda>(stream, cfg),
        std::move(inputs));

    size_t r_idx = 0;
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    if (cfg.emit_hist) {
      *out_hist =
          reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    }
    if (cfg.emit_pre_conv) {
      *out_pre_conv =
          reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_inkling2_moe_forward_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_inkling2_moe_forward_ragged_cuda(
    mlx_array* x_h,
    mlx_array* router_w_h,
    mlx_array* router_bias_h,
    mlx_array* gu_w_h,
    mlx_array* gu_scales_h,
    mlx_array* gu_biases_h,
    mlx_array* gu_outer_scale_h,
    int gu_mode,
    bool gu_interleaved,
    mlx_array* dn_w_h,
    mlx_array* dn_scales_h,
    mlx_array* dn_biases_h,
    mlx_array* dn_outer_scale_h,
    int dn_mode,
    float route_scale,
    mlx_array* post_conv_w_h,
    mlx_array* const* post_conv_hists_h,
    uint32_t num_seqs,
    bool packed_hist,
    mlx_array* cu_seqlens_h,
    mlx_array* tree_rows_h,
    mlx_array* residual_h,
    mlx_array* conv_taps_h,
    bool update_hist,
    bool emit_pre_conv,
    mlx_array** out_y,
    mlx_array** out_hist,
    mlx_array** out_pre_conv) {
  if (out_y) *out_y = nullptr;
  if (out_hist) *out_hist = nullptr;
  if (out_pre_conv) *out_pre_conv = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::inkling2_moe_cuda;
    using namespace mlx_node::inkling2_cuda;

    if (!x_h || !router_w_h || !gu_w_h || !gu_scales_h || !dn_w_h ||
        !dn_scales_h || !out_y || (emit_pre_conv && !out_pre_conv) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& router_w = *reinterpret_cast<array*>(router_w_h);
    const auto& gu_w = *reinterpret_cast<array*>(gu_w_h);
    const auto& gu_scales = *reinterpret_cast<array*>(gu_scales_h);
    const auto& dn_w = *reinterpret_cast<array*>(dn_w_h);
    const auto& dn_scales = *reinterpret_cast<array*>(dn_scales_h);

    if (x.dtype() != bfloat16 || x.ndim() < 2 || x.shape(-1) != kHidden) {
      return false;
    }
    const int64_t m64 = static_cast<int64_t>(x.size()) / kHidden;
    if (m64 < 1 || m64 > 32) {
      return false;
    }
    const int M = static_cast<int>(m64);

    if (router_w.dtype() != float32 || router_w.ndim() != 2 ||
        router_w.shape(0) != kNumExperts || router_w.shape(1) != kHidden) {
      return false;
    }

    constexpr int kN2 = 2 * kInter;
    if (gu_mode == 0) {
      if (gu_biases_h != nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 8) ||
          !check_expert_bank(gu_scales, uint8, kN2, kHidden / 16)) {
        return false;
      }
    } else if (gu_mode == 1) {
      if (gu_biases_h != nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 4) ||
          !is_f16_or_bf16(gu_scales.dtype()) ||
          !check_expert_bank(gu_scales, gu_scales.dtype(), kN2, kHidden / 32)) {
        return false;
      }
    } else if (gu_mode == 2) {
      if (gu_biases_h == nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 4) ||
          !is_f16_or_bf16(gu_scales.dtype()) ||
          !check_expert_bank(gu_scales, gu_scales.dtype(), kN2, kHidden / 32)) {
        return false;
      }
      const auto& gu_b = *reinterpret_cast<array*>(gu_biases_h);
      if (!check_expert_bank(gu_b, gu_scales.dtype(), kN2, kHidden / 32)) {
        return false;
      }
    } else if (gu_mode == 3) {
      if (gu_biases_h == nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, (kHidden / 32) * 5) ||
          !check_expert_bank(gu_scales, uint8, kN2, kHidden / 16)) {
        return false;
      }
      const auto& gu_b = *reinterpret_cast<array*>(gu_biases_h);
      if (!check_expert_bank(gu_b, float16, kN2, kHidden / 128)) {
        return false;
      }
    } else if (gu_mode == 4) {
      if (gu_biases_h != nullptr ||
          !check_expert_bank(gu_w, uint32, kN2, kHidden / 4) ||
          !check_expert_bank(gu_scales, uint8, kN2, kHidden / 32)) {
        return false;
      }
    } else {
      return false;
    }

    if (dn_mode == 0) {
      if (dn_biases_h != nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 8) ||
          !check_expert_bank(dn_scales, uint8, kHidden, kInter / 16)) {
        return false;
      }
    } else if (dn_mode == 1) {
      if (dn_biases_h != nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 4) ||
          !is_f16_or_bf16(dn_scales.dtype()) ||
          !check_expert_bank(dn_scales, dn_scales.dtype(), kHidden, kInter / 32)) {
        return false;
      }
    } else if (dn_mode == 2) {
      if (dn_biases_h == nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 4) ||
          !is_f16_or_bf16(dn_scales.dtype()) ||
          !check_expert_bank(dn_scales, dn_scales.dtype(), kHidden, kInter / 32)) {
        return false;
      }
      const auto& dn_b = *reinterpret_cast<array*>(dn_biases_h);
      if (!check_expert_bank(dn_b, dn_scales.dtype(), kHidden, kInter / 32)) {
        return false;
      }
    } else if (dn_mode == 4) {
      if (dn_biases_h != nullptr ||
          !check_expert_bank(dn_w, uint32, kHidden, kInter / 4) ||
          !check_expert_bank(dn_scales, uint8, kHidden, kInter / 32)) {
        return false;
      }
    } else {
      return false;
    }

    std::vector<array> inputs{x, router_w, gu_w, gu_scales, dn_w, dn_scales};
    Inkling2MoeConfig cfg{};
    cfg.gu_mode = gu_mode;
    cfg.dn_mode = dn_mode;
    cfg.gu_interleaved = gu_interleaved;
    cfg.route_scale = route_scale;
    cfg.update_hist = update_hist;
    cfg.emit_pre_conv = emit_pre_conv;
    cfg.is_ragged = true;
    cfg.num_seqs = num_seqs;
    cfg.packed_hist = packed_hist;

    if (router_bias_h) {
      const auto& rb = *reinterpret_cast<array*>(router_bias_h);
      if (rb.dtype() != float32 || rb.size() != static_cast<size_t>(kNumExperts)) {
        return false;
      }
      cfg.has_router_bias = true;
      inputs.push_back(rb);
    }
    if (gu_biases_h) {
      cfg.has_gu_biases = true;
      inputs.push_back(*reinterpret_cast<array*>(gu_biases_h));
    }
    if (gu_outer_scale_h) {
      const auto& gos = *reinterpret_cast<array*>(gu_outer_scale_h);
      if (gos.dtype() != float32 || gos.size() != static_cast<size_t>(kNumExperts)) {
        return false;
      }
      cfg.has_gu_outer_scale = true;
      inputs.push_back(gos);
    }
    if (dn_biases_h) {
      cfg.has_dn_biases = true;
      inputs.push_back(*reinterpret_cast<array*>(dn_biases_h));
    }
    if (dn_outer_scale_h) {
      const auto& dos = *reinterpret_cast<array*>(dn_outer_scale_h);
      if (dos.dtype() != float32 || dos.size() != static_cast<size_t>(kNumExperts)) {
        return false;
      }
      cfg.has_dn_outer_scale = true;
      inputs.push_back(dos);
    }

    auto is_bf16_or_f32 = [](Dtype dt) {
      return dt == bfloat16 || dt == float32;
    };

    if (post_conv_w_h) {
      if (!post_conv_hists_h || num_seqs < 1u || num_seqs > 4u ||
          conv_taps_h != nullptr) {
        return false;
      }
      if (num_seqs > 1u && !cu_seqlens_h) {
        return false;
      }
      const auto& pcw = *reinterpret_cast<array*>(post_conv_w_h);
      if (!is_bf16_or_f32(pcw.dtype()) ||
          pcw.size() != static_cast<size_t>(kHidden) * 4u) {
        return false;
      }
      cfg.has_post_conv = true;
      cfg.emit_hist = (out_hist != nullptr);
      inputs.push_back(pcw);

      const uint32_t h_count = packed_hist ? 1u : num_seqs;
      for (uint32_t i = 0; i < h_count; ++i) {
        if (!post_conv_hists_h[i]) return false;
        const auto& h = *reinterpret_cast<array*>(post_conv_hists_h[i]);
        if (!is_bf16_or_f32(h.dtype())) return false;
        if (packed_hist) {
          if (h.ndim() != 3 || h.shape(0) != static_cast<int>(num_seqs) ||
              h.shape(1) != 3 || h.shape(2) != kHidden) {
            return false;
          }
        } else {
          if (h.ndim() != 2 || h.shape(0) != 3 || h.shape(1) != kHidden) {
            return false;
          }
        }
        inputs.push_back(h);
      }

      if (num_seqs > 1u) {
        const auto& cu = *reinterpret_cast<array*>(cu_seqlens_h);
        if (cu.ndim() != 1 || cu.dtype() != int32 ||
            cu.shape(0) != static_cast<int>(num_seqs + 1u)) {
          return false;
        }
        inputs.push_back(cu);
      }

      if (tree_rows_h) {
        const auto& tr = *reinterpret_cast<array*>(tree_rows_h);
        if (tr.ndim() != 2 || tr.dtype() != uint32 ||
            tr.shape(0) != M || tr.shape(1) != 2) {
          return false;
        }
        cfg.has_tree = true;
        inputs.push_back(tr);
      }

      if (residual_h) {
        const auto& res = *reinterpret_cast<array*>(residual_h);
        if (!is_bf16_or_f32(res.dtype()) ||
            res.size() != static_cast<size_t>(M) * kHidden) {
          return false;
        }
        cfg.has_residual = true;
        inputs.push_back(res);
      }
    }

    std::vector<Shape> out_shapes{x.shape()};
    std::vector<Dtype> out_dtypes{bfloat16};
    if (cfg.emit_hist) {
      if (num_seqs > 1u || packed_hist) {
        out_shapes.push_back(Shape{static_cast<int>(num_seqs), 3, kHidden});
      } else {
        out_shapes.push_back(Shape{3, kHidden});
      }
      out_dtypes.push_back(bfloat16);
    }
    if (cfg.emit_pre_conv) {
      out_shapes.push_back(Shape{M, kHidden});
      out_dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes),
        std::make_shared<Inkling2MoeCuda>(stream, cfg),
        std::move(inputs));

    size_t r_idx = 0;
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    if (cfg.emit_hist) {
      *out_hist =
          reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    }
    if (cfg.emit_pre_conv) {
      *out_pre_conv =
          reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_inkling2_moe_forward_ragged_cuda: %s\n", e.what());
    return false;
  }
}

#else

extern "C" bool mlx_inkling2_moe_forward_cuda(
    mlx_array* x_h,
    mlx_array* router_w_h,
    mlx_array* router_bias_h,
    mlx_array* gu_w_h,
    mlx_array* gu_scales_h,
    mlx_array* gu_biases_h,
    mlx_array* gu_outer_scale_h,
    int gu_mode,
    bool gu_interleaved,
    mlx_array* dn_w_h,
    mlx_array* dn_scales_h,
    mlx_array* dn_biases_h,
    mlx_array* dn_outer_scale_h,
    int dn_mode,
    float route_scale,
    mlx_array* post_conv_w_h,
    mlx_array* hist_in_h,
    mlx_array* residual_h,
    mlx_array* conv_taps_h,
    bool update_hist,
    bool emit_pre_conv,
    mlx_array** out_y,
    mlx_array** out_hist,
    mlx_array** out_pre_conv) {
  (void)x_h; (void)router_w_h; (void)router_bias_h;
  (void)gu_w_h; (void)gu_scales_h; (void)gu_biases_h; (void)gu_outer_scale_h;
  (void)gu_mode; (void)gu_interleaved;
  (void)dn_w_h; (void)dn_scales_h; (void)dn_biases_h; (void)dn_outer_scale_h;
  (void)dn_mode; (void)route_scale;
  (void)post_conv_w_h; (void)hist_in_h; (void)residual_h; (void)conv_taps_h;
  (void)update_hist; (void)emit_pre_conv;
  if (out_y) *out_y = nullptr;
  if (out_hist) *out_hist = nullptr;
  if (out_pre_conv) *out_pre_conv = nullptr;
  return false;
}

extern "C" bool mlx_inkling2_moe_forward_ragged_cuda(
    mlx_array* x_h,
    mlx_array* router_w_h,
    mlx_array* router_bias_h,
    mlx_array* gu_w_h,
    mlx_array* gu_scales_h,
    mlx_array* gu_biases_h,
    mlx_array* gu_outer_scale_h,
    int gu_mode,
    bool gu_interleaved,
    mlx_array* dn_w_h,
    mlx_array* dn_scales_h,
    mlx_array* dn_biases_h,
    mlx_array* dn_outer_scale_h,
    int dn_mode,
    float route_scale,
    mlx_array* post_conv_w_h,
    mlx_array* const* post_conv_hists_h,
    uint32_t num_seqs,
    bool packed_hist,
    mlx_array* cu_seqlens_h,
    mlx_array* tree_rows_h,
    mlx_array* residual_h,
    mlx_array* conv_taps_h,
    bool update_hist,
    bool emit_pre_conv,
    mlx_array** out_y,
    mlx_array** out_hist,
    mlx_array** out_pre_conv) {
  (void)x_h; (void)router_w_h; (void)router_bias_h;
  (void)gu_w_h; (void)gu_scales_h; (void)gu_biases_h; (void)gu_outer_scale_h;
  (void)gu_mode; (void)gu_interleaved;
  (void)dn_w_h; (void)dn_scales_h; (void)dn_biases_h; (void)dn_outer_scale_h;
  (void)dn_mode; (void)route_scale;
  (void)post_conv_w_h; (void)post_conv_hists_h; (void)num_seqs; (void)packed_hist;
  (void)cu_seqlens_h; (void)tree_rows_h; (void)residual_h; (void)conv_taps_h;
  (void)update_hist; (void)emit_pre_conv;
  if (out_y) *out_y = nullptr;
  if (out_hist) *out_hist = nullptr;
  if (out_pre_conv) *out_pre_conv = nullptr;
  return false;
}

#endif
