#include "mlx_cohere_asr_metal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels/steel/attn/params.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/transforms_impl.h"
#include "mlx/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"

namespace {

constexpr int kHeadDim = 160;
constexpr int kMaxSplitCrossKvLayers = 12;

// Steel / Steel-NAX cast sequence strides (`strides(2)`) to 32-bit `int` and
// multiply by up to `max(tm=48, BK=32, BQ=32)` plus `BD=160` inside a block.
// Bounding `strides(2)` below `(INT32_MAX - 160) / 64` avoids 32-bit signed
// overflow while keeping every normal strided view (such as QKV slices)
// zero-copy.
constexpr int64_t kMaxSafeSeqStride =
    (static_cast<int64_t>(std::numeric_limits<int>::max()) - kHeadDim) / 64;

bool is_supported_dtype(mlx::core::Dtype dt) {
  return dt == mlx::core::bfloat16 || dt == mlx::core::float16 ||
      dt == mlx::core::float32;
}

uint8_t dtype_slot(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) return 0u;
  if (dt == mlx::core::float16) return 1u;
  return 2u;
}

// ============================================================================
// Flat thread_local prebuilt pipeline cache keyed by MTL::Device*
// (zero per-dispatch std::string, unordered_map, mutex, or ObjC calls).
// ============================================================================

enum class CohereAsrKernel : uint8_t {
  AddScaledBiasRmsNormVec4Bf16 = 0,
  AddScaledBiasRmsNormVec4F16,
  AddScaledBiasRmsNormVec4F32,
  AddScaledBiasRmsNormScalarBf16,
  AddScaledBiasRmsNormScalarF16,
  AddScaledBiasRmsNormScalarF32,
  StackedGateBiasVec4Bf16,
  StackedGateBiasVec4F16,
  StackedGateBiasVec4F32,
  StackedGateBiasScalarBf16,
  StackedGateBiasScalarF16,
  StackedGateBiasScalarF32,
  GluDwConv1dBiasSiluBf16,
  GluDwConv1dBiasSiluF16,
  GluDwConv1dBiasSiluF32,
  DwConv1dBiasSiluBf16,
  DwConv1dBiasSiluF16,
  DwConv1dBiasSiluF32,
  QkNormRopeBf16,
  QkNormRopeF16,
  QkNormRopeF32,
  BiasSiluBf16,
  BiasSiluF16,
  BiasSiluF32,
  BiasSiluNchwFlatBf16,
  BiasSiluNchwFlatF16,
  BiasSiluNchwFlatF32,
  SplitCrossKvNormBf16,
  SplitCrossKvNormF16,
  SplitCrossKvNormF32,
  QkNormRopeKvStoreBf16,
  QkNormRopeKvStoreF16,
  QkNormRopeKvStoreF32,
  HeadRmsNormBhtdBf16,
  HeadRmsNormBhtdF16,
  HeadRmsNormBhtdF32,
  Bf16LinearM1,
  Bf16AddRmsNormLinearM1,
  Bf16EmbedRmsNormLinearM1,
  Bf16AddRmsNormGateUpSwigluM1,
  Bf16AddRmsNormLmHeadArgmaxM1S1,
  Argmax2StageS1Bf16,
  Argmax2StageS1F16,
  Argmax2StageS1F32,
  Argmax2StageS2,
  SdpaM1Bf16Bn8,
  SdpaM1Bf16Bn32,
  DitherPreemphPadF32,
  Count,
};

constexpr const char* cohere_asr_kernel_symbol(CohereAsrKernel k) {
  switch (k) {
    case CohereAsrKernel::AddScaledBiasRmsNormVec4Bf16:
      return "cohere_asr_add_scaled_bias_rmsnorm_vec4_bf16";
    case CohereAsrKernel::AddScaledBiasRmsNormVec4F16:
      return "cohere_asr_add_scaled_bias_rmsnorm_vec4_f16";
    case CohereAsrKernel::AddScaledBiasRmsNormVec4F32:
      return "cohere_asr_add_scaled_bias_rmsnorm_vec4_f32";
    case CohereAsrKernel::AddScaledBiasRmsNormScalarBf16:
      return "cohere_asr_add_scaled_bias_rmsnorm_scalar_bf16";
    case CohereAsrKernel::AddScaledBiasRmsNormScalarF16:
      return "cohere_asr_add_scaled_bias_rmsnorm_scalar_f16";
    case CohereAsrKernel::AddScaledBiasRmsNormScalarF32:
      return "cohere_asr_add_scaled_bias_rmsnorm_scalar_f32";
    case CohereAsrKernel::StackedGateBiasVec4Bf16:
      return "cohere_asr_stacked_gate_bias_vec4_bf16";
    case CohereAsrKernel::StackedGateBiasVec4F16:
      return "cohere_asr_stacked_gate_bias_vec4_f16";
    case CohereAsrKernel::StackedGateBiasVec4F32:
      return "cohere_asr_stacked_gate_bias_vec4_f32";
    case CohereAsrKernel::StackedGateBiasScalarBf16:
      return "cohere_asr_stacked_gate_bias_scalar_bf16";
    case CohereAsrKernel::StackedGateBiasScalarF16:
      return "cohere_asr_stacked_gate_bias_scalar_f16";
    case CohereAsrKernel::StackedGateBiasScalarF32:
      return "cohere_asr_stacked_gate_bias_scalar_f32";
    case CohereAsrKernel::GluDwConv1dBiasSiluBf16:
      return "cohere_asr_glu_dwconv1d_bias_silu_bf16";
    case CohereAsrKernel::GluDwConv1dBiasSiluF16:
      return "cohere_asr_glu_dwconv1d_bias_silu_f16";
    case CohereAsrKernel::GluDwConv1dBiasSiluF32:
      return "cohere_asr_glu_dwconv1d_bias_silu_f32";
    case CohereAsrKernel::DwConv1dBiasSiluBf16:
      return "cohere_asr_dwconv1d_bias_silu_bf16";
    case CohereAsrKernel::DwConv1dBiasSiluF16:
      return "cohere_asr_dwconv1d_bias_silu_f16";
    case CohereAsrKernel::DwConv1dBiasSiluF32:
      return "cohere_asr_dwconv1d_bias_silu_f32";
    case CohereAsrKernel::QkNormRopeBf16:
      return "cohere_asr_qk_norm_rope_bf16";
    case CohereAsrKernel::QkNormRopeF16:
      return "cohere_asr_qk_norm_rope_f16";
    case CohereAsrKernel::QkNormRopeF32:
      return "cohere_asr_qk_norm_rope_f32";
    case CohereAsrKernel::BiasSiluBf16:
      return "cohere_asr_bias_silu_bf16";
    case CohereAsrKernel::BiasSiluF16:
      return "cohere_asr_bias_silu_f16";
    case CohereAsrKernel::BiasSiluF32:
      return "cohere_asr_bias_silu_f32";
    case CohereAsrKernel::BiasSiluNchwFlatBf16:
      return "cohere_asr_bias_silu_nchw_flat_bf16";
    case CohereAsrKernel::BiasSiluNchwFlatF16:
      return "cohere_asr_bias_silu_nchw_flat_f16";
    case CohereAsrKernel::BiasSiluNchwFlatF32:
      return "cohere_asr_bias_silu_nchw_flat_f32";
    case CohereAsrKernel::SplitCrossKvNormBf16:
      return "cohere_asr_split_cross_kv_norm_bf16";
    case CohereAsrKernel::SplitCrossKvNormF16:
      return "cohere_asr_split_cross_kv_norm_f16";
    case CohereAsrKernel::SplitCrossKvNormF32:
      return "cohere_asr_split_cross_kv_norm_f32";
    case CohereAsrKernel::QkNormRopeKvStoreBf16:
      return "cohere_asr_qk_norm_rope_kv_store_bf16";
    case CohereAsrKernel::QkNormRopeKvStoreF16:
      return "cohere_asr_qk_norm_rope_kv_store_f16";
    case CohereAsrKernel::QkNormRopeKvStoreF32:
      return "cohere_asr_qk_norm_rope_kv_store_f32";
    case CohereAsrKernel::HeadRmsNormBhtdBf16:
      return "cohere_asr_head_rmsnorm_bhtd_bf16";
    case CohereAsrKernel::HeadRmsNormBhtdF16:
      return "cohere_asr_head_rmsnorm_bhtd_f16";
    case CohereAsrKernel::HeadRmsNormBhtdF32:
      return "cohere_asr_head_rmsnorm_bhtd_f32";
    case CohereAsrKernel::Bf16LinearM1:
      return "cohere_asr_bf16_linear_m1";
    case CohereAsrKernel::Bf16AddRmsNormLinearM1:
      return "cohere_asr_bf16_add_rmsnorm_linear_m1";
    case CohereAsrKernel::Bf16EmbedRmsNormLinearM1:
      return "cohere_asr_bf16_embed_rmsnorm_linear_m1";
    case CohereAsrKernel::Bf16AddRmsNormGateUpSwigluM1:
      return "cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1";
    case CohereAsrKernel::Bf16AddRmsNormLmHeadArgmaxM1S1:
      return "cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_s1";
    case CohereAsrKernel::Argmax2StageS1Bf16:
      return "cohere_asr_argmax_2stage_s1_bf16";
    case CohereAsrKernel::Argmax2StageS1F16:
      return "cohere_asr_argmax_2stage_s1_f16";
    case CohereAsrKernel::Argmax2StageS1F32:
      return "cohere_asr_argmax_2stage_s1_f32";
    case CohereAsrKernel::Argmax2StageS2:
      return "cohere_asr_argmax_2stage_s2";
    case CohereAsrKernel::SdpaM1Bf16Bn8:
      return "cohere_asr_sdpa_m1_bf16_bn8";
    case CohereAsrKernel::SdpaM1Bf16Bn32:
      return "cohere_asr_sdpa_m1_bf16_bn32";
    case CohereAsrKernel::DitherPreemphPadF32:
      return "cohere_asr_dither_preemph_pad_f32";
    case CohereAsrKernel::Count:
      return "";
  }
  return "";
}

inline CohereAsrKernel kernel_with_dtype(CohereAsrKernel bf16_base, mlx::core::Dtype dt) {
  return static_cast<CohereAsrKernel>(
      static_cast<uint8_t>(bf16_base) + dtype_slot(dt));
}

struct CohereAsrPipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  size_t static_tg_mem = 0u;
  size_t max_tg_mem = 0u;
  bool initialized = false;
};

const CohereAsrPipeEntry& try_get_cohere_asr_pipe_entry(
    mlx::core::metal::Device& d,
    CohereAsrKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(CohereAsrKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<CohereAsrPipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    MTL::ComputePipelineState* pipe = nullptr;
    try {
      pipe = mlx::core::fast::paged::get_prebuilt_kernel(
          d, "cohere_asr", "ops", cohere_asr_kernel_symbol(k));
    } catch (const std::exception&) {
      pipe = nullptr;
    }
    entry.pipe = pipe;
    if (pipe) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
      entry.simd_width = static_cast<uint32_t>(pipe->threadExecutionWidth());
      entry.static_tg_mem =
          static_cast<size_t>(pipe->staticThreadgroupMemoryLength());
      entry.max_tg_mem =
          static_cast<size_t>(d.mtl_device()->maxThreadgroupMemoryLength());
    }
    entry.initialized = true;
  }
  return entry;
}

inline bool pipe_entry_ok(
    const CohereAsrPipeEntry& entry,
    uint32_t min_tg_threads,
    bool require_simd32,
    size_t dynamic_tg_mem = 0u) {
  if (!entry.pipe || entry.max_tg_threads < min_tg_threads) {
    return false;
  }
  if (require_simd32 && entry.simd_width != 32u) {
    return false;
  }
  if (entry.static_tg_mem > entry.max_tg_mem ||
      dynamic_tg_mem > entry.max_tg_mem - entry.static_tg_mem) {
    return false;
  }
  return true;
}

const CohereAsrPipeEntry* select_add_scaled_bias_rmsnorm_pipe(
    mlx::core::metal::Device& d,
    mlx::core::Dtype dt,
    uint32_t axis,
    uint32_t& out_lsize) {
  const bool can_vec4 = (axis % 4u) == 0u && axis <= 4096u;
  if (can_vec4) {
    const auto& vec4_entry = try_get_cohere_asr_pipe_entry(
        d,
        kernel_with_dtype(CohereAsrKernel::AddScaledBiasRmsNormVec4Bf16, dt));
    const uint32_t axis4 = axis >> 2u;
    const uint32_t want_lsize = ((axis4 + 31u) / 32u) * 32u;
    if (pipe_entry_ok(vec4_entry, want_lsize, /*require_simd32=*/true)) {
      out_lsize = want_lsize;
      return &vec4_entry;
    }
  }

  const auto& scalar_entry = try_get_cohere_asr_pipe_entry(
      d,
      kernel_with_dtype(CohereAsrKernel::AddScaledBiasRmsNormScalarBf16, dt));
  if (!pipe_entry_ok(scalar_entry, 32u, /*require_simd32=*/true)) {
    return nullptr;
  }
  const uint32_t max_sgs =
      std::min<uint32_t>(32u, scalar_entry.max_tg_threads / 32u);
  const uint32_t want_sgs =
      std::max<uint32_t>(1u, std::min<uint32_t>(max_sgs, (axis + 31u) / 32u));
  out_lsize = want_sgs * 32u;
  return &scalar_entry;
}

const CohereAsrPipeEntry* select_sdpa_m1_bf16_pipe(
    mlx::core::metal::Device& d,
    uint32_t k_len,
    uint32_t& out_tg_threads) {
  if (k_len > 64u) {
    const auto& bn32_entry =
        try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::SdpaM1Bf16Bn32);
    if (pipe_entry_ok(bn32_entry, 1024u, /*require_simd32=*/true)) {
      out_tg_threads = 1024u;
      return &bn32_entry;
    }
  }
  const auto& bn8_entry =
      try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::SdpaM1Bf16Bn8);
  if (pipe_entry_ok(bn8_entry, 256u, /*require_simd32=*/true)) {
    out_tg_threads = 256u;
    return &bn8_entry;
  }
  return nullptr;
}

// ============================================================================
// Parameter ABIs (must match cohere_asr_ops.metal)
// ============================================================================

struct CohereAsrAddScaledBiasRmsNormParams {
  uint64_t rows;
  uint32_t axis;
  float    eps;
  float    res_scale;
  uint32_t has_bias;
  uint32_t has_scale;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrAddScaledBiasRmsNormParams) == 32,
              "CohereAsrAddScaledBiasRmsNormParams ABI");

struct CohereAsrStackedGateBiasParams {
  uint64_t rows;
  uint32_t inter;
  uint32_t has_bias;
  uint32_t is_swiglu;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrStackedGateBiasParams) == 24,
              "CohereAsrStackedGateBiasParams ABI");

struct CohereAsrDwConv1dParams {
  uint32_t B;
  uint32_t T;
  uint32_t C;
  uint32_t has_pw1_bias;
};
static_assert(sizeof(CohereAsrDwConv1dParams) == 16,
              "CohereAsrDwConv1dParams ABI");

struct CohereAsrQkNormRopeParams {
  int64_t  q_strides[3];
  int64_t  k_strides[3];
  uint32_t B;
  uint32_t T;
  uint32_t HQ;
  uint32_t HK;
  uint32_t D;
  uint32_t rot;
  float    eps;
  float    log2_base;
  float    scale;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrQkNormRopeParams) == 88,
              "CohereAsrQkNormRopeParams ABI");

struct CohereAsrBiasSiluParams {
  uint64_t rows;
  uint32_t C;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrBiasSiluParams) == 16,
              "CohereAsrBiasSiluParams ABI");

struct CohereAsrBiasSiluNchwFlatParams {
  uint64_t total_bt;
  uint32_t F;
  uint32_t C;
};
static_assert(sizeof(CohereAsrBiasSiluNchwFlatParams) == 16,
              "CohereAsrBiasSiluNchwFlatParams ABI");

struct CohereAsrSplitCrossKvNormParams {
  uint32_t B;
  uint32_t T;
  uint32_t N_dec;
  uint32_t H;
  uint32_t D;
  float    eps;
};
static_assert(sizeof(CohereAsrSplitCrossKvNormParams) == 24,
              "CohereAsrSplitCrossKvNormParams ABI");

struct CohereAsrQkNormRopeKvStoreParams {
  int64_t  q_strides[3];
  int64_t  k_strides[3];
  int64_t  v_strides[3];
  uint32_t B;
  uint32_t T;
  uint32_t HQ;
  uint32_t HKV;
  uint32_t D;
  uint32_t rot;
  uint32_t cap;
  uint32_t cache_offset;
  float    eps;
  float    log2_base;
  float    scale;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrQkNormRopeKvStoreParams) == 120,
              "CohereAsrQkNormRopeKvStoreParams ABI");

struct CohereAsrHeadRmsNormBhtdParams {
  uint32_t B;
  uint32_t T;
  uint32_t H;
  uint32_t D;
  float    eps;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrHeadRmsNormBhtdParams) == 24,
              "CohereAsrHeadRmsNormBhtdParams ABI");

struct CohereAsrBf16LinearM1Params {
  uint32_t N;
  uint32_t K;
  float    eps;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrBf16LinearM1Params) == 16,
              "CohereAsrBf16LinearM1Params ABI");

struct CohereAsrBf16EmbedRmsNormLinearM1Params {
  uint32_t V;
  uint32_t N;
  uint32_t K;
  float    eps;
  uint32_t is_signed;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrBf16EmbedRmsNormLinearM1Params) == 24,
              "CohereAsrBf16EmbedRmsNormLinearM1Params ABI");

struct CohereAsrBf16LmHeadArgmaxM1Params {
  uint32_t V;
  uint32_t K;
  uint32_t num_splits;
  uint32_t rows_per_split;
  float    eps;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrBf16LmHeadArgmaxM1Params) == 24,
              "CohereAsrBf16LmHeadArgmaxM1Params ABI");

struct CohereAsrArgmax2StageParams {
  uint64_t rows;
  uint32_t V;
  uint32_t num_splits;
  uint32_t rows_per_split;
  uint32_t _pad0;
};
static_assert(sizeof(CohereAsrArgmax2StageParams) == 24,
              "CohereAsrArgmax2StageParams ABI");

struct CohereAsrSdpaM1Bf16Params {
  uint64_t k_head_stride4;
  uint64_t v_head_stride4;
  uint32_t H;
  uint32_t gqa_factor;
  uint32_t k_len;
  uint32_t has_q_norm;
  float    scale;
  float    eps;
};
static_assert(sizeof(CohereAsrSdpaM1Bf16Params) == 40,
              "CohereAsrSdpaM1Bf16Params ABI");

struct CohereAsrDitherPreemphPadParams {
  uint64_t base_seed;
  uint32_t n;
  uint32_t pad;
  float    dither;
  float    preemph;
};
static_assert(sizeof(CohereAsrDitherPreemphPadParams) == 24,
              "CohereAsrDitherPreemphPadParams ABI");

// Zero-budget in-place output binding: preserves full intra-encoder RAW/WAR/WAW
// barriers, cross-CB fences, and Metal residency without charging persistent KV
// cache slab bytes to MLX's command-buffer size budget.
// Note: `copy_shared_buffer(..., offset=0)` preserves `arr.offset()` verbatim
// because MLX computes `new_offset = itemsize * offset + arr.offset()`.
inline mlx::core::array zero_budget_alias(const mlx::core::array& arr) {
  mlx::core::array view(mlx::core::Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(
      arr, mlx::core::Strides{1}, arr.flags(), /*data_size=*/0,
      /*offset=*/0);
  return view;
}

inline void bind_weight_zero_budget(
    mlx::core::metal::CommandEncoder& enc,
    const mlx::core::array& w,
    int slot) {
  // Use a zero-size shared-buffer alias with set_input_array_with_budget(..., 0)
  // so tied buffers bound multiple times in the same CB (e.g. tied embed_tokens
  // at Layer 0 and LM head at final layer) never trigger restore_input_budget().
  enc.set_input_array_with_budget(zero_budget_alias(w), slot, 0);
}

inline void bind_inplace_output_zero_budget(
    mlx::core::metal::CommandEncoder& enc,
    const mlx::core::array& arr,
    int slot) {
  mlx::core::array view = zero_budget_alias(arr);
  enc.set_output_array(view, slot);
}

inline mlx::core::array make_temp_array(
    mlx::core::metal::CommandEncoder& enc,
    mlx::core::Shape shape,
    mlx::core::Dtype dtype) {
  mlx::core::array tmp(std::move(shape), dtype, nullptr, {});
  tmp.set_data(mlx::core::allocator::malloc(tmp.nbytes()));
  enc.add_temporary(tmp);
  return tmp;
}

// ============================================================================
// 0. Bidirectional Steel / Steel-NAX FlashAttention (D = 160)
// ============================================================================

const char* kernel_base_name(mlx::core::Dtype dt, bool use_nax) {
  if (use_nax) {
    if (dt == mlx::core::bfloat16) {
      return "cohere_asr_steel_attn_nax_bfloat16_d160";
    }
    if (dt == mlx::core::float16) {
      return "cohere_asr_steel_attn_nax_float16_d160";
    }
    return "cohere_asr_steel_attn_nax_float32_d160";
  }
  if (dt == mlx::core::bfloat16) {
    return "cohere_asr_steel_attn_bfloat16_d160";
  }
  if (dt == mlx::core::float16) {
    return "cohere_asr_steel_attn_float16_d160";
  }
  return "cohere_asr_steel_attn_float32_d160";
}

struct SdpaD160PipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  int bq = 0;
  int bk = 0;
  int wm = 0;
  int wn = 0;
  bool use_nax = false;
  std::string hash_name;
  bool initialized = false;
};

const SdpaD160PipeEntry& try_load_sdpa_d160_variant(
    mlx::core::metal::Device& d,
    mlx::core::Dtype dt,
    bool use_nax,
    bool align_q,
    bool align_k) {
  static constexpr size_t kSlots = 2u * 3u * 2u * 2u;
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<SdpaD160PipeEntry, kSlots> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  const size_t idx =
      ((static_cast<size_t>(use_nax ? 1u : 0u) * 3u +
        static_cast<size_t>(dtype_slot(dt))) *
           2u +
       static_cast<size_t>(align_q ? 1u : 0u)) *
          2u +
      static_cast<size_t>(align_k ? 1u : 0u);
  auto& entry = cache[idx];
  if (!entry.initialized) {
    using namespace mlx::core;
    const int bq = use_nax ? 64 : 32;
    const int bk = use_nax ? 32 : 16;
    const int wm = 4;
    const int wn = (!use_nax && dt == float32) ? 2 : 1;

    const bool has_mask = false;
    const bool do_causal = false;
    const bool has_sinks = false;
    const bool save_lse = false;
    const int window_size = -1;

    metal::MTLFCList func_consts = {
        {&align_q, MTL::DataType::DataTypeBool, 200},
        {&align_k, MTL::DataType::DataTypeBool, 201},
        {&has_mask, MTL::DataType::DataTypeBool, 300},
        {&do_causal, MTL::DataType::DataTypeBool, 301},
        {&has_sinks, MTL::DataType::DataTypeBool, 302},
        {&save_lse, MTL::DataType::DataTypeBool, 303},
        {&window_size, MTL::DataType::DataTypeInt, 304},
    };

    const std::string base_name = kernel_base_name(dt, use_nax);
    entry.hash_name =
        base_name + (align_q ? "_aq1" : "_aq0") + (align_k ? "_ak1" : "_ak0");
    entry.bq = bq;
    entry.bk = bk;
    entry.wm = wm;
    entry.wn = wn;
    entry.use_nax = use_nax;

    MTL::ComputePipelineState* kernel = nullptr;
    try {
      kernel = fast::paged::get_prebuilt_kernel(
          d, "cohere_asr", "sdpa_d160", base_name, entry.hash_name, func_consts);
    } catch (const std::exception&) {
      kernel = nullptr;
    }
    if (kernel) {
      const NS::UInteger needed_threads =
          static_cast<NS::UInteger>(32) * static_cast<NS::UInteger>(wm) *
          static_cast<NS::UInteger>(wn);
      if (kernel->threadExecutionWidth() != 32 ||
          kernel->maxTotalThreadsPerThreadgroup() < needed_threads ||
          kernel->staticThreadgroupMemoryLength() >
              d.mtl_device()->maxThreadgroupMemoryLength()) {
        kernel = nullptr;
      }
    }
    entry.pipe = kernel;
    entry.initialized = true;
  }
  return entry;
}

const SdpaD160PipeEntry* try_get_sdpa_d160_kernel(
    mlx::core::metal::Device& d,
    mlx::core::Dtype dt,
    int qL,
    int kL,
    bool force_non_nax) {
  using namespace mlx::core;
  const bool want_nax = !force_non_nax && metal::is_nax_available() &&
      (env::enable_tf32() || dt != float32);
  if (want_nax) {
    const auto& nax_entry = try_load_sdpa_d160_variant(
        d, dt, /*use_nax=*/true, (qL % 64) == 0, (kL % 32) == 0);
    if (nax_entry.pipe) {
      return &nax_entry;
    }
  }
  const auto& non_nax_entry = try_load_sdpa_d160_variant(
      d, dt, /*use_nax=*/false, (qL % 32) == 0, (kL % 16) == 0);
  return non_nax_entry.pipe ? &non_nax_entry : nullptr;
}

class CohereAsrSdpaD160Metal final : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrSdpaD160Metal(
      mlx::core::Stream stream,
      float scale,
      bool emit_btd_output,
      bool use_nax)
      : UnaryPrimitive(stream),
        scale_(scale),
        emit_btd_output_(emit_btd_output),
        use_nax_(use_nax) {}

  DEFINE_NAME(CohereAsrSdpaD160Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& rhs = static_cast<const CohereAsrSdpaD160Metal&>(other);
    return scale_ == rhs.scale_ &&
        emit_btd_output_ == rhs.emit_btd_output_ &&
        use_nax_ == rhs.use_nax_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& q = inputs[0];
    if (emit_btd_output_) {
      return {mlx::core::Shape{
          q.shape(0), q.shape(2), q.shape(1) * q.shape(3)}};
    }
    return {q.shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrSdpaD160Metal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    if (inputs.size() != 3) {
      throw std::invalid_argument(
          "[CohereAsrSdpaD160Metal] Expected 3 inputs (q, k, v).");
    }
    const auto& q_pre = inputs[0];
    const auto& k_pre = inputs[1];
    const auto& v_pre = inputs[2];
    if (q_pre.ndim() != 4 || k_pre.ndim() != 4 || v_pre.ndim() != 4) {
      throw std::invalid_argument(
          "[CohereAsrSdpaD160Metal] Expected 4D inputs [B, H, L, 160].");
    }

    const Dtype dt = q_pre.dtype();
    if (!is_supported_dtype(dt) || k_pre.dtype() != dt || v_pre.dtype() != dt) {
      throw std::invalid_argument(
          "[CohereAsrSdpaD160Metal] Unsupported or mismatched input dtype.");
    }

    const int B = q_pre.shape(0);
    const int H = q_pre.shape(1);
    const int qL = q_pre.shape(2);
    const int D = q_pre.shape(3);
    const int kvH = k_pre.shape(1);
    const int kL = k_pre.shape(2);
    if (D != kHeadDim || k_pre.shape(3) != kHeadDim ||
        v_pre.shape(3) != kHeadDim || k_pre.shape(0) != B ||
        v_pre.shape(0) != B || v_pre.shape(1) != kvH ||
        v_pre.shape(2) != kL || kvH <= 0 || (H % kvH) != 0) {
      throw std::invalid_argument(
          "[CohereAsrSdpaD160Metal] Incompatible input shapes.");
    }

    const int64_t str_oH = kHeadDim;
    const int64_t str_oL = static_cast<int64_t>(H) * str_oH;
    const int64_t str_oB = static_cast<int64_t>(qL) * str_oL;

    if (out.size() == 0) {
      if (emit_btd_output_) {
        out.set_data(allocator::malloc(0));
      } else {
        array::Flags flags{
            /* bool contiguous = */ 1,
            /* bool row_contiguous = */ 0,
            /* bool col_contiguous = */ 0,
        };
        out.set_data(
            allocator::malloc(0), 0, {str_oB, str_oH, str_oL, 1}, flags);
      }
      return;
    }

    if (kL <= 0 || str_oL > kMaxSafeSeqStride ||
        qL > std::numeric_limits<int>::max() - 64 ||
        kL > std::numeric_limits<int>::max() - 32) {
      throw std::invalid_argument(
          "[CohereAsrSdpaD160Metal] Sequence length or head count out of range.");
    }

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& compute_encoder = metal::get_command_encoder(s);

    // Copy inputs only if head-dim is non-contiguous, any outer stride is
    // negative, or the sequence stride could overflow 32-bit int indexing in
    // Steel / Steel-NAX. Must run BEFORE set_compute_pipeline_state.
    std::vector<array> copies;
    copies.reserve(3);
    auto copy_unless_strided_ok = [&copies, &s, &compute_encoder](
                                      const array& arr) -> const array& {
      if (arr.strides(3) != 1 || arr.strides(0) < 0 || arr.strides(1) < 0 ||
          arr.strides(2) < 0 || arr.strides(2) > kMaxSafeSeqStride) {
        array arr_copy = contiguous_copy_gpu(arr, s);
        compute_encoder.add_temporary(arr_copy);
        copies.push_back(std::move(arr_copy));
        return copies.back();
      }
      return arr;
    };

    const array& q = copy_unless_strided_ok(q_pre);
    const array& k = copy_unless_strided_ok(k_pre);
    const array& v = copy_unless_strided_ok(v_pre);

    if (emit_btd_output_) {
      out.set_data(allocator::malloc(out.nbytes()));
    } else {
      const size_t data_size =
          static_cast<size_t>(B) * static_cast<size_t>(str_oB);
      array::Flags flags{
          /* bool contiguous = */ 1,
          /* bool row_contiguous = */ 0,
          /* bool col_contiguous = */ 0,
      };
      out.set_data(
          allocator::malloc(out.nbytes()),
          data_size,
          {str_oB, str_oH, str_oL, 1},
          flags);
    }

    const int want_bq = use_nax_ ? 64 : 32;
    const int want_bk = use_nax_ ? 32 : 16;
    const auto& entry = try_load_sdpa_d160_variant(
        d, dt, use_nax_, (qL % want_bq) == 0, (kL % want_bk) == 0);
    if (!entry.pipe) {
      throw std::runtime_error(
          "[cohere_asr] sdpa_d160 kernel " + entry.hash_name +
          " unavailable or exceeds device pipeline limits.");
    }

    MTL::ComputePipelineState* kernel = entry.pipe;
    const int bq = entry.bq;
    const int bk = entry.bk;
    const int wm = entry.wm;
    const int wn = entry.wn;
    const std::string& hash_name = entry.hash_name;

    const int NQ = (qL + bq - 1) / bq;
    const int NK = (kL + bk - 1) / bk;
    const int NQ_aligned = qL / bq;
    const int NK_aligned = kL / bk;

    mlx::steel::AttnParams params{
        /* int B = */ B,
        /* int H = */ H,
        /* int D = */ kHeadDim,

        /* int qL = */ qL,
        /* int kL = */ kL,

        /* int gqa_factor = */ H / kvH,
        /* float scale = */ scale_,

        /* int NQ = */ NQ,
        /* int NK = */ NK,

        /* int NQ_aligned = */ NQ_aligned,
        /* int NK_aligned = */ NK_aligned,

        /* int qL_rem = */ (qL - NQ_aligned * bq),
        /* int kL_rem = */ (kL - NK_aligned * bk),
        /* int qL_off = */ (kL - qL),

        /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
        /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
        /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
        /* int64_t O_strides[3] = */ {str_oB, str_oH, str_oL},
    };

    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(q, 0);
    compute_encoder.set_input_array(k, 1);
    compute_encoder.set_input_array(v, 2);
    compute_encoder.set_output_array(out, 3);
    compute_encoder.set_bytes(params, 4);

    const MTL::Size grid_dims = MTL::Size(NQ, H, B);
    const MTL::Size group_dims = MTL::Size(32, wm, wn);
    check_kernel_threadgroup_size(kernel, group_dims, hash_name);
    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  }

 private:
  float scale_;
  bool emit_btd_output_;
  bool use_nax_;
};

// ============================================================================
// A. Register-Cached Residual Add + Optional Bias + Optional Scale + RMSNorm
// ============================================================================

class CohereAsrAddScaledBiasRmsNormMetal final : public mlx::core::fast::Custom {
 public:
  CohereAsrAddScaledBiasRmsNormMetal(
      mlx::core::Stream s,
      float eps,
      float res_scale,
      bool has_bias)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrAddScaledBiasRmsNormMetal has no fallback");
               }),
        eps_(eps),
        res_scale_(res_scale),
        has_bias_(has_bias) {}

  DEFINE_NAME(CohereAsrAddScaledBiasRmsNormMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrAddScaledBiasRmsNormMetal&>(other);
    return eps_ == rhs.eps_ && res_scale_ == rhs.res_scale_ &&
        has_bias_ == rhs.has_bias_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrAddScaledBiasRmsNormMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrAddScaledBiasRmsNormMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Ensure contiguous & 16B-aligned BEFORE binding pipeline state.
    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    if (bound[0].size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t axis = static_cast<uint32_t>(bound[0].shape(-1));
    const uint64_t rows = bound[0].size() / static_cast<uint64_t>(axis);

    uint32_t lsize = 32u;
    const CohereAsrPipeEntry* chosen =
        select_add_scaled_bias_rmsnorm_pipe(d, dt, axis, lsize);
    if (!chosen) {
      throw std::runtime_error(
          "[CohereAsrAddScaledBiasRmsNormMetal] Pipeline unavailable.");
    }

    const CohereAsrAddScaledBiasRmsNormParams params{
        rows,
        axis,
        eps_,
        res_scale_,
        has_bias_ ? 1u : 0u,
        (res_scale_ != 1.0f) ? 1u : 0u,
        0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(chosen->pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    if (has_bias_) {
      enc.set_input_array_with_budget(bound[2], 2, 0);
      enc.set_input_array_with_budget(bound[3], 3, 0);
    } else {
      enc.set_bytes(dummy, 2);
      enc.set_input_array_with_budget(bound[2], 3, 0);
    }
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_bytes(params, 6);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint64_t>(rows, 1048576ull));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, 1u, 1u), MTL::Size(lsize, 1u, 1u));
  }

 private:
  float eps_;
  float res_scale_;
  bool has_bias_;
};

// ============================================================================
// B. Vectorized Stacked SwiGLU / PyTorch GLU + Optional Bias
// ============================================================================

class CohereAsrStackedGateBiasMetal final : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrStackedGateBiasMetal(
      mlx::core::Stream s,
      bool has_bias,
      bool is_swiglu)
      : UnaryPrimitive(s), has_bias_(has_bias), is_swiglu_(is_swiglu) {}

  DEFINE_NAME(CohereAsrStackedGateBiasMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const CohereAsrStackedGateBiasMetal&>(other);
    return has_bias_ == rhs.has_bias_ && is_swiglu_ == rhs.is_swiglu_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.back() = out_shape.back() / 2;
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrStackedGateBiasMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t last_dim = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t inter = last_dim >> 1u;
    const uint64_t rows = bound[0].size() / static_cast<uint64_t>(last_dim);
    const bool use_vec4 = (inter % 4u) == 0u;

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d,
        kernel_with_dtype(
            use_vec4 ? CohereAsrKernel::StackedGateBiasVec4Bf16
                     : CohereAsrKernel::StackedGateBiasScalarBf16,
            dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/false)) {
      throw std::runtime_error(
          "[CohereAsrStackedGateBiasMetal] Pipeline unavailable.");
    }

    const uint32_t width = use_vec4 ? (inter >> 2u) : inter;
    const uint32_t max_tg = std::min<uint32_t>(256u, entry.max_tg_threads & ~31u);
    const uint32_t tg_x = (rows == 1u)
        ? 32u
        : std::min<uint32_t>(max_tg, (width >= 128u) ? 128u : 64u);
    const uint32_t tg_y =
        (rows > 1u && tg_x < max_tg) ? std::max<uint32_t>(1u, std::min<uint32_t>(static_cast<uint32_t>(rows), max_tg / tg_x)) : 1u;
    const size_t grid_x = static_cast<size_t>((width + tg_x - 1u) / tg_x);
    const size_t grid_y = static_cast<size_t>(std::min<uint64_t>(
        (rows + tg_y - 1u) / tg_y, 65535ull));

    const CohereAsrStackedGateBiasParams params{
        rows,
        inter,
        has_bias_ ? 1u : 0u,
        is_swiglu_ ? 1u : 0u,
        0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    if (has_bias_) {
      enc.set_input_array_with_budget(bound[1], 1, 0);
    } else {
      enc.set_bytes(dummy, 1);
    }
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, 1u), MTL::Size(tg_x, tg_y, 1u));
  }

 private:
  bool has_bias_;
  bool is_swiglu_;
};

// ============================================================================
// C. Fused GLU + K=9 pad=4 Depthwise Conv1d + Bias + SiLU (and Standalone)
// ============================================================================

class CohereAsrDwConv1dBiasSiluMetal final : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrDwConv1dBiasSiluMetal(
      mlx::core::Stream s,
      bool fused_glu,
      bool has_pw1_bias)
      : UnaryPrimitive(s),
        fused_glu_(fused_glu),
        has_pw1_bias_(has_pw1_bias) {}

  DEFINE_NAME(CohereAsrDwConv1dBiasSiluMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrDwConv1dBiasSiluMetal&>(other);
    return fused_glu_ == rhs.fused_glu_ &&
        has_pw1_bias_ == rhs.has_pw1_bias_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& in = inputs[0];
    const auto C = fused_glu_ ? (in.shape(2) / 2) : in.shape(2);
    return {mlx::core::Shape{in.shape(0), in.shape(1), C}};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrDwConv1dBiasSiluMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t T = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t C = static_cast<uint32_t>(
        fused_glu_ ? (bound[0].shape(2) / 2) : bound[0].shape(2));
    const uint32_t C4 = C >> 2u;

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d,
        kernel_with_dtype(
            fused_glu_ ? CohereAsrKernel::GluDwConv1dBiasSiluBf16
                       : CohereAsrKernel::DwConv1dBiasSiluBf16,
            dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrDwConv1dBiasSiluMetal] Pipeline unavailable.");
    }

    const CohereAsrDwConv1dParams params{
        B,
        T,
        C,
        (fused_glu_ && has_pw1_bias_) ? 1u : 0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    if (fused_glu_ && has_pw1_bias_) {
      enc.set_input_array_with_budget(bound[1], 1, 0);
      enc.set_input_array_with_budget(bound[2], 2, 0);
      enc.set_input_array_with_budget(bound[3], 3, 0);
    } else {
      enc.set_bytes(dummy, 1);
      enc.set_input_array_with_budget(bound[1], 2, 0);
      enc.set_input_array_with_budget(bound[2], 3, 0);
    }
    enc.set_output_array(out, 4);
    enc.set_bytes(params, 5);

    const MTL::Size grid_dims((C4 + 31u) / 32u, (T + 7u) / 8u, B);
    const MTL::Size group_dims(32u, 1u, 1u);
    enc.dispatch_threadgroups(grid_dims, group_dims);
  }

 private:
  bool fused_glu_;
  bool has_pw1_bias_;
};

// ============================================================================
// D. AOT 0-Barrier Per-Head QK RMSNorm + Non-Traditional RoPE
// ============================================================================

class CohereAsrQkNormRopeMetal final : public mlx::core::fast::Custom {
 public:
  CohereAsrQkNormRopeMetal(
      mlx::core::Stream s,
      float eps,
      float log2_base,
      float scale,
      uint32_t rot)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrQkNormRopeMetal has no fallback");
               }),
        eps_(eps),
        log2_base_(log2_base),
        scale_(scale),
        rot_(rot) {}

  DEFINE_NAME(CohereAsrQkNormRopeMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const CohereAsrQkNormRopeMetal&>(other);
    return eps_ == rhs.eps_ && log2_base_ == rhs.log2_base_ &&
        scale_ == rhs.scale_ && rot_ == rhs.rot_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    return {
        mlx::core::Shape{q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
        mlx::core::Shape{k.shape(0), k.shape(2), k.shape(1), k.shape(3)},
    };
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[CohereAsrQkNormRopeMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[CohereAsrQkNormRopeMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Zero-copy strided Q/K when last-dim contiguous and outer strides >= 0.
    // All contiguous copies MUST run BEFORE set_compute_pipeline_state.
    std::optional<array> q_copy, k_copy, wq_copy, wk_copy, off_copy;
    auto copy_unless_strided_ok = [&s, &enc](
                                      const array& arr,
                                      std::optional<array>& slot) -> const array& {
      if (arr.strides(3) != 1 || arr.strides(0) < 0 || arr.strides(1) < 0 ||
          arr.strides(2) < 0) {
        slot.emplace(contiguous_copy_gpu(arr, s));
        enc.add_temporary(*slot);
        return *slot;
      }
      return arr;
    };
    auto ensure_contig_1d = [&s, &enc](
                                const array& arr,
                                std::optional<array>& slot) -> const array& {
      if (arr.flags().row_contiguous) {
        return arr;
      }
      slot.emplace(contiguous_copy_gpu(arr, s));
      enc.add_temporary(*slot);
      return *slot;
    };

    const array& q = copy_unless_strided_ok(inputs[0], q_copy);
    const array& k = copy_unless_strided_ok(inputs[1], k_copy);
    const array& wq = ensure_contig_1d(inputs[2], wq_copy);
    const array& wk = ensure_contig_1d(inputs[3], wk_copy);
    const array& offsets = ensure_contig_1d(inputs[4], off_copy);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (outputs[0].size() == 0 && outputs[1].size() == 0) {
      return;
    }

    const Dtype dt = q.dtype();
    const uint32_t B = static_cast<uint32_t>(q.shape(0));
    const uint32_t T = static_cast<uint32_t>(q.shape(1));
    const uint32_t HQ = static_cast<uint32_t>(q.shape(2));
    const uint32_t HK = static_cast<uint32_t>(k.shape(2));
    const uint32_t D = static_cast<uint32_t>(q.shape(3));

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::QkNormRopeBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrQkNormRopeMetal] Pipeline unavailable.");
    }

    const CohereAsrQkNormRopeParams params{
        {q.strides(0), q.strides(1), q.strides(2)},
        {k.strides(0), k.strides(1), k.strides(2)},
        B,
        T,
        HQ,
        HK,
        D,
        rot_,
        eps_,
        log2_base_,
        scale_,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array_with_budget(wq, 2, 0);
    enc.set_input_array_with_budget(wk, 3, 0);
    enc.set_input_array(offsets, 4);
    enc.set_output_array(outputs[0], 5);
    enc.set_output_array(outputs[1], 6);
    enc.set_bytes(params, 7);
    enc.dispatch_threadgroups(MTL::Size(HQ + HK, T, B), MTL::Size(32u, 1u, 1u));
  }

 private:
  float eps_;
  float log2_base_;
  float scale_;
  uint32_t rot_;
};

// ============================================================================
// E1. Vectorized T4 Fused Bias + SiLU
// ============================================================================

class CohereAsrBiasSiluMetal final : public mlx::core::UnaryPrimitive {
 public:
  explicit CohereAsrBiasSiluMetal(mlx::core::Stream s) : UnaryPrimitive(s) {}

  DEFINE_NAME(CohereAsrBiasSiluMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrBiasSiluMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t C = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t C4 = C >> 2u;
    const uint64_t rows = bound[0].size() / static_cast<uint64_t>(C);

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::BiasSiluBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/false)) {
      throw std::runtime_error("[CohereAsrBiasSiluMetal] Pipeline unavailable.");
    }

    const uint32_t max_tg = std::min<uint32_t>(256u, entry.max_tg_threads);
    const uint32_t tg_x = (C4 >= 64u && max_tg >= 64u) ? 64u : 32u;
    const uint32_t tg_y = std::max<uint32_t>(1u, max_tg / tg_x);
    const size_t grid_x = static_cast<size_t>((C4 + tg_x - 1u) / tg_x);
    const size_t grid_y = static_cast<size_t>(std::min<uint64_t>(
        (rows + tg_y - 1u) / tg_y, 65535ull));

    const CohereAsrBiasSiluParams params{rows, C, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array_with_budget(bound[1], 1, 0);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, 1u), MTL::Size(tg_x, tg_y, 1u));
  }
};

// ============================================================================
// E2. Fused Conv6 Bias + SiLU + NHWC->NCHW Flatten
// ============================================================================

class CohereAsrBiasSiluNchwFlatMetal final : public mlx::core::UnaryPrimitive {
 public:
  explicit CohereAsrBiasSiluNchwFlatMetal(mlx::core::Stream s)
      : UnaryPrimitive(s) {}

  DEFINE_NAME(CohereAsrBiasSiluNchwFlatMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& x = inputs[0];
    return {mlx::core::Shape{x.shape(0), x.shape(1), x.shape(2) * x.shape(3)}};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrBiasSiluNchwFlatMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint64_t total_bt =
        static_cast<uint64_t>(bound[0].shape(0)) *
        static_cast<uint64_t>(bound[0].shape(1));
    const uint32_t F = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t C = static_cast<uint32_t>(bound[0].shape(3));

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::BiasSiluNchwFlatBf16, dt));
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/false)) {
      throw std::runtime_error(
          "[CohereAsrBiasSiluNchwFlatMetal] Pipeline unavailable.");
    }

    const CohereAsrBiasSiluNchwFlatParams params{total_bt, F, C};
    const size_t grid_x = static_cast<size_t>((C + 15u) / 16u);
    const size_t grid_y = static_cast<size_t>((F + 15u) / 16u);
    const size_t grid_z =
        static_cast<size_t>(std::min<uint64_t>(total_bt, 65535ull));

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array_with_budget(bound[1], 1, 0);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, grid_z), MTL::Size(16u, 16u, 1u));
  }
};

// ============================================================================
// E3. Fused Stacked Cross-KV Split + Per-Head K RMSNorm -> Contiguous [B,H,T,D]
// ============================================================================

class CohereAsrSplitCrossKvNormMetal final : public mlx::core::fast::Custom {
 public:
  CohereAsrSplitCrossKvNormMetal(
      mlx::core::Stream s,
      int num_dec_layers,
      int num_heads,
      int head_dim,
      float eps)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrSplitCrossKvNormMetal has no fallback");
               }),
        num_dec_layers_(num_dec_layers),
        num_heads_(num_heads),
        head_dim_(head_dim),
        eps_(eps) {}

  DEFINE_NAME(CohereAsrSplitCrossKvNormMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrSplitCrossKvNormMetal&>(other);
    return num_dec_layers_ == rhs.num_dec_layers_ &&
        num_heads_ == rhs.num_heads_ && head_dim_ == rhs.head_dim_ &&
        eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& stacked = inputs[0];
    const mlx::core::Shape out_shape{
        stacked.shape(0),
        static_cast<mlx::core::ShapeElem>(num_heads_),
        stacked.shape(1),
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    return std::vector<mlx::core::Shape>(
        static_cast<size_t>(num_dec_layers_) * 2u, out_shape);
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[CohereAsrSplitCrossKvNormMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrSplitCrossKvNormMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    if (bound[0].size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t T = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t N_dec = static_cast<uint32_t>(num_dec_layers_);
    const uint32_t H = static_cast<uint32_t>(num_heads_);
    const uint32_t D = static_cast<uint32_t>(head_dim_);

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::SplitCrossKvNormBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrSplitCrossKvNormMetal] Pipeline unavailable.");
    }

    const CohereAsrSplitCrossKvNormParams params{B, T, N_dec, H, D, eps_};
    const uint32_t dummy = 0u;

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array_with_budget(bound[1], 1, 0);
    for (int i = 0; i < kMaxSplitCrossKvLayers; ++i) {
      if (i < num_dec_layers_) {
        enc.set_output_array(outputs[static_cast<size_t>(i)], 2 + i);
      } else {
        enc.set_bytes(dummy, 2 + i);
      }
    }
    for (int i = 0; i < kMaxSplitCrossKvLayers; ++i) {
      if (i < num_dec_layers_) {
        enc.set_output_array(
            outputs[static_cast<size_t>(num_dec_layers_ + i)], 14 + i);
      } else {
        enc.set_bytes(dummy, 14 + i);
      }
    }
    enc.set_bytes(params, 26);

    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>(2u * N_dec * H), T, B),
        MTL::Size(32u, 1u, 1u));
  }

 private:
  int num_dec_layers_;
  int num_heads_;
  int head_dim_;
  float eps_;
};

// ============================================================================
// F1. Fused QK RMSNorm + Non-Traditional RoPE + In-Place KV Cache Store
// ============================================================================

class CohereAsrQkNormRopeKvStoreMetal final : public mlx::core::fast::Custom {
 public:
  CohereAsrQkNormRopeKvStoreMetal(
      mlx::core::Stream s,
      int32_t cache_offset,
      float eps,
      float log2_base,
      float scale,
      uint32_t rot)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrQkNormRopeKvStoreMetal has no fallback");
               }),
        cache_offset_(cache_offset),
        eps_(eps),
        log2_base_(log2_base),
        scale_(scale),
        rot_(rot) {}

  DEFINE_NAME(CohereAsrQkNormRopeKvStoreMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrQkNormRopeKvStoreMetal&>(other);
    return cache_offset_ == rhs.cache_offset_ && eps_ == rhs.eps_ &&
        log2_base_ == rhs.log2_base_ && scale_ == rhs.scale_ &&
        rot_ == rhs.rot_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& q = inputs[0];
    return {
        mlx::core::Shape{q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
        inputs[5].shape(),
        inputs[6].shape(),
    };
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrQkNormRopeKvStoreMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrQkNormRopeKvStoreMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    if (inputs.size() != 8 || outputs.size() != 3) {
      throw std::invalid_argument(
          "[CohereAsrQkNormRopeKvStoreMetal] Expected 8 inputs and 3 outputs.");
    }
    const auto& q_in = inputs[0];
    const auto& k_in = inputs[1];
    const auto& v_in = inputs[2];
    const auto& wq_in = inputs[3];
    const auto& wk_in = inputs[4];
    const auto& k_cache_in = inputs[5];
    const auto& v_cache_in = inputs[6];
    const auto& off_in = inputs[7];

    const Dtype dt = q_in.dtype();
    if (!is_supported_dtype(dt) || q_in.ndim() != 4 || k_in.ndim() != 4 ||
        v_in.ndim() != 4 || k_cache_in.ndim() != 4 || v_cache_in.ndim() != 4 ||
        k_in.dtype() != dt || v_in.dtype() != dt || wq_in.dtype() != dt ||
        wk_in.dtype() != dt || k_cache_in.dtype() != dt ||
        v_cache_in.dtype() != dt || off_in.dtype() != int32) {
      throw std::invalid_argument(
          "[CohereAsrQkNormRopeKvStoreMetal] Invalid input rank or dtype.");
    }

    const int64_t B = q_in.shape(0);
    const int64_t T = q_in.shape(1);
    const int64_t HQ = q_in.shape(2);
    const int64_t D = q_in.shape(3);
    const int64_t HKV = k_in.shape(2);
    const int64_t cap = k_cache_in.shape(2);

    if (B < 1 || T < 1 || HQ < 1 || HKV < 1 || D < 2 ||
        k_in.shape(0) != B || k_in.shape(1) != T || k_in.shape(3) != D ||
        v_in.shape(0) != B || v_in.shape(1) != T || v_in.shape(2) != HKV ||
        v_in.shape(3) != D || k_cache_in.shape(0) != B ||
        k_cache_in.shape(1) != HKV || k_cache_in.shape(3) != D ||
        v_cache_in.shape() != k_cache_in.shape() ||
        cache_offset_ < 0 ||
        static_cast<int64_t>(cache_offset_) + T > cap) {
      throw std::invalid_argument(
          "[CohereAsrQkNormRopeKvStoreMetal] Incompatible shapes or cache bounds.");
    }

    // In-place cache safety checks: contiguous, offset 0, distinct buffers,
    // and never aliasing any read-only input.
    if (!k_cache_in.flags().row_contiguous || k_cache_in.offset() != 0 ||
        !v_cache_in.flags().row_contiguous || v_cache_in.offset() != 0) {
      throw std::invalid_argument(
          "[CohereAsrQkNormRopeKvStoreMetal] KV caches must be row-contiguous with offset 0.");
    }
    const void* kc_ptr = k_cache_in.buffer().ptr();
    const void* vc_ptr = v_cache_in.buffer().ptr();
    if (!kc_ptr || !vc_ptr || kc_ptr == vc_ptr) {
      throw std::invalid_argument(
          "[CohereAsrQkNormRopeKvStoreMetal] K and V caches must have distinct buffers.");
    }
    for (int idx : {0, 1, 2, 3, 4, 7}) {
      const void* in_ptr = inputs[static_cast<size_t>(idx)].buffer().ptr();
      if (in_ptr == kc_ptr || in_ptr == vc_ptr) {
        throw std::invalid_argument(
            "[CohereAsrQkNormRopeKvStoreMetal] KV cache aliases a read-only input.");
      }
    }

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Zero-copy strided Q/K/V when last-dim contiguous and outer strides >= 0.
    // All contiguous copies MUST run BEFORE set_compute_pipeline_state.
    std::optional<array> q_copy, k_copy, v_copy, wq_copy, wk_copy, off_copy;
    auto copy_unless_strided_ok = [&s, &enc](
                                      const array& arr,
                                      std::optional<array>& slot) -> const array& {
      if (arr.strides(3) != 1 || arr.strides(0) < 0 || arr.strides(1) < 0 ||
          arr.strides(2) < 0) {
        slot.emplace(contiguous_copy_gpu(arr, s));
        enc.add_temporary(*slot);
        return *slot;
      }
      return arr;
    };
    auto ensure_contig_1d = [&s, &enc](
                                const array& arr,
                                std::optional<array>& slot) -> const array& {
      if (arr.flags().row_contiguous) {
        return arr;
      }
      slot.emplace(contiguous_copy_gpu(arr, s));
      enc.add_temporary(*slot);
      return *slot;
    };

    const array& q = copy_unless_strided_ok(q_in, q_copy);
    const array& k = copy_unless_strided_ok(k_in, k_copy);
    const array& v = copy_unless_strided_ok(v_in, v_copy);
    const array& wq = ensure_contig_1d(wq_in, wq_copy);
    const array& wk = ensure_contig_1d(wk_in, wk_copy);
    const array& offsets = ensure_contig_1d(off_in, off_copy);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(k_cache_in);
    outputs[2].copy_shared_buffer(v_cache_in);

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::QkNormRopeKvStoreBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrQkNormRopeKvStoreMetal] Pipeline unavailable.");
    }

    const CohereAsrQkNormRopeKvStoreParams params{
        {q.strides(0), q.strides(1), q.strides(2)},
        {k.strides(0), k.strides(1), k.strides(2)},
        {v.strides(0), v.strides(1), v.strides(2)},
        static_cast<uint32_t>(B),
        static_cast<uint32_t>(T),
        static_cast<uint32_t>(HQ),
        static_cast<uint32_t>(HKV),
        static_cast<uint32_t>(D),
        rot_,
        static_cast<uint32_t>(cap),
        static_cast<uint32_t>(cache_offset_),
        eps_,
        log2_base_,
        scale_,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array(v, 2);
    bind_weight_zero_budget(enc, wq, 3);
    bind_weight_zero_budget(enc, wk, 4);
    enc.set_input_array(offsets, 5);
    enc.set_output_array(outputs[0], 6);
    bind_inplace_output_zero_budget(enc, outputs[1], 7);
    bind_inplace_output_zero_budget(enc, outputs[2], 8);
    enc.set_bytes(params, 9);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>(HQ + 2 * HKV), static_cast<size_t>(T),
                  static_cast<size_t>(B)),
        MTL::Size(32u, 1u, 1u));
  }

 private:
  int32_t cache_offset_;
  float eps_;
  float log2_base_;
  float scale_;
  uint32_t rot_;
};

// ============================================================================
// F2. Fused Per-Head RMSNorm + [B, T, H*D] -> Contiguous [B, H, T, D]
// ============================================================================

class CohereAsrHeadRmsNormBhtdMetal final : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrHeadRmsNormBhtdMetal(
      mlx::core::Stream s,
      int num_heads,
      int head_dim,
      float eps)
      : UnaryPrimitive(s),
        num_heads_(num_heads),
        head_dim_(head_dim),
        eps_(eps) {}

  DEFINE_NAME(CohereAsrHeadRmsNormBhtdMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrHeadRmsNormBhtdMetal&>(other);
    return num_heads_ == rhs.num_heads_ && head_dim_ == rhs.head_dim_ &&
        eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto& x = inputs[0];
    return {mlx::core::Shape{
        x.shape(0),
        static_cast<mlx::core::ShapeElem>(num_heads_),
        x.shape(1),
        static_cast<mlx::core::ShapeElem>(head_dim_),
    }};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrHeadRmsNormBhtdMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t T = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t H = static_cast<uint32_t>(num_heads_);
    const uint32_t D = static_cast<uint32_t>(head_dim_);

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::HeadRmsNormBhtdBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrHeadRmsNormBhtdMetal] Pipeline unavailable.");
    }

    const CohereAsrHeadRmsNormBhtdParams params{B, T, H, D, eps_, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    bind_weight_zero_budget(enc, bound[1], 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(H, T, B), MTL::Size(32u, 1u, 1u));
  }

 private:
  int num_heads_;
  int head_dim_;
  float eps_;
};

// ============================================================================
// F3. Pure-SIMD BF16 M=1 GEMV (0-budget weight)
// ============================================================================

class CohereAsrBf16LinearM1Metal final : public mlx::core::UnaryPrimitive {
 public:
  explicit CohereAsrBf16LinearM1Metal(mlx::core::Stream s)
      : UnaryPrimitive(s) {}

  DEFINE_NAME(CohereAsrBf16LinearM1Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.back() = inputs[1].shape(0);
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrBf16LinearM1Metal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t N = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[1].shape(1));

    const auto& entry =
        try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Bf16LinearM1);
    if (!pipe_entry_ok(entry, 128u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrBf16LinearM1Metal] Pipeline unavailable.");
    }

    const CohereAsrBf16LinearM1Params params{N, K, 0.0f, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    bind_weight_zero_budget(enc, bound[1], 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>((N + 3u) / 4u), 1u, 1u),
        MTL::Size(128u, 1u, 1u));
  }
};

// ============================================================================
// F4. SRAM Producer-Consumer Add + RMSNorm + BF16 M=1 GEMV
// ============================================================================

class CohereAsrBf16AddRmsNormLinearM1Metal final
    : public mlx::core::fast::Custom {
 public:
  CohereAsrBf16AddRmsNormLinearM1Metal(mlx::core::Stream s, float eps)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrBf16AddRmsNormLinearM1Metal has no fallback");
               }),
        eps_(eps) {}

  DEFINE_NAME(CohereAsrBf16AddRmsNormLinearM1Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrBf16AddRmsNormLinearM1Metal&>(other);
    return eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto y_shape = inputs[0].shape();
    y_shape.back() = inputs[3].shape(0);
    return {inputs[0].shape(), std::move(y_shape)};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrBf16AddRmsNormLinearM1Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrBf16AddRmsNormLinearM1Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (outputs[0].size() == 0 || outputs[1].size() == 0) {
      return;
    }

    const uint32_t N = static_cast<uint32_t>(bound[3].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[3].shape(1));

    const auto& entry =
        try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Bf16AddRmsNormLinearM1);
    if (!pipe_entry_ok(
            entry, 128u, /*require_simd32=*/true,
            static_cast<size_t>(K) * sizeof(uint16_t))) {
      throw std::runtime_error(
          "[CohereAsrBf16AddRmsNormLinearM1Metal] Pipeline unavailable.");
    }

    const CohereAsrBf16LinearM1Params params{N, K, eps_, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    bind_weight_zero_budget(enc, bound[3], 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_bytes(params, 6);
    enc.set_threadgroup_memory_length(
        static_cast<size_t>(K) * sizeof(uint16_t), 0);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>((N + 3u) / 4u), 1u, 1u),
        MTL::Size(128u, 1u, 1u));
  }

 private:
  float eps_;
};

// ============================================================================
// F5. SRAM Producer-Consumer Layer-0 Embed + RMSNorm + BF16 M=1 GEMV
// ============================================================================

class CohereAsrBf16EmbedRmsNormLinearM1Metal final
    : public mlx::core::fast::Custom {
 public:
  CohereAsrBf16EmbedRmsNormLinearM1Metal(mlx::core::Stream s, float eps)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrBf16EmbedRmsNormLinearM1Metal has no fallback");
               }),
        eps_(eps) {}

  DEFINE_NAME(CohereAsrBf16EmbedRmsNormLinearM1Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrBf16EmbedRmsNormLinearM1Metal&>(other);
    return eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto h_shape = inputs[0].shape();
    h_shape.push_back(inputs[1].shape(1));
    auto y_shape = inputs[0].shape();
    y_shape.push_back(inputs[3].shape(0));
    return {std::move(h_shape), std::move(y_shape)};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrBf16EmbedRmsNormLinearM1Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrBf16EmbedRmsNormLinearM1Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // `tok_id` is read as a single scalar uint32 (4B-aligned), allowing
    // zero-copy slices of multi-step `[1, wave_k]` token buffers (offset = 4*i).
    // `emb_w`, `norm_w`, and `w_nk` use 128-bit uint4 loads (16B-aligned).
    std::optional<array> tok_copy, emb_copy, norm_copy, w_copy;
    auto ensure_u32_4b = [&s, &enc](
                             const array& a,
                             std::optional<array>& slot) -> const array& {
      if (a.flags().row_contiguous && (a.offset() % 4) == 0) {
        return a;
      }
      slot.emplace(metal_helpers::ensure_aligned_contiguous(a, s, enc));
      return *slot;
    };
    auto ensure_16b = [&s, &enc](
                          const array& a,
                          std::optional<array>& slot) -> const array& {
      if (metal_helpers::is_aligned_contiguous(a)) {
        return a;
      }
      slot.emplace(metal_helpers::ensure_aligned_contiguous(a, s, enc));
      return *slot;
    };
    const array& tok_in = ensure_u32_4b(inputs[0], tok_copy);
    const array& emb_in = ensure_16b(inputs[1], emb_copy);
    const array& norm_in = ensure_16b(inputs[2], norm_copy);
    const array& w_in = ensure_16b(inputs[3], w_copy);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (outputs[0].size() == 0 || outputs[1].size() == 0) {
      return;
    }

    const uint32_t V = static_cast<uint32_t>(emb_in.shape(0));
    const uint32_t K = static_cast<uint32_t>(emb_in.shape(1));
    const uint32_t N = static_cast<uint32_t>(w_in.shape(0));
    const uint32_t is_signed = (tok_in.dtype() == int32) ? 1u : 0u;

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, CohereAsrKernel::Bf16EmbedRmsNormLinearM1);
    if (!pipe_entry_ok(
            entry, 128u, /*require_simd32=*/true,
            static_cast<size_t>(K) * sizeof(uint16_t))) {
      throw std::runtime_error(
          "[CohereAsrBf16EmbedRmsNormLinearM1Metal] Pipeline unavailable.");
    }

    const CohereAsrBf16EmbedRmsNormLinearM1Params params{
        V, N, K, eps_, is_signed, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(tok_in, 0);
    bind_weight_zero_budget(enc, emb_in, 1);
    bind_weight_zero_budget(enc, norm_in, 2);
    bind_weight_zero_budget(enc, w_in, 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_bytes(params, 6);
    enc.set_threadgroup_memory_length(
        static_cast<size_t>(K) * sizeof(uint16_t), 0);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>((N + 3u) / 4u), 1u, 1u),
        MTL::Size(128u, 1u, 1u));
  }

 private:
  float eps_;
};

// ============================================================================
// F6. Triple-Fused Add + RMSNorm + Stacked Gate/Up BF16 M=1 GEMV + SwiGLU
// ============================================================================

class CohereAsrBf16AddRmsNormGateUpSwigluM1Metal final
    : public mlx::core::fast::Custom {
 public:
  CohereAsrBf16AddRmsNormGateUpSwigluM1Metal(mlx::core::Stream s, float eps)
      : Custom(s,
               [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
                 throw std::runtime_error(
                     "CohereAsrBf16AddRmsNormGateUpSwigluM1Metal has no fallback");
               }),
        eps_(eps) {}

  DEFINE_NAME(CohereAsrBf16AddRmsNormGateUpSwigluM1Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrBf16AddRmsNormGateUpSwigluM1Metal&>(other);
    return eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto act_shape = inputs[0].shape();
    act_shape.back() = inputs[3].shape(0) / 2;
    return {inputs[0].shape(), std::move(act_shape)};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrBf16AddRmsNormGateUpSwigluM1Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[CohereAsrBf16AddRmsNormGateUpSwigluM1Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (outputs[0].size() == 0 || outputs[1].size() == 0) {
      return;
    }

    const uint32_t I = static_cast<uint32_t>(bound[3].shape(0) / 2);
    const uint32_t K = static_cast<uint32_t>(bound[3].shape(1));

    const auto& entry = try_get_cohere_asr_pipe_entry(
        d, CohereAsrKernel::Bf16AddRmsNormGateUpSwigluM1);
    if (!pipe_entry_ok(
            entry, 128u, /*require_simd32=*/true,
            static_cast<size_t>(K) * sizeof(uint16_t))) {
      throw std::runtime_error(
          "[CohereAsrBf16AddRmsNormGateUpSwigluM1Metal] Pipeline unavailable.");
    }

    const CohereAsrBf16LinearM1Params params{I, K, eps_, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    bind_weight_zero_budget(enc, bound[3], 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_bytes(params, 6);
    enc.set_threadgroup_memory_length(
        static_cast<size_t>(K) * sizeof(uint16_t), 0);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>((I + 3u) / 4u), 1u, 1u),
        MTL::Size(128u, 1u, 1u));
  }

 private:
  float eps_;
};

// ============================================================================
// F7a. Fused Final Add + RMSNorm + Tied LM Head + 2-Stage Pure-SIMD Argmax (M=1)
// ============================================================================

class CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal final
    : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal(mlx::core::Stream s, float eps)
      : UnaryPrimitive(s), eps_(eps) {}

  DEFINE_NAME(CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal&>(other);
    return eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.pop_back();
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error(
        "[CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t V = static_cast<uint32_t>(bound[3].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[3].shape(1));
    const uint32_t max_splits = std::min<uint32_t>(512u, (V + 31u) / 32u);
    const uint32_t rows_per_split = (V + max_splits - 1u) / max_splits;
    const uint32_t num_splits = (V + rows_per_split - 1u) / rows_per_split;

    const auto& s1_entry = try_get_cohere_asr_pipe_entry(
        d, CohereAsrKernel::Bf16AddRmsNormLmHeadArgmaxM1S1);
    const auto& s2_entry =
        try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Argmax2StageS2);
    if (!pipe_entry_ok(
            s1_entry, 128u, /*require_simd32=*/true,
            static_cast<size_t>(K) * sizeof(uint16_t)) ||
        !pipe_entry_ok(s2_entry, 64u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal] Pipeline unavailable.");
    }

    array partial_vals = make_temp_array(
        enc, Shape{static_cast<ShapeElem>(num_splits)}, float32);
    array partial_idxs = make_temp_array(
        enc, Shape{static_cast<ShapeElem>(num_splits)}, uint32);

    const CohereAsrBf16LmHeadArgmaxM1Params s1_params{
        V, K, num_splits, rows_per_split, eps_, 0u};
    enc.set_compute_pipeline_state(s1_entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    bind_weight_zero_budget(enc, bound[3], 3);
    enc.set_output_array(partial_vals, 4);
    enc.set_output_array(partial_idxs, 5);
    enc.set_bytes(s1_params, 6);
    enc.set_threadgroup_memory_length(
        static_cast<size_t>(K) * sizeof(uint16_t), 0);
    enc.dispatch_threadgroups(
        MTL::Size(num_splits, 1u, 1u), MTL::Size(128u, 1u, 1u));

    const CohereAsrArgmax2StageParams s2_params{
        1ull, V, num_splits, rows_per_split, 0u};
    enc.set_compute_pipeline_state(s2_entry.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(s2_params, 3);
    enc.dispatch_threadgroups(MTL::Size(1u, 1u, 1u), MTL::Size(64u, 1u, 1u));
  }

 private:
  float eps_;
};

// ============================================================================
// F7b. Standalone 2-Stage Parallel Deterministic Argmax (BF16 / FP16 / FP32)
// ============================================================================

class CohereAsrArgmax2StageMetal final : public mlx::core::UnaryPrimitive {
 public:
  explicit CohereAsrArgmax2StageMetal(mlx::core::Stream s)
      : UnaryPrimitive(s) {}

  DEFINE_NAME(CohereAsrArgmax2StageMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.pop_back();
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrArgmax2StageMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t V = static_cast<uint32_t>(bound[0].shape(-1));
    const uint64_t rows = bound[0].size() / static_cast<uint64_t>(V);
    const uint32_t max_splits = std::min<uint32_t>(512u, (V + 255u) / 256u);
    const uint32_t rows_per_split = (V + max_splits - 1u) / max_splits;
    const uint32_t num_splits = (V + rows_per_split - 1u) / rows_per_split;

    const auto& s1_entry = try_get_cohere_asr_pipe_entry(
        d, kernel_with_dtype(CohereAsrKernel::Argmax2StageS1Bf16, dt));
    const auto& s2_entry =
        try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Argmax2StageS2);
    if (!pipe_entry_ok(s1_entry, 256u, /*require_simd32=*/true) ||
        !pipe_entry_ok(s2_entry, 64u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[CohereAsrArgmax2StageMetal] Pipeline unavailable.");
    }

    const ShapeElem partial_total =
        static_cast<ShapeElem>(rows * static_cast<uint64_t>(num_splits));
    array partial_vals = make_temp_array(enc, Shape{partial_total}, float32);
    array partial_idxs = make_temp_array(enc, Shape{partial_total}, uint32);

    const CohereAsrArgmax2StageParams params{
        rows, V, num_splits, rows_per_split, 0u};
    const size_t grid_rows =
        static_cast<size_t>(std::min<uint64_t>(rows, 65535ull));

    enc.set_compute_pipeline_state(s1_entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_output_array(partial_vals, 1);
    enc.set_output_array(partial_idxs, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size(num_splits, grid_rows, 1u), MTL::Size(256u, 1u, 1u));

    enc.set_compute_pipeline_state(s2_entry.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size(grid_rows, 1u, 1u), MTL::Size(64u, 1u, 1u));
  }
};

// ============================================================================
// F8. Fused M=1 D=128 BF16 SDPA (+ Optional Per-Head Q RMSNorm, 0-budget KV)
// ============================================================================

class CohereAsrSdpaM1Bf16Metal final : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrSdpaM1Bf16Metal(
      mlx::core::Stream s,
      uint32_t num_heads,
      uint32_t k_len,
      float scale,
      bool has_q_norm,
      float norm_eps)
      : UnaryPrimitive(s),
        num_heads_(num_heads),
        k_len_(k_len),
        scale_(scale),
        has_q_norm_(has_q_norm),
        norm_eps_(norm_eps) {}

  DEFINE_NAME(CohereAsrSdpaM1Bf16Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const CohereAsrSdpaM1Bf16Metal&>(other);
    return num_heads_ == rhs.num_heads_ && k_len_ == rhs.k_len_ &&
        scale_ == rhs.scale_ && has_q_norm_ == rhs.has_q_norm_ &&
        norm_eps_ == rhs.norm_eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{
        1, 1, static_cast<mlx::core::ShapeElem>(num_heads_ * 128u)}};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[CohereAsrSdpaM1Bf16Metal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    const size_t expected_inputs = has_q_norm_ ? 4u : 3u;
    if (inputs.size() != expected_inputs) {
      throw std::invalid_argument(
          "[CohereAsrSdpaM1Bf16Metal] Unexpected input count.");
    }

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Ensure 8-byte alignment (bfloat4) & expected striding BEFORE pipeline bind.
    std::optional<array> q_copy, k_copy, v_copy, w_copy;
    auto ensure_contig_8b = [&s, &enc](
                                const array& arr,
                                std::optional<array>& slot) -> const array& {
      if (arr.flags().row_contiguous && (arr.offset() % 8) == 0) {
        return arr;
      }
      slot.emplace(contiguous_copy_gpu(arr, s));
      enc.add_temporary(*slot);
      return *slot;
    };
    auto ensure_kv_slab_8b = [&s, &enc](
                                 const array& arr,
                                 std::optional<array>& slot) -> const array& {
      if (arr.strides(3) == 1 && arr.strides(2) == 128 &&
          arr.strides(1) >= 0 && (arr.strides(1) % 4) == 0 &&
          (arr.offset() % 8) == 0) {
        return arr;
      }
      slot.emplace(contiguous_copy_gpu(arr, s));
      enc.add_temporary(*slot);
      return *slot;
    };

    const array& q = ensure_contig_8b(inputs[0], q_copy);
    const array& k = ensure_kv_slab_8b(inputs[1], k_copy);
    const array& v = ensure_kv_slab_8b(inputs[2], v_copy);
    const array* w = has_q_norm_ ? &ensure_contig_8b(inputs[3], w_copy) : nullptr;

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t kvH = static_cast<uint32_t>(k.shape(1));
    if (kvH == 0u || (num_heads_ % kvH) != 0u || k_len_ == 0u ||
        static_cast<int64_t>(k_len_) > k.shape(2) ||
        static_cast<int64_t>(k_len_) > v.shape(2)) {
      throw std::invalid_argument(
          "[CohereAsrSdpaM1Bf16Metal] Incompatible KV dimensions.");
    }

    uint32_t tg_threads = 256u;
    const CohereAsrPipeEntry* chosen =
        select_sdpa_m1_bf16_pipe(d, k_len_, tg_threads);
    if (!chosen) {
      throw std::runtime_error(
          "[CohereAsrSdpaM1Bf16Metal] Pipeline unavailable.");
    }

    const CohereAsrSdpaM1Bf16Params params{
        static_cast<uint64_t>(k.strides(1) >> 2),
        static_cast<uint64_t>(v.strides(1) >> 2),
        num_heads_,
        num_heads_ / kvH,
        k_len_,
        has_q_norm_ ? 1u : 0u,
        scale_,
        norm_eps_,
    };

    enc.set_compute_pipeline_state(chosen->pipe);
    enc.set_input_array(q, 0);
    bind_weight_zero_budget(enc, k, 1);
    bind_weight_zero_budget(enc, v, 2);
    if (w != nullptr) {
      bind_weight_zero_budget(enc, *w, 3);
    } else {
      enc.set_input_array(q, 3);
    }
    enc.set_output_array(out, 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>(num_heads_), 1u, 1u),
        MTL::Size(tg_threads, 1u, 1u));
  }

 private:
  uint32_t num_heads_;
  uint32_t k_len_;
  float scale_;
  bool has_q_norm_;
  float norm_eps_;
};

// ============================================================================
// G. Fused GPU Audio Frontend: Dither + Pre-Emphasis + Symmetric Zero-Pad
// ============================================================================

class CohereAsrDitherPreemphPadF32Metal final : public mlx::core::UnaryPrimitive {
 public:
  CohereAsrDitherPreemphPadF32Metal(
      mlx::core::Stream s,
      uint32_t pad,
      float dither,
      float preemph)
      : UnaryPrimitive(s), pad_(pad), dither_(dither), preemph_(preemph) {}

  DEFINE_NAME(CohereAsrDitherPreemphPadF32Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const CohereAsrDitherPreemphPadF32Metal&>(other);
    return pad_ == rhs.pad_ && dither_ == rhs.dither_ &&
        preemph_ == rhs.preemph_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t total =
        inputs[0].shape(0) + 2ll * static_cast<int64_t>(pad_);
    return {mlx::core::Shape{static_cast<mlx::core::ShapeElem>(total)}};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error(
        "[CohereAsrDitherPreemphPadF32Metal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    if (inputs.size() != 1) {
      throw std::invalid_argument(
          "[CohereAsrDitherPreemphPadF32Metal] Expected 1 input (pcm).");
    }

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::optional<array> pcm_copy;
    const array& pcm = [&]() -> const array& {
      if (inputs[0].flags().row_contiguous && (inputs[0].offset() % 4) == 0) {
        return inputs[0];
      }
      pcm_copy.emplace(contiguous_copy_gpu(inputs[0], s));
      enc.add_temporary(*pcm_copy);
      return *pcm_copy;
    }();

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t n = static_cast<uint32_t>(pcm.shape(0));
    const uint32_t total = n + 2u * pad_;
    const auto& entry =
        try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::DitherPreemphPadF32);
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/false)) {
      throw std::runtime_error(
          "[CohereAsrDitherPreemphPadF32Metal] Pipeline unavailable.");
    }

    const uint64_t base_seed =
        static_cast<uint64_t>(n) + 0x9E3779B97F4A7C15ULL;
    const CohereAsrDitherPreemphPadParams params{
        base_seed,
        n,
        pad_,
        dither_,
        preemph_,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(pcm, 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(params, 2);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>((total + 255u) / 256u), 1u, 1u),
        MTL::Size(256u, 1u, 1u));
  }

 private:
  uint32_t pad_;
  float dither_;
  float preemph_;
};

}  // namespace
#endif  // MLX_NODE_METAL_ENABLED

// ============================================================================
// C++ Dispatchers (clean #else stubs when Metal is disabled)
// ============================================================================

std::optional<mlx::core::array> cohere_asr_sdpa_d160_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    float scale,
    bool emit_btd_output,
    bool force_non_nax) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(scale)) {
    return std::nullopt;
  }
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    return std::nullopt;
  }
  const Dtype dt = q.dtype();
  if (!is_supported_dtype(dt) || k.dtype() != dt || v.dtype() != dt) {
    return std::nullopt;
  }

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int kvH = k.shape(1);
  const int kL = k.shape(2);
  if (D != kHeadDim || k.shape(3) != kHeadDim || v.shape(3) != kHeadDim ||
      k.shape(0) != B || v.shape(0) != B || v.shape(1) != kvH ||
      v.shape(2) != kL) {
    return std::nullopt;
  }
  if (B < 1 || H < 1 || kvH < 1 || qL < 1 || kL < 1 || (H % kvH) != 0) {
    return std::nullopt;
  }

  const int64_t hidden =
      static_cast<int64_t>(H) * static_cast<int64_t>(kHeadDim);
  if (hidden > kMaxSafeSeqStride ||
      qL > std::numeric_limits<int>::max() - 64 ||
      kL > std::numeric_limits<int>::max() - 32) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  const auto* entry =
      try_get_sdpa_d160_kernel(d, dt, qL, kL, force_non_nax);
  if (!entry) {
    return std::nullopt;
  }

  Shape out_shape = emit_btd_output
      ? Shape{B, qL, static_cast<ShapeElem>(hidden)}
      : Shape{B, H, qL, kHeadDim};
  return array(
      std::move(out_shape),
      dt,
      std::make_shared<CohereAsrSdpaD160Metal>(
          s, scale, emit_btd_output, entry->use_nax),
      {q, k, v});
#else
  (void)q;
  (void)k;
  (void)v;
  (void)scale;
  (void)emit_btd_output;
  (void)force_non_nax;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_add_scaled_bias_rmsnorm_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& w,
    float eps_f32,
    float res_scale) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps_f32) || eps_f32 < 0.0f || !std::isfinite(res_scale)) {
    return std::nullopt;
  }
  if (x.ndim() < 1 || delta.shape() != x.shape()) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || delta.dtype() != dt || w.dtype() != dt) {
    return std::nullopt;
  }
  const int64_t axis64 = x.shape(-1);
  if (axis64 < 1 || axis64 > std::numeric_limits<int32_t>::max() ||
      w.size() != static_cast<size_t>(axis64)) {
    return std::nullopt;
  }
  const size_t total = x.size();
  if (total == 0 || (total % static_cast<size_t>(axis64)) != 0) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->ndim() != 1 || bias_opt->shape(0) != axis64 ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  uint32_t lsize = 0u;
  if (!select_add_scaled_bias_rmsnorm_pipe(
          d, dt, static_cast<uint32_t>(axis64), lsize)) {
    return std::nullopt;
  }

  auto prim = std::make_shared<CohereAsrAddScaledBiasRmsNormMetal>(
      s, eps_f32, res_scale, has_bias);
  std::vector<array> in_arrs;
  in_arrs.reserve(has_bias ? 4 : 3);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }
  in_arrs.push_back(w);
  auto outs = array::make_arrays(
      {x.shape(), x.shape()}, {dt, dt}, std::move(prim), std::move(in_arrs));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)x;
  (void)delta;
  (void)bias_opt;
  (void)w;
  (void)eps_f32;
  (void)res_scale;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_stacked_gate_bias_metal(
    const mlx::core::array& stacked,
    const mlx::core::array* bias_opt,
    bool is_swiglu) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  const Dtype dt = stacked.dtype();
  if (!is_supported_dtype(dt) || stacked.ndim() < 1 || stacked.size() == 0) {
    return std::nullopt;
  }
  const int64_t last_dim = stacked.shape(-1);
  if (last_dim < 2 || (last_dim % 2) != 0 ||
      last_dim > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->ndim() != 1 || bias_opt->shape(0) != last_dim ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }

  const uint32_t inter = static_cast<uint32_t>(last_dim / 2);
  const bool use_vec4 = (inter % 4u) == 0u;
  auto& d = metal::device(s.device);
  const auto& entry = try_get_cohere_asr_pipe_entry(
      d,
      kernel_with_dtype(
          use_vec4 ? CohereAsrKernel::StackedGateBiasVec4Bf16
                   : CohereAsrKernel::StackedGateBiasScalarBf16,
          dt));
  if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/false)) {
    return std::nullopt;
  }

  Shape out_shape = stacked.shape();
  out_shape.back() = static_cast<ShapeElem>(last_dim / 2);
  std::vector<array> in_arrs;
  in_arrs.reserve(has_bias ? 2 : 1);
  in_arrs.push_back(stacked);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }
  return array(
      std::move(out_shape),
      dt,
      std::make_shared<CohereAsrStackedGateBiasMetal>(s, has_bias, is_swiglu),
      std::move(in_arrs));
#else
  (void)stacked;
  (void)bias_opt;
  (void)is_swiglu;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_glu_dwconv1d_bias_silu_metal(
    const mlx::core::array& pw1_out,
    const mlx::core::array* pw1_bias_opt,
    const mlx::core::array& dw_weight_kc,
    const mlx::core::array& dw_bias) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  const Dtype dt = pw1_out.dtype();
  if (!is_supported_dtype(dt) || pw1_out.ndim() != 3 || pw1_out.size() == 0) {
    return std::nullopt;
  }
  const int64_t B = pw1_out.shape(0);
  const int64_t T = pw1_out.shape(1);
  const int64_t C2 = pw1_out.shape(2);
  if (B < 1 || T < 1 || C2 < 8 || (C2 % 8) != 0 ||
      B > std::numeric_limits<int32_t>::max() ||
      T > std::numeric_limits<int32_t>::max() ||
      C2 > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }
  const int64_t C = C2 / 2;
  if (dw_weight_kc.ndim() != 2 || dw_weight_kc.shape(0) != 9 ||
      dw_weight_kc.shape(1) != C || dw_weight_kc.dtype() != dt ||
      dw_bias.ndim() != 1 || dw_bias.shape(0) != C || dw_bias.dtype() != dt) {
    return std::nullopt;
  }
  const bool has_pw1_bias = pw1_bias_opt != nullptr;
  if (has_pw1_bias &&
      (pw1_bias_opt->ndim() != 1 || pw1_bias_opt->shape(0) != C2 ||
       pw1_bias_opt->dtype() != dt)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::GluDwConv1dBiasSiluBf16, dt)),
          32u, /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_pw1_bias ? 4 : 3);
  in_arrs.push_back(pw1_out);
  if (has_pw1_bias) {
    in_arrs.push_back(*pw1_bias_opt);
  }
  in_arrs.push_back(dw_weight_kc);
  in_arrs.push_back(dw_bias);

  return array(
      Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(T),
            static_cast<ShapeElem>(C)},
      dt,
      std::make_shared<CohereAsrDwConv1dBiasSiluMetal>(
          s, /*fused_glu=*/true, has_pw1_bias),
      std::move(in_arrs));
#else
  (void)pw1_out;
  (void)pw1_bias_opt;
  (void)dw_weight_kc;
  (void)dw_bias;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_dwconv1d_bias_silu_metal(
    const mlx::core::array& x,
    const mlx::core::array& dw_weight_kc,
    const mlx::core::array& dw_bias) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || x.ndim() != 3 || x.size() == 0) {
    return std::nullopt;
  }
  const int64_t B = x.shape(0);
  const int64_t T = x.shape(1);
  const int64_t C = x.shape(2);
  if (B < 1 || T < 1 || C < 4 || (C % 4) != 0 ||
      B > std::numeric_limits<int32_t>::max() ||
      T > std::numeric_limits<int32_t>::max() ||
      C > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }
  if (dw_weight_kc.ndim() != 2 || dw_weight_kc.shape(0) != 9 ||
      dw_weight_kc.shape(1) != C || dw_weight_kc.dtype() != dt ||
      dw_bias.ndim() != 1 || dw_bias.shape(0) != C || dw_bias.dtype() != dt) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::DwConv1dBiasSiluBf16, dt)),
          32u, /*require_simd32=*/true)) {
    return std::nullopt;
  }

  return array(
      x.shape(),
      dt,
      std::make_shared<CohereAsrDwConv1dBiasSiluMetal>(
          s, /*fused_glu=*/false, /*has_pw1_bias=*/false),
      {x, dw_weight_kc, dw_bias});
#else
  (void)x;
  (void)dw_weight_kc;
  (void)dw_bias;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_qk_norm_rope_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& wq,
    const mlx::core::array& wk,
    const mlx::core::array& offsets,
    float eps,
    float base,
    float scale,
    int32_t rope_dims) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(base) ||
      base <= 0.0f || !std::isfinite(scale)) {
    return std::nullopt;
  }
  if (q.ndim() != 4 || k.ndim() != 4) {
    return std::nullopt;
  }
  const int B = q.shape(0);
  const int T = q.shape(1);
  const int HQ = q.shape(2);
  const int D = q.shape(3);
  const int HK = k.shape(2);
  const Dtype dt = q.dtype();
  if (!is_supported_dtype(dt) || k.dtype() != dt || wq.dtype() != dt ||
      wk.dtype() != dt) {
    return std::nullopt;
  }
  if (B < 1 || T < 1 || HQ < 1 || HK < 1 || k.shape(0) != B ||
      k.shape(1) != T || k.shape(3) != D || D <= 0 || (D % 32) != 0 ||
      D > 4096 || rope_dims <= 0 || (rope_dims % 2) != 0 || rope_dims > D) {
    return std::nullopt;
  }
  if (wq.ndim() != 1 || wq.shape(0) != D || wk.ndim() != 1 ||
      wk.shape(0) != D || offsets.ndim() != 1 || offsets.shape(0) != B ||
      offsets.dtype() != int32) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::QkNormRopeBf16, dt)),
          32u, /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const float log2_base = std::log2(base);
  auto prim = std::make_shared<CohereAsrQkNormRopeMetal>(
      s, eps, log2_base, scale, static_cast<uint32_t>(rope_dims));
  auto outs = array::make_arrays(
      {Shape{B, HQ, T, D}, Shape{B, HK, T, D}},
      {dt, dt},
      std::move(prim),
      {q, k, wq, wk, offsets});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)q;
  (void)k;
  (void)wq;
  (void)wk;
  (void)offsets;
  (void)eps;
  (void)base;
  (void)scale;
  (void)rope_dims;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_bias_silu_metal(
    const mlx::core::array& x,
    const mlx::core::array& bias) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || x.ndim() < 1 || x.size() == 0 ||
      bias.dtype() != dt || bias.ndim() != 1) {
    return std::nullopt;
  }
  const int64_t C = x.shape(-1);
  if (C < 4 || (C % 4) != 0 || C > std::numeric_limits<int32_t>::max() ||
      bias.shape(0) != C) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::BiasSiluBf16, dt)),
          32u, /*require_simd32=*/false)) {
    return std::nullopt;
  }
  return array(
      x.shape(),
      dt,
      std::make_shared<CohereAsrBiasSiluMetal>(s),
      {x, bias});
#else
  (void)x;
  (void)bias;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_bias_silu_nchw_flat_metal(
    const mlx::core::array& x,
    const mlx::core::array& bias) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || x.ndim() != 4 || x.size() == 0 ||
      bias.dtype() != dt || bias.ndim() != 1) {
    return std::nullopt;
  }
  const int64_t B = x.shape(0);
  const int64_t T = x.shape(1);
  const int64_t F = x.shape(2);
  const int64_t C = x.shape(3);
  if (B < 1 || T < 1 || F < 1 || C < 1 || bias.shape(0) != C ||
      F > std::numeric_limits<int32_t>::max() ||
      C > std::numeric_limits<int32_t>::max() ||
      F * C > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::BiasSiluNchwFlatBf16, dt)),
          256u, /*require_simd32=*/false)) {
    return std::nullopt;
  }
  return array(
      Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(T),
            static_cast<ShapeElem>(C * F)},
      dt,
      std::make_shared<CohereAsrBiasSiluNchwFlatMetal>(s),
      {x, bias});
#else
  (void)x;
  (void)bias;
  return std::nullopt;
#endif
}

std::optional<std::pair<std::vector<mlx::core::array>, std::vector<mlx::core::array>>>
cohere_asr_split_cross_kv_norm_metal(
    const mlx::core::array& stacked_kv,
    const mlx::core::array& k_norm_w,
    int num_dec_layers,
    int num_heads,
    int head_dim,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if (num_dec_layers < 1 || num_dec_layers > kMaxSplitCrossKvLayers ||
      num_heads < 1 || head_dim < 1 || head_dim > 4096) {
    return std::nullopt;
  }
  const Dtype dt = stacked_kv.dtype();
  if (!is_supported_dtype(dt) || stacked_kv.ndim() != 3 ||
      stacked_kv.size() == 0 || k_norm_w.dtype() != dt ||
      k_norm_w.ndim() != 2 || k_norm_w.shape(0) != num_dec_layers ||
      k_norm_w.shape(1) != head_dim) {
    return std::nullopt;
  }
  const int64_t expected_last =
      static_cast<int64_t>(2) * num_dec_layers * num_heads * head_dim;
  if (stacked_kv.shape(2) != expected_last || stacked_kv.shape(0) < 1 ||
      stacked_kv.shape(1) < 1) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::SplitCrossKvNormBf16, dt)),
          32u, /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const Shape out_shape{
      stacked_kv.shape(0),
      static_cast<ShapeElem>(num_heads),
      stacked_kv.shape(1),
      static_cast<ShapeElem>(head_dim),
  };
  const size_t total_outs = static_cast<size_t>(num_dec_layers) * 2u;
  auto prim = std::make_shared<CohereAsrSplitCrossKvNormMetal>(
      s, num_dec_layers, num_heads, head_dim, eps);
  auto outs = array::make_arrays(
      std::vector<Shape>(total_outs, out_shape),
      std::vector<Dtype>(total_outs, dt),
      std::move(prim),
      {stacked_kv, k_norm_w});

  std::vector<array> cross_k;
  std::vector<array> cross_v;
  cross_k.reserve(static_cast<size_t>(num_dec_layers));
  cross_v.reserve(static_cast<size_t>(num_dec_layers));
  for (int i = 0; i < num_dec_layers; ++i) {
    cross_k.push_back(std::move(outs[static_cast<size_t>(i)]));
    cross_v.push_back(std::move(outs[static_cast<size_t>(num_dec_layers + i)]));
  }
  return std::make_pair(std::move(cross_k), std::move(cross_v));
#else
  (void)stacked_kv;
  (void)k_norm_w;
  (void)num_dec_layers;
  (void)num_heads;
  (void)head_dim;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
cohere_asr_qk_norm_rope_kv_store_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    const mlx::core::array& wq,
    const mlx::core::array& wk,
    const mlx::core::array& k_cache_in,
    const mlx::core::array& v_cache_in,
    const mlx::core::array& offsets,
    int32_t cache_offset,
    float eps,
    float base,
    float scale,
    int32_t rope_dims) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(base) ||
      base <= 0.0f || !std::isfinite(scale) || cache_offset < 0) {
    return std::nullopt;
  }
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 ||
      k_cache_in.ndim() != 4 || v_cache_in.ndim() != 4) {
    return std::nullopt;
  }
  const int B = q.shape(0);
  const int T = q.shape(1);
  const int HQ = q.shape(2);
  const int D = q.shape(3);
  const int HKV = k.shape(2);
  const int cap = k_cache_in.shape(2);
  const Dtype dt = q.dtype();
  if (!is_supported_dtype(dt) || k.dtype() != dt || v.dtype() != dt ||
      wq.dtype() != dt || wk.dtype() != dt || k_cache_in.dtype() != dt ||
      v_cache_in.dtype() != dt) {
    return std::nullopt;
  }
  if (B < 1 || T < 1 || HQ < 1 || HKV < 1 || D < 2 || D > 4096 ||
      k.shape(0) != B || k.shape(1) != T || k.shape(3) != D ||
      v.shape(0) != B || v.shape(1) != T || v.shape(2) != HKV ||
      v.shape(3) != D || k_cache_in.shape(0) != B ||
      k_cache_in.shape(1) != HKV || k_cache_in.shape(3) != D ||
      v_cache_in.shape() != k_cache_in.shape() ||
      static_cast<int64_t>(cache_offset) + static_cast<int64_t>(T) >
          static_cast<int64_t>(cap)) {
    return std::nullopt;
  }
  if (rope_dims <= 0 || (rope_dims % 2) != 0 || rope_dims > D ||
      wq.ndim() != 1 || wq.shape(0) != D || wk.ndim() != 1 ||
      wk.shape(0) != D || offsets.ndim() != 1 || offsets.shape(0) != B ||
      offsets.dtype() != int32) {
    return std::nullopt;
  }
  // If caches are already materialized, verify contiguity/aliasing early so
  // callers fall back gracefully instead of throwing in eval_gpu.
  if (k_cache_in.is_available() &&
      (!k_cache_in.flags().row_contiguous || k_cache_in.offset() != 0)) {
    return std::nullopt;
  }
  if (v_cache_in.is_available() &&
      (!v_cache_in.flags().row_contiguous || v_cache_in.offset() != 0)) {
    return std::nullopt;
  }
  if (k_cache_in.is_available() && v_cache_in.is_available()) {
    const void* kc_ptr = k_cache_in.buffer().ptr();
    const void* vc_ptr = v_cache_in.buffer().ptr();
    if (!kc_ptr || !vc_ptr || kc_ptr == vc_ptr) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::QkNormRopeKvStoreBf16, dt)),
          32u, /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const float log2_base = std::log2(base);
  auto prim = std::make_shared<CohereAsrQkNormRopeKvStoreMetal>(
      s, cache_offset, eps, log2_base, scale, static_cast<uint32_t>(rope_dims));
  auto outs = array::make_arrays(
      {Shape{B, HQ, T, D}, k_cache_in.shape(), v_cache_in.shape()},
      {dt, dt, dt},
      std::move(prim),
      {q, k, v, wq, wk, k_cache_in, v_cache_in, offsets});
  return std::make_tuple(
      std::move(outs[0]), std::move(outs[1]), std::move(outs[2]));
#else
  (void)q;
  (void)k;
  (void)v;
  (void)wq;
  (void)wk;
  (void)k_cache_in;
  (void)v_cache_in;
  (void)offsets;
  (void)cache_offset;
  (void)eps;
  (void)base;
  (void)scale;
  (void)rope_dims;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_head_rmsnorm_bhtd_metal(
    const mlx::core::array& x,
    const mlx::core::array& w,
    int num_heads,
    int head_dim,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f || num_heads < 1 || head_dim < 4 ||
      (head_dim % 4) != 0 || head_dim > 4096) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || x.ndim() != 3 || x.size() == 0 ||
      w.dtype() != dt || w.ndim() != 1 || w.shape(0) != head_dim) {
    return std::nullopt;
  }
  const int64_t B = x.shape(0);
  const int64_t T = x.shape(1);
  if (B < 1 || T < 1 ||
      x.shape(2) != static_cast<int64_t>(num_heads) * head_dim) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::HeadRmsNormBhtdBf16, dt)),
          32u, /*require_simd32=*/true)) {
    return std::nullopt;
  }
  return array(
      Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(num_heads),
            static_cast<ShapeElem>(T), static_cast<ShapeElem>(head_dim)},
      dt,
      std::make_shared<CohereAsrHeadRmsNormBhtdMetal>(
          s, num_heads, head_dim, eps),
      {x, w});
#else
  (void)x;
  (void)w;
  (void)num_heads;
  (void)head_dim;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_bf16_linear_m1_metal(
    const mlx::core::array& x,
    const mlx::core::array& w_nk) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || w_nk.dtype() != bfloat16 || x.ndim() < 2 ||
      w_nk.ndim() != 2) {
    return std::nullopt;
  }
  const int64_t N = w_nk.shape(0);
  const int64_t K = w_nk.shape(1);
  if (N < 1 || K < 8 || (K % 8) != 0 ||
      N > std::numeric_limits<int32_t>::max() ||
      K > std::numeric_limits<int32_t>::max() ||
      x.shape(-1) != K || x.size() != static_cast<size_t>(K)) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Bf16LinearM1),
          128u, /*require_simd32=*/true)) {
    return std::nullopt;
  }
  Shape out_shape = x.shape();
  out_shape.back() = static_cast<ShapeElem>(N);
  return array(
      std::move(out_shape),
      bfloat16,
      std::make_shared<CohereAsrBf16LinearM1Metal>(s),
      {x, w_nk});
#else
  (void)x;
  (void)w_nk;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
    const mlx::core::array& h_in,
    const mlx::core::array& delta,
    const mlx::core::array& norm_w,
    const mlx::core::array& w_nk,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if (h_in.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      norm_w.dtype() != bfloat16 || w_nk.dtype() != bfloat16 ||
      h_in.ndim() < 2 || delta.shape() != h_in.shape() || norm_w.ndim() != 1 ||
      w_nk.ndim() != 2) {
    return std::nullopt;
  }
  const int64_t N = w_nk.shape(0);
  const int64_t K = w_nk.shape(1);
  if (N < 1 || K < 8 || (K % 8) != 0 || K > 4096 ||
      N > std::numeric_limits<int32_t>::max() ||
      norm_w.shape(0) != K || h_in.shape(-1) != K ||
      h_in.size() != static_cast<size_t>(K)) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16AddRmsNormLinearM1),
          128u, /*require_simd32=*/true,
          static_cast<size_t>(K) * sizeof(uint16_t))) {
    return std::nullopt;
  }
  Shape y_shape = h_in.shape();
  y_shape.back() = static_cast<ShapeElem>(N);
  auto prim = std::make_shared<CohereAsrBf16AddRmsNormLinearM1Metal>(s, eps);
  auto outs = array::make_arrays(
      {h_in.shape(), std::move(y_shape)},
      {bfloat16, bfloat16},
      std::move(prim),
      {h_in, delta, norm_w, w_nk});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)h_in;
  (void)delta;
  (void)norm_w;
  (void)w_nk;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
    const mlx::core::array& tok_id,
    const mlx::core::array& emb_w,
    const mlx::core::array& norm_w,
    const mlx::core::array& w_nk,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if ((tok_id.dtype() != uint32 && tok_id.dtype() != int32) ||
      tok_id.size() != 1 || emb_w.dtype() != bfloat16 ||
      norm_w.dtype() != bfloat16 || w_nk.dtype() != bfloat16 ||
      emb_w.ndim() != 2 || norm_w.ndim() != 1 || w_nk.ndim() != 2) {
    return std::nullopt;
  }
  const int64_t V = emb_w.shape(0);
  const int64_t K = emb_w.shape(1);
  const int64_t N = w_nk.shape(0);
  if (V < 1 || N < 1 || K < 8 || (K % 8) != 0 || K > 4096 ||
      V > std::numeric_limits<int32_t>::max() ||
      N > std::numeric_limits<int32_t>::max() ||
      norm_w.shape(0) != K || w_nk.shape(1) != K) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16EmbedRmsNormLinearM1),
          128u, /*require_simd32=*/true,
          static_cast<size_t>(K) * sizeof(uint16_t))) {
    return std::nullopt;
  }
  Shape h_shape = tok_id.shape();
  h_shape.push_back(static_cast<ShapeElem>(K));
  Shape y_shape = tok_id.shape();
  y_shape.push_back(static_cast<ShapeElem>(N));
  auto prim = std::make_shared<CohereAsrBf16EmbedRmsNormLinearM1Metal>(s, eps);
  auto outs = array::make_arrays(
      {std::move(h_shape), std::move(y_shape)},
      {bfloat16, bfloat16},
      std::move(prim),
      {tok_id, emb_w, norm_w, w_nk});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)tok_id;
  (void)emb_w;
  (void)norm_w;
  (void)w_nk;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
    const mlx::core::array& h_in,
    const mlx::core::array& delta,
    const mlx::core::array& norm_w,
    const mlx::core::array& w_gate_up_nk,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if (h_in.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      norm_w.dtype() != bfloat16 || w_gate_up_nk.dtype() != bfloat16 ||
      h_in.ndim() < 2 || delta.shape() != h_in.shape() || norm_w.ndim() != 1 ||
      w_gate_up_nk.ndim() != 2) {
    return std::nullopt;
  }
  const int64_t N2 = w_gate_up_nk.shape(0);
  const int64_t K = w_gate_up_nk.shape(1);
  if (N2 < 2 || (N2 % 2) != 0 || K < 8 || (K % 8) != 0 || K > 4096 ||
      N2 > std::numeric_limits<int32_t>::max() ||
      norm_w.shape(0) != K || h_in.shape(-1) != K ||
      h_in.size() != static_cast<size_t>(K)) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16AddRmsNormGateUpSwigluM1),
          128u, /*require_simd32=*/true,
          static_cast<size_t>(K) * sizeof(uint16_t))) {
    return std::nullopt;
  }
  Shape act_shape = h_in.shape();
  act_shape.back() = static_cast<ShapeElem>(N2 / 2);
  auto prim =
      std::make_shared<CohereAsrBf16AddRmsNormGateUpSwigluM1Metal>(s, eps);
  auto outs = array::make_arrays(
      {h_in.shape(), std::move(act_shape)},
      {bfloat16, bfloat16},
      std::move(prim),
      {h_in, delta, norm_w, w_gate_up_nk});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)h_in;
  (void)delta;
  (void)norm_w;
  (void)w_gate_up_nk;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array>
cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
    const mlx::core::array& h_in,
    const mlx::core::array& delta,
    const mlx::core::array& norm_w,
    const mlx::core::array& emb_w,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if (h_in.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      norm_w.dtype() != bfloat16 || emb_w.dtype() != bfloat16 ||
      h_in.ndim() < 2 || delta.shape() != h_in.shape() || norm_w.ndim() != 1 ||
      emb_w.ndim() != 2) {
    return std::nullopt;
  }
  const int64_t V = emb_w.shape(0);
  const int64_t K = emb_w.shape(1);
  if (V < 1 || K < 8 || (K % 8) != 0 || K > 4096 ||
      V > std::numeric_limits<int32_t>::max() ||
      norm_w.shape(0) != K || h_in.shape(-1) != K ||
      h_in.size() != static_cast<size_t>(K)) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16AddRmsNormLmHeadArgmaxM1S1),
          128u, /*require_simd32=*/true,
          static_cast<size_t>(K) * sizeof(uint16_t)) ||
      !pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Argmax2StageS2),
          64u, /*require_simd32=*/true)) {
    return std::nullopt;
  }
  Shape out_shape = h_in.shape();
  out_shape.pop_back();
  return array(
      std::move(out_shape),
      uint32,
      std::make_shared<CohereAsrBf16AddRmsNormLmHeadArgmaxM1Metal>(s, eps),
      {h_in, delta, norm_w, emb_w});
#else
  (void)h_in;
  (void)delta;
  (void)norm_w;
  (void)emb_w;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_argmax_2stage_metal(
    const mlx::core::array& x) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || x.ndim() < 1 || x.size() == 0) {
    return std::nullopt;
  }
  const int64_t V = x.shape(-1);
  if (V < 1 || V > std::numeric_limits<int32_t>::max() ||
      (x.size() % static_cast<size_t>(V)) != 0) {
    return std::nullopt;
  }
  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, kernel_with_dtype(CohereAsrKernel::Argmax2StageS1Bf16, dt)),
          256u, /*require_simd32=*/true) ||
      !pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Argmax2StageS2),
          64u, /*require_simd32=*/true)) {
    return std::nullopt;
  }
  Shape out_shape = x.shape();
  out_shape.pop_back();
  return array(
      std::move(out_shape),
      uint32,
      std::make_shared<CohereAsrArgmax2StageMetal>(s),
      {x});
#else
  (void)x;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_sdpa_m1_bf16_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    int32_t k_len,
    float scale,
    const mlx::core::array* q_norm_w_opt,
    float norm_eps) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(scale) || k_len < 1) {
    return std::nullopt;
  }
  if (q.dtype() != bfloat16 || k.dtype() != bfloat16 || v.dtype() != bfloat16) {
    return std::nullopt;
  }
  if (k.ndim() != 4 || v.ndim() != 4 || k.shape(0) != 1 || v.shape(0) != 1 ||
      k.shape(3) != 128 || v.shape(3) != 128) {
    return std::nullopt;
  }
  const int64_t kvH = k.shape(1);
  if (kvH < 1 || v.shape(1) != kvH || k.shape(2) < k_len || v.shape(2) < k_len) {
    return std::nullopt;
  }

  int64_t H = 0;
  if (q.ndim() == 3) {
    if (q.shape(0) != 1 || q.shape(1) != 1 || q.shape(2) < 128 ||
        (q.shape(2) % 128) != 0) {
      return std::nullopt;
    }
    H = q.shape(2) / 128;
  } else if (q.ndim() == 4) {
    if (q.shape(0) != 1 || q.shape(2) != 1 || q.shape(3) != 128 ||
        q.shape(1) < 1) {
      return std::nullopt;
    }
    H = q.shape(1);
  } else {
    return std::nullopt;
  }

  if (H < 1 || (H % kvH) != 0 || H > std::numeric_limits<int32_t>::max() ||
      H * 128 > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }

  const bool has_q_norm = q_norm_w_opt != nullptr;
  if (has_q_norm) {
    if (!std::isfinite(norm_eps) || norm_eps < 0.0f ||
        q_norm_w_opt->dtype() != bfloat16 || q_norm_w_opt->ndim() != 1 ||
        q_norm_w_opt->shape(0) != 128) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  uint32_t tg_threads = 0u;
  if (!select_sdpa_m1_bf16_pipe(d, static_cast<uint32_t>(k_len), tg_threads)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_q_norm ? 4u : 3u);
  in_arrs.push_back(q);
  in_arrs.push_back(k);
  in_arrs.push_back(v);
  if (has_q_norm) {
    in_arrs.push_back(*q_norm_w_opt);
  }

  return array(
      Shape{1, 1, static_cast<ShapeElem>(H * 128)},
      bfloat16,
      std::make_shared<CohereAsrSdpaM1Bf16Metal>(
          s,
          static_cast<uint32_t>(H),
          static_cast<uint32_t>(k_len),
          scale,
          has_q_norm,
          has_q_norm ? norm_eps : 0.0f),
      std::move(in_arrs));
#else
  (void)q;
  (void)k;
  (void)v;
  (void)k_len;
  (void)scale;
  (void)q_norm_w_opt;
  (void)norm_eps;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> cohere_asr_dither_preemph_pad_f32_metal(
    const mlx::core::array& pcm,
    int32_t pad,
    float dither,
    float preemph) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (pcm.ndim() != 1 || pcm.dtype() != float32 || pcm.size() == 0) {
    return std::nullopt;
  }
  if (pad < 0 || !std::isfinite(dither) || !std::isfinite(preemph)) {
    return std::nullopt;
  }
  const uint64_t n = static_cast<uint64_t>(pcm.shape(0));
  const uint64_t pad64 = static_cast<uint64_t>(pad);
  const uint64_t total = n + 2ull * pad64;
  if (n > std::numeric_limits<uint32_t>::max() ||
      total > std::numeric_limits<uint32_t>::max() ||
      total > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::DitherPreemphPadF32),
          256u, /*require_simd32=*/false)) {
    return std::nullopt;
  }

  return array(
      Shape{static_cast<ShapeElem>(total)},
      float32,
      std::make_shared<CohereAsrDitherPreemphPadF32Metal>(
          s, static_cast<uint32_t>(pad), dither, preemph),
      {pcm});
#else
  (void)pcm;
  (void)pad;
  (void)dither;
  (void)preemph;
  return std::nullopt;
#endif
}

bool cohere_asr_bf16_decode_m1_available_metal(
    int hidden_size,
    int intermediate_size,
    int head_dim) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return false;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return false;
  }
  if (hidden_size < 8 || (hidden_size % 8) != 0 || hidden_size > 4096 ||
      intermediate_size < 4 || (intermediate_size % 4) != 0 ||
      head_dim < 4 || (head_dim % 4) != 0 || head_dim > 4096) {
    return false;
  }
  auto& d = metal::device(s.device);
  const size_t dyn_tg_mem = static_cast<size_t>(hidden_size) * sizeof(uint16_t);
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16EmbedRmsNormLinearM1),
          128u, /*require_simd32=*/true, dyn_tg_mem)) {
    return false;
  }
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::QkNormRopeKvStoreBf16),
          32u, /*require_simd32=*/true)) {
    return false;
  }
  if (head_dim == 128) {
    if (!pipe_entry_ok(
            try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::SdpaM1Bf16Bn8),
            256u, /*require_simd32=*/true)) {
      return false;
    }
  } else if (!pipe_entry_ok(
                 try_get_cohere_asr_pipe_entry(
                     d, CohereAsrKernel::HeadRmsNormBhtdBf16),
                 32u, /*require_simd32=*/true)) {
    return false;
  }
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Bf16LinearM1),
          128u, /*require_simd32=*/true)) {
    return false;
  }
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16AddRmsNormLinearM1),
          128u, /*require_simd32=*/true, dyn_tg_mem)) {
    return false;
  }
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16AddRmsNormGateUpSwigluM1),
          128u, /*require_simd32=*/true, dyn_tg_mem)) {
    return false;
  }
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(
              d, CohereAsrKernel::Bf16AddRmsNormLmHeadArgmaxM1S1),
          128u, /*require_simd32=*/true, dyn_tg_mem)) {
    return false;
  }
  if (!pipe_entry_ok(
          try_get_cohere_asr_pipe_entry(d, CohereAsrKernel::Argmax2StageS2),
          64u, /*require_simd32=*/true)) {
    return false;
  }
  return true;
#else
  (void)hidden_size;
  (void)intermediate_size;
  (void)head_dim;
  return false;
#endif
}

// ============================================================================
// C FFI wrappers
// ============================================================================

extern "C" {

mlx_array* mlx_cohere_asr_sdpa_d160_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* v,
    float scale,
    bool emit_btd_output,
    bool force_non_nax) {
  try {
    if (!q || !k || !v) {
      return nullptr;
    }
    auto out = cohere_asr_sdpa_d160_metal(
        *reinterpret_cast<const mlx::core::array*>(q),
        *reinterpret_cast<const mlx::core::array*>(k),
        *reinterpret_cast<const mlx::core::array*>(v),
        scale,
        emit_btd_output,
        force_non_nax);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_sdpa_d160_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

bool mlx_cohere_asr_qk_norm_rope_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* wq,
    mlx_array* wk,
    mlx_array* offsets,
    float eps,
    float base,
    float scale,
    int32_t rope_dims,
    mlx_array** out_q,
    mlx_array** out_k) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  try {
    if (!q || !k || !wq || !wk || !offsets || !out_q || !out_k) {
      return false;
    }
    auto outs = cohere_asr_qk_norm_rope_metal(
        *reinterpret_cast<const mlx::core::array*>(q),
        *reinterpret_cast<const mlx::core::array*>(k),
        *reinterpret_cast<const mlx::core::array*>(wq),
        *reinterpret_cast<const mlx::core::array*>(wk),
        *reinterpret_cast<const mlx::core::array*>(offsets),
        eps,
        base,
        scale,
        rope_dims);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->first)));
    *out_k = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_qk_norm_rope_metal error: "
              << e.what() << std::endl;
    return false;
  }
}

mlx_array* mlx_cohere_asr_glu_dwconv1d_bias_silu_metal(
    mlx_array* pw1_out,
    mlx_array* pw1_bias_opt,
    mlx_array* dw_weight_kc,
    mlx_array* dw_bias) {
  try {
    if (!pw1_out || !dw_weight_kc || !dw_bias) {
      return nullptr;
    }
    auto out = cohere_asr_glu_dwconv1d_bias_silu_metal(
        *reinterpret_cast<const mlx::core::array*>(pw1_out),
        pw1_bias_opt ? reinterpret_cast<const mlx::core::array*>(pw1_bias_opt)
                     : nullptr,
        *reinterpret_cast<const mlx::core::array*>(dw_weight_kc),
        *reinterpret_cast<const mlx::core::array*>(dw_bias));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_glu_dwconv1d_bias_silu_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_dwconv1d_bias_silu_metal(
    mlx_array* x,
    mlx_array* dw_weight_kc,
    mlx_array* dw_bias) {
  try {
    if (!x || !dw_weight_kc || !dw_bias) {
      return nullptr;
    }
    auto out = cohere_asr_dwconv1d_bias_silu_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(dw_weight_kc),
        *reinterpret_cast<const mlx::core::array*>(dw_bias));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_dwconv1d_bias_silu_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_bias_silu_metal(mlx_array* x, mlx_array* bias) {
  try {
    if (!x || !bias) {
      return nullptr;
    }
    auto out = cohere_asr_bias_silu_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(bias));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_bias_silu_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_bias_silu_nchw_flat_metal(
    mlx_array* x,
    mlx_array* bias) {
  try {
    if (!x || !bias) {
      return nullptr;
    }
    auto out = cohere_asr_bias_silu_nchw_flat_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(bias));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_bias_silu_nchw_flat_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

bool mlx_cohere_asr_qk_norm_rope_kv_store_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* v,
    mlx_array* wq,
    mlx_array* wk,
    mlx_array* k_cache_in,
    mlx_array* v_cache_in,
    mlx_array* offsets,
    int32_t cache_offset,
    float eps,
    float base,
    float scale,
    int32_t rope_dims,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
  try {
    if (!q || !k || !v || !wq || !wk || !k_cache_in || !v_cache_in || !offsets ||
        !out_q || !out_k_cache || !out_v_cache) {
      return false;
    }
    auto outs = cohere_asr_qk_norm_rope_kv_store_metal(
        *reinterpret_cast<const mlx::core::array*>(q),
        *reinterpret_cast<const mlx::core::array*>(k),
        *reinterpret_cast<const mlx::core::array*>(v),
        *reinterpret_cast<const mlx::core::array*>(wq),
        *reinterpret_cast<const mlx::core::array*>(wk),
        *reinterpret_cast<const mlx::core::array*>(k_cache_in),
        *reinterpret_cast<const mlx::core::array*>(v_cache_in),
        *reinterpret_cast<const mlx::core::array*>(offsets),
        cache_offset,
        eps,
        base,
        scale,
        rope_dims);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<0>(*outs))));
    *out_k_cache = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_v_cache = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_qk_norm_rope_kv_store_metal error: "
              << e.what() << std::endl;
    return false;
  }
}

mlx_array* mlx_cohere_asr_head_rmsnorm_bhtd_metal(
    mlx_array* x,
    mlx_array* w,
    int32_t num_heads,
    int32_t head_dim,
    float eps) {
  try {
    if (!x || !w) {
      return nullptr;
    }
    auto out = cohere_asr_head_rmsnorm_bhtd_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(w),
        num_heads,
        head_dim,
        eps);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_head_rmsnorm_bhtd_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_bf16_linear_m1_metal(
    mlx_array* x,
    mlx_array* w_nk) {
  try {
    if (!x || !w_nk) {
      return nullptr;
    }
    auto out = cohere_asr_bf16_linear_m1_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(w_nk));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_bf16_linear_m1_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

bool mlx_cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
    mlx_array* h_in,
    mlx_array* delta,
    mlx_array* norm_w,
    mlx_array* w_nk,
    float eps,
    mlx_array** out_h,
    mlx_array** out_y) {
  if (out_h) *out_h = nullptr;
  if (out_y) *out_y = nullptr;
  try {
    if (!h_in || !delta || !norm_w || !w_nk || !out_h || !out_y) {
      return false;
    }
    auto outs = cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
        *reinterpret_cast<const mlx::core::array*>(h_in),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(norm_w),
        *reinterpret_cast<const mlx::core::array*>(w_nk),
        eps);
    if (!outs.has_value()) {
      return false;
    }
    *out_h = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->first)));
    *out_y = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_bf16_add_rmsnorm_linear_m1_metal error: "
              << e.what() << std::endl;
    return false;
  }
}

bool mlx_cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
    mlx_array* tok_id,
    mlx_array* emb_w,
    mlx_array* norm_w,
    mlx_array* w_nk,
    float eps,
    mlx_array** out_h0,
    mlx_array** out_y) {
  if (out_h0) *out_h0 = nullptr;
  if (out_y) *out_y = nullptr;
  try {
    if (!tok_id || !emb_w || !norm_w || !w_nk || !out_h0 || !out_y) {
      return false;
    }
    auto outs = cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
        *reinterpret_cast<const mlx::core::array*>(tok_id),
        *reinterpret_cast<const mlx::core::array*>(emb_w),
        *reinterpret_cast<const mlx::core::array*>(norm_w),
        *reinterpret_cast<const mlx::core::array*>(w_nk),
        eps);
    if (!outs.has_value()) {
      return false;
    }
    *out_h0 = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->first)));
    *out_y = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_bf16_embed_rmsnorm_linear_m1_metal error: "
              << e.what() << std::endl;
    return false;
  }
}

bool mlx_cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
    mlx_array* h_in,
    mlx_array* delta,
    mlx_array* norm_w,
    mlx_array* w_gate_up_nk,
    float eps,
    mlx_array** out_h,
    mlx_array** out_act) {
  if (out_h) *out_h = nullptr;
  if (out_act) *out_act = nullptr;
  try {
    if (!h_in || !delta || !norm_w || !w_gate_up_nk || !out_h || !out_act) {
      return false;
    }
    auto outs = cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
        *reinterpret_cast<const mlx::core::array*>(h_in),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(norm_w),
        *reinterpret_cast<const mlx::core::array*>(w_gate_up_nk),
        eps);
    if (!outs.has_value()) {
      return false;
    }
    *out_h = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->first)));
    *out_act = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    std::cerr
        << "[cohere_asr] mlx_cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal error: "
        << e.what() << std::endl;
    return false;
  }
}

mlx_array* mlx_cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
    mlx_array* h_in,
    mlx_array* delta,
    mlx_array* norm_w,
    mlx_array* emb_w,
    float eps) {
  try {
    if (!h_in || !delta || !norm_w || !emb_w) {
      return nullptr;
    }
    auto out = cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
        *reinterpret_cast<const mlx::core::array*>(h_in),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(norm_w),
        *reinterpret_cast<const mlx::core::array*>(emb_w),
        eps);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr
        << "[cohere_asr] mlx_cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal error: "
        << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_argmax_2stage_metal(mlx_array* x) {
  try {
    if (!x) {
      return nullptr;
    }
    auto out = cohere_asr_argmax_2stage_metal(
        *reinterpret_cast<const mlx::core::array*>(x));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_argmax_2stage_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_sdpa_m1_bf16_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* v,
    int32_t k_len,
    float scale,
    mlx_array* q_norm_w_opt,
    float norm_eps) {
  try {
    if (!q || !k || !v) {
      return nullptr;
    }
    auto out = cohere_asr_sdpa_m1_bf16_metal(
        *reinterpret_cast<const mlx::core::array*>(q),
        *reinterpret_cast<const mlx::core::array*>(k),
        *reinterpret_cast<const mlx::core::array*>(v),
        k_len,
        scale,
        q_norm_w_opt ? reinterpret_cast<const mlx::core::array*>(q_norm_w_opt)
                     : nullptr,
        norm_eps);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_sdpa_m1_bf16_metal error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_cohere_asr_dither_preemph_pad_f32(
    mlx_array* pcm,
    int32_t pad,
    float dither,
    float preemph) {
  try {
    if (!pcm) {
      return nullptr;
    }
    auto out = cohere_asr_dither_preemph_pad_f32_metal(
        *reinterpret_cast<const mlx::core::array*>(pcm), pad, dither, preemph);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[cohere_asr] mlx_cohere_asr_dither_preemph_pad_f32 error: "
              << e.what() << std::endl;
    return nullptr;
  }
}

}  // extern "C"
