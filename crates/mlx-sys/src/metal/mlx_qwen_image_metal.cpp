#include "mlx_qwen_image_metal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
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
#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/transforms_impl.h"
#include "mlx/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"

namespace {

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
// ============================================================================

enum class QwenImageKernel : uint8_t {
  // Universal M1-M5 kernels (49)
  LnModBf16 = 0,
  LnModF16,
  LnModF32,
  LnMod3072Bf16,
  LnMod3072I8Bf16,
  GatedAddLnModBf16,
  GatedAddLnModF16,
  GatedAddLnModF32,
  GatedAddLnMod3072Bf16,
  GatedAddLnMod3072I8Bf16,
  JointQkvNormRopeBf16,
  JointQkvNormRopeF16,
  JointQkvNormRopeF32,
  BiasGeluApproxBf16,
  BiasGeluApproxF16,
  BiasGeluApproxF32,
  VisionQkvRopeSplitBf16,
  VisionQkvRopeSplitF16,
  VisionQkvRopeSplitF32,
  LmQkvMropeSplitBf16,
  LmQkvMropeSplitF16,
  LmQkvMropeSplitF32,
  VaeRmsNormSiluBf16,
  VaeRmsNormSiluF16,
  VaeRmsNormSiluF32,
  ToRgbU8Bf16,
  ToRgbU8F16,
  ToRgbU8F32,
  // Qwen-Image-2.1 universal M1-M5 kernels (21)
  V21LnModBf16,
  V21LnModF16,
  V21LnModF32,
  V21LnMod4096Bf16,
  V21LnMod4096I8Bf16,
  V21TanhGatedAddLnModBf16,
  V21TanhGatedAddLnModF16,
  V21TanhGatedAddLnModF32,
  V21TanhGatedAddLnMod4096Bf16,
  V21TanhGatedAddLnMod4096I8Bf16,
  V21QkvNormRopeBf16,
  V21QkvNormRopeF16,
  V21QkvNormRopeF32,
  V21BhsdToI8Bf16,
  V21LmQkNormMropeBf16,
  V21LmQkNormMropeF16,
  V21LmQkNormMropeF32,
  V21Q8GemmSimdBf16,
  V21Q8GemmSimdSwigluBf16,
  V21Q8GemvSimdBf16,
  V21Q8GemvSimdSwigluBf16,
  // Apple10+ Metal 4 NAX BF16 kernels (12)
  LoraAddmmNaxBf16,
  LoraAddmmGeluNaxBf16,
  LoraAddmmM32NaxBf16,
  LoraAddmmM32GeluNaxBf16,
  Int8LoraDownNaxBf16,
  SdpaD384NaxBf16,
  SdpaD768NaxBf16,
  SdpaD1152NaxBf16,
  Conv2d3x3NaxBf16,
  Conv2d3x3NaxC144Bf16,
  Upsample2xConv2d3x3NaxBf16,
  Conv2d3x3SmallOutNaxBf16,
  Count,
};
static_assert(
    static_cast<size_t>(QwenImageKernel::Count) == 61u,
    "QwenImageKernel must cover all 61 qwen_image metallib kernels");

constexpr const char* qwen_image_kernel_symbol(QwenImageKernel k) {
  switch (k) {
    case QwenImageKernel::LnModBf16:
      return "qwen_image_ln_mod_bf16";
    case QwenImageKernel::LnModF16:
      return "qwen_image_ln_mod_f16";
    case QwenImageKernel::LnModF32:
      return "qwen_image_ln_mod_f32";
    case QwenImageKernel::LnMod3072Bf16:
      return "qwen_image_ln_mod_3072_bf16";
    case QwenImageKernel::LnMod3072I8Bf16:
      return "qwen_image_ln_mod_3072_i8_bf16";
    case QwenImageKernel::GatedAddLnModBf16:
      return "qwen_image_gated_add_ln_mod_bf16";
    case QwenImageKernel::GatedAddLnModF16:
      return "qwen_image_gated_add_ln_mod_f16";
    case QwenImageKernel::GatedAddLnModF32:
      return "qwen_image_gated_add_ln_mod_f32";
    case QwenImageKernel::GatedAddLnMod3072Bf16:
      return "qwen_image_gated_add_ln_mod_3072_bf16";
    case QwenImageKernel::GatedAddLnMod3072I8Bf16:
      return "qwen_image_gated_add_ln_mod_3072_i8_bf16";
    case QwenImageKernel::JointQkvNormRopeBf16:
      return "qwen_image_joint_qkv_norm_rope_bf16";
    case QwenImageKernel::JointQkvNormRopeF16:
      return "qwen_image_joint_qkv_norm_rope_f16";
    case QwenImageKernel::JointQkvNormRopeF32:
      return "qwen_image_joint_qkv_norm_rope_f32";
    case QwenImageKernel::BiasGeluApproxBf16:
      return "qwen_image_bias_gelu_approx_bf16";
    case QwenImageKernel::BiasGeluApproxF16:
      return "qwen_image_bias_gelu_approx_f16";
    case QwenImageKernel::BiasGeluApproxF32:
      return "qwen_image_bias_gelu_approx_f32";
    case QwenImageKernel::VisionQkvRopeSplitBf16:
      return "qwen_image_vision_qkv_rope_split_bf16";
    case QwenImageKernel::VisionQkvRopeSplitF16:
      return "qwen_image_vision_qkv_rope_split_f16";
    case QwenImageKernel::VisionQkvRopeSplitF32:
      return "qwen_image_vision_qkv_rope_split_f32";
    case QwenImageKernel::LmQkvMropeSplitBf16:
      return "qwen_image_lm_qkv_mrope_split_bf16";
    case QwenImageKernel::LmQkvMropeSplitF16:
      return "qwen_image_lm_qkv_mrope_split_f16";
    case QwenImageKernel::LmQkvMropeSplitF32:
      return "qwen_image_lm_qkv_mrope_split_f32";
    case QwenImageKernel::VaeRmsNormSiluBf16:
      return "qwen_image_vae_rmsnorm_silu_bf16";
    case QwenImageKernel::VaeRmsNormSiluF16:
      return "qwen_image_vae_rmsnorm_silu_f16";
    case QwenImageKernel::VaeRmsNormSiluF32:
      return "qwen_image_vae_rmsnorm_silu_f32";
    case QwenImageKernel::ToRgbU8Bf16:
      return "qwen_image_bf16_to_rgb_u8";
    case QwenImageKernel::ToRgbU8F16:
      return "qwen_image_f16_to_rgb_u8";
    case QwenImageKernel::ToRgbU8F32:
      return "qwen_image_f32_to_rgb_u8";
    case QwenImageKernel::V21LnModBf16:
      return "qwen_image_21_ln_mod_bf16";
    case QwenImageKernel::V21LnModF16:
      return "qwen_image_21_ln_mod_f16";
    case QwenImageKernel::V21LnModF32:
      return "qwen_image_21_ln_mod_f32";
    case QwenImageKernel::V21LnMod4096Bf16:
      return "qwen_image_21_ln_mod_4096_bf16";
    case QwenImageKernel::V21LnMod4096I8Bf16:
      return "qwen_image_21_ln_mod_4096_i8_bf16";
    case QwenImageKernel::V21TanhGatedAddLnModBf16:
      return "qwen_image_21_tanh_gated_add_ln_mod_bf16";
    case QwenImageKernel::V21TanhGatedAddLnModF16:
      return "qwen_image_21_tanh_gated_add_ln_mod_f16";
    case QwenImageKernel::V21TanhGatedAddLnModF32:
      return "qwen_image_21_tanh_gated_add_ln_mod_f32";
    case QwenImageKernel::V21TanhGatedAddLnMod4096Bf16:
      return "qwen_image_21_tanh_gated_add_ln_mod_4096_bf16";
    case QwenImageKernel::V21TanhGatedAddLnMod4096I8Bf16:
      return "qwen_image_21_tanh_gated_add_ln_mod_4096_i8_bf16";
    case QwenImageKernel::V21QkvNormRopeBf16:
      return "qwen_image_21_qkv_norm_rope_bf16";
    case QwenImageKernel::V21QkvNormRopeF16:
      return "qwen_image_21_qkv_norm_rope_f16";
    case QwenImageKernel::V21QkvNormRopeF32:
      return "qwen_image_21_qkv_norm_rope_f32";
    case QwenImageKernel::V21BhsdToI8Bf16:
      return "qwen_image_21_bhsd_to_i8_bf16";
    case QwenImageKernel::V21LmQkNormMropeBf16:
      return "qwen_image_21_lm_qk_norm_mrope_bf16";
    case QwenImageKernel::V21LmQkNormMropeF16:
      return "qwen_image_21_lm_qk_norm_mrope_f16";
    case QwenImageKernel::V21LmQkNormMropeF32:
      return "qwen_image_21_lm_qk_norm_mrope_f32";
    case QwenImageKernel::V21Q8GemmSimdBf16:
      return "qwen_image_21_q8_gemm_simd_bf16";
    case QwenImageKernel::V21Q8GemmSimdSwigluBf16:
      return "qwen_image_21_q8_gemm_simd_swiglu_bf16";
    case QwenImageKernel::V21Q8GemvSimdBf16:
      return "qwen_image_21_q8_gemv_simd_bf16";
    case QwenImageKernel::V21Q8GemvSimdSwigluBf16:
      return "qwen_image_21_q8_gemv_simd_swiglu_bf16";
    case QwenImageKernel::LoraAddmmNaxBf16:
      return "qwen_image_lora_addmm_nax_bf16";
    case QwenImageKernel::LoraAddmmGeluNaxBf16:
      return "qwen_image_lora_addmm_gelu_nax_bf16";
    case QwenImageKernel::LoraAddmmM32NaxBf16:
      return "qwen_image_lora_addmm_m32_nax_bf16";
    case QwenImageKernel::LoraAddmmM32GeluNaxBf16:
      return "qwen_image_lora_addmm_m32_gelu_nax_bf16";
    case QwenImageKernel::Int8LoraDownNaxBf16:
      return "qwen_image_int8_lora_down_nax_bf16";
    case QwenImageKernel::SdpaD384NaxBf16:
      return "qwen_image_sdpa_d384_nax_bf16";
    case QwenImageKernel::SdpaD768NaxBf16:
      return "qwen_image_sdpa_d768_nax_bf16";
    case QwenImageKernel::SdpaD1152NaxBf16:
      return "qwen_image_sdpa_d1152_nax_bf16";
    case QwenImageKernel::Conv2d3x3NaxBf16:
      return "qwen_image_conv2d_3x3_nax_bf16";
    case QwenImageKernel::Conv2d3x3NaxC144Bf16:
      return "qwen_image_conv2d_3x3_nax_c144_bf16";
    case QwenImageKernel::Upsample2xConv2d3x3NaxBf16:
      return "qwen_image_upsample2x_conv2d_3x3_nax_bf16";
    case QwenImageKernel::Conv2d3x3SmallOutNaxBf16:
      return "qwen_image_conv2d_3x3_small_out_nax_bf16";
    case QwenImageKernel::Count:
      return "";
  }
  return "";
}

inline QwenImageKernel kernel_with_dtype(
    QwenImageKernel bf16_base,
    mlx::core::Dtype dt) {
  return static_cast<QwenImageKernel>(
      static_cast<uint8_t>(bf16_base) + dtype_slot(dt));
}

struct QwenImagePipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  size_t static_tg_mem = 0u;
  size_t max_tg_mem = 0u;
  bool initialized = false;
};

const QwenImagePipeEntry& try_get_qwen_image_pipe_entry(
    mlx::core::metal::Device& d,
    QwenImageKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(QwenImageKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<QwenImagePipeEntry, kCount> cache{};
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
          d, "qwen_image", "ops", qwen_image_kernel_symbol(k));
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
    const QwenImagePipeEntry& entry,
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

// ============================================================================
// Parameter ABIs (must match qwen_image_{ops,nax,sdpa_nax,vae_nax}.metal)
// ============================================================================

struct QwenImageLnModParams {
  uint32_t B;
  uint32_t S;
  uint32_t target_len;
  uint32_t C;
  uint32_t has_zero_cond;
  uint32_t batch_flags;
  uint32_t scale_plus_one;
  float    eps;
};
static_assert(sizeof(QwenImageLnModParams) == 32, "QwenImageLnModParams ABI");

struct QwenImageLnModI8Params {
  uint32_t S;
  uint32_t M_pad;
  uint32_t target_len;
  uint32_t has_zero_cond;
  uint32_t emit_m_out;
  uint32_t scale_plus_one;
  float    eps;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImageLnModI8Params) == 32,
    "QwenImageLnModI8Params ABI");

struct QwenImageGatedAddLnModI8Params {
  uint32_t S;
  uint32_t M_pad;
  uint32_t target_len;
  uint32_t has_zero_cond;
  uint32_t emit_h_out;
  uint32_t emit_m_out;
  uint32_t scale_plus_one;
  float    eps;
};
static_assert(
    sizeof(QwenImageGatedAddLnModI8Params) == 32,
    "QwenImageGatedAddLnModI8Params ABI");

struct QwenImageGatedAddLnModParams {
  uint32_t B;
  uint32_t S;
  uint32_t target_len;
  uint32_t C;
  uint32_t has_bias;
  uint32_t has_zero_cond;
  uint32_t emit_h_out;
  uint32_t emit_norm;
  uint32_t batch_flags;
  uint32_t scale_plus_one;
  float    eps;
};
static_assert(
    sizeof(QwenImageGatedAddLnModParams) == 44,
    "QwenImageGatedAddLnModParams ABI");

struct QwenImageJointQkvNormRopeParams {
  uint32_t B;
  uint32_t H;
  uint32_t D;
  uint32_t S_txt;
  uint32_t S_img;
  float    eps;
};
static_assert(
    sizeof(QwenImageJointQkvNormRopeParams) == 24,
    "QwenImageJointQkvNormRopeParams ABI");

struct QwenImageBiasGeluApproxParams {
  uint64_t M;
  uint32_t N;
  uint32_t has_bias;
};
static_assert(
    sizeof(QwenImageBiasGeluApproxParams) == 16,
    "QwenImageBiasGeluApproxParams ABI");

struct QwenImageVisionQkvRopeSplitParams {
  uint32_t seq_len;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t batch_segments;
  uint32_t seg_len;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImageVisionQkvRopeSplitParams) == 24,
    "QwenImageVisionQkvRopeSplitParams ABI");

struct QwenImageLmQkvMropeSplitParams {
  uint32_t B;
  uint32_t L;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t D;
  uint32_t cos_batched;
  uint32_t cos_row_stride;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImageLmQkvMropeSplitParams) == 32,
    "QwenImageLmQkvMropeSplitParams ABI");

struct QwenImageVaeRmsNormSiluParams {
  uint64_t N_pix;
  uint32_t C;
  uint32_t has_bias;
  uint32_t has_residual;
  uint32_t emit_h_out;
  uint32_t apply_silu;
  float    eps;
};
static_assert(
    sizeof(QwenImageVaeRmsNormSiluParams) == 32,
    "QwenImageVaeRmsNormSiluParams ABI");

struct QwenImageToRgbU8Params {
  uint64_t count;
};
static_assert(
    sizeof(QwenImageToRgbU8Params) == 8,
    "QwenImageToRgbU8Params ABI");

struct QwenImageLoraAddmmNaxParams {
  uint32_t M;
  uint32_t N;
  uint32_t R;
  uint32_t h_stride;
};
static_assert(
    sizeof(QwenImageLoraAddmmNaxParams) == 16,
    "QwenImageLoraAddmmNaxParams ABI");

struct QwenImageInt8LoraDownNaxParams {
  uint32_t M;
  uint32_t M_pad;
  uint32_t K;
  uint32_t R;
};
static_assert(
    sizeof(QwenImageInt8LoraDownNaxParams) == 16,
    "QwenImageInt8LoraDownNaxParams ABI");

struct QwenImageSdpaNaxParams {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t Q_len;
  uint32_t KV_len;
  uint32_t out_bshd;
  float    scale_log2e;
  uint32_t q_row_stride;
  uint32_t k_row_stride;
  uint32_t v_row_stride;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(
    sizeof(QwenImageSdpaNaxParams) == 48,
    "QwenImageSdpaNaxParams ABI");

struct QwenImageConv3x3NaxParams {
  uint32_t B;
  uint32_t H;
  uint32_t W;
  uint32_t C_in;
  uint32_t C_out;
  uint32_t has_bias;
  uint32_t has_residual;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImageConv3x3NaxParams) == 32,
    "QwenImageConv3x3NaxParams ABI");

struct QwenImageUpsample2xConv3x3NaxParams {
  uint32_t B;
  uint32_t H;
  uint32_t W;
  uint32_t C_in;
  uint32_t C_out;
  uint32_t has_bias;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(
    sizeof(QwenImageUpsample2xConv3x3NaxParams) == 32,
    "QwenImageUpsample2xConv3x3NaxParams ABI");

struct QwenImageConv3x3SmallOutNaxParams {
  uint32_t B;
  uint32_t H;
  uint32_t W;
  uint32_t C_in;
  uint32_t C_out;
  uint32_t has_bias;
  uint32_t clamp_unit;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImageConv3x3SmallOutNaxParams) == 32,
    "QwenImageConv3x3SmallOutNaxParams ABI");

struct QwenImage21LnModParams {
  uint32_t B;
  uint32_t S;
  uint32_t prefix_len;
  uint32_t C;
  uint32_t has_prefix;
  uint32_t batch_flags;
  float    eps;
  uint32_t precomputed;
};
static_assert(
    sizeof(QwenImage21LnModParams) == 32,
    "QwenImage21LnModParams ABI");

struct QwenImage21LnMod4096I8Params {
  uint32_t B;
  uint32_t S;
  uint32_t M_pad;
  uint32_t prefix_len;
  uint32_t flags;
  float    eps;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(
    sizeof(QwenImage21LnMod4096I8Params) == 32,
    "QwenImage21LnMod4096I8Params ABI");

struct QwenImage21TanhGatedAddLnModParams {
  uint32_t B;
  uint32_t S;
  uint32_t prefix_len;
  uint32_t C;
  uint32_t has_prefix;
  uint32_t emit_h_out;
  uint32_t emit_norm;
  uint32_t batch_flags;
  float    eps;
  uint32_t precomputed;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(
    sizeof(QwenImage21TanhGatedAddLnModParams) == 48,
    "QwenImage21TanhGatedAddLnModParams ABI");

struct QwenImage21TanhGatedAddLnMod4096I8Params {
  uint32_t B;
  uint32_t S;
  uint32_t M_pad;
  uint32_t prefix_len;
  uint32_t flags;
  float    eps;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(
    sizeof(QwenImage21TanhGatedAddLnMod4096I8Params) == 32,
    "QwenImage21TanhGatedAddLnMod4096I8Params ABI");

struct QwenImage21QkvNormRopeParams {
  uint32_t B;
  uint32_t H;
  uint32_t D;
  uint32_t S;
  uint32_t S_prefix;
  float    eps;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(
    sizeof(QwenImage21QkvNormRopeParams) == 32,
    "QwenImage21QkvNormRopeParams ABI");

struct QwenImage21BhsdToI8Params {
  uint32_t B;
  uint32_t H;
  uint32_t S;
  uint32_t M_pad;
  uint32_t flags;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(
    sizeof(QwenImage21BhsdToI8Params) == 32,
    "QwenImage21BhsdToI8Params ABI");

struct QwenImage21LmQkNormMropeParams {
  uint32_t B;
  uint32_t L;
  uint32_t H_q;
  uint32_t H_kv;
  uint32_t D;
  uint32_t cos_batched;
  uint32_t cos_row_stride;
  float    eps;
  uint32_t q_row_stride;
  uint32_t k_row_stride;
  uint32_t v_row_stride;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImage21LmQkNormMropeParams) == 48,
    "QwenImage21LmQkNormMropeParams ABI");

struct QwenImage21Q8GemmSimdParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t _pad0;
};
static_assert(
    sizeof(QwenImage21Q8GemmSimdParams) == 16,
    "QwenImage21Q8GemmSimdParams ABI");

// ============================================================================
// Buffer binding, donation, alignment, and shape validation helpers
// ============================================================================

inline mlx::core::array zero_budget_alias(const mlx::core::array& arr) {
  mlx::core::array view(mlx::core::Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(
      arr, mlx::core::Strides{1}, arr.flags(), /*data_size=*/0, /*offset=*/0);
  return view;
}

inline void bind_weight_zero_budget(
    mlx::core::metal::CommandEncoder& enc,
    const mlx::core::array& w,
    int slot) {
  enc.set_input_array_with_budget(zero_budget_alias(w), slot, 0);
}

// Per-input aligned-contiguous helper that returns `input` by const-ref without
// bumping `array_desc_` refcounts on sibling inputs (preserving `is_donatable()`).
inline const mlx::core::array& ensure_aligned_contiguous_one(
    const mlx::core::array& input,
    std::optional<mlx::core::array>& copy_slot,
    const mlx::core::Stream& s,
    mlx::core::metal::CommandEncoder& enc) {
  if (mlx::core::metal_helpers::is_aligned_contiguous(input)) {
    return input;
  }
  copy_slot.emplace(
      mlx::core::metal_helpers::ensure_aligned_contiguous(input, s, enc));
  return *copy_slot;
}

// Strict in-place buffer donation check: verifies MLX ownership & refcount == 1,
// reusable size, zero offset, row-contiguity, exact shape/dtype/size match, and
// zero buffer aliasing with any other kernel input.
inline bool can_donate_buffer(
    const mlx::core::array& src,
    const mlx::core::array& dst,
    std::initializer_list<const mlx::core::array*> others) {
  if (!mlx::core::is_donatable(src, dst) ||
      !src.flags().row_contiguous ||
      src.offset() != 0 ||
      src.dtype() != dst.dtype() ||
      src.shape() != dst.shape() ||
      src.size() != dst.size() ||
      src.data_size() != dst.size() ||
      src.buffer_size() < dst.nbytes()) {
    return false;
  }
  const void* ptr = src.buffer().ptr();
  if (ptr == nullptr) {
    return false;
  }
  for (const auto* other : others) {
    if (other != nullptr && other->buffer().ptr() == ptr) {
      return false;
    }
  }
  return true;
}

// Zero-copy row-strided view for LoRA `h` (`[..., R]` sliced e.g. from `[B, S, 3*R]`).
// Checks `try_row_strided_view` first and also collapses leading batch dims when
// all `M` rows share a uniform aligned inter-row stride <= INT32_MAX; otherwise
// falls back to `ensure_aligned_contiguous`.
inline const mlx::core::array& ensure_lora_h_row_strided_ref(
    const mlx::core::array& input,
    size_t rows,
    size_t row_elems,
    size_t align_bytes,
    std::optional<mlx::core::array>& copy_slot,
    const mlx::core::Stream& s,
    mlx::core::metal::CommandEncoder& enc,
    uint32_t& out_row_stride) {
  constexpr uint32_t kMaxStride =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  uint32_t stride = 0u;
  if (mlx::core::metal_helpers::try_row_strided_view(
          input, rows, row_elems, align_bytes, stride) &&
      stride <= kMaxStride) {
    out_row_stride = stride;
    return input;
  }

  // Handle N-D slices with leading batch size > 1 (e.g. `[B, S, R]` sliced from
  // `[B, S, 3*R]`) where all rows collapse cleanly with uniform stride `rs`.
  const size_t align = align_bytes == 0u ? 1u : align_bytes;
  if (input.ndim() >= 3 && rows > 1u && row_elems > 0u &&
      input.size() == rows * row_elems &&
      (input.offset() % align) == 0u &&
      input.shape(-1) == static_cast<int64_t>(row_elems) &&
      input.strides(-1) == 1) {
    int d = static_cast<int>(input.ndim()) - 2;
    while (d >= 0 && input.shape(d) == 1) {
      --d;
    }
    if (d >= 0) {
      const int64_t rs = input.strides(d);
      if (rs >= static_cast<int64_t>(row_elems) &&
          rs <= static_cast<int64_t>(kMaxStride) &&
          ((static_cast<size_t>(rs) * input.itemsize()) % align) == 0u) {
        bool uniform = true;
        int64_t expected_stride = rs * input.shape(d);
        size_t prod_rows = static_cast<size_t>(input.shape(d));
        for (int i = d - 1; i >= 0; --i) {
          const int64_t dim = input.shape(i);
          if (dim > 1) {
            if (input.strides(i) != expected_stride) {
              uniform = false;
              break;
            }
            if (expected_stride > std::numeric_limits<int64_t>::max() / dim) {
              uniform = false;
              break;
            }
            expected_stride *= dim;
            prod_rows *= static_cast<size_t>(dim);
          }
        }
        if (uniform && prod_rows == rows) {
          out_row_stride = static_cast<uint32_t>(rs);
          return input;
        }
      }
    }
  }

  copy_slot.emplace(
      mlx::core::metal_helpers::ensure_aligned_contiguous(input, s, enc));
  out_row_stride = static_cast<uint32_t>(row_elems);
  return *copy_slot;
}

// Zero-copy row-strided view for `[B, L, H*D]` or `[B, L, H, D]` Q/K/V slices
// (e.g. `split_sections` of `FusedQk` / `FusedQkv` in Qwen3-VL LM).
inline const mlx::core::array& ensure_lm_stream_strided_ref(
    const mlx::core::array& input,
    size_t B,
    size_t L,
    size_t H,
    size_t D,
    size_t align_bytes,
    std::optional<mlx::core::array>& copy_slot,
    const mlx::core::Stream& s,
    mlx::core::metal::CommandEncoder& enc,
    uint32_t& out_row_stride) {
  const size_t row_elems = H * D;
  if (input.ndim() == 3) {
    return ensure_lora_h_row_strided_ref(
        input, B * L, row_elems, align_bytes, copy_slot, s, enc, out_row_stride);
  }
  constexpr uint32_t kMaxStride =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  const size_t align = align_bytes == 0u ? 1u : align_bytes;
  if (input.ndim() == 4 && B > 0u && L > 0u && H > 0u && D > 0u &&
      (input.offset() % align) == 0u &&
      input.strides(3) == 1 &&
      (H == 1u || input.strides(2) == static_cast<int64_t>(D))) {
    int64_t rs = static_cast<int64_t>(row_elems);
    bool ok = true;
    if (L > 1u) {
      rs = input.strides(1);
    } else if (B > 1u) {
      rs = input.strides(0);
    }
    if (rs < static_cast<int64_t>(row_elems) ||
        rs > static_cast<int64_t>(kMaxStride)) {
      ok = false;
    } else if (L > 1u && B > 1u &&
               (rs > std::numeric_limits<int64_t>::max() /
                         static_cast<int64_t>(L) ||
                input.strides(0) != rs * static_cast<int64_t>(L))) {
      ok = false;
    }
    if (ok &&
        ((static_cast<size_t>(rs) * input.itemsize()) % align) == 0u) {
      out_row_stride = static_cast<uint32_t>(rs);
      return input;
    }
  }
  copy_slot.emplace(
      mlx::core::metal_helpers::ensure_aligned_contiguous(input, s, enc));
  out_row_stride = static_cast<uint32_t>(row_elems);
  return *copy_slot;
}

// Detect logical BHSD `[B, H, S, 128]` tensor backed by 16B-aligned physical
// row-contiguous BSHD `[B, S, H, 128]` storage (e.g. MLX SDPA output transpose).
inline bool is_physical_bshd_128(const mlx::core::array& arr) {
  if (arr.ndim() != 4 || arr.shape(3) != 128 || (arr.offset() % 16) != 0) {
    return false;
  }
  const int64_t B = arr.shape(0);
  const int64_t H = arr.shape(1);
  const int64_t S = arr.shape(2);
  if (arr.strides(3) != 1) {
    return false;
  }
  if (H > 1 && arr.strides(1) != 128) {
    return false;
  }
  if (S > 1 && arr.strides(2) != H * 128) {
    return false;
  }
  if (B > 1 && arr.strides(0) != S * H * 128) {
    return false;
  }
  return true;
}

// Decompose `x` (`ndim >= 1`) into `(B, S, C)` where `C = shape(-1)`,
// `S = (ndim >= 2) ? shape(-2) : 1`, and `B = size / (S * C)` (all fitting uint32).
inline bool decompose_bsc(
    const mlx::core::array& x,
    uint32_t& out_B,
    uint32_t& out_S,
    uint32_t& out_C) {
  if (x.ndim() < 1 || x.size() == 0) {
    return false;
  }
  const int64_t C = x.shape(-1);
  const int64_t S = (x.ndim() >= 2) ? x.shape(-2) : 1;
  if (C < 1 || S < 1 ||
      C > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      S > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  const uint64_t sc = static_cast<uint64_t>(S) * static_cast<uint64_t>(C);
  if (sc == 0u || (x.size() % sc) != 0u) {
    return false;
  }
  const uint64_t B = static_cast<uint64_t>(x.size()) / sc;
  if (B < 1u || B > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  out_B = static_cast<uint32_t>(B);
  out_S = static_cast<uint32_t>(S);
  out_C = static_cast<uint32_t>(C);
  return true;
}

// Validate a modulation vector (`scale`, `shift`, or `gate`) against `x`'s `(B, C)`.
// Accepts broadcast shapes `[C]`, `[1, C]`, `[1, 1, C]` (`size == C`, `is_batched = false`)
// and per-batch shapes `[B, 1, C]`, `[B, C]`, or matching leading dims (`size == B * C`,
// `is_batched = true`).
inline bool validate_mod_tensor(
    const mlx::core::array& m,
    const mlx::core::array& x,
    mlx::core::Dtype dt,
    uint32_t B,
    uint32_t C,
    bool& out_batched) {
  if (m.dtype() != dt || m.ndim() < 1 || m.shape(-1) != static_cast<int64_t>(C)) {
    return false;
  }
  if (m.size() == static_cast<size_t>(C)) {
    out_batched = false;
    return true;
  }
  if (B > 1u && m.size() == static_cast<size_t>(B) * static_cast<size_t>(C)) {
    if (m.ndim() == x.ndim() && m.shape(-2) == 1) {
      for (size_t i = 0; i < x.ndim() - 2; ++i) {
        if (m.shape(static_cast<int>(i)) != x.shape(static_cast<int>(i))) {
          return false;
        }
      }
      out_batched = true;
      return true;
    }
    if (m.ndim() == 2 && m.shape(0) == static_cast<int64_t>(B)) {
      out_batched = true;
      return true;
    }
  }
  return false;
}

// Validate `[B, S, H * D]` or `[B, S, H, D]` Q/K/V projection tensor.
inline bool validate_stream_qkv(
    const mlx::core::array& t,
    mlx::core::Dtype dt,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t D) {
  if (t.dtype() != dt) {
    return false;
  }
  if (t.ndim() == 3) {
    return t.shape(0) == B && t.shape(1) == S && t.shape(2) == H * D;
  }
  if (t.ndim() == 4) {
    return t.shape(0) == B && t.shape(1) == S && t.shape(2) == H &&
        t.shape(3) == D;
  }
  return false;
}

// Validate FP32 RoPE cos/sin table shaped `[S, D/2]`, `[1, S, D/2]`, `[1, S, 1, D/2]`,
// or `[1, S, 1, D/2, 1]`.
inline bool validate_rope_table(
    const mlx::core::array& t,
    int64_t S,
    int64_t half_d) {
  if (t.dtype() != mlx::core::float32) {
    return false;
  }
  if (t.size() != static_cast<size_t>(S) * static_cast<size_t>(half_d)) {
    return false;
  }
  if (t.ndim() == 2) {
    return t.shape(0) == S && t.shape(1) == half_d;
  }
  if (t.ndim() == 3) {
    return t.shape(0) == 1 && t.shape(1) == S && t.shape(2) == half_d;
  }
  if (t.ndim() == 4) {
    return t.shape(0) == 1 && t.shape(1) == S && t.shape(2) == 1 &&
        t.shape(3) == half_d;
  }
  if (t.ndim() == 5) {
    return t.shape(0) == 1 && t.shape(1) == S && t.shape(2) == 1 &&
        t.shape(3) == half_d && t.shape(4) == 1;
  }
  return false;
}

// Validate FP32 LM M-RoPE cos/sin table shaped `[1 or B, L, D/2 or D]`,
// `[L, D/2 or D]`, or `[1 or B, 1, L, D/2 or D]`.
inline bool validate_lm_rope_table(
    const mlx::core::array& t,
    int64_t B,
    int64_t L,
    int64_t D,
    bool& out_batched,
    uint32_t& out_row_stride) {
  if (t.dtype() != mlx::core::float32) {
    return false;
  }
  const int64_t half_d = D / 2;
  int64_t b_dim = 1;
  int64_t l_dim = 0;
  int64_t c_dim = 0;
  if (t.ndim() == 2) {
    l_dim = t.shape(0);
    c_dim = t.shape(1);
  } else if (t.ndim() == 3) {
    b_dim = t.shape(0);
    l_dim = t.shape(1);
    c_dim = t.shape(2);
  } else if (t.ndim() == 4) {
    if (t.shape(1) != 1) {
      return false;
    }
    b_dim = t.shape(0);
    l_dim = t.shape(2);
    c_dim = t.shape(3);
  } else {
    return false;
  }
  if ((b_dim != 1 && b_dim != B) || l_dim != L ||
      (c_dim != half_d && c_dim != D)) {
    return false;
  }
  out_batched = (b_dim == B && B > 1);
  out_row_stride = static_cast<uint32_t>(c_dim);
  return true;
}

// ============================================================================
// 1. QwenImageLnModMetal
// ============================================================================

class QwenImageLnModMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImageLnModMetal(
      mlx::core::Stream s,
      uint32_t target_len,
      float eps,
      bool has_zero_cond,
      uint32_t batch_flags,
      bool scale_plus_one)
      : UnaryPrimitive(s),
        target_len_(target_len),
        eps_(eps),
        has_zero_cond_(has_zero_cond),
        batch_flags_(batch_flags),
        scale_plus_one_(scale_plus_one) {}

  DEFINE_NAME(QwenImageLnModMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageLnModMetal&>(other);
    return target_len_ == rhs.target_len_ && eps_ == rhs.eps_ &&
        has_zero_cond_ == rhs.has_zero_cond_ &&
        batch_flags_ == rhs.batch_flags_ &&
        scale_plus_one_ == rhs.scale_plus_one_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageLnModMetal] Metal only.");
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

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(bound[0], B, S, C)) {
      throw std::runtime_error("[QwenImageLnModMetal] Invalid input shape.");
    }

    const Dtype dt = bound[0].dtype();
    const bool use_fast_3072 = (dt == bfloat16 && C == 3072u);
    const QwenImageKernel kern = use_fast_3072
        ? QwenImageKernel::LnMod3072Bf16
        : kernel_with_dtype(QwenImageKernel::LnModBf16, dt);
    const uint32_t tg_threads = use_fast_3072 ? 192u : 256u;
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, tg_threads, /*require_simd32=*/true)) {
      throw std::runtime_error("[QwenImageLnModMetal] Pipeline unavailable.");
    }

    const QwenImageLnModParams params{
        B,
        S,
        target_len_,
        C,
        has_zero_cond_ ? 1u : 0u,
        batch_flags_,
        scale_plus_one_ ? 1u : 0u,
        eps_,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    bind_weight_zero_budget(enc, bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    if (has_zero_cond_) {
      bind_weight_zero_budget(enc, bound[3], 3);
      bind_weight_zero_budget(enc, bound[4], 4);
    } else {
      enc.set_bytes(dummy, 3);
      enc.set_bytes(dummy, 4);
    }
    enc.set_output_array(out, 5);
    enc.set_bytes(params, 6);

    const size_t grid_x = static_cast<size_t>(std::min<uint32_t>(S, 1048576u));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, static_cast<size_t>(B), 1u),
        MTL::Size(tg_threads, 1u, 1u));
  }

 private:
  uint32_t target_len_;
  float eps_;
  bool has_zero_cond_;
  uint32_t batch_flags_;
  bool scale_plus_one_;
};

// ============================================================================
// 1B. QwenImageLnModI8Metal (B == 1, C == 3072, BF16 + Fused Per-64 INT8 Quant)
// ============================================================================

class QwenImageLnModI8Metal final : public mlx::core::fast::Custom {
 public:
  QwenImageLnModI8Metal(
      mlx::core::Stream s,
      uint32_t target_len,
      float eps,
      bool has_zero_cond,
      bool scale_plus_one,
      bool emit_m_out)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error("QwenImageLnModI8Metal has no fallback");
            }),
        target_len_(target_len),
        eps_(eps),
        has_zero_cond_(has_zero_cond),
        scale_plus_one_(scale_plus_one),
        emit_m_out_(emit_m_out) {}

  DEFINE_NAME(QwenImageLnModI8Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageLnModI8Metal&>(other);
    return target_len_ == rhs.target_len_ && eps_ == rhs.eps_ &&
        has_zero_cond_ == rhs.has_zero_cond_ &&
        scale_plus_one_ == rhs.scale_plus_one_ &&
        emit_m_out_ == rhs.emit_m_out_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t S = (inputs[0].ndim() >= 2) ? inputs[0].shape(-2) : 1;
    const int64_t m_pad = ((S + 31) / 32) * 32;
    const mlx::core::Shape xq_shape{
        static_cast<mlx::core::ShapeElem>(m_pad),
        static_cast<mlx::core::ShapeElem>(3072),
    };
    const mlx::core::Shape sa_shape{
        static_cast<mlx::core::ShapeElem>(48),
        static_cast<mlx::core::ShapeElem>(m_pad),
    };
    if (emit_m_out_) {
      return {inputs[0].shape(), xq_shape, sa_shape};
    }
    return {xq_shape, sa_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageLnModI8Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageLnModI8Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 5> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    const array& x = bind_in(0);
    const array& scale_t = bind_in(1);
    const array& shift_t = bind_in(2);
    const array* scale_0 = has_zero_cond_ ? &bind_in(3) : nullptr;
    const array* shift_0 = has_zero_cond_ ? &bind_in(4) : nullptr;

    size_t out_cursor = 0u;
    array* out_m = emit_m_out_ ? &outputs[out_cursor++] : nullptr;
    array& out_xq = outputs[out_cursor++];
    array& out_x_sa = outputs[out_cursor++];

    if (out_m != nullptr) {
      if (x.size() > 0 &&
          can_donate_buffer(
              x, *out_m, {&scale_t, &shift_t, scale_0, shift_0})) {
        out_m->copy_shared_buffer(x);
      } else {
        out_m->set_data(allocator::malloc(out_m->nbytes()));
      }
    }
    out_xq.set_data(allocator::malloc(out_xq.nbytes()));
    out_x_sa.set_data(allocator::malloc(out_x_sa.nbytes()));
    if (x.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C) || B != 1u || C != 3072u) {
      throw std::runtime_error("[QwenImageLnModI8Metal] Invalid input shape.");
    }
    const uint32_t m_pad = ((S + 31u) / 32u) * 32u;

    const auto& entry =
        try_get_qwen_image_pipe_entry(d, QwenImageKernel::LnMod3072I8Bf16);
    if (!pipe_entry_ok(entry, 192u, /*require_simd32=*/true)) {
      throw std::runtime_error("[QwenImageLnModI8Metal] Pipeline unavailable.");
    }

    const QwenImageLnModI8Params params{
        S,
        m_pad,
        target_len_,
        has_zero_cond_ ? 1u : 0u,
        emit_m_out_ ? 1u : 0u,
        scale_plus_one_ ? 1u : 0u,
        eps_,
        0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, scale_t, 1);
    bind_weight_zero_budget(enc, shift_t, 2);
    if (has_zero_cond_) {
      bind_weight_zero_budget(enc, *scale_0, 3);
      bind_weight_zero_budget(enc, *shift_0, 4);
    } else {
      enc.set_bytes(dummy, 3);
      enc.set_bytes(dummy, 4);
    }
    if (out_m != nullptr) {
      enc.set_output_array(*out_m, 5);
    } else {
      enc.set_input_array(x, 5);
    }
    enc.set_output_array(out_xq, 6);
    enc.set_output_array(out_x_sa, 7);
    enc.set_bytes(params, 8);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint32_t>(m_pad, 1048576u));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(192u, 1u, 1u));
  }

 private:
  uint32_t target_len_;
  float eps_;
  bool has_zero_cond_;
  bool scale_plus_one_;
  bool emit_m_out_;
};

// ============================================================================
// 2. QwenImageGatedAddLnModMetal
// ============================================================================

class QwenImageGatedAddLnModMetal final : public mlx::core::fast::Custom {
 public:
  QwenImageGatedAddLnModMetal(
      mlx::core::Stream s,
      uint32_t target_len,
      float eps,
      bool has_bias,
      bool has_zero_cond,
      bool emit_h_out,
      bool emit_norm,
      uint32_t batch_flags,
      bool scale_plus_one)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImageGatedAddLnModMetal has no fallback");
            }),
        target_len_(target_len),
        eps_(eps),
        has_bias_(has_bias),
        has_zero_cond_(has_zero_cond),
        emit_h_out_(emit_h_out),
        emit_norm_(emit_norm),
        batch_flags_(batch_flags),
        scale_plus_one_(scale_plus_one) {}

  DEFINE_NAME(QwenImageGatedAddLnModMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageGatedAddLnModMetal&>(other);
    return target_len_ == rhs.target_len_ && eps_ == rhs.eps_ &&
        has_bias_ == rhs.has_bias_ && has_zero_cond_ == rhs.has_zero_cond_ &&
        emit_h_out_ == rhs.emit_h_out_ && emit_norm_ == rhs.emit_norm_ &&
        batch_flags_ == rhs.batch_flags_ &&
        scale_plus_one_ == rhs.scale_plus_one_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    if (emit_h_out_ && emit_norm_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageGatedAddLnModMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImageGatedAddLnModMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Prepare each input individually so copying a non-contiguous modulation
    // slice never bumps `inputs[0]`'s refcount (preserving `x -> h_out` donation).
    std::array<std::optional<array>, 9> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    size_t cursor = 0u;
    const array& x = bind_in(cursor++);
    const array& delta = bind_in(cursor++);
    const array& gate_t = bind_in(cursor++);
    const array* bias = has_bias_ ? &bind_in(cursor++) : nullptr;
    const array* gate_0 = has_zero_cond_ ? &bind_in(cursor++) : nullptr;
    const array* scale_t = emit_norm_ ? &bind_in(cursor++) : nullptr;
    const array* shift_t = emit_norm_ ? &bind_in(cursor++) : nullptr;
    const array* scale_0 =
        (emit_norm_ && has_zero_cond_) ? &bind_in(cursor++) : nullptr;
    const array* shift_0 =
        (emit_norm_ && has_zero_cond_) ? &bind_in(cursor++) : nullptr;

    if (emit_h_out_) {
      if (x.size() > 0 &&
          can_donate_buffer(
              x,
              outputs[0],
              {&delta, bias, &gate_t, gate_0, scale_t, shift_t, scale_0, shift_0})) {
        outputs[0].copy_shared_buffer(x);
      } else {
        outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
      }
      if (emit_norm_) {
        outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
      }
    } else {
      outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    }
    if (x.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C)) {
      throw std::runtime_error(
          "[QwenImageGatedAddLnModMetal] Invalid input shape.");
    }

    const Dtype dt = x.dtype();
    const bool use_fast_3072 = (dt == bfloat16 && C == 3072u && !has_bias_);
    const QwenImageKernel kern = use_fast_3072
        ? QwenImageKernel::GatedAddLnMod3072Bf16
        : kernel_with_dtype(QwenImageKernel::GatedAddLnModBf16, dt);
    const uint32_t tg_threads = use_fast_3072 ? 192u : 256u;
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, tg_threads, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageGatedAddLnModMetal] Pipeline unavailable.");
    }

    const QwenImageGatedAddLnModParams params{
        B,
        S,
        target_len_,
        C,
        has_bias_ ? 1u : 0u,
        has_zero_cond_ ? 1u : 0u,
        emit_h_out_ ? 1u : 0u,
        emit_norm_ ? 1u : 0u,
        batch_flags_,
        scale_plus_one_ ? 1u : 0u,
        eps_,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    enc.set_input_array(delta, 1);
    if (bias) {
      bind_weight_zero_budget(enc, *bias, 2);
    } else {
      enc.set_bytes(dummy, 2);
    }
    bind_weight_zero_budget(enc, gate_t, 3);
    if (gate_0) {
      bind_weight_zero_budget(enc, *gate_0, 4);
    } else {
      enc.set_bytes(dummy, 4);
    }
    if (scale_t && shift_t) {
      bind_weight_zero_budget(enc, *scale_t, 5);
      bind_weight_zero_budget(enc, *shift_t, 6);
    } else {
      enc.set_bytes(dummy, 5);
      enc.set_bytes(dummy, 6);
    }
    if (scale_0 && shift_0) {
      bind_weight_zero_budget(enc, *scale_0, 7);
      bind_weight_zero_budget(enc, *shift_0, 8);
    } else {
      enc.set_bytes(dummy, 7);
      enc.set_bytes(dummy, 8);
    }
    if (emit_h_out_) {
      enc.set_output_array(outputs[0], 9);
      if (emit_norm_) {
        enc.set_output_array(outputs[1], 10);
      } else {
        enc.set_input_array(outputs[0], 10);
      }
    } else {
      // emit_h_out == 0: shader never writes buffer(9); bind norm_out as dummy.
      enc.set_input_array(outputs[0], 9);
      enc.set_output_array(outputs[0], 10);
    }
    enc.set_bytes(params, 11);

    const size_t grid_x = static_cast<size_t>(std::min<uint32_t>(S, 1048576u));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, static_cast<size_t>(B), 1u),
        MTL::Size(tg_threads, 1u, 1u));
  }

 private:
  uint32_t target_len_;
  float eps_;
  bool has_bias_;
  bool has_zero_cond_;
  bool emit_h_out_;
  bool emit_norm_;
  uint32_t batch_flags_;
  bool scale_plus_one_;
};

// ============================================================================
// 2B. QwenImageGatedAddLnModI8Metal (B == 1, C == 3072, BF16 + Per-64 INT8 Quant)
// ============================================================================

class QwenImageGatedAddLnModI8Metal final : public mlx::core::fast::Custom {
 public:
  QwenImageGatedAddLnModI8Metal(
      mlx::core::Stream s,
      uint32_t target_len,
      float eps,
      bool has_zero_cond,
      bool emit_h_out,
      bool emit_m_out,
      bool scale_plus_one)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImageGatedAddLnModI8Metal has no fallback");
            }),
        target_len_(target_len),
        eps_(eps),
        has_zero_cond_(has_zero_cond),
        emit_h_out_(emit_h_out),
        emit_m_out_(emit_m_out),
        scale_plus_one_(scale_plus_one) {}

  DEFINE_NAME(QwenImageGatedAddLnModI8Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageGatedAddLnModI8Metal&>(other);
    return target_len_ == rhs.target_len_ && eps_ == rhs.eps_ &&
        has_zero_cond_ == rhs.has_zero_cond_ &&
        emit_h_out_ == rhs.emit_h_out_ && emit_m_out_ == rhs.emit_m_out_ &&
        scale_plus_one_ == rhs.scale_plus_one_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t S = (inputs[0].ndim() >= 2) ? inputs[0].shape(-2) : 1;
    const int64_t m_pad = ((S + 31) / 32) * 32;
    const mlx::core::Shape xq_shape{
        static_cast<mlx::core::ShapeElem>(m_pad),
        static_cast<mlx::core::ShapeElem>(3072),
    };
    const mlx::core::Shape sa_shape{
        static_cast<mlx::core::ShapeElem>(48),
        static_cast<mlx::core::ShapeElem>(m_pad),
    };
    std::vector<mlx::core::Shape> shapes;
    shapes.reserve(4u);
    if (emit_h_out_) {
      shapes.push_back(inputs[0].shape());
    }
    if (emit_m_out_) {
      shapes.push_back(inputs[0].shape());
    }
    shapes.push_back(xq_shape);
    shapes.push_back(sa_shape);
    return shapes;
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageGatedAddLnModI8Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImageGatedAddLnModI8Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 8> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    size_t cursor = 0u;
    const array& x = bind_in(cursor++);
    const array& delta = bind_in(cursor++);
    const array& gate_t = bind_in(cursor++);
    const array* gate_0 = has_zero_cond_ ? &bind_in(cursor++) : nullptr;
    const array& scale_t = bind_in(cursor++);
    const array& shift_t = bind_in(cursor++);
    const array* scale_0 = has_zero_cond_ ? &bind_in(cursor++) : nullptr;
    const array* shift_0 = has_zero_cond_ ? &bind_in(cursor++) : nullptr;

    size_t out_cursor = 0u;
    array* out_h = emit_h_out_ ? &outputs[out_cursor++] : nullptr;
    array* out_m = emit_m_out_ ? &outputs[out_cursor++] : nullptr;
    array& out_xq = outputs[out_cursor++];
    array& out_x_sa = outputs[out_cursor++];

    if (out_h != nullptr) {
      if (x.size() > 0 &&
          can_donate_buffer(
              x,
              *out_h,
              {&delta, &gate_t, gate_0, &scale_t, &shift_t, scale_0, shift_0})) {
        out_h->copy_shared_buffer(x);
      } else {
        out_h->set_data(allocator::malloc(out_h->nbytes()));
      }
      if (out_m != nullptr) {
        out_m->set_data(allocator::malloc(out_m->nbytes()));
      }
    } else if (out_m != nullptr) {
      if (x.size() > 0 &&
          can_donate_buffer(
              x,
              *out_m,
              {&delta, &gate_t, gate_0, &scale_t, &shift_t, scale_0, shift_0})) {
        out_m->copy_shared_buffer(x);
      } else {
        out_m->set_data(allocator::malloc(out_m->nbytes()));
      }
    }
    out_xq.set_data(allocator::malloc(out_xq.nbytes()));
    out_x_sa.set_data(allocator::malloc(out_x_sa.nbytes()));
    if (x.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C) || B != 1u || C != 3072u) {
      throw std::runtime_error(
          "[QwenImageGatedAddLnModI8Metal] Invalid input shape.");
    }
    const uint32_t m_pad = ((S + 31u) / 32u) * 32u;

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, QwenImageKernel::GatedAddLnMod3072I8Bf16);
    if (!pipe_entry_ok(entry, 192u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageGatedAddLnModI8Metal] Pipeline unavailable.");
    }

    const QwenImageGatedAddLnModI8Params params{
        S,
        m_pad,
        target_len_,
        has_zero_cond_ ? 1u : 0u,
        emit_h_out_ ? 1u : 0u,
        emit_m_out_ ? 1u : 0u,
        scale_plus_one_ ? 1u : 0u,
        eps_,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    enc.set_input_array(delta, 1);
    bind_weight_zero_budget(enc, gate_t, 2);
    if (gate_0) {
      bind_weight_zero_budget(enc, *gate_0, 3);
    } else {
      enc.set_bytes(dummy, 3);
    }
    bind_weight_zero_budget(enc, scale_t, 4);
    bind_weight_zero_budget(enc, shift_t, 5);
    if (scale_0 && shift_0) {
      bind_weight_zero_budget(enc, *scale_0, 6);
      bind_weight_zero_budget(enc, *shift_0, 7);
    } else {
      enc.set_bytes(dummy, 6);
      enc.set_bytes(dummy, 7);
    }
    if (out_h != nullptr) {
      enc.set_output_array(*out_h, 8);
    } else {
      enc.set_input_array(x, 8);
    }
    if (out_m != nullptr) {
      enc.set_output_array(*out_m, 9);
    } else {
      enc.set_input_array(x, 9);
    }
    enc.set_output_array(out_xq, 10);
    enc.set_output_array(out_x_sa, 11);
    enc.set_bytes(params, 12);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint32_t>(m_pad, 1048576u));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(192u, 1u, 1u));
  }

 private:
  uint32_t target_len_;
  float eps_;
  bool has_zero_cond_;
  bool emit_h_out_;
  bool emit_m_out_;
  bool scale_plus_one_;
};

// ============================================================================
// 3. QwenImageJointQkvNormRopeMetal
// ============================================================================

class QwenImageJointQkvNormRopeMetal final : public mlx::core::fast::Custom {
 public:
  QwenImageJointQkvNormRopeMetal(
      mlx::core::Stream s,
      uint32_t num_heads,
      uint32_t head_dim,
      float eps)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImageJointQkvNormRopeMetal has no fallback");
            }),
        num_heads_(num_heads),
        head_dim_(head_dim),
        eps_(eps) {}

  DEFINE_NAME(QwenImageJointQkvNormRopeMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageJointQkvNormRopeMetal&>(other);
    return num_heads_ == rhs.num_heads_ && head_dim_ == rhs.head_dim_ &&
        eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto B = inputs[0].shape(0);
    const auto S_img = inputs[0].shape(1);
    const auto S_txt = inputs[3].shape(1);
    const mlx::core::Shape out_shape{
        B,
        static_cast<mlx::core::ShapeElem>(num_heads_),
        S_txt + S_img,
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    return {out_shape, out_shape, out_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageJointQkvNormRopeMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImageJointQkvNormRopeMetal] Inference-only.");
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
    if (outputs[0].size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S_img = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t S_txt = static_cast<uint32_t>(bound[3].shape(1));
    const uint32_t S_total = S_txt + S_img;

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::JointQkvNormRopeBf16, dt));
    if (!pipe_entry_ok(entry, 128u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageJointQkvNormRopeMetal] Pipeline unavailable.");
    }

    const QwenImageJointQkvNormRopeParams params{
        B,
        num_heads_,
        head_dim_,
        S_txt,
        S_img,
        eps_,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    // Stream Q/K/V activations (slots 0..5)
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    enc.set_input_array(bound[2], 2);
    enc.set_input_array(bound[3], 3);
    enc.set_input_array(bound[4], 4);
    enc.set_input_array(bound[5], 5);
    // Read-only norm weights & RoPE tables (slots 6..13) with 0 budget
    bind_weight_zero_budget(enc, bound[6], 6);
    bind_weight_zero_budget(enc, bound[7], 7);
    bind_weight_zero_budget(enc, bound[8], 8);
    bind_weight_zero_budget(enc, bound[9], 9);
    bind_weight_zero_budget(enc, bound[10], 10);
    bind_weight_zero_budget(enc, bound[11], 11);
    bind_weight_zero_budget(enc, bound[12], 12);
    bind_weight_zero_budget(enc, bound[13], 13);
    // Outputs (slots 14..16)
    enc.set_output_array(outputs[0], 14);
    enc.set_output_array(outputs[1], 15);
    enc.set_output_array(outputs[2], 16);
    enc.set_bytes(params, 17);

    const size_t grid_x = static_cast<size_t>((num_heads_ + 3u) / 4u);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, S_total, B), MTL::Size(128u, 1u, 1u));
  }

 private:
  uint32_t num_heads_;
  uint32_t head_dim_;
  float eps_;
};

// ============================================================================
// 4. QwenImageBiasGeluApproxMetal
// ============================================================================

class QwenImageBiasGeluApproxMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImageBiasGeluApproxMetal(mlx::core::Stream s, bool has_bias)
      : UnaryPrimitive(s), has_bias_(has_bias) {}

  DEFINE_NAME(QwenImageBiasGeluApproxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageBiasGeluApproxMetal&>(other);
    return has_bias_ == rhs.has_bias_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageBiasGeluApproxMetal] Metal only.");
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
    const uint32_t N = static_cast<uint32_t>(bound[0].shape(-1));
    const uint64_t M = bound[0].size() / static_cast<uint64_t>(N);
    const uint32_t width = ((N & 3u) == 0u) ? (N >> 2u) : N;

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::BiasGeluApproxBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/false)) {
      throw std::runtime_error(
          "[QwenImageBiasGeluApproxMetal] Pipeline unavailable.");
    }

    const uint32_t max_tg = std::min<uint32_t>(256u, entry.max_tg_threads);
    const uint32_t tg_x = (width >= 64u && max_tg >= 64u) ? 64u : 32u;
    const uint32_t tg_y = std::max<uint32_t>(
        1u,
        std::min<uint32_t>(
            static_cast<uint32_t>(std::min<uint64_t>(M, 256ull)),
            max_tg / tg_x));
    const size_t grid_x = static_cast<size_t>((width + tg_x - 1u) / tg_x);
    const size_t grid_y = static_cast<size_t>(
        std::min<uint64_t>((M + tg_y - 1u) / tg_y, 65535ull));

    const QwenImageBiasGeluApproxParams params{M, N, has_bias_ ? 1u : 0u};

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    if (has_bias_) {
      bind_weight_zero_budget(enc, bound[1], 1);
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
};

// ============================================================================
// 5. QwenImageVisionQkvRopeSplitMetal
// ============================================================================

class QwenImageVisionQkvRopeSplitMetal final : public mlx::core::fast::Custom {
 public:
  QwenImageVisionQkvRopeSplitMetal(
      mlx::core::Stream s,
      int32_t num_heads,
      int32_t head_dim,
      int32_t batch_segments)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImageVisionQkvRopeSplitMetal has no fallback");
            }),
        num_heads_(num_heads),
        head_dim_(head_dim),
        batch_segments_(batch_segments) {}

  DEFINE_NAME(QwenImageVisionQkvRopeSplitMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageVisionQkvRopeSplitMetal&>(other);
    return num_heads_ == rhs.num_heads_ && head_dim_ == rhs.head_dim_ &&
        batch_segments_ == rhs.batch_segments_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t S = inputs[0].shape(0);
    const int64_t L = S / static_cast<int64_t>(batch_segments_);
    const mlx::core::Shape out_shape{
        static_cast<mlx::core::ShapeElem>(batch_segments_),
        static_cast<mlx::core::ShapeElem>(num_heads_),
        static_cast<mlx::core::ShapeElem>(L),
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    return {out_shape, out_shape, out_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageVisionQkvRopeSplitMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImageVisionQkvRopeSplitMetal] Inference-only.");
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
    if (outputs[0].size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t K = static_cast<uint32_t>(batch_segments_);
    const uint32_t L = S / K;
    const uint32_t H = static_cast<uint32_t>(num_heads_);
    const uint32_t D = static_cast<uint32_t>(head_dim_);
    const uint32_t half_d = D >> 1u;

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::VisionQkvRopeSplitBf16, dt));
    if (!pipe_entry_ok(entry, 32u, /*require_simd32=*/false)) {
      throw std::runtime_error(
          "[QwenImageVisionQkvRopeSplitMetal] Pipeline unavailable.");
    }

    const uint32_t work_per_tok =
        H * (((half_d & 3u) == 0u) ? (half_d >> 2u) : half_d);
    const uint32_t aligned_work = ((work_per_tok + 31u) / 32u) * 32u;
    const uint32_t max_tg = std::min<uint32_t>(256u, entry.max_tg_threads);
    const uint32_t lsize = std::min<uint32_t>(
        max_tg, std::max<uint32_t>(32u, aligned_work));

    const QwenImageVisionQkvRopeSplitParams params{S, H, D, K, L, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    bind_weight_zero_budget(enc, bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_output_array(outputs[1], 4);
    enc.set_output_array(outputs[2], 5);
    enc.set_bytes(params, 6);

    const size_t grid_x = static_cast<size_t>(std::min<uint32_t>(S, 1048576u));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(lsize, 1u, 1u));
  }

 private:
  int32_t num_heads_;
  int32_t head_dim_;
  int32_t batch_segments_;
};

// ============================================================================
// 6. QwenImageLoraAddmmNaxMetal (Metal 4 NAX Apple10+ BF16)
// ============================================================================

class QwenImageLoraAddmmNaxMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImageLoraAddmmNaxMetal(mlx::core::Stream s, int32_t epilogue)
      : UnaryPrimitive(s), epilogue_(epilogue) {}

  DEFINE_NAME(QwenImageLoraAddmmNaxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageLoraAddmmNaxMetal&>(other);
    return epilogue_ == rhs.epilogue_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[2].shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageLoraAddmmNaxMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const uint32_t R = static_cast<uint32_t>(inputs[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(inputs[0].size() / R);
    const uint32_t N = static_cast<uint32_t>(inputs[1].shape(0));

    // Zero-copy strided view for `h` (e.g. sliced h_q/h_k/h_v from fused down)
    // and per-input handling so `inputs[2]` (`base`) stays donatable.
    std::optional<array> h_copy, up_copy, base_copy;
    uint32_t h_stride = R;
    const array& h = ensure_lora_h_row_strided_ref(
        inputs[0], M, R, /*align_bytes=*/16u, h_copy, s, enc, h_stride);
    const array& up_scaled =
        ensure_aligned_contiguous_one(inputs[1], up_copy, s, enc);
    const array& base =
        ensure_aligned_contiguous_one(inputs[2], base_copy, s, enc);

    if (out.size() > 0 && can_donate_buffer(base, out, {&h, &up_scaled})) {
      out.copy_shared_buffer(base);
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }
    if (out.size() == 0) {
      return;
    }

    const bool use_m32 = (M <= 32u);
    const QwenImageKernel kern = use_m32
        ? ((epilogue_ == 1) ? QwenImageKernel::LoraAddmmM32GeluNaxBf16
                            : QwenImageKernel::LoraAddmmM32NaxBf16)
        : ((epilogue_ == 1) ? QwenImageKernel::LoraAddmmGeluNaxBf16
                            : QwenImageKernel::LoraAddmmNaxBf16);
    const uint32_t tg_threads = use_m32 ? 64u : 128u;
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, tg_threads, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageLoraAddmmNaxMetal] NAX pipeline unavailable.");
    }

    const QwenImageLoraAddmmNaxParams params{M, N, R, h_stride};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(h, 0);
    bind_weight_zero_budget(enc, up_scaled, 1);
    enc.set_input_array(base, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(params, 4);

    const size_t grid_x = static_cast<size_t>(N / 64u);
    const size_t grid_y = use_m32
        ? static_cast<size_t>((M + 31u) / 32u)
        : static_cast<size_t>((M + 63u) / 64u);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, 1u), MTL::Size(tg_threads, 1u, 1u));
  }

 private:
  int32_t epilogue_;
};

// ============================================================================
// 6B. QwenImageInt8LoraDownNaxMetal (Metal 4 NAX Apple10+ INT8-Act LoRA Down)
// ============================================================================

class QwenImageInt8LoraDownNaxMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImageInt8LoraDownNaxMetal(
      mlx::core::Stream s,
      uint32_t orig_m,
      mlx::core::Shape out_shape)
      : UnaryPrimitive(s),
        orig_m_(orig_m),
        out_shape_(std::move(out_shape)) {}

  DEFINE_NAME(QwenImageInt8LoraDownNaxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageInt8LoraDownNaxMetal&>(other);
    return orig_m_ == rhs.orig_m_ && out_shape_ == rhs.out_shape_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {out_shape_};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageInt8LoraDownNaxMetal] Metal only.");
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

    const uint32_t M = orig_m_;
    const uint32_t M_pad = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t R = static_cast<uint32_t>(bound[2].shape(1));
    const uint32_t tg_threads = (R <= 32u) ? 32u : 64u;

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, QwenImageKernel::Int8LoraDownNaxBf16);
    if (!pipe_entry_ok(entry, tg_threads, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageInt8LoraDownNaxMetal] NAX pipeline unavailable.");
    }

    const QwenImageInt8LoraDownNaxParams params{M, M_pad, K, R};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(params, 4);

    const size_t m_tiles = static_cast<size_t>((M + 15u) / 16u);
    const size_t n_tiles = static_cast<size_t>((R + 63u) / 64u);
    enc.dispatch_threadgroups(
        MTL::Size(m_tiles, n_tiles, 1u), MTL::Size(tg_threads, 1u, 1u));
  }

 private:
  uint32_t orig_m_;
  mlx::core::Shape out_shape_;
};

// ============================================================================
// 7. QwenImageSdpaNaxMetal (Metal 4 NAX Apple10+ Bidirectional FlashAttention)
// ============================================================================

class QwenImageSdpaNaxMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImageSdpaNaxMetal(mlx::core::Stream s, float scale, bool out_bshd)
      : UnaryPrimitive(s), scale_(scale), out_bshd_(out_bshd) {}

  DEFINE_NAME(QwenImageSdpaNaxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageSdpaNaxMetal&>(other);
    return scale_ == rhs.scale_ && out_bshd_ == rhs.out_bshd_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto B = inputs[0].shape(0);
    const auto H = inputs[0].shape(1);
    const auto Q_len = inputs[0].shape(2);
    const auto D = inputs[0].shape(3);
    if (out_bshd_) {
      return {mlx::core::Shape{
          B,
          Q_len,
          static_cast<mlx::core::ShapeElem>(H * D),
      }};
    }
    return {mlx::core::Shape{B, H, Q_len, D}};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageSdpaNaxMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t B = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t H = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t Q_len = static_cast<uint32_t>(inputs[0].shape(2));
    const uint32_t D = static_cast<uint32_t>(inputs[0].shape(3));
    const uint32_t H_kv = static_cast<uint32_t>(inputs[1].shape(1));
    const uint32_t KV_len = static_cast<uint32_t>(inputs[1].shape(2));

    // Zero-copy strided view for Q/K/V (e.g. `qkv_flat.split(3, -1)` passing
    // `[B, 1, N, D]` views with row stride `3 * D`), avoiding 3 full GPU copies.
    std::array<std::optional<array>, 3> copies;
    uint32_t q_row_stride = D;
    uint32_t k_row_stride = D;
    uint32_t v_row_stride = D;
    const size_t q_rows = inputs[0].size() / static_cast<size_t>(D);
    const size_t kv_rows = inputs[1].size() / static_cast<size_t>(D);
    const array& q_in = ensure_lora_h_row_strided_ref(
        inputs[0], q_rows, D, /*align_bytes=*/16u, copies[0], s, enc, q_row_stride);
    const array& k_in = ensure_lora_h_row_strided_ref(
        inputs[1], kv_rows, D, /*align_bytes=*/16u, copies[1], s, enc, k_row_stride);
    const array& v_in = ensure_lora_h_row_strided_ref(
        inputs[2], kv_rows, D, /*align_bytes=*/16u, copies[2], s, enc, v_row_stride);

    QwenImageKernel kern = QwenImageKernel::SdpaD384NaxBf16;
    uint32_t bq = 32u;
    uint32_t tg_threads = 192u;
    if (D == 384u) {
      kern = QwenImageKernel::SdpaD384NaxBf16;
      bq = 32u;
      tg_threads = 192u;
    } else if (D == 768u) {
      kern = QwenImageKernel::SdpaD768NaxBf16;
      bq = 16u;
      tg_threads = 192u;
    } else if (D == 1152u) {
      kern = QwenImageKernel::SdpaD1152NaxBf16;
      bq = 16u;
      tg_threads = 288u;
    } else {
      throw std::runtime_error(
          "[QwenImageSdpaNaxMetal] Only D in {384, 768, 1152} is supported.");
    }
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, tg_threads, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageSdpaNaxMetal] NAX SDPA pipeline unavailable.");
    }

    const float scale_log2e = scale_ * 1.4426950408889634f;
    const QwenImageSdpaNaxParams params{
        B,
        H,
        H_kv,
        Q_len,
        KV_len,
        out_bshd_ ? 1u : 0u,
        scale_log2e,
        q_row_stride,
        k_row_stride,
        v_row_stride,
        0u,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(q_in, 0);
    enc.set_input_array(k_in, 1);
    enc.set_input_array(v_in, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(params, 4);

    const size_t grid_x = static_cast<size_t>((Q_len + bq - 1u) / bq);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, static_cast<size_t>(H), static_cast<size_t>(B)),
        MTL::Size(tg_threads, 1u, 1u));
  }

 private:
  float scale_;
  bool out_bshd_;
};

// ============================================================================
// 8. QwenImageConv2d3x3NaxMetal (Metal 4 NAX Apple10+ VAE 3x3 Conv2d BF16)
// ============================================================================

class QwenImageConv2d3x3NaxMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImageConv2d3x3NaxMetal(
      mlx::core::Stream s,
      bool has_bias,
      bool has_residual)
      : UnaryPrimitive(s), has_bias_(has_bias), has_residual_(has_residual) {}

  DEFINE_NAME(QwenImageConv2d3x3NaxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageConv2d3x3NaxMetal&>(other);
    return has_bias_ == rhs.has_bias_ && has_residual_ == rhs.has_residual_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {mlx::core::Shape{
        inputs[0].shape(0),
        inputs[0].shape(1),
        inputs[0].shape(2),
        inputs[1].shape(0),
    }};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageConv2d3x3NaxMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 4> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    size_t cursor = 0u;
    const array& x = bind_in(cursor++);
    const array& w = bind_in(cursor++);
    const array* bias = has_bias_ ? &bind_in(cursor++) : nullptr;
    const array* residual = has_residual_ ? &bind_in(cursor++) : nullptr;

    if (out.size() > 0 && residual != nullptr &&
        can_donate_buffer(*residual, out, {&x, &w, bias})) {
      out.copy_shared_buffer(*residual);
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }
    if (out.size() == 0) {
      return;
    }

    const uint32_t B = static_cast<uint32_t>(x.shape(0));
    const uint32_t H = static_cast<uint32_t>(x.shape(1));
    const uint32_t W = static_cast<uint32_t>(x.shape(2));
    const uint32_t C_in = static_cast<uint32_t>(x.shape(3));
    const uint32_t C_out = static_cast<uint32_t>(w.shape(0));

    const bool use_c144 = (C_out == 144u);
    const QwenImageKernel kern = use_c144
        ? QwenImageKernel::Conv2d3x3NaxC144Bf16
        : QwenImageKernel::Conv2d3x3NaxBf16;
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, 192u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageConv2d3x3NaxMetal] NAX conv2d pipeline unavailable.");
    }

    const QwenImageConv3x3NaxParams params{
        B,
        H,
        W,
        C_in,
        C_out,
        has_bias_ ? 1u : 0u,
        has_residual_ ? 1u : 0u,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, w, 1);
    if (bias) {
      bind_weight_zero_budget(enc, *bias, 2);
    } else {
      enc.set_input_array(x, 2);
    }
    if (residual) {
      enc.set_input_array(*residual, 3);
    } else {
      enc.set_input_array(x, 3);
    }
    enc.set_output_array(out, 4);
    enc.set_bytes(params, 5);

    const size_t grid_x =
        use_c144 ? 1u : static_cast<size_t>((C_out + 95u) / 96u);
    const size_t grid_y = use_c144
        ? static_cast<size_t>((W + 15u) / 16u)
        : static_cast<size_t>((W + 31u) / 32u);
    const size_t grid_z =
        static_cast<size_t>(B) * static_cast<size_t>((H + 3u) / 4u);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, grid_z), MTL::Size(192u, 1u, 1u));
  }

 private:
  bool has_bias_;
  bool has_residual_;
};

// ============================================================================
// 8B. QwenImageUpsample2xConv2d3x3NaxMetal (Metal 4 NAX 4-Phase Upsample2x+Conv3x3)
// ============================================================================

class QwenImageUpsample2xConv2d3x3NaxMetal final
    : public mlx::core::UnaryPrimitive {
 public:
  QwenImageUpsample2xConv2d3x3NaxMetal(mlx::core::Stream s, bool has_bias)
      : UnaryPrimitive(s), has_bias_(has_bias) {}

  DEFINE_NAME(QwenImageUpsample2xConv2d3x3NaxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageUpsample2xConv2d3x3NaxMetal&>(other);
    return has_bias_ == rhs.has_bias_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {mlx::core::Shape{
        inputs[0].shape(0),
        static_cast<mlx::core::ShapeElem>(inputs[0].shape(1) * 2),
        static_cast<mlx::core::ShapeElem>(inputs[0].shape(2) * 2),
        inputs[1].shape(1),
    }};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error(
        "[QwenImageUpsample2xConv2d3x3NaxMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 3> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    const array& x = bind_in(0);
    const array& w_phases = bind_in(1);
    const array* bias = has_bias_ ? &bind_in(2) : nullptr;

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t B = static_cast<uint32_t>(x.shape(0));
    const uint32_t H = static_cast<uint32_t>(x.shape(1));
    const uint32_t W = static_cast<uint32_t>(x.shape(2));
    const uint32_t C_in = static_cast<uint32_t>(x.shape(3));
    const uint32_t C_out = static_cast<uint32_t>(w_phases.shape(1));

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, QwenImageKernel::Upsample2xConv2d3x3NaxBf16);
    if (!pipe_entry_ok(entry, 192u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageUpsample2xConv2d3x3NaxMetal] NAX upsample conv pipeline unavailable.");
    }

    const QwenImageUpsample2xConv3x3NaxParams params{
        B,
        H,
        W,
        C_in,
        C_out,
        has_bias_ ? 1u : 0u,
        0u,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, w_phases, 1);
    if (bias) {
      bind_weight_zero_budget(enc, *bias, 2);
    } else {
      enc.set_input_array(x, 2);
    }
    enc.set_output_array(out, 3);
    enc.set_bytes(params, 4);

    const size_t grid_x = static_cast<size_t>((C_out + 95u) / 96u);
    const size_t grid_y = static_cast<size_t>((W + 15u) / 16u);
    const size_t grid_z = static_cast<size_t>(B) * static_cast<size_t>(H);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, grid_z), MTL::Size(192u, 1u, 1u));
  }

 private:
  bool has_bias_;
};

// ============================================================================
// 8C. QwenImageConv2d3x3SmallOutNaxMetal (Metal 4 NAX 1 <= C_out <= 32, e.g. 96->3)
// ============================================================================

class QwenImageConv2d3x3SmallOutNaxMetal final
    : public mlx::core::UnaryPrimitive {
 public:
  QwenImageConv2d3x3SmallOutNaxMetal(
      mlx::core::Stream s,
      bool has_bias,
      bool clamp_unit)
      : UnaryPrimitive(s), has_bias_(has_bias), clamp_unit_(clamp_unit) {}

  DEFINE_NAME(QwenImageConv2d3x3SmallOutNaxMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageConv2d3x3SmallOutNaxMetal&>(other);
    return has_bias_ == rhs.has_bias_ && clamp_unit_ == rhs.clamp_unit_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {mlx::core::Shape{
        inputs[0].shape(0),
        inputs[0].shape(1),
        inputs[0].shape(2),
        inputs[1].shape(0),
    }};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error(
        "[QwenImageConv2d3x3SmallOutNaxMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 3> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    const array& x = bind_in(0);
    const array& w = bind_in(1);
    const array* bias = has_bias_ ? &bind_in(2) : nullptr;

    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const uint32_t B = static_cast<uint32_t>(x.shape(0));
    const uint32_t H = static_cast<uint32_t>(x.shape(1));
    const uint32_t W = static_cast<uint32_t>(x.shape(2));
    const uint32_t C_in = static_cast<uint32_t>(x.shape(3));
    const uint32_t C_out = static_cast<uint32_t>(w.shape(0));

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, QwenImageKernel::Conv2d3x3SmallOutNaxBf16);
    if (!pipe_entry_ok(entry, 192u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageConv2d3x3SmallOutNaxMetal] NAX small-out conv pipeline unavailable.");
    }

    const QwenImageConv3x3SmallOutNaxParams params{
        B,
        H,
        W,
        C_in,
        C_out,
        has_bias_ ? 1u : 0u,
        clamp_unit_ ? 1u : 0u,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, w, 1);
    if (bias) {
      bind_weight_zero_budget(enc, *bias, 2);
    } else {
      enc.set_input_array(x, 2);
    }
    enc.set_output_array(out, 3);
    enc.set_bytes(params, 4);

    const size_t grid_x = static_cast<size_t>((W + 31u) / 32u);
    const size_t grid_y = static_cast<size_t>((H + 5u) / 6u);
    const size_t grid_z = static_cast<size_t>(B);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, grid_z), MTL::Size(192u, 1u, 1u));
  }

 private:
  bool has_bias_;
  bool clamp_unit_;
};

// ============================================================================
// 9. QwenImageVaeRmsNormSiluMetal (Universal VAE Bias + Residual + RMSNorm + SiLU)
// ============================================================================

class QwenImageVaeRmsNormSiluMetal final : public mlx::core::fast::Custom {
 public:
  QwenImageVaeRmsNormSiluMetal(
      mlx::core::Stream s,
      float eps,
      bool has_bias,
      bool has_residual,
      bool emit_h_out,
      bool apply_silu)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImageVaeRmsNormSiluMetal has no fallback");
            }),
        eps_(eps),
        has_bias_(has_bias),
        has_residual_(has_residual),
        emit_h_out_(emit_h_out),
        apply_silu_(apply_silu) {}

  DEFINE_NAME(QwenImageVaeRmsNormSiluMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImageVaeRmsNormSiluMetal&>(other);
    return eps_ == rhs.eps_ && has_bias_ == rhs.has_bias_ &&
        has_residual_ == rhs.has_residual_ &&
        emit_h_out_ == rhs.emit_h_out_ && apply_silu_ == rhs.apply_silu_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    if (emit_h_out_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageVaeRmsNormSiluMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImageVaeRmsNormSiluMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Prepare each input individually so copying a non-contiguous auxiliary
    // tensor never bumps `inputs[0]`'s refcount (preserving safe `x` donation).
    std::array<std::optional<array>, 4> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    size_t cursor = 0u;
    const array& x = bind_in(cursor++);
    const array& gamma = bind_in(cursor++);
    const array* bias = has_bias_ ? &bind_in(cursor++) : nullptr;
    size_t res_idx = 0u;
    const array* residual = nullptr;
    if (has_residual_) {
      res_idx = cursor++;
      residual = &bind_in(res_idx);
    }

    // Safe in-place donation:
    //   - `!emit_h_out_`: every pixel's threads finish reading all channels of
    //     `x[pixel]` before writing `out_norm[pixel]` (and in the 2-pass scalar
    //     fallback, pass 2 reads & writes the same lane-owned `c`).
    //   - `emit_h_out_`: donate `x` to `h_out` (`outputs[0]`); donate `residual`
    //     to `norm_out` (`outputs[1]`) since every path finishes reading
    //     `residual` before writing `out` (pass 2 reads `h_out`, never `residual`).
    //   - `can_donate_buffer` enforces row-contiguity, zero offset, exact match,
    //     refcount == 1, and zero buffer aliasing across inputs.
    if (x.size() > 0 && !copies[0].has_value() &&
        can_donate_buffer(x, outputs[0], {&gamma, bias, residual})) {
      outputs[0].copy_shared_buffer(x);
    } else {
      outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    }
    if (emit_h_out_) {
      if (x.size() > 0 && residual != nullptr && !copies[res_idx].has_value() &&
          can_donate_buffer(*residual, outputs[1], {&x, &gamma, bias})) {
        outputs[1].copy_shared_buffer(*residual);
      } else {
        outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
      }
    }
    if (x.size() == 0) {
      return;
    }

    const Dtype dt = x.dtype();
    const uint32_t C = static_cast<uint32_t>(x.shape(-1));
    const uint64_t N_pix = static_cast<uint64_t>(x.size()) / static_cast<uint64_t>(C);

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::VaeRmsNormSiluBf16, dt));
    if (!pipe_entry_ok(entry, 128u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImageVaeRmsNormSiluMetal] Pipeline unavailable.");
    }

    const QwenImageVaeRmsNormSiluParams params{
        N_pix,
        C,
        has_bias_ ? 1u : 0u,
        has_residual_ ? 1u : 0u,
        emit_h_out_ ? 1u : 0u,
        apply_silu_ ? 1u : 0u,
        eps_,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, gamma, 1);
    if (bias) {
      bind_weight_zero_budget(enc, *bias, 2);
    } else {
      enc.set_input_array(x, 2);
    }
    if (residual) {
      enc.set_input_array(*residual, 3);
    } else {
      enc.set_input_array(x, 3);
    }
    if (emit_h_out_) {
      enc.set_output_array(outputs[0], 4);
      enc.set_output_array(outputs[1], 5);
    } else {
      // emit_h_out == 0: shader never writes slot 4; bind norm_out as dummy.
      enc.set_input_array(outputs[0], 4);
      enc.set_output_array(outputs[0], 5);
    }
    enc.set_bytes(params, 6);

    const uint64_t pix_per_tg =
        (dt == bfloat16 && C <= 128u && (C & 7u) == 0u) ? 8ull : 4ull;
    const uint64_t blocks = (N_pix + pix_per_tg - 1ull) / pix_per_tg;
    const size_t grid_x =
        static_cast<size_t>(std::min<uint64_t>(blocks, 1048576ull));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(128u, 1u, 1u));
  }

 private:
  float eps_;
  bool has_bias_;
  bool has_residual_;
  bool emit_h_out_;
  bool apply_silu_;
};

// ============================================================================
// 10. QwenImageToRgbU8Metal (Universal BF16/F16/F32 [-1, 1] -> RGB uint8)
// ============================================================================

class QwenImageToRgbU8Metal final : public mlx::core::UnaryPrimitive {
 public:
  explicit QwenImageToRgbU8Metal(mlx::core::Stream s) : UnaryPrimitive(s) {}

  DEFINE_NAME(QwenImageToRgbU8Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImageToRgbU8Metal] Metal only.");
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
    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::ToRgbU8Bf16, dt));
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/false)) {
      throw std::runtime_error("[QwenImageToRgbU8Metal] Pipeline unavailable.");
    }

    const uint64_t count = static_cast<uint64_t>(bound[0].size());
    const QwenImageToRgbU8Params params{count};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(params, 2);

    const uint64_t vec4s = (count + 3ull) / 4ull;
    const uint64_t groups = (vec4s + 255ull) / 256ull;
    const size_t grid_x = static_cast<size_t>(
        std::max<uint64_t>(1ull, std::min<uint64_t>(groups, 65536ull)));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(256u, 1u, 1u));
  }
};

// ============================================================================
// 11. QwenImageLmQkvMropeSplitMetal (Universal Qwen2.5-VL LM M-RoPE QKV split)
// ============================================================================

class QwenImageLmQkvMropeSplitMetal final : public mlx::core::fast::Custom {
 public:
  QwenImageLmQkvMropeSplitMetal(
      mlx::core::Stream s,
      int32_t h_q,
      int32_t h_kv,
      int32_t head_dim,
      bool cos_batched,
      uint32_t cos_row_stride)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImageLmQkvMropeSplitMetal has no fallback");
            }),
        h_q_(h_q),
        h_kv_(h_kv),
        head_dim_(head_dim),
        cos_batched_(cos_batched),
        cos_row_stride_(cos_row_stride) {}

  DEFINE_NAME(QwenImageLmQkvMropeSplitMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImageLmQkvMropeSplitMetal&>(other);
    return h_q_ == rhs.h_q_ && h_kv_ == rhs.h_kv_ &&
        head_dim_ == rhs.head_dim_ && cos_batched_ == rhs.cos_batched_ &&
        cos_row_stride_ == rhs.cos_row_stride_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto B = inputs[0].shape(0);
    const auto L = inputs[0].shape(1);
    const mlx::core::Shape q_shape{
        B,
        static_cast<mlx::core::ShapeElem>(h_q_),
        L,
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    const mlx::core::Shape kv_shape{
        B,
        static_cast<mlx::core::ShapeElem>(h_kv_),
        L,
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    return {q_shape, kv_shape, kv_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImageLmQkvMropeSplitMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImageLmQkvMropeSplitMetal] Inference-only.");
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
    if (outputs[0].size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t L = static_cast<uint32_t>(bound[0].shape(1));

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::LmQkvMropeSplitBf16, dt));
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/false)) {
      throw std::runtime_error(
          "[QwenImageLmQkvMropeSplitMetal] Pipeline unavailable.");
    }

    const QwenImageLmQkvMropeSplitParams params{
        B,
        L,
        static_cast<uint32_t>(h_q_),
        static_cast<uint32_t>(h_kv_),
        static_cast<uint32_t>(head_dim_),
        cos_batched_ ? 1u : 0u,
        cos_row_stride_,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    bind_weight_zero_budget(enc, bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_output_array(outputs[1], 4);
    enc.set_output_array(outputs[2], 5);
    enc.set_bytes(params, 6);

    const size_t grid_x = static_cast<size_t>(std::min<uint32_t>(L, 1048576u));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, static_cast<size_t>(B), 1u),
        MTL::Size(256u, 1u, 1u));
  }

 private:
  int32_t h_q_;
  int32_t h_kv_;
  int32_t head_dim_;
  bool cos_batched_;
  uint32_t cos_row_stride_;
};

// ============================================================================
// 12. QwenImage21LnModMetal (Scale-Only AdaLN + LayerNorm)
// ============================================================================

class QwenImage21LnModMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImage21LnModMetal(
      mlx::core::Stream s,
      uint32_t prefix_len,
      float eps,
      bool has_prefix,
      uint32_t batch_flags,
      bool precomputed = false)
      : UnaryPrimitive(s),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        batch_flags_(batch_flags),
        precomputed_(precomputed) {}

  DEFINE_NAME(QwenImage21LnModMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImage21LnModMetal&>(other);
    return prefix_len_ == rhs.prefix_len_ && eps_ == rhs.eps_ &&
        has_prefix_ == rhs.has_prefix_ && batch_flags_ == rhs.batch_flags_ &&
        precomputed_ == rhs.precomputed_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImage21LnModMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 3> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    const array& x = bind_in(0);
    const array& scale_t = bind_in(1);
    const array* scale_0 = has_prefix_ ? &bind_in(2) : nullptr;

    if (x.size() > 0 && can_donate_buffer(x, out, {&scale_t, scale_0})) {
      out.copy_shared_buffer(x);
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }
    if (out.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C)) {
      throw std::runtime_error("[QwenImage21LnModMetal] Invalid input shape.");
    }

    const Dtype dt = x.dtype();
    const bool use_fast_4096 = (dt == bfloat16 && C == 4096u);
    const QwenImageKernel kern = use_fast_4096
        ? QwenImageKernel::V21LnMod4096Bf16
        : kernel_with_dtype(QwenImageKernel::V21LnModBf16, dt);
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/true)) {
      throw std::runtime_error("[QwenImage21LnModMetal] Pipeline unavailable.");
    }

    const QwenImage21LnModParams params{
        B,
        S,
        prefix_len_,
        C,
        has_prefix_ ? 1u : 0u,
        batch_flags_,
        eps_,
        precomputed_ ? 1u : 0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, scale_t, 1);
    if (scale_0) {
      bind_weight_zero_budget(enc, *scale_0, 2);
    } else {
      enc.set_bytes(dummy, 2);
    }
    enc.set_output_array(out, 3);
    enc.set_bytes(params, 4);

    const size_t grid_x = static_cast<size_t>(std::min<uint32_t>(S, 1048576u));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, static_cast<size_t>(B), 1u), MTL::Size(256u, 1u, 1u));
  }

 private:
  uint32_t prefix_len_;
  float eps_;
  bool has_prefix_;
  uint32_t batch_flags_;
  bool precomputed_;
};

// ============================================================================
// 12B. QwenImage21LnMod4096I8Metal (B >= 1, C == 4096, BF16 + Per-64 INT8 Quant)
// ============================================================================

class QwenImage21LnMod4096I8Metal final : public mlx::core::fast::Custom {
 public:
  QwenImage21LnMod4096I8Metal(
      mlx::core::Stream s,
      uint32_t prefix_len,
      float eps,
      bool has_prefix,
      bool emit_m_out,
      uint32_t batch_flags = 0u,
      bool precomputed = false)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImage21LnMod4096I8Metal has no fallback");
            }),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        emit_m_out_(emit_m_out),
        batch_flags_(batch_flags),
        precomputed_(precomputed) {}

  DEFINE_NAME(QwenImage21LnMod4096I8Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImage21LnMod4096I8Metal&>(other);
    return prefix_len_ == rhs.prefix_len_ && eps_ == rhs.eps_ &&
        has_prefix_ == rhs.has_prefix_ && emit_m_out_ == rhs.emit_m_out_ &&
        batch_flags_ == rhs.batch_flags_ && precomputed_ == rhs.precomputed_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t M = static_cast<int64_t>(inputs[0].size() / 4096u);
    const int64_t m_pad = ((M + 31) / 32) * 32;
    const mlx::core::Shape xq_shape{
        static_cast<mlx::core::ShapeElem>(m_pad),
        static_cast<mlx::core::ShapeElem>(4096),
    };
    const mlx::core::Shape sa_shape{
        static_cast<mlx::core::ShapeElem>(64),
        static_cast<mlx::core::ShapeElem>(m_pad),
    };
    if (emit_m_out_) {
      return {inputs[0].shape(), xq_shape, sa_shape};
    }
    return {xq_shape, sa_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21LnMod4096I8Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21LnMod4096I8Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 3> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    const array& x = bind_in(0);
    const array& scale_t = bind_in(1);
    const array* scale_0 = has_prefix_ ? &bind_in(2) : nullptr;

    size_t out_cursor = 0u;
    array* out_m = emit_m_out_ ? &outputs[out_cursor++] : nullptr;
    array& out_xq = outputs[out_cursor++];
    array& out_x_sa = outputs[out_cursor++];

    if (out_m != nullptr) {
      if (x.size() > 0 && !copies[0].has_value() &&
          can_donate_buffer(x, *out_m, {&scale_t, scale_0})) {
        out_m->copy_shared_buffer(x);
      } else {
        out_m->set_data(allocator::malloc(out_m->nbytes()));
      }
    }
    out_xq.set_data(allocator::malloc(out_xq.nbytes()));
    out_x_sa.set_data(allocator::malloc(out_x_sa.nbytes()));
    if (x.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C) || C != 4096u) {
      throw std::runtime_error(
          "[QwenImage21LnMod4096I8Metal] Invalid input shape.");
    }
    const uint64_t M64 = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
    const uint32_t m_pad =
        static_cast<uint32_t>(((M64 + 31ull) / 32ull) * 32ull);

    const auto& entry =
        try_get_qwen_image_pipe_entry(d, QwenImageKernel::V21LnMod4096I8Bf16);
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21LnMod4096I8Metal] Pipeline unavailable.");
    }

    const uint32_t flags = (has_prefix_ ? 1u : 0u) |
        (emit_m_out_ ? 2u : 0u) | (precomputed_ ? 4u : 0u) |
        ((batch_flags_ & 0x3u) << 8u);
    const QwenImage21LnMod4096I8Params params{
        B,
        S,
        m_pad,
        prefix_len_,
        flags,
        eps_,
        0u,
        0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, scale_t, 1);
    if (scale_0) {
      bind_weight_zero_budget(enc, *scale_0, 2);
    } else {
      enc.set_bytes(dummy, 2);
    }
    if (out_m != nullptr) {
      enc.set_output_array(*out_m, 3);
    } else {
      enc.set_input_array(x, 3);
    }
    enc.set_output_array(out_xq, 4);
    enc.set_output_array(out_x_sa, 5);
    enc.set_bytes(params, 6);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint32_t>(m_pad, 1048576u));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(256u, 1u, 1u));
  }

 private:
  uint32_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool emit_m_out_;
  uint32_t batch_flags_;
  bool precomputed_;
};

// ============================================================================
// 13. QwenImage21TanhGatedAddLnModMetal (Tanh-Gated Add + Optional Scale-Only LN)
// ============================================================================

class QwenImage21TanhGatedAddLnModMetal final : public mlx::core::fast::Custom {
 public:
  QwenImage21TanhGatedAddLnModMetal(
      mlx::core::Stream s,
      uint32_t prefix_len,
      float eps,
      bool has_prefix,
      bool emit_h_out,
      bool emit_norm,
      uint32_t batch_flags,
      bool precomputed = false)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImage21TanhGatedAddLnModMetal has no fallback");
            }),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        emit_h_out_(emit_h_out),
        emit_norm_(emit_norm),
        batch_flags_(batch_flags),
        precomputed_(precomputed) {}

  DEFINE_NAME(QwenImage21TanhGatedAddLnModMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImage21TanhGatedAddLnModMetal&>(other);
    return prefix_len_ == rhs.prefix_len_ && eps_ == rhs.eps_ &&
        has_prefix_ == rhs.has_prefix_ && emit_h_out_ == rhs.emit_h_out_ &&
        emit_norm_ == rhs.emit_norm_ && batch_flags_ == rhs.batch_flags_ &&
        precomputed_ == rhs.precomputed_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    if (emit_h_out_ && emit_norm_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImage21TanhGatedAddLnModMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImage21TanhGatedAddLnModMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 6> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    size_t cursor = 0u;
    const array& x = bind_in(cursor++);
    const array& delta = bind_in(cursor++);
    const array& gate_t = bind_in(cursor++);
    const array* gate_0 = has_prefix_ ? &bind_in(cursor++) : nullptr;
    const array* scale_t = emit_norm_ ? &bind_in(cursor++) : nullptr;
    const array* scale_0 =
        (emit_norm_ && has_prefix_) ? &bind_in(cursor++) : nullptr;

    if (emit_h_out_) {
      if (x.size() > 0 &&
          can_donate_buffer(
              x, outputs[0], {&delta, &gate_t, gate_0, scale_t, scale_0})) {
        outputs[0].copy_shared_buffer(x);
      } else {
        outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
      }
      if (emit_norm_) {
        outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
      }
    } else {
      outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    }
    if (x.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C)) {
      throw std::runtime_error(
          "[QwenImage21TanhGatedAddLnModMetal] Invalid input shape.");
    }

    const Dtype dt = x.dtype();
    const bool use_fast_4096 = (dt == bfloat16 && C == 4096u);
    const QwenImageKernel kern = use_fast_4096
        ? QwenImageKernel::V21TanhGatedAddLnMod4096Bf16
        : kernel_with_dtype(QwenImageKernel::V21TanhGatedAddLnModBf16, dt);
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21TanhGatedAddLnModMetal] Pipeline unavailable.");
    }

    const QwenImage21TanhGatedAddLnModParams params{
        B,
        S,
        prefix_len_,
        C,
        has_prefix_ ? 1u : 0u,
        emit_h_out_ ? 1u : 0u,
        emit_norm_ ? 1u : 0u,
        batch_flags_,
        eps_,
        precomputed_ ? 1u : 0u,
        0u,
        0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    enc.set_input_array(delta, 1);
    bind_weight_zero_budget(enc, gate_t, 2);
    if (gate_0) {
      bind_weight_zero_budget(enc, *gate_0, 3);
    } else {
      enc.set_bytes(dummy, 3);
    }
    if (scale_t) {
      bind_weight_zero_budget(enc, *scale_t, 4);
    } else {
      enc.set_bytes(dummy, 4);
    }
    if (scale_0) {
      bind_weight_zero_budget(enc, *scale_0, 5);
    } else {
      enc.set_bytes(dummy, 5);
    }
    if (emit_h_out_) {
      enc.set_output_array(outputs[0], 6);
      if (emit_norm_) {
        enc.set_output_array(outputs[1], 7);
      } else {
        enc.set_input_array(outputs[0], 7);
      }
    } else {
      enc.set_input_array(outputs[0], 6);
      enc.set_output_array(outputs[0], 7);
    }
    enc.set_bytes(params, 8);

    const size_t grid_x = static_cast<size_t>(std::min<uint32_t>(S, 1048576u));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, static_cast<size_t>(B), 1u), MTL::Size(256u, 1u, 1u));
  }

 private:
  uint32_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool emit_h_out_;
  bool emit_norm_;
  uint32_t batch_flags_;
  bool precomputed_;
};

// ============================================================================
// 13B. QwenImage21TanhGatedAddLnMod4096I8Metal (B >= 1, C == 4096, BF16 + INT8)
// ============================================================================

class QwenImage21TanhGatedAddLnMod4096I8Metal final
    : public mlx::core::fast::Custom {
 public:
  QwenImage21TanhGatedAddLnMod4096I8Metal(
      mlx::core::Stream s,
      uint32_t prefix_len,
      float eps,
      bool has_prefix,
      bool emit_h_out,
      bool emit_m_out,
      uint32_t batch_flags = 0u,
      bool precomputed = false)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImage21TanhGatedAddLnMod4096I8Metal has no fallback");
            }),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        emit_h_out_(emit_h_out),
        emit_m_out_(emit_m_out),
        batch_flags_(batch_flags),
        precomputed_(precomputed) {}

  DEFINE_NAME(QwenImage21TanhGatedAddLnMod4096I8Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs =
        static_cast<const QwenImage21TanhGatedAddLnMod4096I8Metal&>(other);
    return prefix_len_ == rhs.prefix_len_ && eps_ == rhs.eps_ &&
        has_prefix_ == rhs.has_prefix_ && emit_h_out_ == rhs.emit_h_out_ &&
        emit_m_out_ == rhs.emit_m_out_ && batch_flags_ == rhs.batch_flags_ &&
        precomputed_ == rhs.precomputed_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t M = static_cast<int64_t>(inputs[0].size() / 4096u);
    const int64_t m_pad = ((M + 31) / 32) * 32;
    const mlx::core::Shape xq_shape{
        static_cast<mlx::core::ShapeElem>(m_pad),
        static_cast<mlx::core::ShapeElem>(4096),
    };
    const mlx::core::Shape sa_shape{
        static_cast<mlx::core::ShapeElem>(64),
        static_cast<mlx::core::ShapeElem>(m_pad),
    };
    std::vector<mlx::core::Shape> shapes;
    shapes.reserve(4u);
    if (emit_h_out_) {
      shapes.push_back(inputs[0].shape());
    }
    if (emit_m_out_) {
      shapes.push_back(inputs[0].shape());
    }
    shapes.push_back(xq_shape);
    shapes.push_back(sa_shape);
    return shapes;
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImage21TanhGatedAddLnMod4096I8Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImage21TanhGatedAddLnMod4096I8Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 6> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    size_t cursor = 0u;
    const array& x = bind_in(cursor++);
    const array& delta = bind_in(cursor++);
    const array& gate_t = bind_in(cursor++);
    const array* gate_0 = has_prefix_ ? &bind_in(cursor++) : nullptr;
    const array& scale_t = bind_in(cursor++);
    const array* scale_0 = has_prefix_ ? &bind_in(cursor++) : nullptr;

    size_t out_cursor = 0u;
    array* out_h = emit_h_out_ ? &outputs[out_cursor++] : nullptr;
    array* out_m = emit_m_out_ ? &outputs[out_cursor++] : nullptr;
    array& out_xq = outputs[out_cursor++];
    array& out_x_sa = outputs[out_cursor++];

    if (out_h != nullptr) {
      if (x.size() > 0 && !copies[0].has_value() &&
          can_donate_buffer(
              x, *out_h, {&delta, &gate_t, gate_0, &scale_t, scale_0})) {
        out_h->copy_shared_buffer(x);
      } else {
        out_h->set_data(allocator::malloc(out_h->nbytes()));
      }
      if (out_m != nullptr) {
        out_m->set_data(allocator::malloc(out_m->nbytes()));
      }
    } else if (out_m != nullptr) {
      if (x.size() > 0 && !copies[0].has_value() &&
          can_donate_buffer(
              x, *out_m, {&delta, &gate_t, gate_0, &scale_t, scale_0})) {
        out_m->copy_shared_buffer(x);
      } else {
        out_m->set_data(allocator::malloc(out_m->nbytes()));
      }
    }
    out_xq.set_data(allocator::malloc(out_xq.nbytes()));
    out_x_sa.set_data(allocator::malloc(out_x_sa.nbytes()));
    if (x.size() == 0) {
      return;
    }

    uint32_t B = 0u, S = 0u, C = 0u;
    if (!decompose_bsc(x, B, S, C) || C != 4096u) {
      throw std::runtime_error(
          "[QwenImage21TanhGatedAddLnMod4096I8Metal] Invalid input shape.");
    }
    const uint64_t M64 = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
    const uint32_t m_pad =
        static_cast<uint32_t>(((M64 + 31ull) / 32ull) * 32ull);

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, QwenImageKernel::V21TanhGatedAddLnMod4096I8Bf16);
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21TanhGatedAddLnMod4096I8Metal] Pipeline unavailable.");
    }

    const uint32_t flags = (has_prefix_ ? 1u : 0u) |
        (emit_h_out_ ? 2u : 0u) | (emit_m_out_ ? 4u : 0u) |
        (precomputed_ ? 8u : 0u) | ((batch_flags_ & 0xfu) << 8u);
    const QwenImage21TanhGatedAddLnMod4096I8Params params{
        B,
        S,
        m_pad,
        prefix_len_,
        flags,
        eps_,
        0u,
        0u,
    };

    const uint32_t dummy = 0u;
    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    enc.set_input_array(delta, 1);
    bind_weight_zero_budget(enc, gate_t, 2);
    if (gate_0) {
      bind_weight_zero_budget(enc, *gate_0, 3);
    } else {
      enc.set_bytes(dummy, 3);
    }
    bind_weight_zero_budget(enc, scale_t, 4);
    if (scale_0) {
      bind_weight_zero_budget(enc, *scale_0, 5);
    } else {
      enc.set_bytes(dummy, 5);
    }
    if (out_h != nullptr) {
      enc.set_output_array(*out_h, 6);
    } else {
      enc.set_input_array(x, 6);
    }
    if (out_m != nullptr) {
      enc.set_output_array(*out_m, 7);
    } else {
      enc.set_input_array(x, 7);
    }
    enc.set_output_array(out_xq, 8);
    enc.set_output_array(out_x_sa, 9);
    enc.set_bytes(params, 10);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint32_t>(m_pad, 1048576u));
    enc.dispatch_threadgroups(MTL::Size(grid_x, 1u, 1u), MTL::Size(256u, 1u, 1u));
  }

 private:
  uint32_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool emit_h_out_;
  bool emit_m_out_;
  uint32_t batch_flags_;
  bool precomputed_;
};

// ============================================================================
// 14. QwenImage21QkvNormRopeMetal (Single-Stream QKV + QK-RMSNorm + RoPE + Prefix KV)
// ============================================================================

class QwenImage21QkvNormRopeMetal final : public mlx::core::fast::Custom {
 public:
  QwenImage21QkvNormRopeMetal(
      mlx::core::Stream s,
      uint32_t num_heads,
      uint32_t head_dim,
      float eps,
      bool has_prefix_kv)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImage21QkvNormRopeMetal has no fallback");
            }),
        num_heads_(num_heads),
        head_dim_(head_dim),
        eps_(eps),
        has_prefix_kv_(has_prefix_kv) {}

  DEFINE_NAME(QwenImage21QkvNormRopeMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImage21QkvNormRopeMetal&>(other);
    return num_heads_ == rhs.num_heads_ && head_dim_ == rhs.head_dim_ &&
        eps_ == rhs.eps_ && has_prefix_kv_ == rhs.has_prefix_kv_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto B = inputs[0].shape(0);
    const auto S = inputs[0].shape(1);
    const auto S_prefix = has_prefix_kv_ ? inputs[5].shape(2) : 0;
    const mlx::core::Shape q_shape{
        B,
        static_cast<mlx::core::ShapeElem>(num_heads_),
        S,
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    const mlx::core::Shape kv_shape{
        B,
        static_cast<mlx::core::ShapeElem>(num_heads_),
        static_cast<mlx::core::ShapeElem>(S_prefix + S),
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    return {q_shape, kv_shape, kv_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21QkvNormRopeMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21QkvNormRopeMetal] Inference-only.");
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
    if (outputs[0].size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t S_prefix =
        has_prefix_kv_ ? static_cast<uint32_t>(bound[5].shape(2)) : 0u;

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::V21QkvNormRopeBf16, dt));
    if (!pipe_entry_ok(entry, 128u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21QkvNormRopeMetal] Pipeline unavailable.");
    }

    const QwenImage21QkvNormRopeParams params{
        B,
        num_heads_,
        head_dim_,
        S,
        S_prefix,
        eps_,
        0u,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(bound[0], 0);
    bind_weight_zero_budget(enc, bound[1], 1);
    bind_weight_zero_budget(enc, bound[2], 2);
    bind_weight_zero_budget(enc, bound[3], 3);
    bind_weight_zero_budget(enc, bound[4], 4);
    if (has_prefix_kv_) {
      enc.set_input_array(bound[5], 5);
      enc.set_input_array(bound[6], 6);
    } else {
      enc.set_input_array(bound[0], 5);
      enc.set_input_array(bound[0], 6);
    }
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_output_array(outputs[2], 9);
    enc.set_bytes(params, 10);

    const size_t head_groups = static_cast<size_t>((num_heads_ + 3u) / 4u);
    enc.dispatch_threadgroups(
        MTL::Size(
            head_groups,
            static_cast<size_t>(S_prefix) + static_cast<size_t>(S),
            static_cast<size_t>(B)),
        MTL::Size(128u, 1u, 1u));
  }

 private:
  uint32_t num_heads_;
  uint32_t head_dim_;
  float eps_;
  bool has_prefix_kv_;
};

// ============================================================================
// 15. QwenImage21BhsdToI8Metal (SDPA BHSD/BSHD [B, H, S, 128] -> Per-64 INT8)
// ============================================================================

class QwenImage21BhsdToI8Metal final : public mlx::core::fast::Custom {
 public:
  explicit QwenImage21BhsdToI8Metal(mlx::core::Stream s, bool has_x1 = false)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImage21BhsdToI8Metal has no fallback");
            }),
        has_x1_(has_x1) {}

  DEFINE_NAME(QwenImage21BhsdToI8Metal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImage21BhsdToI8Metal&>(other);
    return has_x1_ == rhs.has_x1_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const int64_t B = has_x1_ ? 2 : inputs[0].shape(0);
    const int64_t H = inputs[0].shape(1);
    const int64_t S = inputs[0].shape(2);
    const int64_t M = B * S;
    const int64_t m_pad = ((M + 31) / 32) * 32;
    return {
        mlx::core::Shape{
            static_cast<mlx::core::ShapeElem>(m_pad),
            static_cast<mlx::core::ShapeElem>(H * 128),
        },
        mlx::core::Shape{
            static_cast<mlx::core::ShapeElem>(H * 2),
            static_cast<mlx::core::ShapeElem>(m_pad),
        },
    };
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21BhsdToI8Metal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21BhsdToI8Metal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::optional<array> copy0, copy1;
    const bool x0_is_bshd = is_physical_bshd_128(inputs[0]);
    const array& x0 = x0_is_bshd
        ? inputs[0]
        : ensure_aligned_contiguous_one(inputs[0], copy0, s, enc);
    bool x1_is_bshd = false;
    const array* x1_ptr = nullptr;
    if (has_x1_) {
      x1_is_bshd = is_physical_bshd_128(inputs[1]);
      x1_ptr = x1_is_bshd
          ? &inputs[1]
          : &ensure_aligned_contiguous_one(inputs[1], copy1, s, enc);
    }

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (x0.size() == 0) {
      return;
    }

    const uint32_t B = static_cast<uint32_t>(x0.shape(0));
    const uint32_t H = static_cast<uint32_t>(x0.shape(1));
    const uint32_t S = static_cast<uint32_t>(x0.shape(2));
    const uint64_t M64 = has_x1_
        ? (static_cast<uint64_t>(S) * 2ull)
        : (static_cast<uint64_t>(B) * static_cast<uint64_t>(S));
    const uint32_t m_pad =
        static_cast<uint32_t>(((M64 + 31ull) / 32ull) * 32ull);

    const auto& entry =
        try_get_qwen_image_pipe_entry(d, QwenImageKernel::V21BhsdToI8Bf16);
    if (!pipe_entry_ok(entry, 256u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21BhsdToI8Metal] Pipeline unavailable.");
    }

    const uint32_t flags = (x0_is_bshd ? 1u : 0u) | (has_x1_ ? 2u : 0u) |
        (x1_is_bshd ? 4u : 0u);
    const QwenImage21BhsdToI8Params params{B, H, S, m_pad, flags, 0u, 0u, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x0, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(params, 3);
    enc.set_input_array(x1_ptr ? *x1_ptr : x0, 4);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint32_t>(m_pad, 1048576u));
    const size_t grid_y = static_cast<size_t>((H * 2u + 63u) / 64u);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, 1u), MTL::Size(256u, 1u, 1u));
  }

 private:
  bool has_x1_;
};

// ============================================================================
// 16. QwenImage21LmQkNormMropeMetal (Qwen3-VL LM Split Q/K/V + QK-Norm + M-RoPE)
// ============================================================================

class QwenImage21LmQkNormMropeMetal final : public mlx::core::fast::Custom {
 public:
  QwenImage21LmQkNormMropeMetal(
      mlx::core::Stream s,
      int32_t h_q,
      int32_t h_kv,
      int32_t head_dim,
      bool cos_batched,
      uint32_t cos_row_stride,
      float eps)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error(
                  "QwenImage21LmQkNormMropeMetal has no fallback");
            }),
        h_q_(h_q),
        h_kv_(h_kv),
        head_dim_(head_dim),
        cos_batched_(cos_batched),
        cos_row_stride_(cos_row_stride),
        eps_(eps) {}

  DEFINE_NAME(QwenImage21LmQkNormMropeMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImage21LmQkNormMropeMetal&>(other);
    return h_q_ == rhs.h_q_ && h_kv_ == rhs.h_kv_ &&
        head_dim_ == rhs.head_dim_ && cos_batched_ == rhs.cos_batched_ &&
        cos_row_stride_ == rhs.cos_row_stride_ && eps_ == rhs.eps_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    const auto B = inputs[0].shape(0);
    const auto L = inputs[0].shape(1);
    const mlx::core::Shape q_shape{
        B,
        static_cast<mlx::core::ShapeElem>(h_q_),
        L,
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    const mlx::core::Shape kv_shape{
        B,
        static_cast<mlx::core::ShapeElem>(h_kv_),
        L,
        static_cast<mlx::core::ShapeElem>(head_dim_),
    };
    return {q_shape, kv_shape, kv_shape};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[QwenImage21LmQkNormMropeMetal] Metal only.");
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error(
        "[QwenImage21LmQkNormMropeMetal] Inference-only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const Dtype dt = inputs[0].dtype();
    const uint32_t B = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t L = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t uHq = static_cast<uint32_t>(h_q_);
    const uint32_t uHkv = static_cast<uint32_t>(h_kv_);
    const uint32_t uD = static_cast<uint32_t>(head_dim_);
    const size_t itemsize = inputs[0].itemsize();
    const size_t qk_align = (uD == 128u) ? (itemsize * 2u) : itemsize;
    const size_t v_align = (uD == 128u) ? (itemsize * 4u) : itemsize;

    std::array<std::optional<array>, 7> copies;
    uint32_t q_row_stride = 0u;
    uint32_t k_row_stride = 0u;
    uint32_t v_row_stride = 0u;
    const array& q_in = ensure_lm_stream_strided_ref(
        inputs[0], B, L, uHq, uD, qk_align, copies[0], s, enc, q_row_stride);
    const array& k_in = ensure_lm_stream_strided_ref(
        inputs[1], B, L, uHkv, uD, qk_align, copies[1], s, enc, k_row_stride);
    const array& v_in = ensure_lm_stream_strided_ref(
        inputs[2], B, L, uHkv, uD, v_align, copies[2], s, enc, v_row_stride);
    const array& q_norm_w =
        ensure_aligned_contiguous_one(inputs[3], copies[3], s, enc);
    const array& k_norm_w =
        ensure_aligned_contiguous_one(inputs[4], copies[4], s, enc);
    const array& cos_arr =
        ensure_aligned_contiguous_one(inputs[5], copies[5], s, enc);
    const array& sin_arr =
        ensure_aligned_contiguous_one(inputs[6], copies[6], s, enc);

    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }
    if (outputs[0].size() == 0) {
      return;
    }

    const auto& entry = try_get_qwen_image_pipe_entry(
        d, kernel_with_dtype(QwenImageKernel::V21LmQkNormMropeBf16, dt));
    if (!pipe_entry_ok(entry, 128u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21LmQkNormMropeMetal] Pipeline unavailable.");
    }

    const QwenImage21LmQkNormMropeParams params{
        B,
        L,
        uHq,
        uHkv,
        uD,
        cos_batched_ ? 1u : 0u,
        cos_row_stride_,
        eps_,
        q_row_stride,
        k_row_stride,
        v_row_stride,
        0u,
    };

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(q_in, 0);
    enc.set_input_array(k_in, 1);
    enc.set_input_array(v_in, 2);
    bind_weight_zero_budget(enc, q_norm_w, 3);
    bind_weight_zero_budget(enc, k_norm_w, 4);
    bind_weight_zero_budget(enc, cos_arr, 5);
    bind_weight_zero_budget(enc, sin_arr, 6);
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_output_array(outputs[2], 9);
    enc.set_bytes(params, 10);

    const size_t head_groups = static_cast<size_t>((uHq + uHkv + 3u) / 4u);
    enc.dispatch_threadgroups(
        MTL::Size(head_groups, static_cast<size_t>(L), static_cast<size_t>(B)),
        MTL::Size(128u, 1u, 1u));
  }

 private:
  int32_t h_q_;
  int32_t h_kv_;
  int32_t head_dim_;
  bool cos_batched_;
  uint32_t cos_row_stride_;
  float eps_;
};

// ============================================================================
// 17. QwenImage21Q8GemmSimdMetal (Universal M1-M5 simdgroup_matrix Q8_0 GEMM)
// ============================================================================

class QwenImage21Q8GemmSimdMetal final : public mlx::core::UnaryPrimitive {
 public:
  QwenImage21Q8GemmSimdMetal(mlx::core::Stream s, bool has_gate)
      : UnaryPrimitive(s), has_gate_(has_gate) {}

  DEFINE_NAME(QwenImage21Q8GemmSimdMetal)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const QwenImage21Q8GemmSimdMetal&>(other);
    return has_gate_ == rhs.has_gate_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    mlx::core::Shape out_shape = inputs[0].shape();
    out_shape.back() = inputs[1].shape(0);
    return {out_shape};
  }

  void eval_cpu(const std::vector<mlx::core::array>&, mlx::core::array&)
      override {
    throw std::runtime_error("[QwenImage21Q8GemmSimdMetal] Metal only.");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;

    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::array<std::optional<array>, 4> copies;
    auto bind_in = [&](size_t idx) -> const array& {
      return ensure_aligned_contiguous_one(inputs[idx], copies[idx], s, enc);
    };

    const array& x = bind_in(0);
    const array& w_u32 = bind_in(1);
    const array& scales = bind_in(2);
    const array* gate = has_gate_ ? &bind_in(3) : nullptr;

    if (out.size() > 0 && gate != nullptr && !copies[3].has_value() &&
        can_donate_buffer(*gate, out, {&x, &w_u32, &scales})) {
      out.copy_shared_buffer(*gate);
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }
    if (out.size() == 0) {
      return;
    }

    const uint32_t K = static_cast<uint32_t>(x.shape(-1));
    const uint32_t N = static_cast<uint32_t>(w_u32.shape(0));
    const uint32_t M =
        static_cast<uint32_t>(static_cast<uint64_t>(x.size()) / K);

    const bool use_gemv = (M <= 4u);
    const QwenImageKernel kern = use_gemv
        ? (has_gate_ ? QwenImageKernel::V21Q8GemvSimdSwigluBf16
                     : QwenImageKernel::V21Q8GemvSimdBf16)
        : (has_gate_ ? QwenImageKernel::V21Q8GemmSimdSwigluBf16
                     : QwenImageKernel::V21Q8GemmSimdBf16);
    const auto& entry = try_get_qwen_image_pipe_entry(d, kern);
    if (!pipe_entry_ok(entry, 128u, /*require_simd32=*/true)) {
      throw std::runtime_error(
          "[QwenImage21Q8GemmSimdMetal] Pipeline unavailable.");
    }

    const QwenImage21Q8GemmSimdParams params{M, N, K, 0u};

    enc.set_compute_pipeline_state(entry.pipe);
    enc.set_input_array(x, 0);
    bind_weight_zero_budget(enc, w_u32, 1);
    bind_weight_zero_budget(enc, scales, 2);
    if (gate) {
      enc.set_input_array(*gate, 3);
    } else {
      enc.set_input_array(x, 3);
    }
    enc.set_output_array(out, 4);
    enc.set_bytes(params, 5);

    if (use_gemv) {
      const size_t grid_x = static_cast<size_t>((N + 3u) / 4u);
      enc.dispatch_threadgroups(
          MTL::Size(grid_x, 1u, 1u), MTL::Size(128u, 1u, 1u));
    } else {
      const size_t grid_x = static_cast<size_t>((N + 63u) / 64u);
      const size_t grid_y = static_cast<size_t>((M + 63u) / 64u);
      enc.dispatch_threadgroups(
          MTL::Size(grid_x, grid_y, 1u), MTL::Size(128u, 1u, 1u));
    }
  }

 private:
  bool has_gate_;
};

}  // namespace

namespace mlx::core::qwen_image_ops {

const std::vector<std::string>& kernel_names() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v;
    v.reserve(static_cast<size_t>(QwenImageKernel::Count));
    for (uint8_t i = 0u; i < static_cast<uint8_t>(QwenImageKernel::Count); ++i) {
      v.emplace_back(qwen_image_kernel_symbol(static_cast<QwenImageKernel>(i)));
    }
    return v;
  }();
  return names;
}

}  // namespace mlx::core::qwen_image_ops
#endif

// ============================================================================
// C++ Dispatch Entry Points
// ============================================================================

std::optional<mlx::core::array> qwen_image_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array& shift_t,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one) {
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
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt)) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C)) {
    return std::nullopt;
  }

  const bool has_scale_0 = scale_0_opt != nullptr;
  const bool has_shift_0 = shift_0_opt != nullptr;
  if (has_scale_0 != has_shift_0) {
    return std::nullopt;
  }
  const bool has_zero_cond = has_scale_0;
  uint32_t clamped_target_len = 0u;
  if (has_zero_cond) {
    if (target_len < 0) {
      return std::nullopt;
    }
    clamped_target_len = static_cast<uint32_t>(
        std::min<int64_t>(target_len, static_cast<int64_t>(S)));
  }

  bool st_batched = false, sht_batched = false;
  bool s0_batched = false, sh0_batched = false;
  if (!validate_mod_tensor(scale_t, x, dt, B, C, st_batched) ||
      !validate_mod_tensor(shift_t, x, dt, B, C, sht_batched)) {
    return std::nullopt;
  }
  if (has_zero_cond) {
    if (!validate_mod_tensor(*scale_0_opt, x, dt, B, C, s0_batched) ||
        !validate_mod_tensor(*shift_0_opt, x, dt, B, C, sh0_batched)) {
      return std::nullopt;
    }
  }

  const uint32_t batch_flags = (st_batched ? 1u : 0u) |
      (sht_batched ? 2u : 0u) | (s0_batched ? 4u : 0u) |
      (sh0_batched ? 8u : 0u);

  auto& d = metal::device(s.device);
  const bool use_fast_3072 = (dt == bfloat16 && C == 3072u);
  const QwenImageKernel kern = use_fast_3072
      ? QwenImageKernel::LnMod3072Bf16
      : kernel_with_dtype(QwenImageKernel::LnModBf16, dt);
  const uint32_t tg_threads = use_fast_3072 ? 192u : 256u;
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          tg_threads,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_zero_cond ? 5u : 3u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  in_arrs.push_back(shift_t);
  if (has_zero_cond) {
    in_arrs.push_back(*scale_0_opt);
    in_arrs.push_back(*shift_0_opt);
  }

  return array(
      x.shape(),
      dt,
      std::make_shared<QwenImageLnModMetal>(
          s, clamped_target_len, eps, has_zero_cond, batch_flags, scale_plus_one),
      std::move(in_arrs));
#else
  (void)x;
  (void)scale_t;
  (void)shift_t;
  (void)scale_0_opt;
  (void)shift_0_opt;
  (void)target_len;
  (void)eps;
  (void)scale_plus_one;
  return std::nullopt;
#endif
}

std::optional<std::tuple<
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_ln_mod_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array& shift_t,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    bool emit_m_out) {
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
  if (x.dtype() != bfloat16) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C) || B != 1u || C != 3072u) {
    return std::nullopt;
  }
  constexpr uint32_t kMaxS =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 31u;
  if (S < 1u || S > kMaxS) {
    return std::nullopt;
  }

  const bool has_scale_0 = scale_0_opt != nullptr;
  const bool has_shift_0 = shift_0_opt != nullptr;
  if (has_scale_0 != has_shift_0) {
    return std::nullopt;
  }
  const bool has_zero_cond = has_scale_0;
  uint32_t clamped_target_len = 0u;
  if (has_zero_cond) {
    if (target_len < 0) {
      return std::nullopt;
    }
    clamped_target_len = static_cast<uint32_t>(
        std::min<int64_t>(target_len, static_cast<int64_t>(S)));
  }

  bool st_batched = false, sht_batched = false;
  bool s0_batched = false, sh0_batched = false;
  if (!validate_mod_tensor(scale_t, x, bfloat16, 1u, 3072u, st_batched) ||
      !validate_mod_tensor(shift_t, x, bfloat16, 1u, 3072u, sht_batched)) {
    return std::nullopt;
  }
  if (has_zero_cond) {
    if (!validate_mod_tensor(*scale_0_opt, x, bfloat16, 1u, 3072u, s0_batched) ||
        !validate_mod_tensor(*shift_0_opt, x, bfloat16, 1u, 3072u, sh0_batched)) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, QwenImageKernel::LnMod3072I8Bf16),
          192u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_zero_cond ? 5u : 3u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  in_arrs.push_back(shift_t);
  if (has_zero_cond) {
    in_arrs.push_back(*scale_0_opt);
    in_arrs.push_back(*shift_0_opt);
  }

  const uint32_t m_pad = ((S + 31u) / 32u) * 32u;
  const Shape xq_shape{
      static_cast<ShapeElem>(m_pad),
      static_cast<ShapeElem>(3072),
  };
  const Shape sa_shape{
      static_cast<ShapeElem>(48),
      static_cast<ShapeElem>(m_pad),
  };

  auto prim = std::make_shared<QwenImageLnModI8Metal>(
      s, clamped_target_len, eps, has_zero_cond, scale_plus_one, emit_m_out);
  if (emit_m_out) {
    auto outs = array::make_arrays(
        {x.shape(), xq_shape, sa_shape},
        {bfloat16, int8, float32},
        std::move(prim),
        std::move(in_arrs));
    return std::make_tuple(
        std::optional<array>(std::move(outs[0])),
        std::move(outs[1]),
        std::move(outs[2]));
  }
  auto outs = array::make_arrays(
      {xq_shape, sa_shape},
      {int8, float32},
      std::move(prim),
      std::move(in_arrs));
  return std::make_tuple(
      std::optional<array>(std::nullopt),
      std::move(outs[0]),
      std::move(outs[1]));
#else
  (void)x;
  (void)scale_t;
  (void)shift_t;
  (void)scale_0_opt;
  (void)shift_0_opt;
  (void)target_len;
  (void)eps;
  (void)scale_plus_one;
  (void)emit_m_out;
  return std::nullopt;
#endif
}

std::optional<
    std::pair<std::optional<mlx::core::array>, std::optional<mlx::core::array>>>
qwen_image_gated_add_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array* scale_t_opt,
    const mlx::core::array* shift_t_opt,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    bool emit_h_out) {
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
  if (!is_supported_dtype(dt) || delta.dtype() != dt ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C)) {
    return std::nullopt;
  }

  const bool has_bias = bias_opt != nullptr;
  if (has_bias) {
    if (bias_opt->dtype() != dt || bias_opt->ndim() != 1 ||
        bias_opt->shape(0) != static_cast<int64_t>(C)) {
      return std::nullopt;
    }
  }

  const bool has_scale_t = scale_t_opt != nullptr;
  const bool has_shift_t = shift_t_opt != nullptr;
  if (has_scale_t != has_shift_t) {
    return std::nullopt;
  }
  const bool emit_norm = has_scale_t;
  if (!emit_h_out && !emit_norm) {
    return std::nullopt;
  }
  if (emit_norm && (!std::isfinite(eps) || eps < 0.0f)) {
    return std::nullopt;
  }

  const bool has_gate_0 = gate_0_opt != nullptr;
  const bool has_scale_0 = scale_0_opt != nullptr;
  const bool has_shift_0 = shift_0_opt != nullptr;
  bool has_zero_cond = false;
  if (emit_norm) {
    if (has_gate_0 != has_scale_0 || has_gate_0 != has_shift_0) {
      return std::nullopt;
    }
    has_zero_cond = has_gate_0;
  } else {
    if (has_scale_0 || has_shift_0) {
      return std::nullopt;
    }
    has_zero_cond = has_gate_0;
  }

  uint32_t clamped_target_len = 0u;
  if (has_zero_cond) {
    if (target_len < 0) {
      return std::nullopt;
    }
    clamped_target_len = static_cast<uint32_t>(
        std::min<int64_t>(target_len, static_cast<int64_t>(S)));
  }

  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, sht_batched = false;
  bool s0_batched = false, sh0_batched = false;
  if (!validate_mod_tensor(gate_t, x, dt, B, C, gt_batched)) {
    return std::nullopt;
  }
  if (has_zero_cond &&
      !validate_mod_tensor(*gate_0_opt, x, dt, B, C, g0_batched)) {
    return std::nullopt;
  }
  if (emit_norm) {
    if (!validate_mod_tensor(*scale_t_opt, x, dt, B, C, st_batched) ||
        !validate_mod_tensor(*shift_t_opt, x, dt, B, C, sht_batched)) {
      return std::nullopt;
    }
    if (has_zero_cond) {
      if (!validate_mod_tensor(*scale_0_opt, x, dt, B, C, s0_batched) ||
          !validate_mod_tensor(*shift_0_opt, x, dt, B, C, sh0_batched)) {
        return std::nullopt;
      }
    }
  }

  const uint32_t batch_flags = (gt_batched ? 1u : 0u) |
      (g0_batched ? 2u : 0u) | (st_batched ? 4u : 0u) |
      (sht_batched ? 8u : 0u) | (s0_batched ? 16u : 0u) |
      (sh0_batched ? 32u : 0u);

  auto& d = metal::device(s.device);
  const bool use_fast_3072 = (dt == bfloat16 && C == 3072u && !has_bias);
  const QwenImageKernel kern = use_fast_3072
      ? QwenImageKernel::GatedAddLnMod3072Bf16
      : kernel_with_dtype(QwenImageKernel::GatedAddLnModBf16, dt);
  const uint32_t tg_threads = use_fast_3072 ? 192u : 256u;
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          tg_threads,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(9u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }
  if (has_zero_cond) {
    in_arrs.push_back(*gate_0_opt);
  }
  if (emit_norm) {
    in_arrs.push_back(*scale_t_opt);
    in_arrs.push_back(*shift_t_opt);
    if (has_zero_cond) {
      in_arrs.push_back(*scale_0_opt);
      in_arrs.push_back(*shift_0_opt);
    }
  }

  auto prim = std::make_shared<QwenImageGatedAddLnModMetal>(
      s,
      clamped_target_len,
      emit_norm ? eps : 0.0f,
      has_bias,
      has_zero_cond,
      emit_h_out,
      emit_norm,
      batch_flags,
      scale_plus_one);
  if (emit_h_out && emit_norm) {
    auto outs = array::make_arrays(
        {x.shape(), x.shape()}, {dt, dt}, std::move(prim), std::move(in_arrs));
    return std::make_pair(
        std::optional<array>(std::move(outs[0])),
        std::optional<array>(std::move(outs[1])));
  }
  auto outs = array::make_arrays(
      {x.shape()}, {dt}, std::move(prim), std::move(in_arrs));
  if (emit_h_out) {
    return std::make_pair(
        std::optional<array>(std::move(outs[0])), std::optional<array>(std::nullopt));
  }
  return std::make_pair(
      std::optional<array>(std::nullopt), std::optional<array>(std::move(outs[0])));
#else
  (void)x;
  (void)delta;
  (void)bias_opt;
  (void)gate_t;
  (void)gate_0_opt;
  (void)scale_t_opt;
  (void)shift_t_opt;
  (void)scale_0_opt;
  (void)shift_0_opt;
  (void)target_len;
  (void)eps;
  (void)scale_plus_one;
  (void)emit_h_out;
  return std::nullopt;
#endif
}

std::optional<std::tuple<
    std::optional<mlx::core::array>,
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_gated_add_ln_mod_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array& scale_t,
    const mlx::core::array& shift_t,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    bool emit_h_out,
    bool emit_m_out) {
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
  if (bias_opt != nullptr) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C) || B != 1u || C != 3072u) {
    return std::nullopt;
  }
  constexpr uint32_t kMaxS =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 31u;
  if (S < 1u || S > kMaxS) {
    return std::nullopt;
  }

  const bool has_gate_0 = gate_0_opt != nullptr;
  const bool has_scale_0 = scale_0_opt != nullptr;
  const bool has_shift_0 = shift_0_opt != nullptr;
  if (has_gate_0 != has_scale_0 || has_gate_0 != has_shift_0) {
    return std::nullopt;
  }
  const bool has_zero_cond = has_gate_0;
  uint32_t clamped_target_len = 0u;
  if (has_zero_cond) {
    if (target_len < 0) {
      return std::nullopt;
    }
    clamped_target_len = static_cast<uint32_t>(
        std::min<int64_t>(target_len, static_cast<int64_t>(S)));
  }

  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, sht_batched = false;
  bool s0_batched = false, sh0_batched = false;
  if (!validate_mod_tensor(gate_t, x, bfloat16, 1u, 3072u, gt_batched) ||
      !validate_mod_tensor(scale_t, x, bfloat16, 1u, 3072u, st_batched) ||
      !validate_mod_tensor(shift_t, x, bfloat16, 1u, 3072u, sht_batched)) {
    return std::nullopt;
  }
  if (has_zero_cond) {
    if (!validate_mod_tensor(*gate_0_opt, x, bfloat16, 1u, 3072u, g0_batched) ||
        !validate_mod_tensor(*scale_0_opt, x, bfloat16, 1u, 3072u, s0_batched) ||
        !validate_mod_tensor(*shift_0_opt, x, bfloat16, 1u, 3072u, sh0_batched)) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, QwenImageKernel::GatedAddLnMod3072I8Bf16),
          192u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(8u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_zero_cond) {
    in_arrs.push_back(*gate_0_opt);
  }
  in_arrs.push_back(scale_t);
  in_arrs.push_back(shift_t);
  if (has_zero_cond) {
    in_arrs.push_back(*scale_0_opt);
    in_arrs.push_back(*shift_0_opt);
  }

  const uint32_t m_pad = ((S + 31u) / 32u) * 32u;
  const Shape xq_shape{
      static_cast<ShapeElem>(m_pad),
      static_cast<ShapeElem>(3072),
  };
  const Shape sa_shape{
      static_cast<ShapeElem>(48),
      static_cast<ShapeElem>(m_pad),
  };

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  shapes.reserve(4u);
  dtypes.reserve(4u);
  if (emit_h_out) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  if (emit_m_out) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  shapes.push_back(xq_shape);
  dtypes.push_back(int8);
  shapes.push_back(sa_shape);
  dtypes.push_back(float32);

  auto prim = std::make_shared<QwenImageGatedAddLnModI8Metal>(
      s,
      clamped_target_len,
      eps,
      has_zero_cond,
      emit_h_out,
      emit_m_out,
      scale_plus_one);
  auto outs = array::make_arrays(
      std::move(shapes), std::move(dtypes), std::move(prim), std::move(in_arrs));

  size_t idx = 0u;
  std::optional<array> h_res =
      emit_h_out ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  std::optional<array> m_res =
      emit_m_out ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  array xq_res = std::move(outs[idx++]);
  array sa_res = std::move(outs[idx++]);
  return std::make_tuple(
      std::move(h_res),
      std::move(m_res),
      std::move(xq_res),
      std::move(sa_res));
#else
  (void)x;
  (void)delta;
  (void)bias_opt;
  (void)gate_t;
  (void)gate_0_opt;
  (void)scale_t;
  (void)shift_t;
  (void)scale_0_opt;
  (void)shift_0_opt;
  (void)target_len;
  (void)eps;
  (void)scale_plus_one;
  (void)emit_h_out;
  (void)emit_m_out;
  return std::nullopt;
#endif
}

std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_joint_qkv_norm_rope_metal(
    const mlx::core::array& img_q,
    const mlx::core::array& img_k,
    const mlx::core::array& img_v,
    const mlx::core::array& txt_q,
    const mlx::core::array& txt_k,
    const mlx::core::array& txt_v,
    const mlx::core::array& norm_q_w,
    const mlx::core::array& norm_k_w,
    const mlx::core::array& norm_added_q_w,
    const mlx::core::array& norm_added_k_w,
    const mlx::core::array& img_cos,
    const mlx::core::array& img_sin,
    const mlx::core::array& txt_cos,
    const mlx::core::array& txt_sin,
    int32_t num_heads,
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
  if (num_heads < 1 || !std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  const Dtype dt = img_q.dtype();
  if (!is_supported_dtype(dt) || (img_q.ndim() != 3 && img_q.ndim() != 4) ||
      (txt_q.ndim() != 3 && txt_q.ndim() != 4)) {
    return std::nullopt;
  }

  const int64_t B = img_q.shape(0);
  const int64_t S_img = img_q.shape(1);
  const int64_t S_txt = txt_q.shape(1);
  const int64_t H = static_cast<int64_t>(num_heads);
  int64_t D = 0;
  if (img_q.ndim() == 3) {
    if (img_q.shape(2) < 2 || (img_q.shape(2) % H) != 0) {
      return std::nullopt;
    }
    D = img_q.shape(2) / H;
  } else {
    if (img_q.shape(2) != H) {
      return std::nullopt;
    }
    D = img_q.shape(3);
  }

  if (B < 1 || S_img < 1 || S_txt < 1 || D < 2 || (D & 1) != 0 ||
      B > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      D > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      S_img + S_txt >
          static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }

  if (!validate_stream_qkv(img_q, dt, B, S_img, H, D) ||
      !validate_stream_qkv(img_k, dt, B, S_img, H, D) ||
      !validate_stream_qkv(img_v, dt, B, S_img, H, D) ||
      !validate_stream_qkv(txt_q, dt, B, S_txt, H, D) ||
      !validate_stream_qkv(txt_k, dt, B, S_txt, H, D) ||
      !validate_stream_qkv(txt_v, dt, B, S_txt, H, D)) {
    return std::nullopt;
  }

  auto valid_norm_w = [dt, D](const array& w) {
    return w.dtype() == dt && w.ndim() == 1 && w.shape(0) == D;
  };
  if (!valid_norm_w(norm_q_w) || !valid_norm_w(norm_k_w) ||
      !valid_norm_w(norm_added_q_w) || !valid_norm_w(norm_added_k_w)) {
    return std::nullopt;
  }

  const int64_t half_d = D / 2;
  if (!validate_rope_table(img_cos, S_img, half_d) ||
      !validate_rope_table(img_sin, S_img, half_d) ||
      !validate_rope_table(txt_cos, S_txt, half_d) ||
      !validate_rope_table(txt_sin, S_txt, half_d)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::JointQkvNormRopeBf16, dt)),
          128u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const Shape out_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(H),
      static_cast<ShapeElem>(S_txt + S_img),
      static_cast<ShapeElem>(D),
  };
  auto prim = std::make_shared<QwenImageJointQkvNormRopeMetal>(
      s, static_cast<uint32_t>(H), static_cast<uint32_t>(D), eps);
  auto outs = array::make_arrays(
      {out_shape, out_shape, out_shape},
      {dt, dt, dt},
      std::move(prim),
      {img_q,
       img_k,
       img_v,
       txt_q,
       txt_k,
       txt_v,
       norm_q_w,
       norm_k_w,
       norm_added_q_w,
       norm_added_k_w,
       img_cos,
       img_sin,
       txt_cos,
       txt_sin});
  return std::make_tuple(
      std::move(outs[0]), std::move(outs[1]), std::move(outs[2]));
#else
  (void)img_q;
  (void)img_k;
  (void)img_v;
  (void)txt_q;
  (void)txt_k;
  (void)txt_v;
  (void)norm_q_w;
  (void)norm_k_w;
  (void)norm_added_q_w;
  (void)norm_added_k_w;
  (void)img_cos;
  (void)img_sin;
  (void)txt_cos;
  (void)txt_sin;
  (void)num_heads;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_bias_gelu_approx_metal(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt) {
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
  const int64_t N = x.shape(-1);
  if (N < 1 ||
      N > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      (x.size() % static_cast<size_t>(N)) != 0u) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias) {
    if (bias_opt->dtype() != dt || bias_opt->ndim() != 1 ||
        bias_opt->shape(0) != N) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::BiasGeluApproxBf16, dt)),
          32u,
          /*require_simd32=*/false)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_bias ? 2u : 1u);
  in_arrs.push_back(x);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }
  return array(
      x.shape(),
      dt,
      std::make_shared<QwenImageBiasGeluApproxMetal>(s, has_bias),
      std::move(in_arrs));
#else
  (void)x;
  (void)bias_opt;
  return std::nullopt;
#endif
}

std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_vision_qkv_rope_split_metal(
    const mlx::core::array& qkv,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    int32_t num_heads,
    int32_t head_dim,
    int32_t batch_segments) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (num_heads < 1 || head_dim < 2 || (head_dim & 1) != 0 ||
      batch_segments < 1) {
    return std::nullopt;
  }
  const Dtype dt = qkv.dtype();
  if (!is_supported_dtype(dt) || cos_arr.dtype() != float32 ||
      sin_arr.dtype() != float32 || qkv.ndim() != 2 || cos_arr.ndim() != 2 ||
      sin_arr.ndim() != 2) {
    return std::nullopt;
  }
  const int64_t S = qkv.shape(0);
  const int64_t half = static_cast<int64_t>(head_dim) / 2;
  const int64_t expected_cols =
      3LL * static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
  if (S < 1 ||
      S > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      (S % static_cast<int64_t>(batch_segments)) != 0 ||
      qkv.shape(1) != expected_cols || cos_arr.shape(0) != S ||
      cos_arr.shape(1) != half || sin_arr.shape(0) != S ||
      sin_arr.shape(1) != half ||
      static_cast<int64_t>(num_heads) * half >
          static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::VisionQkvRopeSplitBf16, dt)),
          32u,
          /*require_simd32=*/false)) {
    return std::nullopt;
  }

  const int64_t L = S / static_cast<int64_t>(batch_segments);
  const Shape out_shape{
      static_cast<ShapeElem>(batch_segments),
      static_cast<ShapeElem>(num_heads),
      static_cast<ShapeElem>(L),
      static_cast<ShapeElem>(head_dim),
  };
  auto outs = array::make_arrays(
      {out_shape, out_shape, out_shape},
      {dt, dt, dt},
      std::make_shared<QwenImageVisionQkvRopeSplitMetal>(
          s, num_heads, head_dim, batch_segments),
      {qkv, cos_arr, sin_arr});
  return std::make_tuple(
      std::move(outs[0]), std::move(outs[1]), std::move(outs[2]));
#else
  (void)qkv;
  (void)cos_arr;
  (void)sin_arr;
  (void)num_heads;
  (void)head_dim;
  (void)batch_segments;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_lora_addmm_nax_metal(
    const mlx::core::array& h,
    const mlx::core::array& up_scaled,
    const mlx::core::array& base,
    int32_t epilogue) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available() ||
      !metal::is_nax_available()) {
    return std::nullopt;
  }
  if (epilogue != 0 && epilogue != 1) {
    return std::nullopt;
  }
  if (h.dtype() != bfloat16 || up_scaled.dtype() != bfloat16 ||
      base.dtype() != bfloat16) {
    return std::nullopt;
  }
  if (h.ndim() < 2 || up_scaled.ndim() != 2 || base.ndim() != h.ndim() ||
      h.size() == 0 || base.size() == 0) {
    return std::nullopt;
  }
  for (size_t i = 0; i < h.ndim() - 1; ++i) {
    if (h.shape(static_cast<int>(i)) != base.shape(static_cast<int>(i))) {
      return std::nullopt;
    }
  }

  const int64_t R = h.shape(-1);
  const int64_t N = base.shape(-1);
  if (up_scaled.shape(0) != N || up_scaled.shape(1) != R) {
    return std::nullopt;
  }
  if (R < 16 || (R % 16) != 0 || N < 64 || (N % 64) != 0 ||
      R > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      N > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  const uint64_t M = h.size() / static_cast<uint64_t>(R);
  if (M < 1u ||
      M > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!metal_helpers::supports_apple10_cached(d)) {
    return std::nullopt;
  }
  const bool use_m32 = (M <= 32u);
  const QwenImageKernel kern = use_m32
      ? ((epilogue == 1) ? QwenImageKernel::LoraAddmmM32GeluNaxBf16
                         : QwenImageKernel::LoraAddmmM32NaxBf16)
      : ((epilogue == 1) ? QwenImageKernel::LoraAddmmGeluNaxBf16
                         : QwenImageKernel::LoraAddmmNaxBf16);
  const uint32_t tg_threads = use_m32 ? 64u : 128u;
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          tg_threads,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  return array(
      base.shape(),
      bfloat16,
      std::make_shared<QwenImageLoraAddmmNaxMetal>(s, epilogue),
      {h, up_scaled, base});
#else
  (void)h;
  (void)up_scaled;
  (void)base;
  (void)epilogue;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_int8_lora_down_nax_metal(
    const mlx::core::array& x_q,
    const mlx::core::array& x_sa,
    const mlx::core::array& down_t,
    int32_t orig_m,
    const mlx::core::Shape& out_shape) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available() ||
      !metal::is_nax_available()) {
    return std::nullopt;
  }
  if (x_q.dtype() != int8 || x_sa.dtype() != float32 ||
      down_t.dtype() != bfloat16) {
    return std::nullopt;
  }
  if (x_q.ndim() != 2 || x_sa.ndim() != 2 || down_t.ndim() != 2) {
    return std::nullopt;
  }

  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  const int64_t M_pad = x_q.shape(0);
  const int64_t K = x_q.shape(1);
  const int64_t R = down_t.shape(1);
  if (M_pad < 32 || (M_pad % 32) != 0 || M_pad > kMaxI32 ||
      K < 64 || (K % 64) != 0 || K > kMaxI32 ||
      R < 16 || (R % 16) != 0 || R > kMaxI32) {
    return std::nullopt;
  }
  if (x_sa.shape(0) != K / 64 || x_sa.shape(1) != M_pad ||
      down_t.shape(0) != K) {
    return std::nullopt;
  }
  if (orig_m <= 0 || static_cast<int64_t>(orig_m) > M_pad) {
    return std::nullopt;
  }
  if (out_shape.size() < 2 || out_shape.size() > 8 ||
      static_cast<int64_t>(out_shape.back()) != R) {
    return std::nullopt;
  }
  int64_t prod_m = 1;
  for (size_t i = 0; i + 1 < out_shape.size(); ++i) {
    const int64_t dim = static_cast<int64_t>(out_shape[i]);
    if (dim <= 0 || prod_m > static_cast<int64_t>(orig_m) / dim) {
      return std::nullopt;
    }
    prod_m *= dim;
  }
  if (prod_m != static_cast<int64_t>(orig_m)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!metal_helpers::supports_apple10_cached(d)) {
    return std::nullopt;
  }
  const uint32_t tg_threads = (R <= 32) ? 32u : 64u;
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, QwenImageKernel::Int8LoraDownNaxBf16),
          tg_threads,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  return array(
      out_shape,
      bfloat16,
      std::make_shared<QwenImageInt8LoraDownNaxMetal>(
          s, static_cast<uint32_t>(orig_m), out_shape),
      {x_q, x_sa, down_t});
#else
  (void)x_q;
  (void)x_sa;
  (void)down_t;
  (void)orig_m;
  (void)out_shape;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_sdpa_nax_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    float scale,
    bool out_bshd) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available() ||
      !metal::is_nax_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(scale)) {
    return std::nullopt;
  }
  if (q.dtype() != bfloat16 || k.dtype() != bfloat16 || v.dtype() != bfloat16) {
    return std::nullopt;
  }
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    return std::nullopt;
  }

  const int64_t B = q.shape(0);
  const int64_t H = q.shape(1);
  const int64_t Q_len = q.shape(2);
  const int64_t D = q.shape(3);
  const int64_t H_kv = k.shape(1);
  const int64_t KV_len = k.shape(2);

  QwenImageKernel kern = QwenImageKernel::SdpaD384NaxBf16;
  uint32_t tg_threads = 192u;
  if (D == 384) {
    kern = QwenImageKernel::SdpaD384NaxBf16;
    tg_threads = 192u;
  } else if (D == 768) {
    kern = QwenImageKernel::SdpaD768NaxBf16;
    tg_threads = 192u;
  } else if (D == 1152) {
    kern = QwenImageKernel::SdpaD1152NaxBf16;
    tg_threads = 288u;
  } else {
    return std::nullopt;
  }
  if (B < 1 || H < 1 || H_kv < 1 || (H % H_kv) != 0 || Q_len < 1 || KV_len < 1) {
    return std::nullopt;
  }
  if (k.shape(0) != B || v.shape(0) != B || v.shape(1) != H_kv ||
      v.shape(2) != KV_len || k.shape(3) != D || v.shape(3) != D) {
    return std::nullopt;
  }
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B > kMaxI32 || H > kMaxI32 || H_kv > kMaxI32 || Q_len > kMaxI32 ||
      KV_len > kMaxI32 || (out_bshd && H * D > kMaxI32)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!metal_helpers::supports_apple10_cached(d)) {
    return std::nullopt;
  }
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          tg_threads,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const Shape out_shape = out_bshd
      ? Shape{
            static_cast<ShapeElem>(B),
            static_cast<ShapeElem>(Q_len),
            static_cast<ShapeElem>(H * D),
        }
      : Shape{
            static_cast<ShapeElem>(B),
            static_cast<ShapeElem>(H),
            static_cast<ShapeElem>(Q_len),
            static_cast<ShapeElem>(D),
        };
  return array(
      out_shape,
      bfloat16,
      std::make_shared<QwenImageSdpaNaxMetal>(s, scale, out_bshd),
      {q, k, v});
#else
  (void)q;
  (void)k;
  (void)v;
  (void)scale;
  (void)out_bshd;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_conv2d_3x3_nax_metal(
    const mlx::core::array& x,
    const mlx::core::array& w,
    const mlx::core::array* bias_opt,
    const mlx::core::array* residual_opt) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available() ||
      !metal::is_nax_available()) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || w.dtype() != bfloat16 ||
      x.ndim() != 4 || w.ndim() != 4) {
    return std::nullopt;
  }

  const int64_t B = x.shape(0);
  const int64_t H = x.shape(1);
  const int64_t W = x.shape(2);
  const int64_t C_in = x.shape(3);
  const int64_t C_out = w.shape(0);

  if (w.shape(1) != 3 || w.shape(2) != 3 || w.shape(3) != C_in) {
    return std::nullopt;
  }
  if (B < 1 || H < 1 || W < 1 || C_in < 16 || (C_in % 16) != 0 ||
      C_out < 16 || (C_out % 16) != 0) {
    return std::nullopt;
  }
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B > kMaxI32 || H > kMaxI32 - 5 || W > kMaxI32 - 33 ||
      C_in > kMaxI32 / 9 || C_out > kMaxI32) {
    return std::nullopt;
  }
  const uint64_t n_bh = static_cast<uint64_t>((H + 3) / 4);
  if (static_cast<uint64_t>(B) >
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / n_bh) {
    return std::nullopt;
  }

  const bool has_bias = bias_opt != nullptr;
  if (has_bias) {
    if (bias_opt->dtype() != bfloat16 || bias_opt->ndim() != 1 ||
        bias_opt->shape(0) != C_out) {
      return std::nullopt;
    }
  }
  const bool has_residual = residual_opt != nullptr;
  if (has_residual) {
    if (residual_opt->dtype() != bfloat16 || residual_opt->ndim() != 4 ||
        residual_opt->shape(0) != B || residual_opt->shape(1) != H ||
        residual_opt->shape(2) != W || residual_opt->shape(3) != C_out) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!metal_helpers::supports_apple10_cached(d)) {
    return std::nullopt;
  }
  const QwenImageKernel kern = (C_out == 144)
      ? QwenImageKernel::Conv2d3x3NaxC144Bf16
      : QwenImageKernel::Conv2d3x3NaxBf16;
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          192u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(4u);
  in_arrs.push_back(x);
  in_arrs.push_back(w);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }
  if (has_residual) {
    in_arrs.push_back(*residual_opt);
  }

  const Shape out_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(H),
      static_cast<ShapeElem>(W),
      static_cast<ShapeElem>(C_out),
  };
  return array(
      out_shape,
      bfloat16,
      std::make_shared<QwenImageConv2d3x3NaxMetal>(s, has_bias, has_residual),
      std::move(in_arrs));
#else
  (void)x;
  (void)w;
  (void)bias_opt;
  (void)residual_opt;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_upsample2x_conv2d_3x3_nax_metal(
    const mlx::core::array& x_nhwc,
    const mlx::core::array& w_phases,
    const mlx::core::array* bias_opt) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available() ||
      !metal::is_nax_available()) {
    return std::nullopt;
  }
  if (x_nhwc.dtype() != bfloat16 || w_phases.dtype() != bfloat16 ||
      x_nhwc.ndim() != 4 || w_phases.ndim() != 5) {
    return std::nullopt;
  }

  const int64_t B = x_nhwc.shape(0);
  const int64_t H = x_nhwc.shape(1);
  const int64_t W = x_nhwc.shape(2);
  const int64_t C_in = x_nhwc.shape(3);
  const int64_t C_out = w_phases.shape(1);

  if (w_phases.shape(0) != 4 || w_phases.shape(2) != 2 ||
      w_phases.shape(3) != 2 || w_phases.shape(4) != C_in) {
    return std::nullopt;
  }
  if (B < 1 || H < 1 || W < 1 || C_in < 32 || (C_in % 32) != 0 ||
      C_out < 32 || (C_out % 32) != 0) {
    return std::nullopt;
  }
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B > kMaxI32 || H > (kMaxI32 - 2) / 2 || W > (kMaxI32 - 17) / 2 ||
      C_in > kMaxI32 / 4 || C_out > kMaxI32) {
    return std::nullopt;
  }
  if (static_cast<uint64_t>(B) >
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) /
          static_cast<uint64_t>(H)) {
    return std::nullopt;
  }

  const bool has_bias = bias_opt != nullptr;
  if (has_bias) {
    if (bias_opt->dtype() != bfloat16 || bias_opt->ndim() != 1 ||
        bias_opt->shape(0) != C_out) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!metal_helpers::supports_apple10_cached(d)) {
    return std::nullopt;
  }
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, QwenImageKernel::Upsample2xConv2d3x3NaxBf16),
          192u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(3u);
  in_arrs.push_back(x_nhwc);
  in_arrs.push_back(w_phases);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }

  const Shape out_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(H * 2),
      static_cast<ShapeElem>(W * 2),
      static_cast<ShapeElem>(C_out),
  };
  return array(
      out_shape,
      bfloat16,
      std::make_shared<QwenImageUpsample2xConv2d3x3NaxMetal>(s, has_bias),
      std::move(in_arrs));
#else
  (void)x_nhwc;
  (void)w_phases;
  (void)bias_opt;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_conv2d_3x3_small_out_nax_metal(
    const mlx::core::array& x_nhwc,
    const mlx::core::array& w_ohwi,
    const mlx::core::array* bias_opt,
    bool clamp_unit) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available() ||
      !metal::is_nax_available()) {
    return std::nullopt;
  }
  if (x_nhwc.dtype() != bfloat16 || w_ohwi.dtype() != bfloat16 ||
      x_nhwc.ndim() != 4 || w_ohwi.ndim() != 4) {
    return std::nullopt;
  }

  const int64_t B = x_nhwc.shape(0);
  const int64_t H = x_nhwc.shape(1);
  const int64_t W = x_nhwc.shape(2);
  const int64_t C_in = x_nhwc.shape(3);
  const int64_t C_out = w_ohwi.shape(0);

  if (w_ohwi.shape(1) != 3 || w_ohwi.shape(2) != 3 ||
      w_ohwi.shape(3) != C_in) {
    return std::nullopt;
  }
  if (B < 1 || H < 1 || W < 1 || C_in < 16 || (C_in % 16) != 0 ||
      C_out < 1 || C_out > 32) {
    return std::nullopt;
  }
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B > kMaxI32 || H > kMaxI32 - 7 || W > kMaxI32 - 33 ||
      C_in > kMaxI32 / 9) {
    return std::nullopt;
  }

  const bool has_bias = bias_opt != nullptr;
  if (has_bias) {
    if (bias_opt->dtype() != bfloat16 || bias_opt->ndim() != 1 ||
        bias_opt->shape(0) != C_out) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!metal_helpers::supports_apple10_cached(d)) {
    return std::nullopt;
  }
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, QwenImageKernel::Conv2d3x3SmallOutNaxBf16),
          192u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(3u);
  in_arrs.push_back(x_nhwc);
  in_arrs.push_back(w_ohwi);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }

  const Shape out_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(H),
      static_cast<ShapeElem>(W),
      static_cast<ShapeElem>(C_out),
  };
  return array(
      out_shape,
      bfloat16,
      std::make_shared<QwenImageConv2d3x3SmallOutNaxMetal>(
          s, has_bias, clamp_unit),
      std::move(in_arrs));
#else
  (void)x_nhwc;
  (void)w_ohwi;
  (void)bias_opt;
  (void)clamp_unit;
  return std::nullopt;
#endif
}

std::optional<std::pair<std::optional<mlx::core::array>, mlx::core::array>>
qwen_image_vae_rmsnorm_silu_metal(
    const mlx::core::array& x,
    const mlx::core::array& gamma,
    const mlx::core::array* bias_opt,
    const mlx::core::array* residual_opt,
    float eps,
    bool apply_silu,
    bool emit_h_out) {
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
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt) || x.ndim() < 1 || x.size() == 0) {
    return std::nullopt;
  }
  const int64_t C = x.shape(-1);
  if (C < 1 ||
      C > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      (x.size() % static_cast<size_t>(C)) != 0u) {
    return std::nullopt;
  }
  if (gamma.dtype() != dt || gamma.ndim() < 1 || gamma.shape(-1) != C ||
      gamma.size() != static_cast<size_t>(C)) {
    return std::nullopt;
  }

  const bool has_bias = bias_opt != nullptr;
  if (has_bias) {
    if (bias_opt->dtype() != dt || bias_opt->ndim() < 1 ||
        bias_opt->shape(-1) != C ||
        bias_opt->size() != static_cast<size_t>(C)) {
      return std::nullopt;
    }
  }
  const bool has_residual = residual_opt != nullptr;
  if (has_residual) {
    if (residual_opt->dtype() != dt || residual_opt->shape() != x.shape()) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::VaeRmsNormSiluBf16, dt)),
          128u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(4u);
  in_arrs.push_back(x);
  in_arrs.push_back(gamma);
  if (has_bias) {
    in_arrs.push_back(*bias_opt);
  }
  if (has_residual) {
    in_arrs.push_back(*residual_opt);
  }

  auto prim = std::make_shared<QwenImageVaeRmsNormSiluMetal>(
      s, eps, has_bias, has_residual, emit_h_out, apply_silu);
  if (emit_h_out) {
    auto outs = array::make_arrays(
        {x.shape(), x.shape()}, {dt, dt}, std::move(prim), std::move(in_arrs));
    return std::make_pair(
        std::optional<array>(std::move(outs[0])), std::move(outs[1]));
  }
  auto outs = array::make_arrays(
      {x.shape()}, {dt}, std::move(prim), std::move(in_arrs));
  return std::make_pair(std::optional<array>(std::nullopt), std::move(outs[0]));
#else
  (void)x;
  (void)gamma;
  (void)bias_opt;
  (void)residual_opt;
  (void)eps;
  (void)apply_silu;
  (void)emit_h_out;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_to_rgb_u8_metal(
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
  if (!is_supported_dtype(dt) || x.size() == 0) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::ToRgbU8Bf16, dt)),
          256u,
          /*require_simd32=*/false)) {
    return std::nullopt;
  }

  return array(
      x.shape(),
      uint8,
      std::make_shared<QwenImageToRgbU8Metal>(s),
      {x});
#else
  (void)x;
  return std::nullopt;
#endif
}

std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_lm_qkv_mrope_split_metal(
    const mlx::core::array& qkv,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (h_q < 1 || h_kv < 1 || head_dim < 2 || (head_dim & 1) != 0) {
    return std::nullopt;
  }
  const Dtype dt = qkv.dtype();
  if (!is_supported_dtype(dt) || qkv.ndim() != 3 ||
      cos_arr.dtype() != float32 || sin_arr.dtype() != float32 ||
      cos_arr.shape() != sin_arr.shape()) {
    return std::nullopt;
  }

  const int64_t B = qkv.shape(0);
  const int64_t L = qkv.shape(1);
  const int64_t Hq = static_cast<int64_t>(h_q);
  const int64_t Hkv = static_cast<int64_t>(h_kv);
  const int64_t D = static_cast<int64_t>(head_dim);
  const int64_t expected_cols = (Hq + 2LL * Hkv) * D;
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B < 1 || L < 1 || B > kMaxI32 || L > kMaxI32 ||
      qkv.shape(2) != expected_cols ||
      (Hq + Hkv) * (D / 2) > kMaxI32) {
    return std::nullopt;
  }

  bool cos_batched = false;
  uint32_t cos_row_stride = 0u;
  if (!validate_lm_rope_table(
          cos_arr, B, L, D, cos_batched, cos_row_stride)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::LmQkvMropeSplitBf16, dt)),
          256u,
          /*require_simd32=*/false)) {
    return std::nullopt;
  }

  const Shape q_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(Hq),
      static_cast<ShapeElem>(L),
      static_cast<ShapeElem>(D),
  };
  const Shape kv_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(Hkv),
      static_cast<ShapeElem>(L),
      static_cast<ShapeElem>(D),
  };
  auto outs = array::make_arrays(
      {q_shape, kv_shape, kv_shape},
      {dt, dt, dt},
      std::make_shared<QwenImageLmQkvMropeSplitMetal>(
          s, h_q, h_kv, head_dim, cos_batched, cos_row_stride),
      {qkv, cos_arr, sin_arr});
  return std::make_tuple(
      std::move(outs[0]), std::move(outs[1]), std::move(outs[2]));
#else
  (void)qkv;
  (void)cos_arr;
  (void)sin_arr;
  (void)h_q;
  (void)h_kv;
  (void)head_dim;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_21_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool precomputed) {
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
  const Dtype dt = x.dtype();
  if (!is_supported_dtype(dt)) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C)) {
    return std::nullopt;
  }

  const bool has_prefix = scale_0_opt != nullptr;
  uint32_t clamped_prefix_len = 0u;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    clamped_prefix_len = static_cast<uint32_t>(
        std::min<int64_t>(prefix_len, static_cast<int64_t>(S)));
  }

  const Dtype mod_dt = precomputed ? float32 : dt;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(scale_t, x, mod_dt, B, C, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, C, s0_batched)) {
    return std::nullopt;
  }

  const uint32_t batch_flags =
      (st_batched ? 1u : 0u) | (s0_batched ? 2u : 0u);

  auto& d = metal::device(s.device);
  const bool use_fast_4096 = (dt == bfloat16 && C == 4096u);
  const QwenImageKernel kern = use_fast_4096
      ? QwenImageKernel::V21LnMod4096Bf16
      : kernel_with_dtype(QwenImageKernel::V21LnModBf16, dt);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          256u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_prefix ? 3u : 2u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  if (has_prefix) {
    in_arrs.push_back(*scale_0_opt);
  }

  return array(
      x.shape(),
      dt,
      std::make_shared<QwenImage21LnModMetal>(
          s, clamped_prefix_len, eps, has_prefix, batch_flags, precomputed),
      std::move(in_arrs));
#else
  (void)x;
  (void)scale_t;
  (void)scale_0_opt;
  (void)prefix_len;
  (void)eps;
  (void)precomputed;
  return std::nullopt;
#endif
}

std::optional<std::tuple<
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_21_ln_mod_4096_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_m_out,
    bool precomputed) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f || x.dtype() != bfloat16) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C) || C != 4096u) {
    return std::nullopt;
  }
  constexpr uint64_t kMaxM =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 31ull;
  const uint64_t M64 = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
  if (M64 < 1ull || M64 > kMaxM) {
    return std::nullopt;
  }

  const bool has_prefix = scale_0_opt != nullptr;
  uint32_t clamped_prefix_len = 0u;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    clamped_prefix_len = static_cast<uint32_t>(
        std::min<int64_t>(prefix_len, static_cast<int64_t>(S)));
  }

  const Dtype mod_dt = precomputed ? float32 : bfloat16;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(scale_t, x, mod_dt, B, 4096u, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, 4096u, s0_batched)) {
    return std::nullopt;
  }
  const uint32_t batch_flags =
      (st_batched ? 1u : 0u) | (s0_batched ? 2u : 0u);

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, QwenImageKernel::V21LnMod4096I8Bf16),
          256u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_prefix ? 3u : 2u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  if (has_prefix) {
    in_arrs.push_back(*scale_0_opt);
  }

  const uint32_t m_pad =
      static_cast<uint32_t>(((M64 + 31ull) / 32ull) * 32ull);
  const Shape xq_shape{
      static_cast<ShapeElem>(m_pad),
      static_cast<ShapeElem>(4096),
  };
  const Shape sa_shape{
      static_cast<ShapeElem>(64),
      static_cast<ShapeElem>(m_pad),
  };

  auto prim = std::make_shared<QwenImage21LnMod4096I8Metal>(
      s, clamped_prefix_len, eps, has_prefix, emit_m_out, batch_flags, precomputed);
  if (emit_m_out) {
    auto outs = array::make_arrays(
        {x.shape(), xq_shape, sa_shape},
        {bfloat16, int8, float32},
        std::move(prim),
        std::move(in_arrs));
    return std::make_tuple(
        std::optional<array>(std::move(outs[0])),
        std::move(outs[1]),
        std::move(outs[2]));
  }
  auto outs = array::make_arrays(
      {xq_shape, sa_shape},
      {int8, float32},
      std::move(prim),
      std::move(in_arrs));
  return std::make_tuple(
      std::optional<array>(std::nullopt),
      std::move(outs[0]),
      std::move(outs[1]));
#else
  (void)x;
  (void)scale_t;
  (void)scale_0_opt;
  (void)prefix_len;
  (void)eps;
  (void)emit_m_out;
  (void)precomputed;
  return std::nullopt;
#endif
}

std::optional<
    std::pair<std::optional<mlx::core::array>, std::optional<mlx::core::array>>>
qwen_image_21_tanh_gated_add_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array* scale_t_opt,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h_out,
    bool precomputed) {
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
  if (!is_supported_dtype(dt) || delta.dtype() != dt ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C)) {
    return std::nullopt;
  }

  const bool emit_norm = scale_t_opt != nullptr;
  if (!emit_h_out && !emit_norm) {
    return std::nullopt;
  }
  if (emit_norm && (!std::isfinite(eps) || eps < 0.0f)) {
    return std::nullopt;
  }

  const bool has_gate_0 = gate_0_opt != nullptr;
  const bool has_scale_0 = scale_0_opt != nullptr;
  bool has_prefix = false;
  if (emit_norm) {
    if (has_gate_0 != has_scale_0) {
      return std::nullopt;
    }
    has_prefix = has_gate_0;
  } else {
    if (has_scale_0) {
      return std::nullopt;
    }
    has_prefix = has_gate_0;
  }

  uint32_t clamped_prefix_len = 0u;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    clamped_prefix_len = static_cast<uint32_t>(
        std::min<int64_t>(prefix_len, static_cast<int64_t>(S)));
  }

  const Dtype mod_dt = precomputed ? float32 : dt;
  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(gate_t, x, mod_dt, B, C, gt_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*gate_0_opt, x, mod_dt, B, C, g0_batched)) {
    return std::nullopt;
  }
  if (emit_norm) {
    if (!validate_mod_tensor(*scale_t_opt, x, mod_dt, B, C, st_batched)) {
      return std::nullopt;
    }
    if (has_prefix &&
        !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, C, s0_batched)) {
      return std::nullopt;
    }
  }

  const uint32_t batch_flags = (gt_batched ? 1u : 0u) |
      (g0_batched ? 2u : 0u) | (st_batched ? 4u : 0u) |
      (s0_batched ? 8u : 0u);

  auto& d = metal::device(s.device);
  const bool use_fast_4096 = (dt == bfloat16 && C == 4096u);
  const QwenImageKernel kern = use_fast_4096
      ? QwenImageKernel::V21TanhGatedAddLnMod4096Bf16
      : kernel_with_dtype(QwenImageKernel::V21TanhGatedAddLnModBf16, dt);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          256u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(6u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_prefix) {
    in_arrs.push_back(*gate_0_opt);
  }
  if (emit_norm) {
    in_arrs.push_back(*scale_t_opt);
    if (has_prefix) {
      in_arrs.push_back(*scale_0_opt);
    }
  }

  auto prim = std::make_shared<QwenImage21TanhGatedAddLnModMetal>(
      s,
      clamped_prefix_len,
      emit_norm ? eps : 0.0f,
      has_prefix,
      emit_h_out,
      emit_norm,
      batch_flags,
      precomputed);
  if (emit_h_out && emit_norm) {
    auto outs = array::make_arrays(
        {x.shape(), x.shape()}, {dt, dt}, std::move(prim), std::move(in_arrs));
    return std::make_pair(
        std::optional<array>(std::move(outs[0])),
        std::optional<array>(std::move(outs[1])));
  }
  auto outs = array::make_arrays(
      {x.shape()}, {dt}, std::move(prim), std::move(in_arrs));
  if (emit_h_out) {
    return std::make_pair(
        std::optional<array>(std::move(outs[0])),
        std::optional<array>(std::nullopt));
  }
  return std::make_pair(
      std::optional<array>(std::nullopt),
      std::optional<array>(std::move(outs[0])));
#else
  (void)x;
  (void)delta;
  (void)gate_t;
  (void)gate_0_opt;
  (void)scale_t_opt;
  (void)scale_0_opt;
  (void)prefix_len;
  (void)eps;
  (void)emit_h_out;
  (void)precomputed;
  return std::nullopt;
#endif
}

std::optional<std::tuple<
    std::optional<mlx::core::array>,
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_21_tanh_gated_add_ln_mod_4096_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array& scale_t,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h_out,
    bool emit_m_out,
    bool precomputed) {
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
  if (x.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }

  uint32_t B = 0u, S = 0u, C = 0u;
  if (!decompose_bsc(x, B, S, C) || C != 4096u) {
    return std::nullopt;
  }
  constexpr uint64_t kMaxM =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 31ull;
  const uint64_t M64 = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
  if (M64 < 1ull || M64 > kMaxM) {
    return std::nullopt;
  }

  const bool has_gate_0 = gate_0_opt != nullptr;
  const bool has_scale_0 = scale_0_opt != nullptr;
  if (has_gate_0 != has_scale_0) {
    return std::nullopt;
  }
  const bool has_prefix = has_gate_0;
  uint32_t clamped_prefix_len = 0u;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    clamped_prefix_len = static_cast<uint32_t>(
        std::min<int64_t>(prefix_len, static_cast<int64_t>(S)));
  }

  const Dtype mod_dt = precomputed ? float32 : bfloat16;
  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(gate_t, x, mod_dt, B, 4096u, gt_batched) ||
      !validate_mod_tensor(scale_t, x, mod_dt, B, 4096u, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix) {
    if (!validate_mod_tensor(*gate_0_opt, x, mod_dt, B, 4096u, g0_batched) ||
        !validate_mod_tensor(
            *scale_0_opt, x, mod_dt, B, 4096u, s0_batched)) {
      return std::nullopt;
    }
  }
  const uint32_t batch_flags = (gt_batched ? 1u : 0u) |
      (g0_batched ? 2u : 0u) | (st_batched ? 4u : 0u) |
      (s0_batched ? 8u : 0u);

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, QwenImageKernel::V21TanhGatedAddLnMod4096I8Bf16),
          256u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(6u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_prefix) {
    in_arrs.push_back(*gate_0_opt);
  }
  in_arrs.push_back(scale_t);
  if (has_prefix) {
    in_arrs.push_back(*scale_0_opt);
  }

  const uint32_t m_pad =
      static_cast<uint32_t>(((M64 + 31ull) / 32ull) * 32ull);
  const Shape xq_shape{
      static_cast<ShapeElem>(m_pad),
      static_cast<ShapeElem>(4096),
  };
  const Shape sa_shape{
      static_cast<ShapeElem>(64),
      static_cast<ShapeElem>(m_pad),
  };

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  shapes.reserve(4u);
  dtypes.reserve(4u);
  if (emit_h_out) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  if (emit_m_out) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  shapes.push_back(xq_shape);
  dtypes.push_back(int8);
  shapes.push_back(sa_shape);
  dtypes.push_back(float32);

  auto prim = std::make_shared<QwenImage21TanhGatedAddLnMod4096I8Metal>(
      s,
      clamped_prefix_len,
      eps,
      has_prefix,
      emit_h_out,
      emit_m_out,
      batch_flags,
      precomputed);
  auto outs = array::make_arrays(
      std::move(shapes), std::move(dtypes), std::move(prim), std::move(in_arrs));

  size_t idx = 0u;
  std::optional<array> h_res =
      emit_h_out ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  std::optional<array> m_res =
      emit_m_out ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  array xq_res = std::move(outs[idx++]);
  array sa_res = std::move(outs[idx++]);
  return std::make_tuple(
      std::move(h_res),
      std::move(m_res),
      std::move(xq_res),
      std::move(sa_res));
#else
  (void)x;
  (void)delta;
  (void)gate_t;
  (void)gate_0_opt;
  (void)scale_t;
  (void)scale_0_opt;
  (void)prefix_len;
  (void)eps;
  (void)emit_h_out;
  (void)emit_m_out;
  (void)precomputed;
  return std::nullopt;
#endif
}

std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_21_qkv_norm_rope_metal(
    const mlx::core::array& qkv,
    const mlx::core::array& norm_q_w,
    const mlx::core::array& norm_k_w,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    const mlx::core::array* prefix_k_opt,
    const mlx::core::array* prefix_v_opt,
    int32_t num_heads,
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
  if (num_heads < 1 || !std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  const Dtype dt = qkv.dtype();
  if (!is_supported_dtype(dt) || qkv.ndim() != 3) {
    return std::nullopt;
  }

  const int64_t B = qkv.shape(0);
  const int64_t S = qkv.shape(1);
  const int64_t H = static_cast<int64_t>(num_heads);
  const int64_t qkv_cols = qkv.shape(2);
  if (B < 1 || S < 1 || qkv_cols < 6 || (qkv_cols % (3LL * H)) != 0) {
    return std::nullopt;
  }
  const int64_t D = qkv_cols / (3LL * H);
  if (D < 2 || (D & 1) != 0) {
    return std::nullopt;
  }

  if ((prefix_k_opt != nullptr) != (prefix_v_opt != nullptr)) {
    return std::nullopt;
  }
  int64_t S_prefix = 0;
  bool has_prefix_kv = false;
  if (prefix_k_opt != nullptr) {
    if (prefix_k_opt->dtype() != dt || prefix_v_opt->dtype() != dt ||
        prefix_k_opt->ndim() != 4 || prefix_v_opt->ndim() != 4 ||
        prefix_k_opt->shape() != prefix_v_opt->shape() ||
        prefix_k_opt->shape(0) != B || prefix_k_opt->shape(1) != H ||
        prefix_k_opt->shape(3) != D) {
      return std::nullopt;
    }
    S_prefix = prefix_k_opt->shape(2);
    if (S_prefix < 0) {
      return std::nullopt;
    }
    has_prefix_kv = (S_prefix > 0);
  }

  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B > kMaxI32 || H > kMaxI32 || D > kMaxI32 || S > kMaxI32 ||
      S_prefix > kMaxI32 - S) {
    return std::nullopt;
  }

  if (norm_q_w.dtype() != dt || norm_q_w.ndim() != 1 ||
      norm_q_w.shape(0) != D || norm_k_w.dtype() != dt ||
      norm_k_w.ndim() != 1 || norm_k_w.shape(0) != D) {
    return std::nullopt;
  }

  const int64_t half_d = D / 2;
  if (!validate_rope_table(cos_arr, S, half_d) ||
      !validate_rope_table(sin_arr, S, half_d)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::V21QkvNormRopeBf16, dt)),
          128u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_prefix_kv ? 7u : 5u);
  in_arrs.push_back(qkv);
  in_arrs.push_back(norm_q_w);
  in_arrs.push_back(norm_k_w);
  in_arrs.push_back(cos_arr);
  in_arrs.push_back(sin_arr);
  if (has_prefix_kv) {
    in_arrs.push_back(*prefix_k_opt);
    in_arrs.push_back(*prefix_v_opt);
  }

  const Shape q_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(H),
      static_cast<ShapeElem>(S),
      static_cast<ShapeElem>(D),
  };
  const Shape kv_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(H),
      static_cast<ShapeElem>(S_prefix + S),
      static_cast<ShapeElem>(D),
  };
  auto prim = std::make_shared<QwenImage21QkvNormRopeMetal>(
      s,
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(D),
      eps,
      has_prefix_kv);
  auto outs = array::make_arrays(
      {q_shape, kv_shape, kv_shape},
      {dt, dt, dt},
      std::move(prim),
      std::move(in_arrs));
  return std::make_tuple(
      std::move(outs[0]), std::move(outs[1]), std::move(outs[2]));
#else
  (void)qkv;
  (void)norm_q_w;
  (void)norm_k_w;
  (void)cos_arr;
  (void)sin_arr;
  (void)prefix_k_opt;
  (void)prefix_v_opt;
  (void)num_heads;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
qwen_image_21_bhsd_to_i8_metal(const mlx::core::array& x) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || x.ndim() != 4 || x.shape(0) < 1 ||
      x.shape(3) != 128) {
    return std::nullopt;
  }

  const int64_t B = x.shape(0);
  const int64_t H = x.shape(1);
  const int64_t S = x.shape(2);
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (H < 1 || S < 1 || B > kMaxI32 || H > kMaxI32 / 128 || S > kMaxI32 ||
      B > (kMaxI32 - 31) / S) {
    return std::nullopt;
  }
  const int64_t M = B * S;

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, QwenImageKernel::V21BhsdToI8Bf16),
          256u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const int64_t m_pad = ((M + 31) / 32) * 32;
  const Shape xq_shape{
      static_cast<ShapeElem>(m_pad),
      static_cast<ShapeElem>(H * 128),
  };
  const Shape sa_shape{
      static_cast<ShapeElem>(H * 2),
      static_cast<ShapeElem>(m_pad),
  };
  auto outs = array::make_arrays(
      {xq_shape, sa_shape},
      {int8, float32},
      std::make_shared<QwenImage21BhsdToI8Metal>(s, /*has_x1=*/false),
      {x});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)x;
  return std::nullopt;
#endif
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
qwen_image_21_bhsd_pair_to_i8_metal(
    const mlx::core::array& x0,
    const mlx::core::array& x1) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (x0.dtype() != bfloat16 || x1.dtype() != bfloat16 || x0.ndim() != 4 ||
      x1.ndim() != 4 || x0.shape() != x1.shape() || x0.shape(0) != 1 ||
      x0.shape(3) != 128) {
    return std::nullopt;
  }

  const int64_t H = x0.shape(1);
  const int64_t S = x0.shape(2);
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (H < 1 || S < 1 || H > kMaxI32 / 128 || S > (kMaxI32 - 31) / 2) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, QwenImageKernel::V21BhsdToI8Bf16),
          256u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const int64_t m_pad = ((2 * S + 31) / 32) * 32;
  const Shape xq_shape{
      static_cast<ShapeElem>(m_pad),
      static_cast<ShapeElem>(H * 128),
  };
  const Shape sa_shape{
      static_cast<ShapeElem>(H * 2),
      static_cast<ShapeElem>(m_pad),
  };
  auto outs = array::make_arrays(
      {xq_shape, sa_shape},
      {int8, float32},
      std::make_shared<QwenImage21BhsdToI8Metal>(s, /*has_x1=*/true),
      {x0, x1});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
#else
  (void)x0;
  (void)x1;
  return std::nullopt;
#endif
}

std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_21_lm_qk_norm_mrope_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    const mlx::core::array& q_norm_w,
    const mlx::core::array& k_norm_w,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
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
  if (h_q < 1 || h_kv < 1 || head_dim < 2 || (head_dim & 1) != 0 ||
      !std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }

  const Dtype dt = q.dtype();
  if (!is_supported_dtype(dt) || (q.ndim() != 3 && q.ndim() != 4) ||
      cos_arr.dtype() != float32 || sin_arr.dtype() != float32 ||
      cos_arr.shape() != sin_arr.shape()) {
    return std::nullopt;
  }

  const int64_t B = q.shape(0);
  const int64_t L = q.shape(1);
  const int64_t Hq = static_cast<int64_t>(h_q);
  const int64_t Hkv = static_cast<int64_t>(h_kv);
  const int64_t D = static_cast<int64_t>(head_dim);
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (B < 1 || L < 1 || B > kMaxI32 || L > kMaxI32 || Hq + Hkv > kMaxI32) {
    return std::nullopt;
  }

  if (!validate_stream_qkv(q, dt, B, L, Hq, D) ||
      !validate_stream_qkv(k, dt, B, L, Hkv, D) ||
      !validate_stream_qkv(v, dt, B, L, Hkv, D)) {
    return std::nullopt;
  }
  if (q_norm_w.dtype() != dt || q_norm_w.ndim() != 1 ||
      q_norm_w.shape(0) != D || k_norm_w.dtype() != dt ||
      k_norm_w.ndim() != 1 || k_norm_w.shape(0) != D) {
    return std::nullopt;
  }

  bool cos_batched = false;
  uint32_t cos_row_stride = 0u;
  if (!validate_lm_rope_table(
          cos_arr, B, L, D, cos_batched, cos_row_stride)) {
    return std::nullopt;
  }

  auto& d = metal::device(s.device);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(
              d, kernel_with_dtype(QwenImageKernel::V21LmQkNormMropeBf16, dt)),
          128u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  const Shape q_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(Hq),
      static_cast<ShapeElem>(L),
      static_cast<ShapeElem>(D),
  };
  const Shape kv_shape{
      static_cast<ShapeElem>(B),
      static_cast<ShapeElem>(Hkv),
      static_cast<ShapeElem>(L),
      static_cast<ShapeElem>(D),
  };
  auto outs = array::make_arrays(
      {q_shape, kv_shape, kv_shape},
      {dt, dt, dt},
      std::make_shared<QwenImage21LmQkNormMropeMetal>(
          s, h_q, h_kv, head_dim, cos_batched, cos_row_stride, eps),
      {q, k, v, q_norm_w, k_norm_w, cos_arr, sin_arr});
  return std::make_tuple(
      std::move(outs[0]), std::move(outs[1]), std::move(outs[2]));
#else
  (void)q;
  (void)k;
  (void)v;
  (void)q_norm_w;
  (void)k_norm_w;
  (void)cos_arr;
  (void)sin_arr;
  (void)h_q;
  (void)h_kv;
  (void)head_dim;
  (void)eps;
  return std::nullopt;
#endif
}

std::optional<mlx::core::array> qwen_image_21_q8_gemm_simd_metal(
    const mlx::core::array& x,
    const mlx::core::array& w_u32,
    const mlx::core::array& scales,
    const mlx::core::array* gate_opt) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;

  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto s = to_stream({});
  if (s.device.type != Device::gpu || !metal::is_available()) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || w_u32.dtype() != uint32 ||
      scales.dtype() != float16 || x.ndim() < 2 || x.size() == 0 ||
      w_u32.ndim() != 2 || scales.ndim() != 2) {
    return std::nullopt;
  }

  const int64_t K = x.shape(-1);
  const int64_t N = w_u32.shape(0);
  constexpr int64_t kMaxI32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (K < 32 || (K % 32) != 0 || K > kMaxI32 || N < 1 || N > kMaxI32) {
    return std::nullopt;
  }
  if (w_u32.shape(1) != K / 4 || scales.shape(0) != N ||
      scales.shape(1) != K / 32) {
    return std::nullopt;
  }
  const uint64_t M = static_cast<uint64_t>(x.size()) / static_cast<uint64_t>(K);
  if (M < 1u || M > static_cast<uint64_t>(kMaxI32)) {
    return std::nullopt;
  }

  Shape out_shape = x.shape();
  out_shape.back() = static_cast<ShapeElem>(N);

  const bool has_gate = gate_opt != nullptr;
  if (has_gate) {
    if (gate_opt->dtype() != bfloat16 || gate_opt->shape() != out_shape) {
      return std::nullopt;
    }
  }

  auto& d = metal::device(s.device);
  const bool use_gemv = (M <= 4u);
  const QwenImageKernel kern = use_gemv
      ? (has_gate ? QwenImageKernel::V21Q8GemvSimdSwigluBf16
                  : QwenImageKernel::V21Q8GemvSimdBf16)
      : (has_gate ? QwenImageKernel::V21Q8GemmSimdSwigluBf16
                  : QwenImageKernel::V21Q8GemmSimdBf16);
  if (!pipe_entry_ok(
          try_get_qwen_image_pipe_entry(d, kern),
          128u,
          /*require_simd32=*/true)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_gate ? 4u : 3u);
  in_arrs.push_back(x);
  in_arrs.push_back(w_u32);
  in_arrs.push_back(scales);
  if (has_gate) {
    in_arrs.push_back(*gate_opt);
  }

  return array(
      out_shape,
      bfloat16,
      std::make_shared<QwenImage21Q8GemmSimdMetal>(s, has_gate),
      std::move(in_arrs));
#else
  (void)x;
  (void)w_u32;
  (void)scales;
  (void)gate_opt;
  return std::nullopt;
#endif
}

// ============================================================================
// C FFI Wrappers
// ============================================================================

extern "C" {

mlx_array* mlx_qwen_image_ln_mod(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one) {
  try {
    if (!x || !scale_t || !shift_t) {
      return nullptr;
    }
    auto out = qwen_image_ln_mod_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(scale_t),
        *reinterpret_cast<const mlx::core::array*>(shift_t),
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        shift_0 ? reinterpret_cast<const mlx::core::array*>(shift_0) : nullptr,
        target_len,
        eps,
        scale_plus_one);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_ln_mod error: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_ln_mod unknown error"
              << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_ln_mod_i8(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !scale_t || !shift_t || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa || (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    const bool emit_m = (out_m != nullptr);
    auto outs = qwen_image_ln_mod_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(scale_t),
        *reinterpret_cast<const mlx::core::array*>(shift_t),
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        shift_0 ? reinterpret_cast<const mlx::core::array*>(shift_0) : nullptr,
        target_len,
        eps,
        scale_plus_one,
        emit_m);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_m = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<0>(*outs))));
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_ln_mod_i8 error: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_ln_mod_i8 unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_gated_add_ln_mod(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* bias,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    if (!x || !delta || !gate_t) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool want_norm = (scale_t != nullptr) || (shift_t != nullptr);
    if (want_norm && !out_norm) {
      return false;
    }
    if (!emit_h && !want_norm) {
      return false;
    }
    if (emit_h && want_norm && out_h == out_norm) {
      return false;
    }
    auto outs = qwen_image_gated_add_ln_mod_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(delta),
        bias ? reinterpret_cast<const mlx::core::array*>(bias) : nullptr,
        *reinterpret_cast<const mlx::core::array*>(gate_t),
        gate_0 ? reinterpret_cast<const mlx::core::array*>(gate_0) : nullptr,
        scale_t ? reinterpret_cast<const mlx::core::array*>(scale_t) : nullptr,
        shift_t ? reinterpret_cast<const mlx::core::array*>(shift_t) : nullptr,
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        shift_0 ? reinterpret_cast<const mlx::core::array*>(shift_0) : nullptr,
        target_len,
        eps,
        scale_plus_one,
        emit_h);
    if (!outs.has_value()) {
      return false;
    }
    if (outs->first.has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->first)));
    }
    if (outs->second.has_value()) {
      *out_norm = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->second)));
    }
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_gated_add_ln_mod error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_gated_add_ln_mod unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_gated_add_ln_mod_i8(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* bias,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_h) *out_h = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !delta || !gate_t || !scale_t || !shift_t || !out_xq ||
        !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_h && (out_h == out_xq || out_h == out_x_sa || out_h == out_m)) ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool emit_m = (out_m != nullptr);
    auto outs = qwen_image_gated_add_ln_mod_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(delta),
        bias ? reinterpret_cast<const mlx::core::array*>(bias) : nullptr,
        *reinterpret_cast<const mlx::core::array*>(gate_t),
        gate_0 ? reinterpret_cast<const mlx::core::array*>(gate_0) : nullptr,
        *reinterpret_cast<const mlx::core::array*>(scale_t),
        *reinterpret_cast<const mlx::core::array*>(shift_t),
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        shift_0 ? reinterpret_cast<const mlx::core::array*>(shift_0) : nullptr,
        target_len,
        eps,
        scale_plus_one,
        emit_h,
        emit_m);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<0>(*outs))));
    }
    if (std::get<1>(*outs).has_value()) {
      *out_m = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<1>(*outs))));
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<3>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_gated_add_ln_mod_i8 error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_gated_add_ln_mod_i8 unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_joint_qkv_norm_rope(
    const mlx_array* img_q,
    const mlx_array* img_k,
    const mlx_array* img_v,
    const mlx_array* txt_q,
    const mlx_array* txt_k,
    const mlx_array* txt_v,
    const mlx_array* norm_q_w,
    const mlx_array* norm_k_w,
    const mlx_array* norm_added_q_w,
    const mlx_array* norm_added_k_w,
    const mlx_array* img_cos,
    const mlx_array* img_sin,
    const mlx_array* txt_cos,
    const mlx_array* txt_sin,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    if (!img_q || !img_k || !img_v || !txt_q || !txt_k || !txt_v ||
        !norm_q_w || !norm_k_w || !norm_added_q_w || !norm_added_k_w ||
        !img_cos || !img_sin || !txt_cos || !txt_sin || !out_q || !out_k ||
        !out_v) {
      return false;
    }
    auto outs = qwen_image_joint_qkv_norm_rope_metal(
        *reinterpret_cast<const mlx::core::array*>(img_q),
        *reinterpret_cast<const mlx::core::array*>(img_k),
        *reinterpret_cast<const mlx::core::array*>(img_v),
        *reinterpret_cast<const mlx::core::array*>(txt_q),
        *reinterpret_cast<const mlx::core::array*>(txt_k),
        *reinterpret_cast<const mlx::core::array*>(txt_v),
        *reinterpret_cast<const mlx::core::array*>(norm_q_w),
        *reinterpret_cast<const mlx::core::array*>(norm_k_w),
        *reinterpret_cast<const mlx::core::array*>(norm_added_q_w),
        *reinterpret_cast<const mlx::core::array*>(norm_added_k_w),
        *reinterpret_cast<const mlx::core::array*>(img_cos),
        *reinterpret_cast<const mlx::core::array*>(img_sin),
        *reinterpret_cast<const mlx::core::array*>(txt_cos),
        *reinterpret_cast<const mlx::core::array*>(txt_sin),
        num_heads,
        eps);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<0>(*outs))));
    *out_k = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_v = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_joint_qkv_norm_rope error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_joint_qkv_norm_rope unknown error"
        << std::endl;
    return false;
  }
}

#if !defined(MLX_NODE_CUDA_ENABLED)
mlx_array* mlx_qwen_image_bias_gelu_approx(
    const mlx_array* x,
    const mlx_array* bias) {
  try {
    if (!x) {
      return nullptr;
    }
    auto out = qwen_image_bias_gelu_approx_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        bias ? reinterpret_cast<const mlx::core::array*>(bias) : nullptr);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_bias_gelu_approx error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_bias_gelu_approx unknown error"
              << std::endl;
    return nullptr;
  }
}
#endif  // !MLX_NODE_CUDA_ENABLED

bool mlx_qwen_image_vision_qkv_rope_split(
    const mlx_array* qkv,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t num_heads,
    int32_t head_dim,
    int32_t batch_segments,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    if (!qkv || !cos || !sin || !out_q || !out_k || !out_v) {
      return false;
    }
    auto outs = qwen_image_vision_qkv_rope_split_metal(
        *reinterpret_cast<const mlx::core::array*>(qkv),
        *reinterpret_cast<const mlx::core::array*>(cos),
        *reinterpret_cast<const mlx::core::array*>(sin),
        num_heads,
        head_dim,
        batch_segments);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<0>(*outs))));
    *out_k = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_v = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_vision_qkv_rope_split error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_vision_qkv_rope_split unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_lora_addmm_nax_supported() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    if (detail::in_grad_tracing()) {
      return false;
    }
    auto s = to_stream({});
    if (s.device.type != Device::gpu || !metal::is_available() ||
        !metal::is_nax_available()) {
      return false;
    }
    auto& d = metal::device(s.device);
    if (!metal_helpers::supports_apple10_cached(d)) {
      return false;
    }
    return pipe_entry_ok(
               try_get_qwen_image_pipe_entry(
                   d, QwenImageKernel::LoraAddmmNaxBf16),
               128u,
               /*require_simd32=*/true) &&
        pipe_entry_ok(
            try_get_qwen_image_pipe_entry(
                d, QwenImageKernel::LoraAddmmGeluNaxBf16),
            128u,
            /*require_simd32=*/true) &&
        pipe_entry_ok(
            try_get_qwen_image_pipe_entry(
                d, QwenImageKernel::LoraAddmmM32NaxBf16),
            64u,
            /*require_simd32=*/true) &&
        pipe_entry_ok(
            try_get_qwen_image_pipe_entry(
                d, QwenImageKernel::LoraAddmmM32GeluNaxBf16),
            64u,
            /*require_simd32=*/true);
  } catch (const std::exception&) {
    return false;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

mlx_array* mlx_qwen_image_lora_addmm_nax(
    const mlx_array* h,
    const mlx_array* up_scaled,
    const mlx_array* base,
    int32_t epilogue) {
  try {
    if (!h || !up_scaled || !base) {
      return nullptr;
    }
    auto out = qwen_image_lora_addmm_nax_metal(
        *reinterpret_cast<const mlx::core::array*>(h),
        *reinterpret_cast<const mlx::core::array*>(up_scaled),
        *reinterpret_cast<const mlx::core::array*>(base),
        epilogue);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_lora_addmm_nax error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_lora_addmm_nax unknown error"
              << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_int8_lora_down_nax_supported() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    if (detail::in_grad_tracing()) {
      return false;
    }
    auto s = to_stream({});
    if (s.device.type != Device::gpu || !metal::is_available() ||
        !metal::is_nax_available()) {
      return false;
    }
    auto& d = metal::device(s.device);
    if (!metal_helpers::supports_apple10_cached(d)) {
      return false;
    }
    return pipe_entry_ok(
        try_get_qwen_image_pipe_entry(d, QwenImageKernel::Int8LoraDownNaxBf16),
        64u,
        /*require_simd32=*/true);
  } catch (const std::exception&) {
    return false;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

mlx_array* mlx_qwen_image_int8_lora_down_nax(
    const mlx_array* x_q,
    const mlx_array* x_sa,
    const mlx_array* down_t,
    int32_t orig_m,
    int32_t out_ndim,
    const int32_t* out_shape) {
  try {
    if (!x_q || !x_sa || !down_t || !out_shape || out_ndim < 2 ||
        out_ndim > 8) {
      return nullptr;
    }
    mlx::core::Shape shape;
    shape.reserve(static_cast<size_t>(out_ndim));
    for (int32_t i = 0; i < out_ndim; ++i) {
      if (out_shape[i] <= 0) {
        return nullptr;
      }
      shape.push_back(static_cast<mlx::core::ShapeElem>(out_shape[i]));
    }
    auto out = qwen_image_int8_lora_down_nax_metal(
        *reinterpret_cast<const mlx::core::array*>(x_q),
        *reinterpret_cast<const mlx::core::array*>(x_sa),
        *reinterpret_cast<const mlx::core::array*>(down_t),
        orig_m,
        shape);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_int8_lora_down_nax error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image] mlx_qwen_image_int8_lora_down_nax unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_sdpa_nax(
    const mlx_array* q,
    const mlx_array* k,
    const mlx_array* v,
    float scale,
    bool out_bshd) {
  try {
    if (!q || !k || !v) {
      return nullptr;
    }
    auto out = qwen_image_sdpa_nax_metal(
        *reinterpret_cast<const mlx::core::array*>(q),
        *reinterpret_cast<const mlx::core::array*>(k),
        *reinterpret_cast<const mlx::core::array*>(v),
        scale,
        out_bshd);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_sdpa_nax error: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_sdpa_nax unknown error"
              << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_conv2d_3x3_nax(
    const mlx_array* x,
    const mlx_array* w,
    const mlx_array* bias,
    const mlx_array* residual) {
  try {
    if (!x || !w) {
      return nullptr;
    }
    auto out = qwen_image_conv2d_3x3_nax_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(w),
        bias ? reinterpret_cast<const mlx::core::array*>(bias) : nullptr,
        residual ? reinterpret_cast<const mlx::core::array*>(residual)
                 : nullptr);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_conv2d_3x3_nax error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_conv2d_3x3_nax unknown error"
              << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_upsample2x_conv2d_3x3_nax(
    const mlx_array* x_nhwc,
    const mlx_array* w_phases,
    const mlx_array* bias_opt) {
  try {
    if (!x_nhwc || !w_phases) {
      return nullptr;
    }
    auto out = qwen_image_upsample2x_conv2d_3x3_nax_metal(
        *reinterpret_cast<const mlx::core::array*>(x_nhwc),
        *reinterpret_cast<const mlx::core::array*>(w_phases),
        bias_opt ? reinterpret_cast<const mlx::core::array*>(bias_opt)
                 : nullptr);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_upsample2x_conv2d_3x3_nax error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image] mlx_qwen_image_upsample2x_conv2d_3x3_nax unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_conv2d_3x3_small_out_nax(
    const mlx_array* x_nhwc,
    const mlx_array* w_ohwi,
    const mlx_array* bias_opt,
    bool clamp_unit) {
  try {
    if (!x_nhwc || !w_ohwi) {
      return nullptr;
    }
    auto out = qwen_image_conv2d_3x3_small_out_nax_metal(
        *reinterpret_cast<const mlx::core::array*>(x_nhwc),
        *reinterpret_cast<const mlx::core::array*>(w_ohwi),
        bias_opt ? reinterpret_cast<const mlx::core::array*>(bias_opt)
                 : nullptr,
        clamp_unit);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr
        << "[qwen_image] mlx_qwen_image_conv2d_3x3_small_out_nax error: "
        << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image] mlx_qwen_image_conv2d_3x3_small_out_nax unknown error"
        << std::endl;
    return nullptr;
  }
}

#if !defined(MLX_NODE_CUDA_ENABLED)
bool mlx_qwen_image_vae_rmsnorm_silu(
    const mlx_array* x,
    const mlx_array* gamma,
    const mlx_array* bias,
    const mlx_array* residual,
    float eps,
    bool apply_silu,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    if (!x || !gamma || !out_norm) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    if (emit_h && out_h == out_norm) {
      return false;
    }
    auto outs = qwen_image_vae_rmsnorm_silu_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(gamma),
        bias ? reinterpret_cast<const mlx::core::array*>(bias) : nullptr,
        residual ? reinterpret_cast<const mlx::core::array*>(residual)
                 : nullptr,
        eps,
        apply_silu,
        emit_h);
    if (!outs.has_value()) {
      return false;
    }
    if (outs->first.has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->first)));
    }
    *out_norm = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_vae_rmsnorm_silu error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_vae_rmsnorm_silu unknown error"
              << std::endl;
    return false;
  }
}

mlx_array* mlx_qwen_image_to_rgb_u8(const mlx_array* x) {
  try {
    if (!x) {
      return nullptr;
    }
    auto out = qwen_image_to_rgb_u8_metal(
        *reinterpret_cast<const mlx::core::array*>(x));
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_to_rgb_u8 error: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_to_rgb_u8 unknown error"
              << std::endl;
    return nullptr;
  }
}
#endif  // !MLX_NODE_CUDA_ENABLED

bool mlx_qwen_image_lm_qkv_mrope_split(
    const mlx_array* qkv,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    if (!qkv || !cos || !sin || !out_q || !out_k || !out_v) {
      return false;
    }
    if (out_q == out_k || out_q == out_v || out_k == out_v) {
      return false;
    }
    auto outs = qwen_image_lm_qkv_mrope_split_metal(
        *reinterpret_cast<const mlx::core::array*>(qkv),
        *reinterpret_cast<const mlx::core::array*>(cos),
        *reinterpret_cast<const mlx::core::array*>(sin),
        h_q,
        h_kv,
        head_dim);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<0>(*outs))));
    *out_k = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_v = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_lm_qkv_mrope_split error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_lm_qkv_mrope_split unknown error"
              << std::endl;
    return false;
  }
}

#if !defined(MLX_NODE_CUDA_ENABLED)
mlx_array* mlx_qwen_image_21_ln_mod(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps) {
  try {
    if (!x || !scale_t) {
      return nullptr;
    }
    auto out = qwen_image_21_ln_mod_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(scale_t),
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        prefix_len,
        eps);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_21_ln_mod error: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_21_ln_mod unknown error"
              << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_21_ln_mod_4096_i8(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !scale_t || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    const bool emit_m = (out_m != nullptr);
    auto outs = qwen_image_21_ln_mod_4096_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(scale_t),
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        prefix_len,
        eps,
        emit_m);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_m = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<0>(*outs))));
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_ln_mod_4096_i8 error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_ln_mod_4096_i8 unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    if (!x || !delta || !gate_t) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool want_norm = (scale_t != nullptr);
    if (want_norm && !out_norm) {
      return false;
    }
    if (!emit_h && !want_norm) {
      return false;
    }
    if (emit_h && want_norm && out_h == out_norm) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(gate_t),
        gate_0 ? reinterpret_cast<const mlx::core::array*>(gate_0) : nullptr,
        scale_t ? reinterpret_cast<const mlx::core::array*>(scale_t) : nullptr,
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        prefix_len,
        eps,
        emit_h);
    if (!outs.has_value()) {
      return false;
    }
    if (outs->first.has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->first)));
    }
    if (outs->second.has_value()) {
      *out_norm = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->second)));
    }
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_h) *out_h = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !delta || !gate_t || !scale_t || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_h &&
         (out_h == out_xq || out_h == out_x_sa || out_h == out_m)) ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool emit_m = (out_m != nullptr);
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_4096_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(gate_t),
        gate_0 ? reinterpret_cast<const mlx::core::array*>(gate_0) : nullptr,
        *reinterpret_cast<const mlx::core::array*>(scale_t),
        scale_0 ? reinterpret_cast<const mlx::core::array*>(scale_0) : nullptr,
        prefix_len,
        eps,
        emit_h,
        emit_m);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<0>(*outs))));
    }
    if (std::get<1>(*outs).has_value()) {
      *out_m = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<1>(*outs))));
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<3>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8 error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8 unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_qkv_norm_rope(
    const mlx_array* qkv,
    const mlx_array* norm_q_w,
    const mlx_array* norm_k_w,
    const mlx_array* cos,
    const mlx_array* sin,
    const mlx_array* prefix_k,
    const mlx_array* prefix_v,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    if (!qkv || !norm_q_w || !norm_k_w || !cos || !sin || !out_q || !out_k ||
        !out_v) {
      return false;
    }
    if (out_q == out_k || out_q == out_v || out_k == out_v) {
      return false;
    }
    auto outs = qwen_image_21_qkv_norm_rope_metal(
        *reinterpret_cast<const mlx::core::array*>(qkv),
        *reinterpret_cast<const mlx::core::array*>(norm_q_w),
        *reinterpret_cast<const mlx::core::array*>(norm_k_w),
        *reinterpret_cast<const mlx::core::array*>(cos),
        *reinterpret_cast<const mlx::core::array*>(sin),
        prefix_k ? reinterpret_cast<const mlx::core::array*>(prefix_k)
                 : nullptr,
        prefix_v ? reinterpret_cast<const mlx::core::array*>(prefix_v)
                 : nullptr,
        num_heads,
        eps);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<0>(*outs))));
    *out_k = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_v = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_qkv_norm_rope error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_qkv_norm_rope unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_bhsd_to_i8(
    const mlx_array* x,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !out_xq || !out_x_sa || out_xq == out_x_sa) {
      return false;
    }
    auto outs = qwen_image_21_bhsd_to_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x));
    if (!outs.has_value()) {
      return false;
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->first)));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_bhsd_to_i8 error: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_bhsd_to_i8 unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_lm_qk_norm_mrope(
    const mlx_array* q,
    const mlx_array* k,
    const mlx_array* v,
    const mlx_array* q_norm_w,
    const mlx_array* k_norm_w,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    if (!q || !k || !v || !q_norm_w || !k_norm_w || !cos || !sin || !out_q ||
        !out_k || !out_v) {
      return false;
    }
    if (out_q == out_k || out_q == out_v || out_k == out_v) {
      return false;
    }
    auto outs = qwen_image_21_lm_qk_norm_mrope_metal(
        *reinterpret_cast<const mlx::core::array*>(q),
        *reinterpret_cast<const mlx::core::array*>(k),
        *reinterpret_cast<const mlx::core::array*>(v),
        *reinterpret_cast<const mlx::core::array*>(q_norm_w),
        *reinterpret_cast<const mlx::core::array*>(k_norm_w),
        *reinterpret_cast<const mlx::core::array*>(cos),
        *reinterpret_cast<const mlx::core::array*>(sin),
        h_q,
        h_kv,
        head_dim,
        eps);
    if (!outs.has_value()) {
      return false;
    }
    *out_q = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<0>(*outs))));
    *out_k = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_v = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_lm_qk_norm_mrope error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_lm_qk_norm_mrope unknown error"
        << std::endl;
    return false;
  }
}
#endif  // !MLX_NODE_CUDA_ENABLED

mlx_array* mlx_qwen_image_21_q8_gemm_simd(
    const mlx_array* x,
    const mlx_array* w_u32,
    const mlx_array* scales,
    const mlx_array* gate_opt) {
  try {
    if (!x || !w_u32 || !scales) {
      return nullptr;
    }
    auto out = qwen_image_21_q8_gemm_simd_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(w_u32),
        *reinterpret_cast<const mlx::core::array*>(scales),
        gate_opt ? reinterpret_cast<const mlx::core::array*>(gate_opt)
                 : nullptr);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_21_q8_gemm_simd error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image] mlx_qwen_image_21_q8_gemm_simd unknown error"
              << std::endl;
    return nullptr;
  }
}

#if !defined(MLX_NODE_CUDA_ENABLED)
mlx_array* mlx_qwen_image_21_ln_mod_precomputed(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps) {
  try {
    if (!x || !scale_t_plus_one) {
      return nullptr;
    }
    auto out = qwen_image_21_ln_mod_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(scale_t_plus_one),
        scale_0_plus_one
            ? reinterpret_cast<const mlx::core::array*>(scale_0_plus_one)
            : nullptr,
        prefix_len,
        eps,
        /*precomputed=*/true);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image] mlx_qwen_image_21_ln_mod_precomputed error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_ln_mod_precomputed unknown error"
        << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !scale_t_plus_one || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    const bool emit_m = (out_m != nullptr);
    auto outs = qwen_image_21_ln_mod_4096_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(scale_t_plus_one),
        scale_0_plus_one
            ? reinterpret_cast<const mlx::core::array*>(scale_0_plus_one)
            : nullptr,
        prefix_len,
        eps,
        emit_m,
        /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_m = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<0>(*outs))));
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<1>(*outs))));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_ln_mod_4096_i8_precomputed error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_ln_mod_4096_i8_precomputed unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    if (!x || !delta || !tanh_gate_t) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool want_norm = (scale_t_plus_one != nullptr);
    if (want_norm && !out_norm) {
      return false;
    }
    if (!emit_h && !want_norm) {
      return false;
    }
    if (emit_h && want_norm && out_h == out_norm) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(tanh_gate_t),
        tanh_gate_0 ? reinterpret_cast<const mlx::core::array*>(tanh_gate_0)
                    : nullptr,
        scale_t_plus_one
            ? reinterpret_cast<const mlx::core::array*>(scale_t_plus_one)
            : nullptr,
        scale_0_plus_one
            ? reinterpret_cast<const mlx::core::array*>(scale_0_plus_one)
            : nullptr,
        prefix_len,
        eps,
        emit_h,
        /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (outs->first.has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->first)));
    }
    if (outs->second.has_value()) {
      *out_norm = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*outs->second)));
    }
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_norm && *out_norm) {
      delete reinterpret_cast<mlx::core::array*>(*out_norm);
      *out_norm = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_h) *out_h = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x || !delta || !tanh_gate_t || !scale_t_plus_one || !out_xq ||
        !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_h &&
         (out_h == out_xq || out_h == out_x_sa || out_h == out_m)) ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool emit_m = (out_m != nullptr);
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_4096_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x),
        *reinterpret_cast<const mlx::core::array*>(delta),
        *reinterpret_cast<const mlx::core::array*>(tanh_gate_t),
        tanh_gate_0 ? reinterpret_cast<const mlx::core::array*>(tanh_gate_0)
                    : nullptr,
        *reinterpret_cast<const mlx::core::array*>(scale_t_plus_one),
        scale_0_plus_one
            ? reinterpret_cast<const mlx::core::array*>(scale_0_plus_one)
            : nullptr,
        prefix_len,
        eps,
        emit_h,
        emit_m,
        /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_h = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<0>(*outs))));
    }
    if (std::get<1>(*outs).has_value()) {
      *out_m = reinterpret_cast<mlx_array*>(
          new mlx::core::array(std::move(*std::get<1>(*outs))));
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<2>(*outs))));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(std::get<3>(*outs))));
    return true;
  } catch (const std::exception& e) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_h && *out_h) {
      delete reinterpret_cast<mlx::core::array*>(*out_h);
      *out_h = nullptr;
    }
    if (out_m && *out_m) {
      delete reinterpret_cast<mlx::core::array*>(*out_m);
      *out_m = nullptr;
    }
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr
        << "[qwen_image] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_bhsd_pair_to_i8(
    const mlx_array* x0,
    const mlx_array* x1,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    if (!x0 || !x1 || !out_xq || !out_x_sa || out_xq == out_x_sa) {
      return false;
    }
    auto outs = qwen_image_21_bhsd_pair_to_i8_metal(
        *reinterpret_cast<const mlx::core::array*>(x0),
        *reinterpret_cast<const mlx::core::array*>(x1));
    if (!outs.has_value()) {
      return false;
    }
    *out_xq = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->first)));
    *out_x_sa = reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(outs->second)));
    return true;
  } catch (const std::exception& e) {
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_bhsd_pair_to_i8 error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    if (out_xq && *out_xq) {
      delete reinterpret_cast<mlx::core::array*>(*out_xq);
      *out_xq = nullptr;
    }
    if (out_x_sa && *out_x_sa) {
      delete reinterpret_cast<mlx::core::array*>(*out_x_sa);
      *out_x_sa = nullptr;
    }
    std::cerr << "[qwen_image] mlx_qwen_image_21_bhsd_pair_to_i8 unknown error"
              << std::endl;
    return false;
  }
}
#endif  // !MLX_NODE_CUDA_ENABLED

}  // extern "C"
