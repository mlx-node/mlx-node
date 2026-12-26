// Unified AOT Splash-Layout Tiled64 Q8_0 Repack + Linear Primitives for
// Qwen3.8-Flash-Next (`qwen4_exp`), backed by `qwen4/qwen4_tiled64_linear.metal`.
//
// Zero hardcoded GPU core counts or SKU names: dynamically queries
// `mlx_gpu_core_count()`, `device.get_architecture_gen()`,
// `metal::is_nax_available()`, `supportsFamily(MTL::GPUFamilyApple10)`, and
// `pipeline->maxTotalThreadsPerThreadgroup()`.
//
// All persistent Tiled64 weight planes (`plane0`, `meta`) are bound via
// `zero_budget_alias(...)` so decode and prefill never trigger `reason="size"`
// command-buffer splits or `restore_input_budget` on repeated bindings.

#include "mlx_common.h"
#include "mlx_qwen4_precision.h"
#include "mlx/allocator.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#include "metal/qwen4/qwen4_tiled64_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

extern "C" int mlx_gpu_core_count();

namespace mlx::core::qwen4_tiled64 {

const std::vector<std::string>& universal_kernel_names() {
  static const std::vector<std::string> names = {
      "qwen4_repack_q8_to_tiled64",
      "qwen4_tiled64_int8_quantize",
      "qwen4_tiled64_q8_col_m1_bf16",
      "qwen4_tiled64_q8_col_m1_silu_div4",
      "qwen4_tiled64_q8_col_m1_swiglu",
      "qwen4_tiled64_q8_col_m1_hcmix",
      "qwen4_tiled64_q8_col_m1_bias",
      "qwen4_tiled64_q8_col_m1_bias_gelu",
      "qwen4_tiled64_q8_col_m1_16_bf16",
      "qwen4_tiled64_q8_col_m1_16_silu_div4",
      "qwen4_tiled64_q8_col_m1_16_swiglu",
      "qwen4_tiled64_q8_col_m1_16_hcmix",
      "qwen4_tiled64_q8_col_m1_16_bias",
      "qwen4_tiled64_q8_col_m1_16_bias_gelu",
      "qwen4_tiled64_q8_col_m2_bf16",
      "qwen4_tiled64_q8_col_m2_silu_div4",
      "qwen4_tiled64_q8_col_m2_swiglu",
      "qwen4_tiled64_q8_col_m2_hcmix",
      "qwen4_tiled64_q8_col_m2_bias",
      "qwen4_tiled64_q8_col_m2_bias_gelu",
      "qwen4_tiled64_q8_mat_simd_bf16",
      "qwen4_tiled64_q8_mat_simd_silu_div4",
      "qwen4_tiled64_q8_mat_simd_swiglu",
      "qwen4_tiled64_q8_mat_simd_hcmix",
      "qwen4_tiled64_q8_mat_simd_bias",
      "qwen4_tiled64_q8_mat_simd_bias_gelu",
      "qwen4_tiled64_split_reduce",
  };
  return names;
}

const std::vector<std::string>& nax_kernel_names() {
  static const std::vector<std::string> names = {
      "qwen4_tiled64_q8_mat_nax_bf16_m16",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m16",
      "qwen4_tiled64_q8_mat_nax_swiglu_m16",
      "qwen4_tiled64_q8_mat_nax_hcmix_m16",
      "qwen4_tiled64_q8_mat_nax_bias_m16",
      "qwen4_tiled64_q8_mat_nax_bias_gelu_m16",
      "qwen4_tiled64_q8_mat_nax_bf16_m24",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m24",
      "qwen4_tiled64_q8_mat_nax_swiglu_m24",
      "qwen4_tiled64_q8_mat_nax_bias_m24",
      "qwen4_tiled64_q8_mat_nax_bias_gelu_m24",
      "qwen4_tiled64_q8_mat_nax_bf16_m32",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m32",
      "qwen4_tiled64_q8_mat_nax_swiglu_m32",
      "qwen4_tiled64_q8_mat_nax_hcmix_m32",
      "qwen4_tiled64_q8_mat_nax_bias_m32",
      "qwen4_tiled64_q8_mat_nax_bias_gelu_m32",
      "qwen4_tiled64_q8_mat_nax_bf16_m48",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m48",
      "qwen4_tiled64_q8_mat_nax_swiglu_m48",
      "qwen4_tiled64_q8_mat_nax_hcmix_m48",
      "qwen4_tiled64_q8_mat_nax_bias_m48",
      "qwen4_tiled64_q8_mat_nax_bias_gelu_m48",
      "qwen4_tiled64_q8_mat_nax_bf16_m64",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m64",
      "qwen4_tiled64_q8_mat_nax_swiglu_m64",
      "qwen4_tiled64_q8_mat_nax_hcmix_m64",
      "qwen4_tiled64_q8_mat_nax_bias_m64",
      "qwen4_tiled64_q8_mat_nax_bias_gelu_m64",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_silu_div4",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_swiglu",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_hcmix",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_bias",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_bias_gelu",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_silu_div4",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_swiglu",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_hcmix",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_bias",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_bias_gelu",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_gelu_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_gelu_i8out_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_gelu_i8out_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_swiglu_i8out_bf16",
  };
  return names;
}

const std::vector<std::string>& kernel_names() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> all = universal_kernel_names();
    const auto& nax = nax_kernel_names();
    all.insert(all.end(), nax.begin(), nax.end());
    return all;
  }();
  return names;
}

namespace {

#ifdef MLX_NODE_METAL_ENABLED

enum class Int8ActMode { Auto, On, Off };

Int8ActMode int8_act_env_mode() {
  if (mlx::core::qwen4_precision::effective_plan_bits() >= 0) {
    return mlx::core::qwen4_precision::int8_prefill_disabled_by_plan()
        ? Int8ActMode::Off
        : Int8ActMode::Auto;
  }
  const char* raw = std::getenv("MLX_QWEN4_INT8_ACT");
  if (!raw || raw[0] == '\0') {
    return Int8ActMode::Auto;
  }
  std::string v(raw);
  std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (v == "0" || v == "off" || v == "false" || v == "no") {
    return Int8ActMode::Off;
  }
  if (v == "1" || v == "on" || v == "true" || v == "yes") {
    return Int8ActMode::On;
  }
  return Int8ActMode::Auto;
}

bool force_non_nax_env() {
  return mlx::core::qwen4_precision::nax_disabled();
}

bool metal_gpu_ready() {
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      is_available(Device::gpu) && metal::is_available();
}

enum class Tiled64Kernel : uint8_t {
  Repack = 0,
  Int8Quantize,
  ColM1Bf16,
  ColM1SiluDiv4,
  ColM1Swiglu,
  ColM1Hcmix,
  ColM1Bias,
  ColM1BiasGelu,
  ColM1_16Bf16,
  ColM1_16SiluDiv4,
  ColM1_16Swiglu,
  ColM1_16Hcmix,
  ColM1_16Bias,
  ColM1_16BiasGelu,
  ColM2Bf16,
  ColM2SiluDiv4,
  ColM2Swiglu,
  ColM2Hcmix,
  ColM2Bias,
  ColM2BiasGelu,
  MatSimdBf16,
  MatSimdSiluDiv4,
  MatSimdSwiglu,
  MatSimdHcmix,
  MatSimdBias,
  MatSimdBiasGelu,
  SplitReduce,
  MatNaxM16Bf16,
  MatNaxM16SiluDiv4,
  MatNaxM16Swiglu,
  MatNaxM16Hcmix,
  MatNaxM16Bias,
  MatNaxM16BiasGelu,
  MatNaxM24Bf16,
  MatNaxM24SiluDiv4,
  MatNaxM24Swiglu,
  MatNaxM24Bias,
  MatNaxM24BiasGelu,
  MatNaxM32Bf16,
  MatNaxM32SiluDiv4,
  MatNaxM32Swiglu,
  MatNaxM32Hcmix,
  MatNaxM32Bias,
  MatNaxM32BiasGelu,
  MatNaxM48Bf16,
  MatNaxM48SiluDiv4,
  MatNaxM48Swiglu,
  MatNaxM48Hcmix,
  MatNaxM48Bias,
  MatNaxM48BiasGelu,
  MatNaxM64Bf16,
  MatNaxM64SiluDiv4,
  MatNaxM64Swiglu,
  MatNaxM64Hcmix,
  MatNaxM64Bias,
  MatNaxM64BiasGelu,
  PrefillInt8Bf16,
  PrefillInt8SiluDiv4,
  PrefillInt8Swiglu,
  PrefillInt8Hcmix,
  PrefillInt8Bias,
  PrefillInt8BiasGelu,
  PrefillInt8Bm64Bf16,
  PrefillInt8Bm64SiluDiv4,
  PrefillInt8Bm64Swiglu,
  PrefillInt8Bm64Hcmix,
  PrefillInt8Bm64Bias,
  PrefillInt8Bm64BiasGelu,
  PrefillInt8Bm64LoraBf16,
  PrefillInt8Bm64LoraGeluBf16,
  PrefillInt8Bm64GeluI8OutBf16,
  PrefillInt8Bm64LoraGeluI8OutBf16,
  PrefillInt8Bm64SwigluI8OutBf16,
  Count,
};

constexpr const char* tiled64_kernel_symbol(Tiled64Kernel k) {
  switch (k) {
    case Tiled64Kernel::Repack: return "qwen4_repack_q8_to_tiled64";
    case Tiled64Kernel::Int8Quantize: return "qwen4_tiled64_int8_quantize";
    case Tiled64Kernel::ColM1Bf16: return "qwen4_tiled64_q8_col_m1_bf16";
    case Tiled64Kernel::ColM1SiluDiv4: return "qwen4_tiled64_q8_col_m1_silu_div4";
    case Tiled64Kernel::ColM1Swiglu: return "qwen4_tiled64_q8_col_m1_swiglu";
    case Tiled64Kernel::ColM1Hcmix: return "qwen4_tiled64_q8_col_m1_hcmix";
    case Tiled64Kernel::ColM1Bias: return "qwen4_tiled64_q8_col_m1_bias";
    case Tiled64Kernel::ColM1BiasGelu: return "qwen4_tiled64_q8_col_m1_bias_gelu";
    case Tiled64Kernel::ColM1_16Bf16: return "qwen4_tiled64_q8_col_m1_16_bf16";
    case Tiled64Kernel::ColM1_16SiluDiv4: return "qwen4_tiled64_q8_col_m1_16_silu_div4";
    case Tiled64Kernel::ColM1_16Swiglu: return "qwen4_tiled64_q8_col_m1_16_swiglu";
    case Tiled64Kernel::ColM1_16Hcmix: return "qwen4_tiled64_q8_col_m1_16_hcmix";
    case Tiled64Kernel::ColM1_16Bias: return "qwen4_tiled64_q8_col_m1_16_bias";
    case Tiled64Kernel::ColM1_16BiasGelu: return "qwen4_tiled64_q8_col_m1_16_bias_gelu";
    case Tiled64Kernel::ColM2Bf16: return "qwen4_tiled64_q8_col_m2_bf16";
    case Tiled64Kernel::ColM2SiluDiv4: return "qwen4_tiled64_q8_col_m2_silu_div4";
    case Tiled64Kernel::ColM2Swiglu: return "qwen4_tiled64_q8_col_m2_swiglu";
    case Tiled64Kernel::ColM2Hcmix: return "qwen4_tiled64_q8_col_m2_hcmix";
    case Tiled64Kernel::ColM2Bias: return "qwen4_tiled64_q8_col_m2_bias";
    case Tiled64Kernel::ColM2BiasGelu: return "qwen4_tiled64_q8_col_m2_bias_gelu";
    case Tiled64Kernel::MatSimdBf16: return "qwen4_tiled64_q8_mat_simd_bf16";
    case Tiled64Kernel::MatSimdSiluDiv4: return "qwen4_tiled64_q8_mat_simd_silu_div4";
    case Tiled64Kernel::MatSimdSwiglu: return "qwen4_tiled64_q8_mat_simd_swiglu";
    case Tiled64Kernel::MatSimdHcmix: return "qwen4_tiled64_q8_mat_simd_hcmix";
    case Tiled64Kernel::MatSimdBias: return "qwen4_tiled64_q8_mat_simd_bias";
    case Tiled64Kernel::MatSimdBiasGelu: return "qwen4_tiled64_q8_mat_simd_bias_gelu";
    case Tiled64Kernel::SplitReduce: return "qwen4_tiled64_split_reduce";
    case Tiled64Kernel::MatNaxM16Bf16: return "qwen4_tiled64_q8_mat_nax_bf16_m16";
    case Tiled64Kernel::MatNaxM16SiluDiv4: return "qwen4_tiled64_q8_mat_nax_silu_div4_m16";
    case Tiled64Kernel::MatNaxM16Swiglu: return "qwen4_tiled64_q8_mat_nax_swiglu_m16";
    case Tiled64Kernel::MatNaxM16Hcmix: return "qwen4_tiled64_q8_mat_nax_hcmix_m16";
    case Tiled64Kernel::MatNaxM16Bias: return "qwen4_tiled64_q8_mat_nax_bias_m16";
    case Tiled64Kernel::MatNaxM16BiasGelu: return "qwen4_tiled64_q8_mat_nax_bias_gelu_m16";
    case Tiled64Kernel::MatNaxM24Bf16: return "qwen4_tiled64_q8_mat_nax_bf16_m24";
    case Tiled64Kernel::MatNaxM24SiluDiv4: return "qwen4_tiled64_q8_mat_nax_silu_div4_m24";
    case Tiled64Kernel::MatNaxM24Swiglu: return "qwen4_tiled64_q8_mat_nax_swiglu_m24";
    case Tiled64Kernel::MatNaxM24Bias: return "qwen4_tiled64_q8_mat_nax_bias_m24";
    case Tiled64Kernel::MatNaxM24BiasGelu: return "qwen4_tiled64_q8_mat_nax_bias_gelu_m24";
    case Tiled64Kernel::MatNaxM32Bf16: return "qwen4_tiled64_q8_mat_nax_bf16_m32";
    case Tiled64Kernel::MatNaxM32SiluDiv4: return "qwen4_tiled64_q8_mat_nax_silu_div4_m32";
    case Tiled64Kernel::MatNaxM32Swiglu: return "qwen4_tiled64_q8_mat_nax_swiglu_m32";
    case Tiled64Kernel::MatNaxM32Hcmix: return "qwen4_tiled64_q8_mat_nax_hcmix_m32";
    case Tiled64Kernel::MatNaxM32Bias: return "qwen4_tiled64_q8_mat_nax_bias_m32";
    case Tiled64Kernel::MatNaxM32BiasGelu: return "qwen4_tiled64_q8_mat_nax_bias_gelu_m32";
    case Tiled64Kernel::MatNaxM48Bf16: return "qwen4_tiled64_q8_mat_nax_bf16_m48";
    case Tiled64Kernel::MatNaxM48SiluDiv4: return "qwen4_tiled64_q8_mat_nax_silu_div4_m48";
    case Tiled64Kernel::MatNaxM48Swiglu: return "qwen4_tiled64_q8_mat_nax_swiglu_m48";
    case Tiled64Kernel::MatNaxM48Hcmix: return "qwen4_tiled64_q8_mat_nax_hcmix_m48";
    case Tiled64Kernel::MatNaxM48Bias: return "qwen4_tiled64_q8_mat_nax_bias_m48";
    case Tiled64Kernel::MatNaxM48BiasGelu: return "qwen4_tiled64_q8_mat_nax_bias_gelu_m48";
    case Tiled64Kernel::MatNaxM64Bf16: return "qwen4_tiled64_q8_mat_nax_bf16_m64";
    case Tiled64Kernel::MatNaxM64SiluDiv4: return "qwen4_tiled64_q8_mat_nax_silu_div4_m64";
    case Tiled64Kernel::MatNaxM64Swiglu: return "qwen4_tiled64_q8_mat_nax_swiglu_m64";
    case Tiled64Kernel::MatNaxM64Hcmix: return "qwen4_tiled64_q8_mat_nax_hcmix_m64";
    case Tiled64Kernel::MatNaxM64Bias: return "qwen4_tiled64_q8_mat_nax_bias_m64";
    case Tiled64Kernel::MatNaxM64BiasGelu: return "qwen4_tiled64_q8_mat_nax_bias_gelu_m64";
    case Tiled64Kernel::PrefillInt8Bf16: return "qwen4_tiled64_q8_prefill_int8_nax_bf16";
    case Tiled64Kernel::PrefillInt8SiluDiv4: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_silu_div4";
    case Tiled64Kernel::PrefillInt8Swiglu: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_swiglu";
    case Tiled64Kernel::PrefillInt8Hcmix: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_hcmix";
    case Tiled64Kernel::PrefillInt8Bias: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_bias";
    case Tiled64Kernel::PrefillInt8BiasGelu: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_bias_gelu";
    case Tiled64Kernel::PrefillInt8Bm64Bf16: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16";
    case Tiled64Kernel::PrefillInt8Bm64SiluDiv4: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_silu_div4";
    case Tiled64Kernel::PrefillInt8Bm64Swiglu: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_swiglu";
    case Tiled64Kernel::PrefillInt8Bm64Hcmix: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_hcmix";
    case Tiled64Kernel::PrefillInt8Bm64Bias: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_bias";
    case Tiled64Kernel::PrefillInt8Bm64BiasGelu: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_bias_gelu";
    case Tiled64Kernel::PrefillInt8Bm64LoraBf16: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_bf16";
    case Tiled64Kernel::PrefillInt8Bm64LoraGeluBf16: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_gelu_bf16";
    case Tiled64Kernel::PrefillInt8Bm64GeluI8OutBf16: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_gelu_i8out_bf16";
    case Tiled64Kernel::PrefillInt8Bm64LoraGeluI8OutBf16: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_gelu_i8out_bf16";
    case Tiled64Kernel::PrefillInt8Bm64SwigluI8OutBf16: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_swiglu_i8out_bf16";
    case Tiled64Kernel::Count: return "";
  }
  return "";
}

struct Tiled64Caps {
  bool nax_capable = false;
  bool has_repack = false;
  bool has_quantize = false;
  bool has_split_reduce = false;
  bool has_col_m1 = false;
  bool has_col16_bf16 = false;
  bool has_col16_hcmix = false;
  bool has_bias_epilogues = false;
  bool has_prefill_bias = false;
  bool has_bm64[6] = {false, false, false, false, false, false};
  bool has_bm64_lora = false;
  bool has_bm64_lora_gelu = false;
  bool has_bm64_gelu_i8out = false;
  bool has_bm64_lora_gelu_i8out = false;
  bool has_bm64_swiglu_i8out = false;
};

const Tiled64Caps& get_tiled64_caps(metal::Device& d) {
  const MTL::Device* raw = d.mtl_device();
  thread_local const MTL::Device* tl_dev = nullptr;
  thread_local Tiled64Caps tl_caps{};
  if (tl_dev == raw && raw != nullptr) {
    return tl_caps;
  }
  static std::mutex mu;
  static const MTL::Device* cached_dev = nullptr;
  static Tiled64Caps cached_caps{};
  std::lock_guard<std::mutex> lock(mu);
  if (cached_dev != raw) {
    Tiled64Caps caps{};
    std::array<bool, static_cast<size_t>(Tiled64Kernel::Count)> present{};
    auto* lib = fast::paged::get_paged_attn_library(d);
    if (lib) {
      if (auto* names = lib->functionNames()) {
        std::unordered_set<std::string> name_set;
        name_set.reserve(static_cast<size_t>(names->count()));
        for (NS::UInteger i = 0; i < names->count(); ++i) {
          auto* s = names->object<NS::String>(i);
          if (!s) continue;
          if (const char* c = s->utf8String()) {
            name_set.emplace(c);
          }
        }
        for (size_t i = 0; i < present.size(); ++i) {
          const char* sym = tiled64_kernel_symbol(static_cast<Tiled64Kernel>(i));
          present[i] = name_set.find(sym) != name_set.end();
        }
      }
    }
    auto has = [&](Tiled64Kernel k) -> bool {
      return present[static_cast<size_t>(k)];
    };

    caps.has_repack = has(Tiled64Kernel::Repack);
    caps.has_quantize = has(Tiled64Kernel::Int8Quantize);
    caps.has_split_reduce = has(Tiled64Kernel::SplitReduce);
    caps.has_col_m1 = has(Tiled64Kernel::ColM1Bf16);
    caps.has_col16_bf16 = has(Tiled64Kernel::ColM1_16Bf16);
    caps.has_col16_hcmix = has(Tiled64Kernel::ColM1_16Hcmix);
    caps.has_bm64[0] = has(Tiled64Kernel::PrefillInt8Bm64Bf16);
    caps.has_bm64[1] = has(Tiled64Kernel::PrefillInt8Bm64SiluDiv4);
    caps.has_bm64[2] = has(Tiled64Kernel::PrefillInt8Bm64Swiglu);
    caps.has_bm64[3] = has(Tiled64Kernel::PrefillInt8Bm64Hcmix);
    caps.has_bm64[4] = has(Tiled64Kernel::PrefillInt8Bm64Bias);
    caps.has_bm64[5] = has(Tiled64Kernel::PrefillInt8Bm64BiasGelu);
    caps.has_bm64_lora = has(Tiled64Kernel::PrefillInt8Bm64LoraBf16);
    caps.has_bm64_lora_gelu = has(Tiled64Kernel::PrefillInt8Bm64LoraGeluBf16);
    caps.has_bm64_gelu_i8out = has(Tiled64Kernel::PrefillInt8Bm64GeluI8OutBf16);
    caps.has_bm64_lora_gelu_i8out =
        has(Tiled64Kernel::PrefillInt8Bm64LoraGeluI8OutBf16);
    caps.has_bm64_swiglu_i8out =
        has(Tiled64Kernel::PrefillInt8Bm64SwigluI8OutBf16);

    const bool has_nax_m16 = has(Tiled64Kernel::MatNaxM16Bf16);
    const bool has_nax_prefill = has(Tiled64Kernel::PrefillInt8Bf16);
    caps.nax_capable = metal::is_nax_available() &&
        d.get_architecture_gen() >= 17 &&
        metal_helpers::supports_apple10_cached(d) &&
        has_nax_m16 && has_nax_prefill;

    const bool has_universal_bias =
        has(Tiled64Kernel::ColM1Bf16) &&
        has(Tiled64Kernel::ColM1Bias) &&
        has(Tiled64Kernel::ColM1BiasGelu) &&
        has(Tiled64Kernel::ColM1_16Bf16) &&
        has(Tiled64Kernel::ColM1_16Bias) &&
        has(Tiled64Kernel::ColM1_16BiasGelu) &&
        has(Tiled64Kernel::ColM2Bf16) &&
        has(Tiled64Kernel::ColM2Bias) &&
        has(Tiled64Kernel::ColM2BiasGelu) &&
        has(Tiled64Kernel::MatSimdBf16) &&
        has(Tiled64Kernel::MatSimdBias) &&
        has(Tiled64Kernel::MatSimdBiasGelu) &&
        caps.has_split_reduce;

    const bool has_nax_mat_bias =
        has(Tiled64Kernel::MatNaxM16Bf16) &&
        has(Tiled64Kernel::MatNaxM16Bias) &&
        has(Tiled64Kernel::MatNaxM16BiasGelu) &&
        has(Tiled64Kernel::MatNaxM24Bf16) &&
        has(Tiled64Kernel::MatNaxM24Bias) &&
        has(Tiled64Kernel::MatNaxM24BiasGelu) &&
        has(Tiled64Kernel::MatNaxM32Bf16) &&
        has(Tiled64Kernel::MatNaxM32Bias) &&
        has(Tiled64Kernel::MatNaxM32BiasGelu) &&
        has(Tiled64Kernel::MatNaxM48Bf16) &&
        has(Tiled64Kernel::MatNaxM48Bias) &&
        has(Tiled64Kernel::MatNaxM48BiasGelu) &&
        has(Tiled64Kernel::MatNaxM64Bf16) &&
        has(Tiled64Kernel::MatNaxM64Bias) &&
        has(Tiled64Kernel::MatNaxM64BiasGelu);

    caps.has_prefill_bias =
        has(Tiled64Kernel::PrefillInt8Bf16) &&
        has(Tiled64Kernel::PrefillInt8Bias) &&
        has(Tiled64Kernel::PrefillInt8BiasGelu);

    caps.has_bias_epilogues = has_universal_bias &&
        (!caps.nax_capable ||
         (caps.has_quantize && has_nax_mat_bias && caps.has_prefill_bias));

    cached_caps = caps;
    cached_dev = raw;
  }
  tl_caps = cached_caps;
  tl_dev = raw;
  return tl_caps;
}

struct Tiled64PipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  uint32_t max_tg_threads = 0u;
};

enum class PipeCheck : uint8_t { Unknown = 0, Ready = 1, Failed = 2 };

struct Tiled64PipeCheckEntry {
  PipeCheck state = PipeCheck::Unknown;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  size_t static_tg_mem = 0u;
  size_t max_tg_mem = 0u;
};

bool tiled64_pipeline_ready(
    metal::Device& d,
    Tiled64Kernel k,
    size_t min_threads,
    bool require_simd32 = true) {
  static constexpr size_t kCount = static_cast<size_t>(Tiled64Kernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local const void* cached_lib = nullptr;
  thread_local std::array<Tiled64PipeCheckEntry, kCount> cache{};

  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cur_dev == nullptr) {
    return false;
  }
  MTL::Library* lib = nullptr;
  try {
    lib = fast::paged::get_paged_attn_library(d);
  } catch (...) {
    return false;
  }
  if (lib == nullptr) {
    return false;
  }
  const void* cur_lib = static_cast<const void*>(lib);
  if (cached_dev != cur_dev || cached_lib != cur_lib) {
    cache = {};
    cached_dev = cur_dev;
    cached_lib = cur_lib;
  }

  auto& entry = cache[static_cast<size_t>(k)];
  if (entry.state == PipeCheck::Unknown) {
    MTL::ComputePipelineState* pipe = nullptr;
    try {
      pipe = fast::paged::get_prebuilt_kernel(
          d, "qwen4_tiled64", "tiled64", tiled64_kernel_symbol(k));
    } catch (...) {
      pipe = nullptr;
    }
    if (pipe != nullptr) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
      entry.simd_width = static_cast<uint32_t>(pipe->threadExecutionWidth());
      entry.static_tg_mem =
          static_cast<size_t>(pipe->staticThreadgroupMemoryLength());
      entry.max_tg_mem =
          static_cast<size_t>(d.mtl_device()->maxThreadgroupMemoryLength());
      entry.state = PipeCheck::Ready;
    } else {
      entry.state = PipeCheck::Failed;
    }
  }
  if (entry.state != PipeCheck::Ready) {
    return false;
  }
  if (static_cast<size_t>(entry.max_tg_threads) < min_threads) {
    return false;
  }
  if (require_simd32 && entry.simd_width != 32u) {
    return false;
  }
  if (entry.static_tg_mem > entry.max_tg_mem) {
    return false;
  }
  return true;
}

constexpr Tiled64Kernel prefill_int8_kernel_for(int epilogue, bool bm64) {
  if (bm64) {
    switch (epilogue) {
      case 1: return Tiled64Kernel::PrefillInt8Bm64SiluDiv4;
      case 2: return Tiled64Kernel::PrefillInt8Bm64Swiglu;
      case 3: return Tiled64Kernel::PrefillInt8Bm64Hcmix;
      case 4: return Tiled64Kernel::PrefillInt8Bm64Bias;
      case 5: return Tiled64Kernel::PrefillInt8Bm64BiasGelu;
      default: return Tiled64Kernel::PrefillInt8Bm64Bf16;
    }
  }
  switch (epilogue) {
    case 1: return Tiled64Kernel::PrefillInt8SiluDiv4;
    case 2: return Tiled64Kernel::PrefillInt8Swiglu;
    case 3: return Tiled64Kernel::PrefillInt8Hcmix;
    case 4: return Tiled64Kernel::PrefillInt8Bias;
    case 5: return Tiled64Kernel::PrefillInt8BiasGelu;
    default: return Tiled64Kernel::PrefillInt8Bf16;
  }
}

const Tiled64PipeEntry& get_cached_pipe(metal::Device& d, Tiled64Kernel k) {
  static constexpr size_t kCount = static_cast<size_t>(Tiled64Kernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<Tiled64PipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (!entry.pipe) {
    auto* pipe = fast::paged::get_prebuilt_kernel(
        d, "qwen4_tiled64", "tiled64", tiled64_kernel_symbol(k));
    entry.pipe = pipe;
    entry.max_tg_threads =
        static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
  }
  return entry;
}

inline uint32_t dynamic_gpu_cores() {
  const int c = mlx_gpu_core_count();
  return c > 0 ? static_cast<uint32_t>(c) : 8u;
}

inline MTL::ComputePipelineState* get_pipe_require_threads(
    metal::Device& d,
    Tiled64Kernel k,
    uint32_t desired) {
  const auto& entry = get_cached_pipe(d, k);
  if (entry.max_tg_threads < desired) {
    throw std::runtime_error(
        std::string("qwen4_tiled64: pipeline maxTotalThreadsPerThreadgroup < ") +
        std::to_string(desired) + " for " + tiled64_kernel_symbol(k));
  }
  return entry.pipe;
}

inline const array& ensure_aligned_ref(
    const array& input,
    std::optional<array>& copy_slot,
    const Stream& s,
    metal::CommandEncoder& enc) {
  if (metal_helpers::is_aligned_contiguous(input)) {
    return input;
  }
  copy_slot.emplace(metal_helpers::ensure_aligned_contiguous(input, s, enc));
  return *copy_slot;
}

// Zero-copy row-strided view for LoRA `h` (`[..., R]` sliced e.g. from `[B, S, 3*R]`).
// Checks `try_row_strided_view` first and also collapses leading batch dims when
// all `M` rows share a uniform aligned inter-row stride <= INT32_MAX; otherwise
// falls back to `ensure_aligned_contiguous`.
inline const array& ensure_lora_h_row_strided_ref(
    const array& input,
    size_t rows,
    size_t row_elems,
    size_t align_bytes,
    std::optional<array>& copy_slot,
    const Stream& s,
    metal::CommandEncoder& enc,
    uint32_t& out_row_stride) {
  constexpr uint32_t kMaxStride =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  uint32_t stride = 0u;
  if (metal_helpers::try_row_strided_view(
          input, rows, row_elems, align_bytes, stride) &&
      stride <= kMaxStride) {
    out_row_stride = stride;
    return input;
  }

  const size_t align = align_bytes == 0u ? 1u : align_bytes;
  if (input.ndim() >= 3 && rows > 1u && row_elems > 0u &&
      input.size() == rows * row_elems &&
      input.offset() >= 0 &&
      (static_cast<size_t>(input.offset()) % align) == 0u &&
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

  copy_slot.emplace(metal_helpers::ensure_aligned_contiguous(input, s, enc));
  out_row_stride = static_cast<uint32_t>(row_elems);
  return *copy_slot;
}

inline bool parse_tiled64_out_shape(
    int32_t orig_m,
    int32_t n,
    int32_t out_ndim,
    const int32_t* out_shape,
    Shape& result) {
  if (out_shape != nullptr) {
    if (out_ndim < 2 || out_ndim > 8 || out_shape[out_ndim - 1] != n) {
      return false;
    }
    uint64_t leading = 1u;
    for (int32_t i = 0; i < out_ndim - 1; ++i) {
      if (out_shape[i] < 1) {
        return false;
      }
      const uint64_t dim = static_cast<uint64_t>(out_shape[i]);
      if (leading > static_cast<uint64_t>(orig_m) / dim) {
        return false;
      }
      leading *= dim;
    }
    if (leading != static_cast<uint64_t>(orig_m)) {
      return false;
    }
    result.clear();
    result.reserve(static_cast<size_t>(out_ndim));
    for (int32_t i = 0; i < out_ndim; ++i) {
      result.push_back(static_cast<ShapeElem>(out_shape[i]));
    }
    return true;
  }
  if (out_ndim == 2) {
    result = Shape{static_cast<ShapeElem>(orig_m), static_cast<ShapeElem>(n)};
    return true;
  }
  if (out_ndim == 3) {
    result = Shape{
        static_cast<ShapeElem>(1),
        static_cast<ShapeElem>(orig_m),
        static_cast<ShapeElem>(n)};
    return true;
  }
  return false;
}

inline bool valid_tiled64_lora_pair(
    const array& lora_h,
    const array& lora_up,
    int32_t orig_m,
    int32_t n,
    uint32_t& out_r) {
  if (lora_h.dtype() != bfloat16 || lora_up.dtype() != bfloat16 ||
      lora_h.ndim() < 2 || lora_up.ndim() != 2) {
    return false;
  }
  const int64_t r = lora_h.shape(-1);
  if (r < 16 ||
      r > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      lora_up.shape(0) != static_cast<int64_t>(n) ||
      lora_up.shape(1) != r) {
    return false;
  }
  if (lora_h.size() !=
      static_cast<size_t>(orig_m) * static_cast<size_t>(r)) {
    return false;
  }
  out_r = static_cast<uint32_t>(r);
  return true;
}

inline array make_temp_array(
    metal::CommandEncoder& enc,
    Shape shape,
    Dtype dtype) {
  array tmp(std::move(shape), dtype, nullptr, {});
  tmp.set_data(allocator::malloc(tmp.nbytes()));
  enc.add_temporary(tmp);
  return tmp;
}

inline bool can_donate_buffer(
    const array& src,
    const array& dst,
    std::initializer_list<const array*> others) {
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
  const void* src_ptr = src.buffer().ptr();
  if (!src_ptr) {
    return false;
  }
  for (const array* other : others) {
    if (other != nullptr && other->buffer().ptr() == src_ptr) {
      return false;
    }
  }
  return true;
}

inline bool nax_hw_capable(metal::Device& d) {
  return get_tiled64_caps(d).nax_capable;
}

inline bool nax_hw_supported(metal::Device& d) {
  return !force_non_nax_env() && nax_hw_capable(d);
}

// Splash `kColumnLaw` for Q8_0 (bits16 = 136 = 8.5 bits/weight):
// splits K only while grid * splits * 136 < 72 * cores, keeping >= 512 inputs/partition
// (16 groups of 32 = 2 groups per simdgroup) and at most 8 splits.
inline uint32_t choose_tiled64_splits(
    uint32_t n,
    uint32_t k,
    uint32_t cores,
    uint32_t row_groups) {
  constexpr uint32_t kQ8Bits16 = 136u;
  constexpr uint32_t kBits16PerCore = 72u;
  constexpr uint32_t kMinPartitionInputs = 512u;
  constexpr uint32_t kMaxSplits = 8u;
  const uint64_t grid = uint64_t(n / 32u) * uint64_t(std::max(1u, row_groups));
  uint32_t splits = 1u;
  while (splits < kMaxSplits &&
         grid * splits * kQ8Bits16 < uint64_t(kBits16PerCore) * cores &&
         k / (2u * splits) >= kMinPartitionInputs &&
         (k / 32u) % (2u * splits) == 0u) {
    splits *= 2u;
  }
  return splits;
}

inline bool valid_tiled64_planes(
    const array& plane0,
    const array& meta,
    uint32_t& out_n,
    uint32_t& out_k) {
  if (plane0.ndim() != 4 || plane0.dtype() != uint8 ||
      meta.ndim() != 3 || meta.dtype() != float16) {
    return false;
  }
  const int n_tiles = plane0.shape(0);
  const int groups = plane0.shape(1);
  if (n_tiles < 1 || groups < 2 || (groups % 2) != 0 ||
      plane0.shape(2) != 64 || plane0.shape(3) != 32) {
    return false;
  }
  if (meta.shape(0) != n_tiles || meta.shape(1) != groups ||
      meta.shape(2) != 64) {
    return false;
  }
  out_n = static_cast<uint32_t>(n_tiles) * 64u;
  out_k = static_cast<uint32_t>(groups) * 32u;
  return true;
}

// Zero-size shared-buffer alias preserving `arr.offset()` verbatim, Metal
// residency, intra-encoder RAW/WAR/WAW barriers, cross-CB fences, tracing,
// and debug-graph verification while charging 0 to
// `CommandEncoder::buffer_sizes_` (avoids per-tensor `"size"` CB splits during
// model-load Q8 -> Tiled64 repacking).
inline array zero_budget_alias(const array& arr) {
  array view(Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, Strides{1}, arr.flags(), /*data_size=*/0,
                          /*offset=*/0);
  return view;
}

// ============================================================================
// 1. Qwen4RepackQ8ToTiled64 (row-major q8_symmetric_128 -> Splash Tiled64)
// ============================================================================
class Qwen4RepackQ8ToTiled64 final : public fast::Custom {
 public:
  explicit Qwen4RepackQ8ToTiled64(Stream stream)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("Qwen4RepackQ8ToTiled64 has no fallback");
        }) {}

  DEFINE_NAME(Qwen4RepackQ8ToTiled64)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int n = inputs[0].shape(0);
    const int k = inputs[0].shape(1) * 4;
    const int n_tiles = n / 64;
    const int groups = k / 32;
    return {Shape{n_tiles, groups, 64, 32}, Shape{n_tiles, groups, 64}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4RepackQ8ToTiled64 requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const array w = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array scales =
        metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);

    const uint32_t N = static_cast<uint32_t>(w.shape(0));
    const uint32_t K = static_cast<uint32_t>(w.shape(1)) * 4u;
    const uint32_t G = K / 32u;

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));

    Qwen4Tiled64RepackParams rp{N, K, G, 0u};
    auto* pipe = get_pipe_require_threads(d, Tiled64Kernel::Repack, 256u);

    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(zero_budget_alias(w), 0);
    enc.set_input_array(zero_budget_alias(scales), 1);
    array out0_view = zero_budget_alias(outputs[0]);
    array out1_view = zero_budget_alias(outputs[1]);
    enc.set_output_array(out0_view, 2);
    enc.set_output_array(out1_view, 3);
    enc.set_bytes(rp, 4);
    enc.dispatch_threadgroups(
        MTL::Size(N / 64u, (G + 3u) / 4u, 1u), MTL::Size(256u, 1u, 1u));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4RepackQ8ToTiled64 is inference-only");
  }
};

// ============================================================================
// 2. Qwen4Tiled64Int8Quantize (per-64 symmetric INT8 activation quantizer)
// ============================================================================
class Qwen4Tiled64Int8Quantize final : public fast::Custom {
 public:
  explicit Qwen4Tiled64Int8Quantize(Stream stream)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("Qwen4Tiled64Int8Quantize has no fallback");
        }) {}

  DEFINE_NAME(Qwen4Tiled64Int8Quantize)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int k = inputs[0].shape(-1);
    const int m = static_cast<int>(inputs[0].size() / k);
    const int m_pad = ((m + 31) / 32) * 32;
    return {Shape{m_pad, k}, Shape{k / 64, m_pad}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4Tiled64Int8Quantize requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const array x = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const uint32_t K = static_cast<uint32_t>(x.shape(-1));
    const uint32_t M = static_cast<uint32_t>(x.size() / K);
    const uint32_t M_pad = ((M + 31u) / 32u) * 32u;

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));

    Qwen4Tiled64QuantParams qp{M, M_pad, K, 0u};
    auto* pipe = get_pipe_require_threads(d, Tiled64Kernel::Int8Quantize, 128u);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(qp, 3);
    enc.dispatch_threadgroups(
        MTL::Size(((K / 64u) + 7u) / 8u, M_pad / 4u, 1u),
        MTL::Size(32u, 4u, 1u));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4Tiled64Int8Quantize is inference-only");
  }
};

// ============================================================================
// 3. Qwen4Tiled64Q8Linear (Unified Prefill + Decode + hc_up+hc_mix)
// ============================================================================
class Qwen4Tiled64Q8Linear final : public UnaryPrimitive {
 public:
  Qwen4Tiled64Q8Linear(
      Stream stream,
      bool prequantized,
      uint32_t rows,
      int epilogue,
      int out_ndim,
      bool allow_int8_act = true)
      : UnaryPrimitive(stream),
        prequantized_(prequantized),
        rows_(rows),
        epilogue_(epilogue),
        out_ndim_(out_ndim),
        allow_nax_(!force_non_nax_env()),
        allow_int8_act_(
            allow_int8_act && (int8_act_env_mode() != Int8ActMode::Off)) {}

  DEFINE_NAME(Qwen4Tiled64Q8Linear)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const Qwen4Tiled64Q8Linear&>(other);
    return prequantized_ == o.prequantized_ && rows_ == o.rows_ &&
        epilogue_ == o.epilogue_ && out_ndim_ == o.out_ndim_ &&
        allow_nax_ == o.allow_nax_ && allow_int8_act_ == o.allow_int8_act_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (prequantized_) {
      const int n = inputs[2].shape(0) * 64;
      const int out_n = (epilogue_ == 3) ? (n / 4) : n;
      if (out_ndim_ == 3) {
        return {Shape{1, static_cast<int>(rows_), out_n}};
      }
      return {Shape{static_cast<int>(rows_), out_n}};
    }
    auto shape = inputs[0].shape();
    const int n = inputs[1].shape(0) * 64;
    shape.back() = (epilogue_ == 3) ? (n / 4) : n;
    return {std::move(shape)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4Tiled64Q8Linear requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const bool has_aux =
        (epilogue_ == 2 || epilogue_ == 3 || epilogue_ == 4 || epilogue_ == 5);
    const uint32_t dummy_u32 = 0u;

    // ------------------------------------------------------------------------
    // Pre-quantized INT8 Prefill Path (`mlx_qwen4_tiled64_q8_prefill_int8`)
    // ------------------------------------------------------------------------
    if (prequantized_) {
      std::optional<array> c0, c1, c2, c3, c4;
      const array& xq = ensure_aligned_ref(inputs[0], c0, s, enc);
      const array& x_sa = ensure_aligned_ref(inputs[1], c1, s, enc);
      const array& plane0 = ensure_aligned_ref(inputs[2], c2, s, enc);
      const array& meta = ensure_aligned_ref(inputs[3], c3, s, enc);
      const array* aux_ptr =
          has_aux ? &ensure_aligned_ref(inputs[4], c4, s, enc) : nullptr;

      const uint32_t M = rows_;
      const uint32_t M_pad = static_cast<uint32_t>(xq.shape(0));
      const uint32_t K = static_cast<uint32_t>(xq.shape(1));
      const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;
      if (epilogue_ == 2 && aux_ptr != nullptr && !c4.has_value() &&
          out.size() > 0 &&
          can_donate_buffer(*aux_ptr, out, {&xq, &x_sa, &plane0, &meta})) {
        out.copy_shared_buffer(*aux_ptr);
      } else {
        out.set_data(allocator::malloc(out.nbytes()));
      }

      dispatch_prefill_int8(
          d, enc, xq, x_sa, plane0, meta, aux_ptr, out, M, M_pad, N, K);
      return;
    }

    // ------------------------------------------------------------------------
    // Unified BF16 Path (`mlx_qwen4_tiled64_q8_linear`):
    //   M = 1..=2       -> Splash Column Kernel (all Macs, pure SIMD)
    //   M > 64 (NAX)    -> Quantize + Splash INT8 Prefill GEMM (if INT8 enabled)
    //   M >= 3 (NAX)    -> Splash Register-Dequant Matrix Tile (0 barriers in K)
    //   M >= 3 (nonNAX) -> Universal SIMD Tiled Kernel
    // ------------------------------------------------------------------------
    std::optional<array> c0, c1, c2, c3;
    const array& x = ensure_aligned_ref(inputs[0], c0, s, enc);
    const array& plane0 = ensure_aligned_ref(inputs[1], c1, s, enc);
    const array& meta = ensure_aligned_ref(inputs[2], c2, s, enc);
    const array* aux_ptr =
        has_aux ? &ensure_aligned_ref(inputs[3], c3, s, enc) : nullptr;

    const uint32_t K = static_cast<uint32_t>(x.shape(-1));
    const uint32_t M = static_cast<uint32_t>(x.size() / K);
    const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;
    if (epilogue_ == 2 && aux_ptr != nullptr && !c3.has_value() &&
        out.size() > 0 &&
        can_donate_buffer(*aux_ptr, out, {&x, &plane0, &meta})) {
      out.copy_shared_buffer(*aux_ptr);
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }

    const auto& caps = get_tiled64_caps(d);
    const bool nax_ok = allow_nax_ && caps.nax_capable;
    const uint32_t cores = dynamic_gpu_cores();

    // Regime 1: M = 1..=2 (Splash Column Kernel, universal across M1-M5+)
    if (M <= 2u) {
      const bool is_m2 = (M == 2u);
      if (epilogue_ == 3) {
        const uint32_t H = N / 4u;
        const bool use_col16 =
            !is_m2 && H <= 2048u && (H % 16u) == 0u && caps.has_col16_hcmix;
        const Tiled64Kernel kk = use_col16
            ? Tiled64Kernel::ColM1_16Hcmix
            : (is_m2 ? Tiled64Kernel::ColM2Hcmix : Tiled64Kernel::ColM1Hcmix);
        const uint32_t tg_threads = use_col16 ? 128u : 256u;
        auto* pipe = get_pipe_require_threads(d, kk, tg_threads);
        Qwen4Tiled64LinearParams lp{M, 0u, N, K, 1u, 3u, 0u, 0u};
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array(zero_budget_alias(plane0), 1);
        enc.set_input_array(zero_budget_alias(meta), 2);
        enc.set_input_array(*aux_ptr, 3);
        enc.set_output_array(out, 4);
        enc.set_bytes(lp, 5);
        enc.dispatch_threadgroups(
            MTL::Size(use_col16 ? (H / 16u) : (H / 32u), 1u, 1u),
            MTL::Size(tg_threads, 1u, 1u));
        return;
      }

      const uint32_t splits = choose_tiled64_splits(N, K, cores, 1u);
      Qwen4Tiled64LinearParams lp{
          M, 0u, N, K, splits, static_cast<uint32_t>(epilogue_), 0u, 0u};
      if (splits == 1u) {
        const bool use_col16 =
            !is_m2 && N <= 2048u && (N % 16u) == 0u && caps.has_col16_bf16;
        const Tiled64Kernel kk = use_col16
            ? col16_m1_kernel(epilogue_)
            : col_kernel(is_m2, epilogue_);
        const uint32_t tg_threads = use_col16 ? 128u : 256u;
        auto* pipe = get_pipe_require_threads(d, kk, tg_threads);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array(zero_budget_alias(plane0), 1);
        enc.set_input_array(zero_budget_alias(meta), 2);
        bind_aux(enc, aux_ptr, 3);
        enc.set_output_array(out, 4);
        enc.set_bytes(dummy_u32, 5);
        enc.set_bytes(lp, 6);
        enc.dispatch_threadgroups(
            MTL::Size(use_col16 ? (N / 16u) : (N / 32u), 1u, 1u),
            MTL::Size(tg_threads, 1u, 1u));
      } else {
        array partials = make_temp_array(
            enc,
            Shape{static_cast<int>(splits), static_cast<int>(M), static_cast<int>(N)},
            float32);
        auto* pipe = get_pipe_require_threads(d, col_kernel(is_m2, 0), 256u);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array(zero_budget_alias(plane0), 1);
        enc.set_input_array(zero_budget_alias(meta), 2);
        enc.set_bytes(dummy_u32, 3);
        enc.set_bytes(dummy_u32, 4);
        enc.set_output_array(partials, 5);
        enc.set_bytes(lp, 6);
        enc.dispatch_threadgroups(
            MTL::Size(N / 32u, splits, 1u), MTL::Size(256u, 1u, 1u));

        dispatch_split_reduce(d, enc, partials, aux_ptr, out, lp);
      }
      return;
    }

    // Regime 3: M > 64 on NAX (INT8-act prefill, unless disabled by Plan, env, or pipeline readiness)
    if (M > 64u && nax_ok && allow_int8_act_) {
      const uint32_t ei = (epilogue_ >= 0 && epilogue_ <= 5)
          ? static_cast<uint32_t>(epilogue_)
          : 0u;
      const bool bm64_ready = (M >= 64u) && caps.has_bm64[ei] &&
          tiled64_pipeline_ready(
              d, prefill_int8_kernel(epilogue_, true), 128u);
      const bool bm32_ready = !bm64_ready &&
          tiled64_pipeline_ready(
              d, prefill_int8_kernel(epilogue_, false), 64u);
      if ((bm64_ready || bm32_ready) &&
          tiled64_pipeline_ready(d, Tiled64Kernel::Int8Quantize, 128u)) {
        const uint32_t M_pad = ((M + 31u) / 32u) * 32u;
        array xq = make_temp_array(
            enc, Shape{static_cast<int>(M_pad), static_cast<int>(K)}, int8);
        array x_sa = make_temp_array(
            enc,
            Shape{static_cast<int>(K / 64u), static_cast<int>(M_pad)},
            float32);

        Qwen4Tiled64QuantParams qp{M, M_pad, K, 0u};
        auto* q_pipe =
            get_pipe_require_threads(d, Tiled64Kernel::Int8Quantize, 128u);
        enc.set_compute_pipeline_state(q_pipe);
        enc.set_input_array(x, 0);
        enc.set_output_array(xq, 1);
        enc.set_output_array(x_sa, 2);
        enc.set_bytes(qp, 3);
        enc.dispatch_threadgroups(
            MTL::Size(((K / 64u) + 7u) / 8u, M_pad / 4u, 1u),
            MTL::Size(32u, 4u, 1u));

        dispatch_prefill_int8(
            d, enc, xq, x_sa, plane0, meta, aux_ptr, out, M, M_pad, N, K);
        return;
      }
    }

    // Regime 2A: M >= 3 on NAX (Splash Register-Dequant Matrix Tile, 0 barriers in K)
    if (nax_ok) {
      // Epilogue 3 (`hcmix`, ~2 MB weights -> 100% L2 hit) ALWAYS tiles along `grid.z`
      // with `row_bucket = 16` (`MatNaxM16Hcmix`) so every tile hits the 1-barrier,
      // zero-`mix_tg` `hcmix_fast_impl<16/8>` path instead of the 16-barrier sequential loop.
      // Regular projections at `M = 17..=24` use `MatNaxM24` (16+8 fragments, 1 weight pass).
      const uint32_t row_bucket = (epilogue_ == 3) ? 16u
          : (M <= 16u)                             ? 16u
          : (M <= 24u)                             ? 24u
          : (M <= 32u)                             ? 32u
          : (M <= 48u)                             ? 48u
                                                   : 64u;
      const uint32_t row_groups = (M + row_bucket - 1u) / row_bucket;
      const uint32_t splits = (epilogue_ == 3)
          ? 1u
          : choose_tiled64_splits(N, K, cores, row_groups);
      Qwen4Tiled64LinearParams lp{
          M, 0u, N, K, splits, static_cast<uint32_t>(epilogue_), 0u, 0u};
      const uint32_t grid_x = (epilogue_ == 3) ? ((N / 4u) / 32u) : (N / 32u);

      if (splits == 1u) {
        auto* pipe = get_pipe_require_threads(
            d, mat_nax_kernel(row_bucket, epilogue_), 256u);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array(zero_budget_alias(plane0), 1);
        enc.set_input_array(zero_budget_alias(meta), 2);
        bind_aux(enc, aux_ptr, 3);
        enc.set_output_array(out, 4);
        enc.set_bytes(dummy_u32, 5);
        enc.set_bytes(lp, 6);
        enc.dispatch_threadgroups(
            MTL::Size(grid_x, 1u, row_groups), MTL::Size(256u, 1u, 1u));
      } else {
        array partials = make_temp_array(
            enc,
            Shape{static_cast<int>(splits), static_cast<int>(M), static_cast<int>(N)},
            float32);
        auto* pipe =
            get_pipe_require_threads(d, mat_nax_kernel(row_bucket, 0), 256u);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array(zero_budget_alias(plane0), 1);
        enc.set_input_array(zero_budget_alias(meta), 2);
        enc.set_bytes(dummy_u32, 3);
        enc.set_bytes(dummy_u32, 4);
        enc.set_output_array(partials, 5);
        enc.set_bytes(lp, 6);
        enc.dispatch_threadgroups(
            MTL::Size(grid_x, splits, row_groups), MTL::Size(256u, 1u, 1u));

        dispatch_split_reduce(d, enc, partials, aux_ptr, out, lp);
      }
      return;
    }

    // Regime 2B: Universal Non-NAX SIMD Tiled Fallback (Apple7-9, all M >= 3)
    const uint32_t row_groups = (M + 7u) / 8u;
    if (epilogue_ == 3) {
      const uint32_t H = N / 4u;
      auto* pipe =
          get_pipe_require_threads(d, Tiled64Kernel::MatSimdHcmix, 256u);
      Qwen4Tiled64LinearParams lp{M, 0u, N, K, 1u, 3u, 0u, 0u};
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(x, 0);
      enc.set_input_array(zero_budget_alias(plane0), 1);
      enc.set_input_array(zero_budget_alias(meta), 2);
      enc.set_input_array(*aux_ptr, 3);
      enc.set_output_array(out, 4);
      enc.set_bytes(lp, 5);
      enc.dispatch_threadgroups(
          MTL::Size(H / 32u, 1u, row_groups), MTL::Size(256u, 1u, 1u));
      return;
    }

    const uint32_t splits = choose_tiled64_splits(N, K, cores, row_groups);
    Qwen4Tiled64LinearParams lp{
        M, 0u, N, K, splits, static_cast<uint32_t>(epilogue_), 0u, 0u};
    if (splits == 1u) {
      auto* pipe = get_pipe_require_threads(d, mat_simd_kernel(epilogue_), 256u);
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(x, 0);
      enc.set_input_array(zero_budget_alias(plane0), 1);
      enc.set_input_array(zero_budget_alias(meta), 2);
      bind_aux(enc, aux_ptr, 3);
      enc.set_output_array(out, 4);
      enc.set_bytes(dummy_u32, 5);
      enc.set_bytes(lp, 6);
      enc.dispatch_threadgroups(
          MTL::Size(N / 32u, 1u, row_groups), MTL::Size(256u, 1u, 1u));
    } else {
      array partials = make_temp_array(
          enc,
          Shape{static_cast<int>(splits), static_cast<int>(M), static_cast<int>(N)},
          float32);
      auto* pipe = get_pipe_require_threads(d, Tiled64Kernel::MatSimdBf16, 256u);
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(x, 0);
      enc.set_input_array(zero_budget_alias(plane0), 1);
      enc.set_input_array(zero_budget_alias(meta), 2);
      enc.set_bytes(dummy_u32, 3);
      enc.set_bytes(dummy_u32, 4);
      enc.set_output_array(partials, 5);
      enc.set_bytes(lp, 6);
      enc.dispatch_threadgroups(
          MTL::Size(N / 32u, splits, row_groups), MTL::Size(256u, 1u, 1u));

      dispatch_split_reduce(d, enc, partials, aux_ptr, out, lp);
    }
  }

 private:
  static constexpr Tiled64Kernel col_kernel(bool is_m2, int epilogue) {
    if (is_m2) {
      switch (epilogue) {
        case 1: return Tiled64Kernel::ColM2SiluDiv4;
        case 2: return Tiled64Kernel::ColM2Swiglu;
        case 4: return Tiled64Kernel::ColM2Bias;
        case 5: return Tiled64Kernel::ColM2BiasGelu;
        default: return Tiled64Kernel::ColM2Bf16;
      }
    }
    switch (epilogue) {
      case 1: return Tiled64Kernel::ColM1SiluDiv4;
      case 2: return Tiled64Kernel::ColM1Swiglu;
      case 4: return Tiled64Kernel::ColM1Bias;
      case 5: return Tiled64Kernel::ColM1BiasGelu;
      default: return Tiled64Kernel::ColM1Bf16;
    }
  }

  static constexpr Tiled64Kernel col16_m1_kernel(int epilogue) {
    switch (epilogue) {
      case 1: return Tiled64Kernel::ColM1_16SiluDiv4;
      case 2: return Tiled64Kernel::ColM1_16Swiglu;
      case 4: return Tiled64Kernel::ColM1_16Bias;
      case 5: return Tiled64Kernel::ColM1_16BiasGelu;
      default: return Tiled64Kernel::ColM1_16Bf16;
    }
  }

  static constexpr Tiled64Kernel mat_simd_kernel(int epilogue) {
    switch (epilogue) {
      case 1: return Tiled64Kernel::MatSimdSiluDiv4;
      case 2: return Tiled64Kernel::MatSimdSwiglu;
      case 4: return Tiled64Kernel::MatSimdBias;
      case 5: return Tiled64Kernel::MatSimdBiasGelu;
      default: return Tiled64Kernel::MatSimdBf16;
    }
  }

  static constexpr Tiled64Kernel mat_nax_kernel(
      uint32_t row_bucket,
      int epilogue) {
    constexpr Tiled64Kernel kTable[5][6] = {
        {
            Tiled64Kernel::MatNaxM16Bf16,
            Tiled64Kernel::MatNaxM16SiluDiv4,
            Tiled64Kernel::MatNaxM16Swiglu,
            Tiled64Kernel::MatNaxM16Hcmix,
            Tiled64Kernel::MatNaxM16Bias,
            Tiled64Kernel::MatNaxM16BiasGelu,
        },
        {
            Tiled64Kernel::MatNaxM24Bf16,
            Tiled64Kernel::MatNaxM24SiluDiv4,
            Tiled64Kernel::MatNaxM24Swiglu,
            Tiled64Kernel::MatNaxM16Hcmix,
            Tiled64Kernel::MatNaxM24Bias,
            Tiled64Kernel::MatNaxM24BiasGelu,
        },
        {
            Tiled64Kernel::MatNaxM32Bf16,
            Tiled64Kernel::MatNaxM32SiluDiv4,
            Tiled64Kernel::MatNaxM32Swiglu,
            Tiled64Kernel::MatNaxM32Hcmix,
            Tiled64Kernel::MatNaxM32Bias,
            Tiled64Kernel::MatNaxM32BiasGelu,
        },
        {
            Tiled64Kernel::MatNaxM48Bf16,
            Tiled64Kernel::MatNaxM48SiluDiv4,
            Tiled64Kernel::MatNaxM48Swiglu,
            Tiled64Kernel::MatNaxM48Hcmix,
            Tiled64Kernel::MatNaxM48Bias,
            Tiled64Kernel::MatNaxM48BiasGelu,
        },
        {
            Tiled64Kernel::MatNaxM64Bf16,
            Tiled64Kernel::MatNaxM64SiluDiv4,
            Tiled64Kernel::MatNaxM64Swiglu,
            Tiled64Kernel::MatNaxM64Hcmix,
            Tiled64Kernel::MatNaxM64Bias,
            Tiled64Kernel::MatNaxM64BiasGelu,
        },
    };
    const uint32_t bi = (row_bucket <= 16u) ? 0u
        : (row_bucket <= 24u)               ? 1u
        : (row_bucket <= 32u)               ? 2u
        : (row_bucket <= 48u)               ? 3u
                                            : 4u;
    const uint32_t ei = (epilogue >= 0 && epilogue <= 5)
        ? static_cast<uint32_t>(epilogue)
        : 0u;
    return kTable[bi][ei];
  }

  static constexpr Tiled64Kernel prefill_int8_kernel(int epilogue, bool bm64) {
    return prefill_int8_kernel_for(epilogue, bm64);
  }

  void bind_aux(
      metal::CommandEncoder& enc,
      const array* aux_ptr,
      int slot) const {
    const uint32_t dummy_u32 = 0u;
    if (aux_ptr) {
      if (epilogue_ == 4 || epilogue_ == 5) {
        enc.set_input_array(zero_budget_alias(*aux_ptr), slot);
      } else {
        enc.set_input_array(*aux_ptr, slot);
      }
    } else {
      enc.set_bytes(dummy_u32, slot);
    }
  }

  void dispatch_split_reduce(
      metal::Device& d,
      metal::CommandEncoder& enc,
      const array& partials,
      const array* aux_ptr,
      array& out,
      const Qwen4Tiled64LinearParams& lp) const {
    auto* r_pipe = get_pipe_require_threads(d, Tiled64Kernel::SplitReduce, 256u);
    enc.set_compute_pipeline_state(r_pipe);
    enc.set_input_array(partials, 0);
    bind_aux(enc, aux_ptr, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(lp, 3);
    const uint64_t total = uint64_t(lp.M) * uint64_t(lp.N);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>((total + 255ull) / 256ull), 1u, 1u),
        MTL::Size(256u, 1u, 1u));
  }

  void dispatch_prefill_int8(
      metal::Device& d,
      metal::CommandEncoder& enc,
      const array& xq,
      const array& x_sa,
      const array& plane0,
      const array& meta,
      const array* aux_ptr,
      array& out,
      uint32_t M,
      uint32_t M_pad,
      uint32_t N,
      uint32_t K) const {
    const uint32_t ei = (epilogue_ >= 0 && epilogue_ <= 5)
        ? static_cast<uint32_t>(epilogue_)
        : 0u;
    const bool use_bm64 = (M >= 64u) && get_tiled64_caps(d).has_bm64[ei] &&
        tiled64_pipeline_ready(d, prefill_int8_kernel(epilogue_, true), 128u);
    const Tiled64Kernel kk = prefill_int8_kernel(epilogue_, use_bm64);
    const uint32_t tg_threads = use_bm64 ? 128u : 64u;
    const uint32_t bm = use_bm64 ? 64u : 32u;
    const uint32_t kWalk = use_bm64 ? 32u : 16u;

    auto* g_pipe = get_pipe_require_threads(d, kk, tg_threads);

    Qwen4Tiled64LinearParams lp{
        M, M_pad, N, K, 1u, static_cast<uint32_t>(epilogue_), 0u, 0u};
    const uint32_t out_cols = (epilogue_ == 3) ? (N / 4u) : N;
    const uint32_t col_tiles = out_cols / 64u;
    const uint32_t row_tiles = (M + bm - 1u) / bm;
    const uint32_t total_tiles = col_tiles * row_tiles;
    const uint32_t grid_y = (total_tiles + kWalk - 1u) / kWalk;

    enc.set_compute_pipeline_state(g_pipe);
    enc.set_input_array(xq, 0);
    enc.set_input_array(x_sa, 1);
    enc.set_input_array(zero_budget_alias(plane0), 2);
    enc.set_input_array(zero_budget_alias(meta), 3);
    enc.set_output_array(out, 4);
    bind_aux(enc, aux_ptr, 5);
    enc.set_bytes(lp, 6);
    enc.dispatch_threadgroups(
        MTL::Size(kWalk, grid_y, 1u), MTL::Size(tg_threads, 1u, 1u));
  }

  bool prequantized_;
  uint32_t rows_;
  int epilogue_;
  int out_ndim_;
  bool allow_nax_;
  bool allow_int8_act_;
};

// ============================================================================
// 4. Qwen4Tiled64Q8PrefillInt8Lora (BM=64 INT8 Prefill + Fused LoRA Up)
// ============================================================================
class Qwen4Tiled64Q8PrefillInt8Lora final : public UnaryPrimitive {
 public:
  Qwen4Tiled64Q8PrefillInt8Lora(
      Stream stream,
      uint32_t rows,
      Shape out_shape,
      bool has_bias,
      bool apply_gelu)
      : UnaryPrimitive(stream),
        rows_(rows),
        out_shape_(std::move(out_shape)),
        has_bias_(has_bias),
        apply_gelu_(apply_gelu) {}

  DEFINE_NAME(Qwen4Tiled64Q8PrefillInt8Lora)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const Qwen4Tiled64Q8PrefillInt8Lora&>(other);
    return rows_ == o.rows_ && out_shape_ == o.out_shape_ &&
        has_bias_ == o.has_bias_ && apply_gelu_ == o.apply_gelu_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {out_shape_};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4Tiled64Q8PrefillInt8Lora requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::optional<array> c0, c1, c2, c3, c_h, c_up, c_b;
    const array& xq = ensure_aligned_ref(inputs[0], c0, s, enc);
    const array& x_sa = ensure_aligned_ref(inputs[1], c1, s, enc);
    const array& plane0 = ensure_aligned_ref(inputs[2], c2, s, enc);
    const array& meta = ensure_aligned_ref(inputs[3], c3, s, enc);

    const uint32_t M = rows_;
    const uint32_t M_pad = static_cast<uint32_t>(xq.shape(0));
    const uint32_t K = static_cast<uint32_t>(xq.shape(1));
    const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;
    const uint32_t R = static_cast<uint32_t>(inputs[4].shape(-1));

    uint32_t h_stride = R;
    const array& lora_h = ensure_lora_h_row_strided_ref(
        inputs[4], M, R, /*align_bytes=*/16u, c_h, s, enc, h_stride);
    const array& lora_up = ensure_aligned_ref(inputs[5], c_up, s, enc);
    const array* bias_ptr =
        has_bias_ ? &ensure_aligned_ref(inputs[6], c_b, s, enc) : nullptr;

    out.set_data(allocator::malloc(out.nbytes()));

    const Tiled64Kernel kk = apply_gelu_
        ? Tiled64Kernel::PrefillInt8Bm64LoraGeluBf16
        : Tiled64Kernel::PrefillInt8Bm64LoraBf16;
    auto* pipe = get_pipe_require_threads(d, kk, 128u);

    const uint32_t ep_flags =
        (apply_gelu_ ? QWEN4_TILED64_EP_BIAS_GELU_APPROX
                     : QWEN4_TILED64_EP_NONE) |
        (has_bias_ ? QWEN4_T64_FLAG_HAS_BIAS : 0u);
    Qwen4Tiled64LinearParams lp{M, M_pad, N, K, 1u, ep_flags, R, h_stride};

    const uint32_t col_tiles = N / 64u;
    const uint32_t row_tiles = (M + 63u) / 64u;
    const uint32_t total_tiles = col_tiles * row_tiles;
    const uint32_t grid_y = (total_tiles + 31u) / 32u;

    const uint32_t dummy_u32 = 0u;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(xq, 0);
    enc.set_input_array(x_sa, 1);
    enc.set_input_array(zero_budget_alias(plane0), 2);
    enc.set_input_array(zero_budget_alias(meta), 3);
    enc.set_output_array(out, 4);
    if (bias_ptr) {
      enc.set_input_array(zero_budget_alias(*bias_ptr), 5);
    } else {
      enc.set_bytes(dummy_u32, 5);
    }
    enc.set_bytes(lp, 6);
    enc.set_input_array(lora_h, 7);
    enc.set_input_array(zero_budget_alias(lora_up), 8);
    enc.dispatch_threadgroups(
        MTL::Size(32u, grid_y, 1u), MTL::Size(128u, 1u, 1u));
  }

 private:
  uint32_t rows_;
  Shape out_shape_;
  bool has_bias_;
  bool apply_gelu_;
};

// ============================================================================
// 5. Qwen4Tiled64Q8PrefillInt8GeluI8Out (BM=64 INT8 Prefill + GELU + i8out)
// ============================================================================
class Qwen4Tiled64Q8PrefillInt8GeluI8Out final : public fast::Custom {
 public:
  Qwen4Tiled64Q8PrefillInt8GeluI8Out(
      Stream stream,
      uint32_t rows,
      Shape y_shape,
      bool has_bias,
      bool has_lora,
      bool emit_bf16)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error(
              "Qwen4Tiled64Q8PrefillInt8GeluI8Out has no fallback");
        }),
        rows_(rows),
        y_shape_(std::move(y_shape)),
        has_bias_(has_bias),
        has_lora_(has_lora),
        emit_bf16_(emit_bf16) {}

  DEFINE_NAME(Qwen4Tiled64Q8PrefillInt8GeluI8Out)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o =
        static_cast<const Qwen4Tiled64Q8PrefillInt8GeluI8Out&>(other);
    return rows_ == o.rows_ && y_shape_ == o.y_shape_ &&
        has_bias_ == o.has_bias_ && has_lora_ == o.has_lora_ &&
        emit_bf16_ == o.emit_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int n = inputs[2].shape(0) * 64;
    const int out_m_pad = static_cast<int>(((rows_ + 31u) / 32u) * 32u);
    if (emit_bf16_) {
      return {y_shape_, Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}};
    }
    return {Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4Tiled64Q8PrefillInt8GeluI8Out requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::optional<array> c0, c1, c2, c3, c_b, c_h, c_up;
    const array& xq = ensure_aligned_ref(inputs[0], c0, s, enc);
    const array& x_sa = ensure_aligned_ref(inputs[1], c1, s, enc);
    const array& plane0 = ensure_aligned_ref(inputs[2], c2, s, enc);
    const array& meta = ensure_aligned_ref(inputs[3], c3, s, enc);

    const uint32_t M = rows_;
    const uint32_t M_pad = static_cast<uint32_t>(xq.shape(0));
    const uint32_t K = static_cast<uint32_t>(xq.shape(1));
    const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;

    size_t cursor = 4u;
    const array* bias_ptr = has_bias_
        ? &ensure_aligned_ref(inputs[cursor++], c_b, s, enc)
        : nullptr;
    const array* lora_h_ptr = nullptr;
    const array* lora_up_ptr = nullptr;
    uint32_t R = 0u;
    uint32_t h_stride = 0u;
    if (has_lora_) {
      const array& raw_h = inputs[cursor++];
      const array& raw_up = inputs[cursor++];
      R = static_cast<uint32_t>(raw_h.shape(-1));
      h_stride = R;
      lora_h_ptr = &ensure_lora_h_row_strided_ref(
          raw_h, M, R, /*align_bytes=*/16u, c_h, s, enc, h_stride);
      lora_up_ptr = &ensure_aligned_ref(raw_up, c_up, s, enc);
    }

    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }

    const Tiled64Kernel kk = has_lora_
        ? Tiled64Kernel::PrefillInt8Bm64LoraGeluI8OutBf16
        : Tiled64Kernel::PrefillInt8Bm64GeluI8OutBf16;
    auto* pipe = get_pipe_require_threads(d, kk, 128u);

    const uint32_t ep_flags = QWEN4_TILED64_EP_BIAS_GELU_APPROX |
        (has_bias_ ? QWEN4_T64_FLAG_HAS_BIAS : 0u) |
        (emit_bf16_ ? QWEN4_T64_FLAG_EMIT_BF16 : 0u);
    Qwen4Tiled64LinearParams lp{M, M_pad, N, K, 1u, ep_flags, R, h_stride};

    const uint32_t col_tiles = N / 64u;
    const uint32_t row_tiles = (M + 63u) / 64u;
    const uint32_t total_tiles = col_tiles * row_tiles;
    const uint32_t grid_y = (total_tiles + 31u) / 32u;

    const uint32_t dummy_u32 = 0u;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(xq, 0);
    enc.set_input_array(x_sa, 1);
    enc.set_input_array(zero_budget_alias(plane0), 2);
    enc.set_input_array(zero_budget_alias(meta), 3);
    if (emit_bf16_) {
      enc.set_output_array(outputs[0], 4);
    } else {
      enc.set_bytes(dummy_u32, 4);
    }
    if (bias_ptr) {
      enc.set_input_array(zero_budget_alias(*bias_ptr), 5);
    } else {
      enc.set_bytes(dummy_u32, 5);
    }
    enc.set_bytes(lp, 6);
    if (has_lora_) {
      enc.set_input_array(*lora_h_ptr, 7);
      enc.set_input_array(zero_budget_alias(*lora_up_ptr), 8);
    }
    const size_t xq_idx = emit_bf16_ ? 1u : 0u;
    enc.set_output_array(outputs[xq_idx], 9);
    enc.set_output_array(outputs[xq_idx + 1u], 10);
    enc.dispatch_threadgroups(
        MTL::Size(32u, grid_y, 1u), MTL::Size(128u, 1u, 1u));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4Tiled64Q8PrefillInt8GeluI8Out is inference-only");
  }

 private:
  uint32_t rows_;
  Shape y_shape_;
  bool has_bias_;
  bool has_lora_;
  bool emit_bf16_;
};

// ============================================================================
// 6. Qwen4Tiled64Q8PrefillInt8SwigluI8Out (BM=64 INT8 Prefill + SwiGLU + i8out)
// ============================================================================
class Qwen4Tiled64Q8PrefillInt8SwigluI8Out final : public fast::Custom {
 public:
  Qwen4Tiled64Q8PrefillInt8SwigluI8Out(
      Stream stream,
      uint32_t rows,
      Shape y_shape,
      bool emit_bf16)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error(
              "Qwen4Tiled64Q8PrefillInt8SwigluI8Out has no fallback");
        }),
        rows_(rows),
        y_shape_(std::move(y_shape)),
        emit_bf16_(emit_bf16) {}

  DEFINE_NAME(Qwen4Tiled64Q8PrefillInt8SwigluI8Out)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o =
        static_cast<const Qwen4Tiled64Q8PrefillInt8SwigluI8Out&>(other);
    return rows_ == o.rows_ && y_shape_ == o.y_shape_ &&
        emit_bf16_ == o.emit_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int n = inputs[2].shape(0) * 64;
    const int out_m_pad = static_cast<int>(((rows_ + 31u) / 32u) * 32u);
    if (emit_bf16_) {
      return {y_shape_, Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}};
    }
    return {Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4Tiled64Q8PrefillInt8SwigluI8Out requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    std::optional<array> c0, c1, c2, c3, c_g;
    const array& xq = ensure_aligned_ref(inputs[0], c0, s, enc);
    const array& x_sa = ensure_aligned_ref(inputs[1], c1, s, enc);
    const array& plane0 = ensure_aligned_ref(inputs[2], c2, s, enc);
    const array& meta = ensure_aligned_ref(inputs[3], c3, s, enc);
    const array& gate = ensure_aligned_ref(inputs[4], c_g, s, enc);

    const uint32_t M = rows_;
    const uint32_t M_pad = static_cast<uint32_t>(xq.shape(0));
    const uint32_t K = static_cast<uint32_t>(xq.shape(1));
    const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;

    for (auto& o : outputs) {
      o.set_data(allocator::malloc(o.nbytes()));
    }

    auto* pipe = get_pipe_require_threads(
        d, Tiled64Kernel::PrefillInt8Bm64SwigluI8OutBf16, 128u);

    const uint32_t ep_flags = QWEN4_TILED64_EP_SWIGLU |
        (emit_bf16_ ? QWEN4_T64_FLAG_EMIT_BF16 : 0u);
    Qwen4Tiled64LinearParams lp{M, M_pad, N, K, 1u, ep_flags, 0u, 0u};

    const uint32_t col_tiles = N / 64u;
    const uint32_t row_tiles = (M + 63u) / 64u;
    const uint32_t total_tiles = col_tiles * row_tiles;
    const uint32_t grid_y = (total_tiles + 31u) / 32u;

    const uint32_t dummy_u32 = 0u;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(xq, 0);
    enc.set_input_array(x_sa, 1);
    enc.set_input_array(zero_budget_alias(plane0), 2);
    enc.set_input_array(zero_budget_alias(meta), 3);
    if (emit_bf16_) {
      enc.set_output_array(outputs[0], 4);
    } else {
      enc.set_bytes(dummy_u32, 4);
    }
    enc.set_input_array(gate, 5);
    enc.set_bytes(lp, 6);
    const size_t xq_idx = emit_bf16_ ? 1u : 0u;
    enc.set_output_array(outputs[xq_idx], 9);
    enc.set_output_array(outputs[xq_idx + 1u], 10);
    enc.dispatch_threadgroups(
        MTL::Size(32u, grid_y, 1u), MTL::Size(128u, 1u, 1u));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4Tiled64Q8PrefillInt8SwigluI8Out is inference-only");
  }

 private:
  uint32_t rows_;
  Shape y_shape_;
  bool emit_bf16_;
};

#endif  // MLX_NODE_METAL_ENABLED

}  // namespace

}  // namespace mlx::core::qwen4_tiled64

// ============================================================================
// C FFI Entrypoints
// ============================================================================

extern "C" bool mlx_qwen4_tiled64_q8_bias_epilogue_supported() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!metal_gpu_ready()) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d)) {
      return false;
    }
    const auto& caps = get_tiled64_caps(d);
    if (!(caps.has_repack && caps.has_split_reduce &&
          caps.has_bias_epilogues)) {
      return false;
    }
    // Validate the actual compiled pipelines & threadgroup limits for repack
    // and every BF16 fallback regime (M=1..2 column, M>=3 NAX, split-reduce)
    // before committing Q8 weights to Splash Tiled64.
    if (!tiled64_pipeline_ready(d, Tiled64Kernel::Repack, 256u) ||
        !tiled64_pipeline_ready(d, Tiled64Kernel::SplitReduce, 256u)) {
      return false;
    }
    static constexpr Tiled64Kernel kCol256[] = {
        Tiled64Kernel::ColM1Bf16,
        Tiled64Kernel::ColM1Bias,
        Tiled64Kernel::ColM1BiasGelu,
        Tiled64Kernel::ColM2Bf16,
        Tiled64Kernel::ColM2Bias,
        Tiled64Kernel::ColM2BiasGelu,
        Tiled64Kernel::MatSimdBf16,
        Tiled64Kernel::MatSimdBias,
        Tiled64Kernel::MatSimdBiasGelu,
        Tiled64Kernel::MatNaxM16Bf16,
        Tiled64Kernel::MatNaxM16Bias,
        Tiled64Kernel::MatNaxM16BiasGelu,
        Tiled64Kernel::MatNaxM24Bf16,
        Tiled64Kernel::MatNaxM24Bias,
        Tiled64Kernel::MatNaxM24BiasGelu,
        Tiled64Kernel::MatNaxM32Bf16,
        Tiled64Kernel::MatNaxM32Bias,
        Tiled64Kernel::MatNaxM32BiasGelu,
        Tiled64Kernel::MatNaxM48Bf16,
        Tiled64Kernel::MatNaxM48Bias,
        Tiled64Kernel::MatNaxM48BiasGelu,
        Tiled64Kernel::MatNaxM64Bf16,
        Tiled64Kernel::MatNaxM64Bias,
        Tiled64Kernel::MatNaxM64BiasGelu,
    };
    for (Tiled64Kernel k : kCol256) {
      if (!tiled64_pipeline_ready(d, k, 256u)) {
        return false;
      }
    }
    static constexpr Tiled64Kernel kCol128[] = {
        Tiled64Kernel::ColM1_16Bf16,
        Tiled64Kernel::ColM1_16Bias,
        Tiled64Kernel::ColM1_16BiasGelu,
    };
    for (Tiled64Kernel k : kCol128) {
      if (!tiled64_pipeline_ready(d, k, 128u)) {
        return false;
      }
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_qwen4_tiled64_q8_prefill_int8_supported(
    bool need_lora,
    bool need_i8out) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!metal_gpu_ready() || int8_act_env_mode() == Int8ActMode::Off) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d)) {
      return false;
    }
    const auto& caps = get_tiled64_caps(d);
    if (!caps.has_quantize || !caps.has_prefill_bias ||
        !caps.has_bm64[0] || !caps.has_bm64[4] || !caps.has_bm64[5]) {
      return false;
    }
    if (need_lora && (!caps.has_bm64_lora || !caps.has_bm64_lora_gelu)) {
      return false;
    }
    if (need_i8out &&
        (!caps.has_bm64_gelu_i8out ||
         (need_lora && !caps.has_bm64_lora_gelu_i8out))) {
      return false;
    }
    if (!tiled64_pipeline_ready(d, Tiled64Kernel::Int8Quantize, 128u) ||
        !tiled64_pipeline_ready(d, Tiled64Kernel::PrefillInt8Bm64Bf16, 128u) ||
        !tiled64_pipeline_ready(d, Tiled64Kernel::PrefillInt8Bm64Bias, 128u) ||
        !tiled64_pipeline_ready(
            d, Tiled64Kernel::PrefillInt8Bm64BiasGelu, 128u)) {
      return false;
    }
    if (need_lora &&
        (!tiled64_pipeline_ready(
             d, Tiled64Kernel::PrefillInt8Bm64LoraBf16, 128u) ||
         !tiled64_pipeline_ready(
             d, Tiled64Kernel::PrefillInt8Bm64LoraGeluBf16, 128u))) {
      return false;
    }
    if (need_i8out &&
        (!tiled64_pipeline_ready(
             d, Tiled64Kernel::PrefillInt8Bm64GeluI8OutBf16, 128u) ||
         (need_lora &&
          !tiled64_pipeline_ready(
              d, Tiled64Kernel::PrefillInt8Bm64LoraGeluI8OutBf16, 128u)))) {
      return false;
    }
    return true;
  } catch (...) {
    return false;
  }
#else
  (void)need_lora;
  (void)need_i8out;
  return false;
#endif
}

extern "C" bool mlx_qwen4_repack_q8_to_tiled64(
    mlx_array* weight_h,
    mlx_array* scales_h,
    mlx_array** plane0_out,
    mlx_array** meta_out) {
  if (plane0_out) *plane0_out = nullptr;
  if (meta_out) *meta_out = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!weight_h || !scales_h || !plane0_out || !meta_out ||
        !metal_gpu_ready()) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!get_tiled64_caps(d).has_repack) {
      return false;
    }
    const auto& w = *reinterpret_cast<array*>(weight_h);
    const auto& sc = *reinterpret_cast<array*>(scales_h);
    if (w.ndim() != 2 || w.dtype() != uint32 || sc.ndim() != 2 ||
        sc.dtype() != float16) {
      return false;
    }
    const int n = w.shape(0);
    const int k = w.shape(1) * 4;
    if (n < 64 || (n % 64) != 0 || k < 64 || (k % 64) != 0 ||
        sc.shape(0) != n || sc.shape(1) != k / 32) {
      return false;
    }
    const int n_tiles = n / 64;
    const int groups = k / 32;
    auto results = array::make_arrays(
        {Shape{n_tiles, groups, 64, 32}, Shape{n_tiles, groups, 64}},
        {uint8, float16},
        std::make_shared<Qwen4RepackQ8ToTiled64>(to_stream(Device::gpu)),
        {w, sc});
    *plane0_out = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *meta_out = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_repack_q8_to_tiled64: " << e.what() << std::endl;
  }
#else
  (void)weight_h;
  (void)scales_h;
#endif
  return false;
}

extern "C" bool mlx_qwen4_tiled64_int8_quantize(
    mlx_array* x_h,
    mlx_array** xq_out,
    mlx_array** x_sa_out) {
  if (xq_out) *xq_out = nullptr;
  if (x_sa_out) *x_sa_out = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!x_h || !xq_out || !x_sa_out || !metal_gpu_ready() ||
        int8_act_env_mode() == Int8ActMode::Off) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d) || !get_tiled64_caps(d).has_quantize ||
        !tiled64_pipeline_ready(d, Tiled64Kernel::Int8Quantize, 128u)) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    if (x.ndim() < 2 || x.dtype() != bfloat16) {
      return false;
    }
    const int k = x.shape(-1);
    if (k < 64 || (k % 64) != 0) {
      return false;
    }
    const int64_t m = static_cast<int64_t>(x.size()) / k;
    if (m < 1 || m > 65536) {
      return false;
    }
    if (int8_act_env_mode() == Int8ActMode::Auto && m <= 64) {
      return false;
    }
    const int m_pad = static_cast<int>(((m + 31) / 32) * 32);
    auto results = array::make_arrays(
        {Shape{m_pad, k}, Shape{k / 64, m_pad}},
        {int8, float32},
        std::make_shared<Qwen4Tiled64Int8Quantize>(to_stream(Device::gpu)),
        {x});
    *xq_out = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *x_sa_out = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_int8_quantize: " << e.what() << std::endl;
  }
#else
  (void)x_h;
#endif
  return false;
}

extern "C" mlx_array* mlx_qwen4_tiled64_q8_prefill_int8(
    mlx_array* xq_h,
    mlx_array* x_sa_h,
    mlx_array* plane0_h,
    mlx_array* meta_h,
    mlx_array* aux_h,
    int32_t rows,
    int32_t epilogue,
    int32_t out_ndim) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!xq_h || !x_sa_h || !plane0_h || !meta_h || !metal_gpu_ready() ||
        int8_act_env_mode() == Int8ActMode::Off) {
      return nullptr;
    }
    if (rows < 1 || rows > 65536 || epilogue < 0 || epilogue > 5 ||
        (out_ndim != 2 && out_ndim != 3)) {
      return nullptr;
    }
    if (int8_act_env_mode() == Int8ActMode::Auto && rows <= 64) {
      return nullptr;
    }
    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d)) {
      return nullptr;
    }
    const auto& caps = get_tiled64_caps(d);
    if ((epilogue == 4 || epilogue == 5) && !caps.has_prefill_bias) {
      return nullptr;
    }
    const bool use_bm64 =
        (rows >= 64) && caps.has_bm64[static_cast<uint32_t>(epilogue)];
    const Tiled64Kernel prefill_k = prefill_int8_kernel_for(epilogue, use_bm64);
    const size_t prefill_tg = use_bm64 ? 128u : 64u;
    if (!tiled64_pipeline_ready(d, prefill_k, prefill_tg)) {
      return nullptr;
    }
    const auto& xq = *reinterpret_cast<array*>(xq_h);
    const auto& x_sa = *reinterpret_cast<array*>(x_sa_h);
    const auto& plane0 = *reinterpret_cast<array*>(plane0_h);
    const auto& meta = *reinterpret_cast<array*>(meta_h);
    uint32_t n_u32 = 0u;
    uint32_t k_u32 = 0u;
    if (!valid_tiled64_planes(plane0, meta, n_u32, k_u32)) {
      return nullptr;
    }
    if (xq.ndim() != 2 || xq.dtype() != int8 || x_sa.ndim() != 2 ||
        x_sa.dtype() != float32) {
      return nullptr;
    }
    const int m_pad = xq.shape(0);
    const int k = static_cast<int>(k_u32);
    const int n = static_cast<int>(n_u32);
    if (rows > m_pad || (m_pad % 32) != 0 || xq.shape(1) != k ||
        x_sa.shape(0) != k / 64 || x_sa.shape(1) != m_pad) {
      return nullptr;
    }
    if (epilogue == 3 && (n < 256 || (n % 256) != 0)) {
      return nullptr;
    }

    std::vector<array> inputs{xq, x_sa, plane0, meta};
    if (epilogue == 2 || epilogue == 3) {
      if (!aux_h) {
        return nullptr;
      }
      const auto& aux = *reinterpret_cast<array*>(aux_h);
      if (aux.dtype() != bfloat16 ||
          aux.size() != static_cast<size_t>(rows) * static_cast<size_t>(n)) {
        return nullptr;
      }
      inputs.push_back(aux);
    } else if (epilogue == 4 || epilogue == 5) {
      if (!aux_h) {
        return nullptr;
      }
      const auto& aux = *reinterpret_cast<array*>(aux_h);
      if (aux.dtype() != bfloat16 || aux.ndim() != 1 || aux.shape(0) != n) {
        return nullptr;
      }
      inputs.push_back(aux);
    }

    const int out_n = (epilogue == 3) ? (n / 4) : n;
    Shape out_shape = (out_ndim == 3) ? Shape{1, rows, out_n} : Shape{rows, out_n};
    auto out = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Qwen4Tiled64Q8Linear>(
            to_stream(Device::gpu),
            /*prequantized=*/true,
            static_cast<uint32_t>(rows),
            epilogue,
            out_ndim),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_q8_prefill_int8: " << e.what() << std::endl;
  }
#else
  (void)xq_h;
  (void)x_sa_h;
  (void)plane0_h;
  (void)meta_h;
  (void)aux_h;
  (void)rows;
  (void)epilogue;
  (void)out_ndim;
#endif
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_tiled64_q8_linear_ex(
    mlx_array* x_h,
    mlx_array* plane0_h,
    mlx_array* meta_h,
    mlx_array* aux_h,
    int32_t epilogue,
    bool allow_int8_act) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!x_h || !plane0_h || !meta_h || !metal_gpu_ready() ||
        epilogue < 0 || epilogue > 5) {
      return nullptr;
    }
    auto& d = metal::device(Device::gpu);
    const auto& caps = get_tiled64_caps(d);
    if (!caps.has_col_m1) {
      return nullptr;
    }
    if ((epilogue == 4 || epilogue == 5) && !caps.has_bias_epilogues) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& plane0 = *reinterpret_cast<array*>(plane0_h);
    const auto& meta = *reinterpret_cast<array*>(meta_h);
    if (x.ndim() < 2 || x.dtype() != bfloat16) {
      return nullptr;
    }
    uint32_t n_u32 = 0u;
    uint32_t k_u32 = 0u;
    if (!valid_tiled64_planes(plane0, meta, n_u32, k_u32)) {
      return nullptr;
    }
    const int k = static_cast<int>(k_u32);
    const int n = static_cast<int>(n_u32);
    if (x.shape(-1) != k) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(x.size()) / k;
    if (rows < 1 || rows > 65536) {
      return nullptr;
    }
    if (epilogue == 3 && (n < 256 || (n % 256) != 0)) {
      return nullptr;
    }

    std::vector<array> inputs{x, plane0, meta};
    if (epilogue == 2 || epilogue == 3) {
      if (!aux_h) {
        return nullptr;
      }
      const auto& aux = *reinterpret_cast<array*>(aux_h);
      if (aux.dtype() != bfloat16 ||
          aux.size() != static_cast<size_t>(rows) * static_cast<size_t>(n)) {
        return nullptr;
      }
      inputs.push_back(aux);
    } else if (epilogue == 4 || epilogue == 5) {
      if (!aux_h) {
        return nullptr;
      }
      const auto& aux = *reinterpret_cast<array*>(aux_h);
      if (aux.dtype() != bfloat16 || aux.ndim() != 1 || aux.shape(0) != n) {
        return nullptr;
      }
      inputs.push_back(aux);
    }

    auto out_shape = x.shape();
    out_shape.back() = (epilogue == 3) ? (n / 4) : n;
    auto out = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Qwen4Tiled64Q8Linear>(
            to_stream(Device::gpu),
            /*prequantized=*/false,
            static_cast<uint32_t>(rows),
            epilogue,
            static_cast<int>(x.ndim()),
            allow_int8_act),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_q8_linear_ex: " << e.what() << std::endl;
  }
#else
  (void)x_h;
  (void)plane0_h;
  (void)meta_h;
  (void)aux_h;
  (void)epilogue;
  (void)allow_int8_act;
#endif
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_tiled64_q8_linear(
    mlx_array* x_h,
    mlx_array* plane0_h,
    mlx_array* meta_h,
    mlx_array* aux_h,
    int32_t epilogue) {
  return mlx_qwen4_tiled64_q8_linear_ex(
      x_h, plane0_h, meta_h, aux_h, epilogue, true);
}

extern "C" mlx_array* mlx_qwen4_tiled64_q8_prefill_int8_lora(
    const mlx_array* x_q,
    const mlx_array* x_sa,
    const mlx_array* w_t64,
    const mlx_array* w_s,
    const mlx_array* bias,
    const mlx_array* lora_h,
    const mlx_array* lora_up,
    int32_t orig_m,
    int32_t out_ndim,
    const int32_t* out_shape,
    int32_t epilogue) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!x_q || !x_sa || !w_t64 || !w_s || !lora_h || !lora_up ||
        !metal_gpu_ready() || int8_act_env_mode() == Int8ActMode::Off) {
      return nullptr;
    }
    if (orig_m < 64 || orig_m > 65536) {
      return nullptr;
    }
    const bool apply_gelu =
        (epilogue == static_cast<int32_t>(QWEN4_TILED64_EP_BIAS_GELU_APPROX));
    const bool ep_none =
        (epilogue == static_cast<int32_t>(QWEN4_TILED64_EP_NONE));
    const bool ep_bias =
        (epilogue == static_cast<int32_t>(QWEN4_TILED64_EP_BIAS));
    if (!ep_none && !ep_bias && !apply_gelu) {
      return nullptr;
    }
    if (ep_bias && !bias) {
      return nullptr;
    }

    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d)) {
      return nullptr;
    }
    const auto& caps = get_tiled64_caps(d);
    if (apply_gelu ? !caps.has_bm64_lora_gelu : !caps.has_bm64_lora) {
      return nullptr;
    }
    const Tiled64Kernel lora_k = apply_gelu
        ? Tiled64Kernel::PrefillInt8Bm64LoraGeluBf16
        : Tiled64Kernel::PrefillInt8Bm64LoraBf16;
    if (!tiled64_pipeline_ready(d, lora_k, 128u)) {
      return nullptr;
    }

    const auto& xq = *reinterpret_cast<const array*>(x_q);
    const auto& xsa = *reinterpret_cast<const array*>(x_sa);
    const auto& plane0 = *reinterpret_cast<const array*>(w_t64);
    const auto& meta = *reinterpret_cast<const array*>(w_s);
    const auto& lh = *reinterpret_cast<const array*>(lora_h);
    const auto& lup = *reinterpret_cast<const array*>(lora_up);

    uint32_t n_u32 = 0u;
    uint32_t k_u32 = 0u;
    if (!valid_tiled64_planes(plane0, meta, n_u32, k_u32)) {
      return nullptr;
    }
    if (xq.ndim() != 2 || xq.dtype() != int8 || xsa.ndim() != 2 ||
        xsa.dtype() != float32) {
      return nullptr;
    }
    const int m_pad = xq.shape(0);
    const int k = static_cast<int>(k_u32);
    const int n = static_cast<int>(n_u32);
    if (orig_m > m_pad || (m_pad % 32) != 0 || xq.shape(1) != k ||
        xsa.shape(0) != k / 64 || xsa.shape(1) != m_pad) {
      return nullptr;
    }

    uint32_t r_u32 = 0u;
    if (!valid_tiled64_lora_pair(lh, lup, orig_m, n, r_u32)) {
      return nullptr;
    }

    Shape y_shape;
    if (!parse_tiled64_out_shape(orig_m, n, out_ndim, out_shape, y_shape)) {
      return nullptr;
    }

    const bool has_bias = (bias != nullptr);
    std::vector<array> inputs;
    inputs.reserve(has_bias ? 7u : 6u);
    inputs.push_back(xq);
    inputs.push_back(xsa);
    inputs.push_back(plane0);
    inputs.push_back(meta);
    inputs.push_back(lh);
    inputs.push_back(lup);
    if (has_bias) {
      const auto& b = *reinterpret_cast<const array*>(bias);
      if (b.dtype() != bfloat16 || b.ndim() != 1 || b.shape(0) != n) {
        return nullptr;
      }
      inputs.push_back(b);
    }

    auto out = array(
        y_shape,
        bfloat16,
        std::make_shared<Qwen4Tiled64Q8PrefillInt8Lora>(
            to_stream(Device::gpu),
            static_cast<uint32_t>(orig_m),
            y_shape,
            has_bias,
            apply_gelu),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_q8_prefill_int8_lora: " << e.what()
              << std::endl;
  }
#else
  (void)x_q;
  (void)x_sa;
  (void)w_t64;
  (void)w_s;
  (void)bias;
  (void)lora_h;
  (void)lora_up;
  (void)orig_m;
  (void)out_ndim;
  (void)out_shape;
  (void)epilogue;
#endif
  return nullptr;
}

extern "C" bool mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out(
    const mlx_array* x_q,
    const mlx_array* x_sa,
    const mlx_array* w_t64,
    const mlx_array* w_s,
    const mlx_array* bias,
    const mlx_array* lora_h_opt,
    const mlx_array* lora_up_opt,
    int32_t orig_m,
    int32_t out_ndim,
    const int32_t* out_shape,
    bool emit_bf16,
    mlx_array** out_y,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_y) *out_y = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!x_q || !x_sa || !w_t64 || !w_s || !out_xq || !out_x_sa ||
        (emit_bf16 && !out_y) || !metal_gpu_ready() ||
        int8_act_env_mode() == Int8ActMode::Off) {
      return false;
    }
    if ((lora_h_opt == nullptr) != (lora_up_opt == nullptr)) {
      return false;
    }
    if (orig_m < 64 || orig_m > 65536) {
      return false;
    }

    const bool has_lora = (lora_h_opt != nullptr);
    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d)) {
      return false;
    }
    const auto& caps = get_tiled64_caps(d);
    if (has_lora ? !caps.has_bm64_lora_gelu_i8out : !caps.has_bm64_gelu_i8out) {
      return false;
    }
    const Tiled64Kernel i8out_k = has_lora
        ? Tiled64Kernel::PrefillInt8Bm64LoraGeluI8OutBf16
        : Tiled64Kernel::PrefillInt8Bm64GeluI8OutBf16;
    if (!tiled64_pipeline_ready(d, i8out_k, 128u)) {
      return false;
    }

    const auto& xq = *reinterpret_cast<const array*>(x_q);
    const auto& xsa = *reinterpret_cast<const array*>(x_sa);
    const auto& plane0 = *reinterpret_cast<const array*>(w_t64);
    const auto& meta = *reinterpret_cast<const array*>(w_s);

    uint32_t n_u32 = 0u;
    uint32_t k_u32 = 0u;
    if (!valid_tiled64_planes(plane0, meta, n_u32, k_u32)) {
      return false;
    }
    if (xq.ndim() != 2 || xq.dtype() != int8 || xsa.ndim() != 2 ||
        xsa.dtype() != float32) {
      return false;
    }
    const int m_pad = xq.shape(0);
    const int k = static_cast<int>(k_u32);
    const int n = static_cast<int>(n_u32);
    if (orig_m > m_pad || (m_pad % 32) != 0 || xq.shape(1) != k ||
        xsa.shape(0) != k / 64 || xsa.shape(1) != m_pad) {
      return false;
    }

    Shape y_shape;
    if (emit_bf16) {
      if (!parse_tiled64_out_shape(orig_m, n, out_ndim, out_shape, y_shape)) {
        return false;
      }
    }

    const bool has_bias = (bias != nullptr);
    std::vector<array> inputs;
    inputs.reserve(4u + (has_bias ? 1u : 0u) + (has_lora ? 2u : 0u));
    inputs.push_back(xq);
    inputs.push_back(xsa);
    inputs.push_back(plane0);
    inputs.push_back(meta);
    if (has_bias) {
      const auto& b = *reinterpret_cast<const array*>(bias);
      if (b.dtype() != bfloat16 || b.ndim() != 1 || b.shape(0) != n) {
        return false;
      }
      inputs.push_back(b);
    }
    if (has_lora) {
      const auto& lh = *reinterpret_cast<const array*>(lora_h_opt);
      const auto& lup = *reinterpret_cast<const array*>(lora_up_opt);
      uint32_t r_u32 = 0u;
      if (!valid_tiled64_lora_pair(lh, lup, orig_m, n, r_u32)) {
        return false;
      }
      inputs.push_back(lh);
      inputs.push_back(lup);
    }

    const int out_m_pad = ((orig_m + 31) / 32) * 32;
    auto prim = std::make_shared<Qwen4Tiled64Q8PrefillInt8GeluI8Out>(
        to_stream(Device::gpu),
        static_cast<uint32_t>(orig_m),
        y_shape,
        has_bias,
        has_lora,
        emit_bf16);

    if (emit_bf16) {
      auto results = array::make_arrays(
          {y_shape, Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}},
          {bfloat16, int8, float32},
          std::move(prim),
          std::move(inputs));
      auto p_y = std::make_unique<array>(std::move(results[0]));
      auto p_xq = std::make_unique<array>(std::move(results[1]));
      auto p_xsa = std::make_unique<array>(std::move(results[2]));
      *out_y = reinterpret_cast<mlx_array*>(p_y.release());
      *out_xq = reinterpret_cast<mlx_array*>(p_xq.release());
      *out_x_sa = reinterpret_cast<mlx_array*>(p_xsa.release());
    } else {
      auto results = array::make_arrays(
          {Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}},
          {int8, float32},
          std::move(prim),
          std::move(inputs));
      auto p_xq = std::make_unique<array>(std::move(results[0]));
      auto p_xsa = std::make_unique<array>(std::move(results[1]));
      *out_xq = reinterpret_cast<mlx_array*>(p_xq.release());
      *out_x_sa = reinterpret_cast<mlx_array*>(p_xsa.release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_q8_prefill_int8_gelu_i8out: " << e.what()
              << std::endl;
  }
#else
  (void)x_q;
  (void)x_sa;
  (void)w_t64;
  (void)w_s;
  (void)bias;
  (void)lora_h_opt;
  (void)lora_up_opt;
  (void)orig_m;
  (void)out_ndim;
  (void)out_shape;
  (void)emit_bf16;
#endif
  return false;
}

extern "C" bool mlx_qwen4_tiled64_q8_prefill_int8_swiglu_i8out(
    const mlx_array* x_q,
    const mlx_array* x_sa,
    const mlx_array* plane0,
    const mlx_array* meta,
    const mlx_array* gate,
    int32_t orig_m,
    int32_t out_ndim,
    const int32_t* out_shape,
    bool emit_bf16,
    mlx_array** out_y,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_y) *out_y = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!x_q || !x_sa || !plane0 || !meta || !gate || !out_xq || !out_x_sa ||
        (emit_bf16 && !out_y) || !metal_gpu_ready() ||
        int8_act_env_mode() == Int8ActMode::Off) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (emit_bf16 && (out_y == out_xq || out_y == out_x_sa))) {
      return false;
    }
    if (orig_m < 64 || orig_m > 65536) {
      return false;
    }

    auto& d = metal::device(Device::gpu);
    if (!nax_hw_supported(d)) {
      return false;
    }
    const auto& caps = get_tiled64_caps(d);
    if (!caps.has_bm64_swiglu_i8out ||
        !tiled64_pipeline_ready(
            d, Tiled64Kernel::PrefillInt8Bm64SwigluI8OutBf16, 128u)) {
      return false;
    }

    const auto& xq = *reinterpret_cast<const array*>(x_q);
    const auto& xsa = *reinterpret_cast<const array*>(x_sa);
    const auto& p0 = *reinterpret_cast<const array*>(plane0);
    const auto& w_meta = *reinterpret_cast<const array*>(meta);
    const auto& g = *reinterpret_cast<const array*>(gate);

    uint32_t n_u32 = 0u;
    uint32_t k_u32 = 0u;
    if (!valid_tiled64_planes(p0, w_meta, n_u32, k_u32)) {
      return false;
    }
    if (xq.ndim() != 2 || xq.dtype() != int8 || xsa.ndim() != 2 ||
        xsa.dtype() != float32) {
      return false;
    }
    const int m_pad = xq.shape(0);
    const int k = static_cast<int>(k_u32);
    const int n = static_cast<int>(n_u32);
    if (orig_m > m_pad || (m_pad % 32) != 0 || xq.shape(1) != k ||
        xsa.shape(0) != k / 64 || xsa.shape(1) != m_pad) {
      return false;
    }
    if (g.dtype() != bfloat16 ||
        g.size() != static_cast<size_t>(orig_m) * static_cast<size_t>(n)) {
      return false;
    }

    Shape y_shape;
    if (emit_bf16) {
      if (!parse_tiled64_out_shape(orig_m, n, out_ndim, out_shape, y_shape)) {
        return false;
      }
    }

    const int out_m_pad = ((orig_m + 31) / 32) * 32;
    auto prim = std::make_shared<Qwen4Tiled64Q8PrefillInt8SwigluI8Out>(
        to_stream(Device::gpu),
        static_cast<uint32_t>(orig_m),
        y_shape,
        emit_bf16);

    if (emit_bf16) {
      auto results = array::make_arrays(
          {y_shape, Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}},
          {bfloat16, int8, float32},
          std::move(prim),
          {xq, xsa, p0, w_meta, g});
      auto p_y = std::make_unique<array>(std::move(results[0]));
      auto p_xq = std::make_unique<array>(std::move(results[1]));
      auto p_xsa = std::make_unique<array>(std::move(results[2]));
      *out_y = reinterpret_cast<mlx_array*>(p_y.release());
      *out_xq = reinterpret_cast<mlx_array*>(p_xq.release());
      *out_x_sa = reinterpret_cast<mlx_array*>(p_xsa.release());
    } else {
      auto results = array::make_arrays(
          {Shape{out_m_pad, n}, Shape{n / 64, out_m_pad}},
          {int8, float32},
          std::move(prim),
          {xq, xsa, p0, w_meta, g});
      auto p_xq = std::make_unique<array>(std::move(results[0]));
      auto p_xsa = std::make_unique<array>(std::move(results[1]));
      *out_xq = reinterpret_cast<mlx_array*>(p_xq.release());
      *out_x_sa = reinterpret_cast<mlx_array*>(p_xsa.release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_q8_prefill_int8_swiglu_i8out: " << e.what()
              << std::endl;
  }
#else
  (void)x_q;
  (void)x_sa;
  (void)plane0;
  (void)meta;
  (void)gate;
  (void)orig_m;
  (void)out_ndim;
  (void)out_shape;
  (void)emit_bf16;
#endif
  return false;
}
