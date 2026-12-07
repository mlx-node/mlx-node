// Unified AOT Splash-Layout Tiled64 Q8_0 Repack + Linear Primitives for
// Qwen3.8-Flash-Next (`qwen4_exp`), backed by `qwen4/qwen4_tiled64_linear.metal`.
//
// Zero hardcoded GPU core counts or SKU names: dynamically queries
// `mlx_gpu_core_count()`, `device.get_architecture_gen()`,
// `metal::is_nax_available()`, `supportsFamily(MTL::GPUFamilyApple10)`, and
// `pipeline->maxTotalThreadsPerThreadgroup()`.
//
// All persistent Tiled64 weight planes (`plane0`, `meta`) are bound via
// `set_input_array_with_budget(..., 0)` so decode and prefill never trigger
// `reason="size"` command-buffer splits.

#include "mlx_common.h"
#include "mlx_qwen4_precision.h"
#include "mlx/allocator.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#include "metal/qwen4/qwen4_tiled64_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
      "qwen4_tiled64_q8_col_m1_16_bf16",
      "qwen4_tiled64_q8_col_m1_16_silu_div4",
      "qwen4_tiled64_q8_col_m1_16_swiglu",
      "qwen4_tiled64_q8_col_m1_16_hcmix",
      "qwen4_tiled64_q8_col_m2_bf16",
      "qwen4_tiled64_q8_col_m2_silu_div4",
      "qwen4_tiled64_q8_col_m2_swiglu",
      "qwen4_tiled64_q8_col_m2_hcmix",
      "qwen4_tiled64_q8_mat_simd_bf16",
      "qwen4_tiled64_q8_mat_simd_silu_div4",
      "qwen4_tiled64_q8_mat_simd_swiglu",
      "qwen4_tiled64_q8_mat_simd_hcmix",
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
      "qwen4_tiled64_q8_mat_nax_bf16_m32",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m32",
      "qwen4_tiled64_q8_mat_nax_swiglu_m32",
      "qwen4_tiled64_q8_mat_nax_hcmix_m32",
      "qwen4_tiled64_q8_mat_nax_bf16_m48",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m48",
      "qwen4_tiled64_q8_mat_nax_swiglu_m48",
      "qwen4_tiled64_q8_mat_nax_hcmix_m48",
      "qwen4_tiled64_q8_mat_nax_bf16_m64",
      "qwen4_tiled64_q8_mat_nax_silu_div4_m64",
      "qwen4_tiled64_q8_mat_nax_swiglu_m64",
      "qwen4_tiled64_q8_mat_nax_hcmix_m64",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_silu_div4",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_swiglu",
      "qwen4_tiled64_q8_prefill_int8_nax_bf16_hcmix",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_silu_div4",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_swiglu",
      "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_hcmix",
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

bool metallib_has_symbol(metal::Device& d, const char* symbol) {
  auto* lib = fast::paged::get_paged_attn_library(d);
  if (!lib) {
    return false;
  }
  static std::mutex mu;
  static const MTL::Library* cached_lib = nullptr;
  static std::unordered_map<std::string, bool> cached_syms;
  std::lock_guard<std::mutex> lock(mu);
  if (cached_lib != lib) {
    cached_syms.clear();
    cached_lib = lib;
  }
  auto it = cached_syms.find(symbol);
  if (it != cached_syms.end()) {
    return it->second;
  }
  bool found = false;
  if (auto* names = lib->functionNames()) {
    for (NS::UInteger i = 0; i < names->count(); ++i) {
      auto* name = names->object<NS::String>(i);
      if (name && std::strcmp(name->utf8String(), symbol) == 0) {
        found = true;
        break;
      }
    }
  }
  cached_syms.emplace(symbol, found);
  return found;
}

MTL::ComputePipelineState* get_cached_pipe(
    metal::Device& d,
    const std::string& name) {
  thread_local const void* cached_dev = nullptr;
  thread_local std::unordered_map<std::string, MTL::ComputePipelineState*> cache;
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache.clear();
    cached_dev = cur_dev;
  }
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto* pipe =
      fast::paged::get_prebuilt_kernel(d, "qwen4_tiled64", "tiled64", name);
  cache.emplace(name, pipe);
  return pipe;
}

inline uint32_t dynamic_gpu_cores() {
  const int c = mlx_gpu_core_count();
  return c > 0 ? static_cast<uint32_t>(c) : 8u;
}

inline void require_tg_threads(
    MTL::ComputePipelineState* pipe,
    uint32_t desired,
    const char* what) {
  const uint32_t max_t =
      static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
  if (max_t < desired) {
    throw std::runtime_error(
        std::string("qwen4_tiled64: pipeline maxTotalThreadsPerThreadgroup < ") +
        std::to_string(desired) + " for " + what);
  }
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

inline bool nax_hw_capable(metal::Device& d) {
  return metal::is_nax_available() &&
      d.get_architecture_gen() >= 17 &&
      d.mtl_device()->supportsFamily(MTL::GPUFamilyApple10) &&
      metallib_has_symbol(d, "qwen4_tiled64_q8_mat_nax_bf16_m16") &&
      metallib_has_symbol(d, "qwen4_tiled64_q8_prefill_int8_nax_bf16");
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
    auto* pipe = get_cached_pipe(d, "qwen4_repack_q8_to_tiled64");
    require_tg_threads(pipe, 256u, "qwen4_repack_q8_to_tiled64");

    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array_with_budget(w, 0, 0);
    enc.set_input_array_with_budget(scales, 1, 0);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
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
    auto* pipe = get_cached_pipe(d, "qwen4_tiled64_int8_quantize");
    require_tg_threads(pipe, 128u, "qwen4_tiled64_int8_quantize");
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(qp, 3);
    enc.dispatch_threadgroups(
        MTL::Size(K / 64u, M_pad / 4u, 1u), MTL::Size(32u, 4u, 1u));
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
      int out_ndim)
      : UnaryPrimitive(stream),
        prequantized_(prequantized),
        rows_(rows),
        epilogue_(epilogue),
        out_ndim_(out_ndim),
        allow_nax_(!force_non_nax_env()),
        allow_int8_act_(int8_act_env_mode() != Int8ActMode::Off) {}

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

    const bool has_aux = (epilogue_ == 2 || epilogue_ == 3);
    const uint32_t dummy_u32 = 0u;

    // ------------------------------------------------------------------------
    // Pre-quantized INT8 Prefill Path (`mlx_qwen4_tiled64_q8_prefill_int8`)
    // ------------------------------------------------------------------------
    if (prequantized_) {
      const array xq =
          metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
      const array x_sa =
          metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
      const array plane0 =
          metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
      const array meta =
          metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
      array aux(Shape{1}, bfloat16, nullptr, {});
      if (has_aux) {
        aux = metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
      }

      const uint32_t M = rows_;
      const uint32_t M_pad = static_cast<uint32_t>(xq.shape(0));
      const uint32_t K = static_cast<uint32_t>(xq.shape(1));
      const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;
      out.set_data(allocator::malloc(out.nbytes()));

      dispatch_prefill_int8(
          d, enc, xq, x_sa, plane0, meta, aux, has_aux, out, M, M_pad, N, K);
      return;
    }

    // ------------------------------------------------------------------------
    // Unified BF16 Path (`mlx_qwen4_tiled64_q8_linear`):
    //   M = 1..=2       -> Splash Column Kernel (all Macs, pure SIMD)
    //   M > 64 (NAX)    -> Quantize + Splash INT8 Prefill GEMM (if INT8 enabled)
    //   M >= 3 (NAX)    -> Splash Register-Dequant Matrix Tile (0 barriers in K)
    //   M >= 3 (nonNAX) -> Universal SIMD Tiled Kernel
    // ------------------------------------------------------------------------
    const array x = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array plane0 =
        metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    const array meta =
        metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
    array aux(Shape{1}, bfloat16, nullptr, {});
    if (has_aux) {
      aux = metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
    }

    const uint32_t K = static_cast<uint32_t>(x.shape(-1));
    const uint32_t M = static_cast<uint32_t>(x.size() / K);
    const uint32_t N = static_cast<uint32_t>(plane0.shape(0)) * 64u;
    out.set_data(allocator::malloc(out.nbytes()));

    const bool nax_ok = allow_nax_ && nax_hw_capable(d);
    const uint32_t cores = dynamic_gpu_cores();

    // Regime 1: M = 1..=2 (Splash Column Kernel, universal across M1-M5+)
    if (M <= 2u) {
      const bool is_m2 = (M == 2u);
      if (epilogue_ == 3) {
        const uint32_t H = N / 4u;
        const bool use_col16 = !is_m2 && H <= 2048u && (H % 16u) == 0u &&
            metallib_has_symbol(d, "qwen4_tiled64_q8_col_m1_16_hcmix");
        const char* kname = use_col16
            ? "qwen4_tiled64_q8_col_m1_16_hcmix"
            : (is_m2 ? "qwen4_tiled64_q8_col_m2_hcmix"
                     : "qwen4_tiled64_q8_col_m1_hcmix");
        const uint32_t tg_threads = use_col16 ? 128u : 256u;
        auto* pipe = get_cached_pipe(d, kname);
        require_tg_threads(pipe, tg_threads, kname);
        Qwen4Tiled64LinearParams lp{M, 0u, N, K, 1u, 3u, 0u, 0u};
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array_with_budget(plane0, 1, 0);
        enc.set_input_array_with_budget(meta, 2, 0);
        enc.set_input_array(aux, 3);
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
        const bool use_col16 = !is_m2 && N <= 2048u && (N % 16u) == 0u &&
            metallib_has_symbol(d, "qwen4_tiled64_q8_col_m1_16_bf16");
        const char* kname = use_col16
            ? col16_m1_kernel_name(epilogue_)
            : col_kernel_name(is_m2, epilogue_);
        const uint32_t tg_threads = use_col16 ? 128u : 256u;
        auto* pipe = get_cached_pipe(d, kname);
        require_tg_threads(pipe, tg_threads, kname);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array_with_budget(plane0, 1, 0);
        enc.set_input_array_with_budget(meta, 2, 0);
        if (has_aux) {
          enc.set_input_array(aux, 3);
        } else {
          enc.set_bytes(dummy_u32, 3);
        }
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
        const char* kname = col_kernel_name(is_m2, 0);
        auto* pipe = get_cached_pipe(d, kname);
        require_tg_threads(pipe, 256u, kname);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array_with_budget(plane0, 1, 0);
        enc.set_input_array_with_budget(meta, 2, 0);
        enc.set_bytes(dummy_u32, 3);
        enc.set_bytes(dummy_u32, 4);
        enc.set_output_array(partials, 5);
        enc.set_bytes(lp, 6);
        enc.dispatch_threadgroups(
            MTL::Size(N / 32u, splits, 1u), MTL::Size(256u, 1u, 1u));

        dispatch_split_reduce(d, enc, partials, aux, has_aux, out, lp);
      }
      return;
    }

    // Regime 3: M > 64 on NAX (INT8-act prefill, unless disabled by Plan or MLX_QWEN4_INT8_ACT=0)
    if (M > 64u && nax_ok && allow_int8_act_) {
      const uint32_t M_pad = ((M + 31u) / 32u) * 32u;
      array xq = make_temp_array(
          enc, Shape{static_cast<int>(M_pad), static_cast<int>(K)}, int8);
      array x_sa = make_temp_array(
          enc, Shape{static_cast<int>(K / 64u), static_cast<int>(M_pad)}, float32);

      Qwen4Tiled64QuantParams qp{M, M_pad, K, 0u};
      auto* q_pipe = get_cached_pipe(d, "qwen4_tiled64_int8_quantize");
      require_tg_threads(q_pipe, 128u, "qwen4_tiled64_int8_quantize");
      enc.set_compute_pipeline_state(q_pipe);
      enc.set_input_array(x, 0);
      enc.set_output_array(xq, 1);
      enc.set_output_array(x_sa, 2);
      enc.set_bytes(qp, 3);
      enc.dispatch_threadgroups(
          MTL::Size(K / 64u, M_pad / 4u, 1u), MTL::Size(32u, 4u, 1u));

      dispatch_prefill_int8(
          d, enc, xq, x_sa, plane0, meta, aux, has_aux, out, M, M_pad, N, K);
      return;
    }

    // Regime 2A: M >= 3 on NAX (Splash Register-Dequant Matrix Tile, 0 barriers in K)
    if (nax_ok) {
      const uint32_t row_bucket = (M <= 16u) ? 16u
          : (M <= 32u)                       ? 32u
          : (M <= 48u)                       ? 48u
                                             : 64u;
      const uint32_t row_groups = (M + row_bucket - 1u) / row_bucket;
      const uint32_t splits = (epilogue_ == 3)
          ? 1u
          : choose_tiled64_splits(N, K, cores, row_groups);
      Qwen4Tiled64LinearParams lp{
          M, 0u, N, K, splits, static_cast<uint32_t>(epilogue_), 0u, 0u};
      const uint32_t grid_x = (epilogue_ == 3) ? ((N / 4u) / 32u) : (N / 32u);

      if (splits == 1u) {
        const char* kname = mat_nax_kernel_name(row_bucket, epilogue_);
        auto* pipe = get_cached_pipe(d, kname);
        require_tg_threads(pipe, 256u, kname);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array_with_budget(plane0, 1, 0);
        enc.set_input_array_with_budget(meta, 2, 0);
        if (has_aux) {
          enc.set_input_array(aux, 3);
        } else {
          enc.set_bytes(dummy_u32, 3);
        }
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
        const char* kname = mat_nax_kernel_name(row_bucket, 0);
        auto* pipe = get_cached_pipe(d, kname);
        require_tg_threads(pipe, 256u, kname);
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(x, 0);
        enc.set_input_array_with_budget(plane0, 1, 0);
        enc.set_input_array_with_budget(meta, 2, 0);
        enc.set_bytes(dummy_u32, 3);
        enc.set_bytes(dummy_u32, 4);
        enc.set_output_array(partials, 5);
        enc.set_bytes(lp, 6);
        enc.dispatch_threadgroups(
            MTL::Size(grid_x, splits, row_groups), MTL::Size(256u, 1u, 1u));

        dispatch_split_reduce(d, enc, partials, aux, has_aux, out, lp);
      }
      return;
    }

    // Regime 2B: Universal Non-NAX SIMD Tiled Fallback (Apple7-9, all M >= 3)
    const uint32_t row_groups = (M + 7u) / 8u;
    if (epilogue_ == 3) {
      const uint32_t H = N / 4u;
      auto* pipe = get_cached_pipe(d, "qwen4_tiled64_q8_mat_simd_hcmix");
      require_tg_threads(pipe, 256u, "qwen4_tiled64_q8_mat_simd_hcmix");
      Qwen4Tiled64LinearParams lp{M, 0u, N, K, 1u, 3u, 0u, 0u};
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(x, 0);
      enc.set_input_array_with_budget(plane0, 1, 0);
      enc.set_input_array_with_budget(meta, 2, 0);
      enc.set_input_array(aux, 3);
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
      const char* kname = mat_simd_kernel_name(epilogue_);
      auto* pipe = get_cached_pipe(d, kname);
      require_tg_threads(pipe, 256u, kname);
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(x, 0);
      enc.set_input_array_with_budget(plane0, 1, 0);
      enc.set_input_array_with_budget(meta, 2, 0);
      if (has_aux) {
        enc.set_input_array(aux, 3);
      } else {
        enc.set_bytes(dummy_u32, 3);
      }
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
      auto* pipe = get_cached_pipe(d, "qwen4_tiled64_q8_mat_simd_bf16");
      require_tg_threads(pipe, 256u, "qwen4_tiled64_q8_mat_simd_bf16");
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(x, 0);
      enc.set_input_array_with_budget(plane0, 1, 0);
      enc.set_input_array_with_budget(meta, 2, 0);
      enc.set_bytes(dummy_u32, 3);
      enc.set_bytes(dummy_u32, 4);
      enc.set_output_array(partials, 5);
      enc.set_bytes(lp, 6);
      enc.dispatch_threadgroups(
          MTL::Size(N / 32u, splits, row_groups), MTL::Size(256u, 1u, 1u));

      dispatch_split_reduce(d, enc, partials, aux, has_aux, out, lp);
    }
  }

 private:
  static const char* col_kernel_name(bool is_m2, int epilogue) {
    if (is_m2) {
      switch (epilogue) {
        case 1: return "qwen4_tiled64_q8_col_m2_silu_div4";
        case 2: return "qwen4_tiled64_q8_col_m2_swiglu";
        default: return "qwen4_tiled64_q8_col_m2_bf16";
      }
    }
    switch (epilogue) {
      case 1: return "qwen4_tiled64_q8_col_m1_silu_div4";
      case 2: return "qwen4_tiled64_q8_col_m1_swiglu";
      default: return "qwen4_tiled64_q8_col_m1_bf16";
    }
  }

  static const char* col16_m1_kernel_name(int epilogue) {
    switch (epilogue) {
      case 1: return "qwen4_tiled64_q8_col_m1_16_silu_div4";
      case 2: return "qwen4_tiled64_q8_col_m1_16_swiglu";
      default: return "qwen4_tiled64_q8_col_m1_16_bf16";
    }
  }

  static const char* mat_simd_kernel_name(int epilogue) {
    switch (epilogue) {
      case 1: return "qwen4_tiled64_q8_mat_simd_silu_div4";
      case 2: return "qwen4_tiled64_q8_mat_simd_swiglu";
      default: return "qwen4_tiled64_q8_mat_simd_bf16";
    }
  }

  static const char* mat_nax_kernel_name(uint32_t row_bucket, int epilogue) {
    static constexpr const char* kNames[4][4] = {
        {
            "qwen4_tiled64_q8_mat_nax_bf16_m16",
            "qwen4_tiled64_q8_mat_nax_silu_div4_m16",
            "qwen4_tiled64_q8_mat_nax_swiglu_m16",
            "qwen4_tiled64_q8_mat_nax_hcmix_m16",
        },
        {
            "qwen4_tiled64_q8_mat_nax_bf16_m32",
            "qwen4_tiled64_q8_mat_nax_silu_div4_m32",
            "qwen4_tiled64_q8_mat_nax_swiglu_m32",
            "qwen4_tiled64_q8_mat_nax_hcmix_m32",
        },
        {
            "qwen4_tiled64_q8_mat_nax_bf16_m48",
            "qwen4_tiled64_q8_mat_nax_silu_div4_m48",
            "qwen4_tiled64_q8_mat_nax_swiglu_m48",
            "qwen4_tiled64_q8_mat_nax_hcmix_m48",
        },
        {
            "qwen4_tiled64_q8_mat_nax_bf16_m64",
            "qwen4_tiled64_q8_mat_nax_silu_div4_m64",
            "qwen4_tiled64_q8_mat_nax_swiglu_m64",
            "qwen4_tiled64_q8_mat_nax_hcmix_m64",
        },
    };
    const uint32_t bi =
        (row_bucket <= 16u) ? 0u : (row_bucket <= 32u ? 1u : (row_bucket <= 48u ? 2u : 3u));
    const uint32_t ei = (epilogue >= 0 && epilogue <= 3)
        ? static_cast<uint32_t>(epilogue)
        : 0u;
    return kNames[bi][ei];
  }

  static const char* prefill_int8_kernel_name(int epilogue, bool bm64) {
    if (bm64) {
      switch (epilogue) {
        case 1: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_silu_div4";
        case 2: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_swiglu";
        case 3: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_hcmix";
        default: return "qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16";
      }
    }
    switch (epilogue) {
      case 1: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_silu_div4";
      case 2: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_swiglu";
      case 3: return "qwen4_tiled64_q8_prefill_int8_nax_bf16_hcmix";
      default: return "qwen4_tiled64_q8_prefill_int8_nax_bf16";
    }
  }

  void dispatch_split_reduce(
      metal::Device& d,
      metal::CommandEncoder& enc,
      const array& partials,
      const array& aux,
      bool has_aux,
      array& out,
      const Qwen4Tiled64LinearParams& lp) const {
    const uint32_t dummy_u32 = 0u;
    auto* r_pipe = get_cached_pipe(d, "qwen4_tiled64_split_reduce");
    require_tg_threads(r_pipe, 256u, "qwen4_tiled64_split_reduce");
    enc.set_compute_pipeline_state(r_pipe);
    enc.set_input_array(partials, 0);
    if (has_aux) {
      enc.set_input_array(aux, 1);
    } else {
      enc.set_bytes(dummy_u32, 1);
    }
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
      const array& aux,
      bool has_aux,
      array& out,
      uint32_t M,
      uint32_t M_pad,
      uint32_t N,
      uint32_t K) const {
    const char* bm64_name = prefill_int8_kernel_name(epilogue_, true);
    const bool use_bm64 = (M >= 64u) && metallib_has_symbol(d, bm64_name);
    const char* kname = use_bm64 ? bm64_name : prefill_int8_kernel_name(epilogue_, false);
    const uint32_t tg_threads = use_bm64 ? 128u : 64u;
    const uint32_t bm = use_bm64 ? 64u : 32u;
    const uint32_t kWalk = use_bm64 ? 32u : 16u;

    auto* g_pipe = get_cached_pipe(d, kname);
    require_tg_threads(g_pipe, tg_threads, kname);

    Qwen4Tiled64LinearParams lp{
        M, M_pad, N, K, 1u, static_cast<uint32_t>(epilogue_), 0u, 0u};
    const uint32_t out_cols = (epilogue_ == 3) ? (N / 4u) : N;
    const uint32_t col_tiles = out_cols / 64u;
    const uint32_t row_tiles = (M + bm - 1u) / bm;
    const uint32_t total_tiles = col_tiles * row_tiles;
    const uint32_t grid_y = (total_tiles + kWalk - 1u) / kWalk;
    const uint32_t dummy_u32 = 0u;

    enc.set_compute_pipeline_state(g_pipe);
    enc.set_input_array(xq, 0);
    enc.set_input_array(x_sa, 1);
    enc.set_input_array_with_budget(plane0, 2, 0);
    enc.set_input_array_with_budget(meta, 3, 0);
    enc.set_output_array(out, 4);
    if (has_aux) {
      enc.set_input_array(aux, 5);
    } else {
      enc.set_bytes(dummy_u32, 5);
    }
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

#endif  // MLX_NODE_METAL_ENABLED

}  // namespace

}  // namespace mlx::core::qwen4_tiled64

// ============================================================================
// C FFI Entrypoints
// ============================================================================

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
    if (!metallib_has_symbol(d, "qwen4_repack_q8_to_tiled64")) {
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
    if (!nax_hw_supported(d) ||
        !metallib_has_symbol(d, "qwen4_tiled64_int8_quantize")) {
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
    if (rows < 1 || rows > 65536 || epilogue < 0 || epilogue > 3 ||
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

extern "C" mlx_array* mlx_qwen4_tiled64_q8_linear(
    mlx_array* x_h,
    mlx_array* plane0_h,
    mlx_array* meta_h,
    mlx_array* aux_h,
    int32_t epilogue) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_tiled64;
    if (!x_h || !plane0_h || !meta_h || !metal_gpu_ready() ||
        epilogue < 0 || epilogue > 3) {
      return nullptr;
    }
    auto& d = metal::device(Device::gpu);
    if (!metallib_has_symbol(d, "qwen4_tiled64_q8_col_m1_bf16")) {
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
            static_cast<int>(x.ndim())),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_tiled64_q8_linear: " << e.what() << std::endl;
  }
#else
  (void)x_h;
  (void)plane0_h;
  (void)meta_h;
  (void)aux_h;
  (void)epilogue;
#endif
  return nullptr;
}
