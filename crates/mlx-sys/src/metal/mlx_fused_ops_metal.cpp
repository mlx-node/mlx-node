#include "mlx_common.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"
#include "mlx/transforms_impl.h"
#include "mlx_metal_helpers.h"

namespace {

#include "metal/common/snake_beta.metal.inc"

const char* kAddBiasLayerNormBody =
#include "metal/common/add_bias_layernorm.metal.inc"
    ;

const char* kCausalTransposeOverlapAddBody =
#include "metal/common/causal_transpose_overlap_add.metal.inc"
    ;

const char* kCausalIm2colBody =
#include "metal/common/causal_im2col.metal.inc"
    ;

const char* kSwigluStackedSource =
#include "metal/common/swiglu_stacked.metal.inc"
    ;

const char* kAddScaledBiasRmsNormBody =
#include "metal/common/add_scaled_bias_rmsnorm.metal.inc"
    ;

const char* kStackedGateBiasBody =
#include "metal/common/stacked_gate_bias.metal.inc"
    ;

const char* kPostNormAddPreNormSource =
#include "metal/common/post_norm_add_pre_norm.metal.inc"
    ;

bool metal_gpu_active() {
  return mlx::core::metal::is_available() &&
      mlx::core::default_device().type == mlx::core::Device::gpu;
}

mlx::core::fast::CustomKernelFunction& snake_beta_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_snake_beta",
        {"x", "alpha", "inv_beta", "channels", "rows"},
        {"y"},
        kSnakeBetaBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& bias_snake_beta_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_bias_snake_beta",
        {"x", "bias", "alpha", "inv_beta", "channels", "rows"},
        {"y"},
        kBiasSnakeBetaBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& add_bias_residual_snake_beta_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_add_bias_residual_snake_beta",
        {"x", "bias", "residual", "alpha", "inv_beta", "channels", "rows"},
        {"h_out", "y_out"},
        kAddBiasResidualSnakeBetaBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& add_bias_layernorm_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_add_bias_layernorm",
        {"x", "bias", "res", "w", "ln_bias", "eps"},
        {"h_out", "normed"},
        kAddBiasLayerNormBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& causal_transpose_overlap_add_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_causal_transpose_overlap_add",
        {"y", "tail", "bias", "B", "F", "S", "O"},
        {"out_emit", "out_tail"},
        kCausalTransposeOverlapAddBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& causal_im2col_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_causal_im2col",
        {"input", "history", "B", "N", "C", "K", "DIL", "H"},
        {"out_columns", "out_next_history"},
        kCausalIm2colBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& add_scaled_bias_rmsnorm_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_add_scaled_bias_rmsnorm",
        {"x", "delta", "bias", "w", "eps", "res_scale"},
        {"h_out", "normed"},
        kAddScaledBiasRmsNormBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& stacked_gate_bias_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_stacked_gate_bias",
        {"stacked", "bias", "inter", "rows"},
        {"out"},
        kStackedGateBiasBody,
        "",
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
  }
  return kernel.value();
}

bool is_supported_float_dtype(mlx::core::Dtype dt) {
  return dt == mlx::core::float32 || dt == mlx::core::bfloat16 ||
      dt == mlx::core::float16;
}

uint8_t float_dtype_slot(mlx::core::Dtype dt) {
  if (dt == mlx::core::bfloat16) return 0u;
  if (dt == mlx::core::float16) return 1u;
  return 2u;
}

uint32_t f32_bits(float v) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

struct FusedPipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  bool initialized = false;
};

// ============================================================================
// Native MLX Custom Primitive: FusedSwigluStacked
// ============================================================================

struct SwigluStackedParams {
  uint64_t rows;
  uint32_t inter;
  uint32_t _pad0;
};
static_assert(
    sizeof(SwigluStackedParams) == 16,
    "SwigluStackedParams ABI mismatch");

enum class SwigluStackedKernel : uint8_t {
  Vec8Bf16 = 0,
  Vec8F16,
  Vec8F32,
  Vec4Bf16,
  Vec4F16,
  Vec4F32,
  ScalarBf16,
  ScalarF16,
  ScalarF32,
  Count,
};

const char* swiglu_stacked_symbol(SwigluStackedKernel k) {
  switch (k) {
    case SwigluStackedKernel::Vec8Bf16:
      return "mlx_node_swiglu_stacked_vec8_bf16";
    case SwigluStackedKernel::Vec8F16:
      return "mlx_node_swiglu_stacked_vec8_f16";
    case SwigluStackedKernel::Vec8F32:
      return "mlx_node_swiglu_stacked_vec8_f32";
    case SwigluStackedKernel::Vec4Bf16:
      return "mlx_node_swiglu_stacked_vec4_bf16";
    case SwigluStackedKernel::Vec4F16:
      return "mlx_node_swiglu_stacked_vec4_f16";
    case SwigluStackedKernel::Vec4F32:
      return "mlx_node_swiglu_stacked_vec4_f32";
    case SwigluStackedKernel::ScalarBf16:
      return "mlx_node_swiglu_stacked_scalar_bf16";
    case SwigluStackedKernel::ScalarF16:
      return "mlx_node_swiglu_stacked_scalar_f16";
    case SwigluStackedKernel::ScalarF32:
      return "mlx_node_swiglu_stacked_scalar_f32";
    case SwigluStackedKernel::Count:
      break;
  }
  return "";
}

SwigluStackedKernel swiglu_kernel_with_dtype(
    SwigluStackedKernel bf16_base,
    mlx::core::Dtype dt) {
  return static_cast<SwigluStackedKernel>(
      static_cast<uint8_t>(bf16_base) + float_dtype_slot(dt));
}

const FusedPipeEntry& try_get_swiglu_pipe_entry(
    mlx::core::metal::Device& d,
    SwigluStackedKernel k) {
  static constexpr size_t kCount =
      static_cast<size_t>(SwigluStackedKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<FusedPipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    MTL::ComputePipelineState* pipe = nullptr;
    try {
      auto* lib = d.get_library("mlx_node_swiglu_stacked_v1", [] {
        return std::string(kSwigluStackedSource);
      });
      pipe = d.get_kernel(swiglu_stacked_symbol(k), lib);
    } catch (const std::exception&) {
      pipe = nullptr;
    }
    entry.pipe = pipe;
    if (pipe) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
      entry.simd_width = static_cast<uint32_t>(pipe->threadExecutionWidth());
    }
    entry.initialized = true;
  }
  return entry;
}

const FusedPipeEntry* select_swiglu_pipe(
    mlx::core::metal::Device& d,
    mlx::core::Dtype dt,
    uint32_t inter,
    uint32_t& out_vec_width) {
  SwigluStackedKernel base = SwigluStackedKernel::ScalarBf16;
  uint32_t vec_width = 1u;
  if ((inter % 8u) == 0u) {
    base = SwigluStackedKernel::Vec8Bf16;
    vec_width = 8u;
  } else if ((inter % 4u) == 0u) {
    base = SwigluStackedKernel::Vec4Bf16;
    vec_width = 4u;
  }
  const auto& entry =
      try_get_swiglu_pipe_entry(d, swiglu_kernel_with_dtype(base, dt));
  if (!entry.pipe || entry.max_tg_threads < 32u) {
    return nullptr;
  }
  out_vec_width = vec_width;
  return &entry;
}

class FusedSwigluStacked final : public mlx::core::fast::Custom {
 public:
  explicit FusedSwigluStacked(mlx::core::Stream s)
      : Custom(
            s,
            [](std::vector<mlx::core::array> in)
                -> std::vector<mlx::core::array> {
              using namespace mlx::core;
              const auto& gu = in[0];
              const int64_t inter = gu.shape(-1) / 2;
              Shape start_g(gu.ndim(), 0);
              Shape end_g = gu.shape();
              end_g.back() = static_cast<ShapeElem>(inter);
              Shape start_u(gu.ndim(), 0);
              start_u.back() = static_cast<ShapeElem>(inter);
              Shape end_u = gu.shape();
              auto g = slice(gu, start_g, end_g);
              auto u = slice(gu, start_u, end_u);
              return {multiply(multiply(sigmoid(g), g), u)};
            }) {}

  DEFINE_NAME(FusedSwigluStacked)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.back() = out_shape.back() / 2;
    return {std::move(out_shape)};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[FusedSwigluStacked] Metal only.");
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

    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) {
      return;
    }

    const Dtype dt = bound[0].dtype();
    const uint32_t last_dim = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t inter = last_dim >> 1u;
    const uint64_t rows = bound[0].size() / static_cast<uint64_t>(last_dim);

    uint32_t vec_width = 1u;
    const FusedPipeEntry* chosen = select_swiglu_pipe(d, dt, inter, vec_width);
    if (!chosen) {
      throw std::runtime_error("[FusedSwigluStacked] Pipeline unavailable.");
    }

    const uint32_t width = inter / vec_width;
    const uint32_t max_tg =
        std::min<uint32_t>(256u, chosen->max_tg_threads & ~31u);
    const uint32_t aligned_width = ((width + 31u) / 32u) * 32u;
    uint32_t tg_x = (rows == 1u)
        ? std::min<uint32_t>(max_tg, std::min<uint32_t>(64u, aligned_width))
        : std::min<uint32_t>(max_tg, aligned_width);
    if (tg_x < 32u) {
      tg_x = 32u;
    }
    const uint32_t tg_y = (rows > 1u && tg_x < max_tg)
        ? std::max<uint32_t>(
              1u,
              std::min<uint32_t>(
                  static_cast<uint32_t>(std::min<uint64_t>(rows, 65535ull)),
                  max_tg / tg_x))
        : 1u;
    const size_t grid_x = static_cast<size_t>((width + tg_x - 1u) / tg_x);
    const size_t grid_y = static_cast<size_t>(
        std::min<uint64_t>((rows + tg_y - 1u) / tg_y, 65535ull));

    const SwigluStackedParams params{rows, inter, 0u};

    enc.set_compute_pipeline_state(chosen->pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(params, 2);
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, grid_y, 1u), MTL::Size(tg_x, tg_y, 1u));
  }
};

// ============================================================================
// Native MLX Custom Primitive: FusedPostNormAddPreNorm
// ============================================================================

struct PostNormAddPreNormParams {
  uint32_t rows;
  uint32_t axis;
  float eps_post;
  float eps_pre;
};
static_assert(
    sizeof(PostNormAddPreNormParams) == 16,
    "PostNormAddPreNormParams ABI mismatch");

enum class PostNormKernel : uint8_t {
  Vec8RegBf16 = 0,
  Vec8RegF16,
  Vec8RegF32,
  Vec4RegBf16,
  Vec4RegF16,
  Vec4RegF32,
  Vec4LoopBf16,
  Vec4LoopF16,
  Vec4LoopF32,
  ScalarBf16,
  ScalarF16,
  ScalarF32,
  Count,
};

const char* post_norm_symbol(PostNormKernel k) {
  switch (k) {
    case PostNormKernel::Vec8RegBf16:
      return "mlx_node_post_norm_add_pre_norm_vec8_reg_bf16";
    case PostNormKernel::Vec8RegF16:
      return "mlx_node_post_norm_add_pre_norm_vec8_reg_f16";
    case PostNormKernel::Vec8RegF32:
      return "mlx_node_post_norm_add_pre_norm_vec8_reg_f32";
    case PostNormKernel::Vec4RegBf16:
      return "mlx_node_post_norm_add_pre_norm_vec4_reg_bf16";
    case PostNormKernel::Vec4RegF16:
      return "mlx_node_post_norm_add_pre_norm_vec4_reg_f16";
    case PostNormKernel::Vec4RegF32:
      return "mlx_node_post_norm_add_pre_norm_vec4_reg_f32";
    case PostNormKernel::Vec4LoopBf16:
      return "mlx_node_post_norm_add_pre_norm_vec4_loop_bf16";
    case PostNormKernel::Vec4LoopF16:
      return "mlx_node_post_norm_add_pre_norm_vec4_loop_f16";
    case PostNormKernel::Vec4LoopF32:
      return "mlx_node_post_norm_add_pre_norm_vec4_loop_f32";
    case PostNormKernel::ScalarBf16:
      return "mlx_node_post_norm_add_pre_norm_scalar_bf16";
    case PostNormKernel::ScalarF16:
      return "mlx_node_post_norm_add_pre_norm_scalar_f16";
    case PostNormKernel::ScalarF32:
      return "mlx_node_post_norm_add_pre_norm_scalar_f32";
    case PostNormKernel::Count:
      break;
  }
  return "";
}

PostNormKernel post_norm_kernel_with_dtype(
    PostNormKernel bf16_base,
    mlx::core::Dtype dt) {
  return static_cast<PostNormKernel>(
      static_cast<uint8_t>(bf16_base) + float_dtype_slot(dt));
}

const FusedPipeEntry& try_get_post_norm_pipe_entry(
    mlx::core::metal::Device& d,
    PostNormKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(PostNormKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<FusedPipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    MTL::ComputePipelineState* pipe = nullptr;
    try {
      auto* lib = d.get_library("mlx_node_post_norm_add_pre_norm_v1", [] {
        return std::string(kPostNormAddPreNormSource);
      });
      pipe = d.get_kernel(post_norm_symbol(k), lib);
    } catch (const std::exception&) {
      pipe = nullptr;
    }
    entry.pipe = pipe;
    if (pipe) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
      entry.simd_width = static_cast<uint32_t>(pipe->threadExecutionWidth());
    }
    entry.initialized = true;
  }
  return entry;
}

inline bool post_norm_pipe_ok(
    const FusedPipeEntry& entry,
    uint32_t min_tg_threads) {
  return entry.pipe != nullptr && entry.simd_width == 32u &&
      entry.max_tg_threads >= min_tg_threads;
}

const FusedPipeEntry* select_post_norm_pipe(
    mlx::core::metal::Device& d,
    mlx::core::Dtype dt,
    uint32_t axis,
    uint32_t& out_lsize) {
  if ((axis % 8u) == 0u && axis <= 8192u) {
    const uint32_t axis8 = axis >> 3u;
    const uint32_t want_lsize = ((axis8 + 31u) / 32u) * 32u;
    const auto& entry = try_get_post_norm_pipe_entry(
        d, post_norm_kernel_with_dtype(PostNormKernel::Vec8RegBf16, dt));
    if (post_norm_pipe_ok(entry, want_lsize)) {
      out_lsize = want_lsize;
      return &entry;
    }
  }
  if ((axis % 4u) == 0u && axis <= 8192u) {
    const uint32_t axis4 = axis >> 2u;
    const uint32_t min_threads = (axis4 <= 1024u) ? axis4 : ((axis4 + 1u) >> 1u);
    const uint32_t want_lsize = ((min_threads + 31u) / 32u) * 32u;
    const auto& entry = try_get_post_norm_pipe_entry(
        d, post_norm_kernel_with_dtype(PostNormKernel::Vec4RegBf16, dt));
    if (post_norm_pipe_ok(entry, want_lsize)) {
      out_lsize = want_lsize;
      return &entry;
    }
  }
  if ((axis % 4u) == 0u) {
    const auto& entry = try_get_post_norm_pipe_entry(
        d, post_norm_kernel_with_dtype(PostNormKernel::Vec4LoopBf16, dt));
    if (post_norm_pipe_ok(entry, 32u)) {
      const uint32_t max_sgs =
          std::min<uint32_t>(32u, entry.max_tg_threads / 32u);
      const uint32_t axis4 = axis >> 2u;
      const uint32_t want_sgs = std::max<uint32_t>(
          1u, std::min<uint32_t>(max_sgs, (axis4 + 31u) / 32u));
      out_lsize = want_sgs * 32u;
      return &entry;
    }
  }
  const auto& scalar_entry = try_get_post_norm_pipe_entry(
      d, post_norm_kernel_with_dtype(PostNormKernel::ScalarBf16, dt));
  if (!post_norm_pipe_ok(scalar_entry, 32u)) {
    return nullptr;
  }
  const uint32_t max_sgs =
      std::min<uint32_t>(32u, scalar_entry.max_tg_threads / 32u);
  const uint32_t want_sgs =
      std::max<uint32_t>(1u, std::min<uint32_t>(max_sgs, (axis + 31u) / 32u));
  out_lsize = want_sgs * 32u;
  return &scalar_entry;
}

class FusedPostNormAddPreNorm final : public mlx::core::fast::Custom {
 public:
  FusedPostNormAddPreNorm(mlx::core::Stream s, float eps_post, float eps_pre)
      : Custom(
            s,
            [eps_post, eps_pre](std::vector<mlx::core::array> in)
                -> std::vector<mlx::core::array> {
              using namespace mlx::core;
              auto post = fast::rms_norm(in[1], in[2], eps_post);
              auto h = add(in[0], post);
              auto normed = fast::rms_norm(h, in[3], eps_pre);
              return {std::move(h), std::move(normed)};
            }),
        eps_post_(eps_post),
        eps_pre_(eps_pre) {}

  DEFINE_NAME(FusedPostNormAddPreNorm)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const FusedPostNormAddPreNorm&>(other);
    return f32_bits(eps_post_) == f32_bits(rhs.eps_post_) &&
        f32_bits(eps_pre_) == f32_bits(rhs.eps_pre_);
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("[FusedPostNormAddPreNorm] Metal only.");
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

    if (bound[0].size() == 0) {
      for (auto& o : outputs) {
        o.set_data(allocator::malloc(0));
      }
      return;
    }

    // Multi-output `array::make_arrays` retains sibling references on inputs,
    // so allocate fresh outputs directly.
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));

    const Dtype dt = bound[0].dtype();
    const uint32_t axis = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t rows =
        static_cast<uint32_t>(bound[0].size() / static_cast<size_t>(axis));

    uint32_t lsize = 32u;
    const FusedPipeEntry* chosen = select_post_norm_pipe(d, dt, axis, lsize);
    if (!chosen) {
      throw std::runtime_error(
          "[FusedPostNormAddPreNorm] Pipeline unavailable.");
    }

    const PostNormAddPreNormParams params{rows, axis, eps_post_, eps_pre_};

    enc.set_compute_pipeline_state(chosen->pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    enc.set_input_array(bound[2], 2);
    enc.set_input_array(bound[3], 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_bytes(params, 6);

    const size_t grid_x =
        static_cast<size_t>(std::min<uint32_t>(rows, 1048576u));
    enc.dispatch_threadgroups(
        MTL::Size(grid_x, 1u, 1u), MTL::Size(lsize, 1u, 1u));
  }

 private:
  float eps_post_;
  float eps_pre_;
};

}  // namespace
#endif

namespace mlx_node_internal {

#ifdef MLX_NODE_METAL_ENABLED
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_rmsnorm_metal(const mlx::core::array& x,
                        const mlx::core::array& res,
                        const mlx::core::array& w,
                        const mlx::core::array& eps,
                        int rows,
                        int axis) {
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  static auto kernel = mlx::core::fast::metal_kernel(
      "add_rmsnorm", {"x", "res", "w", "eps"}, {"h_out", "normed"},
#include "metal/common/add_rmsnorm.metal.inc"
  );
  // Mirror normalization.cpp's threadgroup sizing so the element mapping
  // matches rms_single_row (axis <= 4096) or rms_looped (above) exactly.
  constexpr int n_reads = 4;
  const int lsize = axis <= 4096
      ? ((axis + n_reads - 1) / n_reads + 31) / 32 * 32
      : 1024;
  auto outs = kernel({x, res, w, eps}, {x.shape(), x.shape()}, {dt, dt},
                     {lsize, rows, 1}, {lsize, 1, 1},
                     {{"T", dt}, {"AXIS", axis}}, std::nullopt, false,
                     mlx::core::Device::gpu);
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<mlx::core::array> snake_beta_metal(
    const mlx::core::array& x,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_float_dtype(dt) || x.ndim() < 1 || x.size() == 0) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 || ch64 > 65535 * 256 ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 || rows64 > static_cast<uint64_t>(INT32_MAX)) {
    return std::nullopt;
  }
  const int channels = static_cast<int>(ch64);
  const int rows_grid = static_cast<int>(std::min<uint64_t>(rows64, 65535));
  const int tg_x = std::min(256, channels);
  const int tg_y = tg_x < 256 ? std::min(rows_grid, 256 / tg_x) : 1;
  Dtype p_dt = float32;
  array a_in = alpha;
  array ib_in = inv_beta;
  if (alpha.dtype() == inv_beta.dtype() && is_supported_float_dtype(alpha.dtype())) {
    p_dt = alpha.dtype();
  } else {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  auto outs = snake_beta_kernel()(
      {x, a_in, ib_in, array(channels, int32),
       array(static_cast<uint32_t>(rows64), uint32)},
      {x.shape()}, {dt}, {channels, rows_grid, 1}, {tg_x, tg_y, 1},
      {{"T", dt}, {"P", p_dt}}, std::nullopt, false,
      default_stream(Device::gpu));
  return std::move(outs[0]);
}

std::optional<mlx::core::array> bias_snake_beta_metal(
    const mlx::core::array& x,
    const mlx::core::array& bias,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_float_dtype(dt) || x.ndim() < 1 || x.size() == 0 ||
      bias.dtype() != dt) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 || ch64 > 65535 * 256 ||
      bias.size() != static_cast<size_t>(ch64) ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 || rows64 > static_cast<uint64_t>(INT32_MAX)) {
    return std::nullopt;
  }
  const int channels = static_cast<int>(ch64);
  const int rows_grid = static_cast<int>(std::min<uint64_t>(rows64, 65535));
  const int tg_x = std::min(256, channels);
  const int tg_y = tg_x < 256 ? std::min(rows_grid, 256 / tg_x) : 1;
  Dtype p_dt = float32;
  array a_in = alpha;
  array ib_in = inv_beta;
  if (alpha.dtype() == inv_beta.dtype() && is_supported_float_dtype(alpha.dtype())) {
    p_dt = alpha.dtype();
  } else {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  auto outs = bias_snake_beta_kernel()(
      {x, bias, a_in, ib_in, array(channels, int32),
       array(static_cast<uint32_t>(rows64), uint32)},
      {x.shape()}, {dt}, {channels, rows_grid, 1}, {tg_x, tg_y, 1},
      {{"T", dt}, {"P", p_dt}}, std::nullopt, false,
      default_stream(Device::gpu));
  return std::move(outs[0]);
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
add_bias_residual_snake_beta_metal(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& residual,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_float_dtype(dt) || x.ndim() < 1 || x.size() == 0 ||
      residual.shape() != x.shape() || residual.dtype() != dt) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 || ch64 > 65535 * 256 ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->size() != static_cast<size_t>(ch64) ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 || rows64 > static_cast<uint64_t>(INT32_MAX)) {
    return std::nullopt;
  }
  const int channels = static_cast<int>(ch64);
  const int rows_grid = static_cast<int>(std::min<uint64_t>(rows64, 65535));
  const int tg_x = std::min(256, channels);
  const int tg_y = tg_x < 256 ? std::min(rows_grid, 256 / tg_x) : 1;
  const array& b_in = has_bias ? *bias_opt : x;
  Dtype p_dt = float32;
  array a_in = alpha;
  array ib_in = inv_beta;
  if (alpha.dtype() == inv_beta.dtype() && is_supported_float_dtype(alpha.dtype())) {
    p_dt = alpha.dtype();
  } else {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  auto outs = add_bias_residual_snake_beta_kernel()(
      {x, b_in, residual, a_in, ib_in, array(channels, int32),
       array(static_cast<uint32_t>(rows64), uint32)},
      {x.shape(), x.shape()}, {dt, dt}, {channels, rows_grid, 1},
      {tg_x, tg_y, 1}, {{"T", dt}, {"P", p_dt}, {"HAS_BIAS", has_bias}},
      std::nullopt, false, default_stream(Device::gpu));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_bias_layernorm_metal(const mlx::core::array& x,
                               const mlx::core::array* bias_opt,
                               const mlx::core::array& res,
                               const mlx::core::array& w,
                               const mlx::core::array* ln_bias_opt,
                               float eps_f32,
                               int rows,
                               int axis) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  if (axis < 1 || axis > 4096 || rows < 1 || rows > 65535) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  const bool has_bias = bias_opt != nullptr;
  const bool has_ln_bias = ln_bias_opt != nullptr;
  const array& b_in = has_bias ? *bias_opt : w;
  const array& lb_in = has_ln_bias ? *ln_bias_opt : w;
  constexpr int n_reads = 4;
  const int lsize = ((axis + n_reads - 1) / n_reads + 31) / 32 * 32;
  auto outs = add_bias_layernorm_kernel()(
      {x, b_in, res, w, lb_in, array(eps_f32, float32)},
      {x.shape(), x.shape()}, {dt, dt},
      {lsize, rows, 1}, {lsize, 1, 1},
      {{"T", dt}, {"AXIS", axis}, {"HAS_BIAS", has_bias},
       {"HAS_LN_BIAS", has_ln_bias}},
      std::nullopt, false, default_stream(Device::gpu));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_transpose_overlap_add_metal(const mlx::core::array& y,
                                   const mlx::core::array* tail_opt,
                                   const mlx::core::array* bias_opt) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = y.dtype();
  if (!is_supported_float_dtype(dt) || y.ndim() != 5 || y.shape(2) != 2) {
    return std::nullopt;
  }
  const int64_t B = y.shape(0);
  const int64_t F = y.shape(1);
  const int64_t S = y.shape(3);
  const int64_t O = y.shape(4);
  if (B < 1 || F < 1 || S < 1 || O < 1 || B > INT32_MAX || F > INT32_MAX ||
      S > 65535 || O > 65535 * 256 || F * S > INT32_MAX) {
    return std::nullopt;
  }
  const bool has_tail = tail_opt != nullptr;
  const bool has_bias = bias_opt != nullptr;
  if (has_tail) {
    if (tail_opt->ndim() != 3 || tail_opt->shape(0) != B ||
        tail_opt->shape(1) != S || tail_opt->shape(2) != O ||
        tail_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  if (has_bias) {
    if (bias_opt->size() != static_cast<size_t>(O) || bias_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  const array& tail_in = has_tail ? *tail_opt : y;
  const array& bias_in = has_bias ? *bias_opt : y;
  const int f_grid = static_cast<int>(std::min<int64_t>(F, 65535));
  const int tg_x = std::min<int>(256, static_cast<int>(O));
  const int tg_y = tg_x < 256 ? std::min<int>(static_cast<int>(S), 256 / tg_x) : 1;
  const int tg_z = (tg_x * tg_y) < 256
      ? std::min<int>(f_grid, 256 / (tg_x * tg_y))
      : 1;
  auto outs = causal_transpose_overlap_add_kernel()(
      {y, tail_in, bias_in, array(static_cast<int32_t>(B), int32),
       array(static_cast<int32_t>(F), int32),
       array(static_cast<int32_t>(S), int32),
       array(static_cast<int32_t>(O), int32)},
      {Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(F * S),
             static_cast<ShapeElem>(O)},
       Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(S),
             static_cast<ShapeElem>(O)}},
      {dt, dt}, {static_cast<int>(O), static_cast<int>(S), f_grid},
      {tg_x, tg_y, tg_z},
      {{"T", dt}, {"HAS_TAIL", has_tail}, {"HAS_BIAS", has_bias},
       {"BATCH1", B == 1}},
      std::nullopt, false, default_stream(Device::gpu));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_im2col_metal(const mlx::core::array& input,
                    const mlx::core::array* history_opt,
                    int32_t kernel,
                    int32_t dilation) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = input.dtype();
  if (!is_supported_float_dtype(dt) || input.ndim() != 3 || kernel < 2 ||
      dilation < 1) {
    return std::nullopt;
  }
  const int64_t B = input.shape(0);
  const int64_t N = input.shape(1);
  const int64_t C = input.shape(2);
  const int64_t H = static_cast<int64_t>(kernel - 1) * static_cast<int64_t>(dilation);
  if (B < 1 || N < 1 || C < 1 || H < 1 || B > 65535 || N > INT32_MAX ||
      C > 65535 * 256 || H > INT32_MAX || B * N > INT32_MAX ||
      static_cast<int64_t>(kernel) * C > INT32_MAX) {
    return std::nullopt;
  }
  const bool has_history = history_opt != nullptr;
  if (has_history) {
    if (history_opt->ndim() != 3 || history_opt->shape(0) != B ||
        history_opt->shape(1) != H || history_opt->shape(2) != C ||
        history_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  const array& hist_in = has_history ? *history_opt : input;
  const int rows_grid = static_cast<int>(std::min<int64_t>(std::max(N, H), 65535));
  const int tg_x = std::min<int>(256, static_cast<int>(C));
  const int tg_y = tg_x < 256 ? std::min<int>(rows_grid, 256 / tg_x) : 1;
  auto outs = causal_im2col_kernel()(
      {input, hist_in, array(static_cast<int32_t>(B), int32),
       array(static_cast<int32_t>(N), int32),
       array(static_cast<int32_t>(C), int32), array(kernel, int32),
       array(dilation, int32), array(static_cast<int32_t>(H), int32)},
      {Shape{static_cast<ShapeElem>(B * N),
             static_cast<ShapeElem>(static_cast<int64_t>(kernel) * C)},
       Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
             static_cast<ShapeElem>(C)}},
      {dt, dt}, {static_cast<int>(C), rows_grid, static_cast<int>(B)},
      {tg_x, tg_y, 1}, {{"T", dt}, {"HAS_HISTORY", has_history}}, std::nullopt,
      false, default_stream(Device::gpu));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<mlx::core::array> swiglu_from_stacked_metal(
    const mlx::core::array& gate_up) {
  using namespace mlx::core;
  if (!metal_gpu_active() || detail::in_grad_tracing()) {
    return std::nullopt;
  }
  const auto dt = gate_up.dtype();
  if (!is_supported_float_dtype(dt) || gate_up.ndim() < 1 ||
      gate_up.size() == 0) {
    return std::nullopt;
  }
  const int64_t last_dim = gate_up.shape(-1);
  if (last_dim < 2 || (last_dim % 2) != 0) {
    return std::nullopt;
  }
  const int64_t inter64 = last_dim / 2;
  const uint64_t rows64 = gate_up.size() / static_cast<size_t>(last_dim);
  if (inter64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      rows64 < 1) {
    return std::nullopt;
  }
  auto s = default_stream(Device::gpu);
  auto& d = metal::device(s.device);
  uint32_t vec_width = 1u;
  if (!select_swiglu_pipe(d, dt, static_cast<uint32_t>(inter64), vec_width)) {
    return std::nullopt;
  }
  Shape out_shape = gate_up.shape();
  out_shape.back() = static_cast<ShapeElem>(inter64);
  return array(
      std::move(out_shape),
      dt,
      std::make_shared<FusedSwigluStacked>(s),
      {gate_up});
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_scaled_bias_rmsnorm_metal(const mlx::core::array& x,
                                    const mlx::core::array& delta,
                                    const mlx::core::array* bias_opt,
                                    const mlx::core::array& w,
                                    float eps_f32,
                                    float res_scale,
                                    int rows,
                                    int axis) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_float_dtype(dt) || rows < 1 || rows > 4096 || axis < 1) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  const bool has_scale = (res_scale != 1.0f);
  array bias_in = has_bias ? *bias_opt : zeros({1}, dt);
  constexpr int n_reads = 4;
  const int lsize = axis <= 4096
      ? ((axis + n_reads - 1) / n_reads + 31) / 32 * 32
      : 1024;
  auto outs = add_scaled_bias_rmsnorm_kernel()(
      {x, delta, bias_in, w, array(eps_f32, float32), array(res_scale, float32)},
      {x.shape(), x.shape()}, {dt, dt},
      {lsize, rows, 1}, {lsize, 1, 1},
      {{"T", dt}, {"AXIS", axis}, {"HAS_BIAS", has_bias}, {"HAS_SCALE", has_scale}},
      std::nullopt, false, default_stream(Device::gpu));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<mlx::core::array> stacked_gate_bias_metal(
    const mlx::core::array& stacked,
    const mlx::core::array* bias_opt,
    bool is_swiglu) {
  using namespace mlx::core;
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = stacked.dtype();
  if (!is_supported_float_dtype(dt) || stacked.ndim() < 1 || stacked.size() == 0) {
    return std::nullopt;
  }
  const int64_t last_dim = stacked.shape(-1);
  if (last_dim < 2 || (last_dim % 2) != 0) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->ndim() != 1 || bias_opt->shape(0) != last_dim ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  const int64_t inter64 = last_dim / 2;
  const uint64_t rows64 = stacked.size() / static_cast<size_t>(last_dim);
  if (inter64 > 65535 * 256 || rows64 < 1 ||
      rows64 > static_cast<uint64_t>(INT32_MAX)) {
    return std::nullopt;
  }
  Shape out_shape = stacked.shape();
  out_shape.back() = static_cast<ShapeElem>(inter64);
  const int inter = static_cast<int>(inter64);
  const int rows_grid = static_cast<int>(std::min<uint64_t>(rows64, 65535));
  const int tg_x = std::min(256, inter);
  const int tg_y = tg_x < 256 ? std::min(rows_grid, 256 / tg_x) : 1;
  array bias_in = has_bias ? *bias_opt : zeros({1}, dt);
  auto outs = stacked_gate_bias_kernel()(
      {stacked, bias_in, array(inter, int32),
       array(static_cast<uint32_t>(rows64), uint32)},
      {std::move(out_shape)}, {dt}, {inter, rows_grid, 1}, {tg_x, tg_y, 1},
      {{"T", dt}, {"IS_SWIGLU", is_swiglu}, {"HAS_BIAS", has_bias}},
      std::nullopt, false, default_stream(Device::gpu));
  return std::move(outs[0]);
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_post_norm_add_pre_norm_metal(const mlx::core::array& x,
                                   const mlx::core::array& delta,
                                   const mlx::core::array& w_post,
                                   const mlx::core::array& w_pre,
                                   float eps_post,
                                   float eps_pre,
                                   int rows,
                                   int axis) {
  using namespace mlx::core;
  if (!metal_gpu_active() || detail::in_grad_tracing()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_float_dtype(dt) || rows < 1 || axis < 1) {
    return std::nullopt;
  }
  auto s = default_stream(Device::gpu);
  auto& d = metal::device(s.device);
  uint32_t lsize = 0u;
  if (!select_post_norm_pipe(d, dt, static_cast<uint32_t>(axis), lsize)) {
    return std::nullopt;
  }
  auto prim = std::make_shared<FusedPostNormAddPreNorm>(s, eps_post, eps_pre);
  auto outs = array::make_arrays(
      {x.shape(), x.shape()},
      {dt, dt},
      std::move(prim),
      {x, delta, w_post, w_pre});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}
#else
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_rmsnorm_metal(const mlx::core::array&,
                        const mlx::core::array&,
                        const mlx::core::array&,
                        const mlx::core::array&,
                        int,
                        int) {
  return std::nullopt;
}

std::optional<mlx::core::array> snake_beta_metal(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<mlx::core::array> bias_snake_beta_metal(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
add_bias_residual_snake_beta_metal(
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_bias_layernorm_metal(const mlx::core::array&,
                               const mlx::core::array*,
                               const mlx::core::array&,
                               const mlx::core::array&,
                               const mlx::core::array*,
                               float,
                               int,
                               int) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_transpose_overlap_add_metal(const mlx::core::array&,
                                   const mlx::core::array*,
                                   const mlx::core::array*) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_im2col_metal(const mlx::core::array&,
                    const mlx::core::array*,
                    int32_t,
                    int32_t) {
  return std::nullopt;
}

std::optional<mlx::core::array> swiglu_from_stacked_metal(
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_scaled_bias_rmsnorm_metal(const mlx::core::array&,
                                    const mlx::core::array&,
                                    const mlx::core::array*,
                                    const mlx::core::array&,
                                    float,
                                    float,
                                    int,
                                    int) {
  return std::nullopt;
}

std::optional<mlx::core::array> stacked_gate_bias_metal(
    const mlx::core::array&,
    const mlx::core::array*,
    bool) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_post_norm_add_pre_norm_metal(const mlx::core::array&,
                                   const mlx::core::array&,
                                   const mlx::core::array&,
                                   const mlx::core::array&,
                                   float,
                                   float,
                                   int,
                                   int) {
  return std::nullopt;
}
#endif

}  // namespace mlx_node_internal
