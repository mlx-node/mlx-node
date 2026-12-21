#include "mlx_common.h"

#include <mutex>
#include <optional>
#include <utility>

#ifdef MLX_NODE_METAL_ENABLED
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

const char* kSwigluStackedBody =
#include "metal/common/swiglu_stacked.metal.inc"
    ;

const char* kAddScaledBiasRmsNormBody =
#include "metal/common/add_scaled_bias_rmsnorm.metal.inc"
    ;

const char* kStackedGateBiasBody =
#include "metal/common/stacked_gate_bias.metal.inc"
    ;

const char* kPostNormAddPreNormBody =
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

mlx::core::fast::CustomKernelFunction& swiglu_stacked_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_swiglu_stacked",
        {"gate_up", "inter", "rows"},
        {"out"},
        kSwigluStackedBody,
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

mlx::core::fast::CustomKernelFunction& post_norm_add_pre_norm_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_post_norm_add_pre_norm",
        {"x", "delta", "w_post", "w_pre", "eps_post", "eps_pre"},
        {"h_out", "normed"},
        kPostNormAddPreNormBody,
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
  if (!metal_gpu_active()) {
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
  if (inter64 > 65535 * 256 || rows64 < 1 ||
      rows64 > static_cast<uint64_t>(INT32_MAX)) {
    return std::nullopt;
  }
  Shape out_shape = gate_up.shape();
  out_shape.back() = static_cast<ShapeElem>(inter64);
  const int inter = static_cast<int>(inter64);
  const int rows_grid = static_cast<int>(std::min<uint64_t>(rows64, 65535));
  const int tg_x = std::min(256, inter);
  const int tg_y = tg_x < 256 ? std::min(rows_grid, 256 / tg_x) : 1;
  auto outs = swiglu_stacked_kernel()(
      {gate_up, array(inter, int32),
       array(static_cast<uint32_t>(rows64), uint32)},
      {std::move(out_shape)}, {dt}, {inter, rows_grid, 1}, {tg_x, tg_y, 1},
      {{"T", dt}}, std::nullopt, false, default_stream(Device::gpu));
  return std::move(outs[0]);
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
  if (!metal_gpu_active()) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_float_dtype(dt) || rows < 1 || rows > 65535 || axis < 1) {
    return std::nullopt;
  }
  constexpr int n_reads = 8;
  const int lsize = axis <= 8192
      ? ((axis + n_reads - 1) / n_reads + 31) / 32 * 32
      : 1024;
  auto outs = post_norm_add_pre_norm_kernel()(
      {x, delta, w_post, w_pre, array(eps_post, float32),
       array(eps_pre, float32)},
      {x.shape(), x.shape()}, {dt, dt},
      {lsize, rows, 1}, {lsize, 1, 1},
      {{"T", dt}, {"AXIS", axis}},
      std::nullopt, false, default_stream(Device::gpu));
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
