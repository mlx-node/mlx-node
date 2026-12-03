// Per-32 symmetric int8 GDN recurrent state codec (Splash StateCodec 1.7.0+
// parity): one int8 code per float32 element and one BF16 scale per 32-element
// block along the last axis (`scale = max|x| * (1.0f / 127.0f)` rounded to
// BF16, or quiet NaN `0x7fc0` if any element in the block is NaN/Inf so
// non-finite state never restores finite). Both kernels are fast::metal_kernel
// JIT kernels cached per process, with an exact MLX-op fallback for hosts
// without Metal (CPU/CUDA) and a reference export for bit-exact testing.

#include "mlx_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace {

constexpr int kBlockSize = 32;

const char *kQuantizeBody =
#include "metal/common/state_codec_quantize.metal.inc"
    ;

const char *kDequantizeBody =
#include "metal/common/state_codec_dequantize.metal.inc"
    ;

mlx::core::fast::CustomKernelFunction &quantize_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_state_codec_quantize_f32",
        /* input_names  */ {"x", "num_blocks"},
        /* output_names */ {"codes", "scales"},
        /* source       */ kQuantizeBody,
        /* header       */ "",
        /* ensure_row_contiguous */ true,
        /* atomic_outputs        */ false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction &dequantize_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_state_codec_dequantize_f32",
        /* input_names  */ {"codes", "scales", "num_blocks"},
        /* output_names */ {"out"},
        /* source       */ kDequantizeBody,
        /* header       */ "",
        /* ensure_row_contiguous */ true,
        /* atomic_outputs        */ false);
  }
  return kernel.value();
}

void validate_quantize_input(const mlx::core::array &x) {
  if (x.dtype() != mlx::core::float32) {
    throw std::invalid_argument(
        "state_codec quantize input must be float32");
  }
  if (x.ndim() < 1) {
    throw std::invalid_argument(
        "state_codec quantize input must have ndim >= 1");
  }
  const int last_dim = x.shape(-1);
  if (last_dim <= 0 || (last_dim % kBlockSize) != 0) {
    throw std::invalid_argument(
        "state_codec quantize input last dimension must be a positive multiple of 32");
  }
  const size_t num_blocks = x.size() / static_cast<size_t>(kBlockSize);
  if (num_blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "state_codec quantize block count exceeds int32 limit");
  }
}

void validate_dequantize_inputs(const mlx::core::array &codes,
                                const mlx::core::array &scales) {
  if (codes.dtype() != mlx::core::int8) {
    throw std::invalid_argument(
        "state_codec dequantize codes must be int8");
  }
  if (scales.dtype() != mlx::core::bfloat16) {
    throw std::invalid_argument(
        "state_codec dequantize scales must be bfloat16");
  }
  if (codes.ndim() < 1 || scales.ndim() != codes.ndim()) {
    throw std::invalid_argument(
        "state_codec dequantize codes and scales must have matching ndim >= 1");
  }
  const int last_dim = codes.shape(-1);
  if (last_dim <= 0 || (last_dim % kBlockSize) != 0) {
    throw std::invalid_argument(
        "state_codec dequantize codes last dimension must be a positive multiple of 32");
  }
  for (int axis = 0; axis < static_cast<int>(codes.ndim()) - 1; ++axis) {
    if (codes.shape(axis) != scales.shape(axis)) {
      throw std::invalid_argument(
          "state_codec dequantize codes and scales leading dimensions must match");
    }
  }
  if (scales.shape(-1) != last_dim / kBlockSize) {
    throw std::invalid_argument(
        "state_codec dequantize scales last dimension must equal codes.shape(-1) / 32");
  }
  if (scales.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "state_codec dequantize block count exceeds int32 limit");
  }
}

bool metal_gpu() {
  return mlx::core::metal::is_available() &&
         mlx::core::default_device() == mlx::core::Device::gpu;
}

// Exact MLX-op form of the quantizer (hosts without Metal, and the reference
// the unit tests compare the Metal kernel against): identical bit-magnitude
// NaN/Inf detection (`0x7fc0` quiet NaN BF16 scale), identical BF16 scale
// rounding, and identical round-to-nearest-even int8 coding.
std::pair<mlx::core::array, mlx::core::array>
quantize_f32_fallback(const mlx::core::array &x) {
  using namespace mlx::core;
  validate_quantize_input(x);
  Shape orig_shape = x.shape();
  Shape scales_shape = orig_shape;
  scales_shape.back() /= kBlockSize;
  if (x.size() == 0) {
    return {zeros(orig_shape, int8), zeros(scales_shape, bfloat16)};
  }
  Shape grouped_shape = scales_shape;
  grouped_shape.push_back(kBlockSize);
  array xc = contiguous(x);
  array xg = reshape(xc, grouped_shape);
  array mag = bitwise_and(view(xg, uint32), array(0x7fffffffu, uint32));
  array amax_bits = max(mag, -1, /* keepdims */ true);
  array finite = less(amax_bits, array(0x7f800000u, uint32));
  array amax_f32 = view(where(finite, amax_bits, array(0u, uint32)), float32);
  array finite_scale =
      astype(multiply(amax_f32, array(1.0f / 127.0f, float32)), bfloat16);
  array qnan_scale =
      view(array(static_cast<uint16_t>(0x7fc0u), uint16), bfloat16);
  array scales_kd = where(finite, finite_scale, qnan_scale);
  array wide = astype(scales_kd, float32);
  array pos_scale = logical_and(finite, greater(wide, array(0.0f, float32)));
  array safe_wide = where(pos_scale, wide, array(1.0f, float32));
  array safe_x = where(pos_scale, xg, array(0.0f, float32));
  array q_f32 = clip(round(divide(safe_x, safe_wide)),
                     array(-127.0f, float32), array(127.0f, float32));
  array codes =
      reshape(astype(where(pos_scale, q_f32, array(0.0f, float32)), int8),
              orig_shape);
  array scales = reshape(scales_kd, scales_shape);
  return {codes, scales};
}

mlx::core::array dequantize_f32_fallback(const mlx::core::array &codes,
                                         const mlx::core::array &scales) {
  using namespace mlx::core;
  validate_dequantize_inputs(codes, scales);
  Shape orig_shape = codes.shape();
  if (codes.size() == 0) {
    return zeros(orig_shape, float32);
  }
  Shape grouped_shape = scales.shape();
  grouped_shape.push_back(kBlockSize);
  array cg = reshape(contiguous(codes), grouped_shape);
  array sc = expand_dims(contiguous(scales), -1);
  array s_bits =
      bitwise_and(view(sc, uint16), array(static_cast<uint16_t>(0x7fffu), uint16));
  array non_finite =
      greater_equal(s_bits, array(static_cast<uint16_t>(0x7f80u), uint16));
  array qnan_f32 = view(array(0x7fc00000u, uint32), float32);
  array prod = multiply(astype(cg, float32), astype(sc, float32));
  return reshape(where(non_finite, qnan_f32, prod), orig_shape);
}

std::pair<mlx::core::array, mlx::core::array>
quantize_f32(const mlx::core::array &x) {
  using namespace mlx::core;
  validate_quantize_input(x);
  Shape orig_shape = x.shape();
  Shape scales_shape = orig_shape;
  scales_shape.back() /= kBlockSize;
  if (x.size() == 0) {
    return {zeros(orig_shape, int8), zeros(scales_shape, bfloat16)};
  }
  if (!metal_gpu()) {
    return quantize_f32_fallback(x);
  }
  const int num_blocks = static_cast<int>(x.size() / kBlockSize);
  array num_blocks_arr(num_blocks, int32);
  const int groups = (num_blocks + 7) / 8;
  std::tuple<int, int, int> grid{256, std::max(groups, 1), 1};
  std::tuple<int, int, int> threadgroup{256, 1, 1};
  auto results = quantize_kernel()(
      {x, num_blocks_arr},
      /* output_shapes */ {orig_shape, scales_shape},
      /* output_dtypes */ {int8, bfloat16}, grid, threadgroup,
      /* template_args */ {}, /* init_value */ std::nullopt,
      /* verbose */ false, default_stream(Device::gpu));
  return {results[0], results[1]};
}

mlx::core::array dequantize_f32(const mlx::core::array &codes,
                                const mlx::core::array &scales) {
  using namespace mlx::core;
  validate_dequantize_inputs(codes, scales);
  Shape orig_shape = codes.shape();
  if (codes.size() == 0) {
    return zeros(orig_shape, float32);
  }
  if (!metal_gpu()) {
    return dequantize_f32_fallback(codes, scales);
  }
  const int num_blocks = static_cast<int>(scales.size());
  array num_blocks_arr(num_blocks, int32);
  const int groups = (num_blocks + 7) / 8;
  std::tuple<int, int, int> grid{256, std::max(groups, 1), 1};
  std::tuple<int, int, int> threadgroup{256, 1, 1};
  auto results = dequantize_kernel()(
      {codes, scales, num_blocks_arr},
      /* output_shapes */ {orig_shape},
      /* output_dtypes */ {float32}, grid, threadgroup,
      /* template_args */ {}, /* init_value */ std::nullopt,
      /* verbose */ false, default_stream(Device::gpu));
  return results[0];
}

} // namespace

// Float32 `[..., D]` (D > 0, D % 32 == 0) -> int8 codes (`*out_codes`) and
// BF16 scales `[..., D/32]` (`*out_scales`). 0 on success; -1 on error.
extern "C" int mlx_state_codec_quantize_f32(mlx_array *x,
                                            mlx_array **out_codes,
                                            mlx_array **out_scales) {
  if (!x || !out_codes || !out_scales) {
    std::fprintf(stderr, "mlx_state_codec_quantize_f32: null pointer argument\n");
    return -1;
  }
  try {
    auto [codes, scales] = quantize_f32(*reinterpret_cast<array *>(x));
    *out_codes = reinterpret_cast<mlx_array *>(new array(std::move(codes)));
    *out_scales = reinterpret_cast<mlx_array *>(new array(std::move(scales)));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_state_codec_quantize_f32: %s\n", e.what());
    return -1;
  } catch (...) {
    std::fprintf(stderr, "mlx_state_codec_quantize_f32: unknown exception\n");
    return -1;
  }
}

// Reference MLX-op form of the quantizer (bit-exact unit tests).
extern "C" int mlx_state_codec_quantize_f32_reference(mlx_array *x,
                                                      mlx_array **out_codes,
                                                      mlx_array **out_scales) {
  if (!x || !out_codes || !out_scales) {
    std::fprintf(
        stderr,
        "mlx_state_codec_quantize_f32_reference: null pointer argument\n");
    return -1;
  }
  try {
    auto [codes, scales] = quantize_f32_fallback(*reinterpret_cast<array *>(x));
    *out_codes = reinterpret_cast<mlx_array *>(new array(std::move(codes)));
    *out_scales = reinterpret_cast<mlx_array *>(new array(std::move(scales)));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_state_codec_quantize_f32_reference: %s\n",
                 e.what());
    return -1;
  } catch (...) {
    std::fprintf(stderr,
                 "mlx_state_codec_quantize_f32_reference: unknown exception\n");
    return -1;
  }
}

// int8 codes `[..., D]` x BF16 scales `[..., D/32]` -> float32 `[..., D]`.
// Null (message on stderr) on error.
extern "C" mlx_array *mlx_state_codec_dequantize_f32(mlx_array *codes,
                                                     mlx_array *scales) {
  if (!codes || !scales) {
    std::fprintf(stderr,
                 "mlx_state_codec_dequantize_f32: null pointer argument\n");
    return nullptr;
  }
  try {
    auto out = dequantize_f32(*reinterpret_cast<array *>(codes),
                              *reinterpret_cast<array *>(scales));
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_state_codec_dequantize_f32: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_state_codec_dequantize_f32: unknown exception\n");
    return nullptr;
  }
}
