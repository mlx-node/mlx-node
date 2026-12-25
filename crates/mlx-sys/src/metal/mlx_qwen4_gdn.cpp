#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"
#include "mlx_paged_metallib.h"
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <unordered_map>

extern "C" int mlx_gpu_architecture_gen();
extern "C" bool mlx_qwen4_gated_delta_kernel(mlx_array *, mlx_array *,
                                             mlx_array *, mlx_array *,
                                             mlx_array *, mlx_array *,
                                             mlx_array *, mlx_array **,
                                             mlx_array **);
extern "C" bool mlx_qwen4_gdn_decode_batch(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    mlx_array *state_in, mlx_array *conv_in, double eps,
    mlx_array **out_y, mlx_array **out_state, mlx_array **out_conv);

namespace {

// The precise exponential matches the compiled pointwise path's F32 sigmoid.
const char *complete_gdn_header =
#include "metal/common/precise_sigmoid.metal.inc"
    ;

// The row count is read from the input shape, not a template argument, so
// one pipeline serves every pass length.
std::vector<array> window_conv_metal(const std::vector<array> &in) {
  static auto fn = mlx::core::fast::metal_kernel(
      "qwen4_window_conv", {"x", "history", "weight"}, {"out", "next_history"},
#include "metal/common/conv1d_silu_k4.metal.inc"
      , complete_gdn_header);
  const int tokens = in[0].shape(1), width = in[0].shape(2);
  return fn(in, {in[0].shape(), in[1].shape()}, {in[0].dtype(), in[0].dtype()},
            {width, tokens, 1}, {256, 1, 1},
            {{"T", in[0].dtype()}, {"W", width}}, std::nullopt, false,
            mlx::core::default_stream(mlx::core::Device::gpu));
}

// Fallback graph when Metal AOT decode batch is unavailable.
std::vector<array> complete_gdn(const std::vector<array> &in) {
  const auto dtype = in[0].dtype();
  const int width = in[0].shape(-1), kernel = in[5].shape(0) + 1;
  const int heads = in[8].shape(1), dim = in[8].shape(2);
  const int key_heads = (width / dim - heads) / 2;
  const int keys = key_heads * dim;
  auto window = concatenate({in[5], reshape(in[0], {1, width})}, 0);
  auto conv =
      astype(sum(astype(window, mlx::core::float32) *
                     transpose(reshape(astype(in[4], mlx::core::float32),
                                       {width, kernel})),
                 {0}),
             dtype);
  conv = conv * sigmoid(conv);
  auto normalize = [dtype, dim](const array &x) {
    auto f = astype(reshape(x, {-1, dim}), mlx::core::float32);
    return astype(f / sqrt(sum(square(f), {-1}, true) + array(1e-6f)), dtype);
  };
  auto q = normalize(slice(conv, {0}, {keys})) *
           array(float(1.0 / std::sqrt(dim)), dtype);
  auto k = normalize(slice(conv, {keys}, {2 * keys}));
  q = reshape(astype(q, mlx::core::float32), {1, 1, key_heads, dim});
  k = reshape(astype(k, mlx::core::float32), {1, 1, key_heads, dim});
  auto v = reshape(astype(slice(conv, {2 * keys}, {width}), mlx::core::float32),
                   {1, 1, heads, dim});
  auto a =
      astype(in[2], mlx::core::float32) + astype(in[7], mlx::core::float32);
  auto softplus = maximum(a, array(0.0f)) + log1p(exp(-abs(a)));
  auto decay =
      reshape(exp(softplus * astype(in[6], mlx::core::float32)), {1, 1, heads});
  auto beta =
      reshape(sigmoid(astype(in[3], mlx::core::float32)), {1, 1, heads});
  auto state = in[8];
  auto handle = [](array &x) { return reinterpret_cast<mlx_array *>(&x); };
  mlx_array *out_handle = nullptr, *state_handle = nullptr;
  if (!mlx_qwen4_gated_delta_kernel(handle(q), handle(k), handle(v),
                                    handle(decay), handle(beta), handle(state),
                                    nullptr, &out_handle, &state_handle)) {
    throw std::runtime_error("Qwen4 complete GDN recurrence failed");
  }
  std::unique_ptr<array> out(reinterpret_cast<array *>(out_handle));
  std::unique_ptr<array> next(reinterpret_cast<array *>(state_handle));
  auto y = astype(astype(*out, dtype), mlx::core::float32);
  y = y / sqrt(mean(square(y), {-1}, true) + in[10]);
  y = astype(astype(y * astype(in[9], mlx::core::float32), dtype),
             mlx::core::float32);
  auto gated = astype(y * sigmoid(reshape(astype(in[1], mlx::core::float32),
                                          {1, 1, heads, dim})),
                      dtype);
  return {reshape(gated, {1, 1, heads * dim}), *next,
          copy(slice(window, {1, 0}, {kernel, width}))};
}
} // namespace

extern "C" bool mlx_qwen4_gdn_prepare(mlx_array *qkv, mlx_array *a,
                                      mlx_array *b, mlx_array *conv,
                                      mlx_array *history, mlx_array *scale,
                                      mlx_array *dt, bool mean_eps,
                                      bool beta_input_dtype,
                                      mlx_array **outputs) {
  if (!outputs)
    return false;
  for (int i = 0; i < 6; ++i)
    outputs[i] = nullptr;
  try {
#ifndef MLX_NODE_METAL_ENABLED
    return false;
#endif
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    std::vector<array> in;
    for (auto *p : {qkv, a, b, conv, history, scale, dt}) {
      if (!p)
        return false;
      in.push_back(*reinterpret_cast<array *>(p));
    }
    const auto &x = in[0];
    if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 ||
        x.shape(1) > 1024 || x.dtype() != mlx::core::bfloat16)
      return false;
    const int t = x.shape(1);
    const int width = x.shape(2);
    if (in[1].ndim() != 3 || in[1].shape(0) != 1 || in[1].shape(1) != t ||
        in[1].shape(2) < 1)
      return false;
    const int hv = in[1].shape(2);
    const int v_width = hv * 128;
    if (width <= v_width || ((width - v_width) % 256) != 0)
      return false;
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0)
      return false;
    for (int i : {1, 2})
      if (in[i].shape() != Shape{1, t, hv} ||
          (in[i].dtype() != mlx::core::float32 &&
           in[i].dtype() != mlx::core::bfloat16))
        return false;
    if (in[3].size() != size_t(width) * 4u ||
        in[3].dtype() != mlx::core::float32 ||
        in[4].shape() != Shape{3, width} || in[4].dtype() != x.dtype() ||
        in[5].size() != size_t(hv) || in[5].dtype() != mlx::core::float32 ||
        in[6].size() != size_t(hv) || in[6].dtype() != mlx::core::float32)
      return false;
    for (int i : {3, 5, 6})
      if (!in[i].is_available() || !in[i].flags().row_contiguous)
        in[i] = mlx::core::contiguous(in[i]);
    static auto fn = mlx::core::fast::metal_kernel(
        "qwen4_gdn_prepare",
        {"qkv", "a", "b", "conv", "history", "scale", "dt"},
        {"q", "k", "v", "decay", "beta", "next_history"},
#include "metal/common/gdn_prepare.metal.inc"
        , complete_gdn_header, /*ensure_row_contiguous=*/false);
    const int total_vecs = 2 * hk + hv;
    const int tg_y = (total_vecs % 4 == 0) ? 4 : ((total_vecs % 2 == 0) ? 2 : 1);
    auto result = fn(in,
                     {{1, t, hk, 128},
                      {1, t, hk, 128},
                      {1, t, hv, 128},
                      {1, t, hv},
                      {1, t, hv},
                      {3, width}},
                     {x.dtype(), x.dtype(), x.dtype(), mlx::core::float32,
                      beta_input_dtype ? x.dtype() : mlx::core::float32,
                      x.dtype()},
                     {32, total_vecs, t}, {32, tg_y, 1},
                     {{"T", x.dtype()},
                      {"MEAN_EPS", mean_eps},
                      {"HK", hk},
                      {"HV", hv}},
                     std::nullopt, false, mlx::core::Device::gpu);
    std::vector<std::unique_ptr<array>> owned;
    for (auto &y : result)
      owned.push_back(std::make_unique<array>(std::move(y)));
    for (int i = 0; i < 6; ++i)
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN preparation: " << e.what() << std::endl;
    return false;
  }
}

// Four-tap batched convolution with the same F32 products/reduction and BF16
// SiLU boundaries as conv_sequence. No global tap-window or product arrays.
extern "C" bool mlx_qwen4_window_conv(mlx_array *x, mlx_array *history,
                                      mlx_array *weight, mlx_array **out,
                                      mlx_array **next_history) {
  if (!out || !next_history)
    return false;
  *out = nullptr;
  *next_history = nullptr;
  try {
    if (!x || !history || !weight)
      return false;
    const auto &a = *reinterpret_cast<array *>(x);
    const auto &h = *reinterpret_cast<array *>(history);
    const auto &w = *reinterpret_cast<array *>(weight);
    if (a.ndim() != 3 || a.shape(0) != 1 || a.shape(1) < 1 || a.shape(2) < 1 ||
        a.dtype() != mlx::core::bfloat16 || h.shape() != Shape{3, a.shape(2)} ||
        h.dtype() != a.dtype() || w.size() != size_t(a.shape(2)) * 4 ||
        w.dtype() != mlx::core::float32)
      return false;
    auto result = window_conv_metal({a, h, w});
    auto y = std::make_unique<array>(std::move(result[0]));
    auto next = std::make_unique<array>(std::move(result[1]));
    *out = reinterpret_cast<mlx_array *>(y.release());
    *next_history = reinterpret_cast<mlx_array *>(next.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 window convolution: " << e.what() << std::endl;
    return false;
  }
}

extern "C" bool
mlx_qwen4_complete_gdn(mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
                       mlx_array *conv, mlx_array *history, mlx_array *scale,
                       mlx_array *dt, mlx_array *state, mlx_array *norm,
                       double eps, mlx_array **out, mlx_array **next,
                       mlx_array **next_history) {
  if (!out || !next || !next_history)
    return false;
  *out = nullptr;
  *next = nullptr;
  *next_history = nullptr;
  try {
    std::vector<array> in;
    for (auto *p : {qkv, z, a, b, conv, history, scale, dt, state, norm}) {
      if (!p)
        return false;
      in.push_back(*reinterpret_cast<array *>(p));
    }
    if (in[0].ndim() != 3 || in[0].shape(0) != 1 || in[0].shape(1) != 1 ||
        in[0].dtype() != mlx::core::bfloat16 || in[8].ndim() != 4 ||
        in[8].shape(0) != 1 || in[8].shape(1) < 1 || in[8].shape(2) != 128 ||
        in[8].shape(3) != 128 || in[8].dtype() != mlx::core::float32 ||
        !std::isfinite(eps) || eps <= 0)
      return false;
    const int hv = in[8].shape(1);
    const int width = in[0].shape(2);
    const int v_width = hv * 128;
    if (width <= v_width || ((width - v_width) % 256) != 0)
      return false;
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0)
      return false;
    if (in[1].size() != size_t(v_width) || in[1].dtype() != in[0].dtype() ||
        in[2].size() != size_t(hv) || in[3].size() != size_t(hv) ||
        in[5].ndim() != 2 || in[5].shape(0) < 1 || in[5].shape(0) > 7 ||
        in[5].shape(1) != width || in[5].dtype() != in[0].dtype() ||
        in[4].size() != size_t(width) * size_t(in[5].shape(0) + 1) ||
        in[6].size() != size_t(hv) || in[7].size() != size_t(hv) ||
        in[9].size() != 128)
      return false;

#ifdef MLX_NODE_METAL_ENABLED
    // Delegate directly to AOT `Qwen4GdnDecodeBatch` (0 JIT, works on M1-M5+
    // with dynamic `v_splits`!).
    if (mlx::core::metal::is_available() &&
        mlx::core::default_device() == mlx::core::Device::gpu) {
      const int hist_len = in[5].shape(0);
      array hist_batched = mlx::core::reshape(in[5], {1, hist_len, width});
      mlx_array *y_h = nullptr, *s_h = nullptr, *c_h = nullptr;
      if (mlx_qwen4_gdn_decode_batch(
              qkv, z, a, b, conv, scale, dt, norm, state,
              reinterpret_cast<mlx_array *>(&hist_batched), eps,
              &y_h, &s_h, &c_h)) {
        std::unique_ptr<array> c_batched(reinterpret_cast<array *>(c_h));
        auto c_2d = std::make_unique<array>(
            mlx::core::reshape(*c_batched, {hist_len, width}));
        *out = y_h;
        *next = s_h;
        *next_history = reinterpret_cast<mlx_array *>(c_2d.release());
        return true;
      }
    }
#endif

    in.push_back(array(float(eps)));
    in[2] = astype(in[2], mlx::core::float32);
    in[3] = astype(in[3], mlx::core::float32);
    static auto fn = mlx::core::compile(complete_gdn);
    auto result = fn(in);
    auto y = std::make_unique<array>(std::move(result[0]));
    auto s = std::make_unique<array>(std::move(result[1]));
    auto h = std::make_unique<array>(std::move(result[2]));
    *out = reinterpret_cast<mlx_array *>(y.release());
    *next = reinterpret_cast<mlx_array *>(s.release());
    *next_history = reinterpret_cast<mlx_array *>(h.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 complete GDN: " << e.what() << std::endl;
    return false;
  }
}

namespace {

#ifdef MLX_NODE_METAL_ENABLED
struct GdnVerifyBatchParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float eps;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask, bit 1: silu_gate
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t prev_qkv_stride_t;
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t _pad0;
};
static_assert(sizeof(GdnVerifyBatchParams) == 64, "GdnVerifyBatchParams ABI");

struct GdnVerifyBatchLanesParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float eps;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (1); bit 1: silu_gate (0=sigmoid, 1=silu)
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t prev_qkv_stride_t;
  uint32_t write_state_mask;
  int32_t row_offsets[5];
  int32_t prev_row_offsets[4];
  uint32_t prev_masks[4];
  uint32_t conv_in_lane_idx[4];
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t conv_out_lane_offset;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(GdnVerifyBatchLanesParams) == 144,
              "GdnVerifyBatchLanesParams ABI");

struct GdnVerifyTreeLanesParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float eps;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (1); bit 1: silu_gate (0=sigmoid, 1=silu)
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t prev_qkv_stride_t;
  uint32_t write_state_mask;
  int32_t row_offsets[5];
  int32_t prev_row_offsets[4];
  uint32_t prev_masks[4];
  uint32_t conv_in_lane_idx[4];
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t conv_out_lane_offset;
  uint32_t _pad1;
  uint32_t _pad2;
  uint16_t tree_ancestors[32];
  int8_t conv_taps[32 * 8];
};
static_assert(sizeof(GdnVerifyTreeLanesParams) == 464,
              "GdnVerifyTreeLanesParams ABI");

struct GdnReplaySettleParams {
  uint32_t num_lanes;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask
  uint32_t hk;
  uint32_t hv;
  uint32_t prev_qkv_stride_t;
  uint32_t _pad0;
};
static_assert(sizeof(GdnReplaySettleParams) == 40, "GdnReplaySettleParams ABI");

struct GdnDecodeBatchParams {
  uint32_t num_lanes;
  uint32_t kc;
  uint32_t tiled_heads;
  float eps;
  uint32_t v_splits;
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t _pad0;
};
static_assert(sizeof(GdnDecodeBatchParams) == 48, "GdnDecodeBatchParams ABI");

inline uint32_t choose_gdn_v_splits(size_t max_threads, bool allow_full_1024) {
  static const int forced = [] {
    if (const char *env = std::getenv("MLX_QWEN4_GDN_FORCE_VSPLITS")) {
      return std::atoi(env);
    }
    if (const char *v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
        v && v[0] != '\0' && v[0] != '0') {
      return 2;
    }
    return 0;
  }();
  if (forced == 1 || forced == 2 || forced == 4 || forced == 8) {
    const uint32_t s = static_cast<uint32_t>(forced);
    if ((s > 1u || allow_full_1024) && (1024u / s) <= max_threads) {
      return s;
    }
  }
  if (allow_full_1024 && max_threads >= 1024u) {
    return 1u;
  }
  if (max_threads >= 512u) {
    return 2u;
  }
  if (max_threads >= 256u) {
    return 4u;
  }
  if (max_threads >= 128u) {
    return 8u;
  }
  return 0u;
}

inline array ensure_gdn_contiguous(const array &input,
                                   mlx::core::Stream s,
                                   mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous) {
    return input;
  }
  array copy(input.shape(), input.dtype(), nullptr, {});
  mlx::core::copy_gpu(
      input, copy,
      input.ndim() == 0 ? mlx::core::CopyType::Scalar
                        : mlx::core::CopyType::General,
      s);
  enc.add_temporary(copy);
  return copy;
}

inline array ensure_gdn_aligned(const array &input,
                                size_t align,
                                mlx::core::Stream s,
                                mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous && (input.offset() % align) == 0u) {
    return input;
  }
  array copy(input.shape(), input.dtype(), nullptr, {});
  mlx::core::copy_gpu(
      input, copy,
      input.ndim() == 0 ? mlx::core::CopyType::Scalar
                        : mlx::core::CopyType::General,
      s);
  enc.add_temporary(copy);
  return copy;
}

inline array ensure_gdn_aligned8(const array &input,
                                 mlx::core::Stream s,
                                 mlx::core::metal::CommandEncoder &enc) {
  return ensure_gdn_aligned(input, 8u, s, enc);
}

inline array ensure_gdn_aligned16(const array &input,
                                  mlx::core::Stream s,
                                  mlx::core::metal::CommandEncoder &enc) {
  return ensure_gdn_aligned(input, 16u, s, enc);
}

inline array ensure_gdn_2d_or_b1(array arr, int rows, int cols) {
  if ((arr.ndim() == 2 && arr.shape(0) == rows && arr.shape(1) == cols) ||
      (arr.ndim() == 3 && arr.shape(0) == 1 && arr.shape(1) == rows &&
       arr.shape(2) == cols)) {
    return arr;
  }
  return mlx::core::reshape(std::move(arr), {rows, cols});
}

inline array ensure_gdn_shape(array arr, const Shape &target) {
  if (arr.shape() == target) {
    return arr;
  }
  return mlx::core::reshape(std::move(arr), target);
}

inline const array &ensure_gdn_strided_2d_ref(
    const array &input, std::optional<array> &copy_slot, mlx::core::Stream s,
    mlx::core::metal::CommandEncoder &enc, uint32_t &out_stride_t,
    size_t align_bytes = 8u) {
  const bool ok_rank =
      (input.ndim() == 2) || (input.ndim() == 3 && input.shape(0) == 1);
  if (ok_rank) {
    const int r_dim = static_cast<int>(input.ndim()) - 2;
    const int c_dim = static_cast<int>(input.ndim()) - 1;
    const int rows = input.shape(r_dim);
    const int cols = input.shape(c_dim);
    if (input.strides(c_dim) == 1 &&
        (rows <= 1 || input.strides(r_dim) >= cols) &&
        (input.offset() % align_bytes) == 0u) {
      out_stride_t = static_cast<uint32_t>(
          rows <= 1 ? cols : input.strides(r_dim));
      return input;
    }
  }
  copy_slot.emplace(ensure_gdn_aligned(input, align_bytes, s, enc));
  out_stride_t = static_cast<uint32_t>(copy_slot->shape(-1));
  return *copy_slot;
}

inline array ensure_gdn_strided_2d(const array &input,
                                   mlx::core::Stream s,
                                   mlx::core::metal::CommandEncoder &enc,
                                   uint32_t &out_stride_t) {
  std::optional<array> tmp;
  const array &ref =
      ensure_gdn_strided_2d_ref(input, tmp, s, enc, out_stride_t, 8u);
  return tmp.has_value() ? std::move(*tmp) : ref;
}

inline array ensure_gdn_strided_2d_f32(const array &input,
                                       mlx::core::Stream s,
                                       mlx::core::metal::CommandEncoder &enc,
                                       uint32_t &out_stride_t) {
  std::optional<array> tmp;
  const array &ref =
      ensure_gdn_strided_2d_ref(input, tmp, s, enc, out_stride_t, 4u);
  return tmp.has_value() ? std::move(*tmp) : ref;
}

inline const array &ensure_gdn_contiguous_ref(
    const array &input, std::optional<array> &copy_slot, mlx::core::Stream s,
    mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous) {
    return input;
  }
  copy_slot.emplace(ensure_gdn_contiguous(input, s, enc));
  return *copy_slot;
}

inline const array &ensure_gdn_aligned_ref(
    const array &input, size_t align, std::optional<array> &copy_slot,
    mlx::core::Stream s, mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous && (input.offset() % align) == 0u) {
    return input;
  }
  copy_slot.emplace(ensure_gdn_aligned(input, align, s, enc));
  return *copy_slot;
}

inline mlx::core::array zero_budget_alias(const mlx::core::array &arr) {
  mlx::core::array view(mlx::core::Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, mlx::core::Strides{1}, arr.flags(),
                          /*data_size=*/0, /*offset=*/0);
  return view;
}

// Bind a persistent/resident GDN input (lane state or static weight) with 0 CB
// budget charge when not freshly copied via `zero_budget_alias`, preserving
// full RAW/WAR barriers & cross-CB fences while avoiding premature CB commits
// or `restore_input_budget` on repeated bindings.
inline void bind_gdn_resident_input(mlx::core::metal::CommandEncoder &enc,
                                    const array &bound, const array &raw,
                                    int slot) {
  if (bound.buffer().ptr() == raw.buffer().ptr()) {
    enc.set_input_array(zero_budget_alias(bound), slot);
  } else {
    enc.set_input_array(bound, slot);
  }
}

enum class GdnKernel : uint8_t {
  DecodeBatch = 0,
  DecodeBatchSplit,
  VerifyBatchDeferred,
  VerifyBatchDeferredSplit,
  VerifyBatchDeferredLanes,
  VerifyBatchDeferredLanesSplit,
  VerifyTreeDeferred,
  VerifyTreeDeferredSplit,
  VerifyTreeDeferredLanes,
  VerifyTreeDeferredLanesSplit,
  ReplaySettle,
  RmsGate,
  Count,
};

struct GdnPipeEntry {
  MTL::ComputePipelineState *pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  bool initialized = false;
};

const char *gdn_kernel_symbol(GdnKernel k) {
  switch (k) {
    case GdnKernel::DecodeBatch:
      return "qwen4_gdn_decode_batch";
    case GdnKernel::DecodeBatchSplit:
      return "qwen4_gdn_decode_batch_split";
    case GdnKernel::VerifyBatchDeferred:
      return "qwen4_gdn_verify_batch_deferred";
    case GdnKernel::VerifyBatchDeferredSplit:
      return "qwen4_gdn_verify_batch_deferred_split";
    case GdnKernel::VerifyBatchDeferredLanes:
      return "qwen4_gdn_verify_batch_deferred_lanes";
    case GdnKernel::VerifyBatchDeferredLanesSplit:
      return "qwen4_gdn_verify_batch_deferred_lanes_split";
    case GdnKernel::VerifyTreeDeferred:
      return "qwen4_gdn_verify_tree_deferred";
    case GdnKernel::VerifyTreeDeferredSplit:
      return "qwen4_gdn_verify_tree_deferred_split";
    case GdnKernel::VerifyTreeDeferredLanes:
      return "qwen4_gdn_verify_tree_deferred_lanes";
    case GdnKernel::VerifyTreeDeferredLanesSplit:
      return "qwen4_gdn_verify_tree_deferred_lanes_split";
    case GdnKernel::ReplaySettle:
      return "qwen4_gdn_replay_settle";
    case GdnKernel::RmsGate:
      return "qwen4_gdn_rms_gate";
    case GdnKernel::Count:
      return "";
  }
  return "";
}

const GdnPipeEntry &get_cached_gdn_pipe(mlx::core::metal::Device &d,
                                        GdnKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(GdnKernel::Count);
  thread_local const void *cached_dev = nullptr;
  thread_local std::array<GdnPipeEntry, kCount> cache{};
  const void *cur_dev = static_cast<const void *>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto &entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    auto *pipe = mlx::core::fast::paged::get_prebuilt_kernel(
        d, "qwen4_gdn_verify", "gdn_verify_batch", gdn_kernel_symbol(k));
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

class Qwen4GdnDecodeBatch final : public mlx::core::fast::Custom {
public:
  Qwen4GdnDecodeBatch(mlx::core::Stream s, float eps, bool tiled_heads,
                      uint32_t v_splits, uint32_t hk, uint32_t hv)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Qwen4GdnDecodeBatch has no fallback");
               }),
        eps_(eps), tiled_heads_(tiled_heads), v_splits_(v_splits), hk_(hk),
        hv_(hv) {}

  DEFINE_NAME(Qwen4GdnDecodeBatch)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4GdnDecodeBatch &>(other);
    return eps_ == o.eps_ && tiled_heads_ == o.tiled_heads_ &&
           v_splits_ == o.v_splits_ && hk_ == o.hk_ && hv_ == o.hv_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    const int lanes = inputs[8].shape(0);
    const int hist_len = inputs[9].shape(1);
    const int hv = static_cast<int>(hv_);
    const int width = static_cast<int>((2u * hk_ + hv_) * 128u);
    return {Shape{1, lanes, hv * 128}, Shape{lanes, hv, 128, 128},
            Shape{lanes, hist_len, width}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnDecodeBatch requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnDecodeBatch is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    uint32_t qkv_stride_t = 0u;
    uint32_t z_stride_t = 0u;
    uint32_t a_stride_t = 0u;
    uint32_t b_stride_t = 0u;
    std::array<std::optional<array>, 10> copies;
    std::array<const array *, 10> bound{};
    bound[0] =
        &ensure_gdn_strided_2d_ref(inputs[0], copies[0], s, enc, qkv_stride_t, 8u);
    bound[1] =
        &ensure_gdn_strided_2d_ref(inputs[1], copies[1], s, enc, z_stride_t, 8u);
    bound[2] =
        &ensure_gdn_strided_2d_ref(inputs[2], copies[2], s, enc, a_stride_t, 4u);
    bound[3] =
        &ensure_gdn_strided_2d_ref(inputs[3], copies[3], s, enc, b_stride_t, 4u);
    bound[4] = &ensure_gdn_aligned_ref(inputs[4], 16u, copies[4], s, enc);
    bound[5] = &ensure_gdn_contiguous_ref(inputs[5], copies[5], s, enc);
    bound[6] = &ensure_gdn_contiguous_ref(inputs[6], copies[6], s, enc);
    bound[7] = &ensure_gdn_contiguous_ref(inputs[7], copies[7], s, enc);
    bound[8] = &ensure_gdn_aligned_ref(inputs[8], 16u, copies[8], s, enc);
    bound[9] = &ensure_gdn_aligned_ref(inputs[9], 8u, copies[9], s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t num_lanes = static_cast<uint32_t>(bound[8]->shape(0));
    const uint32_t kc = static_cast<uint32_t>(bound[9]->shape(1) + 1);
    const GdnDecodeBatchParams params{
        num_lanes,
        kc,
        tiled_heads_ ? 1u : 0u,
        eps_,
        v_splits_,
        hk_,
        hv_,
        qkv_stride_t,
        z_stride_t,
        a_stride_t,
        b_stride_t,
        0u,
    };

    if (v_splits_ == 1u) {
      auto *pipe = get_cached_gdn_pipe(d, GdnKernel::DecodeBatch).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[1], 1);
      enc.set_input_array(*bound[2], 2);
      enc.set_input_array(*bound[3], 3);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 4);
      bind_gdn_resident_input(enc, *bound[5], inputs[5], 5);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 6);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 7);
      bind_gdn_resident_input(enc, *bound[8], inputs[8], 8);
      enc.set_input_array(*bound[9], 9);
      enc.set_output_array(outputs[0], 10);
      enc.set_output_array(outputs[1], 11);
      enc.set_output_array(outputs[2], 12);
      enc.set_bytes(params, 13);
      enc.dispatch_threadgroups(MTL::Size(1u, 1u, size_t(num_lanes) * hv_),
                                MTL::Size(32u, 32u, 1u));
    } else {
      array y_tmp({static_cast<int>(num_lanes), static_cast<int>(hv_), 128},
                  mlx::core::bfloat16, nullptr, {});
      y_tmp.set_data(mlx::core::allocator::malloc(y_tmp.nbytes()));
      enc.add_temporary(y_tmp);

      auto *pipe_split =
          get_cached_gdn_pipe(d, GdnKernel::DecodeBatchSplit).pipe;
      enc.set_compute_pipeline_state(pipe_split);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[2], 1);
      enc.set_input_array(*bound[3], 2);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 3);
      bind_gdn_resident_input(enc, *bound[5], inputs[5], 4);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 5);
      bind_gdn_resident_input(enc, *bound[8], inputs[8], 6);
      enc.set_input_array(*bound[9], 7);
      enc.set_output_array(y_tmp, 8);
      enc.set_output_array(outputs[1], 9);
      enc.set_output_array(outputs[2], 10);
      enc.set_bytes(params, 11);
      enc.dispatch_threadgroups(
          MTL::Size(1u, v_splits_, size_t(num_lanes) * hv_),
          MTL::Size(32u, 32u / v_splits_, 1u));

      const GdnVerifyBatchParams gate_params{
          num_lanes,
          num_lanes,
          0u,
          kc,
          tiled_heads_ ? 1u : 0u,
          eps_,
          v_splits_,
          0u,
          hk_,
          hv_,
          qkv_stride_t,
          z_stride_t,
          0u,
          a_stride_t,
          b_stride_t,
          0u,
      };
      auto *pipe_norm = get_cached_gdn_pipe(d, GdnKernel::RmsGate).pipe;
      enc.set_compute_pipeline_state(pipe_norm);
      enc.set_input_array(y_tmp, 0);
      enc.set_input_array(*bound[1], 1);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(gate_params, 4);
      enc.dispatch_threadgroups(MTL::Size(1u, hv_, num_lanes),
                                MTL::Size(32u, 1u, 1u));
    }
  }

private:
  float eps_;
  bool tiled_heads_;
  uint32_t v_splits_;
  uint32_t hk_;
  uint32_t hv_;
};

class Qwen4GdnVerifyBatchDeferred final : public mlx::core::fast::Custom {
public:
  Qwen4GdnVerifyBatchDeferred(mlx::core::Stream s, float eps, bool tiled_heads,
                              uint32_t v_splits, bool prev_is_mask, uint32_t hk,
                              uint32_t hv)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnVerifyBatchDeferred has no fallback");
               }),
        eps_(eps), tiled_heads_(tiled_heads), v_splits_(v_splits),
        prev_is_mask_(prev_is_mask), hk_(hk), hv_(hv) {}

  DEFINE_NAME(Qwen4GdnVerifyBatchDeferred)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4GdnVerifyBatchDeferred &>(other);
    return eps_ == o.eps_ && tiled_heads_ == o.tiled_heads_ &&
           v_splits_ == o.v_splits_ && prev_is_mask_ == o.prev_is_mask_ &&
           hk_ == o.hk_ && hv_ == o.hv_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    const int t_tot = inputs[0].shape(-2);
    const int lanes = inputs[8].shape(0);
    const int hist_len = inputs[9].shape(1);
    const int hk = static_cast<int>(hk_);
    const int hv = static_cast<int>(hv_);
    const int width = static_cast<int>((2u * hk_ + hv_) * 128u);
    return {Shape{1, t_tot, hv * 128},   Shape{lanes, hv, 128, 128},
            Shape{lanes, hist_len, width}, Shape{t_tot, hk, 128},
            Shape{t_tot, hv, 128},       Shape{t_tot, hv},
            Shape{t_tot, hv}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchDeferred requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error(
        "Qwen4GdnVerifyBatchDeferred is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    uint32_t qkv_stride_t = 0u;
    uint32_t z_stride_t = 0u;
    uint32_t a_stride_t = 0u;
    uint32_t b_stride_t = 0u;
    uint32_t prev_qkv_stride_t = 0u;
    std::array<std::optional<array>, 18> copies;
    std::array<const array *, 18> bound{};
    for (size_t i = 0; i < 18; ++i) {
      if (i == 0) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, qkv_stride_t, 8u);
      } else if (i == 1) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, z_stride_t, 8u);
      } else if (i == 2) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, a_stride_t, 4u);
      } else if (i == 3) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, b_stride_t, 4u);
      } else if (i == 8) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 16u, copies[i], s, enc);
      } else if (i == 10) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, prev_qkv_stride_t, 8u);
      } else {
        bound[i] = &ensure_gdn_contiguous_ref(inputs[i], copies[i], s, enc);
      }
    }

    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t num_lanes = static_cast<uint32_t>(bound[8]->shape(0));
    const uint32_t total_rows = static_cast<uint32_t>(bound[0]->shape(-2));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[10]->shape(-2));
    const uint32_t kc = static_cast<uint32_t>(bound[9]->shape(1) + 1);
    const GdnVerifyBatchParams params{
        num_lanes,
        total_rows,
        prev_total_rows,
        kc,
        tiled_heads_ ? 1u : 0u,
        eps_,
        v_splits_,
        prev_is_mask_ ? 1u : 0u,
        hk_,
        hv_,
        qkv_stride_t,
        z_stride_t,
        prev_qkv_stride_t,
        a_stride_t,
        b_stride_t,
        0u,
    };

    if (v_splits_ == 1u) {
      auto *pipe =
          get_cached_gdn_pipe(d, GdnKernel::VerifyBatchDeferred).pipe;
      enc.set_compute_pipeline_state(pipe);
      for (int i = 0; i < 18; ++i) {
        if ((i >= 4 && i <= 8)) {
          bind_gdn_resident_input(enc, *bound[i], inputs[i], i);
        } else {
          enc.set_input_array(*bound[i], i);
        }
      }
      for (int i = 0; i < 7; ++i) {
        enc.set_output_array(outputs[i], 18 + i);
      }
      enc.set_bytes(params, 25);
      enc.dispatch_threadgroups(MTL::Size(1u, 1u, size_t(num_lanes) * hv_),
                                MTL::Size(32u, 32u, 1u));
    } else {
      array y_tmp({static_cast<int>(total_rows), static_cast<int>(hv_), 128},
                  mlx::core::bfloat16, nullptr, {});
      y_tmp.set_data(mlx::core::allocator::malloc(y_tmp.nbytes()));
      enc.add_temporary(y_tmp);

      auto *pipe_split =
          get_cached_gdn_pipe(d, GdnKernel::VerifyBatchDeferredSplit).pipe;
      enc.set_compute_pipeline_state(pipe_split);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[2], 1);
      enc.set_input_array(*bound[3], 2);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 3);
      bind_gdn_resident_input(enc, *bound[5], inputs[5], 4);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 5);
      bind_gdn_resident_input(enc, *bound[8], inputs[8], 6);
      for (int i = 1; i < 10; ++i) {
        enc.set_input_array(*bound[8 + i], 6 + i);
      }
      enc.set_output_array(y_tmp, 16);
      for (int i = 1; i < 7; ++i) {
        enc.set_output_array(outputs[i], 16 + i);
      }
      enc.set_bytes(params, 23);
      enc.dispatch_threadgroups(
          MTL::Size(1u, v_splits_, size_t(num_lanes) * hv_),
          MTL::Size(32u, 32u / v_splits_, 1u));

      auto *pipe_norm = get_cached_gdn_pipe(d, GdnKernel::RmsGate).pipe;
      enc.set_compute_pipeline_state(pipe_norm);
      enc.set_input_array(y_tmp, 0);
      enc.set_input_array(*bound[1], 1);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(MTL::Size(1u, hv_, total_rows),
                                MTL::Size(32u, 1u, 1u));
    }
  }

private:
  float eps_;
  bool tiled_heads_;
  uint32_t v_splits_;
  bool prev_is_mask_;
  uint32_t hk_;
  uint32_t hv_;
};

constexpr uint32_t kGdnDeferredLanesMaxLanes = 8u;
constexpr uint32_t kGdnDeferredLanesChunk = 4u;

class Qwen4GdnVerifyBatchDeferredLanes final : public mlx::core::fast::Custom {
public:
  Qwen4GdnVerifyBatchDeferredLanes(
      mlx::core::Stream s, float eps, bool tiled_heads, uint32_t v_splits,
      uint32_t hk, uint32_t hv, uint32_t num_lanes,
      uint32_t inplace_state_mask,
      std::array<int32_t, 9> row_offsets,
      std::array<int32_t, 8> prev_row_offsets,
      std::array<uint32_t, 8> prev_masks,
      std::array<uint32_t, 8> conv_in_lane_idx)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnVerifyBatchDeferredLanes has no fallback");
               }),
        eps_(eps), tiled_heads_(tiled_heads), v_splits_(v_splits), hk_(hk),
        hv_(hv), num_lanes_(num_lanes),
        inplace_state_mask_(inplace_state_mask), row_offsets_(row_offsets),
        prev_row_offsets_(prev_row_offsets), prev_masks_(prev_masks),
        conv_in_lane_idx_(conv_in_lane_idx) {}

  DEFINE_NAME(Qwen4GdnVerifyBatchDeferredLanes)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o =
        static_cast<const Qwen4GdnVerifyBatchDeferredLanes &>(other);
    return eps_ == o.eps_ && tiled_heads_ == o.tiled_heads_ &&
           v_splits_ == o.v_splits_ && hk_ == o.hk_ && hv_ == o.hv_ &&
           num_lanes_ == o.num_lanes_ &&
           inplace_state_mask_ == o.inplace_state_mask_ &&
           row_offsets_ == o.row_offsets_ &&
           prev_row_offsets_ == o.prev_row_offsets_ &&
           prev_masks_ == o.prev_masks_ &&
           conv_in_lane_idx_ == o.conv_in_lane_idx_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    const int t_tot = inputs[0].shape(-2);
    const int lanes = static_cast<int>(num_lanes_);
    const int hist_len = inputs[8].shape(1);
    const int hk = static_cast<int>(hk_);
    const int hv = static_cast<int>(hv_);
    const int width = static_cast<int>((2u * hk_ + hv_) * 128u);
    std::vector<Shape> shapes{
        Shape{1, t_tot, hv * 128}, Shape{lanes, hist_len, width},
        Shape{t_tot, hk, 128},     Shape{t_tot, hv, 128},
        Shape{t_tot, hv},          Shape{t_tot, hv},
    };
    shapes.reserve(6 + num_lanes_);
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      shapes.push_back(Shape{1, hv, 128, 128});
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchDeferredLanes requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error(
        "Qwen4GdnVerifyBatchDeferredLanes is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    uint32_t qkv_stride_t = 0u;
    uint32_t z_stride_t = 0u;
    uint32_t a_stride_t = 0u;
    uint32_t b_stride_t = 0u;
    uint32_t prev_qkv_stride_t = 0u;
    std::array<std::optional<array>, 14> copies;
    std::array<const array *, 14> bound{};
    for (size_t i = 0; i < 14; ++i) {
      if (i == 0) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, qkv_stride_t, 8u);
      } else if (i == 1) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, z_stride_t, 8u);
      } else if (i == 2) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, a_stride_t, 4u);
      } else if (i == 3) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, b_stride_t, 4u);
      } else if (i == 4) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 16u, copies[i], s, enc);
      } else if (i == 8 || i == 10 || i == 11) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 8u, copies[i], s, enc);
      } else if (i == 9) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, prev_qkv_stride_t, 8u);
      } else {
        bound[i] = &ensure_gdn_contiguous_ref(inputs[i], copies[i], s, enc);
      }
    }

    std::array<std::optional<array>, kGdnDeferredLanesMaxLanes> state_in_copies;
    std::array<const array *, kGdnDeferredLanesMaxLanes> state_in_bound{};
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      state_in_bound[l] = &ensure_gdn_aligned_ref(
          inputs[14 + l], 16u, state_in_copies[l], s, enc);
    }

    for (size_t i = 0; i < 6; ++i) {
      outputs[i].set_data(mlx::core::allocator::malloc(outputs[i].nbytes()));
    }

    std::optional<array> dummy_state_out;
    auto get_dummy_state_out = [&]() -> array & {
      if (!dummy_state_out.has_value()) {
        array dummy({4}, mlx::core::float32, nullptr, {});
        dummy.set_data(mlx::core::allocator::malloc(dummy.nbytes()));
        enc.add_temporary(dummy);
        dummy_state_out.emplace(std::move(dummy));
      }
      return *dummy_state_out;
    };

    std::array<bool, kGdnDeferredLanesMaxLanes> distinct_buf{};
    const size_t total_inputs = inputs.size();
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      const size_t self_idx = 14u + l;
      const void *bp = inputs[self_idx].data_shared_ptr()
                           ? inputs[self_idx].buffer().ptr()
                           : nullptr;
      if (bp == nullptr) {
        distinct_buf[l] = false;
        continue;
      }
      bool unique = true;
      for (size_t j = 0u; j < total_inputs; ++j) {
        if (j == self_idx) {
          continue;
        }
        const void *other_bp =
            inputs[j].data_shared_ptr() ? inputs[j].buffer().ptr() : nullptr;
        if (other_bp == bp) {
          unique = false;
          break;
        }
      }
      distinct_buf[l] = unique;
    }

    uint32_t write_state_mask = 0u;
    std::array<array *, kGdnDeferredLanesMaxLanes> state_out_bind{};
    std::array<bool, kGdnDeferredLanesMaxLanes> donated{};
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      const auto &raw = inputs[14 + l];
      auto &dst = outputs[6 + l];
      if (prev_masks_[l] == 0u && raw.flags().row_contiguous &&
          (raw.offset() % 16u) == 0u) {
        dst.copy_shared_buffer(raw);
        state_out_bind[l] = &get_dummy_state_out();
      } else {
        // Multi-output `array::make_arrays` copies `inputs` into every sibling
        // output, so `mlx::core::is_donatable(raw, dst)` is always false here.
        // Instead, the C entry validated native `is_donatable()` by reference
        // before `make_arrays`, the Rust owned wrapper dropped `state_ins`
        // before returning lazy outputs, and here we re-verify unique owned
        // buffer, disjointness, and Metal `allocator::max_reusable_size`
        // before donating in-place (`S_pre -> S_settled`).
        const bool donate =
            ((inplace_state_mask_ & (1u << l)) != 0u) && distinct_buf[l] &&
            state_in_bound[l] == &raw && !raw.is_tracer() && !dst.is_tracer() &&
            raw.dtype() == mlx::core::float32 && raw.shape() == dst.shape() &&
            raw.flags().row_contiguous && raw.offset() == 0 &&
            raw.data_shared_ptr() != nullptr &&
            raw.data_shared_ptr().use_count() == 1 &&
            raw.data_shared_ptr()->is_owned() &&
            raw.buffer_size() >= dst.nbytes() &&
            raw.buffer_size() <=
                mlx::core::allocator::max_reusable_size(dst.nbytes());
        if (donate) {
          dst.copy_shared_buffer(raw);
          donated[l] = true;
        } else {
          dst.set_data(mlx::core::allocator::malloc(dst.nbytes()));
        }
        state_out_bind[l] = &dst;
        write_state_mask |= (1u << l);
      }
    }
    for (uint32_t l = num_lanes_; l < kGdnDeferredLanesMaxLanes; ++l) {
      state_out_bind[l] = &get_dummy_state_out();
    }

    const uint32_t total_rows = static_cast<uint32_t>(bound[0]->shape(-2));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[9]->shape(-2));
    const uint32_t kc = static_cast<uint32_t>(bound[8]->shape(1) + 1);
    auto make_chunk_params = [&](uint32_t chunk_start,
                                 uint32_t chunk_lanes) -> GdnVerifyBatchLanesParams {
      GdnVerifyBatchLanesParams params{};
      params.num_lanes = chunk_lanes;
      params.total_rows = total_rows;
      params.prev_total_rows = prev_total_rows;
      params.kc = kc;
      params.tiled_heads = tiled_heads_ ? 1u : 0u;
      params.eps = eps_;
      params.v_splits = v_splits_;
      params.flags = 1u;
      params.hk = hk_;
      params.hv = hv_;
      params.qkv_stride_t = qkv_stride_t;
      params.z_stride_t = z_stride_t;
      params.prev_qkv_stride_t = prev_qkv_stride_t;
      params.write_state_mask = (write_state_mask >> chunk_start) & 0xFu;
      for (uint32_t i = 0u; i <= chunk_lanes; ++i) {
        params.row_offsets[i] = row_offsets_[chunk_start + i];
      }
      for (uint32_t i = 0u; i < chunk_lanes; ++i) {
        params.prev_row_offsets[i] = prev_row_offsets_[chunk_start + i];
        params.prev_masks[i] = prev_masks_[chunk_start + i];
        params.conv_in_lane_idx[i] = conv_in_lane_idx_[chunk_start + i];
      }
      params.a_stride_t = a_stride_t;
      params.b_stride_t = b_stride_t;
      params.conv_out_lane_offset = chunk_start;
      params._pad1 = 0u;
      params._pad2 = 0u;
      return params;
    };

    if (v_splits_ == 1u) {
      auto *pipe =
          get_cached_gdn_pipe(d, GdnKernel::VerifyBatchDeferredLanes).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[1], 1);
      enc.set_input_array(*bound[2], 2);
      enc.set_input_array(*bound[3], 3);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 4);
      enc.set_input_array(*bound[5], 5);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 6);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 7);
      enc.set_input_array(*bound[8], 12);
      for (int i = 0; i < 5; ++i) {
        enc.set_input_array(*bound[9 + i], 13 + i);
      }
      // Dispatch in <=4-lane chunks (Metal 31-buffer slot limit) inside one
      // concurrent context so sub-waves overlap with zero redundant barriers
      // or resident-weight budget re-charges, then stamp all outputs on exit.
      auto dispatch_chunk = [&](uint32_t chunk_start, uint32_t chunk_lanes,
                                bool bind_shared_outputs) {
        // Bind persistent lane states with 0 CB budget when not copied. Use
        // tiny `bound[5]` (`scale`, never read by inactive lanes) for unused
        // slots `l >= chunk_lanes` so `state_in_bound[0]` is never bound twice
        // (a second binding would trigger `restore_input_budget` in MLX!).
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          if (l < chunk_lanes) {
            const uint32_t gl = chunk_start + l;
            if (donated[gl]) {
              enc.set_input_array(zero_budget_alias(inputs[14 + gl]),
                                  8 + static_cast<int>(l));
            } else {
              bind_gdn_resident_input(
                  enc, *state_in_bound[gl], inputs[14 + gl],
                  8 + static_cast<int>(l));
            }
          } else {
            enc.set_input_array(*bound[5], 8 + static_cast<int>(l));
          }
        }
        if (bind_shared_outputs) {
          enc.set_output_array(outputs[0], 18);
          enc.set_output_array(outputs[1], 23);
          enc.set_output_array(outputs[2], 24);
          enc.set_output_array(outputs[3], 25);
          enc.set_output_array(outputs[4], 26);
          enc.set_output_array(outputs[5], 27);
        }
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          const uint32_t gl = chunk_start + l;
          if (l < chunk_lanes && donated[gl]) {
            array view = zero_budget_alias(inputs[14 + gl]);
            enc.set_output_array(view, 19 + static_cast<int>(l));
          } else {
            enc.set_output_array(
                *(l < chunk_lanes ? state_out_bind[gl] : &get_dummy_state_out()),
                19 + static_cast<int>(l));
          }
        }
        const auto chunk_params = make_chunk_params(chunk_start, chunk_lanes);
        enc.set_bytes(chunk_params, 28);
        enc.dispatch_threadgroups(
            MTL::Size(1u, 1u, size_t(chunk_lanes) * hv_),
            MTL::Size(32u, 32u, 1u));
      };
      if (num_lanes_ <= kGdnDeferredLanesChunk) {
        dispatch_chunk(0u, num_lanes_, /*bind_shared_outputs=*/true);
      } else {
        auto concurrent = enc.start_concurrent();
        for (uint32_t start = 0u; start < num_lanes_;
             start += kGdnDeferredLanesChunk) {
          const uint32_t chunk_lanes =
              std::min<uint32_t>(kGdnDeferredLanesChunk, num_lanes_ - start);
          dispatch_chunk(start, chunk_lanes, /*bind_shared_outputs=*/start == 0u);
        }
      }
    } else {
      array y_tmp({static_cast<int>(total_rows), static_cast<int>(hv_), 128},
                  mlx::core::bfloat16, nullptr, {});
      y_tmp.set_data(mlx::core::allocator::malloc(y_tmp.nbytes()));
      enc.add_temporary(y_tmp);

      auto *pipe_split =
          get_cached_gdn_pipe(d, GdnKernel::VerifyBatchDeferredLanesSplit).pipe;
      enc.set_compute_pipeline_state(pipe_split);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[2], 1);
      enc.set_input_array(*bound[3], 2);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 3);
      enc.set_input_array(*bound[5], 4);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 5);
      enc.set_input_array(*bound[8], 10);
      for (int i = 0; i < 5; ++i) {
        enc.set_input_array(*bound[9 + i], 11 + i);
      }
      auto dispatch_split_chunk = [&](uint32_t chunk_start,
                                      uint32_t chunk_lanes,
                                      bool bind_shared_outputs) {
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          if (l < chunk_lanes) {
            const uint32_t gl = chunk_start + l;
            if (donated[gl]) {
              enc.set_input_array(zero_budget_alias(inputs[14 + gl]),
                                  6 + static_cast<int>(l));
            } else {
              bind_gdn_resident_input(
                  enc, *state_in_bound[gl], inputs[14 + gl],
                  6 + static_cast<int>(l));
            }
          } else {
            enc.set_input_array(*bound[5], 6 + static_cast<int>(l));
          }
        }
        if (bind_shared_outputs) {
          enc.set_output_array(y_tmp, 16);
          enc.set_output_array(outputs[1], 21);
          enc.set_output_array(outputs[2], 22);
          enc.set_output_array(outputs[3], 23);
          enc.set_output_array(outputs[4], 24);
          enc.set_output_array(outputs[5], 25);
        }
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          const uint32_t gl = chunk_start + l;
          if (l < chunk_lanes && donated[gl]) {
            array view = zero_budget_alias(inputs[14 + gl]);
            enc.set_output_array(view, 17 + static_cast<int>(l));
          } else {
            enc.set_output_array(
                *(l < chunk_lanes ? state_out_bind[gl] : &get_dummy_state_out()),
                17 + static_cast<int>(l));
          }
        }
        const auto chunk_params = make_chunk_params(chunk_start, chunk_lanes);
        enc.set_bytes(chunk_params, 26);
        enc.dispatch_threadgroups(
            MTL::Size(1u, v_splits_, size_t(chunk_lanes) * hv_),
            MTL::Size(32u, 32u / v_splits_, 1u));
      };
      if (num_lanes_ <= kGdnDeferredLanesChunk) {
        dispatch_split_chunk(0u, num_lanes_, /*bind_shared_outputs=*/true);
      } else {
        auto concurrent = enc.start_concurrent();
        for (uint32_t start = 0u; start < num_lanes_;
             start += kGdnDeferredLanesChunk) {
          const uint32_t chunk_lanes =
              std::min<uint32_t>(kGdnDeferredLanesChunk, num_lanes_ - start);
          dispatch_split_chunk(start, chunk_lanes,
                               /*bind_shared_outputs=*/start == 0u);
        }
      }

      const GdnVerifyBatchParams gate_params{
          num_lanes_,
          total_rows,
          prev_total_rows,
          kc,
          tiled_heads_ ? 1u : 0u,
          eps_,
          v_splits_,
          1u,
          hk_,
          hv_,
          qkv_stride_t,
          z_stride_t,
          prev_qkv_stride_t,
          a_stride_t,
          b_stride_t,
          0u,
      };
      auto *pipe_norm = get_cached_gdn_pipe(d, GdnKernel::RmsGate).pipe;
      enc.set_compute_pipeline_state(pipe_norm);
      enc.set_input_array(y_tmp, 0);
      enc.set_input_array(*bound[1], 1);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(gate_params, 4);
      enc.dispatch_threadgroups(MTL::Size(1u, hv_, total_rows),
                                MTL::Size(32u, 1u, 1u));
    }
  }

private:
  float eps_;
  bool tiled_heads_;
  uint32_t v_splits_;
  uint32_t hk_;
  uint32_t hv_;
  uint32_t num_lanes_;
  uint32_t inplace_state_mask_;
  std::array<int32_t, 9> row_offsets_;
  std::array<int32_t, 8> prev_row_offsets_;
  std::array<uint32_t, 8> prev_masks_;
  std::array<uint32_t, 8> conv_in_lane_idx_;
};

class Qwen4GdnVerifyTreeDeferred final : public mlx::core::fast::Custom {
public:
  Qwen4GdnVerifyTreeDeferred(mlx::core::Stream s, float eps, bool tiled_heads,
                             bool sigmoid_gate, uint32_t v_splits, uint32_t hk,
                             uint32_t hv, bool inplace_state)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnVerifyTreeDeferred has no fallback");
               }),
        eps_(eps), tiled_heads_(tiled_heads), sigmoid_gate_(sigmoid_gate),
        v_splits_(v_splits), hk_(hk), hv_(hv),
        inplace_state_(inplace_state) {}

  DEFINE_NAME(Qwen4GdnVerifyTreeDeferred)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4GdnVerifyTreeDeferred &>(other);
    return eps_ == o.eps_ && tiled_heads_ == o.tiled_heads_ &&
           sigmoid_gate_ == o.sigmoid_gate_ && v_splits_ == o.v_splits_ &&
           hk_ == o.hk_ && hv_ == o.hv_ && inplace_state_ == o.inplace_state_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    const int t_tot = inputs[0].shape(-2);
    const int hist_len = inputs[9].shape(1);
    const int hk = static_cast<int>(hk_);
    const int hv = static_cast<int>(hv_);
    const int width = static_cast<int>((2u * hk_ + hv_) * 128u);
    return {Shape{1, t_tot, hv * 128}, Shape{1, hv, 128, 128},
            Shape{1, hist_len, width}, Shape{t_tot, hk, 128},
            Shape{t_tot, hv, 128},     Shape{t_tot, hv},
            Shape{t_tot, hv}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnVerifyTreeDeferred requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnVerifyTreeDeferred is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    uint32_t qkv_stride_t = 0u;
    uint32_t z_stride_t = 0u;
    uint32_t a_stride_t = 0u;
    uint32_t b_stride_t = 0u;
    uint32_t prev_qkv_stride_t = 0u;
    std::array<std::optional<array>, 18> copies;
    std::array<const array *, 18> bound{};
    for (size_t i = 0; i < 18; ++i) {
      if (i == 0) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, qkv_stride_t, 8u);
      } else if (i == 1) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, z_stride_t, 8u);
      } else if (i == 2) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, a_stride_t, 4u);
      } else if (i == 3) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, b_stride_t, 4u);
      } else if (i == 4 || i == 8) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 16u, copies[i], s, enc);
      } else if (i == 9 || i == 11 || i == 12) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 8u, copies[i], s, enc);
      } else if (i == 10) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, prev_qkv_stride_t, 8u);
      } else {
        bound[i] = &ensure_gdn_contiguous_ref(inputs[i], copies[i], s, enc);
      }
    }
    bool distinct_buf = false;
    if (const void *bp = inputs[8].data_shared_ptr()
                             ? inputs[8].buffer().ptr()
                             : nullptr;
        bp != nullptr) {
      distinct_buf = true;
      for (size_t j = 0; j < inputs.size(); ++j) {
        if (j == 8) {
          continue;
        }
        const void *other_bp =
            inputs[j].data_shared_ptr() ? inputs[j].buffer().ptr() : nullptr;
        if (other_bp == bp) {
          distinct_buf = false;
          break;
        }
      }
    }
    bool donated = false;
    for (size_t i = 0; i < outputs.size(); ++i) {
      if (i == 1) {
        const auto &raw = inputs[8];
        auto &dst = outputs[1];
        // The kernel writes `s_out4` unconditionally, so callers only pass
        // `inplace_state_ == true` when `prev_path_mask != 0` and the input
        // state is owned exclusively (`Arc::strong_count == 1`). Re-verify
        // unique owned buffer, disjointness, and Metal `max_reusable_size`
        // before donating in-place (`S_pre -> S_settled`).
        const bool donate =
            inplace_state_ && distinct_buf && bound[8] == &raw &&
            !raw.is_tracer() && !dst.is_tracer() &&
            raw.dtype() == mlx::core::float32 && raw.shape() == dst.shape() &&
            raw.flags().row_contiguous && raw.offset() == 0 &&
            raw.data_shared_ptr() != nullptr &&
            raw.data_shared_ptr().use_count() == 1 &&
            raw.data_shared_ptr()->is_owned() &&
            raw.buffer_size() >= dst.nbytes() &&
            raw.buffer_size() <=
                mlx::core::allocator::max_reusable_size(dst.nbytes());
        if (donate) {
          dst.copy_shared_buffer(raw);
          donated = true;
        } else {
          dst.set_data(mlx::core::allocator::malloc(dst.nbytes()));
        }
      } else {
        outputs[i].set_data(mlx::core::allocator::malloc(outputs[i].nbytes()));
      }
    }

    const uint32_t total_rows = static_cast<uint32_t>(bound[0]->shape(-2));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[10]->shape(-2));
    const uint32_t kc = static_cast<uint32_t>(bound[9]->shape(1) + 1);
    const uint32_t flags = 1u | (sigmoid_gate_ ? 0u : 2u);
    const GdnVerifyBatchParams params{
        1u,
        total_rows,
        prev_total_rows,
        kc,
        tiled_heads_ ? 1u : 0u,
        eps_,
        v_splits_,
        flags,
        hk_,
        hv_,
        qkv_stride_t,
        z_stride_t,
        prev_qkv_stride_t,
        a_stride_t,
        b_stride_t,
        0u,
    };

    if (v_splits_ == 1u) {
      auto *pipe = get_cached_gdn_pipe(d, GdnKernel::VerifyTreeDeferred).pipe;
      enc.set_compute_pipeline_state(pipe);
      for (int i = 0; i < 18; ++i) {
        if (i == 8 && donated) {
          enc.set_input_array(zero_budget_alias(inputs[8]), 8);
        } else if (i >= 4 && i <= 8) {
          bind_gdn_resident_input(enc, *bound[i], inputs[i], i);
        } else {
          enc.set_input_array(*bound[i], i);
        }
      }
      for (int i = 0; i < 7; ++i) {
        if (i == 1 && donated) {
          array view = zero_budget_alias(inputs[8]);
          enc.set_output_array(view, 18 + i);
        } else {
          enc.set_output_array(outputs[i], 18 + i);
        }
      }
      enc.set_bytes(params, 25);
      enc.dispatch_threadgroups(MTL::Size(1u, 1u, hv_),
                                MTL::Size(32u, 32u, 1u));
    } else {
      array y_tmp({static_cast<int>(total_rows), static_cast<int>(hv_), 128},
                  mlx::core::bfloat16, nullptr, {});
      y_tmp.set_data(mlx::core::allocator::malloc(y_tmp.nbytes()));
      enc.add_temporary(y_tmp);

      auto *pipe_split =
          get_cached_gdn_pipe(d, GdnKernel::VerifyTreeDeferredSplit).pipe;
      enc.set_compute_pipeline_state(pipe_split);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[2], 1);
      enc.set_input_array(*bound[3], 2);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 3);
      bind_gdn_resident_input(enc, *bound[5], inputs[5], 4);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 5);
      if (donated) {
        enc.set_input_array(zero_budget_alias(inputs[8]), 6);
      } else {
        bind_gdn_resident_input(enc, *bound[8], inputs[8], 6);
      }
      for (int i = 1; i < 10; ++i) {
        enc.set_input_array(*bound[8 + i], 6 + i);
      }
      enc.set_output_array(y_tmp, 16);
      for (int i = 1; i < 7; ++i) {
        if (i == 1 && donated) {
          array view = zero_budget_alias(inputs[8]);
          enc.set_output_array(view, 16 + i);
        } else {
          enc.set_output_array(outputs[i], 16 + i);
        }
      }
      enc.set_bytes(params, 23);
      enc.dispatch_threadgroups(MTL::Size(1u, v_splits_, hv_),
                                MTL::Size(32u, 32u / v_splits_, 1u));

      auto *pipe_norm = get_cached_gdn_pipe(d, GdnKernel::RmsGate).pipe;
      enc.set_compute_pipeline_state(pipe_norm);
      enc.set_input_array(y_tmp, 0);
      enc.set_input_array(*bound[1], 1);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(MTL::Size(1u, hv_, total_rows),
                                MTL::Size(32u, 1u, 1u));
    }
  }

private:
  float eps_;
  bool tiled_heads_;
  bool sigmoid_gate_;
  uint32_t v_splits_;
  uint32_t hk_;
  uint32_t hv_;
  bool inplace_state_;
};

class Qwen4GdnVerifyTreeDeferredLanes final : public mlx::core::fast::Custom {
public:
  Qwen4GdnVerifyTreeDeferredLanes(
      mlx::core::Stream s, float eps, bool tiled_heads, bool sigmoid_gate,
      uint32_t v_splits, uint32_t hk, uint32_t hv, uint32_t num_lanes,
      uint32_t inplace_state_mask, std::array<int32_t, 9> row_offsets,
      std::array<int32_t, 8> prev_row_offsets,
      std::array<uint32_t, 8> prev_masks,
      std::array<uint32_t, 8> conv_in_lane_idx,
      std::array<uint16_t, 32> tree_ancestors,
      std::array<int8_t, 32 * 8> conv_taps)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnVerifyTreeDeferredLanes has no fallback");
               }),
        eps_(eps), tiled_heads_(tiled_heads), sigmoid_gate_(sigmoid_gate),
        v_splits_(v_splits), hk_(hk), hv_(hv), num_lanes_(num_lanes),
        inplace_state_mask_(inplace_state_mask), row_offsets_(row_offsets),
        prev_row_offsets_(prev_row_offsets), prev_masks_(prev_masks),
        conv_in_lane_idx_(conv_in_lane_idx), tree_ancestors_(tree_ancestors),
        conv_taps_(conv_taps) {}

  DEFINE_NAME(Qwen4GdnVerifyTreeDeferredLanes)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o =
        static_cast<const Qwen4GdnVerifyTreeDeferredLanes &>(other);
    return eps_ == o.eps_ && tiled_heads_ == o.tiled_heads_ &&
           sigmoid_gate_ == o.sigmoid_gate_ && v_splits_ == o.v_splits_ &&
           hk_ == o.hk_ && hv_ == o.hv_ && num_lanes_ == o.num_lanes_ &&
           inplace_state_mask_ == o.inplace_state_mask_ &&
           row_offsets_ == o.row_offsets_ &&
           prev_row_offsets_ == o.prev_row_offsets_ &&
           prev_masks_ == o.prev_masks_ &&
           conv_in_lane_idx_ == o.conv_in_lane_idx_ &&
           tree_ancestors_ == o.tree_ancestors_ &&
           conv_taps_ == o.conv_taps_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    const int t_tot = inputs[0].shape(-2);
    const int lanes = static_cast<int>(num_lanes_);
    const int hist_len = inputs[8].shape(1);
    const int hk = static_cast<int>(hk_);
    const int hv = static_cast<int>(hv_);
    const int width = static_cast<int>((2u * hk_ + hv_) * 128u);
    std::vector<Shape> shapes{
        Shape{1, t_tot, hv * 128}, Shape{lanes, hist_len, width},
        Shape{t_tot, hk, 128},     Shape{t_tot, hv, 128},
        Shape{t_tot, hv},          Shape{t_tot, hv},
    };
    shapes.reserve(6 + num_lanes_);
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      shapes.push_back(Shape{1, hv, 128, 128});
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnVerifyTreeDeferredLanes requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error(
        "Qwen4GdnVerifyTreeDeferredLanes is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    uint32_t qkv_stride_t = 0u;
    uint32_t z_stride_t = 0u;
    uint32_t a_stride_t = 0u;
    uint32_t b_stride_t = 0u;
    uint32_t prev_qkv_stride_t = 0u;
    std::array<std::optional<array>, 14> copies;
    std::array<const array *, 14> bound{};
    for (size_t i = 0; i < 14; ++i) {
      if (i == 0) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, qkv_stride_t, 8u);
      } else if (i == 1) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, z_stride_t, 8u);
      } else if (i == 2) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, a_stride_t, 4u);
      } else if (i == 3) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, b_stride_t, 4u);
      } else if (i == 4) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 16u, copies[i], s, enc);
      } else if (i == 8 || i == 10 || i == 11) {
        bound[i] = &ensure_gdn_aligned_ref(inputs[i], 8u, copies[i], s, enc);
      } else if (i == 9) {
        bound[i] = &ensure_gdn_strided_2d_ref(
            inputs[i], copies[i], s, enc, prev_qkv_stride_t, 8u);
      } else {
        bound[i] = &ensure_gdn_contiguous_ref(inputs[i], copies[i], s, enc);
      }
    }

    std::array<std::optional<array>, kGdnDeferredLanesMaxLanes> state_in_copies;
    std::array<const array *, kGdnDeferredLanesMaxLanes> state_in_bound{};
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      state_in_bound[l] = &ensure_gdn_aligned_ref(
          inputs[14 + l], 16u, state_in_copies[l], s, enc);
    }

    for (size_t i = 0; i < 6; ++i) {
      outputs[i].set_data(mlx::core::allocator::malloc(outputs[i].nbytes()));
    }

    std::optional<array> dummy_state_out;
    auto get_dummy_state_out = [&]() -> array & {
      if (!dummy_state_out.has_value()) {
        array dummy({4}, mlx::core::float32, nullptr, {});
        dummy.set_data(mlx::core::allocator::malloc(dummy.nbytes()));
        enc.add_temporary(dummy);
        dummy_state_out.emplace(std::move(dummy));
      }
      return *dummy_state_out;
    };

    std::array<bool, kGdnDeferredLanesMaxLanes> distinct_buf{};
    const size_t total_inputs = inputs.size();
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      const size_t self_idx = 14u + l;
      const void *bp = inputs[self_idx].data_shared_ptr()
                           ? inputs[self_idx].buffer().ptr()
                           : nullptr;
      if (bp == nullptr) {
        distinct_buf[l] = false;
        continue;
      }
      bool unique = true;
      for (size_t j = 0u; j < total_inputs; ++j) {
        if (j == self_idx) {
          continue;
        }
        const void *other_bp =
            inputs[j].data_shared_ptr() ? inputs[j].buffer().ptr() : nullptr;
        if (other_bp == bp) {
          unique = false;
          break;
        }
      }
      distinct_buf[l] = unique;
    }

    uint32_t write_state_mask = 0u;
    std::array<array *, kGdnDeferredLanesMaxLanes> state_out_bind{};
    std::array<bool, kGdnDeferredLanesMaxLanes> donated{};
    for (uint32_t l = 0u; l < num_lanes_; ++l) {
      const auto &raw = inputs[14 + l];
      auto &dst = outputs[6 + l];
      if (prev_masks_[l] == 0u && raw.flags().row_contiguous &&
          (raw.offset() % 16u) == 0u) {
        dst.copy_shared_buffer(raw);
        state_out_bind[l] = &get_dummy_state_out();
      } else {
        const bool donate =
            ((inplace_state_mask_ & (1u << l)) != 0u) && distinct_buf[l] &&
            state_in_bound[l] == &raw && !raw.is_tracer() && !dst.is_tracer() &&
            raw.dtype() == mlx::core::float32 && raw.shape() == dst.shape() &&
            raw.flags().row_contiguous && raw.offset() == 0 &&
            raw.data_shared_ptr() != nullptr &&
            raw.data_shared_ptr().use_count() == 1 &&
            raw.data_shared_ptr()->is_owned() &&
            raw.buffer_size() >= dst.nbytes() &&
            raw.buffer_size() <=
                mlx::core::allocator::max_reusable_size(dst.nbytes());
        if (donate) {
          dst.copy_shared_buffer(raw);
          donated[l] = true;
        } else {
          dst.set_data(mlx::core::allocator::malloc(dst.nbytes()));
        }
        state_out_bind[l] = &dst;
        write_state_mask |= (1u << l);
      }
    }
    for (uint32_t l = num_lanes_; l < kGdnDeferredLanesMaxLanes; ++l) {
      state_out_bind[l] = &get_dummy_state_out();
    }

    const uint32_t total_rows = static_cast<uint32_t>(bound[0]->shape(-2));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[9]->shape(-2));
    const uint32_t kc = static_cast<uint32_t>(bound[8]->shape(1) + 1);
    const uint32_t gate_flags = 1u | (sigmoid_gate_ ? 0u : 2u);
    auto make_chunk_params = [&](uint32_t chunk_start,
                                 uint32_t chunk_lanes) -> GdnVerifyTreeLanesParams {
      GdnVerifyTreeLanesParams params{};
      params.num_lanes = chunk_lanes;
      params.total_rows = total_rows;
      params.prev_total_rows = prev_total_rows;
      params.kc = kc;
      params.tiled_heads = tiled_heads_ ? 1u : 0u;
      params.eps = eps_;
      params.v_splits = v_splits_;
      params.flags = gate_flags;
      params.hk = hk_;
      params.hv = hv_;
      params.qkv_stride_t = qkv_stride_t;
      params.z_stride_t = z_stride_t;
      params.prev_qkv_stride_t = prev_qkv_stride_t;
      params.write_state_mask = (write_state_mask >> chunk_start) & 0xFu;
      for (uint32_t i = 0u; i <= chunk_lanes; ++i) {
        params.row_offsets[i] = row_offsets_[chunk_start + i];
      }
      for (uint32_t i = 0u; i < chunk_lanes; ++i) {
        params.prev_row_offsets[i] = prev_row_offsets_[chunk_start + i];
        params.prev_masks[i] = prev_masks_[chunk_start + i];
        params.conv_in_lane_idx[i] = conv_in_lane_idx_[chunk_start + i];
      }
      params.a_stride_t = a_stride_t;
      params.b_stride_t = b_stride_t;
      params.conv_out_lane_offset = chunk_start;
      params._pad1 = 0u;
      params._pad2 = 0u;
      for (uint32_t r = 0u; r < 32u; ++r) {
        params.tree_ancestors[r] = tree_ancestors_[r];
      }
      for (uint32_t k = 0u; k < 32u * 8u; ++k) {
        params.conv_taps[k] = conv_taps_[k];
      }
      return params;
    };

    if (v_splits_ == 1u) {
      auto *pipe =
          get_cached_gdn_pipe(d, GdnKernel::VerifyTreeDeferredLanes).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[1], 1);
      enc.set_input_array(*bound[2], 2);
      enc.set_input_array(*bound[3], 3);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 4);
      enc.set_input_array(*bound[5], 5);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 6);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 7);
      enc.set_input_array(*bound[8], 12);
      for (int i = 0; i < 5; ++i) {
        enc.set_input_array(*bound[9 + i], 13 + i);
      }
      auto dispatch_chunk = [&](uint32_t chunk_start, uint32_t chunk_lanes,
                                bool bind_shared_outputs) {
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          if (l < chunk_lanes) {
            const uint32_t gl = chunk_start + l;
            if (donated[gl]) {
              enc.set_input_array(zero_budget_alias(inputs[14 + gl]),
                                  8 + static_cast<int>(l));
            } else {
              bind_gdn_resident_input(
                  enc, *state_in_bound[gl], inputs[14 + gl],
                  8 + static_cast<int>(l));
            }
          } else {
            enc.set_input_array(*bound[5], 8 + static_cast<int>(l));
          }
        }
        if (bind_shared_outputs) {
          enc.set_output_array(outputs[0], 18);
          enc.set_output_array(outputs[1], 23);
          enc.set_output_array(outputs[2], 24);
          enc.set_output_array(outputs[3], 25);
          enc.set_output_array(outputs[4], 26);
          enc.set_output_array(outputs[5], 27);
        }
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          const uint32_t gl = chunk_start + l;
          if (l < chunk_lanes && donated[gl]) {
            array view = zero_budget_alias(inputs[14 + gl]);
            enc.set_output_array(view, 19 + static_cast<int>(l));
          } else {
            enc.set_output_array(
                *(l < chunk_lanes ? state_out_bind[gl] : &get_dummy_state_out()),
                19 + static_cast<int>(l));
          }
        }
        const auto chunk_params = make_chunk_params(chunk_start, chunk_lanes);
        enc.set_bytes(chunk_params, 28);
        enc.dispatch_threadgroups(
            MTL::Size(1u, 1u, size_t(chunk_lanes) * hv_),
            MTL::Size(32u, 32u, 1u));
      };
      if (num_lanes_ <= kGdnDeferredLanesChunk) {
        dispatch_chunk(0u, num_lanes_, /*bind_shared_outputs=*/true);
      } else {
        auto concurrent = enc.start_concurrent();
        for (uint32_t start = 0u; start < num_lanes_;
             start += kGdnDeferredLanesChunk) {
          const uint32_t chunk_lanes =
              std::min<uint32_t>(kGdnDeferredLanesChunk, num_lanes_ - start);
          dispatch_chunk(start, chunk_lanes, /*bind_shared_outputs=*/start == 0u);
        }
      }
    } else {
      array y_tmp({static_cast<int>(total_rows), static_cast<int>(hv_), 128},
                  mlx::core::bfloat16, nullptr, {});
      y_tmp.set_data(mlx::core::allocator::malloc(y_tmp.nbytes()));
      enc.add_temporary(y_tmp);

      auto *pipe_split =
          get_cached_gdn_pipe(d, GdnKernel::VerifyTreeDeferredLanesSplit).pipe;
      enc.set_compute_pipeline_state(pipe_split);
      enc.set_input_array(*bound[0], 0);
      enc.set_input_array(*bound[2], 1);
      enc.set_input_array(*bound[3], 2);
      bind_gdn_resident_input(enc, *bound[4], inputs[4], 3);
      enc.set_input_array(*bound[5], 4);
      bind_gdn_resident_input(enc, *bound[6], inputs[6], 5);
      enc.set_input_array(*bound[8], 10);
      for (int i = 0; i < 5; ++i) {
        enc.set_input_array(*bound[9 + i], 11 + i);
      }
      auto dispatch_split_chunk = [&](uint32_t chunk_start,
                                      uint32_t chunk_lanes,
                                      bool bind_shared_outputs) {
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          if (l < chunk_lanes) {
            const uint32_t gl = chunk_start + l;
            if (donated[gl]) {
              enc.set_input_array(zero_budget_alias(inputs[14 + gl]),
                                  6 + static_cast<int>(l));
            } else {
              bind_gdn_resident_input(
                  enc, *state_in_bound[gl], inputs[14 + gl],
                  6 + static_cast<int>(l));
            }
          } else {
            enc.set_input_array(*bound[5], 6 + static_cast<int>(l));
          }
        }
        if (bind_shared_outputs) {
          enc.set_output_array(y_tmp, 16);
          enc.set_output_array(outputs[1], 21);
          enc.set_output_array(outputs[2], 22);
          enc.set_output_array(outputs[3], 23);
          enc.set_output_array(outputs[4], 24);
          enc.set_output_array(outputs[5], 25);
        }
        for (uint32_t l = 0u; l < kGdnDeferredLanesChunk; ++l) {
          const uint32_t gl = chunk_start + l;
          if (l < chunk_lanes && donated[gl]) {
            array view = zero_budget_alias(inputs[14 + gl]);
            enc.set_output_array(view, 17 + static_cast<int>(l));
          } else {
            enc.set_output_array(
                *(l < chunk_lanes ? state_out_bind[gl] : &get_dummy_state_out()),
                17 + static_cast<int>(l));
          }
        }
        const auto chunk_params = make_chunk_params(chunk_start, chunk_lanes);
        enc.set_bytes(chunk_params, 26);
        enc.dispatch_threadgroups(
            MTL::Size(1u, v_splits_, size_t(chunk_lanes) * hv_),
            MTL::Size(32u, 32u / v_splits_, 1u));
      };
      if (num_lanes_ <= kGdnDeferredLanesChunk) {
        dispatch_split_chunk(0u, num_lanes_, /*bind_shared_outputs=*/true);
      } else {
        auto concurrent = enc.start_concurrent();
        for (uint32_t start = 0u; start < num_lanes_;
             start += kGdnDeferredLanesChunk) {
          const uint32_t chunk_lanes =
              std::min<uint32_t>(kGdnDeferredLanesChunk, num_lanes_ - start);
          dispatch_split_chunk(start, chunk_lanes,
                               /*bind_shared_outputs=*/start == 0u);
        }
      }

      const GdnVerifyBatchParams gate_params{
          num_lanes_,
          total_rows,
          prev_total_rows,
          kc,
          tiled_heads_ ? 1u : 0u,
          eps_,
          v_splits_,
          gate_flags,
          hk_,
          hv_,
          qkv_stride_t,
          z_stride_t,
          prev_qkv_stride_t,
          a_stride_t,
          b_stride_t,
          0u,
      };
      auto *pipe_norm = get_cached_gdn_pipe(d, GdnKernel::RmsGate).pipe;
      enc.set_compute_pipeline_state(pipe_norm);
      enc.set_input_array(y_tmp, 0);
      enc.set_input_array(*bound[1], 1);
      bind_gdn_resident_input(enc, *bound[7], inputs[7], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(gate_params, 4);
      enc.dispatch_threadgroups(MTL::Size(1u, hv_, total_rows),
                                MTL::Size(32u, 1u, 1u));
    }
  }

private:
  float eps_;
  bool tiled_heads_;
  bool sigmoid_gate_;
  uint32_t v_splits_;
  uint32_t hk_;
  uint32_t hv_;
  uint32_t num_lanes_;
  uint32_t inplace_state_mask_;
  std::array<int32_t, 9> row_offsets_;
  std::array<int32_t, 8> prev_row_offsets_;
  std::array<uint32_t, 8> prev_masks_;
  std::array<uint32_t, 8> conv_in_lane_idx_;
  std::array<uint16_t, 32> tree_ancestors_;
  std::array<int8_t, 32 * 8> conv_taps_;
};

class Qwen4GdnReplaySettle final : public mlx::core::fast::Custom {
public:
  Qwen4GdnReplaySettle(mlx::core::Stream s, bool tiled_heads,
                       uint32_t v_splits, bool prev_is_mask, uint32_t hk,
                       uint32_t hv)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnReplaySettle has no fallback");
               }),
        tiled_heads_(tiled_heads), v_splits_(v_splits),
        prev_is_mask_(prev_is_mask), hk_(hk), hv_(hv) {}

  DEFINE_NAME(Qwen4GdnReplaySettle)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4GdnReplaySettle &>(other);
    return tiled_heads_ == o.tiled_heads_ && v_splits_ == o.v_splits_ &&
           prev_is_mask_ == o.prev_is_mask_ && hk_ == o.hk_ && hv_ == o.hv_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnReplaySettle requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnReplaySettle is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    uint32_t prev_qkv_stride_t = 0u;
    std::vector<array> bound;
    bound.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (i == 0) {
        bound.push_back(ensure_gdn_aligned16(inputs[i], s, enc));
      } else if (i == 2) {
        bound.push_back(
            ensure_gdn_strided_2d(inputs[i], s, enc, prev_qkv_stride_t));
      } else {
        bound.push_back(ensure_gdn_contiguous(inputs[i], s, enc));
      }
    }

    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t num_lanes = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[2].shape(0));
    const uint32_t kc = static_cast<uint32_t>(bound[1].shape(1) + 1);
    const GdnReplaySettleParams params{
        num_lanes,
        prev_total_rows,
        kc,
        tiled_heads_ ? 1u : 0u,
        v_splits_,
        prev_is_mask_ ? 1u : 0u,
        hk_,
        hv_,
        prev_qkv_stride_t,
        0u,
    };

    auto *pipe = get_cached_gdn_pipe(d, GdnKernel::ReplaySettle).pipe;
    enc.set_compute_pipeline_state(pipe);
    bind_gdn_resident_input(enc, bound[0], inputs[0], 0);
    for (int i = 1; i < 9; ++i) {
      enc.set_input_array(bound[i], i);
    }
    enc.set_output_array(outputs[0], 9);
    enc.set_output_array(outputs[1], 10);
    enc.set_bytes(params, 11);
    enc.dispatch_threadgroups(
        MTL::Size(1u, v_splits_, size_t(num_lanes) * hv_),
        MTL::Size(32u, 32u / v_splits_, 1u));
  }

private:
  bool tiled_heads_;
  uint32_t v_splits_;
  bool prev_is_mask_;
  uint32_t hk_;
  uint32_t hv_;
};

bool gdn_state_is_donatable_ref(const array &s_ref) {
  return s_ref.is_available() && !s_ref.is_tracer() &&
         s_ref.data_shared_ptr() != nullptr && s_ref.is_donatable() &&
         s_ref.offset() == 0 && s_ref.flags().row_contiguous &&
         s_ref.data_shared_ptr().use_count() == 1 &&
         s_ref.data_shared_ptr()->is_owned() &&
         s_ref.dtype() == mlx::core::float32 && s_ref.ndim() == 4 &&
         s_ref.shape(0) == 1 && s_ref.shape(1) >= 1 &&
         s_ref.shape(2) == 128 && s_ref.shape(3) == 128 &&
         s_ref.buffer_size() >= s_ref.nbytes() &&
         s_ref.buffer_size() <=
             mlx::core::allocator::max_reusable_size(s_ref.nbytes());
}
#endif

} // namespace

extern "C" bool mlx_qwen4_gdn_state_can_donate(const mlx_array *state) {
  if (!state)
    return false;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    const auto &s_ref = *reinterpret_cast<const array *>(state);
    return gdn_state_is_donatable_ref(s_ref);
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_decode_batch(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    mlx_array *state_in, mlx_array *conv_in, double eps,
    mlx_array **out_y, mlx_array **out_state, mlx_array **out_conv) {
  if (!out_y || !out_state || !out_conv)
    return false;
  *out_y = nullptr;
  *out_state = nullptr;
  *out_conv = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu) ||
        !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv || !z || !a || !b || !conv_w || !scale || !dt || !norm_w ||
        !state_in || !conv_in) {
      return false;
    }
    auto qkv_a = *reinterpret_cast<array *>(qkv);
    auto z_a = *reinterpret_cast<array *>(z);
    auto a_a = *reinterpret_cast<array *>(a);
    auto b_a = *reinterpret_cast<array *>(b);
    auto conv_a = *reinterpret_cast<array *>(conv_w);
    auto scale_a = *reinterpret_cast<array *>(scale);
    auto dt_a = *reinterpret_cast<array *>(dt);
    auto norm_a = *reinterpret_cast<array *>(norm_w);
    auto state_a = *reinterpret_cast<array *>(state_in);
    auto cin_a = *reinterpret_cast<array *>(conv_in);

    if (qkv_a.dtype() != mlx::core::bfloat16 ||
        z_a.dtype() != mlx::core::bfloat16 ||
        (a_a.dtype() != mlx::core::float32 &&
         a_a.dtype() != mlx::core::bfloat16) ||
        (b_a.dtype() != mlx::core::float32 &&
         b_a.dtype() != mlx::core::bfloat16) ||
        conv_a.dtype() != mlx::core::float32 ||
        scale_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        norm_a.dtype() != mlx::core::float32 ||
        state_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16) {
      return false;
    }
    if (state_a.ndim() != 4 || state_a.shape(0) < 1 || state_a.shape(1) < 1 ||
        state_a.shape(2) != 128 || state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    const int hv = state_a.shape(1);
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7) {
      return false;
    }
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    const int width = cin_a.shape(2);
    const int v_width = hv * 128;
    if (width <= v_width || ((width - v_width) % 256) != 0) {
      return false;
    }
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0) {
      return false;
    }
    if (qkv_a.size() != size_t(num_lanes) * size_t(width) ||
        z_a.size() != size_t(num_lanes) * size_t(v_width) ||
        a_a.size() != size_t(num_lanes) * size_t(hv) ||
        b_a.size() != size_t(num_lanes) * size_t(hv) ||
        conv_a.size() != size_t(width) * size_t(kc) ||
        scale_a.size() != size_t(hv) || dt_a.size() != size_t(hv) ||
        norm_a.size() != 128) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    uint32_t v_splits = 0u;
    if (const auto &full_e = get_cached_gdn_pipe(dev, GdnKernel::DecodeBatch);
        full_e.pipe && full_e.simd_width == 32u &&
        choose_gdn_v_splits(full_e.max_tg_threads, true) == 1u) {
      v_splits = 1u;
    } else {
      const auto &split_e =
          get_cached_gdn_pipe(dev, GdnKernel::DecodeBatchSplit);
      const auto &norm_e = get_cached_gdn_pipe(dev, GdnKernel::RmsGate);
      if (!split_e.pipe || split_e.simd_width != 32u || !norm_e.pipe ||
          norm_e.simd_width != 32u || norm_e.max_tg_threads < 32u) {
        return false;
      }
      v_splits = choose_gdn_v_splits(split_e.max_tg_threads, false);
      if (v_splits < 2u) {
        return false;
      }
    }

    qkv_a = ensure_gdn_2d_or_b1(std::move(qkv_a), num_lanes, width);
    z_a = ensure_gdn_2d_or_b1(std::move(z_a), num_lanes, v_width);
    a_a = ensure_gdn_2d_or_b1(
        a_a.dtype() == mlx::core::float32
            ? std::move(a_a)
            : mlx::core::astype(a_a, mlx::core::float32),
        num_lanes, hv);
    b_a = ensure_gdn_2d_or_b1(
        b_a.dtype() == mlx::core::float32
            ? std::move(b_a)
            : mlx::core::astype(b_a, mlx::core::float32),
        num_lanes, hv);
    conv_a = ensure_gdn_shape(std::move(conv_a), {width, kc});
    scale_a = ensure_gdn_shape(std::move(scale_a), {hv});
    dt_a = ensure_gdn_shape(std::move(dt_a), {hv});
    norm_a = ensure_gdn_shape(std::move(norm_a), {128});

    std::vector<array> inputs{
        std::move(qkv_a),  std::move(z_a),    std::move(a_a),
        std::move(b_a),    std::move(conv_a), std::move(scale_a),
        std::move(dt_a),   std::move(norm_a), std::move(state_a),
        std::move(cin_a),
    };
    auto prim = std::make_shared<Qwen4GdnDecodeBatch>(
        stream, static_cast<float>(eps), /*tiled_heads=*/true, v_splits,
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv));
    auto res = array::make_arrays(
        {Shape{1, num_lanes, v_width}, Shape{num_lanes, hv, 128, 128},
         Shape{num_lanes, hist_len, width}},
        {mlx::core::bfloat16, mlx::core::float32, mlx::core::bfloat16},
        prim, std::move(inputs));
    auto y = std::make_unique<array>(std::move(res[0]));
    auto st = std::make_unique<array>(std::move(res[1]));
    auto cv = std::make_unique<array>(std::move(res[2]));
    *out_y = reinterpret_cast<mlx_array *>(y.release());
    *out_state = reinterpret_cast<mlx_array *>(st.release());
    *out_conv = reinterpret_cast<mlx_array *>(cv.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN decode batch: " << e.what() << std::endl;
    return false;
  }
#else
  (void)qkv;
  (void)z;
  (void)a;
  (void)b;
  (void)conv_w;
  (void)scale;
  (void)dt;
  (void)norm_w;
  (void)state_in;
  (void)conv_in;
  (void)eps;
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_verify_batch_deferred(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    mlx_array *state_in, mlx_array *conv_in, mlx_array *prev_qkv,
    mlx_array *prev_k, mlx_array *prev_v, mlx_array *prev_g,
    mlx_array *prev_beta, mlx_array *row_offsets, mlx_array *prev_row_offsets,
    mlx_array *prev_keep, double eps, bool tiled_heads, mlx_array **outputs) {
  if (!outputs)
    return false;
  for (int i = 0; i < 7; ++i)
    outputs[i] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu) ||
        !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv || !z || !a || !b || !conv_w || !scale || !dt || !norm_w ||
        !state_in || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !row_offsets || !prev_row_offsets || !prev_keep) {
      return false;
    }
    auto qkv_a = *reinterpret_cast<array *>(qkv);
    auto z_a = *reinterpret_cast<array *>(z);
    auto a_a = *reinterpret_cast<array *>(a);
    auto b_a = *reinterpret_cast<array *>(b);
    auto conv_a = *reinterpret_cast<array *>(conv_w);
    auto scale_a = *reinterpret_cast<array *>(scale);
    auto dt_a = *reinterpret_cast<array *>(dt);
    auto norm_a = *reinterpret_cast<array *>(norm_w);
    auto state_a = *reinterpret_cast<array *>(state_in);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);
    auto roff_a = *reinterpret_cast<array *>(row_offsets);
    auto proff_a = *reinterpret_cast<array *>(prev_row_offsets);
    auto pkeep_a = *reinterpret_cast<array *>(prev_keep);

    const bool prev_is_mask = (pkeep_a.dtype() == mlx::core::uint32);
    if (qkv_a.dtype() != mlx::core::bfloat16 ||
        z_a.dtype() != mlx::core::bfloat16 ||
        (a_a.dtype() != mlx::core::float32 &&
         a_a.dtype() != mlx::core::bfloat16) ||
        (b_a.dtype() != mlx::core::float32 &&
         b_a.dtype() != mlx::core::bfloat16) ||
        conv_a.dtype() != mlx::core::float32 ||
        scale_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        norm_a.dtype() != mlx::core::float32 ||
        state_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32 ||
        roff_a.dtype() != mlx::core::int32 ||
        proff_a.dtype() != mlx::core::int32 ||
        (!prev_is_mask && pkeep_a.dtype() != mlx::core::int32)) {
      return false;
    }

    if (state_a.ndim() != 4 || state_a.shape(0) < 1 || state_a.shape(1) < 1 ||
        state_a.shape(2) != 128 || state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    const int hv = state_a.shape(1);
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7) {
      return false;
    }
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    const int width = cin_a.shape(2);
    const int v_width = hv * 128;
    if (width <= v_width || ((width - v_width) % 256) != 0) {
      return false;
    }
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0) {
      return false;
    }

    int t_tot = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1 && qkv_a.shape(2) == width) {
      t_tot = qkv_a.shape(1);
    } else if (qkv_a.ndim() == 2 && qkv_a.shape(1) == width) {
      t_tot = qkv_a.shape(0);
    } else {
      return false;
    }
    if (t_tot < 1 || z_a.size() != size_t(t_tot) * size_t(v_width) ||
        a_a.size() != size_t(t_tot) * size_t(hv) ||
        b_a.size() != size_t(t_tot) * size_t(hv)) {
      return false;
    }
    if (conv_a.size() != size_t(width) * size_t(kc) ||
        scale_a.size() != size_t(hv) || dt_a.size() != size_t(hv) ||
        norm_a.size() != 128) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != width) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, hk, 128} ||
        pv_a.shape() != Shape{p_tot, hv, 128} ||
        pg_a.shape() != Shape{p_tot, hv} ||
        pb_a.shape() != Shape{p_tot, hv} ||
        roff_a.shape() != Shape{num_lanes + 1} ||
        proff_a.shape() != Shape{num_lanes + 1} ||
        pkeep_a.shape() != Shape{num_lanes}) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    uint32_t v_splits = 0u;
    if (const auto &full_e =
            get_cached_gdn_pipe(dev, GdnKernel::VerifyBatchDeferred);
        full_e.pipe && full_e.simd_width == 32u &&
        choose_gdn_v_splits(full_e.max_tg_threads, true) == 1u) {
      v_splits = 1u;
    } else {
      const auto &split_e =
          get_cached_gdn_pipe(dev, GdnKernel::VerifyBatchDeferredSplit);
      const auto &norm_e = get_cached_gdn_pipe(dev, GdnKernel::RmsGate);
      if (!split_e.pipe || split_e.simd_width != 32u || !norm_e.pipe ||
          norm_e.simd_width != 32u || norm_e.max_tg_threads < 32u) {
        return false;
      }
      v_splits = choose_gdn_v_splits(split_e.max_tg_threads, false);
      if (v_splits < 2u) {
        return false;
      }
    }

    qkv_a = ensure_gdn_2d_or_b1(std::move(qkv_a), t_tot, width);
    z_a = ensure_gdn_2d_or_b1(std::move(z_a), t_tot, v_width);
    a_a = ensure_gdn_2d_or_b1(
        a_a.dtype() == mlx::core::float32
            ? std::move(a_a)
            : mlx::core::astype(a_a, mlx::core::float32),
        t_tot, hv);
    b_a = ensure_gdn_2d_or_b1(
        b_a.dtype() == mlx::core::float32
            ? std::move(b_a)
            : mlx::core::astype(b_a, mlx::core::float32),
        t_tot, hv);
    conv_a = ensure_gdn_shape(std::move(conv_a), {width, kc});
    scale_a = ensure_gdn_shape(std::move(scale_a), {hv});
    dt_a = ensure_gdn_shape(std::move(dt_a), {hv});
    norm_a = ensure_gdn_shape(std::move(norm_a), {128});

    std::vector<array> inputs{
        std::move(qkv_a),  std::move(z_a),     std::move(a_a),
        std::move(b_a),    std::move(conv_a),  std::move(scale_a),
        std::move(dt_a),   std::move(norm_a),  std::move(state_a),
        std::move(cin_a),  std::move(pqkv_a),  std::move(pk_a),
        std::move(pv_a),   std::move(pg_a),    std::move(pb_a),
        std::move(roff_a), std::move(proff_a), std::move(pkeep_a),
    };
    auto prim = std::make_shared<Qwen4GdnVerifyBatchDeferred>(
        stream, static_cast<float>(eps), tiled_heads, v_splits, prev_is_mask,
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv));
    auto res = array::make_arrays(
        {Shape{1, t_tot, v_width}, Shape{num_lanes, hv, 128, 128},
         Shape{num_lanes, hist_len, width}, Shape{t_tot, hk, 128},
         Shape{t_tot, hv, 128}, Shape{t_tot, hv}, Shape{t_tot, hv}},
        {mlx::core::bfloat16, mlx::core::float32, mlx::core::bfloat16,
         mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::float32,
         mlx::core::float32},
        prim, std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(7);
    for (auto &v : res) {
      owned.push_back(std::make_unique<array>(std::move(v)));
    }
    for (int i = 0; i < 7; ++i) {
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN verify batch deferred: " << e.what() << std::endl;
    return false;
  }
#else
  (void)qkv;
  (void)z;
  (void)a;
  (void)b;
  (void)conv_w;
  (void)scale;
  (void)dt;
  (void)norm_w;
  (void)state_in;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)row_offsets;
  (void)prev_row_offsets;
  (void)prev_keep;
  (void)eps;
  (void)tiled_heads;
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_verify_batch_deferred_lanes(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    const mlx_array *const *state_ins, int num_lanes, mlx_array *conv_in,
    mlx_array *prev_qkv, mlx_array *prev_k, mlx_array *prev_v,
    mlx_array *prev_g, mlx_array *prev_beta, const int32_t *row_offsets,
    const int32_t *prev_row_offsets, const uint32_t *prev_masks,
    const uint32_t *conv_in_lane_idx, uint32_t inplace_state_mask, double eps,
    bool tiled_heads, mlx_array **outputs) {
  if (!outputs || num_lanes < 1 || num_lanes > 8)
    return false;
  for (int i = 0; i < 6 + num_lanes; ++i)
    outputs[i] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu) ||
        !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv || !z || !a || !b || !conv_w || !scale || !dt || !norm_w ||
        !state_ins || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !row_offsets || !prev_row_offsets || !prev_masks ||
        !conv_in_lane_idx) {
      return false;
    }
    for (int l = 0; l < num_lanes; ++l) {
      if (!state_ins[l]) {
        return false;
      }
    }

    auto qkv_a = *reinterpret_cast<array *>(qkv);
    auto z_a = *reinterpret_cast<array *>(z);
    auto a_a = *reinterpret_cast<array *>(a);
    auto b_a = *reinterpret_cast<array *>(b);
    auto conv_a = *reinterpret_cast<array *>(conv_w);
    auto scale_a = *reinterpret_cast<array *>(scale);
    auto dt_a = *reinterpret_cast<array *>(dt);
    auto norm_a = *reinterpret_cast<array *>(norm_w);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);

    if (qkv_a.dtype() != mlx::core::bfloat16 ||
        z_a.dtype() != mlx::core::bfloat16 ||
        (a_a.dtype() != mlx::core::float32 &&
         a_a.dtype() != mlx::core::bfloat16) ||
        (b_a.dtype() != mlx::core::float32 &&
         b_a.dtype() != mlx::core::bfloat16) ||
        conv_a.dtype() != mlx::core::float32 ||
        scale_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        norm_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32) {
      return false;
    }

    // Verify native MLX donatability per lane BEFORE copying any state handle
    // into `states`, `inputs`, or `array::make_arrays` (which bumps
    // `array_desc_.use_count()` across sibling outputs). Inspecting `s_ref`
    // strictly by reference ensures `s_ref.is_donatable()` is true iff no
    // lazy graph consumer, evaluated view/reshape/slice, or extra handle
    // shares the descriptor or underlying storage buffer.
    uint32_t verified_inplace_mask = 0u;
    int hv = 0;
    for (int l = 0; l < num_lanes; ++l) {
      const auto &s_ref = *reinterpret_cast<const array *>(state_ins[l]);
      if (s_ref.dtype() != mlx::core::float32 || s_ref.ndim() != 4 ||
          s_ref.shape(0) != 1 || s_ref.shape(1) < 1 || s_ref.shape(2) != 128 ||
          s_ref.shape(3) != 128) {
        return false;
      }
      if (l == 0) {
        hv = s_ref.shape(1);
      } else if (s_ref.shape(1) != hv) {
        return false;
      }
      if (((inplace_state_mask & (1u << l)) != 0u) && prev_masks[l] != 0u) {
        bool dup_lane = false;
        for (int j = 0; j < num_lanes; ++j) {
          if (j != l &&
              (state_ins[j] == state_ins[l] ||
               (state_ins[j] != nullptr &&
                reinterpret_cast<const array *>(state_ins[j])->id() ==
                    s_ref.id()))) {
            dup_lane = true;
            break;
          }
        }
        if (!dup_lane && gdn_state_is_donatable_ref(s_ref)) {
          verified_inplace_mask |= (1u << l);
        }
      }
    }

    std::vector<array> states;
    states.reserve(num_lanes);
    for (int l = 0; l < num_lanes; ++l) {
      states.push_back(*reinterpret_cast<const array *>(state_ins[l]));
    }

    if (cin_a.ndim() != 3 || cin_a.shape(0) < 1 || cin_a.shape(1) < 1 ||
        cin_a.shape(1) > 7) {
      return false;
    }
    const uint32_t conv_in_lanes = static_cast<uint32_t>(cin_a.shape(0));
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    const int width = cin_a.shape(2);
    const int v_width = hv * 128;
    if (width <= v_width || ((width - v_width) % 256) != 0) {
      return false;
    }
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0) {
      return false;
    }

    int t_tot = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1 && qkv_a.shape(2) == width) {
      t_tot = qkv_a.shape(1);
    } else if (qkv_a.ndim() == 2 && qkv_a.shape(1) == width) {
      t_tot = qkv_a.shape(0);
    } else {
      return false;
    }
    if (t_tot < 1 || z_a.size() != size_t(t_tot) * size_t(v_width) ||
        a_a.size() != size_t(t_tot) * size_t(hv) ||
        b_a.size() != size_t(t_tot) * size_t(hv)) {
      return false;
    }
    if (conv_a.size() != size_t(width) * size_t(kc) ||
        scale_a.size() != size_t(hv) || dt_a.size() != size_t(hv) ||
        norm_a.size() != 128) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != width) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, hk, 128} ||
        pv_a.shape() != Shape{p_tot, hv, 128} ||
        pg_a.shape() != Shape{p_tot, hv} ||
        pb_a.shape() != Shape{p_tot, hv}) {
      return false;
    }

    std::array<int32_t, 9> roff_arr{};
    std::array<int32_t, 8> proff_arr{};
    std::array<uint32_t, 8> pmask_arr{};
    std::array<uint32_t, 8> cin_idx_arr{};
    if (row_offsets[0] != 0 || row_offsets[num_lanes] != t_tot) {
      return false;
    }
    roff_arr[0] = 0;
    for (int l = 0; l < num_lanes; ++l) {
      if (row_offsets[l + 1] < row_offsets[l] || row_offsets[l + 1] > t_tot) {
        return false;
      }
      roff_arr[l + 1] = row_offsets[l + 1];
      if (conv_in_lane_idx[l] >= conv_in_lanes) {
        return false;
      }
      cin_idx_arr[l] = conv_in_lane_idx[l];
      pmask_arr[l] = prev_masks[l];
      if (prev_masks[l] != 0u) {
        const int hi_bit = 31 - __builtin_clz(prev_masks[l]);
        if (prev_row_offsets[l] < 0 || prev_row_offsets[l] + hi_bit >= p_tot) {
          return false;
        }
        proff_arr[l] = prev_row_offsets[l];
      }
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    uint32_t v_splits = 0u;
    if (const auto &full_e =
            get_cached_gdn_pipe(dev, GdnKernel::VerifyBatchDeferredLanes);
        full_e.pipe && full_e.simd_width == 32u &&
        choose_gdn_v_splits(full_e.max_tg_threads, true) == 1u) {
      v_splits = 1u;
    } else {
      const auto &split_e =
          get_cached_gdn_pipe(dev, GdnKernel::VerifyBatchDeferredLanesSplit);
      const auto &norm_e = get_cached_gdn_pipe(dev, GdnKernel::RmsGate);
      if (!split_e.pipe || split_e.simd_width != 32u || !norm_e.pipe ||
          norm_e.simd_width != 32u || norm_e.max_tg_threads < 32u) {
        return false;
      }
      v_splits = choose_gdn_v_splits(split_e.max_tg_threads, false);
      if (v_splits < 2u) {
        return false;
      }
    }

    qkv_a = ensure_gdn_2d_or_b1(std::move(qkv_a), t_tot, width);
    z_a = ensure_gdn_2d_or_b1(std::move(z_a), t_tot, v_width);
    a_a = ensure_gdn_2d_or_b1(
        a_a.dtype() == mlx::core::float32
            ? std::move(a_a)
            : mlx::core::astype(a_a, mlx::core::float32),
        t_tot, hv);
    b_a = ensure_gdn_2d_or_b1(
        b_a.dtype() == mlx::core::float32
            ? std::move(b_a)
            : mlx::core::astype(b_a, mlx::core::float32),
        t_tot, hv);
    conv_a = ensure_gdn_shape(std::move(conv_a), {width, kc});
    scale_a = ensure_gdn_shape(std::move(scale_a), {hv});
    dt_a = ensure_gdn_shape(std::move(dt_a), {hv});
    norm_a = ensure_gdn_shape(std::move(norm_a), {128});

    std::vector<array> inputs;
    inputs.reserve(14 + num_lanes);
    inputs.push_back(std::move(qkv_a));
    inputs.push_back(std::move(z_a));
    inputs.push_back(std::move(a_a));
    inputs.push_back(std::move(b_a));
    inputs.push_back(std::move(conv_a));
    inputs.push_back(std::move(scale_a));
    inputs.push_back(std::move(dt_a));
    inputs.push_back(std::move(norm_a));
    inputs.push_back(std::move(cin_a));
    inputs.push_back(std::move(pqkv_a));
    inputs.push_back(std::move(pk_a));
    inputs.push_back(std::move(pv_a));
    inputs.push_back(std::move(pg_a));
    inputs.push_back(std::move(pb_a));
    for (auto &st : states) {
      inputs.push_back(std::move(st));
    }

    std::vector<Shape> out_shapes{
        Shape{1, t_tot, v_width}, Shape{num_lanes, hist_len, width},
        Shape{t_tot, hk, 128},    Shape{t_tot, hv, 128},
        Shape{t_tot, hv},         Shape{t_tot, hv},
    };
    std::vector<mlx::core::Dtype> out_dtypes{
        mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::bfloat16,
        mlx::core::bfloat16, mlx::core::float32,  mlx::core::float32,
    };
    for (int l = 0; l < num_lanes; ++l) {
      out_shapes.push_back(Shape{1, hv, 128, 128});
      out_dtypes.push_back(mlx::core::float32);
    }

    auto prim = std::make_shared<Qwen4GdnVerifyBatchDeferredLanes>(
        stream, static_cast<float>(eps), tiled_heads, v_splits,
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv),
        static_cast<uint32_t>(num_lanes), verified_inplace_mask, roff_arr,
        proff_arr, pmask_arr, cin_idx_arr);
    auto res = array::make_arrays(std::move(out_shapes), std::move(out_dtypes),
                                  prim, std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(6 + num_lanes);
    for (auto &v : res) {
      owned.push_back(std::make_unique<array>(std::move(v)));
    }
    for (int i = 0; i < 6 + num_lanes; ++i) {
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN verify batch deferred lanes: " << e.what()
              << std::endl;
    return false;
  }
#else
  (void)qkv;
  (void)z;
  (void)a;
  (void)b;
  (void)conv_w;
  (void)scale;
  (void)dt;
  (void)norm_w;
  (void)state_ins;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)row_offsets;
  (void)prev_row_offsets;
  (void)prev_masks;
  (void)conv_in_lane_idx;
  (void)inplace_state_mask;
  (void)eps;
  (void)tiled_heads;
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_verify_tree_deferred(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    mlx_array *state_in, mlx_array *conv_in, mlx_array *prev_qkv,
    mlx_array *prev_k, mlx_array *prev_v, mlx_array *prev_g,
    mlx_array *prev_beta, mlx_array *prev_path_mask,
    mlx_array *tree_ancestors, mlx_array *conv_taps, double eps,
    bool tiled_heads, bool sigmoid_gate, bool inplace_state,
    mlx_array **outputs) {
  if (!outputs)
    return false;
  for (int i = 0; i < 7; ++i)
    outputs[i] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu) ||
        !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv || !z || !a || !b || !conv_w || !scale || !dt || !norm_w ||
        !state_in || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !prev_path_mask || !tree_ancestors || !conv_taps) {
      return false;
    }
    auto qkv_a = *reinterpret_cast<array *>(qkv);
    auto z_a = *reinterpret_cast<array *>(z);
    auto a_a = *reinterpret_cast<array *>(a);
    auto b_a = *reinterpret_cast<array *>(b);
    auto conv_a = *reinterpret_cast<array *>(conv_w);
    auto scale_a = *reinterpret_cast<array *>(scale);
    auto dt_a = *reinterpret_cast<array *>(dt);
    auto norm_a = *reinterpret_cast<array *>(norm_w);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);
    auto pmask_a = *reinterpret_cast<array *>(prev_path_mask);
    auto anc_a = *reinterpret_cast<array *>(tree_ancestors);
    auto taps_a = *reinterpret_cast<array *>(conv_taps);

    // Verify native MLX donatability by reference BEFORE copying `state_in`
    // into `state_a` or `array::make_arrays` (which bumps
    // `array_desc_.use_count()` across sibling outputs). Checking after the
    // other 17 inputs are copied also rejects aliasing with any sibling input.
    const auto &s_ref = *reinterpret_cast<const array *>(state_in);
    const bool verified_inplace =
        inplace_state && gdn_state_is_donatable_ref(s_ref);
    auto state_a = s_ref;

    if (qkv_a.dtype() != mlx::core::bfloat16 ||
        z_a.dtype() != mlx::core::bfloat16 ||
        (a_a.dtype() != mlx::core::float32 &&
         a_a.dtype() != mlx::core::bfloat16) ||
        (b_a.dtype() != mlx::core::float32 &&
         b_a.dtype() != mlx::core::bfloat16) ||
        conv_a.dtype() != mlx::core::float32 ||
        scale_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        norm_a.dtype() != mlx::core::float32 ||
        state_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32 ||
        pmask_a.dtype() != mlx::core::uint32 ||
        anc_a.dtype() != mlx::core::uint32 ||
        taps_a.dtype() != mlx::core::int32) {
      return false;
    }

    if (state_a.ndim() != 4 || state_a.shape(0) != 1 || state_a.shape(1) < 1 ||
        state_a.shape(2) != 128 || state_a.shape(3) != 128) {
      return false;
    }
    const int hv = state_a.shape(1);
    const int v_width = hv * 128;
    int hist_len = 0;
    int width = 0;
    if (cin_a.ndim() == 3 && cin_a.shape(0) == 1) {
      hist_len = cin_a.shape(1);
      width = cin_a.shape(2);
    } else if (cin_a.ndim() == 2) {
      hist_len = cin_a.shape(0);
      width = cin_a.shape(1);
      cin_a = mlx::core::reshape(cin_a, {1, hist_len, width});
    } else {
      return false;
    }
    if (hist_len < 1 || hist_len > 7 || width <= v_width ||
        ((width - v_width) % 256) != 0) {
      return false;
    }
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0) {
      return false;
    }

    int t_tot = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1 && qkv_a.shape(2) == width) {
      t_tot = qkv_a.shape(1);
    } else if (qkv_a.ndim() == 2 && qkv_a.shape(1) == width) {
      t_tot = qkv_a.shape(0);
    } else {
      return false;
    }
    if (t_tot < 1 || t_tot > 16 ||
        z_a.size() != size_t(t_tot) * size_t(v_width) ||
        a_a.size() != size_t(t_tot) * size_t(hv) ||
        b_a.size() != size_t(t_tot) * size_t(hv)) {
      return false;
    }
    const int kc = hist_len + 1;
    if (conv_a.size() != size_t(width) * size_t(kc) ||
        scale_a.size() != size_t(hv) || dt_a.size() != size_t(hv) ||
        norm_a.size() != 128) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != width) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, hk, 128} ||
        pv_a.shape() != Shape{p_tot, hv, 128} ||
        pg_a.shape() != Shape{p_tot, hv} ||
        pb_a.shape() != Shape{p_tot, hv} ||
        pmask_a.size() != 1u ||
        anc_a.shape() != Shape{t_tot} ||
        taps_a.size() != size_t(t_tot) * size_t(kc)) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    uint32_t v_splits = 0u;
    if (const auto &full_e =
            get_cached_gdn_pipe(dev, GdnKernel::VerifyTreeDeferred);
        full_e.pipe && full_e.simd_width == 32u &&
        choose_gdn_v_splits(full_e.max_tg_threads, true) == 1u) {
      v_splits = 1u;
    } else {
      const auto &split_e =
          get_cached_gdn_pipe(dev, GdnKernel::VerifyTreeDeferredSplit);
      const auto &norm_e = get_cached_gdn_pipe(dev, GdnKernel::RmsGate);
      if (!split_e.pipe || split_e.simd_width != 32u || !norm_e.pipe ||
          norm_e.simd_width != 32u || norm_e.max_tg_threads < 32u) {
        return false;
      }
      v_splits = choose_gdn_v_splits(split_e.max_tg_threads, false);
      if (v_splits < 2u) {
        return false;
      }
    }

    qkv_a = ensure_gdn_2d_or_b1(std::move(qkv_a), t_tot, width);
    z_a = ensure_gdn_2d_or_b1(std::move(z_a), t_tot, v_width);
    a_a = ensure_gdn_2d_or_b1(
        a_a.dtype() == mlx::core::float32
            ? std::move(a_a)
            : mlx::core::astype(a_a, mlx::core::float32),
        t_tot, hv);
    b_a = ensure_gdn_2d_or_b1(
        b_a.dtype() == mlx::core::float32
            ? std::move(b_a)
            : mlx::core::astype(b_a, mlx::core::float32),
        t_tot, hv);
    conv_a = ensure_gdn_shape(std::move(conv_a), {width, kc});
    scale_a = ensure_gdn_shape(std::move(scale_a), {hv});
    dt_a = ensure_gdn_shape(std::move(dt_a), {hv});
    norm_a = ensure_gdn_shape(std::move(norm_a), {128});
    pmask_a = ensure_gdn_shape(std::move(pmask_a), {1});
    taps_a = ensure_gdn_shape(std::move(taps_a), {t_tot, kc});

    std::vector<array> inputs{
        std::move(qkv_a),  std::move(z_a),    std::move(a_a),
        std::move(b_a),    std::move(conv_a), std::move(scale_a),
        std::move(dt_a),   std::move(norm_a), std::move(state_a),
        std::move(cin_a),  std::move(pqkv_a), std::move(pk_a),
        std::move(pv_a),   std::move(pg_a),   std::move(pb_a),
        std::move(pmask_a), std::move(anc_a), std::move(taps_a),
    };
    auto prim = std::make_shared<Qwen4GdnVerifyTreeDeferred>(
        stream, static_cast<float>(eps), tiled_heads, sigmoid_gate, v_splits,
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv), verified_inplace);
    auto res = array::make_arrays(
        {Shape{1, t_tot, v_width}, Shape{1, hv, 128, 128},
         Shape{1, hist_len, width}, Shape{t_tot, hk, 128},
         Shape{t_tot, hv, 128}, Shape{t_tot, hv}, Shape{t_tot, hv}},
        {mlx::core::bfloat16, mlx::core::float32, mlx::core::bfloat16,
         mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::float32,
         mlx::core::float32},
        prim, std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(7);
    for (auto &v : res) {
      owned.push_back(std::make_unique<array>(std::move(v)));
    }
    for (int i = 0; i < 7; ++i) {
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN verify tree deferred: " << e.what() << std::endl;
    return false;
  }
#else
  (void)qkv;
  (void)z;
  (void)a;
  (void)b;
  (void)conv_w;
  (void)scale;
  (void)dt;
  (void)norm_w;
  (void)state_in;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)prev_path_mask;
  (void)tree_ancestors;
  (void)conv_taps;
  (void)eps;
  (void)tiled_heads;
  (void)sigmoid_gate;
  (void)inplace_state;
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_verify_tree_deferred_lanes(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    const mlx_array *const *state_ins, int num_lanes, mlx_array *conv_in,
    mlx_array *prev_qkv, mlx_array *prev_k, mlx_array *prev_v,
    mlx_array *prev_g, mlx_array *prev_beta, const int32_t *row_offsets,
    const int32_t *prev_row_offsets, const uint32_t *prev_masks,
    const uint32_t *conv_in_lane_idx, const uint16_t *tree_ancestors,
    const int8_t *conv_taps, uint32_t inplace_state_mask, double eps,
    bool tiled_heads, bool sigmoid_gate, mlx_array **outputs) {
  if (!outputs || num_lanes < 1 || num_lanes > 8)
    return false;
  for (int i = 0; i < 6 + num_lanes; ++i)
    outputs[i] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu) ||
        !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv || !z || !a || !b || !conv_w || !scale || !dt || !norm_w ||
        !state_ins || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !row_offsets || !prev_row_offsets || !prev_masks ||
        !conv_in_lane_idx || !tree_ancestors || !conv_taps) {
      return false;
    }
    for (int l = 0; l < num_lanes; ++l) {
      if (!state_ins[l]) {
        return false;
      }
    }

    auto qkv_a = *reinterpret_cast<array *>(qkv);
    auto z_a = *reinterpret_cast<array *>(z);
    auto a_a = *reinterpret_cast<array *>(a);
    auto b_a = *reinterpret_cast<array *>(b);
    auto conv_a = *reinterpret_cast<array *>(conv_w);
    auto scale_a = *reinterpret_cast<array *>(scale);
    auto dt_a = *reinterpret_cast<array *>(dt);
    auto norm_a = *reinterpret_cast<array *>(norm_w);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);

    if (qkv_a.dtype() != mlx::core::bfloat16 ||
        z_a.dtype() != mlx::core::bfloat16 ||
        (a_a.dtype() != mlx::core::float32 &&
         a_a.dtype() != mlx::core::bfloat16) ||
        (b_a.dtype() != mlx::core::float32 &&
         b_a.dtype() != mlx::core::bfloat16) ||
        conv_a.dtype() != mlx::core::float32 ||
        scale_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        norm_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32) {
      return false;
    }

    // Verify native MLX donatability per lane BEFORE copying any state handle
    // into `states`, `inputs`, or `array::make_arrays`.
    uint32_t verified_inplace_mask = 0u;
    int hv = 0;
    for (int l = 0; l < num_lanes; ++l) {
      const auto &s_ref = *reinterpret_cast<const array *>(state_ins[l]);
      if (s_ref.dtype() != mlx::core::float32 || s_ref.ndim() != 4 ||
          s_ref.shape(0) != 1 || s_ref.shape(1) < 1 || s_ref.shape(2) != 128 ||
          s_ref.shape(3) != 128) {
        return false;
      }
      if (l == 0) {
        hv = s_ref.shape(1);
      } else if (s_ref.shape(1) != hv) {
        return false;
      }
      if (((inplace_state_mask & (1u << l)) != 0u) && prev_masks[l] != 0u) {
        bool dup_lane = false;
        for (int j = 0; j < num_lanes; ++j) {
          if (j != l &&
              (state_ins[j] == state_ins[l] ||
               (state_ins[j] != nullptr &&
                reinterpret_cast<const array *>(state_ins[j])->id() ==
                    s_ref.id()))) {
            dup_lane = true;
            break;
          }
        }
        if (!dup_lane && gdn_state_is_donatable_ref(s_ref)) {
          verified_inplace_mask |= (1u << l);
        }
      }
    }

    std::vector<array> states;
    states.reserve(num_lanes);
    for (int l = 0; l < num_lanes; ++l) {
      states.push_back(*reinterpret_cast<const array *>(state_ins[l]));
    }

    if (cin_a.ndim() != 3 || cin_a.shape(0) < 1 || cin_a.shape(1) < 1 ||
        cin_a.shape(1) > 7) {
      return false;
    }
    const uint32_t conv_in_lanes = static_cast<uint32_t>(cin_a.shape(0));
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    const int width = cin_a.shape(2);
    const int v_width = hv * 128;
    if (width <= v_width || ((width - v_width) % 256) != 0) {
      return false;
    }
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0) {
      return false;
    }

    int t_tot = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1 && qkv_a.shape(2) == width) {
      t_tot = qkv_a.shape(1);
    } else if (qkv_a.ndim() == 2 && qkv_a.shape(1) == width) {
      t_tot = qkv_a.shape(0);
    } else {
      return false;
    }
    if (t_tot < 1 || t_tot > 32 ||
        z_a.size() != size_t(t_tot) * size_t(v_width) ||
        a_a.size() != size_t(t_tot) * size_t(hv) ||
        b_a.size() != size_t(t_tot) * size_t(hv)) {
      return false;
    }
    if (conv_a.size() != size_t(width) * size_t(kc) ||
        scale_a.size() != size_t(hv) || dt_a.size() != size_t(hv) ||
        norm_a.size() != 128) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != width) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, hk, 128} ||
        pv_a.shape() != Shape{p_tot, hv, 128} ||
        pg_a.shape() != Shape{p_tot, hv} ||
        pb_a.shape() != Shape{p_tot, hv}) {
      return false;
    }

    std::array<int32_t, 9> roff_arr{};
    std::array<int32_t, 8> proff_arr{};
    std::array<uint32_t, 8> pmask_arr{};
    std::array<uint32_t, 8> cin_idx_arr{};
    std::array<uint16_t, 32> anc_arr{};
    std::array<int8_t, 32 * 8> taps_arr{};
    if (row_offsets[0] != 0 || row_offsets[num_lanes] != t_tot) {
      return false;
    }
    roff_arr[0] = 0;
    for (int l = 0; l < num_lanes; ++l) {
      const int row_start = row_offsets[l];
      const int row_end = row_offsets[l + 1];
      const int t_l = row_end - row_start;
      if (t_l < 1 || t_l > 16 || row_end > t_tot) {
        return false;
      }
      roff_arr[l + 1] = row_end;
      if (conv_in_lane_idx[l] >= conv_in_lanes) {
        return false;
      }
      cin_idx_arr[l] = conv_in_lane_idx[l];
      pmask_arr[l] = prev_masks[l];
      if (prev_masks[l] != 0u) {
        const int hi_bit = 31 - __builtin_clz(prev_masks[l]);
        if (prev_row_offsets[l] < 0 || prev_row_offsets[l] + hi_bit >= p_tot) {
          return false;
        }
        proff_arr[l] = prev_row_offsets[l];
      }
      for (int r = 0; r < t_l; ++r) {
        const int grow = row_start + r;
        const uint16_t anc = tree_ancestors[grow];
        if (((anc >> r) & 1u) == 0u ||
            (r + 1 < 16 && (anc >> (r + 1)) != 0u)) {
          return false;
        }
        anc_arr[grow] = anc;
        for (int j = 0; j < kc; ++j) {
          const int8_t tap = conv_taps[grow * kc + j];
          if (static_cast<int>(tap) >= t_l) {
            return false;
          }
          taps_arr[grow * kc + j] = tap;
        }
      }
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    uint32_t v_splits = 0u;
    if (const auto &full_e =
            get_cached_gdn_pipe(dev, GdnKernel::VerifyTreeDeferredLanes);
        full_e.pipe && full_e.simd_width == 32u &&
        choose_gdn_v_splits(full_e.max_tg_threads, true) == 1u) {
      v_splits = 1u;
    } else {
      const auto &split_e =
          get_cached_gdn_pipe(dev, GdnKernel::VerifyTreeDeferredLanesSplit);
      const auto &norm_e = get_cached_gdn_pipe(dev, GdnKernel::RmsGate);
      if (!split_e.pipe || split_e.simd_width != 32u || !norm_e.pipe ||
          norm_e.simd_width != 32u || norm_e.max_tg_threads < 32u) {
        return false;
      }
      v_splits = choose_gdn_v_splits(split_e.max_tg_threads, false);
      if (v_splits < 2u) {
        return false;
      }
    }

    qkv_a = ensure_gdn_2d_or_b1(std::move(qkv_a), t_tot, width);
    z_a = ensure_gdn_2d_or_b1(std::move(z_a), t_tot, v_width);
    a_a = ensure_gdn_2d_or_b1(
        a_a.dtype() == mlx::core::float32
            ? std::move(a_a)
            : mlx::core::astype(a_a, mlx::core::float32),
        t_tot, hv);
    b_a = ensure_gdn_2d_or_b1(
        b_a.dtype() == mlx::core::float32
            ? std::move(b_a)
            : mlx::core::astype(b_a, mlx::core::float32),
        t_tot, hv);
    conv_a = ensure_gdn_shape(std::move(conv_a), {width, kc});
    scale_a = ensure_gdn_shape(std::move(scale_a), {hv});
    dt_a = ensure_gdn_shape(std::move(dt_a), {hv});
    norm_a = ensure_gdn_shape(std::move(norm_a), {128});

    std::vector<array> inputs;
    inputs.reserve(14 + num_lanes);
    inputs.push_back(std::move(qkv_a));
    inputs.push_back(std::move(z_a));
    inputs.push_back(std::move(a_a));
    inputs.push_back(std::move(b_a));
    inputs.push_back(std::move(conv_a));
    inputs.push_back(std::move(scale_a));
    inputs.push_back(std::move(dt_a));
    inputs.push_back(std::move(norm_a));
    inputs.push_back(std::move(cin_a));
    inputs.push_back(std::move(pqkv_a));
    inputs.push_back(std::move(pk_a));
    inputs.push_back(std::move(pv_a));
    inputs.push_back(std::move(pg_a));
    inputs.push_back(std::move(pb_a));
    for (auto &st : states) {
      inputs.push_back(std::move(st));
    }

    std::vector<Shape> out_shapes{
        Shape{1, t_tot, v_width}, Shape{num_lanes, hist_len, width},
        Shape{t_tot, hk, 128},    Shape{t_tot, hv, 128},
        Shape{t_tot, hv},         Shape{t_tot, hv},
    };
    std::vector<mlx::core::Dtype> out_dtypes{
        mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::bfloat16,
        mlx::core::bfloat16, mlx::core::float32,  mlx::core::float32,
    };
    for (int l = 0; l < num_lanes; ++l) {
      out_shapes.push_back(Shape{1, hv, 128, 128});
      out_dtypes.push_back(mlx::core::float32);
    }

    auto prim = std::make_shared<Qwen4GdnVerifyTreeDeferredLanes>(
        stream, static_cast<float>(eps), tiled_heads, sigmoid_gate, v_splits,
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv),
        static_cast<uint32_t>(num_lanes), verified_inplace_mask, roff_arr,
        proff_arr, pmask_arr, cin_idx_arr, anc_arr, taps_arr);
    auto res = array::make_arrays(std::move(out_shapes), std::move(out_dtypes),
                                  prim, std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(6 + num_lanes);
    for (auto &v : res) {
      owned.push_back(std::make_unique<array>(std::move(v)));
    }
    for (int i = 0; i < 6 + num_lanes; ++i) {
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN verify tree deferred lanes: " << e.what()
              << std::endl;
    return false;
  }
#else
  (void)qkv;
  (void)z;
  (void)a;
  (void)b;
  (void)conv_w;
  (void)scale;
  (void)dt;
  (void)norm_w;
  (void)state_ins;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)row_offsets;
  (void)prev_row_offsets;
  (void)prev_masks;
  (void)conv_in_lane_idx;
  (void)tree_ancestors;
  (void)conv_taps;
  (void)inplace_state_mask;
  (void)eps;
  (void)tiled_heads;
  (void)sigmoid_gate;
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_replay_settle(
    mlx_array *state_in, mlx_array *conv_in, mlx_array *prev_qkv,
    mlx_array *prev_k, mlx_array *prev_v, mlx_array *prev_g,
    mlx_array *prev_beta, mlx_array *prev_row_offsets, mlx_array *prev_keep,
    bool tiled_heads, mlx_array **outputs) {
  if (!outputs)
    return false;
  outputs[0] = nullptr;
  outputs[1] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!state_in || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !prev_row_offsets || !prev_keep) {
      return false;
    }
    auto state_a = *reinterpret_cast<array *>(state_in);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);
    auto proff_a = *reinterpret_cast<array *>(prev_row_offsets);
    auto pkeep_a = *reinterpret_cast<array *>(prev_keep);

    const bool prev_is_mask = (pkeep_a.dtype() == mlx::core::uint32);
    if (state_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32 ||
        proff_a.dtype() != mlx::core::int32 ||
        (!prev_is_mask && pkeep_a.dtype() != mlx::core::int32)) {
      return false;
    }
    if (state_a.ndim() != 4 || state_a.shape(0) < 1 || state_a.shape(1) < 1 ||
        state_a.shape(2) != 128 || state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    const int hv = state_a.shape(1);
    const int v_width = hv * 128;
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7) {
      return false;
    }
    const int width = cin_a.shape(2);
    if (width <= v_width || ((width - v_width) % 256) != 0) {
      return false;
    }
    const int hk = (width - v_width) / 256;
    if (hk < 1 || (hv % hk) != 0) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != width) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, hk, 128} ||
        pv_a.shape() != Shape{p_tot, hv, 128} ||
        pg_a.shape() != Shape{p_tot, hv} ||
        pb_a.shape() != Shape{p_tot, hv} ||
        proff_a.shape() != Shape{num_lanes + 1} ||
        pkeep_a.shape() != Shape{num_lanes}) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    const auto &settle_e = get_cached_gdn_pipe(dev, GdnKernel::ReplaySettle);
    if (!settle_e.pipe || settle_e.simd_width != 32u) {
      return false;
    }
    const uint32_t v_splits = choose_gdn_v_splits(settle_e.max_tg_threads, true);
    if (v_splits == 0u) {
      return false;
    }

    const Shape state_shape = state_a.shape();
    const Shape conv_shape = cin_a.shape();
    std::vector<array> inputs{
        std::move(state_a), std::move(cin_a),  std::move(pqkv_a),
        std::move(pk_a),    std::move(pv_a),   std::move(pg_a),
        std::move(pb_a),    std::move(proff_a), std::move(pkeep_a),
    };
    auto prim = std::make_shared<Qwen4GdnReplaySettle>(
        stream, tiled_heads, v_splits, prev_is_mask,
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv));
    auto res = array::make_arrays(
        {state_shape, conv_shape},
        {mlx::core::float32, mlx::core::bfloat16}, prim, std::move(inputs));
    auto s_out = std::make_unique<array>(std::move(res[0]));
    auto c_out = std::make_unique<array>(std::move(res[1]));
    outputs[0] = reinterpret_cast<mlx_array *>(s_out.release());
    outputs[1] = reinterpret_cast<mlx_array *>(c_out.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN replay settle: " << e.what() << std::endl;
    return false;
  }
#else
  (void)state_in;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)prev_row_offsets;
  (void)prev_keep;
  (void)tiled_heads;
  return false;
#endif
}
