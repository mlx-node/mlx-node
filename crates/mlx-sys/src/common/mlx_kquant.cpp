#include "mlx_kquant.h"

// The grid formats' decode, shared with the Metal kernels (kquant_grid.h
// compiles as C++ too); kquant_mode.h carries the KQ_* kind values it keys on.
#include "metal/kquant/kquant_mode.h"
#include "metal/kquant/kquant_grid.h"

#include "mlx/allocator.h"
#include "mlx/backend/common/quantized.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/cpu/copy.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/transforms_impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>
#include <typeinfo>

namespace mlx::core::kquant {

std::optional<Mode> parse_mode(std::string_view mode) {
  if (mode == "q6k")
    return Mode::Q6K;
  if (mode == "q4k")
    return Mode::Q4K;
  if (mode == "q5k")
    return Mode::Q5K;
  if (mode == "q3k")
    return Mode::Q3K;
  if (mode == "iq4nl")
    return Mode::IQ4NL;
  if (mode == "iq4xs")
    return Mode::IQ4XS;
  if (mode == "iq3s")
    return Mode::IQ3S;
  if (mode == "q2k")
    return Mode::Q2K;
  if (mode == "iq2xxs")
    return Mode::IQ2XXS;
  if (mode == "iq2xs")
    return Mode::IQ2XS;
  if (mode == "iq2s")
    return Mode::IQ2S;
  if (mode == "iq3xxs")
    return Mode::IQ3XXS;
  if (mode == "iq1s")
    return Mode::IQ1S;
  if (mode == "iq1m")
    return Mode::IQ1M;
  if (mode == "iq3s8")
    return Mode::IQ3S8;
  if (mode == "a4g64")
    return Mode::A4G64;
  if (mode == "a8g64")
    return Mode::A8G64;
  return std::nullopt;
}

std::optional<ModeLayout> parse_mode_layout(std::string_view mode) {
  Layout layout = Layout::RowMajor;
  if (mode.size() > kTiledSuffix.size() &&
      mode.substr(mode.size() - kTiledSuffix.size()) == kTiledSuffix) {
    layout = Layout::Tiled64;
    mode.remove_suffix(kTiledSuffix.size());
  }
  auto parsed = parse_mode(mode);
  if (!parsed) {
    return std::nullopt;
  }
  return ModeLayout{*parsed, layout};
}

const char *layout_suffix(Layout layout) {
  return layout == Layout::Tiled64 ? "@t64" : "";
}

const char *mode_name(Mode mode) {
  switch (mode) {
  case Mode::Q6K:
    return "q6k";
  case Mode::Q4K:
    return "q4k";
  case Mode::Q5K:
    return "q5k";
  case Mode::Q3K:
    return "q3k";
  case Mode::IQ4NL:
    return "iq4nl";
  case Mode::IQ4XS:
    return "iq4xs";
  case Mode::IQ3S:
    return "iq3s";
  case Mode::Q2K:
    return "q2k";
  case Mode::IQ2XXS:
    return "iq2xxs";
  case Mode::IQ2XS:
    return "iq2xs";
  case Mode::IQ2S:
    return "iq2s";
  case Mode::IQ3XXS:
    return "iq3xxs";
  case Mode::IQ1S:
    return "iq1s";
  case Mode::IQ1M:
    return "iq1m";
  case Mode::IQ3S8:
    return "iq3s8";
  case Mode::A4G64:
    return "a4g64";
  case Mode::A8G64:
    return "a8g64";
  }
  throw std::invalid_argument("[kquant] Unknown quantization mode.");
}

namespace {

// Q6_K and the IQ4 / iq3s8 modes carry signed sub-block scales; q2k/q4k/q5k
// unsigned (sc, m) and the grid formats unsigned companion bytes.
void validate_mode_with_type(std::string_view tag, Mode mode,
                             const array &scales,
                             const std::optional<array> &biases,
                             std::optional<Dtype> out_type) {
  if (out_type.has_value() && !issubdtype(*out_type, floating)) {
    std::ostringstream msg;
    msg << "[" << tag << "] Only real floating types are supported but "
        << "output dtype == " << *out_type << ".";
    throw std::invalid_argument(msg.str());
  }
  auto scales_type = scales_dtype(mode);
  if (scales.dtype() != scales_type) {
    std::ostringstream msg;
    msg << "[" << tag << "] Scale type must be " << scales_type
        << " for quantization mode '" << mode_name(mode)
        << "' but received type " << scales.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (!biases) {
    std::ostringstream msg;
    msg << "[" << tag << "] Biases must be provided for quantization mode '"
        << mode_name(mode) << "'.";
    throw std::invalid_argument(msg.str());
  }
  auto biases_type = biases_dtype(mode);
  if (biases->dtype() != biases_type) {
    std::ostringstream msg;
    msg << "[" << tag << "] Bias type must be " << biases_type
        << " for quantization mode '" << mode_name(mode)
        << "' but received type " << biases->dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
}

std::pair<int, int> params_from_mode(std::string_view tag, Mode mode,
                                     std::optional<int> group_size_,
                                     std::optional<int> bits_) {
  int default_gs = default_group_size(mode);
  int default_b = default_bits(mode);
  int group_size = group_size_.value_or(default_gs);
  int bits = bits_.value_or(default_b);
  if (bits <= 0) {
    std::ostringstream msg;
    msg << "[" << tag << "] Invalid value for bits: " << bits;
    throw std::invalid_argument(msg.str());
  }
  if (group_size <= 0) {
    std::ostringstream msg;
    msg << "[" << tag << "] Invalid value for group_size: " << group_size;
    throw std::invalid_argument(msg.str());
  }
  if (group_size != default_gs || bits != default_b) {
    std::ostringstream msg;
    msg << "[" << tag << "] " << mode_name(mode)
        << " quantization requires group size " << default_gs << " and "
        << default_b << " bits but got group size " << group_size << " and "
        << bits << " bits.";
    throw std::invalid_argument(msg.str());
  }
  return {group_size, bits};
}

void validate_quantized_input(std::string_view tag, const array &w,
                              const array &scales, const array &biases,
                              int group_size, int bits, Mode mode) {
  if (w.dtype() != uint32) {
    std::ostringstream msg;
    msg << "[" << tag << "] The weight matrix should be uint32 "
        << "but received " << w.dtype();
    throw std::invalid_argument(msg.str());
  }
  int ratio = super_ratio(mode);
  int per_group = scale_bytes_per_group(mode);
  int per_super = bias_entries_per_super_block(mode);

  auto check_batch_shape = [&](const array &a, const char *name) {
    if (a.ndim() != w.ndim() ||
        !std::equal(w.shape().begin(), w.shape().end() - 2,
                    a.shape().begin())) {
      std::ostringstream msg;
      msg << "[" << tag << "] Weight and " << name
          << " should have the same batch shape. "
          << "Received weight with shape " << w.shape() << ", " << name
          << " with " << a.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
  };
  check_batch_shape(scales, "scales");

  int el_per_row = w.shape(-1) * 32 / bits;
  // `per_group` counts bytes; the affine modes' `.scales` are bfloat16.
  if (el_per_row * per_group !=
      scales.shape(-1) * group_size * int(scales.itemsize())) {
    std::ostringstream msg;
    msg << "[" << tag << "] The shapes of the weight and scales are "
        << "incompatible based on bits and group_size. w.shape() == "
        << w.shape() << " and scales.shape() == " << scales.shape()
        << " with group_size=" << group_size << " and bits=" << bits;
    throw std::invalid_argument(msg.str());
  }

  int super_size = group_size * ratio;
  if (el_per_row % super_size != 0) {
    std::ostringstream msg;
    msg << "[" << tag << "] " << mode_name(mode)
        << " quantization needs the last dimension to be divisible by the "
        << "super-block size " << super_size
        << " but w.shape() == " << w.shape() << " expands to " << el_per_row
        << " elements per row.";
    throw std::invalid_argument(msg.str());
  }
  check_batch_shape(biases, "biases");
  // The kernels index both companions with one flat group counter that runs
  // across rows, so a companion with fewer rows than the weight is read past
  // its end. check_batch_shape never compares the row axis.
  if (w.ndim() >= 2 &&
      (scales.shape(-2) != w.shape(-2) || biases.shape(-2) != w.shape(-2))) {
    std::ostringstream msg;
    msg << "[" << tag << "] " << mode_name(mode)
        << " quantization needs the weight, scales and biases to hold the "
        << "same number of rows. w.shape() == " << w.shape()
        << ", scales.shape() == " << scales.shape()
        << " and biases.shape() == " << biases.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (el_per_row * per_super != biases.shape(-1) * super_size) {
    std::ostringstream msg;
    msg << "[" << tag << "] The shapes of the weight and biases are "
        << "incompatible based on the " << super_size
        << " element super-block. w.shape() == " << w.shape()
        << " and biases.shape() == " << biases.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
}

std::pair<int, int> extract_matmul_dims(std::string_view tag, const array &x,
                                        const array &w, const array &scales,
                                        const array &biases, bool transpose,
                                        int group_size, int bits, Mode mode) {
  validate_quantized_input(tag, w, scales, biases, group_size, bits, mode);
  int x_inner_dims = x.shape(-1);
  int w_inner_dims = transpose ? w.shape(-1) * 32 / bits : w.shape(-2);
  int w_outer_dims = transpose ? w.shape(-2) : w.shape(-1) * 32 / bits;
  if (w_inner_dims != x_inner_dims) {
    std::ostringstream msg;
    msg << "[" << tag << "] Last dimension of first input with "
        << "shape (..., " << x_inner_dims << ") does not match "
        << "the expanded quantized matrix (" << w_inner_dims << ", "
        << w_outer_dims << ") computed from shape " << w.shape()
        << " with group_size=" << group_size << ", bits=" << bits
        << " and transpose=" << std::boolalpha << transpose;
    throw std::invalid_argument(msg.str());
  }
  return {w_inner_dims, w_outer_dims};
}

// MLX's broadcast_arrays(inputs, {-2, -1}, s), which ops.h does not export.
// Under dynamic tracing it must emit BroadcastAxes nodes even for inputs whose
// trace-time batch already matches, so a shapeless replay re-derives the batch
// shape instead of keeping the traced one.
std::vector<array> broadcast_batch(const std::vector<array> &inputs,
                                   StreamOrDevice s) {
  const std::vector<int> ignore_axes = {-2, -1};
  auto shape = BroadcastAxes::output_shape(inputs, ignore_axes);
  auto out_shape_of = [&shape](const array &in) {
    auto out_shape = shape;
    out_shape[out_shape.size() - 2] = in.shape(-2);
    out_shape[out_shape.size() - 1] = in.shape(-1);
    return out_shape;
  };
  std::vector<array> outputs;
  if (!detail::in_dynamic_tracing()) {
    for (auto &in : inputs) {
      auto out_shape = out_shape_of(in);
      if (in.shape() == out_shape) {
        outputs.push_back(in);
      } else {
        outputs.push_back(
            array(out_shape, in.dtype(),
                  std::make_shared<Broadcast>(to_stream(s), out_shape), {in}));
      }
    }
    return outputs;
  }
  std::vector<array> stop_grad_inputs;
  for (auto &in : inputs) {
    stop_grad_inputs.push_back(stop_gradient(in, s));
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::vector<array> p_inputs = {inputs[i]};
    for (size_t j = 0; j < inputs.size(); ++j) {
      if (j != i) {
        p_inputs.push_back(stop_grad_inputs[j]);
      }
    }
    outputs.push_back(
        array(out_shape_of(inputs[i]), inputs[i].dtype(),
              std::make_shared<BroadcastAxes>(to_stream(s), ignore_axes),
              std::move(p_inputs)));
  }
  return outputs;
}

array indices_or_default(std::optional<array> indices, const array &x,
                         StreamOrDevice s) {
  if (indices.has_value()) {
    return indices.value();
  }
  Shape shape(x.shape().begin(), x.shape().end() - 2);
  int64_t total = std::reduce(shape.begin(), shape.end(), int64_t{1},
                              std::multiplies<int64_t>{});
  if (total > std::numeric_limits<int32_t>::max()) {
    throw std::invalid_argument("[gather_qmm] Too many batch entries.");
  }
  return reshape(arange(static_cast<int>(total), uint32, s), std::move(shape),
                 s);
}

// The Tiled64 layout is a permutation of whole 64-row x 32-code units, so it
// exists only for a 2-D weight with whole tiles and whole super-blocks, read
// as x @ w.T.
void validate_tiled_layout(std::string_view tag, const array &w, int bits,
                           bool transpose) {
  if (w.ndim() != 2) {
    std::ostringstream msg;
    msg << "[" << tag << "] The " << kTiledSuffix
        << " layout needs a 2-D weight but w.shape() == " << w.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (!transpose) {
    std::ostringstream msg;
    msg << "[" << tag << "] The " << kTiledSuffix
        << " layout is read as x @ w.T only (transpose=false given).";
    throw std::invalid_argument(msg.str());
  }
  int N = w.shape(0);
  int K = w.shape(1) * 32 / bits;
  if (N <= 0 || K <= 0 || N % kTileRows != 0 || K % 256 != 0) {
    std::ostringstream msg;
    msg << "[" << tag << "] The " << kTiledSuffix
        << " layout needs N > 0, K > 0, N % " << kTileRows
        << " == 0 and K % 256 == 0 but w.shape() == " << w.shape()
        << " expands to N=" << N << ", K=" << K << ".";
    throw std::invalid_argument(msg.str());
  }
}

} // namespace

array quantized_matmul(const array &x, const array &w, const array &scales,
                       const std::optional<array> &biases, bool transpose,
                       std::optional<int> group_size_, std::optional<int> bits_,
                       Mode mode_, StreamOrDevice s, Layout layout,
                       bool lane_tiers) {
  const Mode mode = resolve_mode(mode_, bits_);
  const bool q4k_u =
      biases.has_value() && is_q4k_uniform(mode, layout, *biases);
  auto [group_size, bits] =
      params_from_mode("quantized_matmul", mode, group_size_, bits_);
  int w_outer = 0;
  if (q4k_u) {
    if (w.dtype() != uint32 || w.ndim() != 2 || !transpose) {
      throw std::invalid_argument(
          "[quantized_matmul] Uniform q4k@t64 requires a 2-D uint32 weight "
          "with transpose=true.");
    }
    validate_tiled_layout("quantized_matmul", w, bits, transpose);
    const int N = w.shape(0);
    const int K = w.shape(1) * 32 / bits;
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == N &&
           scales.shape(1) == K / 16))) {
      throw std::invalid_argument(
          "[quantized_matmul] Uniform q4k@t64 requires uint8 sentinel [1] or "
          "[N, K/16] scales.");
    }
    if (biases->ndim() != 2 || biases->shape(0) != N ||
        biases->shape(1) != K / 128) {
      throw std::invalid_argument(
          "[quantized_matmul] Uniform q4k@t64 requires float32 [N, K/128] "
          "biases.");
    }
    if (x.ndim() < 1 || x.shape(-1) != K) {
      std::ostringstream msg;
      msg << "[quantized_matmul] Last dimension of first input with shape "
          << x.shape() << " does not match uniform q4k@t64 K=" << K << ".";
      throw std::invalid_argument(msg.str());
    }
    w_outer = N;
  } else {
    validate_mode_with_type("quantized_matmul", mode, scales, biases,
                            std::nullopt);
    auto dims = extract_matmul_dims("quantized_matmul", x, w, scales, *biases,
                                    transpose, group_size, bits, mode);
    w_outer = dims.second;
    if (layout == Layout::Tiled64) {
      validate_tiled_layout("quantized_matmul", w, bits, transpose);
    }
  }
  auto dtype = x.dtype();
  if (!issubdtype(dtype, floating)) {
    std::ostringstream msg;
    msg << "[quantized_matmul] Only real floating types are supported but "
        << "x.dtype() == " << x.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
  std::vector<array> inputs = {x, w, scales, *biases};
  if (x.ndim() > 2 && w.ndim() > 2) {
    inputs = broadcast_batch(inputs, s);
  }
  auto out_shape = inputs[0].shape();
  out_shape.back() = w_outer;
  return array(std::move(out_shape), dtype,
               std::make_shared<KQuantMatmul>(to_stream(s), group_size, bits,
                                              mode, transpose, layout,
                                              lane_tiers),
               std::move(inputs));
}

namespace {
array gather_qmm_impl(const array &x, const array &w, const array &scales,
                      const std::optional<array> &biases,
                      std::optional<array> lhs_indices_,
                      std::optional<array> rhs_indices_, bool transpose,
                      std::optional<int> group_size_, std::optional<int> bits_,
                      Mode mode_, bool sorted_indices, bool rhs_any_rows,
                      bool allow_tf32, StreamOrDevice s, int max_y_tiles = 0,
                      int max_group = 0) {
  const Mode mode = resolve_mode(mode_, bits_);
  if (!lhs_indices_ && !rhs_indices_) {
    return quantized_matmul(x, w, scales, biases, transpose, group_size_, bits_,
                            mode, s);
  }
  validate_mode_with_type("gather_qmm", mode, scales, biases, std::nullopt);
  auto [group_size, bits] =
      params_from_mode("gather_qmm", mode, group_size_, bits_);
  auto [w_inner, w_outer] = extract_matmul_dims(
      "gather_qmm", x, w, scales, *biases, transpose, group_size, bits, mode);
  (void)w_inner;
  auto out_type = x.dtype();
  if (!issubdtype(out_type, floating)) {
    std::ostringstream msg;
    msg << "[gather_qmm] Only real floating types are supported but "
        << "x.dtype() == " << x.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }

  array lhs_indices = indices_or_default(lhs_indices_, x, s);
  array rhs_indices = indices_or_default(rhs_indices_, w, s);
  auto broadcast_indices = broadcast_arrays({lhs_indices, rhs_indices}, s);
  lhs_indices = broadcast_indices[0];
  rhs_indices = broadcast_indices[1];
  if (!issubdtype(lhs_indices.dtype(), integer)) {
    throw std::invalid_argument("[gather_qmm] Got lhs_indices with invalid "
                                "dtype. Indices must be integral.");
  }
  if (!issubdtype(rhs_indices.dtype(), integer)) {
    throw std::invalid_argument("[gather_qmm] Got rhs_indices with invalid "
                                "dtype. Indices must be integral.");
  }
  if (x.ndim() < 2) {
    std::ostringstream msg;
    msg << "[gather_qmm] Non-quantized input must have at least two"
        << " dimensions but got input with shape " << x.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  lhs_indices = astype(lhs_indices, uint32, s);
  rhs_indices = astype(rhs_indices, uint32, s);

  auto out_shape = lhs_indices.shape();
  out_shape.push_back(x.shape(-2));
  out_shape.push_back(w_outer);
  return array(std::move(out_shape), out_type,
               std::make_shared<KQuantGatherQMM>(
                   to_stream(s), group_size, bits, mode, transpose,
                   sorted_indices && !rhs_indices_,
                   sorted_indices && !lhs_indices_, rhs_any_rows, allow_tf32,
                   max_y_tiles, max_group),
               {astype(x, out_type, s), w, scales, *biases,
                std::move(lhs_indices), std::move(rhs_indices)});
}
} // namespace

array gather_qmm(const array &x, const array &w, const array &scales,
                 const std::optional<array> &biases,
                 std::optional<array> lhs_indices_,
                 std::optional<array> rhs_indices_, bool transpose,
                 std::optional<int> group_size_, std::optional<int> bits_,
                 Mode mode_, bool sorted_indices, StreamOrDevice s) {
  return gather_qmm_impl(x, w, scales, biases, std::move(lhs_indices_),
                         std::move(rhs_indices_), transpose, group_size_,
                         bits_, mode_, sorted_indices, false, false, s);
}

array gather_qmm_sorted_rhs(const array &x, const array &w,
                            const array &scales,
                            const std::optional<array> &biases,
                            const array &rhs_indices,
                            std::optional<int> group_size,
                            std::optional<int> bits, Mode mode,
                            StreamOrDevice s, bool allow_tf32,
                            int max_y_tiles, int max_group) {
  if (x.ndim() != rhs_indices.ndim() + 2 || x.shape(-2) != 1) {
    throw std::invalid_argument(
        "[gather_qmm_sorted_rhs] x must be rhs_indices' shape + [1, K].");
  }
  return gather_qmm_impl(x, w, scales, biases, std::nullopt, rhs_indices,
                         true, group_size, bits, mode, true, true, allow_tf32,
                         s, max_y_tiles, max_group);
}

array dequantize(const array &w, const array &scales,
                 const std::optional<array> &biases,
                 std::optional<int> group_size_, std::optional<int> bits_,
                 Mode mode_, std::optional<Dtype> dtype, StreamOrDevice s) {
  const Mode mode = resolve_mode(mode_, bits_);
  validate_mode_with_type("dequantize", mode, scales, biases, dtype);
  auto out_type = dtype.value_or(bfloat16);
  auto [group_size, bits] =
      params_from_mode("dequantize", mode, group_size_, bits_);
  if (w.dtype() != uint32) {
    throw std::invalid_argument(
        "[dequantize] The matrix should be given as a uint32");
  }
  if (w.ndim() < 2) {
    std::ostringstream msg;
    msg << "[dequantize] The matrix to be dequantized must have at least 2 "
           "dimension but it has only "
        << w.ndim() << ".";
    throw std::invalid_argument(msg.str());
  }
  validate_quantized_input("dequantize", w, scales, *biases, group_size, bits,
                           mode);
  auto out_shape = w.shape();
  out_shape.back() = w.shape(-1) * 32 / bits;
  return array(
      std::move(out_shape), out_type,
      std::make_shared<KQuantDequantize>(to_stream(s), group_size, bits, mode),
      {w, scales, *biases});
}

bool KQuantMatmul::is_equivalent(const Primitive &other) const {
  const auto &o = static_cast<const KQuantMatmul &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_ &&
         transpose_ == o.transpose_ && layout_ == o.layout_ &&
         lane_tiers_ == o.lane_tiers_;
}

std::vector<Shape>
KQuantMatmul::output_shapes(const std::vector<array> &inputs) {
  auto &w = inputs[1];
  auto out_shape = inputs[0].shape();
  out_shape.back() = transpose_ ? w.shape(-2) : w.shape(-1) * 32 / bits_;
  return {std::move(out_shape)};
}

bool KQuantMatmulEpilogue::is_equivalent(const Primitive &other) const {
  const auto &o = static_cast<const KQuantMatmulEpilogue &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_ &&
         epilogue_ == o.epilogue_;
}

std::vector<Shape>
KQuantMatmulEpilogue::output_shapes(const std::vector<array> &inputs) {
  if (epilogue_ == StoreEpilogue::Bias ||
      epilogue_ == StoreEpilogue::BiasGeluApprox) {
    auto out_shape = inputs[0].shape();
    out_shape.back() = inputs[1].shape(-2);
    return {std::move(out_shape)};
  }
  return {inputs[4].shape()};
}

bool KQuantMatmulLoraEpilogue::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantMatmulLoraEpilogue &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_ &&
         has_bias_ == o.has_bias_ && apply_gelu_ == o.apply_gelu_;
}

std::vector<Shape>
KQuantMatmulLoraEpilogue::output_shapes(const std::vector<array> &inputs) {
  auto out_shape = inputs[0].shape();
  out_shape.back() = inputs[1].shape(0);
  return {std::move(out_shape)};
}

bool KQuantMatmulGeluI8Out::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantMatmulGeluI8Out &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_ &&
         has_bias_ == o.has_bias_ && has_lora_ == o.has_lora_ &&
         emit_bf16_ == o.emit_bf16_;
}

std::vector<Shape>
KQuantMatmulGeluI8Out::output_shapes(const std::vector<array> &inputs) {
  const auto &x = inputs[0];
  const auto &w = inputs[1];
  const int K = x.shape(-1);
  const int N = w.shape(0);
  const int M = static_cast<int>(x.size() / K);
  const int M_pad = ((M + 31) / 32) * 32;
  if (emit_bf16_) {
    auto y_shape = x.shape();
    y_shape.back() = N;
    return {std::move(y_shape), Shape{M_pad, N}, Shape{N / 64, M_pad}};
  }
  return {Shape{M_pad, N}, Shape{N / 64, M_pad}};
}

bool KQuantQuantizePrefillInt8::is_equivalent(const Primitive &) const {
  return true;
}

std::vector<Shape>
KQuantQuantizePrefillInt8::output_shapes(const std::vector<array> &inputs) {
  const auto &x = inputs[0];
  const int K = x.shape(-1);
  const int M = static_cast<int>(x.size() / K);
  const int M_pad = ((M + 31) / 32) * 32;
  const int U_pad = (((K / 32) + 15) / 16) * 16;
  return {Shape{M_pad, K}, Shape{K / 64, M_pad}, Shape{M_pad, U_pad}};
}

bool KQuantMatmulInt8::is_equivalent(const Primitive &other) const {
  const auto &o = static_cast<const KQuantMatmulInt8 &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_ &&
         epilogue_ == o.epilogue_ && out_shape_ == o.out_shape_;
}

std::vector<Shape>
KQuantMatmulInt8::output_shapes(const std::vector<array> &) {
  return {out_shape_};
}

bool KQuantMatmulSwigluStacked::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantMatmulSwigluStacked &>(other);
  return mode_ == o.mode_ && lane_tiers_ == o.lane_tiers_;
}

std::vector<Shape>
KQuantMatmulSwigluStacked::output_shapes(const std::vector<array> &inputs) {
  if (inputs.size() != 4 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
    throw std::invalid_argument(
        "[kquant_matmul_swiglu_stacked] Invalid operand count or ranks.");
  }
  const int64_t K = inputs[0].shape(-1);
  const int64_t N_full = inputs[1].shape(0);
  if (K <= 0 || K % 256 != 0 || N_full <= 0 ||
      N_full % (2 * kTileRows) != 0 ||
      inputs[0].size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[kquant_matmul_swiglu_stacked] Invalid operand dimensions.");
  }
  auto out_shape = inputs[0].shape();
  out_shape.back() = static_cast<ShapeElem>(N_full / 2);
  return {std::move(out_shape)};
}

bool KQuantDualMatmulMatrix::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantDualMatmulMatrix &>(other);
  return mode_a_ == o.mode_a_ && mode_b_ == o.mode_b_;
}

std::vector<Shape>
KQuantDualMatmulMatrix::output_shapes(const std::vector<array> &inputs) {
  if (inputs.size() != 7 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2 ||
      inputs[4].ndim() != 2) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Invalid operand count or ranks.");
  }
  const int64_t K = inputs[0].shape(-1);
  const int64_t Na = inputs[1].shape(0);
  const int64_t Nb = inputs[4].shape(0);
  if (K <= 0 || K % 256 != 0 || Na <= 0 || Na % kTileRows != 0 || Nb <= 0 ||
      Nb % kTileRows != 0 ||
      Na > std::numeric_limits<int>::max() - Nb ||
      inputs[0].size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Invalid operand dimensions.");
  }
  const int64_t M =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
  if (M < 1 || M > 32) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Row count out of supported range [1, 32].");
  }
  auto out_shape = inputs[0].shape();
  out_shape.back() = static_cast<ShapeElem>(Na + Nb);
  return {std::move(out_shape)};
}

bool KQuantMatmulQ4KF32::is_equivalent(const Primitive &other) const {
  return typeid(*this) == typeid(other);
}

std::vector<Shape>
KQuantMatmulQ4KF32::output_shapes(const std::vector<array> &inputs) {
  if (inputs.size() < 2 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Invalid operand ranks.");
  }
  const int64_t K = inputs[0].shape(-1);
  const int64_t N = inputs[1].shape(0);
  const int64_t w_cols = inputs[1].shape(1);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 || w_cols <= 0 ||
      K != w_cols * 8 || inputs[0].size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Invalid operand dimensions.");
  }
  const int64_t M =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
  if (M < 1 || M > 32) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Row count out of supported range [1, 32].");
  }
  auto out_shape = inputs[0].shape();
  out_shape.back() = static_cast<ShapeElem>(N);
  return {std::move(out_shape)};
}

bool KQuantMatmulQ4KArgmax::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantMatmulQ4KArgmax &>(other);
  uint32_t lhs_bits = 0;
  uint32_t rhs_bits = 0;
  std::memcpy(&lhs_bits, &softcap_, sizeof(lhs_bits));
  std::memcpy(&rhs_bits, &o.softcap_, sizeof(rhs_bits));
  return lhs_bits == rhs_bits;
}

std::vector<Shape>
KQuantMatmulQ4KArgmax::output_shapes(const std::vector<array> &inputs) {
  if (inputs.size() < 2) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Expected at least 2 inputs.");
  }
  const auto &x = inputs[0];
  const auto &w = inputs[1];
  if (x.ndim() < 1 || w.ndim() != 2) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Requires x.ndim() >= 1 and 2-D weight.");
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 ||
      static_cast<int64_t>(K) != static_cast<int64_t>(w.shape(1)) * 8 ||
      x.size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Invalid input dimensions for Q4_K argmax.");
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > 32) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Q4_K argmax requires 1 <= M <= 32.");
  }
  return {Shape{static_cast<int>(M64)}};
}

bool KQuantMatmulQ4KTopK64::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantMatmulQ4KTopK64 &>(other);
  uint32_t lhs_bits = 0;
  uint32_t rhs_bits = 0;
  std::memcpy(&lhs_bits, &softcap_, sizeof(lhs_bits));
  std::memcpy(&rhs_bits, &o.softcap_, sizeof(rhs_bits));
  return valid_vocab_ == o.valid_vocab_ && top_k_ == o.top_k_ &&
         lhs_bits == rhs_bits && suppressed_token_ == o.suppressed_token_ &&
         flags_ == o.flags_;
}

std::vector<Shape>
KQuantMatmulQ4KTopK64::output_shapes(const std::vector<array> &inputs) {
  if (inputs.size() < 2) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Expected at least 2 inputs.");
  }
  const auto &x = inputs[0];
  const auto &w = inputs[1];
  if (x.ndim() < 1 || w.ndim() != 2) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Requires x.ndim() >= 1 and 2-D weight.");
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 ||
      static_cast<int64_t>(K) != static_cast<int64_t>(w.shape(1)) * 8 ||
      x.size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Invalid input dimensions for Q4_K topk64.");
  }
  const int eff_vocab = (valid_vocab_ > 0) ? valid_vocab_ : N;
  if (eff_vocab < 1 || eff_vocab > N || top_k_ < 1 || top_k_ > 64) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Invalid valid_vocab or top_k for Q4_K topk64.");
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Q4_K topk64 requires M >= 1.");
  }
  const int M = static_cast<int>(M64);
  return {Shape{M, top_k_}, Shape{M, top_k_}, Shape{M, 3}};
}

bool KQuantMatmulInt8SwigluI8Out::is_equivalent(const Primitive &other) const {
  if (typeid(*this) != typeid(other)) {
    return false;
  }
  const auto &o = static_cast<const KQuantMatmulInt8SwigluI8Out &>(other);
  return mode_ == o.mode_ && M_ == o.M_ && N_ == o.N_;
}

std::vector<Shape>
KQuantMatmulInt8SwigluI8Out::output_shapes(const std::vector<array> &) {
  const int M_pad = ((M_ + 31) / 32) * 32;
  const int U_pad = (((N_ / 32) + 15) / 16) * 16;
  return {Shape{M_pad, N_}, Shape{N_ / 64, M_pad}, Shape{M_pad, U_pad}};
}

bool KQuantGatherQMM::is_equivalent(const Primitive &other) const {
  const auto &o = static_cast<const KQuantGatherQMM &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_ &&
         transpose_ == o.transpose_ && left_sorted_ == o.left_sorted_ &&
         right_sorted_ == o.right_sorted_ && rhs_any_rows_ == o.rhs_any_rows_ &&
         allow_tf32_ == o.allow_tf32_ && max_y_tiles_ == o.max_y_tiles_ &&
         max_group_ == o.max_group_;
}

std::vector<Shape>
KQuantGatherQMM::output_shapes(const std::vector<array> &inputs) {
  const auto &x = inputs[0];
  const auto &w = inputs[1];
  auto out_shape = inputs[4].shape();
  out_shape.push_back(x.shape(-2));
  out_shape.push_back(transpose_ ? w.shape(-2) : w.shape(-1) * 32 / bits_);
  return {std::move(out_shape)};
}

bool KQuantDequantize::is_equivalent(const Primitive &other) const {
  const auto &o = static_cast<const KQuantDequantize &>(other);
  return group_size_ == o.group_size_ && bits_ == o.bits_ && mode_ == o.mode_;
}

std::vector<Shape>
KQuantDequantize::output_shapes(const std::vector<array> &inputs) {
  auto out_shape = inputs[0].shape();
  out_shape.back() = inputs[0].shape(-1) * 32 / bits_;
  return {std::move(out_shape)};
}

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
// Both scale levels decode in float32, as ggml does: every (d, sub-scale) and
// (d, sub-scale, code) product is exact there, so q4k/q5k match llama.cpp
// bitwise and q6k up to the sign of zero (bias = -32 * scale folds the offset
// that ggml subtracts in integer). The grid formats decode a 32-value unit at
// a time through kq_grid_decode32 (kquant_grid.h, the Metal kernels' own
// decode), bitwise ggml's dequantize_row_*. kq_qmm accumulates into T and
// kq_qmm_t into float, matching where the affine CPU kernels land.

namespace {

void validate_cpu_config(std::string_view tag, Mode mode, Dtype dtype, int bits,
                         int group_size) {
  if (dtype != float32 && dtype != float16 && dtype != bfloat16) {
    std::ostringstream msg;
    msg << "[" << tag
        << "] Only float32, float16 and bfloat16 are supported but got "
        << dtype << ".";
    throw std::invalid_argument(msg.str());
  }
  if (bits != default_bits(mode) || group_size != default_group_size(mode)) {
    std::ostringstream msg;
    msg << "[" << tag << "] " << mode_name(mode)
        << " quantization requires group size " << default_group_size(mode)
        << " and " << default_bits(mode) << " bits but got group size "
        << group_size << " and " << bits << " bits.";
    throw std::invalid_argument(msg.str());
  }
}

array ensure_row_contiguous(const array &arr, cpu::CommandEncoder &encoder,
                            Stream s) {
  if (arr.flags().row_contiguous) {
    return arr;
  }
  auto copy = contiguous_copy_cpu(arr, s);
  encoder.add_temporary(copy);
  return copy;
}

template <typename T, int bits>
void extract_bits(const uint8_t *w_in, T *w_out) {
  static_assert(bits == 3 || bits == 5 || bits == 6);
  if (bits == 3) {
    w_out[0] = static_cast<T>(w_in[0] & 0x7);
    w_out[1] = static_cast<T>((w_in[0] & 0x38) >> 3);
    w_out[2] = static_cast<T>(((w_in[0] & 0xc0) >> 6) + ((w_in[1] & 0x1) << 2));
    w_out[3] = static_cast<T>((w_in[1] & 0xe) >> 1);
    w_out[4] = static_cast<T>((w_in[1] & 0x70) >> 4);
    w_out[5] = static_cast<T>(((w_in[1] & 0x80) >> 7) + ((w_in[2] & 0x3) << 1));
    w_out[6] = static_cast<T>((w_in[2] & 0x1c) >> 2);
    w_out[7] = static_cast<T>((w_in[2] & 0xe0) >> 5);
  } else if (bits == 5) {
    w_out[0] = static_cast<T>(w_in[0] & 0x1f);
    w_out[1] = static_cast<T>(((w_in[0] & 0xe0) >> 5) + ((w_in[1] & 0x3) << 3));
    w_out[2] = static_cast<T>((w_in[1] & 0x7c) >> 2);
    w_out[3] = static_cast<T>(((w_in[1] & 0x80) >> 7) + ((w_in[2] & 0xf) << 1));
    w_out[4] = static_cast<T>(((w_in[2] & 0xf0) >> 4) + ((w_in[3] & 0x1) << 4));
    w_out[5] = static_cast<T>((w_in[3] & 0x3e) >> 1);
    w_out[6] = static_cast<T>(((w_in[3] & 0xc0) >> 6) + ((w_in[4] & 0x7) << 2));
    w_out[7] = static_cast<T>((w_in[4] & 0xf8) >> 3);
  } else if (bits == 6) {
    w_out[0] = static_cast<T>(w_in[0] & 0x3f);
    w_out[1] =
        static_cast<T>(((w_in[0] >> 6) & 0x03) + ((w_in[1] & 0x0f) << 2));
    w_out[2] =
        static_cast<T>(((w_in[1] >> 4) & 0x0f) + ((w_in[2] & 0x03) << 4));
    w_out[3] = static_cast<T>((w_in[2] >> 2) & 0x3f);
  }
}

// The per-mode decode of one group's (scale, bias). `kind` picks the value
// rule (kq_value), `scale_shift` the power-of-two every scale carries;
// both mirror kquant::kind / kquant::scale_shift in mlx_kquant.h and the
// Metal KQScales (kquant.h). With scale_shift == 0 the arithmetic is the
// pre-trait one, bit for bit.
template <int bits, int super_ratio, bool has_min, Kind kind,
          int scale_shift = 0>
class KQScales {
public:
  static constexpr int per_group =
      kq_scale_bytes_per_group<has_min, static_cast<int>(kind)>();
  // `.biases` entries per super-block: (d, dmin) or d; one bias per group
  // for the affine kind.
  static constexpr int per_super =
      kq_bias_entries_per_super<has_min, static_cast<int>(kind), super_ratio>();
  static constexpr bool nonlinear = kind == Kind::Codebook;

  KQScales(const uint8_t *scales, const float16_t *biases)
      : scales_(scales), biases_(biases) {}

  void at(size_t g, float &scale, float &bias) const {
    decode(biases_ + (g / super_ratio) * per_super + bias_sub_index(g),
           scales_ + g * per_group, scale, bias);
  }

  static int bias_sub_index(size_t g) {
    return kq_bias_sub_index<static_cast<int>(kind), super_ratio>(g);
  }

  // (scale, bias) of the group whose super-scale(s) start at `d` and whose
  // sub-scale entries start at `sc`, in either layout.
  static void decode(const float16_t *d, const uint8_t *sc, float &scale,
                     float &bias) {
    if constexpr (kind == Kind::Affine) {
      // bfloat16 scale and bias as stored (the float16_t pointer type is
      // the companion buffer's).
      uint16_t scale_bits, bias_bits;
      std::memcpy(&scale_bits, sc, sizeof(scale_bits));
      std::memcpy(&bias_bits, d, sizeof(bias_bits));
      scale = kq_bf16_to_float(scale_bits);
      bias = kq_bf16_to_float(bias_bits);
    } else if constexpr (has_min) {
      scale = static_cast<float>(d[0]) * static_cast<float>(sc[0]);
      if constexpr (scale_shift != 0) {
        scale *= kq_scale_factor<scale_shift>();
      }
      bias = -(static_cast<float>(d[1]) * static_cast<float>(sc[1]));
    } else {
      scale = static_cast<float>(d[0]) *
              static_cast<float>(static_cast<int8_t>(sc[0]));
      if constexpr (scale_shift != 0) {
        scale *= kq_scale_factor<scale_shift>();
      }
      if constexpr (kind == Kind::Codebook || is_grid(kind)) {
        // Codebook / grid values carry their own sign: no affine zero point.
        bias = 0.0f;
      } else {
        // Linear, and Int8 whose byte is the signed value offset by 128.
        bias = -static_cast<float>(1 << (bits - 1)) * scale;
      }
    }
  }

  void next(float &scale, float &bias) { at(g_++, scale, bias); }

  // Grid formats: the 32 values of the next group (= unit), whose words
  // start at `w_unit`, through the decode shared with the Metal kernels.
  void next_grid(const uint8_t *w_unit, float *out) {
    const size_t g = g_++;
    decode_grid(biases_ + (g / super_ratio) * per_super, scales_ + g * per_group,
                w_unit, out);
  }

  static void decode_grid(const float16_t *d, const uint8_t *sc,
                          const uint8_t *w_unit, float *out) {
    static_assert(!is_grid(kind) || per_group ==
                      kq_scale_bytes_per_group<false, static_cast<int>(kind)>(),
                  "the C++ and Metal companion widths must agree");
    if constexpr (is_grid(kind)) {
      kq_grid_decode32<static_cast<int>(kind), scale_shift>(
          kq_grid_load<static_cast<int>(kind)>(
              reinterpret_cast<const uint32_t *>(w_unit), sc),
          static_cast<float>(d[0]), out);
    }
  }

private:
  const uint8_t *scales_;
  const float16_t *biases_;
  size_t g_ = 0;
};

constexpr int8_t kIQ4NLValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                     1,    13,   25,  38,  53,  69,  89,  113};

template <bool nonlinear>
inline float kq_value(float code, float scale, float bias) {
  if constexpr (nonlinear) {
    return scale * static_cast<float>(kIQ4NLValues[static_cast<int>(code)]);
  } else {
    return scale * code + bias;
  }
}

template <typename T, int bits, int group_size, int super_ratio, bool has_min,
          Kind kind, int scale_shift>
void kq_qmm(T *result, const T *x, const uint32_t *w, const uint8_t *scales,
            const float16_t *biases, int M, int N, int K) {
  constexpr int bitmask = (1 << bits) - 1;
  constexpr int pack_factor = get_pack_factor(bits, 8);
  constexpr int bytes_per_pack = get_bytes_per_pack(bits);
  constexpr int packs_in_group = group_size / pack_factor;

  for (int m = 0; m < M; m++) {
    const uint8_t *w_local = (const uint8_t *)w;
    using scales_t = KQScales<bits, super_ratio, has_min, kind, scale_shift>;
    constexpr bool nonlinear = scales_t::nonlinear;
    scales_t sb(scales, biases);
    std::fill(result, result + N, 0);
    for (int k = 0; k < K; k++) {
      T *result_local = result;
      float xi = static_cast<float>(*x++);
      for (int n = 0; n < N; n += group_size) {
        if constexpr (is_grid(kind)) {
          float wl[group_size];
          sb.next_grid(w_local, wl);
          for (int p = 0; p < group_size; p++) {
            (*result_local++) += static_cast<T>(xi * wl[p]);
          }
          w_local += group_size * bits / 8;
          continue;
        }
        float scale;
        float bias;
        sb.next(scale, bias);
        for (int ng = 0; ng < packs_in_group; ng++) {
          if constexpr (bits == 3 || bits == 5 || bits == 6) {
            float wl[pack_factor];
            extract_bits<float, bits>(w_local, wl);
#pragma clang loop unroll(full)
            for (int p = 0; p < pack_factor; p++) {
              (*result_local++) +=
                  static_cast<T>(xi * kq_value<nonlinear>(wl[p], scale, bias));
            }
            w_local += bytes_per_pack;
          } else {
            uint8_t wi = *w_local++;
#pragma clang loop unroll(full)
            for (int p = 0; p < pack_factor; p++) {
              (*result_local++) += static_cast<T>(
                  xi * kq_value<nonlinear>(static_cast<float>(wi & bitmask),
                                           scale, bias));
              wi >>= bits;
            }
          }
        }
      }
    }
    result += N;
  }
}

template <typename T, int bits, int group_size, int super_ratio, bool has_min,
          Kind kind, int scale_shift>
void kq_qmm_t(T *result, const T *x, const uint32_t *w, const uint8_t *scales,
              const float16_t *biases, int M, int N, int K) {
  constexpr int bitmask = (1 << bits) - 1;
  constexpr int pack_factor = get_pack_factor(bits, 8);
  constexpr int bytes_per_pack = get_bytes_per_pack(bits);
  constexpr int packs_in_group = group_size / pack_factor;

  for (int m = 0; m < M; m++) {
    const uint8_t *w_local = (const uint8_t *)w;
    using scales_t = KQScales<bits, super_ratio, has_min, kind, scale_shift>;
    constexpr bool nonlinear = scales_t::nonlinear;
    scales_t sb(scales, biases);
    for (int n = 0; n < N; n++) {
      const T *x_local = x;
      float sum = 0;
      for (int k = 0; k < K; k += group_size) {
        if constexpr (is_grid(kind)) {
          float wl[group_size];
          sb.next_grid(w_local, wl);
          for (int p = 0; p < group_size; p++) {
            sum += static_cast<float>(*x_local++) * wl[p];
          }
          w_local += group_size * bits / 8;
          continue;
        }
        float scale;
        float bias;
        sb.next(scale, bias);
        for (int kw = 0; kw < packs_in_group; kw++) {
          if constexpr (bits == 3 || bits == 5 || bits == 6) {
            float wl[pack_factor];
            extract_bits<float, bits>(w_local, wl);
#pragma clang loop unroll(full)
            for (int p = 0; p < pack_factor; p++) {
              sum += static_cast<float>(x_local[p]) *
                     kq_value<nonlinear>(wl[p], scale, bias);
            }
            w_local += bytes_per_pack;
            x_local += pack_factor;
          } else {
            uint8_t wi = *w_local++;
#pragma clang loop unroll(full)
            for (int p = 0; p < pack_factor; p++) {
              sum += static_cast<float>(*x_local++) *
                     kq_value<nonlinear>(static_cast<float>(wi & bitmask),
                                         scale, bias);
              wi >>= bits;
            }
          }
        }
      }
      *result = static_cast<T>(sum);
      result++;
    }
    x += K;
  }
}

// kq_qmm_t on the Tiled64 layout (mlx_kquant.h): the same decode and the same
// float accumulation order per (m, n), only the addresses of a row's units,
// sub-scales and super-scales change, so it is bit-identical to kq_qmm_t on
// the row-major bytes.
template <typename T, int bits, int group_size, int super_ratio, bool has_min,
          Kind kind, int scale_shift>
void kq_qmm_t_tiled(T *result, const T *x, const uint32_t *w,
                    const uint8_t *scales, const float16_t *biases, int M,
                    int N, int K) {
  constexpr int bitmask = (1 << bits) - 1;
  constexpr int pack_factor = get_pack_factor(bits, 8);
  constexpr int bytes_per_pack = get_bytes_per_pack(bits);
  constexpr int packs_in_group = group_size / pack_factor;
  // A group wider than a 32-value unit (the affine modes' 64) spans whole
  // units, each at its own tiled address.
  constexpr int span = group_size < 32 ? group_size : 32;
  using scales_t = KQScales<bits, super_ratio, has_min, kind, scale_shift>;
  constexpr bool nonlinear = scales_t::nonlinear;
  constexpr int per_group = scales_t::per_group;
  constexpr int per_super = scales_t::per_super;
  constexpr size_t unit_bytes = size_t(bits) * 4;
  const size_t units = size_t(K) / 32;
  const size_t K_g = size_t(K) / group_size;
  const size_t nsb = K_g / super_ratio;
  const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);

  for (int m = 0; m < M; m++) {
    for (int n = 0; n < N; n++) {
      const size_t tile = size_t(n) / kTileRows;
      const size_t r = size_t(n) % kTileRows;
      const uint8_t *wtile = wb + (tile * units * kTileRows + r) * unit_bytes;
      // Companions interleave per super-block: [N/64][nsb][64][sr * pg] and
      // [N/64][nsb][64][ps].
      const uint8_t *stile =
          scales + (tile * nsb * kTileRows + r) * (super_ratio * per_group);
      const float16_t *btile =
          biases + (tile * nsb * kTileRows + r) * per_super;
      const T *x_local = x;
      float sum = 0;
      for (size_t g = 0; g < K_g; g++) {
        const float16_t *d = btile + (g / super_ratio) * kTileRows * per_super +
                             scales_t::bias_sub_index(g);
        const uint8_t *sc =
            stile + (g / super_ratio) * kTileRows * super_ratio * per_group +
            (g % super_ratio) * per_group;
        const size_t k0 = g * group_size;
        if constexpr (is_grid(kind)) {
          const uint8_t *w_local =
              wtile + (k0 / 32) * kTileRows * unit_bytes + (k0 % 32) * bits / 8;
          float wl[group_size];
          scales_t::decode_grid(d, sc, w_local, wl);
          for (int p = 0; p < group_size; p++) {
            sum += static_cast<float>(*x_local++) * wl[p];
          }
          continue;
        }
        float scale;
        float bias;
        scales_t::decode(d, sc, scale, bias);
        const uint8_t *w_local =
            wtile + (k0 / 32) * kTileRows * unit_bytes + (k0 % 32) * bits / 8;
        // A group of several units is gathered into one contiguous run, so
        // the dot loop below is the row-major one.
        uint8_t run[group_size * bits / 8];
        if constexpr (span < group_size) {
          for (int u = 0; u < group_size / 32; u++) {
            std::memcpy(run + u * unit_bytes,
                        w_local + size_t(u) * kTileRows * unit_bytes,
                        unit_bytes);
          }
          w_local = run;
        }
        for (int kw = 0; kw < packs_in_group; kw++) {
          if constexpr (bits == 3 || bits == 5 || bits == 6) {
            float wl[pack_factor];
            extract_bits<float, bits>(w_local, wl);
#pragma clang loop unroll(full)
            for (int p = 0; p < pack_factor; p++) {
              sum += static_cast<float>(x_local[p]) *
                     kq_value<nonlinear>(wl[p], scale, bias);
            }
            w_local += bytes_per_pack;
            x_local += pack_factor;
          } else {
            uint8_t wi = *w_local++;
#pragma clang loop unroll(full)
            for (int p = 0; p < pack_factor; p++) {
              sum += static_cast<float>(*x_local++) *
                     kq_value<nonlinear>(static_cast<float>(wi & bitmask),
                                         scale, bias);
              wi >>= bits;
            }
          }
        }
      }
      *result = static_cast<T>(sum);
      result++;
    }
    x += K;
  }
}

template <typename T, int bits, int group_size, int super_ratio, bool has_min,
          Kind kind, int scale_shift>
void kq_qmm_dispatch_transpose(T *result, const T *x, const uint32_t *w,
                               const uint8_t *scales, const float16_t *biases,
                               int M, int N, int K, bool transposed_w,
                               Layout layout) {
  if (layout == Layout::Tiled64) {
    // quantized_matmul() admits Tiled64 with transpose only.
    kq_qmm_t_tiled<T, bits, group_size, super_ratio, has_min, kind,
                   scale_shift>(result, x, w, scales, biases, M, N, K);
  } else if (transposed_w) {
    kq_qmm_t<T, bits, group_size, super_ratio, has_min, kind, scale_shift>(
        result, x, w, scales, biases, M, N, K);
  } else {
    kq_qmm<T, bits, group_size, super_ratio, has_min, kind, scale_shift>(
        result, x, w, scales, biases, M, N, K);
  }
}

template <typename T>
void kq_qmm_dispatch_mode(T *result, const T *x, const uint32_t *w,
                          const uint8_t *scales, const float16_t *biases, int M,
                          int N, int K, Mode mode, bool transposed_w,
                          Layout layout = Layout::RowMajor) {
  switch (mode) {
  case Mode::Q6K:
    kq_qmm_dispatch_transpose<T, 6, 16, 16, false, Kind::Linear, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::Q4K:
    kq_qmm_dispatch_transpose<T, 4, 32, 8, true, Kind::Linear, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::Q5K:
    kq_qmm_dispatch_transpose<T, 5, 32, 8, true, Kind::Linear, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::Q3K:
    kq_qmm_dispatch_transpose<T, 3, 16, 16, false, Kind::Linear, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ4NL:
    kq_qmm_dispatch_transpose<T, 4, 32, 1, false, Kind::Codebook, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ4XS:
    kq_qmm_dispatch_transpose<T, 4, 32, 8, false, Kind::Codebook, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ3S8:
    kq_qmm_dispatch_transpose<T, 8, 32, 8, false, Kind::Int8, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ3S:
    kq_qmm_dispatch_transpose<T, 3, 32, 8, false, Kind::GridIQ3S, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::Q2K:
    kq_qmm_dispatch_transpose<T, 2, 16, 16, true, Kind::Linear, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ2XXS:
    kq_qmm_dispatch_transpose<T, 1, 32, 8, false, Kind::GridIQ2XXS, -3>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ2XS:
    kq_qmm_dispatch_transpose<T, 2, 32, 8, false, Kind::GridIQ2XS, -3>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ2S:
    kq_qmm_dispatch_transpose<T, 2, 32, 8, false, Kind::GridIQ2S, -3>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ3XXS:
    kq_qmm_dispatch_transpose<T, 2, 32, 8, false, Kind::GridIQ3XXS, -2>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ1S:
    kq_qmm_dispatch_transpose<T, 1, 32, 8, false, Kind::GridIQ1S, -3>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::IQ1M:
    kq_qmm_dispatch_transpose<T, 1, 32, 8, false, Kind::GridIQ1M, -3>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::A4G64:
    kq_qmm_dispatch_transpose<T, 4, 64, 4, false, Kind::Affine, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  case Mode::A8G64:
    kq_qmm_dispatch_transpose<T, 8, 64, 4, false, Kind::Affine, 0>(
        result, x, w, scales, biases, M, N, K, transposed_w, layout);
    break;
  }
}

template <typename T>
void kq_qmm_t_tiled_q4k_uniform(T *result, const T *x, const uint32_t *w,
                                const float *uniform_biases, int M, int N,
                                int K) {
  const size_t units = size_t(K) / 32;
  const size_t nsb = size_t(K) / 256;
  const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      const size_t tile = size_t(n) / kTileRows;
      const size_t r = size_t(n) % kTileRows;
      const uint8_t *wtile = wb + (tile * units * kTileRows + r) * 16;
      const float *btile = uniform_biases + (tile * nsb * kTileRows + r) * 2;
      const T *x_local = x;
      float sum = 0.0f;
      for (size_t g = 0; g < units; ++g) {
        const float *sm = btile + (g / 8) * kTileRows * 2;
        const float scale = sm[0];
        const float bias = sm[1];
        const uint8_t *w_local = wtile + g * kTileRows * 16;
        for (int b = 0; b < 16; ++b) {
          const uint8_t byte = w_local[b];
          sum += static_cast<float>(*x_local++) *
                 (scale * static_cast<float>(byte & 0x0Fu) + bias);
          sum += static_cast<float>(*x_local++) *
                 (scale * static_cast<float>(byte >> 4u) + bias);
        }
      }
      *result++ = static_cast<T>(sum);
    }
    x += K;
  }
}

template <typename T>
void kq_qmm_dispatch_typed(array &out, const array &x, const array &w,
                           const array &scales, const array &biases, Mode mode,
                           bool transposed_w, Layout layout) {
  if (out.size() == 0) {
    return;
  }
  int K = x.shape(-1);
  if (K <= 0) {
    std::fill_n(out.data<T>(), out.size(), static_cast<T>(0.0f));
    return;
  }
  int M = x.ndim() > 1 ? x.shape(-2) : 1;
  int N = out.shape(-1);
  if (is_q4k_uniform(mode, layout, biases)) {
    const int total_m = static_cast<int>(x.size() / K);
    kq_qmm_t_tiled_q4k_uniform<T>(out.data<T>(), x.data<T>(),
                                  w.data<uint32_t>(), biases.data<float>(),
                                  total_m, N, K);
    return;
  }
  int w_els = w.ndim() > 2 ? w.shape(-1) * w.shape(-2) : 0;
  int s_els = w.ndim() > 2 ? scales.shape(-1) * scales.shape(-2) : 0;
  int b_els = w.ndim() > 2 ? biases.shape(-1) * biases.shape(-2) : 0;
  int batch_size = x.size() / (K * M);

  auto out_ptr = out.data<T>();
  auto x_ptr = x.data<T>();
  auto w_ptr = w.data<uint32_t>();
  auto scales_ptr = scales.data<uint8_t>();
  auto biases_ptr = biases.data<float16_t>();
  for (int i = 0; i < batch_size; i++) {
    kq_qmm_dispatch_mode<T>(
        out_ptr + i * M * N,
        x_ptr + elem_to_loc(i * M * K, x.shape(), x.strides()),
        w_ptr + elem_to_loc(i * w_els, w.shape(), w.strides()),
        scales_ptr + elem_to_loc(i * s_els, scales.shape(), scales.strides()),
        biases_ptr + elem_to_loc(i * b_els, biases.shape(), biases.strides()),
        M, N, K, mode, transposed_w, layout);
  }
}

void kq_qmm_dispatch(array &out, const array &x, const array &w,
                     const array &scales, const array &biases, Mode mode,
                     bool transposed_w, Layout layout) {
  switch (x.dtype()) {
  case float32:
    kq_qmm_dispatch_typed<float>(out, x, w, scales, biases, mode, transposed_w,
                                 layout);
    break;
  case float16:
    kq_qmm_dispatch_typed<float16_t>(out, x, w, scales, biases, mode,
                                     transposed_w, layout);
    break;
  case bfloat16:
    kq_qmm_dispatch_typed<bfloat16_t>(out, x, w, scales, biases, mode,
                                      transposed_w, layout);
    break;
  default:
    break;
  }
}

template <typename T>
void kq_bs_qmm_dispatch_typed(array &out, const array &x, const array &w,
                              const array &scales, const array &biases,
                              const array &lhs_indices,
                              const array &rhs_indices, Mode mode,
                              bool transposed_w) {
  int K = x.shape(-1);
  int M = x.shape(-2);
  int N = out.shape(-1);
  int w_els = w.shape(-1) * w.shape(-2);
  int s_els = scales.shape(-1) * scales.shape(-2);
  int b_els = biases.shape(-1) * biases.shape(-2);

  auto out_ptr = out.data<T>();
  auto x_ptr = x.data<T>();
  auto w_ptr = w.data<uint32_t>();
  auto scales_ptr = scales.data<uint8_t>();
  auto biases_ptr = biases.data<float16_t>();
  auto lhs_ptr = lhs_indices.data<uint32_t>();
  auto rhs_ptr = rhs_indices.data<uint32_t>();

  for (int i = 0; i < lhs_indices.size(); i++) {
    int x_idx =
        lhs_ptr[elem_to_loc(i, lhs_indices.shape(), lhs_indices.strides())];
    int w_idx =
        rhs_ptr[elem_to_loc(i, rhs_indices.shape(), rhs_indices.strides())];
    kq_qmm_dispatch_mode<T>(
        out_ptr + i * M * N,
        x_ptr + elem_to_loc(x_idx * M * K, x.shape(), x.strides()),
        w_ptr + elem_to_loc(w_idx * w_els, w.shape(), w.strides()),
        scales_ptr +
            elem_to_loc(w_idx * s_els, scales.shape(), scales.strides()),
        biases_ptr +
            elem_to_loc(w_idx * b_els, biases.shape(), biases.strides()),
        M, N, K, mode, transposed_w);
  }
}

void kq_bs_qmm_dispatch(array &out, const array &x, const array &w,
                        const array &scales, const array &biases,
                        const array &lhs_indices, const array &rhs_indices,
                        Mode mode, bool transposed_w) {
  switch (x.dtype()) {
  case float32:
    kq_bs_qmm_dispatch_typed<float>(out, x, w, scales, biases, lhs_indices,
                                    rhs_indices, mode, transposed_w);
    break;
  case float16:
    kq_bs_qmm_dispatch_typed<float16_t>(out, x, w, scales, biases, lhs_indices,
                                        rhs_indices, mode, transposed_w);
    break;
  case bfloat16:
    kq_bs_qmm_dispatch_typed<bfloat16_t>(out, x, w, scales, biases, lhs_indices,
                                         rhs_indices, mode, transposed_w);
    break;
  default:
    break;
  }
}

template <typename T, int bits, int group_size, int super_ratio, bool has_min,
          Kind kind, int scale_shift>
void kq_dequantize(T *out, const uint32_t *w, const uint8_t *scales,
                   const float16_t *biases, size_t size) {
  constexpr int bitmask = (1 << bits) - 1;
  constexpr int pack_factor = get_pack_factor(bits, 8);
  constexpr int bytes_per_pack = get_bytes_per_pack(bits);
  constexpr int packs_in_group = group_size / pack_factor;

  const uint8_t *w_local = (const uint8_t *)w;
  using scales_t = KQScales<bits, super_ratio, has_min, kind, scale_shift>;
  constexpr bool nonlinear = scales_t::nonlinear;
  scales_t sb(scales, biases);
  for (size_t i = 0; i < size; i += group_size) {
    if constexpr (is_grid(kind)) {
      float wl[group_size];
      sb.next_grid(w_local, wl);
      for (int p = 0; p < group_size; p++) {
        (*out++) = static_cast<T>(wl[p]);
      }
      w_local += group_size * bits / 8;
      continue;
    }
    float scale;
    float bias;
    sb.next(scale, bias);
    for (int kw = 0; kw < packs_in_group; kw++) {
      if constexpr (bits == 3 || bits == 5 || bits == 6) {
        float wl[pack_factor];
        extract_bits<float, bits>(w_local, wl);
#pragma clang loop unroll(full)
        for (int p = 0; p < pack_factor; p++) {
          (*out++) = static_cast<T>(kq_value<nonlinear>(wl[p], scale, bias));
        }
        w_local += bytes_per_pack;
      } else {
        uint8_t wi = *w_local++;
#pragma clang loop unroll(full)
        for (int p = 0; p < pack_factor; p++) {
          (*out++) = static_cast<T>(kq_value<nonlinear>(
              static_cast<float>(wi & bitmask), scale, bias));
          wi >>= bits;
        }
      }
    }
  }
}

template <typename T>
void kq_dequantize_typed(array &out, const array &w, const array &scales,
                         const array &biases, Mode mode) {
  auto out_ptr = out.data<T>();
  auto w_ptr = w.data<uint32_t>();
  auto scales_ptr = scales.data<uint8_t>();
  auto biases_ptr = biases.data<float16_t>();
  size_t size = out.size();
  switch (mode) {
  case Mode::Q6K:
    kq_dequantize<T, 6, 16, 16, false, Kind::Linear, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::Q4K:
    kq_dequantize<T, 4, 32, 8, true, Kind::Linear, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::Q5K:
    kq_dequantize<T, 5, 32, 8, true, Kind::Linear, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::Q3K:
    kq_dequantize<T, 3, 16, 16, false, Kind::Linear, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ4NL:
    kq_dequantize<T, 4, 32, 1, false, Kind::Codebook, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ4XS:
    kq_dequantize<T, 4, 32, 8, false, Kind::Codebook, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ3S8:
    kq_dequantize<T, 8, 32, 8, false, Kind::Int8, 0>(out_ptr, w_ptr, scales_ptr,
                                                     biases_ptr, size);
    break;
  case Mode::IQ3S:
    kq_dequantize<T, 3, 32, 8, false, Kind::GridIQ3S, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::Q2K:
    kq_dequantize<T, 2, 16, 16, true, Kind::Linear, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ2XXS:
    kq_dequantize<T, 1, 32, 8, false, Kind::GridIQ2XXS, -3>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ2XS:
    kq_dequantize<T, 2, 32, 8, false, Kind::GridIQ2XS, -3>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ2S:
    kq_dequantize<T, 2, 32, 8, false, Kind::GridIQ2S, -3>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ3XXS:
    kq_dequantize<T, 2, 32, 8, false, Kind::GridIQ3XXS, -2>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ1S:
    kq_dequantize<T, 1, 32, 8, false, Kind::GridIQ1S, -3>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::IQ1M:
    kq_dequantize<T, 1, 32, 8, false, Kind::GridIQ1M, -3>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::A4G64:
    kq_dequantize<T, 4, 64, 4, false, Kind::Affine, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  case Mode::A8G64:
    kq_dequantize<T, 8, 64, 4, false, Kind::Affine, 0>(
        out_ptr, w_ptr, scales_ptr, biases_ptr, size);
    break;
  }
}

} // namespace

void KQuantMatmul::eval_cpu(const std::vector<array> &inputs, array &out) {
  validate_cpu_config("quantized_matmul", mode_, inputs[0].dtype(), bits_,
                      group_size_);
  auto &encoder = cpu::get_command_encoder(stream());
  auto x = ensure_row_contiguous(inputs[0], encoder, stream());
  auto w = ensure_row_contiguous(inputs[1], encoder, stream());
  auto scales = ensure_row_contiguous(inputs[2], encoder, stream());
  auto biases = ensure_row_contiguous(inputs[3], encoder, stream());
  out.set_data(allocator::malloc(out.nbytes()));
  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  encoder.set_input_array(biases);
  encoder.set_output_array(out);
  encoder.dispatch(
      [out = array::unsafe_weak_copy(out), x = array::unsafe_weak_copy(x),
       w = array::unsafe_weak_copy(w), scales = array::unsafe_weak_copy(scales),
       biases = array::unsafe_weak_copy(biases), mode = mode_,
       transpose = transpose_, layout = layout_]() mutable {
        kq_qmm_dispatch(out, x, w, scales, biases, mode, transpose, layout);
      });
}

void KQuantMatmulEpilogue::eval_cpu(const std::vector<array> &,
                                    array &) {
  throw std::runtime_error(
      "[quantized_matmul] The K-quant store epilogue runs on the GPU only.");
}

void KQuantMatmulLoraEpilogue::eval_cpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_lora_epilogue] Fused LoRA epilogue runs on the Metal GPU "
      "only.");
}

void KQuantMatmulGeluI8Out::eval_cpu(const std::vector<array> &,
                                     std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_matmul_gelu_i8out] Fused GELU INT8 emission runs on the Metal "
      "GPU only.");
}

void KQuantQuantizePrefillInt8::eval_cpu(const std::vector<array> &,
                                         std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_quantize_prefill_int8] INT8 prefill quantization runs on the "
      "Metal GPU only.");
}

void KQuantMatmulInt8::eval_cpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_int8] INT8 prefill matmul runs on the Metal GPU only.");
}

void KQuantMatmulSwigluStacked::eval_cpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_swiglu_stacked] Stacked gate|up SwiGLU matmul runs on "
      "the Metal GPU only.");
}

void KQuantDualMatmulMatrix::eval_cpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_dual_matrix_matmul] Dual-quant matrix matmul runs on the Metal "
      "GPU only.");
}

void KQuantMatmulQ4KF32::eval_cpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_q4k_f32] Q4_K FP32 matrix matmul runs on the Metal GPU "
      "only.");
}

void KQuantMatmulQ4KArgmax::eval_cpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_q4k_argmax] Q4_K argmax matrix matmul runs on the Metal "
      "GPU only.");
}

void KQuantMatmulQ4KTopK64::eval_cpu(const std::vector<array> &,
                                     std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_matmul_q4k_topk64] Q4_K top-64 matrix matmul runs on the Metal "
      "GPU only.");
}

void KQuantMatmulInt8SwigluI8Out::eval_cpu(const std::vector<array> &,
                                           std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_matmul_int8_swiglu_i8out] Fused SwiGLU INT8 emission runs on "
      "the Metal GPU only.");
}

void KQuantGatherQMM::eval_cpu(const std::vector<array> &inputs, array &out) {
  validate_cpu_config("gather_qmm", mode_, inputs[0].dtype(), bits_,
                      group_size_);
  auto &lhs_indices = inputs[4];
  auto &rhs_indices = inputs[5];
  auto &encoder = cpu::get_command_encoder(stream());
  auto ensure_row_contiguous_last_dims = [s = stream(),
                                          &encoder](const array &arr) {
    auto stride_0 = arr.strides()[arr.ndim() - 2];
    auto stride_1 = arr.strides()[arr.ndim() - 1];
    if (stride_0 == arr.shape(-1) && stride_1 == 1) {
      return arr;
    }
    auto copy = array(arr.shape(), arr.dtype(), nullptr, {});
    copy_cpu(arr, copy, CopyType::General, s);
    encoder.add_temporary(copy);
    return copy;
  };
  auto x = ensure_row_contiguous_last_dims(inputs[0]);
  auto w = ensure_row_contiguous_last_dims(inputs[1]);
  auto scales = ensure_row_contiguous_last_dims(inputs[2]);
  auto biases = ensure_row_contiguous_last_dims(inputs[3]);
  out.set_data(allocator::malloc(out.nbytes()));
  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  encoder.set_input_array(lhs_indices);
  encoder.set_input_array(rhs_indices);
  encoder.set_input_array(biases);
  encoder.set_output_array(out);
  encoder.dispatch(
      [out = array::unsafe_weak_copy(out), x = array::unsafe_weak_copy(x),
       w = array::unsafe_weak_copy(w), scales = array::unsafe_weak_copy(scales),
       biases = array::unsafe_weak_copy(biases),
       lhs_indices = array::unsafe_weak_copy(lhs_indices),
       rhs_indices = array::unsafe_weak_copy(rhs_indices), mode = mode_,
       transpose = transpose_]() mutable {
        kq_bs_qmm_dispatch(out, x, w, scales, biases, lhs_indices, rhs_indices,
                           mode, transpose);
      });
}

void KQuantDequantize::eval_cpu(const std::vector<array> &inputs, array &out) {
  validate_cpu_config("dequantize", mode_, out.dtype(), bits_, group_size_);
  auto &encoder = cpu::get_command_encoder(stream());
  auto w = ensure_row_contiguous(inputs[0], encoder, stream());
  auto scales = ensure_row_contiguous(inputs[1], encoder, stream());
  auto biases = ensure_row_contiguous(inputs[2], encoder, stream());
  out.set_data(allocator::malloc(out.nbytes()));
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  encoder.set_input_array(biases);
  encoder.set_output_array(out);
  encoder.dispatch(
      [out = array::unsafe_weak_copy(out), w = array::unsafe_weak_copy(w),
       scales = array::unsafe_weak_copy(scales),
       biases = array::unsafe_weak_copy(biases), mode = mode_]() mutable {
        switch (out.dtype()) {
        case float32:
          kq_dequantize_typed<float>(out, w, scales, biases, mode);
          break;
        case float16:
          kq_dequantize_typed<float16_t>(out, w, scales, biases, mode);
          break;
        case bfloat16:
          kq_dequantize_typed<bfloat16_t>(out, w, scales, biases, mode);
          break;
        default:
          break;
        }
      });
}

#if !defined(MLX_NODE_METAL_ENABLED) && !defined(MLX_NODE_CUDA_ENABLED)
void KQuantMatmul::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[quantized_matmul] K-quant modes are not implemented on this GPU "
      "backend.");
}

void KQuantGatherQMM::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[gather_qmm] K-quant modes are not implemented on this GPU backend.");
}

void KQuantDequantize::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[dequantize] K-quant modes are not implemented on this GPU backend.");
}
#endif

} // namespace mlx::core::kquant

struct mlx_array;

extern "C" {

// x @ w.T on a Tiled64 K-quant weight (`mode` = "<mode>@t64") with the
// GEMM store applying `epilogue` (1 residual, 2 SwiGLU with the gate as
// aux). 1 with *output set, 0 when the op does not take these operands (the
// caller runs the separate ops), -1 on an error.
int mlx_kquant_matmul_epilogue(mlx_array *x, mlx_array *w, mlx_array *scales,
                               mlx_array *biases, mlx_array *aux,
                               const char *mode, int epilogue,
                               mlx_array **output) {
  using namespace mlx::core;
  if (output) {
    *output = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !aux || !mode || !output) {
      return -1;
    }
    if (epilogue != static_cast<int>(kquant::StoreEpilogue::Residual) &&
        epilogue != static_cast<int>(kquant::StoreEpilogue::Swiglu) &&
        epilogue != static_cast<int>(kquant::StoreEpilogue::Bias) &&
        epilogue != static_cast<int>(kquant::StoreEpilogue::BiasGeluApprox)) {
      return -1;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    if (!parsed || parsed->layout != kquant::Layout::Tiled64) {
      return 0;
    }
    auto result = kquant::quantized_matmul_epilogue(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        *reinterpret_cast<array *>(aux), parsed->mode,
        static_cast<kquant::StoreEpilogue>(epilogue));
    if (!result) {
      return 0;
    }
    *output = reinterpret_cast<mlx_array *>(new array(std::move(*result)));
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_epilogue: %s\n", e.what());
    return -1;
  }
}

// Whether a bfloat16 x of `m` rows times a Tiled64 `mode` weight of (n, k)
// takes the store-epilogue GEMM (kquant::store_epilogue_route).
bool mlx_kquant_store_epilogue_route(const char *mode, int m, int n, int k) {
  using namespace mlx::core;
  try {
    if (!mode) {
      return false;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    return parsed && parsed->layout == kquant::Layout::Tiled64 &&
           kquant::store_epilogue_route(parsed->mode, m, n, k);
  } catch (const std::exception &) {
    return false;
  }
}

int mlx_kquant_quantize_prefill_int8(mlx_array *x, mlx_array **out_xq,
                                     mlx_array **out_x_sa,
                                     mlx_array **out_x_ysum) {
  using namespace mlx::core;
  if (out_xq) {
    *out_xq = nullptr;
  }
  if (out_x_sa) {
    *out_x_sa = nullptr;
  }
  if (out_x_ysum) {
    *out_x_ysum = nullptr;
  }
  try {
    if (!x || !out_xq || !out_x_sa || !out_x_ysum) {
      return -1;
    }
    auto result = kquant::quantize_prefill_int8(*reinterpret_cast<array *>(x));
    if (!result) {
      return 0;
    }
    auto xq_ptr = std::make_unique<array>(std::move(std::get<0>(*result)));
    auto x_sa_ptr = std::make_unique<array>(std::move(std::get<1>(*result)));
    auto x_ysum_ptr = std::make_unique<array>(std::move(std::get<2>(*result)));
    *out_xq = reinterpret_cast<mlx_array *>(xq_ptr.release());
    *out_x_sa = reinterpret_cast<mlx_array *>(x_sa_ptr.release());
    *out_x_ysum = reinterpret_cast<mlx_array *>(x_ysum_ptr.release());
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_quantize_prefill_int8: %s\n", e.what());
    return -1;
  }
}

int mlx_kquant_matmul_int8(mlx_array *xq, mlx_array *x_sa, mlx_array *x_ysum,
                           mlx_array *w, mlx_array *scales, mlx_array *biases,
                           mlx_array *aux, const int64_t *orig_shape,
                           size_t orig_ndim, const char *mode, int epilogue,
                           mlx_array **output) {
  using namespace mlx::core;
  if (output) {
    *output = nullptr;
  }
  try {
    if (!xq || !x_sa || !x_ysum || !w || !scales || !biases || !orig_shape ||
        orig_ndim == 0 || !mode || !output) {
      return -1;
    }
    if (epilogue < 0 || epilogue > 2) {
      return -1;
    }
    if ((epilogue != 0) != (aux != nullptr)) {
      return -1;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    if (!parsed || parsed->layout != kquant::Layout::Tiled64 ||
        !kquant::is_int8_prefill_mode(parsed->mode)) {
      return 0;
    }
    Shape shape;
    shape.reserve(orig_ndim);
    for (size_t i = 0; i < orig_ndim; ++i) {
      if (orig_shape[i] <= 0 ||
          orig_shape[i] > std::numeric_limits<int>::max()) {
        return -1;
      }
      shape.push_back(static_cast<int>(orig_shape[i]));
    }
    std::optional<array> aux_opt = std::nullopt;
    if (aux != nullptr) {
      aux_opt = *reinterpret_cast<array *>(aux);
    }
    auto result = kquant::quantized_matmul_int8(
        *reinterpret_cast<array *>(xq), *reinterpret_cast<array *>(x_sa),
        *reinterpret_cast<array *>(x_ysum), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        aux_opt, shape, parsed->mode, epilogue);
    if (!result) {
      return 0;
    }
    *output = reinterpret_cast<mlx_array *>(new array(std::move(*result)));
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_int8: %s\n", e.what());
    return -1;
  }
}

bool mlx_kquant_q4k_matrix_nax_supported() {
  try {
    return mlx::core::kquant::q4k_matrix_nax_supported();
  } catch (const std::exception &) {
    return false;
  }
}

bool mlx_kquant_matrix_swiglu_supported(const char *mode) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  try {
    if (!mode) {
      return false;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    return parsed && parsed->layout == kquant::Layout::Tiled64 &&
           kquant::matrix_nax_swiglu_supported(parsed->mode);
  } catch (const std::exception &) {
    return false;
  }
#else
  (void)mode;
  return false;
#endif
}

bool mlx_kquant_matrix_swiglu_stacked_supported(const char *mode) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  try {
    if (!mode) {
      return false;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    return parsed && parsed->layout == kquant::Layout::Tiled64 &&
           kquant::is_swiglu_stacked_mode(parsed->mode) &&
           kquant::matrix_nax_swiglu_stacked_supported(parsed->mode);
  } catch (const std::exception &) {
    return false;
  }
#else
  (void)mode;
  return false;
#endif
}

int mlx_kquant_matmul_swiglu_stacked(mlx_array *x, mlx_array *w,
                                     mlx_array *scales, mlx_array *biases,
                                     const char *mode, bool lane_tiers,
                                     mlx_array **output) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  if (output) {
    *output = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !mode || !output) {
      return -1;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    if (!parsed || parsed->layout != kquant::Layout::Tiled64 ||
        !kquant::is_swiglu_stacked_mode(parsed->mode)) {
      return 0;
    }
    auto result = kquant::quantized_matmul_swiglu_stacked(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        parsed->mode, lane_tiers);
    if (!result) {
      return 0;
    }
    *output = reinterpret_cast<mlx_array *>(new array(std::move(*result)));
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_swiglu_stacked: %s\n", e.what());
    return -1;
  }
#else
  (void)x;
  (void)w;
  (void)scales;
  (void)biases;
  (void)mode;
  (void)lane_tiers;
  if (output) {
    *output = nullptr;
  }
  return 0;
#endif
}

mlx_array *mlx_kquant_dual_matrix_matmul(
    mlx_array *x, mlx_array *w_a, mlx_array *scales_a, mlx_array *biases_a,
    const char *mode_a, mlx_array *w_b, mlx_array *scales_b,
    mlx_array *biases_b, const char *mode_b) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  try {
    if (!x || !w_a || !scales_a || !biases_a || !mode_a || !w_b ||
        !scales_b || !biases_b || !mode_b) {
      return nullptr;
    }
    auto parsed_a = kquant::parse_mode_layout(mode_a);
    auto parsed_b = kquant::parse_mode_layout(mode_b);
    if (!parsed_a || !parsed_b ||
        parsed_a->layout != kquant::Layout::Tiled64 ||
        parsed_b->layout != kquant::Layout::Tiled64 ||
        !kquant::is_dual_matrix_pair(parsed_a->mode, parsed_b->mode)) {
      return nullptr;
    }
    auto result = kquant::quantized_matmul_dual_matrix(
        *reinterpret_cast<array *>(x),
        *reinterpret_cast<array *>(w_a),
        *reinterpret_cast<array *>(scales_a),
        *reinterpret_cast<array *>(biases_a), parsed_a->mode,
        *reinterpret_cast<array *>(w_b),
        *reinterpret_cast<array *>(scales_b),
        *reinterpret_cast<array *>(biases_b), parsed_b->mode);
    if (!result) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array *>(new array(std::move(*result)));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_dual_matrix_matmul: %s\n", e.what());
    return nullptr;
  }
#else
  (void)x;
  (void)w_a;
  (void)scales_a;
  (void)biases_a;
  (void)mode_a;
  (void)w_b;
  (void)scales_b;
  (void)biases_b;
  (void)mode_b;
  return nullptr;
#endif
}

int mlx_kquant_matmul_q4k_f32(mlx_array *x, mlx_array *w, mlx_array *scales,
                              mlx_array *biases, mlx_array **output) {
  using namespace mlx::core;
  if (output) {
    *output = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !output) {
      return -1;
    }
#ifdef MLX_NODE_CUDA_ENABLED
    auto result = kquant::quantized_matmul_q4k_f32_cuda(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases));
#else
    auto result = kquant::quantized_matmul_q4k_f32(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases));
#endif
    if (!result) {
      return 0;
    }
    *output = reinterpret_cast<mlx_array *>(new array(std::move(*result)));
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_q4k_f32: %s\n", e.what());
    return -1;
  }
}

int mlx_kquant_matmul_q4k_argmax(mlx_array *x, mlx_array *w, mlx_array *scales,
                                 mlx_array *biases, float softcap,
                                 mlx_array **out_ids) {
  using namespace mlx::core;
  if (out_ids) {
    *out_ids = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !out_ids) {
      return -1;
    }
#ifdef MLX_NODE_CUDA_ENABLED
    auto result = kquant::quantized_matmul_q4k_argmax_cuda(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        softcap);
#else
    auto result = kquant::quantized_matmul_q4k_argmax(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        softcap);
#endif
    if (!result) {
      return 0;
    }
    *out_ids = reinterpret_cast<mlx_array *>(new array(std::move(*result)));
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_q4k_argmax: %s\n", e.what());
    return -1;
  }
}

int mlx_kquant_matmul_q4k_topk64(mlx_array *x, mlx_array *w, mlx_array *scales,
                                 mlx_array *biases, int valid_vocab, int top_k,
                                 float softcap, uint32_t suppressed_token,
                                 uint32_t flags, mlx_array **out_ids,
                                 mlx_array **out_vals, mlx_array **out_masses) {
  using namespace mlx::core;
  if (out_ids) {
    *out_ids = nullptr;
  }
  if (out_vals) {
    *out_vals = nullptr;
  }
  if (out_masses) {
    *out_masses = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !out_ids || !out_vals ||
        !out_masses) {
      return -1;
    }
    auto result = kquant::quantized_matmul_q4k_topk64(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        valid_vocab, top_k, softcap, suppressed_token, flags);
    if (!result) {
      return 0;
    }
    auto ids_ptr = std::make_unique<array>(std::move(std::get<0>(*result)));
    auto vals_ptr = std::make_unique<array>(std::move(std::get<1>(*result)));
    auto masses_ptr = std::make_unique<array>(std::move(std::get<2>(*result)));
    *out_ids = reinterpret_cast<mlx_array *>(ids_ptr.release());
    *out_vals = reinterpret_cast<mlx_array *>(vals_ptr.release());
    *out_masses = reinterpret_cast<mlx_array *>(masses_ptr.release());
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_q4k_topk64: %s\n", e.what());
    return -1;
  }
}

int mlx_kquant_matmul_int8_swiglu_i8out(
    mlx_array *xq, mlx_array *x_sa, mlx_array *x_ysum, mlx_array *w,
    mlx_array *scales, mlx_array *biases, mlx_array *aux,
    const int64_t *orig_shape, size_t orig_ndim, const char *mode,
    mlx_array **out_xq, mlx_array **out_x_sa, mlx_array **out_x_ysum) {
  using namespace mlx::core;
  if (out_xq) {
    *out_xq = nullptr;
  }
  if (out_x_sa) {
    *out_x_sa = nullptr;
  }
  if (out_x_ysum) {
    *out_x_ysum = nullptr;
  }
  try {
    if (!xq || !x_sa || !x_ysum || !w || !scales || !biases || !aux ||
        !orig_shape || orig_ndim == 0 || !mode || !out_xq || !out_x_sa ||
        !out_x_ysum) {
      return -1;
    }
    auto parsed = kquant::parse_mode_layout(mode);
    if (!parsed || parsed->layout != kquant::Layout::Tiled64 ||
        (parsed->mode != kquant::Mode::Q4K &&
         parsed->mode != kquant::Mode::IQ3S)) {
      return 0;
    }
    Shape shape;
    shape.reserve(orig_ndim);
    for (size_t i = 0; i < orig_ndim; ++i) {
      if (orig_shape[i] <= 0 ||
          orig_shape[i] > std::numeric_limits<int>::max()) {
        return -1;
      }
      shape.push_back(static_cast<int>(orig_shape[i]));
    }
    auto result = kquant::quantized_matmul_int8_swiglu_i8out(
        *reinterpret_cast<array *>(xq), *reinterpret_cast<array *>(x_sa),
        *reinterpret_cast<array *>(x_ysum), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        *reinterpret_cast<array *>(aux), shape, parsed->mode);
    if (!result) {
      return 0;
    }
    auto xq_ptr = std::make_unique<array>(std::move(std::get<0>(*result)));
    auto x_sa_ptr = std::make_unique<array>(std::move(std::get<1>(*result)));
    auto x_ysum_ptr = std::make_unique<array>(std::move(std::get<2>(*result)));
    *out_xq = reinterpret_cast<mlx_array *>(xq_ptr.release());
    *out_x_sa = reinterpret_cast<mlx_array *>(x_sa_ptr.release());
    *out_x_ysum = reinterpret_cast<mlx_array *>(x_ysum_ptr.release());
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_int8_swiglu_i8out: %s\n", e.what());
    return -1;
  }
}

int32_t mlx_kquant_matmul_lora_epilogue(
    const mlx_array *x, const mlx_array *w, const mlx_array *scales,
    const mlx_array *biases, const mlx_array *bias_opt,
    const mlx_array *lora_h, const mlx_array *lora_up, int32_t mode,
    int32_t epilogue, mlx_array **out) {
  using namespace mlx::core;
  if (out) {
    *out = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !lora_h || !lora_up || !out) {
      return -1;
    }
    if (mode < 0 || mode > static_cast<int32_t>(kquant::Mode::A8G64)) {
      return -1;
    }
    const auto kmode = static_cast<kquant::Mode>(mode);
    if (kmode != kquant::Mode::Q6K && kmode != kquant::Mode::Q5K) {
      return 0;
    }
    bool apply_gelu = false;
    if (epilogue == 0 ||
        epilogue == static_cast<int32_t>(kquant::StoreEpilogue::Bias)) {
      apply_gelu = false;
    } else if (epilogue ==
               static_cast<int32_t>(kquant::StoreEpilogue::BiasGeluApprox)) {
      apply_gelu = true;
    } else if (epilogue ==
                   static_cast<int32_t>(kquant::StoreEpilogue::Residual) ||
               epilogue ==
                   static_cast<int32_t>(kquant::StoreEpilogue::Swiglu)) {
      return 0;
    } else {
      return -1;
    }
    std::optional<array> bias = std::nullopt;
    if (bias_opt != nullptr) {
      bias = *reinterpret_cast<const array *>(bias_opt);
    }
    auto result = kquant::quantized_matmul_lora_epilogue(
        *reinterpret_cast<const array *>(x),
        *reinterpret_cast<const array *>(w),
        *reinterpret_cast<const array *>(scales),
        *reinterpret_cast<const array *>(biases), bias,
        *reinterpret_cast<const array *>(lora_h),
        *reinterpret_cast<const array *>(lora_up), kmode, apply_gelu);
    if (!result) {
      return 0;
    }
    *out = reinterpret_cast<mlx_array *>(new array(std::move(*result)));
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_lora_epilogue: %s\n", e.what());
    return -1;
  }
}

int32_t mlx_kquant_matmul_gelu_i8out(
    const mlx_array *x, const mlx_array *w, const mlx_array *scales,
    const mlx_array *biases, const mlx_array *bias_opt,
    const mlx_array *lora_h_opt, const mlx_array *lora_up_opt, int32_t mode,
    bool emit_bf16, mlx_array **out_y, mlx_array **out_xq,
    mlx_array **out_x_sa) {
  using namespace mlx::core;
  if (out_y) {
    *out_y = nullptr;
  }
  if (out_xq) {
    *out_xq = nullptr;
  }
  if (out_x_sa) {
    *out_x_sa = nullptr;
  }
  try {
    if (!x || !w || !scales || !biases || !out_xq || !out_x_sa) {
      return -1;
    }
    if (emit_bf16 && !out_y) {
      return -1;
    }
    if ((lora_h_opt != nullptr) != (lora_up_opt != nullptr)) {
      return -1;
    }
    if (mode < 0 || mode > static_cast<int32_t>(kquant::Mode::A8G64)) {
      return -1;
    }
    const auto kmode = static_cast<kquant::Mode>(mode);
    if (kmode != kquant::Mode::Q6K && kmode != kquant::Mode::Q5K) {
      return 0;
    }
    std::optional<array> bias = std::nullopt;
    if (bias_opt != nullptr) {
      bias = *reinterpret_cast<const array *>(bias_opt);
    }
    std::optional<array> lora_h = std::nullopt;
    std::optional<array> lora_up = std::nullopt;
    if (lora_h_opt != nullptr) {
      lora_h = *reinterpret_cast<const array *>(lora_h_opt);
      lora_up = *reinterpret_cast<const array *>(lora_up_opt);
    }
    auto result = kquant::quantized_matmul_gelu_i8out(
        *reinterpret_cast<const array *>(x),
        *reinterpret_cast<const array *>(w),
        *reinterpret_cast<const array *>(scales),
        *reinterpret_cast<const array *>(biases), bias, lora_h, lora_up, kmode,
        emit_bf16);
    if (!result) {
      return 0;
    }
    std::unique_ptr<array> y_ptr;
    if (emit_bf16) {
      y_ptr = std::make_unique<array>(std::move(*std::get<0>(*result)));
    }
    auto xq_ptr = std::make_unique<array>(std::move(std::get<1>(*result)));
    auto x_sa_ptr = std::make_unique<array>(std::move(std::get<2>(*result)));
    if (emit_bf16) {
      *out_y = reinterpret_cast<mlx_array *>(y_ptr.release());
    }
    *out_xq = reinterpret_cast<mlx_array *>(xq_ptr.release());
    *out_x_sa = reinterpret_cast<mlx_array *>(x_sa_ptr.release());
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_matmul_gelu_i8out: %s\n", e.what());
    return -1;
  }
}

mlx_array *mlx_kquant_gather_qmm_sorted_nax(mlx_array *x, mlx_array *w,
                                            mlx_array *scales,
                                            mlx_array *biases,
                                            mlx_array *rhs_indices,
                                            int group_size, int bits,
                                            const char *mode, int max_y_tiles,
                                            int max_group) {
  using namespace mlx::core;
  try {
    if (!x || !w || !scales || !biases || !rhs_indices) {
      return nullptr;
    }
    std::string mode_str(mode ? mode : "");
    auto layout = kquant::parse_mode_layout(mode_str);
    auto kmode = kquant::parse_mode(mode_str);
    if (!layout || !kmode || layout->layout != kquant::Layout::RowMajor) {
      throw std::invalid_argument(
          "[gather_qmm_sorted_nax] needs a row-major K-quant mode, got '" +
          mode_str + "'.");
    }
    auto result = kquant::gather_qmm_sorted_rhs(
        *reinterpret_cast<array *>(x), *reinterpret_cast<array *>(w),
        *reinterpret_cast<array *>(scales), *reinterpret_cast<array *>(biases),
        *reinterpret_cast<array *>(rhs_indices), std::optional<int>(group_size),
        std::optional<int>(bits), *kmode, {}, true, max_y_tiles, max_group);
    return reinterpret_cast<mlx_array *>(new array(std::move(result)));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "mlx_kquant_gather_qmm_sorted_nax: %s\n", e.what());
    return nullptr;
  }
}

} // extern "C"
