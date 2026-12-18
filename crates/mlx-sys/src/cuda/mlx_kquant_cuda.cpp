#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx_kquant.h"
#include "mlx_cuda_ops.h"

#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mlx::core::kquant {

inline bool validate_kquant_prefill_x(const array& x, int& out_M, int& out_K) {
  if (x.dtype() != bfloat16 || x.ndim() < 2) {
    return false;
  }
  const int K = x.shape(-1);
  const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
  const uint64_t m_pad64 = (M64 > 0)
      ? static_cast<uint64_t>(((M64 + 127) / 128) * 128)
      : 0;
  if (M64 < 9 || M64 > (std::numeric_limits<int32_t>::max() - 127) ||
      K < 512 || (K % 256) != 0 ||
      m_pad64 * static_cast<uint64_t>(K) >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out_M = static_cast<int>(M64);
  out_K = K;
  return true;
}

inline bool validate_kquant_prefill_proj(
    int mode,
    int K,
    const array& w,
    const array& scales,
    const array& biases,
    int& out_N) {
  if (mode < 0 || mode > 5 || K < 512 || (K % 256) != 0) {
    return false;
  }
  const int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
  const int scale_cols = (mode == 3 || mode == 5) ? K / 32 : K / 16;
  const int bias_cols =
      mode == 5 ? K / 32 : ((mode == 0 || mode == 1) ? K / 128 : K / 256);
  const Dtype scale_dtype = (mode == 0 || mode == 1) ? uint8 : int8;
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  if (w.ndim() != 2 || w.shape(0) < 64 || (w.shape(0) % 64) != 0 ||
      w.dtype() != uint32 || w.shape(1) != expected_w_cols ||
      scales.ndim() != 2 || scales.dtype() != scale_dtype ||
      scales.shape(0) != w.shape(0) || scales.shape(1) != scale_cols ||
      biases.ndim() != 2 || biases.dtype() != float16 ||
      biases.shape(0) != w.shape(0) || biases.shape(1) != bias_cols) {
    return false;
  }
  out_N = w.shape(0);
  return true;
}

namespace {

static const char kernel_source[] =
#include "cuda/kquant.cu.inc"
    ;

static const char kquant_few_source[] =
#include "cuda/kquant_few.cu.inc"
    ;

static const char kquant_prefill_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/kquant_prefill.cu.inc"
    ;

struct ShapeInfo {
  int64_t strides[10]{};
  int32_t shape[10]{};
  int32_t ndim{};
};

struct Quant {
  int bits, group, ratio, scale_bytes, bias_entries;
  bool minimum, codebook, affine, tiled;
};

ShapeInfo shape_info(const array& a, int trailing_dims) {
  ShapeInfo info;
  const auto ndim = a.ndim() - trailing_dims;
  if (ndim > std::size(info.shape)) {
    throw std::invalid_argument("CUDA K-quant supports at most 10 batch dimensions");
  }
  info.ndim = static_cast<int32_t>(ndim);
  for (int i = 0; i < info.ndim; ++i) {
    info.shape[i] = a.shape(i);
    info.strides[i] = a.strides()[i];
  }
  return info;
}

Quant quant_info(Mode mode, Layout layout) {
  if (is_grid(mode)) {
    throw std::invalid_argument(
        std::string("CUDA K-quant does not support mode ") + mode_name(mode));
  }
  return {default_bits(mode), default_group_size(mode), super_ratio(mode),
          scale_bytes_per_group(mode), bias_entries_per_super_block(mode),
          has_sub_min(mode), uses_iq4nl_grid(mode), is_affine(mode),
          layout == Layout::Tiled64};
}

// Packed codes and their companions must have contiguous elements within each row.
array packed_rows(const array& a, const Stream& stream, cu::CommandEncoder& encoder) {
  if (a.shape(-1) <= 1 || a.strides().back() == 1) {
    return a;
  }
  auto copy = contiguous_copy_gpu(a, stream);
  encoder.add_temporary(copy);
  return copy;
}

void launch(cu::CommandEncoder& encoder, const char* name, const array& out,
            int work_per_block, cu::KernelArgs& args) {
  if (out.dtype() != float32 && out.dtype() != float16 && out.dtype() != bfloat16) {
    throw std::invalid_argument("CUDA K-quant requires float32, float16, or bfloat16");
  }
  const auto entry = std::string(name) + "<" + dtype_to_cuda_type(out.dtype()) + ">";
  const auto& device = encoder.device();
  // Invalidate cached kernels when either their source or GPU architecture changes.
  static const auto source_hash = std::hash<std::string_view>{}(kernel_source);
  const auto module_name =
      std::string(name) + "_" + std::to_string(source_hash) + "_" +
      dtype_to_string(out.dtype()) + "_" +
      std::to_string(device.compute_capability_major()) + "_" +
      std::to_string(device.compute_capability_minor());
  auto& module = cu::get_jit_module(encoder.device(), module_name, [&] {
    return std::make_tuple(false, std::string(kernel_source),
                           std::vector<std::string>{entry});
  });
  const auto blocks = std::min<size_t>((out.size() - 1) / work_per_block + 1, 65535);
  encoder.add_kernel_node_raw(module.get_kernel(entry), dim3(blocks), dim3(128),
                              {}, 0, args.args());
}

void matmul_cuda(const std::vector<array>& inputs, array& out, const Stream& stream,
                 Mode mode, Layout layout, bool transpose) {
  auto& encoder = cu::get_command_encoder(stream);
  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  if (out.size() == 0) {
    return;
  }
  const auto q = quant_info(mode, layout);
  const auto& x = inputs[0];
  const auto w = packed_rows(inputs[1], stream, encoder);
  const auto scales = packed_rows(inputs[2], stream, encoder);
  const auto biases = packed_rows(inputs[3], stream, encoder);
  const bool gather = inputs.size() == 6;
  const auto x_batch = shape_info(x, std::min<size_t>(2, x.ndim()));
  const auto w_batch = shape_info(w, 2);
  const auto s_batch = shape_info(scales, 2);
  const auto b_batch = shape_info(biases, 2);
  const auto lhs_shape = gather ? shape_info(inputs[4], 0) : ShapeInfo{};
  const auto rhs_shape = gather ? shape_info(inputs[5], 0) : ShapeInfo{};
  const int M = x.ndim() > 1 ? x.shape(-2) : 1;
  const auto x_row = x.ndim() > 1 ? x.strides()[x.ndim() - 2] : 0;
  auto row_stride = [](const array& a) { return a.strides()[a.ndim() - 2]; };

  cu::KernelArgs args;
  for (const auto& input : {x, w, scales, biases}) {
    encoder.set_input_array(input);
    args.append(input);
  }
  for (int i = 4; i < 6; ++i) {
    if (gather) {
      encoder.set_input_array(inputs[i]);
      args.append(inputs[i]);
    } else {
      args.append<CUdeviceptr>(0);
    }
  }
  encoder.set_output_array(out);
  args.append(out);
  args.append<int64_t>(out.size());
  args.append<int32_t>(M);
  args.append<int32_t>(out.shape(-1));
  args.append<int32_t>(x.shape(-1));
  args.append<int64_t>(x_row);
  args.append<int64_t>(x.strides().back());
  args.append<int64_t>(row_stride(w) * w.itemsize());
  args.append<int64_t>(row_stride(scales) * scales.itemsize());
  args.append<int64_t>(row_stride(biases));
  for (const auto* info : {&x_batch, &w_batch, &s_batch, &b_batch, &lhs_shape, &rhs_shape}) {
    args.append_ptr(info);
  }
  args.append_ptr(&q);
  args.append(transpose);
  launch(encoder, "mlx_node_kquant_matmul", out, 4, args);
}

void kquant_few_dispatch(
    int mode, bool tiled, bool m16, int N, int units,
    const char*& entry, int& num_warps) {
  static constexpr const char* kEntries[6][2][2][3] = {
      {{{"mlx_node_kquant_matmul_few<0,false,4,false>",
         "mlx_node_kquant_matmul_few<0,false,8,false>",
         "mlx_node_kquant_matmul_few<0,false,16,false>"},
        {"mlx_node_kquant_matmul_few<0,false,4,true>",
         "mlx_node_kquant_matmul_few<0,false,8,true>",
         "mlx_node_kquant_matmul_few<0,false,16,true>"}},
       {{"mlx_node_kquant_matmul_few<0,true,4,false>",
         "mlx_node_kquant_matmul_few<0,true,8,false>",
         "mlx_node_kquant_matmul_few<0,true,16,false>"},
        {"mlx_node_kquant_matmul_few<0,true,4,true>",
         "mlx_node_kquant_matmul_few<0,true,8,true>",
         "mlx_node_kquant_matmul_few<0,true,16,true>"}}},
      {{{"mlx_node_kquant_matmul_few<1,false,4,false>",
         "mlx_node_kquant_matmul_few<1,false,8,false>",
         "mlx_node_kquant_matmul_few<1,false,16,false>"},
        {"mlx_node_kquant_matmul_few<1,false,4,true>",
         "mlx_node_kquant_matmul_few<1,false,8,true>",
         "mlx_node_kquant_matmul_few<1,false,16,true>"}},
       {{"mlx_node_kquant_matmul_few<1,true,4,false>",
         "mlx_node_kquant_matmul_few<1,true,8,false>",
         "mlx_node_kquant_matmul_few<1,true,16,false>"},
        {"mlx_node_kquant_matmul_few<1,true,4,true>",
         "mlx_node_kquant_matmul_few<1,true,8,true>",
         "mlx_node_kquant_matmul_few<1,true,16,true>"}}},
      {{{"mlx_node_kquant_matmul_few<2,false,4,false>",
         "mlx_node_kquant_matmul_few<2,false,8,false>",
         "mlx_node_kquant_matmul_few<2,false,16,false>"},
        {"mlx_node_kquant_matmul_few<2,false,4,true>",
         "mlx_node_kquant_matmul_few<2,false,8,true>",
         "mlx_node_kquant_matmul_few<2,false,16,true>"}},
       {{"mlx_node_kquant_matmul_few<2,true,4,false>",
         "mlx_node_kquant_matmul_few<2,true,8,false>",
         "mlx_node_kquant_matmul_few<2,true,16,false>"},
        {"mlx_node_kquant_matmul_few<2,true,4,true>",
         "mlx_node_kquant_matmul_few<2,true,8,true>",
         "mlx_node_kquant_matmul_few<2,true,16,true>"}}},
      {{{"mlx_node_kquant_matmul_few<3,false,4,false>",
         "mlx_node_kquant_matmul_few<3,false,8,false>",
         "mlx_node_kquant_matmul_few<3,false,16,false>"},
        {"mlx_node_kquant_matmul_few<3,false,4,true>",
         "mlx_node_kquant_matmul_few<3,false,8,true>",
         "mlx_node_kquant_matmul_few<3,false,16,true>"}},
       {{"mlx_node_kquant_matmul_few<3,true,4,false>",
         "mlx_node_kquant_matmul_few<3,true,8,false>",
         "mlx_node_kquant_matmul_few<3,true,16,false>"},
        {"mlx_node_kquant_matmul_few<3,true,4,true>",
         "mlx_node_kquant_matmul_few<3,true,8,true>",
         "mlx_node_kquant_matmul_few<3,true,16,true>"}}},
      {{{"mlx_node_kquant_matmul_few<4,false,4,false>",
         "mlx_node_kquant_matmul_few<4,false,8,false>",
         "mlx_node_kquant_matmul_few<4,false,16,false>"},
        {"mlx_node_kquant_matmul_few<4,false,4,true>",
         "mlx_node_kquant_matmul_few<4,false,8,true>",
         "mlx_node_kquant_matmul_few<4,false,16,true>"}},
       {{"mlx_node_kquant_matmul_few<4,true,4,false>",
         "mlx_node_kquant_matmul_few<4,true,8,false>",
         "mlx_node_kquant_matmul_few<4,true,16,false>"},
        {"mlx_node_kquant_matmul_few<4,true,4,true>",
         "mlx_node_kquant_matmul_few<4,true,8,true>",
         "mlx_node_kquant_matmul_few<4,true,16,true>"}}},
      {{{"mlx_node_kquant_matmul_few<5,false,4,false>",
         "mlx_node_kquant_matmul_few<5,false,8,false>",
         "mlx_node_kquant_matmul_few<5,false,16,false>"},
        {"mlx_node_kquant_matmul_few<5,false,4,true>",
         "mlx_node_kquant_matmul_few<5,false,8,true>",
         "mlx_node_kquant_matmul_few<5,false,16,true>"}},
       {{"mlx_node_kquant_matmul_few<5,true,4,false>",
         "mlx_node_kquant_matmul_few<5,true,8,false>",
         "mlx_node_kquant_matmul_few<5,true,16,false>"},
        {"mlx_node_kquant_matmul_few<5,true,4,true>",
         "mlx_node_kquant_matmul_few<5,true,8,true>",
         "mlx_node_kquant_matmul_few<5,true,16,true>"}}},
  };
  static constexpr int kWarps[3] = {4, 8, 16};
  int widx = 0;
  if (!tiled) {
    widx = (units >= 8 && mode != 0) ? 1 : 0;
  } else if (units < 8) {
    widx = 0;
  } else if ((units % 8 != 0) && (units % 4 == 0) && N >= 2048) {
    // Eliminate W=8 warp tail imbalance (e.g., 27B K=5120 -> units=20, K=17408 -> units=68)
    // when N >= 2048 (>= 128 CTAs) already saturates SM occupancy at W=4 with half the SMEM.
    widx = 0;
  } else {
    // 128-bit cp.async.cg double-buffered SMEM saturates DRAM at W=8 for both
    // M <= 8 and M in 9..=16 across all K-quant formats.
    widx = 1;
  }
  num_warps = kWarps[widx];
  entry = kEntries[mode][tiled ? 1 : 0][m16 ? 1 : 0][widx];
}

class KQuantFew : public UnaryPrimitive {
public:
  explicit KQuantFew(Stream stream, int mode, bool tiled)
      : UnaryPrimitive(stream), mode_(mode), tiled_(tiled) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantFew requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array biases = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    if (x.ndim() < 2) {
      throw std::invalid_argument("KQuantFew: unsupported replay shape");
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int N = w.shape(0);
    if (M64 < 1 || M64 > 16 || N <= 0 || K < 256 || K % 256 != 0) {
      throw std::invalid_argument("KQuantFew: unsupported replay shape");
    }
    const int M = static_cast<int>(M64);
    const bool m16 = M > 8;
    const int units = K / 256;
    array act(Shape{units * (m16 ? 5120 : 2560)}, uint8, nullptr, {});
    act.set_data(cu::malloc_async(act.nbytes(), encoder));
    encoder.add_temporary(act);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    // Bind only x -> act for quantize so weight tensors are not counted twice
    // in CUDA Graph bytes_in_graph_.
    encoder.set_input_array(x);
    encoder.set_output_array(act);
    auto quantize = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        m16 ? "mlx_node_kquant_quantize_few_16" : "mlx_node_kquant_quantize_few");
    cu::KernelArgs qargs;
    qargs.append(x);
    qargs.append(act);
    qargs.append<int32_t>(M);
    qargs.append<int32_t>(K);
    const int q_groups = units * (m16 ? 128 : 64);
    encoder.add_kernel_node_raw(
        quantize, dim3((q_groups + 15) / 16), dim3(128), {}, 0, qargs.args());

    const char* entry = nullptr;
    int num_warps = 4;
    kquant_few_dispatch(mode_, tiled_, m16, N, units, entry, num_warps);
    auto matmul = cu::jit_kernel(encoder.device(), kquant_few_source, entry);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_input_array(biases);
    encoder.set_input_array(act);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(act);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    encoder.add_kernel_node_raw(
        matmul, dim3((N + 15) / 16), dim3(32, num_warps), {}, 0, args.args());
  }

  DEFINE_NAME(KQuantFew)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantFew*>(&other);
    return rhs && rhs->mode_ == mode_ && rhs->tiled_ == tiled_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2 || inputs[1].ndim() != 2) {
      throw std::invalid_argument("KQuantFew: invalid inputs");
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

private:
  int mode_;
  bool tiled_;
};

// Zero-DRAM 2-stage Q6_K RowMajor Greedy Argmax LM Head (M in 1..=16, K % 256 == 0).
// Returns (argmax_ids: int32 [M], max_vals: float32 [M]) without materializing [M, V].
class KQuantQ6kLmHeadArgmax final : public Primitive {
 public:
  explicit KQuantQ6kLmHeadArgmax(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KQuantQ6kLmHeadArgmax requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array biases = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    if (x.ndim() < 2) {
      throw std::invalid_argument("KQuantQ6kLmHeadArgmax: unsupported shape");
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int V = w.shape(0);
    if (M64 < 1 || M64 > 16 || V <= 0 || K < 256 || K % 256 != 0) {
      throw std::invalid_argument("KQuantQ6kLmHeadArgmax: unsupported shape");
    }
    const int M = static_cast<int>(M64);
    const bool m16 = (M > 8);
    const int units = K / 256;

    // 1. Quantize activations x -> act (identical to KQuantFew)
    array act(Shape{units * (m16 ? 5120 : 2560)}, uint8, nullptr, {});
    act.set_data(cu::malloc_async(act.nbytes(), encoder));
    encoder.add_temporary(act);

    encoder.set_input_array(x);
    encoder.set_output_array(act);
    auto quantize = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        m16 ? "mlx_node_kquant_quantize_few_16" : "mlx_node_kquant_quantize_few");
    cu::KernelArgs qargs;
    qargs.append(x);
    qargs.append(act);
    qargs.append<int32_t>(M);
    qargs.append<int32_t>(K);
    const int q_groups = units * (m16 ? 128 : 64);
    encoder.add_kernel_node_raw(
        quantize, dim3((q_groups + 15) / 16), dim3(128), {}, 0, qargs.args());

    // 2. Stage 1 persistent Q6_K argmax (writes only M * num_ctas candidates!)
    const int num_row_tiles = (V + 15) / 16;
    const int num_ctas = std::min(num_row_tiles, 256);
    array partial_vals(Shape{M, num_ctas}, float32, nullptr, {});
    array partial_idxs(Shape{M, num_ctas}, int32, nullptr, {});
    partial_vals.set_data(cu::malloc_async(partial_vals.nbytes(), encoder));
    partial_idxs.set_data(cu::malloc_async(partial_idxs.nbytes(), encoder));
    encoder.add_temporary(partial_vals);
    encoder.add_temporary(partial_idxs);

    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_input_array(biases);
    encoder.set_input_array(act);
    encoder.set_output_array(partial_vals);
    encoder.set_output_array(partial_idxs);

    auto stage1 = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        m16 ? "mlx_node_kquant_q6k_lm_head_argmax_stage1<8, true>"
            : "mlx_node_kquant_q6k_lm_head_argmax_stage1<8, false>");
    cu::KernelArgs s1args;
    s1args.append(w);
    s1args.append(scales);
    s1args.append(biases);
    s1args.append(act);
    s1args.append(partial_vals);
    s1args.append(partial_idxs);
    s1args.append<int32_t>(M);
    s1args.append<int32_t>(V);
    s1args.append<int32_t>(K);
    encoder.add_kernel_node_raw(
        stage1, dim3(static_cast<uint32_t>(num_ctas), 1, 1),
        dim3(32, 8, 1), {}, 0, s1args.args());

    // 3. Stage 2 final reduction -> (out_ids: i32 [M], out_vals: f32 [M])
    auto& out_ids = outputs[0];
    auto& out_vals = outputs[1];
    out_ids.set_data(cu::malloc_async(out_ids.nbytes(), encoder));
    out_vals.set_data(cu::malloc_async(out_vals.nbytes(), encoder));
    encoder.set_input_array(partial_vals);
    encoder.set_input_array(partial_idxs);
    encoder.set_output_array(out_ids);
    encoder.set_output_array(out_vals);

    auto stage2 = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        "mlx_node_kquant_q6k_lm_head_argmax_stage2");
    cu::KernelArgs s2args;
    s2args.append(partial_vals);
    s2args.append(partial_idxs);
    s2args.append(out_ids);
    s2args.append(out_vals);
    s2args.append<int32_t>(num_ctas);
    encoder.add_kernel_node_raw(
        stage2, dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(256, 1, 1), {}, 0, s2args.args());
  }

  DEFINE_NAME(KQuantQ6kLmHeadArgmax)
  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const KQuantQ6kLmHeadArgmax*>(&other) != nullptr;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int K = inputs[0].shape(-1);
    const int M = (K > 0) ? static_cast<int>(inputs[0].size() / K) : 0;
    return {Shape{M}, Shape{M}};
  }
};

inline array alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

// Persistent per-(device, stream) workspace for KQuantPrefill and
// KQuantPrefillMulti. Eliminates per-GEMM cu::malloc_async churn for
// xq ([K/64, M_pad, 64] uint8), x_scales ([K/256, M_pad] f32), and
// x_qsums ([K/256, M_pad, 8] int16); generation-gated stream completion
// handler returns all buffers to MLX's buffer_cache_ once the stream goes idle.
struct KQuantPrefillWorkspace {
  static constexpr size_t kMaxInt32Size =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());

  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_xq = 0;
  size_t cap_scales = 0;
  size_t cap_qsums = 0;
  std::optional<array> xq;
  std::optional<array> x_scales;
  std::optional<array> x_qsums;

  void reset_locked() {
    xq.reset();
    x_scales.reset();
    x_qsums.reset();
    cap_xq = 0;
    cap_scales = 0;
    cap_qsums = 0;
  }

  static size_t bucket_size(
      size_t need, size_t b0, size_t b1, size_t b2, size_t b3, size_t step) {
    if (need <= b0) return b0;
    if (need <= b1) return b1;
    if (need <= b2) return b2;
    if (need <= b3) return b3;
    const size_t rounded = ((need + step - 1) / step) * step;
    return (rounded < need || rounded > kMaxInt32Size) ? kMaxInt32Size : rounded;
  }

  void ensure_locked(
      size_t need_xq, size_t need_scales, size_t need_qsums,
      cu::CommandEncoder& encoder) {
    const bool grow_xq = (!xq || need_xq > cap_xq);
    const bool grow_scales = (!x_scales || need_scales > cap_scales);
    const bool grow_qsums = (!x_qsums || need_qsums > cap_qsums);
    if (!grow_xq && !grow_scales && !grow_qsums) {
      return;
    }

    // Allocate all replacement buffers into local temporaries first so any OOM
    // leaves the existing workspace intact for subsequent requests.
    size_t next_cap_xq = cap_xq;
    size_t next_cap_scales = cap_scales;
    size_t next_cap_qsums = cap_qsums;
    std::optional<array> next_xq;
    std::optional<array> next_scales;
    std::optional<array> next_qsums;

    if (grow_xq) {
      next_cap_xq = bucket_size(
          need_xq, 4u << 20, 16u << 20, 48u << 20, 96u << 20, 16u << 20);
      next_xq =
          alloc_persistent({static_cast<int>(next_cap_xq)}, uint8, encoder);
    }
    if (grow_scales) {
      next_cap_scales = bucket_size(
          need_scales, 65536, 262144, 524288, 1048576, 262144);
      next_scales = alloc_persistent(
          {static_cast<int>(next_cap_scales)}, float32, encoder);
    }
    if (grow_qsums) {
      next_cap_qsums = bucket_size(
          need_qsums, 262144, 1048576, 2097152, 4194304, 1048576);
      next_qsums = alloc_persistent(
          {static_cast<int>(next_cap_qsums)}, int16, encoder);
    }

    // Atomically publish new buffers + capacities, then retire replaced ones
    // through encoder completion so prior enqueued kernels never see freed memory.
    std::optional<array> old_bufs[3];
    size_t n_old = 0;
    auto stage_retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow_xq) {
      stage_retire(xq);
      xq = std::move(next_xq);
      cap_xq = next_cap_xq;
    }
    if (grow_scales) {
      stage_retire(x_scales);
      x_scales = std::move(next_scales);
      cap_scales = next_cap_scales;
    }
    if (grow_qsums) {
      stage_retire(x_qsums);
      x_qsums = std::move(next_qsums);
      cap_qsums = next_cap_qsums;
    }
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }
};

KQuantPrefillWorkspace& get_kquant_prefill_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, KQuantPrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<KQuantPrefillWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(mu);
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
  uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

enum class KQuantPrefillPath {
  Bf16,
  Bf16_64x64,
  Int8_256,
  Int8Fallback,
};

inline bool is_bf16_path(KQuantPrefillPath path) {
  return path == KQuantPrefillPath::Bf16 ||
      path == KQuantPrefillPath::Bf16_64x64;
}

struct KQuantPrefillDispatch {
  KQuantPrefillPath path = KQuantPrefillPath::Int8Fallback;
  CUfunction fn = nullptr;
  CUfunction reduce_fn = nullptr;
  int smem_bytes = 0;
  int split_k = 1;
};

int kquant_sm_count(int cuda_dev) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(cuda_dev); it != cache.end()) {
    return it->second;
  }
  int val = 0;
  if (cuDeviceGetAttribute(
          &val, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cuda_dev) !=
          CUDA_SUCCESS ||
      val <= 0) {
    val = 1;
  }
  cache.emplace(cuda_dev, val);
  return val;
}

int kquant_max_optin_smem(int cuda_dev) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(cuda_dev); it != cache.end()) {
    return it->second;
  }
  int val = 0;
  if (cuDeviceGetAttribute(
          &val, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
          cuda_dev) != CUDA_SUCCESS ||
      val < 0) {
    val = 0;
  }
  cache.emplace(cuda_dev, val);
  return val;
}

bool kquant_configure_kernel(
    CUfunction fn, int dyn_smem_bytes, int carveout_pct) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> configured;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = configured.find(fn);
      it != configured.end() && it->second >= dyn_smem_bytes) {
    return true;
  }
  if (dyn_smem_bytes > 0) {
    if (cuFuncSetAttribute(
            fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            dyn_smem_bytes) != CUDA_SUCCESS) {
      return false;
    }
  }
  if (carveout_pct >= 0) {
    cuFuncSetAttribute(
        fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  }
  configured[fn] = dyn_smem_bytes;
  return true;
}

int kquant_bf16_smem_bytes(int mode) {
  // Exact DynSmem size in mlx_node_kquant_prefill_t64_bf16<mode>:
  // mode 0,3: 47104 B, mode 1: 48640 B, mode 2: 50176 B.
  const int bits = (mode == 1) ? 5 : ((mode == 2) ? 6 : 4);
  return 24576 + 3 * 2 * (16 * bits) * 16 + 16384;
}

int kquant_int8_256_smem_bytes(int mode) {
  // Exact DynSmem size in mlx_node_kquant_prefill_t64_int8_256<mode>:
  // mode 0 (Q4_K): 94464 B, mode 1 (Q5_K): 97536 B, mode 3 (IQ4_XS): 85056 B.
  const int bits = (mode == 1) ? 5 : 4;
  const bool has_min = (mode == 0 || mode == 1);
  return 49152 + 16384 + 3 * 2 * 2 * (16 * bits) * 16 + 2048 + 2048 + 1024 +
      (has_min ? (1024 + 4096 + 4096 + 256) : 64) + 1024 + 1024;
}

KQuantPrefillDispatch resolve_kquant_prefill_dispatch(
    cu::CommandEncoder& encoder, int mode, int M, int N, int K) {
  static constexpr const char* kPrefillFallbackEntries[6] = {
      "mlx_node_kquant_prefill_t64<0>",
      "mlx_node_kquant_prefill_t64<1>",
      "mlx_node_kquant_prefill_t64<2>",
      "mlx_node_kquant_prefill_t64<3>",
      "mlx_node_kquant_prefill_t64<4>",
      "mlx_node_kquant_prefill_t64<5>",
  };
  static constexpr const char* kPrefillBf16Entries[4] = {
      "mlx_node_kquant_prefill_t64_bf16<0>",
      "mlx_node_kquant_prefill_t64_bf16<1>",
      "mlx_node_kquant_prefill_t64_bf16<2>",
      "mlx_node_kquant_prefill_t64_bf16<3>",
  };
  static constexpr const char* kPrefillBf16_64x64Entries[4][2] = {
      {"mlx_node_kquant_prefill_t64_bf16_64x64<0, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<0, true>"},
      {"mlx_node_kquant_prefill_t64_bf16_64x64<1, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<1, true>"},
      {"mlx_node_kquant_prefill_t64_bf16_64x64<2, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<2, true>"},
      {"mlx_node_kquant_prefill_t64_bf16_64x64<3, false>",
       "mlx_node_kquant_prefill_t64_bf16_64x64<3, true>"},
  };
  // Q6_K (mode == 2) is intentionally nullptr here and always routes to
  // `mlx_node_kquant_prefill_t64_bf16<2>` (or `bf16_64x64<2>`): Q6_K uses
  // 16-element sub-groups (`sc[16]` per 256-elem superblock), so a single
  // `mma.m16n8k32.s8` (which reduces k=0..31 into one int32) cannot apply
  // distinct sub-scales `sc[2*s]` (k=0..15) and `sc[2*s+1]` (k=16..31) without
  // losing precision. Splitting to `mma.m16n8k16.s8` halves MACs/inst to BF16
  // parity (2048 MACs/inst) while doubling per-MMA I2F+FFMA rescaling overhead
  // and adding INT8 activation quantization error/launch cost, whereas
  // `t64_bf16<2>` applies exact per-16-elem scales in BF16 SMEM unpack at 2
  // CTAs/SM with 0 spills and full BF16 activation precision.
  static constexpr const char* kPrefillInt8_256Entries[4] = {
      "mlx_node_kquant_prefill_t64_int8_256<0>",
      "mlx_node_kquant_prefill_t64_int8_256<1>",
      nullptr,
      "mlx_node_kquant_prefill_t64_int8_256<3>",
  };

  const int sm_major = encoder.device().compute_capability_major();
  if (sm_major >= 8 && mode >= 0 && mode <= 3) {
    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = kquant_sm_count(cuda_dev);
    const int64_t ctas_128 =
        static_cast<int64_t>((M + 127) / 128) *
        static_cast<int64_t>(((N / 64) + 1) / 2);
    if (M <= 64 || ctas_128 < sm_count) {
      const int64_t ctas_64 =
          static_cast<int64_t>((M + 63) / 64) * static_cast<int64_t>(N / 64);
      const int units = K / 256;
      int split_k = 1;
      if (ctas_64 > 0 && ctas_64 < sm_count && units >= 2) {
        const int64_t target = (sm_count + ctas_64 - 1) / ctas_64;
        split_k = static_cast<int>(
            std::min<int64_t>({target, 8, static_cast<int64_t>(units)}));
        const uint64_t out_elems =
            static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        constexpr uint64_t kMaxPartialBytes = 64ull << 20; // 64 MiB cap
        while (split_k > 1 &&
               static_cast<uint64_t>(split_k) * out_elems * 4ull >
                   kMaxPartialBytes) {
          --split_k;
        }
      }
      CUfunction fn = cu::jit_kernel(
          encoder.device(),
          kquant_prefill_source,
          kPrefillBf16_64x64Entries[mode][split_k > 1 ? 1 : 0]);
      CUfunction reduce_fn = nullptr;
      if (split_k > 1) {
        reduce_fn = cu::jit_kernel(
            encoder.device(),
            kquant_prefill_source,
            "kquant_splitk_reduce_f32_to_bf16");
      }
      return {KQuantPrefillPath::Bf16_64x64, fn, reduce_fn, 0, split_k};
    }

    const int max_optin = kquant_max_optin_smem(cuda_dev);
    if (mode == 2 || M < 256) {
      const int smem = kquant_bf16_smem_bytes(mode);
      if (max_optin >= smem) {
        CUfunction fn = cu::jit_kernel(
            encoder.device(), kquant_prefill_source, kPrefillBf16Entries[mode]);
        if (kquant_configure_kernel(fn, smem, 100)) {
          return {KQuantPrefillPath::Bf16, fn, nullptr, smem, 1};
        }
      }
    } else if (kPrefillInt8_256Entries[mode] != nullptr) {
      const int smem = kquant_int8_256_smem_bytes(mode);
      if (max_optin >= smem) {
        CUfunction fn = cu::jit_kernel(
            encoder.device(), kquant_prefill_source,
            kPrefillInt8_256Entries[mode]);
        if (kquant_configure_kernel(fn, smem, 100)) {
          return {KQuantPrefillPath::Int8_256, fn, nullptr, smem, 1};
        }
      }
    }
  }
  CUfunction fn = cu::jit_kernel(
      encoder.device(), kquant_prefill_source, kPrefillFallbackEntries[mode]);
  return {KQuantPrefillPath::Int8Fallback, fn, nullptr, 0, 1};
}

void launch_kquant_bf16_prefill(
    cu::CommandEncoder& encoder,
    const KQuantPrefillDispatch& disp,
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    array& out,
    int M,
    int N,
    int K) {
  if (disp.path == KQuantPrefillPath::Bf16_64x64) {
    const uint32_t num_tiles = static_cast<uint32_t>(
        static_cast<int64_t>((M + 63) / 64) * static_cast<int64_t>(N / 64));
    if (disp.split_k <= 1) {
      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      encoder.set_input_array(biases);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(x);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      args.append<int32_t>(1);
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles, 1, 1), dim3(128), {}, 0, args.args());
      return;
    }

    array partials(Shape{disp.split_k, M, N}, float32, nullptr, {});
    partials.set_data(cu::malloc_async(partials.nbytes(), encoder));
    encoder.add_temporary(partials);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_input_array(biases);
    encoder.set_output_array(partials);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(x);
    args.append(partials);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<int32_t>(disp.split_k);
    encoder.add_kernel_node_raw(
        disp.fn,
        dim3(num_tiles, static_cast<uint32_t>(disp.split_k), 1),
        dim3(128),
        {},
        0,
        args.args());

    encoder.set_input_array(partials);
    encoder.set_output_array(out);
    const uint64_t total_elems =
        static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const uint32_t total_f4 = static_cast<uint32_t>(total_elems >> 2);
    cu::KernelArgs rargs;
    rargs.append(partials);
    rargs.append(out);
    rargs.append<uint64_t>(total_elems);
    rargs.append<int32_t>(disp.split_k);
    encoder.add_kernel_node_raw(
        disp.reduce_fn, dim3((total_f4 + 255u) / 256u), dim3(256), {}, 0,
        rargs.args());
    return;
  }

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  encoder.set_input_array(biases);
  encoder.set_output_array(out);
  cu::KernelArgs args;
  args.append(w);
  args.append(scales);
  args.append(biases);
  args.append(x);
  args.append(out);
  args.append<int32_t>(M);
  args.append<int32_t>(N);
  args.append<int32_t>(K);
  const uint32_t num_tiles = static_cast<uint32_t>(
      static_cast<int64_t>((M + 127) / 128) *
      static_cast<int64_t>(((N / 64) + 1) / 2));
  encoder.add_kernel_node_raw(
      disp.fn, dim3(num_tiles), dim3(256), {},
      static_cast<uint32_t>(disp.smem_bytes), args.args());
}

class KQuantPrefill : public UnaryPrimitive {
public:
  explicit KQuantPrefill(Stream stream, int mode)
      : UnaryPrimitive(stream), mode_(mode) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("KQuantPrefill requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    int M = 0;
    int K = 0;
    int N = 0;
    if (inputs.size() != 4 ||
        !validate_kquant_prefill_x(inputs[0], M, K) ||
        !validate_kquant_prefill_proj(
            mode_, K, inputs[1], inputs[2], inputs[3], N) ||
        out.dtype() != bfloat16 ||
        out.size() != static_cast<size_t>(M) * static_cast<size_t>(N)) {
      throw std::invalid_argument("KQuantPrefill: unsupported replay shape");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const auto disp = resolve_kquant_prefill_dispatch(encoder, mode_, M, N, K);

    const int M_pad = ((M + 127) / 128) * 128;
    const uint64_t need_xq64 =
        static_cast<uint64_t>(M_pad) * static_cast<uint64_t>(K);
    CUfunction quantize_fn = nullptr;
    if (!is_bf16_path(disp.path)) {
      if (need_xq64 > KQuantPrefillWorkspace::kMaxInt32Size) {
        throw std::invalid_argument("KQuantPrefill: workspace size exceeds int32");
      }
      quantize_fn = cu::jit_kernel(
          encoder.device(), kquant_prefill_source,
          "mlx_node_kquant_quantize_prefill");
    }

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array biases = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (is_bf16_path(disp.path)) {
      launch_kquant_bf16_prefill(encoder, disp, x, w, scales, biases, out, M, N, K);
      return;
    }

    const int units = K / 256;
    const int64_t total_groups = static_cast<int64_t>(M_pad) * units;

    const size_t need_xq = static_cast<size_t>(need_xq64);
    const size_t need_scales =
        static_cast<size_t>(units) * static_cast<size_t>(M_pad);
    const size_t need_qsums = need_scales * 8;
    auto& ws = get_kquant_prefill_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> xq_ref, x_scales_ref, x_qsums_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(need_xq, need_scales, need_qsums, encoder);
      my_gen = ++ws.use_gen;
      xq_ref = *ws.xq;
      x_scales_ref = *ws.x_scales;
      x_qsums_ref = *ws.x_qsums;
    }
    const array& xq = *xq_ref;
    const array& x_scales = *x_scales_ref;
    const array& x_qsums = *x_qsums_ref;
    encoder.add_temporary(xq);
    encoder.add_temporary(x_scales);
    encoder.add_temporary(x_qsums);
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });

    encoder.set_input_array(x);
    encoder.set_output_array(xq);
    encoder.set_output_array(x_scales);
    encoder.set_output_array(x_qsums);
    cu::KernelArgs qargs;
    qargs.append(x);
    qargs.append(xq);
    qargs.append(x_scales);
    qargs.append(x_qsums);
    qargs.append<int32_t>(M);
    qargs.append<int32_t>(M_pad);
    qargs.append<int32_t>(K);
    const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
    encoder.add_kernel_node_raw(
        quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());

    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_input_array(biases);
    encoder.set_input_array(xq);
    encoder.set_input_array(x_scales);
    encoder.set_input_array(x_qsums);
    encoder.set_output_array(out);
    // Mark persistent workspace buffers as outputs of the GEMM so CUDA Graph
    // dependency tracking enforces strict happens-before before reuse.
    encoder.set_output_array(xq);
    encoder.set_output_array(x_scales);
    encoder.set_output_array(x_qsums);
    cu::KernelArgs args;
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(xq);
    args.append(x_scales);
    args.append(x_qsums);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(M_pad);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    if (disp.path == KQuantPrefillPath::Int8_256) {
      const uint32_t num_tiles = static_cast<uint32_t>(
          static_cast<int64_t>((M_pad + 255) / 256) *
          static_cast<int64_t>(((N / 64) + 1) / 2));
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles), dim3(256), {},
          static_cast<uint32_t>(disp.smem_bytes), args.args());
    } else {
      const uint32_t num_tiles = static_cast<uint32_t>(
          static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(N / 64));
      encoder.add_kernel_node_raw(
          disp.fn, dim3(num_tiles), dim3(256), {}, 0, args.args());
    }
  }

  DEFINE_NAME(KQuantPrefill)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantPrefill*>(&other);
    return rhs && rhs->mode_ == mode_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4 || inputs[0].ndim() < 2 || inputs[1].ndim() != 2) {
      throw std::invalid_argument("KQuantPrefill: invalid inputs");
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

private:
  int mode_;
};

class KQuantFewMulti : public Primitive {
public:
  KQuantFewMulti(Stream stream, std::vector<int> modes, std::vector<bool> tiled)
      : Primitive(stream), modes_(std::move(modes)), tiled_(std::move(tiled)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KQuantFewMulti requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const size_t count = modes_.size();
    array x = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    if (x.ndim() < 2) {
      throw std::invalid_argument("KQuantFewMulti: unsupported replay shape");
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    if (M64 < 1 || M64 > 16 || K < 256 || K % 256 != 0) {
      throw std::invalid_argument("KQuantFewMulti: unsupported replay shape");
    }
    const int M = static_cast<int>(M64);
    const bool m16 = M > 8;
    const int units = K / 256;
    array act(Shape{units * (m16 ? 5120 : 2560)}, uint8, nullptr, {});
    act.set_data(cu::malloc_async(act.nbytes(), encoder));
    encoder.add_temporary(act);

    encoder.set_input_array(x);
    encoder.set_output_array(act);
    auto quantize = cu::jit_kernel(
        encoder.device(), kquant_few_source,
        m16 ? "mlx_node_kquant_quantize_few_16" : "mlx_node_kquant_quantize_few");
    cu::KernelArgs qargs;
    qargs.append(x);
    qargs.append(act);
    qargs.append<int32_t>(M);
    qargs.append<int32_t>(K);
    const int q_groups = units * (m16 ? 128 : 64);
    encoder.add_kernel_node_raw(
        quantize, dim3((q_groups + 15) / 16), dim3(128), {}, 0, qargs.args());

    for (size_t p = 0; p < count; ++p) {
      array w = cu::ensure_row_contiguous_aligned<16>(inputs[1 + p * 3], stream(), encoder);
      array scales = cu::ensure_row_contiguous_aligned<16>(inputs[2 + p * 3], stream(), encoder);
      array biases = cu::ensure_row_contiguous_aligned<4>(inputs[3 + p * 3], stream(), encoder);
      const int N = w.shape(0);
      auto& out = outputs[p];
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      const char* entry = nullptr;
      int num_warps = 4;
      kquant_few_dispatch(modes_[p], tiled_[p], m16, N, units, entry, num_warps);
      auto matmul = cu::jit_kernel(encoder.device(), kquant_few_source, entry);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      encoder.set_input_array(biases);
      encoder.set_input_array(act);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(w);
      args.append(scales);
      args.append(biases);
      args.append(act);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          matmul, dim3((N + 15) / 16), dim3(32, num_warps), {}, 0, args.args());
    }
  }

  DEFINE_NAME(KQuantFewMulti)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantFewMulti*>(&other);
    return rhs && rhs->modes_ == modes_ && rhs->tiled_ == tiled_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 1 + modes_.size() * 3 || inputs[0].ndim() < 2) {
      throw std::invalid_argument("KQuantFewMulti: invalid inputs");
    }
    std::vector<Shape> shapes;
    shapes.reserve(modes_.size());
    for (size_t p = 0; p < modes_.size(); ++p) {
      if (inputs[1 + p * 3].ndim() != 2) {
        throw std::invalid_argument("KQuantFewMulti: invalid weight rank");
      }
      auto shape = inputs[0].shape();
      shape.back() = inputs[1 + p * 3].shape(0);
      shapes.push_back(std::move(shape));
    }
    return shapes;
  }

private:
  std::vector<int> modes_;
  std::vector<bool> tiled_;
};

class KQuantPrefillMulti : public Primitive {
public:
  KQuantPrefillMulti(Stream stream, std::vector<int> modes)
      : Primitive(stream), modes_(std::move(modes)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KQuantPrefillMulti requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    const size_t count = modes_.size();
    int M = 0;
    int K = 0;
    if (inputs.size() != 1 + count * 3 || outputs.size() != count ||
        !validate_kquant_prefill_x(inputs[0], M, K)) {
      throw std::invalid_argument("KQuantPrefillMulti: unsupported replay shape");
    }

    std::vector<int> proj_Ns;
    proj_Ns.reserve(count);
    for (size_t p = 0; p < count; ++p) {
      int N = 0;
      if (!validate_kquant_prefill_proj(
              modes_[p], K, inputs[1 + p * 3], inputs[2 + p * 3],
              inputs[3 + p * 3], N) ||
          outputs[p].dtype() != bfloat16 ||
          outputs[p].size() !=
              static_cast<size_t>(M) * static_cast<size_t>(N)) {
        throw std::invalid_argument(
            "KQuantPrefillMulti: unsupported replay projection shape");
      }
      proj_Ns.push_back(N);
    }

    auto& encoder = cu::get_command_encoder(stream());
    std::vector<KQuantPrefillDispatch> dispatches;
    dispatches.reserve(count);
    bool any_int8 = false;
    for (size_t p = 0; p < count; ++p) {
      const auto disp =
          resolve_kquant_prefill_dispatch(encoder, modes_[p], M, proj_Ns[p], K);
      if (!is_bf16_path(disp.path)) {
        any_int8 = true;
      }
      dispatches.push_back(disp);
    }

    const int M_pad = ((M + 127) / 128) * 128;
    const uint64_t need_xq64 =
        static_cast<uint64_t>(M_pad) * static_cast<uint64_t>(K);
    CUfunction quantize_fn = nullptr;
    if (any_int8) {
      if (need_xq64 > KQuantPrefillWorkspace::kMaxInt32Size) {
        throw std::invalid_argument(
            "KQuantPrefillMulti: workspace size exceeds int32");
      }
      quantize_fn = cu::jit_kernel(
          encoder.device(), kquant_prefill_source,
          "mlx_node_kquant_quantize_prefill");
    }

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    std::optional<array> xq_ref, x_scales_ref, x_qsums_ref;
    if (any_int8) {
      const int units = K / 256;
      const int64_t total_groups = static_cast<int64_t>(M_pad) * units;

      const size_t need_xq = static_cast<size_t>(need_xq64);
      const size_t need_scales =
          static_cast<size_t>(units) * static_cast<size_t>(M_pad);
      const size_t need_qsums = need_scales * 8;
      auto& ws = get_kquant_prefill_workspace(
          encoder.device().cuda_device(), stream().index);
      uint64_t my_gen = 0;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_locked(need_xq, need_scales, need_qsums, encoder);
        my_gen = ++ws.use_gen;
        xq_ref = *ws.xq;
        x_scales_ref = *ws.x_scales;
        x_qsums_ref = *ws.x_qsums;
      }
      const array& xq = *xq_ref;
      const array& x_scales = *x_scales_ref;
      const array& x_qsums = *x_qsums_ref;
      encoder.add_temporary(xq);
      encoder.add_temporary(x_scales);
      encoder.add_temporary(x_qsums);
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen) {
          ws.reset_locked();
        }
      });

      encoder.set_input_array(x);
      encoder.set_output_array(xq);
      encoder.set_output_array(x_scales);
      encoder.set_output_array(x_qsums);
      cu::KernelArgs qargs;
      qargs.append(x);
      qargs.append(xq);
      qargs.append(x_scales);
      qargs.append(x_qsums);
      qargs.append<int32_t>(M);
      qargs.append<int32_t>(M_pad);
      qargs.append<int32_t>(K);
      const uint32_t q_grid = static_cast<uint32_t>((total_groups + 7) / 8);
      encoder.add_kernel_node_raw(
          quantize_fn, dim3(q_grid), dim3(256), {}, 0, qargs.args());
    }

    for (size_t p = 0; p < count; ++p) {
      array w = cu::ensure_row_contiguous_aligned<16>(
          inputs[1 + p * 3], stream(), encoder);
      array scales = cu::ensure_row_contiguous_aligned<16>(
          inputs[2 + p * 3], stream(), encoder);
      array biases = cu::ensure_row_contiguous_aligned<4>(
          inputs[3 + p * 3], stream(), encoder);
      const int N = w.shape(0);
      auto& out = outputs[p];
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      const auto& disp = dispatches[p];
      if (is_bf16_path(disp.path)) {
        launch_kquant_bf16_prefill(
            encoder, disp, x, w, scales, biases, out, M, N, K);
      } else {
        const array& xq = *xq_ref;
        const array& x_scales = *x_scales_ref;
        const array& x_qsums = *x_qsums_ref;
        encoder.set_input_array(w);
        encoder.set_input_array(scales);
        encoder.set_input_array(biases);
        encoder.set_input_array(xq);
        encoder.set_input_array(x_scales);
        encoder.set_input_array(x_qsums);
        encoder.set_output_array(out);
        // Mark persistent workspace buffers as outputs of each GEMM so CUDA Graph
        // dependency tracking enforces strict happens-before before reuse.
        encoder.set_output_array(xq);
        encoder.set_output_array(x_scales);
        encoder.set_output_array(x_qsums);
        cu::KernelArgs args;
        args.append(w);
        args.append(scales);
        args.append(biases);
        args.append(xq);
        args.append(x_scales);
        args.append(x_qsums);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(M_pad);
        args.append<int32_t>(N);
        args.append<int32_t>(K);
        if (disp.path == KQuantPrefillPath::Int8_256) {
          const uint32_t num_tiles = static_cast<uint32_t>(
              static_cast<int64_t>((M_pad + 255) / 256) *
              static_cast<int64_t>(((N / 64) + 1) / 2));
          encoder.add_kernel_node_raw(
              disp.fn, dim3(num_tiles), dim3(256), {},
              static_cast<uint32_t>(disp.smem_bytes), args.args());
        } else {
          const uint32_t num_tiles = static_cast<uint32_t>(
              static_cast<int64_t>(M_pad / 128) * static_cast<int64_t>(N / 64));
          encoder.add_kernel_node_raw(
              disp.fn, dim3(num_tiles), dim3(256), {}, 0, args.args());
        }
      }
    }
  }

  DEFINE_NAME(KQuantPrefillMulti)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KQuantPrefillMulti*>(&other);
    return rhs && rhs->modes_ == modes_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 1 + modes_.size() * 3 || inputs[0].ndim() < 2) {
      throw std::invalid_argument("KQuantPrefillMulti: invalid inputs");
    }
    std::vector<Shape> shapes;
    shapes.reserve(modes_.size());
    for (size_t p = 0; p < modes_.size(); ++p) {
      if (inputs[1 + p * 3].ndim() != 2) {
        throw std::invalid_argument("KQuantPrefillMulti: invalid weight rank");
      }
      auto shape = inputs[0].shape();
      shape.back() = inputs[1 + p * 3].shape(0);
      shapes.push_back(std::move(shape));
    }
    return shapes;
  }

private:
  std::vector<int> modes_;
};

} // namespace

void KQuantMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  matmul_cuda(inputs, out, stream(), mode_, layout_, transpose_);
}

void KQuantGatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  matmul_cuda(inputs, out, stream(), mode_, Layout::RowMajor, transpose_);
}

void KQuantDequantize::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& encoder = cu::get_command_encoder(stream());
  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  if (out.size() == 0) {
    return;
  }
  const auto q = quant_info(mode_, Layout::RowMajor);
  const auto w = packed_rows(inputs[0], stream(), encoder);
  const auto scales = packed_rows(inputs[1], stream(), encoder);
  const auto biases = packed_rows(inputs[2], stream(), encoder);
  const auto w_rows = shape_info(w, 1);
  const auto s_rows = shape_info(scales, 1);
  const auto b_rows = shape_info(biases, 1);
  cu::KernelArgs args;
  for (const auto& input : {w, scales, biases}) {
    encoder.set_input_array(input);
    args.append(input);
  }
  encoder.set_output_array(out);
  args.append(out);
  args.append<int64_t>(out.size());
  args.append<int32_t>(out.shape(-1));
  args.append_ptr(&w_rows);
  args.append_ptr(&s_rows);
  args.append_ptr(&b_rows);
  args.append_ptr(&q);
  launch(encoder, "mlx_node_kquant_dequantize", out, 128, args);
}

} // namespace mlx::core::kquant

extern "C" mlx_array* mlx_kquant_few(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  try {
    using namespace mlx::core;
    if (!x_handle || !w_handle || !scales_handle || !biases_handle || !mode_c ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    const auto parsed = kquant::parse_mode_layout(mode_c);
    if (!parsed) {
      return nullptr;
    }
    const int mode = [&] {
      switch (parsed->mode) {
        case kquant::Mode::Q4K: return 0;
        case kquant::Mode::Q5K: return 1;
        case kquant::Mode::Q6K: return 2;
        case kquant::Mode::IQ4XS: return 3;
        case kquant::Mode::Q3K: return 4;
        case kquant::Mode::IQ4NL: return 5;
        default: return -1;
      }
    }();
    if (mode < 0 || cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const bool tiled = parsed->layout == kquant::Layout::Tiled64;
    std::vector<array> inputs = {
        *reinterpret_cast<array*>(x_handle), *reinterpret_cast<array*>(w_handle),
        *reinterpret_cast<array*>(scales_handle),
        *reinterpret_cast<array*>(biases_handle)};
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& scales = inputs[2];
    const auto& biases = inputs[3];
    if (x.dtype() != bfloat16 || x.ndim() < 2) {
      return nullptr;
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
    const int scale_cols = (mode == 3 || mode == 5) ? K / 32 : K / 16;
    const int bias_cols = mode == 5 ? K / 32 : ((mode == 0 || mode == 1) ? K / 128 : K / 256);
    const Dtype scale_dtype = (mode == 0 || mode == 1) ? uint8 : int8;
    if (M64 < 1 || M64 > 16 || K < 256 || K % 256 != 0 ||
        w.ndim() != 2 || w.shape(0) <= 0 || w.dtype() != uint32 ||
        w.shape(1) != K * bits / 32 ||
        scales.ndim() != 2 || scales.dtype() != scale_dtype ||
        scales.shape(0) != w.shape(0) || scales.shape(1) != scale_cols ||
        biases.ndim() != 2 || biases.dtype() != float16 ||
        biases.shape(0) != w.shape(0) || biases.shape(1) != bias_cols ||
        (tiled && w.shape(0) % 64 != 0)) {
      return nullptr;
    }
    auto shape = x.shape();
    shape.back() = w.shape(0);
    auto result = array(
        std::move(shape), bfloat16,
        std::make_shared<kquant::KQuantFew>(
            default_stream(Device::gpu), mode, tiled),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_few error: " << e.what() << std::endl;
  }
  return nullptr;
}

extern "C" mlx_array* mlx_kquant_prefill(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  try {
    using namespace mlx::core;
    if (!x_handle || !w_handle || !scales_handle || !biases_handle || !mode_c ||
        default_device() != Device::gpu) {
      return nullptr;
    }
    const auto parsed = kquant::parse_mode_layout(mode_c);
    if (!parsed || parsed->layout != kquant::Layout::Tiled64) {
      return nullptr;
    }
    const int mode = [&] {
      switch (parsed->mode) {
        case kquant::Mode::Q4K: return 0;
        case kquant::Mode::Q5K: return 1;
        case kquant::Mode::Q6K: return 2;
        case kquant::Mode::IQ4XS: return 3;
        case kquant::Mode::Q3K: return 4;
        case kquant::Mode::IQ4NL: return 5;
        default: return -1;
      }
    }();
    if (mode < 0 || cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    std::vector<array> inputs = {
        *reinterpret_cast<array*>(x_handle), *reinterpret_cast<array*>(w_handle),
        *reinterpret_cast<array*>(scales_handle),
        *reinterpret_cast<array*>(biases_handle)};
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& scales = inputs[2];
    const auto& biases = inputs[3];
    int M = 0;
    int K = 0;
    int N = 0;
    if (!kquant::validate_kquant_prefill_x(x, M, K) ||
        !kquant::validate_kquant_prefill_proj(mode, K, w, scales, biases, N)) {
      return nullptr;
    }
    auto shape = x.shape();
    shape.back() = w.shape(0);
    auto result = array(
        std::move(shape), bfloat16,
        std::make_shared<kquant::KQuantPrefill>(
            default_stream(Device::gpu), mode),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_prefill error: " << e.what() << std::endl;
  }
  return nullptr;
}

extern "C" bool mlx_kquant_few_multi(
    mlx_array* x_handle,
    uint32_t count,
    mlx_array* const* weights,
    mlx_array* const* scales_arr,
    mlx_array* const* biases_arr,
    const char* const* modes_c,
    mlx_array** out_handles) {
  if (out_handles) {
    for (uint32_t i = 0; i < count; ++i) out_handles[i] = nullptr;
  }
  try {
    using namespace mlx::core;
    if (!x_handle || count < 2 || count > 4 || !weights || !scales_arr ||
        !biases_arr || !modes_c || !out_handles ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_handle);
    if (x.dtype() != bfloat16 || x.ndim() < 2) {
      return false;
    }
    const int K = x.shape(-1);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    if (M64 < 1 || M64 > 16 || K < 512 || K % 256 != 0) {
      return false;
    }
    std::vector<array> inputs;
    inputs.reserve(1 + count * 3);
    inputs.push_back(x);
    std::vector<int> modes;
    std::vector<bool> tiled_flags;
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    modes.reserve(count);
    tiled_flags.reserve(count);
    shapes.reserve(count);
    dtypes.reserve(count);
    for (uint32_t p = 0; p < count; ++p) {
      if (!weights[p] || !scales_arr[p] || !biases_arr[p] || !modes_c[p]) {
        return false;
      }
      const auto parsed = kquant::parse_mode_layout(modes_c[p]);
      if (!parsed) return false;
      const int mode = [&] {
        switch (parsed->mode) {
          case kquant::Mode::Q4K: return 0;
          case kquant::Mode::Q5K: return 1;
          case kquant::Mode::Q6K: return 2;
          case kquant::Mode::IQ4XS: return 3;
          case kquant::Mode::Q3K: return 4;
          case kquant::Mode::IQ4NL: return 5;
          default: return -1;
        }
      }();
      if (mode < 0) return false;
      const bool tiled = parsed->layout == kquant::Layout::Tiled64;
      const auto& w = *reinterpret_cast<array*>(weights[p]);
      const auto& sc = *reinterpret_cast<array*>(scales_arr[p]);
      const auto& bi = *reinterpret_cast<array*>(biases_arr[p]);
      const int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
      const int scale_cols = (mode == 3 || mode == 5) ? K / 32 : K / 16;
      const int bias_cols = mode == 5 ? K / 32 : ((mode == 0 || mode == 1) ? K / 128 : K / 256);
      const Dtype scale_dtype = (mode == 0 || mode == 1) ? uint8 : int8;
      if (w.ndim() != 2 || w.shape(0) <= 0 || w.dtype() != uint32 ||
          w.shape(1) != K * bits / 32 ||
          sc.ndim() != 2 || sc.dtype() != scale_dtype ||
          sc.shape(0) != w.shape(0) || sc.shape(1) != scale_cols ||
          bi.ndim() != 2 || bi.dtype() != float16 ||
          bi.shape(0) != w.shape(0) || bi.shape(1) != bias_cols ||
          (tiled && w.shape(0) % 64 != 0)) {
        return false;
      }
      inputs.push_back(w);
      inputs.push_back(sc);
      inputs.push_back(bi);
      modes.push_back(mode);
      tiled_flags.push_back(tiled);
      auto shape = x.shape();
      shape.back() = w.shape(0);
      shapes.push_back(std::move(shape));
      dtypes.push_back(bfloat16);
    }
    auto outs = array::make_arrays(
        std::move(shapes), std::move(dtypes),
        std::make_shared<kquant::KQuantFewMulti>(
            default_stream(Device::gpu), std::move(modes), std::move(tiled_flags)),
        std::move(inputs));
    for (uint32_t p = 0; p < count; ++p) {
      out_handles[p] = reinterpret_cast<mlx_array*>(new array(std::move(outs[p])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_few_multi error: " << e.what() << std::endl;
  }
  return false;
}

extern "C" bool mlx_kquant_prefill_multi(
    mlx_array* x_handle,
    uint32_t count,
    mlx_array* const* weights,
    mlx_array* const* scales_arr,
    mlx_array* const* biases_arr,
    const char* const* modes_c,
    mlx_array** out_handles) {
  if (out_handles) {
    for (uint32_t i = 0; i < count; ++i) out_handles[i] = nullptr;
  }
  try {
    using namespace mlx::core;
    if (!x_handle || count < 2 || count > 4 || !weights || !scales_arr ||
        !biases_arr || !modes_c || !out_handles ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_handle);
    int M = 0;
    int K = 0;
    if (!kquant::validate_kquant_prefill_x(x, M, K)) {
      return false;
    }
    std::vector<array> inputs;
    inputs.reserve(1 + count * 3);
    inputs.push_back(x);
    std::vector<int> modes;
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    modes.reserve(count);
    shapes.reserve(count);
    dtypes.reserve(count);
    for (uint32_t p = 0; p < count; ++p) {
      if (!weights[p] || !scales_arr[p] || !biases_arr[p] || !modes_c[p]) {
        return false;
      }
      const auto parsed = kquant::parse_mode_layout(modes_c[p]);
      if (!parsed || parsed->layout != kquant::Layout::Tiled64) return false;
      const int mode = [&] {
        switch (parsed->mode) {
          case kquant::Mode::Q4K: return 0;
          case kquant::Mode::Q5K: return 1;
          case kquant::Mode::Q6K: return 2;
          case kquant::Mode::IQ4XS: return 3;
          case kquant::Mode::Q3K: return 4;
          case kquant::Mode::IQ4NL: return 5;
          default: return -1;
        }
      }();
      if (mode < 0) return false;
      const auto& w = *reinterpret_cast<array*>(weights[p]);
      const auto& sc = *reinterpret_cast<array*>(scales_arr[p]);
      const auto& bi = *reinterpret_cast<array*>(biases_arr[p]);
      int N = 0;
      if (!kquant::validate_kquant_prefill_proj(mode, K, w, sc, bi, N)) {
        return false;
      }
      inputs.push_back(w);
      inputs.push_back(sc);
      inputs.push_back(bi);
      modes.push_back(mode);
      auto shape = x.shape();
      shape.back() = w.shape(0);
      shapes.push_back(std::move(shape));
      dtypes.push_back(bfloat16);
    }
    auto outs = array::make_arrays(
        std::move(shapes), std::move(dtypes),
        std::make_shared<kquant::KQuantPrefillMulti>(
            default_stream(Device::gpu), std::move(modes)),
        std::move(inputs));
    for (uint32_t p = 0; p < count; ++p) {
      out_handles[p] = reinterpret_cast<mlx_array*>(new array(std::move(outs[p])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_prefill_multi error: " << e.what() << std::endl;
  }
  return false;
}

extern "C" bool mlx_kquant_q6k_lm_head_argmax_cuda(
    mlx_array* x_h,
    mlx_array* w_h,
    mlx_array* s_h,
    mlx_array* d_h,
    mlx_array** out_ids,
    mlx_array** out_vals) {
  if (out_ids) *out_ids = nullptr;
  if (out_vals) *out_vals = nullptr;
  if (!x_h || !w_h || !s_h || !d_h || !out_ids || !out_vals) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& w = *reinterpret_cast<array*>(w_h);
    const auto& sc = *reinterpret_cast<array*>(s_h);
    const auto& bi = *reinterpret_cast<array*>(d_h);
    if (x.dtype() != bfloat16 || x.ndim() < 2 || w.ndim() != 2 ||
        w.dtype() != uint32 || sc.ndim() != 2 || sc.dtype() != int8 ||
        bi.ndim() != 2 || bi.dtype() != float16) {
      return false;
    }
    const int K = x.shape(-1);
    const int V = w.shape(0);
    const int64_t M64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    if (M64 < 1 || M64 > 16 || V <= 0 || K < 256 || (K % 256) != 0 ||
        w.shape(1) != (K * 6) / 32 ||
        sc.shape(0) != V || sc.shape(1) != K / 16 ||
        bi.shape(0) != V || bi.shape(1) != K / 256) {
      return false;
    }
    const int M = static_cast<int>(M64);
    auto stream = default_stream(Device::gpu);
    auto outs = array::make_arrays(
        {Shape{M}, Shape{M}}, {int32, float32},
        std::make_shared<kquant::KQuantQ6kLmHeadArgmax>(stream),
        {x, w, sc, bi});
    *out_ids = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_vals = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_kquant_q6k_lm_head_argmax_cuda error: " << e.what() << std::endl;
    return false;
  }
}

#else
extern "C" mlx_array* mlx_kquant_few(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  (void)x_handle;
  (void)w_handle;
  (void)scales_handle;
  (void)biases_handle;
  (void)mode_c;
  return nullptr;
}

extern "C" mlx_array* mlx_kquant_prefill(
    mlx_array* x_handle, mlx_array* w_handle, mlx_array* scales_handle,
    mlx_array* biases_handle, const char* mode_c) {
  (void)x_handle;
  (void)w_handle;
  (void)scales_handle;
  (void)biases_handle;
  (void)mode_c;
  return nullptr;
}

extern "C" bool mlx_kquant_few_multi(
    mlx_array*, uint32_t, mlx_array* const*, mlx_array* const*,
    mlx_array* const*, const char* const*, mlx_array**) {
  return false;
}

extern "C" bool mlx_kquant_prefill_multi(
    mlx_array*, uint32_t, mlx_array* const*, mlx_array* const*,
    mlx_array* const*, const char* const*, mlx_array**) {
  return false;
}

extern "C" bool mlx_kquant_q6k_lm_head_argmax_cuda(
    mlx_array*, mlx_array*, mlx_array*, mlx_array*,
    mlx_array**, mlx_array**) {
  return false;
}
#endif
