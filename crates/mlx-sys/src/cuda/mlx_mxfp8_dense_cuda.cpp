#include "cuda/hy4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "mlx/backend/cuda/quantized/qqmm_impl.h"
#include "mlx/backend/cuda/quantized/qqmm_utils.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace mlx::core::mxfp8_dense_cuda {
namespace {

using namespace mlx_node::hy4_cuda;

static const char mxfp8_dense_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/mxfp8_dense.cu.inc"
    ;

// ============================================================================
// 1. MXFP8 Dense Few-Row Linear (M = 1..32, K % 32 == 0, arbitrary N >= 1)
// ============================================================================
class Mxfp8FewCuda final : public UnaryPrimitive {
 public:
  explicit Mxfp8FewCuda(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Mxfp8FewCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<8>(inputs[2], stream(), encoder);

    const int K = x.shape(-1);
    const int M = (K > 0) ? static_cast<int>(x.size() / static_cast<size_t>(K)) : 0;
    const int N = w.shape(0);
    if (M < 1 || M > 32 || N < 1 || K < 32 || (K % 32) != 0) {
      throw std::invalid_argument("Mxfp8FewCuda: unsupported shape");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const bool has_mma = encoder.device().compute_capability_major() >= 8;

    auto bind_and_build_args = [&](const array& target_out) {
      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      encoder.set_output_array(target_out);
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      args.append(target_out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      return args;
    };

    // Path 1: M <= 4, wide N >= 128, K >= 512 -> zero-SMEM 1-warp/row streaming uint4
    if (M <= 4 && N >= 128 && K >= 512) {
      static constexpr const char* kU4WarpEntries[4] = {
          "mxfp8_few_u4_1warp<1, 4>",
          "mxfp8_few_u4_1warp<2, 4>",
          "mxfp8_few_u4_1warp<3, 8>",
          "mxfp8_few_u4_1warp<4, 8>",
      };
      const int num_warps = (M <= 2) ? 4 : 8;
      auto fn = cu::jit_kernel(
          encoder.device(), mxfp8_dense_source, kU4WarpEntries[M - 1]);
      ensure_smem_carveout(fn, 0);
      auto args = bind_and_build_args(out);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>((N + num_warps - 1) / num_warps), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    // Path 2: M <= 4 narrow/short or pre-Ampere fallback (cc < 8) -> 1-row/CTA uint4
    if (M <= 4 || !has_mma) {
      static constexpr const char* kU4OneRowEntries[6][2] = {
          {"mxfp8_few_u4_1row<1, 4>", "mxfp8_few_u4_1row<1, 8>"},
          {"mxfp8_few_u4_1row<2, 4>", "mxfp8_few_u4_1row<2, 8>"},
          {"mxfp8_few_u4_1row<4, 4>", "mxfp8_few_u4_1row<4, 8>"},
          {"mxfp8_few_u4_1row<8, 4>", "mxfp8_few_u4_1row<8, 8>"},
          {"mxfp8_few_u4_1row<16, 4>", "mxfp8_few_u4_1row<16, 4>"},
          {"mxfp8_few_u4_1row<32, 4>", "mxfp8_few_u4_1row<32, 4>"},
      };
      const int m_bucket = (M == 1)
          ? 0
          : (M == 2 ? 1 : (M <= 4 ? 2 : (M <= 8 ? 3 : (M <= 16 ? 4 : 5))));
      const bool use_8w = (M <= 4 && N <= 128);
      const int num_warps = use_8w ? 8 : 4;
      auto fn = cu::jit_kernel(
          encoder.device(),
          mxfp8_dense_source,
          kU4OneRowEntries[m_bucket][use_8w ? 1 : 0]);
      auto args = bind_and_build_args(out);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(N), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    // Path 3: M in 5..=32 on sm_80+ -> 2-stage BK=256 cp.async.cg + BF16 TC MMA (+ Split-K)
    static constexpr const char* kMmaEntries[4][2] = {
        {"mxfp8_few_mma<1, false>", "mxfp8_few_mma<1, true>"},
        {"mxfp8_few_mma<2, false>", "mxfp8_few_mma<2, true>"},
        {"mxfp8_few_mma<3, false>", "mxfp8_few_mma<3, true>"},
        {"mxfp8_few_mma<4, false>", "mxfp8_few_mma<4, true>"},
    };
    const int m_tile_idx = (M - 1) >> 3;
    const int row_blocks = (N + 15) / 16;
    const int num_tiles = (K >> 5) >> 3;  // full 256-elem (8-group) tiles
    int split_k = 1;
    if (N <= 1024 && K >= 2048 && num_tiles >= 6) {
      if ((num_tiles % 3) == 0) {
        split_k = 3;
      } else if (row_blocks <= 48 && (num_tiles % 4) == 0) {
        split_k = 4;
      } else if ((num_tiles % 2) == 0) {
        split_k = 2;
      }
    }

    if (split_k > 1) {
      array partials = alloc_temp({split_k, M, N}, float32, encoder);
      auto fn = cu::jit_kernel(
          encoder.device(), mxfp8_dense_source, kMmaEntries[m_tile_idx][1]);
      auto args = bind_and_build_args(partials);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(row_blocks), static_cast<uint32_t>(split_k), 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());

      auto red_fn = cu::jit_kernel(
          encoder.device(), mxfp8_dense_source, "mxfp8_splitk_reduce_f32_to_bf16");
      encoder.set_input_array(partials);
      encoder.set_output_array(out);
      cu::KernelArgs red_args;
      red_args.append(partials);
      red_args.append(out);
      red_args.append<int32_t>(M);
      red_args.append<int32_t>(N);
      red_args.append<int32_t>(split_k);
      const int total = M * N;
      const int work = ((total & 3) == 0) ? (total >> 2) : total;
      encoder.add_kernel_node_raw(
          red_fn,
          dim3(static_cast<uint32_t>((work + 63) / 64), 1, 1),
          dim3(64, 1, 1),
          {},
          0,
          red_args.args());
      return;
    }

    auto fn = cu::jit_kernel(
        encoder.device(), mxfp8_dense_source, kMmaEntries[m_tile_idx][0]);
    auto args = bind_and_build_args(out);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(row_blocks), 1, 1),
        dim3(32, 8, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(Mxfp8FewCuda)
  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const Mxfp8FewCuda*>(&other) != nullptr;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }
};

// ============================================================================
// 2. MXFP8 Dense Prefill Linear (CublasQQMM FP8xFP8 or BM=64 BN=128 BF16 TC)
// ============================================================================
class Mxfp8PrefillCuda final : public UnaryPrimitive {
 public:
  Mxfp8PrefillCuda(Stream stream, int mode, bool has_swizzled_scales)
      : UnaryPrimitive(stream),
        mode_(mode),
        has_swizzled_scales_(has_swizzled_scales) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Mxfp8PrefillCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);

    const int K = x.shape(-1);
    const int64_t rows64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int N = w.shape(0);
    if (rows64 < 1 || rows64 > INT32_MAX || N < 1 || K < 32 || (K % 32) != 0) {
      throw std::invalid_argument("Mxfp8PrefillCuda: unsupported shape");
    }
    const int M = static_cast<int>(rows64);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const int cc_major = encoder.device().compute_capability_major();

    const bool use_cublas_mxfp8 =
        (mode_ == 0 && cc_major >= 10 && M >= 33 && N >= 128 &&
         (N % 128) == 0 && K >= 128 && (K % 128) == 0) ||
        (mode_ == 2 && cc_major >= 10 && M >= 2 && N >= 16 &&
         (N % 16) == 0 && K >= 128 && (K % 128) == 0);

    if (use_cublas_mxfp8) {
      // Path A: Blackwell native MXFP8 x MXFP8 CublasQQMM
      array x_q = alloc_temp({M, K / 4}, uint32, encoder);
      auto [pad_m, pad_k32] = mlx::core::get_padded_scale_dims(M, K / 32);
      array x_s_swizzled = alloc_temp({pad_m, pad_k32}, uint8, encoder);

      auto qfn = cu::jit_kernel(
          encoder.device(), mxfp8_dense_source, "mxfp8_quantize_x_swizzled");
      encoder.set_input_array(x);
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s_swizzled);
      cu::KernelArgs qargs;
      qargs.append(x);
      qargs.append(x_q);
      qargs.append(x_s_swizzled);
      qargs.append<int32_t>(M);
      qargs.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          qfn,
          dim3(static_cast<uint32_t>(K / 128), static_cast<uint32_t>(pad_m / 128), 1),
          dim3(256, 1, 1),
          {},
          0,
          qargs.args());

      array w_s_swizzled = has_swizzled_scales_
          ? cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder)
          : mlx::core::pad_and_swizzle_scales(scales, encoder, stream());

      mlx::core::qqmm_impl(
          encoder,
          M,
          N,
          K,
          /*a_transposed=*/false,
          /*lda=*/K,
          /*b_transposed=*/true,
          /*ldb=*/K,
          out,
          x_q,
          w,
          x_s_swizzled,
          w_s_swizzled,
          QuantizationMode::Mxfp8);
      return;
    }

    // Path B: Exact BF16-activation x MXFP8-weight BM=64 BN=128 BK=64 TC MMA
    auto fn = cu::jit_kernel(
        encoder.device(), mxfp8_dense_source, "mxfp8_prefill_bf16_bm64");
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(scales);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    const uint32_t num_m_tiles = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t num_n_tiles = static_cast<uint32_t>((N + 127) / 128);
    encoder.add_kernel_node_raw(
        fn,
        dim3(num_m_tiles * num_n_tiles, 1, 1),
        dim3(32, 8, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(Mxfp8PrefillCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Mxfp8PrefillCuda*>(&other);
    return rhs && rhs->mode_ == mode_ &&
        rhs->has_swizzled_scales_ == has_swizzled_scales_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

 private:
  int mode_;
  bool has_swizzled_scales_;
};

}  // namespace
}  // namespace mlx::core::mxfp8_dense_cuda

// ============================================================================
// Exported C FFI Entry Points
// ============================================================================

extern "C" mlx_array* mlx_mxfp8_few_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::mxfp8_dense_cuda;
    if (!x || !w || !scales || default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N = wa.shape(0);
    if (K < 32 || (K % 32) != 0 || N < 1 ||
        wa.shape(1) != K / 4 ||
        sa.shape(0) != N || sa.shape(1) != K / 32) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > 32) {
      return nullptr;
    }
    auto out_shape = xa.shape();
    out_shape.back() = N;
    auto result = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Mxfp8FewCuda>(default_stream(Device::gpu)),
        {xa, wa, sa});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_mxfp8_few_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_mxfp8_few_cuda: unknown exception\n");
    return nullptr;
  }
}

extern "C" mlx_array* mlx_mxfp8_prefill_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    int32_t mode) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::mxfp8_dense_cuda;
    if (!x || !w || !scales || mode < 0 || mode > 2 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N = wa.shape(0);
    if (K < 32 || (K % 32) != 0 || N < 1 ||
        wa.shape(1) != K / 4 ||
        sa.shape(0) != N || sa.shape(1) != K / 32) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > INT32_MAX) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(swizzled_scales_opt ? 4u : 3u);
    inputs.push_back(xa);
    inputs.push_back(wa);
    inputs.push_back(sa);
    const bool has_swz = (swizzled_scales_opt != nullptr);
    if (has_swz) {
      const auto& swza = *reinterpret_cast<array*>(swizzled_scales_opt);
      auto [pad_n, pad_k32] = get_padded_scale_dims(N, K / 32);
      if (swza.dtype() != uint8 || swza.ndim() != 2 ||
          swza.shape(0) != pad_n || swza.shape(1) != pad_k32) {
        return nullptr;
      }
      inputs.push_back(swza);
    }
    auto out_shape = xa.shape();
    out_shape.back() = N;
    auto result = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Mxfp8PrefillCuda>(
            default_stream(Device::gpu), mode, has_swz),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_mxfp8_prefill_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_mxfp8_prefill_cuda: unknown exception\n");
    return nullptr;
  }
}

#else

// ============================================================================
// Non-CUDA Stubs (macOS / CPU-only builds)
// ============================================================================

extern "C" mlx_array* mlx_mxfp8_few_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales) {
  (void)x;
  (void)w;
  (void)scales;
  return nullptr;
}

extern "C" mlx_array* mlx_mxfp8_prefill_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    int32_t mode) {
  (void)x;
  (void)w;
  (void)scales;
  (void)swizzled_scales_opt;
  (void)mode;
  return nullptr;
}

#endif  // MLX_NODE_CUDA_ENABLED
