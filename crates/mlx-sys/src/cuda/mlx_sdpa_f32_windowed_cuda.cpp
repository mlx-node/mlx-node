#include "mlx_common.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

namespace {

static const char sdpa_f32_windowed_cuda_source[] =
#include "cuda/sdpa_f32_windowed.cu.inc"
    ;

uint32_t float_bits(float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

bool sdpa_f32_windowed_supported(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    int32_t window_size) {
  using namespace mlx::core;
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
    return false;
  }
  if (q.dtype() != float32 || k.dtype() != float32 || v.dtype() != float32) {
    return false;
  }
  if (window_size != -1 && window_size < 1) {
    return false;
  }
  const int B = q.shape(0);
  const int Hq = q.shape(1);
  const int Tq = q.shape(2);
  const int D = q.shape(3);
  const int Hkv = k.shape(1);
  const int Tkv = k.shape(2);
  if (B < 1 || B > 65535 || Hq < 1 || Hq > 65535 || Hkv < 1 ||
      (Hq % Hkv) != 0) {
    return false;
  }
  if (Tq < 1 || Tkv < Tq) {
    return false;
  }
  if (D != 64 && D != 128) {
    return false;
  }
  if (k.shape(0) != B || k.shape(3) != D) {
    return false;
  }
  if (v.shape(0) != B || v.shape(1) != Hkv || v.shape(2) != Tkv ||
      v.shape(3) != D) {
    return false;
  }
  return true;
}

class SdpaF32WindowedCuda final : public mlx::core::UnaryPrimitive {
 public:
  SdpaF32WindowedCuda(
      mlx::core::Stream stream,
      float scale,
      int32_t window_size)
      : mlx::core::UnaryPrimitive(stream),
        scale_(scale),
        window_size_(window_size) {}

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      mlx::core::array&) override {
    throw std::runtime_error("SdpaF32WindowedCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;
    if (inputs.size() != 3u) {
      throw std::invalid_argument("SdpaF32WindowedCuda: expected 3 inputs");
    }
    if (!sdpa_f32_windowed_supported(
            inputs[0], inputs[1], inputs[2], window_size_)) {
      throw std::invalid_argument(
          "SdpaF32WindowedCuda: unsupported shape, dtype, or window_size");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_last_dim_contiguous = [&](const array& a) -> array {
      if (a.strides(3) == 1) {
        return a;
      }
      auto copy = contiguous_copy_gpu(a, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    array q_in = ensure_last_dim_contiguous(inputs[0]);
    array k_in = ensure_last_dim_contiguous(inputs[1]);
    array v_in = ensure_last_dim_contiguous(inputs[2]);

    const int32_t B = q_in.shape(0);
    const int32_t Hq = q_in.shape(1);
    const int32_t Tq = q_in.shape(2);
    const int32_t D = q_in.shape(3);
    const int32_t Hkv = k_in.shape(1);
    const int32_t Tkv = k_in.shape(2);
    const int32_t gqa = Hq / Hkv;

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);

    // Write physical memory in [B, Tq, Hq, D] order while keeping logical
    // shape [B, Hq, Tq, D], so downstream transpose(0, 2, 1, 3) + reshape
    // produces a row-contiguous [B, Tq, Hq * D] view with zero copy.
    const Strides out_strides{
        static_cast<int64_t>(Tq) * static_cast<int64_t>(Hq) *
            static_cast<int64_t>(D),
        static_cast<int64_t>(D),
        static_cast<int64_t>(Hq) * static_cast<int64_t>(D),
        1};
    const bool row_contiguous = (Hq == 1 || Tq == 1);
    const bool col_contiguous = (B == 1 && Hq == 1 && Tq == 1);
    out.set_data(
        cu::malloc_async(out.nbytes(), encoder),
        out.size(),
        out_strides,
        array::Flags{/*contiguous=*/true, row_contiguous, col_contiguous});
    encoder.set_output_array(out);

    static constexpr const char* kEntries[2] = {
        "mlx_sdpa_f32_windowed_cuda_kernel<64>",
        "mlx_sdpa_f32_windowed_cuda_kernel<128>",
    };
    auto kernel = cu::jit_kernel(
        encoder.device(),
        sdpa_f32_windowed_cuda_source,
        kEntries[D == 128 ? 1 : 0]);

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    args.append(out);
    args.append<int32_t>(Hq);
    args.append<int32_t>(gqa);
    args.append<int32_t>(Tq);
    args.append<int32_t>(Tkv);
    args.append<int64_t>(q_in.strides(0));
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(0));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(v_in.strides(0));
    args.append<int64_t>(v_in.strides(1));
    args.append<int64_t>(v_in.strides(2));
    args.append<float>(scale_);
    args.append<int32_t>(window_size_);

    const uint32_t q_tiles =
        static_cast<uint32_t>((static_cast<int64_t>(Tq) + 3) / 4);
    encoder.add_kernel_node_raw(
        kernel,
        dim3(q_tiles, static_cast<uint32_t>(Hq), static_cast<uint32_t>(B)),
        dim3(128, 1, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(SdpaF32WindowedCuda)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SdpaF32WindowedCuda*>(&other);
    return rhs &&
        float_bits(rhs->scale_) == float_bits(scale_) &&
        rhs->window_size_ == window_size_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  float scale_;
  int32_t window_size_;
};

}  // namespace
#endif

namespace mlx_node_internal {

#ifdef MLX_NODE_CUDA_ENABLED
std::optional<mlx::core::array> sdpa_f32_causal_windowed_cuda(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    float scale,
    int32_t window_size) {
  using namespace mlx::core;
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  if (default_device().type != Device::gpu) {
    return std::nullopt;
  }
  if (!sdpa_f32_windowed_supported(q, k, v, window_size)) {
    return std::nullopt;
  }
  return array(
      q.shape(),
      float32,
      std::make_shared<SdpaF32WindowedCuda>(
          default_stream(Device::gpu), scale, window_size),
      {q, k, v});
}
#else
std::optional<mlx::core::array> sdpa_f32_causal_windowed_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    float,
    int32_t) {
  return std::nullopt;
}
#endif

}  // namespace mlx_node_internal
