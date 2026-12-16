#include "mlx_common.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"

namespace {

constexpr int32_t kSampleFishLogitsCudaMaxWidth = 4100;
constexpr size_t kSampleFishLogitsMaxRasWindow = 16;

static const char sample_fish_logits_cuda_source[] =
#include "cuda/sample_fish_logits.cu.inc"
    ;

uint32_t float_bits(float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

class SampleFishLogitsCuda final : public mlx::core::UnaryPrimitive {
 public:
  SampleFishLogitsCuda(
      mlx::core::Stream stream,
      float u_normal,
      float temperature,
      float top_p,
      int32_t top_k,
      bool use_ras,
      float u_high,
      float high_temp,
      float high_top_p,
      int32_t eos_index)
      : mlx::core::UnaryPrimitive(stream),
        u_normal_(u_normal),
        temperature_(temperature),
        top_p_(top_p),
        top_k_(top_k),
        use_ras_(use_ras),
        u_high_(u_high),
        high_temp_(high_temp),
        high_top_p_(high_top_p),
        eos_index_(eos_index) {}

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      mlx::core::array&) override {
    throw std::runtime_error("SampleFishLogitsCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;
    const size_t expected_inputs = use_ras_ ? 2u : 1u;
    if (inputs.size() != expected_inputs) {
      throw std::invalid_argument("SampleFishLogitsCuda: invalid input count");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& logits = owned[0];

    const auto dt = logits.dtype();
    if (logits.ndim() != 2 || logits.shape(0) != 1 || logits.shape(1) < 1 ||
        logits.shape(1) > kSampleFishLogitsCudaMaxWidth ||
        (dt != float32 && dt != bfloat16 && dt != float16)) {
      throw std::invalid_argument(
          "SampleFishLogitsCuda: invalid logits shape or dtype");
    }

    int32_t ras_len = 0;
    if (use_ras_) {
      const auto& ras_window = owned[1];
      if (ras_window.dtype() != int32 || ras_window.size() == 0 ||
          ras_window.size() > kSampleFishLogitsMaxRasWindow) {
        throw std::invalid_argument(
            "SampleFishLogitsCuda: invalid ras_window dtype or length");
      }
      ras_len = static_cast<int32_t>(ras_window.size());
    }

    encoder.set_input_array(logits);
    if (use_ras_) {
      encoder.set_input_array(owned[1]);
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_output_array(out);

    static constexpr const char* kEntries[3][2] = {
        {"mlx_sample_fish_logits_cuda_kernel<nv_bfloat16,false>",
         "mlx_sample_fish_logits_cuda_kernel<nv_bfloat16,true>"},
        {"mlx_sample_fish_logits_cuda_kernel<__half,false>",
         "mlx_sample_fish_logits_cuda_kernel<__half,true>"},
        {"mlx_sample_fish_logits_cuda_kernel<float,false>",
         "mlx_sample_fish_logits_cuda_kernel<float,true>"},
    };
    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int ras_idx = use_ras_ ? 1 : 0;
    auto kernel = cu::jit_kernel(
        encoder.device(),
        sample_fish_logits_cuda_source,
        kEntries[dt_idx][ras_idx]);

    const int32_t width = static_cast<int32_t>(logits.shape(1));
    // N_READS = 8 -> 256 elements per 32-thread warp; V <= 4100 -> threads <= 544.
    const uint32_t threads = static_cast<uint32_t>(32 * ((width + 255) / 256));

    cu::KernelArgs args;
    args.append(logits);
    if (use_ras_) {
      args.append(owned[1]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(ras_len);
    args.append<int32_t>(width);
    args.append<float>(u_normal_);
    args.append<float>(temperature_);
    args.append<float>(top_p_);
    args.append<int32_t>(top_k_);
    args.append<float>(u_high_);
    args.append<float>(high_temp_);
    args.append<float>(high_top_p_);
    args.append<int32_t>(eos_index_);
    args.append(out);

    encoder.add_kernel_node_raw(
        kernel, dim3(1, 1, 1), dim3(threads, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(SampleFishLogitsCuda)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SampleFishLogitsCuda*>(&other);
    return rhs &&
        float_bits(rhs->u_normal_) == float_bits(u_normal_) &&
        float_bits(rhs->temperature_) == float_bits(temperature_) &&
        float_bits(rhs->top_p_) == float_bits(top_p_) &&
        rhs->top_k_ == top_k_ &&
        rhs->use_ras_ == use_ras_ &&
        float_bits(rhs->u_high_) == float_bits(u_high_) &&
        float_bits(rhs->high_temp_) == float_bits(high_temp_) &&
        float_bits(rhs->high_top_p_) == float_bits(high_top_p_) &&
        rhs->eos_index_ == eos_index_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{1, 1}};
  }

 private:
  float u_normal_;
  float temperature_;
  float top_p_;
  int32_t top_k_;
  bool use_ras_;
  float u_high_;
  float high_temp_;
  float high_top_p_;
  int32_t eos_index_;
};

}  // namespace
#endif

namespace mlx_node_internal {

#ifdef MLX_NODE_CUDA_ENABLED
std::optional<mlx::core::array> sample_fish_logits_cuda(
    const mlx::core::array& logits,
    float u_normal,
    float temperature,
    float top_p,
    int32_t top_k,
    const mlx::core::array* ras_window_opt,
    bool use_ras,
    float u_high,
    float high_temp,
    float high_top_p,
    int32_t eos_index) {
  using namespace mlx::core;
  if (default_device().type != Device::gpu) {
    return std::nullopt;
  }

  int32_t width = 0;
  if (logits.ndim() == 1) {
    width = logits.shape(0);
  } else if (logits.ndim() == 2 && logits.shape(0) == 1) {
    width = logits.shape(1);
  } else {
    return std::nullopt;
  }
  if (width <= 0 || width > kSampleFishLogitsCudaMaxWidth) {
    return std::nullopt;
  }

  const auto dt = logits.dtype();
  if (dt != float32 && dt != bfloat16 && dt != float16) {
    return std::nullopt;
  }

  if (!std::isfinite(temperature) || temperature < 0.0f ||
      !std::isfinite(u_normal) || u_normal < 0.0f || u_normal >= 1.0f ||
      std::isnan(top_p)) {
    return std::nullopt;
  }
  if (use_ras) {
    if (!std::isfinite(high_temp) || high_temp < 0.0f ||
        !std::isfinite(u_high) || u_high < 0.0f || u_high >= 1.0f ||
        std::isnan(high_top_p)) {
      return std::nullopt;
    }
  }

  array logits_2d = (logits.ndim() == 2)
      ? logits
      : reshape(logits, {1, static_cast<ShapeElem>(width)});

  bool eff_use_ras = false;
  std::vector<array> prim_inputs;
  if (use_ras && ras_window_opt != nullptr) {
    if (!issubdtype(ras_window_opt->dtype(), integer)) {
      return std::nullopt;
    }
    const size_t sz = ras_window_opt->size();
    if (sz > kSampleFishLogitsMaxRasWindow) {
      return std::nullopt;
    }
    if (sz > 0) {
      array rw_i32 = (ras_window_opt->dtype() == int32)
          ? *ras_window_opt
          : astype(*ras_window_opt, int32);
      array rw_1d = (rw_i32.ndim() == 1)
          ? std::move(rw_i32)
          : reshape(rw_i32, {static_cast<ShapeElem>(sz)});
      prim_inputs = {std::move(logits_2d), std::move(rw_1d)};
      eff_use_ras = true;
    }
  }
  if (!eff_use_ras) {
    prim_inputs = {std::move(logits_2d)};
  }

  return array(
      Shape{1, 1},
      int32,
      std::make_shared<SampleFishLogitsCuda>(
          default_stream(Device::gpu),
          u_normal,
          temperature,
          top_p,
          top_k,
          eff_use_ras,
          eff_use_ras ? u_high : 0.0f,
          eff_use_ras ? high_temp : 0.0f,
          eff_use_ras ? high_top_p : 1.0f,
          eos_index),
      std::move(prim_inputs));
}
#else
std::optional<mlx::core::array> sample_fish_logits_cuda(
    const mlx::core::array&,
    float,
    float,
    float,
    int32_t,
    const mlx::core::array*,
    bool,
    float,
    float,
    float,
    int32_t) {
  return std::nullopt;
}
#endif

}  // namespace mlx_node_internal
