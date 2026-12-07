#include "mlx_common.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"

namespace {

constexpr int32_t kSampleLogitsCudaMaxWidth = 4096;

static const char sample_logits_cuda_source[] =
#include "cuda/sample_logits.cu.inc"
    ;

uint32_t float_bits(float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

class SampleLogitsCuda final : public mlx::core::UnaryPrimitive {
 public:
  SampleLogitsCuda(
      mlx::core::Stream stream,
      int32_t eos_id,
      int32_t valid_vocab,
      float temperature,
      int32_t top_k,
      float top_p,
      float rep_penalty,
      bool has_history)
      : mlx::core::UnaryPrimitive(stream),
        eos_id_(eos_id),
        valid_vocab_(valid_vocab),
        temperature_(temperature),
        top_k_(top_k),
        top_p_(top_p),
        rep_penalty_(rep_penalty),
        has_history_(has_history) {}

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      mlx::core::array&) override {
    throw std::runtime_error("SampleLogitsCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    using namespace mlx::core;
    const size_t expected_inputs = has_history_ ? 3u : 2u;
    if (inputs.size() != expected_inputs) {
      throw std::invalid_argument("SampleLogitsCuda: invalid input count");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& logits = owned[0];
    const auto& key = owned[1];

    const auto dt = logits.dtype();
    if (logits.ndim() != 2 || logits.shape(0) != 1 || logits.shape(1) < 1 ||
        logits.shape(1) > kSampleLogitsCudaMaxWidth ||
        (dt != float32 && dt != bfloat16 && dt != float16)) {
      throw std::invalid_argument("SampleLogitsCuda: invalid logits shape or dtype");
    }
    if (key.dtype() != uint32 || key.size() != 2) {
      throw std::invalid_argument("SampleLogitsCuda: key must be uint32 with 2 elements");
    }

    int32_t hist_len = 0;
    if (has_history_) {
      const auto& history = owned[2];
      if (history.dtype() != int32 ||
          history.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("SampleLogitsCuda: invalid history dtype or length");
      }
      hist_len = static_cast<int32_t>(history.size());
    }

    encoder.set_input_array(logits);
    encoder.set_input_array(key);
    if (has_history_) {
      encoder.set_input_array(owned[2]);
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_output_array(out);

    static constexpr const char* kEntries[3][2] = {
        {"mlx_sample_logits_cuda_kernel<nv_bfloat16,false>",
         "mlx_sample_logits_cuda_kernel<nv_bfloat16,true>"},
        {"mlx_sample_logits_cuda_kernel<__half,false>",
         "mlx_sample_logits_cuda_kernel<__half,true>"},
        {"mlx_sample_logits_cuda_kernel<float,false>",
         "mlx_sample_logits_cuda_kernel<float,true>"},
    };
    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int hist_idx = has_history_ ? 1 : 0;
    auto kernel = cu::jit_kernel(
        encoder.device(), sample_logits_cuda_source, kEntries[dt_idx][hist_idx]);

    const int32_t width = static_cast<int32_t>(logits.shape(1));
    const uint32_t threads = static_cast<uint32_t>(32 * ((width + 127) / 128));

    cu::KernelArgs args;
    args.append(logits);
    args.append(key);
    if (has_history_) {
      args.append(owned[2]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(hist_len);
    args.append<int32_t>(width);
    args.append<int32_t>(eos_id_);
    args.append<int32_t>(valid_vocab_);
    args.append<float>(temperature_);
    args.append<int32_t>(top_k_);
    args.append<float>(top_p_);
    args.append<float>(rep_penalty_);
    args.append(out);

    encoder.add_kernel_node_raw(
        kernel, dim3(1, 1, 1), dim3(threads, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(SampleLogitsCuda)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SampleLogitsCuda*>(&other);
    return rhs && rhs->eos_id_ == eos_id_ &&
        rhs->valid_vocab_ == valid_vocab_ &&
        float_bits(rhs->temperature_) == float_bits(temperature_) &&
        rhs->top_k_ == top_k_ &&
        float_bits(rhs->top_p_) == float_bits(top_p_) &&
        float_bits(rhs->rep_penalty_) == float_bits(rep_penalty_) &&
        rhs->has_history_ == has_history_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>&) override {
    return {mlx::core::Shape{1, 1}};
  }

 private:
  int32_t eos_id_;
  int32_t valid_vocab_;
  float temperature_;
  int32_t top_k_;
  float top_p_;
  float rep_penalty_;
  bool has_history_;
};

}  // namespace
#endif

namespace mlx_node_internal {

#ifdef MLX_NODE_CUDA_ENABLED
std::optional<mlx::core::array> sample_logits_cuda(
    const mlx::core::array& logits,
    const mlx::core::array& key,
    const mlx::core::array* history_opt,
    int32_t eos_id,
    int32_t valid_vocab,
    float temperature,
    int32_t top_k,
    float top_p,
    float rep_penalty) {
  using namespace mlx::core;
  if (default_device().type != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = logits.dtype();
  if (logits.ndim() != 2 || logits.shape(0) != 1 || logits.shape(1) < 1 ||
      logits.shape(1) > kSampleLogitsCudaMaxWidth ||
      (dt != float32 && dt != bfloat16 && dt != float16)) {
    return std::nullopt;
  }
  if (key.dtype() != uint32 || key.size() != 2) {
    return std::nullopt;
  }

  array key_1d = key.ndim() == 1 ? key : reshape(key, {2});
  std::vector<array> prim_inputs;
  const bool has_history = history_opt != nullptr && history_opt->size() > 0 &&
      rep_penalty != 1.0f;
  if (has_history) {
    if (!issubdtype(history_opt->dtype(), integer) ||
        history_opt->size() >
            static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return std::nullopt;
    }
    array hist_i32 = history_opt->dtype() == int32
        ? *history_opt
        : astype(*history_opt, int32);
    prim_inputs = {logits, std::move(key_1d), std::move(hist_i32)};
  } else {
    prim_inputs = {logits, std::move(key_1d)};
  }

  return array(
      Shape{1, 1},
      int32,
      std::make_shared<SampleLogitsCuda>(
          default_stream(Device::gpu),
          eos_id,
          valid_vocab,
          temperature,
          top_k,
          top_p,
          rep_penalty,
          has_history),
      std::move(prim_inputs));
}
#else
std::optional<mlx::core::array> sample_logits_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array*,
    int32_t,
    int32_t,
    float,
    int32_t,
    float,
    float) {
  return std::nullopt;
}
#endif

}  // namespace mlx_node_internal
