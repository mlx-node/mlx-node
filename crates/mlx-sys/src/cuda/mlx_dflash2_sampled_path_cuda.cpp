#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

static const char sampled_path_source[] = R"cuda(
extern "C" __global__ void mlx_dflash2_sampled_path_cuda_kernel(
    const int* __restrict__ candidates,
    const float* __restrict__ scores,
    const float* __restrict__ uniforms,
    const float* __restrict__ temperature,
    int* __restrict__ path,
    float* __restrict__ q,
    int length,
    int top_k,
    long long cand_s1,
    long long cand_s2,
    long long score_s0,
    long long score_s1,
    long long score_s2,
    long long uniform_s0) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  const float flt_min = 1.17549435082228750797e-38f;
  const float neg_inf = __int_as_float(0xff800000);
  const float scale = fmaxf(temperature[0], flt_min);
  int predecessor = 0;
  bool failed = false;
  for (int position = 0; position < length; ++position) {
    const long long row =
        static_cast<long long>(position) * score_s0 +
        static_cast<long long>(predecessor) * score_s1;
    const long long out = static_cast<long long>(position) * top_k;
    float maximum = neg_inf;
    bool invalid = false;
    for (int candidate = 0; candidate < top_k; ++candidate) {
      const float value =
          scores[row + static_cast<long long>(candidate) * score_s2];
      if (isfinite(value)) {
        maximum = fmaxf(maximum, value);
      } else if (isnan(value) || value > 0.0f) {
        invalid = true;
      }
    }
    if (failed || invalid || !isfinite(maximum)) {
      failed = true;
      for (int candidate = 0; candidate < top_k; ++candidate) {
        q[out + candidate] = 0.0f;
      }
      path[position] = -1;
      continue;
    }
    float sum = 0.0f;
    for (int candidate = 0; candidate < top_k; ++candidate) {
      const float value =
          scores[row + static_cast<long long>(candidate) * score_s2];
      const float weight = isfinite(value)
          ? expf(__fdiv_rn(__fsub_rn(value, maximum), scale))
          : 0.0f;
      q[out + candidate] = weight;
      sum = __fadd_rn(sum, weight);
    }
    const float uniform = uniforms[static_cast<long long>(position) * uniform_s0];
    float cumulative = 0.0f;
    int selected = top_k;
    int last = 0;
    for (int candidate = 0; candidate < top_k; ++candidate) {
      const float probability = __fdiv_rn(q[out + candidate], sum);
      q[out + candidate] = probability;
      if (probability <= 0.0f) {
        continue;
      }
      cumulative = __fadd_rn(cumulative, probability);
      last = candidate;
      if (selected == top_k && uniform < cumulative) {
        selected = candidate;
      }
    }
    if (selected == top_k) {
      selected = last;
    }
    path[position] = candidates[static_cast<long long>(position) * cand_s1 +
                                static_cast<long long>(selected) * cand_s2];
    predecessor = selected;
  }
}
)cuda";

class DFlash2SampledPathCuda : public Primitive {
 public:
  explicit DFlash2SampledPathCuda(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2 sampled path CUDA requires a GPU");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    for (const auto& input : inputs) {
      encoder.set_input_array(input);
    }
    for (auto& output : outputs) {
      output.set_data(cu::malloc_async(output.nbytes(), encoder));
      encoder.set_output_array(output);
    }
    const int length = inputs[0].shape(1);
    const int top_k = inputs[0].shape(2);
    cu::KernelArgs args;
    args.append(inputs[0]);
    args.append(inputs[1]);
    args.append(inputs[2]);
    args.append(inputs[3]);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<int32_t>(length);
    args.append<int32_t>(top_k);
    args.append<int64_t>(inputs[0].strides(1));
    args.append<int64_t>(inputs[0].strides(2));
    args.append<int64_t>(inputs[1].strides(0));
    args.append<int64_t>(inputs[1].strides(1));
    args.append<int64_t>(inputs[1].strides(2));
    args.append<int64_t>(inputs[2].strides(0));
    auto kernel = cu::jit_kernel(
        encoder.device(), sampled_path_source,
        "mlx_dflash2_sampled_path_cuda_kernel");
    encoder.add_kernel_node_raw(kernel, dim3(1), dim3(1), {}, 0, args.args());
  }

  DEFINE_NAME(DFlash2SampledPathCuda)
  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int length = inputs[0].shape(1);
    const int top_k = inputs[0].shape(2);
    return {{length}, {length, top_k}};
  }
};

bool sampled_path_cuda(mlx_array* candidates, mlx_array* scores,
                       mlx_array* uniforms, mlx_array* temperature,
                       mlx_array** out_path, mlx_array** out_q) {
  if (!candidates || !scores || !uniforms || !temperature || !out_path ||
      !out_q) {
    return false;
  }
  *out_path = nullptr;
  *out_q = nullptr;
  try {
    if (default_device() != Device::gpu) {
      return false;
    }
    const auto& candidate_ids = *reinterpret_cast<array*>(candidates);
    const auto& score_table = *reinterpret_cast<array*>(scores);
    const auto& draws = *reinterpret_cast<array*>(uniforms);
    const auto& temp = *reinterpret_cast<array*>(temperature);
    if (candidate_ids.dtype() != int32 || score_table.dtype() != float32 ||
        draws.dtype() != float32 || temp.dtype() != float32 ||
        candidate_ids.ndim() != 3 || score_table.ndim() != 3 ||
        draws.ndim() != 1 || temp.size() != 1 || candidate_ids.shape(0) != 1) {
      return false;
    }
    const int length = candidate_ids.shape(1);
    const int top_k = candidate_ids.shape(2);
    if (length < 1 || top_k < 1 || top_k > 64 ||
        score_table.shape() != Shape{length, top_k, top_k} ||
        draws.shape(0) != length) {
      return false;
    }
    auto outputs = array::make_arrays(
        {{length}, {length, top_k}}, {int32, float32},
        std::make_shared<DFlash2SampledPathCuda>(to_stream(Device::gpu)),
        {candidate_ids, score_table, draws, temp});
    auto path = std::make_unique<array>(std::move(outputs[0]));
    auto q = std::make_unique<array>(std::move(outputs[1]));
    *out_path = reinterpret_cast<mlx_array*>(path.release());
    *out_q = reinterpret_cast<mlx_array*>(q.release());
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("dflash2_sampled_path_cuda", e.what());
    return false;
  }
}

}  // namespace
}  // namespace mlx::core

extern "C" bool mlx_dflash2_sampled_path_cuda(mlx_array* candidates,
                                              mlx_array* scores,
                                              mlx_array* uniforms,
                                              mlx_array* temperature,
                                              mlx_array** out_path,
                                              mlx_array** out_q) {
  return mlx::core::sampled_path_cuda(candidates, scores, uniforms, temperature,
                                      out_path, out_q);
}
#else
extern "C" bool mlx_dflash2_sampled_path_cuda(mlx_array*, mlx_array*,
                                              mlx_array*, mlx_array*,
                                              mlx_array** out_path,
                                              mlx_array** out_q) {
  if (out_path) *out_path = nullptr;
  if (out_q) *out_q = nullptr;
  return false;
}
#endif
