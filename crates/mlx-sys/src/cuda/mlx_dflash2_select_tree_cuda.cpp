#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/primitives.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

namespace mlx::core {
namespace {

static const char dflash2_select_tree_source[] =
#include "cuda/dflash2_select_tree.cu.inc"
    ;

static constexpr const char* kDflash2SelectTreeEntries[] = {
    "mlx_dflash2_select_tree_cuda_kernel",
    "mlx_dflash2_select_tree_v2_cuda_kernel",
};

CUfunction dflash2_select_tree_kernel(cu::Device& device, std::string_view entry) {
  return cu::jit_bundled_kernel(
      device,
      "mlx_node_dflash2_select_tree",
      std::string_view(
          dflash2_select_tree_source, sizeof(dflash2_select_tree_source) - 1),
      kDflash2SelectTreeEntries,
      entry);
}

class DFlash2SelectTreeCuda : public Primitive {
public:
  DFlash2SelectTreeCuda(
      Stream stream, uint32_t anchor, int32_t lookup_len, int32_t max_nodes,
      int32_t max_depth, float budget_slope)
      : Primitive(stream),
        anchor_(anchor),
        lookup_len_(lookup_len),
        max_nodes_(max_nodes),
        max_depth_(max_depth),
        budget_slope_(budget_slope) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2SelectTreeCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& candidates = owned[0];
    const auto& scores = owned[1];
    const auto& lookup_tokens = owned[2];
    const auto& lookup_rates = owned[3];
    const auto& budget_intercepts = owned[4];

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    for (auto& out : outputs) {
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      encoder.set_output_array(out);
    }

    const int32_t slots = static_cast<int32_t>(candidates.shape(1));
    const int32_t rates_by_agreement =
        (lookup_rates.ndim() == 2 && lookup_rates.shape(1) == 4) ? 1 : 0;

    auto kernel = dflash2_select_tree_kernel(
        encoder.device(), "mlx_dflash2_select_tree_cuda_kernel");
    cu::KernelArgs args;
    args.append(candidates);
    args.append(scores);
    args.append(lookup_tokens);
    args.append(lookup_rates);
    args.append(budget_intercepts);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append(outputs[3]);
    args.append(outputs[4]);
    args.append(outputs[5]);
    args.append<int32_t>(slots);
    args.append<uint32_t>(anchor_);
    args.append<int32_t>(lookup_len_);
    args.append<int32_t>(max_nodes_);
    args.append<int32_t>(max_depth_);
    args.append<float>(budget_slope_);
    args.append<int32_t>(rates_by_agreement);
    encoder.add_kernel_node_raw(
        kernel, dim3(1), dim3(128), {}, 0, args.args());
  }

  DEFINE_NAME(DFlash2SelectTreeCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const DFlash2SelectTreeCuda*>(&other);
    if (!rhs) {
      return false;
    }
    uint32_t lhs_bits = 0, rhs_bits = 0;
    std::memcpy(&lhs_bits, &budget_slope_, sizeof(lhs_bits));
    std::memcpy(&rhs_bits, &rhs->budget_slope_, sizeof(rhs_bits));
    return anchor_ == rhs->anchor_ &&
        lookup_len_ == rhs->lookup_len_ &&
        max_nodes_ == rhs->max_nodes_ &&
        max_depth_ == rhs->max_depth_ &&
        lhs_bits == rhs_bits;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {
        {1, max_nodes_},
        {max_nodes_},
        {max_nodes_},
        {max_nodes_},
        {max_nodes_, 4},
        {max_nodes_, 4},
    };
  }

private:
  uint32_t anchor_;
  int32_t lookup_len_;
  int32_t max_nodes_;
  int32_t max_depth_;
  float budget_slope_;
};

struct DFlash2SelectTreeV2Params {
  int32_t slots;
  uint32_t anchor;
  uint32_t anchor_pos;
  int32_t lookup_len;
  int32_t max_nodes;
  int32_t max_depth;
  float budget_slope;
  int32_t rates_by_agreement;
  uint32_t cost_flags;
  float cost_base_ms;
  float cost_slope_ms;
  uint32_t _pad0;
  uint32_t stop_tokens[8];
};
static_assert(sizeof(DFlash2SelectTreeV2Params) == 80);

class DFlash2SelectTreeV2Cuda final : public Primitive {
public:
  DFlash2SelectTreeV2Cuda(
      Stream stream,
      uint32_t anchor,
      uint32_t anchor_pos,
      int32_t lookup_len,
      int32_t max_nodes,
      int32_t max_depth,
      float budget_slope,
      bool cost_enabled,
      float cost_base_ms,
      float cost_slope_ms,
      int32_t cost_min_nodes,
      bool cost_bucketed,
      std::array<uint32_t, 8> stop_tokens,
      int32_t stop_count)
      : Primitive(stream),
        anchor_(anchor),
        anchor_pos_(anchor_pos),
        lookup_len_(lookup_len),
        max_nodes_(max_nodes),
        max_depth_(max_depth),
        budget_slope_(budget_slope),
        cost_enabled_(cost_enabled),
        cost_base_ms_(cost_enabled ? cost_base_ms : 0.0f),
        cost_slope_ms_(cost_enabled ? cost_slope_ms : 0.0f),
        cost_min_nodes_(cost_enabled ? cost_min_nodes : 1),
        cost_bucketed_(cost_enabled && cost_bucketed),
        stop_tokens_(stop_tokens),
        stop_count_(stop_count) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2SelectTreeV2Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& candidates = owned[0];
    const auto& scores = owned[1];
    const auto& lookup_tokens = owned[2];
    const auto& lookup_rates = owned[3];
    const auto& budget_intercepts = owned[4];

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    for (auto& out : outputs) {
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      encoder.set_output_array(out);
    }

    const int32_t slots = static_cast<int32_t>(candidates.shape(1));
    const int32_t rates_by_agreement =
        (lookup_rates.ndim() == 2 && lookup_rates.shape(1) == 4) ? 1 : 0;
    const uint32_t cost_flags =
        (cost_enabled_ ? 1u : 0u) |
        (cost_bucketed_ ? 2u : 0u) |
        ((static_cast<uint32_t>(cost_min_nodes_) & 0xffu) << 8) |
        ((static_cast<uint32_t>(stop_count_) & 0xffu) << 16);

    DFlash2SelectTreeV2Params params{};
    params.slots = slots;
    params.anchor = anchor_;
    params.anchor_pos = anchor_pos_;
    params.lookup_len = lookup_len_;
    params.max_nodes = max_nodes_;
    params.max_depth = max_depth_;
    params.budget_slope = budget_slope_;
    params.rates_by_agreement = rates_by_agreement;
    params.cost_flags = cost_flags;
    params.cost_base_ms = cost_base_ms_;
    params.cost_slope_ms = cost_slope_ms_;
    params._pad0 = 0u;
    for (int i = 0; i < 8; ++i) {
      params.stop_tokens[i] = stop_tokens_[static_cast<size_t>(i)];
    }

    auto kernel = dflash2_select_tree_kernel(
        encoder.device(), "mlx_dflash2_select_tree_v2_cuda_kernel");
    cu::KernelArgs args;
    args.append(candidates);
    args.append(scores);
    args.append(lookup_tokens);
    args.append(lookup_rates);
    args.append(budget_intercepts);
    for (int i = 0; i < 8; ++i) {
      args.append(outputs[static_cast<size_t>(i)]);
    }
    args.append_ptr(&params);
    encoder.add_kernel_node_raw(
        kernel, dim3(1), dim3(128), {}, 0, args.args());
  }

  DEFINE_NAME(DFlash2SelectTreeV2Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const DFlash2SelectTreeV2Cuda*>(&other);
    if (!rhs) {
      return false;
    }
    auto bits = [](float f) -> uint32_t {
      uint32_t b = 0;
      std::memcpy(&b, &f, sizeof(b));
      return b;
    };
    return anchor_ == rhs->anchor_ &&
        anchor_pos_ == rhs->anchor_pos_ &&
        lookup_len_ == rhs->lookup_len_ &&
        max_nodes_ == rhs->max_nodes_ &&
        max_depth_ == rhs->max_depth_ &&
        bits(budget_slope_) == bits(rhs->budget_slope_) &&
        cost_enabled_ == rhs->cost_enabled_ &&
        bits(cost_base_ms_) == bits(rhs->cost_base_ms_) &&
        bits(cost_slope_ms_) == bits(rhs->cost_slope_ms_) &&
        cost_min_nodes_ == rhs->cost_min_nodes_ &&
        cost_bucketed_ == rhs->cost_bucketed_ &&
        stop_count_ == rhs->stop_count_ &&
        stop_tokens_ == rhs->stop_tokens_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {
        {1, max_nodes_},
        {max_nodes_},
        {max_nodes_},
        {max_nodes_},
        {max_nodes_, 4},
        {max_nodes_, 4},
        {max_nodes_, 2},
        {max_nodes_},
    };
  }

private:
  uint32_t anchor_;
  uint32_t anchor_pos_;
  int32_t lookup_len_;
  int32_t max_nodes_;
  int32_t max_depth_;
  float budget_slope_;
  bool cost_enabled_;
  float cost_base_ms_;
  float cost_slope_ms_;
  int32_t cost_min_nodes_;
  bool cost_bucketed_;
  std::array<uint32_t, 8> stop_tokens_;
  int32_t stop_count_;
};

} // namespace

void precompile_dflash2_select_tree_v2_kernel(cu::Device& device) {
  (void)dflash2_select_tree_kernel(
      device, "mlx_dflash2_select_tree_v2_cuda_kernel");
}

} // namespace mlx::core

namespace mlx_node::muse_glimmer_cuda {

void precompile_dflash2_select_tree_module(mlx::core::cu::Device& device) {
  mlx::core::precompile_dflash2_select_tree_v2_kernel(device);
}

}  // namespace mlx_node::muse_glimmer_cuda
#endif

extern "C" bool mlx_dflash2_select_tree_cuda(
    mlx_array* candidates,
    mlx_array* scores,
    mlx_array* lookup_tokens,
    mlx_array* lookup_rates,
    mlx_array* budget_intercepts,
    uint32_t anchor,
    int32_t lookup_len,
    int32_t max_nodes,
    int32_t max_depth,
    float budget_slope,
    mlx_array** outputs) {
  if (outputs) {
    for (int i = 0; i < 6; ++i) {
      outputs[i] = nullptr;
    }
  }
#ifdef MLX_NODE_CUDA_ENABLED
  if (!outputs) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (!candidates || !scores || !lookup_tokens || !lookup_rates ||
        !budget_intercepts || default_device() != Device::gpu) {
      return false;
    }
    if (lookup_len < 0 || lookup_len > 15 || max_nodes < 1 || max_nodes > 16 ||
        max_depth < 0 || max_depth > 15 || !std::isfinite(budget_slope)) {
      return false;
    }
    const auto& c = *reinterpret_cast<array*>(candidates);
    const auto& s = *reinterpret_cast<array*>(scores);
    const auto& lt = *reinterpret_cast<array*>(lookup_tokens);
    const auto& lr = *reinterpret_cast<array*>(lookup_rates);
    const auto& bi = *reinterpret_cast<array*>(budget_intercepts);

    if (c.dtype() != int32 || c.ndim() != 3 || c.shape(0) != 1 ||
        c.shape(1) < 1 || c.shape(1) > 7 || c.shape(2) != 16) {
      return false;
    }
    const int L = c.shape(1);
    if (s.dtype() != float32 || s.shape() != Shape{L, 16, 16}) {
      return false;
    }
    if ((lt.dtype() != int32 && lt.dtype() != uint32) || lt.shape() != Shape{16}) {
      return false;
    }
    const bool valid_lr = lr.dtype() == float32 &&
        (lr.shape() == Shape{16} || lr.shape() == Shape{16, 4});
    if (!valid_lr) {
      return false;
    }
    if (bi.dtype() != float32 || (bi.shape() != Shape{8} && bi.shape() != Shape{7})) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        {{1, max_nodes},
         {max_nodes},
         {max_nodes},
         {max_nodes},
         {max_nodes, 4},
         {max_nodes, 4}},
        {uint32, int32, int32, uint32, int32, float32},
        std::make_shared<DFlash2SelectTreeCuda>(
            stream, anchor, lookup_len, max_nodes, max_depth, budget_slope),
        {c, s, lt, lr, bi});
    for (int i = 0; i < 6; ++i) {
      outputs[i] = reinterpret_cast<mlx_array*>(new array(std::move(results[i])));
    }
    return true;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlx_dflash2_select_tree_cuda: %s\n", error.what());
    return false;
  }
#else
  (void)candidates; (void)scores; (void)lookup_tokens; (void)lookup_rates;
  (void)budget_intercepts; (void)anchor; (void)lookup_len; (void)max_nodes;
  (void)max_depth; (void)budget_slope;
  return false;
#endif
}

extern "C" bool mlx_dflash2_select_tree_v2_cuda(
    mlx_array* candidates,
    mlx_array* scores,
    mlx_array* lookup_tokens,
    mlx_array* lookup_rates,
    mlx_array* budget_intercepts,
    uint32_t anchor,
    uint32_t anchor_pos,
    int32_t lookup_len,
    int32_t max_nodes,
    int32_t max_depth,
    float budget_slope,
    bool cost_enabled,
    float cost_base_ms,
    float cost_slope_ms,
    int32_t cost_min_nodes,
    bool cost_bucketed,
    const uint32_t* stop_tokens,
    int32_t stop_count,
    mlx_array** outputs) {
  if (outputs) {
    for (int i = 0; i < 8; ++i) {
      outputs[i] = nullptr;
    }
  }
#ifdef MLX_NODE_CUDA_ENABLED
  if (!outputs) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (!candidates || !scores || !lookup_tokens || !lookup_rates ||
        !budget_intercepts || !cu::is_available() ||
        default_device() != Device::gpu) {
      return false;
    }
    if (lookup_len < 0 || lookup_len > 15 || max_nodes < 1 || max_nodes > 16 ||
        max_depth < 0 || max_depth > 15 || !std::isfinite(budget_slope)) {
      return false;
    }
    const uint64_t max_row_depth = static_cast<uint64_t>(std::max(max_depth, 1));
    if (static_cast<uint64_t>(anchor_pos) + max_row_depth >
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    if (cost_enabled &&
        (!std::isfinite(cost_base_ms) || !std::isfinite(cost_slope_ms) ||
         cost_min_nodes < 1 || cost_min_nodes > 16)) {
      return false;
    }
    if (stop_count < 0 || stop_count > 8 ||
        (stop_count > 0 && stop_tokens == nullptr)) {
      return false;
    }

    const auto& c = *reinterpret_cast<array*>(candidates);
    const auto& s = *reinterpret_cast<array*>(scores);
    const auto& lt = *reinterpret_cast<array*>(lookup_tokens);
    const auto& lr = *reinterpret_cast<array*>(lookup_rates);
    const auto& bi = *reinterpret_cast<array*>(budget_intercepts);

    if (c.dtype() != int32 || c.ndim() != 3 || c.shape(0) != 1 ||
        c.shape(1) < 1 || c.shape(1) > 7 || c.shape(2) != 16) {
      return false;
    }
    const int L = c.shape(1);
    if (s.dtype() != float32 || s.shape() != Shape{L, 16, 16}) {
      return false;
    }
    if ((lt.dtype() != int32 && lt.dtype() != uint32) ||
        lt.shape() != Shape{16}) {
      return false;
    }
    const bool valid_lr = lr.dtype() == float32 &&
        (lr.shape() == Shape{16} || lr.shape() == Shape{16, 4});
    if (!valid_lr) {
      return false;
    }
    if (bi.dtype() != float32 ||
        (bi.shape() != Shape{8} && bi.shape() != Shape{7})) {
      return false;
    }

    std::array<uint32_t, 8> stop_arr{};
    for (int i = 0; i < stop_count; ++i) {
      stop_arr[static_cast<size_t>(i)] = stop_tokens[i];
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        {{1, max_nodes},
         {max_nodes},
         {max_nodes},
         {max_nodes},
         {max_nodes, 4},
         {max_nodes, 4},
         {max_nodes, 2},
         {max_nodes}},
        {uint32, int32, int32, uint32, int32, float32, uint32, int32},
        std::make_shared<DFlash2SelectTreeV2Cuda>(
            stream, anchor, anchor_pos, lookup_len, max_nodes, max_depth,
            budget_slope, cost_enabled, cost_base_ms, cost_slope_ms,
            cost_min_nodes, cost_bucketed, stop_arr, stop_count),
        {c, s, lt, lr, bi});

    std::unique_ptr<array> owned[8];
    for (int i = 0; i < 8; ++i) {
      owned[i] = std::make_unique<array>(std::move(results[static_cast<size_t>(i)]));
    }
    for (int i = 0; i < 8; ++i) {
      outputs[i] = reinterpret_cast<mlx_array*>(owned[i].release());
    }
    return true;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlx_dflash2_select_tree_v2_cuda: %s\n", error.what());
    return false;
  }
#else
  (void)candidates; (void)scores; (void)lookup_tokens; (void)lookup_rates;
  (void)budget_intercepts; (void)anchor; (void)anchor_pos; (void)lookup_len;
  (void)max_nodes; (void)max_depth; (void)budget_slope; (void)cost_enabled;
  (void)cost_base_ms; (void)cost_slope_ms; (void)cost_min_nodes;
  (void)cost_bucketed; (void)stop_tokens; (void)stop_count;
  return false;
#endif
}
