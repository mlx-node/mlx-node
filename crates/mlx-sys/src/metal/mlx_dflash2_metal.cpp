#include "mlx_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/fast_primitives.h"
#endif

// DFlash2 candidate selector top-K: replaces `argpartition` (full multi-block
// merge sort over the vocab) with a sharded register top-16 scan plus a
// one-simdgroup merge. See metal/common/dflash2_topk16_*.metal.inc — the
// algorithm is adapted from Splash's draft selector (Apache-2.0).
//
// Contract: `logits` is a contiguous [rows, vocab] (or [1, rows, vocab])
// float/bf16/f16 tensor. Outputs are `ids` int32 [rows, 16] and `values`
// float32 [rows, 16], both ASCENDING by value — the same order
// `argpartition(-16).slice(-16..)` produces.

namespace {

#ifdef MLX_NODE_METAL_ENABLED
constexpr int kTopK = 16;
constexpr int kShards = 8;
constexpr int kScanThreads = 256;
constexpr int kSimdWidth = 32;

// Inspect the exact generated pipeline used by CustomKernel::eval_gpu. This
// compiles/caches shader metadata but never evaluates arrays or encodes work.
// The launch sizes are algorithm contracts, not device-performance choices.
bool selector_pipeline_supported(const array& output, int required_threads) {
  if (!output.has_primitive())
    throw std::runtime_error("selector output is missing its custom primitive");
  auto* custom =
      dynamic_cast<mlx::core::fast::CustomKernel*>(&output.primitive());
  if (!custom)
    throw std::runtime_error("selector output is not a CustomKernel");
  const auto state = custom->state();
  const auto& name = std::get<0>(state);
  const auto& source = std::get<1>(state);
  const auto source_hash = std::get<2>(state);
  const auto& [tx, ty, tz] = std::get<4>(state);
  const auto compile_options = std::get<11>(state);
  if (tx != required_threads || ty != 1 || tz != 1)
    throw std::runtime_error("selector threadgroup violates its algorithm contract");
  auto& device = mlx::core::metal::device(custom->stream().device);
  // Matches CustomKernel::eval_gpu's library key (`{name}_{source_hash:x}_{compile_options}`);
  // any other key compiles the source a second time.
  char lib_suffix[48];
  std::snprintf(lib_suffix, sizeof(lib_suffix), "_%zx_%d", source_hash,
                compile_options);
  const std::string lib_name = name + lib_suffix;
  auto* library = device.get_library(
      lib_name, mlx::core::fast::CompileOptions(compile_options),
      [&source] { return mlx::core::metal::utils() + source; });
  auto* pipeline = device.get_kernel(name, library);
  const bool supported = pipeline->threadExecutionWidth() == kSimdWidth &&
      pipeline->maxTotalThreadsPerThreadgroup() >= required_threads &&
      pipeline->staticThreadgroupMemoryLength() <=
          device.mtl_device()->maxThreadgroupMemoryLength();
  if (!supported) {
    std::cerr << "dflash2 topk16 unsupported pipeline " << name
              << ": SIMD width=" << pipeline->threadExecutionWidth()
              << " (requires " << kSimdWidth << "), max threads="
              << pipeline->maxTotalThreadsPerThreadgroup()
              << " (requires " << required_threads << "), static memory="
              << pipeline->staticThreadgroupMemoryLength()
              << ", device memory=" << device.mtl_device()->maxThreadgroupMemoryLength()
              << std::endl;
  }
  return supported;
}

bool selector_pipelines_supported(const array& scan, const array& merge,
                                  mlx::core::Dtype dtype, int vocab) {
  auto& device = mlx::core::metal::device(scan.primitive().stream().device);
  // These private kernel names/sources/options are immutable. After validating
  // nonempty rows and vocab >= 16, generated input address spaces are always
  // device pointers; only dtype and vocab specialize their source. Row count
  // changes the grid, not source or threadgroup. Cache by actual device too,
  // avoiding source-string copies and pipeline lookup on every proposal.
  struct Entry {
    MTL::Device* device;
    mlx::core::Dtype dtype;
    int vocab;
    bool supported;
  };
  static std::mutex mutex;
  static std::vector<Entry> cache;
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto& entry : cache) {
    if (entry.device == device.mtl_device() && entry.dtype == dtype &&
        entry.vocab == vocab)
      return entry.supported;
  }
  const bool supported = selector_pipeline_supported(scan, kScanThreads) &&
      selector_pipeline_supported(merge, kSimdWidth);
  cache.push_back({device.mtl_device(), dtype, vocab, supported});
  return supported;
}

const char* topk16_header =
#include "metal/common/topk16_helpers.metal.inc"
    ;

const char* dflash2_conv_source =
#include "metal/common/dflash2_conv.metal.inc"
    ;

#include "metal/common/dflash2_select_tree.metal.inc"

bool select_tree_pipeline_supported(const array& output,
                                    mlx::core::Dtype lookup_tokens_dtype,
                                    bool intercepts_const) {
  auto& device = mlx::core::metal::device(output.primitive().stream().device);
  struct Entry {
    MTL::Device* device;
    mlx::core::Dtype lookup_tokens_dtype;
    bool intercepts_const;
    bool supported;
  };
  static std::mutex mutex;
  static std::vector<Entry> cache;
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto& entry : cache) {
    if (entry.device == device.mtl_device() &&
        entry.lookup_tokens_dtype == lookup_tokens_dtype &&
        entry.intercepts_const == intercepts_const) {
      return entry.supported;
    }
  }
  const bool supported = selector_pipeline_supported(output, 128);
  cache.push_back(
      {device.mtl_device(), lookup_tokens_dtype, intercepts_const, supported});
  return supported;
}

// Native `fast::Custom` primitive for `dflash2_selector_edges` that binds
// the two resident `[vocab, 256]` BF16 codebooks with 0 CB budget charge
// (avoiding MLX's 52.4M-element Metal command-buffer split when both 51.7M-elem
// codebooks are bound in one kernel).
struct SelectorEdgesParams {
  uint32_t vocab;
  float softcap;
  uint32_t length;
};
static_assert(sizeof(SelectorEdgesParams) == 12, "SelectorEdgesParams layout");

inline mlx::core::array selector_edges_zero_budget_alias(
    const mlx::core::array& arr) {
  mlx::core::array view(mlx::core::Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(
      arr, mlx::core::Strides{1}, arr.flags(), /*data_size=*/0, /*offset=*/0);
  return view;
}

inline mlx::core::array selector_edges_row_contiguous(
    const mlx::core::array& input,
    const mlx::core::Stream& s,
    mlx::core::metal::CommandEncoder& enc) {
  if (input.flags().row_contiguous) {
    return input;
  }
  mlx::core::array contiguous(input.shape(), input.dtype(), nullptr, {});
  contiguous.set_data(mlx::core::allocator::malloc(contiguous.nbytes()));
  mlx::core::copy_gpu(input, contiguous, mlx::core::CopyType::General, s);
  enc.add_temporary(contiguous);
  return contiguous;
}

MTL::ComputePipelineState* selector_edges_pipeline(
    mlx::core::metal::Device& device) {
  auto* library = device.get_library("mlx_node_dflash2_selector_edges", [] {
    return std::string(R"(
#include <metal_stdlib>
using namespace metal;

struct SelectorEdgesParams {
  uint vocab;
  float softcap;
  uint length;
};

[[kernel]] void mlx_node_dflash2_selector_edges(
    device const int* candidates [[buffer(0)]],
    device const float* unary [[buffer(1)]],
    device const bfloat* hidden [[buffer(2)]],
    device const bfloat* predecessor [[buffer(3)]],
    device const bfloat* successor [[buffer(4)]],
    device const int* anchor [[buffer(5)]],
    constant SelectorEdgesParams& params [[buffer(6)]],
    device float* scores [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
  const uint predecessor_shape[1] = { params.vocab };
  const float softcap[1] = { params.softcap };
  const uint seq_length = params.length;
)") +
#include "metal/common/dflash2_selector_edges.metal.inc"
        + "\n}\n";
  });
  return device.get_kernel("mlx_node_dflash2_selector_edges", library);
}

bool selector_edges_pipeline_supported(mlx::core::metal::Device& device) {
  auto* mtl_dev = device.mtl_device();
  static std::mutex mutex;
  static std::vector<std::pair<MTL::Device*, bool>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = std::find_if(
      cache.begin(), cache.end(),
      [mtl_dev](const auto& item) { return item.first == mtl_dev; });
  if (it != cache.end()) {
    return it->second;
  }
  auto* pipe = selector_edges_pipeline(device);
  const bool valid = pipe != nullptr &&
      pipe->threadExecutionWidth() == kSimdWidth &&
      pipe->maxTotalThreadsPerThreadgroup() >= 256 &&
      pipe->staticThreadgroupMemoryLength() <=
          mtl_dev->maxThreadgroupMemoryLength();
  if (!valid && pipe != nullptr) {
    std::cerr << "dflash2_selector_edges unsupported pipeline: SIMD width="
              << pipe->threadExecutionWidth() << " (requires " << kSimdWidth
              << "), max threads=" << pipe->maxTotalThreadsPerThreadgroup()
              << " (requires 256), static memory="
              << pipe->staticThreadgroupMemoryLength() << ", device memory="
              << mtl_dev->maxThreadgroupMemoryLength() << std::endl;
  }
  cache.emplace_back(mtl_dev, valid);
  return valid;
}

class DFlash2SelectorEdges final : public mlx::core::fast::Custom {
 public:
  DFlash2SelectorEdges(mlx::core::Stream s, float softcap, bool batched)
      : Custom(
            s,
            [](std::vector<mlx::core::array>) -> std::vector<mlx::core::array> {
              throw std::runtime_error("DFlash2SelectorEdges has no fallback");
            }),
        softcap_(softcap),
        batched_(batched) {}

  DEFINE_NAME(DFlash2SelectorEdges)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* o = dynamic_cast<const DFlash2SelectorEdges*>(&other);
    return o != nullptr && softcap_ == o->softcap_ && batched_ == o->batched_;
  }

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override {
    if (batched_) {
      return {mlx::core::Shape{
          inputs[0].shape(0), inputs[0].shape(1), 16, 16}};
    }
    return {mlx::core::Shape{inputs[0].shape(1), 16, 16}};
  }

  void eval_cpu(
      const std::vector<mlx::core::array>&,
      std::vector<mlx::core::array>&) override {
    throw std::runtime_error("DFlash2SelectorEdges requires Metal");
  }

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override {
    using namespace mlx::core;
    if (inputs.size() != 6 || outputs.size() != 1) {
      throw std::runtime_error(
          "DFlash2SelectorEdges: input/output count mismatch");
    }
    const auto& c_in = inputs[0];
    const auto& u_in = inputs[1];
    const auto& h_in = inputs[2];
    const auto& p_in = inputs[3];
    const auto& s_in = inputs[4];
    const auto& a_in = inputs[5];
    if (c_in.ndim() != 3 || c_in.dtype() != int32 || u_in.dtype() != float32 ||
        h_in.dtype() != bfloat16 || p_in.dtype() != bfloat16 ||
        s_in.dtype() != bfloat16 || a_in.dtype() != int32 ||
        c_in.shape(0) < 1 || c_in.shape(0) > 65535 || c_in.shape(1) < 1 ||
        c_in.shape(1) > 7 || c_in.shape(2) != 16 || u_in.shape() != c_in.shape() ||
        p_in.ndim() != 2 || p_in.shape(0) < 16 || p_in.shape(1) != 256 ||
        s_in.shape() != p_in.shape() || a_in.ndim() != 1 ||
        a_in.shape(0) != c_in.shape(0)) {
      throw std::invalid_argument(
          "DFlash2SelectorEdges: replay changed input contract");
    }
    const int batch = c_in.shape(0);
    const int length = c_in.shape(1);
    const bool valid_hidden = batched_
        ? (h_in.shape() == Shape{batch, length, 256})
        : (batch == 1 && h_in.shape() == Shape{length, 1, 256});
    if (!valid_hidden) {
      throw std::invalid_argument(
          "DFlash2SelectorEdges: replay changed hidden shape");
    }

    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const array c = selector_edges_row_contiguous(c_in, s, enc);
    const array u = selector_edges_row_contiguous(u_in, s, enc);
    const array h = selector_edges_row_contiguous(h_in, s, enc);
    const array p = selector_edges_row_contiguous(p_in, s, enc);
    const array succ = selector_edges_row_contiguous(s_in, s, enc);
    const array a = selector_edges_row_contiguous(a_in, s, enc);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));

    auto* pipe = selector_edges_pipeline(device);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(c, 0);
    enc.set_input_array(u, 1);
    enc.set_input_array(h, 2);
    // Resident dense BF16 codebooks (`[202048, 256]` = 51.7M elems each) are
    // sparsely indexed by at most ~112 candidate IDs; bind with 0 CB budget so
    // the pair never triggers a 52.4M-element Metal command-buffer split.
    if (p.buffer().ptr() == p_in.buffer().ptr()) {
      enc.set_input_array_with_budget(selector_edges_zero_budget_alias(p), 3, 0);
    } else {
      enc.set_input_array(p, 3);
    }
    if (succ.buffer().ptr() == s_in.buffer().ptr()) {
      enc.set_input_array_with_budget(
          selector_edges_zero_budget_alias(succ), 4, 0);
    } else {
      enc.set_input_array(succ, 4);
    }
    enc.set_input_array(a, 5);
    const SelectorEdgesParams params{
        static_cast<uint32_t>(p.shape(0)),
        softcap_,
        static_cast<uint32_t>(length)};
    enc.set_bytes(params, 6);
    enc.set_output_array(outputs[0], 7);
    enc.dispatch_threadgroups(
        MTL::Size(static_cast<size_t>(length), 1, static_cast<size_t>(batch)),
        MTL::Size(256, 1, 1));
  }

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>&,
      const std::vector<mlx::core::array>&,
      const std::vector<int>&,
      const std::vector<mlx::core::array>&) override {
    throw std::runtime_error("DFlash2SelectorEdges is inference-only");
  }

 private:
  float softcap_;
  bool batched_;
};
#endif

} // namespace

static int dflash2_topk16_impl(mlx_array* logits, mlx_array** out_ids,
                               mlx_array** out_values) {
  if (!logits || !out_ids || !out_values)
    return 0;
  *out_ids = nullptr;
  *out_values = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu))
      return 0;
    const auto& in = *reinterpret_cast<array*>(logits);
    if (in.ndim() < 2)
      return 0;
    const int vocab = in.shape(-1);
    if (vocab < kTopK)
      return 0;
    const int rows = in.size() / vocab;
    if (rows < 1 || in.size() != rows * vocab)
      return 0;
    const auto dt = in.dtype();
    if (dt != mlx::core::bfloat16 && dt != mlx::core::float16 &&
        dt != mlx::core::float32)
      return 0;

    static auto scan = mlx::core::fast::metal_kernel(
        "dflash2_topk16_scan", {"logits"}, {"partial_ids", "partial_values"},
#include "metal/common/dflash2_topk16_scan.metal.inc"
        ,
        topk16_header);
    static auto merge = mlx::core::fast::metal_kernel(
        "dflash2_topk16_merge", {"partial_ids", "partial_values"},
        {"out_ids", "out_values"},
#include "metal/common/dflash2_topk16_merge.metal.inc"
        ,
        topk16_header);

    // `grid` is in threads: scan launches (rows × SHARDS) groups of 256,
    // merge launches one simdgroup per row.
    auto partials = scan({in},
                         {{rows * kShards * kTopK}, {rows * kShards * kTopK}},
                         {mlx::core::uint32, mlx::core::float32},
                         {kShards * kScanThreads, rows, 1},
                         {kScanThreads, 1, 1},
                         {{"T", dt}, {"VOCAB", vocab}, {"SHARDS", kShards}},
                         std::nullopt, false, mlx::core::Device::gpu);
    auto merged = merge(partials, {{rows, kTopK}, {rows, kTopK}},
                        {mlx::core::int32, mlx::core::float32},
                        {rows * kSimdWidth, 1, 1}, {kSimdWidth, 1, 1},
                        {{"SHARDS", kShards}},
                        std::nullopt, false, mlx::core::Device::gpu);
    if (!selector_pipelines_supported(partials[0], merged[0], dt, vocab))
      return 0;
    *out_ids =
        reinterpret_cast<mlx_array*>(new array(std::move(merged[0])));
    *out_values =
        reinterpret_cast<mlx_array*>(new array(std::move(merged[1])));
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_topk16 error: " << e.what() << std::endl;
    return -1;
  }
#else
  return 0;
#endif
}

namespace mlx_node_internal {

mlx_array* dflash2_selector_edges_metal(
    mlx_array* candidates, mlx_array* unary, mlx_array* hidden,
    mlx_array* predecessor, mlx_array* successor, mlx_array* anchor,
    float softcap) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  if (!candidates || !unary || !hidden || !predecessor || !successor || !anchor ||
      !mlx::core::metal::is_available() || !(default_device() == Device::gpu))
    return nullptr;
  try {
    const auto& c = *reinterpret_cast<array*>(candidates);
    const auto& u = *reinterpret_cast<array*>(unary);
    const auto& h = *reinterpret_cast<array*>(hidden);
    const auto& p = *reinterpret_cast<array*>(predecessor);
    const auto& s = *reinterpret_cast<array*>(successor);
    const auto& a = *reinterpret_cast<array*>(anchor);
    if (c.dtype() != int32 || u.dtype() != float32 || h.dtype() != bfloat16 ||
        p.dtype() != bfloat16 || s.dtype() != bfloat16 || a.dtype() != int32 ||
        c.ndim() != 3 || c.shape(0) < 1 || c.shape(0) > 65535 ||
        c.shape(2) != 16 || c.shape(1) < 1 || c.shape(1) > 7 ||
        u.shape() != c.shape() || p.ndim() != 2 || p.shape(0) < 16 ||
        p.shape(1) != 256 || s.shape() != p.shape() || a.ndim() != 1 ||
        a.shape(0) != c.shape(0))
      return nullptr;
    const int batch = c.shape(0);
    const int length = c.shape(1);
    const bool batched = batch > 1;
    if (batched) {
      if (h.shape() != Shape{batch, length, 256})
        return nullptr;
    } else if (h.shape() != Shape{length, 1, 256}) {
      return nullptr;
    }
    const float cap = (std::isfinite(softcap) && softcap > 0.0f) ? softcap : 0.0f;
    auto stream = default_stream(Device::gpu);
    auto& device = mlx::core::metal::device(stream.device);
    if (!selector_edges_pipeline_supported(device)) {
      return nullptr;
    }
    auto prim = std::make_shared<DFlash2SelectorEdges>(stream, cap, batched);
    Shape out_shape = batched ? Shape{batch, length, 16, 16} : Shape{length, 16, 16};
    auto output = array::make_arrays(
        {std::move(out_shape)},
        {float32},
        std::move(prim),
        {c, u, h, p, s, a});
    return reinterpret_cast<mlx_array*>(new array(std::move(output[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_selector_edges error: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)candidates;
  (void)unary;
  (void)hidden;
  (void)predecessor;
  (void)successor;
  (void)anchor;
  (void)softcap;
  return nullptr;
#endif
}

#ifdef MLX_NODE_METAL_ENABLED
std::optional<mlx::core::array> dflash2_conv_metal(
    const mlx::core::array& x_arr,
    const mlx::core::array& dyn_arr,
    const mlx::core::array& base_arr,
    int32_t side,
    int B,
    int L,
    int H,
    int K,
    int G) {
  auto side_arr = array(side, mlx::core::int32);
  auto L_arr = array(L, mlx::core::int32);
  std::vector<array> inputs = {x_arr, dyn_arr, base_arr, side_arr, L_arr};
  std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>> template_args = {
      {"InT", x_arr.dtype()},
      {"H", H},
      {"K", K},
      {"G", G},
  };

  static std::mutex conv_mutex;
  static std::optional<fast::CustomKernelFunction> conv_kernel;
  {
    std::lock_guard<std::mutex> lock(conv_mutex);
    if (!conv_kernel.has_value()) {
      conv_kernel = fast::metal_kernel(
          "dflash2_conv",
          {"x", "dyn", "base", "side", "Lp"},
          {"out"},
          dflash2_conv_source,
          "",
          /* ensure_row_contiguous */ true,
          /* atomic_outputs */ false);
    }
  }

  auto results = conv_kernel.value()(
      inputs,
      {x_arr.shape()},
      {x_arr.dtype()},
      std::make_tuple(H, L, B),               // grid
      std::make_tuple(256, 1, 1),             // threadgroup
      template_args,
      std::nullopt,
      false,
      mlx::core::default_stream(mlx::core::Device::gpu)
  );
  return std::move(results[0]);
}
#else
std::optional<mlx::core::array> dflash2_conv_metal(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    int32_t,
    int,
    int,
    int,
    int,
    int) {
  return std::nullopt;
}
#endif

}  // namespace mlx_node_internal

extern "C" bool mlx_dflash2_topk16(mlx_array* logits, mlx_array** out_ids,
                                   mlx_array** out_values) {
  return dflash2_topk16_impl(logits, out_ids, out_values) == 1;
}

// Test-only status: distinguish unsupported/invalid input from construction
// failure so a broken fused route cannot silently pass its parity regression.
extern "C" int mlx_dflash2_topk16_test(mlx_array* logits, mlx_array** out_ids,
                                       mlx_array** out_values) {
  return dflash2_topk16_impl(logits, out_ids, out_values);
}

// Collapse the dependent greedy predecessor walk from roughly four lazy MLX
// operations per proposal position to one Metal dispatch. The custom-kernel
// wrapper keeps inputs row-contiguous, inserting a lazy copy for transposed or
// strided views; well-formed production inputs are already contiguous.
extern "C" bool mlx_dflash2_greedy_path(mlx_array* candidates,
                                        mlx_array* scores,
                                        mlx_array** out_path) {
  if (!candidates || !scores || !out_path)
    return false;
  *out_path = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    const auto& candidate_ids = *reinterpret_cast<array*>(candidates);
    const auto& score_table = *reinterpret_cast<array*>(scores);
    if (candidate_ids.dtype() != mlx::core::int32 ||
        score_table.dtype() != mlx::core::float32 ||
        candidate_ids.ndim() != 3 || score_table.ndim() != 3 ||
        candidate_ids.shape(0) != 1)
      return false;

    const int length = candidate_ids.shape(1);
    const int top_k = candidate_ids.shape(2);
    if (length < 1 || top_k < 1 || top_k > 64 ||
        score_table.shape(0) != length ||
        score_table.shape(1) != top_k || score_table.shape(2) != top_k)
      return false;

    static auto greedy_path = mlx::core::fast::metal_kernel(
        "dflash2_greedy_path", {"candidates", "scores"}, {"path"},
#include "metal/common/dflash2_greedy_path.metal.inc"
    );
    auto outputs = greedy_path(
        {candidate_ids, score_table}, {{length}}, {mlx::core::int32},
        {1, 1, 1}, {1, 1, 1}, {}, std::nullopt, false,
        mlx::core::Device::gpu);
    *out_path = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_greedy_path error: " << e.what() << std::endl;
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_dflash2_greedy_path_confidence(mlx_array* candidates,
                                                   mlx_array* scores,
                                                   mlx_array** out_path,
                                                   mlx_array** out_confidence) {
  if (!candidates || !scores || !out_path || !out_confidence)
    return false;
  *out_path = nullptr;
  *out_confidence = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    const auto& candidate_ids = *reinterpret_cast<array*>(candidates);
    const auto& score_table = *reinterpret_cast<array*>(scores);
    if (candidate_ids.dtype() != mlx::core::int32 ||
        score_table.dtype() != mlx::core::float32 ||
        candidate_ids.ndim() != 3 || score_table.ndim() != 3 ||
        candidate_ids.shape(0) != 1)
      return false;

    const int length = candidate_ids.shape(1);
    const int top_k = candidate_ids.shape(2);
    if (length < 1 || top_k < 1 || top_k > 64 ||
        score_table.shape(0) != length ||
        score_table.shape(1) != top_k || score_table.shape(2) != top_k)
      return false;

    static auto greedy_path = mlx::core::fast::metal_kernel(
        "dflash2_greedy_path_confidence", {"candidates", "scores"}, {"path", "confidence"},
#include "metal/common/dflash2_greedy_path_confidence.metal.inc"
    );
    auto outputs = greedy_path(
        {candidate_ids, score_table}, {{length}, {length}}, {mlx::core::int32, mlx::core::float32},
        {1, 1, 1}, {1, 1, 1}, {}, std::nullopt, false,
        mlx::core::Device::gpu);
    auto path = std::make_unique<array>(std::move(outputs[0]));
    auto confidence = std::make_unique<array>(std::move(outputs[1]));
    *out_path = reinterpret_cast<mlx_array*>(path.release());
    *out_confidence = reinterpret_cast<mlx_array*>(confidence.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_greedy_path error: " << e.what() << std::endl;
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_dflash2_sampled_path(mlx_array* candidates,
                                         mlx_array* scores,
                                         mlx_array* uniforms,
                                         mlx_array* temperature,
                                         mlx_array** out_path,
                                         mlx_array** out_q) {
  if (!candidates || !scores || !uniforms || !temperature || !out_path || !out_q)
    return false;
  *out_path = nullptr;
  *out_q = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    const auto& candidate_ids = *reinterpret_cast<array*>(candidates);
    const auto& score_table = *reinterpret_cast<array*>(scores);
    const auto& draws = *reinterpret_cast<array*>(uniforms);
    const auto& temp = *reinterpret_cast<array*>(temperature);
    if (candidate_ids.dtype() != mlx::core::int32 ||
        score_table.dtype() != mlx::core::float32 ||
        draws.dtype() != mlx::core::float32 ||
        temp.dtype() != mlx::core::float32 || candidate_ids.ndim() != 3 ||
        score_table.ndim() != 3 || draws.ndim() != 1 || temp.size() != 1 ||
        candidate_ids.shape(0) != 1)
      return false;

    const int length = candidate_ids.shape(1);
    const int top_k = candidate_ids.shape(2);
    if (length < 1 || top_k < 1 || top_k > 64 ||
        score_table.shape(0) != length ||
        score_table.shape(1) != top_k || score_table.shape(2) != top_k ||
        draws.shape(0) != length)
      return false;

    static auto sampled_path = mlx::core::fast::metal_kernel(
        "dflash2_sampled_path", {"candidates", "scores", "uniforms", "temperature"},
        {"path", "q"},
#include "metal/common/dflash2_sampled_path.metal.inc"
    );
    auto outputs = sampled_path(
        {candidate_ids, score_table, draws, temp}, {{length}, {length, top_k}},
        {mlx::core::int32, mlx::core::float32}, {1, 1, 1}, {1, 1, 1}, {},
        std::nullopt, false, mlx::core::Device::gpu);
    auto path = std::make_unique<array>(std::move(outputs[0]));
    auto q = std::make_unique<array>(std::move(outputs[1]));
    *out_path = reinterpret_cast<mlx_array*>(path.release());
    *out_q = reinterpret_cast<mlx_array*>(q.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_sampled_path error: " << e.what() << std::endl;
    return false;
  }
#else
  return false;
#endif
}

extern "C" mlx_array* mlx_dflash2_verify_budget(mlx_array* confidence, mlx_array* parameters) {
  if (!confidence || !parameters) return nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    const auto& q = *reinterpret_cast<array*>(confidence);
    const auto& p = *reinterpret_cast<array*>(parameters);
    if (q.dtype() != mlx::core::float32 || p.dtype() != mlx::core::float32 ||
        q.ndim() != 1 || q.shape(0) != 7 || p.ndim() != 1 || p.shape(0) != 18)
      return nullptr;
    static auto kernel = mlx::core::fast::metal_kernel(
        "dflash2_verify_budget", {"confidence", "parameters"}, {"budget"},
#include "metal/common/dflash2_verify_budget.metal.inc"
    );
    auto outputs = kernel({q, p}, {{1}}, {mlx::core::int32},
                          {1, 1, 1}, {1, 1, 1}, {}, std::nullopt, false,
                          mlx::core::Device::gpu);
    return reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_verify_budget error: " << e.what() << std::endl;
    return nullptr;
  }
#else
  return nullptr;
#endif
}

extern "C" bool mlx_dflash2_select_tree_metal(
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
#ifdef MLX_NODE_METAL_ENABLED
  if (!outputs) {
    return false;
  }
  try {
    using namespace mlx::core;
    if (!candidates || !scores || !lookup_tokens || !lookup_rates ||
        !budget_intercepts || !mlx::core::metal::is_available() ||
        !(default_device() == Device::gpu)) {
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

    const uint32_t rates_by_agreement =
        (lr.ndim() == 2 && lr.shape(1) == 4) ? 1u : 0u;
    const uint32_t clamped_min_nodes =
        cost_enabled ? static_cast<uint32_t>(cost_min_nodes) : 1u;
    const uint32_t cost_flags =
        (cost_enabled ? 1u : 0u) |
        (cost_bucketed ? 2u : 0u) |
        ((clamped_min_nodes & 0xffu) << 8) |
        ((static_cast<uint32_t>(stop_count) & 0xffu) << 16);

    uint32_t params_u32[16] = {};
    params_u32[0] = static_cast<uint32_t>(L);
    params_u32[1] = anchor;
    params_u32[2] = static_cast<uint32_t>(lookup_len);
    params_u32[3] = static_cast<uint32_t>(max_nodes);
    params_u32[4] = static_cast<uint32_t>(max_depth);
    params_u32[5] = rates_by_agreement;
    params_u32[6] = anchor_pos;
    params_u32[7] = cost_flags;
    for (int i = 0; i < stop_count; ++i) {
      params_u32[8 + i] = stop_tokens[i];
    }

    float params_f32[8] = {};
    params_f32[0] = budget_slope;
    params_f32[1] = cost_enabled ? cost_base_ms : 0.0f;
    params_f32[2] = cost_enabled ? cost_slope_ms : 0.0f;

    array params_u32_arr(params_u32, Shape{16}, uint32);
    array params_f32_arr(params_f32, Shape{8}, float32);

    static auto kernel = mlx::core::fast::metal_kernel(
        "dflash2_select_tree",
        {"candidates", "scores", "lookup_tokens", "lookup_rates",
         "budget_intercepts", "params_u32", "params_f32"},
        {"out_tokens", "out_parent", "out_depths", "out_ancestors_mask",
         "out_conv_taps", "out_node_meta", "out_tree_rows", "out_offsets"},
        kDFlash2SelectTreeBody,
        kDFlash2SelectTreeHeader,
        /* ensure_row_contiguous */ true,
        /* atomic_outputs */ false);

    auto results = kernel(
        {c, s, lt, lr, bi, params_u32_arr, params_f32_arr},
        {{1, max_nodes},
         {max_nodes},
         {max_nodes},
         {max_nodes},
         {max_nodes, 4},
         {max_nodes, 4},
         {max_nodes, 2},
         {max_nodes}},
        {uint32, int32, int32, uint32, int32, float32, uint32, int32},
        {128, 1, 1},
        {128, 1, 1},
        {},
        std::nullopt,
        false,
        Device::gpu);

    if (!select_tree_pipeline_supported(
            results[0], lt.dtype(), bi.size() < 8)) {
      return false;
    }

    std::unique_ptr<array> owned[8];
    for (int i = 0; i < 8; ++i) {
      owned[i] = std::make_unique<array>(std::move(results[i]));
    }
    for (int i = 0; i < 8; ++i) {
      outputs[i] = reinterpret_cast<mlx_array*>(owned[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_dflash2_select_tree_metal error: " << e.what() << std::endl;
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
