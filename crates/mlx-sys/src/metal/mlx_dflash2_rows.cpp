// The target rows of a sampled DFlash2 cycle on Metal
// (metal/sampling/dflash2_rows.metal; structure of Splash
// runtime/ops/Sampling.cpp addSelection, Apache-2.0): two dispatches for
// top_k in 1..=256 (`dflash2_rows_mass`, `dflash2_rows_select`) and
// full-vocabulary dispatches for top_k == 0 (`dflash2_rows_mass`, optional
// `dflash2_rows_full_search`, `dflash2_rows_full_ranges`,
// `dflash2_rows_full_finalize`).
#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/fast_primitives.h"
#include "mlx/transforms_impl.h"
#include "metal/sampling/abi.h"
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_paged_metallib.h"
#endif

namespace mlx::core::dflash2_rows {
#if !defined(MLX_NODE_METAL_ENABLED) && defined(MLX_NODE_CUDA_ENABLED)
bool cuda_launches();
bool cuda_launches_tree();
void eval_sampled_rows_cuda(
    const Stream& s, const Dflash2RowsParams& params,
    const std::vector<array>& inputs, std::vector<array>& outputs);
void eval_sampled_tree_rows_cuda(
    const Stream& s, const Dflash2RowsParams& params,
    const std::vector<array>& inputs, std::vector<array>& outputs);
#endif
namespace {

// MLX's sampler treats a temperature at or below this as greedy
// (GREEDY_TEMPERATURE_EPS in mlx_misc_ops.cpp).
constexpr float kGreedyTemperature = 1e-6f;
// A record holds token ids as floats.
constexpr int kMaximumVocabulary = 1 << 24;
constexpr int kMaximumRows = 64;

static_assert(sizeof(Dflash2RowsParams) == 9 * sizeof(uint32_t),
              "Dflash2RowsParams must remain 36 bytes for legacy ABI");
static_assert(sizeof(Dflash2RowsMetalParams) == 16 * sizeof(uint32_t),
              "Dflash2RowsMetalParams must be 64 bytes (16-byte aligned)");
static_assert(sizeof(Dflash2RowsMass) == 3 * sizeof(float),
              "Dflash2RowsMass matches [rows * shards, 3] float32");
static_assert(sizeof(Dflash2RowsRule) == 4 * sizeof(uint32_t),
              "Dflash2RowsRule matches [rows, 4] uint32");
static_assert(sizeof(Dflash2RowsRange) == 6 * sizeof(uint32_t),
              "Dflash2RowsRange matches [rows * ranges, 6] uint32");

#ifdef MLX_NODE_METAL_ENABLED
bool fits(metal::Device& device, MTL::ComputePipelineState* pipeline,
          NS::UInteger threads) {
  return pipeline->threadExecutionWidth() == 32 &&
      pipeline->maxTotalThreadsPerThreadgroup() >= threads &&
      pipeline->staticThreadgroupMemoryLength() <=
          device.mtl_device()->maxThreadgroupMemoryLength();
}
#endif

// A GPU of no Apple family (a hosted VM GPU) runs these kernels and returns
// zero records.
bool launches() {
#ifdef MLX_NODE_METAL_ENABLED
  static const bool launch = [] {
    try {
      if (!is_available(Device::gpu)) return false;
      auto& device = metal::device(Device::gpu);
      if (!device.mtl_device()->supportsFamily(MTL::GPUFamilyApple7)) return false;
      return fits(device, fast::paged::get_prebuilt_kernel(
                              device, "dflash2_rows", "mass", "dflash2_rows_mass"),
                  DFLASH2_ROWS_SHARD_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "mass_bf16",
                           "dflash2_rows_mass_bf16"),
               DFLASH2_ROWS_SHARD_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "select", "dflash2_rows_select"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "select_bf16",
                           "dflash2_rows_select_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "full_search",
                           "dflash2_rows_full_search"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "full_search_bf16",
                           "dflash2_rows_full_search_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "full_ranges",
                           "dflash2_rows_full_ranges"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "full_ranges_bf16",
                           "dflash2_rows_full_ranges_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "full_finalize",
                           "dflash2_rows_full_finalize"),
               DFLASH2_ROWS_FINALIZE_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "full_finalize_bf16",
                           "dflash2_rows_full_finalize_bf16"),
               DFLASH2_ROWS_FINALIZE_THREADS);
    } catch (const std::exception& e) {
      mlx_trace_native_error("dflash2_sampled_rows", e.what());
      return false;
    }
  }();
  return launch;
#elif defined(MLX_NODE_CUDA_ENABLED)
  return cuda_launches();
#else
  return false;
#endif
}

bool available() {
#if defined(MLX_NODE_METAL_ENABLED) || defined(MLX_NODE_CUDA_ENABLED)
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      launches();
#else
  return false;
#endif
}

bool supported_logits_dtype(Dtype dtype) {
#if defined(MLX_NODE_METAL_ENABLED) || defined(MLX_NODE_CUDA_ENABLED)
  return dtype == float32 || dtype == bfloat16;
#else
  (void)dtype;
  return false;
#endif
}

// logits [R, V] f32/bf16, uniforms [R] f32, and for D > 0 drafted
// rows: draft ids [D] i32, candidate ids [D, C] i32, candidate probabilities
// [D, C] f32.
bool supported(const std::vector<array>& a, int drafted, int top_k) {
  if (a.size() != (drafted > 0 ? 5 : 2)) return false;
  if (top_k < 0 || top_k > int(DFLASH2_ROWS_MAX_TOP_K)) return false;
  const auto& logits = a[0];
  if (logits.ndim() != 2 || !supported_logits_dtype(logits.dtype()) ||
      logits.shape(0) < 1 || logits.shape(0) > kMaximumRows ||
      logits.shape(1) < 1 || logits.shape(1) > kMaximumVocabulary)
    return false;
  const int rows = logits.shape(0);
  if (a[1].dtype() != float32 || a[1].ndim() != 1 || a[1].shape(0) != rows) return false;
  if (drafted == 0) return true;
  if (drafted < 0 || drafted > rows) return false;
  if (a[2].dtype() != int32 || a[2].ndim() != 1 || a[2].shape(0) != drafted) return false;
  if (a[3].dtype() != int32 || a[3].ndim() != 2 || a[3].shape(0) != drafted ||
      a[3].shape(1) < 1 || a[3].shape(1) > int(DFLASH2_ROWS_MAX_CANDIDATES))
    return false;
  return a[4].dtype() == float32 && a[4].shape() == a[3].shape();
}

class Dflash2SampledRows : public fast::Custom {
 public:
  Dflash2SampledRows(Stream s, Dflash2RowsParams params)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("DFlash2 sampled rows require Metal");
        }), params_(params) {}
  DEFINE_NAME(Dflash2SampledRows)
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Dflash2SampledRows&>(other);
    return std::memcmp(&params_, &rhs.params_, sizeof(params_)) == 0;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& a) override {
    return {{a[0].shape(0), int(DFLASH2_ROWS_RECORD)}};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2 sampled rows require Metal");
  }
  void eval_gpu(const std::vector<array>& a, std::vector<array>& outputs) override {
#ifdef MLX_NODE_METAL_ENABLED
    const int drafted = int(params_.drafted_rows);
    if (!supported(a, drafted, int(params_.top_k)) ||
        a[0].shape(0) != int(params_.rows) || a[0].shape(1) != int(params_.vocabulary) ||
        (drafted > 0 && a[3].shape(1) != int(params_.candidates)))
      throw std::invalid_argument("DFlash2 sampled rows replay changed its contract");
    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    std::vector<array> in;
    in.reserve(a.size());
    for (const auto& input : a) {
      if (input.flags().row_contiguous) {
        in.push_back(input);
        continue;
      }
      array contiguous(input.shape(), input.dtype(), nullptr, {});
      contiguous.set_data(allocator::malloc(contiguous.nbytes()));
      copy_gpu(input, contiguous, CopyType::General, s);
      enc.add_temporary(contiguous);
      in.push_back(std::move(contiguous));
    }
    const int rows = int(params_.rows);
    const bool bf16 = in[0].dtype() == bfloat16;
    array masses({rows * int(DFLASH2_ROWS_SHARDS), 3}, float32, nullptr, {});
    masses.set_data(allocator::malloc(masses.nbytes()));
    enc.add_temporary(masses);
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_rows", bf16 ? "mass_bf16" : "mass",
        bf16 ? "dflash2_rows_mass_bf16" : "dflash2_rows_mass"));
    enc.set_input_array(in[0], 0);
    enc.set_output_array(masses, 1);
    enc.set_bytes(params_, 2);
    enc.dispatch_threadgroups(MTL::Size(rows * DFLASH2_ROWS_SHARDS, 1, 1),
                              MTL::Size(DFLASH2_ROWS_SHARD_THREADS, 1, 1));
    if (params_.top_k > 0) {
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "select_bf16" : "select",
          bf16 ? "dflash2_rows_select_bf16" : "dflash2_rows_select"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      // A cycle with no drafted row reads none of the draft buffers.
      for (unsigned i = 0; i < 3; ++i)
        enc.set_input_array(drafted > 0 ? in[2 + i] : in[0], 2 + i);
      enc.set_input_array(in[1], 5);
      enc.set_output_array(out, 6);
      enc.set_bytes(params_, 7);
      enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
    } else {
      const bool has_rules = (params_.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
      array rules = in[0];
      if (has_rules) {
        rules = array({rows, 4}, uint32, nullptr, {});
        rules.set_data(allocator::malloc(rules.nbytes()));
        enc.add_temporary(rules);
        enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
            device, "dflash2_rows", bf16 ? "full_search_bf16" : "full_search",
            bf16 ? "dflash2_rows_full_search_bf16" : "dflash2_rows_full_search"));
        enc.set_input_array(in[0], 0);
        enc.set_input_array(masses, 1);
        enc.set_output_array(rules, 2);
        enc.set_bytes(params_, 3);
        enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                  MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
      }
      array ranges({rows * int(DFLASH2_ROWS_FULL_RANGES), 6}, uint32, nullptr, {});
      ranges.set_data(allocator::malloc(ranges.nbytes()));
      enc.add_temporary(ranges);
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "full_ranges_bf16" : "full_ranges",
          bf16 ? "dflash2_rows_full_ranges_bf16" : "dflash2_rows_full_ranges"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(rules, 2);
      enc.set_output_array(ranges, 3);
      enc.set_bytes(params_, 4);
      enc.dispatch_threadgroups(MTL::Size(rows * DFLASH2_ROWS_FULL_GROUPS, 1, 1),
                                MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "full_finalize_bf16" : "full_finalize",
          bf16 ? "dflash2_rows_full_finalize_bf16"
               : "dflash2_rows_full_finalize"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(rules, 2);
      enc.set_input_array(ranges, 3);
      // A cycle with no drafted row reads none of the draft buffers.
      for (unsigned i = 0; i < 3; ++i)
        enc.set_input_array(drafted > 0 ? in[2 + i] : in[0], 4 + i);
      enc.set_input_array(in[1], 7);
      enc.set_output_array(out, 8);
      enc.set_bytes(params_, 9);
      enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                MTL::Size(DFLASH2_ROWS_FINALIZE_THREADS, 1, 1));
    }
#elif defined(MLX_NODE_CUDA_ENABLED)
    const int drafted = int(params_.drafted_rows);
    if (!supported(a, drafted, int(params_.top_k)) ||
        a[0].shape(0) != int(params_.rows) || a[0].shape(1) != int(params_.vocabulary) ||
        (drafted > 0 && a[3].shape(1) != int(params_.candidates)))
      throw std::invalid_argument("DFlash2 sampled rows replay changed its contract");
    eval_sampled_rows_cuda(stream(), params_, a, outputs);
#else
    throw std::runtime_error("DFlash2 sampled rows require Metal or CUDA");
#endif
  }
 private:
  Dflash2RowsParams params_;
};

bool launches_tree() {
#ifdef MLX_NODE_METAL_ENABLED
  static const bool launch = [] {
    try {
      if (!launches()) return false;
      auto& device = metal::device(Device::gpu);
      return fits(device, fast::paged::get_prebuilt_kernel(
                              device, "dflash2_rows", "tree_select",
                              "dflash2_rows_tree_select"),
                  DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "tree_select_bf16",
                           "dflash2_rows_tree_select_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "tree_finalize",
                           "dflash2_rows_tree_finalize"),
               DFLASH2_ROWS_FINALIZE_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "tree_finalize_bf16",
                           "dflash2_rows_tree_finalize_bf16"),
               DFLASH2_ROWS_FINALIZE_THREADS);
    } catch (const std::exception& e) {
      mlx_trace_native_error("dflash2_sampled_tree_rows", e.what());
      return false;
    }
  }();
  return launch;
#elif defined(MLX_NODE_CUDA_ENABLED)
  return cuda_launches_tree();
#else
  return false;
#endif
}

bool available_tree() {
#if defined(MLX_NODE_METAL_ENABLED) || defined(MLX_NODE_CUDA_ENABLED)
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      launches_tree();
#else
  return false;
#endif
}

bool launches_tree_sparse() {
#ifdef MLX_NODE_METAL_ENABLED
  static const bool launch = [] {
    try {
      if (!is_available(Device::gpu)) return false;
      auto& device = metal::device(Device::gpu);
      if (!device.mtl_device()->supportsFamily(MTL::GPUFamilyApple7))
        return false;
      return fits(device, fast::paged::get_prebuilt_kernel(
                              device, "dflash2_rows", "tree_select_sparse",
                              "dflash2_rows_tree_select_sparse"),
                  32);
    } catch (const std::exception& e) {
      mlx_trace_native_error("dflash2_sampled_tree_rows_sparse", e.what());
      return false;
    }
  }();
  return launch;
#else
  return false;
#endif
}

bool available_tree_sparse() {
#ifdef MLX_NODE_METAL_ENABLED
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      launches_tree_sparse();
#else
  return false;
#endif
}

// top_ids [R, K] i32, top_vals [R, K] f32, masses [R, 3] u32,
// candidate_ids [R, C] i32, candidate_probabilities [R, C] f32,
// child_draws [R, 4] i32, child_uniforms [R, 4] f32, residual_uniforms [R] f32.
bool supported_tree_sparse(const std::vector<array>& a, int vocab, int top_k) {
  if (a.size() != 8) return false;
  if (vocab < 1 || vocab > kMaximumVocabulary) return false;
  if (top_k < 1 || top_k > int(DFLASH2_ROWS_MAX_TOP_K)) return false;
  const auto& top_ids = a[0];
  if (top_ids.ndim() != 2 || top_ids.dtype() != int32 ||
      top_ids.shape(0) < 1 || top_ids.shape(0) > kMaximumRows ||
      top_ids.shape(1) != top_k)
    return false;
  const int rows = top_ids.shape(0);
  if (a[1].dtype() != float32 || a[1].shape() != top_ids.shape()) return false;
  if (a[2].dtype() != uint32 || a[2].ndim() != 2 || a[2].shape(0) != rows ||
      a[2].shape(1) != 3)
    return false;
  if (a[3].dtype() != int32 || a[3].ndim() != 2 || a[3].shape(0) != rows ||
      a[3].shape(1) < 1 || a[3].shape(1) > int(DFLASH2_ROWS_MAX_CANDIDATES))
    return false;
  if (a[4].dtype() != float32 || a[4].shape() != a[3].shape()) return false;
  if (a[5].dtype() != int32 || a[5].ndim() != 2 || a[5].shape(0) != rows ||
      a[5].shape(1) != int(DFLASH2_ROWS_TREE_CHILDREN))
    return false;
  if (a[6].dtype() != float32 || a[6].shape() != a[5].shape()) return false;
  return a[7].dtype() == float32 && a[7].ndim() == 1 && a[7].shape(0) == rows;
}

class Dflash2SampledTreeRowsSparse : public fast::Custom {
 public:
  Dflash2SampledTreeRowsSparse(Stream s, Dflash2RowsParams params)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error(
              "DFlash2 sparse sampled tree rows require Metal");
        }),
        params_(params) {}
  DEFINE_NAME(Dflash2SampledTreeRowsSparse)
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Dflash2SampledTreeRowsSparse&>(other);
    return std::memcmp(&params_, &rhs.params_, sizeof(params_)) == 0;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& a) override {
    return {{a[0].shape(0)}};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2 sparse sampled tree rows require Metal");
  }
  void eval_gpu(const std::vector<array>& a,
                std::vector<array>& outputs) override {
#ifdef MLX_NODE_METAL_ENABLED
    if (!supported_tree_sparse(a, int(params_.vocabulary), int(params_.top_k)) ||
        a[0].shape(0) != int(params_.rows) ||
        a[3].shape(1) != int(params_.candidates))
      throw std::invalid_argument(
          "DFlash2 sparse sampled tree rows replay changed its contract");
    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    std::vector<array> in;
    in.reserve(a.size());
    for (const auto& input : a) {
      if (input.flags().row_contiguous) {
        in.push_back(input);
        continue;
      }
      array contiguous(input.shape(), input.dtype(), nullptr, {});
      contiguous.set_data(allocator::malloc(contiguous.nbytes()));
      copy_gpu(input, contiguous, CopyType::General, s);
      enc.add_temporary(contiguous);
      in.push_back(std::move(contiguous));
    }
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_rows", "tree_select_sparse",
        "dflash2_rows_tree_select_sparse"));
    for (unsigned i = 0; i < 8; ++i) {
      enc.set_input_array(in[i], i);
    }
    enc.set_output_array(out, 8);
    enc.set_bytes(params_, 9);
    enc.dispatch_threadgroups(MTL::Size(params_.rows, 1, 1),
                              MTL::Size(32, 1, 1));
#else
    (void)a;
    (void)outputs;
    throw std::runtime_error("DFlash2 sparse sampled tree rows require Metal");
#endif
  }

 private:
  Dflash2RowsParams params_;
};

// logits [R, V] f32 (or bf16 on CUDA), candidate_ids [R, C] i32,
// candidate_probabilities [R, C] f32, child_draws [R, 4] i32, child_uniforms
// [R, 4] f32, residual_uniforms [R] f32.
bool supported_tree(const std::vector<array>& a, int top_k) {
  if (a.size() != 6) return false;
  if (top_k < 0 || top_k > int(DFLASH2_ROWS_MAX_TOP_K)) return false;
  const auto& logits = a[0];
  if (logits.ndim() != 2 || !supported_logits_dtype(logits.dtype()) ||
      logits.shape(0) < 1 || logits.shape(0) > kMaximumRows ||
      logits.shape(1) < 1 || logits.shape(1) > kMaximumVocabulary)
    return false;
  const int rows = logits.shape(0);
  if (a[1].dtype() != int32 || a[1].ndim() != 2 || a[1].shape(0) != rows ||
      a[1].shape(1) < 1 || a[1].shape(1) > int(DFLASH2_ROWS_MAX_CANDIDATES))
    return false;
  if (a[2].dtype() != float32 || a[2].shape() != a[1].shape()) return false;
  if (a[3].dtype() != int32 || a[3].ndim() != 2 || a[3].shape(0) != rows ||
      a[3].shape(1) != int(DFLASH2_ROWS_TREE_CHILDREN))
    return false;
  if (a[4].dtype() != float32 || a[4].shape() != a[3].shape()) return false;
  return a[5].dtype() == float32 && a[5].ndim() == 1 && a[5].shape(0) == rows;
}

class Dflash2SampledTreeRows : public fast::Custom {
 public:
  Dflash2SampledTreeRows(Stream s, Dflash2RowsParams params)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("DFlash2 sampled tree rows require Metal");
        }), params_(params) {}
  DEFINE_NAME(Dflash2SampledTreeRows)
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Dflash2SampledTreeRows&>(other);
    return std::memcmp(&params_, &rhs.params_, sizeof(params_)) == 0;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& a) override {
    return {{a[0].shape(0)}};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2 sampled tree rows require Metal");
  }
  void eval_gpu(const std::vector<array>& a, std::vector<array>& outputs) override {
#ifdef MLX_NODE_METAL_ENABLED
    if (!supported_tree(a, int(params_.top_k)) ||
        a[0].shape(0) != int(params_.rows) ||
        a[0].shape(1) != int(params_.vocabulary) ||
        a[1].shape(1) != int(params_.candidates))
      throw std::invalid_argument(
          "DFlash2 sampled tree rows replay changed its contract");
    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    std::vector<array> in;
    in.reserve(a.size());
    for (const auto& input : a) {
      if (input.flags().row_contiguous) {
        in.push_back(input);
        continue;
      }
      array contiguous(input.shape(), input.dtype(), nullptr, {});
      contiguous.set_data(allocator::malloc(contiguous.nbytes()));
      copy_gpu(input, contiguous, CopyType::General, s);
      enc.add_temporary(contiguous);
      in.push_back(std::move(contiguous));
    }
    const int rows = int(params_.rows);
    const bool bf16 = in[0].dtype() == bfloat16;
    array masses({rows * int(DFLASH2_ROWS_SHARDS), 3}, float32, nullptr, {});
    masses.set_data(allocator::malloc(masses.nbytes()));
    enc.add_temporary(masses);
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_rows", bf16 ? "mass_bf16" : "mass",
        bf16 ? "dflash2_rows_mass_bf16" : "dflash2_rows_mass"));
    enc.set_input_array(in[0], 0);
    enc.set_output_array(masses, 1);
    enc.set_bytes(params_, 2);
    enc.dispatch_threadgroups(MTL::Size(rows * DFLASH2_ROWS_SHARDS, 1, 1),
                              MTL::Size(DFLASH2_ROWS_SHARD_THREADS, 1, 1));
    if (params_.top_k > 0) {
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "tree_select_bf16" : "tree_select",
          bf16 ? "dflash2_rows_tree_select_bf16" : "dflash2_rows_tree_select"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(in[1], 2);
      enc.set_input_array(in[2], 3);
      enc.set_input_array(in[3], 4);
      enc.set_input_array(in[4], 5);
      enc.set_input_array(in[5], 6);
      enc.set_output_array(out, 7);
      enc.set_bytes(params_, 8);
      enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
    } else {
      const bool has_rules = (params_.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
      array rules = in[0];
      if (has_rules) {
        rules = array({rows, 4}, uint32, nullptr, {});
        rules.set_data(allocator::malloc(rules.nbytes()));
        enc.add_temporary(rules);
        enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
            device, "dflash2_rows", bf16 ? "full_search_bf16" : "full_search",
            bf16 ? "dflash2_rows_full_search_bf16" : "dflash2_rows_full_search"));
        enc.set_input_array(in[0], 0);
        enc.set_input_array(masses, 1);
        enc.set_output_array(rules, 2);
        enc.set_bytes(params_, 3);
        enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                  MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
      }
      array ranges({rows * int(DFLASH2_ROWS_FULL_RANGES), 6}, uint32, nullptr, {});
      ranges.set_data(allocator::malloc(ranges.nbytes()));
      enc.add_temporary(ranges);
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "full_ranges_bf16" : "full_ranges",
          bf16 ? "dflash2_rows_full_ranges_bf16" : "dflash2_rows_full_ranges"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(rules, 2);
      enc.set_output_array(ranges, 3);
      enc.set_bytes(params_, 4);
      enc.dispatch_threadgroups(MTL::Size(rows * DFLASH2_ROWS_FULL_GROUPS, 1, 1),
                                MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "tree_finalize_bf16" : "tree_finalize",
          bf16 ? "dflash2_rows_tree_finalize_bf16"
               : "dflash2_rows_tree_finalize"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(rules, 2);
      enc.set_input_array(ranges, 3);
      enc.set_input_array(in[1], 4);
      enc.set_input_array(in[2], 5);
      enc.set_input_array(in[3], 6);
      enc.set_input_array(in[4], 7);
      enc.set_input_array(in[5], 8);
      enc.set_output_array(out, 9);
      enc.set_bytes(params_, 10);
      enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                MTL::Size(DFLASH2_ROWS_FINALIZE_THREADS, 1, 1));
    }
#elif defined(MLX_NODE_CUDA_ENABLED)
    if (!supported_tree(a, int(params_.top_k)) ||
        a[0].shape(0) != int(params_.rows) ||
        a[0].shape(1) != int(params_.vocabulary) ||
        a[1].shape(1) != int(params_.candidates))
      throw std::invalid_argument(
          "DFlash2 sampled tree rows replay changed its contract");
    eval_sampled_tree_rows_cuda(stream(), params_, a, outputs);
#else
    throw std::runtime_error("DFlash2 sampled tree rows require Metal or CUDA");
#endif
  }
 private:
  Dflash2RowsParams params_;
};

#ifdef MLX_NODE_METAL_ENABLED
bool launches_ar() {
  static const bool launch = [] {
    try {
      if (!is_available(Device::gpu)) return false;
      auto& device = metal::device(Device::gpu);
      if (!device.mtl_device()->supportsFamily(MTL::GPUFamilyApple7))
        return false;
      return fits(device, fast::paged::get_prebuilt_kernel(
                              device, "dflash2_rows", "ar_mass",
                              "dflash2_rows_ar_mass"),
                  DFLASH2_ROWS_SHARD_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_mass_bf16",
                           "dflash2_rows_ar_mass_bf16"),
               DFLASH2_ROWS_SHARD_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_select",
                           "dflash2_rows_ar_select"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_select_bf16",
                           "dflash2_rows_ar_select_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_full_search",
                           "dflash2_rows_ar_full_search"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_full_search_bf16",
                           "dflash2_rows_ar_full_search_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_full_ranges",
                           "dflash2_rows_ar_full_ranges"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_full_ranges_bf16",
                           "dflash2_rows_ar_full_ranges_bf16"),
               DFLASH2_ROWS_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_full_finalize",
                           "dflash2_rows_ar_full_finalize"),
               DFLASH2_ROWS_FINALIZE_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "ar_full_finalize_bf16",
                           "dflash2_rows_ar_full_finalize_bf16"),
               DFLASH2_ROWS_FINALIZE_THREADS) &&
          fits(device, fast::paged::get_prebuilt_kernel(
                           device, "dflash2_rows", "presence_bitmap_set_bit",
                           "presence_bitmap_set_bit"),
               1);
    } catch (const std::exception& e) {
      mlx_trace_native_error("metal_sample_ar", e.what());
      return false;
    }
  }();
  return launch;
}
#endif

bool available_ar() {
#ifdef MLX_NODE_METAL_ENABLED
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      metal::is_available() && launches_ar();
#else
  return false;
#endif
}

#ifdef MLX_NODE_METAL_ENABLED
class MetalSampleAR : public fast::Custom {
 public:
  MetalSampleAR(Stream s, Dflash2RowsMetalParams params)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("MetalSampleAR requires Metal");
        }),
        params_(params) {}
  DEFINE_NAME(MetalSampleAR)
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const MetalSampleAR&>(other);
    return std::memcmp(&params_, &rhs.params_, sizeof(params_)) == 0;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& a) override {
    return {{a[0].shape(0)}};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("MetalSampleAR requires Metal");
  }
  void eval_gpu(const std::vector<array>& a,
                std::vector<array>& outputs) override {
    const bool has_presence =
        (params_.flags & DFLASH2_ROWS_HAS_PRESENCE_BITMAP) != 0u;
    const bool has_pending =
        (params_.flags & DFLASH2_ROWS_HAS_PENDING_TOKEN) != 0u;
    const size_t expected_inputs =
        2u + (has_presence ? 1u : 0u) + (has_pending ? 1u : 0u);
    if (a.size() != expected_inputs || outputs.size() != 1u ||
        a[0].ndim() != 2 || !supported_logits_dtype(a[0].dtype()) ||
        a[0].shape(0) != int(params_.rows) ||
        a[0].shape(1) != int(params_.vocabulary) ||
        a[1].ndim() != 1 || a[1].dtype() != uint32 || a[1].shape(0) != 2) {
      throw std::invalid_argument("MetalSampleAR replay changed its contract");
    }
    size_t check_idx = 2u;
    if (has_presence) {
      const auto& bm = a[check_idx++];
      if (bm.ndim() != 1 || bm.dtype() != uint32 ||
          bm.shape(0) != int(params_.presence_words) || bm.shape(0) <= 0) {
        throw std::invalid_argument(
            "MetalSampleAR presence bitmap changed its contract");
      }
    }
    if (has_pending) {
      const auto& pend = a[check_idx++];
      if (pend.size() != 1 ||
          (pend.dtype() != uint32 && pend.dtype() != int32)) {
        throw std::invalid_argument(
            "MetalSampleAR pending token changed its contract");
      }
    }

    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    std::vector<array> in;
    in.reserve(a.size());
    for (const auto& input : a) {
      if (input.flags().row_contiguous) {
        in.push_back(input);
        continue;
      }
      array contiguous(input.shape(), input.dtype(), nullptr, {});
      contiguous.set_data(allocator::malloc(contiguous.nbytes()));
      copy_gpu(input, contiguous, CopyType::General, s);
      enc.add_temporary(contiguous);
      in.push_back(std::move(contiguous));
    }

    size_t aux_idx = 2u;
    const array& presence_arr = has_presence ? in[aux_idx++] : in[0];
    const array& pending_arr = has_pending ? in[aux_idx++] : in[0];
    const int rows = int(params_.rows);
    const bool bf16 = in[0].dtype() == bfloat16;

    array masses({rows * int(DFLASH2_ROWS_SHARDS), 3}, float32, nullptr, {});
    masses.set_data(allocator::malloc(masses.nbytes()));
    enc.add_temporary(masses);
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_rows", bf16 ? "ar_mass_bf16" : "ar_mass",
        bf16 ? "dflash2_rows_ar_mass_bf16" : "dflash2_rows_ar_mass"));
    enc.set_input_array(in[0], 0);
    enc.set_output_array(masses, 1);
    enc.set_bytes(params_, 2);
    enc.set_input_array(presence_arr, 3);
    enc.set_input_array(pending_arr, 4);
    enc.dispatch_threadgroups(MTL::Size(rows * DFLASH2_ROWS_SHARDS, 1, 1),
                              MTL::Size(DFLASH2_ROWS_SHARD_THREADS, 1, 1));

    if (params_.top_k > 0) {
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows", bf16 ? "ar_select_bf16" : "ar_select",
          bf16 ? "dflash2_rows_ar_select_bf16" : "dflash2_rows_ar_select"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(in[1], 2);
      enc.set_input_array(presence_arr, 3);
      enc.set_input_array(pending_arr, 4);
      enc.set_output_array(out, 5);
      enc.set_bytes(params_, 6);
      enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
    } else {
      const bool has_rules = (params_.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
      array rules = in[0];
      if (has_rules) {
        rules = array({rows, 4}, uint32, nullptr, {});
        rules.set_data(allocator::malloc(rules.nbytes()));
        enc.add_temporary(rules);
        enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
            device, "dflash2_rows",
            bf16 ? "ar_full_search_bf16" : "ar_full_search",
            bf16 ? "dflash2_rows_ar_full_search_bf16"
                 : "dflash2_rows_ar_full_search"));
        enc.set_input_array(in[0], 0);
        enc.set_input_array(masses, 1);
        enc.set_output_array(rules, 2);
        enc.set_bytes(params_, 3);
        enc.set_input_array(presence_arr, 4);
        enc.set_input_array(pending_arr, 5);
        enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                  MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
      }
      array ranges({rows * int(DFLASH2_ROWS_FULL_RANGES), 6}, uint32, nullptr, {});
      ranges.set_data(allocator::malloc(ranges.nbytes()));
      enc.add_temporary(ranges);
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows",
          bf16 ? "ar_full_ranges_bf16" : "ar_full_ranges",
          bf16 ? "dflash2_rows_ar_full_ranges_bf16"
               : "dflash2_rows_ar_full_ranges"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(rules, 2);
      enc.set_output_array(ranges, 3);
      enc.set_bytes(params_, 4);
      enc.set_input_array(presence_arr, 5);
      enc.set_input_array(pending_arr, 6);
      enc.dispatch_threadgroups(MTL::Size(rows * DFLASH2_ROWS_FULL_GROUPS, 1, 1),
                                MTL::Size(DFLASH2_ROWS_THREADS, 1, 1));
      enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
          device, "dflash2_rows",
          bf16 ? "ar_full_finalize_bf16" : "ar_full_finalize",
          bf16 ? "dflash2_rows_ar_full_finalize_bf16"
               : "dflash2_rows_ar_full_finalize"));
      enc.set_input_array(in[0], 0);
      enc.set_input_array(masses, 1);
      enc.set_input_array(rules, 2);
      enc.set_input_array(ranges, 3);
      enc.set_input_array(in[1], 4);
      enc.set_input_array(presence_arr, 5);
      enc.set_input_array(pending_arr, 6);
      enc.set_output_array(out, 7);
      enc.set_bytes(params_, 8);
      enc.dispatch_threadgroups(MTL::Size(rows, 1, 1),
                                MTL::Size(DFLASH2_ROWS_FINALIZE_THREADS, 1, 1));
    }
  }

 private:
  Dflash2RowsMetalParams params_;
};

// 1-thread GPU bit-set primitive for the presence-penalty bitmap.
// Donates `inputs[0]` in-place (`copy_shared_buffer`) whenever `is_donatable()`
// holds (zero allocations, zero copies, ordered on the Metal FIFO stream);
// transparently falls back to a ~31 KiB GPU copy-on-write whenever another live
// handle, unevaluated sibling node, or in-flight command buffer still retains
// `inputs[0]`.
class PresenceBitmapMark : public fast::Custom {
 public:
  PresenceBitmapMark(Stream s, uint32_t token_id)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("PresenceBitmapMark requires Metal");
        }),
        token_id_(token_id) {}
  DEFINE_NAME(PresenceBitmapMark)
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const PresenceBitmapMark&>(other);
    return token_id_ == rhs.token_id_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PresenceBitmapMark requires Metal");
  }
  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    if (inputs.size() != 1u || outputs.size() != 1u ||
        inputs[0].ndim() != 1 || inputs[0].dtype() != uint32) {
      throw std::invalid_argument(
          "PresenceBitmapMark expects a 1D uint32 bitmap");
    }
    const array& bitmap_in = inputs[0];
    array& out = outputs[0];
    auto& s = stream();
    if (bitmap_in.size() == 0u) {
      out.set_data(allocator::malloc(0));
      return;
    }
    if (bitmap_in.is_donatable() && bitmap_in.flags().row_contiguous) {
      out.copy_shared_buffer(bitmap_in);
    } else {
      const CopyType ct = (bitmap_in.data_size() == 1u)
          ? CopyType::Scalar
          : (bitmap_in.flags().row_contiguous ? CopyType::Vector
                                              : CopyType::General);
      copy_gpu(bitmap_in, out, ct, s);
    }
    const uint32_t words = static_cast<uint32_t>(out.shape(0));
    if ((token_id_ >> 5u) >= words) {
      return;
    }
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_rows", "presence_bitmap_set_bit",
        "presence_bitmap_set_bit"));
    enc.set_output_array(out, 0);
    enc.set_bytes(token_id_, 1);
    enc.set_bytes(words, 2);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
  }

 private:
  uint32_t token_id_;
};
#endif
}  // namespace

std::optional<array> metal_sample_ar_impl(
    const array& logits,
    const array* presence_bitmap,
    const array* pending_token,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    float presence_penalty,
    uint32_t suppressed_token_id,
    int sampler_mode) {
#ifdef MLX_NODE_METAL_ENABLED
  if (sampler_mode != 0) return std::nullopt;
  if (!std::isfinite(temperature) || temperature <= kGreedyTemperature) {
    return std::nullopt;
  }
  const float inv_temp = 1.0f / temperature;
  if (!std::isfinite(inv_temp)) return std::nullopt;
  if ((min_p > 0.0f && !std::isfinite(min_p)) ||
      !std::isfinite(presence_penalty)) {
    return std::nullopt;
  }
  if (!available_ar()) return std::nullopt;
  if (logits.ndim() < 1 || !supported_logits_dtype(logits.dtype())) {
    return std::nullopt;
  }
  const int vocab = logits.shape().back();
  if (vocab < 1 || vocab > kMaximumVocabulary) return std::nullopt;
  int64_t rows64 = 1;
  for (size_t d = 0; d + 1 < logits.ndim(); ++d) {
    const int64_t dim = logits.shape(static_cast<int>(d));
    if (dim < 1 || dim > int64_t(kMaximumRows) / rows64) {
      return std::nullopt;
    }
    rows64 *= dim;
  }
  const int rows = static_cast<int>(rows64);
  const int effective_top_k = (top_k > 0 && top_k < vocab) ? top_k : 0;
  if (effective_top_k > int(DFLASH2_ROWS_MAX_TOP_K)) return std::nullopt;

  Dflash2RowsMetalParams params{};
  params.vocabulary = static_cast<uint32_t>(vocab);
  params.rows = static_cast<uint32_t>(rows);
  params.drafted_rows = 0u;
  params.candidates = 0u;
  params.top_k = static_cast<uint32_t>(effective_top_k);
  if (top_p > 0.0f && top_p < 1.0f) {
    params.filters |= DFLASH2_ROWS_TOP_P;
    params.top_p_threshold = 1.0f - (top_p - 1e-7f);
  }
  if (min_p > 0.0f) {
    params.filters |= DFLASH2_ROWS_MIN_P;
    params.min_p = min_p;
  }
  if (effective_top_k == 0 &&
      ((params.filters & DFLASH2_ROWS_TOP_P) != 0u ||
       ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && min_p > 1.0f))) {
    params.filters |= DFLASH2_ROWS_HAS_RULES;
  }
  params.inverse_temperature = inv_temp;
  params.suppressed_token =
      (suppressed_token_id < static_cast<uint32_t>(vocab))
          ? suppressed_token_id
          : DFLASH2_ROWS_NO_TOKEN;
  params.flags = DFLASH2_ROWS_AR_UINT32_OUT;

  const bool penalty_active = presence_penalty != 0.0f;
  bool bind_presence = false;
  bool bind_pending = false;
  if (penalty_active && presence_bitmap != nullptr) {
    if (presence_bitmap->ndim() != 1 || presence_bitmap->dtype() != uint32 ||
        presence_bitmap->shape(0) < 0) {
      return std::nullopt;
    }
    if (presence_bitmap->shape(0) > 0) {
      bind_presence = true;
      params.flags |= DFLASH2_ROWS_HAS_PRESENCE_BITMAP;
      params.presence_words = static_cast<uint32_t>(presence_bitmap->shape(0));
    }
  }
  if (penalty_active && pending_token != nullptr) {
    if (pending_token->size() != 1 ||
        (pending_token->dtype() != uint32 && pending_token->dtype() != int32)) {
      return std::nullopt;
    }
    bind_pending = true;
    params.flags |= DFLASH2_ROWS_HAS_PENDING_TOKEN;
  }
  if (bind_presence || bind_pending) {
    params.presence_penalty = presence_penalty;
  }

  Stream s = to_stream(Device::gpu);
  array logits_2d =
      (logits.ndim() == 2) ? logits : reshape(logits, {rows, vocab}, s);
  array rng_key = random::KeySequence::default_().next(s);
  std::vector<array> inputs;
  inputs.reserve(4);
  inputs.push_back(std::move(logits_2d));
  inputs.push_back(std::move(rng_key));
  if (bind_presence) {
    inputs.push_back(*presence_bitmap);
  }
  if (bind_pending) {
    inputs.push_back(*pending_token);
  }
  array drawn(
      Shape{rows},
      uint32,
      std::make_shared<MetalSampleAR>(s, params),
      std::move(inputs));
  Shape out_shape(logits.shape().begin(), logits.shape().end() - 1);
  if (out_shape != drawn.shape()) {
    drawn = reshape(drawn, out_shape, s);
  }
  return drawn;
#else
  (void)logits;
  (void)presence_bitmap;
  (void)pending_token;
  (void)temperature;
  (void)top_k;
  (void)top_p;
  (void)min_p;
  (void)presence_penalty;
  (void)suppressed_token_id;
  (void)sampler_mode;
  return std::nullopt;
#endif
}
}  // namespace mlx::core::dflash2_rows

extern "C" bool mlx_metal_sample_ar_supported() {
  return mlx::core::dflash2_rows::available_ar();
}

extern "C" mlx_array* mlx_presence_bitmap_mark(
    mlx_array* bitmap_handle, uint32_t token_id) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    if (!bitmap_handle || !dflash2_rows::available_ar()) return nullptr;
    const auto& bitmap = *reinterpret_cast<array*>(bitmap_handle);
    if (bitmap.ndim() != 1 || bitmap.dtype() != uint32) return nullptr;
    Stream s = to_stream(Device::gpu);
    auto result = array(
        bitmap.shape(),
        uint32,
        std::make_shared<dflash2_rows::PresenceBitmapMark>(s, token_id),
        {bitmap});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_presence_bitmap_mark", e.what());
    return nullptr;
  }
#else
  (void)bitmap_handle;
  (void)token_id;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_metal_sample_with_presence(
    mlx_array* logits_handle,
    mlx_array* presence_bitmap_handle,
    mlx_array* pending_token_handle,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    float presence_penalty,
    uint32_t suppressed_token_id,
    int sampler_mode) {
  try {
    if (!logits_handle) return nullptr;
    const auto& logits = *reinterpret_cast<mlx::core::array*>(logits_handle);
    const auto* bitmap = presence_bitmap_handle
        ? reinterpret_cast<mlx::core::array*>(presence_bitmap_handle)
        : nullptr;
    const auto* pending = pending_token_handle
        ? reinterpret_cast<mlx::core::array*>(pending_token_handle)
        : nullptr;
    auto result = mlx::core::dflash2_rows::metal_sample_ar_impl(
        logits,
        bitmap,
        pending,
        temperature,
        top_k,
        top_p,
        min_p,
        presence_penalty,
        suppressed_token_id,
        sampler_mode);
    if (!result.has_value()) return nullptr;
    return reinterpret_cast<mlx_array*>(
        new mlx::core::array(std::move(*result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_metal_sample_with_presence", e.what());
    return nullptr;
  }
}


extern "C" bool mlx_dflash2_sampled_rows_supported() {
  return mlx::core::dflash2_rows::launches();
}

extern "C" bool mlx_dflash2_sampled_tree_supported() {
  return mlx::core::dflash2_rows::launches_tree();
}

extern "C" bool mlx_dflash2_sampled_tree_sparse_supported() {
  return mlx::core::dflash2_rows::launches_tree_sparse();
}

// 1: constructed; 0: not taken (no Metal, stale metallib without sparse kernel,
// or contract miss); -1: invalid argument or construction error.
// Consumes pre-selected `(top_ids [R, K] i32, top_vals [R, K] f32,
// masses [R, 3] u32)` directly without allocating or scanning `[R, V]` logits.
extern "C" int mlx_dflash2_sampled_tree_rows_sparse(
    mlx_array* top_ids, mlx_array* top_vals, mlx_array* masses, int vocab,
    mlx_array* candidate_ids, mlx_array* candidate_probabilities,
    mlx_array* child_draws, mlx_array* child_uniforms,
    mlx_array* residual_uniforms, float temperature, int top_k, float top_p,
    float min_p, mlx_array** output) {
  if (output) *output = nullptr;
  try {
    using namespace mlx::core;
    if (!top_ids || !top_vals || !masses || !candidate_ids ||
        !candidate_probabilities || !child_draws || !child_uniforms ||
        !residual_uniforms || !output || !std::isfinite(temperature) ||
        temperature <= dflash2_rows::kGreedyTemperature)
      return -1;
    if (!dflash2_rows::available_tree_sparse()) return 0;
    std::vector<array> a{*reinterpret_cast<array*>(top_ids),
                         *reinterpret_cast<array*>(top_vals),
                         *reinterpret_cast<array*>(masses),
                         *reinterpret_cast<array*>(candidate_ids),
                         *reinterpret_cast<array*>(candidate_probabilities),
                         *reinterpret_cast<array*>(child_draws),
                         *reinterpret_cast<array*>(child_uniforms),
                         *reinterpret_cast<array*>(residual_uniforms)};
    if (!dflash2_rows::supported_tree_sparse(a, vocab, top_k)) return 0;
    Dflash2RowsParams params{};
    params.vocabulary = static_cast<uint32_t>(vocab);
    params.rows = static_cast<uint32_t>(a[0].shape(0));
    params.drafted_rows = static_cast<uint32_t>(a[0].shape(0));
    params.candidates = static_cast<uint32_t>(a[3].shape(1));
    params.top_k = static_cast<uint32_t>(top_k);
    if (top_p > 0.0f && top_p < 1.0f) {
      params.filters |= DFLASH2_ROWS_TOP_P;
      params.top_p_threshold = 1.0f - (top_p - 1e-7f);
    }
    if (min_p > 0.0f) {
      params.filters |= DFLASH2_ROWS_MIN_P;
      params.min_p = min_p;
    }
    params.inverse_temperature = 1.0f / temperature;
    const Shape shape{a[0].shape(0)};
    auto result = array(
        shape, int32,
        std::make_shared<dflash2_rows::Dflash2SampledTreeRowsSparse>(
            to_stream(Device::gpu), params),
        std::move(a));
    *output = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return 1;
  } catch (const std::exception& e) {
    mlx_trace_native_error("dflash2_sampled_tree_rows_sparse", e.what());
    return -1;
  }
}

// 1: constructed; 0: not taken (no Metal, a GPU the kernels do not launch on,
// or a shape, dtype or top_k outside the kernels' contract); -1: invalid
// argument or construction error. Output is `[rows]` int32 drawn token per
// tree node (`-1` when a row has no selectable logit).
extern "C" int mlx_dflash2_sampled_tree_rows(
    mlx_array* logits, mlx_array* candidate_ids,
    mlx_array* candidate_probabilities, mlx_array* child_draws,
    mlx_array* child_uniforms, mlx_array* residual_uniforms, float temperature,
    int top_k, float top_p, float min_p, mlx_array** output) {
  if (output) *output = nullptr;
  try {
    using namespace mlx::core;
    if (!logits || !candidate_ids || !candidate_probabilities || !child_draws ||
        !child_uniforms || !residual_uniforms || !output ||
        !std::isfinite(temperature) ||
        temperature <= dflash2_rows::kGreedyTemperature)
      return -1;
    if (!dflash2_rows::available_tree()) return 0;
    std::vector<array> a{*reinterpret_cast<array*>(logits),
                         *reinterpret_cast<array*>(candidate_ids),
                         *reinterpret_cast<array*>(candidate_probabilities),
                         *reinterpret_cast<array*>(child_draws),
                         *reinterpret_cast<array*>(child_uniforms),
                         *reinterpret_cast<array*>(residual_uniforms)};
    if (!dflash2_rows::supported_tree(a, top_k)) return 0;
    Dflash2RowsParams params{};
    params.vocabulary = a[0].shape(1);
    params.rows = a[0].shape(0);
    params.drafted_rows = a[0].shape(0);
    params.candidates = a[1].shape(1);
    params.top_k = top_k;
    if (top_p > 0.0f && top_p < 1.0f) {
      params.filters |= DFLASH2_ROWS_TOP_P;
      params.top_p_threshold = 1.0f - (top_p - 1e-7f);
    }
    if (min_p > 0.0f) {
      params.filters |= DFLASH2_ROWS_MIN_P;
      params.min_p = min_p;
    }
    if (top_k == 0 &&
        ((params.filters & DFLASH2_ROWS_TOP_P) != 0u ||
         ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && min_p > 1.0f))) {
      params.filters |= DFLASH2_ROWS_HAS_RULES;
    }
    params.inverse_temperature = 1.0f / temperature;
    const Shape shape{a[0].shape(0)};
    auto result = array(
        shape, int32,
        std::make_shared<dflash2_rows::Dflash2SampledTreeRows>(
            to_stream(Device::gpu), params),
        std::move(a));
    *output = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return 1;
  } catch (const std::exception& e) {
    mlx_trace_native_error("dflash2_sampled_tree_rows", e.what());
    return -1;
  }
}

namespace {
int dflash2_sampled_rows_impl(
    mlx_array* logits, mlx_array* uniforms, mlx_array* draft_ids,
    mlx_array* candidate_ids, mlx_array* candidate_probabilities,
    float temperature, int top_k, float top_p, float min_p,
    bool bonus_sentinel, mlx_array** output) {
  if (output) *output = nullptr;
  try {
    using namespace mlx::core;
    if (!logits || !uniforms || !output || !std::isfinite(temperature) ||
        temperature <= dflash2_rows::kGreedyTemperature)
      return -1;
    const bool drafted = draft_ids != nullptr;
    if (drafted != (candidate_ids != nullptr) ||
        drafted != (candidate_probabilities != nullptr))
      return -1;
#if !defined(MLX_NODE_METAL_ENABLED) && !defined(MLX_NODE_CUDA_ENABLED)
    if (bonus_sentinel && drafted) return 0;
#endif
    if (!dflash2_rows::available()) return 0;
    std::vector<array> a{*reinterpret_cast<array*>(logits),
                         *reinterpret_cast<array*>(uniforms)};
    int drafted_rows = 0;
    if (drafted) {
      a.push_back(*reinterpret_cast<array*>(draft_ids));
      a.push_back(*reinterpret_cast<array*>(candidate_ids));
      a.push_back(*reinterpret_cast<array*>(candidate_probabilities));
      drafted_rows = a[2].ndim() == 1 ? a[2].shape(0) : -1;
      if (drafted_rows == 0) return -1;
    }
    if (!dflash2_rows::supported(a, drafted_rows, top_k)) return 0;
    Dflash2RowsParams params{};
    params.vocabulary = a[0].shape(1);
    params.rows = a[0].shape(0);
    params.drafted_rows = drafted_rows;
    params.candidates = drafted ? a[3].shape(1) : 0;
    params.top_k = top_k;
    if (top_p > 0.0f && top_p < 1.0f) {
      params.filters |= DFLASH2_ROWS_TOP_P;
      params.top_p_threshold = 1.0f - (top_p - 1e-7f);
    }
    if (min_p > 0.0f) {
      params.filters |= DFLASH2_ROWS_MIN_P;
      params.min_p = min_p;
    }
    if (top_k == 0 &&
        ((params.filters & DFLASH2_ROWS_TOP_P) != 0u ||
         ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && min_p > 1.0f))) {
      params.filters |= DFLASH2_ROWS_HAS_RULES;
    }
    if (bonus_sentinel && drafted) {
      params.filters |= DFLASH2_ROWS_BONUS_SENTINEL;
    }
    params.inverse_temperature = 1.0f / temperature;
    const Shape shape{a[0].shape(0), int(DFLASH2_ROWS_RECORD)};
    auto result = array(shape, float32,
        std::make_shared<dflash2_rows::Dflash2SampledRows>(to_stream(Device::gpu), params),
        std::move(a));
    *output = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return 1;
  } catch (const std::exception& e) {
    mlx_trace_native_error("dflash2_sampled_rows", e.what());
    return -1;
  }
}
}  // namespace

// 1: constructed; 0: not taken (no Metal, a GPU the kernels do not launch on,
// or a shape, dtype or top_k outside the kernels' contract); -1: invalid
// argument or construction error. The output is `[rows, 4]` f32, one record
// per row: the draft token's target probability, its draft probability, the
// row's drawn token (-1: none) and the count of the tokens the row keeps.
// `draft_ids`, `candidate_ids` and `candidate_probabilities` are null for a
// cycle with no drafted row.
extern "C" int mlx_dflash2_sampled_rows(
    mlx_array* logits, mlx_array* uniforms, mlx_array* draft_ids,
    mlx_array* candidate_ids, mlx_array* candidate_probabilities,
    float temperature, int top_k, float top_p, float min_p, mlx_array** output) {
  return dflash2_sampled_rows_impl(
      logits, uniforms, draft_ids, candidate_ids, candidate_probabilities,
      temperature, top_k, top_p, min_p, /*bonus_sentinel=*/false, output);
}

// Same as `mlx_dflash2_sampled_rows` with `DFLASH2_ROWS_BONUS_SENTINEL` enabled
// so rows with `draft_ids[r] < 0` are treated as bonus rows (supporting batched
// multi-lane dispatches with interleaved bonus rows).
extern "C" int mlx_dflash2_sampled_rows_batched(
    mlx_array* logits, mlx_array* uniforms, mlx_array* draft_ids,
    mlx_array* candidate_ids, mlx_array* candidate_probabilities,
    float temperature, int top_k, float top_p, float min_p, mlx_array** output) {
  return dflash2_sampled_rows_impl(
      logits, uniforms, draft_ids, candidate_ids, candidate_probabilities,
      temperature, top_k, top_p, min_p, /*bonus_sentinel=*/true, output);
}
