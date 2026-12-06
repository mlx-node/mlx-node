#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "common/dflash2_rows_abi.h"
#include "mlx_cuda_ops.h"

#include <array>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mlx::core::dflash2_rows {
namespace {

static_assert(sizeof(Dflash2RowsParams) == 9 * sizeof(uint32_t),
              "Dflash2RowsParams must be tightly packed 36 bytes");
static_assert(sizeof(Dflash2RowsMass) == 3 * sizeof(float),
              "Dflash2RowsMass matches [rows * shards, 3] float32");
static_assert(sizeof(Dflash2RowsRule) == 4 * sizeof(uint32_t),
              "Dflash2RowsRule matches [rows, 4] uint32");
static_assert(sizeof(Dflash2RowsRange) == 6 * sizeof(uint32_t),
              "Dflash2RowsRange matches [rows * ranges, 6] uint32");

static const char kDflash2RowsCudaSource[] =
#include "cuda/dflash2_rows.cu.inc"
    ;

struct Dflash2RowsKernels {
  // Index 0 = float32, index 1 = bfloat16.
  CUfunction mass[2]{nullptr, nullptr};
  CUfunction select[2]{nullptr, nullptr};
  CUfunction full_search[2]{nullptr, nullptr};
  CUfunction full_ranges[2]{nullptr, nullptr};
  CUfunction full_finalize[2]{nullptr, nullptr};
  CUfunction tree_select[2]{nullptr, nullptr};
  CUfunction tree_finalize[2]{nullptr, nullptr};
};

const Dflash2RowsKernels& get_kernels(cu::Device& device) {
  static std::mutex mutex;
  static std::unordered_map<int, Dflash2RowsKernels> cache;
  const int dev_id = device.cuda_device();
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = cache.find(dev_id); it != cache.end()) {
      return it->second;
    }
  }

  static const std::array<const char*, 14> kNames = {
      "dflash2_rows_mass<0>",          "dflash2_rows_mass<1>",
      "dflash2_rows_select<0>",        "dflash2_rows_select<1>",
      "dflash2_rows_full_search<0>",   "dflash2_rows_full_search<1>",
      "dflash2_rows_full_ranges<0>",   "dflash2_rows_full_ranges<1>",
      "dflash2_rows_full_finalize<0>", "dflash2_rows_full_finalize<1>",
      "dflash2_rows_tree_select<0>",   "dflash2_rows_tree_select<1>",
      "dflash2_rows_tree_finalize<0>", "dflash2_rows_tree_finalize<1>",
  };

  const std::string_view src(kDflash2RowsCudaSource);
  const auto hash = cu::fnv1a_64(src);
  const std::string module_name = "mlx_node_dflash2_rows_" +
      std::to_string(hash) + "_" +
      std::to_string(device.compute_capability_major()) + "_" +
      std::to_string(device.compute_capability_minor());

  auto& module = cu::get_jit_module(device, module_name, [&] {
    std::vector<std::string> names;
    names.reserve(kNames.size());
    for (const char* name : kNames) {
      names.emplace_back(name);
    }
    return std::make_tuple(false, std::string(src), std::move(names));
  });

  Dflash2RowsKernels kernels{};
  kernels.mass[0] = module.get_kernel(kNames[0]);
  kernels.mass[1] = module.get_kernel(kNames[1]);
  kernels.select[0] = module.get_kernel(kNames[2]);
  kernels.select[1] = module.get_kernel(kNames[3]);
  kernels.full_search[0] = module.get_kernel(kNames[4]);
  kernels.full_search[1] = module.get_kernel(kNames[5]);
  kernels.full_ranges[0] = module.get_kernel(kNames[6]);
  kernels.full_ranges[1] = module.get_kernel(kNames[7]);
  kernels.full_finalize[0] = module.get_kernel(kNames[8]);
  kernels.full_finalize[1] = module.get_kernel(kNames[9]);
  kernels.tree_select[0] = module.get_kernel(kNames[10]);
  kernels.tree_select[1] = module.get_kernel(kNames[11]);
  kernels.tree_finalize[0] = module.get_kernel(kNames[12]);
  kernels.tree_finalize[1] = module.get_kernel(kNames[13]);

  std::lock_guard<std::mutex> lock(mutex);
  auto [it, _] = cache.emplace(dev_id, kernels);
  return it->second;
}

bool fits_cuda(CUfunction fn, uint32_t required_threads) {
  if (!fn) return false;
  int max_threads = 0;
  if (cuFuncGetAttribute(
          &max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) !=
      CUDA_SUCCESS) {
    return false;
  }
  return max_threads >= static_cast<int>(required_threads);
}

}  // namespace

bool cuda_launches() {
  static const bool launch = [] {
    try {
      if (!is_available(Device::gpu)) return false;
      auto& device = cu::device(Device::gpu);
      device.make_current();
      const auto& k = get_kernels(device);
      for (int b = 0; b < 2; ++b) {
        if (!fits_cuda(k.mass[b], DFLASH2_ROWS_SHARD_THREADS) ||
            !fits_cuda(k.select[b], DFLASH2_ROWS_THREADS) ||
            !fits_cuda(k.full_search[b], DFLASH2_ROWS_THREADS) ||
            !fits_cuda(k.full_ranges[b], DFLASH2_ROWS_THREADS) ||
            !fits_cuda(k.full_finalize[b], DFLASH2_ROWS_FINALIZE_THREADS)) {
          return false;
        }
      }
      return true;
    } catch (const std::exception& e) {
      mlx_trace_native_error("dflash2_sampled_rows_cuda", e.what());
      return false;
    }
  }();
  return launch;
}

bool cuda_launches_tree() {
  static const bool launch = [] {
    try {
      if (!cuda_launches()) return false;
      auto& device = cu::device(Device::gpu);
      device.make_current();
      const auto& k = get_kernels(device);
      for (int b = 0; b < 2; ++b) {
        if (!fits_cuda(k.tree_select[b], DFLASH2_ROWS_THREADS) ||
            !fits_cuda(k.tree_finalize[b], DFLASH2_ROWS_FINALIZE_THREADS)) {
          return false;
        }
      }
      return true;
    } catch (const std::exception& e) {
      mlx_trace_native_error("dflash2_sampled_tree_rows_cuda", e.what());
      return false;
    }
  }();
  return launch;
}

void eval_sampled_rows_cuda(
    const Stream& s, const Dflash2RowsParams& params,
    const std::vector<array>& inputs, std::vector<array>& outputs) {
  auto& encoder = cu::get_command_encoder(s);
  auto& device = encoder.device();
  const auto& k = get_kernels(device);
  auto in = cu::contiguous_inputs(inputs, s, encoder);
  auto& out = outputs[0];
  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  const int rows = static_cast<int>(params.rows);
  const int drafted = static_cast<int>(params.drafted_rows);
  const int bf16 = in[0].dtype() == bfloat16 ? 1 : 0;

  array masses({rows * int(DFLASH2_ROWS_SHARDS), 3}, float32, nullptr, {});
  masses.set_data(cu::malloc_async(masses.nbytes(), encoder));
  encoder.add_temporary(masses);

  {
    encoder.set_input_array(in[0]);
    encoder.set_output_array(masses);
    cu::KernelArgs args;
    args.append(in[0]);
    args.append(masses);
    args.append_ptr(&params);
    encoder.add_kernel_node_raw(
        k.mass[bf16], dim3(rows * DFLASH2_ROWS_SHARDS, 1, 1),
        dim3(DFLASH2_ROWS_SHARD_THREADS, 1, 1), {}, 0, args.args());
  }

  if (params.top_k > 0u) {
    encoder.set_input_array(in[0]);
    encoder.set_input_array(masses);
    if (drafted > 0) {
      encoder.set_input_array(in[2]);
      encoder.set_input_array(in[3]);
      encoder.set_input_array(in[4]);
    }
    encoder.set_input_array(in[1]);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(in[0]);
    args.append(masses);
    if (drafted > 0) {
      args.append(in[2]);
      args.append(in[3]);
      args.append(in[4]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(in[1]);
    args.append(out);
    args.append_ptr(&params);
    encoder.add_kernel_node_raw(
        k.select[bf16], dim3(rows, 1, 1), dim3(DFLASH2_ROWS_THREADS, 1, 1), {},
        0, args.args());
  } else {
    const bool has_rules = (params.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
    array rules = in[0];
    if (has_rules) {
      rules = array({rows, 4}, uint32, nullptr, {});
      rules.set_data(cu::malloc_async(rules.nbytes(), encoder));
      encoder.add_temporary(rules);
      encoder.set_input_array(in[0]);
      encoder.set_input_array(masses);
      encoder.set_output_array(rules);
      cu::KernelArgs args;
      args.append(in[0]);
      args.append(masses);
      args.append(rules);
      args.append_ptr(&params);
      encoder.add_kernel_node_raw(
          k.full_search[bf16], dim3(rows, 1, 1),
          dim3(DFLASH2_ROWS_THREADS, 1, 1), {}, 0, args.args());
    }

    array ranges({rows * int(DFLASH2_ROWS_FULL_RANGES), 6}, uint32, nullptr, {});
    ranges.set_data(cu::malloc_async(ranges.nbytes(), encoder));
    encoder.add_temporary(ranges);
    {
      encoder.set_input_array(in[0]);
      encoder.set_input_array(masses);
      if (has_rules) encoder.set_input_array(rules);
      encoder.set_output_array(ranges);
      cu::KernelArgs args;
      args.append(in[0]);
      args.append(masses);
      if (has_rules) {
        args.append(rules);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(ranges);
      args.append_ptr(&params);
      encoder.add_kernel_node_raw(
          k.full_ranges[bf16], dim3(rows * DFLASH2_ROWS_FULL_GROUPS, 1, 1),
          dim3(DFLASH2_ROWS_THREADS, 1, 1), {}, 0, args.args());
    }

    {
      encoder.set_input_array(in[0]);
      encoder.set_input_array(masses);
      if (has_rules) encoder.set_input_array(rules);
      encoder.set_input_array(ranges);
      if (drafted > 0) {
        encoder.set_input_array(in[2]);
        encoder.set_input_array(in[3]);
        encoder.set_input_array(in[4]);
      }
      encoder.set_input_array(in[1]);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(in[0]);
      args.append(masses);
      if (has_rules) {
        args.append(rules);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(ranges);
      if (drafted > 0) {
        args.append(in[2]);
        args.append(in[3]);
        args.append(in[4]);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      args.append(in[1]);
      args.append(out);
      args.append_ptr(&params);
      encoder.add_kernel_node_raw(
          k.full_finalize[bf16], dim3(rows, 1, 1),
          dim3(DFLASH2_ROWS_FINALIZE_THREADS, 1, 1), {}, 0, args.args());
    }
  }
}

void eval_sampled_tree_rows_cuda(
    const Stream& s, const Dflash2RowsParams& params,
    const std::vector<array>& inputs, std::vector<array>& outputs) {
  auto& encoder = cu::get_command_encoder(s);
  auto& device = encoder.device();
  const auto& k = get_kernels(device);
  auto in = cu::contiguous_inputs(inputs, s, encoder);
  auto& out = outputs[0];
  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  const int rows = static_cast<int>(params.rows);
  const int bf16 = in[0].dtype() == bfloat16 ? 1 : 0;

  array masses({rows * int(DFLASH2_ROWS_SHARDS), 3}, float32, nullptr, {});
  masses.set_data(cu::malloc_async(masses.nbytes(), encoder));
  encoder.add_temporary(masses);

  {
    encoder.set_input_array(in[0]);
    encoder.set_output_array(masses);
    cu::KernelArgs args;
    args.append(in[0]);
    args.append(masses);
    args.append_ptr(&params);
    encoder.add_kernel_node_raw(
        k.mass[bf16], dim3(rows * DFLASH2_ROWS_SHARDS, 1, 1),
        dim3(DFLASH2_ROWS_SHARD_THREADS, 1, 1), {}, 0, args.args());
  }

  if (params.top_k > 0u) {
    encoder.set_input_array(in[0]);
    encoder.set_input_array(masses);
    encoder.set_input_array(in[1]);
    encoder.set_input_array(in[2]);
    encoder.set_input_array(in[3]);
    encoder.set_input_array(in[4]);
    encoder.set_input_array(in[5]);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(in[0]);
    args.append(masses);
    args.append(in[1]);
    args.append(in[2]);
    args.append(in[3]);
    args.append(in[4]);
    args.append(in[5]);
    args.append(out);
    args.append_ptr(&params);
    encoder.add_kernel_node_raw(
        k.tree_select[bf16], dim3(rows, 1, 1), dim3(DFLASH2_ROWS_THREADS, 1, 1),
        {}, 0, args.args());
  } else {
    const bool has_rules = (params.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
    array rules = in[0];
    if (has_rules) {
      rules = array({rows, 4}, uint32, nullptr, {});
      rules.set_data(cu::malloc_async(rules.nbytes(), encoder));
      encoder.add_temporary(rules);
      encoder.set_input_array(in[0]);
      encoder.set_input_array(masses);
      encoder.set_output_array(rules);
      cu::KernelArgs args;
      args.append(in[0]);
      args.append(masses);
      args.append(rules);
      args.append_ptr(&params);
      encoder.add_kernel_node_raw(
          k.full_search[bf16], dim3(rows, 1, 1),
          dim3(DFLASH2_ROWS_THREADS, 1, 1), {}, 0, args.args());
    }

    array ranges({rows * int(DFLASH2_ROWS_FULL_RANGES), 6}, uint32, nullptr, {});
    ranges.set_data(cu::malloc_async(ranges.nbytes(), encoder));
    encoder.add_temporary(ranges);
    {
      encoder.set_input_array(in[0]);
      encoder.set_input_array(masses);
      if (has_rules) encoder.set_input_array(rules);
      encoder.set_output_array(ranges);
      cu::KernelArgs args;
      args.append(in[0]);
      args.append(masses);
      if (has_rules) {
        args.append(rules);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(ranges);
      args.append_ptr(&params);
      encoder.add_kernel_node_raw(
          k.full_ranges[bf16], dim3(rows * DFLASH2_ROWS_FULL_GROUPS, 1, 1),
          dim3(DFLASH2_ROWS_THREADS, 1, 1), {}, 0, args.args());
    }

    {
      encoder.set_input_array(in[0]);
      encoder.set_input_array(masses);
      if (has_rules) encoder.set_input_array(rules);
      encoder.set_input_array(ranges);
      encoder.set_input_array(in[1]);
      encoder.set_input_array(in[2]);
      encoder.set_input_array(in[3]);
      encoder.set_input_array(in[4]);
      encoder.set_input_array(in[5]);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(in[0]);
      args.append(masses);
      if (has_rules) {
        args.append(rules);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(ranges);
      args.append(in[1]);
      args.append(in[2]);
      args.append(in[3]);
      args.append(in[4]);
      args.append(in[5]);
      args.append(out);
      args.append_ptr(&params);
      encoder.add_kernel_node_raw(
          k.tree_finalize[bf16], dim3(rows, 1, 1),
          dim3(DFLASH2_ROWS_FINALIZE_THREADS, 1, 1), {}, 0, args.args());
    }
  }
}

}  // namespace mlx::core::dflash2_rows
#endif
