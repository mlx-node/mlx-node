#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "mlx_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

namespace {

static const char add_rmsnorm_cuda_source[] =
#include "cuda/add_rmsnorm.cu.inc"
    ;

bool fused_ops_disk_cache_enabled() {
  static const bool enabled = []() {
#if defined(_WIN32)
    wchar_t buf[16] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_CUDA_DISK_CACHE", buf, 16);
    if (len == 1 && buf[0] == L'0') {
      return false;
    }
    return true;
#else
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
  }();
  return enabled;
}

static constexpr const char* kHotAddRmsNormEntries[] = {
    "mlx_fused_post_norm_add_pre_norm_cuda_kernel<nv_bfloat16,256>",
    "mlx_fused_post_norm_add_pre_norm_cuda_kernel<nv_bfloat16,512>",
    "mlx_stacked_gate_bias_cuda_kernel<nv_bfloat16,true,false>",
    "mlx_stacked_gate_bias_cuda_kernel<nv_bfloat16,true,true>",
    "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,256,false,false>",
    "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,256,false,true>",
    "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,512,false,false>",
    "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,512,false,true>",
};

CUfunction add_rmsnorm_hot_kernel(
    mlx::core::cu::Device& device, std::string_view entry) {
  using namespace mlx::core;
  static const auto* hot_set = []() {
    auto* s = new std::unordered_set<std::string_view>();
    s->reserve(std::size(kHotAddRmsNormEntries));
    for (const char* name : kHotAddRmsNormEntries) {
      s->emplace(name);
    }
    return s;
  }();
  if (hot_set->find(entry) == hot_set->end()) {
    return cu::jit_kernel(device, add_rmsnorm_cuda_source, entry);
  }

  struct DeviceKernelTable {
    std::deque<std::string> entry_storage;
    std::unordered_map<std::string_view, CUfunction> kernels;
  };
  const int dev_id = device.cuda_device();
  thread_local std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>
      tl_tables;
  if (auto it = tl_tables.find(dev_id); it != tl_tables.end()) {
    if (auto kit = it->second->kernels.find(entry);
        kit != it->second->kernels.end()) {
      return kit->second;
    }
  }

  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>();
  std::shared_ptr<const DeviceKernelTable> table;
  {
    std::lock_guard<std::mutex> lk(*mu);
    if (auto it = dev_tables->find(dev_id); it != dev_tables->end()) {
      table = it->second;
    } else {
      const std::string_view src(
          add_rmsnorm_cuda_source, sizeof(add_rmsnorm_cuda_source) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kHotAddRmsNormEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = fused_ops_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_add_rmsnorm_muse_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_add_rmsnorm_muse_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));
      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kHotAddRmsNormEntries));
            for (const char* name : kHotAddRmsNormEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);
      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kHotAddRmsNormEntries));
      for (const char* name : kHotAddRmsNormEntries) {
        CUfunction fn = module.get_kernel(name);
        built->entry_storage.emplace_back(name);
        built->kernels.emplace(
            std::string_view(built->entry_storage.back()), fn);
      }
      table = std::move(built);
      dev_tables->emplace(dev_id, table);
    }
  }
  tl_tables[dev_id] = table;
  return table->kernels.at(entry);
}

static const char audio_fused_ops_cuda_source[] =
#include "cuda/audio_fused_ops.cu.inc"
    ;

static const char vision_rope_cuda_source[] =
#include "cuda/vision_rope.cu.inc"
    ;

bool is_supported_audio_float_dtype(mlx::core::Dtype dt) {
  return dt == mlx::core::float32 || dt == mlx::core::bfloat16 ||
      dt == mlx::core::float16;
}

int audio_dtype_index(mlx::core::Dtype dt) {
  return dt == mlx::core::bfloat16 ? 0 : (dt == mlx::core::float16 ? 1 : 2);
}

const char* audio_dtype_cuda_name(mlx::core::Dtype dt) {
  return dt == mlx::core::bfloat16 ? "nv_bfloat16"
                                   : (dt == mlx::core::float16 ? "__half" : "float");
}

// Pick block_y <= 256 / block_x (clamped to rows) so (block_x * block_y) % 32 == 0
// whenever possible, eliminating partial trailing warps (e.g. C4=48 -> (48,4)=192,
// C4=24 -> (24,8)=192, C4=12 -> (12,16)=192).
int choose_warp_aligned_block_y(int block_x, int64_t rows) {
  if (block_x >= 256 || rows <= 1) {
    return 1;
  }
  const int max_by = 256 / block_x;
  const int target_by =
      std::min<int>(static_cast<int>(std::min<int64_t>(rows, 256)), max_by);
  int g = block_x & -block_x;
  if (g > 32) {
    g = 32;
  }
  const int by_step = 32 / g;
  if (target_by >= by_step) {
    return (target_by / by_step) * by_step;
  }
  return target_by;
}

// Pick block_z <= min(64, 256 / block_xy) (clamped to f_dim) so
// (block_xy * block_z) % 32 == 0 whenever possible.
int choose_warp_aligned_block_z(int block_xy, int64_t f_dim) {
  if (block_xy >= 256 || f_dim <= 1) {
    return 1;
  }
  const int max_bz = std::min<int>(64, 256 / block_xy);
  const int target_bz =
      std::min<int>(static_cast<int>(std::min<int64_t>(f_dim, 64)), max_bz);
  int g = block_xy & -block_xy;
  if (g > 32) {
    g = 32;
  }
  const int bz_step = 32 / g;
  if (target_bz >= bz_step) {
    return (target_bz / bz_step) * bz_step;
  }
  return target_bz;
}

class FusedAddRmsNormCuda final : public mlx::core::Primitive {
 public:
  FusedAddRmsNormCuda(
      mlx::core::Stream stream,
      bool precise_f32 = false,
      bool has_res = true,
      bool has_eps_arr = true,
      float eps_val = 0.0f)
      : Primitive(stream),
        precise_f32_(precise_f32),
        has_res_(has_res),
        has_eps_arr_(has_eps_arr),
        eps_val_(eps_val) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("FusedAddRmsNormCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& x = owned[0];
    const auto& w = has_res_ ? owned[2] : owned[1];
    const int64_t axis64 = x.shape(-1);
    const size_t total = x.size();
    if (x.ndim() < 1 || axis64 < 1 ||
        axis64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        total == 0 || (total % static_cast<size_t>(axis64)) != 0 ||
        w.size() != static_cast<size_t>(axis64)) {
      throw std::invalid_argument("FusedAddRmsNormCuda: invalid shape");
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1 ||
        rows64 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("FusedAddRmsNormCuda: invalid row count");
    }
    const auto dt = x.dtype();
    const auto expected_w_dt = precise_f32_ ? float32 : dt;
    if (w.dtype() != expected_w_dt ||
        (precise_f32_ && dt != bfloat16 && dt != float16) ||
        (!precise_f32_ && dt != bfloat16 && dt != float16 && dt != float32)) {
      throw std::invalid_argument("FusedAddRmsNormCuda: invalid dtype");
    }
    if (has_res_) {
      const auto& res = owned[1];
      if (res.shape() != x.shape() || res.dtype() != dt) {
        throw std::invalid_argument("FusedAddRmsNormCuda: residual mismatch");
      }
    }

    encoder.set_input_array(x);
    if (has_res_) {
      encoder.set_input_array(owned[1]);
    }
    encoder.set_input_array(w);
    if (has_eps_arr_) {
      const auto& eps_arr = has_res_ ? owned[3] : owned[2];
      encoder.set_input_array(eps_arr);
    }

    if (has_res_) {
      auto& h_out = outputs[0];
      auto& normed_out = outputs[1];
      h_out.set_data(cu::malloc_async(h_out.nbytes(), encoder));
      normed_out.set_data(cu::malloc_async(normed_out.nbytes(), encoder));
      encoder.set_output_array(h_out);
      encoder.set_output_array(normed_out);
    } else {
      auto& normed_out = outputs[0];
      normed_out.set_data(cu::malloc_async(normed_out.nbytes(), encoder));
      encoder.set_output_array(normed_out);
    }

    const int axis = static_cast<int>(axis64);
    const int rows = static_cast<int>(rows64);
    const bool use_256 = axis <= 2048;
    const int block_size = use_256 ? 256 : 512;

    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int bs_idx = use_256 ? 0 : 1;
    const int p_idx = precise_f32_ ? 1 : 0;
    const int r_idx = has_res_ ? 1 : 0;
    static constexpr const char* kEntries[3][2][2][2] = {
        {
            {
                {"mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,256,false,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,256,false,true>"},
                {"mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,256,true,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,256,true,true>"},
            },
            {
                {"mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,512,false,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,512,false,true>"},
                {"mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,512,true,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<nv_bfloat16,512,true,true>"},
            },
        },
        {
            {
                {"mlx_fused_add_rmsnorm_cuda_kernel<__half,256,false,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<__half,256,false,true>"},
                {"mlx_fused_add_rmsnorm_cuda_kernel<__half,256,true,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<__half,256,true,true>"},
            },
            {
                {"mlx_fused_add_rmsnorm_cuda_kernel<__half,512,false,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<__half,512,false,true>"},
                {"mlx_fused_add_rmsnorm_cuda_kernel<__half,512,true,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<__half,512,true,true>"},
            },
        },
        {
            {
                {"mlx_fused_add_rmsnorm_cuda_kernel<float,256,false,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<float,256,false,true>"},
                {"mlx_fused_add_rmsnorm_cuda_kernel<float,256,true,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<float,256,true,true>"},
            },
            {
                {"mlx_fused_add_rmsnorm_cuda_kernel<float,512,false,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<float,512,false,true>"},
                {"mlx_fused_add_rmsnorm_cuda_kernel<float,512,true,false>",
                 "mlx_fused_add_rmsnorm_cuda_kernel<float,512,true,true>"},
            },
        },
    };
    const char* entry = kEntries[dt_idx][bs_idx][p_idx][r_idx];
    auto kernel = add_rmsnorm_hot_kernel(encoder.device(), entry);
    cu::KernelArgs args;
    args.append(x);
    if (has_res_) {
      args.append(owned[1]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(w);
    if (has_eps_arr_) {
      args.append(has_res_ ? owned[3] : owned[2]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<float>(eps_val_);
    if (has_res_) {
      args.append(outputs[0]);
      args.append(outputs[1]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
    }
    args.append<int32_t>(rows);
    args.append<int32_t>(axis);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(rows), 1, 1),
        dim3(block_size, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(FusedAddRmsNormCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const FusedAddRmsNormCuda*>(&other);
    return rhs && rhs->precise_f32_ == precise_f32_ &&
        rhs->has_res_ == has_res_ && rhs->has_eps_arr_ == has_eps_arr_ &&
        (has_eps_arr_ || rhs->eps_val_ == eps_val_);
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    if (has_res_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

 private:
  bool precise_f32_;
  bool has_res_;
  bool has_eps_arr_;
  float eps_val_;
};

class FusedGateBinaryCuda final : public mlx::core::UnaryPrimitive {
 public:
  FusedGateBinaryCuda(mlx::core::Stream stream, bool is_swiglu)
      : UnaryPrimitive(stream), is_swiglu_(is_swiglu) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("FusedGateBinaryCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const int64_t n = static_cast<int64_t>(inputs[0].size());
    if (n <= 0) {
      return;
    }

    auto is_2d_row_strided = [](const array& arr, int64_t& cols, int64_t& rs) -> bool {
      const int nd = arr.ndim();
      if (nd < 2 || arr.strides(nd - 1) != 1) {
        return false;
      }
      cols = arr.shape(nd - 1);
      rs = arr.strides(nd - 2);
      if (cols <= 0 || rs < 0) {
        return false;
      }
      int64_t expected_stride = rs * arr.shape(nd - 2);
      for (int d = nd - 3; d >= 0; --d) {
        if (arr.shape(d) > 1 && arr.strides(d) != expected_stride) {
          return false;
        }
        expected_stride *= arr.shape(d);
      }
      return true;
    };

    const bool both_contig =
        inputs[0].flags().row_contiguous && inputs[1].flags().row_contiguous;
    int64_t a_cols = 0, a_rs = 0, b_cols = 0, b_rs = 0;
    if (!both_contig &&
        is_2d_row_strided(inputs[0], a_cols, a_rs) &&
        is_2d_row_strided(inputs[1], b_cols, b_rs) &&
        a_cols == b_cols) {
      const array& a = inputs[0];
      const array& b = inputs[1];
      const int64_t cols = a_cols;
      const int64_t rows = n / cols;
      encoder.set_input_array(a);
      encoder.set_input_array(b);
      encoder.set_output_array(out);
      const char* entry = nullptr;
      if (is_swiglu_) {
        entry = a.dtype() == bfloat16 ? "mlx_swiglu_strided_cuda_kernel<nv_bfloat16>"
            : a.dtype() == float16    ? "mlx_swiglu_strided_cuda_kernel<__half>"
                                      : "mlx_swiglu_strided_cuda_kernel<float>";
      } else {
        entry = a.dtype() == bfloat16 ? "mlx_sigmoid_mul_strided_cuda_kernel<nv_bfloat16>"
            : a.dtype() == float16    ? "mlx_sigmoid_mul_strided_cuda_kernel<__half>"
                                      : "mlx_sigmoid_mul_strided_cuda_kernel<float>";
      }
      const bool vec8 =
          (a.itemsize() == 2) && ((cols & 7) == 0) && ((a_rs & 7) == 0) && ((b_rs & 7) == 0) &&
          (((reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) |
             reinterpret_cast<uintptr_t>(gpu_ptr<void>(b)) |
             reinterpret_cast<uintptr_t>(gpu_ptr<void>(out))) & 15u) == 0);
      const int64_t work = vec8 ? (rows * (cols >> 3)) : n;
      auto kernel = cu::jit_kernel(encoder.device(), add_rmsnorm_cuda_source, entry);
      cu::KernelArgs args;
      args.append(a);
      args.append(b);
      args.append(out);
      args.append<int64_t>(rows);
      args.append<int64_t>(cols);
      args.append<int64_t>(a_rs);
      args.append<int64_t>(b_rs);
      encoder.add_kernel_node_raw(
          kernel, dim3(static_cast<uint32_t>((work + 255) / 256), 1, 1),
          dim3(256, 1, 1), {}, 0, args.args());
      return;
    }

    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& a = owned[0];
    const auto& b = owned[1];
    encoder.set_input_array(a);
    encoder.set_input_array(b);
    encoder.set_output_array(out);

    const char* entry = nullptr;
    if (is_swiglu_) {
      entry = a.dtype() == bfloat16 ? "mlx_swiglu_cuda_kernel<nv_bfloat16>"
          : a.dtype() == float16    ? "mlx_swiglu_cuda_kernel<__half>"
                                    : "mlx_swiglu_cuda_kernel<float>";
    } else {
      entry = a.dtype() == bfloat16 ? "mlx_sigmoid_mul_cuda_kernel<nv_bfloat16>"
          : a.dtype() == float16    ? "mlx_sigmoid_mul_cuda_kernel<__half>"
                                    : "mlx_sigmoid_mul_cuda_kernel<float>";
    }
    const bool vec8 =
        (a.itemsize() == 2) && ((n & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) |
           reinterpret_cast<uintptr_t>(gpu_ptr<void>(b)) |
           reinterpret_cast<uintptr_t>(gpu_ptr<void>(out))) & 15u) == 0);
    const int64_t work = vec8 ? (n >> 3) : n;
    auto kernel = cu::jit_kernel(encoder.device(), add_rmsnorm_cuda_source, entry);
    cu::KernelArgs args;
    args.append(a);
    args.append(b);
    args.append(out);
    args.append<int64_t>(n);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>((work + 255) / 256), 1, 1),
        dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(FusedGateBinaryCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const FusedGateBinaryCuda*>(&other);
    return rhs && rhs->is_swiglu_ == is_swiglu_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  bool is_swiglu_;
};

class SnakeBetaCuda final : public mlx::core::Primitive {
 public:
  SnakeBetaCuda(mlx::core::Stream stream, bool has_bias)
      : Primitive(stream), has_bias_(has_bias) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("SnakeBetaCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs = has_bias_ ? 4u : 3u;
    if (owned.size() != expected_inputs) {
      throw std::invalid_argument("SnakeBetaCuda: invalid input count");
    }
    const auto& x = owned[0];
    const auto& alpha = has_bias_ ? owned[2] : owned[1];
    const auto& inv_beta = has_bias_ ? owned[3] : owned[2];
    const auto dt = x.dtype();
    const auto p_dt = alpha.dtype();
    if (!is_supported_audio_float_dtype(dt) ||
        !is_supported_audio_float_dtype(p_dt) ||
        inv_beta.dtype() != p_dt ||
        x.ndim() < 1 || x.size() == 0) {
      throw std::invalid_argument("SnakeBetaCuda: invalid dtype or shape");
    }
    const int64_t ch64 = x.shape(-1);
    const size_t total = x.size();
    if (ch64 < 1 ||
        ch64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        (total % static_cast<size_t>(ch64)) != 0 ||
        alpha.size() != static_cast<size_t>(ch64) ||
        inv_beta.size() != static_cast<size_t>(ch64)) {
      throw std::invalid_argument("SnakeBetaCuda: invalid channel shape");
    }
    if (has_bias_) {
      const auto& bias = owned[1];
      if (bias.dtype() != dt || bias.size() != static_cast<size_t>(ch64)) {
        throw std::invalid_argument("SnakeBetaCuda: bias mismatch");
      }
    }
    const uint64_t rows64 = total / static_cast<size_t>(ch64);
    if (rows64 < 1 ||
        rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("SnakeBetaCuda: invalid row count");
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    auto& y = outputs[0];
    y.set_data(cu::malloc_async(y.nbytes(), encoder));
    encoder.set_output_array(y);

    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(x)) |
        (has_bias_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[1]))
                   : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(alpha)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(inv_beta)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(y));
    const bool use_f4 = (dt == float32) && (p_dt == float32) &&
        ((ch64 & 3) == 0) && ((ptr_bits & uintptr_t{15}) == 0);
    const int64_t ch_work = use_f4 ? (ch64 >> 2) : ch64;

    static constexpr const char* kF4Entries[2] = {
        "mlx_node_snake_beta_f4_cuda<false>",
        "mlx_node_snake_beta_f4_cuda<true>",
    };
    static constexpr const char* kEntries[2][3][3] = {
        {
            {"mlx_node_snake_beta_cuda<nv_bfloat16,nv_bfloat16>",
             "mlx_node_snake_beta_cuda<nv_bfloat16,__half>",
             "mlx_node_snake_beta_cuda<nv_bfloat16,float>"},
            {"mlx_node_snake_beta_cuda<__half,nv_bfloat16>",
             "mlx_node_snake_beta_cuda<__half,__half>",
             "mlx_node_snake_beta_cuda<__half,float>"},
            {"mlx_node_snake_beta_cuda<float,nv_bfloat16>",
             "mlx_node_snake_beta_cuda<float,__half>",
             "mlx_node_snake_beta_cuda<float,float>"},
        },
        {
            {"mlx_node_bias_snake_beta_cuda<nv_bfloat16,nv_bfloat16>",
             "mlx_node_bias_snake_beta_cuda<nv_bfloat16,__half>",
             "mlx_node_bias_snake_beta_cuda<nv_bfloat16,float>"},
            {"mlx_node_bias_snake_beta_cuda<__half,nv_bfloat16>",
             "mlx_node_bias_snake_beta_cuda<__half,__half>",
             "mlx_node_bias_snake_beta_cuda<__half,float>"},
            {"mlx_node_bias_snake_beta_cuda<float,nv_bfloat16>",
             "mlx_node_bias_snake_beta_cuda<float,__half>",
             "mlx_node_bias_snake_beta_cuda<float,float>"},
        },
    };
    const char* entry = use_f4
        ? kF4Entries[has_bias_ ? 1 : 0]
        : kEntries[has_bias_ ? 1 : 0][audio_dtype_index(dt)][audio_dtype_index(p_dt)];
    auto kernel = cu::jit_kernel(encoder.device(), audio_fused_ops_cuda_source, entry);
    cu::KernelArgs args;
    args.append(x);
    if (has_bias_) {
      args.append(owned[1]);
    } else if (use_f4) {
      args.append<CUdeviceptr>(0);
    }
    args.append(alpha);
    args.append(inv_beta);
    args.append(y);
    args.append<int32_t>(static_cast<int32_t>(ch_work));
    args.append<uint32_t>(static_cast<uint32_t>(rows64));

    const int block_x = std::min<int>(256, static_cast<int>(ch_work));
    const int block_y =
        choose_warp_aligned_block_y(block_x, static_cast<int64_t>(rows64));
    const uint32_t grid_x =
        static_cast<uint32_t>((ch_work + block_x - 1) / block_x);
    const uint64_t rows_blocks =
        (rows64 + static_cast<uint64_t>(block_y) - 1) /
        static_cast<uint64_t>(block_y);
    const uint32_t grid_y =
        static_cast<uint32_t>(std::min<uint64_t>(rows_blocks, 65535));
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, grid_y, 1),
        dim3(static_cast<uint32_t>(block_x), static_cast<uint32_t>(block_y), 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(SnakeBetaCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const SnakeBetaCuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  bool has_bias_;
};

class AddBiasResidualSnakeBetaCuda final : public mlx::core::Primitive {
 public:
  AddBiasResidualSnakeBetaCuda(
      mlx::core::Stream stream,
      bool has_bias,
      bool write_h_out = true)
      : Primitive(stream), has_bias_(has_bias), write_h_out_(write_h_out) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("AddBiasResidualSnakeBetaCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs = has_bias_ ? 5u : 4u;
    const size_t expected_outputs = write_h_out_ ? 2u : 1u;
    if (owned.size() != expected_inputs || outputs.size() != expected_outputs) {
      throw std::invalid_argument("AddBiasResidualSnakeBetaCuda: invalid input/output count");
    }
    const auto& x = owned[0];
    const auto& residual = has_bias_ ? owned[2] : owned[1];
    const auto& alpha = has_bias_ ? owned[3] : owned[2];
    const auto& inv_beta = has_bias_ ? owned[4] : owned[3];
    const auto dt = x.dtype();
    const auto p_dt = alpha.dtype();
    if (!is_supported_audio_float_dtype(dt) ||
        !is_supported_audio_float_dtype(p_dt) ||
        inv_beta.dtype() != p_dt ||
        x.ndim() < 1 || x.size() == 0 ||
        residual.shape() != x.shape() || residual.dtype() != dt) {
      throw std::invalid_argument("AddBiasResidualSnakeBetaCuda: invalid dtype or shape");
    }
    const int64_t ch64 = x.shape(-1);
    const size_t total = x.size();
    if (ch64 < 1 ||
        ch64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        (total % static_cast<size_t>(ch64)) != 0 ||
        alpha.size() != static_cast<size_t>(ch64) ||
        inv_beta.size() != static_cast<size_t>(ch64)) {
      throw std::invalid_argument("AddBiasResidualSnakeBetaCuda: invalid channel shape");
    }
    if (has_bias_) {
      const auto& bias = owned[1];
      if (bias.dtype() != dt || bias.size() != static_cast<size_t>(ch64)) {
        throw std::invalid_argument("AddBiasResidualSnakeBetaCuda: bias mismatch");
      }
    }
    const uint64_t rows64 = total / static_cast<size_t>(ch64);
    if (rows64 < 1 ||
        rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("AddBiasResidualSnakeBetaCuda: invalid row count");
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    if (write_h_out_) {
      auto& h_out = outputs[0];
      auto& y_out = outputs[1];
      h_out.set_data(cu::malloc_async(h_out.nbytes(), encoder));
      y_out.set_data(cu::malloc_async(y_out.nbytes(), encoder));
      encoder.set_output_array(h_out);
      encoder.set_output_array(y_out);
    } else {
      auto& y_out = outputs[0];
      y_out.set_data(cu::malloc_async(y_out.nbytes(), encoder));
      encoder.set_output_array(y_out);
    }

    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(x)) |
        (has_bias_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[1]))
                   : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(residual)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(alpha)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(inv_beta)) |
        (write_h_out_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(outputs[0]))
                      : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(
            gpu_ptr<void>(write_h_out_ ? outputs[1] : outputs[0]));
    const bool use_f4 = (dt == float32) && (p_dt == float32) &&
        ((ch64 & 3) == 0) && ((ptr_bits & uintptr_t{15}) == 0);
    const int64_t ch_work = use_f4 ? (ch64 >> 2) : ch64;

    char entry_buf[128];
    std::string_view entry_view;
    if (use_f4) {
      static constexpr const char* kF4Entries[2][2] = {
          {"mlx_node_add_bias_residual_snake_beta_f4_cuda<false,false>",
           "mlx_node_add_bias_residual_snake_beta_f4_cuda<false,true>"},
          {"mlx_node_add_bias_residual_snake_beta_f4_cuda<true,false>",
           "mlx_node_add_bias_residual_snake_beta_f4_cuda<true,true>"},
      };
      entry_view = kF4Entries[has_bias_ ? 1 : 0][write_h_out_ ? 1 : 0];
    } else {
      const int n_entry = std::snprintf(
          entry_buf,
          sizeof(entry_buf),
          "mlx_node_add_bias_residual_snake_beta_cuda<%s,%s,%s,%s>",
          audio_dtype_cuda_name(dt),
          audio_dtype_cuda_name(p_dt),
          has_bias_ ? "true" : "false",
          write_h_out_ ? "true" : "false");
      if (n_entry <= 0 || static_cast<size_t>(n_entry) >= sizeof(entry_buf)) {
        throw std::runtime_error(
            "AddBiasResidualSnakeBetaCuda: entry name overflow");
      }
      entry_view = std::string_view(entry_buf, static_cast<size_t>(n_entry));
    }
    auto kernel = cu::jit_kernel(
        encoder.device(), audio_fused_ops_cuda_source, entry_view);
    cu::KernelArgs args;
    args.append(x);
    if (has_bias_) {
      args.append(owned[1]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(residual);
    args.append(alpha);
    args.append(inv_beta);
    if (write_h_out_) {
      args.append(outputs[0]);
      args.append(outputs[1]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
    }
    args.append<int32_t>(static_cast<int32_t>(ch_work));
    args.append<uint32_t>(static_cast<uint32_t>(rows64));

    const int block_x = std::min<int>(256, static_cast<int>(ch_work));
    const int block_y =
        choose_warp_aligned_block_y(block_x, static_cast<int64_t>(rows64));
    const uint32_t grid_x =
        static_cast<uint32_t>((ch_work + block_x - 1) / block_x);
    const uint64_t rows_blocks =
        (rows64 + static_cast<uint64_t>(block_y) - 1) /
        static_cast<uint64_t>(block_y);
    const uint32_t grid_y =
        static_cast<uint32_t>(std::min<uint64_t>(rows_blocks, 65535));
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, grid_y, 1),
        dim3(static_cast<uint32_t>(block_x), static_cast<uint32_t>(block_y), 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(AddBiasResidualSnakeBetaCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const AddBiasResidualSnakeBetaCuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_ && rhs->write_h_out_ == write_h_out_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    if (write_h_out_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

 private:
  bool has_bias_;
  bool write_h_out_;
};

class CausalIm2colCuda final : public mlx::core::Primitive {
 public:
  CausalIm2colCuda(
      mlx::core::Stream stream,
      bool has_history,
      int32_t kernel,
      int32_t dilation)
      : Primitive(stream),
        has_history_(has_history),
        kernel_(kernel),
        dilation_(dilation) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("CausalIm2colCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs = has_history_ ? 2u : 1u;
    if (owned.size() != expected_inputs) {
      throw std::invalid_argument("CausalIm2colCuda: invalid input count");
    }
    const auto& input = owned[0];
    const auto dt = input.dtype();
    if (!is_supported_audio_float_dtype(dt) || input.ndim() != 3 ||
        kernel_ < 2 || dilation_ < 1) {
      throw std::invalid_argument("CausalIm2colCuda: invalid input or params");
    }
    const int64_t B = input.shape(0);
    const int64_t N = input.shape(1);
    const int64_t C = input.shape(2);
    const int64_t H =
        static_cast<int64_t>(kernel_ - 1) * static_cast<int64_t>(dilation_);
    if (B < 1 || N < 1 || C < 1 || H < 1 || B > 65535 ||
        N > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        C > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        H > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        B * N > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(kernel_) * C >
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("CausalIm2colCuda: invalid dimensions");
    }
    if (has_history_) {
      const auto& history = owned[1];
      if (history.ndim() != 3 || history.shape(0) != B ||
          history.shape(1) != H || history.shape(2) != C ||
          history.dtype() != dt) {
        throw std::invalid_argument("CausalIm2colCuda: history mismatch");
      }
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    auto& out_columns = outputs[0];
    auto& out_next_history = outputs[1];
    out_columns.set_data(cu::malloc_async(out_columns.nbytes(), encoder));
    out_next_history.set_data(cu::malloc_async(out_next_history.nbytes(), encoder));
    encoder.set_output_array(out_columns);
    encoder.set_output_array(out_next_history);

    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(input)) |
        (has_history_
             ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[1]))
             : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_columns)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_next_history));
    const bool use_f4 =
        (dt == float32) && ((C & 3) == 0) && ((ptr_bits & 15u) == 0);
    const int64_t ch_work = use_f4 ? (C >> 2) : C;

    static constexpr const char* kF4Entries[2] = {
        "mlx_node_causal_im2col_f4_cuda<false>",
        "mlx_node_causal_im2col_f4_cuda<true>",
    };
    static constexpr const char* kEntries[3][2] = {
        {"mlx_node_causal_im2col_cuda<nv_bfloat16,false>",
         "mlx_node_causal_im2col_cuda<nv_bfloat16,true>"},
        {"mlx_node_causal_im2col_cuda<__half,false>",
         "mlx_node_causal_im2col_cuda<__half,true>"},
        {"mlx_node_causal_im2col_cuda<float,false>",
         "mlx_node_causal_im2col_cuda<float,true>"},
    };
    const char* entry = use_f4
        ? kF4Entries[has_history_ ? 1 : 0]
        : kEntries[audio_dtype_index(dt)][has_history_ ? 1 : 0];
    auto kernel = cu::jit_kernel(encoder.device(), audio_fused_ops_cuda_source, entry);
    cu::KernelArgs args;
    args.append(input);
    if (has_history_) {
      args.append(owned[1]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out_columns);
    args.append(out_next_history);
    args.append<int32_t>(static_cast<int32_t>(B));
    args.append<int32_t>(static_cast<int32_t>(N));
    args.append<int32_t>(static_cast<int32_t>(ch_work));
    args.append<int32_t>(kernel_);
    args.append<int32_t>(dilation_);
    args.append<int32_t>(static_cast<int32_t>(H));

    const int64_t max_rows = std::max(N, H);
    const int block_x = std::min<int>(256, static_cast<int>(ch_work));
    const int block_y = block_x < 256
        ? std::min<int>(
              static_cast<int>(std::min<int64_t>(max_rows, 256)), 256 / block_x)
        : 1;
    const uint32_t grid_x =
        static_cast<uint32_t>((ch_work + block_x - 1) / block_x);
    const int64_t rows_blocks = (max_rows + block_y - 1) / block_y;
    const uint32_t grid_y =
        static_cast<uint32_t>(std::min<int64_t>(rows_blocks, 65535));
    const uint32_t grid_z = static_cast<uint32_t>(B);
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, grid_y, grid_z),
        dim3(static_cast<uint32_t>(block_x), static_cast<uint32_t>(block_y), 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(CausalIm2colCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const CausalIm2colCuda*>(&other);
    return rhs && rhs->has_history_ == has_history_ &&
        rhs->kernel_ == kernel_ && rhs->dilation_ == dilation_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    using namespace mlx::core;
    const int64_t B = inputs[0].shape(0);
    const int64_t N = inputs[0].shape(1);
    const int64_t C = inputs[0].shape(2);
    const int64_t H =
        static_cast<int64_t>(kernel_ - 1) * static_cast<int64_t>(dilation_);
    return {
        Shape{static_cast<ShapeElem>(B * N),
              static_cast<ShapeElem>(static_cast<int64_t>(kernel_) * C)},
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
              static_cast<ShapeElem>(C)},
    };
  }

 private:
  bool has_history_;
  int32_t kernel_;
  int32_t dilation_;
};

class CausalTransposeOverlapAddCuda final : public mlx::core::Primitive {
 public:
  CausalTransposeOverlapAddCuda(
      mlx::core::Stream stream,
      bool has_tail,
      bool has_bias)
      : Primitive(stream), has_tail_(has_tail), has_bias_(has_bias) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("CausalTransposeOverlapAddCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs =
        1u + (has_tail_ ? 1u : 0u) + (has_bias_ ? 1u : 0u);
    if (owned.size() != expected_inputs) {
      throw std::invalid_argument(
          "CausalTransposeOverlapAddCuda: invalid input count");
    }
    const auto& y = owned[0];
    const auto dt = y.dtype();
    if (!is_supported_audio_float_dtype(dt) || y.ndim() != 5 || y.shape(2) != 2) {
      throw std::invalid_argument("CausalTransposeOverlapAddCuda: invalid y");
    }
    const int64_t B = y.shape(0);
    const int64_t F = y.shape(1);
    const int64_t S = y.shape(3);
    const int64_t O = y.shape(4);
    if (B < 1 || F < 1 || S < 1 || O < 1 ||
        B > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        F > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        S > 65535 ||
        O > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        F * S > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument(
          "CausalTransposeOverlapAddCuda: invalid dimensions");
    }
    const size_t tail_idx = 1u;
    const size_t bias_idx = has_tail_ ? 2u : 1u;
    if (has_tail_) {
      const auto& tail = owned[tail_idx];
      if (tail.ndim() != 3 || tail.shape(0) != B || tail.shape(1) != S ||
          tail.shape(2) != O || tail.dtype() != dt) {
        throw std::invalid_argument(
            "CausalTransposeOverlapAddCuda: tail mismatch");
      }
    }
    if (has_bias_) {
      const auto& bias = owned[bias_idx];
      if (bias.ndim() != 1 || bias.shape(0) != O || bias.dtype() != dt) {
        throw std::invalid_argument(
            "CausalTransposeOverlapAddCuda: bias mismatch");
      }
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    auto& out_emit = outputs[0];
    auto& out_tail = outputs[1];
    out_emit.set_data(cu::malloc_async(out_emit.nbytes(), encoder));
    out_tail.set_data(cu::malloc_async(out_tail.nbytes(), encoder));
    encoder.set_output_array(out_emit);
    encoder.set_output_array(out_tail);

    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(y)) |
        (has_tail_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[tail_idx]))
                   : uintptr_t{0}) |
        (has_bias_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[bias_idx]))
                   : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_emit)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_tail));
    const bool use_f4 =
        (dt == float32) && ((O & 3) == 0) && ((ptr_bits & uintptr_t{15}) == 0);
    const int64_t o_work = use_f4 ? (O >> 2) : O;

    static constexpr const char* kF4Entries[2][2][2] = {
        {
            {"mlx_node_causal_transpose_overlap_add_f4_cuda<false,false,false>",
             "mlx_node_causal_transpose_overlap_add_f4_cuda<false,false,true>"},
            {"mlx_node_causal_transpose_overlap_add_f4_cuda<false,true,false>",
             "mlx_node_causal_transpose_overlap_add_f4_cuda<false,true,true>"},
        },
        {
            {"mlx_node_causal_transpose_overlap_add_f4_cuda<true,false,false>",
             "mlx_node_causal_transpose_overlap_add_f4_cuda<true,false,true>"},
            {"mlx_node_causal_transpose_overlap_add_f4_cuda<true,true,false>",
             "mlx_node_causal_transpose_overlap_add_f4_cuda<true,true,true>"},
        },
    };
    static constexpr const char* kEntries[3][2][2][2] = {
        {
            {
                {"mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,false,false,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,false,false,true>"},
                {"mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,false,true,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,false,true,true>"},
            },
            {
                {"mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,true,false,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,true,false,true>"},
                {"mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,true,true,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<nv_bfloat16,true,true,true>"},
            },
        },
        {
            {
                {"mlx_node_causal_transpose_overlap_add_cuda<__half,false,false,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<__half,false,false,true>"},
                {"mlx_node_causal_transpose_overlap_add_cuda<__half,false,true,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<__half,false,true,true>"},
            },
            {
                {"mlx_node_causal_transpose_overlap_add_cuda<__half,true,false,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<__half,true,false,true>"},
                {"mlx_node_causal_transpose_overlap_add_cuda<__half,true,true,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<__half,true,true,true>"},
            },
        },
        {
            {
                {"mlx_node_causal_transpose_overlap_add_cuda<float,false,false,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<float,false,false,true>"},
                {"mlx_node_causal_transpose_overlap_add_cuda<float,false,true,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<float,false,true,true>"},
            },
            {
                {"mlx_node_causal_transpose_overlap_add_cuda<float,true,false,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<float,true,false,true>"},
                {"mlx_node_causal_transpose_overlap_add_cuda<float,true,true,false>",
                 "mlx_node_causal_transpose_overlap_add_cuda<float,true,true,true>"},
            },
        },
    };
    const char* entry = use_f4
        ? kF4Entries[has_tail_ ? 1 : 0][has_bias_ ? 1 : 0][B == 1 ? 1 : 0]
        : kEntries[audio_dtype_index(dt)][has_tail_ ? 1 : 0][has_bias_ ? 1 : 0][B == 1 ? 1 : 0];
    auto kernel = cu::jit_kernel(encoder.device(), audio_fused_ops_cuda_source, entry);
    cu::KernelArgs args;
    args.append(y);
    if (has_tail_) {
      args.append(owned[tail_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (has_bias_) {
      args.append(owned[bias_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out_emit);
    args.append(out_tail);
    args.append<int32_t>(static_cast<int32_t>(B));
    args.append<int32_t>(static_cast<int32_t>(F));
    args.append<int32_t>(static_cast<int32_t>(S));
    args.append<int32_t>(static_cast<int32_t>(o_work));

    const int block_x = std::min<int>(256, static_cast<int>(o_work));
    const int block_y = choose_warp_aligned_block_y(block_x, S);
    const int block_z = choose_warp_aligned_block_z(block_x * block_y, F);
    const uint32_t grid_x =
        static_cast<uint32_t>((o_work + block_x - 1) / block_x);
    const uint32_t grid_y =
        static_cast<uint32_t>((S + block_y - 1) / block_y);
    const int64_t f_blocks = (F + block_z - 1) / block_z;
    const uint32_t grid_z =
        static_cast<uint32_t>(std::min<int64_t>(f_blocks, 65535));
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, grid_y, grid_z),
        dim3(static_cast<uint32_t>(block_x), static_cast<uint32_t>(block_y),
             static_cast<uint32_t>(block_z)),
        {}, 0, args.args());
  }

  DEFINE_NAME(CausalTransposeOverlapAddCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const CausalTransposeOverlapAddCuda*>(&other);
    return rhs && rhs->has_tail_ == has_tail_ && rhs->has_bias_ == has_bias_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    using namespace mlx::core;
    const int64_t B = inputs[0].shape(0);
    const int64_t F = inputs[0].shape(1);
    const int64_t S = inputs[0].shape(3);
    const int64_t O = inputs[0].shape(4);
    return {
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(F * S),
              static_cast<ShapeElem>(O)},
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(S),
              static_cast<ShapeElem>(O)},
    };
  }

 private:
  bool has_tail_;
  bool has_bias_;
};

class CausalTransposeOverlapAddSnakeCuda final : public mlx::core::Primitive {
 public:
  CausalTransposeOverlapAddSnakeCuda(
      mlx::core::Stream stream,
      bool has_tail,
      bool has_bias,
      bool write_raw_emit)
      : Primitive(stream),
        has_tail_(has_tail),
        has_bias_(has_bias),
        write_raw_emit_(write_raw_emit) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("CausalTransposeOverlapAddSnakeCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs =
        3u + (has_tail_ ? 1u : 0u) + (has_bias_ ? 1u : 0u);
    const size_t expected_outputs = write_raw_emit_ ? 3u : 2u;
    if (owned.size() != expected_inputs || outputs.size() != expected_outputs) {
      throw std::invalid_argument(
          "CausalTransposeOverlapAddSnakeCuda: invalid input/output count");
    }
    const auto& y = owned[0];
    const auto& alpha = owned[1];
    const auto& inv_alpha = owned[2];
    const auto dt = y.dtype();
    const auto p_dt = alpha.dtype();
    if (!is_supported_audio_float_dtype(dt) ||
        !is_supported_audio_float_dtype(p_dt) ||
        inv_alpha.dtype() != p_dt ||
        y.ndim() != 5 || y.shape(2) != 2) {
      throw std::invalid_argument("CausalTransposeOverlapAddSnakeCuda: invalid y or snake params");
    }
    const int64_t B = y.shape(0);
    const int64_t F = y.shape(1);
    const int64_t S = y.shape(3);
    const int64_t O = y.shape(4);
    if (B < 1 || F < 1 || S < 1 || O < 1 ||
        B > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        F > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        S > 65535 ||
        O > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        F * S > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        alpha.size() != static_cast<size_t>(O) ||
        inv_alpha.size() != static_cast<size_t>(O)) {
      throw std::invalid_argument(
          "CausalTransposeOverlapAddSnakeCuda: invalid dimensions");
    }
    const size_t tail_idx = 3u;
    const size_t bias_idx = has_tail_ ? 4u : 3u;
    if (has_tail_) {
      const auto& tail = owned[tail_idx];
      if (tail.ndim() != 3 || tail.shape(0) != B || tail.shape(1) != S ||
          tail.shape(2) != O || tail.dtype() != dt) {
        throw std::invalid_argument(
            "CausalTransposeOverlapAddSnakeCuda: tail mismatch");
      }
    }
    if (has_bias_) {
      const auto& bias = owned[bias_idx];
      if (bias.ndim() != 1 || bias.shape(0) != O || bias.dtype() != dt) {
        throw std::invalid_argument(
            "CausalTransposeOverlapAddSnakeCuda: bias mismatch");
      }
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    if (write_raw_emit_) {
      auto& out_emit = outputs[0];
      auto& out_snake = outputs[1];
      auto& out_tail = outputs[2];
      out_emit.set_data(cu::malloc_async(out_emit.nbytes(), encoder));
      out_snake.set_data(cu::malloc_async(out_snake.nbytes(), encoder));
      out_tail.set_data(cu::malloc_async(out_tail.nbytes(), encoder));
      encoder.set_output_array(out_emit);
      encoder.set_output_array(out_snake);
      encoder.set_output_array(out_tail);
    } else {
      auto& out_snake = outputs[0];
      auto& out_tail = outputs[1];
      out_snake.set_data(cu::malloc_async(out_snake.nbytes(), encoder));
      out_tail.set_data(cu::malloc_async(out_tail.nbytes(), encoder));
      encoder.set_output_array(out_snake);
      encoder.set_output_array(out_tail);
    }

    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(y)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(alpha)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(inv_alpha)) |
        (has_tail_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[tail_idx]))
                   : uintptr_t{0}) |
        (has_bias_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[bias_idx]))
                   : uintptr_t{0}) |
        (write_raw_emit_
             ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(outputs[0]))
             : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(
            gpu_ptr<void>(write_raw_emit_ ? outputs[1] : outputs[0])) |
        reinterpret_cast<uintptr_t>(
            gpu_ptr<void>(write_raw_emit_ ? outputs[2] : outputs[1]));
    const bool use_f4 = (dt == float32) && (p_dt == float32) &&
        ((O & 3) == 0) && ((ptr_bits & uintptr_t{15}) == 0);
    const int64_t o_work = use_f4 ? (O >> 2) : O;

    char entry_buf[128];
    const int n_entry = use_f4
        ? std::snprintf(
              entry_buf,
              sizeof(entry_buf),
              "mlx_node_causal_transpose_overlap_add_snake_f4_cuda<%s,%s,%s,%s>",
              has_tail_ ? "true" : "false",
              has_bias_ ? "true" : "false",
              write_raw_emit_ ? "true" : "false",
              (B == 1) ? "true" : "false")
        : std::snprintf(
              entry_buf,
              sizeof(entry_buf),
              "mlx_node_causal_transpose_overlap_add_snake_cuda<%s,%s,%s,%s,%s,%s>",
              audio_dtype_cuda_name(dt),
              audio_dtype_cuda_name(p_dt),
              has_tail_ ? "true" : "false",
              has_bias_ ? "true" : "false",
              write_raw_emit_ ? "true" : "false",
              (B == 1) ? "true" : "false");
    if (n_entry <= 0 || static_cast<size_t>(n_entry) >= sizeof(entry_buf)) {
      throw std::runtime_error("CausalTransposeOverlapAddSnakeCuda: entry name overflow");
    }
    auto kernel = cu::jit_kernel(
        encoder.device(),
        audio_fused_ops_cuda_source,
        std::string_view(entry_buf, static_cast<size_t>(n_entry)));
    cu::KernelArgs args;
    args.append(y);
    if (has_tail_) {
      args.append(owned[tail_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (has_bias_) {
      args.append(owned[bias_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(alpha);
    args.append(inv_alpha);
    if (write_raw_emit_) {
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      args.append(outputs[1]);
    }
    args.append<int32_t>(static_cast<int32_t>(B));
    args.append<int32_t>(static_cast<int32_t>(F));
    args.append<int32_t>(static_cast<int32_t>(S));
    args.append<int32_t>(static_cast<int32_t>(o_work));

    const int block_x = std::min<int>(256, static_cast<int>(o_work));
    const int block_y = choose_warp_aligned_block_y(block_x, S);
    const int block_z = choose_warp_aligned_block_z(block_x * block_y, F);
    const uint32_t grid_x =
        static_cast<uint32_t>((o_work + block_x - 1) / block_x);
    const uint32_t grid_y =
        static_cast<uint32_t>((S + block_y - 1) / block_y);
    const int64_t f_blocks = (F + block_z - 1) / block_z;
    const uint32_t grid_z =
        static_cast<uint32_t>(std::min<int64_t>(f_blocks, 65535));
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, grid_y, grid_z),
        dim3(static_cast<uint32_t>(block_x), static_cast<uint32_t>(block_y),
             static_cast<uint32_t>(block_z)),
        {}, 0, args.args());
  }

  DEFINE_NAME(CausalTransposeOverlapAddSnakeCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const CausalTransposeOverlapAddSnakeCuda*>(&other);
    return rhs && rhs->has_tail_ == has_tail_ && rhs->has_bias_ == has_bias_ &&
        rhs->write_raw_emit_ == write_raw_emit_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    using namespace mlx::core;
    const int64_t B = inputs[0].shape(0);
    const int64_t F = inputs[0].shape(1);
    const int64_t S = inputs[0].shape(3);
    const int64_t O = inputs[0].shape(4);
    Shape emit_shape{
        static_cast<ShapeElem>(B), static_cast<ShapeElem>(F * S),
        static_cast<ShapeElem>(O)};
    Shape tail_shape{
        static_cast<ShapeElem>(B), static_cast<ShapeElem>(S),
        static_cast<ShapeElem>(O)};
    if (write_raw_emit_) {
      return {emit_shape, emit_shape, tail_shape};
    }
    return {emit_shape, tail_shape};
  }

 private:
  bool has_tail_;
  bool has_bias_;
  bool write_raw_emit_;
};

class CausalDepthwiseConv1dCuda final : public mlx::core::Primitive {
 public:
  CausalDepthwiseConv1dCuda(
      mlx::core::Stream stream,
      bool has_history,
      bool has_bias,
      int32_t kernel)
      : Primitive(stream),
        has_history_(has_history),
        has_bias_(has_bias),
        kernel_(kernel) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("CausalDepthwiseConv1dCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs =
        2u + (has_history_ ? 1u : 0u) + (has_bias_ ? 1u : 0u);
    if (owned.size() != expected_inputs || outputs.size() != 2u) {
      throw std::invalid_argument(
          "CausalDepthwiseConv1dCuda: invalid input/output count");
    }
    const auto& x = owned[0];
    const auto& weight = owned[1];
    const auto dt = x.dtype();
    if (!is_supported_audio_float_dtype(dt) || x.ndim() != 3 ||
        kernel_ < 2 || kernel_ > 16 || weight.dtype() != dt) {
      throw std::invalid_argument("CausalDepthwiseConv1dCuda: invalid input");
    }
    const int64_t B = x.shape(0);
    const int64_t T_len = x.shape(1);
    const int64_t C = x.shape(2);
    const int64_t H = static_cast<int64_t>(kernel_ - 1);
    const bool weight_2d =
        weight.ndim() == 2 && weight.shape(0) == C && weight.shape(1) == kernel_;
    const bool weight_3d =
        weight.ndim() == 3 && weight.shape(0) == C &&
        weight.shape(1) == kernel_ && weight.shape(2) == 1;
    if (B < 1 || B > 65535 || T_len < 1 ||
        T_len > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 16 ||
        C < 1 || C > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        (!weight_2d && !weight_3d)) {
      throw std::invalid_argument("CausalDepthwiseConv1dCuda: invalid dimensions");
    }
    const size_t history_idx = 2u;
    const size_t bias_idx = has_history_ ? 3u : 2u;
    if (has_history_) {
      const auto& history = owned[history_idx];
      if (history.ndim() != 3 || history.shape(0) != B ||
          history.shape(1) != H || history.shape(2) != C ||
          history.dtype() != dt) {
        throw std::invalid_argument("CausalDepthwiseConv1dCuda: history mismatch");
      }
    }
    if (has_bias_) {
      const auto& bias = owned[bias_idx];
      if (bias.ndim() != 1 || bias.shape(0) != C || bias.dtype() != dt) {
        throw std::invalid_argument("CausalDepthwiseConv1dCuda: bias mismatch");
      }
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    auto& out = outputs[0];
    auto& out_next_history = outputs[1];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    out_next_history.set_data(cu::malloc_async(out_next_history.nbytes(), encoder));
    encoder.set_output_array(out);
    encoder.set_output_array(out_next_history);

    char entry_buf[128];
    const int k_const = (kernel_ == 7) ? 7 : 0;
    const int n_entry = std::snprintf(
        entry_buf,
        sizeof(entry_buf),
        "mlx_node_causal_depthwise_conv1d_cuda<%s,%s,%s,%d>",
        audio_dtype_cuda_name(dt),
        has_history_ ? "true" : "false",
        has_bias_ ? "true" : "false",
        k_const);
    if (n_entry <= 0 || static_cast<size_t>(n_entry) >= sizeof(entry_buf)) {
      throw std::runtime_error("CausalDepthwiseConv1dCuda: entry name overflow");
    }
    auto kernel = cu::jit_kernel(
        encoder.device(),
        audio_fused_ops_cuda_source,
        std::string_view(entry_buf, static_cast<size_t>(n_entry)));
    cu::KernelArgs args;
    args.append(x);
    if (has_history_) {
      args.append(owned[history_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(weight);
    if (has_bias_) {
      args.append(owned[bias_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append(out_next_history);
    args.append<int32_t>(static_cast<int32_t>(B));
    args.append<int32_t>(static_cast<int32_t>(T_len));
    args.append<int32_t>(static_cast<int32_t>(C));
    args.append<int32_t>(kernel_);

    const int block_x = C < 256
        ? static_cast<int>(((C + 31) / 32) * 32)
        : 256;
    const uint32_t grid_x =
        static_cast<uint32_t>((C + block_x - 1) / block_x);
    const uint32_t grid_y =
        static_cast<uint32_t>(std::min<int64_t>(T_len + 1, 65535));
    const uint32_t grid_z = static_cast<uint32_t>(B);
    encoder.add_kernel_node_raw(
        kernel,
        dim3(grid_x, grid_y, grid_z),
        dim3(static_cast<uint32_t>(block_x), 1, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(CausalDepthwiseConv1dCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const CausalDepthwiseConv1dCuda*>(&other);
    return rhs && rhs->has_history_ == has_history_ &&
        rhs->has_bias_ == has_bias_ && rhs->kernel_ == kernel_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    using namespace mlx::core;
    const int64_t B = inputs[0].shape(0);
    const int64_t C = inputs[0].shape(2);
    return {
        inputs[0].shape(),
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(kernel_ - 1),
              static_cast<ShapeElem>(C)},
    };
  }

 private:
  bool has_history_;
  bool has_bias_;
  int32_t kernel_;
};

class FusedAddBiasLayerNormCuda final : public mlx::core::Primitive {
 public:
  FusedAddBiasLayerNormCuda(
      mlx::core::Stream stream,
      bool has_bias,
      bool has_ln_bias,
      float eps)
      : Primitive(stream),
        has_bias_(has_bias),
        has_ln_bias_(has_ln_bias),
        eps_(eps) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("FusedAddBiasLayerNormCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const size_t expected_inputs =
        3u + (has_bias_ ? 1u : 0u) + (has_ln_bias_ ? 1u : 0u);
    if (owned.size() != expected_inputs) {
      throw std::invalid_argument(
          "FusedAddBiasLayerNormCuda: invalid input count");
    }
    const size_t res_idx = has_bias_ ? 2u : 1u;
    const size_t w_idx = has_bias_ ? 3u : 2u;
    const size_t ln_bias_idx = has_bias_ ? 4u : 3u;
    const auto& x = owned[0];
    const auto& res = owned[res_idx];
    const auto& w = owned[w_idx];
    const auto dt = x.dtype();
    if (!is_supported_audio_float_dtype(dt) || x.ndim() < 1 ||
        !std::isfinite(eps_) || eps_ < 0.0f) {
      throw std::invalid_argument("FusedAddBiasLayerNormCuda: invalid input");
    }
    const int64_t axis64 = x.shape(-1);
    const size_t total = x.size();
    if (axis64 < 1 || axis64 > 4096 || total == 0 ||
        (total % static_cast<size_t>(axis64)) != 0 ||
        res.shape() != x.shape() || res.dtype() != dt ||
        w.size() != static_cast<size_t>(axis64) || w.dtype() != dt) {
      throw std::invalid_argument("FusedAddBiasLayerNormCuda: invalid shape");
    }
    if (has_bias_) {
      const auto& bias = owned[1];
      if (bias.size() != static_cast<size_t>(axis64) || bias.dtype() != dt) {
        throw std::invalid_argument("FusedAddBiasLayerNormCuda: bias mismatch");
      }
    }
    if (has_ln_bias_) {
      const auto& ln_bias = owned[ln_bias_idx];
      if (ln_bias.size() != static_cast<size_t>(axis64) ||
          ln_bias.dtype() != dt) {
        throw std::invalid_argument(
            "FusedAddBiasLayerNormCuda: ln_bias mismatch");
      }
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1 ||
        rows64 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument(
          "FusedAddBiasLayerNormCuda: invalid row count");
    }

    for (const auto& arr : owned) {
      encoder.set_input_array(arr);
    }
    auto& h_out = outputs[0];
    auto& normed = outputs[1];
    h_out.set_data(cu::malloc_async(h_out.nbytes(), encoder));
    normed.set_data(cu::malloc_async(normed.nbytes(), encoder));
    encoder.set_output_array(h_out);
    encoder.set_output_array(normed);

    const int rows = static_cast<int>(rows64);
    const int axis = static_cast<int>(axis64);
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(x)) |
        (has_bias_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[1]))
                   : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(res)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(w)) |
        (has_ln_bias_
             ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[ln_bias_idx]))
             : uintptr_t{0}) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(h_out)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(normed));
    const bool aligned16 = (ptr_bits & uintptr_t{15}) == 0;
    const bool use_vec8 =
        (dt == bfloat16 || dt == float16) && ((axis & 7) == 0) && aligned16;
    const bool use_vec4 = (dt == float32) && ((axis & 3) == 0) && aligned16;

    const char* entry = nullptr;
    int lsize = 0;
    if (use_vec8) {
      static constexpr const char* kVec8Entries[2][2][2] = {
          {
              {"mlx_node_add_bias_layernorm_vec8_cuda<nv_bfloat16,false,false>",
               "mlx_node_add_bias_layernorm_vec8_cuda<nv_bfloat16,false,true>"},
              {"mlx_node_add_bias_layernorm_vec8_cuda<nv_bfloat16,true,false>",
               "mlx_node_add_bias_layernorm_vec8_cuda<nv_bfloat16,true,true>"},
          },
          {
              {"mlx_node_add_bias_layernorm_vec8_cuda<__half,false,false>",
               "mlx_node_add_bias_layernorm_vec8_cuda<__half,false,true>"},
              {"mlx_node_add_bias_layernorm_vec8_cuda<__half,true,false>",
               "mlx_node_add_bias_layernorm_vec8_cuda<__half,true,true>"},
          },
      };
      entry = kVec8Entries[dt == float16 ? 1 : 0][has_bias_ ? 1 : 0][has_ln_bias_ ? 1 : 0];
      const int nvec = axis >> 3;
      lsize = ((nvec + 31) / 32) * 32;
    } else if (use_vec4) {
      static constexpr const char* kVec4Entries[2][2] = {
          {"mlx_node_add_bias_layernorm_f4_cuda<false,false>",
           "mlx_node_add_bias_layernorm_f4_cuda<false,true>"},
          {"mlx_node_add_bias_layernorm_f4_cuda<true,false>",
           "mlx_node_add_bias_layernorm_f4_cuda<true,true>"},
      };
      entry = kVec4Entries[has_bias_ ? 1 : 0][has_ln_bias_ ? 1 : 0];
      const int nvec = axis >> 2;
      lsize = ((nvec + 31) / 32) * 32;
    } else {
      static constexpr const char* kEntries[3][2][2] = {
          {
              {"mlx_node_add_bias_layernorm_cuda<nv_bfloat16,false,false>",
               "mlx_node_add_bias_layernorm_cuda<nv_bfloat16,false,true>"},
              {"mlx_node_add_bias_layernorm_cuda<nv_bfloat16,true,false>",
               "mlx_node_add_bias_layernorm_cuda<nv_bfloat16,true,true>"},
          },
          {
              {"mlx_node_add_bias_layernorm_cuda<__half,false,false>",
               "mlx_node_add_bias_layernorm_cuda<__half,false,true>"},
              {"mlx_node_add_bias_layernorm_cuda<__half,true,false>",
               "mlx_node_add_bias_layernorm_cuda<__half,true,true>"},
          },
          {
              {"mlx_node_add_bias_layernorm_cuda<float,false,false>",
               "mlx_node_add_bias_layernorm_cuda<float,false,true>"},
              {"mlx_node_add_bias_layernorm_cuda<float,true,false>",
               "mlx_node_add_bias_layernorm_cuda<float,true,true>"},
          },
      };
      entry = kEntries[audio_dtype_index(dt)][has_bias_ ? 1 : 0][has_ln_bias_ ? 1 : 0];
      constexpr int n_reads = 4;
      lsize = ((axis + n_reads - 1) / n_reads + 31) / 32 * 32;
    }

    auto kernel = cu::jit_kernel(encoder.device(), audio_fused_ops_cuda_source, entry);
    cu::KernelArgs args;
    args.append(x);
    if (has_bias_) {
      args.append(owned[1]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(res);
    args.append(w);
    if (has_ln_bias_) {
      args.append(owned[ln_bias_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(h_out);
    args.append(normed);
    args.append<float>(eps_);
    args.append<int32_t>(rows);
    args.append<int32_t>(axis);

    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(rows), 1, 1),
        dim3(static_cast<uint32_t>(lsize), 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(FusedAddBiasLayerNormCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const FusedAddBiasLayerNormCuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_ &&
        rhs->has_ln_bias_ == has_ln_bias_ && rhs->eps_ == eps_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

 private:
  bool has_bias_;
  bool has_ln_bias_;
  float eps_;
};

class VisionQkvRopeSplitCuda final : public mlx::core::Primitive {
 public:
  VisionQkvRopeSplitCuda(
      mlx::core::Stream stream,
      int32_t num_heads,
      int32_t head_dim,
      int32_t batch_segments)
      : Primitive(stream),
        num_heads_(num_heads),
        head_dim_(head_dim),
        batch_segments_(batch_segments) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("VisionQkvRopeSplitCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    if (owned.size() != 3u) {
      throw std::invalid_argument("VisionQkvRopeSplitCuda: expected 3 inputs");
    }
    const auto& qkv = owned[0];
    const auto& cos_arr = owned[1];
    const auto& sin_arr = owned[2];
    const auto dt = qkv.dtype();
    if (!is_supported_audio_float_dtype(dt) ||
        cos_arr.dtype() != float32 || sin_arr.dtype() != float32 ||
        qkv.ndim() != 2 || cos_arr.ndim() != 2 || sin_arr.ndim() != 2 ||
        num_heads_ < 1 || head_dim_ < 2 || (head_dim_ & 1) != 0 ||
        batch_segments_ < 1) {
      throw std::invalid_argument("VisionQkvRopeSplitCuda: invalid input or params");
    }
    const int64_t S = qkv.shape(0);
    const int64_t half = static_cast<int64_t>(head_dim_) / 2;
    const int64_t expected_cols =
        3LL * static_cast<int64_t>(num_heads_) * static_cast<int64_t>(head_dim_);
    if (S < 1 ||
        S > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        (S % static_cast<int64_t>(batch_segments_)) != 0 ||
        qkv.shape(1) != expected_cols ||
        cos_arr.shape(0) != S || cos_arr.shape(1) != half ||
        sin_arr.shape(0) != S || sin_arr.shape(1) != half ||
        static_cast<int64_t>(num_heads_) * half >
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("VisionQkvRopeSplitCuda: shape mismatch");
    }
    const int64_t L = S / static_cast<int64_t>(batch_segments_);

    encoder.set_input_array(qkv);
    encoder.set_input_array(cos_arr);
    encoder.set_input_array(sin_arr);

    auto& out_q = outputs[0];
    auto& out_k = outputs[1];
    auto& out_v = outputs[2];
    out_q.set_data(cu::malloc_async(out_q.nbytes(), encoder));
    out_k.set_data(cu::malloc_async(out_k.nbytes(), encoder));
    out_v.set_data(cu::malloc_async(out_v.nbytes(), encoder));
    encoder.set_output_array(out_q);
    encoder.set_output_array(out_k);
    encoder.set_output_array(out_v);

    const uintptr_t elem_align_mask =
        (dt == float32) ? uintptr_t{15} : uintptr_t{7};
    const uintptr_t qkv_ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(qkv)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_q)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_k)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(out_v));
    const uintptr_t cs_ptr_bits =
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(cos_arr)) |
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(sin_arr));
    const bool use_vec4 =
        ((half & 3) == 0) &&
        ((qkv_ptr_bits & elem_align_mask) == 0) &&
        ((cs_ptr_bits & uintptr_t{15}) == 0);

    static constexpr const char* kVec4Entries[3][2] = {
        {"mlx_vision_qkv_rope_split_vec4_cuda<nv_bfloat16,false>",
         "mlx_vision_qkv_rope_split_vec4_cuda<nv_bfloat16,true>"},
        {"mlx_vision_qkv_rope_split_vec4_cuda<__half,false>",
         "mlx_vision_qkv_rope_split_vec4_cuda<__half,true>"},
        {"mlx_vision_qkv_rope_split_vec4_cuda<float,false>",
         "mlx_vision_qkv_rope_split_vec4_cuda<float,true>"},
    };
    static constexpr const char* kScalarEntries[3][2] = {
        {"mlx_vision_qkv_rope_split_cuda<nv_bfloat16,false>",
         "mlx_vision_qkv_rope_split_cuda<nv_bfloat16,true>"},
        {"mlx_vision_qkv_rope_split_cuda<__half,false>",
         "mlx_vision_qkv_rope_split_cuda<__half,true>"},
        {"mlx_vision_qkv_rope_split_cuda<float,false>",
         "mlx_vision_qkv_rope_split_cuda<float,true>"},
    };
    const int dt_idx = audio_dtype_index(dt);
    const int b1_idx = (batch_segments_ == 1) ? 1 : 0;
    const char* entry = use_vec4 ? kVec4Entries[dt_idx][b1_idx]
                                 : kScalarEntries[dt_idx][b1_idx];
    auto kernel = cu::jit_kernel(encoder.device(), vision_rope_cuda_source, entry);

    cu::KernelArgs args;
    args.append(qkv);
    args.append(cos_arr);
    args.append(sin_arr);
    args.append(out_q);
    args.append(out_k);
    args.append(out_v);
    args.append<int32_t>(static_cast<int32_t>(S));
    args.append<int32_t>(num_heads_);
    args.append<int32_t>(head_dim_);
    args.append<int32_t>(static_cast<int32_t>(L));

    const int64_t work_per_tok = static_cast<int64_t>(num_heads_) *
        (use_vec4 ? (half >> 2) : half);
    const int64_t aligned_work = ((work_per_tok + 31) / 32) * 32;
    const int block_x = static_cast<int>(
        std::min<int64_t>(256, std::max<int64_t>(32, aligned_work)));
    encoder.add_kernel_node_raw(
        kernel,
        dim3(static_cast<uint32_t>(S), 1, 1),
        dim3(static_cast<uint32_t>(block_x), 1, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(VisionQkvRopeSplitCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const VisionQkvRopeSplitCuda*>(&other);
    return rhs && rhs->num_heads_ == num_heads_ &&
        rhs->head_dim_ == head_dim_ &&
        rhs->batch_segments_ == batch_segments_;
  }
  std::vector<mlx::core::Shape> output_shapes(const std::vector<array>& inputs) override {
    using namespace mlx::core;
    const int64_t S = inputs[0].shape(0);
    const int64_t L = S / static_cast<int64_t>(batch_segments_);
    Shape out_shape{
        static_cast<ShapeElem>(batch_segments_),
        static_cast<ShapeElem>(num_heads_),
        static_cast<ShapeElem>(L),
        static_cast<ShapeElem>(head_dim_),
    };
    return {out_shape, out_shape, out_shape};
  }

 private:
  int32_t num_heads_;
  int32_t head_dim_;
  int32_t batch_segments_;
};

}  // namespace
#endif

namespace mlx_node_internal {

#ifdef MLX_NODE_CUDA_ENABLED
std::optional<mlx::core::array> fused_gate_binary_cuda(
    const mlx::core::array& gate,
    const mlx::core::array& value,
    bool is_swiglu) {
  if (!mlx::core::detail::in_grad_tracing() &&
      mlx::core::default_device() == mlx::core::Device::gpu &&
      gate.shape() == value.shape() && gate.dtype() == value.dtype() &&
      (gate.dtype() == mlx::core::bfloat16 ||
       gate.dtype() == mlx::core::float16 ||
       gate.dtype() == mlx::core::float32)) {
    return mlx::core::array(
        gate.shape(),
        gate.dtype(),
        std::make_shared<FusedGateBinaryCuda>(
            mlx::core::default_stream(mlx::core::Device::gpu), is_swiglu),
        {gate, value});
  }
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_rmsnorm_cuda(
    const mlx::core::array& x,
    const mlx::core::array& res,
    const mlx::core::array& w,
    const mlx::core::array& eps) {
  if (mlx::core::default_device() != mlx::core::Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  auto outs = mlx::core::array::make_arrays(
      {x.shape(), x.shape()},
      {dt, dt},
      std::make_shared<FusedAddRmsNormCuda>(
          mlx::core::default_stream(mlx::core::Device::gpu)),
      {x, res, w, eps});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<mlx::core::array> snake_beta_cuda(
    const mlx::core::array& x,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || x.ndim() < 1 || x.size() == 0) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 ||
      ch64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 ||
      rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  array a_in = alpha;
  array ib_in = inv_beta;
  if (!(alpha.dtype() == inv_beta.dtype() &&
        is_supported_audio_float_dtype(alpha.dtype()))) {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  auto outs = array::make_arrays(
      {x.shape()},
      {dt},
      std::make_shared<SnakeBetaCuda>(
          default_stream(Device::gpu), /*has_bias=*/false),
      {x, a_in, ib_in});
  return std::move(outs[0]);
}

std::optional<mlx::core::array> bias_snake_beta_cuda(
    const mlx::core::array& x,
    const mlx::core::array& bias,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || x.ndim() < 1 || x.size() == 0 ||
      bias.dtype() != dt) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 ||
      ch64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      bias.size() != static_cast<size_t>(ch64) ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 ||
      rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  array a_in = alpha;
  array ib_in = inv_beta;
  if (!(alpha.dtype() == inv_beta.dtype() &&
        is_supported_audio_float_dtype(alpha.dtype()))) {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  auto outs = array::make_arrays(
      {x.shape()},
      {dt},
      std::make_shared<SnakeBetaCuda>(
          default_stream(Device::gpu), /*has_bias=*/true),
      {x, bias, a_in, ib_in});
  return std::move(outs[0]);
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
add_bias_residual_snake_beta_cuda(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& residual,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (detail::in_grad_tracing() || default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || x.ndim() < 1 || x.size() == 0 ||
      residual.shape() != x.shape() || residual.dtype() != dt) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 ||
      ch64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->size() != static_cast<size_t>(ch64) ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 ||
      rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  array a_in = alpha;
  array ib_in = inv_beta;
  if (!(alpha.dtype() == inv_beta.dtype() &&
        is_supported_audio_float_dtype(alpha.dtype()))) {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  std::vector<array> ins;
  ins.reserve(has_bias ? 5u : 4u);
  ins.push_back(x);
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  ins.push_back(residual);
  ins.push_back(std::move(a_in));
  ins.push_back(std::move(ib_in));
  auto outs = array::make_arrays(
      {x.shape(), x.shape()},
      {dt, dt},
      std::make_shared<AddBiasResidualSnakeBetaCuda>(
          default_stream(Device::gpu), has_bias, /*write_h_out=*/true),
      std::move(ins));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<mlx::core::array>
add_bias_residual_snake_beta_only_cuda(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& residual,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta) {
  using namespace mlx::core;
  if (detail::in_grad_tracing() || default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || x.ndim() < 1 || x.size() == 0 ||
      residual.shape() != x.shape() || residual.dtype() != dt) {
    return std::nullopt;
  }
  const int64_t ch64 = x.shape(-1);
  if (ch64 < 1 ||
      ch64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      alpha.size() != static_cast<size_t>(ch64) ||
      inv_beta.size() != static_cast<size_t>(ch64)) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->size() != static_cast<size_t>(ch64) ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  const uint64_t rows64 = x.size() / static_cast<size_t>(ch64);
  if (rows64 < 1 ||
      rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  array a_in = alpha;
  array ib_in = inv_beta;
  if (!(alpha.dtype() == inv_beta.dtype() &&
        is_supported_audio_float_dtype(alpha.dtype()))) {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  std::vector<array> ins;
  ins.reserve(has_bias ? 5u : 4u);
  ins.push_back(x);
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  ins.push_back(residual);
  ins.push_back(std::move(a_in));
  ins.push_back(std::move(ib_in));
  auto outs = array::make_arrays(
      {x.shape()},
      {dt},
      std::make_shared<AddBiasResidualSnakeBetaCuda>(
          default_stream(Device::gpu), has_bias, /*write_h_out=*/false),
      std::move(ins));
  return std::move(outs[0]);
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_im2col_cuda(
    const mlx::core::array& input,
    const mlx::core::array* history_opt,
    int32_t kernel,
    int32_t dilation) {
  using namespace mlx::core;
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = input.dtype();
  if (!is_supported_audio_float_dtype(dt) || input.ndim() != 3 ||
      kernel < 2 || dilation < 1) {
    return std::nullopt;
  }
  const int64_t B = input.shape(0);
  const int64_t N = input.shape(1);
  const int64_t C = input.shape(2);
  const int64_t H =
      static_cast<int64_t>(kernel - 1) * static_cast<int64_t>(dilation);
  if (B < 1 || N < 1 || C < 1 || H < 1 || B > 65535 ||
      N > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      C > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      H > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      B * N > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      static_cast<int64_t>(kernel) * C >
          static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  const bool has_history = history_opt != nullptr;
  if (has_history) {
    if (history_opt->ndim() != 3 || history_opt->shape(0) != B ||
        history_opt->shape(1) != H || history_opt->shape(2) != C ||
        history_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  std::vector<array> ins;
  ins.reserve(has_history ? 2u : 1u);
  ins.push_back(input);
  if (has_history) {
    ins.push_back(*history_opt);
  }
  auto outs = array::make_arrays(
      {Shape{static_cast<ShapeElem>(B * N),
             static_cast<ShapeElem>(static_cast<int64_t>(kernel) * C)},
       Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
             static_cast<ShapeElem>(C)}},
      {dt, dt},
      std::make_shared<CausalIm2colCuda>(
          default_stream(Device::gpu), has_history, kernel, dilation),
      std::move(ins));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_transpose_overlap_add_cuda(
    const mlx::core::array& y,
    const mlx::core::array* tail_opt,
    const mlx::core::array* bias_opt) {
  using namespace mlx::core;
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = y.dtype();
  if (!is_supported_audio_float_dtype(dt) || y.ndim() != 5 || y.shape(2) != 2) {
    return std::nullopt;
  }
  const int64_t B = y.shape(0);
  const int64_t F = y.shape(1);
  const int64_t S = y.shape(3);
  const int64_t O = y.shape(4);
  if (B < 1 || F < 1 || S < 1 || O < 1 ||
      B > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      F > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      S > 65535 ||
      O > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      F * S > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  const bool has_tail = tail_opt != nullptr;
  const bool has_bias = bias_opt != nullptr;
  if (has_tail) {
    if (tail_opt->ndim() != 3 || tail_opt->shape(0) != B ||
        tail_opt->shape(1) != S || tail_opt->shape(2) != O ||
        tail_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  if (has_bias) {
    if (bias_opt->ndim() != 1 || bias_opt->shape(0) != O ||
        bias_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  std::vector<array> ins;
  ins.reserve(1u + (has_tail ? 1u : 0u) + (has_bias ? 1u : 0u));
  ins.push_back(y);
  if (has_tail) {
    ins.push_back(*tail_opt);
  }
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  auto outs = array::make_arrays(
      {Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(F * S),
             static_cast<ShapeElem>(O)},
       Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(S),
             static_cast<ShapeElem>(O)}},
      {dt, dt},
      std::make_shared<CausalTransposeOverlapAddCuda>(
          default_stream(Device::gpu), has_tail, has_bias),
      std::move(ins));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<std::vector<mlx::core::array>>
causal_transpose_overlap_add_snake_cuda(
    const mlx::core::array& y,
    const mlx::core::array* tail_opt,
    const mlx::core::array* bias_opt,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_alpha,
    bool write_raw_emit) {
  using namespace mlx::core;
  if (detail::in_grad_tracing() || default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = y.dtype();
  if (!is_supported_audio_float_dtype(dt) || y.ndim() != 5 || y.shape(2) != 2) {
    return std::nullopt;
  }
  const int64_t B = y.shape(0);
  const int64_t F = y.shape(1);
  const int64_t S = y.shape(3);
  const int64_t O = y.shape(4);
  if (B < 1 || F < 1 || S < 1 || O < 1 ||
      B > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      F > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      S > 65535 ||
      O > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      F * S > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      alpha.size() != static_cast<size_t>(O) ||
      inv_alpha.size() != static_cast<size_t>(O)) {
    return std::nullopt;
  }
  const bool has_tail = tail_opt != nullptr;
  const bool has_bias = bias_opt != nullptr;
  if (has_tail) {
    if (tail_opt->ndim() != 3 || tail_opt->shape(0) != B ||
        tail_opt->shape(1) != S || tail_opt->shape(2) != O ||
        tail_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  if (has_bias) {
    if (bias_opt->ndim() != 1 || bias_opt->shape(0) != O ||
        bias_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  array a_in = alpha;
  array ib_in = inv_alpha;
  if (!(alpha.dtype() == inv_alpha.dtype() &&
        is_supported_audio_float_dtype(alpha.dtype()))) {
    if (a_in.dtype() != float32) a_in = astype(a_in, float32);
    if (ib_in.dtype() != float32) ib_in = astype(ib_in, float32);
  }
  std::vector<array> ins;
  ins.reserve(3u + (has_tail ? 1u : 0u) + (has_bias ? 1u : 0u));
  ins.push_back(y);
  ins.push_back(std::move(a_in));
  ins.push_back(std::move(ib_in));
  if (has_tail) {
    ins.push_back(*tail_opt);
  }
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  Shape emit_shape{
      static_cast<ShapeElem>(B), static_cast<ShapeElem>(F * S),
      static_cast<ShapeElem>(O)};
  Shape tail_shape{
      static_cast<ShapeElem>(B), static_cast<ShapeElem>(S),
      static_cast<ShapeElem>(O)};
  std::vector<Shape> out_shapes;
  std::vector<Dtype> out_dtypes;
  if (write_raw_emit) {
    out_shapes = {emit_shape, emit_shape, tail_shape};
    out_dtypes = {dt, dt, dt};
  } else {
    out_shapes = {emit_shape, tail_shape};
    out_dtypes = {dt, dt};
  }
  return array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<CausalTransposeOverlapAddSnakeCuda>(
          default_stream(Device::gpu), has_tail, has_bias, write_raw_emit),
      std::move(ins));
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_bias_layernorm_cuda(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& res,
    const mlx::core::array& w,
    const mlx::core::array* ln_bias_opt,
    float eps_f32,
    int rows,
    int axis) {
  using namespace mlx::core;
  if (detail::in_grad_tracing() || default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || axis < 1 || axis > 4096 ||
      rows < 1 || !std::isfinite(eps_f32) || eps_f32 < 0.0f ||
      x.ndim() < 1 || x.shape(-1) != axis ||
      x.size() != static_cast<size_t>(rows) * static_cast<size_t>(axis) ||
      res.shape() != x.shape() || res.dtype() != dt ||
      w.ndim() != 1 || w.shape(0) != axis || w.dtype() != dt) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  const bool has_ln_bias = ln_bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->ndim() != 1 || bias_opt->shape(0) != axis ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  if (has_ln_bias &&
      (ln_bias_opt->ndim() != 1 || ln_bias_opt->shape(0) != axis ||
       ln_bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  std::vector<array> ins;
  ins.reserve(3u + (has_bias ? 1u : 0u) + (has_ln_bias ? 1u : 0u));
  ins.push_back(x);
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  ins.push_back(res);
  ins.push_back(w);
  if (has_ln_bias) {
    ins.push_back(*ln_bias_opt);
  }
  auto outs = array::make_arrays(
      {x.shape(), x.shape()},
      {dt, dt},
      std::make_shared<FusedAddBiasLayerNormCuda>(
          default_stream(Device::gpu), has_bias, has_ln_bias, eps_f32),
      std::move(ins));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

class FusedAddScaledBiasRmsNormCuda final : public mlx::core::Primitive {
 public:
  FusedAddScaledBiasRmsNormCuda(
      mlx::core::Stream stream,
      bool has_bias,
      float eps_val,
      float res_scale)
      : Primitive(stream),
        has_bias_(has_bias),
        eps_val_(eps_val),
        res_scale_(res_scale) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("FusedAddScaledBiasRmsNormCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& x = owned[0];
    const auto& delta = owned[1];
    const auto& w = has_bias_ ? owned[3] : owned[2];
    const int64_t axis64 = x.shape(-1);
    const size_t total = x.size();
    if (x.ndim() < 1 || axis64 < 1 ||
        axis64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        total == 0 || (total % static_cast<size_t>(axis64)) != 0 ||
        delta.shape() != x.shape() ||
        w.size() != static_cast<size_t>(axis64)) {
      throw std::invalid_argument("FusedAddScaledBiasRmsNormCuda: invalid shape");
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1 ||
        rows64 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("FusedAddScaledBiasRmsNormCuda: invalid rows");
    }
    const auto dt = x.dtype();
    if (delta.dtype() != dt || w.dtype() != dt ||
        (dt != bfloat16 && dt != float16 && dt != float32)) {
      throw std::invalid_argument("FusedAddScaledBiasRmsNormCuda: invalid dtype");
    }
    encoder.set_input_array(x);
    encoder.set_input_array(delta);
    if (has_bias_) {
      encoder.set_input_array(owned[2]);
    }
    encoder.set_input_array(w);

    auto& h_out = outputs[0];
    auto& normed_out = outputs[1];
    h_out.set_data(cu::malloc_async(h_out.nbytes(), encoder));
    normed_out.set_data(cu::malloc_async(normed_out.nbytes(), encoder));
    encoder.set_output_array(h_out);
    encoder.set_output_array(normed_out);

    const int axis = static_cast<int>(axis64);
    const int rows = static_cast<int>(rows64);
    const bool use_256 = axis <= 2048;
    const int block_size = use_256 ? 256 : 512;
    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int bs_idx = use_256 ? 0 : 1;
    const int b_idx = has_bias_ ? 1 : 0;
    static constexpr const char* kEntries[3][2][2] = {
        {
            {"mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<nv_bfloat16,256,false>",
             "mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<nv_bfloat16,256,true>"},
            {"mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<nv_bfloat16,512,false>",
             "mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<nv_bfloat16,512,true>"},
        },
        {
            {"mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<__half,256,false>",
             "mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<__half,256,true>"},
            {"mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<__half,512,false>",
             "mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<__half,512,true>"},
        },
        {
            {"mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<float,256,false>",
             "mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<float,256,true>"},
            {"mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<float,512,false>",
             "mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel<float,512,true>"},
        },
    };
    auto kernel = cu::jit_kernel(
        encoder.device(), add_rmsnorm_cuda_source, kEntries[dt_idx][bs_idx][b_idx]);
    cu::KernelArgs args;
    args.append(x);
    args.append(delta);
    if (has_bias_) {
      args.append(owned[2]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(w);
    args.append<float>(eps_val_);
    args.append<float>(res_scale_);
    args.append(h_out);
    args.append(normed_out);
    args.append<int32_t>(rows);
    args.append<int32_t>(axis);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(rows), 1, 1),
        dim3(static_cast<uint32_t>(block_size), 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(FusedAddScaledBiasRmsNormCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const FusedAddScaledBiasRmsNormCuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_ && rhs->eps_val_ == eps_val_ &&
        rhs->res_scale_ == res_scale_;
  }
  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

 private:
  bool has_bias_;
  float eps_val_;
  float res_scale_;
};

class FusedStackedGateBiasCuda final : public mlx::core::UnaryPrimitive {
 public:
  FusedStackedGateBiasCuda(mlx::core::Stream stream, bool is_swiglu, bool has_bias)
      : UnaryPrimitive(stream), is_swiglu_(is_swiglu), has_bias_(has_bias) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("FusedStackedGateBiasCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& stacked = owned[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const int64_t inter = stacked.shape(-1) / 2;
    const int64_t rows =
        inter > 0 ? static_cast<int64_t>(out.size()) / inter : 0;
    if (rows <= 0 || inter <= 0) {
      return;
    }
    encoder.set_input_array(stacked);
    if (has_bias_) {
      encoder.set_input_array(owned[1]);
    }
    encoder.set_output_array(out);

    const auto dt = stacked.dtype();
    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int sw_idx = is_swiglu_ ? 1 : 0;
    const int b_idx = has_bias_ ? 1 : 0;
    static constexpr const char* kEntries[3][2][2] = {
        {
            {"mlx_stacked_gate_bias_cuda_kernel<nv_bfloat16,false,false>",
             "mlx_stacked_gate_bias_cuda_kernel<nv_bfloat16,false,true>"},
            {"mlx_stacked_gate_bias_cuda_kernel<nv_bfloat16,true,false>",
             "mlx_stacked_gate_bias_cuda_kernel<nv_bfloat16,true,true>"},
        },
        {
            {"mlx_stacked_gate_bias_cuda_kernel<__half,false,false>",
             "mlx_stacked_gate_bias_cuda_kernel<__half,false,true>"},
            {"mlx_stacked_gate_bias_cuda_kernel<__half,true,false>",
             "mlx_stacked_gate_bias_cuda_kernel<__half,true,true>"},
        },
        {
            {"mlx_stacked_gate_bias_cuda_kernel<float,false,false>",
             "mlx_stacked_gate_bias_cuda_kernel<float,false,true>"},
            {"mlx_stacked_gate_bias_cuda_kernel<float,true,false>",
             "mlx_stacked_gate_bias_cuda_kernel<float,true,true>"},
        },
    };
    const bool vec8 =
        (stacked.itemsize() == 2) && ((inter & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(gpu_ptr<void>(stacked)) |
           (has_bias_ ? reinterpret_cast<uintptr_t>(gpu_ptr<void>(owned[1])) : 0u) |
           reinterpret_cast<uintptr_t>(gpu_ptr<void>(out))) & 15u) == 0);
    const int64_t work = vec8 ? (rows * (inter >> 3)) : (rows * inter);
    auto kernel = add_rmsnorm_hot_kernel(
        encoder.device(), kEntries[dt_idx][sw_idx][b_idx]);
    cu::KernelArgs args;
    args.append(stacked);
    if (has_bias_) {
      args.append(owned[1]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int64_t>(rows);
    args.append<int64_t>(inter);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>((work + 255) / 256), 1, 1),
        dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(FusedStackedGateBiasCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const FusedStackedGateBiasCuda*>(&other);
    return rhs && rhs->is_swiglu_ == is_swiglu_ && rhs->has_bias_ == has_bias_;
  }
  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.back() = static_cast<ShapeElem>(inputs[0].shape(-1) / 2);
    return {std::move(out_shape)};
  }

 private:
  bool is_swiglu_;
  bool has_bias_;
};

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_scaled_bias_rmsnorm_cuda(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& w,
    float eps_f32,
    float res_scale) {
  using namespace mlx::core;
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || delta.dtype() != dt ||
      w.dtype() != dt || x.ndim() < 1 || delta.shape() != x.shape()) {
    return std::nullopt;
  }
  const int64_t axis = x.shape(-1);
  if (axis < 1 || w.size() != static_cast<size_t>(axis)) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->ndim() != 1 || bias_opt->shape(0) != axis ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  std::vector<array> ins;
  ins.reserve(has_bias ? 4u : 3u);
  ins.push_back(x);
  ins.push_back(delta);
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  ins.push_back(w);
  auto outs = array::make_arrays(
      {x.shape(), x.shape()},
      {dt, dt},
      std::make_shared<FusedAddScaledBiasRmsNormCuda>(
          default_stream(Device::gpu), has_bias, eps_f32, res_scale),
      std::move(ins));
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}

std::optional<mlx::core::array> stacked_gate_bias_cuda(
    const mlx::core::array& stacked,
    const mlx::core::array* bias_opt,
    bool is_swiglu) {
  using namespace mlx::core;
  if (detail::in_grad_tracing() || default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = stacked.dtype();
  if (!is_supported_audio_float_dtype(dt) || stacked.ndim() < 1 ||
      stacked.size() == 0) {
    return std::nullopt;
  }
  const int64_t last_dim = stacked.shape(-1);
  if (last_dim < 2 || (last_dim % 2) != 0) {
    return std::nullopt;
  }
  const bool has_bias = bias_opt != nullptr;
  if (has_bias &&
      (bias_opt->ndim() != 1 || bias_opt->shape(0) != last_dim ||
       bias_opt->dtype() != dt)) {
    return std::nullopt;
  }
  Shape out_shape = stacked.shape();
  out_shape.back() = static_cast<ShapeElem>(last_dim / 2);
  std::vector<array> ins;
  ins.reserve(has_bias ? 2u : 1u);
  ins.push_back(stacked);
  if (has_bias) {
    ins.push_back(*bias_opt);
  }
  return array(
      std::move(out_shape),
      dt,
      std::make_shared<FusedStackedGateBiasCuda>(
          default_stream(Device::gpu), is_swiglu, has_bias),
      std::move(ins));
}

class FusedPostNormAddPreNormCuda final : public mlx::core::Primitive {
 public:
  FusedPostNormAddPreNormCuda(
      mlx::core::Stream stream,
      float eps_post,
      float eps_pre)
      : Primitive(stream), eps_post_(eps_post), eps_pre_(eps_pre) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("FusedPostNormAddPreNormCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    using namespace mlx::core;
    auto& encoder = cu::get_command_encoder(stream());
    auto owned = cu::contiguous_inputs(inputs, stream(), encoder);
    const auto& x = owned[0];
    const auto& delta = owned[1];
    const auto& w_post = owned[2];
    const auto& w_pre = owned[3];
    const int64_t axis64 = x.shape(-1);
    const size_t total = x.size();
    if (x.ndim() < 1 || axis64 < 1 ||
        axis64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        total == 0 || (total % static_cast<size_t>(axis64)) != 0 ||
        delta.shape() != x.shape() ||
        w_post.size() != static_cast<size_t>(axis64) ||
        w_pre.size() != static_cast<size_t>(axis64)) {
      throw std::invalid_argument("FusedPostNormAddPreNormCuda: invalid shape");
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1 ||
        rows64 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("FusedPostNormAddPreNormCuda: invalid rows");
    }
    const auto dt = x.dtype();
    if (delta.dtype() != dt || w_post.dtype() != dt || w_pre.dtype() != dt ||
        (dt != bfloat16 && dt != float16 && dt != float32)) {
      throw std::invalid_argument("FusedPostNormAddPreNormCuda: invalid dtype");
    }

    encoder.set_input_array(x);
    encoder.set_input_array(delta);
    encoder.set_input_array(w_post);
    encoder.set_input_array(w_pre);

    auto& h_out = outputs[0];
    auto& normed_out = outputs[1];
    h_out.set_data(cu::malloc_async(h_out.nbytes(), encoder));
    normed_out.set_data(cu::malloc_async(normed_out.nbytes(), encoder));
    encoder.set_output_array(h_out);
    encoder.set_output_array(normed_out);

    const int axis = static_cast<int>(axis64);
    const int rows = static_cast<int>(rows64);
    const bool use_256 = axis <= 2048;
    const int block_size = use_256 ? 256 : 512;
    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int bs_idx = use_256 ? 0 : 1;
    static constexpr const char* kEntries[3][2] = {
        {"mlx_fused_post_norm_add_pre_norm_cuda_kernel<nv_bfloat16,256>",
         "mlx_fused_post_norm_add_pre_norm_cuda_kernel<nv_bfloat16,512>"},
        {"mlx_fused_post_norm_add_pre_norm_cuda_kernel<__half,256>",
         "mlx_fused_post_norm_add_pre_norm_cuda_kernel<__half,512>"},
        {"mlx_fused_post_norm_add_pre_norm_cuda_kernel<float,256>",
         "mlx_fused_post_norm_add_pre_norm_cuda_kernel<float,512>"},
    };
    auto kernel = add_rmsnorm_hot_kernel(
        encoder.device(), kEntries[dt_idx][bs_idx]);
    cu::KernelArgs args;
    args.append(x);
    args.append(delta);
    args.append(w_post);
    args.append(w_pre);
    args.append<float>(eps_post_);
    args.append<float>(eps_pre_);
    args.append(h_out);
    args.append(normed_out);
    args.append<int32_t>(rows);
    args.append<int32_t>(axis);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(rows), 1, 1),
        dim3(static_cast<uint32_t>(block_size), 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(FusedPostNormAddPreNormCuda)
  bool is_equivalent(const mlx::core::Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const FusedPostNormAddPreNormCuda*>(&other);
    return rhs && rhs->eps_post_ == eps_post_ && rhs->eps_pre_ == eps_pre_;
  }
  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<array>& inputs) override {
    return {inputs[0].shape(), inputs[0].shape()};
  }

 private:
  float eps_post_;
  float eps_pre_;
};

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_post_norm_add_pre_norm_cuda(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& w_post,
    const mlx::core::array& w_pre,
    float eps_post,
    float eps_pre) {
  using namespace mlx::core;
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  const auto dt = x.dtype();
  if (!is_supported_audio_float_dtype(dt) || delta.dtype() != dt ||
      w_post.dtype() != dt || w_pre.dtype() != dt || x.ndim() < 1 ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }
  const int64_t axis = x.shape(-1);
  const size_t total = x.size();
  if (axis < 1 ||
      axis > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      total == 0 || (total % static_cast<size_t>(axis)) != 0 ||
      w_post.size() != static_cast<size_t>(axis) ||
      w_pre.size() != static_cast<size_t>(axis)) {
    return std::nullopt;
  }
  const size_t rows = total / static_cast<size_t>(axis);
  if (rows < 1 || rows > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return std::nullopt;
  }
  auto outs = array::make_arrays(
      {x.shape(), x.shape()},
      {dt, dt},
      std::make_shared<FusedPostNormAddPreNormCuda>(
          default_stream(Device::gpu), eps_post, eps_pre),
      {x, delta, w_post, w_pre});
  return std::make_pair(std::move(outs[0]), std::move(outs[1]));
}
#else
std::optional<mlx::core::array> fused_gate_binary_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    bool) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_rmsnorm_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<mlx::core::array> snake_beta_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<mlx::core::array> bias_snake_beta_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
add_bias_residual_snake_beta_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<mlx::core::array>
add_bias_residual_snake_beta_only_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_im2col_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    int32_t,
    int32_t) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_transpose_overlap_add_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array*) {
  return std::nullopt;
}

std::optional<std::vector<mlx::core::array>>
causal_transpose_overlap_add_snake_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array*,
    const mlx::core::array&,
    const mlx::core::array&,
    bool) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_bias_layernorm_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array*,
    float,
    int,
    int) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_scaled_bias_rmsnorm_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array*,
    const mlx::core::array&,
    float,
    float) {
  return std::nullopt;
}

std::optional<mlx::core::array> stacked_gate_bias_cuda(
    const mlx::core::array&,
    const mlx::core::array*,
    bool) {
  return std::nullopt;
}

std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_post_norm_add_pre_norm_cuda(
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    const mlx::core::array&,
    float,
    float) {
  return std::nullopt;
}
#endif

}  // namespace mlx_node_internal

// Fused residual-add + PreciseF32 RMSNorm on CUDA:
//   h = T(float(x) + float(residual))
//   normed = T((float(h) * rsqrt(mean(h^2) + eps)) * weight_f32)
// Bit-identical to h = x + residual; rms_norm(h.astype(f32), weight_f32, eps).astype(T).
extern "C" bool mlx_fused_add_rmsnorm_precise_f32_cuda(
    mlx_array* x_handle,
    mlx_array* residual_handle,
    mlx_array* weight_f32_handle,
    float eps,
    mlx_array** out_h,
    mlx_array** out_normed) {
  if (out_h) *out_h = nullptr;
  if (out_normed) *out_normed = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!x_handle || !residual_handle || !weight_f32_handle || !out_h ||
        !out_normed || default_device() != Device::gpu) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& res = *reinterpret_cast<array*>(residual_handle);
    const auto& w = *reinterpret_cast<array*>(weight_f32_handle);
    const auto dt = x.dtype();
    if (x.ndim() < 1 || res.shape() != x.shape() || res.dtype() != dt ||
        (dt != bfloat16 && dt != float16) || w.dtype() != float32) {
      return false;
    }
    const int64_t axis64 = x.shape(-1);
    if (axis64 < 1 ||
        axis64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    const size_t axis = static_cast<size_t>(axis64);
    const size_t total = x.size();
    if (w.size() != axis || total == 0 || (total % axis) != 0 ||
        res.size() != total) {
      return false;
    }
    const size_t rows64 = total / axis;
    if (rows64 < 1 ||
        rows64 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    auto outs = array::make_arrays(
        {x.shape(), x.shape()},
        {dt, dt},
        std::make_shared<FusedAddRmsNormCuda>(
            default_stream(Device::gpu),
            /*precise_f32=*/true,
            /*has_res=*/true,
            /*has_eps_arr=*/false,
            eps),
        {x, res, w});
    *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_fused_add_rmsnorm_precise_f32_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(
        stderr, "mlx_fused_add_rmsnorm_precise_f32_cuda: unknown exception\n");
    return false;
  }
#else
  (void)x_handle;
  (void)residual_handle;
  (void)weight_f32_handle;
  (void)eps;
  return false;
#endif
}

// Standalone PreciseF32 RMSNorm on CUDA (no residual):
//   normed = T((float(x) * rsqrt(mean(x^2) + eps)) * weight_f32)
// Bit-identical to rms_norm(x.astype(f32), weight_f32, eps).astype(T).
extern "C" mlx_array* mlx_rmsnorm_precise_f32_cuda(
    mlx_array* x_handle,
    mlx_array* weight_f32_handle,
    float eps) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!x_handle || !weight_f32_handle || default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& w = *reinterpret_cast<array*>(weight_f32_handle);
    const auto dt = x.dtype();
    if (x.ndim() < 1 || (dt != bfloat16 && dt != float16) ||
        w.dtype() != float32) {
      return nullptr;
    }
    const int64_t axis64 = x.shape(-1);
    if (axis64 < 1 ||
        axis64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return nullptr;
    }
    const size_t axis = static_cast<size_t>(axis64);
    const size_t total = x.size();
    if (w.size() != axis || total == 0 || (total % axis) != 0) {
      return nullptr;
    }
    const size_t rows64 = total / axis;
    if (rows64 < 1 ||
        rows64 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return nullptr;
    }
    auto outs = array::make_arrays(
        {x.shape()},
        {dt},
        std::make_shared<FusedAddRmsNormCuda>(
            default_stream(Device::gpu),
            /*precise_f32=*/true,
            /*has_res=*/false,
            /*has_eps_arr=*/false,
            eps),
        {x, w});
    return reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_rmsnorm_precise_f32_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_rmsnorm_precise_f32_cuda: unknown exception\n");
    return nullptr;
  }
#else
  (void)x_handle;
  (void)weight_f32_handle;
  (void)eps;
  return nullptr;
#endif
}

// Fused CUDA 2D Vision RoPE + QKV split + layout transpose:
//   qkv: [S, 3 * H * D] (BF16/FP16/FP32) laid out as [S, 3, H, D]
//   cos, sin: [S, D / 2] (FP32) untiled half-dim
//   out_q, out_k, out_v: 3 x [K, H, L, D] (same dtype as qkv), L = S / K
// Applies exact FP32 RoPE without FMA contraction to Q and K, and copies V.
extern "C" bool mlx_vision_qkv_rope_split_cuda(
    const mlx_array* qkv_handle,
    const mlx_array* cos_handle,
    const mlx_array* sin_handle,
    int32_t num_heads,
    int32_t head_dim,
    int32_t batch_segments,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!qkv_handle || !cos_handle || !sin_handle || !out_q || !out_k ||
        !out_v || default_device() != Device::gpu) {
      return false;
    }
    if (num_heads < 1 || head_dim < 2 || (head_dim & 1) != 0 ||
        batch_segments < 1) {
      return false;
    }
    const auto& qkv = *reinterpret_cast<const array*>(qkv_handle);
    const auto& cos_arr = *reinterpret_cast<const array*>(cos_handle);
    const auto& sin_arr = *reinterpret_cast<const array*>(sin_handle);
    const auto dt = qkv.dtype();
    if (!is_supported_audio_float_dtype(dt) ||
        cos_arr.dtype() != float32 || sin_arr.dtype() != float32 ||
        qkv.ndim() != 2 || cos_arr.ndim() != 2 || sin_arr.ndim() != 2) {
      return false;
    }
    const int64_t S = qkv.shape(0);
    const int64_t half = static_cast<int64_t>(head_dim) / 2;
    const int64_t expected_cols =
        3LL * static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
    if (S < 1 ||
        S > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        (S % static_cast<int64_t>(batch_segments)) != 0 ||
        qkv.shape(1) != expected_cols ||
        cos_arr.shape(0) != S || cos_arr.shape(1) != half ||
        sin_arr.shape(0) != S || sin_arr.shape(1) != half ||
        static_cast<int64_t>(num_heads) * half >
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    const int64_t L = S / static_cast<int64_t>(batch_segments);
    Shape out_shape{
        static_cast<ShapeElem>(batch_segments),
        static_cast<ShapeElem>(num_heads),
        static_cast<ShapeElem>(L),
        static_cast<ShapeElem>(head_dim),
    };
    auto outs = array::make_arrays(
        {out_shape, out_shape, out_shape},
        {dt, dt, dt},
        std::make_shared<VisionQkvRopeSplitCuda>(
            default_stream(Device::gpu), num_heads, head_dim, batch_segments),
        {qkv, cos_arr, sin_arr});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
    return true;
  } catch (const std::exception& e) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::fprintf(stderr, "mlx_vision_qkv_rope_split_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    if (out_q && *out_q) {
      delete reinterpret_cast<mlx::core::array*>(*out_q);
      *out_q = nullptr;
    }
    if (out_k && *out_k) {
      delete reinterpret_cast<mlx::core::array*>(*out_k);
      *out_k = nullptr;
    }
    if (out_v && *out_v) {
      delete reinterpret_cast<mlx::core::array*>(*out_v);
      *out_v = nullptr;
    }
    std::fprintf(stderr, "mlx_vision_qkv_rope_split_cuda: unknown exception\n");
    return false;
  }
#else
  (void)qkv_handle;
  (void)cos_handle;
  (void)sin_handle;
  (void)num_heads;
  (void)head_dim;
  (void)batch_segments;
  return false;
#endif
}

// Fused streaming CausalDepthwiseConv1d (groups == C, dilation == 1, 2 <= K <= 16)
// + optional bias + next_history update on CUDA in a single kernel launch.
// Inputs:
//   x:        [B, T, C] (F32/BF16/FP16)
//   history:  optional [B, K-1, C] (same dtype; nullptr treated as zeros)
//   weight:   [C, K] or [C, K, 1] (same dtype)
//   bias_opt: optional [C] (same dtype)
// Outputs:
//   out:          [B, T, C]
//   next_history: [B, K-1, C]
extern "C" bool mlx_causal_depthwise_conv1d_cuda(
    mlx_array* x_handle,
    mlx_array* history_handle,
    mlx_array* weight_handle,
    mlx_array* bias_opt_handle,
    mlx_array** out,
    mlx_array** next_history) {
  if (out) *out = nullptr;
  if (next_history) *next_history = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!x_handle || !weight_handle || !out || !next_history ||
        detail::in_grad_tracing() || default_device() != Device::gpu) {
      return false;
    }
    const auto& x = *reinterpret_cast<const array*>(x_handle);
    const auto* history =
        history_handle ? reinterpret_cast<const array*>(history_handle) : nullptr;
    const auto& weight = *reinterpret_cast<const array*>(weight_handle);
    const auto* bias =
        bias_opt_handle ? reinterpret_cast<const array*>(bias_opt_handle) : nullptr;
    const auto dt = x.dtype();
    if (!is_supported_audio_float_dtype(dt) || x.ndim() != 3 ||
        weight.dtype() != dt) {
      return false;
    }
    const int64_t B = x.shape(0);
    const int64_t T_len = x.shape(1);
    const int64_t C = x.shape(2);
    if (B < 1 || B > 65535 || T_len < 1 ||
        T_len > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 16 ||
        C < 1 || C > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    int64_t K = 0;
    if (weight.ndim() == 2 && weight.shape(0) == C) {
      K = weight.shape(1);
    } else if (weight.ndim() == 3 && weight.shape(0) == C && weight.shape(2) == 1) {
      K = weight.shape(1);
    } else {
      return false;
    }
    if (K < 2 || K > 16) {
      return false;
    }
    const int64_t H = K - 1;
    const bool has_history = history != nullptr;
    const bool has_bias = bias != nullptr;
    if (has_history) {
      if (history->ndim() != 3 || history->shape(0) != B ||
          history->shape(1) != H || history->shape(2) != C ||
          history->dtype() != dt) {
        return false;
      }
    }
    if (has_bias) {
      if (bias->ndim() != 1 || bias->shape(0) != C || bias->dtype() != dt) {
        return false;
      }
    }

    std::vector<array> ins;
    ins.reserve(2u + (has_history ? 1u : 0u) + (has_bias ? 1u : 0u));
    ins.push_back(x);
    ins.push_back(weight);
    if (has_history) {
      ins.push_back(*history);
    }
    if (has_bias) {
      ins.push_back(*bias);
    }
    auto outs = array::make_arrays(
        {x.shape(),
         Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
               static_cast<ShapeElem>(C)}},
        {dt, dt},
        std::make_shared<CausalDepthwiseConv1dCuda>(
            default_stream(Device::gpu),
            has_history,
            has_bias,
            static_cast<int32_t>(K)),
        std::move(ins));
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *next_history = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    if (out && *out) {
      delete reinterpret_cast<mlx::core::array*>(*out);
      *out = nullptr;
    }
    if (next_history && *next_history) {
      delete reinterpret_cast<mlx::core::array*>(*next_history);
      *next_history = nullptr;
    }
    std::fprintf(stderr, "mlx_causal_depthwise_conv1d_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    if (out && *out) {
      delete reinterpret_cast<mlx::core::array*>(*out);
      *out = nullptr;
    }
    if (next_history && *next_history) {
      delete reinterpret_cast<mlx::core::array*>(*next_history);
      *next_history = nullptr;
    }
    std::fprintf(stderr, "mlx_causal_depthwise_conv1d_cuda: unknown exception\n");
    return false;
  }
#else
  (void)x_handle;
  (void)history_handle;
  (void)weight_handle;
  (void)bias_opt_handle;
  return false;
#endif
}

#ifdef MLX_NODE_CUDA_ENABLED
namespace mlx_node::muse_glimmer_cuda {

void precompile_fused_ops_module(mlx::core::cu::Device& device) {
  (void)add_rmsnorm_hot_kernel(device, kHotAddRmsNormEntries[0]);
}

}  // namespace mlx_node::muse_glimmer_cuda
#endif
