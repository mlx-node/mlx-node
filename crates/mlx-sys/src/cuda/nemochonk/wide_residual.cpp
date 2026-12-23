#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cuda/nemochonk/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include <cstdlib>
#include <deque>
#include <iostream>
#include <string>
#include <string_view>
#include <typeinfo>

namespace mlx_node::nemochonk_cuda {
namespace {

using mlx::core::array;
using mlx::core::Dtype;
using mlx::core::Primitive;
using mlx::core::Shape;
using mlx::core::Stream;
namespace cu = mlx::core::cu;

static const char kWideResidualSource[] =
#include "cuda/nemochonk/wide_residual.cu.inc"
    ;

bool wide_residual_disk_cache_enabled() {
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

CUfunction wide_residual_kernel(cu::Device& device, std::string_view entry) {
  struct DeviceKernelTable {
    std::deque<std::string> entry_storage;
    std::unordered_map<std::string_view, CUfunction> kernels;
  };

  const int dev_id = device.cuda_device();
  thread_local std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>
      tl_tables;

  if (auto it = tl_tables.find(dev_id); it != tl_tables.end()) {
    const auto& kernels = it->second->kernels;
    if (auto kit = kernels.find(entry); kit != kernels.end()) {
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
      static constexpr const char* kAllEntries[] = {
          "nemochonk_wide_read_norm",
          "nemochonk_wide_dual_read_norm",
          "nemochonk_wide_write",
          "nemochonk_wide_write_read_norm",
          "nemochonk_wide_write_dual_read_norm",
      };

      const std::string_view src(
          kWideResidualSource, sizeof(kWideResidualSource) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = wide_residual_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_nemochonk_wide_residual_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_nemochonk_wide_residual_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));

      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kAllEntries));
            for (const char* name : kAllEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);

      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kAllEntries));
      for (const char* name : kAllEntries) {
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
  if (auto kit = table->kernels.find(entry); kit != table->kernels.end()) {
    return kit->second;
  }
  throw std::runtime_error(
      "nemochonk_cuda wide_residual_kernel: unknown entry '" + std::string(entry) + "'");
}

inline array align_wide_vec(
    const array& a, uint32_t D, const Stream& s, cu::CommandEncoder& enc) {
  if ((D & 7u) == 0u) {
    return cu::ensure_row_contiguous_aligned<16>(a, s, enc);
  }
  if ((D & 3u) == 0u) {
    return (a.dtype() == mlx::core::float32)
        ? cu::ensure_row_contiguous_aligned<16>(a, s, enc)
        : cu::ensure_row_contiguous_aligned<8>(a, s, enc);
  }
  return (a.dtype() == mlx::core::float32)
      ? cu::ensure_row_contiguous_aligned<4>(a, s, enc)
      : cu::ensure_row_contiguous_aligned<2>(a, s, enc);
}

inline array align_wide_scalar(
    const array& a, const Stream& s, cu::CommandEncoder& enc) {
  return (a.dtype() == mlx::core::float32)
      ? cu::ensure_row_contiguous_aligned<4>(a, s, enc)
      : cu::ensure_row_contiguous_aligned<2>(a, s, enc);
}

inline bool can_donate_wide_r(
    const std::vector<array>& inputs,
    const array& r_aligned,
    const array& out_r,
    bool r_in_donatable) {
  const array& r_in = inputs[0];
  if (!r_in_donatable ||
      r_aligned.data_shared_ptr() != r_in.data_shared_ptr() ||
      !r_in.flags().row_contiguous ||
      r_in.shape() != out_r.shape() ||
      r_in.dtype() != out_r.dtype() ||
      r_in.data_size() != out_r.size() ||
      r_in.buffer_size() > std::max<size_t>(out_r.nbytes() * 2u, 1024u)) {
    return false;
  }
  const auto& r_ptr = r_in.data_shared_ptr();
  for (size_t i = 1; i < inputs.size(); ++i) {
    if (inputs[i].data_shared_ptr() == r_ptr) {
      return false;
    }
  }
  return true;
}

class WideReadNormCuda final : public Primitive {
 public:
  WideReadNormCuda(Stream s, float eps) : Primitive(s), eps_(eps) {}
  DEFINE_NAME(WideReadNormCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    return eps_ == static_cast<const WideReadNormCuda&>(other).eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), inputs[0].shape(2)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("WideReadNormCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);
    const uint32_t T = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(inputs[0].shape(2));

    array r = align_wide_vec(inputs[0], D, s, enc);
    array logit = align_wide_scalar(inputs[1], s, enc);
    array nw = align_wide_vec(inputs[2], D, s, enc);

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), enc));

    enc.set_input_array(r);
    enc.set_input_array(logit);
    enc.set_input_array(nw);
    enc.set_output_array(out);

    uint32_t flags = 0u;
    if (r.dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (logit.dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (nw.dtype() == mlx::core::float32) flags |= (1u << 2u);

    auto fn = wide_residual_kernel(enc.device(), "nemochonk_wide_read_norm");
    ensure_smem_carveout(fn, 0);

    cu::KernelArgs args;
    args.append(r);
    args.append(logit);
    args.append(nw);
    args.append(out);
    args.append<uint32_t>(T);
    args.append<uint32_t>(S);
    args.append<uint32_t>(D);
    args.append<float>(eps_);
    args.append<uint32_t>(flags);
    enc.add_kernel_node_raw(fn, dim3(T, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float eps_;
};

class WideDualReadNormCuda final : public Primitive {
 public:
  WideDualReadNormCuda(Stream s, float eps) : Primitive(s), eps_(eps) {}
  DEFINE_NAME(WideDualReadNormCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    return eps_ == static_cast<const WideDualReadNormCuda&>(other).eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s{inputs[0].shape(0), inputs[0].shape(2)};
    return {out_s, out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("WideDualReadNormCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);
    const uint32_t T = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(inputs[0].shape(2));

    array r = align_wide_vec(inputs[0], D, s, enc);
    array la = align_wide_scalar(inputs[1], s, enc);
    array wa = align_wide_vec(inputs[2], D, s, enc);
    array lb = align_wide_scalar(inputs[3], s, enc);
    array wb = align_wide_vec(inputs[4], D, s, enc);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), enc));

    enc.set_input_array(r);
    enc.set_input_array(la);
    enc.set_input_array(wa);
    enc.set_input_array(lb);
    enc.set_input_array(wb);
    enc.set_output_array(outputs[0]);
    enc.set_output_array(outputs[1]);

    uint32_t flags = 0u;
    if (r.dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (la.dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (wa.dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (lb.dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (wb.dtype() == mlx::core::float32) flags |= (1u << 4u);

    auto fn = wide_residual_kernel(enc.device(), "nemochonk_wide_dual_read_norm");
    ensure_smem_carveout(fn, 0);

    cu::KernelArgs args;
    args.append(r);
    args.append(la);
    args.append(wa);
    args.append(lb);
    args.append(wb);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint32_t>(T);
    args.append<uint32_t>(S);
    args.append<uint32_t>(D);
    args.append<float>(eps_);
    args.append<uint32_t>(flags);
    enc.add_kernel_node_raw(fn, dim3(T, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float eps_;
};

class WideWriteCuda final : public Primitive {
 public:
  WideWriteCuda(Stream s, float max_forget, bool has_u_b)
      : Primitive(s), max_forget_(max_forget), has_u_b_(has_u_b) {}
  DEFINE_NAME(WideWriteCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const WideWriteCuda&>(other);
    return max_forget_ == o.max_forget_ && has_u_b_ == o.has_u_b_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("WideWriteCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    // inputs: [R, u_a, write_logit, retention_logit, (optional u_b)]
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);
    const uint32_t T = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(inputs[0].shape(2));

    const bool r_in_donatable = inputs[0].is_donatable();
    array r = align_wide_vec(inputs[0], D, s, enc);
    array ua = align_wide_vec(inputs[1], D, s, enc);
    array wl = align_wide_scalar(inputs[2], s, enc);
    array rl = align_wide_scalar(inputs[3], s, enc);
    std::optional<array> ub;
    if (has_u_b_) {
      ub.emplace(align_wide_vec(inputs[4], D, s, enc));
    }

    auto& out = outputs[0];
    if (can_donate_wide_r(inputs, r, out, r_in_donatable)) {
      out.copy_shared_buffer(r);
    } else {
      out.set_data(cu::malloc_async(out.nbytes(), enc));
    }

    enc.set_input_array(r);
    enc.set_input_array(ua);
    if (has_u_b_) enc.set_input_array(*ub);
    enc.set_input_array(wl);
    enc.set_input_array(rl);
    enc.set_output_array(out);

    uint32_t flags = 0u;
    if (r.dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (has_u_b_) flags |= (1u << 1u);
    if (ua.dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (has_u_b_ && ub->dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (wl.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (rl.dtype() == mlx::core::float32) flags |= (1u << 5u);

    auto fn = wide_residual_kernel(enc.device(), "nemochonk_wide_write");
    ensure_smem_carveout(fn, 0);

    cu::KernelArgs args;
    args.append(r);
    args.append(ua);
    if (has_u_b_) {
      args.append(*ub);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(wl);
    args.append(rl);
    args.append(out);
    args.append<uint32_t>(T);
    args.append<uint32_t>(S);
    args.append<uint32_t>(D);
    args.append<float>(max_forget_);
    args.append<uint32_t>(flags);

    const uint32_t grid_x = ((D & 7u) == 0u)
        ? (((D >> 3u) + 255u) / 256u)
        : (((D & 3u) == 0u) ? (((D >> 2u) + 255u) / 256u) : ((D + 255u) / 256u));
    enc.add_kernel_node_raw(fn, dim3(grid_x, T, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float max_forget_;
  bool has_u_b_;
};

class WideWriteReadNormCuda final : public Primitive {
 public:
  WideWriteReadNormCuda(Stream s, float max_forget, float eps, bool has_u_b)
      : Primitive(s), max_forget_(max_forget), eps_(eps), has_u_b_(has_u_b) {}
  DEFINE_NAME(WideWriteReadNormCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const WideWriteReadNormCuda&>(other);
    return max_forget_ == o.max_forget_ && eps_ == o.eps_ && has_u_b_ == o.has_u_b_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), Shape{inputs[0].shape(0), inputs[0].shape(2)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("WideWriteReadNormCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    // inputs: [R, u_a, write_logit, retention_logit, next_read_logit, next_norm_w, (optional u_b)]
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);
    const uint32_t T = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(inputs[0].shape(2));

    const bool r_in_donatable = inputs[0].is_donatable();
    array r = align_wide_vec(inputs[0], D, s, enc);
    array ua = align_wide_vec(inputs[1], D, s, enc);
    array wl = align_wide_scalar(inputs[2], s, enc);
    array rl = align_wide_scalar(inputs[3], s, enc);
    array nl = align_wide_scalar(inputs[4], s, enc);
    array nw = align_wide_vec(inputs[5], D, s, enc);
    std::optional<array> ub;
    if (has_u_b_) {
      ub.emplace(align_wide_vec(inputs[6], D, s, enc));
    }

    if (can_donate_wide_r(inputs, r, outputs[0], r_in_donatable)) {
      outputs[0].copy_shared_buffer(r);
    } else {
      outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));
    }
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), enc));

    enc.set_input_array(r);
    enc.set_input_array(ua);
    if (has_u_b_) enc.set_input_array(*ub);
    enc.set_input_array(wl);
    enc.set_input_array(rl);
    enc.set_input_array(nl);
    enc.set_input_array(nw);
    enc.set_output_array(outputs[0]);
    enc.set_output_array(outputs[1]);

    uint32_t flags = 0u;
    if (r.dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (has_u_b_) flags |= (1u << 1u);
    if (ua.dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (has_u_b_ && ub->dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (wl.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (rl.dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (nl.dtype() == mlx::core::float32) flags |= (1u << 6u);
    if (nw.dtype() == mlx::core::float32) flags |= (1u << 7u);

    auto fn = wide_residual_kernel(enc.device(), "nemochonk_wide_write_read_norm");
    ensure_smem_carveout(fn, 0);

    cu::KernelArgs args;
    args.append(r);
    args.append(ua);
    if (has_u_b_) {
      args.append(*ub);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(wl);
    args.append(rl);
    args.append(nl);
    args.append(nw);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint32_t>(T);
    args.append<uint32_t>(S);
    args.append<uint32_t>(D);
    args.append<float>(max_forget_);
    args.append<float>(eps_);
    args.append<uint32_t>(flags);
    enc.add_kernel_node_raw(fn, dim3(T, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float max_forget_;
  float eps_;
  bool has_u_b_;
};

class WideWriteDualReadNormCuda final : public Primitive {
 public:
  WideWriteDualReadNormCuda(Stream s, float max_forget, float eps, bool has_u_b)
      : Primitive(s), max_forget_(max_forget), eps_(eps), has_u_b_(has_u_b) {}
  DEFINE_NAME(WideWriteDualReadNormCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const WideWriteDualReadNormCuda&>(other);
    return max_forget_ == o.max_forget_ && eps_ == o.eps_ && has_u_b_ == o.has_u_b_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape x_s{inputs[0].shape(0), inputs[0].shape(2)};
    return {inputs[0].shape(), x_s, x_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("WideWriteDualReadNormCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    // inputs: [R, u_a, write_logit, retention_logit, read_logit_a, norm_w_a,
    //          read_logit_b, norm_w_b, (optional u_b)]
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);
    const uint32_t T = static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(inputs[0].shape(2));

    const bool r_in_donatable = inputs[0].is_donatable();
    array r = align_wide_vec(inputs[0], D, s, enc);
    array ua = align_wide_vec(inputs[1], D, s, enc);
    array wl = align_wide_scalar(inputs[2], s, enc);
    array rl = align_wide_scalar(inputs[3], s, enc);
    array la = align_wide_scalar(inputs[4], s, enc);
    array wa = align_wide_vec(inputs[5], D, s, enc);
    array lb = align_wide_scalar(inputs[6], s, enc);
    array wb = align_wide_vec(inputs[7], D, s, enc);
    std::optional<array> ub;
    if (has_u_b_) {
      ub.emplace(align_wide_vec(inputs[8], D, s, enc));
    }

    if (can_donate_wide_r(inputs, r, outputs[0], r_in_donatable)) {
      outputs[0].copy_shared_buffer(r);
    } else {
      outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));
    }
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), enc));
    outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), enc));

    enc.set_input_array(r);
    enc.set_input_array(ua);
    if (has_u_b_) enc.set_input_array(*ub);
    enc.set_input_array(wl);
    enc.set_input_array(rl);
    enc.set_input_array(la);
    enc.set_input_array(wa);
    enc.set_input_array(lb);
    enc.set_input_array(wb);
    enc.set_output_array(outputs[0]);
    enc.set_output_array(outputs[1]);
    enc.set_output_array(outputs[2]);

    uint32_t flags = 0u;
    if (r.dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (has_u_b_) flags |= (1u << 1u);
    if (ua.dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (has_u_b_ && ub->dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (wl.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (rl.dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (la.dtype() == mlx::core::float32) flags |= (1u << 6u);
    if (wa.dtype() == mlx::core::float32) flags |= (1u << 7u);
    if (lb.dtype() == mlx::core::float32) flags |= (1u << 8u);
    if (wb.dtype() == mlx::core::float32) flags |= (1u << 9u);

    auto fn = wide_residual_kernel(enc.device(), "nemochonk_wide_write_dual_read_norm");
    ensure_smem_carveout(fn, 0);

    cu::KernelArgs args;
    args.append(r);
    args.append(ua);
    if (has_u_b_) {
      args.append(*ub);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(wl);
    args.append(rl);
    args.append(la);
    args.append(wa);
    args.append(lb);
    args.append(wb);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append<uint32_t>(T);
    args.append<uint32_t>(S);
    args.append<uint32_t>(D);
    args.append<float>(max_forget_);
    args.append<float>(eps_);
    args.append<uint32_t>(flags);
    enc.add_kernel_node_raw(fn, dim3(T, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float max_forget_;
  float eps_;
  bool has_u_b_;
};

}  // namespace

void precompile_wide_residual_module(mlx::core::cu::Device& device) {
  (void)wide_residual_kernel(device, "nemochonk_wide_read_norm");
}

mlx_array* wide_read_norm(
    mlx_array* r,
    mlx_array* read_logit,
    mlx_array* norm_w,
    float eps) {
  try {
    if (!cuda_gpu_active() || !r || !read_logit || !norm_w ||
        !std::isfinite(eps) || eps < 0.0f) {
      return nullptr;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& l_a = *reinterpret_cast<array*>(read_logit);
    const auto& w_a = *reinterpret_cast<array*>(norm_w);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(l_a.dtype()) ||
        !is_bf16_or_f32(w_a.dtype()) ||
        l_a.size() != static_cast<size_t>(r_a.shape(1)) ||
        w_a.size() != static_cast<size_t>(r_a.shape(2))) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<WideReadNormCuda>(stream, eps);
    auto res = array::make_arrays(
        {Shape{r_a.shape(0), r_a.shape(2)}},
        {mlx::core::bfloat16},
        prim,
        {r_a, l_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::wide_read_norm: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool wide_dual_read_norm(
    mlx_array* r,
    mlx_array* read_logit_a,
    mlx_array* norm_w_a,
    mlx_array* read_logit_b,
    mlx_array* norm_w_b,
    float eps,
    mlx_array** out_a,
    mlx_array** out_b) {
  if (!out_a || !out_b) return false;
  *out_a = nullptr;
  *out_b = nullptr;
  try {
    if (!cuda_gpu_active() || !r || !read_logit_a || !norm_w_a ||
        !read_logit_b || !norm_w_b || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& la = *reinterpret_cast<array*>(read_logit_a);
    const auto& wa = *reinterpret_cast<array*>(norm_w_a);
    const auto& lb = *reinterpret_cast<array*>(read_logit_b);
    const auto& wb = *reinterpret_cast<array*>(norm_w_b);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(la.dtype()) ||
        !is_bf16_or_f32(wa.dtype()) || !is_bf16_or_f32(lb.dtype()) ||
        !is_bf16_or_f32(wb.dtype()) ||
        la.size() != static_cast<size_t>(r_a.shape(1)) ||
        lb.size() != static_cast<size_t>(r_a.shape(1)) ||
        wa.size() != static_cast<size_t>(r_a.shape(2)) ||
        wb.size() != static_cast<size_t>(r_a.shape(2))) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<WideDualReadNormCuda>(stream, eps);
    Shape out_s{r_a.shape(0), r_a.shape(2)};
    auto res = array::make_arrays(
        {out_s, out_s},
        {mlx::core::bfloat16, mlx::core::bfloat16},
        prim,
        {r_a, la, wa, lb, wb});
    auto oa = std::make_unique<array>(std::move(res[0]));
    auto ob = std::make_unique<array>(std::move(res[1]));
    *out_a = reinterpret_cast<mlx_array*>(oa.release());
    *out_b = reinterpret_cast<mlx_array*>(ob.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::wide_dual_read_norm: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

mlx_array* wide_write(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget) {
  try {
    if (!cuda_gpu_active() || !r || !u_a || !write_logit || !retention_logit ||
        !std::isfinite(max_forget)) {
      return nullptr;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& ua = *reinterpret_cast<array*>(u_a);
    const auto& wl = *reinterpret_cast<array*>(write_logit);
    const auto& rl = *reinterpret_cast<array*>(retention_logit);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(ua.dtype()) ||
        !is_bf16_or_f32(wl.dtype()) || !is_bf16_or_f32(rl.dtype()) ||
        ua.ndim() != 2 || ua.shape(0) != r_a.shape(0) || ua.shape(1) != r_a.shape(2) ||
        wl.size() != static_cast<size_t>(r_a.shape(1)) ||
        rl.size() != static_cast<size_t>(r_a.shape(1))) {
      return nullptr;
    }
    std::vector<array> in{r_a, ua, wl, rl};
    const bool has_u_b = (u_b != nullptr);
    if (has_u_b) {
      const auto& ub = *reinterpret_cast<array*>(u_b);
      if (!is_bf16_or_f32(ub.dtype()) || ub.ndim() != 2 ||
          ub.shape(0) != r_a.shape(0) || ub.shape(1) != r_a.shape(2)) {
        return nullptr;
      }
      in.push_back(ub);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<WideWriteCuda>(stream, max_forget, has_u_b);
    auto res = array::make_arrays({r_a.shape()}, {r_a.dtype()}, prim, std::move(in));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::wide_write: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool wide_write_read_norm(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget,
    mlx_array* next_read_logit,
    mlx_array* next_norm_w,
    float eps,
    mlx_array** out_r,
    mlx_array** out_x) {
  if (!out_r || !out_x) return false;
  *out_r = nullptr;
  *out_x = nullptr;
  try {
    if (!cuda_gpu_active() || !r || !u_a || !write_logit || !retention_logit ||
        !next_read_logit || !next_norm_w || !std::isfinite(max_forget) ||
        !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& ua = *reinterpret_cast<array*>(u_a);
    const auto& wl = *reinterpret_cast<array*>(write_logit);
    const auto& rl = *reinterpret_cast<array*>(retention_logit);
    const auto& nl = *reinterpret_cast<array*>(next_read_logit);
    const auto& nw = *reinterpret_cast<array*>(next_norm_w);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(ua.dtype()) ||
        !is_bf16_or_f32(wl.dtype()) || !is_bf16_or_f32(rl.dtype()) ||
        !is_bf16_or_f32(nl.dtype()) || !is_bf16_or_f32(nw.dtype()) ||
        ua.ndim() != 2 || ua.shape(0) != r_a.shape(0) || ua.shape(1) != r_a.shape(2) ||
        wl.size() != static_cast<size_t>(r_a.shape(1)) ||
        rl.size() != static_cast<size_t>(r_a.shape(1)) ||
        nl.size() != static_cast<size_t>(r_a.shape(1)) ||
        nw.size() != static_cast<size_t>(r_a.shape(2))) {
      return false;
    }
    std::vector<array> in{r_a, ua, wl, rl, nl, nw};
    const bool has_u_b = (u_b != nullptr);
    if (has_u_b) {
      const auto& ub = *reinterpret_cast<array*>(u_b);
      if (!is_bf16_or_f32(ub.dtype()) || ub.ndim() != 2 ||
          ub.shape(0) != r_a.shape(0) || ub.shape(1) != r_a.shape(2)) {
        return false;
      }
      in.push_back(ub);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<WideWriteReadNormCuda>(stream, max_forget, eps, has_u_b);
    auto res = array::make_arrays(
        {r_a.shape(), Shape{r_a.shape(0), r_a.shape(2)}},
        {r_a.dtype(), mlx::core::bfloat16},
        prim, std::move(in));
    auto or_a = std::make_unique<array>(std::move(res[0]));
    auto ox_a = std::make_unique<array>(std::move(res[1]));
    *out_r = reinterpret_cast<mlx_array*>(or_a.release());
    *out_x = reinterpret_cast<mlx_array*>(ox_a.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::wide_write_read_norm: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

bool wide_write_dual_read_norm(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget,
    mlx_array* read_logit_a,
    mlx_array* norm_w_a,
    mlx_array* read_logit_b,
    mlx_array* norm_w_b,
    float eps,
    mlx_array** out_r,
    mlx_array** out_a,
    mlx_array** out_b) {
  if (!out_r || !out_a || !out_b) return false;
  *out_r = nullptr;
  *out_a = nullptr;
  *out_b = nullptr;
  try {
    if (!cuda_gpu_active() || !r || !u_a || !write_logit || !retention_logit ||
        !read_logit_a || !norm_w_a || !read_logit_b || !norm_w_b ||
        !std::isfinite(max_forget) || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& ua = *reinterpret_cast<array*>(u_a);
    const auto& wl = *reinterpret_cast<array*>(write_logit);
    const auto& rl = *reinterpret_cast<array*>(retention_logit);
    const auto& la = *reinterpret_cast<array*>(read_logit_a);
    const auto& wa = *reinterpret_cast<array*>(norm_w_a);
    const auto& lb = *reinterpret_cast<array*>(read_logit_b);
    const auto& wb = *reinterpret_cast<array*>(norm_w_b);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(ua.dtype()) ||
        !is_bf16_or_f32(wl.dtype()) || !is_bf16_or_f32(rl.dtype()) ||
        !is_bf16_or_f32(la.dtype()) || !is_bf16_or_f32(wa.dtype()) ||
        !is_bf16_or_f32(lb.dtype()) || !is_bf16_or_f32(wb.dtype()) ||
        ua.ndim() != 2 || ua.shape(0) != r_a.shape(0) || ua.shape(1) != r_a.shape(2) ||
        wl.size() != static_cast<size_t>(r_a.shape(1)) ||
        rl.size() != static_cast<size_t>(r_a.shape(1)) ||
        la.size() != static_cast<size_t>(r_a.shape(1)) ||
        lb.size() != static_cast<size_t>(r_a.shape(1)) ||
        wa.size() != static_cast<size_t>(r_a.shape(2)) ||
        wb.size() != static_cast<size_t>(r_a.shape(2))) {
      return false;
    }
    std::vector<array> in{r_a, ua, wl, rl, la, wa, lb, wb};
    const bool has_u_b = (u_b != nullptr);
    if (has_u_b) {
      const auto& ub = *reinterpret_cast<array*>(u_b);
      if (!is_bf16_or_f32(ub.dtype()) || ub.ndim() != 2 ||
          ub.shape(0) != r_a.shape(0) || ub.shape(1) != r_a.shape(2)) {
        return false;
      }
      in.push_back(ub);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<WideWriteDualReadNormCuda>(stream, max_forget, eps, has_u_b);
    Shape x_s{r_a.shape(0), r_a.shape(2)};
    auto res = array::make_arrays(
        {r_a.shape(), x_s, x_s},
        {r_a.dtype(), mlx::core::bfloat16, mlx::core::bfloat16},
        prim, std::move(in));
    auto or_a = std::make_unique<array>(std::move(res[0]));
    auto oa = std::make_unique<array>(std::move(res[1]));
    auto ob = std::make_unique<array>(std::move(res[2]));
    *out_r = reinterpret_cast<mlx_array*>(or_a.release());
    *out_a = reinterpret_cast<mlx_array*>(oa.release());
    *out_b = reinterpret_cast<mlx_array*>(ob.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::wide_write_dual_read_norm: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace mlx_node::nemochonk_cuda

#endif  // MLX_NODE_CUDA_ENABLED
