#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

static const char kv_window_tail_source[] =
#include "cuda/kv_window_tail.cu.inc"
    ;

static constexpr const char* kKvWindowTailEntries[] = {
    "mlx_kv_window_tail_cuda_kernel",
    "mlx_kv_window_tail_batched_cuda_kernel",
};

CUfunction kv_window_tail_kernel(cu::Device& device, std::string_view entry) {
  return cu::jit_bundled_kernel(
      device,
      "mlx_node_kv_window_tail",
      std::string_view(kv_window_tail_source, sizeof(kv_window_tail_source) - 1),
      kKvWindowTailEntries,
      entry);
}

struct KvTailCopyParams {
  int64_t src_strides[4];
  int64_t dst_strides[4];
  int32_t elems;
};

class KvStoreWindowTailCuda : public Primitive {
public:
  explicit KvStoreWindowTailCuda(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KV window tail CUDA requires a GPU");
  }

  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    for (int i = 0; i < 2; ++i) {
      const auto& full = in[i];
      const auto& view = in[2 + i];
      const auto& block = in[4 + i];
      if (full.ndim() != 4 || view.ndim() != 4 || block.ndim() != 4) {
        throw std::invalid_argument("KV window tail: replay rank changed");
      }
      const auto row_bytes = size_t(full.shape(3)) * full.itemsize();
      if (full.dtype() != bfloat16 || view.dtype() != bfloat16 ||
          block.dtype() != bfloat16 || full.shape(0) != 1 ||
          !full.flags().row_contiguous || full.shape(0) != view.shape(0) ||
          full.shape(1) != view.shape(1) || full.shape(3) != view.shape(3) ||
          full.shape(0) != block.shape(0) || full.shape(1) != block.shape(1) ||
          full.shape(3) != block.shape(3) || block.shape(2) < 1 ||
          block.shape(2) > view.shape(2) ||
          full.buffer().ptr() != view.buffer().ptr() ||
          view.strides() != full.strides() || view.offset() < full.offset() ||
          row_bytes == 0 || (view.offset() - full.offset()) % row_bytes != 0 ||
          (view.offset() - full.offset()) / row_bytes + view.shape(2) >
              size_t(full.shape(2)) ||
          full.buffer().ptr() == block.buffer().ptr()) {
        throw std::invalid_argument("KV window tail: invalid window alias or block");
      }
    }
    if (in[0].buffer().ptr() == in[1].buffer().ptr() ||
        in[0].buffer().ptr() == in[5].buffer().ptr() ||
        in[1].buffer().ptr() == in[4].buffer().ptr() ||
        in[2].shape() != in[3].shape() || in[4].shape() != in[5].shape()) {
      throw std::invalid_argument("KV window tail: K/V geometry or ownership differs");
    }

    for (int i = 0; i < 4; ++i) {
      out[i].copy_shared_buffer(in[i]);
    }

    auto& encoder = cu::get_command_encoder(stream());
    // Only bind the new K/V blocks (`in[4..5]`) as inputs; `out[0..3]` alias
    // `in[0..3]` via copy_shared_buffer and set_output_array already tracks them
    // without inflating CUDA Graph bytes_in_graph_ by the full ring buffers.
    encoder.set_input_array(in[4]);
    encoder.set_input_array(in[5]);
    for (const auto& output : out) {
      encoder.set_output_array(output);
    }

    KvTailCopyParams params[2]{};
    int max_elems = 0;
    for (int i = 0; i < 2; ++i) {
      const auto& block = in[4 + i];
      const auto& view = in[2 + i];
      params[i].elems = static_cast<int32_t>(block.size());
      max_elems = std::max(max_elems, params[i].elems);
      for (int axis = 0; axis < 4; ++axis) {
        params[i].src_strides[axis] = block.strides(axis);
        params[i].dst_strides[axis] = view.strides(axis);
      }
    }
    const int rows = in[4].shape(2);
    const int offset = in[2].shape(2) - rows;
    const int dims = in[4].shape(3);

    cu::KernelArgs args;
    args.append(in[4]);
    args.append(in[5]);
    args.append(out[2]);
    args.append(out[3]);
    args.append_ptr(&params[0]);
    args.append_ptr(&params[1]);
    args.append<int32_t>(rows);
    args.append<int32_t>(offset);
    args.append<int32_t>(dims);
    auto kernel = kv_window_tail_kernel(
        encoder.device(), "mlx_kv_window_tail_cuda_kernel");
    encoder.add_kernel_node_raw(
        kernel, dim3((max_elems + 255) / 256, 2), dim3(256), {}, 0,
        args.args());
  }

  DEFINE_NAME(KvStoreWindowTailCuda)
  bool is_equivalent(const Primitive&) const override {
    return true;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    return {in[0].shape(), in[1].shape(), in[2].shape(), in[3].shape()};
  }
};

struct KvTailBatchedParams {
  CUdeviceptr dst_k[8];
  CUdeviceptr dst_v[8];
  int64_t dst_k_s1[8];
  int64_t dst_k_s2[8];
  int64_t dst_k_s3[8];
  int64_t dst_v_s1[8];
  int64_t dst_v_s2[8];
  int64_t dst_v_s3[8];
  int64_t src_k_strides[4];
  int64_t src_v_strides[4];
  int32_t offset[8];
  int32_t elems_per_lane;
  int32_t rows;
  int32_t dims;
  int32_t _pad;
};
static_assert(
    sizeof(KvTailBatchedParams) == 624 && alignof(KvTailBatchedParams) == 8);

class KvStoreWindowTailBatchedCuda : public Primitive {
public:
  KvStoreWindowTailBatchedCuda(Stream stream, int num_lanes)
      : Primitive(stream), num_lanes_(num_lanes) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KV window tail batched CUDA requires a GPU");
  }

  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    const int n = num_lanes_;
    if (n < 1 || n > 8 || in.size() != static_cast<size_t>(4 * n + 2) ||
        out.size() != static_cast<size_t>(4 * n)) {
      throw std::invalid_argument("KV window tail batched: arity mismatch");
    }
    const auto& block_k = in[4 * n];
    const auto& block_v = in[4 * n + 1];
    if (block_k.ndim() != 4 || block_v.ndim() != 4 ||
        block_k.dtype() != bfloat16 || block_v.dtype() != bfloat16 ||
        block_k.shape(0) != n || block_k.shape() != block_v.shape() ||
        block_k.shape(1) < 1 || block_k.shape(2) < 1 || block_k.shape(3) < 1) {
      throw std::invalid_argument("KV window tail batched: invalid block shape");
    }
    const int rows = block_k.shape(2);
    const int dims = block_k.shape(3);
    const void* bk_ptr = block_k.buffer().ptr();
    const void* bv_ptr = block_v.buffer().ptr();
    const void* seen_ptrs[16]{};
    int seen_count = 0;

    for (int l = 0; l < n; ++l) {
      const int base = 4 * l;
      for (int kv = 0; kv < 2; ++kv) {
        const auto& full = in[base + kv];
        const auto& view = in[base + 2 + kv];
        if (full.ndim() != 4 || view.ndim() != 4 ||
            full.dtype() != bfloat16 || view.dtype() != bfloat16 ||
            full.shape(0) != 1 || !full.flags().row_contiguous ||
            view.shape(0) != 1 || full.shape(1) != view.shape(1) ||
            full.shape(3) != view.shape(3) ||
            full.shape(1) != block_k.shape(1) || full.shape(3) != dims ||
            rows > view.shape(2) ||
            full.buffer().ptr() != view.buffer().ptr() ||
            view.strides() != full.strides() || view.offset() < full.offset()) {
          throw std::invalid_argument(
              "KV window tail batched: invalid window alias or shape");
        }
        const auto row_bytes = size_t(dims) * full.itemsize();
        if (row_bytes == 0 || (view.offset() - full.offset()) % row_bytes != 0 ||
            (view.offset() - full.offset()) / row_bytes + view.shape(2) >
                size_t(full.shape(2))) {
          throw std::invalid_argument(
              "KV window tail batched: view out of full buffer bounds");
        }
        const void* fp = full.buffer().ptr();
        if (fp == bk_ptr || fp == bv_ptr) {
          throw std::invalid_argument(
              "KV window tail batched: window aliases source block");
        }
        for (int j = 0; j < seen_count; ++j) {
          if (seen_ptrs[j] == fp) {
            throw std::invalid_argument(
                "KV window tail batched: duplicate window buffer across lanes");
          }
        }
        seen_ptrs[seen_count++] = fp;
      }
      if (in[base + 2].shape() != in[base + 3].shape()) {
        throw std::invalid_argument(
            "KV window tail batched: mismatched K/V view shapes");
      }
    }

    for (int j = 0; j < 4 * n; ++j) {
      out[j].copy_shared_buffer(in[j]);
    }

    auto& encoder = cu::get_command_encoder(stream());
    encoder.set_input_array(block_k);
    encoder.set_input_array(block_v);
    for (const auto& output : out) {
      encoder.set_output_array(output);
    }

    KvTailBatchedParams params{};
    for (int axis = 0; axis < 4; ++axis) {
      params.src_k_strides[axis] = block_k.strides(axis);
      params.src_v_strides[axis] = block_v.strides(axis);
    }
    params.elems_per_lane = static_cast<int32_t>(block_k.size() / static_cast<size_t>(n));
    params.rows = rows;
    params.dims = dims;
    for (int l = 0; l < n; ++l) {
      const auto& vk = out[4 * l + 2];
      const auto& vv = out[4 * l + 3];
      params.dst_k[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(vk));
      params.dst_v[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(vv));
      params.dst_k_s1[l] = vk.strides(1);
      params.dst_k_s2[l] = vk.strides(2);
      params.dst_k_s3[l] = vk.strides(3);
      params.dst_v_s1[l] = vv.strides(1);
      params.dst_v_s2[l] = vv.strides(2);
      params.dst_v_s3[l] = vv.strides(3);
      params.offset[l] = vk.shape(2) - rows;
    }

    cu::KernelArgs args;
    args.append(block_k);
    args.append(block_v);
    args.append_ptr(&params);
    auto kernel = kv_window_tail_kernel(
        encoder.device(), "mlx_kv_window_tail_batched_cuda_kernel");
    encoder.add_kernel_node_raw(
        kernel,
        dim3((params.elems_per_lane + 255) / 256, 2, static_cast<uint32_t>(n)),
        dim3(256), {}, 0, args.args());
  }

  DEFINE_NAME(KvStoreWindowTailBatchedCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KvStoreWindowTailBatchedCuda*>(&other);
    return rhs && rhs->num_lanes_ == num_lanes_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    std::vector<Shape> shapes;
    shapes.reserve(static_cast<size_t>(4 * num_lanes_));
    for (int j = 0; j < 4 * num_lanes_; ++j) {
      shapes.push_back(in[j].shape());
    }
    return shapes;
  }

private:
  int num_lanes_;
};

} // namespace
} // namespace mlx::core
#endif

extern "C" bool mlx_kv_store_window_tail_cuda(mlx_array* const* args, mlx_array** out) {
  for (int i = 0; out && i < 4; ++i) {
    out[i] = nullptr;
  }
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!args || !out || default_device() != Device::gpu) {
      return false;
    }
    std::vector<array> inputs;
    for (int i = 0; i < 6; ++i) {
      if (!args[i]) {
        return false;
      }
      const auto& a = *reinterpret_cast<array*>(args[i]);
      if (a.ndim() != 4 || a.dtype() != bfloat16 || a.shape(0) != 1) {
        return false;
      }
      inputs.push_back(a);
    }
    std::vector<Shape> shapes;
    for (int i = 0; i < 4; ++i) {
      shapes.push_back(inputs[i].shape());
    }
    auto outputs = array::make_arrays(
        std::move(shapes), std::vector<Dtype>(4, bfloat16),
        std::make_shared<KvStoreWindowTailCuda>(default_stream(Device::gpu)),
        std::move(inputs));
    for (int i = 0; i < 4; ++i) {
      out[i] = reinterpret_cast<mlx_array*>(new array(std::move(outputs[i])));
    }
    return true;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlx_kv_store_window_tail_cuda: %s\n", error.what());
    return false;
  }
#else
  (void)args;
  return false;
#endif
}

extern "C" bool mlx_kv_store_window_tail_batched_cuda(
    mlx_array* const* windows,
    mlx_array* block_keys,
    mlx_array* block_values,
    int32_t num_lanes,
    mlx_array** out) {
  if (out && num_lanes > 0) {
    for (int i = 0; i < 4 * num_lanes; ++i) {
      out[i] = nullptr;
    }
  }
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!windows || !block_keys || !block_values || !out ||
        num_lanes < 1 || num_lanes > 8 || default_device() != Device::gpu) {
      return false;
    }
    const auto& bk = *reinterpret_cast<array*>(block_keys);
    const auto& bv = *reinterpret_cast<array*>(block_values);
    if (bk.ndim() != 4 || bv.ndim() != 4 || bk.dtype() != bfloat16 ||
        bv.dtype() != bfloat16 || bk.shape(0) != num_lanes ||
        bk.shape() != bv.shape() || bk.shape(1) < 1 || bk.shape(2) < 1 ||
        bk.shape(3) < 1) {
      return false;
    }
    const int n_win = 4 * num_lanes;
    std::vector<array> inputs;
    inputs.reserve(static_cast<size_t>(n_win + 2));
    std::vector<Shape> shapes;
    shapes.reserve(static_cast<size_t>(n_win));
    auto safe_buf_ptr = [](const array& arr) -> const void* {
      return arr.data_shared_ptr() ? arr.buffer().ptr() : nullptr;
    };
    const void* bk_ptr = safe_buf_ptr(bk);
    const void* bv_ptr = safe_buf_ptr(bv);
    const void* seen_ptrs[16]{};
    int seen_count = 0;
    for (int l = 0; l < num_lanes; ++l) {
      for (int j = 0; j < 4; ++j) {
        mlx_array* h = windows[4 * l + j];
        if (!h) return false;
        const auto& a = *reinterpret_cast<array*>(h);
        if (a.ndim() != 4 || a.dtype() != bfloat16 || a.shape(0) != 1 ||
            a.shape(1) != bk.shape(1) || a.shape(3) != bk.shape(3)) {
          return false;
        }
        if (j >= 2 && a.shape(2) < bk.shape(2)) {
          return false;
        }
        if (j < 2) {
          const void* fp = safe_buf_ptr(a);
          if (fp != nullptr) {
            if (fp == bk_ptr || fp == bv_ptr) {
              return false;
            }
            for (int k = 0; k < seen_count; ++k) {
              if (seen_ptrs[k] == fp) return false;
            }
            seen_ptrs[seen_count++] = fp;
          }
        }
        inputs.push_back(a);
        shapes.push_back(a.shape());
      }
      if (inputs[4 * l + 2].shape() != inputs[4 * l + 3].shape()) {
        return false;
      }
    }
    inputs.push_back(bk);
    inputs.push_back(bv);
    auto outputs = array::make_arrays(
        std::move(shapes), std::vector<Dtype>(static_cast<size_t>(n_win), bfloat16),
        std::make_shared<KvStoreWindowTailBatchedCuda>(
            default_stream(Device::gpu), num_lanes),
        std::move(inputs));
    for (int i = 0; i < n_win; ++i) {
      out[i] = reinterpret_cast<mlx_array*>(new array(std::move(outputs[i])));
    }
    return true;
  } catch (const std::exception& error) {
    std::fprintf(
        stderr, "mlx_kv_store_window_tail_batched_cuda: %s\n", error.what());
    return false;
  }
#else
  (void)windows;
  (void)block_keys;
  (void)block_values;
  (void)num_lanes;
  (void)out;
  return false;
#endif
}
