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

#include <climits>
#include <cstdlib>
#include <deque>
#include <string>
#include <string_view>

namespace mlx::core::mxfp8_dense_cuda {
mlx_array* mxfp8_few_with_clamp(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    float clamp_relu2_scale);
mlx_array* mxfp8_prefill_with_clamp(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    int32_t mode,
    float clamp_relu2_scale);
}  // namespace mlx::core::mxfp8_dense_cuda

namespace mlx_node::nemochonk_cuda {
namespace {

using namespace mlx::core;

static const char kLmHeadSource[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/nemochonk/lm_head.cu.inc"
    ;

bool lm_head_disk_cache_enabled() {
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

CUfunction lm_head_kernel(cu::Device& device, std::string_view entry) {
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
          // Quantizers
          "nc_mxfp8_pack_with_scale",
          "nc_mxfp8_quantize",
          "nc_mxfp4_quantize",
          // BF16 streaming uint4 (bf16_linear, bf16_linear_split2, lm_head_f32)
          "nc_bf16_u4<1, 4, 0, false>",
          "nc_bf16_u4<2, 4, 0, false>",
          "nc_bf16_u4<4, 8, 0, false>",
          "nc_bf16_u4<8, 4, 0, false>",
          "nc_bf16_u4<1, 4, 0, true>",
          "nc_bf16_u4<2, 4, 0, true>",
          "nc_bf16_u4<4, 8, 0, true>",
          "nc_bf16_u4<8, 4, 0, true>",
          "nc_bf16_u4<1, 4, 1, false>",
          "nc_bf16_u4<2, 4, 1, false>",
          "nc_bf16_u4<4, 8, 1, false>",
          "nc_bf16_u4<8, 4, 1, false>",
          "nc_bf16_u4<1, 4, 2, false>",
          "nc_bf16_u4<2, 4, 2, false>",
          "nc_bf16_u4<4, 8, 2, false>",
          "nc_bf16_u4<8, 4, 2, false>",
          // BF16 single-pass few-row Tensor Core MMA (M = 5..24, 1x weight read)
          "nc_bf16_few_mma<1, 0, false>",
          "nc_bf16_few_mma<1, 0, true>",
          "nc_bf16_few_mma<2, 0, false>",
          "nc_bf16_few_mma<2, 0, true>",
          "nc_bf16_few_mma<3, 0, false>",
          "nc_bf16_few_mma<3, 0, true>",
          "nc_bf16_few_mma<1, 1, false>",
          "nc_bf16_few_mma<2, 1, false>",
          "nc_bf16_few_mma<3, 1, false>",
          "nc_bf16_few_mma<1, 2, false>",
          "nc_bf16_few_mma<2, 2, false>",
          "nc_bf16_few_mma<3, 2, false>",
          // BF16 Tensor Core MMA prefill
          "nc_bf16_gemm_mma<32, 64, 0, false>",
          "nc_bf16_gemm_mma<32, 64, 0, true>",
          "nc_bf16_gemm_mma<64, 128, 0, false>",
          "nc_bf16_gemm_mma<64, 128, 0, true>",
          "nc_bf16_gemm_mma<32, 64, 1, false>",
          "nc_bf16_gemm_mma<64, 128, 1, false>",
          "nc_bf16_gemm_mma<32, 64, 2, false>",
          "nc_bf16_gemm_mma<64, 128, 2, false>",
          // MXFP8 Linear (streaming uint4 + Tensor Core MMA)
          "nc_mxfp8_linear_u4<1, 4, false>",
          "nc_mxfp8_linear_u4<2, 4, false>",
          "nc_mxfp8_linear_u4<4, 8, false>",
          "nc_mxfp8_linear_u4<8, 4, false>",
          "nc_mxfp8_linear_u4<1, 4, true>",
          "nc_mxfp8_linear_u4<2, 4, true>",
          "nc_mxfp8_linear_u4<4, 8, true>",
          "nc_mxfp8_linear_u4<8, 4, true>",
          "nc_mxfp8_gemm_mma<32, 64, false>",
          "nc_mxfp8_gemm_mma<32, 64, true>",
          "nc_mxfp8_gemm_mma<64, 128, false>",
          "nc_mxfp8_gemm_mma<64, 128, true>",
          // LM Head Argmax S1 + shared S2
          "nc_lm_head_argmax_s1_u4<1>",
          "nc_lm_head_argmax_s1_u4<2>",
          "nc_lm_head_argmax_s1_u4<4>",
          "nc_lm_head_argmax_s1_mma",
          "nc_mxfp8_lm_head_argmax_s1_u4<1>",
          "nc_mxfp8_lm_head_argmax_s1_u4<2>",
          "nc_mxfp8_lm_head_argmax_s1_u4<4>",
          "nc_mxfp8_lm_head_argmax_s1_mma",
          "nc_mxfp4_lm_head_argmax_s1_u4<1>",
          "nc_mxfp4_lm_head_argmax_s1_u4<2>",
          "nc_mxfp4_lm_head_argmax_s1_u4<4>",
          "nc_mxfp4_lm_head_argmax_s1_mma",
          "nc_lm_head_argmax_s2",
          // MXFP4 TopK16 S1 + S2 + Sparse Sampler
          "nc_mxfp4_lm_head_topk16_s1_u4<1>",
          "nc_mxfp4_lm_head_topk16_s1_u4<2>",
          "nc_mxfp4_lm_head_topk16_s1_u4<4>",
          "nc_mxfp4_lm_head_topk16_s1_mma",
          "nc_mxfp4_lm_head_topk16_s2",
          "nc_sparse_topk16_sample",
      };

      const std::string_view src(kLmHeadSource, sizeof(kLmHeadSource) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = lm_head_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_nemochonk_lm_head_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_nemochonk_lm_head_" + std::to_string(module_hash) + "_" +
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
      "nemochonk_cuda lm_head_kernel: unknown entry '" + std::string(entry) + "'");
}

// ============================================================================
// Persistent Scratch Arena for 2-Stage Argmax / TopK16 (CUDA Graph Safe)
// ============================================================================
struct LmHeadScratchWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_vals = 0;  // float32 elements
  size_t cap_ids = 0;   // int32 elements
  size_t cap_nan = 0;   // uint32 elements
  std::optional<array> partial_vals;
  std::optional<array> partial_ids;
  std::optional<array> partial_nan;

  static size_t grow_cap(size_t need, size_t cur) {
    constexpr size_t kMinElems = 4096;
    size_t target = std::max(need, std::max(kMinElems, cur * 2));
    target = ((target + 4095) / 4096) * 4096;
    return target;
  }

  size_t allocated_bytes_locked() const noexcept {
    size_t total = 0;
    if (partial_vals) total += partial_vals->nbytes();
    if (partial_ids) total += partial_ids->nbytes();
    if (partial_nan) total += partial_nan->nbytes();
    return total;
  }

  void reset_locked() {
    partial_vals.reset();
    partial_ids.reset();
    partial_nan.reset();
    cap_vals = 0;
    cap_ids = 0;
    cap_nan = 0;
  }

  void ensure_locked(
      size_t need_vals,
      size_t need_ids,
      size_t need_nan,
      cu::CommandEncoder& encoder) {
    const bool alloc_v = (need_vals > 0 && (need_vals > cap_vals || !partial_vals));
    const bool alloc_i = (need_ids > 0 && (need_ids > cap_ids || !partial_ids));
    const bool alloc_n = (need_nan > 0 && (need_nan > cap_nan || !partial_nan));
    if (!alloc_v && !alloc_i && !alloc_n) {
      return;
    }

    size_t new_cap_v = cap_vals;
    size_t new_cap_i = cap_ids;
    size_t new_cap_n = cap_nan;
    std::optional<array> new_v;
    std::optional<array> new_i;
    std::optional<array> new_n;

    if (alloc_v) {
      new_cap_v = grow_cap(need_vals, cap_vals);
      if (new_cap_v > static_cast<size_t>(INT32_MAX)) {
        throw std::overflow_error("LmHeadScratchWorkspace: partial_vals overflow");
      }
      new_v.emplace(
          alloc_persistent({static_cast<int>(new_cap_v)}, float32, encoder));
    }
    if (alloc_i) {
      new_cap_i = grow_cap(need_ids, cap_ids);
      if (new_cap_i > static_cast<size_t>(INT32_MAX)) {
        throw std::overflow_error("LmHeadScratchWorkspace: partial_ids overflow");
      }
      new_i.emplace(
          alloc_persistent({static_cast<int>(new_cap_i)}, int32, encoder));
    }
    if (alloc_n) {
      new_cap_n = grow_cap(need_nan, cap_nan);
      if (new_cap_n > static_cast<size_t>(INT32_MAX)) {
        throw std::overflow_error("LmHeadScratchWorkspace: partial_nan overflow");
      }
      new_n.emplace(
          alloc_persistent({static_cast<int>(new_cap_n)}, uint32, encoder));
    }

    auto retire = [&](std::optional<array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (alloc_v) {
      retire(partial_vals);
      partial_vals = std::move(new_v);
      cap_vals = new_cap_v;
    }
    if (alloc_i) {
      retire(partial_ids);
      partial_ids = std::move(new_i);
      cap_ids = new_cap_i;
    }
    if (alloc_n) {
      retire(partial_nan);
      partial_nan = std::move(new_n);
      cap_nan = new_cap_n;
    }
  }
};

LmHeadScratchWorkspace& get_lm_head_scratch(int dev, int stream_idx) {
  static auto* mu = new std::mutex();
  static auto* map = new std::unordered_map<uint64_t, LmHeadScratchWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<LmHeadScratchWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(*mu);
        entries.reserve(map->size());
        for (auto& kv : *map) {
          entries.push_back(&kv.second);
        }
      }
      for (auto* ws : entries) {
        std::lock_guard<std::mutex> lk(ws->mu);
        ++ws->use_gen;
        ws->reset_locked();
      }
    });
    return true;
  }();
  (void)registered;
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(*mu);
  return map->try_emplace(key).first->second;
}

struct ScratchReservation {
  array partial_vals;
  array partial_ids;
  std::optional<array> partial_nan;
};

ScratchReservation reserve_lm_head_scratch(
    cu::CommandEncoder& encoder,
    const Stream& stream,
    size_t need_vals,
    size_t need_ids,
    size_t need_nan) {
  auto& ws = get_lm_head_scratch(encoder.device().cuda_device(), stream.index);
  uint64_t my_gen = 0;
  size_t total_bytes = 0;
  std::optional<array> v_ref;
  std::optional<array> i_ref;
  std::optional<array> n_ref;
  {
    std::lock_guard<std::mutex> lk(ws.mu);
    ws.ensure_locked(need_vals, need_ids, need_nan, encoder);
    my_gen = ++ws.use_gen;
    total_bytes = ws.allocated_bytes_locked();
    v_ref = ws.partial_vals;
    i_ref = ws.partial_ids;
    if (need_nan > 0) {
      n_ref = ws.partial_nan;
    }
  }
  schedule_idle_release(ws, my_gen, total_bytes, encoder);
  encoder.add_temporary(*v_ref);
  encoder.add_temporary(*i_ref);
  if (n_ref) {
    encoder.add_temporary(*n_ref);
  }
  return ScratchReservation{std::move(*v_ref), std::move(*i_ref), std::move(n_ref)};
}

// ============================================================================
// 1. NemochonkMxfp8PackWithScaleCuda
// ============================================================================
class NemochonkMxfp8PackWithScaleCuda final : public Primitive {
 public:
  explicit NemochonkMxfp8PackWithScaleCuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(NemochonkMxfp8PackWithScaleCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkMxfp8PackWithScaleCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape wp = inputs[0].shape();
    wp.back() /= 4;
    Shape sc = inputs[0].shape();
    sc.back() /= 32;
    return {std::move(wp), std::move(sc)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8PackWithScaleCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array qs = cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const uint32_t K = static_cast<uint32_t>(w.shape(-1));
    const uint64_t n_rows = static_cast<uint64_t>(w.size()) / K;
    const uint32_t flags = (w.dtype() == float32) ? 1u : 0u;
    const uint64_t total_words = n_rows * static_cast<uint64_t>(K >> 2u);
    const uint64_t blocks = (total_words + 255ull) / 256ull;

    auto fn = lm_head_kernel(encoder.device(), "nc_mxfp8_pack_with_scale");
    encoder.set_input_array(w);
    encoder.set_input_array(qs);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    cu::KernelArgs args;
    args.append(w);
    args.append(qs);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint64_t>(n_rows);
    args.append<uint32_t>(K);
    args.append<uint32_t>(flags);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(blocks), 1, 1),
        dim3(256, 1, 1),
        {},
        0,
        args.args());
  }
};

// ============================================================================
// 2. NemochonkMxfp8QuantizeCuda
// ============================================================================
class NemochonkMxfp8QuantizeCuda final : public Primitive {
 public:
  explicit NemochonkMxfp8QuantizeCuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(NemochonkMxfp8QuantizeCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkMxfp8QuantizeCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape wp = inputs[0].shape();
    wp.back() /= 4;
    Shape sc = inputs[0].shape();
    sc.back() /= 32;
    return {std::move(wp), std::move(sc)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8QuantizeCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const uint32_t K = static_cast<uint32_t>(w.shape(-1));
    const uint64_t n_rows = static_cast<uint64_t>(w.size()) / K;
    const uint32_t flags = (w.dtype() == float32) ? 1u : 0u;
    const uint64_t total_groups = n_rows * static_cast<uint64_t>(K >> 5u);
    const uint64_t blocks = (total_groups + 31ull) / 32ull;

    auto fn = lm_head_kernel(encoder.device(), "nc_mxfp8_quantize");
    encoder.set_input_array(w);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    cu::KernelArgs args;
    args.append(w);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint64_t>(n_rows);
    args.append<uint32_t>(K);
    args.append<uint32_t>(flags);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(blocks), 1, 1),
        dim3(256, 1, 1),
        {},
        0,
        args.args());
  }
};

// ============================================================================
// 3. NemochonkMxfp4QuantizeCuda
// ============================================================================
class NemochonkMxfp4QuantizeCuda final : public Primitive {
 public:
  explicit NemochonkMxfp4QuantizeCuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(NemochonkMxfp4QuantizeCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkMxfp4QuantizeCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape wp = inputs[0].shape();
    wp.back() = inputs[0].shape(-1) / 2;
    Shape sc = inputs[0].shape();
    sc.back() = inputs[0].shape(-1) / 32;
    return {std::move(wp), std::move(sc)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4QuantizeCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const uint32_t K = static_cast<uint32_t>(w.shape(-1));
    const uint64_t n_rows = static_cast<uint64_t>(w.size()) / K;
    const uint32_t flags = (w.dtype() == float32) ? 1u : 0u;
    const uint64_t total_groups = n_rows * static_cast<uint64_t>(K >> 5u);
    const uint64_t blocks = (total_groups + 63ull) / 64ull;

    auto fn = lm_head_kernel(encoder.device(), "nc_mxfp4_quantize");
    encoder.set_input_array(w);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    cu::KernelArgs args;
    args.append(w);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint64_t>(n_rows);
    args.append<uint32_t>(K);
    args.append<uint32_t>(flags);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(blocks), 1, 1),
        dim3(256, 1, 1),
        {},
        0,
        args.args());
  }
};

// ============================================================================
// 4. NemochonkBf16LinearCuda
// ============================================================================
class NemochonkBf16LinearCuda final : public UnaryPrimitive {
 public:
  NemochonkBf16LinearCuda(Stream stream, float clamp_relu2_scale)
      : UnaryPrimitive(stream), clamp_relu2_scale_(clamp_relu2_scale) {}

  DEFINE_NAME(NemochonkBf16LinearCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkBf16LinearCuda*>(&other);
    return rhs && rhs->clamp_relu2_scale_ == clamp_relu2_scale_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.back() = inputs[1].shape(0);
    return {std::move(out_s)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkBf16LinearCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int N = w.shape(0);
    const bool has_clamp = (clamp_relu2_scale_ > 0.0f);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(out);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<int32_t>(0);
    args.append<float>(clamp_relu2_scale_);

    if (M <= 4) {
      static constexpr const char* kEntries[3][2] = {
          {"nc_bf16_u4<1, 4, 0, false>", "nc_bf16_u4<1, 4, 0, true>"},
          {"nc_bf16_u4<2, 4, 0, false>", "nc_bf16_u4<2, 4, 0, true>"},
          {"nc_bf16_u4<4, 8, 0, false>", "nc_bf16_u4<4, 8, 0, true>"},
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      const int num_warps = (bucket == 2) ? 8 : 4;
      auto fn = lm_head_kernel(
          encoder.device(), kEntries[bucket][has_clamp ? 1 : 0]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>((N + num_warps - 1) / num_warps), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    if (M <= 24) {
      static constexpr const char* kFewMmaEntries[3][2] = {
          {"nc_bf16_few_mma<1, 0, false>", "nc_bf16_few_mma<1, 0, true>"},
          {"nc_bf16_few_mma<2, 0, false>", "nc_bf16_few_mma<2, 0, true>"},
          {"nc_bf16_few_mma<3, 0, false>", "nc_bf16_few_mma<3, 0, true>"},
      };
      const int m_bucket = (M - 1) >> 3;
      auto fn = lm_head_kernel(
          encoder.device(), kFewMmaEntries[m_bucket][has_clamp ? 1 : 0]);
      ensure_smem_carveout(fn, 50);
      const int row_blocks = (N + 15) / 16;
      const uint32_t gx = persistent_grid(
          fn, encoder.device().cuda_device(), row_blocks, 256);
      encoder.add_kernel_node_raw(
          fn,
          dim3(gx, 1, 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());
      return;
    }

    const int sm_count = device_sm_count(encoder.device().cuda_device());
    const uint32_t m64 = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t n128 = static_cast<uint32_t>((N + 127) / 128);
    const bool use_bm32 =
        (M <= 128 || static_cast<int64_t>(m64) * n128 < sm_count);
    const char* entry = use_bm32
        ? (has_clamp ? "nc_bf16_gemm_mma<32, 64, 0, true>"
                     : "nc_bf16_gemm_mma<32, 64, 0, false>")
        : (has_clamp ? "nc_bf16_gemm_mma<64, 128, 0, true>"
                     : "nc_bf16_gemm_mma<64, 128, 0, false>");
    auto fn = lm_head_kernel(encoder.device(), entry);
    ensure_smem_carveout(fn, 100);
    const uint32_t grid_x = use_bm32
        ? (static_cast<uint32_t>((M + 31) / 32) * static_cast<uint32_t>((N + 63) / 64))
        : (m64 * n128);
    encoder.add_kernel_node_raw(
        fn,
        dim3(grid_x, 1, 1),
        dim3(32, use_bm32 ? 4u : 8u, 1),
        {},
        0,
        args.args());
  }

 private:
  float clamp_relu2_scale_;
};

// ============================================================================
// 5. NemochonkBf16LinearSplit2Cuda
// ============================================================================
class NemochonkBf16LinearSplit2Cuda final : public Primitive {
 public:
  NemochonkBf16LinearSplit2Cuda(Stream stream, uint32_t split_n)
      : Primitive(stream), split_n_(split_n) {}

  DEFINE_NAME(NemochonkBf16LinearSplit2Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkBf16LinearSplit2Cuda*>(&other);
    return rhs && rhs->split_n_ == split_n_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int N = inputs[1].shape(0);
    Shape out0 = inputs[0].shape();
    out0.back() = static_cast<int>(split_n_);
    Shape out1 = inputs[0].shape();
    out1.back() = N - static_cast<int>(split_n_);
    return {std::move(out0), std::move(out1)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkBf16LinearSplit2Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int N = w.shape(0);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<int32_t>(static_cast<int32_t>(split_n_));
    args.append<float>(0.0f);

    if (M <= 4) {
      static constexpr const char* kEntries[3] = {
          "nc_bf16_u4<1, 4, 1, false>",
          "nc_bf16_u4<2, 4, 1, false>",
          "nc_bf16_u4<4, 8, 1, false>",
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      const int num_warps = (bucket == 2) ? 8 : 4;
      auto fn = lm_head_kernel(encoder.device(), kEntries[bucket]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>((N + num_warps - 1) / num_warps), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    if (M <= 24) {
      static constexpr const char* kFewMmaEntries[3] = {
          "nc_bf16_few_mma<1, 1, false>",
          "nc_bf16_few_mma<2, 1, false>",
          "nc_bf16_few_mma<3, 1, false>",
      };
      const int m_bucket = (M - 1) >> 3;
      auto fn = lm_head_kernel(encoder.device(), kFewMmaEntries[m_bucket]);
      ensure_smem_carveout(fn, 50);
      const int row_blocks = (N + 15) / 16;
      const uint32_t gx = persistent_grid(
          fn, encoder.device().cuda_device(), row_blocks, 256);
      encoder.add_kernel_node_raw(
          fn,
          dim3(gx, 1, 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());
      return;
    }

    const int sm_count = device_sm_count(encoder.device().cuda_device());
    const uint32_t m64 = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t n128 = static_cast<uint32_t>((N + 127) / 128);
    const bool use_bm32 =
        (M <= 128 || static_cast<int64_t>(m64) * n128 < sm_count);
    auto fn = lm_head_kernel(
        encoder.device(),
        use_bm32 ? "nc_bf16_gemm_mma<32, 64, 1, false>"
                 : "nc_bf16_gemm_mma<64, 128, 1, false>");
    ensure_smem_carveout(fn, 100);
    const uint32_t grid_x = use_bm32
        ? (static_cast<uint32_t>((M + 31) / 32) * static_cast<uint32_t>((N + 63) / 64))
        : (m64 * n128);
    encoder.add_kernel_node_raw(
        fn,
        dim3(grid_x, 1, 1),
        dim3(32, use_bm32 ? 4u : 8u, 1),
        {},
        0,
        args.args());
  }

 private:
  uint32_t split_n_;
};

// ============================================================================
// 6. NemochonkMxfp8LinearCuda
// ============================================================================
class NemochonkMxfp8LinearCuda final : public UnaryPrimitive {
 public:
  NemochonkMxfp8LinearCuda(Stream stream, float clamp_relu2_scale)
      : UnaryPrimitive(stream), clamp_relu2_scale_(clamp_relu2_scale) {}

  DEFINE_NAME(NemochonkMxfp8LinearCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkMxfp8LinearCuda*>(&other);
    return rhs && rhs->clamp_relu2_scale_ == clamp_relu2_scale_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.back() = inputs[1].shape(0);
    return {std::move(out_s)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkMxfp8LinearCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array s = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int N = w.shape(0);
    const bool has_clamp = (clamp_relu2_scale_ > 0.0f);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(s);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(s);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    args.append<float>(clamp_relu2_scale_);

    if (M <= 8) {
      static constexpr const char* kEntries[4][2] = {
          {"nc_mxfp8_linear_u4<1, 4, false>", "nc_mxfp8_linear_u4<1, 4, true>"},
          {"nc_mxfp8_linear_u4<2, 4, false>", "nc_mxfp8_linear_u4<2, 4, true>"},
          {"nc_mxfp8_linear_u4<4, 8, false>", "nc_mxfp8_linear_u4<4, 8, true>"},
          {"nc_mxfp8_linear_u4<8, 4, false>", "nc_mxfp8_linear_u4<8, 4, true>"},
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : (M <= 4 ? 2 : 3));
      const int num_warps = (bucket == 2) ? 8 : 4;
      auto fn = lm_head_kernel(
          encoder.device(), kEntries[bucket][has_clamp ? 1 : 0]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>((N + num_warps - 1) / num_warps), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    const int sm_count = device_sm_count(encoder.device().cuda_device());
    const uint32_t m64 = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t n128 = static_cast<uint32_t>((N + 127) / 128);
    const bool use_bm32 =
        (M <= 128 || static_cast<int64_t>(m64) * n128 < sm_count);
    const char* entry = use_bm32
        ? (has_clamp ? "nc_mxfp8_gemm_mma<32, 64, true>"
                     : "nc_mxfp8_gemm_mma<32, 64, false>")
        : (has_clamp ? "nc_mxfp8_gemm_mma<64, 128, true>"
                     : "nc_mxfp8_gemm_mma<64, 128, false>");
    auto fn = lm_head_kernel(encoder.device(), entry);
    ensure_smem_carveout(fn, 100);
    const uint32_t grid_x = use_bm32
        ? (static_cast<uint32_t>((M + 31) / 32) * static_cast<uint32_t>((N + 63) / 64))
        : (m64 * n128);
    encoder.add_kernel_node_raw(
        fn,
        dim3(grid_x, 1, 1),
        dim3(32, use_bm32 ? 4u : 8u, 1),
        {},
        0,
        args.args());
  }

 private:
  float clamp_relu2_scale_;
};

// ============================================================================
// 7. NemochonkLmHeadF32Cuda
// ============================================================================
class NemochonkLmHeadF32Cuda final : public UnaryPrimitive {
 public:
  explicit NemochonkLmHeadF32Cuda(Stream stream) : UnaryPrimitive(stream) {}

  DEFINE_NAME(NemochonkLmHeadF32Cuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkLmHeadF32Cuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.back() = inputs[1].shape(0);
    return {std::move(out_s)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkLmHeadF32Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int V = w.shape(0);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(out);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(V);
    args.append<int32_t>(K);
    args.append<int32_t>(0);
    args.append<float>(0.0f);

    if (M <= 4) {
      static constexpr const char* kEntries[3] = {
          "nc_bf16_u4<1, 4, 2, false>",
          "nc_bf16_u4<2, 4, 2, false>",
          "nc_bf16_u4<4, 8, 2, false>",
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      const int num_warps = (bucket == 2) ? 8 : 4;
      auto fn = lm_head_kernel(encoder.device(), kEntries[bucket]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>((V + num_warps - 1) / num_warps), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    if (M <= 24) {
      static constexpr const char* kFewMmaEntries[3] = {
          "nc_bf16_few_mma<1, 2, false>",
          "nc_bf16_few_mma<2, 2, false>",
          "nc_bf16_few_mma<3, 2, false>",
      };
      const int m_bucket = (M - 1) >> 3;
      auto fn = lm_head_kernel(encoder.device(), kFewMmaEntries[m_bucket]);
      ensure_smem_carveout(fn, 50);
      const int row_blocks = (V + 15) / 16;
      const uint32_t gx = persistent_grid(
          fn, encoder.device().cuda_device(), row_blocks, 256);
      encoder.add_kernel_node_raw(
          fn,
          dim3(gx, 1, 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());
      return;
    }

    const int sm_count = device_sm_count(encoder.device().cuda_device());
    const uint32_t m32 = static_cast<uint32_t>((M + 31) / 32);
    const uint32_t v64 = static_cast<uint32_t>((V + 63) / 64);
    const bool small_grid_u4 =
        (M <= 32) && (V <= 2048) && (static_cast<int64_t>(m32) * v64 < sm_count);

    if (small_grid_u4) {
      auto fn = lm_head_kernel(encoder.device(), "nc_bf16_u4<8, 4, 2, false>");
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(
              static_cast<uint32_t>((V + 3) / 4),
              static_cast<uint32_t>((M + 7) / 8),
              1),
          dim3(32, 4, 1),
          {},
          0,
          args.args());
      return;
    }

    const uint32_t m64 = static_cast<uint32_t>((M + 63) / 64);
    const uint32_t v128 = static_cast<uint32_t>((V + 127) / 128);
    const bool use_bm32 =
        (M <= 128 || static_cast<int64_t>(m64) * v128 < sm_count);
    auto fn = lm_head_kernel(
        encoder.device(),
        use_bm32 ? "nc_bf16_gemm_mma<32, 64, 2, false>"
                 : "nc_bf16_gemm_mma<64, 128, 2, false>");
    ensure_smem_carveout(fn, 100);
    const uint32_t grid_x = use_bm32 ? (m32 * v64) : (m64 * v128);
    encoder.add_kernel_node_raw(
        fn,
        dim3(grid_x, 1, 1),
        dim3(32, use_bm32 ? 4u : 8u, 1),
        {},
        0,
        args.args());
  }
};

// ============================================================================
// 8. NemochonkLmHeadArgmaxCuda
// ============================================================================
class NemochonkLmHeadArgmaxCuda final : public UnaryPrimitive {
 public:
  explicit NemochonkLmHeadArgmaxCuda(Stream stream) : UnaryPrimitive(stream) {}

  DEFINE_NAME(NemochonkLmHeadArgmaxCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkLmHeadArgmaxCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.pop_back();
    return {std::move(out_s)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkLmHeadArgmaxCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int V = w.shape(0);
    const int num_splits = (V + 63) / 64;
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(num_splits);
    auto scratch = reserve_lm_head_scratch(encoder, stream(), need, need, 0);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    cu::KernelArgs s1_args;
    s1_args.append(x);
    s1_args.append(w);
    s1_args.append(scratch.partial_vals);
    s1_args.append(scratch.partial_ids);
    s1_args.append<int32_t>(M);
    s1_args.append<int32_t>(V);
    s1_args.append<int32_t>(K);
    s1_args.append<int32_t>(num_splits);

    if (M <= 4) {
      static constexpr const char* kEntries[3] = {
          "nc_lm_head_argmax_s1_u4<1>",
          "nc_lm_head_argmax_s1_u4<2>",
          "nc_lm_head_argmax_s1_u4<4>",
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      auto fn = lm_head_kernel(encoder.device(), kEntries[bucket]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), 1, 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    } else {
      auto fn = lm_head_kernel(encoder.device(), "nc_lm_head_argmax_s1_mma");
      ensure_smem_carveout(fn, 100);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), static_cast<uint32_t>((M + 31) / 32), 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    }

    auto s2_fn = lm_head_kernel(encoder.device(), "nc_lm_head_argmax_s2");
    encoder.set_input_array(scratch.partial_vals);
    encoder.set_input_array(scratch.partial_ids);
    encoder.set_output_array(out);
    // Workspace CUDA Graph WAR barriers so a subsequent call's Stage 1
    // cannot overwrite persistent scratch before Stage 2 finishes reading.
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    cu::KernelArgs s2_args;
    s2_args.append(scratch.partial_vals);
    s2_args.append(scratch.partial_ids);
    s2_args.append(out);
    s2_args.append<int32_t>(M);
    s2_args.append<int32_t>(num_splits);
    encoder.add_kernel_node_raw(
        s2_fn,
        dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(256, 1, 1),
        {},
        0,
        s2_args.args());
  }
};

// ============================================================================
// 9. NemochonkMxfp8LmHeadArgmaxCuda
// ============================================================================
class NemochonkMxfp8LmHeadArgmaxCuda final : public UnaryPrimitive {
 public:
  explicit NemochonkMxfp8LmHeadArgmaxCuda(Stream stream)
      : UnaryPrimitive(stream) {}

  DEFINE_NAME(NemochonkMxfp8LmHeadArgmaxCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkMxfp8LmHeadArgmaxCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.pop_back();
    return {std::move(out_s)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkMxfp8LmHeadArgmaxCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array s = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int V = w.shape(0);
    const int num_splits = (V + 63) / 64;
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(num_splits);
    auto scratch = reserve_lm_head_scratch(encoder, stream(), need, need, 0);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(s);
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    cu::KernelArgs s1_args;
    s1_args.append(x);
    s1_args.append(w);
    s1_args.append(s);
    s1_args.append(scratch.partial_vals);
    s1_args.append(scratch.partial_ids);
    s1_args.append<int32_t>(M);
    s1_args.append<int32_t>(V);
    s1_args.append<int32_t>(K);
    s1_args.append<int32_t>(num_splits);

    if (M <= 4) {
      static constexpr const char* kEntries[3] = {
          "nc_mxfp8_lm_head_argmax_s1_u4<1>",
          "nc_mxfp8_lm_head_argmax_s1_u4<2>",
          "nc_mxfp8_lm_head_argmax_s1_u4<4>",
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      auto fn = lm_head_kernel(encoder.device(), kEntries[bucket]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), 1, 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    } else {
      auto fn = lm_head_kernel(encoder.device(), "nc_mxfp8_lm_head_argmax_s1_mma");
      ensure_smem_carveout(fn, 100);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), static_cast<uint32_t>((M + 31) / 32), 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    }

    auto s2_fn = lm_head_kernel(encoder.device(), "nc_lm_head_argmax_s2");
    encoder.set_input_array(scratch.partial_vals);
    encoder.set_input_array(scratch.partial_ids);
    encoder.set_output_array(out);
    // Workspace CUDA Graph WAR barriers so a subsequent call's Stage 1
    // cannot overwrite persistent scratch before Stage 2 finishes reading.
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    cu::KernelArgs s2_args;
    s2_args.append(scratch.partial_vals);
    s2_args.append(scratch.partial_ids);
    s2_args.append(out);
    s2_args.append<int32_t>(M);
    s2_args.append<int32_t>(num_splits);
    encoder.add_kernel_node_raw(
        s2_fn,
        dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(256, 1, 1),
        {},
        0,
        s2_args.args());
  }
};

// ============================================================================
// 10. NemochonkMxfp4LmHeadArgmaxCuda
// ============================================================================
class NemochonkMxfp4LmHeadArgmaxCuda final : public UnaryPrimitive {
 public:
  explicit NemochonkMxfp4LmHeadArgmaxCuda(Stream stream)
      : UnaryPrimitive(stream) {}

  DEFINE_NAME(NemochonkMxfp4LmHeadArgmaxCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkMxfp4LmHeadArgmaxCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.pop_back();
    return {std::move(out_s)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkMxfp4LmHeadArgmaxCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array s = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int V = w.shape(0);
    const int num_splits = (V + 63) / 64;
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(num_splits);
    auto scratch = reserve_lm_head_scratch(encoder, stream(), need, need, 0);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(s);
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    cu::KernelArgs s1_args;
    s1_args.append(x);
    s1_args.append(w);
    s1_args.append(s);
    s1_args.append(scratch.partial_vals);
    s1_args.append(scratch.partial_ids);
    s1_args.append<int32_t>(M);
    s1_args.append<int32_t>(V);
    s1_args.append<int32_t>(K);
    s1_args.append<int32_t>(num_splits);

    if (M <= 4) {
      static constexpr const char* kEntries[3] = {
          "nc_mxfp4_lm_head_argmax_s1_u4<1>",
          "nc_mxfp4_lm_head_argmax_s1_u4<2>",
          "nc_mxfp4_lm_head_argmax_s1_u4<4>",
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      auto fn = lm_head_kernel(encoder.device(), kEntries[bucket]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), 1, 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    } else {
      auto fn = lm_head_kernel(encoder.device(), "nc_mxfp4_lm_head_argmax_s1_mma");
      ensure_smem_carveout(fn, 100);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), static_cast<uint32_t>((M + 31) / 32), 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    }

    auto s2_fn = lm_head_kernel(encoder.device(), "nc_lm_head_argmax_s2");
    encoder.set_input_array(scratch.partial_vals);
    encoder.set_input_array(scratch.partial_ids);
    encoder.set_output_array(out);
    // Workspace CUDA Graph WAR barriers so a subsequent call's Stage 1
    // cannot overwrite persistent scratch before Stage 2 finishes reading.
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    cu::KernelArgs s2_args;
    s2_args.append(scratch.partial_vals);
    s2_args.append(scratch.partial_ids);
    s2_args.append(out);
    s2_args.append<int32_t>(M);
    s2_args.append<int32_t>(num_splits);
    encoder.add_kernel_node_raw(
        s2_fn,
        dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(256, 1, 1),
        {},
        0,
        s2_args.args());
  }
};

// ============================================================================
// 11. NemochonkMxfp4LmHeadTopk16Cuda
// ============================================================================
class NemochonkMxfp4LmHeadTopk16Cuda final : public Primitive {
 public:
  explicit NemochonkMxfp4LmHeadTopk16Cuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(NemochonkMxfp4LmHeadTopk16Cuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const NemochonkMxfp4LmHeadTopk16Cuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape ids_s = inputs[0].shape();
    ids_s.back() = 16;
    Shape vals_s = ids_s;
    Shape nan_s = inputs[0].shape();
    nan_s.pop_back();
    return {std::move(ids_s), std::move(vals_s), std::move(nan_s)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4LmHeadTopk16Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array s = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), encoder));

    const int K = x.shape(-1);
    const int M = static_cast<int>(x.size() / static_cast<size_t>(K));
    const int V = w.shape(0);

    const bool use_mma = (M >= 5 && V <= 262144);
    // On the s1_u4 (M <= 4) path, 384 splits = 8 waves x 48 SMs keeps scratch
    // traffic L2-resident (~49 KB/row vs 524 KB/row at 4096 splits) and shrinks
    // s2 to 128 threads; s1_mma processes 64 rows/CTA so it uses ceil(V / 64).
    const int max_splits = use_mma ? 4096 : 384;
    const int num_splits = std::max(1, std::min(max_splits, (V + 63) / 64));
    const int min_s2_threads = (num_splits + 3) / 4;
    int s2_threads = 32;
    while (s2_threads < min_s2_threads && s2_threads < 1024) {
      s2_threads <<= 1;
    }

    const size_t need_nan = static_cast<size_t>(M) * static_cast<size_t>(num_splits);
    const size_t need_16 = need_nan * 16;
    auto scratch = reserve_lm_head_scratch(
        encoder, stream(), need_16, need_16, need_nan);

    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(s);
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    encoder.set_output_array(*scratch.partial_nan);
    cu::KernelArgs s1_args;
    s1_args.append(x);
    s1_args.append(w);
    s1_args.append(s);
    s1_args.append(scratch.partial_vals);
    s1_args.append(scratch.partial_ids);
    s1_args.append(*scratch.partial_nan);
    s1_args.append<int32_t>(M);
    s1_args.append<int32_t>(V);
    s1_args.append<int32_t>(K);
    s1_args.append<int32_t>(num_splits);

    if (use_mma) {
      auto fn = lm_head_kernel(encoder.device(), "nc_mxfp4_lm_head_topk16_s1_mma");
      ensure_smem_carveout(fn, 100);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(num_splits), static_cast<uint32_t>((M + 31) / 32), 1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    } else {
      static constexpr const char* kEntries[3] = {
          "nc_mxfp4_lm_head_topk16_s1_u4<1>",
          "nc_mxfp4_lm_head_topk16_s1_u4<2>",
          "nc_mxfp4_lm_head_topk16_s1_u4<4>",
      };
      const int bucket = (M == 1) ? 0 : (M == 2 ? 1 : 2);
      const int m_cap = (bucket == 0) ? 1 : (bucket == 1 ? 2 : 4);
      auto fn = lm_head_kernel(encoder.device(), kEntries[bucket]);
      ensure_smem_carveout(fn, 0);
      encoder.add_kernel_node_raw(
          fn,
          dim3(
              static_cast<uint32_t>(num_splits),
              static_cast<uint32_t>((M + m_cap - 1) / m_cap),
              1),
          dim3(32, 4, 1),
          {},
          0,
          s1_args.args());
    }

    auto s2_fn = lm_head_kernel(encoder.device(), "nc_mxfp4_lm_head_topk16_s2");
    encoder.set_input_array(scratch.partial_vals);
    encoder.set_input_array(scratch.partial_ids);
    encoder.set_input_array(*scratch.partial_nan);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    // Workspace CUDA Graph WAR barriers so a subsequent call's Stage 1
    // cannot overwrite persistent scratch before Stage 2 finishes reading.
    encoder.set_output_array(scratch.partial_vals);
    encoder.set_output_array(scratch.partial_ids);
    encoder.set_output_array(*scratch.partial_nan);
    cu::KernelArgs s2_args;
    s2_args.append(scratch.partial_vals);
    s2_args.append(scratch.partial_ids);
    s2_args.append(*scratch.partial_nan);
    s2_args.append(outputs[0]);
    s2_args.append(outputs[1]);
    s2_args.append(outputs[2]);
    s2_args.append<int32_t>(M);
    s2_args.append<int32_t>(num_splits);
    s2_args.append<int32_t>(s2_threads);
    encoder.add_kernel_node_raw(
        s2_fn,
        dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(static_cast<uint32_t>(s2_threads), 1, 1),
        {},
        0,
        s2_args.args());
  }
};

// ============================================================================
// 12. NemochonkSparseTopk16SampleCuda
// ============================================================================
class NemochonkSparseTopk16SampleCuda final : public Primitive {
 public:
  NemochonkSparseTopk16SampleCuda(
      Stream stream,
      uint32_t eff_k,
      int32_t vocab_size,
      float temperature,
      float top_p,
      float min_p,
      bool is_greedy,
      bool temperature_first)
      : Primitive(stream),
        eff_k_(eff_k),
        vocab_size_(vocab_size),
        temperature_(temperature),
        top_p_(top_p),
        min_p_(min_p),
        is_greedy_(is_greedy),
        temperature_first_(temperature_first) {}

  DEFINE_NAME(NemochonkSparseTopk16SampleCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkSparseTopk16SampleCuda*>(&other);
    return rhs && rhs->eff_k_ == eff_k_ && rhs->vocab_size_ == vocab_size_ &&
        rhs->temperature_ == temperature_ && rhs->top_p_ == top_p_ &&
        rhs->min_p_ == min_p_ && rhs->is_greedy_ == is_greedy_ &&
        rhs->temperature_first_ == temperature_first_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int M = (inputs[0].ndim() == 1) ? 1 : inputs[0].shape(0);
    return {
        Shape{M},
        Shape{M, static_cast<int>(eff_k_)},
        Shape{M, static_cast<int>(eff_k_)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkSparseTopk16SampleCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array ids = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array vals = cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);
    array no_nan = cu::ensure_row_contiguous_aligned<1>(inputs[2], stream(), encoder);
    array uniforms = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), encoder));

    const int M = (ids.ndim() == 1) ? 1 : ids.shape(0);
    uint32_t flags = 0u;
    if (is_greedy_) flags |= (1u << 0u);
    if (temperature_first_) flags |= (1u << 1u);

    auto fn = lm_head_kernel(encoder.device(), "nc_sparse_topk16_sample");
    encoder.set_input_array(ids);
    encoder.set_input_array(vals);
    encoder.set_input_array(no_nan);
    encoder.set_input_array(uniforms);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    cu::KernelArgs args;
    args.append(ids);
    args.append(vals);
    args.append(no_nan);
    args.append(uniforms);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append<int32_t>(M);
    args.append<int32_t>(static_cast<int32_t>(eff_k_));
    args.append<int32_t>(vocab_size_);
    args.append<float>(temperature_);
    args.append<float>(top_p_);
    args.append<float>(min_p_);
    args.append<uint32_t>(flags);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(M), 1, 1),
        dim3(32, 1, 1),
        {},
        0,
        args.args());
  }

 private:
  uint32_t eff_k_;
  int32_t vocab_size_;
  float temperature_;
  float top_p_;
  float min_p_;
  bool is_greedy_;
  bool temperature_first_;
};

}  // namespace

// ============================================================================
// Exported Entry Points (matching cuda/nemochonk/common.h)
// ============================================================================

void precompile_lm_head_module(mlx::core::cu::Device& device) {
  (void)lm_head_kernel(device, "nc_mxfp8_quantize");
}

bool mxfp8_pack_with_scale(
    mlx_array* w,
    mlx_array* qscale_weight,
    mlx_array** out_packed,
    mlx_array** out_scales) {
  if (!out_packed || !out_scales) return false;
  *out_packed = nullptr;
  *out_scales = nullptr;
  try {
    if (!cuda_gpu_active() || !w || !qscale_weight) {
      return false;
    }
    const auto& w_a = *reinterpret_cast<array*>(w);
    const auto& qs_a = *reinterpret_cast<array*>(qscale_weight);
    if (w_a.ndim() < 2 || !is_bf16_or_f32(w_a.dtype()) ||
        qs_a.dtype() != float32 || qs_a.ndim() != w_a.ndim()) {
      return false;
    }
    const int K = w_a.shape(-1);
    if (K < 32 || (K % 32) != 0) {
      return false;
    }
    for (int i = 0; i + 1 < w_a.ndim(); ++i) {
      if (qs_a.shape(i) != w_a.shape(i) || w_a.shape(i) < 1) {
        return false;
      }
    }
    if (qs_a.shape(-1) != K / 32) {
      return false;
    }
    const uint64_t n_rows = static_cast<uint64_t>(w_a.size()) / static_cast<uint64_t>(K);
    const uint64_t total_words = n_rows * static_cast<uint64_t>(K >> 2);
    if ((total_words + 255ull) / 256ull > static_cast<uint64_t>(INT32_MAX)) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    Shape wp_shape = w_a.shape();
    wp_shape.back() = K / 4;
    Shape sc_shape = qs_a.shape();
    auto prim = std::make_shared<NemochonkMxfp8PackWithScaleCuda>(stream);
    auto res = array::make_arrays(
        {std::move(wp_shape), std::move(sc_shape)},
        {uint32, uint8},
        prim,
        {w_a, qs_a});
    auto op = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_packed = reinterpret_cast<mlx_array*>(op.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp8_pack_with_scale: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

bool mxfp8_quantize(
    mlx_array* w,
    mlx_array** out_packed,
    mlx_array** out_scales) {
  if (!out_packed || !out_scales) return false;
  *out_packed = nullptr;
  *out_scales = nullptr;
  try {
    if (!cuda_gpu_active() || !w) {
      return false;
    }
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (w_a.ndim() < 2 || !is_bf16_or_f32(w_a.dtype()) || w_a.size() == 0) {
      return false;
    }
    const int K = w_a.shape(-1);
    if (K < 32 || (K % 32) != 0) {
      return false;
    }
    const uint64_t n_rows = static_cast<uint64_t>(w_a.size()) / static_cast<uint64_t>(K);
    const uint64_t total_groups = n_rows * static_cast<uint64_t>(K >> 5);
    if ((total_groups + 31ull) / 32ull > static_cast<uint64_t>(INT32_MAX)) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    Shape wp_shape = w_a.shape();
    wp_shape.back() = K / 4;
    Shape sc_shape = w_a.shape();
    sc_shape.back() = K / 32;
    auto prim = std::make_shared<NemochonkMxfp8QuantizeCuda>(stream);
    auto res = array::make_arrays(
        {std::move(wp_shape), std::move(sc_shape)},
        {uint32, uint8},
        prim,
        {w_a});
    auto op = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_packed = reinterpret_cast<mlx_array*>(op.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp8_quantize: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

bool mxfp4_quantize(
    mlx_array* w,
    mlx_array** out_packed,
    mlx_array** out_scales) {
  if (!out_packed || !out_scales) return false;
  *out_packed = nullptr;
  *out_scales = nullptr;
  try {
    if (!cuda_gpu_active() || !w) {
      return false;
    }
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (w_a.ndim() < 2 || !is_bf16_or_f32(w_a.dtype()) || w_a.size() == 0) {
      return false;
    }
    const int K = w_a.shape(-1);
    if (K < 32 || (K % 32) != 0) {
      return false;
    }
    const uint64_t n_rows = static_cast<uint64_t>(w_a.size()) / static_cast<uint64_t>(K);
    if (n_rows > 0xFFFFFFFFull) {
      return false;
    }
    const uint64_t total_groups = n_rows * static_cast<uint64_t>(K >> 5);
    if ((total_groups + 63ull) / 64ull > static_cast<uint64_t>(INT32_MAX)) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    Shape wp_shape = w_a.shape();
    wp_shape.back() = K / 2;
    Shape sc_shape = w_a.shape();
    sc_shape.back() = K / 32;
    auto prim = std::make_shared<NemochonkMxfp4QuantizeCuda>(stream);
    auto res = array::make_arrays(
        {std::move(wp_shape), std::move(sc_shape)},
        {uint8, uint8},
        prim,
        {w_a});
    auto op = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_packed = reinterpret_cast<mlx_array*>(op.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp4_quantize: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

mlx_array* bf16_linear(mlx_array* x, mlx_array* w, float clamp_relu2_scale) {
  try {
    if (!cuda_gpu_active() || !x || !w || !std::isfinite(clamp_relu2_scale) ||
        clamp_relu2_scale < 0.0f) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != bfloat16) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int N = w_a.shape(0);
    if (K < 8 || (K % 8) != 0 || w_a.shape(1) != K || N < 1 || x_a.size() == 0) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return nullptr;
    }

    auto stream = default_stream(Device::gpu);
    Shape out_s = x_a.shape();
    out_s.back() = N;
    auto result = array(
        std::move(out_s),
        bfloat16,
        std::make_shared<NemochonkBf16LinearCuda>(stream, clamp_relu2_scale),
        {x_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::bf16_linear: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool bf16_linear_split2(
    mlx_array* x,
    mlx_array* w,
    uint32_t split_n,
    mlx_array** out0,
    mlx_array** out1) {
  if (!out0 || !out1) return false;
  *out0 = nullptr;
  *out1 = nullptr;
  try {
    if (!cuda_gpu_active() || !x || !w) {
      return false;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != bfloat16) {
      return false;
    }
    const int K = x_a.shape(-1);
    const int N = w_a.shape(0);
    if (K < 8 || (K % 8) != 0 || w_a.shape(1) != K || N < 2 || x_a.size() == 0 ||
        split_n < 1u || split_n >= static_cast<uint32_t>(N)) {
      return false;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    Shape out0_s = x_a.shape();
    out0_s.back() = static_cast<int>(split_n);
    Shape out1_s = x_a.shape();
    out1_s.back() = N - static_cast<int>(split_n);
    auto prim = std::make_shared<NemochonkBf16LinearSplit2Cuda>(stream, split_n);
    auto res = array::make_arrays(
        {std::move(out0_s), std::move(out1_s)},
        {bfloat16, bfloat16},
        prim,
        {x_a, w_a});
    auto o0 = std::make_unique<array>(std::move(res[0]));
    auto o1 = std::make_unique<array>(std::move(res[1]));
    *out0 = reinterpret_cast<mlx_array*>(o0.release());
    *out1 = reinterpret_cast<mlx_array*>(o1.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::bf16_linear_split2: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

mlx_array* mxfp8_linear(
    mlx_array* x,
    mlx_array* w_u32,
    mlx_array* s_u8,
    float clamp_relu2_scale) {
  try {
    if (!cuda_gpu_active() || !x || !w_u32 || !s_u8 ||
        !std::isfinite(clamp_relu2_scale) || clamp_relu2_scale < 0.0f) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_u32);
    const auto& s_a = *reinterpret_cast<array*>(s_u8);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != uint32 ||
        s_a.ndim() != 2 || s_a.dtype() != uint8) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int N = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || N < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 4 || s_a.shape(0) != N || s_a.shape(1) != K / 32) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return nullptr;
    }
    // Route M = 1..=32 through Mxfp8FewCuda (1-warp/row 8-CTA/SM for M<=4,
    // 2-stage BK=256 TC MMA + persistent Split-K for M=5..=32) and M >= 33
    // through Mxfp8PrefillCuda (Bf16Tc mode=1 with fused ClampedReLU2 epilogue
    // + lossless BF16 pre-scaling + persistent Split-K).
    if (M >= 1u && M <= 32u) {
      if (auto* few_out = mlx::core::mxfp8_dense_cuda::mxfp8_few_with_clamp(
              x, w_u32, s_u8, clamp_relu2_scale)) {
        return few_out;
      }
    } else if (M >= 33u) {
      if (auto* prefill_out =
              mlx::core::mxfp8_dense_cuda::mxfp8_prefill_with_clamp(
                  x, w_u32, s_u8, /*mode=*/1, clamp_relu2_scale)) {
        return prefill_out;
      }
    }

    auto stream = default_stream(Device::gpu);
    Shape out_s = x_a.shape();
    out_s.back() = N;
    auto result = array(
        std::move(out_s),
        bfloat16,
        std::make_shared<NemochonkMxfp8LinearCuda>(stream, clamp_relu2_scale),
        {x_a, w_a, s_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp8_linear: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* lm_head_f32(mlx_array* x, mlx_array* w) {
  try {
    if (!cuda_gpu_active() || !x || !w) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != bfloat16) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || w_a.shape(1) != K || V < 1 || x_a.size() == 0) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return nullptr;
    }

    auto stream = default_stream(Device::gpu);
    Shape out_s = x_a.shape();
    out_s.back() = V;
    auto result = array(
        std::move(out_s),
        float32,
        std::make_shared<NemochonkLmHeadF32Cuda>(stream),
        {x_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::lm_head_f32: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* lm_head_argmax(mlx_array* x, mlx_array* w) {
  try {
    if (!cuda_gpu_active() || !x || !w) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != bfloat16) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || w_a.shape(1) != K || V < 1 || x_a.size() == 0) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return nullptr;
    }

    auto stream = default_stream(Device::gpu);
    Shape out_s = x_a.shape();
    out_s.pop_back();
    auto result = array(
        std::move(out_s),
        int32,
        std::make_shared<NemochonkLmHeadArgmaxCuda>(stream),
        {x_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::lm_head_argmax: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* mxfp8_lm_head_argmax(
    mlx_array* x,
    mlx_array* w_u32,
    mlx_array* s_u8) {
  try {
    if (!cuda_gpu_active() || !x || !w_u32 || !s_u8) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_u32);
    const auto& s_a = *reinterpret_cast<array*>(s_u8);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != uint32 ||
        s_a.ndim() != 2 || s_a.dtype() != uint8) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || V < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 4 || s_a.shape(0) != V || s_a.shape(1) != K / 32) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return nullptr;
    }

    auto stream = default_stream(Device::gpu);
    Shape out_s = x_a.shape();
    out_s.pop_back();
    auto result = array(
        std::move(out_s),
        int32,
        std::make_shared<NemochonkMxfp8LmHeadArgmaxCuda>(stream),
        {x_a, w_a, s_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp8_lm_head_argmax: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* mxfp4_lm_head_argmax(
    mlx_array* x,
    mlx_array* w_q,
    mlx_array* w_s) {
  try {
    if (!cuda_gpu_active() || !x || !w_q || !w_s) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_q);
    const auto& s_a = *reinterpret_cast<array*>(w_s);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != uint8 ||
        s_a.ndim() != 2 || s_a.dtype() != uint8) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || V < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 2 || s_a.shape(0) != V || s_a.shape(1) != K / 32) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return nullptr;
    }

    auto stream = default_stream(Device::gpu);
    Shape out_s = x_a.shape();
    out_s.pop_back();
    auto result = array(
        std::move(out_s),
        int32,
        std::make_shared<NemochonkMxfp4LmHeadArgmaxCuda>(stream),
        {x_a, w_a, s_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp4_lm_head_argmax: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool mxfp4_lm_head_topk16(
    mlx_array* x,
    mlx_array* w_q,
    mlx_array* w_s,
    mlx_array** out_ids,
    mlx_array** out_vals,
    mlx_array** out_no_nan) {
  if (!out_ids || !out_vals || !out_no_nan) return false;
  *out_ids = nullptr;
  *out_vals = nullptr;
  *out_no_nan = nullptr;
  try {
    if (!cuda_gpu_active() || !x || !w_q || !w_s) {
      return false;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_q);
    const auto& s_a = *reinterpret_cast<array*>(w_s);
    if (x_a.ndim() < 2 || x_a.dtype() != bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != uint8 ||
        s_a.ndim() != 2 || s_a.dtype() != uint8) {
      return false;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || V < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 2 || s_a.shape(0) != V || s_a.shape(1) != K / 32) {
      return false;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > static_cast<uint64_t>(INT32_MAX)) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    Shape ids_s = x_a.shape();
    ids_s.back() = 16;
    Shape vals_s = ids_s;
    Shape nan_s = x_a.shape();
    nan_s.pop_back();
    auto prim = std::make_shared<NemochonkMxfp4LmHeadTopk16Cuda>(stream);
    auto res = array::make_arrays(
        {std::move(ids_s), std::move(vals_s), std::move(nan_s)},
        {int32, float32, bool_},
        prim,
        {x_a, w_a, s_a});
    auto oi = std::make_unique<array>(std::move(res[0]));
    auto ov = std::make_unique<array>(std::move(res[1]));
    auto on = std::make_unique<array>(std::move(res[2]));
    *out_ids = reinterpret_cast<mlx_array*>(oi.release());
    *out_vals = reinterpret_cast<mlx_array*>(ov.release());
    *out_no_nan = reinterpret_cast<mlx_array*>(on.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::mxfp4_lm_head_topk16: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

bool sparse_topk16_sample(
    mlx_array* top16_ids,
    mlx_array* top16_vals,
    mlx_array* no_nan,
    mlx_array* uniforms,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    int32_t vocab_size,
    bool temperature_first,
    mlx_array** out_sampled,
    mlx_array** out_sparse_ids,
    mlx_array** out_sparse_probs) {
  if (!out_sampled || !out_sparse_ids || !out_sparse_probs) return false;
  *out_sampled = nullptr;
  *out_sparse_ids = nullptr;
  *out_sparse_probs = nullptr;
  try {
    if (!cuda_gpu_active() || !top16_ids || !top16_vals || !no_nan || !uniforms ||
        !std::isfinite(temperature) || !std::isfinite(top_p) || !std::isfinite(min_p) ||
        vocab_size < 1) {
      return false;
    }
    const auto& ids_a = *reinterpret_cast<array*>(top16_ids);
    const auto& vals_a = *reinterpret_cast<array*>(top16_vals);
    const auto& nan_a = *reinterpret_cast<array*>(no_nan);
    const auto& uni_a = *reinterpret_cast<array*>(uniforms);
    const bool valid_shape =
        (ids_a.ndim() == 1 && ids_a.shape(0) == 16) ||
        (ids_a.ndim() == 2 && ids_a.shape(0) >= 1 && ids_a.shape(1) == 16);
    if (!valid_shape || ids_a.dtype() != int32 ||
        vals_a.dtype() != float32 || vals_a.shape() != ids_a.shape() ||
        nan_a.dtype() != bool_ || uni_a.dtype() != float32) {
      return false;
    }
    const int M = (ids_a.ndim() == 1) ? 1 : ids_a.shape(0);
    if (nan_a.size() != static_cast<size_t>(M) ||
        uni_a.size() != static_cast<size_t>(M)) {
      return false;
    }
    const bool is_greedy = (temperature <= 1e-6f);
    const int max_k = std::min<int>(16, vocab_size);
    const uint32_t eff_k = is_greedy
        ? 1u
        : static_cast<uint32_t>((top_k > 0) ? std::min<int>(top_k, max_k) : max_k);
    if (eff_k < 1u || eff_k > 16u) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkSparseTopk16SampleCuda>(
        stream,
        eff_k,
        vocab_size,
        temperature,
        top_p,
        min_p,
        is_greedy,
        temperature_first);
    auto res = array::make_arrays(
        {Shape{M}, Shape{M, static_cast<int>(eff_k)}, Shape{M, static_cast<int>(eff_k)}},
        {int32, int32, float32},
        prim,
        {ids_a, vals_a, nan_a, uni_a});
    auto os = std::make_unique<array>(std::move(res[0]));
    auto oi = std::make_unique<array>(std::move(res[1]));
    auto op = std::make_unique<array>(std::move(res[2]));
    *out_sampled = reinterpret_cast<mlx_array*>(os.release());
    *out_sparse_ids = reinterpret_cast<mlx_array*>(oi.release());
    *out_sparse_probs = reinterpret_cast<mlx_array*>(op.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::sparse_topk16_sample: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace mlx_node::nemochonk_cuda

#endif  // MLX_NODE_CUDA_ENABLED
