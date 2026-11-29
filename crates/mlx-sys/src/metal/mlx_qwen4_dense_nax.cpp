// AOT Metal 4 NAX dense Q8_0 primitive for Qwen3.8-Flash-Next (R <= 16).
// Loads prebuilt kernels from `paged_attn.metallib` (0 JIT).
#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_paged_metallib.h"
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlx::core::qwen4_dense_nax {

namespace {

struct Qwen4DenseNaxParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t splits;
};
static_assert(sizeof(Qwen4DenseNaxParams) == 16, "Qwen4DenseNaxParams ABI");

#ifdef MLX_NODE_METAL_ENABLED
inline array ensure_aligned_contiguous(
    const array& input,
    Stream s,
    metal::CommandEncoder& enc) {
  if (input.flags().row_contiguous && (input.offset() % 16 == 0)) {
    return input;
  }
  // Let `copy_gpu` allocate `copy`'s buffer once via `set_copy_output_data`
  // (avoiding a redundant pre-allocation that would temporarily double peak RAM).
  array copy(input.shape(), input.dtype(), nullptr, {});
  copy_gpu(
      input,
      copy,
      input.ndim() == 0 ? CopyType::Scalar : CopyType::General,
      s);
  enc.add_temporary(copy);
  return copy;
}

MTL::ComputePipelineState* get_cached_dense_nax_pipe(
    metal::Device& d,
    const std::string& name) {
  thread_local const void* cached_dev = nullptr;
  thread_local std::unordered_map<std::string, MTL::ComputePipelineState*> cache;
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache.clear();
    cached_dev = cur_dev;
  }
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto* pipe = fast::paged::get_prebuilt_kernel(
      d, "qwen4_dense_nax", "dense_nax", name);
  cache.emplace(name, pipe);
  return pipe;
}

uint32_t choose_splits(uint32_t n, uint32_t k) {
  const uint32_t tiles = n / 64u;
  if (tiles >= 24u) {
    return 1u;
  }
  const uint32_t steps = k / 32u;
  uint32_t splits = 1u;
  while (splits < 16u && tiles * splits < 64u &&
         steps / (splits * 2u) >= 16u && steps % (splits * 2u) == 0u) {
    splits *= 2u;
  }
  return splits;
}
#endif

class Qwen4DenseNax : public UnaryPrimitive {
 public:
  explicit Qwen4DenseNax(Stream s) : UnaryPrimitive(s) {}

  DEFINE_NAME(Qwen4DenseNax)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4DenseNax requires a Metal 4 NAX device");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override;
};

#ifdef MLX_NODE_METAL_ENABLED
void Qwen4DenseNax::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  // Normalize all inputs strictly BEFORE binding pipelines/buffers.
  const array x = ensure_aligned_contiguous(inputs[0], s, enc);
  const array w = ensure_aligned_contiguous(inputs[1], s, enc);
  const array scales = ensure_aligned_contiguous(inputs[2], s, enc);
  const array biases = ensure_aligned_contiguous(inputs[3], s, enc);

  const uint32_t k = static_cast<uint32_t>(x.shape(-1));
  const uint32_t m = static_cast<uint32_t>(x.size() / k);
  const uint32_t n = static_cast<uint32_t>(w.shape(0));
  if (m < 1u || m > 16u || k < 64u || (k % 64u) != 0u ||
      n < 64u || (n % 64u) != 0u) {
    throw std::invalid_argument("Qwen4DenseNax replay shape out of range");
  }

  out.set_data(allocator::malloc(out.nbytes()));

  const uint32_t splits = choose_splits(n, k);
  const Qwen4DenseNaxParams params{m, n, k, splits};
  // Always route M in 1..=16 to `qwen4_q8_nax_m16`: native `matmul2d(16, 32, 32)`
  // is 30-45% faster than `matmul2d(8, 32, 32)` on M5 Max and already bounds-
  // checks `a_row < M` and `r < M` (keeping `qwen4_q8_nax_m8` exported in the
  // metallib for any direct references).
  const std::string kname = "qwen4_q8_nax_m16";
  const float dummy_f32 = 0.0f;

  if (splits == 1u) {
    enc.set_compute_pipeline_state(get_cached_dense_nax_pipe(d, kname));
    enc.set_input_array(w, 0);
    enc.set_input_array(scales, 1);
    enc.set_input_array(biases, 2);
    enc.set_input_array(x, 3);
    enc.set_output_array(out, 4);
    enc.set_bytes(dummy_f32, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(MTL::Size(n / 64u, 1u, 1u), MTL::Size(64u, 1u, 1u));
  } else {
    array partials({static_cast<int>(splits * m * n)}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);

    enc.set_compute_pipeline_state(get_cached_dense_nax_pipe(d, kname));
    enc.set_input_array(w, 0);
    enc.set_input_array(scales, 1);
    enc.set_input_array(biases, 2);
    enc.set_input_array(x, 3);
    enc.set_bytes(dummy_f32, 4);
    enc.set_output_array(partials, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(
        MTL::Size(n / 64u, splits, 1u), MTL::Size(64u, 1u, 1u));

    enc.set_compute_pipeline_state(
        get_cached_dense_nax_pipe(d, "qwen4_q8_nax_split_reduce"));
    enc.set_input_array(partials, 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(params, 2);
    const uint32_t total = m * n;
    enc.dispatch_threadgroups(
        MTL::Size((total + 255u) / 256u, 1u, 1u), MTL::Size(256u, 1u, 1u));
  }
}
#else
void Qwen4DenseNax::eval_gpu(const std::vector<array>&, array&) {
  throw std::runtime_error("Qwen4DenseNax requires a Metal 4 NAX device");
}
#endif

bool available() {
#ifdef MLX_NODE_METAL_ENABLED
  static const bool force_non_nax = [] {
    const char* v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return !force_non_nax &&
      !detail::in_grad_tracing() &&
      default_device() == Device::gpu &&
      is_available(Device::gpu) &&
      metal::is_nax_available() &&
      metal::device(Device::gpu).get_architecture_gen() >= 17;
#else
  return false;
#endif
}

} // namespace

} // namespace mlx::core::qwen4_dense_nax

extern "C" mlx_array* mlx_qwen4_dense_nax(
    mlx_array* input,
    mlx_array* weight,
    mlx_array* scales,
    mlx_array* biases) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases ||
        !mlx::core::qwen4_dense_nax::available()) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<mlx::core::array*>(input);
    const auto& w = *reinterpret_cast<mlx::core::array*>(weight);
    const auto& s = *reinterpret_cast<mlx::core::array*>(scales);
    const auto& b = *reinterpret_cast<mlx::core::array*>(biases);
    if (x.ndim() < 2 || x.dtype() != mlx::core::bfloat16 || x.shape(-1) <= 0) {
      return nullptr;
    }
    const int k = x.shape(-1);
    const int rows = static_cast<int>(x.size() / k);
    if (rows < 1 || rows > 16 || k < 64 || (k % 64) != 0) {
      return nullptr;
    }
    if (w.ndim() != 2 || w.dtype() != mlx::core::uint32 ||
        s.ndim() != 2 || s.dtype() != mlx::core::float16 ||
        b.ndim() != 2 || b.dtype() != mlx::core::float16 ||
        s.shape() != b.shape()) {
      return nullptr;
    }
    const int n = w.shape(0);
    if (n < 64 || (n % 64) != 0 || w.shape(1) != k / 4 ||
        s.shape(0) != n || s.shape(1) != k / 32) {
      return nullptr;
    }
    auto out_shape = x.shape();
    out_shape.back() = n;
    auto out = mlx::core::array(
        std::move(out_shape),
        mlx::core::bfloat16,
        std::make_shared<mlx::core::qwen4_dense_nax::Qwen4DenseNax>(
            mlx::core::to_stream(mlx::core::Device::gpu)),
        {x, w, s, b});
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "Qwen4 dense NAX: " << e.what() << std::endl;
  }
#else
  (void)input;
  (void)weight;
  (void)scales;
  (void)biases;
#endif
  return nullptr;
}
