#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"
#include "mlx_paged_metallib.h"
#endif

#include <cstdint>
#include <cstdlib>
#include <unordered_map>

extern "C" int mlx_gpu_architecture_gen();
extern "C" bool mlx_qwen4_gated_delta_kernel(mlx_array *, mlx_array *,
                                             mlx_array *, mlx_array *,
                                             mlx_array *, mlx_array *,
                                             mlx_array *, mlx_array **,
                                             mlx_array **);

namespace {

// The precise exponential matches the compiled pointwise path's F32 sigmoid.
// The default intrinsic differed by a few ULPs when lowered in the full kernel.
const char *complete_gdn_header =
#include "metal/common/precise_sigmoid.metal.inc"
    ;

std::vector<array> complete_gdn_metal(const std::vector<array> &in) {
  static auto fn =
      mlx::core::fast::metal_kernel("qwen4_gdn_complete",
                                    {"qkv", "z", "a", "b", "conv", "history",
                                     "scale", "dt", "state", "norm", "eps"},
                                    {"out", "next", "next_history"},
#include "metal/qwen4/gdn_complete.metal.inc"
                                    , complete_gdn_header);
  return fn(in, {{1, 1, 6144}, in[8].shape(), in[5].shape()},
            {in[0].dtype(), mlx::core::float32, in[0].dtype()}, {32, 32, 48},
            {32, 32, 1}, {{"T", in[0].dtype()}, {"KC", in[5].shape(0) + 1}},
            std::nullopt, false,
            mlx::core::default_stream(mlx::core::Device::gpu));
}

// The row count is read from the input shape, not a template argument, so
// one pipeline serves every pass length.
std::vector<array> window_conv_metal(const std::vector<array> &in) {
  static auto fn = mlx::core::fast::metal_kernel(
      "qwen4_window_conv", {"x", "history", "weight"}, {"out", "next_history"},
#include "metal/common/conv1d_silu_k4.metal.inc"
      , complete_gdn_header);
  const int tokens = in[0].shape(1), width = in[0].shape(2);
  return fn(in, {in[0].shape(), in[1].shape()}, {in[0].dtype(), in[0].dtype()},
            {width, tokens, 1}, {256, 1, 1},
            {{"T", in[0].dtype()}, {"W", width}}, std::nullopt, false,
            mlx::core::default_stream(mlx::core::Device::gpu));
}

// Every mutable array is an argument or result of this graph. In particular,
// compilation must not capture a layer's convolution window or recurrent state.
std::vector<array> complete_gdn(const std::vector<array> &in) {
  const auto dtype = in[0].dtype();
  const int width = in[0].shape(-1), kernel = in[5].shape(0) + 1;
  const int heads = in[8].shape(1), dim = in[8].shape(2);
  const int key_heads = (width / dim - heads) / 2;
  const int keys = key_heads * dim;
  auto window = concatenate({in[5], reshape(in[0], {1, width})}, 0);
  auto conv =
      astype(sum(astype(window, mlx::core::float32) *
                     transpose(reshape(astype(in[4], mlx::core::float32),
                                       {width, kernel})),
                 {0}),
             dtype);
  conv = conv * sigmoid(conv);
  auto normalize = [dtype, dim](const array &x) {
    auto f = astype(reshape(x, {-1, dim}), mlx::core::float32);
    return astype(f / sqrt(sum(square(f), {-1}, true) + array(1e-6f)), dtype);
  };
  auto q = normalize(slice(conv, {0}, {keys})) *
           array(float(1.0 / std::sqrt(dim)), dtype);
  auto k = normalize(slice(conv, {keys}, {2 * keys}));
  q = reshape(astype(q, mlx::core::float32), {1, 1, key_heads, dim});
  k = reshape(astype(k, mlx::core::float32), {1, 1, key_heads, dim});
  auto v = reshape(astype(slice(conv, {2 * keys}, {width}), mlx::core::float32),
                   {1, 1, heads, dim});
  auto a =
      astype(in[2], mlx::core::float32) + astype(in[7], mlx::core::float32);
  auto softplus = maximum(a, array(0.0f)) + log1p(exp(-abs(a)));
  auto decay =
      reshape(exp(softplus * astype(in[6], mlx::core::float32)), {1, 1, heads});
  auto beta =
      reshape(sigmoid(astype(in[3], mlx::core::float32)), {1, 1, heads});
  auto state = in[8];
  auto handle = [](array &x) { return reinterpret_cast<mlx_array *>(&x); };
  mlx_array *out_handle = nullptr, *state_handle = nullptr;
  if (!mlx_qwen4_gated_delta_kernel(handle(q), handle(k), handle(v),
                                    handle(decay), handle(beta), handle(state),
                                    nullptr, &out_handle, &state_handle)) {
    throw std::runtime_error("Qwen4 complete GDN recurrence failed");
  }
  std::unique_ptr<array> out(reinterpret_cast<array *>(out_handle));
  std::unique_ptr<array> next(reinterpret_cast<array *>(state_handle));
  // Keep the same BF16 boundaries as the eager path, including the cast between
  // weighted normalization and the F32 output gate. GGUF key heads are tiled by
  // modulo in the shared recurrence, not repeated consecutively as in HF.
  auto y = astype(astype(*out, dtype), mlx::core::float32);
  y = y / sqrt(mean(square(y), {-1}, true) + in[10]);
  y = astype(astype(y * astype(in[9], mlx::core::float32), dtype),
             mlx::core::float32);
  auto gated = astype(y * sigmoid(reshape(astype(in[1], mlx::core::float32),
                                          {1, 1, heads, dim})),
                      dtype);
  return {reshape(gated, {1, 1, heads * dim}), *next,
          copy(slice(window, {1, 0}, {kernel, width}))};
}
} // namespace

extern "C" bool mlx_qwen4_gdn_prepare(mlx_array *qkv, mlx_array *a,
                                      mlx_array *b, mlx_array *conv,
                                      mlx_array *history, mlx_array *scale,
                                      mlx_array *dt, bool mean_eps,
                                      bool beta_input_dtype,
                                      mlx_array **outputs) {
  if (!outputs)
    return false;
  for (int i = 0; i < 6; ++i)
    outputs[i] = nullptr;
  try {
#ifndef MLX_NODE_METAL_ENABLED
    return false;
#endif
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    std::vector<array> in;
    for (auto *p : {qkv, a, b, conv, history, scale, dt}) {
      if (!p)
        return false;
      in.push_back(*reinterpret_cast<array *>(p));
    }
    const auto &x = in[0];
    if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 ||
        x.shape(1) > 1024 || x.shape(2) != 10240 ||
        x.dtype() != mlx::core::bfloat16)
      return false;
    int t = x.shape(1);
    for (int i : {1, 2})
      if (in[i].shape() != Shape{1, t, 48} ||
          (in[i].dtype() != mlx::core::float32 &&
           in[i].dtype() != mlx::core::bfloat16))
        return false;
    if (in[3].size() != 40960 || in[3].dtype() != mlx::core::float32 ||
        in[4].shape() != Shape{3, 10240} || in[4].dtype() != x.dtype() ||
        in[5].size() != 48 || in[5].dtype() != mlx::core::float32 ||
        in[6].size() != 48 || in[6].dtype() != mlx::core::float32)
      return false;
    // The kernel indexes conv/scale/dt flat; qkv/a/b/history go by strides.
    for (int i : {3, 5, 6})
      if (!in[i].is_available() || !in[i].flags().row_contiguous)
        in[i] = mlx::core::contiguous(in[i]);
    static auto fn = mlx::core::fast::metal_kernel(
        "qwen4_gdn_prepare",
        {"qkv", "a", "b", "conv", "history", "scale", "dt"},
        {"q", "k", "v", "decay", "beta", "next_history"},
#include "metal/common/gdn_prepare.metal.inc"
        , complete_gdn_header, /*ensure_row_contiguous=*/false);
    auto result = fn(in,
                     {{1, t, 16, 128},
                      {1, t, 16, 128},
                      {1, t, 48, 128},
                      {1, t, 48},
                      {1, t, 48},
                      {3, 10240}},
                     {x.dtype(), x.dtype(), x.dtype(), mlx::core::float32,
                      beta_input_dtype ? x.dtype() : mlx::core::float32,
                      x.dtype()},
                     {32, 80, t}, {32, 4, 1},
                     {{"T", x.dtype()}, {"MEAN_EPS", mean_eps}},
                     std::nullopt, false, mlx::core::Device::gpu);
    std::vector<std::unique_ptr<array>> owned;
    for (auto &y : result)
      owned.push_back(std::make_unique<array>(std::move(y)));
    for (int i = 0; i < 6; ++i)
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN preparation: " << e.what() << std::endl;
    return false;
  }
}

// Four-tap batched convolution with the same F32 products/reduction and BF16
// SiLU boundaries as conv_sequence. No global tap-window or product arrays.
extern "C" bool mlx_qwen4_window_conv(mlx_array *x, mlx_array *history,
                                      mlx_array *weight, mlx_array **out,
                                      mlx_array **next_history) {
  if (!out || !next_history)
    return false;
  *out = nullptr;
  *next_history = nullptr;
  try {
    if (!x || !history || !weight)
      return false;
    const auto &a = *reinterpret_cast<array *>(x);
    const auto &h = *reinterpret_cast<array *>(history);
    const auto &w = *reinterpret_cast<array *>(weight);
    if (a.ndim() != 3 || a.shape(0) != 1 || a.shape(1) < 1 || a.shape(2) < 1 ||
        a.dtype() != mlx::core::bfloat16 || h.shape() != Shape{3, a.shape(2)} ||
        h.dtype() != a.dtype() || w.size() != size_t(a.shape(2)) * 4 ||
        w.dtype() != mlx::core::float32)
      return false;
    auto result = window_conv_metal({a, h, w});
    auto y = std::make_unique<array>(std::move(result[0]));
    auto next = std::make_unique<array>(std::move(result[1]));
    *out = reinterpret_cast<mlx_array *>(y.release());
    *next_history = reinterpret_cast<mlx_array *>(next.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 window convolution: " << e.what() << std::endl;
    return false;
  }
}

extern "C" bool
mlx_qwen4_complete_gdn(mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
                       mlx_array *conv, mlx_array *history, mlx_array *scale,
                       mlx_array *dt, mlx_array *state, mlx_array *norm,
                       double eps, mlx_array **out, mlx_array **next,
                       mlx_array **next_history) {
  if (!out || !next || !next_history)
    return false;
  *out = nullptr;
  *next = nullptr;
  *next_history = nullptr;
  try {
    std::vector<array> in;
    for (auto *p : {qkv, z, a, b, conv, history, scale, dt, state, norm}) {
      if (!p)
        return false;
      in.push_back(*reinterpret_cast<array *>(p));
    }
    if (in[0].shape() != Shape{1, 1, 10240} ||
        in[0].dtype() != mlx::core::bfloat16 || in[1].size() != 6144 ||
        in[1].dtype() != in[0].dtype() || in[2].size() != 48 ||
        in[3].size() != 48 || in[5].ndim() != 2 || in[5].shape(0) < 1 ||
        in[5].shape(0) > 7 || in[5].shape(1) != 10240 ||
        in[5].dtype() != in[0].dtype() ||
        in[4].size() != 10240 * (in[5].shape(0) + 1) || in[6].size() != 48 ||
        in[7].size() != 48 || in[9].size() != 128 ||
        in[8].shape() != Shape{1, 48, 128, 128} ||
        in[8].dtype() != mlx::core::float32 || !std::isfinite(eps) || eps <= 0)
      return false;
    in.push_back(array(float(eps)));
    // Shape-specialized: convolution length and head geometry are part of the
    // trace. MLX fuses pointwise work while preserving the recurrent primitive.
    static auto fn = mlx::core::compile(complete_gdn);
    static const bool force_non_nax = [] {
      const char *v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
      return v && v[0] != '\0' && v[0] != '0';
    }();
    static const int arch = mlx_gpu_architecture_gen();
    // The single-kernel port needs the M5 generation's SIMD geometry.
    const bool fused = !force_non_nax && arch >= 17;
    static auto compiled_metal = mlx::core::compile(complete_gdn_metal);
    if (!fused) {
      // Compact gate storage is a Metal-kernel port. Keep the older-GPU
      // graph's original F32 inputs: putting these casts inside compile
      // changes pointwise fusion and its rounding.
      in[2] = astype(in[2], mlx::core::float32);
      in[3] = astype(in[3], mlx::core::float32);
    }
    auto result = fused ? compiled_metal(in) : fn(in);
    auto y = std::make_unique<array>(std::move(result[0]));
    auto s = std::make_unique<array>(std::move(result[1]));
    auto h = std::make_unique<array>(std::move(result[2]));
    *out = reinterpret_cast<mlx_array *>(y.release());
    *next = reinterpret_cast<mlx_array *>(s.release());
    *next_history = reinterpret_cast<mlx_array *>(h.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 complete GDN: " << e.what() << std::endl;
    return false;
  }
}

namespace {

#ifdef MLX_NODE_METAL_ENABLED
struct GdnVerifyBatchParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float eps;
  uint32_t v_splits;
  uint32_t pad1;
};
static_assert(sizeof(GdnVerifyBatchParams) == 32, "GdnVerifyBatchParams ABI");

struct GdnReplaySettleParams {
  uint32_t num_lanes;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  uint32_t v_splits;
  uint32_t pad0;
};
static_assert(sizeof(GdnReplaySettleParams) == 24, "GdnReplaySettleParams ABI");

inline uint32_t choose_gdn_v_splits(size_t max_threads, bool allow_full_1024) {
  static const int forced = [] {
    if (const char *env = std::getenv("MLX_QWEN4_GDN_FORCE_VSPLITS")) {
      return std::atoi(env);
    }
    if (const char *v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
        v && v[0] != '\0' && v[0] != '0') {
      return 2;
    }
    return 0;
  }();
  if (forced == 1 || forced == 2 || forced == 4 || forced == 8) {
    const uint32_t s = static_cast<uint32_t>(forced);
    if ((s > 1u || allow_full_1024) && (1024u / s) <= max_threads) {
      return s;
    }
  }
  if (allow_full_1024 && max_threads >= 1024u) {
    return 1u;
  }
  if (max_threads >= 512u) {
    return 2u;
  }
  if (max_threads >= 256u) {
    return 4u;
  }
  if (max_threads >= 128u) {
    return 8u;
  }
  return 0u;
}

inline array ensure_gdn_contiguous(const array &input,
                                   mlx::core::Stream s,
                                   mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous) {
    return input;
  }
  array copy(input.shape(), input.dtype(), nullptr, {});
  copy.set_data(mlx::core::allocator::malloc(copy.nbytes()));
  mlx::core::copy_gpu(
      input, copy,
      input.ndim() == 0 ? mlx::core::CopyType::Scalar
                        : mlx::core::CopyType::General,
      s);
  enc.add_temporary(copy);
  return copy;
}

MTL::ComputePipelineState *
get_cached_gdn_verify_pipe(mlx::core::metal::Device &d,
                           const std::string &name) {
  thread_local const void *cached_dev = nullptr;
  thread_local std::unordered_map<std::string, MTL::ComputePipelineState *>
      cache;
  const void *cur_dev = static_cast<const void *>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache.clear();
    cached_dev = cur_dev;
  }
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto *pipe = mlx::core::fast::paged::get_prebuilt_kernel(
      d, "qwen4_gdn_verify", "gdn_verify_batch", name);
  cache.emplace(name, pipe);
  return pipe;
}

class Qwen4GdnVerifyBatchDeferred final : public mlx::core::fast::Custom {
public:
  Qwen4GdnVerifyBatchDeferred(mlx::core::Stream s, float eps, bool tiled_heads,
                              uint32_t v_splits)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnVerifyBatchDeferred has no fallback");
               }),
        eps_(eps), tiled_heads_(tiled_heads), v_splits_(v_splits) {}

  DEFINE_NAME(Qwen4GdnVerifyBatchDeferred)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4GdnVerifyBatchDeferred &>(other);
    return eps_ == o.eps_ && tiled_heads_ == o.tiled_heads_ &&
           v_splits_ == o.v_splits_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    const int t_tot = inputs[0].shape(0);
    const int lanes = inputs[8].shape(0);
    const int hist_len = inputs[9].shape(1);
    return {Shape{1, t_tot, 6144},   Shape{lanes, 48, 128, 128},
            Shape{lanes, hist_len, 10240}, Shape{t_tot, 16, 128},
            Shape{t_tot, 48, 128},   Shape{t_tot, 48},
            Shape{t_tot, 48}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchDeferred requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error(
        "Qwen4GdnVerifyBatchDeferred is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    // Normalize all 18 inputs BEFORE binding pipeline/buffers.
    std::vector<array> bound;
    bound.reserve(inputs.size());
    for (const auto &in : inputs) {
      bound.push_back(ensure_gdn_contiguous(in, s, enc));
    }

    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t num_lanes = static_cast<uint32_t>(bound[8].shape(0));
    const uint32_t total_rows = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[10].shape(0));
    const uint32_t kc = static_cast<uint32_t>(bound[9].shape(1) + 1);
    const GdnVerifyBatchParams params{
        num_lanes,
        total_rows,
        prev_total_rows,
        kc,
        tiled_heads_ ? 1u : 0u,
        eps_,
        v_splits_,
        0u,
    };

    if (v_splits_ == 1u) {
      auto *pipe =
          get_cached_gdn_verify_pipe(d, "qwen4_gdn_verify_batch_deferred");
      enc.set_compute_pipeline_state(pipe);
      for (int i = 0; i < 18; ++i) {
        enc.set_input_array(bound[i], i);
      }
      for (int i = 0; i < 7; ++i) {
        enc.set_output_array(outputs[i], 18 + i);
      }
      enc.set_bytes(params, 25);
      enc.dispatch_threadgroups(MTL::Size(1u, 1u, size_t(num_lanes) * 48u),
                                MTL::Size(32u, 32u, 1u));
    } else {
      array y_tmp({static_cast<int>(total_rows), 48, 128}, mlx::core::bfloat16,
                  nullptr, {});
      y_tmp.set_data(mlx::core::allocator::malloc(y_tmp.nbytes()));
      enc.add_temporary(y_tmp);

      auto *pipe_split = get_cached_gdn_verify_pipe(
          d, "qwen4_gdn_verify_batch_deferred_split");
      enc.set_compute_pipeline_state(pipe_split);
      enc.set_input_array(bound[0], 0);
      enc.set_input_array(bound[2], 1);
      enc.set_input_array(bound[3], 2);
      enc.set_input_array(bound[4], 3);
      enc.set_input_array(bound[5], 4);
      enc.set_input_array(bound[6], 5);
      for (int i = 0; i < 10; ++i) {
        enc.set_input_array(bound[8 + i], 6 + i);
      }
      enc.set_output_array(y_tmp, 16);
      for (int i = 1; i < 7; ++i) {
        enc.set_output_array(outputs[i], 16 + i);
      }
      enc.set_bytes(params, 23);
      enc.dispatch_threadgroups(
          MTL::Size(1u, v_splits_, size_t(num_lanes) * 48u),
          MTL::Size(32u, 32u / v_splits_, 1u));

      auto *pipe_norm = get_cached_gdn_verify_pipe(d, "qwen4_gdn_rms_gate");
      enc.set_compute_pipeline_state(pipe_norm);
      enc.set_input_array(y_tmp, 0);
      enc.set_input_array(bound[1], 1);
      enc.set_input_array(bound[7], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(MTL::Size(1u, 48u, total_rows),
                                MTL::Size(32u, 1u, 1u));
    }
  }

private:
  float eps_;
  bool tiled_heads_;
  uint32_t v_splits_;
};

class Qwen4GdnReplaySettle final : public mlx::core::fast::Custom {
public:
  Qwen4GdnReplaySettle(mlx::core::Stream s, bool tiled_heads,
                       uint32_t v_splits)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4GdnReplaySettle has no fallback");
               }),
        tiled_heads_(tiled_heads), v_splits_(v_splits) {}

  DEFINE_NAME(Qwen4GdnReplaySettle)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4GdnReplaySettle &>(other);
    return tiled_heads_ == o.tiled_heads_ && v_splits_ == o.v_splits_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnReplaySettle requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnReplaySettle is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> bound;
    bound.reserve(inputs.size());
    for (const auto &in : inputs) {
      bound.push_back(ensure_gdn_contiguous(in, s, enc));
    }

    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t num_lanes = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t prev_total_rows = static_cast<uint32_t>(bound[2].shape(0));
    const uint32_t kc = static_cast<uint32_t>(bound[1].shape(1) + 1);
    const GdnReplaySettleParams params{
        num_lanes,
        prev_total_rows,
        kc,
        tiled_heads_ ? 1u : 0u,
        v_splits_,
        0u,
    };

    auto *pipe = get_cached_gdn_verify_pipe(d, "qwen4_gdn_replay_settle");
    enc.set_compute_pipeline_state(pipe);
    for (int i = 0; i < 9; ++i) {
      enc.set_input_array(bound[i], i);
    }
    enc.set_output_array(outputs[0], 9);
    enc.set_output_array(outputs[1], 10);
    enc.set_bytes(params, 11);
    enc.dispatch_threadgroups(
        MTL::Size(1u, v_splits_, size_t(num_lanes) * 48u),
        MTL::Size(32u, 32u / v_splits_, 1u));
  }

private:
  bool tiled_heads_;
  uint32_t v_splits_;
};
#endif

} // namespace

extern "C" bool mlx_qwen4_gdn_verify_batch_deferred(
    mlx_array *qkv, mlx_array *z, mlx_array *a, mlx_array *b,
    mlx_array *conv_w, mlx_array *scale, mlx_array *dt, mlx_array *norm_w,
    mlx_array *state_in, mlx_array *conv_in, mlx_array *prev_qkv,
    mlx_array *prev_k, mlx_array *prev_v, mlx_array *prev_g,
    mlx_array *prev_beta, mlx_array *row_offsets, mlx_array *prev_row_offsets,
    mlx_array *prev_keep, double eps, bool tiled_heads, mlx_array **outputs) {
  if (!outputs)
    return false;
  for (int i = 0; i < 7; ++i)
    outputs[i] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu) ||
        !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv || !z || !a || !b || !conv_w || !scale || !dt || !norm_w ||
        !state_in || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !row_offsets || !prev_row_offsets || !prev_keep) {
      return false;
    }
    auto qkv_a = *reinterpret_cast<array *>(qkv);
    auto z_a = *reinterpret_cast<array *>(z);
    auto a_a = *reinterpret_cast<array *>(a);
    auto b_a = *reinterpret_cast<array *>(b);
    auto conv_a = *reinterpret_cast<array *>(conv_w);
    auto scale_a = *reinterpret_cast<array *>(scale);
    auto dt_a = *reinterpret_cast<array *>(dt);
    auto norm_a = *reinterpret_cast<array *>(norm_w);
    auto state_a = *reinterpret_cast<array *>(state_in);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);
    auto roff_a = *reinterpret_cast<array *>(row_offsets);
    auto proff_a = *reinterpret_cast<array *>(prev_row_offsets);
    auto pkeep_a = *reinterpret_cast<array *>(prev_keep);

    if (qkv_a.dtype() != mlx::core::bfloat16 ||
        z_a.dtype() != mlx::core::bfloat16 ||
        (a_a.dtype() != mlx::core::float32 &&
         a_a.dtype() != mlx::core::bfloat16) ||
        (b_a.dtype() != mlx::core::float32 &&
         b_a.dtype() != mlx::core::bfloat16) ||
        conv_a.dtype() != mlx::core::float32 ||
        scale_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        norm_a.dtype() != mlx::core::float32 ||
        state_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32 ||
        roff_a.dtype() != mlx::core::int32 ||
        proff_a.dtype() != mlx::core::int32 ||
        pkeep_a.dtype() != mlx::core::int32) {
      return false;
    }

    int t_tot = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1 && qkv_a.shape(2) == 10240) {
      t_tot = qkv_a.shape(1);
    } else if (qkv_a.ndim() == 2 && qkv_a.shape(1) == 10240) {
      t_tot = qkv_a.shape(0);
    } else {
      return false;
    }
    if (t_tot < 1 || z_a.size() != size_t(t_tot) * 6144u ||
        a_a.size() != size_t(t_tot) * 48u ||
        b_a.size() != size_t(t_tot) * 48u) {
      return false;
    }
    if (state_a.ndim() != 4 || state_a.shape(0) < 1 ||
        state_a.shape(1) != 48 || state_a.shape(2) != 128 ||
        state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7 || cin_a.shape(2) != 10240) {
      return false;
    }
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    if (conv_a.size() != size_t(10240) * size_t(kc) || scale_a.size() != 48 ||
        dt_a.size() != 48 || norm_a.size() != 128) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != 10240) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, 16, 128} ||
        pv_a.shape() != Shape{p_tot, 48, 128} ||
        pg_a.shape() != Shape{p_tot, 48} ||
        pb_a.shape() != Shape{p_tot, 48} ||
        roff_a.shape() != Shape{num_lanes + 1} ||
        proff_a.shape() != Shape{num_lanes + 1} ||
        pkeep_a.shape() != Shape{num_lanes}) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    uint32_t v_splits = 0u;
    if (auto *pipe_full =
            get_cached_gdn_verify_pipe(dev, "qwen4_gdn_verify_batch_deferred");
        pipe_full && pipe_full->threadExecutionWidth() == 32 &&
        choose_gdn_v_splits(pipe_full->maxTotalThreadsPerThreadgroup(), true) ==
            1u) {
      v_splits = 1u;
    } else {
      auto *pipe_split = get_cached_gdn_verify_pipe(
          dev, "qwen4_gdn_verify_batch_deferred_split");
      auto *pipe_norm = get_cached_gdn_verify_pipe(dev, "qwen4_gdn_rms_gate");
      if (!pipe_split || pipe_split->threadExecutionWidth() != 32 ||
          !pipe_norm || pipe_norm->threadExecutionWidth() != 32 ||
          pipe_norm->maxTotalThreadsPerThreadgroup() < 32) {
        return false;
      }
      v_splits = choose_gdn_v_splits(
          pipe_split->maxTotalThreadsPerThreadgroup(), false);
      if (v_splits < 2u) {
        return false;
      }
    }

    qkv_a = mlx::core::reshape(qkv_a, {t_tot, 10240});
    z_a = mlx::core::reshape(z_a, {t_tot, 6144});
    a_a = mlx::core::reshape(
        a_a.dtype() == mlx::core::float32
            ? a_a
            : mlx::core::astype(a_a, mlx::core::float32),
        {t_tot, 48});
    b_a = mlx::core::reshape(
        b_a.dtype() == mlx::core::float32
            ? b_a
            : mlx::core::astype(b_a, mlx::core::float32),
        {t_tot, 48});
    conv_a = mlx::core::reshape(conv_a, {10240, kc});
    scale_a = mlx::core::reshape(scale_a, {48});
    dt_a = mlx::core::reshape(dt_a, {48});
    norm_a = mlx::core::reshape(norm_a, {128});

    std::vector<array> inputs{
        std::move(qkv_a),  std::move(z_a),     std::move(a_a),
        std::move(b_a),    std::move(conv_a),  std::move(scale_a),
        std::move(dt_a),   std::move(norm_a),  std::move(state_a),
        std::move(cin_a),  std::move(pqkv_a),  std::move(pk_a),
        std::move(pv_a),   std::move(pg_a),    std::move(pb_a),
        std::move(roff_a), std::move(proff_a), std::move(pkeep_a),
    };
    auto prim = std::make_shared<Qwen4GdnVerifyBatchDeferred>(
        stream, static_cast<float>(eps), tiled_heads, v_splits);
    auto res = array::make_arrays(
        {Shape{1, t_tot, 6144}, Shape{num_lanes, 48, 128, 128},
         Shape{num_lanes, hist_len, 10240}, Shape{t_tot, 16, 128},
         Shape{t_tot, 48, 128}, Shape{t_tot, 48}, Shape{t_tot, 48}},
        {mlx::core::bfloat16, mlx::core::float32, mlx::core::bfloat16,
         mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::float32,
         mlx::core::float32},
        prim, std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(7);
    for (auto &v : res) {
      owned.push_back(std::make_unique<array>(std::move(v)));
    }
    for (int i = 0; i < 7; ++i) {
      outputs[i] = reinterpret_cast<mlx_array *>(owned[i].release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN verify batch deferred: " << e.what() << std::endl;
    return false;
  }
#else
  (void)qkv;
  (void)z;
  (void)a;
  (void)b;
  (void)conv_w;
  (void)scale;
  (void)dt;
  (void)norm_w;
  (void)state_in;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)row_offsets;
  (void)prev_row_offsets;
  (void)prev_keep;
  (void)eps;
  (void)tiled_heads;
  return false;
#endif
}

extern "C" bool mlx_qwen4_gdn_replay_settle(
    mlx_array *state_in, mlx_array *conv_in, mlx_array *prev_qkv,
    mlx_array *prev_k, mlx_array *prev_v, mlx_array *prev_g,
    mlx_array *prev_beta, mlx_array *prev_row_offsets, mlx_array *prev_keep,
    bool tiled_heads, mlx_array **outputs) {
  if (!outputs)
    return false;
  outputs[0] = nullptr;
  outputs[1] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!state_in || !conv_in || !prev_qkv || !prev_k || !prev_v || !prev_g ||
        !prev_beta || !prev_row_offsets || !prev_keep) {
      return false;
    }
    auto state_a = *reinterpret_cast<array *>(state_in);
    auto cin_a = *reinterpret_cast<array *>(conv_in);
    auto pqkv_a = *reinterpret_cast<array *>(prev_qkv);
    auto pk_a = *reinterpret_cast<array *>(prev_k);
    auto pv_a = *reinterpret_cast<array *>(prev_v);
    auto pg_a = *reinterpret_cast<array *>(prev_g);
    auto pb_a = *reinterpret_cast<array *>(prev_beta);
    auto proff_a = *reinterpret_cast<array *>(prev_row_offsets);
    auto pkeep_a = *reinterpret_cast<array *>(prev_keep);

    if (state_a.dtype() != mlx::core::float32 ||
        cin_a.dtype() != mlx::core::bfloat16 ||
        pqkv_a.dtype() != mlx::core::bfloat16 ||
        pk_a.dtype() != mlx::core::bfloat16 ||
        pv_a.dtype() != mlx::core::bfloat16 ||
        pg_a.dtype() != mlx::core::float32 ||
        pb_a.dtype() != mlx::core::float32 ||
        proff_a.dtype() != mlx::core::int32 ||
        pkeep_a.dtype() != mlx::core::int32) {
      return false;
    }
    if (state_a.ndim() != 4 || state_a.shape(0) < 1 ||
        state_a.shape(1) != 48 || state_a.shape(2) != 128 ||
        state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7 || cin_a.shape(2) != 10240) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != 10240) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, 16, 128} ||
        pv_a.shape() != Shape{p_tot, 48, 128} ||
        pg_a.shape() != Shape{p_tot, 48} ||
        pb_a.shape() != Shape{p_tot, 48} ||
        proff_a.shape() != Shape{num_lanes + 1} ||
        pkeep_a.shape() != Shape{num_lanes}) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    auto *pipe = get_cached_gdn_verify_pipe(dev, "qwen4_gdn_replay_settle");
    if (!pipe || pipe->threadExecutionWidth() != 32) {
      return false;
    }
    const uint32_t v_splits =
        choose_gdn_v_splits(pipe->maxTotalThreadsPerThreadgroup(), true);
    if (v_splits == 0u) {
      return false;
    }

    const Shape state_shape = state_a.shape();
    const Shape conv_shape = cin_a.shape();
    std::vector<array> inputs{
        std::move(state_a), std::move(cin_a),  std::move(pqkv_a),
        std::move(pk_a),    std::move(pv_a),   std::move(pg_a),
        std::move(pb_a),    std::move(proff_a), std::move(pkeep_a),
    };
    auto prim =
        std::make_shared<Qwen4GdnReplaySettle>(stream, tiled_heads, v_splits);
    auto res = array::make_arrays(
        {state_shape, conv_shape},
        {mlx::core::float32, mlx::core::bfloat16}, prim, std::move(inputs));
    auto s_out = std::make_unique<array>(std::move(res[0]));
    auto c_out = std::make_unique<array>(std::move(res[1]));
    outputs[0] = reinterpret_cast<mlx_array *>(s_out.release());
    outputs[1] = reinterpret_cast<mlx_array *>(c_out.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN replay settle: " << e.what() << std::endl;
    return false;
  }
#else
  (void)state_in;
  (void)conv_in;
  (void)prev_qkv;
  (void)prev_k;
  (void)prev_v;
  (void)prev_g;
  (void)prev_beta;
  (void)prev_row_offsets;
  (void)prev_keep;
  (void)tiled_heads;
  return false;
#endif
}
