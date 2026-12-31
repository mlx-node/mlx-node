#include "mlx_common.h"
#include "mlx/fft.h"
#include "mlx/primitives.h"
#include "mlx_nocache_reader.h"
#include "mlx_portable_sdpa.h"
#include "mlx_sampling.h"
#include <limits>
#include <memory>
#include <mutex>

#ifdef MLX_NODE_CUDA_ENABLED
namespace mlx_node_internal {
std::optional<mlx::core::array> sample_logits_cuda(
    const mlx::core::array& logits,
    const mlx::core::array& key,
    const mlx::core::array* history_opt,
    int32_t eos_id,
    int32_t valid_vocab,
    float temperature,
    int32_t top_k,
    float top_p,
    float rep_penalty);

std::optional<mlx::core::array> sample_fish_logits_cuda(
    const mlx::core::array& logits,
    float u_normal,
    float temperature,
    float top_p,
    int32_t top_k,
    const mlx::core::array* ras_window_opt,
    bool use_ras,
    float u_high,
    float high_temp,
    float high_top_p,
    int32_t eos_index);

std::optional<mlx::core::array> sdpa_f32_causal_windowed_cuda(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    float scale,
    int32_t window_size);
}  // namespace mlx_node_internal
#endif

namespace {
mlx::core::array sample_probabilities_with_uniforms(
    const mlx::core::array& p, const mlx::core::array& uniforms) {
  using namespace mlx::core;
  auto valid = logical_and(isfinite(p), greater(p, array(0.0f)));
  auto logits = where(valid, log(p), array(-std::numeric_limits<float>::infinity()));
  auto token = astype(mlx_categorical_with_uniforms(logits, uniforms, -1), int32);
  return where(any(valid), token, array(-1, int32));
}

mlx::core::array sample_probabilities_batch_with_uniforms(
    const mlx::core::array& p, const mlx::core::array& uniforms) {
  using namespace mlx::core;
  auto valid = logical_and(isfinite(p), greater(p, array(0.0f)));
  auto logits = where(valid, log(p), array(-std::numeric_limits<float>::infinity()));
  auto token = astype(mlx_categorical_with_uniforms(logits, uniforms, -1), int32);
  return where(any(valid, -1, false), token, array(-1, int32));
}

mlx::core::array explicit_key(uint64_t seed) {
  const uint32_t key_words[] = {static_cast<uint32_t>(seed >> 32),
                                static_cast<uint32_t>(seed)};
  return mlx::core::array(key_words, {2}, mlx::core::uint32);
}

// block_softmax's width limit (softmax.cpp): the fused kernel reproduces that
// kernel's reduction order, so wider rows take the unfused ops.
constexpr int kFusedSampleMaxWidth = 4096;

#ifdef __APPLE__
constexpr int kFusedFishSampleMaxWidth = 4100;

const char* kSampleFishLogitsBody =
#include "metal/common/sample_fish_logits.metal.inc"
    ;

mlx::core::fast::CustomKernelFunction& sample_fish_logits_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_sample_fish_logits",
        /* input_names  */
        {"logits", "ras_window", "ras_len", "u_normal", "temperature", "top_p",
         "top_k", "u_high", "high_temp", "high_top_p", "eos_index"},
        /* output_names */ {"token"},
        /* source       */ kSampleFishLogitsBody,
        /* header       */ "",
        /* ensure_row_contiguous */ true,
        /* atomic_outputs        */ false);
  }
  return kernel.value();
}
#endif

const char* kSampleLogitsBody =
#include "metal/common/sample_logits.metal.inc"
    ;

const char* kSampleLogitsFullBody =
#include "metal/common/sample_logits_full.metal.inc"
    ;

mlx::core::fast::CustomKernelFunction& sample_logits_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_sample_logits",
        /* input_names  */ {"logits", "key", "temperature", "top_k"},
        /* output_names */ {"token"},
        /* source       */ kSampleLogitsBody,
        /* header       */ "",
        /* ensure_row_contiguous */ true,
        /* atomic_outputs        */ false);
  }
  return kernel.value();
}

mlx::core::fast::CustomKernelFunction& sample_logits_full_kernel() {
  static std::mutex mtx;
  static std::optional<mlx::core::fast::CustomKernelFunction> kernel;
  std::lock_guard<std::mutex> lock(mtx);
  if (!kernel.has_value()) {
    kernel = mlx::core::fast::metal_kernel(
        "mlx_node_sample_logits_full",
        /* input_names  */
        {"logits", "key", "history", "hist_len", "eos_id", "valid_vocab",
         "temperature", "top_k", "top_p", "rep_penalty"},
        /* output_names */ {"token"},
        /* source       */ kSampleLogitsFullBody,
        /* header       */ "",
        /* ensure_row_contiguous */ true,
        /* atomic_outputs        */ false);
  }
  return kernel.value();
}

mlx::core::array sample_logits_unfused(const mlx::core::array& logits,
                                       float temperature, int top_k,
                                       const mlx::core::array& key) {
  using namespace mlx::core;
  auto x = divide(astype(logits, float32), array(temperature, float32));
  const int width = x.shape(1);
  if (top_k > 0 && top_k < width) {
    auto kth = slice(sort(x, -1), {0, width - top_k}, {1, width - top_k + 1});
    x = where(greater_equal(x, kth), x,
              array(-std::numeric_limits<float>::infinity(), float32));
  }
  auto probabilities = reshape(softmax(x, -1), {width});
  auto token = sample_probabilities_with_uniforms(
      probabilities, random::uniform(probabilities.shape(), float32, key));
  return reshape(token, {1, 1});
}

mlx::core::array sample_talker_logits_unfused(
    const mlx::core::array& logits,
    const mlx::core::array& key,
    const mlx::core::array* history_opt,
    int32_t eos_id,
    int32_t valid_vocab,
    float temperature,
    int32_t top_k,
    float top_p,
    float rep_penalty) {
  using namespace mlx::core;
  const int width = logits.shape(1);
  auto x = astype(logits, float32);
  if (valid_vocab > 0) {
    auto idx = arange(0, width, int32);
    auto keep = logical_or(
        less(idx, array(valid_vocab, int32)),
        equal(idx, array(eos_id, int32)));
    x = where(reshape(keep, {1, width}), x,
              array(-std::numeric_limits<float>::infinity(), float32));
  }
  if (history_opt != nullptr && rep_penalty != 1.0f && history_opt->size() > 0) {
    auto flat_h = reshape(
        history_opt->dtype() == int32 ? *history_opt : astype(*history_opt, int32),
        {static_cast<ShapeElem>(history_opt->size())});
    auto valid_h = logical_and(
        greater_equal(flat_h, array(0, int32)),
        less(flat_h, array(width, int32)));
    auto clamped = where(valid_h, flat_h, array(width, int32));
    auto mult = ones({width + 1}, float32);
    mult = put_along_axis(
        mult, clamped, full(clamped.shape(), rep_penalty, float32), 0);
    mult = reshape(slice(mult, {0}, {width}), {1, width});
    x = where(less(x, array(0.0f, float32)), x * mult, x / mult);
  }
  if (temperature <= 1e-6f) {
    return astype(argmax(x, -1, true), int32);
  }
  x = divide(x, array(temperature, float32));
  if (top_k > 0 && top_k < width) {
    auto kth = slice(sort(x, -1), {0, width - top_k}, {1, width - top_k + 1});
    x = where(greater_equal(x, kth), x,
              array(-std::numeric_limits<float>::infinity(), float32));
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    auto probs = softmax(x, -1);
    auto sorted_idx = argsort(negative(probs), -1);
    auto sorted_probs = take_along_axis(probs, sorted_idx, -1);
    auto cumsum_probs = cumsum(sorted_probs, -1);
    auto prev_cumsum = subtract(cumsum_probs, sorted_probs);
    auto keep_sorted = less(prev_cumsum, array(top_p, float32));
    auto kept_probs = where(keep_sorted, sorted_probs, array(2.0f, float32));
    auto min_kept = min(kept_probs, -1, true);
    auto keep_mask = logical_and(
        greater(probs, array(0.0f, float32)),
        greater_equal(probs, subtract(min_kept, array(1e-10f, float32))));
    x = where(keep_mask, x,
              array(-std::numeric_limits<float>::infinity(), float32));
  }
  auto probabilities = reshape(softmax(x, -1), {width});
  auto token = sample_probabilities_with_uniforms(
      probabilities, random::uniform(probabilities.shape(), float32, key));
  return reshape(token, {1, 1});
}
}  // namespace

extern "C" {

mlx_array* mlx_array_categorical_uniforms_for_test(mlx_array* handle, mlx_array* uniforms,
                                                  int32_t axis) {
  if (!handle || !uniforms) return nullptr;
  try {
    auto result = mlx_categorical_with_uniforms(
        *reinterpret_cast<mlx::core::array*>(handle),
        *reinterpret_cast<mlx::core::array*>(uniforms), axis);
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
  } catch (...) { return nullptr; }
}

// Internal deterministic endpoint regression hook; not exposed by the binding.
mlx_array* mlx_array_sample_probabilities_uniforms_for_test(mlx_array* handle, mlx_array* uniforms) {
  if (!handle || !uniforms) return nullptr;
  try {
    auto result = sample_probabilities_with_uniforms(
        *reinterpret_cast<mlx::core::array*>(handle),
        *reinterpret_cast<mlx::core::array*>(uniforms));
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
  } catch (...) { return nullptr; }
}

// Explicit keys keep draft draws independent of MLX's global RNG. The whole
// probability-to-token graph stays on device; -1 reports an invalid mass after
// the caller evaluates the token. Passing the key as a compiled input avoids
// freezing randomness when MLX reuses the graph.
mlx_array* mlx_array_sample_probabilities(mlx_array* handle, uint64_t seed) {
  using namespace mlx::core;
  if (!handle) return nullptr;
  try {
    const auto& probabilities = *reinterpret_cast<array*>(handle);
    if (probabilities.ndim() != 1 || probabilities.dtype() != float32 ||
        probabilities.size() == 0 || probabilities.size() > INT32_MAX) return nullptr;
    static auto draw = mlx::core::compile([](const std::vector<array>& inputs) {
      const auto& p = inputs[0];
      return std::vector<array>{sample_probabilities_with_uniforms(
          p, mlx::core::random::uniform(p.shape(), float32, inputs[1]))};
    });
    const uint32_t key_words[] = {static_cast<uint32_t>(seed >> 32),
                                  static_cast<uint32_t>(seed)};
    array key(key_words, {2}, uint32);
    auto result = draw({probabilities, key});
    return reinterpret_cast<mlx_array*>(new array(std::move(result[0])));
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_probabilities", e.what());
    return nullptr;
  } catch (...) { return nullptr; }
}

// Batched explicit-key categorical draw over `[M, V]` float32 probability rows
// using `[M, 2]` uint32 MLX keys. Bit-for-bit identical per row to
// `mlx_array_sample_probabilities` with `keys[i]`; returns int32 `[M]` where
// `-1` reports no finite positive probability mass in that row.
// Compiled without `shapeless=true` because `RandomBits` bakes `{M, V}`.
mlx_array* mlx_array_sample_probabilities_batch(mlx_array* probs_handle,
                                                mlx_array* keys_handle) {
  using namespace mlx::core;
  if (!probs_handle || !keys_handle) return nullptr;
  try {
    const auto& probabilities = *reinterpret_cast<array*>(probs_handle);
    const auto& keys = *reinterpret_cast<array*>(keys_handle);
    if (probabilities.ndim() != 2 || probabilities.dtype() != float32 ||
        probabilities.shape(0) <= 0 || probabilities.shape(1) <= 0 ||
        probabilities.shape(1) > INT32_MAX) {
      return nullptr;
    }
    if (keys.ndim() != 2 || keys.dtype() != uint32 ||
        keys.shape(0) != probabilities.shape(0) || keys.shape(1) != 2) {
      return nullptr;
    }
    static auto draw_batch = mlx::core::compile([](const std::vector<array>& inputs) {
      const auto& p = inputs[0];
      const auto& k = inputs[1];
      auto bits = array(
          p.shape(),
          uint32,
          std::make_shared<RandomBits>(to_stream({}), p.shape(), 4),
          {k});
      auto upper = array(std::nextafter(1.0f, 0.0f), float32);
      auto maxval = array(std::numeric_limits<uint32_t>::max(), float32);
      auto uniforms = minimum(divide(bits, maxval), upper);
      return std::vector<array>{sample_probabilities_batch_with_uniforms(p, uniforms)};
    });
    auto result = draw_batch({probabilities, keys});
    return reinterpret_cast<mlx_array*>(new array(std::move(result[0])));
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_probabilities_batch", e.what());
    return nullptr;
  } catch (...) { return nullptr; }
}

// One keyed draw from a [1, V] logits row: divide by `temperature`, keep the
// values >= the top_k-th largest when 0 < top_k < V, softmax, then the draw
// of mlx_array_sample_probabilities with the same key. On Metal this is one
// kernel with the same bits as those ops. Returns an int32 [1, 1] token; -1
// reports no finite positive mass after evaluation.
mlx_array* mlx_array_sample_logits(mlx_array* handle, float temperature,
                                   int32_t top_k, uint64_t seed) {
  using namespace mlx::core;
  if (!handle) return nullptr;
  try {
    const auto& logits = *reinterpret_cast<array*>(handle);
    if (logits.ndim() != 2 || logits.shape(0) != 1 || logits.shape(1) == 0 ||
        !issubdtype(logits.dtype(), floating) || !(temperature > 0.0f) ||
        !std::isfinite(temperature)) {
      return nullptr;
    }
    const int width = logits.shape(1);
    const auto dtype = logits.dtype();
    const auto key = explicit_key(seed);
#ifdef MLX_NODE_CUDA_ENABLED
    if (width <= kFusedSampleMaxWidth && temperature > 1e-6f &&
        (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
        default_device().type == Device::gpu) {
      if (auto out = mlx_node_internal::sample_logits_cuda(
              logits, key, nullptr, -1, 0, temperature, top_k, 1.0f, 1.0f)) {
        return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
      }
    }
#endif
    if (width <= kFusedSampleMaxWidth &&
        (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
        metal::is_available() && default_device().type == Device::gpu) {
      const int threads = 32 * ((width + 127) / 128);
      auto outs = sample_logits_kernel()(
          {logits, key, array(temperature, float32), array(top_k, int32)},
          /* output_shapes */ {Shape{1, 1}},
          /* output_dtypes */ {int32},
          /* grid        */ {threads, 1, 1},
          /* threadgroup */ {threads, 1, 1},
          /* template_args */ {{"T", dtype}, {"V", width}},
          /* init_value */ std::nullopt,
          /* verbose */ false, default_stream(Device::gpu));
      return reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    }
    auto token = sample_logits_unfused(logits, temperature, top_k, key);
    return reinterpret_cast<mlx_array*>(new array(std::move(token)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_logits", e.what());
    return nullptr;
  } catch (...) { return nullptr; }
}

// Compile-safe keyed draw from a [1, V] logits row with explicit [2] uint32 key
// array (never bakes a host u64 seed into a compiled tape), greedy fast path
// without F32 upcast, and in-threadgroup top-p nucleus filtering on Metal.
mlx_array* mlx_array_sample_logits_with_key(mlx_array* handle,
                                            mlx_array* key_handle,
                                            float temperature,
                                            int32_t top_k,
                                            float top_p) {
  using namespace mlx::core;
  if (!handle) return nullptr;
  try {
    const auto& logits = *reinterpret_cast<array*>(handle);
    if (logits.ndim() != 2 || logits.shape(0) != 1 || logits.shape(1) == 0 ||
        !issubdtype(logits.dtype(), floating) ||
        !std::isfinite(temperature) || temperature < 0.0f ||
        std::isnan(top_p)) {
      return nullptr;
    }
    if (temperature <= 1e-6f) {
      // Greedy argmax directly in native logits dtype (no F32 upcast).
      auto token = astype(argmax(logits, -1, true), int32);
      return reinterpret_cast<mlx_array*>(new array(std::move(token)));
    }
    if (!key_handle) return nullptr;
    const auto& key_in = *reinterpret_cast<array*>(key_handle);
    if (key_in.dtype() != uint32 || key_in.size() != 2) {
      return nullptr;
    }
    auto key = key_in.ndim() == 1 ? key_in : reshape(key_in, {2});
    const int width = logits.shape(1);
    const auto dtype = logits.dtype();
#ifdef MLX_NODE_CUDA_ENABLED
    if (width <= kFusedSampleMaxWidth &&
        (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
        default_device().type == Device::gpu) {
      if (auto out = mlx_node_internal::sample_logits_cuda(
              logits, key, nullptr, -1, 0, temperature, top_k, top_p, 1.0f)) {
        return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
      }
    }
#endif
    const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
    if (!use_top_p) {
      if (width <= kFusedSampleMaxWidth &&
          (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
          metal::is_available() && default_device().type == Device::gpu) {
        const int threads = 32 * ((width + 127) / 128);
        auto outs = sample_logits_kernel()(
            {logits, key, array(temperature, float32), array(top_k, int32)},
            {Shape{1, 1}}, {int32}, {threads, 1, 1}, {threads, 1, 1},
            {{"T", dtype}, {"V", width}}, std::nullopt, false,
            default_stream(Device::gpu));
        return reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      }
      auto token = sample_logits_unfused(logits, temperature, top_k, key);
      return reinterpret_cast<mlx_array*>(new array(std::move(token)));
    }
    if (width <= kFusedSampleMaxWidth &&
        (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
        metal::is_available() && default_device().type == Device::gpu) {
      const int threads = 32 * ((width + 127) / 128);
      const int32_t zero_val = 0;
      array dummy_hist(&zero_val, {1}, int32);
      auto outs = sample_logits_full_kernel()(
          {logits, key, dummy_hist, array(0, int32), array(-1, int32),
           array(0, int32), array(temperature, float32), array(top_k, int32),
           array(top_p, float32), array(1.0f, float32)},
          {Shape{1, 1}}, {int32}, {threads, 1, 1}, {threads, 1, 1},
          {{"T", dtype}, {"V", width}, {"HAS_HISTORY", false}}, std::nullopt,
          false, default_stream(Device::gpu));
      return reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    }
    auto token = sample_talker_logits_unfused(
        logits, key, nullptr, -1, 0, temperature, top_k, top_p, 1.0f);
    return reinterpret_cast<mlx_array*>(new array(std::move(token)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_logits_with_key", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

// Single-dispatch talker sampler: control-code masking + repetition penalty +
// greedy / temperature + top_k + top_p + Threefry2x32 Gumbel-max draw.
mlx_array* mlx_array_sample_talker_logits(mlx_array* logits_handle,
                                          mlx_array* key_handle,
                                          mlx_array* history_handle,
                                          int32_t eos_id,
                                          int32_t valid_vocab,
                                          float temperature,
                                          int32_t top_k,
                                          float top_p,
                                          float rep_penalty) {
  using namespace mlx::core;
  if (!logits_handle) return nullptr;
  try {
    const auto& logits = *reinterpret_cast<array*>(logits_handle);
    if (logits.ndim() != 2 || logits.shape(0) != 1 || logits.shape(1) == 0 ||
        !issubdtype(logits.dtype(), floating) ||
        !std::isfinite(temperature) || temperature < 0.0f ||
        std::isnan(top_p) || !std::isfinite(rep_penalty) ||
        !(rep_penalty > 0.0f)) {
      return nullptr;
    }
    array key = [&]() -> array {
      if (key_handle) {
        const auto& k = *reinterpret_cast<array*>(key_handle);
        if (k.dtype() != uint32 || k.size() != 2) {
          throw std::invalid_argument("key must be uint32 with 2 elements");
        }
        return k.ndim() == 1 ? k : reshape(k, {2});
      }
      if (temperature <= 1e-6f) {
        const uint32_t zero_words[2] = {0u, 0u};
        return array(zero_words, {2}, uint32);
      }
      throw std::invalid_argument("key required for non-greedy sampling");
    }();
    const array* history_ptr =
        history_handle ? reinterpret_cast<const array*>(history_handle) : nullptr;
    if (history_ptr && !issubdtype(history_ptr->dtype(), integer)) {
      return nullptr;
    }
    const int width = logits.shape(1);
    const auto dtype = logits.dtype();
#ifdef MLX_NODE_CUDA_ENABLED
    if (width <= kFusedSampleMaxWidth &&
        (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
        default_device().type == Device::gpu) {
      if (auto out = mlx_node_internal::sample_logits_cuda(
              logits, key, history_ptr, eos_id, valid_vocab, temperature, top_k,
              top_p, rep_penalty)) {
        return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
      }
    }
#endif
    if (width <= kFusedSampleMaxWidth &&
        (dtype == float32 || dtype == bfloat16 || dtype == float16) &&
        metal::is_available() && default_device().type == Device::gpu) {
      const bool has_history = history_ptr != nullptr &&
          history_ptr->size() > 0 && rep_penalty != 1.0f;
      const int32_t zero_val = 0;
      array hist_arr = has_history
          ? (history_ptr->dtype() == int32 ? *history_ptr
                                           : astype(*history_ptr, int32))
          : array(&zero_val, {1}, int32);
      const int32_t hist_len = has_history
          ? static_cast<int32_t>(history_ptr->size())
          : 0;
      const int threads = 32 * ((width + 127) / 128);
      auto outs = sample_logits_full_kernel()(
          {logits, key, hist_arr, array(hist_len, int32),
           array(eos_id, int32), array(valid_vocab, int32),
           array(temperature, float32), array(top_k, int32),
           array(top_p, float32), array(rep_penalty, float32)},
          {Shape{1, 1}}, {int32}, {threads, 1, 1}, {threads, 1, 1},
          {{"T", dtype}, {"V", width}, {"HAS_HISTORY", has_history}},
          std::nullopt, false, default_stream(Device::gpu));
      return reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    }
    auto token = sample_talker_logits_unfused(
        logits, key, history_ptr, eos_id, valid_vocab, temperature, top_k,
        top_p, rep_penalty);
    return reinterpret_cast<mlx_array*>(new array(std::move(token)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_talker_logits", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

// Single-dispatch Fish S2-Pro sampler with optional inline RAS fallback on
// Metal / CUDA (`V <= 4100`). Returns false on unsupported backend / contract
// miss so callers fall back cleanly to the pure-MLX implementation.
bool mlx_sample_fish_logits(mlx_array* logits_handle,
                            float u_normal,
                            float temperature,
                            float top_p,
                            int32_t top_k,
                            mlx_array* ras_window_handle,
                            bool use_ras,
                            float u_high,
                            float high_temp,
                            float high_top_p,
                            int32_t eos_index,
                            mlx_array** out_token) {
  if (out_token) *out_token = nullptr;
#ifdef __APPLE__
  using namespace mlx::core;
  if (!logits_handle || !out_token) {
    return false;
  }
  try {
    if (!metal::is_available() || default_device().type != Device::gpu) {
      return false;
    }
    const auto& logits_in = *reinterpret_cast<array*>(logits_handle);
    int width = 0;
    if (logits_in.ndim() == 1) {
      width = logits_in.shape(0);
    } else if (logits_in.ndim() == 2 && logits_in.shape(0) == 1) {
      width = logits_in.shape(1);
    } else {
      return false;
    }
    if (width <= 0 || width > kFusedFishSampleMaxWidth) {
      return false;
    }
    const auto dtype = logits_in.dtype();
    if (dtype != float32 && dtype != bfloat16 && dtype != float16) {
      return false;
    }
    if (!std::isfinite(temperature) || temperature < 0.0f ||
        !std::isfinite(u_normal) || u_normal < 0.0f || u_normal >= 1.0f ||
        std::isnan(top_p)) {
      return false;
    }
    if (use_ras) {
      if (!std::isfinite(high_temp) || high_temp < 0.0f ||
          !std::isfinite(u_high) || u_high < 0.0f || u_high >= 1.0f ||
          std::isnan(high_top_p)) {
        return false;
      }
    }

    const int32_t dummy_win_val = -1;
    array ras_win(&dummy_win_val, {1}, int32);
    int32_t ras_len = 0;
    bool eff_use_ras = false;
    if (use_ras && ras_window_handle != nullptr) {
      const auto& rw = *reinterpret_cast<array*>(ras_window_handle);
      if (!issubdtype(rw.dtype(), integer)) {
        return false;
      }
      const size_t sz = rw.size();
      if (sz > 16) {
        return false;
      }
      if (sz > 0) {
        array rw_i32 = (rw.dtype() == int32) ? rw : astype(rw, int32);
        ras_win = (rw_i32.ndim() == 1)
            ? std::move(rw_i32)
            : reshape(rw_i32, {static_cast<ShapeElem>(sz)});
        ras_len = static_cast<int32_t>(sz);
        eff_use_ras = true;
      }
    }

    array logits_2d = (logits_in.ndim() == 2)
        ? logits_in
        : reshape(logits_in, {1, static_cast<ShapeElem>(width)});
    // N_READS = 8 -> 256 elements per 32-thread simdgroup; V <= 4100 -> TG <= 544 <= 1024.
    const int threads = 32 * ((width + 255) / 256);
    auto outs = sample_fish_logits_kernel()(
        {logits_2d, ras_win, array(ras_len, int32), array(u_normal, float32),
         array(temperature, float32), array(top_p, float32),
         array(top_k, int32), array(u_high, float32),
         array(high_temp, float32), array(high_top_p, float32),
         array(eos_index, int32)},
        /* output_shapes */ {Shape{1, 1}},
        /* output_dtypes */ {int32},
        /* grid        */ {threads, 1, 1},
        /* threadgroup */ {threads, 1, 1},
        /* template_args */ {{"T", dtype}, {"V", width}, {"USE_RAS", eff_use_ras}},
        /* init_value */ std::nullopt,
        /* verbose */ false, default_stream(Device::gpu));
    *out_token = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_fish_logits", e.what());
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  using namespace mlx::core;
  if (!logits_handle || !out_token) {
    return false;
  }
  try {
    const auto& logits_in = *reinterpret_cast<array*>(logits_handle);
    const array* ras_window_ptr = ras_window_handle
        ? reinterpret_cast<const array*>(ras_window_handle)
        : nullptr;
    if (auto out = mlx_node_internal::sample_fish_logits_cuda(
            logits_in, u_normal, temperature, top_p, top_k, ras_window_ptr,
            use_ras, u_high, high_temp, high_top_p, eos_index)) {
      *out_token = reinterpret_cast<mlx_array*>(new array(std::move(*out)));
      return true;
    }
    return false;
  } catch (const std::exception& e) {
    mlx_trace_native_error("sample_fish_logits", e.what());
    return false;
  } catch (...) {
    return false;
  }
#else
  (void)logits_handle;
  (void)u_normal;
  (void)temperature;
  (void)top_p;
  (void)top_k;
  (void)ras_window_handle;
  (void)use_ras;
  (void)u_high;
  (void)high_temp;
  (void)high_top_p;
  (void)eos_index;
  return false;
#endif
}

mlx_array* mlx_array_transpose(mlx_array* handle,
                               const int32_t* axes,
                               size_t axes_len) {
  if (!handle || (axes_len > 0 && !axes)) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    std::vector<int> perm;
    if (axes && axes_len > 0) {
      perm = make_axes(axes, axes_len);
    }
    // When no axes provided, transpose should reverse all dimensions
    array result = perm.empty() ? transpose(*arr) : transpose(*arr, perm);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_transpose", e.what());
    std::cerr << "[MLX] mlx_array_transpose: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_transpose", "unknown exception");
    std::cerr << "[MLX] mlx_array_transpose: unknown exception" << std::endl;
    return nullptr;
  }
}

bool mlx_array_is_available(mlx_array* handle) {
  const auto* arr = reinterpret_cast<const array*>(handle);
  return arr && arr->is_available();
}

void mlx_array_eval(mlx_array* handle) {
  try {
    auto arr = reinterpret_cast<array*>(handle);
    if (arr) {
      CudaGraphsEvalReadLock graphs_eval_lock;
      arr->eval();
    }
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_eval", e.what());
  } catch (...) {
    mlx_trace_native_error("array_eval", "unknown exception");
  }
}

void mlx_async_eval(mlx_array** handles, size_t count) {
  try {
    CudaGraphsEvalReadLock graphs_eval_lock;
    std::vector<array> arrays;
    arrays.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (handles[i]) {
        arrays.push_back(*reinterpret_cast<array*>(handles[i]));
      }
    }
    mlx::core::async_eval(std::move(arrays));
  } catch (const std::exception& e) {
    mlx_trace_native_error("async_eval", e.what());
  } catch (...) {
    mlx_trace_native_error("async_eval", "unknown exception");
  }
}

namespace {

void mlx_copy_error(char* error_out,
                    size_t error_capacity,
                    const char* detail) {
  if (!error_out || error_capacity == 0) {
    return;
  }
  const char* message = detail ? detail : "unknown exception";
  const size_t length = std::min(std::strlen(message), error_capacity - 1);
  std::memcpy(error_out, message, length);
  error_out[length] = '\0';
}

}  // namespace

// Asynchronous eval with caller-owned error buffer so C++ exceptions from
// scheduling/submission propagate back to Rust instead of being dropped.
bool mlx_async_eval_with_error(mlx_array** handles,
                               size_t count,
                               char* error_out,
                               size_t error_capacity) {
  if (error_out && error_capacity > 0) {
    error_out[0] = '\0';
  }
  if (!handles || count == 0) {
    return true;
  }
  try {
    mlx_node::CudaGraphsEvalReadLock graphs_eval_lock;
    mlx_throw_test_native_failure();
    std::vector<array> arrays;
    arrays.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (handles[i]) {
        arrays.push_back(*reinterpret_cast<array*>(handles[i]));
      }
    }
    if (arrays.empty()) {
      return true;
    }
    mlx::core::async_eval(std::move(arrays));
    return true;
  } catch (const std::exception& e) {
    mlx_copy_error(error_out, error_capacity, e.what());
    mlx_trace_native_error("async_eval", e.what());
    return false;
  } catch (...) {
    mlx_copy_error(error_out, error_capacity, "unknown C++ exception");
    mlx_trace_native_error("async_eval", "unknown C++ exception");
    return false;
  }
}

// Synchronous eval — matches Python's mx.eval(arrays).
// Unlike async_eval, this blocks until all arrays are materialized. The
// caller-owned error buffer carries the native exception across the C ABI so
// Rust can report it through the configured tracing subscriber.
bool mlx_eval_with_error(mlx_array** handles,
                         size_t count,
                         char* error_out,
                         size_t error_capacity) {
  if (error_out && error_capacity > 0) {
    error_out[0] = '\0';
  }
  try {
    CudaGraphsEvalReadLock graphs_eval_lock;
    std::vector<array> arrays;
    arrays.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (handles[i]) {
        arrays.push_back(*reinterpret_cast<array*>(handles[i]));
      }
    }
    mlx_throw_test_native_failure();
    mlx::core::eval(std::move(arrays));
    return true;
  } catch (const std::exception& e) {
    mlx_copy_error(error_out, error_capacity, e.what());
    mlx_trace_native_error("eval", e.what());
    return false;
  } catch (...) {
    mlx_copy_error(error_out, error_capacity, "unknown exception");
    mlx_trace_native_error("eval", "unknown exception");
    return false;
  }
}

size_t mlx_take_native_error(char* out, size_t capacity) {
  auto& slot = mlx_native_error_slot();
  const size_t length = slot.size();
  mlx_copy_error(out, capacity, slot.c_str());
  slot.clear();
  return length;
}

// TEST-ONLY: no production caller.
void mlx_test_fail_next_native_call(const char* text) {
  mlx_test_native_failure() = text ? text : "";
}

// Compatibility wrapper for existing native callers that do not need the
// exception detail.
bool mlx_eval(mlx_array** handles, size_t count) {
  return mlx_eval_with_error(handles, count, nullptr, 0);
}

size_t mlx_array_size(mlx_array* handle) {
  if (!handle) return 0;
  auto arr = reinterpret_cast<array*>(handle);
  return arr->size();
}

size_t mlx_array_ndim(mlx_array* handle) {
  if (!handle) return 0;
  auto arr = reinterpret_cast<array*>(handle);
  return arr->ndim();
}

void mlx_array_shape(mlx_array* handle, int64_t* out) {
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr || !out) {
    return;
  }
  const Shape& shape = arr->shape();
  for (size_t i = 0; i < shape.size(); ++i) {
    out[i] = shape[i];
  }
}

int64_t mlx_array_shape_at(mlx_array* handle, size_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return -1;
  }
  const Shape& shape = arr->shape();
  if (axis >= shape.size()) {
    return -1;
  }
  return shape[axis];
}

} // extern "C" — temporarily close for C++ template

// Read a scalar element from an evaluated array at the given index, casting to
// the requested output type entirely on CPU.  Never creates a GPU astype+eval
// -- that was the root cause of a 4.4 ms per-step stall in decode loops.
//
// PRECONDITION (enforced by ensure_readable below): the array must be
// materialized before its buffer is dereferenced. Callers used to rely on
// the Rust side having eval'd the array, but several decode loops read a
// token that was only ASYNC-eval'd one step earlier. `data<T>()` does NOT
// wait on the array's completion event, so when the GPU hadn't finished
// the forward yet the read returned stale recycled-buffer bytes — observed
// as nondeterministic garbage token ids (e.g. lfm2 sampling reserved
// vocab ids 45/125 at the thinking-budget force boundary, where the forced
// </think> path skips the next sample/eval that normally hides the race).
namespace {
// Make `arr` safe to read host-side: full eval when unscheduled, event
// wait when scheduled (mirrors mlx::core::array::item<T>()). Cheap no-op
// for already-available arrays. Returns false if evaluation threw.
bool ensure_readable(array& arr, const char* context) {
  try {
    mlx_throw_test_native_failure();
    if (!arr.is_available()) {
      CudaGraphsEvalReadLock graphs_eval_lock;
      arr.eval();
    }
    return true;
  } catch (const std::exception& e) {
    mlx_record_native_error(context, e.what());
    return false;
  } catch (...) {
    mlx_record_native_error(context, "unknown exception");
    return false;
  }
}

template <typename Out>
Out read_scalar(const array& arr, size_t index) {
  CudaGraphsEvalReadLock graphs_eval_lock;
  // Host-side reads require materialized data. On the CUDA backend data() on an
  // unevaluated array returns a null/device-only buffer and segfaults in
  // Buffer::raw_ptr(), so force materialization first. The eval adds no
  // astype/GPU op (unlike the stall noted above) and is a no-op when the array
  // is already materialized. On Apple/Metal every caller already evals its
  // sampled-token array upstream, so this is compiled out there to keep the
  // prior eval-free host read byte-for-byte identical.
#if !defined(__APPLE__)
  const_cast<array&>(arr).eval();
#endif
  switch (arr.dtype()) {
    case mlx::core::bool_:    return static_cast<Out>(arr.data<bool>()[index]);
    case mlx::core::uint8:    return static_cast<Out>(arr.data<uint8_t>()[index]);
    case mlx::core::uint16:   return static_cast<Out>(arr.data<uint16_t>()[index]);
    case mlx::core::uint32:   return static_cast<Out>(arr.data<uint32_t>()[index]);
    case mlx::core::int8:     return static_cast<Out>(arr.data<int8_t>()[index]);
    case mlx::core::int16:    return static_cast<Out>(arr.data<int16_t>()[index]);
    case mlx::core::int32:    return static_cast<Out>(arr.data<int32_t>()[index]);
    case mlx::core::int64:    return static_cast<Out>(arr.data<int64_t>()[index]);
    case mlx::core::uint64:   return static_cast<Out>(arr.data<uint64_t>()[index]);
    case mlx::core::float16:
      return static_cast<Out>(static_cast<float>(arr.data<mlx::core::float16_t>()[index]));
    case mlx::core::bfloat16:
      return static_cast<Out>(static_cast<float>(arr.data<mlx::core::bfloat16_t>()[index]));
    case mlx::core::float32:  return static_cast<Out>(arr.data<float>()[index]);
    default:                  return Out{};
  }
}
} // namespace

extern "C" {

// Two passes over the existing shared allocation preserve the draft sampler's
// sequential f64 inverse-CDF arithmetic without copying a vocabulary row into
// a host vector. Keep validation before the Rust RNG draw. Non-Apple callers
// use the existing extraction path instead of dereferencing device memory.
bool mlx_array_positive_probability_mass(mlx_array* handle, double* out) {
#if defined(__APPLE__)
  if (!handle || !out) return false;
  try {
    auto& arr = *reinterpret_cast<array*>(handle);
    if (arr.ndim() != 1 || arr.dtype() != mlx::core::float32 ||
        arr.size() > INT32_MAX || !ensure_readable(arr, "probability_mass")) return false;
    const float* data = arr.data<float>();
    const auto stride = arr.strides()[0];
    double total = 0.0;
    for (size_t i = 0; i < arr.size(); ++i) {
      const float p = data[i * stride];
      if (std::isfinite(p) && p > 0.0f) total += static_cast<double>(p);
    }
    if (!std::isfinite(total) || total <= 0.0) return false;
    *out = total;
    return true;
  } catch (...) { return false; }
#else
  return false;
#endif
}

bool mlx_array_probability_index(mlx_array* handle, double threshold, int32_t* out) {
#if defined(__APPLE__)
  if (!handle || !out || !std::isfinite(threshold) || threshold < 0.0) return false;
  try {
    auto& arr = *reinterpret_cast<array*>(handle);
    if (arr.ndim() != 1 || arr.dtype() != mlx::core::float32 ||
        arr.size() > INT32_MAX || !ensure_readable(arr, "probability_index")) return false;
    const float* data = arr.data<float>();
    const auto stride = arr.strides()[0];
    double cumulative = 0.0;
    int32_t last = -1;
    for (size_t i = 0; i < arr.size(); ++i) {
      const float p = data[i * stride];
      if (!std::isfinite(p) || p <= 0.0f) continue;
      cumulative += static_cast<double>(p);
      last = static_cast<int32_t>(i);
      if (threshold < cumulative) { *out = last; return true; }
    }
    // Preserve the original last-positive fallback at a rounded upper edge.
    if (last < 0) return false;
    *out = last;
    return true;
  } catch (...) { return false; }
#else
  return false;
#endif
}

bool mlx_array_item_at_float32(mlx_array* handle, size_t index, float* out) {
  mlx_native_error_slot().clear();
  if (!handle || !out) return false;
  auto arr = reinterpret_cast<array*>(handle);
  if (index >= arr->size()) return false;
  CudaGraphsEvalReadLock graphs_eval_lock;
  if (!ensure_readable(*arr, "array_item_at_float32")) return false;
  *out = read_scalar<float>(*arr, index);
  return true;
}

bool mlx_array_item_at_int32(mlx_array* handle, size_t index, int32_t* out) {
  mlx_native_error_slot().clear();
  if (!handle || !out) return false;
  auto arr = reinterpret_cast<array*>(handle);
  if (index >= arr->size()) return false;
  CudaGraphsEvalReadLock graphs_eval_lock;
  if (!ensure_readable(*arr, "array_item_at_int32")) return false;
  *out = read_scalar<int32_t>(*arr, index);
  return true;
}

bool mlx_array_item_at_uint32(mlx_array* handle, size_t index, uint32_t* out) {
  mlx_native_error_slot().clear();
  if (!handle || !out) return false;
  auto arr = reinterpret_cast<array*>(handle);
  if (index >= arr->size()) return false;
  CudaGraphsEvalReadLock graphs_eval_lock;
  if (!ensure_readable(*arr, "array_item_at_uint32")) return false;
  *out = read_scalar<uint32_t>(*arr, index);
  return true;
}

int32_t mlx_array_dtype(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return -1;
  }
  return from_mlx_dtype(arr->dtype());
}

bool mlx_array_to_float32(mlx_array* handle, float* out, size_t len) {
  if (!out) {
    return false;
  }
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return false;
  }
  return copy_to_buffer(*arr, out, len);
}

bool mlx_array_to_int32(mlx_array* handle, int32_t* out, size_t len) {
  if (!out) {
    return false;
  }
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return false;
  }
  return copy_to_buffer(*arr, out, len);
}

bool mlx_array_to_uint32(mlx_array* handle, uint32_t* out, size_t len) {
  if (!out) {
    return false;
  }
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return false;
  }
  return copy_to_buffer(*arr, out, len);
}

// Extract raw uint16 values from bf16/f16 arrays without f32 conversion.
// The array must already be bfloat16 or float16 dtype — no type casting is done.
bool mlx_array_to_uint16(mlx_array* handle, uint16_t* out, size_t len) {
  if (!out) {
    return false;
  }
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return false;
  }
  try {
    auto dtype = arr->dtype();
    if (dtype != mlx::core::bfloat16 && dtype != mlx::core::float16) {
      std::cerr << "[MLX] mlx_array_to_uint16: unsupported dtype " << dtype << std::endl;
      return false;
    }

    if (static_cast<size_t>(arr->size()) != len) {
      std::cerr << "[MLX] mlx_array_to_uint16: size mismatch " << arr->size() << " vs " << len << std::endl;
      return false;
    }

    if (len == 0) {
      return true;
    }

    CudaGraphsEvalReadLock graphs_eval_lock;
    if (!arr->is_available()) {
      arr->eval();
    }

#ifdef MLX_NODE_CUDA_ENABLED
    {
      array host = *arr;
      if (!host.flags().row_contiguous) {
        host = mlx::core::contiguous(host);
        host.eval();
      }
      if (mlx_node::mlx_cuda_copy_device_array_to_host(
              host, out, len * sizeof(uint16_t))) {
        return true;
      }
    }
#endif

    // Fast path: already evaluated and row-contiguous. Check after eval()
    // because unscheduled arrays default flags to row_contiguous=true until
    // their primitive runs. Avoids constructing and evaluating a CPU
    // flatten() graph node per BF16/F16 tensor (e.g. 61-73 tensors per Qwen4
    // prefix state serialization).
    if (arr->flags().row_contiguous) {
      if (dtype == mlx::core::bfloat16) {
        const auto* data = arr->data<mlx::core::bfloat16_t>();
        std::memcpy(out, data, len * sizeof(uint16_t));
      } else {
        const auto* data = arr->data<mlx::core::float16_t>();
        std::memcpy(out, data, len * sizeof(uint16_t));
      }
      return true;
    }

    // Non-contiguous fallback: flatten on the CPU device. flatten() otherwise
    // inherits the ambient default device; if that is the GPU, a single tensor
    // larger than the GPU per-buffer cap — e.g. gemma4's
    // embed_tokens_per_layer.weight (~4.7 GB) — is migrated into one Metal
    // buffer and trips metal::malloc on memory-constrained GPUs. Host RAM has
    // no per-buffer cap, so pin the read to CPU.
    auto flat = flatten(*arr, mlx::core::Device::cpu);
    flat.eval();

    if (dtype == mlx::core::bfloat16) {
      const auto* data = flat.data<mlx::core::bfloat16_t>();
      std::memcpy(out, data, len * sizeof(uint16_t));
    } else {
      const auto* data = flat.data<mlx::core::float16_t>();
      std::memcpy(out, data, len * sizeof(uint16_t));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_to_uint16: " << e.what() << std::endl;
    return false;
  }
}

// Read a raw byte range straight from a safetensors file into a host buffer,
// bypassing MLX entirely. Used by the convert serializer for tensors whose
// on-disk bytes are a verified unmodified passthrough of a source tensor (e.g.
// gemma4's ~4.7 GB `embed_tokens_per_layer.weight`). Routing such a tensor
// through any whole-tensor `array::eval()` allocates one Metal buffer that
// trips the GPU per-buffer cap (3.5 GB on memory-constrained runners),
// regardless of stream/device. A plain host file read has no per-buffer cap.
//
// `file_offset` is the ABSOLUTE byte offset of the tensor's data within the
// file (i.e. `8 + header_len + data_offsets[begin]`); the caller computes it
// from the parsed safetensors header. `out_len` must equal the tensor's byte
// length; the read is performed in bounded chunks so no single read call sizes
// to the full tensor. Returns false on any I/O error, short read, or if the
// file is smaller than `file_offset + out_len`.
bool mlx_safetensor_read_raw(const char* file_path,
                             uint64_t file_offset,
                             uint8_t* out,
                             size_t out_len) {
  if (!file_path || !out) {
    return false;
  }
  if (mlx_node::should_use_nocache_reader(file_path, 0)) {
    return mlx_node::nocache_read_raw_range(file_path, file_offset, out, out_len);
  }
  try {
    std::ifstream file(file_path, std::ios::binary);
    if (!file) {
      std::cerr << "[MLX] mlx_safetensor_read_raw: cannot open " << file_path << std::endl;
      return false;
    }

    // Bound the read against the real file size so a bad offset/length can
    // never over-read or silently return uninitialized bytes.
    file.seekg(0, std::ios::end);
    const std::streamoff file_size = file.tellg();
    if (file_size < 0) {
      std::cerr << "[MLX] mlx_safetensor_read_raw: tellg failed for " << file_path << std::endl;
      return false;
    }
    const uint64_t end = file_offset + static_cast<uint64_t>(out_len);
    if (end < file_offset /* overflow */ || end > static_cast<uint64_t>(file_size)) {
      std::cerr << "[MLX] mlx_safetensor_read_raw: range [" << file_offset << ", " << end
                << ") exceeds file size " << file_size << " for " << file_path << std::endl;
      return false;
    }

    file.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);
    if (!file) {
      std::cerr << "[MLX] mlx_safetensor_read_raw: seek failed for " << file_path << std::endl;
      return false;
    }

    constexpr size_t kChunk = static_cast<size_t>(256) << 20;  // 256 MiB
    size_t remaining = out_len;
    uint8_t* cursor = out;
    while (remaining > 0) {
      const size_t this_read = remaining < kChunk ? remaining : kChunk;
      file.read(reinterpret_cast<char*>(cursor), static_cast<std::streamsize>(this_read));
      if (static_cast<size_t>(file.gcount()) != this_read) {
        std::cerr << "[MLX] mlx_safetensor_read_raw: short read on " << file_path << std::endl;
        return false;
      }
      cursor += this_read;
      remaining -= this_read;
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_safetensor_read_raw: " << e.what() << std::endl;
    return false;
  }
}

void mlx_array_delete(mlx_array* arr) {
  try {
    delete reinterpret_cast<array*>(arr);
  } catch (const std::exception& e) {
    // Log but don't propagate - destructor exceptions are fatal to Rust FFI
    std::cerr << "[MLX] Exception during array delete: " << e.what() << std::endl;
  } catch (...) {
    // Catch all other exceptions to prevent propagation to Rust
    std::cerr << "[MLX] Unknown exception during array delete" << std::endl;
  }
}

// Random number generation functions
mlx_array* mlx_array_random_uniform(const int64_t* shape,
                                    size_t ndim,
                                    float low,
                                    float high,
                                    int32_t dtype) {
  Shape target_shape = make_shape(shape, ndim);
  array arr =
      mlx::core::random::uniform(low, high, target_shape, to_mlx_dtype(dtype));
  return reinterpret_cast<mlx_array*>(new array(std::move(arr)));
}

mlx_array* mlx_array_random_normal(const int64_t* shape,
                                   size_t ndim,
                                   float mean,
                                   float std,
                                   int32_t dtype) {
  Shape target_shape = make_shape(shape, ndim);
  array arr =
      mlx::core::random::normal(target_shape, to_mlx_dtype(dtype), mean, std);
  return reinterpret_cast<mlx_array*>(new array(std::move(arr)));
}

mlx_array* mlx_array_random_normal_seeded(const int64_t* shape,
                                          size_t ndim,
                                          float mean,
                                          float std,
                                          int32_t dtype,
                                          uint64_t seed) {
  Shape target_shape = make_shape(shape, ndim);
  array key = mlx::core::random::key(seed);
  array arr = mlx::core::random::normal(
      target_shape, to_mlx_dtype(dtype), mean, std, key);
  return reinterpret_cast<mlx_array*>(new array(std::move(arr)));
}

mlx_array* mlx_array_randint(const int64_t* shape,
                             size_t ndim,
                             int32_t low,
                             int32_t high) {
  Shape target_shape = make_shape(shape, ndim);
  array arr = mlx::core::random::randint(low, high, target_shape);
  return reinterpret_cast<mlx_array*>(new array(std::move(arr)));
}

mlx_array* mlx_array_categorical(mlx_array* logits_handle, int32_t axis) {
  if (!logits_handle) return nullptr;
  try {
    auto logits_arr = reinterpret_cast<array*>(logits_handle);
    array result = mlx_categorical(*logits_arr, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception&) {
    return nullptr;
  }
}

// Comparison operations
mlx_array* mlx_array_equal(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::equal(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_not_equal(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::not_equal(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_less(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::less(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_less_equal(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::less_equal(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_greater(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::greater(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_greater_equal(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::greater_equal(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Logical operations
mlx_array* mlx_array_logical_and(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::logical_and(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_logical_or(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::logical_or(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_logical_not(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::logical_not(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_where(mlx_array* condition, mlx_array* x, mlx_array* y) {
  if (!condition || !x || !y) {
    return nullptr;
  }
  try {
    auto cond_arr = reinterpret_cast<array*>(condition);
    auto x_arr = reinterpret_cast<array*>(x);
    auto y_arr = reinterpret_cast<array*>(y);
    array result = mlx::core::where(*cond_arr, *x_arr, *y_arr);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_where", e.what());
    std::cerr << "[MLX] mlx_array_where: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_where", "unknown exception");
    std::cerr << "[MLX] mlx_array_where: unknown exception" << std::endl;
    return nullptr;
  }
}

// Advanced reduction operations
mlx_array* mlx_array_argmax(mlx_array* handle, int32_t axis, bool keepdims) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = mlx::core::argmax(*arr, axis, keepdims);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_argmax", e.what());
    std::cerr << "[MLX] mlx_array_argmax: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_argmax", "unknown exception");
    std::cerr << "[MLX] mlx_array_argmax: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_argmin(mlx_array* handle, int32_t axis, bool keepdims) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = mlx::core::argmin(*arr, axis, keepdims);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_argmin", e.what());
    std::cerr << "[MLX] mlx_array_argmin: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_argmin", "unknown exception");
    std::cerr << "[MLX] mlx_array_argmin: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_max(mlx_array* handle,
                         const int32_t* axes,
                         size_t axes_len,
                         bool keepdims) {
  auto arr = reinterpret_cast<array*>(handle);
  array result =
      (axes_len == 0)
          ? mlx::core::max(*arr, keepdims)
          : mlx::core::max(*arr, make_axes(axes, axes_len), keepdims);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_min(mlx_array* handle,
                         const int32_t* axes,
                         size_t axes_len,
                         bool keepdims) {
  auto arr = reinterpret_cast<array*>(handle);
  array result =
      (axes_len == 0)
          ? mlx::core::min(*arr, keepdims)
          : mlx::core::min(*arr, make_axes(axes, axes_len), keepdims);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_prod(mlx_array* handle,
                          const int32_t* axes,
                          size_t axes_len,
                          bool keepdims) {
  auto arr = reinterpret_cast<array*>(handle);
  array result =
      (axes_len == 0)
          ? mlx::core::prod(*arr, keepdims)
          : mlx::core::prod(*arr, make_axes(axes, axes_len), keepdims);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_var(mlx_array* handle,
                         const int32_t* axes,
                         size_t axes_len,
                         bool keepdims,
                         int32_t ddof) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = (axes_len == 0)
                     ? mlx::core::var(*arr, keepdims, ddof)
                     : mlx::core::var(*arr, make_axes(axes, axes_len), keepdims, ddof);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_std(mlx_array* handle,
                         const int32_t* axes,
                         size_t axes_len,
                         bool keepdims,
                         int32_t ddof) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = (axes_len == 0)
                     ? mlx::core::std(*arr, keepdims, ddof)
                     : mlx::core::std(*arr, make_axes(axes, axes_len), keepdims, ddof);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_cumsum(mlx_array* handle, int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::cumsum(*arr, axis);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_cumprod(mlx_array* handle, int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::cumprod(*arr, axis);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Array manipulation operations
mlx_array* mlx_array_pad(mlx_array* handle,
                         const int32_t* pad_width,
                         size_t ndim,
                         float constant_value) {
  if (!handle || (ndim > 0 && !pad_width)) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    std::vector<std::pair<int, int>> pad_pairs;
    pad_pairs.reserve(ndim);
    for (size_t i = 0; i < ndim; ++i) {
      pad_pairs.push_back({pad_width[i * 2], pad_width[i * 2 + 1]});
    }
    array result =
        mlx::core::pad(*arr, pad_pairs, array(constant_value, arr->dtype()));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_pad", e.what());
    std::cerr << "[MLX] mlx_array_pad: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_pad", "unknown exception");
    std::cerr << "[MLX] mlx_array_pad: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_roll(mlx_array* handle, int32_t shift, int32_t axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = mlx::core::roll(*arr, shift, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_roll", e.what());
    std::cerr << "[MLX] mlx_array_roll: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_roll", "unknown exception");
    std::cerr << "[MLX] mlx_array_roll: unknown exception" << std::endl;
    return nullptr;
  }
}

// Returns the number of splits, and fills the output array with handles
size_t mlx_array_split_multi(mlx_array* handle,
                             int32_t indices_or_sections,
                             int32_t axis,
                             uint64_t* out_handles,
                             size_t max_outputs) {
  if (!handle || !out_handles) return 0;
  try {
    auto arr = reinterpret_cast<array*>(handle);
    auto splits = mlx::core::split(*arr, indices_or_sections, axis);
    size_t count = std::min(splits.size(), max_outputs);
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      owned.push_back(std::make_unique<array>(std::move(splits[i])));
    }
    for (size_t i = 0; i < count; ++i) {
      out_handles[i] = reinterpret_cast<uint64_t>(owned[i].release());
    }
    return count;
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_split_multi", e.what());
    std::cerr << "[MLX] mlx_array_split_multi: " << e.what() << std::endl;
    return 0;
  } catch (...) {
    mlx_trace_native_error("array_split_multi", "unknown exception");
    std::cerr << "[MLX] mlx_array_split_multi: unknown exception" << std::endl;
    return 0;
  }
}

// Unequal split: `indices` are the N-1 cut points on `axis`, producing N
// sections through a single Split primitive (one GPU dispatch). Returns the
// section count written into out_handles.
size_t mlx_array_split_indices(mlx_array* handle,
                               const int64_t* indices,
                               size_t indices_len,
                               int32_t axis,
                               uint64_t* out_handles,
                               size_t max_outputs) {
  if (!handle || !out_handles || (indices_len > 0 && !indices)) return 0;
  try {
    auto arr = reinterpret_cast<array*>(handle);
    mlx::core::Shape cuts;
    cuts.reserve(indices_len);
    for (size_t i = 0; i < indices_len; ++i) {
      cuts.push_back(indices[i]);
    }
    auto splits = mlx::core::split(*arr, cuts, axis);
    size_t count = std::min(splits.size(), max_outputs);
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      owned.push_back(std::make_unique<array>(std::move(splits[i])));
    }
    for (size_t i = 0; i < count; ++i) {
      out_handles[i] = reinterpret_cast<uint64_t>(owned[i].release());
    }
    return count;
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_split_indices", e.what());
    std::cerr << "[MLX] mlx_array_split_indices: " << e.what() << std::endl;
    return 0;
  } catch (...) {
    mlx_trace_native_error("array_split_indices", "unknown exception");
    std::cerr << "[MLX] mlx_array_split_indices: unknown exception" << std::endl;
    return 0;
  }
}

mlx_array* mlx_array_tile(mlx_array* handle,
                          const int32_t* reps,
                          size_t reps_len) {
  if (!handle || (reps_len > 0 && !reps)) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    std::vector<int> target_reps = make_axes(reps, reps_len);
    array result = mlx::core::tile(*arr, target_reps);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_tile", e.what());
    std::cerr << "[MLX] mlx_array_tile: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_tile", "unknown exception");
    std::cerr << "[MLX] mlx_array_tile: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_repeat(mlx_array* handle, int32_t repeats, int32_t axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = mlx::core::repeat(*arr, repeats, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_repeat", e.what());
    std::cerr << "[MLX] mlx_array_repeat: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_repeat", "unknown exception");
    std::cerr << "[MLX] mlx_array_repeat: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_squeeze(mlx_array* handle,
                             const int32_t* axes,
                             size_t axes_len) {
  if (!handle || (axes_len > 0 && !axes)) return nullptr;
  try {
    auto arr = reinterpret_cast<array*>(handle);
    if (axes_len == 0) {
      array result = mlx::core::squeeze(*arr);
      return reinterpret_cast<mlx_array*>(new array(std::move(result)));
    } else {
      std::vector<int> target_axes = make_axes(axes, axes_len);
      array result = mlx::core::squeeze(*arr, target_axes);
      return reinterpret_cast<mlx_array*>(new array(std::move(result)));
    }
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_squeeze", e.what());
    std::cerr << "[MLX] mlx_array_squeeze: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_squeeze", "unknown exception");
    std::cerr << "[MLX] mlx_array_squeeze: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_expand_dims(mlx_array* handle, int32_t axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = mlx::core::expand_dims(*arr, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_expand_dims", e.what());
    std::cerr << "[MLX] mlx_array_expand_dims: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_expand_dims", "unknown exception");
    std::cerr << "[MLX] mlx_array_expand_dims: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_broadcast_to(mlx_array* handle,
                                  const int64_t* shape,
                                  size_t ndim) {
  if (!handle || (ndim > 0 && !shape)) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    Shape target_shape = make_shape(shape, ndim);
    array result = mlx::core::broadcast_to(*arr, target_shape);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("array_broadcast_to", e.what());
    std::cerr << "[MLX] mlx_array_broadcast_to: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("array_broadcast_to", "unknown exception");
    std::cerr << "[MLX] mlx_array_broadcast_to: unknown exception" << std::endl;
    return nullptr;
  }
}

// Additional math operations
mlx_array* mlx_array_abs(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::abs(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_negative(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::negative(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sign(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::sign(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sqrt(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::sqrt(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_square(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::square(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_power(mlx_array* lhs, mlx_array* rhs) {
  auto lhs_arr = reinterpret_cast<array*>(lhs);
  auto rhs_arr = reinterpret_cast<array*>(rhs);
  if (!lhs_arr || !rhs_arr) {
    return 0;
  }
  array result = mlx::core::power(*lhs_arr, *rhs_arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sin(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::sin(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_cos(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::cos(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_tanh(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::tanh(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_erf(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::erf(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_floor(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::floor(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_ceil(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::ceil(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_round(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::round(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_floor_divide(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = floor_divide(*a, *b);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_remainder(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = remainder(*a, *b);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_reciprocal(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = reciprocal(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_log10(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = log10(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_log2(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = log2(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_log1p(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = log1p(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// NaN/Inf checking operations (GPU-native)
mlx_array* mlx_array_isnan(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::isnan(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_isinf(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = mlx::core::isinf(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_isfinite(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  // isfinite = !isnan && !isinf
  array nan_mask = mlx::core::isnan(*arr);
  array inf_mask = mlx::core::isinf(*arr);
  array bad_mask = mlx::core::logical_or(nan_mask, inf_mask);
  array result = mlx::core::logical_not(bad_mask);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Compiled GELU approximate — matches Python nn.gelu_approx with mx.compile.
// Uses compile(shapeless=True) to fuse into a single Metal kernel.
// Formula: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//
// Constants use input dtype — matches Python where `to_array(float, x.dtype)`
// converts Python floats to the array's dtype in __rmul__ etc.
static auto compiled_gelu_approx = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& x = inputs[0];
        auto c = array(0.7978845608028654f, x.dtype());  // sqrt(2/pi)
        auto inner = c * (x + array(0.044715f, x.dtype()) * x * x * x);
        return {array(0.5f, x.dtype()) * x * (array(1.0f, x.dtype()) + mlx::core::tanh(inner))};
    },
    /* shapeless */ true
);

mlx_array* mlx_gelu_approx(mlx_array* handle) {
    auto& x = *reinterpret_cast<array*>(handle);
    auto result = compiled_gelu_approx({x})[0];
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Compiled GELU exact: x * (1 + erf(x / sqrt(2))) * 0.5, fused into one Metal
// kernel. The fused kernel rounds every intermediate to its array dtype, so it
// matches the five separate ops bit for bit only while these stay the same ops
// in the same order with the same constants: float constants cast to the
// input's floating dtype, as mlx_array_mul_scalar / mlx_array_add_scalar do.
static auto compiled_gelu_exact = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& x = inputs[0];
        auto dt = mlx::core::issubdtype(x.dtype(), mlx::core::floating) ? x.dtype() : mlx::core::float32;
        auto erf = mlx::core::erf(x * array(static_cast<float>(0.70710678118654752440), dt));
        return {x * (erf + array(1.0f, dt)) * array(0.5f, dt)};
    },
    /* shapeless */ true
);

mlx_array* mlx_gelu_exact(mlx_array* handle) {
    auto& x = *reinterpret_cast<array*>(handle);
    auto result = compiled_gelu_exact({x})[0];
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Compiled bias + GELU exact: z = x + bias; z * (1 + erf(z / sqrt(2))) * 0.5.
// Uses normal MLX dtype promotion for `x + bias` (matching `gelu_exact(x + bias)`),
// then keeps GELU constants in `z`'s floating dtype (zero F32 upcast when dtypes match).
static auto compiled_bias_gelu_exact = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& x = inputs[0];
        const auto& bias = inputs[1];
        auto z = x + bias;
        auto dt = mlx::core::issubdtype(z.dtype(), mlx::core::floating)
            ? z.dtype()
            : mlx::core::float32;
        auto erf_val = mlx::core::erf(
            z * array(static_cast<float>(0.70710678118654752440), dt));
        return {z * (erf_val + array(1.0f, dt)) * array(0.5f, dt)};
    },
    /* shapeless */ true
);

mlx_array* mlx_bias_gelu_exact(mlx_array* x_handle, mlx_array* bias_handle) {
    if (!x_handle || !bias_handle) return nullptr;
    try {
        auto& x = *reinterpret_cast<array*>(x_handle);
        auto& bias = *reinterpret_cast<array*>(bias_handle);
        auto result = compiled_bias_gelu_exact({x, bias})[0];
        return reinterpret_cast<mlx_array*>(new array(std::move(result)));
    } catch (const std::exception& e) {
        mlx_trace_native_error("bias_gelu_exact", e.what());
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

// Power spectrum of 1D real FFT along `axis`: |rfft(x, axis)|^2 = re^2 + im^2.
// Avoids complex64 crossing FFI and avoids sqrt inside abs(); returns float32.
static auto compiled_complex_power = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& spec = inputs[0];
        auto re = mlx::core::real(spec);
        auto im = mlx::core::imag(spec);
        return {re * re + im * im};
    },
    /* shapeless */ true
);

mlx_array* mlx_fft_rfft_power(mlx_array* handle, int32_t axis) {
    if (!handle) return nullptr;
    try {
        const auto& arr = *reinterpret_cast<array*>(handle);
        auto f32 = arr.dtype() == mlx::core::float32
            ? arr
            : astype(arr, mlx::core::float32);
        auto spec = mlx::core::fft::rfft(f32, axis);
        auto power = compiled_complex_power({spec})[0];
        return reinterpret_cast<mlx_array*>(new array(std::move(power)));
    } catch (const std::exception& e) {
        mlx_trace_native_error("fft_rfft_power", e.what());
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

mlx_array* mlx_array_as_strided(mlx_array* handle,
                                const int64_t* shape,
                                size_t ndim,
                                const int64_t* strides,
                                size_t offset) {
    if (!handle || (ndim > 0 && (!shape || !strides))) return nullptr;
    try {
        const auto& arr = *reinterpret_cast<array*>(handle);
        const size_t total_elems = arr.size();
        constexpr int64_t kMaxShapeElem =
            static_cast<int64_t>(std::numeric_limits<ShapeElem>::max());
        Shape target_shape;
        mlx::core::Strides target_strides;
        target_shape.reserve(ndim);
        target_strides.reserve(ndim);
        bool is_empty = false;
        for (size_t i = 0; i < ndim; ++i) {
            if (shape[i] < 0 || shape[i] > kMaxShapeElem) return nullptr;
            if (shape[i] == 0) is_empty = true;
            target_shape.push_back(static_cast<ShapeElem>(shape[i]));
            target_strides.push_back(strides[i]);
        }
        if (is_empty) {
            if (offset > total_elems) return nullptr;
            // Return an empty array directly so extreme strides (e.g. INT64_MIN)
            // never enter MLX's `strides_[i] * (shape_[i] - 1)` signed overflow.
            auto result = mlx::core::zeros(std::move(target_shape), arr.dtype());
            return reinterpret_cast<mlx_array*>(new array(std::move(result)));
        }

        const uint64_t total_elems_u64 = static_cast<uint64_t>(total_elems);
        const uint64_t offset_u64 = static_cast<uint64_t>(offset);
        if (total_elems_u64 == 0 || offset_u64 >= total_elems_u64) {
            return nullptr;
        }

        constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
        constexpr size_t kMaxLogicalI64 =
            sizeof(size_t) >= sizeof(int64_t)
                ? static_cast<size_t>(std::numeric_limits<int64_t>::max())
                : std::numeric_limits<size_t>::max();
        const size_t itemsize = std::max<size_t>(arr.itemsize(), 1);
        const size_t max_logical_elems = std::min<size_t>(
            kMaxLogicalI64,
            std::numeric_limits<size_t>::max() / itemsize);
        size_t logical_elems = 1;
        uint64_t neg_span = 0;
        uint64_t pos_span = 0;
        for (size_t i = 0; i < ndim; ++i) {
            const size_t dim = static_cast<size_t>(shape[i]);
            if (dim > 0 && logical_elems > max_logical_elems / dim) {
                return nullptr;
            }
            logical_elems *= dim;
            if (shape[i] > 1) {
                const uint64_t extent = static_cast<uint64_t>(shape[i] - 1);
                if (strides[i] < 0) {
                    const uint64_t mag =
                        static_cast<uint64_t>(-(strides[i] + 1)) + 1u;
                    if (extent > kMaxU64 / mag) return nullptr;
                    const uint64_t prod = extent * mag;
                    if (neg_span > kMaxU64 - prod) return nullptr;
                    neg_span += prod;
                } else if (strides[i] > 0) {
                    const uint64_t mag = static_cast<uint64_t>(strides[i]);
                    if (extent > kMaxU64 / mag) return nullptr;
                    const uint64_t prod = extent * mag;
                    if (pos_span > kMaxU64 - prod) return nullptr;
                    pos_span += prod;
                }
            }
        }
        if (neg_span > offset_u64 || pos_span >= total_elems_u64 - offset_u64) {
            return nullptr;
        }
        // MLX's `as_strided` flattens via `flatten(a)`, which is a no-op for rank-1
        // views (`start_ax == end_ax`), causing `AsStrided::eval` to reject
        // non-row-contiguous 1D views (e.g. lazy broadcasts or strided/reversed views).
        // `contiguous(..., /*allow_col_major=*/false)` guarantees a row-contiguous
        // input while sharing the buffer with zero copy when already row-contiguous.
        auto row_contig = mlx::core::contiguous(arr, /*allow_col_major=*/false);
        auto result = mlx::core::as_strided(
            std::move(row_contig),
            std::move(target_shape),
            std::move(target_strides),
            offset);
        return reinterpret_cast<mlx_array*>(new array(std::move(result)));
    } catch (const std::exception& e) {
        mlx_trace_native_error("array_as_strided", e.what());
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

// Compiled GeGLU — matches Python's @partial(mx.compile, shapeless=True) geglu.
// Fuses gelu_approx(gate) * up into a single Metal kernel.
// Called once per decoder layer per step (30+ times per decode step).
//
// Constants use input dtype — matches Python where `to_array(float, x.dtype)`
// converts Python floats to the array's dtype in binary operations.
static auto compiled_geglu = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& gate = inputs[0];
        const auto& up = inputs[1];
        auto c = array(0.7978845608028654f, gate.dtype());
        auto inner = c * (gate + array(0.044715f, gate.dtype()) * gate * gate * gate);
        auto activated = array(0.5f, gate.dtype()) * gate * (array(1.0f, gate.dtype()) + mlx::core::tanh(inner));
        return {activated * up};
    },
    /* shapeless */ true
);

mlx_array* mlx_geglu(mlx_array* gate_handle, mlx_array* up_handle) {
    auto& gate = *reinterpret_cast<array*>(gate_handle);
    auto& up = *reinterpret_cast<array*>(up_handle);
    auto result = compiled_geglu({gate, up})[0];
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Compiled logit softcap — matches Python's @partial(mx.compile, shapeless=True) logit_softcap.
// Fuses tanh(x / softcap) * softcap into a single Metal kernel.
static auto compiled_logit_softcap = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& x = inputs[0];
        const auto& softcap = inputs[1];
        return {mlx::core::tanh(x / softcap) * softcap};
    },
    /* shapeless */ true
);

mlx_array* mlx_logit_softcap(mlx_array* x_handle, mlx_array* softcap_handle) {
    auto& x = *reinterpret_cast<array*>(x_handle);
    auto& softcap = *reinterpret_cast<array*>(softcap_handle);
    auto result = compiled_logit_softcap({x, softcap})[0];
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// Compiled log10 mel spectrogram normalization + transpose:
//   transpose(((maximum(log10(maximum(mel, 1e-10f)), floor_val) + offset) * inv_scale), {1, 0})
// Transposing `mel` into a zero-copy view before the compiled elementwise graph lets
// MLX fuse the elementwise math and contiguous `[M, T]` transpose write into a single kernel.
static auto compiled_mel_log_norm_transpose = mlx::core::compile(
    [](const std::vector<array>& inputs) -> std::vector<array> {
        const auto& mel_t = inputs[0];
        const auto& floor_val = inputs[1];
        const auto& offset = inputs[2];
        const auto& inv_scale = inputs[3];
        auto clamped = mlx::core::maximum(mel_t, array(1e-10f, mel_t.dtype()));
        auto logged = mlx::core::maximum(mlx::core::log10(clamped), floor_val);
        return {(logged + offset) * inv_scale};
    },
    /* shapeless */ true
);

mlx_array* mlx_mel_log_norm_transpose(
    mlx_array* mel_handle,
    float floor_val,
    float offset,
    float inv_scale) {
    if (!mel_handle) {
        return nullptr;
    }
    try {
        const auto& mel = *reinterpret_cast<array*>(mel_handle);
        if (mel.ndim() != 2) {
            return nullptr;
        }
        auto dt = mel.dtype();
        auto mel_t = mlx::core::transpose(mel, {1, 0});
        auto result = compiled_mel_log_norm_transpose({
            mel_t,
            array(floor_val, dt),
            array(offset, dt),
            array(inv_scale, dt),
        })[0];
        return reinterpret_cast<mlx_array*>(new array(std::move(result)));
    } catch (const std::exception& e) {
        mlx_trace_native_error("mel_log_norm_transpose", e.what());
        return nullptr;
    } catch (...) {
        mlx_trace_native_error("mel_log_norm_transpose", "unknown exception");
        return nullptr;
    }
}

// Fast operations
mlx_array* mlx_fast_rope(mlx_array* handle,
                         int32_t dims,
                         bool traditional,
                         float base,
                         float scale,
                         int32_t offset) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = fast::rope(*arr, dims, traditional, std::optional<float>(base),
                            scale, offset, std::nullopt);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// fast::rope with array offset (for compile compatibility) and optional
// precomputed freqs.  When freqs_arr is non-null, base is ignored.
// freqs must be 1-D with shape [dims/2].
mlx_array* mlx_fast_rope_with_freqs(mlx_array* handle,
                                    int32_t dims,
                                    bool traditional,
                                    float base,
                                    float scale,
                                    mlx_array* offset_arr,
                                    mlx_array* freqs_arr) {
  auto& x = *reinterpret_cast<array*>(handle);
  auto& off = *reinterpret_cast<array*>(offset_arr);
  std::optional<float> base_opt =
      (freqs_arr == nullptr && base > 0.0f) ? std::optional<float>(base) : std::nullopt;
  std::optional<array> freqs_opt =
      freqs_arr ? std::optional<array>(*reinterpret_cast<array*>(freqs_arr))
                : std::nullopt;
  array result = fast::rope(x, dims, traditional, base_opt, scale, off, freqs_opt);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_fast_scaled_dot_product_attention_windowed(
    mlx_array* queries,
    mlx_array* keys,
    mlx_array* values,
    float scale,
    int32_t window_size,
    const char* mask_mode_str,
    mlx_array* mask,
    bool has_mask) {
  if (!queries || !keys || !values) {
    return nullptr;
  }
  auto q = reinterpret_cast<array*>(queries);
  auto k = reinterpret_cast<array*>(keys);
  auto v = reinterpret_cast<array*>(values);
  // Convert C string to std::string, default to empty if null
  std::string mask_mode = mask_mode_str ? std::string(mask_mode_str) : "";

  std::optional<array> mask_arr = std::nullopt;

  // If mask_mode is "causal", don't use mask (MLX handles it internally)
  // Otherwise, if has_mask is true, use the mask array
  if (mask_mode != "causal" && has_mask) {
    auto m = reinterpret_cast<array*>(mask);
    if (m) {
      mask_arr = *m;
    }
  }

  try {
    if (window_size == -1 && mask_mode == "causal" && !mask_arr) {
      if (auto result = fast::portable_d256_sdpa(*q, *k, *v, scale)) {
        return reinterpret_cast<mlx_array*>(new array(std::move(*result)));
      }
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (mask_mode == "causal" && !mask_arr && q->dtype() == mlx::core::float32 &&
        (window_size > 0 || (q->ndim() == 4 && q->shape(2) >= 4))) {
      if (auto result = mlx_node_internal::sdpa_f32_causal_windowed_cuda(
              *q, *k, *v, scale, window_size)) {
        return reinterpret_cast<mlx_array*>(new array(std::move(*result)));
      }
    }
#endif
    array result = fast::scaled_dot_product_attention(
        *q, *k, *v, scale, window_size, mask_mode, mask_arr, std::nullopt);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("fast_scaled_dot_product_attention_windowed", e.what());
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("fast_scaled_dot_product_attention_windowed", "unknown exception");
    return nullptr;
  }
}

mlx_array* mlx_fast_scaled_dot_product_attention(mlx_array* queries,
                                                 mlx_array* keys,
                                                 mlx_array* values,
                                                 float scale,
                                                 const char* mask_mode_str,
                                                 mlx_array* mask,
                                                 bool has_mask) {
  return mlx_fast_scaled_dot_product_attention_windowed(
      queries, keys, values, scale, -1, mask_mode_str, mask, has_mask);
}

mlx_array* mlx_fast_rms_norm(mlx_array* x,
                              mlx_array* weight,
                              float eps) {
  auto x_arr = reinterpret_cast<array*>(x);
  std::optional<array> weight_opt = weight ?
      std::optional(*reinterpret_cast<array*>(weight)) : std::nullopt;
  // Use default stream (empty braces)
  array result = fast::rms_norm(*x_arr, weight_opt, eps, {});
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_fast_layer_norm(mlx_array* x,
                                mlx_array* weight,
                                mlx_array* bias,
                                float eps) {
  auto x_arr = reinterpret_cast<array*>(x);
  std::optional<array> weight_opt = weight ?
      std::optional(*reinterpret_cast<array*>(weight)) : std::nullopt;
  std::optional<array> bias_opt = bias ?
      std::optional(*reinterpret_cast<array*>(bias)) : std::nullopt;
  // Use default stream (empty braces)
  array result = fast::layer_norm(*x_arr, weight_opt, bias_opt, eps, {});
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

// ── SafeTensors lazy loading ─────────────────────────────────────────────────

/// Active byte-size threshold above which SafeTensors loads use the
/// `F_NOCACHE` reader on macOS (`UINT64_MAX` when disabled or non-Apple).
uint64_t mlx_safetensors_nocache_threshold_bytes() {
    return mlx_node::safetensors_nocache_threshold_bytes();
}

/// TEST-ONLY (pure CPU): verifies `NocacheFdReader::read_range_parallel` drains
/// every active worker future before unwinding on final-slice or worker errors.
bool mlx_nocache_reader_test_parallel_exception_drain(const char* path) {
    return mlx_node::nocache_reader_selftest_parallel_exception_drain(path);
}

/// Load safetensors file using MLX's lazy loading (data read on eval, not upfront).
/// `nocache_mode`: 0 = auto (env + threshold), >0 = force F_NOCACHE (Apple),
/// <0 = force MLX default cached reader.
/// Calls `callback` for each tensor with (name, name_len, array_handle).
/// Returns number of tensors loaded, or -1 on error.
int32_t mlx_load_safetensors_with_nocache(
    const char* path,
    int32_t nocache_mode,
    void (*callback)(const char* name, size_t name_len, mlx_array* handle, void* ctx),
    void* ctx
) {
    if (!path || !callback) {
        return -1;
    }
    try {
        auto loaded = mlx_node::should_use_nocache_reader(path, nocache_mode)
            ? mlx::core::load_safetensors(
                  mlx_node::make_nocache_fd_reader(std::string(path)))
            : mlx::core::load_safetensors(std::string(path));
        auto& [tensors, metadata] = loaded;
        (void)metadata;
        int32_t count = 0;
        for (auto& [name, arr] : tensors) {
            auto* handle = reinterpret_cast<mlx_array*>(new array(std::move(arr)));
            callback(name.c_str(), name.size(), handle, ctx);
            count++;
        }
        return count;
    } catch (const std::exception& e) {
        std::cerr << "mlx_load_safetensors error: " << e.what() << std::endl;
        return -1;
    }
}

/// Load safetensors file using MLX's lazy loading (data read on eval, not upfront).
/// Calls `callback` for each tensor with (name, name_len, array_handle).
/// Returns number of tensors loaded, or -1 on error.
int32_t mlx_load_safetensors(
    const char* path,
    void (*callback)(const char* name, size_t name_len, mlx_array* handle, void* ctx),
    void* ctx
) {
    return mlx_load_safetensors_with_nocache(path, 0, callback, ctx);
}

}  // extern "C"
