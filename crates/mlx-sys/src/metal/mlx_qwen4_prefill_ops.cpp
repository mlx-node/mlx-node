// AOT Metal Prefill Primitives for Qwen3.8-Flash-Next (`qwen4_exp`):
//   1. `Qwen4PleGateConv`           (`qwen4/qwen4_ple.metal`)
//   2. `Qwen4SparseQsaQkvPrepStore` (`qwen4/qwen4_sparse_qsa.metal`)
//   3. `Qwen4SparseQsaPrefill`      (`qwen4/qwen4_sparse_qsa.metal`)
//   4. `Qwen4PrefillInt8Quantize`   (`qwen4/qwen4_dense_int8_nax.metal`)
//   5. `Qwen4DenseInt8Nax`          (`qwen4/qwen4_dense_int8_nax.metal`)
//   6. `Qwen4GdnPrefill`            (`qwen4/qwen4_gdn_prefill.metal`)
//
// Zero hardcoded GPU core counts or SKU names: dynamically queries
// `mlx_gpu_core_count()`, `device.get_architecture_gen()`,
// `metal::is_nax_available()`, `supportsFamily(...)`, and
// `pipeline->maxTotalThreadsPerThreadgroup()`.
// Zero-charge CB budget bindings for resident KV pools and discounted large
// dense weights prevent forced mid-chunk command-buffer flushes.

#include "mlx_common.h"
#include "mlx_qwen4_precision.h"
#include "mlx/allocator.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#include "metal/qwen4/qwen4_dense_int8_abi.h"
#include "metal/qwen4/qwen4_gdn_prefill_abi.h"
#include "metal/qwen4/qwen4_ple_abi.h"
#include "metal/qwen4/qwen4_sparse_qsa_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" int mlx_gpu_core_count();

namespace mlx::core::qwen4_prefill {

const std::vector<std::string>& ple_kernel_names() {
  static const std::vector<std::string> names = {
      "qwen4_ple_gate_bf16",
      "qwen4_ple_conv_residual_bf16",
      "qwen4_ple_conv_residual_ckpt_bf16",
      "qwen4_ple_gate_conv_tree_bf16",
  };
  return names;
}

const std::vector<std::string>& gdn_prefill_kernel_names() {
  static const std::vector<std::string> names = {
      "qwen4_gdn_prefill_prologue_conv",
      "qwen4_gdn_prefill_prologue_conv_ckpt",
      "qwen4_gdn_prefill_scan",
      "qwen4_gdn_prefill_scan_ckpt",
      "qwen4_gdn_prefill_wy_scan_nax",
      "qwen4_gdn_prefill_wy_scan_nax_ckpt",
      "qwen4_gdn_prefill_tail",
  };
  return names;
}

const std::vector<std::string>& sparse_qsa_kernel_names() {
  static const std::vector<std::string> names = {
      "qwen4_qsa_qkv_prep_and_store",
      "qwen4_qsa_qkv_prep_and_store_indexed",
      "qwen4_block_indexer_q_prep",
      "qwen4_block_indexer_k_pool_store",
      "qwen4_block_indexer_k_pool_store_tail",
      "qwen4_sparse_block_lists",
      "qwen4_sparse_attn_q8_split_kv2_g12_d256",
      "qwen4_sparse_attn_bf16_split_kv2_g12_d256",
      "qwen4_sparse_attn_reduce_kv2_g12_d256",
      "qwen4_sparse_attn_q8_simd_kv2_g12_d256",
      "qwen4_sparse_attn_bf16_simd_kv2_g12_d256",
      "qwen4_sparse_attn_q8_split_kv2_g8_d256",
      "qwen4_sparse_attn_bf16_split_kv2_g8_d256",
      "qwen4_sparse_attn_reduce_kv2_g8_d256",
      "qwen4_sparse_attn_q8_simd_kv2_g8_d256",
      "qwen4_sparse_attn_bf16_simd_kv2_g8_d256",
      "qwen4_sparse_qsa_varpage_v1",
  };
  return names;
}

const std::vector<std::string>& dense_int8_nax_kernel_names() {
  static const std::vector<std::string> names = {
      "qwen4_prefill_int8_quantize",
      "qwen4_q8_prefill_int8_nax_bf16",
      "qwen4_q8_prefill_int8_nax_bf16_silu_div4",
      "qwen4_q8_prefill_int8_nax_bf16_swiglu",
  };
  return names;
}

const std::vector<std::string>& kernel_names() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> all;
    for (const auto* list : {
             &ple_kernel_names(),
             &gdn_prefill_kernel_names(),
             &sparse_qsa_kernel_names(),
             &dense_int8_nax_kernel_names(),
         }) {
      all.insert(all.end(), list->begin(), list->end());
    }
    return all;
  }();
  return names;
}

namespace {

#ifdef MLX_NODE_METAL_ENABLED

enum class Int8ActMode { Auto, On, Off };

Int8ActMode int8_act_env_mode() {
  if (mlx::core::qwen4_precision::effective_plan_bits() >= 0) {
    return mlx::core::qwen4_precision::int8_prefill_disabled_by_plan()
        ? Int8ActMode::Off
        : Int8ActMode::Auto;
  }
  const char* raw = std::getenv("MLX_QWEN4_INT8_ACT");
  if (!raw || raw[0] == '\0') {
    return Int8ActMode::Auto;
  }
  std::string v(raw);
  std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (v == "0" || v == "off" || v == "false" || v == "no") {
    return Int8ActMode::Off;
  }
  if (v == "1" || v == "on" || v == "true" || v == "yes") {
    return Int8ActMode::On;
  }
  return Int8ActMode::Auto;
}

bool force_non_nax_env() {
  return mlx::core::qwen4_precision::nax_disabled();
}

bool metal_gpu_ready() {
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      is_available(Device::gpu) && metal::is_available();
}

bool metallib_has_symbol(metal::Device& d, const char* symbol) {
  auto* lib = fast::paged::get_paged_attn_library(d);
  if (!lib) {
    return false;
  }
  static std::mutex mu;
  static const MTL::Library* cached_lib = nullptr;
  static std::unordered_map<std::string, bool> cached_syms;
  std::lock_guard<std::mutex> lock(mu);
  if (cached_lib != lib) {
    cached_syms.clear();
    cached_lib = lib;
  }
  auto it = cached_syms.find(symbol);
  if (it != cached_syms.end()) {
    return it->second;
  }
  bool found = false;
  if (auto* names = lib->functionNames()) {
    for (NS::UInteger i = 0; i < names->count(); ++i) {
      auto* name = names->object<NS::String>(i);
      if (name && std::strcmp(name->utf8String(), symbol) == 0) {
        found = true;
        break;
      }
    }
  }
  cached_syms.emplace(symbol, found);
  return found;
}

MTL::ComputePipelineState* get_cached_pipe(
    metal::Device& d,
    const char* family,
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
  auto* pipe = fast::paged::get_prebuilt_kernel(d, "qwen4_prefill", family, name);
  cache.emplace(name, pipe);
  return pipe;
}

MTL::ComputePipelineState* try_get_cached_pipe(
    metal::Device& d,
    const char* family,
    const std::string& name) noexcept {
  try {
    return get_cached_pipe(d, family, name);
  } catch (const std::exception&) {
    return nullptr;
  }
}

inline uint32_t dynamic_gpu_cores() {
  const int c = mlx_gpu_core_count();
  return c > 0 ? static_cast<uint32_t>(c) : 8u;
}

inline uint32_t require_tg_threads(
    MTL::ComputePipelineState* pipe,
    uint32_t desired,
    const char* what) {
  const uint32_t max_t =
      static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
  if (max_t < desired) {
    throw std::runtime_error(
        std::string("qwen4_prefill: pipeline maxTotalThreadsPerThreadgroup < ") +
        std::to_string(desired) + " for " + what);
  }
  return desired;
}

inline uint32_t clamp_tg_threads(
    MTL::ComputePipelineState* pipe,
    uint32_t desired) {
  const uint32_t max_t =
      static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
  return std::min(desired, std::max(32u, max_t));
}

// Bind an in-place KV pool output without charging the persistent pool's full
// data_size() against MLX's command-buffer byte budget, while preserving full
// intra-encoder WAW/WAR/RAW barriers (`prev_outputs_` & `prev_inputs_` checks),
// cross-CB fences, tracing, and debug-graph verification.
// Uses a zero-size `copy_shared_buffer` alias + `set_output_array` instead of
// `set_input_array_with_budget` + `register_output_array` because
// `register_output_array` calls `restore_input_budget` and would immediately
// charge the full pool size back to `buffer_sizes_`.
inline void bind_inplace_pool_output(
    metal::CommandEncoder& enc,
    const array& pool,
    int slot) {
  array view(Shape{0}, pool.dtype(), nullptr, {});
  view.copy_shared_buffer(
      pool, Strides{1}, pool.flags(), /*data_size=*/0, /*offset=*/0);
  enc.set_output_array(view, slot);
}

// Bind a persistent KV pool input with 0 CB budget charge while preserving
// full Metal residency, barriers, and cross-CB fences.
inline void bind_pool_input_zero_budget(
    metal::CommandEncoder& enc,
    const array& pool,
    int slot) {
  enc.set_input_array_with_budget(pool, slot, 0);
}

// Discount large persistent dense Q8 weights by 1/32 in MLX's CB byte budget
// so long prefill chunks do not force mid-layer CB flushes.
inline void bind_large_weight_budget(
    metal::CommandEncoder& enc,
    const array& weight,
    int slot) {
  if (weight.flags().row_contiguous && weight.offset() == 0 &&
      weight.data_size() == weight.size() && weight.data_size() >= 32) {
    enc.set_input_array_with_budget(weight, slot, weight.data_size() / 32);
  } else {
    enc.set_input_array(weight, slot);
  }
}

inline array make_temp_array(
    metal::CommandEncoder& enc,
    Shape shape,
    Dtype dtype) {
  array tmp(std::move(shape), dtype, nullptr, {});
  tmp.set_data(allocator::malloc(tmp.nbytes()));
  enc.add_temporary(tmp);
  return tmp;
}

inline array ensure_f32_array(const array& a) {
  return (a.dtype() == float32) ? a : astype(a, float32);
}

inline bool int8_nax_hw_supported(metal::Device& d) {
  return !force_non_nax_env() &&
      metal::is_nax_available() &&
      d.get_architecture_gen() >= 17 &&
      d.mtl_device()->supportsFamily(MTL::GPUFamilyApple10) &&
      metallib_has_symbol(d, "qwen4_q8_prefill_int8_nax_bf16");
}

inline bool int8_nax_admitted(metal::Device& d, uint32_t M, uint32_t N, uint32_t K) {
  const Int8ActMode mode = int8_act_env_mode();
  if (mode == Int8ActMode::Off) {
    return false;
  }
  if ((N == 0u) || (N % 64u) != 0u || (K == 0u) || (K % 64u) != 0u || M == 0u) {
    return false;
  }
  if (!int8_nax_hw_supported(d)) {
    return false;
  }
  if (mode == Int8ActMode::On) {
    return true;
  }
  // Auto policy (zero hardcoded core counts): M > 64 and enough tiles to fill cores.
  if (M <= 64u) {
    return false;
  }
  const uint32_t cores = dynamic_gpu_cores();
  const uint32_t row_tiles = (M + 31u) / 32u;
  const uint32_t col_tiles = N / 64u;
  return (M >= 128u) || (row_tiles * col_tiles >= cores);
}

const char* sparse_qsa_simd_symbol(uint32_t group, bool is_int8) {
  if (group == 8u) {
    return is_int8 ? "qwen4_sparse_attn_q8_simd_kv2_g8_d256"
                   : "qwen4_sparse_attn_bf16_simd_kv2_g8_d256";
  }
  return is_int8 ? "qwen4_sparse_attn_q8_simd_kv2_g12_d256"
                 : "qwen4_sparse_attn_bf16_simd_kv2_g12_d256";
}

inline bool sparse_qsa_mpp_supported(
    metal::Device& d,
    uint32_t group,
    bool allow_nax = true) {
  if (!allow_nax) {
    return false;
  }
  if (group == 8u) {
    // G8 V2 split kernels use Apple10 NAX register-direct layout (M=32, 4-row tiles);
    // Apple7-9 devices use the pure-SIMD G8 fallback (also 4-row tiles).
    if (!metal::is_nax_available() || d.get_architecture_gen() < 17 ||
        !d.mtl_device()->supportsFamily(MTL::GPUFamilyApple10)) {
      return false;
    }
  } else if (!d.mtl_device()->supportsFamily(MTL::GPUFamilyApple7)) {
    return false;
  }
  const char* probe = (group == 8u)
      ? "qwen4_sparse_attn_q8_split_kv2_g8_d256"
      : "qwen4_sparse_attn_q8_split_kv2_g12_d256";
  if (!metallib_has_symbol(d, probe)) {
    return false;
  }
  // Probe pipeline build once; gracefully degrade to SIMD fallback if rejected.
  return try_get_cached_pipe(d, "sparse_qsa", probe) != nullptr;
}

inline bool gdn_wy_nax_supported(metal::Device& d, bool want_ckpt = false) {
  if (!metal::is_nax_available() ||
      d.get_architecture_gen() < 17 ||
      !d.mtl_device()->supportsFamily(MTL::GPUFamilyApple10)) {
    return false;
  }
  const char* sym = want_ckpt ? "qwen4_gdn_prefill_wy_scan_nax_ckpt"
                              : "qwen4_gdn_prefill_wy_scan_nax";
  if (!metallib_has_symbol(d, sym)) {
    return false;
  }
  return try_get_cached_pipe(d, "gdn_prefill", sym) != nullptr;
}

// ============================================================================
// 1. Qwen4PleGateConv (2 back-to-back dispatches: gate + dilated conv/res)
// ============================================================================
class Qwen4PleGateConv final : public fast::Custom {
 public:
  Qwen4PleGateConv(
      Stream stream,
      uint32_t hidden_size,
      uint32_t hc_count,
      float eps,
      float weight_offset,
      bool has_history,
      bool fuse_residual,
      uint32_t ckpt_row = 0u)
      : Custom(
            stream,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error("Qwen4PleGateConv has no fallback");
            }),
        hidden_size_(hidden_size),
        hc_count_(hc_count),
        eps_(eps),
        weight_offset_(weight_offset),
        has_history_(has_history),
        fuse_residual_(fuse_residual),
        ckpt_row_(ckpt_row) {}

  DEFINE_NAME(Qwen4PleGateConv)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Qwen4PleGateConv&>(other);
    return hidden_size_ == o.hidden_size_ && hc_count_ == o.hc_count_ &&
        eps_ == o.eps_ && weight_offset_ == o.weight_offset_ &&
        has_history_ == o.has_history_ && fuse_residual_ == o.fuse_residual_ &&
        ckpt_row_ == o.ckpt_row_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int width = static_cast<int>(hc_count_ * hidden_size_);
    std::vector<Shape> out{inputs[0].shape(), Shape{9, width}};
    if (ckpt_row_ > 0u) {
      out.push_back(Shape{9, width});
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PleGateConv requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Normalize all inputs strictly BEFORE binding pipelines/buffers.
    const array x = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array key = metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    const array value = metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
    const array norm_key_w =
        metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
    const array norm_query_w =
        metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
    const array norm_conv_w =
        metal_helpers::ensure_aligned_contiguous(inputs[5], s, enc);
    const array conv_w =
        metal_helpers::ensure_aligned_contiguous(inputs[6], s, enc);
    array hist_in = has_history_
        ? metal_helpers::ensure_aligned_contiguous(inputs[7], s, enc)
        : make_temp_array(enc, Shape{1}, bfloat16);

    const uint32_t width = hc_count_ * hidden_size_;
    const uint32_t rows = static_cast<uint32_t>(x.size() / width);

    const bool want_ckpt = (ckpt_row_ > 0u);
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    if (want_ckpt) {
      outputs[2].set_data(allocator::malloc(outputs[2].nbytes()));
    }

    array gated = make_temp_array(
        enc, Shape{static_cast<int>(rows), static_cast<int>(width)}, bfloat16);
    array conv_in = make_temp_array(
        enc, Shape{static_cast<int>(rows), static_cast<int>(width)}, bfloat16);

    Qwen4PleGateParams gp{};
    gp.rows = rows;
    gp.hidden_size = hidden_size_;
    gp.hc_count = hc_count_;
    gp.eps = eps_;
    gp.weight_offset = weight_offset_;

    auto* gate_pipe = get_cached_pipe(d, "ple", "qwen4_ple_gate_bf16");
    const uint32_t gate_threads =
        require_tg_threads(gate_pipe, 256u, "qwen4_ple_gate_bf16");
    enc.set_compute_pipeline_state(gate_pipe);
    enc.set_input_array(x, 0);
    enc.set_input_array(key, 1);
    enc.set_input_array(value, 2);
    enc.set_input_array(norm_key_w, 3);
    enc.set_input_array(norm_query_w, 4);
    enc.set_input_array(norm_conv_w, 5);
    enc.set_output_array(gated, 6);
    enc.set_output_array(conv_in, 7);
    enc.set_bytes(gp, 8);
    enc.dispatch_threadgroups(
        MTL::Size(rows, 1, 1), MTL::Size(gate_threads, 1, 1));

    Qwen4PleConvParams cp{};
    cp.rows = rows;
    cp.width = width;
    cp.has_history = has_history_ ? 1u : 0u;
    cp.fuse_residual = fuse_residual_ ? 1u : 0u;
    cp.kernel_size = 4u;
    cp.dilation = 3u;
    cp.ckpt_row = ckpt_row_;

    const char* conv_sym = want_ckpt ? "qwen4_ple_conv_residual_ckpt_bf16"
                                     : "qwen4_ple_conv_residual_bf16";
    auto* conv_pipe = get_cached_pipe(d, "ple", conv_sym);
    const uint32_t conv_threads = clamp_tg_threads(conv_pipe, 256u);
    enc.set_compute_pipeline_state(conv_pipe);
    enc.set_input_array(conv_in, 0);
    enc.set_input_array(hist_in, 1);
    enc.set_input_array(conv_w, 2);
    enc.set_input_array(gated, 3);
    enc.set_input_array(x, 4);
    enc.set_output_array(outputs[0], 5);
    enc.set_output_array(outputs[1], 6);
    enc.set_bytes(cp, 7);
    if (want_ckpt) {
      enc.set_output_array(outputs[2], 8);
    }
    enc.dispatch_threadgroups(
        MTL::Size((width + conv_threads - 1u) / conv_threads, rows, 1),
        MTL::Size(conv_threads, 1, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4PleGateConv is inference-only");
  }

 private:
  uint32_t hidden_size_;
  uint32_t hc_count_;
  float eps_;
  float weight_offset_;
  bool has_history_;
  bool fuse_residual_;
  uint32_t ckpt_row_;
};

// ============================================================================
// 2. Qwen4SparseQsaQkvPrepStore (norm + RoPE + Q staging + paged KV write)
// ============================================================================
class Qwen4SparseQsaQkvPrepStore final : public fast::Custom {
 public:
  Qwen4SparseQsaQkvPrepStore(
      Stream stream,
      uint32_t base,
      uint32_t page_size,
      uint32_t rope_dims,
      uint32_t num_q_heads,
      bool is_int8,
      float eps,
      float weight_offset)
      : Custom(
            stream,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error(
                  "Qwen4SparseQsaQkvPrepStore has no fallback");
            }),
        base_(base),
        page_size_(page_size),
        rope_dims_(rope_dims),
        num_q_heads_(num_q_heads),
        is_int8_(is_int8),
        eps_(eps),
        weight_offset_(weight_offset) {}

  DEFINE_NAME(Qwen4SparseQsaQkvPrepStore)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Qwen4SparseQsaQkvPrepStore&>(other);
    return base_ == o.base_ && page_size_ == o.page_size_ &&
        rope_dims_ == o.rope_dims_ && num_q_heads_ == o.num_q_heads_ &&
        is_int8_ == o.is_int8_ && eps_ == o.eps_ &&
        weight_offset_ == o.weight_offset_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int rows = static_cast<int>(inputs[1].size() / 512);
    const int chunk_stride = ((rows + 7) / 8) * 8;
    const int group = static_cast<int>(num_q_heads_ / 2u);
    std::vector<Shape> out{
        Shape{2, chunk_stride, group, 256},
        inputs[8].shape(),
        inputs[9].shape(),
    };
    if (is_int8_) {
      out.push_back(inputs[10].shape());
      out.push_back(inputs[11].shape());
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4SparseQsaQkvPrepStore requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Normalize read-only inputs strictly BEFORE binding pipelines/buffers.
    const array qg = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array k_in = metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    const array v_in = metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
    const array q_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
    const array k_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
    const array cos_tbl =
        metal_helpers::ensure_aligned_contiguous(inputs[5], s, enc);
    const array sin_tbl =
        metal_helpers::ensure_aligned_contiguous(inputs[6], s, enc);
    const array block_table =
        metal_helpers::ensure_aligned_contiguous(inputs[7], s, enc);

    const uint32_t rows = static_cast<uint32_t>(k_in.size() / 512);
    const uint32_t chunk_stride = ((rows + 7u) / 8u) * 8u;
    const uint32_t pool_blocks = static_cast<uint32_t>(inputs[8].shape(0));
    const uint32_t max_pages = static_cast<uint32_t>(block_table.size());

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(inputs[8]);
    outputs[2].copy_shared_buffer(inputs[9]);
    if (is_int8_) {
      outputs[3].copy_shared_buffer(inputs[10]);
      outputs[4].copy_shared_buffer(inputs[11]);
    }

    Qwen4QsaQkvPrepParams p{};
    p.rows = rows;
    p.chunk_stride = chunk_stride;
    p.base = base_;
    p.page_size = page_size_;
    p.rope_dims = rope_dims_;
    p.is_int8 = is_int8_ ? 1u : 0u;
    p.eps = eps_;
    p.weight_offset = weight_offset_;
    p.pool_blocks = pool_blocks;
    p.max_pages = max_pages;
    p.qg_stride = num_q_heads_ * 512u;
    p.num_q_heads = num_q_heads_;

    auto* pipe =
        get_cached_pipe(d, "sparse_qsa", "qwen4_qsa_qkv_prep_and_store");
    const uint32_t tg_threads =
        require_tg_threads(pipe, 256u, "qwen4_qsa_qkv_prep_and_store");
    const float dummy_f32 = 0.0f;

    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(qg, 0);
    enc.set_input_array(k_in, 1);
    enc.set_input_array(v_in, 2);
    enc.set_input_array(q_norm_w, 3);
    enc.set_input_array(k_norm_w, 4);
    enc.set_input_array(cos_tbl, 5);
    enc.set_input_array(sin_tbl, 6);
    enc.set_input_array(block_table, 7);
    enc.set_output_array(outputs[0], 8);
    bind_inplace_pool_output(enc, outputs[1], 9);
    bind_inplace_pool_output(enc, outputs[2], 10);
    if (is_int8_) {
      bind_inplace_pool_output(enc, outputs[3], 11);
      bind_inplace_pool_output(enc, outputs[4], 12);
    } else {
      enc.set_bytes(dummy_f32, 11);
      enc.set_bytes(dummy_f32, 12);
    }
    enc.set_bytes(p, 13);
    enc.dispatch_threadgroups(
        MTL::Size(chunk_stride, num_q_heads_ + 4u, 1), MTL::Size(tg_threads, 1, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4SparseQsaQkvPrepStore is inference-only");
  }

 private:
  uint32_t base_;
  uint32_t page_size_;
  uint32_t rope_dims_;
  uint32_t num_q_heads_;
  bool is_int8_;
  float eps_;
  float weight_offset_;
};

// ============================================================================
// 3. Qwen4SparseQsaPrefill (block_lists + MPP split/direct-store + optional reduce
//    with automatic non-NAX/non-Apple7 pure-SIMD fallback)
// ============================================================================
class Qwen4SparseQsaPrefill final : public UnaryPrimitive {
 public:
  Qwen4SparseQsaPrefill(
      Stream stream,
      uint32_t base,
      uint32_t rows,
      uint32_t group,
      uint32_t page_size,
      uint32_t ratio,
      uint32_t topk,
      bool is_int8,
      bool is_sparse,
      bool has_gate,
      float scale,
      uint32_t split_base,
      uint32_t split_rows)
      : UnaryPrimitive(stream),
        base_(base),
        rows_(rows),
        group_(group),
        page_size_(page_size),
        ratio_(ratio),
        topk_(topk),
        is_int8_(is_int8),
        is_sparse_(is_sparse),
        has_gate_(has_gate),
        scale_(scale),
        split_base_(split_base),
        split_rows_(split_rows),
        allow_nax_(!force_non_nax_env()) {}

  Qwen4SparseQsaPrefill(
      Stream stream,
      uint32_t base,
      uint32_t rows,
      uint32_t group,
      uint32_t page_size,
      uint32_t ratio,
      uint32_t topk,
      bool is_int8,
      bool is_sparse,
      bool has_gate,
      float scale)
      : Qwen4SparseQsaPrefill(
            stream,
            base,
            rows,
            group,
            page_size,
            ratio,
            topk,
            is_int8,
            is_sparse,
            has_gate,
            scale,
            base,
            rows) {}

  DEFINE_NAME(Qwen4SparseQsaPrefill)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Qwen4SparseQsaPrefill&>(other);
    return base_ == o.base_ && rows_ == o.rows_ && group_ == o.group_ &&
        page_size_ == o.page_size_ && ratio_ == o.ratio_ && topk_ == o.topk_ &&
        is_int8_ == o.is_int8_ && is_sparse_ == o.is_sparse_ &&
        has_gate_ == o.has_gate_ && scale_ == o.scale_ &&
        split_base_ == o.split_base_ && split_rows_ == o.split_rows_ &&
        allow_nax_ == o.allow_nax_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {Shape{1, static_cast<int>(rows_), static_cast<int>(2u * group_ * 256u)}};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4SparseQsaPrefill requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Input layout:
    //   0: q_staged [2, chunk_stride, 12, 256] bf16
    //   1: k_pool   [pool_blocks, 2, page_size, 256] int8/bf16
    //   2: v_pool   [pool_blocks, 2, page_size, 256] int8/bf16
    //   3: block_table [max_pages] int32
    //   optional: k_scales, v_scales (if is_int8_)
    //   optional: selected, query_ends (if is_sparse_)
    //   optional: qg (if has_gate_)
    size_t idx = 0;
    const array q_staged =
        metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    const array& k_pool = inputs[idx++];
    const array& v_pool = inputs[idx++];
    const array block_table =
        metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    const array* k_scales = is_int8_ ? &inputs[idx++] : nullptr;
    const array* v_scales = is_int8_ ? &inputs[idx++] : nullptr;
    array selected = is_sparse_
        ? metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc)
        : array({1}, int32, nullptr, {});
    array query_ends = is_sparse_
        ? metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc)
        : array({1}, int32, nullptr, {});
    array qg = has_gate_
        ? metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc)
        : array({1}, bfloat16, nullptr, {});

    out.set_data(allocator::malloc(out.nbytes()));

    const uint32_t chunk_stride = static_cast<uint32_t>(q_staged.shape(1));
    const uint32_t tile_rows = (group_ == 8u) ? 4u : 8u;
    const uint32_t total_tiles = (rows_ + tile_rows - 1u) / tile_rows;
    const uint32_t total_blocks = (base_ + rows_ + ratio_ - 1u) / ratio_;
    const uint32_t block_stride = is_sparse_
        ? std::min(total_blocks, tile_rows * (topk_ + 1u))
        : 0u;
    const uint32_t pool_blocks = static_cast<uint32_t>(k_pool.shape(0));
    const uint32_t max_pages = static_cast<uint32_t>(block_table.size());
    const uint32_t dummy_u32 = 0u;
    const float dummy_f32 = 0.0f;

    array entries = is_sparse_
        ? make_temp_array(
              enc,
              Shape{static_cast<int>(total_tiles), static_cast<int>(std::max(1u, block_stride))},
              uint32)
        : make_temp_array(enc, Shape{1}, uint32);
    array counts = is_sparse_
        ? make_temp_array(enc, Shape{static_cast<int>(total_tiles)}, uint32)
        : make_temp_array(enc, Shape{1}, uint32);

    if (is_sparse_) {
      Qwen4SparseBlockListParams bp{};
      bp.rows = rows_;
      bp.topk = topk_;
      bp.total_blocks = total_blocks;
      bp.block_stride = std::max(1u, block_stride);
      bp.ratio = ratio_;
      bp.tile_rows = tile_rows;

      auto* bl_pipe =
          get_cached_pipe(d, "sparse_qsa", "qwen4_sparse_block_lists");
      const uint32_t bl_threads =
          require_tg_threads(bl_pipe, 256u, "qwen4_sparse_block_lists");
      enc.set_compute_pipeline_state(bl_pipe);
      enc.set_input_array(selected, 0);
      enc.set_input_array(query_ends, 1);
      enc.set_output_array(entries, 2);
      enc.set_output_array(counts, 3);
      enc.set_bytes(bp, 4);
      enc.dispatch_threadgroups(
          MTL::Size(total_tiles, 1, 1), MTL::Size(bl_threads, 1, 1));
    }

    const bool use_mpp = sparse_qsa_mpp_supported(d, group_, allow_nax_);
    const uint32_t num_q_heads = 2u * group_;
    const uint32_t tile_m = tile_rows * group_;
    uint32_t splits = 1u;
    if (use_mpp) {
      const uint32_t sched_tiles = (split_rows_ + tile_rows - 1u) / tile_rows;
      const uint32_t sched_total_blocks =
          (split_base_ + split_rows_ + ratio_ - 1u) / ratio_;
      const uint32_t sched_block_stride = is_sparse_
          ? std::min(sched_total_blocks, tile_rows * (topk_ + 1u))
          : 0u;
      const uint32_t cores = dynamic_gpu_cores();
      const uint32_t base_tgs = sched_tiles * 2u;
      const uint32_t target_tgs = 4u * cores;
      const uint32_t max_entries =
          sched_block_stride ? sched_block_stride : sched_total_blocks;
      const uint32_t max_splits_work = std::max(1u, max_entries / 48u);
      const uint32_t desired = (base_tgs >= target_tgs)
          ? 1u
          : ((target_tgs + base_tgs - 1u) / base_tgs);
      splits = std::clamp(desired, 1u, std::min<uint32_t>(max_splits_work, 32u));
    }

    Qwen4SparseAttnParams ap{};
    ap.base = base_;
    ap.rows = rows_;
    ap.chunk_stride = chunk_stride;
    ap.kv_heads = 2u;
    ap.page_size = page_size_;
    ap.total_blocks = total_blocks;
    ap.block_stride = block_stride;
    ap.split_count = splits;
    ap.total_tiles = total_tiles;
    ap.has_gate = has_gate_ ? 1u : 0u;
    ap.gate_stride = num_q_heads * 512u;
    ap.scale = scale_;
    ap.pool_blocks = pool_blocks;
    ap.max_pages = max_pages;

    if (!use_mpp) {
      // Non-NAX / non-Apple7 pure-SIMD fallback.
      const char* simd_name = sparse_qsa_simd_symbol(group_, is_int8_);
      auto* simd_pipe = get_cached_pipe(d, "sparse_qsa", simd_name);
      const uint32_t simd_threads =
          require_tg_threads(simd_pipe, 256u, simd_name);
      enc.set_compute_pipeline_state(simd_pipe);
      enc.set_input_array(q_staged, 0);
      bind_pool_input_zero_budget(enc, k_pool, 1);
      bind_pool_input_zero_budget(enc, v_pool, 2);
      if (is_int8_) {
        bind_pool_input_zero_budget(enc, *k_scales, 3);
        bind_pool_input_zero_budget(enc, *v_scales, 4);
      } else {
        enc.set_bytes(dummy_f32, 3);
        enc.set_bytes(dummy_f32, 4);
      }
      enc.set_input_array(block_table, 5);
      enc.set_input_array(entries, 6);
      enc.set_input_array(counts, 7);
      if (has_gate_) {
        enc.set_input_array(qg, 8);
      } else {
        enc.set_bytes(dummy_u32, 8);
      }
      enc.set_output_array(out, 9);
      enc.set_bytes(ap, 10);
      enc.dispatch_threadgroups(
          MTL::Size(num_q_heads, rows_, 1), MTL::Size(simd_threads, 1, 1));
      return;
    }

    const char* split_name = (group_ == 8u)
        ? (is_int8_ ? "qwen4_sparse_attn_q8_split_kv2_g8_d256"
                    : "qwen4_sparse_attn_bf16_split_kv2_g8_d256")
        : (is_int8_ ? "qwen4_sparse_attn_q8_split_kv2_g12_d256"
                    : "qwen4_sparse_attn_bf16_split_kv2_g12_d256");
    auto* split_pipe = get_cached_pipe(d, "sparse_qsa", split_name);
    const uint32_t desired_split_threads =
        (group_ == 8u && is_int8_) ? 128u : 256u;
    const uint32_t split_threads =
        require_tg_threads(split_pipe, desired_split_threads, split_name);

    if (splits == 1u) {
      // Direct-store fast path: skips partials, stats, and reduce dispatch.
      enc.set_compute_pipeline_state(split_pipe);
      enc.set_input_array(q_staged, 0);
      bind_pool_input_zero_budget(enc, k_pool, 1);
      bind_pool_input_zero_budget(enc, v_pool, 2);
      if (is_int8_) {
        bind_pool_input_zero_budget(enc, *k_scales, 3);
        bind_pool_input_zero_budget(enc, *v_scales, 4);
      } else {
        enc.set_bytes(dummy_f32, 3);
        enc.set_bytes(dummy_f32, 4);
      }
      enc.set_input_array(block_table, 5);
      enc.set_input_array(entries, 6);
      enc.set_input_array(counts, 7);
      if (has_gate_) {
        enc.set_input_array(qg, 8);
      } else {
        enc.set_bytes(dummy_u32, 8);
      }
      enc.set_output_array(out, 9);
      enc.set_bytes(dummy_f32, 10);
      enc.set_bytes(dummy_f32, 11);
      enc.set_bytes(ap, 12);
      enc.dispatch_threadgroups(
          MTL::Size(2, total_tiles, 1), MTL::Size(split_threads, 1, 1));
      return;
    }

    const int total_slots = static_cast<int>(2u * total_tiles * splits);
    array partials = make_temp_array(
        enc, Shape{total_slots, static_cast<int>(tile_m), 256}, float32);
    array statistics = make_temp_array(
        enc, Shape{total_slots, static_cast<int>(tile_m), 2}, float32);

    enc.set_compute_pipeline_state(split_pipe);
    enc.set_input_array(q_staged, 0);
    bind_pool_input_zero_budget(enc, k_pool, 1);
    bind_pool_input_zero_budget(enc, v_pool, 2);
    if (is_int8_) {
      bind_pool_input_zero_budget(enc, *k_scales, 3);
      bind_pool_input_zero_budget(enc, *v_scales, 4);
    } else {
      enc.set_bytes(dummy_f32, 3);
      enc.set_bytes(dummy_f32, 4);
    }
    enc.set_input_array(block_table, 5);
    enc.set_input_array(entries, 6);
    enc.set_input_array(counts, 7);
    enc.set_bytes(dummy_u32, 8);
    enc.set_bytes(dummy_u32, 9);
    enc.set_output_array(partials, 10);
    enc.set_output_array(statistics, 11);
    enc.set_bytes(ap, 12);
    enc.dispatch_threadgroups(
        MTL::Size(2, total_tiles, splits), MTL::Size(split_threads, 1, 1));

    const char* reduce_name = (group_ == 8u)
        ? "qwen4_sparse_attn_reduce_kv2_g8_d256"
        : "qwen4_sparse_attn_reduce_kv2_g12_d256";
    auto* reduce_pipe = get_cached_pipe(d, "sparse_qsa", reduce_name);
    const uint32_t reduce_threads =
        require_tg_threads(reduce_pipe, 256u, reduce_name);
    enc.set_compute_pipeline_state(reduce_pipe);
    enc.set_input_array(partials, 0);
    enc.set_input_array(statistics, 1);
    enc.set_input_array(counts, 2);
    if (has_gate_) {
      enc.set_input_array(qg, 3);
    } else {
      enc.set_bytes(dummy_u32, 3);
    }
    enc.set_output_array(out, 4);
    enc.set_bytes(ap, 5);
    enc.dispatch_threadgroups(
        MTL::Size(2, tile_m, total_tiles), MTL::Size(reduce_threads, 1, 1));
  }

 private:
  uint32_t base_;
  uint32_t rows_;
  uint32_t group_;
  uint32_t page_size_;
  uint32_t ratio_;
  uint32_t topk_;
  bool is_int8_;
  bool is_sparse_;
  bool has_gate_;
  float scale_;
  uint32_t split_base_;
  uint32_t split_rows_;
  bool allow_nax_;
};

// ============================================================================
// 4. Qwen4PrefillInt8Quantize (shared per-64 INT8 activation quantizer)
// ============================================================================
class Qwen4PrefillInt8Quantize final : public fast::Custom {
 public:
  explicit Qwen4PrefillInt8Quantize(Stream stream)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("Qwen4PrefillInt8Quantize has no fallback");
        }) {}

  DEFINE_NAME(Qwen4PrefillInt8Quantize)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int k = inputs[0].shape(-1);
    const int m = static_cast<int>(inputs[0].size() / k);
    const int m_pad = ((m + 31) / 32) * 32;
    return {Shape{m_pad, k}, Shape{k / 64, m_pad}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PrefillInt8Quantize requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const array x = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const uint32_t K = static_cast<uint32_t>(x.shape(-1));
    const uint32_t M = static_cast<uint32_t>(x.size() / K);
    const uint32_t M_pad = ((M + 31u) / 32u) * 32u;

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));

    Qwen4Int8QuantParams qp{M, M_pad, K, 0u};
    auto* pipe =
        get_cached_pipe(d, "dense_int8_nax", "qwen4_prefill_int8_quantize");
    require_tg_threads(pipe, 128u, "qwen4_prefill_int8_quantize");
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(qp, 3);
    enc.dispatch_threadgroups(
        MTL::Size(K / 64u, M_pad / 4u, 1), MTL::Size(32, 4, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4PrefillInt8Quantize is inference-only");
  }
};

// ============================================================================
// 5. Qwen4DenseInt8Nax (Apple10+ INT8-act NAX Q8_0 GEMM, standalone or shared)
// ============================================================================
class Qwen4DenseInt8Nax final : public UnaryPrimitive {
 public:
  Qwen4DenseInt8Nax(
      Stream stream,
      bool prequantized,
      uint32_t rows,
      int epilogue,
      int out_ndim)
      : UnaryPrimitive(stream),
        prequantized_(prequantized),
        rows_(rows),
        epilogue_(epilogue),
        out_ndim_(out_ndim) {}

  DEFINE_NAME(Qwen4DenseInt8Nax)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Qwen4DenseInt8Nax&>(other);
    return prequantized_ == o.prequantized_ && rows_ == o.rows_ &&
        epilogue_ == o.epilogue_ && out_ndim_ == o.out_ndim_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (prequantized_) {
      const int n = inputs[2].shape(0);
      if (out_ndim_ == 3) {
        return {Shape{1, static_cast<int>(rows_), n}};
      }
      return {Shape{static_cast<int>(rows_), n}};
    }
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4DenseInt8Nax requires Apple10+ Metal 4 NAX");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Normalize all inputs strictly BEFORE binding pipelines/buffers.
    const bool has_aux = (epilogue_ == 2);
    array xq(Shape{1}, int8, nullptr, {});
    array x_sa(Shape{1}, float32, nullptr, {});
    array w(Shape{1}, uint32, nullptr, {});
    array scales(Shape{1}, float16, nullptr, {});
    array aux(Shape{1}, bfloat16, nullptr, {});
    array x_raw(Shape{1}, bfloat16, nullptr, {});

    uint32_t M = 0u;
    uint32_t M_pad = 0u;
    uint32_t K = 0u;
    uint32_t N = 0u;

    if (prequantized_) {
      xq = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
      x_sa = metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
      w = metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
      scales = metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
      if (has_aux) {
        aux = metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
      }
      M = rows_;
      M_pad = static_cast<uint32_t>(xq.shape(0));
      K = static_cast<uint32_t>(xq.shape(1));
      N = static_cast<uint32_t>(w.shape(0));
    } else {
      x_raw = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
      w = metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
      scales = metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
      if (has_aux) {
        aux = metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
      }
      K = static_cast<uint32_t>(x_raw.shape(-1));
      M = static_cast<uint32_t>(x_raw.size() / K);
      M_pad = ((M + 31u) / 32u) * 32u;
      N = static_cast<uint32_t>(w.shape(0));
      xq = make_temp_array(
          enc, Shape{static_cast<int>(M_pad), static_cast<int>(K)}, int8);
      x_sa = make_temp_array(
          enc, Shape{static_cast<int>(K / 64u), static_cast<int>(M_pad)}, float32);
    }

    out.set_data(allocator::malloc(out.nbytes()));

    if (!prequantized_) {
      Qwen4Int8QuantParams qp{M, M_pad, K, 0u};
      auto* q_pipe =
          get_cached_pipe(d, "dense_int8_nax", "qwen4_prefill_int8_quantize");
      require_tg_threads(q_pipe, 128u, "qwen4_prefill_int8_quantize");
      enc.set_compute_pipeline_state(q_pipe);
      enc.set_input_array(x_raw, 0);
      enc.set_output_array(xq, 1);
      enc.set_output_array(x_sa, 2);
      enc.set_bytes(qp, 3);
      enc.dispatch_threadgroups(
          MTL::Size(K / 64u, M_pad / 4u, 1), MTL::Size(32, 4, 1));
    }

    const char* gemm_name = (epilogue_ == 1)
        ? "qwen4_q8_prefill_int8_nax_bf16_silu_div4"
        : (epilogue_ == 2 ? "qwen4_q8_prefill_int8_nax_bf16_swiglu"
                          : "qwen4_q8_prefill_int8_nax_bf16");
    auto* g_pipe = get_cached_pipe(d, "dense_int8_nax", gemm_name);
    const uint32_t gemm_threads = require_tg_threads(g_pipe, 64u, gemm_name);

    Qwen4Int8GemmParams gp{};
    gp.M = M;
    gp.M_pad = M_pad;
    gp.N = N;
    gp.K = K;
    gp.epilogue = static_cast<uint32_t>(epilogue_);

    const uint32_t col_tiles = N / 64u;
    const uint32_t row_tiles = (M + 31u) / 32u;
    const uint32_t total_tiles = col_tiles * row_tiles;
    const uint32_t walk = 16u;
    const uint32_t grid_y = (total_tiles + walk - 1u) / walk;
    const uint32_t dummy_u32 = 0u;

    enc.set_compute_pipeline_state(g_pipe);
    enc.set_input_array(xq, 0);
    enc.set_input_array(x_sa, 1);
    bind_large_weight_budget(enc, w, 2);
    enc.set_input_array(scales, 3);
    enc.set_output_array(out, 4);
    if (has_aux) {
      enc.set_input_array(aux, 5);
    } else {
      enc.set_bytes(dummy_u32, 5);
    }
    enc.set_bytes(gp, 6);
    enc.dispatch_threadgroups(
        MTL::Size(walk, grid_y, 1), MTL::Size(gemm_threads, 1, 1));
  }

 private:
  bool prequantized_;
  uint32_t rows_;
  int epilogue_;
  int out_ndim_;
};

// ============================================================================
// 6. Qwen4GdnPrefill (AOT 3-dispatch: prologue_conv + 16-row scan + in-place tail)
// ============================================================================
class Qwen4GdnPrefill final : public fast::Custom {
 public:
  Qwen4GdnPrefill(
      Stream stream,
      uint32_t hk,
      uint32_t hv,
      bool tiled_heads,
      bool has_state,
      bool has_history,
      bool sigmoid_gate,
      bool a_is_bf16,
      float eps,
      bool force_non_nax = false,
      uint32_t ckpt_row = 0u)
      : Custom(
            stream,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error("Qwen4GdnPrefill has no fallback");
            }),
        hk_(hk),
        hv_(hv),
        tiled_heads_(tiled_heads),
        has_state_(has_state),
        has_history_(has_history),
        sigmoid_gate_(sigmoid_gate),
        a_is_bf16_(a_is_bf16),
        eps_(eps),
        force_non_nax_(force_non_nax || force_non_nax_env()),
        ckpt_row_(ckpt_row) {}

  DEFINE_NAME(Qwen4GdnPrefill)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Qwen4GdnPrefill&>(other);
    return hk_ == o.hk_ && hv_ == o.hv_ && tiled_heads_ == o.tiled_heads_ &&
        has_state_ == o.has_state_ && has_history_ == o.has_history_ &&
        sigmoid_gate_ == o.sigmoid_gate_ && a_is_bf16_ == o.a_is_bf16_ &&
        eps_ == o.eps_ && force_non_nax_ == o.force_non_nax_ &&
        ckpt_row_ == o.ckpt_row_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int T = inputs[0].shape(1);
    const int W = inputs[0].shape(2);
    std::vector<Shape> out{
        Shape{1, T, static_cast<int>(hv_ * 128u)},
        Shape{1, static_cast<int>(hv_), 128, 128},
        Shape{3, W},
    };
    if (ckpt_row_ > 0u) {
      out.push_back(Shape{1, static_cast<int>(hv_), 128, 128});
      out.push_back(Shape{3, W});
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnPrefill requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Input layout:
    //   0: qkv [1, T, 10240] bf16 (strided views allowed)
    //   1: z   [1, T, 6144]  bf16 (strided views allowed)
    //   2: a   [1, T, 48]    bf16 or f32 (strided views allowed)
    //   3: b   [1, T, 48]    bf16 or f32 (strided views allowed)
    //   4: conv_w [10240, 4] f32
    //   5: scale  [48]       f32
    //   6: dt     [48]       f32
    //   7: norm_w [128]      f32
    //   optional: state_in   [1, 48, 128, 128] f32 (if has_state_)
    //   optional: history_in [3, 10240] or [1, 3, 10240] bf16 (if has_history_)
    const int T = inputs[0].shape(1);
    auto copy_contiguous = [&](const array& x) -> array {
      array copy(x.shape(), x.dtype(), nullptr, {});
      copy_gpu(x, copy, CopyType::General, s);
      enc.add_temporary(copy);
      return copy;
    };
    auto strided_row = [&](const array& x, bool require_align8) -> array {
      if (x.strides(2) == 1 && (T == 1 || x.strides(1) >= 0) &&
          (!require_align8 || (x.offset() & 7) == 0)) {
        return x;
      }
      return copy_contiguous(x);
    };

    const array bound_qkv = strided_row(inputs[0], /*require_align8=*/true);
    const array bound_z = strided_row(inputs[1], /*require_align8=*/true);
    const array bound_a = strided_row(inputs[2], /*require_align8=*/false);
    const array bound_b = strided_row(inputs[3], /*require_align8=*/false);
    const array bound_conv_w =
        metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
    const array bound_scale =
        metal_helpers::ensure_aligned_contiguous(inputs[5], s, enc);
    const array bound_dt =
        metal_helpers::ensure_aligned_contiguous(inputs[6], s, enc);
    const array bound_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[7], s, enc);

    size_t opt_idx = 8;
    array bound_state = [&]() -> array {
      if (!has_state_) {
        return make_temp_array(enc, Shape{1}, float32);
      }
      const array& st = inputs[opt_idx++];
      return metal_helpers::ensure_aligned_contiguous(st, s, enc);
    }();

    uint32_t hist_stride_r = 0u;
    array bound_hist = [&]() -> array {
      if (!has_history_) {
        return make_temp_array(enc, Shape{1}, bfloat16);
      }
      const array& h = inputs[opt_idx++];
      const int r_axis = (h.ndim() == 3) ? 1 : 0;
      const int c_axis = (h.ndim() == 3) ? 2 : 1;
      const array bh =
          (h.strides(c_axis) == 1 && h.strides(r_axis) >= 0 && (h.offset() & 7) == 0)
          ? h
          : copy_contiguous(h);
      hist_stride_r = static_cast<uint32_t>(bh.strides(r_axis));
      return bh;
    }();

    const bool want_ckpt = (ckpt_row_ > 0u);
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    outputs[2].set_data(allocator::malloc(outputs[2].nbytes()));
    if (want_ckpt) {
      outputs[3].set_data(allocator::malloc(outputs[3].nbytes()));
      outputs[4].set_data(allocator::malloc(outputs[4].nbytes()));
    }

    array qn = make_temp_array(
        enc, Shape{T, static_cast<int>(hk_), 128}, bfloat16);
    array kn = make_temp_array(
        enc, Shape{T, static_cast<int>(hk_), 128}, bfloat16);
    array v_out = make_temp_array(
        enc, Shape{T, static_cast<int>(hv_), 128}, bfloat16);
    array g = make_temp_array(
        enc, Shape{T, static_cast<int>(hv_)}, float32);
    array beta = make_temp_array(
        enc, Shape{T, static_cast<int>(hv_)}, float32);

    const bool use_wy_nax =
        !force_non_nax_ && (T >= 64) && gdn_wy_nax_supported(d, want_ckpt);

    Qwen4GdnPrefillParams p{};
    p.T = static_cast<uint32_t>(T);
    p.hk = hk_;
    p.hv = hv_;
    p.tiled_heads = tiled_heads_ ? 1u : 0u;
    p.has_state = has_state_ ? 1u : 0u;
    p.has_history = has_history_ ? 1u : 0u;
    p.sigmoid_gate = sigmoid_gate_ ? 1u : 0u;
    p.qkv_stride_t = static_cast<uint32_t>(bound_qkv.strides(1));
    p.hist_stride_r = hist_stride_r;
    p.a_stride_t = static_cast<uint32_t>(bound_a.strides(1));
    p.b_stride_t = static_cast<uint32_t>(bound_b.strides(1));
    p.z_stride_t = static_cast<uint32_t>(bound_z.strides(1));
    p.a_is_bf16 = a_is_bf16_ ? 1u : 0u;
    p.eps = eps_;
    p.use_wy_nax = use_wy_nax ? 1u : 0u;
    p.ckpt_row = ckpt_row_;

    const size_t Tu = static_cast<size_t>(T);
    const size_t Hku = static_cast<size_t>(hk_);
    const size_t Hvu = static_cast<size_t>(hv_);

    // Stage 1: prologue_conv (16-token rolling bfloat4 tile per simdgroup)
    constexpr size_t kGdnPrologueTileT = 16;
    const char* pro_sym = want_ckpt ? "qwen4_gdn_prefill_prologue_conv_ckpt"
                                    : "qwen4_gdn_prefill_prologue_conv";
    auto* pro_pipe = get_cached_pipe(d, "gdn_prefill", pro_sym);
    const uint32_t pro_threads = clamp_tg_threads(pro_pipe, 256u);
    const size_t num_t_tiles = (Tu + kGdnPrologueTileT - 1) / kGdnPrologueTileT;
    const size_t pro_total =
        std::max((2 * Hku + Hvu) * num_t_tiles * 32, Tu * Hvu);
    enc.set_compute_pipeline_state(pro_pipe);
    enc.set_input_array(bound_qkv, 0);
    enc.set_input_array(bound_conv_w, 1);
    enc.set_input_array(bound_hist, 2);
    enc.set_input_array(bound_a, 3);
    enc.set_input_array(bound_b, 4);
    enc.set_input_array(bound_scale, 5);
    enc.set_input_array(bound_dt, 6);
    enc.set_output_array(qn, 7);
    enc.set_output_array(kn, 8);
    enc.set_output_array(v_out, 9);
    enc.set_output_array(g, 10);
    enc.set_output_array(beta, 11);
    enc.set_output_array(outputs[2], 12);
    enc.set_bytes(p, 13);
    if (want_ckpt) {
      enc.set_output_array(outputs[4], 14);
    }
    enc.dispatch_threadgroups(
        MTL::Size((pro_total + pro_threads - 1) / pro_threads, 1, 1),
        MTL::Size(pro_threads, 1, 1));

    // Stage 2: Single-kernel 4-SG Associative K-Split WY NAX (BT=16, v_slices=4
    // -> 128 TGs for Hv=32, 192 TGs for Hv=48, fused 32x32x32 / 32x32x16 NAX,
    // zero K_sh/W_sh/temp DRAM) on Apple10+ for T >= 64; sequential scan otherwise.
    if (use_wy_nax) {
      const char* wy_sym = want_ckpt ? "qwen4_gdn_prefill_wy_scan_nax_ckpt"
                                     : "qwen4_gdn_prefill_wy_scan_nax";
      auto* wy_scan_pipe = get_cached_pipe(d, "gdn_prefill", wy_sym);
      require_tg_threads(wy_scan_pipe, 128u, wy_sym);
      enc.set_compute_pipeline_state(wy_scan_pipe);
      enc.set_input_array(qn, 0);
      enc.set_input_array(kn, 1);
      enc.set_input_array(v_out, 2);
      enc.set_input_array(g, 3);
      enc.set_input_array(beta, 4);
      enc.set_input_array(bound_state, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_output_array(outputs[1], 7);
      enc.set_bytes(p, 8);
      if (want_ckpt) {
        enc.set_output_array(outputs[3], 9);
      }
      enc.dispatch_threadgroups(
          MTL::Size(1, 4, Hvu), MTL::Size(32, 4, 1));
    } else {
      const char* scan_sym = want_ckpt ? "qwen4_gdn_prefill_scan_ckpt"
                                       : "qwen4_gdn_prefill_scan";
      auto* scan_pipe = get_cached_pipe(d, "gdn_prefill", scan_sym);
      const uint32_t scan_threads = require_tg_threads(scan_pipe, 128u, scan_sym);
      enc.set_compute_pipeline_state(scan_pipe);
      enc.set_input_array(qn, 0);
      enc.set_input_array(kn, 1);
      enc.set_input_array(v_out, 2);
      enc.set_input_array(g, 3);
      enc.set_input_array(beta, 4);
      enc.set_input_array(bound_state, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_output_array(outputs[1], 7);
      enc.set_bytes(p, 8);
      if (want_ckpt) {
        enc.set_output_array(outputs[3], 9);
      }
      enc.dispatch_threadgroups(
          MTL::Size(Hvu * 8, 1, 1), MTL::Size(scan_threads, 1, 1));
    }

    // Stage 3: in-place RMSNorm (FP32 norm_w) + sigmoid/silu gate
    auto* tail_pipe =
        get_cached_pipe(d, "gdn_prefill", "qwen4_gdn_prefill_tail");
    const uint32_t tail_threads = clamp_tg_threads(tail_pipe, 256u);
    const size_t tail_total = Tu * Hvu * 32;
    enc.set_compute_pipeline_state(tail_pipe);
    enc.set_output_array(outputs[0], 0);
    enc.set_input_array(bound_z, 1);
    enc.set_input_array(bound_norm_w, 2);
    enc.set_bytes(p, 3);
    enc.dispatch_threadgroups(
        MTL::Size((tail_total + tail_threads - 1) / tail_threads, 1, 1),
        MTL::Size(tail_threads, 1, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnPrefill is inference-only");
  }

 private:
  uint32_t hk_;
  uint32_t hv_;
  bool tiled_heads_;
  bool has_state_;
  bool has_history_;
  bool sigmoid_gate_;
  bool a_is_bf16_;
  float eps_;
  bool force_non_nax_;
  uint32_t ckpt_row_;
};

// ============================================================================
// Wave-3 Stage 1C Shared ABIs & Helpers
// ============================================================================
struct Qwen4PleTreeParams {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t hc_count;
  uint32_t kernel_size;
  uint32_t dilation;
  uint32_t has_history;
  uint32_t fuse_residual;
  uint32_t emit_conv_in;
  float eps;
  float weight_offset;
  uint32_t pad[2];
};
static_assert(sizeof(Qwen4PleTreeParams) == 48, "Qwen4PleTreeParams ABI");

struct Qwen4QsaQkvPrepIndexedParams {
  uint32_t rows;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t page_size;
  uint32_t rope_dims;
  uint32_t is_int8;
  uint32_t has_cos_sin;
  uint32_t slot_is_i64;
  uint32_t q_norm_is_bf16;
  uint32_t k_norm_is_bf16;
  uint32_t pool_blocks;
  uint32_t qg_stride;
  float eps;
  float weight_offset;
  uint32_t pad0;
  float inv_freq_hi[128];
  float inv_freq_lo[128];
};
static_assert(
    sizeof(Qwen4QsaQkvPrepIndexedParams) == 1088,
    "Qwen4QsaQkvPrepIndexedParams ABI");

struct Qwen4BlockIndexerQPrepParams {
  uint32_t rows;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t rope_dims;
  uint32_t has_cos_sin;
  uint32_t has_positions;
  uint32_t norm_w_is_bf16;
  int32_t base_pos;
  float eps;
  float weight_offset;
  uint32_t pad[2];
  float inv_freq_hi[128];
  float inv_freq_lo[128];
};
static_assert(
    sizeof(Qwen4BlockIndexerQPrepParams) == 1072,
    "Qwen4BlockIndexerQPrepParams ABI");

struct Qwen4BlockIndexerKPoolParams {
  uint32_t num_blocks;
  uint32_t k_in_rows;
  uint32_t ratio;
  uint32_t head_dim;
  uint32_t rope_dims;
  uint32_t has_row_indices;
  uint32_t has_cos_sin;
  uint32_t has_positions;
  uint32_t norm_w_is_bf16;
  uint32_t write_out_keys;
  uint32_t write_plane;
  uint32_t slot_is_i64;
  uint32_t plane_capacity_rows;
  int32_t base_pos;
  float eps;
  float weight_offset;
  float inv_freq_hi[128];
  float inv_freq_lo[128];
};
static_assert(
    sizeof(Qwen4BlockIndexerKPoolParams) == 1088,
    "Qwen4BlockIndexerKPoolParams ABI");

inline void fill_rope_inv_freq(
    float* hi,
    float* lo,
    uint32_t rope_dims,
    float rope_theta) {
  std::memset(hi, 0, 128u * sizeof(float));
  std::memset(lo, 0, 128u * sizeof(float));
  if (rope_dims == 0u || rope_theta <= 0.0f) {
    return;
  }
  const uint32_t half = std::min<uint32_t>(rope_dims >> 1u, 128u);
  const double theta_d = static_cast<double>(rope_theta);
  const double dims_d = static_cast<double>(rope_dims);
  for (uint32_t j = 0u; j < half; ++j) {
    const double inv =
        1.0 / std::pow(theta_d, static_cast<double>(2u * j) / dims_d);
    const float h = static_cast<float>(inv);
    const float l = static_cast<float>(inv - static_cast<double>(h));
    hi[j] = h;
    lo[j] = l;
  }
}

// ============================================================================
// 7. Qwen4PleGateConvTree (1-dispatch fused Tree PLE + optional conv_in tape)
// ============================================================================
class Qwen4PleGateConvTree final : public fast::Custom {
 public:
  Qwen4PleGateConvTree(
      Stream stream,
      uint32_t hidden_size,
      uint32_t hc_count,
      uint32_t kernel_size,
      uint32_t dilation,
      float eps,
      float weight_offset,
      bool has_history,
      bool fuse_residual,
      bool emit_conv_in)
      : Custom(
            stream,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error("Qwen4PleGateConvTree has no fallback");
            }),
        hidden_size_(hidden_size),
        hc_count_(hc_count),
        kernel_size_(kernel_size),
        dilation_(dilation),
        eps_(eps),
        weight_offset_(weight_offset),
        has_history_(has_history),
        fuse_residual_(fuse_residual),
        emit_conv_in_(emit_conv_in) {}

  DEFINE_NAME(Qwen4PleGateConvTree)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const Qwen4PleGateConvTree&>(other);
    return hidden_size_ == o.hidden_size_ && hc_count_ == o.hc_count_ &&
        kernel_size_ == o.kernel_size_ && dilation_ == o.dilation_ &&
        eps_ == o.eps_ && weight_offset_ == o.weight_offset_ &&
        has_history_ == o.has_history_ && fuse_residual_ == o.fuse_residual_ &&
        emit_conv_in_ == o.emit_conv_in_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int width = static_cast<int>(hc_count_ * hidden_size_);
    const int rows = static_cast<int>(inputs[0].size() / static_cast<size_t>(width));
    std::vector<Shape> out{inputs[0].shape()};
    if (emit_conv_in_) {
      out.push_back(Shape{rows, width});
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PleGateConvTree requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Normalize all inputs strictly BEFORE binding pipelines/buffers.
    const array x = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array key = metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    const array value = metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
    const array norm_key_w =
        metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
    const array norm_query_w =
        metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
    const array norm_conv_w =
        metal_helpers::ensure_aligned_contiguous(inputs[5], s, enc);
    const array conv_w =
        metal_helpers::ensure_aligned_contiguous(inputs[6], s, enc);
    const array parent_idx =
        metal_helpers::ensure_aligned_contiguous(inputs[7], s, enc);
    array hist_in = has_history_
        ? metal_helpers::ensure_aligned_contiguous(inputs[8], s, enc)
        : make_temp_array(enc, Shape{1}, bfloat16);

    const uint32_t width = hc_count_ * hidden_size_;
    const uint32_t rows = static_cast<uint32_t>(x.size() / width);

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    if (emit_conv_in_) {
      outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
    }
    array dummy_conv_in = emit_conv_in_
        ? outputs[1]
        : make_temp_array(enc, Shape{1}, bfloat16);

    Qwen4PleTreeParams p{};
    p.rows = rows;
    p.hidden_size = hidden_size_;
    p.hc_count = hc_count_;
    p.kernel_size = kernel_size_;
    p.dilation = dilation_;
    p.has_history = has_history_ ? 1u : 0u;
    p.fuse_residual = fuse_residual_ ? 1u : 0u;
    p.emit_conv_in = emit_conv_in_ ? 1u : 0u;
    p.eps = eps_;
    p.weight_offset = weight_offset_;

    auto* pipe = get_cached_pipe(d, "ple", "qwen4_ple_gate_conv_tree_bf16");
    const uint32_t tg_threads =
        require_tg_threads(pipe, 256u, "qwen4_ple_gate_conv_tree_bf16");
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x, 0);
    enc.set_input_array(key, 1);
    enc.set_input_array(value, 2);
    enc.set_input_array(norm_key_w, 3);
    enc.set_input_array(norm_query_w, 4);
    enc.set_input_array(norm_conv_w, 5);
    enc.set_input_array(conv_w, 6);
    enc.set_input_array(hist_in, 7);
    enc.set_input_array(parent_idx, 8);
    enc.set_output_array(outputs[0], 9);
    if (emit_conv_in_) {
      enc.set_output_array(outputs[1], 10);
    } else {
      enc.set_output_array(dummy_conv_in, 10);
    }
    enc.set_bytes(p, 11);
    enc.dispatch_threadgroups(
        MTL::Size(hc_count_, rows, 1), MTL::Size(tg_threads, 1, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4PleGateConvTree is inference-only");
  }

 private:
  uint32_t hidden_size_;
  uint32_t hc_count_;
  uint32_t kernel_size_;
  uint32_t dilation_;
  float eps_;
  float weight_offset_;
  bool has_history_;
  bool fuse_residual_;
  bool emit_conv_in_;
};

// ============================================================================
// 8. Qwen4SparseQsaQkvPrepStoreIndexed (Decode & Tree QKV prep + paged store)
// ============================================================================
class Qwen4SparseQsaQkvPrepStoreIndexed final : public fast::Custom {
 public:
  Qwen4SparseQsaQkvPrepStoreIndexed(
      Stream stream,
      uint32_t num_q_heads,
      uint32_t num_kv_heads,
      uint32_t head_dim,
      uint32_t page_size,
      uint32_t rope_dims,
      float rope_theta,
      bool is_int8,
      bool has_cos_sin,
      float eps,
      float weight_offset)
      : Custom(
            stream,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error(
                  "Qwen4SparseQsaQkvPrepStoreIndexed has no fallback");
            }),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_dim_(head_dim),
        page_size_(page_size),
        rope_dims_(rope_dims),
        rope_theta_(rope_theta),
        is_int8_(is_int8),
        has_cos_sin_(has_cos_sin),
        eps_(eps),
        weight_offset_(weight_offset) {}

  DEFINE_NAME(Qwen4SparseQsaQkvPrepStoreIndexed)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const Qwen4SparseQsaQkvPrepStoreIndexed&>(other);
    return num_q_heads_ == o.num_q_heads_ && num_kv_heads_ == o.num_kv_heads_ &&
        head_dim_ == o.head_dim_ && page_size_ == o.page_size_ &&
        rope_dims_ == o.rope_dims_ && rope_theta_ == o.rope_theta_ &&
        is_int8_ == o.is_int8_ && has_cos_sin_ == o.has_cos_sin_ &&
        eps_ == o.eps_ && weight_offset_ == o.weight_offset_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int rows = static_cast<int>(
        inputs[1].size() / static_cast<size_t>(num_kv_heads_ * head_dim_));
    std::vector<Shape> out{
        Shape{1, static_cast<int>(num_q_heads_), rows, static_cast<int>(head_dim_)},
        inputs[6].shape(),
        inputs[7].shape(),
    };
    if (is_int8_) {
      out.push_back(inputs[inputs.size() - 2].shape());
      out.push_back(inputs[inputs.size() - 1].shape());
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4SparseQsaQkvPrepStoreIndexed requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    // Normalize read-only inputs strictly BEFORE binding pipelines/buffers.
    const array qg = metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array k_in = metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    const array v_in = metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
    const array q_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);
    const array k_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[4], s, enc);
    const array slot_mapping =
        metal_helpers::ensure_aligned_contiguous(inputs[5], s, enc);
    const array& k_pool_in = inputs[6];
    const array& v_pool_in = inputs[7];

    size_t idx = 8;
    array cos_tbl({1}, bfloat16, nullptr, {});
    array sin_tbl({1}, bfloat16, nullptr, {});
    array positions({1}, int32, nullptr, {});
    const bool need_positions = !has_cos_sin_ && (rope_dims_ > 0u);
    if (has_cos_sin_) {
      cos_tbl = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
      sin_tbl = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    } else if (need_positions) {
      positions = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    }
    const array* k_scales_in = is_int8_ ? &inputs[idx++] : nullptr;
    const array* v_scales_in = is_int8_ ? &inputs[idx++] : nullptr;

    const uint32_t rows =
        static_cast<uint32_t>(k_in.size() / (num_kv_heads_ * head_dim_));
    const uint32_t pool_blocks = static_cast<uint32_t>(k_pool_in.shape(0));

    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(k_pool_in);
    outputs[2].copy_shared_buffer(v_pool_in);
    if (is_int8_) {
      outputs[3].copy_shared_buffer(*k_scales_in);
      outputs[4].copy_shared_buffer(*v_scales_in);
    }

    Qwen4QsaQkvPrepIndexedParams p{};
    p.rows = rows;
    p.num_q_heads = num_q_heads_;
    p.num_kv_heads = num_kv_heads_;
    p.head_dim = head_dim_;
    p.page_size = page_size_;
    p.rope_dims = rope_dims_;
    p.is_int8 = is_int8_ ? 1u : 0u;
    p.has_cos_sin = has_cos_sin_ ? 1u : 0u;
    p.slot_is_i64 = (slot_mapping.dtype() == int64) ? 1u : 0u;
    p.q_norm_is_bf16 = (q_norm_w.dtype() == bfloat16) ? 1u : 0u;
    p.k_norm_is_bf16 = (k_norm_w.dtype() == bfloat16) ? 1u : 0u;
    p.pool_blocks = pool_blocks;
    p.qg_stride = num_q_heads_ * 2u * head_dim_;
    p.eps = eps_;
    p.weight_offset = weight_offset_;
    if (!has_cos_sin_) {
      fill_rope_inv_freq(p.inv_freq_hi, p.inv_freq_lo, rope_dims_, rope_theta_);
    }

    auto* pipe = get_cached_pipe(
        d, "sparse_qsa", "qwen4_qsa_qkv_prep_and_store_indexed");
    const uint32_t tg_threads = require_tg_threads(
        pipe, head_dim_, "qwen4_qsa_qkv_prep_and_store_indexed");
    const int32_t dummy_i32 = 0;
    const uint16_t dummy_u16 = 0u;
    const float dummy_f32 = 0.0f;

    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(qg, 0);
    enc.set_input_array(k_in, 1);
    enc.set_input_array(v_in, 2);
    enc.set_input_array(q_norm_w, 3);
    enc.set_input_array(k_norm_w, 4);
    if (need_positions) {
      enc.set_input_array(positions, 5);
    } else {
      enc.set_bytes(dummy_i32, 5);
    }
    if (has_cos_sin_) {
      enc.set_input_array(cos_tbl, 6);
      enc.set_input_array(sin_tbl, 7);
    } else {
      enc.set_bytes(dummy_u16, 6);
      enc.set_bytes(dummy_u16, 7);
    }
    enc.set_input_array(slot_mapping, 8);
    enc.set_output_array(outputs[0], 9);
    bind_inplace_pool_output(enc, outputs[1], 10);
    bind_inplace_pool_output(enc, outputs[2], 11);
    if (is_int8_) {
      bind_inplace_pool_output(enc, outputs[3], 12);
      bind_inplace_pool_output(enc, outputs[4], 13);
    } else {
      enc.set_bytes(dummy_f32, 12);
      enc.set_bytes(dummy_f32, 13);
    }
    enc.set_bytes(p, 14);
    enc.dispatch_threadgroups(
        MTL::Size(rows, num_q_heads_ + 2u * num_kv_heads_, 1),
        MTL::Size(tg_threads, 1, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4SparseQsaQkvPrepStoreIndexed is inference-only");
  }

 private:
  uint32_t num_q_heads_;
  uint32_t num_kv_heads_;
  uint32_t head_dim_;
  uint32_t page_size_;
  uint32_t rope_dims_;
  float rope_theta_;
  bool is_int8_;
  bool has_cos_sin_;
  float eps_;
  float weight_offset_;
};

// ============================================================================
// 9. Qwen4BlockIndexerQPrep (Fused QSA Indexer Q RMSNorm + 1D/mRoPE)
// ============================================================================
class Qwen4BlockIndexerQPrep final : public UnaryPrimitive {
 public:
  Qwen4BlockIndexerQPrep(
      Stream stream,
      uint32_t num_heads,
      uint32_t head_dim,
      int32_t base_pos,
      uint32_t rope_dims,
      float rope_theta,
      bool has_cos_sin,
      bool has_positions,
      float eps,
      float weight_offset)
      : UnaryPrimitive(stream),
        num_heads_(num_heads),
        head_dim_(head_dim),
        base_pos_(base_pos),
        rope_dims_(rope_dims),
        rope_theta_(rope_theta),
        has_cos_sin_(has_cos_sin),
        has_positions_(has_positions),
        eps_(eps),
        weight_offset_(weight_offset) {}

  DEFINE_NAME(Qwen4BlockIndexerQPrep)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const Qwen4BlockIndexerQPrep&>(other);
    return num_heads_ == o.num_heads_ && head_dim_ == o.head_dim_ &&
        base_pos_ == o.base_pos_ && rope_dims_ == o.rope_dims_ &&
        rope_theta_ == o.rope_theta_ && has_cos_sin_ == o.has_cos_sin_ &&
        has_positions_ == o.has_positions_ && eps_ == o.eps_ &&
        weight_offset_ == o.weight_offset_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int rows = static_cast<int>(
        inputs[0].size() / static_cast<size_t>(num_heads_ * head_dim_));
    return {Shape{rows, static_cast<int>(num_heads_), static_cast<int>(head_dim_)}};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4BlockIndexerQPrep requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const array iq_raw =
        metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array q_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    size_t idx = 2;
    array cos_tbl({1}, bfloat16, nullptr, {});
    array sin_tbl({1}, bfloat16, nullptr, {});
    array positions({1}, int32, nullptr, {});
    if (has_cos_sin_) {
      cos_tbl = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
      sin_tbl = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    } else if (has_positions_) {
      positions = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    }

    const uint32_t rows =
        static_cast<uint32_t>(iq_raw.size() / (num_heads_ * head_dim_));
    out.set_data(allocator::malloc(out.nbytes()));

    Qwen4BlockIndexerQPrepParams p{};
    p.rows = rows;
    p.num_heads = num_heads_;
    p.head_dim = head_dim_;
    p.rope_dims = rope_dims_;
    p.has_cos_sin = has_cos_sin_ ? 1u : 0u;
    p.has_positions = has_positions_ ? 1u : 0u;
    p.norm_w_is_bf16 = (q_norm_w.dtype() == bfloat16) ? 1u : 0u;
    p.base_pos = base_pos_;
    p.eps = eps_;
    p.weight_offset = weight_offset_;
    if (!has_cos_sin_) {
      fill_rope_inv_freq(p.inv_freq_hi, p.inv_freq_lo, rope_dims_, rope_theta_);
    }

    auto* pipe =
        get_cached_pipe(d, "sparse_qsa", "qwen4_block_indexer_q_prep");
    const uint32_t tg_threads =
        require_tg_threads(pipe, head_dim_, "qwen4_block_indexer_q_prep");
    const int32_t dummy_i32 = 0;
    const uint16_t dummy_u16 = 0u;

    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(iq_raw, 0);
    enc.set_input_array(q_norm_w, 1);
    if (!has_cos_sin_ && has_positions_) {
      enc.set_input_array(positions, 2);
    } else {
      enc.set_bytes(dummy_i32, 2);
    }
    if (has_cos_sin_) {
      enc.set_input_array(cos_tbl, 3);
      enc.set_input_array(sin_tbl, 4);
    } else {
      enc.set_bytes(dummy_u16, 3);
      enc.set_bytes(dummy_u16, 4);
    }
    enc.set_output_array(out, 5);
    enc.set_bytes(p, 6);
    enc.dispatch_threadgroups(
        MTL::Size(rows, num_heads_, 1), MTL::Size(tg_threads, 1, 1));
  }

 private:
  uint32_t num_heads_;
  uint32_t head_dim_;
  int32_t base_pos_;
  uint32_t rope_dims_;
  float rope_theta_;
  bool has_cos_sin_;
  bool has_positions_;
  float eps_;
  float weight_offset_;
};

// ============================================================================
// 10. Qwen4BlockIndexerKPoolStore (Fused Indexer K-Pool + Norm + RoPE + Store)
// ============================================================================
class Qwen4BlockIndexerKPoolStore final : public fast::Custom {
 public:
  Qwen4BlockIndexerKPoolStore(
      Stream stream,
      uint32_t num_blocks,
      uint32_t ratio,
      uint32_t head_dim,
      int32_t base_pos,
      uint32_t rope_dims,
      float rope_theta,
      bool has_row_indices,
      bool has_cos_sin,
      bool has_positions,
      bool write_out_keys,
      bool write_plane,
      float eps,
      float weight_offset,
      uint32_t tail_len = 0u)
      : Custom(
            stream,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error(
                  "Qwen4BlockIndexerKPoolStore has no fallback");
            }),
        num_blocks_(num_blocks),
        ratio_(ratio),
        head_dim_(head_dim),
        base_pos_(base_pos),
        rope_dims_(rope_dims),
        rope_theta_(rope_theta),
        has_row_indices_(has_row_indices),
        has_cos_sin_(has_cos_sin),
        has_positions_(has_positions),
        write_out_keys_(write_out_keys),
        write_plane_(write_plane),
        eps_(eps),
        weight_offset_(weight_offset),
        tail_len_(tail_len) {}

  DEFINE_NAME(Qwen4BlockIndexerKPoolStore)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const Qwen4BlockIndexerKPoolStore&>(other);
    return num_blocks_ == o.num_blocks_ && ratio_ == o.ratio_ &&
        head_dim_ == o.head_dim_ && base_pos_ == o.base_pos_ &&
        rope_dims_ == o.rope_dims_ && rope_theta_ == o.rope_theta_ &&
        has_row_indices_ == o.has_row_indices_ &&
        has_cos_sin_ == o.has_cos_sin_ && has_positions_ == o.has_positions_ &&
        write_out_keys_ == o.write_out_keys_ && write_plane_ == o.write_plane_ &&
        eps_ == o.eps_ && weight_offset_ == o.weight_offset_ &&
        tail_len_ == o.tail_len_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    std::vector<Shape> out;
    if (write_out_keys_) {
      out.push_back(Shape{
          static_cast<int>(num_blocks_), static_cast<int>(head_dim_)});
    }
    if (write_plane_) {
      out.push_back(inputs.back().shape());
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4BlockIndexerKPoolStore requires Metal");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);

    const array k_rows =
        metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array k_norm_w =
        metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);

    size_t idx = 2;
    std::vector<array> tail_arrs;
    tail_arrs.reserve(tail_len_);
    for (uint32_t t = 0u; t < tail_len_; ++t) {
      tail_arrs.push_back(
          metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc));
    }
    array row_indices({1}, int32, nullptr, {});
    array cos_tbl({1}, bfloat16, nullptr, {});
    array sin_tbl({1}, bfloat16, nullptr, {});
    array block_start_pos({1}, int32, nullptr, {});
    array block_slots({1}, int32, nullptr, {});
    if (has_row_indices_) {
      row_indices = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    }
    if (has_cos_sin_) {
      cos_tbl = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
      sin_tbl = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    } else if (has_positions_) {
      block_start_pos =
          metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
    }
    const array* index_plane_in = nullptr;
    if (write_plane_) {
      block_slots = metal_helpers::ensure_aligned_contiguous(inputs[idx++], s, enc);
      index_plane_in = &inputs[idx++];
    }

    size_t out_idx = 0;
    size_t keys_out_idx = 0;
    size_t plane_out_idx = 0;
    if (write_out_keys_) {
      keys_out_idx = out_idx++;
      outputs[keys_out_idx].set_data(
          allocator::malloc(outputs[keys_out_idx].nbytes()));
    }
    if (write_plane_) {
      plane_out_idx = out_idx++;
      outputs[plane_out_idx].copy_shared_buffer(*index_plane_in);
    }

    Qwen4BlockIndexerKPoolParams p{};
    p.num_blocks = num_blocks_;
    p.k_in_rows = static_cast<uint32_t>(k_rows.size() / head_dim_);
    p.ratio = ratio_;
    p.head_dim = head_dim_;
    p.rope_dims = rope_dims_;
    p.has_row_indices =
        (has_row_indices_ ? 1u : 0u) | ((tail_len_ & 7u) << 16u);
    p.has_cos_sin = has_cos_sin_ ? 1u : 0u;
    p.has_positions = has_positions_ ? 1u : 0u;
    p.norm_w_is_bf16 = (k_norm_w.dtype() == bfloat16) ? 1u : 0u;
    p.write_out_keys = write_out_keys_ ? 1u : 0u;
    p.write_plane = write_plane_ ? 1u : 0u;
    p.slot_is_i64 = (write_plane_ && block_slots.dtype() == int64) ? 1u : 0u;
    p.plane_capacity_rows = write_plane_
        ? static_cast<uint32_t>(index_plane_in->size() / head_dim_)
        : 0u;
    p.base_pos = base_pos_;
    p.eps = eps_;
    p.weight_offset = weight_offset_;
    if (!has_cos_sin_) {
      fill_rope_inv_freq(p.inv_freq_hi, p.inv_freq_lo, rope_dims_, rope_theta_);
    }

    const bool use_tail_kernel = (tail_len_ > 0u);
    const char* kernel_name = use_tail_kernel
        ? "qwen4_block_indexer_k_pool_store_tail"
        : "qwen4_block_indexer_k_pool_store";
    auto* pipe = get_cached_pipe(d, "sparse_qsa", kernel_name);
    const uint32_t tg_threads = require_tg_threads(pipe, head_dim_, kernel_name);
    const int32_t dummy_i32 = 0;
    const uint16_t dummy_u16 = 0u;

    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(k_rows, 0);
    if (has_row_indices_) {
      enc.set_input_array(row_indices, 1);
    } else {
      enc.set_bytes(dummy_i32, 1);
    }
    enc.set_input_array(k_norm_w, 2);
    if (!has_cos_sin_ && has_positions_) {
      enc.set_input_array(block_start_pos, 3);
    } else {
      enc.set_bytes(dummy_i32, 3);
    }
    if (has_cos_sin_) {
      enc.set_input_array(cos_tbl, 4);
      enc.set_input_array(sin_tbl, 5);
    } else {
      enc.set_bytes(dummy_u16, 4);
      enc.set_bytes(dummy_u16, 5);
    }
    if (write_plane_) {
      enc.set_input_array(block_slots, 6);
    } else {
      enc.set_bytes(dummy_i32, 6);
    }
    if (write_out_keys_) {
      enc.set_output_array(outputs[keys_out_idx], 7);
    } else {
      enc.set_bytes(dummy_u16, 7);
    }
    if (write_plane_) {
      bind_inplace_pool_output(enc, outputs[plane_out_idx], 8);
    } else {
      enc.set_bytes(dummy_u16, 8);
    }
    enc.set_bytes(p, 9);
    if (use_tail_kernel) {
      for (uint32_t t = 0u; t < 3u; ++t) {
        if (t < tail_len_) {
          enc.set_input_array(tail_arrs[t], static_cast<int>(10u + t));
        } else {
          enc.set_bytes(dummy_u16, static_cast<int>(10u + t));
        }
      }
    }
    enc.dispatch_threadgroups(
        MTL::Size(num_blocks_, 1, 1), MTL::Size(tg_threads, 1, 1));
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4BlockIndexerKPoolStore is inference-only");
  }

 private:
  uint32_t num_blocks_;
  uint32_t ratio_;
  uint32_t head_dim_;
  int32_t base_pos_;
  uint32_t rope_dims_;
  float rope_theta_;
  bool has_row_indices_;
  bool has_cos_sin_;
  bool has_positions_;
  bool write_out_keys_;
  bool write_plane_;
  float eps_;
  float weight_offset_;
  uint32_t tail_len_;
};

#endif // MLX_NODE_METAL_ENABLED

} // namespace

} // namespace mlx::core::qwen4_prefill

// ============================================================================
// C FFI Entrypoints (with clean non-Metal stubs returning false / nullptr)
// ============================================================================

static bool qwen4_ple_gate_conv_metal_impl(
    mlx_array* x_h,
    mlx_array* key_h,
    mlx_array* value_h,
    mlx_array* norm_key_w_h,
    mlx_array* norm_query_w_h,
    mlx_array* norm_conv_w_h,
    mlx_array* conv_w_h,
    mlx_array* history_h,
    float eps,
    float weight_offset,
    bool fuse_residual,
    int32_t ckpt_row,
    mlx_array** out_x,
    mlx_array** out_hist,
    mlx_array** out_hist_ckpt,
    const char* op_name) {
  if (out_x) *out_x = nullptr;
  if (out_hist) *out_hist = nullptr;
  if (out_hist_ckpt) *out_hist_ckpt = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    const bool want_ckpt = (out_hist_ckpt != nullptr);
    if (!x_h || !key_h || !value_h || !norm_key_w_h || !norm_query_w_h ||
        !norm_conv_w_h || !conv_w_h || !out_x || !out_hist ||
        (want_ckpt && ckpt_row <= 0) || (!want_ckpt && ckpt_row != 0) ||
        !metal_gpu_ready()) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    const char* conv_sym = want_ckpt ? "qwen4_ple_conv_residual_ckpt_bf16"
                                     : "qwen4_ple_conv_residual_bf16";
    if (!metallib_has_symbol(d, "qwen4_ple_gate_bf16") ||
        !metallib_has_symbol(d, conv_sym)) {
      return false;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& key = *reinterpret_cast<array*>(key_h);
    const auto& value = *reinterpret_cast<array*>(value_h);
    const auto& nkw_raw = *reinterpret_cast<array*>(norm_key_w_h);
    const auto& nqw_raw = *reinterpret_cast<array*>(norm_query_w_h);
    const auto& ncw_raw = *reinterpret_cast<array*>(norm_conv_w_h);
    const auto& cw_raw = *reinterpret_cast<array*>(conv_w_h);

    if (x.dtype() != bfloat16 || key.dtype() != bfloat16 ||
        value.dtype() != bfloat16 || x.ndim() < 2 || value.ndim() < 2) {
      return false;
    }
    const int width = x.shape(-1);
    const int hidden = value.shape(-1);
    if (hidden <= 0 || hidden > 4096 || (width % hidden) != 0) {
      return false;
    }
    const int hc_count = width / hidden;
    if (hc_count < 1 || hc_count > 4) {
      return false;
    }
    const int64_t rows = static_cast<int64_t>(x.size()) / width;
    if (rows < 1 || rows > 65535 ||
        (want_ckpt && static_cast<int64_t>(ckpt_row) >= rows) ||
        key.size() != static_cast<size_t>(rows) * width ||
        value.size() != static_cast<size_t>(rows) * hidden) {
      return false;
    }
    if (nkw_raw.size() != static_cast<size_t>(width) ||
        nqw_raw.size() != static_cast<size_t>(width) ||
        ncw_raw.size() != static_cast<size_t>(width) ||
        cw_raw.size() != static_cast<size_t>(width) * 4) {
      return false;
    }

    std::vector<array> inputs{
        x,
        key,
        value,
        ensure_f32_array(nkw_raw),
        ensure_f32_array(nqw_raw),
        ensure_f32_array(ncw_raw),
        ensure_f32_array(cw_raw),
    };
    const bool has_history = (history_h != nullptr);
    if (has_history) {
      const auto& hist = *reinterpret_cast<array*>(history_h);
      if (hist.dtype() != bfloat16 ||
          hist.size() != static_cast<size_t>(9) * width) {
        return false;
      }
      inputs.push_back(hist);
    }

    std::vector<Shape> out_shapes{x.shape(), Shape{9, width}};
    std::vector<Dtype> out_dtypes{bfloat16, bfloat16};
    if (want_ckpt) {
      out_shapes.push_back(Shape{9, width});
      out_dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::make_shared<Qwen4PleGateConv>(
            stream,
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(hc_count),
            eps,
            weight_offset,
            has_history,
            fuse_residual,
            want_ckpt ? static_cast<uint32_t>(ckpt_row) : 0u),
        std::move(inputs));
    *out_x = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_hist = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    if (want_ckpt) {
      *out_hist_ckpt =
          reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << op_name << ": " << e.what() << std::endl;
  }
#else
  (void)x_h;
  (void)key_h;
  (void)value_h;
  (void)norm_key_w_h;
  (void)norm_query_w_h;
  (void)norm_conv_w_h;
  (void)conv_w_h;
  (void)history_h;
  (void)eps;
  (void)weight_offset;
  (void)fuse_residual;
  (void)ckpt_row;
  (void)op_name;
#endif
  return false;
}

extern "C" bool mlx_qwen4_ple_gate_conv_metal(
    mlx_array* x_h,
    mlx_array* key_h,
    mlx_array* value_h,
    mlx_array* norm_key_w_h,
    mlx_array* norm_query_w_h,
    mlx_array* norm_conv_w_h,
    mlx_array* conv_w_h,
    mlx_array* history_h,
    float eps,
    float weight_offset,
    bool fuse_residual,
    mlx_array** out_x,
    mlx_array** out_hist) {
  return qwen4_ple_gate_conv_metal_impl(
      x_h,
      key_h,
      value_h,
      norm_key_w_h,
      norm_query_w_h,
      norm_conv_w_h,
      conv_w_h,
      history_h,
      eps,
      weight_offset,
      fuse_residual,
      0,
      out_x,
      out_hist,
      nullptr,
      "mlx_qwen4_ple_gate_conv_metal");
}

extern "C" bool mlx_qwen4_ple_gate_conv_metal_ckpt(
    mlx_array* x_h,
    mlx_array* key_h,
    mlx_array* value_h,
    mlx_array* norm_key_w_h,
    mlx_array* norm_query_w_h,
    mlx_array* norm_conv_w_h,
    mlx_array* conv_w_h,
    mlx_array* history_h,
    float eps,
    float weight_offset,
    bool fuse_residual,
    int32_t ckpt_row,
    mlx_array** out_x,
    mlx_array** out_hist,
    mlx_array** out_hist_ckpt) {
  if (!out_hist_ckpt) {
    if (out_x) *out_x = nullptr;
    if (out_hist) *out_hist = nullptr;
    return false;
  }
  return qwen4_ple_gate_conv_metal_impl(
      x_h,
      key_h,
      value_h,
      norm_key_w_h,
      norm_query_w_h,
      norm_conv_w_h,
      conv_w_h,
      history_h,
      eps,
      weight_offset,
      fuse_residual,
      ckpt_row,
      out_x,
      out_hist,
      out_hist_ckpt,
      "mlx_qwen4_ple_gate_conv_metal_ckpt");
}

extern "C" bool mlx_qwen4_sparse_qsa_qkv_prep_store(
    mlx_array* qg_h,
    mlx_array* k_in_h,
    mlx_array* v_in_h,
    mlx_array* q_norm_w_h,
    mlx_array* k_norm_w_h,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h,
    mlx_array* block_table_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    int32_t base,
    int32_t page_size,
    int32_t rope_dims,
    float eps,
    float weight_offset,
    mlx_array** out_q_staged,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  if (out_q_staged) *out_q_staged = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!qg_h || !k_in_h || !v_in_h || !q_norm_w_h || !k_norm_w_h ||
        !cos_tbl_h || !sin_tbl_h || !block_table_h || !k_pool_h || !v_pool_h ||
        !out_q_staged || !out_k_pool || !out_v_pool || !metal_gpu_ready()) {
      return false;
    }
    if (base < 0 || page_size < 4 || (page_size & (page_size - 1)) != 0 ||
        rope_dims < 0 || rope_dims > 256 || (rope_dims % 2) != 0) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!metallib_has_symbol(d, "qwen4_qsa_qkv_prep_and_store") ||
        (page_size != 32 &&
         !metallib_has_symbol(d, "qwen4_sparse_qsa_varpage_v1"))) {
      return false;
    }

    const auto& qg = *reinterpret_cast<array*>(qg_h);
    const auto& k_in = *reinterpret_cast<array*>(k_in_h);
    const auto& v_in = *reinterpret_cast<array*>(v_in_h);
    const auto& qnw_raw = *reinterpret_cast<array*>(q_norm_w_h);
    const auto& knw_raw = *reinterpret_cast<array*>(k_norm_w_h);
    const auto& cos_tbl = *reinterpret_cast<array*>(cos_tbl_h);
    const auto& sin_tbl = *reinterpret_cast<array*>(sin_tbl_h);
    const auto& block_table = *reinterpret_cast<array*>(block_table_h);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_h);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_h);

    if (qg.dtype() != bfloat16 || k_in.dtype() != bfloat16 ||
        v_in.dtype() != bfloat16 || cos_tbl.dtype() != bfloat16 ||
        sin_tbl.dtype() != bfloat16 || block_table.dtype() != int32) {
      return false;
    }
    if ((k_in.size() % 512) != 0 || k_in.size() == 0) {
      return false;
    }
    const int64_t rows = static_cast<int64_t>(k_in.size()) / 512;
    const int64_t half_rope = rope_dims / 2;
    if (rows < 1 || rows > 65535 || (qg.size() % (static_cast<size_t>(rows) * 512)) != 0) {
      return false;
    }
    const uint32_t num_q_heads =
        static_cast<uint32_t>(qg.size() / (static_cast<size_t>(rows) * 512));
    if (num_q_heads != 16u && num_q_heads != 24u) {
      return false;
    }
    if (v_in.size() != static_cast<size_t>(rows) * 512 ||
        qnw_raw.size() != 256 || knw_raw.size() != 256 ||
        (half_rope > 0 &&
         (cos_tbl.size() != static_cast<size_t>(rows) * half_rope ||
          sin_tbl.size() != static_cast<size_t>(rows) * half_rope))) {
      return false;
    }
    const bool is_int8 = (k_pool.dtype() == int8);
    if ((!is_int8 && k_pool.dtype() != bfloat16) ||
        v_pool.dtype() != k_pool.dtype() || k_pool.ndim() != 4 ||
        v_pool.shape() != k_pool.shape() || k_pool.shape(1) != 2 ||
        k_pool.shape(2) != page_size || k_pool.shape(3) != 256 ||
        !k_pool.flags().row_contiguous || k_pool.offset() != 0 ||
        !v_pool.flags().row_contiguous || v_pool.offset() != 0) {
      return false;
    }
    if (static_cast<int64_t>(block_table.size()) * page_size <
        static_cast<int64_t>(base) + rows) {
      return false;
    }

    std::vector<array> inputs{
        qg,
        k_in,
        v_in,
        ensure_f32_array(qnw_raw),
        ensure_f32_array(knw_raw),
        cos_tbl,
        sin_tbl,
        block_table,
        k_pool,
        v_pool,
    };
    const int chunk_stride = static_cast<int>(((rows + 7) / 8) * 8);
    const int group = static_cast<int>(num_q_heads / 2u);
    std::vector<Shape> shapes{
        Shape{2, chunk_stride, group, 256},
        k_pool.shape(),
        v_pool.shape(),
    };
    std::vector<Dtype> dtypes{bfloat16, k_pool.dtype(), v_pool.dtype()};

    if (is_int8) {
      if (!k_scales_h || !v_scales_h || !out_k_scales || !out_v_scales) {
        return false;
      }
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (ks.dtype() != float32 || vs.dtype() != float32 ||
          ks.shape() != Shape{k_pool.shape(0), 2, page_size} ||
          vs.shape() != ks.shape() || !ks.flags().row_contiguous ||
          ks.offset() != 0 || !vs.flags().row_contiguous || vs.offset() != 0) {
        return false;
      }
      inputs.push_back(ks);
      inputs.push_back(vs);
      shapes.push_back(ks.shape());
      shapes.push_back(vs.shape());
      dtypes.push_back(float32);
      dtypes.push_back(float32);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(shapes),
        std::move(dtypes),
        std::make_shared<Qwen4SparseQsaQkvPrepStore>(
            stream,
            static_cast<uint32_t>(base),
            static_cast<uint32_t>(page_size),
            static_cast<uint32_t>(rope_dims),
            num_q_heads,
            is_int8,
            eps,
            weight_offset),
        std::move(inputs));
    *out_q_staged = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    if (is_int8) {
      *out_k_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
      *out_v_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_sparse_qsa_qkv_prep_store: " << e.what()
              << std::endl;
  }
#else
  (void)qg_h;
  (void)k_in_h;
  (void)v_in_h;
  (void)q_norm_w_h;
  (void)k_norm_w_h;
  (void)cos_tbl_h;
  (void)sin_tbl_h;
  (void)block_table_h;
  (void)k_pool_h;
  (void)v_pool_h;
  (void)k_scales_h;
  (void)v_scales_h;
  (void)base;
  (void)page_size;
  (void)rope_dims;
  (void)eps;
  (void)weight_offset;
#endif
  return false;
}

extern "C" mlx_array* mlx_qwen4_sparse_qsa_prefill_with_split_window(
    mlx_array* q_staged_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* block_table_h,
    mlx_array* selected_h,
    mlx_array* query_ends_h,
    mlx_array* qg_h,
    int32_t base,
    int32_t rows,
    int32_t page_size,
    int32_t ratio,
    float scale,
    int32_t split_base,
    int32_t split_rows) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!q_staged_h || !k_pool_h || !v_pool_h || !block_table_h ||
        !metal_gpu_ready()) {
      return nullptr;
    }
    if (base < 0 || rows < 1 || rows > 65535 || split_base < 0 ||
        split_rows < 1 || split_rows > 65535 || page_size < 4 ||
        (page_size & (page_size - 1)) != 0 || ratio != 4) {
      return nullptr;
    }
    const auto& q_staged = *reinterpret_cast<array*>(q_staged_h);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_h);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_h);
    const auto& block_table = *reinterpret_cast<array*>(block_table_h);

    const int chunk_stride = ((rows + 7) / 8) * 8;
    if (q_staged.dtype() != bfloat16 || q_staged.ndim() != 4 ||
        q_staged.shape(0) != 2 || q_staged.shape(1) < chunk_stride ||
        (q_staged.shape(2) != 8 && q_staged.shape(2) != 12) ||
        q_staged.shape(3) != 256) {
      return nullptr;
    }
    const uint32_t group = static_cast<uint32_t>(q_staged.shape(2));
    const uint32_t num_q_heads = 2u * group;
    const bool is_int8 = (k_pool.dtype() == int8);
    auto& d = metal::device(Device::gpu);
    const char* simd_probe = sparse_qsa_simd_symbol(group, is_int8);
    if (!metallib_has_symbol(d, "qwen4_sparse_block_lists") ||
        !metallib_has_symbol(d, simd_probe) ||
        (page_size != 32 &&
         !metallib_has_symbol(d, "qwen4_sparse_qsa_varpage_v1"))) {
      return nullptr;
    }
    if ((!is_int8 && k_pool.dtype() != bfloat16) ||
        v_pool.dtype() != k_pool.dtype() || k_pool.ndim() != 4 ||
        v_pool.shape() != k_pool.shape() || k_pool.shape(1) != 2 ||
        k_pool.shape(2) != page_size || k_pool.shape(3) != 256 ||
        !k_pool.flags().row_contiguous || k_pool.offset() != 0 ||
        !v_pool.flags().row_contiguous || v_pool.offset() != 0 ||
        block_table.dtype() != int32 ||
        static_cast<int64_t>(block_table.size()) * page_size <
            static_cast<int64_t>(base) + rows) {
      return nullptr;
    }

    std::vector<array> inputs{q_staged, k_pool, v_pool, block_table};
    if (is_int8) {
      if (!k_scales_h || !v_scales_h) {
        return nullptr;
      }
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (ks.dtype() != float32 || vs.dtype() != float32 ||
          ks.shape() != Shape{k_pool.shape(0), 2, page_size} ||
          vs.shape() != ks.shape() || !ks.flags().row_contiguous ||
          ks.offset() != 0 || !vs.flags().row_contiguous || vs.offset() != 0) {
        return nullptr;
      }
      inputs.push_back(ks);
      inputs.push_back(vs);
    }

    const bool is_sparse = (selected_h != nullptr);
    uint32_t topk = 0u;
    if (is_sparse) {
      if (!query_ends_h) {
        return nullptr;
      }
      const auto& sel = *reinterpret_cast<array*>(selected_h);
      const auto& qe = *reinterpret_cast<array*>(query_ends_h);
      if (sel.dtype() != int32 || qe.dtype() != int32 || sel.ndim() < 2 ||
          qe.size() != static_cast<size_t>(rows)) {
        return nullptr;
      }
      topk = static_cast<uint32_t>(sel.shape(-1));
      if (topk == 0u ||
          sel.size() != static_cast<size_t>(rows) * static_cast<size_t>(topk)) {
        return nullptr;
      }
      inputs.push_back(sel);
      inputs.push_back(qe);
    }

    const bool has_gate = (qg_h != nullptr);
    if (has_gate) {
      const auto& qg = *reinterpret_cast<array*>(qg_h);
      if (qg.dtype() != bfloat16 ||
          qg.size() != static_cast<size_t>(rows) * static_cast<size_t>(num_q_heads) * 512) {
        return nullptr;
      }
      inputs.push_back(qg);
    }

    auto out = array(
        Shape{1, rows, static_cast<int>(num_q_heads * 256u)},
        bfloat16,
        std::make_shared<Qwen4SparseQsaPrefill>(
            to_stream(Device::gpu),
            static_cast<uint32_t>(base),
            static_cast<uint32_t>(rows),
            group,
            static_cast<uint32_t>(page_size),
            static_cast<uint32_t>(ratio),
            topk,
            is_int8,
            is_sparse,
            has_gate,
            scale,
            static_cast<uint32_t>(split_base),
            static_cast<uint32_t>(split_rows)),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_sparse_qsa_prefill_with_split_window: " << e.what()
              << std::endl;
  }
#else
  (void)q_staged_h;
  (void)k_pool_h;
  (void)v_pool_h;
  (void)k_scales_h;
  (void)v_scales_h;
  (void)block_table_h;
  (void)selected_h;
  (void)query_ends_h;
  (void)qg_h;
  (void)base;
  (void)rows;
  (void)page_size;
  (void)ratio;
  (void)scale;
  (void)split_base;
  (void)split_rows;
#endif
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_sparse_qsa_prefill(
    mlx_array* q_staged_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* block_table_h,
    mlx_array* selected_h,
    mlx_array* query_ends_h,
    mlx_array* qg_h,
    int32_t base,
    int32_t rows,
    int32_t page_size,
    int32_t ratio,
    float scale) {
  return mlx_qwen4_sparse_qsa_prefill_with_split_window(
      q_staged_h,
      k_pool_h,
      v_pool_h,
      k_scales_h,
      v_scales_h,
      block_table_h,
      selected_h,
      query_ends_h,
      qg_h,
      base,
      rows,
      page_size,
      ratio,
      scale,
      base,
      rows);
}

extern "C" bool mlx_qwen4_sparse_qsa_prefill_supported(
    int32_t num_attention_heads,
    bool is_int8) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!metal_gpu_ready()) {
      return false;
    }
    if (num_attention_heads != 16 && num_attention_heads != 24) {
      return false;
    }
    const uint32_t group = static_cast<uint32_t>(num_attention_heads / 2);
    auto& d = metal::device(Device::gpu);
    const char* simd_probe = sparse_qsa_simd_symbol(group, is_int8);
    if (!metallib_has_symbol(d, "qwen4_qsa_qkv_prep_and_store") ||
        !metallib_has_symbol(d, "qwen4_block_indexer_q_prep") ||
        !metallib_has_symbol(d, "qwen4_block_indexer_k_pool_store") ||
        !metallib_has_symbol(d, "qwen4_sparse_block_lists") ||
        !metallib_has_symbol(d, simd_probe) ||
        !metallib_has_symbol(d, "qwen4_paged_indexer_score_simd") ||
        !metallib_has_symbol(d, "qwen4_paged_indexer_select_radix11")) {
      return false;
    }
    if (!force_non_nax_env() && metal::is_nax_available() &&
        d.get_architecture_gen() >= 17 &&
        !metallib_has_symbol(d, "qwen4_paged_indexer_score_nax")) {
      return false;
    }
    const bool mpp_hw = !force_non_nax_env() &&
        ((group == 8u)
             ? (metal::is_nax_available() && d.get_architecture_gen() >= 17 &&
                d.mtl_device()->supportsFamily(MTL::GPUFamilyApple10))
             : d.mtl_device()->supportsFamily(MTL::GPUFamilyApple7));
    const char* mpp_probe = (group == 8u)
        ? "qwen4_sparse_attn_q8_split_kv2_g8_d256"
        : "qwen4_sparse_attn_q8_split_kv2_g12_d256";
    if (mpp_hw && metallib_has_symbol(d, mpp_probe)) {
      const char* split_name = (group == 8u)
          ? (is_int8 ? "qwen4_sparse_attn_q8_split_kv2_g8_d256"
                     : "qwen4_sparse_attn_bf16_split_kv2_g8_d256")
          : (is_int8 ? "qwen4_sparse_attn_q8_split_kv2_g12_d256"
                     : "qwen4_sparse_attn_bf16_split_kv2_g12_d256");
      const char* reduce_name = (group == 8u)
          ? "qwen4_sparse_attn_reduce_kv2_g8_d256"
          : "qwen4_sparse_attn_reduce_kv2_g12_d256";
      if (!metallib_has_symbol(d, split_name) ||
          !metallib_has_symbol(d, reduce_name)) {
        return false;
      }
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
#else
  (void)num_attention_heads;
  (void)is_int8;
  return false;
#endif
}

extern "C" bool mlx_qwen4_sparse_qsa_varpage_supported() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    return metal_gpu_ready() &&
        metallib_has_symbol(
            metal::device(Device::gpu), "qwen4_sparse_qsa_varpage_v1");
  } catch (const std::exception&) {
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_qwen4_prefill_int8_available() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!metal_gpu_ready() || int8_act_env_mode() == Int8ActMode::Off) {
      return false;
    }
    return int8_nax_hw_supported(metal::device(Device::gpu));
  } catch (const std::exception&) {
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_qwen4_prefill_int8_quantize(
    mlx_array* x_h,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!x_h || !out_xq || !out_x_sa || !metal_gpu_ready() ||
        int8_act_env_mode() == Int8ActMode::Off) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!int8_nax_hw_supported(d) ||
        !metallib_has_symbol(d, "qwen4_prefill_int8_quantize")) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    if (x.ndim() < 2 || x.dtype() != bfloat16) {
      return false;
    }
    const int k = x.shape(-1);
    if (k < 64 || (k % 64) != 0) {
      return false;
    }
    const int64_t m = static_cast<int64_t>(x.size()) / k;
    if (m < 1 || m > 65536) {
      return false;
    }
    if (int8_act_env_mode() == Int8ActMode::Auto && m <= 64) {
      return false;
    }
    const int m_pad = static_cast<int>(((m + 31) / 32) * 32);
    auto results = array::make_arrays(
        {Shape{m_pad, k}, Shape{k / 64, m_pad}},
        {int8, float32},
        std::make_shared<Qwen4PrefillInt8Quantize>(to_stream(Device::gpu)),
        {x});
    *out_xq = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_x_sa = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_prefill_int8_quantize: " << e.what() << std::endl;
  }
#else
  (void)x_h;
#endif
  return false;
}

extern "C" mlx_array* mlx_qwen4_q8_prefill_int8_quantized(
    mlx_array* xq_h,
    mlx_array* x_sa_h,
    mlx_array* weight_h,
    mlx_array* scales_h,
    mlx_array* aux_h,
    int32_t rows,
    int32_t epilogue,
    int32_t out_ndim) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!xq_h || !x_sa_h || !weight_h || !scales_h || !metal_gpu_ready()) {
      return nullptr;
    }
    if (rows < 1 || rows > 65536 || epilogue < 0 || epilogue > 2 ||
        (out_ndim != 2 && out_ndim != 3)) {
      return nullptr;
    }
    const auto& xq = *reinterpret_cast<array*>(xq_h);
    const auto& x_sa = *reinterpret_cast<array*>(x_sa_h);
    const auto& w = *reinterpret_cast<array*>(weight_h);
    const auto& s = *reinterpret_cast<array*>(scales_h);
    if (xq.ndim() != 2 || xq.dtype() != int8 || x_sa.ndim() != 2 ||
        x_sa.dtype() != float32 || w.ndim() != 2 || w.dtype() != uint32 ||
        s.ndim() != 2 || s.dtype() != float16) {
      return nullptr;
    }
    const int m_pad = xq.shape(0);
    const int k = xq.shape(1);
    const int n = w.shape(0);
    if (rows > m_pad || (m_pad % 32) != 0 || k < 64 || (k % 64) != 0 ||
        n < 64 || (n % 64) != 0 || w.shape(1) != k / 4 || s.shape(0) != n ||
        s.shape(1) != k / 32 || x_sa.shape(0) != k / 64 ||
        x_sa.shape(1) != m_pad) {
      return nullptr;
    }
    auto& d = metal::device(Device::gpu);
    if (!int8_nax_admitted(
            d,
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(n),
            static_cast<uint32_t>(k))) {
      return nullptr;
    }

    std::vector<array> inputs{xq, x_sa, w, s};
    if (epilogue == 2) {
      if (!aux_h) {
        return nullptr;
      }
      const auto& aux = *reinterpret_cast<array*>(aux_h);
      if (aux.dtype() != bfloat16 ||
          aux.size() != static_cast<size_t>(rows) * static_cast<size_t>(n)) {
        return nullptr;
      }
      inputs.push_back(aux);
    }

    Shape out_shape = (out_ndim == 3) ? Shape{1, rows, n} : Shape{rows, n};
    auto out = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Qwen4DenseInt8Nax>(
            to_stream(Device::gpu),
            /*prequantized=*/true,
            static_cast<uint32_t>(rows),
            epilogue,
            out_ndim),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_q8_prefill_int8_quantized: " << e.what()
              << std::endl;
  }
#else
  (void)xq_h;
  (void)x_sa_h;
  (void)weight_h;
  (void)scales_h;
  (void)aux_h;
  (void)rows;
  (void)epilogue;
  (void)out_ndim;
#endif
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_q8_prefill_int8(
    mlx_array* x_h,
    mlx_array* weight_h,
    mlx_array* scales_h,
    mlx_array* aux_h,
    int32_t epilogue) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!x_h || !weight_h || !scales_h || !metal_gpu_ready() ||
        epilogue < 0 || epilogue > 2) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& w = *reinterpret_cast<array*>(weight_h);
    const auto& s = *reinterpret_cast<array*>(scales_h);
    if (x.ndim() < 2 || x.dtype() != bfloat16 || w.ndim() != 2 ||
        w.dtype() != uint32 || s.ndim() != 2 || s.dtype() != float16) {
      return nullptr;
    }
    const int k = x.shape(-1);
    const int n = w.shape(0);
    if (k < 64 || (k % 64) != 0 || n < 64 || (n % 64) != 0 ||
        w.shape(1) != k / 4 || s.shape(0) != n || s.shape(1) != k / 32) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(x.size()) / k;
    if (rows < 1 || rows > 65536) {
      return nullptr;
    }
    auto& d = metal::device(Device::gpu);
    if (!int8_nax_admitted(
            d,
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(n),
            static_cast<uint32_t>(k))) {
      return nullptr;
    }

    std::vector<array> inputs{x, w, s};
    if (epilogue == 2) {
      if (!aux_h) {
        return nullptr;
      }
      const auto& aux = *reinterpret_cast<array*>(aux_h);
      if (aux.dtype() != bfloat16 ||
          aux.size() != static_cast<size_t>(rows) * static_cast<size_t>(n)) {
        return nullptr;
      }
      inputs.push_back(aux);
    }

    auto out_shape = x.shape();
    out_shape.back() = n;
    auto out = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Qwen4DenseInt8Nax>(
            to_stream(Device::gpu),
            /*prequantized=*/false,
            static_cast<uint32_t>(rows),
            epilogue,
            static_cast<int>(x.ndim())),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_q8_prefill_int8: " << e.what() << std::endl;
  }
#else
  (void)x_h;
  (void)weight_h;
  (void)scales_h;
  (void)aux_h;
  (void)epilogue;
#endif
  return nullptr;
}

static bool qwen4_gdn_prefill_fused_impl(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* state_in_h,
    mlx_array* history_in_h,
    float eps,
    bool tiled_heads,
    bool sigmoid_gate,
    bool force_non_nax,
    int32_t ckpt_row,
    mlx_array** out_y,
    mlx_array** out_state,
    mlx_array** out_history,
    mlx_array** out_state_ckpt,
    mlx_array** out_history_ckpt,
    const char* op_name) {
  if (out_y) *out_y = nullptr;
  if (out_state) *out_state = nullptr;
  if (out_history) *out_history = nullptr;
  if (out_state_ckpt) *out_state_ckpt = nullptr;
  if (out_history_ckpt) *out_history_ckpt = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    const bool want_ckpt =
        (out_state_ckpt != nullptr || out_history_ckpt != nullptr);
    if (!qkv_h || !z_h || !a_h || !b_h || !conv_w_h || !scale_h || !dt_h ||
        !norm_w_h || !out_y || !out_state || !out_history ||
        (want_ckpt &&
         (!out_state_ckpt || !out_history_ckpt || ckpt_row <= 0 ||
          (ckpt_row % 16) != 0)) ||
        (!want_ckpt && ckpt_row != 0) || !metal_gpu_ready()) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    const char* pro_sym = want_ckpt ? "qwen4_gdn_prefill_prologue_conv_ckpt"
                                    : "qwen4_gdn_prefill_prologue_conv";
    const char* scan_sym = want_ckpt ? "qwen4_gdn_prefill_scan_ckpt"
                                     : "qwen4_gdn_prefill_scan";
    if (!metallib_has_symbol(d, pro_sym) ||
        !metallib_has_symbol(d, scan_sym) ||
        !metallib_has_symbol(d, "qwen4_gdn_prefill_tail")) {
      return false;
    }

    const auto& qkv = *reinterpret_cast<array*>(qkv_h);
    const auto& z = *reinterpret_cast<array*>(z_h);
    const auto& a = *reinterpret_cast<array*>(a_h);
    const auto& b = *reinterpret_cast<array*>(b_h);
    const auto& conv_w_raw = *reinterpret_cast<array*>(conv_w_h);
    const auto& scale_raw = *reinterpret_cast<array*>(scale_h);
    const auto& dt_raw = *reinterpret_cast<array*>(dt_h);
    const auto& norm_w_raw = *reinterpret_cast<array*>(norm_w_h);

    if (qkv.ndim() != 3 || qkv.shape(0) != 1 || qkv.dtype() != bfloat16 ||
        z.ndim() != 3 || z.shape(0) != 1 || z.dtype() != bfloat16 ||
        a.ndim() != 3 || a.shape(0) != 1 || b.ndim() != 3 || b.shape(0) != 1) {
      return false;
    }
    const int T = qkv.shape(1);
    const int hv = a.shape(2);
    const int z_width = z.shape(2);
    const int qkv_width = qkv.shape(2);
    if (T < 1 || (want_ckpt && ckpt_row >= T) || hv < 1 ||
        (z_width != hv * 128) || (qkv_width <= z_width) ||
        ((qkv_width - z_width) % 256) != 0) {
      return false;
    }
    const int hk = (qkv_width - z_width) / 256;
    if (hk < 1 || (hv % hk) != 0 || z.shape(1) != T || a.shape(1) != T ||
        b.shape(1) != T || b.shape(2) != hv) {
      return false;
    }
    const bool a_is_bf16 = (a.dtype() == bfloat16);
    if ((!a_is_bf16 && a.dtype() != float32) || b.dtype() != a.dtype()) {
      return false;
    }
    if (conv_w_raw.size() != static_cast<size_t>(qkv_width) * 4 ||
        scale_raw.size() != static_cast<size_t>(hv) ||
        dt_raw.size() != static_cast<size_t>(hv) ||
        norm_w_raw.size() != 128) {
      return false;
    }

    std::vector<array> inputs{
        qkv,
        z,
        a,
        b,
        ensure_f32_array(conv_w_raw),
        ensure_f32_array(scale_raw),
        ensure_f32_array(dt_raw),
        ensure_f32_array(norm_w_raw),
    };
    const bool has_state = (state_in_h != nullptr);
    if (has_state) {
      const auto& st = *reinterpret_cast<array*>(state_in_h);
      if (st.dtype() != float32 ||
          st.shape() != Shape{1, hv, 128, 128}) {
        return false;
      }
      inputs.push_back(st);
    }
    const bool has_history = (history_in_h != nullptr);
    if (has_history) {
      const auto& hist = *reinterpret_cast<array*>(history_in_h);
      if (hist.dtype() != bfloat16 ||
          !(hist.shape() == Shape{3, qkv_width} ||
            hist.shape() == Shape{1, 3, qkv_width})) {
        return false;
      }
      inputs.push_back(hist);
    }

    std::vector<Shape> out_shapes{
        Shape{1, T, z_width},
        Shape{1, hv, 128, 128},
        Shape{3, qkv_width},
    };
    std::vector<Dtype> out_dtypes{bfloat16, float32, bfloat16};
    if (want_ckpt) {
      out_shapes.push_back(Shape{1, hv, 128, 128});
      out_shapes.push_back(Shape{3, qkv_width});
      out_dtypes.push_back(float32);
      out_dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::make_shared<Qwen4GdnPrefill>(
            stream,
            static_cast<uint32_t>(hk),
            static_cast<uint32_t>(hv),
            tiled_heads,
            has_state,
            has_history,
            sigmoid_gate,
            a_is_bf16,
            eps,
            force_non_nax,
            want_ckpt ? static_cast<uint32_t>(ckpt_row) : 0u),
        std::move(inputs));
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_state = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_history = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    if (want_ckpt) {
      *out_state_ckpt =
          reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
      *out_history_ckpt =
          reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << op_name << ": " << e.what() << std::endl;
  }
#else
  (void)qkv_h;
  (void)z_h;
  (void)a_h;
  (void)b_h;
  (void)conv_w_h;
  (void)scale_h;
  (void)dt_h;
  (void)norm_w_h;
  (void)state_in_h;
  (void)history_in_h;
  (void)eps;
  (void)tiled_heads;
  (void)sigmoid_gate;
  (void)force_non_nax;
  (void)ckpt_row;
  (void)op_name;
#endif
  return false;
}

extern "C" bool mlx_qwen4_gdn_prefill_fused(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* state_in_h,
    mlx_array* history_in_h,
    float eps,
    bool tiled_heads,
    bool sigmoid_gate,
    bool force_non_nax,
    mlx_array** out_y,
    mlx_array** out_state,
    mlx_array** out_history) {
  return qwen4_gdn_prefill_fused_impl(
      qkv_h,
      z_h,
      a_h,
      b_h,
      conv_w_h,
      scale_h,
      dt_h,
      norm_w_h,
      state_in_h,
      history_in_h,
      eps,
      tiled_heads,
      sigmoid_gate,
      force_non_nax,
      0,
      out_y,
      out_state,
      out_history,
      nullptr,
      nullptr,
      "mlx_qwen4_gdn_prefill_fused");
}

extern "C" bool mlx_qwen4_gdn_prefill_fused_ckpt(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* state_in_h,
    mlx_array* history_in_h,
    float eps,
    bool tiled_heads,
    bool sigmoid_gate,
    bool force_non_nax,
    int32_t ckpt_row,
    mlx_array** out_y,
    mlx_array** out_state,
    mlx_array** out_history,
    mlx_array** out_state_ckpt,
    mlx_array** out_history_ckpt) {
  if (!out_state_ckpt || !out_history_ckpt) {
    if (out_y) *out_y = nullptr;
    if (out_state) *out_state = nullptr;
    if (out_history) *out_history = nullptr;
    if (out_state_ckpt) *out_state_ckpt = nullptr;
    if (out_history_ckpt) *out_history_ckpt = nullptr;
    return false;
  }
  return qwen4_gdn_prefill_fused_impl(
      qkv_h,
      z_h,
      a_h,
      b_h,
      conv_w_h,
      scale_h,
      dt_h,
      norm_w_h,
      state_in_h,
      history_in_h,
      eps,
      tiled_heads,
      sigmoid_gate,
      force_non_nax,
      ckpt_row,
      out_y,
      out_state,
      out_history,
      out_state_ckpt,
      out_history_ckpt,
      "mlx_qwen4_gdn_prefill_fused_ckpt");
}

extern "C" bool mlx_qwen4_metal_prefill_ckpt_supported() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!metal_gpu_ready()) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    return metallib_has_symbol(d, "qwen4_gdn_prefill_prologue_conv_ckpt") &&
        metallib_has_symbol(d, "qwen4_gdn_prefill_scan_ckpt") &&
        metallib_has_symbol(d, "qwen4_gdn_prefill_tail") &&
        metallib_has_symbol(d, "qwen4_ple_gate_bf16") &&
        metallib_has_symbol(d, "qwen4_ple_conv_residual_ckpt_bf16");
  } catch (const std::exception&) {
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_qwen4_ple_gate_conv_tree_metal(
    mlx_array* x_h,
    mlx_array* key_h,
    mlx_array* value_h,
    mlx_array* norm_key_w_h,
    mlx_array* norm_query_w_h,
    mlx_array* norm_conv_w_h,
    mlx_array* conv_w_h,
    mlx_array* history_h,
    mlx_array* parent_idx_h,
    int32_t kernel_size,
    int32_t dilation,
    float eps,
    float weight_offset,
    bool fuse_residual,
    mlx_array** out_x,
    mlx_array** out_conv_in) {
  if (out_x) *out_x = nullptr;
  if (out_conv_in) *out_conv_in = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!x_h || !key_h || !value_h || !norm_key_w_h || !norm_query_w_h ||
        !norm_conv_w_h || !conv_w_h || !parent_idx_h || !out_x ||
        !std::isfinite(eps) || eps <= 0.0f || !std::isfinite(weight_offset) ||
        kernel_size < 1 || kernel_size > 8 || dilation < 1 || dilation > 8 ||
        !metal_gpu_ready()) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!metallib_has_symbol(d, "qwen4_ple_gate_conv_tree_bf16")) {
      return false;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& key = *reinterpret_cast<array*>(key_h);
    const auto& value = *reinterpret_cast<array*>(value_h);
    const auto& nkw_raw = *reinterpret_cast<array*>(norm_key_w_h);
    const auto& nqw_raw = *reinterpret_cast<array*>(norm_query_w_h);
    const auto& ncw_raw = *reinterpret_cast<array*>(norm_conv_w_h);
    const auto& cw_raw = *reinterpret_cast<array*>(conv_w_h);
    const auto& parent_idx = *reinterpret_cast<array*>(parent_idx_h);

    if (x.dtype() != bfloat16 || key.dtype() != bfloat16 ||
        value.dtype() != bfloat16 || parent_idx.dtype() != int32 ||
        x.ndim() < 2 || value.ndim() < 2) {
      return false;
    }
    const int hidden = value.shape(-1);
    if (hidden <= 0 || hidden > 4096 || (value.size() % static_cast<size_t>(hidden)) != 0) {
      return false;
    }
    const int64_t rows = static_cast<int64_t>(value.size()) / hidden;
    if (rows < 1 || rows > 65535 ||
        (x.size() % (static_cast<size_t>(rows) * static_cast<size_t>(hidden))) != 0) {
      return false;
    }
    const int64_t hc_count =
        static_cast<int64_t>(x.size()) / (rows * static_cast<int64_t>(hidden));
    if (hc_count < 1 || hc_count > 4) {
      return false;
    }
    const int width = static_cast<int>(hc_count * hidden);
    if (key.size() != static_cast<size_t>(rows) * static_cast<size_t>(width) ||
        parent_idx.size() != static_cast<size_t>(rows) ||
        nkw_raw.size() != static_cast<size_t>(width) ||
        nqw_raw.size() != static_cast<size_t>(width) ||
        ncw_raw.size() != static_cast<size_t>(width) ||
        cw_raw.size() != static_cast<size_t>(width) * static_cast<size_t>(kernel_size)) {
      return false;
    }

    std::vector<array> inputs{
        x,
        key,
        value,
        ensure_f32_array(nkw_raw),
        ensure_f32_array(nqw_raw),
        ensure_f32_array(ncw_raw),
        ensure_f32_array(cw_raw),
        parent_idx,
    };
    const int64_t keep = static_cast<int64_t>(kernel_size - 1) * dilation;
    const bool has_history = (history_h != nullptr) && (keep > 0);
    if (has_history) {
      const auto& hist = *reinterpret_cast<array*>(history_h);
      if (hist.dtype() != bfloat16 ||
          hist.size() != static_cast<size_t>(keep) * static_cast<size_t>(width)) {
        return false;
      }
      inputs.push_back(hist);
    }

    const bool emit_conv_in = (out_conv_in != nullptr);
    std::vector<Shape> shapes{x.shape()};
    std::vector<Dtype> dtypes{bfloat16};
    if (emit_conv_in) {
      shapes.push_back(Shape{static_cast<int>(rows), width});
      dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(shapes),
        std::move(dtypes),
        std::make_shared<Qwen4PleGateConvTree>(
            stream,
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(hc_count),
            static_cast<uint32_t>(kernel_size),
            static_cast<uint32_t>(dilation),
            eps,
            weight_offset,
            has_history,
            fuse_residual,
            emit_conv_in),
        std::move(inputs));
    *out_x = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    if (emit_conv_in) {
      *out_conv_in =
          reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_ple_gate_conv_tree_metal: " << e.what()
              << std::endl;
  }
#else
  (void)x_h;
  (void)key_h;
  (void)value_h;
  (void)norm_key_w_h;
  (void)norm_query_w_h;
  (void)norm_conv_w_h;
  (void)conv_w_h;
  (void)history_h;
  (void)parent_idx_h;
  (void)kernel_size;
  (void)dilation;
  (void)eps;
  (void)weight_offset;
  (void)fuse_residual;
#endif
  return false;
}

extern "C" bool mlx_qwen4_sparse_qsa_qkv_prep_store_indexed(
    mlx_array* qg_h,
    mlx_array* k_in_h,
    mlx_array* v_in_h,
    mlx_array* q_norm_w_h,
    mlx_array* k_norm_w_h,
    mlx_array* positions_h,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h,
    mlx_array* slot_mapping_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    int32_t page_size,
    int32_t rope_dims,
    float rope_theta,
    float eps,
    float weight_offset,
    mlx_array** out_q,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  if (out_q) *out_q = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!qg_h || !k_in_h || !v_in_h || !q_norm_w_h || !k_norm_w_h ||
        !slot_mapping_h || !k_pool_h || !v_pool_h || !out_q || !out_k_pool ||
        !out_v_pool || page_size <= 0 || rope_dims < 0 || (rope_dims % 2) != 0 ||
        !std::isfinite(eps) || eps <= 0.0f || !std::isfinite(weight_offset) ||
        !metal_gpu_ready()) {
      return false;
    }
    if ((cos_tbl_h != nullptr) != (sin_tbl_h != nullptr)) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    if (!metallib_has_symbol(d, "qwen4_qsa_qkv_prep_and_store_indexed")) {
      return false;
    }

    const auto& qg = *reinterpret_cast<array*>(qg_h);
    const auto& k_in = *reinterpret_cast<array*>(k_in_h);
    const auto& v_in = *reinterpret_cast<array*>(v_in_h);
    const auto& qnw = *reinterpret_cast<array*>(q_norm_w_h);
    const auto& knw = *reinterpret_cast<array*>(k_norm_w_h);
    const auto& slot_mapping = *reinterpret_cast<array*>(slot_mapping_h);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_h);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_h);

    const bool is_int8 = (k_pool.dtype() == int8);
    if ((!is_int8 && k_pool.dtype() != bfloat16) ||
        v_pool.dtype() != k_pool.dtype() || k_pool.ndim() != 4 ||
        v_pool.shape() != k_pool.shape() || k_pool.shape(2) != page_size ||
        !k_pool.flags().row_contiguous || k_pool.offset() != 0 ||
        !v_pool.flags().row_contiguous || v_pool.offset() != 0) {
      return false;
    }
    const int num_kv_heads = k_pool.shape(1);
    const int head_dim = k_pool.shape(3);
    if (num_kv_heads < 1 || head_dim < 32 || head_dim > 256 ||
        (head_dim % 32) != 0 || rope_dims > head_dim) {
      return false;
    }
    if (qg.dtype() != bfloat16 || k_in.dtype() != bfloat16 ||
        v_in.dtype() != bfloat16 ||
        (qnw.dtype() != float32 && qnw.dtype() != bfloat16) ||
        (knw.dtype() != float32 && knw.dtype() != bfloat16) ||
        (slot_mapping.dtype() != int32 && slot_mapping.dtype() != int64)) {
      return false;
    }
    const size_t kv_row_elems =
        static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim);
    if (k_in.size() == 0 || (k_in.size() % kv_row_elems) != 0 ||
        v_in.size() != k_in.size()) {
      return false;
    }
    const int64_t rows = static_cast<int64_t>(k_in.size() / kv_row_elems);
    if (rows < 1 || rows > 65535 ||
        slot_mapping.size() != static_cast<size_t>(rows) ||
        qnw.size() != static_cast<size_t>(head_dim) ||
        knw.size() != static_cast<size_t>(head_dim)) {
      return false;
    }
    const size_t qg_head_unit =
        static_cast<size_t>(rows) * static_cast<size_t>(2 * head_dim);
    if (qg.size() == 0 || (qg.size() % qg_head_unit) != 0) {
      return false;
    }
    const int num_q_heads = static_cast<int>(qg.size() / qg_head_unit);
    if (num_q_heads < 1 || (num_q_heads % num_kv_heads) != 0) {
      return false;
    }

    const bool has_cos_sin = (rope_dims > 0) && (cos_tbl_h != nullptr);
    const int64_t half_rope = rope_dims / 2;
    std::vector<array> inputs{
        qg, k_in, v_in, qnw, knw, slot_mapping, k_pool, v_pool};
    if (has_cos_sin) {
      const auto& cos_tbl = *reinterpret_cast<array*>(cos_tbl_h);
      const auto& sin_tbl = *reinterpret_cast<array*>(sin_tbl_h);
      if (cos_tbl.dtype() != bfloat16 || sin_tbl.dtype() != bfloat16 ||
          cos_tbl.size() != static_cast<size_t>(rows * half_rope) ||
          sin_tbl.size() != static_cast<size_t>(rows * half_rope)) {
        return false;
      }
      inputs.push_back(cos_tbl);
      inputs.push_back(sin_tbl);
    } else if (rope_dims > 0) {
      if (!positions_h || !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return false;
      }
      const auto& pos = *reinterpret_cast<array*>(positions_h);
      if (pos.dtype() != int32 || pos.size() != static_cast<size_t>(rows)) {
        return false;
      }
      inputs.push_back(pos);
    }

    std::vector<Shape> shapes{
        Shape{1, num_q_heads, static_cast<int>(rows), head_dim},
        k_pool.shape(),
        v_pool.shape(),
    };
    std::vector<Dtype> dtypes{bfloat16, k_pool.dtype(), v_pool.dtype()};
    if (is_int8) {
      if (!k_scales_h || !v_scales_h || !out_k_scales || !out_v_scales) {
        return false;
      }
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (ks.dtype() != float32 || vs.dtype() != float32 ||
          ks.shape() != Shape{k_pool.shape(0), num_kv_heads, page_size} ||
          vs.shape() != ks.shape() || !ks.flags().row_contiguous ||
          ks.offset() != 0 || !vs.flags().row_contiguous || vs.offset() != 0) {
        return false;
      }
      inputs.push_back(ks);
      inputs.push_back(vs);
      shapes.push_back(ks.shape());
      shapes.push_back(vs.shape());
      dtypes.push_back(float32);
      dtypes.push_back(float32);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(shapes),
        std::move(dtypes),
        std::make_shared<Qwen4SparseQsaQkvPrepStoreIndexed>(
            stream,
            static_cast<uint32_t>(num_q_heads),
            static_cast<uint32_t>(num_kv_heads),
            static_cast<uint32_t>(head_dim),
            static_cast<uint32_t>(page_size),
            static_cast<uint32_t>(rope_dims),
            rope_theta,
            is_int8,
            has_cos_sin,
            eps,
            weight_offset),
        std::move(inputs));
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    if (is_int8) {
      *out_k_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
      *out_v_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(results[4])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_sparse_qsa_qkv_prep_store_indexed: " << e.what()
              << std::endl;
  }
#else
  (void)qg_h;
  (void)k_in_h;
  (void)v_in_h;
  (void)q_norm_w_h;
  (void)k_norm_w_h;
  (void)positions_h;
  (void)cos_tbl_h;
  (void)sin_tbl_h;
  (void)slot_mapping_h;
  (void)k_pool_h;
  (void)v_pool_h;
  (void)k_scales_h;
  (void)v_scales_h;
  (void)page_size;
  (void)rope_dims;
  (void)rope_theta;
  (void)eps;
  (void)weight_offset;
#endif
  return false;
}

extern "C" mlx_array* mlx_qwen4_block_indexer_q_prep(
    mlx_array* iq_raw_h,
    mlx_array* q_norm_w_h,
    mlx_array* positions_h,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h,
    int32_t num_heads,
    int32_t base_pos,
    int32_t rope_dims,
    float rope_theta,
    float eps,
    float weight_offset) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!iq_raw_h || !q_norm_w_h || num_heads < 1 || rope_dims < 0 ||
        (rope_dims % 2) != 0 || !std::isfinite(eps) || eps <= 0.0f ||
        !std::isfinite(weight_offset) || !metal_gpu_ready()) {
      return nullptr;
    }
    if ((cos_tbl_h != nullptr) != (sin_tbl_h != nullptr)) {
      return nullptr;
    }
    auto& d = metal::device(Device::gpu);
    if (!metallib_has_symbol(d, "qwen4_block_indexer_q_prep")) {
      return nullptr;
    }

    const auto& iq_raw = *reinterpret_cast<array*>(iq_raw_h);
    const auto& qnw = *reinterpret_cast<array*>(q_norm_w_h);
    if (iq_raw.dtype() != bfloat16 ||
        (qnw.dtype() != float32 && qnw.dtype() != bfloat16)) {
      return nullptr;
    }
    const int head_dim = static_cast<int>(qnw.size());
    if (head_dim < 32 || head_dim > 256 || (head_dim % 32) != 0 ||
        rope_dims > head_dim) {
      return nullptr;
    }
    const size_t row_elems =
        static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
    if (iq_raw.size() == 0 || (iq_raw.size() % row_elems) != 0) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(iq_raw.size() / row_elems);
    if (rows < 1 || rows > 65535) {
      return nullptr;
    }

    const bool has_cos_sin = (rope_dims > 0) && (cos_tbl_h != nullptr);
    const bool has_positions =
        (rope_dims > 0) && (!has_cos_sin) && (positions_h != nullptr);
    const int64_t half_rope = rope_dims / 2;
    std::vector<array> inputs{iq_raw, qnw};
    if (has_cos_sin) {
      const auto& cos_tbl = *reinterpret_cast<array*>(cos_tbl_h);
      const auto& sin_tbl = *reinterpret_cast<array*>(sin_tbl_h);
      if (cos_tbl.dtype() != bfloat16 || sin_tbl.dtype() != bfloat16 ||
          cos_tbl.size() != static_cast<size_t>(rows * half_rope) ||
          sin_tbl.size() != static_cast<size_t>(rows * half_rope)) {
        return nullptr;
      }
      inputs.push_back(cos_tbl);
      inputs.push_back(sin_tbl);
    } else if (rope_dims > 0) {
      if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return nullptr;
      }
      if (has_positions) {
        const auto& pos = *reinterpret_cast<array*>(positions_h);
        if (pos.dtype() != int32 || pos.size() != static_cast<size_t>(rows)) {
          return nullptr;
        }
        inputs.push_back(pos);
      }
    }

    auto out = array(
        Shape{static_cast<int>(rows), num_heads, head_dim},
        bfloat16,
        std::make_shared<Qwen4BlockIndexerQPrep>(
            default_stream(Device::gpu),
            static_cast<uint32_t>(num_heads),
            static_cast<uint32_t>(head_dim),
            base_pos,
            static_cast<uint32_t>(rope_dims),
            rope_theta,
            has_cos_sin,
            has_positions,
            eps,
            weight_offset),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen4_block_indexer_q_prep: " << e.what() << std::endl;
  }
#else
  (void)iq_raw_h;
  (void)q_norm_w_h;
  (void)positions_h;
  (void)cos_tbl_h;
  (void)sin_tbl_h;
  (void)num_heads;
  (void)base_pos;
  (void)rope_dims;
  (void)rope_theta;
  (void)eps;
  (void)weight_offset;
#endif
  return nullptr;
}

static bool qwen4_block_indexer_k_pool_store_impl(
    mlx_array* k_rows_h,
    mlx_array* tail0_h,
    mlx_array* tail1_h,
    mlx_array* tail2_h,
    int32_t tail_len,
    mlx_array* row_indices_h,
    mlx_array* k_norm_w_h,
    mlx_array* block_start_pos_h,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h,
    mlx_array* block_slots_h,
    mlx_array* index_plane_h,
    int32_t num_blocks,
    int32_t ratio,
    int32_t base_pos,
    int32_t rope_dims,
    float rope_theta,
    float eps,
    float weight_offset,
    mlx_array** out_keys,
    mlx_array** out_plane,
    const char* log_tag) {
  if (out_keys) *out_keys = nullptr;
  if (out_plane) *out_plane = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill;
    if (!k_rows_h || !k_norm_w_h || tail_len < 0 || tail_len > 3 ||
        num_blocks < 1 || num_blocks > 65535 || ratio < 1 || ratio > 16 ||
        rope_dims < 0 || (rope_dims % 2) != 0 || !std::isfinite(eps) ||
        eps <= 0.0f || !std::isfinite(weight_offset) || !metal_gpu_ready()) {
      return false;
    }
    if ((cos_tbl_h != nullptr) != (sin_tbl_h != nullptr)) {
      return false;
    }
    const bool write_out_keys = (out_keys != nullptr);
    const bool write_plane = (index_plane_h != nullptr);
    if (!write_out_keys && !write_plane) {
      return false;
    }
    if (write_plane && (!block_slots_h || !out_plane)) {
      return false;
    }
    auto& d = metal::device(Device::gpu);
    const char* req_sym = (tail_len > 0)
        ? "qwen4_block_indexer_k_pool_store_tail"
        : "qwen4_block_indexer_k_pool_store";
    if (!metallib_has_symbol(d, req_sym)) {
      return false;
    }

    const auto& k_rows = *reinterpret_cast<array*>(k_rows_h);
    const auto& knw = *reinterpret_cast<array*>(k_norm_w_h);
    if (k_rows.dtype() != bfloat16 ||
        (knw.dtype() != float32 && knw.dtype() != bfloat16)) {
      return false;
    }
    const int head_dim = static_cast<int>(knw.size());
    if (head_dim < 32 || head_dim > 256 || (head_dim % 32) != 0 ||
        rope_dims > head_dim) {
      return false;
    }
    if (k_rows.size() == 0 ||
        (k_rows.size() % static_cast<size_t>(head_dim)) != 0) {
      return false;
    }
    const int64_t k_in_rows =
        static_cast<int64_t>(k_rows.size() / static_cast<size_t>(head_dim));

    std::vector<array> inputs{k_rows, knw};
    mlx_array* tail_handles[3] = {tail0_h, tail1_h, tail2_h};
    for (int32_t t = 0; t < tail_len; ++t) {
      if (!tail_handles[t]) {
        return false;
      }
      const auto& tail_arr = *reinterpret_cast<array*>(tail_handles[t]);
      if (tail_arr.dtype() != bfloat16 ||
          tail_arr.size() != static_cast<size_t>(head_dim)) {
        return false;
      }
      inputs.push_back(tail_arr);
    }

    const bool has_row_indices = (row_indices_h != nullptr);
    if (has_row_indices) {
      const auto& ridx = *reinterpret_cast<array*>(row_indices_h);
      if (ridx.dtype() != int32 ||
          ridx.size() !=
              static_cast<size_t>(num_blocks) * static_cast<size_t>(ratio)) {
        return false;
      }
      inputs.push_back(ridx);
    } else if (k_in_rows + tail_len < static_cast<int64_t>(num_blocks) * ratio) {
      return false;
    }

    const bool has_cos_sin = (rope_dims > 0) && (cos_tbl_h != nullptr);
    const bool has_positions =
        (rope_dims > 0) && (!has_cos_sin) && (block_start_pos_h != nullptr);
    const int64_t half_rope = rope_dims / 2;
    if (has_cos_sin) {
      const auto& cos_tbl = *reinterpret_cast<array*>(cos_tbl_h);
      const auto& sin_tbl = *reinterpret_cast<array*>(sin_tbl_h);
      if (cos_tbl.dtype() != bfloat16 || sin_tbl.dtype() != bfloat16 ||
          cos_tbl.size() != static_cast<size_t>(num_blocks * half_rope) ||
          sin_tbl.size() != static_cast<size_t>(num_blocks * half_rope)) {
        return false;
      }
      inputs.push_back(cos_tbl);
      inputs.push_back(sin_tbl);
    } else if (rope_dims > 0) {
      if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return false;
      }
      if (has_positions) {
        const auto& pos = *reinterpret_cast<array*>(block_start_pos_h);
        if (pos.dtype() != int32 ||
            pos.size() != static_cast<size_t>(num_blocks)) {
          return false;
        }
        inputs.push_back(pos);
      }
    }

    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    if (write_out_keys) {
      shapes.push_back(Shape{num_blocks, head_dim});
      dtypes.push_back(bfloat16);
    }
    if (write_plane) {
      const auto& slots = *reinterpret_cast<array*>(block_slots_h);
      const auto& plane = *reinterpret_cast<array*>(index_plane_h);
      if ((slots.dtype() != int32 && slots.dtype() != int64) ||
          slots.size() != static_cast<size_t>(num_blocks) ||
          plane.dtype() != bfloat16 || plane.ndim() < 2 ||
          plane.shape(-1) != head_dim || !plane.flags().row_contiguous ||
          plane.offset() != 0) {
        return false;
      }
      inputs.push_back(slots);
      inputs.push_back(plane);
      shapes.push_back(plane.shape());
      dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(shapes),
        std::move(dtypes),
        std::make_shared<Qwen4BlockIndexerKPoolStore>(
            stream,
            static_cast<uint32_t>(num_blocks),
            static_cast<uint32_t>(ratio),
            static_cast<uint32_t>(head_dim),
            base_pos,
            static_cast<uint32_t>(rope_dims),
            rope_theta,
            has_row_indices,
            has_cos_sin,
            has_positions,
            write_out_keys,
            write_plane,
            eps,
            weight_offset,
            static_cast<uint32_t>(tail_len)),
        std::move(inputs));
    size_t out_i = 0;
    if (write_out_keys) {
      *out_keys =
          reinterpret_cast<mlx_array*>(new array(std::move(results[out_i++])));
    }
    if (write_plane) {
      *out_plane =
          reinterpret_cast<mlx_array*>(new array(std::move(results[out_i++])));
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << log_tag << ": " << e.what() << std::endl;
  }
#else
  (void)k_rows_h;
  (void)tail0_h;
  (void)tail1_h;
  (void)tail2_h;
  (void)tail_len;
  (void)row_indices_h;
  (void)k_norm_w_h;
  (void)block_start_pos_h;
  (void)cos_tbl_h;
  (void)sin_tbl_h;
  (void)block_slots_h;
  (void)index_plane_h;
  (void)num_blocks;
  (void)ratio;
  (void)base_pos;
  (void)rope_dims;
  (void)rope_theta;
  (void)eps;
  (void)weight_offset;
  (void)log_tag;
#endif
  return false;
}

extern "C" bool mlx_qwen4_block_indexer_k_pool_store(
    mlx_array* k_rows_h,
    mlx_array* row_indices_h,
    mlx_array* k_norm_w_h,
    mlx_array* block_start_pos_h,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h,
    mlx_array* block_slots_h,
    mlx_array* index_plane_h,
    int32_t num_blocks,
    int32_t ratio,
    int32_t base_pos,
    int32_t rope_dims,
    float rope_theta,
    float eps,
    float weight_offset,
    mlx_array** out_keys,
    mlx_array** out_plane) {
  return qwen4_block_indexer_k_pool_store_impl(
      k_rows_h,
      nullptr,
      nullptr,
      nullptr,
      0,
      row_indices_h,
      k_norm_w_h,
      block_start_pos_h,
      cos_tbl_h,
      sin_tbl_h,
      block_slots_h,
      index_plane_h,
      num_blocks,
      ratio,
      base_pos,
      rope_dims,
      rope_theta,
      eps,
      weight_offset,
      out_keys,
      out_plane,
      "mlx_qwen4_block_indexer_k_pool_store");
}

extern "C" bool mlx_qwen4_block_indexer_k_pool_store_tail(
    mlx_array* k_rows_h,
    mlx_array* tail0_h,
    mlx_array* tail1_h,
    mlx_array* tail2_h,
    int32_t tail_len,
    mlx_array* row_indices_h,
    mlx_array* k_norm_w_h,
    mlx_array* block_start_pos_h,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h,
    mlx_array* block_slots_h,
    mlx_array* index_plane_h,
    int32_t num_blocks,
    int32_t ratio,
    int32_t base_pos,
    int32_t rope_dims,
    float rope_theta,
    float eps,
    float weight_offset,
    mlx_array** out_keys,
    mlx_array** out_plane) {
  return qwen4_block_indexer_k_pool_store_impl(
      k_rows_h,
      tail0_h,
      tail1_h,
      tail2_h,
      tail_len,
      row_indices_h,
      k_norm_w_h,
      block_start_pos_h,
      cos_tbl_h,
      sin_tbl_h,
      block_slots_h,
      index_plane_h,
      num_blocks,
      ratio,
      base_pos,
      rope_dims,
      rope_theta,
      eps,
      weight_offset,
      out_keys,
      out_plane,
      "mlx_qwen4_block_indexer_k_pool_store_tail");
}
