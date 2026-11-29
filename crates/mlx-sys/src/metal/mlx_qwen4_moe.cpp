// AOT Grouped MoE primitive for Qwen3.8-Flash-Next (E <= 512, top_k <= 16).
// 100% GPU-resident grouping + indirect dispatch + unified shared Q8_0 +
// deduped affine Q5_1/Q8_0 down, backed by `qwen4/qwen4_moe.metal` in
// `paged_attn.metallib` (0 JIT).
#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include "metal/qwen4/qwen4_moe_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_paged_metallib.h"
#include "mlx_splash_moe_workspace.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlx::core::qwen4_moe {

namespace {

#ifdef MLX_NODE_METAL_ENABLED
// Build the 65,536-entry BF16 sigmoid LUT directly on CPU in an MLX allocator
// buffer (128 KiB): zero Metal JIT compile and zero blocking GPU eval on cold
// start. Matches Metal `unary_ops.h::Sigmoid` (`1 / (1 + precise::exp(|x|))`
// with BF16 intermediate rounding) across all finite, subnormal, +-0, +-Inf,
// and NaN bit patterns.
const array& prebuilt_bf16_sigmoid_table() {
  static const array table = [] {
    auto f32_to_bf16_bits = [](float v) -> uint16_t {
      uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
      }
      const uint32_t round_bias = 0x7fffu + ((bits >> 16) & 1u);
      return static_cast<uint16_t>((bits + round_bias) >> 16);
    };
    auto bf16_bits_to_f32 = [](uint16_t b) -> float {
      const uint32_t bits = static_cast<uint32_t>(b) << 16;
      float v = 0.0f;
      std::memcpy(&v, &bits, sizeof(v));
      return v;
    };
    auto bf16_round = [&](float v) -> float {
      return bf16_bits_to_f32(f32_to_bf16_bits(v));
    };

    auto data = allocator::malloc(65536 * sizeof(uint16_t));
    auto* dst = static_cast<uint16_t*>(data.buffer().raw_ptr());
    for (uint32_t i = 0; i < 65536u; ++i) {
      const float x = bf16_bits_to_f32(static_cast<uint16_t>(i));
      if (std::isnan(x)) {
        dst[i] = f32_to_bf16_bits(x);
        continue;
      }
      const float ax = std::fabs(x);
      const float ex_bf = bf16_round(std::exp(ax));
      const float denom_bf = bf16_round(1.0f + ex_bf);
      const float y_bf = bf16_round(1.0f / denom_bf);
      const float out_bf = (x < 0.0f) ? y_bf : bf16_round(1.0f - y_bf);
      dst[i] = f32_to_bf16_bits(out_bf);
    }
    return array(std::move(data), {65536}, bfloat16);
  }();
  return table;
}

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

MTL::ComputePipelineState* get_cached_q4_moe_pipe(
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
      d, "qwen4_moe", "grouped", name);
  cache.emplace(name, pipe);
  return pipe;
}

inline void bind_routed_weight(
    metal::CommandEncoder& enc,
    const array& weight,
    int idx,
    uint32_t num_experts,
    uint32_t expert_bound) {
  // Charge only the active-expert upper bound (`min(E, R * top_k)`) to MLX's
  // command-buffer memory budget so a single MoE visit does not force premature
  // CB commits mid-layer.
  const bool bounded = expert_bound < num_experts &&
      weight.ndim() == 2 &&
      (weight.shape(0) % static_cast<int>(num_experts)) == 0 &&
      weight.flags().row_contiguous &&
      weight.offset() == 0 &&
      weight.data_size() == weight.size() &&
      (weight.data_size() % num_experts) == 0;
  if (bounded) {
    const size_t units_per_expert = weight.data_size() / num_experts;
    enc.set_input_array_with_budget(
        weight, idx, units_per_expert * expert_bound);
  } else {
    enc.set_input_array(weight, idx);
  }
}

// Single persistent stream workspace (< 5 MiB) for R <= 16:
// For Flash-Next (R <= 16, top_k = 10, H = 2560, I = 640):
//   gathered:  55 * 8 * 2560 * 2 = 2.15 MiB
//   hidden:    (55 * 8 + 160) * 640 * 2 = 0.73 MiB
//   projected: 176 * 2560 * 2 = 0.86 MiB
//   meta:      < 0.01 MiB
//   total:     ~3.75 MiB (< 5 MiB cap -> 100% persistent hit rate, 0 mallocs).
const std::vector<array>* try_qwen4_moe_workspace(
    Stream s,
    metal::CommandEncoder& enc,
    const Q4MoeParams& p) {
  if (p.rows > 16u || p.tile_rows != 8u || p.col_cutoff < 2u) {
    return nullptr;
  }
  constexpr size_t kWorkspaceCapBytes = size_t(5) << 20;
  const uint32_t ws_rows = 16u;
  const uint32_t ws_total_routes = ws_rows * p.top_k;
  const uint32_t ws_shared_tiles = (ws_rows + 7u) / 8u;
  const uint32_t ws_max_tiles = ws_total_routes + ws_shared_tiles;
  const uint32_t ws_max_nax_tiles = ws_total_routes / (p.col_cutoff + 1u) + ws_shared_tiles;
  const uint32_t ws_nax_rows = ws_max_nax_tiles * 8u;
  const uint32_t ws_hidden_rows = ws_nax_rows + ws_total_routes;
  const uint32_t ws_proj_rows = ws_total_routes + ws_rows;

  const size_t est_bytes =
      size_t(ws_max_tiles) * sizeof(Q4MoeTile) +
      sizeof(Q4MoeTileCount) +
      size_t(ws_proj_rows) * 4 +
      size_t(ws_proj_rows) * 4 +
      size_t(2u * ws_max_tiles) * 4 +
      size_t(ws_nax_rows) * size_t(p.hidden) * 2 +
      size_t(ws_hidden_rows) * size_t(p.intermediate) * 2 +
      size_t(ws_proj_rows) * size_t(p.hidden) * 2;
  if (est_bytes > kWorkspaceCapBytes) {
    return nullptr;
  }

  const uint64_t identity =
      0x5157454E344D4F45ULL ^
      (uint64_t(p.hidden) << 32) ^
      (uint64_t(p.intermediate) << 16) ^
      (uint64_t(p.top_k) << 8) ^
      uint64_t(p.col_cutoff);

  std::vector<splash_moe::persistent_workspace::Spec> specs = {
      {{static_cast<int>(ws_max_tiles), 4}, uint32},
      {{static_cast<int>(sizeof(Q4MoeTileCount) / sizeof(uint32_t))}, uint32},
      {{static_cast<int>(ws_proj_rows)}, uint32},
      {{static_cast<int>(ws_proj_rows)}, uint32},
      {{static_cast<int>(2u * ws_max_tiles)}, uint32},
      {{static_cast<int>(ws_nax_rows), static_cast<int>(p.hidden)}, bfloat16},
      {{static_cast<int>(ws_hidden_rows), static_cast<int>(p.intermediate)}, bfloat16},
      {{static_cast<int>(ws_proj_rows), static_cast<int>(p.hidden)}, bfloat16},
  };
  return splash_moe::persistent_workspace::try_workspace_capped(
      s, enc, identity, specs, kWorkspaceCapBytes);
}
#endif

class Qwen4GroupedMoe : public UnaryPrimitive {
 public:
  Qwen4GroupedMoe(
      Stream s,
      Q4MoeParams params,
      int gate_bits,
      int down_bits,
      bool scores_f32)
      : UnaryPrimitive(s),
        p_(params),
        gate_bits_(gate_bits),
        down_bits_(down_bits),
        scores_f32_(scores_f32) {}

  DEFINE_NAME(Qwen4GroupedMoe)

  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Qwen4GroupedMoe&>(other);
    return gate_bits_ == rhs.gate_bits_ &&
        down_bits_ == rhs.down_bits_ &&
        scores_f32_ == rhs.scores_f32_ &&
        std::memcmp(&p_, &rhs.p_, sizeof(p_)) == 0;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4GroupedMoe requires a Metal 4 NAX device");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override;

 private:
  Q4MoeParams p_;
  int gate_bits_;
  int down_bits_;
  bool scores_f32_;
};

#ifdef MLX_NODE_METAL_ENABLED
void Qwen4GroupedMoe::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  // Normalize all 23 inputs strictly BEFORE binding any pipeline or buffer.
  std::vector<array> a;
  a.reserve(inputs.size());
  for (const auto& inp : inputs) {
    a.push_back(ensure_aligned_contiguous(inp, s, enc));
  }

  Q4MoeParams p = p_;
  p.rows = static_cast<uint32_t>(a[0].shape(1));
  const uint32_t total_routes = p.rows * p.top_k;
  const uint32_t shared_tiles = (p.rows + p.tile_rows - 1u) / p.tile_rows;
  const uint32_t max_routed_tiles = std::min(
      total_routes,
      (total_routes + p.tile_rows - 1u) / p.tile_rows + p.experts - 1u);
  const uint32_t max_tiles = max_routed_tiles + shared_tiles;
  const uint32_t max_nax_tiles =
      total_routes / (p.col_cutoff + 1u) + shared_tiles;
  p.max_tiles = max_tiles;
  p.max_nax_tiles = max_nax_tiles;

  out.set_data(allocator::malloc(out.nbytes()));

  auto set_kernel = [&](const std::string& name) {
    enc.set_compute_pipeline_state(get_cached_q4_moe_pipe(d, name));
  };
  const uint32_t expert_bound = std::min(p.experts, total_routes);
  auto bind_routed = [&](const array& weight, int idx) {
    bind_routed_weight(enc, weight, idx, p.experts, expert_bound);
  };
  auto make_temp = [&](Shape shape, Dtype dtype) {
    array tmp(std::move(shape), dtype, nullptr, {});
    tmp.set_data(allocator::malloc(tmp.nbytes()));
    enc.add_temporary(tmp);
    return tmp;
  };

  const std::vector<array>* workspace = try_qwen4_moe_workspace(s, enc, p);
  auto scratch = [&](size_t slot, Shape shape, Dtype dtype) {
    return workspace ? (*workspace)[slot] : make_temp(std::move(shape), dtype);
  };

  const int nax_rows = static_cast<int>(max_nax_tiles * p.tile_rows);
  const int hidden_rows = static_cast<int>(nax_rows + total_routes);
  const int proj_rows = static_cast<int>(total_routes + p.rows);

  auto tiles = scratch(0, {static_cast<int>(max_tiles), 4}, uint32);
  auto count = scratch(
      1, {static_cast<int>(sizeof(Q4MoeTileCount) / sizeof(uint32_t))}, uint32);
  auto routes = scratch(2, {proj_rows}, uint32);
  auto inverse = scratch(3, {proj_rows}, uint32);
  auto tile_lists = scratch(4, {static_cast<int>(2u * max_tiles)}, uint32);
  auto gathered = scratch(5, {nax_rows, static_cast<int>(p.hidden)}, bfloat16);
  auto hidden = scratch(6, {hidden_rows, static_cast<int>(p.intermediate)}, bfloat16);
  auto projected = scratch(7, {proj_rows, static_cast<int>(p.hidden)}, bfloat16);

  // Stage 1: GPU grouping (1 TG x 512 threads, E <= 512, 0 host readback).
  set_kernel("qwen4_moe_group");
  enc.set_input_array(a[1], 0);
  enc.set_output_array(tiles, 1);
  enc.set_output_array(count, 2);
  enc.set_output_array(routes, 3);
  enc.set_output_array(inverse, 4);
  enc.set_output_array(tile_lists, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(512, 1, 1));

  // Stage 2: Indirect gather for nax_tiles ONLY (zero-padded to 8 rows).
  set_kernel("qwen4_moe_gather");
  enc.set_input_array(a[0], 0);
  enc.set_input_array(routes, 1);
  enc.set_input_array(tiles, 2);
  enc.set_input_array(tile_lists, 3);
  enc.set_input_array(count, 4);
  enc.set_output_array(gathered, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + offsetof(Q4MoeTileCount, gather_grid),
      MTL::Size(256, 1, 1));

  // Stage 3A: Direct-gather COL Gate/Up (routed tiles with live_rows in 1..2).
  // Binds routed gate/up banks once at slots 4..9 with sparse active-expert budget;
  // Stage 3B immediately reuses the exact same slots 4..9 on the live encoder so
  // MLX keeps the sparse CB budget discount intact without mid-layer CB flushes.
  set_kernel(gate_bits_ == 4 ? "qwen4_moe_col_gu_q4k" : "qwen4_moe_col_gu_q5k");
  enc.set_input_array(a[0], 0);
  enc.set_input_array(routes, 1);
  enc.set_input_array(tiles, 2);
  enc.set_input_array(tile_lists, 3);
  bind_routed(a[3], 4);
  bind_routed(a[4], 5);
  bind_routed(a[5], 6);
  bind_routed(a[6], 7);
  bind_routed(a[7], 8);
  bind_routed(a[8], 9);
  enc.set_input_array(count, 10);
  enc.set_output_array(hidden, 11);
  enc.set_bytes(p, 12);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + offsetof(Q4MoeTileCount, col_gu_grid),
      MTL::Size(64, 1, 1));

  // Stage 3B: 2-SG NAX Gate/Up (routed live >= 3 + unified shared Q8_0).
  // Slots 4..9 remain bound to rg_w..ru_b from Stage 3A on the same encoder.
  set_kernel(gate_bits_ == 4 ? "qwen4_moe_nax_gu_q4k" : "qwen4_moe_nax_gu_q5k");
  enc.set_input_array(gathered, 0);
  enc.set_input_array(a[22], 1);
  enc.set_input_array(tiles, 2);
  enc.set_input_array(tile_lists, 3);
  enc.set_input_array(count, 10);
  enc.set_output_array(hidden, 11);
  enc.set_bytes(p, 12);
  enc.set_input_array(a[12], 13);
  enc.set_input_array(a[13], 14);
  enc.set_input_array(a[14], 15);
  enc.set_input_array(a[15], 16);
  enc.set_input_array(a[16], 17);
  enc.set_input_array(a[17], 18);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + offsetof(Q4MoeTileCount, nax_gu_grid),
      MTL::Size(64, 1, 1));

  // Stage 4A: COL Down (routed tiles with live_rows in 1..2, Affine Q5_1/Q8_0).
  // Binds routed down bank once at slots 4..6 with sparse active-expert budget.
  set_kernel(down_bits_ == 5 ? "qwen4_moe_col_dn_a5" : "qwen4_moe_col_dn_a8");
  enc.set_input_array(hidden, 0);
  enc.set_input_array(tiles, 1);
  enc.set_input_array(tile_lists, 2);
  enc.set_input_array(count, 3);
  bind_routed(a[9], 4);
  bind_routed(a[10], 5);
  bind_routed(a[11], 6);
  enc.set_output_array(projected, 7);
  enc.set_bytes(p, 8);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + offsetof(Q4MoeTileCount, col_dn_grid),
      MTL::Size(64, 1, 1));

  // Stage 4B: 2-SG NAX Down (routed live >= 3 + unified shared Q8_0).
  // Slots 4..6 remain bound to rd_w..rd_b from Stage 4A on the same encoder.
  set_kernel(down_bits_ == 5 ? "qwen4_moe_nax_dn_a5" : "qwen4_moe_nax_dn_a8");
  enc.set_input_array(hidden, 0);
  enc.set_input_array(tiles, 1);
  enc.set_input_array(tile_lists, 2);
  enc.set_input_array(count, 3);
  enc.set_output_array(projected, 7);
  enc.set_bytes(p, 8);
  enc.set_input_array(a[18], 9);
  enc.set_input_array(a[19], 10);
  enc.set_input_array(a[20], 11);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + offsetof(Q4MoeTileCount, nax_dn_grid),
      MTL::Size(64, 1, 1));

  // Stage 5: Atomic-free exact 8-lane fold + shared sigmoid combine.
  set_kernel(scores_f32_ ? "qwen4_moe_combine_f32" : "qwen4_moe_combine_bf16");
  enc.set_input_array(projected, 0);
  enc.set_input_array(inverse, 1);
  enc.set_input_array(a[2], 2);
  enc.set_input_array(a[21], 3);
  enc.set_input_array(a[22], 4);
  enc.set_output_array(out, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups(
      MTL::Size(p.rows, (p.hidden + 255u) / 256u, 1u),
      MTL::Size(256u, 1u, 1u));
}
#else
void Qwen4GroupedMoe::eval_gpu(const std::vector<array>&, array&) {
  throw std::runtime_error("Qwen4GroupedMoe requires a Metal 4 NAX device");
}
#endif

} // namespace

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

std::optional<array> grouped_routed_shared(const std::vector<array>& a) {
#ifdef MLX_NODE_METAL_ENABLED
  if (!available() || a.size() != 22) {
    return std::nullopt;
  }
  if (a[0].ndim() != 3 || a[0].shape(0) != 1 || a[0].dtype() != bfloat16) {
    return std::nullopt;
  }
  const int rows = a[0].shape(1);
  const int hidden = a[0].shape(2);
  if (rows < 1 || rows > 32 || hidden < 256 || (hidden % 256) != 0) {
    return std::nullopt;
  }
  if (a[1].ndim() != 1 || a[1].dtype() != uint32 || (a[1].size() % rows) != 0) {
    return std::nullopt;
  }
  const int top_k = static_cast<int>(a[1].size() / rows);
  if (top_k < 1 || top_k > 16 || a[2].size() != a[1].size() ||
      (a[2].dtype() != bfloat16 && a[2].dtype() != float32)) {
    return std::nullopt;
  }
  if (a[21].shape() != Shape{1, rows, 1} || a[21].dtype() != bfloat16) {
    return std::nullopt;
  }
  // Infer runtime intermediate I from shared gate weight [I, H/4] and E from routed gate [E*I, ...].
  if (a[12].ndim() != 2 || a[3].ndim() != 2 || a[9].ndim() != 2) {
    return std::nullopt;
  }
  const int intermediate = a[12].shape(0);
  if (intermediate < 32 || (intermediate % 32) != 0 ||
      (a[3].shape(0) % intermediate) != 0) {
    return std::nullopt;
  }
  const int experts = a[3].shape(0) / intermediate;
  if (experts < 1 || experts > 512) {
    return std::nullopt;
  }
  const int gate_bits = a[3].shape(1) * 32 / hidden;
  const int down_bits = a[9].shape(1) * 32 / intermediate;
  if ((gate_bits != 4 && gate_bits != 5) || (down_bits != 5 && down_bits != 8)) {
    return std::nullopt;
  }
  for (int base : {3, 6}) {
    if (a[base].shape() != Shape{experts * intermediate, hidden * gate_bits / 32} ||
        a[base].dtype() != uint32 ||
        a[base + 1].shape() != Shape{experts * intermediate, hidden / 16} ||
        a[base + 1].dtype() != uint8 ||
        a[base + 2].shape() != Shape{experts * intermediate, hidden / 128} ||
        a[base + 2].dtype() != float16) {
      return std::nullopt;
    }
  }
  if (a[9].shape() != Shape{experts * hidden, intermediate * down_bits / 32} ||
      a[9].dtype() != uint32 ||
      a[10].shape() != Shape{experts * hidden, intermediate / 32} ||
      a[10].dtype() != float16 ||
      a[11].shape() != a[10].shape() ||
      a[11].dtype() != float16) {
    return std::nullopt;
  }
  for (int base : {12, 15, 18}) {
    const int n = base == 18 ? hidden : intermediate;
    const int k = base == 18 ? intermediate : hidden;
    if (a[base].shape() != Shape{n, k / 4} ||
        a[base].dtype() != uint32 ||
        a[base + 1].shape() != Shape{n, k / 32} ||
        a[base + 1].dtype() != float16 ||
        a[base + 2].shape() != a[base + 1].shape() ||
        a[base + 2].dtype() != float16) {
      return std::nullopt;
    }
  }

  Q4MoeParams p{};
  p.rows = static_cast<uint32_t>(rows);
  p.hidden = static_cast<uint32_t>(hidden);
  p.intermediate = static_cast<uint32_t>(intermediate);
  p.experts = static_cast<uint32_t>(experts);
  p.top_k = static_cast<uint32_t>(top_k);
  p.tile_rows = 8u;
  p.col_cutoff = 2u;
  const uint32_t total_routes = p.rows * p.top_k;
  const uint32_t shared_tiles = (p.rows + 7u) / 8u;
  p.max_tiles = std::min(
      total_routes,
      (total_routes + 7u) / 8u + p.experts - 1u) + shared_tiles;
  p.max_nax_tiles = total_routes / 3u + shared_tiles;

  // Attach the CPU-prebuilt 128 KiB BF16 sigmoid table ONLY after every input
  // shape/dtype check succeeds (zero work on rejected calls, zero JIT/eval).
  std::vector<array> full;
  full.reserve(23);
  full.insert(full.end(), a.begin(), a.end());
  full.push_back(prebuilt_bf16_sigmoid_table());

  const bool scores_f32 = (a[2].dtype() == float32);
  return array(
      a[0].shape(),
      bfloat16,
      std::make_shared<Qwen4GroupedMoe>(
          to_stream(Device::gpu), p, gate_bits, down_bits, scores_f32),
      std::move(full));
#else
  (void)a;
  return std::nullopt;
#endif
}

} // namespace mlx::core::qwen4_moe

// Direct C entry point admitting arbitrary runtime dims (H % 256 == 0,
// I % 32 == 0, E <= 512, top_k <= 16, R <= 32) using the same 22-array ABI as
// `mlx_qwen4_routed_shared_experts_rows`.
extern "C" mlx_array* mlx_qwen4_grouped_moe(
    mlx_array* const* inputs,
    size_t count) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!inputs || count != 22 || !mlx::core::qwen4_moe::available()) {
      return nullptr;
    }
    std::vector<mlx::core::array> a;
    a.reserve(22);
    for (size_t i = 0; i < count; ++i) {
      if (!inputs[i]) {
        return nullptr;
      }
      a.push_back(*reinterpret_cast<mlx::core::array*>(inputs[i]));
    }
    auto out = mlx::core::qwen4_moe::grouped_routed_shared(a);
    if (!out) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "Qwen4 grouped MoE: " << e.what() << std::endl;
  }
#else
  (void)inputs;
  (void)count;
#endif
  return nullptr;
}
