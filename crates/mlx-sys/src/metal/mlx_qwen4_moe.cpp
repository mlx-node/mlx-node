// AOT Grouped MoE primitive for Qwen3.8-Flash-Next (E <= 512, top_k <= 16, M = 1..=32).
// 100% GPU-resident grouping + indirect dispatch + unified shared Q8_0 +
// deduped affine Q5_1/Q8_0 down, backed by `qwen4/qwen4_moe.metal` in
// `paged_attn.metallib` (0 JIT).
#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include "metal/qwen4/qwen4_moe_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_metal_helpers.h"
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

#ifdef MLX_NODE_METAL_ENABLED
namespace mlx_node_internal {
const mlx::core::array& qwen4_native_bf16_sigmoid_table();
} // namespace mlx_node_internal
#endif

namespace mlx::core::qwen4_moe {

namespace {

#ifdef MLX_NODE_METAL_ENABLED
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

bool nax_enabled(metal::Device& d) {
  static const bool force_non_nax = [] {
    const char* v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return !force_non_nax &&
      metal::is_nax_available() &&
      d.get_architecture_gen() >= 17;
}

inline void bind_routed_weight(
    metal::CommandEncoder& enc,
    const array& weight,
    int idx,
    uint32_t num_experts,
    uint32_t expert_bound) {
  const size_t active = std::min<size_t>(expert_bound, num_experts);
  const size_t total_bytes = weight.nbytes();
  const size_t touched_bytes =
      (num_experts > 0u && active < num_experts)
          ? (total_bytes / num_experts) * active
          : total_bytes;
  // Match mlx_inkling2_moe.cpp:206-237: normalize bytes by /32 so MLX's unit
  // budget tracks real DRAM working set across M = 1..=32 (including when
  // active == num_experts), avoiding premature mid-layer `size` CB splits.
  const size_t budget_units = std::max<size_t>(1, touched_bytes / 32u);
  enc.set_input_array_with_budget(weight, idx, budget_units);
}

// Single persistent stream workspace (16 MiB cap) covering M = 1..=32:
// For Flash-Next (R <= 32, top_k = 10, H = 2560, I = 640):
//   tiles + count + routes + inverse + tile_lists: < 0.02 MiB
//   hidden:    352 * 640 * 2  = 0.43 MiB (tightly packed, zero gather padding)
//   projected: 352 * 2560 * 2 = 1.72 MiB
//   total:     ~2.17 MiB (< 16 MiB cap -> 100% persistent hit rate, 0 mallocs).
const std::vector<array>* try_qwen4_moe_workspace(
    Stream s,
    metal::CommandEncoder& enc,
    const Q4MoeParams& p) {
  if (p.rows > 32u) {
    return nullptr;
  }
  constexpr size_t kWorkspaceCapBytes = size_t(16) << 20;
  const uint32_t ws_rows = 32u;
  const uint32_t ws_total_routes = ws_rows * p.top_k;
  const uint32_t ws_shared_tiles = (ws_rows + 7u) / 8u;
  const uint32_t ws_max_tiles = ws_total_routes + ws_shared_tiles;
  const uint32_t ws_proj_rows = ws_total_routes + ws_rows;

  const size_t est_bytes =
      size_t(ws_max_tiles) * sizeof(Q4MoeTile) +
      sizeof(Q4MoeTileCount) +
      size_t(ws_proj_rows) * 4 +
      size_t(ws_proj_rows) * 4 +
      size_t(ws_max_tiles) * 4 +
      size_t(ws_proj_rows) * size_t(p.intermediate) * 2 +
      size_t(ws_proj_rows) * size_t(p.hidden) * 2;
  if (est_bytes > kWorkspaceCapBytes) {
    return nullptr;
  }

  const uint64_t identity =
      0x5157454E344D4F46ULL ^
      (uint64_t(p.hidden) << 32) ^
      (uint64_t(p.intermediate) << 16) ^
      (uint64_t(p.top_k) << 8);

  std::vector<splash_moe::persistent_workspace::Spec> specs = {
      {{static_cast<int>(ws_max_tiles), 4}, uint32},
      {{static_cast<int>(sizeof(Q4MoeTileCount) / sizeof(uint32_t))}, uint32},
      {{static_cast<int>(ws_proj_rows)}, uint32},
      {{static_cast<int>(ws_proj_rows)}, uint32},
      {{static_cast<int>(ws_max_tiles)}, uint32},
      {{static_cast<int>(ws_proj_rows), static_cast<int>(p.intermediate)}, bfloat16},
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
    throw std::runtime_error("Qwen4GroupedMoe requires a Metal device");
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
  auto a = metal_helpers::ensure_aligned_contiguous(inputs, s, enc);

  Q4MoeParams p = p_;
  p.rows = static_cast<uint32_t>(a[0].shape(1));
  const bool use_nax = nax_enabled(d);

  // M = 1..=4 (or non-NAX) runs the bit-exact AOT direct-gather COL unified
  // kernel matching `kquant.h` + host MoE bit-for-bit with identical arithmetic
  // for every row across M = 1..=4.
  // M >= 5 on NAX runs the single m16_unified NAX pipeline (warmed once at R=5,
  // zero new pipelines across R = 7..32).
  const bool use_m16_nax = use_nax && p.rows >= 5u;
  p.tile_rows = use_m16_nax ? 16u : ((p.rows >= 9u) ? 16u : 8u);
  p.col_cutoff = use_m16_nax ? 3u : p.tile_rows;
  p.shared_active = 1u;
  p.flags = use_m16_nax ? 1u : 0u; // bit 0 = enable_lpt_sort
  p.k_part_gu = use_m16_nax ? 2u : 1u;
  p.k_part_dn = use_m16_nax ? 2u : 1u;

  const uint32_t total_routes = p.rows * p.top_k;
  const uint32_t shared_tiles = (p.rows + p.tile_rows - 1u) / p.tile_rows;
  const uint32_t max_routed_tiles = std::min(
      total_routes,
      (total_routes + p.tile_rows - 1u) / p.tile_rows + p.experts - 1u);
  const uint32_t max_tiles = max_routed_tiles + shared_tiles;
  p.max_tiles = max_tiles;
  p.max_nax_tiles = max_tiles;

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

  const int proj_rows = static_cast<int>(total_routes + p.rows);
  auto tiles = scratch(0, {static_cast<int>(max_tiles), 4}, uint32);
  auto count = scratch(
      1, {static_cast<int>(sizeof(Q4MoeTileCount) / sizeof(uint32_t))}, uint32);
  auto routes = scratch(2, {proj_rows}, uint32);
  auto inverse = scratch(3, {proj_rows}, uint32);
  auto tile_lists = scratch(4, {static_cast<int>(max_tiles)}, uint32);
  auto hidden = scratch(5, {proj_rows, static_cast<int>(p.intermediate)}, bfloat16);
  auto projected = scratch(6, {proj_rows, static_cast<int>(p.hidden)}, bfloat16);

  // Stage 1: GPU unified planner (1 TG x 512 threads, E <= 512, optional LPT sort).
  set_kernel("qwen4_moe_plan_m16");
  enc.set_input_array(a[1], 0);
  enc.set_output_array(tiles, 1);
  enc.set_output_array(count, 2);
  enc.set_output_array(routes, 3);
  enc.set_output_array(inverse, 4);
  enc.set_output_array(tile_lists, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(512, 1, 1));

  // Stage 2: Unified Direct-Gather Gate/Up + SwiGLU (routed + shared Q8_0 in 1 dispatch!).
  std::string gu_kernel;
  MTL::Size gu_tg(128u, 1u, 1u);
  size_t gu_grid_off;
  if (use_m16_nax) {
    gu_kernel = gate_bits_ == 4
        ? "qwen4_moe_nax_gu_q4k_m16_unified"
        : "qwen4_moe_nax_gu_q5k_m16_unified";
    gu_grid_off = offsetof(Q4MoeTileCount, nax_gu_grid);
  } else {
    gu_kernel = gate_bits_ == 4
        ? "qwen4_moe_col_gu_q4k_unified"
        : "qwen4_moe_col_gu_q5k_unified";
    gu_grid_off = offsetof(Q4MoeTileCount, col_gu_grid);
  }
  set_kernel(gu_kernel);
  enc.set_input_array(a[0], 0);
  enc.set_input_array(routes, 1);
  enc.set_input_array(a[22], 2);
  enc.set_input_array(tiles, 3);
  enc.set_input_array(tile_lists, 4);
  bind_routed(a[3], 5);
  bind_routed(a[4], 6);
  bind_routed(a[5], 7);
  bind_routed(a[6], 8);
  bind_routed(a[7], 9);
  bind_routed(a[8], 10);
  enc.set_input_array(count, 11);
  enc.set_output_array(hidden, 12);
  enc.set_bytes(p, 13);
  enc.set_input_array(a[12], 14);
  enc.set_input_array(a[13], 15);
  enc.set_input_array(a[14], 16);
  enc.set_input_array(a[15], 17);
  enc.set_input_array(a[16], 18);
  enc.set_input_array(a[17], 19);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + gu_grid_off,
      gu_tg);

  // Stage 3: Unified Direct-Gather Down (routed + shared Q8_0 in 1 dispatch!).
  std::string dn_kernel;
  MTL::Size dn_tg(128u, 1u, 1u);
  size_t dn_grid_off;
  if (use_m16_nax) {
    dn_kernel = down_bits_ == 5
        ? "qwen4_moe_nax_dn_a5_m16_unified"
        : "qwen4_moe_nax_dn_a8_m16_unified";
    dn_grid_off = offsetof(Q4MoeTileCount, nax_dn_grid);
  } else {
    dn_kernel = down_bits_ == 5
        ? "qwen4_moe_col_dn_a5_unified"
        : "qwen4_moe_col_dn_a8_unified";
    dn_grid_off = offsetof(Q4MoeTileCount, col_dn_grid);
  }
  set_kernel(dn_kernel);
  enc.set_input_array(hidden, 0);
  enc.set_input_array(tiles, 1);
  enc.set_input_array(tile_lists, 2);
  enc.set_input_array(count, 3);
  bind_routed(a[9], 4);
  bind_routed(a[10], 5);
  bind_routed(a[11], 6);
  enc.set_output_array(projected, 7);
  enc.set_bytes(p, 8);
  enc.set_input_array(a[18], 9);
  enc.set_input_array(a[19], 10);
  enc.set_input_array(a[20], 11);
  enc.dispatch_threadgroups_indirect(
      static_cast<const MTL::Buffer*>(count.buffer().ptr()),
      count.offset() + dn_grid_off,
      dn_tg);

  // Stage 4: Atomic-free exact 8-lane fold + shared sigmoid combine.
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
  throw std::runtime_error("Qwen4GroupedMoe requires a Metal device");
}
#endif

} // namespace

bool available() {
#ifdef MLX_NODE_METAL_ENABLED
  return !detail::in_grad_tracing() &&
      default_device() == Device::gpu &&
      is_available(Device::gpu) &&
      metal::is_available();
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
  p.tile_rows = (p.rows >= 5u) ? 16u : 8u;
  p.col_cutoff = (p.rows >= 5u) ? 3u : 8u;
  p.shared_active = 1u;
  p.flags = (p.rows >= 5u) ? 1u : 0u;
  const uint32_t total_routes = p.rows * p.top_k;
  const uint32_t shared_tiles = (p.rows + p.tile_rows - 1u) / p.tile_rows;
  p.max_tiles = std::min(
      total_routes,
      (total_routes + p.tile_rows - 1u) / p.tile_rows + p.experts - 1u) + shared_tiles;
  p.max_nax_tiles = p.max_tiles;

  // Attach the hardware-exact 128 KiB BF16 sigmoid table matching `sigmoid_mul`
  // ONLY after every input shape/dtype check succeeds (cached once per process).
  std::vector<array> full;
  full.reserve(23);
  full.insert(full.end(), a.begin(), a.end());
  full.push_back(mlx_node_internal::qwen4_native_bf16_sigmoid_table());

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
