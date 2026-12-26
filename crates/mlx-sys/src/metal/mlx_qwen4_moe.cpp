// AOT Grouped MoE primitive for Qwen3.8-Flash-Next (E <= 512, top_k <= 16, M = 1..=32).
// 100% GPU-resident grouping + indirect dispatch + unified shared Q8_0 +
// deduped affine Q5_1/Q8_0 down, backed by `qwen4/qwen4_moe.metal` in
// `paged_attn.metallib` (0 JIT).
#include "mlx_common.h"
#include "mlx_qwen4_precision.h"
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
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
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
enum class MoeKernel : uint8_t {
  PlanM16 = 0,
  PlanM16Split,
  CombineBf16,
  CombineF32,
  ColGuQ4kUnified,
  ColGuQ5kUnified,
  ColGuQ6kUnified,
  NaxGuQ4kM16Unified,
  NaxGuQ5kM16Unified,
  NaxGuQ6kM16Unified,
  NaxGuQ4kM16Split,
  NaxGuQ5kM16Split,
  NaxGuQ6kM16Split,
  ColDnA5Unified,
  ColDnA8Unified,
  ColDnQ4kUnified,
  ColDnQ5kUnified,
  ColDnQ6kUnified,
  NaxDnA5M16Unified,
  NaxDnA8M16Unified,
  NaxDnQ4kM16Unified,
  NaxDnQ5kM16Unified,
  NaxDnQ6kM16Unified,
  NaxDnA5M16Split,
  NaxDnA8M16Split,
  NaxDnQ4kM16Split,
  NaxDnQ5kM16Split,
  NaxDnQ6kM16Split,
  Count,
};

constexpr const char* moe_kernel_symbol(MoeKernel k) {
  switch (k) {
    case MoeKernel::PlanM16: return "qwen4_moe_plan_m16_v2";
    case MoeKernel::PlanM16Split: return "qwen4_moe_plan_m16_split_v2";
    case MoeKernel::CombineBf16: return "qwen4_moe_combine_bf16";
    case MoeKernel::CombineF32: return "qwen4_moe_combine_f32";
    case MoeKernel::ColGuQ4kUnified: return "qwen4_moe_col_gu_q4k_unified";
    case MoeKernel::ColGuQ5kUnified: return "qwen4_moe_col_gu_q5k_unified";
    case MoeKernel::ColGuQ6kUnified: return "qwen4_moe_col_gu_q6k_unified";
    case MoeKernel::NaxGuQ4kM16Unified: return "qwen4_moe_nax_gu_q4k_m16_unified";
    case MoeKernel::NaxGuQ5kM16Unified: return "qwen4_moe_nax_gu_q5k_m16_unified";
    case MoeKernel::NaxGuQ6kM16Unified: return "qwen4_moe_nax_gu_q6k_m16_unified";
    case MoeKernel::NaxGuQ4kM16Split: return "qwen4_moe_nax_gu_q4k_m16_split";
    case MoeKernel::NaxGuQ5kM16Split: return "qwen4_moe_nax_gu_q5k_m16_split";
    case MoeKernel::NaxGuQ6kM16Split: return "qwen4_moe_nax_gu_q6k_m16_split";
    case MoeKernel::ColDnA5Unified: return "qwen4_moe_col_dn_a5_unified";
    case MoeKernel::ColDnA8Unified: return "qwen4_moe_col_dn_a8_unified";
    case MoeKernel::ColDnQ4kUnified: return "qwen4_moe_col_dn_q4k_v2_unified";
    case MoeKernel::ColDnQ5kUnified: return "qwen4_moe_col_dn_q5k_v2_unified";
    case MoeKernel::ColDnQ6kUnified: return "qwen4_moe_col_dn_q6k_v2_unified";
    case MoeKernel::NaxDnA5M16Unified: return "qwen4_moe_nax_dn_a5_m16_unified";
    case MoeKernel::NaxDnA8M16Unified: return "qwen4_moe_nax_dn_a8_m16_unified";
    case MoeKernel::NaxDnQ4kM16Unified: return "qwen4_moe_nax_dn_q4k_m16_unified";
    case MoeKernel::NaxDnQ5kM16Unified: return "qwen4_moe_nax_dn_q5k_m16_unified";
    case MoeKernel::NaxDnQ6kM16Unified: return "qwen4_moe_nax_dn_q6k_m16_unified";
    case MoeKernel::NaxDnA5M16Split: return "qwen4_moe_nax_dn_a5_m16_split";
    case MoeKernel::NaxDnA8M16Split: return "qwen4_moe_nax_dn_a8_m16_split";
    case MoeKernel::NaxDnQ4kM16Split: return "qwen4_moe_nax_dn_q4k_m16_split";
    case MoeKernel::NaxDnQ5kM16Split: return "qwen4_moe_nax_dn_q5k_m16_split";
    case MoeKernel::NaxDnQ6kM16Split: return "qwen4_moe_nax_dn_q6k_m16_split";
    case MoeKernel::Count: return "";
  }
  return "";
}

struct MoePipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  bool initialized = false;
};

MTL::ComputePipelineState* get_cached_q4_moe_pipe(
    metal::Device& d,
    MoeKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(MoeKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<MoePipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    entry.pipe = fast::paged::get_prebuilt_kernel(
        d, "qwen4_moe", "grouped", moe_kernel_symbol(k));
    entry.initialized = true;
  }
  return entry.pipe;
}

bool metallib_has_q4_moe_symbol(metal::Device& d, const char* symbol) {
  auto* lib = fast::paged::get_paged_attn_library(d);
  if (!lib) {
    return false;
  }
  if (auto* names = lib->functionNames()) {
    for (NS::UInteger i = 0; i < names->count(); ++i) {
      auto* name = names->object<NS::String>(i);
      if (name && std::strcmp(name->utf8String(), symbol) == 0) {
        return true;
      }
    }
  }
  return false;
}

MTL::ComputePipelineState* try_get_cached_q4_moe_pipe(
    metal::Device& d,
    MoeKernel k) noexcept {
  static constexpr size_t kCount = static_cast<size_t>(MoeKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<MoePipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (entry.initialized) {
    return entry.pipe;
  }
  entry.initialized = true;
  const char* sym = moe_kernel_symbol(k);
  if (!metallib_has_q4_moe_symbol(d, sym)) {
    entry.pipe = nullptr;
    return nullptr;
  }
  try {
    entry.pipe = fast::paged::get_prebuilt_kernel(d, "qwen4_moe", "grouped", sym);
    return entry.pipe;
  } catch (const std::exception&) {
    entry.pipe = nullptr;
    return nullptr;
  }
}

bool moe_split_enabled() {
  static const bool enabled = [] {
    const char* raw = std::getenv("MLX_QWEN4_MOE_SPLIT");
    if (!raw || raw[0] == '\0') {
      return true;
    }
    std::string v(raw);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    return !(v == "0" || v == "off" || v == "false" || v == "no");
  }();
  return enabled;
}

bool nax_hw_enabled(metal::Device& d) {
  return metal::is_nax_available() && d.get_architecture_gen() >= 17;
}

inline array zero_budget_alias(const array& arr) {
  array view(Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, Strides{1}, arr.flags(), /*data_size=*/0, /*offset=*/0);
  return view;
}

inline void bind_routed_weight(
    metal::CommandEncoder& enc,
    const array& bound,
    const array& raw,
    int idx) {
  if (bound.buffer().ptr() == raw.buffer().ptr()) {
    enc.set_input_array(zero_budget_alias(bound), idx);
  } else {
    enc.set_input_array(bound, idx);
  }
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

  const std::array<splash_moe::persistent_workspace::Spec, 7> specs = {{
      {{static_cast<int>(ws_max_tiles), 4}, uint32},
      {{static_cast<int>(sizeof(Q4MoeTileCount) / sizeof(uint32_t))}, uint32},
      {{static_cast<int>(ws_proj_rows)}, uint32},
      {{static_cast<int>(ws_proj_rows)}, uint32},
      {{static_cast<int>(ws_max_tiles)}, uint32},
      {{static_cast<int>(ws_proj_rows), static_cast<int>(p.intermediate)}, bfloat16},
      {{static_cast<int>(ws_proj_rows), static_cast<int>(p.hidden)}, bfloat16},
  }};
  return splash_moe::persistent_workspace::try_workspace_capped(
      s, enc, identity, specs.data(), specs.size(), kWorkspaceCapBytes);
}
#endif

enum class GuFmt : uint8_t {
  Q4K = 0,
  Q5K = 1,
  Q6K = 2,
};

enum class DownFmt : uint8_t {
  Affine5 = 0,
  Affine8 = 1,
  Q4K = 2,
  Q5K = 3,
  Q6K = 4,
};

class Qwen4GroupedMoe : public UnaryPrimitive {
 public:
  Qwen4GroupedMoe(
      Stream s,
      Q4MoeParams params,
      GuFmt gu_fmt,
      DownFmt down_fmt,
      bool scores_f32,
      bool gu_t64,
      bool dn_t64)
      : UnaryPrimitive(s),
        p_(params),
        gu_fmt_(gu_fmt),
        down_fmt_(down_fmt),
        scores_f32_(scores_f32),
        gu_t64_(gu_t64),
        dn_t64_(dn_t64),
        allow_nax_(!mlx::core::qwen4_precision::nax_disabled()) {}

  DEFINE_NAME(Qwen4GroupedMoe)

  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Qwen4GroupedMoe&>(other);
    return gu_fmt_ == rhs.gu_fmt_ &&
        down_fmt_ == rhs.down_fmt_ &&
        scores_f32_ == rhs.scores_f32_ &&
        gu_t64_ == rhs.gu_t64_ &&
        dn_t64_ == rhs.dn_t64_ &&
        allow_nax_ == rhs.allow_nax_ &&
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
  GuFmt gu_fmt_;
  DownFmt down_fmt_;
  bool scores_f32_;
  bool gu_t64_;
  bool dn_t64_;
  bool allow_nax_;
};

#ifdef MLX_NODE_METAL_ENABLED
void Qwen4GroupedMoe::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  // Normalize all 23 inputs strictly BEFORE binding any pipeline or buffer.
  // Fast-path avoids heap-allocating a 23-element vector when already aligned.
  std::vector<array> a_scratch;
  const auto& a = metal_helpers::ensure_aligned_contiguous_ref(
      inputs, a_scratch, s, enc);

  Q4MoeParams p = p_;
  p.rows = static_cast<uint32_t>(a[0].shape(1));
  const bool use_nax = allow_nax_ && nax_hw_enabled(d);

  const bool is_kquant_down =
      down_fmt_ == DownFmt::Q4K ||
      down_fmt_ == DownFmt::Q5K ||
      down_fmt_ == DownFmt::Q6K;
  // Flash-Next legacy Affine5/8 down (with RowMajor Q4K/Q5K gate/up) keeps
  // 0-ULP bit-exact parity across M = 1..=4 against host `kquant.h` scalar qdot.
  // Qwen4-35B-A3B K-quant / Tiled64 MoE uses COL (`col_*_unified`) for M = 1..=3
  // (where 0% of tiles can hit n_rows >= 4, so 2 KiB TG mem & 64 DN TGs/tile
  // strictly outperform NAX) and NAX from M >= 4.
  const bool exact_legacy =
      !is_kquant_down && gu_fmt_ != GuFmt::Q6K && !gu_t64_ && !dn_t64_;
  const uint32_t nax_min_rows = exact_legacy ? 5u : 4u;
  const bool use_m16_nax = use_nax && p.rows >= nax_min_rows;
  const bool direct_m1 = (p.rows == 1u) && !use_m16_nax;
  const bool fast_vec = !exact_legacy;
  const bool gu_k16 = direct_m1 && fast_vec && !gu_t64_ && (p.hidden >= 512u);
  MTL::ComputePipelineState* split_plan_pipe =
      (use_m16_nax && moe_split_enabled())
          ? try_get_cached_q4_moe_pipe(d, MoeKernel::PlanM16Split)
          : nullptr;
  const bool use_split = (split_plan_pipe != nullptr);

  // BN=64 (2 SGs/col, 1 full superblock/SG) wins on multi-lane (`M >= 12`)
  // where 40+ light tiles saturate 40 cores; solo (`M <= 8`) and the exact
  // precision plan (`allow_nax_ == false` -> `use_m16_nax == false`) keep
  // 4-SG BN=32 for shorter per-column critical path and exact 4-way K order.
  const bool dn_t64_bn64 = use_m16_nax && dn_t64_ && p.rows >= 12u &&
      ((p.hidden % 64u) == 0u) && ((p.intermediate >> 8u) >= 2u);
  p.tile_rows = use_m16_nax ? 16u : ((p.rows >= 9u) ? 16u : 8u);
  p.col_cutoff = use_m16_nax ? 3u : p.tile_rows;
  p.shared_active = 1u;
  // p.flags:
  //   bit 0 (1):   enable_lpt_sort (m16 planner)
  //   bit 1 (2):   direct_m1 (skip plan_m16 & indirect dispatch, read selected directly)
  //   bit 2 (4):   fast_vec (vectorized group-32 uint4/uint/uint2 + float4 dot() COL path)
  //   bit 3 (8):   gu_k16 (16 k-lanes x 2 rows/SG = 8 rows/TG for 576-TG GU saturation)
  //   bit 4 (16):  gu_t64 (routed gate/up are 3D OutLayout::Tiled64)
  //   bit 5 (32):  dn_t64 (routed down is 3D OutLayout::Tiled64)
  //   bit 6 (64):  split_col_nax (qwen4_moe_plan_m16_split + concurrent nax||col)
  //   bit 7 (128): dn_t64_bn64 (64 cols/TG, k_splits=2 Tiled64 COL down)
  p.flags = (use_m16_nax ? 1u : 0u) |
      (direct_m1 ? 2u : 0u) |
      (fast_vec ? 4u : 0u) |
      (gu_k16 ? 8u : 0u) |
      (gu_t64_ ? 16u : 0u) |
      (dn_t64_ ? 32u : 0u) |
      (use_split ? 64u : 0u) |
      (dn_t64_bn64 ? 128u : 0u);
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

  auto set_kernel = [&](MoeKernel k) {
    enc.set_compute_pipeline_state(get_cached_q4_moe_pipe(d, k));
  };
  auto bind_routed = [&](size_t slot, int idx) {
    bind_routed_weight(enc, a[slot], inputs[slot], idx);
  };
  auto bind_shared_weight = [&](size_t slot, int idx) {
    bind_routed_weight(enc, a[slot], inputs[slot], idx);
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
  auto hidden = scratch(5, {proj_rows, static_cast<int>(p.intermediate)}, bfloat16);
  auto projected = scratch(6, {proj_rows, static_cast<int>(p.hidden)}, bfloat16);

  // Direct M = 1 Fast Path: ZERO planner dispatch, ZERO indirect command buffer!
  // Tiles 0..top_k-1 map directly to selected[0..top_k-1], tile top_k = shared.
  if (direct_m1) {
    const uint32_t m1_tiles = p.top_k + 1u;
    MoeKernel gu_kernel = MoeKernel::ColGuQ4kUnified;
    switch (gu_fmt_) {
      case GuFmt::Q4K:
        gu_kernel = MoeKernel::ColGuQ4kUnified;
        break;
      case GuFmt::Q5K:
        gu_kernel = MoeKernel::ColGuQ5kUnified;
        break;
      case GuFmt::Q6K:
        gu_kernel = MoeKernel::ColGuQ6kUnified;
        break;
    }
    set_kernel(gu_kernel);
    enc.set_input_array(a[0], 0);
    enc.set_input_array(a[1], 1); // selected[0..top_k-1]
    bind_shared_weight(22, 2);
    enc.set_input_array(a[1], 3); // unused in direct_m1
    enc.set_input_array(a[1], 4); // unused in direct_m1
    bind_routed(3, 5);
    bind_routed(4, 6);
    bind_routed(5, 7);
    bind_routed(6, 8);
    bind_routed(7, 9);
    bind_routed(8, 10);
    enc.set_input_array(a[1], 11); // unused in direct_m1
    enc.set_output_array(hidden, 12);
    enc.set_bytes(p, 13);
    bind_shared_weight(12, 14);
    bind_shared_weight(13, 15);
    bind_shared_weight(14, 16);
    bind_shared_weight(15, 17);
    bind_shared_weight(16, 18);
    bind_shared_weight(17, 19);
    const uint32_t gu_grid_x = gu_t64_
        ? ((p.intermediate + 31u) / 32u)
        : (gu_k16 ? ((p.intermediate + 7u) / 8u) : ((p.intermediate + 15u) / 16u));
    enc.dispatch_threadgroups(
        MTL::Size(gu_grid_x, m1_tiles, 1u), MTL::Size(128u, 1u, 1u));

    MoeKernel dn_kernel = MoeKernel::ColDnA5Unified;
    switch (down_fmt_) {
      case DownFmt::Affine5:
        dn_kernel = MoeKernel::ColDnA5Unified;
        break;
      case DownFmt::Affine8:
        dn_kernel = MoeKernel::ColDnA8Unified;
        break;
      case DownFmt::Q4K:
        dn_kernel = MoeKernel::ColDnQ4kUnified;
        break;
      case DownFmt::Q5K:
        dn_kernel = MoeKernel::ColDnQ5kUnified;
        break;
      case DownFmt::Q6K:
        dn_kernel = MoeKernel::ColDnQ6kUnified;
        break;
    }
    set_kernel(dn_kernel);
    enc.set_input_array(hidden, 0);
    enc.set_input_array(a[1], 1); // unused in direct_m1
    enc.set_input_array(a[1], 2); // selected[0..top_k-1]
    enc.set_input_array(a[1], 3); // unused in direct_m1
    bind_routed(9, 4);
    bind_routed(10, 5);
    bind_routed(11, 6);
    enc.set_output_array(projected, 7);
    enc.set_bytes(p, 8);
    bind_shared_weight(18, 9);
    bind_shared_weight(19, 10);
    bind_shared_weight(20, 11);
    const uint32_t dn_grid_x = dn_t64_bn64
        ? (p.hidden >> 6u)
        : ((p.hidden + 31u) / 32u);
    enc.dispatch_threadgroups(
        MTL::Size(dn_grid_x, m1_tiles, 1u),
        MTL::Size(128u, 1u, 1u));

    set_kernel(scores_f32_ ? MoeKernel::CombineF32 : MoeKernel::CombineBf16);
    enc.set_input_array(projected, 0);
    enc.set_input_array(a[1], 1); // selected[0..top_k-1]
    enc.set_input_array(a[2], 2);
    enc.set_input_array(a[21], 3);
    bind_shared_weight(22, 4);
    enc.set_output_array(out, 5);
    enc.set_bytes(p, 6);
    // 32 threads x bfloat2 = 64 elems/TG -> 32 TGs (H=2048) or 40 TGs (H=2560).
    enc.dispatch_threadgroups(
        MTL::Size(1u, (p.hidden + 63u) / 64u, 1u), MTL::Size(32u, 1u, 1u));
    return;
  }

  auto tiles = scratch(0, {static_cast<int>(max_tiles), 4}, uint32);
  auto count = scratch(
      1, {static_cast<int>(sizeof(Q4MoeTileCount) / sizeof(uint32_t))}, uint32);
  auto routes = scratch(2, {proj_rows}, uint32);
  auto inverse = scratch(3, {proj_rows}, uint32);
  auto tile_lists = scratch(4, {static_cast<int>(max_tiles)}, uint32);

  // Stage 1: GPU unified planner (1 TG x 512 threads, E <= 512, optional LPT/split).
  if (use_split) {
    enc.set_compute_pipeline_state(split_plan_pipe);
  } else {
    set_kernel(MoeKernel::PlanM16);
  }
  enc.set_input_array(a[1], 0);
  enc.set_output_array(tiles, 1);
  enc.set_output_array(count, 2);
  enc.set_output_array(routes, 3);
  enc.set_output_array(inverse, 4);
  enc.set_output_array(tile_lists, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(512, 1, 1));

  // Stage 2: Unified Direct-Gather Gate/Up + SwiGLU (routed + shared Q8_0).
  // When `use_split`, run heavy NAX tiles and light COL tiles concurrently
  // inside `ConcurrentContext` (0 barrier between NAX and COL, 1 barrier before/after).
  MoeKernel nax_gu_kernel = MoeKernel::NaxGuQ4kM16Unified;
  MoeKernel col_gu_kernel = MoeKernel::ColGuQ4kUnified;
  switch (gu_fmt_) {
    case GuFmt::Q4K:
      nax_gu_kernel = use_split ? MoeKernel::NaxGuQ4kM16Split
                                : MoeKernel::NaxGuQ4kM16Unified;
      col_gu_kernel = MoeKernel::ColGuQ4kUnified;
      break;
    case GuFmt::Q5K:
      nax_gu_kernel = use_split ? MoeKernel::NaxGuQ5kM16Split
                                : MoeKernel::NaxGuQ5kM16Unified;
      col_gu_kernel = MoeKernel::ColGuQ5kUnified;
      break;
    case GuFmt::Q6K:
      nax_gu_kernel = use_split ? MoeKernel::NaxGuQ6kM16Split
                                : MoeKernel::NaxGuQ6kM16Unified;
      col_gu_kernel = MoeKernel::ColGuQ6kUnified;
      break;
  }
  const MTL::Size gu_tg(128u, 1u, 1u);
  if (use_split) {
    auto concurrent_ctx = enc.start_concurrent();
    set_kernel(nax_gu_kernel);
    enc.set_input_array(a[0], 0);
    enc.set_input_array(routes, 1);
    bind_shared_weight(22, 2);
    enc.set_input_array(tiles, 3);
    enc.set_input_array(tile_lists, 4);
    bind_routed(3, 5);
    bind_routed(4, 6);
    bind_routed(5, 7);
    bind_routed(6, 8);
    bind_routed(7, 9);
    bind_routed(8, 10);
    enc.set_input_array(count, 11);
    enc.set_output_array(hidden, 12);
    enc.set_bytes(p, 13);
    bind_shared_weight(12, 14);
    bind_shared_weight(13, 15);
    bind_shared_weight(14, 16);
    bind_shared_weight(15, 17);
    bind_shared_weight(16, 18);
    bind_shared_weight(17, 19);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Q4MoeTileCount, nax_gu_grid),
        gu_tg);

    // Buffer slots 0..19 are identical between `nax_gu` and `col_gu` and persist
    // on the active MTLComputeCommandEncoder, preserving `bind_routed` CB budget
    // discounts and emitting zero barrier between `nax_gu` and `col_gu`.
    set_kernel(col_gu_kernel);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Q4MoeTileCount, col_gu_grid),
        gu_tg);
  } else {
    const MoeKernel gu_kernel = use_m16_nax ? nax_gu_kernel : col_gu_kernel;
    const size_t gu_grid_off = use_m16_nax
        ? offsetof(Q4MoeTileCount, nax_gu_grid)
        : offsetof(Q4MoeTileCount, col_gu_grid);
    set_kernel(gu_kernel);
    enc.set_input_array(a[0], 0);
    enc.set_input_array(routes, 1);
    bind_shared_weight(22, 2);
    enc.set_input_array(tiles, 3);
    enc.set_input_array(tile_lists, 4);
    bind_routed(3, 5);
    bind_routed(4, 6);
    bind_routed(5, 7);
    bind_routed(6, 8);
    bind_routed(7, 9);
    bind_routed(8, 10);
    enc.set_input_array(count, 11);
    enc.set_output_array(hidden, 12);
    enc.set_bytes(p, 13);
    bind_shared_weight(12, 14);
    bind_shared_weight(13, 15);
    bind_shared_weight(14, 16);
    bind_shared_weight(15, 17);
    bind_shared_weight(16, 18);
    bind_shared_weight(17, 19);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + gu_grid_off,
        gu_tg);
  }

  // Stage 3: Unified Direct-Gather Down (routed + shared Q8_0).
  // When `use_split`, run `nax_dn || col_dn` concurrently after the GU->DN barrier.
  MoeKernel nax_dn_kernel = MoeKernel::NaxDnA5M16Unified;
  MoeKernel col_dn_kernel = MoeKernel::ColDnA5Unified;
  switch (down_fmt_) {
    case DownFmt::Affine5:
      nax_dn_kernel = use_split ? MoeKernel::NaxDnA5M16Split
                                : MoeKernel::NaxDnA5M16Unified;
      col_dn_kernel = MoeKernel::ColDnA5Unified;
      break;
    case DownFmt::Affine8:
      nax_dn_kernel = use_split ? MoeKernel::NaxDnA8M16Split
                                : MoeKernel::NaxDnA8M16Unified;
      col_dn_kernel = MoeKernel::ColDnA8Unified;
      break;
    case DownFmt::Q4K:
      nax_dn_kernel = use_split ? MoeKernel::NaxDnQ4kM16Split
                                : MoeKernel::NaxDnQ4kM16Unified;
      col_dn_kernel = MoeKernel::ColDnQ4kUnified;
      break;
    case DownFmt::Q5K:
      nax_dn_kernel = use_split ? MoeKernel::NaxDnQ5kM16Split
                                : MoeKernel::NaxDnQ5kM16Unified;
      col_dn_kernel = MoeKernel::ColDnQ5kUnified;
      break;
    case DownFmt::Q6K:
      nax_dn_kernel = use_split ? MoeKernel::NaxDnQ6kM16Split
                                : MoeKernel::NaxDnQ6kM16Unified;
      col_dn_kernel = MoeKernel::ColDnQ6kUnified;
      break;
  }
  const MTL::Size dn_tg(128u, 1u, 1u);
  if (use_split) {
    auto concurrent_ctx = enc.start_concurrent();
    set_kernel(nax_dn_kernel);
    enc.set_input_array(hidden, 0);
    enc.set_input_array(tiles, 1);
    enc.set_input_array(tile_lists, 2);
    enc.set_input_array(count, 3);
    bind_routed(9, 4);
    bind_routed(10, 5);
    bind_routed(11, 6);
    enc.set_output_array(projected, 7);
    enc.set_bytes(p, 8);
    bind_shared_weight(18, 9);
    bind_shared_weight(19, 10);
    bind_shared_weight(20, 11);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Q4MoeTileCount, nax_dn_grid),
        dn_tg);

    set_kernel(col_dn_kernel);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Q4MoeTileCount, col_dn_grid),
        dn_tg);
  } else {
    const MoeKernel dn_kernel = use_m16_nax ? nax_dn_kernel : col_dn_kernel;
    const size_t dn_grid_off = use_m16_nax
        ? offsetof(Q4MoeTileCount, nax_dn_grid)
        : offsetof(Q4MoeTileCount, col_dn_grid);
    set_kernel(dn_kernel);
    enc.set_input_array(hidden, 0);
    enc.set_input_array(tiles, 1);
    enc.set_input_array(tile_lists, 2);
    enc.set_input_array(count, 3);
    bind_routed(9, 4);
    bind_routed(10, 5);
    bind_routed(11, 6);
    enc.set_output_array(projected, 7);
    enc.set_bytes(p, 8);
    bind_shared_weight(18, 9);
    bind_shared_weight(19, 10);
    bind_shared_weight(20, 11);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + dn_grid_off,
        dn_tg);
  }

  // Stage 4: Atomic-free vectorized bfloat4 exact 8-lane fold + shared sigmoid combine.
  // M >= 2: 32 threads x bfloat4 = 128 elems/TG -> 16*M (H=2048) or 20*M (H=2560) TGs.
  set_kernel(scores_f32_ ? MoeKernel::CombineF32 : MoeKernel::CombineBf16);
  enc.set_input_array(projected, 0);
  enc.set_input_array(inverse, 1);
  enc.set_input_array(a[2], 2);
  enc.set_input_array(a[21], 3);
  bind_shared_weight(22, 4);
  enc.set_output_array(out, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups(
      MTL::Size(p.rows, (p.hidden + 127u) / 128u, 1u),
      MTL::Size(32u, 1u, 1u));
}
#else
void Qwen4GroupedMoe::eval_gpu(const std::vector<array>&, array&) {
  throw std::runtime_error("Qwen4GroupedMoe requires a Metal device");
}
#endif

} // namespace

#ifdef MLX_NODE_METAL_ENABLED
bool metallib_has_q4_moe_v2_abi(metal::Device& d) noexcept {
  try {
    auto* lib = fast::paged::get_paged_attn_library(d);
    if (!lib) {
      return false;
    }
    thread_local const void* cached_dev = nullptr;
    thread_local const void* cached_lib = nullptr;
    thread_local bool cached_ok = false;
    const void* cur_dev = static_cast<const void*>(d.mtl_device());
    const void* cur_lib = static_cast<const void*>(lib);
    if (cached_dev != cur_dev || cached_lib != cur_lib) {
      cached_dev = cur_dev;
      cached_lib = cur_lib;
      cached_ok = metallib_has_q4_moe_symbol(d, "qwen4_moe_plan_m16_v2") &&
          metallib_has_q4_moe_symbol(d, "qwen4_moe_col_dn_q4k_v2_unified") &&
          metallib_has_q4_moe_symbol(d, "qwen4_moe_col_dn_q5k_v2_unified") &&
          metallib_has_q4_moe_symbol(d, "qwen4_moe_col_dn_q6k_v2_unified");
    }
    return cached_ok;
  } catch (...) {
    return false;
  }
}
#endif

bool available() {
#ifdef MLX_NODE_METAL_ENABLED
  if (detail::in_grad_tracing() ||
      default_device() != Device::gpu ||
      !is_available(Device::gpu) ||
      !metal::is_available()) {
    return false;
  }
  auto& d = metal::device(Device::gpu);
  return metallib_has_q4_moe_v2_abi(d);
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
  // Infer runtime intermediate I from shared gate weight [I, H/4] and E from routed gate.
  // Routed gate/up (`a[3..8]`) and routed down (`a[9..11]`) independently accept:
  //   - 2D RowMajor: w [E*N, K*bits/32], s [E*N, K/16], b [E*N, K/128 or K/256]
  //   - 3D Tiled64:  w [E*(N/64), K/32, 64*bits], s [E*(N/64), K/256, 1024], b [E*(N/64), K/256, 64*b_per_sb]
  if (a[12].ndim() != 2 ||
      (a[3].ndim() != 2 && a[3].ndim() != 3) ||
      (a[9].ndim() != 2 && a[9].ndim() != 3)) {
    return std::nullopt;
  }
  const int intermediate = a[12].shape(0);
  if (intermediate < 32 || (intermediate % 32) != 0) {
    return std::nullopt;
  }

  const bool gu_t64 = (a[3].ndim() == 3);
  const bool dn_t64 = (a[9].ndim() == 3);
  int experts = 0;
  int gate_bits = 0;
  GuFmt gu_fmt;

  if (gu_t64) {
    if ((intermediate % 64) != 0) {
      return std::nullopt;
    }
    const int gu_tiles_per_expert = intermediate / 64;
    if ((a[3].shape(0) % gu_tiles_per_expert) != 0 ||
        a[3].shape(1) != hidden / 32 ||
        a[3].shape(2) <= 0 ||
        (a[3].shape(2) % 64) != 0) {
      return std::nullopt;
    }
    experts = a[3].shape(0) / gu_tiles_per_expert;
    if (experts < 1 || experts > 512) {
      return std::nullopt;
    }
    gate_bits = a[3].shape(2) / 64;
    if (gate_bits == 4) {
      gu_fmt = GuFmt::Q4K;
    } else if (gate_bits == 5) {
      gu_fmt = GuFmt::Q5K;
    } else if (gate_bits == 6) {
      gu_fmt = GuFmt::Q6K;
    } else {
      return std::nullopt;
    }
    const int gu_b_per_sb = (gu_fmt == GuFmt::Q6K) ? 1 : 2;
    const int gu_tiles = experts * gu_tiles_per_expert;
    for (int base : {3, 6}) {
      const Dtype s_dt = a[base + 1].dtype();
      const bool s_ok = (gu_fmt == GuFmt::Q6K)
          ? (s_dt == int8 || s_dt == uint8)
          : (s_dt == uint8);
      if (a[base].shape() != Shape{gu_tiles, hidden / 32, 64 * gate_bits} ||
          a[base].dtype() != uint32 ||
          a[base + 1].shape() != Shape{gu_tiles, hidden / 256, 64 * 16} ||
          !s_ok ||
          a[base + 2].shape() != Shape{gu_tiles, hidden / 256, 64 * gu_b_per_sb} ||
          a[base + 2].dtype() != float16) {
        return std::nullopt;
      }
    }
  } else {
    if ((a[3].shape(0) % intermediate) != 0) {
      return std::nullopt;
    }
    experts = a[3].shape(0) / intermediate;
    if (experts < 1 || experts > 512 || (a[3].shape(1) * 32) % hidden != 0) {
      return std::nullopt;
    }
    gate_bits = a[3].shape(1) * 32 / hidden;
    if (gate_bits == 4) {
      gu_fmt = GuFmt::Q4K;
    } else if (gate_bits == 5) {
      gu_fmt = GuFmt::Q5K;
    } else if (gate_bits == 6) {
      gu_fmt = GuFmt::Q6K;
    } else {
      return std::nullopt;
    }
    const int gu_b_cols = (gu_fmt == GuFmt::Q6K) ? (hidden / 256) : (hidden / 128);
    for (int base : {3, 6}) {
      const Dtype s_dt = a[base + 1].dtype();
      const bool s_ok = (gu_fmt == GuFmt::Q6K)
          ? (s_dt == int8 || s_dt == uint8)
          : (s_dt == uint8);
      if (a[base].shape() != Shape{experts * intermediate, hidden * gate_bits / 32} ||
          a[base].dtype() != uint32 ||
          a[base + 1].shape() != Shape{experts * intermediate, hidden / 16} ||
          !s_ok ||
          a[base + 2].shape() != Shape{experts * intermediate, gu_b_cols} ||
          a[base + 2].dtype() != float16) {
        return std::nullopt;
      }
    }
  }

  DownFmt down_fmt;
  if (dn_t64) {
    if ((intermediate % 256) != 0) {
      return std::nullopt;
    }
    const int dn_tiles = experts * (hidden / 64);
    if (a[9].shape(0) != dn_tiles ||
        a[9].shape(1) != intermediate / 32 ||
        a[9].shape(2) <= 0 ||
        (a[9].shape(2) % 64) != 0 ||
        a[9].dtype() != uint32 ||
        a[11].dtype() != float16 ||
        a[10].shape() != Shape{dn_tiles, intermediate / 256, 64 * 16} ||
        (a[10].dtype() != uint8 && a[10].dtype() != int8)) {
      return std::nullopt;
    }
    const int down_bits = a[9].shape(2) / 64;
    if (down_bits == 4 && a[10].dtype() == uint8 &&
        a[11].shape() == Shape{dn_tiles, intermediate / 256, 64 * 2}) {
      down_fmt = DownFmt::Q4K;
    } else if (down_bits == 5 && a[10].dtype() == uint8 &&
               a[11].shape() == Shape{dn_tiles, intermediate / 256, 64 * 2}) {
      down_fmt = DownFmt::Q5K;
    } else if (down_bits == 6 &&
               a[11].shape() == Shape{dn_tiles, intermediate / 256, 64 * 1}) {
      down_fmt = DownFmt::Q6K;
    } else {
      return std::nullopt;
    }
  } else {
    if ((a[9].shape(1) * 32) % intermediate != 0) {
      return std::nullopt;
    }
    const int down_bits = a[9].shape(1) * 32 / intermediate;
    if (a[9].shape() != Shape{experts * hidden, intermediate * down_bits / 32} ||
        a[9].dtype() != uint32 ||
        a[11].dtype() != float16) {
      return std::nullopt;
    }
    if (a[10].dtype() == float16) {
      if ((down_bits != 5 && down_bits != 8) ||
          a[10].shape() != Shape{experts * hidden, intermediate / 32} ||
          a[11].shape() != a[10].shape()) {
        return std::nullopt;
      }
      down_fmt = (down_bits == 5) ? DownFmt::Affine5 : DownFmt::Affine8;
    } else if (a[10].dtype() == uint8 || a[10].dtype() == int8) {
      if ((intermediate % 256) != 0 ||
          a[10].shape() != Shape{experts * hidden, intermediate / 16}) {
        return std::nullopt;
      }
      if (down_bits == 4 && a[10].dtype() == uint8 &&
          a[11].shape() == Shape{experts * hidden, intermediate / 128}) {
        down_fmt = DownFmt::Q4K;
      } else if (down_bits == 5 && a[10].dtype() == uint8 &&
                 a[11].shape() == Shape{experts * hidden, intermediate / 128}) {
        down_fmt = DownFmt::Q5K;
      } else if (down_bits == 6 &&
                 a[11].shape() == Shape{experts * hidden, intermediate / 256}) {
        down_fmt = DownFmt::Q6K;
      } else {
        return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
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

  const bool is_kquant_down =
      down_fmt == DownFmt::Q4K || down_fmt == DownFmt::Q5K || down_fmt == DownFmt::Q6K;
  const bool exact_legacy =
      !is_kquant_down && gu_fmt != GuFmt::Q6K && !gu_t64 && !dn_t64;
  const uint32_t nax_min_rows = exact_legacy ? 5u : 4u;
  Q4MoeParams p{};
  p.rows = static_cast<uint32_t>(rows);
  p.hidden = static_cast<uint32_t>(hidden);
  p.intermediate = static_cast<uint32_t>(intermediate);
  p.experts = static_cast<uint32_t>(experts);
  p.top_k = static_cast<uint32_t>(top_k);
  p.tile_rows = (p.rows >= nax_min_rows) ? 16u : 8u;
  p.col_cutoff = (p.rows >= nax_min_rows) ? 3u : 8u;
  p.shared_active = 1u;
  p.flags = ((p.rows >= nax_min_rows) ? 1u : 0u) |
      (gu_t64 ? 16u : 0u) |
      (dn_t64 ? 32u : 0u);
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
          to_stream(Device::gpu), p, gu_fmt, down_fmt, scores_f32, gu_t64, dn_t64),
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
