// Grouped & Fused NVFP4 / Q8_0 MoE primitive for Inkling-2-Mini on Apple Silicon
// (`src/metal/inkling2/inkling2_moe.metal`, compiled into `paged_attn.metallib`).
#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/fast_primitives.h"
#include "mlx/transforms_impl.h"
#include "metal/inkling2/inkling2_moe_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#include "mlx_splash_moe_workspace.h"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlx::core::inkling2_moe {

uint32_t resolved_moe_mode() {
  static const uint32_t kMode = []() -> uint32_t {
    const char* env = std::getenv("MLX_INKLING2_MOE_MODE");
    if (!env) return 0u;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) return 1u;
    if (std::strcmp(env, "grouped_only") == 0) return 2u;
    return 0u;
  }();
  return kMode;
}

uint32_t resolved_moe_max_rows() {
  static const uint32_t kMaxRows = []() -> uint32_t {
    if (const char* max_env = std::getenv("MLX_INKLING2_MOE_MAX_ROWS")) {
      const int v = std::atoi(max_env);
      if (v > 0) {
        return static_cast<uint32_t>(v);
      }
    }
    return 32u;
  }();
  return kMaxRows;
}

// -1 means unset (use per-path defaults); >= 0 means explicit env override (clamped 0..=32).
int resolved_moe_col_cutoff_override() {
  static const int kCutoff = []() -> int {
    if (const char* cutoff_env = std::getenv("MLX_INKLING2_MOE_COL_CUTOFF")) {
      return std::clamp(std::atoi(cutoff_env), 0, 32);
    }
    return -1;
  }();
  return kCutoff;
}

namespace {

#ifdef MLX_NODE_METAL_ENABLED
// Shared 16 MiB persistent stream workspace for T <= 32 across BOTH `Inkling2GroupedMoe` and
// `Inkling2GroupedMoeFused` (M=1..32, covering both `tile_rows=8` for M<=8 and `tile_rows=16`
// for unified M=9..32). Direct-gather skips `gathered`, so the full T=32 high-water workspace
// (`ws_grouped_rows = 2288` for E=128, K=8, D=2304, I=1152) is ~15.13 MiB (<= 16 MiB) -> 100%
// hit rate, zero per-visit malloc churn!
const std::vector<array>* try_inkling2_moe_workspace(
    Stream s,
    metal::CommandEncoder& enc,
    const Inkling2MoeParams& p) {
  if (p.rows > 32u) {
    return nullptr;
  }
  constexpr size_t kWorkspaceCapBytes = size_t(16) << 20;
  const uint32_t ws_rows = 32u;
  const uint32_t ws_total_routes = ws_rows * p.top_k;
  const uint32_t ws_max_tiles_8 = std::min(
      ws_total_routes,
      (ws_total_routes + 7u) / 8u + p.experts - 1u);
  const uint32_t ws_max_tiles_16 = std::min(
      ws_total_routes,
      (ws_total_routes + 15u) / 16u + p.experts - 1u);
  const uint32_t ws_max_tiles = std::max(ws_max_tiles_8, ws_max_tiles_16);
  const uint32_t ws_grouped_rows_u = std::max(ws_max_tiles_8 * 8u, ws_max_tiles_16 * 16u);
  const int ws_grouped_rows = static_cast<int>(ws_grouped_rows_u);
  const size_t est_bytes =
      size_t(ws_max_tiles) * 8 +
      sizeof(Inkling2MoeTileCount) +
      size_t(ws_grouped_rows) * 4 +
      size_t(ws_total_routes) * 4 +
      size_t(ws_max_tiles) * 8 +
      size_t(ws_grouped_rows) * (size_t(p.hidden) + size_t(p.intermediate)) * 2 +
      size_t(ws_total_routes) * 4 +
      size_t(32u * 256u * 4u);
  if (est_bytes > kWorkspaceCapBytes) {
    return nullptr;
  }
  const uint64_t identity =
      0x494E4B4C4D4F4506ULL ^
      (uint64_t(ws_max_tiles) << 44) ^
      (uint64_t(ws_grouped_rows_u) << 30) ^
      (uint64_t(p.hidden) << 16) ^
      (uint64_t(p.intermediate) << 4) ^
      uint64_t(ws_total_routes);
  std::vector<splash_moe::persistent_workspace::Spec> specs = {
      {{static_cast<int>(ws_max_tiles), 2}, uint32},
      {{static_cast<int>(sizeof(Inkling2MoeTileCount) / sizeof(uint32_t))}, uint32},
      {{ws_grouped_rows}, uint32},
      {{static_cast<int>(ws_total_routes)}, uint32},
      {{static_cast<int>(2u * ws_max_tiles)}, uint32},
      {{ws_grouped_rows, static_cast<int>(p.intermediate)}, bfloat16},
      {{ws_grouped_rows, static_cast<int>(p.hidden)}, bfloat16},
      {{static_cast<int>(ws_total_routes)}, float32},
      {{32, 256}, float32},
  };
  return splash_moe::persistent_workspace::try_workspace_capped(
      s, enc, identity, specs, kWorkspaceCapBytes);
}
#endif

class Inkling2GroupedMoe : public fast::Custom {
 public:
  Inkling2GroupedMoe(
      Stream s,
      Inkling2MoeParams params,
      uint32_t gu_quant_mode,
      uint32_t dn_quant_mode,
      bool has_gu_aux,
      bool has_dn_aux)
      : fast::Custom(
            s,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error("Inkling2GroupedMoe requires Metal");
            }),
        p_(params),
        gu_quant_mode_(gu_quant_mode),
        dn_quant_mode_(dn_quant_mode),
        has_gu_aux_(has_gu_aux),
        has_dn_aux_(has_dn_aux) {}

  DEFINE_NAME(Inkling2GroupedMoe)

  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Inkling2GroupedMoe&>(other);
    return gu_quant_mode_ == rhs.gu_quant_mode_ &&
        dn_quant_mode_ == rhs.dn_quant_mode_ &&
        has_gu_aux_ == rhs.has_gu_aux_ &&
        has_dn_aux_ == rhs.has_dn_aux_ &&
        std::memcmp(&p_, &rhs.p_, sizeof(p_)) == 0;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2GroupedMoe requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override;

 private:
  Inkling2MoeParams p_;
  uint32_t gu_quant_mode_;
  uint32_t dn_quant_mode_;
  bool has_gu_aux_;
  bool has_dn_aux_;
};

#ifdef MLX_NODE_METAL_ENABLED
MTL::ComputePipelineState* get_cached_moe_pipe(
    metal::Device& d,
    const char* lib,
    const char* op,
    std::string_view name) {
  thread_local const void* cached_dev = nullptr;
  thread_local std::deque<std::string> owned_names;
  thread_local std::unordered_map<std::string_view, MTL::ComputePipelineState*> cache;
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache.clear();
    owned_names.clear();
    cached_dev = cur_dev;
  }
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  std::string owned(name);
  auto* pipe = fast::paged::get_prebuilt_kernel(d, lib, op, owned);
  owned_names.push_back(std::move(owned));
  cache.emplace(std::string_view(owned_names.back()), pipe);
  return pipe;
}

inline void bind_routed_weight(
    metal::CommandEncoder& enc,
    const array& weight,
    int idx,
    uint32_t num_experts,
    uint32_t expert_bound) {
  // Charge the active-expert byte upper bound normalized to MLX's `max_mb = 50`
  // units (`touched_bytes / 32`), so ~3-6 MoE visits fit comfortably per Metal CB
  // (~1.5-2.5 ms GPU work on M5 Max) instead of forcing 48+ premature CB commits/step
  // (including at M=16..32 where `expert_bound == num_experts`).
  // Binding, barriers, tracing, residency, and `restore_input_budget` are unchanged.
  const bool valid_layout =
      weight.ndim() >= 2 &&
      weight.shape(0) == static_cast<int>(num_experts) &&
      weight.flags().row_contiguous &&
      weight.offset() == 0 &&
      weight.data_size() == weight.size() &&
      weight.strides(0) > 0 &&
      static_cast<size_t>(weight.strides(0)) * num_experts == weight.data_size();
  if (valid_layout) {
    const size_t touched_experts =
        static_cast<size_t>(std::min(expert_bound, num_experts));
    const size_t touched_bytes =
        static_cast<size_t>(weight.strides(0)) * weight.itemsize() * touched_experts;
    const size_t touched_units = std::max<size_t>(1, touched_bytes / 32);
    if (touched_units < weight.data_size()) {
      enc.set_input_array_with_budget(weight, idx, touched_units);
      return;
    }
  }
  enc.set_input_array(weight, idx);
}

void Inkling2GroupedMoe::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  // Normalize all inputs strictly BEFORE binding any pipeline or arguments
  // (copy_gpu can rebind the active compute pipeline on the encoder).
  auto a = metal_helpers::ensure_aligned_contiguous(inputs, s, enc);

  Inkling2MoeParams p = p_;
  p.rows = static_cast<uint32_t>(a[0].shape(0));
  const bool gu_is_q8 = (gu_quant_mode_ == 1u);
  const bool gu_is_mxfp8 = (gu_quant_mode_ == 2u);
  const bool gu_is_q5k = (gu_quant_mode_ == 3u);
  const bool dn_is_q8 = (dn_quant_mode_ == 1u);
  const bool dn_is_mxfp8 = (dn_quant_mode_ == 2u);
  const bool simd_only_quant = (gu_quant_mode_ >= 2u || dn_quant_mode_ >= 2u);
  const uint32_t gu_cols_per_tg = (gu_quant_mode_ == 0u) ? 4u : 8u;
  const uint32_t dn_cols_per_tg = (dn_quant_mode_ == 0u) ? 4u : 8u;

  // Input layout:
  //   0: x [T, D] BF16
  //   1: top_k_indices [T, K] Int32
  //   2: gamma [T, K] F32
  //   3: gu_w [E, 2*I, K_gu_packed] uint32
  //   4: gu_s [E, 2*I, K_gu_groups] uint8 (NVFP4/MXFP8/Q5K) or BF16/F32/F16 (Q8)
  //   5: dn_w [E, D, K_dn_packed] uint32
  //   6: dn_s [E, D, K_dn_groups] uint8 (NVFP4/MXFP8) or BF16/F32/F16 (Q8)
  //   7 (optional, if has_gu_aux_): gu_outer [E] F32 (NVFP4) or gu_b (Q8/Q5K)
  //   7/8 (optional, if has_dn_aux_): dn_b (Q8)
  const array& x = a[0];
  const array& indices = a[1];
  const array& gamma = a[2];
  const array& gu_w = a[3];
  const array& gu_s = a[4];
  const array& dn_w = a[5];
  const array& dn_s = a[6];
  size_t next_idx = 7;
  const array* gu_aux = has_gu_aux_ ? &a[next_idx++] : nullptr;
  const array* dn_aux = has_dn_aux_ ? &a[next_idx++] : nullptr;

  auto& out = outputs[0];
  out.set_data(allocator::malloc(out.nbytes()));

  auto set_kernel = [&](std::string_view name) {
    enc.set_compute_pipeline_state(
        get_cached_moe_pipe(d, "inkling2_moe", "grouped", name));
  };
  const uint32_t expert_bound = std::min(p.experts, p.rows * p.top_k);
  auto bind_routed = [&](const array& weight, int idx) {
    bind_routed_weight(enc, weight, idx, p.experts, expert_bound);
  };
  auto make_temp = [&](Shape shape, Dtype dtype) {
    array tmp(std::move(shape), dtype, nullptr, {});
    tmp.set_data(allocator::malloc(tmp.nbytes()));
    enc.add_temporary(tmp);
    return tmp;
  };

  const std::vector<array>* workspace = try_inkling2_moe_workspace(s, enc, p);
  auto scratch = [&](size_t slot, Shape shape, Dtype dtype) {
    return workspace ? (*workspace)[slot] : make_temp(std::move(shape), dtype);
  };

  const float dummy_f32 = 0.0f;

  // -------------------------------------------------------------------------
  // Fast zero-gather M=1 fused path (2 dispatches total, no NAX needed!).
  // -------------------------------------------------------------------------
  if (p.rows == 1u) {
    auto act = scratch(5, {static_cast<int>(p.top_k), static_cast<int>(p.intermediate)}, bfloat16);

    set_kernel(
        gu_is_q5k ? "inkling2_moe_m1_gate_up_situ_q5k"
                  : gu_is_mxfp8 ? "inkling2_moe_m1_gate_up_situ_mxfp8"
                                : gu_is_q8 ? "inkling2_moe_m1_gate_up_situ_q8"
                                           : "inkling2_moe_m1_gate_up_situ_nvfp4");
    enc.set_input_array(x, 0);
    enc.set_input_array(indices, 1);
    bind_routed(gu_w, 2);
    bind_routed(gu_s, 3);
    if (gu_is_mxfp8) {
      enc.set_output_array(act, 4);
      enc.set_bytes(p, 5);
    } else {
      if (gu_aux) {
        bind_routed(*gu_aux, 4);
      } else {
        enc.set_bytes(dummy_f32, 4);
      }
      enc.set_output_array(act, 5);
      enc.set_bytes(p, 6);
    }
    enc.dispatch_threadgroups(
        MTL::Size((p.intermediate + gu_cols_per_tg - 1u) / gu_cols_per_tg, p.top_k, 1),
        MTL::Size(64, 1, 1));

    set_kernel(
        dn_is_mxfp8 ? "inkling2_moe_m1_down_combine_mxfp8"
                    : dn_is_q8 ? "inkling2_moe_m1_down_combine_q8"
                               : "inkling2_moe_m1_down_combine_nvfp4");
    enc.set_input_array(act, 0);
    enc.set_input_array(indices, 1);
    enc.set_input_array(gamma, 2);
    bind_routed(dn_w, 3);
    bind_routed(dn_s, 4);
    if (dn_is_q8) {
      if (dn_aux) {
        bind_routed(*dn_aux, 5);
      } else {
        enc.set_bytes(dummy_f32, 5);
      }
      enc.set_output_array(out, 6);
      enc.set_bytes(p, 7);
    } else {
      enc.set_output_array(out, 5);
      enc.set_bytes(p, 6);
    }
    enc.dispatch_threadgroups(
        MTL::Size((p.hidden + dn_cols_per_tg - 1u) / dn_cols_per_tg, 1, 1),
        MTL::Size(64, 1, 1));
    return;
  }

  // -------------------------------------------------------------------------
  // Grouped Indirect-Dispatch Path (T >= 2: M=4, 8, 9..32 Unified, Prefill).
  // -------------------------------------------------------------------------
  const bool nax_ok = metal::is_nax_available();
  const bool gu_is_sym_q8 = gu_is_q8 && ((p.flags & 128u) != 0u);
  const bool dn_is_sym_q8 = dn_is_q8 && ((p.flags & 128u) != 0u);
  const int cutoff_override = resolved_moe_col_cutoff_override();
  const bool gu_unified_ok = (gu_quant_mode_ == 0u && (p.hidden % 256u) == 0u) ||
      (gu_is_sym_q8 && (p.hidden % 128u) == 0u);
  const bool dn_unified_ok = (dn_quant_mode_ == 0u || dn_is_sym_q8) &&
      ((p.intermediate % 128u) == 0u);
  const bool use_unified_m16 =
      p.rows >= 9u && p.rows <= 32u && nax_ok && !simd_only_quant && cutoff_override < 0 &&
      gu_unified_ok && dn_unified_ok && (p.intermediate % 16u) == 0u && (p.hidden % 16u) == 0u;

  const uint32_t total_routes = p.rows * p.top_k;
  if (use_unified_m16) {
    p.tile_rows = 16u;
    p.col_cutoff = total_routes;
  } else {
    p.tile_rows = (p.rows <= 32u) ? 8u : 32u;
    if (simd_only_quant || !nax_ok) {
      // MXFP8, Q5_K, and non-NAX Apple7-9 GPUs use 100% 0-smem coalesced SIMD multi-row QMV for T <= 32.
      // Force every expert into the SIMD list even if repeated expert IDs give an expert > 32 routes.
      p.col_cutoff = total_routes;
    } else if (cutoff_override >= 0) {
      const int max_c = (p.tile_rows == 8u) ? 32 : 8;
      p.col_cutoff = static_cast<uint32_t>(std::clamp(cutoff_override, 0, max_c));
    } else if (p.rows <= 32u) {
      // M=2..8 (and non-unified fallback): 100% coalesced SIMD multi-row QMV over `tile_rows=8` tiles!
      p.col_cutoff = total_routes;
    } else {
      // M=33..512 (chunked prefill): 1..4 rows/expert use SIMD, >=5 rows/expert use NAX tensor ops!
      p.col_cutoff = 4u;
    }
  }

  const uint32_t max_tiles = std::min(
      total_routes,
      (total_routes + p.tile_rows - 1u) / p.tile_rows + p.experts - 1u);
  p.max_tiles = max_tiles;
  const int grouped_rows = static_cast<int>(max_tiles * p.tile_rows);

  const bool need_simd = !use_unified_m16 && (p.col_cutoff > 0u);
  const bool need_nax =
      !use_unified_m16 && nax_ok && !simd_only_quant && (total_routes > p.col_cutoff);
  const bool use_direct_gather = use_unified_m16 || (need_simd && !need_nax);
  if (use_direct_gather) {
    p.flags |= 16u;
  }
  if (use_unified_m16) {
    p.flags |= 256u;
  }
  const bool use_sym_q8_gu_nax_32 =
      need_nax && p.tile_rows == 32u && gu_is_sym_q8 && (p.hidden % 128u) == 0u;
  const bool use_sym_q8_dn_nax_32 =
      need_nax && p.tile_rows == 32u && dn_is_sym_q8 && (p.intermediate % 128u) == 0u;
  if (use_sym_q8_gu_nax_32) {
    p.flags |= 512u;
  }
  if (use_sym_q8_dn_nax_32) {
    p.flags |= 1024u;
  }

  auto tiles = scratch(0, {static_cast<int>(max_tiles), 2}, uint32);
  auto count = scratch(1, {static_cast<int>(sizeof(Inkling2MoeTileCount) / sizeof(uint32_t))}, uint32);
  auto routes = scratch(2, {grouped_rows}, uint32);
  auto inverse = scratch(3, {static_cast<int>(total_routes)}, uint32);
  auto tile_lists = scratch(4, {static_cast<int>(2u * max_tiles)}, uint32);
  auto hidden = scratch(5, {grouped_rows, static_cast<int>(p.intermediate)}, bfloat16);
  auto projected = scratch(6, {grouped_rows, static_cast<int>(p.hidden)}, bfloat16);

  // 1. Group: GPU histogram + zero-atomic prefix sum + tile table + LPT/SIMD/NAX lists + indirect grids
  set_kernel("inkling2_moe_group");
  enc.set_input_array(indices, 0);
  enc.set_output_array(tiles, 1);
  enc.set_output_array(count, 2);
  enc.set_output_array(routes, 3);
  enc.set_output_array(inverse, 4);
  enc.set_output_array(tile_lists, 5);
  enc.set_bytes(p, 6);
  enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

  // 2. Gather (skipped completely for M <= 32 SIMD-only & unified m16 via direct-gather from x!)
  std::optional<array> gathered_opt;
  if (!use_direct_gather) {
    gathered_opt = make_temp({grouped_rows, static_cast<int>(p.hidden)}, bfloat16);
    set_kernel("inkling2_moe_gather");
    enc.set_input_array(x, 0);
    enc.set_input_array(routes, 1);
    enc.set_input_array(tiles, 2);
    enc.set_input_array(count, 3);
    enc.set_output_array(*gathered_opt, 4);
    enc.set_bytes(p, 5);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Inkling2MoeTileCount, gather_grid),
        MTL::Size(256, 1, 1));
  }
  const array& simd_x = use_direct_gather ? x : *gathered_opt;

  if (use_unified_m16) {
    // 3. Single-dispatch Unified Hybrid `m16` gate_up + SiTU (direct-gather, LPT tile_lists)
    set_kernel(
        gu_is_q8 ? "inkling2_moe_unified_nax_gate_up_situ_q8_m16"
                 : "inkling2_moe_unified_nax_gate_up_situ_nvfp4_m16");
    enc.set_input_array(x, 0);
    enc.set_input_array(tiles, 1);
    enc.set_input_array(tile_lists, 2);
    enc.set_input_array(count, 3);
    enc.set_input_array(routes, 4);
    bind_routed(gu_w, 5);
    bind_routed(gu_s, 6);
    if (gu_aux) {
      bind_routed(*gu_aux, 7);
    } else {
      enc.set_bytes(dummy_f32, 7);
    }
    enc.set_output_array(hidden, 8);
    enc.set_bytes(p, 9);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Inkling2MoeTileCount, simd_gu_grid),
        MTL::Size(128, 1, 1));

    // 4. Single-dispatch Unified Hybrid `m16` down_proj (LPT tile_lists)
    set_kernel(
        dn_is_q8 ? "inkling2_moe_unified_nax_down_q8_m16"
                 : "inkling2_moe_unified_nax_down_nvfp4_m16");
    enc.set_input_array(hidden, 0);
    enc.set_input_array(tiles, 1);
    enc.set_input_array(tile_lists, 2);
    enc.set_input_array(count, 3);
    bind_routed(dn_w, 4);
    bind_routed(dn_s, 5);
    if (dn_is_q8) {
      enc.set_bytes(dummy_f32, 6);
      enc.set_output_array(projected, 7);
      enc.set_bytes(p, 8);
    } else {
      enc.set_output_array(projected, 6);
      enc.set_bytes(p, 7);
    }
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Inkling2MoeTileCount, simd_dn_grid),
        MTL::Size(128, 1, 1));
  } else {
    // 3a. Coalesced SIMD gate_up + SiTU (direct-gather when !need_nax)
    if (need_simd) {
      set_kernel(
          gu_is_q5k ? "inkling2_moe_simd_gate_up_situ_q5k"
                    : gu_is_mxfp8 ? "inkling2_moe_simd_gate_up_situ_mxfp8"
                                  : gu_is_q8 ? "inkling2_moe_simd_gate_up_situ_q8"
                                             : "inkling2_moe_simd_gate_up_situ_nvfp4");
      enc.set_input_array(simd_x, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      enc.set_input_array(routes, 4);
      bind_routed(gu_w, 5);
      bind_routed(gu_s, 6);
      if (gu_is_mxfp8) {
        enc.set_output_array(hidden, 7);
        enc.set_bytes(p, 8);
      } else {
        if (gu_aux) {
          bind_routed(*gu_aux, 7);
        } else {
          enc.set_bytes(dummy_f32, 7);
        }
        enc.set_output_array(hidden, 8);
        enc.set_bytes(p, 9);
      }
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, simd_gu_grid),
          MTL::Size(64, 1, 1));
    }

    // 3b. NAX gate_up + SiTU (1-pass 0-ULP coalesced for prefill Sym-Q8_0, else 2-SG BN=32 NAX)
    if (need_nax) {
      if (use_sym_q8_gu_nax_32) {
        set_kernel("inkling2_moe_gate_up_situ_nax_sym_q8_32");
      } else {
        set_kernel(
            gu_is_q8 ? (p.tile_rows == 8u ? "inkling2_moe_gate_up_situ_nax_q8_8"
                                          : "inkling2_moe_gate_up_situ_nax_q8_32")
                     : (p.tile_rows == 8u ? "inkling2_moe_gate_up_situ_nax_nvfp4_8"
                                          : "inkling2_moe_gate_up_situ_nax_nvfp4_32"));
      }
      enc.set_input_array(*gathered_opt, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      bind_routed(gu_w, 4);
      bind_routed(gu_s, 5);
      if (gu_aux) {
        bind_routed(*gu_aux, 6);
      } else {
        enc.set_bytes(dummy_f32, 6);
      }
      enc.set_output_array(hidden, 7);
      enc.set_bytes(p, 8);
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, nax_gu_grid),
          MTL::Size(use_sym_q8_gu_nax_32 ? 128 : 64, 1, 1));
    }

    // 4a. Coalesced SIMD down_proj (indirect dispatch for rows <= col_cutoff)
    if (need_simd) {
      set_kernel(
          dn_is_mxfp8 ? "inkling2_moe_simd_down_mxfp8"
                      : dn_is_q8 ? "inkling2_moe_simd_down_q8"
                                 : "inkling2_moe_simd_down_nvfp4");
      enc.set_input_array(hidden, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      bind_routed(dn_w, 4);
      bind_routed(dn_s, 5);
      if (dn_is_q8) {
        if (dn_aux) {
          bind_routed(*dn_aux, 6);
        } else {
          enc.set_bytes(dummy_f32, 6);
        }
        enc.set_output_array(projected, 7);
        enc.set_bytes(p, 8);
      } else {
        enc.set_output_array(projected, 6);
        enc.set_bytes(p, 7);
      }
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, simd_dn_grid),
          MTL::Size(64, 1, 1));
    }

    // 4b. NAX down_proj (1-pass 0-ULP coalesced for prefill Sym-Q8_0, else 2-SG BN=64 NAX)
    if (need_nax) {
      if (use_sym_q8_dn_nax_32) {
        set_kernel("inkling2_moe_down_nax_sym_q8_32");
      } else {
        set_kernel(
            dn_is_q8 ? (p.tile_rows == 8u ? "inkling2_moe_down_nax_q8_8"
                                          : "inkling2_moe_down_nax_q8_32")
                     : (p.tile_rows == 8u ? "inkling2_moe_down_nax_nvfp4_8"
                                          : "inkling2_moe_down_nax_nvfp4_32"));
      }
      enc.set_input_array(hidden, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      bind_routed(dn_w, 4);
      bind_routed(dn_s, 5);
      if (dn_aux) {
        bind_routed(*dn_aux, 6);
      } else {
        enc.set_bytes(dummy_f32, 6);
      }
      enc.set_output_array(projected, 7);
      enc.set_bytes(p, 8);
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, nax_dn_grid),
          MTL::Size(use_sym_q8_dn_nax_32 ? 128 : 64, 1, 1));
    }
  }

  // 5. Weighted combine -> out [T, D] BF16
  set_kernel("inkling2_moe_grouped_combine_bf16");
  enc.set_input_array(projected, 0);
  enc.set_input_array(inverse, 1);
  enc.set_input_array(gamma, 2);
  enc.set_output_array(out, 3);
  enc.set_bytes(p, 4);
  enc.dispatch_threadgroups(
      MTL::Size(p.rows, (p.hidden + 255u) / 256u, 1),
      MTL::Size(256, 1, 1));
}
#else
void Inkling2GroupedMoe::eval_gpu(const std::vector<array>&, std::vector<array>&) {
  throw std::runtime_error("Inkling2GroupedMoe requires Metal");
}
#endif

// ============================================================================
// End-to-End Fused T <= 32 MoE + Route/Group + Direct Gather + PostConv + Residual
// ============================================================================

struct Inkling2MoeRouteParamsLocal {
  uint32_t rows;
  uint32_t num_experts;
  uint32_t top_k;
  float route_scale;
  uint32_t flags;
  uint32_t logits_stride;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(Inkling2MoeRouteParamsLocal) == 32, "Inkling2MoeRouteParamsLocal ABI");

struct Inkling2MoeRouterProjParamsLocal {
  uint32_t rows;
  uint32_t dim;
  uint32_t num_experts;
  uint32_t x_stride;
  uint32_t x_is_f32;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(Inkling2MoeRouterProjParamsLocal) == 32, "Inkling2MoeRouterProjParamsLocal ABI");

class Inkling2GroupedMoeFused : public fast::Custom {
 public:
  Inkling2GroupedMoeFused(
      Stream s,
      Inkling2MoeParams params,
      uint32_t gu_quant_mode,
      uint32_t dn_quant_mode,
      float route_scale,
      uint32_t num_seqs,
      std::vector<int32_t> cu_seqlens,
      bool packed_hist,
      bool has_bias,
      bool has_down_scale,
      bool has_gu_aux,
      bool has_dn_aux,
      bool has_res,
      bool emit_tape,
      bool router_input_is_weight,
      bool has_tree = false)
      : fast::Custom(
            s,
            [](std::vector<array>) -> std::vector<array> {
              throw std::runtime_error("Inkling2GroupedMoeFused requires Metal");
            }),
        p_(params),
        gu_quant_mode_(gu_quant_mode),
        dn_quant_mode_(dn_quant_mode),
        route_scale_(route_scale),
        num_seqs_(num_seqs),
        cu_seqlens_(std::move(cu_seqlens)),
        packed_hist_(packed_hist),
        has_bias_(has_bias),
        has_down_scale_(has_down_scale),
        has_gu_aux_(has_gu_aux),
        has_dn_aux_(has_dn_aux),
        has_res_(has_res),
        emit_tape_(emit_tape),
        router_input_is_weight_(router_input_is_weight),
        has_tree_(has_tree) {}

  DEFINE_NAME(Inkling2GroupedMoeFused)

  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Inkling2GroupedMoeFused&>(other);
    return gu_quant_mode_ == rhs.gu_quant_mode_ &&
        dn_quant_mode_ == rhs.dn_quant_mode_ &&
        route_scale_ == rhs.route_scale_ &&
        num_seqs_ == rhs.num_seqs_ &&
        cu_seqlens_ == rhs.cu_seqlens_ &&
        packed_hist_ == rhs.packed_hist_ &&
        has_bias_ == rhs.has_bias_ &&
        has_down_scale_ == rhs.has_down_scale_ &&
        has_gu_aux_ == rhs.has_gu_aux_ &&
        has_dn_aux_ == rhs.has_dn_aux_ &&
        has_res_ == rhs.has_res_ &&
        emit_tape_ == rhs.emit_tape_ &&
        router_input_is_weight_ == rhs.router_input_is_weight_ &&
        has_tree_ == rhs.has_tree_ &&
        std::memcmp(&p_, &rhs.p_, sizeof(p_)) == 0;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int d = inputs[0].shape(1);
    Shape hs = (num_seqs_ == 1u && !packed_hist_)
        ? Shape{3, d}
        : Shape{static_cast<int>(num_seqs_), 3, d};
    if (emit_tape_) {
      return {inputs[0].shape(), hs, inputs[0].shape()};
    }
    return {inputs[0].shape(), hs};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Inkling2GroupedMoeFused requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override;

 private:
  Inkling2MoeParams p_;
  uint32_t gu_quant_mode_;
  uint32_t dn_quant_mode_;
  float route_scale_;
  uint32_t num_seqs_;
  std::vector<int32_t> cu_seqlens_;
  bool packed_hist_;
  bool has_bias_;
  bool has_down_scale_;
  bool has_gu_aux_;
  bool has_dn_aux_;
  bool has_res_;
  bool emit_tape_;
  bool router_input_is_weight_;
  bool has_tree_;
};

#ifdef MLX_NODE_METAL_ENABLED
void Inkling2GroupedMoeFused::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  auto a = metal_helpers::ensure_aligned_contiguous(inputs, s, enc);

  Inkling2MoeParams p = p_;
  p.rows = static_cast<uint32_t>(a[0].shape(0));
  const bool gu_is_q8 = (gu_quant_mode_ == 1u);
  const bool gu_is_mxfp8 = (gu_quant_mode_ == 2u);
  const bool gu_is_q5k = (gu_quant_mode_ == 3u);
  const bool dn_is_q8 = (dn_quant_mode_ == 1u);
  const bool dn_is_mxfp8 = (dn_quant_mode_ == 2u);
  const bool simd_only_quant = (gu_quant_mode_ >= 2u || dn_quant_mode_ >= 2u);
  const uint32_t gu_cols_per_tg = (gu_quant_mode_ == 0u) ? 4u : 8u;
  const uint32_t dn_cols_per_tg = (dn_quant_mode_ == 0u) ? 4u : 8u;

  const array& x = a[0];
  const array& router_logits = a[1];
  const array& gu_w = a[2];
  const array& gu_s = a[3];
  const array& dn_w = a[4];
  const array& dn_s = a[5];
  const array& post_w = a[6];
  size_t next_idx = 7;
  const array* bias = has_bias_ ? &a[next_idx++] : nullptr;
  const array* down_scale = has_down_scale_ ? &a[next_idx++] : nullptr;
  const array* gu_aux = has_gu_aux_ ? &a[next_idx++] : nullptr;
  const array* dn_aux = has_dn_aux_ ? &a[next_idx++] : nullptr;
  const array* res = has_res_ ? &a[next_idx++] : nullptr;
  const uint32_t h_count = packed_hist_ ? 1u : num_seqs_;
  const array* hists[4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t hist_f32_mask = 0u;
  for (uint32_t i = 0; i < h_count; ++i) {
    hists[i] = &a[next_idx++];
    if (hists[i]->dtype() == float32) {
      hist_f32_mask |= (1u << i);
    }
  }
  const array* tree_rows = has_tree_ ? &a[next_idx++] : nullptr;

  auto& out_y = outputs[0];
  auto& out_hist = outputs[1];
  out_y.set_data(allocator::malloc(out_y.nbytes()));
  out_hist.set_data(allocator::malloc(out_hist.nbytes()));
  array* out_tape = nullptr;
  if (emit_tape_) {
    out_tape = &outputs[2];
    out_tape->set_data(allocator::malloc(out_tape->nbytes()));
  }

  auto set_kernel = [&](std::string_view name) {
    enc.set_compute_pipeline_state(
        get_cached_moe_pipe(d, "inkling2_moe", "grouped", name));
  };
  const uint32_t expert_bound = std::min(p.experts, p.rows * p.top_k);
  auto bind_routed = [&](const array& weight, int idx) {
    bind_routed_weight(enc, weight, idx, p.experts, expert_bound);
  };
  auto make_temp = [&](Shape shape, Dtype dtype) {
    array tmp(std::move(shape), dtype, nullptr, {});
    tmp.set_data(allocator::malloc(tmp.nbytes()));
    enc.add_temporary(tmp);
    return tmp;
  };

  Inkling2MoePostConvParams pc{};
  pc.rows = p.rows;
  pc.hidden = p.hidden;
  pc.top_k = p.top_k;
  pc.num_seqs = num_seqs_;
  pc.packed_hist = packed_hist_ ? 1u : 0u;
  pc.res_stride = p.hidden;
  pc.flags = (post_w.dtype() == float32 ? 1u : 0u) |
      (has_res_ ? 2u : 0u) |
      ((has_res_ && res->dtype() == float32) ? 4u : 0u) |
      (emit_tape_ ? 8u : 0u) |
      (has_tree_ ? 16u : 0u);
  pc.hist_f32_mask = hist_f32_mask;

  const float dummy_f32 = 0.0f;

  const std::vector<array>* workspace = try_inkling2_moe_workspace(s, enc, p);
  auto scratch = [&](size_t slot, Shape shape, Dtype dtype) {
    return workspace ? (*workspace)[slot] : make_temp(std::move(shape), dtype);
  };

  // -------------------------------------------------------------------------
  // M=1 Fused Path: (router_proj+)route -> m1_gate_up_situ -> m1_down_combine_sconv (3 dispatches!)
  // -------------------------------------------------------------------------
  if (p.rows == 1u) {
    auto indices = scratch(2, {1, static_cast<int>(p.top_k)}, int32);
    auto gamma = scratch(7, {1, static_cast<int>(p.top_k)}, float32);
    auto act = scratch(5, {static_cast<int>(p.top_k), static_cast<int>(p.intermediate)}, bfloat16);

    std::optional<array> proj_logits_opt;
    if (router_input_is_weight_) {
      proj_logits_opt = scratch(8, {1, static_cast<int>(p.experts)}, float32);
      Inkling2MoeRouterProjParamsLocal rpp{1u, p.hidden, p.experts, p.hidden, 0u, 8u, 0u, 0u};
      set_kernel("inkling2_moe_router_proj_f32_v2");
      enc.set_input_array(x, 0);
      enc.set_input_array(router_logits, 1);
      enc.set_output_array(*proj_logits_opt, 2);
      enc.set_bytes(rpp, 3);
      enc.dispatch_threadgroups(MTL::Size(p.experts, 1, 1), MTL::Size(64, 1, 1));
    }
    const array& logits_arr = router_input_is_weight_ ? *proj_logits_opt : router_logits;
    uint32_t rflags = (logits_arr.dtype() == float32 ? 1u : 0u);
    if (bias) {
      rflags |= (1u << 1u);
      if (bias->dtype() == float32) rflags |= (1u << 2u);
    }
    if (down_scale) {
      rflags |= (1u << 3u);
      if (down_scale->dtype() == float32) rflags |= (1u << 4u);
    }
    Inkling2MoeRouteParamsLocal rp{
        1u, p.experts, p.top_k, route_scale_, rflags, p.experts, 0u, 0u};
    enc.set_compute_pipeline_state(
        get_cached_moe_pipe(d, "inkling2_ops", "moe_route", "inkling2_moe_route_f32"));
    enc.set_input_array(logits_arr, 0);
    if (bias) enc.set_input_array(*bias, 1); else enc.set_bytes(dummy_f32, 1);
    if (down_scale) enc.set_input_array(*down_scale, 2); else enc.set_bytes(dummy_f32, 2);
    enc.set_output_array(indices, 3);
    enc.set_output_array(gamma, 4);
    enc.set_bytes(rp, 5);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(32, 1, 1));

    set_kernel(
        gu_is_q5k ? "inkling2_moe_m1_gate_up_situ_q5k"
                  : gu_is_mxfp8 ? "inkling2_moe_m1_gate_up_situ_mxfp8"
                                : gu_is_q8 ? "inkling2_moe_m1_gate_up_situ_q8"
                                           : "inkling2_moe_m1_gate_up_situ_nvfp4");
    enc.set_input_array(x, 0);
    enc.set_input_array(indices, 1);
    bind_routed(gu_w, 2);
    bind_routed(gu_s, 3);
    if (gu_is_mxfp8) {
      enc.set_output_array(act, 4);
      enc.set_bytes(p, 5);
    } else {
      if (gu_aux) bind_routed(*gu_aux, 4); else enc.set_bytes(dummy_f32, 4);
      enc.set_output_array(act, 5);
      enc.set_bytes(p, 6);
    }
    enc.dispatch_threadgroups(
        MTL::Size((p.intermediate + gu_cols_per_tg - 1u) / gu_cols_per_tg, p.top_k, 1),
        MTL::Size(64, 1, 1));

    set_kernel(
        dn_is_mxfp8 ? "inkling2_moe_m1_down_combine_sconv_mxfp8"
                    : dn_is_q8 ? "inkling2_moe_m1_down_combine_sconv_q8"
                               : "inkling2_moe_m1_down_combine_sconv_nvfp4");
    enc.set_input_array(act, 0);
    enc.set_input_array(indices, 1);
    enc.set_input_array(gamma, 2);
    bind_routed(dn_w, 3);
    bind_routed(dn_s, 4);
    uint32_t bidx = 5u;
    if (dn_is_q8) {
      if (dn_aux) bind_routed(*dn_aux, bidx++); else enc.set_bytes(dummy_f32, bidx++);
    }
    enc.set_input_array(post_w, bidx++);
    enc.set_input_array(*hists[0], bidx++);
    if (res) enc.set_input_array(*res, bidx++); else enc.set_bytes(dummy_f32, bidx++);
    enc.set_output_array(out_y, bidx++);
    enc.set_output_array(out_hist, bidx++);
    if (out_tape) enc.set_output_array(*out_tape, bidx++); else enc.set_bytes(dummy_f32, bidx++);
    enc.set_bytes(p, bidx++);
    enc.set_bytes(pc, bidx++);
    enc.dispatch_threadgroups(
        MTL::Size((p.hidden + dn_cols_per_tg - 1u) / dn_cols_per_tg, 1, 1),
        MTL::Size(64, 1, 1));
    return;
  }

  // -------------------------------------------------------------------------
  // M=2..32 Fused Path: (router_proj_v2+)route_group_small -> gate_up+SiTU -> down -> combine_sconv
  //   - M=2..8 (and non-NAX / fallback): tile_rows=8, 100% 0-smem coalesced SIMD, direct gather
  //   - M=9..32 (Metal 4 / NAX, NVFP4 or Sym-Q8_0): tile_rows=16, LPT tile_lists, single-dispatch
  //     unified hybrid (r<=3 SIMD + r>=4 128B-coalesced Direct-Gather NAX)!
  // -------------------------------------------------------------------------
  const bool nax_ok = metal::is_nax_available();
  const bool gu_is_sym_q8 = gu_is_q8 && ((p.flags & 128u) != 0u);
  const bool dn_is_sym_q8 = dn_is_q8 && ((p.flags & 128u) != 0u);
  const int cutoff_override = resolved_moe_col_cutoff_override();
  const bool gu_unified_ok = (gu_quant_mode_ == 0u && (p.hidden % 256u) == 0u) ||
      (gu_is_sym_q8 && (p.hidden % 128u) == 0u);
  const bool dn_unified_ok = (dn_quant_mode_ == 0u || dn_is_sym_q8) &&
      ((p.intermediate % 128u) == 0u);
  const bool use_unified_m16 =
      p.rows >= 9u && p.rows <= 32u && nax_ok && !simd_only_quant && cutoff_override < 0 &&
      gu_unified_ok && dn_unified_ok && (p.intermediate % 16u) == 0u && (p.hidden % 16u) == 0u;

  const uint32_t total_routes = p.rows * p.top_k;
  if (use_unified_m16) {
    p.tile_rows = 16u;
    p.col_cutoff = total_routes;
  } else {
    p.tile_rows = 8u;
    if (simd_only_quant || !nax_ok) {
      p.col_cutoff = total_routes;
    } else if (cutoff_override >= 0) {
      p.col_cutoff = static_cast<uint32_t>(std::clamp(cutoff_override, 0, 32));
    } else {
      p.col_cutoff = total_routes;
    }
  }

  const uint32_t max_tiles = std::min(
      total_routes,
      (total_routes + p.tile_rows - 1u) / p.tile_rows + p.experts - 1u);
  p.max_tiles = max_tiles;
  const int grouped_rows = static_cast<int>(max_tiles * p.tile_rows);

  const bool need_simd = !use_unified_m16 && (p.col_cutoff > 0u);
  const bool need_nax =
      !use_unified_m16 && nax_ok && !simd_only_quant && (total_routes > p.col_cutoff);
  const bool use_direct_gather = use_unified_m16 || (need_simd && !need_nax);
  if (use_direct_gather) {
    p.flags |= 16u;
  }
  if (use_unified_m16) {
    p.flags |= 256u;
  }

  auto tiles = scratch(0, {static_cast<int>(max_tiles), 2}, uint32);
  auto count = scratch(1, {static_cast<int>(sizeof(Inkling2MoeTileCount) / sizeof(uint32_t))}, uint32);
  auto routes = scratch(2, {grouped_rows}, uint32);
  auto inverse = scratch(3, {static_cast<int>(total_routes)}, uint32);
  auto tile_lists = scratch(4, {static_cast<int>(2u * max_tiles)}, uint32);
  auto hidden = scratch(5, {grouped_rows, static_cast<int>(p.intermediate)}, bfloat16);
  auto projected = scratch(6, {grouped_rows, static_cast<int>(p.hidden)}, bfloat16);
  auto gamma = scratch(7, {static_cast<int>(total_routes)}, float32);

  // 1. Fused (RouterProjV2 +) Zero-Atomic Route + Group (with LPT tile ordering for unified m16)
  Inkling2MoeRouteGroupParams rp{};
  rp.rows = p.rows;
  rp.hidden = p.hidden;
  rp.intermediate = p.intermediate;
  rp.experts = p.experts;
  rp.top_k = p.top_k;
  rp.tile_rows = p.tile_rows;
  rp.route_scale = route_scale_;
  rp.flags = (gu_quant_mode_ != 0u ? 1u : 0u) |
      ((router_input_is_weight_ || router_logits.dtype() == float32) ? 2u : 0u) |
      (bias ? 4u : 0u) |
      ((bias && bias->dtype() == float32) ? 8u : 0u) |
      (down_scale ? 16u : 0u) |
      ((down_scale && down_scale->dtype() == float32) ? 32u : 0u) |
      (dn_quant_mode_ != 0u ? 64u : 0u) |
      (use_unified_m16 ? 256u : 0u);
  rp.col_cutoff = p.col_cutoff;
  rp.max_tiles = p.max_tiles;
  rp.logits_stride = p.experts;
  rp._pad0 = 0u;

  std::optional<array> proj_logits_opt;
  if (router_input_is_weight_) {
    proj_logits_opt = scratch(8, {static_cast<int>(p.rows), static_cast<int>(p.experts)}, float32);
    Inkling2MoeRouterProjParamsLocal rpp{
        p.rows, p.hidden, p.experts, p.hidden, 0u, 8u, 0u, 0u};
    set_kernel("inkling2_moe_router_proj_f32_v2");
    enc.set_input_array(x, 0);
    enc.set_input_array(router_logits, 1);
    enc.set_output_array(*proj_logits_opt, 2);
    enc.set_bytes(rpp, 3);
    enc.dispatch_threadgroups(
        MTL::Size(p.experts, (p.rows + 7u) / 8u, 1),
        MTL::Size(64, 1, 1));
  }
  const array& logits_arr = router_input_is_weight_ ? *proj_logits_opt : router_logits;
  set_kernel("inkling2_moe_route_group_small");
  enc.set_input_array(logits_arr, 0);
  if (bias) enc.set_input_array(*bias, 1); else enc.set_bytes(dummy_f32, 1);
  if (down_scale) enc.set_input_array(*down_scale, 2); else enc.set_bytes(dummy_f32, 2);
  enc.set_output_array(gamma, 3);
  enc.set_output_array(tiles, 4);
  enc.set_output_array(count, 5);
  enc.set_output_array(routes, 6);
  enc.set_output_array(inverse, 7);
  enc.set_output_array(tile_lists, 8);
  enc.set_bytes(rp, 9);
  enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

  // 2. Gather (skipped completely for M=2..32 SIMD-only & unified m16 via direct-gather from x!)
  std::optional<array> gathered_opt;
  if (!use_direct_gather) {
    gathered_opt = make_temp({grouped_rows, static_cast<int>(p.hidden)}, bfloat16);
    set_kernel("inkling2_moe_gather");
    enc.set_input_array(x, 0);
    enc.set_input_array(routes, 1);
    enc.set_input_array(tiles, 2);
    enc.set_input_array(count, 3);
    enc.set_output_array(*gathered_opt, 4);
    enc.set_bytes(p, 5);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Inkling2MoeTileCount, gather_grid),
        MTL::Size(256, 1, 1));
  }
  const array& simd_x = use_direct_gather ? x : *gathered_opt;

  if (use_unified_m16) {
    // 3. Single-dispatch Unified Hybrid `m16` gate_up + SiTU (direct-gather, LPT tile_lists)
    set_kernel(
        gu_is_q8 ? "inkling2_moe_unified_nax_gate_up_situ_q8_m16"
                 : "inkling2_moe_unified_nax_gate_up_situ_nvfp4_m16");
    enc.set_input_array(x, 0);
    enc.set_input_array(tiles, 1);
    enc.set_input_array(tile_lists, 2);
    enc.set_input_array(count, 3);
    enc.set_input_array(routes, 4);
    bind_routed(gu_w, 5);
    bind_routed(gu_s, 6);
    if (gu_aux) bind_routed(*gu_aux, 7); else enc.set_bytes(dummy_f32, 7);
    enc.set_output_array(hidden, 8);
    enc.set_bytes(p, 9);
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Inkling2MoeTileCount, simd_gu_grid),
        MTL::Size(128, 1, 1));

    // 4. Single-dispatch Unified Hybrid `m16` down_proj (LPT tile_lists)
    set_kernel(
        dn_is_q8 ? "inkling2_moe_unified_nax_down_q8_m16"
                 : "inkling2_moe_unified_nax_down_nvfp4_m16");
    enc.set_input_array(hidden, 0);
    enc.set_input_array(tiles, 1);
    enc.set_input_array(tile_lists, 2);
    enc.set_input_array(count, 3);
    bind_routed(dn_w, 4);
    bind_routed(dn_s, 5);
    if (dn_is_q8) {
      enc.set_bytes(dummy_f32, 6);
      enc.set_output_array(projected, 7);
      enc.set_bytes(p, 8);
    } else {
      enc.set_output_array(projected, 6);
      enc.set_bytes(p, 7);
    }
    enc.dispatch_threadgroups_indirect(
        static_cast<const MTL::Buffer*>(count.buffer().ptr()),
        count.offset() + offsetof(Inkling2MoeTileCount, simd_dn_grid),
        MTL::Size(128, 1, 1));
  } else {
    // 3a. Coalesced SIMD gate_up + SiTU (direct-gather when !need_nax)
    if (need_simd) {
      set_kernel(
          gu_is_q5k ? "inkling2_moe_simd_gate_up_situ_q5k"
                    : gu_is_mxfp8 ? "inkling2_moe_simd_gate_up_situ_mxfp8"
                                  : gu_is_q8 ? "inkling2_moe_simd_gate_up_situ_q8"
                                             : "inkling2_moe_simd_gate_up_situ_nvfp4");
      enc.set_input_array(simd_x, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      enc.set_input_array(routes, 4);
      bind_routed(gu_w, 5);
      bind_routed(gu_s, 6);
      if (gu_is_mxfp8) {
        enc.set_output_array(hidden, 7);
        enc.set_bytes(p, 8);
      } else {
        if (gu_aux) bind_routed(*gu_aux, 7); else enc.set_bytes(dummy_f32, 7);
        enc.set_output_array(hidden, 8);
        enc.set_bytes(p, 9);
      }
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, simd_gu_grid),
          MTL::Size(64, 1, 1));
    }

    // 3b. NAX gate_up + SiTU (if col_cutoff override < T)
    if (need_nax) {
      set_kernel(
          gu_is_q8 ? "inkling2_moe_gate_up_situ_nax_q8_8"
                   : "inkling2_moe_gate_up_situ_nax_nvfp4_8");
      enc.set_input_array(*gathered_opt, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      bind_routed(gu_w, 4);
      bind_routed(gu_s, 5);
      if (gu_aux) bind_routed(*gu_aux, 6); else enc.set_bytes(dummy_f32, 6);
      enc.set_output_array(hidden, 7);
      enc.set_bytes(p, 8);
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, nax_gu_grid),
          MTL::Size(64, 1, 1));
    }

    // 4a. Coalesced SIMD down_proj
    if (need_simd) {
      set_kernel(
          dn_is_mxfp8 ? "inkling2_moe_simd_down_mxfp8"
                      : dn_is_q8 ? "inkling2_moe_simd_down_q8"
                                 : "inkling2_moe_simd_down_nvfp4");
      enc.set_input_array(hidden, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      bind_routed(dn_w, 4);
      bind_routed(dn_s, 5);
      if (dn_is_q8) {
        if (dn_aux) bind_routed(*dn_aux, 6); else enc.set_bytes(dummy_f32, 6);
        enc.set_output_array(projected, 7);
        enc.set_bytes(p, 8);
      } else {
        enc.set_output_array(projected, 6);
        enc.set_bytes(p, 7);
      }
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, simd_dn_grid),
          MTL::Size(64, 1, 1));
    }

    // 4b. NAX down_proj (if col_cutoff override < T)
    if (need_nax) {
      set_kernel(
          dn_is_q8 ? "inkling2_moe_down_nax_q8_8"
                   : "inkling2_moe_down_nax_nvfp4_8");
      enc.set_input_array(hidden, 0);
      enc.set_input_array(tiles, 1);
      enc.set_input_array(tile_lists, 2);
      enc.set_input_array(count, 3);
      bind_routed(dn_w, 4);
      bind_routed(dn_s, 5);
      if (dn_aux) bind_routed(*dn_aux, 6); else enc.set_bytes(dummy_f32, 6);
      enc.set_output_array(projected, 7);
      enc.set_bytes(p, 8);
      enc.dispatch_threadgroups_indirect(
          static_cast<const MTL::Buffer*>(count.buffer().ptr()),
          count.offset() + offsetof(Inkling2MoeTileCount, nax_dn_grid),
          MTL::Size(64, 1, 1));
    }
  }

  // 5. Fused Combine + Static ShortConv (k=4, ragged) + Optional FP32 Residual + HistOut (+ Tape)
  set_kernel("inkling2_moe_grouped_combine_sconv_bf16");
  enc.set_input_array(projected, 0);
  enc.set_input_array(inverse, 1);
  enc.set_input_array(gamma, 2);
  enc.set_input_array(post_w, 3);
  if (!cu_seqlens_.empty()) {
    enc.set_bytes(cu_seqlens_.data(), static_cast<int>(cu_seqlens_.size()), 4);
  } else {
    enc.set_bytes(dummy_f32, 4);
  }
  if (res) enc.set_input_array(*res, 5); else enc.set_bytes(dummy_f32, 5);
  for (uint32_t i = 0; i < 4u; ++i) {
    if (hists[i]) {
      enc.set_input_array(*hists[i], 6u + i);
    } else {
      enc.set_bytes(dummy_f32, 6u + i);
    }
  }
  enc.set_output_array(out_y, 10);
  enc.set_output_array(out_hist, 11);
  if (out_tape) enc.set_output_array(*out_tape, 12); else enc.set_bytes(dummy_f32, 12);
  enc.set_bytes(pc, 13);
  if (tree_rows) enc.set_input_array(*tree_rows, 14); else enc.set_bytes(dummy_f32, 14);
  enc.dispatch_threadgroups(
      MTL::Size((p.hidden + 31u) / 32u, num_seqs_, 1),
      MTL::Size(256, 1, 1));
}
#else
void Inkling2GroupedMoeFused::eval_gpu(const std::vector<array>&, std::vector<array>&) {
  throw std::runtime_error("Inkling2GroupedMoeFused requires Metal");
}
#endif

} // namespace

bool available_for_rows(uint32_t rows, bool check_max_rows = true) {
#ifdef MLX_NODE_METAL_ENABLED
  if (detail::in_grad_tracing() || !(default_device() == Device::gpu) ||
      !is_available(Device::gpu) || !metal::is_available()) {
    return false;
  }
  const uint32_t mode = resolved_moe_mode();
  if (mode == 1u) {
    return false;
  }
  if (rows == 1u) {
    if (mode == 2u) {
      return false;
    }
    return true;
  }
  if (check_max_rows) {
    // Up to M=32 (covers ALL M=1..32 AR decode, 4-lane AR, solo DSpark M=8, and 4-lane DSpark M=32
    // with 100% coalesced SIMD exact-FP32 parity on both NAX and non-NAX Apple7-9 GPUs).
    // Above M=32 (prefill), MLX's native 64x64x64 `gather_qmm_t` avoids grouped gather/projected
    // copies and ensures consistent prefill behavior across all chunk sizes (T=56..2048).
    if (rows > resolved_moe_max_rows()) {
      return false;
    }
  }
  if (rows <= 32u) {
    return true;
  }
  return metal::is_nax_available();
#else
  (void)rows;
  (void)check_max_rows;
  return false;
#endif
}

#ifdef MLX_NODE_METAL_ENABLED
bool validate_and_append_quant_args(
    int E,
    int N2,
    int D,
    int I,
    uint32_t gu_quant_mode,
    uint32_t dn_quant_mode,
    const mlx::core::array& gu_w,
    const mlx::core::array& gu_s,
    mlx_array* gu_aux_ptr,
    const mlx::core::array& dn_w,
    const mlx::core::array& dn_s,
    mlx_array* dn_aux_ptr,
    uint32_t& flags,
    bool& has_gu_aux,
    bool& has_dn_aux,
    std::vector<mlx::core::array>& inputs) {
  using namespace mlx::core;
  if (gu_quant_mode > 3u || dn_quant_mode > 2u) {
    return false;
  }
  if (gu_quant_mode != 0u) {
    flags |= 1u;
  }
  if (dn_quant_mode != 0u) {
    flags |= 64u;
  }

  bool gu_q8_sym = false;
  bool gu_q8_f32 = false;
  bool dn_q8_sym = false;
  bool dn_q8_f32 = false;

  if (gu_quant_mode == 0u) {
    if (gu_w.shape(2) != D / 8 || gu_s.dtype() != uint8 ||
        gu_s.shape() != Shape{E, N2, D / 16}) {
      return false;
    }
    if (gu_aux_ptr) {
      const auto& gu_outer = *reinterpret_cast<array*>(gu_aux_ptr);
      if (gu_outer.ndim() != 1 || gu_outer.shape(0) != E || gu_outer.dtype() != float32) {
        return false;
      }
      flags |= 2u;
      has_gu_aux = true;
      inputs.push_back(gu_outer);
    }
  } else if (gu_quant_mode == 1u) {
    if (gu_w.shape(2) != D / 4 || gu_s.shape() != Shape{E, N2, D / 32}) {
      return false;
    }
    if (!gu_aux_ptr) {
      if (gu_s.dtype() != float16) {
        return false;
      }
      gu_q8_sym = true;
    } else {
      const auto& gu_b = *reinterpret_cast<array*>(gu_aux_ptr);
      const Dtype sc_dt = gu_s.dtype();
      if ((sc_dt != bfloat16 && sc_dt != float32) ||
          gu_b.dtype() != sc_dt || gu_b.shape() != Shape{E, N2, D / 32}) {
        return false;
      }
      gu_q8_f32 = (sc_dt == float32);
      has_gu_aux = true;
      inputs.push_back(gu_b);
    }
  } else if (gu_quant_mode == 2u) {
    if (gu_aux_ptr || gu_w.shape(2) != D / 4 || gu_s.dtype() != uint8 ||
        gu_s.shape() != Shape{E, N2, D / 32}) {
      return false;
    }
  } else {
    // RowMajor Q5_K: 256-elem super-blocks (8 sub-blocks of 32), 5 uint32 words/group,
    // 2 uint8 (sc, m) bytes/group, 2 float16 (d, dmin) entries/super-block.
    if (D < 256 || (D % 256) != 0 || !gu_aux_ptr ||
        gu_w.shape(2) != (D / 32) * 5 ||
        gu_s.dtype() != uint8 || gu_s.shape() != Shape{E, N2, D / 16}) {
      return false;
    }
    const auto& gu_b = *reinterpret_cast<array*>(gu_aux_ptr);
    if (gu_b.dtype() != float16 || gu_b.shape() != Shape{E, N2, D / 128}) {
      return false;
    }
    has_gu_aux = true;
    inputs.push_back(gu_b);
  }

  if (dn_quant_mode == 0u) {
    if (dn_aux_ptr || dn_w.shape(2) != I / 8 || dn_s.dtype() != uint8 ||
        dn_s.shape() != Shape{E, D, I / 16}) {
      return false;
    }
  } else if (dn_quant_mode == 1u) {
    if (dn_w.shape(2) != I / 4 || dn_s.shape() != Shape{E, D, I / 32}) {
      return false;
    }
    if (!dn_aux_ptr) {
      if (dn_s.dtype() != float16) {
        return false;
      }
      dn_q8_sym = true;
    } else {
      const auto& dn_b = *reinterpret_cast<array*>(dn_aux_ptr);
      const Dtype sc_dt = dn_s.dtype();
      if ((sc_dt != bfloat16 && sc_dt != float32) ||
          dn_b.dtype() != sc_dt || dn_b.shape() != Shape{E, D, I / 32}) {
        return false;
      }
      dn_q8_f32 = (sc_dt == float32);
      has_dn_aux = true;
      inputs.push_back(dn_b);
    }
  } else {
    if (dn_aux_ptr || dn_w.shape(2) != I / 4 || dn_s.dtype() != uint8 ||
        dn_s.shape() != Shape{E, D, I / 32}) {
      return false;
    }
  }

  if (gu_quant_mode == 1u && dn_quant_mode == 1u) {
    if (gu_q8_sym != dn_q8_sym || gu_q8_f32 != dn_q8_f32) {
      return false;
    }
  }
  if ((gu_quant_mode == 1u && gu_q8_sym) || (dn_quant_mode == 1u && dn_q8_sym)) {
    flags |= 128u;
  }
  if ((gu_quant_mode == 1u && gu_q8_f32) || (dn_quant_mode == 1u && dn_q8_f32)) {
    flags |= 4u;
  }
  return true;
}
#endif

const std::vector<std::string>& kernel_names() {
  static const std::vector<std::string> names = {
      "inkling2_moe_m1_gate_up_situ_nvfp4",
      "inkling2_moe_m1_gate_up_situ_q8",
      "inkling2_moe_m1_gate_up_situ_mxfp8",
      "inkling2_moe_m1_gate_up_situ_q5k",
      "inkling2_moe_m1_down_combine_nvfp4",
      "inkling2_moe_m1_down_combine_sconv_nvfp4",
      "inkling2_moe_m1_down_combine_q8",
      "inkling2_moe_m1_down_combine_sconv_q8",
      "inkling2_moe_m1_down_combine_mxfp8",
      "inkling2_moe_m1_down_combine_sconv_mxfp8",
      "inkling2_moe_router_proj_f32_v2",
      "inkling2_moe_group",
      "inkling2_moe_route_group_small",
      "inkling2_moe_gather",
      "inkling2_moe_simd_gate_up_situ_nvfp4",
      "inkling2_moe_simd_gate_up_situ_q8",
      "inkling2_moe_simd_gate_up_situ_mxfp8",
      "inkling2_moe_simd_gate_up_situ_q5k",
      "inkling2_moe_simd_down_nvfp4",
      "inkling2_moe_simd_down_q8",
      "inkling2_moe_simd_down_mxfp8",
      "inkling2_moe_gate_up_situ_nax_nvfp4_8",
      "inkling2_moe_gate_up_situ_nax_nvfp4_32",
      "inkling2_moe_gate_up_situ_nax_q8_8",
      "inkling2_moe_gate_up_situ_nax_q8_32",
      "inkling2_moe_gate_up_situ_nax_sym_q8_32",
      "inkling2_moe_down_nax_nvfp4_8",
      "inkling2_moe_down_nax_nvfp4_32",
      "inkling2_moe_down_nax_q8_8",
      "inkling2_moe_down_nax_q8_32",
      "inkling2_moe_down_nax_sym_q8_32",
      "inkling2_moe_unified_nax_gate_up_situ_nvfp4_m16",
      "inkling2_moe_unified_nax_down_nvfp4_m16",
      "inkling2_moe_unified_nax_gate_up_situ_q8_m16",
      "inkling2_moe_unified_nax_down_q8_m16",
      "inkling2_moe_grouped_combine_bf16",
      "inkling2_moe_grouped_combine_sconv_bf16",
  };
  return names;
}

} // namespace mlx::core::inkling2_moe

extern "C" {

bool mlx_inkling2_grouped_moe_available(uint32_t rows) {
  return mlx::core::inkling2_moe::available_for_rows(rows);
}

uint32_t mlx_inkling2_moe_mode() {
#ifdef MLX_NODE_METAL_ENABLED
  return mlx::core::inkling2_moe::resolved_moe_mode();
#else
  return 0u;
#endif
}

uint32_t mlx_inkling2_moe_max_rows() {
#ifdef MLX_NODE_METAL_ENABLED
  return mlx::core::inkling2_moe::resolved_moe_max_rows();
#else
  return 0u;
#endif
}

int32_t mlx_inkling2_moe_col_cutoff_override() {
#ifdef MLX_NODE_METAL_ENABLED
  return mlx::core::inkling2_moe::resolved_moe_col_cutoff_override();
#else
  return -1;
#endif
}

mlx_array* mlx_inkling2_grouped_moe(
    mlx_array* x_ptr,
    mlx_array* top_k_indices_ptr,
    mlx_array* gamma_ptr,
    mlx_array* gu_w_ptr,
    mlx_array* gu_s_ptr,
    mlx_array* gu_aux_ptr,
    mlx_array* dn_w_ptr,
    mlx_array* dn_s_ptr,
    mlx_array* dn_aux_ptr,
    uint32_t gu_quant_mode,
    uint32_t dn_quant_mode,
    bool interleaved_gate_up,
    float gate_softcap,
    float up_softcap,
    bool round_bf16_before_situ) {
#ifdef MLX_NODE_METAL_ENABLED
  if (!x_ptr || !top_k_indices_ptr || !gamma_ptr ||
      !gu_w_ptr || !gu_s_ptr || !dn_w_ptr || !dn_s_ptr ||
      gu_quant_mode > 3u || dn_quant_mode > 2u) {
    return nullptr;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::inkling2_moe;

    const auto& x = *reinterpret_cast<array*>(x_ptr);
    const auto& idx = *reinterpret_cast<array*>(top_k_indices_ptr);
    const auto& gamma = *reinterpret_cast<array*>(gamma_ptr);
    const auto& gu_w = *reinterpret_cast<array*>(gu_w_ptr);
    const auto& gu_s = *reinterpret_cast<array*>(gu_s_ptr);
    const auto& dn_w = *reinterpret_cast<array*>(dn_w_ptr);
    const auto& dn_s = *reinterpret_cast<array*>(dn_s_ptr);

    if (x.ndim() != 2 || x.dtype() != bfloat16 ||
        idx.ndim() != 2 || idx.dtype() != int32 ||
        gamma.ndim() != 2 || gamma.dtype() != float32) {
      return nullptr;
    }
    const int T = x.shape(0);
    const int D = x.shape(1);
    const int K = idx.shape(1);
    const bool simd_only_quant = (gu_quant_mode >= 2u || dn_quant_mode >= 2u);
    if (T < 1 || T > 8192 || (simd_only_quant && T > 32) || D < 64 || (D % 64) != 0 ||
        idx.shape(0) != T || gamma.shape(0) != T || gamma.shape(1) != K ||
        K < 1 || K > 16) {
      return nullptr;
    }
    if (!available_for_rows(static_cast<uint32_t>(T), /*check_max_rows=*/false)) {
      return nullptr;
    }

    if (gu_w.ndim() != 3 || gu_w.dtype() != uint32 ||
        dn_w.ndim() != 3 || dn_w.dtype() != uint32 ||
        gu_s.ndim() != 3 || dn_s.ndim() != 3) {
      return nullptr;
    }
    const int E = gu_w.shape(0);
    const int N2 = gu_w.shape(1);
    if (E < 1 || E > 256 || (N2 % 2) != 0) {
      return nullptr;
    }
    const int I = N2 / 2;
    if (I < 64 || (I % 64) != 0 || dn_w.shape(0) != E || dn_w.shape(1) != D) {
      return nullptr;
    }

    uint32_t flags = 0u;
    if (round_bf16_before_situ) {
      flags |= 8u;
    }
    if (interleaved_gate_up) {
      flags |= 32u;
    }

    std::vector<array> inputs = {x, idx, gamma, gu_w, gu_s, dn_w, dn_s};
    bool has_gu_aux = false;
    bool has_dn_aux = false;
    if (!validate_and_append_quant_args(
            E, N2, D, I, gu_quant_mode, dn_quant_mode,
            gu_w, gu_s, gu_aux_ptr, dn_w, dn_s, dn_aux_ptr,
            flags, has_gu_aux, has_dn_aux, inputs)) {
      return nullptr;
    }

    Inkling2MoeParams p{};
    p.rows = static_cast<uint32_t>(T);
    p.hidden = static_cast<uint32_t>(D);
    p.intermediate = static_cast<uint32_t>(I);
    p.experts = static_cast<uint32_t>(E);
    p.top_k = static_cast<uint32_t>(K);
    p.tile_rows = (T <= 32) ? 8u : 32u;
    p.gate_softcap = gate_softcap;
    p.up_softcap = up_softcap;
    p.flags = flags;
    p.col_cutoff = (simd_only_quant || !metal::is_nax_available() || T <= 32)
        ? static_cast<uint32_t>(T * K)
        : (p.tile_rows == 8u) ? 4u : 2u;

    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2GroupedMoe>(
        s, p, gu_quant_mode, dn_quant_mode, has_gu_aux, has_dn_aux);
    auto res = array(x.shape(), bfloat16, std::move(prim), std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_grouped_moe", e.what());
    return nullptr;
  }
#else
  (void)x_ptr; (void)top_k_indices_ptr; (void)gamma_ptr;
  (void)gu_w_ptr; (void)gu_s_ptr; (void)gu_aux_ptr;
  (void)dn_w_ptr; (void)dn_s_ptr; (void)dn_aux_ptr;
  (void)gu_quant_mode; (void)dn_quant_mode; (void)interleaved_gate_up;
  (void)gate_softcap; (void)up_softcap; (void)round_bf16_before_situ;
  return nullptr;
#endif
}

bool mlx_inkling2_grouped_moe_fused(
    mlx_array* x_ptr,
    mlx_array* router_logits_ptr,
    mlx_array* router_bias_ptr,
    mlx_array* down_outer_scale_ptr,
    mlx_array* gu_w_ptr,
    mlx_array* gu_s_ptr,
    mlx_array* gu_aux_ptr,
    mlx_array* dn_w_ptr,
    mlx_array* dn_s_ptr,
    mlx_array* dn_aux_ptr,
    mlx_array* post_conv_w_ptr,
    mlx_array* residual_ptr,
    const int32_t* cu_seqlens_host,
    uint32_t cu_seqlens_len,
    mlx_array* const* hists_ptr,
    uint32_t num_hists,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t top_k,
    float route_scale,
    uint32_t gu_quant_mode,
    uint32_t dn_quant_mode,
    bool interleaved_gate_up,
    float gate_softcap,
    float up_softcap,
    bool round_bf16_before_situ,
    bool emit_tape,
    bool router_input_is_weight,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history,
    mlx_array** out_tape) {
  if (out_y) *out_y = nullptr;
  if (out_history) *out_history = nullptr;
  if (out_tape) *out_tape = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  if (!x_ptr || !router_logits_ptr || !gu_w_ptr || !gu_s_ptr ||
      !dn_w_ptr || !dn_s_ptr || !post_conv_w_ptr || !hists_ptr ||
      !out_y || !out_history || (emit_tape && !out_tape) ||
      num_seqs == 0u || gu_quant_mode > 3u || dn_quant_mode > 2u) {
    return false;
  }
  const uint32_t expected_hists = packed_hist ? 1u : num_seqs;
  if (num_hists != expected_hists) {
    return false;
  }
  if (!packed_hist && num_seqs > 4u) {
    return false;
  }
  if (!cu_seqlens_host || cu_seqlens_len != num_seqs + 1u) {
    return false;
  }
  try {
    using namespace mlx::core;
    using namespace mlx::core::inkling2_moe;

    auto is_bf16_or_f32 = [](Dtype dt) { return dt == bfloat16 || dt == float32; };

    const auto& x = *reinterpret_cast<array*>(x_ptr);
    const auto& router_logits = *reinterpret_cast<array*>(router_logits_ptr);
    const auto& gu_w = *reinterpret_cast<array*>(gu_w_ptr);
    const auto& gu_s = *reinterpret_cast<array*>(gu_s_ptr);
    const auto& dn_w = *reinterpret_cast<array*>(dn_w_ptr);
    const auto& dn_s = *reinterpret_cast<array*>(dn_s_ptr);
    const auto& post_w = *reinterpret_cast<array*>(post_conv_w_ptr);

    if (x.ndim() != 2 || x.dtype() != bfloat16 ||
        router_logits.ndim() != 2 ||
        post_w.ndim() != 2 || !is_bf16_or_f32(post_w.dtype())) {
      return false;
    }
    const int T = x.shape(0);
    const int D = x.shape(1);
    int E = 0;
    if (router_input_is_weight) {
      if (router_logits.dtype() != float32 || router_logits.shape(1) != D) {
        return false;
      }
      E = router_logits.shape(0);
    } else {
      if (!is_bf16_or_f32(router_logits.dtype()) || router_logits.shape(0) != T) {
        return false;
      }
      E = router_logits.shape(1);
    }
    const int K = static_cast<int>(top_k);
    if (T < 1 || T > 32 || D < 64 || (D % 64) != 0 ||
        E < 1 || E > 256 ||
        K < 1 || K > 16 || K > E || T * K > 512 ||
        post_w.shape(0) != D || post_w.shape(1) != 4) {
      return false;
    }
    if (T == 1 && (num_seqs != 1u || packed_hist)) {
      return false;
    }
    if (!available_for_rows(static_cast<uint32_t>(T))) {
      return false;
    }

    if (gu_w.ndim() != 3 || gu_w.dtype() != uint32 ||
        dn_w.ndim() != 3 || dn_w.dtype() != uint32 ||
        gu_s.ndim() != 3 || dn_s.ndim() != 3 ||
        gu_w.shape(0) != E || dn_w.shape(0) != E || dn_w.shape(1) != D) {
      return false;
    }
    const int N2 = gu_w.shape(1);
    if ((N2 % 2) != 0) {
      return false;
    }
    const int I = N2 / 2;
    if (I < 64 || (I % 64) != 0) {
      return false;
    }

    uint32_t flags = 0u;
    if (round_bf16_before_situ) {
      flags |= 8u;
    }
    if (interleaved_gate_up) {
      flags |= 32u;
    }

    std::vector<array> inputs = {x, router_logits, gu_w, gu_s, dn_w, dn_s, post_w};
    const bool has_bias = router_bias_ptr != nullptr;
    if (has_bias) {
      const auto& b = *reinterpret_cast<array*>(router_bias_ptr);
      if (b.ndim() != 1 || b.shape(0) != E || !is_bf16_or_f32(b.dtype())) {
        return false;
      }
      inputs.push_back(b);
    }
    const bool has_down_scale = down_outer_scale_ptr != nullptr;
    if (has_down_scale) {
      const auto& ds = *reinterpret_cast<array*>(down_outer_scale_ptr);
      if (ds.ndim() != 1 || ds.shape(0) != E || !is_bf16_or_f32(ds.dtype())) {
        return false;
      }
      inputs.push_back(ds);
    }

    bool has_gu_aux = false;
    bool has_dn_aux = false;
    if (!validate_and_append_quant_args(
            E, N2, D, I, gu_quant_mode, dn_quant_mode,
            gu_w, gu_s, gu_aux_ptr, dn_w, dn_s, dn_aux_ptr,
            flags, has_gu_aux, has_dn_aux, inputs)) {
      return false;
    }

    const bool has_res = residual_ptr != nullptr;
    if (has_res) {
      const auto& r = *reinterpret_cast<array*>(residual_ptr);
      if (r.ndim() != 2 || r.shape(0) != T || r.shape(1) != D || !is_bf16_or_f32(r.dtype())) {
        return false;
      }
      inputs.push_back(r);
    }
    std::vector<int32_t> cu_seqlens;
    if (num_seqs > static_cast<uint32_t>(T) || cu_seqlens_host[0] != 0 ||
        cu_seqlens_host[num_seqs] != T) {
      return false;
    }
    for (uint32_t i = 0; i < num_seqs; ++i) {
      if (cu_seqlens_host[i + 1u] <= cu_seqlens_host[i]) {
        return false;
      }
    }
    if (num_seqs > 1u) {
      cu_seqlens.assign(cu_seqlens_host, cu_seqlens_host + cu_seqlens_len);
    }
    const uint32_t h_count = packed_hist ? 1u : num_seqs;
    for (uint32_t i = 0; i < h_count; ++i) {
      if (!hists_ptr[i]) return false;
      const auto& h = *reinterpret_cast<array*>(hists_ptr[i]);
      if (!is_bf16_or_f32(h.dtype())) return false;
      if (packed_hist) {
        if (h.ndim() != 3 || h.shape(0) != static_cast<int>(num_seqs) || h.shape(1) != 3 || h.shape(2) != D) {
          return false;
        }
      } else {
        if (h.ndim() != 2 || h.shape(0) != 3 || h.shape(1) != D) {
          return false;
        }
      }
      inputs.push_back(h);
    }
    const bool has_tree = tree_rows_ptr != nullptr;
    if (has_tree) {
      const auto& tr = *reinterpret_cast<array*>(tree_rows_ptr);
      if (tr.ndim() != 2 || tr.dtype() != uint32 || tr.shape(0) != T || tr.shape(1) != 2) {
        return false;
      }
      for (uint32_t i = 0; i < num_seqs; ++i) {
        if (cu_seqlens_host[i + 1u] - cu_seqlens_host[i] > 16) {
          return false;
        }
      }
      inputs.push_back(tr);
    }

    Inkling2MoeParams p{};
    p.rows = static_cast<uint32_t>(T);
    p.hidden = static_cast<uint32_t>(D);
    p.intermediate = static_cast<uint32_t>(I);
    p.experts = static_cast<uint32_t>(E);
    p.top_k = top_k;
    p.tile_rows = 8u;
    p.gate_softcap = gate_softcap;
    p.up_softcap = up_softcap;
    p.flags = flags;
    p.col_cutoff = 32u;

    Shape hs = (num_seqs == 1u && !packed_hist)
        ? Shape{3, D}
        : Shape{static_cast<int>(num_seqs), 3, D};
    auto s = to_stream(Device::gpu);
    auto prim = std::make_shared<Inkling2GroupedMoeFused>(
        s,
        p,
        gu_quant_mode,
        dn_quant_mode,
        route_scale,
        num_seqs,
        std::move(cu_seqlens),
        packed_hist,
        has_bias,
        has_down_scale,
        has_gu_aux,
        has_dn_aux,
        has_res,
        emit_tape,
        router_input_is_weight,
        has_tree);
    std::vector<Shape> out_shapes = emit_tape ? std::vector<Shape>{x.shape(), hs, x.shape()}
                                              : std::vector<Shape>{x.shape(), hs};
    std::vector<Dtype> out_dtypes = emit_tape ? std::vector<Dtype>{bfloat16, bfloat16, bfloat16}
                                              : std::vector<Dtype>{bfloat16, bfloat16};
    auto results = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::move(prim),
        std::move(inputs));
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_history = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    if (emit_tape) {
      *out_tape = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    }
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("inkling2_grouped_moe_fused", e.what());
    return false;
  }
#else
  (void)x_ptr; (void)router_logits_ptr; (void)router_bias_ptr; (void)down_outer_scale_ptr;
  (void)gu_w_ptr; (void)gu_s_ptr; (void)gu_aux_ptr; (void)dn_w_ptr; (void)dn_s_ptr; (void)dn_aux_ptr;
  (void)post_conv_w_ptr; (void)residual_ptr; (void)cu_seqlens_host; (void)cu_seqlens_len; (void)hists_ptr;
  (void)num_hists; (void)num_seqs; (void)packed_hist; (void)top_k; (void)route_scale;
  (void)gu_quant_mode; (void)dn_quant_mode; (void)interleaved_gate_up;
  (void)gate_softcap; (void)up_softcap; (void)round_bf16_before_situ; (void)emit_tape;
  (void)router_input_is_weight; (void)tree_rows_ptr;
  return false;
#endif
}

} // extern "C"
