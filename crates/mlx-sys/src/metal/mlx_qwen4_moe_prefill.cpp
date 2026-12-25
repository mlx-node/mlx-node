// AOT Unified MoE Prefill primitive (`Qwen4PrefillMoe`) for Qwen3.8-Flash-Next
// (`BM = 32`, Splash `moe_gguf.metal` + `gguf_staged_tile.h` design).
//
// Features:
//   - 100% GPU-resident 4-stage indirect pipeline (zero CPU sync):
//       1A. `qwen4_prefill_moe_route_group`  (O(R) counting sort, slot_table, LPT tiles)
//       1B. `qwen4_prefill_moe_gather`       (indirect coalesced gather + shared tail)
//       2.  `qwen4_prefill_moe_gu_*`         (2-SG Gate+Up, 8 KiB half stage, zero A stage,
//                                             simdgroup_barrier only, adaptive {<=2,8,16,32},
//                                             fused SwiGLU, unified routed + shared)
//       3.  `qwen4_prefill_moe_dn_*`         (2-SG BN=64 full-rate bfloat x half -> float NAX,
//                                             8 KiB stage, zero threadgroup_barriers, unified)
//       4.  `qwen4_prefill_moe_combine_*`    (exact 8-lane fold + inline shared sigmoid add)
//   - Universal Metal 3.2 `simdgroup_float8x8` fallback (`*_simd_any`) on non-NAX GPUs.
//   - Supports ALL UD-Q4_K_XL formats (Q4_K, Q5_K, affine Q5_1, affine Q8_0) PLUS Q6_K,
//     symmetric Q8_0, and MLX affine bits={4,5,8} x group_size={32,64} x {f16,bf16} scales,
//     separate or fused gate_up, optional slot_table, and optional unified shared expert.
//   - `/32` CB budget discounting on all expert weight buffers (zero `reason="size"` CB splits)
//     and a dedicated single-slab pooled Metal scratch buffer (zero per-layer MTLBuffer churn,
//     with `down_routed` aliased onto dead `grouped_x` to halve peak scratch VRAM).

#include "mlx_common.h"
#include "mlx_qwen4_precision.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include "metal/qwen4/qwen4_moe_prefill_abi.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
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

namespace mlx::core::qwen4_prefill_moe {

const std::vector<std::string>& kernel_names() {
  static const std::vector<std::string> names = {
      // Universal Metal 3.2+ infrastructure & fallback kernels (6)
      "qwen4_prefill_moe_route_group",
      "qwen4_prefill_moe_gather",
      "qwen4_prefill_moe_combine_f32",
      "qwen4_prefill_moe_combine_bf16",
      "qwen4_prefill_moe_gu_simd_any",
      "qwen4_prefill_moe_dn_simd_any",
      // Metal 4.0 NAX kernels (20: 10 BM=32 + 10 BM=64)
      "qwen4_prefill_moe_gu_nax_q4k",
      "qwen4_prefill_moe_gu_nax_q5k",
      "qwen4_prefill_moe_gu_nax_q6k",
      "qwen4_prefill_moe_gu_nax_any",
      "qwen4_prefill_moe_dn_nax_a5",
      "qwen4_prefill_moe_dn_nax_a8",
      "qwen4_prefill_moe_dn_nax_q4k",
      "qwen4_prefill_moe_dn_nax_q5k",
      "qwen4_prefill_moe_dn_nax_q6k",
      "qwen4_prefill_moe_dn_nax_any",
      "qwen4_prefill_moe_gu_nax_bm64_q4k",
      "qwen4_prefill_moe_gu_nax_bm64_q5k",
      "qwen4_prefill_moe_gu_nax_bm64_q6k",
      "qwen4_prefill_moe_gu_nax_bm64_any",
      "qwen4_prefill_moe_dn_nax_bm64_a5",
      "qwen4_prefill_moe_dn_nax_bm64_a8",
      "qwen4_prefill_moe_dn_nax_bm64_q4k",
      "qwen4_prefill_moe_dn_nax_bm64_q5k",
      "qwen4_prefill_moe_dn_nax_bm64_q6k",
      "qwen4_prefill_moe_dn_nax_bm64_any",
  };
  return names;
}

namespace {

// Index map into the Primitive's compact non-null input vector (`-1` = absent).
struct InputSlots {
  int x = -1;
  int route_indices = -1;
  int route_weights = -1;
  int slot_table = -1;
  int rg_w = -1;
  int rg_s = -1;
  int rg_b = -1;
  int ru_w = -1;
  int ru_s = -1;
  int ru_b = -1;
  int rd_w = -1;
  int rd_s = -1;
  int rd_b = -1;
  int sg_w = -1;
  int sg_s = -1;
  int sg_b = -1;
  int su_w = -1;
  int su_s = -1;
  int su_b = -1;
  int sd_w = -1;
  int sd_s = -1;
  int sd_b = -1;
  int shared_gate = -1;
  int sigmoid_table = -1;
};

#ifdef MLX_NODE_METAL_ENABLED

constexpr uint32_t kMaxPrefillRows = 4096u;
constexpr uint32_t kMaxTopK = 16u;
constexpr uint32_t kMaxPhysicalExperts = 512u;
constexpr uint32_t kQ4PfFlagBm64 = 1u << 8;  // Local flags in Q4PrefillMoeParams::flags
constexpr uint32_t kQ4PfFlagGuT64 = 1u << 9; // Routed gate/up are 3D OutLayout::Tiled64
constexpr uint32_t kQ4PfFlagDnT64 = 1u << 10; // Routed down is 3D OutLayout::Tiled64
constexpr size_t kSlabAlign = 256u;
// Persistent per-stream slab cap (256 MiB covers up to M=4096 on 35B ~170 MiB
// and M=2048 on Flash-Next with 0 per-layer allocations; larger one-off
// prefills use a per-call temporary slab so VRAM returns immediately on CB
// completion).
constexpr size_t kPersistentSlabCapBytes = size_t(256) << 20;

inline size_t align_up(size_t n, size_t align) {
  return (n + align - 1u) & ~(align - 1u);
}

struct ScratchLayout {
  size_t off_tiles = 0;
  size_t off_count = 0;
  size_t off_sorted_tok = 0;
  size_t off_tok_to_sorted = 0;
  size_t off_x_or_down = 0;   // grouped_x [(R + 64) * H] -> aliased as down_routed [R * H]
  size_t off_mid_routed = 0;  // mid_routed [(R + 32) * D_ff]
  size_t off_mid_shared = 0;  // mid_shared [(M + 32) * D_shexp]
  size_t off_down_shared = 0; // down_shared [M * H]
  size_t total_bytes = 0;
};

ScratchLayout compute_scratch_layout(const Q4PrefillMoeParams& p) {
  const size_t R = size_t(p.rows) * size_t(p.top_k);
  const bool has_shared = (p.flags & Q4_PF_FLAG_HAS_SHARED) != 0u;
  const size_t tile_bm = (p.flags & kQ4PfFlagBm64) != 0u ? 64u : 32u;

  ScratchLayout l{};
  size_t cur = 0;

  l.off_tiles = cur;
  cur = align_up(cur + size_t(p.max_tiles) * sizeof(Q4PrefillMoeTile), kSlabAlign);

  l.off_count = cur;
  cur = align_up(cur + sizeof(Q4PrefillMoeTileCount), kSlabAlign);

  l.off_sorted_tok = cur;
  cur = align_up(cur + std::max<size_t>(1u, R) * sizeof(uint32_t), kSlabAlign);

  l.off_tok_to_sorted = cur;
  cur = align_up(cur + std::max<size_t>(1u, R) * sizeof(uint32_t), kSlabAlign);

  l.off_x_or_down = cur;
  cur = align_up(cur + (R + 2u * tile_bm) * size_t(p.hidden) * sizeof(uint16_t), kSlabAlign);

  l.off_mid_routed = cur;
  cur = align_up(cur + (R + tile_bm) * size_t(p.intermediate) * sizeof(uint16_t), kSlabAlign);

  l.off_mid_shared = cur;
  const size_t mid_shared_bytes = has_shared
      ? (size_t(p.rows) + tile_bm) * size_t(p.shared_intermediate) * sizeof(uint16_t)
      : kSlabAlign;
  cur = align_up(cur + mid_shared_bytes, kSlabAlign);

  l.off_down_shared = cur;
  const size_t down_shared_bytes = has_shared
      ? size_t(p.rows) * size_t(p.hidden) * sizeof(uint16_t)
      : kSlabAlign;
  cur = align_up(cur + down_shared_bytes, kSlabAlign);

  l.total_bytes = cur;
  return l;
}

metal::CommandEncoder* find_stream_encoder(Stream stream) {
  auto& local = metal::get_command_encoders();
  auto it = local.find(stream.index);
  if (it != local.end()) {
    return &it->second;
  }
  auto& global = metal::get_global_command_encoders();
  it = global.find(stream.index);
  return it == global.end() ? nullptr : &it->second;
}

inline array zero_budget_alias(const array& arr) {
  array view(Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, Strides{1}, arr.flags(), /*data_size=*/0, /*offset=*/0);
  return view;
}

struct AcquiredScratchSlab {
  array slab;
  bool is_pooled;
};

// Dedicated single-slab Metal scratch pool (independent of decode's
// `splash_moe::persistent_workspace` so prefill never evicts or collides with
// decode `Qwen4GroupedMoe`'s workspace).
AcquiredScratchSlab acquire_scratch_slab(
    Stream stream,
    metal::CommandEncoder& enc,
    size_t need_bytes) {
  const size_t aligned_bytes = align_up(std::max<size_t>(need_bytes, kSlabAlign), kSlabAlign);
  auto alloc_slab = [](size_t bytes) -> array {
    // Store as uint64 (8B/elem) so MLX's element-based CB size budget stays 8x
    // leaner than uint8 when using a non-pooled temporary slab (> 256 MiB).
    array slab({static_cast<int>(bytes / sizeof(uint64_t))}, uint64, nullptr, {});
    slab.set_data(allocator::malloc(slab.nbytes()));
    return slab;
  };

  if (aligned_bytes > kPersistentSlabCapBytes) {
    array tmp = alloc_slab(aligned_bytes);
    enc.add_temporary(tmp);
    return AcquiredScratchSlab{std::move(tmp), false};
  }

  struct PoolEntry {
    size_t capacity_bytes;
    // Owns `{slab}` in `owner.inputs()` so `enc.retain_inputs(owner)` pins the
    // Metal buffer on MLX's unretained command buffer until completion without
    // calling `add_temporary` (which strips `all_inputs_`/`all_outputs_` in
    // `end_encoding()` and disables cross-CB `MTL::Fence` synchronization).
    array owner;
  };
  static thread_local std::map<Stream, PoolEntry> pool;

  // Reap entries for destroyed streams (already synchronized in encoder dtor).
  for (auto it = pool.begin(); it != pool.end();) {
    if (it->first == stream || find_stream_encoder(it->first) != nullptr) {
      ++it;
    } else {
      it = pool.erase(it);
    }
  }

  auto it = pool.find(stream);
  if (it != pool.end() && it->second.capacity_bytes >= aligned_bytes) {
    // Pin for the in-flight unretained CB while preserving cross-CB fences.
    enc.retain_inputs(it->second.owner);
    return AcquiredScratchSlab{it->second.owner.inputs()[0], true};
  }

  array fresh = alloc_slab(aligned_bytes);
  array owner(Shape{}, uint8, nullptr, std::vector<array>{fresh});
  enc.retain_inputs(owner);
  if (it != pool.end()) {
    // Prior dispatches on `enc` already pinned the previous slab via
    // `enc.retain_inputs(old_owner)`, so replacing the entry is safe.
    it->second.capacity_bytes = aligned_bytes;
    it->second.owner = std::move(owner);
  } else {
    pool.emplace(stream, PoolEntry{aligned_bytes, std::move(owner)});
  }
  return AcquiredScratchSlab{std::move(fresh), true};
}

// Tiny 16-byte dummy buffer for absent optional Metal slots (never read by shader,
// keeps every argument slot valid without aliasing/restoring real weight budgets).
const array& dummy_metal_buffer() {
  static const array buf = [] {
    uint32_t zeros[4] = {0u, 0u, 0u, 0u};
    array a(zeros, {4}, uint32);
    eval({a});
    return a;
  }();
  return buf;
}

enum class PrefillMoeKernel : uint8_t {
  RouteGroup = 0,
  Gather,
  CombineF32,
  CombineBf16,
  GuSimdAny,
  DnSimdAny,
  GuNaxQ4k,
  GuNaxQ5k,
  GuNaxQ6k,
  GuNaxAny,
  DnNaxA5,
  DnNaxA8,
  DnNaxQ4k,
  DnNaxQ5k,
  DnNaxQ6k,
  DnNaxAny,
  GuNaxBm64Q4k,
  GuNaxBm64Q5k,
  GuNaxBm64Q6k,
  GuNaxBm64Any,
  DnNaxBm64A5,
  DnNaxBm64A8,
  DnNaxBm64Q4k,
  DnNaxBm64Q5k,
  DnNaxBm64Q6k,
  DnNaxBm64Any,
  Count,
};

constexpr const char* prefill_moe_kernel_symbol(PrefillMoeKernel k) {
  switch (k) {
    case PrefillMoeKernel::RouteGroup: return "qwen4_prefill_moe_route_group";
    case PrefillMoeKernel::Gather: return "qwen4_prefill_moe_gather";
    case PrefillMoeKernel::CombineF32: return "qwen4_prefill_moe_combine_f32";
    case PrefillMoeKernel::CombineBf16: return "qwen4_prefill_moe_combine_bf16";
    case PrefillMoeKernel::GuSimdAny: return "qwen4_prefill_moe_gu_simd_any";
    case PrefillMoeKernel::DnSimdAny: return "qwen4_prefill_moe_dn_simd_any";
    case PrefillMoeKernel::GuNaxQ4k: return "qwen4_prefill_moe_gu_nax_q4k";
    case PrefillMoeKernel::GuNaxQ5k: return "qwen4_prefill_moe_gu_nax_q5k";
    case PrefillMoeKernel::GuNaxQ6k: return "qwen4_prefill_moe_gu_nax_q6k";
    case PrefillMoeKernel::GuNaxAny: return "qwen4_prefill_moe_gu_nax_any";
    case PrefillMoeKernel::DnNaxA5: return "qwen4_prefill_moe_dn_nax_a5";
    case PrefillMoeKernel::DnNaxA8: return "qwen4_prefill_moe_dn_nax_a8";
    case PrefillMoeKernel::DnNaxQ4k: return "qwen4_prefill_moe_dn_nax_q4k";
    case PrefillMoeKernel::DnNaxQ5k: return "qwen4_prefill_moe_dn_nax_q5k";
    case PrefillMoeKernel::DnNaxQ6k: return "qwen4_prefill_moe_dn_nax_q6k";
    case PrefillMoeKernel::DnNaxAny: return "qwen4_prefill_moe_dn_nax_any";
    case PrefillMoeKernel::GuNaxBm64Q4k: return "qwen4_prefill_moe_gu_nax_bm64_q4k";
    case PrefillMoeKernel::GuNaxBm64Q5k: return "qwen4_prefill_moe_gu_nax_bm64_q5k";
    case PrefillMoeKernel::GuNaxBm64Q6k: return "qwen4_prefill_moe_gu_nax_bm64_q6k";
    case PrefillMoeKernel::GuNaxBm64Any: return "qwen4_prefill_moe_gu_nax_bm64_any";
    case PrefillMoeKernel::DnNaxBm64A5: return "qwen4_prefill_moe_dn_nax_bm64_a5";
    case PrefillMoeKernel::DnNaxBm64A8: return "qwen4_prefill_moe_dn_nax_bm64_a8";
    case PrefillMoeKernel::DnNaxBm64Q4k: return "qwen4_prefill_moe_dn_nax_bm64_q4k";
    case PrefillMoeKernel::DnNaxBm64Q5k: return "qwen4_prefill_moe_dn_nax_bm64_q5k";
    case PrefillMoeKernel::DnNaxBm64Q6k: return "qwen4_prefill_moe_dn_nax_bm64_q6k";
    case PrefillMoeKernel::DnNaxBm64Any: return "qwen4_prefill_moe_dn_nax_bm64_any";
    case PrefillMoeKernel::Count: return "";
  }
  return "";
}

struct PrefillMoeCaps {
  bool nax_hw = false;
  bool nax_bm64 = false;
};

const PrefillMoeCaps& get_prefill_moe_caps(metal::Device& d) {
  thread_local const MTL::Library* cached_lib = nullptr;
  thread_local PrefillMoeCaps caps{};
  auto* lib = fast::paged::get_paged_attn_library(d);
  if (cached_lib == lib) {
    return caps;
  }
  caps = {};
  bool has_gu_nax = false;
  bool has_dn_nax = false;
  bool has_gu_bm64 = false;
  bool has_dn_bm64 = false;
  if (lib) {
    if (auto* names = lib->functionNames()) {
      for (NS::UInteger i = 0; i < names->count(); ++i) {
        auto* name = names->object<NS::String>(i);
        if (!name) continue;
        const char* s = name->utf8String();
        if (std::strcmp(s, "qwen4_prefill_moe_gu_nax_q4k") == 0) has_gu_nax = true;
        else if (std::strcmp(s, "qwen4_prefill_moe_dn_nax_a5") == 0) has_dn_nax = true;
        else if (std::strcmp(s, "qwen4_prefill_moe_gu_nax_bm64_q4k") == 0) has_gu_bm64 = true;
        else if (std::strcmp(s, "qwen4_prefill_moe_dn_nax_bm64_a5") == 0) has_dn_bm64 = true;
      }
    }
  }
  caps.nax_hw = metal::is_nax_available() &&
      d.get_architecture_gen() >= 17 && has_gu_nax && has_dn_nax;
  caps.nax_bm64 = has_gu_bm64 && has_dn_bm64;
  cached_lib = lib;
  return caps;
}

struct PrefillMoePipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  bool initialized = false;
};

const PrefillMoePipeEntry& get_cached_pipe(
    metal::Device& d,
    PrefillMoeKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(PrefillMoeKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<PrefillMoePipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto& entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    auto* pipe = fast::paged::get_prebuilt_kernel(
        d, "qwen4_prefill_moe", "prefill_moe", prefill_moe_kernel_symbol(k));
    entry.pipe = pipe;
    if (pipe) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
    }
    entry.initialized = true;
  }
  return entry;
}

bool select_bm64(
    metal::Device& d,
    const Q4PrefillMoeParams& p,
    uint32_t R,
    bool use_nax,
    int bm64_policy) {
  if (!use_nax || !get_prefill_moe_caps(d).nax_bm64) {
    return false;
  }
  if (bm64_policy == 0) {
    return false;
  }
  if (bm64_policy > 0) {
    return true;
  }
  // Enable 2-SG asynchronous BM=64 when average routes/expert >= 16
  // (e.g. M>=512 on E=256/K=8, M>=1024 on E=512/K=8, and M>=64 on E=8/K=2 test shapes).
  return (p.rows >= 64u) && (R >= p.physical_experts * 16u);
}

inline MTL::ComputePipelineState* require_pipe(
    metal::Device& d,
    PrefillMoeKernel k,
    uint32_t desired) {
  const auto& entry = get_cached_pipe(d, k);
  if (entry.max_tg_threads < desired) {
    throw std::runtime_error(
        std::string("Qwen4PrefillMoe: pipeline ") + prefill_moe_kernel_symbol(k) +
        " maxTotalThreadsPerThreadgroup (" + std::to_string(entry.max_tg_threads) +
        ") < required " + std::to_string(desired));
  }
  return entry.pipe;
}

// Persistent static expert weights do not need to consume CB size budget.
inline void bind_weight_budget(
    metal::CommandEncoder& enc,
    const array& weight,
    int slot) {
  enc.set_input_array(zero_budget_alias(weight), slot);
}

// 3D Tiled64 has w: [E*(N/64), K/32, 64*bits] and s: [E*(N/64), K/256, 1024],
// so w.shape(1) == 8 * s.shape(1), whereas 3D RowMajor [E, N, ...] has
// w.shape(1) == s.shape(1) == N (100% unambiguous for any N, K).
inline bool is_tiled64_triple(const array& w, const array& s) {
  return w.ndim() == 3 &&
      s.ndim() == 3 &&
      w.shape(0) == s.shape(0) &&
      s.shape(1) > 0 &&
      w.shape(1) == 8 * s.shape(1);
}

bool validate_weight_triple(
    const array& w,
    const array& s,
    const array* b,
    int64_t expected_rows,
    int64_t K,
    int32_t requested_fmt,
    uint32_t& out_fmt_word,
    bool allow_t64,
    bool& out_is_t64) {
  out_is_t64 = false;
  if (w.dtype() != uint32 || w.ndim() < 2 || w.ndim() > 3) {
    return false;
  }

  if (allow_t64 && is_tiled64_triple(w, s)) {
    if ((expected_rows % 64) != 0 || (K % 256) != 0 || !b ||
        b->ndim() != 3 || b->dtype() != float16) {
      return false;
    }
    const int64_t expected_tiles = expected_rows / 64;
    const int64_t ku = K / 32;
    const int64_t kb = K / 256;
    if (w.shape(0) != expected_tiles || w.shape(1) != ku ||
        w.shape(2) <= 0 || (w.shape(2) % 64) != 0) {
      return false;
    }
    const int64_t bits = w.shape(2) / 64;
    if (s.shape() != Shape{static_cast<int>(expected_tiles), static_cast<int>(kb), 64 * 16} ||
        (s.dtype() != uint8 && s.dtype() != int8) ||
        b->shape(0) != expected_tiles || b->shape(1) != kb) {
      return false;
    }
    uint32_t detected_fmt = Q4_PF_FMT_COUNT;
    if (bits == 4 && s.dtype() == uint8 && b->shape(2) == 64 * 2) {
      detected_fmt = Q4_PF_FMT_Q4K;
    } else if (bits == 5 && s.dtype() == uint8 && b->shape(2) == 64 * 2) {
      detected_fmt = Q4_PF_FMT_Q5K;
    } else if (bits == 6 && b->shape(2) == 64 * 1) {
      detected_fmt = Q4_PF_FMT_Q6K;
    } else {
      return false;
    }
    if (requested_fmt >= 0) {
      const uint32_t req = static_cast<uint32_t>(requested_fmt) & Q4_PF_FMT_MASK;
      if (req != detected_fmt) {
        return false;
      }
    }
    out_fmt_word = detected_fmt;
    out_is_t64 = true;
    return true;
  }

  const int64_t w_rows = (w.ndim() == 3) ? (int64_t(w.shape(0)) * w.shape(1)) : int64_t(w.shape(0));
  const int64_t w_cols = w.shape(-1);
  if (w_rows != expected_rows || w_cols <= 0 || (w_cols * 32) % K != 0) {
    return false;
  }
  const int64_t bits = (w_cols * 32) / K;
  if (bits != 4 && bits != 5 && bits != 6 && bits != 8) {
    return false;
  }

  if (s.ndim() != w.ndim()) {
    return false;
  }
  const int64_t s_rows = (s.ndim() == 3) ? (int64_t(s.shape(0)) * s.shape(1)) : int64_t(s.shape(0));
  const int64_t s_cols = s.shape(-1);
  if (s_rows != expected_rows || s_cols <= 0) {
    return false;
  }
  if (w.ndim() == 3 && (s.shape(0) != w.shape(0) || s.shape(1) != w.shape(1))) {
    return false;
  }

  uint32_t detected_fmt = Q4_PF_FMT_COUNT;
  bool scale_bf16 = false;

  if (s.dtype() == uint8 || s.dtype() == int8) {
    // K-quant family: Q4_K / Q5_K (uint8 scales), Q6_K (int8 scales, also
    // accepting raw uint8 bytes). All require K % 256 == 0 and float16 super-scales.
    if ((K % 256) != 0 || s_cols != K / 16 || !b || b->ndim() != w.ndim() ||
        b->dtype() != float16) {
      return false;
    }
    const int64_t b_rows =
        (b->ndim() == 3) ? (int64_t(b->shape(0)) * b->shape(1)) : int64_t(b->shape(0));
    const int64_t b_cols = b->shape(-1);
    if (b_rows != expected_rows) {
      return false;
    }
    if (w.ndim() == 3 && (b->shape(0) != w.shape(0) || b->shape(1) != w.shape(1))) {
      return false;
    }
    if (bits == 4 && s.dtype() == uint8 && b_cols == K / 128) {
      detected_fmt = Q4_PF_FMT_Q4K;
    } else if (bits == 5 && s.dtype() == uint8 && b_cols == K / 128) {
      detected_fmt = Q4_PF_FMT_Q5K;
    } else if (bits == 6 && b_cols == K / 256) {
      detected_fmt = Q4_PF_FMT_Q6K;
    } else {
      return false;
    }
  } else if (s.dtype() == float16 || s.dtype() == bfloat16) {
    scale_bf16 = (s.dtype() == bfloat16);
    if ((K % s_cols) != 0) {
      return false;
    }
    const int64_t gs = K / s_cols;
    if (gs != 32 && gs != 64) {
      return false;
    }
    if (!b) {
      if (bits == 8 && gs == 32) {
        detected_fmt = Q4_PF_FMT_Q8_0_SYM_G32;
      } else {
        return false;
      }
    } else {
      if (b->dtype() != s.dtype() || b->shape() != s.shape()) {
        return false;
      }
      if (gs == 32) {
        if (bits == 4) detected_fmt = Q4_PF_FMT_AFFINE_Q4_G32;
        else if (bits == 5) detected_fmt = Q4_PF_FMT_AFFINE_Q5_G32;
        else if (bits == 8) detected_fmt = Q4_PF_FMT_AFFINE_Q8_G32;
        else return false;
      } else {
        if (bits == 4) detected_fmt = Q4_PF_FMT_AFFINE_Q4_G64;
        else if (bits == 5) detected_fmt = Q4_PF_FMT_AFFINE_Q5_G64;
        else if (bits == 8) detected_fmt = Q4_PF_FMT_AFFINE_Q8_G64;
        else return false;
      }
    }
  } else {
    return false;
  }

  if (requested_fmt >= 0) {
    const uint32_t req = static_cast<uint32_t>(requested_fmt) & Q4_PF_FMT_MASK;
    if (req >= Q4_PF_FMT_COUNT) {
      return false;
    }
    // Allow explicit Q8_0_SYM_G32 even if caller also passed a dummy bias tensor.
    if (req == Q4_PF_FMT_Q8_0_SYM_G32 && detected_fmt == Q4_PF_FMT_AFFINE_Q8_G32) {
      detected_fmt = Q4_PF_FMT_Q8_0_SYM_G32;
    } else if (req != detected_fmt) {
      return false;
    }
  }

  out_fmt_word = detected_fmt | (scale_bf16 ? Q4_PF_FMT_BF16_SCALES : 0u);
  return true;
}

#endif // MLX_NODE_METAL_ENABLED

class Qwen4PrefillMoe final : public UnaryPrimitive {
 public:
  Qwen4PrefillMoe(
      Stream s,
      Q4PrefillMoeParams params,
      bool scores_f32,
      InputSlots slots)
      : UnaryPrimitive(s),
        p_(params),
        scores_f32_(scores_f32),
        slots_(slots),
        allow_nax_(!mlx::core::qwen4_precision::nax_disabled()),
        bm64_policy_(mlx::core::qwen4_precision::moe_bm64_policy()) {}

  DEFINE_NAME(Qwen4PrefillMoe)

  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const Qwen4PrefillMoe&>(other);
    return scores_f32_ == rhs.scores_f32_ &&
        allow_nax_ == rhs.allow_nax_ &&
        bm64_policy_ == rhs.bm64_policy_ &&
        std::memcmp(&p_, &rhs.p_, sizeof(p_)) == 0 &&
        std::memcmp(&slots_, &rhs.slots_, sizeof(slots_)) == 0;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[slots_.x].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4PrefillMoe requires a Metal device");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override;

 private:
  Q4PrefillMoeParams p_;
  bool scores_f32_;
  InputSlots slots_;
  bool allow_nax_;
  int bm64_policy_;
};

#ifdef MLX_NODE_METAL_ENABLED

void Qwen4PrefillMoe::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  // Normalize all inputs to 16-byte-aligned row-contiguous buffers BEFORE
  // binding any compute pipeline (copy_gpu can rebind the encoder's pipeline).
  std::vector<array> scratch;
  const auto& a = metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);

  Q4PrefillMoeParams p = p_;
  const array& x_arr = a[slots_.x];
  const uint32_t M = static_cast<uint32_t>(
      x_arr.ndim() == 3 ? x_arr.shape(1) : x_arr.shape(0));
  if (M < 1u || M > kMaxPrefillRows) {
    throw std::invalid_argument("Qwen4PrefillMoe: M out of supported [1, 4096] range");
  }
  p.rows = M;

  const uint32_t R = p.rows * p.top_k;
  const bool has_shared = (p.flags & Q4_PF_FLAG_HAS_SHARED) != 0u;
  const bool use_nax = allow_nax_ && get_prefill_moe_caps(d).nax_hw;
  const bool use_bm64 = select_bm64(d, p, R, use_nax, bm64_policy_);
  if (use_bm64) {
    p.flags |= kQ4PfFlagBm64;
  } else {
    p.flags &= ~kQ4PfFlagBm64;
  }
  const uint32_t tile_bm = use_bm64 ? 64u : 32u;
  const uint32_t shared_tiles = has_shared ? ((p.rows + tile_bm - 1u) / tile_bm) : 0u;
  const uint32_t max_routed_tiles = std::min(
      R, (R + tile_bm - 1u) / tile_bm + p.physical_experts - 1u);
  p.max_tiles = std::max(1u, max_routed_tiles + shared_tiles);
  p.shared_tail_base = R + tile_bm;

  const ScratchLayout layout = compute_scratch_layout(p);
  AcquiredScratchSlab acquired = acquire_scratch_slab(s, enc, layout.total_bytes);
  const array& slab = acquired.slab;
  array slab_bind = acquired.is_pooled ? zero_budget_alias(slab) : slab;
  const auto* slab_buf = static_cast<const MTL::Buffer*>(slab.buffer().ptr());
  const array& dummy = dummy_metal_buffer();

  out.set_data(allocator::malloc(out.nbytes()));

  auto bind_opt_weight = [&](int idx, int metal_slot) {
    if (idx >= 0) {
      bind_weight_budget(enc, a[idx], metal_slot);
    } else {
      enc.set_input_array(dummy, metal_slot);
    }
  };
  auto bind_opt_input = [&](int idx, int metal_slot) {
    if (idx >= 0) {
      enc.set_input_array(a[idx], metal_slot);
    } else {
      enc.set_input_array(dummy, metal_slot);
    }
  };

  // ---- Dispatch 1A: Route grouping + LPT tile table + indirect args ----
  {
    auto* pipe = require_pipe(d, PrefillMoeKernel::RouteGroup, 512u);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(a[slots_.route_indices], 0);
    bind_opt_input(slots_.slot_table, 1);
    enc.set_output_array(slab_bind, 2, static_cast<int64_t>(layout.off_tiles));
    enc.set_buffer(slab_buf, 3, static_cast<int64_t>(slab.offset() + layout.off_count));
    enc.set_buffer(slab_buf, 4, static_cast<int64_t>(slab.offset() + layout.off_sorted_tok));
    enc.set_buffer(slab_buf, 5, static_cast<int64_t>(slab.offset() + layout.off_tok_to_sorted));
    enc.set_bytes(p, 6);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(512, 1, 1));
  }

  // ---- Dispatch 1B: Indirect coalesced gather (routed rows + shared tail) ----
  {
    auto* pipe = require_pipe(d, PrefillMoeKernel::Gather, 256u);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(a[slots_.x], 0);
    enc.set_input_array(slab_bind, 1, static_cast<int64_t>(layout.off_sorted_tok));
    enc.set_buffer(slab_buf, 2, static_cast<int64_t>(slab.offset() + layout.off_count));
    enc.set_output_array(slab_bind, 3, static_cast<int64_t>(layout.off_x_or_down));
    enc.set_bytes(p, 4);
    enc.dispatch_threadgroups_indirect(
        slab_buf,
        slab.offset() + layout.off_count + offsetof(Q4PrefillMoeTileCount, gather_grid),
        MTL::Size(256, 1, 1));
  }

  const bool shared_is_a8_f16_gu =
      !has_shared || (p.shared_gu_fmt == Q4_PF_FMT_AFFINE_Q8_G32);
  const bool shared_is_a8_f16_dn =
      !has_shared || (p.shared_dn_fmt == Q4_PF_FMT_AFFINE_Q8_G32);
  const uint32_t expert_tg_threads = 64u;

  // ---- Dispatch 2: Indirect Unified Gate/Up + SwiGLU ----
  {
    PrefillMoeKernel gu_k = PrefillMoeKernel::GuSimdAny;
    if (use_nax) {
      if (p.routed_gu_fmt == Q4_PF_FMT_Q4K && shared_is_a8_f16_gu) {
        gu_k = use_bm64 ? PrefillMoeKernel::GuNaxBm64Q4k : PrefillMoeKernel::GuNaxQ4k;
      } else if (p.routed_gu_fmt == Q4_PF_FMT_Q5K && shared_is_a8_f16_gu) {
        gu_k = use_bm64 ? PrefillMoeKernel::GuNaxBm64Q5k : PrefillMoeKernel::GuNaxQ5k;
      } else if (p.routed_gu_fmt == Q4_PF_FMT_Q6K && shared_is_a8_f16_gu) {
        gu_k = use_bm64 ? PrefillMoeKernel::GuNaxBm64Q6k : PrefillMoeKernel::GuNaxQ6k;
      } else {
        gu_k = use_bm64 ? PrefillMoeKernel::GuNaxBm64Any : PrefillMoeKernel::GuNaxAny;
      }
    }
    auto* pipe = require_pipe(d, gu_k, expert_tg_threads);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(a[slots_.x], 0);
    enc.set_input_array(slab_bind, 1, static_cast<int64_t>(layout.off_x_or_down));
    enc.set_input_array(zero_budget_alias(a[slots_.sigmoid_table]), 2);
    enc.set_buffer(slab_buf, 3, static_cast<int64_t>(slab.offset() + layout.off_tiles));
    enc.set_buffer(slab_buf, 4, static_cast<int64_t>(slab.offset() + layout.off_count));
    bind_opt_weight(slots_.rg_w, 5);
    bind_opt_weight(slots_.rg_s, 6);
    bind_opt_weight(slots_.rg_b, 7);
    bind_opt_weight(slots_.ru_w, 8);
    bind_opt_weight(slots_.ru_s, 9);
    bind_opt_weight(slots_.ru_b, 10);
    bind_opt_weight(slots_.sg_w, 11);
    bind_opt_weight(slots_.sg_s, 12);
    bind_opt_weight(slots_.sg_b, 13);
    bind_opt_weight(slots_.su_w, 14);
    bind_opt_weight(slots_.su_s, 15);
    bind_opt_weight(slots_.su_b, 16);
    enc.set_output_array(slab_bind, 17, static_cast<int64_t>(layout.off_mid_routed));
    enc.set_buffer(slab_buf, 18, static_cast<int64_t>(slab.offset() + layout.off_mid_shared));
    enc.set_bytes(p, 19);
    enc.dispatch_threadgroups_indirect(
        slab_buf,
        slab.offset() + layout.off_count + offsetof(Q4PrefillMoeTileCount, gu_grid),
        MTL::Size(expert_tg_threads, 1, 1));
  }

  // ---- Dispatch 3: Indirect Unified Down (aliases down_routed onto dead grouped_x) ----
  {
    PrefillMoeKernel dn_k = PrefillMoeKernel::DnSimdAny;
    if (use_nax) {
      if (p.routed_dn_fmt == Q4_PF_FMT_AFFINE_Q5_G32 && shared_is_a8_f16_dn) {
        dn_k = use_bm64 ? PrefillMoeKernel::DnNaxBm64A5 : PrefillMoeKernel::DnNaxA5;
      } else if (p.routed_dn_fmt == Q4_PF_FMT_AFFINE_Q8_G32 && shared_is_a8_f16_dn) {
        dn_k = use_bm64 ? PrefillMoeKernel::DnNaxBm64A8 : PrefillMoeKernel::DnNaxA8;
      } else if (p.routed_dn_fmt == Q4_PF_FMT_Q4K && shared_is_a8_f16_dn) {
        dn_k = use_bm64 ? PrefillMoeKernel::DnNaxBm64Q4k : PrefillMoeKernel::DnNaxQ4k;
      } else if (p.routed_dn_fmt == Q4_PF_FMT_Q5K && shared_is_a8_f16_dn) {
        dn_k = use_bm64 ? PrefillMoeKernel::DnNaxBm64Q5k : PrefillMoeKernel::DnNaxQ5k;
      } else if (p.routed_dn_fmt == Q4_PF_FMT_Q6K && shared_is_a8_f16_dn) {
        dn_k = use_bm64 ? PrefillMoeKernel::DnNaxBm64Q6k : PrefillMoeKernel::DnNaxQ6k;
      } else {
        dn_k = use_bm64 ? PrefillMoeKernel::DnNaxBm64Any : PrefillMoeKernel::DnNaxAny;
      }
    }
    auto* pipe = require_pipe(d, dn_k, expert_tg_threads);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(slab_bind, 0, static_cast<int64_t>(layout.off_mid_routed));
    enc.set_buffer(slab_buf, 1, static_cast<int64_t>(slab.offset() + layout.off_mid_shared));
    enc.set_buffer(slab_buf, 2, static_cast<int64_t>(slab.offset() + layout.off_tiles));
    enc.set_buffer(slab_buf, 3, static_cast<int64_t>(slab.offset() + layout.off_count));
    bind_opt_weight(slots_.rd_w, 4);
    bind_opt_weight(slots_.rd_s, 5);
    bind_opt_weight(slots_.rd_b, 6);
    bind_opt_weight(slots_.sd_w, 7);
    bind_opt_weight(slots_.sd_s, 8);
    bind_opt_weight(slots_.sd_b, 9);
    enc.set_output_array(slab_bind, 10, static_cast<int64_t>(layout.off_x_or_down));
    enc.set_buffer(slab_buf, 11, static_cast<int64_t>(slab.offset() + layout.off_down_shared));
    enc.set_bytes(p, 12);
    enc.dispatch_threadgroups_indirect(
        slab_buf,
        slab.offset() + layout.off_count + offsetof(Q4PrefillMoeTileCount, dn_grid),
        MTL::Size(expert_tg_threads, 1, 1));
  }

  // ---- Dispatch 4: Vectorized bfloat4 8-lane weighted combine + inline shared sigmoid add ----
  {
    const PrefillMoeKernel comb_k =
        scores_f32_ ? PrefillMoeKernel::CombineF32 : PrefillMoeKernel::CombineBf16;
    auto* pipe = require_pipe(d, comb_k, 256u);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(slab_bind, 0, static_cast<int64_t>(layout.off_x_or_down));
    enc.set_buffer(slab_buf, 1, static_cast<int64_t>(slab.offset() + layout.off_down_shared));
    enc.set_buffer(slab_buf, 2, static_cast<int64_t>(slab.offset() + layout.off_tok_to_sorted));
    enc.set_input_array(a[slots_.route_weights], 3);
    bind_opt_input(slots_.shared_gate, 4);
    enc.set_input_array(zero_budget_alias(a[slots_.sigmoid_table]), 5);
    enc.set_output_array(out, 6);
    enc.set_bytes(p, 7);
    enc.dispatch_threadgroups(
        MTL::Size(p.rows, (p.hidden + 1023u) / 1024u, 1u),
        MTL::Size(256u, 1u, 1u));
  }
}

#else
void Qwen4PrefillMoe::eval_gpu(const std::vector<array>&, array&) {
  throw std::runtime_error("Qwen4PrefillMoe requires a Metal device");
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

} // namespace mlx::core::qwen4_prefill_moe

// C FFI entry point for AOT Unified MoE Prefill (`Qwen4PrefillMoe`).
//
// `inputs` has 23 slots (nullable optional slots marked with `?`):
//   0:  x                  BF16 [1, M, H] or [M, H]
//   1:  route_indices      U32 or I32 [1, M, K_top] / [M, K_top] / [M * K_top]
//   2:  route_weights      F32 or BF16 [1, M*K_top, 1] / [1, M, K_top] / [M, K_top] / [M*K_top]
//   3:  slot_table?        I32 [num_logical_experts] (null -> identity 0..num_experts-1)
//   4:  rg_w               U32 routed gate (or fused gate_up when ru_w == null)
//   5:  rg_s               routed gate scales
//   6:  rg_b?              routed gate biases (null only for Q8_0_SYM)
//   7:  ru_w?              U32 routed up (null -> fused gate_up in rg_*)
//   8:  ru_s?              routed up scales (null iff ru_w == null)
//   9:  ru_b?              routed up biases (null iff ru_w == null or Q8_0_SYM)
//  10:  rd_w               U32 routed down
//  11:  rd_s               routed down scales
//  12:  rd_b?              routed down biases (null only for Q8_0_SYM)
//  13:  sg_w?              U32 shared gate (or fused shared gate_up; null -> routed-only)
//  14:  sg_s?              shared gate scales
//  15:  sg_b?              shared gate biases
//  16:  su_w?              U32 shared up (null -> fused shared gate_up or routed-only)
//  17:  su_s?              shared up scales
//  18:  su_b?              shared up biases
//  19:  sd_w?              U32 shared down (required iff sg_w != null)
//  20:  sd_s?              shared down scales
//  21:  sd_b?              shared down biases
//  22:  shared_gate_logit? BF16 or F32 [1, M, 1] / [M, 1] / [M] (null -> ungated shared)
//
// Format arguments accept Q4_PF_FMT_* (0..9) or -1 for automatic format detection
// from weight/scale/bias shapes and dtypes.
extern "C" mlx_array* mlx_qwen4_prefill_moe_fused(
    mlx_array* const* inputs,
    size_t count,
    int32_t num_experts,
    int32_t top_k,
    int32_t routed_gu_fmt,
    int32_t routed_dn_fmt,
    int32_t shared_gu_fmt,
    int32_t shared_dn_fmt) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_prefill_moe;

    if (!inputs || count != 23 || !available()) {
      return nullptr;
    }
    if (num_experts < 1 ||
        static_cast<uint32_t>(num_experts) > kMaxPhysicalExperts ||
        top_k < 1 || static_cast<uint32_t>(top_k) > kMaxTopK) {
      return nullptr;
    }

    auto as_ptr = [&](size_t idx) -> const array* {
      return inputs[idx] ? reinterpret_cast<const array*>(inputs[idx]) : nullptr;
    };

    const array* x = as_ptr(0);
    const array* route_indices = as_ptr(1);
    const array* route_weights = as_ptr(2);
    const array* slot_table = as_ptr(3);
    const array* rg_w = as_ptr(4);
    const array* rg_s = as_ptr(5);
    const array* rg_b = as_ptr(6);
    const array* ru_w = as_ptr(7);
    const array* ru_s = as_ptr(8);
    const array* ru_b = as_ptr(9);
    const array* rd_w = as_ptr(10);
    const array* rd_s = as_ptr(11);
    const array* rd_b = as_ptr(12);
    const array* sg_w = as_ptr(13);
    const array* sg_s = as_ptr(14);
    const array* sg_b = as_ptr(15);
    const array* su_w = as_ptr(16);
    const array* su_s = as_ptr(17);
    const array* su_b = as_ptr(18);
    const array* sd_w = as_ptr(19);
    const array* sd_s = as_ptr(20);
    const array* sd_b = as_ptr(21);
    const array* shared_gate = as_ptr(22);

    if (!x || !route_indices || !route_weights || !rg_w || !rg_s || !rd_w || !rd_s) {
      return nullptr;
    }

    // Validate activation tensor x: BF16 [M, H] or [1, M, H].
    if (x->dtype() != bfloat16 ||
        !(x->ndim() == 2 || (x->ndim() == 3 && x->shape(0) == 1))) {
      return nullptr;
    }
    const int64_t M = (x->ndim() == 3) ? x->shape(1) : x->shape(0);
    const int64_t H = x->shape(-1);
    if (M < 1 || M > static_cast<int64_t>(kMaxPrefillRows) || H < 32 || (H % 32) != 0) {
      return nullptr;
    }

    const size_t R = static_cast<size_t>(M) * static_cast<size_t>(top_k);
    if ((route_indices->dtype() != uint32 && route_indices->dtype() != int32) ||
        route_indices->size() != R) {
      return nullptr;
    }
    if ((route_weights->dtype() != float32 && route_weights->dtype() != bfloat16) ||
        route_weights->size() != R) {
      return nullptr;
    }

    uint32_t logical_experts = static_cast<uint32_t>(num_experts);
    if (slot_table) {
      if (slot_table->ndim() != 1 || slot_table->dtype() != int32 ||
          slot_table->shape(0) < 1 || slot_table->shape(0) > 65536) {
        return nullptr;
      }
      logical_experts = static_cast<uint32_t>(slot_table->shape(0));
    }

    // Infer routed intermediate D_ff (separate vs fused gate_up, RowMajor vs Tiled64).
    const bool routed_fused_gu = (ru_w == nullptr);
    if (routed_fused_gu && (ru_s != nullptr || ru_b != nullptr)) {
      return nullptr;
    }
    if (!routed_fused_gu && !ru_s) {
      return nullptr;
    }
    if (rg_w->ndim() < 2 || rg_w->ndim() > 3) {
      return nullptr;
    }
    int64_t D_ff = 0;
    const bool rg_looks_t64 = is_tiled64_triple(*rg_w, *rg_s);
    if (rg_looks_t64) {
      if ((rg_w->shape(0) % num_experts) != 0) {
        return nullptr;
      }
      const int64_t rows_per_e = (rg_w->shape(0) / num_experts) * 64;
      if (routed_fused_gu) {
        if ((rows_per_e % 2) != 0) return nullptr;
        D_ff = rows_per_e / 2;
      } else {
        D_ff = rows_per_e;
      }
      // Every expert's gate & up halves must align on a 64-row Tiled64 boundary.
      if ((D_ff % 64) != 0) {
        return nullptr;
      }
    } else if (rg_w->ndim() == 3) {
      if (rg_w->shape(0) != num_experts) {
        return nullptr;
      }
      if (routed_fused_gu) {
        if ((rg_w->shape(1) % 2) != 0) return nullptr;
        D_ff = rg_w->shape(1) / 2;
      } else {
        D_ff = rg_w->shape(1);
      }
    } else {
      const int64_t denom = routed_fused_gu ? (2 * int64_t(num_experts)) : int64_t(num_experts);
      if ((rg_w->shape(0) % denom) != 0) {
        return nullptr;
      }
      D_ff = rg_w->shape(0) / denom;
    }
    if (D_ff < 32 || (D_ff % 32) != 0) {
      return nullptr;
    }

    // Validate routed gate/up/down formats & shapes (independently supporting Tiled64).
    uint32_t resolved_r_gu_fmt = 0u;
    bool routed_gu_t64 = false;
    const int64_t rg_expected_rows =
        int64_t(num_experts) * (routed_fused_gu ? (2 * D_ff) : D_ff);
    if (!validate_weight_triple(
            *rg_w, *rg_s, rg_b, rg_expected_rows, H, routed_gu_fmt,
            resolved_r_gu_fmt, /*allow_t64=*/true, routed_gu_t64)) {
      return nullptr;
    }
    if (!routed_fused_gu) {
      uint32_t resolved_ru_fmt = 0u;
      bool routed_ru_t64 = false;
      if (!validate_weight_triple(
              *ru_w, *ru_s, ru_b, int64_t(num_experts) * D_ff, H,
              routed_gu_fmt, resolved_ru_fmt, /*allow_t64=*/true, routed_ru_t64) ||
          resolved_ru_fmt != resolved_r_gu_fmt ||
          routed_ru_t64 != routed_gu_t64) {
        return nullptr;
      }
    }

    uint32_t resolved_r_dn_fmt = 0u;
    bool routed_dn_t64 = false;
    if (!validate_weight_triple(
            *rd_w, *rd_s, rd_b, int64_t(num_experts) * H, D_ff,
            routed_dn_fmt, resolved_r_dn_fmt, /*allow_t64=*/true, routed_dn_t64) ||
        (routed_dn_t64 && (H % 64) != 0)) {
      return nullptr;
    }

    // Optional unified shared expert validation (always 2D RowMajor).
    const bool has_shared = (sg_w != nullptr);
    bool shared_fused_gu = false;
    int64_t D_shexp = 0;
    uint32_t resolved_s_gu_fmt = 0u;
    uint32_t resolved_s_dn_fmt = 0u;
    bool has_shared_gate = false;
    bool shared_gate_f32 = false;

    if (has_shared) {
      if (!sg_s || !sd_w || !sd_s || sg_w->ndim() != 2 || sd_w->ndim() != 2) {
        return nullptr;
      }
      shared_fused_gu = (su_w == nullptr);
      if (shared_fused_gu && (su_s != nullptr || su_b != nullptr)) {
        return nullptr;
      }
      if (!shared_fused_gu && !su_s) {
        return nullptr;
      }
      if (shared_fused_gu) {
        if ((sg_w->shape(0) % 2) != 0) return nullptr;
        D_shexp = sg_w->shape(0) / 2;
      } else {
        D_shexp = sg_w->shape(0);
      }
      if (D_shexp < 32 || (D_shexp % 32) != 0) {
        return nullptr;
      }
      const int64_t sg_expected_rows = shared_fused_gu ? (2 * D_shexp) : D_shexp;
      bool unused_t64 = false;
      if (!validate_weight_triple(
              *sg_w, *sg_s, sg_b, sg_expected_rows, H, shared_gu_fmt,
              resolved_s_gu_fmt, /*allow_t64=*/false, unused_t64)) {
        return nullptr;
      }
      if (!shared_fused_gu) {
        uint32_t resolved_su_fmt = 0u;
        if (!validate_weight_triple(
                *su_w, *su_s, su_b, D_shexp, H, shared_gu_fmt,
                resolved_su_fmt, /*allow_t64=*/false, unused_t64) ||
            resolved_su_fmt != resolved_s_gu_fmt) {
          return nullptr;
        }
      }
      if (!validate_weight_triple(
              *sd_w, *sd_s, sd_b, H, D_shexp, shared_dn_fmt,
              resolved_s_dn_fmt, /*allow_t64=*/false, unused_t64)) {
        return nullptr;
      }
      if (shared_gate) {
        if ((shared_gate->dtype() != bfloat16 && shared_gate->dtype() != float32) ||
            shared_gate->size() != static_cast<size_t>(M)) {
          return nullptr;
        }
        has_shared_gate = true;
        shared_gate_f32 = (shared_gate->dtype() == float32);
      }
    } else if (sg_s || sg_b || su_w || su_s || su_b || sd_w || sd_s || sd_b || shared_gate) {
      return nullptr;
    }

    uint32_t flags = Q4_PF_FLAG_ALLOW_COL_TILES | Q4_PF_FLAG_LPT_ORDER;
    if (has_shared) flags |= Q4_PF_FLAG_HAS_SHARED;
    if (has_shared_gate) flags |= Q4_PF_FLAG_HAS_SHARED_GATE;
    if (shared_gate_f32) flags |= Q4_PF_FLAG_SHARED_GATE_F32;
    if (slot_table) flags |= Q4_PF_FLAG_HAS_SLOT_TABLE;
    if (routed_fused_gu) flags |= Q4_PF_FLAG_ROUTED_FUSED_GU;
    if (shared_fused_gu) flags |= Q4_PF_FLAG_SHARED_FUSED_GU;
    if (routed_gu_t64) flags |= kQ4PfFlagGuT64;
    if (routed_dn_t64) flags |= kQ4PfFlagDnT64;

    Q4PrefillMoeParams p{};
    p.rows = static_cast<uint32_t>(M);
    p.hidden = static_cast<uint32_t>(H);
    p.intermediate = static_cast<uint32_t>(D_ff);
    p.shared_intermediate = static_cast<uint32_t>(D_shexp);
    p.physical_experts = static_cast<uint32_t>(num_experts);
    p.logical_experts = logical_experts;
    p.top_k = static_cast<uint32_t>(top_k);
    const uint32_t shared_tiles = has_shared ? ((p.rows + 31u) / 32u) : 0u;
    const uint32_t max_routed_tiles = std::min(
        static_cast<uint32_t>(R),
        (static_cast<uint32_t>(R) + 31u) / 32u + p.physical_experts - 1u);
    p.max_tiles = std::max(1u, max_routed_tiles + shared_tiles);
    p.routed_gu_fmt = resolved_r_gu_fmt;
    p.routed_dn_fmt = resolved_r_dn_fmt;
    p.shared_gu_fmt = resolved_s_gu_fmt;
    p.shared_dn_fmt = resolved_s_dn_fmt;
    const uint32_t max_inter = std::max(p.intermediate, p.shared_intermediate);
    p.gu_col_tiles = (max_inter + 31u) / 32u;
    p.dn_col_tiles = (p.hidden + 63u) / 64u;
    p.shared_tail_base = static_cast<uint32_t>(R) + 32u;
    p.flags = flags;

    std::vector<array> packed;
    packed.reserve(24);
    auto push = [&](const array* arr) -> int {
      if (!arr) return -1;
      int idx = static_cast<int>(packed.size());
      packed.push_back(*arr);
      return idx;
    };

    InputSlots slots{};
    slots.x = push(x);
    slots.route_indices = push(route_indices);
    slots.route_weights = push(route_weights);
    slots.slot_table = push(slot_table);
    slots.rg_w = push(rg_w);
    slots.rg_s = push(rg_s);
    slots.rg_b = (resolved_r_gu_fmt & Q4_PF_FMT_MASK) == Q4_PF_FMT_Q8_0_SYM_G32 ? -1 : push(rg_b);
    slots.ru_w = push(ru_w);
    slots.ru_s = push(ru_s);
    slots.ru_b = (resolved_r_gu_fmt & Q4_PF_FMT_MASK) == Q4_PF_FMT_Q8_0_SYM_G32 ? -1 : push(ru_b);
    slots.rd_w = push(rd_w);
    slots.rd_s = push(rd_s);
    slots.rd_b = (resolved_r_dn_fmt & Q4_PF_FMT_MASK) == Q4_PF_FMT_Q8_0_SYM_G32 ? -1 : push(rd_b);
    slots.sg_w = push(sg_w);
    slots.sg_s = push(sg_s);
    slots.sg_b = (resolved_s_gu_fmt & Q4_PF_FMT_MASK) == Q4_PF_FMT_Q8_0_SYM_G32 ? -1 : push(sg_b);
    slots.su_w = push(su_w);
    slots.su_s = push(su_s);
    slots.su_b = (resolved_s_gu_fmt & Q4_PF_FMT_MASK) == Q4_PF_FMT_Q8_0_SYM_G32 ? -1 : push(su_b);
    slots.sd_w = push(sd_w);
    slots.sd_s = push(sd_s);
    slots.sd_b = (resolved_s_dn_fmt & Q4_PF_FMT_MASK) == Q4_PF_FMT_Q8_0_SYM_G32 ? -1 : push(sd_b);
    slots.shared_gate = push(shared_gate);
    slots.sigmoid_table = static_cast<int>(packed.size());
    packed.push_back(mlx_node_internal::qwen4_native_bf16_sigmoid_table());

    const bool scores_f32 = (route_weights->dtype() == float32);
    array result(
        x->shape(),
        bfloat16,
        std::make_shared<Qwen4PrefillMoe>(
            to_stream(Device::gpu), p, scores_f32, slots),
        std::move(packed));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "Qwen4 prefill MoE: " << e.what() << std::endl;
  }
#else
  (void)inputs;
  (void)count;
  (void)num_experts;
  (void)top_k;
  (void)routed_gu_fmt;
  (void)routed_dn_fmt;
  (void)shared_gu_fmt;
  (void)shared_dn_fmt;
#endif
  return nullptr;
}
