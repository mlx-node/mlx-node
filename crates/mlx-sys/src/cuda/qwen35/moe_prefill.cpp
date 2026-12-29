#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx_cuda_ops.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx::core::qwen35_moe {
namespace {

constexpr int kFmtQ4K = 0;
constexpr int kFmtQ5K = 1;
constexpr int kFmtQ6K = 2;
constexpr int kFmtNVFP4 = 32;
constexpr int kFmtMxfp8 = 33;
constexpr int kFmtBf16 = 34;

constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kFewMaxRows = 16;
constexpr int kFewMaxRowsGrouped = 32;
constexpr size_t kIdleResidentBytes = 32ULL << 20;

static const char qwen35_moe_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen35_moe_prefill.cu.inc"
    ;

static const char qwen35_moe_ext_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen35/moe_ext.cu.inc"
    ;

inline bool is_kquant_fmt(int fmt) {
  return fmt == kFmtQ4K || fmt == kFmtQ5K || fmt == kFmtQ6K;
}

inline bool is_supported_fmt(int fmt) {
  return is_kquant_fmt(fmt) || fmt == kFmtNVFP4 || fmt == kFmtMxfp8 ||
      fmt == kFmtBf16;
}

inline bool is_gu_fmt_pair_compatible(int g_fmt, int u_fmt) {
  if (is_kquant_fmt(g_fmt) && is_kquant_fmt(u_fmt)) return true;
  return g_fmt == u_fmt;
}

inline array alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

inline int combine_block_x(int H) {
  const int h8 = H >> 3;
  if (h8 <= 32) return 32;
  if (h8 >= 256) return 256;
  return (h8 + 31) & ~31;
}

inline void ensure_smem_carveout(CUfunction fn, int carveout_pct) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> configured;
  std::lock_guard<std::mutex> lock(mu);
  auto it = configured.find(fn);
  if (it != configured.end() && it->second == carveout_pct) {
    return;
  }
  cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  configured[fn] = carveout_pct;
}

inline int moe_device_sm_count(int cuda_dev) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(cuda_dev); it != cache.end()) {
    return it->second;
  }
  int sm = 0;
  if (cuDeviceGetAttribute(
          &sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cuda_dev) !=
          CUDA_SUCCESS ||
      sm <= 0) {
    sm = 48;
  }
  cache[cuda_dev] = sm;
  return sm;
}

inline uint32_t moe_persistent_grid(
    CUfunction fn, int cuda_dev, int max_units, int threads) {
  if (max_units <= 0) return 0;
  int bpsm = 0;
  {
    static std::mutex mu;
    static std::unordered_map<CUfunction, int> occ_cache;
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = occ_cache.find(fn); it != occ_cache.end()) {
      bpsm = it->second;
    } else {
      if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, fn, threads, 0) !=
              CUDA_SUCCESS ||
          bpsm <= 0) {
        bpsm = 2;
      }
      occ_cache[fn] = bpsm;
    }
  }
  const int sm = moe_device_sm_count(cuda_dev);
  return static_cast<uint32_t>(std::min(max_units, std::max(1, sm * bpsm)));
}

// Persistent per-(device, stream) workspace for M <= 16 (decode / verify).
// Keeps decode/verify workspaces (<= 32 MiB) resident across token syncs for
// zero malloc/free churn and CUDA Graph pointer stability; oversized workspaces
// (> 32 MiB) are returned to MLX's cache once the stream goes idle.
struct Qwen35MoeFewWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  int cap_m = 0;
  int cap_p = 0;
  int cap_e = 0;
  int cap_h = 0;
  int cap_i = 0;
  std::optional<array> expert_ids;
  std::optional<array> expert_weights;
  std::optional<array> mid;
  // On-demand buffers
  std::optional<array> router_logits_f32;
  std::optional<array> down_out;
  // On-demand K-quant activation quant buffers
  std::optional<array> xq;
  std::optional<array> x_scales;
  std::optional<array> x_qsums;
  std::optional<array> mid_q;
  std::optional<array> mid_scales;
  std::optional<array> mid_qsums;
  // On-demand M = 2..16 unique-expert grouping planner buffers
  std::optional<array> unique_experts;
  std::optional<array> bucket_offsets;
  std::optional<array> pair_indices;
  std::optional<array> pair_tokens;
  std::optional<array> num_unique;

  static size_t opt_bytes(const std::optional<array>& a) {
    return a ? a->nbytes() : 0;
  }

  size_t total_bytes_locked() const {
    return opt_bytes(expert_ids) + opt_bytes(expert_weights) + opt_bytes(mid) +
        opt_bytes(router_logits_f32) + opt_bytes(down_out) +
        opt_bytes(xq) + opt_bytes(x_scales) + opt_bytes(x_qsums) +
        opt_bytes(mid_q) + opt_bytes(mid_scales) + opt_bytes(mid_qsums) +
        opt_bytes(unique_experts) + opt_bytes(bucket_offsets) +
        opt_bytes(pair_indices) + opt_bytes(pair_tokens) +
        opt_bytes(num_unique);
  }

  void reset_locked() {
    expert_ids.reset();
    expert_weights.reset();
    mid.reset();
    router_logits_f32.reset();
    down_out.reset();
    xq.reset();
    x_scales.reset();
    x_qsums.reset();
    mid_q.reset();
    mid_scales.reset();
    mid_qsums.reset();
    unique_experts.reset();
    bucket_offsets.reset();
    pair_indices.reset();
    pair_tokens.reset();
    num_unique.reset();
    cap_m = 0;
    cap_p = 0;
    cap_e = 0;
    cap_h = 0;
    cap_i = 0;
  }

  void ensure_locked(
      int M, int P, int E, int H, int I,
      bool need_rlogits, bool need_down_out,
      bool need_kq_x, bool need_kq_mid, bool need_plan,
      cu::CommandEncoder& encoder) {
    const bool grow = (M > cap_m || P > cap_p || H > cap_h || I > cap_i ||
                       ((need_rlogits || need_plan) && E > cap_e) ||
                       !expert_ids || !expert_weights || !mid);
    const bool alloc_rlogits = need_rlogits && (grow || !router_logits_f32);
    const bool alloc_down_out = need_down_out && (grow || !down_out);
    const bool alloc_kq_x =
        need_kq_x && (grow || !xq || !x_scales || !x_qsums);
    const bool alloc_kq_mid =
        need_kq_mid && (grow || !mid_q || !mid_scales || !mid_qsums);
    const bool alloc_plan =
        need_plan && (grow || !unique_experts || !bucket_offsets ||
                      !pair_indices || !pair_tokens || !num_unique);
    if (!grow && !alloc_rlogits && !alloc_down_out && !alloc_kq_x &&
        !alloc_kq_mid && !alloc_plan) {
      return;
    }

    const int bm = grow ? std::max(cap_m, std::max(kFewMaxRows, M)) : cap_m;
    const int bp = grow ? std::max(cap_p, std::max(128, P)) : cap_p;
    const int be = grow ? std::max(cap_e, E) : cap_e;
    const int bh = grow ? std::max(cap_h, H) : cap_h;
    const int bi = grow ? std::max(cap_i, I) : cap_i;

    // Allocate all replacement buffers into local temporaries first so any OOM
    // leaves the existing workspace intact.
    std::optional<array> next_expert_ids, next_expert_weights, next_mid;
    std::optional<array> next_router_logits_f32, next_down_out;
    std::optional<array> next_xq, next_x_scales, next_x_qsums;
    std::optional<array> next_mid_q, next_mid_scales, next_mid_qsums;
    std::optional<array> next_unique_experts, next_bucket_offsets;
    std::optional<array> next_pair_indices, next_pair_tokens, next_num_unique;

    if (grow) {
      next_expert_ids = alloc_persistent({bp}, int32, encoder);
      next_expert_weights = alloc_persistent({bp}, float32, encoder);
      next_mid = alloc_persistent({bp, bi}, bfloat16, encoder);
    }
    if (alloc_rlogits) {
      next_router_logits_f32 = alloc_persistent({bm, be}, float32, encoder);
    }
    if (alloc_down_out) {
      next_down_out = alloc_persistent({bp, bh}, bfloat16, encoder);
    }
    if (alloc_kq_x) {
      next_xq = alloc_persistent({bm, bh}, int8, encoder);
      next_x_scales = alloc_persistent({bm, bh / 256}, float32, encoder);
      next_x_qsums = alloc_persistent({bm, bh / 32}, int16, encoder);
    }
    if (alloc_kq_mid) {
      next_mid_q = alloc_persistent({bp, bi}, int8, encoder);
      next_mid_scales = alloc_persistent({bp, bi / 256}, float32, encoder);
      next_mid_qsums = alloc_persistent({bp, bi / 32}, int16, encoder);
    }
    if (alloc_plan) {
      next_unique_experts = alloc_persistent({be}, int32, encoder);
      next_bucket_offsets = alloc_persistent({be + 1}, int32, encoder);
      next_pair_indices = alloc_persistent({bp}, int32, encoder);
      next_pair_tokens = alloc_persistent({bp}, int32, encoder);
      next_num_unique = alloc_persistent({1}, int32, encoder);
    }

    // Atomically publish new buffers + capacities, then retire replaced ones
    // through encoder completion.
    std::optional<array> old_bufs[16];
    size_t n_old = 0;
    auto stage_retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow) {
      stage_retire(expert_ids);
      stage_retire(expert_weights);
      stage_retire(mid);
      stage_retire(router_logits_f32);
      stage_retire(down_out);
      stage_retire(xq);
      stage_retire(x_scales);
      stage_retire(x_qsums);
      stage_retire(mid_q);
      stage_retire(mid_scales);
      stage_retire(mid_qsums);
      stage_retire(unique_experts);
      stage_retire(bucket_offsets);
      stage_retire(pair_indices);
      stage_retire(pair_tokens);
      stage_retire(num_unique);

      expert_ids = std::move(next_expert_ids);
      expert_weights = std::move(next_expert_weights);
      mid = std::move(next_mid);
      cap_m = bm;
      cap_p = bp;
      cap_e = be;
      cap_h = bh;
      cap_i = bi;
    }
    if (alloc_rlogits) {
      stage_retire(router_logits_f32);
      router_logits_f32 = std::move(next_router_logits_f32);
    }
    if (alloc_down_out) {
      stage_retire(down_out);
      down_out = std::move(next_down_out);
    }
    if (alloc_kq_x) {
      stage_retire(xq);
      stage_retire(x_scales);
      stage_retire(x_qsums);
      xq = std::move(next_xq);
      x_scales = std::move(next_x_scales);
      x_qsums = std::move(next_x_qsums);
    }
    if (alloc_kq_mid) {
      stage_retire(mid_q);
      stage_retire(mid_scales);
      stage_retire(mid_qsums);
      mid_q = std::move(next_mid_q);
      mid_scales = std::move(next_mid_scales);
      mid_qsums = std::move(next_mid_qsums);
    }
    if (alloc_plan) {
      stage_retire(unique_experts);
      stage_retire(bucket_offsets);
      stage_retire(pair_indices);
      stage_retire(pair_tokens);
      stage_retire(num_unique);
      unique_experts = std::move(next_unique_experts);
      bucket_offsets = std::move(next_bucket_offsets);
      pair_indices = std::move(next_pair_indices);
      pair_tokens = std::move(next_pair_tokens);
      num_unique = std::move(next_num_unique);
    }
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }
};

inline Qwen35MoeFewWorkspace& get_few_workspace(int dev, int stream_idx) {
  static std::mutex map_mu;
  // Intentionally leaked so GPU buffers are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, Qwen35MoeFewWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen35MoeFewWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(map_mu);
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
  std::lock_guard<std::mutex> lk(map_mu);
  return map->try_emplace(key).first->second;
}

// Persistent bucketed per-(device, stream) workspace for M >= 17 (prefill).
// Keeps moderate prefill workspaces (<= 32 MiB) warm across turns, sheds
// oversized bursts (> 32 MiB) on stream idle, and releases everything on unload.
struct Qwen35MoePrefillWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  int cap_m = 0;
  int cap_p = 0;
  int cap_e = 0;
  int cap_tiles = 0;
  int cap_h = 0;
  int cap_i = 0;
  std::optional<array> expert_ids;
  std::optional<array> expert_weights;
  std::optional<array> sorted_pairs;
  std::optional<array> inv_perm;
  std::optional<array> tile_expert;
  std::optional<array> tile_begin;
  std::optional<array> tile_end;
  std::optional<array> num_tiles;
  std::optional<array> mid;
  std::optional<array> down_out;
  // On-demand buffers
  std::optional<array> router_logits_f32;
  // On-demand K-quant INT8 activation buffers
  std::optional<array> xq;
  std::optional<array> x_scales;
  std::optional<array> x_qsums;
  std::optional<array> mid_q;
  std::optional<array> mid_scales;
  std::optional<array> mid_qsums;
  // On-demand Blackwell NVFP4 activation buffers
  std::optional<array> x_fp4;
  std::optional<array> x_fp4_sc;
  std::optional<array> x_inv_g;
  std::optional<array> mid_fp4;
  std::optional<array> mid_fp4_sc;
  std::optional<array> mid_inv_g;
  // On-demand Blackwell MXFP8 activation buffers
  std::optional<array> x_mxfp8;
  std::optional<array> x_mxfp8_sc;
  std::optional<array> mid_mxfp8;
  std::optional<array> mid_mxfp8_sc;

  static size_t opt_bytes(const std::optional<array>& a) {
    return a ? a->nbytes() : 0;
  }

  size_t total_bytes_locked() const {
    return opt_bytes(expert_ids) + opt_bytes(expert_weights) +
        opt_bytes(sorted_pairs) + opt_bytes(inv_perm) +
        opt_bytes(tile_expert) + opt_bytes(tile_begin) +
        opt_bytes(tile_end) + opt_bytes(num_tiles) +
        opt_bytes(mid) + opt_bytes(down_out) +
        opt_bytes(router_logits_f32) +
        opt_bytes(xq) + opt_bytes(x_scales) + opt_bytes(x_qsums) +
        opt_bytes(mid_q) + opt_bytes(mid_scales) + opt_bytes(mid_qsums) +
        opt_bytes(x_fp4) + opt_bytes(x_fp4_sc) + opt_bytes(x_inv_g) +
        opt_bytes(mid_fp4) + opt_bytes(mid_fp4_sc) + opt_bytes(mid_inv_g) +
        opt_bytes(x_mxfp8) + opt_bytes(x_mxfp8_sc) +
        opt_bytes(mid_mxfp8) + opt_bytes(mid_mxfp8_sc);
  }

  void reset_locked() {
    expert_ids.reset();
    expert_weights.reset();
    sorted_pairs.reset();
    inv_perm.reset();
    tile_expert.reset();
    tile_begin.reset();
    tile_end.reset();
    num_tiles.reset();
    mid.reset();
    down_out.reset();
    router_logits_f32.reset();
    xq.reset();
    x_scales.reset();
    x_qsums.reset();
    mid_q.reset();
    mid_scales.reset();
    mid_qsums.reset();
    x_fp4.reset();
    x_fp4_sc.reset();
    x_inv_g.reset();
    mid_fp4.reset();
    mid_fp4_sc.reset();
    mid_inv_g.reset();
    x_mxfp8.reset();
    x_mxfp8_sc.reset();
    mid_mxfp8.reset();
    mid_mxfp8_sc.reset();
    cap_m = 0;
    cap_p = 0;
    cap_e = 0;
    cap_tiles = 0;
    cap_h = 0;
    cap_i = 0;
  }

  void release_idle_locked() {
    if (total_bytes_locked() > kIdleResidentBytes) {
      reset_locked();
    }
  }

  void ensure_locked(
      int M, int P, int E, int max_tiles, int H, int I,
      bool need_rlogits,
      bool need_kq_x, bool need_kq_mid,
      bool need_fp4_x, bool need_fp4_mid,
      bool need_mxfp8_x, bool need_mxfp8_mid,
      cu::CommandEncoder& encoder) {
    const bool grow = (M > cap_m || P > cap_p || max_tiles > cap_tiles ||
                       H > cap_h || I > cap_i || (need_rlogits && E > cap_e) ||
                       !expert_ids || !expert_weights || !sorted_pairs ||
                       !inv_perm || !tile_expert || !tile_begin || !tile_end ||
                       !num_tiles || !mid || !down_out);
    const bool alloc_rlogits = need_rlogits && (grow || !router_logits_f32);
    const bool alloc_kq_x =
        need_kq_x && (grow || !xq || !x_scales || !x_qsums);
    const bool alloc_kq_mid =
        need_kq_mid && (grow || !mid_q || !mid_scales || !mid_qsums);
    const bool alloc_fp4_x =
        need_fp4_x && (grow || !x_fp4 || !x_fp4_sc || !x_inv_g);
    const bool alloc_fp4_mid =
        need_fp4_mid && (grow || !mid_fp4 || !mid_fp4_sc || !mid_inv_g);
    const bool alloc_mxfp8_x =
        need_mxfp8_x && (grow || !x_mxfp8 || !x_mxfp8_sc);
    const bool alloc_mxfp8_mid =
        need_mxfp8_mid && (grow || !mid_mxfp8 || !mid_mxfp8_sc);
    if (!grow && !alloc_rlogits && !alloc_kq_x && !alloc_kq_mid &&
        !alloc_fp4_x && !alloc_fp4_mid &&
        !alloc_mxfp8_x && !alloc_mxfp8_mid) {
      return;
    }

    const int bm = grow
        ? std::max(cap_m, std::max(256, ((M + 255) / 256) * 256))
        : cap_m;
    const int bp = grow
        ? std::max(cap_p, std::max(2048, ((P + 2047) / 2048) * 2048))
        : cap_p;
    const int be = grow ? std::max(cap_e, E) : cap_e;
    const int bt = grow
        ? std::max(cap_tiles, std::max(max_tiles, (bp + 63) / 64 + kMaxExperts))
        : cap_tiles;
    const int bh = grow ? std::max(cap_h, H) : cap_h;
    const int bi = grow ? std::max(cap_i, I) : cap_i;

    // Allocate all replacement buffers into local temporaries first so any OOM
    // leaves the existing workspace intact.
    std::optional<array> next_expert_ids, next_expert_weights;
    std::optional<array> next_sorted_pairs, next_inv_perm;
    std::optional<array> next_tile_expert, next_tile_begin, next_tile_end;
    std::optional<array> next_num_tiles, next_mid, next_down_out;
    std::optional<array> next_router_logits_f32;
    std::optional<array> next_xq, next_x_scales, next_x_qsums;
    std::optional<array> next_mid_q, next_mid_scales, next_mid_qsums;
    std::optional<array> next_x_fp4, next_x_fp4_sc, next_x_inv_g;
    std::optional<array> next_mid_fp4, next_mid_fp4_sc, next_mid_inv_g;
    std::optional<array> next_x_mxfp8, next_x_mxfp8_sc;
    std::optional<array> next_mid_mxfp8, next_mid_mxfp8_sc;

    if (grow) {
      next_expert_ids = alloc_persistent({bp}, int32, encoder);
      next_expert_weights = alloc_persistent({bp}, float32, encoder);
      next_sorted_pairs = alloc_persistent({bp}, int32, encoder);
      next_inv_perm = alloc_persistent({bp}, int32, encoder);
      next_tile_expert = alloc_persistent({bt}, int32, encoder);
      next_tile_begin = alloc_persistent({bt}, int32, encoder);
      next_tile_end = alloc_persistent({bt}, int32, encoder);
      next_num_tiles = alloc_persistent({2}, int32, encoder);
      next_mid = alloc_persistent({bp, bi}, bfloat16, encoder);
      next_down_out = alloc_persistent({bp, bh}, bfloat16, encoder);
    }
    if (alloc_rlogits) {
      next_router_logits_f32 = alloc_persistent({bm, be}, float32, encoder);
    }
    if (alloc_kq_x) {
      next_xq = alloc_persistent({bm, bh}, int8, encoder);
      next_x_scales = alloc_persistent({bm, bh / 256}, float32, encoder);
      next_x_qsums = alloc_persistent({bm, bh / 32}, int16, encoder);
    }
    if (alloc_kq_mid) {
      next_mid_q = alloc_persistent({bp, bi}, int8, encoder);
      next_mid_scales = alloc_persistent({bp, bi / 256}, float32, encoder);
      next_mid_qsums = alloc_persistent({bp, bi / 32}, int16, encoder);
    }
    if (alloc_fp4_x) {
      next_x_fp4 = alloc_persistent({bm, bh / 2}, uint8, encoder);
      next_x_fp4_sc = alloc_persistent({bm, bh / 16}, uint8, encoder);
      next_x_inv_g = alloc_persistent({bm}, float32, encoder);
    }
    if (alloc_fp4_mid) {
      next_mid_fp4 = alloc_persistent({bp, bi / 2}, uint8, encoder);
      next_mid_fp4_sc = alloc_persistent({bp, bi / 16}, uint8, encoder);
      next_mid_inv_g = alloc_persistent({bp}, float32, encoder);
    }
    if (alloc_mxfp8_x) {
      next_x_mxfp8 = alloc_persistent({bm, bh}, uint8, encoder);
      next_x_mxfp8_sc = alloc_persistent({bm, bh / 32}, uint8, encoder);
    }
    if (alloc_mxfp8_mid) {
      next_mid_mxfp8 = alloc_persistent({bp, bi}, uint8, encoder);
      next_mid_mxfp8_sc = alloc_persistent({bp, bi / 32}, uint8, encoder);
    }

    // Atomically publish new buffers + capacities, then retire replaced ones
    // through encoder completion.
    std::optional<array> old_bufs[27];
    size_t n_old = 0;
    auto stage_retire = [&](std::optional<array>& slot) {
      if (slot) {
        old_bufs[n_old++].emplace(std::move(*slot));
        slot.reset();
      }
    };
    if (grow) {
      stage_retire(expert_ids);
      stage_retire(expert_weights);
      stage_retire(sorted_pairs);
      stage_retire(inv_perm);
      stage_retire(tile_expert);
      stage_retire(tile_begin);
      stage_retire(tile_end);
      stage_retire(num_tiles);
      stage_retire(mid);
      stage_retire(down_out);
      stage_retire(router_logits_f32);
      stage_retire(xq);
      stage_retire(x_scales);
      stage_retire(x_qsums);
      stage_retire(mid_q);
      stage_retire(mid_scales);
      stage_retire(mid_qsums);
      stage_retire(x_fp4);
      stage_retire(x_fp4_sc);
      stage_retire(x_inv_g);
      stage_retire(mid_fp4);
      stage_retire(mid_fp4_sc);
      stage_retire(mid_inv_g);
      stage_retire(x_mxfp8);
      stage_retire(x_mxfp8_sc);
      stage_retire(mid_mxfp8);
      stage_retire(mid_mxfp8_sc);

      expert_ids = std::move(next_expert_ids);
      expert_weights = std::move(next_expert_weights);
      sorted_pairs = std::move(next_sorted_pairs);
      inv_perm = std::move(next_inv_perm);
      tile_expert = std::move(next_tile_expert);
      tile_begin = std::move(next_tile_begin);
      tile_end = std::move(next_tile_end);
      num_tiles = std::move(next_num_tiles);
      mid = std::move(next_mid);
      down_out = std::move(next_down_out);
      cap_m = bm;
      cap_p = bp;
      cap_e = be;
      cap_tiles = bt;
      cap_h = bh;
      cap_i = bi;
    }
    if (alloc_rlogits) {
      stage_retire(router_logits_f32);
      router_logits_f32 = std::move(next_router_logits_f32);
    }
    if (alloc_kq_x) {
      stage_retire(xq);
      stage_retire(x_scales);
      stage_retire(x_qsums);
      xq = std::move(next_xq);
      x_scales = std::move(next_x_scales);
      x_qsums = std::move(next_x_qsums);
    }
    if (alloc_kq_mid) {
      stage_retire(mid_q);
      stage_retire(mid_scales);
      stage_retire(mid_qsums);
      mid_q = std::move(next_mid_q);
      mid_scales = std::move(next_mid_scales);
      mid_qsums = std::move(next_mid_qsums);
    }
    if (alloc_fp4_x) {
      stage_retire(x_fp4);
      stage_retire(x_fp4_sc);
      stage_retire(x_inv_g);
      x_fp4 = std::move(next_x_fp4);
      x_fp4_sc = std::move(next_x_fp4_sc);
      x_inv_g = std::move(next_x_inv_g);
    }
    if (alloc_fp4_mid) {
      stage_retire(mid_fp4);
      stage_retire(mid_fp4_sc);
      stage_retire(mid_inv_g);
      mid_fp4 = std::move(next_mid_fp4);
      mid_fp4_sc = std::move(next_mid_fp4_sc);
      mid_inv_g = std::move(next_mid_inv_g);
    }
    if (alloc_mxfp8_x) {
      stage_retire(x_mxfp8);
      stage_retire(x_mxfp8_sc);
      x_mxfp8 = std::move(next_x_mxfp8);
      x_mxfp8_sc = std::move(next_x_mxfp8_sc);
    }
    if (alloc_mxfp8_mid) {
      stage_retire(mid_mxfp8);
      stage_retire(mid_mxfp8_sc);
      mid_mxfp8 = std::move(next_mid_mxfp8);
      mid_mxfp8_sc = std::move(next_mid_mxfp8_sc);
    }
    for (size_t i = 0; i < n_old; ++i) {
      encoder.add_temporary(std::move(*old_bufs[i]));
    }
  }
};

inline Qwen35MoePrefillWorkspace& get_prefill_workspace(
    int dev, int stream_idx) {
  static std::mutex map_mu;
  static auto* map =
      new std::unordered_map<uint64_t, Qwen35MoePrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen35MoePrefillWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(map_mu);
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
  std::lock_guard<std::mutex> lk(map_mu);
  return map->try_emplace(key).first->second;
}

inline bool validate_bank(
    const array& w, const array* s, const array* b, const array* outer,
    int fmt, int E, int N, int K) {
  if (!is_supported_fmt(fmt)) return false;
  if (w.ndim() != 3) return false;

  if (fmt == kFmtBf16) {
    if (K < 64 || (K % 64) != 0) return false;
    if (w.dtype() != bfloat16 || w.shape(0) != E || w.shape(1) != N ||
        w.shape(2) != K) {
      return false;
    }
    if (s != nullptr || b != nullptr) return false;
    if (outer != nullptr) {
      if (outer->dtype() != float32) return false;
      const size_t sz = outer->size();
      if (sz != 1 && sz != static_cast<size_t>(E)) return false;
    }
    return true;
  }

  if (w.dtype() != uint32 || s == nullptr || s->ndim() != 3) return false;

  if (fmt == kFmtNVFP4) {
    if (K < 64 || (K % 64) != 0) return false;
    if (w.shape(0) != E || w.shape(1) != N || w.shape(2) != (K / 8)) {
      return false;
    }
    if (s->dtype() != uint8 || s->shape(0) != E || s->shape(1) != N ||
        s->shape(2) != (K / 16)) {
      return false;
    }
    if (b != nullptr) return false;
    if (outer != nullptr) {
      if (outer->dtype() != float32) return false;
      const size_t sz = outer->size();
      if (sz != 1 && sz != static_cast<size_t>(E)) return false;
    }
    return true;
  }

  if (fmt == kFmtMxfp8) {
    if (K < 64 || (K % 64) != 0) return false;
    if (w.shape(0) != E || w.shape(1) != N || w.shape(2) != (K / 4)) {
      return false;
    }
    if (s->dtype() != uint8 || s->shape(0) != E || s->shape(1) != N ||
        s->shape(2) != (K / 32)) {
      return false;
    }
    if (b != nullptr || outer != nullptr) return false;
    return true;
  }

  // K-quant RowMajor (Q4_K / Q5_K / Q6_K): super-block = 256 elements.
  if (K < 256 || (K % 256) != 0) return false;
  if (b == nullptr || outer != nullptr) return false;
  const int w_cols = (fmt == kFmtQ4K)
      ? (K / 8)
      : ((fmt == kFmtQ5K) ? ((5 * K) / 32) : ((6 * K) / 32));
  const Dtype s_dt = (fmt == kFmtQ6K) ? int8 : uint8;
  const int b_cols = (fmt == kFmtQ6K) ? (K / 256) : (K / 128);

  if (w.shape(0) != E || w.shape(1) != N || w.shape(2) != w_cols) {
    return false;
  }
  if (s->dtype() != s_dt || s->shape(0) != E || s->shape(1) != N ||
      s->shape(2) != (K / 16)) {
    return false;
  }
  if (b->dtype() != float16 || b->ndim() != 3 || b->shape(0) != E ||
      b->shape(1) != N || b->shape(2) != b_cols) {
    return false;
  }
  return true;
}

class Qwen35MoeCuda final : public UnaryPrimitive {
 public:
  Qwen35MoeCuda(
      Stream stream,
      int E, int H, int I, int top_k, bool norm_topk_prob,
      bool router_is_weight,
      int g_fmt, int u_fmt, int d_fmt,
      int idx_sg, int idx_su, int idx_sd,
      int idx_bg, int idx_bu, int idx_bd,
      int idx_go, int idx_uo, int idx_do,
      bool prefer_lower_id = false,
      bool force_fp32_softmax = false)
      : UnaryPrimitive(stream),
        E_(E),
        H_(H),
        I_(I),
        top_k_(top_k),
        norm_topk_prob_(norm_topk_prob),
        router_is_weight_(router_is_weight),
        g_fmt_(g_fmt),
        u_fmt_(u_fmt),
        d_fmt_(d_fmt),
        idx_sg_(idx_sg),
        idx_su_(idx_su),
        idx_sd_(idx_sd),
        idx_bg_(idx_bg),
        idx_bu_(idx_bu),
        idx_bd_(idx_bd),
        idx_go_(idx_go),
        idx_uo_(idx_uo),
        idx_do_(idx_do),
        prefer_lower_id_(prefer_lower_id),
        force_fp32_softmax_(force_fp32_softmax) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen35MoeCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const bool rinput_bf16 = (inputs[1].dtype() == bfloat16);
    array rinput = router_is_weight_
        ? cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder)
        : (rinput_bf16
               ? cu::ensure_row_contiguous_aligned<2>(inputs[1], stream(), encoder)
               : cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder));
    array shared_out =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    const bool slogits_bf16 = (inputs[3].dtype() == bfloat16);
    array shared_logits = slogits_bf16
        ? cu::ensure_row_contiguous_aligned<2>(inputs[3], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    array wg = cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
    array wu = cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder);
    array wd = cu::ensure_row_contiguous_aligned<16>(inputs[6], stream(), encoder);

    auto align_scale = [&](int idx, int fmt) -> std::optional<array> {
      if (idx < 0) return std::nullopt;
      if (fmt == kFmtNVFP4 || fmt == kFmtMxfp8) {
        return cu::ensure_row_contiguous_aligned<4>(inputs[idx], stream(), encoder);
      }
      return cu::ensure_row_contiguous_aligned<16>(inputs[idx], stream(), encoder);
    };
    std::optional<array> sg = align_scale(idx_sg_, g_fmt_);
    std::optional<array> su = align_scale(idx_su_, u_fmt_);
    std::optional<array> sd = align_scale(idx_sd_, d_fmt_);

    std::optional<array> bg, bu, bd, g_outer, u_outer, d_outer;
    if (idx_bg_ >= 0) {
      bg = (g_fmt_ == kFmtQ6K)
          ? cu::ensure_row_contiguous_aligned<2>(inputs[idx_bg_], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<4>(inputs[idx_bg_], stream(), encoder);
    }
    if (idx_bu_ >= 0) {
      bu = (u_fmt_ == kFmtQ6K)
          ? cu::ensure_row_contiguous_aligned<2>(inputs[idx_bu_], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<4>(inputs[idx_bu_], stream(), encoder);
    }
    if (idx_bd_ >= 0) {
      bd = (d_fmt_ == kFmtQ6K)
          ? cu::ensure_row_contiguous_aligned<2>(inputs[idx_bd_], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<4>(inputs[idx_bd_], stream(), encoder);
    }
    if (idx_go_ >= 0) {
      g_outer = cu::ensure_row_contiguous_aligned<4>(inputs[idx_go_], stream(), encoder);
    }
    if (idx_uo_ >= 0) {
      u_outer = cu::ensure_row_contiguous_aligned<4>(inputs[idx_uo_], stream(), encoder);
    }
    if (idx_do_ >= 0) {
      d_outer = cu::ensure_row_contiguous_aligned<4>(inputs[idx_do_], stream(), encoder);
    }

    const int M = static_cast<int>(x.size() / static_cast<size_t>(H_));
    const int64_t p64 = static_cast<int64_t>(M) * top_k_;
    const int64_t max_tiles64 = (p64 + 63) / 64 + E_;
    if (M < 1 || M > 65535 || p64 > 262144 || max_tiles64 > 65535) {
      throw std::invalid_argument("Qwen35MoeCuda: unsupported replay shape");
    }
    const int P = static_cast<int>(p64);
    const int max_tiles = static_cast<int>(max_tiles64);
    const bool gu_kq = is_kquant_fmt(g_fmt_);
    const bool dn_kq = is_kquant_fmt(d_fmt_);
    const bool any_bf16 = (g_fmt_ == kFmtBf16) || (d_fmt_ == kFmtBf16);
    if (any_bf16 && M > kFewMaxRows) {
      throw std::invalid_argument("Qwen35MoeCuda: BF16 requires M <= 16");
    }
    const int few_limit = (gu_kq || dn_kq || any_bf16)
        ? kFewMaxRows
        : kFewMaxRowsGrouped;
    const int cc_major = encoder.device().compute_capability_major();
    const bool use_hw_fp4 = (cc_major >= 12);
    const bool use_hw_mxfp8 = (cc_major >= 12);
    const bool use_q6k_bf16 = (cc_major >= 8);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (M <= few_limit) {
      eval_few(
          encoder, x, rinput, rinput_bf16, shared_out, shared_logits,
          slogits_bf16, wg, sg, bg, g_outer, wu, su, bu, u_outer,
          wd, sd, bd, d_outer, out, M, P, gu_kq, dn_kq, use_q6k_bf16);
    } else {
      eval_prefill(
          encoder, x, rinput, rinput_bf16, shared_out, shared_logits,
          slogits_bf16, wg, sg, bg, g_outer, wu, su, bu, u_outer,
          wd, sd, bd, d_outer, out, M, P, max_tiles, gu_kq, dn_kq,
          use_hw_fp4, use_hw_mxfp8, use_q6k_bf16);
    }
  }

  DEFINE_NAME(Qwen35MoeCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen35MoeCuda*>(&other);
    return rhs && E_ == rhs->E_ && H_ == rhs->H_ && I_ == rhs->I_ &&
        top_k_ == rhs->top_k_ && norm_topk_prob_ == rhs->norm_topk_prob_ &&
        router_is_weight_ == rhs->router_is_weight_ &&
        g_fmt_ == rhs->g_fmt_ && u_fmt_ == rhs->u_fmt_ && d_fmt_ == rhs->d_fmt_ &&
        idx_sg_ == rhs->idx_sg_ && idx_su_ == rhs->idx_su_ &&
        idx_sd_ == rhs->idx_sd_ &&
        idx_bg_ == rhs->idx_bg_ && idx_bu_ == rhs->idx_bu_ &&
        idx_bd_ == rhs->idx_bd_ && idx_go_ == rhs->idx_go_ &&
        idx_uo_ == rhs->idx_uo_ && idx_do_ == rhs->idx_do_ &&
        prefer_lower_id_ == rhs->prefer_lower_id_ &&
        force_fp32_softmax_ == rhs->force_fp32_softmax_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  void launch_router_gemv_few(
      cu::CommandEncoder& encoder,
      const array& x, const array& router_w, bool w_bf16,
      const array& router_logits, int M) {
    encoder.set_input_array(x);
    encoder.set_input_array(router_w);
    encoder.set_output_array(router_logits);
    const std::string entry = std::string("q35_moe_router_gemv_few_cuda<") +
        (w_bf16 ? "true" : "false") + ", " +
        ((M == 1) ? "true" : "false") + ">";
    auto k_rg = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
    cu::KernelArgs args;
    args.append(x);
    args.append(router_w);
    args.append(router_logits);
    args.append<int32_t>(M);
    args.append<int32_t>(E_);
    args.append<int32_t>(H_);
    encoder.add_kernel_node_raw(
        k_rg,
        dim3(static_cast<uint32_t>((E_ + 3) / 4), 1, 1),
        dim3(32, 4, 1), {}, 0, args.args());
  }

  void launch_router_gemm_prefill(
      cu::CommandEncoder& encoder,
      const array& x, const array& router_w, bool w_bf16,
      const array& router_logits, int M) {
    encoder.set_input_array(x);
    encoder.set_input_array(router_w);
    encoder.set_output_array(router_logits);
    auto k_rg = cu::jit_kernel(
        encoder.device(), qwen35_moe_source,
        w_bf16 ? "q35_moe_router_gemm_prefill_cuda<true>"
               : "q35_moe_router_gemm_prefill_cuda<false>");
    cu::KernelArgs args;
    args.append(x);
    args.append(router_w);
    args.append(router_logits);
    args.append<int32_t>(M);
    args.append<int32_t>(E_);
    args.append<int32_t>(H_);
    encoder.add_kernel_node_raw(
        k_rg,
        dim3(static_cast<uint32_t>((E_ + 63) / 64),
             static_cast<uint32_t>((M + 63) / 64), 1),
        dim3(32, 4, 1), {}, 0, args.args());
  }

  void launch_router_topk(
      cu::CommandEncoder& encoder,
      const array& rlogits, bool input_bf16, bool round_bf16,
      const array& expert_ids, const array& expert_weights,
      int M) {
    encoder.set_input_array(rlogits);
    encoder.set_output_array(expert_ids);
    encoder.set_output_array(expert_weights);
    const bool eff_round_bf16 = force_fp32_softmax_ ? false : round_bf16;
    const std::string entry = std::string("q35_moe_router_topk_cuda<") +
        (input_bf16 ? "true" : "false") + ", " +
        (eff_round_bf16 ? "true" : "false") + ", " +
        (prefer_lower_id_ ? "true" : "false") + ">";
    auto k_router = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
    cu::KernelArgs args;
    args.append(rlogits);
    args.append(expert_ids);
    args.append(expert_weights);
    args.append<int32_t>(M);
    args.append<int32_t>(E_);
    args.append<int32_t>(top_k_);
    args.append<int32_t>(norm_topk_prob_ ? 1 : 0);
    encoder.add_kernel_node_raw(
        k_router, dim3(static_cast<uint32_t>(M), 1, 1), dim3(512, 1, 1),
        {}, 0, args.args());
  }

  void launch_quantize_i8(
      cu::CommandEncoder& encoder,
      const array& src, const array& dst_q,
      const array& dst_sc, const array& dst_qs,
      int rows, int K) {
    encoder.set_input_array(src);
    encoder.set_output_array(dst_q);
    encoder.set_output_array(dst_sc);
    encoder.set_output_array(dst_qs);
    auto k_q = cu::jit_kernel(
        encoder.device(), qwen35_moe_source, "q35_moe_quantize_x_i8");
    cu::KernelArgs args;
    args.append(src);
    args.append(dst_q);
    args.append(dst_sc);
    args.append(dst_qs);
    args.append<int32_t>(rows);
    args.append<int32_t>(K);
    const uint32_t grid_x =
        static_cast<uint32_t>((static_cast<int64_t>(rows) * (K / 256) + 7) / 8);
    encoder.add_kernel_node_raw(
        k_q, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  void launch_quantize_nvfp4(
      cu::CommandEncoder& encoder,
      const array& src, const array& dst_codes,
      const array& dst_sc, const array& dst_inv_g,
      int rows, int K) {
    encoder.set_input_array(src);
    encoder.set_output_array(dst_codes);
    encoder.set_output_array(dst_sc);
    encoder.set_output_array(dst_inv_g);
    auto k_q = cu::jit_kernel(
        encoder.device(), qwen35_moe_source, "q35_moe_quantize_x_nvfp4");
    cu::KernelArgs args;
    args.append(src);
    args.append(dst_codes);
    args.append(dst_sc);
    args.append(dst_inv_g);
    args.append<int32_t>(rows);
    args.append<int32_t>(K);
    const uint32_t grid_x = static_cast<uint32_t>((rows + 7) / 8);
    encoder.add_kernel_node_raw(
        k_q, dim3(grid_x, 1, 1), dim3(32, 8, 1), {}, 0, args.args());
  }

  void launch_quantize_mxfp8(
      cu::CommandEncoder& encoder,
      const array& src, const array& dst_q, const array& dst_sc,
      int rows, int K) {
    encoder.set_input_array(src);
    encoder.set_output_array(dst_q);
    encoder.set_output_array(dst_sc);
    auto k_q = cu::jit_kernel(
        encoder.device(), qwen35_moe_ext_source, "q35x_quantize_x_mxfp8");
    cu::KernelArgs args;
    args.append(src);
    args.append(dst_q);
    args.append(dst_sc);
    args.append<int32_t>(rows);
    args.append<int32_t>(K);
    const uint32_t grid_x = static_cast<uint32_t>(
        (static_cast<int64_t>(rows) * (K / 32) + 31) / 32);
    encoder.add_kernel_node_raw(
        k_q, dim3(grid_x, 1, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

  void eval_few(
      cu::CommandEncoder& encoder,
      const array& x, const array& rinput, bool rinput_bf16,
      const array& shared_out, const array& shared_logits, bool slogits_bf16,
      const array& wg, const std::optional<array>& sg,
      const std::optional<array>& bg, const std::optional<array>& g_outer,
      const array& wu, const std::optional<array>& su,
      const std::optional<array>& bu, const std::optional<array>& u_outer,
      const array& wd, const std::optional<array>& sd,
      const std::optional<array>& bd, const std::optional<array>& d_outer,
      array& out, int M, int P, bool gu_kq, bool dn_kq, bool use_q6k_bf16) {
    const bool use_m1_fused = (M == 1);
    const bool need_down_out = !use_m1_fused;
    const bool use_plan = !use_m1_fused;
    const bool use_q6k_bf16_gu =
        use_plan && gu_kq && use_q6k_bf16 && (g_fmt_ == kFmtQ6K) &&
        (u_fmt_ == kFmtQ6K);
    const bool use_q6k_bf16_dn =
        use_plan && dn_kq && use_q6k_bf16 && (d_fmt_ == kFmtQ6K);
    const bool need_i8_x = gu_kq && !use_q6k_bf16_gu;
    const bool need_i8_mid = dn_kq && !use_q6k_bf16_dn;
    const int cuda_dev = encoder.device().cuda_device();

    auto& ws = get_few_workspace(cuda_dev, stream().index);
    uint64_t my_gen = 0;
    size_t ws_bytes = 0;
    std::optional<array> ids_ref, wts_ref, mid_ref, dn_ref, rlog_ref;
    std::optional<array> xq_ref, xsc_ref, xqs_ref;
    std::optional<array> mq_ref, msc_ref, mqs_ref;
    std::optional<array> ue_ref, bo_ref, pi_ref, pt_ref, nu_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          M, P, E_, H_, I_, router_is_weight_, need_down_out, need_i8_x,
          need_i8_mid, use_plan, encoder);
      my_gen = ++ws.use_gen;
      ws_bytes = ws.total_bytes_locked();
      ids_ref = *ws.expert_ids;
      wts_ref = *ws.expert_weights;
      mid_ref = *ws.mid;
      if (router_is_weight_) rlog_ref = *ws.router_logits_f32;
      if (need_down_out) dn_ref = *ws.down_out;
      if (need_i8_x) {
        xq_ref = *ws.xq;
        xsc_ref = *ws.x_scales;
        xqs_ref = *ws.x_qsums;
      }
      if (need_i8_mid) {
        mq_ref = *ws.mid_q;
        msc_ref = *ws.mid_scales;
        mqs_ref = *ws.mid_qsums;
      }
      if (use_plan) {
        ue_ref = *ws.unique_experts;
        bo_ref = *ws.bucket_offsets;
        pi_ref = *ws.pair_indices;
        pt_ref = *ws.pair_tokens;
        nu_ref = *ws.num_unique;
      }
    }
    if (ws_bytes > kIdleResidentBytes) {
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen &&
            ws.total_bytes_locked() > kIdleResidentBytes) {
          ws.reset_locked();
        }
      });
    }

    const array& expert_ids = *ids_ref;
    const array& expert_weights = *wts_ref;
    const array& mid = *mid_ref;
    encoder.add_temporary(expert_ids);
    encoder.add_temporary(expert_weights);
    encoder.add_temporary(mid);
    if (rlog_ref) encoder.add_temporary(*rlog_ref);
    if (dn_ref) encoder.add_temporary(*dn_ref);
    if (need_i8_x) {
      encoder.add_temporary(*xq_ref);
      encoder.add_temporary(*xsc_ref);
      encoder.add_temporary(*xqs_ref);
    }
    if (need_i8_mid) {
      encoder.add_temporary(*mq_ref);
      encoder.add_temporary(*msc_ref);
      encoder.add_temporary(*mqs_ref);
    }
    if (use_plan) {
      encoder.add_temporary(*ue_ref);
      encoder.add_temporary(*bo_ref);
      encoder.add_temporary(*pi_ref);
      encoder.add_temporary(*pt_ref);
      encoder.add_temporary(*nu_ref);
    }

    // 1. Optional fused router GEMV/GEMM + softmax + top-K (+ optional renorm)
    if (router_is_weight_) {
      if (M <= kFewMaxRows) {
        launch_router_gemv_few(encoder, x, rinput, rinput_bf16, *rlog_ref, M);
      } else {
        launch_router_gemm_prefill(encoder, x, rinput, rinput_bf16, *rlog_ref, M);
      }
      launch_router_topk(
          encoder, *rlog_ref, false, rinput_bf16, expert_ids, expert_weights, M);
    } else {
      launch_router_topk(
          encoder, rinput, rinput_bf16, rinput_bf16, expert_ids, expert_weights, M);
    }

    // 1B. M >= 2: 1-CTA unique-expert grouping planner so colliding experts
    //     stream from DRAM ONCE across all tokens in the verify/batch step.
    const uint32_t p_max = static_cast<uint32_t>(std::min(P, E_));
    if (use_plan) {
      encoder.set_input_array(expert_ids);
      encoder.set_output_array(*ue_ref);
      encoder.set_output_array(*bo_ref);
      encoder.set_output_array(*pi_ref);
      encoder.set_output_array(*pt_ref);
      encoder.set_output_array(*nu_ref);
      auto k_plan = cu::jit_kernel(
          encoder.device(), qwen35_moe_source, "q35_moe_plan_few");
      cu::KernelArgs args;
      args.append(expert_ids);
      args.append(*ue_ref);
      args.append(*bo_ref);
      args.append(*pi_ref);
      args.append(*pt_ref);
      args.append(*nu_ref);
      args.append<int32_t>(M);
      args.append<int32_t>(top_k_);
      args.append<int32_t>(E_);
      encoder.add_kernel_node_raw(
          k_plan, dim3(1, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }

    // 2. Gate + Up + SwiGLU -> mid[P, I]
    if (gu_kq) {
      if (use_q6k_bf16_gu) {
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(*bg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(*bu);
        encoder.set_input_array(x);
        encoder.set_input_array(*ue_ref);
        encoder.set_input_array(*bo_ref);
        encoder.set_input_array(*pi_ref);
        encoder.set_input_array(*pt_ref);
        encoder.set_input_array(*nu_ref);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_source,
            "q35_moe_few_grouped_gate_up_swiglu_q6k_bf16");
        ensure_smem_carveout(k_gu, 100);
        const uint32_t grid_x = moe_persistent_grid(
            k_gu, cuda_dev, static_cast<int>(p_max) * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(*bg);
        args.append(wu);
        args.append(*su);
        args.append(*bu);
        args.append(x);
        args.append(*ue_ref);
        args.append(*bo_ref);
        args.append(*pi_ref);
        args.append(*pt_ref);
        args.append(*nu_ref);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        encoder.add_kernel_node_raw(
            k_gu, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      } else {
        launch_quantize_i8(encoder, x, *xq_ref, *xsc_ref, *xqs_ref, M, H_);

        if (use_plan) {
          encoder.set_input_array(wg);
          encoder.set_input_array(*sg);
          encoder.set_input_array(*bg);
          encoder.set_input_array(wu);
          encoder.set_input_array(*su);
          encoder.set_input_array(*bu);
          encoder.set_input_array(*xq_ref);
          encoder.set_input_array(*xsc_ref);
          encoder.set_input_array(*xqs_ref);
          encoder.set_input_array(*ue_ref);
          encoder.set_input_array(*bo_ref);
          encoder.set_input_array(*pi_ref);
          encoder.set_input_array(*pt_ref);
          encoder.set_input_array(*nu_ref);
          encoder.set_output_array(mid);
          const std::string entry = "q35_moe_few_grouped_gate_up_swiglu_kq<" +
              std::to_string(g_fmt_) + ", " + std::to_string(u_fmt_) + ">";
          auto k_gu = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
          ensure_smem_carveout(k_gu, 100);
          cu::KernelArgs args;
          args.append(wg);
          args.append(*sg);
          args.append(*bg);
          args.append(wu);
          args.append(*su);
          args.append(*bu);
          args.append(*xq_ref);
          args.append(*xsc_ref);
          args.append(*xqs_ref);
          args.append(*ue_ref);
          args.append(*bo_ref);
          args.append(*pi_ref);
          args.append(*pt_ref);
          args.append(*nu_ref);
          args.append(mid);
          args.append<int32_t>(I_);
          args.append<int32_t>(H_);
          encoder.add_kernel_node_raw(
              k_gu,
              dim3(static_cast<uint32_t>(I_ / 32), p_max, 1),
              dim3(32, 2, 1), {}, 0, args.args());
        } else {
          encoder.set_input_array(wg);
          encoder.set_input_array(*sg);
          encoder.set_input_array(*bg);
          encoder.set_input_array(wu);
          encoder.set_input_array(*su);
          encoder.set_input_array(*bu);
          encoder.set_input_array(*xq_ref);
          encoder.set_input_array(*xsc_ref);
          encoder.set_input_array(*xqs_ref);
          encoder.set_input_array(expert_ids);
          encoder.set_output_array(mid);
          const std::string entry = "q35_moe_few_gate_up_swiglu_kq<" +
              std::to_string(g_fmt_) + ", " + std::to_string(u_fmt_) + ">";
          auto k_gu = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
          cu::KernelArgs args;
          args.append(wg);
          args.append(*sg);
          args.append(*bg);
          args.append(wu);
          args.append(*su);
          args.append(*bu);
          args.append(*xq_ref);
          args.append(*xsc_ref);
          args.append(*xqs_ref);
          args.append(expert_ids);
          args.append(mid);
          args.append<int32_t>(I_);
          args.append<int32_t>(H_);
          args.append<int32_t>(top_k_);
          args.append<int32_t>(E_);
          encoder.add_kernel_node_raw(
              k_gu,
              dim3(static_cast<uint32_t>((I_ + 3) / 4), static_cast<uint32_t>(P), 1),
              dim3(32, 4, 1), {}, 0, args.args());
        }
      }
    } else if (g_fmt_ == kFmtMxfp8) {
      if (use_m1_fused) {
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(x);
        encoder.set_input_array(expert_ids);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            "q35x_m1_gate_up_swiglu_mxfp8");
        ensure_smem_carveout(k_gu, 0);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(wu);
        args.append(*su);
        args.append(x);
        args.append(expert_ids);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(E_);
        encoder.add_kernel_node_raw(
            k_gu,
            dim3(static_cast<uint32_t>(I_ / 4), static_cast<uint32_t>(top_k_), 1),
            dim3(32, 2, 1), {}, 0, args.args());
      } else {
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(x);
        encoder.set_input_array(*ue_ref);
        encoder.set_input_array(*bo_ref);
        encoder.set_input_array(*pi_ref);
        encoder.set_input_array(*pt_ref);
        encoder.set_input_array(*nu_ref);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            "q35x_few_grouped_gate_up_mxfp8");
        ensure_smem_carveout(k_gu, 100);
        const uint32_t grid_x = moe_persistent_grid(
            k_gu, cuda_dev, static_cast<int>(p_max) * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(wu);
        args.append(*su);
        args.append(x);
        args.append(*ue_ref);
        args.append(*bo_ref);
        args.append(*pi_ref);
        args.append(*pt_ref);
        args.append(*nu_ref);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        encoder.add_kernel_node_raw(
            k_gu, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }
    } else if (g_fmt_ == kFmtBf16) {
      if (use_m1_fused) {
        encoder.set_input_array(wg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(x);
        encoder.set_input_array(expert_ids);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            "q35x_m1_gate_up_swiglu_bf16");
        ensure_smem_carveout(k_gu, 0);
        cu::KernelArgs args;
        args.append(wg);
        if (g_outer) args.append(*g_outer);
        else args.append<CUdeviceptr>(0);
        args.append(wu);
        if (u_outer) args.append(*u_outer);
        else args.append<CUdeviceptr>(0);
        args.append(x);
        args.append(expert_ids);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(E_);
        args.append<int32_t>(g_outer ? static_cast<int32_t>(g_outer->size()) : 0);
        args.append<int32_t>(u_outer ? static_cast<int32_t>(u_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            k_gu,
            dim3(static_cast<uint32_t>(I_ / 4), static_cast<uint32_t>(top_k_), 1),
            dim3(32, 2, 1), {}, 0, args.args());
      } else {
        encoder.set_input_array(wg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(x);
        encoder.set_input_array(*ue_ref);
        encoder.set_input_array(*bo_ref);
        encoder.set_input_array(*pi_ref);
        encoder.set_input_array(*pt_ref);
        encoder.set_input_array(*nu_ref);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            "q35x_few_grouped_gate_up_bf16");
        ensure_smem_carveout(k_gu, 100);
        const uint32_t grid_x = moe_persistent_grid(
            k_gu, cuda_dev, static_cast<int>(p_max) * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        if (g_outer) args.append(*g_outer);
        else args.append<CUdeviceptr>(0);
        args.append(wu);
        if (u_outer) args.append(*u_outer);
        else args.append<CUdeviceptr>(0);
        args.append(x);
        args.append(*ue_ref);
        args.append(*bo_ref);
        args.append(*pi_ref);
        args.append(*pt_ref);
        args.append(*nu_ref);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(g_outer ? static_cast<int32_t>(g_outer->size()) : 0);
        args.append<int32_t>(u_outer ? static_cast<int32_t>(u_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            k_gu, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }
    } else {
      // NVFP4
      if (use_m1_fused) {
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(x);
        encoder.set_input_array(expert_ids);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            "q35x_m1_gate_up_swiglu_nvfp4");
        ensure_smem_carveout(k_gu, 0);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        if (g_outer) args.append(*g_outer);
        else args.append<CUdeviceptr>(0);
        args.append(wu);
        args.append(*su);
        if (u_outer) args.append(*u_outer);
        else args.append<CUdeviceptr>(0);
        args.append(x);
        args.append(expert_ids);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(E_);
        args.append<int32_t>(g_outer ? static_cast<int32_t>(g_outer->size()) : 0);
        args.append<int32_t>(u_outer ? static_cast<int32_t>(u_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            k_gu,
            dim3(static_cast<uint32_t>(I_ / 4), static_cast<uint32_t>(top_k_), 1),
            dim3(32, 2, 1), {}, 0, args.args());
      } else {
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(x);
        encoder.set_input_array(*ue_ref);
        encoder.set_input_array(*bo_ref);
        encoder.set_input_array(*pi_ref);
        encoder.set_input_array(*pt_ref);
        encoder.set_input_array(*nu_ref);
        encoder.set_output_array(mid);
        auto k_gu = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            "q35x_few_grouped_gate_up_nvfp4");
        ensure_smem_carveout(k_gu, 100);
        const uint32_t grid_x = moe_persistent_grid(
            k_gu, cuda_dev, static_cast<int>(p_max) * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        if (g_outer) args.append(*g_outer);
        else args.append<CUdeviceptr>(0);
        args.append(wu);
        args.append(*su);
        if (u_outer) args.append(*u_outer);
        else args.append<CUdeviceptr>(0);
        args.append(x);
        args.append(*ue_ref);
        args.append(*bo_ref);
        args.append(*pi_ref);
        args.append(*pt_ref);
        args.append(*nu_ref);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(g_outer ? static_cast<int32_t>(g_outer->size()) : 0);
        args.append<int32_t>(u_outer ? static_cast<int32_t>(u_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            k_gu, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }
    }

    auto mark_few_workspace_outputs = [&]() {
      // Mark all used persistent workspace buffers as outputs of the final
      // node so MLX's CUDA Graph DAG enforces happens-before across
      // sequential MoE layers sharing this workspace.
      encoder.set_output_array(expert_ids);
      encoder.set_output_array(expert_weights);
      encoder.set_output_array(mid);
      if (rlog_ref) encoder.set_output_array(*rlog_ref);
      if (dn_ref) encoder.set_output_array(*dn_ref);
      if (need_i8_x) {
        encoder.set_output_array(*xq_ref);
        encoder.set_output_array(*xsc_ref);
        encoder.set_output_array(*xqs_ref);
      }
      if (need_i8_mid) {
        encoder.set_output_array(*mq_ref);
        encoder.set_output_array(*msc_ref);
        encoder.set_output_array(*mqs_ref);
      }
      if (use_plan) {
        encoder.set_output_array(*ue_ref);
        encoder.set_output_array(*bo_ref);
        encoder.set_output_array(*pi_ref);
        encoder.set_output_array(*pt_ref);
        encoder.set_output_array(*nu_ref);
      }
    };

    // 3A. Decode M == 1 fast path: fused Down + weighted combine + shared gate!
    if (use_m1_fused) {
      if (dn_kq) {
        launch_quantize_i8(encoder, mid, *mq_ref, *msc_ref, *mqs_ref, P, I_);

        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(*bd);
        encoder.set_input_array(shared_out);
        encoder.set_input_array(shared_logits);
        encoder.set_output_array(out);
        mark_few_workspace_outputs();

        const std::string entry = "q35_moe_m1_down_combine_kq<" +
            std::to_string(d_fmt_) + ", " +
            (slogits_bf16 ? "true" : "false") + ">";
        auto k_dn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(*bd);
        args.append(*mq_ref);
        args.append(*msc_ref);
        args.append(*mqs_ref);
        args.append(expert_ids);
        args.append(expert_weights);
        args.append(shared_out);
        args.append(shared_logits);
        args.append(out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        encoder.add_kernel_node_raw(
            k_dn,
            dim3(static_cast<uint32_t>(H_ / 8), 1, 1),
            dim3(32, 8, 1), {}, 0, args.args());
      } else if (d_fmt_ == kFmtMxfp8) {
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(shared_out);
        encoder.set_input_array(shared_logits);
        encoder.set_output_array(out);
        mark_few_workspace_outputs();

        auto k_dn = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            slogits_bf16 ? "q35x_m1_down_combine_mxfp8<true>"
                         : "q35x_m1_down_combine_mxfp8<false>");
        ensure_smem_carveout(k_dn, 0);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(mid);
        args.append(expert_ids);
        args.append(expert_weights);
        args.append(shared_out);
        args.append(shared_logits);
        args.append(out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        encoder.add_kernel_node_raw(
            k_dn,
            dim3(static_cast<uint32_t>(H_ / 8), 1, 1),
            dim3(32, 8, 1), {}, 0, args.args());
      } else if (d_fmt_ == kFmtBf16) {
        encoder.set_input_array(wd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_input_array(shared_out);
        encoder.set_input_array(shared_logits);
        encoder.set_output_array(out);
        mark_few_workspace_outputs();

        auto k_dn = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            slogits_bf16 ? "q35x_m1_down_combine_bf16<true>"
                         : "q35x_m1_down_combine_bf16<false>");
        ensure_smem_carveout(k_dn, 0);
        cu::KernelArgs args;
        args.append(wd);
        if (d_outer) args.append(*d_outer);
        else args.append<CUdeviceptr>(0);
        args.append(mid);
        args.append(expert_ids);
        args.append(expert_weights);
        args.append(shared_out);
        args.append(shared_logits);
        args.append(out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        args.append<int32_t>(d_outer ? static_cast<int32_t>(d_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            k_dn,
            dim3(static_cast<uint32_t>(H_ / 8), 1, 1),
            dim3(32, 8, 1), {}, 0, args.args());
      } else {
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_input_array(shared_out);
        encoder.set_input_array(shared_logits);
        encoder.set_output_array(out);
        mark_few_workspace_outputs();

        auto k_dn = cu::jit_kernel(
            encoder.device(), qwen35_moe_ext_source,
            slogits_bf16 ? "q35x_m1_down_combine_nvfp4<true>"
                         : "q35x_m1_down_combine_nvfp4<false>");
        ensure_smem_carveout(k_dn, 0);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        if (d_outer) args.append(*d_outer);
        else args.append<CUdeviceptr>(0);
        args.append(mid);
        args.append(expert_ids);
        args.append(expert_weights);
        args.append(shared_out);
        args.append(shared_logits);
        args.append(out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        args.append<int32_t>(d_outer ? static_cast<int32_t>(d_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            k_dn,
            dim3(static_cast<uint32_t>(H_ / 8), 1, 1),
            dim3(32, 4, 1), {}, 0, args.args());
      }
      return;
    }

    // 3B. M = 2..32: Grouped Down projection -> down_out[P, H] + zero-atomic combine
    const array& down_out = *dn_ref;
    if (dn_kq) {
      if (use_q6k_bf16_dn) {
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(*bd);
        encoder.set_input_array(mid);
        encoder.set_input_array(*ue_ref);
        encoder.set_input_array(*bo_ref);
        encoder.set_input_array(*pi_ref);
        encoder.set_input_array(*nu_ref);
        encoder.set_output_array(down_out);
        auto k_dn = cu::jit_kernel(
            encoder.device(), qwen35_moe_source,
            "q35_moe_few_grouped_down_q6k_bf16");
        ensure_smem_carveout(k_dn, 100);
        const uint32_t grid_x = moe_persistent_grid(
            k_dn, cuda_dev, static_cast<int>(p_max) * (H_ / 64), 128);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(*bd);
        args.append(mid);
        args.append(*ue_ref);
        args.append(*bo_ref);
        args.append(*pi_ref);
        args.append(*nu_ref);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            k_dn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      } else {
        launch_quantize_i8(encoder, mid, *mq_ref, *msc_ref, *mqs_ref, P, I_);

        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(*bd);
        encoder.set_input_array(*mq_ref);
        encoder.set_input_array(*msc_ref);
        encoder.set_input_array(*mqs_ref);
        encoder.set_input_array(*ue_ref);
        encoder.set_input_array(*bo_ref);
        encoder.set_input_array(*pi_ref);
        encoder.set_input_array(*nu_ref);
        encoder.set_output_array(down_out);
        const std::string entry =
            "q35_moe_few_grouped_down_kq<" + std::to_string(d_fmt_) + ">";
        auto k_dn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(k_dn, 100);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(*bd);
        args.append(*mq_ref);
        args.append(*msc_ref);
        args.append(*mqs_ref);
        args.append(*ue_ref);
        args.append(*bo_ref);
        args.append(*pi_ref);
        args.append(*nu_ref);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            k_dn,
            dim3(static_cast<uint32_t>(H_ / 32), p_max, 1),
            dim3(32, 2, 1), {}, 0, args.args());
      }
    } else if (d_fmt_ == kFmtMxfp8) {
      encoder.set_input_array(wd);
      encoder.set_input_array(*sd);
      encoder.set_input_array(mid);
      encoder.set_input_array(*ue_ref);
      encoder.set_input_array(*bo_ref);
      encoder.set_input_array(*pi_ref);
      encoder.set_input_array(*nu_ref);
      encoder.set_output_array(down_out);
      auto k_dn = cu::jit_kernel(
          encoder.device(), qwen35_moe_ext_source,
          "q35x_few_grouped_down_mxfp8");
      ensure_smem_carveout(k_dn, 100);
      const uint32_t grid_x = moe_persistent_grid(
          k_dn, cuda_dev, static_cast<int>(p_max) * (H_ / 64), 128);
      cu::KernelArgs args;
      args.append(wd);
      args.append(*sd);
      args.append(mid);
      args.append(*ue_ref);
      args.append(*bo_ref);
      args.append(*pi_ref);
      args.append(*nu_ref);
      args.append(down_out);
      args.append<int32_t>(H_);
      args.append<int32_t>(I_);
      encoder.add_kernel_node_raw(
          k_dn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
    } else if (d_fmt_ == kFmtBf16) {
      encoder.set_input_array(wd);
      if (d_outer) encoder.set_input_array(*d_outer);
      encoder.set_input_array(mid);
      encoder.set_input_array(*ue_ref);
      encoder.set_input_array(*bo_ref);
      encoder.set_input_array(*pi_ref);
      encoder.set_input_array(*nu_ref);
      encoder.set_output_array(down_out);
      auto k_dn = cu::jit_kernel(
          encoder.device(), qwen35_moe_ext_source,
          "q35x_few_grouped_down_bf16");
      ensure_smem_carveout(k_dn, 100);
      const uint32_t grid_x = moe_persistent_grid(
          k_dn, cuda_dev, static_cast<int>(p_max) * (H_ / 64), 128);
      cu::KernelArgs args;
      args.append(wd);
      if (d_outer) args.append(*d_outer);
      else args.append<CUdeviceptr>(0);
      args.append(mid);
      args.append(*ue_ref);
      args.append(*bo_ref);
      args.append(*pi_ref);
      args.append(*nu_ref);
      args.append(down_out);
      args.append<int32_t>(H_);
      args.append<int32_t>(I_);
      args.append<int32_t>(d_outer ? static_cast<int32_t>(d_outer->size()) : 0);
      encoder.add_kernel_node_raw(
          k_dn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
    } else {
      encoder.set_input_array(wd);
      encoder.set_input_array(*sd);
      if (d_outer) encoder.set_input_array(*d_outer);
      encoder.set_input_array(mid);
      encoder.set_input_array(*ue_ref);
      encoder.set_input_array(*bo_ref);
      encoder.set_input_array(*pi_ref);
      encoder.set_input_array(*nu_ref);
      encoder.set_output_array(down_out);
      auto k_dn = cu::jit_kernel(
          encoder.device(), qwen35_moe_ext_source,
          "q35x_few_grouped_down_nvfp4");
      ensure_smem_carveout(k_dn, 100);
      const uint32_t grid_x = moe_persistent_grid(
          k_dn, cuda_dev, static_cast<int>(p_max) * (H_ / 64), 128);
      cu::KernelArgs args;
      args.append(wd);
      args.append(*sd);
      if (d_outer) args.append(*d_outer);
      else args.append<CUdeviceptr>(0);
      args.append(mid);
      args.append(*ue_ref);
      args.append(*bo_ref);
      args.append(*pi_ref);
      args.append(*nu_ref);
      args.append(down_out);
      args.append<int32_t>(H_);
      args.append<int32_t>(I_);
      args.append<int32_t>(d_outer ? static_cast<int32_t>(d_outer->size()) : 0);
      encoder.add_kernel_node_raw(
          k_dn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
    }

    // 4. Fused zero-atomic combine + shared_out * sigmoid(shared_logits)
    {
      encoder.set_input_array(shared_out);
      encoder.set_input_array(shared_logits);
      encoder.set_output_array(out);
      mark_few_workspace_outputs();

      auto k_comb = cu::jit_kernel(
          encoder.device(), qwen35_moe_source,
          slogits_bf16 ? "q35_moe_combine_shared_cuda<true, true>"
                       : "q35_moe_combine_shared_cuda<false, true>");
      cu::KernelArgs args;
      args.append(down_out);
      args.append(expert_weights);
      args.append<CUdeviceptr>(0);  // inv_perm unused when DIRECT_IDX=true
      args.append(shared_out);
      args.append(shared_logits);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(H_);
      args.append<int32_t>(top_k_);
      const int bx = combine_block_x(H_);
      const int h8 = H_ >> 3;
      encoder.add_kernel_node_raw(
          k_comb,
          dim3(static_cast<uint32_t>((h8 + bx - 1) / bx),
               static_cast<uint32_t>(M), 1),
          dim3(static_cast<uint32_t>(bx), 1, 1), {}, 0, args.args());
    }
  }

  void eval_prefill(
      cu::CommandEncoder& encoder,
      const array& x, const array& rinput, bool rinput_bf16,
      const array& shared_out, const array& shared_logits, bool slogits_bf16,
      const array& wg, const std::optional<array>& sg,
      const std::optional<array>& bg, const std::optional<array>& g_outer,
      const array& wu, const std::optional<array>& su,
      const std::optional<array>& bu, const std::optional<array>& u_outer,
      const array& wd, const std::optional<array>& sd,
      const std::optional<array>& bd, const std::optional<array>& d_outer,
      array& out, int M, int P, int max_tiles,
      bool gu_kq, bool dn_kq, bool use_hw_fp4, bool use_hw_mxfp8,
      bool use_q6k_bf16) {
    const bool gu_nvfp4 = (g_fmt_ == kFmtNVFP4);
    const bool dn_nvfp4 = (d_fmt_ == kFmtNVFP4);
    const bool gu_mxfp8 = (g_fmt_ == kFmtMxfp8);
    const bool dn_mxfp8 = (d_fmt_ == kFmtMxfp8);
    const bool use_hw_mxfp8_gu =
        gu_mxfp8 && use_hw_mxfp8 && ((H_ % 128) == 0);
    const bool use_hw_mxfp8_dn =
        dn_mxfp8 && use_hw_mxfp8 && ((I_ % 128) == 0);
    const bool fuse_mxfp8_mid = use_hw_mxfp8_gu && use_hw_mxfp8_dn;
    const bool use_q6k_bf16_gu =
        gu_kq && use_q6k_bf16 && (g_fmt_ == kFmtQ6K) && (u_fmt_ == kFmtQ6K);
    const bool use_q6k_bf16_dn =
        dn_kq && use_q6k_bf16 && (d_fmt_ == kFmtQ6K);
    const bool need_i8_x = gu_kq && !use_q6k_bf16_gu;
    const bool need_i8_mid = dn_kq && !use_q6k_bf16_dn;
    const bool need_fp4_x = gu_nvfp4 && use_hw_fp4;
    const bool need_fp4_mid = dn_nvfp4 && use_hw_fp4;
    const bool need_mxfp8_x = use_hw_mxfp8_gu;
    const bool need_mxfp8_mid = use_hw_mxfp8_dn;
    const int max_hot_tiles = (P >= 33) ? (std::min(E_, P / 33) + P / 64) : 0;
    const int max_cold_tiles = std::min(E_, P);
    const int cuda_dev = encoder.device().cuda_device();

    auto& ws = get_prefill_workspace(cuda_dev, stream().index);
    uint64_t my_gen = 0;
    size_t pf_bytes = 0;
    std::optional<array> ids_ref, wts_ref, sp_ref, inv_ref, rlog_ref;
    std::optional<array> te_ref, tb_ref, tend_ref, nt_ref, mid_ref, dn_ref;
    std::optional<array> xq_ref, xsc_ref, xqs_ref;
    std::optional<array> mq_ref, msc_ref, mqs_ref;
    std::optional<array> xfp4_ref, xfp4sc_ref, xinv_ref;
    std::optional<array> mfp4_ref, mfp4sc_ref, minv_ref;
    std::optional<array> xmx_ref, xmxsc_ref, mmx_ref, mmxsc_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          M, P, E_, max_tiles, H_, I_, router_is_weight_,
          need_i8_x, need_i8_mid, need_fp4_x, need_fp4_mid,
          need_mxfp8_x, need_mxfp8_mid, encoder);
      my_gen = ++ws.use_gen;
      pf_bytes = ws.total_bytes_locked();
      ids_ref = *ws.expert_ids;
      wts_ref = *ws.expert_weights;
      sp_ref = *ws.sorted_pairs;
      inv_ref = *ws.inv_perm;
      te_ref = *ws.tile_expert;
      tb_ref = *ws.tile_begin;
      tend_ref = *ws.tile_end;
      nt_ref = *ws.num_tiles;
      mid_ref = *ws.mid;
      dn_ref = *ws.down_out;
      if (router_is_weight_) rlog_ref = *ws.router_logits_f32;
      if (need_i8_x) {
        xq_ref = *ws.xq;
        xsc_ref = *ws.x_scales;
        xqs_ref = *ws.x_qsums;
      }
      if (need_i8_mid) {
        mq_ref = *ws.mid_q;
        msc_ref = *ws.mid_scales;
        mqs_ref = *ws.mid_qsums;
      }
      if (need_fp4_x) {
        xfp4_ref = *ws.x_fp4;
        xfp4sc_ref = *ws.x_fp4_sc;
        xinv_ref = *ws.x_inv_g;
      }
      if (need_fp4_mid) {
        mfp4_ref = *ws.mid_fp4;
        mfp4sc_ref = *ws.mid_fp4_sc;
        minv_ref = *ws.mid_inv_g;
      }
      if (need_mxfp8_x) {
        xmx_ref = *ws.x_mxfp8;
        xmxsc_ref = *ws.x_mxfp8_sc;
      }
      if (need_mxfp8_mid) {
        mmx_ref = *ws.mid_mxfp8;
        mmxsc_ref = *ws.mid_mxfp8_sc;
      }
    }
    if (pf_bytes > kIdleResidentBytes) {
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen) {
          ws.release_idle_locked();
        }
      });
    }

    const array& expert_ids = *ids_ref;
    const array& expert_weights = *wts_ref;
    const array& sorted_pairs = *sp_ref;
    const array& inv_perm = *inv_ref;
    const array& tile_expert = *te_ref;
    const array& tile_begin = *tb_ref;
    const array& tile_end = *tend_ref;
    const array& num_tiles = *nt_ref;
    const array& mid = *mid_ref;
    const array& down_out = *dn_ref;
    encoder.add_temporary(expert_ids);
    encoder.add_temporary(expert_weights);
    encoder.add_temporary(sorted_pairs);
    encoder.add_temporary(inv_perm);
    encoder.add_temporary(tile_expert);
    encoder.add_temporary(tile_begin);
    encoder.add_temporary(tile_end);
    encoder.add_temporary(num_tiles);
    encoder.add_temporary(mid);
    encoder.add_temporary(down_out);
    if (rlog_ref) encoder.add_temporary(*rlog_ref);
    if (need_i8_x) {
      encoder.add_temporary(*xq_ref);
      encoder.add_temporary(*xsc_ref);
      encoder.add_temporary(*xqs_ref);
    }
    if (need_i8_mid) {
      encoder.add_temporary(*mq_ref);
      encoder.add_temporary(*msc_ref);
      encoder.add_temporary(*mqs_ref);
    }
    if (need_fp4_x) {
      encoder.add_temporary(*xfp4_ref);
      encoder.add_temporary(*xfp4sc_ref);
      encoder.add_temporary(*xinv_ref);
    }
    if (need_fp4_mid) {
      encoder.add_temporary(*mfp4_ref);
      encoder.add_temporary(*mfp4sc_ref);
      encoder.add_temporary(*minv_ref);
    }
    if (need_mxfp8_x) {
      encoder.add_temporary(*xmx_ref);
      encoder.add_temporary(*xmxsc_ref);
    }
    if (need_mxfp8_mid) {
      encoder.add_temporary(*mmx_ref);
      encoder.add_temporary(*mmxsc_ref);
    }

    // 1. Optional exact BF16-hi+lo Router GEMM + softmax + top-K (+ optional renorm)
    if (router_is_weight_) {
      launch_router_gemm_prefill(encoder, x, rinput, rinput_bf16, *rlog_ref, M);
      launch_router_topk(
          encoder, *rlog_ref, false, rinput_bf16, expert_ids, expert_weights, M);
    } else {
      launch_router_topk(
          encoder, rinput, rinput_bf16, rinput_bf16, expert_ids, expert_weights, M);
    }

    // 2. 2-Bucket LPT route sort (Hot cnt > 32 @ BM=64 first, Cold cnt <= 32 @ BM=32)
    {
      encoder.set_input_array(expert_ids);
      encoder.set_output_array(sorted_pairs);
      encoder.set_output_array(inv_perm);
      encoder.set_output_array(tile_expert);
      encoder.set_output_array(tile_begin);
      encoder.set_output_array(tile_end);
      encoder.set_output_array(num_tiles);
      auto k_sort = cu::jit_kernel(
          encoder.device(), qwen35_moe_source, "q35_moe_route_sort_v2");
      cu::KernelArgs args;
      args.append(expert_ids);
      args.append(sorted_pairs);
      args.append(inv_perm);
      args.append(tile_expert);
      args.append(tile_begin);
      args.append(tile_end);
      args.append(num_tiles);
      args.append<int32_t>(P);
      args.append<int32_t>(E_);
      encoder.add_kernel_node_raw(
          k_sort, dim3(1, 1, 1), dim3(512, 1, 1), {}, 0, args.args());
    }

    // 3. Grouped Gate + Up + SwiGLU -> BF16 mid[P, I] (double-buffered BN=64)
    if (use_q6k_bf16_gu) {
      auto launch_gu_q6k_bf16 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(*bg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(*bu);
        encoder.set_input_array(x);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(mid);
        const std::string entry = "q35_moe_prefill_gate_up_swiglu_q6k_bf16<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(*bg);
        args.append(wu);
        args.append(*su);
        args.append(*bu);
        args.append(x);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_gu_q6k_bf16(64, false, max_hot_tiles);
      launch_gu_q6k_bf16(32, true, max_cold_tiles);
    } else if (gu_kq) {
      launch_quantize_i8(encoder, x, *xq_ref, *xsc_ref, *xqs_ref, M, H_);

      auto launch_gu_kq = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(*bg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(*bu);
        encoder.set_input_array(*xq_ref);
        encoder.set_input_array(*xsc_ref);
        encoder.set_input_array(*xqs_ref);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(mid);
        const std::string entry = "q35_moe_prefill_gate_up_swiglu_kq<" +
            std::to_string(g_fmt_) + ", " + std::to_string(u_fmt_) + ", " +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(*bg);
        args.append(wu);
        args.append(*su);
        args.append(*bu);
        args.append(*xq_ref);
        args.append(*xsc_ref);
        args.append(*xqs_ref);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_gu_kq(64, false, max_hot_tiles);
      launch_gu_kq(32, true, max_cold_tiles);
    } else if (use_hw_mxfp8_gu) {
      launch_quantize_mxfp8(encoder, x, *xmx_ref, *xmxsc_ref, M, H_);

      auto launch_gu_mxfp8_hw = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(*xmx_ref);
        encoder.set_input_array(*xmxsc_ref);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        if (fuse_mxfp8_mid) {
          encoder.set_output_array(*mmx_ref);
          encoder.set_output_array(*mmxsc_ref);
        } else {
          encoder.set_output_array(mid);
        }
        const std::string entry = "q35x_prefill_gate_up_swiglu_mxfp8_hw<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ", " +
            (fuse_mxfp8_mid ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_ext_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(wu);
        args.append(*su);
        args.append(*xmx_ref);
        args.append(*xmxsc_ref);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        if (fuse_mxfp8_mid) {
          args.append(*mmx_ref);
          args.append(*mmxsc_ref);
        } else {
          args.append(mid);
          args.append<CUdeviceptr>(0);
        }
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_gu_mxfp8_hw(64, false, max_hot_tiles);
      launch_gu_mxfp8_hw(32, true, max_cold_tiles);
    } else if (gu_mxfp8) {
      auto launch_gu_mxfp8 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        encoder.set_input_array(x);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(mid);
        const std::string entry = "q35x_prefill_gate_up_swiglu_mxfp8<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_ext_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        args.append(wu);
        args.append(*su);
        args.append(x);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_gu_mxfp8(64, false, max_hot_tiles);
      launch_gu_mxfp8(32, true, max_cold_tiles);
    } else if (use_hw_fp4) {
      launch_quantize_nvfp4(encoder, x, *xfp4_ref, *xfp4sc_ref, *xinv_ref, M, H_);

      auto launch_gu_fp4 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(*xfp4_ref);
        encoder.set_input_array(*xfp4sc_ref);
        encoder.set_input_array(*xinv_ref);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(mid);
        const std::string entry = "q35_moe_prefill_gate_up_swiglu_fp4<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        if (g_outer) args.append(*g_outer);
        else args.append<CUdeviceptr>(0);
        args.append(wu);
        args.append(*su);
        if (u_outer) args.append(*u_outer);
        else args.append<CUdeviceptr>(0);
        args.append(*xfp4_ref);
        args.append(*xfp4sc_ref);
        args.append(*xinv_ref);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(g_outer ? static_cast<int32_t>(g_outer->size()) : 0);
        args.append<int32_t>(u_outer ? static_cast<int32_t>(u_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_gu_fp4(64, false, max_hot_tiles);
      launch_gu_fp4(32, true, max_cold_tiles);
    } else {
      auto launch_gu_bf16 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wg);
        encoder.set_input_array(*sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(*su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(x);
        encoder.set_input_array(sorted_pairs);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(mid);
        const std::string entry = "q35_moe_prefill_gate_up_swiglu_nvfp4_bf16<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (I_ / 64), 128);
        cu::KernelArgs args;
        args.append(wg);
        args.append(*sg);
        if (g_outer) args.append(*g_outer);
        else args.append<CUdeviceptr>(0);
        args.append(wu);
        args.append(*su);
        if (u_outer) args.append(*u_outer);
        else args.append<CUdeviceptr>(0);
        args.append(x);
        args.append(sorted_pairs);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(mid);
        args.append<int32_t>(I_);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(g_outer ? static_cast<int32_t>(g_outer->size()) : 0);
        args.append<int32_t>(u_outer ? static_cast<int32_t>(u_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_gu_bf16(64, false, max_hot_tiles);
      launch_gu_bf16(32, true, max_cold_tiles);
    }

    // 4. Grouped Down Projection -> coalesced streaming BF16 down_out[P, H]
    //    Persistent 1D tile-major grid keeps mid/mid_q/mid_fp4 hot in L2
    //    across all H/64 blocks of each tile with zero empty CTAs.
    if (use_q6k_bf16_dn) {
      auto launch_dn_q6k_bf16 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(*bd);
        encoder.set_input_array(mid);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        const std::string entry = "q35_moe_prefill_down_q6k_bf16<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (H_ / 64), 128);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(*bd);
        args.append(mid);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_dn_q6k_bf16(64, false, max_hot_tiles);
      launch_dn_q6k_bf16(32, true, max_cold_tiles);
    } else if (dn_kq) {
      launch_quantize_i8(encoder, mid, *mq_ref, *msc_ref, *mqs_ref, P, I_);

      auto launch_dn_kq = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(*bd);
        encoder.set_input_array(*mq_ref);
        encoder.set_input_array(*msc_ref);
        encoder.set_input_array(*mqs_ref);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        const std::string entry = "q35_moe_prefill_down_kq<" +
            std::to_string(d_fmt_) + ", " + std::to_string(bm) + ", " +
            (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (H_ / 64), 128);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(*bd);
        args.append(*mq_ref);
        args.append(*msc_ref);
        args.append(*mqs_ref);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_dn_kq(64, false, max_hot_tiles);
      launch_dn_kq(32, true, max_cold_tiles);
    } else if (use_hw_mxfp8_dn) {
      if (!fuse_mxfp8_mid) {
        launch_quantize_mxfp8(encoder, mid, *mmx_ref, *mmxsc_ref, P, I_);
      }

      auto launch_dn_mxfp8_hw = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(*mmx_ref);
        encoder.set_input_array(*mmxsc_ref);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        const std::string entry = "q35x_prefill_down_mxfp8_hw<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_ext_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (H_ / 64), 128);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(*mmx_ref);
        args.append(*mmxsc_ref);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_dn_mxfp8_hw(64, false, max_hot_tiles);
      launch_dn_mxfp8_hw(32, true, max_cold_tiles);
    } else if (dn_mxfp8) {
      auto launch_dn_mxfp8 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        encoder.set_input_array(mid);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        const std::string entry = "q35x_prefill_down_mxfp8<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_ext_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (H_ / 64), 128);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        args.append(mid);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_dn_mxfp8(64, false, max_hot_tiles);
      launch_dn_mxfp8(32, true, max_cold_tiles);
    } else if (use_hw_fp4) {
      launch_quantize_nvfp4(
          encoder, mid, *mfp4_ref, *mfp4sc_ref, *minv_ref, P, I_);

      auto launch_dn_fp4 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_input_array(*mfp4_ref);
        encoder.set_input_array(*mfp4sc_ref);
        encoder.set_input_array(*minv_ref);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        const std::string entry = "q35x_prefill_down_fp4<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_ext_source, entry);
        const uint32_t grid_x =
            moe_persistent_grid(fn, cuda_dev, max_bucket * (H_ / 64), 128);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        if (d_outer) args.append(*d_outer);
        else args.append<CUdeviceptr>(0);
        args.append(*mfp4_ref);
        args.append(*mfp4sc_ref);
        args.append(*minv_ref);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(d_outer ? static_cast<int32_t>(d_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_dn_fp4(64, false, max_hot_tiles);
      launch_dn_fp4(32, true, max_cold_tiles);
    } else {
      auto launch_dn_bf16 = [&](int bm, bool is_cold, int max_bucket) {
        if (max_bucket <= 0) return;
        encoder.set_input_array(wd);
        encoder.set_input_array(*sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_input_array(mid);
        encoder.set_input_array(tile_expert);
        encoder.set_input_array(tile_begin);
        encoder.set_input_array(tile_end);
        encoder.set_input_array(num_tiles);
        encoder.set_output_array(down_out);
        const std::string entry = "q35_moe_prefill_down_nvfp4_bf16<" +
            std::to_string(bm) + ", " + (is_cold ? "true" : "false") + ">";
        auto fn = cu::jit_kernel(encoder.device(), qwen35_moe_source, entry);
        ensure_smem_carveout(fn, 100);
        cu::KernelArgs args;
        args.append(wd);
        args.append(*sd);
        if (d_outer) args.append(*d_outer);
        else args.append<CUdeviceptr>(0);
        args.append(mid);
        args.append(tile_expert);
        args.append(tile_begin);
        args.append(tile_end);
        args.append(num_tiles);
        args.append(down_out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(d_outer ? static_cast<int32_t>(d_outer->size()) : 0);
        encoder.add_kernel_node_raw(
            fn,
            dim3(static_cast<uint32_t>(H_ / 64),
                 static_cast<uint32_t>(max_bucket), 1),
            dim3(32, 4, 1), {}, 0, args.args());
      };
      launch_dn_bf16(64, false, max_hot_tiles);
      launch_dn_bf16(32, true, max_cold_tiles);
    }

    // 5. Zero-atomic fused weighted combine + shared_out * sigmoid(shared_logits)
    //    Mark all used persistent workspace buffers as outputs of this final
    //    node for strict CUDA Graph happens-before across layers.
    {
      encoder.set_input_array(shared_out);
      encoder.set_input_array(shared_logits);
      encoder.set_output_array(out);
      encoder.set_output_array(expert_ids);
      encoder.set_output_array(expert_weights);
      encoder.set_output_array(sorted_pairs);
      encoder.set_output_array(inv_perm);
      encoder.set_output_array(tile_expert);
      encoder.set_output_array(tile_begin);
      encoder.set_output_array(tile_end);
      encoder.set_output_array(num_tiles);
      encoder.set_output_array(mid);
      encoder.set_output_array(down_out);
      if (rlog_ref) encoder.set_output_array(*rlog_ref);
      if (need_i8_x) {
        encoder.set_output_array(*xq_ref);
        encoder.set_output_array(*xsc_ref);
        encoder.set_output_array(*xqs_ref);
      }
      if (need_i8_mid) {
        encoder.set_output_array(*mq_ref);
        encoder.set_output_array(*msc_ref);
        encoder.set_output_array(*mqs_ref);
      }
      if (need_fp4_x) {
        encoder.set_output_array(*xfp4_ref);
        encoder.set_output_array(*xfp4sc_ref);
        encoder.set_output_array(*xinv_ref);
      }
      if (need_fp4_mid) {
        encoder.set_output_array(*mfp4_ref);
        encoder.set_output_array(*mfp4sc_ref);
        encoder.set_output_array(*minv_ref);
      }
      if (need_mxfp8_x) {
        encoder.set_output_array(*xmx_ref);
        encoder.set_output_array(*xmxsc_ref);
      }
      if (need_mxfp8_mid) {
        encoder.set_output_array(*mmx_ref);
        encoder.set_output_array(*mmxsc_ref);
      }

      auto k_comb = cu::jit_kernel(
          encoder.device(), qwen35_moe_source,
          slogits_bf16 ? "q35_moe_combine_shared_cuda<true, false>"
                       : "q35_moe_combine_shared_cuda<false, false>");
      cu::KernelArgs args;
      args.append(down_out);
      args.append(expert_weights);
      args.append(inv_perm);
      args.append(shared_out);
      args.append(shared_logits);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(H_);
      args.append<int32_t>(top_k_);
      const int bx = combine_block_x(H_);
      const int h8 = H_ >> 3;
      encoder.add_kernel_node_raw(
          k_comb,
          dim3(static_cast<uint32_t>((h8 + bx - 1) / bx),
               static_cast<uint32_t>(M), 1),
          dim3(static_cast<uint32_t>(bx), 1, 1), {}, 0, args.args());
    }
  }

  int E_;
  int H_;
  int I_;
  int top_k_;
  bool norm_topk_prob_;
  bool router_is_weight_;
  int g_fmt_;
  int u_fmt_;
  int d_fmt_;
  int idx_sg_;
  int idx_su_;
  int idx_sd_;
  int idx_bg_;
  int idx_bu_;
  int idx_bd_;
  int idx_go_;
  int idx_uo_;
  int idx_do_;
  bool prefer_lower_id_;
  bool force_fp32_softmax_;
};

}  // namespace

static mlx_array* qwen35_moe_cuda_impl(
    mlx_array* x_h,
    mlx_array* router_input_h,
    bool router_is_weight,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* bg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* bu_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* bd_h,
    mlx_array* d_outer_h,
    int32_t g_fmt,
    int32_t u_fmt,
    int32_t d_fmt,
    int32_t top_k,
    bool norm_topk_prob,
    bool prefer_lower_id,
    bool force_fp32_softmax) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen35_moe;
    if (detail::in_grad_tracing() ||
        !x_h || !router_input_h || !shared_out_h || !shared_logits_h ||
        !wg_h || !wu_h || !wd_h ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    if (!is_supported_fmt(g_fmt) || !is_supported_fmt(u_fmt) ||
        !is_supported_fmt(d_fmt)) {
      return nullptr;
    }
    if (!is_gu_fmt_pair_compatible(g_fmt, u_fmt)) {
      return nullptr;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& rinput = *reinterpret_cast<array*>(router_input_h);
    const auto& shared_out = *reinterpret_cast<array*>(shared_out_h);
    const auto& shared_logits = *reinterpret_cast<array*>(shared_logits_h);
    const auto& wg = *reinterpret_cast<array*>(wg_h);
    const auto& wu = *reinterpret_cast<array*>(wu_h);
    const auto& wd = *reinterpret_cast<array*>(wd_h);
    const array* sg = sg_h ? reinterpret_cast<array*>(sg_h) : nullptr;
    const array* su = su_h ? reinterpret_cast<array*>(su_h) : nullptr;
    const array* sd = sd_h ? reinterpret_cast<array*>(sd_h) : nullptr;
    const array* bg = bg_h ? reinterpret_cast<array*>(bg_h) : nullptr;
    const array* bu = bu_h ? reinterpret_cast<array*>(bu_h) : nullptr;
    const array* bd = bd_h ? reinterpret_cast<array*>(bd_h) : nullptr;
    const array* g_outer = g_outer_h ? reinterpret_cast<array*>(g_outer_h) : nullptr;
    const array* u_outer = u_outer_h ? reinterpret_cast<array*>(u_outer_h) : nullptr;
    const array* d_outer = d_outer_h ? reinterpret_cast<array*>(d_outer_h) : nullptr;

    if (x.dtype() != bfloat16 || x.ndim() != 2) return nullptr;
    const int M = x.shape(0);
    const int H = x.shape(1);
    if (M < 1 || M > 65535 || H < 256 || (H % 256) != 0) return nullptr;

    const bool any_bf16 =
        (g_fmt == kFmtBf16) || (u_fmt == kFmtBf16) || (d_fmt == kFmtBf16);
    if (any_bf16 && M > kFewMaxRows) return nullptr;

    if (wg.ndim() != 3) return nullptr;
    const int E = wg.shape(0);
    const int I = wg.shape(1);
    if (E < 1 || E > kMaxExperts || top_k < 1 || top_k > kMaxTopK ||
        top_k > E) {
      return nullptr;
    }
    if (I < 64 || (I % 64) != 0) return nullptr;

    const int64_t p64 = static_cast<int64_t>(M) * top_k;
    const int64_t max_tiles = (p64 + 63) / 64 + E;
    if (p64 > 262144 || max_tiles > 65535) return nullptr;

    if ((rinput.dtype() != bfloat16 && rinput.dtype() != float32) ||
        rinput.ndim() != 2) {
      return nullptr;
    }
    if (router_is_weight) {
      if (rinput.shape(0) != E || rinput.shape(1) != H) return nullptr;
    } else {
      if (rinput.shape(0) != M || rinput.shape(1) != E) return nullptr;
    }
    if (shared_out.dtype() != bfloat16 ||
        shared_out.size() != static_cast<size_t>(M) * static_cast<size_t>(H)) {
      return nullptr;
    }
    if ((shared_logits.dtype() != bfloat16 && shared_logits.dtype() != float32) ||
        shared_logits.size() != static_cast<size_t>(M)) {
      return nullptr;
    }

    if (!validate_bank(wg, sg, bg, g_outer, g_fmt, E, I, H) ||
        !validate_bank(wu, su, bu, u_outer, u_fmt, E, I, H) ||
        !validate_bank(wd, sd, bd, d_outer, d_fmt, E, H, I)) {
      return nullptr;
    }

    std::vector<array> inputs;
    inputs.reserve(16);
    inputs.insert(
        inputs.end(),
        {x, rinput, shared_out, shared_logits, wg, wu, wd});

    auto push_opt = [&](const array* a) -> int {
      if (!a) return -1;
      const int idx = static_cast<int>(inputs.size());
      inputs.push_back(*a);
      return idx;
    };
    const int idx_sg = push_opt(sg);
    const int idx_su = push_opt(su);
    const int idx_sd = push_opt(sd);
    const int idx_bg = push_opt(bg);
    const int idx_bu = push_opt(bu);
    const int idx_bd = push_opt(bd);
    const int idx_go = push_opt(g_outer);
    const int idx_uo = push_opt(u_outer);
    const int idx_do = push_opt(d_outer);

    auto result = array(
        x.shape(), bfloat16,
        std::make_shared<Qwen35MoeCuda>(
            default_stream(Device::gpu),
            E, H, I, top_k, norm_topk_prob, router_is_weight,
            g_fmt, u_fmt, d_fmt,
            idx_sg, idx_su, idx_sd,
            idx_bg, idx_bu, idx_bd,
            idx_go, idx_uo, idx_do,
            prefer_lower_id, force_fp32_softmax),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen35_moe_cuda: %s\n", e.what());
    return nullptr;
  }
}

}  // namespace mlx::core::qwen35_moe

extern "C" mlx_array* mlx_qwen35_moe_cuda(
    mlx_array* x_h,
    mlx_array* router_input_h,
    bool router_is_weight,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* bg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* bu_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* bd_h,
    mlx_array* d_outer_h,
    int32_t g_fmt,
    int32_t u_fmt,
    int32_t d_fmt,
    int32_t top_k,
    bool norm_topk_prob) {
  return mlx::core::qwen35_moe::qwen35_moe_cuda_impl(
      x_h, router_input_h, router_is_weight, shared_out_h, shared_logits_h,
      wg_h, sg_h, bg_h, g_outer_h, wu_h, su_h, bu_h, u_outer_h,
      wd_h, sd_h, bd_h, d_outer_h, g_fmt, u_fmt, d_fmt, top_k, norm_topk_prob,
      /*prefer_lower_id=*/false, /*force_fp32_softmax=*/false);
}

extern "C" mlx_array* mlx_qwen4_moe_kquant_cuda(
    mlx_array* x_h,
    mlx_array* router_input_h,
    bool router_is_weight,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* bg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* bu_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* bd_h,
    mlx_array* d_outer_h,
    int32_t g_fmt,
    int32_t u_fmt,
    int32_t d_fmt,
    int32_t top_k,
    bool norm_topk_prob) {
  return mlx::core::qwen35_moe::qwen35_moe_cuda_impl(
      x_h, router_input_h, router_is_weight, shared_out_h, shared_logits_h,
      wg_h, sg_h, bg_h, g_outer_h, wu_h, su_h, bu_h, u_outer_h,
      wd_h, sd_h, bd_h, d_outer_h, g_fmt, u_fmt, d_fmt, top_k, norm_topk_prob,
      /*prefer_lower_id=*/true, /*force_fp32_softmax=*/true);
}

#else

extern "C" mlx_array* mlx_qwen35_moe_cuda(
    mlx_array* x_h,
    mlx_array* router_input_h,
    bool router_is_weight,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* bg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* bu_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* bd_h,
    mlx_array* d_outer_h,
    int32_t g_fmt,
    int32_t u_fmt,
    int32_t d_fmt,
    int32_t top_k,
    bool norm_topk_prob) {
  (void)x_h;
  (void)router_input_h;
  (void)router_is_weight;
  (void)shared_out_h;
  (void)shared_logits_h;
  (void)wg_h;
  (void)sg_h;
  (void)bg_h;
  (void)g_outer_h;
  (void)wu_h;
  (void)su_h;
  (void)bu_h;
  (void)u_outer_h;
  (void)wd_h;
  (void)sd_h;
  (void)bd_h;
  (void)d_outer_h;
  (void)g_fmt;
  (void)u_fmt;
  (void)d_fmt;
  (void)top_k;
  (void)norm_topk_prob;
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_moe_kquant_cuda(
    mlx_array* x_h,
    mlx_array* router_input_h,
    bool router_is_weight,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* bg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* bu_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* bd_h,
    mlx_array* d_outer_h,
    int32_t g_fmt,
    int32_t u_fmt,
    int32_t d_fmt,
    int32_t top_k,
    bool norm_topk_prob) {
  (void)x_h;
  (void)router_input_h;
  (void)router_is_weight;
  (void)shared_out_h;
  (void)shared_logits_h;
  (void)wg_h;
  (void)sg_h;
  (void)bg_h;
  (void)g_outer_h;
  (void)wu_h;
  (void)su_h;
  (void)bu_h;
  (void)u_outer_h;
  (void)wd_h;
  (void)sd_h;
  (void)bd_h;
  (void)d_outer_h;
  (void)g_fmt;
  (void)u_fmt;
  (void)d_fmt;
  (void)top_k;
  (void)norm_topk_prob;
  return nullptr;
}

#endif
