#pragma once

#include "cuda/qwen4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace mlx_node::qwen4_cuda {

constexpr int kDff = 640;
constexpr int kMaxExperts = 512;
// Keep small decode/verify workspaces (<= 16 MiB) resident across inter-step
// idle periods so CUDA Graph buffer addresses stay stable and decode avoids
// per-step cudaMallocAsync/cudaFreeAsync churn. Larger prefill workspaces
// (> 16 MiB) are still released once the stream drains.
constexpr size_t kWorkspaceIdleResidentBytes = 16ULL << 20;

inline size_t optional_array_bytes(const std::optional<mlx::core::array>& opt) {
  return opt ? opt->nbytes() : 0;
}

template <typename Workspace>
inline void schedule_idle_release(
    Workspace& ws,
    uint64_t my_gen,
    size_t allocated_bytes,
    mlx::core::cu::CommandEncoder& encoder,
    size_t keep_resident_bytes = kWorkspaceIdleResidentBytes) {
  if (allocated_bytes <= keep_resident_bytes) {
    return;
  }
  encoder.add_completed_handler([&ws, my_gen, keep_resident_bytes]() {
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.use_gen == my_gen &&
        ws.allocated_bytes_locked() > keep_resident_bytes) {
      ws.reset_locked();
    }
  });
}

// Request maximum L1/SMEM carveout (100% shared memory) once per JIT kernel
// so Blackwell/Hopper SMs pack 3+ CTAs/SM for 32 KB staged kernels instead of
// falling back to the 32 KB default split (1 CTA/SM).
inline void ensure_smem_carveout(CUfunction fn, int pct) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> done;
  std::lock_guard<std::mutex> lk(mu);
  auto it = done.find(fn);
  if (it != done.end() && it->second >= pct) {
    return;
  }
  (void)cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, pct);
  done[fn] = pct;
}

inline int moe_device_sm_count(int cuda_dev) {
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(cuda_dev);
  if (it != cache.end()) {
    return it->second;
  }
  int count = 0;
  if (cuDeviceGetAttribute(
          &count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cuda_dev) !=
          CUDA_SUCCESS ||
      count <= 0) {
    count = 48;
  }
  cache[cuda_dev] = count;
  return count;
}

inline uint32_t moe_persistent_grid(
    CUfunction fn, int cuda_dev, int max_units, int threads) {
  if (max_units <= 0) {
    return 0;
  }
  int active_blocks = 0;
  {
    static std::mutex mu;
    static std::unordered_map<CUfunction, int> occ_cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = occ_cache.find(fn);
    if (it != occ_cache.end()) {
      active_blocks = it->second;
    } else {
      if (cuOccupancyMaxActiveBlocksPerMultiprocessor(
              &active_blocks, fn, threads, 0) != CUDA_SUCCESS ||
          active_blocks <= 0) {
        active_blocks = 2;
      }
      occ_cache[fn] = active_blocks;
    }
  }
  const int sm_count = moe_device_sm_count(cuda_dev);
  const int persistent = std::max(1, active_blocks * sm_count);
  return static_cast<uint32_t>(std::min(max_units, persistent));
}

// Persistent per-(device, stream) workspace for Qwen4MoePrefillCuda.
// Reuses one bucketed workspace across all 48 sequential layers during prefill,
// and releases all buffers back to the allocator when the stream goes idle
// (reclaiming 360-612 MB of VRAM after prefill completes).
struct Qwen4MoePrefillWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  int cap_m = 0;
  int cap_p = 0;
  int cap_tiles = 0;
  std::optional<mlx::core::array> sorted_pairs;
  std::optional<mlx::core::array> inv_perm;
  std::optional<mlx::core::array> tile_expert;
  std::optional<mlx::core::array> tile_begin;
  std::optional<mlx::core::array> tile_end;
  std::optional<mlx::core::array> num_tiles;
  std::optional<mlx::core::array> xq;
  std::optional<mlx::core::array> x_scales;
  std::optional<mlx::core::array> x_qsums;
  std::optional<mlx::core::array> mid_q;
  std::optional<mlx::core::array> mid_sc;
  std::optional<mlx::core::array> mid_qsum;
  std::optional<mlx::core::array> down_out;

  size_t allocated_bytes_locked() const {
    return optional_array_bytes(sorted_pairs) + optional_array_bytes(inv_perm) +
        optional_array_bytes(tile_expert) + optional_array_bytes(tile_begin) +
        optional_array_bytes(tile_end) + optional_array_bytes(num_tiles) +
        optional_array_bytes(xq) + optional_array_bytes(x_scales) +
        optional_array_bytes(x_qsums) + optional_array_bytes(mid_q) +
        optional_array_bytes(mid_sc) + optional_array_bytes(mid_qsum) +
        optional_array_bytes(down_out);
  }

  void reset_locked() {
    sorted_pairs.reset();
    inv_perm.reset();
    tile_expert.reset();
    tile_begin.reset();
    tile_end.reset();
    num_tiles.reset();
    xq.reset();
    x_scales.reset();
    x_qsums.reset();
    mid_q.reset();
    mid_sc.reset();
    mid_qsum.reset();
    down_out.reset();
    cap_m = 0;
    cap_p = 0;
    cap_tiles = 0;
  }

  void ensure_locked(
      int M, int P, int max_tiles, mlx::core::cu::CommandEncoder& encoder) {
    if (M <= cap_m && P <= cap_p && max_tiles <= cap_tiles && down_out) {
      return;
    }

    int bm = M <= 256 ? 256
        : (M <= 512 ? 512
        : (M <= 2048 ? 2048
        : (M <= 4096 ? 4096
        : (M <= 6144 ? 6144
        : (M <= 8192 ? 8192 : ((M + 1023) / 1024) * 1024)))));
    int bp = std::max(P, bm * 10);
    int bt = std::max(max_tiles, (bp + 63) / 64 + kMaxExperts);

    // Allocate into locals first so OOM leaves existing workspace intact.
    auto new_sorted_pairs = alloc_persistent({bp}, mlx::core::int32, encoder);
    auto new_inv_perm = alloc_persistent({bp}, mlx::core::int32, encoder);
    auto new_tile_expert = alloc_persistent({bt}, mlx::core::int32, encoder);
    auto new_tile_begin = alloc_persistent({bt}, mlx::core::int32, encoder);
    auto new_tile_end = alloc_persistent({bt}, mlx::core::int32, encoder);
    // [0] = total_tiles, [1] = num_hot_tiles (BM=64 hot + BM=32 cold split)
    auto new_num_tiles = alloc_persistent({2}, mlx::core::int32, encoder);
    auto new_xq = alloc_persistent({bm * kH}, mlx::core::uint8, encoder);
    auto new_x_scales =
        alloc_persistent({bm * (kH / 256)}, mlx::core::float32, encoder);
    auto new_x_qsums =
        alloc_persistent({bm * (kH / 32)}, mlx::core::int16, encoder);
    auto new_mid_q = alloc_persistent({bp, kDff}, mlx::core::uint8, encoder);
    auto new_mid_sc =
        alloc_persistent({bp, kDff / 64}, mlx::core::float32, encoder);
    auto new_mid_qsum =
        alloc_persistent({bp, kDff / 32}, mlx::core::int16, encoder);
    auto new_down_out =
        alloc_persistent({bp, kH}, mlx::core::bfloat16, encoder);

    auto retire = [&](std::optional<mlx::core::array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    retire(sorted_pairs);
    retire(inv_perm);
    retire(tile_expert);
    retire(tile_begin);
    retire(tile_end);
    retire(num_tiles);
    retire(xq);
    retire(x_scales);
    retire(x_qsums);
    retire(mid_q);
    retire(mid_sc);
    retire(mid_qsum);
    retire(down_out);

    sorted_pairs.emplace(std::move(new_sorted_pairs));
    inv_perm.emplace(std::move(new_inv_perm));
    tile_expert.emplace(std::move(new_tile_expert));
    tile_begin.emplace(std::move(new_tile_begin));
    tile_end.emplace(std::move(new_tile_end));
    num_tiles.emplace(std::move(new_num_tiles));
    xq.emplace(std::move(new_xq));
    x_scales.emplace(std::move(new_x_scales));
    x_qsums.emplace(std::move(new_x_qsums));
    mid_q.emplace(std::move(new_mid_q));
    mid_sc.emplace(std::move(new_mid_sc));
    mid_qsum.emplace(std::move(new_mid_qsum));
    down_out.emplace(std::move(new_down_out));
    cap_m = bm;
    cap_p = bp;
    cap_tiles = bt;
  }
};

inline Qwen4MoePrefillWorkspace& get_prefill_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers are not destroyed during process teardown.
  static auto* map = new std::unordered_map<uint64_t, Qwen4MoePrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen4MoePrefillWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(mu);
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
  uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

// Persistent per-(device, stream) workspace for Qwen4MoeFewCuda (M <= 16).
// Eliminates 6-10 cudaMallocAsync calls per MoE layer (288-480/token) during
// decode/verify while releasing buffers automatically when the stream is idle.
struct Qwen4MoeFewWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  int cap_m = 0;
  int cap_p = 0;
  std::optional<mlx::core::array> xq;
  std::optional<mlx::core::array> x_scales;
  std::optional<mlx::core::array> x_sums;
  std::optional<mlx::core::array> mid;
  std::optional<mlx::core::array> down_pairs;
  std::optional<mlx::core::array> shared_mid;
  std::optional<mlx::core::array> unique_experts;
  std::optional<mlx::core::array> bucket_offsets;
  std::optional<mlx::core::array> pair_indices;
  std::optional<mlx::core::array> num_unique;

  size_t allocated_bytes_locked() const {
    return optional_array_bytes(xq) + optional_array_bytes(x_scales) +
        optional_array_bytes(x_sums) + optional_array_bytes(mid) +
        optional_array_bytes(down_pairs) + optional_array_bytes(shared_mid) +
        optional_array_bytes(unique_experts) +
        optional_array_bytes(bucket_offsets) +
        optional_array_bytes(pair_indices) + optional_array_bytes(num_unique);
  }

  void reset_locked() {
    xq.reset();
    x_scales.reset();
    x_sums.reset();
    mid.reset();
    down_pairs.reset();
    shared_mid.reset();
    unique_experts.reset();
    bucket_offsets.reset();
    pair_indices.reset();
    num_unique.reset();
    cap_m = 0;
    cap_p = 0;
  }

  void ensure_locked(
      int M,
      int P,
      bool need_down_pairs,
      bool need_shared,
      bool need_grouping,
      mlx::core::cu::CommandEncoder& encoder) {
    const bool grow_core =
        (M > cap_m || P > cap_p || !xq || !x_scales || !x_sums || !mid);
    const bool alloc_down = need_down_pairs && (grow_core || !down_pairs);
    const bool alloc_shared = need_shared && (grow_core || !shared_mid);
    const bool alloc_group =
        need_grouping &&
        (grow_core || !unique_experts || !bucket_offsets || !pair_indices ||
         !num_unique);
    if (!grow_core && !alloc_down && !alloc_shared && !alloc_group) {
      return;
    }

    const int bm = grow_core ? std::max(M, 16) : cap_m;
    const int bp = grow_core ? std::max(P, 256) : cap_p;

    // Allocate into locals first so OOM leaves existing workspace intact.
    std::optional<mlx::core::array> new_xq, new_x_scales, new_x_sums, new_mid;
    std::optional<mlx::core::array> new_down_pairs, new_shared_mid;
    std::optional<mlx::core::array> new_unique_experts, new_bucket_offsets,
        new_pair_indices, new_num_unique;

    if (grow_core) {
      new_xq.emplace(alloc_persistent({bm * kH}, mlx::core::uint8, encoder));
      new_x_scales.emplace(
          alloc_persistent({bm * (kH / 32)}, mlx::core::float32, encoder));
      new_x_sums.emplace(
          alloc_persistent({bm * (kH / 32)}, mlx::core::float32, encoder));
      new_mid.emplace(
          alloc_persistent({bp, kDff}, mlx::core::bfloat16, encoder));
    }
    if (alloc_down) {
      new_down_pairs.emplace(
          alloc_persistent({bp, kH}, mlx::core::bfloat16, encoder));
    }
    if (alloc_shared) {
      new_shared_mid.emplace(
          alloc_persistent({bm, kDff}, mlx::core::bfloat16, encoder));
    }
    if (alloc_group) {
      new_unique_experts.emplace(
          alloc_persistent({bp}, mlx::core::int32, encoder));
      new_bucket_offsets.emplace(
          alloc_persistent({bp + 1}, mlx::core::int32, encoder));
      new_pair_indices.emplace(
          alloc_persistent({bp}, mlx::core::int32, encoder));
      new_num_unique.emplace(alloc_persistent({1}, mlx::core::int32, encoder));
    }

    auto retire = [&](std::optional<mlx::core::array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (grow_core) {
      retire(xq);
      retire(x_scales);
      retire(x_sums);
      retire(mid);
      retire(down_pairs);
      retire(shared_mid);
      retire(unique_experts);
      retire(bucket_offsets);
      retire(pair_indices);
      retire(num_unique);
      xq = std::move(new_xq);
      x_scales = std::move(new_x_scales);
      x_sums = std::move(new_x_sums);
      mid = std::move(new_mid);
      cap_m = bm;
      cap_p = bp;
    }
    if (alloc_down) {
      retire(down_pairs);
      down_pairs = std::move(new_down_pairs);
    }
    if (alloc_shared) {
      retire(shared_mid);
      shared_mid = std::move(new_shared_mid);
    }
    if (alloc_group) {
      retire(unique_experts);
      retire(bucket_offsets);
      retire(pair_indices);
      retire(num_unique);
      unique_experts = std::move(new_unique_experts);
      bucket_offsets = std::move(new_bucket_offsets);
      pair_indices = std::move(new_pair_indices);
      num_unique = std::move(new_num_unique);
    }
  }
};

inline Qwen4MoeFewWorkspace& get_few_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, Qwen4MoeFewWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen4MoeFewWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(mu);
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
  uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

// Validate a routed expert weight/scale/bias bank in either 3D [E, rows, cols]
// or 2D [E * rows, cols] layout. Returns E or -1 on mismatch.
inline int expert_bank_count(
    const mlx::core::array& a,
    mlx::core::Dtype expected_dtype,
    int rows_per_exp,
    int expected_cols) {
  if (a.dtype() != expected_dtype) {
    return -1;
  }
  if (a.ndim() == 3) {
    if (a.shape(1) != rows_per_exp || a.shape(2) != expected_cols) {
      return -1;
    }
    return a.shape(0);
  }
  if (a.ndim() == 2) {
    if (a.shape(1) != expected_cols || a.shape(0) <= 0 ||
        a.shape(0) % rows_per_exp != 0) {
      return -1;
    }
    return a.shape(0) / rows_per_exp;
  }
  return -1;
}

inline bool check_2d_bank(
    const mlx::core::array& a, mlx::core::Dtype dt, int rows, int cols) {
  return a.dtype() == dt && a.ndim() == 2 && a.shape(0) == rows &&
      a.shape(1) == cols;
}

// Common validation for routed banks and routing metadata.
inline bool validate_routed_inputs(
    const mlx::core::array& x,
    const mlx::core::array& ids,
    const mlx::core::array& scores,
    const mlx::core::array& wg,
    const mlx::core::array& sg,
    const mlx::core::array& bg,
    const mlx::core::array& wu,
    const mlx::core::array& su,
    const mlx::core::array& bu,
    const mlx::core::array& wd,
    const mlx::core::array& sd,
    const mlx::core::array& bd,
    int mode_gu,
    int bits_dn,
    int& out_m,
    int& out_e,
    int& out_top_k) {
  if (x.dtype() != mlx::core::bfloat16 || x.ndim() < 2 || x.shape(-1) != kH) {
    return false;
  }
  if (mode_gu != 0 && mode_gu != 1) {
    return false;
  }
  if (bits_dn != 5 && bits_dn != 8) {
    return false;
  }
  const int64_t m64 = static_cast<int64_t>(x.size()) / kH;
  if (m64 < 1 || m64 > 65535) {
    return false;
  }
  const int M = static_cast<int>(m64);
  if (ids.dtype() != mlx::core::int32 && ids.dtype() != mlx::core::uint32) {
    return false;
  }
  if (scores.dtype() != mlx::core::float32 || ids.size() != scores.size() ||
      ids.size() == 0 || ids.size() % static_cast<size_t>(M) != 0) {
    return false;
  }
  const int top_k = static_cast<int>(ids.size() / static_cast<size_t>(M));
  if (top_k < 1) {
    return false;
  }

  const int gu_w_cols = (mode_gu == 0) ? 320 : 400;
  const int dn_w_cols = (bits_dn == 5) ? 100 : 160;
  const int e0 = expert_bank_count(wg, mlx::core::uint32, kDff, gu_w_cols);
  if (e0 < 1 || e0 > kMaxExperts) {
    return false;
  }
  if (expert_bank_count(sg, mlx::core::uint8, kDff, 160) != e0 ||
      expert_bank_count(bg, mlx::core::float16, kDff, 20) != e0 ||
      expert_bank_count(wu, mlx::core::uint32, kDff, gu_w_cols) != e0 ||
      expert_bank_count(su, mlx::core::uint8, kDff, 160) != e0 ||
      expert_bank_count(bu, mlx::core::float16, kDff, 20) != e0 ||
      expert_bank_count(wd, mlx::core::uint32, kH, dn_w_cols) != e0 ||
      expert_bank_count(sd, mlx::core::float16, kH, 20) != e0 ||
      expert_bank_count(bd, mlx::core::float16, kH, 20) != e0) {
    return false;
  }
  out_m = M;
  out_e = e0;
  out_top_k = top_k;
  return true;
}

}  // namespace mlx_node::qwen4_cuda

#endif  // MLX_NODE_CUDA_ENABLED
