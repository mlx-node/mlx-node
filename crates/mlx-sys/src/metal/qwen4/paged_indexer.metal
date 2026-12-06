// AOT Fused Paged QSA Indexer Score (NAX + SIMD) & 11-Bit Radix Top-K Select
// for Qwen3.8-Flash-Next (qwen4_exp).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Adapts Splash `block_indexer.metal` directly to mlx-node's paged index plane
// `[num_pages, index_rows_per_page, 128]` (BF16) and inherently ascending-sorted
// `int32[total_rows, topk]` QSA block-index output (zero `take()`, zero F32
// cast of plane, zero sort kernel!).

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;
using namespace mpp::tensor_ops;

struct PagedIndexerParams {
  uint32_t total_rows;           // rows in this tile (decode/verify: 1..16; prefill tile: <= 256)
  uint32_t num_heads;            // 4 (indexer_n_heads)
  uint32_t head_dim;             // 128 (indexer_head_dim)
  uint32_t topk;                 // 512 (sparse_top_k)
  uint32_t max_blocks;           // max(nb_per_row) across batch/tile
  uint32_t max_pages_per_lane;   // stride of block_tables[lane, page_idx]
  uint32_t index_rows_per_page;  // page_size / compress_ratio (e.g. 32 / 4 = 8, 64 / 4 = 16)
  uint32_t score_stride;         // max_blocks rounded up to 32
  uint32_t row_offset;           // base row index when tiling prefill T > 256
  float    scale;                // 1.0f / sqrt(float(head_dim))
  uint32_t num_pages;            // plane.shape(0) bounds guard
  uint32_t tg_threads;           // dynamic tg_threads for radix11 select (power of 2 <= 1024)
  uint32_t num_inline_tiles;     // >0: tile_spans[group.y] encodes (r_local0 | (n_rows << 16))
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
  uint32_t tile_spans[16];
};
static_assert(sizeof(PagedIndexerParams) == 128, "PagedIndexerParams ABI");

constant constexpr uint kIdxHeads = 4u;
constant constexpr uint kIdxDim = 128u;
constant constexpr uint kIdxScoreRows = 8u;
constant constexpr uint kIdxScoreBlocks = 32u;
constant constexpr uint kIdxScoreThreads = 256u;
constant constexpr uint kIdxChunks = (kIdxDim * sizeof(bfloat)) / sizeof(uint4); // 16 uint4s per 128 bf16

struct IndexerScoreTile {
  alignas(16) bfloat q[kIdxScoreRows * kIdxHeads * kIdxDim];    // 8 KB
  alignas(16) bfloat k[kIdxScoreBlocks * kIdxDim];              // 8 KB
  alignas(16) float products[kIdxScoreRows * kIdxHeads * kIdxScoreBlocks]; // 4 KB
};

inline bool load_paged_index_key_ptr(
    uint blk,
    int lane_id,
    const device bfloat* plane,
    const device int* block_tables,
    constant PagedIndexerParams& p,
    thread const device bfloat*& out_ptr) {
  if (lane_id < 0) {
    return false;
  }
  const uint page_idx = blk / p.index_rows_per_page;
  if (page_idx >= p.max_pages_per_lane) {
    return false;
  }
  const int phys_page =
      block_tables[ulong(lane_id) * ulong(p.max_pages_per_lane) + ulong(page_idx)];
  if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
    return false;
  }
  const uint slot = blk - page_idx * p.index_rows_per_page;
  out_ptr = plane + (ulong(phys_page) * ulong(p.index_rows_per_page) + ulong(slot)) * ulong(kIdxDim);
  return true;
}

// ============================================================================
// 1. Apple10+ NAX Score Kernel (`qwen4_paged_indexer_score_nax`)
//    Grid: (ceil(max_blocks / 32), ceil(tile_rows / 8), 1), TG: (256, 1, 1)
//    Uses MPP matmul2d(32, 32, 128) when all active rows in the 8-row tile
//    share a lane; falls back seamlessly to coalesced SIMD inside the TG when
//    a tile spans multiple lanes (e.g., 4-lane AR decode with 1 row/lane).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device bfloat* plane [[buffer(1)]],        // [num_pages, index_rows_per_page, 128]
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint block0 = group.x * kIdxScoreBlocks;
  if (block0 >= p.max_blocks) {
    return;
  }
  uint r_local0;
  uint n_rows;
  if (p.num_inline_tiles > 0u) {
    if (group.y >= p.num_inline_tiles || group.y >= 16u) {
      return;
    }
    const uint span = p.tile_spans[group.y];
    r_local0 = span & 0xFFFFu;
    const uint span_len = span >> 16u;
    if (r_local0 >= p.total_rows || span_len == 0u) {
      return;
    }
    n_rows = min(min(span_len, kIdxScoreRows), p.total_rows - r_local0);
  } else {
    r_local0 = group.y * kIdxScoreRows;
    if (r_local0 >= p.total_rows) {
      return;
    }
    n_rows = min(kIdxScoreRows, p.total_rows - r_local0);
  }
  const uint row0 = p.row_offset + r_local0;

  const int lane0 = row_to_lane[row0];
  bool same_lane = true;
  uint max_nb = 0u;
  for (uint r = 0u; r < n_rows; ++r) {
    if (row_to_lane[row0 + r] != lane0) {
      same_lane = false;
    }
    const int nb_i = nb_per_row[row0 + r];
    if (nb_i > 0) {
      max_nb = max(max_nb, uint(nb_i));
    }
  }
  // If every row in this tile is dense (nb <= topk) or past its blocks, skip.
  if (max_nb <= p.topk || block0 >= max_nb) {
    return;
  }

  if (same_lane && n_rows >= 4u) {
    threadgroup IndexerScoreTile tile;

    // Load n_rows * 4 BF16 query heads into tile.q (zero-pad unused rows).
    const device uint4* q_src = reinterpret_cast<const device uint4*>(
        iq_rot + ulong(row0) * ulong(kIdxHeads * kIdxDim));
    for (uint chunk = tid; chunk < kIdxScoreRows * kIdxHeads * kIdxChunks;
         chunk += kIdxScoreThreads) {
      const uint r = chunk / (kIdxHeads * kIdxChunks);
      reinterpret_cast<threadgroup uint4*>(tile.q)[chunk] =
          (r < n_rows) ? q_src[chunk] : uint4(0u);
    }

    // Load 32 paged BF16 keys for `lane0` into tile.k (zero-pad >= max_nb).
    for (uint chunk = tid; chunk < kIdxScoreBlocks * kIdxChunks;
         chunk += kIdxScoreThreads) {
      const uint b = chunk / kIdxChunks;
      const uint c = chunk % kIdxChunks;
      const uint blk = block0 + b;
      uint4 data = uint4(0u);
      if (blk < max_nb) {
        const device bfloat* kptr = nullptr;
        if (load_paged_index_key_ptr(blk, lane0, plane, block_tables, p, kptr)) {
          data = reinterpret_cast<const device uint4*>(kptr)[c];
        }
      }
      reinterpret_cast<threadgroup uint4*>(tile.k)[chunk] = data;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr ushort M = kIdxScoreRows * kIdxHeads;
    constexpr ushort N = kIdxScoreBlocks;
    constexpr ushort D = kIdxDim;
    auto qt = tensor(tile.q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto pt = tensor(tile.products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto q0 = qt.template slice<D, M>(0, 0);
    auto k0 = kt.template slice<D, N>(0, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<kIdxScoreThreads / 32u>> product;
    auto dots = product.template get_destination_cooperative_tensor<
        decltype(q0), decltype(k0), float>();
    product.run(q0, k0, dots);
    dots.store(pt.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < kIdxScoreRows * kIdxScoreBlocks;
         idx += kIdxScoreThreads) {
      const uint r = idx / kIdxScoreBlocks;
      const uint b = idx % kIdxScoreBlocks;
      if (r >= n_rows) continue;
      const uint blk = block0 + b;
      const int nb_r = nb_per_row[row0 + r];
      if (nb_r <= int(p.topk) || blk >= uint(nb_r)) continue;
      float s = 0.0f;
#pragma unroll
      for (uint h = 0u; h < kIdxHeads; ++h) {
        s += max(tile.products[(r * kIdxHeads + h) * kIdxScoreBlocks + b], 0.0f);
      }
      scores[ulong(r_local0 + r) * ulong(p.score_stride) + ulong(blk)] = s * p.scale;
    }
    return;
  }

  // Coalesced SIMD path for mixed-lane or narrow (<4 rows) tiles.
  for (uint r = 0u; r < n_rows; ++r) {
    const uint row = row0 + r;
    const int nb_i = nb_per_row[row];
    if (nb_i <= int(p.topk) || block0 >= uint(nb_i)) {
      continue;
    }
    const uint nb = uint(nb_i);
    const int row_lane = row_to_lane[row];
    const device bfloat* qbase = iq_rot + ulong(row) * ulong(kIdxHeads * kIdxDim);
    const float4 q0 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 0u * kIdxDim + lane * 4u));
    const float4 q1 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 1u * kIdxDim + lane * 4u));
    const float4 q2 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 2u * kIdxDim + lane * 4u));
    const float4 q3 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 3u * kIdxDim + lane * 4u));
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint blk = block0 + sg * 4u + bi;
      if (blk >= nb) continue;
      const device bfloat* kptr = nullptr;
      float score = 0.0f;
      if (load_paged_index_key_ptr(blk, row_lane, plane, block_tables, p, kptr)) {
        const float4 kf =
            float4(*reinterpret_cast<const device bfloat4*>(kptr + lane * 4u));
        const float d0 = simd_sum(dot(q0, kf));
        const float d1 = simd_sum(dot(q1, kf));
        const float d2 = simd_sum(dot(q2, kf));
        const float d3 = simd_sum(dot(q3, kf));
        score = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * p.scale;
      }
      if (lane == 0u) {
        scores[ulong(r_local0 + r) * ulong(p.score_stride) + ulong(blk)] = score;
      }
    }
  }
}

// ============================================================================
// 2. Non-NAX / Narrow-Batch SIMD Score Kernel (`qwen4_paged_indexer_score_simd`)
//    Grid: (ceil(max_blocks / 32), tile_rows, 1), TG: (256, 1, 1)
//    Zero MPP/NAX instructions — works on M1-M5+!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_simd(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device bfloat* plane [[buffer(1)]],        // [num_pages, index_rows_per_page, 128]
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r_local = group.y;
  const uint block0 = group.x * kIdxScoreBlocks;
  if (r_local >= p.total_rows || block0 >= p.max_blocks) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const int nb_i = nb_per_row[row];
  if (nb_i <= int(p.topk) || block0 >= uint(nb_i)) {
    return;
  }
  const uint nb = uint(nb_i);
  const int row_lane = row_to_lane[row];

  const device bfloat* qbase = iq_rot + ulong(row) * ulong(kIdxHeads * kIdxDim);
  const float4 q0 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 0u * kIdxDim + lane * 4u));
  const float4 q1 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 1u * kIdxDim + lane * 4u));
  const float4 q2 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 2u * kIdxDim + lane * 4u));
  const float4 q3 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 3u * kIdxDim + lane * 4u));

  const uint blk0 = block0 + sg * 4u;
  const ulong out_row_base = ulong(r_local) * ulong(p.score_stride);
  if (blk0 + 4u <= nb && p.index_rows_per_page >= 4u &&
      (p.index_rows_per_page & 3u) == 0u) {
    // Fast path: blk0 is 4-aligned and index_rows_per_page is a multiple of 4,
    // so all 4 blocks reside contiguously in the same physical page -> 1 page
    // lookup, 4x in-flight key loads, and 1 coalesced float4 score store.
    const device bfloat* kptr = nullptr;
    float4 out4 = float4(0.0f);
    if (load_paged_index_key_ptr(blk0, row_lane, plane, block_tables, p, kptr)) {
      const float4 kf0 = float4(*reinterpret_cast<const device bfloat4*>(kptr + 0u * kIdxDim + lane * 4u));
      const float4 kf1 = float4(*reinterpret_cast<const device bfloat4*>(kptr + 1u * kIdxDim + lane * 4u));
      const float4 kf2 = float4(*reinterpret_cast<const device bfloat4*>(kptr + 2u * kIdxDim + lane * 4u));
      const float4 kf3 = float4(*reinterpret_cast<const device bfloat4*>(kptr + 3u * kIdxDim + lane * 4u));

      const float s0 = (max(simd_sum(dot(q0, kf0)), 0.0f) +
                        max(simd_sum(dot(q1, kf0)), 0.0f) +
                        max(simd_sum(dot(q2, kf0)), 0.0f) +
                        max(simd_sum(dot(q3, kf0)), 0.0f)) * p.scale;
      const float s1 = (max(simd_sum(dot(q0, kf1)), 0.0f) +
                        max(simd_sum(dot(q1, kf1)), 0.0f) +
                        max(simd_sum(dot(q2, kf1)), 0.0f) +
                        max(simd_sum(dot(q3, kf1)), 0.0f)) * p.scale;
      const float s2 = (max(simd_sum(dot(q0, kf2)), 0.0f) +
                        max(simd_sum(dot(q1, kf2)), 0.0f) +
                        max(simd_sum(dot(q2, kf2)), 0.0f) +
                        max(simd_sum(dot(q3, kf2)), 0.0f)) * p.scale;
      const float s3 = (max(simd_sum(dot(q0, kf3)), 0.0f) +
                        max(simd_sum(dot(q1, kf3)), 0.0f) +
                        max(simd_sum(dot(q2, kf3)), 0.0f) +
                        max(simd_sum(dot(q3, kf3)), 0.0f)) * p.scale;
      out4 = float4(s0, s1, s2, s3);
    }
    if (lane == 0u) {
      *reinterpret_cast<device float4*>(scores + out_row_base + ulong(blk0)) = out4;
    }
    return;
  }

  for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = blk0 + bi;
    if (blk >= nb) continue;
    const device bfloat* kptr = nullptr;
    float score = 0.0f;
    if (load_paged_index_key_ptr(blk, row_lane, plane, block_tables, p, kptr)) {
      const float4 kf =
          float4(*reinterpret_cast<const device bfloat4*>(kptr + lane * 4u));
      const float d0 = simd_sum(dot(q0, kf));
      const float d1 = simd_sum(dot(q1, kf));
      const float d2 = simd_sum(dot(q2, kf));
      const float d3 = simd_sum(dot(q3, kf));
      score = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * p.scale;
    }
    if (lane == 0u) {
      scores[out_row_base + ulong(blk)] = score;
    }
  }
}

// ============================================================================
// 3. 3-Pass 11-Bit Radix Top-K Select (`qwen4_paged_indexer_select_radix11`)
//    Grid: (tile_rows, 1, 1), TG: (tg_threads, 1, 1) (power of 2 <= 1024)
//    Produces inherently ascending-sorted `int32[total_rows, topk]` output
//    with earliest-ID tie-breaking and `-1` padding when `nb < topk`.
//    ZERO separate sort dispatch!
// ============================================================================
constant constexpr uint kRadixBits = 11u;
constant constexpr uint kRadixBins = 1u << kRadixBits; // 2048
constant constexpr uint kRadixCandidates = 4096u;
constant constexpr uint kPass1CacheElems = 4u;
constant constexpr uint kScatterCacheWords = 12u;

inline uint indexer_score_key(float v) {
  return (v > 0.0f) ? as_type<uint>(v) : 0u;
}

// SIMD-aggregated histogram increment (uniform across all 32 lanes of an SG):
// collapses ReLU-zero bin (`bin == 0`) and up to 4 shared exponent/mantissa bins
// per simdgroup into single TG atomics, cutting Pass-1 contention by 10-32x.
inline void radix11_hist_add_simd(
    threadgroup atomic_uint* hist,
    bool active,
    uint bin,
    uint lane) {
  const uint z_mask =
      uint(static_cast<simd_vote::vote_t>(simd_ballot(active && (bin == 0u))));
  if (z_mask != 0u) {
    if (lane == ctz(z_mask)) {
      atomic_fetch_add_explicit(&hist[0], popcount(z_mask), memory_order_relaxed);
    }
    if (bin == 0u) {
      active = false;
    }
  }
  uint rem = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
#pragma unroll
  for (uint peel = 0u; peel < 4u && rem != 0u; ++peel) {
    const uint leader = ctz(rem);
    const uint leader_bin = simd_shuffle(bin, ushort(leader));
    const bool hit = active && (bin == leader_bin);
    const uint h_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    if (lane == leader) {
      atomic_fetch_add_explicit(&hist[leader_bin], popcount(h_mask), memory_order_relaxed);
    }
    if (hit) {
      active = false;
    }
    rem &= ~h_mask;
  }
  if (active) {
    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
  }
}

[[kernel]] void qwen4_paged_indexer_select_radix11(
    const device float* scores [[buffer(0)]],        // [tile_rows, score_stride]
    const device int* nb_per_row [[buffer(1)]],      // [all_rows]
    device int* out_selected [[buffer(2)]],          // [all_rows, topk]
    constant PagedIndexerParams& p [[buffer(3)]],
    uint r_local [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r_local >= p.total_rows) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const uint num_sgs = tg_threads >> 5u;
  const int nb_i = nb_per_row[row];
  const uint nb = (nb_i > 0) ? uint(nb_i) : 0u;
  device int* out_row = out_selected + ulong(row) * ulong(topk);

  // Fast path: dense row (nb <= topk) -> emit [0..nb-1, -1..-1] directly.
  if (nb <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? int(i) : -1;
    }
    return;
  }

  threadgroup atomic_uint hist[kRadixBins];       // 8 KB
  threadgroup uint candidates[kRadixCandidates];  // 16 KB
  threadgroup atomic_uint cand_count;
  threadgroup uint sg_counts_a[32];
  threadgroup uint sg_counts_b[32];
  threadgroup uint thresh_meta[3];                // [bin, rem_wanted, all_flag]

  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);
  uint pass1_keys[kPass1CacheElems];
  const bool cache_pass1 = nb <= (kPass1CacheElems * tg_threads);

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool gathered = false;
  bool all = false;

  for (int high = 30; high >= 0 && !all; high -= int(kRadixBits)) {
    const uint width = min(kRadixBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    const uint bin_mask = bins - 1u;

    for (uint i = tid; i < bins; i += tg_threads) {
      atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gathered) {
      const uint count = atomic_load_explicit(&cand_count, memory_order_relaxed);
      for (uint base = 0u; base < count; base += tg_threads) {
        const uint idx = base + tid;
        const bool in_range = idx < count;
        const uint v = in_range ? candidates[idx] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else if (high == 30 && cache_pass1) {
      uint slot = 0u;
      for (uint base = 0u; base < nb; base += tg_threads, ++slot) {
        const uint b = base + tid;
        const bool in_range = b < nb;
        const uint v = in_range ? indexer_score_key(s[b]) : 0u;
        pass1_keys[slot] = v;
        radix11_hist_add_simd(hist, in_range, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint base = 0u; base < nb; base += tg_threads) {
        const uint b = base + tid;
        const bool in_range = b < nb;
        const uint v = in_range ? indexer_score_key(s[b]) : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over `bins` (works for any power-of-2 tg_threads <= 1024).
    const uint run_len = (bins + tg_threads - 1u) / tg_threads;
    uint local = 0u;
    for (uint j = 0u; j < run_len; ++j) {
      const uint below = tid * run_len + j;
      if (below < bins) {
        local += atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed);
      }
    }
    const uint inclusive = simd_prefix_inclusive_sum(local);
    if (lane == 31u) {
      sg_counts_a[sg] = inclusive;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint c = (lane < num_sgs) ? sg_counts_a[lane] : 0u;
      const uint exc = simd_prefix_exclusive_sum(c);
      if (lane < num_sgs) {
        sg_counts_a[lane] = exc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = (inclusive - local) + sg_counts_a[sg];
    if (above < wanted && above + local >= wanted) {
      for (uint j = 0u; j < run_len; ++j) {
        const uint below = tid * run_len + j;
        if (below < bins) {
          const uint c = atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed);
          if (above + c >= wanted) {
            thresh_meta[0] = bins - 1u - below;
            thresh_meta[1] = wanted - above;
            thresh_meta[2] = (c == wanted - above) ? 1u : 0u;
            break;
          }
          above += c;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t_bin = thresh_meta[0];
    prefix |= t_bin << shift;
    prefix_mask |= bin_mask << shift;
    wanted = thresh_meta[1];
    all = thresh_meta[2] != 0u;

    // After Pass 1, compact matching threshold-bin keys into TG SRAM if <= 4096
    // using SIMD-aggregated `cand_count` atomics (32x less atomic contention).
    if (high == 30 && !all &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint slot = 0u;
      for (uint base = 0u; base < nb; base += tg_threads, ++slot) {
        const uint b = base + tid;
        const bool in_range = b < nb;
        const uint v = in_range
            ? (cache_pass1 ? pass1_keys[slot] : indexer_score_key(s[b]))
            : 0u;
        const bool match = in_range && ((v & prefix_mask) == prefix);
        const uint m_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(match)));
        if (m_mask != 0u) {
          const uint leader = ctz(m_mask);
          uint sg_pos = 0u;
          if (lane == leader) {
            sg_pos = atomic_fetch_add_explicit(
                &cand_count, popcount(m_mask), memory_order_relaxed);
          }
          sg_pos = simd_shuffle(sg_pos, ushort(leader));
          if (match) {
            const uint pos = sg_pos + popcount(m_mask & ((1u << lane) - 1u));
            if (pos < kRadixCandidates) {
              candidates[pos] = v;
            }
          }
        }
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Final ascending scatter: each SG owns a contiguous ascending range of
  // 32-block words -> strictly ascending `out_row[0..topk]` with earliest-ID
  // tie-breaking and ZERO sort kernel! Caches gt/eq ballots in registers when
  // `w1 - w0 <= 12` (covers up to 196K ctx at 1024 threads with 0 re-reads!).
  const uint num_words = (nb + 31u) >> 5u;
  const uint per = (num_words + num_sgs - 1u) / num_sgs;
  const uint w0 = min(sg * per, num_words);
  const uint w1 = min(w0 + per, num_words);
  const uint n_words = w1 - w0;
  const bool cache_scatter = n_words <= kScatterCacheWords;

  uint gt_masks[kScatterCacheWords];
  uint eq_masks[kScatterCacheWords];
  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint b = ((w0 + wi) << 5u) + lane;
    const bool valid = b < nb;
    const uint v = valid ? (indexer_score_key(s[b]) & prefix_mask) : 0u;
    const bool is_gt = valid && (v > prefix);
    const bool is_eq = valid && (v == prefix);
    const uint g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    const uint e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter) {
      gt_masks[wi] = g_m;
      eq_masks[wi] = e_m;
    }
  }
  if (lane == 0u) {
    sg_counts_a[sg] = sg_gt;
    sg_counts_b[sg] = sg_eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint ca = (lane < num_sgs) ? sg_counts_a[lane] : 0u;
    const uint cb = (lane < num_sgs) ? sg_counts_b[lane] : 0u;
    const uint exc_a = simd_prefix_exclusive_sum(ca);
    const uint exc_b = simd_prefix_exclusive_sum(cb);
    if (lane < num_sgs) {
      sg_counts_a[lane] = exc_a;
      sg_counts_b[lane] = exc_b;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gt_before = sg_counts_a[sg];
  const uint eq_before = sg_counts_b[sg];
  const uint eq_taken_before = all ? eq_before : min(eq_before, wanted);
  uint out_pos = gt_before + eq_taken_before;
  uint eq_seen = eq_before;

  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint b = ((w0 + wi) << 5u) + lane;
    bool is_gt;
    bool is_eq;
    uint eq_mask;
    if (cache_scatter) {
      const uint g_m = gt_masks[wi];
      eq_mask = eq_masks[wi];
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const bool valid = b < nb;
      const uint v = valid ? (indexer_score_key(s[b]) & prefix_mask) : 0u;
      is_gt = valid && (v > prefix);
      is_eq = valid && (v == prefix);
      eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    }
    const uint eq_rank = popcount(eq_mask & ((1u << lane) - 1u));
    const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
    const uint take_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (take) {
      const uint dst_idx = out_pos + popcount(take_mask & ((1u << lane) - 1u));
      if (dst_idx < topk) {
        out_row[dst_idx] = int(b);
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}
