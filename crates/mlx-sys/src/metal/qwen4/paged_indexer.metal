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
  uint32_t num_lanes;            // block_tables.shape(0) bounds guard (formerly unused num_heads; kIdxHeads = 4)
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
  uint32_t num_inline_tiles;     // >0: tile_spans[group.x] encodes (r_local0 | (n_rows << 16))
  uint32_t emit_scores;          // >0: score dense rows too & write out_scores [all_rows, topk]
  uint32_t num_parts;            // >0: 2-stage chunked radix11 partition count (0 for 1-stage)
  uint32_t tile_stride;          // score kernel grid stride in 32-block tiles (grid_y)
  uint32_t tile_spans[16];
};
static_assert(sizeof(PagedIndexerParams) == 128, "PagedIndexerParams ABI");

constant constexpr uint kIdxHeads = 4u;
constant constexpr uint kIdxDim = 128u;
constant constexpr uint kIdxScoreRows = 8u;
constant constexpr uint kIdxScoreBlocks = 32u;
constant constexpr uint kIdxScoreThreads = 256u;

struct IndexerScoreTile {
  alignas(16) bfloat k[kIdxScoreBlocks * kIdxDim];                         // 8 KB
  alignas(16) float products[kIdxScoreRows * kIdxHeads * kIdxScoreBlocks]; // 4 KB
};
static_assert(sizeof(IndexerScoreTile) == 12288, "IndexerScoreTile 12KB ABI");

// Resolve one logical index block to its element row offset in the paged plane
// (BF16 elements or FP8 uint8 bytes, both strided by `kIdxDim = 128`), or `~0ul`
// when the block is past `max_nb`, its row has no lane, or its page table entry
// is invalid.
inline ulong index_block_row_off(
    uint blk,
    uint max_nb,
    int lane_id,
    const device int* block_tables,
    constant PagedIndexerParams& p) {
  if (lane_id < 0 || uint(lane_id) >= p.num_lanes || blk >= max_nb) {
    return ~0ul;
  }
  const uint rpp = p.index_rows_per_page;
  const bool pow2 = (rpp != 0u) && ((rpp & (rpp - 1u)) == 0u);
  const uint page_idx = pow2 ? (blk >> metal::ctz(rpp)) : (blk / rpp);
  if (page_idx >= p.max_pages_per_lane) {
    return ~0ul;
  }
  const int phys_page =
      block_tables[ulong(uint(lane_id)) * ulong(p.max_pages_per_lane) + ulong(page_idx)];
  if (phys_page < 0 || uint(phys_page) >= p.num_pages) {
    return ~0ul;
  }
  const uint slot = pow2 ? (blk & (rpp - 1u)) : (blk - page_idx * rpp);
  return (ulong(uint(phys_page)) * ulong(rpp) + ulong(slot)) * ulong(kIdxDim);
}

// Branchless 5-ALU zero-LUT FP8 E4M3FN decode (matches nemochonk):
// exact E4M3FN value * 2^-8 for every finite normal and subnormal code
// (0x00..0x7E, 0x80..0xFE; encoder never emits 0x7F/0xFF). The 2^8 factor is
// folded into `p.scale = scale * 256.0f` for zero inner-loop overhead.
inline half4 qwen4_fp8_e4m3_decode4_unscaled_h4(uint32_t word) {
  const ushort4 b = ushort4(as_type<uchar4>(word));
  const ushort4 v = b & ushort4(127u);
  const ushort4 sign_bit = (b & ushort4(128u)) << 8u;
  const ushort4 u = (v << 7u) | (((v + ushort4(1u)) >> 7u) << 14u) | sign_bit;
  return as_type<half4>(u);
}

inline uint4 qwen4_fp8_e4m3_decode8_unscaled_bf16_u4(uint2 words) {
  const bfloat4 v0 = bfloat4(qwen4_fp8_e4m3_decode4_unscaled_h4(words.x));
  const bfloat4 v1 = bfloat4(qwen4_fp8_e4m3_decode4_unscaled_h4(words.y));
  return uint4(as_type<uint2>(v0), as_type<uint2>(v1));
}

template <bool PlaneIsFp8>
inline uint4 load_k_chunk_u4(
    const device uchar* plane_raw,
    ulong row_off,
    uint chunk_col) {
  if constexpr (PlaneIsFp8) {
    return qwen4_fp8_e4m3_decode8_unscaled_bf16_u4(
        reinterpret_cast<const device uint2*>(plane_raw + row_off)[chunk_col]);
  } else {
    return reinterpret_cast<const device uint4*>(
        reinterpret_cast<const device bfloat*>(plane_raw) + row_off)[chunk_col];
  }
}

template <bool PlaneIsFp8>
inline float4 load_k_lane_f4(
    const device uchar* plane_raw,
    ulong row_off,
    uint lane) {
  if constexpr (PlaneIsFp8) {
    const uint32_t word =
        reinterpret_cast<const device uint32_t*>(plane_raw + row_off)[lane];
    return float4(qwen4_fp8_e4m3_decode4_unscaled_h4(word));
  } else {
    const device bfloat* kptr =
        reinterpret_cast<const device bfloat*>(plane_raw) + row_off;
    return float4(*reinterpret_cast<const device bfloat4*>(kptr + lane * 4u));
  }
}

// ============================================================================
// Resident-Masked Indexer Residency Params
// Dedicated 16-byte `PagedIndexerResidencyParams` struct leaves
// `PagedIndexerParams` (128 B) ABI completely unchanged.
// ============================================================================
struct PagedIndexerResidencyParams {
  uint32_t res_words;       // words per lane (or total words in 1D mode)
  float    bonus_scale;     // >= 0.0f; unused outside bias_resident_scores (0.0f)
  uint32_t lane_res_words;  // 0 = 1D shared resident_bits[res_words]; >0 = 2D [num_lanes, lane_res_words]
  uint32_t num_lanes;       // bounds check for 2D mode (0 in 1D mode)
};
static_assert(sizeof(PagedIndexerResidencyParams) == 16,
              "PagedIndexerResidencyParams ABI");

inline uint resident_word_masked(
    uint w,
    uint nb,
    const device uint* resident_bits) {
  uint rmask = resident_bits[w];
  const uint rem = nb - (w << 5u);
  if (rem < 32u) {
    rmask &= ((1u << rem) - 1u);
  }
  return rmask;
}

inline const device uint* resolve_row_resident_bits(
    uint row,
    const device uint* resident_bits,
    const device int* row_to_lane,
    PagedIndexerResidencyParams rp,
    thread uint& out_words) {
  if (rp.lane_res_words == 0u) {
    out_words = rp.res_words;
    return resident_bits;
  }
  const int lane_id = row_to_lane[row];
  if (lane_id < 0 || uint(lane_id) >= rp.num_lanes) {
    out_words = 0u;
    return resident_bits;
  }
  out_words = rp.lane_res_words;
  return resident_bits + ulong(uint(lane_id)) * ulong(rp.lane_res_words);
}

// ============================================================================
// 1. Apple10+ NAX Score Kernels (`qwen4_paged_indexer_score_nax[_m16][_qres][_fp8]`
//    and `qwen4_paged_indexer_score_nax_resident[_fp8]`)
//    Grid: (ceil(tile_rows / kMaxRows), grid_y, 1), TG: (256, 1, 1)
//    Q-in-X / K-in-Y grid layout shares the same K block slice across adjacent
//    X threadgroups in L2/SLC.
//    12 KB TG SRAM: un-aliased `tile.k` (8 KB) + `tile.products` (4 KB) with
//    direct-device Q reads from contiguous `iq_rot` (`[all_rows, 4, 128]` BF16,
//    dynamic `dextents` on partial `< 8`-row spans), halving barriers to 2 per
//    K-tile for `<= 8` rows and 4 total for `9..16` rows. Falls back seamlessly
//    to coalesced SIMD inside the TG when a tile spans multiple lanes or `< 4`
//    rows.
// ============================================================================
template <uint kMaxRows, bool PlaneIsFp8, bool ResidentOnly>
__attribute__((always_inline)) inline void qwen4_paged_indexer_score_nax_impl(
    const device bfloat* iq_rot,
    const device uchar* plane_raw,
    const device int* block_tables,
    const device int* row_to_lane,
    const device int* nb_per_row,
    device float* scores,
    constant PagedIndexerParams& p,
    const device uint* resident_bits,
    PagedIndexerResidencyParams rp,
    threadgroup IndexerScoreTile& tile,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  uint r_local0;
  uint n_rows;
  if (p.num_inline_tiles > 0u) {
    if (group.x >= p.num_inline_tiles || group.x >= 16u) {
      return;
    }
    const uint span = p.tile_spans[group.x];
    r_local0 = span & 0xFFFFu;
    const uint span_len = span >> 16u;
    if (r_local0 >= p.total_rows || span_len == 0u) {
      return;
    }
    n_rows = min(min(span_len, kMaxRows), p.total_rows - r_local0);
  } else {
    r_local0 = group.x * kMaxRows;
    if (r_local0 >= p.total_rows) {
      return;
    }
    n_rows = min(kMaxRows, p.total_rows - r_local0);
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
      max_nb = max(max_nb, min(uint(nb_i), p.max_blocks));
    }
  }
  // If every row in this tile is dense (nb <= topk, unless emit_scores is set)
  // or past its blocks, skip.
  if ((p.emit_scores == 0u && max_nb <= p.topk) || max_nb == 0u) {
    return;
  }
  const uint total_tiles = (max_nb + kIdxScoreBlocks - 1u) / kIdxScoreBlocks;
  const uint grid_stride = (p.tile_stride == 0u) ? total_tiles : p.tile_stride;
  const uint tiles_per_tg = (total_tiles + grid_stride - 1u) / grid_stride;
  const uint tile_begin = group.y * tiles_per_tg;
  const uint tile_end = min(total_tiles, tile_begin + tiles_per_tg);
  if (tile_begin >= tile_end) {
    return;
  }

  if (same_lane && n_rows >= 4u) {
    uint row_words = 0u;
    const device uint* row_res = nullptr;
    uint cur_tile = tile_begin;
    uint cur_rmask = 0xFFFFFFFFu;
    if constexpr (ResidentOnly) {
      row_res = resolve_row_resident_bits(
          row0, resident_bits, row_to_lane, rp, row_words);
      if (row_words == 0u) {
        return;
      }
      cur_rmask = 0u;
      while (cur_tile < tile_end) {
        cur_rmask = (cur_tile < row_words)
            ? resident_word_masked(cur_tile, max_nb, row_res)
            : 0u;
        if (cur_rmask != 0u) {
          break;
        }
        ++cur_tile;
      }
      if (cur_tile >= tile_end) {
        return;
      }
    }

    constexpr ushort M = kIdxScoreRows * kIdxHeads;
    constexpr ushort N = kIdxScoreBlocks;
    constexpr ushort D = kIdxDim;
    auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto pt = tensor(tile.products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto k0 = kt.template slice<D, N>(0, 0);
    constexpr auto desc = matmul2d_descriptor(
        M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<kIdxScoreThreads / 32u>> product;

    // Each thread owns chunks `tid` and `tid + 256`: blocks `tid >> 4` and
    // `16 + (tid >> 4)`, both at chunk column `tid & 15`.
    const uint b_lo = tid >> 4u;
    const uint b_hi = b_lo + 16u;
    const uint chunk_col = tid & 15u;
    auto fetch_k_chunk = [&](uint block0, uint b, uint rmask) -> uint4 {
      if constexpr (ResidentOnly) {
        if (((rmask >> b) & 1u) == 0u) {
          return uint4(0u);
        }
      } else {
        (void)rmask;
      }
      const uint blk = block0 + b;
      if (lane0 < 0 || uint(lane0) >= p.num_lanes || blk >= max_nb) {
        return uint4(0u);
      }
      const ulong row_off =
          index_block_row_off(blk, max_nb, lane0, block_tables, p);
      if (row_off == ~0ul) {
        return uint4(0u);
      }
      return load_k_chunk_u4<PlaneIsFp8>(plane_raw, row_off, chunk_col);
    };

    // Direct-device Q (iq_rot is already contiguous [all_rows, 4, 128] BF16)
    // keeps `tile.k` (8 KB) and `tile.products` (4 KB) un-aliased, halving the
    // barrier count (2 barriers/K-tile for <=8 rows, 4 total for 9..16 rows).
    uint4 cur0 = fetch_k_chunk(cur_tile * kIdxScoreBlocks, b_lo, cur_rmask);
    uint4 cur1 = fetch_k_chunk(cur_tile * kIdxScoreBlocks, b_hi, cur_rmask);
    reinterpret_cast<threadgroup uint4*>(tile.k)[tid] = cur0;
    reinterpret_cast<threadgroup uint4*>(tile.k)[tid + kIdxScoreThreads] = cur1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_rows <= kIdxScoreRows) {
      device bfloat* q_dev = const_cast<device bfloat*>(
          iq_rot + ulong(row0) * ulong(kIdxHeads * kIdxDim));
      auto qt_full = tensor(q_dev, extents<int, D, M>(), array<int, 2>{1, D});
      tensor<device bfloat, dextents<int, 2>, tensor_inline> qt_dyn(
          q_dev, dextents<int, 2>{D, int(n_rows * kIdxHeads)}, array<int, 2>{1, D});

      while (true) {
        const uint block0 = cur_tile * kIdxScoreBlocks;
        uint next_tile = cur_tile + 1u;
        uint next_rmask = 0xFFFFFFFFu;
        if constexpr (ResidentOnly) {
          next_rmask = 0u;
          while (next_tile < tile_end) {
            next_rmask = (next_tile < row_words)
                ? resident_word_masked(next_tile, max_nb, row_res)
                : 0u;
            if (next_rmask != 0u) {
              break;
            }
            ++next_tile;
          }
        }
        const bool has_next = (next_tile < tile_end);
        uint4 pref0 = uint4(0u);
        uint4 pref1 = uint4(0u);
        if (has_next) {
          const uint next_block0 = next_tile * kIdxScoreBlocks;
          pref0 = fetch_k_chunk(next_block0, b_lo, next_rmask);
          pref1 = fetch_k_chunk(next_block0, b_hi, next_rmask);
        }

        if (n_rows == kIdxScoreRows) {
          auto dots = product.template get_destination_cooperative_tensor<
              decltype(qt_full), decltype(k0), float>();
          product.run(qt_full, k0, dots);
          dots.store(pt.template slice<N, M>(0, 0));
        } else {
          auto dots = product.template get_destination_cooperative_tensor<
              decltype(qt_dyn), decltype(k0), float>();
          product.run(qt_dyn, k0, dots);
          dots.store(pt.template slice<N, M>(0, 0));
        }
        // Barrier 1: `tile.products` is published and all threads finished reading `tile.k`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Refill `tile.k` with prefetched next-tile chunks while reducing `tile.products`.
        if (has_next) {
          reinterpret_cast<threadgroup uint4*>(tile.k)[tid] = pref0;
          reinterpret_cast<threadgroup uint4*>(tile.k)[tid + kIdxScoreThreads] = pref1;
        }

        for (uint idx = tid; idx < kIdxScoreRows * kIdxScoreBlocks;
             idx += kIdxScoreThreads) {
          const uint r = idx / kIdxScoreBlocks;
          const uint b = idx % kIdxScoreBlocks;
          if (r >= n_rows) continue;
          if constexpr (ResidentOnly) {
            if (((cur_rmask >> b) & 1u) == 0u) continue;
          }
          const uint blk = block0 + b;
          const int nb_r = nb_per_row[row0 + r];
          if ((p.emit_scores == 0u && nb_r <= int(p.topk)) || nb_r <= 0) continue;
          const uint nb_u = min(uint(nb_r), p.max_blocks);
          if (blk >= nb_u) continue;
          float s = 0.0f;
#pragma unroll
          for (uint h = 0u; h < kIdxHeads; ++h) {
            s += max(tile.products[(r * kIdxHeads + h) * kIdxScoreBlocks + b], 0.0f);
          }
          scores[ulong(r_local0 + r) * ulong(p.score_stride) + ulong(blk)] =
              s * p.scale;
        }

        if (!has_next) {
          break;
        }
        // Barrier 2: next `tile.k` ready and `tile.products` fully consumed.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur_tile = next_tile;
        cur_rmask = next_rmask;
      }
      return;
    }

    // 9..16-row spans (> 8 rows, m16 / nax_resident): two direct-device Q sub-tiles
    // against the shared `tile.k` without Q staging or Q/product aliasing barriers.
    while (true) {
      const uint block0 = cur_tile * kIdxScoreBlocks;
      uint next_tile = cur_tile + 1u;
      uint next_rmask = 0xFFFFFFFFu;
      if constexpr (ResidentOnly) {
        next_rmask = 0u;
        while (next_tile < tile_end) {
          next_rmask = (next_tile < row_words)
              ? resident_word_masked(next_tile, max_nb, row_res)
              : 0u;
          if (next_rmask != 0u) {
            break;
          }
          ++next_tile;
        }
      }
      const bool has_next = (next_tile < tile_end);
      uint4 pref0 = uint4(0u);
      uint4 pref1 = uint4(0u);
      if (has_next) {
        const uint next_block0 = next_tile * kIdxScoreBlocks;
        pref0 = fetch_k_chunk(next_block0, b_lo, next_rmask);
        pref1 = fetch_k_chunk(next_block0, b_hi, next_rmask);
      }

      for (uint sub = 0u; sub < n_rows; sub += kIdxScoreRows) {
        if (sub > 0u) {
          // Ensure prior sub-tile finished reading `tile.products` before next store.
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint sub_rows = min(kIdxScoreRows, n_rows - sub);
        const bool is_last_sub = (sub + kIdxScoreRows >= n_rows);
        device bfloat* q_dev = const_cast<device bfloat*>(
            iq_rot + ulong(row0 + sub) * ulong(kIdxHeads * kIdxDim));
        if (sub_rows == kIdxScoreRows) {
          auto qt_full = tensor(q_dev, extents<int, D, M>(), array<int, 2>{1, D});
          auto dots = product.template get_destination_cooperative_tensor<
              decltype(qt_full), decltype(k0), float>();
          product.run(qt_full, k0, dots);
          dots.store(pt.template slice<N, M>(0, 0));
        } else {
          tensor<device bfloat, dextents<int, 2>, tensor_inline> qt_dyn(
              q_dev, dextents<int, 2>{D, int(sub_rows * kIdxHeads)}, array<int, 2>{1, D});
          auto dots = product.template get_destination_cooperative_tensor<
              decltype(qt_dyn), decltype(k0), float>();
          product.run(qt_dyn, k0, dots);
          dots.store(pt.template slice<N, M>(0, 0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_last_sub && has_next) {
          reinterpret_cast<threadgroup uint4*>(tile.k)[tid] = pref0;
          reinterpret_cast<threadgroup uint4*>(tile.k)[tid + kIdxScoreThreads] = pref1;
        }

        for (uint idx = tid; idx < kIdxScoreRows * kIdxScoreBlocks;
             idx += kIdxScoreThreads) {
          const uint r = idx / kIdxScoreBlocks;
          const uint b = idx % kIdxScoreBlocks;
          if (r >= sub_rows) continue;
          if constexpr (ResidentOnly) {
            if (((cur_rmask >> b) & 1u) == 0u) continue;
          }
          const uint r_off = sub + r;
          const uint blk = block0 + b;
          const int nb_r = nb_per_row[row0 + r_off];
          if ((p.emit_scores == 0u && nb_r <= int(p.topk)) || nb_r <= 0) continue;
          const uint nb_u = min(uint(nb_r), p.max_blocks);
          if (blk >= nb_u) continue;
          float s = 0.0f;
#pragma unroll
          for (uint h = 0u; h < kIdxHeads; ++h) {
            s += max(tile.products[(r * kIdxHeads + h) * kIdxScoreBlocks + b], 0.0f);
          }
          scores[ulong(r_local0 + r_off) * ulong(p.score_stride) + ulong(blk)] = s * p.scale;
        }
      }

      if (!has_next) {
        break;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur_tile = next_tile;
      cur_rmask = next_rmask;
    }
    return;
  }

  // Coalesced SIMD path for mixed-lane or narrow (<4 rows) tiles.
  // Row-outer order hoists per-row bounds/residency resolution and Q loads
  // across all K tiles handled by this threadgroup.
  for (uint r = 0u; r < n_rows; ++r) {
    const uint row = row0 + r;
    const int nb_i = nb_per_row[row];
    if ((p.emit_scores == 0u && nb_i <= int(p.topk)) || nb_i <= 0) {
      continue;
    }
    const uint nb = min(uint(nb_i), p.max_blocks);
    uint row_tile_end = min(tile_end, (nb + kIdxScoreBlocks - 1u) / kIdxScoreBlocks);
    uint r_words = 0u;
    const device uint* r_res = nullptr;
    if constexpr (ResidentOnly) {
      r_res = resolve_row_resident_bits(
          row, resident_bits, row_to_lane, rp, r_words);
      row_tile_end = min(row_tile_end, r_words);
    }
    if (tile_begin >= row_tile_end) {
      continue;
    }
    const int row_lane = row_to_lane[row];
    const device bfloat* qbase = iq_rot + ulong(row) * ulong(kIdxHeads * kIdxDim);
    const float4 q0 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 0u * kIdxDim + lane * 4u));
    const float4 q1 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 1u * kIdxDim + lane * 4u));
    const float4 q2 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 2u * kIdxDim + lane * 4u));
    const float4 q3 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 3u * kIdxDim + lane * 4u));
    const ulong out_row_base = ulong(r_local0 + r) * ulong(p.score_stride);

    for (uint tile_idx = tile_begin; tile_idx < row_tile_end; ++tile_idx) {
      const uint block0 = tile_idx * kIdxScoreBlocks;
      if constexpr (ResidentOnly) {
        const uint rmask = resident_word_masked(tile_idx, nb, r_res);
        uint sg_m = (rmask >> (sg * 4u)) & 0xFu;
        while (sg_m != 0u) {
          const uint bi = ctz(sg_m);
          sg_m &= (sg_m - 1u);
          const uint blk = block0 + sg * 4u + bi;
          if (blk >= nb) continue;
          const ulong row_off = index_block_row_off(blk, nb, row_lane, block_tables, p);
          float score = 0.0f;
          if (row_off != ~0ul) {
            const float4 kf = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off, lane);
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
      } else {
        for (uint bi = 0u; bi < 4u; ++bi) {
          const uint blk = block0 + sg * 4u + bi;
          if (blk >= nb) continue;
          const ulong row_off = index_block_row_off(blk, nb, row_lane, block_tables, p);
          float score = 0.0f;
          if (row_off != ~0ul) {
            const float4 kf = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off, lane);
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
    }
  }
}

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
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<8u, false, false>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_m16(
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
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, false, false>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_qres(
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
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<8u, false, false>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_m16_qres(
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
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, false, false>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

// Versioned m16 qres entrypoint advertising multi-K-tile `tile_stride` support
// on the 9..16-row branch so older metallibs stay fail-closed on 1 K-tile/TG.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_m16_qres_v2(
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
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, false, false>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<8u, true, false>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_m16_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, true, false>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_qres_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<8u, true, false>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_m16_qres_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, true, false>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_m16_qres_fp8_v2(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, true, false>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, tile, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_resident(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device bfloat* plane [[buffer(1)]],        // [num_pages, index_rows_per_page, 128]
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    const device uint* resident_bits [[buffer(7)]],  // [res_words] or [num_lanes, lane_res_words]
    constant PagedIndexerResidencyParams& rp [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, false, true>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, resident_bits, rp, tile, group, tid,
      lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_nax_resident_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    const device uint* resident_bits [[buffer(7)]],  // [res_words] or [num_lanes, lane_res_words]
    constant PagedIndexerResidencyParams& rp [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  qwen4_paged_indexer_score_nax_impl<16u, true, true>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p,
      resident_bits, rp, tile, group, tid, lane, sg);
}

// ============================================================================
// 2. Non-NAX / Narrow-Batch SIMD Score Kernels
//    (`qwen4_paged_indexer_score_simd[_resident][_fp8]`)
//    Grid: (tile_rows, ceil(max_blocks / 32), 1), TG: (256, 1, 1)
//    Zero MPP/NAX instructions — works on M1-M5+!
// ============================================================================
template <bool PlaneIsFp8, bool ResidentOnly>
__attribute__((always_inline)) inline void qwen4_paged_indexer_score_simd_impl(
    const device bfloat* iq_rot,
    const device uchar* plane_raw,
    const device int* block_tables,
    const device int* row_to_lane,
    const device int* nb_per_row,
    device float* scores,
    constant PagedIndexerParams& p,
    const device uint* resident_bits,
    PagedIndexerResidencyParams rp,
    uint2 group,
    uint lane,
    uint sg) {
  const uint r_local = group.x;
  const uint tile_idx = group.y;
  const uint block0 = tile_idx * kIdxScoreBlocks;
  if (r_local >= p.total_rows || block0 >= p.max_blocks) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const int nb_i = nb_per_row[row];
  if ((p.emit_scores == 0u && nb_i <= int(p.topk)) || nb_i <= 0) {
    return;
  }
  const uint nb = min(uint(nb_i), p.max_blocks);
  if (block0 >= nb) {
    return;
  }

  uint sg_m = 0xFu;
  if constexpr (ResidentOnly) {
    uint row_words = 0u;
    const device uint* row_res = resolve_row_resident_bits(
        row, resident_bits, row_to_lane, rp, row_words);
    const uint rmask = (tile_idx < row_words)
        ? resident_word_masked(tile_idx, nb, row_res)
        : 0u;
    if (rmask == 0u) {
      return;
    }
    sg_m = (rmask >> (sg * 4u)) & 0xFu;
    if (sg_m == 0u) {
      return;
    }
  }

  const int row_lane = row_to_lane[row];
  const device bfloat* qbase = iq_rot + ulong(row) * ulong(kIdxHeads * kIdxDim);
  const float4 q0 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 0u * kIdxDim + lane * 4u));
  const float4 q1 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 1u * kIdxDim + lane * 4u));
  const float4 q2 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 2u * kIdxDim + lane * 4u));
  const float4 q3 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 3u * kIdxDim + lane * 4u));

  const uint blk0 = block0 + sg * 4u;
  const ulong out_row_base = ulong(r_local) * ulong(p.score_stride);
  if (sg_m == 0xFu && blk0 + 4u <= nb && p.index_rows_per_page >= 4u &&
      (p.index_rows_per_page & 3u) == 0u) {
    // Fast path: all 4 blocks are active & reside contiguously in the same
    // physical page -> 1 page lookup, 4x in-flight key loads, 1 float4 store.
    const ulong row_off0 = index_block_row_off(blk0, nb, row_lane, block_tables, p);
    float4 out4 = float4(0.0f);
    if (row_off0 != ~0ul) {
      const float4 kf0 = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off0 + 0ul * ulong(kIdxDim), lane);
      const float4 kf1 = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off0 + 1ul * ulong(kIdxDim), lane);
      const float4 kf2 = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off0 + 2ul * ulong(kIdxDim), lane);
      const float4 kf3 = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off0 + 3ul * ulong(kIdxDim), lane);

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

  if constexpr (ResidentOnly) {
    while (sg_m != 0u) {
      const uint bi = ctz(sg_m);
      sg_m &= (sg_m - 1u);
      const uint blk = blk0 + bi;
      if (blk >= nb) continue;
      const ulong row_off = index_block_row_off(blk, nb, row_lane, block_tables, p);
      float score = 0.0f;
      if (row_off != ~0ul) {
        const float4 kf = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off, lane);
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
  } else {
    for (uint bi = 0u; bi < 4u; ++bi) {
      const uint blk = blk0 + bi;
      if (blk >= nb) continue;
      const ulong row_off = index_block_row_off(blk, nb, row_lane, block_tables, p);
      float score = 0.0f;
      if (row_off != ~0ul) {
        const float4 kf = load_k_lane_f4<PlaneIsFp8>(plane_raw, row_off, lane);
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
}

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
  qwen4_paged_indexer_score_simd_impl<false, false>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_simd_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_paged_indexer_score_simd_impl<true, false>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p, nullptr,
      PagedIndexerResidencyParams{0u, 0.0f, 0u, 0u}, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_simd_resident(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device bfloat* plane [[buffer(1)]],        // [num_pages, index_rows_per_page, 128]
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    const device uint* resident_bits [[buffer(7)]],  // [res_words] or [num_lanes, lane_res_words]
    constant PagedIndexerResidencyParams& rp [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_paged_indexer_score_simd_impl<false, true>(
      iq_rot, reinterpret_cast<const device uchar*>(plane), block_tables,
      row_to_lane, nb_per_row, scores, p, resident_bits, rp, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_indexer_score_simd_resident_fp8(
    const device bfloat* iq_rot [[buffer(0)]],       // [all_rows, 4, 128]
    const device uchar* plane [[buffer(1)]],         // [num_pages, index_rows_per_page, 128] FP8 E4M3FN
    const device int* block_tables [[buffer(2)]],    // [num_lanes, max_pages_per_lane]
    const device int* row_to_lane [[buffer(3)]],     // [all_rows]
    const device int* nb_per_row [[buffer(4)]],      // [all_rows]
    device float* scores [[buffer(5)]],              // [tile_rows, score_stride]
    constant PagedIndexerParams& p [[buffer(6)]],
    const device uint* resident_bits [[buffer(7)]],  // [res_words] or [num_lanes, lane_res_words]
    constant PagedIndexerResidencyParams& rp [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_paged_indexer_score_simd_impl<true, true>(
      iq_rot, plane, block_tables, row_to_lane, nb_per_row, scores, p,
      resident_bits, rp, group, lane, sg);
}

// ============================================================================
// 3. 3-Pass 11-Bit Radix Top-K Select (`qwen4_paged_indexer_select_radix11`
//    and versioned score-emitting `qwen4_paged_indexer_select_radix11_scores`)
//    Grid: (tile_rows, 1, 1), TG: (tg_threads, 1, 1) (power of 2 <= 1024)
//    Produces inherently ascending-sorted `int32[total_rows, topk]` output
//    with earliest-ID tie-breaking and `-1` padding when `nb < topk`.
//    ZERO separate sort dispatch!
// ============================================================================
constant constexpr uint kRadixBits = 11u;
constant constexpr uint kRadixBins = 1u << kRadixBits; // 2048
constant constexpr uint kRadixCandidates = 4096u;
constant constexpr uint kRadixSharedWords = kRadixBins + kRadixCandidates; // 6144 uints = 24 KiB
// Phase-2 aliased scatter mask cache: 3072 words * 32 blocks/word = 98,304 blocks (393,216 tokens).
constant constexpr uint kScatterTgMaxWords = kRadixSharedWords / 2u; // 3072
// 16 elements/thread * 1024 threads = 16,384 blocks (65,536 tokens = 64K ctx)
// kept resident in registers across Pass 1..3, compaction, AND scatter count (1.0x DRAM read!).
constant constexpr uint kPass1CacheElems = 16u;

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

struct Radix11SelectShared {
  // Dead-union TG SRAM alias (0 extra bytes vs legacy hist[2048] + candidates[4096]):
  //   Phase 1 (radix passes + compaction):
  //     [0 .. kRadixBins)                 -> atomic_uint hist[2048] (8 KB)
  //     [kRadixBins .. kRadixSharedWords) -> uint candidates[4096] (16 KB)
  //   Phase 2 (ascending scatter, strictly after Phase 1's final barrier):
  //     [0 .. kScatterTgMaxWords)         -> uint tg_gt_masks[3072] (12 KB)
  //     [kScatterTgMaxWords .. 6144)      -> uint tg_eq_masks[3072] (12 KB)
  alignas(16) uint scratch[kRadixSharedWords];
  atomic_uint cand_count;
  uint sg_counts_a[32];
  uint sg_counts_b[32];
  uint thresh_meta[3]; // [bin, rem_wanted, all_flag]
};

template <bool EmitScores>
__attribute__((always_inline)) inline void radix11_select_contiguous(
    const device float* s,
    uint nb,
    uint base_id,
    uint topk,
    uint tg_threads,
    device int* out_ids,
    device float* out_sc,
    threadgroup Radix11SelectShared& sh,
    uint tid,
    uint lane,
    uint sg) {
  const uint num_sgs = tg_threads >> 5u;
  const uint num_words = (nb + 31u) >> 5u;
  const uint per = (num_words + num_sgs - 1u) / num_sgs;
  const uint w0 = min(sg * per, num_words);
  const uint w1 = min(w0 + per, num_words);
  const uint n_words = w1 - w0;
  const bool cache_pass1 = (per <= kPass1CacheElems);

  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kPass1CacheElems];

  // Phase 1: 3-pass 11-bit radix threshold selection using contiguous SG word ranges
  // `b = ((w0 + wi) << 5) + lane` so `pass1_keys` stays alive directly into Scatter Count.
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
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range ? indexer_score_key(s[b]) : 0u;
        pass1_keys[wi] = v;
        radix11_hist_add_simd(hist, in_range, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range ? pass1_keys[wi] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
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

    // Pass 1 (and Pass 2 fallback!) compaction into `candidates[0..4096)` whenever
    // the threshold bin fits in TG SRAM and another pass remains (`shift > 0u`).
    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint b = ((w0 + wi) << 5u) + lane;
        const bool in_range = b < nb;
        const uint v = in_range
            ? (cache_pass1 ? pass1_keys[wi] : indexer_score_key(s[b]))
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

  // Phase 2: Ascending scatter. `sh.scratch` is dead after Phase 1's final barrier,
  // so alias `tg_gt_masks[3072]` + `tg_eq_masks[3072]` onto `sh.scratch` (0 extra SRAM,
  // caches up to 98,304 blocks = 393,216 tokens with ZERO register mask arrays!).
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint b = ((w0 + wi) << 5u) + lane;
    const bool valid = b < nb;
    const uint raw_v = valid
        ? (cache_pass1 ? pass1_keys[wi] : indexer_score_key(s[b]))
        : 0u;
    const uint v = raw_v & prefix_mask;
    const bool is_gt = valid && (v > prefix);
    const bool is_eq = valid && (v == prefix);
    const uint g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    const uint e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[w0 + wi] = g_m;
      tg_eq_masks[w0 + wi] = e_m;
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
      const uint g_m = tg_gt_masks[w0 + wi];
      eq_mask = tg_eq_masks[w0 + wi];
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
        out_ids[dst_idx] = int(base_id + b);
        if constexpr (EmitScores) {
          out_sc[dst_idx] = s[b];
        }
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}

template <bool EmitScores>
__attribute__((always_inline)) inline void qwen4_paged_indexer_select_radix11_impl(
    const device float* scores,
    const device int* nb_per_row,
    device int* out_selected,
    device float* out_scores,
    constant PagedIndexerParams& p,
    threadgroup Radix11SelectShared& sh,
    uint r_local,
    uint tid,
    uint lane,
    uint sg) {
  if (r_local >= p.total_rows) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const int nb_i = nb_per_row[row];
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  device int* out_row = out_selected + ulong(row) * ulong(topk);
  device float* out_sc_row = EmitScores ? (out_scores + ulong(row) * ulong(topk)) : nullptr;
  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);

  // Fast path: dense row (nb <= topk) -> emit [0..nb-1, -1..-1] directly
  // (plus exact per-slot scores and -1.0f padding when EmitScores is true).
  if (nb_raw <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb_raw) ? int(i) : -1;
      if constexpr (EmitScores) {
        out_sc_row[i] = (i < nb_raw && i < p.max_blocks) ? s[i] : -1.0f;
      }
    }
    return;
  }
  const uint nb = min(nb_raw, p.max_blocks);
  if (nb <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? int(i) : -1;
      if constexpr (EmitScores) {
        out_sc_row[i] = (i < nb) ? s[i] : -1.0f;
      }
    }
    return;
  }

  radix11_select_contiguous<EmitScores>(
      s, nb, 0u, topk, tg_threads, out_row, out_sc_row, sh, tid, lane, sg);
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
  threadgroup Radix11SelectShared sh;
  qwen4_paged_indexer_select_radix11_impl<false>(
      scores, nb_per_row, out_selected, nullptr, p, sh, r_local, tid, lane, sg);
}

[[kernel]] void qwen4_paged_indexer_select_radix11_scores(
    const device float* scores [[buffer(0)]],        // [tile_rows, score_stride]
    const device int* nb_per_row [[buffer(1)]],      // [all_rows]
    device int* out_selected [[buffer(2)]],          // [all_rows, topk]
    constant PagedIndexerParams& p [[buffer(3)]],
    device float* out_scores [[buffer(4)]],          // [all_rows, topk]
    uint r_local [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup Radix11SelectShared sh;
  qwen4_paged_indexer_select_radix11_impl<true>(
      scores, nb_per_row, out_selected, out_scores, p, sh, r_local, tid, lane, sg);
}

// ============================================================================
// 3b. 2-Stage Parallel Chunked 11-Bit Radix Top-K (`_part` + `_merge`)
//     Stage 1: Grid = (tile_rows, num_parts, 1), TG = (512, 1, 1)
//       Each (row, part) selects ascending top-k over contiguous [lo, hi),
//       emitting (cand_ids, cand_scores) padded with (-1, -1.0f).
//     Stage 2: Grid = (tile_rows, 1, 1), TG = (1024, 1, 1)
//       Runs radix11 on [0 .. num_parts * topk) with strict `cand_ids >= 0`
//       gating in ALL passes, compaction, and scatter -> 100% bit-exact parity
//       with 1-stage `select_radix11[_scores]`.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_paged_indexer_select_radix11_part(
    const device float* scores [[buffer(0)]],        // [tile_rows, score_stride]
    const device int* nb_per_row [[buffer(1)]],      // [all_rows]
    device int* cand_ids [[buffer(2)]],              // [tile_rows, num_parts * topk]
    device float* cand_scores [[buffer(3)]],         // [tile_rows, num_parts * topk]
    constant PagedIndexerParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r_local = group.x;
  const uint part = group.y;
  if (r_local >= p.total_rows || part >= p.num_parts) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const int nb_i = nb_per_row[row];
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  if (nb_raw <= topk) {
    return;
  }
  const uint nb = min(nb_raw, p.max_blocks);
  if (nb <= topk) {
    return;
  }

  const uint chunk = (nb + p.num_parts - 1u) / p.num_parts;
  const uint lo = min(part * chunk, nb);
  const uint hi = min(lo + chunk, nb);
  const uint chunk_len = hi - lo;

  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);
  const ulong out_base = (ulong(r_local) * ulong(p.num_parts) + ulong(part)) * ulong(topk);
  device int* out_ids = cand_ids + out_base;
  device float* out_sc = cand_scores + out_base;

  if (chunk_len <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      if (i < chunk_len) {
        out_ids[i] = int(lo + i);
        out_sc[i] = s[lo + i];
      } else {
        out_ids[i] = -1;
        out_sc[i] = -1.0f;
      }
    }
    return;
  }

  threadgroup Radix11SelectShared sh;
  radix11_select_contiguous<true>(
      s + lo, chunk_len, lo, topk, tg_threads, out_ids, out_sc, sh, tid, lane, sg);
}

[[kernel]] void qwen4_paged_indexer_select_radix11_merge(
    const device int* cand_ids [[buffer(0)]],        // [tile_rows, num_parts * topk]
    const device float* cand_scores [[buffer(1)]],   // [tile_rows, num_parts * topk]
    const device float* scores [[buffer(2)]],        // [tile_rows, score_stride] (dense fast path)
    const device int* nb_per_row [[buffer(3)]],      // [all_rows]
    device int* out_selected [[buffer(4)]],          // [all_rows, topk]
    device float* out_scores [[buffer(5)]],          // [all_rows, topk] (when emit_scores != 0)
    constant PagedIndexerParams& p [[buffer(6)]],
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
  const bool emit_scores = (p.emit_scores != 0u);
  const int nb_i = nb_per_row[row];
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  device int* out_row = out_selected + ulong(row) * ulong(topk);
  device float* out_sc_row = emit_scores ? (out_scores + ulong(row) * ulong(topk)) : nullptr;
  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);

  // Ragged dense fast path (identical to 1-stage `select_radix11[_scores]`).
  if (nb_raw <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb_raw) ? int(i) : -1;
      if (emit_scores) {
        out_sc_row[i] = (i < nb_raw && i < p.max_blocks) ? s[i] : -1.0f;
      }
    }
    return;
  }
  const uint nb = min(nb_raw, p.max_blocks);
  if (nb <= topk) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? int(i) : -1;
      if (emit_scores) {
        out_sc_row[i] = (i < nb) ? s[i] : -1.0f;
      }
    }
    return;
  }

  const uint total_cands = p.num_parts * topk;
  const ulong cand_base = ulong(r_local) * ulong(total_cands);
  const device int* cand_ids_row = cand_ids + cand_base;
  const device float* cand_scores_row = cand_scores + cand_base;

  threadgroup Radix11SelectShared sh;
  const uint num_sgs = tg_threads >> 5u;
  const uint num_words = (total_cands + 31u) >> 5u;
  const uint per = (num_words + num_sgs - 1u) / num_sgs;
  const uint w0 = min(sg * per, num_words);
  const uint w1 = min(w0 + per, num_words);
  const uint n_words = w1 - w0;
  const bool cache_pass1 = (per <= kPass1CacheElems);

  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kPass1CacheElems];
  uint pass1_valid_mask = 0u;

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
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = (idx < total_cands) && (cand_ids_row[idx] >= 0);
        const uint v = in_range ? indexer_score_key(cand_scores_row[idx]) : 0u;
        pass1_keys[wi] = v;
        if (in_range) {
          pass1_valid_mask |= (1u << wi);
        }
        radix11_hist_add_simd(hist, in_range, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const bool in_range = ((pass1_valid_mask >> wi) & 1u) != 0u;
        const uint v = in_range ? pass1_keys[wi] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = (idx < total_cands) && (cand_ids_row[idx] >= 0);
        const uint v = in_range ? indexer_score_key(cand_scores_row[idx]) : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = cache_pass1
            ? (((pass1_valid_mask >> wi) & 1u) != 0u)
            : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
        const uint v = in_range
            ? (cache_pass1 ? pass1_keys[wi] : indexer_score_key(cand_scores_row[idx]))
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

  // Phase 2: Ascending scatter over [0..total_cands). Valid `cand_ids_row` entries
  // are already strictly ascending in block ID across chunks and within each chunk!
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint idx = ((w0 + wi) << 5u) + lane;
    const bool valid = cache_pass1
        ? (((pass1_valid_mask >> wi) & 1u) != 0u)
        : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
    const uint raw_v = valid
        ? (cache_pass1 ? pass1_keys[wi] : indexer_score_key(cand_scores_row[idx]))
        : 0u;
    const uint v = raw_v & prefix_mask;
    const bool is_gt = valid && (v > prefix);
    const bool is_eq = valid && (v == prefix);
    const uint g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    const uint e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[w0 + wi] = g_m;
      tg_eq_masks[w0 + wi] = e_m;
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
    const uint idx = ((w0 + wi) << 5u) + lane;
    bool is_gt;
    bool is_eq;
    uint eq_mask;
    if (cache_scatter) {
      const uint g_m = tg_gt_masks[w0 + wi];
      eq_mask = tg_eq_masks[w0 + wi];
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const bool valid = (idx < total_cands) && (cand_ids_row[idx] >= 0);
      const uint v = valid ? (indexer_score_key(cand_scores_row[idx]) & prefix_mask) : 0u;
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
        out_row[dst_idx] = cand_ids_row[idx];
        if (emit_scores) {
          out_sc_row[dst_idx] = cand_scores_row[idx];
        }
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}

// ============================================================================
// 3c. Resident-Masked 3-Pass 11-Bit Radix Top-K Select
//     (`qwen4_paged_indexer_select_radix11_resident`)
//     Grid: (tile_rows, 1, 1), TG: (tg_threads, 1, 1) (power of 2 <= 1024)
//     Used by `paged_indexer_select_dual` on raw `scores` without copying.
//     Strictly gates active blocks on `b < nb && is_resident(b)` so a cold block
//     is NEVER selected even when resident blocks tie at 0.0f.
//     Handles up to 98,304+ blocks cleanly (kScatterTgMaxWords = 3072 -> 393K tokens;
//     falls back to L2 re-read beyond that with zero data loss).
// ============================================================================
[[kernel]] void qwen4_paged_indexer_select_radix11_resident(
    const device float* scores [[buffer(0)]],        // [tile_rows, score_stride]
    const device int* nb_per_row [[buffer(1)]],      // [all_rows]
    const device uint* resident_bits [[buffer(2)]],  // [res_words] or [num_lanes, lane_res_words]
    device int* out_selected [[buffer(3)]],          // [all_rows, topk]
    constant PagedIndexerParams& p [[buffer(4)]],
    constant PagedIndexerResidencyParams& rp [[buffer(5)]],
    const device int* row_to_lane [[buffer(6)]],     // [all_rows]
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
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  const uint nb = min(nb_raw, p.max_blocks);
  device int* out_row = out_selected + ulong(row) * ulong(topk);

  uint row_words = 0u;
  const device uint* row_res = resolve_row_resident_bits(
      row, resident_bits, row_to_lane, rp, row_words);

  const uint nb_words = (nb + 31u) >> 5u;
  const uint eff_words = min(nb_words, row_words);
  if (nb == 0u || eff_words == 0u) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = -1;
    }
    return;
  }

  threadgroup Radix11SelectShared sh;
  threadgroup uint tg_total_res[1];

  const uint per = (eff_words + num_sgs - 1u) / num_sgs;
  const uint w0 = min(sg * per, eff_words);
  const uint w1 = min(w0 + per, eff_words);
  const uint n_words = w1 - w0;

  // Step 1: Count total resident blocks strictly from `row_res` (zero score reads).
  uint sg_res_local = 0u;
  for (uint wi = lane; wi < n_words; wi += 32u) {
    sg_res_local += popcount(resident_word_masked(w0 + wi, nb, row_res));
  }
  const uint sg_res = simd_sum(sg_res_local);
  if (lane == 0u) {
    sh.sg_counts_a[sg] = sg_res;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint c = (lane < num_sgs) ? sh.sg_counts_a[lane] : 0u;
    const uint exc = simd_prefix_exclusive_sum(c);
    const uint tot = simd_sum(c);
    if (lane < num_sgs) {
      sh.sg_counts_a[lane] = exc;
    }
    if (lane == 0u) {
      tg_total_res[0] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_res = tg_total_res[0];

  // Fast path: <= topk resident blocks -> emit all resident block IDs ascending,
  // padded with -1 to topk, without touching `scores`.
  if (total_res <= topk) {
    uint out_pos = sh.sg_counts_a[sg];
    for (uint wi = 0u; wi < n_words; ++wi) {
      const uint w = w0 + wi;
      const uint rmask = resident_word_masked(w, nb, row_res);
      if (rmask == 0u) continue;
      if (((rmask >> lane) & 1u) != 0u) {
        const uint dst = out_pos + popcount(rmask & ((1u << lane) - 1u));
        out_row[dst] = int((w << 5u) + lane);
      }
      out_pos += popcount(rmask);
    }
    for (uint i = total_res + tid; i < topk; i += tg_threads) {
      out_row[i] = -1;
    }
    return;
  }

  // Phase 1: 3-pass 11-bit radix threshold selection strictly over resident blocks.
  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);
  const bool cache_pass1 = (per <= kPass1CacheElems);

  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kPass1CacheElems];
  uint pass1_valid_mask = 0u;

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
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint w = w0 + wi;
        const uint rmask = resident_word_masked(w, nb, row_res);
        if (rmask == 0u) {
          pass1_keys[wi] = 0u;
          continue;
        }
        const bool in_res = ((rmask >> lane) & 1u) != 0u;
        const uint b = (w << 5u) + lane;
        const uint v = in_res ? indexer_score_key(s[b]) : 0u;
        pass1_keys[wi] = v;
        if (in_res) {
          pass1_valid_mask |= (1u << wi);
        }
        radix11_hist_add_simd(hist, in_res, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const bool in_res = ((pass1_valid_mask >> wi) & 1u) != 0u;
        const uint v = in_res ? pass1_keys[wi] : 0u;
        const bool active = in_res && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint w = w0 + wi;
        const uint rmask = resident_word_masked(w, nb, row_res);
        if (rmask == 0u) continue;
        const bool in_res = ((rmask >> lane) & 1u) != 0u;
        const uint b = (w << 5u) + lane;
        const uint v = in_res ? indexer_score_key(s[b]) : 0u;
        const bool active = in_res && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over `bins`.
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

    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        bool match = false;
        uint v = 0u;
        if (cache_pass1) {
          const bool in_res = ((pass1_valid_mask >> wi) & 1u) != 0u;
          v = in_res ? pass1_keys[wi] : 0u;
          match = in_res && ((v & prefix_mask) == prefix);
        } else {
          const uint w = w0 + wi;
          const uint rmask = resident_word_masked(w, nb, row_res);
          if (rmask != 0u) {
            const bool in_res = ((rmask >> lane) & 1u) != 0u;
            const uint b = (w << 5u) + lane;
            v = in_res ? indexer_score_key(s[b]) : 0u;
            match = in_res && ((v & prefix_mask) == prefix);
          }
        }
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

  // Phase 2: Ascending scatter over resident blocks (earliest-ID tie-breaking).
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kScatterTgMaxWords];
  const bool cache_scatter = (eff_words <= kScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    uint g_m = 0u;
    uint e_m = 0u;
    if (cache_pass1) {
      const bool in_res = ((pass1_valid_mask >> wi) & 1u) != 0u;
      const uint raw_v = in_res ? pass1_keys[wi] : 0u;
      const uint v = raw_v & prefix_mask;
      const bool is_gt = in_res && (v > prefix);
      const bool is_eq = in_res && (v == prefix);
      g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
      e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    } else {
      const uint w = w0 + wi;
      const uint rmask = resident_word_masked(w, nb, row_res);
      if (rmask != 0u) {
        const bool in_res = ((rmask >> lane) & 1u) != 0u;
        const uint b = (w << 5u) + lane;
        const uint raw_v = in_res ? indexer_score_key(s[b]) : 0u;
        const uint v = raw_v & prefix_mask;
        const bool is_gt = in_res && (v > prefix);
        const bool is_eq = in_res && (v == prefix);
        g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
        e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
      }
    }
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[w0 + wi] = g_m;
      tg_eq_masks[w0 + wi] = e_m;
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
    const uint w = w0 + wi;
    const uint b = (w << 5u) + lane;
    bool is_gt = false;
    bool is_eq = false;
    uint eq_mask = 0u;
    if (cache_scatter) {
      const uint g_m = tg_gt_masks[w];
      eq_mask = tg_eq_masks[w];
      if ((g_m | eq_mask) == 0u) continue;
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const uint rmask = resident_word_masked(w, nb, row_res);
      if (rmask == 0u) continue;
      const bool in_res = ((rmask >> lane) & 1u) != 0u;
      const uint v = in_res ? (indexer_score_key(s[b]) & prefix_mask) : 0u;
      is_gt = in_res && (v > prefix);
      is_eq = in_res && (v == prefix);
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

// ============================================================================
// 3c-2. 2-Stage Parallel Chunked Resident-Masked 11-Bit Radix Top-K
//       (`qwen4_paged_indexer_select_radix11_resident_part` +
//        `qwen4_paged_indexer_select_radix11_resident_merge`)
//       Stage 1: Grid = (tile_rows, num_parts, 1), TG = (tg_part <= 512, 1, 1)
//         Partitions `eff_words = min((nb + 31) >> 5, row_words)` into
//         `num_parts` strictly ascending word ranges `[pw0, pw1)`.
//         - `chunk_res == 0`: fills `(-1, -1.0f)` with zero score reads.
//         - `chunk_res <= topk`: scatters ascending resident `(int(b), s[b])`
//           padded with `(-1, -1.0f)` (zero radix passes; zero score reads on
//           unscored dense `nb <= topk` rows).
//         - `chunk_res > topk`: 3-pass 11-bit radix top-k with register pass1
//           cache (`kPass1CacheElems = 16`) and partition-local scatter mask
//           cache (`kScatterTgMaxWords = 3072`).
//       Stage 2: Grid = (tile_rows, 1, 1), TG = (tg_merge <= 1024, 1, 1)
//         Counts valid candidates (`cand_ids >= 0`) across `num_parts * topk`:
//         - `total_valid <= topk`: scatters ascending valid IDs + `-1` padding.
//         - `total_valid > topk`: 3-pass 11-bit radix top-k strictly gated on
//           `cand_ids >= 0`, earliest-ID tie-breaking -> 100% bit-exact parity
//           with 1-stage `select_radix11_resident`.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_paged_indexer_select_radix11_resident_part(
    const device float* scores [[buffer(0)]],        // [tile_rows, score_stride]
    const device int* nb_per_row [[buffer(1)]],      // [all_rows]
    const device uint* resident_bits [[buffer(2)]],  // [res_words] or [num_lanes, lane_res_words]
    device int* cand_ids [[buffer(3)]],              // [tile_rows, num_parts * topk]
    device float* cand_scores [[buffer(4)]],         // [tile_rows, num_parts * topk]
    constant PagedIndexerParams& p [[buffer(5)]],
    constant PagedIndexerResidencyParams& rp [[buffer(6)]],
    const device int* row_to_lane [[buffer(7)]],     // [all_rows]
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r_local = group.x;
  const uint part = group.y;
  if (r_local >= p.total_rows || part >= p.num_parts) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const uint num_sgs = tg_threads >> 5u;
  const int nb_i = nb_per_row[row];
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  const uint nb = min(nb_raw, p.max_blocks);

  const ulong out_base =
      (ulong(r_local) * ulong(p.num_parts) + ulong(part)) * ulong(topk);
  device int* out_ids = cand_ids + out_base;
  device float* out_sc = cand_scores + out_base;

  uint row_words = 0u;
  const device uint* row_res = resolve_row_resident_bits(
      row, resident_bits, row_to_lane, rp, row_words);

  const uint nb_words = (nb + 31u) >> 5u;
  const uint eff_words = min(nb_words, row_words);
  if (nb == 0u || eff_words == 0u) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_ids[i] = -1;
      out_sc[i] = -1.0f;
    }
    return;
  }

  const uint words_per_part = (eff_words + p.num_parts - 1u) / p.num_parts;
  const uint pw0 = min(part * words_per_part, eff_words);
  const uint pw1 = min(pw0 + words_per_part, eff_words);
  const uint part_words = pw1 - pw0;
  if (part_words == 0u) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_ids[i] = -1;
      out_sc[i] = -1.0f;
    }
    return;
  }

  threadgroup Radix11SelectShared sh;
  threadgroup uint tg_chunk_res[1];

  const uint per = (part_words + num_sgs - 1u) / num_sgs;
  const uint local_w0 = min(sg * per, part_words);
  const uint local_w1 = min(local_w0 + per, part_words);
  const uint n_words = local_w1 - local_w0;
  const uint w0 = pw0 + local_w0;

  // Step 1: Count resident blocks in `[pw0, pw1)` strictly from `row_res` (zero score reads).
  uint sg_res_local = 0u;
  for (uint wi = lane; wi < n_words; wi += 32u) {
    sg_res_local += popcount(resident_word_masked(w0 + wi, nb, row_res));
  }
  const uint sg_res = simd_sum(sg_res_local);
  if (lane == 0u) {
    sh.sg_counts_a[sg] = sg_res;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint c = (lane < num_sgs) ? sh.sg_counts_a[lane] : 0u;
    const uint exc = simd_prefix_exclusive_sum(c);
    const uint tot = simd_sum(c);
    if (lane < num_sgs) {
      sh.sg_counts_a[lane] = exc;
    }
    if (lane == 0u) {
      tg_chunk_res[0] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint chunk_res = tg_chunk_res[0];
  if (chunk_res == 0u) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_ids[i] = -1;
      out_sc[i] = -1.0f;
    }
    return;
  }

  const device float* s = scores + ulong(r_local) * ulong(p.score_stride);

  // Fast path: <= topk resident blocks in this partition -> scatter all ascending
  // with zero radix passes (and zero score reads on dense rows where `nb <= topk`).
  if (chunk_res <= topk) {
    const bool read_scores = (nb > topk) || (p.emit_scores != 0u);
    uint out_pos = sh.sg_counts_a[sg];
    for (uint wi = 0u; wi < n_words; ++wi) {
      const uint w = w0 + wi;
      const uint rmask = resident_word_masked(w, nb, row_res);
      if (rmask == 0u) continue;
      if (((rmask >> lane) & 1u) != 0u) {
        const uint b = (w << 5u) + lane;
        const uint dst = out_pos + popcount(rmask & ((1u << lane) - 1u));
        out_ids[dst] = int(b);
        out_sc[dst] = read_scores ? s[b] : 0.0f;
      }
      out_pos += popcount(rmask);
    }
    for (uint i = chunk_res + tid; i < topk; i += tg_threads) {
      out_ids[i] = -1;
      out_sc[i] = -1.0f;
    }
    return;
  }

  // Phase 1: 3-pass 11-bit radix threshold selection strictly over resident blocks in `[pw0, pw1)`.
  const bool cache_pass1 = (per <= kPass1CacheElems);

  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kPass1CacheElems];
  uint pass1_valid_mask = 0u;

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
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint w = w0 + wi;
        const uint rmask = resident_word_masked(w, nb, row_res);
        if (rmask == 0u) {
          pass1_keys[wi] = 0u;
          continue;
        }
        const bool in_res = ((rmask >> lane) & 1u) != 0u;
        const uint b = (w << 5u) + lane;
        const uint v = in_res ? indexer_score_key(s[b]) : 0u;
        pass1_keys[wi] = v;
        if (in_res) {
          pass1_valid_mask |= (1u << wi);
        }
        radix11_hist_add_simd(hist, in_res, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const bool in_res = ((pass1_valid_mask >> wi) & 1u) != 0u;
        const uint v = in_res ? pass1_keys[wi] : 0u;
        const bool active = in_res && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint w = w0 + wi;
        const uint rmask = resident_word_masked(w, nb, row_res);
        if (rmask == 0u) continue;
        const bool in_res = ((rmask >> lane) & 1u) != 0u;
        const uint b = (w << 5u) + lane;
        const uint v = in_res ? indexer_score_key(s[b]) : 0u;
        const bool active = in_res && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over `bins`.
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

    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        bool match = false;
        uint v = 0u;
        if (cache_pass1) {
          const bool in_res = ((pass1_valid_mask >> wi) & 1u) != 0u;
          v = in_res ? pass1_keys[wi] : 0u;
          match = in_res && ((v & prefix_mask) == prefix);
        } else {
          const uint w = w0 + wi;
          const uint rmask = resident_word_masked(w, nb, row_res);
          if (rmask != 0u) {
            const bool in_res = ((rmask >> lane) & 1u) != 0u;
            const uint b = (w << 5u) + lane;
            v = in_res ? indexer_score_key(s[b]) : 0u;
            match = in_res && ((v & prefix_mask) == prefix);
          }
        }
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

  // Phase 2: Ascending scatter of `(int(b), s[b])` over `[pw0, pw1)` (earliest-ID tie-breaking).
  // Partition-local indexing `local_w0 + wi < part_words <= kScatterTgMaxWords`.
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kScatterTgMaxWords];
  const bool cache_scatter = (part_words <= kScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    uint g_m = 0u;
    uint e_m = 0u;
    if (cache_pass1) {
      const bool in_res = ((pass1_valid_mask >> wi) & 1u) != 0u;
      const uint raw_v = in_res ? pass1_keys[wi] : 0u;
      const uint v = raw_v & prefix_mask;
      const bool is_gt = in_res && (v > prefix);
      const bool is_eq = in_res && (v == prefix);
      g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
      e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    } else {
      const uint w = w0 + wi;
      const uint rmask = resident_word_masked(w, nb, row_res);
      if (rmask != 0u) {
        const bool in_res = ((rmask >> lane) & 1u) != 0u;
        const uint b = (w << 5u) + lane;
        const uint raw_v = in_res ? indexer_score_key(s[b]) : 0u;
        const uint v = raw_v & prefix_mask;
        const bool is_gt = in_res && (v > prefix);
        const bool is_eq = in_res && (v == prefix);
        g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
        e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
      }
    }
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[local_w0 + wi] = g_m;
      tg_eq_masks[local_w0 + wi] = e_m;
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
    const uint lw = local_w0 + wi;
    const uint w = w0 + wi;
    const uint b = (w << 5u) + lane;
    bool is_gt = false;
    bool is_eq = false;
    uint eq_mask = 0u;
    if (cache_scatter) {
      const uint g_m = tg_gt_masks[lw];
      eq_mask = tg_eq_masks[lw];
      if ((g_m | eq_mask) == 0u) continue;
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const uint rmask = resident_word_masked(w, nb, row_res);
      if (rmask == 0u) continue;
      const bool in_res = ((rmask >> lane) & 1u) != 0u;
      const uint v = in_res ? (indexer_score_key(s[b]) & prefix_mask) : 0u;
      is_gt = in_res && (v > prefix);
      is_eq = in_res && (v == prefix);
      eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    }
    const uint eq_rank = popcount(eq_mask & ((1u << lane) - 1u));
    const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
    const uint take_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (take) {
      const uint dst_idx = out_pos + popcount(take_mask & ((1u << lane) - 1u));
      if (dst_idx < topk) {
        out_ids[dst_idx] = int(b);
        out_sc[dst_idx] = s[b];
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}

[[kernel]] void qwen4_paged_indexer_select_radix11_resident_merge(
    const device int* cand_ids [[buffer(0)]],        // [tile_rows, num_parts * topk]
    const device float* cand_scores [[buffer(1)]],   // [tile_rows, num_parts * topk]
    const device int* nb_per_row [[buffer(2)]],      // [all_rows]
    device int* out_selected [[buffer(3)]],          // [all_rows, topk]
    constant PagedIndexerParams& p [[buffer(4)]],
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
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  const uint nb = min(nb_raw, p.max_blocks);
  device int* out_row = out_selected + ulong(row) * ulong(topk);

  if (nb == 0u || p.num_parts == 0u) {
    for (uint i = tid; i < topk; i += tg_threads) {
      out_row[i] = -1;
    }
    return;
  }

  const uint total_cands = p.num_parts * topk;
  const ulong cand_base = ulong(r_local) * ulong(total_cands);
  const device int* cand_ids_row = cand_ids + cand_base;
  const device float* cand_scores_row = cand_scores + cand_base;

  threadgroup Radix11SelectShared sh;
  threadgroup uint tg_total_valid[1];

  const uint num_words = (total_cands + 31u) >> 5u;
  const uint per = (num_words + num_sgs - 1u) / num_sgs;
  const uint w0 = min(sg * per, num_words);
  const uint w1 = min(w0 + per, num_words);
  const uint n_words = w1 - w0;
  const bool cache_pass1 = (per <= kPass1CacheElems);

  // Step 1: Count valid candidates (`cand_ids_row[idx] >= 0`) across all partitions
  // using simdgroup + TG prefix sum (and cache validity bits for Pass 1..Scatter).
  uint pass1_valid_mask = 0u;
  uint sg_valid = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint idx = ((w0 + wi) << 5u) + lane;
    const bool valid = (idx < total_cands) && (cand_ids_row[idx] >= 0);
    if (cache_pass1 && valid) {
      pass1_valid_mask |= (1u << wi);
    }
    const uint v_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
    sg_valid += popcount(v_mask);
  }
  if (lane == 0u) {
    sh.sg_counts_a[sg] = sg_valid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint c = (lane < num_sgs) ? sh.sg_counts_a[lane] : 0u;
    const uint exc = simd_prefix_exclusive_sum(c);
    const uint tot = simd_sum(c);
    if (lane < num_sgs) {
      sh.sg_counts_a[lane] = exc;
    }
    if (lane == 0u) {
      tg_total_valid[0] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_valid = tg_total_valid[0];

  // Fast path: <= topk valid candidates -> scatter all ascending and pad `-1`.
  // Handles 0, < topk, == topk (including single-active-partition topk) bit-exact
  // without reading `cand_scores`.
  if (total_valid <= topk) {
    if (total_valid > 0u) {
      uint out_pos = sh.sg_counts_a[sg];
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool valid = cache_pass1
            ? (((pass1_valid_mask >> wi) & 1u) != 0u)
            : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
        const uint v_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
        if (v_mask == 0u) continue;
        if (valid) {
          const uint dst = out_pos + popcount(v_mask & ((1u << lane) - 1u));
          out_row[dst] = cand_ids_row[idx];
        }
        out_pos += popcount(v_mask);
      }
    }
    for (uint i = total_valid + tid; i < topk; i += tg_threads) {
      out_row[i] = -1;
    }
    return;
  }

  // Phase 1: 3-pass 11-bit radix threshold selection strictly over valid candidates.
  threadgroup atomic_uint* hist =
      reinterpret_cast<threadgroup atomic_uint*>(&sh.scratch[0]);
  threadgroup uint* candidates = &sh.scratch[kRadixBins];
  threadgroup atomic_uint& cand_count = sh.cand_count;
  threadgroup uint* sg_counts_a = sh.sg_counts_a;
  threadgroup uint* sg_counts_b = sh.sg_counts_b;
  threadgroup uint* thresh_meta = sh.thresh_meta;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint wanted = topk;
  bool all = false;
  bool gathered = false;
  uint pass1_keys[kPass1CacheElems];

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
      for (uint wi = 0u; wi < n_words; ++wi) {
        const bool in_range = ((pass1_valid_mask >> wi) & 1u) != 0u;
        const uint idx = ((w0 + wi) << 5u) + lane;
        const uint v = in_range ? indexer_score_key(cand_scores_row[idx]) : 0u;
        pass1_keys[wi] = v;
        radix11_hist_add_simd(hist, in_range, (v >> shift) & bin_mask, lane);
      }
    } else if (cache_pass1) {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const bool in_range = ((pass1_valid_mask >> wi) & 1u) != 0u;
        const uint v = in_range ? pass1_keys[wi] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else {
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = (idx < total_cands) && (cand_ids_row[idx] >= 0);
        const uint v = in_range ? indexer_score_key(cand_scores_row[idx]) : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        radix11_hist_add_simd(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    if (!gathered && !all && shift > 0u &&
        atomic_load_explicit(&hist[t_bin], memory_order_relaxed) <= kRadixCandidates) {
      if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint wi = 0u; wi < n_words; ++wi) {
        const uint idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = cache_pass1
            ? (((pass1_valid_mask >> wi) & 1u) != 0u)
            : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
        const uint v = in_range
            ? (cache_pass1 ? pass1_keys[wi] : indexer_score_key(cand_scores_row[idx]))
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

  // Phase 2: Ascending scatter over `[0, total_cands)`. Valid `cand_ids_row` entries
  // are strictly ascending across and within partitions -> exact earliest-ID tie-break.
  threadgroup uint* tg_gt_masks = &sh.scratch[0];
  threadgroup uint* tg_eq_masks = &sh.scratch[kScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kScatterTgMaxWords);

  uint sg_gt = 0u;
  uint sg_eq = 0u;
  for (uint wi = 0u; wi < n_words; ++wi) {
    const uint idx = ((w0 + wi) << 5u) + lane;
    const bool valid = cache_pass1
        ? (((pass1_valid_mask >> wi) & 1u) != 0u)
        : ((idx < total_cands) && (cand_ids_row[idx] >= 0));
    const uint raw_v = valid
        ? (cache_pass1 ? pass1_keys[wi] : indexer_score_key(cand_scores_row[idx]))
        : 0u;
    const uint v = raw_v & prefix_mask;
    const bool is_gt = valid && (v > prefix);
    const bool is_eq = valid && (v == prefix);
    const uint g_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_gt)));
    const uint e_m = uint(static_cast<simd_vote::vote_t>(simd_ballot(is_eq)));
    sg_gt += popcount(g_m);
    sg_eq += popcount(e_m);
    if (cache_scatter && lane == 0u) {
      tg_gt_masks[w0 + wi] = g_m;
      tg_eq_masks[w0 + wi] = e_m;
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
    const uint idx = ((w0 + wi) << 5u) + lane;
    bool is_gt;
    bool is_eq;
    uint eq_mask;
    if (cache_scatter) {
      const uint g_m = tg_gt_masks[w0 + wi];
      eq_mask = tg_eq_masks[w0 + wi];
      if ((g_m | eq_mask) == 0u) continue;
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const bool valid = (idx < total_cands) && (cand_ids_row[idx] >= 0);
      const uint v = valid ? (indexer_score_key(cand_scores_row[idx]) & prefix_mask) : 0u;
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
        out_row[dst_idx] = cand_ids_row[idx];
      }
    }
    out_pos += popcount(take_mask);
    eq_seen += popcount(eq_mask);
  }
}

// ============================================================================
// 3d. In-Place Resident Score Bias (`qwen4_paged_indexer_bias_resident_scores`)
//     Grid: (tile_rows, 1, 1), TG: (tg_threads, 1, 1) (power of 2 <= 1024)
//     Universal (non-NAX) kernel run as Step A.5 strictly AFTER Step A
//     (`select_radix11_resident`, which stays 100% unbiased) and BEFORE Step B
//     (`select_radix11` or `_part` + `_merge`) when `rp.bonus_scale > 0.0f`.
//     Pass 1: computes row-wide mean over valid finite scores `max(v, 0.0f)`
//             for `b in [0, nb)`.
//     Pass 2: adds `delta = rp.bonus_scale * max(mean_valid, 0.1f)` strictly
//             to resident blocks (`b < nb && resident_bits[b] == 1`).
// ============================================================================
[[kernel]] void qwen4_paged_indexer_bias_resident_scores(
    device float* scores [[buffer(0)]],              // [tile_rows, score_stride]
    const device int* nb_per_row [[buffer(1)]],      // [all_rows]
    const device uint* resident_bits [[buffer(2)]],  // [res_words] or [num_lanes, lane_res_words]
    constant PagedIndexerParams& p [[buffer(3)]],
    constant PagedIndexerResidencyParams& rp [[buffer(4)]],
    const device int* row_to_lane [[buffer(5)]],     // [all_rows]
    uint r_local [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r_local >= p.total_rows || !(rp.bonus_scale > 0.0f) || !isfinite(rp.bonus_scale)) {
    return;
  }
  const uint row = p.row_offset + r_local;
  const uint topk = p.topk;
  const uint tg_threads = p.tg_threads;
  const uint num_sgs = tg_threads >> 5u;
  const int nb_i = nb_per_row[row];
  const uint nb_raw = (nb_i > 0) ? uint(nb_i) : 0u;
  const uint nb = min(nb_raw, p.max_blocks);
  if (nb_raw <= topk || nb <= topk) {
    return;
  }
  uint row_words = 0u;
  const device uint* row_res = resolve_row_resident_bits(
      row, resident_bits, row_to_lane, rp, row_words);
  const uint nb_words = (nb + 31u) >> 5u;
  const uint eff_words = min(nb_words, row_words);
  if (eff_words == 0u) {
    return;
  }

  device float* s = scores + ulong(r_local) * ulong(p.score_stride);

  // Pass 1: Row-wide mean over valid finite scores `max(v, 0.0f)` in `[0, nb)`.
  float local_sum = 0.0f;
  uint local_cnt = 0u;
  for (uint b = tid; b < nb; b += tg_threads) {
    const float v = s[b];
    if (isfinite(v)) {
      local_sum += max(v, 0.0f);
      local_cnt += 1u;
    }
  }
  const float sg_sum = simd_sum(local_sum);
  const uint sg_cnt = simd_sum(local_cnt);

  threadgroup float sg_sums[32];
  threadgroup uint sg_cnts[32];
  threadgroup float tg_delta[1];
  if (lane == 0u) {
    sg_sums[sg] = sg_sum;
    sg_cnts[sg] = sg_cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float v_sum = (lane < num_sgs) ? sg_sums[lane] : 0.0f;
    const uint v_cnt = (lane < num_sgs) ? sg_cnts[lane] : 0u;
    const float tot_sum = simd_sum(v_sum);
    const uint tot_cnt = simd_sum(v_cnt);
    if (lane == 0u) {
      const float mean_valid = (tot_cnt > 0u) ? (tot_sum / float(tot_cnt)) : 0.0f;
      tg_delta[0] = rp.bonus_scale * max(mean_valid, 0.1f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float delta = tg_delta[0];
  if (!(delta > 0.0f) || !isfinite(delta)) {
    return;
  }

  // Pass 2: Add `delta` strictly to resident blocks within `[0, nb)`.
  for (uint w = sg; w < eff_words; w += num_sgs) {
    const uint rmask = resident_word_masked(w, nb, row_res);
    if (rmask == 0u) {
      continue;
    }
    if (((rmask >> lane) & 1u) != 0u) {
      const uint b = (w << 5u) + lane;
      s[b] += delta;
    }
  }
}

// ============================================================================
// 4. Fused 1-TG Sparse Tree Top-K Merge (`qwen4_merge_sparse_tree_topk`)
//    Grid: (total_rows, 1, 1), TG: (256, 1, 1)
//    Dynamic TG memory `[[threadgroup(0)]]`: 2 * topk uint32s (tg_scores, tg_meta)
//    Replaces Regime 3's 25-80 MLX merge ops (and optional new-block BF16 scoring)
//    with a single Metal dispatch while matching `merge_sparse_tree_topk` bit-for-bit
//    (earliest/latest tie-breaking, NaN propagation, +/-INF, ancestor bitmasks).
// ============================================================================
struct MergeSparseTreeTopkParams {
  uint32_t total_rows;           // T
  uint32_t topk;                 // K (1..=3840)
  uint32_t max_extra;            // E (1..=32)
  uint32_t prefer_latest_on_tie; // 0 = earliest wins (radix11), 1 = latest wins (argpartition)
  uint32_t score_from_qk;        // 0 = read scores_new, 1 = score iq_rot x new_block_keys
  uint32_t k_new;                // K_new (only used when score_from_qk != 0)
  float    idx_scale;            // 1.0f / sqrt(128.0f) (only used when score_from_qk != 0)
  uint32_t valid_is_u8;          // 0 = int32 row_new_valid, 1 = bool/uint8 row_new_valid
};
static_assert(sizeof(MergeSparseTreeTopkParams) == 32, "MergeSparseTreeTopkParams ABI");

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_merge_sparse_tree_topk(
    const device int* sel_old [[buffer(0)]],             // [T, topk]
    const device float* scores_old [[buffer(1)]],        // [T, topk]
    const device float* scores_new [[buffer(2)]],        // [T, max_extra] (score_from_qk == 0)
    const device uchar* row_new_valid [[buffer(3)]],     // [T, max_extra] (int32 or bool/u8)
    const device uint* init_ancestors [[buffer(4)]],     // [T]
    const device uint* bmasks_new [[buffer(5)]],         // [T, max_extra]
    const device bfloat* iq_rot [[buffer(6)]],           // [T, 4, 128] (score_from_qk != 0)
    const device bfloat* new_block_keys [[buffer(7)]],   // [K_new, 128] (score_from_qk != 0)
    const device int* row_new_uid [[buffer(8)]],         // [T, max_extra] (score_from_qk != 0)
    device int* out_selected [[buffer(9)]],              // [T, topk]
    device uint* out_ancestors [[buffer(10)]],           // [T]
    constant MergeSparseTreeTopkParams& p [[buffer(11)]],
    threadgroup uint* tg_buf [[threadgroup(0)]],         // [2 * topk]: scores_f32 + meta_u32
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= p.total_rows) {
    return;
  }
  const uint topk = p.topk;
  const uint max_extra = p.max_extra;
  const bool prefer_latest = (p.prefer_latest_on_tie != 0u);

  threadgroup float tg_cand_scores[32];
  threadgroup uint tg_cand_bmasks[32];
  threadgroup uchar tg_cand_valid[32];
  threadgroup uint tg_any_work[1];
  threadgroup float tg_sg_min[8];
  threadgroup uint tg_sg_rank[8];
  threadgroup uint tg_sg_idx[8];
  threadgroup atomic_uint tg_survived_mask;

  if (sg == 0u) {
    bool e_active = false;
    if (lane < max_extra) {
      const uint c_off = r * max_extra + lane;
      const bool valid = (p.valid_is_u8 != 0u)
          ? (row_new_valid[c_off] != 0u)
          : (reinterpret_cast<const device int*>(row_new_valid)[c_off] != 0);
      const uint bmask = bmasks_new[c_off];
      tg_cand_valid[lane] = valid ? 1u : 0u;
      tg_cand_bmasks[lane] = bmask;
      if (p.score_from_qk == 0u) {
        tg_cand_scores[lane] = scores_new[c_off];
      }
      e_active = valid || (bmask != 0u);
    }
    const bool any_work = simd_any(e_active);
    if (lane == 0u) {
      tg_any_work[0] = any_work ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device int* sel_row = sel_old + ulong(r) * ulong(topk);
  device int* out_row = out_selected + ulong(r) * ulong(topk);

  // Fast path: dense row or sparse row with zero new blocks & zero clear masks.
  if (tg_any_work[0] == 0u) {
    for (uint k = tid; k < topk; k += 256u) {
      out_row[k] = sel_row[k];
    }
    if (tid == 0u) {
      out_ancestors[r] = init_ancestors[r];
    }
    return;
  }

  // Optional fused BF16 dot-product + ReLU + scale for newly completed blocks.
  if (p.score_from_qk != 0u) {
    const device bfloat* qbase = iq_rot + ulong(r) * ulong(kIdxHeads * kIdxDim);
    const float4 q0 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 0u * kIdxDim + lane * 4u));
    const float4 q1 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 1u * kIdxDim + lane * 4u));
    const float4 q2 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 2u * kIdxDim + lane * 4u));
    const float4 q3 = float4(*reinterpret_cast<const device bfloat4*>(qbase + 3u * kIdxDim + lane * 4u));
    for (uint e = sg; e < max_extra; e += 8u) {
      if (tg_cand_valid[e] != 0u) {
        const int uid = row_new_uid[r * max_extra + e];
        float score = 0.0f;
        if (uid >= 0 && uint(uid) < p.k_new) {
          const device bfloat* kptr = new_block_keys + ulong(uid) * ulong(kIdxDim);
          const float4 kf = float4(*reinterpret_cast<const device bfloat4*>(kptr + lane * 4u));
          const float d0 = simd_sum(dot(q0, kf));
          const float d1 = simd_sum(dot(q1, kf));
          const float d2 = simd_sum(dot(q2, kf));
          const float d3 = simd_sum(dot(q3, kf));
          score = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * p.idx_scale;
        }
        if (lane == 0u) {
          tg_cand_scores[e] = score;
        }
      } else if (lane == 0u) {
        tg_cand_scores[e] = -1.0f;
      }
    }
  }

  // Load old scores into dynamic TG buffer and initialize meta = (rank << 8) | (origin + 1).
  threadgroup float* tg_scores = reinterpret_cast<threadgroup float*>(tg_buf);
  threadgroup uint* tg_meta = tg_buf + topk;
  const device float* scores_row = scores_old + ulong(r) * ulong(topk);
  for (uint k = tid; k < topk; k += 256u) {
    tg_scores[k] = scores_row[k];
    tg_meta[k] = (k << 8u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact sequential replacement over e = 0..max_extra-1.
  for (uint e = 0u; e < max_extra; ++e) {
    if (tg_cand_valid[e] == 0u) {
      continue;
    }
    const float cand_s = tg_cand_scores[e];
    if (isnan(cand_s)) {
      continue;
    }

    bool local_has_nan = false;
    float local_min = INFINITY;
    uint local_rank = 0u;
    uint local_idx = 0xFFFFFFFFu;
    for (uint k = tid; k < topk; k += 256u) {
      const float s = tg_scores[k];
      if (isnan(s)) {
        local_has_nan = true;
      } else {
        const uint rk = tg_meta[k] >> 8u;
        if (local_idx == 0xFFFFFFFFu || s < local_min) {
          local_min = s;
          local_rank = rk;
          local_idx = k;
        } else if (s == local_min) {
          const bool pick_k = prefer_latest
              ? (rk < local_rank || (rk == local_rank && k < local_idx))
              : (rk > local_rank || (rk == local_rank && k < local_idx));
          if (pick_k) {
            local_rank = rk;
            local_idx = k;
          }
        }
      }
    }

    const bool sg_nan = simd_any(local_has_nan);
#pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
      const float o_min = simd_shuffle_xor(local_min, ushort(off));
      const uint o_rank = simd_shuffle_xor(local_rank, ushort(off));
      const uint o_idx = simd_shuffle_xor(local_idx, ushort(off));
      if (o_idx != 0xFFFFFFFFu) {
        if (local_idx == 0xFFFFFFFFu || o_min < local_min) {
          local_min = o_min;
          local_rank = o_rank;
          local_idx = o_idx;
        } else if (o_min == local_min) {
          const bool pick_o = prefer_latest
              ? (o_rank < local_rank || (o_rank == local_rank && o_idx < local_idx))
              : (o_rank > local_rank || (o_rank == local_rank && o_idx < local_idx));
          if (pick_o) {
            local_rank = o_rank;
            local_idx = o_idx;
          }
        }
      }
    }

    if (lane == 0u) {
      tg_sg_min[sg] = sg_nan ? NAN : local_min;
      tg_sg_rank[sg] = local_rank;
      tg_sg_idx[sg] = local_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      bool any_nan = false;
      float best_min = INFINITY;
      uint best_rank = 0u;
      uint best_idx = 0xFFFFFFFFu;
      for (uint g = 0u; g < 8u; ++g) {
        const float gm = tg_sg_min[g];
        if (isnan(gm)) {
          any_nan = true;
          break;
        }
        const uint gi = tg_sg_idx[g];
        if (gi == 0xFFFFFFFFu) {
          continue;
        }
        const uint gr = tg_sg_rank[g];
        if (best_idx == 0xFFFFFFFFu || gm < best_min) {
          best_min = gm;
          best_rank = gr;
          best_idx = gi;
        } else if (gm == best_min) {
          const bool pick_g = prefer_latest
              ? (gr < best_rank || (gr == best_rank && gi < best_idx))
              : (gr > best_rank || (gr == best_rank && gi < best_idx));
          if (pick_g) {
            best_rank = gr;
            best_idx = gi;
          }
        }
      }
      if (!any_nan && best_idx != 0xFFFFFFFFu) {
        const bool beats = prefer_latest ? (cand_s >= best_min) : (cand_s > best_min);
        if (beats) {
          tg_scores[best_idx] = cand_s;
          tg_meta[best_idx] = ((topk + e) << 8u) | (e + 1u);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write final_selected (-1 where evicted) and collect surviving new-block mask.
  if (tid == 0u) {
    atomic_store_explicit(&tg_survived_mask, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_survived = 0u;
  for (uint k = tid; k < topk; k += 256u) {
    const uint orig_plus1 = tg_meta[k] & 0xFFu;
    if (orig_plus1 == 0u) {
      out_row[k] = sel_row[k];
    } else {
      out_row[k] = -1;
      local_survived |= (1u << (orig_plus1 - 1u));
    }
  }
  const uint sg_survived = simd_or(local_survived);
  if (lane == 0u && sg_survived != 0u) {
    atomic_fetch_or_explicit(&tg_survived_mask, sg_survived, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint survived = atomic_load_explicit(&tg_survived_mask, memory_order_relaxed);
    uint eff_anc = init_ancestors[r];
    for (uint e = 0u; e < max_extra; ++e) {
      if (((survived >> e) & 1u) == 0u) {
        eff_anc -= tg_cand_bmasks[e];
      }
    }
    out_ancestors[r] = eff_anc;
  }
}
