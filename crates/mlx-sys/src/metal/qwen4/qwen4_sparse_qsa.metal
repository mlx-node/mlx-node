// AOT Metal 4 MPP Sparse QSA Prefill kernels for Qwen3.8-Flash-Next (`qwen4_exp`).
// Compiled into `paged_attn.metallib` with `-std=metal4.0 -O3 -fno-fast-math` (0 JIT).
//
// Kernels:
//   1. `qwen4_qsa_qkv_prep_and_store`:
//      Fuses q_norm + k_norm + partial RoPE (cos/sin) + Q staging
//      `[2, T_pad, 12, 256]` + token-major paged Int8/BF16 KV write BEFORE attention.
//   2. `qwen4_sparse_block_lists`:
//      16 KiB TG slab bitmap (`tg_mask[4096]` = 16,384 blocks / 65,536 tokens per slab)
//      supporting arbitrary context lengths -> ascending 8-row union + tail block parity.
//   3. `qwen4_sparse_attn_q8_split_kv2_g12_d256` &
//      `qwen4_sparse_attn_bf16_split_kv2_g12_d256`:
//      MPP `matmul2d` (Apple7+): M = 96 (8 rows x 12 GQA heads), D = 256,
//      N = 32 (Int8, 8 blocks, 27.4 KiB TG) / N = 16 (BF16, 4 blocks, 18.2 KiB TG).
//      Supports both sparse (`block_stride > 0`) and dense paged (`block_stride == 0`),
//      with direct-store + fused `sigmoid(gate)` fast path when `split_count == 1`.
//   4. `qwen4_sparse_attn_reduce_kv2_g12_d256`:
//      Online-softmax split reduction + fused `sigmoid(gate)` when `split_count > 1`.
//   5. `qwen4_sparse_attn_q8_simd_kv2_g12_d256` &
//      `qwen4_sparse_attn_bf16_simd_kv2_g12_d256`:
//      Non-NAX / non-Apple7 pure-SIMD fallback reading the exact same staged Q,
//      block lists, and paged KV pools with fused `sigmoid(gate)`.
//   6. `qwen4_qsa_qkv_prep_and_store_indexed`:
//      Decode & verify-tree fused Q/K RMSNorm + 1D/mRoPE + head-major Q output
//      `[1, num_q_heads, M, D]` + slot-indexed token-major Int8/BF16 paged KV store.
//   7. `qwen4_block_indexer_q_prep`:
//      Fused indexer Q RMSNorm + 1D/mRoPE -> `[M, n_ih, id]` BF16.
//   8. `qwen4_block_indexer_k_pool_store`:
//      Fused 4-row F32 mean -> BF16 -> RMSNorm -> 1D/mRoPE -> `[N_blocks, id]`
//      and/or in-place paged index plane store.

#include "qwen4_sparse_qsa_abi.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Shared ABI for Wave-3 Stage 1C decode/tree QKV prep & block-indexer kernels
// (identical layouts verified via static_assert in mlx_qwen4_prefill_ops.cpp).
struct Qwen4QsaQkvPrepIndexedParams {
  uint32_t rows;            // M
  uint32_t num_q_heads;     // e.g. 24
  uint32_t num_kv_heads;    // e.g. 2
  uint32_t head_dim;        // e.g. 256 or 128 (multiple of 32, <= 256)
  uint32_t page_size;       // e.g. 32
  uint32_t rope_dims;       // e.g. 64 (even, <= head_dim)
  uint32_t is_int8;         // 1 = Int8 KV pool, 0 = BF16 KV pool
  uint32_t has_cos_sin;     // 1 = read cos_tbl/sin_tbl, 0 = 1D RoPE via positions + inv_freq
  uint32_t slot_is_i64;     // 1 = slot_mapping is int64_t, 0 = int32_t
  uint32_t q_norm_is_bf16;  // 1 = q_norm_w is bfloat, 0 = float
  uint32_t k_norm_is_bf16;  // 1 = k_norm_w is bfloat, 0 = float
  uint32_t pool_blocks;     // k_pool.shape(0) bounds guard
  uint32_t qg_stride;       // row stride of qg in elements (= num_q_heads * 2 * head_dim)
  float eps;                // rms_norm_eps
  float weight_offset;      // 0.0f (GGUF) or 1.0f (HF centered)
  uint32_t pad0;
  float inv_freq_hi[128];   // double-float high part of 1.0 / theta^(2*j/rope_dims)
  float inv_freq_lo[128];   // double-float low part
};
static_assert(sizeof(Qwen4QsaQkvPrepIndexedParams) == 1088, "Qwen4QsaQkvPrepIndexedParams ABI");

struct Qwen4BlockIndexerQPrepParams {
  uint32_t rows;            // M
  uint32_t num_heads;       // n_ih (e.g. 4)
  uint32_t head_dim;        // id (e.g. 128; multiple of 32, <= 256)
  uint32_t rope_dims;       // e.g. 64 (even, <= head_dim)
  uint32_t has_cos_sin;     // 1 = read cos_tbl/sin_tbl, 0 = 1D RoPE
  uint32_t has_positions;   // 1 = read positions[t], 0 = base_pos + int(t)
  uint32_t norm_w_is_bf16;  // 1 = q_norm_w is bfloat, 0 = float
  int32_t base_pos;         // used when has_cos_sin == 0 && has_positions == 0
  float eps;                // rms_norm_eps
  float weight_offset;      // 0.0f (GGUF) or 1.0f (HF centered)
  uint32_t pad[2];
  float inv_freq_hi[128];
  float inv_freq_lo[128];
};
static_assert(sizeof(Qwen4BlockIndexerQPrepParams) == 1072, "Qwen4BlockIndexerQPrepParams ABI");

struct Qwen4BlockIndexerKPoolParams {
  uint32_t num_blocks;          // N_blocks
  uint32_t k_in_rows;           // rows in k_rows buffer (bounds guard)
  uint32_t ratio;               // compress ratio (e.g. 4; 1..=16)
  uint32_t head_dim;            // id (e.g. 128; multiple of 32, <= 256)
  uint32_t rope_dims;           // e.g. 64 (even, <= head_dim)
  uint32_t has_row_indices;     // 1 = gather via row_indices[b*ratio + r], 0 = contiguous b*ratio + r
  uint32_t has_cos_sin;         // 1 = read cos_tbl/sin_tbl, 0 = 1D RoPE
  uint32_t has_positions;       // 1 = read block_start_pos[b], 0 = base_pos + int(b * ratio)
  uint32_t norm_w_is_bf16;      // 1 = k_norm_w is bfloat, 0 = float
  uint32_t write_out_keys;      // 1 = write out_keys[b, d]
  uint32_t write_plane;         // 1 = write index_plane[block_slots[b], d]
  uint32_t slot_is_i64;         // 1 = block_slots is int64_t, 0 = int32_t
  uint32_t plane_capacity_rows; // plane.size() / head_dim bounds guard
  int32_t base_pos;             // start token position when has_positions == 0 && has_cos_sin == 0
  float eps;                    // rms_norm_eps
  float weight_offset;          // 0.0f (GGUF) or 1.0f (HF centered)
  float inv_freq_hi[128];
  float inv_freq_lo[128];
};
static_assert(sizeof(Qwen4BlockIndexerKPoolParams) == 1088, "Qwen4BlockIndexerKPoolParams ABI");

namespace {

constant constexpr uint kSparseNoEntry = 0xffffffffu;
constant constexpr uint kSparseBlockTokens = 4u;
constant constexpr uint kSparsePageTokens = 32u;
constant constexpr uint kSparsePageBlocks = kSparsePageTokens / kSparseBlockTokens; // 8
constant constexpr uint kSparseTileRows = 8u;
constant constexpr uint kSparseKvHeads = 2u;
constant constexpr uint kSparseGroup = 12u;
constant constexpr uint kSparseM = kSparseTileRows * kSparseGroup; // 96
constant constexpr uint kSparseHeadDim = 256u;
constant constexpr uint kSparseMaxSplits = 32u;
constant constexpr uint kSparseSlabBlocks = 16384u;
constant constexpr uint kSparseSlabWords = kSparseSlabBlocks / 4u; // 4096 (16 KiB)

// Bit-exact match for MLX's `unary_ops.h::Sigmoid` on `bfloat16_t`.
inline bfloat qwen4_qsa_sigmoid_bf16(bfloat x) {
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  const bfloat ax = bfloat(abs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}

// Partition `count` list entries across `split_count` splits in whole 8-block
// units (1 Int8 step / 2 BF16 steps). Shared by split & reduce kernels.
inline uint qwen4_sparse_per_split(uint count, uint split_count) {
  if (count == 0u || split_count <= 1u) {
    return count;
  }
  const uint raw = (count + split_count - 1u) / split_count;
  return ((raw + 7u) / 8u) * 8u;
}

inline uint qwen4_sparse_written_splits(uint count, uint split_count) {
  if (count == 0u) {
    return 0u;
  }
  if (split_count <= 1u) {
    return 1u;
  }
  const uint per = qwen4_sparse_per_split(count, split_count);
  return (count + per - 1u) / per;
}

inline uint qwen4_sparse_tile_count(
    device const uint* counts,
    constant Qwen4SparseAttnParams& p,
    uint tile,
    uint tile_row0,
    uint active_rows) {
  const uint tile_history =
      min(p.total_blocks, (p.base + tile_row0 + active_rows + 3u) / 4u);
  return (p.block_stride == 0u) ? tile_history : min(counts[tile], p.block_stride);
}

template <typename CacheElement>
struct Qwen4SparseStep {
  static constexpr constant uint Blocks = is_same<CacheElement, int8_t>::value ? 8u : 4u;
  static constexpr constant uint Tokens = Blocks * kSparseBlockTokens; // 32 or 16
};

template <typename CacheElement>
struct Qwen4SparseScratch {
  static constexpr constant uint Blocks = Qwen4SparseStep<CacheElement>::Blocks;
  static constexpr constant uint Tokens = Qwen4SparseStep<CacheElement>::Tokens;
  uint entries[Blocks];
  uint pages[Blocks];
  alignas(16) CacheElement stage[Tokens * kSparseHeadDim];
  alignas(16) float key_scales[Tokens];
  alignas(16) float value_scales[Tokens];
  alignas(16) float scores[kSparseM * Tokens];
  alignas(16) bfloat probabilities[kSparseM * Tokens];
  float row_max[kSparseM];
  float row_sum[kSparseM];
  float previous_scale[kSparseM];
  atomic_uint rescale;
};

template <typename CacheElement, uint Tokens>
inline void qwen4_sparse_gather_kv(
    threadgroup CacheElement* stage,
    threadgroup const uint* entries,
    threadgroup const uint* pages,
    device const CacheElement* pool,
    uint kv_head,
    uint page_size,
    uint thread_index) {
  constexpr uint D = kSparseHeadDim;
  constexpr uint RowChunks = D * sizeof(CacheElement) / 16u;
  for (uint chunk = thread_index; chunk < Tokens * RowChunks; chunk += 256u) {
    const uint token = chunk / RowChunks;
    const uint slot = token / kSparseBlockTokens;
    uint4 data = uint4(0u);
    const uint entry = entries[slot];
    if (entry != kSparseNoEntry) {
      const uint block = entry >> 8u;
      const uint page_token =
          (block % kSparsePageBlocks) * kSparseBlockTokens + (token % kSparseBlockTokens);
      const ulong row_idx =
          (ulong(pages[slot]) * ulong(kSparseKvHeads) + ulong(kv_head)) * ulong(page_size) +
          ulong(page_token);
      device const CacheElement* src = pool + row_idx * ulong(D);
      data = reinterpret_cast<device const uint4*>(src)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4*>(stage + token * D)[chunk % RowChunks] = data;
  }
}

template <uint Tokens, bool Quantized>
inline void qwen4_sparse_softmax_lane(
    threadgroup const float* scores,
    threadgroup bfloat* probabilities,
    threadgroup float* row_max,
    threadgroup float* row_sum,
    threadgroup float* previous_scale,
    threadgroup atomic_uint* rescale,
    threadgroup const float* key_scales,
    threadgroup const float* value_scales,
    threadgroup const uint* entries,
    uint first_position,
    uint active_rows,
    float attn_scale,
    uint lane_index) {
  constexpr uint TokensPerLane = 8u;
  constexpr uint LanesPerRow = Tokens / TokensPerLane; // 4 (Int8) or 2 (BF16)
  static_assert(LanesPerRow == 2u || LanesPerRow == 4u, "2 or 4 lanes per row");

  const uint fused_row = lane_index / LanesPerRow;
  const uint column = (lane_index % LanesPerRow) * TokensPerLane;
  const uint local_row = min(fused_row / kSparseGroup, active_rows - 1u);
  const uint causal_end = first_position + local_row + 1u;

  uint allowed = 0u;
  #pragma unroll
  for (uint slot = 0u; slot < 2u; ++slot) {
    const uint entry = entries[column / kSparseBlockTokens + slot];
    if (entry == kSparseNoEntry || !((entry >> local_row) & 1u)) {
      continue;
    }
    const uint first = (entry >> 8u) * kSparseBlockTokens;
    #pragma unroll
    for (uint t = 0u; t < kSparseBlockTokens; ++t) {
      if (first + t < causal_end) {
        allowed |= 1u << (slot * kSparseBlockTokens + t);
      }
    }
  }

  float score[TokensPerLane];
  #pragma unroll
  for (uint j = 0u; j < TokensPerLane; ++j) {
    float val = scores[fused_row * Tokens + column + j];
    if constexpr (Quantized) {
      val *= key_scales[column + j];
    }
    score[j] = ((allowed >> j) & 1u) ? (val * attn_scale) : -INFINITY;
  }

  float local_max = -INFINITY;
  #pragma unroll
  for (uint j = 0u; j < TokensPerLane; ++j) {
    local_max = max(local_max, score[j]);
  }
  local_max = max(local_max, simd_shuffle_xor(local_max, ushort(1)));
  if constexpr (LanesPerRow == 4u) {
    local_max = max(local_max, simd_shuffle_xor(local_max, ushort(2)));
  }

  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);

  float probability[TokensPerLane];
  float local_sum = 0.0f;
  #pragma unroll
  for (uint j = 0u; j < TokensPerLane; ++j) {
    probability[j] = ((allowed >> j) & 1u)
        ? metal::exp2((score[j] - next_max) * M_LOG2E_F)
        : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, ushort(1));
  if constexpr (LanesPerRow == 4u) {
    local_sum += simd_shuffle_xor(local_sum, ushort(2));
  }

  if (column == 0u) {
    // Guard `previous_max == -INFINITY` (first step with an allowed token after
    // empty earlier steps) so `(-INFINITY - next_max)` never feeds `exp2` and
    // leaves `running`/`row_sum` (both 0.0f) untouched without spurious rescale.
    const float sc =
        (next_max == -INFINITY || previous_max == -INFINITY || next_max == previous_max)
            ? 1.0f
            : metal::exp2((previous_max - next_max) * M_LOG2E_F);
    previous_scale[fused_row] = sc;
    row_sum[fused_row] = row_sum[fused_row] * sc + local_sum;
    row_max[fused_row] = next_max;
    if (sc != 1.0f) {
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
    }
  }

  #pragma unroll
  for (uint j = 0u; j < TokensPerLane; ++j) {
    float weighted = probability[j];
    if constexpr (Quantized) {
      weighted = ((allowed >> j) & 1u) ? (weighted * value_scales[column + j]) : 0.0f;
    }
    probabilities[fused_row * Tokens + column + j] = bfloat(weighted);
  }
}

template <typename CacheElement>
inline void qwen4_sparse_attn_split_impl(
    device bfloat* q_staged,
    device const CacheElement* k_pool,
    device const CacheElement* v_pool,
    device const float* k_scales,
    device const float* v_scales,
    device const int* block_table,
    device const uint* entries_buf,
    device const uint* counts_buf,
    device const bfloat* qg,
    device bfloat* out,
    device float* partials,
    device float* statistics,
    constant Qwen4SparseAttnParams& p,
    threadgroup Qwen4SparseScratch<CacheElement>& scratch,
    uint3 group,
    uint thread_index) {
  constexpr ushort M = kSparseM;
  constexpr ushort N = Qwen4SparseStep<CacheElement>::Tokens;
  constexpr uint Blocks = Qwen4SparseStep<CacheElement>::Blocks;
  constexpr ushort D = kSparseHeadDim;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr uint AllRows = (1u << kSparseTileRows) - 1u;

  const uint kv_head = group.x;
  const uint tile = group.y;
  const uint split = group.z;
  if (kv_head >= p.kv_heads || tile >= p.total_tiles || split >= p.split_count) {
    return;
  }

  const uint tile_row0 = tile * kSparseTileRows;
  if (tile_row0 >= p.rows) {
    return;
  }
  const uint active_rows = min(kSparseTileRows, p.rows - tile_row0);
  const uint first_position = p.base + tile_row0;
  const uint tile_history =
      min(p.total_blocks, (first_position + active_rows + 3u) / 4u);
  const uint count = qwen4_sparse_tile_count(counts_buf, p, tile, tile_row0, active_rows);

  const uint per_split = qwen4_sparse_per_split(count, p.split_count);
  const uint begin = split * per_split;
  if (p.split_count > 1u && begin >= count) {
    return;
  }
  const uint end = min(count, begin + per_split);

  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device bfloat* tile_queries = q_staged +
      (ulong(kv_head) * ulong(p.chunk_stride) + ulong(tile_row0)) *
          ulong(kSparseGroup) * ulong(D);
  device const uint* list =
      (p.block_stride > 0u) ? (entries_buf + ulong(tile) * ulong(p.block_stride)) : nullptr;

  auto qt = tensor(tile_queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup CacheElement, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);

  constexpr auto qk_desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;

  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full = (uint(running.get_capacity()) * 256u) == (uint(M) * uint(D));
  #pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index)) {
      running[index] = 0.0f;
    }
  }

  for (uint step = begin; step < end; step += Blocks) {
    if (thread_index < Blocks) {
      const uint idx = step + thread_index;
      uint entry = kSparseNoEntry;
      if (idx < end) {
        entry = list ? list[idx] : ((idx << 8u) | AllRows);
      }
      uint phys_page = 0u;
      if (entry != kSparseNoEntry) {
        const uint block = entry >> 8u;
        const uint page_idx = block / kSparsePageBlocks;
        if (block >= tile_history || page_idx >= p.max_pages) {
          entry = kSparseNoEntry;
        } else {
          const int pp = block_table[page_idx];
          if (pp < 0 || uint(pp) >= p.pool_blocks) {
            entry = kSparseNoEntry;
          } else {
            phys_page = uint(pp);
          }
        }
      }
      scratch.entries[thread_index] = entry;
      scratch.pages[thread_index] = phys_page;
    }
    if (thread_index == 0u) {
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qwen4_sparse_gather_kv<CacheElement, N>(
        scratch.stage, scratch.entries, scratch.pages, k_pool, kv_head, p.page_size, thread_index);
    if constexpr (Quantized) {
      if (thread_index < N) {
        const uint slot_idx = thread_index / kSparseBlockTokens;
        const uint entry = scratch.entries[slot_idx];
        float ks = 0.0f;
        float vs = 0.0f;
        if (entry != kSparseNoEntry) {
          const uint block = entry >> 8u;
          const uint page_token =
              (block % kSparsePageBlocks) * kSparseBlockTokens +
              (thread_index % kSparseBlockTokens);
          const ulong sc_idx =
              (ulong(scratch.pages[slot_idx]) * ulong(kSparseKvHeads) + ulong(kv_head)) *
                  ulong(p.page_size) +
              ulong(page_token);
          ks = k_scales[sc_idx];
          vs = v_scales[sc_idx];
        }
        scratch.key_scales[thread_index] = ks;
        scratch.value_scales[thread_index] = vs;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap V gather into `scratch.stage` with softmax over `scratch.scores`.
    qwen4_sparse_gather_kv<CacheElement, N>(
        scratch.stage, scratch.entries, scratch.pages, v_pool, kv_head, p.page_size, thread_index);
    for (uint sm_lane = thread_index; sm_lane < uint(M) * uint(N) / 8u; sm_lane += 256u) {
      qwen4_sparse_softmax_lane<N, Quantized>(
          scratch.scores, scratch.probabilities, scratch.row_max, scratch.row_sum,
          scratch.previous_scale, &scratch.rescale, scratch.key_scales,
          scratch.value_scales, scratch.entries, first_position, active_rows,
          p.scale, sm_lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed) != 0u) {
      #pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index)) {
          continue;
        }
        auto coords = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[uint(coords[1])];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Direct-store fast path when `split_count == 1`: zero partials/reduce!
  if (p.split_count == 1u) {
    const uint query_heads = p.kv_heads * kSparseGroup;
    const bool has_gate = (p.has_gate != 0u);
    #pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index)) {
        continue;
      }
      auto coords = running.get_multidimensional_index(index);
      const uint d = uint(coords[0]);
      const uint fused_row = uint(coords[1]);
      const uint local_row = fused_row / kSparseGroup;
      if (local_row >= active_rows) {
        continue;
      }
      const float denom = scratch.row_sum[fused_row];
      bfloat out_val = bfloat(denom > 0.0f ? (running[index] / denom) : 0.0f);
      const uint row = tile_row0 + local_row;
      const uint q_head = kv_head * kSparseGroup + (fused_row % kSparseGroup);
      if (has_gate) {
        const ulong gate_idx = ulong(row) * ulong(p.gate_stride) +
            ulong(q_head) * 512ul + 256ul + ulong(d);
        const bfloat g_sig = qwen4_qsa_sigmoid_bf16(qg[gate_idx]);
        out_val = bfloat(float(out_val) * float(g_sig));
      }
      out[(ulong(row) * ulong(query_heads) + ulong(q_head)) * ulong(D) + ulong(d)] = out_val;
    }
    return;
  }

  const ulong head_slot =
      (ulong(kv_head) * ulong(p.total_tiles) + ulong(tile)) * ulong(p.split_count);
  const ulong slot = head_slot + ulong(split);
  auto target = tensor(
      partials + slot * ulong(M) * ulong(D),
      dextents<int, 2>{D, M},
      array<int, 2>{1, D});
  running.store(target.template slice<D, M>(0, 0));
  if (thread_index < M) {
    statistics[(slot * ulong(M) + ulong(thread_index)) * 2ul] =
        scratch.row_max[thread_index];
    statistics[(slot * ulong(M) + ulong(thread_index)) * 2ul + 1ul] =
        scratch.row_sum[thread_index];
  }
}

template <typename CacheElement>
inline void qwen4_sparse_attn_simd_impl(
    device const bfloat* q_staged,
    device const CacheElement* k_pool,
    device const CacheElement* v_pool,
    device const float* k_scales,
    device const float* v_scales,
    device const int* block_table,
    device const uint* entries_buf,
    device const uint* counts_buf,
    device const bfloat* qg,
    device bfloat* out,
    constant Qwen4SparseAttnParams& p,
    threadgroup float* tg_max,
    threadgroup float* tg_sum,
    threadgroup float (*tg_o)[kSparseHeadDim],
    uint2 group,
    uint sg,
    uint lane) {
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr uint D = kSparseHeadDim;
  constexpr uint PerLane = D / 32u; // 8

  const uint q_head = group.x;
  const uint row = group.y;
  const uint query_heads = p.kv_heads * kSparseGroup;
  if (q_head >= query_heads || row >= p.rows) {
    return;
  }
  const uint kv_head = q_head / kSparseGroup;
  const uint g_idx = q_head % kSparseGroup;
  const uint tile = row / kSparseTileRows;
  const uint local_row = row % kSparseTileRows;
  const uint tile_row0 = tile * kSparseTileRows;
  const uint active_rows = min(kSparseTileRows, p.rows - tile_row0);
  const uint causal_end = p.base + row + 1u;
  const uint count = qwen4_sparse_tile_count(counts_buf, p, tile, tile_row0, active_rows);

  device const bfloat* q_ptr = q_staged +
      ((ulong(kv_head) * ulong(p.chunk_stride) + ulong(row)) * ulong(kSparseGroup) +
       ulong(g_idx)) * ulong(D) + ulong(lane * PerLane);
  float q_reg[PerLane];
  #pragma unroll
  for (uint i = 0u; i < PerLane; ++i) {
    q_reg[i] = float(q_ptr[i]) * p.scale;
  }

  float o_reg[PerLane] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float max_s = -INFINITY;
  float sum_s = 0.0f;

  device const uint* list =
      (p.block_stride > 0u) ? (entries_buf + ulong(tile) * ulong(p.block_stride)) : nullptr;

  for (uint idx = sg; idx < count; idx += 8u) {
    const uint entry = list ? list[idx] : ((idx << 8u) | 0xFFu);
    if (!((entry >> local_row) & 1u)) {
      continue;
    }
    const uint block = entry >> 8u;
    const uint page_idx = block / kSparsePageBlocks;
    if (page_idx >= p.max_pages) {
      continue;
    }
    const int pp = block_table[page_idx];
    if (pp < 0 || uint(pp) >= p.pool_blocks) {
      continue;
    }
    const uint phys_page = uint(pp);
    const uint tok0 = block * kSparseBlockTokens;
    const uint page_tok0 = (block % kSparsePageBlocks) * kSparseBlockTokens;
    for (uint off = 0u; off < kSparseBlockTokens; ++off) {
      if (tok0 + off >= causal_end) {
        break;
      }
      const ulong sc_idx =
          (ulong(phys_page) * ulong(kSparseKvHeads) + ulong(kv_head)) * ulong(p.page_size) +
          ulong(page_tok0 + off);
      const ulong kv_off = sc_idx * ulong(D) + ulong(lane * PerLane);
      float dot = 0.0f;
      float v_reg[PerLane];
      if constexpr (Quantized) {
        const float ks = k_scales[sc_idx];
        const float vs = v_scales[sc_idx];
        #pragma unroll
        for (uint i = 0u; i < PerLane; ++i) {
          const float kv = float(bfloat(float(k_pool[kv_off + ulong(i)]) * ks));
          v_reg[i] = float(bfloat(float(v_pool[kv_off + ulong(i)]) * vs));
          dot += q_reg[i] * kv;
        }
      } else {
        #pragma unroll
        for (uint i = 0u; i < PerLane; ++i) {
          const float kv = float(k_pool[kv_off + ulong(i)]);
          v_reg[i] = float(v_pool[kv_off + ulong(i)]);
          dot += q_reg[i] * kv;
        }
      }
      const float score = simd_sum(dot);
      const float new_max = max(max_s, score);
      const float factor = (max_s == -INFINITY)
          ? 0.0f
          : ((new_max == max_s) ? 1.0f : metal::exp2((max_s - new_max) * M_LOG2E_F));
      const float prob = (new_max == -INFINITY)
          ? 0.0f
          : metal::exp2((score - new_max) * M_LOG2E_F);
      max_s = new_max;
      sum_s = sum_s * factor + prob;
      #pragma unroll
      for (uint i = 0u; i < PerLane; ++i) {
        o_reg[i] = o_reg[i] * factor + prob * v_reg[i];
      }
    }
  }

  if (lane == 0u) {
    tg_max[sg] = max_s;
    tg_sum[sg] = sum_s;
  }
  #pragma unroll
  for (uint i = 0u; i < PerLane; ++i) {
    tg_o[sg][lane * PerLane + i] = o_reg[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint d = sg * 32u + lane;
  float global_max = -INFINITY;
  #pragma unroll
  for (uint s = 0u; s < 8u; ++s) {
    global_max = max(global_max, tg_max[s]);
  }
  float num = 0.0f;
  float den = 0.0f;
  #pragma unroll
  for (uint s = 0u; s < 8u; ++s) {
    if (tg_max[s] == -INFINITY || global_max == -INFINITY || tg_sum[s] <= 0.0f) {
      continue;
    }
    const float w = (tg_max[s] == global_max)
        ? 1.0f
        : metal::exp2((tg_max[s] - global_max) * M_LOG2E_F);
    num += w * tg_o[s][d];
    den += w * tg_sum[s];
  }
  bfloat out_val = bfloat(den > 0.0f ? (num / den) : 0.0f);
  if (p.has_gate != 0u) {
    const ulong gate_idx = ulong(row) * ulong(p.gate_stride) +
        ulong(q_head) * 512ul + 256ul + ulong(d);
    const bfloat g_sig = qwen4_qsa_sigmoid_bf16(qg[gate_idx]);
    out_val = bfloat(float(out_val) * float(g_sig));
  }
  out[(ulong(row) * ulong(query_heads) + ulong(q_head)) * ulong(D) + ulong(d)] = out_val;
}

inline float qwen4_qsa_load_weight(
    const device uchar* w_raw,
    uint idx,
    uint is_bf16) {
  return (is_bf16 != 0u)
      ? float(reinterpret_cast<const device bfloat*>(w_raw)[idx])
      : reinterpret_cast<const device float*>(w_raw)[idx];
}

// Bit-exact match for `mlx_qwen4_norm` + split-half BF16 RoPE + `kv_int8_store`
// under `-O3 -fno-fast-math` (safe-math division, sqrt, trig, and no contraction/reassociation).
inline bfloat qwen4_qsa_rmsnorm_bf16(
    float val,
    const device uchar* norm_w_raw,
    uint norm_w_is_bf16,
    float eps,
    float weight_offset,
    uint head_dim,
    threadgroup float* sg_buf,
    uint d,
    uint lane,
    uint sg) {
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  const uint num_sgs = head_dim >> 5u;
  const float sq = simd_sum(val * val);
  if (lane == 0u) {
    sg_buf[sg] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float s = simd_sum(lane < num_sgs ? sg_buf[lane] : 0.0f);
    if (lane == 0u) {
      sg_buf[0] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float denom =
      metal::precise::sqrt(metal::precise::divide(sg_buf[0], float(head_dim)) + eps);
  const float w =
      qwen4_qsa_load_weight(norm_w_raw, d, norm_w_is_bf16) + weight_offset;
  return bfloat(metal::precise::divide(val, denom) * w);
}

inline bfloat qwen4_qsa_apply_rope_bf16(
    bfloat nval,
    threadgroup bfloat* tg_norm,
    const device bfloat* cos_tbl,
    const device bfloat* sin_tbl,
    uint has_cos_sin,
    int pos,
    const constant float* inv_freq_hi,
    const constant float* inv_freq_lo,
    uint row_idx,
    uint rope_dims,
    uint d) {
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  tg_norm[d] = nval;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d >= rope_dims) {
    return nval;
  }
  const uint half_rope = rope_dims >> 1u;
  const uint j = (d < half_rope) ? d : (d - half_rope);
  const bfloat a_v = tg_norm[j];
  const bfloat b_v = tg_norm[j + half_rope];
  bfloat c_v;
  bfloat s_v;
  if (has_cos_sin != 0u) {
    const ulong cs_idx = ulong(row_idx) * ulong(half_rope) + ulong(j);
    c_v = cos_tbl[cs_idx];
    s_v = sin_tbl[cs_idx];
  } else {
    const float p_f = float(pos);
    const float angle = metal::fma(p_f, inv_freq_hi[j], p_f * inv_freq_lo[j]);
    c_v = bfloat(metal::precise::cos(angle));
    s_v = bfloat(metal::precise::sin(angle));
  }
  return (d < half_rope) ? (a_v * c_v - b_v * s_v) : (b_v * c_v + a_v * s_v);
}

inline void qwen4_qsa_store_kv_row(
    bfloat kv_val,
    device uchar* dst_raw,
    device float* scales_dst,
    ulong scale_idx,
    uint head_dim,
    uint is_int8,
    threadgroup float* sg_buf,
    uint d,
    uint lane,
    uint sg) {
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  if (is_int8 != 0u) {
    const uint num_sgs = head_dim >> 5u;
    const float fval = float(kv_val);
    const float lmax = simd_max(abs(fval));
    if (lane == 0u) {
      sg_buf[sg] = lmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float m = simd_max(lane < num_sgs ? sg_buf[lane] : 0.0f);
      if (lane == 0u) {
        sg_buf[0] = m;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = sg_buf[0];
    const float sc = (amax == 0.0f) ? 0.0f : metal::precise::divide(amax, 127.0f);
    const int qv = (amax == 0.0f)
        ? 0
        : clamp(int(rint(metal::precise::divide(fval * 127.0f, amax))), -127, 127);
    reinterpret_cast<device int8_t*>(dst_raw)[scale_idx * ulong(head_dim) + ulong(d)] =
        int8_t(qv);
    if (d == 0u) {
      scales_dst[scale_idx] = sc;
    }
  } else {
    reinterpret_cast<device bfloat*>(dst_raw)[scale_idx * ulong(head_dim) + ulong(d)] =
        kv_val;
  }
}

} // namespace

// Kernel 1: Fused Q/K RMSNorm + partial RoPE + Q staging + Paged Int8/BF16 KV write.
// Grid: (chunk_stride, 28, 1), TG: (256, 1, 1).
//   head in 0..23  -> Q heads -> q_staged[head/12, t, head%12, d] (zeros t in rows..chunk_stride)
//   head in 24..25 -> K heads -> k_pool[phys_page, kv, page_off, d] (+ k_scales)
//   head in 26..27 -> V heads -> v_pool[phys_page, kv, page_off, d] (+ v_scales)
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_qsa_qkv_prep_and_store(
    const device bfloat* qg [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device float* q_norm_w [[buffer(3)]],
    const device float* k_norm_w [[buffer(4)]],
    const device bfloat* cos_tbl [[buffer(5)]],
    const device bfloat* sin_tbl [[buffer(6)]],
    const device int* block_table [[buffer(7)]],
    device bfloat* q_staged [[buffer(8)]],
    device uchar* k_pool_raw [[buffer(9)]],
    device uchar* v_pool_raw [[buffer(10)]],
    device float* k_scales [[buffer(11)]],
    device float* v_scales [[buffer(12)]],
    constant Qwen4QsaQkvPrepParams& p [[buffer(13)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tg_pos.x;
  const uint head = tg_pos.y;
  const uint d = tid;
  if (t >= p.chunk_stride || head >= 28u) {
    return;
  }

  // Pad rows [rows .. chunk_stride) of q_staged to 0; skip KV write for pad rows.
  if (t >= p.rows) {
    if (head < 24u) {
      const uint kv_h = head / kSparseGroup;
      const uint g_h = head % kSparseGroup;
      q_staged[((ulong(kv_h) * ulong(p.chunk_stride) + ulong(t)) * ulong(kSparseGroup) +
                ulong(g_h)) * ulong(kSparseHeadDim) + ulong(d)] = bfloat(0.0f);
    }
    return;
  }

  threadgroup float sg_buf[8];
  threadgroup bfloat tg_norm[kSparseHeadDim];

  const uint rope_dims = p.rope_dims;
  const uint half_rope = rope_dims >> 1u;

  if (head < 24u) {
    const float val =
        float(qg[ulong(t) * ulong(p.qg_stride) + ulong(head) * 512ul + ulong(d)]);
    float sq = simd_sum(val * val);
    if (lane == 0u) {
      sg_buf[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float s = simd_sum(lane < 8u ? sg_buf[lane] : 0.0f);
      if (lane == 0u) {
        sg_buf[0] = s;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(sg_buf[0] / 256.0f + p.eps);
    const bfloat nval = bfloat((val * inv) * (q_norm_w[d] + p.weight_offset));
    tg_norm[d] = nval;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat out_val = nval;
    if (d < rope_dims) {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const uint j = (d < half_rope) ? d : (d - half_rope);
      const bfloat a_v = tg_norm[j];
      const bfloat b_v = tg_norm[j + half_rope];
      const bfloat c_v = cos_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
      const bfloat s_v = sin_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
      out_val = (d < half_rope) ? (a_v * c_v - b_v * s_v) : (b_v * c_v + a_v * s_v);
    }
    const uint kv_h = head / kSparseGroup;
    const uint g_h = head % kSparseGroup;
    q_staged[((ulong(kv_h) * ulong(p.chunk_stride) + ulong(t)) * ulong(kSparseGroup) +
              ulong(g_h)) * ulong(kSparseHeadDim) + ulong(d)] = out_val;
    return;
  }

  // Paged KV store for K (head 24..25) and V (head 26..27).
  const uint pos = p.base + t;
  const uint page_idx = pos / p.page_size;
  if (page_idx >= p.max_pages) {
    return;
  }
  const int phys_page_raw = block_table[page_idx];
  if (phys_page_raw < 0 || uint(phys_page_raw) >= p.pool_blocks) {
    return;
  }
  const uint phys_page = uint(phys_page_raw);
  const uint page_off = pos % p.page_size;
  const bool is_value = (head >= 26u);
  const uint kv = is_value ? (head - 26u) : (head - 24u);
  const ulong scale_idx =
      (ulong(phys_page) * ulong(kSparseKvHeads) + ulong(kv)) * ulong(p.page_size) +
      ulong(page_off);

  bfloat kv_val;
  if (!is_value) {
    const float val = float(k_in[ulong(t) * 512ul + ulong(kv) * 256ul + ulong(d)]);
    float sq = simd_sum(val * val);
    if (lane == 0u) {
      sg_buf[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float s = simd_sum(lane < 8u ? sg_buf[lane] : 0.0f);
      if (lane == 0u) {
        sg_buf[0] = s;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(sg_buf[0] / 256.0f + p.eps);
    const bfloat nval = bfloat((val * inv) * (k_norm_w[d] + p.weight_offset));
    tg_norm[d] = nval;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    kv_val = nval;
    if (d < rope_dims) {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const uint j = (d < half_rope) ? d : (d - half_rope);
      const bfloat a_v = tg_norm[j];
      const bfloat b_v = tg_norm[j + half_rope];
      const bfloat c_v = cos_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
      const bfloat s_v = sin_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
      kv_val = (d < half_rope) ? (a_v * c_v - b_v * s_v) : (b_v * c_v + a_v * s_v);
    }
  } else {
    kv_val = v_in[ulong(t) * 512ul + ulong(kv) * 256ul + ulong(d)];
  }

  device uchar* dst_raw = is_value ? v_pool_raw : k_pool_raw;
  if (p.is_int8 != 0u) {
    const float fval = float(kv_val);
    const float lmax = simd_max(abs(fval));
    if (lane == 0u) {
      sg_buf[sg] = lmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float m = simd_max(lane < 8u ? sg_buf[lane] : 0.0f);
      if (lane == 0u) {
        sg_buf[0] = m;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = sg_buf[0];
    const float sc = (amax == 0.0f) ? 0.0f : metal::precise::divide(amax, 127.0f);
    const int qv = (amax == 0.0f)
        ? 0
        : clamp(int(rint(metal::precise::divide(fval * 127.0f, amax))), -127, 127);
    reinterpret_cast<device int8_t*>(dst_raw)[scale_idx * ulong(kSparseHeadDim) + ulong(d)] =
        int8_t(qv);
    if (d == 0u) {
      (is_value ? v_scales : k_scales)[scale_idx] = sc;
    }
  } else {
    reinterpret_cast<device bfloat*>(dst_raw)[scale_idx * ulong(kSparseHeadDim) + ulong(d)] =
        kv_val;
  }
}

// Kernel 2: Context-unbounded 8-row union + tail block parity via 16 KiB TG slab bitmap.
// Grid: (total_tiles, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_sparse_block_lists(
    const device int* selected [[buffer(0)]],
    const device int* query_ends [[buffer(1)]],
    device uint* entries [[buffer(2)]],
    device uint* counts [[buffer(3)]],
    constant Qwen4SparseBlockListParams& p [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint tile_row0 = tile * kSparseTileRows;
  if (tile_row0 >= p.rows) {
    return;
  }
  const uint rows_in_tile = min(kSparseTileRows, p.rows - tile_row0);

  threadgroup atomic_uint tg_mask[kSparseSlabWords];
  threadgroup uint sg_totals[8];

  uint out_base = 0u;
  device uint* dst = entries + ulong(tile) * ulong(p.block_stride);

  for (uint slab_start = 0u; slab_start < p.total_blocks; slab_start += kSparseSlabBlocks) {
    const uint slab_end = min(p.total_blocks, slab_start + kSparseSlabBlocks);
    const uint slab_blocks = slab_end - slab_start;
    const uint slab_words = (slab_blocks + 3u) / 4u;

    for (uint w = tid; w < slab_words; w += 256u) {
      atomic_store_explicit(&tg_mask[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < rows_in_tile; ++r) {
      const ulong row_off = ulong(tile_row0 + r) * ulong(p.topk);
      for (uint j = tid; j < p.topk; j += 256u) {
        const int b_raw = selected[row_off + ulong(j)];
        if (b_raw >= 0) {
          const uint b = uint(b_raw);
          if (b >= slab_start && b < slab_end) {
            const uint local_b = b - slab_start;
            atomic_fetch_or_explicit(
                &tg_mask[local_b >> 2u],
                1u << (((local_b & 3u) * 8u) + r),
                memory_order_relaxed);
          }
        }
      }
    }

    // Tail block parity: include incomplete tail block when `query_end % ratio != 0`.
    if (tid < rows_in_tile) {
      const int qe_raw = query_ends[tile_row0 + tid];
      if (qe_raw > 0) {
        const uint qe = uint(qe_raw);
        if ((qe % p.ratio) != 0u) {
          const uint b_tail = (qe - 1u) / p.ratio;
          if (b_tail >= slab_start && b_tail < slab_end) {
            const uint local_b = b_tail - slab_start;
            atomic_fetch_or_explicit(
                &tg_mask[local_b >> 2u],
                1u << (((local_b & 3u) * 8u) + tid),
                memory_order_relaxed);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Contiguous per-thread word range [w0, w0+16) guarantees ascending block order.
    const uint w0 = tid * 16u;
    uint local_cnt = 0u;
    for (uint k = 0u; k < 16u; ++k) {
      const uint w = w0 + k;
      if (w >= slab_words) {
        break;
      }
      const uint word = atomic_load_explicit(&tg_mask[w], memory_order_relaxed);
      if (word != 0u) {
        local_cnt += uint((word & 0x000000FFu) != 0u) +
            uint((word & 0x0000FF00u) != 0u) +
            uint((word & 0x00FF0000u) != 0u) +
            uint((word & 0xFF000000u) != 0u);
      }
    }

    const uint sg_inc = simd_prefix_inclusive_sum(local_cnt);
    if (lane == 31u) {
      sg_totals[sg] = sg_inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint prefix = sg_inc - local_cnt;
    for (uint g = 0u; g < sg; ++g) {
      prefix += sg_totals[g];
    }
    uint slab_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      slab_total += sg_totals[g];
    }

    if (local_cnt != 0u) {
      uint write_pos = out_base + prefix;
      for (uint k = 0u; k < 16u; ++k) {
        const uint w = w0 + k;
        if (w >= slab_words) {
          break;
        }
        const uint word = atomic_load_explicit(&tg_mask[w], memory_order_relaxed);
        if (word == 0u) {
          continue;
        }
        #pragma unroll
        for (uint bi = 0u; bi < 4u; ++bi) {
          const uint mask8 = (word >> (bi * 8u)) & 0xFFu;
          if (mask8 != 0u) {
            const uint b = slab_start + w * 4u + bi;
            if (b < slab_end && write_pos < p.block_stride) {
              dst[write_pos] = (b << 8u) | mask8;
            }
            ++write_pos;
          }
        }
      }
    }
    out_base += slab_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    counts[tile] = min(out_base, p.block_stride);
  }
}

// Kernel 3A: MPP Sparse/Dense Paged QSA Attention (Int8 KV, N=32, 27.4 KiB TG).
// Grid: (kv_heads=2, total_tiles, split_count), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_q8_split_kv2_g12_d256(
    device bfloat* q_staged [[buffer(0)]],
    device const int8_t* k_pool [[buffer(1)]],
    device const int8_t* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const uint* entries [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device float* partials [[buffer(10)]],
    device float* statistics [[buffer(11)]],
    constant Qwen4SparseAttnParams& p [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup Qwen4SparseScratch<int8_t> scratch;
  qwen4_sparse_attn_split_impl<int8_t>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, partials, statistics, p, scratch, group, thread_index);
}

// Kernel 3B: MPP Sparse/Dense Paged QSA Attention (BF16 KV, N=16, 18.2 KiB TG).
// Grid: (kv_heads=2, total_tiles, split_count), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_bf16_split_kv2_g12_d256(
    device bfloat* q_staged [[buffer(0)]],
    device const bfloat* k_pool [[buffer(1)]],
    device const bfloat* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const uint* entries [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device float* partials [[buffer(10)]],
    device float* statistics [[buffer(11)]],
    constant Qwen4SparseAttnParams& p [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup Qwen4SparseScratch<bfloat> scratch;
  qwen4_sparse_attn_split_impl<bfloat>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, partials, statistics, p, scratch, group, thread_index);
}

// Kernel 4: Split-K online-softmax reducer + fused `sigmoid(gate)` (`split_count > 1`).
// Grid: (kv_heads=2, 96, total_tiles), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_reduce_kv2_g12_d256(
    device const float* partials [[buffer(0)]],
    device const float* statistics [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const bfloat* qg [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Qwen4SparseAttnParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint tile = group.z;
  if (kv_head >= p.kv_heads || fused_row >= kSparseM || tile >= p.total_tiles ||
      thread_index >= kSparseHeadDim) {
    return;
  }
  const uint tile_row0 = tile * kSparseTileRows;
  const uint local_row = fused_row / kSparseGroup;
  const uint row = tile_row0 + local_row;
  if (row >= p.rows) {
    return;
  }

  const uint active_rows = min(kSparseTileRows, p.rows - tile_row0);
  const uint count = qwen4_sparse_tile_count(counts, p, tile, tile_row0, active_rows);
  const uint written = min(qwen4_sparse_written_splits(count, p.split_count), kSparseMaxSplits);

  const uint query_heads = p.kv_heads * kSparseGroup;
  const uint q_head = kv_head * kSparseGroup + (fused_row % kSparseGroup);
  const ulong out_idx =
      (ulong(row) * ulong(query_heads) + ulong(q_head)) * ulong(kSparseHeadDim) +
      ulong(thread_index);

  if (written == 0u) {
    out[out_idx] = bfloat(0.0f);
    return;
  }

  threadgroup float weights[kSparseMaxSplits];
  threadgroup float group_max[8];

  const ulong head_slot =
      (ulong(kv_head) * ulong(p.total_tiles) + ulong(tile)) * ulong(p.split_count);
  const uint lane = thread_index & 31u;
  const uint sg = thread_index >> 5u;

  const ulong stat_idx = ((head_slot + ulong(thread_index)) * ulong(kSparseM) + ulong(fused_row)) * 2ul;
  const float maximum = (thread_index < written) ? statistics[stat_idx] : -INFINITY;
  const float sum_split = (thread_index < written) ? statistics[stat_idx + 1ul] : 0.0f;
  const float sg_max = simd_max(maximum);
  if (lane == 0u) {
    group_max[sg] = sg_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float row_maximum = simd_max(lane < 8u ? group_max[lane] : -INFINITY);
  if (thread_index < written) {
    weights[thread_index] =
        (maximum == -INFINITY || row_maximum == -INFINITY || sum_split <= 0.0f)
            ? 0.0f
            : ((maximum == row_maximum)
                   ? 1.0f
                   : metal::exp2((maximum - row_maximum) * M_LOG2E_F));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float numerator = 0.0f;
  float denominator = 0.0f;
  for (uint s = 0u; s < written; ++s) {
    const float w = weights[s];
    if (w == 0.0f) {
      continue;
    }
    const ulong slot = (head_slot + ulong(s)) * ulong(kSparseM) + ulong(fused_row);
    numerator += w * partials[slot * ulong(kSparseHeadDim) + ulong(thread_index)];
    denominator += w * statistics[slot * 2ul + 1ul];
  }

  bfloat out_val = bfloat(denominator > 0.0f ? (numerator / denominator) : 0.0f);
  if (p.has_gate != 0u) {
    const ulong gate_idx = ulong(row) * ulong(p.gate_stride) +
        ulong(q_head) * 512ul + 256ul + ulong(thread_index);
    const bfloat g_sig = qwen4_qsa_sigmoid_bf16(qg[gate_idx]);
    out_val = bfloat(float(out_val) * float(g_sig));
  }
  out[out_idx] = out_val;
}

// Kernel 5A: Pure-SIMD fallback (Int8 KV) for non-NAX / non-Apple7 devices.
// Grid: (24, T, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_q8_simd_kv2_g12_d256(
    device const bfloat* q_staged [[buffer(0)]],
    device const int8_t* k_pool [[buffer(1)]],
    device const int8_t* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const uint* entries [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant Qwen4SparseAttnParams& p [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_max[8];
  threadgroup float tg_sum[8];
  threadgroup float tg_o[8][kSparseHeadDim];
  qwen4_sparse_attn_simd_impl<int8_t>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, p, tg_max, tg_sum, tg_o, group, sg, lane);
}

// Kernel 5B: Pure-SIMD fallback (BF16 KV) for non-NAX / non-Apple7 devices.
// Grid: (24, T, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_bf16_simd_kv2_g12_d256(
    device const bfloat* q_staged [[buffer(0)]],
    device const bfloat* k_pool [[buffer(1)]],
    device const bfloat* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const uint* entries [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant Qwen4SparseAttnParams& p [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_max[8];
  threadgroup float tg_sum[8];
  threadgroup float tg_o[8][kSparseHeadDim];
  qwen4_sparse_attn_simd_impl<bfloat>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, p, tg_max, tg_sum, tg_o, group, sg, lane);
}

// Kernel 6: Decode & Verify-Tree Fused Q/K RMSNorm + 1D/mRoPE + Head-Major Q
//           (`q_out [1, num_q_heads, M, D]`) + Slot-Indexed Token-Major KV Store.
// Grid: (M, num_q_heads + 2 * num_kv_heads, 1), TG: (head_dim, 1, 1).
//   head in 0 .. num_q_heads-1                            -> Q -> q_out[head, t, d]
//   head in num_q_heads .. num_q_heads+num_kv_heads-1     -> K -> k_pool[slot, d] (+ k_scales)
//   head in num_q_heads+num_kv_heads .. +2*num_kv_heads-1 -> V -> v_pool[slot, d] (+ v_scales)
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_qsa_qkv_prep_and_store_indexed(
    const device bfloat* qg [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device uchar* q_norm_w_raw [[buffer(3)]],
    const device uchar* k_norm_w_raw [[buffer(4)]],
    const device int* positions [[buffer(5)]],
    const device bfloat* cos_tbl [[buffer(6)]],
    const device bfloat* sin_tbl [[buffer(7)]],
    const device uchar* slot_mapping_raw [[buffer(8)]],
    device bfloat* q_out [[buffer(9)]],
    device uchar* k_pool_raw [[buffer(10)]],
    device uchar* v_pool_raw [[buffer(11)]],
    device float* k_scales [[buffer(12)]],
    device float* v_scales [[buffer(13)]],
    constant Qwen4QsaQkvPrepIndexedParams& p [[buffer(14)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tg_pos.x;
  const uint head = tg_pos.y;
  const uint D = p.head_dim;
  const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
  if (t >= p.rows || head >= total_heads || tid >= D) {
    return;
  }

  threadgroup float sg_buf[8];
  threadgroup bfloat tg_norm[256];

  const int pos = (p.has_cos_sin == 0u && p.rope_dims > 0u) ? positions[t] : 0;

  if (head < p.num_q_heads) {
    const float val = float(
        qg[ulong(t) * ulong(p.qg_stride) + ulong(head) * ulong(2u * D) + ulong(tid)]);
    const bfloat nval = qwen4_qsa_rmsnorm_bf16(
        val, q_norm_w_raw, p.q_norm_is_bf16, p.eps, p.weight_offset, D,
        sg_buf, tid, lane, sg);
    const bfloat out_val = qwen4_qsa_apply_rope_bf16(
        nval, tg_norm, cos_tbl, sin_tbl, p.has_cos_sin, pos,
        p.inv_freq_hi, p.inv_freq_lo, t, p.rope_dims, tid);
    q_out[(ulong(head) * ulong(p.rows) + ulong(t)) * ulong(D) + ulong(tid)] = out_val;
    return;
  }

  // Uniform early return on invalid/negative slot before any barriers.
  const long slot = (p.slot_is_i64 != 0u)
      ? reinterpret_cast<const device long*>(slot_mapping_raw)[t]
      : long(reinterpret_cast<const device int*>(slot_mapping_raw)[t]);
  if (slot < 0l) {
    return;
  }
  const ulong phys_page = ulong(slot) / ulong(p.page_size);
  if (phys_page >= ulong(p.pool_blocks)) {
    return;
  }
  const ulong page_off = ulong(slot) - phys_page * ulong(p.page_size);

  const bool is_value = (head >= p.num_q_heads + p.num_kv_heads);
  const uint kv = is_value
      ? (head - p.num_q_heads - p.num_kv_heads)
      : (head - p.num_q_heads);
  const ulong scale_idx =
      (phys_page * ulong(p.num_kv_heads) + ulong(kv)) * ulong(p.page_size) +
      page_off;
  const ulong in_idx =
      (ulong(t) * ulong(p.num_kv_heads) + ulong(kv)) * ulong(D) + ulong(tid);

  bfloat kv_val;
  if (!is_value) {
    const float val = float(k_in[in_idx]);
    const bfloat nval = qwen4_qsa_rmsnorm_bf16(
        val, k_norm_w_raw, p.k_norm_is_bf16, p.eps, p.weight_offset, D,
        sg_buf, tid, lane, sg);
    kv_val = qwen4_qsa_apply_rope_bf16(
        nval, tg_norm, cos_tbl, sin_tbl, p.has_cos_sin, pos,
        p.inv_freq_hi, p.inv_freq_lo, t, p.rope_dims, tid);
  } else {
    kv_val = v_in[in_idx];
  }

  qwen4_qsa_store_kv_row(
      kv_val,
      is_value ? v_pool_raw : k_pool_raw,
      is_value ? v_scales : k_scales,
      scale_idx, D, p.is_int8, sg_buf, tid, lane, sg);
}

// Kernel 7: Fused QSA Block Indexer Q-Prep (F32 RMSNorm + 1D/mRoPE -> BF16).
// Grid: (M, num_heads, 1), TG: (head_dim, 1, 1).
// Output layout: `[M, num_heads, head_dim]` BF16 (direct input to `paged_indexer_select`).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_block_indexer_q_prep(
    const device bfloat* iq_raw [[buffer(0)]],
    const device uchar* q_norm_w_raw [[buffer(1)]],
    const device int* positions [[buffer(2)]],
    const device bfloat* cos_tbl [[buffer(3)]],
    const device bfloat* sin_tbl [[buffer(4)]],
    device bfloat* iq_out [[buffer(5)]],
    constant Qwen4BlockIndexerQPrepParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tg_pos.x;
  const uint h = tg_pos.y;
  const uint D = p.head_dim;
  if (t >= p.rows || h >= p.num_heads || tid >= D) {
    return;
  }

  threadgroup float sg_buf[8];
  threadgroup bfloat tg_norm[256];

  const ulong idx = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(D) + ulong(tid);
  const float val = float(iq_raw[idx]);
  const bfloat nval = qwen4_qsa_rmsnorm_bf16(
      val, q_norm_w_raw, p.norm_w_is_bf16, p.eps, p.weight_offset, D,
      sg_buf, tid, lane, sg);
  const int pos = (p.has_cos_sin == 0u && p.rope_dims > 0u)
      ? ((p.has_positions != 0u) ? positions[t] : (p.base_pos + int(t)))
      : 0;
  iq_out[idx] = qwen4_qsa_apply_rope_bf16(
      nval, tg_norm, cos_tbl, sin_tbl, p.has_cos_sin, pos,
      p.inv_freq_hi, p.inv_freq_lo, t, p.rope_dims, tid);
}

// Kernel 8: Fused QSA Block Indexer K-Pool + Norm + 1D/mRoPE + Paged Index Store.
// Preserves exact AR rounding order:
//   F32 sum/mean over `ratio` rows -> cast BF16 -> F32 RMSNorm -> split-half BF16 RoPE
// -> writes `out_keys[b, d]` and/or in-place `index_plane[block_slots[b], d]`.
// Grid: (num_blocks, 1, 1), TG: (head_dim, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_block_indexer_k_pool_store(
    const device bfloat* k_rows [[buffer(0)]],
    const device int* row_indices [[buffer(1)]],
    const device uchar* k_norm_w_raw [[buffer(2)]],
    const device int* block_start_pos [[buffer(3)]],
    const device bfloat* cos_tbl [[buffer(4)]],
    const device bfloat* sin_tbl [[buffer(5)]],
    const device uchar* block_slots_raw [[buffer(6)]],
    device bfloat* out_keys [[buffer(7)]],
    device bfloat* index_plane [[buffer(8)]],
    constant Qwen4BlockIndexerKPoolParams& p [[buffer(9)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint D = p.head_dim;
  if (b >= p.num_blocks || tid >= D) {
    return;
  }

  threadgroup float sg_buf[8];
  threadgroup bfloat tg_norm[256];

  float sum = 0.0f;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint r = 0u; r < p.ratio; ++r) {
      const int src_row = (p.has_row_indices != 0u)
          ? row_indices[ulong(b) * ulong(p.ratio) + ulong(r)]
          : int(b * p.ratio + r);
      const float v = (src_row >= 0 && uint(src_row) < p.k_in_rows)
          ? float(k_rows[ulong(src_row) * ulong(D) + ulong(tid)])
          : 0.0f;
      sum = sum + v;
    }
  }
  const bfloat mean_bf16 = bfloat(metal::precise::divide(sum, float(p.ratio)));
  const bfloat nval = qwen4_qsa_rmsnorm_bf16(
      float(mean_bf16), k_norm_w_raw, p.norm_w_is_bf16, p.eps, p.weight_offset,
      D, sg_buf, tid, lane, sg);
  const int pos = (p.has_cos_sin == 0u && p.rope_dims > 0u)
      ? ((p.has_positions != 0u)
             ? block_start_pos[b]
             : (p.base_pos + int(b * p.ratio)))
      : 0;
  const bfloat out_val = qwen4_qsa_apply_rope_bf16(
      nval, tg_norm, cos_tbl, sin_tbl, p.has_cos_sin, pos,
      p.inv_freq_hi, p.inv_freq_lo, b, p.rope_dims, tid);

  if (p.write_out_keys != 0u) {
    out_keys[ulong(b) * ulong(D) + ulong(tid)] = out_val;
  }
  if (p.write_plane != 0u) {
    const long slot = (p.slot_is_i64 != 0u)
        ? reinterpret_cast<const device long*>(block_slots_raw)[b]
        : long(reinterpret_cast<const device int*>(block_slots_raw)[b]);
    if (slot >= 0l && ulong(slot) < ulong(p.plane_capacity_rows)) {
      index_plane[ulong(slot) * ulong(D) + ulong(tid)] = out_val;
    }
  }
}
