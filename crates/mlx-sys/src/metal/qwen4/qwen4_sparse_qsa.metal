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
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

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
  uint32_t qg_stride;       // row stride of qg in elements (>= num_q_heads * 2 * head_dim)
  float eps;                // rms_norm_eps
  float weight_offset;      // 0.0f (GGUF) or 1.0f (HF centered)
  uint32_t pad0;
  float inv_freq_hi[128];   // double-float high part of 1.0 / theta^(2*j/rope_dims)
  float inv_freq_lo[128];   // double-float low part
  uint32_t k_stride;        // row stride of k_in in elements (0 defaults to num_kv_heads * head_dim)
  uint32_t v_stride;        // row stride of v_in in elements (0 defaults to num_kv_heads * head_dim)
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(Qwen4QsaQkvPrepIndexedParams) == 1104, "Qwen4QsaQkvPrepIndexedParams ABI");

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
  uint32_t iq_stride;       // row stride of iq_raw in elements (0 defaults to num_heads * head_dim)
  uint32_t pad0;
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
  uint32_t k_stride;            // row stride of k_rows in elements (0 defaults to head_dim)
  uint32_t plane_is_fp8;        // 1 = write uint8 FP8 E4M3FN into index_plane, 0 = BF16
  uint32_t pad[2];
};
static_assert(sizeof(Qwen4BlockIndexerKPoolParams) == 1104, "Qwen4BlockIndexerKPoolParams ABI");

namespace {

#if __METAL_VERSION__ >= 400
constant constexpr uint kSparseNoEntry = 0xffffffffu;
#endif
constant constexpr uint kSparseTileIndep = 0xffffffffu;
constant constexpr uint kSparseBlockTokens = 4u;
constant constexpr uint kSparseTileRows = 8u;
constant constexpr uint kSparseKvHeads = 2u;
constant constexpr uint kSparseHeadDim = 256u;
constant constexpr uint kSparseMaxSplits = 32u;
constant constexpr uint kSparseSlabBlocks = 16384u;
constant constexpr uint kSparseSlabWords = kSparseSlabBlocks / 4u; // 4096 (16 KiB)

// Bit-exact match for MLX's `unary_ops.h::Sigmoid` on `bfloat16_t`.
__attribute__((always_inline)) inline bfloat qwen4_qsa_sigmoid_bf16(bfloat x) {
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
__attribute__((always_inline)) inline uint qwen4_sparse_per_split(uint count, uint split_count) {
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

__attribute__((always_inline)) inline uint qwen4_sparse_tile_count(
    device const uint* counts,
    constant Qwen4SparseAttnParams& p,
    uint tile,
    uint tile_row0,
    uint active_rows) {
  const uint tile_history =
      min(p.total_blocks, (p.base + tile_row0 + active_rows + 3u) / 4u);
  if (p.block_stride == 0u) {
    return tile_history;
  }
  const uint raw = counts[tile];
  return (raw == kSparseTileIndep) ? 0u : min(raw, p.block_stride);
}

#if __METAL_VERSION__ >= 400
template <typename CacheElement>
struct Qwen4SparseStep {
  static constexpr constant uint Blocks = is_same<CacheElement, int8_t>::value ? 8u : 4u;
  static constexpr constant uint Tokens = Blocks * kSparseBlockTokens; // 32 or 16
};

template <typename CacheElement, uint Group>
struct Qwen4SparseScratch {
  static constexpr constant uint Blocks = Qwen4SparseStep<CacheElement>::Blocks;
  static constexpr constant uint Tokens = Qwen4SparseStep<CacheElement>::Tokens;
  static constexpr constant uint M = kSparseTileRows * Group;
  uint entries[Blocks];
  uint pages[Blocks];
  alignas(16) CacheElement stage[Tokens * kSparseHeadDim];
  alignas(16) float key_scales[Tokens];
  alignas(16) float value_scales[Tokens];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
};

template <typename CacheElement, uint Tokens, uint Threads = 256u>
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
  const uint page_mask = (page_size >> 2u) - 1u;
  for (uint chunk = thread_index; chunk < Tokens * RowChunks; chunk += Threads) {
    const uint token = chunk / RowChunks;
    const uint slot = token / kSparseBlockTokens;
    uint4 data = uint4(0u);
    const uint entry = entries[slot];
    if (entry != kSparseNoEntry) {
      const uint block = entry >> 8u;
      const uint page_token =
          (block & page_mask) * kSparseBlockTokens + (token % kSparseBlockTokens);
      const ulong row_idx =
          (ulong(pages[slot]) * ulong(kSparseKvHeads) + ulong(kv_head)) * ulong(page_size) +
          ulong(page_token);
      device const CacheElement* src = pool + row_idx * ulong(D);
      data = reinterpret_cast<device const uint4*>(src)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4*>(stage + token * D)[chunk % RowChunks] = data;
  }
}

template <uint Tokens, bool Quantized, uint Group>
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
  const uint local_row = min(fused_row / Group, active_rows - 1u);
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

template <typename CacheElement, uint Group>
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
    threadgroup Qwen4SparseScratch<CacheElement, Group>& scratch,
    uint3 group,
    uint thread_index) {
  constexpr ushort M = ushort(kSparseTileRows * Group);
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
  if (p.block_stride > 0u && counts_buf[tile] == kSparseTileIndep) {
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
          ulong(Group) * ulong(D);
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

  const uint page_blocks = p.page_size >> 2u;
  const uint page_shift = metal::ctz(page_blocks);
  const uint page_mask = page_blocks - 1u;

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
        const uint page_idx = block >> page_shift;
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
              (block & page_mask) * kSparseBlockTokens +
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
      qwen4_sparse_softmax_lane<N, Quantized, Group>(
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
    const uint query_heads = p.kv_heads * Group;
    const bool has_gate = (p.has_gate != 0u);
    #pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index)) {
        continue;
      }
      auto coords = running.get_multidimensional_index(index);
      const uint d = uint(coords[0]);
      const uint fused_row = uint(coords[1]);
      const uint local_row = fused_row / Group;
      if (local_row >= active_rows) {
        continue;
      }
      const float denom = scratch.row_sum[fused_row];
      bfloat out_val = bfloat(denom > 0.0f ? (running[index] / denom) : 0.0f);
      const uint row = tile_row0 + local_row;
      const uint q_head = kv_head * Group + (fused_row % Group);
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

// ============================================================================
// G=8 V2 Sparse QSA Attention (`TileRows = 4`, `M = 32 = 4 rows x 8 Q-heads`)
//   - Q8 KV:   4 SGs (128 th), N=32, 15.2 KiB (< 16 KiB -> 2 TGs/core!),
//              per-row INT8 Q x INT8 K -> INT32 NAX + normalized FP16 P x INT8 V.
//   - BF16 KV: 8 SGs (256 th), N=64, D_split=128, Q in regs, register softmax,
//              native BF16 NAX (`relaxed_precision=true`).
//   - Both include portable Apple7-9 MPP fallback when `p.use_nax_fast == 0`.
// ============================================================================
constant constexpr uint kSparseG8TileRows = 4u;
constant constexpr uint kSparseG8Group = 8u;
constant constexpr uint kSparseG8M = kSparseG8TileRows * kSparseG8Group; // 32

__attribute__((always_inline)) inline ushort2 qwen4_sparse_nax_coord(ushort lane) {
  const ushort qid = lane >> 2u;
  return ushort2(((qid & 2u) | (lane & 1u)) * 4u, (qid & 4u) | ((lane >> 1u) & 3u));
}

template <typename T, uint Tokens, uint DSlice, uint Threads>
__attribute__((always_inline)) inline void qwen4_sparse_g8_gather_kv(
    threadgroup T* stage,
    threadgroup const uint* entries,
    threadgroup const uint* pages,
    device const T* pool,
    uint kv_head,
    uint page_size,
    uint d_offset,
    uint tid) {
  constexpr uint RowChunks = (DSlice * sizeof(T)) / 16u;
  const uint page_mask = (page_size >> 2u) - 1u;
  for (uint chunk = tid; chunk < Tokens * RowChunks; chunk += Threads) {
    const uint token = chunk / RowChunks;
    const uint slot = token / kSparseBlockTokens;
    uint4 data = uint4(0u);
    const uint entry = entries[slot];
    if (entry != kSparseNoEntry) {
      const uint block = entry >> 8u;
      const uint page_token =
          (block & page_mask) * kSparseBlockTokens + (token % kSparseBlockTokens);
      const ulong row_idx =
          (ulong(pages[slot]) * ulong(kSparseKvHeads) + ulong(kv_head)) * ulong(page_size) +
          ulong(page_token);
      device const T* src = pool + row_idx * ulong(kSparseHeadDim) + ulong(d_offset);
      data = reinterpret_cast<device const uint4*>(src)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4*>(stage + token * DSlice)[chunk % RowChunks] = data;
  }
}

template <uint Blocks>
__attribute__((always_inline)) inline void qwen4_sparse_g8_load_entries(
    threadgroup uint* entries,
    threadgroup uint* pages,
    device const uint* list,
    device const int* block_table,
    uint step,
    uint end,
    uint tile_history,
    uint page_shift,
    uint max_pages,
    uint pool_blocks,
    uint tid) {
  if (tid < Blocks) {
    const uint idx = step + tid;
    uint entry = (idx < end) ? (list ? list[idx] : ((idx << 8u) | 0xFu)) : kSparseNoEntry;
    uint phys_page = 0u;
    if (entry != kSparseNoEntry) {
      const uint block = entry >> 8u;
      const uint page_idx = block >> page_shift;
      if (block >= tile_history || page_idx >= max_pages) {
        entry = kSparseNoEntry;
      } else {
        const int pp = block_table[page_idx];
        if (pp < 0 || uint(pp) >= pool_blocks) {
          entry = kSparseNoEntry;
        } else {
          phys_page = uint(pp);
        }
      }
    }
    entries[tid] = entry;
    pages[tid] = phys_page;
  }
}

__attribute__((always_inline)) inline void qwen4_sparse_g8_store_tile_direct(
    thread float (&rt)[16],
    uint d_base,
    uint fn0,
    uint lr0,
    uint lr1,
    uint qh0,
    uint qh1,
    uint tile_row0,
    uint active_rows,
    uint query_heads,
    float inv_s0,
    float inv_s1,
    bool has_gate,
    uint gate_stride,
    device const bfloat* qg,
    device bfloat* out) {
  #pragma unroll
  for (uint hh = 0u; hh < 2u; ++hh) {
    const uint d0 = d_base + hh * 16u + fn0;
    if (lr0 < active_rows) {
      const uint r = tile_row0 + lr0;
      bfloat4 o4 = bfloat4(
          float4(rt[hh * 8u + 0u], rt[hh * 8u + 1u], rt[hh * 8u + 2u], rt[hh * 8u + 3u]) *
          inv_s0);
      if (has_gate) {
        const ulong gi =
            ulong(r) * ulong(gate_stride) + ulong(qh0) * 512ul + 256ul + ulong(d0);
        const bfloat4 g4 = *reinterpret_cast<const device bfloat4*>(qg + gi);
        o4 = bfloat4(
            bfloat(float(o4.x) * float(qwen4_qsa_sigmoid_bf16(g4.x))),
            bfloat(float(o4.y) * float(qwen4_qsa_sigmoid_bf16(g4.y))),
            bfloat(float(o4.z) * float(qwen4_qsa_sigmoid_bf16(g4.z))),
            bfloat(float(o4.w) * float(qwen4_qsa_sigmoid_bf16(g4.w))));
      }
      *reinterpret_cast<device bfloat4*>(
          out + (ulong(r) * ulong(query_heads) + ulong(qh0)) * ulong(kSparseHeadDim) + ulong(d0)) =
          o4;
    }
    if (lr1 < active_rows) {
      const uint r = tile_row0 + lr1;
      bfloat4 o4 = bfloat4(
          float4(rt[hh * 8u + 4u], rt[hh * 8u + 5u], rt[hh * 8u + 6u], rt[hh * 8u + 7u]) *
          inv_s1);
      if (has_gate) {
        const ulong gi =
            ulong(r) * ulong(gate_stride) + ulong(qh1) * 512ul + 256ul + ulong(d0);
        const bfloat4 g4 = *reinterpret_cast<const device bfloat4*>(qg + gi);
        o4 = bfloat4(
            bfloat(float(o4.x) * float(qwen4_qsa_sigmoid_bf16(g4.x))),
            bfloat(float(o4.y) * float(qwen4_qsa_sigmoid_bf16(g4.y))),
            bfloat(float(o4.z) * float(qwen4_qsa_sigmoid_bf16(g4.z))),
            bfloat(float(o4.w) * float(qwen4_qsa_sigmoid_bf16(g4.w))));
      }
      *reinterpret_cast<device bfloat4*>(
          out + (ulong(r) * ulong(query_heads) + ulong(qh1)) * ulong(kSparseHeadDim) + ulong(d0)) =
          o4;
    }
  }
}

__attribute__((always_inline)) inline void qwen4_sparse_g8_store_tile_partial(
    thread float (&rt)[16],
    uint d_base,
    uint fn0,
    uint row0_fused,
    uint row1_fused,
    ulong slot,
    device float* partials) {
  device float* base_ptr = partials + slot * ulong(kSparseG8M) * ulong(kSparseHeadDim);
  #pragma unroll
  for (uint hh = 0u; hh < 2u; ++hh) {
    const uint d0 = d_base + hh * 16u + fn0;
    *reinterpret_cast<device float4*>(base_ptr + ulong(row0_fused) * ulong(kSparseHeadDim) + ulong(d0)) =
        float4(rt[hh * 8u + 0u], rt[hh * 8u + 1u], rt[hh * 8u + 2u], rt[hh * 8u + 3u]);
    *reinterpret_cast<device float4*>(base_ptr + ulong(row1_fused) * ulong(kSparseHeadDim) + ulong(d0)) =
        float4(rt[hh * 8u + 4u], rt[hh * 8u + 5u], rt[hh * 8u + 6u], rt[hh * 8u + 7u]);
  }
}

struct Qwen4SparseG8Q8NaxScratch {
  uint entries[2][8];
  uint pages[2][8];
  alignas(16) int8_t stage[32 * 256];   // 8192 B
  alignas(16) int32_t red[2][32 * 16];  // 4096 B
  alignas(16) half p_sh[2][32 * 16];    // 2048 B
  alignas(16) float resc_sh[2][16];     // 128 B
  alignas(16) float pscale_sh[2][16];   // 128 B
  alignas(16) float k_scales[32];       // 128 B
  alignas(16) float v_scales[32];       // 128 B
  alignas(16) float rsum_sh[2][16];     // 128 B
  alignas(16) float q_amax_sh[2][16];   // 128 B
}; // 15,232 B (< 16 KiB -> 2 TGs/core on Apple10)

__attribute__((always_inline)) inline void qwen4_sparse_attn_q8_g8_nax_impl(
    device bfloat* q_staged,
    device const int8_t* k_pool,
    device const int8_t* v_pool,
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
    threadgroup Qwen4SparseG8Q8NaxScratch& s,
    uint3 group,
    uint tid,
    uint sg,
    uint lane) {
  const uint kv_head = group.x;
  const uint tile = group.y;
  const uint split = group.z;
  if (kv_head >= p.kv_heads || tile >= p.total_tiles || split >= p.split_count) {
    return;
  }
  const uint tile_row0 = tile * kSparseG8TileRows;
  if (tile_row0 >= p.rows) {
    return;
  }
  if (p.block_stride > 0u && counts_buf[tile] == kSparseTileIndep) {
    return;
  }
  const uint active_rows = min(kSparseG8TileRows, p.rows - tile_row0);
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

  const uint sg_m = sg >> 1u; // 0 or 1 (16 rows each)
  const uint sg_d = sg & 1u;  // 0 (d=0..127) or 1 (d=128..255)
  const ushort2 coord = qwen4_sparse_nax_coord(ushort(lane));
  const uint fm0 = uint(coord.y);
  const uint fm1 = fm0 + 8u;
  const uint fn0 = uint(coord.x);
  const uint row0_fused = sg_m * 16u + fm0;
  const uint row1_fused = sg_m * 16u + fm1;
  const uint local_r0 = min(row0_fused / kSparseG8Group, active_rows - 1u);
  const uint local_r1 = min(row1_fused / kSparseG8Group, active_rows - 1u);
  const uint causal0 = first_position + local_r0 + 1u;
  const uint causal1 = first_position + local_r1 + 1u;

  device const bfloat* tile_q = q_staged +
      (ulong(kv_head) * ulong(p.chunk_stride) + ulong(tile_row0)) *
          ulong(kSparseG8Group) * ulong(kSparseHeadDim);
  const device bfloat* q0_base =
      tile_q + ulong(row0_fused) * ulong(kSparseHeadDim) + ulong(sg_d * 128u);
  const device bfloat* q1_base =
      tile_q + ulong(row1_fused) * ulong(kSparseHeadDim) + ulong(sg_d * 128u);

  float amax0 = 0.0f;
  float amax1 = 0.0f;
  #pragma unroll
  for (uint kc = 0u; kc < 4u; ++kc) {
    const uint d0 = kc * 32u + fn0;
    const float4 ma = max(
        abs(float4(*reinterpret_cast<const device bfloat4*>(q0_base + d0))),
        abs(float4(*reinterpret_cast<const device bfloat4*>(q0_base + d0 + 16u))));
    const float4 mb = max(
        abs(float4(*reinterpret_cast<const device bfloat4*>(q1_base + d0))),
        abs(float4(*reinterpret_cast<const device bfloat4*>(q1_base + d0 + 16u))));
    amax0 = max(amax0, max(max(ma.x, ma.y), max(ma.z, ma.w)));
    amax1 = max(amax1, max(max(mb.x, mb.y), max(mb.z, mb.w)));
  }
  amax0 = max(amax0, simd_shuffle_xor(amax0, ushort(1)));
  amax0 = max(amax0, simd_shuffle_xor(amax0, ushort(8)));
  amax1 = max(amax1, simd_shuffle_xor(amax1, ushort(1)));
  amax1 = max(amax1, simd_shuffle_xor(amax1, ushort(8)));

  if (sg_d == 1u && fn0 == 0u) {
    s.q_amax_sh[sg_m][fm0] = amax0;
    s.q_amax_sh[sg_m][fm1] = amax1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_d == 0u && fn0 == 0u) {
    s.q_amax_sh[sg_m][fm0] = max(amax0, s.q_amax_sh[sg_m][fm0]);
    s.q_amax_sh[sg_m][fm1] = max(amax1, s.q_amax_sh[sg_m][fm1]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax0 = s.q_amax_sh[sg_m][fm0];
  amax1 = s.q_amax_sh[sg_m][fm1];

  const float inv0 = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
  const float inv1 = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;
  const float qs0 = (amax0 > 0.0f) ? ((amax0 / 127.0f) * p.scale) : 0.0f;
  const float qs1 = (amax1 > 0.0f) ? ((amax1 / 127.0f) * p.scale) : 0.0f;

  char4 q_reg[4][4];
  #pragma unroll
  for (uint kc = 0u; kc < 4u; ++kc) {
    const uint d0 = kc * 32u + fn0;
    const float4 r0a = float4(*reinterpret_cast<const device bfloat4*>(q0_base + d0));
    const float4 r1a = float4(*reinterpret_cast<const device bfloat4*>(q1_base + d0));
    const float4 r0b = float4(*reinterpret_cast<const device bfloat4*>(q0_base + d0 + 16u));
    const float4 r1b = float4(*reinterpret_cast<const device bfloat4*>(q1_base + d0 + 16u));
    q_reg[kc][0] = char4(int4(clamp(rint(r0a * inv0), -127.0f, 127.0f)));
    q_reg[kc][1] = char4(int4(clamp(rint(r1a * inv1), -127.0f, 127.0f)));
    q_reg[kc][2] = char4(int4(clamp(rint(r0b * inv0), -127.0f, 127.0f)));
    q_reg[kc][3] = char4(int4(clamp(rint(r1b * inv1), -127.0f, 127.0f)));
  }

  constexpr auto qk_mul_d = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_d = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_d = matmul2d_descriptor(
      16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply);
  matmul2d<qk_mul_d, execution_simdgroup> qk_mul;
  matmul2d<qk_acc_d, execution_simdgroup> qk_acc;
  matmul2d<pv_d, execution_simdgroup> pv;

  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> kv_full(
      s.stage, dextents<int, 2>{256, 32}, array<int, 2>{1, 256});
  auto ct_qa = qk_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  float run0[16] = {};
  float run1[16] = {};
  float run2[16] = {};
  float run3[16] = {};
  float rmax0 = -INFINITY;
  float rmax1 = -INFINITY;
  float rsum0 = 0.0f;
  float rsum1 = 0.0f;

  device const uint* list =
      (p.block_stride > 0u) ? (entries_buf + ulong(tile) * ulong(p.block_stride)) : nullptr;

  const uint page_blocks = p.page_size >> 2u;
  const uint page_shift = metal::ctz(page_blocks);
  const uint page_mask = page_blocks - 1u;

  uint buf = 0u;
  if (begin < end) {
    qwen4_sparse_g8_load_entries<8u>(
        s.entries[0], s.pages[0], list, block_table, begin, end, tile_history,
        page_shift, p.max_pages, p.pool_blocks, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint step = begin; step < end; step += 8u) {
    const uint next_buf = buf ^ 1u;
    qwen4_sparse_g8_gather_kv<int8_t, 32u, 256u, 128u>(
        s.stage, s.entries[buf], s.pages[buf], k_pool, kv_head, p.page_size, 0u, tid);
    if (tid < 32u) {
      const uint sl = tid / kSparseBlockTokens;
      const uint entry = s.entries[buf][sl];
      float ks = 0.0f;
      float vs = 0.0f;
      if (entry != kSparseNoEntry) {
        const uint blk = entry >> 8u;
        const ulong sci =
            (ulong(s.pages[buf][sl]) * ulong(kSparseKvHeads) + ulong(kv_head)) *
                ulong(p.page_size) +
            ulong((blk & page_mask) * kSparseBlockTokens + (tid % kSparseBlockTokens));
        ks = k_scales[sci];
        vs = v_scales[sci];
      }
      s.k_scales[tid] = ks;
      s.v_scales[tid] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto k_proto = kv_full.slice<32, 32>(0, 0);
    auto acc = qk_mul.get_destination_cooperative_tensor<
        decltype(ct_qa), decltype(k_proto), int32_t>();
    const int kd_base = int(sg_d * 128u);
    #pragma unroll
    for (uint kc = 0u; kc < 4u; ++kc) {
      ct_qa[0] = q_reg[kc][0].x; ct_qa[1] = q_reg[kc][0].y;
      ct_qa[2] = q_reg[kc][0].z; ct_qa[3] = q_reg[kc][0].w;
      ct_qa[4] = q_reg[kc][1].x; ct_qa[5] = q_reg[kc][1].y;
      ct_qa[6] = q_reg[kc][1].z; ct_qa[7] = q_reg[kc][1].w;
      ct_qa[8] = q_reg[kc][2].x; ct_qa[9] = q_reg[kc][2].y;
      ct_qa[10] = q_reg[kc][2].z; ct_qa[11] = q_reg[kc][2].w;
      ct_qa[12] = q_reg[kc][3].x; ct_qa[13] = q_reg[kc][3].y;
      ct_qa[14] = q_reg[kc][3].z; ct_qa[15] = q_reg[kc][3].w;
      auto ks_slice = kv_full.slice<32, 32>(kd_base + int(kc * 32u), 0);
      if (kc == 0u) {
        qk_mul.run(ct_qa, ks_slice, acc);
      } else {
        qk_acc.run(ct_qa, ks_slice, acc);
      }
    }
    if (sg_d == 1u) {
      threadgroup int4* dst = reinterpret_cast<threadgroup int4*>(s.red[sg_m] + lane * 16u);
      dst[0] = int4(acc[0], acc[1], acc[2], acc[3]);
      dst[1] = int4(acc[4], acc[5], acc[6], acc[7]);
      dst[2] = int4(acc[8], acc[9], acc[10], acc[11]);
      dst[3] = int4(acc[12], acc[13], acc[14], acc[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap V gather + next-step entry prefetch with sg_d==0 register softmax.
    qwen4_sparse_g8_gather_kv<int8_t, 32u, 256u, 128u>(
        s.stage, s.entries[buf], s.pages[buf], v_pool, kv_head, p.page_size, 0u, tid);
    if (step + 8u < end) {
      qwen4_sparse_g8_load_entries<8u>(
          s.entries[next_buf], s.pages[next_buf], list, block_table, step + 8u, end,
          tile_history, page_shift, p.max_pages, p.pool_blocks, tid);
    }

    float resc0 = 1.0f;
    float resc1 = 1.0f;
    float psc0 = 0.0f;
    float psc1 = 0.0f;
    half p_local[16];
    if (sg_d == 0u) {
      const threadgroup int4* src =
          reinterpret_cast<const threadgroup int4*>(s.red[sg_m] + lane * 16u);
      const int4 a0 = int4(acc[0], acc[1], acc[2], acc[3]) + src[0];
      const int4 a1 = int4(acc[4], acc[5], acc[6], acc[7]) + src[1];
      const int4 a2 = int4(acc[8], acc[9], acc[10], acc[11]) + src[2];
      const int4 a3 = int4(acc[12], acc[13], acc[14], acc[15]) + src[3];

      const uint e_lo = s.entries[buf][fn0 >> 2u];
      const uint e_hi = s.entries[buf][(fn0 + 16u) >> 2u];
      const bool ok0_lo = (e_lo != kSparseNoEntry) && (((e_lo >> local_r0) & 1u) != 0u);
      const bool ok1_lo = (e_lo != kSparseNoEntry) && (((e_lo >> local_r1) & 1u) != 0u);
      const bool ok0_hi = (e_hi != kSparseNoEntry) && (((e_hi >> local_r0) & 1u) != 0u);
      const bool ok1_hi = (e_hi != kSparseNoEntry) && (((e_hi >> local_r1) & 1u) != 0u);
      const uint tok_lo = (e_lo != kSparseNoEntry) ? ((e_lo >> 8u) * kSparseBlockTokens) : 0xffffffffu;
      const uint tok_hi = (e_hi != kSparseNoEntry) ? ((e_hi >> 8u) * kSparseBlockTokens) : 0xffffffffu;

      float sc0[8];
      float sc1[8];
      uint al0 = 0u;
      uint al1 = 0u;
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const float ks_l = s.k_scales[fn0 + j];
        const float ks_h = s.k_scales[fn0 + 16u + j];
        const bool a0l = ok0_lo && (tok_lo + j < causal0);
        const bool a1l = ok1_lo && (tok_lo + j < causal1);
        const bool a0h = ok0_hi && (tok_hi + j < causal0);
        const bool a1h = ok1_hi && (tok_hi + j < causal1);
        if (a0l) al0 |= (1u << j);
        if (a0h) al0 |= (1u << (4u + j));
        if (a1l) al1 |= (1u << j);
        if (a1h) al1 |= (1u << (4u + j));
        sc0[j] = a0l ? (float(a0[j]) * ks_l * qs0) : -INFINITY;
        sc0[4u + j] = a0h ? (float(a2[j]) * ks_h * qs0) : -INFINITY;
        sc1[j] = a1l ? (float(a1[j]) * ks_l * qs1) : -INFINITY;
        sc1[4u + j] = a1h ? (float(a3[j]) * ks_h * qs1) : -INFINITY;
      }

      float lmax0 = max(
          max(max(sc0[0], sc0[1]), max(sc0[2], sc0[3])),
          max(max(sc0[4], sc0[5]), max(sc0[6], sc0[7])));
      float lmax1 = max(
          max(max(sc1[0], sc1[1]), max(sc1[2], sc1[3])),
          max(max(sc1[4], sc1[5]), max(sc1[6], sc1[7])));
      lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(1)));
      lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(8)));
      lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(1)));
      lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(8)));

      const float nmax0 = max(rmax0, lmax0);
      const float nmax1 = max(rmax1, lmax1);
      resc0 = (nmax0 == -INFINITY || rmax0 == -INFINITY || nmax0 == rmax0)
          ? 1.0f
          : metal::exp2((rmax0 - nmax0) * M_LOG2E_F);
      resc1 = (nmax1 == -INFINITY || rmax1 == -INFINITY || nmax1 == rmax1)
          ? 1.0f
          : metal::exp2((rmax1 - nmax1) * M_LOG2E_F);

      float lsum0 = 0.0f;
      float lsum1 = 0.0f;
      float w0l[4];
      float w0h[4];
      float w1l[4];
      float w1h[4];
      float wmax0 = 0.0f;
      float wmax1 = 0.0f;
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const float vs_l = s.v_scales[fn0 + j];
        const float vs_h = s.v_scales[fn0 + 16u + j];
        const float p0l = ((al0 >> j) & 1u) ? metal::exp2((sc0[j] - nmax0) * M_LOG2E_F) : 0.0f;
        const float p0h =
            ((al0 >> (4u + j)) & 1u) ? metal::exp2((sc0[4u + j] - nmax0) * M_LOG2E_F) : 0.0f;
        const float p1l = ((al1 >> j) & 1u) ? metal::exp2((sc1[j] - nmax1) * M_LOG2E_F) : 0.0f;
        const float p1h =
            ((al1 >> (4u + j)) & 1u) ? metal::exp2((sc1[4u + j] - nmax1) * M_LOG2E_F) : 0.0f;
        lsum0 += p0l + p0h;
        lsum1 += p1l + p1h;
        w0l[j] = p0l * vs_l;
        w0h[j] = p0h * vs_h;
        w1l[j] = p1l * vs_l;
        w1h[j] = p1h * vs_h;
        wmax0 = max(wmax0, max(w0l[j], w0h[j]));
        wmax1 = max(wmax1, max(w1l[j], w1h[j]));
      }
      lsum0 += simd_shuffle_xor(lsum0, ushort(1));
      lsum0 += simd_shuffle_xor(lsum0, ushort(8));
      lsum1 += simd_shuffle_xor(lsum1, ushort(1));
      lsum1 += simd_shuffle_xor(lsum1, ushort(8));
      wmax0 = max(wmax0, simd_shuffle_xor(wmax0, ushort(1)));
      wmax0 = max(wmax0, simd_shuffle_xor(wmax0, ushort(8)));
      wmax1 = max(wmax1, simd_shuffle_xor(wmax1, ushort(1)));
      wmax1 = max(wmax1, simd_shuffle_xor(wmax1, ushort(8)));
      rmax0 = nmax0;
      rmax1 = nmax1;
      rsum0 = rsum0 * resc0 + lsum0;
      rsum1 = rsum1 * resc1 + lsum1;

      const float iw0 = (wmax0 > 1e-30f) ? (1.0f / wmax0) : 0.0f;
      const float iw1 = (wmax1 > 1e-30f) ? (1.0f / wmax1) : 0.0f;
      psc0 = (wmax0 > 1e-30f) ? wmax0 : 0.0f;
      psc1 = (wmax1 > 1e-30f) ? wmax1 : 0.0f;
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        p_local[j] = half(w0l[j] * iw0);
        p_local[4u + j] = half(w1l[j] * iw1);
        p_local[8u + j] = half(w0h[j] * iw0);
        p_local[12u + j] = half(w1h[j] * iw1);
      }

      threadgroup half4* pdst = reinterpret_cast<threadgroup half4*>(s.p_sh[sg_m] + lane * 16u);
      pdst[0] = half4(p_local[0], p_local[1], p_local[2], p_local[3]);
      pdst[1] = half4(p_local[4], p_local[5], p_local[6], p_local[7]);
      pdst[2] = half4(p_local[8], p_local[9], p_local[10], p_local[11]);
      pdst[3] = half4(p_local[12], p_local[13], p_local[14], p_local[15]);
      if (fn0 == 0u) {
        s.resc_sh[sg_m][fm0] = resc0;
        s.resc_sh[sg_m][fm1] = resc1;
        s.pscale_sh[sg_m][fm0] = psc0;
        s.pscale_sh[sg_m][fm1] = psc1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_d == 1u) {
      const threadgroup half4* psrc =
          reinterpret_cast<const threadgroup half4*>(s.p_sh[sg_m] + lane * 16u);
      const half4 u0 = psrc[0];
      const half4 u1 = psrc[1];
      const half4 u2 = psrc[2];
      const half4 u3 = psrc[3];
      p_local[0] = u0.x; p_local[1] = u0.y; p_local[2] = u0.z; p_local[3] = u0.w;
      p_local[4] = u1.x; p_local[5] = u1.y; p_local[6] = u1.z; p_local[7] = u1.w;
      p_local[8] = u2.x; p_local[9] = u2.y; p_local[10] = u2.z; p_local[11] = u2.w;
      p_local[12] = u3.x; p_local[13] = u3.y; p_local[14] = u3.z; p_local[15] = u3.w;
      resc0 = s.resc_sh[sg_m][fm0];
      resc1 = s.resc_sh[sg_m][fm1];
      psc0 = s.pscale_sh[sg_m][fm0];
      psc1 = s.pscale_sh[sg_m][fm1];
    }

    if (resc0 != 1.0f || resc1 != 1.0f) {
      #pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        run0[j] *= resc0; run0[8 + j] *= resc0; run0[4 + j] *= resc1; run0[12 + j] *= resc1;
        run1[j] *= resc0; run1[8 + j] *= resc0; run1[4 + j] *= resc1; run1[12 + j] *= resc1;
        run2[j] *= resc0; run2[8 + j] *= resc0; run2[4 + j] *= resc1; run2[12 + j] *= resc1;
        run3[j] *= resc0; run3[8 + j] *= resc0; run3[4 + j] *= resc1; run3[12 + j] *= resc1;
      }
    }

    const int vd0 = int(sg_d * 128u);
    auto vs0 = kv_full.slice<32, 32>(vd0 + 0, 0);
    auto vs1 = kv_full.slice<32, 32>(vd0 + 32, 0);
    auto vs2 = kv_full.slice<32, 32>(vd0 + 64, 0);
    auto vs3 = kv_full.slice<32, 32>(vd0 + 96, 0);
    auto ct_p = pv.get_left_input_cooperative_tensor<half, int8_t, float>();
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
      ct_p[i] = p_local[i];
    }
    auto o0 = pv.get_destination_cooperative_tensor<decltype(ct_p), decltype(vs0), float>();
    auto o1 = pv.get_destination_cooperative_tensor<decltype(ct_p), decltype(vs0), float>();
    auto o2 = pv.get_destination_cooperative_tensor<decltype(ct_p), decltype(vs0), float>();
    auto o3 = pv.get_destination_cooperative_tensor<decltype(ct_p), decltype(vs0), float>();
    pv.run(ct_p, vs0, o0);
    pv.run(ct_p, vs1, o1);
    pv.run(ct_p, vs2, o2);
    pv.run(ct_p, vs3, o3);
    #pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      run0[j] += o0[j] * psc0; run0[8 + j] += o0[8 + j] * psc0;
      run0[4 + j] += o0[4 + j] * psc1; run0[12 + j] += o0[12 + j] * psc1;
      run1[j] += o1[j] * psc0; run1[8 + j] += o1[8 + j] * psc0;
      run1[4 + j] += o1[4 + j] * psc1; run1[12 + j] += o1[12 + j] * psc1;
      run2[j] += o2[j] * psc0; run2[8 + j] += o2[8 + j] * psc0;
      run2[4 + j] += o2[4 + j] * psc1; run2[12 + j] += o2[12 + j] * psc1;
      run3[j] += o3[j] * psc0; run3[8 + j] += o3[8 + j] * psc0;
      run3[4 + j] += o3[4 + j] * psc1; run3[12 + j] += o3[12 + j] * psc1;
    }

    buf = next_buf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint vd_u = sg_d * 128u;
  const uint query_heads = p.kv_heads * kSparseG8Group;
  if (p.split_count > 1u) {
    const ulong head_slot =
        (ulong(kv_head) * ulong(p.total_tiles) + ulong(tile)) * ulong(p.split_count);
    const ulong slot = head_slot + ulong(split);
    qwen4_sparse_g8_store_tile_partial(run0, vd_u + 0u, fn0, row0_fused, row1_fused, slot, partials);
    qwen4_sparse_g8_store_tile_partial(run1, vd_u + 32u, fn0, row0_fused, row1_fused, slot, partials);
    qwen4_sparse_g8_store_tile_partial(run2, vd_u + 64u, fn0, row0_fused, row1_fused, slot, partials);
    qwen4_sparse_g8_store_tile_partial(run3, vd_u + 96u, fn0, row0_fused, row1_fused, slot, partials);
    if (sg_d == 0u && fn0 == 0u) {
      statistics[(slot * ulong(kSparseG8M) + ulong(row0_fused)) * 2ul] = rmax0;
      statistics[(slot * ulong(kSparseG8M) + ulong(row0_fused)) * 2ul + 1ul] = rsum0;
      statistics[(slot * ulong(kSparseG8M) + ulong(row1_fused)) * 2ul] = rmax1;
      statistics[(slot * ulong(kSparseG8M) + ulong(row1_fused)) * 2ul + 1ul] = rsum1;
    }
    return;
  }

  if (sg_d == 0u && fn0 == 0u) {
    s.rsum_sh[sg_m][fm0] = rsum0;
    s.rsum_sh[sg_m][fm1] = rsum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  rsum0 = s.rsum_sh[sg_m][fm0];
  rsum1 = s.rsum_sh[sg_m][fm1];

  const bool has_gate = (p.has_gate != 0u);
  const float inv_s0 = (rsum0 > 0.0f) ? (1.0f / rsum0) : 0.0f;
  const float inv_s1 = (rsum1 > 0.0f) ? (1.0f / rsum1) : 0.0f;
  const uint lr0 = row0_fused / kSparseG8Group;
  const uint qh0 = kv_head * kSparseG8Group + (row0_fused % kSparseG8Group);
  const uint lr1 = row1_fused / kSparseG8Group;
  const uint qh1 = kv_head * kSparseG8Group + (row1_fused % kSparseG8Group);
  qwen4_sparse_g8_store_tile_direct(
      run0, vd_u + 0u, fn0, lr0, lr1, qh0, qh1, tile_row0, active_rows, query_heads,
      inv_s0, inv_s1, has_gate, p.gate_stride, qg, out);
  qwen4_sparse_g8_store_tile_direct(
      run1, vd_u + 32u, fn0, lr0, lr1, qh0, qh1, tile_row0, active_rows, query_heads,
      inv_s0, inv_s1, has_gate, p.gate_stride, qg, out);
  qwen4_sparse_g8_store_tile_direct(
      run2, vd_u + 64u, fn0, lr0, lr1, qh0, qh1, tile_row0, active_rows, query_heads,
      inv_s0, inv_s1, has_gate, p.gate_stride, qg, out);
  qwen4_sparse_g8_store_tile_direct(
      run3, vd_u + 96u, fn0, lr0, lr1, qh0, qh1, tile_row0, active_rows, query_heads,
      inv_s0, inv_s1, has_gate, p.gate_stride, qg, out);
}

struct Qwen4SparseG8Bf16NaxScratch {
  uint entries[2][16];
  uint pages[2][16];
  alignas(16) bfloat stage[64 * 128];     // 16384 B
  alignas(16) float red[2][2][32 * 16];   // 8192 B
  alignas(16) bfloat p_sh[2][2][32 * 16]; // 4096 B
  alignas(16) float lmax_sh[2][2][16];    // 256 B
  alignas(16) float lsum_sh[2][2][16];    // 256 B
  alignas(16) float resc_sh[2][16];       // 128 B
  alignas(16) float rsum_sh[2][16];       // 128 B
}; // 29,696 B

__attribute__((always_inline)) inline void qwen4_sparse_attn_bf16_g8_nax_impl(
    device bfloat* q_staged,
    device const bfloat* k_pool,
    device const bfloat* v_pool,
    device const int* block_table,
    device const uint* entries_buf,
    device const uint* counts_buf,
    device const bfloat* qg,
    device bfloat* out,
    device float* partials,
    device float* statistics,
    constant Qwen4SparseAttnParams& p,
    threadgroup Qwen4SparseG8Bf16NaxScratch& s,
    uint3 group,
    uint tid,
    uint sg,
    uint lane) {
  const uint kv_head = group.x;
  const uint tile = group.y;
  const uint split = group.z;
  if (kv_head >= p.kv_heads || tile >= p.total_tiles || split >= p.split_count) {
    return;
  }
  const uint tile_row0 = tile * kSparseG8TileRows;
  if (tile_row0 >= p.rows) {
    return;
  }
  if (p.block_stride > 0u && counts_buf[tile] == kSparseTileIndep) {
    return;
  }
  const uint active_rows = min(kSparseG8TileRows, p.rows - tile_row0);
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

  const uint sg_m = sg >> 2u;        // 0..1 (16 rows)
  const uint sg_d = sg & 3u;         // 0..3 (PV: 32 D-cols per D-half)
  const uint sg_n = (sg >> 1u) & 1u; // 0..1 (QK: 32 N-tokens out of 64)
  const uint sg_k = sg & 1u;         // 0..1 (QK: 64 D-cols out of 128)

  const ushort2 coord = qwen4_sparse_nax_coord(ushort(lane));
  const uint fm0 = uint(coord.y);
  const uint fm1 = fm0 + 8u;
  const uint fn0 = uint(coord.x);
  const uint row0_fused = sg_m * 16u + fm0;
  const uint row1_fused = sg_m * 16u + fm1;
  const uint local_r0 = min(row0_fused / kSparseG8Group, active_rows - 1u);
  const uint local_r1 = min(row1_fused / kSparseG8Group, active_rows - 1u);
  const uint causal0 = first_position + local_r0 + 1u;
  const uint causal1 = first_position + local_r1 + 1u;

  device const bfloat* tile_q = q_staged +
      (ulong(kv_head) * ulong(p.chunk_stride) + ulong(tile_row0)) *
          ulong(kSparseG8Group) * ulong(kSparseHeadDim);
  const device bfloat* q0_base =
      tile_q + ulong(row0_fused) * ulong(kSparseHeadDim) + ulong(sg_k * 64u);
  const device bfloat* q1_base =
      tile_q + ulong(row1_fused) * ulong(kSparseHeadDim) + ulong(sg_k * 64u);

  constexpr auto qk_mul_d = matmul2d_descriptor(
      16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_d = matmul2d_descriptor(
      16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_d = matmul2d_descriptor(
      16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_mul_d, execution_simdgroup> qk_mul;
  matmul2d<qk_acc_d, execution_simdgroup> qk_acc;
  matmul2d<pv_d, execution_simdgroup> pv;

  bfloat4 q_reg[4][4];
  const uint q_offs[4] = {0u, 32u, 128u, 160u};
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const uint d0 = q_offs[i] + fn0;
    q_reg[i][0] = *reinterpret_cast<const device bfloat4*>(q0_base + d0);
    q_reg[i][1] = *reinterpret_cast<const device bfloat4*>(q1_base + d0);
    q_reg[i][2] = *reinterpret_cast<const device bfloat4*>(q0_base + d0 + 16u);
    q_reg[i][3] = *reinterpret_cast<const device bfloat4*>(q1_base + d0 + 16u);
  }

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kv_half(
      s.stage, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
  auto ct_q = qk_mul.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_p0 = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_p1 = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto v_sl0 = kv_half.slice<32, 32>(int(sg_d * 32u), 0);
  auto v_sl1 = kv_half.slice<32, 32>(int(sg_d * 32u), 32);
  auto run0 = pv.get_destination_cooperative_tensor<decltype(ct_p0), decltype(v_sl0), float>();
  auto run1 = pv.get_destination_cooperative_tensor<decltype(ct_p0), decltype(v_sl0), float>();
  #pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    run0[i] = 0.0f;
    run1[i] = 0.0f;
  }

  float rmax0 = -INFINITY;
  float rmax1 = -INFINITY;
  float rsum0 = 0.0f;
  float rsum1 = 0.0f;

  device const uint* list =
      (p.block_stride > 0u) ? (entries_buf + ulong(tile) * ulong(p.block_stride)) : nullptr;
  const uint page_shift = metal::ctz(p.page_size >> 2u);
  uint buf = 0u;
  if (begin < end) {
    qwen4_sparse_g8_load_entries<16u>(
        s.entries[0], s.pages[0], list, block_table, begin, end, tile_history,
        page_shift, p.max_pages, p.pool_blocks, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint step = begin; step < end; step += 16u) {
    const uint next_buf = buf ^ 1u;
    qwen4_sparse_g8_gather_kv<bfloat, 64u, 128u, 256u>(
        s.stage, s.entries[buf], s.pages[buf], k_pool, kv_head, p.page_size, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto k_sl0 = kv_half.slice<32, 32>(int(sg_k * 64u), int(sg_n * 32u));
    auto k_sl1 = kv_half.slice<32, 32>(int(sg_k * 64u + 32u), int(sg_n * 32u));
    auto acc = qk_mul.get_destination_cooperative_tensor<
        decltype(ct_q), decltype(k_sl0), float>();
    auto load_q = [&](uint idx) __attribute__((always_inline)) {
      ct_q[0] = q_reg[idx][0].x; ct_q[1] = q_reg[idx][0].y;
      ct_q[2] = q_reg[idx][0].z; ct_q[3] = q_reg[idx][0].w;
      ct_q[4] = q_reg[idx][1].x; ct_q[5] = q_reg[idx][1].y;
      ct_q[6] = q_reg[idx][1].z; ct_q[7] = q_reg[idx][1].w;
      ct_q[8] = q_reg[idx][2].x; ct_q[9] = q_reg[idx][2].y;
      ct_q[10] = q_reg[idx][2].z; ct_q[11] = q_reg[idx][2].w;
      ct_q[12] = q_reg[idx][3].x; ct_q[13] = q_reg[idx][3].y;
      ct_q[14] = q_reg[idx][3].z; ct_q[15] = q_reg[idx][3].w;
    };
    load_q(0u);
    qk_mul.run(ct_q, k_sl0, acc);
    load_q(1u);
    qk_acc.run(ct_q, k_sl1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qwen4_sparse_g8_gather_kv<bfloat, 64u, 128u, 256u>(
        s.stage, s.entries[buf], s.pages[buf], k_pool, kv_head, p.page_size, 128u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    load_q(2u);
    qk_acc.run(ct_q, k_sl0, acc);
    load_q(3u);
    qk_acc.run(ct_q, k_sl1, acc);
    if (sg_k == 1u) {
      threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(s.red[sg_m][sg_n] + lane * 16u);
      dst[0] = float4(acc[0], acc[1], acc[2], acc[3]);
      dst[1] = float4(acc[4], acc[5], acc[6], acc[7]);
      dst[2] = float4(acc[8], acc[9], acc[10], acc[11]);
      dst[3] = float4(acc[12], acc[13], acc[14], acc[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qwen4_sparse_g8_gather_kv<bfloat, 64u, 128u, 256u>(
        s.stage, s.entries[buf], s.pages[buf], v_pool, kv_head, p.page_size, 0u, tid);
    if (step + 16u < end) {
      qwen4_sparse_g8_load_entries<16u>(
          s.entries[next_buf], s.pages[next_buf], list, block_table, step + 16u, end,
          tile_history, page_shift, p.max_pages, p.pool_blocks, tid);
    }

    float sc0[8];
    float sc1[8];
    uint al0 = 0u;
    uint al1 = 0u;
    if (sg_k == 0u) {
      const threadgroup float4* r1 =
          reinterpret_cast<const threadgroup float4*>(s.red[sg_m][sg_n] + lane * 16u);
      const float4 a0 = float4(acc[0], acc[1], acc[2], acc[3]) + r1[0];
      const float4 a1 = float4(acc[4], acc[5], acc[6], acc[7]) + r1[1];
      const float4 a2 = float4(acc[8], acc[9], acc[10], acc[11]) + r1[2];
      const float4 a3 = float4(acc[12], acc[13], acc[14], acc[15]) + r1[3];

      const uint n_off = sg_n * 8u;
      const uint e_lo = s.entries[buf][n_off + (fn0 >> 2u)];
      const uint e_hi = s.entries[buf][n_off + ((fn0 + 16u) >> 2u)];
      const bool ok0_lo = (e_lo != kSparseNoEntry) && (((e_lo >> local_r0) & 1u) != 0u);
      const bool ok1_lo = (e_lo != kSparseNoEntry) && (((e_lo >> local_r1) & 1u) != 0u);
      const bool ok0_hi = (e_hi != kSparseNoEntry) && (((e_hi >> local_r0) & 1u) != 0u);
      const bool ok1_hi = (e_hi != kSparseNoEntry) && (((e_hi >> local_r1) & 1u) != 0u);
      const uint tok_lo = (e_lo != kSparseNoEntry) ? ((e_lo >> 8u) * kSparseBlockTokens) : 0xffffffffu;
      const uint tok_hi = (e_hi != kSparseNoEntry) ? ((e_hi >> 8u) * kSparseBlockTokens) : 0xffffffffu;

      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const bool a0l = ok0_lo && (tok_lo + j < causal0);
        const bool a1l = ok1_lo && (tok_lo + j < causal1);
        const bool a0h = ok0_hi && (tok_hi + j < causal0);
        const bool a1h = ok1_hi && (tok_hi + j < causal1);
        if (a0l) al0 |= (1u << j);
        if (a0h) al0 |= (1u << (4u + j));
        if (a1l) al1 |= (1u << j);
        if (a1h) al1 |= (1u << (4u + j));
        sc0[j] = a0l ? (a0[j] * p.scale) : -INFINITY;
        sc0[4u + j] = a0h ? (a2[j] * p.scale) : -INFINITY;
        sc1[j] = a1l ? (a1[j] * p.scale) : -INFINITY;
        sc1[4u + j] = a1h ? (a3[j] * p.scale) : -INFINITY;
      }
      float lmax0 = max(
          max(max(sc0[0], sc0[1]), max(sc0[2], sc0[3])),
          max(max(sc0[4], sc0[5]), max(sc0[6], sc0[7])));
      float lmax1 = max(
          max(max(sc1[0], sc1[1]), max(sc1[2], sc1[3])),
          max(max(sc1[4], sc1[5]), max(sc1[6], sc1[7])));
      lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(1)));
      lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(8)));
      lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(1)));
      lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(8)));
      if (fn0 == 0u) {
        s.lmax_sh[sg_m][sg_n][fm0] = lmax0;
        s.lmax_sh[sg_m][sg_n][fm1] = lmax1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_k == 0u) {
      const float lmax0 = max(s.lmax_sh[sg_m][0][fm0], s.lmax_sh[sg_m][1][fm0]);
      const float lmax1 = max(s.lmax_sh[sg_m][0][fm1], s.lmax_sh[sg_m][1][fm1]);
      const float nmax0 = max(rmax0, lmax0);
      const float nmax1 = max(rmax1, lmax1);
      const float resc0 = (nmax0 == -INFINITY || rmax0 == -INFINITY || nmax0 == rmax0)
          ? 1.0f
          : metal::exp2((rmax0 - nmax0) * M_LOG2E_F);
      const float resc1 = (nmax1 == -INFINITY || rmax1 == -INFINITY || nmax1 == rmax1)
          ? 1.0f
          : metal::exp2((rmax1 - nmax1) * M_LOG2E_F);

      float lsum0 = 0.0f;
      float lsum1 = 0.0f;
      bfloat pl[16];
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const float p0l = ((al0 >> j) & 1u) ? metal::exp2((sc0[j] - nmax0) * M_LOG2E_F) : 0.0f;
        const float p0h =
            ((al0 >> (4u + j)) & 1u) ? metal::exp2((sc0[4u + j] - nmax0) * M_LOG2E_F) : 0.0f;
        const float p1l = ((al1 >> j) & 1u) ? metal::exp2((sc1[j] - nmax1) * M_LOG2E_F) : 0.0f;
        const float p1h =
            ((al1 >> (4u + j)) & 1u) ? metal::exp2((sc1[4u + j] - nmax1) * M_LOG2E_F) : 0.0f;
        lsum0 += p0l + p0h;
        lsum1 += p1l + p1h;
        pl[j] = bfloat(p0l);
        pl[4u + j] = bfloat(p1l);
        pl[8u + j] = bfloat(p0h);
        pl[12u + j] = bfloat(p1h);
      }
      lsum0 += simd_shuffle_xor(lsum0, ushort(1));
      lsum0 += simd_shuffle_xor(lsum0, ushort(8));
      lsum1 += simd_shuffle_xor(lsum1, ushort(1));
      lsum1 += simd_shuffle_xor(lsum1, ushort(8));
      rmax0 = nmax0;
      rmax1 = nmax1;

      threadgroup bfloat4* pdst =
          reinterpret_cast<threadgroup bfloat4*>(s.p_sh[sg_m][sg_n] + lane * 16u);
      pdst[0] = bfloat4(pl[0], pl[1], pl[2], pl[3]);
      pdst[1] = bfloat4(pl[4], pl[5], pl[6], pl[7]);
      pdst[2] = bfloat4(pl[8], pl[9], pl[10], pl[11]);
      pdst[3] = bfloat4(pl[12], pl[13], pl[14], pl[15]);
      if (fn0 == 0u) {
        s.lsum_sh[sg_m][sg_n][fm0] = lsum0;
        s.lsum_sh[sg_m][sg_n][fm1] = lsum1;
        if (sg_n == 0u) {
          s.resc_sh[sg_m][fm0] = resc0;
          s.resc_sh[sg_m][fm1] = resc1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_k == 0u && sg_n == 0u) {
      const float resc0 = s.resc_sh[sg_m][fm0];
      const float resc1 = s.resc_sh[sg_m][fm1];
      rsum0 = rsum0 * resc0 + s.lsum_sh[sg_m][0][fm0] + s.lsum_sh[sg_m][1][fm0];
      rsum1 = rsum1 * resc1 + s.lsum_sh[sg_m][0][fm1] + s.lsum_sh[sg_m][1][fm1];
    }

    const float resc0 = s.resc_sh[sg_m][fm0];
    const float resc1 = s.resc_sh[sg_m][fm1];
    if (resc0 != 1.0f || resc1 != 1.0f) {
      #pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        run0[j] *= resc0; run0[8 + j] *= resc0; run0[4 + j] *= resc1; run0[12 + j] *= resc1;
        run1[j] *= resc0; run1[8 + j] *= resc0; run1[4 + j] *= resc1; run1[12 + j] *= resc1;
      }
    }
    {
      const threadgroup bfloat4* p0 =
          reinterpret_cast<const threadgroup bfloat4*>(s.p_sh[sg_m][0] + lane * 16u);
      const threadgroup bfloat4* p1 =
          reinterpret_cast<const threadgroup bfloat4*>(s.p_sh[sg_m][1] + lane * 16u);
      const bfloat4 u0 = p0[0];
      const bfloat4 u1 = p0[1];
      const bfloat4 u2 = p0[2];
      const bfloat4 u3 = p0[3];
      const bfloat4 v0 = p1[0];
      const bfloat4 v1 = p1[1];
      const bfloat4 v2 = p1[2];
      const bfloat4 v3 = p1[3];
      ct_p0[0] = u0.x; ct_p0[1] = u0.y; ct_p0[2] = u0.z; ct_p0[3] = u0.w;
      ct_p0[4] = u1.x; ct_p0[5] = u1.y; ct_p0[6] = u1.z; ct_p0[7] = u1.w;
      ct_p0[8] = u2.x; ct_p0[9] = u2.y; ct_p0[10] = u2.z; ct_p0[11] = u2.w;
      ct_p0[12] = u3.x; ct_p0[13] = u3.y; ct_p0[14] = u3.z; ct_p0[15] = u3.w;
      ct_p1[0] = v0.x; ct_p1[1] = v0.y; ct_p1[2] = v0.z; ct_p1[3] = v0.w;
      ct_p1[4] = v1.x; ct_p1[5] = v1.y; ct_p1[6] = v1.z; ct_p1[7] = v1.w;
      ct_p1[8] = v2.x; ct_p1[9] = v2.y; ct_p1[10] = v2.z; ct_p1[11] = v2.w;
      ct_p1[12] = v3.x; ct_p1[13] = v3.y; ct_p1[14] = v3.z; ct_p1[15] = v3.w;
    }
    pv.run(ct_p0, v_sl0, run0);
    pv.run(ct_p1, v_sl1, run0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qwen4_sparse_g8_gather_kv<bfloat, 64u, 128u, 256u>(
        s.stage, s.entries[buf], s.pages[buf], v_pool, kv_head, p.page_size, 128u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    pv.run(ct_p0, v_sl0, run1);
    pv.run(ct_p1, v_sl1, run1);
    buf = next_buf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float r0a[16];
  float r1a[16];
  #pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    r0a[i] = run0[i];
    r1a[i] = run1[i];
  }

  if (p.split_count == 1u) {
    if (sg_k == 0u && sg_n == 0u && fn0 == 0u) {
      s.rsum_sh[sg_m][fm0] = rsum0;
      s.rsum_sh[sg_m][fm1] = rsum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rsum0 = s.rsum_sh[sg_m][fm0];
    rsum1 = s.rsum_sh[sg_m][fm1];

    const uint query_heads = p.kv_heads * kSparseG8Group;
    const bool has_gate = (p.has_gate != 0u);
    const float inv_s0 = (rsum0 > 0.0f) ? (1.0f / rsum0) : 0.0f;
    const float inv_s1 = (rsum1 > 0.0f) ? (1.0f / rsum1) : 0.0f;
    const uint lr0 = row0_fused / kSparseG8Group;
    const uint qh0 = kv_head * kSparseG8Group + (row0_fused % kSparseG8Group);
    const uint lr1 = row1_fused / kSparseG8Group;
    const uint qh1 = kv_head * kSparseG8Group + (row1_fused % kSparseG8Group);
    qwen4_sparse_g8_store_tile_direct(
        r0a, sg_d * 32u, fn0, lr0, lr1, qh0, qh1, tile_row0, active_rows, query_heads,
        inv_s0, inv_s1, has_gate, p.gate_stride, qg, out);
    qwen4_sparse_g8_store_tile_direct(
        r1a, 128u + sg_d * 32u, fn0, lr0, lr1, qh0, qh1, tile_row0, active_rows, query_heads,
        inv_s0, inv_s1, has_gate, p.gate_stride, qg, out);
    return;
  }

  const ulong head_slot =
      (ulong(kv_head) * ulong(p.total_tiles) + ulong(tile)) * ulong(p.split_count);
  const ulong slot = head_slot + ulong(split);
  qwen4_sparse_g8_store_tile_partial(r0a, sg_d * 32u, fn0, row0_fused, row1_fused, slot, partials);
  qwen4_sparse_g8_store_tile_partial(
      r1a, 128u + sg_d * 32u, fn0, row0_fused, row1_fused, slot, partials);
  if (sg_k == 0u && sg_n == 0u && fn0 == 0u) {
    statistics[(slot * ulong(kSparseG8M) + ulong(row0_fused)) * 2ul] = rmax0;
    statistics[(slot * ulong(kSparseG8M) + ulong(row0_fused)) * 2ul + 1ul] = rsum0;
    statistics[(slot * ulong(kSparseG8M) + ulong(row1_fused)) * 2ul] = rmax1;
    statistics[(slot * ulong(kSparseG8M) + ulong(row1_fused)) * 2ul + 1ul] = rsum1;
  }
}

template <typename CacheElement, uint Group>
struct Qwen4SparseIndepScratch {
  static constexpr constant uint Blocks = Qwen4SparseStep<CacheElement>::Blocks;
  static constexpr constant uint Tokens = Qwen4SparseStep<CacheElement>::Tokens;
  static constexpr constant uint M = (Group <= 8u) ? 8u : 16u;
  uint entries[Blocks];
  uint pages[Blocks];
  alignas(16) bfloat q_stage[M * kSparseHeadDim];
  alignas(16) CacheElement stage[Tokens * kSparseHeadDim];
  alignas(16) float key_scales[Tokens];
  alignas(16) float value_scales[Tokens];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale;
  atomic_uint tail_seen;
  atomic_uint step_valid;
};

template <typename CacheElement, uint Group, uint TileRows>
inline void qwen4_sparse_attn_indep_impl(
    device bfloat* q_staged,
    device const CacheElement* k_pool,
    device const CacheElement* v_pool,
    device const float* k_scales,
    device const float* v_scales,
    device const int* block_table,
    device const int* selected_buf,
    device const uint* counts_buf,
    device const bfloat* qg,
    device bfloat* out,
    device const int* query_ends,
    constant Qwen4SparseAttnParams& p,
    threadgroup Qwen4SparseIndepScratch<CacheElement, Group>& scratch,
    uint2 group,
    uint thread_index) {
  constexpr ushort M = ushort((Group <= 8u) ? 8u : 16u);
  constexpr ushort N = Qwen4SparseStep<CacheElement>::Tokens;
  constexpr uint Blocks = Qwen4SparseStep<CacheElement>::Blocks;
  constexpr ushort D = kSparseHeadDim;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr uint Threads = 128u;

  const uint kv_head = group.x;
  const uint row = group.y;
  if (kv_head >= p.kv_heads || row >= p.rows) {
    return;
  }
  const uint tile = row / TileRows;
  if (tile >= p.total_tiles || counts_buf[tile] != kSparseTileIndep) {
    return;
  }

  const uint causal_end = p.base + row + 1u;
  const uint row_history = min(p.total_blocks, (causal_end + 3u) / 4u);
  const int qe_raw = query_ends[row];
  const bool has_tail =
      (qe_raw > 0) && ((uint(qe_raw) % kSparseBlockTokens) != 0u);
  const uint tail_block =
      has_tail ? ((uint(qe_raw) - 1u) / kSparseBlockTokens) : kSparseNoEntry;

  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }
  if (thread_index == 0u) {
    atomic_store_explicit(&scratch.tail_seen, 0u, memory_order_relaxed);
  }

  // Stage this single row's Q `[Group, D]` into threadgroup SRAM (zero-pad rows Group..M-1).
  device const bfloat* q_row = q_staged +
      (ulong(kv_head) * ulong(p.chunk_stride) + ulong(row)) * ulong(Group) * ulong(D);
  constexpr uint QRowChunks = D * sizeof(bfloat) / 16u; // 32
  for (uint chunk = thread_index; chunk < uint(M) * QRowChunks; chunk += Threads) {
    const uint h = chunk / QRowChunks;
    const uint c = chunk % QRowChunks;
    const uint4 data = (h < Group)
        ? reinterpret_cast<device const uint4*>(q_row + ulong(h) * ulong(D))[c]
        : uint4(0u);
    reinterpret_cast<threadgroup uint4*>(scratch.q_stage + h * D)[c] = data;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> q_tg(
      scratch.q_stage, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup CacheElement, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = q_tg.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);

  constexpr auto qk_desc = matmul2d_descriptor(
      M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(
      M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<4>> qk;
  matmul2d<pv_desc, execution_simdgroups<4>> pv;

  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full = (uint(running.get_capacity()) * Threads) == (uint(M) * uint(D));
  #pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index)) {
      running[index] = 0.0f;
    }
  }

  const uint page_blocks = p.page_size >> 2u;
  const uint page_shift = metal::ctz(page_blocks);
  const uint page_mask = page_blocks - 1u;
  device const int* row_sel = selected_buf + ulong(row) * ulong(p.topk);

  const uint num_sel_steps = (p.topk + Blocks - 1u) / Blocks;
  const uint total_steps = num_sel_steps + (has_tail ? 1u : 0u);

  for (uint pass = 0u; pass < total_steps; ++pass) {
    const bool is_tail_pass = (pass == num_sel_steps);
    if (is_tail_pass) {
      if (tail_block >= row_history ||
          atomic_load_explicit(&scratch.tail_seen, memory_order_relaxed) != 0u) {
        break;
      }
    }
    if (thread_index == 0u) {
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
      atomic_store_explicit(&scratch.step_valid, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (thread_index < Blocks) {
      uint entry = kSparseNoEntry;
      if (is_tail_pass) {
        if (thread_index == 0u) {
          entry = (tail_block << 8u) | 1u;
        }
      } else {
        const uint idx = pass * Blocks + thread_index;
        if (idx < p.topk) {
          const int b_raw = row_sel[idx];
          if (b_raw >= 0) {
            const uint b = uint(b_raw);
            if (b < row_history) {
              if (has_tail && b == tail_block) {
                atomic_store_explicit(&scratch.tail_seen, 1u, memory_order_relaxed);
              }
              entry = (b << 8u) | 1u;
            }
          }
        }
      }
      uint phys_page = 0u;
      if (entry != kSparseNoEntry) {
        const uint block = entry >> 8u;
        const uint page_idx = block >> page_shift;
        if (page_idx >= p.max_pages) {
          entry = kSparseNoEntry;
        } else {
          const int pp = block_table[page_idx];
          if (pp < 0 || uint(pp) >= p.pool_blocks) {
            entry = kSparseNoEntry;
          } else {
            phys_page = uint(pp);
            atomic_store_explicit(&scratch.step_valid, 1u, memory_order_relaxed);
          }
        }
      }
      scratch.entries[thread_index] = entry;
      scratch.pages[thread_index] = phys_page;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.step_valid, memory_order_relaxed) == 0u) {
      continue;
    }

    qwen4_sparse_gather_kv<CacheElement, N, Threads>(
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
              (block & page_mask) * kSparseBlockTokens +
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

    qwen4_sparse_gather_kv<CacheElement, N, Threads>(
        scratch.stage, scratch.entries, scratch.pages, v_pool, kv_head, p.page_size, thread_index);
    if (thread_index < uint(M) * uint(N) / 8u) {
      qwen4_sparse_softmax_lane<N, Quantized, Group>(
          scratch.scores, scratch.probabilities, scratch.row_max, scratch.row_sum,
          scratch.previous_scale, &scratch.rescale, scratch.key_scales,
          scratch.value_scales, scratch.entries, p.base + row, 1u,
          p.scale, thread_index);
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

  const uint query_heads = p.kv_heads * Group;
  const bool has_gate = (p.has_gate != 0u);
  #pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (!running_full && !running.is_valid_element(index)) {
      continue;
    }
    auto coords = running.get_multidimensional_index(index);
    const uint d = uint(coords[0]);
    const uint fused_row = uint(coords[1]);
    if (fused_row >= Group) {
      continue;
    }
    const float denom = scratch.row_sum[fused_row];
    bfloat out_val = bfloat(denom > 0.0f ? (running[index] / denom) : 0.0f);
    const uint q_head = kv_head * Group + fused_row;
    if (has_gate) {
      const ulong gate_idx = ulong(row) * ulong(p.gate_stride) +
          ulong(q_head) * 512ul + 256ul + ulong(d);
      const bfloat g_sig = qwen4_qsa_sigmoid_bf16(qg[gate_idx]);
      out_val = bfloat(float(out_val) * float(g_sig));
    }
    out[(ulong(row) * ulong(query_heads) + ulong(q_head)) * ulong(D) + ulong(d)] = out_val;
  }
}
#endif // __METAL_VERSION__ >= 400

template <uint Group, uint TileRows>
inline void qwen4_sparse_attn_reduce_impl(
    device const float* partials,
    device const float* statistics,
    device const uint* counts,
    device const bfloat* qg,
    device bfloat* out,
    constant Qwen4SparseAttnParams& p,
    threadgroup float* weights,
    threadgroup float* group_max,
    uint3 group,
    uint thread_index) {
  constexpr uint M = TileRows * Group;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint tile = group.z;
  if (kv_head >= p.kv_heads || fused_row >= M || tile >= p.total_tiles ||
      thread_index >= kSparseHeadDim) {
    return;
  }
  const uint tile_row0 = tile * TileRows;
  const uint local_row = fused_row / Group;
  const uint row = tile_row0 + local_row;
  if (row >= p.rows) {
    return;
  }
  if (p.block_stride > 0u && counts[tile] == kSparseTileIndep) {
    return;
  }

  const uint active_rows = min(TileRows, p.rows - tile_row0);
  const uint count = qwen4_sparse_tile_count(counts, p, tile, tile_row0, active_rows);
  const uint written = min(qwen4_sparse_written_splits(count, p.split_count), kSparseMaxSplits);

  const uint query_heads = p.kv_heads * Group;
  const uint q_head = kv_head * Group + (fused_row % Group);
  const ulong out_idx =
      (ulong(row) * ulong(query_heads) + ulong(q_head)) * ulong(kSparseHeadDim) +
      ulong(thread_index);

  if (written == 0u) {
    out[out_idx] = bfloat(0.0f);
    return;
  }

  const ulong head_slot =
      (ulong(kv_head) * ulong(p.total_tiles) + ulong(tile)) * ulong(p.split_count);
  const uint lane = thread_index & 31u;
  const uint sg = thread_index >> 5u;

  const ulong stat_idx = ((head_slot + ulong(thread_index)) * ulong(M) + ulong(fused_row)) * 2ul;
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
    const ulong slot = (head_slot + ulong(s)) * ulong(M) + ulong(fused_row);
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

template <typename CacheElement, uint PerLane>
struct Qwen4SparseSimdDotV;

template <uint PerLane>
struct Qwen4SparseSimdDotV<int8_t, PerLane> {
  static inline float eval(
      thread const float* q_reg,
      thread float* v_reg,
      device const int8_t* k_pool,
      device const int8_t* v_pool,
      device const float* k_scales,
      device const float* v_scales,
      ulong sc_idx,
      ulong kv_off) {
    const float ks = k_scales[sc_idx];
    const float vs = v_scales[sc_idx];
    float dot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < PerLane; ++i) {
      const float kv = float(bfloat(float(k_pool[kv_off + ulong(i)]) * ks));
      v_reg[i] = float(bfloat(float(v_pool[kv_off + ulong(i)]) * vs));
      dot += q_reg[i] * kv;
    }
    return dot;
  }
};

template <uint PerLane>
struct Qwen4SparseSimdDotV<bfloat, PerLane> {
  static inline float eval(
      thread const float* q_reg,
      thread float* v_reg,
      device const bfloat* k_pool,
      device const bfloat* v_pool,
      device const float* k_scales,
      device const float* v_scales,
      ulong sc_idx,
      ulong kv_off) {
    (void)k_scales;
    (void)v_scales;
    (void)sc_idx;
    float dot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < PerLane; ++i) {
      const float kv = float(k_pool[kv_off + ulong(i)]);
      v_reg[i] = float(v_pool[kv_off + ulong(i)]);
      dot += q_reg[i] * kv;
    }
    return dot;
  }
};

template <typename CacheElement, uint Group, uint TileRows>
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
  constexpr uint D = kSparseHeadDim;
  constexpr uint PerLane = D / 32u; // 8
  constexpr uint AllRows = (1u << TileRows) - 1u;

  const uint q_head = group.x;
  const uint row = group.y;
  const uint query_heads = p.kv_heads * Group;
  if (q_head >= query_heads || row >= p.rows) {
    return;
  }
  const uint kv_head = q_head / Group;
  const uint g_idx = q_head % Group;
  const uint tile = row / TileRows;
  const uint local_row = row % TileRows;
  const uint tile_row0 = tile * TileRows;
  const uint active_rows = min(TileRows, p.rows - tile_row0);
  const uint causal_end = p.base + row + 1u;
  const uint count = qwen4_sparse_tile_count(counts_buf, p, tile, tile_row0, active_rows);

  device const bfloat* q_ptr = q_staged +
      ((ulong(kv_head) * ulong(p.chunk_stride) + ulong(row)) * ulong(Group) +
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

  const uint page_blocks = p.page_size >> 2u;
  const uint page_shift = metal::ctz(page_blocks);
  const uint page_mask = page_blocks - 1u;

  for (uint idx = sg; idx < count; idx += 8u) {
    const uint entry = list ? list[idx] : ((idx << 8u) | AllRows);
    if (!((entry >> local_row) & 1u)) {
      continue;
    }
    const uint block = entry >> 8u;
    const uint page_idx = block >> page_shift;
    if (page_idx >= p.max_pages) {
      continue;
    }
    const int pp = block_table[page_idx];
    if (pp < 0 || uint(pp) >= p.pool_blocks) {
      continue;
    }
    const uint phys_page = uint(pp);
    const uint tok0 = block * kSparseBlockTokens;
    const uint page_tok0 = (block & page_mask) * kSparseBlockTokens;
    for (uint off = 0u; off < kSparseBlockTokens; ++off) {
      if (tok0 + off >= causal_end) {
        break;
      }
      const ulong sc_idx =
          (ulong(phys_page) * ulong(kSparseKvHeads) + ulong(kv_head)) * ulong(p.page_size) +
          ulong(page_tok0 + off);
      const ulong kv_off = sc_idx * ulong(D) + ulong(lane * PerLane);
      float v_reg[PerLane];
      const float dot = Qwen4SparseSimdDotV<CacheElement, PerLane>::eval(
          q_reg, v_reg, k_pool, v_pool, k_scales, v_scales, sc_idx, kv_off);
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

inline float qwen4_qsa_rope_angle_u32(uint u, float inv_hi, float inv_lo) {
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  // Exact 8+24 bit split: both parts are exact in float32 for ALL u in [0, 2^32-1],
  // preserving low position bits above 2^24 while staying bit-identical for u < 2^24.
  const float p_hi = float(u & 0xFF000000u);
  const float p_lo = float(u & 0x00FFFFFFu);
  const float lo_term = metal::fma(p_lo, inv_hi, p_lo * inv_lo);
  const float corr = metal::fma(p_hi, inv_lo, lo_term);
  return metal::fma(p_hi, inv_hi, corr);
}

inline float qwen4_qsa_rope_angle_i32(int pos, float inv_hi, float inv_lo) {
  const bool neg = (pos < 0);
  const uint u = neg ? (0u - uint(pos)) : uint(pos);
  const float a = qwen4_qsa_rope_angle_u32(u, inv_hi, inv_lo);
  return neg ? -a : a;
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
    const float angle = qwen4_qsa_rope_angle_i32(pos, inv_freq_hi[j], inv_freq_lo[j]);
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

// Round-to-nearest-even FP8 E4M3FN encoder (matches MLX `fp8.h::fp8_e4m3` /
// `nc_fp8_e4m3_encode` and CUDA `kv_pack_f32x2_to_e4m3x2_rn`):
//   - NaN (positive or negative) -> 0x00 (never emits 0x7F/0xFF)
//   - Finite clamp to [-448.0f, 448.0f] (+Inf -> 0x7E, -Inf -> 0xFE)
//   - Exact round-to-nearest-even across normals and subnormals
//   - Zero magnitude (including -0.0f and negative underflow) -> 0x00
inline uint8_t qwen4_fp8_e4m3_encode(float v) {
  const uint32_t fp8_max = 543u << 21u;     // 448.0f (0x43E00000)
  const uint32_t denorm_mask = 141u << 23u; // 2^14   (0x46800000)
  uint32_t f_bits = as_type<uint32_t>(v);
  const uint32_t sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  if (f_bits > 0x7F800000u) {
    return 0x00u;
  }
  uint8_t bits;
  if (f_bits >= fp8_max) {
    bits = 0x7Eu;
  } else if (f_bits < (121u << 23u)) {
    f_bits = as_type<uint32_t>(
        as_type<float>(f_bits) + as_type<float>(denorm_mask));
    bits = static_cast<uint8_t>(f_bits - denorm_mask);
  } else {
    const uint8_t mant_odd = static_cast<uint8_t>((f_bits >> 20u) & 1u);
    f_bits += (static_cast<uint32_t>(7 - 127) << 23u) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<uint8_t>(f_bits >> 20u);
  }
  return (bits == 0u) ? 0x00u : static_cast<uint8_t>(bits | (sign >> 24u));
}

} // namespace

// Kernel 1: Fused Q/K RMSNorm + partial RoPE + Q staging + Paged Int8/BF16 KV write.
// Grid: (chunk_stride, num_q_heads + 4, 1), TG: (256, 1, 1).
//   head in 0..num_q_heads-1             -> Q heads -> q_staged[head/G, t, head%G, d]
//   head in num_q_heads..num_q_heads+1   -> K heads -> k_pool[phys_page, kv, page_off, d] (+ k_scales)
//   head in num_q_heads+2..num_q_heads+3 -> V heads -> v_pool[phys_page, kv, page_off, d] (+ v_scales)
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
  const uint num_q_heads = (p.num_q_heads != 0u) ? p.num_q_heads : 24u;
  const uint group_size = num_q_heads / kSparseKvHeads;
  const uint total_heads = num_q_heads + 2u * kSparseKvHeads;
  const uint t = tg_pos.x;
  const uint head = tg_pos.y;
  const uint d = tid;
  if (t >= p.chunk_stride || head >= total_heads) {
    return;
  }

  // Pad rows [rows .. chunk_stride) of q_staged to 0; skip KV write for pad rows.
  if (t >= p.rows) {
    if (head < num_q_heads) {
      const uint kv_h = head / group_size;
      const uint g_h = head % group_size;
      q_staged[((ulong(kv_h) * ulong(p.chunk_stride) + ulong(t)) * ulong(group_size) +
                ulong(g_h)) * ulong(kSparseHeadDim) + ulong(d)] = bfloat(0.0f);
    }
    return;
  }

  threadgroup float sg_buf[8];
  threadgroup bfloat tg_norm[kSparseHeadDim];

  const uint rope_dims = p.rope_dims;
  const uint half_rope = rope_dims >> 1u;
  const uint k_stride = (p.k_stride != 0u) ? p.k_stride : 512u;
  const uint v_stride = (p.v_stride != 0u) ? p.v_stride : 512u;
  const int rope_pos = int(p.base + t);

  if (head < num_q_heads) {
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
      bfloat c_v;
      bfloat s_v;
      if (p.has_cos_sin != 0u) {
        c_v = cos_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
        s_v = sin_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
      } else {
        const float angle =
            qwen4_qsa_rope_angle_u32(rope_pos, p.inv_freq_hi[j], p.inv_freq_lo[j]);
        c_v = bfloat(metal::precise::cos(angle));
        s_v = bfloat(metal::precise::sin(angle));
      }
      out_val = (d < half_rope) ? (a_v * c_v - b_v * s_v) : (b_v * c_v + a_v * s_v);
    }
    const uint kv_h = head / group_size;
    const uint g_h = head % group_size;
    q_staged[((ulong(kv_h) * ulong(p.chunk_stride) + ulong(t)) * ulong(group_size) +
              ulong(g_h)) * ulong(kSparseHeadDim) + ulong(d)] = out_val;
    return;
  }

  // Paged KV store for K (head num_q_heads..+1) and V (head num_q_heads+2..+3).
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
  const bool is_value = (head >= num_q_heads + kSparseKvHeads);
  const uint kv = is_value
      ? (head - num_q_heads - kSparseKvHeads)
      : (head - num_q_heads);
  const ulong scale_idx =
      (ulong(phys_page) * ulong(kSparseKvHeads) + ulong(kv)) * ulong(p.page_size) +
      ulong(page_off);

  bfloat kv_val;
  if (!is_value) {
    const float val = float(k_in[ulong(t) * ulong(k_stride) + ulong(kv) * 256ul + ulong(d)]);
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
      bfloat c_v;
      bfloat s_v;
      if (p.has_cos_sin != 0u) {
        c_v = cos_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
        s_v = sin_tbl[ulong(t) * ulong(half_rope) + ulong(j)];
      } else {
        const float angle =
            qwen4_qsa_rope_angle_u32(rope_pos, p.inv_freq_hi[j], p.inv_freq_lo[j]);
        c_v = bfloat(metal::precise::cos(angle));
        s_v = bfloat(metal::precise::sin(angle));
      }
      kv_val = (d < half_rope) ? (a_v * c_v - b_v * s_v) : (b_v * c_v + a_v * s_v);
    }
  } else {
    kv_val = v_in[ulong(t) * ulong(v_stride) + ulong(kv) * 256ul + ulong(d)];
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

// Kernel 2: Context-unbounded tile_rows-row union + tail block parity via 16 KiB TG slab bitmap.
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
  const uint tile_rows = (p.tile_rows != 0u) ? p.tile_rows : kSparseTileRows;
  const uint tile_row0 = tile * tile_rows;
  if (tile_row0 >= p.rows) {
    return;
  }
  const uint rows_in_tile = min(tile_rows, p.rows - tile_row0);

  threadgroup atomic_uint tg_mask[kSparseSlabWords];
  threadgroup uint sg_totals[8];
  threadgroup atomic_uint has_dup;
  if (tid == 0u) {
    atomic_store_explicit(&has_dup, 0u, memory_order_relaxed);
  }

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
            const uint bit = 1u << (((local_b & 3u) * 8u) + r);
            const uint prev = atomic_fetch_or_explicit(
                &tg_mask[local_b >> 2u],
                bit,
                memory_order_relaxed);
            if ((prev & bit) != 0u) {
              atomic_store_explicit(&has_dup, 1u, memory_order_relaxed);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    // Only emit `kSparseTileIndep` on the final slab when all slabs are verified
    // duplicate-free per row; tiles with duplicate selected IDs stay on the
    // deduplicated union path so softmax weights remain exact.
    if (p.indep_threshold > 0u &&
        slab_end == p.total_blocks &&
        (out_base + slab_total) > p.indep_threshold &&
        atomic_load_explicit(&has_dup, memory_order_relaxed) == 0u) {
      if (tid == 0u) {
        counts[tile] = kSparseTileIndep;
      }
      return;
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

#if __METAL_VERSION__ >= 400
// Kernel 3A: MPP Sparse/Dense Paged QSA Attention (Int8 KV).
//   G=12: 8 rows x 12 heads (M=96), N=32, 256 th, 27.4 KiB TG.
//   G=8:  4 rows x 8 heads  (M=32), N=32, 128 th, 15.2 KiB TG (2 TGs/core on Apple10).
// Grid: (kv_heads=2, total_tiles, split_count).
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
  threadgroup Qwen4SparseScratch<int8_t, 12u> scratch;
  qwen4_sparse_attn_split_impl<int8_t, 12u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, partials, statistics, p, scratch, group, thread_index);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_sparse_attn_q8_split_kv2_g8_d256(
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
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup Qwen4SparseG8Q8NaxScratch scratch;
  qwen4_sparse_attn_q8_g8_nax_impl(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, partials, statistics, p, scratch, group, thread_index, sg, lane);
}

// Kernel 3B: MPP Sparse/Dense Paged QSA Attention (BF16 KV).
//   G=12: 8 rows x 12 heads (M=96), N=16, 256 th, 18.2 KiB TG.
//   G=8:  4 rows x 8 heads  (M=32), N=64, D_split=128, 256 th, 29.7 KiB TG.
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
  threadgroup Qwen4SparseScratch<bfloat, 12u> scratch;
  qwen4_sparse_attn_split_impl<bfloat, 12u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, partials, statistics, p, scratch, group, thread_index);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_bf16_split_kv2_g8_d256(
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
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)k_scales;
  (void)v_scales;
  threadgroup Qwen4SparseG8Bf16NaxScratch scratch;
  qwen4_sparse_attn_bf16_g8_nax_impl(
      q_staged, k_pool, v_pool, block_table, entries, counts,
      qg, out, partials, statistics, p, scratch, group, thread_index, sg, lane);
}

// Kernel 3C: Per-tile independent-row fallback (MPP 128-thread, 1 TG per (kv_head, row))
// for sparse tiles whose multi-row union exceeded `p.indep_threshold`.
// Grid: (kv_heads=2, rows, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_sparse_attn_q8_indep_kv2_g8_d256(
    device bfloat* q_staged [[buffer(0)]],
    device const int8_t* k_pool [[buffer(1)]],
    device const int8_t* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const int* selected [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const int* query_ends [[buffer(10)]],
    constant Qwen4SparseAttnParams& p [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup Qwen4SparseIndepScratch<int8_t, 8u> scratch;
  qwen4_sparse_attn_indep_impl<int8_t, 8u, 4u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, selected, counts,
      qg, out, query_ends, p, scratch, group, thread_index);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_sparse_attn_bf16_indep_kv2_g8_d256(
    device bfloat* q_staged [[buffer(0)]],
    device const bfloat* k_pool [[buffer(1)]],
    device const bfloat* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const int* selected [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const int* query_ends [[buffer(10)]],
    constant Qwen4SparseAttnParams& p [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup Qwen4SparseIndepScratch<bfloat, 8u> scratch;
  qwen4_sparse_attn_indep_impl<bfloat, 8u, 4u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, selected, counts,
      qg, out, query_ends, p, scratch, group, thread_index);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_sparse_attn_q8_indep_kv2_g12_d256(
    device bfloat* q_staged [[buffer(0)]],
    device const int8_t* k_pool [[buffer(1)]],
    device const int8_t* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const int* selected [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const int* query_ends [[buffer(10)]],
    constant Qwen4SparseAttnParams& p [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup Qwen4SparseIndepScratch<int8_t, 12u> scratch;
  qwen4_sparse_attn_indep_impl<int8_t, 12u, 8u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, selected, counts,
      qg, out, query_ends, p, scratch, group, thread_index);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_sparse_attn_bf16_indep_kv2_g12_d256(
    device bfloat* q_staged [[buffer(0)]],
    device const bfloat* k_pool [[buffer(1)]],
    device const bfloat* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const int* selected [[buffer(6)]],
    device const uint* counts [[buffer(7)]],
    device const bfloat* qg [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const int* query_ends [[buffer(10)]],
    constant Qwen4SparseAttnParams& p [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup Qwen4SparseIndepScratch<bfloat, 12u> scratch;
  qwen4_sparse_attn_indep_impl<bfloat, 12u, 8u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, selected, counts,
      qg, out, query_ends, p, scratch, group, thread_index);
}
#endif // __METAL_VERSION__ >= 400

// Kernel 4: Split-K online-softmax reducer + fused `sigmoid(gate)` (`split_count > 1`).
// Grid: (kv_heads=2, M=tile_rows*G, total_tiles), TG: (256, 1, 1).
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
  threadgroup float weights[kSparseMaxSplits];
  threadgroup float group_max[8];
  qwen4_sparse_attn_reduce_impl<12u, 8u>(
      partials, statistics, counts, qg, out, p, weights, group_max, group, thread_index);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_reduce_kv2_g8_d256(
    device const float* partials [[buffer(0)]],
    device const float* statistics [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const bfloat* qg [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Qwen4SparseAttnParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup float weights[kSparseMaxSplits];
  threadgroup float group_max[8];
  qwen4_sparse_attn_reduce_impl<8u, 4u>(
      partials, statistics, counts, qg, out, p, weights, group_max, group, thread_index);
}

// Kernel 5A: Pure-SIMD fallback (Int8 KV) for non-NAX / non-Apple7 devices.
// Grid: (2*G, T, 1), TG: (256, 1, 1).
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
  qwen4_sparse_attn_simd_impl<int8_t, 12u, 8u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, p, tg_max, tg_sum, tg_o, group, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_q8_simd_kv2_g8_d256(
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
  qwen4_sparse_attn_simd_impl<int8_t, 8u, 4u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, p, tg_max, tg_sum, tg_o, group, sg, lane);
}

// Kernel 5B: Pure-SIMD fallback (BF16 KV) for non-NAX / non-Apple7 devices.
// Grid: (2*G, T, 1), TG: (256, 1, 1).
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
  qwen4_sparse_attn_simd_impl<bfloat, 12u, 8u>(
      q_staged, k_pool, v_pool, k_scales, v_scales, block_table, entries, counts,
      qg, out, p, tg_max, tg_sum, tg_o, group, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_sparse_attn_bf16_simd_kv2_g8_d256(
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
  qwen4_sparse_attn_simd_impl<bfloat, 8u, 4u>(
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
  const uint k_stride = (p.k_stride != 0u) ? p.k_stride : (p.num_kv_heads * D);
  const uint v_stride = (p.v_stride != 0u) ? p.v_stride : (p.num_kv_heads * D);

  bfloat kv_val;
  if (!is_value) {
    const ulong in_idx = ulong(t) * ulong(k_stride) + ulong(kv) * ulong(D) + ulong(tid);
    const float val = float(k_in[in_idx]);
    const bfloat nval = qwen4_qsa_rmsnorm_bf16(
        val, k_norm_w_raw, p.k_norm_is_bf16, p.eps, p.weight_offset, D,
        sg_buf, tid, lane, sg);
    kv_val = qwen4_qsa_apply_rope_bf16(
        nval, tg_norm, cos_tbl, sin_tbl, p.has_cos_sin, pos,
        p.inv_freq_hi, p.inv_freq_lo, t, p.rope_dims, tid);
  } else {
    const ulong in_idx = ulong(t) * ulong(v_stride) + ulong(kv) * ulong(D) + ulong(tid);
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

  const uint iq_stride = (p.iq_stride != 0u) ? p.iq_stride : (p.num_heads * D);
  const ulong in_idx = ulong(t) * ulong(iq_stride) + ulong(h) * ulong(D) + ulong(tid);
  const ulong out_idx = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(D) + ulong(tid);
  const float val = float(iq_raw[in_idx]);
  const bfloat nval = qwen4_qsa_rmsnorm_bf16(
      val, q_norm_w_raw, p.norm_w_is_bf16, p.eps, p.weight_offset, D,
      sg_buf, tid, lane, sg);
  const int pos = (p.has_cos_sin == 0u && p.rope_dims > 0u)
      ? ((p.has_positions != 0u) ? positions[t] : (p.base_pos + int(t)))
      : 0;
  iq_out[out_idx] = qwen4_qsa_apply_rope_bf16(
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
    device uchar* index_plane_raw [[buffer(8)]],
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

  const uint k_stride = (p.k_stride != 0u) ? p.k_stride : D;
  float sum = 0.0f;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint r = 0u; r < p.ratio; ++r) {
      const int src_row = (p.has_row_indices != 0u)
          ? row_indices[ulong(b) * ulong(p.ratio) + ulong(r)]
          : int(b * p.ratio + r);
      const float v = (src_row >= 0 && uint(src_row) < p.k_in_rows)
          ? float(k_rows[ulong(src_row) * ulong(k_stride) + ulong(tid)])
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
      const ulong dst_idx = ulong(slot) * ulong(D) + ulong(tid);
      if (p.plane_is_fp8 != 0u) {
        index_plane_raw[dst_idx] = qwen4_fp8_e4m3_encode(float(out_val));
      } else {
        reinterpret_cast<device bfloat*>(index_plane_raw)[dst_idx] = out_val;
      }
    }
  }
}

// Kernel 8b: Versioned tail-accepting QSA Block Indexer K-Pool + Norm + RoPE +
// Paged Index Store (`qwen4_block_indexer_k_pool_store_tail`).
// Eliminates `concatenate_many([pre_index_tail..., ik_rows])` by reading up to 3
// prepended `[1, D]` BF16 tail buffers (`buffer(10..12)`), with `tail_len` (0..=3)
// packed in bits `16..18` of `p.has_row_indices` (`p.has_row_indices & 1u` = row_indices flag).
// Grid: (num_blocks, 1, 1), TG: (head_dim, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_block_indexer_k_pool_store_tail(
    const device bfloat* k_rows [[buffer(0)]],
    const device int* row_indices [[buffer(1)]],
    const device uchar* k_norm_w_raw [[buffer(2)]],
    const device int* block_start_pos [[buffer(3)]],
    const device bfloat* cos_tbl [[buffer(4)]],
    const device bfloat* sin_tbl [[buffer(5)]],
    const device uchar* block_slots_raw [[buffer(6)]],
    device bfloat* out_keys [[buffer(7)]],
    device uchar* index_plane_raw [[buffer(8)]],
    constant Qwen4BlockIndexerKPoolParams& p [[buffer(9)]],
    const device bfloat* tail0 [[buffer(10)]],
    const device bfloat* tail1 [[buffer(11)]],
    const device bfloat* tail2 [[buffer(12)]],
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

  const bool has_row_idx = (p.has_row_indices & 1u) != 0u;
  const uint tail_len = (p.has_row_indices >> 16u) & 7u;
  const uint k_stride = (p.k_stride != 0u) ? p.k_stride : D;

  float sum = 0.0f;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint r = 0u; r < p.ratio; ++r) {
      const int src_row = has_row_idx
          ? row_indices[ulong(b) * ulong(p.ratio) + ulong(r)]
          : int(b * p.ratio + r);
      float v = 0.0f;
      if (src_row >= 0) {
        const uint urow = uint(src_row);
        if (urow < tail_len) {
          if (urow == 0u) {
            v = float(tail0[tid]);
          } else if (urow == 1u) {
            v = float(tail1[tid]);
          } else if (urow == 2u) {
            v = float(tail2[tid]);
          }
        } else {
          const uint k_idx = urow - tail_len;
          if (k_idx < p.k_in_rows) {
            v = float(k_rows[ulong(k_idx) * ulong(k_stride) + ulong(tid)]);
          }
        }
      }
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
      const ulong dst_idx = ulong(slot) * ulong(D) + ulong(tid);
      if (p.plane_is_fp8 != 0u) {
        index_plane_raw[dst_idx] = qwen4_fp8_e4m3_encode(float(out_val));
      } else {
        reinterpret_cast<device bfloat*>(index_plane_raw)[dst_idx] = out_val;
      }
    }
  }
}

// Capability marker exported by metallibs whose Qwen4 sparse QSA attention
// kernels honor dynamic `params.page_size` (including 4-token SSD KV pages)
// rather than hardcoded 32-token pages.
kernel void qwen4_sparse_qsa_varpage_v1(device uint* out [[buffer(0)]]) {
  out[0] = 1u;
}

// Capability marker exported by metallibs whose `qwen4_block_indexer_k_pool_store`
// and `qwen4_block_indexer_k_pool_store_tail` kernels honor `params.plane_is_fp8`
// and write 1-byte OCP E4M3FN index keys into `uint8` planes.
kernel void qwen4_block_indexer_k_pool_store_fp8_v1(device uint* out [[buffer(0)]]) {
  out[0] = 1u;
}
