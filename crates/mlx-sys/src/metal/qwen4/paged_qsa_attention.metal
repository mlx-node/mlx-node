// AOT Batched Paged QSA Attention kernel for Qwen3.8-Flash-Next (qwen4_exp).
// Compiled into `paged_attn.metallib` (0 JIT).
//
// Directly modeled on `qsa_attention.metal.inc`:
//   - 1024 threads per threadgroup (32 SIMD groups x 32 lanes).
//   - Grid: (total_rows, num_kv_heads, head_groups) -> 1 dispatch per QSA layer
//     across all L lanes (12 dispatches/wave for Flash-Next).
//   - Reads K/V directly from token-major paged pool
//     `[pool_blocks, num_kv_heads, page_size, D_SIZE]` (+ per-token FP32 scales
//     for int8 pools, with exact `bfloat(float(q) * scale)` dequantization),
//     eliminating intermediate `gather_window` K/V copies.
//   - Unified per-row dense (`dense_mode[row] != 0`, walks `0..query_end`) and
//     sparse (`dense_mode[row] == 0`, walks `selected_blocks[row, 0..topk]`
//     plus the incomplete tail block `[tail_start, query_end)`) execution.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct PagedQsaParams {
  uint32_t total_rows;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t gqa_factor;
  uint32_t head_groups;
  uint32_t page_size;
  uint32_t pool_blocks;
  uint32_t max_pages;
  uint32_t block_size;
  uint32_t topk_blocks;
  float scale;
  uint32_t pad;
};

template <typename KV_T, bool IS_INT8, int D_SIZE, int PER_THREAD>
inline bool load_paged_kv(
    int key_pos,
    uint kv_head,
    int lane_id,
    const device KV_T* k_pool,
    const device KV_T* v_pool,
    const device float* k_scales,
    const device float* v_scales,
    const device int* block_tables,
    uint simd_lid,
    constant PagedQsaParams& params,
    thread float (&kreg)[PER_THREAD],
    thread float (&vreg)[PER_THREAD]) {
  if (key_pos < 0 || lane_id < 0) {
    return false;
  }
  const uint page_idx = uint(key_pos) / params.page_size;
  if (page_idx >= params.max_pages) {
    return false;
  }
  const int phys_block =
      block_tables[ulong(lane_id) * ulong(params.max_pages) + ulong(page_idx)];
  if (phys_block < 0 || uint(phys_block) >= params.pool_blocks) {
    return false;
  }
  const uint page_off = uint(key_pos) - page_idx * params.page_size;
  const ulong si =
      (ulong(phys_block) * ulong(params.num_kv_heads) + ulong(kv_head)) *
          ulong(params.page_size) +
      ulong(page_off);
  const ulong ki = si * ulong(D_SIZE) + ulong(simd_lid) * ulong(PER_THREAD);
  if constexpr (IS_INT8) {
    const float ks = k_scales[si];
    const float vs = v_scales[si];
    for (int j = 0; j < PER_THREAD; ++j) {
      // Bit-exact match to gather_window_q8 / dequantize_kv_rows:
      // round product to bfloat before converting back to float.
      kreg[j] = float(bfloat(float(k_pool[ki + ulong(j)]) * ks));
      vreg[j] = float(bfloat(float(v_pool[ki + ulong(j)]) * vs));
    }
  } else {
    for (int j = 0; j < PER_THREAD; ++j) {
      kreg[j] = float(k_pool[ki + ulong(j)]);
      vreg[j] = float(v_pool[ki + ulong(j)]);
    }
  }
  return true;
}

template <typename KV_T, bool IS_INT8, int D_SIZE, int HEADS>
inline void paged_qsa_attention_impl(
    const device bfloat* queries,
    const device KV_T* k_pool,
    const device KV_T* v_pool,
    const device float* k_scales,
    const device float* v_scales,
    const device int* block_tables,
    const device int* row_to_lane,
    const device int* query_ends,
    const device int* selected_blocks,
    const device int* dense_mode,
    device bfloat* out,
    constant PagedQsaParams& params,
    threadgroup float* outputs,
    threadgroup float* max_scores,
    threadgroup float* sum_exp_scores,
    uint3 tg_pos,
    uint simd_gid,
    uint simd_lid) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D_SIZE / BD;
  constexpr int v_per_thread = D_SIZE / BD;

  const uint row = tg_pos.x;
  const uint kv_head = tg_pos.y;
  const uint head_group = tg_pos.z;
  if (row >= params.total_rows || kv_head >= params.num_kv_heads ||
      head_group >= params.head_groups) {
    return;
  }

  typedef float U;
  thread U q[HEADS][qk_per_thread];
  thread U o[HEADS][v_per_thread];
  thread U max_score[HEADS];
  thread U sum_exp_score[HEADS];

  const int gqa = int(params.gqa_factor);
  const int first_head = int(head_group) * HEADS;
  const int lane_id = row_to_lane[row];
  const int query_end = query_ends[row];
  const bool is_dense = dense_mode[row] != 0;

  const U s = U(params.scale);
  for (int h = 0; h < HEADS; ++h) {
    const int q_head_idx = int(kv_head) * gqa + min(first_head + h, gqa - 1);
    const ulong q_off =
        (ulong(q_head_idx) * ulong(params.total_rows) + ulong(row)) *
            ulong(D_SIZE) +
        ulong(simd_lid) * ulong(qk_per_thread);
    const device bfloat* qptr = queries + q_off;
    for (int i = 0; i < qk_per_thread; ++i) {
      q[h][i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
      o[h][i] = 0;
    }
    max_score[h] = -3.4028234663852886e38f;
    sum_exp_score[h] = 0;
  }

  U kreg[qk_per_thread];
  U vreg[v_per_thread];

  if (is_dense) {
    for (int key_pos = int(simd_gid); key_pos < query_end; key_pos += BN) {
      const bool valid = load_paged_kv<KV_T, IS_INT8, D_SIZE, qk_per_thread>(
          key_pos,
          kv_head,
          lane_id,
          k_pool,
          v_pool,
          k_scales,
          v_scales,
          block_tables,
          simd_lid,
          params,
          kreg,
          vreg);
      for (int h = 0; h < HEADS; ++h) {
        U score = -3.4028234663852886e38f;
        if (valid) {
          score = 0;
          for (int j = 0; j < qk_per_thread; ++j) {
            score += q[h][j] * kreg[j];
          }
          score = simd_sum(score);
        }
        U new_max = max(max_score[h], score);
        U factor = fast::exp(max_score[h] - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score[h] = new_max;
        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
        if (valid) {
          for (int j = 0; j < v_per_thread; ++j) {
            o[h][j] = o[h][j] * factor + exp_score * vreg[j];
          }
        } else {
          for (int j = 0; j < v_per_thread; ++j) {
            o[h][j] *= factor;
          }
        }
      }
    }
  } else {
    const int block_size = int(params.block_size);
    const int selected_length = int(params.topk_blocks) * block_size;
    const ulong blocks_offset = ulong(row) * ulong(params.topk_blocks);

    for (int selected_idx = int(simd_gid); selected_idx < selected_length;
         selected_idx += BN) {
      const int block_slot = selected_idx / block_size;
      const int block_offset = selected_idx - block_slot * block_size;
      const int block_idx = selected_blocks[blocks_offset + ulong(block_slot)];
      const int key_pos = block_idx * block_size + block_offset;
      bool valid = block_idx >= 0 && key_pos < query_end;
      if (valid) {
        valid = load_paged_kv<KV_T, IS_INT8, D_SIZE, qk_per_thread>(
            key_pos,
            kv_head,
            lane_id,
            k_pool,
            v_pool,
            k_scales,
            v_scales,
            block_tables,
            simd_lid,
            params,
            kreg,
            vreg);
      }
      for (int h = 0; h < HEADS; ++h) {
        U score = -3.4028234663852886e38f;
        if (valid) {
          score = 0;
          for (int j = 0; j < qk_per_thread; ++j) {
            score += q[h][j] * kreg[j];
          }
          score = simd_sum(score);
        }
        U new_max = max(max_score[h], score);
        U factor = fast::exp(max_score[h] - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score[h] = new_max;
        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
        if (valid) {
          for (int j = 0; j < v_per_thread; ++j) {
            o[h][j] = o[h][j] * factor + exp_score * vreg[j];
          }
        } else {
          for (int j = 0; j < v_per_thread; ++j) {
            o[h][j] *= factor;
          }
        }
      }
    }

    const int tail_start = (query_end / block_size) * block_size;
    for (int tail_pos = tail_start + int(simd_gid); tail_pos < query_end;
         tail_pos += BN) {
      if (load_paged_kv<KV_T, IS_INT8, D_SIZE, qk_per_thread>(
              tail_pos,
              kv_head,
              lane_id,
              k_pool,
              v_pool,
              k_scales,
              v_scales,
              block_tables,
              simd_lid,
              params,
              kreg,
              vreg)) {
        for (int h = 0; h < HEADS; ++h) {
          U score = 0;
          for (int j = 0; j < qk_per_thread; ++j) {
            score += q[h][j] * kreg[j];
          }
          score = simd_sum(score);
          U new_max = max(max_score[h], score);
          U factor = fast::exp(max_score[h] - new_max);
          U exp_score = fast::exp(score - new_max);
          max_score[h] = new_max;
          sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
          for (int j = 0; j < v_per_thread; ++j) {
            o[h][j] = o[h][j] * factor + exp_score * vreg[j];
          }
        }
      }
    }
  }

  // Merge 32 SIMD-group partial online softmax states through threadgroup SRAM.
  for (int h = 0; h < HEADS; ++h) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lid == 0) {
      max_scores[simd_gid] = max_score[h];
      sum_exp_scores[simd_gid] = sum_exp_score[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    U lane_max = max_scores[simd_lid];
    U new_max = simd_max(lane_max);
    U factor = fast::exp(lane_max - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
      outputs[simd_lid * BD + simd_gid] = o[h][i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[h][i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
      o[h][i] = total_sum == 0 ? U(0) : (o[h][i] / total_sum);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0 && first_head + h < gqa) {
      const int q_head_idx = int(kv_head) * gqa + first_head + h;
      const ulong out_off =
          (ulong(q_head_idx) * ulong(params.total_rows) + ulong(row)) *
              ulong(D_SIZE) +
          ulong(simd_gid) * ulong(v_per_thread);
      device bfloat* optr = out + out_off;
      for (int i = 0; i < v_per_thread; ++i) {
        optr[i] = static_cast<bfloat>(o[h][i]);
      }
    }
  }
}

#define DEFINE_PAGED_QSA_KERNEL(NAME, KV_T, IS_INT8, D_SIZE, HEADS)          \
  [[kernel]] void NAME(                                                       \
      const device bfloat* queries [[buffer(0)]],                             \
      const device KV_T* k_pool [[buffer(1)]],                                \
      const device KV_T* v_pool [[buffer(2)]],                                \
      const device float* k_scales [[buffer(3)]],                             \
      const device float* v_scales [[buffer(4)]],                             \
      const device int* block_tables [[buffer(5)]],                           \
      const device int* row_to_lane [[buffer(6)]],                            \
      const device int* query_ends [[buffer(7)]],                             \
      const device int* selected_blocks [[buffer(8)]],                        \
      const device int* dense_mode [[buffer(9)]],                             \
      device bfloat* out [[buffer(10)]],                                      \
      constant PagedQsaParams& params [[buffer(11)]],                         \
      uint3 tg_pos [[threadgroup_position_in_grid]],                          \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    threadgroup float outputs[32 * 32];                                       \
    threadgroup float max_scores[32];                                         \
    threadgroup float sum_exp_scores[32];                                     \
    paged_qsa_attention_impl<KV_T, IS_INT8, D_SIZE, HEADS>(                   \
        queries, k_pool, v_pool, k_scales, v_scales, block_tables,            \
        row_to_lane, query_ends, selected_blocks, dense_mode, out, params,    \
        outputs, max_scores, sum_exp_scores, tg_pos, simd_gid, simd_lid);     \
  }

DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_int8_h2, char, true, 256, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_int8_h1, char, true, 256, 1)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_bf16_h2, bfloat, false, 256, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_bf16_h1, bfloat, false, 256, 1)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_int8_h2, char, true, 128, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_int8_h1, char, true, 128, 1)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_bf16_h2, bfloat, false, 128, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_bf16_h1, bfloat, false, 128, 1)
