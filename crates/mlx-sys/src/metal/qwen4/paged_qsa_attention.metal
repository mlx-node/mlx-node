// AOT Batched Paged QSA Attention kernels for Qwen3.8-Flash-Next (qwen4_exp).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Upgrades:
//   - Vectorized `char8`/`char4` (INT8) and `ushort4` (BF16) paged KV loads.
//   - 256-thread (8-SG) `h2` split-K kernels (`qwen4_paged_qsa_attn_splitk_h2_{bf16,q8}`
//     and D=128 variants) + `qwen4_paged_qsa_attn_reduce`: fits ALL Apple7-10+ GPUs
//     with full GQA=2 sharing, saturates wide GPUs at M=1..4 via dynamic `k_splits`,
//     and skips Stage 2 completely when `k_splits == 1`.
//   - Optional WS3 solo verify tree mask (`tree_ancestors` / `tree_anchors`):
//     filters `key_pos >= tree_anchor` by `((anc >> (key_pos - anchor)) & 1u)`
//     in both dense and sparse tail loops, preserving pre-tree tail visibility.
//   - Retains legacy 1024-thread `qwen4_paged_qsa_attn_d*` entry points (now with
//     vectorized KV loads) for backward compatibility.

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
  float    scale;
  uint32_t k_splits;       // 1..16
  uint32_t has_tree_mask;  // 0 = normal causal, 1 = apply tree_ancestors/tree_anchors
  uint32_t head_dim;       // 128 or 256 (used by reduce kernel)
  uint32_t _pad0;          // gated kernels only: gate row stride in elements (0 -> auto)
  uint32_t _pad1;          // gated kernels only: 0 = interleaved qg [M, H, 2, D], 1 = packed gate [M, H, D], 2 = sliced qg[..., D:2*D]
};

// Bit-exact match for MLX's `unary_ops.h::Sigmoid` on `bfloat16_t`
// (matches `math::attention_output` -> `Activations::sigmoid_mul_compiled`).
inline bfloat paged_qsa_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(metal::abs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat y = bfloat(1) / (bfloat(1) + ex);
  return (x < bfloat(0)) ? y : (bfloat(1) - y);
}

inline ulong paged_qsa_gate_index(
    uint row,
    uint q_head,
    uint d,
    uint D,
    constant PagedQsaParams& params) {
  if (params._pad1 == 1u) {
    const uint stride = (params._pad0 != 0u) ? params._pad0 : (params.num_q_heads * D);
    return ulong(row) * ulong(stride) + ulong(q_head) * ulong(D) + ulong(d);
  }
  if (params._pad1 == 2u) {
    const uint stride = (params._pad0 != 0u) ? params._pad0 : (params.num_q_heads * 2u * D);
    return ulong(row) * ulong(stride) + ulong(q_head) * ulong(2u * D) + ulong(d);
  }
  const uint stride = (params._pad0 != 0u) ? params._pad0 : (params.num_q_heads * 2u * D);
  return ulong(row) * ulong(stride) + ulong(q_head) * ulong(2u * D) + ulong(D) + ulong(d);
}

// Upper-bit encoding of `tree_ancestors[row]` (when `has_tree_mask != 0`):
//   - bits 0..15:  tree token visibility for `key_pos in [anchor, anchor + 16)`
//   - bits 16..30: pre-tree tail visibility for `key_pos in [tail_start, anchor)`
//                  when bit 31 (`0x80000000u`) is set
//   - bit 31:      `HAS_PRE_TAIL_MASK` (0 = attend all `key_pos < anchor`,
//                  1 = filter `[tail_start, anchor)` via bits `16..30`)
inline bool tree_key_visible(int key_pos, uint anc_mask, int anchor, int tail_start) {
  if (anc_mask == 0u) {
    return true;
  }
  if (key_pos < anchor) {
    if ((anc_mask & 0x80000000u) == 0u || key_pos < tail_start) {
      return true;
    }
    const uint pre_rel = uint(key_pos - tail_start);
    return pre_rel < 15u && ((anc_mask >> (16u + pre_rel)) & 1u) != 0u;
  }
  const uint rel = uint(key_pos - anchor);
  const uint max_rel = ((anc_mask & 0x80000000u) != 0u) ? 16u : 32u;
  return rel < max_rel && ((anc_mask >> rel) & 1u) != 0u;
}

inline bool resolve_paged_kv_index(
    int key_pos,
    uint kv_head,
    int lane_id,
    const device int* block_tables,
    uint simd_lid,
    constant PagedQsaParams& params,
    int per_thread,
    int d_size,
    thread ulong& si,
    thread ulong& ki) {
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
  si = (ulong(phys_block) * ulong(params.num_kv_heads) + ulong(kv_head)) *
           ulong(params.page_size) +
       ulong(page_off);
  ki = si * ulong(d_size) + ulong(simd_lid) * ulong(per_thread);
  return true;
}

template <typename KV_T, bool IS_INT8, int PER_THREAD>
inline void load_paged_one(
    const device KV_T* pool,
    const device float* scales,
    ulong si,
    ulong ki,
    thread float (&reg)[PER_THREAD]) {
  if constexpr (IS_INT8) {
    const float sc = scales[si];
    if constexpr (PER_THREAD == 8) {
      const char4 c0 = *reinterpret_cast<const device char4*>(pool + ki);
      const char4 c1 = *reinterpret_cast<const device char4*>(pool + ki + 4ul);
      // Bit-exact match to gather_window_q8 / dequantize_kv_rows:
      // round product to bfloat before converting back to float.
      reg[0] = float(bfloat(float(c0.x) * sc));
      reg[1] = float(bfloat(float(c0.y) * sc));
      reg[2] = float(bfloat(float(c0.z) * sc));
      reg[3] = float(bfloat(float(c0.w) * sc));
      reg[4] = float(bfloat(float(c1.x) * sc));
      reg[5] = float(bfloat(float(c1.y) * sc));
      reg[6] = float(bfloat(float(c1.z) * sc));
      reg[7] = float(bfloat(float(c1.w) * sc));
    } else if constexpr (PER_THREAD == 4) {
      const char4 c0 = *reinterpret_cast<const device char4*>(pool + ki);
      reg[0] = float(bfloat(float(c0.x) * sc));
      reg[1] = float(bfloat(float(c0.y) * sc));
      reg[2] = float(bfloat(float(c0.z) * sc));
      reg[3] = float(bfloat(float(c0.w) * sc));
    } else {
      for (int j = 0; j < PER_THREAD; ++j) {
        reg[j] = float(bfloat(float(pool[ki + ulong(j)]) * sc));
      }
    }
  } else {
    if constexpr (PER_THREAD == 8) {
      const ushort4 u0 = *reinterpret_cast<const device ushort4*>(pool + ki);
      const ushort4 u1 = *reinterpret_cast<const device ushort4*>(pool + ki + 4ul);
      const float4 f0 = float4(as_type<bfloat4>(u0));
      const float4 f1 = float4(as_type<bfloat4>(u1));
      reg[0] = f0.x; reg[1] = f0.y; reg[2] = f0.z; reg[3] = f0.w;
      reg[4] = f1.x; reg[5] = f1.y; reg[6] = f1.z; reg[7] = f1.w;
    } else if constexpr (PER_THREAD == 4) {
      const ushort4 u0 = *reinterpret_cast<const device ushort4*>(pool + ki);
      const float4 f0 = float4(as_type<bfloat4>(u0));
      reg[0] = f0.x; reg[1] = f0.y; reg[2] = f0.z; reg[3] = f0.w;
    } else {
      for (int j = 0; j < PER_THREAD; ++j) {
        reg[j] = float(pool[ki + ulong(j)]);
      }
    }
  }
}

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
    if constexpr (PER_THREAD == 8) {
      const char4 k0 = *reinterpret_cast<const device char4*>(k_pool + ki);
      const char4 k1 = *reinterpret_cast<const device char4*>(k_pool + ki + 4ul);
      const char4 v0 = *reinterpret_cast<const device char4*>(v_pool + ki);
      const char4 v1 = *reinterpret_cast<const device char4*>(v_pool + ki + 4ul);
      // Bit-exact match to gather_window_q8 / dequantize_kv_rows:
      // round product to bfloat before converting back to float.
      kreg[0] = float(bfloat(float(k0.x) * ks));
      kreg[1] = float(bfloat(float(k0.y) * ks));
      kreg[2] = float(bfloat(float(k0.z) * ks));
      kreg[3] = float(bfloat(float(k0.w) * ks));
      kreg[4] = float(bfloat(float(k1.x) * ks));
      kreg[5] = float(bfloat(float(k1.y) * ks));
      kreg[6] = float(bfloat(float(k1.z) * ks));
      kreg[7] = float(bfloat(float(k1.w) * ks));
      vreg[0] = float(bfloat(float(v0.x) * vs));
      vreg[1] = float(bfloat(float(v0.y) * vs));
      vreg[2] = float(bfloat(float(v0.z) * vs));
      vreg[3] = float(bfloat(float(v0.w) * vs));
      vreg[4] = float(bfloat(float(v1.x) * vs));
      vreg[5] = float(bfloat(float(v1.y) * vs));
      vreg[6] = float(bfloat(float(v1.z) * vs));
      vreg[7] = float(bfloat(float(v1.w) * vs));
    } else if constexpr (PER_THREAD == 4) {
      const char4 k0 = *reinterpret_cast<const device char4*>(k_pool + ki);
      const char4 v0 = *reinterpret_cast<const device char4*>(v_pool + ki);
      kreg[0] = float(bfloat(float(k0.x) * ks));
      kreg[1] = float(bfloat(float(k0.y) * ks));
      kreg[2] = float(bfloat(float(k0.z) * ks));
      kreg[3] = float(bfloat(float(k0.w) * ks));
      vreg[0] = float(bfloat(float(v0.x) * vs));
      vreg[1] = float(bfloat(float(v0.y) * vs));
      vreg[2] = float(bfloat(float(v0.z) * vs));
      vreg[3] = float(bfloat(float(v0.w) * vs));
    } else {
      for (int j = 0; j < PER_THREAD; ++j) {
        kreg[j] = float(bfloat(float(k_pool[ki + ulong(j)]) * ks));
        vreg[j] = float(bfloat(float(v_pool[ki + ulong(j)]) * vs));
      }
    }
  } else {
    if constexpr (PER_THREAD == 8) {
      const ushort4 k0 = *reinterpret_cast<const device ushort4*>(k_pool + ki);
      const ushort4 k1 = *reinterpret_cast<const device ushort4*>(k_pool + ki + 4ul);
      const ushort4 v0 = *reinterpret_cast<const device ushort4*>(v_pool + ki);
      const ushort4 v1 = *reinterpret_cast<const device ushort4*>(v_pool + ki + 4ul);
      const float4 kf0 = float4(as_type<bfloat4>(k0));
      const float4 kf1 = float4(as_type<bfloat4>(k1));
      const float4 vf0 = float4(as_type<bfloat4>(v0));
      const float4 vf1 = float4(as_type<bfloat4>(v1));
      kreg[0] = kf0.x; kreg[1] = kf0.y; kreg[2] = kf0.z; kreg[3] = kf0.w;
      kreg[4] = kf1.x; kreg[5] = kf1.y; kreg[6] = kf1.z; kreg[7] = kf1.w;
      vreg[0] = vf0.x; vreg[1] = vf0.y; vreg[2] = vf0.z; vreg[3] = vf0.w;
      vreg[4] = vf1.x; vreg[5] = vf1.y; vreg[6] = vf1.z; vreg[7] = vf1.w;
    } else if constexpr (PER_THREAD == 4) {
      const ushort4 k0 = *reinterpret_cast<const device ushort4*>(k_pool + ki);
      const ushort4 v0 = *reinterpret_cast<const device ushort4*>(v_pool + ki);
      const float4 kf0 = float4(as_type<bfloat4>(k0));
      const float4 vf0 = float4(as_type<bfloat4>(v0));
      kreg[0] = kf0.x; kreg[1] = kf0.y; kreg[2] = kf0.z; kreg[3] = kf0.w;
      vreg[0] = vf0.x; vreg[1] = vf0.y; vreg[2] = vf0.z; vreg[3] = vf0.w;
    } else {
      for (int j = 0; j < PER_THREAD; ++j) {
        kreg[j] = float(k_pool[ki + ulong(j)]);
        vreg[j] = float(v_pool[ki + ulong(j)]);
      }
    }
  }
  return true;
}

// ============================================================================
// 1. 256-Thread (8-SG) Split-K + Optional WS3 Tree Mask Paged QSA Attention
//    Grid: (total_rows, num_kv_heads * head_groups, k_splits), TG: (256, 1, 1)
// ============================================================================

template <typename KV_T, bool IS_INT8>
inline void paged_qsa_h4_accum_key(
    ulong si,
    ulong ki,
    const device KV_T* k_pool,
    const device KV_T* v_pool,
    const device float* k_scales,
    const device float* v_scales,
    float scale,
    const thread bfloat4 (&q)[4][2],
    thread float (&kvreg)[8],
    thread float (&o)[4][8],
    thread float (&max_score)[4],
    thread float (&sum_exp_score)[4]) {
  // Split K then V into ONE shared kvreg[8] (halves KV register pressure vs
  // holding kreg[8] + vreg[8] simultaneously) while keeping Q packed in bfloat4
  // (16 32-bit regs for 4 heads × D=256).
  load_paged_one<KV_T, IS_INT8, 8>(k_pool, k_scales, si, ki, kvreg);
  thread float scores[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const float4 q0 = float4(q[h][0]);
    const float4 q1 = float4(q[h][1]);
    float score =
        q0.x * kvreg[0] + q0.y * kvreg[1] + q0.z * kvreg[2] + q0.w * kvreg[3] +
        q1.x * kvreg[4] + q1.y * kvreg[5] + q1.z * kvreg[6] + q1.w * kvreg[7];
    scores[h] = simd_sum(score) * scale;
  }

  load_paged_one<KV_T, IS_INT8, 8>(v_pool, v_scales, si, ki, kvreg);
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const float score = scores[h];
    const float new_max = max(max_score[h], score);
    const float factor =
        (sum_exp_score[h] > 0.0f) ? fast::exp(max_score[h] - new_max) : 0.0f;
    const float exp_score = fast::exp(score - new_max);
    max_score[h] = new_max;
    sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[h][j] = o[h][j] * factor + exp_score * kvreg[j];
    }
  }
}

template <typename KV_T, bool IS_INT8, bool HasGate>
inline void paged_qsa_splitk_h4_impl(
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
    const device uint* tree_ancestors,
    const device int* tree_anchors,
    device bfloat* out,
    device float* partial_o,
    device float* partial_ml,
    const device bfloat* gate_buf,
    constant PagedQsaParams& params,
    threadgroup float* outputs,
    threadgroup float* max_scores,
    threadgroup float* sum_exp_scores,
    uint3 tg_pos,
    uint tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int D_SIZE = 256;
  constexpr int HEADS = 4;
  constexpr int BN = 8;
  constexpr int PER_THREAD = 8;

  const uint row = tg_pos.x;
  const uint kv_head = tg_pos.y / params.head_groups;
  const uint head_group = tg_pos.y - kv_head * params.head_groups;
  const uint split_idx = tg_pos.z;
  if (row >= params.total_rows || kv_head >= params.num_kv_heads ||
      head_group >= params.head_groups || split_idx >= params.k_splits) {
    return;
  }

  typedef float U;
  thread bfloat4 q[HEADS][2];
  thread U o[HEADS][PER_THREAD];
  thread U max_score[HEADS];
  thread U sum_exp_score[HEADS];
  thread U kvreg[PER_THREAD];

  const int gqa = int(params.gqa_factor);
  const int first_head = int(head_group) * HEADS;
  const int lane_id = row_to_lane[row];
  const int query_end = query_ends[row];
  const bool is_dense = dense_mode[row] != 0;
  const uint anc_mask = (params.has_tree_mask != 0u) ? tree_ancestors[row] : 0u;
  const int anchor = (params.has_tree_mask != 0u) ? tree_anchors[row] : 0;
  const U s = U(params.scale);

  for (int h = 0; h < HEADS; ++h) {
    const int q_head_idx = int(kv_head) * gqa + min(first_head + h, gqa - 1);
    const ulong q_off =
        (ulong(q_head_idx) * ulong(params.total_rows) + ulong(row)) *
            ulong(D_SIZE) +
        ulong(simd_lid) * ulong(PER_THREAD);
    const device bfloat* qptr = queries + q_off;
    q[h][0] = as_type<bfloat4>(*reinterpret_cast<const device ushort4*>(qptr));
    q[h][1] = as_type<bfloat4>(*reinterpret_cast<const device ushort4*>(qptr + 4ul));
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
      o[h][i] = 0.0f;
    }
    max_score[h] = -3.4028234663852886e38f;
    sum_exp_score[h] = 0.0f;
  }

  const uint k_splits = max(1u, params.k_splits);

  if (is_dense) {
    const int k_start = int((ulong(split_idx) * ulong(max(query_end, 0))) / ulong(k_splits));
    const int k_end = int((ulong(split_idx + 1u) * ulong(max(query_end, 0))) / ulong(k_splits));
    for (int key_pos = k_start + int(simd_gid); key_pos < k_end; key_pos += BN) {
      ulong si = 0ul;
      ulong ki = 0ul;
      if (tree_key_visible(key_pos, anc_mask, anchor, anchor) &&
          resolve_paged_kv_index(
              key_pos, kv_head, lane_id, block_tables, simd_lid, params, PER_THREAD, D_SIZE,
              si, ki)) {
        paged_qsa_h4_accum_key<KV_T, IS_INT8>(
            si, ki, k_pool, v_pool, k_scales, v_scales, s, q, kvreg, o,
            max_score, sum_exp_score);
      }
    }
  } else {
    const int block_size = int(params.block_size);
    const int tail_base_pos = (anc_mask != 0u) ? anchor : query_end;
    const int tail_start = (max(tail_base_pos, 0) / block_size) * block_size;
    const ulong blocks_offset = ulong(row) * ulong(params.topk_blocks);
    const uint blk_start = (split_idx * params.topk_blocks) / k_splits;
    const uint blk_end = ((split_idx + 1u) * params.topk_blocks) / k_splits;
    const int sel_start = int(blk_start) * block_size;
    const int sel_end = int(blk_end) * block_size;

    for (int selected_idx = sel_start + int(simd_gid); selected_idx < sel_end;
         selected_idx += BN) {
      const int block_slot = selected_idx / block_size;
      const int block_offset = selected_idx - block_slot * block_size;
      const int block_idx = selected_blocks[blocks_offset + ulong(block_slot)];
      const int key_pos = block_idx * block_size + block_offset;
      ulong si = 0ul;
      ulong ki = 0ul;
      if (block_idx >= 0 && key_pos < query_end &&
          tree_key_visible(key_pos, anc_mask, anchor, tail_start) &&
          resolve_paged_kv_index(
              key_pos, kv_head, lane_id, block_tables, simd_lid, params, PER_THREAD, D_SIZE,
              si, ki)) {
        paged_qsa_h4_accum_key<KV_T, IS_INT8>(
            si, ki, k_pool, v_pool, k_scales, v_scales, s, q, kvreg, o,
            max_score, sum_exp_score);
      }
    }

    if (split_idx + 1u == k_splits) {
      for (int tail_pos = tail_start + int(simd_gid); tail_pos < query_end;
           tail_pos += BN) {
        ulong si = 0ul;
        ulong ki = 0ul;
        if (tree_key_visible(tail_pos, anc_mask, anchor, tail_start) &&
            resolve_paged_kv_index(
                tail_pos, kv_head, lane_id, block_tables, simd_lid, params, PER_THREAD, D_SIZE,
                si, ki)) {
          paged_qsa_h4_accum_key<KV_T, IS_INT8>(
              si, ki, k_pool, v_pool, k_scales, v_scales, s, q, kvreg, o,
              max_score, sum_exp_score);
        }
      }
    }
  }

  // Merge 8 SIMD-group partial online softmax states reusing the 8,256 B scratchpad.
  for (int h = 0; h < HEADS; ++h) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lid == 0u) {
      max_scores[simd_gid] = max_score[h];
      sum_exp_scores[simd_gid] = sum_exp_score[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const U lane_l = (simd_lid < uint(BN)) ? sum_exp_scores[simd_lid] : U(0);
    const U lane_m = (lane_l > U(0)) ? max_scores[simd_lid] : -3.4028234663852886e38f;
    const U new_max = simd_max(lane_m);
    const U lane_fac = (lane_l > U(0)) ? fast::exp(max_scores[simd_lid] - new_max) : U(0);
    const U total_sum = simd_sum(lane_l * lane_fac);

    const U sg_fac = (sum_exp_score[h] > U(0)) ? fast::exp(max_score[h] - new_max) : U(0);
    const uint d_base = simd_lid * uint(PER_THREAD);
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
      outputs[simd_gid * uint(D_SIZE) + d_base + uint(i)] = o[h][i] * sg_fac;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(D_SIZE) && first_head + h < gqa) {
      U acc = U(0);
#pragma unroll
      for (uint g = 0u; g < uint(BN); ++g) {
        acc += outputs[g * uint(D_SIZE) + tid];
      }
      const int q_head_idx = int(kv_head) * gqa + first_head + h;
      if (k_splits == 1u) {
        const U val = (total_sum > U(0)) ? (acc / total_sum) : U(0);
        if (HasGate) {
          const bfloat attn_bf = static_cast<bfloat>(val);
          const ulong g_idx = paged_qsa_gate_index(
              row, uint(q_head_idx), tid, uint(D_SIZE), params);
          const ulong out_off =
              (ulong(row) * ulong(params.num_q_heads) + ulong(q_head_idx)) * ulong(D_SIZE) +
              ulong(tid);
          out[out_off] = attn_bf * paged_qsa_sigmoid_bf16(gate_buf[g_idx]);
        } else {
          const ulong out_off =
              (ulong(q_head_idx) * ulong(params.total_rows) + ulong(row)) * ulong(D_SIZE) +
              ulong(tid);
          out[out_off] = static_cast<bfloat>(val);
        }
      } else {
        const ulong slot =
            (ulong(row) * ulong(params.num_q_heads) + ulong(q_head_idx)) * ulong(k_splits) +
            ulong(split_idx);
        partial_o[slot * ulong(D_SIZE) + ulong(tid)] = acc;
        if (tid == 0u) {
          partial_ml[slot * 2ul + 0ul] =
              (total_sum > U(0)) ? new_max : -3.4028234663852886e38f;
          partial_ml[slot * 2ul + 1ul] = total_sum;
        }
      }
    }
  }
}

template <typename KV_T, bool IS_INT8, int D_SIZE, int HEADS, bool HasGate = false>
inline void paged_qsa_splitk_impl(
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
    const device uint* tree_ancestors,
    const device int* tree_anchors,
    device bfloat* out,
    device float* partial_o,
    device float* partial_ml,
    const device bfloat* gate_buf,
    constant PagedQsaParams& params,
    threadgroup float* outputs,
    threadgroup float* max_scores,
    threadgroup float* sum_exp_scores,
    uint3 tg_pos,
    uint tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int BN = 8;
  constexpr int BD = 32;
  constexpr int PER_THREAD = D_SIZE / BD;

  if constexpr (HEADS == 4 && D_SIZE == 256) {
    paged_qsa_splitk_h4_impl<KV_T, IS_INT8, HasGate>(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables,
        row_to_lane, query_ends, selected_blocks, dense_mode,
        tree_ancestors, tree_anchors, out, partial_o, partial_ml, gate_buf,
        params, outputs, max_scores, sum_exp_scores, tg_pos, tid, simd_gid,
        simd_lid);
    return;
  }

  const uint row = tg_pos.x;
  const uint kv_head = tg_pos.y / params.head_groups;
  const uint head_group = tg_pos.y - kv_head * params.head_groups;
  const uint split_idx = tg_pos.z;
  if (row >= params.total_rows || kv_head >= params.num_kv_heads ||
      head_group >= params.head_groups || split_idx >= params.k_splits) {
    return;
  }

  typedef float U;
  thread U q[HEADS][PER_THREAD];
  thread U o[HEADS][PER_THREAD];
  thread U max_score[HEADS];
  thread U sum_exp_score[HEADS];

  const int gqa = int(params.gqa_factor);
  const int first_head = int(head_group) * HEADS;
  const int lane_id = row_to_lane[row];
  const int query_end = query_ends[row];
  const bool is_dense = dense_mode[row] != 0;
  const uint anc_mask = (params.has_tree_mask != 0u) ? tree_ancestors[row] : 0u;
  const int anchor = (params.has_tree_mask != 0u) ? tree_anchors[row] : 0;

  const U s = U(params.scale);
  for (int h = 0; h < HEADS; ++h) {
    const int q_head_idx = int(kv_head) * gqa + min(first_head + h, gqa - 1);
    const ulong q_off =
        (ulong(q_head_idx) * ulong(params.total_rows) + ulong(row)) *
            ulong(D_SIZE) +
        ulong(simd_lid) * ulong(PER_THREAD);
    const device bfloat* qptr = queries + q_off;
    for (int i = 0; i < PER_THREAD; ++i) {
      q[h][i] = s * static_cast<U>(qptr[i]);
      o[h][i] = 0.0f;
    }
    max_score[h] = -3.4028234663852886e38f;
    sum_exp_score[h] = 0.0f;
  }

  U kreg[PER_THREAD];
  U vreg[PER_THREAD];

  const uint k_splits = max(1u, params.k_splits);

  if (is_dense) {
    const int k_start = int((ulong(split_idx) * ulong(max(query_end, 0))) / ulong(k_splits));
    const int k_end = int((ulong(split_idx + 1u) * ulong(max(query_end, 0))) / ulong(k_splits));
    for (int key_pos = k_start + int(simd_gid); key_pos < k_end; key_pos += BN) {
      bool valid = tree_key_visible(key_pos, anc_mask, anchor, anchor);
      if (valid) {
        valid = load_paged_kv<KV_T, IS_INT8, D_SIZE, PER_THREAD>(
            key_pos, kv_head, lane_id, k_pool, v_pool, k_scales, v_scales,
            block_tables, simd_lid, params, kreg, vreg);
      }
      for (int h = 0; h < HEADS; ++h) {
        if (!valid) continue;
        U score = 0.0f;
#pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) {
          score += q[h][j] * kreg[j];
        }
        score = simd_sum(score);
        U new_max = max(max_score[h], score);
        U factor = (sum_exp_score[h] > 0.0f) ? fast::exp(max_score[h] - new_max) : U(0);
        U exp_score = fast::exp(score - new_max);
        max_score[h] = new_max;
        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
#pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) {
          o[h][j] = o[h][j] * factor + exp_score * vreg[j];
        }
      }
    }
  } else {
    const int block_size = int(params.block_size);
    const int tail_base_pos = (anc_mask != 0u) ? anchor : query_end;
    const int tail_start = (max(tail_base_pos, 0) / block_size) * block_size;
    const ulong blocks_offset = ulong(row) * ulong(params.topk_blocks);
    const uint blk_start = (split_idx * params.topk_blocks) / k_splits;
    const uint blk_end = ((split_idx + 1u) * params.topk_blocks) / k_splits;
    const int sel_start = int(blk_start) * block_size;
    const int sel_end = int(blk_end) * block_size;

    for (int selected_idx = sel_start + int(simd_gid); selected_idx < sel_end;
         selected_idx += BN) {
      const int block_slot = selected_idx / block_size;
      const int block_offset = selected_idx - block_slot * block_size;
      const int block_idx = selected_blocks[blocks_offset + ulong(block_slot)];
      const int key_pos = block_idx * block_size + block_offset;
      bool valid = block_idx >= 0 && key_pos < query_end &&
                   tree_key_visible(key_pos, anc_mask, anchor, tail_start);
      if (valid) {
        valid = load_paged_kv<KV_T, IS_INT8, D_SIZE, PER_THREAD>(
            key_pos, kv_head, lane_id, k_pool, v_pool, k_scales, v_scales,
            block_tables, simd_lid, params, kreg, vreg);
      }
      for (int h = 0; h < HEADS; ++h) {
        if (!valid) continue;
        U score = 0.0f;
#pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) {
          score += q[h][j] * kreg[j];
        }
        score = simd_sum(score);
        U new_max = max(max_score[h], score);
        U factor = (sum_exp_score[h] > 0.0f) ? fast::exp(max_score[h] - new_max) : U(0);
        U exp_score = fast::exp(score - new_max);
        max_score[h] = new_max;
        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
#pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) {
          o[h][j] = o[h][j] * factor + exp_score * vreg[j];
        }
      }
    }

    // Last split handles the unindexed tail:
    //   - Normal causal: `[ (query_end / block_size) * block_size, query_end )`
    //   - WS3 tree verify (`anc_mask != 0`): `[ (anchor / block_size) * block_size, query_end )`
    //     filtering `[tail_start, anchor)` via bits 16..30 when bit 31 is set
    //     (else attending pre-tree tail unconditionally) and tree slots via bits 0..15.
    if (split_idx + 1u == k_splits) {
      for (int tail_pos = tail_start + int(simd_gid); tail_pos < query_end;
           tail_pos += BN) {
        if (!tree_key_visible(tail_pos, anc_mask, anchor, tail_start)) {
          continue;
        }
        if (load_paged_kv<KV_T, IS_INT8, D_SIZE, PER_THREAD>(
                tail_pos, kv_head, lane_id, k_pool, v_pool, k_scales, v_scales,
                block_tables, simd_lid, params, kreg, vreg)) {
          for (int h = 0; h < HEADS; ++h) {
            U score = 0.0f;
#pragma unroll
            for (int j = 0; j < PER_THREAD; ++j) {
              score += q[h][j] * kreg[j];
            }
            score = simd_sum(score);
            U new_max = max(max_score[h], score);
            U factor = (sum_exp_score[h] > 0.0f) ? fast::exp(max_score[h] - new_max) : U(0);
            U exp_score = fast::exp(score - new_max);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
#pragma unroll
            for (int j = 0; j < PER_THREAD; ++j) {
              o[h][j] = o[h][j] * factor + exp_score * vreg[j];
            }
          }
        }
      }
    }
  }

  // Merge 8 SIMD-group partial online softmax states with ONE barrier per head.
  for (int h = 0; h < HEADS; ++h) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lid == 0u) {
      max_scores[simd_gid] = max_score[h];
      sum_exp_scores[simd_gid] = sum_exp_score[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const U lane_l = (simd_lid < uint(BN)) ? sum_exp_scores[simd_lid] : U(0);
    const U lane_m = (lane_l > U(0)) ? max_scores[simd_lid] : -3.4028234663852886e38f;
    const U new_max = simd_max(lane_m);
    const U lane_fac = (lane_l > U(0)) ? fast::exp(max_scores[simd_lid] - new_max) : U(0);
    const U total_sum = simd_sum(lane_l * lane_fac);

    const U sg_fac = (sum_exp_score[h] > U(0)) ? fast::exp(max_score[h] - new_max) : U(0);
    const uint d_base = simd_lid * uint(PER_THREAD);
#pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
      outputs[simd_gid * uint(D_SIZE) + d_base + uint(i)] = o[h][i] * sg_fac;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(D_SIZE) && first_head + h < gqa) {
      U acc = U(0);
#pragma unroll
      for (uint g = 0u; g < uint(BN); ++g) {
        acc += outputs[g * uint(D_SIZE) + tid];
      }
      const int q_head_idx = int(kv_head) * gqa + first_head + h;
      if (k_splits == 1u) {
        const U val = (total_sum > U(0)) ? (acc / total_sum) : U(0);
        if (HasGate) {
          const bfloat attn_bf = static_cast<bfloat>(val);
          const ulong g_idx = paged_qsa_gate_index(
              row, uint(q_head_idx), tid, uint(D_SIZE), params);
          const ulong out_off =
              (ulong(row) * ulong(params.num_q_heads) + ulong(q_head_idx)) * ulong(D_SIZE) +
              ulong(tid);
          out[out_off] = attn_bf * paged_qsa_sigmoid_bf16(gate_buf[g_idx]);
        } else {
          const ulong out_off =
              (ulong(q_head_idx) * ulong(params.total_rows) + ulong(row)) * ulong(D_SIZE) +
              ulong(tid);
          out[out_off] = static_cast<bfloat>(val);
        }
      } else {
        const ulong slot =
            (ulong(row) * ulong(params.num_q_heads) + ulong(q_head_idx)) * ulong(k_splits) +
            ulong(split_idx);
        partial_o[slot * ulong(D_SIZE) + ulong(tid)] = acc;
        if (tid == 0u) {
          partial_ml[slot * 2ul + 0ul] =
              (total_sum > U(0)) ? new_max : -3.4028234663852886e38f;
          partial_ml[slot * 2ul + 1ul] = total_sum;
        }
      }
    }
  }
}

#define DEFINE_PAGED_QSA_SPLITK_KERNEL(NAME, KV_T, IS_INT8, D_SIZE, HEADS)    \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(               \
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
      const device uint* tree_ancestors [[buffer(10)]],                       \
      const device int* tree_anchors [[buffer(11)]],                          \
      device bfloat* out [[buffer(12)]],                                      \
      device float* partial_o [[buffer(13)]],                                 \
      device float* partial_ml [[buffer(14)]],                                \
      constant PagedQsaParams& params [[buffer(15)]],                         \
      uint3 tg_pos [[threadgroup_position_in_grid]],                          \
      uint tid [[thread_index_in_threadgroup]],                               \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    threadgroup float outputs[8 * D_SIZE];                                    \
    threadgroup float max_scores[8];                                          \
    threadgroup float sum_exp_scores[8];                                      \
    paged_qsa_splitk_impl<KV_T, IS_INT8, D_SIZE, HEADS, false>(               \
        queries, k_pool, v_pool, k_scales, v_scales, block_tables,            \
        row_to_lane, query_ends, selected_blocks, dense_mode,                 \
        tree_ancestors, tree_anchors, out, partial_o, partial_ml, nullptr,    \
        params, outputs, max_scores, sum_exp_scores, tg_pos, tid, simd_gid,   \
        simd_lid);                                                            \
  }

#define DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(NAME, KV_T, IS_INT8, D_SIZE, HEADS) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                  \
      const device bfloat* queries [[buffer(0)]],                                \
      const device KV_T* k_pool [[buffer(1)]],                                   \
      const device KV_T* v_pool [[buffer(2)]],                                   \
      const device float* k_scales [[buffer(3)]],                                \
      const device float* v_scales [[buffer(4)]],                                \
      const device int* block_tables [[buffer(5)]],                              \
      const device int* row_to_lane [[buffer(6)]],                               \
      const device int* query_ends [[buffer(7)]],                                \
      const device int* selected_blocks [[buffer(8)]],                           \
      const device int* dense_mode [[buffer(9)]],                                \
      const device uint* tree_ancestors [[buffer(10)]],                          \
      const device int* tree_anchors [[buffer(11)]],                             \
      device bfloat* out [[buffer(12)]],                                         \
      device float* partial_o [[buffer(13)]],                                    \
      device float* partial_ml [[buffer(14)]],                                   \
      constant PagedQsaParams& params [[buffer(15)]],                            \
      const device bfloat* gate_buf [[buffer(16)]],                              \
      uint3 tg_pos [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                  \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                          \
      uint simd_lid [[thread_index_in_simdgroup]]) {                             \
    threadgroup float outputs[8 * D_SIZE];                                       \
    threadgroup float max_scores[8];                                             \
    threadgroup float sum_exp_scores[8];                                         \
    paged_qsa_splitk_impl<KV_T, IS_INT8, D_SIZE, HEADS, true>(                   \
        queries, k_pool, v_pool, k_scales, v_scales, block_tables,               \
        row_to_lane, query_ends, selected_blocks, dense_mode,                    \
        tree_ancestors, tree_anchors, out, partial_o, partial_ml, gate_buf,      \
        params, outputs, max_scores, sum_exp_scores, tg_pos, tid, simd_gid,      \
        simd_lid);                                                               \
  }

DEFINE_PAGED_QSA_SPLITK_KERNEL(qwen4_paged_qsa_attn_splitk_h2_bf16, bfloat, false, 256, 2)
DEFINE_PAGED_QSA_SPLITK_KERNEL(qwen4_paged_qsa_attn_splitk_h2_q8, char, true, 256, 2)
DEFINE_PAGED_QSA_SPLITK_KERNEL(qwen4_paged_qsa_attn_splitk_h4_bf16, bfloat, false, 256, 4)
DEFINE_PAGED_QSA_SPLITK_KERNEL(qwen4_paged_qsa_attn_splitk_h4_q8, char, true, 256, 4)
DEFINE_PAGED_QSA_SPLITK_KERNEL(qwen4_paged_qsa_attn_splitk_d128_h2_bf16, bfloat, false, 128, 2)
DEFINE_PAGED_QSA_SPLITK_KERNEL(qwen4_paged_qsa_attn_splitk_d128_h2_q8, char, true, 128, 2)

DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(qwen4_paged_qsa_attn_splitk_h2_bf16_gated, bfloat, false, 256, 2)
DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(qwen4_paged_qsa_attn_splitk_h2_q8_gated, char, true, 256, 2)
DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(qwen4_paged_qsa_attn_splitk_h4_bf16_gated, bfloat, false, 256, 4)
DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(qwen4_paged_qsa_attn_splitk_h4_q8_gated, char, true, 256, 4)
DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(qwen4_paged_qsa_attn_splitk_d128_h2_bf16_gated, bfloat, false, 128, 2)
DEFINE_PAGED_QSA_SPLITK_GATED_KERNEL(qwen4_paged_qsa_attn_splitk_d128_h2_q8_gated, char, true, 128, 2)

// ============================================================================
// 2. Stage 2 Split-K Online-Softmax Combine (`qwen4_paged_qsa_attn_reduce[_gated]`)
//    Grid: (total_rows, num_q_heads, 1), TG: (head_dim, 1, 1) (256 or 128).
// ============================================================================
template <bool HasGate>
inline void paged_qsa_reduce_impl(
    const device float* partial_o,
    const device float* partial_ml,
    device bfloat* out,
    const device bfloat* gate_buf,
    constant PagedQsaParams& params,
    uint2 tg_pos,
    uint tid) {
  const uint row = tg_pos.x;
  const uint q_head = tg_pos.y;
  const uint D = params.head_dim;
  if (row >= params.total_rows || q_head >= params.num_q_heads || tid >= D) {
    return;
  }
  const uint splits = params.k_splits;
  const ulong base_slot =
      (ulong(row) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(splits);

  float g_max = -3.4028234663852886e38f;
  for (uint sp = 0u; sp < splits; ++sp) {
    const float l_p = partial_ml[(base_slot + ulong(sp)) * 2ul + 1ul];
    if (l_p > 0.0f) {
      g_max = max(g_max, partial_ml[(base_slot + ulong(sp)) * 2ul + 0ul]);
    }
  }

  float total_l = 0.0f;
  float acc = 0.0f;
  for (uint sp = 0u; sp < splits; ++sp) {
    const float l_p = partial_ml[(base_slot + ulong(sp)) * 2ul + 1ul];
    if (l_p > 0.0f) {
      const float m_p = partial_ml[(base_slot + ulong(sp)) * 2ul + 0ul];
      const float w = fast::exp(m_p - g_max);
      total_l += l_p * w;
      acc += partial_o[(base_slot + ulong(sp)) * ulong(D) + ulong(tid)] * w;
    }
  }

  const float val = (total_l > 0.0f) ? (acc / total_l) : 0.0f;
  if (HasGate) {
    const bfloat attn_bf = static_cast<bfloat>(val);
    const ulong g_idx = paged_qsa_gate_index(row, q_head, tid, D, params);
    const ulong out_off =
        (ulong(row) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(D) + ulong(tid);
    out[out_off] = attn_bf * paged_qsa_sigmoid_bf16(gate_buf[g_idx]);
  } else {
    const ulong out_off =
        (ulong(q_head) * ulong(params.total_rows) + ulong(row)) * ulong(D) + ulong(tid);
    out[out_off] = static_cast<bfloat>(val);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_qsa_attn_reduce(
    const device float* partial_o [[buffer(0)]],
    const device float* partial_ml [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant PagedQsaParams& params [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  paged_qsa_reduce_impl<false>(partial_o, partial_ml, out, nullptr, params, tg_pos, tid);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_paged_qsa_attn_reduce_gated(
    const device float* partial_o [[buffer(0)]],
    const device float* partial_ml [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant PagedQsaParams& params [[buffer(3)]],
    const device bfloat* gate_buf [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  paged_qsa_reduce_impl<true>(partial_o, partial_ml, out, gate_buf, params, tg_pos, tid);
}

// ============================================================================
// 3. Legacy 1024-Thread Single-Pass Entry Points (retained with vectorized KV)
// ============================================================================

template <typename KV_T, bool IS_INT8, int D_SIZE, int HEADS, bool HasGate = false>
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
    const device bfloat* gate_buf,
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
          key_pos, kv_head, lane_id, k_pool, v_pool, k_scales, v_scales,
          block_tables, simd_lid, params, kreg, vreg);
      for (int h = 0; h < HEADS; ++h) {
        U score = -3.4028234663852886e38f;
        if (valid) {
          score = 0;
          for (int j = 0; j < qk_per_thread; ++j) score += q[h][j] * kreg[j];
          score = simd_sum(score);
        }
        U new_max = max(max_score[h], score);
        U factor = fast::exp(max_score[h] - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score[h] = new_max;
        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
        if (valid) {
          for (int j = 0; j < v_per_thread; ++j)
            o[h][j] = o[h][j] * factor + exp_score * vreg[j];
        } else {
          for (int j = 0; j < v_per_thread; ++j) o[h][j] *= factor;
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
            key_pos, kv_head, lane_id, k_pool, v_pool, k_scales, v_scales,
            block_tables, simd_lid, params, kreg, vreg);
      }
      for (int h = 0; h < HEADS; ++h) {
        U score = -3.4028234663852886e38f;
        if (valid) {
          score = 0;
          for (int j = 0; j < qk_per_thread; ++j) score += q[h][j] * kreg[j];
          score = simd_sum(score);
        }
        U new_max = max(max_score[h], score);
        U factor = fast::exp(max_score[h] - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score[h] = new_max;
        sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
        if (valid) {
          for (int j = 0; j < v_per_thread; ++j)
            o[h][j] = o[h][j] * factor + exp_score * vreg[j];
        } else {
          for (int j = 0; j < v_per_thread; ++j) o[h][j] *= factor;
        }
      }
    }

    const int tail_start = (query_end / block_size) * block_size;
    for (int tail_pos = tail_start + int(simd_gid); tail_pos < query_end;
         tail_pos += BN) {
      if (load_paged_kv<KV_T, IS_INT8, D_SIZE, qk_per_thread>(
              tail_pos, kv_head, lane_id, k_pool, v_pool, k_scales, v_scales,
              block_tables, simd_lid, params, kreg, vreg)) {
        for (int h = 0; h < HEADS; ++h) {
          U score = 0;
          for (int j = 0; j < qk_per_thread; ++j) score += q[h][j] * kreg[j];
          score = simd_sum(score);
          U new_max = max(max_score[h], score);
          U factor = fast::exp(max_score[h] - new_max);
          U exp_score = fast::exp(score - new_max);
          max_score[h] = new_max;
          sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
          for (int j = 0; j < v_per_thread; ++j)
            o[h][j] = o[h][j] * factor + exp_score * vreg[j];
        }
      }
    }
  }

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
      if (HasGate) {
        const ulong out_off =
            (ulong(row) * ulong(params.num_q_heads) + ulong(q_head_idx)) *
                ulong(D_SIZE) +
            ulong(simd_gid) * ulong(v_per_thread);
        device bfloat* optr = out + out_off;
        for (int i = 0; i < v_per_thread; ++i) {
          const uint d = simd_gid * uint(v_per_thread) + uint(i);
          const ulong g_idx = paged_qsa_gate_index(
              row, uint(q_head_idx), d, uint(D_SIZE), params);
          optr[i] = static_cast<bfloat>(o[h][i]) *
                    paged_qsa_sigmoid_bf16(gate_buf[g_idx]);
        }
      } else {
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
    paged_qsa_attention_impl<KV_T, IS_INT8, D_SIZE, HEADS, false>(            \
        queries, k_pool, v_pool, k_scales, v_scales, block_tables,            \
        row_to_lane, query_ends, selected_blocks, dense_mode, out, nullptr,   \
        params, outputs, max_scores, sum_exp_scores, tg_pos, simd_gid,        \
        simd_lid);                                                            \
  }

#define DEFINE_PAGED_QSA_GATED_KERNEL(NAME, KV_T, IS_INT8, D_SIZE, HEADS)    \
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
      const device bfloat* gate_buf [[buffer(12)]],                           \
      uint3 tg_pos [[threadgroup_position_in_grid]],                          \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]) {                          \
    threadgroup float outputs[32 * 32];                                       \
    threadgroup float max_scores[32];                                         \
    threadgroup float sum_exp_scores[32];                                     \
    paged_qsa_attention_impl<KV_T, IS_INT8, D_SIZE, HEADS, true>(             \
        queries, k_pool, v_pool, k_scales, v_scales, block_tables,            \
        row_to_lane, query_ends, selected_blocks, dense_mode, out, gate_buf,  \
        params, outputs, max_scores, sum_exp_scores, tg_pos, simd_gid,        \
        simd_lid);                                                            \
  }

DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_int8_h2, char, true, 256, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_int8_h1, char, true, 256, 1)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_bf16_h2, bfloat, false, 256, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d256_bf16_h1, bfloat, false, 256, 1)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_int8_h2, char, true, 128, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_int8_h1, char, true, 128, 1)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_bf16_h2, bfloat, false, 128, 2)
DEFINE_PAGED_QSA_KERNEL(qwen4_paged_qsa_attn_d128_bf16_h1, bfloat, false, 128, 1)

DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d256_int8_h2_gated, char, true, 256, 2)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d256_int8_h1_gated, char, true, 256, 1)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d256_bf16_h2_gated, bfloat, false, 256, 2)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d256_bf16_h1_gated, bfloat, false, 256, 1)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d128_int8_h2_gated, char, true, 128, 2)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d128_int8_h1_gated, char, true, 128, 1)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d128_bf16_h2_gated, bfloat, false, 128, 2)
DEFINE_PAGED_QSA_GATED_KERNEL(qwen4_paged_qsa_attn_d128_bf16_h1_gated, bfloat, false, 128, 1)
