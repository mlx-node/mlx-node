R"cuda(
#include <cuda_bf16.h>

// Inkling-2-Mini CUDA NVRTC Paged-Attention & Paged-Prefill kernels
// (D = 128, INT8 32-token KTM & BF16 vLLM bs in {16, 32}).
//
// Kernels:
//   1. ink2_paged_attention_cuda<IsInt8Ktm, IsV2, HasTree>
//      Varlen decode / verify paged attention (V1 <= 512, V2 Split-K > 512),
//      supports rel_mode in {0, 1, 2}, sliding_window, tree_rows, score_scales,
//      optional natural-log LSE, optional fused gate+sink epilogue.
//   2. ink2_paged_attention_v2_reduce_cuda
//      Shared FP32 partition reducer emitting BF16 out (+ optional gate+sink)
//      and optional F32 natural-log LSE.
//   3. ink2_paged_prefill_split_cuda<IsInt8Ktm, Int8Queries, HasTree>
//      Warp-tiled split-K prefill/verify (G=3, D=128) with SWA active-block
//      skip, zero-bias distant-block fast path, optional dp4a INT8 queries,
//      padded V SMEM stride (132/130) to eliminate transpose bank conflicts,
//      rel_mode in {0, 1, 2}, tree_rows, direct writeout when splits == 1.
//   4. ink2_paged_prefill_reduce_cuda
//      FP32 split reducer emitting BF16 out (+ optional gate+sink) + optional LSE.
//   5. ink2_paged_prefill_tc_cuda<IS_INT8, LOCAL, HAS_REL_W, HAS_GATE_SINK, WANT_LSE, IS_VARLEN>
//      SM80+ Tensor Core FlashAttention-2 paged prefill & verify Turbo (GQA-3
//      BQ=128 pairs, BK=64, D=128, 8 warps, TC R @ W_rel^T + Toeplitz warp-shuffle,
//      supporting both single-sequence and batched multi-lane varlen verify).

typedef signed char i8_t;
typedef unsigned char u8_t;
typedef unsigned short u16_t;
typedef int i32_t;
typedef unsigned int u32_t;
typedef long long i64_t;
typedef unsigned long long u64_t;

static constexpr i32_t kInk2AttnThreads = 256;
static constexpr i32_t kInk2AttnWarps = 8;
static constexpr i32_t kInk2PartitionSize = 512;
static constexpr i32_t kInk2HeadDim = 128;

__device__ __forceinline__ float ink2_neg_inf() {
  return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ float ink2_nan_prop_max(float a, float b) {
  return (a >= b || (a != a)) ? a : b;
}

__device__ __forceinline__ float ink2_bf16_to_f32(u16_t bits) {
  return __uint_as_float(static_cast<u32_t>(bits) << 16);
}

__device__ __forceinline__ u16_t ink2_f32_to_bf16(float x) {
  u32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<u16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<u16_t>(u >> 16);
}

__device__ __forceinline__ float ink2_read_bf16_or_f32(
    const u8_t* ptr, i64_t idx, u32_t is_f32) {
  if (is_f32 != 0u) {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
  return ink2_bf16_to_f32(reinterpret_cast<const u16_t*>(ptr)[idx]);
}

__device__ __forceinline__ i32_t ink2_dp4a_s32(u32_t a, u32_t b, i32_t c) {
  i32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ i32_t ink2_clamp_i8_q(float scaled) {
  float rf = rintf(scaled);
  if (rf > 127.0f) {
    rf = 127.0f;
  } else if (rf < -127.0f) {
    rf = -127.0f;
  }
  return static_cast<i32_t>(rf);
}

__device__ __forceinline__ float ink2_warp_nan_prop_max(float v) {
  v = ink2_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = ink2_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = ink2_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = ink2_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = ink2_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float ink2_warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ i32_t ink2_warp_sum_i32(i32_t v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float ink2_precise_sigmoid(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float ink2_apply_gate_sink(
    float o_f, float g_val, float sink_scale) {
  const float o_bf16 = ink2_bf16_to_f32(ink2_f32_to_bf16(o_f));
  const float g_sig = ink2_precise_sigmoid(g_val);
  return __fmul_rn(__fmul_rn(o_bf16, g_sig), sink_scale);
}

// Exact no-FMA dot16 matching Metal's `inkling2_prefill_rel_dot16` / `rel_dot8`.
__device__ __forceinline__ float ink2_rel_dot16(
    const float* r, const float* w) {
  const float d0 = __fadd_rn(
      __fadd_rn(
          __fadd_rn(__fmul_rn(r[0], w[0]), __fmul_rn(r[1], w[1])),
          __fmul_rn(r[2], w[2])),
      __fmul_rn(r[3], w[3]));
  const float d1 = __fadd_rn(
      __fadd_rn(
          __fadd_rn(__fmul_rn(r[4], w[4]), __fmul_rn(r[5], w[5])),
          __fmul_rn(r[6], w[6])),
      __fmul_rn(r[7], w[7]));
  const float d2 = __fadd_rn(
      __fadd_rn(
          __fadd_rn(__fmul_rn(r[8], w[8]), __fmul_rn(r[9], w[9])),
          __fmul_rn(r[10], w[10])),
      __fmul_rn(r[11], w[11]));
  const float d3 = __fadd_rn(
      __fadd_rn(
          __fadd_rn(__fmul_rn(r[12], w[12]), __fmul_rn(r[13], w[13])),
          __fmul_rn(r[14], w[14])),
      __fmul_rn(r[15], w[15]));
  return __fadd_rn(__fadd_rn(d0, d1), __fadd_rn(d2, d3));
}

template <bool HasTree>
__device__ __forceinline__ bool ink2_tree_visible(
    i32_t tok, i32_t anchor, u32_t ancestors) {
  if constexpr (!HasTree) {
    (void)tok;
    (void)anchor;
    (void)ancestors;
    return true;
  } else {
    if (tok < anchor) {
      return true;
    }
    const u32_t rel = static_cast<u32_t>(tok - anchor);
    return rel < 32u && (((ancestors >> rel) & 1u) != 0u);
  }
}

template <bool HasTree>
__device__ __forceinline__ i32_t ink2_tree_dist(
    i32_t tok, i32_t anchor, i32_t q_pos, u32_t ancestors, u32_t depth) {
  if constexpr (HasTree) {
    if (tok >= anchor) {
      const u32_t raw_rel = static_cast<u32_t>(tok - anchor);
      const u32_t rel = raw_rel < 31u ? raw_rel : 31u;
      const u32_t mask = (1u << rel) - 1u;
      return static_cast<i32_t>(depth) - __popc(ancestors & mask);
    }
  }
  (void)anchor;
  (void)ancestors;
  (void)depth;
  return q_pos - tok;
}

__device__ __forceinline__ i32_t ink2_find_seq_varlen(
    const i32_t* cu_seqlens_q, i32_t q_row, i32_t num_seqs) {
  i32_t lo = 0;
  i32_t hi = num_seqs - 1;
  while (lo < hi) {
    const i32_t mid = (lo + hi + 1) >> 1;
    if (cu_seqlens_q[mid] <= q_row) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

struct Ink2AttnExtra {
  u32_t has_gate_sink;
  u32_t gate_row_stride;
  u32_t gate_is_f32;
  u32_t sink_row_stride;
  u32_t sink_is_f32;
  u32_t write_lse;
  u32_t rel_mode;
  u32_t rel_bias_is_f32;
};
)cuda"
R"cuda(
// =============================================================================
// Kernel 1: Inkling2 Varlen Paged Attention (V1 <= 512 & V2 Split-K > 512)
//   IsInt8Ktm == true:  K [nb, Hkv, 32, 128] i8, V [nb, Hkv, 128, 32] i8, bs=32
//   IsInt8Ktm == false: K [nb, Hkv, 16, bs, 8] bf16, V [nb, Hkv, 128, bs] bf16
// Grid:  dim3(total_queries, num_q_heads, IsV2 ? max_num_partitions : 1)
// Block: dim3(256, 1, 1)
// =============================================================================
template <bool IsInt8Ktm, bool IsV2, bool HasTree>
__global__ void ink2_paged_attention_cuda(
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    float* __restrict__ tmp_out,
    u16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    const u8_t* __restrict__ rel_bias_raw,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ score_scales,
    const u8_t* __restrict__ gate_raw,
    const u8_t* __restrict__ sink_raw,
    const u32_t* __restrict__ tree_rows,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t max_blocks_per_seq,
    i32_t max_num_partitions,
    i32_t sliding_window,
    i32_t rel_extent,
    float scale,
    Ink2AttnExtra extra,
    i32_t max_q_span) {
  __shared__ float s_q[kInk2HeadDim];
  __shared__ float s_r[16];
  __shared__ float s_logits[kInk2PartitionSize];
  __shared__ float s_red[kInk2AttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t part_idx = IsV2 ? static_cast<i32_t>(blockIdx.z) : 0;
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  const i32_t kv_head = q_head / (num_q_heads / num_kv_heads);

  const i32_t seq_idx = ink2_find_seq_varlen(cu_seqlens_q, q_row, num_seqs);
  const i32_t q_start = cu_seqlens_q[seq_idx];
  const i32_t q_len = cu_seqlens_q[seq_idx + 1] - q_start;
  if (q_len > max_q_span) {
    return;
  }
  const i32_t anchor = seq_lens[seq_idx] - q_len;
  const i32_t eff_len = anchor + (q_row - q_start) + 1;

  u32_t tree_ancestors = 0u;
  u32_t tree_depth = 0u;
  if constexpr (HasTree) {
    tree_ancestors = tree_rows[static_cast<i64_t>(q_row) * 2 + 0];
    tree_depth = tree_rows[static_cast<i64_t>(q_row) * 2 + 1] >> 16u;
  } else {
    (void)tree_rows;
  }
  const i32_t q_pos =
      HasTree ? (anchor + static_cast<i32_t>(tree_depth)) : (eff_len - 1);
  const i32_t sliding_lower =
      (sliding_window > 0 && (q_pos + 1) > sliding_window)
          ? (q_pos + 1 - sliding_window)
          : 0;
  // Rebase SWA partitions onto `sliding_lower` so long-context SWA layers only
  // launch partitions covering the active window instead of empty expired pages.
  const i32_t part_base = (sliding_window > 0) ? sliding_lower : 0;

  const i32_t start_token =
      IsV2 ? (part_base + part_idx * kInk2PartitionSize) : part_base;
  const i32_t end_token = IsV2
      ? ((start_token + kInk2PartitionSize < eff_len)
             ? (start_token + kInk2PartitionSize)
             : eff_len)
      : eff_len;

  const i64_t qh_idx = static_cast<i64_t>(q_row) * num_q_heads + q_head;

  if (eff_len <= 0 || start_token >= eff_len || end_token <= sliding_lower) {
    if constexpr (IsV2) {
      const i64_t part_off = qh_idx * max_num_partitions + part_idx;
      if (tid == 0) {
        max_logits[part_off] = ink2_neg_inf();
        exp_sums[part_off] = 0.0f;
      }
      float* part_out = tmp_out + part_off * kInk2HeadDim;
      if (tid < kInk2HeadDim) {
        part_out[tid] = 0.0f;
      }
    } else {
      if (tid == 0 && extra.write_lse != 0u) {
        lse_out[qh_idx] = ink2_neg_inf();
      }
      if (tid < kInk2HeadDim) {
        out[qh_idx * kInk2HeadDim + tid] = 0u;
      }
    }
    return;
  }

  // Stage query vector (128 floats) and optional r_for_rel (16 floats).
  const i64_t q_base = qh_idx * kInk2HeadDim;
  if (tid < kInk2HeadDim) {
    s_q[tid] = ink2_bf16_to_f32(q[q_base + tid]);
  }
  if (extra.rel_mode == 2u && rel_extent > 0 && tid < 16) {
    const float* r_ptr = reinterpret_cast<const float*>(rel_bias_raw);
    s_r[tid] = r_ptr[qh_idx * 16 + tid];
  }
  __syncthreads();

  float eff_scale = scale;
  if constexpr (IsInt8Ktm) {
    if (score_scales != nullptr) {
      eff_scale = score_scales[qh_idx];
    }
  } else {
    (void)score_scales;
    (void)k_scale;
    (void)v_scale;
  }

  const i32_t num_tokens = end_token - start_token;
  const i32_t* seq_bt =
      block_table + static_cast<i64_t>(seq_idx) * max_blocks_per_seq;
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);

  // Phase 1: Q * K^T (8 lanes per token -> 32 tokens per step).
  const i32_t sub_group = tid >> 3;
  const i32_t sub_lane = tid & 7;
  constexpr i32_t kNumChunks = IsInt8Ktm ? 8 : 16;
  const i32_t tok_steps = (num_tokens + 31) >> 5;
  const i64_t rel_bias_row_base = qh_idx * static_cast<i64_t>(rel_extent);

  float qk_max = ink2_neg_inf();
  for (i32_t step = 0; step < tok_steps; ++step) {
    const i32_t i = step * 32 + sub_group;
    const i32_t tok = start_token + i;
    const bool valid_tok = (i < num_tokens) && (tok >= sliding_lower) &&
        ink2_tree_visible<HasTree>(tok, anchor, tree_ancestors);
    i32_t blk_idx = 0;
    i32_t tok_in_blk = 0;
    float acc = 0.0f;

    if (valid_tok) {
      blk_idx = seq_bt[tok / block_size];
      tok_in_blk = tok % block_size;
      const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;

      #pragma unroll
      for (i32_t c = sub_lane; c < kNumChunks; c += 8) {
        i64_t vec_idx;
        if constexpr (IsInt8Ktm) {
          vec_idx = (bh * block_size + tok_in_blk) * kNumChunks + c;
        } else {
          vec_idx = (bh * kNumChunks + c) * block_size + tok_in_blk;
        }
        const uint4 kv = k_pool_u4[vec_idx];
        const u32_t words[4] = {kv.x, kv.y, kv.z, kv.w};

        if constexpr (IsInt8Ktm) {
          const i32_t d0 = c << 4;
          #pragma unroll
          for (i32_t w = 0; w < 4; ++w) {
            const u32_t ww = words[w];
            acc = fmaf(s_q[d0 + 4 * w + 0],
                       static_cast<float>(static_cast<i8_t>(ww & 0xffu)), acc);
            acc = fmaf(s_q[d0 + 4 * w + 1],
                       static_cast<float>(static_cast<i8_t>((ww >> 8) & 0xffu)), acc);
            acc = fmaf(s_q[d0 + 4 * w + 2],
                       static_cast<float>(static_cast<i8_t>((ww >> 16) & 0xffu)), acc);
            acc = fmaf(s_q[d0 + 4 * w + 3],
                       static_cast<float>(static_cast<i8_t>((ww >> 24) & 0xffu)), acc);
          }
        } else {
          const i32_t d0 = c << 3;
          #pragma unroll
          for (i32_t w = 0; w < 4; ++w) {
            const u32_t ww = words[w];
            acc = fmaf(s_q[d0 + 2 * w],
                       ink2_bf16_to_f32(static_cast<u16_t>(ww & 0xffffu)), acc);
            acc = fmaf(s_q[d0 + 2 * w + 1],
                       ink2_bf16_to_f32(static_cast<u16_t>(ww >> 16)), acc);
          }
        }
      }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (i < num_tokens && sub_lane == 0) {
      if (!valid_tok) {
        s_logits[i] = ink2_neg_inf();
      } else {
        float logit;
        if constexpr (IsInt8Ktm) {
          const i64_t ks_idx =
              (static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * block_size +
              tok_in_blk;
          logit = (acc * k_scale[ks_idx]) * eff_scale;
        } else {
          logit = acc * eff_scale;
        }
        if (rel_extent > 0 && extra.rel_mode != 0u) {
          const i32_t dist = ink2_tree_dist<HasTree>(
              tok, anchor, q_pos, tree_ancestors, tree_depth);
          if (dist >= 0 && dist < rel_extent) {
            if (extra.rel_mode == 2u) {
              logit += ink2_rel_dot16(s_r, rel_bias_w + static_cast<i64_t>(dist) * 16);
            } else {
              logit += ink2_read_bf16_or_f32(
                  rel_bias_raw, rel_bias_row_base + dist, extra.rel_bias_is_f32);
            }
          }
        }
        s_logits[i] = logit;
        qk_max = ink2_nan_prop_max(qk_max, logit);
      }
    }
  }

  // Phase 2: Block-wide softmax over s_logits[0..num_tokens-1].
)cuda"
R"cuda(
  qk_max = ink2_warp_nan_prop_max(qk_max);
  if (lane_id == 0) {
    s_red[warp_id] = qk_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kInk2AttnWarps) ? s_red[lane_id] : ink2_neg_inf();
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float max_logit = s_max_val;
  const bool has_valid_max = (max_logit != ink2_neg_inf());

  float local_exp_sum = 0.0f;
  for (i32_t i = tid; i < num_tokens; i += kInk2AttnThreads) {
    const i32_t tok = start_token + i;
    const bool valid = (tok >= sliding_lower) &&
        ink2_tree_visible<HasTree>(tok, anchor, tree_ancestors);
    float p = (valid && has_valid_max) ? expf(s_logits[i] - max_logit) : 0.0f;
    local_exp_sum += p;
    if constexpr (IsInt8Ktm) {
      if (valid) {
        const i32_t blk_idx = seq_bt[tok / block_size];
        const i64_t vs_idx =
            (static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * block_size +
            (tok % block_size);
        p = p * v_scale[vs_idx];
      } else {
        p = 0.0f;
      }
    }
    s_logits[i] = p;
  }

  local_exp_sum = ink2_warp_sum(local_exp_sum);
  if (lane_id == 0) {
    s_red[warp_id] = local_exp_sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kInk2AttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float total_exp_sum = s_sum_val;

  if constexpr (IsV2) {
    if (tid == 0) {
      const i64_t part_off = qh_idx * max_num_partitions + part_idx;
      max_logits[part_off] =
          (total_exp_sum > 0.0f || total_exp_sum != total_exp_sum)
              ? max_logit
              : ink2_neg_inf();
      exp_sums[part_off] = total_exp_sum;
    }
  }

  // Phase 3: P * V (v_pool is [nb, Hkv, 128, bs]).
  const i32_t v_lanes = IsInt8Ktm ? 2 : (block_size >> 3);
  const i32_t d_stride = kInk2AttnThreads / v_lanes;
  const i32_t d_idx0 = tid / v_lanes;
  const i32_t v_lane = tid & (v_lanes - 1);
  const i32_t d_iters = (kInk2HeadDim + d_stride - 1) / d_stride;
  const i32_t start_block = start_token / block_size;
  const i32_t end_block = (end_token + block_size - 1) / block_size;
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);

  [[maybe_unused]] float sink_scale = 1.0f;
  float lse_val = ink2_neg_inf();
  if constexpr (!IsV2) {
    lse_val = (total_exp_sum > 0.0f || total_exp_sum != total_exp_sum)
        ? __fadd_rn(max_logit, logf(total_exp_sum))
        : ink2_neg_inf();
    if (extra.has_gate_sink != 0u) {
      const float sink_val = ink2_read_bf16_or_f32(
          sink_raw,
          static_cast<i64_t>(q_row) * extra.sink_row_stride + q_head,
          extra.sink_is_f32);
      sink_scale = ink2_precise_sigmoid(__fsub_rn(lse_val, sink_val));
    }
  } else {
    (void)lse_out;
    (void)gate_raw;
    (void)sink_raw;
  }
  [[maybe_unused]] const i64_t gate_row_base =
      static_cast<i64_t>(q_row) * extra.gate_row_stride +
      static_cast<i64_t>(q_head) * kInk2HeadDim;

  for (i32_t iter = 0; iter < d_iters; ++iter) {
    const i32_t d = d_idx0 + iter * d_stride;
    float acc = 0.0f;
    if (d < kInk2HeadDim) {
      for (i32_t lb = start_block; lb < end_block; ++lb) {
        const i32_t blk_start = lb * block_size;
        if (blk_start + block_size <= sliding_lower) {
          continue;
        }
        const i32_t blk_idx = seq_bt[lb];
        const i64_t v_vec_idx =
            ((static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) *
                 kInk2HeadDim +
             d) *
                v_lanes +
            v_lane;
        const uint4 v4 = v_pool_u4[v_vec_idx];
        const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
        const bool boundary = (blk_start < sliding_lower) ||
            (blk_start + block_size > end_token) || (blk_start < start_token) ||
            (HasTree && (blk_start + block_size > anchor));

        if constexpr (IsInt8Ktm) {
          const i32_t tok_base = blk_start + (v_lane << 4);
          if (!boundary) {
            const i32_t lbase = tok_base - start_token;
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              acc = fmaf(s_logits[lbase + 4 * w + 0],
                         static_cast<float>(static_cast<i8_t>(ww & 0xffu)), acc);
              acc = fmaf(s_logits[lbase + 4 * w + 1],
                         static_cast<float>(static_cast<i8_t>((ww >> 8) & 0xffu)), acc);
              acc = fmaf(s_logits[lbase + 4 * w + 2],
                         static_cast<float>(static_cast<i8_t>((ww >> 16) & 0xffu)), acc);
              acc = fmaf(s_logits[lbase + 4 * w + 3],
                         static_cast<float>(static_cast<i8_t>((ww >> 24) & 0xffu)), acc);
            }
          } else {
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              #pragma unroll
              for (i32_t b = 0; b < 4; ++b) {
                const i32_t tok = tok_base + 4 * w + b;
                if (tok >= start_token && tok >= sliding_lower && tok < end_token &&
                    ink2_tree_visible<HasTree>(tok, anchor, tree_ancestors)) {
                  const float vf = static_cast<float>(
                      static_cast<i8_t>((ww >> (8 * b)) & 0xffu));
                  acc = fmaf(s_logits[tok - start_token], vf, acc);
                }
              }
            }
          }
        } else {
          const i32_t tok_base = blk_start + (v_lane << 3);
          if (!boundary) {
            const i32_t lbase = tok_base - start_token;
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              acc = fmaf(s_logits[lbase + 2 * w],
                         ink2_bf16_to_f32(static_cast<u16_t>(ww & 0xffffu)), acc);
              acc = fmaf(s_logits[lbase + 2 * w + 1],
                         ink2_bf16_to_f32(static_cast<u16_t>(ww >> 16)), acc);
            }
          } else {
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              const i32_t tok0 = tok_base + 2 * w;
              const i32_t tok1 = tok0 + 1;
              if (tok0 >= start_token && tok0 >= sliding_lower && tok0 < end_token &&
                  ink2_tree_visible<HasTree>(tok0, anchor, tree_ancestors)) {
                acc = fmaf(s_logits[tok0 - start_token],
                           ink2_bf16_to_f32(static_cast<u16_t>(ww & 0xffffu)), acc);
              }
              if (tok1 >= start_token && tok1 >= sliding_lower && tok1 < end_token &&
                  ink2_tree_visible<HasTree>(tok1, anchor, tree_ancestors)) {
                acc = fmaf(s_logits[tok1 - start_token],
                           ink2_bf16_to_f32(static_cast<u16_t>(ww >> 16)), acc);
              }
            }
          }
        }
      }
    }

    if (v_lanes >= 2) {
      acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    }
    if (v_lanes >= 4) {
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    }

    if (d < kInk2HeadDim && v_lane == 0) {
      if constexpr (IsV2) {
        const i64_t part_off = qh_idx * max_num_partitions + part_idx;
        tmp_out[part_off * kInk2HeadDim + d] = acc;
      } else {
        float o_f = (total_exp_sum > 0.0f || total_exp_sum != total_exp_sum)
            ? __fdiv_rn(acc, total_exp_sum)
            : 0.0f;
        if (extra.has_gate_sink != 0u) {
          const float g_val = ink2_read_bf16_or_f32(
              gate_raw, gate_row_base + d, extra.gate_is_f32);
          o_f = ink2_apply_gate_sink(o_f, g_val, sink_scale);
        }
        out[qh_idx * kInk2HeadDim + d] = ink2_f32_to_bf16(o_f);
        if (d == 0 && extra.write_lse != 0u) {
          lse_out[qh_idx] = lse_val;
        }
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 2: Inkling2 V2 Partition Reduction (BF16 out + optional gate/sink & LSE)
// Grid:  dim3(total_queries, num_q_heads, 1)
// Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void ink2_paged_attention_v2_reduce_cuda(
    u16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const float* __restrict__ exp_sums,
    const float* __restrict__ max_logits,
    const float* __restrict__ tmp_out,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    const u8_t* __restrict__ gate_raw,
    const u8_t* __restrict__ sink_raw,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t max_num_partitions,
    Ink2AttnExtra extra,
    i32_t max_q_span) {
  __shared__ float s_weights[512];
  __shared__ float s_red[kInk2AttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;

  const i32_t seq_idx = ink2_find_seq_varlen(cu_seqlens_q, q_row, num_seqs);
  const i32_t q_start = cu_seqlens_q[seq_idx];
  const i32_t q_len = cu_seqlens_q[seq_idx + 1] - q_start;
  if (q_len > max_q_span) {
    return;
  }
  const i32_t eff_len = seq_lens[seq_idx] - q_len + (q_row - q_start) + 1;

  const i64_t qh_idx = static_cast<i64_t>(q_row) * num_q_heads + q_head;
  const i64_t out_row_base = qh_idx * kInk2HeadDim;
  if (eff_len <= 0) {
    if (tid == 0 && extra.write_lse != 0u) {
      lse_out[qh_idx] = ink2_neg_inf();
    }
    if (tid < kInk2HeadDim) {
      out[out_row_base + tid] = 0u;
    }
    return;
  }

  const i32_t raw_parts =
      (eff_len + kInk2PartitionSize - 1) / kInk2PartitionSize;
  const i32_t num_parts =
      (raw_parts < max_num_partitions) ? raw_parts : max_num_partitions;
  const i64_t base_part = qh_idx * max_num_partitions;

  float local_max = ink2_neg_inf();
  for (i32_t p = tid; p < num_parts; p += kInk2AttnThreads) {
    const float e = exp_sums[base_part + p];
    if (e > 0.0f || e != e) {
      local_max = ink2_nan_prop_max(local_max, max_logits[base_part + p]);
    }
  }
  local_max = ink2_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kInk2AttnWarps) ? s_red[lane_id] : ink2_neg_inf();
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;
  const bool has_valid_max = (global_max != ink2_neg_inf());

  float local_den = 0.0f;
  for (i32_t p = tid; p < num_parts; p += kInk2AttnThreads) {
    const float e = exp_sums[base_part + p];
    const float w = (has_valid_max && (e > 0.0f || e != e))
        ? expf(max_logits[base_part + p] - global_max)
        : 0.0f;
    if (p < 512) {
      s_weights[p] = w;
    }
    local_den = fmaf(e, w, local_den);
  }
  local_den = ink2_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kInk2AttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  const float lse_val =
      (den > 0.0f || den != den) ? __fadd_rn(global_max, logf(den)) : ink2_neg_inf();
  float sink_scale = 1.0f;
  if (extra.has_gate_sink != 0u) {
    const float sink_val = ink2_read_bf16_or_f32(
        sink_raw,
        static_cast<i64_t>(q_row) * extra.sink_row_stride + q_head,
        extra.sink_is_f32);
    sink_scale = ink2_precise_sigmoid(__fsub_rn(lse_val, sink_val));
  }
  const i64_t gate_row_base =
      static_cast<i64_t>(q_row) * extra.gate_row_stride +
      static_cast<i64_t>(q_head) * kInk2HeadDim;

  if (tid < kInk2HeadDim) {
    float num = 0.0f;
    const i64_t tmp_base = base_part * kInk2HeadDim + tid;
    for (i32_t p = 0; p < num_parts; ++p) {
      float w;
      if (p < 512) {
        w = s_weights[p];
      } else {
        const float e = exp_sums[base_part + p];
        w = (has_valid_max && (e > 0.0f || e != e))
            ? expf(max_logits[base_part + p] - global_max)
            : 0.0f;
      }
      if (w != 0.0f) {
        num = fmaf(tmp_out[tmp_base + static_cast<i64_t>(p) * kInk2HeadDim], w, num);
      }
    }
    float o_f = (den > 0.0f || den != den) ? __fdiv_rn(num, den) : 0.0f;
    if (extra.has_gate_sink != 0u) {
      const float g_val = ink2_read_bf16_or_f32(
          gate_raw, gate_row_base + tid, extra.gate_is_f32);
      o_f = ink2_apply_gate_sink(o_f, g_val, sink_scale);
    }
    out[out_row_base + tid] = ink2_f32_to_bf16(o_f);
    if (tid == 0 && extra.write_lse != 0u) {
      lse_out[qh_idx] = lse_val;
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 3: Inkling2 Paged Prefill / Verify Split-K (G=3, D=128)
//   IsInt8Ktm == true:  K [nb, Hkv, 32, 128] i8, V [nb, Hkv, 128, 32] i8, bs=32
//   IsInt8Ktm == false: K [nb, Hkv, 16, bs, 8] bf16, V [nb, Hkv, 128, bs] bf16
//   Int8Queries: exact dp4a.s32.s32 INT8 query scoring (only with IsInt8Ktm)
// Grid:  dim3((rows * group + 7) / 8, num_kv_heads, splits)
// Block: dim3(256, 1, 1), Dynamic SMEM: block_size * (IsInt8Ktm ? 132 : 130) * (IsInt8Ktm ? 1 : 2)
// =============================================================================
template <bool IsInt8Ktm, bool Int8Queries, bool HasTree>
__global__ void ink2_paged_prefill_split_cuda(
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    const u8_t* __restrict__ rel_bias_raw,
    const float* __restrict__ rel_bias_w,
    const u8_t* __restrict__ gate_raw,
    const u8_t* __restrict__ sink_raw,
    const u32_t* __restrict__ tree_rows,
    float* __restrict__ workspace,
    u16_t* __restrict__ out,
    float* __restrict__ lse_out,
    i64_t stats_offset,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t sliding_window,
    i32_t rel_extent,
    float scale,
    Ink2AttnExtra extra) {
  extern __shared__ u32_t s_dyn[];
  [[maybe_unused]] __shared__ float s_k_scale[32];
  [[maybe_unused]] __shared__ float s_v_scale[32];
  __shared__ float s_r[kInk2AttnWarps][16];

  const i32_t fused_tile = static_cast<i32_t>(blockIdx.x);
  const i32_t kv_head = static_cast<i32_t>(blockIdx.y);
  const i32_t split = static_cast<i32_t>(blockIdx.z);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;

  const i32_t group = num_q_heads / num_kv_heads;
  const i32_t num_fused = rows * group;
  const i32_t fused_idx = fused_tile * 8 + warp_id;
  const bool warp_active = fused_idx < num_fused;
  const i32_t my_row = warp_active ? (fused_idx / group) : 0;
  const i32_t my_q_head =
      warp_active ? (kv_head * group + (fused_idx % group)) : 0;
  const i64_t my_qh_idx =
      static_cast<i64_t>(my_row) * num_q_heads + my_q_head;

  u32_t my_ancestors = 0u;
  u32_t my_depth = 0u;
  if constexpr (HasTree) {
    if (warp_active) {
      my_ancestors = tree_rows[static_cast<i64_t>(my_row) * 2 + 0];
      my_depth = tree_rows[static_cast<i64_t>(my_row) * 2 + 1] >> 16u;
    }
  } else {
    (void)tree_rows;
  }

  const i32_t my_slot_pos = committed_tokens + my_row;
  const i32_t my_causal_end = my_slot_pos + 1;
  const i32_t my_q_pos =
      HasTree ? (committed_tokens + static_cast<i32_t>(my_depth)) : my_slot_pos;
  const i32_t my_row_lower =
      (sliding_window > 0 && (my_q_pos + 1) > sliding_window)
          ? (my_q_pos + 1 - sliding_window)
          : 0;

  // CTA-uniform active block range across all active warps in this 8-warp tile.
  const i32_t tile_first_row = (fused_tile * 8) / group;
  const i32_t tile_last_fused =
      ((fused_tile * 8 + 7) < (num_fused - 1)) ? (fused_tile * 8 + 7) : (num_fused - 1);
  const i32_t tile_last_row = tile_last_fused / group;
  const i32_t window_pos =
      HasTree ? committed_tokens : (committed_tokens + tile_first_row);
  const i32_t tile_min_k =
      (sliding_window > 0 && (window_pos + 1) > sliding_window)
          ? (window_pos + 1 - sliding_window)
          : 0;
  const i32_t first_blk = tile_min_k / block_size;
  const i32_t tile_visible_tokens = committed_tokens + tile_last_row + 1;
  const i32_t last_blk = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t active_blks = (last_blk > first_blk) ? (last_blk - first_blk) : 0;
  const i32_t blocks_per_split =
      (active_blks > 0) ? ((active_blks + splits - 1) / splits) : 0;
  const i32_t blk_begin = first_blk + split * blocks_per_split;
  const i32_t blk_end = (blk_begin + blocks_per_split < last_blk)
      ? (blk_begin + blocks_per_split)
      : last_blk;

  float* stats = workspace + stats_offset;

  if (active_blks == 0 || blk_begin >= blk_end) {
    if (warp_active) {
      if (splits == 1) {
        if (lane_id == 0 && extra.write_lse != 0u) {
          lse_out[my_qh_idx] = ink2_neg_inf();
        }
        u16_t* row_out = out + my_qh_idx * kInk2HeadDim;
        #pragma unroll
        for (i32_t k = 0; k < 4; ++k) {
          row_out[lane_id + k * 32] = 0u;
        }
      } else {
        const i64_t slot = my_qh_idx * splits + split;
        if (lane_id == 0) {
          stats[slot * 2 + 0] = ink2_neg_inf();
          stats[slot * 2 + 1] = 0.0f;
        }
        float* part_out = workspace + slot * kInk2HeadDim;
        #pragma unroll
        for (i32_t k = 0; k < 4; ++k) {
          part_out[lane_id + k * 32] = 0.0f;
        }
      }
    }
    return;
  }

  // Earliest key position that can ever receive a non-zero rel_bias in this tile.
  const i32_t tile_bias_min_k =
      (rel_extent > 0 && (window_pos + 1) > rel_extent)
          ? (window_pos + 1 - rel_extent)
          : 0;

  // Load query into warp registers (or quantize for Int8Queries), and optional r_for_rel.
  [[maybe_unused]] float q_reg[4];
  [[maybe_unused]] u32_t q_i8 = 0u;
  float my_score_scale = Int8Queries ? 0.08838834764831845f : scale;

  if (warp_active) {
    const i64_t q_base = my_qh_idx * kInk2HeadDim;
    if constexpr (Int8Queries) {
      float qf[4];
      float maximum = 0.0f;
      u32_t finite = 1u;
      const i32_t d0 = lane_id * 4;
      #pragma unroll
      for (i32_t j = 0; j < 4; ++j) {
        const u16_t bits = q[q_base + d0 + j];
        if ((bits & 0x7f80u) == 0x7f80u) {
          finite = 0u;
        }
        const float vf = ink2_bf16_to_f32(bits);
        qf[j] = vf;
        maximum = fmaxf(maximum, fabsf(vf));
      }
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 16));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 8));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 4));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
      finite &= __shfl_xor_sync(0xffffffffu, finite, 16);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 8);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 4);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 2);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 1);

      const bool coded = maximum > 0x1p-100f;
      const float row_scale = coded ? __fdiv_rn(maximum, 127.0f) : 0.0f;
      const float inv = coded ? __fdiv_rn(127.0f, maximum) : 0.0f;
      const u32_t scale_bits =
          (finite != 0u) ? __float_as_uint(row_scale) : 0x7fc00000u;
      my_score_scale = my_score_scale * __uint_as_float(scale_bits);

      const u32_t b0 = static_cast<u32_t>(
          static_cast<u8_t>(static_cast<i8_t>(ink2_clamp_i8_q(qf[0] * inv))));
      const u32_t b1 = static_cast<u32_t>(
          static_cast<u8_t>(static_cast<i8_t>(ink2_clamp_i8_q(qf[1] * inv))));
      const u32_t b2 = static_cast<u32_t>(
          static_cast<u8_t>(static_cast<i8_t>(ink2_clamp_i8_q(qf[2] * inv))));
      const u32_t b3 = static_cast<u32_t>(
          static_cast<u8_t>(static_cast<i8_t>(ink2_clamp_i8_q(qf[3] * inv))));
      q_i8 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    } else {
      const i32_t d0 = lane_id * 4;
      #pragma unroll
      for (i32_t k = 0; k < 4; ++k) {
        q_reg[k] = ink2_bf16_to_f32(q[q_base + d0 + k]);
      }
    }
    if (extra.rel_mode == 2u && rel_extent > 0 && lane_id < 16) {
      const float* r_ptr = reinterpret_cast<const float*>(rel_bias_raw);
      s_r[warp_id][lane_id] = r_ptr[my_qh_idx * 16 + lane_id];
    }
  }
  __syncwarp();

  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float row_max = ink2_neg_inf();
  float row_sum = 0.0f;

  [[maybe_unused]] u16_t* s_kv_u16 = reinterpret_cast<u16_t*>(s_dyn);
  [[maybe_unused]] i8_t* s_kv_i8 = reinterpret_cast<i8_t*>(s_dyn);
  uint4* s_kv_u4 = reinterpret_cast<uint4*>(s_dyn);
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);

  constexpr i32_t kKChunks = IsInt8Ktm ? 8 : 16;
  constexpr i32_t kVStride = IsInt8Ktm ? 132 : 130;
  const i32_t k_total_vecs = kKChunks * block_size;
  const i32_t v_chunks = IsInt8Ktm ? 2 : (block_size >> 3);
  const i32_t v_total_vecs = kInk2HeadDim * v_chunks;
  const i64_t rel_bias_row_base = my_qh_idx * static_cast<i64_t>(rel_extent);

  for (i32_t lb = blk_begin; lb < blk_end; ++lb) {
)cuda"
R"cuda(
    const i32_t blk_idx = block_table[lb];
    const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;
    const i32_t blk_start = lb * block_size;
    const i32_t blk_tokens = (blk_start + block_size <= tile_visible_tokens)
        ? block_size
        : (tile_visible_tokens - blk_start);

    // 1. All 256 threads cooperatively stage K [block_size, 128] + scales.
    for (i32_t idx = tid; idx < k_total_vecs; idx += kInk2AttnThreads) {
      if constexpr (IsInt8Ktm) {
        s_kv_u4[idx] = k_pool_u4[bh * k_total_vecs + idx];
      } else {
        const i32_t c = idx / block_size;
        const i32_t t = idx % block_size;
        s_kv_u4[t * kKChunks + c] = k_pool_u4[bh * k_total_vecs + idx];
      }
    }
    if constexpr (IsInt8Ktm) {
      if (tid < block_size) {
        const i64_t sc_idx = bh * block_size + tid;
        s_k_scale[tid] = k_scale[sc_idx];
        s_v_scale[tid] = v_scale[sc_idx];
      }
    }
    __syncthreads();

    // 2. Per-warp Q * K^T + optional rel_bias + online softmax.
    const bool has_valid_in_blk = warp_active && (blk_start < my_causal_end) &&
        (blk_start + blk_tokens > my_row_lower);
    const bool blk_has_bias = (rel_extent > 0) && (extra.rel_mode != 0u) &&
        (blk_start + block_size > tile_bias_min_k);
    float rescale = 1.0f;
    float p = 0.0f;

    if (has_valid_in_blk) {
      float my_score = 0.0f;
      for (i32_t t = 0; t < blk_tokens; ++t) {
        float dot_f;
        if constexpr (Int8Queries) {
          const u32_t* k_row_u32 =
              reinterpret_cast<const u32_t*>(s_kv_i8 + t * kInk2HeadDim);
          const i32_t idot = ink2_dp4a_s32(q_i8, k_row_u32[lane_id], 0);
          dot_f = static_cast<float>(ink2_warp_sum_i32(idot));
        } else {
          float dot = 0.0f;
          if constexpr (IsInt8Ktm) {
            const u32_t kw = reinterpret_cast<const u32_t*>(
                s_kv_i8 + t * kInk2HeadDim)[lane_id];
            dot = fmaf(q_reg[0], static_cast<float>(static_cast<i8_t>(kw & 0xffu)), dot);
            dot = fmaf(q_reg[1], static_cast<float>(static_cast<i8_t>((kw >> 8) & 0xffu)), dot);
            dot = fmaf(q_reg[2], static_cast<float>(static_cast<i8_t>((kw >> 16) & 0xffu)), dot);
            dot = fmaf(q_reg[3], static_cast<float>(static_cast<i8_t>((kw >> 24) & 0xffu)), dot);
          } else {
            const uint2 kw = reinterpret_cast<const uint2*>(
                s_kv_u16 + t * kInk2HeadDim)[lane_id];
            dot = fmaf(q_reg[0], ink2_bf16_to_f32(static_cast<u16_t>(kw.x & 0xffffu)), dot);
            dot = fmaf(q_reg[1], ink2_bf16_to_f32(static_cast<u16_t>(kw.x >> 16)), dot);
            dot = fmaf(q_reg[2], ink2_bf16_to_f32(static_cast<u16_t>(kw.y & 0xffffu)), dot);
            dot = fmaf(q_reg[3], ink2_bf16_to_f32(static_cast<u16_t>(kw.y >> 16)), dot);
          }
          dot_f = ink2_warp_sum(dot);
        }
        if (lane_id == t) {
          my_score = dot_f;
        }
      }

      const i32_t k_pos = blk_start + lane_id;
      const bool valid = (lane_id < blk_tokens) && (k_pos >= my_row_lower) &&
          (k_pos < my_causal_end) &&
          ink2_tree_visible<HasTree>(k_pos, committed_tokens, my_ancestors);
      float s = ink2_neg_inf();
      if (valid) {
        if constexpr (IsInt8Ktm) {
          s = (my_score * s_k_scale[lane_id]) * my_score_scale;
        } else {
          s = my_score * my_score_scale;
        }
        if (blk_has_bias) {
          const i32_t dist = ink2_tree_dist<HasTree>(
              k_pos, committed_tokens, my_q_pos, my_ancestors, my_depth);
          if (dist >= 0 && dist < rel_extent) {
            if (extra.rel_mode == 2u) {
              s += ink2_rel_dot16(
                  s_r[warp_id], rel_bias_w + static_cast<i64_t>(dist) * 16);
            } else {
              s += ink2_read_bf16_or_f32(
                  rel_bias_raw, rel_bias_row_base + dist, extra.rel_bias_is_f32);
            }
          }
        }
      }

      const float blk_max = ink2_warp_nan_prop_max(s);
      const float new_max = ink2_nan_prop_max(row_max, blk_max);
      const bool finite_new = (new_max != ink2_neg_inf());
      if (row_max != ink2_neg_inf() || (row_max != row_max)) {
        rescale = (new_max == row_max) ? 1.0f : expf(row_max - new_max);
      } else {
        rescale = 0.0f;
      }
      p = (valid && finite_new) ? expf(s - new_max) : 0.0f;
      const float blk_sum = ink2_warp_sum(p);
      row_sum = row_sum * rescale + blk_sum;
      row_max = new_max;
      if constexpr (IsInt8Ktm) {
        p = valid ? (p * s_v_scale[lane_id]) : 0.0f;
      }
    }
    __syncthreads();

    // 3. All 256 threads cooperatively stage V transposed to [block_size, kVStride].
    for (i32_t idx = tid; idx < v_total_vecs; idx += kInk2AttnThreads) {
      const i32_t d = idx / v_chunks;
      const i32_t vc = idx % v_chunks;
      const uint4 v4 = v_pool_u4[bh * v_total_vecs + idx];
      const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
      if constexpr (!IsInt8Ktm) {
        const i32_t t0 = vc << 3;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_u16[(t0 + 2 * w) * kVStride + d] =
              static_cast<u16_t>(ww & 0xffffu);
          s_kv_u16[(t0 + 2 * w + 1) * kVStride + d] =
              static_cast<u16_t>(ww >> 16);
        }
      } else {
        const i32_t t0 = vc << 4;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_i8[(t0 + 4 * w + 0) * kVStride + d] =
              static_cast<i8_t>(ww & 0xffu);
          s_kv_i8[(t0 + 4 * w + 1) * kVStride + d] =
              static_cast<i8_t>((ww >> 8) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 2) * kVStride + d] =
              static_cast<i8_t>((ww >> 16) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 3) * kVStride + d] =
              static_cast<i8_t>((ww >> 24) & 0xffu);
        }
      }
    }
    __syncthreads();

    // 4. Per-warp rescale + P * V accumulation.
    if (has_valid_in_blk) {
      if (rescale != 1.0f) {
        #pragma unroll
        for (i32_t k = 0; k < 4; ++k) {
          o_acc[k] *= rescale;
        }
      }
      for (i32_t t = 0; t < blk_tokens; ++t) {
        const float pt = __shfl_sync(0xffffffffu, p, t);
        if (pt == 0.0f) {
          continue;
        }
        #pragma unroll
        for (i32_t k = 0; k < 4; ++k) {
          const i32_t d = lane_id + k * 32;
          float vf;
          if constexpr (IsInt8Ktm) {
            vf = static_cast<float>(s_kv_i8[t * kVStride + d]);
          } else {
            vf = ink2_bf16_to_f32(s_kv_u16[t * kVStride + d]);
          }
          o_acc[k] = fmaf(pt, vf, o_acc[k]);
        }
      }
    }
    __syncthreads();
  }

  // Write direct BF16 output (+ optional gate/sink & LSE) when splits == 1,
  // or FP32 partials + stats into workspace when splits > 1.
  if (warp_active) {
    if (splits == 1) {
      const bool has_sum = (row_sum > 0.0f || row_sum != row_sum);
      const float lse_val =
          has_sum ? __fadd_rn(row_max, logf(row_sum)) : ink2_neg_inf();
      float sink_scale = 1.0f;
      if (extra.has_gate_sink != 0u) {
        const float sink_val = ink2_read_bf16_or_f32(
            sink_raw,
            static_cast<i64_t>(my_row) * extra.sink_row_stride + my_q_head,
            extra.sink_is_f32);
        sink_scale = ink2_precise_sigmoid(__fsub_rn(lse_val, sink_val));
      }
      const i64_t gate_row_base =
          static_cast<i64_t>(my_row) * extra.gate_row_stride +
          static_cast<i64_t>(my_q_head) * kInk2HeadDim;
      u16_t* row_out = out + my_qh_idx * kInk2HeadDim;
      #pragma unroll
      for (i32_t k = 0; k < 4; ++k) {
        const i32_t d = lane_id + k * 32;
        float o_f = has_sum ? __fdiv_rn(o_acc[k], row_sum) : 0.0f;
        if (extra.has_gate_sink != 0u) {
          const float g_val = ink2_read_bf16_or_f32(
              gate_raw, gate_row_base + d, extra.gate_is_f32);
          o_f = ink2_apply_gate_sink(o_f, g_val, sink_scale);
        }
        row_out[d] = ink2_f32_to_bf16(o_f);
      }
      if (lane_id == 0 && extra.write_lse != 0u) {
        lse_out[my_qh_idx] = lse_val;
      }
    } else {
      const i64_t slot = my_qh_idx * splits + split;
      if (lane_id == 0) {
        stats[slot * 2 + 0] =
            (row_sum > 0.0f || row_sum != row_sum) ? row_max : ink2_neg_inf();
        stats[slot * 2 + 1] = row_sum;
      }
      float* part_out = workspace + slot * kInk2HeadDim;
      #pragma unroll
      for (i32_t k = 0; k < 4; ++k) {
        part_out[lane_id + k * 32] = o_acc[k];
      }
    }
  }
}

)cuda"
R"cuda(
// =============================================================================
// Kernel 4: Inkling2 Paged Prefill Split-K Reduction
// Grid:  dim3(rows, num_q_heads, 1)
// Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void ink2_paged_prefill_reduce_cuda(
    const float* __restrict__ workspace,
    u16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const u8_t* __restrict__ gate_raw,
    const u8_t* __restrict__ sink_raw,
    i64_t stats_offset,
    i32_t rows,
    i32_t splits,
    i32_t num_q_heads,
    Ink2AttnExtra extra,
    const i32_t* __restrict__ cu_seqlens_q,
    i32_t num_seqs,
    i32_t min_q_span) {
  __shared__ float s_weights[128];
  __shared__ float s_red[kInk2AttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  const i32_t row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  if (row >= rows || q_head >= num_q_heads) {
    return;
  }
  if (cu_seqlens_q != nullptr && min_q_span > 1) {
    const i32_t seq_idx = ink2_find_seq_varlen(cu_seqlens_q, row, num_seqs);
    const i32_t q_len = cu_seqlens_q[seq_idx + 1] - cu_seqlens_q[seq_idx];
    if (q_len < min_q_span) {
      return;
    }
  }

  const i64_t qh_idx = static_cast<i64_t>(row) * num_q_heads + q_head;
  const float* stats = workspace + stats_offset;
  const i64_t base_split = qh_idx * splits;

  float local_max = ink2_neg_inf();
  for (i32_t sp = tid; sp < splits; sp += kInk2AttnThreads) {
    const float e = stats[(base_split + sp) * 2 + 1];
    if (e > 0.0f || e != e) {
      local_max = ink2_nan_prop_max(local_max, stats[(base_split + sp) * 2 + 0]);
    }
  }
  local_max = ink2_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kInk2AttnWarps) ? s_red[lane_id] : ink2_neg_inf();
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = ink2_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;
  const bool has_valid_max = (global_max != ink2_neg_inf());

  float local_den = 0.0f;
  for (i32_t sp = tid; sp < splits; sp += kInk2AttnThreads) {
    const float m = stats[(base_split + sp) * 2 + 0];
    const float e = stats[(base_split + sp) * 2 + 1];
    const float w =
        (has_valid_max && (e > 0.0f || e != e)) ? expf(m - global_max) : 0.0f;
    s_weights[sp] = w;
    local_den = fmaf(e, w, local_den);
  }
  local_den = ink2_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kInk2AttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  const bool has_den = (den > 0.0f || den != den);
  const float lse_val =
      has_den ? __fadd_rn(global_max, logf(den)) : ink2_neg_inf();
  float sink_scale = 1.0f;
  if (extra.has_gate_sink != 0u) {
    const float sink_val = ink2_read_bf16_or_f32(
        sink_raw,
        static_cast<i64_t>(row) * extra.sink_row_stride + q_head,
        extra.sink_is_f32);
    sink_scale = ink2_precise_sigmoid(__fsub_rn(lse_val, sink_val));
  }
  const i64_t gate_row_base =
      static_cast<i64_t>(row) * extra.gate_row_stride +
      static_cast<i64_t>(q_head) * kInk2HeadDim;

  if (tid < kInk2HeadDim) {
    float num = 0.0f;
    const i64_t part_base = base_split * kInk2HeadDim + tid;
    for (i32_t sp = 0; sp < splits; ++sp) {
      const float w = s_weights[sp];
      if (w != 0.0f) {
        num = fmaf(
            workspace[part_base + static_cast<i64_t>(sp) * kInk2HeadDim], w, num);
      }
    }
    float o_f = has_den ? __fdiv_rn(num, den) : 0.0f;
    if (extra.has_gate_sink != 0u) {
      const float g_val = ink2_read_bf16_or_f32(
          gate_raw, gate_row_base + tid, extra.gate_is_f32);
      o_f = ink2_apply_gate_sink(o_f, g_val, sink_scale);
    }
    out[qh_idx * kInk2HeadDim + tid] = ink2_f32_to_bf16(o_f);
    if (tid == 0 && extra.write_lse != 0u) {
      lse_out[qh_idx] = lse_val;
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 5: SM80+ Tensor Core FlashAttention-2 Paged Prefill Turbo
//   GQA-3 Packed (BQ_PAIRS=128 = 43-44 toks x 3 heads, BK=64 = 2x32-tok blocks,
//   D=128, 8 warps = 256 threads, __launch_bounds__(256, 1), static SMEM 36.5 KB).
//   - IS_INT8 == false: K [nb, Hkv, 16, 32, 8] bf16, V [nb, Hkv, 128, 32] bf16
//   - IS_INT8 == true:  K [nb, Hkv, 32, 128] i8, V [nb, Hkv, 128, 32] i8,
//                       k_scale / v_scale [nb, Hkv, 32] f32
//   - HAS_REL_W == true: CTA-shared sW_rel[128, 16] BF16 (4 KB, pre-scaled by
//     log2e) + Tensor Core R[16, 16] @ sW_rel^T (9 m16n8k16 MMAs/warp) +
//     register Toeplitz warp-shuffle (ZERO sB_rel SMEM, ZERO DRAM rel_bias_w
//     inner-loop thrashing!).
//   - Direct BF16 (+ optional gate/sink & LSE) writeout when splits == 1;
//     exact workspace FP32 partials + natural-log stats when splits > 1.
// Grid:  dim3((rows * 3 + 127) / 128, num_kv_heads, splits)
// Block: dim3(256, 1, 1), Dynamic SMEM: 0
// =============================================================================
static constexpr float kInk2Log2E = 1.4426950408889634f;
static constexpr float kInk2Ln2 = 0.6931471805599453f;

__device__ __forceinline__ u32_t ink2_tc_pack_bf16x2(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const u32_t*>(&v);
#else
  return static_cast<u32_t>(ink2_f32_to_bf16(lo)) |
      (static_cast<u32_t>(ink2_f32_to_bf16(hi)) << 16);
#endif
}

__device__ __forceinline__ u32_t ink2_tc_s8x2_to_bf16x2(u32_t packed16) {
  const float f0 = static_cast<float>(static_cast<i8_t>(packed16 & 0xFFu));
  const float f1 = static_cast<float>(static_cast<i8_t>((packed16 >> 8) & 0xFFu));
  return ink2_tc_pack_bf16x2(f0, f1);
}

__device__ __forceinline__ uint4 ink2_tc_s8x8_to_bf16x8(u32_t w0, u32_t w1) {
  uint4 out;
  out.x = ink2_tc_s8x2_to_bf16x2(w0 & 0xFFFFu);
  out.y = ink2_tc_s8x2_to_bf16x2(w0 >> 16);
  out.z = ink2_tc_s8x2_to_bf16x2(w1 & 0xFFFFu);
  out.w = ink2_tc_s8x2_to_bf16x2(w1 >> 16);
  return out;
}

__device__ __forceinline__ i32_t ink2_tc_swiz_k_bf16(i32_t row, i32_t c8) {
  return row * 128 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ i32_t ink2_tc_swiz_v64_bf16(i32_t d, i32_t c8) {
  return d * 64 + ((c8 ^ (d & 7)) << 3);
}

__device__ __forceinline__ i32_t ink2_tc_swiz_wrel(i32_t row, i32_t c8) {
  return row * 16 + ((c8 ^ ((row >> 2) & 1)) << 3);
}

__device__ __forceinline__ void ink2_tc_fetch_wrel(
    float4& f0, float4& f1,
    const float4* __restrict__ w4_base,
    i32_t cta_d_hi,
    i32_t rel_extent,
    i32_t tid) {
  const i32_t w_row = tid >> 1;
  const i32_t w_c8 = tid & 1;
  const i32_t d = cta_d_hi - w_row;
  if (static_cast<u32_t>(d) < static_cast<u32_t>(rel_extent)) {
    const float4* src = w4_base + static_cast<i64_t>(d) * 4 + w_c8 * 2;
    f0 = __ldg(src + 0);
    f1 = __ldg(src + 1);
  } else {
    f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

__device__ __forceinline__ void ink2_tc_store_wrel_bf16(
    u16_t* sW_rel, float4 f0, float4 f1, i32_t tid) {
  const i32_t w_row = tid >> 1;
  const i32_t w_c8 = tid & 1;
  uint4 packed;
  packed.x = ink2_tc_pack_bf16x2(f0.x * kInk2Log2E, f0.y * kInk2Log2E);
  packed.y = ink2_tc_pack_bf16x2(f0.z * kInk2Log2E, f0.w * kInk2Log2E);
  packed.z = ink2_tc_pack_bf16x2(f1.x * kInk2Log2E, f1.y * kInk2Log2E);
  packed.w = ink2_tc_pack_bf16x2(f1.z * kInk2Log2E, f1.w * kInk2Log2E);
  *reinterpret_cast<uint4*>(&sW_rel[ink2_tc_swiz_wrel(w_row, w_c8)]) = packed;
}

__device__ __forceinline__ void ink2_tc_load_wrel_bf16(
    u16_t* sW_rel,
    const float4* __restrict__ w4_base,
    i32_t cta_d_hi,
    i32_t rel_extent,
    i32_t tid) {
  float4 f0, f1;
  ink2_tc_fetch_wrel(f0, f1, w4_base, cta_d_hi, rel_extent, tid);
  ink2_tc_store_wrel_bf16(sW_rel, f0, f1, tid);
}

__device__ __forceinline__ void ink2_tc_shfl_bias_tile(
    float out_s[4],
    const float raw_b[4],
    i32_t lane0_e, i32_t lane0_o,
    i32_t lane1_e, i32_t lane1_o) {
  out_s[0] = __shfl_sync(0xffffffffu, raw_b[0], lane0_e);
  out_s[1] = __shfl_sync(0xffffffffu, raw_b[1], lane0_o);
  out_s[2] = __shfl_sync(0xffffffffu, raw_b[2], lane1_e);
  out_s[3] = __shfl_sync(0xffffffffu, raw_b[3], lane1_o);
}

__device__ __forceinline__ void ink2_tc_load_k64_bf16(
    u16_t* sK_bf,
    const uint4* __restrict__ k_pool_u4,
    i64_t bh0,
    i32_t blk_tokens0,
    bool has_b1,
    i64_t bh1,
    i32_t blk_tokens1,
    i32_t tid) {
  const uint4* base0 = k_pool_u4 + bh0 * 512;
  if (blk_tokens0 == 32 && has_b1 && blk_tokens1 == 32) {
    const uint4* base1 = k_pool_u4 + bh1 * 512;
    #pragma unroll
    for (i32_t i = 0; i < 2; ++i) {
      const i32_t idx = i * 256 + tid;
      const i32_t c8 = idx >> 5;
      const i32_t row = idx & 31;
      ptx_cp_async16_cg(&sK_bf[ink2_tc_swiz_k_bf16(row, c8)], base0 + idx);
      ptx_cp_async16_cg(&sK_bf[ink2_tc_swiz_k_bf16(32 + row, c8)], base1 + idx);
    }
  } else {
    const uint4* base1 = has_b1 ? (k_pool_u4 + bh1 * 512) : base0;
    #pragma unroll
    for (i32_t i = 0; i < 2; ++i) {
      const i32_t idx = i * 256 + tid;
      const i32_t c8 = idx >> 5;
      const i32_t row = idx & 31;
      ptx_cp_async16_cg_zfill(
          &sK_bf[ink2_tc_swiz_k_bf16(row, c8)], base0 + idx, row < blk_tokens0);
      ptx_cp_async16_cg_zfill(
          &sK_bf[ink2_tc_swiz_k_bf16(32 + row, c8)], base1 + idx,
          has_b1 && (row < blk_tokens1));
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void ink2_tc_load_v64_bf16(
    u16_t* sV_bf,
    const uint4* __restrict__ v_pool_u4,
    i64_t bh0,
    i32_t blk_tokens0,
    bool has_b1,
    i64_t bh1,
    i32_t blk_tokens1,
    i32_t tid) {
  const uint4* base0 = v_pool_u4 + bh0 * 512;
  if (blk_tokens0 == 32 && has_b1 && blk_tokens1 == 32) {
    const uint4* base1 = v_pool_u4 + bh1 * 512;
    #pragma unroll
    for (i32_t i = 0; i < 2; ++i) {
      const i32_t idx = i * 256 + tid;
      const i32_t d = idx >> 2;
      const i32_t c8 = idx & 3;
      ptx_cp_async16_cg(&sV_bf[ink2_tc_swiz_v64_bf16(d, c8)], base0 + idx);
      ptx_cp_async16_cg(&sV_bf[ink2_tc_swiz_v64_bf16(d, 4 + c8)], base1 + idx);
    }
  } else {
    const uint4* base1 = has_b1 ? (v_pool_u4 + bh1 * 512) : base0;
    #pragma unroll
    for (i32_t i = 0; i < 2; ++i) {
      const i32_t idx = i * 256 + tid;
      const i32_t d = idx >> 2;
      const i32_t c8 = idx & 3;
      ptx_cp_async16_cg_zfill(
          &sV_bf[ink2_tc_swiz_v64_bf16(d, c8)], base0 + idx, (c8 << 3) < blk_tokens0);
      ptx_cp_async16_cg_zfill(
          &sV_bf[ink2_tc_swiz_v64_bf16(d, 4 + c8)], base1 + idx,
          has_b1 && ((c8 << 3) < blk_tokens1));
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void ink2_tc_fetch_i8_64(
    uint4& v0, uint4& v1,
    const uint4* __restrict__ pool_u4,
    i64_t bh0,
    bool has_b1,
    i64_t bh1,
    i32_t tid) {
  v0 = __ldg(pool_u4 + bh0 * 256 + tid);
  v1 = has_b1 ? __ldg(pool_u4 + bh1 * 256 + tid) : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void ink2_tc_store_k64_i8_to_bf16(
    u16_t* sK_bf, uint4 v0, uint4 v1, i32_t tid) {
  const i32_t c16 = tid & 7;
  const i32_t row0 = tid >> 3;
  *reinterpret_cast<uint4*>(&sK_bf[ink2_tc_swiz_k_bf16(row0, c16 * 2)]) =
      ink2_tc_s8x8_to_bf16x8(v0.x, v0.y);
  *reinterpret_cast<uint4*>(&sK_bf[ink2_tc_swiz_k_bf16(row0, c16 * 2 + 1)]) =
      ink2_tc_s8x8_to_bf16x8(v0.z, v0.w);
  const i32_t row1 = 32 + row0;
  *reinterpret_cast<uint4*>(&sK_bf[ink2_tc_swiz_k_bf16(row1, c16 * 2)]) =
      ink2_tc_s8x8_to_bf16x8(v1.x, v1.y);
  *reinterpret_cast<uint4*>(&sK_bf[ink2_tc_swiz_k_bf16(row1, c16 * 2 + 1)]) =
      ink2_tc_s8x8_to_bf16x8(v1.z, v1.w);
}

__device__ __forceinline__ void ink2_tc_store_v64_i8_to_bf16(
    u16_t* sV_bf, uint4 v0, uint4 v1, i32_t tid) {
  const i32_t c16 = tid & 1;
  const i32_t d = tid >> 1;
  *reinterpret_cast<uint4*>(&sV_bf[ink2_tc_swiz_v64_bf16(d, c16 * 2)]) =
      ink2_tc_s8x8_to_bf16x8(v0.x, v0.y);
  *reinterpret_cast<uint4*>(&sV_bf[ink2_tc_swiz_v64_bf16(d, c16 * 2 + 1)]) =
      ink2_tc_s8x8_to_bf16x8(v0.z, v0.w);
  *reinterpret_cast<uint4*>(&sV_bf[ink2_tc_swiz_v64_bf16(d, 4 + c16 * 2)]) =
      ink2_tc_s8x8_to_bf16x8(v1.x, v1.y);
  *reinterpret_cast<uint4*>(&sV_bf[ink2_tc_swiz_v64_bf16(d, 4 + c16 * 2 + 1)]) =
      ink2_tc_s8x8_to_bf16x8(v1.z, v1.w);
}

__device__ __forceinline__ void ink2_tc_load_scales64(
    float* sKScale,
    float* sVScale,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    i64_t bh0,
    i32_t blk_tokens0,
    bool has_b1,
    i64_t bh1,
    i32_t blk_tokens1,
    float scale_log2,
    i32_t tid) {
  if (tid < 64) {
    if (tid < 32) {
      if (tid < blk_tokens0) {
        const i64_t sc_idx = bh0 * 32 + tid;
        sKScale[tid] = __ldg(k_scale + sc_idx) * scale_log2;
        sVScale[tid] = __ldg(v_scale + sc_idx);
      } else {
        sKScale[tid] = 0.0f;
        sVScale[tid] = 0.0f;
      }
    } else {
      const i32_t j = tid - 32;
      if (has_b1 && j < blk_tokens1) {
        const i64_t sc_idx = bh1 * 32 + j;
        sKScale[tid] = __ldg(k_scale + sc_idx) * scale_log2;
        sVScale[tid] = __ldg(v_scale + sc_idx);
      } else {
        sKScale[tid] = 0.0f;
        sVScale[tid] = 0.0f;
      }
    }
  }
}
)cuda"
R"cuda(
template <bool IS_INT8, bool LOCAL>
__device__ __forceinline__ void ink2_tc_apply_relw_tile_nt(
    float s_nt[4],
    const float cur_s[4],
    const float nxt_s[4],
    const float* sKScale,
    float scale_log2,
    i32_t nt,
    i32_t tid_in_grp,
    i32_t k_start,
    i32_t tile_tokens,
    i32_t q_pos0,
    i32_t q_pos1,
    i32_t sliding_window,
    bool warp_is_full,
    bool e0_cur, bool o0_cur, bool odd0,
    bool e1_cur, bool o1_cur, bool odd1,
    float& local_max0,
    float& local_max1) {
  const float ve0 = e0_cur ? cur_s[0] : nxt_s[0];
  const float vo0 = o0_cur ? cur_s[1] : nxt_s[1];
  const float b00 = odd0 ? vo0 : ve0;
  const float b01 = odd0 ? ve0 : vo0;
  const float ve1 = e1_cur ? cur_s[2] : nxt_s[2];
  const float vo1 = o1_cur ? cur_s[3] : nxt_s[3];
  const float b10 = odd1 ? vo1 : ve1;
  const float b11 = odd1 ? ve1 : vo1;
  const i32_t col0 = nt * 8 + 2 * tid_in_grp;
  const i32_t col1 = col0 + 1;
  const float sc0 = IS_INT8 ? sKScale[col0] : scale_log2;
  const float sc1 = IS_INT8 ? sKScale[col1] : scale_log2;
  if (warp_is_full) {
    const float v00 = fmaf(s_nt[0], sc0, b00);
    const float v01 = fmaf(s_nt[1], sc1, b01);
    const float v10 = fmaf(s_nt[2], sc0, b10);
    const float v11 = fmaf(s_nt[3], sc1, b11);
    s_nt[0] = v00;
    s_nt[1] = v01;
    s_nt[2] = v10;
    s_nt[3] = v11;
    local_max0 = fmaxf(local_max0, fmaxf(v00, v01));
    local_max1 = fmaxf(local_max1, fmaxf(v10, v11));
  } else {
    float v00 = ink2_neg_inf();
    if (col0 < tile_tokens) {
      const i32_t dist = q_pos0 - (k_start + col0);
      if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
        v00 = fmaf(s_nt[0], sc0, b00);
      }
    }
    float v01 = ink2_neg_inf();
    if (col1 < tile_tokens) {
      const i32_t dist = q_pos0 - (k_start + col1);
      if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
        v01 = fmaf(s_nt[1], sc1, b01);
      }
    }
    float v10 = ink2_neg_inf();
    if (col0 < tile_tokens) {
      const i32_t dist = q_pos1 - (k_start + col0);
      if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
        v10 = fmaf(s_nt[2], sc0, b10);
      }
    }
    float v11 = ink2_neg_inf();
    if (col1 < tile_tokens) {
      const i32_t dist = q_pos1 - (k_start + col1);
      if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
        v11 = fmaf(s_nt[3], sc1, b11);
      }
    }
    s_nt[0] = v00;
    s_nt[1] = v01;
    s_nt[2] = v10;
    s_nt[3] = v11;
    local_max0 = fmaxf(local_max0, fmaxf(v00, v01));
    local_max1 = fmaxf(local_max1, fmaxf(v10, v11));
  }
}

template <bool IS_INT8, bool LOCAL, bool HAS_REL_W, bool HAS_GATE_SINK, bool WANT_LSE, bool IS_VARLEN>
__global__ __launch_bounds__(256, 1)
void ink2_paged_prefill_tc_cuda(
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    const u8_t* __restrict__ rel_bias_raw,
    const float* __restrict__ rel_bias_w,
    const u8_t* __restrict__ gate_raw,
    const u8_t* __restrict__ sink_raw,
    float* __restrict__ workspace,
    u16_t* __restrict__ out,
    float* __restrict__ lse_out,
    i64_t stats_offset,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t sliding_window,
    i32_t rel_extent,
    float scale,
    Ink2AttnExtra extra,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    i32_t max_blocks_per_seq,
    i32_t q_blocks_per_seq,
    i32_t min_q_span,
    const u32_t* __restrict__ tree_rows) {
  constexpr i32_t GQA = 3;
  constexpr i32_t BQ_PAIRS = 128;
  constexpr i32_t BK = 64;
  constexpr i32_t D = 128;
  constexpr i32_t D_TILES = 16;

  i32_t q_row_base = 0;
  i32_t seq_rows = rows;
  i32_t seq_committed = committed_tokens;
  const i32_t* seq_bt = block_table;
  i32_t total_pairs = 0;
  i32_t q_block = 0;
  if constexpr (IS_VARLEN) {
    const i32_t seq_idx = static_cast<i32_t>(blockIdx.x) / q_blocks_per_seq;
    const i32_t q_blk_rev =
        static_cast<i32_t>(blockIdx.x) - seq_idx * q_blocks_per_seq;
    q_row_base = cu_seqlens_q[seq_idx];
    seq_rows = cu_seqlens_q[seq_idx + 1] - q_row_base;
    if (seq_rows < min_q_span) {
      return;
    }
    total_pairs = seq_rows * GQA;
    const i32_t seq_num_q_blocks = (total_pairs + BQ_PAIRS - 1) / BQ_PAIRS;
    if (q_blk_rev >= seq_num_q_blocks) {
      return;
    }
    q_block = seq_num_q_blocks - 1 - q_blk_rev;
    seq_committed = seq_lens[seq_idx] - seq_rows;
    seq_bt = block_table + static_cast<i64_t>(seq_idx) * max_blocks_per_seq;
  } else {
    (void)seq_lens;
    (void)cu_seqlens_q;
    (void)max_blocks_per_seq;
    (void)q_blocks_per_seq;
    (void)min_q_span;
    total_pairs = seq_rows * GQA;
    const i32_t num_q_blocks = (total_pairs + BQ_PAIRS - 1) / BQ_PAIRS;
    q_block = num_q_blocks - 1 - static_cast<i32_t>(blockIdx.x);
  }
  const i32_t kv_head = static_cast<i32_t>(blockIdx.y);
  const i32_t split = static_cast<i32_t>(blockIdx.z);

  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp = tid >> 5;
  const i32_t lane = tid & 31;
  const i32_t group_id = lane >> 2;
  const i32_t tid_in_grp = lane & 3;

  const bool has_tree = (tree_rows != nullptr);
  const i32_t cta_pair_start = q_block * BQ_PAIRS;
  const i32_t cta_pair_last =
      (cta_pair_start + BQ_PAIRS - 1 < total_pairs - 1)
          ? (cta_pair_start + BQ_PAIRS - 1)
          : (total_pairs - 1);
  const i32_t cta_first_tok = cta_pair_start / GQA;
  const i32_t cta_last_tok = cta_pair_last / GQA;
  const i32_t cta_min_q_pos =
      has_tree ? seq_committed : (seq_committed + cta_first_tok);
  const i32_t cta_max_q_pos = seq_committed + cta_last_tok;
  const i32_t tile_visible_tokens = cta_max_q_pos + 1;

  const i32_t w0 = cta_pair_start + warp * 16;
  const bool warp_active = (w0 < total_pairs);
  const i32_t w_last_pair =
      (w0 + 15 < total_pairs - 1) ? (w0 + 15) : (total_pairs - 1);
  const i32_t w_first_tok = warp_active ? (w0 / GQA) : 0;
  const i32_t w_last_tok = warp_active ? (w_last_pair / GQA) : 0;
  const i32_t w_min_q_pos =
      has_tree ? seq_committed : (seq_committed + w_first_tok);
  const i32_t w_max_q_pos = seq_committed + w_last_tok;

  const i32_t pair0 = w0 + group_id;
  const i32_t pair1 = pair0 + 8;
  const bool ok0 = (pair0 < total_pairs);
  const bool ok1 = (pair1 < total_pairs);
  const i32_t row0 = ok0 ? (pair0 / GQA) : w_last_tok;
  const i32_t row1 = ok1 ? (pair1 / GQA) : w_last_tok;
  const i32_t g_row0 = q_row_base + row0;
  const i32_t g_row1 = q_row_base + row1;
  const i32_t q_head0 = ok0 ? (kv_head * GQA + (pair0 - row0 * GQA)) : (kv_head * GQA);
  const i32_t q_head1 = ok1 ? (kv_head * GQA + (pair1 - row1 * GQA)) : (kv_head * GQA);
  u32_t anc0 = 0u, depth0 = 0u;
  u32_t anc1 = 0u, depth1 = 0u;
  if (has_tree) {
    if (ok0) {
      anc0 = tree_rows[static_cast<i64_t>(g_row0) * 2 + 0];
      depth0 = tree_rows[static_cast<i64_t>(g_row0) * 2 + 1] >> 16u;
    }
    if (ok1) {
      anc1 = tree_rows[static_cast<i64_t>(g_row1) * 2 + 0];
      depth1 = tree_rows[static_cast<i64_t>(g_row1) * 2 + 1] >> 16u;
    }
  }
  const i32_t q_pos0 = has_tree
      ? (seq_committed + static_cast<i32_t>(depth0))
      : (seq_committed + row0);
  const i32_t q_pos1 = has_tree
      ? (seq_committed + static_cast<i32_t>(depth1))
      : (seq_committed + row1);
  i32_t w_rel_max_q_pos = w_max_q_pos;
  i32_t w_rel_min_q_pos = w_min_q_pos;
  if (has_tree && warp_active) {
    i32_t tmax = ok0 ? q_pos0 : -0x3fffffff;
    i32_t tmin = ok0 ? q_pos0 : 0x3fffffff;
    if (ok1) {
      tmax = (q_pos1 > tmax) ? q_pos1 : tmax;
      tmin = (q_pos1 < tmin) ? q_pos1 : tmin;
    }
    #pragma unroll
    for (i32_t off = 16; off >= 1; off >>= 1) {
      const i32_t omax = __shfl_xor_sync(0xffffffffu, tmax, off);
      const i32_t omin = __shfl_xor_sync(0xffffffffu, tmin, off);
      tmax = (omax > tmax) ? omax : tmax;
      tmin = (omin < tmin) ? omin : tmin;
    }
    w_rel_max_q_pos = tmax;
    w_rel_min_q_pos = tmin;
  }
  const i32_t w_rel_idx_base = cta_max_q_pos - w_rel_max_q_pos;
  const bool warp_tc_relw_ok = !has_tree ||
      ((w_rel_idx_base >= 0) &&
       (w_rel_idx_base <= 56) &&
       ((w_rel_max_q_pos - w_rel_min_q_pos) <= 8));
  const i32_t causal_end0 = seq_committed + row0 + 1;
  const i32_t causal_end1 = seq_committed + row1 + 1;
  const i32_t row_lower0 =
      (LOCAL && (q_pos0 + 1) > sliding_window) ? (q_pos0 + 1 - sliding_window) : 0;
  const i32_t row_lower1 =
      (LOCAL && (q_pos1 + 1) > sliding_window) ? (q_pos1 + 1 - sliding_window) : 0;

  i32_t first_blk = 0;
  if constexpr (LOCAL) {
    const i32_t win_lo = (cta_min_q_pos + 1 > sliding_window)
        ? (cta_min_q_pos + 1 - sliding_window)
        : 0;
    first_blk = win_lo >> 5;
  }
  const i32_t last_blk = (tile_visible_tokens + 31) >> 5;
  const i32_t active_blks = (last_blk > first_blk) ? (last_blk - first_blk) : 0;
  const i32_t blocks_per_split =
      (active_blks > 0) ? ((active_blks + splits - 1) / splits) : 0;
  const i32_t blk_begin = first_blk + split * blocks_per_split;
  const i32_t blk_end = (blk_begin + blocks_per_split < last_blk)
      ? (blk_begin + blocks_per_split)
      : last_blk;

  float* stats = workspace + stats_offset;

  if (active_blks == 0 || blk_begin >= blk_end) {
    if (splits == 1) {
      if (ok0) {
        const i64_t qh_idx0 = static_cast<i64_t>(g_row0) * num_q_heads + q_head0;
        if constexpr (WANT_LSE) {
          if (tid_in_grp == 0) lse_out[qh_idx0] = ink2_neg_inf();
        }
        u16_t* dst0 = out + qh_idx0 * D;
        #pragma unroll
        for (i32_t t = 0; t < D_TILES; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
      if (ok1) {
        const i64_t qh_idx1 = static_cast<i64_t>(g_row1) * num_q_heads + q_head1;
        if constexpr (WANT_LSE) {
          if (tid_in_grp == 0) lse_out[qh_idx1] = ink2_neg_inf();
        }
        u16_t* dst1 = out + qh_idx1 * D;
        #pragma unroll
        for (i32_t t = 0; t < D_TILES; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
    } else {
      if (ok0) {
        const i64_t qh_idx0 = static_cast<i64_t>(g_row0) * num_q_heads + q_head0;
        const i64_t slot0 = qh_idx0 * splits + split;
        if (tid_in_grp == 0) {
          stats[slot0 * 2 + 0] = ink2_neg_inf();
          stats[slot0 * 2 + 1] = 0.0f;
        }
        float* part0 = workspace + slot0 * D;
        #pragma unroll
        for (i32_t t = 0; t < D_TILES; ++t) {
          *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
      if (ok1) {
        const i64_t qh_idx1 = static_cast<i64_t>(g_row1) * num_q_heads + q_head1;
        const i64_t slot1 = qh_idx1 * splits + split;
        if (tid_in_grp == 0) {
          stats[slot1 * 2 + 0] = ink2_neg_inf();
          stats[slot1 * 2 + 1] = 0.0f;
        }
        float* part1 = workspace + slot1 * D;
        #pragma unroll
        for (i32_t t = 0; t < D_TILES; ++t) {
          *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
    }
    return;
  }
)cuda"
R"cuda(
  __shared__ __align__(128) u16_t sK_bf[BK * D];
  __shared__ __align__(128) u16_t sV_bf[D * BK];
  __shared__ __align__(128) u16_t sW_rel[HAS_REL_W ? (128 * 16) : 8];
  __shared__ float sKScale[IS_INT8 ? BK : 1];
  __shared__ float sVScale[IS_INT8 ? BK : 1];
  (void)sW_rel;
  (void)sKScale;
  (void)sVScale;

  // Load R[16, 16] permanently into 4 BF16x2 warp registers (zero sR SMEM!).
  // Pack shifts into 1 register and materialize Toeplitz lanes inside the bias block.
  u32_t a_r[4] = {0u, 0u, 0u, 0u};
  const i32_t shift0_raw = ok0 ? (w_rel_max_q_pos - q_pos0) : 0;
  const i32_t shift1_raw = ok1 ? (w_rel_max_q_pos - q_pos1) : 0;
  const i32_t shifts_packed = (shift0_raw & 15) | ((shift1_raw & 15) << 4);
  (void)a_r;
  (void)shifts_packed;
  (void)w_rel_idx_base;
  (void)warp_tc_relw_ok;

  const float* r_ptr0 = nullptr;
  const float* r_ptr1 = nullptr;
  if constexpr (HAS_REL_W) {
    const float* R_base = reinterpret_cast<const float*>(rel_bias_raw);
    if (has_tree) {
      r_ptr0 = R_base + (static_cast<i64_t>(g_row0) * num_q_heads + q_head0) * 16;
      r_ptr1 = R_base + (static_cast<i64_t>(g_row1) * num_q_heads + q_head1) * 16;
    }
    if (ok0) {
      const float* rp0 = R_base + (static_cast<i64_t>(g_row0) * num_q_heads + q_head0) * 16;
      const float2 r0a = __ldg(reinterpret_cast<const float2*>(rp0 + 2 * tid_in_grp));
      const float2 r0b = __ldg(reinterpret_cast<const float2*>(rp0 + 8 + 2 * tid_in_grp));
      a_r[0] = ink2_tc_pack_bf16x2(r0a.x, r0a.y);
      a_r[2] = ink2_tc_pack_bf16x2(r0b.x, r0b.y);
    }
    if (ok1) {
      const float* rp1 = R_base + (static_cast<i64_t>(g_row1) * num_q_heads + q_head1) * 16;
      const float2 r1a = __ldg(reinterpret_cast<const float2*>(rp1 + 2 * tid_in_grp));
      const float2 r1b = __ldg(reinterpret_cast<const float2*>(rp1 + 8 + 2 * tid_in_grp));
      a_r[1] = ink2_tc_pack_bf16x2(r1a.x, r1a.y);
      a_r[3] = ink2_tc_pack_bf16x2(r1b.x, r1b.y);
    }
  }
  (void)r_ptr0;
  (void)r_ptr1;

  const u16_t* q_ptr0 = ok0
      ? (q + (static_cast<i64_t>(g_row0) * num_q_heads + q_head0) * D)
      : nullptr;
  const u16_t* q_ptr1 = ok1
      ? (q + (static_cast<i64_t>(g_row1) * num_q_heads + q_head1) * D)
      : nullptr;

  u32_t q_lo[8][4];
  #pragma unroll
  for (i32_t kt = 0; kt < 8; ++kt) {
    const i32_t k = kt * 16;
    q_lo[kt][0] = q_ptr0
        ? __ldg(reinterpret_cast<const u32_t*>(q_ptr0 + k + 2 * tid_in_grp))
        : 0u;
    q_lo[kt][2] = q_ptr0
        ? __ldg(reinterpret_cast<const u32_t*>(q_ptr0 + k + 8 + 2 * tid_in_grp))
        : 0u;
    q_lo[kt][1] = q_ptr1
        ? __ldg(reinterpret_cast<const u32_t*>(q_ptr1 + k + 2 * tid_in_grp))
        : 0u;
    q_lo[kt][3] = q_ptr1
        ? __ldg(reinterpret_cast<const u32_t*>(q_ptr1 + k + 8 + 2 * tid_in_grp))
        : 0u;
  }

  float accO[D_TILES][4];
  #pragma unroll
  for (i32_t t = 0; t < D_TILES; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = ink2_neg_inf();
  float m_row1 = ink2_neg_inf();
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);
  const float4* w4_base = reinterpret_cast<const float4*>(rel_bias_w);
  const float scale_log2 = scale * kInk2Log2E;
  const i64_t rb_base0 = (static_cast<i64_t>(g_row0) * num_q_heads + q_head0) *
      static_cast<i64_t>(rel_extent);
  const i64_t rb_base1 = (static_cast<i64_t>(g_row1) * num_q_heads + q_head1) *
      static_cast<i64_t>(rel_extent);
  (void)w4_base;
  (void)rb_base0;
  (void)rb_base1;

  const i32_t ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const i32_t ld_c8 = (lane >> 3) & 1;

  i64_t bh0 = static_cast<i64_t>(seq_bt[blk_begin]) * num_kv_heads + kv_head;
  i32_t blk_tokens0 = tile_visible_tokens - (blk_begin << 5);
  if (blk_tokens0 > 32) blk_tokens0 = 32;
  bool has_b1 = (blk_begin + 1 < blk_end);
  i64_t bh1 = has_b1
      ? (static_cast<i64_t>(seq_bt[blk_begin + 1]) * num_kv_heads + kv_head)
      : 0;
  i32_t blk_tokens1 = 0;
  if (has_b1) {
    blk_tokens1 = tile_visible_tokens - ((blk_begin + 1) << 5);
    if (blk_tokens1 > 32) blk_tokens1 = 32;
  }

  uint4 k_pref0 = {}, k_pref1 = {};
  if constexpr (IS_INT8) {
    ink2_tc_fetch_i8_64(k_pref0, k_pref1, k_pool_u4, bh0, has_b1, bh1, tid);
    ink2_tc_load_scales64(
        sKScale, sVScale, k_scale, v_scale, bh0, blk_tokens0,
        has_b1, bh1, blk_tokens1, scale_log2, tid);
    ink2_tc_store_k64_i8_to_bf16(sK_bf, k_pref0, k_pref1, tid);
  } else {
    ink2_tc_load_k64_bf16(
        sK_bf, k_pool_u4, bh0, blk_tokens0, has_b1, bh1, blk_tokens1, tid);
  }
  if constexpr (HAS_REL_W) {
    const i32_t k_start0 = blk_begin << 5;
    const i32_t tile_last0 = k_start0 + blk_tokens0 + blk_tokens1 - 1;
    const bool first_tile_has_tree = has_tree && (tile_last0 >= seq_committed);
    if (!first_tile_has_tree && rel_extent > 0 &&
        (cta_min_q_pos - tile_last0) < rel_extent) {
      ink2_tc_load_wrel_bf16(sW_rel, w4_base, cta_max_q_pos - k_start0, rel_extent, tid);
    }
  }
)cuda"
R"cuda(
  for (i32_t lb = blk_begin; lb < blk_end; lb += 2) {
    const i32_t k_start = lb << 5;
    const i32_t tile_tokens = blk_tokens0 + blk_tokens1;

    if constexpr (!IS_INT8) {
      ptx_cp_wait<0>();
    }
    __syncthreads();

    uint4 v_pref0 = {}, v_pref1 = {};
    if constexpr (IS_INT8) {
      ink2_tc_fetch_i8_64(v_pref0, v_pref1, v_pool_u4, bh0, has_b1, bh1, tid);
    } else {
      ink2_tc_load_v64_bf16(
          sV_bf, v_pool_u4, bh0, blk_tokens0, has_b1, bh1, blk_tokens1, tid);
    }

    const i32_t tile_last_k = k_start + tile_tokens - 1;
    const bool tile_has_tree = has_tree && (tile_last_k >= seq_committed);
    const bool warp_tile_active = warp_active &&
        (k_start <= w_max_q_pos) &&
        (!LOCAL || (w_rel_min_q_pos - tile_last_k < sliding_window));
    const bool warp_is_full = !tile_has_tree &&
        (tile_tokens == BK) &&
        (w_rel_min_q_pos >= k_start + (BK - 1)) &&
        (!LOCAL || (w_rel_max_q_pos - k_start < sliding_window));

    u32_t p_frag[4][4];
    if (warp_tile_active) {
      float s_acc[8][4];
      #pragma unroll
      for (i32_t kt = 0; kt < 8; ++kt) {
        const i32_t c8 = ld_c8 + kt * 2;
        #pragma unroll
        for (i32_t np = 0; np < 4; ++np) {
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK_bf[ink2_tc_swiz_k_bf16(np * 16 + ld_r0, c8)]);
          const i32_t nt0 = np * 2;
          const i32_t nt1 = np * 2 + 1;
          if (kt == 0) {
            ptx_mma_m16n8k16_bf16_z(
                s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b0, b1);
            ptx_mma_m16n8k16_bf16_z(
                s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b2, b3);
          } else {
            ptx_mma_m16n8k16_bf16(
                s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b0, b1);
            ptx_mma_m16n8k16_bf16(
                s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b2, b3);
          }
        }
      }

      const bool warp_needs_rel = (rel_extent > 0) &&
          (HAS_REL_W || extra.rel_mode != 0u) &&
          (tile_has_tree || ((w_rel_min_q_pos - tile_last_k) < rel_extent));

      float local_max0 = ink2_neg_inf();
      float local_max1 = ink2_neg_inf();

      if (warp_is_full && !warp_needs_rel) {
        #pragma unroll
        for (i32_t nt = 0; nt < 8; ++nt) {
          const i32_t col0 = nt * 8 + 2 * tid_in_grp;
          const float sc0 = IS_INT8 ? sKScale[col0] : scale_log2;
          const float sc1 = IS_INT8 ? sKScale[col0 + 1] : scale_log2;
          s_acc[nt][0] *= sc0;
          s_acc[nt][1] *= sc1;
          s_acc[nt][2] *= sc0;
          s_acc[nt][3] *= sc1;
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else if (has_tree && (tile_has_tree || (HAS_REL_W && !warp_tc_relw_ok))) {
)cuda"
R"cuda(
        #pragma unroll
        for (i32_t nt = 0; nt < 8; ++nt) {
          const i32_t col0 = nt * 8 + 2 * tid_in_grp;
          const i32_t col1 = col0 + 1;
          const float sc0 = IS_INT8 ? sKScale[col0] : scale_log2;
          const float sc1 = IS_INT8 ? sKScale[col1] : scale_log2;
          const i32_t k0 = k_start + col0;
          const i32_t k1 = k_start + col1;
          float v00 = ink2_neg_inf();
          if (col0 < tile_tokens && k0 >= row_lower0 && k0 < causal_end0 &&
              ink2_tree_visible<true>(k0, seq_committed, anc0)) {
            v00 = s_acc[nt][0] * sc0;
            if (warp_needs_rel) {
              const i32_t dist =
                  ink2_tree_dist<true>(k0, seq_committed, q_pos0, anc0, depth0);
              if (static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                if constexpr (HAS_REL_W) {
                  v00 += ink2_rel_dot16(
                             r_ptr0, rel_bias_w + static_cast<i64_t>(dist) * 16) *
                      kInk2Log2E;
                } else {
                  v00 += ink2_read_bf16_or_f32(
                             rel_bias_raw, rb_base0 + dist, extra.rel_bias_is_f32) *
                      kInk2Log2E;
                }
              }
            }
          }
          float v01 = ink2_neg_inf();
          if (col1 < tile_tokens && k1 >= row_lower0 && k1 < causal_end0 &&
              ink2_tree_visible<true>(k1, seq_committed, anc0)) {
            v01 = s_acc[nt][1] * sc1;
            if (warp_needs_rel) {
              const i32_t dist =
                  ink2_tree_dist<true>(k1, seq_committed, q_pos0, anc0, depth0);
              if (static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                if constexpr (HAS_REL_W) {
                  v01 += ink2_rel_dot16(
                             r_ptr0, rel_bias_w + static_cast<i64_t>(dist) * 16) *
                      kInk2Log2E;
                } else {
                  v01 += ink2_read_bf16_or_f32(
                             rel_bias_raw, rb_base0 + dist, extra.rel_bias_is_f32) *
                      kInk2Log2E;
                }
              }
            }
          }
          float v10 = ink2_neg_inf();
          if (col0 < tile_tokens && k0 >= row_lower1 && k0 < causal_end1 &&
              ink2_tree_visible<true>(k0, seq_committed, anc1)) {
            v10 = s_acc[nt][2] * sc0;
            if (warp_needs_rel) {
              const i32_t dist =
                  ink2_tree_dist<true>(k0, seq_committed, q_pos1, anc1, depth1);
              if (static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                if constexpr (HAS_REL_W) {
                  v10 += ink2_rel_dot16(
                             r_ptr1, rel_bias_w + static_cast<i64_t>(dist) * 16) *
                      kInk2Log2E;
                } else {
                  v10 += ink2_read_bf16_or_f32(
                             rel_bias_raw, rb_base1 + dist, extra.rel_bias_is_f32) *
                      kInk2Log2E;
                }
              }
            }
          }
          float v11 = ink2_neg_inf();
          if (col1 < tile_tokens && k1 >= row_lower1 && k1 < causal_end1 &&
              ink2_tree_visible<true>(k1, seq_committed, anc1)) {
            v11 = s_acc[nt][3] * sc1;
            if (warp_needs_rel) {
              const i32_t dist =
                  ink2_tree_dist<true>(k1, seq_committed, q_pos1, anc1, depth1);
              if (static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                if constexpr (HAS_REL_W) {
                  v11 += ink2_rel_dot16(
                             r_ptr1, rel_bias_w + static_cast<i64_t>(dist) * 16) *
                      kInk2Log2E;
                } else {
                  v11 += ink2_read_bf16_or_f32(
                             rel_bias_raw, rb_base1 + dist, extra.rel_bias_is_f32) *
                      kInk2Log2E;
                }
              }
            }
          }
          s_acc[nt][0] = v00;
          s_acc[nt][1] = v01;
          s_acc[nt][2] = v10;
          s_acc[nt][3] = v11;
          local_max0 = fmaxf(local_max0, fmaxf(v00, v01));
          local_max1 = fmaxf(local_max1, fmaxf(v10, v11));
        }
)cuda"
R"cuda(
      } else if constexpr (HAS_REL_W) {
        if (warp_needs_rel) {
          const i32_t shift0 = shifts_packed & 15;
          const i32_t shift1 = shifts_packed >> 4;
          const i32_t s0_even = tid_in_grp + ((shift0 + 1) >> 1);
          const i32_t s0_odd = tid_in_grp + (shift0 >> 1);
          const i32_t lane0_e = (group_id << 2) | (s0_even & 3);
          const i32_t lane0_o = (group_id << 2) | (s0_odd & 3);
          const bool e0_cur = (s0_even < 4);
          const bool o0_cur = (s0_odd < 4);
          const bool odd0 = ((shift0 & 1) != 0);
          const i32_t s1_even = tid_in_grp + ((shift1 + 1) >> 1);
          const i32_t s1_odd = tid_in_grp + (shift1 >> 1);
          const i32_t lane1_e = (group_id << 2) | (s1_even & 3);
          const i32_t lane1_o = (group_id << 2) | (s1_odd & 3);
          const bool e1_cur = (s1_even < 4);
          const bool o1_cur = (s1_odd < 4);
          const bool odd1 = ((shift1 & 1) != 0);
          float raw_b[4], cur_s[4], nxt_s[4];
          u32_t wb0, wb1, wb2, wb3;
          ptx_ldmatrix_x4(wb0, wb1, wb2, wb3, &sW_rel[ink2_tc_swiz_wrel(w_rel_idx_base + ld_r0, ld_c8)]);
          ptx_mma_m16n8k16_bf16_z(raw_b[0], raw_b[1], raw_b[2], raw_b[3], a_r[0], a_r[1], a_r[2], a_r[3], wb0, wb1);
          ink2_tc_shfl_bias_tile(cur_s, raw_b, lane0_e, lane0_o, lane1_e, lane1_o);
          ptx_mma_m16n8k16_bf16_z(raw_b[0], raw_b[1], raw_b[2], raw_b[3], a_r[0], a_r[1], a_r[2], a_r[3], wb2, wb3);
          ink2_tc_shfl_bias_tile(nxt_s, raw_b, lane0_e, lane0_o, lane1_e, lane1_o);
          ink2_tc_apply_relw_tile_nt<IS_INT8, LOCAL>(
              s_acc[0], cur_s, nxt_s, sKScale, scale_log2, 0, tid_in_grp,
              k_start, tile_tokens, q_pos0, q_pos1, sliding_window, warp_is_full,
              e0_cur, o0_cur, odd0, e1_cur, o1_cur, odd1, local_max0, local_max1);
          cur_s[0] = nxt_s[0]; cur_s[1] = nxt_s[1]; cur_s[2] = nxt_s[2]; cur_s[3] = nxt_s[3];

          #pragma unroll
          for (i32_t m = 1; m < 4; ++m) {
            ptx_ldmatrix_x4(wb0, wb1, wb2, wb3, &sW_rel[ink2_tc_swiz_wrel(w_rel_idx_base + m * 16 + ld_r0, ld_c8)]);
            ptx_mma_m16n8k16_bf16_z(raw_b[0], raw_b[1], raw_b[2], raw_b[3], a_r[0], a_r[1], a_r[2], a_r[3], wb0, wb1);
            ink2_tc_shfl_bias_tile(nxt_s, raw_b, lane0_e, lane0_o, lane1_e, lane1_o);
            ink2_tc_apply_relw_tile_nt<IS_INT8, LOCAL>(
                s_acc[m * 2 - 1], cur_s, nxt_s, sKScale, scale_log2, m * 2 - 1, tid_in_grp,
                k_start, tile_tokens, q_pos0, q_pos1, sliding_window, warp_is_full,
                e0_cur, o0_cur, odd0, e1_cur, o1_cur, odd1, local_max0, local_max1);
            cur_s[0] = nxt_s[0]; cur_s[1] = nxt_s[1]; cur_s[2] = nxt_s[2]; cur_s[3] = nxt_s[3];

            ptx_mma_m16n8k16_bf16_z(raw_b[0], raw_b[1], raw_b[2], raw_b[3], a_r[0], a_r[1], a_r[2], a_r[3], wb2, wb3);
            ink2_tc_shfl_bias_tile(nxt_s, raw_b, lane0_e, lane0_o, lane1_e, lane1_o);
            ink2_tc_apply_relw_tile_nt<IS_INT8, LOCAL>(
                s_acc[m * 2], cur_s, nxt_s, sKScale, scale_log2, m * 2, tid_in_grp,
                k_start, tile_tokens, q_pos0, q_pos1, sliding_window, warp_is_full,
                e0_cur, o0_cur, odd0, e1_cur, o1_cur, odd1, local_max0, local_max1);
            cur_s[0] = nxt_s[0]; cur_s[1] = nxt_s[1]; cur_s[2] = nxt_s[2]; cur_s[3] = nxt_s[3];
          }

          ptx_ldmatrix_x2(wb0, wb1, &sW_rel[ink2_tc_swiz_wrel(w_rel_idx_base + 64 + (lane & 7), ld_c8)]);
          ptx_mma_m16n8k16_bf16_z(raw_b[0], raw_b[1], raw_b[2], raw_b[3], a_r[0], a_r[1], a_r[2], a_r[3], wb0, wb1);
          ink2_tc_shfl_bias_tile(nxt_s, raw_b, lane0_e, lane0_o, lane1_e, lane1_o);
          ink2_tc_apply_relw_tile_nt<IS_INT8, LOCAL>(
              s_acc[7], cur_s, nxt_s, sKScale, scale_log2, 7, tid_in_grp,
              k_start, tile_tokens, q_pos0, q_pos1, sliding_window, warp_is_full,
              e0_cur, o0_cur, odd0, e1_cur, o1_cur, odd1, local_max0, local_max1);
        } else {
          #pragma unroll
          for (i32_t nt = 0; nt < 8; ++nt) {
            const i32_t col0 = nt * 8 + 2 * tid_in_grp;
            const i32_t col1 = col0 + 1;
            const float sc0 = IS_INT8 ? sKScale[col0] : scale_log2;
            const float sc1 = IS_INT8 ? sKScale[col1] : scale_log2;
            float v00 = ink2_neg_inf();
            if (col0 < tile_tokens) {
              const i32_t dist = q_pos0 - (k_start + col0);
              if (dist >= 0 && (!LOCAL || dist < sliding_window)) v00 = s_acc[nt][0] * sc0;
            }
            float v01 = ink2_neg_inf();
            if (col1 < tile_tokens) {
              const i32_t dist = q_pos0 - (k_start + col1);
              if (dist >= 0 && (!LOCAL || dist < sliding_window)) v01 = s_acc[nt][1] * sc1;
            }
            float v10 = ink2_neg_inf();
            if (col0 < tile_tokens) {
              const i32_t dist = q_pos1 - (k_start + col0);
              if (dist >= 0 && (!LOCAL || dist < sliding_window)) v10 = s_acc[nt][2] * sc0;
            }
            float v11 = ink2_neg_inf();
            if (col1 < tile_tokens) {
              const i32_t dist = q_pos1 - (k_start + col1);
              if (dist >= 0 && (!LOCAL || dist < sliding_window)) v11 = s_acc[nt][3] * sc1;
            }
            s_acc[nt][0] = v00;
            s_acc[nt][1] = v01;
            s_acc[nt][2] = v10;
            s_acc[nt][3] = v11;
            local_max0 = fmaxf(local_max0, fmaxf(v00, v01));
            local_max1 = fmaxf(local_max1, fmaxf(v10, v11));
          }
        }
      } else if (warp_is_full) {
)cuda"
R"cuda(
        #pragma unroll
        for (i32_t nt = 0; nt < 8; ++nt) {
          const i32_t col0 = nt * 8 + 2 * tid_in_grp;
          const float sc0 = IS_INT8 ? sKScale[col0] : scale_log2;
          const float sc1 = IS_INT8 ? sKScale[col0 + 1] : scale_log2;
          const i32_t d00 = q_pos0 - (k_start + col0);
          const i32_t d01 = d00 - 1;
          float v00 = s_acc[nt][0] * sc0;
          float v01 = s_acc[nt][1] * sc1;
          if (static_cast<u32_t>(d00) < static_cast<u32_t>(rel_extent)) {
            v00 += ink2_read_bf16_or_f32(
                rel_bias_raw, rb_base0 + d00, extra.rel_bias_is_f32) * kInk2Log2E;
          }
          if (static_cast<u32_t>(d01) < static_cast<u32_t>(rel_extent)) {
            v01 += ink2_read_bf16_or_f32(
                rel_bias_raw, rb_base0 + d01, extra.rel_bias_is_f32) * kInk2Log2E;
          }
          s_acc[nt][0] = v00;
          s_acc[nt][1] = v01;
          local_max0 = fmaxf(local_max0, fmaxf(v00, v01));

          const i32_t d10 = q_pos1 - (k_start + col0);
          const i32_t d11 = d10 - 1;
          float v10 = s_acc[nt][2] * sc0;
          float v11 = s_acc[nt][3] * sc1;
          if (static_cast<u32_t>(d10) < static_cast<u32_t>(rel_extent)) {
            v10 += ink2_read_bf16_or_f32(
                rel_bias_raw, rb_base1 + d10, extra.rel_bias_is_f32) * kInk2Log2E;
          }
          if (static_cast<u32_t>(d11) < static_cast<u32_t>(rel_extent)) {
            v11 += ink2_read_bf16_or_f32(
                rel_bias_raw, rb_base1 + d11, extra.rel_bias_is_f32) * kInk2Log2E;
          }
          s_acc[nt][2] = v10;
          s_acc[nt][3] = v11;
          local_max1 = fmaxf(local_max1, fmaxf(v10, v11));
        }
      } else {
        #pragma unroll
        for (i32_t nt = 0; nt < 8; ++nt) {
          const i32_t col0 = nt * 8 + 2 * tid_in_grp;
          const i32_t col1 = col0 + 1;
          const float sc0 = IS_INT8 ? sKScale[col0] : scale_log2;
          const float sc1 = IS_INT8 ? sKScale[col1] : scale_log2;
          float v00 = ink2_neg_inf();
          if (col0 < tile_tokens) {
            const i32_t dist = q_pos0 - (k_start + col0);
            if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
              v00 = s_acc[nt][0] * sc0;
              if (warp_needs_rel && static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                v00 += ink2_read_bf16_or_f32(
                    rel_bias_raw, rb_base0 + dist, extra.rel_bias_is_f32) * kInk2Log2E;
              }
            }
          }
          float v01 = ink2_neg_inf();
          if (col1 < tile_tokens) {
            const i32_t dist = q_pos0 - (k_start + col1);
            if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
              v01 = s_acc[nt][1] * sc1;
              if (warp_needs_rel && static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                v01 += ink2_read_bf16_or_f32(
                    rel_bias_raw, rb_base0 + dist, extra.rel_bias_is_f32) * kInk2Log2E;
              }
            }
          }
          float v10 = ink2_neg_inf();
          if (col0 < tile_tokens) {
            const i32_t dist = q_pos1 - (k_start + col0);
            if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
              v10 = s_acc[nt][2] * sc0;
              if (warp_needs_rel && static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                v10 += ink2_read_bf16_or_f32(
                    rel_bias_raw, rb_base1 + dist, extra.rel_bias_is_f32) * kInk2Log2E;
              }
            }
          }
          float v11 = ink2_neg_inf();
          if (col1 < tile_tokens) {
            const i32_t dist = q_pos1 - (k_start + col1);
            if (dist >= 0 && (!LOCAL || dist < sliding_window)) {
              v11 = s_acc[nt][3] * sc1;
              if (warp_needs_rel && static_cast<u32_t>(dist) < static_cast<u32_t>(rel_extent)) {
                v11 += ink2_read_bf16_or_f32(
                    rel_bias_raw, rb_base1 + dist, extra.rel_bias_is_f32) * kInk2Log2E;
              }
            }
          }
          s_acc[nt][0] = v00;
          s_acc[nt][1] = v01;
          s_acc[nt][2] = v10;
          s_acc[nt][3] = v11;
          local_max0 = fmaxf(local_max0, fmaxf(v00, v01));
          local_max1 = fmaxf(local_max1, fmaxf(v10, v11));
        }
      }
)cuda"
R"cuda(
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const float new_m0 = fmaxf(m_row0, local_max0);
      const float new_m1 = fmaxf(m_row1, local_max1);
      const float alpha0 =
          (m_row0 != ink2_neg_inf()) ? ptx_ex2_approx_ftz(m_row0 - new_m0) : 0.0f;
      const float alpha1 =
          (m_row1 != ink2_neg_inf()) ? ptx_ex2_approx_ftz(m_row1 - new_m1) : 0.0f;

      float local_sum0 = 0.0f;
      float local_sum1 = 0.0f;
      #pragma unroll
      for (i32_t ks = 0; ks < 4; ++ks) {
        const i32_t nt0 = ks * 2;
        const i32_t nt1 = ks * 2 + 1;
        float p00, p01, p10, p11, p02, p03, p12, p13;
        if (warp_is_full) {
          p00 = ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0);
          p01 = ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0);
          p10 = ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1);
          p11 = ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1);
          p02 = ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0);
          p03 = ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0);
          p12 = ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1);
          p13 = ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1);
        } else {
          p00 = (s_acc[nt0][0] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0) : 0.0f;
          p01 = (s_acc[nt0][1] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0) : 0.0f;
          p10 = (s_acc[nt0][2] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1) : 0.0f;
          p11 = (s_acc[nt0][3] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1) : 0.0f;
          p02 = (s_acc[nt1][0] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0) : 0.0f;
          p03 = (s_acc[nt1][1] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0) : 0.0f;
          p12 = (s_acc[nt1][2] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1) : 0.0f;
          p13 = (s_acc[nt1][3] != ink2_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1) : 0.0f;
        }
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        if constexpr (IS_INT8) {
          const i32_t c0 = ks * 16 + 2 * tid_in_grp;
          const float vs0 = sVScale[c0];
          const float vs1 = sVScale[c0 + 1];
          const float vs2 = sVScale[c0 + 8];
          const float vs3 = sVScale[c0 + 9];
          if (warp_is_full) {
            p_frag[ks][0] = ink2_tc_pack_bf16x2(p00 * vs0, p01 * vs1);
            p_frag[ks][1] = ink2_tc_pack_bf16x2(p10 * vs0, p11 * vs1);
            p_frag[ks][2] = ink2_tc_pack_bf16x2(p02 * vs2, p03 * vs3);
            p_frag[ks][3] = ink2_tc_pack_bf16x2(p12 * vs2, p13 * vs3);
          } else {
            p_frag[ks][0] = ink2_tc_pack_bf16x2(
                (p00 != 0.0f ? p00 * vs0 : 0.0f), (p01 != 0.0f ? p01 * vs1 : 0.0f));
            p_frag[ks][1] = ink2_tc_pack_bf16x2(
                (p10 != 0.0f ? p10 * vs0 : 0.0f), (p11 != 0.0f ? p11 * vs1 : 0.0f));
            p_frag[ks][2] = ink2_tc_pack_bf16x2(
                (p02 != 0.0f ? p02 * vs2 : 0.0f), (p03 != 0.0f ? p03 * vs3 : 0.0f));
            p_frag[ks][3] = ink2_tc_pack_bf16x2(
                (p12 != 0.0f ? p12 * vs2 : 0.0f), (p13 != 0.0f ? p13 * vs3 : 0.0f));
          }
        } else {
          p_frag[ks][0] = ink2_tc_pack_bf16x2(p00, p01);
          p_frag[ks][1] = ink2_tc_pack_bf16x2(p10, p11);
          p_frag[ks][2] = ink2_tc_pack_bf16x2(p02, p03);
          p_frag[ks][3] = ink2_tc_pack_bf16x2(p12, p13);
        }
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      #pragma unroll
      for (i32_t t = 0; t < D_TILES; ++t) {
        accO[t][0] *= alpha0;
        accO[t][1] *= alpha0;
        accO[t][2] *= alpha1;
        accO[t][3] *= alpha1;
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;
    }

    bool v_has_nonfinite = false;
    if constexpr (IS_INT8) {
      ink2_tc_store_v64_i8_to_bf16(sV_bf, v_pref0, v_pref1, tid);
      __syncthreads();
    } else {
      ptx_cp_wait<0>();
      __syncthreads();
      if (tile_tokens < BK) {
        const i32_t tail_rem = tile_tokens & 7;
        if (tail_rem != 0) {
          if (tid < D) {
            const i32_t tail_c8 = tile_tokens >> 3;
            u16_t* row_ptr = &sV_bf[ink2_tc_swiz_v64_bf16(tid, tail_c8)];
            for (i32_t r = tail_rem; r < 8; ++r) {
              row_ptr[r] = 0u;
            }
          }
          __syncthreads();
        }
      }
      const bool cta_has_masked = (tile_tokens < BK) ||
          (k_start + (BK - 1) > cta_min_q_pos) ||
          tile_has_tree ||
          (LOCAL && (cta_max_q_pos - k_start >= sliding_window));
      if (cta_has_masked) {
        const u32_t* sV_u32 = reinterpret_cast<const u32_t*>(sV_bf);
        i32_t local_nf = 0;
        #pragma unroll
        for (i32_t i = 0; i < 16; ++i) {
          const u32_t w = sV_u32[i * 256 + tid];
          if (((w & 0x7f80u) == 0x7f80u) || ((w & 0x7f800000u) == 0x7f800000u)) {
            local_nf = 1;
          }
        }
        v_has_nonfinite = (__syncthreads_or(local_nf) != 0);
      }
    }

    i64_t next_bh0 = 0, next_bh1 = 0;
    i32_t next_bt0 = 0, next_bt1 = 0;
    bool next_has_b1 = false;
    bool next_has_wrel = false;
    float4 w_pref0 = {}, w_pref1 = {};
    if (lb + 2 < blk_end) {
      const i32_t nlb = lb + 2;
      next_bh0 = static_cast<i64_t>(seq_bt[nlb]) * num_kv_heads + kv_head;
      next_bt0 = tile_visible_tokens - (nlb << 5);
      if (next_bt0 > 32) next_bt0 = 32;
      next_has_b1 = (nlb + 1 < blk_end);
      if (next_has_b1) {
        next_bh1 = static_cast<i64_t>(seq_bt[nlb + 1]) * num_kv_heads + kv_head;
        next_bt1 = tile_visible_tokens - ((nlb + 1) << 5);
        if (next_bt1 > 32) next_bt1 = 32;
      }
      if constexpr (IS_INT8) {
        ink2_tc_fetch_i8_64(k_pref0, k_pref1, k_pool_u4, next_bh0, next_has_b1, next_bh1, tid);
        ink2_tc_load_scales64(
            sKScale, sVScale, k_scale, v_scale, next_bh0, next_bt0,
            next_has_b1, next_bh1, next_bt1, scale_log2, tid);
      } else {
        ink2_tc_load_k64_bf16(
            sK_bf, k_pool_u4, next_bh0, next_bt0, next_has_b1, next_bh1, next_bt1, tid);
      }
      if constexpr (HAS_REL_W) {
        const i32_t next_k_start = nlb << 5;
        const i32_t next_tile_last = next_k_start + next_bt0 + next_bt1 - 1;
        const bool next_tile_has_tree = has_tree && (next_tile_last >= seq_committed);
        if (!next_tile_has_tree && rel_extent > 0 &&
            (cta_min_q_pos - next_tile_last) < rel_extent) {
          next_has_wrel = true;
          ink2_tc_fetch_wrel(w_pref0, w_pref1, w4_base, cta_max_q_pos - next_k_start, rel_extent, tid);
        }
      }
    }

    if (warp_tile_active) {
      bool ran_masked_v = false;
      if constexpr (!IS_INT8) {
        if (!warp_is_full && v_has_nonfinite) {
          ran_masked_v = true;
          const i32_t grp_base = group_id << 2;
          #pragma unroll
          for (i32_t ks = 0; ks < 4; ++ks) {
            #pragma unroll 1
            for (i32_t src_g = 0; src_g < 4; ++src_g) {
              const i32_t src_lane = grp_base | src_g;
              const u32_t pf0 = __shfl_sync(0xffffffffu, p_frag[ks][0], src_lane);
              const u32_t pf1 = __shfl_sync(0xffffffffu, p_frag[ks][1], src_lane);
              const u32_t pf2 = __shfl_sync(0xffffffffu, p_frag[ks][2], src_lane);
              const u32_t pf3 = __shfl_sync(0xffffffffu, p_frag[ks][3], src_lane);
              #pragma unroll 1
              for (i32_t j = 0; j < 4; ++j) {
                const u32_t r0w = (j < 2) ? pf0 : pf2;
                const u32_t r1w = (j < 2) ? pf1 : pf3;
                const float pv0 = ink2_bf16_to_f32(
                    static_cast<u16_t>((j & 1) ? (r0w >> 16) : (r0w & 0xffffu)));
                const float pv1 = ink2_bf16_to_f32(
                    static_cast<u16_t>((j & 1) ? (r1w >> 16) : (r1w & 0xffffu)));
                const bool nz0 = (pv0 != 0.0f);
                const bool nz1 = (pv1 != 0.0f);
                if (!nz0 && !nz1) continue;
                const i32_t c = ks * 16 + ((j & 2) << 2) + 2 * src_g + (j & 1);
                const i32_t c8 = c >> 3;
                const i32_t c_off = c & 7;
                #pragma unroll
                for (i32_t t = 0; t < D_TILES; ++t) {
                  const i32_t col0 = t * 8 + 2 * tid_in_grp;
                  const i32_t col1 = col0 + 1;
                  const float v0 = ink2_bf16_to_f32(
                      sV_bf[ink2_tc_swiz_v64_bf16(col0, c8) + c_off]);
                  const float v1 = ink2_bf16_to_f32(
                      sV_bf[ink2_tc_swiz_v64_bf16(col1, c8) + c_off]);
                  if (nz0) {
                    accO[t][0] = fmaf(pv0, v0, accO[t][0]);
                    accO[t][1] = fmaf(pv0, v1, accO[t][1]);
                  }
                  if (nz1) {
                    accO[t][2] = fmaf(pv1, v0, accO[t][2]);
                    accO[t][3] = fmaf(pv1, v1, accO[t][3]);
                  }
                }
              }
            }
          }
        }
      }
      if (!ran_masked_v) {
        #pragma unroll
        for (i32_t ks = 0; ks < 4; ++ks) {
          const i32_t c8 = ld_c8 + ks * 2;
          #pragma unroll
          for (i32_t dt = 0; dt < D_TILES / 2; ++dt) {
            u32_t b0, b1, b2, b3;
            ptx_ldmatrix_x4(
                b0, b1, b2, b3, &sV_bf[ink2_tc_swiz_v64_bf16(dt * 16 + ld_r0, c8)]);
            const i32_t nt0 = dt * 2;
            const i32_t nt1 = dt * 2 + 1;
            ptx_mma_m16n8k16_bf16(
                accO[nt0][0], accO[nt0][1], accO[nt0][2], accO[nt0][3],
                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
            ptx_mma_m16n8k16_bf16(
                accO[nt1][0], accO[nt1][1], accO[nt1][2], accO[nt1][3],
                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b2, b3);
          }
        }
      }
    }

    if (lb + 2 < blk_end) {
      if constexpr (IS_INT8) {
        ink2_tc_store_k64_i8_to_bf16(sK_bf, k_pref0, k_pref1, tid);
      }
      if constexpr (HAS_REL_W) {
        if (next_has_wrel) {
          ink2_tc_store_wrel_bf16(sW_rel, w_pref0, w_pref1, tid);
        }
      }
      bh0 = next_bh0;
      blk_tokens0 = next_bt0;
      has_b1 = next_has_b1;
      bh1 = next_bh1;
      blk_tokens1 = next_bt1;
    }
  }
)cuda"
R"cuda(
  // Epilogue: direct BF16 (+ optional gate/sink & LSE) when splits == 1,
  // or FP32 partials + natural-log stats into workspace when splits > 1.
  if (splits == 1) {
    if (ok0) {
      const i64_t qh_idx0 = static_cast<i64_t>(g_row0) * num_q_heads + q_head0;
      const bool has_sum0 = (l_row0 > 0.0f || l_row0 != l_row0);
      const float inv_l0 = has_sum0 ? __fdiv_rn(1.0f, l_row0) : 0.0f;
      const float lse0 =
          has_sum0 ? __fadd_rn(m_row0 * kInk2Ln2, logf(l_row0)) : ink2_neg_inf();
      if constexpr (WANT_LSE) {
        if (tid_in_grp == 0) lse_out[qh_idx0] = lse0;
      }
      float sink_scale0 = 1.0f;
      if constexpr (HAS_GATE_SINK) {
        const float sink_val0 = ink2_read_bf16_or_f32(
            sink_raw,
            static_cast<i64_t>(g_row0) * extra.sink_row_stride + q_head0,
            extra.sink_is_f32);
        sink_scale0 = ink2_precise_sigmoid(__fsub_rn(lse0, sink_val0));
      }
      const i64_t gate_base0 = HAS_GATE_SINK
          ? (static_cast<i64_t>(g_row0) * extra.gate_row_stride +
             static_cast<i64_t>(q_head0) * D)
          : 0;
      u16_t* dst0 = out + qh_idx0 * D;
      #pragma unroll
      for (i32_t t = 0; t < D_TILES; ++t) {
        const i32_t col = t * 8 + 2 * tid_in_grp;
        float y0 = has_sum0 ? (accO[t][0] * inv_l0) : 0.0f;
        float y1 = has_sum0 ? (accO[t][1] * inv_l0) : 0.0f;
        if constexpr (HAS_GATE_SINK) {
          const float g0 =
              ink2_read_bf16_or_f32(gate_raw, gate_base0 + col, extra.gate_is_f32);
          const float g1 =
              ink2_read_bf16_or_f32(gate_raw, gate_base0 + col + 1, extra.gate_is_f32);
          y0 = ink2_apply_gate_sink(y0, g0, sink_scale0);
          y1 = ink2_apply_gate_sink(y1, g1, sink_scale0);
        }
        *reinterpret_cast<u32_t*>(&dst0[col]) = ink2_tc_pack_bf16x2(y0, y1);
      }
    }
    if (ok1) {
      const i64_t qh_idx1 = static_cast<i64_t>(g_row1) * num_q_heads + q_head1;
      const bool has_sum1 = (l_row1 > 0.0f || l_row1 != l_row1);
      const float inv_l1 = has_sum1 ? __fdiv_rn(1.0f, l_row1) : 0.0f;
      const float lse1 =
          has_sum1 ? __fadd_rn(m_row1 * kInk2Ln2, logf(l_row1)) : ink2_neg_inf();
      if constexpr (WANT_LSE) {
        if (tid_in_grp == 0) lse_out[qh_idx1] = lse1;
      }
      float sink_scale1 = 1.0f;
      if constexpr (HAS_GATE_SINK) {
        const float sink_val1 = ink2_read_bf16_or_f32(
            sink_raw,
            static_cast<i64_t>(g_row1) * extra.sink_row_stride + q_head1,
            extra.sink_is_f32);
        sink_scale1 = ink2_precise_sigmoid(__fsub_rn(lse1, sink_val1));
      }
      const i64_t gate_base1 = HAS_GATE_SINK
          ? (static_cast<i64_t>(g_row1) * extra.gate_row_stride +
             static_cast<i64_t>(q_head1) * D)
          : 0;
      u16_t* dst1 = out + qh_idx1 * D;
      #pragma unroll
      for (i32_t t = 0; t < D_TILES; ++t) {
        const i32_t col = t * 8 + 2 * tid_in_grp;
        float y0 = has_sum1 ? (accO[t][2] * inv_l1) : 0.0f;
        float y1 = has_sum1 ? (accO[t][3] * inv_l1) : 0.0f;
        if constexpr (HAS_GATE_SINK) {
          const float g0 =
              ink2_read_bf16_or_f32(gate_raw, gate_base1 + col, extra.gate_is_f32);
          const float g1 =
              ink2_read_bf16_or_f32(gate_raw, gate_base1 + col + 1, extra.gate_is_f32);
          y0 = ink2_apply_gate_sink(y0, g0, sink_scale1);
          y1 = ink2_apply_gate_sink(y1, g1, sink_scale1);
        }
        *reinterpret_cast<u32_t*>(&dst1[col]) = ink2_tc_pack_bf16x2(y0, y1);
      }
    }
  } else {
    if (ok0) {
      const i64_t qh_idx0 = static_cast<i64_t>(g_row0) * num_q_heads + q_head0;
      const i64_t slot0 = qh_idx0 * splits + split;
      if (tid_in_grp == 0) {
        const bool has_sum0 = (l_row0 > 0.0f || l_row0 != l_row0);
        stats[slot0 * 2 + 0] = has_sum0 ? (m_row0 * kInk2Ln2) : ink2_neg_inf();
        stats[slot0 * 2 + 1] = l_row0;
      }
      float* part0 = workspace + slot0 * D;
      #pragma unroll
      for (i32_t t = 0; t < D_TILES; ++t) {
        *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][0], accO[t][1]);
      }
    }
    if (ok1) {
      const i64_t qh_idx1 = static_cast<i64_t>(g_row1) * num_q_heads + q_head1;
      const i64_t slot1 = qh_idx1 * splits + split;
      if (tid_in_grp == 0) {
        const bool has_sum1 = (l_row1 > 0.0f || l_row1 != l_row1);
        stats[slot1 * 2 + 0] = has_sum1 ? (m_row1 * kInk2Ln2) : ink2_neg_inf();
        stats[slot1 * 2 + 1] = l_row1;
      }
      float* part1 = workspace + slot1 * D;
      #pragma unroll
      for (i32_t t = 0; t < D_TILES; ++t) {
        *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][2], accO[t][3]);
      }
    }
  }
}
)cuda"
