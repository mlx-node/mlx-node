R"cuda(
// Inkling-2-Mini CUDA NVRTC Paged-Attention & Paged-Prefill kernels
// (header-free, D = 128, INT8 32-token KTM & BF16 vLLM bs in {16, 32}).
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
//      rel_mode in {0, 1, 2}, tree_rows, direct writeout when splits == 1.
//   4. ink2_paged_prefill_reduce_cuda
//      FP32 split reducer emitting BF16 out (+ optional gate+sink) + optional LSE.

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
    Ink2AttnExtra extra) {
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

  const i32_t start_token = IsV2 ? (part_idx * kInk2PartitionSize) : 0;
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
    Ink2AttnExtra extra) {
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

  const i32_t num_parts =
      (eff_len + kInk2PartitionSize - 1) / kInk2PartitionSize;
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
// Block: dim3(256, 1, 1), Dynamic SMEM: block_size * 128 * (IsInt8Ktm ? 1 : 2)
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
      #pragma unroll
      for (i32_t k = 0; k < 4; ++k) {
        q_reg[k] = ink2_bf16_to_f32(q[q_base + lane_id + k * 32]);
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
          #pragma unroll
          for (i32_t k = 0; k < 4; ++k) {
            const i32_t d = lane_id + k * 32;
            float kf;
            if constexpr (IsInt8Ktm) {
              kf = static_cast<float>(s_kv_i8[t * kInk2HeadDim + d]);
            } else {
              kf = ink2_bf16_to_f32(s_kv_u16[t * kInk2HeadDim + d]);
            }
            dot = fmaf(q_reg[k], kf, dot);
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

    // 3. All 256 threads cooperatively stage V transposed to [block_size, 128].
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
          s_kv_u16[(t0 + 2 * w) * kInk2HeadDim + d] =
              static_cast<u16_t>(ww & 0xffffu);
          s_kv_u16[(t0 + 2 * w + 1) * kInk2HeadDim + d] =
              static_cast<u16_t>(ww >> 16);
        }
      } else {
        const i32_t t0 = vc << 4;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_i8[(t0 + 4 * w + 0) * kInk2HeadDim + d] =
              static_cast<i8_t>(ww & 0xffu);
          s_kv_i8[(t0 + 4 * w + 1) * kInk2HeadDim + d] =
              static_cast<i8_t>((ww >> 8) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 2) * kInk2HeadDim + d] =
              static_cast<i8_t>((ww >> 16) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 3) * kInk2HeadDim + d] =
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
            vf = static_cast<float>(s_kv_i8[t * kInk2HeadDim + d]);
          } else {
            vf = ink2_bf16_to_f32(s_kv_u16[t * kInk2HeadDim + d]);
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
    Ink2AttnExtra extra) {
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
