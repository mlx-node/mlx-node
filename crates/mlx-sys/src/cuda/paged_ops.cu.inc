R"cuda(
// Generic CUDA NVRTC Paged-KV & Paged-Attention kernels (zero external headers).
// Supports:
//   - PagedKVWrite: FP16/BF16 (vLLM rank-5, VT rank-4) and INT8 (vLLM, VT, KTM)
//   - PagedAttention & PagedAttentionVarlen: V1 (<= 512) + V2 Split-K (> 512)
//     for FP16 vLLM, BF16 vLLM, INT8 vLLM, INT8 KTM across D in
//     {32, 64, 80, 96, 112, 120, 128, 192, 256, 512}, block_size in {8, 16, 32},
//     arbitrary GQA, sliding_window, softcapping, optional INT8 score_scales
//   - PagedQueryCodes: exact IEEE INT8 query quantization + score_scales (D=128/256)
//   - PagedPrefillAttention: warp-tiled split-K + reduce (BF16 vLLM, INT8 vLLM,
//     INT8 KTM, optional INT8 queries with exact dp4a scoring)
//   - PagedIndexStore: 16-bit row scatter into paged index plane

typedef signed char i8_t;
typedef unsigned short u16_t;
typedef int i32_t;
typedef unsigned int u32_t;
typedef long long i64_t;
typedef unsigned long long u64_t;

static constexpr i32_t kPagedAttnThreads = 256;
static constexpr i32_t kPagedAttnWarps = 8;
static constexpr i32_t kPagedPartitionSize = 512;

__device__ __forceinline__ float paged_neg_inf() {
  return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ float paged_nan_prop_max(float a, float b) {
  return (a >= b || (a != a)) ? a : b;
}

__device__ __forceinline__ float paged_bf16_to_f32(u16_t bits) {
  return __uint_as_float(static_cast<u32_t>(bits) << 16);
}

__device__ __forceinline__ u16_t paged_f32_to_bf16(float x) {
  u32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<u16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<u16_t>(u >> 16);
}

__device__ __forceinline__ float paged_fp16_to_f32(u16_t bits) {
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

__device__ __forceinline__ u16_t paged_f32_to_fp16(float x) {
  u16_t out;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
  return out;
}

template <bool IsBf16>
__device__ __forceinline__ float paged_load_f16_or_bf16(u16_t bits) {
  if constexpr (IsBf16) {
    return paged_bf16_to_f32(bits);
  } else {
    return paged_fp16_to_f32(bits);
  }
}

template <bool IsBf16>
__device__ __forceinline__ u16_t paged_store_f16_or_bf16(float x) {
  if constexpr (IsBf16) {
    return paged_f32_to_bf16(x);
  } else {
    return paged_f32_to_fp16(x);
  }
}

__device__ __forceinline__ i32_t paged_dp4a_s32(u32_t a, u32_t b, i32_t c) {
  i32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ float paged_warp_nan_prop_max(float v) {
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float paged_warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ i32_t paged_warp_sum_i32(i32_t v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ i32_t paged_clamp_i8_q(float scaled) {
  float rf = rintf(scaled);
  if (rf > 127.0f) {
    rf = 127.0f;
  } else if (rf < -127.0f) {
    rf = -127.0f;
  }
  return static_cast<i32_t>(rf);
}

// =============================================================================
// Kernel 1: PagedKVWrite for FP16/BF16 (raw 16-bit copy)
//   ValuesTokenMajor == false (vLLM):
//     k_pool [nb, H_kv, D/8, bs, 8], v_pool [nb, H_kv, D, bs]
//   ValuesTokenMajor == true (VT):
//     k_pool [nb, H_kv, bs, D],      v_pool [nb, H_kv, bs, D]
// Grid: dim3(num_tokens, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
template <bool ValuesTokenMajor>
__global__ void mlx_paged_kv_write_f16(
    const u16_t* __restrict__ new_k,
    const u16_t* __restrict__ new_v,
    u16_t* __restrict__ k_pool,
    u16_t* __restrict__ v_pool,
    const i64_t* __restrict__ slot_mapping,
    i32_t num_tokens,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size) {
  const i32_t token_idx = static_cast<i32_t>(blockIdx.x);
  if (token_idx >= num_tokens) {
    return;
  }
  const i64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }
  const i64_t block_idx = slot / block_size;
  const i64_t block_offset = slot % block_size;
  const i32_t elems_per_token = num_kv_heads * head_size;
  const i64_t src_tok_base = static_cast<i64_t>(token_idx) * elems_per_token;

  for (i32_t idx = static_cast<i32_t>(threadIdx.x); idx < elems_per_token;
       idx += static_cast<i32_t>(blockDim.x)) {
    const i32_t head_idx = idx / head_size;
    const i32_t d = idx % head_size;
    const u16_t kv_k = new_k[src_tok_base + idx];
    const u16_t kv_v = new_v[src_tok_base + idx];
    const i64_t bh = block_idx * num_kv_heads + head_idx;

    if constexpr (ValuesTokenMajor) {
      const i64_t dst_idx = (bh * block_size + block_offset) * head_size + d;
      k_pool[dst_idx] = kv_k;
      v_pool[dst_idx] = kv_v;
    } else {
      const i32_t k_chunks = head_size >> 3;
      const i32_t x_idx = d >> 3;
      const i32_t x_off = d & 7;
      const i64_t k_dst =
          ((bh * k_chunks + x_idx) * block_size + block_offset) * 8 + x_off;
      const i64_t v_dst = (bh * head_size + d) * block_size + block_offset;
      k_pool[k_dst] = kv_k;
      v_pool[v_dst] = kv_v;
    }
  }
}

// =============================================================================
// Kernel 2: PagedKVWrite for INT8 (BF16 input -> symmetric INT8 + FP32 scales)
//   LayoutMode 0 (vLLM): K [nb, H_kv, D/16, bs, 16], V [nb, H_kv, D, bs]
//   LayoutMode 1 (VT):   K [nb, H_kv, bs, D],        V [nb, H_kv, bs, D]
//   LayoutMode 2 (KTM):  K [nb, H_kv, bs, D],        V [nb, H_kv, D, bs]
// Grid: dim3(num_tokens, num_kv_heads, 2), Block: dim3(head_size, 1, 1) (128/256)
// =============================================================================
template <int LayoutMode>
__global__ void mlx_paged_kv_write_int8(
    const u16_t* __restrict__ new_k,
    const u16_t* __restrict__ new_v,
    i8_t* __restrict__ k_pool,
    i8_t* __restrict__ v_pool,
    const i64_t* __restrict__ slot_mapping,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    i32_t num_tokens,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size) {
  __shared__ float s_max[8];

  const i32_t token_idx = static_cast<i32_t>(blockIdx.x);
  const i32_t head_idx = static_cast<i32_t>(blockIdx.y);
  const i32_t is_v = static_cast<i32_t>(blockIdx.z);
  const i32_t d = static_cast<i32_t>(threadIdx.x);
  if (token_idx >= num_tokens || head_idx >= num_kv_heads) {
    return;
  }
  const i64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }

  const u16_t* src = is_v ? new_v : new_k;
  const i64_t src_idx =
      (static_cast<i64_t>(token_idx) * num_kv_heads + head_idx) * head_size + d;
  const float val = paged_bf16_to_f32(src[src_idx]);
  float local_max = fabsf(val);

  const i32_t warp_id = d >> 5;
  const i32_t lane_id = d & 31;
  const i32_t num_warps = head_size >> 5;

  local_max = paged_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_max[warp_id] = local_max;
  }
  __syncthreads();

  if (warp_id == 0) {
    float wm = (lane_id < num_warps) ? s_max[lane_id] : 0.0f;
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max[0] = wm;
    }
  }
  __syncthreads();

  const float maximum = s_max[0];
  const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
  const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);
  const i8_t q =
      static_cast<i8_t>((maximum == 0.0f) ? 0 : paged_clamp_i8_q(val * inv));

  const i64_t block_idx = slot / block_size;
  const i64_t block_offset = slot % block_size;
  const i64_t bh = block_idx * num_kv_heads + head_idx;
  const i64_t scale_idx = bh * block_size + block_offset;

  if (is_v) {
    if constexpr (LayoutMode == 1) {
      v_pool[scale_idx * head_size + d] = q;
    } else {
      v_pool[(bh * head_size + d) * block_size + block_offset] = q;
    }
    if (d == 0) {
      v_scale[scale_idx] = scale;
    }
  } else {
    if constexpr (LayoutMode == 0) {
      const i32_t k_chunks = head_size >> 4;
      const i32_t x_idx = d >> 4;
      const i32_t x_off = d & 15;
      k_pool[((bh * k_chunks + x_idx) * block_size + block_offset) * 16 + x_off] =
          q;
    } else {
      k_pool[scale_idx * head_size + d] = q;
    }
    if (d == 0) {
      k_scale[scale_idx] = scale;
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 3: PagedAttention & PagedAttentionVarlen (V1 & V2 Stage 1)
//   CacheMode 0: FP16 vLLM  (K [nb, Hkv, D/8, bs, 8],  V [nb, Hkv, D, bs])
//   CacheMode 1: BF16 vLLM  (K [nb, Hkv, D/8, bs, 8],  V [nb, Hkv, D, bs])
//   CacheMode 2: INT8 vLLM  (K [nb, Hkv, D/16, bs, 16], V [nb, Hkv, D, bs])
//   CacheMode 3: INT8 KTM   (K [nb, Hkv, bs, D],       V [nb, Hkv, D, bs])
// Grid: dim3(num_rows, num_q_heads, IsV2 ? max_num_partitions : 1)
// Block: dim3(256, 1, 1)
// =============================================================================
template <int CacheMode, bool IsVarlen, bool IsV2>
__global__ void mlx_paged_attention_cuda(
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    float* __restrict__ tmp_out,
    u16_t* __restrict__ out,
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    const float* __restrict__ score_scales,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size,
    i32_t max_blocks_per_seq,
    i32_t max_num_partitions,
    i32_t sliding_window,
    float scale,
    float softcapping) {
  __shared__ float s_q[512];
  __shared__ float s_logits[512];
  __shared__ float s_red[kPagedAttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  constexpr bool kIsBf16Io = (CacheMode != 0);
  constexpr bool kIsInt8 = (CacheMode == 2 || CacheMode == 3);

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t part_idx = IsV2 ? static_cast<i32_t>(blockIdx.z) : 0;
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  const i32_t kv_head = q_head / (num_q_heads / num_kv_heads);

  i32_t seq_idx = q_row;
  i32_t eff_len = 0;
  if constexpr (IsVarlen) {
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
    seq_idx = lo;
    const i32_t q_start = cu_seqlens_q[seq_idx];
    const i32_t q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    const i32_t q_pos = q_row - q_start;
    eff_len = seq_lens[seq_idx] - q_len + q_pos + 1;
  } else {
    eff_len = seq_lens[seq_idx];
  }

  const i32_t sliding_lower =
      (sliding_window > 0 && eff_len > sliding_window) ? (eff_len - sliding_window) : 0;
  const i32_t start_token = IsV2 ? (part_idx * kPagedPartitionSize) : 0;
  const i32_t end_token = IsV2
      ? ((start_token + kPagedPartitionSize < eff_len) ? (start_token + kPagedPartitionSize)
                                                       : eff_len)
      : eff_len;

  // Integer-bound early exit for empty or fully sliding-window-evicted partitions.
  // Never dereference block_table/pools for evicted tokens; preserve NaN on live rows.
  if (start_token >= eff_len || end_token <= sliding_lower) {
    if constexpr (IsV2) {
      const i64_t part_off =
          (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions + part_idx;
      if (tid == 0) {
        max_logits[part_off] = paged_neg_inf();
        exp_sums[part_off] = 0.0f;
      }
      float* part_out = tmp_out + part_off * head_size;
      for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
        part_out[d] = 0.0f;
      }
    } else {
      u16_t* row_out =
          out + (static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size;
      for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
        row_out[d] = 0u;
      }
    }
    return;
  }

  // Load query vector into shared memory.
  const i64_t q_base = (static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size;
  for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
    s_q[d] = paged_load_f16_or_bf16<kIsBf16Io>(q[q_base + d]);
  }
  __syncthreads();

  float eff_scale = scale;
  if constexpr (kIsInt8) {
    if (score_scales != nullptr) {
      eff_scale = score_scales[static_cast<i64_t>(q_row) * num_q_heads + q_head];
    }
  }

  const i32_t num_tokens = end_token - start_token;
  const i32_t* seq_bt =
      block_table + static_cast<i64_t>(seq_idx) * max_blocks_per_seq;

  // Phase 1: Q * K^T (8 lanes per token -> 32 tokens processed per step).
  const i32_t sub_group = tid >> 3;
  const i32_t sub_lane = tid & 7;
  const i32_t num_chunks = kIsInt8 ? (head_size >> 4) : (head_size >> 3);
  const i32_t tok_steps = (num_tokens + 31) >> 5;
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);

  float qk_max = paged_neg_inf();
  for (i32_t step = 0; step < tok_steps; ++step) {
    const i32_t i = step * 32 + sub_group;
    const i32_t tok = start_token + i;
    const bool valid_tok =
        (i < num_tokens) && (sliding_window <= 0 || tok >= sliding_lower);
    i32_t blk_idx = 0;
    i32_t tok_in_blk = 0;
    float acc = 0.0f;

    if (valid_tok) {
      blk_idx = seq_bt[tok / block_size];
      tok_in_blk = tok % block_size;
      const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;

      for (i32_t c = sub_lane; c < num_chunks; c += 8) {
        i64_t vec_idx;
        if constexpr (CacheMode == 3) {
          vec_idx = (bh * block_size + tok_in_blk) * num_chunks + c;
        } else {
          vec_idx = (bh * num_chunks + c) * block_size + tok_in_blk;
        }
        const uint4 kv = k_pool_u4[vec_idx];
        const u32_t words[4] = {kv.x, kv.y, kv.z, kv.w};

        if constexpr (!kIsInt8) {
          const i32_t d0 = c << 3;
          #pragma unroll
          for (i32_t w = 0; w < 4; ++w) {
            const u32_t ww = words[w];
            acc = fmaf(s_q[d0 + 2 * w],
                       paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww & 0xffffu)),
                       acc);
            acc = fmaf(s_q[d0 + 2 * w + 1],
                       paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww >> 16)),
                       acc);
          }
        } else {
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
        }
      }
    }

    // Sub-warp sum over 8 lanes (all 32 lanes converge).
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (i < num_tokens && sub_lane == 0) {
      if (!valid_tok) {
        s_logits[i] = paged_neg_inf();
      } else {
        float logit;
        if constexpr (kIsInt8) {
          const i64_t ks_idx =
              (static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * block_size +
              tok_in_blk;
          logit = (acc * k_scale[ks_idx]) * eff_scale;
        } else {
          logit = acc * eff_scale;
        }
        if (softcapping != 1.0f) {
          logit = tanhf(logit / softcapping) * softcapping;
        }
        s_logits[i] = logit;
        qk_max = paged_nan_prop_max(qk_max, logit);
      }
    }
  }
)cuda"
R"cuda(
  // Phase 2: Block-wide softmax over s_logits[0..num_tokens-1].
  qk_max = paged_warp_nan_prop_max(qk_max);
  if (lane_id == 0) {
    s_red[warp_id] = qk_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float max_logit = s_max_val;

  float local_exp_sum = 0.0f;
  for (i32_t i = tid; i < num_tokens; i += kPagedAttnThreads) {
    const i32_t tok = start_token + i;
    const bool valid = (sliding_window <= 0) || (tok >= sliding_lower);
    float p = valid ? expf(s_logits[i] - max_logit) : 0.0f;
    local_exp_sum += p;
    if constexpr (kIsInt8) {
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

  local_exp_sum = paged_warp_sum(local_exp_sum);
  if (lane_id == 0) {
    s_red[warp_id] = local_exp_sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : 0.0f;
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
      const i64_t part_off =
          (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions + part_idx;
      max_logits[part_off] = max_logit;
      exp_sums[part_off] = total_exp_sum;
    }
  }

  // Phase 3: P * V (v_pool is [nb, Hkv, D, bs] in all 4 CacheModes).
  // Use v_lanes = (bs * elem_bytes) / 16 (1, 2, or 4) coalesced uint4 lanes per d.
  const i32_t v_lanes = kIsInt8 ? (block_size >> 4) : (block_size >> 3);
  const i32_t d_stride = kPagedAttnThreads / v_lanes;
  const i32_t d_idx0 = tid / v_lanes;
  const i32_t v_lane = tid & (v_lanes - 1);
  const i32_t d_iters = (head_size + d_stride - 1) / d_stride;
  const i32_t start_block = start_token / block_size;
  const i32_t end_block = (end_token + block_size - 1) / block_size;
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);

  for (i32_t iter = 0; iter < d_iters; ++iter) {
    const i32_t d = d_idx0 + iter * d_stride;
    float acc = 0.0f;
    if (d < head_size) {
      for (i32_t lb = start_block; lb < end_block; ++lb) {
        const i32_t blk_start = lb * block_size;
        if (sliding_window > 0 && blk_start + block_size <= sliding_lower) {
          continue;
        }
        const i32_t blk_idx = seq_bt[lb];
        const i64_t v_vec_idx =
            ((static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * head_size + d) *
                v_lanes +
            v_lane;
        const uint4 v4 = v_pool_u4[v_vec_idx];
        const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
        const bool boundary = (blk_start < sliding_lower) ||
            (blk_start + block_size > end_token) || (blk_start < start_token);

        if constexpr (!kIsInt8) {
          const i32_t tok_base = blk_start + (v_lane << 3);
          if (!boundary) {
            const i32_t lbase = tok_base - start_token;
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              acc = fmaf(s_logits[lbase + 2 * w],
                         paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww & 0xffffu)),
                         acc);
              acc = fmaf(s_logits[lbase + 2 * w + 1],
                         paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww >> 16)),
                         acc);
            }
          } else {
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              const i32_t tok0 = tok_base + 2 * w;
              const i32_t tok1 = tok0 + 1;
              if (tok0 >= start_token && tok0 >= sliding_lower && tok0 < end_token) {
                acc = fmaf(s_logits[tok0 - start_token],
                           paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww & 0xffffu)),
                           acc);
              }
              if (tok1 >= start_token && tok1 >= sliding_lower && tok1 < end_token) {
                acc = fmaf(s_logits[tok1 - start_token],
                           paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww >> 16)),
                           acc);
              }
            }
          }
        } else {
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
                if (tok >= start_token && tok >= sliding_lower && tok < end_token) {
                  const float vf =
                      static_cast<float>(static_cast<i8_t>((ww >> (8 * b)) & 0xffu));
                  acc = fmaf(s_logits[tok - start_token], vf, acc);
                }
              }
            }
          }
        }
      }
    }

    // Intra-warp reduction across v_lanes (all 32 lanes converge).
    if (v_lanes >= 2) {
      acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    }
    if (v_lanes >= 4) {
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    }

    if (d < head_size && v_lane == 0) {
      if constexpr (IsV2) {
        const i64_t part_off =
            (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions +
            part_idx;
        tmp_out[part_off * head_size + d] = acc;
      } else {
        float val;
        if constexpr (!kIsInt8) {
          val = acc / (total_exp_sum + 1e-6f);
        } else {
          val = (total_exp_sum == 0.0f) ? 0.0f : (acc / total_exp_sum);
        }
        out[(static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size + d] =
            paged_store_f16_or_bf16<kIsBf16Io>(val);
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 4: PagedAttention V2 Stage-2 Reduction
//   OutMode 0: FP16 (divides by den + 1e-6f)
//   OutMode 1: BF16 (divides by den + 1e-6f)
//   OutMode 2: INT8 -> BF16 (den == 0 ? 0 : num / den; propagates NaN)
// Grid: dim3(num_rows, num_q_heads, 1), Block: dim3(256, 1, 1)
// =============================================================================
template <int OutMode, bool IsVarlen>
__global__ void mlx_paged_attention_v2_reduce_cuda(
    u16_t* __restrict__ out,
    const float* __restrict__ exp_sums,
    const float* __restrict__ max_logits,
    const float* __restrict__ tmp_out,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t head_size,
    i32_t max_num_partitions) {
  __shared__ float s_weights[512];
  __shared__ float s_red[kPagedAttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  constexpr bool kIsBf16Out = (OutMode != 0);
  constexpr bool kIsInt8Out = (OutMode == 2);

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;

  i32_t eff_len = 0;
  if constexpr (IsVarlen) {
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
    const i32_t q_start = cu_seqlens_q[lo];
    const i32_t q_len = cu_seqlens_q[lo + 1] - q_start;
    const i32_t q_pos = q_row - q_start;
    eff_len = seq_lens[lo] - q_len + q_pos + 1;
  } else {
    eff_len = seq_lens[q_row];
  }

  const i64_t out_row_base =
      (static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size;
  if (eff_len <= 0) {
    for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
      out[out_row_base + d] = 0u;
    }
    return;
  }

  const i32_t num_parts =
      (eff_len + kPagedPartitionSize - 1) / kPagedPartitionSize;
  const i64_t base_part =
      (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions;

  float local_max = paged_neg_inf();
  for (i32_t p = tid; p < num_parts; p += kPagedAttnThreads) {
    local_max = paged_nan_prop_max(local_max, max_logits[base_part + p]);
  }
  local_max = paged_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;

  float local_den = 0.0f;
  for (i32_t p = tid; p < num_parts; p += kPagedAttnThreads) {
    const float e = exp_sums[base_part + p];
    const float w =
        (e != 0.0f) ? expf(max_logits[base_part + p] - global_max) : 0.0f;
    if (p < 512) {
      s_weights[p] = w;
    }
    local_den = fmaf(e, w, local_den);
  }
  local_den = paged_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
    float num = 0.0f;
    const i64_t tmp_base = base_part * head_size + d;
    for (i32_t p = 0; p < num_parts; ++p) {
      float w;
      if (p < 512) {
        w = s_weights[p];
      } else {
        const float e = exp_sums[base_part + p];
        w = (e != 0.0f) ? expf(max_logits[base_part + p] - global_max) : 0.0f;
      }
      if (w != 0.0f) {
        num = fmaf(tmp_out[tmp_base + static_cast<i64_t>(p) * head_size], w, num);
      }
    }
    float val;
    if constexpr (!kIsInt8Out) {
      val = num / (den + 1e-6f);
    } else {
      val = (den == 0.0f) ? 0.0f : (num / den);
    }
    out[out_row_base + d] = paged_store_f16_or_bf16<kIsBf16Out>(val);
  }
}

// =============================================================================
// Kernel 5: PagedQueryCodes (D = 128 or 256, 4 lanes per (row, head))
//   Exact IEEE __fdiv_rn, 0x1p-100f threshold, 0x7f80u finiteness NaN guard,
//   codes stored as BF16 integers [-127..127] (signed-zero -> +0 via int cast),
//   score_scales = (D == 256 ? 0.0625f : 0.08838834764831845f) * row_scale.
// Grid: dim3((rows * query_heads + 63) / 64, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
template <int HeadDim>
__global__ void mlx_paged_query_codes_cuda(
    const u16_t* __restrict__ q,
    const i32_t* __restrict__ positions,
    u16_t* __restrict__ codes,
    float* __restrict__ score_scales,
    u32_t rows,
    u32_t query_heads,
    u32_t from,
    float scale) {
  constexpr i32_t kQuarter = HeadDim / 4;
  constexpr i32_t kVecs = kQuarter / 4;
  constexpr float kInvSqrtD =
      (HeadDim == 256) ? 0.0625f : 0.08838834764831845f;

  const u64_t total_pairs = static_cast<u64_t>(rows) * query_heads;
  const u64_t lane_global =
      static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const u64_t pair_idx = lane_global >> 2;
  const u32_t sub_lane = static_cast<u32_t>(lane_global & 3u);

  const bool active = pair_idx < total_pairs;
  const u32_t row = active ? static_cast<u32_t>(pair_idx / query_heads) : 0u;
  const u32_t pos = active ? static_cast<u32_t>(positions[row]) : 0u;
  const bool quantize = active && (pos >= from);

  const u64_t first = pair_idx * HeadDim + sub_lane * kQuarter;
  const uint2* src_u2 = reinterpret_cast<const uint2*>(q + first);
  uint2* dst_u2 = reinterpret_cast<uint2*>(codes + first);

  if (active && !quantize) {
    #pragma unroll
    for (i32_t i = 0; i < kVecs; ++i) {
      dst_u2[i] = src_u2[i];
    }
    if (sub_lane == 0u) {
      score_scales[pair_idx] = scale;
    }
  }

  float maximum = 0.0f;
  u32_t finite = 1u;
  if (quantize) {
    #pragma unroll
    for (i32_t i = 0; i < kVecs; ++i) {
      const uint2 v = src_u2[i];
      const u16_t b0 = static_cast<u16_t>(v.x & 0xffffu);
      const u16_t b1 = static_cast<u16_t>(v.x >> 16);
      const u16_t b2 = static_cast<u16_t>(v.y & 0xffffu);
      const u16_t b3 = static_cast<u16_t>(v.y >> 16);
      if ((b0 & 0x7f80u) == 0x7f80u || (b1 & 0x7f80u) == 0x7f80u ||
          (b2 & 0x7f80u) == 0x7f80u || (b3 & 0x7f80u) == 0x7f80u) {
        finite = 0u;
      }
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b0)));
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b1)));
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b2)));
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b3)));
    }
  }

  // Keep all 32 warp lanes active through the 4-lane XOR shuffles.
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
  finite &= __shfl_xor_sync(0xffffffffu, finite, 1);
  finite &= __shfl_xor_sync(0xffffffffu, finite, 2);

  if (quantize) {
    const bool coded = maximum > 0x1p-100f;
    const float row_scale = coded ? __fdiv_rn(maximum, 127.0f) : 0.0f;
    const float inv = coded ? __fdiv_rn(127.0f, maximum) : 0.0f;
    #pragma unroll
    for (i32_t i = 0; i < kVecs; ++i) {
      const uint2 v = src_u2[i];
      const u16_t q0 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.x & 0xffffu)) * inv)));
      const u16_t q1 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.x >> 16)) * inv)));
      const u16_t q2 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.y & 0xffffu)) * inv)));
      const u16_t q3 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.y >> 16)) * inv)));
      uint2 packed;
      packed.x = static_cast<u32_t>(q0) | (static_cast<u32_t>(q1) << 16);
      packed.y = static_cast<u32_t>(q2) | (static_cast<u32_t>(q3) << 16);
      dst_u2[i] = packed;
    }
    if (sub_lane == 0u) {
      const u32_t scale_bits =
          (finite != 0u) ? __float_as_uint(row_scale) : 0x7fc00000u;
      score_scales[pair_idx] = kInvSqrtD * __uint_as_float(scale_bits);
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 6: PagedPrefillAttention Split-K (8 warps per CTA sharing K/V SMEM)
//   CacheMode 0: BF16 vLLM (K [nb, Hkv, D/8, bs, 8],  V [nb, Hkv, D, bs])
//   CacheMode 1: INT8 vLLM (K [nb, Hkv, D/16, bs, 16], V [nb, Hkv, D, bs])
//   CacheMode 2: INT8 KTM  (K [nb, Hkv, bs, D],       V [nb, Hkv, D, bs])
//   Int8Queries: exact paged_int8_activation_block + dp4a.s32.s32 scoring
// Grid:  dim3((rows * group + 7) / 8, num_kv_heads, splits)
// Block: dim3(256, 1, 1), Dynamic SMEM: block_size * head_size * elem_bytes
// =============================================================================
template <int CacheMode, bool Int8Queries>
__global__ void mlx_paged_prefill_split_cuda(
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    float* __restrict__ workspace,
    u16_t* __restrict__ out,
    i64_t stats_offset,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t head_size,
    float scale) {
  extern __shared__ u32_t s_dyn[];
  __shared__ float s_k_scale[32];
  __shared__ float s_v_scale[32];
  (void)s_k_scale;
  (void)s_v_scale;

  constexpr bool kIsInt8 = (CacheMode == 1 || CacheMode == 2);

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
  const i32_t my_causal_end = committed_tokens + my_row + 1;

  // CTA-uniform visible horizon across all active warps in this 8-warp tile.
  const i32_t tile_last_fused =
      ((fused_tile * 8 + 7) < (num_fused - 1)) ? (fused_tile * 8 + 7) : (num_fused - 1);
  const i32_t tile_last_row = tile_last_fused / group;
  const i32_t tile_visible_tokens = committed_tokens + tile_last_row + 1;
  const i32_t tile_blocks = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t blocks_per_split = (tile_blocks + splits - 1) / splits;
  const i32_t blk_begin = split * blocks_per_split;
  const i32_t blk_end = (blk_begin + blocks_per_split < tile_blocks)
      ? (blk_begin + blocks_per_split)
      : tile_blocks;

  float* stats = workspace + stats_offset;

  // CTA-uniform early exit when this split has no blocks for this tile.
  if (blk_begin >= blk_end) {
    if (warp_active) {
      if (splits == 1) {
        u16_t* row_out =
            out + (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * head_size;
        for (i32_t d = lane_id; d < head_size; d += 32) {
          row_out[d] = 0u;
        }
      } else {
        const i64_t slot =
            (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * splits + split;
        if (lane_id == 0) {
          stats[slot * 2 + 0] = paged_neg_inf();
          stats[slot * 2 + 1] = 0.0f;
        }
        float* part_out = workspace + slot * head_size;
        for (i32_t d = lane_id; d < head_size; d += 32) {
          part_out[d] = 0.0f;
        }
      }
    }
    return;
  }

  // Load query vector into warp registers (or quantize for Int8Queries).
  const i32_t d_iters = (head_size + 31) >> 5;
  float q_reg[16];
  u32_t q_i8[2];
  q_i8[0] = 0u;
  q_i8[1] = 0u;
  (void)q_reg;
  (void)q_i8;
  float my_score_scale = (head_size == 256)
      ? 0.0625f
      : ((head_size == 128) ? 0.08838834764831845f : scale);

  if (warp_active) {
    const i64_t q_base =
        (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * head_size;
    if constexpr (Int8Queries) {
      // HeadDim is 128 (4 elems/lane -> 1 u32) or 256 (8 elems/lane -> 2 u32).
      const i32_t n_words = head_size >> 7;
      float qf[8];
      float maximum = 0.0f;
      u32_t finite = 1u;
      #pragma unroll
      for (i32_t w = 0; w < 2; ++w) {
        if (w < n_words) {
          const i32_t d0 = w * 128 + lane_id * 4;
          #pragma unroll
          for (i32_t j = 0; j < 4; ++j) {
            const u16_t bits = q[q_base + d0 + j];
            if ((bits & 0x7f80u) == 0x7f80u) {
              finite = 0u;
            }
            const float vf = paged_bf16_to_f32(bits);
            qf[w * 4 + j] = vf;
            maximum = fmaxf(maximum, fabsf(vf));
          }
        }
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

      #pragma unroll
      for (i32_t w = 0; w < 2; ++w) {
        if (w < n_words) {
          const u32_t b0 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 0] * inv))));
          const u32_t b1 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 1] * inv))));
          const u32_t b2 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 2] * inv))));
          const u32_t b3 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 3] * inv))));
          q_i8[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
      }
    } else {
      for (i32_t k = 0; k < d_iters; ++k) {
        const i32_t d = lane_id + k * 32;
        q_reg[k] = (d < head_size) ? paged_bf16_to_f32(q[q_base + d]) : 0.0f;
      }
    }
  }

  float o_acc[16];
  for (i32_t k = 0; k < d_iters; ++k) {
    o_acc[k] = 0.0f;
  }
  float row_max = paged_neg_inf();
  float row_sum = 0.0f;

  u16_t* s_kv_u16 = reinterpret_cast<u16_t*>(s_dyn);
  i8_t* s_kv_i8 = reinterpret_cast<i8_t*>(s_dyn);
  uint4* s_kv_u4 = reinterpret_cast<uint4*>(s_dyn);
  (void)s_kv_u16;
  (void)s_kv_i8;
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);

  const i32_t k_chunks = kIsInt8 ? (head_size >> 4) : (head_size >> 3);
  const i32_t k_total_vecs = k_chunks * block_size;
  const i32_t v_chunks = kIsInt8 ? (block_size >> 4) : (block_size >> 3);
  const i32_t v_total_vecs = head_size * v_chunks;
)cuda"
R"cuda(
  for (i32_t lb = blk_begin; lb < blk_end; ++lb) {
    const i32_t blk_idx = block_table[lb];
    const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;
    const i32_t blk_start = lb * block_size;
    const i32_t blk_tokens = (blk_start + block_size <= tile_visible_tokens)
        ? block_size
        : (tile_visible_tokens - blk_start);

    // 1. All 256 threads cooperatively stage K [block_size, head_size] + scales.
    for (i32_t idx = tid; idx < k_total_vecs; idx += kPagedAttnThreads) {
      if constexpr (CacheMode == 2) {
        s_kv_u4[idx] = k_pool_u4[bh * k_total_vecs + idx];
      } else {
        const i32_t c = idx / block_size;
        const i32_t t = idx % block_size;
        s_kv_u4[t * k_chunks + c] = k_pool_u4[bh * k_total_vecs + idx];
      }
    }
    if constexpr (kIsInt8) {
      if (tid < block_size) {
        const i64_t sc_idx = bh * block_size + tid;
        s_k_scale[tid] = k_scale[sc_idx];
        s_v_scale[tid] = v_scale[sc_idx];
      }
    }
    __syncthreads();

    // 2. Per-warp Q * K^T + online softmax (lane t holds token t's weight p).
    const bool has_valid_in_blk = warp_active && (blk_start < my_causal_end);
    float rescale = 1.0f;
    float p = 0.0f;

    if (has_valid_in_blk) {
      float my_score = 0.0f;
      for (i32_t t = 0; t < blk_tokens; ++t) {
        float dot_f;
        if constexpr (Int8Queries) {
          const u32_t* k_row_u32 =
              reinterpret_cast<const u32_t*>(s_kv_i8 + t * head_size);
          i32_t idot = paged_dp4a_s32(q_i8[0], k_row_u32[lane_id], 0);
          if (head_size == 256) {
            idot = paged_dp4a_s32(q_i8[1], k_row_u32[32 + lane_id], idot);
          }
          dot_f = static_cast<float>(paged_warp_sum_i32(idot));
        } else {
          float dot = 0.0f;
          for (i32_t k = 0; k < d_iters; ++k) {
            const i32_t d = lane_id + k * 32;
            if (d < head_size) {
              float kf;
              if constexpr (kIsInt8) {
                kf = static_cast<float>(s_kv_i8[t * head_size + d]);
              } else {
                kf = paged_bf16_to_f32(s_kv_u16[t * head_size + d]);
              }
              dot = fmaf(q_reg[k], kf, dot);
            }
          }
          dot_f = paged_warp_sum(dot);
        }
        if (lane_id == t) {
          my_score = dot_f;
        }
      }

      const bool valid =
          (lane_id < blk_tokens) && (blk_start + lane_id < my_causal_end);
      float s = paged_neg_inf();
      if (valid) {
        if constexpr (kIsInt8) {
          s = (my_score * s_k_scale[lane_id]) * my_score_scale;
        } else {
          s = my_score * my_score_scale;
        }
      }

      const float blk_max = paged_warp_nan_prop_max(s);
      const float new_max = paged_nan_prop_max(row_max, blk_max);
      if (row_max != paged_neg_inf() || (row_max != row_max)) {
        rescale = (new_max == row_max) ? 1.0f : expf(row_max - new_max);
      } else {
        rescale = 0.0f;
      }
      p = valid ? expf(s - new_max) : 0.0f;
      const float blk_sum = paged_warp_sum(p);
      row_sum = row_sum * rescale + blk_sum;
      row_max = new_max;
      if constexpr (kIsInt8) {
        p = valid ? (p * s_v_scale[lane_id]) : 0.0f;
      }
    }
    __syncthreads();

    // 3. All 256 threads cooperatively stage V transposed to [block_size, head_size].
    for (i32_t idx = tid; idx < v_total_vecs; idx += kPagedAttnThreads) {
      const i32_t d = idx / v_chunks;
      const i32_t vc = idx % v_chunks;
      const uint4 v4 = v_pool_u4[bh * v_total_vecs + idx];
      const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
      if constexpr (!kIsInt8) {
        const i32_t t0 = vc << 3;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_u16[(t0 + 2 * w) * head_size + d] =
              static_cast<u16_t>(ww & 0xffffu);
          s_kv_u16[(t0 + 2 * w + 1) * head_size + d] =
              static_cast<u16_t>(ww >> 16);
        }
      } else {
        const i32_t t0 = vc << 4;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_i8[(t0 + 4 * w + 0) * head_size + d] =
              static_cast<i8_t>(ww & 0xffu);
          s_kv_i8[(t0 + 4 * w + 1) * head_size + d] =
              static_cast<i8_t>((ww >> 8) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 2) * head_size + d] =
              static_cast<i8_t>((ww >> 16) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 3) * head_size + d] =
              static_cast<i8_t>((ww >> 24) & 0xffu);
        }
      }
    }
    __syncthreads();

    // 4. Per-warp rescale + P * V accumulation.
    if (has_valid_in_blk) {
      if (rescale != 1.0f) {
        for (i32_t k = 0; k < d_iters; ++k) {
          o_acc[k] *= rescale;
        }
      }
      for (i32_t t = 0; t < blk_tokens; ++t) {
        const float pt = __shfl_sync(0xffffffffu, p, t);
        if (pt == 0.0f) {
          continue;
        }
        for (i32_t k = 0; k < d_iters; ++k) {
          const i32_t d = lane_id + k * 32;
          if (d < head_size) {
            float vf;
            if constexpr (kIsInt8) {
              vf = static_cast<float>(s_kv_i8[t * head_size + d]);
            } else {
              vf = paged_bf16_to_f32(s_kv_u16[t * head_size + d]);
            }
            o_acc[k] = fmaf(pt, vf, o_acc[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Write direct BF16 output (splits == 1) or FP32 partials + stats (splits > 1).
  if (warp_active) {
    if (splits == 1) {
      u16_t* row_out =
          out + (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * head_size;
      for (i32_t k = 0; k < d_iters; ++k) {
        const i32_t d = lane_id + k * 32;
        if (d < head_size) {
          const float val = (row_sum == 0.0f) ? 0.0f : (o_acc[k] / row_sum);
          row_out[d] = paged_f32_to_bf16(val);
        }
      }
    } else {
      const i64_t slot =
          (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * splits + split;
      if (lane_id == 0) {
        stats[slot * 2 + 0] = row_max;
        stats[slot * 2 + 1] = row_sum;
      }
      float* part_out = workspace + slot * head_size;
      for (i32_t k = 0; k < d_iters; ++k) {
        const i32_t d = lane_id + k * 32;
        if (d < head_size) {
          part_out[d] = o_acc[k];
        }
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 7: PagedPrefillAttention Split-K Reduction
// Grid: dim3(rows, num_q_heads, 1), Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void mlx_paged_prefill_reduce_cuda(
    const float* __restrict__ workspace,
    u16_t* __restrict__ out,
    i64_t stats_offset,
    i32_t rows,
    i32_t splits,
    i32_t num_q_heads,
    i32_t head_size) {
  __shared__ float s_weights[128];
  __shared__ float s_red[kPagedAttnWarps];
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

  const float* stats = workspace + stats_offset;
  const i64_t base_split =
      (static_cast<i64_t>(row) * num_q_heads + q_head) * splits;

  float local_max = paged_neg_inf();
  for (i32_t sp = tid; sp < splits; sp += kPagedAttnThreads) {
    local_max = paged_nan_prop_max(local_max, stats[(base_split + sp) * 2 + 0]);
  }
  local_max = paged_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;

  float local_den = 0.0f;
  for (i32_t sp = tid; sp < splits; sp += kPagedAttnThreads) {
    const float m = stats[(base_split + sp) * 2 + 0];
    const float e = stats[(base_split + sp) * 2 + 1];
    const float w = (e != 0.0f) ? expf(m - global_max) : 0.0f;
    s_weights[sp] = w;
    local_den = fmaf(e, w, local_den);
  }
  local_den = paged_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  u16_t* row_out =
      out + (static_cast<i64_t>(row) * num_q_heads + q_head) * head_size;
  for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
    float num = 0.0f;
    const i64_t part_base = base_split * head_size + d;
    for (i32_t sp = 0; sp < splits; ++sp) {
      const float w = s_weights[sp];
      if (w != 0.0f) {
        num = fmaf(workspace[part_base + static_cast<i64_t>(sp) * head_size], w, num);
      }
    }
    const float val = (den == 0.0f) ? 0.0f : (num / den);
    row_out[d] = paged_f32_to_bf16(val);
  }
}

// =============================================================================
// Kernel 8: PagedIndexStore (raw 16-bit scatter into index plane)
// Grid: dim3((count * dim + 255) / 256, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void mlx_paged_index_store_cuda(
    u16_t* __restrict__ plane,
    const u16_t* __restrict__ rows,
    const i32_t* __restrict__ slots,
    u32_t dim,
    u32_t count) {
  const u64_t total = static_cast<u64_t>(count) * static_cast<u64_t>(dim);
  const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const u64_t r = idx / dim;
  const u64_t c = idx % dim;
  plane[static_cast<u64_t>(static_cast<u32_t>(slots[r])) * dim + c] = rows[idx];
}
)cuda"
