// Single-block CUDA NVRTC Fish S2-Pro sampler with optional inline RAS
// (Repetition Aware Sampling) for [1, V] logits (1 <= V <= 4100; Slow-AR
// V = 4097, Fast-AR V = 4096). Exact behavioral parity with
// `metal/common/sample_fish_logits.metal.inc`:
//   1. Loads logits into F32 registers (N_READS = 8 so blockDim.x <= 544 <= 1024
//      for V <= 4100), rejects NaN / non-finite max, and finds argmax (lowest
//      index on ties).
//   2. Computes raw temperature = 1.0 softmax probabilities `raw_p` over all V.
//   3. Applies exact Fish top_k selection on raw logits (4-pass 8-bit radix
//      select + deterministic lowest-index tie-breaker so exactly `k` tokens
//      remain).
//   4. Applies Fish top_p nucleus filter on raw temperature = 1.0 probabilities
//      (`rank == 0 || cum_prob[rank] <= top_p`, always keeping rank 0):
//        - For `k <= 256` (including Fish default `top_k = 30`): compacts and
//          bitonic-sorts the `k` candidates ONCE in shared memory, computing
//          exact sequential cumulative probabilities reused by RAS.
//        - For `k > 256` (including `top_k = 0`): runs an exact 8-pass 4-bit
//          radix threshold search with deterministic index tie-breaking.
//   5. Divides kept logits by `max(temperature, 1e-5)`, softmaxes, and draws
//      via vocab-index-order inverse CDF with `u_normal` in [0, 1).
//   6. When `USE_RAS` and `tok_normal != eos_index` and `tok_normal` appears in
//      `ras_window[0..ras_len]`, re-filters with `high_top_p` on the already
//      computed raw probabilities (reusing the sorted top-k buffer when
//      `k <= 256`), divides by `max(high_temp, 1e-5)`, softmaxes, and draws
//      `tok_high` with `u_high` in the SAME single kernel dispatch.
//
// Split into raw-string chunks well under 16 KB for MSVC C2026.

R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define FISH_NEG_INF (__uint_as_float(0xff800000u))

template <typename T>
__device__ __forceinline__ float fish_to_f32(T v);

template <>
__device__ __forceinline__ float fish_to_f32<nv_bfloat16>(nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float fish_to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float fish_to_f32<float>(float v) {
  return v;
}

__device__ __forceinline__ unsigned int fish_float_to_ordered_u32(float v) {
  const float v_norm = (v == 0.0f) ? 0.0f : v;
  const unsigned int bits = __float_as_uint(v_norm);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float fish_warp_max_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float fish_warp_sum_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ unsigned int fish_warp_min_u32(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned int other = __shfl_xor_sync(0xffffffffu, v, offset);
    if (other < v) {
      v = other;
    }
  }
  return v;
}

__device__ __forceinline__ unsigned int fish_warp_max_u32(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned int other = __shfl_xor_sync(0xffffffffu, v, offset);
    if (other > v) {
      v = other;
    }
  }
  return v;
}

__device__ __forceinline__ unsigned int fish_warp_prefix_inclusive_sum_u32(
    unsigned int v, unsigned int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const unsigned int up = __shfl_up_sync(0xffffffffu, v, offset);
    if (lane >= static_cast<unsigned int>(offset)) {
      v += up;
    }
  }
  return v;
}

__device__ __forceinline__ unsigned int fish_warp_prefix_exclusive_sum_u32(
    unsigned int v, unsigned int lane) {
  return fish_warp_prefix_inclusive_sum_u32(v, lane) - v;
}

__device__ __forceinline__ float fish_warp_prefix_inclusive_sum_f32(
    float v, unsigned int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float up = __shfl_up_sync(0xffffffffu, v, offset);
    if (lane >= static_cast<unsigned int>(offset)) {
      v += up;
    }
  }
  return v;
}

__device__ __forceinline__ float fish_warp_prefix_exclusive_sum_f32(
    float v, unsigned int lane) {
  const float inc = fish_warp_prefix_inclusive_sum_f32(v, lane);
  const float prev = __shfl_up_sync(0xffffffffu, inc, 1);
  return (lane == 0u) ? 0.0f : prev;
}
)cuda"
R"cuda(
template <typename T, bool USE_RAS>
__global__ __launch_bounds__(544, 1) void mlx_sample_fish_logits_cuda_kernel(
    const T* __restrict__ logits,
    const int* __restrict__ ras_window,
    int ras_len,
    int V,
    float u_normal,
    float temperature,
    float top_p,
    int top_k,
    float u_high,
    float high_temp,
    float high_top_p,
    int eos_index,
    int* __restrict__ token) {
  constexpr int N_READS = 8;
  constexpr int WARP_SIZE = 32;
  const int lid = static_cast<int>(threadIdx.x);
  const int tg = static_cast<int>(blockDim.x);
  const int num_warps = tg >> 5;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const int first = lid * N_READS;

  __shared__ unsigned int hist[256];
  __shared__ float sg_mass[32 * 16];
  __shared__ float bucket_totals[16];
  __shared__ unsigned int pick[2];
  __shared__ float pick_above[1];
  __shared__ float local_max[WARP_SIZE];
  __shared__ float local_sum[WARP_SIZE];
  __shared__ unsigned int local_u32[WARP_SIZE];
  __shared__ unsigned int local_u32_b[WARP_SIZE];
  __shared__ float tg_max[1];
  __shared__ float tg_sum[1];
  __shared__ unsigned int tg_top1[1];
  __shared__ unsigned int tg_nan[1];
  __shared__ float tk_logit[256];
  __shared__ float tk_prob[256];
  __shared__ float tk_cum[256];
  __shared__ unsigned int tk_idx[256];
  __shared__ float cut_logit[1];
  __shared__ unsigned int cut_idx[1];
  __shared__ int out_tok[1];
  __shared__ unsigned int ras_hit[1];

  // 1. Load logits into F32 registers, detect NaN, and find global argmax.
  float raw_ld[N_READS];
  float best = FISH_NEG_INF;
  unsigned int best_idx = 0xffffffffu;
  unsigned int any_nan = 0u;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const int j = first + i;
    if (j < V) {
      const float v = fish_to_f32<T>(logits[j]);
      raw_ld[i] = v;
      if (isnan(v)) {
        any_nan = 1u;
      } else if (v > best || (v == best && static_cast<unsigned int>(j) < best_idx)) {
        best = v;
        best_idx = static_cast<unsigned int>(j);
      }
    } else {
      raw_ld[i] = FISH_NEG_INF;
    }
  }

  const float sg_best = fish_warp_max_f32(best);
  const unsigned int sg_idx =
      fish_warp_min_u32((best == sg_best) ? best_idx : 0xffffffffu);
  const unsigned int sg_nan = fish_warp_max_u32(any_nan);
  if (lane == 0u) {
    local_max[warp] = sg_best;
    local_u32[warp] = sg_idx;
    local_u32_b[warp] = sg_nan;
  }
  __syncthreads();
  if (warp == 0u) {
    const bool live = lane < static_cast<unsigned int>(num_warps);
    const float val = live ? local_max[lane] : FISH_NEG_INF;
    const unsigned int idx = live ? local_u32[lane] : 0xffffffffu;
    const unsigned int nan_f = live ? local_u32_b[lane] : 0u;
    const float top = fish_warp_max_f32(val);
    const unsigned int winner =
        fish_warp_min_u32((val == top) ? idx : 0xffffffffu);
    const unsigned int tot_nan = fish_warp_max_u32(nan_f);
    if (lane == 0u) {
      tg_max[0] = top;
      tg_top1[0] = winner;
      tg_nan[0] = tot_nan;
    }
  }
  __syncthreads();
  const float max_raw = tg_max[0];
  const unsigned int top1_idx = tg_top1[0];
  if (tg_nan[0] != 0u || !isfinite(max_raw) ||
      top1_idx >= static_cast<unsigned int>(V)) {
    if (lid == 0) {
      token[0] = -1;
    }
    return;
  }

  if (!USE_RAS && temperature <= 1e-6f) {
    if (lid == 0) {
      token[0] = static_cast<int>(top1_idx);
    }
    return;
  }

  // 2. Raw temperature = 1.0 softmax probabilities over all V tokens.
  float raw_p[N_READS];
  float sum_exp_raw = 0.0f;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    if (first + i < V) {
      const float ex = expf(raw_ld[i] - max_raw);
      raw_p[i] = ex;
      sum_exp_raw += ex;
    } else {
      raw_p[i] = 0.0f;
    }
  }
  sum_exp_raw = fish_warp_sum_f32(sum_exp_raw);
  if (lane == 0u) {
    local_sum[warp] = sum_exp_raw;
  }
  __syncthreads();
  if (warp == 0u) {
    const float v = (lane < static_cast<unsigned int>(num_warps))
        ? local_sum[lane]
        : 0.0f;
    const float tot = fish_warp_sum_f32(v);
    if (lane == 0u) {
      tg_sum[0] = tot;
    }
  }
  __syncthreads();
  const float total_exp_raw = tg_sum[0];
  if (!isfinite(total_exp_raw) || total_exp_raw <= 0.0f) {
    if (lid == 0) {
      token[0] = -1;
    }
    return;
  }
  const float inv_sum_raw = 1.0f / total_exp_raw;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    raw_p[i] = (first + i < V) ? (raw_p[i] * inv_sum_raw) : 0.0f;
  }

  // 3. Exact top_k selection on raw logits (with lowest-index tie-breaker).
  const int k = (top_k > 0 && top_k < V) ? top_k : V;
  bool in_topk[N_READS];
  if (k < V) {
    unsigned int keys[N_READS];
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      keys[i] = fish_float_to_ordered_u32(raw_ld[i]);
    }
    unsigned int prefix = 0u;
    unsigned int mask = 0u;
    unsigned int remaining = static_cast<unsigned int>(k);
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int b = lid; b < 256; b += tg) {
        hist[b] = 0u;
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        if (first + i < V && (keys[i] & mask) == prefix) {
          atomicAdd(&hist[(keys[i] >> shift) & 0xffu], 1u);
        }
      }
      __syncthreads();
      if (warp == 0u) {
        unsigned int counts[8];
        unsigned int sum = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          counts[j] = hist[lane * 8u + static_cast<unsigned int>(j)];
          sum += counts[j];
        }
        const unsigned int prefix_inc =
            fish_warp_prefix_inclusive_sum_u32(sum, lane);
        const unsigned int total = __shfl_sync(0xffffffffu, prefix_inc, 31);
        const unsigned int above = total - prefix_inc;
        if (above < remaining && remaining <= above + sum) {
          unsigned int seen_cnt = above;
          for (int j = 7; j >= 0; --j) {
            if (seen_cnt + counts[j] >= remaining) {
              pick[0] = lane * 8u + static_cast<unsigned int>(j);
              pick[1] = remaining - seen_cnt;
              break;
            }
            seen_cnt += counts[j];
          }
        }
      }
      __syncthreads();
      prefix |= pick[0] << shift;
      mask |= 0xffu << shift;
      remaining = pick[1];
    }

    unsigned int eq_cnt = 0u;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      if (first + i < V && keys[i] == prefix) {
        eq_cnt++;
      }
    }
    const unsigned int eq_lane_inc =
        fish_warp_prefix_inclusive_sum_u32(eq_cnt, lane);
    const unsigned int eq_lane_excl = eq_lane_inc - eq_cnt;
    const unsigned int eq_sg_tot = __shfl_sync(0xffffffffu, eq_lane_inc, 31);
    if (lane == 0u) {
      local_u32[warp] = eq_sg_tot;
    }
    __syncthreads();
    if (warp == 0u) {
      const unsigned int v = (lane < static_cast<unsigned int>(num_warps))
          ? local_u32[lane]
          : 0u;
      local_u32_b[lane] = fish_warp_prefix_exclusive_sum_u32(v, lane);
    }
    __syncthreads();
    unsigned int eq_pos = local_u32_b[warp] + eq_lane_excl;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      if (first + i < V) {
        if (keys[i] > prefix) {
          in_topk[i] = true;
        } else if (keys[i] == prefix) {
          in_topk[i] = (eq_pos < remaining);
          eq_pos++;
        } else {
          in_topk[i] = false;
        }
      } else {
        in_topk[i] = false;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      in_topk[i] = (first + i < V);
    }
  }
)cuda"
R"cuda(
  // 4. Shared top-p preparation: sum of raw_p within top_k, and for k <= 256
  //    one-time compact + bitonic sort reused by both normal and RAS passes.
  const bool need_top_p =
      (temperature > 1e-6f && top_p < 1.0f) ||
      (USE_RAS && high_temp > 1e-6f && high_top_p < 1.0f);
  float sum_topk_p = 1.0f;
  if (need_top_p) {
    float local_tk_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      if (in_topk[i]) {
        local_tk_sum += raw_p[i];
      }
    }
    local_tk_sum = fish_warp_sum_f32(local_tk_sum);
    if (lane == 0u) {
      local_sum[warp] = local_tk_sum;
    }
    __syncthreads();
    if (warp == 0u) {
      const float v = (lane < static_cast<unsigned int>(num_warps))
          ? local_sum[lane]
          : 0.0f;
      const float tot = fish_warp_sum_f32(v);
      if (lane == 0u) {
        tg_sum[0] = tot;
      }
    }
    __syncthreads();
    sum_topk_p = tg_sum[0];

    if (k <= 256) {
      unsigned int tk_cnt = 0u;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        if (in_topk[i]) {
          tk_cnt++;
        }
      }
      const unsigned int tk_lane_inc =
          fish_warp_prefix_inclusive_sum_u32(tk_cnt, lane);
      const unsigned int tk_lane_excl = tk_lane_inc - tk_cnt;
      const unsigned int tk_sg_tot = __shfl_sync(0xffffffffu, tk_lane_inc, 31);
      if (lane == 0u) {
        local_u32[warp] = tk_sg_tot;
      }
      __syncthreads();
      if (warp == 0u) {
        const unsigned int v = (lane < static_cast<unsigned int>(num_warps))
            ? local_u32[lane]
            : 0u;
        local_u32_b[lane] = fish_warp_prefix_exclusive_sum_u32(v, lane);
      }
      __syncthreads();
      unsigned int dst = local_u32_b[warp] + tk_lane_excl;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        if (in_topk[i]) {
          tk_logit[dst] = raw_ld[i];
          tk_prob[dst] = raw_p[i];
          tk_idx[dst] = static_cast<unsigned int>(first + i);
          dst++;
        }
      }
      unsigned int P = 1u;
      while (P < static_cast<unsigned int>(k)) {
        P <<= 1;
      }
      for (unsigned int r = static_cast<unsigned int>(k) + static_cast<unsigned int>(lid);
           r < P; r += static_cast<unsigned int>(tg)) {
        tk_logit[r] = FISH_NEG_INF;
        tk_prob[r] = 0.0f;
        tk_idx[r] = 0xffffffffu;
      }
      __syncthreads();

      for (unsigned int size = 2u; size <= P; size <<= 1) {
        for (unsigned int stride = size >> 1; stride > 0u; stride >>= 1) {
          for (unsigned int pair = static_cast<unsigned int>(lid);
               pair < (P >> 1); pair += static_cast<unsigned int>(tg)) {
            const unsigned int block = pair / stride;
            const unsigned int off = pair % stride;
            const unsigned int a = block * (stride << 1) + off;
            const unsigned int b = a + stride;
            const bool desc = ((a & size) == 0u);
            const float va = tk_logit[a];
            const float vb = tk_logit[b];
            const unsigned int ia = tk_idx[a];
            const unsigned int ib = tk_idx[b];
            const bool a_before_b = (va > vb) || (va == vb && ia < ib);
            if (desc ? !a_before_b : a_before_b) {
              tk_logit[a] = vb;
              tk_logit[b] = va;
              const float pa = tk_prob[a];
              tk_prob[a] = tk_prob[b];
              tk_prob[b] = pa;
              tk_idx[a] = ib;
              tk_idx[b] = ia;
            }
          }
          __syncthreads();
        }
      }

      if (lid == 0) {
        float acc = 0.0f;
        for (int r = 0; r < k; ++r) {
          acc += tk_prob[r];
          tk_cum[r] = acc;
        }
      }
      __syncthreads();
    }
  }

  // 5 & 6. Draw pass 0 (normal) and optional pass 1 (high-temp RAS fallback).
  for (int pass = 0; pass < 2; ++pass) {
    const float cur_temp = (pass == 0) ? temperature : high_temp;
    const float cur_top_p = (pass == 0) ? top_p : high_top_p;
    const float cur_u = (pass == 0) ? u_normal : u_high;

    int drawn_tok = -1;
    if (cur_temp <= 1e-6f) {
      drawn_tok = static_cast<int>(top1_idx);
    } else {
      // 5a. Fish top_p filter (`rank == 0 || cum[rank] <= cur_top_p`).
      bool kept[N_READS];
      if (cur_top_p >= 1.0f || sum_topk_p <= cur_top_p) {
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          kept[i] = in_topk[i];
        }
      } else if (cur_top_p <= 0.0f) {
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          kept[i] = (static_cast<unsigned int>(first + i) == top1_idx);
        }
      } else if (k <= 256) {
        if (lid == 0) {
          int last_kept = 0;
          for (int r = 1; r < k; ++r) {
            if (tk_cum[r] <= cur_top_p) {
              last_kept = r;
            } else {
              break;
            }
          }
          cut_logit[0] = tk_logit[last_kept];
          cut_idx[0] = tk_idx[last_kept];
        }
        __syncthreads();
        const float cl = cut_logit[0];
        const unsigned int ci = cut_idx[0];
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          const unsigned int j = static_cast<unsigned int>(first + i);
          kept[i] = in_topk[i] &&
              (raw_ld[i] > cl || (raw_ld[i] == cl && j <= ci));
        }
      } else {
        // k > 256: exact 8-pass 4-bit radix search ordered by raw logit key
        // while accumulating positive raw_p mass within top_k.
        unsigned int lkeys[N_READS];
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          lkeys[i] = (in_topk[i] && raw_p[i] > 0.0f)
              ? fish_float_to_ordered_u32(raw_ld[i])
              : 0u;
        }
        unsigned int prefix = 0u;
        unsigned int mask = 0u;
        float total_above = 0.0f;
        for (int shift = 28; shift >= 0; shift -= 4) {
          for (int b = 0; b < 16; ++b) {
            float bsum = 0.0f;
#pragma unroll
            for (int i = 0; i < N_READS; ++i) {
              if (in_topk[i] && raw_p[i] > 0.0f &&
                  (lkeys[i] & mask) == prefix &&
                  static_cast<int>((lkeys[i] >> shift) & 0xfu) == b) {
                bsum += raw_p[i];
              }
            }
            bsum = fish_warp_sum_f32(bsum);
            if (lane == 0u) {
              sg_mass[warp * 16u + static_cast<unsigned int>(b)] = bsum;
            }
          }
          __syncthreads();
          if (warp == 0u) {
            if (lane < 16u) {
              float total_b = 0.0f;
              for (int s = 0; s < num_warps; ++s) {
                total_b += sg_mass[static_cast<unsigned int>(s) * 16u + lane];
              }
              bucket_totals[lane] = total_b;
            }
            __syncwarp(0xffffffffu);
            if (lane == 0u) {
              float acc = total_above;
              unsigned int chosen = 0u;
              float chosen_above = total_above;
              for (int b = 15; b >= 0; --b) {
                const float bm = bucket_totals[b];
                if (bm > 0.0f) {
                  chosen = static_cast<unsigned int>(b);
                  chosen_above = acc;
                  if (acc + bm > cur_top_p) {
                    break;
                  }
                  acc += bm;
                }
              }
              pick[0] = chosen;
              pick_above[0] = chosen_above;
            }
          }
          __syncthreads();
          prefix |= pick[0] << shift;
          mask |= 0xfu << shift;
          total_above = pick_above[0];
        }

        unsigned int eq_cnt = 0u;
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          if (in_topk[i] && raw_p[i] > 0.0f && lkeys[i] == prefix) {
            eq_cnt++;
          }
        }
        const unsigned int eq_lane_inc =
            fish_warp_prefix_inclusive_sum_u32(eq_cnt, lane);
        const unsigned int eq_lane_excl = eq_lane_inc - eq_cnt;
        const unsigned int eq_sg_tot = __shfl_sync(0xffffffffu, eq_lane_inc, 31);
        if (lane == 0u) {
          local_u32[warp] = eq_sg_tot;
        }
        __syncthreads();
        if (warp == 0u) {
          const unsigned int v = (lane < static_cast<unsigned int>(num_warps))
              ? local_u32[lane]
              : 0u;
          local_u32_b[lane] = fish_warp_prefix_exclusive_sum_u32(v, lane);
        }
        __syncthreads();
        unsigned int eq_pos = local_u32_b[warp] + eq_lane_excl;
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          const unsigned int j = static_cast<unsigned int>(first + i);
          if (!in_topk[i]) {
            kept[i] = false;
          } else if (raw_p[i] > 0.0f && lkeys[i] > prefix) {
            kept[i] = true;
          } else if (raw_p[i] > 0.0f && lkeys[i] == prefix) {
            const float c =
                total_above + static_cast<float>(eq_pos + 1u) * raw_p[i];
            kept[i] = (j == top1_idx) || (c <= cur_top_p);
            eq_pos++;
          } else {
            kept[i] = (j == top1_idx);
          }
        }
      }
)cuda"
R"cuda(
      // 5b. Scale kept raw logits by max(cur_temp, 1e-5) and softmax.
      const float eff_temp = (cur_temp > 1e-5f) ? cur_temp : 1e-5f;
      const bool unit_temp = (eff_temp == 1.0f);
      float scaled[N_READS];
      float smax = FISH_NEG_INF;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        if (kept[i]) {
          const float sv = unit_temp ? raw_ld[i] : (raw_ld[i] / eff_temp);
          scaled[i] = sv;
          smax = (smax < sv) ? sv : smax;
        } else {
          scaled[i] = FISH_NEG_INF;
        }
      }
      smax = fish_warp_max_f32(smax);
      if (lane == 0u) {
        local_max[warp] = smax;
      }
      __syncthreads();
      if (warp == 0u) {
        const float v = (lane < static_cast<unsigned int>(num_warps))
            ? local_max[lane]
            : FISH_NEG_INF;
        const float top = fish_warp_max_f32(v);
        if (lane == 0u) {
          tg_max[0] = top;
        }
      }
      __syncthreads();
      const float max_s = tg_max[0];

      float probs[N_READS];
      float t_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        if (kept[i]) {
          const float ex = expf(scaled[i] - max_s);
          probs[i] = ex;
          t_sum += ex;
        } else {
          probs[i] = 0.0f;
        }
      }
      const float sg_sum = fish_warp_sum_f32(t_sum);
      if (lane == 0u) {
        local_sum[warp] = sg_sum;
      }
      __syncthreads();
      if (warp == 0u) {
        const float v = (lane < static_cast<unsigned int>(num_warps))
            ? local_sum[lane]
            : 0.0f;
        const float tot = fish_warp_sum_f32(v);
        if (lane == 0u) {
          tg_sum[0] = tot;
        }
      }
      __syncthreads();
      const float total_s = tg_sum[0];
      if (!isfinite(total_s) || total_s <= 0.0f) {
        if (lid == 0) {
          token[0] = -1;
        }
        return;
      }
      const float inv_s = 1.0f / total_s;
      float thread_p_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        if (kept[i]) {
          const float pv = probs[i] * inv_s;
          probs[i] = (isfinite(pv) && pv > 0.0f) ? pv : 0.0f;
          thread_p_sum += probs[i];
        } else {
          probs[i] = 0.0f;
        }
      }

      // 5c. Vocab-order inclusive prefix sum + inverse-CDF draw with cur_u.
      const float thread_p_inc =
          fish_warp_prefix_inclusive_sum_f32(thread_p_sum, lane);
      const float prev_p_inc = __shfl_up_sync(0xffffffffu, thread_p_inc, 1);
      const float lane_p_excl = (lane == 0u) ? 0.0f : prev_p_inc;
      const float sg_p_tot = __shfl_sync(0xffffffffu, thread_p_inc, 31);
      if (lane == 0u) {
        local_sum[warp] = sg_p_tot;
      }
      __syncthreads();
      if (warp == 0u) {
        const float v = (lane < static_cast<unsigned int>(num_warps))
            ? local_sum[lane]
            : 0.0f;
        local_max[lane] = fish_warp_prefix_exclusive_sum_f32(v, lane);
      }
      __syncthreads();

      float running = local_max[warp] + lane_p_excl;
      unsigned int first_hit = 0xffffffffu;
      unsigned int last_pos = 0u;
      bool has_pos = false;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        const unsigned int j = static_cast<unsigned int>(first + i);
        const float pv = probs[i];
        if (j < static_cast<unsigned int>(V) && pv > 0.0f) {
          running += pv;
          last_pos = j;
          has_pos = true;
          if (running > cur_u && first_hit == 0xffffffffu) {
            first_hit = j;
          }
        }
      }
      const unsigned int sg_hit = fish_warp_min_u32(first_hit);
      const unsigned int sg_last =
          fish_warp_max_u32(has_pos ? (last_pos + 1u) : 0u);
      if (lane == 0u) {
        local_u32[warp] = sg_hit;
        local_u32_b[warp] = sg_last;
      }
      __syncthreads();
      if (warp == 0u) {
        const bool live = lane < static_cast<unsigned int>(num_warps);
        const unsigned int h = live ? local_u32[lane] : 0xffffffffu;
        const unsigned int lp = live ? local_u32_b[lane] : 0u;
        const unsigned int best_h = fish_warp_min_u32(h);
        const unsigned int best_lp = fish_warp_max_u32(lp);
        if (lane == 0u) {
          if (best_h < static_cast<unsigned int>(V)) {
            out_tok[0] = static_cast<int>(best_h);
          } else if (best_lp > 0u) {
            out_tok[0] = static_cast<int>(best_lp - 1u);
          } else {
            out_tok[0] = -1;
          }
        }
      }
      __syncthreads();
      drawn_tok = out_tok[0];
    }

    if (pass == 0) {
      if (!USE_RAS || drawn_tok < 0 || drawn_tok == eos_index) {
        if (lid == 0) {
          token[0] = drawn_tok;
        }
        return;
      }
      if constexpr (USE_RAS) {
        if (lid == 0) {
          unsigned int hit = 0u;
          for (int w = 0; w < ras_len; ++w) {
            if (ras_window[w] == drawn_tok) {
              hit = 1u;
              break;
            }
          }
          ras_hit[0] = hit;
        }
        __syncthreads();
        if (ras_hit[0] == 0u) {
          if (lid == 0) {
            token[0] = drawn_tok;
          }
          return;
        }
      }
    } else {
      if (lid == 0) {
        token[0] = drawn_tok;
      }
      return;
    }
  }
}
)cuda"
