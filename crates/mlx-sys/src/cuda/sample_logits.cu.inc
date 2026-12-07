// Single-block CUDA NVRTC sampler for [1, V] logits (1 <= V <= 4096):
//   1. Loads logits into F32 registers.
//   2. Masks control tokens when valid_vocab > 0 (keeps j < valid_vocab || j == eos_id).
//   3. Applies repetition penalty via a 128-word shared bitset loaded from history
//      when HAS_HISTORY && rep_penalty != 1.0f && hist_len > 0.
//   4. Greedy argmax fast path when temperature <= 1e-6f (lowest index on ties).
//   5. Temperature scaling, exact 4-pass 8-bit radix top-k (0 < top_k < V),
//      softmax, exact 8-pass 4-bit radix top-p nucleus filter (0 < top_p < 1)
//      with renormalization, and Threefry2x32 Gumbel-max draw (bit-identical
//      to sample_logits_full.metal.inc).
//
// Split into raw-string chunks well under 16 KB for MSVC C2026.

R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define SAMPLE_FLT_MAX 3.40282346638528859812e+38f
#define SAMPLE_NEG_INF (__uint_as_float(0xff800000u))

template <typename T>
__device__ __forceinline__ float sample_to_f32(T v);

template <>
__device__ __forceinline__ float sample_to_f32<nv_bfloat16>(nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float sample_to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float sample_to_f32<float>(float v) {
  return v;
}

__device__ __forceinline__ float sample_warp_max_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float sample_warp_sum_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ unsigned int sample_warp_min_u32(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned int other = __shfl_xor_sync(0xffffffffu, v, offset);
    if (other < v) {
      v = other;
    }
  }
  return v;
}

__device__ __forceinline__ unsigned int sample_warp_prefix_inclusive_sum_u32(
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
)cuda"
R"cuda(
template <typename T, bool HAS_HISTORY>
__global__ __launch_bounds__(1024, 1) void mlx_sample_logits_cuda_kernel(
    const T* __restrict__ logits,
    const unsigned int* __restrict__ key,
    const int* __restrict__ history,
    int hist_len,
    int V,
    int eos_id,
    int valid_vocab,
    float temperature,
    int top_k,
    float top_p,
    float rep_penalty,
    int* __restrict__ token) {
  constexpr int N_READS = 4;
  constexpr int WARP_SIZE = 32;
  const int lid = static_cast<int>(threadIdx.x);
  const int tg = static_cast<int>(blockDim.x);
  const int num_warps = tg >> 5;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const int first = lid * N_READS;
  const unsigned int half_v = static_cast<unsigned int>((V + 1) / 2);

  __shared__ unsigned int seen[128];
  __shared__ unsigned int hist[256];
  __shared__ float sg_mass[32 * 16];
  __shared__ float bucket_totals[16];
  __shared__ unsigned int pick[2];
  __shared__ float pick_above[1];
  __shared__ float local_max[WARP_SIZE];
  __shared__ float local_normalizer[WARP_SIZE];
  __shared__ float local_best[WARP_SIZE];
  __shared__ unsigned int local_index[WARP_SIZE];

  // 1 & 2. Load logits into F32 registers and mask control codes.
  float ld[N_READS];
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const int j = first + i;
    if (j < V) {
      if (valid_vocab > 0 && j >= valid_vocab && j != eos_id) {
        ld[i] = SAMPLE_NEG_INF;
      } else {
        ld[i] = sample_to_f32<T>(logits[j]);
      }
    } else {
      ld[i] = SAMPLE_NEG_INF;
    }
  }

  // 3. Repetition penalty via 128-word shared bitset.
  if constexpr (HAS_HISTORY) {
    if (rep_penalty != 1.0f && hist_len > 0) {
      for (int w = lid; w < 128; w += tg) {
        seen[w] = 0u;
      }
      __syncthreads();
      for (int idx = lid; idx < hist_len; idx += tg) {
        const int tok = history[idx];
        if (tok >= 0 && tok < V) {
          atomicOr(&seen[tok >> 5], 1u << (tok & 31));
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        const int j = first + i;
        if (j < V) {
          const unsigned int word = seen[j >> 5];
          if ((word & (1u << (j & 31))) != 0u) {
            const float v = ld[i];
            ld[i] = (v < 0.0f) ? (v * rep_penalty) : (v / rep_penalty);
          }
        }
      }
    }
  }

  // 4. Greedy argmax fast path (lowest index on ties).
  if (temperature <= 1e-6f) {
    float best = SAMPLE_NEG_INF;
    unsigned int best_index = 0xffffffffu;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      const unsigned int j = static_cast<unsigned int>(first + i);
      if (j < static_cast<unsigned int>(V)) {
        const float v = ld[i];
        if (v > best || (v == best && j < best_index)) {
          best = v;
          best_index = j;
        }
      }
    }
    const float warp_best = sample_warp_max_f32(best);
    const unsigned int warp_index =
        sample_warp_min_u32((best == warp_best) ? best_index : 0xffffffffu);
    if (lane == 0u) {
      local_best[warp] = warp_best;
      local_index[warp] = warp_index;
    }
    __syncthreads();
    if (warp == 0u) {
      const bool live = lane < static_cast<unsigned int>(num_warps);
      const float value = live ? local_best[lane] : SAMPLE_NEG_INF;
      const unsigned int index = live ? local_index[lane] : 0xffffffffu;
      const float top = sample_warp_max_f32(value);
      const unsigned int winner =
          sample_warp_min_u32((value == top) ? index : 0xffffffffu);
      if (lane == 0u) {
        token[0] = (winner == 0xffffffffu) ? 0 : static_cast<int>(winner);
      }
    }
    return;
  }

  // 5a. Divide by temperature.
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    if (first + i < V) {
      ld[i] = ld[i] / temperature;
    }
  }

  // 5b. Exact 4-pass 8-bit radix top-k select.
  if (top_k > 0 && top_k < V) {
    unsigned int keys[N_READS];
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      const unsigned int bits = __float_as_uint(ld[i]);
      keys[i] = isnan(ld[i]) ? 0xffffffffu
          : ((bits & 0x80000000u) ? ~bits : (bits | 0x80000000u));
    }
    unsigned int prefix = 0u;
    unsigned int mask = 0u;
    unsigned int remaining = static_cast<unsigned int>(top_k);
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
            sample_warp_prefix_inclusive_sum_u32(sum, lane);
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
    const float kth = __uint_as_float(
        (prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix);
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      ld[i] = (ld[i] >= kth) ? ld[i] : SAMPLE_NEG_INF;
    }
  }
)cuda"
R"cuda(
  // 5c. Softmax.
  if (warp == 0u) {
    local_max[lane] = SAMPLE_NEG_INF;
    local_normalizer[lane] = 0.0f;
  }
  __syncthreads();
  float maxval = -SAMPLE_FLT_MAX;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    maxval = (maxval < ld[i]) ? ld[i] : maxval;
  }
  maxval = sample_warp_max_f32(maxval);
  if (lane == 0u) {
    local_max[warp] = maxval;
  }
  __syncthreads();
  if (warp == 0u) {
    maxval = sample_warp_max_f32(local_max[lane]);
    if (lane == 0u) {
      local_max[0] = maxval;
    }
  }
  __syncthreads();
  maxval = local_max[0];
  float normalizer = 0.0f;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const float exp_x = expf(ld[i] - maxval);
    ld[i] = exp_x;
    normalizer += exp_x;
  }
  normalizer = sample_warp_sum_f32(normalizer);
  if (lane == 0u) {
    local_normalizer[warp] = normalizer;
  }
  __syncthreads();
  if (warp == 0u) {
    normalizer = sample_warp_sum_f32(local_normalizer[lane]);
    if (lane == 0u) {
      local_normalizer[0] = normalizer;
    }
  }
  __syncthreads();
  const float sum_exp = local_normalizer[0];
  if (!isfinite(sum_exp) || sum_exp <= 0.0f) {
    if (lid == 0) {
      token[0] = -1;
    }
    return;
  }
  normalizer = 1.0f / sum_exp;

  float probs[N_READS];
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const float pv = (first + i < V) ? (ld[i] * normalizer) : 0.0f;
    probs[i] = (isfinite(pv) && pv > 0.0f) ? pv : 0.0f;
  }

  // 5d. Exact 8-pass 4-bit radix top-p nucleus filter with renormalization.
  if (top_p > 0.0f && top_p < 1.0f) {
    unsigned int pkeys[N_READS];
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      pkeys[i] = (probs[i] > 0.0f) ? __float_as_uint(probs[i]) : 0u;
    }
    unsigned int prefix = 0u;
    unsigned int mask = 0u;
    float total_above = 0.0f;
    for (int shift = 28; shift >= 0; shift -= 4) {
      for (int b = 0; b < 16; ++b) {
        float bsum = 0.0f;
#pragma unroll
        for (int i = 0; i < N_READS; ++i) {
          if (probs[i] > 0.0f && (pkeys[i] & mask) == prefix &&
              static_cast<int>((pkeys[i] >> shift) & 0xfu) == b) {
            bsum += probs[i];
          }
        }
        bsum = sample_warp_sum_f32(bsum);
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
              if (acc + bm >= top_p) {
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

    const float tau = __uint_as_float(prefix);
    const float cutoff = tau - 1e-10f;
    float kept_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      if (probs[i] >= cutoff && probs[i] > 0.0f) {
        kept_sum += probs[i];
      } else {
        probs[i] = 0.0f;
      }
    }
    kept_sum = sample_warp_sum_f32(kept_sum);
    if (warp == 0u) {
      local_normalizer[lane] = 0.0f;
    }
    __syncthreads();
    if (lane == 0u) {
      local_normalizer[warp] = kept_sum;
    }
    __syncthreads();
    if (warp == 0u) {
      kept_sum = sample_warp_sum_f32(local_normalizer[lane]);
      if (lane == 0u) {
        local_normalizer[0] = kept_sum;
      }
    }
    __syncthreads();
    const float total_kept = local_normalizer[0];
    if (!isfinite(total_kept) || total_kept <= 0.0f) {
      if (lid == 0) {
        token[0] = -1;
      }
      return;
    }
    const float inv_kept = 1.0f / total_kept;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      probs[i] *= inv_kept;
    }
  }

  // 5e. Threefry2x32 Gumbel-max categorical draw.
  const unsigned int k0 = key[0];
  const unsigned int k1 = key[1];
  const unsigned int ks[3] = {k0, k1, k0 ^ k1 ^ 0x1BD11BDAu};
  const unsigned int rotations[2][4] = {{13u, 15u, 26u, 6u}, {17u, 29u, 16u, 24u}};
  const float below_one = __uint_as_float(0x3f7fffffu);
  const float smallest = __uint_as_float(0x00800000u);
  float best = SAMPLE_NEG_INF;
  unsigned int best_index = 0u;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const unsigned int j = static_cast<unsigned int>(first + i);
    if (j < static_cast<unsigned int>(V)) {
      const float p = probs[i];
      const float logit =
          (isfinite(p) && p > 0.0f) ? logf(p) : SAMPLE_NEG_INF;
      const bool low = j < half_v;
      unsigned int vx = low ? j : (j - half_v);
      unsigned int vy =
          low ? ((((V & 1) != 0) && (j == half_v - 1u)) ? 0u : (j + half_v))
              : j;
      vx += ks[0];
      vy += ks[1];
#pragma unroll
      for (int r = 0; r < 5; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const unsigned int rot = rotations[r & 1][s];
          vx += vy;
          vy = (vy << rot) | (vy >> (32u - rot));
          vy ^= vx;
        }
        vx += ks[(r + 1) % 3];
        vy += ks[(r + 2) % 3] + static_cast<unsigned int>(r) + 1u;
      }
      float u = static_cast<float>(low ? vx : vy) / 4294967296.0f;
      u = (u < below_one) ? u : below_one;
      u = (u > smallest) ? u : smallest;
      const float score = -logf(-logf(u)) + logit;
      if (score > best) {
        best = score;
        best_index = j;
      }
    }
  }
  const float warp_best = sample_warp_max_f32(best);
  const unsigned int warp_index =
      sample_warp_min_u32((best == warp_best) ? best_index : 0xffffffffu);
  if (lane == 0u) {
    local_best[warp] = warp_best;
    local_index[warp] = warp_index;
  }
  __syncthreads();
  if (warp == 0u) {
    const bool live = lane < static_cast<unsigned int>(num_warps);
    const float value = live ? local_best[lane] : SAMPLE_NEG_INF;
    const unsigned int index = live ? local_index[lane] : 0xffffffffu;
    const float top = sample_warp_max_f32(value);
    const unsigned int winner =
        sample_warp_min_u32((value == top) ? index : 0xffffffffu);
    if (lane == 0u) {
      token[0] = (top > SAMPLE_NEG_INF) ? static_cast<int>(winner) : -1;
    }
  }
}
)cuda"
