// Zero-materialization IEEE F32 causal & sliding-window FlashAttention CUDA
// kernel (`D = 64` or `D = 128`, arbitrary GQA `Hq % Hkv == 0`, bottom-right
// causal alignment, optional sliding window `window_size > 0` or full causal
// `window_size == -1`).
//
// Layout:
//   - Grid:  dim3((Tq + 3) / 4, Hq, B)
//   - Block: dim3(128, 1, 1)  (4 warps = BLOCK_Q = 4 query rows per block)
//   - Each warp holds its Q row (pre-scaled) and running accumulator in
//     registers (D/32 floats/lane) and uses lane-distributed tile-max online
//     softmax over shared-memory K/V tiles (BLOCK_KV = 32 for D=64, 16 for
//     D=128; 16 KB total shared memory, zero bank conflicts).
//   - Supports non-contiguous Q/K/V directly via (sb, sh, st) strides whenever
//     strides(3) == 1 (zero copy for sliced KV caches and transposed Q views).
//   - Writes output in [B, Tq, Hq, D] BTHD physical memory order (logical
//     shape [B, Hq, Tq, D] with transposed strides) so downstream
//     transpose(0, 2, 1, 3) + reshape([B, Tq, Hq * D]) is zero-copy.
//
// Kept well under 16 KB per raw-string chunk for MSVC C2026.

R"cuda(
#define SDPA_F32_NEG_INF (__uint_as_float(0xff800000u))

__device__ __forceinline__ float sdpa_f32_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float sdpa_f32_warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

template <int D>
__global__ __launch_bounds__(128) void mlx_sdpa_f32_windowed_cuda_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int Hq,
    int gqa,
    int Tq,
    int Tkv,
    long long q_sb,
    long long q_sh,
    long long q_st,
    long long k_sb,
    long long k_sh,
    long long k_st,
    long long v_sb,
    long long v_sh,
    long long v_st,
    float scale,
    int window_size) {
  static_assert(D == 64 || D == 128, "D must be 64 or 128");
  constexpr int BLOCK_Q = 4;
  constexpr int BLOCK_KV = (D == 64) ? 32 : 16;
  constexpr int ROWS_PER_WARP = BLOCK_KV / BLOCK_Q;
  constexpr int ELEMS = D / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int qi_first = static_cast<int>(blockIdx.x) * BLOCK_Q;
  if (qi_first >= Tq) {
    return;
  }
  const int qi_last =
      (qi_first + BLOCK_Q - 1 < Tq) ? (qi_first + BLOCK_Q - 1) : (Tq - 1);

  const int hq = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int hkv = (gqa == 1) ? hq : (hq / gqa);

  const float* q_head =
      q + static_cast<long long>(b) * q_sb + static_cast<long long>(hq) * q_sh;
  const float* k_head =
      k + static_cast<long long>(b) * k_sb + static_cast<long long>(hkv) * k_sh;
  const float* v_head =
      v + static_cast<long long>(b) * v_sb + static_cast<long long>(hkv) * v_sh;

  // Bottom-right causal alignment: query row qi attends up to q_pos = (Tkv - Tq) + qi.
  const int causal_offset = Tkv - Tq;
  const int q_pos_first = causal_offset + qi_first;
  const int q_pos_last = causal_offset + qi_last;
  const int kv_min = (window_size > 0 && q_pos_first >= window_size)
      ? (q_pos_first - window_size + 1)
      : 0;
  const int kv_max = q_pos_last + 1;

  const int qi = qi_first + warp;
  const bool valid_q = (qi < Tq);
  const int q_pos = causal_offset + qi;
  const int win_lo = (window_size > 0 && q_pos >= window_size)
      ? (q_pos - window_size + 1)
      : 0;

  // Load this warp's query row (pre-scaled) into registers.
  float q_reg[ELEMS];
  float acc[ELEMS];
  if (valid_q) {
    const float* q_row = q_head + static_cast<long long>(qi) * q_st;
#pragma unroll
    for (int r = 0; r < ELEMS; ++r) {
      q_reg[r] = q_row[lane + r * 32] * scale;
      acc[r] = 0.0f;
    }
  } else {
#pragma unroll
    for (int r = 0; r < ELEMS; ++r) {
      q_reg[r] = 0.0f;
      acc[r] = 0.0f;
    }
  }

  float m_i = SDPA_F32_NEG_INF;
  float l_i = 0.0f;

  __shared__ float s_K[BLOCK_KV][D];
  __shared__ float s_V[BLOCK_KV][D];

  for (int kv_base = kv_min; kv_base < kv_max; kv_base += BLOCK_KV) {
    const int rem = kv_max - kv_base;
    const int tile_len = (rem < BLOCK_KV) ? rem : BLOCK_KV;

    // All 4 warps cooperatively load the K/V tile into shared memory.
    if (tile_len == BLOCK_KV) {
#pragma unroll
      for (int step = 0; step < ROWS_PER_WARP; ++step) {
        const int r_tile = warp + step * BLOCK_Q;
        const long long k_off = static_cast<long long>(kv_base + r_tile) * k_st;
        const long long v_off = static_cast<long long>(kv_base + r_tile) * v_st;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
          const int col = lane + e * 32;
          s_K[r_tile][col] = k_head[k_off + col];
          s_V[r_tile][col] = v_head[v_off + col];
        }
      }
    } else {
#pragma unroll
      for (int step = 0; step < ROWS_PER_WARP; ++step) {
        const int r_tile = warp + step * BLOCK_Q;
        if (r_tile < tile_len) {
          const long long k_off =
              static_cast<long long>(kv_base + r_tile) * k_st;
          const long long v_off =
              static_cast<long long>(kv_base + r_tile) * v_st;
#pragma unroll
          for (int e = 0; e < ELEMS; ++e) {
            const int col = lane + e * 32;
            s_K[r_tile][col] = k_head[k_off + col];
            s_V[r_tile][col] = v_head[v_off + col];
          }
        }
      }
    }

    __syncthreads();

    if (valid_q) {
      int k_lo = win_lo - kv_base;
      if (k_lo < 0) {
        k_lo = 0;
      }
      int k_hi = q_pos - kv_base + 1;
      if (k_hi > tile_len) {
        k_hi = tile_len;
      }

      if (k_lo < k_hi) {
        // Compute Q @ K^T scores for [k_lo, k_hi); lane `k_off` stores score `k_off`.
        float my_score = SDPA_F32_NEG_INF;
        int k_off = k_lo;
        for (; k_off + 3 < k_hi; k_off += 4) {
          float d0 = 0.0f;
          float d1 = 0.0f;
          float d2 = 0.0f;
          float d3 = 0.0f;
#pragma unroll
          for (int r = 0; r < ELEMS; ++r) {
            const float qr = q_reg[r];
            const int col = lane + r * 32;
            d0 = fmaf(qr, s_K[k_off + 0][col], d0);
            d1 = fmaf(qr, s_K[k_off + 1][col], d1);
            d2 = fmaf(qr, s_K[k_off + 2][col], d2);
            d3 = fmaf(qr, s_K[k_off + 3][col], d3);
          }
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, offset);
            d1 += __shfl_xor_sync(0xffffffffu, d1, offset);
            d2 += __shfl_xor_sync(0xffffffffu, d2, offset);
            d3 += __shfl_xor_sync(0xffffffffu, d3, offset);
          }
          if (lane == k_off + 0) my_score = d0;
          if (lane == k_off + 1) my_score = d1;
          if (lane == k_off + 2) my_score = d2;
          if (lane == k_off + 3) my_score = d3;
        }
        for (; k_off < k_hi; ++k_off) {
          float d0 = 0.0f;
#pragma unroll
          for (int r = 0; r < ELEMS; ++r) {
            d0 = fmaf(q_reg[r], s_K[k_off][lane + r * 32], d0);
          }
          d0 = sdpa_f32_warp_sum(d0);
          if (lane == k_off) my_score = d0;
        }

        // Tile-max online softmax update across the 32 warp lanes.
        const float tile_max = sdpa_f32_warp_max(my_score);
        if (tile_max != SDPA_F32_NEG_INF) {
          float m_new = m_i;
          float alpha = 1.0f;
          if (m_i == SDPA_F32_NEG_INF) {
            m_new = tile_max;
            alpha = 0.0f;
          } else if (tile_max > m_i) {
            m_new = tile_max;
            alpha = expf(m_i - m_new);
          }

          const bool in_range = (lane >= k_lo && lane < k_hi);
          const float my_p = (in_range && my_score != SDPA_F32_NEG_INF)
              ? expf(my_score - m_new)
              : 0.0f;
          const float tile_l = sdpa_f32_warp_sum(my_p);

          l_i = fmaf(l_i, alpha, tile_l);
          if (alpha != 1.0f) {
#pragma unroll
            for (int r = 0; r < ELEMS; ++r) {
              acc[r] *= alpha;
            }
          }

          int v_off = k_lo;
          for (; v_off + 3 < k_hi; v_off += 4) {
            const float p0 = __shfl_sync(0xffffffffu, my_p, v_off + 0);
            const float p1 = __shfl_sync(0xffffffffu, my_p, v_off + 1);
            const float p2 = __shfl_sync(0xffffffffu, my_p, v_off + 2);
            const float p3 = __shfl_sync(0xffffffffu, my_p, v_off + 3);
#pragma unroll
            for (int r = 0; r < ELEMS; ++r) {
              const int col = lane + r * 32;
              float a = acc[r];
              a = fmaf(p0, s_V[v_off + 0][col], a);
              a = fmaf(p1, s_V[v_off + 1][col], a);
              a = fmaf(p2, s_V[v_off + 2][col], a);
              a = fmaf(p3, s_V[v_off + 3][col], a);
              acc[r] = a;
            }
          }
          for (; v_off < k_hi; ++v_off) {
            const float pk = __shfl_sync(0xffffffffu, my_p, v_off);
#pragma unroll
            for (int r = 0; r < ELEMS; ++r) {
              acc[r] = fmaf(pk, s_V[v_off][lane + r * 32], acc[r]);
            }
          }

          m_i = m_new;
        }
      }
    }

    if (kv_base + BLOCK_KV < kv_max) {
      __syncthreads();
    }
  }

  if (valid_q) {
    const float inv_l = (l_i > 0.0f && isfinite(l_i)) ? (1.0f / l_i) : 0.0f;
    float* out_row = out +
        ((static_cast<long long>(b) * Tq + static_cast<long long>(qi)) *
             static_cast<long long>(Hq) +
         static_cast<long long>(hq)) *
            D;
#pragma unroll
    for (int r = 0; r < ELEMS; ++r) {
      out_row[lane + r * 32] = acc[r] * inv_l;
    }
  }
}
)cuda"
