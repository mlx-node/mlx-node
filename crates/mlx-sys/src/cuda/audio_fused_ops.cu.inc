R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename T>
__device__ __forceinline__ float audio_to_f32(T v);
template <>
__device__ __forceinline__ float audio_to_f32<nv_bfloat16>(nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float audio_to_f32<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float audio_to_f32<float>(float v) {
  return v;
}

template <typename T>
__device__ __forceinline__ T audio_from_f32(float v);
template <>
__device__ __forceinline__ nv_bfloat16 audio_from_f32<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half audio_from_f32<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ float audio_from_f32<float>(float v) {
  return v;
}

__device__ __forceinline__ float audio_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Fused SnakeBeta activation family (float32, bfloat16, float16).
// Formula: y = T(xf + (sinf(xf * af)^2) * ibf)
// 2D grid (ceil(channels / block_x), rows_grid, 1), block (block_x, block_y, 1).
// Channel parameters (alpha, inv_beta, optional bias) are hoisted in registers
// outside the row loop; adjacent threads access contiguous channels.
template <typename T, typename P>
__global__ __launch_bounds__(256) void mlx_node_snake_beta_cuda(
    const T* __restrict__ x,
    const P* __restrict__ alpha,
    const P* __restrict__ inv_beta,
    T* __restrict__ y,
    int channels,
    unsigned int rows) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int ch = static_cast<unsigned int>(channels);
  if (c >= ch) {
    return;
  }
  const unsigned int row_stride = gridDim.y * blockDim.y;
  const float af = audio_to_f32<P>(alpha[c]);
  const float ibf = audio_to_f32<P>(inv_beta[c]);
  const unsigned long long ch_ul = static_cast<unsigned long long>(ch);
  for (unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; r < rows;
       r += row_stride) {
    const unsigned long long idx =
        static_cast<unsigned long long>(r) * ch_ul +
        static_cast<unsigned long long>(c);
    const float xf = audio_to_f32<T>(x[idx]);
    const float s = sinf(xf * af);
    y[idx] = audio_from_f32<T>(xf + (s * s) * ibf);
  }
}

template <typename T, typename P>
__global__ __launch_bounds__(256) void mlx_node_bias_snake_beta_cuda(
    const T* __restrict__ x,
    const T* __restrict__ bias,
    const P* __restrict__ alpha,
    const P* __restrict__ inv_beta,
    T* __restrict__ y,
    int channels,
    unsigned int rows) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int ch = static_cast<unsigned int>(channels);
  if (c >= ch) {
    return;
  }
  const unsigned int row_stride = gridDim.y * blockDim.y;
  const float bf = audio_to_f32<T>(bias[c]);
  const float af = audio_to_f32<P>(alpha[c]);
  const float ibf = audio_to_f32<P>(inv_beta[c]);
  const unsigned long long ch_ul = static_cast<unsigned long long>(ch);
  for (unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; r < rows;
       r += row_stride) {
    const unsigned long long idx =
        static_cast<unsigned long long>(r) * ch_ul +
        static_cast<unsigned long long>(c);
    const float z =
        audio_to_f32<T>(audio_from_f32<T>(audio_to_f32<T>(x[idx]) + bf));
    const float s = sinf(z * af);
    y[idx] = audio_from_f32<T>(z + (s * s) * ibf);
  }
}

template <typename T, typename P, bool HAS_BIAS>
__global__ __launch_bounds__(256) void mlx_node_add_bias_residual_snake_beta_cuda(
    const T* __restrict__ x,
    const T* __restrict__ bias,
    const T* __restrict__ residual,
    const P* __restrict__ alpha,
    const P* __restrict__ inv_beta,
    T* __restrict__ h_out,
    T* __restrict__ y_out,
    int channels,
    unsigned int rows) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int ch = static_cast<unsigned int>(channels);
  if (c >= ch) {
    return;
  }
  const unsigned int row_stride = gridDim.y * blockDim.y;
  float bf = 0.0f;
  if constexpr (HAS_BIAS) {
    bf = audio_to_f32<T>(bias[c]);
  }
  const float af = audio_to_f32<P>(alpha[c]);
  const float ibf = audio_to_f32<P>(inv_beta[c]);
  const unsigned long long ch_ul = static_cast<unsigned long long>(ch);
  for (unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; r < rows;
       r += row_stride) {
    const unsigned long long idx =
        static_cast<unsigned long long>(r) * ch_ul +
        static_cast<unsigned long long>(c);
    float hf = audio_to_f32<T>(x[idx]);
    if constexpr (HAS_BIAS) {
      hf = audio_to_f32<T>(audio_from_f32<T>(hf + bf));
    }
    const T ht = audio_from_f32<T>(hf + audio_to_f32<T>(residual[idx]));
    h_out[idx] = ht;
    const float z = audio_to_f32<T>(ht);
    const float s = sinf(z * af);
    y_out[idx] = audio_from_f32<T>(z + (s * s) * ibf);
  }
}

// Fused causal im2col + streaming history update for dense CausalConv1d.
// 3D grid (ceil(C / block_x), rows_grid, B), block (block_x, block_y, 1).
// Handles N < H, N == H, and N > H in a single kernel launch.
template <typename T, bool HAS_HISTORY>
__global__ __launch_bounds__(256) void mlx_node_causal_im2col_cuda(
    const T* __restrict__ input,
    const T* __restrict__ history,
    T* __restrict__ out_columns,
    T* __restrict__ out_next_history,
    int B,
    int N,
    int C,
    int K,
    int DIL,
    int H) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int uC = static_cast<unsigned int>(C);
  const unsigned int b = blockIdx.z;
  const unsigned int uB = static_cast<unsigned int>(B);
  if (c >= uC || b >= uB) {
    return;
  }

  const unsigned int uN = static_cast<unsigned int>(N);
  const unsigned int uK = static_cast<unsigned int>(K);
  const unsigned int uD = static_cast<unsigned int>(DIL);
  const unsigned int uH = static_cast<unsigned int>(H);
  const unsigned int row_stride = gridDim.y * blockDim.y;
  const unsigned long long uC_ul = static_cast<unsigned long long>(uC);
  const unsigned long long uKC_ul = static_cast<unsigned long long>(uK) * uC_ul;

  const unsigned long long b_in_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uN) * uC_ul +
      static_cast<unsigned long long>(c);
  const unsigned long long b_hist_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uH) * uC_ul +
      static_cast<unsigned long long>(c);
  const unsigned long long b_col_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uN) * uKC_ul +
      static_cast<unsigned long long>(c);
  const T zero_val = audio_from_f32<T>(0.0f);

  for (unsigned int t = blockIdx.y * blockDim.y + threadIdx.y; t < uN;
       t += row_stride) {
    const unsigned long long col_row =
        b_col_base + static_cast<unsigned long long>(t) * uKC_ul;
    for (unsigned int tap = 0u; tap < uK; ++tap) {
      const unsigned int row = t + tap * uD;
      T val;
      if (row < uH) {
        if constexpr (HAS_HISTORY) {
          val = history[b_hist_base +
                        static_cast<unsigned long long>(row) * uC_ul];
        } else {
          val = zero_val;
        }
      } else {
        val = input[b_in_base +
                    static_cast<unsigned long long>(row - uH) * uC_ul];
      }
      out_columns[col_row + static_cast<unsigned long long>(tap) * uC_ul] = val;
    }
  }

  for (unsigned int h = blockIdx.y * blockDim.y + threadIdx.y; h < uH;
       h += row_stride) {
    const unsigned int src_row = uN + h;
    T val;
    if (src_row < uH) {
      if constexpr (HAS_HISTORY) {
        val = history[b_hist_base +
                      static_cast<unsigned long long>(src_row) * uC_ul];
      } else {
        val = zero_val;
      }
    } else {
      val = input[b_in_base +
                  static_cast<unsigned long long>(src_row - uH) * uC_ul];
    }
    out_next_history[b_hist_base +
                     static_cast<unsigned long long>(h) * uC_ul] = val;
  }
}

// Vectorized float4 fast path for CausalConv1d im2col + streaming history update
// (float32 inputs with C % 4 == 0 and 16-byte aligned pointers; C4 = C >> 2).
// 3D grid (ceil(C4 / block_x), rows_grid, B), block (block_x, block_y, 1).
// Handles N < H, N == H, and N > H in a single kernel launch.
template <bool HAS_HISTORY>
__global__ __launch_bounds__(256) void mlx_node_causal_im2col_f4_cuda(
    const float4* __restrict__ input,
    const float4* __restrict__ history,
    float4* __restrict__ out_columns,
    float4* __restrict__ out_next_history,
    int B,
    int N,
    int C4,
    int K,
    int DIL,
    int H) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int uC = static_cast<unsigned int>(C4);
  const unsigned int b = blockIdx.z;
  const unsigned int uB = static_cast<unsigned int>(B);
  if (c >= uC || b >= uB) {
    return;
  }

  const unsigned int uN = static_cast<unsigned int>(N);
  const unsigned int uK = static_cast<unsigned int>(K);
  const unsigned int uD = static_cast<unsigned int>(DIL);
  const unsigned int uH = static_cast<unsigned int>(H);
  const unsigned int row_stride = gridDim.y * blockDim.y;
  const unsigned long long uC_ul = static_cast<unsigned long long>(uC);
  const unsigned long long uKC_ul = static_cast<unsigned long long>(uK) * uC_ul;

  const unsigned long long b_in_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uN) * uC_ul +
      static_cast<unsigned long long>(c);
  const unsigned long long b_hist_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uH) * uC_ul +
      static_cast<unsigned long long>(c);
  const unsigned long long b_col_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uN) * uKC_ul +
      static_cast<unsigned long long>(c);
  const float4 zero_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  for (unsigned int t = blockIdx.y * blockDim.y + threadIdx.y; t < uN;
       t += row_stride) {
    const unsigned long long col_row =
        b_col_base + static_cast<unsigned long long>(t) * uKC_ul;
    for (unsigned int tap = 0u; tap < uK; ++tap) {
      const unsigned int row = t + tap * uD;
      float4 val;
      if (row < uH) {
        if constexpr (HAS_HISTORY) {
          val = history[b_hist_base +
                        static_cast<unsigned long long>(row) * uC_ul];
        } else {
          val = zero_val;
        }
      } else {
        val = input[b_in_base +
                    static_cast<unsigned long long>(row - uH) * uC_ul];
      }
      out_columns[col_row + static_cast<unsigned long long>(tap) * uC_ul] = val;
    }
  }

  for (unsigned int h = blockIdx.y * blockDim.y + threadIdx.y; h < uH;
       h += row_stride) {
    const unsigned int src_row = uN + h;
    float4 val;
    if (src_row < uH) {
      if constexpr (HAS_HISTORY) {
        val = history[b_hist_base +
                      static_cast<unsigned long long>(src_row) * uC_ul];
      } else {
        val = zero_val;
      }
    } else {
      val = input[b_in_base +
                  static_cast<unsigned long long>(src_row - uH) * uC_ul];
    }
    out_next_history[b_hist_base +
                     static_cast<unsigned long long>(h) * uC_ul] = val;
  }
}
)cuda"
R"cuda(
// Fused overlap-add + streaming tail carry + bias for CausalTransposeConv1d
// with kernel == 2 * stride.
// 3D grid (ceil(O / block_x), ceil(S / block_y), f_grid), block (bx, by, bz).
template <typename T, bool HAS_TAIL, bool HAS_BIAS, bool BATCH1>
__global__ __launch_bounds__(256) void mlx_node_causal_transpose_overlap_add_cuda(
    const T* __restrict__ y,
    const T* __restrict__ tail,
    const T* __restrict__ bias,
    T* __restrict__ out_emit,
    T* __restrict__ out_tail,
    int B,
    int F,
    int S,
    int O) {
  const unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
  const unsigned int uO = static_cast<unsigned int>(O);
  const unsigned int uS = static_cast<unsigned int>(S);
  if (o >= uO || j >= uS) {
    return;
  }

  const unsigned int b_end = BATCH1 ? 1u : static_cast<unsigned int>(B);
  const unsigned int uF = static_cast<unsigned int>(F);
  const unsigned int f_stride = gridDim.z * blockDim.z;
  const unsigned long long SO =
      static_cast<unsigned long long>(uS) * static_cast<unsigned long long>(uO);
  const unsigned long long jo =
      static_cast<unsigned long long>(j) * static_cast<unsigned long long>(uO) +
      static_cast<unsigned long long>(o);
  float b_val = 0.0f;
  if constexpr (HAS_BIAS) {
    b_val = audio_to_f32<T>(bias[o]);
  }

  for (unsigned int b = 0u; b < b_end; ++b) {
    const unsigned long long b_f =
        BATCH1 ? 0ull
               : static_cast<unsigned long long>(b) *
                     static_cast<unsigned long long>(uF);
    const unsigned long long b_so =
        BATCH1 ? jo : static_cast<unsigned long long>(b) * SO + jo;
    for (unsigned int t = blockIdx.z * blockDim.z + threadIdx.z; t < uF;
         t += f_stride) {
      const unsigned long long bf = b_f + static_cast<unsigned long long>(t);
      const unsigned long long y0_idx = (bf * 2ull) * SO + jo;
      float val = audio_to_f32<T>(y[y0_idx]);
      if (t == 0u) {
        if constexpr (HAS_TAIL) {
          val += audio_to_f32<T>(tail[b_so]);
        }
      } else {
        const unsigned long long y1_prev_idx =
            ((bf - 1ull) * 2ull + 1ull) * SO + jo;
        val += audio_to_f32<T>(y[y1_prev_idx]);
      }
      if constexpr (HAS_BIAS) {
        val = audio_to_f32<T>(audio_from_f32<T>(val)) + b_val;
      }
      out_emit[bf * SO + jo] = audio_from_f32<T>(val);
      if (t + 1u == uF) {
        const unsigned long long y1_last_idx = (bf * 2ull + 1ull) * SO + jo;
        out_tail[b_so] = y[y1_last_idx];
      }
    }
  }
}

// Fused residual-add (+ optional bias) + LayerNorm:
//   with_bias = HAS_BIAS ? T(float(x) + float(bias[c])) : x
//   h = T(float(with_bias) + float(res))
//   normed = HAS_LN_BIAS
//       ? T(float(w[c]) * float(T((float(h) - mean) * rsqrtf(var + eps))) + float(ln_bias[c]))
//       : T(float(w[c]) * float(T((float(h) - mean) * rsqrtf(var + eps))))
// Contract: axis <= 4096, rows >= 1, N_READS = 4, lsize = ceil(ceil(axis / 4) / 32) * 32 <= 1024.
// Grid: (rows, 1, 1), block: (lsize, 1, 1).
template <typename T, bool HAS_BIAS, bool HAS_LN_BIAS>
__global__ __launch_bounds__(1024) void mlx_node_add_bias_layernorm_cuda(
    const T* __restrict__ x,
    const T* __restrict__ bias,
    const T* __restrict__ res,
    const T* __restrict__ w,
    const T* __restrict__ ln_bias,
    T* __restrict__ h_out,
    T* __restrict__ normed,
    float eps,
    int rows,
    int axis) {
  constexpr int N_READS = 4;
  constexpr int WARP_SIZE = 32;
  const unsigned int row = blockIdx.x;
  if (row >= static_cast<unsigned int>(rows)) {
    return;
  }
  const unsigned int lid = threadIdx.x;
  const unsigned int lane = lid & 31u;
  const unsigned int warp = lid >> 5u;
  const unsigned int num_warps = blockDim.x >> 5u;

  __shared__ float local_scalar;
  __shared__ float sums[WARP_SIZE];

  const unsigned long long base =
      static_cast<unsigned long long>(row) *
      static_cast<unsigned long long>(axis);
  const unsigned int first = lid * N_READS;
  const unsigned int u_axis = static_cast<unsigned int>(axis);
  float ld[N_READS];
  float sum_acc = 0.0f;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const unsigned int c = first + static_cast<unsigned int>(i);
    if (c < u_axis) {
      float hf = audio_to_f32<T>(x[base + c]);
      if constexpr (HAS_BIAS) {
        hf = audio_to_f32<T>(audio_from_f32<T>(hf + audio_to_f32<T>(bias[c])));
      }
      const T ht = audio_from_f32<T>(hf + audio_to_f32<T>(res[base + c]));
      h_out[base + c] = ht;
      const float hv = audio_to_f32<T>(ht);
      ld[i] = hv;
      sum_acc += hv;
    } else {
      ld[i] = 0.0f;
    }
  }

  sum_acc = audio_warp_sum(sum_acc);
  if (lane == 0u) {
    sums[warp] = sum_acc;
  }
  __syncthreads();
  if (warp == 0u) {
    float total = lane < num_warps ? sums[lane] : 0.0f;
    total = audio_warp_sum(total);
    if (lane == 0u) {
      local_scalar = total / static_cast<float>(axis);
    }
  }
  __syncthreads();
  const float mean = local_scalar;

  float var_acc = 0.0f;
#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const unsigned int c = first + static_cast<unsigned int>(i);
    if (c < u_axis) {
      const float d = ld[i] - mean;
      ld[i] = d;
      var_acc += d * d;
    }
  }

  var_acc = audio_warp_sum(var_acc);
  if (lane == 0u) {
    sums[warp] = var_acc;
  }
  __syncthreads();
  if (warp == 0u) {
    float total_var = lane < num_warps ? sums[lane] : 0.0f;
    total_var = audio_warp_sum(total_var);
    if (lane == 0u) {
      local_scalar = rsqrtf(total_var / static_cast<float>(axis) + eps);
    }
  }
  __syncthreads();
  const float inv = local_scalar;

#pragma unroll
  for (int i = 0; i < N_READS; ++i) {
    const unsigned int c = first + static_cast<unsigned int>(i);
    if (c < u_axis) {
      const T norm_t = audio_from_f32<T>(ld[i] * inv);
      if constexpr (HAS_LN_BIAS) {
        normed[base + c] = audio_from_f32<T>(
            audio_to_f32<T>(w[c]) * audio_to_f32<T>(norm_t) +
            audio_to_f32<T>(ln_bias[c]));
      } else {
        normed[base + c] = audio_from_f32<T>(
            audio_to_f32<T>(w[c]) * audio_to_f32<T>(norm_t));
      }
    }
  }
}
)cuda"
