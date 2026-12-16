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

template <typename T, typename P, bool HAS_BIAS, bool WRITE_H_OUT>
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
    if constexpr (WRITE_H_OUT) {
      h_out[idx] = ht;
    }
    const float z = audio_to_f32<T>(ht);
    const float s = sinf(z * af);
    y_out[idx] = audio_from_f32<T>(z + (s * s) * ibf);
  }
}

// Vectorized float4 fast path for SnakeBeta (+ optional bias) activation.
// Preconditions: float32 inputs/outputs/params, C % 4 == 0, all active pointers
// 16-byte aligned; channels4 = C >> 2.
// 2D grid (ceil(channels4 / block_x), rows_grid, 1), block (block_x, block_y, 1).
template <bool HAS_BIAS>
__global__ __launch_bounds__(256) void mlx_node_snake_beta_f4_cuda(
    const float4* __restrict__ x,
    const float4* __restrict__ bias,
    const float4* __restrict__ alpha,
    const float4* __restrict__ inv_beta,
    float4* __restrict__ y,
    int channels4,
    unsigned int rows) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int ch4 = static_cast<unsigned int>(channels4);
  if (c >= ch4) {
    return;
  }
  const unsigned int row_stride = gridDim.y * blockDim.y;
  float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (HAS_BIAS) {
    bv = bias[c];
  }
  const float4 av = alpha[c];
  const float4 ibv = inv_beta[c];
  const unsigned long long ch4_ul = static_cast<unsigned long long>(ch4);
  for (unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; r < rows;
       r += row_stride) {
    const unsigned long long idx =
        static_cast<unsigned long long>(r) * ch4_ul +
        static_cast<unsigned long long>(c);
    const float4 xv = x[idx];
    float4 zv;
    if constexpr (HAS_BIAS) {
      zv.x = xv.x + bv.x;
      zv.y = xv.y + bv.y;
      zv.z = xv.z + bv.z;
      zv.w = xv.w + bv.w;
    } else {
      zv = xv;
    }
    const float sx = sinf(zv.x * av.x);
    const float sy = sinf(zv.y * av.y);
    const float sz = sinf(zv.z * av.z);
    const float sw = sinf(zv.w * av.w);
    float4 yv;
    yv.x = zv.x + (sx * sx) * ibv.x;
    yv.y = zv.y + (sy * sy) * ibv.y;
    yv.z = zv.z + (sz * sz) * ibv.z;
    yv.w = zv.w + (sw * sw) * ibv.w;
    y[idx] = yv;
  }
}

// Vectorized float4 fast path for AddBiasResidualSnakeBeta.
// Preconditions: float32 inputs/outputs/params, C % 4 == 0, all active pointers
// 16-byte aligned; channels4 = C >> 2.
// 2D grid (ceil(channels4 / block_x), rows_grid, 1), block (block_x, block_y, 1).
template <bool HAS_BIAS, bool WRITE_H_OUT>
__global__ __launch_bounds__(256) void mlx_node_add_bias_residual_snake_beta_f4_cuda(
    const float4* __restrict__ x,
    const float4* __restrict__ bias,
    const float4* __restrict__ residual,
    const float4* __restrict__ alpha,
    const float4* __restrict__ inv_beta,
    float4* __restrict__ h_out,
    float4* __restrict__ y_out,
    int channels4,
    unsigned int rows) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int ch4 = static_cast<unsigned int>(channels4);
  if (c >= ch4) {
    return;
  }
  const unsigned int row_stride = gridDim.y * blockDim.y;
  float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (HAS_BIAS) {
    bv = bias[c];
  }
  const float4 av = alpha[c];
  const float4 ibv = inv_beta[c];
  const unsigned long long ch4_ul = static_cast<unsigned long long>(ch4);
  for (unsigned int r = blockIdx.y * blockDim.y + threadIdx.y; r < rows;
       r += row_stride) {
    const unsigned long long idx =
        static_cast<unsigned long long>(r) * ch4_ul +
        static_cast<unsigned long long>(c);
    const float4 xv = x[idx];
    const float4 rv = residual[idx];
    float4 hv;
    if constexpr (HAS_BIAS) {
      hv.x = (xv.x + bv.x) + rv.x;
      hv.y = (xv.y + bv.y) + rv.y;
      hv.z = (xv.z + bv.z) + rv.z;
      hv.w = (xv.w + bv.w) + rv.w;
    } else {
      hv.x = xv.x + rv.x;
      hv.y = xv.y + rv.y;
      hv.z = xv.z + rv.z;
      hv.w = xv.w + rv.w;
    }
    if constexpr (WRITE_H_OUT) {
      h_out[idx] = hv;
    }
    const float sx = sinf(hv.x * av.x);
    const float sy = sinf(hv.y * av.y);
    const float sz = sinf(hv.z * av.z);
    const float sw = sinf(hv.w * av.w);
    float4 yv;
    yv.x = hv.x + (sx * sx) * ibv.x;
    yv.y = hv.y + (sy * sy) * ibv.y;
    yv.z = hv.z + (sz * sz) * ibv.z;
    yv.w = hv.w + (sw * sw) * ibv.w;
    y_out[idx] = yv;
  }
}
)cuda"
R"cuda(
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

// Vectorized float4 fast path for CausalTransposeOverlapAdd (kernel == 2 * stride).
// Preconditions: float32 inputs/outputs, O % 4 == 0, all active pointers 16-byte aligned;
// O4 = O >> 2.
// 3D grid (ceil(O4 / block_x), ceil(S / block_y), f_grid), block (bx, by, bz).
template <bool HAS_TAIL, bool HAS_BIAS, bool BATCH1>
__global__ __launch_bounds__(256) void mlx_node_causal_transpose_overlap_add_f4_cuda(
    const float4* __restrict__ y,
    const float4* __restrict__ tail,
    const float4* __restrict__ bias,
    float4* __restrict__ out_emit,
    float4* __restrict__ out_tail,
    int B,
    int F,
    int S,
    int O4) {
  const unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
  const unsigned int uO = static_cast<unsigned int>(O4);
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
  float4 b_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (HAS_BIAS) {
    b_val = bias[o];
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
      float4 val = y[y0_idx];
      if (t == 0u) {
        if constexpr (HAS_TAIL) {
          const float4 tv = tail[b_so];
          val.x += tv.x;
          val.y += tv.y;
          val.z += tv.z;
          val.w += tv.w;
        }
      } else {
        const unsigned long long y1_prev_idx =
            ((bf - 1ull) * 2ull + 1ull) * SO + jo;
        const float4 pv = y[y1_prev_idx];
        val.x += pv.x;
        val.y += pv.y;
        val.z += pv.z;
        val.w += pv.w;
      }
      if constexpr (HAS_BIAS) {
        val.x += b_val.x;
        val.y += b_val.y;
        val.z += b_val.z;
        val.w += b_val.w;
      }
      out_emit[bf * SO + jo] = val;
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
R"cuda(
// Vectorized uint4 (8 x BF16/FP16) fast path for FusedAddBiasLayerNorm.
// Preconditions: sizeof(T) == 2, axis <= 4096, axis % 8 == 0, all pointers 16-byte aligned.
// Grid: (rows, 1, 1), block: (ceil(nvec / 32) * 32, 1, 1) <= 512.
template <typename T, bool HAS_BIAS, bool HAS_LN_BIAS>
__global__ __launch_bounds__(512) void mlx_node_add_bias_layernorm_vec8_cuda(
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

  const unsigned int nvec = static_cast<unsigned int>(axis) >> 3u;
  const unsigned long long row_vec_base =
      static_cast<unsigned long long>(row) * static_cast<unsigned long long>(nvec);

  float ld[8];
  float sum_acc = 0.0f;
  if (lid < nvec) {
    const uint4 xv = reinterpret_cast<const uint4*>(x)[row_vec_base + lid];
    const uint4 rv = reinterpret_cast<const uint4*>(res)[row_vec_base + lid];
    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HAS_BIAS) {
      bv = reinterpret_cast<const uint4*>(bias)[lid];
    }
    uint4 hv_pack;
    const T* xe = reinterpret_cast<const T*>(&xv);
    const T* re = reinterpret_cast<const T*>(&rv);
    const T* be = reinterpret_cast<const T*>(&bv);
    T* he = reinterpret_cast<T*>(&hv_pack);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float hf = audio_to_f32<T>(xe[j]);
      if constexpr (HAS_BIAS) {
        hf = audio_to_f32<T>(audio_from_f32<T>(hf + audio_to_f32<T>(be[j])));
      }
      const T ht = audio_from_f32<T>(hf + audio_to_f32<T>(re[j]));
      he[j] = ht;
      const float hv = audio_to_f32<T>(ht);
      ld[j] = hv;
      sum_acc += hv;
    }
    reinterpret_cast<uint4*>(h_out)[row_vec_base + lid] = hv_pack;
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
  if (lid < nvec) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float d = ld[j] - mean;
      ld[j] = d;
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

  if (lid < nvec) {
    const uint4 wv = reinterpret_cast<const uint4*>(w)[lid];
    uint4 lbv = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HAS_LN_BIAS) {
      lbv = reinterpret_cast<const uint4*>(ln_bias)[lid];
    }
    uint4 nv_pack;
    const T* we = reinterpret_cast<const T*>(&wv);
    const T* lbe = reinterpret_cast<const T*>(&lbv);
    T* ne = reinterpret_cast<T*>(&nv_pack);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T norm_t = audio_from_f32<T>(ld[j] * inv);
      if constexpr (HAS_LN_BIAS) {
        ne[j] = audio_from_f32<T>(
            audio_to_f32<T>(we[j]) * audio_to_f32<T>(norm_t) +
            audio_to_f32<T>(lbe[j]));
      } else {
        ne[j] = audio_from_f32<T>(
            audio_to_f32<T>(we[j]) * audio_to_f32<T>(norm_t));
      }
    }
    reinterpret_cast<uint4*>(normed)[row_vec_base + lid] = nv_pack;
  }
}

// Vectorized float4 fast path for FusedAddBiasLayerNorm (float32).
// Preconditions: axis <= 4096, axis % 4 == 0, all pointers 16-byte aligned.
// Grid: (rows, 1, 1), block: (ceil(nvec / 32) * 32, 1, 1) <= 1024.
template <bool HAS_BIAS, bool HAS_LN_BIAS>
__global__ __launch_bounds__(1024) void mlx_node_add_bias_layernorm_f4_cuda(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    const float* __restrict__ w,
    const float* __restrict__ ln_bias,
    float* __restrict__ h_out,
    float* __restrict__ normed,
    float eps,
    int rows,
    int axis) {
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

  const unsigned int nvec = static_cast<unsigned int>(axis) >> 2u;
  const unsigned long long row_vec_base =
      static_cast<unsigned long long>(row) * static_cast<unsigned long long>(nvec);

  float ld[4];
  float sum_acc = 0.0f;
  if (lid < nvec) {
    const float4 xv = reinterpret_cast<const float4*>(x)[row_vec_base + lid];
    const float4 rv = reinterpret_cast<const float4*>(res)[row_vec_base + lid];
    float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (HAS_BIAS) {
      bv = reinterpret_cast<const float4*>(bias)[lid];
    }
    float4 hv_pack;
    if constexpr (HAS_BIAS) {
      hv_pack.x = (xv.x + bv.x) + rv.x;
      hv_pack.y = (xv.y + bv.y) + rv.y;
      hv_pack.z = (xv.z + bv.z) + rv.z;
      hv_pack.w = (xv.w + bv.w) + rv.w;
    } else {
      hv_pack.x = xv.x + rv.x;
      hv_pack.y = xv.y + rv.y;
      hv_pack.z = xv.z + rv.z;
      hv_pack.w = xv.w + rv.w;
    }
    reinterpret_cast<float4*>(h_out)[row_vec_base + lid] = hv_pack;
    ld[0] = hv_pack.x;
    ld[1] = hv_pack.y;
    ld[2] = hv_pack.z;
    ld[3] = hv_pack.w;
    sum_acc = (ld[0] + ld[1]) + (ld[2] + ld[3]);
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
  if (lid < nvec) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d = ld[j] - mean;
      ld[j] = d;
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

  if (lid < nvec) {
    const float4 wv = reinterpret_cast<const float4*>(w)[lid];
    float4 lbv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (HAS_LN_BIAS) {
      lbv = reinterpret_cast<const float4*>(ln_bias)[lid];
    }
    float4 nv_pack;
    if constexpr (HAS_LN_BIAS) {
      nv_pack.x = wv.x * (ld[0] * inv) + lbv.x;
      nv_pack.y = wv.y * (ld[1] * inv) + lbv.y;
      nv_pack.z = wv.z * (ld[2] * inv) + lbv.z;
      nv_pack.w = wv.w * (ld[3] * inv) + lbv.w;
    } else {
      nv_pack.x = wv.x * (ld[0] * inv);
      nv_pack.y = wv.y * (ld[1] * inv);
      nv_pack.z = wv.z * (ld[2] * inv);
      nv_pack.w = wv.w * (ld[3] * inv);
    }
    reinterpret_cast<float4*>(normed)[row_vec_base + lid] = nv_pack;
  }
}
)cuda"
R"cuda(
// Fused CausalTransposeOverlapAdd + SnakeBeta for DAC DecoderBlock::up.step + residuals[0].snake1.
// Computes emit_t = T(y0 + prev + bias), optionally writes raw emit_t (for residual stream),
// writes snake(emit_t) directly from registers, and writes raw pre-Snake next_tail.
// 3D grid (ceil(O / block_x), ceil(S / block_y), f_grid), block (bx, by, bz).
template <
    typename T,
    typename P,
    bool HAS_TAIL,
    bool HAS_BIAS,
    bool WRITE_RAW_EMIT,
    bool BATCH1>
__global__ __launch_bounds__(256) void mlx_node_causal_transpose_overlap_add_snake_cuda(
    const T* __restrict__ y,
    const T* __restrict__ tail,
    const T* __restrict__ bias,
    const P* __restrict__ alpha,
    const P* __restrict__ inv_alpha,
    T* __restrict__ out_emit,
    T* __restrict__ out_snake,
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
  const float a_val = audio_to_f32<P>(alpha[o]);
  const float ib_val = audio_to_f32<P>(inv_alpha[o]);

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
      const T emit_t = audio_from_f32<T>(val);
      if constexpr (WRITE_RAW_EMIT) {
        out_emit[bf * SO + jo] = emit_t;
      }
      const float z = audio_to_f32<T>(emit_t);
      const float s = sinf(z * a_val);
      out_snake[bf * SO + jo] = audio_from_f32<T>(z + (s * s) * ib_val);
      if (t + 1u == uF) {
        const unsigned long long y1_last_idx = (bf * 2ull + 1ull) * SO + jo;
        out_tail[b_so] = y[y1_last_idx];
      }
    }
  }
}

// Vectorized float4 fast path for CausalTransposeOverlapAdd + SnakeBeta.
// Preconditions: float32 inputs/outputs/params, O % 4 == 0, all active pointers
// 16-byte aligned; O4 = O >> 2.
// 3D grid (ceil(O4 / block_x), ceil(S / block_y), f_grid), block (bx, by, bz).
template <bool HAS_TAIL, bool HAS_BIAS, bool WRITE_RAW_EMIT, bool BATCH1>
__global__ __launch_bounds__(256) void mlx_node_causal_transpose_overlap_add_snake_f4_cuda(
    const float4* __restrict__ y,
    const float4* __restrict__ tail,
    const float4* __restrict__ bias,
    const float4* __restrict__ alpha,
    const float4* __restrict__ inv_alpha,
    float4* __restrict__ out_emit,
    float4* __restrict__ out_snake,
    float4* __restrict__ out_tail,
    int B,
    int F,
    int S,
    int O4) {
  const unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int j = blockIdx.y * blockDim.y + threadIdx.y;
  const unsigned int uO = static_cast<unsigned int>(O4);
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
  float4 b_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (HAS_BIAS) {
    b_val = bias[o];
  }
  const float4 a_val = alpha[o];
  const float4 ib_val = inv_alpha[o];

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
      float4 val = y[y0_idx];
      if (t == 0u) {
        if constexpr (HAS_TAIL) {
          const float4 tv = tail[b_so];
          val.x += tv.x;
          val.y += tv.y;
          val.z += tv.z;
          val.w += tv.w;
        }
      } else {
        const unsigned long long y1_prev_idx =
            ((bf - 1ull) * 2ull + 1ull) * SO + jo;
        const float4 pv = y[y1_prev_idx];
        val.x += pv.x;
        val.y += pv.y;
        val.z += pv.z;
        val.w += pv.w;
      }
      if constexpr (HAS_BIAS) {
        val.x += b_val.x;
        val.y += b_val.y;
        val.z += b_val.z;
        val.w += b_val.w;
      }
      if constexpr (WRITE_RAW_EMIT) {
        out_emit[bf * SO + jo] = val;
      }
      const float sx = sinf(val.x * a_val.x);
      const float sy = sinf(val.y * a_val.y);
      const float sz = sinf(val.z * a_val.z);
      const float sw = sinf(val.w * a_val.w);
      float4 sv;
      sv.x = val.x + (sx * sx) * ib_val.x;
      sv.y = val.y + (sy * sy) * ib_val.y;
      sv.z = val.z + (sz * sz) * ib_val.z;
      sv.w = val.w + (sw * sw) * ib_val.w;
      out_snake[bf * SO + jo] = sv;
      if (t + 1u == uF) {
        const unsigned long long y1_last_idx = (bf * 2ull + 1ull) * SO + jo;
        out_tail[b_so] = y[y1_last_idx];
      }
    }
  }
}
)cuda"
R"cuda(
// Fused streaming CausalDepthwiseConv1d (groups == C, dilation == 1, 2 <= K <= 16)
// + optional bias + next_history update in one single CUDA launch.
// Inputs:
//   x:       [B, T, C]
//   history: [B, K-1, C] (optional when HAS_HISTORY == false)
//   weight:  [C, K] (same flat layout as [C, K, 1])
//   bias:    [C] (optional when HAS_BIAS == false)
// Outputs:
//   out:              [B, T, C]
//   out_next_history: [B, K-1, C]
// Grid: (ceil(C / block_x), min(T + 1, 65535), B), block: (block_x, 1, 1).
// Threads with blockIdx.y < T compute out[b, t, c]; the unique slice
// blockIdx.y == (T % gridDim.y) writes next_history[b, 0..K-2, c].
template <typename T, bool HAS_HISTORY, bool HAS_BIAS, int K_CONST>
__global__ __launch_bounds__(256) void mlx_node_causal_depthwise_conv1d_cuda(
    const T* __restrict__ x,
    const T* __restrict__ history,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    T* __restrict__ out_next_history,
    int B,
    int T_len,
    int C,
    int K) {
  const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int uC = static_cast<unsigned int>(C);
  const unsigned int b = blockIdx.z;
  const unsigned int uB = static_cast<unsigned int>(B);
  if (c >= uC || b >= uB) {
    return;
  }

  const unsigned int uT = static_cast<unsigned int>(T_len);
  const unsigned int uK =
      (K_CONST > 0) ? static_cast<unsigned int>(K_CONST) : static_cast<unsigned int>(K);
  const unsigned int uH = uK - 1u;
  const unsigned long long uC_ul = static_cast<unsigned long long>(uC);
  const unsigned long long b_x_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uT) * uC_ul +
      static_cast<unsigned long long>(c);
  const unsigned long long b_h_base =
      static_cast<unsigned long long>(b) *
          static_cast<unsigned long long>(uH) * uC_ul +
      static_cast<unsigned long long>(c);
  const unsigned long long w_base =
      static_cast<unsigned long long>(c) * static_cast<unsigned long long>(uK);

  if (blockIdx.y < uT) {
    float b_val = 0.0f;
    if constexpr (HAS_BIAS) {
      b_val = audio_to_f32<T>(bias[c]);
    }
    for (unsigned int t = blockIdx.y; t < uT; t += gridDim.y) {
      float acc = 0.0f;
      if constexpr (K_CONST > 0) {
#pragma unroll
        for (int j = 0; j < K_CONST; ++j) {
          const unsigned int pos = t + static_cast<unsigned int>(j);
          float v = 0.0f;
          if (pos < uH) {
            if constexpr (HAS_HISTORY) {
              v = audio_to_f32<T>(
                  history[b_h_base + static_cast<unsigned long long>(pos) * uC_ul]);
            }
          } else {
            v = audio_to_f32<T>(
                x[b_x_base + static_cast<unsigned long long>(pos - uH) * uC_ul]);
          }
          acc += audio_to_f32<T>(weight[w_base + static_cast<unsigned int>(j)]) * v;
        }
      } else {
        for (unsigned int j = 0u; j < uK; ++j) {
          const unsigned int pos = t + j;
          float v = 0.0f;
          if (pos < uH) {
            if constexpr (HAS_HISTORY) {
              v = audio_to_f32<T>(
                  history[b_h_base + static_cast<unsigned long long>(pos) * uC_ul]);
            }
          } else {
            v = audio_to_f32<T>(
                x[b_x_base + static_cast<unsigned long long>(pos - uH) * uC_ul]);
          }
          acc += audio_to_f32<T>(weight[w_base + j]) * v;
        }
      }
      if constexpr (HAS_BIAS) {
        acc = audio_to_f32<T>(audio_from_f32<T>(acc)) + b_val;
      }
      out[b_x_base + static_cast<unsigned long long>(t) * uC_ul] =
          audio_from_f32<T>(acc);
    }
  }

  if (blockIdx.y == (uT % gridDim.y)) {
    const T zero_val = audio_from_f32<T>(0.0f);
    if constexpr (K_CONST > 0) {
#pragma unroll
      for (int h = 0; h < K_CONST - 1; ++h) {
        const unsigned int src_pos = uT + static_cast<unsigned int>(h);
        T val;
        if (src_pos < uH) {
          if constexpr (HAS_HISTORY) {
            val = history[b_h_base + static_cast<unsigned long long>(src_pos) * uC_ul];
          } else {
            val = zero_val;
          }
        } else {
          val = x[b_x_base + static_cast<unsigned long long>(src_pos - uH) * uC_ul];
        }
        out_next_history[b_h_base + static_cast<unsigned long long>(h) * uC_ul] = val;
      }
    } else {
      for (unsigned int h = 0u; h < uH; ++h) {
        const unsigned int src_pos = uT + h;
        T val;
        if (src_pos < uH) {
          if constexpr (HAS_HISTORY) {
            val = history[b_h_base + static_cast<unsigned long long>(src_pos) * uC_ul];
          } else {
            val = zero_val;
          }
        } else {
          val = x[b_x_base + static_cast<unsigned long long>(src_pos - uH) * uC_ul];
        }
        out_next_history[b_h_base + static_cast<unsigned long long>(h) * uC_ul] = val;
      }
    }
  }
}
)cuda"
