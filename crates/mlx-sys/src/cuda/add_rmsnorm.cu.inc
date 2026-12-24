R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename T>
__device__ __forceinline__ float fused_to_f32(T v);
template <>
__device__ __forceinline__ float fused_to_f32<nv_bfloat16>(nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float fused_to_f32<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float fused_to_f32<float>(float v) {
  return v;
}

template <typename T>
__device__ __forceinline__ T fused_from_f32(float v);
template <>
__device__ __forceinline__ nv_bfloat16 fused_from_f32<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half fused_from_f32<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ float fused_from_f32<float>(float v) {
  return v;
}

__device__ __forceinline__ float fused_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Fused residual-add + RMSNorm (and standalone RMSNorm when HAS_RES == false):
//   HAS_RES == true:  h = T(float(x) + float(res)) -> written to h_out
//   HAS_RES == false: h = x (res and h_out are nullptr)
//   PRECISE_F32 == false:
//     normed = T(float(w_t) * float(T(float(h) * rsqrtf(mean_sq + eps))))
//     Matches MLX CUDA rms_norm.cu per-op rounding.
//   PRECISE_F32 == true:
//     w is float[axis]; normed = T((float(h) * rsqrtf(mean_sq + eps)) * w_f32)
//     No intermediate BF16/F16 rounding; bit-identical to
//     rms_norm(h.astype(f32), w_f32, eps).astype(T).
template <typename T, bool HAS_RES>
__device__ __forceinline__ uint4 fused_add_load_vec8(
    const uint4* __restrict__ xv,
    const uint4* __restrict__ rv,
    uint4* __restrict__ hv,
    int idx,
    float& sq) {
  const uint4 xa = xv[idx];
  uint4 ha;
  if constexpr (HAS_RES) {
    const uint4 ra = rv[idx];
    const T* x_e = reinterpret_cast<const T*>(&xa);
    const T* r_e = reinterpret_cast<const T*>(&ra);
    T* h_e = reinterpret_cast<T*>(&ha);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T hv_j =
          fused_from_f32<T>(fused_to_f32<T>(x_e[j]) + fused_to_f32<T>(r_e[j]));
      h_e[j] = hv_j;
      const float hf = fused_to_f32<T>(hv_j);
      sq += hf * hf;
    }
    hv[idx] = ha;
  } else {
    ha = xa;
    const T* h_e = reinterpret_cast<const T*>(&ha);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float hf = fused_to_f32<T>(h_e[j]);
      sq += hf * hf;
    }
  }
  return ha;
}

template <typename T, bool PRECISE_F32>
__device__ __forceinline__ void fused_norm_store_vec8(
    uint4 ha,
    const void* __restrict__ w_raw,
    uint4* __restrict__ nv,
    int idx,
    float inv) {
  uint4 na;
  const T* h_e = reinterpret_cast<const T*>(&ha);
  T* n_e = reinterpret_cast<T*>(&na);
  if constexpr (PRECISE_F32) {
    const float4* wv4 = reinterpret_cast<const float4*>(w_raw);
    const float4 w0 = wv4[idx * 2];
    const float4 w1 = wv4[idx * 2 + 1];
    n_e[0] = fused_from_f32<T>((fused_to_f32<T>(h_e[0]) * inv) * w0.x);
    n_e[1] = fused_from_f32<T>((fused_to_f32<T>(h_e[1]) * inv) * w0.y);
    n_e[2] = fused_from_f32<T>((fused_to_f32<T>(h_e[2]) * inv) * w0.z);
    n_e[3] = fused_from_f32<T>((fused_to_f32<T>(h_e[3]) * inv) * w0.w);
    n_e[4] = fused_from_f32<T>((fused_to_f32<T>(h_e[4]) * inv) * w1.x);
    n_e[5] = fused_from_f32<T>((fused_to_f32<T>(h_e[5]) * inv) * w1.y);
    n_e[6] = fused_from_f32<T>((fused_to_f32<T>(h_e[6]) * inv) * w1.z);
    n_e[7] = fused_from_f32<T>((fused_to_f32<T>(h_e[7]) * inv) * w1.w);
  } else {
    const uint4 wa = reinterpret_cast<const uint4*>(w_raw)[idx];
    const T* w_e = reinterpret_cast<const T*>(&wa);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T scaled = fused_from_f32<T>(fused_to_f32<T>(h_e[j]) * inv);
      n_e[j] = fused_from_f32<T>(fused_to_f32<T>(w_e[j]) * fused_to_f32<T>(scaled));
    }
  }
  nv[idx] = na;
}

template <typename T, int BLOCK_SIZE, bool PRECISE_F32, bool HAS_RES>
__global__ __launch_bounds__(BLOCK_SIZE) void mlx_fused_add_rmsnorm_cuda_kernel(
    const T* __restrict__ x,
    const T* __restrict__ res,
    const void* __restrict__ w_raw,
    const float* __restrict__ eps_ptr,
    float eps_val,
    T* __restrict__ h_out,
    T* __restrict__ normed_out,
    int rows, int axis) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t base = (size_t)row * (size_t)axis;
  const T* xr = x + base;
  const T* rr = HAS_RES ? (res + base) : nullptr;
  T* hr = HAS_RES ? (h_out + base) : nullptr;
  T* nr = normed_out + base;

  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  __shared__ float smem[NUM_WARPS];
  float sq = 0.0f;

  if constexpr (sizeof(T) == 2) {
    const bool vec8 =
        ((axis & 7) == 0) &&
        (((reinterpret_cast<unsigned long long>(xr) |
           (HAS_RES ? reinterpret_cast<unsigned long long>(rr) : 0ull) |
           reinterpret_cast<unsigned long long>(w_raw) |
           (HAS_RES ? reinterpret_cast<unsigned long long>(hr) : 0ull) |
           reinterpret_cast<unsigned long long>(nr)) & 15ull) == 0);

    if (vec8) {
      const int nvec = axis >> 3;
      const uint4* xv = reinterpret_cast<const uint4*>(xr);
      const uint4* rv = HAS_RES ? reinterpret_cast<const uint4*>(rr) : nullptr;
      uint4* hv = HAS_RES ? reinterpret_cast<uint4*>(hr) : nullptr;
      uint4 h0, h1;
      const bool use_reg2 = (nvec <= 2 * BLOCK_SIZE);
      if (use_reg2) {
        if (tid < nvec) {
          h0 = fused_add_load_vec8<T, HAS_RES>(xv, rv, hv, tid, sq);
        }
        if (tid + BLOCK_SIZE < nvec) {
          h1 = fused_add_load_vec8<T, HAS_RES>(xv, rv, hv, tid + BLOCK_SIZE, sq);
        }
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          (void)fused_add_load_vec8<T, HAS_RES>(xv, rv, hv, i, sq);
        }
      }

      sq = fused_warp_sum(sq);
      if (lane == 0) {
        smem[warp] = sq;
      }
      __syncthreads();
      float total = 0.0f;
      if (warp == 0) {
        total = lane < NUM_WARPS ? smem[lane] : 0.0f;
        total = fused_warp_sum(total);
        if (lane == 0) {
          const float eps = eps_ptr ? eps_ptr[0] : eps_val;
          smem[0] = rsqrtf(total / static_cast<float>(axis) + eps);
        }
      }
      __syncthreads();
      const float inv = smem[0];

      uint4* nv = reinterpret_cast<uint4*>(nr);
      if (use_reg2) {
        if (tid < nvec) {
          fused_norm_store_vec8<T, PRECISE_F32>(h0, w_raw, nv, tid, inv);
        }
        if (tid + BLOCK_SIZE < nvec) {
          fused_norm_store_vec8<T, PRECISE_F32>(
              h1, w_raw, nv, tid + BLOCK_SIZE, inv);
        }
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          uint4 ha;
          if constexpr (HAS_RES) {
            ha = hv[i];
          } else {
            ha = xv[i];
          }
          fused_norm_store_vec8<T, PRECISE_F32>(ha, w_raw, nv, i, inv);
        }
      }
      return;
    }
  }

  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    float hf;
    if constexpr (HAS_RES) {
      const T hv_i =
          fused_from_f32<T>(fused_to_f32<T>(xr[i]) + fused_to_f32<T>(rr[i]));
      hr[i] = hv_i;
      hf = fused_to_f32<T>(hv_i);
    } else {
      hf = fused_to_f32<T>(xr[i]);
    }
    sq += hf * hf;
  }

  sq = fused_warp_sum(sq);
  if (lane == 0) {
    smem[warp] = sq;
  }
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = lane < NUM_WARPS ? smem[lane] : 0.0f;
    total = fused_warp_sum(total);
    if (lane == 0) {
      const float eps = eps_ptr ? eps_ptr[0] : eps_val;
      smem[0] = rsqrtf(total / static_cast<float>(axis) + eps);
    }
  }
  __syncthreads();
  const float inv = smem[0];

  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    T hv_i;
    if constexpr (HAS_RES) {
      hv_i = hr[i];
    } else {
      hv_i = xr[i];
    }
    if constexpr (PRECISE_F32) {
      const float wf = reinterpret_cast<const float*>(w_raw)[i];
      nr[i] = fused_from_f32<T>((fused_to_f32<T>(hv_i) * inv) * wf);
    } else {
      const T scaled = fused_from_f32<T>(fused_to_f32<T>(hv_i) * inv);
      const T wt = reinterpret_cast<const T*>(w_raw)[i];
      nr[i] = fused_from_f32<T>(fused_to_f32<T>(wt) * fused_to_f32<T>(scaled));
    }
  }
}
)cuda"
R"cuda(

template <typename T>
__device__ __forceinline__ T fused_sigmoid(T x) {
  const float f = fused_to_f32<T>(x);
  const float y = 1.0f / (1.0f + expf(fabsf(f)));
  return fused_from_f32<T>(f < 0.0f ? y : (1.0f - y));
}

// Fused SwiGLU: out = T(float(T(float(gate) * float(sigmoid(gate)))) * float(up))
// Exact per-op rounding matching MLX's unfused sigmoid + mul + mul chain.
template <typename T>
__global__ __launch_bounds__(256) void mlx_swiglu_cuda_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    long long n) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool vec8 =
      (sizeof(T) == 2) && ((n & 7) == 0) &&
      (((reinterpret_cast<unsigned long long>(gate) |
         reinterpret_cast<unsigned long long>(up) |
         reinterpret_cast<unsigned long long>(out)) & 15ull) == 0);
  if (vec8) {
    const long long nvec = n >> 3;
    if (idx >= nvec) {
      return;
    }
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[idx];
    uint4 ov;
    const T* ge = reinterpret_cast<const T*>(&gv);
    const T* ue = reinterpret_cast<const T*>(&uv);
    T* oe = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T sig = fused_sigmoid<T>(ge[j]);
      const T silu = fused_from_f32<T>(fused_to_f32<T>(ge[j]) * fused_to_f32<T>(sig));
      oe[j] = fused_from_f32<T>(fused_to_f32<T>(silu) * fused_to_f32<T>(ue[j]));
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
    return;
  }
  if (idx >= n) {
    return;
  }
  const T g = gate[idx];
  const T sig = fused_sigmoid<T>(g);
  const T silu = fused_from_f32<T>(fused_to_f32<T>(g) * fused_to_f32<T>(sig));
  out[idx] = fused_from_f32<T>(fused_to_f32<T>(silu) * fused_to_f32<T>(up[idx]));
}

// Fused SigmoidMul: out = T(float(value) * float(sigmoid(gate)))
)cuda"
R"cuda(
template <typename T>
__global__ __launch_bounds__(256) void mlx_sigmoid_mul_cuda_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ value,
    T* __restrict__ out,
    long long n) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool vec8 =
      (sizeof(T) == 2) && ((n & 7) == 0) &&
      (((reinterpret_cast<unsigned long long>(gate) |
         reinterpret_cast<unsigned long long>(value) |
         reinterpret_cast<unsigned long long>(out)) & 15ull) == 0);
  if (vec8) {
    const long long nvec = n >> 3;
    if (idx >= nvec) {
      return;
    }
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    const uint4 vv = reinterpret_cast<const uint4*>(value)[idx];
    uint4 ov;
    const T* ge = reinterpret_cast<const T*>(&gv);
    const T* ve = reinterpret_cast<const T*>(&vv);
    T* oe = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T sig = fused_sigmoid<T>(ge[j]);
      oe[j] = fused_from_f32<T>(fused_to_f32<T>(ve[j]) * fused_to_f32<T>(sig));
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
    return;
  }
  if (idx >= n) {
    return;
  }
  const T sig = fused_sigmoid<T>(gate[idx]);
  out[idx] = fused_from_f32<T>(fused_to_f32<T>(value[idx]) * fused_to_f32<T>(sig));
}

// 2D-strided SwiGLU / SigmoidMul (last dim contiguous, arbitrary row stride).
// Avoids contiguous_copy_gpu on split outputs of merged gate_up / q_gate GEMMs.
template <typename T>
__global__ __launch_bounds__(256) void mlx_swiglu_strided_cuda_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    long long rows,
    long long cols,
    long long g_rs,
    long long u_rs) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool vec8 =
      (sizeof(T) == 2) && ((cols & 7) == 0) && ((g_rs & 7) == 0) && ((u_rs & 7) == 0) &&
      (((reinterpret_cast<unsigned long long>(gate) |
         reinterpret_cast<unsigned long long>(up) |
         reinterpret_cast<unsigned long long>(out)) & 15ull) == 0);
  if (vec8) {
    const long long nvec_row = cols >> 3;
    const long long total_vec = rows * nvec_row;
    if (idx >= total_vec) {
      return;
    }
    const long long r = idx / nvec_row;
    const long long c8 = idx % nvec_row;
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + r * g_rs + (c8 << 3));
    const uint4 uv = *reinterpret_cast<const uint4*>(up + r * u_rs + (c8 << 3));
    uint4 ov;
    const T* ge = reinterpret_cast<const T*>(&gv);
    const T* ue = reinterpret_cast<const T*>(&uv);
    T* oe = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T sig = fused_sigmoid<T>(ge[j]);
      const T silu = fused_from_f32<T>(fused_to_f32<T>(ge[j]) * fused_to_f32<T>(sig));
      oe[j] = fused_from_f32<T>(fused_to_f32<T>(silu) * fused_to_f32<T>(ue[j]));
    }
    *reinterpret_cast<uint4*>(out + r * cols + (c8 << 3)) = ov;
    return;
  }
  const long long total = rows * cols;
  if (idx >= total) {
    return;
  }
  const long long r = idx / cols;
  const long long c = idx % cols;
  const T g = gate[r * g_rs + c];
  const T sig = fused_sigmoid<T>(g);
  const T silu = fused_from_f32<T>(fused_to_f32<T>(g) * fused_to_f32<T>(sig));
  out[idx] = fused_from_f32<T>(fused_to_f32<T>(silu) * fused_to_f32<T>(up[r * u_rs + c]));
}

template <typename T>
__global__ __launch_bounds__(256) void mlx_sigmoid_mul_strided_cuda_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ value,
    T* __restrict__ out,
    long long rows,
    long long cols,
    long long g_rs,
    long long v_rs) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool vec8 =
      (sizeof(T) == 2) && ((cols & 7) == 0) && ((g_rs & 7) == 0) && ((v_rs & 7) == 0) &&
      (((reinterpret_cast<unsigned long long>(gate) |
         reinterpret_cast<unsigned long long>(value) |
         reinterpret_cast<unsigned long long>(out)) & 15ull) == 0);
  if (vec8) {
    const long long nvec_row = cols >> 3;
    const long long total_vec = rows * nvec_row;
    if (idx >= total_vec) {
      return;
    }
    const long long r = idx / nvec_row;
    const long long c8 = idx % nvec_row;
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + r * g_rs + (c8 << 3));
    const uint4 vv = *reinterpret_cast<const uint4*>(value + r * v_rs + (c8 << 3));
    uint4 ov;
    const T* ge = reinterpret_cast<const T*>(&gv);
    const T* ve = reinterpret_cast<const T*>(&vv);
    T* oe = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const T sig = fused_sigmoid<T>(ge[j]);
      oe[j] = fused_from_f32<T>(fused_to_f32<T>(ve[j]) * fused_to_f32<T>(sig));
    }
    *reinterpret_cast<uint4*>(out + r * cols + (c8 << 3)) = ov;
    return;
  }
  const long long total = rows * cols;
  if (idx >= total) {
    return;
  }
  const long long r = idx / cols;
  const long long c = idx % cols;
  const T sig = fused_sigmoid<T>(gate[r * g_rs + c]);
  out[idx] = fused_from_f32<T>(fused_to_f32<T>(value[r * v_rs + c]) * fused_to_f32<T>(sig));
}

// Fused [optional bias] + scaled delta + residual add + RMSNorm:
//   d = HAS_BIAS ? T(float(delta) + float(bias[c])) : delta
//   s = (res_scale == 1.0f) ? d : T(float(d) * res_scale)
//   h = T(float(x) + float(s))
//   normed = T(float(w[c]) * float(T(float(h) * rsqrtf(mean(h^2) + eps))))
template <typename T, int BLOCK_SIZE, bool HAS_BIAS>
__global__ __launch_bounds__(BLOCK_SIZE) void mlx_fused_add_scaled_bias_rmsnorm_cuda_kernel(
    const T* __restrict__ x,
    const T* __restrict__ delta,
    const T* __restrict__ bias,
    const T* __restrict__ w,
    float eps,
    float res_scale,
    T* __restrict__ h_out,
    T* __restrict__ normed_out,
    int rows,
    int axis) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t base = (size_t)row * (size_t)axis;
  const T* xr = x + base;
  const T* dr = delta + base;
  T* hr = h_out + base;
  T* nr = normed_out + base;

  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  __shared__ float smem[NUM_WARPS];
  float sq = 0.0f;
  const bool has_scale = (res_scale != 1.0f);

  if constexpr (sizeof(T) == 2) {
    const bool vec8 =
        ((axis & 7) == 0) &&
        (((reinterpret_cast<unsigned long long>(xr) |
           reinterpret_cast<unsigned long long>(dr) |
           (HAS_BIAS ? reinterpret_cast<unsigned long long>(bias) : 0ull) |
           reinterpret_cast<unsigned long long>(w) |
           reinterpret_cast<unsigned long long>(hr) |
           reinterpret_cast<unsigned long long>(nr)) & 15ull) == 0);
    if (vec8) {
      const int nvec = axis >> 3;
      const uint4* xv = reinterpret_cast<const uint4*>(xr);
      const uint4* dv = reinterpret_cast<const uint4*>(dr);
      const uint4* bv = HAS_BIAS ? reinterpret_cast<const uint4*>(bias) : nullptr;
      const uint4* wv = reinterpret_cast<const uint4*>(w);
      uint4* hv = reinterpret_cast<uint4*>(hr);
      uint4* nv = reinterpret_cast<uint4*>(nr);
      auto load_add = [&](int i) -> uint4 {
        const uint4 xa = xv[i];
        const uint4 da = dv[i];
        uint4 ba;
        if constexpr (HAS_BIAS) {
          ba = bv[i];
        }
        uint4 ha;
        const T* xe = reinterpret_cast<const T*>(&xa);
        const T* de = reinterpret_cast<const T*>(&da);
        const T* be = reinterpret_cast<const T*>(&ba);
        T* he = reinterpret_cast<T*>(&ha);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          T dv_j = de[j];
          if constexpr (HAS_BIAS) {
            dv_j = fused_from_f32<T>(fused_to_f32<T>(dv_j) + fused_to_f32<T>(be[j]));
          }
          if (has_scale) {
            dv_j = fused_from_f32<T>(fused_to_f32<T>(dv_j) * res_scale);
          }
          const T hv_j = fused_from_f32<T>(fused_to_f32<T>(xe[j]) + fused_to_f32<T>(dv_j));
          he[j] = hv_j;
          const float hf = fused_to_f32<T>(hv_j);
          sq += hf * hf;
        }
        hv[i] = ha;
        return ha;
      };
      uint4 h0, h1;
      const bool use_reg2 = (nvec <= 2 * BLOCK_SIZE);
      if (use_reg2) {
        if (tid < nvec) h0 = load_add(tid);
        if (tid + BLOCK_SIZE < nvec) h1 = load_add(tid + BLOCK_SIZE);
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          (void)load_add(i);
        }
      }
      sq = fused_warp_sum(sq);
      if (lane == 0) smem[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float total = lane < NUM_WARPS ? smem[lane] : 0.0f;
        total = fused_warp_sum(total);
        if (lane == 0) {
          smem[0] = rsqrtf(total / static_cast<float>(axis) + eps);
        }
      }
      __syncthreads();
      const float inv = smem[0];
      if (use_reg2) {
        if (tid < nvec) fused_norm_store_vec8<T, false>(h0, wv, nv, tid, inv);
        if (tid + BLOCK_SIZE < nvec) fused_norm_store_vec8<T, false>(h1, wv, nv, tid + BLOCK_SIZE, inv);
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          fused_norm_store_vec8<T, false>(hv[i], wv, nv, i, inv);
        }
      }
      return;
    }
  }

  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    T dv_i = dr[i];
    if constexpr (HAS_BIAS) {
      dv_i = fused_from_f32<T>(fused_to_f32<T>(dv_i) + fused_to_f32<T>(bias[i]));
    }
    if (has_scale) {
      dv_i = fused_from_f32<T>(fused_to_f32<T>(dv_i) * res_scale);
    }
    const T hv_i = fused_from_f32<T>(fused_to_f32<T>(xr[i]) + fused_to_f32<T>(dv_i));
    hr[i] = hv_i;
    const float hf = fused_to_f32<T>(hv_i);
    sq += hf * hf;
  }
  sq = fused_warp_sum(sq);
  if (lane == 0) smem[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float total = lane < NUM_WARPS ? smem[lane] : 0.0f;
    total = fused_warp_sum(total);
    if (lane == 0) {
      smem[0] = rsqrtf(total / static_cast<float>(axis) + eps);
    }
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    const T scaled = fused_from_f32<T>(fused_to_f32<T>(hr[i]) * inv);
    nr[i] = fused_from_f32<T>(fused_to_f32<T>(w[i]) * fused_to_f32<T>(scaled));
  }
}

// Fused [optional bias] + stacked SwiGLU (IS_SWIGLU=true: silu(a)*b)
// or PyTorch-order GLU (IS_SWIGLU=false: a*sigmoid(b)) on [rows, 2 * inter].
template <typename T, bool IS_SWIGLU, bool HAS_BIAS>
__global__ __launch_bounds__(256) void mlx_stacked_gate_bias_cuda_kernel(
    const T* __restrict__ stacked,
    const T* __restrict__ bias,
    T* __restrict__ out,
    long long rows,
    long long inter) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool vec8 =
      (sizeof(T) == 2) && ((inter & 7) == 0) &&
      (((reinterpret_cast<unsigned long long>(stacked) |
         (HAS_BIAS ? reinterpret_cast<unsigned long long>(bias) : 0ull) |
         reinterpret_cast<unsigned long long>(out)) & 15ull) == 0);
  if (vec8) {
    const long long nvec_row = inter >> 3;
    const long long total_vec = rows * nvec_row;
    if (idx >= total_vec) {
      return;
    }
    const long long r = idx / nvec_row;
    const long long c8 = idx % nvec_row;
    const long long c = c8 << 3;
    const long long in_row = r * (inter * 2);
    const uint4 av = *reinterpret_cast<const uint4*>(stacked + in_row + c);
    const uint4 bv = *reinterpret_cast<const uint4*>(stacked + in_row + inter + c);
    uint4 bav, bbv;
    if constexpr (HAS_BIAS) {
      bav = *reinterpret_cast<const uint4*>(bias + c);
      bbv = *reinterpret_cast<const uint4*>(bias + inter + c);
    }
    uint4 ov;
    const T* ae = reinterpret_cast<const T*>(&av);
    const T* be = reinterpret_cast<const T*>(&bv);
    const T* bae = reinterpret_cast<const T*>(&bav);
    const T* bbe = reinterpret_cast<const T*>(&bbv);
    T* oe = reinterpret_cast<T*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      T a = ae[j];
      T b = be[j];
      if constexpr (HAS_BIAS) {
        a = fused_from_f32<T>(fused_to_f32<T>(a) + fused_to_f32<T>(bae[j]));
        b = fused_from_f32<T>(fused_to_f32<T>(b) + fused_to_f32<T>(bbe[j]));
      }
      if constexpr (IS_SWIGLU) {
        const T sig = fused_sigmoid<T>(a);
        const T silu = fused_from_f32<T>(fused_to_f32<T>(a) * fused_to_f32<T>(sig));
        oe[j] = fused_from_f32<T>(fused_to_f32<T>(silu) * fused_to_f32<T>(b));
      } else {
        const T sig = fused_sigmoid<T>(b);
        oe[j] = fused_from_f32<T>(fused_to_f32<T>(a) * fused_to_f32<T>(sig));
      }
    }
    *reinterpret_cast<uint4*>(out + r * inter + c) = ov;
    return;
  }
  const long long total = rows * inter;
  if (idx >= total) {
    return;
  }
  const long long r = idx / inter;
  const long long c = idx % inter;
  const long long in_row = r * (inter * 2);
  T a = stacked[in_row + c];
  T b = stacked[in_row + inter + c];
  if constexpr (HAS_BIAS) {
    a = fused_from_f32<T>(fused_to_f32<T>(a) + fused_to_f32<T>(bias[c]));
    b = fused_from_f32<T>(fused_to_f32<T>(b) + fused_to_f32<T>(bias[inter + c]));
  }
  if constexpr (IS_SWIGLU) {
    const T sig = fused_sigmoid<T>(a);
    const T silu = fused_from_f32<T>(fused_to_f32<T>(a) * fused_to_f32<T>(sig));
    out[idx] = fused_from_f32<T>(fused_to_f32<T>(silu) * fused_to_f32<T>(b));
  } else {
    const T sig = fused_sigmoid<T>(b);
    out[idx] = fused_from_f32<T>(fused_to_f32<T>(a) * fused_to_f32<T>(sig));
  }
}

)cuda"
R"cuda(
// Fused sandwich norm boundary:
//   h      = T(float(x) + float(T(float(w_post) * float(T(float(delta) * rsqrtf(mean(delta^2) + eps_post))))))
//   normed = T(float(w_pre) * float(T(float(h) * rsqrtf(mean(h^2) + eps_pre))))
// Emits both `h_out` and `normed_out`. At `sizeof(T) == 2` and `axis <= 8192`
// (BLOCK_SIZE == 512, 2 * 512 * 8 = 8192, including Muse-Glimmer H = 6656),
// each thread keeps `delta` (pass 1 -> 2) and `h` (pass 2 -> 3) in registers
// (`uint4 d0, d1`) so neither `delta` nor `h_out` is ever re-read from DRAM.
template <typename T, int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE) void mlx_fused_post_norm_add_pre_norm_cuda_kernel(
    const T* __restrict__ x,
    const T* __restrict__ delta,
    const T* __restrict__ w_post,
    const T* __restrict__ w_pre,
    float eps_post,
    float eps_pre,
    T* __restrict__ h_out,
    T* __restrict__ normed_out,
    int rows,
    int axis) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t base = (size_t)row * (size_t)axis;
  const T* xr = x + base;
  const T* dr = delta + base;
  T* hr = h_out + base;
  T* nr = normed_out + base;

  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  __shared__ float smem[NUM_WARPS];
  __shared__ float s_inv_post;
  __shared__ float s_inv_pre;

  if constexpr (sizeof(T) == 2) {
    const bool vec8 =
        ((axis & 7) == 0) &&
        (((reinterpret_cast<unsigned long long>(xr) |
           reinterpret_cast<unsigned long long>(dr) |
           reinterpret_cast<unsigned long long>(w_post) |
           reinterpret_cast<unsigned long long>(w_pre) |
           reinterpret_cast<unsigned long long>(hr) |
           reinterpret_cast<unsigned long long>(nr)) & 15ull) == 0);
    if (vec8) {
      const int nvec = axis >> 3;
      const uint4* xv = reinterpret_cast<const uint4*>(xr);
      const uint4* dv = reinterpret_cast<const uint4*>(dr);
      const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
      uint4* hv = reinterpret_cast<uint4*>(hr);
      uint4* nv = reinterpret_cast<uint4*>(nr);
      const bool use_reg2 = (nvec <= 2 * BLOCK_SIZE);

      float sq_delta = 0.0f;
      auto accum_delta_vec8 = [&](uint4 da) {
        const T* de = reinterpret_cast<const T*>(&da);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float df = fused_to_f32<T>(de[j]);
          sq_delta += df * df;
        }
      };

      uint4 r0, r1;
      if (use_reg2) {
        if (tid < nvec) {
          r0 = dv[tid];
          accum_delta_vec8(r0);
        }
        if (tid + BLOCK_SIZE < nvec) {
          r1 = dv[tid + BLOCK_SIZE];
          accum_delta_vec8(r1);
        }
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          accum_delta_vec8(dv[i]);
        }
      }

      sq_delta = fused_warp_sum(sq_delta);
      if (lane == 0) {
        smem[warp] = sq_delta;
      }
      __syncthreads();
      if (warp == 0) {
        float total = lane < NUM_WARPS ? smem[lane] : 0.0f;
        total = fused_warp_sum(total);
        if (lane == 0) {
          s_inv_post = rsqrtf(total / static_cast<float>(axis) + eps_post);
        }
      }
      __syncthreads();
      const float inv_post = s_inv_post;

      float sq_h = 0.0f;
      auto post_add_vec8 = [&](uint4 da, int idx) -> uint4 {
        const uint4 xa = xv[idx];
        const uint4 wpa = wpv[idx];
        uint4 ha;
        const T* de = reinterpret_cast<const T*>(&da);
        const T* xe = reinterpret_cast<const T*>(&xa);
        const T* wpe = reinterpret_cast<const T*>(&wpa);
        T* he = reinterpret_cast<T*>(&ha);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const T d_scaled = fused_from_f32<T>(fused_to_f32<T>(de[j]) * inv_post);
          const T post_v = fused_from_f32<T>(
              fused_to_f32<T>(wpe[j]) * fused_to_f32<T>(d_scaled));
          const T hv_j = fused_from_f32<T>(
              fused_to_f32<T>(xe[j]) + fused_to_f32<T>(post_v));
          he[j] = hv_j;
          const float hf = fused_to_f32<T>(hv_j);
          sq_h += hf * hf;
        }
        hv[idx] = ha;
        return ha;
      };

      if (use_reg2) {
        if (tid < nvec) {
          r0 = post_add_vec8(r0, tid);
        }
        if (tid + BLOCK_SIZE < nvec) {
          r1 = post_add_vec8(r1, tid + BLOCK_SIZE);
        }
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          (void)post_add_vec8(dv[i], i);
        }
      }

      sq_h = fused_warp_sum(sq_h);
      if (lane == 0) {
        smem[warp] = sq_h;
      }
      __syncthreads();
      if (warp == 0) {
        float total = lane < NUM_WARPS ? smem[lane] : 0.0f;
        total = fused_warp_sum(total);
        if (lane == 0) {
          s_inv_pre = rsqrtf(total / static_cast<float>(axis) + eps_pre);
        }
      }
      __syncthreads();
      const float inv_pre = s_inv_pre;

      if (use_reg2) {
        if (tid < nvec) {
          fused_norm_store_vec8<T, false>(r0, w_pre, nv, tid, inv_pre);
        }
        if (tid + BLOCK_SIZE < nvec) {
          fused_norm_store_vec8<T, false>(
              r1, w_pre, nv, tid + BLOCK_SIZE, inv_pre);
        }
      } else {
        for (int i = tid; i < nvec; i += BLOCK_SIZE) {
          fused_norm_store_vec8<T, false>(hv[i], w_pre, nv, i, inv_pre);
        }
      }
      return;
    }
  }

  float sq_delta = 0.0f;
  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    const float df = fused_to_f32<T>(dr[i]);
    sq_delta += df * df;
  }
  sq_delta = fused_warp_sum(sq_delta);
  if (lane == 0) {
    smem[warp] = sq_delta;
  }
  __syncthreads();
  if (warp == 0) {
    float total = lane < NUM_WARPS ? smem[lane] : 0.0f;
    total = fused_warp_sum(total);
    if (lane == 0) {
      s_inv_post = rsqrtf(total / static_cast<float>(axis) + eps_post);
    }
  }
  __syncthreads();
  const float inv_post = s_inv_post;

  float sq_h = 0.0f;
  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    const T d_scaled = fused_from_f32<T>(fused_to_f32<T>(dr[i]) * inv_post);
    const T post_v = fused_from_f32<T>(
        fused_to_f32<T>(w_post[i]) * fused_to_f32<T>(d_scaled));
    const T hv_i = fused_from_f32<T>(
        fused_to_f32<T>(xr[i]) + fused_to_f32<T>(post_v));
    hr[i] = hv_i;
    const float hf = fused_to_f32<T>(hv_i);
    sq_h += hf * hf;
  }
  sq_h = fused_warp_sum(sq_h);
  if (lane == 0) {
    smem[warp] = sq_h;
  }
  __syncthreads();
  if (warp == 0) {
    float total = lane < NUM_WARPS ? smem[lane] : 0.0f;
    total = fused_warp_sum(total);
    if (lane == 0) {
      s_inv_pre = rsqrtf(total / static_cast<float>(axis) + eps_pre);
    }
  }
  __syncthreads();
  const float inv_pre = s_inv_pre;

  for (int i = tid; i < axis; i += BLOCK_SIZE) {
    const T h_scaled = fused_from_f32<T>(fused_to_f32<T>(hr[i]) * inv_pre);
    nr[i] = fused_from_f32<T>(
        fused_to_f32<T>(w_pre[i]) * fused_to_f32<T>(h_scaled));
  }
}
)cuda"
