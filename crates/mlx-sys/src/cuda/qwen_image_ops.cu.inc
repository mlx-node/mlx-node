R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename T>
__device__ __forceinline__ float qi21_to_f32(T v);
template <>
__device__ __forceinline__ float qi21_to_f32<nv_bfloat16>(nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float qi21_to_f32<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float qi21_to_f32<float>(float v) {
  return v;
}

template <typename T>
__device__ __forceinline__ T qi21_from_f32(float v);
template <>
__device__ __forceinline__ nv_bfloat16 qi21_from_f32<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half qi21_from_f32<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ float qi21_from_f32<float>(float v) {
  return v;
}

template <typename T>
struct Qi21Vec2 {
  using type = unsigned int;
};
template <>
struct Qi21Vec2<float> {
  using type = float2;
};

template <typename T>
struct Qi21Vec4 {
  using type = uint2;
};
template <>
struct Qi21Vec4<float> {
  using type = float4;
};

__device__ __forceinline__ float qi21_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float qi21_block256_sum(
    float v,
    float* smem,
    int lane,
    int warp) {
  v = qi21_warp_sum(v);
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  float tot = (lane < 8) ? smem[lane] : 0.0f;
  return qi21_warp_sum(tot);
}

// NaN-preserving variance clamp: IEEE fmaxf(NaN, 0.0f) returns 0.0f and
// would swallow NaN (e.g. from +Inf input rows) into finite rsqrtf(eps).
__device__ __forceinline__ float qi21_clamp_var(float var) {
  return isnan(var) ? var : fmaxf(var, 0.0f);
}

__device__ __forceinline__ int qi21_quant_s8(float v, float inv) {
  const float r = fminf(fmaxf(rintf(v * inv), -127.0f), 127.0f);
  return static_cast<int>(r);
}

__device__ __forceinline__ unsigned int qi21_pack_i8x4(
    int q0,
    int q1,
    int q2,
    int q3) {
  return (static_cast<unsigned int>(q0 & 0xff)) |
         (static_cast<unsigned int>(q1 & 0xff) << 8) |
         (static_cast<unsigned int>(q2 & 0xff) << 16) |
         (static_cast<unsigned int>(q3 & 0xff) << 24);
}

// Per-64 symmetric INT8 activation quantizer over 4 contiguous lanes x 16 BF16 = 64 elems.
// Exact mathematical & rounding parity with Metal `qwen_image_quantize_4lane_bf16`.
__device__ __forceinline__ void qi21_quantize_4lane_bf16(
    const nv_bfloat16 bf[16],
    bool is_leader,
    uint4& xq_out,
    float& scale_out) {
  float f[16];
  float ax = 0.0f;
  unsigned int nf_any = 0u;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float fk = __bfloat162float(bf[k]);
    f[k] = fk;
    if (isfinite(fk)) {
      ax = fmaxf(ax, fabsf(fk));
    } else {
      nf_any = 1u;
    }
  }
  ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
  ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
  nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 1, 4);
  nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 2, 4);

  const bool any_nf = (nf_any != 0u);
  const bool coded = (!any_nf) && (ax > 1.3e-18f);
  if (coded) {
    const float inv = __fdiv_rn(127.0f, ax);
    xq_out.x = qi21_pack_i8x4(
        qi21_quant_s8(f[0], inv),
        qi21_quant_s8(f[1], inv),
        qi21_quant_s8(f[2], inv),
        qi21_quant_s8(f[3], inv));
    xq_out.y = qi21_pack_i8x4(
        qi21_quant_s8(f[4], inv),
        qi21_quant_s8(f[5], inv),
        qi21_quant_s8(f[6], inv),
        qi21_quant_s8(f[7], inv));
    xq_out.z = qi21_pack_i8x4(
        qi21_quant_s8(f[8], inv),
        qi21_quant_s8(f[9], inv),
        qi21_quant_s8(f[10], inv),
        qi21_quant_s8(f[11], inv));
    xq_out.w = qi21_pack_i8x4(
        qi21_quant_s8(f[12], inv),
        qi21_quant_s8(f[13], inv),
        qi21_quant_s8(f[14], inv),
        qi21_quant_s8(f[15], inv));
  } else {
    xq_out = make_uint4(0u, 0u, 0u, 0u);
  }
  if (is_leader) {
    scale_out = any_nf ? __int_as_float(0x7fc00000)
                       : (coded ? __fdiv_rn(ax, 127.0f) : 0.0f);
  }
}

// Per-64 symmetric INT8 activation quantizer over 16 contiguous lanes x 4 BF16 = 64 elems.
__device__ __forceinline__ void qi21_quantize_16lane_bf4(
    uint2 raw,
    bool is_leader,
    unsigned int& xq_out,
    float& scale_out) {
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f01 = __bfloat1622float2(p2[0]);
  const float2 f23 = __bfloat1622float2(p2[1]);
  const float f[4] = {f01.x, f01.y, f23.x, f23.y};
  float ax = 0.0f;
  unsigned int nf_any = 0u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (isfinite(f[k])) {
      ax = fmaxf(ax, fabsf(f[k]));
    } else {
      nf_any = 1u;
    }
  }
  ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 16));
  ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 16));
  ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 16));
  ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 8, 16));
  nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 1, 16);
  nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 2, 16);
  nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 4, 16);
  nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 8, 16);

  const bool any_nf = (nf_any != 0u);
  const bool coded = (!any_nf) && (ax > 1.3e-18f);
  if (coded) {
    const float inv = __fdiv_rn(127.0f, ax);
    xq_out = qi21_pack_i8x4(
        qi21_quant_s8(f[0], inv),
        qi21_quant_s8(f[1], inv),
        qi21_quant_s8(f[2], inv),
        qi21_quant_s8(f[3], inv));
  } else {
    xq_out = 0u;
  }
  if (is_leader) {
    scale_out = any_nf ? __int_as_float(0x7fc00000)
                       : (coded ? __fdiv_rn(ax, 127.0f) : 0.0f);
  }
}

// No-FMA FP32 interleaved RoPE pair rotation matching unfused MLX ops.
__device__ __forceinline__ void qi21_rope_pair(
    float x0,
    float x1,
    float c,
    float s,
    float& y0,
    float& y1) {
  y0 = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
  y1 = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

// No-FMA FP32 NeoX half-split M-RoPE pair rotation matching unfused MLX ops.
__device__ __forceinline__ void qi21_lm_mrope_pair(
    float lo,
    float hi,
    float c_lo,
    float s_lo,
    float c_hi,
    float s_hi,
    float& out_lo,
    float& out_hi) {
  out_lo = __fadd_rn(__fmul_rn(lo, c_lo), __fmul_rn(-hi, s_lo));
  out_hi = __fadd_rn(__fmul_rn(hi, c_hi), __fmul_rn(lo, s_hi));
}

__device__ __forceinline__ float qi21_gelu_approx(float v) {
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float qi21_silu(float y) {
  if (y >= 0.0f) {
    return y / (1.0f + expf(-y));
  }
  const float ey = expf(y);
  return (y * ey) / (1.0f + ey);
}

__device__ __forceinline__ unsigned char qi21_float_to_rgb_u8(float v) {
  const float finite_v = isfinite(v) ? v : 0.0f;
  const float clamped = fminf(fmaxf(finite_v, -1.0f), 1.0f);
  const float scaled = (clamped + 1.0f) * 127.5f;
  const float rounded = rintf(scaled);
  return static_cast<unsigned char>(
      static_cast<int>(fminf(fmaxf(rounded, 0.0f), 255.0f)));
}
)cuda"
R"cuda(
// ============================================================================
// 1. Scale-Only AdaLN + Affine-Free LayerNorm (`qi21_ln_mod`)
//    Computes `LayerNorm(x, eps) * sc`, where `sc = PRECOMPUTED ? scale : (scale + 1)`.
//    Grid: (min(S, 1048576), B, 1), Block: (256, 1, 1).
// ============================================================================

template <typename T, bool PRECOMPUTED>
__device__ __forceinline__ void qi21_store_mod_vec8(
    const float v[8],
    const void* __restrict__ sc_raw,
    size_t sc_boff,
    int idx,
    float inv_std,
    uint4* __restrict__ out8,
    size_t row8) {
  uint4 uo;
  T* oe = reinterpret_cast<T*>(&uo);
  if constexpr (PRECOMPUTED) {
    const float4* scf =
        reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sc_raw) + sc_boff);
    const float4 s_lo = scf[idx * 2];
    const float4 s_hi = scf[idx * 2 + 1];
    oe[0] = qi21_from_f32<T>((v[0] * inv_std) * s_lo.x);
    oe[1] = qi21_from_f32<T>((v[1] * inv_std) * s_lo.y);
    oe[2] = qi21_from_f32<T>((v[2] * inv_std) * s_lo.z);
    oe[3] = qi21_from_f32<T>((v[3] * inv_std) * s_lo.w);
    oe[4] = qi21_from_f32<T>((v[4] * inv_std) * s_hi.x);
    oe[5] = qi21_from_f32<T>((v[5] * inv_std) * s_hi.y);
    oe[6] = qi21_from_f32<T>((v[6] * inv_std) * s_hi.z);
    oe[7] = qi21_from_f32<T>((v[7] * inv_std) * s_hi.w);
  } else {
    const uint4* sc8 =
        reinterpret_cast<const uint4*>(reinterpret_cast<const T*>(sc_raw) + sc_boff);
    const uint4 usc = sc8[idx];
    const T* se = reinterpret_cast<const T*>(&usc);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      oe[k] = qi21_from_f32<T>((v[k] * inv_std) * (qi21_to_f32<T>(se[k]) + 1.0f));
    }
  }
  out8[row8 + static_cast<size_t>(idx)] = uo;
}

template <typename T, bool HAS_PREFIX, bool PRECOMPUTED>
__global__ __launch_bounds__(256) void qi21_ln_mod(
    const T* __restrict__ x,
    const void* __restrict__ scale_t_raw,
    const void* __restrict__ scale_0_raw,
    T* __restrict__ out,
    int B,
    int S,
    int C,
    int prefix_len,
    int scale_t_stride_b,
    int scale_0_stride_b,
    float eps) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || static_cast<long long>(blockIdx.x) >= static_cast<long long>(S)) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float smem_sum[8];
  __shared__ float smem_var[8];

  const float inv_c = 1.0f / static_cast<float>(C);
  const size_t sc_t_boff = static_cast<size_t>(b) * static_cast<size_t>(scale_t_stride_b);
  const size_t sc_0_boff =
      HAS_PREFIX ? (static_cast<size_t>(b) * static_cast<size_t>(scale_0_stride_b)) : 0;

  if constexpr (sizeof(T) == 2) {
    const unsigned long long sc_t_addr =
        reinterpret_cast<unsigned long long>(scale_t_raw) +
        static_cast<unsigned long long>(sc_t_boff) * (PRECOMPUTED ? 4ull : 2ull);
    const unsigned long long sc_0_addr = HAS_PREFIX
        ? (reinterpret_cast<unsigned long long>(scale_0_raw) +
           static_cast<unsigned long long>(sc_0_boff) * (PRECOMPUTED ? 4ull : 2ull))
        : 0ull;
    const bool vec8 =
        (C <= 4096) && ((C & 7) == 0) &&
        (((reinterpret_cast<unsigned long long>(x) |
           reinterpret_cast<unsigned long long>(out) | sc_t_addr | sc_0_addr) &
          15ull) == 0ull);

    if (vec8) {
      const int C8 = C >> 3;
      const int i0 = (C == 4096) ? (tid * 2) : tid;
      const int i1 = (C == 4096) ? (tid * 2 + 1) : (tid + 256);
      const bool e0 = (i0 < C8);
      const bool e1 = (i1 < C8);

      const uint4* x8 = reinterpret_cast<const uint4*>(x);
      uint4* out8 = reinterpret_cast<uint4*>(out);

      for (long long s = static_cast<long long>(blockIdx.x);
           s < static_cast<long long>(S);
           s += static_cast<long long>(gridDim.x)) {
        const size_t row8 =
            (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
            static_cast<size_t>(C8);
        float v0[8];
        float v1[8];
        float sum = 0.0f;

        if (e0) {
          const uint4 ux = x8[row8 + static_cast<size_t>(i0)];
          const T* pe = reinterpret_cast<const T*>(&ux);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v0[k] = qi21_to_f32<T>(pe[k]);
            sum += v0[k];
          }
        }
        if (e1) {
          const uint4 ux = x8[row8 + static_cast<size_t>(i1)];
          const T* pe = reinterpret_cast<const T*>(&ux);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v1[k] = qi21_to_f32<T>(pe[k]);
            sum += v1[k];
          }
        }

        const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * inv_c;

        float vsq = 0.0f;
        if (e0) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v0[k] -= mean;
            vsq += v0[k] * v0[k];
          }
        }
        if (e1) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v1[k] -= mean;
            vsq += v1[k] * v1[k];
          }
        }

        const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * inv_c;
        const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);
        const bool use_prefix = HAS_PREFIX && (s < prefix_len);
        const void* sc_raw = use_prefix ? scale_0_raw : scale_t_raw;
        const size_t sc_boff = use_prefix ? sc_0_boff : sc_t_boff;

        if (e0) qi21_store_mod_vec8<T, PRECOMPUTED>(v0, sc_raw, sc_boff, i0, inv_std, out8, row8);
        if (e1) qi21_store_mod_vec8<T, PRECOMPUTED>(v1, sc_raw, sc_boff, i1, inv_std, out8, row8);

        if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
          __syncthreads();
        }
      }
      return;
    }
  } else {
    const unsigned long long sc_t_addr =
        reinterpret_cast<unsigned long long>(scale_t_raw) +
        static_cast<unsigned long long>(sc_t_boff) * 4ull;
    const unsigned long long sc_0_addr = HAS_PREFIX
        ? (reinterpret_cast<unsigned long long>(scale_0_raw) +
           static_cast<unsigned long long>(sc_0_boff) * 4ull)
        : 0ull;
    const bool vec4 =
        (C <= 4096) && ((C & 3) == 0) &&
        (((reinterpret_cast<unsigned long long>(x) |
           reinterpret_cast<unsigned long long>(out) | sc_t_addr | sc_0_addr) &
          15ull) == 0ull);

    if (vec4) {
      const int C4 = C >> 2;
      const int idxs[4] = {tid, tid + 256, tid + 512, tid + 768};
      const float4* x4 = reinterpret_cast<const float4*>(x);
      float4* out4 = reinterpret_cast<float4*>(out);

      for (long long s = static_cast<long long>(blockIdx.x);
           s < static_cast<long long>(S);
           s += static_cast<long long>(gridDim.x)) {
        const size_t row4 =
            (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
            static_cast<size_t>(C4);
        float4 v[4];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (idxs[j] < C4) {
            v[j] = x4[row4 + idxs[j]];
            sum += (v[j].x + v[j].y) + (v[j].z + v[j].w);
          }
        }

        const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * inv_c;
        float vsq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (idxs[j] < C4) {
            v[j].x -= mean; v[j].y -= mean; v[j].z -= mean; v[j].w -= mean;
            vsq += (v[j].x * v[j].x + v[j].y * v[j].y) +
                   (v[j].z * v[j].z + v[j].w * v[j].w);
          }
        }

        const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * inv_c;
        const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);
        const bool use_prefix = HAS_PREFIX && (s < prefix_len);
        const float4* sc4 = use_prefix
            ? reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(scale_0_raw) + sc_0_boff)
            : reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(scale_t_raw) + sc_t_boff);
        const float add_one = PRECOMPUTED ? 0.0f : 1.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (idxs[j] < C4) {
            const float4 sc = sc4[idxs[j]];
            out4[row4 + idxs[j]] = make_float4(
                (v[j].x * inv_std) * (sc.x + add_one),
                (v[j].y * inv_std) * (sc.y + add_one),
                (v[j].z * inv_std) * (sc.z + add_one),
                (v[j].w * inv_std) * (sc.w + add_one));
          }
        }

        if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
          __syncthreads();
        }
      }
      return;
    }
  }

  // General scalar fallback for C > 4096 or unaligned/non-vectorizable C.
)cuda"
R"cuda(
  for (long long s = static_cast<long long>(blockIdx.x);
       s < static_cast<long long>(S);
       s += static_cast<long long>(gridDim.x)) {
    const size_t row =
        (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
        static_cast<size_t>(C);
    float sum = 0.0f;
    for (long long c = tid; c < C; c += 256) {
      sum += qi21_to_f32<T>(x[row + static_cast<size_t>(c)]);
    }
    const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * inv_c;

    float vsq = 0.0f;
    for (long long c = tid; c < C; c += 256) {
      const float d = qi21_to_f32<T>(x[row + static_cast<size_t>(c)]) - mean;
      vsq += d * d;
    }
    const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * inv_c;
    const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);
    const bool use_prefix = HAS_PREFIX && (s < prefix_len);

    if constexpr (PRECOMPUTED) {
      const float* sc = use_prefix
          ? (reinterpret_cast<const float*>(scale_0_raw) + sc_0_boff)
          : (reinterpret_cast<const float*>(scale_t_raw) + sc_t_boff);
      for (long long c = tid; c < C; c += 256) {
        const float v = qi21_to_f32<T>(x[row + static_cast<size_t>(c)]);
        out[row + static_cast<size_t>(c)] =
            qi21_from_f32<T>(((v - mean) * inv_std) * sc[c]);
      }
    } else {
      const T* sc = use_prefix
          ? (reinterpret_cast<const T*>(scale_0_raw) + sc_0_boff)
          : (reinterpret_cast<const T*>(scale_t_raw) + sc_t_boff);
      for (long long c = tid; c < C; c += 256) {
        const float v = qi21_to_f32<T>(x[row + static_cast<size_t>(c)]);
        out[row + static_cast<size_t>(c)] =
            qi21_from_f32<T>(((v - mean) * inv_std) * (qi21_to_f32<T>(sc[c]) + 1.0f));
      }
    }

    if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2. Fast Scale-Only AdaLN + LN + Per-64 INT8 Quantize (`qi21_ln_mod_4096_i8`)
//    BF16, C == 4096. Row-major contiguous CUDA INT8 layout:
//      out_xq:   signed char [B * S, 4096]
//      out_x_sc: float       [B * S, 64]
//    Grid: (min(S, 1048576), B, 1), Block: (256, 1, 1).
//    Each thread owns 16 contiguous elements (2 x uint4); 4 contiguous lanes = 64 elems.
// ============================================================================

template <bool HAS_PREFIX, bool PRECOMPUTED, bool EMIT_M>
__global__ __launch_bounds__(256) void qi21_ln_mod_4096_i8(
    const nv_bfloat16* __restrict__ x,
    const void* __restrict__ scale_t_raw,
    const void* __restrict__ scale_0_raw,
    nv_bfloat16* __restrict__ out_m,
    signed char* __restrict__ out_xq,
    float* __restrict__ out_x_sc,
    int B,
    int S,
    int prefix_len,
    int scale_t_stride_b,
    int scale_0_stride_b,
    float eps) {
  constexpr float kInvC = 1.0f / 4096.0f;

  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || static_cast<long long>(blockIdx.x) >= static_cast<long long>(S)) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i0 = tid * 2;
  const int i1 = i0 + 1;
  const int f0 = tid * 4;
  const int g64 = tid >> 2;
  const bool is_leader = ((tid & 3) == 0);

  __shared__ float smem_sum[8];
  __shared__ float smem_var[8];

  const size_t sc_t_boff = static_cast<size_t>(b) * static_cast<size_t>(scale_t_stride_b);
  const size_t sc_0_boff =
      HAS_PREFIX ? (static_cast<size_t>(b) * static_cast<size_t>(scale_0_stride_b)) : 0;

  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  uint4* out_m8 = EMIT_M ? reinterpret_cast<uint4*>(out_m) : nullptr;
  uint4* xq16 = reinterpret_cast<uint4*>(out_xq);

  for (long long s = static_cast<long long>(blockIdx.x);
       s < static_cast<long long>(S);
       s += static_cast<long long>(gridDim.x)) {
    const size_t m = static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s);
    const size_t row8 = m * 512;

    const uint4 ux0 = x8[row8 + static_cast<size_t>(i0)];
    const uint4 ux1 = x8[row8 + static_cast<size_t>(i1)];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);

    float v[16];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 a = __bfloat1622float2(p0[k]);
      v[k * 2] = a.x;
      v[k * 2 + 1] = a.y;
      sum += a.x + a.y;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 a = __bfloat1622float2(p1[k]);
      v[8 + k * 2] = a.x;
      v[8 + k * 2 + 1] = a.y;
      sum += a.x + a.y;
    }

    const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * kInvC;

    float vsq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] -= mean;
      vsq += v[k] * v[k];
    }

    const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * kInvC;
    const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);
    const bool use_prefix = HAS_PREFIX && (s < prefix_len);

    float sc[16];
    if constexpr (PRECOMPUTED) {
      const float4* scf = use_prefix
          ? reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_0_raw) + sc_0_boff)
          : reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_t_raw) + sc_t_boff);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 s4 = scf[f0 + k];
        sc[k * 4 + 0] = s4.x;
        sc[k * 4 + 1] = s4.y;
        sc[k * 4 + 2] = s4.z;
        sc[k * 4 + 3] = s4.w;
      }
    } else {
      const uint4* sc8 = use_prefix
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_0_raw) + sc_0_boff)
          : reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_t_raw) + sc_t_boff);
      const uint4 us0 = sc8[i0];
      const uint4 us1 = sc8[i1];
      const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&us0);
      const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&us1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s0[k]);
        sc[k * 2] = a.x + 1.0f;
        sc[k * 2 + 1] = a.y + 1.0f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s1[k]);
        sc[8 + k * 2] = a.x + 1.0f;
        sc[8 + k * 2 + 1] = a.y + 1.0f;
      }
    }

    nv_bfloat16 bf[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      bf[k] = __float2bfloat16((v[k] * inv_std) * sc[k]);
    }

    if constexpr (EMIT_M) {
      uint4 uo0, uo1;
      nv_bfloat16* e0 = reinterpret_cast<nv_bfloat16*>(&uo0);
      nv_bfloat16* e1 = reinterpret_cast<nv_bfloat16*>(&uo1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        e0[k] = bf[k];
        e1[k] = bf[8 + k];
      }
      out_m8[row8 + static_cast<size_t>(i0)] = uo0;
      out_m8[row8 + static_cast<size_t>(i1)] = uo1;
    }

    uint4 xq_val;
    float sc_val = 0.0f;
    qi21_quantize_4lane_bf16(bf, is_leader, xq_val, sc_val);
    xq16[m * 256 + static_cast<size_t>(tid)] = xq_val;
    if (is_leader) {
      out_x_sc[m * 64 + static_cast<size_t>(g64)] = sc_val;
    }

    if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3. Tanh-Gated Residual Add + Optional Scale-Only AdaLN + LN
//    (`qi21_tanh_gated_add_ln_mod`)
//    Computes `h = T(float(x) + gv * float(delta))` (rounded to T BEFORE LN!),
//    and optionally `LayerNorm(h, eps) * sc`.
//    Grid: (min(S, 1048576), B, 1), Block: (256, 1, 1).
// ============================================================================

template <typename T, bool PRECOMPUTED, bool EMIT_H, bool EMIT_NORM>
__device__ __forceinline__ void qi21_gated_add_vec8(
    const uint4* __restrict__ x8,
    const uint4* __restrict__ d8,
    const void* __restrict__ gate_raw,
    size_t g_boff,
    uint4* __restrict__ h8,
    size_t row8,
    int idx,
    float v_arr[8],
    float& sum) {
  const uint4 ux = x8[row8 + static_cast<size_t>(idx)];
  const uint4 ud = d8[row8 + static_cast<size_t>(idx)];
  const T* xe = reinterpret_cast<const T*>(&ux);
  const T* de = reinterpret_cast<const T*>(&ud);
  float gv[8];
  if constexpr (PRECOMPUTED) {
    const float4* gf =
        reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gate_raw) + g_boff);
    const float4 g_lo = gf[idx * 2];
    const float4 g_hi = gf[idx * 2 + 1];
    gv[0] = g_lo.x; gv[1] = g_lo.y; gv[2] = g_lo.z; gv[3] = g_lo.w;
    gv[4] = g_hi.x; gv[5] = g_hi.y; gv[6] = g_hi.z; gv[7] = g_hi.w;
  } else {
    const uint4* g8 =
        reinterpret_cast<const uint4*>(reinterpret_cast<const T*>(gate_raw) + g_boff);
    const uint4 ug = g8[idx];
    const T* ge = reinterpret_cast<const T*>(&ug);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      gv[k] = tanhf(qi21_to_f32<T>(ge[k]));
    }
  }
  uint4 uh;
  T* he = reinterpret_cast<T*>(&uh);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const T ht = qi21_from_f32<T>(
        qi21_to_f32<T>(xe[k]) + gv[k] * qi21_to_f32<T>(de[k]));
    he[k] = ht;
    if constexpr (EMIT_NORM) {
      v_arr[k] = qi21_to_f32<T>(ht);
      sum += v_arr[k];
    }
  }
  if constexpr (EMIT_H) {
    h8[row8 + static_cast<size_t>(idx)] = uh;
  }
}

template <typename T, bool PRECOMPUTED>
__device__ __forceinline__ float qi21_load_gate_scalar(
    const void* __restrict__ gate_raw,
    size_t g_boff,
    int c) {
  if constexpr (PRECOMPUTED) {
    return (reinterpret_cast<const float*>(gate_raw) + g_boff)[c];
  } else {
    return tanhf(qi21_to_f32<T>((reinterpret_cast<const T*>(gate_raw) + g_boff)[c]));
  }
}

template <typename T, bool HAS_PREFIX, bool PRECOMPUTED, bool EMIT_H, bool EMIT_NORM>
__global__ __launch_bounds__(256) void qi21_tanh_gated_add_ln_mod(
    const T* __restrict__ x,
    const T* __restrict__ delta,
    const void* __restrict__ gate_t_raw,
    const void* __restrict__ gate_0_raw,
    const void* __restrict__ scale_t_raw,
    const void* __restrict__ scale_0_raw,
    T* __restrict__ h_out,
    T* __restrict__ norm_out,
    int B,
    int S,
    int C,
    int prefix_len,
    int gate_t_stride_b,
    int gate_0_stride_b,
    int scale_t_stride_b,
    int scale_0_stride_b,
    float eps) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || static_cast<long long>(blockIdx.x) >= static_cast<long long>(S)) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float smem_sum[8];
  __shared__ float smem_var[8];

  const float inv_c = 1.0f / static_cast<float>(C);
  const size_t gt_boff = static_cast<size_t>(b) * static_cast<size_t>(gate_t_stride_b);
  const size_t g0_boff =
      HAS_PREFIX ? (static_cast<size_t>(b) * static_cast<size_t>(gate_0_stride_b)) : 0;
  const size_t st_boff =
      EMIT_NORM ? (static_cast<size_t>(b) * static_cast<size_t>(scale_t_stride_b)) : 0;
  const size_t s0_boff = (HAS_PREFIX && EMIT_NORM)
      ? (static_cast<size_t>(b) * static_cast<size_t>(scale_0_stride_b))
      : 0;

  if constexpr (sizeof(T) == 2) {
    const unsigned long long elem_sz = PRECOMPUTED ? 4ull : 2ull;
    const unsigned long long mask_addr =
        reinterpret_cast<unsigned long long>(x) |
        reinterpret_cast<unsigned long long>(delta) |
        (reinterpret_cast<unsigned long long>(gate_t_raw) +
         static_cast<unsigned long long>(gt_boff) * elem_sz) |
        (HAS_PREFIX ? (reinterpret_cast<unsigned long long>(gate_0_raw) +
                       static_cast<unsigned long long>(g0_boff) * elem_sz)
                    : 0ull) |
        (EMIT_H ? reinterpret_cast<unsigned long long>(h_out) : 0ull) |
        (EMIT_NORM ? reinterpret_cast<unsigned long long>(norm_out) : 0ull) |
        (EMIT_NORM ? (reinterpret_cast<unsigned long long>(scale_t_raw) +
                      static_cast<unsigned long long>(st_boff) * elem_sz)
                   : 0ull) |
        ((HAS_PREFIX && EMIT_NORM)
             ? (reinterpret_cast<unsigned long long>(scale_0_raw) +
                static_cast<unsigned long long>(s0_boff) * elem_sz)
             : 0ull);
    const bool vec8 = (C <= 4096) && ((C & 7) == 0) && ((mask_addr & 15ull) == 0ull);

    if (vec8) {
      const int C8 = C >> 3;
      const int i0 = (C == 4096) ? (tid * 2) : tid;
      const int i1 = (C == 4096) ? (tid * 2 + 1) : (tid + 256);
      const bool e0 = (i0 < C8);
      const bool e1 = (i1 < C8);

      const uint4* x8 = reinterpret_cast<const uint4*>(x);
      const uint4* d8 = reinterpret_cast<const uint4*>(delta);
      uint4* h8 = EMIT_H ? reinterpret_cast<uint4*>(h_out) : nullptr;
      uint4* n8 = EMIT_NORM ? reinterpret_cast<uint4*>(norm_out) : nullptr;

      for (long long s = static_cast<long long>(blockIdx.x);
           s < static_cast<long long>(S);
           s += static_cast<long long>(gridDim.x)) {
        const size_t row8 =
            (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
            static_cast<size_t>(C8);
        const bool use_prefix = HAS_PREFIX && (s < prefix_len);
        const void* g_raw = use_prefix ? gate_0_raw : gate_t_raw;
        const size_t g_boff = use_prefix ? g0_boff : gt_boff;

        float v0[8];
        float v1[8];
        float sum = 0.0f;

        if (e0) {
          qi21_gated_add_vec8<T, PRECOMPUTED, EMIT_H, EMIT_NORM>(
              x8, d8, g_raw, g_boff, h8, row8, i0, v0, sum);
        }
        if (e1) {
          qi21_gated_add_vec8<T, PRECOMPUTED, EMIT_H, EMIT_NORM>(
              x8, d8, g_raw, g_boff, h8, row8, i1, v1, sum);
        }

        if constexpr (!EMIT_NORM) {
          continue;
        }

        const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * inv_c;

        float vsq = 0.0f;
        if (e0) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v0[k] -= mean;
            vsq += v0[k] * v0[k];
          }
        }
        if (e1) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v1[k] -= mean;
            vsq += v1[k] * v1[k];
          }
        }

        const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * inv_c;
        const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);
        const void* sc_raw = use_prefix ? scale_0_raw : scale_t_raw;
        const size_t sc_boff = use_prefix ? s0_boff : st_boff;

        if (e0) qi21_store_mod_vec8<T, PRECOMPUTED>(v0, sc_raw, sc_boff, i0, inv_std, n8, row8);
        if (e1) qi21_store_mod_vec8<T, PRECOMPUTED>(v1, sc_raw, sc_boff, i1, inv_std, n8, row8);

        if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
          __syncthreads();
        }
      }
      return;
    }
  } else {
)cuda"
R"cuda(
    const unsigned long long mask_addr =
        reinterpret_cast<unsigned long long>(x) |
        reinterpret_cast<unsigned long long>(delta) |
        (reinterpret_cast<unsigned long long>(gate_t_raw) +
         static_cast<unsigned long long>(gt_boff) * 4ull) |
        (HAS_PREFIX ? (reinterpret_cast<unsigned long long>(gate_0_raw) +
                       static_cast<unsigned long long>(g0_boff) * 4ull)
                    : 0ull) |
        (EMIT_H ? reinterpret_cast<unsigned long long>(h_out) : 0ull) |
        (EMIT_NORM ? reinterpret_cast<unsigned long long>(norm_out) : 0ull) |
        (EMIT_NORM ? (reinterpret_cast<unsigned long long>(scale_t_raw) +
                      static_cast<unsigned long long>(st_boff) * 4ull)
                   : 0ull) |
        ((HAS_PREFIX && EMIT_NORM)
             ? (reinterpret_cast<unsigned long long>(scale_0_raw) +
                static_cast<unsigned long long>(s0_boff) * 4ull)
             : 0ull);
    const bool vec4 = (C <= 4096) && ((C & 3) == 0) && ((mask_addr & 15ull) == 0ull);

    if (vec4) {
      const int C4 = C >> 2;
      const int idxs[4] = {tid, tid + 256, tid + 512, tid + 768};
      const float4* x4 = reinterpret_cast<const float4*>(x);
      const float4* d4 = reinterpret_cast<const float4*>(delta);
      float4* h4 = EMIT_H ? reinterpret_cast<float4*>(h_out) : nullptr;
      float4* n4 = EMIT_NORM ? reinterpret_cast<float4*>(norm_out) : nullptr;

      for (long long s = static_cast<long long>(blockIdx.x);
           s < static_cast<long long>(S);
           s += static_cast<long long>(gridDim.x)) {
        const size_t row4 =
            (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
            static_cast<size_t>(C4);
        const bool use_prefix = HAS_PREFIX && (s < prefix_len);
        const float4* g4 = use_prefix
            ? reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(gate_0_raw) + g0_boff)
            : reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(gate_t_raw) + gt_boff);

        float4 v[4];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (idxs[j] < C4) {
            const float4 xv = x4[row4 + idxs[j]];
            const float4 dv = d4[row4 + idxs[j]];
            const float4 gr = g4[idxs[j]];
            const float4 gv = PRECOMPUTED
                ? gr
                : make_float4(tanhf(gr.x), tanhf(gr.y), tanhf(gr.z), tanhf(gr.w));
            const float4 ht = make_float4(
                xv.x + gv.x * dv.x,
                xv.y + gv.y * dv.y,
                xv.z + gv.z * dv.z,
                xv.w + gv.w * dv.w);
            if constexpr (EMIT_H) {
              h4[row4 + idxs[j]] = ht;
            }
            if constexpr (EMIT_NORM) {
              v[j] = ht;
              sum += (ht.x + ht.y) + (ht.z + ht.w);
            }
          }
        }

        if constexpr (!EMIT_NORM) {
          continue;
        }

        const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * inv_c;
        float vsq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (idxs[j] < C4) {
            v[j].x -= mean; v[j].y -= mean; v[j].z -= mean; v[j].w -= mean;
            vsq += (v[j].x * v[j].x + v[j].y * v[j].y) +
                   (v[j].z * v[j].z + v[j].w * v[j].w);
          }
        }
        const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * inv_c;
        const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);
        const float4* sc4 = use_prefix
            ? reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(scale_0_raw) + s0_boff)
            : reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(scale_t_raw) + st_boff);
        const float add_one = PRECOMPUTED ? 0.0f : 1.0f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (idxs[j] < C4) {
            const float4 sc = sc4[idxs[j]];
            n4[row4 + idxs[j]] = make_float4(
                (v[j].x * inv_std) * (sc.x + add_one),
                (v[j].y * inv_std) * (sc.y + add_one),
                (v[j].z * inv_std) * (sc.z + add_one),
                (v[j].w * inv_std) * (sc.w + add_one));
          }
        }

        if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
          __syncthreads();
        }
      }
      return;
    }
  }
)cuda"
R"cuda(
  // General scalar fallback for C > 4096 or unaligned/non-vectorizable C.
  for (long long s = static_cast<long long>(blockIdx.x);
       s < static_cast<long long>(S);
       s += static_cast<long long>(gridDim.x)) {
    const size_t row =
        (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
        static_cast<size_t>(C);
    const bool use_prefix = HAS_PREFIX && (s < prefix_len);
    const void* g_raw = use_prefix ? gate_0_raw : gate_t_raw;
    const size_t g_boff = use_prefix ? g0_boff : gt_boff;

    float sum = 0.0f;
    for (long long c = tid; c < C; c += 256) {
      const float gv = qi21_load_gate_scalar<T, PRECOMPUTED>(g_raw, g_boff, static_cast<int>(c));
      const T ht = qi21_from_f32<T>(
          qi21_to_f32<T>(x[row + static_cast<size_t>(c)]) +
          gv * qi21_to_f32<T>(delta[row + static_cast<size_t>(c)]));
      if constexpr (EMIT_H) {
        h_out[row + static_cast<size_t>(c)] = ht;
      }
      if constexpr (EMIT_NORM) {
        sum += qi21_to_f32<T>(ht);
      }
    }

    if constexpr (!EMIT_NORM) {
      continue;
    }

    const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * inv_c;

    float vsq = 0.0f;
    for (long long c = tid; c < C; c += 256) {
      float hf;
      if constexpr (EMIT_H) {
        hf = qi21_to_f32<T>(h_out[row + static_cast<size_t>(c)]);
      } else {
        const float gv = qi21_load_gate_scalar<T, PRECOMPUTED>(g_raw, g_boff, static_cast<int>(c));
        hf = qi21_to_f32<T>(qi21_from_f32<T>(
            qi21_to_f32<T>(x[row + static_cast<size_t>(c)]) +
            gv * qi21_to_f32<T>(delta[row + static_cast<size_t>(c)])));
      }
      const float d = hf - mean;
      vsq += d * d;
    }
    const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * inv_c;
    const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);

    for (long long c = tid; c < C; c += 256) {
      float hf;
      if constexpr (EMIT_H) {
        hf = qi21_to_f32<T>(h_out[row + static_cast<size_t>(c)]);
      } else {
        const float gv = qi21_load_gate_scalar<T, PRECOMPUTED>(g_raw, g_boff, static_cast<int>(c));
        hf = qi21_to_f32<T>(qi21_from_f32<T>(
            qi21_to_f32<T>(x[row + static_cast<size_t>(c)]) +
            gv * qi21_to_f32<T>(delta[row + static_cast<size_t>(c)])));
      }
      float scv;
      if constexpr (PRECOMPUTED) {
        const float* scf = use_prefix
            ? (reinterpret_cast<const float*>(scale_0_raw) + s0_boff)
            : (reinterpret_cast<const float*>(scale_t_raw) + st_boff);
        scv = scf[c];
      } else {
        const T* sc = use_prefix
            ? (reinterpret_cast<const T*>(scale_0_raw) + s0_boff)
            : (reinterpret_cast<const T*>(scale_t_raw) + st_boff);
        scv = qi21_to_f32<T>(sc[c]) + 1.0f;
      }
      norm_out[row + static_cast<size_t>(c)] =
          qi21_from_f32<T>(((hf - mean) * inv_std) * scv);
    }

    if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
      __syncthreads();
    }
  }
}

// ============================================================================
// 4. Fast Tanh-Gated Add + Scale-Only AdaLN + LN + Per-64 INT8 Quantize
)cuda"
R"cuda(
//    (`qi21_tanh_gated_add_ln_mod_4096_i8`)
//    BF16, C == 4096. Row-major contiguous CUDA INT8 layout:
//      out_xq:   signed char [B * S, 4096]
//      out_x_sc: float       [B * S, 64]
//    Grid: (min(S, 1048576), B, 1), Block: (256, 1, 1).
// ============================================================================

template <bool HAS_PREFIX, bool PRECOMPUTED, bool EMIT_H, bool EMIT_M>
__global__ __launch_bounds__(256) void qi21_tanh_gated_add_ln_mod_4096_i8(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ delta,
    const void* __restrict__ gate_t_raw,
    const void* __restrict__ gate_0_raw,
    const void* __restrict__ scale_t_raw,
    const void* __restrict__ scale_0_raw,
    nv_bfloat16* __restrict__ h_out,
    nv_bfloat16* __restrict__ out_m,
    signed char* __restrict__ out_xq,
    float* __restrict__ out_x_sc,
    int B,
    int S,
    int prefix_len,
    int gate_t_stride_b,
    int gate_0_stride_b,
    int scale_t_stride_b,
    int scale_0_stride_b,
    float eps) {
  constexpr float kInvC = 1.0f / 4096.0f;

  const int b = static_cast<int>(blockIdx.y);
  if (b >= B || static_cast<long long>(blockIdx.x) >= static_cast<long long>(S)) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i0 = tid * 2;
  const int i1 = i0 + 1;
  const int f0 = tid * 4;
  const int g64 = tid >> 2;
  const bool is_leader = ((tid & 3) == 0);

  __shared__ float smem_sum[8];
  __shared__ float smem_var[8];

  const size_t gt_boff = static_cast<size_t>(b) * static_cast<size_t>(gate_t_stride_b);
  const size_t g0_boff =
      HAS_PREFIX ? (static_cast<size_t>(b) * static_cast<size_t>(gate_0_stride_b)) : 0;
  const size_t st_boff = static_cast<size_t>(b) * static_cast<size_t>(scale_t_stride_b);
  const size_t s0_boff =
      HAS_PREFIX ? (static_cast<size_t>(b) * static_cast<size_t>(scale_0_stride_b)) : 0;

  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  const uint4* d8 = reinterpret_cast<const uint4*>(delta);
  uint4* h8 = EMIT_H ? reinterpret_cast<uint4*>(h_out) : nullptr;
  uint4* out_m8 = EMIT_M ? reinterpret_cast<uint4*>(out_m) : nullptr;
  uint4* xq16 = reinterpret_cast<uint4*>(out_xq);

  for (long long s = static_cast<long long>(blockIdx.x);
       s < static_cast<long long>(S);
       s += static_cast<long long>(gridDim.x)) {
    const size_t m = static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s);
    const size_t row8 = m * 512;
    const bool use_prefix = HAS_PREFIX && (s < prefix_len);

    const uint4 ux0 = x8[row8 + static_cast<size_t>(i0)];
    const uint4 ux1 = x8[row8 + static_cast<size_t>(i1)];
    const uint4 ud0 = d8[row8 + static_cast<size_t>(i0)];
    const uint4 ud1 = d8[row8 + static_cast<size_t>(i1)];
    const __nv_bfloat162* px0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
    const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);
    const __nv_bfloat162* pd0 = reinterpret_cast<const __nv_bfloat162*>(&ud0);
    const __nv_bfloat162* pd1 = reinterpret_cast<const __nv_bfloat162*>(&ud1);

    float gv[16];
    if constexpr (PRECOMPUTED) {
      const float4* gf = use_prefix
          ? reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(gate_0_raw) + g0_boff)
          : reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(gate_t_raw) + gt_boff);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 g4 = gf[f0 + k];
        gv[k * 4 + 0] = g4.x;
        gv[k * 4 + 1] = g4.y;
        gv[k * 4 + 2] = g4.z;
        gv[k * 4 + 3] = g4.w;
      }
    } else {
      const uint4* g8 = use_prefix
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(gate_0_raw) + g0_boff)
          : reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(gate_t_raw) + gt_boff);
      const uint4 ug0 = g8[i0];
      const uint4 ug1 = g8[i1];
      const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&ug0);
      const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&ug1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(pg0[k]);
        gv[k * 2] = tanhf(a.x);
        gv[k * 2 + 1] = tanhf(a.y);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(pg1[k]);
        gv[8 + k * 2] = tanhf(a.x);
        gv[8 + k * 2 + 1] = tanhf(a.y);
      }
    }

    nv_bfloat16 ht[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(px0[k]);
      const float2 df = __bfloat1622float2(pd0[k]);
      ht[k * 2] = __float2bfloat16(xf.x + gv[k * 2] * df.x);
      ht[k * 2 + 1] = __float2bfloat16(xf.y + gv[k * 2 + 1] * df.y);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(px1[k]);
      const float2 df = __bfloat1622float2(pd1[k]);
      ht[8 + k * 2] = __float2bfloat16(xf.x + gv[8 + k * 2] * df.x);
      ht[8 + k * 2 + 1] = __float2bfloat16(xf.y + gv[8 + k * 2 + 1] * df.y);
    }

    if constexpr (EMIT_H) {
      uint4 uh0, uh1;
      nv_bfloat16* eh0 = reinterpret_cast<nv_bfloat16*>(&uh0);
      nv_bfloat16* eh1 = reinterpret_cast<nv_bfloat16*>(&uh1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        eh0[k] = ht[k];
        eh1[k] = ht[8 + k];
      }
      h8[row8 + static_cast<size_t>(i0)] = uh0;
      h8[row8 + static_cast<size_t>(i1)] = uh1;
    }

    float v[16];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] = __bfloat162float(ht[k]);
      sum += v[k];
    }

    const float mean = qi21_block256_sum(sum, smem_sum, lane, warp) * kInvC;

    float vsq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] -= mean;
      vsq += v[k] * v[k];
    }

    const float var = qi21_block256_sum(vsq, smem_var, lane, warp) * kInvC;
    const float inv_std = rsqrtf(qi21_clamp_var(var) + eps);

    float sc[16];
    if constexpr (PRECOMPUTED) {
      const float4* scf = use_prefix
          ? reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_0_raw) + s0_boff)
          : reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_t_raw) + st_boff);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 s4 = scf[f0 + k];
        sc[k * 4 + 0] = s4.x;
        sc[k * 4 + 1] = s4.y;
        sc[k * 4 + 2] = s4.z;
        sc[k * 4 + 3] = s4.w;
      }
    } else {
      const uint4* sc8 = use_prefix
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_0_raw) + s0_boff)
          : reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_t_raw) + st_boff);
      const uint4 us0 = sc8[i0];
      const uint4 us1 = sc8[i1];
      const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&us0);
      const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&us1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s0[k]);
        sc[k * 2] = a.x + 1.0f;
        sc[k * 2 + 1] = a.y + 1.0f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s1[k]);
        sc[8 + k * 2] = a.x + 1.0f;
        sc[8 + k * 2 + 1] = a.y + 1.0f;
      }
    }

    nv_bfloat16 bf[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      bf[k] = __float2bfloat16((v[k] * inv_std) * sc[k]);
    }

    if constexpr (EMIT_M) {
      uint4 uo0, uo1;
      nv_bfloat16* e0 = reinterpret_cast<nv_bfloat16*>(&uo0);
      nv_bfloat16* e1 = reinterpret_cast<nv_bfloat16*>(&uo1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        e0[k] = bf[k];
        e1[k] = bf[8 + k];
      }
      out_m8[row8 + static_cast<size_t>(i0)] = uo0;
      out_m8[row8 + static_cast<size_t>(i1)] = uo1;
    }

    uint4 xq_val;
    float sc_val = 0.0f;
    qi21_quantize_4lane_bf16(bf, is_leader, xq_val, sc_val);
    xq16[m * 256 + static_cast<size_t>(tid)] = xq_val;
    if (is_leader) {
      out_x_sc[m * 64 + static_cast<size_t>(g64)] = sc_val;
    }

    if (s + static_cast<long long>(gridDim.x) < static_cast<long long>(S)) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5. Single-Stream QKV Split + QK RMSNorm + Interleaved FP32 3D RoPE + BHSD +
//    Optional Prefix KV Splice (`qi21_qkv_norm_rope`)
//    0 barriers, 0 SMEM: 4 warps = 4 heads/CTA.
//    Grid: (S_prefix + S, ceil(H / 4), B), Block: (128, 1, 1).
// ============================================================================

template <typename T, bool HAS_PREFIX>
__global__ __launch_bounds__(128) void qi21_qkv_norm_rope(
    const T* __restrict__ qkv,
    const T* __restrict__ norm_q_w,
    const T* __restrict__ norm_k_w,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    const T* __restrict__ prefix_k,
    const T* __restrict__ prefix_v,
    T* __restrict__ out_q,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int B,
    int H,
    int D,
    int S,
    int S_prefix,
    float eps) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long t = static_cast<long long>(blockIdx.x);
  const long long h = static_cast<long long>(blockIdx.y) * 4 + warp;
  const int b = static_cast<int>(blockIdx.z);
  const long long s_pre = HAS_PREFIX ? static_cast<long long>(S_prefix) : 0ll;
  const long long S_kv = s_pre + static_cast<long long>(S);

  if (h >= H || t >= S_kv || b >= B) {
    return;
  }

  const size_t kv_out_off =
      ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
           static_cast<size_t>(S_kv) +
       static_cast<size_t>(t)) *
      static_cast<size_t>(D);
  T* k_out = out_k + kv_out_off;
  T* v_out = out_v + kv_out_off;

  if constexpr (HAS_PREFIX) {
    if (t < s_pre) {
      const size_t pre_off =
          ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
               static_cast<size_t>(s_pre) +
           static_cast<size_t>(t)) *
          static_cast<size_t>(D);
      const T* pk_in = prefix_k + pre_off;
      const T* pv_in = prefix_v + pre_off;
      using Vec4 = typename Qi21Vec4<T>::type;
      constexpr unsigned long long kAlignMask = sizeof(Vec4) - 1ull;
      if (D == 128 &&
          (((reinterpret_cast<unsigned long long>(pk_in) |
             reinterpret_cast<unsigned long long>(pv_in) |
             reinterpret_cast<unsigned long long>(k_out) |
             reinterpret_cast<unsigned long long>(v_out)) &
            kAlignMask) == 0ull)) {
        reinterpret_cast<Vec4*>(k_out)[lane] =
            reinterpret_cast<const Vec4*>(pk_in)[lane];
        reinterpret_cast<Vec4*>(v_out)[lane] =
            reinterpret_cast<const Vec4*>(pv_in)[lane];
      } else {
        for (int d = lane; d < D; d += 32) {
          k_out[d] = pk_in[d];
          v_out[d] = pv_in[d];
        }
      }
      return;
    }
  }

  const long long s = t - s_pre;
  const size_t hd = static_cast<size_t>(H) * static_cast<size_t>(D);
  const size_t qkv_tok_off =
      (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
      (3 * hd);
  const T* q_in = qkv + qkv_tok_off + static_cast<size_t>(h) * static_cast<size_t>(D);
  const T* k_in = q_in + hd;
  const T* v_in = k_in + hd;

  const size_t q_out_off =
      ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
           static_cast<size_t>(S) +
       static_cast<size_t>(s)) *
      static_cast<size_t>(D);
  T* q_out = out_q + q_out_off;

  const int half_d = D >> 1;
  const size_t cs_off = static_cast<size_t>(s) * static_cast<size_t>(half_d);
  const float* cos_row = cos_arr + cs_off;
  const float* sin_row = sin_arr + cs_off;

  using Vec4 = typename Qi21Vec4<T>::type;
  constexpr unsigned long long kAlignMask = sizeof(Vec4) - 1ull;
  if (D == 128 &&
      (((reinterpret_cast<unsigned long long>(q_in) |
         reinterpret_cast<unsigned long long>(k_in) |
         reinterpret_cast<unsigned long long>(v_in) |
         reinterpret_cast<unsigned long long>(norm_q_w) |
         reinterpret_cast<unsigned long long>(norm_k_w) |
         reinterpret_cast<unsigned long long>(q_out) |
         reinterpret_cast<unsigned long long>(k_out) |
         reinterpret_cast<unsigned long long>(v_out)) &
        kAlignMask) == 0ull) &&
      (((reinterpret_cast<unsigned long long>(cos_row) |
         reinterpret_cast<unsigned long long>(sin_row)) &
        7ull) == 0ull)) {
    const Vec4 qv_raw = reinterpret_cast<const Vec4*>(q_in)[lane];
    const Vec4 kv_raw = reinterpret_cast<const Vec4*>(k_in)[lane];
    const Vec4 vv_raw = reinterpret_cast<const Vec4*>(v_in)[lane];
    const Vec4 qw_raw = reinterpret_cast<const Vec4*>(norm_q_w)[lane];
    const Vec4 kw_raw = reinterpret_cast<const Vec4*>(norm_k_w)[lane];
    const float2 c2 = reinterpret_cast<const float2*>(cos_row)[lane];
    const float2 s2 = reinterpret_cast<const float2*>(sin_row)[lane];

    // Q RMSNorm + interleaved FP32 RoPE
    {
      const T* qe = reinterpret_cast<const T*>(&qv_raw);
      const T* we = reinterpret_cast<const T*>(&qw_raw);
      float qf[4];
      float qsq = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qf[k] = qi21_to_f32<T>(qe[k]);
        qsq += qf[k] * qf[k];
      }
      const float q_inv = rsqrtf(qi21_warp_sum(qsq) * (1.0f / 128.0f) + eps);
      float qn[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const T scaled = qi21_from_f32<T>(qf[k] * q_inv);
        const T normed = qi21_from_f32<T>(qi21_to_f32<T>(scaled) * qi21_to_f32<T>(we[k]));
        qn[k] = qi21_to_f32<T>(normed);
      }
      float y0, y1, y2, y3;
      qi21_rope_pair(qn[0], qn[1], c2.x, s2.x, y0, y1);
      qi21_rope_pair(qn[2], qn[3], c2.y, s2.y, y2, y3);
      Vec4 qo;
      T* oe = reinterpret_cast<T*>(&qo);
      oe[0] = qi21_from_f32<T>(y0);
      oe[1] = qi21_from_f32<T>(y1);
      oe[2] = qi21_from_f32<T>(y2);
      oe[3] = qi21_from_f32<T>(y3);
      reinterpret_cast<Vec4*>(q_out)[lane] = qo;
    }

    // K RMSNorm + interleaved FP32 RoPE
    {
      const T* ke = reinterpret_cast<const T*>(&kv_raw);
      const T* we = reinterpret_cast<const T*>(&kw_raw);
      float kf[4];
      float ksq = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        kf[k] = qi21_to_f32<T>(ke[k]);
        ksq += kf[k] * kf[k];
      }
      const float k_inv = rsqrtf(qi21_warp_sum(ksq) * (1.0f / 128.0f) + eps);
      float kn[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const T scaled = qi21_from_f32<T>(kf[k] * k_inv);
        const T normed = qi21_from_f32<T>(qi21_to_f32<T>(scaled) * qi21_to_f32<T>(we[k]));
        kn[k] = qi21_to_f32<T>(normed);
      }
      float y0, y1, y2, y3;
      qi21_rope_pair(kn[0], kn[1], c2.x, s2.x, y0, y1);
      qi21_rope_pair(kn[2], kn[3], c2.y, s2.y, y2, y3);
      Vec4 ko;
      T* oe = reinterpret_cast<T*>(&ko);
      oe[0] = qi21_from_f32<T>(y0);
      oe[1] = qi21_from_f32<T>(y1);
      oe[2] = qi21_from_f32<T>(y2);
      oe[3] = qi21_from_f32<T>(y3);
      reinterpret_cast<Vec4*>(k_out)[lane] = ko;
    }

    // V direct copy
    reinterpret_cast<Vec4*>(v_out)[lane] = vv_raw;
    return;
  }

  // General 0-barrier warp-per-head fallback for any even D >= 2.
  const float inv_d = 1.0f / static_cast<float>(D);

  // Q RMSNorm + interleaved FP32 RoPE
  {
    float q_sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
      const float v = qi21_to_f32<T>(q_in[d]);
      q_sum += v * v;
    }
    const float q_inv = rsqrtf(qi21_warp_sum(q_sum) * inv_d + eps);
    for (int pair = lane; pair < half_d; pair += 32) {
      const int d0 = pair * 2;
      const T s0 = qi21_from_f32<T>(qi21_to_f32<T>(q_in[d0]) * q_inv);
      const T s1 = qi21_from_f32<T>(qi21_to_f32<T>(q_in[d0 + 1]) * q_inv);
      const float x0 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s0) * qi21_to_f32<T>(norm_q_w[d0])));
      const float x1 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s1) * qi21_to_f32<T>(norm_q_w[d0 + 1])));
      float y0, y1;
      qi21_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      q_out[d0] = qi21_from_f32<T>(y0);
      q_out[d0 + 1] = qi21_from_f32<T>(y1);
    }
  }

  // K RMSNorm + interleaved FP32 RoPE
  {
    float k_sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
      const float v = qi21_to_f32<T>(k_in[d]);
      k_sum += v * v;
    }
    const float k_inv = rsqrtf(qi21_warp_sum(k_sum) * inv_d + eps);
    for (int pair = lane; pair < half_d; pair += 32) {
      const int d0 = pair * 2;
      const T s0 = qi21_from_f32<T>(qi21_to_f32<T>(k_in[d0]) * k_inv);
      const T s1 = qi21_from_f32<T>(qi21_to_f32<T>(k_in[d0 + 1]) * k_inv);
      const float x0 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s0) * qi21_to_f32<T>(norm_k_w[d0])));
      const float x1 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s1) * qi21_to_f32<T>(norm_k_w[d0 + 1])));
      float y0, y1;
      qi21_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      k_out[d0] = qi21_from_f32<T>(y0);
      k_out[d0 + 1] = qi21_from_f32<T>(y1);
    }
  }

  // V direct copy
  for (int d = lane; d < D; d += 32) {
    v_out[d] = v_in[d];
  }
}
)cuda"
R"cuda(
// ============================================================================
// 6. SDPA BHSD/BSHD [B, H, S, 128] (or pair x0/x1 [1, H, S, 128]) -> Per-64 INT8
//    (`qi21_bhsd_to_i8`)
//    Row-major contiguous CUDA INT8 layout:
//      out_xq:   signed char [M, H * 128]
//      out_x_sc: float       [M, H * 2]
//    where M = PAIR_MODE ? (2 * S) : (B * S).
//    Grid: (min(M, 1048576), ceil(H / 4), 1), Block: (128, 1, 1) (4 warps = 4 heads/CTA).
// ============================================================================

template <bool PAIR_MODE, bool IS_BSHD>
__global__ __launch_bounds__(128) void qi21_bhsd_to_i8(
    const nv_bfloat16* __restrict__ x0,
    const nv_bfloat16* __restrict__ x1,
    signed char* __restrict__ out_xq,
    float* __restrict__ out_x_sc,
    int B,
    int H,
    int S,
    int x1_is_bshd) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long h = static_cast<long long>(blockIdx.y) * 4 + warp;
  const long long M = PAIR_MODE
      ? (2ll * static_cast<long long>(S))
      : (static_cast<long long>(B) * static_cast<long long>(S));

  if (h >= H || static_cast<long long>(blockIdx.x) >= M) {
    return;
  }

  const bool is_leader = ((lane & 15) == 0);
  const int half_g = lane >> 4;

  for (long long m = static_cast<long long>(blockIdx.x); m < M;
       m += static_cast<long long>(gridDim.x)) {
    const nv_bfloat16* src_head;
    if constexpr (PAIR_MODE) {
      const bool use_x1 = (m >= S);
      const long long s = use_x1 ? (m - S) : m;
      const nv_bfloat16* base_ptr = use_x1 ? x1 : x0;
      const bool bshd = use_x1 ? (x1_is_bshd != 0) : IS_BSHD;
      const size_t head_idx = bshd
          ? (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h))
          : (static_cast<size_t>(h) * static_cast<size_t>(S) + static_cast<size_t>(s));
      src_head = base_ptr + head_idx * 128;
    } else {
      size_t head_idx;
      if constexpr (IS_BSHD) {
        head_idx = static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(h);
      } else {
        const long long b = (B == 1) ? 0ll : (m / S);
        const long long s = (B == 1) ? m : (m - b * S);
        head_idx =
            (static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                static_cast<size_t>(S) +
            static_cast<size_t>(s);
      }
      src_head = x0 + head_idx * 128;
    }

    const uint2 raw = reinterpret_cast<const uint2*>(src_head)[lane];
    unsigned int xq_val = 0u;
    float sc_val = 0.0f;
    qi21_quantize_16lane_bf4(raw, is_leader, xq_val, sc_val);

    const size_t dst_head =
        static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(h);
    reinterpret_cast<unsigned int*>(out_xq + dst_head * 128)[lane] = xq_val;
    if (is_leader) {
      out_x_sc[dst_head * 2 + static_cast<size_t>(half_g)] = sc_val;
    }
  }
}

// ============================================================================
// 7. Qwen3-VL LM Split Q/K/V + Per-Head QK-RMSNorm + Half-Split FP32 M-RoPE
)cuda"
R"cuda(
//    (`qi21_lm_qk_norm_mrope`)
//    0 barriers, 0 SMEM: 4 warps = 4 heads/CTA.
//    Grid: (L, ceil((h_q + h_kv) / 4), B), Block: (128, 1, 1).
// ============================================================================

template <typename T, bool FULL_TABLE>
__global__ __launch_bounds__(128) void qi21_lm_qk_norm_mrope(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const T* __restrict__ q_norm_w,
    const T* __restrict__ k_norm_w,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    T* __restrict__ out_q,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int B,
    int L,
    int h_q,
    int h_kv,
    int D,
    int cos_batched,
    long long q_batch_stride,
    long long q_row_stride,
    long long k_batch_stride,
    long long k_row_stride,
    long long v_batch_stride,
    long long v_row_stride,
    float eps) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int l = static_cast<int>(blockIdx.x);
  const long long h_idx = static_cast<long long>(blockIdx.y) * 4 + warp;
  const int b = static_cast<int>(blockIdx.z);
  const long long total_heads = static_cast<long long>(h_q) + static_cast<long long>(h_kv);

  if (h_idx >= total_heads || l >= L || b >= B) {
    return;
  }

  const int half_d = D >> 1;
  const int cs_cols = FULL_TABLE ? D : half_d;
  const size_t cos_b = (cos_batched != 0) ? static_cast<size_t>(b) : 0;
  const size_t cos_off =
      (cos_b * static_cast<size_t>(L) + static_cast<size_t>(l)) * static_cast<size_t>(cs_cols);
  const float* cos_row = cos_arr + cos_off;
  const float* sin_row = sin_arr + cos_off;

  const bool is_q = (h_idx < h_q);
  const long long h_local = is_q ? h_idx : (h_idx - h_q);
  const int H_stream = is_q ? h_q : h_kv;

  const size_t in_off = is_q
      ? (static_cast<size_t>(b) * static_cast<size_t>(q_batch_stride) +
         static_cast<size_t>(l) * static_cast<size_t>(q_row_stride) +
         static_cast<size_t>(h_local) * static_cast<size_t>(D))
      : (static_cast<size_t>(b) * static_cast<size_t>(k_batch_stride) +
         static_cast<size_t>(l) * static_cast<size_t>(k_row_stride) +
         static_cast<size_t>(h_local) * static_cast<size_t>(D));
  const size_t out_off =
      ((static_cast<size_t>(b) * static_cast<size_t>(H_stream) + static_cast<size_t>(h_local)) *
           static_cast<size_t>(L) +
       static_cast<size_t>(l)) *
      static_cast<size_t>(D);

  const T* x_in = (is_q ? q : k) + in_off;
  const T* w_in = is_q ? q_norm_w : k_norm_w;
  T* x_out = (is_q ? out_q : out_k) + out_off;

  using Vec2 = typename Qi21Vec2<T>::type;
  using Vec4 = typename Qi21Vec4<T>::type;
  constexpr unsigned long long kAlign2 = sizeof(Vec2) - 1ull;
  if (D == 128 &&
      (((reinterpret_cast<unsigned long long>(x_in) |
         reinterpret_cast<unsigned long long>(w_in) |
         reinterpret_cast<unsigned long long>(x_out)) &
        kAlign2) == 0ull) &&
      (((reinterpret_cast<unsigned long long>(cos_row) |
         reinterpret_cast<unsigned long long>(sin_row)) &
        7ull) == 0ull)) {
    const int d_lo = lane * 2;
    const int d_hi = 64 + d_lo;
    const Vec2 lo_raw = *reinterpret_cast<const Vec2*>(x_in + d_lo);
    const Vec2 hi_raw = *reinterpret_cast<const Vec2*>(x_in + d_hi);
    const T* lo_e = reinterpret_cast<const T*>(&lo_raw);
    const T* hi_e = reinterpret_cast<const T*>(&hi_raw);

    const float lo0 = qi21_to_f32<T>(lo_e[0]);
    const float lo1 = qi21_to_f32<T>(lo_e[1]);
    const float hi0 = qi21_to_f32<T>(hi_e[0]);
    const float hi1 = qi21_to_f32<T>(hi_e[1]);
    const float sq = (lo0 * lo0 + lo1 * lo1) + (hi0 * hi0 + hi1 * hi1);
    const float inv_rms = rsqrtf(qi21_warp_sum(sq) * (1.0f / 128.0f) + eps);

    const Vec2 wlo_raw = *reinterpret_cast<const Vec2*>(w_in + d_lo);
    const Vec2 whi_raw = *reinterpret_cast<const Vec2*>(w_in + d_hi);
    const T* wlo_e = reinterpret_cast<const T*>(&wlo_raw);
    const T* whi_e = reinterpret_cast<const T*>(&whi_raw);

    const float n_lo0 = qi21_to_f32<T>(qi21_from_f32<T>(
        qi21_to_f32<T>(qi21_from_f32<T>(lo0 * inv_rms)) * qi21_to_f32<T>(wlo_e[0])));
    const float n_lo1 = qi21_to_f32<T>(qi21_from_f32<T>(
        qi21_to_f32<T>(qi21_from_f32<T>(lo1 * inv_rms)) * qi21_to_f32<T>(wlo_e[1])));
    const float n_hi0 = qi21_to_f32<T>(qi21_from_f32<T>(
        qi21_to_f32<T>(qi21_from_f32<T>(hi0 * inv_rms)) * qi21_to_f32<T>(whi_e[0])));
    const float n_hi1 = qi21_to_f32<T>(qi21_from_f32<T>(
        qi21_to_f32<T>(qi21_from_f32<T>(hi1 * inv_rms)) * qi21_to_f32<T>(whi_e[1])));

    const float2 c_lo = *reinterpret_cast<const float2*>(cos_row + d_lo);
    const float2 s_lo = *reinterpret_cast<const float2*>(sin_row + d_lo);
    const float2 c_hi =
        FULL_TABLE ? *reinterpret_cast<const float2*>(cos_row + d_hi) : c_lo;
    const float2 s_hi =
        FULL_TABLE ? *reinterpret_cast<const float2*>(sin_row + d_hi) : s_lo;

    float o_lo0, o_hi0, o_lo1, o_hi1;
    qi21_lm_mrope_pair(n_lo0, n_hi0, c_lo.x, s_lo.x, c_hi.x, s_hi.x, o_lo0, o_hi0);
    qi21_lm_mrope_pair(n_lo1, n_hi1, c_lo.y, s_lo.y, c_hi.y, s_hi.y, o_lo1, o_hi1);

    Vec2 out_lo_v, out_hi_v;
    T* olo_e = reinterpret_cast<T*>(&out_lo_v);
    T* ohi_e = reinterpret_cast<T*>(&out_hi_v);
    olo_e[0] = qi21_from_f32<T>(o_lo0);
    olo_e[1] = qi21_from_f32<T>(o_lo1);
    ohi_e[0] = qi21_from_f32<T>(o_hi0);
    ohi_e[1] = qi21_from_f32<T>(o_hi1);
    *reinterpret_cast<Vec2*>(x_out + d_lo) = out_lo_v;
    *reinterpret_cast<Vec2*>(x_out + d_hi) = out_hi_v;

    if (!is_q) {
      const size_t v_in_off =
          static_cast<size_t>(b) * static_cast<size_t>(v_batch_stride) +
          static_cast<size_t>(l) * static_cast<size_t>(v_row_stride) +
          static_cast<size_t>(h_local) * 128;
      const T* v_in = v + v_in_off;
      T* v_out = out_v + out_off;
      constexpr unsigned long long kAlign4 = sizeof(Vec4) - 1ull;
      if (((reinterpret_cast<unsigned long long>(v_in) |
            reinterpret_cast<unsigned long long>(v_out)) &
           kAlign4) == 0ull) {
        reinterpret_cast<Vec4*>(v_out)[lane] =
            reinterpret_cast<const Vec4*>(v_in)[lane];
      } else {
        for (int d = lane; d < 128; d += 32) {
          v_out[d] = v_in[d];
        }
      }
    }
    return;
  }

  // General 0-barrier path for any even D >= 2.
  const float inv_d = 1.0f / static_cast<float>(D);
  float sq = 0.0f;
  for (int d = lane; d < D; d += 32) {
    const float xv = qi21_to_f32<T>(x_in[d]);
    sq += xv * xv;
  }
  const float inv_rms = rsqrtf(qi21_warp_sum(sq) * inv_d + eps);

  for (int d = lane; d < half_d; d += 32) {
    const T s_lo_t = qi21_from_f32<T>(qi21_to_f32<T>(x_in[d]) * inv_rms);
    const T s_hi_t = qi21_from_f32<T>(qi21_to_f32<T>(x_in[d + half_d]) * inv_rms);
    const float n_lo = qi21_to_f32<T>(
        qi21_from_f32<T>(qi21_to_f32<T>(s_lo_t) * qi21_to_f32<T>(w_in[d])));
    const float n_hi = qi21_to_f32<T>(
        qi21_from_f32<T>(qi21_to_f32<T>(s_hi_t) * qi21_to_f32<T>(w_in[d + half_d])));
    const float c_lo = cos_row[d];
    const float s_lo = sin_row[d];
    const float c_hi = FULL_TABLE ? cos_row[d + half_d] : c_lo;
    const float s_hi = FULL_TABLE ? sin_row[d + half_d] : s_lo;
    float o_lo, o_hi;
    qi21_lm_mrope_pair(n_lo, n_hi, c_lo, s_lo, c_hi, s_hi, o_lo, o_hi);
    x_out[d] = qi21_from_f32<T>(o_lo);
    x_out[d + half_d] = qi21_from_f32<T>(o_hi);
  }

  if (!is_q) {
    const size_t v_in_off =
        static_cast<size_t>(b) * static_cast<size_t>(v_batch_stride) +
        static_cast<size_t>(l) * static_cast<size_t>(v_row_stride) +
        static_cast<size_t>(h_local) * static_cast<size_t>(D);
    const T* v_in = v + v_in_off;
    T* v_out = out_v + out_off;
    for (int d = lane; d < D; d += 32) {
      v_out[d] = v_in[d];
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 8. Vectorized Optional Bias + Tanh GELU Approx (`qi21_bias_gelu_approx`)
//    Grid: (ceil(N_vec / 256), min(M, 65535), 1), Block: (256, 1, 1).
//    Grid-stride on both x and y so any 2D launch covers all [M, N].
// ============================================================================

template <typename T, bool HAS_BIAS>
__global__ __launch_bounds__(256) void qi21_bias_gelu_approx(
    const T* __restrict__ x,
    const T* __restrict__ bias,
    T* __restrict__ out,
    long long M,
    int N) {
  const long long c_start =
      static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
      static_cast<long long>(threadIdx.x);
  const long long c_step =
      static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

  if constexpr (sizeof(T) == 2) {
    const bool vec8 =
        ((N & 7) == 0) &&
        (((reinterpret_cast<unsigned long long>(x) |
           reinterpret_cast<unsigned long long>(out) |
           (HAS_BIAS ? reinterpret_cast<unsigned long long>(bias) : 0ull)) &
          15ull) == 0ull);
    if (vec8) {
      const int N8 = N >> 3;
      const uint4* in8 = reinterpret_cast<const uint4*>(x);
      const uint4* b8 = HAS_BIAS ? reinterpret_cast<const uint4*>(bias) : nullptr;
      uint4* out8 = reinterpret_cast<uint4*>(out);

      for (long long c8 = c_start; c8 < N8; c8 += c_step) {
        float bv[8];
        if constexpr (HAS_BIAS) {
          const uint4 ub = b8[c8];
          const T* be = reinterpret_cast<const T*>(&ub);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            bv[k] = qi21_to_f32<T>(be[k]);
          }
        }
        for (long long r = static_cast<long long>(blockIdx.y); r < M;
             r += static_cast<long long>(gridDim.y)) {
          const size_t idx =
              static_cast<size_t>(r) * static_cast<size_t>(N8) + static_cast<size_t>(c8);
          const uint4 ux = in8[idx];
          const T* xe = reinterpret_cast<const T*>(&ux);
          uint4 uo;
          T* oe = reinterpret_cast<T*>(&uo);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float v = HAS_BIAS ? (qi21_to_f32<T>(xe[k]) + bv[k]) : qi21_to_f32<T>(xe[k]);
            oe[k] = qi21_from_f32<T>(qi21_gelu_approx(v));
          }
          out8[idx] = uo;
        }
      }
      return;
    }
  } else {
    const bool vec4 =
        ((N & 3) == 0) &&
        (((reinterpret_cast<unsigned long long>(x) |
           reinterpret_cast<unsigned long long>(out) |
           (HAS_BIAS ? reinterpret_cast<unsigned long long>(bias) : 0ull)) &
          15ull) == 0ull);
    if (vec4) {
      const int N4 = N >> 2;
      const float4* in4 = reinterpret_cast<const float4*>(x);
      const float4* b4 = HAS_BIAS ? reinterpret_cast<const float4*>(bias) : nullptr;
      float4* out4 = reinterpret_cast<float4*>(out);

      for (long long c4 = c_start; c4 < N4; c4 += c_step) {
        const float4 bv =
            HAS_BIAS ? b4[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (long long r = static_cast<long long>(blockIdx.y); r < M;
             r += static_cast<long long>(gridDim.y)) {
          const size_t idx =
              static_cast<size_t>(r) * static_cast<size_t>(N4) + static_cast<size_t>(c4);
          const float4 xv = in4[idx];
          out4[idx] = make_float4(
              qi21_gelu_approx(HAS_BIAS ? (xv.x + bv.x) : xv.x),
              qi21_gelu_approx(HAS_BIAS ? (xv.y + bv.y) : xv.y),
              qi21_gelu_approx(HAS_BIAS ? (xv.z + bv.z) : xv.z),
              qi21_gelu_approx(HAS_BIAS ? (xv.w + bv.w) : xv.w));
        }
      }
      return;
    }
  }

  for (long long c = c_start; c < N; c += c_step) {
    const float bv = HAS_BIAS ? qi21_to_f32<T>(bias[c]) : 0.0f;
    for (long long r = static_cast<long long>(blockIdx.y); r < M;
         r += static_cast<long long>(gridDim.y)) {
      const size_t idx =
          static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(c);
      const float v = HAS_BIAS ? (qi21_to_f32<T>(x[idx]) + bv) : qi21_to_f32<T>(x[idx]);
      out[idx] = qi21_from_f32<T>(qi21_gelu_approx(v));
    }
  }
}

// ============================================================================
// 9. Fused VAE Optional Bias + Optional Residual + RMSNorm + Optional SiLU
)cuda"
R"cuda(
//    (`qi21_vae_rmsnorm_silu`)
//    - C <= 1152: 0-barrier warp-per-pixel fast path.
//      Launch Grid: (min(ceil(N / 4), 1048576), 1, 1), Block: (128, 1, 1) (4 warps).
//    - C > 1152:  CTA-per-pixel path.
//      Launch Grid: (min(N, 1048576), 1, 1), Block: (256, 1, 1) (8 warps).
// ============================================================================

template <typename T, bool HAS_BIAS, bool HAS_RES, bool APPLY_SILU, bool EMIT_H>
__global__ __launch_bounds__(256) void qi21_vae_rmsnorm_silu(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ bias,
    const T* __restrict__ res,
    T* __restrict__ h_out,
    T* __restrict__ out,
    long long N,
    int C,
    float eps) {
  const float inv_c = 1.0f / static_cast<float>(C);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (C <= 1152) {
    const int warps_per_blk = static_cast<int>(blockDim.x) >> 5;
    const long long row_start =
        static_cast<long long>(blockIdx.x) * static_cast<long long>(warps_per_blk) +
        static_cast<long long>(warp);
    const long long row_step =
        static_cast<long long>(gridDim.x) * static_cast<long long>(warps_per_blk);

    const unsigned long long align_mask =
        reinterpret_cast<unsigned long long>(x) |
        reinterpret_cast<unsigned long long>(gamma) |
        reinterpret_cast<unsigned long long>(out) |
        (HAS_BIAS ? reinterpret_cast<unsigned long long>(bias) : 0ull) |
        (HAS_RES ? reinterpret_cast<unsigned long long>(res) : 0ull) |
        (EMIT_H ? reinterpret_cast<unsigned long long>(h_out) : 0ull);

    if constexpr (sizeof(T) == 2) {
      if (((C & 7) == 0) && ((align_mask & 15ull) == 0ull)) {
        const int C8 = C >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        const uint4* g8 = reinterpret_cast<const uint4*>(gamma);
        const uint4* b8 = HAS_BIAS ? reinterpret_cast<const uint4*>(bias) : nullptr;
        const uint4* r8 = HAS_RES ? reinterpret_cast<const uint4*>(res) : nullptr;
        uint4* h8 = EMIT_H ? reinterpret_cast<uint4*>(h_out) : nullptr;
        uint4* o8 = reinterpret_cast<uint4*>(out);

        if (C8 <= 32) {
          const bool active = (lane < C8);
          float gf[8];
          float bf[8];
          if (active) {
            const uint4 ug = g8[lane];
            const T* ge = reinterpret_cast<const T*>(&ug);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              gf[j] = qi21_to_f32<T>(ge[j]);
            }
            if constexpr (HAS_BIAS) {
              const uint4 ub = b8[lane];
              const T* be = reinterpret_cast<const T*>(&ub);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                bf[j] = qi21_to_f32<T>(be[j]);
              }
            }
          }
          for (long long row = row_start; row < N; row += row_step) {
            const size_t base = static_cast<size_t>(row) * static_cast<size_t>(C8);
            float vf[8];
            float sq = 0.0f;
            if (active) {
              const uint4 ux = x8[base + static_cast<size_t>(lane)];
              const T* xe = reinterpret_cast<const T*>(&ux);
              uint4 ur;
              const T* re = nullptr;
              if constexpr (HAS_RES) {
                ur = r8[base + static_cast<size_t>(lane)];
                re = reinterpret_cast<const T*>(&ur);
              }
              uint4 uh;
              T* he = reinterpret_cast<T*>(&uh);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                float h = qi21_to_f32<T>(xe[j]);
                if constexpr (HAS_BIAS) h += bf[j];
                if constexpr (HAS_RES) h += qi21_to_f32<T>(re[j]);
                T ht = xe[j];
                if constexpr (HAS_BIAS || HAS_RES) {
                  ht = qi21_from_f32<T>(h);
                  h = qi21_to_f32<T>(ht);
                }
                he[j] = ht;
                vf[j] = h;
                sq += h * h;
              }
              if constexpr (EMIT_H) {
                h8[base + static_cast<size_t>(lane)] = uh;
              }
            }
            const float inv_rms = rsqrtf(qi21_warp_sum(sq) * inv_c + eps);
            if (active) {
              uint4 uo;
              T* oe = reinterpret_cast<T*>(&uo);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                float y = (vf[j] * inv_rms) * gf[j];
                if constexpr (APPLY_SILU) y = qi21_silu(y);
                oe[j] = qi21_from_f32<T>(y);
              }
              o8[base + static_cast<size_t>(lane)] = uo;
            }
          }
          return;
        }

        // 256 < C <= 1152 (C8 <= 144 -> at most 5 uint4s/lane, single pass).
        for (long long row = row_start; row < N; row += row_step) {
          const size_t base = static_cast<size_t>(row) * static_cast<size_t>(C8);
          uint4 h_buf[5];
          float sq = 0.0f;
#pragma unroll
          for (int k = 0; k < 5; ++k) {
            const int idx = lane + k * 32;
            if (idx < C8) {
              const uint4 ux = x8[base + static_cast<size_t>(idx)];
              const T* xe = reinterpret_cast<const T*>(&ux);
              uint4 ub, ur;
              const T* be = nullptr;
              const T* re = nullptr;
              if constexpr (HAS_BIAS) {
                ub = b8[idx];
                be = reinterpret_cast<const T*>(&ub);
              }
              if constexpr (HAS_RES) {
                ur = r8[base + static_cast<size_t>(idx)];
                re = reinterpret_cast<const T*>(&ur);
              }
              uint4 uh;
              T* he = reinterpret_cast<T*>(&uh);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                float h = qi21_to_f32<T>(xe[j]);
                if constexpr (HAS_BIAS) h += qi21_to_f32<T>(be[j]);
                if constexpr (HAS_RES) h += qi21_to_f32<T>(re[j]);
                T ht = xe[j];
                if constexpr (HAS_BIAS || HAS_RES) {
                  ht = qi21_from_f32<T>(h);
                  h = qi21_to_f32<T>(ht);
                }
                he[j] = ht;
                sq += h * h;
              }
              if constexpr (EMIT_H) {
                h8[base + static_cast<size_t>(idx)] = uh;
              }
              h_buf[k] = uh;
            }
          }
          const float inv_rms = rsqrtf(qi21_warp_sum(sq) * inv_c + eps);
#pragma unroll
          for (int k = 0; k < 5; ++k) {
            const int idx = lane + k * 32;
            if (idx < C8) {
              const T* he = reinterpret_cast<const T*>(&h_buf[k]);
              const uint4 ug = g8[idx];
              const T* ge = reinterpret_cast<const T*>(&ug);
              uint4 uo;
              T* oe = reinterpret_cast<T*>(&uo);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                float y = (qi21_to_f32<T>(he[j]) * inv_rms) * qi21_to_f32<T>(ge[j]);
                if constexpr (APPLY_SILU) y = qi21_silu(y);
                oe[j] = qi21_from_f32<T>(y);
              }
              o8[base + static_cast<size_t>(idx)] = uo;
            }
          }
        }
        return;
      }
    } else {
)cuda"
R"cuda(
      if (((C & 3) == 0) && ((align_mask & 15ull) == 0ull)) {
        const int C4 = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        const float4* b4 = HAS_BIAS ? reinterpret_cast<const float4*>(bias) : nullptr;
        const float4* r4 = HAS_RES ? reinterpret_cast<const float4*>(res) : nullptr;
        float4* h4 = EMIT_H ? reinterpret_cast<float4*>(h_out) : nullptr;
        float4* o4 = reinterpret_cast<float4*>(out);

        if (C4 <= 32) {
          const bool active = (lane < C4);
          const float4 gf = active ? g4[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          const float4 bf = (HAS_BIAS && active) ? b4[lane]
                                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (long long row = row_start; row < N; row += row_step) {
            const size_t base = static_cast<size_t>(row) * static_cast<size_t>(C4);
            float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sq = 0.0f;
            if (active) {
              hv = x4[base + static_cast<size_t>(lane)];
              if constexpr (HAS_BIAS) {
                hv.x += bf.x; hv.y += bf.y; hv.z += bf.z; hv.w += bf.w;
              }
              if constexpr (HAS_RES) {
                const float4 rv = r4[base + static_cast<size_t>(lane)];
                hv.x += rv.x; hv.y += rv.y; hv.z += rv.z; hv.w += rv.w;
              }
              if constexpr (EMIT_H) {
                h4[base + static_cast<size_t>(lane)] = hv;
              }
              sq = (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
            }
            const float inv_rms = rsqrtf(qi21_warp_sum(sq) * inv_c + eps);
            if (active) {
              float y0 = (hv.x * inv_rms) * gf.x;
              float y1 = (hv.y * inv_rms) * gf.y;
              float y2 = (hv.z * inv_rms) * gf.z;
              float y3 = (hv.w * inv_rms) * gf.w;
              if constexpr (APPLY_SILU) {
                y0 = qi21_silu(y0);
                y1 = qi21_silu(y1);
                y2 = qi21_silu(y2);
                y3 = qi21_silu(y3);
              }
              o4[base + static_cast<size_t>(lane)] = make_float4(y0, y1, y2, y3);
            }
          }
          return;
        }

        // 128 < C <= 1152 (C4 <= 288 -> at most 9 float4s/lane, single pass).
        for (long long row = row_start; row < N; row += row_step) {
          const size_t base = static_cast<size_t>(row) * static_cast<size_t>(C4);
          float4 h_buf[9];
          float sq = 0.0f;
#pragma unroll
          for (int k = 0; k < 9; ++k) {
            const int idx = lane + k * 32;
            if (idx < C4) {
              float4 hv = x4[base + static_cast<size_t>(idx)];
              if constexpr (HAS_BIAS) {
                const float4 bv = b4[idx];
                hv.x += bv.x; hv.y += bv.y; hv.z += bv.z; hv.w += bv.w;
              }
              if constexpr (HAS_RES) {
                const float4 rv = r4[base + static_cast<size_t>(idx)];
                hv.x += rv.x; hv.y += rv.y; hv.z += rv.z; hv.w += rv.w;
              }
              if constexpr (EMIT_H) {
                h4[base + static_cast<size_t>(idx)] = hv;
              }
              h_buf[k] = hv;
              sq += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
            }
          }
          const float inv_rms = rsqrtf(qi21_warp_sum(sq) * inv_c + eps);
#pragma unroll
          for (int k = 0; k < 9; ++k) {
            const int idx = lane + k * 32;
            if (idx < C4) {
              const float4 gf = g4[idx];
              float y0 = (h_buf[k].x * inv_rms) * gf.x;
              float y1 = (h_buf[k].y * inv_rms) * gf.y;
              float y2 = (h_buf[k].z * inv_rms) * gf.z;
              float y3 = (h_buf[k].w * inv_rms) * gf.w;
              if constexpr (APPLY_SILU) {
                y0 = qi21_silu(y0);
                y1 = qi21_silu(y1);
                y2 = qi21_silu(y2);
                y3 = qi21_silu(y3);
              }
              o4[base + static_cast<size_t>(idx)] = make_float4(y0, y1, y2, y3);
            }
          }
        }
        return;
      }
    }

    // Scalar warp-per-pixel fallback for unaligned or non-multiple-of-4/8 C <= 1152.
    for (long long row = row_start; row < N; row += row_step) {
      const size_t base = static_cast<size_t>(row) * static_cast<size_t>(C);
      float sq = 0.0f;
      for (int c = lane; c < C; c += 32) {
        const T xv = x[base + static_cast<size_t>(c)];
        float h = qi21_to_f32<T>(xv);
        if constexpr (HAS_BIAS) h += qi21_to_f32<T>(bias[c]);
        if constexpr (HAS_RES) h += qi21_to_f32<T>(res[base + static_cast<size_t>(c)]);
        T ht = xv;
        if constexpr (HAS_BIAS || HAS_RES) {
          ht = qi21_from_f32<T>(h);
          h = qi21_to_f32<T>(ht);
        }
        if constexpr (EMIT_H) {
          h_out[base + static_cast<size_t>(c)] = ht;
        }
        sq += h * h;
      }
      const float inv_rms = rsqrtf(qi21_warp_sum(sq) * inv_c + eps);
      for (int c = lane; c < C; c += 32) {
        float h;
        if constexpr (EMIT_H) {
          h = qi21_to_f32<T>(h_out[base + static_cast<size_t>(c)]);
        } else {
          const T xv = x[base + static_cast<size_t>(c)];
          h = qi21_to_f32<T>(xv);
          if constexpr (HAS_BIAS) h += qi21_to_f32<T>(bias[c]);
          if constexpr (HAS_RES) h += qi21_to_f32<T>(res[base + static_cast<size_t>(c)]);
          if constexpr (HAS_BIAS || HAS_RES) h = qi21_to_f32<T>(qi21_from_f32<T>(h));
        }
        float y = (h * inv_rms) * qi21_to_f32<T>(gamma[c]);
        if constexpr (APPLY_SILU) y = qi21_silu(y);
        out[base + static_cast<size_t>(c)] = qi21_from_f32<T>(y);
      }
    }
    return;
  }

  // General CTA-per-pixel path for C > 1152 (blockDim.x up to 256).
  __shared__ float smem[8];
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int stride = static_cast<int>(blockDim.x);

  for (long long row = static_cast<long long>(blockIdx.x); row < N;
       row += static_cast<long long>(gridDim.x)) {
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(C);
    float sq = 0.0f;
    for (long long c = tid; c < C; c += stride) {
      const T xv = x[base + static_cast<size_t>(c)];
      float h = qi21_to_f32<T>(xv);
      if constexpr (HAS_BIAS) h += qi21_to_f32<T>(bias[c]);
      if constexpr (HAS_RES) h += qi21_to_f32<T>(res[base + static_cast<size_t>(c)]);
      T ht = xv;
      if constexpr (HAS_BIAS || HAS_RES) {
        ht = qi21_from_f32<T>(h);
        h = qi21_to_f32<T>(ht);
      }
      if constexpr (EMIT_H) {
        h_out[base + static_cast<size_t>(c)] = ht;
      }
      sq += h * h;
    }
    sq = qi21_warp_sum(sq);
    if (lane == 0) {
      smem[warp] = sq;
    }
    __syncthreads();
    const float total_sq = qi21_warp_sum((lane < num_warps) ? smem[lane] : 0.0f);
    const float inv_rms = rsqrtf(total_sq * inv_c + eps);

    for (long long c = tid; c < C; c += stride) {
      float h;
      if constexpr (EMIT_H) {
        h = qi21_to_f32<T>(h_out[base + static_cast<size_t>(c)]);
      } else {
        const T xv = x[base + static_cast<size_t>(c)];
        h = qi21_to_f32<T>(xv);
        if constexpr (HAS_BIAS) h += qi21_to_f32<T>(bias[c]);
        if constexpr (HAS_RES) h += qi21_to_f32<T>(res[base + static_cast<size_t>(c)]);
        if constexpr (HAS_BIAS || HAS_RES) h = qi21_to_f32<T>(qi21_from_f32<T>(h));
      }
      float y = (h * inv_rms) * qi21_to_f32<T>(gamma[c]);
      if constexpr (APPLY_SILU) y = qi21_silu(y);
      out[base + static_cast<size_t>(c)] = qi21_from_f32<T>(y);
    }

    if (row + static_cast<long long>(gridDim.x) < N) {
      __syncthreads();
    }
  }
}

// ============================================================================
// 10. Fused VAE [-1, 1] -> [0, 255] uint8 RGB/RGBA Conversion (`qi21_to_rgb_u8`)
//     Grid: (min(ceil(ceil(count / 4) / 256), 1048576), 1, 1), Block: (256, 1, 1).
// ============================================================================

template <typename T>
__global__ __launch_bounds__(256) void qi21_to_rgb_u8(
    const T* __restrict__ x,
    unsigned char* __restrict__ out,
    long long count) {
  const long long gid =
      static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) +
      static_cast<long long>(threadIdx.x);
  const long long stride =
      static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

  using Vec4 = typename Qi21Vec4<T>::type;
  constexpr unsigned long long kInAlign = sizeof(Vec4) - 1ull;
  if (((reinterpret_cast<unsigned long long>(x) & kInAlign) == 0ull) &&
      ((reinterpret_cast<unsigned long long>(out) & 3ull) == 0ull)) {
    const long long n4 = count >> 2;
    const Vec4* in4 = reinterpret_cast<const Vec4*>(x);
    unsigned int* out4 = reinterpret_cast<unsigned int*>(out);

    for (long long idx = gid; idx < n4; idx += stride) {
      const Vec4 raw = in4[idx];
      const T* xe = reinterpret_cast<const T*>(&raw);
      const unsigned int b0 = qi21_float_to_rgb_u8(qi21_to_f32<T>(xe[0]));
      const unsigned int b1 = qi21_float_to_rgb_u8(qi21_to_f32<T>(xe[1]));
      const unsigned int b2 = qi21_float_to_rgb_u8(qi21_to_f32<T>(xe[2]));
      const unsigned int b3 = qi21_float_to_rgb_u8(qi21_to_f32<T>(xe[3]));
      out4[idx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    const long long tail_idx = (n4 << 2) + gid;
    if (tail_idx < count) {
      out[tail_idx] = qi21_float_to_rgb_u8(qi21_to_f32<T>(x[tail_idx]));
    }
    return;
  }

  for (long long idx = gid; idx < count; idx += stride) {
    out[idx] = qi21_float_to_rgb_u8(qi21_to_f32<T>(x[idx]));
  }
}
)cuda"

R"cuda(
// ============================================================================
// 11. Batched Split-KV QKV Split + QK RMSNorm + Interleaved FP32 3D RoPE
//     (`qi21_qkv_norm_rope_b2_split`)
//     Accepts qkv [B, S, 3*H*D] (B=1 or 2), shared or batched cos/sin
//     ([S, D/2] if cos_batched==0, [B, S, D/2] if cos_batched!=0).
//     Writes out_q, out_k, out_v [B, H, S, D] with NO prefix copy (Split-KV).
//     0 barriers, 0 SMEM: 4 warps = 4 heads/CTA.
//     Grid: (S, ceil(H / 4), B), Block: (128, 1, 1).
// ============================================================================

template <typename T>
__global__ __launch_bounds__(128) void qi21_qkv_norm_rope_b2_split(
    const T* __restrict__ qkv,
    const T* __restrict__ norm_q_w,
    const T* __restrict__ norm_k_w,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    T* __restrict__ out_q,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int B,
    int H,
    int D,
    int S,
    int cos_batched,
    float eps) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long s = static_cast<long long>(blockIdx.x);
  const long long h = static_cast<long long>(blockIdx.y) * 4 + warp;
  const int b = static_cast<int>(blockIdx.z);

  if (h >= H || s >= S || b >= B) {
    return;
  }

  const size_t hd = static_cast<size_t>(H) * static_cast<size_t>(D);
  const size_t qkv_tok_off =
      (static_cast<size_t>(b) * static_cast<size_t>(S) + static_cast<size_t>(s)) * (3 * hd);
  const T* q_in = qkv + qkv_tok_off + static_cast<size_t>(h) * static_cast<size_t>(D);
  const T* k_in = q_in + hd;
  const T* v_in = k_in + hd;

  const size_t out_off =
      ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
           static_cast<size_t>(S) +
       static_cast<size_t>(s)) *
      static_cast<size_t>(D);
  T* q_out = out_q + out_off;
  T* k_out = out_k + out_off;
  T* v_out = out_v + out_off;

  const int half_d = D >> 1;
  const size_t cs_b = (cos_batched != 0) ? static_cast<size_t>(b) : 0;
  const size_t cs_off =
      (cs_b * static_cast<size_t>(S) + static_cast<size_t>(s)) * static_cast<size_t>(half_d);
  const float* cos_row = cos_arr + cs_off;
  const float* sin_row = sin_arr + cs_off;

  using Vec4 = typename Qi21Vec4<T>::type;
  constexpr unsigned long long kAlignMask = sizeof(Vec4) - 1ull;
  if (D == 128 &&
      (((reinterpret_cast<unsigned long long>(q_in) |
         reinterpret_cast<unsigned long long>(k_in) |
         reinterpret_cast<unsigned long long>(v_in) |
         reinterpret_cast<unsigned long long>(norm_q_w) |
         reinterpret_cast<unsigned long long>(norm_k_w) |
         reinterpret_cast<unsigned long long>(q_out) |
         reinterpret_cast<unsigned long long>(k_out) |
         reinterpret_cast<unsigned long long>(v_out)) &
        kAlignMask) == 0ull) &&
      (((reinterpret_cast<unsigned long long>(cos_row) |
         reinterpret_cast<unsigned long long>(sin_row)) &
        7ull) == 0ull)) {
    const Vec4 qv_raw = reinterpret_cast<const Vec4*>(q_in)[lane];
    const Vec4 kv_raw = reinterpret_cast<const Vec4*>(k_in)[lane];
    const Vec4 vv_raw = reinterpret_cast<const Vec4*>(v_in)[lane];
    const Vec4 qw_raw = reinterpret_cast<const Vec4*>(norm_q_w)[lane];
    const Vec4 kw_raw = reinterpret_cast<const Vec4*>(norm_k_w)[lane];
    const float2 c2 = reinterpret_cast<const float2*>(cos_row)[lane];
    const float2 s2 = reinterpret_cast<const float2*>(sin_row)[lane];

    {
      const T* qe = reinterpret_cast<const T*>(&qv_raw);
      const T* we = reinterpret_cast<const T*>(&qw_raw);
      float qf[4];
      float qsq = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qf[k] = qi21_to_f32<T>(qe[k]);
        qsq += qf[k] * qf[k];
      }
      const float q_inv = rsqrtf(qi21_warp_sum(qsq) * (1.0f / 128.0f) + eps);
      float qn[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const T scaled = qi21_from_f32<T>(qf[k] * q_inv);
        const T normed = qi21_from_f32<T>(qi21_to_f32<T>(scaled) * qi21_to_f32<T>(we[k]));
        qn[k] = qi21_to_f32<T>(normed);
      }
      float y0, y1, y2, y3;
      qi21_rope_pair(qn[0], qn[1], c2.x, s2.x, y0, y1);
      qi21_rope_pair(qn[2], qn[3], c2.y, s2.y, y2, y3);
      Vec4 qo;
      T* oe = reinterpret_cast<T*>(&qo);
      oe[0] = qi21_from_f32<T>(y0);
      oe[1] = qi21_from_f32<T>(y1);
      oe[2] = qi21_from_f32<T>(y2);
      oe[3] = qi21_from_f32<T>(y3);
      reinterpret_cast<Vec4*>(q_out)[lane] = qo;
    }

    {
      const T* ke = reinterpret_cast<const T*>(&kv_raw);
      const T* we = reinterpret_cast<const T*>(&kw_raw);
      float kf[4];
      float ksq = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        kf[k] = qi21_to_f32<T>(ke[k]);
        ksq += kf[k] * kf[k];
      }
      const float k_inv = rsqrtf(qi21_warp_sum(ksq) * (1.0f / 128.0f) + eps);
      float kn[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const T scaled = qi21_from_f32<T>(kf[k] * k_inv);
        const T normed = qi21_from_f32<T>(qi21_to_f32<T>(scaled) * qi21_to_f32<T>(we[k]));
        kn[k] = qi21_to_f32<T>(normed);
      }
      float y0, y1, y2, y3;
      qi21_rope_pair(kn[0], kn[1], c2.x, s2.x, y0, y1);
      qi21_rope_pair(kn[2], kn[3], c2.y, s2.y, y2, y3);
      Vec4 ko;
      T* oe = reinterpret_cast<T*>(&ko);
      oe[0] = qi21_from_f32<T>(y0);
      oe[1] = qi21_from_f32<T>(y1);
      oe[2] = qi21_from_f32<T>(y2);
      oe[3] = qi21_from_f32<T>(y3);
      reinterpret_cast<Vec4*>(k_out)[lane] = ko;
    }

    reinterpret_cast<Vec4*>(v_out)[lane] = vv_raw;
    return;
  }

  // General 0-barrier fallback for any even D >= 2.
  const float inv_d = 1.0f / static_cast<float>(D);
  {
    float q_sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
      const float v = qi21_to_f32<T>(q_in[d]);
      q_sum += v * v;
    }
    const float q_inv = rsqrtf(qi21_warp_sum(q_sum) * inv_d + eps);
    for (int pair = lane; pair < half_d; pair += 32) {
      const int d0 = pair * 2;
      const T s0 = qi21_from_f32<T>(qi21_to_f32<T>(q_in[d0]) * q_inv);
      const T s1 = qi21_from_f32<T>(qi21_to_f32<T>(q_in[d0 + 1]) * q_inv);
      const float x0 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s0) * qi21_to_f32<T>(norm_q_w[d0])));
      const float x1 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s1) * qi21_to_f32<T>(norm_q_w[d0 + 1])));
      float y0, y1;
      qi21_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      q_out[d0] = qi21_from_f32<T>(y0);
      q_out[d0 + 1] = qi21_from_f32<T>(y1);
    }
  }
  {
    float k_sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
      const float v = qi21_to_f32<T>(k_in[d]);
      k_sum += v * v;
    }
    const float k_inv = rsqrtf(qi21_warp_sum(k_sum) * inv_d + eps);
    for (int pair = lane; pair < half_d; pair += 32) {
      const int d0 = pair * 2;
      const T s0 = qi21_from_f32<T>(qi21_to_f32<T>(k_in[d0]) * k_inv);
      const T s1 = qi21_from_f32<T>(qi21_to_f32<T>(k_in[d0 + 1]) * k_inv);
      const float x0 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s0) * qi21_to_f32<T>(norm_k_w[d0])));
      const float x1 = qi21_to_f32<T>(
          qi21_from_f32<T>(qi21_to_f32<T>(s1) * qi21_to_f32<T>(norm_k_w[d0 + 1])));
      float y0, y1;
      qi21_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      k_out[d0] = qi21_from_f32<T>(y0);
      k_out[d0 + 1] = qi21_from_f32<T>(y1);
    }
  }
  for (int d = lane; d < D; d += 32) {
    v_out[d] = v_in[d];
  }
}
)cuda"
R"cuda(
// ============================================================================
// 12. SageAttention Helpers + Fused QKV Norm/RoPE/Quant + Prefix Quantizer
// ============================================================================

__device__ __forceinline__ float qi21_warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ unsigned int qi21_warp_or(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v |= __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Inverse of Sage2 16-token K-permutation {0,1,4,5,8,9,12,13, 2,3,6,7,10,11,14,15}:
// maps logical token index r in 0..15 -> physical K row index p in 0..15.
__device__ __forceinline__ int qi21_ops_k16_perm(int r) {
  return ((r & 2) << 2) | ((r & 12) >> 1) | (r & 1);
}

__device__ __forceinline__ unsigned int qi21_ops_f32_to_ue4m3_sw(float val) {
  if (!(val > 0.0f)) return 0u;
  if (val >= 448.0f) return 0x7Eu;
  const unsigned int u = __float_as_uint(val);
  const int exp32 = static_cast<int>((u >> 23) & 0xFFu);
  const unsigned int mant32 = u & 0x7FFFFFu;
  int e8 = exp32 - 120;
  if (e8 > 0) {
    unsigned int m3 = mant32 >> 20;
    const unsigned int rem = mant32 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
      ++m3;
      if (m3 == 8u) { m3 = 0u; ++e8; }
    }
    const unsigned int res = (static_cast<unsigned int>(e8) << 3) | m3;
    return (res > 0x7Eu) ? 0x7Eu : res;
  }
  int k = __float2int_rn(val * 512.0f);
  if (k < 0) k = 0;
  if (k > 8) k = 8;
  return static_cast<unsigned int>(k);
}

__device__ __forceinline__ unsigned short qi21_ops_pack_e4m3x2(float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : fminf(fmaxf(x0, -448.0f), 448.0f);
  const float a1 = isnan(x1) ? 0.0f : fminf(fmaxf(x1, -448.0f), 448.0f);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    (!defined(__CUDACC_VER_MAJOR__) || (__CUDACC_VER_MAJOR__ > 12) || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }"
      : "=h"(packed) : "f"(a0), "f"(a1));
  return packed;
#else
  const unsigned int s0 = (__float_as_uint(a0) & 0x80000000u) >> 24;
  const unsigned int s1 = (__float_as_uint(a1) & 0x80000000u) >> 24;
  const unsigned int m0 = qi21_ops_f32_to_ue4m3_sw(fabsf(a0));
  const unsigned int m1 = qi21_ops_f32_to_ue4m3_sw(fabsf(a1));
  const unsigned int b0 = (m0 == 0u) ? 0u : (s0 | m0);
  const unsigned int b1 = (m1 == 0u) ? 0u : (s1 | m1);
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

// Compute per-channel V FP8 scale [B, H, 128] (and optional post-RoPE K mean [B, H, 128])
// directly from qkv [B, S, 3*H*128] BF16 in a single zero-atomic kernel launch.
// Grid: (H, B, 1), Block: (256, 1, 1) (8 warps per head).
template <bool EMIT_K_MEAN>
__global__ __launch_bounds__(256) void qi21_qkv_v_ch_scale(
    const nv_bfloat16* __restrict__ qkv,
    const nv_bfloat16* __restrict__ norm_k_w,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    float* __restrict__ out_v_sc,
    float* __restrict__ out_k_mean,
    int B,
    int H,
    int S,
    int cos_batched,
    float eps) {
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (h >= H || b >= B || S <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const size_t hd = static_cast<size_t>(H) * 128;
  const size_t tok_stride = 3 * hd;
  const size_t b_qkv_base = static_cast<size_t>(b) * static_cast<size_t>(S) * tok_stride;
  const size_t k_head_off = hd + static_cast<size_t>(h) * 128;
  const size_t v_head_off = 2 * hd + static_cast<size_t>(h) * 128;
  const size_t cs_b_off =
      (cos_batched != 0) ? (static_cast<size_t>(b) * static_cast<size_t>(S) * 64) : 0;

  float kw[4];
  float ksum[4];
  if constexpr (EMIT_K_MEAN) {
    const uint2 kw_raw = reinterpret_cast<const uint2*>(norm_k_w)[lane];
    const nv_bfloat16* we = reinterpret_cast<const nv_bfloat16*>(&kw_raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kw[j] = __bfloat162float(we[j]);
      ksum[j] = 0.0f;
    }
  } else {
    (void)kw;
    (void)ksum;
  }

  float vmax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float pos_inf = __int_as_float(0x7f800000);

  for (int s = warp; s < S; s += 8) {
    const size_t tok_off = b_qkv_base + static_cast<size_t>(s) * tok_stride;
    if (out_v_sc) {
      const uint2 vv = reinterpret_cast<const uint2*>(qkv + tok_off + v_head_off)[lane];
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
      const float2 f0 = __bfloat1622float2(vp[0]);
      const float2 f1 = __bfloat1622float2(vp[1]);
      vmax[0] = fmaxf(vmax[0], isnan(f0.x) ? pos_inf : fabsf(f0.x));
      vmax[1] = fmaxf(vmax[1], isnan(f0.y) ? pos_inf : fabsf(f0.y));
      vmax[2] = fmaxf(vmax[2], isnan(f1.x) ? pos_inf : fabsf(f1.x));
      vmax[3] = fmaxf(vmax[3], isnan(f1.y) ? pos_inf : fabsf(f1.y));
    }
    if constexpr (EMIT_K_MEAN) {
      const uint2 kv = reinterpret_cast<const uint2*>(qkv + tok_off + k_head_off)[lane];
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const float2 k0 = __bfloat1622float2(kp[0]);
      const float2 k1 = __bfloat1622float2(kp[1]);
      const float kf[4] = {k0.x, k0.y, k1.x, k1.y};
      const float ksq = (kf[0] * kf[0] + kf[1] * kf[1]) + (kf[2] * kf[2] + kf[3] * kf[3]);
      const float k_inv = rsqrtf(qi21_warp_sum(ksq) * (1.0f / 128.0f) + eps);
      float kn[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const nv_bfloat16 sc = __float2bfloat16(kf[j] * k_inv);
        kn[j] = __bfloat162float(__float2bfloat16(__bfloat162float(sc) * kw[j]));
      }
      const size_t cs_off = cs_b_off + static_cast<size_t>(s) * 64;
      const float2 c2 = reinterpret_cast<const float2*>(cos_arr + cs_off)[lane];
      const float2 s2 = reinterpret_cast<const float2*>(sin_arr + cs_off)[lane];
      float y0, y1, y2, y3;
      qi21_rope_pair(kn[0], kn[1], c2.x, s2.x, y0, y1);
      qi21_rope_pair(kn[2], kn[3], c2.y, s2.y, y2, y3);
      ksum[0] += __bfloat162float(__float2bfloat16(y0));
      ksum[1] += __bfloat162float(__float2bfloat16(y1));
      ksum[2] += __bfloat162float(__float2bfloat16(y2));
      ksum[3] += __bfloat162float(__float2bfloat16(y3));
    }
  }

  __shared__ float sm_red[8][128];
  const size_t bh = static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h);
  if (out_v_sc) {
#pragma unroll
    for (int j = 0; j < 4; ++j) sm_red[warp][lane * 4 + j] = vmax[j];
    __syncthreads();
    if (tid < 128) {
      float mx = sm_red[0][tid];
#pragma unroll
      for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm_red[w][tid]);
      const unsigned int nf_any = isfinite(mx) ? 0u : 1u;
      out_v_sc[bh * 128 + tid] = (nf_any != 0u)
          ? __int_as_float(0x7fc00000)
          : ((mx > 1e-12f) ? __fdiv_rn(mx, 448.0f) : 0.0f);
    }
  }
  if constexpr (EMIT_K_MEAN) {
    if (out_v_sc) __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) sm_red[warp][lane * 4 + j] = ksum[j];
    __syncthreads();
    if (tid < 128) {
      float sm = sm_red[0][tid];
#pragma unroll
      for (int w = 1; w < 8; ++w) sm += sm_red[w][tid];
      out_k_mean[bh * 128 + tid] = sm / static_cast<float>(S);
    }
  }
}

)cuda"
R"cuda(
// Fused Split-KV QKV Split + QK RMSNorm + RoPE + Per-16 INT8 Q + Per-64 INT8 K
// (with optional K-smoothing & 16-perm) + BF16 V or Transposed Per-Ch FP8 VT!
// Grid: (S_k_pad / 64, H, B), Block: (128, 1, 1) (4 warps x 16 tokens = 64 tokens/CTA).
template <bool PERMUTE_K16, bool EMIT_FP8_V>
__global__ __launch_bounds__(128) void qi21_qkv_norm_rope_sage_quant(
    const nv_bfloat16* __restrict__ qkv,         // [B, S, 3*H*128]
    const nv_bfloat16* __restrict__ norm_q_w,    // [128]
    const nv_bfloat16* __restrict__ norm_k_w,    // [128]
    const float* __restrict__ cos_arr,           // [S, 64] or [B, S, 64]
    const float* __restrict__ sin_arr,           // [S, 64] or [B, S, 64]
    const float* __restrict__ k_mean,            // [B, H, 128] or nullptr
    const float* __restrict__ v_ch_sc,           // [B, H, 128] (if EMIT_FP8_V)
    signed char* __restrict__ out_q_i8,          // [B, H, S, 128]
    float* __restrict__ out_q_sc,                // [B, H, ceil(S/16)]
    signed char* __restrict__ out_k_i8,          // [B, H, S_k_pad, 128]
    float* __restrict__ out_k_sc,                // [B, H, S_k_pad / 64]
    nv_bfloat16* __restrict__ out_v_bf16,        // [B, H, S, 128] (if !EMIT_FP8_V)
    unsigned char* __restrict__ out_vt_fp8,      // [B, H, 128, S_k_pad] (if EMIT_FP8_V)
    int B,
    int H,
    int S,
    int S_k_pad,
    int cos_batched,
    float eps) {
  const int kb = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int num_k64 = S_k_pad >> 6;
  if (kb >= num_k64 || h >= H || b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok_base = kb * 64;
  const int warp_tok_base = tok_base + warp * 16;

  const size_t bh = static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h);
  const size_t hd = static_cast<size_t>(H) * 128;
  const size_t tok_stride = 3 * hd;
  const size_t b_qkv_base = static_cast<size_t>(b) * static_cast<size_t>(S) * tok_stride;
  const size_t cs_b_off =
      (cos_batched != 0) ? (static_cast<size_t>(b) * static_cast<size_t>(S) * 64) : 0;

  // Load norm weights & optional K-mean once per thread.
  const uint2 qw_raw = reinterpret_cast<const uint2*>(norm_q_w)[lane];
  const uint2 kw_raw = reinterpret_cast<const uint2*>(norm_k_w)[lane];
  const nv_bfloat16* qwe = reinterpret_cast<const nv_bfloat16*>(&qw_raw);
  const nv_bfloat16* kwe = reinterpret_cast<const nv_bfloat16*>(&kw_raw);
  float qw[4], kw[4], km[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    qw[j] = __bfloat162float(qwe[j]);
    kw[j] = __bfloat162float(kwe[j]);
    km[j] = k_mean ? k_mean[bh * 128 + lane * 4 + j] : 0.0f;
  }

  // ---- 1. Q: RMSNorm + RoPE + Per-16 INT8 Quant (warp-local, 0 barriers!) ----
  if (warp_tok_base < S) {
    uint2 q_bf[16];
    float q_amax = 0.0f;
    unsigned int q_nf = 0u;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int s = warp_tok_base + r;
      if (s < S) {
        const size_t q_off =
            b_qkv_base + static_cast<size_t>(s) * tok_stride + static_cast<size_t>(h) * 128;
        const uint2 qv = reinterpret_cast<const uint2*>(qkv + q_off)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const float2 f0 = __bfloat1622float2(qp[0]);
        const float2 f1 = __bfloat1622float2(qp[1]);
        const float qf[4] = {f0.x, f0.y, f1.x, f1.y};
        const float qsq = (qf[0] * qf[0] + qf[1] * qf[1]) + (qf[2] * qf[2] + qf[3] * qf[3]);
        const float q_inv = rsqrtf(qi21_warp_sum(qsq) * (1.0f / 128.0f) + eps);
        float qn[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const nv_bfloat16 sc = __float2bfloat16(qf[j] * q_inv);
          qn[j] = __bfloat162float(__float2bfloat16(__bfloat162float(sc) * qw[j]));
        }
        const size_t cs_off = cs_b_off + static_cast<size_t>(s) * 64;
        const float2 c2 = reinterpret_cast<const float2*>(cos_arr + cs_off)[lane];
        const float2 s2 = reinterpret_cast<const float2*>(sin_arr + cs_off)[lane];
        float y0, y1, y2, y3;
        qi21_rope_pair(qn[0], qn[1], c2.x, s2.x, y0, y1);
        qi21_rope_pair(qn[2], qn[3], c2.y, s2.y, y2, y3);
        const nv_bfloat16 b0 = __float2bfloat16(y0);
        const nv_bfloat16 b1 = __float2bfloat16(y1);
        const nv_bfloat16 b2 = __float2bfloat16(y2);
        const nv_bfloat16 b3 = __float2bfloat16(y3);
        nv_bfloat16* qe = reinterpret_cast<nv_bfloat16*>(&q_bf[r]);
        qe[0] = b0; qe[1] = b1; qe[2] = b2; qe[3] = b3;
        const float qo[4] = {
            __bfloat162float(b0), __bfloat162float(b1),
            __bfloat162float(b2), __bfloat162float(b3)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (isfinite(qo[j])) {
            q_amax = fmaxf(q_amax, fabsf(qo[j]));
          } else {
            q_nf = 1u;
          }
        }
      } else {
        q_bf[r] = make_uint2(0u, 0u);
      }
    }
    q_amax = qi21_warp_max(q_amax);
    q_nf = qi21_warp_or(q_nf);
    const bool q_any_nf = (q_nf != 0u);
    const bool q_coded = (!q_any_nf) && (q_amax > 1e-12f);
    const float q_sc = q_any_nf
        ? __int_as_float(0x7fc00000)
        : (q_coded ? __fdiv_rn(q_amax, 127.0f) : 0.0f);
    const float q_inv_sc = q_coded ? __fdiv_rn(127.0f, q_amax) : 0.0f;
    const int num_q16 = (S + 15) >> 4;
    if (lane == 0) {
      out_q_sc[bh * static_cast<size_t>(num_q16) + (warp_tok_base >> 4)] = q_sc;
    }
    signed char* q_dst_bh = out_q_i8 + bh * static_cast<size_t>(S) * 128;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int s = warp_tok_base + r;
      if (s < S) {
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_bf[r]);
        const float2 f0 = __bfloat1622float2(qp[0]);
        const float2 f1 = __bfloat1622float2(qp[1]);
        const unsigned int packed = (q_inv_sc > 0.0f)
            ? qi21_pack_i8x4(
                  qi21_quant_s8(f0.x, q_inv_sc),
                  qi21_quant_s8(f0.y, q_inv_sc),
                  qi21_quant_s8(f1.x, q_inv_sc),
                  qi21_quant_s8(f1.y, q_inv_sc))
            : 0u;
        reinterpret_cast<unsigned int*>(q_dst_bh + static_cast<size_t>(s) * 128)[lane] = packed;
      }
    }
  }

)cuda"
R"cuda(
  // ---- 2. K: RMSNorm + RoPE + Optional K-Smoothing + Per-64 INT8 Quant ----
  uint2 k_bf[16];
  float k_amax = 0.0f;
  unsigned int k_nf = 0u;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int s = warp_tok_base + r;
    if (s < S) {
      const size_t k_off =
          b_qkv_base + static_cast<size_t>(s) * tok_stride + hd + static_cast<size_t>(h) * 128;
      const uint2 kv = reinterpret_cast<const uint2*>(qkv + k_off)[lane];
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const float2 f0 = __bfloat1622float2(kp[0]);
      const float2 f1 = __bfloat1622float2(kp[1]);
      const float kf[4] = {f0.x, f0.y, f1.x, f1.y};
      const float ksq = (kf[0] * kf[0] + kf[1] * kf[1]) + (kf[2] * kf[2] + kf[3] * kf[3]);
      const float k_inv = rsqrtf(qi21_warp_sum(ksq) * (1.0f / 128.0f) + eps);
      float kn[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const nv_bfloat16 sc = __float2bfloat16(kf[j] * k_inv);
        kn[j] = __bfloat162float(__float2bfloat16(__bfloat162float(sc) * kw[j]));
      }
      const size_t cs_off = cs_b_off + static_cast<size_t>(s) * 64;
      const float2 c2 = reinterpret_cast<const float2*>(cos_arr + cs_off)[lane];
      const float2 s2 = reinterpret_cast<const float2*>(sin_arr + cs_off)[lane];
      float y0, y1, y2, y3;
      qi21_rope_pair(kn[0], kn[1], c2.x, s2.x, y0, y1);
      qi21_rope_pair(kn[2], kn[3], c2.y, s2.y, y2, y3);
      const nv_bfloat16 b0 = __float2bfloat16(y0);
      const nv_bfloat16 b1 = __float2bfloat16(y1);
      const nv_bfloat16 b2 = __float2bfloat16(y2);
      const nv_bfloat16 b3 = __float2bfloat16(y3);
      nv_bfloat16* ke = reinterpret_cast<nv_bfloat16*>(&k_bf[r]);
      ke[0] = b0; ke[1] = b1; ke[2] = b2; ke[3] = b3;
      const float kd[4] = {
          __bfloat162float(b0) - km[0], __bfloat162float(b1) - km[1],
          __bfloat162float(b2) - km[2], __bfloat162float(b3) - km[3]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (isfinite(kd[j])) {
          k_amax = fmaxf(k_amax, fabsf(kd[j]));
        } else {
          k_nf = 1u;
        }
      }
    } else {
      k_bf[r] = make_uint2(0u, 0u);
    }
  }
  k_amax = qi21_warp_max(k_amax);
  k_nf = qi21_warp_or(k_nf);
  __shared__ float sm_kmax[4];
  __shared__ unsigned int sm_knf[4];
  if (lane == 0) {
    sm_kmax[warp] = k_amax;
    sm_knf[warp] = k_nf;
  }
  __syncthreads();
  k_amax = fmaxf(fmaxf(sm_kmax[0], sm_kmax[1]), fmaxf(sm_kmax[2], sm_kmax[3]));
  k_nf = sm_knf[0] | sm_knf[1] | sm_knf[2] | sm_knf[3];
  const bool k_any_nf = (k_nf != 0u);
  const bool k_coded = (!k_any_nf) && (k_amax > 1e-12f);
  const float k_sc = k_any_nf
      ? __int_as_float(0x7fc00000)
      : (k_coded ? __fdiv_rn(k_amax, 127.0f) : 0.0f);
  const float k_inv_sc = k_coded ? __fdiv_rn(127.0f, k_amax) : 0.0f;
  if (tid == 0) {
    out_k_sc[bh * static_cast<size_t>(num_k64) + kb] = k_sc;
  }
  signed char* k_dst_bh = out_k_i8 + bh * static_cast<size_t>(S_k_pad) * 128;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int s = warp_tok_base + r;
    const int dst_r = PERMUTE_K16 ? qi21_ops_k16_perm(r) : r;
    unsigned int packed = 0u;
    if (s < S && k_inv_sc > 0.0f) {
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k_bf[r]);
      const float2 f0 = __bfloat1622float2(kp[0]);
      const float2 f1 = __bfloat1622float2(kp[1]);
      packed = qi21_pack_i8x4(
          qi21_quant_s8(f0.x - km[0], k_inv_sc),
          qi21_quant_s8(f0.y - km[1], k_inv_sc),
          qi21_quant_s8(f1.x - km[2], k_inv_sc),
          qi21_quant_s8(f1.y - km[3], k_inv_sc));
    }
    reinterpret_cast<unsigned int*>(
        k_dst_bh + static_cast<size_t>(warp_tok_base + dst_r) * 128)[lane] = packed;
  }

  // ---- 3. V: BF16 Direct Copy (Sage1) or Transposed Per-Ch FP8 E4M3 (Sage2) ----
  if constexpr (!EMIT_FP8_V) {
    nv_bfloat16* v_dst_bh = out_v_bf16 + bh * static_cast<size_t>(S) * 128;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int s = warp_tok_base + r;
      if (s < S) {
        const size_t v_off = b_qkv_base + static_cast<size_t>(s) * tok_stride +
                             2 * hd + static_cast<size_t>(h) * 128;
        reinterpret_cast<uint2*>(v_dst_bh + static_cast<size_t>(s) * 128)[lane] =
            reinterpret_cast<const uint2*>(qkv + v_off)[lane];
      }
    }
  } else {
    float inv_v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sc = v_ch_sc[bh * 128 + lane * 4 + j];
      inv_v[j] = (sc > 0.0f && isfinite(sc)) ? __fdiv_rn(1.0f, sc) : 0.0f;
    }
    __shared__ unsigned char sVT[128][68];  // +4B padding -> 0 bank conflicts
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int t_loc = warp * 16 + r;
      const int s = tok_base + t_loc;
      unsigned short p01 = 0u, p23 = 0u;
      if (s < S) {
        const size_t v_off = b_qkv_base + static_cast<size_t>(s) * tok_stride +
                             2 * hd + static_cast<size_t>(h) * 128;
        const uint2 vv = reinterpret_cast<const uint2*>(qkv + v_off)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
        const float2 f0 = __bfloat1622float2(vp[0]);
        const float2 f1 = __bfloat1622float2(vp[1]);
        p01 = qi21_ops_pack_e4m3x2(
            (inv_v[0] > 0.0f) ? (f0.x * inv_v[0]) : 0.0f,
            (inv_v[1] > 0.0f) ? (f0.y * inv_v[1]) : 0.0f);
        p23 = qi21_ops_pack_e4m3x2(
            (inv_v[2] > 0.0f) ? (f1.x * inv_v[2]) : 0.0f,
            (inv_v[3] > 0.0f) ? (f1.y * inv_v[3]) : 0.0f);
      }
      sVT[lane * 4 + 0][t_loc] = static_cast<unsigned char>(p01 & 0xFFu);
      sVT[lane * 4 + 1][t_loc] = static_cast<unsigned char>(p01 >> 8);
      sVT[lane * 4 + 2][t_loc] = static_cast<unsigned char>(p23 & 0xFFu);
      sVT[lane * 4 + 3][t_loc] = static_cast<unsigned char>(p23 >> 8);
    }
    __syncthreads();
    unsigned char* vt_dst_bh = out_vt_fp8 + bh * 128 * static_cast<size_t>(S_k_pad);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tid;
      const int d = idx >> 2;
      const int c16 = idx & 3;
      const unsigned int* sp = reinterpret_cast<const unsigned int*>(&sVT[d][c16 * 16]);
      const uint4 v4 = make_uint4(sp[0], sp[1], sp[2], sp[3]);
      *reinterpret_cast<uint4*>(
          vt_dst_bh + static_cast<size_t>(d) * static_cast<size_t>(S_k_pad) + tok_base + c16 * 16) =
          v4;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 13. One-Shot Prefix KV -> Sage Format Quantizer (`qi21_kv_prefix_to_sage`)
//     Called ONCE during prefill_prefix on cached (prefix_k, prefix_v) [1, H, S_pre, 128].
//     Computes exact optional k_mean [1, H, 128], per-64 INT8 K (optional 16-perm + 0-pad),
//     and optional per-channel FP8 transposed V_T [1, H, 128, S_pre_pad] + v_sc [1, H, 128].
//     Grid: (H, 1, 1), Block: (256, 1, 1) (1 CTA per head).
// ============================================================================
template <bool PERMUTE_K16, bool EMIT_FP8_V>
__global__ __launch_bounds__(256) void qi21_kv_prefix_to_sage(
    const nv_bfloat16* __restrict__ prefix_k,   // [1, H, S_pre, 128]
    const nv_bfloat16* __restrict__ prefix_v,   // [1, H, S_pre, 128] (if EMIT_FP8_V)
    signed char* __restrict__ out_k_i8,         // [1, H, S_pre_pad, 128]
    float* __restrict__ out_k_sc,               // [1, H, S_pre_pad / 64]
    float* __restrict__ out_k_mean,             // [1, H, 128] or nullptr
    unsigned char* __restrict__ out_vt_fp8,     // [1, H, 128, S_pre_pad] (if EMIT_FP8_V)
    float* __restrict__ out_v_sc,               // [1, H, 128] (if EMIT_FP8_V)
    int H,
    int S_pre,
    int S_pre_pad) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= H || S_pre <= 0 || S_pre_pad <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_k64 = S_pre_pad >> 6;

  __shared__ float sm_red[8][128];
  __shared__ float sm_kmax[8];
  __shared__ unsigned int sm_knf[8];

  const nv_bfloat16* pk_h = prefix_k + static_cast<size_t>(h) * static_cast<size_t>(S_pre) * 128;
  signed char* ok_h = out_k_i8 + static_cast<size_t>(h) * static_cast<size_t>(S_pre_pad) * 128;
  float* ok_sc_h = out_k_sc + static_cast<size_t>(h) * static_cast<size_t>(num_k64);

  // Step 1: Optional exact K-mean per channel.
  float km[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (out_k_mean) {
    float ksum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = warp; s < S_pre; s += 8) {
      const uint2 kv = reinterpret_cast<const uint2*>(pk_h + static_cast<size_t>(s) * 128)[lane];
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const float2 f0 = __bfloat1622float2(kp[0]);
      const float2 f1 = __bfloat1622float2(kp[1]);
      ksum[0] += f0.x; ksum[1] += f0.y; ksum[2] += f1.x; ksum[3] += f1.y;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sm_red[warp][lane * 4 + j] = ksum[j];
    __syncthreads();
    if (tid < 128) {
      float sm = sm_red[0][tid];
#pragma unroll
      for (int w = 1; w < 8; ++w) sm += sm_red[w][tid];
      const float mn = sm / static_cast<float>(S_pre);
      sm_red[0][tid] = mn;
      out_k_mean[static_cast<size_t>(h) * 128 + tid] = mn;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) km[j] = sm_red[0][lane * 4 + j];
  }

  // Step 2: Quantize K in 64-token blocks (8 warps x 8 tokens/warp = 64 tokens).
  for (int kb = 0; kb < num_k64; ++kb) {
    const int tok_base = kb * 64;
    uint2 k_buf[8];
    float k_amax = 0.0f;
    unsigned int k_nf = 0u;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int s = tok_base + warp * 8 + r;
      if (s < S_pre) {
        const uint2 kv = reinterpret_cast<const uint2*>(pk_h + static_cast<size_t>(s) * 128)[lane];
        k_buf[r] = kv;
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const float2 f0 = __bfloat1622float2(kp[0]);
        const float2 f1 = __bfloat1622float2(kp[1]);
        const float kd[4] = {
            f0.x - km[0], f0.y - km[1], f1.x - km[2], f1.y - km[3]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (isfinite(kd[j])) {
            k_amax = fmaxf(k_amax, fabsf(kd[j]));
          } else {
            k_nf = 1u;
          }
        }
      } else {
        k_buf[r] = make_uint2(0u, 0u);
      }
    }
    k_amax = qi21_warp_max(k_amax);
    k_nf = qi21_warp_or(k_nf);
    if (lane == 0) {
      sm_kmax[warp] = k_amax;
      sm_knf[warp] = k_nf;
    }
    __syncthreads();
    float blk_max = sm_kmax[0];
    unsigned int blk_nf = sm_knf[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      blk_max = fmaxf(blk_max, sm_kmax[w]);
      blk_nf |= sm_knf[w];
    }
    const bool k_any_nf = (blk_nf != 0u);
    const bool k_coded = (!k_any_nf) && (blk_max > 1e-12f);
    const float k_sc = k_any_nf
        ? __int_as_float(0x7fc00000)
        : (k_coded ? __fdiv_rn(blk_max, 127.0f) : 0.0f);
    const float k_inv = k_coded ? __fdiv_rn(127.0f, blk_max) : 0.0f;
    if (tid == 0) ok_sc_h[kb] = k_sc;

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int t_loc = warp * 8 + r;
      const int s = tok_base + t_loc;
      const int dst_t = PERMUTE_K16
          ? ((t_loc & ~15) + qi21_ops_k16_perm(t_loc & 15))
          : t_loc;
      unsigned int packed = 0u;
      if (s < S_pre && k_inv > 0.0f) {
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k_buf[r]);
        const float2 f0 = __bfloat1622float2(kp[0]);
        const float2 f1 = __bfloat1622float2(kp[1]);
        packed = qi21_pack_i8x4(
            qi21_quant_s8(f0.x - km[0], k_inv),
            qi21_quant_s8(f0.y - km[1], k_inv),
            qi21_quant_s8(f1.x - km[2], k_inv),
            qi21_quant_s8(f1.y - km[3], k_inv));
      }
      reinterpret_cast<unsigned int*>(ok_h + static_cast<size_t>(tok_base + dst_t) * 128)[lane] =
          packed;
    }
    __syncthreads();
  }

  // Step 3: Optional per-channel FP8 E4M3 transposed V_T [1, H, 128, S_pre_pad].
  if constexpr (EMIT_FP8_V) {
    const nv_bfloat16* pv_h = prefix_v + static_cast<size_t>(h) * static_cast<size_t>(S_pre) * 128;
    float vmax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float pos_inf = __int_as_float(0x7f800000);
    for (int s = warp; s < S_pre; s += 8) {
      const uint2 vv = reinterpret_cast<const uint2*>(pv_h + static_cast<size_t>(s) * 128)[lane];
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
      const float2 f0 = __bfloat1622float2(vp[0]);
      const float2 f1 = __bfloat1622float2(vp[1]);
      vmax[0] = fmaxf(vmax[0], isnan(f0.x) ? pos_inf : fabsf(f0.x));
      vmax[1] = fmaxf(vmax[1], isnan(f0.y) ? pos_inf : fabsf(f0.y));
      vmax[2] = fmaxf(vmax[2], isnan(f1.x) ? pos_inf : fabsf(f1.x));
      vmax[3] = fmaxf(vmax[3], isnan(f1.y) ? pos_inf : fabsf(f1.y));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sm_red[warp][lane * 4 + j] = vmax[j];
    __syncthreads();
    if (tid < 128) {
      float mx = sm_red[0][tid];
#pragma unroll
      for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm_red[w][tid]);
      const unsigned int nf_any = isfinite(mx) ? 0u : 1u;
      const bool any_nf = (nf_any != 0u);
      const bool coded = (!any_nf) && (mx > 1e-12f);
      const float sc = any_nf
          ? __int_as_float(0x7fc00000)
          : (coded ? __fdiv_rn(mx, 448.0f) : 0.0f);
      out_v_sc[static_cast<size_t>(h) * 128 + tid] = sc;
      sm_red[0][tid] = coded ? __fdiv_rn(1.0f, sc) : 0.0f;
    }
    __syncthreads();
    float inv_v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) inv_v[j] = sm_red[0][lane * 4 + j];

    __shared__ unsigned char sVT[128][68];
    unsigned char* ovt_h = out_vt_fp8 + static_cast<size_t>(h) * 128 * static_cast<size_t>(S_pre_pad);
    for (int kb = 0; kb < num_k64; ++kb) {
      const int tok_base = kb * 64;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int t_loc = warp * 8 + r;
        const int s = tok_base + t_loc;
        unsigned short p01 = 0u, p23 = 0u;
        if (s < S_pre) {
          const uint2 vv = reinterpret_cast<const uint2*>(pv_h + static_cast<size_t>(s) * 128)[lane];
          const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
          const float2 f0 = __bfloat1622float2(vp[0]);
          const float2 f1 = __bfloat1622float2(vp[1]);
          p01 = qi21_ops_pack_e4m3x2(
              (inv_v[0] > 0.0f) ? (f0.x * inv_v[0]) : 0.0f,
              (inv_v[1] > 0.0f) ? (f0.y * inv_v[1]) : 0.0f);
          p23 = qi21_ops_pack_e4m3x2(
              (inv_v[2] > 0.0f) ? (f1.x * inv_v[2]) : 0.0f,
              (inv_v[3] > 0.0f) ? (f1.y * inv_v[3]) : 0.0f);
        }
        sVT[lane * 4 + 0][t_loc] = static_cast<unsigned char>(p01 & 0xFFu);
        sVT[lane * 4 + 1][t_loc] = static_cast<unsigned char>(p01 >> 8);
        sVT[lane * 4 + 2][t_loc] = static_cast<unsigned char>(p23 & 0xFFu);
        sVT[lane * 4 + 3][t_loc] = static_cast<unsigned char>(p23 >> 8);
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + tid;
        const int d = idx >> 2;
        const int c16 = idx & 3;
        const unsigned int* sp = reinterpret_cast<const unsigned int*>(&sVT[d][c16 * 16]);
        const uint4 v4 = make_uint4(sp[0], sp[1], sp[2], sp[3]);
        *reinterpret_cast<uint4*>(
            ovt_h + static_cast<size_t>(d) * static_cast<size_t>(S_pre_pad) + tok_base + c16 * 16) =
            v4;
      }
      __syncthreads();
    }
  }
}
)cuda"
