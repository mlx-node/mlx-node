R"cuda(
#include <cuda_bf16.h>

namespace nc_wr {

constexpr unsigned int kWideThreads = 256u;
constexpr unsigned int kWideCacheCap = 32u;   // scalar: 32 * 256 = D <= 8192
constexpr unsigned int kWideCacheCap4 = 8u;   // vec4:    8 * 4 * 256 = D <= 8192
constexpr unsigned int kWideCacheCap8 = 4u;   // vec8:    4 * 8 * 256 = D <= 8192

struct Float8 {
  float4 lo;
  float4 hi;
};

__device__ __forceinline__ float sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + expf(fabsf(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float load_scalar(
    const unsigned char* ptr, size_t idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(reinterpret_cast<const nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ void store_scalar(
    unsigned char* ptr, size_t idx, float v, bool is_f32) {
  if (is_f32) {
    reinterpret_cast<float*>(ptr)[idx] = v;
  } else {
    reinterpret_cast<nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(v);
  }
}

__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&p0);
  out.y = *reinterpret_cast<const unsigned int*>(&p1);
  return out;
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 w) {
  const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  return make_float4(
      __low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1));
}

__device__ __forceinline__ uint4 pack_bf16x8(Float8 v) {
  const uint2 a = pack_bf16x4(v.lo);
  const uint2 b = pack_bf16x4(v.hi);
  return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ Float8 unpack_bf16x8(uint4 w) {
  Float8 out;
  out.lo = unpack_bf16x4(make_uint2(w.x, w.y));
  out.hi = unpack_bf16x4(make_uint2(w.z, w.w));
  return out;
}

__device__ __forceinline__ float4 load_vec4(
    const unsigned char* ptr, size_t idx4, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const float4*>(ptr)[idx4];
  }
  return unpack_bf16x4(reinterpret_cast<const uint2*>(ptr)[idx4]);
}

__device__ __forceinline__ void store_vec4(
    unsigned char* ptr, size_t idx4, float4 v, bool is_f32) {
  if (is_f32) {
    reinterpret_cast<float4*>(ptr)[idx4] = v;
  } else {
    reinterpret_cast<uint2*>(ptr)[idx4] = pack_bf16x4(v);
  }
}

__device__ __forceinline__ Float8 load_vec8(
    const unsigned char* ptr, size_t idx8, bool is_f32) {
  if (is_f32) {
    const float4* p = reinterpret_cast<const float4*>(ptr) + idx8 * 2u;
    Float8 out;
    out.lo = p[0];
    out.hi = p[1];
    return out;
  }
  return unpack_bf16x8(reinterpret_cast<const uint4*>(ptr)[idx8]);
}

__device__ __forceinline__ void store_vec8(
    unsigned char* ptr, size_t idx8, Float8 v, bool is_f32) {
  if (is_f32) {
    float4* p = reinterpret_cast<float4*>(ptr) + idx8 * 2u;
    p[0] = v.lo;
    p[1] = v.hi;
  } else {
    reinterpret_cast<uint4*>(ptr)[idx8] = pack_bf16x8(v);
  }
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float dot8(Float8 a, Float8 b) {
  return dot4(a.lo, b.lo) + dot4(a.hi, b.hi);
}

__device__ __forceinline__ float4 fma4(float a, float4 x, float4 y) {
  return make_float4(a * x.x + y.x, a * x.y + y.y, a * x.z + y.z, a * x.w + y.w);
}

__device__ __forceinline__ Float8 fma8(float a, Float8 x, Float8 y) {
  Float8 out;
  out.lo = fma4(a, x.lo, y.lo);
  out.hi = fma4(a, x.hi, y.hi);
  return out;
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ Float8 add8(Float8 a, Float8 b) {
  Float8 out;
  out.lo = add4(a.lo, b.lo);
  out.hi = add4(a.hi, b.hi);
  return out;
}

__device__ __forceinline__ float4 mul4_s(float4 a, float s, float4 w) {
  return make_float4(a.x * s * w.x, a.y * s * w.y, a.z * s * w.z, a.w * s * w.w);
}

__device__ __forceinline__ Float8 mul8_s(Float8 a, float s, Float8 w) {
  Float8 out;
  out.lo = mul4_s(a.lo, s, w.lo);
  out.hi = mul4_s(a.hi, s, w.hi);
  return out;
}

__device__ __forceinline__ float4 linear4(float rho, float4 rv, float beta, float4 u) {
  return make_float4(
      rho * rv.x + beta * u.x,
      rho * rv.y + beta * u.y,
      rho * rv.z + beta * u.z,
      rho * rv.w + beta * u.w);
}

__device__ __forceinline__ Float8 linear8(float rho, Float8 rv, float beta, Float8 u) {
  Float8 out;
  out.lo = linear4(rho, rv.lo, beta, u.lo);
  out.hi = linear4(rho, rv.hi, beta, u.hi);
  return out;
}

__device__ __forceinline__ float load_alpha_fallback(
    const unsigned char* logit_raw, unsigned int s, bool logit_is_f32, bool r_is_f32) {
  const float a = sigmoid_f32(load_scalar(logit_raw, static_cast<size_t>(s), logit_is_f32));
  return r_is_f32 ? a : __bfloat162float(__float2bfloat16_rn(a));
}

}  // namespace nc_wr

// ============================================================================
// 1. nemochonk_wide_read_norm
//    Grid: (T, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_read_norm(
    const unsigned char* __restrict__ R_raw,
    const unsigned char* __restrict__ read_logit_raw,
    const unsigned char* __restrict__ norm_w_raw,
    nv_bfloat16* __restrict__ out,
    unsigned int T,
    unsigned int S,
    unsigned int D,
    float eps,
    unsigned int flags) {
  using namespace nc_wr;
  const unsigned int t = blockIdx.x;
  if (t >= T) return;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const bool r_is_f32 = (flags & 1u) != 0u;
  const bool logit_is_f32 = ((flags >> 1u) & 1u) != 0u;
  const bool w_is_f32 = ((flags >> 2u) & 1u) != 0u;

  __shared__ float sh_alpha[64];
  __shared__ float sh_sq[8];

  for (unsigned int s = tid; s < S && s < 64u; s += kWideThreads) {
    const float a = sigmoid_f32(load_scalar(read_logit_raw, static_cast<size_t>(s), logit_is_f32));
    sh_alpha[s] = r_is_f32 ? a : __bfloat162float(__float2bfloat16_rn(a));
  }
  __syncthreads();

  if ((D & 7u) == 0u) {
    const unsigned int D8 = D >> 3u;
    const size_t r_t_base8 = static_cast<size_t>(t) * S * D8;
    const size_t out_base8 = static_cast<size_t>(t) * D8;
    const bool single_pass = (D8 <= kWideThreads * kWideCacheCap8);
    uint4* out8 = reinterpret_cast<uint4*>(out);

    if (single_pass) {
      uint4 mix_cache[kWideCacheCap8];
      float local_sq = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          Float8 acc = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
          for (unsigned int s = 0u; s < S; ++s) {
            const float a = (s < 64u)
                ? sh_alpha[s]
                : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
            const Float8 rv = load_vec8(R_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
            acc = fma8(a, rv, acc);
          }
          const uint4 m_bf = pack_bf16x8(acc);
          const Float8 m_f = unpack_bf16x8(m_bf);
          local_sq += dot8(m_f, m_f);
          mix_cache[ci] = m_bf;
        }
      }

      const float w_sq = warp_sum(local_sq);
      if (lane == 0u) sh_sq[warp] = w_sq;
      __syncthreads();

      float total_sq = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
      const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          const Float8 m_f = unpack_bf16x8(mix_cache[ci]);
          const Float8 w = load_vec8(norm_w_raw, static_cast<size_t>(d8), w_is_f32);
          out8[out_base8 + d8] = pack_bf16x8(mul8_s(m_f, inv_rms, w));
        }
      }
      return;
    }

    float local_sq = 0.0f;
    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 acc = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        const Float8 rv = load_vec8(R_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
        acc = fma8(a, rv, acc);
      }
      const Float8 m_f = unpack_bf16x8(pack_bf16x8(acc));
      local_sq += dot8(m_f, m_f);
    }

    const float w_sq = warp_sum(local_sq);
    if (lane == 0u) sh_sq[warp] = w_sq;
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
    const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 acc = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        const Float8 rv = load_vec8(R_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
        acc = fma8(a, rv, acc);
      }
      const Float8 m_f = unpack_bf16x8(pack_bf16x8(acc));
      const Float8 w = load_vec8(norm_w_raw, static_cast<size_t>(d8), w_is_f32);
      out8[out_base8 + d8] = pack_bf16x8(mul8_s(m_f, inv_rms, w));
    }
    return;
  }
)cuda"
R"cuda(
  if ((D & 3u) == 0u) {
    const unsigned int D4 = D >> 2u;
    const size_t r_t_base4 = static_cast<size_t>(t) * S * D4;
    const size_t out_base4 = static_cast<size_t>(t) * D4;
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);
    uint2* out4 = reinterpret_cast<uint2*>(out);

    if (single_pass) {
      uint2 mix_cache[kWideCacheCap4];
      float local_sq = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (unsigned int s = 0u; s < S; ++s) {
            const float a = (s < 64u)
                ? sh_alpha[s]
                : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
            const float4 rv = load_vec4(R_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
            acc = fma4(a, rv, acc);
          }
          const uint2 m_bf = pack_bf16x4(acc);
          const float4 m_f = unpack_bf16x4(m_bf);
          local_sq += dot4(m_f, m_f);
          mix_cache[ci] = m_bf;
        }
      }

      const float w_sq = warp_sum(local_sq);
      if (lane == 0u) sh_sq[warp] = w_sq;
      __syncthreads();

      float total_sq = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
      const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          const float4 m_f = unpack_bf16x4(mix_cache[ci]);
          const float4 w = load_vec4(norm_w_raw, static_cast<size_t>(d4), w_is_f32);
          out4[out_base4 + d4] = pack_bf16x4(mul4_s(m_f, inv_rms, w));
        }
      }
      return;
    }

    float local_sq = 0.0f;
    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        const float4 rv = load_vec4(R_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
        acc = fma4(a, rv, acc);
      }
      const float4 m_f = unpack_bf16x4(pack_bf16x4(acc));
      local_sq += dot4(m_f, m_f);
    }

    const float w_sq = warp_sum(local_sq);
    if (lane == 0u) sh_sq[warp] = w_sq;
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
    const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        const float4 rv = load_vec4(R_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
        acc = fma4(a, rv, acc);
      }
      const float4 m_f = unpack_bf16x4(pack_bf16x4(acc));
      const float4 w = load_vec4(norm_w_raw, static_cast<size_t>(d4), w_is_f32);
      out4[out_base4 + d4] = pack_bf16x4(mul4_s(m_f, inv_rms, w));
    }
    return;
  }

  const size_t r_t_base = static_cast<size_t>(t) * S * D;
  const size_t out_base = static_cast<size_t>(t) * D;
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  nv_bfloat16 mix_cache[kWideCacheCap];
  float local_sq = 0.0f;
  unsigned int c_idx = 0u;

  for (unsigned int d = tid; d < D; d += kWideThreads) {
    float acc = 0.0f;
    for (unsigned int s = 0u; s < S; ++s) {
      const float a = (s < 64u)
          ? sh_alpha[s]
          : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
      acc += a * load_scalar(R_raw, r_t_base + static_cast<size_t>(s) * D + d, r_is_f32);
    }
    const nv_bfloat16 m_bf = __float2bfloat16_rn(acc);
    const float m_f = __bfloat162float(m_bf);
    local_sq += m_f * m_f;
    if (single_pass) {
      mix_cache[c_idx++] = m_bf;
    }
  }

  const float w_sq = warp_sum(local_sq);
  if (lane == 0u) sh_sq[warp] = w_sq;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
  const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

  if (single_pass) {
    c_idx = 0u;
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      const float m_f = __bfloat162float(mix_cache[c_idx++]);
      const float w = load_scalar(norm_w_raw, static_cast<size_t>(d), w_is_f32);
      out[out_base + d] = __float2bfloat16_rn(m_f * inv_rms * w);
    }
  } else {
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      float acc = 0.0f;
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        acc += a * load_scalar(R_raw, r_t_base + static_cast<size_t>(s) * D + d, r_is_f32);
      }
      const float m_f = __bfloat162float(__float2bfloat16_rn(acc));
      const float w = load_scalar(norm_w_raw, static_cast<size_t>(d), w_is_f32);
      out[out_base + d] = __float2bfloat16_rn(m_f * inv_rms * w);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2. nemochonk_wide_dual_read_norm
//    Grid: (T, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_dual_read_norm(
    const unsigned char* __restrict__ R_raw,
    const unsigned char* __restrict__ read_logit_a_raw,
    const unsigned char* __restrict__ norm_w_a_raw,
    const unsigned char* __restrict__ read_logit_b_raw,
    const unsigned char* __restrict__ norm_w_b_raw,
    nv_bfloat16* __restrict__ out_a,
    nv_bfloat16* __restrict__ out_b,
    unsigned int T,
    unsigned int S,
    unsigned int D,
    float eps,
    unsigned int flags) {
  using namespace nc_wr;
  const unsigned int t = blockIdx.x;
  if (t >= T) return;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const bool r_is_f32 = (flags & 1u) != 0u;
  const bool logit_a_is_f32 = ((flags >> 1u) & 1u) != 0u;
  const bool w_a_is_f32 = ((flags >> 2u) & 1u) != 0u;
  const bool logit_b_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool w_b_is_f32 = ((flags >> 4u) & 1u) != 0u;

  __shared__ float sh_alpha_a[64];
  __shared__ float sh_alpha_b[64];
  __shared__ float sh_sq_a[8];
  __shared__ float sh_sq_b[8];

  for (unsigned int s = tid; s < S && s < 64u; s += kWideThreads) {
    const float aa =
        sigmoid_f32(load_scalar(read_logit_a_raw, static_cast<size_t>(s), logit_a_is_f32));
    const float ab =
        sigmoid_f32(load_scalar(read_logit_b_raw, static_cast<size_t>(s), logit_b_is_f32));
    sh_alpha_a[s] = r_is_f32 ? aa : __bfloat162float(__float2bfloat16_rn(aa));
    sh_alpha_b[s] = r_is_f32 ? ab : __bfloat162float(__float2bfloat16_rn(ab));
  }
  __syncthreads();

  if ((D & 7u) == 0u) {
    const unsigned int D8 = D >> 3u;
    const size_t r_t_base8 = static_cast<size_t>(t) * S * D8;
    const size_t out_base8 = static_cast<size_t>(t) * D8;
    const bool single_pass = (D8 <= kWideThreads * kWideCacheCap8);
    uint4* oa8 = reinterpret_cast<uint4*>(out_a);
    uint4* ob8 = reinterpret_cast<uint4*>(out_b);

    if (single_pass) {
      uint4 cache_a[kWideCacheCap8];
      uint4 cache_b[kWideCacheCap8];
      float local_sq_a = 0.0f;
      float local_sq_b = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          Float8 acc_a = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
          Float8 acc_b = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
          for (unsigned int s = 0u; s < S; ++s) {
            const float aa = (s < 64u)
                ? sh_alpha_a[s]
                : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
            const float ab = (s < 64u)
                ? sh_alpha_b[s]
                : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
            const Float8 rv = load_vec8(R_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
            acc_a = fma8(aa, rv, acc_a);
            acc_b = fma8(ab, rv, acc_b);
          }
          const uint4 ma_bf = pack_bf16x8(acc_a);
          const uint4 mb_bf = pack_bf16x8(acc_b);
          const Float8 ma_f = unpack_bf16x8(ma_bf);
          const Float8 mb_f = unpack_bf16x8(mb_bf);
          local_sq_a += dot8(ma_f, ma_f);
          local_sq_b += dot8(mb_f, mb_f);
          cache_a[ci] = ma_bf;
          cache_b[ci] = mb_bf;
        }
      }

      const float w_sq_a = warp_sum(local_sq_a);
      const float w_sq_b = warp_sum(local_sq_b);
      if (lane == 0u) {
        sh_sq_a[warp] = w_sq_a;
        sh_sq_b[warp] = w_sq_b;
      }
      __syncthreads();

      float total_sq_a = 0.0f;
      float total_sq_b = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) {
        total_sq_a += sh_sq_a[g];
        total_sq_b += sh_sq_b[g];
      }
      const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
      const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          const Float8 ma_f = unpack_bf16x8(cache_a[ci]);
          const Float8 mb_f = unpack_bf16x8(cache_b[ci]);
          const Float8 wa = load_vec8(norm_w_a_raw, static_cast<size_t>(d8), w_a_is_f32);
          const Float8 wb = load_vec8(norm_w_b_raw, static_cast<size_t>(d8), w_b_is_f32);
          oa8[out_base8 + d8] = pack_bf16x8(mul8_s(ma_f, inv_rms_a, wa));
          ob8[out_base8 + d8] = pack_bf16x8(mul8_s(mb_f, inv_rms_b, wb));
        }
      }
      return;
    }

    float local_sq_a = 0.0f;
    float local_sq_b = 0.0f;
    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 acc_a = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      Float8 acc_b = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const Float8 rv = load_vec8(R_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
        acc_a = fma8(aa, rv, acc_a);
        acc_b = fma8(ab, rv, acc_b);
      }
      const Float8 ma_f = unpack_bf16x8(pack_bf16x8(acc_a));
      const Float8 mb_f = unpack_bf16x8(pack_bf16x8(acc_b));
      local_sq_a += dot8(ma_f, ma_f);
      local_sq_b += dot8(mb_f, mb_f);
    }

    const float w_sq_a = warp_sum(local_sq_a);
    const float w_sq_b = warp_sum(local_sq_b);
    if (lane == 0u) {
      sh_sq_a[warp] = w_sq_a;
      sh_sq_b[warp] = w_sq_b;
    }
    __syncthreads();

    float total_sq_a = 0.0f;
    float total_sq_b = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      total_sq_a += sh_sq_a[g];
      total_sq_b += sh_sq_b[g];
    }
    const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
    const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 acc_a = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      Float8 acc_b = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const Float8 rv = load_vec8(R_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
        acc_a = fma8(aa, rv, acc_a);
        acc_b = fma8(ab, rv, acc_b);
      }
      const Float8 ma_f = unpack_bf16x8(pack_bf16x8(acc_a));
      const Float8 mb_f = unpack_bf16x8(pack_bf16x8(acc_b));
      const Float8 wa = load_vec8(norm_w_a_raw, static_cast<size_t>(d8), w_a_is_f32);
      const Float8 wb = load_vec8(norm_w_b_raw, static_cast<size_t>(d8), w_b_is_f32);
      oa8[out_base8 + d8] = pack_bf16x8(mul8_s(ma_f, inv_rms_a, wa));
      ob8[out_base8 + d8] = pack_bf16x8(mul8_s(mb_f, inv_rms_b, wb));
    }
    return;
  }
)cuda"
R"cuda(
  if ((D & 3u) == 0u) {
    const unsigned int D4 = D >> 2u;
    const size_t r_t_base4 = static_cast<size_t>(t) * S * D4;
    const size_t out_base4 = static_cast<size_t>(t) * D4;
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);
    uint2* oa4 = reinterpret_cast<uint2*>(out_a);
    uint2* ob4 = reinterpret_cast<uint2*>(out_b);

    if (single_pass) {
      uint2 cache_a[kWideCacheCap4];
      uint2 cache_b[kWideCacheCap4];
      float local_sq_a = 0.0f;
      float local_sq_b = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          float4 acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          float4 acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (unsigned int s = 0u; s < S; ++s) {
            const float aa = (s < 64u)
                ? sh_alpha_a[s]
                : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
            const float ab = (s < 64u)
                ? sh_alpha_b[s]
                : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
            const float4 rv = load_vec4(R_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
            acc_a = fma4(aa, rv, acc_a);
            acc_b = fma4(ab, rv, acc_b);
          }
          const uint2 ma_bf = pack_bf16x4(acc_a);
          const uint2 mb_bf = pack_bf16x4(acc_b);
          const float4 ma_f = unpack_bf16x4(ma_bf);
          const float4 mb_f = unpack_bf16x4(mb_bf);
          local_sq_a += dot4(ma_f, ma_f);
          local_sq_b += dot4(mb_f, mb_f);
          cache_a[ci] = ma_bf;
          cache_b[ci] = mb_bf;
        }
      }

      const float w_sq_a = warp_sum(local_sq_a);
      const float w_sq_b = warp_sum(local_sq_b);
      if (lane == 0u) {
        sh_sq_a[warp] = w_sq_a;
        sh_sq_b[warp] = w_sq_b;
      }
      __syncthreads();

      float total_sq_a = 0.0f;
      float total_sq_b = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) {
        total_sq_a += sh_sq_a[g];
        total_sq_b += sh_sq_b[g];
      }
      const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
      const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          const float4 ma_f = unpack_bf16x4(cache_a[ci]);
          const float4 mb_f = unpack_bf16x4(cache_b[ci]);
          const float4 wa = load_vec4(norm_w_a_raw, static_cast<size_t>(d4), w_a_is_f32);
          const float4 wb = load_vec4(norm_w_b_raw, static_cast<size_t>(d4), w_b_is_f32);
          oa4[out_base4 + d4] = pack_bf16x4(mul4_s(ma_f, inv_rms_a, wa));
          ob4[out_base4 + d4] = pack_bf16x4(mul4_s(mb_f, inv_rms_b, wb));
        }
      }
      return;
    }

    float local_sq_a = 0.0f;
    float local_sq_b = 0.0f;
    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float4 rv = load_vec4(R_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
        acc_a = fma4(aa, rv, acc_a);
        acc_b = fma4(ab, rv, acc_b);
      }
      const float4 ma_f = unpack_bf16x4(pack_bf16x4(acc_a));
      const float4 mb_f = unpack_bf16x4(pack_bf16x4(acc_b));
      local_sq_a += dot4(ma_f, ma_f);
      local_sq_b += dot4(mb_f, mb_f);
    }

    const float w_sq_a = warp_sum(local_sq_a);
    const float w_sq_b = warp_sum(local_sq_b);
    if (lane == 0u) {
      sh_sq_a[warp] = w_sq_a;
      sh_sq_b[warp] = w_sq_b;
    }
    __syncthreads();

    float total_sq_a = 0.0f;
    float total_sq_b = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      total_sq_a += sh_sq_a[g];
      total_sq_b += sh_sq_b[g];
    }
    const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
    const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float4 rv = load_vec4(R_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
        acc_a = fma4(aa, rv, acc_a);
        acc_b = fma4(ab, rv, acc_b);
      }
      const float4 ma_f = unpack_bf16x4(pack_bf16x4(acc_a));
      const float4 mb_f = unpack_bf16x4(pack_bf16x4(acc_b));
      const float4 wa = load_vec4(norm_w_a_raw, static_cast<size_t>(d4), w_a_is_f32);
      const float4 wb = load_vec4(norm_w_b_raw, static_cast<size_t>(d4), w_b_is_f32);
      oa4[out_base4 + d4] = pack_bf16x4(mul4_s(ma_f, inv_rms_a, wa));
      ob4[out_base4 + d4] = pack_bf16x4(mul4_s(mb_f, inv_rms_b, wb));
    }
    return;
  }

  const size_t r_t_base = static_cast<size_t>(t) * S * D;
  const size_t out_base = static_cast<size_t>(t) * D;
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  nv_bfloat16 cache_a[kWideCacheCap];
  nv_bfloat16 cache_b[kWideCacheCap];
  float local_sq_a = 0.0f;
  float local_sq_b = 0.0f;
  unsigned int c_idx = 0u;

  for (unsigned int d = tid; d < D; d += kWideThreads) {
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (unsigned int s = 0u; s < S; ++s) {
      const float aa = (s < 64u)
          ? sh_alpha_a[s]
          : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
      const float ab = (s < 64u)
          ? sh_alpha_b[s]
          : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
      const float rv = load_scalar(R_raw, r_t_base + static_cast<size_t>(s) * D + d, r_is_f32);
      acc_a += aa * rv;
      acc_b += ab * rv;
    }
    const nv_bfloat16 ma_bf = __float2bfloat16_rn(acc_a);
    const nv_bfloat16 mb_bf = __float2bfloat16_rn(acc_b);
    const float ma_f = __bfloat162float(ma_bf);
    const float mb_f = __bfloat162float(mb_bf);
    local_sq_a += ma_f * ma_f;
    local_sq_b += mb_f * mb_f;
    if (single_pass) {
      cache_a[c_idx] = ma_bf;
      cache_b[c_idx] = mb_bf;
      ++c_idx;
    }
  }

  const float w_sq_a = warp_sum(local_sq_a);
  const float w_sq_b = warp_sum(local_sq_b);
  if (lane == 0u) {
    sh_sq_a[warp] = w_sq_a;
    sh_sq_b[warp] = w_sq_b;
  }
  __syncthreads();

  float total_sq_a = 0.0f;
  float total_sq_b = 0.0f;
#pragma unroll
  for (unsigned int g = 0u; g < 8u; ++g) {
    total_sq_a += sh_sq_a[g];
    total_sq_b += sh_sq_b[g];
  }
  const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
  const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

  if (single_pass) {
    c_idx = 0u;
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      const float ma_f = __bfloat162float(cache_a[c_idx]);
      const float mb_f = __bfloat162float(cache_b[c_idx]);
      ++c_idx;
      const float wa = load_scalar(norm_w_a_raw, static_cast<size_t>(d), w_a_is_f32);
      const float wb = load_scalar(norm_w_b_raw, static_cast<size_t>(d), w_b_is_f32);
      out_a[out_base + d] = __float2bfloat16_rn(ma_f * inv_rms_a * wa);
      out_b[out_base + d] = __float2bfloat16_rn(mb_f * inv_rms_b * wb);
    }
  } else {
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      float acc_a = 0.0f;
      float acc_b = 0.0f;
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float rv = load_scalar(R_raw, r_t_base + static_cast<size_t>(s) * D + d, r_is_f32);
        acc_a += aa * rv;
        acc_b += ab * rv;
      }
      const float ma_f = __bfloat162float(__float2bfloat16_rn(acc_a));
      const float mb_f = __bfloat162float(__float2bfloat16_rn(acc_b));
      const float wa = load_scalar(norm_w_a_raw, static_cast<size_t>(d), w_a_is_f32);
      const float wb = load_scalar(norm_w_b_raw, static_cast<size_t>(d), w_b_is_f32);
      out_a[out_base + d] = __float2bfloat16_rn(ma_f * inv_rms_a * wa);
      out_b[out_base + d] = __float2bfloat16_rn(mb_f * inv_rms_b * wb);
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// 3. nemochonk_wide_write
//    Grid: (ceil(vec_D / 256), T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write(
    const unsigned char* R_raw,
    const unsigned char* __restrict__ u_a_raw,
    const unsigned char* __restrict__ u_b_raw,
    const unsigned char* __restrict__ write_logit_raw,
    const unsigned char* __restrict__ retention_logit_raw,
    unsigned char* R_out_raw,
    unsigned int T,
    unsigned int S,
    unsigned int D,
    float max_forget,
    unsigned int flags) {
  using namespace nc_wr;
  const unsigned int t = blockIdx.y;
  if (t >= T) return;
  const unsigned int tid = threadIdx.x;

  const bool r_is_f32 = (flags & 1u) != 0u;
  const bool has_u_b = ((flags >> 1u) & 1u) != 0u;
  const bool u_a_is_f32 = ((flags >> 2u) & 1u) != 0u;
  const bool u_b_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool wlogit_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool rlogit_is_f32 = ((flags >> 5u) & 1u) != 0u;

  __shared__ float sh_beta[64];
  __shared__ float sh_rho[64];
  for (unsigned int s = tid; s < S && s < 64u; s += kWideThreads) {
    const float wl = load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32);
    const float rl = load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32);
    sh_beta[s] = 2.0f * sigmoid_f32(wl);
    sh_rho[s] = 1.0f - max_forget * sigmoid_f32(-rl);
  }
  __syncthreads();

  if ((D & 7u) == 0u) {
    const unsigned int D8 = D >> 3u;
    const unsigned int d8 = blockIdx.x * kWideThreads + tid;
    if (d8 >= D8) return;
    const size_t u_idx8 = static_cast<size_t>(t) * D8 + d8;
    Float8 u = load_vec8(u_a_raw, u_idx8, u_a_is_f32);
    if (has_u_b) {
      u = add8(u, load_vec8(u_b_raw, u_idx8, u_b_is_f32));
    }
    const size_t r_t_base8 = static_cast<size_t>(t) * S * D8 + d8;
    for (unsigned int s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? sh_beta[s]
          : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? sh_rho[s]
          : (1.0f - max_forget *
                 sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
      const size_t r_idx8 = r_t_base8 + static_cast<size_t>(s) * D8;
      const Float8 rv = load_vec8(R_raw, r_idx8, r_is_f32);
      store_vec8(R_out_raw, r_idx8, linear8(rho, rv, beta, u), r_is_f32);
    }
    return;
  }

  if ((D & 3u) == 0u) {
    const unsigned int D4 = D >> 2u;
    const unsigned int d4 = blockIdx.x * kWideThreads + tid;
    if (d4 >= D4) return;
    const size_t u_idx4 = static_cast<size_t>(t) * D4 + d4;
    float4 u = load_vec4(u_a_raw, u_idx4, u_a_is_f32);
    if (has_u_b) {
      u = add4(u, load_vec4(u_b_raw, u_idx4, u_b_is_f32));
    }
    const size_t r_t_base4 = static_cast<size_t>(t) * S * D4 + d4;
    for (unsigned int s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? sh_beta[s]
          : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? sh_rho[s]
          : (1.0f - max_forget *
                 sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
      const size_t r_idx4 = r_t_base4 + static_cast<size_t>(s) * D4;
      const float4 rv = load_vec4(R_raw, r_idx4, r_is_f32);
      store_vec4(R_out_raw, r_idx4, linear4(rho, rv, beta, u), r_is_f32);
    }
    return;
  }

  const unsigned int d = blockIdx.x * kWideThreads + tid;
  if (d >= D) return;
  const size_t u_idx = static_cast<size_t>(t) * D + d;
  float u = load_scalar(u_a_raw, u_idx, u_a_is_f32);
  if (has_u_b) {
    u += load_scalar(u_b_raw, u_idx, u_b_is_f32);
  }
  const size_t r_t_base = static_cast<size_t>(t) * S * D + d;
  for (unsigned int s = 0u; s < S; ++s) {
    const float beta = (s < 64u)
        ? sh_beta[s]
        : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
    const float rho = (s < 64u)
        ? sh_rho[s]
        : (1.0f - max_forget *
               sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
    const size_t r_idx = r_t_base + static_cast<size_t>(s) * D;
    const float rv = load_scalar(R_raw, r_idx, r_is_f32);
    store_scalar(R_out_raw, r_idx, rho * rv + beta * u, r_is_f32);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 4. nemochonk_wide_write_read_norm
//    Grid: (T, 1, 1), Block: (256, 1, 1)
//    Single-pass: writes R_out[t, s, d] AND accumulates mix[t, d] in registers
//    with ZERO DRAM re-read of R_out, then RMSNorm -> x_next[t, d] BF16.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write_read_norm(
    const unsigned char* R_raw,
    const unsigned char* __restrict__ u_a_raw,
    const unsigned char* __restrict__ u_b_raw,
    const unsigned char* __restrict__ write_logit_raw,
    const unsigned char* __restrict__ retention_logit_raw,
    const unsigned char* __restrict__ next_read_logit_raw,
    const unsigned char* __restrict__ next_norm_w_raw,
    unsigned char* R_out_raw,
    nv_bfloat16* __restrict__ x_next,
    unsigned int T,
    unsigned int S,
    unsigned int D,
    float max_forget,
    float eps,
    unsigned int flags) {
  using namespace nc_wr;
  const unsigned int t = blockIdx.x;
  if (t >= T) return;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const bool r_is_f32 = (flags & 1u) != 0u;
  const bool has_u_b = ((flags >> 1u) & 1u) != 0u;
  const bool u_a_is_f32 = ((flags >> 2u) & 1u) != 0u;
  const bool u_b_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool wlogit_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool rlogit_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool logit_a_is_f32 = ((flags >> 6u) & 1u) != 0u;
  const bool w_a_is_f32 = ((flags >> 7u) & 1u) != 0u;

  __shared__ float sh_beta[64];
  __shared__ float sh_rho[64];
  __shared__ float sh_alpha[64];
  __shared__ float sh_sq[8];

  for (unsigned int s = tid; s < S && s < 64u; s += kWideThreads) {
    const float wl = load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32);
    const float rl = load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32);
    const float al = load_scalar(next_read_logit_raw, static_cast<size_t>(s), logit_a_is_f32);
    sh_beta[s] = 2.0f * sigmoid_f32(wl);
    sh_rho[s] = 1.0f - max_forget * sigmoid_f32(-rl);
    const float a = sigmoid_f32(al);
    sh_alpha[s] = r_is_f32 ? a : __bfloat162float(__float2bfloat16_rn(a));
  }
  __syncthreads();

  if ((D & 7u) == 0u) {
    const unsigned int D8 = D >> 3u;
    const size_t r_t_base8 = static_cast<size_t>(t) * S * D8;
    const size_t row_base8 = static_cast<size_t>(t) * D8;
    const bool single_pass = (D8 <= kWideThreads * kWideCacheCap8);
    uint4* out8 = reinterpret_cast<uint4*>(x_next);

    if (single_pass) {
      uint4 mix_cache[kWideCacheCap8];
      float local_sq = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          Float8 u = load_vec8(u_a_raw, row_base8 + d8, u_a_is_f32);
          if (has_u_b) {
            u = add8(u, load_vec8(u_b_raw, row_base8 + d8, u_b_is_f32));
          }
          Float8 acc = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
          for (unsigned int s = 0u; s < S; ++s) {
            const float beta = (s < 64u)
                ? sh_beta[s]
                : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
            const float rho = (s < 64u)
                ? sh_rho[s]
                : (1.0f - max_forget *
                       sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
            const float a = (s < 64u)
                ? sh_alpha[s]
                : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
            const size_t r_idx8 = r_t_base8 + static_cast<size_t>(s) * D8 + d8;
            const Float8 rv = load_vec8(R_raw, r_idx8, r_is_f32);
            const Float8 r_new = linear8(rho, rv, beta, u);
            Float8 r_eff;
            if (r_is_f32) {
              float4* p = reinterpret_cast<float4*>(R_out_raw) + r_idx8 * 2u;
              p[0] = r_new.lo;
              p[1] = r_new.hi;
              r_eff = r_new;
            } else {
              const uint4 r_bf = pack_bf16x8(r_new);
              reinterpret_cast<uint4*>(R_out_raw)[r_idx8] = r_bf;
              r_eff = unpack_bf16x8(r_bf);
            }
            acc = fma8(a, r_eff, acc);
          }
          const uint4 m_bf = pack_bf16x8(acc);
          const Float8 m_f = unpack_bf16x8(m_bf);
          local_sq += dot8(m_f, m_f);
          mix_cache[ci] = m_bf;
        }
      }

      const float w_sq = warp_sum(local_sq);
      if (lane == 0u) sh_sq[warp] = w_sq;
      __syncthreads();

      float total_sq = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
      const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          const Float8 m_f = unpack_bf16x8(mix_cache[ci]);
          const Float8 w = load_vec8(next_norm_w_raw, static_cast<size_t>(d8), w_a_is_f32);
          out8[row_base8 + d8] = pack_bf16x8(mul8_s(m_f, inv_rms, w));
        }
      }
      return;
    }

    float local_sq = 0.0f;
    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 u = load_vec8(u_a_raw, row_base8 + d8, u_a_is_f32);
      if (has_u_b) {
        u = add8(u, load_vec8(u_b_raw, row_base8 + d8, u_b_is_f32));
      }
      Float8 acc = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float beta = (s < 64u)
            ? sh_beta[s]
            : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
        const float rho = (s < 64u)
            ? sh_rho[s]
            : (1.0f - max_forget *
                   sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        const size_t r_idx8 = r_t_base8 + static_cast<size_t>(s) * D8 + d8;
        const Float8 rv = load_vec8(R_raw, r_idx8, r_is_f32);
        const Float8 r_new = linear8(rho, rv, beta, u);
        Float8 r_eff;
        if (r_is_f32) {
          float4* p = reinterpret_cast<float4*>(R_out_raw) + r_idx8 * 2u;
          p[0] = r_new.lo;
          p[1] = r_new.hi;
          r_eff = r_new;
        } else {
          const uint4 r_bf = pack_bf16x8(r_new);
          reinterpret_cast<uint4*>(R_out_raw)[r_idx8] = r_bf;
          r_eff = unpack_bf16x8(r_bf);
        }
        acc = fma8(a, r_eff, acc);
      }
      const Float8 m_f = unpack_bf16x8(pack_bf16x8(acc));
      local_sq += dot8(m_f, m_f);
    }

    const float w_sq = warp_sum(local_sq);
    if (lane == 0u) sh_sq[warp] = w_sq;
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
    const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 acc = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        const Float8 rv = load_vec8(R_out_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
        acc = fma8(a, rv, acc);
      }
      const Float8 m_f = unpack_bf16x8(pack_bf16x8(acc));
      const Float8 w = load_vec8(next_norm_w_raw, static_cast<size_t>(d8), w_a_is_f32);
      out8[row_base8 + d8] = pack_bf16x8(mul8_s(m_f, inv_rms, w));
    }
    return;
  }
)cuda"
R"cuda(
  if ((D & 3u) == 0u) {
    const unsigned int D4 = D >> 2u;
    const size_t r_t_base4 = static_cast<size_t>(t) * S * D4;
    const size_t row_base4 = static_cast<size_t>(t) * D4;
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);
    uint2* out4 = reinterpret_cast<uint2*>(x_next);

    if (single_pass) {
      uint2 mix_cache[kWideCacheCap4];
      float local_sq = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          float4 u = load_vec4(u_a_raw, row_base4 + d4, u_a_is_f32);
          if (has_u_b) {
            u = add4(u, load_vec4(u_b_raw, row_base4 + d4, u_b_is_f32));
          }
          float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (unsigned int s = 0u; s < S; ++s) {
            const float beta = (s < 64u)
                ? sh_beta[s]
                : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
            const float rho = (s < 64u)
                ? sh_rho[s]
                : (1.0f - max_forget *
                       sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
            const float a = (s < 64u)
                ? sh_alpha[s]
                : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
            const size_t r_idx4 = r_t_base4 + static_cast<size_t>(s) * D4 + d4;
            const float4 rv = load_vec4(R_raw, r_idx4, r_is_f32);
            const float4 r_new = linear4(rho, rv, beta, u);
            float4 r_eff;
            if (r_is_f32) {
              reinterpret_cast<float4*>(R_out_raw)[r_idx4] = r_new;
              r_eff = r_new;
            } else {
              const uint2 r_bf = pack_bf16x4(r_new);
              reinterpret_cast<uint2*>(R_out_raw)[r_idx4] = r_bf;
              r_eff = unpack_bf16x4(r_bf);
            }
            acc = fma4(a, r_eff, acc);
          }
          const uint2 m_bf = pack_bf16x4(acc);
          const float4 m_f = unpack_bf16x4(m_bf);
          local_sq += dot4(m_f, m_f);
          mix_cache[ci] = m_bf;
        }
      }

      const float w_sq = warp_sum(local_sq);
      if (lane == 0u) sh_sq[warp] = w_sq;
      __syncthreads();

      float total_sq = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
      const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          const float4 m_f = unpack_bf16x4(mix_cache[ci]);
          const float4 w = load_vec4(next_norm_w_raw, static_cast<size_t>(d4), w_a_is_f32);
          out4[row_base4 + d4] = pack_bf16x4(mul4_s(m_f, inv_rms, w));
        }
      }
      return;
    }

    float local_sq = 0.0f;
    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 u = load_vec4(u_a_raw, row_base4 + d4, u_a_is_f32);
      if (has_u_b) {
        u = add4(u, load_vec4(u_b_raw, row_base4 + d4, u_b_is_f32));
      }
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float beta = (s < 64u)
            ? sh_beta[s]
            : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
        const float rho = (s < 64u)
            ? sh_rho[s]
            : (1.0f - max_forget *
                   sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        const size_t r_idx4 = r_t_base4 + static_cast<size_t>(s) * D4 + d4;
        const float4 rv = load_vec4(R_raw, r_idx4, r_is_f32);
        const float4 r_new = linear4(rho, rv, beta, u);
        float4 r_eff;
        if (r_is_f32) {
          reinterpret_cast<float4*>(R_out_raw)[r_idx4] = r_new;
          r_eff = r_new;
        } else {
          const uint2 r_bf = pack_bf16x4(r_new);
          reinterpret_cast<uint2*>(R_out_raw)[r_idx4] = r_bf;
          r_eff = unpack_bf16x4(r_bf);
        }
        acc = fma4(a, r_eff, acc);
      }
      const float4 m_f = unpack_bf16x4(pack_bf16x4(acc));
      local_sq += dot4(m_f, m_f);
    }

    const float w_sq = warp_sum(local_sq);
    if (lane == 0u) sh_sq[warp] = w_sq;
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
    const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        const float4 rv = load_vec4(R_out_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
        acc = fma4(a, rv, acc);
      }
      const float4 m_f = unpack_bf16x4(pack_bf16x4(acc));
      const float4 w = load_vec4(next_norm_w_raw, static_cast<size_t>(d4), w_a_is_f32);
      out4[row_base4 + d4] = pack_bf16x4(mul4_s(m_f, inv_rms, w));
    }
    return;
  }

  const size_t r_t_base = static_cast<size_t>(t) * S * D;
  const size_t row_base = static_cast<size_t>(t) * D;
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  nv_bfloat16 mix_cache[kWideCacheCap];
  float local_sq = 0.0f;
  unsigned int c_idx = 0u;

  for (unsigned int d = tid; d < D; d += kWideThreads) {
    float u = load_scalar(u_a_raw, row_base + d, u_a_is_f32);
    if (has_u_b) {
      u += load_scalar(u_b_raw, row_base + d, u_b_is_f32);
    }
    float acc = 0.0f;
    for (unsigned int s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? sh_beta[s]
          : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? sh_rho[s]
          : (1.0f - max_forget *
                 sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
      const float a = (s < 64u)
          ? sh_alpha[s]
          : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
      const size_t r_idx = r_t_base + static_cast<size_t>(s) * D + d;
      const float rv = load_scalar(R_raw, r_idx, r_is_f32);
      const float r_new = rho * rv + beta * u;
      float r_eff;
      if (r_is_f32) {
        reinterpret_cast<float*>(R_out_raw)[r_idx] = r_new;
        r_eff = r_new;
      } else {
        const nv_bfloat16 r_bf = __float2bfloat16_rn(r_new);
        reinterpret_cast<nv_bfloat16*>(R_out_raw)[r_idx] = r_bf;
        r_eff = __bfloat162float(r_bf);
      }
      acc += a * r_eff;
    }
    const nv_bfloat16 m_bf = __float2bfloat16_rn(acc);
    const float m_f = __bfloat162float(m_bf);
    local_sq += m_f * m_f;
    if (single_pass) {
      mix_cache[c_idx++] = m_bf;
    }
  }

  const float w_sq = warp_sum(local_sq);
  if (lane == 0u) sh_sq[warp] = w_sq;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (unsigned int g = 0u; g < 8u; ++g) total_sq += sh_sq[g];
  const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

  if (single_pass) {
    c_idx = 0u;
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      const float m_f = __bfloat162float(mix_cache[c_idx++]);
      const float w = load_scalar(next_norm_w_raw, static_cast<size_t>(d), w_a_is_f32);
      x_next[row_base + d] = __float2bfloat16_rn(m_f * inv_rms * w);
    }
  } else {
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      float acc = 0.0f;
      for (unsigned int s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? sh_alpha[s]
            : load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        acc += a * load_scalar(R_out_raw, r_t_base + static_cast<size_t>(s) * D + d, r_is_f32);
      }
      const float m_f = __bfloat162float(__float2bfloat16_rn(acc));
      const float w = load_scalar(next_norm_w_raw, static_cast<size_t>(d), w_a_is_f32);
      x_next[row_base + d] = __float2bfloat16_rn(m_f * inv_rms * w);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5. nemochonk_wide_write_dual_read_norm
//    Grid: (T, 1, 1), Block: (256, 1, 1)
//    Single-pass: writes R_out[t, s, d] AND emits BOTH (x_a, x_b) in BF16
//    with ZERO DRAM re-read of R_out.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write_dual_read_norm(
    const unsigned char* R_raw,
    const unsigned char* __restrict__ u_a_raw,
    const unsigned char* __restrict__ u_b_raw,
    const unsigned char* __restrict__ write_logit_raw,
    const unsigned char* __restrict__ retention_logit_raw,
    const unsigned char* __restrict__ read_logit_a_raw,
    const unsigned char* __restrict__ norm_w_a_raw,
    const unsigned char* __restrict__ read_logit_b_raw,
    const unsigned char* __restrict__ norm_w_b_raw,
    unsigned char* R_out_raw,
    nv_bfloat16* __restrict__ x_a,
    nv_bfloat16* __restrict__ x_b,
    unsigned int T,
    unsigned int S,
    unsigned int D,
    float max_forget,
    float eps,
    unsigned int flags) {
  using namespace nc_wr;
  const unsigned int t = blockIdx.x;
  if (t >= T) return;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const bool r_is_f32 = (flags & 1u) != 0u;
  const bool has_u_b = ((flags >> 1u) & 1u) != 0u;
  const bool u_a_is_f32 = ((flags >> 2u) & 1u) != 0u;
  const bool u_b_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool wlogit_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool rlogit_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool logit_a_is_f32 = ((flags >> 6u) & 1u) != 0u;
  const bool w_a_is_f32 = ((flags >> 7u) & 1u) != 0u;
  const bool logit_b_is_f32 = ((flags >> 8u) & 1u) != 0u;
  const bool w_b_is_f32 = ((flags >> 9u) & 1u) != 0u;

  __shared__ float sh_beta[64];
  __shared__ float sh_rho[64];
  __shared__ float sh_alpha_a[64];
  __shared__ float sh_alpha_b[64];
  __shared__ float sh_sq_a[8];
  __shared__ float sh_sq_b[8];

  for (unsigned int s = tid; s < S && s < 64u; s += kWideThreads) {
    const float wl = load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32);
    const float rl = load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32);
    const float aa =
        sigmoid_f32(load_scalar(read_logit_a_raw, static_cast<size_t>(s), logit_a_is_f32));
    const float ab =
        sigmoid_f32(load_scalar(read_logit_b_raw, static_cast<size_t>(s), logit_b_is_f32));
    sh_beta[s] = 2.0f * sigmoid_f32(wl);
    sh_rho[s] = 1.0f - max_forget * sigmoid_f32(-rl);
    sh_alpha_a[s] = r_is_f32 ? aa : __bfloat162float(__float2bfloat16_rn(aa));
    sh_alpha_b[s] = r_is_f32 ? ab : __bfloat162float(__float2bfloat16_rn(ab));
  }
  __syncthreads();

  if ((D & 7u) == 0u) {
    const unsigned int D8 = D >> 3u;
    const size_t r_t_base8 = static_cast<size_t>(t) * S * D8;
    const size_t row_base8 = static_cast<size_t>(t) * D8;
    const bool single_pass = (D8 <= kWideThreads * kWideCacheCap8);
    uint4* xa8 = reinterpret_cast<uint4*>(x_a);
    uint4* xb8 = reinterpret_cast<uint4*>(x_b);

    if (single_pass) {
      uint4 cache_a[kWideCacheCap8];
      uint4 cache_b[kWideCacheCap8];
      float local_sq_a = 0.0f;
      float local_sq_b = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          Float8 u = load_vec8(u_a_raw, row_base8 + d8, u_a_is_f32);
          if (has_u_b) {
            u = add8(u, load_vec8(u_b_raw, row_base8 + d8, u_b_is_f32));
          }
          Float8 acc_a = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
          Float8 acc_b = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
          for (unsigned int s = 0u; s < S; ++s) {
            const float beta = (s < 64u)
                ? sh_beta[s]
                : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
            const float rho = (s < 64u)
                ? sh_rho[s]
                : (1.0f - max_forget *
                       sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
            const float aa = (s < 64u)
                ? sh_alpha_a[s]
                : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
            const float ab = (s < 64u)
                ? sh_alpha_b[s]
                : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
            const size_t r_idx8 = r_t_base8 + static_cast<size_t>(s) * D8 + d8;
            const Float8 rv = load_vec8(R_raw, r_idx8, r_is_f32);
            const Float8 r_new = linear8(rho, rv, beta, u);
            Float8 r_eff;
            if (r_is_f32) {
              float4* p = reinterpret_cast<float4*>(R_out_raw) + r_idx8 * 2u;
              p[0] = r_new.lo;
              p[1] = r_new.hi;
              r_eff = r_new;
            } else {
              const uint4 r_bf = pack_bf16x8(r_new);
              reinterpret_cast<uint4*>(R_out_raw)[r_idx8] = r_bf;
              r_eff = unpack_bf16x8(r_bf);
            }
            acc_a = fma8(aa, r_eff, acc_a);
            acc_b = fma8(ab, r_eff, acc_b);
          }
          const uint4 ma_bf = pack_bf16x8(acc_a);
          const uint4 mb_bf = pack_bf16x8(acc_b);
          const Float8 ma_f = unpack_bf16x8(ma_bf);
          const Float8 mb_f = unpack_bf16x8(mb_bf);
          local_sq_a += dot8(ma_f, ma_f);
          local_sq_b += dot8(mb_f, mb_f);
          cache_a[ci] = ma_bf;
          cache_b[ci] = mb_bf;
        }
      }

      const float w_sq_a = warp_sum(local_sq_a);
      const float w_sq_b = warp_sum(local_sq_b);
      if (lane == 0u) {
        sh_sq_a[warp] = w_sq_a;
        sh_sq_b[warp] = w_sq_b;
      }
      __syncthreads();

      float total_sq_a = 0.0f;
      float total_sq_b = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) {
        total_sq_a += sh_sq_a[g];
        total_sq_b += sh_sq_b[g];
      }
      const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
      const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap8; ++ci) {
        const unsigned int d8 = tid + ci * kWideThreads;
        if (d8 < D8) {
          const Float8 ma_f = unpack_bf16x8(cache_a[ci]);
          const Float8 mb_f = unpack_bf16x8(cache_b[ci]);
          const Float8 wa = load_vec8(norm_w_a_raw, static_cast<size_t>(d8), w_a_is_f32);
          const Float8 wb = load_vec8(norm_w_b_raw, static_cast<size_t>(d8), w_b_is_f32);
          xa8[row_base8 + d8] = pack_bf16x8(mul8_s(ma_f, inv_rms_a, wa));
          xb8[row_base8 + d8] = pack_bf16x8(mul8_s(mb_f, inv_rms_b, wb));
        }
      }
      return;
    }

    float local_sq_a = 0.0f;
    float local_sq_b = 0.0f;
    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 u = load_vec8(u_a_raw, row_base8 + d8, u_a_is_f32);
      if (has_u_b) {
        u = add8(u, load_vec8(u_b_raw, row_base8 + d8, u_b_is_f32));
      }
      Float8 acc_a = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      Float8 acc_b = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float beta = (s < 64u)
            ? sh_beta[s]
            : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
        const float rho = (s < 64u)
            ? sh_rho[s]
            : (1.0f - max_forget *
                   sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const size_t r_idx8 = r_t_base8 + static_cast<size_t>(s) * D8 + d8;
        const Float8 rv = load_vec8(R_raw, r_idx8, r_is_f32);
        const Float8 r_new = linear8(rho, rv, beta, u);
        Float8 r_eff;
        if (r_is_f32) {
          float4* p = reinterpret_cast<float4*>(R_out_raw) + r_idx8 * 2u;
          p[0] = r_new.lo;
          p[1] = r_new.hi;
          r_eff = r_new;
        } else {
          const uint4 r_bf = pack_bf16x8(r_new);
          reinterpret_cast<uint4*>(R_out_raw)[r_idx8] = r_bf;
          r_eff = unpack_bf16x8(r_bf);
        }
        acc_a = fma8(aa, r_eff, acc_a);
        acc_b = fma8(ab, r_eff, acc_b);
      }
      const Float8 ma_f = unpack_bf16x8(pack_bf16x8(acc_a));
      const Float8 mb_f = unpack_bf16x8(pack_bf16x8(acc_b));
      local_sq_a += dot8(ma_f, ma_f);
      local_sq_b += dot8(mb_f, mb_f);
    }

    const float w_sq_a = warp_sum(local_sq_a);
    const float w_sq_b = warp_sum(local_sq_b);
    if (lane == 0u) {
      sh_sq_a[warp] = w_sq_a;
      sh_sq_b[warp] = w_sq_b;
    }
    __syncthreads();

    float total_sq_a = 0.0f;
    float total_sq_b = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      total_sq_a += sh_sq_a[g];
      total_sq_b += sh_sq_b[g];
    }
    const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
    const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

    for (unsigned int d8 = tid; d8 < D8; d8 += kWideThreads) {
      Float8 acc_a = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      Float8 acc_b = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const Float8 rv = load_vec8(R_out_raw, r_t_base8 + static_cast<size_t>(s) * D8 + d8, r_is_f32);
        acc_a = fma8(aa, rv, acc_a);
        acc_b = fma8(ab, rv, acc_b);
      }
      const Float8 ma_f = unpack_bf16x8(pack_bf16x8(acc_a));
      const Float8 mb_f = unpack_bf16x8(pack_bf16x8(acc_b));
      const Float8 wa = load_vec8(norm_w_a_raw, static_cast<size_t>(d8), w_a_is_f32);
      const Float8 wb = load_vec8(norm_w_b_raw, static_cast<size_t>(d8), w_b_is_f32);
      xa8[row_base8 + d8] = pack_bf16x8(mul8_s(ma_f, inv_rms_a, wa));
      xb8[row_base8 + d8] = pack_bf16x8(mul8_s(mb_f, inv_rms_b, wb));
    }
    return;
  }
)cuda"
R"cuda(
  if ((D & 3u) == 0u) {
    const unsigned int D4 = D >> 2u;
    const size_t r_t_base4 = static_cast<size_t>(t) * S * D4;
    const size_t row_base4 = static_cast<size_t>(t) * D4;
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);
    uint2* xa4 = reinterpret_cast<uint2*>(x_a);
    uint2* xb4 = reinterpret_cast<uint2*>(x_b);

    if (single_pass) {
      uint2 cache_a[kWideCacheCap4];
      uint2 cache_b[kWideCacheCap4];
      float local_sq_a = 0.0f;
      float local_sq_b = 0.0f;
#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          float4 u = load_vec4(u_a_raw, row_base4 + d4, u_a_is_f32);
          if (has_u_b) {
            u = add4(u, load_vec4(u_b_raw, row_base4 + d4, u_b_is_f32));
          }
          float4 acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          float4 acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (unsigned int s = 0u; s < S; ++s) {
            const float beta = (s < 64u)
                ? sh_beta[s]
                : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
            const float rho = (s < 64u)
                ? sh_rho[s]
                : (1.0f - max_forget *
                       sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
            const float aa = (s < 64u)
                ? sh_alpha_a[s]
                : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
            const float ab = (s < 64u)
                ? sh_alpha_b[s]
                : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
            const size_t r_idx4 = r_t_base4 + static_cast<size_t>(s) * D4 + d4;
            const float4 rv = load_vec4(R_raw, r_idx4, r_is_f32);
            const float4 r_new = linear4(rho, rv, beta, u);
            float4 r_eff;
            if (r_is_f32) {
              reinterpret_cast<float4*>(R_out_raw)[r_idx4] = r_new;
              r_eff = r_new;
            } else {
              const uint2 r_bf = pack_bf16x4(r_new);
              reinterpret_cast<uint2*>(R_out_raw)[r_idx4] = r_bf;
              r_eff = unpack_bf16x4(r_bf);
            }
            acc_a = fma4(aa, r_eff, acc_a);
            acc_b = fma4(ab, r_eff, acc_b);
          }
          const uint2 ma_bf = pack_bf16x4(acc_a);
          const uint2 mb_bf = pack_bf16x4(acc_b);
          const float4 ma_f = unpack_bf16x4(ma_bf);
          const float4 mb_f = unpack_bf16x4(mb_bf);
          local_sq_a += dot4(ma_f, ma_f);
          local_sq_b += dot4(mb_f, mb_f);
          cache_a[ci] = ma_bf;
          cache_b[ci] = mb_bf;
        }
      }

      const float w_sq_a = warp_sum(local_sq_a);
      const float w_sq_b = warp_sum(local_sq_b);
      if (lane == 0u) {
        sh_sq_a[warp] = w_sq_a;
        sh_sq_b[warp] = w_sq_b;
      }
      __syncthreads();

      float total_sq_a = 0.0f;
      float total_sq_b = 0.0f;
#pragma unroll
      for (unsigned int g = 0u; g < 8u; ++g) {
        total_sq_a += sh_sq_a[g];
        total_sq_b += sh_sq_b[g];
      }
      const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
      const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

#pragma unroll
      for (unsigned int ci = 0u; ci < kWideCacheCap4; ++ci) {
        const unsigned int d4 = tid + ci * kWideThreads;
        if (d4 < D4) {
          const float4 ma_f = unpack_bf16x4(cache_a[ci]);
          const float4 mb_f = unpack_bf16x4(cache_b[ci]);
          const float4 wa = load_vec4(norm_w_a_raw, static_cast<size_t>(d4), w_a_is_f32);
          const float4 wb = load_vec4(norm_w_b_raw, static_cast<size_t>(d4), w_b_is_f32);
          xa4[row_base4 + d4] = pack_bf16x4(mul4_s(ma_f, inv_rms_a, wa));
          xb4[row_base4 + d4] = pack_bf16x4(mul4_s(mb_f, inv_rms_b, wb));
        }
      }
      return;
    }

    float local_sq_a = 0.0f;
    float local_sq_b = 0.0f;
    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 u = load_vec4(u_a_raw, row_base4 + d4, u_a_is_f32);
      if (has_u_b) {
        u = add4(u, load_vec4(u_b_raw, row_base4 + d4, u_b_is_f32));
      }
      float4 acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float beta = (s < 64u)
            ? sh_beta[s]
            : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
        const float rho = (s < 64u)
            ? sh_rho[s]
            : (1.0f - max_forget *
                   sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const size_t r_idx4 = r_t_base4 + static_cast<size_t>(s) * D4 + d4;
        const float4 rv = load_vec4(R_raw, r_idx4, r_is_f32);
        const float4 r_new = linear4(rho, rv, beta, u);
        float4 r_eff;
        if (r_is_f32) {
          reinterpret_cast<float4*>(R_out_raw)[r_idx4] = r_new;
          r_eff = r_new;
        } else {
          const uint2 r_bf = pack_bf16x4(r_new);
          reinterpret_cast<uint2*>(R_out_raw)[r_idx4] = r_bf;
          r_eff = unpack_bf16x4(r_bf);
        }
        acc_a = fma4(aa, r_eff, acc_a);
        acc_b = fma4(ab, r_eff, acc_b);
      }
      const float4 ma_f = unpack_bf16x4(pack_bf16x4(acc_a));
      const float4 mb_f = unpack_bf16x4(pack_bf16x4(acc_b));
      local_sq_a += dot4(ma_f, ma_f);
      local_sq_b += dot4(mb_f, mb_f);
    }

    const float w_sq_a = warp_sum(local_sq_a);
    const float w_sq_b = warp_sum(local_sq_b);
    if (lane == 0u) {
      sh_sq_a[warp] = w_sq_a;
      sh_sq_b[warp] = w_sq_b;
    }
    __syncthreads();

    float total_sq_a = 0.0f;
    float total_sq_b = 0.0f;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      total_sq_a += sh_sq_a[g];
      total_sq_b += sh_sq_b[g];
    }
    const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
    const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

    for (unsigned int d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float4 rv = load_vec4(R_out_raw, r_t_base4 + static_cast<size_t>(s) * D4 + d4, r_is_f32);
        acc_a = fma4(aa, rv, acc_a);
        acc_b = fma4(ab, rv, acc_b);
      }
      const float4 ma_f = unpack_bf16x4(pack_bf16x4(acc_a));
      const float4 mb_f = unpack_bf16x4(pack_bf16x4(acc_b));
      const float4 wa = load_vec4(norm_w_a_raw, static_cast<size_t>(d4), w_a_is_f32);
      const float4 wb = load_vec4(norm_w_b_raw, static_cast<size_t>(d4), w_b_is_f32);
      xa4[row_base4 + d4] = pack_bf16x4(mul4_s(ma_f, inv_rms_a, wa));
      xb4[row_base4 + d4] = pack_bf16x4(mul4_s(mb_f, inv_rms_b, wb));
    }
    return;
  }

  const size_t r_t_base = static_cast<size_t>(t) * S * D;
  const size_t row_base = static_cast<size_t>(t) * D;
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  nv_bfloat16 cache_a[kWideCacheCap];
  nv_bfloat16 cache_b[kWideCacheCap];
  float local_sq_a = 0.0f;
  float local_sq_b = 0.0f;
  unsigned int c_idx = 0u;

  for (unsigned int d = tid; d < D; d += kWideThreads) {
    float u = load_scalar(u_a_raw, row_base + d, u_a_is_f32);
    if (has_u_b) {
      u += load_scalar(u_b_raw, row_base + d, u_b_is_f32);
    }
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (unsigned int s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? sh_beta[s]
          : (2.0f * sigmoid_f32(load_scalar(write_logit_raw, static_cast<size_t>(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? sh_rho[s]
          : (1.0f - max_forget *
                 sigmoid_f32(-load_scalar(retention_logit_raw, static_cast<size_t>(s), rlogit_is_f32)));
      const float aa = (s < 64u)
          ? sh_alpha_a[s]
          : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
      const float ab = (s < 64u)
          ? sh_alpha_b[s]
          : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
      const size_t r_idx = r_t_base + static_cast<size_t>(s) * D + d;
      const float rv = load_scalar(R_raw, r_idx, r_is_f32);
      const float r_new = rho * rv + beta * u;
      float r_eff;
      if (r_is_f32) {
        reinterpret_cast<float*>(R_out_raw)[r_idx] = r_new;
        r_eff = r_new;
      } else {
        const nv_bfloat16 r_bf = __float2bfloat16_rn(r_new);
        reinterpret_cast<nv_bfloat16*>(R_out_raw)[r_idx] = r_bf;
        r_eff = __bfloat162float(r_bf);
      }
      acc_a += aa * r_eff;
      acc_b += ab * r_eff;
    }
    const nv_bfloat16 ma_bf = __float2bfloat16_rn(acc_a);
    const nv_bfloat16 mb_bf = __float2bfloat16_rn(acc_b);
    const float ma_f = __bfloat162float(ma_bf);
    const float mb_f = __bfloat162float(mb_bf);
    local_sq_a += ma_f * ma_f;
    local_sq_b += mb_f * mb_f;
    if (single_pass) {
      cache_a[c_idx] = ma_bf;
      cache_b[c_idx] = mb_bf;
      ++c_idx;
    }
  }

  const float w_sq_a = warp_sum(local_sq_a);
  const float w_sq_b = warp_sum(local_sq_b);
  if (lane == 0u) {
    sh_sq_a[warp] = w_sq_a;
    sh_sq_b[warp] = w_sq_b;
  }
  __syncthreads();

  float total_sq_a = 0.0f;
  float total_sq_b = 0.0f;
#pragma unroll
  for (unsigned int g = 0u; g < 8u; ++g) {
    total_sq_a += sh_sq_a[g];
    total_sq_b += sh_sq_b[g];
  }
  const float inv_rms_a = 1.0f / sqrtf(total_sq_a / static_cast<float>(D) + eps);
  const float inv_rms_b = 1.0f / sqrtf(total_sq_b / static_cast<float>(D) + eps);

  if (single_pass) {
    c_idx = 0u;
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      const float ma_f = __bfloat162float(cache_a[c_idx]);
      const float mb_f = __bfloat162float(cache_b[c_idx]);
      ++c_idx;
      const float wa = load_scalar(norm_w_a_raw, static_cast<size_t>(d), w_a_is_f32);
      const float wb = load_scalar(norm_w_b_raw, static_cast<size_t>(d), w_b_is_f32);
      x_a[row_base + d] = __float2bfloat16_rn(ma_f * inv_rms_a * wa);
      x_b[row_base + d] = __float2bfloat16_rn(mb_f * inv_rms_b * wb);
    }
  } else {
    for (unsigned int d = tid; d < D; d += kWideThreads) {
      float acc_a = 0.0f;
      float acc_b = 0.0f;
      for (unsigned int s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? sh_alpha_a[s]
            : load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? sh_alpha_b[s]
            : load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float rv = load_scalar(R_out_raw, r_t_base + static_cast<size_t>(s) * D + d, r_is_f32);
        acc_a += aa * rv;
        acc_b += ab * rv;
      }
      const float ma_f = __bfloat162float(__float2bfloat16_rn(acc_a));
      const float mb_f = __bfloat162float(__float2bfloat16_rn(acc_b));
      const float wa = load_scalar(norm_w_a_raw, static_cast<size_t>(d), w_a_is_f32);
      const float wb = load_scalar(norm_w_b_raw, static_cast<size_t>(d), w_b_is_f32);
      x_a[row_base + d] = __float2bfloat16_rn(ma_f * inv_rms_a * wa);
      x_b[row_base + d] = __float2bfloat16_rn(mb_f * inv_rms_b * wb);
    }
  }
}
)cuda"
