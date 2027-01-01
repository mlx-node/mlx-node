R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ============================================================================
// NemoChonk CUDA MXFP4 LatentMoE, Router, and ClampedReLU2 Kernels
// Requires `cuda/ptx_helpers.cu.inc` prepended before this file.
//
// Target architectures:
//   - Blackwell CUDA 13.2+ (sm_120a/sm_121a): PTX 9.2 cvt.rn.bf16x2.e2m1x2
//                                             + mul.rn.bf16x2 + m16n8k16 BF16 MMA
//   - Blackwell CUDA 12.8..13.1:              PTX cvt.rn.f16x2.e2m1x2
//   - Hopper / Ada / Ampere (sm_80..sm_90):   exact 0-ULP bitwise E2M1 decode
//                                             + m16n8k16 BF16 MMA
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define NC_HAS_HW_FP4_BF16_CVT 1
#else
#define NC_HAS_HW_FP4_BF16_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define NC_HAS_HW_FP4_F16_CVT 1
#else
#define NC_HAS_HW_FP4_F16_CVT 0
#endif

__device__ __forceinline__ float nc_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + expf(fabsf(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ nv_bfloat16 nc_clamped_relu2_fast(
    float x, float scale, bool round_tanh_bf16) {
  if (!(x > 0.0f)) {
    return __float2bfloat16_rn(0.0f);
  }
  const float u = fminf(x / scale, 20.0f);
  float t = scale * tanhf(u);
  if (round_tanh_bf16) {
    t = __bfloat162float(__float2bfloat16_rn(t));
  }
  return __float2bfloat16_rn(__fmul_rn(t, t));
}

__device__ __forceinline__ nv_bfloat16 nc_clamped_relu2_exact(
    float x, float scale) {
  if (!(x > 0.0f)) {
    return __float2bfloat16_rn(0.0f);
  }
  const double ud = fmin(static_cast<double>(x) / static_cast<double>(scale), 20.0);
  const float t = static_cast<float>(static_cast<double>(scale) * tanh(ud));
  return __float2bfloat16_rn(__fmul_rn(t, t));
}

__device__ __forceinline__ float nc_read_f32(
    const unsigned char* __restrict__ ptr, size_t idx, bool is_f32) {
  if (is_f32) {
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
  }
  return __bfloat162float(__ldg(reinterpret_cast<const nv_bfloat16*>(ptr) + idx));
}

__device__ __forceinline__ float4 nc_read_f32_4(
    const unsigned char* __restrict__ ptr, size_t idx4, bool is_f32) {
  if (is_f32) {
    return __ldg(reinterpret_cast<const float4*>(ptr) + idx4);
  }
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr) + idx4);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
  const float2 f0 = __bfloat1622float2(bp[0]);
  const float2 f1 = __bfloat1622float2(bp[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 nc_pack_bf16x4(
    nv_bfloat16 a, nv_bfloat16 b, nv_bfloat16 c, nv_bfloat16 d) {
  uint2 out;
  nv_bfloat16* p = reinterpret_cast<nv_bfloat16*>(&out);
  p[0] = a;
  p[1] = b;
  p[2] = c;
  p[3] = d;
  return out;
}

__device__ __forceinline__ uint2 nc_pack_f32x4_to_bf16x4(float4 v) {
  uint2 out;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out);
  p[0] = __floats2bfloat162_rn(v.x, v.y);
  p[1] = __floats2bfloat162_rn(v.z, v.w);
  return out;
}

// Exact UE8M0 scale byte -> FP32 (matches Metal nemochonk_moe.metal & MLX float_ue8m0_t):
//   b == 0      -> 2^-127 (0x00400000u)
//   b == 1..254 -> 2^(b - 127) (b << 23)
//   b == 255    -> quiet NaN (0x7FC00000u)
__device__ __forceinline__ float nc_decode_e8m0(unsigned int b) {
  const unsigned int e = b & 0xFFu;
  return __uint_as_float(
      (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (e << 23)));
}

// Exact 0-ULP 4-bit E2M1 nibble -> BF16 bits (scale 1.0).
__device__ __forceinline__ unsigned int nc_e2m1_to_bf16_sw(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

__device__ __forceinline__ unsigned int nc_fast_e2m1x2_to_bf16x2(unsigned int byte8) {
#if NC_HAS_HW_FP4_BF16_CVT
  unsigned int out;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#elif NC_HAS_HW_FP4_F16_CVT
  unsigned int h2;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2) : "h"(tmp));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const unsigned int*>(&bf2);
#else
  return nc_e2m1_to_bf16_sw(byte8 & 0xFu) |
         (nc_e2m1_to_bf16_sw((byte8 >> 4) & 0xFu) << 16);
#endif
}

__device__ __forceinline__ float2 nc_fast_e2m1x2_to_f2(unsigned int byte8) {
#if NC_HAS_HW_FP4_BF16_CVT
  const unsigned int bf2 = nc_fast_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif NC_HAS_HW_FP4_F16_CVT
  unsigned int h2;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2) : "h"(tmp));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const unsigned int bf2 = nc_fast_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#endif
}

__device__ __forceinline__ unsigned int nc_mul_bf16x2_u32(
    unsigned int a, unsigned int b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  unsigned int out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
#else
  const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
  const __nv_bfloat162 r = __floats2bfloat162_rn(fa.x * fb.x, fa.y * fb.y);
  return *reinterpret_cast<const unsigned int*>(&r);
#endif
}

__device__ __forceinline__ float nc_ld_cg_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float4 nc_ld_cg_f4(const float4* ptr) {
  float4 v;
  asm volatile(
      "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void nc_cp_async16_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 16 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ float nc_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float nc_reduce8(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
  return v;
}

__device__ __forceinline__ float nc_reduce16(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 16);
  return v;
}

__device__ __forceinline__ float nc_dot_u32_f2x4(
    unsigned int w_u32, float2 x0, float2 x1, float2 x2, float2 x3) {
  const float2 w0 = nc_fast_e2m1x2_to_f2(w_u32 & 0xFFu);
  const float2 w1 = nc_fast_e2m1x2_to_f2((w_u32 >> 8) & 0xFFu);
  const float2 w2 = nc_fast_e2m1x2_to_f2((w_u32 >> 16) & 0xFFu);
  const float2 w3 = nc_fast_e2m1x2_to_f2(w_u32 >> 24);
  float d = fmaf(w0.x, x0.x, w0.y * x0.y);
  d = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, d));
  d = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, d));
  d = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, d));
  return d;
}

__device__ __forceinline__ float nc_dot_u32_bf16x8(unsigned int w_u32, const uint4& x_u4) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
  return nc_dot_u32_f2x4(
      w_u32,
      __bfloat1622float2(xp[0]),
      __bfloat1622float2(xp[1]),
      __bfloat1622float2(xp[2]),
      __bfloat1622float2(xp[3]));
}

__device__ __forceinline__ float nc_mxfp4_dot32_dev(
    const uint4& wq, unsigned char sb, const uint4* __restrict__ xp) {
  const float sc = nc_decode_e8m0(sb);
  const float d = nc_dot_u32_bf16x8(wq.x, __ldg(xp + 0)) +
                  nc_dot_u32_bf16x8(wq.y, __ldg(xp + 1)) +
                  nc_dot_u32_bf16x8(wq.z, __ldg(xp + 2)) +
                  nc_dot_u32_bf16x8(wq.w, __ldg(xp + 3));
  return sc * d;
}
)cuda"
R"cuda(
// 4-row-parallel 32-elem MXFP4 dot product: converts x once to float2 and reuses across 4 rows.
__device__ __forceinline__ void nc_mxfp4_dot32_4row_dev(
    const uint4& wq0, const uint4& wq1, const uint4& wq2, const uint4& wq3,
    unsigned char sb0, unsigned char sb1, unsigned char sb2, unsigned char sb3,
    const uint4* __restrict__ xp,
    float& acc0, float& acc1, float& acc2, float& acc3) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  {
    const uint4 x0 = __ldg(xp + 0);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    d0 = nc_dot_u32_f2x4(wq0.x, f0, f1, f2, f3);
    d1 = nc_dot_u32_f2x4(wq1.x, f0, f1, f2, f3);
    d2 = nc_dot_u32_f2x4(wq2.x, f0, f1, f2, f3);
    d3 = nc_dot_u32_f2x4(wq3.x, f0, f1, f2, f3);
  }
  {
    const uint4 x1 = __ldg(xp + 1);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    d0 += nc_dot_u32_f2x4(wq0.y, f0, f1, f2, f3);
    d1 += nc_dot_u32_f2x4(wq1.y, f0, f1, f2, f3);
    d2 += nc_dot_u32_f2x4(wq2.y, f0, f1, f2, f3);
    d3 += nc_dot_u32_f2x4(wq3.y, f0, f1, f2, f3);
  }
  {
    const uint4 x2 = __ldg(xp + 2);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&x2);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    d0 += nc_dot_u32_f2x4(wq0.z, f0, f1, f2, f3);
    d1 += nc_dot_u32_f2x4(wq1.z, f0, f1, f2, f3);
    d2 += nc_dot_u32_f2x4(wq2.z, f0, f1, f2, f3);
    d3 += nc_dot_u32_f2x4(wq3.z, f0, f1, f2, f3);
  }
  {
    const uint4 x3 = __ldg(xp + 3);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&x3);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    d0 += nc_dot_u32_f2x4(wq0.w, f0, f1, f2, f3);
    d1 += nc_dot_u32_f2x4(wq1.w, f0, f1, f2, f3);
    d2 += nc_dot_u32_f2x4(wq2.w, f0, f1, f2, f3);
    d3 += nc_dot_u32_f2x4(wq3.w, f0, f1, f2, f3);
  }
  acc0 = fmaf(nc_decode_e8m0(sb0), d0, acc0);
  acc1 = fmaf(nc_decode_e8m0(sb1), d1, acc1);
  acc2 = fmaf(nc_decode_e8m0(sb2), d2, acc2);
  acc3 = fmaf(nc_decode_e8m0(sb3), d3, acc3);
}

// Register-clean NR-token (NR in 2..8) 32-elem MXFP4 dot product:
// hoists E2M1 decode ONCE per uint32 word across all NR tokens!
template <int NR>
__device__ __forceinline__ void nc_mxfp4_dot32_nr_dev(
    const uint4& wq,
    unsigned char sb,
    const uint4* __restrict__ x_base,
    const unsigned int (&row_ids)[NR],
    size_t row_u4,
    size_t g4,
    float (&acc)[NR]) {
  const float sc = nc_decode_e8m0(sb);
  const uint4* x_ptrs[NR];
  float d[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    x_ptrs[r] = x_base + static_cast<size_t>(row_ids[r]) * row_u4 + g4;
    d[r] = 0.0f;
  }
  const unsigned int words[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
  for (int w_idx = 0; w_idx < 4; ++w_idx) {
    const unsigned int word = words[w_idx];
    const float2 w0 = nc_fast_e2m1x2_to_f2(word & 0xFFu);
    const float2 w1 = nc_fast_e2m1x2_to_f2((word >> 8) & 0xFFu);
    const float2 w2 = nc_fast_e2m1x2_to_f2((word >> 16) & 0xFFu);
    const float2 w3 = nc_fast_e2m1x2_to_f2(word >> 24);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const uint4 xv = __ldg(x_ptrs[r] + w_idx);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 a0 = __bfloat1622float2(xp[0]);
      const float2 a1 = __bfloat1622float2(xp[1]);
      const float2 a2 = __bfloat1622float2(xp[2]);
      const float2 a3 = __bfloat1622float2(xp[3]);
      float dr = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, d[r]));
      dr = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, dr));
      dr = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, dr));
      dr = fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, dr));
      d[r] = dr;
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    acc[r] = fmaf(sc, d[r], acc[r]);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 1. ClampedReLU2 (vectorized 4 elements/thread)
//    Grid: (ceil(ceil(count / 4) / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void nc_clamped_relu2_kernel(
    const unsigned char* __restrict__ x_raw,
    nv_bfloat16* __restrict__ out,
    unsigned int count,
    float scale,
    unsigned int flags) {
  const unsigned int gid = blockIdx.x * 256u + threadIdx.x;
  const unsigned int base = gid * 4u;
  if (base >= count) {
    return;
  }
  const bool round_bf16 = (flags & 1u) != 0u;
  const bool in_f32 = ((flags >> 1u) & 1u) != 0u;

  auto apply_relu2 = [&](float v) -> nv_bfloat16 {
    return round_bf16 ? nc_clamped_relu2_fast(v, scale, true)
                      : nc_clamped_relu2_exact(v, scale);
  };

  if (base + 4u <= count) {
    const float4 xv = nc_read_f32_4(x_raw, static_cast<size_t>(gid), in_f32);
    const nv_bfloat16 r0 = apply_relu2(xv.x);
    const nv_bfloat16 r1 = apply_relu2(xv.y);
    const nv_bfloat16 r2 = apply_relu2(xv.z);
    const nv_bfloat16 r3 = apply_relu2(xv.w);
    reinterpret_cast<uint2*>(out)[gid] = nc_pack_bf16x4(r0, r1, r2, r3);
  } else {
    for (unsigned int i = base; i < count; ++i) {
      const float xv = nc_read_f32(x_raw, static_cast<size_t>(i), in_f32);
      out[i] = apply_relu2(xv);
    }
  }
}

// ============================================================================
// 2. MoE Router (deterministic top-K, finite beats NaN, smaller index wins ties)
//    Grid: (T, 1, 1), Block: (256, 1, 1) -> supports E <= 2048, top_k <= 32
// ============================================================================
__device__ __forceinline__ bool nc_router_better(
    float cand_s, unsigned int cand_e, float best_s, unsigned int best_e) {
  const bool cand_nan = isnan(cand_s);
  const bool best_nan = isnan(best_s);
  if (cand_nan != best_nan) {
    return !cand_nan;
  }
  if (cand_nan) {
    return cand_e < best_e;
  }
  return (cand_s > best_s) || (cand_s == best_s && cand_e < best_e);
}

extern "C" __global__ __launch_bounds__(256, 4) void nc_moe_router_kernel(
    const unsigned char* __restrict__ logits_raw,
    const unsigned char* __restrict__ bias_raw,
    unsigned int* __restrict__ out_indices,
    float* __restrict__ out_weights,
    unsigned int T,
    unsigned int E,
    unsigned int top_k,
    float routed_scale,
    unsigned int flags) {
  const unsigned int t = blockIdx.x;
  if (t >= T) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const bool bias_in_logit = (flags & 1u) != 0u;
  const bool logits_f32 = ((flags >> 1u) & 1u) != 0u;
  const bool has_bias = ((flags >> 2u) & 1u) != 0u;
  const bool bias_f32 = ((flags >> 3u) & 1u) != 0u;

  constexpr unsigned int kMaxSlots = 8u; // 8 * 256 = E <= 2048
  float local_s[kMaxSlots];
  float local_p[kMaxSlots];
  int local_id[kMaxSlots];
  unsigned int count = 0u;

  const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(E);
  for (unsigned int e = tid; e < E && count < kMaxSlots; e += 256u) {
    const float l = nc_read_f32(logits_raw, row_base + static_cast<size_t>(e), logits_f32);
    const float pr = nc_sigmoid_f32(l);
    const float b = has_bias ? nc_read_f32(bias_raw, static_cast<size_t>(e), bias_f32) : 0.0f;
    local_s[count] = bias_in_logit ? (l + b) : (pr + b);
    local_p[count] = pr;
    local_id[count] = static_cast<int>(e);
    ++count;
  }

  __shared__ float s_s[8];
  __shared__ int s_i[8];
  __shared__ float s_p[8];
  __shared__ int s_win;
  __shared__ unsigned int sel_idx[32];
  __shared__ float sel_p[32];

  for (unsigned int k = 0u; k < top_k; ++k) {
    float best_s = -1e38f;
    int best_i = -1;
    float best_p = 0.0f;
    for (unsigned int j = 0u; j < count; ++j) {
      const int cid = local_id[j];
      if (cid >= 0) {
        const float cs = local_s[j];
        if (best_i < 0 ||
            nc_router_better(cs, static_cast<unsigned int>(cid),
                             best_s, static_cast<unsigned int>(best_i))) {
          best_s = cs;
          best_i = cid;
          best_p = local_p[j];
        }
      }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, mask);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
      const float op = __shfl_xor_sync(0xFFFFFFFFu, best_p, mask);
      if (oi >= 0 &&
          (best_i < 0 ||
           nc_router_better(os, static_cast<unsigned int>(oi),
                            best_s, static_cast<unsigned int>(best_i)))) {
        best_s = os;
        best_i = oi;
        best_p = op;
      }
    }

    if (lane == 0u) {
      s_s[warp] = best_s;
      s_i[warp] = best_i;
      s_p[warp] = best_p;
    }
    __syncthreads();

    if (warp == 0u) {
      float ws = (lane < 8u) ? s_s[lane] : -1e38f;
      int wi = (lane < 8u) ? s_i[lane] : -1;
      float wp = (lane < 8u) ? s_p[lane] : 0.0f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float os = __shfl_xor_sync(0xFFFFFFFFu, ws, mask);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
        const float op = __shfl_xor_sync(0xFFFFFFFFu, wp, mask);
        if (oi >= 0 &&
            (wi < 0 ||
             nc_router_better(os, static_cast<unsigned int>(oi),
                              ws, static_cast<unsigned int>(wi)))) {
          ws = os;
          wi = oi;
          wp = op;
        }
      }
      if (lane == 0u) {
        s_win = wi;
        sel_idx[k] = static_cast<unsigned int>(wi);
        sel_p[k] = wp;
      }
    }
    __syncthreads();

    const int winner = s_win;
    for (unsigned int j = 0u; j < count; ++j) {
      if (local_id[j] == winner) {
        local_id[j] = -1;
      }
    }
  }

  if (tid == 0u) {
    float sum_p = 0.0f;
    for (unsigned int k = 0u; k < top_k; ++k) {
      sum_p += sel_p[k];
    }
    const size_t out_base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
    for (unsigned int k = 0u; k < top_k; ++k) {
      out_indices[out_base + k] = sel_idx[k];
      out_weights[out_base + k] =
          (sum_p > 0.0f) ? ((sel_p[k] / sum_p) * routed_scale) : 0.0f;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2b. 1-Warp/Token MoE Router Fast Path (E <= 512, top_k <= 32)
//     0 SMEM, 0 __syncthreads(), 16 experts/lane in registers, packs up to
//     8 tokens/CTA for T >= 8 (and 1 warp/CTA for T == 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void nc_moe_router_warp_kernel(
    const unsigned char* __restrict__ logits_raw,
    const unsigned char* __restrict__ bias_raw,
    unsigned int* __restrict__ out_indices,
    float* __restrict__ out_weights,
    unsigned int T,
    unsigned int E,
    unsigned int top_k,
    float routed_scale,
    unsigned int flags) {
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int warps_per_cta = blockDim.x >> 5u;
  const unsigned int t = blockIdx.x * warps_per_cta + warp;
  if (t >= T) {
    return;
  }

  const bool bias_in_logit = (flags & 1u) != 0u;
  const bool logits_f32 = ((flags >> 1u) & 1u) != 0u;
  const bool has_bias = ((flags >> 2u) & 1u) != 0u;
  const bool bias_f32 = ((flags >> 3u) & 1u) != 0u;

  constexpr unsigned int kMaxSlots = 16u;  // 16 * 32 = E <= 512
  float local_s[kMaxSlots];
  float local_p[kMaxSlots];
  unsigned int active_mask = 0u;

  const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(E);
#pragma unroll
  for (unsigned int j = 0u; j < kMaxSlots; ++j) {
    const unsigned int e = lane + (j << 5u);
    if (e < E) {
      const float l = nc_read_f32(logits_raw, row_base + static_cast<size_t>(e), logits_f32);
      const float pr = nc_sigmoid_f32(l);
      const float b = has_bias ? nc_read_f32(bias_raw, static_cast<size_t>(e), bias_f32) : 0.0f;
      local_s[j] = bias_in_logit ? (l + b) : (pr + b);
      local_p[j] = pr;
      active_mask |= (1u << j);
    } else {
      local_s[j] = 0.0f;
      local_p[j] = 0.0f;
    }
  }

  unsigned int my_sel_idx = 0u;
  float my_sel_p = 0.0f;

  for (unsigned int k = 0u; k < top_k; ++k) {
    float best_s = -1e38f;
    int best_i = -1;
    float best_p = 0.0f;
#pragma unroll
    for (unsigned int j = 0u; j < kMaxSlots; ++j) {
      if ((active_mask & (1u << j)) != 0u) {
        const unsigned int cid = lane + (j << 5u);
        const float cs = local_s[j];
        if (best_i < 0 ||
            nc_router_better(cs, cid, best_s, static_cast<unsigned int>(best_i))) {
          best_s = cs;
          best_i = static_cast<int>(cid);
          best_p = local_p[j];
        }
      }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, mask);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
      const float op = __shfl_xor_sync(0xFFFFFFFFu, best_p, mask);
      if (oi >= 0 &&
          (best_i < 0 ||
           nc_router_better(os, static_cast<unsigned int>(oi),
                            best_s, static_cast<unsigned int>(best_i)))) {
        best_s = os;
        best_i = oi;
        best_p = op;
      }
    }

    if (lane == k) {
      my_sel_idx = static_cast<unsigned int>(best_i);
      my_sel_p = best_p;
    }
    if (best_i >= 0 && (static_cast<unsigned int>(best_i) & 31u) == lane) {
      active_mask &= ~(1u << (static_cast<unsigned int>(best_i) >> 5u));
    }
  }

  const float sum_p = nc_warp_sum((lane < top_k) ? my_sel_p : 0.0f);
  if (lane < top_k) {
    const size_t out_base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
    out_indices[out_base + lane] = my_sel_idx;
    out_weights[out_base + lane] =
        (sum_p > 0.0f) ? ((my_sel_p / sum_p) * routed_scale) : 0.0f;
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3A. Regime A (T == 1 Decode) & Fallback Launch 1:
//     4-Row-Parallel MXFP4 w1 GEMV + Fused ClampedReLU2
//     Grid: (ceil(I_exp / 64), top_k, T), Block: (32, 4, 1) = 128 threads
//     0 B SMEM, 0 barriers, 4x MLP; resets done_cnt[0] = 0 when flags bit 4 set.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void nc_mxfp4_moe_w1_act_r4(
    const uint4* __restrict__ z_in,
    const uint4* __restrict__ w1_q,
    const unsigned char* __restrict__ w1_s,
    const unsigned int* __restrict__ indices,
    nv_bfloat16* __restrict__ h_mid,
    unsigned int* __restrict__ done_cnt,
    unsigned int T,
    unsigned int E,
    unsigned int D_lat,
    unsigned int I_exp,
    unsigned int top_k,
    float clamp_scale,
    unsigned int flags) {
  const unsigned int lane = threadIdx.x;
  const unsigned int warp = threadIdx.y;
  if ((flags & (1u << 4u)) != 0u &&
      blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u &&
      lane == 0u && warp == 0u) {
    done_cnt[0] = 0u;
  }

  const unsigned int slot = blockIdx.y;
  const unsigned int t = blockIdx.z;
  if (slot >= top_k || t >= T) {
    return;
  }
  const unsigned int expert = __ldg(indices + static_cast<size_t>(t) * top_k + slot);
  if (expert >= E) {
    return;
  }
  // Warp-uniform bounds check (I_exp is always a multiple of 32, warp handles 16 rows).
  const unsigned int warp_row0 = blockIdx.x * 64u + warp * 16u;
  if (warp_row0 >= I_exp) {
    return;
  }

  const unsigned int k_lane = lane & 7u;
  const unsigned int r_id = lane >> 3u;
  const unsigned int out_row0 = warp_row0 + r_id * 4u;

  const unsigned int n_groups = D_lat >> 5u;
  const uint4* x_row = z_in + static_cast<size_t>(t) * static_cast<size_t>(n_groups * 4u);
  const size_t row_stride = static_cast<size_t>(n_groups);
  const size_t exp_base = static_cast<size_t>(expert) * static_cast<size_t>(I_exp) * row_stride;
  const unsigned int last_row = I_exp - 1u;
  const size_t b0 = exp_base + static_cast<size_t>(out_row0) * row_stride;
  const size_t b1 = exp_base + static_cast<size_t>(min(out_row0 + 1u, last_row)) * row_stride;
  const size_t b2 = exp_base + static_cast<size_t>(min(out_row0 + 2u, last_row)) * row_stride;
  const size_t b3 = exp_base + static_cast<size_t>(min(out_row0 + 3u, last_row)) * row_stride;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (unsigned int g = k_lane; g < n_groups; g += 8u) {
    const uint4 wq0 = ptx_ld_cs_u4(w1_q + b0 + g);
    const uint4 wq1 = ptx_ld_cs_u4(w1_q + b1 + g);
    const uint4 wq2 = ptx_ld_cs_u4(w1_q + b2 + g);
    const uint4 wq3 = ptx_ld_cs_u4(w1_q + b3 + g);
    const unsigned char sb0 = __ldg(w1_s + b0 + g);
    const unsigned char sb1 = __ldg(w1_s + b1 + g);
    const unsigned char sb2 = __ldg(w1_s + b2 + g);
    const unsigned char sb3 = __ldg(w1_s + b3 + g);
    nc_mxfp4_dot32_4row_dev(
        wq0, wq1, wq2, wq3, sb0, sb1, sb2, sb3,
        x_row + static_cast<size_t>(g) * 4u,
        acc0, acc1, acc2, acc3);
  }

  const float t0 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc0)));
  const float t1 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc1)));
  const float t2 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc2)));
  const float t3 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc3)));

  if (k_lane == 0u) {
    const bool round_bf16 = (flags & 1u) != 0u;
    const size_t dst =
        (static_cast<size_t>(t) * top_k + slot) * static_cast<size_t>(I_exp) + out_row0;
    const nv_bfloat16 r0 = nc_clamped_relu2_fast(t0, clamp_scale, round_bf16);
    const nv_bfloat16 r1 = nc_clamped_relu2_fast(t1, clamp_scale, round_bf16);
    const nv_bfloat16 r2 = nc_clamped_relu2_fast(t2, clamp_scale, round_bf16);
    const nv_bfloat16 r3 = nc_clamped_relu2_fast(t3, clamp_scale, round_bf16);
    if (out_row0 + 3u < I_exp) {
      *reinterpret_cast<uint2*>(h_mid + dst) = nc_pack_bf16x4(r0, r1, r2, r3);
    } else {
      h_mid[dst] = r0;
      if (out_row0 + 1u < I_exp) h_mid[dst + 1u] = r1;
      if (out_row0 + 2u < I_exp) h_mid[dst + 2u] = r2;
    }
  }
}

// ============================================================================
// 3B. Regime A (T == 1 Decode) Launch 2:
//     NUM_WARPS x 4-Row/CTA MXFP4 w2 + Weighted Combine + Last-CTA Atomic RMSNorm
//     Grid: (D_lat / 4, 1, 1), Block: (32, NUM_WARPS, 1), supports top_k <= 32.
//     NUM_WARPS = 5 for top_k % 5 == 0 && top_k % 4 != 0 (e.g. top_k == 10 -> 2 experts/warp).
// ============================================================================
template <int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS == 4) ? 8 : 6)
void nc_mxfp4_moe_w2_combine_norm_t1(
    const uint4* __restrict__ h_mid,
    const uint4* __restrict__ w2_q,
    const unsigned char* __restrict__ w2_s,
    const unsigned int* __restrict__ indices,
    const unsigned char* __restrict__ weights_raw,
    const unsigned char* __restrict__ norm_w_raw,
    float* __restrict__ z_comb,
    float* __restrict__ tg_sq_buf,
    unsigned int* __restrict__ done_cnt,
    uint2* __restrict__ z_normed,
    unsigned int E,
    unsigned int D_lat,
    unsigned int I_exp,
    unsigned int top_k,
    float norm_eps,
    unsigned int flags) {
  constexpr unsigned int kThreads = static_cast<unsigned int>(NUM_WARPS * 32);
  const unsigned int num_tgs = D_lat >> 2u;
  if (blockIdx.x >= num_tgs) {
    return;
  }
  const unsigned int lane = threadIdx.x;
  const unsigned int warp = threadIdx.y;
  const unsigned int tid = warp * 32u + lane;
  const unsigned int d0 = blockIdx.x * 4u;
  const unsigned int n_groups = I_exp >> 5u;
  const size_t row_stride = static_cast<size_t>(n_groups);
  const bool w_is_f32 = ((flags >> 2u) & 1u) == 0u;
  const bool norm_is_f32 = ((flags >> 1u) & 1u) != 0u;

  __shared__ float s_slot[4][32];
  __shared__ float s_rw[32];

  for (unsigned int slot = warp; slot < top_k; slot += static_cast<unsigned int>(NUM_WARPS)) {
    const unsigned int expert = __ldg(indices + slot);
    if (expert >= E) {
      if (lane == 0u) {
        s_rw[slot] = 0.0f;
        s_slot[0][slot] = 0.0f;
        s_slot[1][slot] = 0.0f;
        s_slot[2][slot] = 0.0f;
        s_slot[3][slot] = 0.0f;
      }
      continue;
    }
    const uint4* h_row = h_mid + static_cast<size_t>(slot) * static_cast<size_t>(n_groups * 4u);
    const size_t b0 = (static_cast<size_t>(expert) * D_lat + d0) * row_stride;
    const size_t b1 = b0 + row_stride;
    const size_t b2 = b0 + 2u * row_stride;
    const size_t b3 = b0 + 3u * row_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (unsigned int g = lane; g < n_groups; g += 32u) {
      const uint4 wq0 = ptx_ld_cs_u4(w2_q + b0 + g);
      const uint4 wq1 = ptx_ld_cs_u4(w2_q + b1 + g);
      const uint4 wq2 = ptx_ld_cs_u4(w2_q + b2 + g);
      const uint4 wq3 = ptx_ld_cs_u4(w2_q + b3 + g);
      const unsigned char sb0 = __ldg(w2_s + b0 + g);
      const unsigned char sb1 = __ldg(w2_s + b1 + g);
      const unsigned char sb2 = __ldg(w2_s + b2 + g);
      const unsigned char sb3 = __ldg(w2_s + b3 + g);
      nc_mxfp4_dot32_4row_dev(
          wq0, wq1, wq2, wq3, sb0, sb1, sb2, sb3,
          h_row + static_cast<size_t>(g) * 4u,
          acc0, acc1, acc2, acc3);
    }

    const float dot0 = __bfloat162float(__float2bfloat16_rn(nc_warp_sum(acc0)));
    const float dot1 = __bfloat162float(__float2bfloat16_rn(nc_warp_sum(acc1)));
    const float dot2 = __bfloat162float(__float2bfloat16_rn(nc_warp_sum(acc2)));
    const float dot3 = __bfloat162float(__float2bfloat16_rn(nc_warp_sum(acc3)));
    if (lane == 0u) {
      s_rw[slot] = nc_read_f32(weights_raw, static_cast<size_t>(slot), w_is_f32);
      s_slot[0][slot] = dot0;
      s_slot[1][slot] = dot1;
      s_slot[2][slot] = dot2;
      s_slot[3][slot] = dot3;
    }
  }
  __syncthreads();

  if (warp == 0u) {
    float comb = 0.0f;
    if (lane < 4u) {
      for (unsigned int slot = 0u; slot < top_k; ++slot) {
        const float rw = s_rw[slot];
        if (rw != 0.0f) {
          comb = fmaf(rw, s_slot[lane][slot], comb);
        }
      }
    }
    const float c0 = __bfloat162float(__float2bfloat16_rn(comb));
    if (lane < 4u) {
      z_comb[d0 + lane] = c0;
    }
    const float c1 = __shfl_sync(0xFFFFFFFFu, c0, 1);
    const float c2 = __shfl_sync(0xFFFFFFFFu, c0, 2);
    const float c3 = __shfl_sync(0xFFFFFFFFu, c0, 3);
    if (lane == 0u) {
      tg_sq_buf[blockIdx.x] = fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, c3 * c3)));
    }
  }

  __shared__ unsigned int s_last;
  if (num_tgs > 1u) {
    __syncthreads();
    if (tid == 0u) {
      __threadfence();
      const unsigned int prev = atomicAdd(done_cnt, 1u);
      s_last = (prev + 1u == num_tgs) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) {
      return;
    }
  } else {
    __syncthreads();
  }

  // Last CTA: L2-coherent (ld.global.cg) RMSNorm over D_lat.
  __shared__ float s_sq[NUM_WARPS];
  float ls = 0.0f;
  for (unsigned int i = tid; i < num_tgs; i += kThreads) {
    ls += nc_ld_cg_f32(tg_sq_buf + i);
  }
  const float ws = nc_warp_sum(ls);
  if (lane == 0u) {
    s_sq[warp] = ws;
  }
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (unsigned int g = 0u; g < static_cast<unsigned int>(NUM_WARPS); ++g) {
    total_sq += s_sq[g];
  }
  const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D_lat) + norm_eps);

  const float4* z_comb4 = reinterpret_cast<const float4*>(z_comb);
  for (unsigned int d4 = tid; d4 < num_tgs; d4 += kThreads) {
    const float4 vf = nc_ld_cg_f4(z_comb4 + d4);
    const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(d4), norm_is_f32);
    const float4 y = make_float4(
        vf.x * inv_rms * nw.x,
        vf.y * inv_rms * nw.y,
        vf.z * inv_rms * nw.z,
        vf.w * inv_rms * nw.w);
    z_normed[d4] = nc_pack_f32x4_to_bf16x4(y);
  }
}

)cuda"
R"cuda(
// ============================================================================
// 3C. Fallback Dispatch 2 & 3 (for top_k > 32 or E > 2048 or non-64 dims)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void nc_mxfp4_moe_w2_combine(
    const uint4* __restrict__ h_mid,
    const uint4* __restrict__ w2_q,
    const unsigned char* __restrict__ w2_s,
    const unsigned int* __restrict__ indices,
    const unsigned char* __restrict__ weights_raw,
    nv_bfloat16* __restrict__ z_comb,
    unsigned int T,
    unsigned int E,
    unsigned int D_lat,
    unsigned int I_exp,
    unsigned int top_k,
    unsigned int flags) {
  const unsigned int lane = threadIdx.x;
  const unsigned int warp = threadIdx.y;
  const unsigned int t = blockIdx.y;
  const unsigned int d = blockIdx.x * 4u + warp;
  if (t >= T || d >= D_lat) {
    return;
  }

  const unsigned int n_groups = I_exp >> 5u;
  const bool w_is_f32 = ((flags >> 2u) & 1u) == 0u;
  const size_t tok_k_base = static_cast<size_t>(t) * top_k;

  float comb = 0.0f;
  for (unsigned int slot = 0u; slot < top_k; ++slot) {
    const unsigned int expert = __ldg(indices + tok_k_base + slot);
    if (expert >= E) {
      continue;
    }
    const uint4* h_row = h_mid + (tok_k_base + slot) * static_cast<size_t>(n_groups * 4u);
    const size_t w_row_base = (static_cast<size_t>(expert) * D_lat + d) * n_groups;
    const uint4* wq_row = w2_q + w_row_base;
    const unsigned char* ws_row = w2_s + w_row_base;

    float acc = 0.0f;
    for (unsigned int g = lane; g < n_groups; g += 32u) {
      acc += nc_mxfp4_dot32_dev(
          ptx_ld_cs_u4(wq_row + g), __ldg(ws_row + g), h_row + static_cast<size_t>(g) * 4u);
    }
    const float dot_slot = __bfloat162float(__float2bfloat16_rn(nc_warp_sum(acc)));
    if (lane == 0u) {
      const float rw = nc_read_f32(weights_raw, tok_k_base + slot, w_is_f32);
      comb = fmaf(rw, dot_slot, comb);
    }
  }
  if (lane == 0u) {
    z_comb[static_cast<size_t>(t) * D_lat + d] = __float2bfloat16_rn(comb);
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void nc_mxfp4_moe_norm(
    const uint2* __restrict__ z_comb4,
    const unsigned char* __restrict__ norm_w_raw,
    uint2* __restrict__ z_normed4,
    unsigned int T,
    unsigned int D_lat,
    float norm_eps,
    unsigned int flags) {
  const unsigned int t = blockIdx.x;
  if (t >= T) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int D4 = D_lat >> 2u;
  const bool w_is_f32 = ((flags >> 1u) & 1u) != 0u;
  const size_t row_base4 = static_cast<size_t>(t) * D4;

  const bool single_pass = (D4 <= 256u * 8u);
  uint2 cache[8];
  float local_sq = 0.0f;
  unsigned int c_idx = 0u;
  for (unsigned int d4 = tid; d4 < D4; d4 += 256u) {
    const uint2 vb = __ldg(z_comb4 + row_base4 + d4);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&vb);
    const float2 f0 = __bfloat1622float2(bp[0]);
    const float2 f1 = __bfloat1622float2(bp[1]);
    local_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, local_sq))));
    if (single_pass) {
      cache[c_idx++] = vb;
    }
  }

  __shared__ float s_sq[8];
  const float w_sq = nc_warp_sum(local_sq);
  if (lane == 0u) {
    s_sq[warp] = w_sq;
  }
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (unsigned int g = 0u; g < 8u; ++g) {
    total_sq += s_sq[g];
  }
  const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D_lat) + norm_eps);

  c_idx = 0u;
  for (unsigned int d4 = tid; d4 < D4; d4 += 256u) {
    const uint2 vb = single_pass ? cache[c_idx++] : __ldg(z_comb4 + row_base4 + d4);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&vb);
    const float2 f0 = __bfloat1622float2(bp[0]);
    const float2 f1 = __bfloat1622float2(bp[1]);
    const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(d4), w_is_f32);
    const float4 y = make_float4(
        f0.x * inv_rms * nw.x,
        f0.y * inv_rms * nw.y,
        f1.x * inv_rms * nw.z,
        f1.y * inv_rms * nw.w);
    z_normed4[row_base4 + d4] = nc_pack_f32x4_to_bf16x4(y);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 4. Unified GPU Counting Sort + Tile Planner (Regime B & Regime C, 0 CPU sync)
//    Grid: (1, 1, 1), Block: (256, 1, 1) -> supports E <= 2048
//    tiles[i] = uint4(expert, slot_base, count, flags)
//    plan[4]  = {num_active, num_tiles, num_sorted, 0}
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void nc_moe_plan(
    const unsigned int* __restrict__ indices,
    unsigned int* __restrict__ sorted_tok_slot,
    unsigned int* __restrict__ route_to_sorted,
    uint4* __restrict__ tiles,
    unsigned int* __restrict__ plan,
    unsigned int total_routes,
    unsigned int E,
    unsigned int tile_bm,
    unsigned int write_inv_map) {
  __shared__ unsigned int s_counts[2048];
  __shared__ unsigned int s_cursors[2048];
  __shared__ unsigned int s_sort[2048];
  __shared__ unsigned int s_act_tot[8];
  __shared__ unsigned int s_tile_tot[8];
  __shared__ unsigned int s_slot_tot[8];

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  for (unsigned int e = tid; e < E; e += 256u) {
    s_counts[e] = 0u;
  }
  __syncthreads();

  for (unsigned int r = tid; r < total_routes; r += 256u) {
    const unsigned int e = __ldg(indices + r);
    if (e < E) {
      atomicAdd(&s_counts[e], 1u);
    }
  }
  __syncthreads();

  // LPT descending-cnt bitonic sort so hot MMA experts schedule first and cold
  // GEMV experts cluster at the tail (deterministic tie-break by smaller expert ID).
  const bool do_lpt_sort = (E > 1u) && (E <= 2048u) && (total_routes < (1u << 21u));
  if (do_lpt_sort) {
    unsigned int sort_n = 1u;
    while (sort_n < E && sort_n < 2048u) {
      sort_n <<= 1u;
    }
    for (unsigned int i = tid; i < sort_n; i += 256u) {
      const unsigned int c = (i < E) ? s_counts[i] : 0u;
      s_sort[i] = (c > 0u) ? ((c << 11u) | (2047u - i)) : 0u;
    }
    __syncthreads();

    const unsigned int half_n = sort_n >> 1u;
    for (unsigned int k = 2u; k <= sort_n; k <<= 1u) {
      for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
        for (unsigned int p = tid; p < half_n; p += 256u) {
          const unsigned int low = p & (j - 1u);
          const unsigned int i = ((p - low) << 1u) | low;
          const unsigned int ixj = i | j;
          const unsigned int a = s_sort[i];
          const unsigned int b = s_sort[ixj];
          const bool want_desc = ((i & k) == 0u);
          if (want_desc ? (a < b) : (a > b)) {
            s_sort[i] = b;
            s_sort[ixj] = a;
          }
        }
        __syncthreads();
      }
    }
  }

  unsigned int base_act = 0u;
  unsigned int base_tile = 0u;
  unsigned int base_slot = 0u;
  const bool bm_pow2 = (tile_bm != 0u) && ((tile_bm & (tile_bm - 1u)) == 0u);
  const unsigned int bm_shift =
      bm_pow2 ? (static_cast<unsigned int>(__ffs(static_cast<int>(tile_bm))) - 1u) : 0u;

  for (unsigned int idx_base = 0u; idx_base < E; idx_base += 256u) {
    const unsigned int idx = idx_base + tid;
    unsigned int e = idx;
    unsigned int c = 0u;
    if (idx < E) {
      if (do_lpt_sort) {
        const unsigned int key = s_sort[idx];
        if (key != 0u) {
          e = 2047u - (key & 2047u);
          c = key >> 11u;
        }
      } else {
        c = s_counts[e];
      }
    }
    const unsigned int is_act = (c > 0u) ? 1u : 0u;
    const unsigned int nt = (c > 0u)
        ? (bm_pow2 ? ((c + tile_bm - 1u) >> bm_shift) : ((c + tile_bm - 1u) / tile_bm))
        : 0u;

    unsigned int a_inc = is_act;
    unsigned int t_inc = nt;
    unsigned int s_inc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const unsigned int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
      const unsigned int nt_v = __shfl_up_sync(0xFFFFFFFFu, t_inc, off);
      const unsigned int ns = __shfl_up_sync(0xFFFFFFFFu, s_inc, off);
      if (lane >= static_cast<unsigned int>(off)) {
        a_inc += na;
        t_inc += nt_v;
        s_inc += ns;
      }
    }
    const unsigned int t_off = t_inc - nt;
    const unsigned int s_off = s_inc - c;

    if (lane == 31u) {
      s_act_tot[warp] = a_inc;
      s_tile_tot[warp] = t_inc;
      s_slot_tot[warp] = s_inc;
    }
    __syncthreads();

    unsigned int sg_t = 0u, sg_s = 0u;
    unsigned int pass_a = 0u, pass_t = 0u, pass_s = 0u;
#pragma unroll
    for (unsigned int g = 0u; g < 8u; ++g) {
      if (g < warp) {
        sg_t += s_tile_tot[g];
        sg_s += s_slot_tot[g];
      }
      pass_a += s_act_tot[g];
      pass_t += s_tile_tot[g];
      pass_s += s_slot_tot[g];
    }

    const unsigned int tile_start = base_tile + sg_t + t_off;
    const unsigned int slot_start = base_slot + sg_s + s_off;

    if (idx < E && c > 0u) {
      s_cursors[e] = slot_start;
      const unsigned int tflags = (nt == 1u && c <= 4u) ? 1u : 0u;
      for (unsigned int ti = 0u; ti < nt; ++ti) {
        const unsigned int ti_off = bm_pow2 ? (ti << bm_shift) : (ti * tile_bm);
        const unsigned int live = min(tile_bm, c - ti_off);
        tiles[tile_start + ti] = make_uint4(e, slot_start + ti_off, live, tflags);
      }
    }
    base_act += pass_a;
    base_tile += pass_t;
    base_slot += pass_s;
    __syncthreads();
  }

  for (unsigned int r = tid; r < total_routes; r += 256u) {
    const unsigned int e = __ldg(indices + r);
    if (e < E) {
      const unsigned int pos = atomicAdd(&s_cursors[e], 1u);
      sorted_tok_slot[pos] = r;
      if (write_inv_map != 0u) {
        route_to_sorted[r] = pos;
      }
    } else if (write_inv_map != 0u) {
      route_to_sorted[r] = 0xFFFFFFFFu;
    }
  }

  if (tid == 0u) {
    *reinterpret_cast<uint4*>(plan) = make_uint4(base_act, base_tile, base_slot, 0u);
  }
}

)cuda"
R"cuda(
// ============================================================================
// 5. Regime B (T = 2..24 Batched Decode / MTP Verify, MAX_TILE = 8)
//    Deduplicates expert weight loads across up to 8 tokens per tile.
// ============================================================================
template <int NR>
__device__ void nc_grouped_w1_nr(
    const uint4* __restrict__ z_in,
    const uint4* __restrict__ w1_q,
    const unsigned char* __restrict__ w1_s,
    nv_bfloat16* __restrict__ h_mid,
    unsigned int expert,
    unsigned int out_row0,
    unsigned int n_groups,
    unsigned int I_exp,
    float clamp_scale,
    bool round_bf16,
    unsigned int k_lane,
    const unsigned int* __restrict__ s_toks,
    const unsigned int* __restrict__ s_routes) {
  const size_t row_u4 = static_cast<size_t>(n_groups) * 4u;
  const size_t exp_base = static_cast<size_t>(expert) * static_cast<size_t>(I_exp) * n_groups;
  unsigned int toks[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    toks[r] = s_toks[r];
  }
  nv_bfloat16 out_vals[NR][4];
#pragma unroll
  for (unsigned int rr = 0u; rr < 4u; ++rr) {
    const unsigned int out_row = out_row0 + rr;
    if (out_row < I_exp) {
      const size_t w_base = exp_base + static_cast<size_t>(out_row) * n_groups;
      const uint4* wq_row = w1_q + w_base;
      const unsigned char* ws_row = w1_s + w_base;

      float a[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        a[r] = 0.0f;
      }
      for (unsigned int g = k_lane; g < n_groups; g += 8u) {
        nc_mxfp4_dot32_nr_dev<NR>(
            ptx_ld_cs_u4(wq_row + g), __ldg(ws_row + g),
            z_in, toks, row_u4, static_cast<size_t>(g) * 4u, a);
      }
      float t[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        t[r] = __bfloat162float(__float2bfloat16_rn(nc_reduce8(a[r])));
      }
      if (k_lane == 0u) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          out_vals[r][rr] = nc_clamped_relu2_fast(t[r], clamp_scale, round_bf16);
        }
      }
    }
  }
  if (k_lane == 0u) {
    const bool aligned4 = (out_row0 + 3u < I_exp);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const size_t dst = static_cast<size_t>(s_routes[r]) * I_exp + out_row0;
      if (aligned4) {
        *reinterpret_cast<uint2*>(h_mid + dst) =
            nc_pack_bf16x4(out_vals[r][0], out_vals[r][1], out_vals[r][2], out_vals[r][3]);
      } else {
        if (out_row0 < I_exp) h_mid[dst] = out_vals[r][0];
        if (out_row0 + 1u < I_exp) h_mid[dst + 1u] = out_vals[r][1];
        if (out_row0 + 2u < I_exp) h_mid[dst + 2u] = out_vals[r][2];
      }
    }
  }
}

template <int NR>
__device__ void nc_grouped_w2_nr(
    const uint4* __restrict__ h_mid,
    const uint4* __restrict__ w2_q,
    const unsigned char* __restrict__ w2_s,
    nv_bfloat16* __restrict__ h2_out,
    unsigned int expert,
    unsigned int d0,
    unsigned int n_groups,
    unsigned int D_lat,
    unsigned int lane,
    const unsigned int* __restrict__ s_routes) {
  const size_t row_u4 = static_cast<size_t>(n_groups) * 4u;
  const size_t exp_base = static_cast<size_t>(expert) * static_cast<size_t>(D_lat) * n_groups;
  unsigned int routes[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    routes[r] = s_routes[r];
  }
  nv_bfloat16 out_vals[NR][4];
#pragma unroll
  for (unsigned int rr = 0u; rr < 4u; ++rr) {
    const unsigned int d = d0 + rr;
    if (d < D_lat) {
      const size_t w_base = exp_base + static_cast<size_t>(d) * n_groups;
      const uint4* wq_row = w2_q + w_base;
      const unsigned char* ws_row = w2_s + w_base;

      float a[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        a[r] = 0.0f;
      }
      for (unsigned int g = lane; g < n_groups; g += 32u) {
        nc_mxfp4_dot32_nr_dev<NR>(
            ptx_ld_cs_u4(wq_row + g), __ldg(ws_row + g),
            h_mid, routes, row_u4, static_cast<size_t>(g) * 4u, a);
      }
      float s[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        s[r] = nc_warp_sum(a[r]);
      }
      if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          out_vals[r][rr] = __float2bfloat16_rn(s[r]);
        }
      }
    }
  }
  if (lane == 0u) {
    const bool aligned4 = (d0 + 3u < D_lat);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const size_t dst = static_cast<size_t>(routes[r]) * D_lat + d0;
      if (aligned4) {
        *reinterpret_cast<uint2*>(h2_out + dst) =
            nc_pack_bf16x4(out_vals[r][0], out_vals[r][1], out_vals[r][2], out_vals[r][3]);
      } else {
        if (d0 < D_lat) h2_out[dst] = out_vals[r][0];
        if (d0 + 1u < D_lat) h2_out[dst + 1u] = out_vals[r][1];
        if (d0 + 2u < D_lat) h2_out[dst + 2u] = out_vals[r][2];
      }
    }
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 6) void nc_mxfp4_moe_grouped_w1_act(
    const uint4* __restrict__ z_in,
    const uint4* __restrict__ w1_q,
    const unsigned char* __restrict__ w1_s,
    const unsigned int* __restrict__ sorted_tok_slot,
    const uint4* __restrict__ tiles,
    const unsigned int* __restrict__ plan,
    nv_bfloat16* __restrict__ h_mid,
    unsigned int D_lat,
    unsigned int I_exp,
    unsigned int top_k,
    float clamp_scale,
    unsigned int flags) {
  const unsigned int num_tiles = __ldg(plan + 1);
  const unsigned int n_blocks = (I_exp + 63u) >> 6u;
  const unsigned int total_units = num_tiles * n_blocks;
  if (total_units == 0u) {
    return;
  }
  const unsigned int lane = threadIdx.x;
  const unsigned int warp = threadIdx.y;
  const unsigned int tid = warp * 32u + lane;
  const unsigned int n_groups = D_lat >> 5u;
  const unsigned int n_u4 = n_groups * 4u;
  const unsigned int k_lane = lane & 7u;
  const unsigned int r_id = lane >> 3u;
  const bool round_bf16 = (flags & 1u) != 0u;

  __shared__ unsigned int s_routes[8];
  __shared__ unsigned int s_toks[8];

  for (unsigned int unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
    const unsigned int tile_id = unit / n_blocks;
    const unsigned int n_block = unit - tile_id * n_blocks;
    const uint4 tile = __ldg(tiles + tile_id);
    const unsigned int expert = tile.x;
    const unsigned int slot_base = tile.y;
    const unsigned int n_rows = tile.z;

    if (tid < n_rows) {
      const unsigned int r = __ldg(sorted_tok_slot + slot_base + tid);
      s_routes[tid] = r;
      s_toks[tid] = r / top_k;
    }
    __syncthreads();

    const unsigned int warp_row0 = n_block * 64u + warp * 16u;
    if (warp_row0 < I_exp) {
      const unsigned int out_row0 = warp_row0 + r_id * 4u;
      if (n_rows == 1u) {
        const uint4* x_row = z_in + static_cast<size_t>(s_toks[0]) * n_u4;
        const size_t row_stride = static_cast<size_t>(n_groups);
        const size_t exp_base = static_cast<size_t>(expert) * I_exp * row_stride;
        const unsigned int last_row = I_exp - 1u;
        const size_t b0 = exp_base + static_cast<size_t>(out_row0) * row_stride;
        const size_t b1 = exp_base + static_cast<size_t>(min(out_row0 + 1u, last_row)) * row_stride;
        const size_t b2 = exp_base + static_cast<size_t>(min(out_row0 + 2u, last_row)) * row_stride;
        const size_t b3 = exp_base + static_cast<size_t>(min(out_row0 + 3u, last_row)) * row_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (unsigned int g = k_lane; g < n_groups; g += 8u) {
          nc_mxfp4_dot32_4row_dev(
              ptx_ld_cs_u4(w1_q + b0 + g), ptx_ld_cs_u4(w1_q + b1 + g),
              ptx_ld_cs_u4(w1_q + b2 + g), ptx_ld_cs_u4(w1_q + b3 + g),
              __ldg(w1_s + b0 + g), __ldg(w1_s + b1 + g),
              __ldg(w1_s + b2 + g), __ldg(w1_s + b3 + g),
              x_row + static_cast<size_t>(g) * 4u,
              acc0, acc1, acc2, acc3);
        }
        const float t0 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc0)));
        const float t1 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc1)));
        const float t2 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc2)));
        const float t3 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc3)));
        if (k_lane == 0u) {
          const size_t dst = static_cast<size_t>(s_routes[0]) * I_exp + out_row0;
          const nv_bfloat16 r0 = nc_clamped_relu2_fast(t0, clamp_scale, round_bf16);
          const nv_bfloat16 r1 = nc_clamped_relu2_fast(t1, clamp_scale, round_bf16);
          const nv_bfloat16 r2 = nc_clamped_relu2_fast(t2, clamp_scale, round_bf16);
          const nv_bfloat16 r3 = nc_clamped_relu2_fast(t3, clamp_scale, round_bf16);
          if (out_row0 + 3u < I_exp) {
            *reinterpret_cast<uint2*>(h_mid + dst) = nc_pack_bf16x4(r0, r1, r2, r3);
          } else {
            h_mid[dst] = r0;
            if (out_row0 + 1u < I_exp) h_mid[dst + 1u] = r1;
            if (out_row0 + 2u < I_exp) h_mid[dst + 2u] = r2;
          }
        }
      } else {
        switch (n_rows) {
          case 2u:
            nc_grouped_w1_nr<2>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
          case 3u:
            nc_grouped_w1_nr<3>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
          case 4u:
            nc_grouped_w1_nr<4>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
          case 5u:
            nc_grouped_w1_nr<5>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
          case 6u:
            nc_grouped_w1_nr<6>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
          case 7u:
            nc_grouped_w1_nr<7>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
          default:
            nc_grouped_w1_nr<8>(z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, I_exp, clamp_scale, round_bf16, k_lane, s_toks, s_routes);
            break;
        }
      }
    }
    const unsigned int next_unit = unit + gridDim.x;
    if (next_unit < total_units) {
      const unsigned int next_tile_id = next_unit / n_blocks;
      const unsigned int next_n_block = next_unit - next_tile_id * n_blocks;
      const uint4 next_tile = __ldg(tiles + next_tile_id);
      const unsigned int next_out_row0 = next_n_block * 64u + warp * 16u + r_id * 4u;
      if (next_out_row0 < I_exp) {
        const size_t next_exp_base =
            static_cast<size_t>(next_tile.x) * static_cast<size_t>(I_exp) * n_groups;
        const unsigned int last_row = I_exp - 1u;
        const unsigned int rr = k_lane & 3u;
        const unsigned int g_off = (k_lane < 4u) ? 0u : 8u;
        if (g_off < n_groups) {
          const unsigned int row = min(next_out_row0 + rr, last_row);
          ptx_prefetch_l2(w1_q + next_exp_base + static_cast<size_t>(row) * n_groups + g_off);
        }
        if (k_lane == 0u) {
          ptx_prefetch_l2(w1_s + next_exp_base + static_cast<size_t>(next_out_row0) * n_groups);
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(128, 6) void nc_mxfp4_moe_grouped_w2(
    const uint4* __restrict__ h_mid,
    const uint4* __restrict__ w2_q,
    const unsigned char* __restrict__ w2_s,
    const unsigned int* __restrict__ sorted_tok_slot,
    const uint4* __restrict__ tiles,
    const unsigned int* __restrict__ plan,
    nv_bfloat16* __restrict__ h2_out,
    unsigned int D_lat,
    unsigned int I_exp) {
  const unsigned int num_tiles = __ldg(plan + 1);
  const unsigned int n_blocks = (D_lat + 15u) >> 4u;
  const unsigned int total_units = num_tiles * n_blocks;
  if (total_units == 0u) {
    return;
  }
  const unsigned int lane = threadIdx.x;
  const unsigned int warp = threadIdx.y;
  const unsigned int tid = warp * 32u + lane;
  const unsigned int n_groups = I_exp >> 5u;
  const size_t row_u4 = static_cast<size_t>(n_groups) * 4u;

  __shared__ unsigned int s_routes[8];

  for (unsigned int unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
    const unsigned int tile_id = unit / n_blocks;
    const unsigned int n_block = unit - tile_id * n_blocks;
    const uint4 tile = __ldg(tiles + tile_id);
    const unsigned int expert = tile.x;
    const unsigned int slot_base = tile.y;
    const unsigned int n_rows = tile.z;

    if (tid < n_rows) {
      s_routes[tid] = __ldg(sorted_tok_slot + slot_base + tid);
    }
    __syncthreads();

    const unsigned int d0 = n_block * 16u + warp * 4u;
    if (d0 < D_lat) {
      if (n_rows == 1u) {
        const uint4* h_row = h_mid + static_cast<size_t>(s_routes[0]) * row_u4;
        const size_t row_stride = static_cast<size_t>(n_groups);
        const size_t exp_base = static_cast<size_t>(expert) * D_lat * row_stride;
        const unsigned int last_d = D_lat - 1u;
        const size_t b0 = exp_base + static_cast<size_t>(d0) * row_stride;
        const size_t b1 = exp_base + static_cast<size_t>(min(d0 + 1u, last_d)) * row_stride;
        const size_t b2 = exp_base + static_cast<size_t>(min(d0 + 2u, last_d)) * row_stride;
        const size_t b3 = exp_base + static_cast<size_t>(min(d0 + 3u, last_d)) * row_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (unsigned int g = lane; g < n_groups; g += 32u) {
          nc_mxfp4_dot32_4row_dev(
              ptx_ld_cs_u4(w2_q + b0 + g), ptx_ld_cs_u4(w2_q + b1 + g),
              ptx_ld_cs_u4(w2_q + b2 + g), ptx_ld_cs_u4(w2_q + b3 + g),
              __ldg(w2_s + b0 + g), __ldg(w2_s + b1 + g),
              __ldg(w2_s + b2 + g), __ldg(w2_s + b3 + g),
              h_row + static_cast<size_t>(g) * 4u,
              acc0, acc1, acc2, acc3);
        }
        const float s0 = nc_warp_sum(acc0);
        const float s1 = nc_warp_sum(acc1);
        const float s2 = nc_warp_sum(acc2);
        const float s3 = nc_warp_sum(acc3);
        if (lane == 0u) {
          const size_t dst = static_cast<size_t>(s_routes[0]) * D_lat + d0;
          if (d0 + 3u < D_lat) {
            *reinterpret_cast<uint2*>(h2_out + dst) =
                nc_pack_f32x4_to_bf16x4(make_float4(s0, s1, s2, s3));
          } else {
            h2_out[dst] = __float2bfloat16_rn(s0);
            if (d0 + 1u < D_lat) h2_out[dst + 1u] = __float2bfloat16_rn(s1);
            if (d0 + 2u < D_lat) h2_out[dst + 2u] = __float2bfloat16_rn(s2);
          }
        }
      } else {
        switch (n_rows) {
          case 2u:
            nc_grouped_w2_nr<2>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
          case 3u:
            nc_grouped_w2_nr<3>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
          case 4u:
            nc_grouped_w2_nr<4>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
          case 5u:
            nc_grouped_w2_nr<5>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
          case 6u:
            nc_grouped_w2_nr<6>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
          case 7u:
            nc_grouped_w2_nr<7>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
          default:
            nc_grouped_w2_nr<8>(h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, D_lat, lane, s_routes);
            break;
        }
      }
    }
    const unsigned int next_unit = unit + gridDim.x;
    if (next_unit < total_units) {
      const unsigned int next_tile_id = next_unit / n_blocks;
      const unsigned int next_n_block = next_unit - next_tile_id * n_blocks;
      const uint4 next_tile = __ldg(tiles + next_tile_id);
      const unsigned int next_d0 = next_n_block * 16u + warp * 4u;
      if (next_d0 < D_lat) {
        const size_t next_exp_base =
            static_cast<size_t>(next_tile.x) * static_cast<size_t>(D_lat) * n_groups;
        const unsigned int last_d = D_lat - 1u;
        if (lane < 16u) {
          const unsigned int rr = lane >> 2u;
          const unsigned int g_off = (lane & 3u) * 8u;
          if (g_off < n_groups) {
            const unsigned int d = min(next_d0 + rr, last_d);
            ptx_prefetch_l2(w2_q + next_exp_base + static_cast<size_t>(d) * n_groups + g_off);
          }
        } else if (lane < 20u) {
          const unsigned int rr = lane - 16u;
          const unsigned int d = min(next_d0 + rr, last_d);
          ptx_prefetch_l2(w2_s + next_exp_base + static_cast<size_t>(d) * n_groups);
        }
      }
    }
    __syncthreads();
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(256, 4) void nc_mxfp4_moe_combine_norm(
    const uint2* __restrict__ h2_4,
    const unsigned int* __restrict__ indices,
    const unsigned char* __restrict__ weights_raw,
    const unsigned char* __restrict__ norm_w_raw,
    uint2* __restrict__ out4,
    unsigned int T,
    unsigned int E,
    unsigned int D_lat,
    unsigned int top_k,
    float norm_eps,
    unsigned int flags) {
  const unsigned int t = blockIdx.x;
  if (t >= T) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int stride = blockDim.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int num_warps = stride >> 5u;
  const unsigned int D4 = D_lat >> 2u;
  const bool w_is_f32 = ((flags >> 2u) & 1u) == 0u;
  const bool norm_is_f32 = ((flags >> 1u) & 1u) != 0u;
  const size_t tok_k_base = static_cast<size_t>(t) * top_k;

  __shared__ float s_rw[32];
  __shared__ float s_sq[8];
  for (unsigned int k = tid; k < top_k && k < 32u; k += stride) {
    const unsigned int e = __ldg(indices + tok_k_base + k);
    s_rw[k] = (e < E) ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32) : 0.0f;
  }
  __syncthreads();

  const size_t out_base4 = static_cast<size_t>(t) * D4;

  // Register-only single-element fast path (D4 <= blockDim.x, e.g., D_lat <= 1024):
  // keeps c_bf in 2 registers instead of a dynamically-indexed uint2[8] stack array.
  if (D4 <= stride) {
    uint2 c_bf = make_uint2(0u, 0u);
    float local_sq = 0.0f;
    if (tid < D4) {
      float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (top_k <= 32u) {
        for (unsigned int k = 0u; k < top_k; ++k) {
          const float rw = s_rw[k];
          if (rw != 0.0f) {
            const uint2 hv = __ldg(h2_4 + (tok_k_base + k) * D4 + tid);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            comb.x = fmaf(rw, f0.x, comb.x);
            comb.y = fmaf(rw, f0.y, comb.y);
            comb.z = fmaf(rw, f1.x, comb.z);
            comb.w = fmaf(rw, f1.y, comb.w);
          }
        }
      } else {
        for (unsigned int k = 0u; k < top_k; ++k) {
          const float rw = (k < 32u)
              ? s_rw[k]
              : ((__ldg(indices + tok_k_base + k) < E)
                     ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32)
                     : 0.0f);
          if (rw != 0.0f) {
            const uint2 hv = __ldg(h2_4 + (tok_k_base + k) * D4 + tid);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            comb.x = fmaf(rw, f0.x, comb.x);
            comb.y = fmaf(rw, f0.y, comb.y);
            comb.z = fmaf(rw, f1.x, comb.z);
            comb.w = fmaf(rw, f1.y, comb.w);
          }
        }
      }
      c_bf = nc_pack_f32x4_to_bf16x4(comb);
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      local_sq = fmaf(cf0.x, cf0.x, fmaf(cf0.y, cf0.y, fmaf(cf1.x, cf1.x, fmaf(cf1.y, cf1.y, 0.0f))));
    }

    const float w_sq = nc_warp_sum(local_sq);
    float total_sq;
    if (num_warps == 1u) {
      total_sq = w_sq;
    } else {
      if (lane == 0u) {
        s_sq[warp] = w_sq;
      }
      __syncthreads();
      total_sq = 0.0f;
      for (unsigned int g = 0u; g < num_warps; ++g) {
        total_sq += s_sq[g];
      }
    }
    const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D_lat) + norm_eps);

    if (tid < D4) {
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(tid), norm_is_f32);
      const float4 y = make_float4(
          cf0.x * inv_rms * nw.x,
          cf0.y * inv_rms * nw.y,
          cf1.x * inv_rms * nw.z,
          cf1.y * inv_rms * nw.w);
      out4[out_base4 + tid] = nc_pack_f32x4_to_bf16x4(y);
    }
    return;
  }

  const bool single_pass = (D4 <= stride * 8u);
  uint2 cache[8];
  float local_sq = 0.0f;
  unsigned int c_idx = 0u;

  for (unsigned int d4 = tid; d4 < D4; d4 += stride) {
    float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned int k = 0u; k < top_k; ++k) {
      const float rw = (k < 32u)
          ? s_rw[k]
          : ((__ldg(indices + tok_k_base + k) < E)
                 ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32)
                 : 0.0f);
      if (rw != 0.0f) {
        const uint2 hv = __ldg(h2_4 + (tok_k_base + k) * D4 + d4);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const float2 f0 = __bfloat1622float2(bp[0]);
        const float2 f1 = __bfloat1622float2(bp[1]);
        comb.x = fmaf(rw, f0.x, comb.x);
        comb.y = fmaf(rw, f0.y, comb.y);
        comb.z = fmaf(rw, f1.x, comb.z);
        comb.w = fmaf(rw, f1.y, comb.w);
      }
    }
    const uint2 c_bf = nc_pack_f32x4_to_bf16x4(comb);
    const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
    const float2 cf0 = __bfloat1622float2(cp[0]);
    const float2 cf1 = __bfloat1622float2(cp[1]);
    local_sq = fmaf(cf0.x, cf0.x, fmaf(cf0.y, cf0.y, fmaf(cf1.x, cf1.x, fmaf(cf1.y, cf1.y, local_sq))));
    if (single_pass) {
      cache[c_idx++] = c_bf;
    }
  }

  const float w_sq = nc_warp_sum(local_sq);
  if (lane == 0u) {
    s_sq[warp] = w_sq;
  }
  __syncthreads();

  float total_sq = 0.0f;
  for (unsigned int g = 0u; g < num_warps; ++g) {
    total_sq += s_sq[g];
  }
  const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D_lat) + norm_eps);

  if (single_pass) {
    c_idx = 0u;
    for (unsigned int d4 = tid; d4 < D4; d4 += stride) {
      const uint2 c_bf = cache[c_idx++];
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(d4), norm_is_f32);
      const float4 y = make_float4(
          cf0.x * inv_rms * nw.x,
          cf0.y * inv_rms * nw.y,
          cf1.x * inv_rms * nw.z,
          cf1.y * inv_rms * nw.w);
      out4[out_base4 + d4] = nc_pack_f32x4_to_bf16x4(y);
    }
  } else {
    for (unsigned int d4 = tid; d4 < D4; d4 += stride) {
      float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int k = 0u; k < top_k; ++k) {
        const float rw = (k < 32u)
            ? s_rw[k]
            : ((__ldg(indices + tok_k_base + k) < E)
                   ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32)
                   : 0.0f);
        if (rw != 0.0f) {
          const uint2 hv = __ldg(h2_4 + (tok_k_base + k) * D4 + d4);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
          const float2 f0 = __bfloat1622float2(bp[0]);
          const float2 f1 = __bfloat1622float2(bp[1]);
          comb.x = fmaf(rw, f0.x, comb.x);
          comb.y = fmaf(rw, f0.y, comb.y);
          comb.z = fmaf(rw, f1.x, comb.z);
          comb.w = fmaf(rw, f1.y, comb.w);
        }
      }
      const uint2 c_bf = nc_pack_f32x4_to_bf16x4(comb);
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(d4), norm_is_f32);
      const float4 y = make_float4(
          cf0.x * inv_rms * nw.x,
          cf0.y * inv_rms * nw.y,
          cf1.x * inv_rms * nw.z,
          cf1.y * inv_rms * nw.w);
      out4[out_base4 + d4] = nc_pack_f32x4_to_bf16x4(y);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 6. Regime C (Prefill): Persistent 2-Stage cp.async BF16-TC MMA + Cold GEMV
//    Supports BM = 32 (4 warps, 128 thr) and BM = 64 (8 warps, 256 thr),
//    BN = 64, BK = 64, lossless BF16 weight dequantization (Blackwell
//    cvt.rn.bf16x2.e2m1x2 + mul.rn.bf16x2), exact IEEE FP32 fallback for
//    extreme UE8M0 scales (sb < 2 or sb > 252), and cold-tile (cnt <= 4) GEMV!
// ============================================================================
template <int NR, int PASSES>
__device__ __forceinline__ void nc_pf_cold_w1_nr(
    const uint4* __restrict__ z_u4,
    const uint4* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    nv_bfloat16* __restrict__ out_sorted,
    unsigned int expert,
    unsigned int warp_row0,
    unsigned int n_groups,
    unsigned int N,
    float clamp_scale,
    bool round_bf16,
    unsigned int k_lane,
    unsigned int r_id,
    unsigned int slot_base,
    const unsigned int (&toks)[NR]) {
  const size_t row_u4 = static_cast<size_t>(n_groups) * 4u;
  const size_t exp_base = static_cast<size_t>(expert) * static_cast<size_t>(N) * n_groups;
  for (int pass = 0; pass < PASSES; ++pass) {
    const unsigned int row_base = warp_row0 + static_cast<unsigned int>(pass) * 4u;
    const unsigned int out_row = row_base + r_id;
    const size_t w_base = exp_base + static_cast<size_t>(out_row) * n_groups;
    const uint4* wq_row = w_q + w_base;
    const unsigned char* ws_row = w_s + w_base;

    float a[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      a[r] = 0.0f;
    }
    for (unsigned int g = k_lane; g < n_groups; g += 8u) {
      nc_mxfp4_dot32_nr_dev<NR>(
          ptx_ld_cs_u4(wq_row + g), __ldg(ws_row + g),
          z_u4, toks, row_u4, static_cast<size_t>(g) * 4u, a);
    }
    float t[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      t[r] = __bfloat162float(__float2bfloat16_rn(nc_reduce8(a[r])));
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      unsigned int v_bf = 0u;
      if (k_lane == 0u) {
        const nv_bfloat16 bv = nc_clamped_relu2_fast(t[r], clamp_scale, round_bf16);
        v_bf = static_cast<unsigned int>(*reinterpret_cast<const unsigned short*>(&bv));
      }
      const unsigned int v0 = __shfl_sync(0xFFFFFFFFu, v_bf, 0);
      const unsigned int v1 = __shfl_sync(0xFFFFFFFFu, v_bf, 8);
      const unsigned int v2 = __shfl_sync(0xFFFFFFFFu, v_bf, 16);
      const unsigned int v3 = __shfl_sync(0xFFFFFFFFu, v_bf, 24);
      if (k_lane == 0u && r_id == 0u) {
        *reinterpret_cast<uint2*>(
            out_sorted + static_cast<size_t>(slot_base + r) * N + row_base) =
            make_uint2(v0 | (v1 << 16u), v2 | (v3 << 16u));
      }
    }
  }
}

template <int NR, int ROWS_PER_WARP>
__device__ __forceinline__ void nc_pf_cold_w2_nr(
    const uint4* __restrict__ h_u4,
    const uint4* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    nv_bfloat16* __restrict__ out_sorted,
    unsigned int expert,
    unsigned int warp_row0,
    unsigned int n_groups,
    unsigned int N,
    unsigned int lane,
    unsigned int slot_base) {
  const size_t row_u4 = static_cast<size_t>(n_groups) * 4u;
  const size_t exp_base = static_cast<size_t>(expert) * static_cast<size_t>(N) * n_groups;
  unsigned int rows[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    rows[r] = slot_base + static_cast<unsigned int>(r);
  }
  for (int rr4 = 0; rr4 < ROWS_PER_WARP; rr4 += 4) {
    const unsigned int row_base = warp_row0 + static_cast<unsigned int>(rr4);
    nv_bfloat16 out_vals[NR][4];
#pragma unroll
    for (unsigned int q = 0u; q < 4u; ++q) {
      const unsigned int out_row = row_base + q;
      const size_t w_base = exp_base + static_cast<size_t>(out_row) * n_groups;
      const uint4* wq_row = w_q + w_base;
      const unsigned char* ws_row = w_s + w_base;

      float a[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        a[r] = 0.0f;
      }
      for (unsigned int g = lane; g < n_groups; g += 32u) {
        nc_mxfp4_dot32_nr_dev<NR>(
            ptx_ld_cs_u4(wq_row + g), __ldg(ws_row + g),
            h_u4, rows, row_u4, static_cast<size_t>(g) * 4u, a);
      }
      float s[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        s[r] = nc_warp_sum(a[r]);
      }
      if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          out_vals[r][q] = __float2bfloat16_rn(s[r]);
        }
      }
    }
    if (lane == 0u) {
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        *reinterpret_cast<uint2*>(
            out_sorted + static_cast<size_t>(rows[r]) * N + row_base) =
            nc_pack_bf16x4(out_vals[r][0], out_vals[r][1], out_vals[r][2], out_vals[r][3]);
      }
    }
  }
}

)cuda"
R"cuda(
template <int BM, bool DO_ACT>
__global__ __launch_bounds__(BM == 64 ? 256 : 128, BM == 64 ? 4 : 6)
void nc_mxfp4_moe_prefill_mma(
    const nv_bfloat16* __restrict__ x_in,
    const unsigned int* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    const unsigned int* __restrict__ sorted_tok_slot,
    const uint4* __restrict__ tiles,
    const unsigned int* __restrict__ plan,
    nv_bfloat16* __restrict__ out_sorted,
    unsigned int K,
    unsigned int N,
    unsigned int top_k,
    float clamp_scale,
    unsigned int flags) {
  const unsigned int num_tiles = __ldg(plan + 1);
  const unsigned int n_blocks = N >> 6u; // N / 64 (N % 64 == 0)
  const unsigned long long total_units =
      static_cast<unsigned long long>(num_tiles) * static_cast<unsigned long long>(n_blocks);
  if (total_units == 0ull) {
    return;
  }

  constexpr int NUM_WARPS = (BM == 64) ? 8 : 4;
  constexpr int ROWS_PER_WARP = 64 / NUM_WARPS; // 8 for BM=64, 16 for BM=32
  constexpr int M_CHUNKS = 4;                   // Each M-warp owns 32 tokens = 4 x 8 tokens

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int wm = (BM == 64) ? (warp >> 2u) : 0u;
  const unsigned int wn = warp & 3u;
  const unsigned int g_id = lane >> 2u;
  const unsigned int t_id = lane & 3u;

  const unsigned int k_steps = K >> 6u;  // K / 64
  const unsigned int k_w_u4 = K >> 5u;   // K / 32 (weight uint4 stride = n_groups)
  const unsigned int k_x_u4 = K >> 3u;   // K / 8  (BF16 uint4 stride in x_in)
  const unsigned int n_x_u4 = N >> 3u;   // N / 8  (BF16 uint4 stride in out_sorted)
  const bool round_bf16 = (flags & 1u) != 0u;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);
  const unsigned short* ws_u16 = reinterpret_cast<const unsigned short*>(w_s);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_in);

  struct PfStage {
    alignas(16) uint4 wq[64][2];
    alignas(16) uint4 x[BM][8];
    alignas(16) unsigned short ws[64];
  };
  union PfShared {
    PfStage st[2];
    alignas(16) nv_bfloat16 epi[BM][64];
  };
  __shared__ alignas(16) PfShared sh;
  __shared__ unsigned int s_tok[BM];

  const unsigned int wr = tid >> 1u;              // 0..63 (for tid < 128)
  const unsigned int wc = tid & 1u;               // 0..1
  const unsigned int wcs = wc ^ ((wr >> 2u) & 1u);
  const unsigned int xr0 = tid >> 3u;             // 0..15 (BM=32) or 0..31 (BM=64)
  const unsigned int xr1 = xr0 + (BM >> 1);       // 16..31 (BM=32) or 32..63 (BM=64)
  const unsigned int xc = tid & 7u;               // 0..7
  const unsigned int xcs0 = xc ^ (xr0 & 7u);
  const unsigned int xcs1 = xc ^ (xr1 & 7u);

  const unsigned int r0_w = wn * 16u + g_id;
  const unsigned int r1_w = r0_w + 8u;
  const unsigned int r_swz = (g_id >> 2u) & 1u;

  for (unsigned long long unit = static_cast<unsigned long long>(blockIdx.x);
       unit < total_units;
       unit += static_cast<unsigned long long>(gridDim.x)) {
    const unsigned int tile_id = static_cast<unsigned int>(unit / n_blocks);
    const unsigned int n_block = static_cast<unsigned int>(unit - static_cast<unsigned long long>(tile_id) * n_blocks);
    const uint4 tile = __ldg(tiles + tile_id);
    const unsigned int expert = tile.x;
    const unsigned int slot_base = tile.y;
    const unsigned int cnt = tile.z;
    const unsigned int tflags = tile.w;
    if (cnt == 0u) {
      continue;
    }

    const unsigned int col0 = n_block * 64u;

    // Cold-tile (cnt <= 4) 0-SMEM, 0-barrier GEMV fast path (100% CTA-uniform!).
    if ((tflags & 1u) != 0u && cnt <= 4u) {
      const unsigned int warp_row0 = col0 + warp * ROWS_PER_WARP;
      if constexpr (DO_ACT) {
        const unsigned int k_lane = lane & 7u;
        const unsigned int r_id = lane >> 3u;
        if (cnt == 1u) {
          const unsigned int tok0 = __ldg(sorted_tok_slot + slot_base) / top_k;
          const uint4* x_row = x_u4 + static_cast<size_t>(tok0) * (k_w_u4 * 4u);
          const size_t exp_base = static_cast<size_t>(expert) * N * k_w_u4;
          if constexpr (ROWS_PER_WARP == 16) {
            const unsigned int out_row0 = warp_row0 + r_id * 4u;
            const size_t b0 = exp_base + static_cast<size_t>(out_row0) * k_w_u4;
            const size_t b1 = b0 + k_w_u4;
            const size_t b2 = b0 + 2u * k_w_u4;
            const size_t b3 = b0 + 3u * k_w_u4;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (unsigned int g = k_lane; g < k_w_u4; g += 8u) {
              nc_mxfp4_dot32_4row_dev(
                  ptx_ld_cs_u4(w_u4 + b0 + g), ptx_ld_cs_u4(w_u4 + b1 + g),
                  ptx_ld_cs_u4(w_u4 + b2 + g), ptx_ld_cs_u4(w_u4 + b3 + g),
                  __ldg(w_s + b0 + g), __ldg(w_s + b1 + g),
                  __ldg(w_s + b2 + g), __ldg(w_s + b3 + g),
                  x_row + static_cast<size_t>(g) * 4u,
                  acc0, acc1, acc2, acc3);
            }
            const float t0 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc0)));
            const float t1 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc1)));
            const float t2 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc2)));
            const float t3 = __bfloat162float(__float2bfloat16_rn(nc_reduce8(acc3)));
            if (k_lane == 0u) {
              *reinterpret_cast<uint2*>(
                  out_sorted + static_cast<size_t>(slot_base) * N + out_row0) =
                  nc_pack_bf16x4(
                      nc_clamped_relu2_fast(t0, clamp_scale, round_bf16),
                      nc_clamped_relu2_fast(t1, clamp_scale, round_bf16),
                      nc_clamped_relu2_fast(t2, clamp_scale, round_bf16),
                      nc_clamped_relu2_fast(t3, clamp_scale, round_bf16));
            }
          } else {
            const unsigned int k_lane16 = lane & 15u;
            const unsigned int r_id2 = lane >> 4u;
            const unsigned int out_row0 = warp_row0 + r_id2 * 4u;
            const size_t b0 = exp_base + static_cast<size_t>(out_row0) * k_w_u4;
            const size_t b1 = b0 + k_w_u4;
            const size_t b2 = b0 + 2u * k_w_u4;
            const size_t b3 = b0 + 3u * k_w_u4;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (unsigned int g = k_lane16; g < k_w_u4; g += 16u) {
              nc_mxfp4_dot32_4row_dev(
                  ptx_ld_cs_u4(w_u4 + b0 + g), ptx_ld_cs_u4(w_u4 + b1 + g),
                  ptx_ld_cs_u4(w_u4 + b2 + g), ptx_ld_cs_u4(w_u4 + b3 + g),
                  __ldg(w_s + b0 + g), __ldg(w_s + b1 + g),
                  __ldg(w_s + b2 + g), __ldg(w_s + b3 + g),
                  x_row + static_cast<size_t>(g) * 4u,
                  acc0, acc1, acc2, acc3);
            }
            const float t0 = __bfloat162float(__float2bfloat16_rn(nc_reduce16(acc0)));
            const float t1 = __bfloat162float(__float2bfloat16_rn(nc_reduce16(acc1)));
            const float t2 = __bfloat162float(__float2bfloat16_rn(nc_reduce16(acc2)));
            const float t3 = __bfloat162float(__float2bfloat16_rn(nc_reduce16(acc3)));
            if (k_lane16 == 0u) {
              *reinterpret_cast<uint2*>(
                  out_sorted + static_cast<size_t>(slot_base) * N + out_row0) =
                  nc_pack_bf16x4(
                      nc_clamped_relu2_fast(t0, clamp_scale, round_bf16),
                      nc_clamped_relu2_fast(t1, clamp_scale, round_bf16),
                      nc_clamped_relu2_fast(t2, clamp_scale, round_bf16),
                      nc_clamped_relu2_fast(t3, clamp_scale, round_bf16));
            }
          }
        } else if (cnt == 2u) {
          unsigned int toks[2] = {
              __ldg(sorted_tok_slot + slot_base + 0u) / top_k,
              __ldg(sorted_tok_slot + slot_base + 1u) / top_k};
          nc_pf_cold_w1_nr<2, ROWS_PER_WARP / 4>(
              x_u4, w_u4, w_s, out_sorted, expert, warp_row0, k_w_u4, N,
              clamp_scale, round_bf16, k_lane, r_id, slot_base, toks);
        } else if (cnt == 3u) {
          unsigned int toks[3] = {
              __ldg(sorted_tok_slot + slot_base + 0u) / top_k,
              __ldg(sorted_tok_slot + slot_base + 1u) / top_k,
              __ldg(sorted_tok_slot + slot_base + 2u) / top_k};
          nc_pf_cold_w1_nr<3, ROWS_PER_WARP / 4>(
              x_u4, w_u4, w_s, out_sorted, expert, warp_row0, k_w_u4, N,
              clamp_scale, round_bf16, k_lane, r_id, slot_base, toks);
        } else {
          unsigned int toks[4] = {
              __ldg(sorted_tok_slot + slot_base + 0u) / top_k,
              __ldg(sorted_tok_slot + slot_base + 1u) / top_k,
              __ldg(sorted_tok_slot + slot_base + 2u) / top_k,
              __ldg(sorted_tok_slot + slot_base + 3u) / top_k};
          nc_pf_cold_w1_nr<4, ROWS_PER_WARP / 4>(
              x_u4, w_u4, w_s, out_sorted, expert, warp_row0, k_w_u4, N,
              clamp_scale, round_bf16, k_lane, r_id, slot_base, toks);
        }
      } else {
        if (cnt == 1u) {
          const uint4* h_row = x_u4 + static_cast<size_t>(slot_base) * (k_w_u4 * 4u);
          const size_t exp_base = static_cast<size_t>(expert) * N * k_w_u4;
          for (int rr4 = 0; rr4 < ROWS_PER_WARP; rr4 += 4) {
            const unsigned int d0 = warp_row0 + static_cast<unsigned int>(rr4);
            const size_t b0 = exp_base + static_cast<size_t>(d0) * k_w_u4;
            const size_t b1 = b0 + k_w_u4;
            const size_t b2 = b0 + 2u * k_w_u4;
            const size_t b3 = b0 + 3u * k_w_u4;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (unsigned int g = lane; g < k_w_u4; g += 32u) {
              nc_mxfp4_dot32_4row_dev(
                  ptx_ld_cs_u4(w_u4 + b0 + g), ptx_ld_cs_u4(w_u4 + b1 + g),
                  ptx_ld_cs_u4(w_u4 + b2 + g), ptx_ld_cs_u4(w_u4 + b3 + g),
                  __ldg(w_s + b0 + g), __ldg(w_s + b1 + g),
                  __ldg(w_s + b2 + g), __ldg(w_s + b3 + g),
                  h_row + static_cast<size_t>(g) * 4u,
                  acc0, acc1, acc2, acc3);
            }
            const float s0 = nc_warp_sum(acc0);
            const float s1 = nc_warp_sum(acc1);
            const float s2 = nc_warp_sum(acc2);
            const float s3 = nc_warp_sum(acc3);
            if (lane == 0u) {
              *reinterpret_cast<uint2*>(
                  out_sorted + static_cast<size_t>(slot_base) * N + d0) =
                  nc_pack_f32x4_to_bf16x4(make_float4(s0, s1, s2, s3));
            }
          }
        } else if (cnt == 2u) {
          nc_pf_cold_w2_nr<2, ROWS_PER_WARP>(
              x_u4, w_u4, w_s, out_sorted, expert, warp_row0, k_w_u4, N, lane, slot_base);
        } else if (cnt == 3u) {
          nc_pf_cold_w2_nr<3, ROWS_PER_WARP>(
              x_u4, w_u4, w_s, out_sorted, expert, warp_row0, k_w_u4, N, lane, slot_base);
        } else {
          nc_pf_cold_w2_nr<4, ROWS_PER_WARP>(
              x_u4, w_u4, w_s, out_sorted, expert, warp_row0, k_w_u4, N, lane, slot_base);
        }
      }
      continue;
    }
)cuda"
R"cuda(
    // Hot/Medium Tile: 2-stage cp.async double-buffered SMEM + m16n8k16 BF16 Tensor Core MMA!
    if constexpr (DO_ACT) {
      if (tid < cnt) {
        s_tok[tid] = __ldg(sorted_tok_slot + slot_base + tid) / top_k;
      }
      __syncthreads();
    }

    const size_t exp_row0 = static_cast<size_t>(expert) * N + col0;
    const uint4* w_src = w_u4 + (exp_row0 + wr) * k_w_u4 + wc;
    const unsigned short* ws_src = ws_u16 + (exp_row0 + tid) * k_steps;

    const bool xv0 = (xr0 < cnt);
    const bool xv1 = (xr1 < cnt);
    const size_t xrow0 = xv0
        ? (DO_ACT ? static_cast<size_t>(s_tok[xr0]) : static_cast<size_t>(slot_base + xr0))
        : 0u;
    const size_t xrow1 = xv1
        ? (DO_ACT ? static_cast<size_t>(s_tok[xr1]) : static_cast<size_t>(slot_base + xr1))
        : 0u;
    const uint4* x_src0 = x_u4 + xrow0 * k_x_u4 + xc;
    const uint4* x_src1 = x_u4 + xrow1 * k_x_u4 + xc;

    auto load_stage = [&](int s_idx, unsigned int step) {
      PfStage& p = sh.st[s_idx];
      if (BM == 32 || tid < 128u) {
        ptx_cp_async16_cg(&p.wq[wr][wcs], w_src + step * 2u);
      }
      nc_cp_async16_ca_zfill(&p.x[xr0][xcs0], x_src0 + step * 8u, xv0);
      nc_cp_async16_ca_zfill(&p.x[xr1][xcs1], x_src1 + step * 8u, xv1);
      if (tid < 64u) {
        p.ws[tid] = __ldg(ws_src + step);
      }
      ptx_cp_commit();
    };

    load_stage(0, 0u);

    float acc[M_CHUNKS][4];
#pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
      acc[mc][0] = 0.0f;
      acc[mc][1] = 0.0f;
      acc[mc][2] = 0.0f;
      acc[mc][3] = 0.0f;
    }

#pragma unroll 1
    for (unsigned int step = 0u; step < k_steps; ++step) {
      const int cur = static_cast<int>(step & 1u);
      const int nxt = cur ^ 1;
      ptx_cp_wait<0>();
      __syncthreads();
      if (step + 1u < k_steps) {
        load_stage(nxt, step + 1u);
      } else {
        const unsigned long long next_unit =
            unit + static_cast<unsigned long long>(gridDim.x);
        if (next_unit < total_units) {
          const unsigned int next_tile_id =
              static_cast<unsigned int>(next_unit / n_blocks);
          const unsigned int next_n_block = static_cast<unsigned int>(
              next_unit - static_cast<unsigned long long>(next_tile_id) * n_blocks);
          const uint4 next_tile = __ldg(tiles + next_tile_id);
          const unsigned int next_cnt = next_tile.z;
          if (next_cnt > 0u) {
            const unsigned int next_col0 = next_n_block * 64u;
            const size_t next_exp_row0 =
                static_cast<size_t>(next_tile.x) * N + next_col0;
            if (BM == 32 || tid < 128u) {
              ptx_prefetch_l2(w_u4 + (next_exp_row0 + wr) * k_w_u4 + wc);
            }
            if (tid < 64u) {
              ptx_prefetch_l2(ws_u16 + (next_exp_row0 + tid) * k_steps);
            }
            if constexpr (!DO_ACT) {
              if (next_tile_id != tile_id) {
                const unsigned int next_slot_base = next_tile.y;
                if (xr0 < next_cnt) {
                  ptx_prefetch_l2(
                      x_u4 + static_cast<size_t>(next_slot_base + xr0) * k_x_u4 + xc);
                }
                if (xr1 < next_cnt) {
                  ptx_prefetch_l2(
                      x_u4 + static_cast<size_t>(next_slot_base + xr1) * k_x_u4 + xc);
                }
              }
            }
          }
        }
      }

      const PfStage& p = sh.st[cur];
      const unsigned short ws0_u16 = p.ws[r0_w];
      const unsigned short ws1_u16 = p.ws[r1_w];

#pragma unroll
      for (unsigned int half = 0u; half < 2u; ++half) {
        const unsigned int w_col = half ^ r_swz;
        const uint4 w0_v = p.wq[r0_w][w_col];
        const uint4 w1_v = p.wq[r1_w][w_col];
        const unsigned int sb0 = (half == 0u) ? (ws0_u16 & 0xFFu) : (ws0_u16 >> 8u);
        const unsigned int sb1 = (half == 0u) ? (ws1_u16 & 0xFFu) : (ws1_u16 >> 8u);

        unsigned int a0_0 = nc_fast_e2m1x2_to_bf16x2((w0_v.x >> (t_id * 8u)) & 0xFFu);
        unsigned int a1_0 = nc_fast_e2m1x2_to_bf16x2((w1_v.x >> (t_id * 8u)) & 0xFFu);
        unsigned int a2_0 = nc_fast_e2m1x2_to_bf16x2((w0_v.y >> (t_id * 8u)) & 0xFFu);
        unsigned int a3_0 = nc_fast_e2m1x2_to_bf16x2((w1_v.y >> (t_id * 8u)) & 0xFFu);

        unsigned int a0_1 = nc_fast_e2m1x2_to_bf16x2((w0_v.z >> (t_id * 8u)) & 0xFFu);
        unsigned int a1_1 = nc_fast_e2m1x2_to_bf16x2((w1_v.z >> (t_id * 8u)) & 0xFFu);
        unsigned int a2_1 = nc_fast_e2m1x2_to_bf16x2((w0_v.w >> (t_id * 8u)) & 0xFFu);
        unsigned int a3_1 = nc_fast_e2m1x2_to_bf16x2((w1_v.w >> (t_id * 8u)) & 0xFFu);

        const bool in_range = (sb0 >= 2u && sb0 <= 252u && sb1 >= 2u && sb1 <= 252u);
        const unsigned int c0 = (half * 4u + 0u) ^ g_id;
        const unsigned int c1 = (half * 4u + 1u) ^ g_id;
        const unsigned int c2 = (half * 4u + 2u) ^ g_id;
        const unsigned int c3 = (half * 4u + 3u) ^ g_id;

        if (__all_sync(0xFFFFFFFFu, in_range)) {
          // 0-ULP exact lossless BF16 pre-scaling (1 HMUL2.BF16/pair, 0 extra FMAs!).
          const unsigned int s0_bf2 = (sb0 << 7u) | (sb0 << 23u);
          const unsigned int s1_bf2 = (sb1 << 7u) | (sb1 << 23u);
          a0_0 = nc_mul_bf16x2_u32(a0_0, s0_bf2);
          a1_0 = nc_mul_bf16x2_u32(a1_0, s1_bf2);
          a2_0 = nc_mul_bf16x2_u32(a2_0, s0_bf2);
          a3_0 = nc_mul_bf16x2_u32(a3_0, s1_bf2);
          a0_1 = nc_mul_bf16x2_u32(a0_1, s0_bf2);
          a1_1 = nc_mul_bf16x2_u32(a1_1, s1_bf2);
          a2_1 = nc_mul_bf16x2_u32(a2_1, s0_bf2);
          a3_1 = nc_mul_bf16x2_u32(a3_1, s1_bf2);

#pragma unroll
          for (int mc = 0; mc < M_CHUNKS; ++mc) {
            const unsigned int m_base = wm * 32u + static_cast<unsigned int>(mc) * 8u;
            if (m_base < cnt) {
              const uint4* sx = p.x[m_base + g_id];
              const unsigned int b0_0 = reinterpret_cast<const unsigned int*>(&sx[c0])[t_id];
              const unsigned int b1_0 = reinterpret_cast<const unsigned int*>(&sx[c1])[t_id];
              ptx_mma_m16n8k16_bf16(
                  acc[mc][0], acc[mc][1], acc[mc][2], acc[mc][3],
                  a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
              const unsigned int b0_1 = reinterpret_cast<const unsigned int*>(&sx[c2])[t_id];
              const unsigned int b1_1 = reinterpret_cast<const unsigned int*>(&sx[c3])[t_id];
              ptx_mma_m16n8k16_bf16(
                  acc[mc][0], acc[mc][1], acc[mc][2], acc[mc][3],
                  a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            }
          }
        } else {
          // Exact IEEE FP32 post-scaling for extreme UE8M0 bytes (0, 1, 253, 254, 255).
          const float sc0 = nc_decode_e8m0(sb0);
          const float sc1 = nc_decode_e8m0(sb1);
#pragma unroll
          for (int mc = 0; mc < M_CHUNKS; ++mc) {
            const unsigned int m_base = wm * 32u + static_cast<unsigned int>(mc) * 8u;
            if (m_base < cnt) {
              const uint4* sx = p.x[m_base + g_id];
              float d[4];
              const unsigned int b0_0 = reinterpret_cast<const unsigned int*>(&sx[c0])[t_id];
              const unsigned int b1_0 = reinterpret_cast<const unsigned int*>(&sx[c1])[t_id];
              ptx_mma_m16n8k16_bf16_z(
                  d[0], d[1], d[2], d[3], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
              const unsigned int b0_1 = reinterpret_cast<const unsigned int*>(&sx[c2])[t_id];
              const unsigned int b1_1 = reinterpret_cast<const unsigned int*>(&sx[c3])[t_id];
              ptx_mma_m16n8k16_bf16(
                  d[0], d[1], d[2], d[3], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
              acc[mc][0] = fmaf(sc0, d[0], acc[mc][0]);
              acc[mc][1] = fmaf(sc0, d[1], acc[mc][1]);
              acc[mc][2] = fmaf(sc1, d[2], acc[mc][2]);
              acc[mc][3] = fmaf(sc1, d[3], acc[mc][3]);
            }
          }
        }
      }
    }
    __syncthreads();

    // Epilogue: optional ClampedReLU2 -> SMEM -> 100% coalesced uint4 stores!
    auto epilogue_val = [&](float v) -> nv_bfloat16 {
      const nv_bfloat16 bf = __float2bfloat16_rn(v);
      if constexpr (DO_ACT) {
        return nc_clamped_relu2_fast(__bfloat162float(bf), clamp_scale, round_bf16);
      } else {
        return bf;
      }
    };

#pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
      const unsigned int r_even = wm * 32u + static_cast<unsigned int>(mc) * 8u + 2u * t_id;
      if (r_even < cnt) {
        sh.epi[r_even][r0_w] = epilogue_val(acc[mc][0]);
        sh.epi[r_even][r1_w] = epilogue_val(acc[mc][2]);
      }
      if (r_even + 1u < cnt) {
        sh.epi[r_even + 1u][r0_w] = epilogue_val(acc[mc][1]);
        sh.epi[r_even + 1u][r1_w] = epilogue_val(acc[mc][3]);
      }
    }
    __syncthreads();

    uint4* out_u4 = reinterpret_cast<uint4*>(out_sorted);
    if (xv0) {
      out_u4[static_cast<size_t>(slot_base + xr0) * n_x_u4 + n_block * 8u + xc] =
          reinterpret_cast<const uint4*>(sh.epi[xr0])[xc];
    }
    if (xv1) {
      out_u4[static_cast<size_t>(slot_base + xr1) * n_x_u4 + n_block * 8u + xc] =
          reinterpret_cast<const uint4*>(sh.epi[xr1])[xc];
    }
    __syncthreads();
  }
}

)cuda"
R"cuda(
// ============================================================================
// 7. Regime C Stage 4: Direct Sorted Gather + Combine + Latent RMSNorm
//    Grid: (T, 1, 1), Block: (min(256, ceil(D4 / 32) * 32), 1, 1)
//    For D_lat = 768 (D4 = 192): launches 192 threads (6 warps, 0 idle warps,
//    0 local-memory cache spills) while staying bit-exact with 256 threads.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void nc_mxfp4_moe_combine_norm_sorted(
    const uint2* __restrict__ h2_sorted4,
    const unsigned int* __restrict__ route_to_sorted,
    const unsigned char* __restrict__ weights_raw,
    const unsigned char* __restrict__ norm_w_raw,
    uint2* __restrict__ out4,
    unsigned int T,
    unsigned int D_lat,
    unsigned int top_k,
    float norm_eps,
    unsigned int flags) {
  const unsigned int t = blockIdx.x;
  if (t >= T) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int stride = blockDim.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int num_warps = stride >> 5u;
  const unsigned int D4 = D_lat >> 2u;
  const bool w_is_f32 = ((flags >> 2u) & 1u) == 0u;
  const bool norm_is_f32 = ((flags >> 1u) & 1u) != 0u;
  const size_t tok_k_base = static_cast<size_t>(t) * top_k;

  __shared__ float s_rw[32];
  __shared__ unsigned int s_sorted[32];
  __shared__ float s_sq[8];
  for (unsigned int k = tid; k < top_k && k < 32u; k += stride) {
    const unsigned int s = __ldg(route_to_sorted + tok_k_base + k);
    s_sorted[k] = s;
    s_rw[k] = (s != 0xFFFFFFFFu) ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32) : 0.0f;
  }
  __syncthreads();

  const size_t out_base4 = static_cast<size_t>(t) * D4;

  // Register-only single-element fast path (D4 <= blockDim.x, e.g., D_lat <= 1024):
  // keeps c_bf in 2 registers instead of a dynamically-indexed uint2[8] stack array.
  if (D4 <= stride) {
    uint2 c_bf = make_uint2(0u, 0u);
    float local_sq = 0.0f;
    if (tid < D4) {
      float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (top_k <= 32u) {
        for (unsigned int k = 0u; k < top_k; ++k) {
          const unsigned int s = s_sorted[k];
          const float rw = s_rw[k];
          if (rw != 0.0f && s != 0xFFFFFFFFu) {
            const uint2 hv = __ldg(h2_sorted4 + static_cast<size_t>(s) * D4 + tid);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            comb.x = fmaf(rw, f0.x, comb.x);
            comb.y = fmaf(rw, f0.y, comb.y);
            comb.z = fmaf(rw, f1.x, comb.z);
            comb.w = fmaf(rw, f1.y, comb.w);
          }
        }
      } else {
        for (unsigned int k = 0u; k < top_k; ++k) {
          const unsigned int s = (k < 32u) ? s_sorted[k] : __ldg(route_to_sorted + tok_k_base + k);
          const float rw = (k < 32u)
              ? s_rw[k]
              : ((s != 0xFFFFFFFFu) ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32) : 0.0f);
          if (rw != 0.0f && s != 0xFFFFFFFFu) {
            const uint2 hv = __ldg(h2_sorted4 + static_cast<size_t>(s) * D4 + tid);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            comb.x = fmaf(rw, f0.x, comb.x);
            comb.y = fmaf(rw, f0.y, comb.y);
            comb.z = fmaf(rw, f1.x, comb.z);
            comb.w = fmaf(rw, f1.y, comb.w);
          }
        }
      }
      c_bf = nc_pack_f32x4_to_bf16x4(comb);
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      local_sq = fmaf(cf0.x, cf0.x, fmaf(cf0.y, cf0.y, fmaf(cf1.x, cf1.x, fmaf(cf1.y, cf1.y, 0.0f))));
    }

    const float w_sq = nc_warp_sum(local_sq);
    float total_sq;
    if (num_warps == 1u) {
      total_sq = w_sq;
    } else {
      if (lane == 0u) {
        s_sq[warp] = w_sq;
      }
      __syncthreads();
      total_sq = 0.0f;
      for (unsigned int g = 0u; g < num_warps; ++g) {
        total_sq += s_sq[g];
      }
    }
    const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D_lat) + norm_eps);

    if (tid < D4) {
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(tid), norm_is_f32);
      const float4 y = make_float4(
          cf0.x * inv_rms * nw.x,
          cf0.y * inv_rms * nw.y,
          cf1.x * inv_rms * nw.z,
          cf1.y * inv_rms * nw.w);
      out4[out_base4 + tid] = nc_pack_f32x4_to_bf16x4(y);
    }
    return;
  }

  const bool single_pass = (D4 <= stride * 8u);
  uint2 cache[8];
  float local_sq = 0.0f;
  unsigned int c_idx = 0u;

  for (unsigned int d4 = tid; d4 < D4; d4 += stride) {
    float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned int k = 0u; k < top_k; ++k) {
      const unsigned int s = (k < 32u) ? s_sorted[k] : __ldg(route_to_sorted + tok_k_base + k);
      const float rw = (k < 32u)
          ? s_rw[k]
          : ((s != 0xFFFFFFFFu) ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32) : 0.0f);
      if (rw != 0.0f && s != 0xFFFFFFFFu) {
        const uint2 hv = __ldg(h2_sorted4 + static_cast<size_t>(s) * D4 + d4);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const float2 f0 = __bfloat1622float2(bp[0]);
        const float2 f1 = __bfloat1622float2(bp[1]);
        comb.x = fmaf(rw, f0.x, comb.x);
        comb.y = fmaf(rw, f0.y, comb.y);
        comb.z = fmaf(rw, f1.x, comb.z);
        comb.w = fmaf(rw, f1.y, comb.w);
      }
    }
    const uint2 c_bf = nc_pack_f32x4_to_bf16x4(comb);
    const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
    const float2 cf0 = __bfloat1622float2(cp[0]);
    const float2 cf1 = __bfloat1622float2(cp[1]);
    local_sq = fmaf(cf0.x, cf0.x, fmaf(cf0.y, cf0.y, fmaf(cf1.x, cf1.x, fmaf(cf1.y, cf1.y, local_sq))));
    if (single_pass) {
      cache[c_idx++] = c_bf;
    }
  }

  const float w_sq = nc_warp_sum(local_sq);
  if (lane == 0u) {
    s_sq[warp] = w_sq;
  }
  __syncthreads();

  float total_sq = 0.0f;
  for (unsigned int g = 0u; g < num_warps; ++g) {
    total_sq += s_sq[g];
  }
  const float inv_rms = 1.0f / sqrtf(total_sq / static_cast<float>(D_lat) + norm_eps);

  if (single_pass) {
    c_idx = 0u;
    for (unsigned int d4 = tid; d4 < D4; d4 += stride) {
      const uint2 c_bf = cache[c_idx++];
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(d4), norm_is_f32);
      const float4 y = make_float4(
          cf0.x * inv_rms * nw.x,
          cf0.y * inv_rms * nw.y,
          cf1.x * inv_rms * nw.z,
          cf1.y * inv_rms * nw.w);
      out4[out_base4 + d4] = nc_pack_f32x4_to_bf16x4(y);
    }
  } else {
    for (unsigned int d4 = tid; d4 < D4; d4 += stride) {
      float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int k = 0u; k < top_k; ++k) {
        const unsigned int s = (k < 32u) ? s_sorted[k] : __ldg(route_to_sorted + tok_k_base + k);
        const float rw = (k < 32u)
            ? s_rw[k]
            : ((s != 0xFFFFFFFFu) ? nc_read_f32(weights_raw, tok_k_base + k, w_is_f32) : 0.0f);
        if (rw != 0.0f && s != 0xFFFFFFFFu) {
          const uint2 hv = __ldg(h2_sorted4 + static_cast<size_t>(s) * D4 + d4);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&hv);
          const float2 f0 = __bfloat1622float2(bp[0]);
          const float2 f1 = __bfloat1622float2(bp[1]);
          comb.x = fmaf(rw, f0.x, comb.x);
          comb.y = fmaf(rw, f0.y, comb.y);
          comb.z = fmaf(rw, f1.x, comb.z);
          comb.w = fmaf(rw, f1.y, comb.w);
        }
      }
      const uint2 c_bf = nc_pack_f32x4_to_bf16x4(comb);
      const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c_bf);
      const float2 cf0 = __bfloat1622float2(cp[0]);
      const float2 cf1 = __bfloat1622float2(cp[1]);
      const float4 nw = nc_read_f32_4(norm_w_raw, static_cast<size_t>(d4), norm_is_f32);
      const float4 y = make_float4(
          cf0.x * inv_rms * nw.x,
          cf0.y * inv_rms * nw.y,
          cf1.x * inv_rms * nw.z,
          cf1.y * inv_rms * nw.w);
      out4[out_base4 + d4] = nc_pack_f32x4_to_bf16x4(y);
    }
  }
}
)cuda"
