R"cuda(
// ============================================================================
// Qwen3.5 MoE Extended CUDA Kernels (MXFP8, Dense BF16, Grouped NVFP4 Few,
// and Persistent Blackwell FP4xFP4 Prefill Down)
// Requires ptx_helpers.cu.inc prepended.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define Q35X_HAS_HW_MMA_FP4 1
#else
#define Q35X_HAS_HW_MMA_FP4 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define Q35X_HAS_HW_BF16_CVT 1
#else
#define Q35X_HAS_HW_BF16_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define Q35X_HAS_HW_FP8_F16_CVT 1
#else
#define Q35X_HAS_HW_FP8_F16_CVT 0
#endif

__device__ __forceinline__ float q35x_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float q35x_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q35x_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float q35x_halfwarp_sum(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float q35x_load_outer(
    const float* __restrict__ outer, int outer_len, int expert) {
  if (!outer || outer_len <= 0) return 1.0f;
  return __ldg(outer + (outer_len == 1 ? 0 : expert));
}

__device__ __forceinline__ unsigned short q35x_ld_cs_u16(
    const unsigned short* ptr) {
  unsigned short v;
  asm("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
}

// Exact UE8M0 scale byte -> FP32 (matches mxfp8_dense.cu.inc / MLX bit-for-bit):
//   e == 0      -> 2^-127 (0x00400000u)
//   e == 1..254 -> 2^(e - 127) (e << 23)
//   e == 255    -> quiet NaN (0x7FC00000u)
__device__ __forceinline__ float q35x_decode_ue8m0(unsigned int b) {
  const unsigned int e = b & 0xFFu;
  return __uint_as_float(
      (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (e << 23)));
}

__device__ __forceinline__ float2 q35x_decode_fp8_e4m3x2_unscaled(
    unsigned int pair16) {
  const unsigned int b0 = pair16 & 0xFFu;
  const unsigned int b1 = (pair16 >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 =
      (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 =
      (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 q35x_fast_e4m3x2_to_f2(unsigned short pair16) {
#if Q35X_HAS_HW_BF16_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q35X_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = q35x_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

__device__ __forceinline__ unsigned int q35x_e4m3x2_to_bf16x2(
    unsigned short pair16) {
#if Q35X_HAS_HW_BF16_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return bf2;
#elif Q35X_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const unsigned int*>(&bf);
#else
  const float2 f = q35x_decode_fp8_e4m3x2_unscaled(pair16);
  const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x * 256.0f, f.y * 256.0f);
  return *reinterpret_cast<const unsigned int*>(&bf);
#endif
}

__device__ __forceinline__ void q35x_mxfp8_unpack_w_g32(
    unsigned int r0_u0, unsigned int r0_u1,
    unsigned int r1_u0, unsigned int r1_u1,
    unsigned int a_lo[4], unsigned int a_hi[4]) {
  a_lo[0] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u0 & 0xFFFFu));
  a_lo[1] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u0 & 0xFFFFu));
  a_lo[2] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u0 >> 16));
  a_lo[3] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u0 >> 16));

  a_hi[0] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u1 & 0xFFFFu));
  a_hi[1] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u1 & 0xFFFFu));
  a_hi[2] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u1 >> 16));
  a_hi[3] = q35x_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u1 >> 16));
}

__device__ __forceinline__ float q35x_mxfp8_dot8_f2x4(
    unsigned int u0, unsigned int u1,
    float2 f0, float2 f1, float2 f2, float2 f3) {
  const float2 w0 = q35x_fast_e4m3x2_to_f2(static_cast<unsigned short>(u0 & 0xFFFFu));
  const float2 w1 = q35x_fast_e4m3x2_to_f2(static_cast<unsigned short>(u0 >> 16));
  const float2 w2 = q35x_fast_e4m3x2_to_f2(static_cast<unsigned short>(u1 & 0xFFFFu));
  const float2 w3 = q35x_fast_e4m3x2_to_f2(static_cast<unsigned short>(u1 >> 16));
  float d = fmaf(f0.x, w0.x, f0.y * w0.y);
  d = fmaf(f1.x, w1.x, fmaf(f1.y, w1.y, d));
  d = fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, d));
  d = fmaf(f3.x, w3.x, fmaf(f3.y, w3.y, d));
  return d;
}

__device__ __forceinline__ float q35x_mxfp8_dot16_u4(
    const uint4& wv, const uint4& x0, const uint4& x1) {
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
  float d = q35x_mxfp8_dot8_f2x4(
      wv.x, wv.y,
      __bfloat1622float2(p0[0]), __bfloat1622float2(p0[1]),
      __bfloat1622float2(p0[2]), __bfloat1622float2(p0[3]));
  d += q35x_mxfp8_dot8_f2x4(
      wv.z, wv.w,
      __bfloat1622float2(p1[0]), __bfloat1622float2(p1[1]),
      __bfloat1622float2(p1[2]), __bfloat1622float2(p1[3]));
  return d;
}

__device__ __forceinline__ unsigned int q35x_e2m1_to_bf16(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

__device__ __forceinline__ unsigned int q35x_e2m1x2_to_bf16x2(unsigned int byte8) {
  return q35x_e2m1_to_bf16(byte8 & 0xFu) |
      (q35x_e2m1_to_bf16((byte8 >> 4) & 0xFu) << 16);
}

__device__ __forceinline__ unsigned int q35x_fast_e2m1x2_to_bf16x2(
    unsigned int byte8) {
#if Q35X_HAS_HW_BF16_CVT
  unsigned int out;
  unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#else
  return q35x_e2m1x2_to_bf16x2(byte8);
#endif
}

__device__ __forceinline__ float2 q35x_fast_e2m1x2_to_f2(unsigned int byte8) {
  const unsigned int bf2 = q35x_fast_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
}

__device__ __forceinline__ float q35x_nvfp4_dot_u32_f2x4(
    unsigned int w32, float2 f0, float2 f1, float2 f2, float2 f3) {
  const float2 w0 = q35x_fast_e2m1x2_to_f2(w32 & 0xFFu);
  const float2 w1 = q35x_fast_e2m1x2_to_f2((w32 >> 8) & 0xFFu);
  const float2 w2 = q35x_fast_e2m1x2_to_f2((w32 >> 16) & 0xFFu);
  const float2 w3 = q35x_fast_e2m1x2_to_f2(w32 >> 24);
  float d = fmaf(f0.x, w0.x, f0.y * w0.y);
  d = fmaf(f1.x, w1.x, fmaf(f1.y, w1.y, d));
  d = fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, d));
  d = fmaf(f3.x, w3.x, fmaf(f3.y, w3.y, d));
  return d;
}

__device__ __forceinline__ float q35x_nvfp4_dot_u32_bf16x8(
    unsigned int w32, const uint4& xv) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  return q35x_nvfp4_dot_u32_f2x4(
      w32,
      __bfloat1622float2(xp[0]), __bfloat1622float2(xp[1]),
      __bfloat1622float2(xp[2]), __bfloat1622float2(xp[3]));
}

__device__ __forceinline__ float q35x_bf16_dot8_f2x4(
    const uint4& wv, float2 f0, float2 f1, float2 f2, float2 f3) {
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const float2 w0 = __bfloat1622float2(wp[0]);
  const float2 w1 = __bfloat1622float2(wp[1]);
  const float2 w2 = __bfloat1622float2(wp[2]);
  const float2 w3 = __bfloat1622float2(wp[3]);
  float d = fmaf(f0.x, w0.x, f0.y * w0.y);
  d = fmaf(f1.x, w1.x, fmaf(f1.y, w1.y, d));
  d = fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, d));
  d = fmaf(f3.x, w3.x, fmaf(f3.y, w3.y, d));
  return d;
}

__device__ __forceinline__ float q35x_bf16_dot8_u4(
    const uint4& wv, const uint4& xv) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  return q35x_bf16_dot8_f2x4(
      wv,
      __bfloat1622float2(xp[0]), __bfloat1622float2(xp[1]),
      __bfloat1622float2(xp[2]), __bfloat1622float2(xp[3]));
}

__device__ __forceinline__ void q35x_mma_fp4(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
#if Q35X_HAS_HW_MMA_FP4
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sa; (void)sb;
  __trap();
#endif
}
)cuda"
R"cuda(
// ============================================================================
// 1A. M == 1 MXFP8 Decode: Fused Gate+Up+SwiGLU (2 rows/warp, 2 warps = 4 rows/CTA)
//     Grid: dim3(I / 4, top_k, 1), Block: dim3(32, 2, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 10) void q35x_m1_gate_up_swiglu_mxfp8(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int E) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int k = static_cast<int>(blockIdx.y);
  const int r0 = static_cast<int>(blockIdx.x) * 4 + warp * 2;
  if (r0 >= I) return;

  const int e = __ldg(expert_ids + k);
  if (static_cast<unsigned int>(e) >= static_cast<unsigned int>(E)) {
    if (lane == 0) {
      *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
          __floats2bfloat162_rn(0.0f, 0.0f);
    }
    return;
  }

  const int h_u4 = H >> 4;   // 16 E4M3 weights = 1 uint4
  const int h_grp = H >> 5;  // 1 UE8M0 scale per 32 elements
  const size_t row0 = static_cast<size_t>(e) * I + r0;

  const uint4* wg0 = reinterpret_cast<const uint4*>(wg) + row0 * h_u4;
  const uint4* wu0 = reinterpret_cast<const uint4*>(wu) + row0 * h_u4;
  const unsigned char* sg0 = sg + row0 * h_grp;
  const unsigned char* su0 = su + row0 * h_grp;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  float acc_g0 = 0.0f, acc_g1 = 0.0f;
  float acc_u0 = 0.0f, acc_u1 = 0.0f;

#pragma unroll 1
  for (int u = lane; u < h_u4; u += 32) {
    const uint4 vg0 = ptx_ld_cs_u4(wg0 + u);
    const uint4 vg1 = ptx_ld_cs_u4(wg0 + h_u4 + u);
    const uint4 vu0 = ptx_ld_cs_u4(wu0 + u);
    const uint4 vu1 = ptx_ld_cs_u4(wu0 + h_u4 + u);
    const int grp = u >> 1;
    const float fg0 = q35x_decode_ue8m0(__ldg(sg0 + grp));
    const float fg1 = q35x_decode_ue8m0(__ldg(sg0 + h_grp + grp));
    const float fu0 = q35x_decode_ue8m0(__ldg(su0 + grp));
    const float fu1 = q35x_decode_ue8m0(__ldg(su0 + h_grp + grp));

    float dg0, dg1, du0, du1;
    {
      const uint4 x0 = __ldg(x_u4 + u * 2 + 0);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x0);
      const float2 f0 = __bfloat1622float2(xp[0]);
      const float2 f1 = __bfloat1622float2(xp[1]);
      const float2 f2 = __bfloat1622float2(xp[2]);
      const float2 f3 = __bfloat1622float2(xp[3]);
      dg0 = q35x_mxfp8_dot8_f2x4(vg0.x, vg0.y, f0, f1, f2, f3);
      dg1 = q35x_mxfp8_dot8_f2x4(vg1.x, vg1.y, f0, f1, f2, f3);
      du0 = q35x_mxfp8_dot8_f2x4(vu0.x, vu0.y, f0, f1, f2, f3);
      du1 = q35x_mxfp8_dot8_f2x4(vu1.x, vu1.y, f0, f1, f2, f3);
    }
    {
      const uint4 x1 = __ldg(x_u4 + u * 2 + 1);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x1);
      const float2 f0 = __bfloat1622float2(xp[0]);
      const float2 f1 = __bfloat1622float2(xp[1]);
      const float2 f2 = __bfloat1622float2(xp[2]);
      const float2 f3 = __bfloat1622float2(xp[3]);
      dg0 += q35x_mxfp8_dot8_f2x4(vg0.z, vg0.w, f0, f1, f2, f3);
      dg1 += q35x_mxfp8_dot8_f2x4(vg1.z, vg1.w, f0, f1, f2, f3);
      du0 += q35x_mxfp8_dot8_f2x4(vu0.z, vu0.w, f0, f1, f2, f3);
      du1 += q35x_mxfp8_dot8_f2x4(vu1.z, vu1.w, f0, f1, f2, f3);
    }
    acc_g0 = fmaf(fg0, dg0, acc_g0);
    acc_g1 = fmaf(fg1, dg1, acc_g1);
    acc_u0 = fmaf(fu0, du0, acc_u0);
    acc_u1 = fmaf(fu1, du1, acc_u1);
  }

  acc_g0 = q35x_warp_sum(acc_g0);
  acc_g1 = q35x_warp_sum(acc_g1);
  acc_u0 = q35x_warp_sum(acc_u0);
  acc_u1 = q35x_warp_sum(acc_u1);
  if (lane == 0) {
    *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
        __floats2bfloat162_rn(
            q35x_silu(acc_g0) * acc_u0, q35x_silu(acc_g1) * acc_u1);
  }
}

// ============================================================================
// 1B. M == 1 MXFP8 Decode: Fused Down + Weighted Combine + Shared Gate
//     8 warps = 8 output rows/CTA, 32 lanes/row (512B coalesced burst @ I=512),
//     hoisted single warp reduction across all top_k experts!
//     Grid: dim3(H / 8, 1, 1), Block: dim3(32, 8, 1).
// ============================================================================
template <bool SHARED_LOGITS_BF16>
__global__ __launch_bounds__(256, 4) void q35x_m1_down_combine_mxfp8(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int H, int I, int top_k, int E) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int base_row = static_cast<int>(blockIdx.x) * 8;
  const int row = base_row + warp;
  if (base_row >= H) return;

  __shared__ int s_exp[16];
  __shared__ float s_w[16];
  __shared__ float s_sg;
  __shared__ float s_tot[8];

  if (tid < top_k) {
    s_exp[tid] = __ldg(expert_ids + tid);
    s_w[tid] = __ldg(expert_weights + tid);
  }
  if (tid == 0) {
    float sl;
    if constexpr (SHARED_LOGITS_BF16) {
      sl = __bfloat162float(
          __ldg(reinterpret_cast<const nv_bfloat16*>(shared_logits)));
    } else {
      sl = __ldg(reinterpret_cast<const float*>(shared_logits));
    }
    s_sg = q35x_sigmoid(sl);
  }
  __syncthreads();

  const int i_u4 = I >> 4;
  const int i_grp = I >> 5;
  const int i_mid_u4 = I >> 3;
  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd);
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid);

  float sum_lane = 0.0f;
  if (row < H) {
#pragma unroll 1
    for (int s = 0; s < top_k; ++s) {
      const int expert = s_exp[s];
      if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) {
        continue;
      }
      const float ew = s_w[s];
      const size_t r_idx = static_cast<size_t>(expert) * H + row;
      const uint4* dw = wd_u4 + r_idx * i_u4;
      const unsigned char* ds = sd + r_idx * i_grp;
      const uint4* m_p = mid_u4 + static_cast<size_t>(s) * i_mid_u4;

      for (int u = lane; u < i_u4; u += 32) {
        const uint4 wv = ptx_ld_cs_u4(dw + u);
        const float sc = q35x_decode_ue8m0(__ldg(ds + (u >> 1)));
        const uint4 m0 = __ldg(m_p + u * 2 + 0);
        const uint4 m1 = __ldg(m_p + u * 2 + 1);
        sum_lane = fmaf(ew * sc, q35x_mxfp8_dot16_u4(wv, m0, m1), sum_lane);
      }
    }
  }

  const float tot = q35x_warp_sum(sum_lane);
  if (lane == 0) s_tot[warp] = tot;
  __syncthreads();

  if (tid == 0) {
    const float sg = s_sg;
    const uint4 sraw = reinterpret_cast<const uint4*>(shared_out)[blockIdx.x];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sp[k]);
      op[k] = __floats2bfloat162_rn(
          fmaf(f.x, sg, s_tot[2 * k]),
          fmaf(f.y, sg, s_tot[2 * k + 1]));
    }
    reinterpret_cast<uint4*>(out)[blockIdx.x] = ov;
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2A. M == 1 Dense BF16 Decode: Fused Gate+Up+SwiGLU (2 rows/warp, 2 warps/CTA)
//     Grid: dim3(I / 4, top_k, 1), Block: dim3(32, 2, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 10) void q35x_m1_gate_up_swiglu_bf16(
    const nv_bfloat16* __restrict__ wg,
    const float* __restrict__ g_outer,
    const nv_bfloat16* __restrict__ wu,
    const float* __restrict__ u_outer,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int E, int g_outer_len, int u_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int k = static_cast<int>(blockIdx.y);
  const int r0 = static_cast<int>(blockIdx.x) * 4 + warp * 2;
  if (r0 >= I) return;

  const int e = __ldg(expert_ids + k);
  if (static_cast<unsigned int>(e) >= static_cast<unsigned int>(E)) {
    if (lane == 0) {
      *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
          __floats2bfloat162_rn(0.0f, 0.0f);
    }
    return;
  }

  const int h_u4 = H >> 3;  // 8 BF16 weights = 1 uint4
  const size_t row0 = static_cast<size_t>(e) * I + r0;
  const uint4* wg0 = reinterpret_cast<const uint4*>(wg) + row0 * h_u4;
  const uint4* wu0 = reinterpret_cast<const uint4*>(wu) + row0 * h_u4;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  float acc_g0 = 0.0f, acc_g1 = 0.0f;
  float acc_u0 = 0.0f, acc_u1 = 0.0f;

#pragma unroll 1
  for (int u = lane; u < h_u4; u += 32) {
    const uint4 vg0 = ptx_ld_cs_u4(wg0 + u);
    const uint4 vg1 = ptx_ld_cs_u4(wg0 + h_u4 + u);
    const uint4 vu0 = ptx_ld_cs_u4(wu0 + u);
    const uint4 vu1 = ptx_ld_cs_u4(wu0 + h_u4 + u);
    const uint4 xv = __ldg(x_u4 + u);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const float2 f0 = __bfloat1622float2(xp[0]);
    const float2 f1 = __bfloat1622float2(xp[1]);
    const float2 f2 = __bfloat1622float2(xp[2]);
    const float2 f3 = __bfloat1622float2(xp[3]);
    acc_g0 += q35x_bf16_dot8_f2x4(vg0, f0, f1, f2, f3);
    acc_g1 += q35x_bf16_dot8_f2x4(vg1, f0, f1, f2, f3);
    acc_u0 += q35x_bf16_dot8_f2x4(vu0, f0, f1, f2, f3);
    acc_u1 += q35x_bf16_dot8_f2x4(vu1, f0, f1, f2, f3);
  }

  acc_g0 = q35x_warp_sum(acc_g0);
  acc_g1 = q35x_warp_sum(acc_g1);
  acc_u0 = q35x_warp_sum(acc_u0);
  acc_u1 = q35x_warp_sum(acc_u1);
  if (lane == 0) {
    const float go = q35x_load_outer(g_outer, g_outer_len, e);
    const float uo = q35x_load_outer(u_outer, u_outer_len, e);
    *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
        __floats2bfloat162_rn(
            q35x_silu(acc_g0 * go) * (acc_u0 * uo),
            q35x_silu(acc_g1 * go) * (acc_u1 * uo));
  }
}

// ============================================================================
// 2B. M == 1 Dense BF16 Decode: Fused Down + Weighted Combine + Shared Gate
//     8 warps = 8 output rows/CTA, 32 lanes/row, hoisted single warp reduction!
//     Grid: dim3(H / 8, 1, 1), Block: dim3(32, 8, 1).
// ============================================================================
template <bool SHARED_LOGITS_BF16>
__global__ __launch_bounds__(256, 4) void q35x_m1_down_combine_bf16(
    const nv_bfloat16* __restrict__ wd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int H, int I, int top_k, int E, int d_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int base_row = static_cast<int>(blockIdx.x) * 8;
  const int row = base_row + warp;
  if (base_row >= H) return;

  __shared__ int s_exp[16];
  __shared__ float s_w[16];
  __shared__ float s_sg;
  __shared__ float s_tot[8];

  if (tid < top_k) {
    const int e = __ldg(expert_ids + tid);
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      s_exp[tid] = e;
      s_w[tid] = __ldg(expert_weights + tid) *
          q35x_load_outer(d_outer, d_outer_len, e);
    } else {
      s_exp[tid] = -1;
      s_w[tid] = 0.0f;
    }
  }
  if (tid == 0) {
    float sl;
    if constexpr (SHARED_LOGITS_BF16) {
      sl = __bfloat162float(
          __ldg(reinterpret_cast<const nv_bfloat16*>(shared_logits)));
    } else {
      sl = __ldg(reinterpret_cast<const float*>(shared_logits));
    }
    s_sg = q35x_sigmoid(sl);
  }
  __syncthreads();

  const int i_u4 = I >> 3;
  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd);
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid);

  float sum_lane = 0.0f;
  if (row < H) {
#pragma unroll 1
    for (int s = 0; s < top_k; ++s) {
      const int expert = s_exp[s];
      if (expert < 0) continue;
      const float ew = s_w[s];
      const uint4* dw = wd_u4 + (static_cast<size_t>(expert) * H + row) * i_u4;
      const uint4* m_p = mid_u4 + static_cast<size_t>(s) * i_u4;

      float e_acc = 0.0f;
      for (int u = lane; u < i_u4; u += 32) {
        e_acc += q35x_bf16_dot8_u4(ptx_ld_cs_u4(dw + u), __ldg(m_p + u));
      }
      sum_lane = fmaf(ew, e_acc, sum_lane);
    }
  }

  const float tot = q35x_warp_sum(sum_lane);
  if (lane == 0) s_tot[warp] = tot;
  __syncthreads();

  if (tid == 0) {
    const float sg = s_sg;
    const uint4 sraw = reinterpret_cast<const uint4*>(shared_out)[blockIdx.x];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sp[k]);
      op[k] = __floats2bfloat162_rn(
          fmaf(f.x, sg, s_tot[2 * k]),
          fmaf(f.y, sg, s_tot[2 * k + 1]));
    }
    reinterpret_cast<uint4*>(out)[blockIdx.x] = ov;
  }
}

)cuda"
R"cuda(
// ============================================================================
// 2C. M == 1 NVFP4 Fast Decode (2 rows/warp, 2x x reuse, 16-lane/row down!)
//     Eliminates 50% idle lanes at I=512 and hoists reduction across top_k!
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 12) void q35x_m1_gate_up_swiglu_nvfp4(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int E, int g_outer_len, int u_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int k = static_cast<int>(blockIdx.y);
  const int r0 = static_cast<int>(blockIdx.x) * 4 + warp * 2;
  if (r0 >= I) return;

  const int e = __ldg(expert_ids + k);
  if (static_cast<unsigned int>(e) >= static_cast<unsigned int>(E)) {
    if (lane == 0) {
      *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
          __floats2bfloat162_rn(0.0f, 0.0f);
    }
    return;
  }

  const int h_u4 = H >> 5;
  const size_t row0 = static_cast<size_t>(e) * I + r0;
  const uint4* wg0 = reinterpret_cast<const uint4*>(wg) + row0 * h_u4;
  const uint4* wu0 = reinterpret_cast<const uint4*>(wu) + row0 * h_u4;
  const unsigned short* sg0 =
      reinterpret_cast<const unsigned short*>(sg) + row0 * h_u4;
  const unsigned short* su0 =
      reinterpret_cast<const unsigned short*>(su) + row0 * h_u4;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  float acc_g0 = 0.0f, acc_g1 = 0.0f;
  float acc_u0 = 0.0f, acc_u1 = 0.0f;

#pragma unroll 1
  for (int u = lane; u < h_u4; u += 32) {
    const uint4 vg0 = ptx_ld_cs_u4(wg0 + u);
    const uint4 vg1 = ptx_ld_cs_u4(wg0 + h_u4 + u);
    const uint4 vu0 = ptx_ld_cs_u4(wu0 + u);
    const uint4 vu1 = ptx_ld_cs_u4(wu0 + h_u4 + u);
    const float2 fg0 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(sg0 + u));
    const float2 fg1 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(sg0 + h_u4 + u));
    const float2 fu0 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(su0 + u));
    const float2 fu1 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(su0 + h_u4 + u));

    float dg0, dg1, du0, du1;
    {
      const uint4 x0 = __ldg(x_u4 + u * 4 + 0);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x0);
      const float2 f0 = __bfloat1622float2(xp[0]);
      const float2 f1 = __bfloat1622float2(xp[1]);
      const float2 f2 = __bfloat1622float2(xp[2]);
      const float2 f3 = __bfloat1622float2(xp[3]);
      dg0 = q35x_nvfp4_dot_u32_f2x4(vg0.x, f0, f1, f2, f3);
      dg1 = q35x_nvfp4_dot_u32_f2x4(vg1.x, f0, f1, f2, f3);
      du0 = q35x_nvfp4_dot_u32_f2x4(vu0.x, f0, f1, f2, f3);
      du1 = q35x_nvfp4_dot_u32_f2x4(vu1.x, f0, f1, f2, f3);
    }
    {
      const uint4 x1 = __ldg(x_u4 + u * 4 + 1);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x1);
      const float2 f0 = __bfloat1622float2(xp[0]);
      const float2 f1 = __bfloat1622float2(xp[1]);
      const float2 f2 = __bfloat1622float2(xp[2]);
      const float2 f3 = __bfloat1622float2(xp[3]);
      dg0 += q35x_nvfp4_dot_u32_f2x4(vg0.y, f0, f1, f2, f3);
      dg1 += q35x_nvfp4_dot_u32_f2x4(vg1.y, f0, f1, f2, f3);
      du0 += q35x_nvfp4_dot_u32_f2x4(vu0.y, f0, f1, f2, f3);
      du1 += q35x_nvfp4_dot_u32_f2x4(vu1.y, f0, f1, f2, f3);
    }
    acc_g0 = fmaf(fg0.x, dg0, acc_g0);
    acc_g1 = fmaf(fg1.x, dg1, acc_g1);
    acc_u0 = fmaf(fu0.x, du0, acc_u0);
    acc_u1 = fmaf(fu1.x, du1, acc_u1);

    {
      const uint4 x2 = __ldg(x_u4 + u * 4 + 2);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x2);
      const float2 f0 = __bfloat1622float2(xp[0]);
      const float2 f1 = __bfloat1622float2(xp[1]);
      const float2 f2 = __bfloat1622float2(xp[2]);
      const float2 f3 = __bfloat1622float2(xp[3]);
      dg0 = q35x_nvfp4_dot_u32_f2x4(vg0.z, f0, f1, f2, f3);
      dg1 = q35x_nvfp4_dot_u32_f2x4(vg1.z, f0, f1, f2, f3);
      du0 = q35x_nvfp4_dot_u32_f2x4(vu0.z, f0, f1, f2, f3);
      du1 = q35x_nvfp4_dot_u32_f2x4(vu1.z, f0, f1, f2, f3);
    }
    {
      const uint4 x3 = __ldg(x_u4 + u * 4 + 3);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x3);
      const float2 f0 = __bfloat1622float2(xp[0]);
      const float2 f1 = __bfloat1622float2(xp[1]);
      const float2 f2 = __bfloat1622float2(xp[2]);
      const float2 f3 = __bfloat1622float2(xp[3]);
      dg0 += q35x_nvfp4_dot_u32_f2x4(vg0.w, f0, f1, f2, f3);
      dg1 += q35x_nvfp4_dot_u32_f2x4(vg1.w, f0, f1, f2, f3);
      du0 += q35x_nvfp4_dot_u32_f2x4(vu0.w, f0, f1, f2, f3);
      du1 += q35x_nvfp4_dot_u32_f2x4(vu1.w, f0, f1, f2, f3);
    }
    acc_g0 = fmaf(fg0.y, dg0, acc_g0);
    acc_g1 = fmaf(fg1.y, dg1, acc_g1);
    acc_u0 = fmaf(fu0.y, du0, acc_u0);
    acc_u1 = fmaf(fu1.y, du1, acc_u1);
  }

  acc_g0 = q35x_warp_sum(acc_g0);
  acc_g1 = q35x_warp_sum(acc_g1);
  acc_u0 = q35x_warp_sum(acc_u0);
  acc_u1 = q35x_warp_sum(acc_u1);
  if (lane == 0) {
    const float go = q35x_load_outer(g_outer, g_outer_len, e);
    const float uo = q35x_load_outer(u_outer, u_outer_len, e);
    *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
        __floats2bfloat162_rn(
            q35x_silu(acc_g0 * go) * (acc_u0 * uo),
            q35x_silu(acc_g1 * go) * (acc_u1 * uo));
  }
}

template <bool SHARED_LOGITS_BF16>
__global__ __launch_bounds__(128, 8) void q35x_m1_down_combine_nvfp4(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int H, int I, int top_k, int E, int d_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int sub = lane >> 4;
  const int hlane = lane & 15;
  const int row_local = warp * 2 + sub;
  const int h = static_cast<int>(blockIdx.x) * 8 + row_local;
  if (h >= H) return;

  __shared__ alignas(16) nv_bfloat16 s_out[8];
  __shared__ int s_eid[16];
  __shared__ float s_ew[17];

  if (tid < top_k) {
    const int e = __ldg(expert_ids + tid);
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      s_eid[tid] = e;
      s_ew[tid] = __ldg(expert_weights + tid) *
          q35x_load_outer(d_outer, d_outer_len, e);
    } else {
      s_eid[tid] = -1;
      s_ew[tid] = 0.0f;
    }
  }
  if (tid == 0) {
    float sl;
    if constexpr (SHARED_LOGITS_BF16) {
      sl = __bfloat162float(
          __ldg(reinterpret_cast<const nv_bfloat16*>(shared_logits)));
    } else {
      sl = __ldg(reinterpret_cast<const float*>(shared_logits));
    }
    s_ew[16] = q35x_sigmoid(sl);
  }
  __syncthreads();

  const int i_u4 = I >> 5;
  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd);
  const unsigned short* sd_u16 = reinterpret_cast<const unsigned short*>(sd);
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid);

  float sum_h = 0.0f;
  if (i_u4 == 16) {
    const int e0 = s_eid[0];
    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    unsigned short sc_cur = 0;
    if (e0 >= 0) {
      const size_t r0 = static_cast<size_t>(e0) * H + h;
      w_cur = ptx_ld_cs_u4(wd_u4 + r0 * 16 + hlane);
      sc_cur = q35x_ld_cs_u16(sd_u16 + r0 * 16 + hlane);
    }
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
      uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
      unsigned short sc_nxt = 0;
      if (k + 1 < top_k && s_eid[k + 1] >= 0) {
        const size_t rn = static_cast<size_t>(s_eid[k + 1]) * H + h;
        w_nxt = ptx_ld_cs_u4(wd_u4 + rn * 16 + hlane);
        sc_nxt = q35x_ld_cs_u16(sd_u16 + rn * 16 + hlane);
      }
      if (s_eid[k] >= 0) {
        const uint4* m_row = mid_u4 + static_cast<size_t>(k) * 64 + hlane * 4;
        const float2 sc = q35x_fast_e4m3x2_to_f2(sc_cur);
        const float ew = s_ew[k];
        const float d0 = q35x_nvfp4_dot_u32_bf16x8(w_cur.x, __ldg(m_row + 0)) +
            q35x_nvfp4_dot_u32_bf16x8(w_cur.y, __ldg(m_row + 1));
        const float d1 = q35x_nvfp4_dot_u32_bf16x8(w_cur.z, __ldg(m_row + 2)) +
            q35x_nvfp4_dot_u32_bf16x8(w_cur.w, __ldg(m_row + 3));
        sum_h = fmaf(ew * sc.x, d0, fmaf(ew * sc.y, d1, sum_h));
      }
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  } else {
    const int i_mid_u4 = I >> 3;
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
      const int e = s_eid[k];
      if (e < 0) continue;
      const float ew = s_ew[k];
      const size_t row = static_cast<size_t>(e) * H + h;
      const uint4* w_row = wd_u4 + row * i_u4;
      const unsigned short* s_row = sd_u16 + row * i_u4;
      const uint4* m_row = mid_u4 + static_cast<size_t>(k) * i_mid_u4;
      for (int u = hlane; u < i_u4; u += 16) {
        const uint4 wv = ptx_ld_cs_u4(w_row + u);
        const float2 sc = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(s_row + u));
        const float d0 = q35x_nvfp4_dot_u32_bf16x8(wv.x, __ldg(m_row + u * 4 + 0)) +
            q35x_nvfp4_dot_u32_bf16x8(wv.y, __ldg(m_row + u * 4 + 1));
        const float d1 = q35x_nvfp4_dot_u32_bf16x8(wv.z, __ldg(m_row + u * 4 + 2)) +
            q35x_nvfp4_dot_u32_bf16x8(wv.w, __ldg(m_row + u * 4 + 3));
        sum_h = fmaf(ew * sc.x, d0, fmaf(ew * sc.y, d1, sum_h));
      }
    }
  }

  sum_h = q35x_halfwarp_sum(sum_h);
  if (hlane == 0) {
    sum_h = fmaf(__bfloat162float(shared_out[h]), s_ew[16], sum_h);
    s_out[row_local] = __float2bfloat16_rn(sum_h);
  }
  __syncthreads();
  if (tid == 0) {
    reinterpret_cast<uint4*>(out)[blockIdx.x] =
        *reinterpret_cast<const uint4*>(s_out);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3A. Few-Row (M = 2..32) Grouped MXFP8 Gate+Up+SwiGLU (Persistent 1D BN=64 BK=64)
//     cnt <= 2: zero-SMEM streaming fast path (1x DRAM weight read across tokens!)
//     cnt >= 3: 2-stage cp.async.cg/ca + BF16 TC MMA (m16n8k16)
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
__device__ __forceinline__ void q35x_few_gu_mxfp8_c12(
    const uint4* x_u4, const int* pair_tokens, const int* pair_indices,
    int beg, bool has1,
    const uint4* wg_u4, const unsigned char* sg,
    const uint4* wu_u4, const unsigned char* su,
    nv_bfloat16* mid, size_t exp_row_w, int row_base,
    int h_w_u4, int h_grp, int h_x_u4, int I, int lane) {
  const int tok0 = __ldg(pair_tokens + beg);
  const int pair0 = __ldg(pair_indices + beg);
  const int tok1 = has1 ? __ldg(pair_tokens + beg + 1) : tok0;
  const int pair1 = has1 ? __ldg(pair_indices + beg + 1) : pair0;
  const uint4* x0_u4 = x_u4 + static_cast<size_t>(tok0) * h_x_u4;
  const uint4* x1_u4 = x_u4 + static_cast<size_t>(tok1) * h_x_u4;
  __nv_bfloat162 out0 = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 out1 = __floats2bfloat162_rn(0.0f, 0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const size_t r = exp_row_w + iter * 2;
    const uint4* wg0 = wg_u4 + r * h_w_u4;
    const uint4* wu0 = wu_u4 + r * h_w_u4;
    const unsigned char* sg0 = sg + r * h_grp;
    const unsigned char* su0 = su + r * h_grp;
    float ag0_0 = 0.0f, ag1_0 = 0.0f, au0_0 = 0.0f, au1_0 = 0.0f;
    float ag0_1 = 0.0f, ag1_1 = 0.0f, au0_1 = 0.0f, au1_1 = 0.0f;

#pragma unroll 1
    for (int u = lane; u < h_w_u4; u += 32) {
      const uint4 vg0 = ptx_ld_cs_u4(wg0 + u);
      const uint4 vg1 = ptx_ld_cs_u4(wg0 + h_w_u4 + u);
      const uint4 vu0 = ptx_ld_cs_u4(wu0 + u);
      const uint4 vu1 = ptx_ld_cs_u4(wu0 + h_w_u4 + u);
      const int grp = u >> 1;
      const float fg0 = q35x_decode_ue8m0(__ldg(sg0 + grp));
      const float fg1 = q35x_decode_ue8m0(__ldg(sg0 + h_grp + grp));
      const float fu0 = q35x_decode_ue8m0(__ldg(su0 + grp));
      const float fu1 = q35x_decode_ue8m0(__ldg(su0 + h_grp + grp));

      const uint4 xa0 = __ldg(x0_u4 + u * 2 + 0);
      const uint4 xa1 = __ldg(x0_u4 + u * 2 + 1);
      ag0_0 = fmaf(fg0, q35x_mxfp8_dot16_u4(vg0, xa0, xa1), ag0_0);
      ag1_0 = fmaf(fg1, q35x_mxfp8_dot16_u4(vg1, xa0, xa1), ag1_0);
      au0_0 = fmaf(fu0, q35x_mxfp8_dot16_u4(vu0, xa0, xa1), au0_0);
      au1_0 = fmaf(fu1, q35x_mxfp8_dot16_u4(vu1, xa0, xa1), au1_0);
      if (has1) {
        const uint4 xb0 = __ldg(x1_u4 + u * 2 + 0);
        const uint4 xb1 = __ldg(x1_u4 + u * 2 + 1);
        ag0_1 = fmaf(fg0, q35x_mxfp8_dot16_u4(vg0, xb0, xb1), ag0_1);
        ag1_1 = fmaf(fg1, q35x_mxfp8_dot16_u4(vg1, xb0, xb1), ag1_1);
        au0_1 = fmaf(fu0, q35x_mxfp8_dot16_u4(vu0, xb0, xb1), au0_1);
        au1_1 = fmaf(fu1, q35x_mxfp8_dot16_u4(vu1, xb0, xb1), au1_1);
      }
    }

    ag0_0 = q35x_warp_sum(ag0_0); ag1_0 = q35x_warp_sum(ag1_0);
    au0_0 = q35x_warp_sum(au0_0); au1_0 = q35x_warp_sum(au1_0);
    if (has1) {
      ag0_1 = q35x_warp_sum(ag0_1); ag1_1 = q35x_warp_sum(ag1_1);
      au0_1 = q35x_warp_sum(au0_1); au1_1 = q35x_warp_sum(au1_1);
    }
    if (lane == iter) {
      out0 = __floats2bfloat162_rn(
          q35x_silu(ag0_0) * au0_0, q35x_silu(ag1_0) * au1_0);
      if (has1) {
        out1 = __floats2bfloat162_rn(
            q35x_silu(ag0_1) * au0_1, q35x_silu(ag1_1) * au1_1);
      }
    }
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        mid + static_cast<size_t>(pair0) * I + row_base)[lane] = out0;
    if (has1) {
      reinterpret_cast<__nv_bfloat162*>(
          mid + static_cast<size_t>(pair1) * I + row_base)[lane] = out1;
    }
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 4) void q35x_few_grouped_gate_up_mxfp8(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ pair_tokens,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ mid,
    int I, int H) {
  const int U = __ldg(num_unique);
  const int n_blocks = I >> 6;
  const int total_work = U * n_blocks;
  if (total_work <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = r0 & 2;
  const int sw1 = r1 & 2;
  const int half_u2 = t & 1;

  const int n_steps = H >> 6;
  const int h_w_u4 = H >> 4;
  const int h_grp = H >> 5;
  const int h_x_u4 = H >> 3;
  const uint4* wg_u4_all = reinterpret_cast<const uint4*>(wg);
  const uint4* wu_u4_all = reinterpret_cast<const uint4*>(wu);
  const unsigned short* sg_u16_all = reinterpret_cast<const unsigned short*>(sg);
  const unsigned short* su_u16_all = reinterpret_cast<const unsigned short*>(su);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  __shared__ int s_tok[16];
  __shared__ int s_pair[16];
  union SharedFewGuMx {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][16][8];
      alignas(16) unsigned short sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewGuMx sh;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * I + base_row;

    if (cnt <= 2) {
      q35x_few_gu_mxfp8_c12(
          x_u4, pair_tokens, pair_indices, beg, cnt == 2,
          wg_u4_all, sg, wu_u4_all, su,
          mid, exp_row0 + warp * 16, base_row + warp * 16,
          h_w_u4, h_grp, h_x_u4, I, lane);
      continue;
    }

    const uint4* wg_u4 = wg_u4_all + exp_row0 * h_w_u4;
    const uint4* wu_u4 = wu_u4_all + exp_row0 * h_w_u4;
    const unsigned short* sg_u16 = sg_u16_all + exp_row0 * n_steps;
    const unsigned short* su_u16 = su_u16_all + exp_row0 * n_steps;

    auto load_w = [&](int wst, const uint4* wb, const unsigned short* sb, int step) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = i * 128 + tid;
        const int r = idx >> 2;
        const int c = idx & 3;
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][r][c ^ (r & 2)],
            wb + static_cast<size_t>(r) * h_w_u4 + step * 4 + c);
      }
      if (tid < 64) {
        sh.pipe.sc[wst][tid] = __ldg(sb + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      const int n_slices = (cur_cnt + 7) >> 3;
      const int load_x_rows = n_slices * 8;

      if (tid < cur_cnt) {
        s_tok[tid] = __ldg(pair_tokens + beg + c_off + tid);
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_x = [&](int xst, int step) {
        const int total_x = load_x_rows * 8;
        for (int idx = tid; idx < total_x; idx += 128) {
          const int r = idx >> 3;
          const int c = idx & 7;
          uint4* dst = &sh.pipe.x[xst][r][c ^ ((r & 1) << 2)];
          if (r < cur_cnt) {
            ptx_cp_async16_ca(
                dst, x_u4 + static_cast<size_t>(s_tok[r]) * h_x_u4 + step * 8 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      };

      load_w(0, wg_u4, sg_u16, 0);
      load_x(0, 0);
      ptx_cp_commit();
      ptx_cp_wait<0>();
      __syncthreads();

      float g_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      float u_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

      auto compute_mat = [&](int wst, int xst, float tot[2][4]) {
        const unsigned short sc_p0 = sh.pipe.sc[wst][r0];
        const unsigned short sc_p1 = sh.pipe.sc[wst][r1];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const int wc = grp * 2 + (t >> 1);
          const uint2 w0 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[wst][r0][wc ^ sw0])[half_u2];
          const uint2 w1 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[wst][r1][wc ^ sw1])[half_u2];
          unsigned int a_lo[4], a_hi[4];
          q35x_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
          const float sc0 = q35x_decode_ue8m0(grp == 0 ? (sc_p0 & 0xFFu) : (sc_p0 >> 8));
          const float sc1 = q35x_decode_ue8m0(grp == 0 ? (sc_p1 & 0xFFu) : (sc_p1 >> 8));
          const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
          for (int ms = 0; ms < 2; ++ms) {
            if (ms < n_slices) {
              const uint4 xv = sh.pipe.x[xst][ms * 8 + g][x_col];
              float d0, d1, d2, d3;
              ptx_mma_m16n8k16_bf16_z(
                  d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
              ptx_mma_m16n8k16_bf16(
                  d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
              tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
              tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
              tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
              tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
            }
          }
        }
      };

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur_x = step & 1;
        const int nxt_x = cur_x ^ 1;
        const bool has_nxt = (step + 1 < n_steps);
        load_w(1, wu_u4, su_u16, step);
        ptx_cp_commit();
        if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }
        compute_mat(0, cur_x, g_tot);
        if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
        __syncthreads();
        if (has_nxt) { load_w(0, wg_u4, sg_u16, step + 1); ptx_cp_commit(); }
        compute_mat(1, cur_x, u_tot);
        if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
      }
      __syncthreads();

      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[0][0]) * u_tot[0][0]);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[0][1]) * u_tot[0][1]);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[0][2]) * u_tot[0][2]);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[0][3]) * u_tot[0][3]);
      if (n_slices > 1) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[1][0]) * u_tot[1][0]);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[1][1]) * u_tot[1][1]);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[1][2]) * u_tot[1][2]);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[1][3]) * u_tot[1][3]);
      }
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid + static_cast<size_t>(p_idx) * I + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3B. Few-Row (M = 2..32) Grouped MXFP8 Down (Persistent 1D BN=64 BK=64)
//     cnt <= 2: zero-SMEM streaming fast path
//     cnt >= 3: 2-stage cp.async.cg/ca + BF16 TC MMA (m16n8k16)
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
__device__ __forceinline__ void q35x_few_dn_mxfp8_c12(
    const uint4* m_u4, const int* pair_indices, int beg, bool has1,
    const uint4* wd_u4, const unsigned char* sd,
    nv_bfloat16* down_out, size_t exp_row_w, int row_base,
    int i_w_u4, int i_grp, int i_m_u4, int H, int lane) {
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = has1 ? __ldg(pair_indices + beg + 1) : pair0;
  const uint4* m0_u4 = m_u4 + static_cast<size_t>(pair0) * i_m_u4;
  const uint4* m1_u4 = m_u4 + static_cast<size_t>(pair1) * i_m_u4;
  __nv_bfloat162 out0 = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 out1 = __floats2bfloat162_rn(0.0f, 0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const size_t r = exp_row_w + iter * 2;
    const uint4* w0 = wd_u4 + r * i_w_u4;
    const unsigned char* s0 = sd + r * i_grp;
    float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;

#pragma unroll 1
    for (int u = lane; u < i_w_u4; u += 32) {
      const uint4 v0 = ptx_ld_cs_u4(w0 + u);
      const uint4 v1 = ptx_ld_cs_u4(w0 + i_w_u4 + u);
      const int grp = u >> 1;
      const float sc0 = q35x_decode_ue8m0(__ldg(s0 + grp));
      const float sc1 = q35x_decode_ue8m0(__ldg(s0 + i_grp + grp));
      const uint4 ma0 = __ldg(m0_u4 + u * 2 + 0);
      const uint4 ma1 = __ldg(m0_u4 + u * 2 + 1);
      a0_0 = fmaf(sc0, q35x_mxfp8_dot16_u4(v0, ma0, ma1), a0_0);
      a1_0 = fmaf(sc1, q35x_mxfp8_dot16_u4(v1, ma0, ma1), a1_0);
      if (has1) {
        const uint4 mb0 = __ldg(m1_u4 + u * 2 + 0);
        const uint4 mb1 = __ldg(m1_u4 + u * 2 + 1);
        a0_1 = fmaf(sc0, q35x_mxfp8_dot16_u4(v0, mb0, mb1), a0_1);
        a1_1 = fmaf(sc1, q35x_mxfp8_dot16_u4(v1, mb0, mb1), a1_1);
      }
    }

    a0_0 = q35x_warp_sum(a0_0); a1_0 = q35x_warp_sum(a1_0);
    if (has1) { a0_1 = q35x_warp_sum(a0_1); a1_1 = q35x_warp_sum(a1_1); }
    if (lane == iter) {
      out0 = __floats2bfloat162_rn(a0_0, a1_0);
      if (has1) out1 = __floats2bfloat162_rn(a0_1, a1_1);
    }
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        down_out + static_cast<size_t>(pair0) * H + row_base)[lane] = out0;
    if (has1) {
      reinterpret_cast<__nv_bfloat162*>(
          down_out + static_cast<size_t>(pair1) * H + row_base)[lane] = out1;
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void q35x_few_grouped_down_mxfp8(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ down_out,
    int H, int I) {
  const int U = __ldg(num_unique);
  const int n_blocks = H >> 6;
  const int total_work = U * n_blocks;
  if (total_work <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = r0 & 2;
  const int sw1 = r1 & 2;
  const int half_u2 = t & 1;

  const int n_steps = I >> 6;
  const int i_w_u4 = I >> 4;
  const int i_grp = I >> 5;
  const int i_m_u4 = I >> 3;
  const uint4* wd_u4_all = reinterpret_cast<const uint4*>(wd);
  const unsigned short* sd_u16_all = reinterpret_cast<const unsigned short*>(sd);
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  __shared__ int s_pair[16];
  union SharedFewDnMx {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][16][8];
      alignas(16) unsigned short sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewDnMx sh;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * H + base_row;

    if (cnt <= 2) {
      q35x_few_dn_mxfp8_c12(
          m_u4, pair_indices, beg, cnt == 2,
          wd_u4_all, sd, down_out, exp_row0 + warp * 16, base_row + warp * 16,
          i_w_u4, i_grp, i_m_u4, H, lane);
      continue;
    }

    const uint4* wd_u4 = wd_u4_all + exp_row0 * i_w_u4;
    const unsigned short* sd_u16 = sd_u16_all + exp_row0 * n_steps;

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      const int n_slices = (cur_cnt + 7) >> 3;
      const int load_x_rows = n_slices * 8;

      if (tid < cur_cnt) {
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_stage = [&](int st, int step) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int idx = i * 128 + tid;
          const int r = idx >> 2;
          const int c = idx & 3;
          ptx_cp_async16_cg(
              &sh.pipe.w[st][r][c ^ (r & 2)],
              wd_u4 + static_cast<size_t>(r) * i_w_u4 + step * 4 + c);
        }
        const int total_x = load_x_rows * 8;
        for (int idx = tid; idx < total_x; idx += 128) {
          const int r = idx >> 3;
          const int c = idx & 7;
          uint4* dst = &sh.pipe.x[st][r][c ^ ((r & 1) << 2)];
          if (r < cur_cnt) {
            ptx_cp_async16_ca(
                dst, m_u4 + static_cast<size_t>(s_pair[r]) * i_m_u4 + step * 8 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        ptx_cp_commit();
        if (tid < 64) {
          sh.pipe.sc[st][tid] = __ldg(sd_u16 + static_cast<size_t>(tid) * n_steps + step);
        }
      };

      load_stage(0, 0);
      float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
          load_stage(nxt, step + 1);
          ptx_cp_wait<1>();
        } else {
          ptx_cp_wait<0>();
        }
        __syncthreads();

        const unsigned short sc_p0 = sh.pipe.sc[cur][r0];
        const unsigned short sc_p1 = sh.pipe.sc[cur][r1];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const int wc = grp * 2 + (t >> 1);
          const uint2 w0 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[cur][r0][wc ^ sw0])[half_u2];
          const uint2 w1 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[cur][r1][wc ^ sw1])[half_u2];
          unsigned int a_lo[4], a_hi[4];
          q35x_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
          const float sc0 = q35x_decode_ue8m0(grp == 0 ? (sc_p0 & 0xFFu) : (sc_p0 >> 8));
          const float sc1 = q35x_decode_ue8m0(grp == 0 ? (sc_p1 & 0xFFu) : (sc_p1 >> 8));
          const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
          for (int ms = 0; ms < 2; ++ms) {
            if (ms < n_slices) {
              const uint4 xv = sh.pipe.x[cur][ms * 8 + g][x_col];
              float d0, d1, d2, d3;
              ptx_mma_m16n8k16_bf16_z(
                  d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
              ptx_mma_m16n8k16_bf16(
                  d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
              tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
              tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
              tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
              tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
            }
          }
        }
        __syncthreads();
      }

      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[0][0]);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[0][1]);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[0][2]);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[0][3]);
      if (n_slices > 1) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[1][0]);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[1][1]);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[1][2]);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[1][3]);
      }
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(p_idx) * H + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 4A. Prefill Grouped MXFP8 Gate+Up+SwiGLU — BF16 TC MMA (BM=64/32, BN=64, BK=64)
//     Persistent 1D tile-major grid (0 empty CTAs!).
//     SMEM: 24.8 KB (BM=64) | 16.6 KB (BM=32).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, BM == 64 ? 3 : 4)
void q35x_prefill_gate_up_swiglu_mxfp8(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid,
    int N, int K, int top_k) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = r0 & 2;
  const int sw1 = r1 & 2;
  const int half_u2 = t & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  union SharedGuMxPf {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][BM][8];
      alignas(16) unsigned short sc[2][64];
      alignas(16) int tok[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedGuMxPf sh;

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 4;
  const size_t row_x_u4 = static_cast<size_t>(K) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    if (tid < BM) {
      sh.pipe.tok[tid] = (tid < cnt) ? (sorted_pairs[begin + tid] / top_k) : -1;
    }
    __syncthreads();

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_w_u4;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_w_u4;
    const unsigned short* sg_u16 =
        reinterpret_cast<const unsigned short*>(sg) + exp_row0 * n_steps;
    const unsigned short* su_u16 =
        reinterpret_cast<const unsigned short*>(su) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_w = [&](int wst, const uint4* wb, const unsigned short* sb, int step) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = i * 128 + tid;
        const int r = idx >> 2;
        const int c = idx & 3;
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][r][c ^ (r & 2)],
            wb + static_cast<size_t>(r) * row_w_u4 + step * 4 + c);
      }
      if (tid < 64) {
        sh.pipe.sc[wst][tid] = __ldg(sb + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    auto load_x = [&](int xst, int step) {
      const int total_x = load_x_rows * 8;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int tk = sh.pipe.tok[r];
        uint4* dst = &sh.pipe.x[xst][r][c ^ ((r & 1) << 2)];
        if (tk >= 0) {
          ptx_cp_async16_ca(
              dst, x_u4 + static_cast<size_t>(tk) * row_x_u4 + step * 8 + c);
        } else {
          *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    load_w(0, wg_u4, sg_u16, 0);
    load_x(0, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

    float g_tot[N_SLICES_MAX][4], u_tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      g_tot[ms][0] = g_tot[ms][1] = g_tot[ms][2] = g_tot[ms][3] = 0.0f;
      u_tot[ms][0] = u_tot[ms][1] = u_tot[ms][2] = u_tot[ms][3] = 0.0f;
    }

    auto compute_mat = [&](int wst, int xst, float tot[N_SLICES_MAX][4]) {
      const unsigned short sc_p0 = sh.pipe.sc[wst][r0];
      const unsigned short sc_p1 = sh.pipe.sc[wst][r1];
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        const int wc = grp * 2 + (t >> 1);
        const uint2 w0 = reinterpret_cast<const uint2*>(
            &sh.pipe.w[wst][r0][wc ^ sw0])[half_u2];
        const uint2 w1 = reinterpret_cast<const uint2*>(
            &sh.pipe.w[wst][r1][wc ^ sw1])[half_u2];
        unsigned int a_lo[4], a_hi[4];
        q35x_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
        const float sc0 = q35x_decode_ue8m0(grp == 0 ? (sc_p0 & 0xFFu) : (sc_p0 >> 8));
        const float sc1 = q35x_decode_ue8m0(grp == 0 ? (sc_p1 & 0xFFu) : (sc_p1 >> 8));
        const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const uint4 xv = sh.pipe.x[xst][ms * 8 + g][x_col];
            float d0, d1, d2, d3;
            ptx_mma_m16n8k16_bf16_z(
                d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
            ptx_mma_m16n8k16_bf16(
                d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
            tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
            tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
            tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
            tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
          }
        }
      }
    };

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur_x = step & 1;
      const int nxt_x = cur_x ^ 1;
      const bool has_nxt = (step + 1 < n_steps);
      load_w(1, wu_u4, su_u16, step);
      ptx_cp_commit();
      if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }
      compute_mat(0, cur_x, g_tot);
      if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
      __syncthreads();
      if (has_nxt) { load_w(0, wg_u4, sg_u16, step + 1); ptx_cp_commit(); }
      compute_mat(1, cur_x, u_tot);
      if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();

    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[s0][0]) * u_tot[s0][0]);
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[s0][1]) * u_tot[s0][1]);
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[s0][2]) * u_tot[s0][2]);
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[s0][3]) * u_tot[s0][3]);
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[s1][0]) * u_tot[s1][0]);
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[s1][1]) * u_tot[s1][1]);
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[s1][2]) * u_tot[s1][2]);
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[s1][3]) * u_tot[s1][3]);
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}

)cuda"
R"cuda(
// ============================================================================
// 4B. Prefill Grouped MXFP8 Down — BF16 TC MMA (BM=64/32, BN=64, BK=64)
//     Persistent 1D tile-major grid (0 empty CTAs!).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, BM == 64 ? 3 : 4)
void q35x_prefill_down_mxfp8(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = r0 & 2;
  const int sw1 = r1 & 2;
  const int half_u2 = t & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  union SharedDnMxPf {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][BM][8];
      alignas(16) unsigned short sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnMxPf sh;

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 4;
  const size_t row_m_u4 = static_cast<size_t>(K) >> 3;
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
    const unsigned short* sd_u16 =
        reinterpret_cast<const unsigned short*>(sd) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_stage = [&](int st, int step) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = i * 128 + tid;
        const int r = idx >> 2;
        const int c = idx & 3;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][r][c ^ (r & 2)],
            wd_u4 + static_cast<size_t>(r) * row_w_u4 + step * 4 + c);
      }
      const int total_x = load_x_rows * 8;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 3;
        const int c = idx & 7;
        uint4* dst = &sh.pipe.x[st][r][c ^ ((r & 1) << 2)];
        if (r < cnt) {
          ptx_cp_async16_ca(
              dst, m_u4 + static_cast<size_t>(begin + r) * row_m_u4 + step * 8 + c);
        } else {
          *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      ptx_cp_commit();
      if (tid < 64) {
        sh.pipe.sc[st][tid] = __ldg(sd_u16 + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    load_stage(0, 0);
    ptx_cp_wait<0>();
    __syncthreads();
    float tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
    }

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < n_steps) { load_stage(nxt, step + 1); }

      const unsigned short sc_p0 = sh.pipe.sc[cur][r0];
      const unsigned short sc_p1 = sh.pipe.sc[cur][r1];
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        const int wc = grp * 2 + (t >> 1);
        const uint2 w0 = reinterpret_cast<const uint2*>(
            &sh.pipe.w[cur][r0][wc ^ sw0])[half_u2];
        const uint2 w1 = reinterpret_cast<const uint2*>(
            &sh.pipe.w[cur][r1][wc ^ sw1])[half_u2];
        unsigned int a_lo[4], a_hi[4];
        q35x_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
        const float sc0 = q35x_decode_ue8m0(grp == 0 ? (sc_p0 & 0xFFu) : (sc_p0 >> 8));
        const float sc1 = q35x_decode_ue8m0(grp == 0 ? (sc_p1 & 0xFFu) : (sc_p1 >> 8));
        const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const uint4 xv = sh.pipe.x[cur][ms * 8 + g][x_col];
            float d0, d1, d2, d3;
            ptx_mma_m16n8k16_bf16_z(
                d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
            ptx_mma_m16n8k16_bf16(
                d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
            tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
            tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
            tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
            tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
          }
        }
      }
      if (step + 1 < n_steps) { ptx_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();

    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0]);
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1]);
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2]);
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3]);
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0]);
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1]);
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2]);
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3]);
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5A. Few-Row (M = 2..16) Grouped Dense BF16 Gate+Up+SwiGLU (BN=64, BK=32)
//     cnt <= 2: zero-SMEM streaming uint4 fast path
//     cnt >= 3: 2-stage cp.async.cg/ca + BF16 TC MMA (m16n8k16), 10 KB SMEM!
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
__device__ __forceinline__ void q35x_few_gu_bf16_c12(
    const uint4* x_u4, const int* pair_tokens, const int* pair_indices,
    int beg, bool has1,
    const uint4* wg_u4, float go, const uint4* wu_u4, float uo,
    nv_bfloat16* mid, size_t exp_row_w, int row_base,
    int h_u4, int I, int lane) {
  const int tok0 = __ldg(pair_tokens + beg);
  const int pair0 = __ldg(pair_indices + beg);
  const int tok1 = has1 ? __ldg(pair_tokens + beg + 1) : tok0;
  const int pair1 = has1 ? __ldg(pair_indices + beg + 1) : pair0;
  const uint4* x0_u4 = x_u4 + static_cast<size_t>(tok0) * h_u4;
  const uint4* x1_u4 = x_u4 + static_cast<size_t>(tok1) * h_u4;
  __nv_bfloat162 out0 = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 out1 = __floats2bfloat162_rn(0.0f, 0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const size_t r = exp_row_w + iter * 2;
    const uint4* wg0 = wg_u4 + r * h_u4;
    const uint4* wu0 = wu_u4 + r * h_u4;
    float ag0_0 = 0.0f, ag1_0 = 0.0f, au0_0 = 0.0f, au1_0 = 0.0f;
    float ag0_1 = 0.0f, ag1_1 = 0.0f, au0_1 = 0.0f, au1_1 = 0.0f;

#pragma unroll 1
    for (int u = lane; u < h_u4; u += 32) {
      const uint4 vg0 = ptx_ld_cs_u4(wg0 + u);
      const uint4 vg1 = ptx_ld_cs_u4(wg0 + h_u4 + u);
      const uint4 vu0 = ptx_ld_cs_u4(wu0 + u);
      const uint4 vu1 = ptx_ld_cs_u4(wu0 + h_u4 + u);
      const uint4 xa = __ldg(x0_u4 + u);
      ag0_0 += q35x_bf16_dot8_u4(vg0, xa);
      ag1_0 += q35x_bf16_dot8_u4(vg1, xa);
      au0_0 += q35x_bf16_dot8_u4(vu0, xa);
      au1_0 += q35x_bf16_dot8_u4(vu1, xa);
      if (has1) {
        const uint4 xb = __ldg(x1_u4 + u);
        ag0_1 += q35x_bf16_dot8_u4(vg0, xb);
        ag1_1 += q35x_bf16_dot8_u4(vg1, xb);
        au0_1 += q35x_bf16_dot8_u4(vu0, xb);
        au1_1 += q35x_bf16_dot8_u4(vu1, xb);
      }
    }

    ag0_0 = q35x_warp_sum(ag0_0); ag1_0 = q35x_warp_sum(ag1_0);
    au0_0 = q35x_warp_sum(au0_0); au1_0 = q35x_warp_sum(au1_0);
    if (has1) {
      ag0_1 = q35x_warp_sum(ag0_1); ag1_1 = q35x_warp_sum(ag1_1);
      au0_1 = q35x_warp_sum(au0_1); au1_1 = q35x_warp_sum(au1_1);
    }
    if (lane == iter) {
      out0 = __floats2bfloat162_rn(
          q35x_silu(ag0_0 * go) * (au0_0 * uo),
          q35x_silu(ag1_0 * go) * (au1_0 * uo));
      if (has1) {
        out1 = __floats2bfloat162_rn(
            q35x_silu(ag0_1 * go) * (au0_1 * uo),
            q35x_silu(ag1_1 * go) * (au1_1 * uo));
      }
    }
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        mid + static_cast<size_t>(pair0) * I + row_base)[lane] = out0;
    if (has1) {
      reinterpret_cast<__nv_bfloat162*>(
          mid + static_cast<size_t>(pair1) * I + row_base)[lane] = out1;
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void q35x_few_grouped_gate_up_bf16(
    const nv_bfloat16* __restrict__ wg,
    const float* __restrict__ g_outer,
    const nv_bfloat16* __restrict__ wu,
    const float* __restrict__ u_outer,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ pair_tokens,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int g_outer_len, int u_outer_len) {
  const int U = __ldg(num_unique);
  const int n_blocks = I >> 6;
  const int total_work = U * n_blocks;
  if (total_work <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  const int n_steps = H >> 5;  // BK = 32
  const int h_u4 = H >> 3;
  const uint4* wg_u4_all = reinterpret_cast<const uint4*>(wg);
  const uint4* wu_u4_all = reinterpret_cast<const uint4*>(wu);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  __shared__ int s_tok[16];
  __shared__ int s_pair[16];
  union SharedFewGuBf16 {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][16][4];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewGuBf16 sh;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const float go = q35x_load_outer(g_outer, g_outer_len, expert);
    const float uo = q35x_load_outer(u_outer, u_outer_len, expert);
    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * I + base_row;

    if (cnt <= 2) {
      q35x_few_gu_bf16_c12(
          x_u4, pair_tokens, pair_indices, beg, cnt == 2,
          wg_u4_all, go, wu_u4_all, uo,
          mid, exp_row0 + warp * 16, base_row + warp * 16,
          h_u4, I, lane);
      continue;
    }

    const uint4* wg_u4 = wg_u4_all + exp_row0 * h_u4;
    const uint4* wu_u4 = wu_u4_all + exp_row0 * h_u4;

    auto load_w = [&](int wst, const uint4* wb, int step) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = i * 128 + tid;
        const int r = idx >> 2;
        const int c = idx & 3;
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][r][c ^ (r & 3)],
            wb + static_cast<size_t>(r) * h_u4 + step * 4 + c);
      }
    };

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      const int n_slices = (cur_cnt + 7) >> 3;
      const int load_x_rows = n_slices * 8;

      if (tid < cur_cnt) {
        s_tok[tid] = __ldg(pair_tokens + beg + c_off + tid);
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_x = [&](int xst, int step) {
        const int total_x = load_x_rows * 4;
        if (tid < total_x) {
          const int r = tid >> 2;
          const int c = tid & 3;
          uint4* dst = &sh.pipe.x[xst][r][c ^ (r & 3)];
          if (r < cur_cnt) {
            ptx_cp_async16_ca(
                dst, x_u4 + static_cast<size_t>(s_tok[r]) * h_u4 + step * 4 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      };

      load_w(0, wg_u4, 0);
      load_x(0, 0);
      ptx_cp_commit();
      ptx_cp_wait<0>();
      __syncthreads();

      float g_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      float u_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

      auto compute_mat = [&](int wst, int xst, float tot[2][4]) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c_u4 = ks * 2 + (t >> 1);
          const int hf = t & 1;
          const uint2 wh0 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[wst][r0][c_u4 ^ (r0 & 3)])[hf];
          const uint2 wh1 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[wst][r1][c_u4 ^ (r1 & 3)])[hf];
          const int x_sw = c_u4 ^ (g & 3);
#pragma unroll
          for (int ms = 0; ms < 2; ++ms) {
            if (ms < n_slices) {
              const uint2 xv = reinterpret_cast<const uint2*>(
                  &sh.pipe.x[xst][ms * 8 + g][x_sw])[hf];
              ptx_mma_m16n8k16_bf16(
                  tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
                  wh0.x, wh1.x, wh0.y, wh1.y, xv.x, xv.y);
            }
          }
        }
      };

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur_x = step & 1;
        const int nxt_x = cur_x ^ 1;
        const bool has_nxt = (step + 1 < n_steps);
        load_w(1, wu_u4, step);
        ptx_cp_commit();
        if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }
        compute_mat(0, cur_x, g_tot);
        if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
        __syncthreads();
        if (has_nxt) { load_w(0, wg_u4, step + 1); ptx_cp_commit(); }
        compute_mat(1, cur_x, u_tot);
        if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
      }
      __syncthreads();

      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[0][0] * go) * (u_tot[0][0] * uo));
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[0][1] * go) * (u_tot[0][1] * uo));
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[0][2] * go) * (u_tot[0][2] * uo));
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[0][3] * go) * (u_tot[0][3] * uo));
      if (n_slices > 1) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[1][0] * go) * (u_tot[1][0] * uo));
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[1][1] * go) * (u_tot[1][1] * uo));
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[1][2] * go) * (u_tot[1][2] * uo));
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[1][3] * go) * (u_tot[1][3] * uo));
      }
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid + static_cast<size_t>(p_idx) * I + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// 5B. Few-Row (M = 2..16) Grouped Dense BF16 Down (BN=64, BK=32)
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
__device__ __forceinline__ void q35x_few_dn_bf16_c12(
    const uint4* m_u4, const int* pair_indices, int beg, bool has1,
    const uint4* wd_u4, float dout,
    nv_bfloat16* down_out, size_t exp_row_w, int row_base,
    int i_u4, int H, int lane) {
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = has1 ? __ldg(pair_indices + beg + 1) : pair0;
  const uint4* m0_u4 = m_u4 + static_cast<size_t>(pair0) * i_u4;
  const uint4* m1_u4 = m_u4 + static_cast<size_t>(pair1) * i_u4;
  __nv_bfloat162 out0 = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 out1 = __floats2bfloat162_rn(0.0f, 0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const size_t r = exp_row_w + iter * 2;
    const uint4* w0 = wd_u4 + r * i_u4;
    float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;

#pragma unroll 1
    for (int u = lane; u < i_u4; u += 32) {
      const uint4 v0 = ptx_ld_cs_u4(w0 + u);
      const uint4 v1 = ptx_ld_cs_u4(w0 + i_u4 + u);
      const uint4 ma = __ldg(m0_u4 + u);
      a0_0 += q35x_bf16_dot8_u4(v0, ma);
      a1_0 += q35x_bf16_dot8_u4(v1, ma);
      if (has1) {
        const uint4 mb = __ldg(m1_u4 + u);
        a0_1 += q35x_bf16_dot8_u4(v0, mb);
        a1_1 += q35x_bf16_dot8_u4(v1, mb);
      }
    }

    a0_0 = q35x_warp_sum(a0_0); a1_0 = q35x_warp_sum(a1_0);
    if (has1) { a0_1 = q35x_warp_sum(a0_1); a1_1 = q35x_warp_sum(a1_1); }
    if (lane == iter) {
      out0 = __floats2bfloat162_rn(a0_0 * dout, a1_0 * dout);
      if (has1) out1 = __floats2bfloat162_rn(a0_1 * dout, a1_1 * dout);
    }
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        down_out + static_cast<size_t>(pair0) * H + row_base)[lane] = out0;
    if (has1) {
      reinterpret_cast<__nv_bfloat162*>(
          down_out + static_cast<size_t>(pair1) * H + row_base)[lane] = out1;
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void q35x_few_grouped_down_bf16(
    const nv_bfloat16* __restrict__ wd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ down_out,
    int H, int I, int d_outer_len) {
  const int U = __ldg(num_unique);
  const int n_blocks = H >> 6;
  const int total_work = U * n_blocks;
  if (total_work <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  const int n_steps = I >> 5;
  const int i_u4 = I >> 3;
  const uint4* wd_u4_all = reinterpret_cast<const uint4*>(wd);
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  __shared__ int s_pair[16];
  union SharedFewDnBf16 {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][16][4];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewDnBf16 sh;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const float dout = q35x_load_outer(d_outer, d_outer_len, expert);
    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * H + base_row;

    if (cnt <= 2) {
      q35x_few_dn_bf16_c12(
          m_u4, pair_indices, beg, cnt == 2,
          wd_u4_all, dout, down_out, exp_row0 + warp * 16, base_row + warp * 16,
          i_u4, H, lane);
      continue;
    }

    const uint4* wd_u4 = wd_u4_all + exp_row0 * i_u4;

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      const int n_slices = (cur_cnt + 7) >> 3;
      const int load_x_rows = n_slices * 8;

      if (tid < cur_cnt) {
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_stage = [&](int st, int step) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int idx = i * 128 + tid;
          const int r = idx >> 2;
          const int c = idx & 3;
          ptx_cp_async16_cg(
              &sh.pipe.w[st][r][c ^ (r & 3)],
              wd_u4 + static_cast<size_t>(r) * i_u4 + step * 4 + c);
        }
        const int total_x = load_x_rows * 4;
        if (tid < total_x) {
          const int r = tid >> 2;
          const int c = tid & 3;
          uint4* dst = &sh.pipe.x[st][r][c ^ (r & 3)];
          if (r < cur_cnt) {
            ptx_cp_async16_ca(
                dst, m_u4 + static_cast<size_t>(s_pair[r]) * i_u4 + step * 4 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        ptx_cp_commit();
      };

      load_stage(0, 0);
      float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) { load_stage(nxt, step + 1); ptx_cp_wait<1>(); }
        else { ptx_cp_wait<0>(); }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c_u4 = ks * 2 + (t >> 1);
          const int hf = t & 1;
          const uint2 wh0 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[cur][r0][c_u4 ^ (r0 & 3)])[hf];
          const uint2 wh1 = reinterpret_cast<const uint2*>(
              &sh.pipe.w[cur][r1][c_u4 ^ (r1 & 3)])[hf];
          const int x_sw = c_u4 ^ (g & 3);
#pragma unroll
          for (int ms = 0; ms < 2; ++ms) {
            if (ms < n_slices) {
              const uint2 xv = reinterpret_cast<const uint2*>(
                  &sh.pipe.x[cur][ms * 8 + g][x_sw])[hf];
              ptx_mma_m16n8k16_bf16(
                  tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
                  wh0.x, wh1.x, wh0.y, wh1.y, xv.x, xv.y);
            }
          }
        }
        __syncthreads();
      }

      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[0][0] * dout);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[0][1] * dout);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[0][2] * dout);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[0][3] * dout);
      if (n_slices > 1) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[1][0] * dout);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[1][1] * dout);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[1][2] * dout);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[1][3] * dout);
      }
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(p_idx) * H + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 6A. Few-Row (M = 2..32) Grouped NVFP4 Gate+Up+SwiGLU (Persistent 1D BN=64 BK=64)
//     cnt <= 2: zero-SMEM streaming fast path (1x DRAM weight read across tokens!)
//     cnt >= 3: 2-stage cp.async.cg/ca + BF16 TC MMA (m16n8k16)
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
__device__ __forceinline__ void q35x_few_gu_nvfp4_c12(
    const uint4* x_u4, const int* pair_tokens, const int* pair_indices,
    int beg, bool has1,
    const uint4* wg_u4, const unsigned short* sg_u16, float go,
    const uint4* wu_u4, const unsigned short* su_u16, float uo,
    nv_bfloat16* mid, size_t exp_row_w, int row_base,
    int h_w_u4, int h_x_u4, int I, int lane) {
  const int tok0 = __ldg(pair_tokens + beg);
  const int pair0 = __ldg(pair_indices + beg);
  const int tok1 = has1 ? __ldg(pair_tokens + beg + 1) : tok0;
  const int pair1 = has1 ? __ldg(pair_indices + beg + 1) : pair0;
  const uint4* x0_u4 = x_u4 + static_cast<size_t>(tok0) * h_x_u4;
  const uint4* x1_u4 = x_u4 + static_cast<size_t>(tok1) * h_x_u4;
  __nv_bfloat162 out0 = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 out1 = __floats2bfloat162_rn(0.0f, 0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const size_t r = exp_row_w + iter * 2;
    const uint4* wg0 = wg_u4 + r * h_w_u4;
    const uint4* wu0 = wu_u4 + r * h_w_u4;
    const unsigned short* sg0 = sg_u16 + r * h_w_u4;
    const unsigned short* su0 = su_u16 + r * h_w_u4;
    float ag0_0 = 0.0f, ag1_0 = 0.0f, au0_0 = 0.0f, au1_0 = 0.0f;
    float ag0_1 = 0.0f, ag1_1 = 0.0f, au0_1 = 0.0f, au1_1 = 0.0f;

#pragma unroll 1
    for (int u = lane; u < h_w_u4; u += 32) {
      const uint4 vg0 = ptx_ld_cs_u4(wg0 + u);
      const uint4 vg1 = ptx_ld_cs_u4(wg0 + h_w_u4 + u);
      const uint4 vu0 = ptx_ld_cs_u4(wu0 + u);
      const uint4 vu1 = ptx_ld_cs_u4(wu0 + h_w_u4 + u);
      const float2 fg0 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(sg0 + u));
      const float2 fg1 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(sg0 + h_w_u4 + u));
      const float2 fu0 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(su0 + u));
      const float2 fu1 = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(su0 + h_w_u4 + u));

      {
        const uint4 xa0 = __ldg(x0_u4 + u * 4 + 0);
        const uint4 xa1 = __ldg(x0_u4 + u * 4 + 1);
        const uint4 xa2 = __ldg(x0_u4 + u * 4 + 2);
        const uint4 xa3 = __ldg(x0_u4 + u * 4 + 3);
        ag0_0 = fmaf(fg0.x, q35x_nvfp4_dot_u32_bf16x8(vg0.x, xa0) + q35x_nvfp4_dot_u32_bf16x8(vg0.y, xa1), ag0_0);
        ag1_0 = fmaf(fg1.x, q35x_nvfp4_dot_u32_bf16x8(vg1.x, xa0) + q35x_nvfp4_dot_u32_bf16x8(vg1.y, xa1), ag1_0);
        au0_0 = fmaf(fu0.x, q35x_nvfp4_dot_u32_bf16x8(vu0.x, xa0) + q35x_nvfp4_dot_u32_bf16x8(vu0.y, xa1), au0_0);
        au1_0 = fmaf(fu1.x, q35x_nvfp4_dot_u32_bf16x8(vu1.x, xa0) + q35x_nvfp4_dot_u32_bf16x8(vu1.y, xa1), au1_0);
        ag0_0 = fmaf(fg0.y, q35x_nvfp4_dot_u32_bf16x8(vg0.z, xa2) + q35x_nvfp4_dot_u32_bf16x8(vg0.w, xa3), ag0_0);
        ag1_0 = fmaf(fg1.y, q35x_nvfp4_dot_u32_bf16x8(vg1.z, xa2) + q35x_nvfp4_dot_u32_bf16x8(vg1.w, xa3), ag1_0);
        au0_0 = fmaf(fu0.y, q35x_nvfp4_dot_u32_bf16x8(vu0.z, xa2) + q35x_nvfp4_dot_u32_bf16x8(vu0.w, xa3), au0_0);
        au1_0 = fmaf(fu1.y, q35x_nvfp4_dot_u32_bf16x8(vu1.z, xa2) + q35x_nvfp4_dot_u32_bf16x8(vu1.w, xa3), au1_0);
      }
      if (has1) {
        const uint4 xb0 = __ldg(x1_u4 + u * 4 + 0);
        const uint4 xb1 = __ldg(x1_u4 + u * 4 + 1);
        const uint4 xb2 = __ldg(x1_u4 + u * 4 + 2);
        const uint4 xb3 = __ldg(x1_u4 + u * 4 + 3);
        ag0_1 = fmaf(fg0.x, q35x_nvfp4_dot_u32_bf16x8(vg0.x, xb0) + q35x_nvfp4_dot_u32_bf16x8(vg0.y, xb1), ag0_1);
        ag1_1 = fmaf(fg1.x, q35x_nvfp4_dot_u32_bf16x8(vg1.x, xb0) + q35x_nvfp4_dot_u32_bf16x8(vg1.y, xb1), ag1_1);
        au0_1 = fmaf(fu0.x, q35x_nvfp4_dot_u32_bf16x8(vu0.x, xb0) + q35x_nvfp4_dot_u32_bf16x8(vu0.y, xb1), au0_1);
        au1_1 = fmaf(fu1.x, q35x_nvfp4_dot_u32_bf16x8(vu1.x, xb0) + q35x_nvfp4_dot_u32_bf16x8(vu1.y, xb1), au1_1);
        ag0_1 = fmaf(fg0.y, q35x_nvfp4_dot_u32_bf16x8(vg0.z, xb2) + q35x_nvfp4_dot_u32_bf16x8(vg0.w, xb3), ag0_1);
        ag1_1 = fmaf(fg1.y, q35x_nvfp4_dot_u32_bf16x8(vg1.z, xb2) + q35x_nvfp4_dot_u32_bf16x8(vg1.w, xb3), ag1_1);
        au0_1 = fmaf(fu0.y, q35x_nvfp4_dot_u32_bf16x8(vu0.z, xb2) + q35x_nvfp4_dot_u32_bf16x8(vu0.w, xb3), au0_1);
        au1_1 = fmaf(fu1.y, q35x_nvfp4_dot_u32_bf16x8(vu1.z, xb2) + q35x_nvfp4_dot_u32_bf16x8(vu1.w, xb3), au1_1);
      }
    }

    ag0_0 = q35x_warp_sum(ag0_0); ag1_0 = q35x_warp_sum(ag1_0);
    au0_0 = q35x_warp_sum(au0_0); au1_0 = q35x_warp_sum(au1_0);
    if (has1) {
      ag0_1 = q35x_warp_sum(ag0_1); ag1_1 = q35x_warp_sum(ag1_1);
      au0_1 = q35x_warp_sum(au0_1); au1_1 = q35x_warp_sum(au1_1);
    }
    if (lane == iter) {
      out0 = __floats2bfloat162_rn(
          q35x_silu(ag0_0 * go) * (au0_0 * uo),
          q35x_silu(ag1_0 * go) * (au1_0 * uo));
      if (has1) {
        out1 = __floats2bfloat162_rn(
            q35x_silu(ag0_1 * go) * (au0_1 * uo),
            q35x_silu(ag1_1 * go) * (au1_1 * uo));
      }
    }
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        mid + static_cast<size_t>(pair0) * I + row_base)[lane] = out0;
    if (has1) {
      reinterpret_cast<__nv_bfloat162*>(
          mid + static_cast<size_t>(pair1) * I + row_base)[lane] = out1;
    }
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 4) void q35x_few_grouped_gate_up_nvfp4(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ pair_tokens,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int g_outer_len, int u_outer_len) {
  const int U = __ldg(num_unique);
  const int n_blocks = I >> 6;
  const int total_work = U * n_blocks;
  if (total_work <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;

  const int n_steps = H >> 6;
  const int h_w_u4 = H >> 5;
  const int h_x_u4 = H >> 3;
  const uint4* wg_u4_all = reinterpret_cast<const uint4*>(wg);
  const uint4* wu_u4_all = reinterpret_cast<const uint4*>(wu);
  const unsigned short* sg_u16_all = reinterpret_cast<const unsigned short*>(sg);
  const unsigned short* su_u16_all = reinterpret_cast<const unsigned short*>(su);
  const unsigned int* sg_u32_all = reinterpret_cast<const unsigned int*>(sg);
  const unsigned int* su_u32_all = reinterpret_cast<const unsigned int*>(su);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  __shared__ int s_tok[16];
  __shared__ int s_pair[16];
  union SharedFewGuNv {
    struct {
      alignas(16) uint4 w[2][64][2];
      alignas(16) uint4 x[2][16][8];
      alignas(16) unsigned int sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewGuNv sh;
#if !Q35X_HAS_HW_BF16_CVT
  __shared__ unsigned int s_lut[256];
  s_lut[tid] = q35x_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid));
  s_lut[tid + 128] = q35x_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid + 128));
  __syncthreads();
#endif

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const float go = q35x_load_outer(g_outer, g_outer_len, expert);
    const float uo = q35x_load_outer(u_outer, u_outer_len, expert);
    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * I + base_row;

    if (cnt <= 2) {
      q35x_few_gu_nvfp4_c12(
          x_u4, pair_tokens, pair_indices, beg, cnt == 2,
          wg_u4_all, sg_u16_all, go, wu_u4_all, su_u16_all, uo,
          mid, exp_row0 + warp * 16, base_row + warp * 16,
          h_w_u4, h_x_u4, I, lane);
      continue;
    }

    const uint4* wg_u4 = wg_u4_all + exp_row0 * h_w_u4;
    const uint4* wu_u4 = wu_u4_all + exp_row0 * h_w_u4;
    const unsigned int* sg_u32 = sg_u32_all + exp_row0 * n_steps;
    const unsigned int* su_u32 = su_u32_all + exp_row0 * n_steps;

    auto load_w = [&](int wst, const uint4* wb, const unsigned int* sb, int step) {
      const int r = tid >> 1;
      const int c = tid & 1;
      ptx_cp_async16_cg(
          &sh.pipe.w[wst][r][c ^ ((r >> 2) & 1)],
          wb + static_cast<size_t>(r) * h_w_u4 + step * 2 + c);
      if (tid < 64) {
        ptx_cp_async4_ca(
            &sh.pipe.sc[wst][tid], sb + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      const int n_slices = (cur_cnt + 7) >> 3;
      const int load_x_rows = n_slices * 8;

      if (tid < cur_cnt) {
        s_tok[tid] = __ldg(pair_tokens + beg + c_off + tid);
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_x = [&](int xst, int step) {
        const int total_x = load_x_rows * 8;
        for (int idx = tid; idx < total_x; idx += 128) {
          const int r = idx >> 3;
          const int c = idx & 7;
          uint4* dst = &sh.pipe.x[xst][r][c ^ ((r & 3) << 1)];
          if (r < cur_cnt) {
            ptx_cp_async16_ca(
                dst, x_u4 + static_cast<size_t>(s_tok[r]) * h_x_u4 + step * 8 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      };

      load_w(0, wg_u4, sg_u32, 0);
      load_x(0, 0);
      ptx_cp_commit();
      ptx_cp_wait<0>();
      __syncthreads();

      float g_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      float u_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

      auto compute_mat = [&](int wst, int xst, float tot[2][4]) {
        const unsigned int sc_w0 = sh.pipe.sc[wst][r0];
        const unsigned int sc_w1 = sh.pipe.sc[wst][r1];
#pragma unroll 1
        for (int lg2 = 0; lg2 < 2; ++lg2) {
          const float2 sf0 = q35x_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(sc_w0 >> (lg2 * 16)));
          const float2 sf1 = q35x_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(sc_w1 >> (lg2 * 16)));
          const unsigned short* wp0 =
              reinterpret_cast<const unsigned short*>(&sh.pipe.w[wst][r0][lg2 ^ sw0]);
          const unsigned short* wp1 =
              reinterpret_cast<const unsigned short*>(&sh.pipe.w[wst][r1][lg2 ^ sw1]);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int lg = lg2 * 2 + sub;
            const unsigned short w0 = wp0[sub * 4 + t];
            const unsigned short w1 = wp1[sub * 4 + t];
#if Q35X_HAS_HW_BF16_CVT
            const unsigned int a0 = q35x_fast_e2m1x2_to_bf16x2(w0 & 0xFFu);
            const unsigned int a2 = q35x_fast_e2m1x2_to_bf16x2(w0 >> 8);
            const unsigned int a1 = q35x_fast_e2m1x2_to_bf16x2(w1 & 0xFFu);
            const unsigned int a3 = q35x_fast_e2m1x2_to_bf16x2(w1 >> 8);
#else
            const unsigned int a0 = s_lut[w0 & 0xFFu];
            const unsigned int a2 = s_lut[w0 >> 8];
            const unsigned int a1 = s_lut[w1 & 0xFFu];
            const unsigned int a3 = s_lut[w1 >> 8];
#endif
            const float sc0 = (sub == 0) ? sf0.x : sf0.y;
            const float sc1 = (sub == 0) ? sf1.x : sf1.y;
            const int x_col = (lg * 2 + (t >> 1)) ^ ((g & 3) << 1);
            const int x_hf = t & 1;
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
              if (ms < n_slices) {
                const uint2 xv = reinterpret_cast<const uint2*>(
                    &sh.pipe.x[xst][ms * 8 + g][x_col])[x_hf];
                float d0, d1, d2, d3;
                ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
                tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
                tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
                tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
              }
            }
          }
        }
      };

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur_x = step & 1;
        const int nxt_x = cur_x ^ 1;
        const bool has_nxt = (step + 1 < n_steps);
        load_w(1, wu_u4, su_u32, step);
        ptx_cp_commit();
        if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }
        compute_mat(0, cur_x, g_tot);
        if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
        __syncthreads();
        if (has_nxt) { load_w(0, wg_u4, sg_u32, step + 1); ptx_cp_commit(); }
        compute_mat(1, cur_x, u_tot);
        if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
      }
      __syncthreads();

      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[0][0] * go) * (u_tot[0][0] * uo));
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[0][1] * go) * (u_tot[0][1] * uo));
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[0][2] * go) * (u_tot[0][2] * uo));
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[0][3] * go) * (u_tot[0][3] * uo));
      if (n_slices > 1) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[1][0] * go) * (u_tot[1][0] * uo));
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[1][1] * go) * (u_tot[1][1] * uo));
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[1][2] * go) * (u_tot[1][2] * uo));
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[1][3] * go) * (u_tot[1][3] * uo));
      }
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid + static_cast<size_t>(p_idx) * I + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 6B. Few-Row (M = 2..32) Grouped NVFP4 Down (Persistent 1D BN=64 BK=64)
//     cnt <= 2: zero-SMEM streaming fast path (16 lanes/row -> 0 idle @ I=512!)
//     cnt >= 3: 2-stage cp.async.cg/ca + BF16 TC MMA (m16n8k16)
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
__device__ __forceinline__ void q35x_few_dn_nvfp4_c12(
    const uint4* m_u4, const int* pair_indices, int beg, bool has1,
    const uint4* wd_u4, const unsigned short* sd_u16, float dout,
    nv_bfloat16* down_out, size_t exp_row_w, int row_base,
    int i_w_u4, int i_m_u4, int H, int lane) {
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = has1 ? __ldg(pair_indices + beg + 1) : pair0;
  const uint4* m0_u4 = m_u4 + static_cast<size_t>(pair0) * i_m_u4;
  const uint4* m1_u4 = m_u4 + static_cast<size_t>(pair1) * i_m_u4;
  const int sub = lane >> 4;    // 0..1 (2 rows per iter, 16 lanes/row)
  const int hlane = lane & 15;  // 0..15 (100% active at I=512!)
  nv_bfloat16 out0 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 out1 = __float2bfloat16_rn(0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const int r_loc = iter * 2 + sub;
    const size_t r = exp_row_w + r_loc;
    const uint4* w_r = wd_u4 + r * i_w_u4;
    const unsigned short* s_r = sd_u16 + r * i_w_u4;
    float a0 = 0.0f, a1 = 0.0f;

#pragma unroll 1
    for (int u = hlane; u < i_w_u4; u += 16) {
      const uint4 wv = ptx_ld_cs_u4(w_r + u);
      const float2 sc = q35x_fast_e4m3x2_to_f2(q35x_ld_cs_u16(s_r + u));
      {
        const uint4 ma0 = __ldg(m0_u4 + u * 4 + 0);
        const uint4 ma1 = __ldg(m0_u4 + u * 4 + 1);
        const uint4 ma2 = __ldg(m0_u4 + u * 4 + 2);
        const uint4 ma3 = __ldg(m0_u4 + u * 4 + 3);
        const float d0 = q35x_nvfp4_dot_u32_bf16x8(wv.x, ma0) +
            q35x_nvfp4_dot_u32_bf16x8(wv.y, ma1);
        const float d1 = q35x_nvfp4_dot_u32_bf16x8(wv.z, ma2) +
            q35x_nvfp4_dot_u32_bf16x8(wv.w, ma3);
        a0 = fmaf(sc.x, d0, fmaf(sc.y, d1, a0));
      }
      if (has1) {
        const uint4 mb0 = __ldg(m1_u4 + u * 4 + 0);
        const uint4 mb1 = __ldg(m1_u4 + u * 4 + 1);
        const uint4 mb2 = __ldg(m1_u4 + u * 4 + 2);
        const uint4 mb3 = __ldg(m1_u4 + u * 4 + 3);
        const float d0 = q35x_nvfp4_dot_u32_bf16x8(wv.x, mb0) +
            q35x_nvfp4_dot_u32_bf16x8(wv.y, mb1);
        const float d1 = q35x_nvfp4_dot_u32_bf16x8(wv.z, mb2) +
            q35x_nvfp4_dot_u32_bf16x8(wv.w, mb3);
        a1 = fmaf(sc.x, d0, fmaf(sc.y, d1, a1));
      }
    }

    a0 = q35x_halfwarp_sum(a0) * dout;
    if (has1) a1 = q35x_halfwarp_sum(a1) * dout;
    const float v0_lo = __shfl_sync(0xFFFFFFFFu, a0, 0);
    const float v0_hi = __shfl_sync(0xFFFFFFFFu, a0, 16);
    if (lane == iter * 2) out0 = __float2bfloat16_rn(v0_lo);
    if (lane == iter * 2 + 1) out0 = __float2bfloat16_rn(v0_hi);
    if (has1) {
      const float v1_lo = __shfl_sync(0xFFFFFFFFu, a1, 0);
      const float v1_hi = __shfl_sync(0xFFFFFFFFu, a1, 16);
      if (lane == iter * 2) out1 = __float2bfloat16_rn(v1_lo);
      if (lane == iter * 2 + 1) out1 = __float2bfloat16_rn(v1_hi);
    }
  }

  if (lane < 16) {
    down_out[static_cast<size_t>(pair0) * H + row_base + lane] = out0;
    if (has1) {
      down_out[static_cast<size_t>(pair1) * H + row_base + lane] = out1;
    }
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 4) void q35x_few_grouped_down_nvfp4(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ down_out,
    int H, int I, int d_outer_len) {
  const int U = __ldg(num_unique);
  const int n_blocks = H >> 6;
  const int total_work = U * n_blocks;
  if (total_work <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;

  const int n_steps = I >> 6;
  const int i_w_u4 = I >> 5;
  const int i_m_u4 = I >> 3;
  const uint4* wd_u4_all = reinterpret_cast<const uint4*>(wd);
  const unsigned short* sd_u16_all = reinterpret_cast<const unsigned short*>(sd);
  const unsigned int* sd_u32_all = reinterpret_cast<const unsigned int*>(sd);
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  __shared__ int s_pair[16];
  union SharedFewDnNv {
    struct {
      alignas(16) uint4 w[2][64][2];
      alignas(16) uint4 x[2][16][8];
      alignas(16) unsigned int sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewDnNv sh;
#if !Q35X_HAS_HW_BF16_CVT
  __shared__ unsigned int s_lut[256];
  s_lut[tid] = q35x_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid));
  s_lut[tid + 128] = q35x_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid + 128));
  __syncthreads();
#endif

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const float dout = q35x_load_outer(d_outer, d_outer_len, expert);
    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * H + base_row;

    if (cnt <= 2) {
      q35x_few_dn_nvfp4_c12(
          m_u4, pair_indices, beg, cnt == 2,
          wd_u4_all, sd_u16_all, dout,
          down_out, exp_row0 + warp * 16, base_row + warp * 16,
          i_w_u4, i_m_u4, H, lane);
      continue;
    }

    const uint4* wd_u4 = wd_u4_all + exp_row0 * i_w_u4;
    const unsigned int* sd_u32 = sd_u32_all + exp_row0 * n_steps;

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      const int n_slices = (cur_cnt + 7) >> 3;
      const int load_x_rows = n_slices * 8;

      if (tid < cur_cnt) {
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_stage = [&](int st, int step) {
        const int r = tid >> 1;
        const int c = tid & 1;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][r][c ^ ((r >> 2) & 1)],
            wd_u4 + static_cast<size_t>(r) * i_w_u4 + step * 2 + c);
        if (tid < 64) {
          ptx_cp_async4_ca(
              &sh.pipe.sc[st][tid], sd_u32 + static_cast<size_t>(tid) * n_steps + step);
        }
        const int total_x = load_x_rows * 8;
        for (int idx = tid; idx < total_x; idx += 128) {
          const int rx = idx >> 3;
          const int cx = idx & 7;
          uint4* dst = &sh.pipe.x[st][rx][cx ^ ((rx & 3) << 1)];
          if (rx < cur_cnt) {
            ptx_cp_async16_ca(
                dst, m_u4 + static_cast<size_t>(s_pair[rx]) * i_m_u4 + step * 8 + cx);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        ptx_cp_commit();
      };

      load_stage(0, 0);
      float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) { load_stage(nxt, step + 1); ptx_cp_wait<1>(); }
        else { ptx_cp_wait<0>(); }
        __syncthreads();

        const unsigned int sc_w0 = sh.pipe.sc[cur][r0];
        const unsigned int sc_w1 = sh.pipe.sc[cur][r1];
#pragma unroll 1
        for (int lg2 = 0; lg2 < 2; ++lg2) {
          const float2 sf0 = q35x_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(sc_w0 >> (lg2 * 16)));
          const float2 sf1 = q35x_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(sc_w1 >> (lg2 * 16)));
          const unsigned short* wp0 =
              reinterpret_cast<const unsigned short*>(&sh.pipe.w[cur][r0][lg2 ^ sw0]);
          const unsigned short* wp1 =
              reinterpret_cast<const unsigned short*>(&sh.pipe.w[cur][r1][lg2 ^ sw1]);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int lg = lg2 * 2 + sub;
            const unsigned short w0 = wp0[sub * 4 + t];
            const unsigned short w1 = wp1[sub * 4 + t];
#if Q35X_HAS_HW_BF16_CVT
            const unsigned int a0 = q35x_fast_e2m1x2_to_bf16x2(w0 & 0xFFu);
            const unsigned int a2 = q35x_fast_e2m1x2_to_bf16x2(w0 >> 8);
            const unsigned int a1 = q35x_fast_e2m1x2_to_bf16x2(w1 & 0xFFu);
            const unsigned int a3 = q35x_fast_e2m1x2_to_bf16x2(w1 >> 8);
#else
            const unsigned int a0 = s_lut[w0 & 0xFFu];
            const unsigned int a2 = s_lut[w0 >> 8];
            const unsigned int a1 = s_lut[w1 & 0xFFu];
            const unsigned int a3 = s_lut[w1 >> 8];
#endif
            const float sc0 = (sub == 0) ? sf0.x : sf0.y;
            const float sc1 = (sub == 0) ? sf1.x : sf1.y;
            const int x_col = (lg * 2 + (t >> 1)) ^ ((g & 3) << 1);
            const int x_hf = t & 1;
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
              if (ms < n_slices) {
                const uint2 xv = reinterpret_cast<const uint2*>(
                    &sh.pipe.x[cur][ms * 8 + g][x_col])[x_hf];
                float d0, d1, d2, d3;
                ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
                tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
                tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
                tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
              }
            }
          }
        }
        __syncthreads();
      }

      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[0][0] * dout);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[0][1] * dout);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[0][2] * dout);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[0][3] * dout);
      if (n_slices > 1) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[1][0] * dout);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[1][1] * dout);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[1][2] * dout);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[1][3] * dout);
      }
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(p_idx) * H + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// 7. Persistent 1D Blackwell Native FP4xFP4 Prefill Down (BM=64/32, BN=64, BK=64)
//    Replaces 2D non-persistent grid (0 empty CTAs, tile-major L2 reuse of mid_fp4).
//    Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, 4) void q35x_prefill_down_fp4(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const unsigned char* __restrict__ mid_fp4,
    const unsigned char* __restrict__ mid_fp4_sc,
    const float* __restrict__ mid_inv_g,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K, int d_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;
  const int xsw = (g >> 2) & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  union SharedDnFp4P {
    struct {
      alignas(16) uint4 w[2][64][2];
      alignas(16) uint4 xq[2][BM][2];
      alignas(16) unsigned int wsc[2][64];
      alignas(16) unsigned int xsc[2][BM];
      alignas(16) float xinv[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnFp4P sh;

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 5;
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_fp4);
  const unsigned int* msc_u32 = reinterpret_cast<const unsigned int*>(mid_fp4_sc);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    if (tid < BM) {
      sh.pipe.xinv[tid] = (tid < cnt) ? mid_inv_g[begin + tid] : 0.0f;
    }

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
    const unsigned int* sd_u32 =
        reinterpret_cast<const unsigned int*>(sd) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_stage = [&](int st, int step) {
      const int r = tid >> 1;
      const int c = tid & 1;
      ptx_cp_async16_cg(
          &sh.pipe.w[st][r][c ^ ((r >> 2) & 1)],
          wd_u4 + static_cast<size_t>(r) * row_w_u4 + step * 2 + c);
      if (tid < 64) {
        ptx_cp_async4_ca(
            &sh.pipe.wsc[st][tid], sd_u32 + static_cast<size_t>(tid) * n_steps + step);
      }
      const int total_x = load_x_rows * 2;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int rx = idx >> 1;
        const int cx = idx & 1;
        uint4* dst = &sh.pipe.xq[st][rx][cx ^ ((rx >> 2) & 1)];
        if (rx < cnt) {
          ptx_cp_async16_ca(
              dst, mq_u4 + static_cast<size_t>(begin + rx) * row_w_u4 + step * 2 + cx);
        } else {
          *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < load_x_rows) {
        if (tid < cnt) {
          ptx_cp_async4_ca(
              &sh.pipe.xsc[st][tid], msc_u32 + static_cast<size_t>(begin + tid) * n_steps + step);
        } else {
          sh.pipe.xsc[st][tid] = 0u;
        }
      }
      ptx_cp_commit();
    };

    load_stage(0, 0);
    float tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
    }

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < n_steps) { load_stage(nxt, step + 1); ptx_cp_wait<1>(); }
      else { ptx_cp_wait<0>(); }
      __syncthreads();

      const unsigned int a0 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][0 ^ sw0])[t];
      const unsigned int a1 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][0 ^ sw1])[t];
      const unsigned int a2 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][1 ^ sw0])[t];
      const unsigned int a3 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][1 ^ sw1])[t];
      const unsigned int sa = sh.pipe.wsc[cur][r0 + (t & 1) * 8];
#pragma unroll
      for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
        if (ms < n_slices) {
          const int rx = ms * 8 + g;
          const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][rx][0 ^ xsw])[t];
          const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][rx][1 ^ xsw])[t];
          const unsigned int sb = sh.pipe.xsc[cur][rx];
          q35x_mma_fp4(tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3], a0, a1, a2, a3, b0, b1, sa, sb);
        }
      }
      __syncthreads();
    }

    const float dout = q35x_load_outer(d_outer, d_outer_len, expert);
    float ig0[N_SLICES_MAX], ig1[N_SLICES_MAX];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      if (ms < n_slices) {
        ig0[ms] = sh.pipe.xinv[ms * 8 + 2 * t] * dout;
        ig1[ms] = sh.pipe.xinv[ms * 8 + 2 * t + 1] * dout;
      }
    }
    __syncthreads();

    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0] * ig0[s0]);
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1] * ig1[s0]);
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2] * ig0[s0]);
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3] * ig1[s0]);
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0] * ig0[s1]);
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1] * ig1[s1]);
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2] * ig0[s1]);
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3] * ig1[s1]);
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ============================================================================
// 8A. Blackwell Native MXFP8 Helpers & Dynamic Activation Quantizer
//     Matches mxfp8_dense.cu.inc rounding/clamping/UE8M0 ceiling bit-for-bit.
//     MMA PTX verified against CUTLASS SM120_16x8x32_TN_VS<e4m3, e4m3, f32, ue8m0, 32>.
// ============================================================================
__device__ __forceinline__ unsigned int q35x_mxfp8_f32_to_ue4m3_sw(float val) {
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

__device__ __forceinline__ unsigned short q35x_mxfp8_pack_f32x2_to_e4m3x2(
    float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : fminf(fmaxf(x0, -448.0f), 448.0f);
  const float a1 = isnan(x1) ? 0.0f : fminf(fmaxf(x1, -448.0f), 448.0f);
#if Q35X_HAS_HW_FP8_F16_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }"
      : "=h"(packed) : "f"(a0), "f"(a1));
  return packed;
#else
  const unsigned int s0 = (__float_as_uint(a0) & 0x80000000u) >> 24;
  const unsigned int s1 = (__float_as_uint(a1) & 0x80000000u) >> 24;
  const unsigned int m0 = q35x_mxfp8_f32_to_ue4m3_sw(fabsf(a0));
  const unsigned int m1 = q35x_mxfp8_f32_to_ue4m3_sw(fabsf(a1));
  const unsigned int b0 = (m0 == 0u) ? 0u : (s0 | m0);
  const unsigned int b1 = (m1 == 0u) ? 0u : (s1 | m1);
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

__device__ __forceinline__ unsigned int q35x_mxfp8_pack_f32x4_to_e4m3x4(
    float x0, float x1, float x2, float x3) {
  const unsigned short lo = q35x_mxfp8_pack_f32x2_to_e4m3x2(x0, x1);
  const unsigned short hi = q35x_mxfp8_pack_f32x2_to_e4m3x2(x2, x3);
  return static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
}

__device__ __forceinline__ void q35x_mxfp8_f32_to_ue8m0_ceil(
    float amax, unsigned int& out_byte, float& out_inv_scale) {
  if (!isfinite(amax) || !(amax > 0.0f)) {
    out_byte = 0u;
    out_inv_scale = 0.0f;
    return;
  }
  const float target = __fdiv_rn(amax, 448.0f);
  const unsigned int u = __float_as_uint(target);
  unsigned int exp = (u >> 23) & 0xFFu;
  const unsigned int mant = u & 0x7FFFFFu;
  if (exp >= 254u) {
    exp = 254u;
  } else if (mant > 0u && !(exp == 0u && mant <= 0x00400000u)) {
    ++exp;
  }
  out_byte = exp;
  out_inv_scale = __uint_as_float(
      (exp == 254u) ? 0x00400000u : ((254u - exp) << 23));
}

__device__ __forceinline__ void q35x_mma_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
#if Q35X_HAS_HW_MMA_FP4
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sa; (void)sb;
  __trap();
#endif
}

// Coalesced 4-thread-per-group32 BF16 [rows, K] -> MXFP8 E4M3 [rows, K] + UE8M0 [rows, K/32].
// Grid: dim3((rows * (K / 32) + 31) / 32, 1, 1), Block: dim3(128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void q35x_quantize_x_mxfp8(
    const nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ x_q,
    unsigned char* __restrict__ x_sc,
    int rows, int K) {
  const size_t total_g32 = static_cast<size_t>(rows) * (static_cast<size_t>(K) >> 5);
  const int tid = static_cast<int>(threadIdx.x);
  const int sub = tid & 3;
  const size_t g_idx = static_cast<size_t>(blockIdx.x) * 32 + (tid >> 2);
  const bool active = (g_idx < total_g32);

  float2 f0 = make_float2(0.0f, 0.0f);
  float2 f1 = make_float2(0.0f, 0.0f);
  float2 f2 = make_float2(0.0f, 0.0f);
  float2 f3 = make_float2(0.0f, 0.0f);
  if (active) {
    const uint4 raw = reinterpret_cast<const uint4*>(x)[g_idx * 4 + sub];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    f0 = __bfloat1622float2(p[0]);
    f1 = __bfloat1622float2(p[1]);
    f2 = __bfloat1622float2(p[2]);
    f3 = __bfloat1622float2(p[3]);
  }
  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  unsigned int q_s = 0u;
  float inv = 0.0f;
  q35x_mxfp8_f32_to_ue8m0_ceil(amax, q_s, inv);

  uint2 out_q = make_uint2(0u, 0u);
  if (inv > 0.0f) {
    out_q.x = q35x_mxfp8_pack_f32x4_to_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    out_q.y = q35x_mxfp8_pack_f32x4_to_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
  }
  if (active) {
    reinterpret_cast<uint2*>(x_q)[g_idx * 4 + sub] = out_q;
    if (sub == 0) {
      x_sc[g_idx] = static_cast<unsigned char>(q_s);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 8B. Prefill Grouped MXFP8 Gate+Up+SwiGLU — Blackwell Native mxf8f6f4 MMA
//     BM=64 (hot) or BM=32 (cold), BN=64, BK=128, 4 warps (128 thr).
//     SMEM: 33.0 KB (BM=64, 3 CTAs/SM) | 24.75 KB (BM=32, 4 CTAs/SM).
//     FUSE_QUANT_MID=true directly writes MXFP8 mid_q + mid_sc (skips BF16 mid).
//     Requires K % 128 == 0, N % 64 == 0, 4-byte aligned sg/su/x_sc.
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
template <int BM, bool IS_COLD, bool FUSE_QUANT_MID>
__global__ __launch_bounds__(128, BM == 64 ? 3 : 4)
void q35x_prefill_gate_up_swiglu_mxfp8_hw(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const unsigned char* __restrict__ x_q,
    const unsigned char* __restrict__ x_sc,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    void* __restrict__ mid_out,
    unsigned char* __restrict__ mid_sc,
    int N, int K, int top_k) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;
  constexpr int X_ITERS = BM / 16;

  union SharedGuMxHw {
    struct {
      alignas(16) uint4 w[2][64][8];
      alignas(16) uint4 xq[2][BM][8];
      alignas(16) unsigned int wsc[2][64];
      alignas(16) unsigned int xsc[2][BM];
    } pipe;
    alignas(16) nv_bfloat16 s_bf16[4][16][16];
    alignas(16) float s_f32[16][68];
  };
  __shared__ SharedGuMxHw sh;

  const int n_steps = K >> 7;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 4;
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(x_q);
  const unsigned int* xsc_u32 = reinterpret_cast<const unsigned int*>(x_sc);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  const int c_ld = tid & 7;
  const int r_ld_base = tid >> 3;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    int tok_x[X_ITERS];
#pragma unroll
    for (int i = 0; i < X_ITERS; ++i) {
      const int rx = r_ld_base + i * 16;
      tok_x[i] = (rx < cnt) ? (sorted_pairs[begin + rx] / top_k) : -1;
    }
    const int tok_sc = (tid < BM && tid < cnt) ? (sorted_pairs[begin + tid] / top_k) : -1;

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_w_u4;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_w_u4;
    const unsigned int* sg_u32 = reinterpret_cast<const unsigned int*>(sg) + exp_row0 * n_steps;
    const unsigned int* su_u32 = reinterpret_cast<const unsigned int*>(su) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_w = [&](int wst, const uint4* wb, const unsigned int* sb, int step) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r_ld_base + i * 16;
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][r][c_ld ^ (r & 7)],
            wb + static_cast<size_t>(r) * row_w_u4 + step * 8 + c_ld);
      }
      if (tid < 64) {
        ptx_cp_async4_ca(&sh.pipe.wsc[wst][tid], sb + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    auto load_x = [&](int xst, int step) {
#pragma unroll
      for (int i = 0; i < X_ITERS; ++i) {
        const int r = r_ld_base + i * 16;
        if (r < load_x_rows) {
          const int tk = tok_x[i];
          uint4* dst = &sh.pipe.xq[xst][r][c_ld ^ (r & 7)];
          if (tk >= 0) {
            ptx_cp_async16_ca(dst, xq_u4 + static_cast<size_t>(tk) * row_w_u4 + step * 8 + c_ld);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      if (tid < load_x_rows) {
        if (tok_sc >= 0) {
          ptx_cp_async4_ca(&sh.pipe.xsc[xst][tid], xsc_u32 + static_cast<size_t>(tok_sc) * n_steps + step);
        } else {
          sh.pipe.xsc[xst][tid] = 0u;
        }
      }
    };

    load_w(0, wg_u4, sg_u32, 0);
    load_x(0, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

    float g_tot[N_SLICES_MAX][4];
    float u_tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      g_tot[ms][0] = g_tot[ms][1] = g_tot[ms][2] = g_tot[ms][3] = 0.0f;
      u_tot[ms][0] = u_tot[ms][1] = u_tot[ms][2] = u_tot[ms][3] = 0.0f;
    }

    auto compute_mx = [&](int wst, int xst, float tot[N_SLICES_MAX][4]) {
      const unsigned int sa_all = sh.pipe.wsc[wst][r0 + (t & 1) * 8];
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const int c0 = (grp * 2) ^ g;
        const int c1 = (grp * 2 + 1) ^ g;
        const unsigned int a0 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r0][c0])[t];
        const unsigned int a1 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r1][c0])[t];
        const unsigned int a2 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r0][c1])[t];
        const unsigned int a3 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r1][c1])[t];
        const unsigned int sa = (sa_all >> (grp * 8)) & 0xFFu;
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int rx = ms * 8 + g;
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][rx][c0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][rx][c1])[t];
            const unsigned int sb = static_cast<unsigned int>(
                reinterpret_cast<const unsigned char*>(&sh.pipe.xsc[xst][rx])[grp]);
            q35x_mma_mxfp8(
                tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
                a0, a1, a2, a3, b0, b1, sa, sb);
          }
        }
      }
    };

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur_x = step & 1;
      const int nxt_x = cur_x ^ 1;
      const bool has_nxt = (step + 1 < n_steps);

      load_w(1, wu_u4, su_u32, step);
      ptx_cp_commit();
      if (has_nxt) {
        load_x(nxt_x, step + 1);
        ptx_cp_commit();
      }

      compute_mx(0, cur_x, g_tot);

      if (has_nxt) ptx_cp_wait<1>();
      else ptx_cp_wait<0>();
      __syncthreads();

      if (has_nxt) {
        load_w(0, wg_u4, sg_u32, step + 1);
        ptx_cp_commit();
      }

      compute_mx(1, cur_x, u_tot);

      if (has_nxt) {
        ptx_cp_wait<0>();
        __syncthreads();
      }
    }
    __syncthreads();
)cuda"
R"cuda(
    const int n_passes = (cnt + 15) >> 4;
    if constexpr (FUSE_QUANT_MID) {
      unsigned char* mid_q_ptr = reinterpret_cast<unsigned char*>(mid_out);
      const int n_grp32 = N >> 5;
      const int base_grp = base_row >> 5;
      const int g32_idx = tid >> 2;
      const int q_r = g32_idx >> 1;
      const int q_grp = g32_idx & 1;
      const int q_sub = tid & 3;
      const int q_c0 = q_grp * 32 + q_sub * 8;
      const int w_col_local = warp * 16;

#pragma unroll
      for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
        if (pass < n_passes) {
          const int s0 = pass * 2;
          const int s1 = s0 + 1;
          sh.s_f32[2 * t][w_col_local + g]         = q35x_silu(g_tot[s0][0]) * u_tot[s0][0];
          sh.s_f32[2 * t + 1][w_col_local + g]     = q35x_silu(g_tot[s0][1]) * u_tot[s0][1];
          sh.s_f32[2 * t][w_col_local + g + 8]     = q35x_silu(g_tot[s0][2]) * u_tot[s0][2];
          sh.s_f32[2 * t + 1][w_col_local + g + 8] = q35x_silu(g_tot[s0][3]) * u_tot[s0][3];
          if (s1 < n_slices) {
            sh.s_f32[8 + 2 * t][w_col_local + g]         = q35x_silu(g_tot[s1][0]) * u_tot[s1][0];
            sh.s_f32[8 + 2 * t + 1][w_col_local + g]     = q35x_silu(g_tot[s1][1]) * u_tot[s1][1];
            sh.s_f32[8 + 2 * t][w_col_local + g + 8]     = q35x_silu(g_tot[s1][2]) * u_tot[s1][2];
            sh.s_f32[8 + 2 * t + 1][w_col_local + g + 8] = q35x_silu(g_tot[s1][3]) * u_tot[s1][3];
          }
          __syncthreads();

          const int r_loc = pass * 16 + q_r;
          const bool valid_r = (r_loc < cnt);
          float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
          float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
          if (valid_r) {
            const float4 a = *reinterpret_cast<const float4*>(&sh.s_f32[q_r][q_c0]);
            const float4 b = *reinterpret_cast<const float4*>(&sh.s_f32[q_r][q_c0 + 4]);
            v0 = a.x; v1 = a.y; v2 = a.z; v3 = a.w;
            v4 = b.x; v5 = b.y; v6 = b.z; v7 = b.w;
          }
          float amax = fmaxf(
              fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
              fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
          unsigned int q_s = 0u;
          float inv = 0.0f;
          q35x_mxfp8_f32_to_ue8m0_ceil(amax, q_s, inv);
          uint2 out_q = make_uint2(0u, 0u);
          if (inv > 0.0f) {
            out_q.x = q35x_mxfp8_pack_f32x4_to_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
            out_q.y = q35x_mxfp8_pack_f32x4_to_e4m3x4(v4 * inv, v5 * inv, v6 * inv, v7 * inv);
          }
          if (valid_r) {
            reinterpret_cast<uint2*>(
                mid_q_ptr + static_cast<size_t>(begin + r_loc) * N + base_row + q_grp * 32)[q_sub] = out_q;
            if (q_sub == 0) {
              mid_sc[static_cast<size_t>(begin + r_loc) * n_grp32 + base_grp + q_grp] =
                  static_cast<unsigned char>(q_s);
            }
          }
          __syncthreads();
        }
      }
    } else {
      nv_bfloat16* mid_bf16 = reinterpret_cast<nv_bfloat16*>(mid_out);
      const int w_col0 = base_row + warp * 16;
#pragma unroll
      for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
        if (pass < n_passes) {
          const int s0 = pass * 2;
          const int s1 = s0 + 1;
          sh.s_bf16[warp][2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[s0][0]) * u_tot[s0][0]);
          sh.s_bf16[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[s0][1]) * u_tot[s0][1]);
          sh.s_bf16[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[s0][2]) * u_tot[s0][2]);
          sh.s_bf16[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[s0][3]) * u_tot[s0][3]);
          if (s1 < n_slices) {
            sh.s_bf16[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35x_silu(g_tot[s1][0]) * u_tot[s1][0]);
            sh.s_bf16[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35x_silu(g_tot[s1][1]) * u_tot[s1][1]);
            sh.s_bf16[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35x_silu(g_tot[s1][2]) * u_tot[s1][2]);
            sh.s_bf16[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35x_silu(g_tot[s1][3]) * u_tot[s1][3]);
          }
          __syncwarp();
          const int r_in = lane >> 1;
          const int half = lane & 1;
          const int r_loc = pass * 16 + r_in;
          if (r_loc < cnt) {
            ptx_st_cs_u4(
                reinterpret_cast<uint4*>(mid_bf16 + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
                reinterpret_cast<const uint4*>(sh.s_bf16[warp][r_in])[half]);
          }
          __syncwarp();
        }
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 8C. Prefill Grouped MXFP8 Down — Blackwell Native mxf8f6f4 MMA
//     BM=64 (hot) or BM=32 (cold), BN=64, BK=128, 4 warps (128 thr).
//     1 __syncthreads() per K-step, persistent 1D tile-major grid (0 empty CTAs!).
//     SMEM: 33.0 KB (BM=64, 3 CTAs/SM) | 24.75 KB (BM=32, 4 CTAs/SM).
//     Requires K % 128 == 0, N % 64 == 0, 4-byte aligned sd/mid_sc.
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, BM == 64 ? 3 : 4)
void q35x_prefill_down_mxfp8_hw(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned char* __restrict__ mid_q,
    const unsigned char* __restrict__ mid_sc,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;
  constexpr int X_ITERS = BM / 16;

  union SharedDnMxHw {
    struct {
      alignas(16) uint4 w[2][64][8];
      alignas(16) uint4 xq[2][BM][8];
      alignas(16) unsigned int wsc[2][64];
      alignas(16) unsigned int xsc[2][BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnMxHw sh;

  const int n_steps = K >> 7;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 4;
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const unsigned int* msc_u32 = reinterpret_cast<const unsigned int*>(mid_sc);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  const int c_ld = tid & 7;
  const int r_ld_base = tid >> 3;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
    const unsigned int* sd_u32 = reinterpret_cast<const unsigned int*>(sd) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_stage = [&](int st, int step) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r_ld_base + i * 16;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][r][c_ld ^ (r & 7)],
            wd_u4 + static_cast<size_t>(r) * row_w_u4 + step * 8 + c_ld);
      }
      if (tid < 64) {
        ptx_cp_async4_ca(&sh.pipe.wsc[st][tid], sd_u32 + static_cast<size_t>(tid) * n_steps + step);
      }
#pragma unroll
      for (int i = 0; i < X_ITERS; ++i) {
        const int r = r_ld_base + i * 16;
        if (r < load_x_rows) {
          uint4* dst = &sh.pipe.xq[st][r][c_ld ^ (r & 7)];
          if (r < cnt) {
            ptx_cp_async16_ca(dst, mq_u4 + static_cast<size_t>(begin + r) * row_w_u4 + step * 8 + c_ld);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      if (tid < load_x_rows) {
        if (tid < cnt) {
          ptx_cp_async4_ca(&sh.pipe.xsc[st][tid], msc_u32 + static_cast<size_t>(begin + tid) * n_steps + step);
        } else {
          sh.pipe.xsc[st][tid] = 0u;
        }
      }
      ptx_cp_commit();
    };

    load_stage(0, 0);
    ptx_cp_wait<0>();
    __syncthreads();

    float tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
    }

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < n_steps) {
        load_stage(nxt, step + 1);
      }

      const unsigned int sa_all = sh.pipe.wsc[cur][r0 + (t & 1) * 8];
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const int c0 = (grp * 2) ^ g;
        const int c1 = (grp * 2 + 1) ^ g;
        const unsigned int a0 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][c0])[t];
        const unsigned int a1 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][c0])[t];
        const unsigned int a2 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][c1])[t];
        const unsigned int a3 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][c1])[t];
        const unsigned int sa = (sa_all >> (grp * 8)) & 0xFFu;
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int rx = ms * 8 + g;
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][rx][c0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][rx][c1])[t];
            const unsigned int sb = static_cast<unsigned int>(
                reinterpret_cast<const unsigned char*>(&sh.pipe.xsc[cur][rx])[grp]);
            q35x_mma_mxfp8(
                tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
                a0, a1, a2, a3, b0, b1, sa, sb);
          }
        }
      }

      if (step + 1 < n_steps) {
        ptx_cp_wait<0>();
        __syncthreads();
      }
    }
    __syncthreads();

    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0]);
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1]);
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2]);
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3]);
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0]);
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1]);
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2]);
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3]);
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}
)cuda"
